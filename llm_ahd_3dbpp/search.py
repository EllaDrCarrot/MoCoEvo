"""算法侧入口：组合级程序树搜索、轨迹反馈、固定开发池评价与精英导出。

预算单位是模块扩展尝试；协作扩展会产生草案、同伴审查与修订等多次 LLM 调用。
重复和生成失败也消耗预算。有效节点保留在树中，
固定池行为重复节点不再扩展；精英按全池执行有效且平均目标最高导出。
实例侧通过批次交接提供挑战实例；本模块不执行在线动作级搜索。
"""
import math
from pathlib import Path
import shutil
from time import perf_counter

from .agents.http_provider import HttpProvider
from .agents.provider import FakeProvider
from .artifacts import RunStore, utc_now
from .bilevel_cmaes import coadapt_partner_bilevel
from .domain import ContractError, ErrorCode, to_data
from .config import load_search_config
from .problems import get_problem
from .feedback import apply_variant, _format_challenge_evidence
from .search_state import (
    pair_key, canonical_pair_key, select_probe_indices, probe_fingerprint,
    SearchArchive, NodeResult, strip_case_traces, initial_programs_dir,
)
from .search_tree import ProgramSearch, LineageNode
from .search_strategies import operator_context, plan_evolution_action, validate_strategy_options
from .module_pool import ModulePool
from .multifidelity_eval import MultiFidelityEvaluator
from .pareto_archive import ParetoArchive, compute_cvar


def _infer_counterexample_role(parent_cases, challenge_evidence, parent_programs, config, active_roles):
    """Infer faulty module (scorer vs generator) from verified Stage-2 VCR counterexample signals."""
    if not challenge_evidence or len(active_roles) < 2:
        return None
    import json
    from .config import settings
    protocol = settings(config)[0] if isinstance(config, dict) and "protocol" in config else None
    parent_node_dir = None
    if isinstance(parent_programs, dict) and parent_programs:
        parent_node_dir = Path(next(iter(parent_programs.values()))).parent.parent
    ranking_votes = 0
    coverage_votes = 0
    for idx, case in enumerate(parent_cases):
        iid = (case.get("metrics") or {}).get("instance_id")
        if iid not in challenge_evidence:
            continue
        eval_case = case
        if not case.get("traces") and parent_node_dir is not None:
            cid = case.get("case_id", f"case_{idx:02d}")
            tp = parent_node_dir / "cases" / cid / "traces" / "dev_episode.jsonl"
            if tp.is_file():
                rows = [json.loads(ln) for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                eval_case = {**case, "traces": rows}
        ce = _format_challenge_evidence(eval_case, challenge_evidence[iid], case.get("case_id", f"case_{idx:02d}"), protocol=protocol)
        if not ce.get("state_aligned"):
            continue
        sig = ce.get("signal")
        offered = ce.get("reference_action_offered_by_target")
        if sig == "candidate_ranking" and offered is True:
            ranking_votes += 1
        elif sig == "candidate_coverage" or offered is False:
            coverage_votes += 1
    if ranking_votes > coverage_votes and "scorer" in active_roles:
        return "scorer"
    if coverage_votes > ranking_votes and "generator" in active_roles:
        return "generator"
    return None


def print_objectives(label, metrics):
    """每次组合评测完成立即输出；失败不以部分有效实例的均值冒充整池成绩。"""
    values = [c["objective"] for c in metrics]
    mean = f"{sum(values)/len(values):.6f}" if values and all(v is not None for v in values) else "N/A"
    print(f"[objective] {label}: mean={mean}", flush=True)
    for c in metrics:
        score = f"{c['objective']:.6f}" if c["objective"] is not None else "N/A"
        detail = (f"; placed={c['placed_count']}/{c['total_count']}" if
                  'placed_count' in c and 'total_count' in c else "")
        print(f"  {c['instance_id']}: objective={score}{detail}; {c.get('termination_reason', '')}", flush=True)


def retention_metrics(store, name, programs, instances, config, summary, problem, options):
    """Evaluate frozen historical cases for elite admission, never for prompts."""
    saved = summary.setdefault("retention", {})
    if name not in saved:
        case_store = RunStore(store.path / "nodes" / name / "retention")
        eval_kwargs = {"record_traces": False} if options.get("problem", "packing_3d") == "packing_3d" else {}
        cases = problem.evaluate(case_store, instances, config, programs, options, **eval_kwargs)
        saved[name] = [case["metrics"] for case in cases]
    return saved[name]


def _assign_retention_clusters(instances, n_clusters="auto", seed=2026):
    """Assign label-free geometric style clusters to retention instances when supported."""
    if not instances or len(instances) < 4:
        return None
    if not all(isinstance(inst, dict) and "bin_size" in inst and "items" in inst for inst in instances):
        return None
    from instance_side.style_profiler import (
        _kmeans_standardized,
        auto_cluster_standardized,
        summarize_packing_instance,
    )
    vectors = [summarize_packing_instance({
        "bin_size": [int(x) for x in inst["bin_size"]],
        "items": [{"size": [int(v) for v in it["size"]]} for it in inst["items"]],
    }) for inst in instances]
    if n_clusters is None or (isinstance(n_clusters, str) and n_clusters.strip().lower() == "auto"):
        labels, _ = auto_cluster_standardized(vectors, k_min=2, k_max=8, seed=seed)
        return labels
    return _kmeans_standardized(vectors, min(int(n_clusters), len(instances)), seed=seed)


def retention_admission(before, after, max_mean_drop, max_cluster_drop=None, cluster_labels=None):
    """Keep the previous elite when a new program forgets historical cases or style clusters."""
    if (not before or len(before) != len(after) or
            any(not row["valid_execution"] or row["objective"] is None for row in before)):
        raise ValueError("Retention baseline must be valid and paired")
    valid = all(row["valid_execution"] and row["objective"] is not None for row in after)
    old_mean = sum(row["objective"] for row in before) / len(before)
    new_mean = sum(row["objective"] for row in after) / len(after) if valid else None
    mean_ok = bool(valid and new_mean + 1e-12 >= old_mean - max_mean_drop)
    cluster_ok = True
    cluster_deltas = None
    worst_cluster_drop = None
    if valid and max_cluster_drop is not None and cluster_labels is not None and len(cluster_labels) == len(before):
        groups = {}
        for idx, cid in enumerate(cluster_labels):
            groups.setdefault(cid, []).append(idx)
        cluster_deltas = {}
        drops = []
        for cid, idxs in sorted(groups.items()):
            if not idxs:
                continue
            b_c = sum(before[i]["objective"] for i in idxs) / len(idxs)
            a_c = sum(after[i]["objective"] for i in idxs) / len(idxs)
            delta_c = a_c - b_c
            cluster_deltas[f"cluster_{cid}"] = delta_c
            drops.append(b_c - a_c)
            if a_c + 1e-12 < b_c - max_cluster_drop:
                cluster_ok = False
        worst_cluster_drop = max(drops) if drops else 0.0
    out = {"base_mean": old_mean, "candidate_mean": new_mean,
           "allowed": bool(mean_ok and cluster_ok),
           "max_mean_drop": max_mean_drop,
           "case_deltas": ([b["objective"] - a["objective"] for a, b in zip(before, after)]
                           if valid else None)}
    if max_cluster_drop is not None:
        out["max_cluster_drop"] = max_cluster_drop
        out["worst_cluster_drop"] = worst_cluster_drop
        out["cluster_deltas"] = cluster_deltas
    return out


def _promote_eval_artifacts(src_dir: Path, dst_dir: Path):
    """Promote isolated draft/revised evaluation artifacts into the node directory."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    if not src_dir.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        target = dst_dir / item.name
        if item.name == "pool.json":
            shutil.copy2(item, target)
            continue
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        shutil.move(str(item), str(target))


def _adopt_cmaes_evaluation(child_store, verify_store, child_programs, tuned_code, tuned_cases):
    """Commit matching code/pool/traces and invalidate diagnostics, retaining the old artifacts."""
    from .domain import program_id
    from .config import read_json
    node, verified = child_store.path.resolve(), verify_store.path.resolve()
    if verified == node or not verified.is_relative_to(node):
        raise ValueError("CMA verification must be inside its candidate node")
    pool = read_json(verified / "pool.json")
    expected = {role: program_id(tuned_code if role == "scorer" else path.read_text(encoding="utf-8"))
                for role, path in child_programs.items()}
    if pool["programs"] != expected or pool["cases"] != [c["metrics"] for c in tuned_cases]:
        raise ValueError("CMA source and verified case metrics disagree")
    backup = node / "before_cmaes_adoption"
    if backup.exists():
        raise ValueError("CMA adoption already committed for this node")
    backup.mkdir()
    for name in ("pool.json", "feedback.json", "critic.json", "credit.jsonl"):
        path = node / name
        if path.exists():
            if name == "pool.json":
                shutil.copy2(path, backup / name)
            else:
                path.replace(backup / name)
    old_cases = node / "cases"
    if old_cases.exists():
        assert old_cases.resolve().is_relative_to(node) and (backup / "cases").resolve().is_relative_to(node)
        old_cases.replace(backup / "cases")
    (backup / "programs").mkdir()
    shutil.copy2(child_programs["scorer"], backup / "programs/scorer.py")
    path = child_store.text("programs/scorer.py", tuned_code)
    shutil.copy2(verified / "pool.json", node / "pool.json")
    source_cases = verified / "cases"
    if source_cases.exists():
        assert source_cases.resolve().is_relative_to(node) and (node / "cases").resolve().is_relative_to(node)
        source_cases.replace(node / "cases")
    for relative in ("programs/scorer.meta.json", "evaluations/scorer.json"):
        original = node / relative
        if original.exists():
            destination = backup / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, destination)
            metadata = read_json(original)
            metadata.update(program_id=program_id(tuned_code), calibrated_by="bilevel_cmaes")
            child_store.json(relative, metadata)
    child_store.json("cmaes_adoption.json", {"source_programs": expected, "case_count": len(tuned_cases),
                                           "diagnostics_invalidated": True, "backup": str(backup)})
    return path


def _clear_node_aliases(name, *mappings):
    for mapping in mappings:
        for key in [key for key, value in mapping.items() if value == name]:
            del mapping[key]


def _role_pair_sig(modules_desc, roles):
    if not modules_desc or not all(r in modules_desc and "source_id" in modules_desc[r] for r in roles):
        return None
    return tuple(modules_desc[r]["source_id"] for r in roles)


def _mf_stage_store(base_dir: Path, sub: list[dict], mf_eval: MultiFidelityEvaluator) -> RunStore:
    is_fast = [str(c.get("instance_id")) for c in sub] == mf_eval.fast_ids
    return RunStore(Path(base_dir) / ("mf_fast" if is_fast else "mf_full"))


def _promote_mf_artifacts(base_dir: Path, fast_indices: list[int], rem_indices: list[int],
                          target_dir: Path, cases: list[dict]):
    """Merge multi-fidelity fast/rem case directories into ordered `target_dir/cases/case_XX`."""
    base_dir, target_dir = Path(base_dir), Path(target_dir)
    fast_dir, rem_dir = base_dir / "mf_fast", base_dir / "mf_full"
    if not rem_indices:
        if rem_dir.exists():
            _promote_eval_artifacts(rem_dir, target_dir)
            shutil.rmtree(rem_dir, ignore_errors=True)
        return
    dst_cases = target_dir / "cases"
    dst_cases.mkdir(parents=True, exist_ok=True)
    for sub_dir, orig_indices in ((fast_dir, fast_indices), (rem_dir, rem_indices)):
        src_cases = sub_dir / "cases"
        if not src_cases.is_dir():
            continue
        for local_idx, orig_idx in enumerate(orig_indices):
            src_case = src_cases / f"case_{local_idx:02d}"
            if not src_case.is_dir():
                continue
            dst_case = dst_cases / f"case_{orig_idx:02d}"
            if dst_case.exists():
                shutil.rmtree(dst_case)
            shutil.move(str(src_case), str(dst_case))
    pool_src = fast_dir / "pool.json"
    if pool_src.is_file():
        import json
        pool_data = json.loads(pool_src.read_text(encoding="utf-8"))
        pool_data["cases"] = [c["metrics"] for c in cases]
        RunStore(target_dir).json("pool.json", pool_data)
    shutil.rmtree(fast_dir, ignore_errors=True)
    shutil.rmtree(rem_dir, ignore_errors=True)


def _build_draft_evidence(draft_cases, parent_cases, trigger_reason):
    """Build factual paired comparison evidence from draft evaluation vs parent."""
    parent_objs = [
        p["metrics"]["objective"] for p in parent_cases
        if p.get("metrics", {}).get("valid_execution") and p.get("metrics", {}).get("objective") is not None
    ]
    parent_mean = (sum(parent_objs) / len(parent_cases)
                   if parent_cases and len(parent_objs) == len(parent_cases) else None)
    valid_draft_objs = [
        d["metrics"]["objective"] for d in draft_cases
        if d.get("metrics", {}).get("valid_execution") and d.get("metrics", {}).get("objective") is not None
    ]
    valid_count = len(valid_draft_objs)
    total_count = max(len(parent_cases), len(draft_cases))
    draft_mean = (sum(valid_draft_objs) / len(draft_cases)
                  if draft_cases and valid_count == len(draft_cases) else None)
    mean_delta = (draft_mean - parent_mean
                  if draft_mean is not None and parent_mean is not None else None)
    improved, regressed_or_failed, unchanged_count = [], [], 0
    for p, d in zip(parent_cases, draft_cases):
        pm, dm = p.get("metrics", {}), d.get("metrics", {})
        p_valid = bool(pm.get("valid_execution")) and pm.get("objective") is not None
        d_valid = bool(dm.get("valid_execution")) and dm.get("objective") is not None
        p_obj = pm.get("objective") if p_valid else None
        d_obj = dm.get("objective") if d_valid else None
        delta = (d_obj - p_obj) if (p_obj is not None and d_obj is not None) else None
        row = {
            "instance_id": dm.get("instance_id", pm.get("instance_id", d.get("case_id"))),
            "parent_objective": p_obj,
            "draft_objective": d_obj,
            "delta": delta,
            "parent_placed": pm.get("placed_count"),
            "draft_placed": dm.get("placed_count"),
            "draft_termination": dm.get("termination_reason"),
            "draft_episode_seconds": dm.get("episode_seconds"),
        }
        if not d_valid:
            errs = d.get("errors") or []
            row["error"] = errs[0] if errs else (dm.get("termination_reason") or "invalid_execution")
            regressed_or_failed.append(row)
        elif delta is None:
            improved.append(row)
        elif delta > 1e-12:
            improved.append(row)
        elif delta < -1e-12:
            regressed_or_failed.append(row)
        else:
            unchanged_count += 1
    improved.sort(key=lambda r: (-(r["delta"] if r["delta"] is not None else 0.0), str(r["instance_id"])))
    regressed_or_failed.sort(key=lambda r: (
        0 if "error" in r else 1,
        r["delta"] if r["delta"] is not None else float("-inf"),
        str(r["instance_id"]),
    ))
    return {
        "trigger_reason": trigger_reason,
        "parent_mean": parent_mean,
        "draft_mean": draft_mean,
        "mean_delta": mean_delta,
        "valid_count": valid_count,
        "total_count": total_count,
        "unchanged_count": unchanged_count,
        "improved_cases": improved[:3],
        "regressed_or_failed_cases": regressed_or_failed[:3],
    }


class _SecondaryBudgetExhausted(Exception):
    """Raised before a secondary LLM call (e.g. repair retry) when budget is already met."""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class _BudgetCheckedProvider:
    """Wrap a provider to check search budgets before secondary calls (repair retries)."""
    def __init__(self, provider, check_budget):
        self._provider = provider
        self._check_budget = check_budget
        self.calls = 0

    def generate(self, *args, **kwargs):
        if self.calls > 0:
            reason = self._check_budget()
            if reason is not None:
                raise _SecondaryBudgetExhausted(reason)
        self.calls += 1
        return self._provider.generate(*args, **kwargs)


def _budget_exceeded_reason(archive, summary, max_llm, max_eps, max_toks, pending_episodes=0):
    if max_llm is None and max_eps is None and max_toks is None:
        return None
    current_budget = archive.budget(summary)
    if max_llm is not None and current_budget["llm_responses"] >= max_llm:
        return "max_llm_responses_reached"
    if max_eps is not None and (current_budget["total_evaluated_episodes"] + pending_episodes) >= max_eps:
        return "max_evaluated_episodes_reached"
    if (max_toks is not None and current_budget.get("total_tokens") is not None
            and current_budget["total_tokens"] >= max_toks):
        return "max_total_tokens_reached"
    return None


def review_decision(settings, index, total, seed, draft_cases, parent_cases, replay, used,
                    *, exploration_review_used=False):
    """Use paired development results; rescue failures/regressions/near-misses and skip clean wins."""
    import random
    mode = settings["mode"]
    if mode == "single":
        return False, "single_mode"
    if mode == "full":
        return True, "full_mode"
    cap = settings["max_reviews"]
    if used >= cap:
        return False, "review_budget_exhausted"
    if not parent_cases or len(draft_cases) != len(parent_cases):
        return False, "invalid_parent"
    parent_valid = all(
        p.get("metrics", {}).get("valid_execution") and p.get("metrics", {}).get("objective") is not None
        for p in parent_cases
    )
    if not parent_valid:
        return False, "invalid_parent"
    explore_index = random.Random(seed).randrange(total) if total > 0 else -1
    if not exploration_review_used and index == explore_index:
        return True, "seeded_exploration"
    draft_valid = all(
        d.get("metrics", {}).get("valid_execution") and d.get("metrics", {}).get("objective") is not None
        for d in draft_cases
    )
    if not draft_valid:
        return True, "draft_execution_failure"
    deltas = [d["metrics"]["objective"] - p["metrics"]["objective"] for d, p in zip(draft_cases, parent_cases)]
    mean = sum(deltas) / len(deltas)
    # Severe regressions take priority over holding a slot for future exploration.
    if min(deltas) <= -settings["regression_threshold"]:
        return True, "paired_instance_regression"
    # Reserve the last slot only if exploration has not happened yet and its scheduled index is still ahead.
    if cap and used >= cap - 1 and not exploration_review_used and index < explore_index:
        return False, "reserved_exploration_slot"
    if mean < 0 and (mean >= -settings.get("rescue_drop_threshold", 0.05) or max(deltas) >= settings["improvement_threshold"]):
        return True, "promising_near_miss"
    if mean >= settings["improvement_threshold"] and min(deltas) > -settings["regression_threshold"]:
        return False, "clean_improvement_no_review"
    interaction = (replay or {}).get("mean_effects", {}).get("interaction")
    if interaction is not None and abs(interaction) >= settings["improvement_threshold"]:
        return True, "measured_module_interaction"
    return False, "no_trigger"


def run_search(config_path, provider_name="fake", initial_run=None, *,
               resume=None, iterations=None, provider=None, seed_policy=None, strategy=None, feedback_variant=None,
               max_llm_responses=None, max_evaluated_episodes=None, max_total_tokens=None):
    # 1. Create or restore the experiment and its fixed development pool.
    started = perf_counter()
    if seed_policy and (initial_run or resume):
        raise ValueError("Choose one initialization: generated, initial_run, seed_policy or resume")
    if resume:
        if initial_run:
            raise ValueError("Use either resume or initial_run")
        store = RunStore(resume)
        config, options, summary, tree, elite, instances = SearchArchive(store).restore(provider_name)
        if summary.get("events") and summary.get("search_version", 0) < 6:
            raise ValueError("Cannot resume a legacy pre-v6 checkpoint; start a new run with an explicit frozen program directory")
        problem = get_problem(options.get("problem", config.get("problem", "packing_3d")))
        if strategy is not None and strategy != options["search"]["strategy"]:
            raise ValueError("Cannot change strategy while resuming; start a new run with --initial-run")
        if feedback_variant is not None and feedback_variant != options.get("feedback_variant"):
            raise ValueError("Cannot change feedback variant while resuming; start a new run")
    else:
        config, options = load_search_config(config_path)
        problem = get_problem(options.get("problem", "packing_3d"))
        if feedback_variant is not None:
            options = apply_variant(options, feedback_variant)
        if options.get("feedback_variant") and strategy not in (None, "pareto_coevolution", "mcts"):
            raise ValueError("Feedback comparison requires strategy=pareto_coevolution")
        if strategy is not None:
            options["search"]["strategy"] = strategy
            validate_strategy_options(options["search"])
        instances = [problem.load_instance(p, "dev") for p in options["development_cases"]]
        if len({i["instance_id"] for i in instances}) != len(instances):
            raise ValueError("Development instance IDs must be distinct")
        retention_instances = [problem.load_instance(p, "dev") for p in options.get("retention_cases", [])]
        if (len({i["instance_id"] for i in retention_instances}) != len(retention_instances) or
                {i["instance_id"] for i in retention_instances} & {i["instance_id"] for i in instances}):
            raise ValueError("Retention instance IDs must be distinct from development instances")
        tag = "_"+options["feedback_variant"] if options.get("feedback_variant") else ""
        store = RunStore.create(config["runs_dir"], f"search_{options['search']['strategy']}{tag}_{provider_name}")
        tree, elite = None, None
        summary = {"status": "running", "provider": provider_name, "events": [], "elite": None,
                   "best": None, "initial": None, "error": None, "sessions": [], "started_at": utc_now(),
                   "initial_run": str(Path(initial_run).resolve()) if initial_run else None,
                   "seed_policy": seed_policy}
        store.json("config.effective.json", config)
        for index, instance in enumerate(instances):
            store.json(f"instances/case_{index:02d}.json", instance)
    if iterations is not None:
        if iterations < 1:
            raise ValueError("iterations must be positive")
        options["search"]["iterations"] = iterations
    for limit_name, limit_val in (("max_llm_responses", max_llm_responses),
                                  ("max_evaluated_episodes", max_evaluated_episodes),
                                  ("max_total_tokens", max_total_tokens)):
        if limit_val is not None:
            if type(limit_val) is not int or limit_val < 1:
                raise ValueError(f"{limit_name} must be a positive integer")
            options["search"][limit_name] = limit_val
    if resume:
        retention_instances = [problem.load_instance(p, "dev") for p in options.get("retention_cases", [])]
    store.json("search.config.json", options)
    summary["feedback_variant"] = options.get("feedback_variant", "legacy")
    summary.update(status="running", error=None, problem=options.get("problem", "packing_3d"),
                   strategy=options["search"]["strategy"], search_version=6, elite_selection="mean_objective")
    archive = SearchArchive(store, problem)
    cache = archive.load_results(tree)
    known = {pair_key(programs): name for name, (programs, _) in cache.items()}
    pruned_sigs = {}
    for ev in summary.get("events", []):
        if ev.get("outcome") == "fast_pruned":
            sig = _role_pair_sig(ev.get("child_modules"), problem.roles)
            if sig is not None:
                pruned_sigs[sig] = {"node": ev["node"], "reward": float(ev.get("reward") or 0.0)}
    behaviors = {}
    if tree is not None:
        for name, (_, cases) in cache.items():
            # Preserve checkpointed behavior_duplicate_of when traces are lazy-loaded (empty in RAM)
            if not any(c.get("traces") for c in cases):
                continue
            key = problem.behavior_key(cases)
            if key is not None:
                tree.nodes[name].behavior_duplicate_of = behaviors.get(key)
                behaviors.setdefault(key, name)
    if options["search"].get("action_policy", "coverage") == "contextual" and problem.action_selector() is None:
        raise ValueError("Contextual action policy requires a problem-specific action selector")
    print(f"[search] problem={options.get('problem', 'packing_3d')}; run_dir={store.path}; execution={config['execution']['mode']}; "
          f"strategy={options['search']['strategy']}; iterations={options['search']['iterations']}; "
          f"search_seed={options['search']['seed']}", flush=True)
    try:
        if provider is None:
            provider = FakeProvider() if provider_name == "fake" else HttpProvider(config["provider"])
        if isinstance(provider, HttpProvider):
            summary["provider_config"] = provider.public_config()
        # 2. Initialize and evaluate the root.
        retention_cluster_labels = (
            _assign_retention_clusters(retention_instances, seed=options["search"]["seed"])
            if retention_instances and options["search"].get("retention_max_cluster_drop") is not None
            else None
        )
        if tree is None:
            initial_count = options["search"].get("initial_combinations", 1)
            if initial_count > 1 and seed_policy:
                raise ValueError("Multiple initial combinations cannot be combined with a fixed seed_policy")
            source_dir = initial_programs_dir(initial_run) if initial_run else None
            seed_first = options["search"].get("seed_first_combination")
            seed_gen_all = bool(options["search"].get("seed_generator_all_initials", False))
            summary["initial_action"] = ("imported" if source_dir is not None else
                                          "seed_policy" if seed_policy else
                                          ("hybrid_seed_i1" if seed_first and initial_count > 1 else
                                           ("seed_policy" if seed_first else "i1")))
            if source_dir is not None:
                summary["initial_programs_dir"] = str(source_dir)
                print(f"[search] initial_programs_dir={source_dir}", flush=True)
            initial_results = []
            initial_duplicates = {}
            for i in range(initial_count):
                name = "000_initial" if i == 0 else f"initial_{i+1:03d}"
                node_source = source_dir
                if source_dir is not None and i > 0:
                    node_source = Path(initial_run).resolve() / "nodes" / name / "programs"
                    if not all((node_source / f"{role}.py").is_file() for role in problem.roles):
                        raise ValueError(f"Initial run lacks archived combination {name}: {node_source}")
                combo_seed = seed_policy
                if node_source is None and combo_seed is None and i == 0 and seed_first:
                    combo_seed = seed_first
                root_store = RunStore(store.path / "nodes" / name)
                programs = {}
                try:
                    for role in problem.roles:
                        role_seed = combo_seed
                        if node_source is None and role_seed is None and i > 0 and seed_gen_all and seed_first and role == "generator":
                            role_seed = seed_first
                        role_div_note = (
                            (
                                f"Initial candidate #{i+1} of {initial_count}: propose a structurally distinct, concise (<150 lines) "
                                f"candidate-generation principle different from prior initializations; avoid repeating the same simple rule."
                                if role == "generator"
                                else f"Initial candidate #{i+1} of {initial_count}: propose a structurally distinct, concise (<150 lines) "
                                     f"scoring principle different from prior initializations; avoid repeating the same simple formula."
                            )
                            if (initial_count > 1 and i > 0 and node_source is None and role_seed is None)
                            else None
                        )
                        try:
                            programs[role] = problem.initial_module(
                                role, programs, node_source, role_seed,
                                provider, config, root_store, diversity_note=role_div_note
                            )
                        except TypeError:
                            programs[role] = problem.initial_module(
                                role, programs, node_source, role_seed,
                                provider, config, root_store
                            )
                    cases = problem.evaluate(root_store, instances, config, programs, options)
                    if not all(c["metrics"]["valid_execution"] and c["metrics"]["objective"] is not None for c in cases):
                        if i == 0 or not initial_results:
                            raise ValueError(f"Initial combination {name} failed execution")
                        print(f"[search] initial combination {name} had invalid execution; skipping to preserve diverse pool", flush=True)
                        continue
                except ContractError:
                    if i == 0 or not initial_results:
                        raise
                    print(f"[search] initial combination {name} failed generation contract; skipping to preserve diverse pool", flush=True)
                    continue
                key = problem.behavior_key(cases)
                if key is not None:
                    initial_duplicates[name] = behaviors.get(key)
                    behaviors.setdefault(key, name)
                cache[name] = NodeResult(programs, strip_case_traces(cases))
                known.setdefault(pair_key(programs), name)
                initial_results.append({"node": name, "cases": [c["metrics"] for c in cases],
                                        "reward": problem.reward(cases, options)})
                print_objectives(f"initial combination ({name})", initial_results[-1]["cases"])
            if retention_instances and source_dir is not None and initial_count > 1:
                elite = initial_results[0]["node"]
                # Anchor retention gate strictly to the primary root (000_initial) to prevent
                # non-transitive baseline drift across sequential multi-root checks.
                root_ret = retention_metrics(store, elite, cache[elite].programs, retention_instances,
                                             config, summary, problem, options)
                for row in initial_results[1:]:
                    cand_node = row["node"]
                    if not problem.compare(cache[elite].cases, cache[cand_node].cases, options)["accepted"]:
                        continue
                    cand_ret = retention_metrics(store, cand_node, cache[cand_node].programs, retention_instances,
                                                 config, summary, problem, options)
                    gate = retention_admission(
                        root_ret, cand_ret,
                        options["search"].get("retention_max_mean_drop", 0.0),
                        max_cluster_drop=options["search"].get("retention_max_cluster_drop"),
                        cluster_labels=retention_cluster_labels,
                    )
                    if gate["allowed"]:
                        elite = cand_node
            else:
                elite = max(initial_results, key=lambda row: row["reward"])["node"]
                if retention_instances:
                    retention_metrics(store, elite, cache[elite].programs, retention_instances,
                                      config, summary, problem, options)
            summary["initial"] = initial_results[0]["cases"]
            summary["initial_combinations"] = initial_results
            tree = ProgramSearch(initial_results[0]["node"], initial_results[0]["reward"], options["search"])
            tree.nodes[initial_results[0]["node"]].behavior_duplicate_of = initial_duplicates.get(initial_results[0]["node"])
            if initial_count > 1:
                first = tree.root
                tree.root = LineageNode("__virtual_root__", None)
                tree.virtual_root = True
                first.parent = tree.root
                first.depth = 0
                tree.root.add_child(first)
                for row in initial_results[1:]:
                    node = LineageNode(row["node"], row["reward"], tree.root)
                    node.depth = 0
                    node.behavior_duplicate_of = initial_duplicates.get(row["node"])
                    tree.root.add_child(node)
                    tree.nodes[node.name] = node
                tree.root.visits = len(initial_results)
            archive.save(tree, elite, cache, summary)
        else:
            print_objectives(f"resumed elite ({elite})", [c["metrics"] for c in cache[elite].cases])
            if retention_instances:
                retention_metrics(store, elite, cache[elite].programs, retention_instances,
                                  config, summary, problem, options)
        # Initialize or restore ParetoArchive & Multi-Fidelity Racing Evaluator.
        v4c = options.get("v4c") or {}
        pareto_mode = v4c.get("archive_mode") == "pareto"
        include_latency = bool(v4c.get("include_latency", False))
        pareto_archive = (
            ParetoArchive.from_snapshot(summary["pareto_archive"])
            if summary.get("pareto_archive")
            else ParetoArchive(
                cvar_alpha=float(v4c.get("cvar_alpha", 0.10)),
                latency_cap_ms=float(v4c.get("latency_cap_ms", 500.0)),
                include_latency=include_latency,
                parent_mean_floor_gap=float(v4c.get("parent_mean_floor_gap", 0.025)),
                seed=int(options["search"].get("seed", 2026)),
            )
        )
        cvar_alpha = float(v4c.get("cvar_alpha", 0.10))
        refinement_cfg = options["search"].get("refinement", {})
        refinement_enabled = refinement_cfg.get("enabled", False)
        refinement_anchor = "000_initial"
        if refinement_enabled and (not summary.get("initial_run") or refinement_anchor not in cache or not pareto_mode):
            raise ValueError("Refinement controls require Pareto Stage-2 warm start with 000_initial anchor")

        def _refinement_groups(rows, entry=None):
            if not refinement_enabled:
                return None
            from .refinement import group_comparison
            values = lambda cs: {c["metrics"]["instance_id"]: c["metrics"]["objective"] for c in cs}
            comparison = group_comparison(values(rows), values(cache[refinement_anchor].cases),
                                          refinement_cfg["base_instance_ids"], refinement_cfg["max_base_mean_drop"],
                                          mode=refinement_cfg.get("base_preservation", "hard"),
                                          penalty_weight=refinement_cfg.get("base_penalty_weight", 1.))
            if entry is not None:
                entry["refinement_groups"] = comparison
                entry["refinement_base_failed"] = not comparison["allowed"]
                entry["refinement_soft_penalty"] = comparison["soft_penalty"]
                if pareto_archive.hv_history and pareto_archive.hv_history[-1]["node"] == entry["node"]:
                    pareto_archive.hv_history[-1].update(
                        hv_3d=pareto_archive.current_hypervolume_3d(),
                        hv_2d_mean_cvar=pareto_archive.current_hypervolume_2d(),
                        front_size=len(pareto_archive.front_nodes()))
            return comparison

        def _soft_penalty(rows):
            comparison = _refinement_groups(rows)
            return comparison["soft_penalty"] if comparison else 0.

        def _retention_summary(node_name: str, dev_entry: dict, ret_rows: list[dict]) -> dict:
            n_ret = len(ret_rows)
            n_dev = len(instances)
            all_valid = bool(ret_rows) and all(
                bool(m.get("valid_execution")) and m.get("objective") is not None for m in ret_rows
            )
            vals = [
                float(m["objective"]) if (m.get("valid_execution") and m.get("objective") is not None) else 0.0
                for m in ret_rows
            ]
            ret_mean = sum(vals) / n_ret if n_ret else 0.0
            ret_cvar10 = compute_cvar(vals, alpha=cvar_alpha) if n_ret else 0.0
            ret_worst = min(vals) if vals else 0.0
            dev_mean = float(dev_entry.get("mean", 0.0))
            dev_cvar10 = float(dev_entry.get("cvar10", 0.0))
            combined_mean = (
                (n_dev * dev_mean + n_ret * ret_mean) / (n_dev + n_ret)
                if (n_dev + n_ret) > 0
                else dev_mean
            )
            # In Stage 2 (warm-started from initial_run), dev60 contains arm-specific hard/adversarial
            # streams; judge elite generalization strictly on the 144-instance unseen retention split
            # so dev60 overfitting cannot displace higher-generalizing policies.
            if summary.get("initial_run") and n_ret > 0:
                raw_gen_score = ret_mean + 0.15 * ret_cvar10
            else:
                raw_gen_score = combined_mean + 0.15 * ret_cvar10
            penalty = float(dev_entry.get("refinement_soft_penalty", 0.))
            gen_score = raw_gen_score - penalty
            return {
                "node": node_name,
                "all_valid": all_valid,
                "dev_mean": round(dev_mean, 6),
                "dev_cvar10": round(dev_cvar10, 6),
                "ret_mean": round(ret_mean, 6),
                "ret_cvar10": round(ret_cvar10, 6),
                "ret_worst": round(ret_worst, 6),
                "combined_mean": round(combined_mean, 6),
                "generalization_score": round(gen_score, 6),
                "raw_generalization_score": round(raw_gen_score, 6),
                "ordinary_base_soft_penalty": penalty,
            }

        if not pareto_archive.entries:
            cur_budget = archive.budget(summary)
            for node_name, node_res in cache.items():
                if len(node_res.cases) == len(instances):
                    pareto_archive.add(
                        node_name,
                        node_res.cases,
                        total_tokens=int(cur_budget.get("total_tokens") or 0),
                        evaluated_episodes=int(cur_budget.get("total_evaluated_episodes") or 0),
                        fidelity="full",
                    )
            if pareto_mode and not retention_instances and pareto_archive.knee_elite():
                elite = pareto_archive.knee_elite()["node"]
            summary["pareto_archive"] = pareto_archive.snapshot()
        if pareto_mode and retention_instances and elite in pareto_archive.entries:
            ret_ver = summary.setdefault("retention_verified", {})
            init_ret = retention_metrics(
                store, elite, cache[elite].programs, retention_instances, config, summary, problem, options
            )
            elite_rs = _retention_summary(elite, pareto_archive.entries[elite], init_ret)
            ret_ver[elite] = elite_rs
            max_drop_init = max(0.015, float(options["search"].get("retention_max_mean_drop", 0.0)))
            for node_name in list(pareto_archive.entries):
                if node_name == elite or node_name not in cache:
                    continue
                if node_name in summary.get("retention", {}):
                    cand_ret = summary["retention"][node_name]
                    cand_rs = _retention_summary(node_name, pareto_archive.entries[node_name], cand_ret)
                    if (not cand_rs["all_valid"]) or (cand_rs["ret_mean"] < elite_rs["ret_mean"] - max_drop_init):
                        pareto_archive.entries[node_name]["retention_rejected"] = True
                    else:
                        ret_ver[node_name] = cand_rs
            summary["pareto_archive"] = pareto_archive.snapshot()
        if refinement_enabled:
            for node_name, entry in pareto_archive.entries.items():
                if node_name in cache:
                    _refinement_groups(cache[node_name].cases, entry)
        mf_cfg = v4c.get("multifidelity") or {}
        mf_eval = (
            MultiFidelityEvaluator(
                instances,
                fast_cases=int(mf_cfg.get("fast_cases", 24)),
                confidence_z=float(mf_cfg.get("confidence_z", 1.65)),
                min_full_evals=int(mf_cfg.get("min_full_evals", 4)),
                cvar_alpha=cvar_alpha,
                latency_cap_ms=float(v4c.get("latency_cap_ms", 500.0)),
                include_latency=include_latency,
                seed=int(options["search"].get("seed", 2026)),
            )
            if mf_cfg.get("enabled", False) and len(instances) > int(mf_cfg.get("fast_cases", 24))
            else None
        )
        bc_cfg = v4c.get("bilevel_cmaes") or {}
        last_cmaes_iter = -999
        cmaes_calls_used = sum(
            1 for ev in summary.get("events", [])
            if ev.get("bilevel_cmaes") or ev.get("bilevel_cmaes_scorer")
        )
        # 2.6 Two-stage pre-evaluation deduplication (AST canonical hash + fast k-case behavioral probe)
        dedup_cfg = options["search"].get("pre_eval_dedup") or {}
        pre_dedup_enabled = bool(dedup_cfg.get("enabled", True)) and options.get("problem", "packing_3d") == "packing_3d"
        probe_k = int(dedup_cfg.get("probe_cases", 3))
        probe_indices = (
            select_probe_indices(instances, probe_k)
            if (pre_dedup_enabled and probe_k > 0 and len(instances) > max(probe_k + 2, 6))
            else []
        )
        probe_instances = [instances[i] for i in probe_indices]
        canonical_known = (
            {canonical_pair_key(progs): n for n, (progs, _) in cache.items()}
            if pre_dedup_enabled else {}
        )
        probe_known = {}
        if probe_indices:
            for n, (_, n_cases) in cache.items():
                if len(n_cases) == len(instances):
                    pfp = probe_fingerprint(n_cases, probe_indices)
                    if pfp is not None:
                        probe_known.setdefault(pfp, n)

        # 3. Select -> feedback -> generate -> evaluate -> accept -> checkpoint.
        total = options["search"]["iterations"]
        max_llm = options["search"].get("max_llm_responses")
        max_eps = options["search"].get("max_evaluated_episodes")
        max_toks = options["search"].get("max_total_tokens")
        stop_reason = "iterations_completed"
        has_budget_limits = max_llm is not None or max_eps is not None or max_toks is not None
        for index in range(len(summary["events"]), total):
            budget_stop = _budget_exceeded_reason(archive, summary, max_llm, max_eps, max_toks)
            if budget_stop is not None:
                stop_reason = budget_stop
                break
            pareto_sel_info = None
            eligible_parents = [
                n for n in cache
                if n in tree.nodes and not tree.nodes[n].behavior_duplicate_of
                and len(cache[n].cases) == len(instances)
            ]
            if pareto_archive.entries and eligible_parents:
                p_name, pareto_sel_info = pareto_archive.select_parent_tchebycheff(
                    eligible_parents, iteration=index,
                )
                parent = tree.nodes[p_name]
            else:
                fallback_pool = eligible_parents or list(tree.nodes.keys())
                best_p = max(fallback_pool, key=lambda n: (float(tree.nodes[n].reward or 0.0), n))
                parent = tree.nodes[best_p]
            refinement_parent_info = None
            if refinement_enabled:
                from .refinement import select_refinement_parent
                selected, refinement_parent_info = select_refinement_parent(
                    parent.name, refinement_anchor, elite, pareto_archive.entries, summary["events"], index, refinement_cfg)
                parent = tree.nodes[selected]
            module_pool = ModulePool(cache, tree, excluded_pairs=pruned_sigs.keys())
            parent_programs, parent_cases = cache[parent.name]
            parent_values = [c["metrics"]["objective"] for c in parent_cases]
            parent_store = RunStore(store.path/"nodes"/parent.name)
            full = problem.load_feedback(parent_store, parent_cases, config, options)
            replay_evidence = None
            if (options["search"].get("replay_guidance", {}).get("enabled", False) and
                    options["search"].get("module_selection") != "round_robin"):
                replay_evidence = problem.replay_guidance(parent_store.path / "replay_guidance",
                    parent, cache, instances, config, {**options, "replay_feedback": full})
                if max_eps is not None:
                    post_replay_stop = _budget_exceeded_reason(archive, summary, max_llm, max_eps, max_toks)
                    if post_replay_stop is not None:
                        stop_reason = post_replay_stop
                        break
            unlock_iters = (options["search"].get("role_unlock_iters") or {}) if not summary.get("initial_run") else {}
            active_roles = [r for r in options["roles"] if index >= int(unlock_iters.get(r, 0))] or list(options["roles"])
            ce_role = _infer_counterexample_role(
                parent_cases, options.get("challenge_evidence"), parent_programs, config, active_roles
            )
            role = (active_roles[index % len(active_roles)]
                    if options["search"].get("module_selection") == "round_robin"
                    else tree.select_module(parent, active_roles, full,
                                            preferred_role=problem.module_hint(parent, full),
                                            replay_role=(replay_evidence or {}).get("selected_role"),
                                            counterexample_role=ce_role))
            if role not in active_roles:
                raise ValueError(f"Problem selected an unavailable search module: {role!r}")
            is_anti_starve = ((getattr(tree, "last_role_decision", None) or {}).get("gate_tier")
                              == "tier1_anti_starvation_probe")
            plan = plan_evolution_action(
                parent, role, tree, cache, index, module_pool,
                feedback=full, replay=replay_evidence,
                events=summary["events"], action_selector=problem.action_selector(),
                allow_r1=not is_anti_starve,
            )
            name = f"{index+1:03d}_{role}"
            child_store = RunStore(store.path/"nodes"/name)
            sent = problem.prepare_feedback(full, parent, role, elite, summary["events"], cache,
                                            config, options, replay_evidence)
            child_store.json("feedback.sent.json", sent)
            codes = {r:p.read_text(encoding="utf-8") for r,p in parent_programs.items()}
            child_programs = {r: child_store.text(f"programs/{r}.py", code)
                              for r, code in codes.items() if r != role}
            event = {"node": name, "parent": parent.name, "role": role, "outcome": None,
                     "elite_before": elite, "accepted": False, "search_plan": plan,
                     "role_selection_decision": getattr(tree, "last_role_decision", None),
                     "parent_modules": module_pool.describe(parent_programs),
                     "parent_objective_mean": (sum(parent_values) / len(parent_values)
                                               if parent_values and all(v is not None for v in parent_values) else None),
                     "llm_generation": plan["operator"] != "r1"}
            if refinement_parent_info is not None:
                event["refinement_parent_selection"] = refinement_parent_info
            if replay_evidence is not None:
                event["replay_guidance"] = replay_evidence
            print(f"[search] {index+1}/{total}: parent={parent.name}, depth={parent.depth}, edit={role}, action={plan['operator']}; "
                  f"other_modules={','.join(child_programs)}", flush=True)
            if event.get("role_selection_decision"):
                rsd = event["role_selection_decision"]
                print(
                    f"[role-bandit] {rsd['reason']}; prod={rsd.get('d_prod')}; "
                    f"visits={rsd.get('visits')}; starve={rsd.get('starve_gaps')}",
                    flush=True,
                )
            if plan.get("action_decision"):
                print(f"[action] {plan['action_decision']['reason']}", flush=True)
            round_metrics = []
            collaboration_cases = None
            draft_eval_episodes = 0
            revised_eval_episodes = 0
            promoted_episodes = 0
            secondary_budget_stop = None
            try:
                if plan["operator"] == "r1":
                    donor_code = cache[plan["donor"]].programs[role].read_text(encoding="utf-8")
                    child_programs[role] = child_store.text(f"programs/{role}.py", donor_code)
                else:
                    context = operator_context(plan, role, cache, int(options["search"].get("operator_context_chars", 3500)))
                    context["peer_code_chars"] = int(options["search"].get("peer_code_chars", 3200))
                    if refinement_enabled and refinement_cfg.get("local_repair", {}).get("enabled"):
                        context["local_refinement"] = refinement_cfg["local_repair"]
                        context["anchor_scorer_code"] = cache[refinement_anchor].programs["scorer"].read_text(encoding="utf-8")
                    gen_provider = (
                        _BudgetCheckedProvider(
                            provider,
                            lambda: _budget_exceeded_reason(archive, summary, max_llm, max_eps, max_toks),
                        )
                        if has_budget_limits else provider
                    )
                    child_programs[role] = problem.generate(role, codes, sent, context, gen_provider, config, child_store)
                reviewer = problem.reviewer(role, problem.roles)
                collab = options["collaboration"]
                mode = collab.get("mode", "full" if collab.get("enabled", False) else "single")
                past_events = [*summary["events"], *summary.get("provider_failures", [])]
                used = sum(bool(e.get("collaboration", {}).get("review_started")) for e in past_events)
                exploration_review_used = any(
                    bool(e.get("collaboration", {}).get("review_started"))
                    and e.get("collaboration", {}).get("review_reason") == "seeded_exploration"
                    for e in past_events
                )
                draft_key = pair_key(child_programs)
                draft_canon_key = canonical_pair_key(child_programs) if pre_dedup_enabled else None
                draft_modules = module_pool.describe(child_programs, name)
                draft_sig = _role_pair_sig(draft_modules, problem.roles)
                mf_res = None
                pre_dedup_hit = None
                if draft_key not in known and (draft_sig is None or draft_sig not in pruned_sigs) and pre_dedup_enabled:
                    if draft_canon_key in canonical_known:
                        matched_n = canonical_known[draft_canon_key]
                        pre_dedup_hit = ("ast_duplicate", matched_n)
                        event["pre_eval_dedup"] = {
                            "stage": "ast_canonical_duplicate",
                            "probe_episodes": 0,
                            "matched_node": matched_n,
                        }
                    elif probe_instances:
                        probe_store = RunStore(child_store.path / "probe_dedup")
                        probe_res = problem.evaluate(
                            probe_store, probe_instances, config, child_programs, options,
                            record_traces=False, write_artifacts=False,
                        )
                        pfp = probe_fingerprint(probe_res)
                        event["pre_eval_dedup"] = {
                            "stage": "probe_passed",
                            "probe_episodes": len(probe_instances),
                            "probe_indices": probe_indices,
                            "fingerprint": pfp,
                        }
                        if pfp is not None and pfp in probe_known:
                            matched_n = probe_known[pfp]
                            pre_dedup_hit = ("probe_duplicate", matched_n)
                            event["pre_eval_dedup"].update(
                                stage="probe_behavior_duplicate",
                                matched_node=matched_n,
                            )
                if draft_key in known or (draft_sig is not None and draft_sig in pruned_sigs) or pre_dedup_hit is not None:
                    if reviewer:
                        event["collaboration"] = {
                            "mode": mode, "review_started": False,
                            "review_reason": pre_dedup_hit[0] if pre_dedup_hit is not None else "duplicate_draft",
                            "reviews_used_before": used,
                            "exploration_review_used_before": exploration_review_used,
                            "draft_evaluated_episodes": 0, "revised_evaluated_episodes": 0,
                            "selection_re_evaluations": 0, "extra_evaluated_episodes": 0,
                        }
                else:
                    should_review, review_reason = False, "direct_pool_swap" if plan["operator"] == "r1" else "no_reviewer"
                    draft_store = RunStore(child_store.path / "collaboration/draft_evaluation")
                    if plan["operator"] != "r1" and reviewer:
                        if mode == "adaptive":
                            if mf_eval is not None:
                                mf_res = mf_eval.evaluate_two_stage(
                                    lambda sub: problem.evaluate(
                                        _mf_stage_store(draft_store.path, sub, mf_eval),
                                        sub, config, child_programs, options,
                                    ),
                                    pareto_archive,
                                )
                                draft_eval_episodes = mf_res["evaluated_episodes"]
                                event["multifidelity"] = {
                                    "fidelity": mf_res["fidelity"],
                                    "promoted": mf_res["promoted"],
                                    "evaluated_episodes": mf_res["evaluated_episodes"],
                                    "saved_episodes": mf_res["saved_episodes"],
                                    "decision": mf_res["decision"],
                                }
                                collaboration_cases = mf_res["cases"]
                                if mf_res["promoted"]:
                                    _promote_mf_artifacts(
                                        draft_store.path, mf_eval.fast_indices, mf_eval.remaining_indices,
                                        draft_store.path, collaboration_cases,
                                    )
                            else:
                                collaboration_cases = problem.evaluate(draft_store, instances, config, child_programs, options)
                                draft_eval_episodes = len(instances)
                        if mf_res is not None and not mf_res["promoted"]:
                            should_review, review_reason = False, "multifidelity_fast_pruned"
                        else:
                            should_review, review_reason = review_decision(
                                {**collab, "mode": mode}, index, total, options["search"]["seed"],
                                collaboration_cases or [], parent_cases, replay_evidence, used,
                                exploration_review_used=exploration_review_used)
                        if should_review and has_budget_limits:
                            pre_review_stop = _budget_exceeded_reason(
                                archive, summary, max_llm, max_eps, max_toks,
                                pending_episodes=draft_eval_episodes,
                            )
                            if pre_review_stop is not None:
                                should_review = False
                                review_reason = f"budget_exhausted:{pre_review_stop}"
                                secondary_budget_stop = pre_review_stop
                    if reviewer:
                        event["collaboration"] = {
                            "mode": mode, "review_started": False,
                            "review_reason": review_reason, "reviews_used_before": used,
                            "exploration_review_used_before": exploration_review_used,
                        }
                    if should_review:
                        draft = child_programs[role].read_text(encoding="utf-8")
                        child_store.text(f"collaboration/{role}.draft.py", draft)
                        event["collaboration"].update(reviewer=reviewer, draft_saved=True, review_started=True)
                        review_context = ({**context, "draft_evaluation": _build_draft_evidence(collaboration_cases, parent_cases, review_reason)}
                                          if mode == "adaptive" and collaboration_cases is not None else context)
                        review = problem.review(reviewer, role, draft, codes, sent, review_context, provider, config, child_store)
                        pre_revision_stop = (
                            _budget_exceeded_reason(
                                archive, summary, max_llm, max_eps, max_toks,
                                pending_episodes=draft_eval_episodes,
                            )
                            if has_budget_limits else None
                        )
                        revised_path = None
                        revised = None
                        if pre_revision_stop is not None:
                            secondary_budget_stop = pre_revision_stop
                            event["collaboration"].update(
                                review_saved=True, revised=False, selected="draft",
                                revision_skipped_reason=f"budget_exhausted:{pre_revision_stop}",
                            )
                        else:
                            revision_store = RunStore(child_store.path/"collaboration/revision")
                            rev_provider = (
                                _BudgetCheckedProvider(
                                    provider,
                                    lambda: _budget_exceeded_reason(
                                        archive, summary, max_llm, max_eps, max_toks,
                                        pending_episodes=draft_eval_episodes,
                                    ),
                                )
                                if has_budget_limits else provider
                            )
                            try:
                                revised_path = problem.generate(role, codes, sent, context, rev_provider, config, revision_store,
                                                                draft_code=draft, peer_review=review)
                                revised = revised_path.read_text(encoding="utf-8")
                                event["collaboration"].update(review_saved=True, revised=True)
                            except _SecondaryBudgetExhausted as exc:
                                secondary_budget_stop = exc.reason
                                event["collaboration"].update(
                                    review_saved=True, revised=False, selected="draft",
                                    revision_skipped_reason=f"budget_exhausted:{exc.reason}",
                                )
                        if revised is not None and revised != draft:
                            if collaboration_cases is None:
                                draft_cases = problem.evaluate(draft_store, instances, config, child_programs, options)
                                draft_eval_episodes = len(instances)
                            else:
                                draft_cases = collaboration_cases
                            revised_programs = {**child_programs, role: revised_path}
                            revised_key = pair_key(revised_programs)
                            if revised_key in known:
                                revised_cases = cache[known[revised_key]].cases
                                revised_eval_episodes = 0
                            else:
                                revised_store = RunStore(child_store.path / "collaboration/revised_evaluation")
                                revised_cases = problem.evaluate(revised_store, instances, config, revised_programs, options)
                                revised_eval_episodes = len(instances)
                            draft_score = problem.reward(draft_cases, options) - _soft_penalty(draft_cases)
                            revised_score = problem.reward(revised_cases, options) - _soft_penalty(revised_cases)
                            selected = "revised" if revised_score > draft_score else "draft"
                            if selected == "revised":
                                child_programs[role] = child_store.text(f"programs/{role}.py", revised)
                                problem.promote_revision(role, revision_store, child_store)
                                if revised_key not in known:
                                    _promote_eval_artifacts(revised_store.path, child_store.path)
                                    collaboration_cases = revised_cases
                                    promoted_episodes = len(instances)
                            else:
                                _promote_eval_artifacts(draft_store.path, child_store.path)
                                collaboration_cases = draft_cases
                                promoted_episodes = len(instances)
                            event["collaboration"].update(
                                selected=selected,
                                draft_reward=draft_score,
                                revised_reward=revised_score,
                                draft_evaluated_episodes=draft_eval_episodes,
                                revised_evaluated_episodes=revised_eval_episodes,
                                selection_re_evaluations=0,
                                extra_evaluated_episodes=draft_eval_episodes + revised_eval_episodes - promoted_episodes,
                            )
                        else:
                            if collaboration_cases is not None:
                                _promote_eval_artifacts(draft_store.path, child_store.path)
                                promoted_episodes = len(instances)
                            event["collaboration"].update(
                                selected=event["collaboration"].get("selected", "unchanged"),
                                draft_evaluated_episodes=draft_eval_episodes,
                                revised_evaluated_episodes=0,
                                selection_re_evaluations=0,
                                extra_evaluated_episodes=draft_eval_episodes - promoted_episodes,
                            )
                    elif reviewer:
                        if collaboration_cases is not None and (mf_res is None or mf_res["promoted"]):
                            _promote_eval_artifacts(draft_store.path, child_store.path)
                            promoted_episodes = len(instances)
                        event["collaboration"].update(
                            draft_evaluated_episodes=draft_eval_episodes,
                            revised_evaluated_episodes=0,
                            selection_re_evaluations=0,
                            extra_evaluated_episodes=draft_eval_episodes - promoted_episodes,
                        )
                event["child_modules"] = module_pool.describe(child_programs, name)
                if pareto_sel_info is not None:
                    event["pareto_parent_selection"] = pareto_sel_info
                # Note: Bilevel CMA-ES now runs post-evaluation selectively on competitive/Pareto nodes
                # so (1) bad/duplicate G edits never waste CMA-ES compute and (2) G cannot steal credit for S tuning.
                high_epi = bool((replay_evidence or {}).get("mean_effects", {}).get("high_epistasis"))

                key = pair_key(child_programs)
                child_sig = _role_pair_sig(event["child_modules"], problem.roles)
                if pre_dedup_hit is not None:
                    hit_outcome, duplicate = pre_dedup_hit
                    event.update(outcome=hit_outcome, duplicate_of=duplicate, reward=tree.nodes[duplicate].reward)
                    round_metrics = [c["metrics"] for c in cache[duplicate].cases]
                    tree.record(parent, role, tree.nodes[duplicate].reward,
                                action=plan["operator"], outcome=hit_outcome)
                elif key in known:
                    duplicate = known[key]
                    event.update(outcome="duplicate", duplicate_of=duplicate)
                    round_metrics = [c["metrics"] for c in cache[duplicate].cases]
                    tree.record(parent, role, tree.nodes[duplicate].reward,
                                action=plan["operator"], outcome="duplicate")
                elif child_sig is not None and child_sig in pruned_sigs:
                    pr_info = pruned_sigs[child_sig]
                    event.update(outcome="duplicate", duplicate_of=pr_info["node"], reward=pr_info["reward"])
                    tree.record(parent, role, pr_info["reward"],
                                action=plan["operator"], outcome="duplicate")
                else:
                    if collaboration_cases is not None:
                        child_cases = collaboration_cases
                    elif mf_eval is not None:
                        mf_res = mf_eval.evaluate_two_stage(
                            lambda sub: problem.evaluate(
                                _mf_stage_store(child_store.path, sub, mf_eval),
                                sub, config, child_programs, options,
                            ),
                            pareto_archive,
                        )
                        event["multifidelity"] = {
                            "fidelity": mf_res["fidelity"],
                            "promoted": mf_res["promoted"],
                            "evaluated_episodes": mf_res["evaluated_episodes"],
                            "saved_episodes": mf_res["saved_episodes"],
                            "decision": mf_res["decision"],
                        }
                        child_cases = mf_res["cases"]
                        if mf_res["promoted"]:
                            _promote_mf_artifacts(
                                child_store.path, mf_eval.fast_indices, mf_eval.remaining_indices,
                                child_store.path, child_cases,
                            )
                        elif "collaboration" in event:
                            prev_extra = int(event["collaboration"].get("extra_evaluated_episodes") or 0)
                            event["collaboration"]["extra_evaluated_episodes"] = prev_extra + mf_res["evaluated_episodes"]
                    else:
                        child_cases = problem.evaluate(child_store, instances, config, child_programs, options)
                    round_metrics = [c["metrics"] for c in child_cases]
                    child_reward = problem.reward(child_cases, options)
                    valid = all(c["metrics"]["valid_execution"] for c in child_cases)
                    if mf_res is not None and not mf_res["promoted"]:
                        if child_sig is not None:
                            pruned_sigs[child_sig] = {"node": name, "reward": float(child_reward or 0.0)}
                        event.update(outcome="fast_pruned", reward=child_reward,
                                     cases=[c["metrics"] for c in child_cases])
                        tree.record(parent, role, child_reward, None,
                                    action=plan["operator"], outcome="fast_pruned", allow_positive_gain=not refinement_enabled)
                    else:
                        duplicate_of = None
                        if valid:
                            trajectory_key = problem.behavior_key(child_cases)
                            duplicate_of = behaviors.get(trajectory_key) if trajectory_key is not None else None
                            if duplicate_of is None and trajectory_key is not None:
                                behaviors[trajectory_key] = name
                        outcome = ("behavior_duplicate" if duplicate_of is not None
                                   else ("tree_node" if valid else "execution_error"))
                        event.update(outcome=outcome, reward=child_reward,
                                     cases=[c["metrics"] for c in child_cases],
                                     parent_comparison=problem.compare(parent_cases, child_cases, options))
                        if duplicate_of is not None:
                            event["behavior_duplicate_of"] = duplicate_of
                        group_result = _refinement_groups(child_cases)
                        if group_result is not None:
                            event["refinement_groups"] = group_result
                            event["raw_reward"] = child_reward
                            child_reward -= group_result["soft_penalty"]
                            event["reward"] = child_reward
                        tree.record(parent, role, child_reward, name if valid else None,
                                    action=plan["operator"], outcome=outcome,
                                    allow_positive_gain=group_result is None or group_result["allowed"])
                        if valid:
                            known[key] = name
                            if pre_dedup_enabled:
                                canonical_known.setdefault(canonical_pair_key(child_programs), name)
                                if probe_indices:
                                    pfp_full = probe_fingerprint(child_cases, probe_indices)
                                    if pfp_full is not None:
                                        probe_known.setdefault(pfp_full, name)
                            cache[name] = NodeResult(child_programs, strip_case_traces(child_cases))
                            if duplicate_of is not None:
                                tree.nodes[name].behavior_duplicate_of = duplicate_of
                                # Reclaim heavy disk traces immediately for behavior-duplicate children (keep tiny evaluations/)
                                if (child_store.path / "cases").is_dir():
                                    for tr_dir in (child_store.path / "cases").glob("*/traces"):
                                        shutil.rmtree(tr_dir, ignore_errors=True)
                                if pareto_mode:
                                    event["elite_comparison"] = {
                                        "accepted": False,
                                        "reason": "behavior_duplicate_skipped",
                                        "pareto_front_size": len(pareto_archive.front_nodes(exclude_retention_rejected=True)),
                                        "hv_2d_mean_cvar": round(pareto_archive.current_hypervolume_2d(), 6),
                                        "hv_3d": round(pareto_archive.current_hypervolume_3d(), 6),
                                        "elite": elite,
                                    }
                                    event["accepted"] = False
                                    summary["pareto_archive"] = pareto_archive.snapshot()
                            else:
                                cur_budget = archive.budget(summary)
                                p_entry = pareto_archive.add(
                                    name,
                                    child_cases,
                                    total_tokens=int(cur_budget.get("total_tokens") or 0),
                                    evaluated_episodes=int(cur_budget.get("total_evaluated_episodes") or 0),
                                    fidelity="full",
                                )
                                _refinement_groups(child_cases, p_entry)
                                event["multi_objective"] = {
                                    k: p_entry[k]
                                    for k in ("mean", "cvar10", "worst", "p95_step_latency_ms", "norm_latency", "valid_rate")
                                }
                            if duplicate_of is None and pareto_mode:
                                stage2_ret_filter = bool(refinement_enabled or summary.get("initial_run"))
                                front_list = pareto_archive.front_nodes(
                                    exclude_retention_rejected=True,
                                    exclude_retention_failed=stage2_ret_filter,
                                )
                                front_names = {f["node"] for f in front_list}
                                best_front_mean = max((pareto_archive._penalized_mean(f) for f in front_list), default=0.0)
                                on_front = name in front_names
                                # Symmetric progress signal: entering 2D Pareto front strictly ahead of parent credits role bandit
                                parent_entry = pareto_archive.entries.get(parent.name) or {}
                                strict_pareto_gain = (
                                    float(p_entry["mean"]) > float(parent_entry.get("mean", 0.0)) + 1e-4
                                    or float(p_entry["cvar10"]) > float(parent_entry.get("cvar10", 0.0)) + 1e-4
                                )
                                if on_front and duplicate_of is None and strict_pareto_gain and hasattr(tree, "mark_role_progress"):
                                    if (refinement_cfg.get("base_preservation") != "soft" or
                                            float(p_entry["mean"]) + .15 * float(p_entry["cvar10"]) - float(p_entry.get("refinement_soft_penalty", 0.))
                                            > float(parent_entry.get("mean", 0.)) + .15 * float(parent_entry.get("cvar10", 0.)) - float(parent_entry.get("refinement_soft_penalty", 0.)) + 1e-4):
                                        tree.mark_role_progress(role)
                                # Selective post-evaluation 0-LLM orthogonal inner CMA-ES calibration
                                # Progress-aware budget pacing prevents exhausting all CMA-ES calls on
                                # weak early iterations and reserves budget for late-stage breakthroughs.
                                cmaes_interval = int(bc_cfg.get("cmaes_interval", bc_cfg.get("scorer_cmaes_interval", 3)))
                                max_cmaes_calls = int(bc_cfg.get("max_cmaes_calls", 12))
                                total_iters_cfg = max(1, int(options["search"].get("iterations", 100)))
                                cmaes_phase_cap = max(
                                    1,
                                    min(
                                        max_cmaes_calls,
                                        math.ceil(max_cmaes_calls * min(1.0, (index / total_iters_cfg + 0.15) / 1.05)),
                                    ),
                                )
                                scorer_near_front_gap = float(bc_cfg.get("scorer_near_front_gap", 0.030))
                                g_coadapt_eligible = (
                                    role == "generator"
                                    and bool(bc_cfg.get("on_generator_edit", True))
                                    and float(p_entry.get("valid_rate", 0.0)) >= 1.0 - 1e-9
                                    and (
                                        on_front
                                        or (high_epi and child_reward >= float(parent.reward or 0.0) - 0.015)
                                        or float(p_entry["mean"]) >= best_front_mean - scorer_near_front_gap
                                    )
                                )
                                s_polish_eligible = (
                                    role == "scorer"
                                    and bool(bc_cfg.get("on_pareto_scorer_edit", True))
                                    and (on_front or float(p_entry["mean"]) >= best_front_mean - scorer_near_front_gap)
                                )
                                if (
                                    (s_polish_eligible or g_coadapt_eligible)
                                    and duplicate_of is None
                                    and plan["operator"] != "r1"
                                    and bool(bc_cfg.get("enabled", False))
                                    and "scorer" in child_programs
                                    and options.get("problem", "packing_3d") == "packing_3d"
                                    and cmaes_calls_used < cmaes_phase_cap
                                    and (index - last_cmaes_iter) >= cmaes_interval
                                ):
                                    last_cmaes_iter = index
                                    cmaes_calls_used += 1
                                    bc_s_rep = coadapt_partner_bilevel(
                                        child_store.path / "bilevel_cmaes",
                                        child_programs,
                                        "scorer",
                                        instances,
                                        config,
                                        options["critic"]["height_penalty"],
                                        proxy_cases=int(bc_cfg.get("proxy_cases", 24)),
                                        val_cases=int(bc_cfg.get("val_cases", 24)),
                                        popsize=int(bc_cfg.get("popsize", 6)),
                                        max_iters=int(bc_cfg.get("max_iters", 3)),
                                        sigma0=float(bc_cfg.get("sigma0", 0.25)),
                                        trust_bound=float(bc_cfg.get("trust_bound", 1.25)),
                                        l2_reg=float(bc_cfg.get("l2_reg", 0.002)),
                                        cvar_lambda=float(bc_cfg.get("cvar_lambda", 0.30)),
                                        latency_lambda=float(bc_cfg.get("latency_lambda", 0.0)),
                                        min_improvement=float(bc_cfg.get("min_improvement", 0.002)),
                                        max_params=int(bc_cfg.get("max_params", 12)),
                                        cvar_alpha=cvar_alpha,
                                        latency_cap_ms=float(v4c.get("latency_cap_ms", 500.0)),
                                        seed=int(options["search"].get("seed", 2026)) + index * 53 + 17,
                                        base_reference=({c["metrics"]["instance_id"]: c["metrics"]["objective"]
                                            for c in cache[refinement_anchor].cases
                                            if c["metrics"]["instance_id"] in set(refinement_cfg["base_instance_ids"])}
                                            if refinement_enabled and refinement_cfg.get("base_preservation") == "soft" else None),
                                        base_penalty_weight=refinement_cfg.get("base_penalty_weight", 1.),
                                    )
                                    bc_s_rep["trigger_role"] = role
                                    bc_s_rep["cmaes_call_index"] = cmaes_calls_used
                                    event["bilevel_cmaes"] = {k: v for k, v in bc_s_rep.items() if k != "tuned_code"}
                                    if bc_s_rep.get("improved") and bc_s_rep.get("tuned_code"):
                                        verify_store = RunStore(child_store.path / "bilevel_cmaes/dev_verify")
                                        tuned_path = verify_store.text("programs/scorer.py", bc_s_rep["tuned_code"])
                                        tuned_progs = {**child_programs, "scorer": tuned_path}
                                        tuned_cases = problem.evaluate(verify_store, instances, config, tuned_progs, options)
                                        event["bilevel_cmaes"]["development_verification_episodes"] = len(tuned_cases)
                                        tuned_valid = all(c["metrics"]["valid_execution"] for c in tuned_cases)
                                        if tuned_valid:
                                            orig_obj = float(p_entry["mean"]) + 0.15 * float(p_entry["cvar10"]) - _soft_penalty(child_cases)
                                            tuned_vals = [float(c["metrics"]["objective"]) for c in tuned_cases]
                                            tuned_mean = sum(tuned_vals) / len(tuned_vals)
                                            tuned_cvar = compute_cvar(tuned_vals, alpha=cvar_alpha)
                                            tuned_obj = tuned_mean + 0.15 * tuned_cvar - _soft_penalty(tuned_cases)
                                            if tuned_obj > orig_obj + 1e-6:
                                                child_programs["scorer"] = _adopt_cmaes_evaluation(
                                                    child_store, verify_store, child_programs, bc_s_rep["tuned_code"], tuned_cases)
                                                child_cases = tuned_cases
                                                round_metrics = [c["metrics"] for c in child_cases]
                                                child_reward = problem.reward(child_cases, options) - _soft_penalty(child_cases)
                                                cache[name] = NodeResult(child_programs, strip_case_traces(child_cases))
                                                _clear_node_aliases(name, known, canonical_known, probe_known, behaviors)
                                                known[pair_key(child_programs)] = name
                                                tuned_behavior = problem.behavior_key(child_cases)
                                                if tuned_behavior is not None:
                                                    behaviors.setdefault(tuned_behavior, name)
                                                if pre_dedup_enabled:
                                                    canonical_known.setdefault(canonical_pair_key(child_programs), name)
                                                    if probe_indices:
                                                        pfp_t = probe_fingerprint(child_cases, probe_indices)
                                                        if pfp_t is not None:
                                                            probe_known.setdefault(pfp_t, name)
                                                if name in tree.nodes:
                                                    tree.nodes[name].reward = child_reward
                                                p_entry = pareto_archive.add(
                                                    name,
                                                    child_cases,
                                                    total_tokens=int(cur_budget.get("total_tokens") or 0),
                                                    evaluated_episodes=int(cur_budget.get("total_evaluated_episodes") or 0),
                                                    fidelity="full",
                                                )
                                                tuned_groups = _refinement_groups(child_cases, p_entry)
                                                if tuned_groups is not None:
                                                    event["refinement_groups"] = tuned_groups
                                                event["multi_objective"] = {
                                                    k: p_entry[k]
                                                    for k in ("mean", "cvar10", "worst", "p95_step_latency_ms", "norm_latency", "valid_rate")
                                                }
                                                event["reward"] = child_reward
                                                event["raw_reward"] = problem.reward(child_cases, options)
                                                event["cases"] = round_metrics
                                                event["child_modules"] = module_pool.describe(child_programs, name)
                                                event["bilevel_cmaes"]["adopted_on_dev96"] = True
                                                front_names = {
                                                    f["node"]
                                                    for f in pareto_archive.front_nodes(
                                                        exclude_retention_rejected=True,
                                                        exclude_retention_failed=stage2_ret_filter,
                                                    )
                                                }
                                                on_front = name in front_names
                                                print(
                                                    f"[bilevel-cmaes] {name} ({cmaes_calls_used}/{max_cmaes_calls}): ADOPTED on dev96 "
                                                    f"(mean {bc_s_rep['mean_before']}->{tuned_mean:.5f}, "
                                                    f"cvar10 {bc_s_rep['cvar10_before']}->{tuned_cvar:.5f}, 0 LLM tokens)",
                                                    flush=True,
                                                )
                                            else:
                                                event["bilevel_cmaes"]["adopted_on_dev96"] = False
                                                print(
                                                    f"[bilevel-cmaes] {name} ({cmaes_calls_used}/{max_cmaes_calls}): KEPT untuned on dev96 "
                                                    f"(tuned={tuned_mean:.5f} vs orig={p_entry['mean']:.5f})",
                                                    flush=True,
                                                )
                                    elif bc_s_rep.get("status") == "rejected_overfit_on_inner_val":
                                        ov = bc_s_rep.get("orthogonal_val") or {}
                                        print(
                                            f"[bilevel-cmaes] {name} ({cmaes_calls_used}/{max_cmaes_calls}): REJECTED overfit on inner_val "
                                            f"(train_J {bc_s_rep['j_before']}->{bc_s_rep['j_after']}, "
                                            f"val_J {ov.get('val_j_before')}->{ov.get('val_j_after')})",
                                            flush=True,
                                        )
                                    # Clean temporary CMA-ES inner evaluation trace directories to save disk space
                                    cma_dir = child_store.path / "bilevel_cmaes"
                                    if cma_dir.is_dir():
                                        for sub_d in cma_dir.iterdir():
                                            if sub_d.is_dir():
                                                shutil.rmtree(sub_d, ignore_errors=True)
                                accepted_node = on_front
                                accept_reason = "entered_pareto_front" if on_front else "dominated_in_pareto_archive"
                                if p_entry.get("refinement_base_failed"):
                                    accept_reason = "ordinary_base_mean_loss_exceeded"
                                if on_front and retention_instances:
                                    before_ret = retention_metrics(
                                        store, elite, cache[elite].programs,
                                        retention_instances, config, summary, problem, options,
                                    )
                                    after_ret = retention_metrics(
                                        store, name, child_programs,
                                        retention_instances, config, summary, problem, options,
                                    )
                                    ret_comp = retention_admission(
                                        before_ret, after_ret,
                                        options["search"].get("retention_max_mean_drop", 0.0),
                                        max_cluster_drop=options["search"].get("retention_max_cluster_drop"),
                                        cluster_labels=retention_cluster_labels,
                                    )
                                    # Prevent non-transitive retention drift in Stage 2 by also enforcing
                                    # the retention gate against the original Stage-1 root (000_initial).
                                    if summary.get("initial_run") and "000_initial" in cache and elite != "000_initial":
                                        anchor_ret = retention_metrics(
                                            store, "000_initial", cache["000_initial"].programs,
                                            retention_instances, config, summary, problem, options,
                                        )
                                        anchor_comp = retention_admission(
                                            anchor_ret, after_ret,
                                            options["search"].get("retention_max_mean_drop", 0.0),
                                            max_cluster_drop=options["search"].get("retention_max_cluster_drop"),
                                            cluster_labels=retention_cluster_labels,
                                        )
                                        ret_comp["anchor_allowed"] = bool(anchor_comp["allowed"])
                                        ret_comp["anchor_mean"] = anchor_comp.get("base_mean")
                                        if not anchor_comp["allowed"]:
                                            ret_comp["allowed"] = False
                                    event["retention_comparison"] = ret_comp
                                    if stage2_ret_filter:
                                        pareto_archive.entries[name]["refinement_retention_allowed"] = bool(ret_comp["allowed"])
                                    ret_ver = summary.setdefault("retention_verified", {})
                                    if elite not in ret_ver and elite in pareto_archive.entries:
                                        ret_ver[elite] = _retention_summary(elite, pareto_archive.entries[elite], before_ret)
                                    cand_rs = _retention_summary(name, pareto_archive.entries[name], after_ret)
                                    elite_rs = ret_ver.get(elite) or _retention_summary(elite, pareto_archive.entries[elite], before_ret)
                                    max_drop_archive = max(0.015, float(options["search"].get("retention_max_mean_drop", 0.0)))
                                    max_cdrop = ret_comp.get("max_cluster_drop")
                                    worst_cdrop = ret_comp.get("worst_cluster_drop")
                                    cluster_exceeded = bool(
                                        max_cdrop is not None
                                        and worst_cdrop is not None
                                        and float(worst_cdrop) > float(max_cdrop) + 1e-12
                                    )
                                    severe_overfit = (
                                        (not cand_rs["all_valid"])
                                        or (cand_rs["ret_mean"] < elite_rs["ret_mean"] - max_drop_archive)
                                        or cluster_exceeded
                                    )
                                    if severe_overfit:
                                        pareto_archive.entries[name]["retention_rejected"] = True
                                        accepted_node = False
                                        accept_reason = (
                                            "retention_cluster_drop"
                                            if cluster_exceeded
                                            else "retention_overfit_rejected"
                                        )
                                        print(
                                            f"[retention-pareto] {name}: REJECTED overfit "
                                            f"(dev={cand_rs['dev_mean']:.5f}, ret={cand_rs['ret_mean']:.5f} "
                                            f"vs elite_ret={elite_rs['ret_mean']:.5f})",
                                            flush=True,
                                        )
                                    else:
                                        ret_ver[name] = cand_rs
                                        strict_gen_win = (
                                            ret_comp["allowed"]
                                            and cand_rs["generalization_score"] > elite_rs["generalization_score"] + 1e-12
                                        )
                                        # In Stage 1 (no pre-converged initial_run), prevent an early lucky ret144
                                        # noise spike from locking out a non-overfitting candidate that strictly
                                        # improves both combined 240-case mean and generalization_score.
                                        stage1_combined_win = (
                                            not summary.get("initial_run")
                                            and cand_rs["combined_mean"] > elite_rs["combined_mean"] + 1e-12
                                            and cand_rs["generalization_score"] > elite_rs["generalization_score"] + 1e-12
                                        )
                                        if strict_gen_win or stage1_combined_win:
                                            elite = name
                                            accept_reason = (
                                                "retention_verified_new_elite"
                                                if strict_gen_win
                                                else "retention_verified_combined_new_elite"
                                            )
                                        else:
                                            accept_reason = (
                                                "retention_verified_pareto_front"
                                                if ret_comp["allowed"]
                                                else "pareto_stepping_stone_kept_below_elite"
                                            )
                                        print(
                                            f"[retention-pareto] {name}: {accept_reason} "
                                            f"(dev={cand_rs['dev_mean']:.5f}, ret={cand_rs['ret_mean']:.5f}, "
                                            f"ret_cvar={cand_rs['ret_cvar10']:.5f}, comb={cand_rs['combined_mean']:.5f}, "
                                            f"elite={elite})",
                                            flush=True,
                                        )
                                elif not retention_instances:
                                    knee = pareto_archive.knee_elite()
                                    if knee is not None:
                                        elite = knee["node"]
                                event["elite_comparison"] = {
                                    "accepted": accepted_node,
                                    "reason": accept_reason,
                                    "pareto_front_size": len(pareto_archive.front_nodes(exclude_retention_rejected=True)),
                                    "hv_2d_mean_cvar": round(pareto_archive.current_hypervolume_2d(), 6),
                                    "hv_3d": round(pareto_archive.current_hypervolume_3d(), 6),
                                    "elite": elite,
                                }
                                event["accepted"] = accepted_node
                                summary["pareto_archive"] = pareto_archive.snapshot()
                            elif duplicate_of is None:
                                decision = problem.compare(cache[elite].cases, child_cases, options)
                                if decision["accepted"] and retention_instances:
                                    before = retention_metrics(store, elite, cache[elite].programs,
                                                               retention_instances, config, summary, problem, options)
                                    after = retention_metrics(store, name, child_programs,
                                                              retention_instances, config, summary, problem, options)
                                    event["retention_comparison"] = retention_admission(
                                        before, after,
                                        options["search"].get("retention_max_mean_drop", 0.0),
                                        max_cluster_drop=options["search"].get("retention_max_cluster_drop"),
                                        cluster_labels=retention_cluster_labels,
                                    )
                                    if not event["retention_comparison"]["allowed"]:
                                        reason = ("retention_cluster_drop"
                                                  if (event["retention_comparison"].get("candidate_mean") is not None and
                                                      event["retention_comparison"]["candidate_mean"] + 1e-12 >=
                                                      event["retention_comparison"]["base_mean"] - options["search"].get("retention_max_mean_drop", 0.0))
                                                  else "retention_mean_drop")
                                        decision = {**decision, "accepted": False, "reason": reason}
                                event["elite_comparison"] = decision
                                event["accepted"] = decision["accepted"]
                                if decision["accepted"]:
                                    elite = name
                                summary["pareto_archive"] = pareto_archive.snapshot()
            except _SecondaryBudgetExhausted as exc:
                secondary_budget_stop = exc.reason
                if "collaboration" in event:
                    event["collaboration"].update(
                        draft_evaluated_episodes=draft_eval_episodes,
                        revised_evaluated_episodes=revised_eval_episodes,
                        selection_re_evaluations=0,
                        extra_evaluated_episodes=draft_eval_episodes + revised_eval_episodes - promoted_episodes,
                    )
                event.update(
                    outcome="generation_error",
                    error={"code": "budget_exhausted", "stage": "repair",
                           "message": f"Secondary LLM call skipped: {exc.reason}"},
                )
                tree.record(parent, role, 0.0, action=plan["operator"], outcome="generation_error")
            except ContractError as exc:
                if "collaboration" in event:
                    event["collaboration"].update(
                        draft_evaluated_episodes=draft_eval_episodes,
                        revised_evaluated_episodes=revised_eval_episodes,
                        selection_re_evaluations=0,
                        extra_evaluated_episodes=draft_eval_episodes + revised_eval_episodes - promoted_episodes,
                    )
                event.update(outcome="generation_error", error=to_data(exc.record))
                if exc.record.code in (ErrorCode.PROVIDER, ErrorCode.TIMEOUT, ErrorCode.INTERRUPTED):
                    print(f"[search] {name}: generation_error; objective=N/A; {exc.record.message}", flush=True)
                    # Infrastructure failures are recorded but do not consume a search
                    # expansion or bias the module/action statistics as zero-reward trials.
                    summary.setdefault("provider_failures", []).append(event)
                    child_store.json("event.json", event)
                    archive.save(tree, elite, cache, summary)
                    raise
                tree.record(parent, role, 0.0, action=plan["operator"], outcome="generation_error")
            event["elite_after"] = elite
            event["elite_updated"] = elite != event["elite_before"]
            if round_metrics and all(m.get("objective") is not None for m in round_metrics):
                event["child_objective_mean"] = sum(m["objective"] for m in round_metrics) / len(round_metrics)
                if event["parent_objective_mean"] is not None:
                    event["objective_delta_vs_parent"] = (event["child_objective_mean"] -
                                                           event["parent_objective_mean"])
            child_store.json("event.json", event)
            summary["events"].append(event)
            archive.save(tree, elite, cache, summary)
            cached = f" (cached from {event['duplicate_of']})" if event["outcome"] in ("duplicate", "ast_duplicate", "probe_duplicate") else ""
            print_objectives(f"{name} combination{cached}", round_metrics)
            print(f"[search] {name}: {event['outcome']}; archive_accepted={event['accepted']}; elite_updated={event['elite_updated']}; elite={elite}", flush=True)
            print_objectives(f"best combination ({elite})", [c["metrics"] for c in cache[elite].cases])
            if secondary_budget_stop is not None:
                stop_reason = secondary_budget_stop
                break
        if mf_eval is not None:
            summary["multifidelity_stats"] = {
                "fast_cases": len(mf_eval.fast_indices),
                "total_promoted": mf_eval.total_promoted_candidates,
                "total_pruned": mf_eval.total_pruned_candidates,
                "total_saved_episodes": mf_eval.total_saved_episodes,
            }
        summary["pareto_archive"] = pareto_archive.snapshot()
        summary["stop_reason"] = stop_reason
        summary["status"] = "completed"
    except ContractError as exc:
        summary.update(status="failed", error=to_data(exc.record))
    except KeyboardInterrupt:
        summary.update(status="interrupted", error={"message": "Interrupted; completed expansions are checkpointed"})
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        summary.update(status="failed", error={"message": f"{type(exc).__name__}: {exc}"})
    finally:
        summary["sessions"].append({"ended_at": utc_now(), "seconds": perf_counter()-started,
                                    "orchestration_version": 4})
        summary["budget"] = archive.budget(summary)
        archive.save(tree, elite, cache, summary)
        store.json("summary.json", summary)
        store.json("manifest.json", {"kind": "work_one_program_search", "problem": options.get("problem", "packing_3d"),
                                     "strategy": options["search"]["strategy"],
                                     "eval_runs": 0, "eval_feedback_used": False, "elite": elite,
                                     "final_status": summary["status"], "ended_at": utc_now()})
    return store.path, summary
