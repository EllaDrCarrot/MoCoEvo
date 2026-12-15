"""实例侧单批流程：冻结算法档案、生成、独立验证、批量交叉评价、双轨门控与归档。

复用固定执行器和几何验证器。算法更新由 handoff/coevolution 在批次间
交接；本文件不会在生成实例时修改目标求解器或评价规则。
"""
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

from llm_ahd_3dbpp.artifacts import RunStore
from llm_ahd_3dbpp.agents.http_provider import HttpProvider
from llm_ahd_3dbpp.evaluation import evaluate_pool
from .behavioral_fingerprint import (
    build_solver_feedback_summary,
    cluster_behavioral_fingerprints,
    compute_behavioral_fingerprints,
    pareto_update_adversarial_archive,
)
from .constructor_pool import TEMPLATES as SYNTH_TEMPLATES, synthesize_constructor_pool
from .constructor_sandbox import construct_with_synthesized, sample_or_mutate_params
from .problem_adapter import get_instance_problem


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_recipe(text):
    lines = text.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        text = "\n".join(lines[1:-1])
    data = json.loads(text)
    return data["recipe"]


def trajectory_evidence(case):
    """只反馈实测薄弱现象；低候选数和高度突变不是因果归因。"""
    rows = case["traces"]
    if not rows:
        return {"errors": case["errors"]}
    jumps = sorted(rows, key=lambda r: r["state_after"]["current_height"] - r["state_before"]["current_height"], reverse=True)[:2]
    selected = {r["step_index"]: r for r in [*jumps, rows[-1]]}
    return {"steps": [{k: r[k] for k in ("step_index", "item", "candidate_counts", "invalid_reasons", "selected", "termination_reason")} for r in selected.values()],
            "interpretation": "observed behavior; not proof of module fault"}


def evaluate(candidate_store, instance, solvers, task, penalty):
    """算法×实例矩阵的一列；记录所有对手成绩，异常不当作低分攻击成功。"""
    scores, evidence, cases = {}, {}, {}
    for name, programs in solvers.items():
        case = evaluate_pool(RunStore(candidate_store.path / "evaluations" / name), [instance], task, programs, penalty)[0]
        scores[name] = case["metrics"]
        evidence[name] = trajectory_evidence(case)
        cases[name] = case
    return scores, evidence, cases


def evaluate_batch(batch_store, batch_entries, solvers, task, penalty):
    """同一批次内多个候选实例一次性走并行 evaluate_pool，避免单实例反复冷启动。"""
    if not batch_entries:
        return []
    instances = [entry["instance"] for entry in batch_entries]
    per_solver = {}
    for name, programs in solvers.items():
        solver_store = RunStore(Path(batch_store) / "evaluations" / name)
        per_solver[name] = evaluate_pool(solver_store, instances, task, programs, penalty)
    results = []
    for idx, entry in enumerate(batch_entries):
        scores, evidence, cases = {}, {}, {}
        cand_store = entry["store"]
        for name in solvers:
            case = per_solver[name][idx]
            scores[name] = case["metrics"]
            evidence[name] = trajectory_evidence(case)
            cases[name] = case
            cand_store.json(f"evaluations/{name}/metrics.json", case["metrics"])
        results.append((scores, evidence, cases))
    return results


def _entry_family(entry):
    return (entry.get("family")
            or (entry.get("recipe") or {}).get("family")
            or (entry.get("recipe") or {}).get("constructor_id"))


def _resolve_dev_corpus_paths(base_dir: Path, synth_cfg: dict) -> list[Path] | None:
    manifest_rel = synth_cfg.get("unlabeled_dev_manifest")
    cases_rel = synth_cfg.get("unlabeled_dev_cases")
    excluded: set[Path] = set()
    excl_rel = synth_cfg.get("exclude_retention_manifest")
    if excl_rel:
        ep = (base_dir / excl_rel).resolve()
        edata = read(ep)
        excluded.update((ep.parent / rel).resolve() for rel in edata.get("cases", []))
    if manifest_rel:
        m_path = (base_dir / manifest_rel).resolve()
        m_data = read(m_path)
        if m_data.get("split") != "dev":
            raise ValueError("unlabeled_dev_manifest must declare split='dev'")
        # Automatically isolate pre-split sibling retention_manifest.json when pointing at parent manifest.json
        if not excl_rel and m_path.name == "manifest.json":
            sibling_ret = m_path.parent / "retention_manifest.json"
            if sibling_ret.is_file():
                sdata = read(sibling_ret)
                excluded.update((sibling_ret.parent / rel).resolve() for rel in sdata.get("cases", []))
        resolved = [(m_path.parent / rel).resolve() for rel in m_data["cases"]]
        return [p for p in resolved if p not in excluded]
    if cases_rel:
        resolved = [(base_dir / rel).resolve() for rel in cases_rel]
        return [p for p in resolved if p not in excluded]
    return None


def _entry_bucket(entry):
    return entry.get("target_cluster") or _entry_family(entry)


def update_archive(archive, candidates, capacity, bins):
    """每个（风格簇/分布族 × 行为描述分区）保留一个高质量已通过实例，再按风格簇均衡施加总容量上限。"""
    cells = {}
    has_family = False
    for entry in archive + candidates:
        if entry["status"] != "accepted":
            continue
        coords = tuple(min(bins - 1, max(0, int(x * bins))) for x in entry["descriptor"])
        fam = _entry_family(entry)
        if fam is not None:
            has_family = True
            cell = (fam, *coords)
        else:
            cell = coords
        if cell not in cells or entry["quality"] > cells[cell]["quality"]:
            cells[cell] = entry
    if not has_family or len(cells) <= capacity:
        return sorted(cells.values(), key=lambda x: x["quality"], reverse=True)[:capacity]
    by_fam = {}
    for item in cells.values():
        by_fam.setdefault(_entry_bucket(item) or "_default", []).append(item)
    for items in by_fam.values():
        items.sort(key=lambda x: x["quality"], reverse=True)
    selected = []
    fam_keys = sorted(by_fam.keys(), key=lambda k: (-by_fam[k][0]["quality"], str(k)))
    idx = 0
    while len(selected) < capacity and any(by_fam.values()):
        fk = fam_keys[idx % len(fam_keys)]
        if by_fam[fk]:
            selected.append(by_fam[fk].pop(0))
        idx += 1
    selected.sort(key=lambda x: x["quality"], reverse=True)
    return selected


def select_feedback_records(history, top_k=3, recent_k=2):
    """正向槽位仅允许 status=='accepted' 的高质量样本，防止负 gap 失败样本靠 spread/novelty 霸榜。"""
    accepted = sorted(
        (h for h in history if h.get("status") == "accepted"),
        key=lambda x: x.get("quality", -1.0),
        reverse=True,
    )[:top_k]
    chosen_ids = {h["id"] for h in accepted}
    recent = [h for h in history[-recent_k:] if h["id"] not in chosen_ids]
    return accepted + recent


def select_parent(archive, rng, allowed_families=None, target_family=None):
    """按目标分布族与质量锦标赛选父代，避免纯随机抽样在单一族类上扎堆。"""
    if not archive:
        return None
    pool = archive
    if target_family is not None:
        fam_pool = [a for a in archive if _entry_family(a) == target_family]
        if fam_pool:
            pool = fam_pool
    elif allowed_families:
        counts = Counter(_entry_family(a) for a in archive if _entry_family(a) in allowed_families)
        present = [f for f in allowed_families if counts.get(f, 0) > 0]
        if present and rng.random() < 0.5:
            min_c = min(counts[f] for f in present)
            under = [f for f in present if counts[f] == min_c]
            chosen_fam = rng.choice(under)
            pool = [a for a in archive if _entry_family(a) == chosen_fam]
    if len(pool) == 1:
        return pool[0]
    a, b = rng.sample(pool, 2)
    return a if a.get("quality", 0.0) >= b.get("quality", 0.0) else b


def compact_history(records, target):
    """Bound adversarial context to decisions and outcomes, not full trajectories."""
    short = []
    for row in records:
        reference = row.get("reference_name")
        scores = row.get("scores", {})
        counterexample = row.get("counterexample") or {}
        probe = row.get("repair_probe") or {}
        item = {"id": row["id"], "status": row["status"],
                "recipe": row.get("recipe"), "gap": row.get("gap"),
                "target_objective": scores.get(target, {}).get("objective"),
                "reference_objective": scores.get(reference, {}).get("objective"),
                "first_difference": {k: counterexample.get(k) for k in
                                     ("signal", "step_index", "reference_action_offered_by_target")},
                "single_action_probe_gain": probe.get("gain")}
        if row.get("challenge_source"):
            item["challenge_source"] = row["challenge_source"]
        short.append(item)
    return short


def run(config_path, provider_name="fake", mode_override=None):
    """运行一批实例搜索，返回运行目录和含逐例门控证据的摘要。

    目标与全部冻结参考算法在相同输入上评价；仅将有效且具有相对差距（轨道A）
    或对强精英具备显著可修复局部探针增益（轨道B）的实例收入开发档案。
    """
    path = Path(config_path).resolve()
    cfg = read(path)
    cfg.setdefault("problem", "packing_3d")
    if cfg["problem"] == "packing_3d":
        from llm_ahd_3dbpp.metrics import DEFAULT_HEIGHT_PENALTY, objective_spec
        cfg.setdefault("height_penalty", DEFAULT_HEIGHT_PENALTY)
        objective_spec(cfg["height_penalty"])
    problem = get_instance_problem(cfg["problem"])
    if (not problem.roles or len(set(problem.roles)) != len(problem.roles) or
            any(not isinstance(role, str) or not role.isidentifier() for role in problem.roles)):
        raise ValueError("Instance problem roles must be distinct valid identifiers")
    if mode_override:
        cfg["mode"] = mode_override
    if cfg["mode"] not in ("random", "unconditioned", "adversarial"):
        raise ValueError("mode must be random, unconditioned or adversarial")
    if cfg.get("feedback_mode", "raw") not in ("raw", "repair_compact"):
        raise ValueError("feedback_mode must be raw or repair_compact")
    constructor_mode = cfg.get("constructor_mode", "fixed")
    if constructor_mode not in ("fixed", "synthesized"):
        raise ValueError("constructor_mode must be fixed or synthesized")
    for k in ("batches", "batch_size", "archive_capacity", "descriptor_bins"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    limits = cfg["distribution"]
    problem.validate_distribution(limits)
    probe_options = {"enabled": False, "require_gain": True, "min_gain": .01,
                     **cfg.get("repair_probe", {})}
    if (type(probe_options["enabled"]) is not bool or
            type(probe_options["require_gain"]) is not bool or
            not isinstance(probe_options["min_gain"], (int, float)) or
            probe_options["min_gain"] < 0):
        raise ValueError("Invalid repair_probe options")
    default_self_enabled = (cfg["problem"] == "packing_3d" and cfg["mode"] == "adversarial")
    self_options = {"enabled": default_self_enabled, "min_headroom": 0.15,
                    "max_steps": 3, "probe_candidates": 512, "min_gain": 0.01,
                    **cfg.get("self_challenge", {})}
    if (type(self_options["enabled"]) is not bool or
            not isinstance(self_options["min_headroom"], (int, float)) or self_options["min_headroom"] < 0 or
            type(self_options["max_steps"]) is not int or self_options["max_steps"] < 1 or
            type(self_options["probe_candidates"]) is not int or self_options["probe_candidates"] < 1 or
            not isinstance(self_options["min_gain"], (int, float)) or self_options["min_gain"] <= 0):
        raise ValueError("Invalid self_challenge options")
    confirm_accepted = bool(cfg.get("confirm_accepted", False))
    task = problem.load_task(path.parent / cfg["task_config"])
    objective_context = {}
    if cfg["problem"] == "packing_3d":
        objective_context["objective"] = objective_spec(cfg["height_penalty"])
        task["objective"] = objective_context["objective"]
    protocol = problem.protocol(task)
    specs = cfg["solvers"]
    names = [s["name"] for s in specs]
    if len(set(names)) != len(names) or len(names) < 2 or cfg["target"] not in names or any(not n.replace("_", "").isalnum() for n in names):
        raise ValueError("need distinct named solvers including target and at least one reference")
    root = RunStore.create(path.parent / cfg["runs_dir"], f"instance_{cfg['mode']}_{provider_name}")
    root.json("config.effective.json", cfg)
    root.json("task.effective.json", task)
    solvers = {}
    for spec in specs:
        solvers[spec["name"]] = {role: root.text(f"algorithms/{spec['name']}/{role}.py", (path.parent / spec[role]).read_text(encoding="utf-8")) for role in problem.roles}
    root.json("algorithm_archive.json", {"status": "frozen", "target": cfg["target"], "solvers": specs,
        "scope": "frozen algorithm opponents for this instance-generation batch"})
    provider = HttpProvider({"config_file": str((path.parent / cfg["llm_config"]).resolve())}) if provider_name == "http" and cfg["mode"] != "random" else None
    if provider:
        root.json("provider.public.json", provider.public_config())
    rng = random.Random(cfg["seed"])
    summary = {"status": "running", "provider": provider_name, "mode": cfg["mode"], "constructor_mode": constructor_mode,
               "records": [], "prompt_tokens": 0, "completion_tokens": 0,
               "llm_calls": 0, "note": "development instance discovery only; no co-training or held-out performance claim"}
    summary.update(objective_context)
    archive, history, seen = [], [], set()
    allowed_families = limits.get("families")
    synth_pool = None
    synth_summary_list = None
    started = perf_counter()
    root.json("summary.json", summary)
    try:
        archive_selection = str(cfg.get("archive_selection", "legacy")).strip().lower()
        beh_cfg = cfg.get("behavioral_profiling") or {}
        ms_verify_cfg = probe_options.get("multi_suffix") or {}
        dev_corpus_instances: list[dict] = []
        if constructor_mode == "synthesized":
            synth_cfg = cfg.get("constructor_synthesis", {})
            corpus_paths = _resolve_dev_corpus_paths(path.parent, synth_cfg)
            if corpus_paths:
                dev_corpus_instances = [read(p) for p in corpus_paths]
            raw_k = synth_cfg.get("n_clusters", "auto")
            resolved_k = "auto" if raw_k is None or (isinstance(raw_k, str) and raw_k.strip().lower() == "auto") else int(raw_k)
            raw_adv = synth_cfg.get("adversarial_mutations", "auto")
            resolved_adv = "auto" if raw_adv is None or (isinstance(raw_adv, str) and raw_adv.strip().lower() == "auto") else int(raw_adv)
            solver_feedback = list(cfg.get("solver_feedback") or [])
            if beh_cfg.get("enabled", False) and dev_corpus_instances:
                max_prof = min(len(dev_corpus_instances), int(beh_cfg.get("max_cases", 48)))
                prof_rng = random.Random(cfg["seed"] + 701)
                prof_insts = (
                    prof_rng.sample(dev_corpus_instances, max_prof)
                    if max_prof < len(dev_corpus_instances) else list(dev_corpus_instances)
                )
                prof_entries = [
                    {"instance": inst, "store": RunStore(root.path / "behavioral_profile" / f"p{idx:03d}")}
                    for idx, inst in enumerate(prof_insts)
                ]
                prof_evals = (
                    problem.evaluate_batch(root.path / "behavioral_profile" / "eval", prof_entries, solvers, task, cfg.get("height_penalty", 0.0))
                    if len(prof_entries) > 1 and hasattr(problem, "evaluate_batch")
                    else [problem.evaluate(it["store"], it["instance"], solvers, task, cfg.get("height_penalty", 0.0)) for it in prof_entries]
                )
                s_scores = {sname: [] for sname in solvers}
                t_cases = []
                for sc, _, cs in prof_evals:
                    for sname in solvers:
                        m = sc[sname]
                        s_scores[sname].append(float(m["objective"]) if (m.get("valid_execution") and m.get("objective") is not None) else 0.0)
                    t_cases.append(cs[cfg["target"]])
                fp_bundle = compute_behavioral_fingerprints(
                    [inst["instance_id"] for inst in prof_insts],
                    s_scores,
                    target_solver=cfg["target"],
                    target_cases=t_cases,
                )
                clustering = cluster_behavioral_fingerprints(
                    fp_bundle["vectors"],
                    k_min=int(synth_cfg.get("k_min", 2)),
                    k_max=int(synth_cfg.get("k_max", 8)),
                    seed=cfg["seed"],
                )
                beh_fb = build_solver_feedback_summary(fp_bundle, clustering, cfg["target"], s_scores)
                root.json("behavioral_profile/summary.json", {
                    "profiled_cases": len(prof_insts),
                    "k_selected": clustering["k_selected"],
                    "silhouette": clustering["silhouette"],
                    "cluster_sizes": clustering.get("cluster_sizes"),
                    "solver_feedback": beh_fb,
                })
                summary["behavioral_profile"] = {
                    "k_selected": clustering["k_selected"],
                    "silhouette": clustering["silhouette"],
                    "top_regret_clusters": beh_fb,
                }
                solver_feedback.extend(beh_fb)
            if not solver_feedback and isinstance(cfg.get("prior_round"), dict):
                prior_alg = cfg["prior_round"].get("algorithm_run")
                if prior_alg:
                    prior_summary_path = Path(prior_alg) / "summary.json"
                    if prior_summary_path.is_file():
                        try:
                            ps = read(prior_summary_path)
                            solver_feedback.append({
                                "source": "prior_algorithm_round",
                                "elite": ps.get("elite"),
                                "elite_objective": ps.get("elite_objective"),
                                "prior_archive_count": len(cfg["prior_round"].get("prior_archive_ids") or []),
                            })
                        except Exception:
                            pass
            pool_bundle = synthesize_constructor_pool(
                root.path / "constructor_synthesis",
                corpus_paths,
                limits,
                provider,
                n_clusters=resolved_k,
                k_min=int(synth_cfg.get("k_min", 2)),
                k_max=int(synth_cfg.get("k_max", 8)),
                refine_rounds=int(synth_cfg.get("refine_rounds", 2)),
                adversarial_mutations=resolved_adv,
                max_repairs=int(synth_cfg.get("max_repairs", 2)),
                max_cluster_distance=float(synth_cfg.get("max_cluster_distance", 0.95)),
                seed=cfg["seed"],
                solver_feedback=solver_feedback or None,
            )
            synth_pool = pool_bundle["constructors"]
            limits = pool_bundle["effective_limits"]
            allowed_families = list(synth_pool.keys())
            synth_summary_list = [
                {"id": c["id"], "kind": c["kind"], "target_cluster": c.get("target_cluster"),
                 "description": c["description"], "parameter_space": c["parameter_space"]}
                for c in synth_pool.values()
            ]
            u_syn = pool_bundle["usage"]
            summary["constructor_synthesis_usage"] = u_syn
            summary["synthesized_constructors"] = [c["id"] for c in synth_pool.values()]
            summary["llm_calls"] += u_syn["llm_calls"]
            summary["prompt_tokens"] += u_syn["prompt_tokens"]
            summary["completion_tokens"] += u_syn["completion_tokens"]
            root.json("summary.json", summary)

        for batch in range(cfg["batches"]):
            # 整批使用同一历史快照；正向反馈只取已通过样本，避免负 gap 样本误导。
            feedback = select_feedback_records(history, top_k=3, recent_k=2)
            if cfg.get("feedback_mode") == "repair_compact":
                feedback = problem.compact_history(feedback, cfg["target"])
            pending = []
            to_eval = []
            for j in range(cfg["batch_size"]):
                name = f"b{batch:03d}_i{j:03d}"
                store = RunStore(root.path / "candidates" / name)
                target_family = (allowed_families[(batch * cfg["batch_size"] + j) % len(allowed_families)]
                                 if allowed_families else None)
                parent = (select_parent(archive, rng, allowed_families=allowed_families, target_family=target_family)
                          if archive and cfg["mode"] == "adversarial" else None)
                context = feedback if cfg["mode"] == "adversarial" else []
                if constructor_mode == "synthesized":
                    default_cid = target_family or allowed_families[0]
                    default_params = {k: s["default"] for k, s in synth_pool[default_cid]["parameter_space"].items()}
                    prompt = SYNTH_TEMPLATES.get_template("instance_synthesized.jinja2").render(
                        distribution=limits, protocol=problem.prompt_protocol(task),
                        mode=cfg["mode"], target=cfg["target"],
                        constructors_summary=synth_summary_list,
                        target_constructor_id=default_cid,
                        default_constructor_id=default_cid,
                        default_params=default_params,
                        parent=parent["recipe"] if parent else None,
                        feedback=context, **objective_context,
                    )
                else:
                    prompt_kwargs = dict(
                        distribution=limits, protocol=problem.prompt_protocol(task),
                        mode=cfg["mode"], target=cfg["target"],
                        parent=parent["recipe"] if parent else None, feedback=context,
                        feedback_mode=cfg.get("feedback_mode", "raw"), **objective_context,
                    )
                    if target_family is not None:
                        prompt_kwargs["target_family"] = target_family
                    prompt = problem.render_prompt(**prompt_kwargs)
                store.text("prompt.txt", prompt)
                record = {"id": name, "batch": batch, "parent": parent["id"] if parent else None}
                if provider:
                    response = provider.generate(role="instance_generator", messages=[{"role": "user", "content": prompt}])
                    store.text("response.txt", response.text)
                    store.json("usage.json", {"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens})
                    summary["llm_calls"] += 1
                    for key_tok in ("prompt_tokens", "completion_tokens"):
                        value = getattr(response, key_tok)
                        summary[key_tok] = None if value is None or summary[key_tok] is None else summary[key_tok] + value
                    try:
                        recipe = problem.parse_recipe(response.text)
                    except (ValueError, KeyError, TypeError) as exc:
                        record.update(status="invalid", reason=str(exc))
                        pending.append(record)
                        store.json("result.json", record)
                        continue
                else:
                    if constructor_mode == "synthesized":
                        chosen_cid = target_family or rng.choice(allowed_families)
                        p_params = (parent["recipe"].get("params")
                                    if parent and parent["recipe"].get("constructor_id") == chosen_cid
                                    else None)
                        recipe = {
                            "constructor_id": chosen_cid,
                            "params": sample_or_mutate_params(p_params, synth_pool[chosen_cid]["parameter_space"], rng),
                            "seed": rng.randrange(2**32),
                        }
                    else:
                        seed_parent = dict(parent["recipe"]) if parent else None
                        if target_family is not None and (seed_parent is None or rng.random() < 0.5):
                            seed_parent = {**(seed_parent or {}), "family": target_family}
                            if "count" in seed_parent and parent and parent["recipe"].get("family") != target_family:
                                seed_parent.pop("count", None)
                        recipe = problem.mutate(seed_parent, rng, limits)
                    store.json("response.json", {"recipe": recipe, "source": "local_parameter_mutation"})
                record["recipe"] = recipe
                if constructor_mode == "synthesized":
                    cid = recipe.get("constructor_id") if isinstance(recipe, dict) else None
                    if cid not in synth_pool:
                        record.update(status="invalid", reason=f"unknown constructor_id {cid!r}")
                        pending.append(record)
                        store.json("result.json", record)
                        continue
                    record["family"] = cid
                    record["constructor_kind"] = synth_pool[cid]["kind"]
                    if synth_pool[cid].get("target_cluster") is not None:
                        record["target_cluster"] = synth_pool[cid]["target_cluster"]
                    try:
                        instance, witness, key, descriptor = construct_with_synthesized(
                            synth_pool[cid]["code"], synth_pool[cid]["parameter_space"],
                            recipe, limits, protocol, name,
                        )
                    except ValueError as exc:
                        record.update(status="invalid", reason=str(exc))
                        pending.append(record)
                        store.json("result.json", record)
                        continue
                else:
                    if recipe.get("family") is not None:
                        record["family"] = recipe["family"]
                    try:
                        instance, witness, key, descriptor = problem.construct(recipe, limits, protocol, name)
                    except ValueError as exc:
                        record.update(status="invalid", reason=str(exc))
                        pending.append(record)
                        store.json("result.json", record)
                        continue
                record.update(key=key, descriptor=descriptor)
                store.json("instance.json", instance)
                store.json("witness.json", problem.witness_payload(witness))
                if key in seen:
                    record.update(status="duplicate", reason="same instance key")
                    pending.append(record)
                    store.json("result.json", record)
                    continue
                seen.add(key)
                pending.append(record)
                to_eval.append({"record": record, "store": store, "instance": instance})

            penalty = cfg.get("height_penalty", 0.0)
            if len(to_eval) > 1 and hasattr(problem, "evaluate_batch"):
                eval_outputs = problem.evaluate_batch(root.path / f"batches/eval_{batch:03d}", to_eval, solvers, task, penalty)
            else:
                eval_outputs = [problem.evaluate(item["store"], item["instance"], solvers, task, penalty) for item in to_eval]

            for item, (scores, evidence, cases) in zip(to_eval, eval_outputs):
                record, store, instance = item["record"], item["store"], item["instance"]
                name = record["id"]
                record.update(scores=scores, evidence=evidence)
                if not all(m["valid_execution"] for m in scores.values()):
                    record.update(status="execution_error", reason="solver error excluded from difficulty")
                else:
                    values = [m["objective"] for m in scores.values()]
                    reference_name = max((n for n in scores if n != cfg["target"]),
                                         key=lambda n: scores[n]["objective"])
                    reference = scores[reference_name]["objective"]
                    solver_gap = reference - scores[cfg["target"]]["objective"]
                    counterexample = problem.counterexample(cases[cfg["target"]], cases[reference_name],
                                                             cfg["target"], reference_name)
                    spread = max(values) - min(values)
                    new = problem.novelty(record["descriptor"], archive)
                    w = cfg["quality_weights"]
                    effective_gap = solver_gap
                    challenge_source = None
                    passed = (solver_gap >= cfg["min_gap"] and
                              spread >= cfg["min_spread"] and
                              counterexample is not None)
                    if passed:
                        challenge_source = "relative_solver"
                        if probe_options["enabled"]:
                            probe = problem.probe(store.path / "repair_probe", instance,
                                task, solvers[cfg["target"]], cases[cfg["target"]], counterexample, penalty)
                            record["repair_probe"] = probe
                            if (probe_options["require_gain"] and
                                    (not probe["valid"] or probe["gain"] is None or
                                     probe["gain"] < probe_options["min_gain"])):
                                passed = False
                                challenge_source = None
                                record.update(status="low_signal", reason="single-action target continuation did not improve")
                    if (not passed and self_options["enabled"] and
                            hasattr(problem, "self_counterexample") and hasattr(problem, "upper_bound")):
                        headroom = problem.upper_bound(instance) - scores[cfg["target"]]["objective"]
                        record["headroom"] = headroom
                        if headroom >= self_options["min_headroom"]:
                            self_ce, self_probe = problem.self_counterexample(
                                store.path / "self_probe", instance, task,
                                solvers[cfg["target"]], cases[cfg["target"]], cfg["target"], penalty,
                                max_steps=self_options["max_steps"],
                                probe_candidates=self_options["probe_candidates"],
                                min_gain=self_options["min_gain"],
                            )
                            if self_ce is not None and self_probe is not None:
                                counterexample = self_ce
                                record["repair_probe"] = self_probe
                                record["solver_gap"] = solver_gap
                                effective_gap = max(solver_gap, float(self_probe["gain"]))
                                reference_name = "local_oracle_probe"
                                challenge_source = "local_oracle_probe"
                                passed = True
                    # Attach domain-agnostic solver-regret behavioral vector for Pareto archive diversity
                    fp_one = compute_behavioral_fingerprints(
                        [name],
                        {sn: [float(scores[sn]["objective"])] for sn in scores},
                        target_solver=cfg["target"],
                        target_cases=[cases[cfg["target"]]],
                    )
                    record["behavioral_vector"] = fp_one["vectors"][0]
                    if (passed and ms_verify_cfg.get("enabled", False) and dev_corpus_instances
                            and cfg["problem"] == "packing_3d" and counterexample is not None
                            and counterexample.get("target_action") is not None
                            and counterexample.get("reference_action") is not None):
                        from llm_ahd_3dbpp.multi_suffix_counterfactual import verify_action_multi_suffix
                        ms_rep = verify_action_multi_suffix(
                            store.path / "multi_suffix_verify",
                            instance,
                            cases[cfg["target"]]["traces"],
                            counterexample["step_index"],
                            counterexample["target_action"],
                            counterexample["reference_action"],
                            task,
                            solvers[cfg["target"]],
                            dev_corpus_instances,
                            penalty,
                            k_suffixes=int(ms_verify_cfg.get("k_suffixes", 5)),
                            min_mean_gain=float(ms_verify_cfg.get("min_mean_gain", probe_options["min_gain"])),
                            max_tail_drop=float(ms_verify_cfg.get("max_tail_drop", 0.015)),
                            max_flip_rate=float(ms_verify_cfg.get("max_flip_rate", 0.35)),
                            seed=cfg["seed"] + batch * 100 + len(history),
                        )
                        record["multi_suffix_verify"] = ms_rep
                        if ms_verify_cfg.get("require_robust", True) and not ms_rep.get("robust_blunder", False):
                            passed = False
                            challenge_source = None
                            record.update(
                                status="suffix_sensitive_rejected",
                                reason=f"failed multi-suffix verification (flip_rate={ms_rep.get('flip_rate')}, delta_tail={ms_rep.get('delta_tail')})",
                            )
                    quality = (w["gap"] * max(0., effective_gap) + w["spread"] * spread + w["novelty"] * new
                               if passed else w["gap"] * max(0., effective_gap))
                    record.update(gap=effective_gap, spread=spread, novelty=new,
                                  counterexample=counterexample, reference_name=reference_name,
                                  quality=quality)
                    if challenge_source is not None:
                        record["challenge_source"] = challenge_source
                    if passed:
                        record.update(status="accepted", reason="passed")
                    elif "status" not in record:
                        record.update(status="low_signal",
                                      reason="relative gap, discrimination or repair evidence below threshold")
                    if passed and confirm_accepted:
                        repeated, _, _ = problem.evaluate(RunStore(store.path / "confirmation"), instance, solvers, task, penalty)
                        if not problem.stable(scores, repeated):
                            record.update(status="unstable", reason="repeat evaluation mismatch", quality=0.0)
                store.json("result.json", record)
                print(f"[instance] {name}: {record['status']}; fam={record.get('family')}; gap={record.get('gap')}; quality={record.get('quality')}", flush=True)

            history.extend(pending)
            if archive_selection == "pareto":
                archive = pareto_update_adversarial_archive(archive, pending, cfg["archive_capacity"])
            else:
                archive = update_archive(archive, pending, cfg["archive_capacity"], cfg["descriptor_bins"])
            summary["records"] = history
            summary["archive_ids"] = [a["id"] for a in archive]
            root.json(f"batches/{batch:03d}.json", {"records": pending, "archive_ids": summary["archive_ids"]})
            root.json("instance_archive.json", {"instances": archive})
            root.json("summary.json", summary)
        for entry in archive:
            root.json(f"export/{entry['id']}.json", read(root.path / "candidates" / entry["id"] / "instance.json"))
        summary["status"] = "completed"
    except BaseException as exc:
        summary.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary["seconds"] = perf_counter() - started
        root.json("summary.json", summary)
        print(f"status={summary['status']}\nrun_dir={root.path}", flush=True)
    return root.path, summary
