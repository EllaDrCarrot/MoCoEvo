"""Search records, duplicate indexes, checkpoint persistence and budgets."""
import ast
from collections import Counter
import json
import csv
from io import StringIO
from pathlib import Path
from typing import NamedTuple
from .domain import digest, program_id, ExecutionConfig
from .config import read_json, ROLES
from .search_strategies import validate_strategy_options
from .module_pool import ModulePool


class NodeResult(NamedTuple):
    """已评测的 G/S 与实例结果；具名字段也兼容旧的二元组调用。"""
    programs: dict[str, Path]
    cases: list[dict]

    @property
    def metrics(self):
        return [c["metrics"] for c in self.cases]


class SearchArchive:
    """检查点是恢复依据；summary/tree 是展示文件，programs 是精英导出。"""
    def __init__(self, store, problem=None):
        self.store = store
        self.problem = problem

    def restore(self, provider_name):
        from .search_tree import ProgramSearch
        root = self.store.path
        config = read_json(root/"config.effective.json")
        options = read_json(root/"search.config.json")
        if options.get("problem", "packing_3d") == "packing_3d":
            from .metrics import objective_spec
            config["objective"] = objective_spec(options["critic"]["height_penalty"])
            config["execution"]["mode"] = ExecutionConfig(**config["execution"]).mode
        # Never reinterpret an archived legacy policy as one of the retained baselines.
        validate_strategy_options(options["search"])
        checkpoint = read_json(root/"checkpoint.json")
        summary = read_json(root/"summary.json")
        if summary["provider"] != provider_name:
            raise ValueError("Resume must use the same provider kind")
        summary["events"] = checkpoint["events"]
        tree = ProgramSearch.restore(checkpoint["tree"], options["search"])
        instances = [read_json(p) for p in sorted((root/"instances").glob("case_*.json"), key=lambda p: int(p.stem.split("_")[1]))]
        return config, options, summary, tree, checkpoint["elite"], instances

    def load_results(self, tree):
        if not tree:
            return {}
        if self.problem is None:
            return {name: load_node(self.store, name) for name in tree.nodes}
        return {name: self.problem.read_node(self.store, name, self.problem.roles) for name in tree.nodes}

    def save(self, tree, elite, results, summary):
        if tree is None:
            return
        summary.update(elite=elite, best=results[elite].metrics)
        valid = {n:r for n,r in results.items() if all(c["valid_execution"] for c in r.metrics)}
        best_mean = max(valid, key=lambda n: sum(c["objective"] for c in valid[n].metrics)/len(valid[n].metrics)) if valid else None
        summary["best_mean_node"] = best_mean
        summary["best_mean_objective"] = (sum(c["objective"] for c in valid[best_mean].metrics)/len(valid[best_mean].metrics)
                                          if best_mean else None)
        snapshot = tree.snapshot()
        self.store.json("checkpoint.json", {"tree": snapshot, "elite": elite, "events": summary["events"]})
        self.store.json("tree.json", snapshot)
        self.store.json("summary.json", summary)
        self.store.json("module_pool.json", ModulePool(results, tree).snapshot())
        self.write_expansions(summary)
        for role, path in results[elite].programs.items():
            self.store.text(f"programs/{role}.py", path.read_text(encoding="utf-8"))

    def write_expansions(self, summary):
        """Keep a readable one-row-per-attempt report beside the full JSON log."""
        report = StringIO()
        fields = ("node", "parent", "role", "operator", "donor", "selection_rule",
                  "selection_reason", "evidence_priority", "verified_gap_steps",
                  "capped_gap_steps", "replay_effect", "tie_break_score", "outcome", "accepted",
                  "parent_objective_mean", "child_objective_mean", "objective_delta_vs_parent",
                  "generator_origin", "scorer_origin", "generator_source", "scorer_source",
                  "module_versions", "elite_after", "llm_generation")
        writer = csv.DictWriter(report, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for event in summary["events"]:
            modules = event.get("child_modules", {})
            decision = event.get("search_plan", {}).get("action_decision", {})
            signals = decision.get("signals", {})
            writer.writerow({"node": event["node"], "parent": event["parent"],
                             "role": event["role"], "operator": event.get("search_plan", {}).get("operator"),
                             "donor": event.get("search_plan", {}).get("donor"),
                             "selection_rule": decision.get("chosen_rule"),
                             "selection_reason": decision.get("reason"),
                             "evidence_priority": decision.get("chosen_priority"),
                             "verified_gap_steps": signals.get("verified_gap_steps"),
                             "capped_gap_steps": signals.get("capped_gap_steps"),
                             "replay_effect": signals.get("replay_effect"),
                             "tie_break_score": decision.get("chosen_tie_break_score"),
                             "outcome": event.get("outcome"), "accepted": event.get("accepted"),
                             "parent_objective_mean": event.get("parent_objective_mean"),
                             "child_objective_mean": event.get("child_objective_mean"),
                             "objective_delta_vs_parent": event.get("objective_delta_vs_parent"),
                             "generator_origin": modules.get("generator", {}).get("origin_node"),
                             "scorer_origin": modules.get("scorer", {}).get("origin_node"),
                             "generator_source": modules.get("generator", {}).get("source_id"),
                             "scorer_source": modules.get("scorer", {}).get("source_id"),
                             "module_versions": json.dumps(modules, ensure_ascii=False, sort_keys=True),
                             "elite_after": event.get("elite_after"),
                             "llm_generation": event.get("llm_generation")})
        self.store.text("expansions.csv", report.getvalue())

    def budget(self, summary):
        root = self.store.path
        usage_files = [*root.glob("nodes/*/responses/*.usage.json"),
                       *root.glob("nodes/*/collaboration/revision/responses/*.usage.json")]
        attempts = [a for p in usage_files for a in read_json(p)["attempts"]]
        critics = [read_json(p) for p in root.glob("nodes/*/critic.json")]
        budget = {"expansion_attempts": len(summary["events"]), "generation_responses": len(attempts),
            "evaluated_episodes": (len(list(root.glob("nodes/*/cases/*/evaluations/dev_episode.json"))) +
                sum(e.get("collaboration", {}).get(
                        "extra_evaluated_episodes",
                        e.get("collaboration", {}).get("draft_evaluated_episodes", 0) +
                        e.get("collaboration", {}).get("selection_re_evaluations", 0))
                    for e in summary["events"])),
            "controlled_replay_episodes": len(list(root.glob(
                "nodes/*/replay_guidance/*/*/G*S*/cases/*/evaluations/dev_episode.json"))),
            "retention_episodes": len(list(root.glob(
                "nodes/*/retention/cases/*/evaluations/dev_episode.json"))),
            "generation_seconds": sum(a["seconds"] for a in attempts),
            "critic_seconds": sum(c["fit_and_feedback_seconds"] for c in critics),
            "probe_geometry_checks": sum(c["probe_geometry_checks"] for c in critics),
            "session_seconds": sum(s["seconds"] for s in summary["sessions"])}
        cmaes_episodes = sum(
            int((e.get("bilevel_cmaes") or {}).get("evaluated_episodes") or 0)
            + int((e.get("bilevel_cmaes") or {}).get("development_verification_episodes") or 0)
            for e in summary["events"]
        )
        cmaes_seconds = sum(
            float((e.get("bilevel_cmaes") or {}).get("seconds") or 0.0)
            for e in summary["events"]
        )
        probe_dedup_episodes = sum(
            int((e.get("pre_eval_dedup") or {}).get("probe_episodes") or 0)
            for e in summary["events"]
        )
        peer_review_attempts = [a for p in root.glob("nodes/*/responses/*.review.usage.json") for a in read_json(p)["attempts"]]
        budget.update(
            llm_responses=len(attempts),
            peer_review_responses=len(peer_review_attempts),
            module_generation_responses=len(attempts) - len(peer_review_attempts),
            peer_review_seconds=sum(a["seconds"] for a in peer_review_attempts),
            cmaes_evaluated_episodes=cmaes_episodes,
            cmaes_seconds=cmaes_seconds,
            probe_dedup_episodes=probe_dedup_episodes,
            total_evaluated_episodes=(
                budget["evaluated_episodes"]
                + budget["controlled_replay_episodes"]
                + budget["retention_episodes"]
                + cmaes_episodes
                + probe_dedup_episodes
            ),
        )
        for field in ("prompt_tokens", "completion_tokens"):
            vals = [a[field] for a in attempts if a.get(field) is not None]
            budget[field] = sum(int(v) for v in vals)
        cost_vals = [a["cost"] for a in attempts if a.get("cost") is not None]
        budget["cost"] = sum(cost_vals) if cost_vals else None
        budget["total_tokens"] = budget["prompt_tokens"] + budget["completion_tokens"]
        budget["missing_usage_attempts"] = sum(
            1 for a in attempts
            if a.get("prompt_tokens") is None or a.get("completion_tokens") is None
        )
        return budget


def reward(cases, penalty):
    if not all(c["metrics"]["valid_execution"] for c in cases):
        return 0.0
    mean = sum(c["metrics"]["objective"] for c in cases)/len(cases)
    return (mean+penalty)/(1+penalty)


def pair_key(programs):
    return digest({r: program_id(p.read_text(encoding="utf-8")) for r, p in programs.items()})


class _LocalAlphaRenamer(ast.NodeTransformer):
    """Strip docstrings and alpha-rename local variables/parameters for AST equivalence hashing."""

    def _strip_docstring(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:] or [ast.Pass()]
        return body

    def visit_Module(self, node: ast.Module):
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        node.body = self._strip_docstring(node.body)
        # Collect locally bound variable names (parameters + Store targets) inside this function
        mapping: dict[str, str] = {}

        def _bind(name: str) -> str:
            if name not in mapping:
                mapping[name] = f"_v{len(mapping)}"
            return mapping[name]

        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            arg.annotation = None
            arg.arg = _bind(arg.arg)
        if node.args.vararg is not None:
            node.args.vararg.annotation = None
            node.args.vararg.arg = _bind(node.args.vararg.arg)
        if node.args.kwarg is not None:
            node.args.kwarg.annotation = None
            node.args.kwarg.arg = _bind(node.args.kwarg.arg)
        node.returns = None

        # Pre-scan local Store bindings (excluding nested FunctionDef bodies)
        def _scan_locals(stmts):
            for st in stmts:
                if isinstance(st, ast.FunctionDef):
                    continue
                for sub in ast.walk(st):
                    if isinstance(sub, ast.FunctionDef):
                        continue
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        _bind(sub.id)
                    elif isinstance(sub, ast.ExceptHandler) and isinstance(sub.name, str):
                        _bind(sub.name)

        _scan_locals(node.body)

        class _BodyRenamer(ast.NodeTransformer):
            def visit_FunctionDef(self, inner: ast.FunctionDef):
                return _LocalAlphaRenamer().visit_FunctionDef(inner)

            def visit_Name(self, n: ast.Name):
                if n.id in mapping:
                    n.id = mapping[n.id]
                return n

            def visit_ExceptHandler(self, h: ast.ExceptHandler):
                if isinstance(h.name, str) and h.name in mapping:
                    h.name = mapping[h.name]
                return self.generic_visit(h)

        renamer = _BodyRenamer()
        node.body = [renamer.visit(st) for st in node.body]
        return node


def canonical_ast_key(code: str) -> str:
    """Compute a whitespace/comment/docstring/local-name invariant AST digest."""
    try:
        tree = ast.parse(code)
        norm = _LocalAlphaRenamer().visit(tree)
        ast.fix_missing_locations(norm)
        return program_id(ast.unparse(norm))
    except Exception:
        return program_id(code)


def canonical_pair_key(programs: dict[str, Path]) -> str:
    return digest({r: canonical_ast_key(p.read_text(encoding="utf-8")) for r, p in programs.items()})


def select_probe_indices(instances: list[dict], k: int = 3) -> list[int]:
    """Deterministically pick k stratified, diverse probe instance indices for fast pre-eval dedup."""
    n = len(instances)
    if n <= 0 or k <= 0:
        return []
    k_eff = min(k, n)
    by_family: dict[str, list[int]] = {}
    for idx, inst in enumerate(instances):
        iid = str(inst.get("instance_id") or "")
        fam = "other"
        for candidate_fam in ("cut_1", "cut_2", "pct_discrete", "rs"):
            if f"-{candidate_fam}-" in iid:
                fam = candidate_fam
                break
        by_family.setdefault(fam, []).append(idx)
    picked: list[int] = []
    # Round-robin across families picking the middle-count instance from each family first
    for fam in sorted(by_family):
        idxs = sorted(by_family[fam], key=lambda i: (len(instances[i].get("items") or []), i))
        picked.append(idxs[len(idxs) // 2])
        if len(picked) >= k_eff:
            break
    if len(picked) < k_eff:
        step = max(1, n // k_eff)
        for i in range(0, n, step):
            if i not in picked:
                picked.append(i)
            if len(picked) >= k_eff:
                break
    return sorted(picked[:k_eff])


def probe_fingerprint(cases: list[dict], indices: list[int] | None = None) -> str | None:
    """Compact deterministic behavior digest across selected probe cases."""
    subset = [cases[i] for i in indices if 0 <= i < len(cases)] if indices is not None else list(cases)
    if not subset or not all((c.get("metrics") or {}).get("valid_execution") for c in subset):
        return None

    def _term(reason):
        return "no_legal_action" if reason in ("empty_output", "all_candidates_invalid") else reason

    payload = []
    for c in subset:
        m = c["metrics"]
        payload.append({
            "instance_id": m.get("instance_id"),
            "obj": round(float(m.get("objective") or 0.0), 6),
            "placed": int(m.get("placed_count") or 0),
            "h": round(float(m.get("normalized_height") or 0.0), 5),
            "term": _term(m.get("termination_reason")),
        })
    return digest(payload)


def behavior_key(cases):
    """只比较固定池的实际状态转移与终止；忽略分数、候选来源和耗时。"""
    if not all(c["metrics"]["valid_execution"] for c in cases):
        return None
    def terminal_kind(reason):
        return "no_legal_action" if reason in ("empty_output", "all_candidates_invalid") else reason
    return digest([{ "instance_id": c["metrics"]["instance_id"],
                     "termination_reason": terminal_kind(c["metrics"]["termination_reason"]),
                     "states": [(r["state_before"], r["state_after"]) for r in c["traces"]]}
                   for c in cases])


def summarize_trace_slot_stats(traces: list[dict]) -> dict:
    """Summarize candidate slot utilization and invalid/duplicate waste from episode traces."""
    steps = 0
    total_raw = 0
    total_legal = 0
    total_duplicates = 0
    total_invalid = 0
    reasons: Counter = Counter()
    for row in traces or []:
        cc = row.get("candidate_counts") or {}
        if not cc:
            continue
        steps += 1
        total_raw += int(cc.get("raw") or 0)
        total_legal += int(cc.get("legal") or 0)
        total_duplicates += int(cc.get("duplicates") or 0)
        total_invalid += int(cc.get("invalid") or 0)
        for k, v in (row.get("invalid_reasons") or {}).items():
            reasons[str(k)] += int(v or 0)
    return {
        "steps": steps,
        "total_raw": total_raw,
        "total_legal": total_legal,
        "total_duplicates": total_duplicates,
        "total_invalid": total_invalid,
        "invalid_reasons": dict(reasons),
    }


def strip_case_traces(cases):
    """Return lightweight copies keeping metrics, peak_raw_candidates, and slot stats while dropping heavy traces."""
    slim = []
    for c in cases:
        traces = c.get("traces") or []
        peak = c.get("peak_raw_candidates")
        if peak is None:
            peak = max((len(r.get("raw_candidates", [])) for r in traces), default=0)
        slot_stats = c.get("candidate_slot_stats")
        if slot_stats is None and traces:
            slot_stats = summarize_trace_slot_stats(traces)
        slim.append({
            **{k: v for k, v in c.items() if k != "traces"},
            "peak_raw_candidates": int(peak),
            **({"candidate_slot_stats": slot_stats} if slot_stats is not None else {}),
            "traces": [],
        })
    return slim


def hydrate_cases_from_node_dir(node_dir: Path, cases):
    """Load step traces from disk on demand only for the active node (prevents 10GB RAM OOM on 80+ nodes)."""
    if not cases or any(c.get("traces") for c in cases):
        return cases
    hydrated = []
    for index, c in enumerate(cases):
        case_id = c.get("case_id", f"case_{index:02d}")
        trace_path = Path(node_dir) / "cases" / case_id / "traces" / "dev_episode.jsonl"
        rows = (
            [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if trace_path.is_file()
            else []
        )
        hydrated.append({**c, "traces": rows})
    return hydrated


def load_node(store, name, roles=ROLES, *, load_traces=False):
    root = store.path / "nodes" / name
    programs = {r: root/"programs"/f"{r}.py" for r in roles}
    pool = read_json(root/"pool.json")
    cases = []
    for index, metrics in enumerate(pool["cases"]):
        case_id = f"case_{index:02d}"
        case_root = root/"cases"/case_id
        rows = (
            [json.loads(l) for l in (case_root/"traces/dev_episode.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            if load_traces and (case_root/"traces/dev_episode.jsonl").is_file()
            else []
        )
        ep_path = case_root / "evaluations" / "dev_episode.json"
        errors = read_json(ep_path)["evaluation"]["error_records"] if ep_path.is_file() else []
        cases.append({"case_id": case_id, "metrics": metrics, "errors": errors, "traces": rows})
    return NodeResult(programs, cases)


def initial_programs_dir(path):
    """搜索 run 自动取初始节点；单轮 run 或显式节点目录直接取 programs。"""
    root = Path(path).resolve()
    if (root / "nodes").is_dir():
        root = root / "nodes" / "000_initial"
    return root / "programs"

