"""Complete-combination evolutionary action planning and context assembly.

This module selects frozen module edit operators (m1, m2, e, s1, r1) and builds
compact reference/donor context for LLM prompts; execution and scoring remain in search.py.
"""
import ast

from .domain import program_id
from .module_pool import ModulePool


def _structural_id(code: str) -> str:
    """Hash algorithm structure ignoring default_params() numeric-only CMA-ES weight tweaks."""
    try:
        tree = ast.parse(code)
        tree.body = [
            n for n in tree.body
            if not (isinstance(n, ast.FunctionDef) and n.name == "default_params")
        ]
        return program_id(ast.unparse(tree))
    except Exception:
        return program_id(code)


STRATEGIES = ("pareto_coevolution", "mcts")
DEFAULTS = {
    "operator_context_chars": 3500,
    "max_reference_programs": 2,
    "peer_code_chars": 3200,
}


def validate_strategy_options(options):
    if options["strategy"] not in STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
    if type(options.get("operator_context_chars", 3500)) is not int or options.get("operator_context_chars", 3500) < 1:
        raise ValueError("search.operator_context_chars must be a positive integer")


def operator_context(plan, role, results, limit):
    """Pass donor/reference code with compact anonymized summary metrics (never raw per-instance arrays)."""
    from .feedback import summarize_case_metrics

    parent_name = plan.get("parent")
    parent_metrics = results[parent_name].metrics if parent_name and parent_name in results else None
    context = dict(plan)
    if plan["donor"]:
        result = results[plan["donor"]]
        code = result.programs[role].read_text(encoding="utf-8")
        context.update(
            donor_code=code[:limit],
            donor_code_truncated=len(code) > limit,
            donor_metrics=summarize_case_metrics(result.metrics, parent_metrics),
            donor_peer_note="Donor scores were measured with its own peer; transfer benefit is unproven.",
        )
    if plan.get("references"):
        context["reference_programs"] = []
        for name in plan["references"]:
            result = results[name]
            code = result.programs[role].read_text(encoding="utf-8")
            context["reference_programs"].append({
                "node": name,
                "code": code[:limit],
                "truncated": len(code) > limit,
                "metrics": summarize_case_metrics(result.metrics, parent_metrics),
            })
    return context


def _complementarity_gain(parent_cases, candidate_cases):
    p_objs = {
        c["metrics"]["instance_id"]: c["metrics"]["objective"]
        for c in parent_cases
        if c.get("metrics", {}).get("valid_execution")
        and c.get("metrics", {}).get("objective") is not None
        and "instance_id" in c.get("metrics", {})
    }
    c_objs = {
        c["metrics"]["instance_id"]: c["metrics"]["objective"]
        for c in candidate_cases
        if c.get("metrics", {}).get("valid_execution")
        and c.get("metrics", {}).get("objective") is not None
        and "instance_id" in c.get("metrics", {})
    }
    common = [iid for iid in p_objs if iid in c_objs]
    if not common:
        return 0.0
    return sum(max(0.0, c_objs[iid] - p_objs[iid]) for iid in common) / len(common)


def plan_evolution_action(parent, role, tree, results, iteration, pool=None,
                          feedback=None, replay=None, events=None, action_selector=None,
                          *, allow_r1: bool = True):
    """Choose a structured evolution operator (m1/m2/e/s1/r1) while keeping peer modules fixed."""
    parent_code = results[parent.name].programs[role].read_text(encoding="utf-8")
    parent_id = _structural_id(parent_code)
    others = [n for n in tree.nodes if n != parent.name and
              _structural_id(results[n].programs[role].read_text(encoding="utf-8")) != parent_id]
    ranked = sorted(others, key=lambda n: (bool(tree.nodes[n].behavior_duplicate_of), -tree.nodes[n].reward, n))
    lineage = []
    seen_lineage_ids = {parent_id}
    node = parent.parent
    while node is not None and node.name in results:
        code_id = _structural_id(results[node.name].programs[role].read_text(encoding="utf-8"))
        if code_id not in seen_lineage_ids:
            lineage.append(node.name)
            seen_lineage_ids.add(code_id)
        node = node.parent
    lineage.reverse()
    max_refs = max(1, int(tree.options.get("max_reference_programs", 2)))
    if len(lineage) > max_refs:
        # Keep earliest root-side distinct ancestor + most recent distinct ancestor(s)
        lineage = [lineage[0], *lineage[-(max_refs - 1):]] if max_refs > 1 else [lineage[-1]]
    available = ["m1", "m2"]
    if ranked:
        available.append("e")
    if len(lineage) >= 1:
        available.append("s1")
    replay_donor = replay.get("donor") if replay and replay.get("status") == "measured" else None
    swap = (pool or ModulePool(results, tree)).swap_candidate(parent.name, role,
        preferred_donor=replay_donor) if (allow_r1 and tree.options.get(
        "module_pool", {}).get("enabled", False)) else None
    if swap and allow_r1:
        available.append("r1")
    if tree.options.get("action_policy", "coverage") == "contextual":
        if action_selector is None:
            from .problems.packing_actions import choose_contextual_action
            action_selector = choose_contextual_action
        action, decision = action_selector(tree, parent, role, available,
            feedback or {}, replay, events or [], swap, replay_donor in ranked)
    else:
        action = tree.select_action(role, available)
        globally_seen = any(key.endswith(":" + action) and stat["visits"] > 0
                            for key, stat in tree.action_stats.items())
        role_seen = tree.action_stats.get(f"{role}:{action}", {}).get("visits", 0) > 0
        rule = ("global_action_coverage" if tree.options.get("action_coverage", False)
                and not globally_seen else "untried_role_action" if not role_seen else "ucb")
        decision = {"policy": "coverage_v1", "chosen_rule": rule,
                    "reason": f"{rule}; available={','.join(available)}"}
    # Select up to max_refs distinct references: (1) replay_donor, (2) top distinct non-duplicate node,
    # (3) most complementary specialist over parent, then fill remaining slots from ranked.
    source_ids = {n: _structural_id(results[n].programs[role].read_text(encoding="utf-8")) for n in ranked}
    references, seen_sources = [], set()

    def add_ref(name):
        if name and name in source_ids and source_ids[name] not in seen_sources and len(references) < max_refs:
            references.append(name)
            seen_sources.add(source_ids[name])

    if replay_donor in ranked:
        add_ref(replay_donor)
    for name in ranked:
        if not tree.nodes[name].behavior_duplicate_of and source_ids[name] not in seen_sources:
            add_ref(name)
            break
    parent_cases = results[parent.name].cases
    specialist_pool = [
        name for name in ranked
        if source_ids[name] not in seen_sources and not tree.nodes[name].behavior_duplicate_of
    ]
    if specialist_pool and len(references) < max_refs:
        best_gain, _, best_specialist = min(
            ((- _complementarity_gain(parent_cases, results[name].cases),
              -tree.nodes[name].reward, name) for name in specialist_pool),
        )
        if -best_gain > 0:
            add_ref(best_specialist)
    for name in ranked:
        add_ref(name)
        if len(references) == max_refs:
            break
    return {"strategy": tree.options.get("strategy", "pareto_coevolution"),
            "parent": parent.name, "operator": action,
            "donor": swap["donor"] if action == "r1" else None,
            "pool_swap": swap if action == "r1" else None,
            "references": references if action == "e" else lineage if action == "s1" else [],
            "available_actions": available, "action_decision": decision,
            "stale_attempts": getattr(tree, "stale_counts", {}).get(parent.name, 0)}


# Backward-compatible alias
mcts_plan = plan_evolution_action
