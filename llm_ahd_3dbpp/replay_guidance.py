"""Bounded packing replay guidance with auditable, same-state evidence."""
import ast
import hashlib
import json
import random
from pathlib import Path

from .artifacts import RunStore
from .controlled_replay import factorial_replay
from .multi_suffix_counterfactual import multi_suffix_factorial_replay
from .search_state import pair_key

EFFECT = {"generator": "effect_generator_given_base_scorer",
          "scorer": "effect_scorer_given_base_generator"}
CVAR_EFFECT = {"generator": "effect_generator_cvar",
               "scorer": "effect_scorer_cvar"}
FLIP_KEY = {"generator": "flip_rate_generator",
            "scorer": "flip_rate_scorer"}
GUIDANCE_REVISION = 5


def choose_role(summary, roles, min_effect, *, max_flip_rate=0.40, max_cvar_drop=0.025):
    """Choose only a positive, cross-suffix-stable substitution opportunity."""
    means = summary.get("mean_effects", {})
    eligible = []
    for role in roles:
        if role not in EFFECT:
            continue
        effect = means.get(EFFECT[role])
        if effect is None:
            continue
        flip = means.get(FLIP_KEY[role])
        cvar_eff = means.get(CVAR_EFFECT[role])
        # Reject suffix-sensitive or tail-crashing substitutions when multi-suffix stats are available.
        if flip is not None and flip > max_flip_rate:
            continue
        if cvar_eff is not None and cvar_eff < -max_cvar_drop:
            continue
        risk_adjusted = effect + (0.25 * cvar_eff if cvar_eff is not None else 0.0)
        eligible.append((risk_adjusted, effect, role))
    if not eligible:
        return None
    _, effect, role = max(eligible)
    return role if effect >= min_effect else None


def _credit_magnitude(step):
    val = step.get("gae")
    if val is None:
        val = step.get("td_error")
    if val is None:
        val = 0.0
    return abs(float(val))


def _action_geometry(action):
    """Compare selected placements strictly by geometry, ignoring metadata like 'source'."""
    if action is None:
        return None
    if isinstance(action, dict) and "position" in action and "oriented_size" in action:
        return (tuple(action["position"]), tuple(action["oriented_size"]))
    return action


def _role_code_signature(path) -> str:
    """Normalize Python module code via AST dump (ignoring comments/whitespace)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        return ast.dump(ast.parse(text), include_attributes=False)
    except SyntaxError:
        return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def _step_for_case(source, donor_case, instance, feedback_case=None, fraction=0.5):
    """Select an informative non-dead intervention step with a complete observed prefix."""
    placed = source["metrics"]["placed_count"]
    num_items = len(instance["items"])
    trace_steps = {row["step_index"] for row in source.get("traces", []) if isinstance(row.get("step_index"), int)}
    choices = [s for s in (feedback_case or {}).get("steps", [])
               if isinstance(s.get("step_index"), int) and s["step_index"] in trace_steps
               and 0 <= s["step_index"] < num_items]
    # Priority 1: critic step with verified missed legal placements (prefer non-terminal, then earliest).
    gap_steps = [s for s in choices
                 if s.get("coverage_probe", {}).get("missed_legal_count", 0) > 0
                 and s["step_index"] <= placed]
    if gap_steps:
        chosen = max(gap_steps, key=lambda s: (not s.get("terminal", False), -s["step_index"]))
        return chosen["step_index"], "critic_selected:" + str(chosen.get("selection_reason", "selected"))
    # Priority 2: first state-divergence step between parent and donor.
    source_by_step = {row["step_index"]: row for row in source.get("traces", []) if isinstance(row.get("step_index"), int)}
    donor_by_step = {row["step_index"]: row for row in (donor_case or {}).get("traces", []) if isinstance(row.get("step_index"), int)}
    for k in sorted(source_by_step):
        if not (0 <= k < placed and k < num_items):
            continue
        if k not in donor_by_step:
            continue
        s_row, d_row = source_by_step[k], donor_by_step[k]
        if ("state_before" in s_row and "state_before" in d_row
                and s_row["state_before"] == d_row["state_before"]
                and (_action_geometry(s_row.get("selected")) != _action_geometry(d_row.get("selected"))
                     or s_row.get("state_after") != d_row.get("state_after"))):
            return k, "first_donor_divergence"
    # Priority 3: non-terminal critic-selected step with highest credit magnitude.
    non_terminal = [s for s in choices if not s.get("terminal") and s["step_index"] < placed]
    if non_terminal:
        chosen = max(non_terminal, key=lambda s: (_credit_magnitude(s), -s["step_index"]))
        return chosen["step_index"], "critic_selected:" + str(chosen.get("selection_reason", "selected"))
    # Priority 4: non-terminal fixed-fraction fallback.
    step = min(int(placed * fraction), num_items - 1, max(0, placed - 1))
    return step, "fixed_fraction_fallback"


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _valid_case_objectives(cases):
    objectives = {}
    for c in cases:
        m = c.get("metrics", {})
        iid = m.get("instance_id")
        obj = m.get("objective")
        if iid is not None and m.get("valid_execution") and obj is not None:
            objectives[iid] = float(obj)
    return objectives


def _select_complementary_donor(parent, cache, parent_key, max_cases, roles=None):
    parent_programs = cache[parent.name].programs
    check_roles = tuple(
        r for r in (roles if roles is not None else tuple(EFFECT))
        if r in parent_programs
    )
    parent_sigs = {r: _role_code_signature(parent_programs[r]) for r in check_roles}
    candidates = [
        node for node in cache
        if node != parent.name
        and pair_key(cache[node].programs) != parent_key
        and all(
            r in cache[node].programs
            and _role_code_signature(cache[node].programs[r]) != parent_sigs[r]
            for r in check_roles
        )
        and all(c.get("metrics", {}).get("valid_execution") and c.get("metrics", {}).get("objective") is not None
                for c in cache[node].cases)
    ]
    if not candidates:
        return None
    parent_objs = _valid_case_objectives(cache[parent.name].cases)
    parent_mean = (sum(parent_objs.values()) / len(parent_objs)) if parent_objs else None

    def _mean_obj(name):
        donor_cases = cache[name].cases
        return (sum(c["metrics"]["objective"] for c in donor_cases) / len(donor_cases)) if donor_cases else 0.0

    pool = candidates
    if parent_mean is not None:
        competitive = [name for name in candidates if _mean_obj(name) >= parent_mean - 0.03]
        if competitive:
            pool = competitive

    def score(name):
        donor_cases = cache[name].cases
        donor_objs = _valid_case_objectives(donor_cases)
        common = [iid for iid in parent_objs if iid in donor_objs]
        if common:
            gains = sorted((max(0.0, donor_objs[iid] - parent_objs[iid]) for iid in common), reverse=True)
            top_k_gain = sum(gains[:max_cases])
        else:
            top_k_gain = 0.0
        mean_obj = _mean_obj(name)
        return (-top_k_gain, -mean_obj, name)

    return min(pool, key=score)


def collect_guidance(store, parent, cache, instances, config, penalty, options, feedback=None):
    """Sample gap-driven dev cases reproducibly and compare one complementary archived donor."""
    parent_key = pair_key(cache[parent.name].programs)
    swapped_roles = tuple(
        r for r in options.get("roles", tuple(EFFECT))
        if r in EFFECT and r in cache[parent.name].programs
    )
    donor = _select_complementary_donor(parent, cache, parent_key, options["max_cases"], roles=swapped_roles)
    if donor is None:
        has_other_valid = any(
            node != parent.name
            and all(c.get("metrics", {}).get("valid_execution") and c.get("metrics", {}).get("objective") is not None
                    for c in cache[node].cases)
            for node in cache
        )
        return {
            "status": "no_distinct_donor" if has_other_valid else "no_donor",
            "selected_role": None,
            "mean_effects": {},
        }
    root = RunStore(Path(store) / donor)
    saved = root.path / "guidance.json"
    feedback_cases = (feedback or {}).get("cases", [])
    from .search_state import hydrate_cases_from_node_dir
    nodes_root = Path(store).resolve().parents[1]
    parent_cases_hyd = hydrate_cases_from_node_dir(nodes_root / parent.name, cache[parent.name].cases)
    donor_cases_hyd = hydrate_cases_from_node_dir(nodes_root / donor, cache[donor].cases)
    by_instance = {c.get("metrics", {}).get("instance_id"): c for c in feedback_cases}
    donor_by_instance = {
        c.get("metrics", {}).get("instance_id"): c
        for c in donor_cases_hyd
        if c.get("metrics", {}).get("instance_id") is not None
    }
    eligible = []
    for instance, source in zip(instances, parent_cases_hyd):
        if source["metrics"].get("instance_id") != instance["instance_id"]:
            raise ValueError("Replay instance and source metrics are not aligned")
        if source["metrics"].get("valid_execution") and source["metrics"].get("placed_count", 0) > 0:
            iid = instance["instance_id"]
            donor_case = donor_by_instance.get(iid)
            p_obj = source["metrics"].get("objective")
            d_obj = (donor_case or {}).get("metrics", {}).get("objective")
            if p_obj is not None and d_obj is not None:
                pos_gap = max(0.0, float(d_obj) - float(p_obj))
                abs_gap = abs(float(d_obj) - float(p_obj))
            else:
                pos_gap = 0.0
                abs_gap = 0.0
            step, reason = _step_for_case(source, donor_case, instance, by_instance.get(iid), options["fraction"])
            eligible.append((instance, source, donor_case, step, reason, pos_gap, abs_gap))
    eligible.sort(key=lambda row: row[0]["instance_id"])
    rng = random.Random(options.get("seed", 0))
    tied = [(*row, rng.random()) for row in eligible]
    tied.sort(key=lambda row: (-row[5], -row[6], row[7]))
    ms_opts = options.get("multi_suffix") or {}
    ms_enabled = bool(ms_opts.get("enabled", False))
    ms_k = max(1, int(ms_opts.get("k_suffixes", 5)))
    ms_max_cases = int(ms_opts.get("max_cases", min(options["max_cases"], 6))) if ms_enabled else options["max_cases"]
    ms_tail_alpha = float(ms_opts.get("tail_alpha", 0.25))
    ms_epi_thresh = float(ms_opts.get("epistasis_threshold", 0.25))
    ms_max_flip = float(ms_opts.get("max_flip_rate", 0.40))
    chosen = [row[:7] for row in tied[:min(ms_max_cases, len(tied))]]
    # Cache identity includes exact data, trajectory prefixes, donor traces, module source and task configuration.
    fingerprint = _digest({
        "revision": GUIDANCE_REVISION,
        "parent": parent_key,
        "donor": pair_key(cache[donor].programs),
        "config": config,
        "penalty": penalty,
        "options": options,
        "selected": [
            (i, s["traces"], (d or {}).get("traces", []), step, reason, pos_gap, abs_gap)
            for i, s, d, step, reason, pos_gap, abs_gap in chosen
        ],
    })
    if saved.is_file():
        cached = json.loads(saved.read_text(encoding="utf-8"))
        if cached.get("cache_fingerprint") == fingerprint:
            return cached
    rows, skipped = [], []
    for c_idx, (instance, source, _, step, reason, _, _) in enumerate(chosen):
        try:
            if ms_enabled and ms_k > 1:
                result = multi_suffix_factorial_replay(
                    root.path / instance["instance_id"],
                    instance,
                    config,
                    cache[parent.name].programs,
                    cache[donor].programs,
                    source["traces"],
                    step,
                    instances,
                    penalty,
                    k_suffixes=ms_k,
                    tail_alpha=ms_tail_alpha,
                    epistasis_threshold=ms_epi_thresh,
                    seed=int(options.get("seed", 0)) + c_idx * 97,
                )
            else:
                result = factorial_replay(
                    root.path / instance["instance_id"],
                    instance,
                    config,
                    cache[parent.name].programs,
                    cache[donor].programs,
                    source["traces"],
                    step,
                    penalty,
                )
        except ValueError as exc:
            skipped.append({"instance_id": instance["instance_id"], "step_index": step, "reason": str(exc)})
            continue
        row_entry = {
            "instance_id": instance["instance_id"],
            "step_index": step,
            "step_selection": reason,
            "comparisons": result["comparisons"],
            **{key: result[key] for key in (*EFFECT.values(), "interaction")},
        }
        if ms_enabled and ms_k > 1:
            for extra_k in (
                "effect_generator_cvar",
                "effect_scorer_cvar",
                "interaction_cvar",
                "flip_rate_generator",
                "flip_rate_scorer",
                "epistasis_ratio",
                "high_epistasis",
                "k_suffixes_valid",
            ):
                row_entry[extra_k] = result.get(extra_k)
        rows.append(row_entry)
    metric_keys = [*EFFECT.values(), "interaction"]
    if ms_enabled and ms_k > 1:
        metric_keys.extend([
            "effect_generator_cvar",
            "effect_scorer_cvar",
            "interaction_cvar",
            "flip_rate_generator",
            "flip_rate_scorer",
        ])
    means = {}
    for key in metric_keys:
        valid_values = [row[key] for row in rows if row.get(key) is not None]
        if valid_values:
            means[key] = sum(valid_values) / len(valid_values)
    if "interaction" in means:
        eg_m = abs(means.get(EFFECT["generator"], 0.0))
        es_m = abs(means.get(EFFECT["scorer"], 0.0))
        eta_global = abs(means["interaction"]) / (eg_m + es_m + 1e-6)
        means["epistasis_ratio"] = round(eta_global, 5)
        means["high_epistasis"] = bool(
            abs(means["interaction"]) >= float(options.get("min_effect", 0.01))
            and eta_global >= ms_epi_thresh
        )
    aggregates = {}
    for role in EFFECT:
        deltas = [c["outcome"]["utilization"]["delta"] for row in rows for c in row["comparisons"]
                  if c["intervention"]["module"] == role and c["outcome"]["utilization"]["delta"] is not None]
        aggregates[role] = {"valid_pairs": len(deltas), "improved": sum(x > 0 for x in deltas),
                            "unchanged": sum(x == 0 for x in deltas), "decreased": sum(x < 0 for x in deltas),
                            "mean_utilization_delta": sum(deltas) / len(deltas) if deltas else None}
    result = {"status": "measured" if means else "no_valid_prefix", "parent": parent.name,
              "donor": donor, "schema_revision": GUIDANCE_REVISION, "cache_fingerprint": fingerprint,
              "multi_suffix_enabled": bool(ms_enabled and ms_k > 1),
              "k_suffixes": ms_k if ms_enabled else 1,
              "sampling": {"rule": "gap-driven eligible development cases with seeded tie-breaker",
                           "donor_selection_rule": "top_k_positive_gain_then_mean_then_name",
                           "seed": options.get("seed", 0),
                           "eligible_count": len(eligible),
                           "selected_case_ids": [i["instance_id"] for i, _, _, _, _, _, _ in chosen],
                           "case_gaps": [{"instance_id": i["instance_id"], "pos_gap": pg, "abs_gap": ag}
                                         for i, _, _, _, _, pg, ag in chosen]},
              "fixed_fraction_fallback": options["fraction"], "cases": rows, "skipped": skipped,
              "mean_effects": means, "utilization_summary": aggregates,
              "selected_role": choose_role({"mean_effects": means}, options["roles"], options["min_effect"], max_flip_rate=ms_max_flip)}
    root.json("guidance.json", result)
    return result
