"""Packing-specific observations for a same-state pair of replay branches."""


def _key(candidate):
    if not isinstance(candidate, dict):
        return None
    pos, size = candidate.get("position"), candidate.get("oriented_size")
    return (tuple(pos), tuple(size)) if pos is not None and size is not None else None


def _candidate(key):
    return {"position": list(key[0]), "oriented_size": list(key[1])}


def _step(case, index):
    return next((row for row in case.get("traces", []) if row.get("step_index") == index), None)


def _score(row, key):
    if row is None or key is None:
        return None
    for candidate, score in zip(row.get("legal_candidates", []), row.get("scores", [])):
        if _key(candidate) == key:
            return score
    return None


def describe_comparison(role, baseline_label, alternative_label, runs, step_index, limit=2):
    """Use observed step data only; never infer feasibility or improvement."""
    before, after = runs[baseline_label], runs[alternative_label]
    b, a = _step(before, step_index), _step(after, step_index)
    bm, am = before["metrics"], after["metrics"]
    valid = bool(bm.get("valid_execution") and am.get("valid_execution"))
    before_set = {_key(c) for c in (b or {}).get("legal_candidates", [])} - {None}
    after_set = {_key(c) for c in (a or {}).get("legal_candidates", [])} - {None}
    before_choice = _key((b or {}).get("selected"))
    after_choice = _key((a or {}).get("selected"))
    observations = {"step_available": b is not None and a is not None,
        "before_counts": (b or {}).get("candidate_counts"),
        "after_counts": (a or {}).get("candidate_counts"),
        "before_selected": _candidate(before_choice) if before_choice else None,
        "after_selected": _candidate(after_choice) if after_choice else None,
        "before_selected_score": _score(b, before_choice),
        "after_selected_score": _score(a, after_choice),
        "before_step_error": (b or {}).get("error"), "after_step_error": (a or {}).get("error")}
    if b is not None and a is not None:
        after_in_before = bool(after_choice is not None and after_choice in before_set)
        before_in_after = bool(before_choice is not None and before_choice in after_set)
        gen_omission = bool(role == "generator" and after_choice is not None and after_choice not in before_set)
        scorer_reversal = bool(
            role == "scorer"
            and before_choice is not None
            and after_choice is not None
            and before_choice != after_choice
            and after_choice in before_set
        )
        observations.update(common_legal_count=len(before_set & after_set),
            before_only_legal_count=len(before_set - after_set),
            after_only_legal_count=len(after_set - before_set),
            same_legal_candidates=before_set == after_set,
            before_only_examples=[_candidate(k) for k in sorted(before_set - after_set)[:limit]],
            after_only_examples=[_candidate(k) for k in sorted(after_set - before_set)[:limit]],
            selected_changed=(before_choice != after_choice) if before_choice and after_choice else None,
            after_selected_in_before_legal=after_in_before,
            before_selected_in_after_legal=before_in_after,
            generator_coverage_omission=gen_omission,
            scorer_ranking_reversal=scorer_reversal)
    else:
        scorer_reversal = False
    results = {"before_valid": bm.get("valid_execution"), "after_valid": am.get("valid_execution"),
        "before_termination": bm.get("termination_reason"), "after_termination": am.get("termination_reason")}
    for metric in ("utilization", "objective"):
        x, y = bm.get(metric), am.get(metric)
        results[metric] = {"before": x, "after": y,
                           "delta": y - x if valid and isinstance(x, (int, float)) and isinstance(y, (int, float)) else None}
    hypotheses = []
    if b is not None and a is not None and after_set - before_set and role == "generator":
        hypotheses.append("Inspect whether the alternative-only legal placements can inform candidate generation; their contribution to the final outcome is unproven.")
    if b is not None and a is not None and before_choice and after_choice and before_choice != after_choice:
        hypotheses.append("Inspect why the selected actions differ; a different selection alone does not establish its downstream effect.")
    if b is not None and a is not None and scorer_reversal:
        hypotheses.append("Scorer ranked a shared legal candidate differently at the same state; inspect whether that ranking trade-off helps downstream packing.")
    return {"intervention": {"module": role, "baseline": baseline_label, "alternative": alternative_label},
            "fixed_conditions": ["same observed state and input suffix", "same task rules", "other module fixed"],
            "observations": observations, "outcome": results, "hypotheses": hypotheses}
