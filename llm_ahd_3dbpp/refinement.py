"""Optional Stage-2 controls; all comparisons use development data only."""
from copy import deepcopy
from math import isfinite


def group_comparison(candidate, anchor, base_ids, max_drop, *, mode="hard", penalty_weight=1.):
    base = list(base_ids)
    extension = sorted(set(anchor) - set(base))
    complete = all(i in candidate and i in anchor and
                   isinstance(candidate[i], (int, float)) and isfinite(candidate[i]) and
                   isinstance(anchor[i], (int, float)) and isfinite(anchor[i])
                   for i in base + extension)
    result = {"base_count": len(base), "extension_count": len(extension),
              "complete": complete, "max_base_mean_drop": max_drop}
    for label, ids in (("base", base), ("extension", extension)):
        if complete and ids:
            result[label + "_mean"] = sum(candidate[i] for i in ids) / len(ids)
            result[label + "_anchor_mean"] = sum(anchor[i] for i in ids) / len(ids)
            result[label + "_delta"] = result[label + "_mean"] - result[label + "_anchor_mean"]
        else:
            result[label + "_mean"] = result[label + "_anchor_mean"] = result[label + "_delta"] = None
    result["preservation_mode"] = mode
    result["within_legacy_tolerance"] = bool(complete and base and result["base_delta"] >= -max_drop - 1e-12)
    result["base_loss"] = max(0., -result["base_delta"]) if complete and base else None
    result["soft_penalty"] = penalty_weight * result["base_loss"] if mode == "soft" and complete and base else 0.
    result["allowed"] = bool(complete and base and (mode == "soft" or result["within_legacy_tolerance"]))
    return result


def subset_base_penalty(cases, base_reference, weight=1.):
    """Paired loss estimate on the ordinary cases present in an inner subset."""
    paired = [(c["metrics"]["objective"], base_reference[c["metrics"]["instance_id"]])
              for c in cases if c["metrics"]["instance_id"] in base_reference]
    return weight * max(0., sum(reference-value for value,reference in paired)/len(paired)) if paired else 0.


def select_refinement_parent(proposed, anchor, elite, entries, events, iteration, cfg):
    def bridge(name):
        entry = entries.get(name, {})
        return bool(entry.get("refinement_base_failed") or entry.get("refinement_retention_allowed") is False)
    chosen, reason = proposed, "ordinary_archive_selection"
    history = [bool(e.get("refinement_parent_selection", {}).get("is_bridge", bridge(e.get("parent"))))
               for e in events]
    streak = 0
    for value in reversed(history):
        if not value:
            break
        streak += 1
    window = cfg.get("bridge_window", 8)
    recent = history[-(window - 1):] if window > 1 else []
    if iteration % cfg.get("anchor_interval", 4) == 0:
        chosen, reason = anchor, "periodic_original_anchor"
    elif bridge(proposed) and (streak >= cfg.get("max_bridge_streak", 2) or
                              sum(recent) + 1 > int(window * cfg.get("max_bridge_fraction", .5))):
        chosen = elite if not bridge(elite) else anchor
        reason = "bridge_exposure_cap"
    return chosen, {"proposed": proposed, "chosen": chosen, "anchor": anchor,
                    "reason": reason, "is_bridge": bridge(chosen),
                    "previous_bridge_streak": streak, "recent_bridge_count": sum(recent)}


def ground_witness(evidence, row, max_boxes=24):
    """Attach geometry and interpretable feature deltas only to state-verified witnesses."""
    result = deepcopy(evidence)
    if not result.get("state_aligned"):
        return result
    state = row["state_before"]
    dims = state["bin_size"]
    boxes = [list(p["position"]) + list(p["oriented_size"]) for p in state.get("placed_items", [])]

    def features(action):
        x, y, z = action["position"]
        w, d, h = action["oriented_size"]
        wall = ((x == 0) + (x + w == dims[0])) * d * h + ((y == 0) + (y + d == dims[1])) * w * h
        support = w * d if z == 0 else sum(
            max(0, min(x+w, a+u)-max(x,a)) * max(0, min(y+d,b+v)-max(y,b))
            for a,b,c,u,v,t in boxes if c+t == z)
        ex = max([x+w] + [a+u for a,b,c,u,v,t in boxes])
        ey = max([y+d] + [b+v for a,b,c,u,v,t in boxes])
        ez = max([z+h] + [c+t for a,b,c,u,v,t in boxes])
        return {"z": z, "top": z+h, "height_after": max(state.get("current_height", 0),z+h),
                "footprint": w*d, "wall_contact_area": wall,
                "support_ratio": support / max(1, w*d), "envelope_volume": ex*ey*ez}

    def score(action):
        for candidate, value in zip(row.get("legal_candidates", []), row.get("scores", [])):
            if candidate.get("position") == action.get("position") and candidate.get("oriented_size") == action.get("oriented_size"):
                return value
        return None

    target, reference = result.get("target_action"), result.get("reference_action")
    if not target or not reference:
        return result
    actual = row.get("selected")
    if actual and any(actual.get(k) != target.get(k) for k in ("position", "oriented_size")):
        # Same incoming state does not imply the same decision under a revised scorer.
        # The stored action gain is not a measured gain over this new decision.
        from .feedback import _STALE_STEP_EVIDENCE_KEYS
        return {**{k:v for k,v in result.items() if k not in _STALE_STEP_EVIDENCE_KEYS},
                "state_aligned": False, "repair_status": "parent_action_changed_requires_reverification"}
    tf, rf = features(target), features(reference)
    # Closest boxes to either action first when full geometry exceeds the explicit cap.
    def distance(box):
        return min(sum(abs(box[i]-a["position"][i]) for i in range(3)) for a in (target, reference))
    chosen = boxes if len(boxes) <= max_boxes else sorted(boxes, key=distance)[:max_boxes]
    result["repair_context"] = {
        "state_geometry": {"bin_size": dims, "current_height": state.get("current_height"),
                           "placed_count": len(boxes), "placed_boxes": chosen,
                           "geometry_truncated": len(boxes) > max_boxes,
                           "box_format": "x,y,z,w,d,h"},
        "target_features": tf, "reference_features": rf,
        "feature_delta": {k: rf[k]-tf[k] for k in tf},
        "target_score": score(target), "reference_score": score(reference),
        "reference_gap_fraction": ((max(row["scores"])-score(reference)) / max(0.000001, max(row["scores"])-min(row["scores"])))
                                  if row.get("scores") and score(reference) is not None else None,
        "gain_provenance": "Stored repair gain was verified on the starting policy; current state and chosen action match. Re-evaluate edited programs."}
    return result
