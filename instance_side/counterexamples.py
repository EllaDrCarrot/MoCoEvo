"""Evidence for optimization-quality counterexamples on concrete test instances."""

import hashlib
import json
from math import prod
from pathlib import Path

from llm_ahd_3dbpp.artifacts import RunStore
from llm_ahd_3dbpp.metrics import packing_objective
from llm_ahd_3dbpp.config import settings
from llm_ahd_3dbpp.domain import (
    Item,
    PlacementCandidate,
    StepTrace,
    candidate_from_data,
    digest as domain_digest,
    state_from_data,
    to_data,
)
from llm_ahd_3dbpp.environment import OnlineEnvironment
from llm_ahd_3dbpp.evaluation import evaluate_pool, verify_trace
from llm_ahd_3dbpp.geometry import validate_candidate
from llm_ahd_3dbpp.heuristics.primitives import face_points, unique_rotations


def action_key(candidate):
    if candidate is None:
        return None
    return (tuple(candidate["position"]), tuple(candidate["oriented_size"]))


def state_before_signature(state_before, item):
    """Canonical physical state signature matching llm_ahd_3dbpp.feedback._state_signature_hashes."""
    placed = state_before.get("placed_items", []) if isinstance(state_before, dict) else []
    geom_sorted = sorted(
        (tuple(p["position"]), tuple(p["oriented_size"]))
        for p in placed
        if isinstance(p, dict) and "position" in p and "oriented_size" in p
    )
    digest = domain_digest(geom_sorted)
    return {
        "state_before_hash": digest,
        "packed_boxes_hash": digest,
        "packed_count": len(geom_sorted),
        "current_item": list(item["size"]) if isinstance(item, dict) and "size" in item else None,
    }


def relative_counterexample(target_case, reference_case, target_name, reference_name):
    """Locate the first differing action while both policies still share a state.

    A reference action is a repair *lead*, not a proof that the target module can
    be repaired by the LLM or that the reference is globally optimal.
    """
    a, b = target_case["traces"], reference_case["traces"]
    for target_step, reference_step in zip(a, b):
        if (target_step["item"] != reference_step["item"] or
                target_step["state_before"] != reference_step["state_before"]):
            break
        wanted = action_key(reference_step["selected"])
        actual = action_key(target_step["selected"])
        if wanted == actual:
            continue
        target_legal = {action_key(c) for c in target_step["legal_candidates"]}
        if wanted is None:
            kind = "reference_terminates"
        elif wanted in target_legal:
            kind = "candidate_ranking"
        else:
            kind = "candidate_coverage"
        sig = state_before_signature(target_step["state_before"], target_step["item"])
        return {"target": target_name, "reference": reference_name,
                "step_index": target_step["step_index"], "signal": kind,
                "same_state_before": True, **sig,
                "target_action": target_step["selected"],
                "reference_action": reference_step["selected"],
                "target_legal_candidates": len(target_step["legal_candidates"]),
                "reference_legal_candidates": len(reference_step["legal_candidates"]),
                "reference_action_offered_by_target": wanted in target_legal,
                "note": "Observed relative-performance witness; code repair is not guaranteed."}
    return None


def forced_reference_action_probe(store, instance, config, target_programs, target_case,
                                  counterexample, height_penalty):
    """Test whether one reference decision improves the target's *own* continuation.

    This tests a local behavioral repair opportunity, not whether an LLM can edit
    code successfully. The original target policy is resumed immediately after
    the forced action. The intervention and all future outcomes are saved.
    """
    step = counterexample["step_index"]
    action = counterexample["reference_action"]
    result = {"intervention": "force_one_reference_action_then_resume_target",
              "step_index": step, "valid": False,
              "target_objective": target_case["metrics"]["objective"]}
    if action is None or step >= len(instance["items"]):
        result["reason"] = "no_reference_placement"
        return result
    protocol = settings(config)[0]
    prefix = target_case["traces"][:step]
    if prefix:
        env = verify_trace(instance, prefix, protocol)
    else:
        env = OnlineEnvironment(tuple(instance["bin_size"]),
                                [Item(row["item_id"], tuple(row["size"])) for row in instance["items"]],
                                protocol)
    if env.done or env.view().step_index != step:
        result["reason"] = "target_prefix_unavailable"
        return result
    candidate = candidate_from_data(action)
    state, item = env.view(), env.current_item
    validity = validate_candidate(state, item, candidate, protocol)
    if not validity.valid:
        result.update(reason="reference_action_invalid_in_target_state",
                      geometry_reason=validity.reason)
        return result
    env.commit(candidate)
    forced = StepTrace(step, to_data(item), to_data(state), to_data(env.view()),
                       [action], [action], [{"original_index": 0, **to_data(validity)}],
                       [action], [0.0], [0], action, protocol.tie_break,
                       {"raw": 1, "duplicates": 0, "unique": 1, "invalid": 0, "legal": 1},
                       {}, {"intervention": "forced_reference_action"},
                       env.termination_reason, None)
    run = RunStore(store)
    if env.done:
        verify_trace(instance, [*prefix, to_data(forced)], protocol)
        objective = packing_objective(env.progress()["placed_volume"] / prod(instance["bin_size"]),
                                     env.view().current_height / instance["bin_size"][2], height_penalty)
        result.update(valid=True, forced_action=action, resumed_objective=objective,
                      resumed_placed_count=env.progress()["placed_count"],
                      gain=objective - target_case["metrics"]["objective"],
                      reason="evaluated_terminal_action")
        run.json("repair_probe.json", result)
        return result
    resumed = evaluate_pool(run, [instance], config, target_programs, height_penalty,
                            split=instance["split"],
                            prefixes={instance["instance_id"]: [*prefix, to_data(forced)]})[0]
    metrics = resumed["metrics"]
    result.update(valid=metrics["valid_execution"], forced_action=action,
                  resumed_objective=metrics["objective"],
                  resumed_placed_count=metrics["placed_count"],
                  gain=(metrics["objective"] - target_case["metrics"]["objective"])
                       if metrics["objective"] is not None and
                          target_case["metrics"]["objective"] is not None else None,
                  reason="evaluated" if metrics["valid_execution"] else "continuation_execution_error")
    run.json("repair_probe.json", result)
    return result


def _expanded_legal_candidates(state, item, protocol, limit):
    bw, bd, bh = state.bin_size
    points = {(0, 0, 0), *face_points(state)}
    max_x = max_y = max_z = 0
    for p in state.placed_items:
        px, py, pz = p.position
        sx, sy, sz = p.oriented_size
        ex, ey, ez = px + sx, py + sy, pz + sz
        max_x, max_y, max_z = max(max_x, ex), max(max_y, ey), max(max_z, ez)
        points.update((
            (ex, py, pz), (px, ey, pz), (px, py, ez),
            (ex, py, ez), (px, ey, ez), (ex, ey, ez),
            (ex, 0, 0), (0, ey, 0), (0, 0, ez),
        ))
    ordered_pts = sorted(
        (pt for pt in points if 0 <= pt[0] < bw and 0 <= pt[1] < bd and 0 <= pt[2] < bh),
        key=lambda pt: (pt[2], pt[1], pt[0]),
    )
    rotations = unique_rotations(item, protocol.allow_rotations)
    legal = []
    checked = 0
    for pt in ordered_pts:
        for sz in rotations:
            if pt[0] + sz[0] > bw or pt[1] + sz[1] > bd or pt[2] + sz[2] > bh:
                continue
            checked += 1
            cand = PlacementCandidate(pt, sz, "local_oracle_probe")
            if validate_candidate(state, item, cand, protocol).valid:
                nx = max(max_x, pt[0] + sz[0])
                ny = max(max_y, pt[1] + sz[1])
                nz = max(max_z, pt[2] + sz[2])
                flush = int(pt[0] == 0) + int(pt[1] == 0) + int(pt[2] == 0) + int(pt[0] + sz[0] == bw) + int(pt[1] + sz[1] == bd)
                rank_key = (max(state.current_height, pt[2] + sz[2]), pt[2], nx * ny * nz, -flush, pt[1], pt[0], sz)
                legal.append((rank_key, cand))
            if checked >= limit:
                break
        if checked >= limit:
            break
    legal.sort(key=lambda pair: pair[0])
    return [c for _, c in legal]


def local_oracle_counterexample(store, instance, config, target_programs, target_case,
                                target_name, height_penalty, *, max_steps=3,
                                probe_candidates=512, min_gain=0.01):
    """Discover a verified single-step improvement when target beats legacy references.

    Uses only current-step geometry (no future item leakage) to propose candidate
    interventions, then verifies whether forcing one legal placement improves the
    target's own continuation on this development candidate.
    """
    rows = target_case.get("traces") or []
    metrics = target_case.get("metrics") or {}
    if not rows or not metrics.get("valid_execution") or metrics.get("objective") is None:
        return None, None
    protocol = settings(config)[0]
    candidate_steps = []
    last_idx = len(rows) - 1
    if rows[last_idx].get("selected") is None:
        candidate_steps.append(last_idx)
        if last_idx >= 1:
            candidate_steps.append(last_idx - 1)
    placed_rows = [i for i, r in enumerate(rows) if r.get("selected") is not None]
    if placed_rows:
        jump_idx = max(
            placed_rows,
            key=lambda i: rows[i]["state_after"]["current_height"] - rows[i]["state_before"]["current_height"],
        )
        candidate_steps.append(jump_idx)
        candidate_steps.append(placed_rows[len(placed_rows) // 3])
    dedup_steps = []
    for s in candidate_steps:
        if 0 <= s < len(rows) and s not in dedup_steps:
            dedup_steps.append(s)
        if len(dedup_steps) >= max_steps:
            break

    best_ce, best_probe = None, None
    best_gain = -1.0
    root_path = Path(store)
    for s in dedup_steps:
        row = rows[s]
        state = state_from_data(row["state_before"])
        item = Item(row["item"]["item_id"], tuple(row["item"]["size"]))
        legal_pool = _expanded_legal_candidates(state, item, protocol, probe_candidates)
        if not legal_pool:
            continue
        actual = action_key(row.get("selected"))
        target_legal = {action_key(c) for c in row.get("legal_candidates", [])}
        missed_alts = [c for c in legal_pool if (c.position, c.oriented_size) != actual and (c.position, c.oriented_size) not in target_legal]
        ranked_alts = [c for c in legal_pool if (c.position, c.oriented_size) != actual and (c.position, c.oriented_size) in target_legal]
        trials = []
        if missed_alts:
            trials.append(("candidate_coverage", missed_alts[0]))
        if ranked_alts:
            trials.append(("candidate_ranking", ranked_alts[0]))
        for t_idx, (kind, alt) in enumerate(trials):
            alt_data = to_data(alt)
            sig = state_before_signature(row["state_before"], row["item"])
            ce = {
                "target": target_name,
                "reference": "local_oracle_probe",
                "step_index": row["step_index"],
                "signal": kind,
                "same_state_before": True,
                **sig,
                "target_action": row.get("selected"),
                "reference_action": alt_data,
                "target_legal_candidates": len(row.get("legal_candidates", [])),
                "reference_legal_candidates": len(legal_pool),
                "reference_action_offered_by_target": kind == "candidate_ranking",
                "note": "Verified local single-action continuation witness without reference solver.",
            }
            probe = forced_reference_action_probe(
                root_path / f"step_{s:03d}_trial_{t_idx}",
                instance, config, target_programs, target_case, ce, height_penalty,
            )
            gain = probe.get("gain")
            if probe.get("valid") and gain is not None and gain > best_gain:
                best_gain = float(gain)
                best_ce, best_probe = ce, probe
    if best_ce is not None and best_gain >= min_gain:
        return best_ce, best_probe
    return None, None
