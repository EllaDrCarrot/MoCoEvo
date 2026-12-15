"""算法侧轨迹反馈：非共线纯几何 Afterstate 价值拟合、非平凡基线门控、负向败着步定位与桥接覆盖探查。

在 100% 满支撑协议下剔除了恒等共线的 surface_mean 与 envelope_volume，
改为拟合纯箱体状态（Afterstate）价值 V(s)，既避免未知后续物品噪声，又支持同一步
不同合法候选的 1-step Afterstate Q 排序诊断。
"""
from collections import Counter
from math import prod
import random
from time import perf_counter
import numpy as np

from .metrics import objective_spec, packing_objective
from .domain import (Item, PlacedItem, PlacementCandidate, StateView,
                     candidate_from_data, state_from_data, to_data)
from .geometry import validate_candidate
from .heuristics.pct_ems import supported_ems_candidates
from .heuristics.primitives import face_points, unique_rotations
from .rl import train_value, generalized_advantages


STATE_FEATURES = (
    "bias",
    "utilization",
    "height",
    "envelope_void",
    "surface_std",
    "surface_roughness",
    "flat_plateau_fraction",
    "sliver_gap_fraction",
    "floor_coverage",
    "count_scaled",
)
FEATURES = STATE_FEATURES
OBSERVATION_FEATURES = STATE_FEATURES
FEEDBACK_REVISION = 6


def select_steps(local, options):
    """固定总步数：终止步 + 负向信用（真实决策败着）最显著的前半程与全局关键步。"""
    n = len(local)
    k = min(options["top_steps"], n)
    if not k:
        return {}
    mode = options["step_selection"]
    if mode == "uniform":
        indices = [n - 1] if k == 1 else np.linspace(0, n - 1, k, dtype=int)
        return {int(i): "terminal" if i == n - 1 else "uniform" for i in indices}
    if mode == "random":
        indices = random.Random(options.get("seed", 0)).sample(range(n - 1), k - 1) if n > 1 else []
        return {**{i: "random" for i in indices}, n - 1: "terminal"}
    signal = "gae" if mode == "gae" else "td_error"

    def blunder_priority(i):
        val = local[i].get(signal)
        if val is None:
            # Without value estimates, prefer steps followed by steep remaining-return drop.
            cur = local[i]["mc_return"]
            nxt = local[i + 1]["mc_return"] if i + 1 < n else 0.0
            return abs(cur - nxt - local[i]["reward"]) + 0.01 * abs(cur)
        # Prioritize negative advantages/TD errors (actual suboptimal placements) over lucky arrivals.
        return (-float(val) + 1.0) if val < 0 else (0.05 * float(val))

    selected = {n - 1: "terminal"}
    if k >= 2 and n > 1 and options.get("feedback_layout") != "controlled":
        half = max(1, (n - 1) // 2)
        early = max(range(half), key=blunder_priority)
        selected[early] = "early_blunder_peak"
    for i in sorted(range(n - 1), key=blunder_priority, reverse=True):
        if len(selected) >= k:
            break
        selected.setdefault(i, "blunder_peak")
    return selected


def state_features(state):
    """纯箱体几何状态特征（Afterstate，零共线项，不含未来物品或当前物品尺寸）。"""
    w, d, h = state.bin_size
    surface = np.zeros((w, d), dtype=float)
    int_grid = [[0] * d for _ in range(w)]
    volume = 0
    max_x = max_y = 0
    for p in state.placed_items:
        x, y, z = p.position
        a, b, c = p.oriented_size
        top = z + c
        top_norm = top / h
        surface[x:x + a, y:y + b] = np.maximum(surface[x:x + a, y:y + b], top_norm)
        for ix in range(x, x + a):
            row = int_grid[ix]
            for iy in range(y, y + b):
                if top > row[iy]:
                    row[iy] = top
        volume += a * b * c
        max_x, max_y = max(max_x, x + a), max(max_y, y + b)

    utilization = volume / (w * d * h)
    envelope = (max_x * max_y * state.current_height) / (w * d * h)
    envelope_void = max(0.0, envelope - utilization)

    dx = np.abs(np.diff(surface, axis=0)).mean() if w > 1 else 0.0
    dy = np.abs(np.diff(surface, axis=1)).mean() if d > 1 else 0.0
    roughness = 0.5 * float(dx + dy)

    flat_counts = Counter(int_grid[ix][iy] for ix in range(w) for iy in range(d))
    max_plateau = max(flat_counts.values()) / (w * d) if flat_counts else 1.0

    slivers = 0
    for ix in range(w):
        for iy in range(d):
            cur = int_grid[ix][iy]
            left_h = h if ix == 0 else int_grid[ix - 1][iy]
            right_h = h if ix == w - 1 else int_grid[ix + 1][iy]
            front_h = h if iy == 0 else int_grid[ix][iy - 1]
            back_h = h if iy == d - 1 else int_grid[ix][iy + 1]
            if (left_h > cur and right_h > cur) or (front_h > cur and back_h > cur):
                slivers += 1
    sliver_frac = slivers / (w * d)

    return np.array([
        1.0,
        utilization,
        state.current_height / h,
        envelope_void,
        float(surface.std()),
        roughness,
        float(max_plateau),
        float(sliver_frac),
        float((surface > 0).mean()),
        len(state.placed_items) / 64.0,
    ], dtype=float)


def observation_features(row):
    """Afterstate formulation: state features depend purely on placed container geometry."""
    return state_features(state_from_data(row["state_before"]))


def _afterstate_with_candidate(state: StateView, item_id: int, cand: PlacementCandidate) -> StateView:
    placed = PlacedItem(item_id, cand.position, cand.oriented_size)
    new_h = max(state.current_height, cand.position[2] + cand.oriented_size[2])
    return StateView(state.bin_size, (*state.placed_items, placed), state.step_index + 1, new_h)


def potential(state, height_penalty):
    return packing_objective(
        sum(prod(p.oriented_size) for p in state.placed_items) / prod(state.bin_size),
        state.current_height / state.bin_size[2],
        height_penalty,
    )


def discounted_returns(rewards, gamma):
    """完整 episode 折扣剩余回报；终止 bootstrap=0、无跨 episode 递推。"""
    returns = [0.0] * (len(rewards) + 1)
    for step in reversed(range(len(rewards))):
        returns[step] = returns[step + 1] * gamma + rewards[step]
    return returns[:-1]


def probe_coverage(row, protocol, budget, example_limit, kind="supported_ems_bridge"):
    """检测生成器是否遗漏满支撑 EMS 角点或同高度跨箱桥接落位（避免粗糙 face_points 误报）。"""
    state = state_from_data(row["state_before"])
    item = Item(row["item"]["item_id"], tuple(row["item"]["size"]))
    raw_keys = {(tuple(c["position"]), tuple(c["oriented_size"])) for c in row["raw_candidates"]}
    rots = list(unique_rotations(item, protocol.allow_rotations))

    if kind == "face_points":
        points = sorted(set(face_points(state)), key=lambda p: (p[2], p[1], p[0]))
        pool = [PlacementCandidate(p, size, "critic_probe") for p in points for size in rots]
    else:
        seen_pos_rot = set()
        pool = []
        for c in supported_ems_candidates(state, item, protocol.allow_rotations):
            key = (c.position, c.oriented_size)
            if key not in seen_pos_rot:
                seen_pos_rot.add(key)
                pool.append(PlacementCandidate(c.position, c.oriented_size, "supported_ems_probe"))
        # Coplanar cross-box bridge anchors (positions spanning two boxes sharing top z)
        by_top = {}
        for p in state.placed_items:
            px, py, pz = p.position
            pw, pd, ph = p.oriented_size
            by_top.setdefault(pz + ph, []).append((px, py, px + pw, py + pd))
        bridge_points = set()
        for z, rects in by_top.items():
            if len(rects) < 2:
                continue
            xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
            ys = sorted({r[1] for r in rects} | {r[3] for r in rects})
            for bx in xs[:12]:
                for by in ys[:12]:
                    bridge_points.add((bx, by, z))
        for bp in sorted(bridge_points, key=lambda p: (p[2], p[1], p[0])):
            for size in rots:
                bx, by, bz = bp
                for pos in ((bx, by, bz), (max(0, bx - size[0]), by, bz), (bx, max(0, by - size[1]), bz)):
                    key = (pos, size)
                    if key not in seen_pos_rot:
                        seen_pos_rot.add(key)
                        pool.append(PlacementCandidate(pos, size, "bridge_probe"))

    missed, legal, checked = [], 0, 0
    for c in pool[:budget]:
        checked += 1
        if validate_candidate(state, item, c, protocol).valid:
            legal += 1
            if (c.position, c.oriented_size) not in raw_keys:
                missed.append(to_data(c))
    return {
        "kind": kind,
        "checked": checked,
        "pool_size": len(pool),
        "budget_exhausted": len(pool) > budget,
        "legal_in_probe": legal,
        "missed_legal_count": len(missed),
        "missed_examples": missed[:example_limit],
        "interpretation": "verified_coverage_gap" if missed else "no_witness_not_proof_of_infeasibility",
    }


def cross_fit(episodes, options, artifact_dir=None):
    """按实例组划分交叉拟合，同时计算训练折上的常数基线与非平凡剩余容量基线。"""
    names = list(episodes)
    group_map = options.get("case_groups", {})
    groups = list(dict.fromkeys(group_map.get(n, n) for n in names))
    if len(groups) < 2:
        return {}, {}, {}
    rng = random.Random(options.get("seed", 0))
    rng.shuffle(groups)
    folds = min(options.get("cross_fit_folds", 0) or len(groups), len(groups))
    assignment = {g: i % folds for i, g in enumerate(groups)}
    predictions, models, reports = {}, {}, {}
    for fold in range(folds):
        held = [n for n in names if assignment[group_map.get(n, n)] == fold]
        training = [n for n in names if n not in held]
        if not held or not training:
            continue
        weights, report = train_value([episodes[n] for n in training], options)
        predicted = np.concatenate([episodes[n]["features"] @ weights for n in held])
        const_base = float(np.mean([np.mean(episodes[n]["returns"]) for n in training]))
        mean_final_obj = float(np.mean([episodes[n]["final_potential"] for n in training]))
        report["constant_prediction"] = const_base
        report["mean_final_objective"] = mean_final_obj
        offset = 0
        for name in held:
            length = len(episodes[name]["returns"])
            predictions[name] = np.clip(predicted[offset:offset + length], -options["height_penalty"], 1.0)
            models[name] = weights
            reports[name] = {
                **report,
                "fold": fold,
                "training_cases": training,
                "held_out_cases": held,
                "weights": weights.tolist() if weights is not None else None,
            }
            offset += length
    return predictions, models, reports


def value_quality(episodes, predictions, reports):
    """OOF 诊断：必须同时优于跨步常数均值与非平凡剩余容量基线 max(0, U_bar - Phi(s_t))。"""
    model_errors, constant_errors, remaining_errors = [], [], []
    for name, predicted in predictions.items():
        ep = episodes[name]
        truth = np.asarray(ep["returns"], dtype=float)
        pots = np.asarray(ep["potentials_before"], dtype=float)
        rem_pred = np.maximum(0.0, reports[name]["mean_final_objective"] - pots)
        model_errors.append(float(np.mean((predicted - truth) ** 2)))
        constant_errors.append(float(np.mean((reports[name]["constant_prediction"] - truth) ** 2)))
        remaining_errors.append(float(np.mean((rem_pred - truth) ** 2)))
    if not model_errors:
        return {
            "model_rmse": None,
            "constant_rmse": None,
            "remaining_baseline_rmse": None,
            "beats_constant": False,
            "beats_remaining_baseline": False,
            "reason": "insufficient_independent_groups",
            "scope": "development_oof",
        }
    m = float(np.sqrt(np.mean(model_errors)))
    c_rmse = float(np.sqrt(np.mean(constant_errors)))
    r_rmse = float(np.sqrt(np.mean(remaining_errors)))
    beats_both = (m < c_rmse) and (m < r_rmse)
    return {
        "model_rmse": m,
        "constant_rmse": c_rmse,
        "remaining_baseline_rmse": r_rmse,
        "beats_constant": m < c_rmse,
        "beats_remaining_baseline": m < r_rmse,
        "reason": "improved_over_remaining_baseline" if beats_both else "not_better_than_remaining_baseline",
        "weighting": "equal_episode",
        "scope": "development_oof",
    }


def build_feedback(cases, protocol, options, max_candidates, artifact_dir=None):
    """输入同一父程序在固定开发集上的轨迹，输出非共线 Afterstate 模型、逐步信用和紧凑反馈。"""
    started = perf_counter()
    gamma, penalty = options["gamma"], options["height_penalty"]
    objective = objective_spec(penalty)
    groups = {}
    sequences = {}
    episodes = {}
    mode = options.get("feedback_mode", "rl")
    if mode == "terminal":
        model = {"kind": "none", "samples": 0, "fit_and_feedback_seconds": 0.0, "probe_geometry_checks": 0}
        return model, [], {
            "feedback_revision": FEEDBACK_REVISION,
            "objective": objective,
            "scope": "fixed_development_pool_only",
            "critic": model,
            "cases": [{"case_id": c["case_id"], "metrics": c["metrics"], "errors": c["errors"]} for c in cases],
        }
    for case in cases:
        rows = case["traces"]
        if not case["metrics"]["valid_execution"] or not rows:
            continue
        states_before = [state_from_data(r["state_before"]) for r in rows]
        states_after = [state_from_data(r["state_after"]) for r in rows]
        pots_before = [potential(s, penalty) for s in states_before]
        pots_after = [potential(s, penalty) for s in states_after]
        rewards = [pa - pb for pa, pb in zip(pots_after, pots_before)]
        returns = discounted_returns(rewards, gamma)
        feats_before = [state_features(s) for s in states_before]
        # True terminal step has 0 future return; intermediate steps transition to afterstate s_after.
        next_feats = [state_features(s) for s in states_after[:-1]] + [np.zeros(len(STATE_FEATURES), dtype=float)]
        groups[case["case_id"]] = list(zip(feats_before, returns))
        sequences[case["case_id"]] = (rewards, returns)
        episodes[case["case_id"]] = {
            "features": np.asarray(feats_before, dtype=float),
            "next_features": np.asarray(next_feats, dtype=float),
            "potentials_before": pots_before,
            "final_potential": pots_after[-1],
            "rewards": rewards,
            "returns": returns,
            "rows": rows,
        }
    all_samples = [sample for group in groups.values() for sample in group]
    backend = options.get("value_backend", "linear")
    weights, training = (
        train_value(list(episodes.values()), options)
        if all_samples and mode == "rl" and backend == "linear"
        else (None, {})
    )
    predictions, fold_models, reports = cross_fit(episodes, options, artifact_dir) if mode == "rl" else ({}, {}, {})
    model = {
        "kind": f"{backend}_afterstate_{options.get('value_method', 'mc')}" if mode == "rl" else f"{mode}_only",
        "features": STATE_FEATURES,
        "weights": weights.tolist() if weights is not None else None,
        "gamma": gamma,
        "ridge": options["ridge"],
        "samples": len(all_samples),
        "reward": f"delta({objective['formula']})",
        "feedback_values": "held-out instance groups; pure container afterstate V(s)",
        "state_information": "placed 3D container geometry only; full-rank features; no future items",
    }
    model.update(training=training, cross_fits=reports, trace_lambda=options.get("trace_lambda", 0.95))
    quality = value_quality(episodes, predictions, reports)
    model["value_validation"] = quality
    gate = options.get("value_gate", "baseline")
    use_value = bool(predictions) and (
        gate == "off" or (quality["beats_constant"] and quality["beats_remaining_baseline"])
    )
    model["value_gate"] = gate
    model["effective_feedback_mode"] = ("rl" if use_value else "mc") if mode == "rl" else mode
    model["value_status"] = ("enabled" if use_value else "fallback_mc") if mode == "rl" else "not_requested"
    selection = options["step_selection"]
    if mode == "rl" and not use_value and selection in ("gae", "td"):
        selection = "uniform"
    model["effective_step_selection"] = selection
    if mode == "rl":
        print(
            f"[critic] {model['value_status']}: model_RMSE={quality['model_rmse']}, "
            f"rem_RMSE={quality['remaining_baseline_rmse']}, const_RMSE={quality['constant_rmse']}; gate={gate}",
            flush=True,
        )
    credits, summaries, squared_errors = [], [], []
    probe_checks = 0
    enable_cand_q = bool(options.get("candidate_q", True)) and use_value
    for case in cases:
        case_id, rows = case["case_id"], case["traces"]
        summary = {"case_id": case_id, "metrics": case["metrics"], "steps": []}
        summaries.append(summary)
        if case_id not in groups:
            summary["errors"] = case["errors"]
            summary["critic_status"] = "excluded_execution_error_or_empty"
            continue
        train = case_id in predictions
        values = predictions.get(case_id)
        fold_w = fold_models.get(case_id)
        rewards, returns = sequences[case_id]
        local = []
        for index, row in enumerate(rows):
            terminal = index == len(rows) - 1
            v = float(values[index]) if train else None
            v_next = (0.0 if terminal else float(values[index + 1])) if train else None
            td = rewards[index] + gamma * v_next - v if train else None
            if train:
                squared_errors.append((v - returns[index]) ** 2)
            entry = {
                "case_id": case_id,
                "step_index": row["step_index"],
                "reward": rewards[index],
                "mc_return": returns[index],
                "value": v,
                "next_value": v_next,
                "td_error": td,
                "terminal": terminal,
                "candidate_counts": row["candidate_counts"],
                "at_candidate_cap": row["candidate_counts"]["raw"] >= max_candidates,
            }
            local.append(entry)
        if train:
            _, advantages = generalized_advantages(
                rewards,
                [r["value"] for r in local],
                [r["next_value"] for r in local],
                gamma,
                options.get("trace_lambda", 0.95),
            )
            for entry, advantage in zip(local, advantages):
                entry["gae"] = float(advantage)
        else:
            for entry in local:
                entry["gae"] = None
        credits.extend(local)
        selection_options = {**options, "seed": options.get("seed", 0) + int(case_id.rsplit("_", 1)[-1])}
        selection_options["step_selection"] = selection
        selected = select_steps(local, selection_options)
        probe_kind = options.get("probe_kind", "supported_ems_bridge")
        if probe_kind == "top_corners":
            probe_kind = "supported_ems_bridge"
        for index in sorted(selected):
            row = rows[index]
            state_before = state_from_data(row["state_before"])
            pot_before = potential(state_before, penalty)
            entry = dict(
                local[index],
                item=row["item"],
                selected=row["selected"],
                state_before=row["state_before"],
                invalid_reasons=row["invalid_reasons"],
                termination_reason=row["termination_reason"],
                selection_reason=selected[index],
            )
            probe = probe_coverage(
                row, protocol, options["probe_candidates"], options["candidate_examples"], probe_kind
            )
            probe_checks += probe["checked"]
            entry["coverage_probe"] = probe

            ranked = []
            for c_dict, score in zip(row["legal_candidates"], row["scores"]):
                cand_item = {"candidate": c_dict, "score": score, "was_selected": c_dict == row["selected"]}
                if enable_cand_q and fold_w is not None:
                    cand_obj = candidate_from_data(c_dict)
                    after_s = _afterstate_with_candidate(state_before, int(row["item"]["item_id"]), cand_obj)
                    r_c = potential(after_s, penalty) - pot_before
                    v_after = float(np.clip(state_features(after_s) @ fold_w, -penalty, 1.0))
                    cand_item["afterstate_q"] = round(float(r_c + gamma * v_after), 6)
                ranked.append(cand_item)

            ranked_by_s = sorted(ranked, key=lambda a: a["score"], reverse=True)
            entry["candidate_examples"] = ranked_by_s[:options["candidate_examples"]]
            sel_est = next((a for a in ranked_by_s if a["was_selected"]), None)
            entry["selected_candidate_estimate"] = sel_est

            s_misranked = False
            if enable_cand_q and ranked and sel_est is not None and "afterstate_q" in sel_est:
                best_by_q = max(ranked, key=lambda a: a.get("afterstate_q", -1e9))
                if best_by_q["afterstate_q"] - sel_est["afterstate_q"] >= 0.015:
                    s_misranked = True
                    entry["best_afterstate_candidate"] = best_by_q

            entry["diagnosis"] = (
                "G_coverage_gap_verified"
                if probe["missed_legal_count"]
                else "S_ranking_suboptimal_afterstate"
                if s_misranked
                else "G_or_prior_placements_unresolved"
                if not row["legal_candidates"]
                else "legal_candidates_and_measured_S_scores_only"
            )
            if mode == "trajectory":
                for key in ("reward", "mc_return", "value", "next_value", "td_error", "gae"):
                    entry.pop(key, None)
            elif mode == "mc" or (mode == "rl" and not use_value):
                for key in ("value", "next_value", "td_error", "gae"):
                    entry.pop(key, None)
            summary["steps"].append(entry)
        summary["selected_step_fraction"] = len(selected) / len(rows)
    model["cross_instance_rmse"] = float(np.sqrt(np.mean(squared_errors))) if squared_errors else None
    model["fit_and_feedback_seconds"] = perf_counter() - started
    model["probe_geometry_checks"] = probe_checks
    feedback = {
        "feedback_revision": FEEDBACK_REVISION,
        "objective": objective,
        "scope": "fixed_development_pool_only",
        "critic": model,
        "cautions": [
            "MC and TD afterstate estimates are heuristic credit signals, not unique causal attribution.",
            "Probe witnesses prove omitted full-support/bridge feasibility, not guaranteed final gain.",
            "No holdout results or future item sequences are provided.",
        ],
        "cases": summaries,
    }
    return model, credits, feedback
