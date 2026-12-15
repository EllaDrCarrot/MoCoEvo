"""Multi-suffix counterfactual verification and 2x2 substitution effect decomposition.

Directly resolves the Online Single-Suffix Action-Label Flip Paradox:
at an identical visible online state s_t = (B_t, b_t), evaluating a candidate action or
module swap under only one offline continuation suffix can completely flip optimal labels
and induce tail-risk (CVaR_10%) collapse.

This module:
1. Samples K legal continuation suffixes matched to the current instance's blind structural regime.
2. Evaluates forced single-action interventions or 2x2 (G, S) module swaps across all K suffixes.
3. Computes expected gain (Delta_mean), tail-safe CVaR gain (Delta_tail), cross-suffix label
   flip rate (rho_flip), and factorial epistasis ratio (eta_epi) to gate LLM feedback and trigger
   bilevel CMA-ES co-adaptation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
from typing import Any

from .artifacts import RunStore
from .config import settings
from .controlled_replay import fixed_prefix
from .domain import Item, StepTrace, candidate_from_data, to_data
from .environment import OnlineEnvironment
from .evaluation import _resolve_eval_workers, evaluate_pool, verify_trace
from .geometry import validate_candidate
from .metrics import objective_spec, packing_objective
from .multifidelity_eval import _blind_stratum_key
from .pareto_archive import compute_cvar
from .problems.packing_replay_evidence import describe_comparison


def _clone_with_suffix(base_instance: dict, step_index: int, suffix_sizes: list[list[int]], tag: str) -> dict:
    """Build a valid online instance sharing items[0..step_index] exactly and swapping items[step_index+1:]."""
    prefix_plus_curr = [
        {"item_id": i, "size": [int(v) for v in base_instance["items"][i]["size"]]}
        for i in range(step_index + 1)
    ]
    start_id = step_index + 1
    tail = [
        {"item_id": start_id + offset, "size": [int(v) for v in sz]}
        for offset, sz in enumerate(suffix_sizes)
    ]
    return {
        "schema_version": base_instance.get("schema_version", "1.0"),
        "instance_id": f"{base_instance['instance_id']}__sfx_{tag}",
        "split": base_instance.get("split", "dev"),
        "bin_size": [int(x) for x in base_instance["bin_size"]],
        "items": prefix_plus_curr + tail,
    }


def sample_continuation_suffixes(
    base_instance: dict,
    step_index: int,
    suffix_corpus: list[dict],
    *,
    k_suffixes: int = 5,
    seed: int = 2026,
) -> list[dict]:
    """Build K>=1 counterfactual instances sharing exact items[0..step_index].

    Suffix 0 is ALWAYS the original instance continuation.
    Suffixes 1..K-1 draw legal item continuations from same-bin, regime-matched donor instances
    in `suffix_corpus` (falling back to any same-bin donor if needed) with deterministic seeding.
    """
    k = max(1, int(k_suffixes))
    orig_items = base_instance["items"]
    if not (0 <= step_index < len(orig_items)):
        raise ValueError(f"step_index={step_index} out of range for {len(orig_items)} items")

    orig_tail = [[int(v) for v in it["size"]] for it in orig_items[step_index + 1:]]
    out = [_clone_with_suffix(base_instance, step_index, orig_tail, "orig")]
    if k == 1 or not suffix_corpus:
        return out

    target_bin = tuple(int(x) for x in base_instance["bin_size"])
    target_stratum = _blind_stratum_key(base_instance)
    base_id = str(base_instance.get("instance_id", ""))
    target_tail_len = max(1, len(orig_tail))

    same_stratum = [
        inst for inst in suffix_corpus
        if tuple(int(x) for x in inst.get("bin_size", ())) == target_bin
        and str(inst.get("instance_id", "")) != base_id
        and _blind_stratum_key(inst) == target_stratum
        and len(inst.get("items", [])) > 1
    ]
    other_same_bin = [
        inst for inst in suffix_corpus
        if tuple(int(x) for x in inst.get("bin_size", ())) == target_bin
        and str(inst.get("instance_id", "")) != base_id
        and _blind_stratum_key(inst) != target_stratum
        and len(inst.get("items", [])) > 1
    ]
    rng = random.Random(f"{seed}:{base_id}:{step_index}")
    rng.shuffle(same_stratum)
    rng.shuffle(other_same_bin)

    # Mix ~75% same-regime continuations with ~25% cross-regime stress continuations for tail robustness.
    n_needed = k - 1
    n_cross = min(len(other_same_bin), max(1, n_needed // 4)) if (n_needed >= 3 and other_same_bin) else 0
    n_same = min(len(same_stratum), n_needed - n_cross)
    picked_donors = same_stratum[:n_same] + other_same_bin[:n_cross]
    if len(picked_donors) < n_needed:
        leftover = same_stratum[n_same:] + other_same_bin[n_cross:]
        picked_donors.extend(leftover[: n_needed - len(picked_donors)])

    for idx, donor in enumerate(picked_donors, start=1):
        d_items = donor["items"]
        # Align suffix start proportionally to progress in donor sequence so size/order regime stays natural
        prog = step_index / max(1, len(orig_items))
        d_start = min(max(0, int(round(prog * len(d_items)))), max(0, len(d_items) - 1))
        tail_sizes = [[int(v) for v in it["size"]] for it in d_items[d_start: d_start + target_tail_len]]
        # If donor tail is shorter than target_tail_len, pad from donor head only if donor is over-capacity stream
        if len(tail_sizes) < target_tail_len and len(d_items) > target_tail_len:
            need = target_tail_len - len(tail_sizes)
            tail_sizes.extend([[int(v) for v in it["size"]] for it in d_items[:need]])
        out.append(_clone_with_suffix(base_instance, step_index, tail_sizes, f"cf{idx:02d}"))

    return out


def _eval_forced_action_on_instances(
    store_dir: Path,
    cf_instances: list[dict],
    prefix: list[dict],
    step_index: int,
    action: dict,
    config: dict,
    programs: dict,
    height_penalty: float,
) -> list[float | None]:
    """Force one legal action at `step_index` and resume `programs` across all K counterfactual instances."""
    protocol = settings(config)[0]
    candidate = candidate_from_data(action)
    prefixes_map: dict[str, list[dict]] = {}
    terminal_scores: dict[str, float] = {}
    to_eval: list[dict] = []

    for inst in cf_instances:
        iid = inst["instance_id"]
        if prefix:
            env = verify_trace(inst, prefix, protocol)
        else:
            env = OnlineEnvironment(
                tuple(inst["bin_size"]),
                [Item(row["item_id"], tuple(row["size"])) for row in inst["items"]],
                protocol,
            )
        if env.done or env.view().step_index != step_index:
            terminal_scores[iid] = None
            continue
        state, item = env.view(), env.current_item
        validity = validate_candidate(state, item, candidate, protocol)
        if not validity.valid:
            terminal_scores[iid] = None
            continue
        env.commit(candidate)
        forced = StepTrace(
            step_index, to_data(item), to_data(state), to_data(env.view()),
            [action], [action], [{"original_index": 0, **to_data(validity)}],
            [action], [0.0], [0], action, protocol.tie_break,
            {"raw": 1, "duplicates": 0, "unique": 1, "invalid": 0, "legal": 1},
            {}, {"intervention": "multi_suffix_forced_action"},
            env.termination_reason, None,
        )
        if env.done:
            bin_vol = math.prod(inst["bin_size"])
            obj = packing_objective(
                env.progress()["placed_volume"] / bin_vol,
                env.view().current_height / inst["bin_size"][2],
                height_penalty,
            )
            terminal_scores[iid] = float(obj)
        else:
            prefixes_map[iid] = [*prefix, to_data(forced)]
            to_eval.append(inst)

    evaluated_map: dict[str, float | None] = {}
    if to_eval:
        results = evaluate_pool(
            RunStore(store_dir),
            to_eval,
            config,
            programs,
            height_penalty,
            split=to_eval[0].get("split", "dev"),
            prefixes=prefixes_map,
        )
        for case in results:
            m = case["metrics"]
            evaluated_map[m["instance_id"]] = (
                float(m["objective"]) if (m.get("valid_execution") and m.get("objective") is not None) else None
            )

    scores: list[float | None] = []
    for inst in cf_instances:
        iid = inst["instance_id"]
        if iid in terminal_scores:
            scores.append(terminal_scores[iid])
        else:
            scores.append(evaluated_map.get(iid))
    return scores


def verify_action_multi_suffix(
    store: str | Path,
    base_instance: dict,
    source_traces: list[dict],
    step_index: int,
    base_action: dict,
    alt_action: dict,
    config: dict,
    programs: dict,
    suffix_corpus: list[dict],
    height_penalty: float = 0.0,
    *,
    k_suffixes: int = 5,
    tail_alpha: float = 0.25,
    min_mean_gain: float = 0.01,
    max_tail_drop: float = 0.01,
    max_flip_rate: float = 0.30,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify whether replacing `base_action` with `alt_action` at `step_index` is robust across K suffixes."""
    prefix = fixed_prefix(base_instance, source_traces, step_index, config)
    cf_instances = sample_continuation_suffixes(
        base_instance, step_index, suffix_corpus, k_suffixes=k_suffixes, seed=seed,
    )
    root = RunStore(Path(store))
    base_scores = _eval_forced_action_on_instances(
        root.path / "base_action", cf_instances, prefix, step_index, base_action, config, programs, height_penalty,
    )
    alt_scores = _eval_forced_action_on_instances(
        root.path / "alt_action", cf_instances, prefix, step_index, alt_action, config, programs, height_penalty,
    )
    paired = [
        (b, a, a - b)
        for b, a in zip(base_scores, alt_scores)
        if b is not None and a is not None
    ]
    if not paired:
        return {
            "valid": False,
            "k_requested": k_suffixes,
            "k_valid": 0,
            "robust_blunder": False,
            "reason": "no_valid_suffix_rollouts",
        }
    b_vals = [x[0] for x in paired]
    a_vals = [x[1] for x in paired]
    deltas = [x[2] for x in paired]
    delta_mean = sum(deltas) / len(deltas)
    delta_tail = compute_cvar(a_vals, alpha=tail_alpha) - compute_cvar(b_vals, alpha=tail_alpha)
    worst_delta = min(deltas)
    flip_rate = sum(1 for d in deltas if d < -1e-12) / len(deltas)
    single_gain = deltas[0]
    robust = (delta_mean >= min_mean_gain) and (delta_tail >= -max_tail_drop) and (flip_rate <= max_flip_rate)
    report = {
        "valid": True,
        "instance_id": base_instance["instance_id"],
        "step_index": step_index,
        "k_requested": k_suffixes,
        "k_valid": len(paired),
        "single_suffix_gain": round(single_gain, 5),
        "delta_mean": round(delta_mean, 5),
        "delta_tail": round(delta_tail, 5),
        "worst_suffix_delta": round(worst_delta, 5),
        "flip_rate": round(flip_rate, 4),
        "suffix_deltas": [round(d, 5) for d in deltas],
        "robust_blunder": robust,
        "suffix_sensitive_noise": bool(single_gain >= min_mean_gain and not robust),
    }
    root.json("multi_suffix_action_verify.json", report)
    return report


def multi_suffix_factorial_replay(
    store: str | Path,
    base_instance: dict,
    config: dict,
    base_programs: dict,
    alt_programs: dict,
    source_traces: list[dict],
    step_index: int,
    suffix_corpus: list[dict],
    height_penalty: float = 0.0,
    *,
    k_suffixes: int = 5,
    tail_alpha: float = 0.25,
    epistasis_threshold: float = 0.25,
    min_interaction: float = 0.01,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run 2x2 (G0S0, G1S0, G0S1, G1S1) module interventions across K legal continuation suffixes.

    Batches all K suffixes into a single evaluate_pool call per combo to minimize worker overhead.
    Computes both mean and tail-CVaR main effects, cross-suffix flip rates, and epistasis intensity eta_epi.
    """
    prefix = fixed_prefix(base_instance, source_traces, step_index, config)
    cf_instances = sample_continuation_suffixes(
        base_instance, step_index, suffix_corpus, k_suffixes=k_suffixes, seed=seed,
    )
    prefixes_map = {inst["instance_id"]: prefix for inst in cf_instances}
    root = RunStore(Path(store))
    combos = {
        "G0S0": base_programs,
        "G1S0": {"generator": alt_programs["generator"], "scorer": base_programs["scorer"]},
        "G0S1": {"generator": base_programs["generator"], "scorer": alt_programs["scorer"]},
        "G1S1": alt_programs,
    }
    runs_by_combo: dict[str, list[dict]] = {}
    workers = _resolve_eval_workers(config, len(combos))
    if workers == 1:
        for label, progs in combos.items():
            runs_by_combo[label] = evaluate_pool(
                RunStore(root.path / label), cf_instances, config, progs, height_penalty,
                split=base_instance.get("split", "dev"), prefixes=prefixes_map, max_workers=1,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                label: pool.submit(
                    evaluate_pool, RunStore(root.path / label), cf_instances, config, progs,
                    height_penalty, base_instance.get("split", "dev"), prefixes_map, 1,
                )
                for label, progs in combos.items()
            }
            for label in combos:
                runs_by_combo[label] = futs[label].result()

    # Align per-suffix objective vectors across all 4 combos
    per_suffix: list[dict[str, Any]] = []
    g0s0_vals, g1s0_vals, g0s1_vals, g1s1_vals = [], [], [], []
    eff_g_list, eff_s_list, inter_list = [], [], []
    for idx, inst in enumerate(cf_instances):
        scores = {}
        valid_all = True
        for label in combos:
            m = runs_by_combo[label][idx]["metrics"]
            val = float(m["objective"]) if (m.get("valid_execution") and m.get("objective") is not None) else None
            scores[label] = val
            if val is None:
                valid_all = False
        row = {"suffix_id": inst["instance_id"], "scores": scores, "valid_all": valid_all}
        if valid_all:
            g00, g10, g01, g11 = scores["G0S0"], scores["G1S0"], scores["G0S1"], scores["G1S1"]
            eg = g10 - g00
            es = g01 - g00
            inter = g11 - g10 - g01 + g00
            row.update(effect_G=eg, effect_S=es, interaction=inter)
            g0s0_vals.append(g00)
            g1s0_vals.append(g10)
            g0s1_vals.append(g01)
            g1s1_vals.append(g11)
            eff_g_list.append(eg)
            eff_s_list.append(es)
            inter_list.append(inter)
        per_suffix.append(row)

    k_valid = len(eff_g_list)
    if k_valid > 0:
        eff_g_mean = sum(eff_g_list) / k_valid
        eff_s_mean = sum(eff_s_list) / k_valid
        inter_mean = sum(inter_list) / k_valid
        c00 = compute_cvar(g0s0_vals, alpha=tail_alpha)
        c10 = compute_cvar(g1s0_vals, alpha=tail_alpha)
        c01 = compute_cvar(g0s1_vals, alpha=tail_alpha)
        c11 = compute_cvar(g1s1_vals, alpha=tail_alpha)
        eff_g_cvar = c10 - c00
        eff_s_cvar = c01 - c00
        inter_cvar = c11 - c10 - c01 + c00
        flip_g = sum(1 for d in eff_g_list if d < -1e-12) / k_valid
        flip_s = sum(1 for d in eff_s_list if d < -1e-12) / k_valid
        eta_epi = abs(inter_mean) / (abs(eff_g_mean) + abs(eff_s_mean) + 1e-6)
        high_epistasis = bool(abs(inter_mean) >= min_interaction and eta_epi >= epistasis_threshold)
    else:
        eff_g_mean = eff_s_mean = inter_mean = None
        eff_g_cvar = eff_s_cvar = inter_cvar = None
        flip_g = flip_s = None
        eta_epi = 0.0
        high_epistasis = False

    # Build standard step-level comparisons on suffix 0 (original instance) for full compatibility with replay_guidance
    orig_runs = {label: runs_by_combo[label][0] for label in combos}
    comparisons = [
        describe_comparison("generator", "G0S0", "G1S0", orig_runs, step_index),
        describe_comparison("scorer", "G0S0", "G0S1", orig_runs, step_index),
    ]
    summary = {
        "instance_id": base_instance["instance_id"],
        "step_index": step_index,
        "objective": objective_spec(height_penalty),
        "fixed_prefix_steps": len(prefix),
        "k_suffixes_requested": k_suffixes,
        "k_suffixes_valid": k_valid,
        "interaction_valid": k_valid > 0,
        "effect_generator_given_base_scorer": eff_g_mean,
        "effect_scorer_given_base_generator": eff_s_mean,
        "interaction": inter_mean,
        "effect_generator_cvar": eff_g_cvar,
        "effect_scorer_cvar": eff_s_cvar,
        "interaction_cvar": inter_cvar,
        "flip_rate_generator": flip_g,
        "flip_rate_scorer": flip_s,
        "epistasis_ratio": round(eta_epi, 5),
        "high_epistasis": high_epistasis,
        "per_suffix": per_suffix,
        "comparisons": comparisons,
    }
    root.json("multi_suffix_factorial.json", summary)
    return summary
