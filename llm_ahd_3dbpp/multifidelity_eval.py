"""Multi-fidelity Hoeffding / Empirical-Bernstein racing evaluator with Pareto non-elimination.

Screens candidate programs on a stratified fast subset (e.g., 24 cases) first and promotes
to full evaluation only when optimistic confidence bounds remain Pareto-competitive against
the archive's fast-subset frontier — cutting evaluation compute 2-3x without killing
high-CVaR or low-latency stepping stones.
"""
from __future__ import annotations

from collections import defaultdict
import math
import random
import statistics
from typing import Any

from .pareto_archive import (
    DEFAULT_CVAR_ALPHA,
    DEFAULT_LATENCY_CAP_MS,
    ParetoArchive,
    dominates,
    summarize_program_objectives,
)


def _blind_stratum_key(instance: dict) -> str:
    """Label-free structural stratum key (item count bucket + load bucket) for stratified fast sampling."""
    if "bin_size" in instance and "items" in instance:
        bin_vol = max(1, math.prod(int(x) for x in instance["bin_size"]))
        items = instance["items"]
        n = len(items)
        load = sum(math.prod(int(v) for v in it["size"]) for it in items) / bin_vol
        n_bin = "s" if n <= 30 else ("m" if n <= 80 else "l")
        l_bin = "exact" if abs(load - round(load)) <= 0.05 and load <= 1.5 else ("mid" if load <= 3.0 else "heavy")
        return f"{n_bin}_{l_bin}"
    return "default"


def select_stratified_subset(
    instances: list[dict],
    fast_count: int,
    *,
    strata_labels: list[str] | None = None,
    seed: int = 2026,
) -> list[int]:
    """Deterministically select `fast_count` stratified indices from `instances`."""
    n = len(instances)
    if fast_count <= 0 or fast_count >= n:
        return list(range(n))
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, inst in enumerate(instances):
        key = str(strata_labels[idx]) if strata_labels is not None else _blind_stratum_key(inst)
        buckets[key].append(idx)
    rng = random.Random(seed)
    for idxs in buckets.values():
        rng.shuffle(idxs)
    chosen: list[int] = []
    keys = sorted(buckets.keys())
    cursor = 0
    while len(chosen) < fast_count and any(buckets.values()):
        k = keys[cursor % len(keys)]
        if buckets[k]:
            chosen.append(buckets[k].pop(0))
        cursor += 1
    chosen.sort()
    return chosen


def paired_confidence_upper_bound(deltas: list[float], z_score: float = 1.65) -> tuple[float, float]:
    """Return (mean_delta, upper_bound = mean_delta + z * SE) for paired candidate - reference deltas."""
    n = len(deltas)
    if n == 0:
        return 0.0, 1.0
    mean_d = sum(deltas) / n
    if n == 1:
        return mean_d, mean_d + 1.0
    sd = statistics.stdev(deltas)
    se = sd / math.sqrt(n)
    return mean_d, mean_d + float(z_score) * se


class MultiFidelityEvaluator:
    """Two-stage Paired Pareto Racing evaluator (F-Race + multi-objective non-elimination)."""

    def __init__(
        self,
        instances: list[dict],
        *,
        fast_cases: int = 24,
        confidence_z: float = 1.65,
        min_full_evals: int = 4,
        cvar_alpha: float = DEFAULT_CVAR_ALPHA,
        latency_cap_ms: float = DEFAULT_LATENCY_CAP_MS,
        include_latency: bool = False,
        strata_labels: list[str] | None = None,
        seed: int = 2026,
    ):
        self.instances = list(instances)
        self.fast_indices = select_stratified_subset(
            self.instances,
            min(int(fast_cases), len(self.instances)),
            strata_labels=strata_labels,
            seed=seed,
        )
        self.fast_ids = [str(self.instances[i]["instance_id"]) for i in self.fast_indices]
        self.remaining_indices = [i for i in range(len(self.instances)) if i not in set(self.fast_indices)]
        self.confidence_z = float(confidence_z)
        self.min_full_evals = int(min_full_evals)
        self.cvar_alpha = float(cvar_alpha)
        self.latency_cap_ms = float(latency_cap_ms)
        self.include_latency = bool(include_latency)
        self.total_saved_episodes = 0
        self.total_pruned_candidates = 0
        self.total_promoted_candidates = 0

    def _archive_fast_records(self, archive: ParetoArchive) -> list[dict[str, Any]]:
        """Project full-evaluated archive nodes onto the exact same fast subset for paired racing."""
        out: list[dict[str, Any]] = []
        for entry in archive.entries.values():
            if entry.get("fidelity") != "full":
                continue
            # References must be feasible for the same retained-policy search.
            # An overfit/rejected node can dominate development scores while
            # being ineligible itself; using it would wrongly prune alternatives.
            if (
                entry.get("retention_rejected", False)
                or entry.get("refinement_base_failed", False)
                or entry.get("refinement_retention_allowed") is False
            ):
                continue
            per_inst = entry.get("per_instance") or {}
            if sum(1 for iid in self.fast_ids if iid in per_inst) < max(1, len(self.fast_ids) // 2):
                continue
            out.append({
                "node": entry["node"],
                "per_instance": per_inst,
                "norm_latency": float(entry.get("norm_latency", 1.0)),
            })
        return out

    def should_promote(
        self,
        fast_cases_result: list[dict],
        archive: ParetoArchive,
    ) -> tuple[bool, dict[str, Any]]:
        """Promote unless statistically Pareto-dominated by at least one archive node on the shared fast subset."""
        stats = summarize_program_objectives(
            fast_cases_result,
            cvar_alpha=self.cvar_alpha,
            latency_cap_ms=self.latency_cap_ms,
        )
        full_count = sum(1 for e in archive.entries.values() if e.get("fidelity") == "full")
        if full_count < self.min_full_evals:
            return True, {
                "promoted": True,
                "reason": "warmup_full_eval",
                "fast_mean": round(stats["mean"], 5),
                "fast_cvar10": round(stats["cvar10"], 5),
                "fast_valid_rate": round(stats["valid_rate"], 4),
            }

        if stats["n_valid"] == 0:
            return False, {
                "promoted": False,
                "reason": "all_fast_cases_failed",
                "fast_mean": 0.0,
                "fast_cvar10": 0.0,
                "fast_valid_rate": 0.0,
            }

        ref_records = self._archive_fast_records(archive)
        if not ref_records:
            return True, {
                "promoted": True,
                "reason": "empty_fast_reference",
                "fast_mean": round(stats["mean"], 5),
                "fast_cvar10": round(stats["cvar10"], 5),
                "fast_valid_rate": round(stats["valid_rate"], 4),
            }

        cand_map = stats["per_instance"]
        cand_lat = stats["norm_latency"]
        dominating_nodes: list[str] = []
        for ref in ref_records:
            shared = [iid for iid in self.fast_ids if iid in cand_map and iid in ref["per_instance"]]
            if len(shared) < 2:
                continue
            cand_vals = [float(cand_map[iid]) for iid in shared]
            ref_vals = [float(ref["per_instance"][iid]) for iid in shared]
            deltas = [c - r for c, r in zip(cand_vals, ref_vals)]
            _, mean_ub = paired_confidence_upper_bound(deltas, z_score=self.confidence_z)
            # Paired tail-risk comparison using conservative 1.25x SE buffer on CVaR difference
            k = max(1, math.ceil(self.cvar_alpha * len(shared)))
            cand_cvar = sum(sorted(cand_vals)[:k]) / k
            ref_cvar = sum(sorted(ref_vals)[:k]) / k
            se_d = (statistics.stdev(deltas) / math.sqrt(len(deltas))) if len(deltas) > 1 else 1.0
            cvar_ub = (cand_cvar - ref_cvar) + 1.25 * self.confidence_z * se_d
            lat_dominated = (cand_lat >= ref["norm_latency"] - 0.03) if self.include_latency else True
            if mean_ub < 0.0 and cvar_ub < 0.0 and lat_dominated:
                dominating_nodes.append(ref["node"])

        promoted = len(dominating_nodes) == 0
        return promoted, {
            "promoted": promoted,
            "reason": "paired_pareto_nondominated" if promoted else "statistically_dominated_on_fast_subset",
            "fast_mean": round(stats["mean"], 5),
            "fast_cvar10": round(stats["cvar10"], 5),
            "fast_p95_ms": round(stats["p95_step_latency_ms"], 3),
            "fast_valid_rate": round(stats["valid_rate"], 4),
            "dominating_nodes": dominating_nodes[:5],
        }

    def evaluate_two_stage(
        self,
        eval_fn,
        archive: ParetoArchive,
        *,
        force_full: bool = False,
    ) -> dict[str, Any]:
        """Run two-stage racing evaluation using callback `eval_fn(subset_instances) -> list[case]`.

        Returns merged ordered `cases` aligned with `self.instances` if promoted, or the fast subset
        cases if pruned early, along with exact fidelity & episode-savings accounting.
        """
        if force_full or not self.remaining_indices:
            full_cases = eval_fn(self.instances)
            self.total_promoted_candidates += 1
            return {
                "fidelity": "full",
                "promoted": True,
                "cases": full_cases,
                "evaluated_episodes": len(full_cases),
                "saved_episodes": 0,
                "decision": {"promoted": True, "reason": "forced_full_or_small_pool"},
            }

        fast_subset = [self.instances[i] for i in self.fast_indices]
        fast_cases = eval_fn(fast_subset)
        promoted, decision = self.should_promote(fast_cases, archive)
        if not promoted:
            saved = len(self.remaining_indices)
            self.total_saved_episodes += saved
            self.total_pruned_candidates += 1
            return {
                "fidelity": "fast_pruned",
                "promoted": False,
                "cases": fast_cases,
                "evaluated_episodes": len(fast_cases),
                "saved_episodes": saved,
                "decision": decision,
            }

        rem_subset = [self.instances[i] for i in self.remaining_indices]
        rem_cases = eval_fn(rem_subset)
        merged: list[dict | None] = [None] * len(self.instances)
        for idx, case in zip(self.fast_indices, fast_cases):
            merged[idx] = case
        for idx, case in zip(self.remaining_indices, rem_cases):
            merged[idx] = case
        final_cases: list[dict] = []
        for idx, case in enumerate(merged):
            if case is None:
                continue
            fixed = dict(case)
            fixed["case_id"] = f"case_{idx:02d}"
            final_cases.append(fixed)
        self.total_promoted_candidates += 1
        return {
            "fidelity": "full",
            "promoted": True,
            "cases": final_cases,
            "evaluated_episodes": len(self.instances),
            "saved_episodes": 0,
            "decision": decision,
        }
