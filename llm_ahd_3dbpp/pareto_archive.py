"""Exact multi-objective Mean--CVaR Pareto archive for modular coevolution.

Domain-agnostic EMO core implementing:
- Failure-penalized objective extraction (Mean, CVaR_alpha, P95 step latency)
- Exact NSGA-II fast non-dominated sorting & crowding distance
- Exact 2D and 3D Hypervolume (z-slice sweep, zero Monte Carlo noise)
- Weakly Pareto-compliant IGD+ (Ishibuchi et al., 2015)
- Equal-Token HV-AUC tracking via trapezoidal integration
- MOEA/D augmented Tchebycheff reference-direction parent selection
"""
from __future__ import annotations

from copy import deepcopy
import math
import random
from typing import Any


DEFAULT_LATENCY_CAP_MS = 500.0
DEFAULT_CVAR_ALPHA = 0.10


def compute_cvar(values: list[float], alpha: float = DEFAULT_CVAR_ALPHA) -> float:
    """Lower-tail Conditional Value-at-Risk (mean of worst ceil(alpha * n) values)."""
    if not values:
        return 0.0
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    ordered = sorted(float(v) for v in values)
    k = max(1, math.ceil(alpha * len(ordered)))
    return sum(ordered[:k]) / k


def compute_quantile(values: list[float], q: float) -> float:
    """Deterministic linear-interpolated quantile in [0, 1]."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, float(q))) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def extract_step_latencies_ms(cases: list[dict], *, timeout_ms: float = 10000.0) -> list[float]:
    """Extract per-step (generator + scorer) wall latencies in milliseconds across cases."""
    latencies: list[float] = []
    for case in cases:
        traces = case.get("traces") or []
        case_valid = bool((case.get("metrics") or {}).get("valid_execution", True))
        if traces:
            for step in traces:
                rt = step.get("runtime") or {}
                g_s = float(rt.get("generator_wall_seconds") or 0.0)
                s_s = float(rt.get("scorer_wall_seconds") or 0.0)
                total_ms = (g_s + s_s) * 1000.0
                if total_ms > 0.0:
                    latencies.append(total_ms)
                elif not case_valid and step.get("error"):
                    latencies.append(timeout_ms)
        else:
            metrics = case.get("metrics") or {}
            ep_s = float(metrics.get("episode_seconds") or 0.0)
            steps = max(1, int(metrics.get("placed_count") or 1))
            if case_valid and ep_s > 0.0:
                latencies.append((ep_s / steps) * 1000.0)
            elif not case_valid:
                latencies.append(timeout_ms)
    return latencies


def summarize_program_objectives(
    cases: list[dict],
    *,
    cvar_alpha: float = DEFAULT_CVAR_ALPHA,
    latency_cap_ms: float = DEFAULT_LATENCY_CAP_MS,
    timeout_penalty_ms: float = 10000.0,
) -> dict[str, Any]:
    """Compute failure-penalized (Mean U, CVaR_alpha, P95 Step Latency) & 3D minimization vector.

    Failed executions (valid_execution=False or objective=None) are scored as 0.0 objective
    and timeout_penalty_ms latency — never silently dropped.
    Minimization vector f = (-mean, -cvar_alpha, norm_p95_latency) lives in [-1, 0] x [-1, 0] x [0, 1].
    """
    n_total = len(cases)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "valid_rate": 0.0,
            "mean": 0.0,
            "cvar10": 0.0,
            "worst": 0.0,
            "p95_step_latency_ms": float(latency_cap_ms),
            "norm_latency": 1.0,
            "objectives_min": [0.0, 0.0, 1.0],
            "per_instance": {},
        }
    vals: list[float] = []
    per_instance: dict[str, float] = {}
    n_valid = 0
    for idx, case in enumerate(cases):
        metrics = case.get("metrics") or {}
        iid = str(metrics.get("instance_id") or f"case_{idx:03d}")
        valid = bool(metrics.get("valid_execution")) and metrics.get("objective") is not None
        if valid:
            val = float(metrics["objective"])
            n_valid += 1
        else:
            val = 0.0
        vals.append(val)
        per_instance[iid] = val

    mean_val = sum(vals) / n_total
    cvar_val = compute_cvar(vals, alpha=cvar_alpha)
    worst_val = min(vals)
    step_lats = extract_step_latencies_ms(cases, timeout_ms=timeout_penalty_ms)
    p95_lat_ms = compute_quantile(step_lats, 0.95) if step_lats else float(latency_cap_ms)
    if n_valid < n_total:
        # Ensure programs with any execution timeout/error cannot appear fast.
        p95_lat_ms = max(p95_lat_ms, float(latency_cap_ms))
    norm_lat = min(1.0, max(0.0, p95_lat_ms / max(1e-6, float(latency_cap_ms))))
    obj_min = [-mean_val, -cvar_val, norm_lat]
    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "valid_rate": n_valid / n_total,
        "mean": mean_val,
        "cvar10": cvar_val,
        "worst": worst_val,
        "p95_step_latency_ms": p95_lat_ms,
        "norm_latency": norm_lat,
        "objectives_min": obj_min,
        "per_instance": per_instance,
    }


def dominates(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...], eps: float = 1e-12) -> bool:
    """Return True iff minimization vector `a` Pareto-dominates `b`."""
    strictly_better = False
    for x, y in zip(a, b):
        if x > y + eps:
            return False
        if x < y - eps:
            strictly_better = True
    return strictly_better


def fast_non_dominated_sort(points: list[list[float] | tuple[float, ...]]) -> list[list[int]]:
    """Deb et al. (2002) NSGA-II fast non-dominated sorting returning rank-ordered index fronts."""
    n = len(points)
    if n == 0:
        return []
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = [0] * n
    fronts: list[list[int]] = [[]]
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(points[i], points[j]):
                dom_sets[i].append(j)
                dom_counts[j] += 1
            elif dominates(points[j], points[i]):
                dom_sets[j].append(i)
                dom_counts[i] += 1
        if dom_counts[i] == 0:
            fronts[0].append(i)
    rank = 0
    while rank < len(fronts) and fronts[rank]:
        next_front: list[int] = []
        for i in fronts[rank]:
            for j in dom_sets[i]:
                dom_counts[j] -= 1
                if dom_counts[j] == 0:
                    next_front.append(j)
        rank += 1
        if next_front:
            fronts.append(next_front)
    return [f for f in fronts if f]


def crowding_distances(points: list[list[float] | tuple[float, ...]], front: list[int]) -> dict[int, float]:
    """Compute exact NSGA-II crowding distances for indices within a single front."""
    if not front:
        return {}
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    m = len(points[front[0]])
    dists = {idx: 0.0 for idx in front}
    for dim in range(m):
        ordered = sorted(front, key=lambda idx: points[idx][dim])
        dists[ordered[0]] = float("inf")
        dists[ordered[-1]] = float("inf")
        span = points[ordered[-1]][dim] - points[ordered[0]][dim]
        if span <= 1e-12:
            continue
        for pos in range(1, len(ordered) - 1):
            if math.isfinite(dists[ordered[pos]]):
                dists[ordered[pos]] += (points[ordered[pos + 1]][dim] - points[ordered[pos - 1]][dim]) / span
    return dists


def hypervolume_2d(
    points: list[list[float] | tuple[float, ...]],
    ref: tuple[float, float] = (0.0, 0.0),
) -> float:
    """Exact 2D hypervolume for minimization points dominated by `ref`."""
    rx, ry = float(ref[0]), float(ref[1])
    valid = [(float(p[0]), float(p[1])) for p in points if p[0] < rx and p[1] < ry]
    if not valid:
        return 0.0
    valid.sort(key=lambda pt: (pt[0], pt[1]))
    # Keep 2D non-dominated staircase (strictly decreasing y as x increases).
    nd: list[tuple[float, float]] = []
    best_y = ry
    for x, y in valid:
        if y < best_y:
            nd.append((x, y))
            best_y = y
    area = 0.0
    for idx, (x, y) in enumerate(nd):
        next_x = nd[idx + 1][0] if idx + 1 < len(nd) else rx
        area += (next_x - x) * (ry - y)
    return float(area)


def hypervolume_3d(
    points: list[list[float] | tuple[float, ...]],
    ref: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> float:
    """Exact 3D hypervolume via z-slice sweeping over exact 2D (x, y) projections."""
    rx, ry, rz = float(ref[0]), float(ref[1]), float(ref[2])
    valid = [
        (float(p[0]), float(p[1]), float(p[2]))
        for p in points
        if p[0] < rx and p[1] < ry and p[2] < rz
    ]
    if not valid:
        return 0.0
    valid.sort(key=lambda pt: pt[2])
    z_levels = sorted({pt[2] for pt in valid})
    volume = 0.0
    active_xy: list[tuple[float, float]] = []
    cursor = 0
    for idx, z in enumerate(z_levels):
        while cursor < len(valid) and valid[cursor][2] <= z + 1e-15:
            active_xy.append((valid[cursor][0], valid[cursor][1]))
            cursor += 1
        next_z = z_levels[idx + 1] if idx + 1 < len(z_levels) else rz
        dz = next_z - z
        if dz > 0.0:
            volume += hypervolume_2d(active_xy, (rx, ry)) * dz
    return float(volume)


def inverted_generational_distance_plus(
    approx_front: list[list[float] | tuple[float, ...]],
    reference_front: list[list[float] | tuple[float, ...]],
) -> float:
    """Exact weakly Pareto-compliant IGD+ (Ishibuchi et al., 2015) for minimization."""
    if not reference_front:
        return 0.0
    if not approx_front:
        return float("inf")
    total = 0.0
    for r in reference_front:
        best_d = float("inf")
        for a in approx_front:
            # d+(r, a) = sqrt(sum_m max(a_m - r_m, 0)^2)
            sq = sum(max(float(am) - float(rm), 0.0) ** 2 for am, rm in zip(a, r))
            d = math.sqrt(sq)
            if d < best_d:
                best_d = d
        total += best_d
    return total / len(reference_front)


def simplex_reference_directions(n_dims: int = 3, partitions: int = 4) -> list[tuple[float, ...]]:
    """Das-Dennis structured simplex reference weight vectors summing to 1."""
    if n_dims <= 0 or partitions < 1:
        raise ValueError("n_dims and partitions must be positive")
    out: list[tuple[float, ...]] = []

    def _rec(remaining_dims: int, remaining_sum: int, prefix: list[int]) -> None:
        if remaining_dims == 1:
            vec = prefix + [remaining_sum]
            out.append(tuple(v / partitions for v in vec))
            return
        for v in range(remaining_sum + 1):
            _rec(remaining_dims - 1, remaining_sum - v, prefix + [v])

    _rec(n_dims, partitions, [])
    return out


class ParetoArchive:
    """Tracks evaluated solver combinations in 2D (-Mean, -CVaR_10%) or optional 3D (+Latency) space."""

    def __init__(
        self,
        *,
        ref_point: tuple[float, float, float] = (0.0, 0.0, 1.05),
        cvar_alpha: float = DEFAULT_CVAR_ALPHA,
        latency_cap_ms: float = DEFAULT_LATENCY_CAP_MS,
        tchebycheff_rho: float = 0.05,
        include_latency: bool = False,
        parent_mean_floor_gap: float = 0.025,
        seed: int = 2026,
    ):
        self.ref_point = tuple(float(x) for x in ref_point)
        self.cvar_alpha = float(cvar_alpha)
        self.latency_cap_ms = float(latency_cap_ms)
        self.tchebycheff_rho = float(tchebycheff_rho)
        self.include_latency = bool(include_latency)
        self.parent_mean_floor_gap = float(parent_mean_floor_gap)
        self.seed = int(seed)
        self.entries: dict[str, dict[str, Any]] = {}
        self.hv_history: list[dict[str, Any]] = []
        self._directions = (
            simplex_reference_directions(3, partitions=4)
            if self.include_latency
            else simplex_reference_directions(2, partitions=8)
        )
        self._selection_count = 0

    def _active_objectives(self, entry: dict[str, Any]) -> tuple[float, ...]:
        obj = entry["objectives_min"]
        pen = float(entry.get("refinement_soft_penalty", 0.0))
        if self.include_latency:
            return (float(obj[0]) + pen, float(obj[1]) + pen, float(obj[2]))
        return (float(obj[0]) + pen, float(obj[1]) + pen)

    @staticmethod
    def _penalized_mean(entry: dict[str, Any]) -> float:
        return float(entry["mean"]) - float(entry.get("refinement_soft_penalty", 0.0))

    def add(
        self,
        node_name: str,
        cases: list[dict],
        *,
        total_tokens: int = 0,
        evaluated_episodes: int = 0,
        fidelity: str = "full",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register or update a node's multi-objective evaluation and refresh HV trace."""
        stats = summarize_program_objectives(
            cases,
            cvar_alpha=self.cvar_alpha,
            latency_cap_ms=self.latency_cap_ms,
        )
        entry = {
            "node": node_name,
            "fidelity": fidelity,
            "mean": stats["mean"],
            "cvar10": stats["cvar10"],
            "worst": stats["worst"],
            "p95_step_latency_ms": stats["p95_step_latency_ms"],
            "norm_latency": stats["norm_latency"],
            "valid_rate": stats["valid_rate"],
            "n_valid": stats["n_valid"],
            "n_total": stats["n_total"],
            "objectives_min": stats["objectives_min"],
            "per_instance": stats["per_instance"],
            "total_tokens": int(total_tokens),
            "evaluated_episodes": int(evaluated_episodes),
            "visits": self.entries.get(node_name, {}).get("visits", 0),
            "metadata": dict(metadata or {}),
        }
        self.entries[node_name] = entry
        if fidelity == "full":
            hv3 = self.current_hypervolume_3d()
            hv2 = self.current_hypervolume_2d()
            self.hv_history.append({
                "step": len(self.hv_history),
                "node": node_name,
                "total_tokens": int(total_tokens),
                "evaluated_episodes": int(evaluated_episodes),
                "hv_3d": hv3,
                "hv_2d_mean_cvar": hv2,
                "front_size": len(self.front_nodes()),
                "best_mean": max((e["mean"] for e in self._full_entries()), default=0.0),
                "best_cvar10": max((e["cvar10"] for e in self._full_entries()), default=0.0),
            })
        return entry

    def _full_entries(self) -> list[dict[str, Any]]:
        return [e for e in self.entries.values() if e.get("fidelity") == "full"]

    def front_nodes(
        self,
        *,
        full_only: bool = True,
        exclude_retention_rejected: bool = True,
        exclude_retention_failed: bool = False,
    ) -> list[dict[str, Any]]:
        pool = self._full_entries() if full_only else list(self.entries.values())
        pool = [e for e in pool if not e.get("refinement_base_failed", False)]
        if exclude_retention_rejected:
            kept = [e for e in pool if not e.get("retention_rejected", False)]
            if kept:
                pool = kept
        if exclude_retention_failed:
            kept = [e for e in pool if e.get("refinement_retention_allowed") is not False]
            if kept:
                pool = kept
        if not pool:
            return []
        pts = [self._active_objectives(e) for e in pool]
        fronts = fast_non_dominated_sort(pts)
        if not fronts:
            return []
        nd_idxs = fronts[0]
        cd = crowding_distances(pts, nd_idxs)
        result = []
        for idx in nd_idxs:
            row = dict(pool[idx])
            row["crowding_distance"] = cd[idx]
            result.append(row)
        result.sort(key=lambda r: (-self._penalized_mean(r), -r["cvar10"], r["node"]))
        return result

    def current_hypervolume_3d(self) -> float:
        pts = [
            (
                float(e["objectives_min"][0]) + float(e.get("refinement_soft_penalty", 0.0)),
                float(e["objectives_min"][1]) + float(e.get("refinement_soft_penalty", 0.0)),
                float(e["objectives_min"][2]),
            )
            for e in self._full_entries()
            if not e.get("retention_rejected", False) and not e.get("refinement_base_failed", False)
        ]
        return hypervolume_3d(pts, self.ref_point)

    def current_hypervolume_2d(self) -> float:
        pts = [
            (
                float(e["objectives_min"][0]) + float(e.get("refinement_soft_penalty", 0.0)),
                float(e["objectives_min"][1]) + float(e.get("refinement_soft_penalty", 0.0)),
            )
            for e in self._full_entries()
            if not e.get("retention_rejected", False) and not e.get("refinement_base_failed", False)
        ]
        return hypervolume_2d(pts, (self.ref_point[0], self.ref_point[1]))

    def hv_auc_by_tokens(self, max_tokens: int | None = None) -> float:
        """Normalized area under HV(tokens) curve via trapezoidal integration."""
        if not self.hv_history:
            return 0.0
        hv_key = "hv_3d" if self.include_latency else "hv_2d_mean_cvar"
        pts = sorted(
            ((int(row["total_tokens"]), float(row.get(hv_key, row.get("hv_2d_mean_cvar", 0.0)))) for row in self.hv_history),
            key=lambda pair: pair[0],
        )
        end_tok = int(max_tokens) if max_tokens is not None else pts[-1][0]
        if end_tok <= 0:
            return pts[-1][1]
        area = 0.0
        prev_t, prev_hv = 0, pts[0][1]
        for t, hv in pts:
            clamped_t = min(t, end_tok)
            if clamped_t > prev_t:
                area += 0.5 * (prev_hv + hv) * (clamped_t - prev_t)
                prev_t = clamped_t
            prev_hv = hv
            if clamped_t >= end_tok:
                break
        if prev_t < end_tok:
            area += prev_hv * (end_tok - prev_t)
        return area / end_tok

    def ideal_point(self) -> tuple[float, ...]:
        pool = [e for e in self._full_entries() if not e.get("retention_rejected", False)] or self._full_entries()
        if not pool:
            return (0.0, 0.0, 0.0) if self.include_latency else (0.0, 0.0)
        pts = [self._active_objectives(e) for e in pool]
        if self.include_latency:
            return (
                min(p[0] for p in pts),
                min(p[1] for p in pts),
                min(p[2] for p in pts),
            )
        return (
            min(p[0] for p in pts),
            min(p[1] for p in pts),
        )

    def tchebycheff_scalar(
        self,
        objectives_min: list[float] | tuple[float, ...],
        weights: tuple[float, ...],
        ideal: tuple[float, ...] | None = None,
    ) -> float:
        """Augmented Tchebycheff scalarization (captures non-convex Pareto fronts cleanly)."""
        z = ideal if ideal is not None else self.ideal_point()
        m = min(len(objectives_min), len(weights), len(z))
        diffs = [abs(float(objectives_min[i]) - float(z[i])) for i in range(m)]
        w_eff = [max(1e-3, float(weights[i])) for i in range(m)]
        max_term = max(w * d for w, d in zip(w_eff, diffs))
        aug_term = self.tchebycheff_rho * sum(w * d for w, d in zip(w_eff, diffs))
        return max_term + aug_term

    def select_parent_tchebycheff(
        self,
        eligible_nodes: list[str] | None = None,
        *,
        iteration: int = 0,
        exploration_c: float = 0.012,
        elite_pool_k: int = 6,
        weights: tuple[float, ...] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Select a high-quality parent from the Rank-0/1 Pareto elite pool via Tchebycheff + mild UCB."""
        pool = self._full_entries()
        if eligible_nodes is not None:
            allowed = set(eligible_nodes)
            pool = [e for e in pool if e["node"] in allowed]
        if not pool:
            raise ValueError("ParetoArchive has no eligible full-fidelity nodes")
        # Exclude retention-rejected overfitters whenever non-rejected parents exist
        non_rejected = [e for e in pool if not e.get("retention_rejected", False)]
        if non_rejected:
            pool = non_rejected
        # Quality floor + Rank-0/1 Pareto elite restriction so weak dominated leaves never hijack search
        valid_pool = [e for e in pool if e.get("valid_rate", 0.0) >= 1.0 - 1e-9] or pool
        best_mean = max(float(e["mean"]) for e in valid_pool)
        floor_gap = max(0.0, float(self.parent_mean_floor_gap))
        quality_pool = [e for e in valid_pool if float(e["mean"]) >= best_mean - floor_gap - 1e-12] or valid_pool
        pts = [self._active_objectives(e) for e in quality_pool]
        fronts = fast_non_dominated_sort(pts)
        # Keep all unique-objective Rank-0 front nodes, then fill up to elite_pool_k from Rank-1
        elite_indices: list[int] = []
        seen_obj: set[tuple[float, ...]] = set()
        for rank_idx, front in enumerate(fronts[:2]):
            ordered_f = sorted(front, key=lambda idx: (-self._penalized_mean(quality_pool[idx]), -quality_pool[idx]["cvar10"]))
            for idx in ordered_f:
                sig = tuple(round(v, 5) for v in pts[idx])
                if sig in seen_obj and rank_idx > 0:
                    continue
                if rank_idx == 0 and sig in seen_obj:
                    continue
                seen_obj.add(sig)
                elite_indices.append(idx)
                if rank_idx > 0 and len(elite_indices) >= elite_pool_k:
                    break
            if len(elite_indices) >= elite_pool_k:
                break
        pool = [quality_pool[i] for i in elite_indices] if elite_indices else quality_pool

        rng = random.Random(self.seed + 1009 * iteration + 31 * self._selection_count)
        if weights is None:
            if self.include_latency:
                focused_dirs = [d for d in self._directions if (d[0] + d[1]) >= 0.50]
                weights = focused_dirs[(iteration + self._selection_count) % len(focused_dirs)]
                if rng.random() < 0.25:
                    raw = [max(0.05, w + rng.uniform(-0.08, 0.08)) for w in weights]
                    s = sum(raw)
                    weights = tuple(x / s for x in raw)
            else:
                # 2D (Mean, CVaR_10%): emphasize high mean while covering tail-risk trade-off
                focused_dirs = [d for d in self._directions if d[0] >= 0.35] or self._directions
                weights = focused_dirs[(iteration + self._selection_count) % len(focused_dirs)]
                if rng.random() < 0.25:
                    w0 = min(0.95, max(0.30, weights[0] + rng.uniform(-0.10, 0.10)))
                    weights = (w0, 1.0 - w0)

        ideal = self.ideal_point()
        total_visits = sum(max(0, int(e.get("visits", 0))) for e in pool) + 1
        scored = []
        for e in pool:
            te = self.tchebycheff_scalar(self._active_objectives(e), weights, ideal=ideal)
            visits = max(0, int(e.get("visits", 0)))
            bonus = exploration_c * math.sqrt(math.log(total_visits + 1.0) / (visits + 1.0))
            scored.append((te - bonus, te, -self._penalized_mean(e), e["node"]))
        scored.sort()
        chosen_score, chosen_te, _, chosen_name = scored[0]
        self.entries[chosen_name]["visits"] = int(self.entries[chosen_name].get("visits", 0)) + 1
        self._selection_count += 1
        return chosen_name, {
            "policy": "moead_tchebycheff_ucb_2d_elite" if not self.include_latency else "moead_tchebycheff_ucb_3d_elite",
            "weights": [round(w, 4) for w in weights],
            "ideal": [round(x, 5) for x in ideal],
            "tchebycheff": round(chosen_te, 5),
            "selection_score": round(chosen_score, 5),
            "quality_pool_size": len(pool),
            "elite_parent_pool": [e["node"] for e in pool],
            "front_size": len(self.front_nodes()),
        }

    def knee_elite(self) -> dict[str, Any] | None:
        """Select the balanced knee solution on the Pareto front (prioritizing quality + tail safety)."""
        front = self.front_nodes(full_only=True, exclude_retention_rejected=True)
        if not front:
            return None
        valid_front = [e for e in front if e["valid_rate"] >= 1.0 - 1e-9] or front
        ideal = self.ideal_point()
        knee_w: tuple[float, ...] = (0.50, 0.40, 0.10) if self.include_latency else (0.65, 0.35)
        return min(
            valid_front,
            key=lambda e: (
                self.tchebycheff_scalar(self._active_objectives(e), knee_w, ideal=ideal),
                -(e["mean"] + 0.35 * e["cvar10"]),
                e["node"],
            ),
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "ref_point": list(self.ref_point),
            "cvar_alpha": self.cvar_alpha,
            "latency_cap_ms": self.latency_cap_ms,
            "tchebycheff_rho": self.tchebycheff_rho,
            "include_latency": self.include_latency,
            "parent_mean_floor_gap": self.parent_mean_floor_gap,
            "seed": self.seed,
            "selection_count": self._selection_count,
            "hv_3d": self.current_hypervolume_3d(),
            "hv_2d_mean_cvar": self.current_hypervolume_2d(),
            "hv_auc_by_tokens": self.hv_auc_by_tokens(),
            "front_nodes": [e["node"] for e in self.front_nodes()],
            "knee_elite": (self.knee_elite() or {}).get("node"),
            "entries": deepcopy(self.entries),
            "hv_history": deepcopy(self.hv_history),
        }

    @classmethod
    def from_snapshot(cls, data: dict[str, Any]) -> "ParetoArchive":
        arch = cls(
            ref_point=tuple(data.get("ref_point", (0.0, 0.0, 1.05))),
            cvar_alpha=float(data.get("cvar_alpha", DEFAULT_CVAR_ALPHA)),
            latency_cap_ms=float(data.get("latency_cap_ms", DEFAULT_LATENCY_CAP_MS)),
            tchebycheff_rho=float(data.get("tchebycheff_rho", 0.05)),
            include_latency=bool(data.get("include_latency", False)),
            parent_mean_floor_gap=float(data.get("parent_mean_floor_gap", 0.025)),
            seed=int(data.get("seed", 2026)),
        )
        arch.entries = deepcopy(data.get("entries", {}))
        arch.hv_history = deepcopy(data.get("hv_history", []))
        arch._selection_count = int(data.get("selection_count", 0))
        return arch
