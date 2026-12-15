"""Domain-agnostic solver-regret behavioral fingerprinting and Pareto adversarial selection.

Replaces hardcoded packing-geometry clustering and ad-hoc linear weights
(`1.0*gap + 0.25*spread + 0.1*novelty`) with task-agnostic Instance Space Analysis (ISA):
1. Characterizes every unlabeled instance purely by the relative regret vector across a
   diverse solver ensemble, solver dispersion, and decision entropy (0 domain-specific keys!).
2. Auto-clusters behavioral fingerprints via standardized K-Means++ with silhouette selection,
   distinguishing arrival-order regimes (e.g., cut_1 vs cut_2) even when item sizes match.
3. Extracts anonymized high-regret cluster summaries for true closed-loop `solver_feedback`.
4. Maintains the adversarial instance archive via exact 3D NSGA-II non-dominated sorting +
   crowding distance over (effective_gap, behavioral_novelty, solver_spread).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from llm_ahd_3dbpp.pareto_archive import (
    compute_cvar,
    crowding_distances,
    fast_non_dominated_sort,
)


def _decision_entropy_from_case(case: dict | None) -> float:
    """Compute normalized mean softmax-score entropy across decision steps (0.0 if unavailable)."""
    if not isinstance(case, dict):
        return 0.0
    traces = case.get("traces") or []
    entropies: list[float] = []
    for row in traces:
        scores = row.get("scores") or []
        if len(scores) < 2:
            continue
        arr = np.asarray([float(s) for s in scores if s is not None and math.isfinite(float(s))], dtype=float)
        if arr.size < 2:
            continue
        std = float(np.std(arr))
        scaled = (arr - float(np.max(arr))) / (std if std > 1e-9 else 1.0)
        exps = np.exp(np.clip(scaled, -30.0, 0.0))
        probs = exps / max(1e-12, float(np.sum(exps)))
        ent = -float(np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        entropies.append(ent / math.log(arr.size))
    return (sum(entropies) / len(entropies)) if entropies else 0.0


def compute_behavioral_fingerprints(
    instance_ids: list[str],
    solver_scores: dict[str, list[float]],
    *,
    target_solver: str | None = None,
    target_cases: list[dict] | None = None,
) -> dict[str, Any]:
    """Build domain-agnostic Solver-Regret behavioral feature matrix for unlabeled instances.

    `solver_scores` maps solver_name -> list of objective values aligned with `instance_ids`
    (failed runs should be passed as 0.0).
    """
    n = len(instance_ids)
    solver_names = sorted(solver_scores.keys())
    if n == 0 or not solver_names:
        raise ValueError("Require non-empty instances and at least one solver")
    for sname in solver_names:
        if len(solver_scores[sname]) != n:
            raise ValueError(f"Solver {sname!r} score length {len(solver_scores[sname])} != {n}")

    mat = np.zeros((n, len(solver_names)), dtype=float)
    for j, sname in enumerate(solver_names):
        mat[:, j] = [float(v) if (v is not None and math.isfinite(float(v))) else 0.0 for v in solver_scores[sname]]

    best_per_inst = np.max(mat, axis=1)
    mean_per_inst = np.mean(mat, axis=1)
    std_per_inst = np.std(mat, axis=1)
    regrets = best_per_inst[:, None] - mat  # >= 0; 0 means solver tied/won best on that instance

    entropies = np.zeros(n, dtype=float)
    if target_cases is not None and len(target_cases) == n:
        entropies = np.array([_decision_entropy_from_case(c) for c in target_cases], dtype=float)

    feature_names = (
        [f"regret_{s}" for s in solver_names]
        + ["best_obj", "mean_obj", "solver_std", "decision_entropy"]
    )
    vectors = np.concatenate(
        [regrets, best_per_inst[:, None], mean_per_inst[:, None], std_per_inst[:, None], entropies[:, None]],
        axis=1,
    )

    target_regrets = None
    if target_solver is not None and target_solver in solver_scores:
        t_idx = solver_names.index(target_solver)
        target_regrets = regrets[:, t_idx].tolist()

    return {
        "instance_ids": list(instance_ids),
        "solver_names": solver_names,
        "feature_names": feature_names,
        "vectors": vectors.tolist(),
        "best_per_instance": best_per_inst.tolist(),
        "solver_std": std_per_inst.tolist(),
        "target_regrets": target_regrets,
    }


def _kmeans_pp_cluster(X: np.ndarray, k: int, *, restarts: int = 12, max_iter: int = 40, seed: int = 2026) -> tuple[np.ndarray, float]:
    n, d = X.shape
    rng = np.random.default_rng(seed)
    best_labels = np.zeros(n, dtype=int)
    best_inertia = float("inf")
    for _ in range(restarts):
        centers = np.empty((k, d), dtype=float)
        first = int(rng.integers(0, n))
        centers[0] = X[first]
        for c in range(1, k):
            dists = np.min(np.sum((X[:, None, :] - centers[None, :c, :]) ** 2, axis=2), axis=1)
            total = float(np.sum(dists))
            if total <= 1e-12:
                centers[c] = X[int(rng.integers(0, n))]
            else:
                probs = dists / total
                centers[c] = X[int(rng.choice(n, p=probs))]
        labels = np.zeros(n, dtype=int)
        for _it in range(max_iter):
            dmat = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dmat, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                members = X[labels == c]
                if len(members) > 0:
                    centers[c] = np.mean(members, axis=0)
        dmat = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        inertia = float(np.sum(dmat[np.arange(n), labels]))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels, best_inertia


def _silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    n = len(X)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= n:
        return -1.0
    diff = X[:, None, :] - X[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))
    scores = []
    for i in range(n):
        ci = labels[i]
        same = (labels == ci)
        same[i] = False
        a = float(np.mean(dmat[i, same])) if np.any(same) else 0.0
        b = float("inf")
        for c in uniq:
            if c == ci:
                continue
            other = (labels == c)
            if np.any(other):
                b = min(b, float(np.mean(dmat[i, other])))
        denom = max(a, b)
        scores.append(((b - a) / denom) if denom > 1e-12 else 0.0)
    return float(sum(scores) / len(scores))


def cluster_behavioral_fingerprints(
    vectors: list[list[float]],
    *,
    k_min: int = 2,
    k_max: int = 8,
    seed: int = 2026,
) -> dict[str, Any]:
    """Standardize behavioral vectors and auto-select k* via Silhouette score."""
    X = np.asarray(vectors, dtype=float)
    n = len(X)
    if n < 4:
        return {"labels": [0] * n, "k_selected": 1, "silhouette": 0.0, "scan": {}}
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd

    hi = min(int(k_max), max(2, n // 3))
    lo = min(int(k_min), hi)
    min_cluster_size = max(2, int(0.05 * n))
    best_k = lo
    best_sil = -2.0
    best_labels = np.zeros(n, dtype=int)
    scan: dict[str, float] = {}

    for k in range(lo, hi + 1):
        labels, _ = _kmeans_pp_cluster(Z, k, seed=seed + 17 * k)
        counts = [int(np.sum(labels == c)) for c in range(k)]
        if min(counts) < min_cluster_size:
            continue
        sil = _silhouette_score(Z, labels)
        scan[str(k)] = round(sil, 5)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels

    if best_sil < -1.5:
        labels, _ = _kmeans_pp_cluster(Z, lo, seed=seed)
        best_labels = labels
        best_k = len(set(labels.tolist()))
        best_sil = _silhouette_score(Z, labels) if best_k >= 2 else 0.0

    # Canonical cluster relabeling by descending size
    counts_map = {int(c): int(np.sum(best_labels == c)) for c in np.unique(best_labels)}
    order = sorted(counts_map.keys(), key=lambda c: (-counts_map[c], c))
    remap = {old: new for new, old in enumerate(order)}
    canonical = [remap[int(c)] for c in best_labels.tolist()]
    return {
        "labels": canonical,
        "k_selected": len(order),
        "silhouette": round(float(best_sil), 5),
        "scan": scan,
        "cluster_sizes": {f"beh_cluster_{i}": int(sum(1 for lb in canonical if lb == i)) for i in range(len(order))},
    }


def build_solver_feedback_summary(
    fp_bundle: dict[str, Any],
    clustering: dict[str, Any],
    target_solver: str,
    solver_scores: dict[str, list[float]],
    *,
    top_k_clusters: int = 3,
) -> list[dict[str, Any]]:
    """Build anonymized, high-regret cluster feedback for closed-loop adversarial constructor synthesis."""
    labels = clustering["labels"]
    target_vals = [float(v) for v in solver_scores[target_solver]]
    regrets = fp_bundle["target_regrets"] or [0.0] * len(labels)
    stds = fp_bundle["solver_std"]
    summaries = []
    for c in sorted(set(labels)):
        idxs = [i for i, lb in enumerate(labels) if lb == c]
        if not idxs:
            continue
        c_tvals = [target_vals[i] for i in idxs]
        c_regs = [float(regrets[i]) for i in idxs]
        c_stds = [float(stds[i]) for i in idxs]
        summaries.append({
            "behavioral_cluster": f"beh_cluster_{c}",
            "size": len(idxs),
            "target_mean": round(sum(c_tvals) / len(c_tvals), 4),
            "target_cvar10": round(compute_cvar(c_tvals, 0.10), 4),
            "mean_regret_vs_best_peer": round(sum(c_regs) / len(c_regs), 4),
            "max_regret_vs_best_peer": round(max(c_regs), 4),
            "mean_solver_dispersion": round(sum(c_stds) / len(c_stds), 4),
        })
    summaries.sort(key=lambda r: (-r["mean_regret_vs_best_peer"], r["target_cvar10"]))
    return summaries[:top_k_clusters]


def behavioral_novelty(vec: list[float], archive_vectors: list[list[float]]) -> float:
    """Minimum cosine/L2 distance in behavioral regret space to existing archived counterexamples."""
    if not archive_vectors:
        return 1.0
    v = np.asarray(vec, dtype=float)
    nv = float(np.linalg.norm(v))
    best_dist = float("inf")
    for other in archive_vectors:
        o = np.asarray(other, dtype=float)
        no = float(np.linalg.norm(o))
        if nv > 1e-12 and no > 1e-12:
            cos_d = 1.0 - float(np.dot(v, o) / (nv * no))
        else:
            cos_d = float(np.linalg.norm(v - o))
        if cos_d < best_dist:
            best_dist = cos_d
    return max(0.0, min(2.0, best_dist))


def pareto_update_adversarial_archive(
    archive: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    capacity: int,
) -> list[dict[str, Any]]:
    """NSGA-II non-dominated + crowding-distance archive selection over (gap, novelty, spread).

    Eliminates fragile fixed linear weights (`1.0*gap + 0.25*spread + 0.1*novelty`).
    """
    accepted = [entry for entry in (archive + candidates) if entry.get("status") == "accepted"]
    if not accepted:
        return []
    # Deduplicate by content key or id keeping latest
    dedup: dict[str, dict[str, Any]] = {}
    for entry in accepted:
        k = str(entry.get("key") or entry.get("id"))
        dedup[k] = entry
    pool = list(dedup.values())

    # Recompute behavioral novelty against rest of pool if behavioral vectors exist
    beh_vecs = [e.get("behavioral_vector") for e in pool]
    has_beh = all(isinstance(v, list) and len(v) >= 2 for v in beh_vecs)
    points: list[list[float]] = []
    for idx, entry in enumerate(pool):
        gap = max(0.0, float(entry.get("gap") or 0.0))
        spread = max(0.0, float(entry.get("spread") or 0.0))
        if has_beh:
            others = [beh_vecs[j] for j in range(len(pool)) if j != idx]
            nov = behavioral_novelty(beh_vecs[idx], others)
            entry["behavioral_novelty"] = round(nov, 5)
        else:
            nov = max(0.0, float(entry.get("novelty") or 0.0))
        points.append([-gap, -nov, -spread])

    fronts = fast_non_dominated_sort(points)
    selected: list[dict[str, Any]] = []
    for rank, front in enumerate(fronts):
        cd = crowding_distances(points, front)
        ordered = sorted(
            front,
            key=lambda i: (-cd[i], points[i][0], points[i][1], str(pool[i].get("id", ""))),
        )
        for i in ordered:
            row = pool[i]
            row["pareto_rank"] = rank
            row["crowding_distance"] = None if not math.isfinite(cd[i]) else round(cd[i], 5)
            selected.append(row)
            if len(selected) >= capacity:
                return selected
    return selected
