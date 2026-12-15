"""Unlabeled development-corpus style profiler and distributional distance metric.

Strictly operates on split=='dev' instances and strips all filenames/IDs so
ground-truth family labels can never leak into synthesized constructors.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import mean, pstdev

FEATURE_NAMES = (
    "item_count",
    "total_volume_ratio",
    "min_side_observed",
    "max_side_ratio",
    "mean_aspect_ratio",
    "max_aspect_ratio",
    "volume_cv",
    "unit_thin_fraction",
    "first_half_volume_share",
    "adjacent_size_l1",
)


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    ordered = sorted(float(v) for v in values)
    n = len(ordered)

    def pick(q: float) -> float:
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        return ordered[lo] * (1.0 - frac) + ordered[hi] * frac

    return {
        "min": round(ordered[0], 5),
        "p10": round(pick(0.10), 5),
        "p50": round(pick(0.50), 5),
        "p90": round(pick(0.90), 5),
        "max": round(ordered[-1], 5),
        "mean": round(mean(ordered), 5),
        "std": round(pstdev(ordered) if n > 1 else 0.0, 5),
    }


def summarize_packing_instance(instance: dict) -> list[float]:
    """Extract a 10D label-free geometric/order feature vector from one instance."""
    bin_size = [int(x) for x in instance["bin_size"]]
    bin_vol = max(1, math.prod(bin_size))
    max_bin = max(1, max(bin_size))
    sizes = [[int(v) for v in item["size"]] for item in instance["items"]]
    n = len(sizes)
    if n == 0:
        return [0.0] * len(FEATURE_NAMES)
    vols = [math.prod(s) for s in sizes]
    total_vol = sum(vols)
    aspects = [max(s) / max(1, min(s)) for s in sizes]
    min_sides = [min(s) for s in sizes]
    max_sides = [max(s) for s in sizes]
    vol_mean = total_vol / n
    vol_cv = (pstdev(vols) / vol_mean) if n > 1 and vol_mean > 0 else 0.0
    unit_thin = sum(1 for ms in min_sides if ms == 1) / n
    half = n // 2
    first_half_share = (sum(vols[:half]) / total_vol) if half > 0 and total_vol > 0 else 0.5
    if n > 1:
        adj_diffs = [
            sum(abs(sizes[t][a] - sizes[t - 1][a]) for a in range(3)) / (3.0 * max_bin)
            for t in range(1, n)
        ]
        adj_l1 = mean(adj_diffs)
    else:
        adj_l1 = 0.0
    return [
        float(n),
        float(total_vol) / float(bin_vol),
        float(min(min_sides)),
        float(max(max_sides)) / float(max_bin),
        float(mean(aspects)),
        float(max(aspects)),
        float(vol_cv),
        float(unit_thin),
        float(first_half_share),
        float(adj_l1),
    ]


def _sq_dist(a: list[float], b: list[float]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def _standardize(vectors: list[list[float]]) -> list[list[float]]:
    dim = len(vectors[0])
    means = [mean(v[d] for v in vectors) for d in range(dim)]
    stds = [max(1e-6, pstdev(v[d] for v in vectors)) for d in range(dim)]
    return [[(v[d] - means[d]) / stds[d] for d in range(dim)] for v in vectors]


def _silhouette_score(z: list[list[float]], labels: list[int]) -> float:
    """Mean Euclidean silhouette score in standardized feature space; O(N^2), label-free."""
    n = len(z)
    if n < 3:
        return 0.0
    clusters: dict[int, list[int]] = {}
    for idx, lb in enumerate(labels):
        clusters.setdefault(lb, []).append(idx)
    if len(clusters) < 2:
        return 0.0
    # Precompute pairwise Euclidean distances once.
    dists = [[0.0] * n for _ in range(n)]
    for i in range(n):
        zi = z[i]
        row_i = dists[i]
        for j in range(i + 1, n):
            d = math.sqrt(_sq_dist(zi, z[j]))
            row_i[j] = d
            dists[j][i] = d
    scores = []
    for i in range(n):
        ci = labels[i]
        own = clusters[ci]
        if len(own) <= 1:
            scores.append(0.0)
            continue
        row_i = dists[i]
        a_i = sum(row_i[j] for j in own if j != i) / (len(own) - 1)
        b_i = min(
            sum(row_i[j] for j in members) / len(members)
            for cid, members in clusters.items()
            if cid != ci
        )
        denom = max(a_i, b_i)
        scores.append(((b_i - a_i) / denom) if denom > 1e-12 else 0.0)
    return mean(scores)


def _kmeans_standardized(vectors: list[list[float]], k: int, seed: int = 2026, restarts: int = 12) -> list[int]:
    n = len(vectors)
    k = max(1, min(k, n))
    if k == 1:
        return [0] * n
    dim = len(vectors[0])
    z = _standardize(vectors)

    rng = random.Random(seed)
    best_labels = [i % k for i in range(n)]
    best_inertia = float("inf")

    for _ in range(restarts):
        centers = [list(z[rng.randrange(n)])]
        while len(centers) < k:
            dists = [min(_sq_dist(pt, c) for c in centers) for pt in z]
            total = sum(dists)
            if total <= 1e-12:
                centers.append(list(z[rng.randrange(n)]))
            else:
                idx = rng.choices(range(n), weights=dists, k=1)[0]
                centers.append(list(z[idx]))
        labels = [0] * n
        for _it in range(40):
            changed = False
            for i, pt in enumerate(z):
                best_c = min(range(k), key=lambda c: _sq_dist(pt, centers[c]))
                if labels[i] != best_c:
                    labels[i] = best_c
                    changed = True
            for c in range(k):
                members = [z[i] for i in range(n) if labels[i] == c]
                if members:
                    centers[c] = [mean(m[d] for m in members) for d in range(dim)]
            if not changed:
                break
        inertia = sum(_sq_dist(z[i], centers[labels[i]]) for i in range(n))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = list(labels)

    # Canonicalize cluster indices deterministically by the first up-to-3 feature means.
    present = sorted(set(best_labels))
    order_key = {}
    lead_dims = min(3, dim)
    for c in present:
        idxs = [i for i, lb in enumerate(best_labels) if lb == c]
        order_key[c] = tuple(mean(vectors[i][d] for i in idxs) for d in range(lead_dims))
    ranked = sorted(present, key=lambda c: order_key[c])
    remap = {old: new for new, old in enumerate(ranked)}
    return [remap[lb] for lb in best_labels]


def auto_cluster_standardized(
    vectors: list[list[float]],
    *,
    k_min: int = 2,
    k_max: int = 8,
    min_cluster_size: int | None = None,
    seed: int = 2026,
    restarts: int = 12,
) -> tuple[list[int], dict]:
    """Automatically choose the number of unlabeled style clusters via Silhouette Score."""
    n = len(vectors)
    if n < 4:
        return [0] * n, {"mode": "auto_silhouette", "selected_k": 1, "reason": "corpus_too_small", "candidates": {}}
    dim = len(vectors[0])
    if all(pstdev(v[d] for v in vectors) <= 1e-9 for d in range(dim)):
        return [0] * n, {"mode": "auto_silhouette", "selected_k": 1, "reason": "zero_variance", "candidates": {}}
    min_sz = min_cluster_size if min_cluster_size is not None else max(3, int(round(0.05 * n)))
    lo = max(2, int(k_min))
    hi = min(int(k_max), n // max(1, min_sz), n - 1)
    if hi < lo:
        return [0] * n, {"mode": "auto_silhouette", "selected_k": 1, "reason": "insufficient_samples_for_k_min",
                         "min_cluster_size": min_sz, "candidates": {}}
    z = _standardize(vectors)
    candidates: dict[str, dict] = {}
    best_k = 1
    best_sil = -2.0
    best_labels = [0] * n
    for k in range(lo, hi + 1):
        labels = _kmeans_standardized(vectors, k, seed=seed + 31 * k, restarts=restarts)
        counts = Counter(labels)
        sizes = sorted(counts.values(), reverse=True)
        if len(counts) < k or min(sizes) < min_sz:
            candidates[str(k)] = {"status": "rejected_min_cluster_size", "sizes": sizes}
            continue
        sil = _silhouette_score(z, labels)
        candidates[str(k)] = {"status": "evaluated", "silhouette": round(sil, 5), "sizes": sizes}
        if sil > best_sil + 1e-6:
            best_sil = sil
            best_k = k
            best_labels = labels
    info = {
        "mode": "auto_silhouette",
        "selected_k": best_k,
        "k_range": [lo, hi],
        "min_cluster_size": min_sz,
        "best_silhouette": round(best_sil, 5) if best_k >= 2 else None,
        "candidates": candidates,
    }
    return best_labels, info


def profile_development_corpus(
    case_paths: list[str | Path],
    *,
    n_clusters: int | str | None = "auto",
    k_min: int = 2,
    k_max: int = 8,
    seed: int = 2026,
    featurizer=None,
) -> dict:
    """Profile unlabeled development instances without exposing IDs or file paths."""
    if not case_paths:
        raise ValueError("Require at least one development instance to profile")
    auto_mode = (n_clusters is None or (isinstance(n_clusters, str) and n_clusters.strip().lower() == "auto"))
    if not auto_mode:
        if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be 'auto' or a positive integer")
    raw_instances = []
    for p in case_paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        if data.get("split") != "dev":
            raise ValueError(f"Style profiler strictly forbids non-dev split: {data.get('split')!r}")
        # Strip instance_id and any metadata immediately upon loading.
        raw_instances.append({
            "bin_size": [int(x) for x in data["bin_size"]],
            "items": [{"size": [int(v) for v in it["size"]]} for it in data["items"]],
        })

    if featurizer is not None:
        vectors = featurizer.featurize_batch(raw_instances)
        feat_names = tuple(featurizer.feature_names)
        featurizer_name = str(getattr(featurizer, "name", type(featurizer).__name__))
    else:
        vectors = [summarize_packing_instance(inst) for inst in raw_instances]
        feat_names = FEATURE_NAMES
        featurizer_name = "domain_adapter"

    if auto_mode:
        labels, selection_info = auto_cluster_standardized(
            vectors, k_min=k_min, k_max=k_max, seed=seed
        )
    else:
        labels = _kmeans_standardized(vectors, n_clusters, seed=seed)
        selection_info = {"mode": "fixed", "requested_k": n_clusters, "selected_k": len(set(labels))}
    actual_k = len(set(labels))

    all_counts = [len(inst["items"]) for inst in raw_instances]
    all_sides = [s for inst in raw_instances for it in inst["items"] for s in it["size"]]
    all_aspects = [
        max(max(it["size"]) / max(1, min(it["size"])) for it in inst["items"])
        for inst in raw_instances if inst["items"]
    ] or [1.0]
    bin_sizes = sorted({tuple(inst["bin_size"]) for inst in raw_instances})
    global_scales = {
        name: round(max(1e-3, pstdev(v[idx] for v in vectors) if len(vectors) > 1 else 1.0), 6)
        for idx, name in enumerate(feat_names)
    }

    rng = random.Random(seed)
    clusters = []
    for cid in range(actual_k):
        member_idxs = [i for i, lb in enumerate(labels) if lb == cid]
        c_vecs = [vectors[i] for i in member_idxs]
        c_insts = [raw_instances[i] for i in member_idxs]
        feat_summary = {
            name: _quantiles([v[f_idx] for v in c_vecs])
            for f_idx, name in enumerate(feat_names)
        }
        side_counter = Counter(s for inst in c_insts for it in inst["items"] for s in it["size"])
        total_sides = max(1, sum(side_counter.values()))
        side_hist = {str(k): round(side_counter[k] / total_sides, 4) for k in sorted(side_counter)}

        sample_idxs = rng.sample(member_idxs, min(2, len(member_idxs)))
        snippets = []
        for s_idx in sample_idxs:
            inst = raw_instances[s_idx]
            szs = [it["size"] for it in inst["items"]]
            snippets.append({
                "bin_size": inst["bin_size"],
                "item_count": len(szs),
                "total_volume_ratio": round(sum(math.prod(s) for s in szs) / max(1, math.prod(inst["bin_size"])), 4),
                "first_8_sizes": szs[:8],
                "last_4_sizes": szs[-4:],
            })
        clusters.append({
            "cluster_id": f"cluster_{cid}",
            "count": len(member_idxs),
            "weight": round(len(member_idxs) / len(raw_instances), 4),
            "item_count_bounds": [min(len(inst["items"]) for inst in c_insts),
                                  max(len(inst["items"]) for inst in c_insts)],
            "side_bounds": [min(side_counter), max(side_counter)],
            "side_distribution": side_hist,
            "features": feat_summary,
            "anonymous_snippets": snippets,
        })

    inferred_limits = {
        "bin_size": list(bin_sizes[0]),
        "min_items": min(all_counts),
        "max_items": max(all_counts),
        "min_side": min(all_sides),
        "max_box_side": max(all_sides),
        "max_aspect": max(1, int(math.ceil(max(all_aspects)))),
    }
    return {
        "schema_version": "1.0",
        "featurizer": featurizer_name,
        "corpus_size": len(raw_instances),
        "cluster_count": actual_k,
        "cluster_selection": selection_info,
        "cluster_labels": list(labels),
        "feature_names": list(feat_names),
        "global_feature_scales": global_scales,
        "inferred_limits": inferred_limits,
        "clusters": clusters,
    }


def cluster_distance(
    instances: list[dict],
    cluster_profile: dict,
    global_scales: dict[str, float],
    *,
    featurizer=None,
) -> dict:
    """Compute normalized quantile Wasserstein-1 distance between generated instances and a target cluster."""
    if not instances:
        return {"distance": float("inf"), "per_feature": {}}
    if featurizer is not None:
        vecs = featurizer.featurize_batch(instances)
        feat_names = tuple(featurizer.feature_names)
    else:
        vecs = [summarize_packing_instance(inst) for inst in instances]
        feat_names = FEATURE_NAMES
    target_feats = cluster_profile["features"]
    per_feat = {}
    for idx, name in enumerate(feat_names):
        if name not in target_feats:
            continue
        gen_q = _quantiles([v[idx] for v in vecs])
        tgt_q = target_feats[name]
        scale = max(1e-3, float(global_scales.get(name, 1.0)), 0.05 * abs(float(tgt_q["p50"])))
        # Keep backward-compatible tolerances when legacy packing feature names are used.
        if name == "total_volume_ratio":
            scale = max(scale, 0.15)
        elif name in ("min_side_observed", "unit_thin_fraction"):
            scale = max(scale, 0.10)
        elif name == "item_count":
            scale = max(scale, 5.0)
        q_err = (
            abs(gen_q["p10"] - tgt_q["p10"])
            + abs(gen_q["p50"] - tgt_q["p50"])
            + abs(gen_q["p90"] - tgt_q["p90"])
        ) / (3.0 * scale)
        per_feat[name] = {
            "normalized_error": round(q_err, 4),
            "generated_p50": gen_q["p50"],
            "target_p50": tgt_q["p50"],
        }
    overall = mean(v["normalized_error"] for v in per_feat.values()) if per_feat else float("inf")
    return {"distance": round(overall, 5), "per_feature": per_feat}
