"""Synthesize, repair, refine, and manage parameterized LLM instance constructor programs."""
from __future__ import annotations

import json
from pathlib import Path
import random

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from llm_ahd_3dbpp.artifacts import RunStore

from .constructor_sandbox import (
    run_constructor_sandbox,
    sample_or_mutate_params,
)
from .style_profiler import cluster_distance, profile_development_corpus

TEMPLATES = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "prompts", encoding="utf-8"),
    undefined=StrictUndefined,
    autoescape=False,
)


def parse_constructor_response(text: str) -> tuple[str, str]:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            raw = "\n".join(lines[1:-1]).strip()
        else:
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start:end + 1]
    payload = json.loads(raw)
    desc = str(payload.get("description") or "Synthesized instance constructor").strip()
    code = payload.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Response JSON must include non-empty string field 'code'")
    if code.lstrip().startswith("```"):
        c_lines = code.strip().splitlines()
        code = "\n".join(c_lines[1:-1] if c_lines[-1].strip() == "```" else c_lines[1:]).strip()
    return desc, code


def _offline_fallback_constructor(cluster: dict | None, limits: dict, adversarial: bool = False) -> tuple[str, str]:
    """Deterministic fallback constructor used ONLY when provider is None (offline tests)."""
    if cluster is not None:
        c_lo, c_hi = cluster["item_count_bounds"]
        s_lo, s_hi = cluster["side_bounds"]
        vol_ratio = cluster["features"].get("total_volume_ratio", {}).get("p50", 2.0)
    else:
        c_lo, c_hi = limits["min_items"], min(limits["max_items"], limits["min_items"] + 20)
        s_lo, s_hi = limits["min_side"], limits.get("max_box_side", max(limits["bin_size"]) // 2)
        vol_ratio = 2.0
    c_lo = max(limits["min_items"], int(c_lo))
    c_hi = min(limits["max_items"], max(c_lo, int(c_hi)))
    s_lo = max(limits["min_side"], int(s_lo))
    s_hi = min(limits.get("max_box_side", max(limits["bin_size"])), max(s_lo, int(s_hi)))

    if vol_ratio <= 1.25 and not adversarial:
        desc = f"Offline guillotine partition constructor ({c_lo}..{c_hi} items)"
        code = f'''import math

def parameter_space(limits):
    lo = max(limits["min_items"], {c_lo})
    hi = min(limits["max_items"], max(lo, {c_hi}))
    return {{
        "count": {{"type": "int", "min": lo, "max": hi, "default": (lo + hi) // 2}},
        "cut_bias": {{"type": "float", "min": 0.2, "max": 0.8, "default": 0.4}},
        "order_mode": {{"type": "choice", "choices": ["z_layer", "random", "large_first"], "default": "z_layer"}}
    }}

def build_instance(rng, params, limits):
    bw, bd, bh = limits["bin_size"]
    unit = max(limits["min_side"], {s_lo})
    max_s = limits.get("max_box_side", max(limits["bin_size"]))
    max_asp = limits["max_aspect"]
    target_n = params["count"]
    max_n = limits["max_items"]
    boxes = [((0, 0, 0), (bw, bd, bh))]
    while len(boxes) < max_n:
        over = [
            i for i, b in enumerate(boxes)
            if max(b[1]) >= 2 * unit and (max(b[1]) > max_s or max(b[1]) / min(b[1]) > max_asp)
        ]
        if len(boxes) >= target_n and not over:
            break
        pool = over if over else [i for i, b in enumerate(boxes) if max(b[1]) >= 2 * unit]
        if not pool:
            break
        idx = rng.choices(pool, weights=[b[1][0] * b[1][1] * b[1][2] for i, b in enumerate(boxes) if i in pool], k=1)[0]
        pos, sz = boxes.pop(idx)
        axes = [a for a in (0, 1, 2) if sz[a] >= 2 * unit]
        if max(sz) > max_s or max(sz) / min(sz) > max_asp:
            m_len = max(sz[a] for a in axes)
            axes = [a for a in axes if sz[a] == m_len]
        ax = rng.choice(axes)
        frac = params["cut_bias"] if rng.random() < 0.5 else (1.0 - params["cut_bias"])
        cut = max(unit, min(sz[ax] - unit, int(round(sz[ax] * frac))))
        l_sz = list(sz)
        r_sz = list(sz)
        off = list(pos)
        l_sz[ax] = cut
        r_sz[ax] = sz[ax] - cut
        off[ax] += cut
        boxes.append((pos, (l_sz[0], l_sz[1], l_sz[2])))
        boxes.append(((off[0], off[1], off[2]), (r_sz[0], r_sz[1], r_sz[2])))
    cleaned = []
    for pos, sz in boxes:
        s = [min(d, max_s) for d in sz]
        cap = max(unit, int(min(s) * max_asp))
        s = [min(d, cap) for d in s]
        cleaned.append((pos, (s[0], s[1], s[2])))
    boxes = cleaned
    if params["order_mode"] == "z_layer":
        boxes.sort(key=lambda b: (b[0][2], b[0][1], b[0][0]))
    elif params["order_mode"] == "large_first":
        boxes.sort(key=lambda b: -(b[1][0] * b[1][1] * b[1][2]))
    else:
        rng.shuffle(boxes)
    return [[b[1][0], b[1][1], b[1][2]] for b in boxes]
'''
        return desc, code

    desc = f"Offline discrete stream constructor ({c_lo}..{c_hi} items, sides {s_lo}..{s_hi})"
    code = f'''import math

def parameter_space(limits):
    lo = max(limits["min_items"], {c_lo})
    hi = min(limits["max_items"], max(lo, {c_hi}))
    return {{
        "count": {{"type": "int", "min": lo, "max": hi, "default": (lo + hi) // 2}},
        "size_skew": {{"type": "float", "min": -1.0, "max": 1.0, "default": 0.0}},
        "order_mode": {{"type": "choice", "choices": ["random", "thin_first", "bottleneck"], "default": "bottleneck" if {str(adversarial)} else "random"}}
    }}

def build_instance(rng, params, limits):
    bw, bd, bh = limits["bin_size"]
    lo_s = max(limits["min_side"], {s_lo})
    hi_s = min(limits.get("max_box_side", min(bw, bd, bh)), min(bw, bd, bh), max(lo_s, {s_hi}))
    dom = list(range(lo_s, hi_s + 1))
    span = max(1, hi_s - lo_s)
    weights = [math.exp(params["size_skew"] * (2.0 * (s - lo_s) / span - 1.0)) for s in dom]
    items = []
    for _ in range(params["count"]):
        picked = [lo_s, lo_s, lo_s]
        for _try in range(20):
            cand = [rng.choices(dom, weights=weights, k=1)[0] for _a in range(3)]
            if max(cand) / min(cand) <= limits["max_aspect"]:
                picked = cand
                break
        items.append(picked)
    if params["order_mode"] == "thin_first":
        items.sort(key=lambda s: min(s) / max(s))
    elif params["order_mode"] == "bottleneck":
        small = [s for s in items if s[0] * s[1] * s[2] <= ((lo_s + hi_s) // 2) ** 3]
        large = [s for s in items if s[0] * s[1] * s[2] > ((lo_s + hi_s) // 2) ** 3]
        items = small[:12] + large + small[12:]
    return items
'''
    return desc, code


def validate_and_score_constructor(code: str, limits: dict, cluster_profile: dict | None = None,
                                   global_scales: dict | None = None, *, n_samples: int = 12,
                                   seed: int = 2026, timeout_seconds: float = 10.0,
                                   featurizer=None) -> tuple[dict, dict | None]:
    """Validate constructor across default, boundary, and random parameter samples; return (space, dist_report)."""
    probe_res = run_constructor_sandbox(
        code,
        [{"instance_id": "default_check", "seed": seed, "params": None, "check_determinism": True}],
        limits,
        timeout_seconds=timeout_seconds,
    )
    space = probe_res["parameter_space"]

    # Build boundary + random parameter test batch to guarantee robustness.
    rng = random.Random(seed + 17)
    min_params, max_params = {}, {}
    for k, spec in space.items():
        if spec["type"] in ("int", "float"):
            min_params[k] = spec["min"]
            max_params[k] = spec["max"]
        elif spec["type"] == "choice":
            min_params[k] = spec["choices"][0]
            max_params[k] = spec["choices"][-1]
        elif spec["type"] == "vec3":
            min_params[k] = [spec["min"]] * 3
            max_params[k] = [spec["max"]] * 3

    jobs = [
        {"instance_id": "bound_min", "seed": seed + 1, "params": min_params, "check_determinism": False},
        {"instance_id": "bound_max", "seed": seed + 2, "params": max_params, "check_determinism": False},
    ]
    for idx in range(max(2, n_samples - 2)):
        jobs.append({
            "instance_id": f"sample_{idx:02d}",
            "seed": seed + 100 + idx,
            "params": sample_or_mutate_params(None, space, rng),
            "check_determinism": False,
        })

    batch_res = run_constructor_sandbox(code, jobs, limits, timeout_seconds=timeout_seconds)
    sample_insts = [
        {"bin_size": list(limits["bin_size"]), "items": [{"size": sz} for sz in out["sizes"]]}
        for out in batch_res["outputs"]
    ]
    dist_report = (
        cluster_distance(sample_insts[2:], cluster_profile, global_scales or {}, featurizer=featurizer)
        if cluster_profile is not None else None
    )
    return space, dist_report


def _generate_verified_constructor(provider, template_name: str, render_ctx: dict, limits: dict,
                                   store: RunStore, tag: str, cluster_profile: dict | None,
                                   global_scales: dict | None, *, max_repairs: int = 2,
                                   seed: int = 2026, adversarial: bool = False,
                                   featurizer=None) -> tuple[dict | None, dict]:
    usage = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    if provider is None:
        desc, code = _offline_fallback_constructor(cluster_profile, limits, adversarial=adversarial)
        space, dist_rep = validate_and_score_constructor(
            code, limits, cluster_profile, global_scales, seed=seed, featurizer=featurizer,
        )
        return {
            "description": desc,
            "code": code,
            "parameter_space": space,
            "distance_report": dist_rep,
        }, usage

    template = TEMPLATES.get_template(template_name)
    last_error = None
    for attempt in range(max_repairs + 1):
        ctx = {**render_ctx, "repair_error": last_error}
        prompt = template.render(**ctx)
        store.text(f"{tag}_attempt{attempt}.prompt.txt", prompt)
        try:
            resp = provider.generate(role="constructor_synthesizer", messages=[{"role": "user", "content": prompt}])
            store.text(f"{tag}_attempt{attempt}.response.txt", resp.text)
            usage["llm_calls"] += 1
            usage["prompt_tokens"] += resp.prompt_tokens or 0
            usage["completion_tokens"] += resp.completion_tokens or 0
            desc, code = parse_constructor_response(resp.text)
            space, dist_rep = validate_and_score_constructor(
                code, limits, cluster_profile, global_scales, seed=seed + attempt, featurizer=featurizer,
            )
            return {
                "description": desc,
                "code": code,
                "parameter_space": space,
                "distance_report": dist_rep,
            }, usage
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            store.text(f"{tag}_attempt{attempt}.error.txt", last_error)
    return None, usage


def synthesize_constructor_pool(store_dir: str | Path, case_paths: list[str | Path] | None,
                                limits: dict, provider, *, n_clusters: int | str | None = "auto",
                                k_min: int = 2, k_max: int = 8,
                                refine_rounds: int = 2, adversarial_mutations: int | str | None = "auto",
                                max_repairs: int = 2, max_cluster_distance: float = 0.95,
                                seed: int = 2026,
                                solver_feedback: list | None = None,
                                featurizer=None) -> dict:
    """Profile unlabeled D_dev (if supplied) and synthesize Mimic + Adversarial constructors."""
    store = RunStore(Path(store_dir))
    total_usage = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def add_usage(u: dict) -> None:
        for k in total_usage:
            total_usage[k] += u.get(k, 0)

    profile = None
    effective_limits = dict(limits)
    if case_paths:
        if featurizer is None and provider is not None:
            from .featurizers import LLMAuthoredFeaturizer
            raw_for_feat = []
            for p in case_paths:
                data = json.loads(Path(p).read_text(encoding="utf-8"))
                if data.get("split") != "dev":
                    raise ValueError(f"Style profiler strictly forbids non-dev split: {data.get('split')!r}")
                raw_for_feat.append({
                    "bin_size": [int(x) for x in data["bin_size"]],
                    "items": [{"size": [int(v) for v in it["size"]]} for it in data["items"]],
                })
            featurizer = LLMAuthoredFeaturizer.synthesize(
                raw_for_feat, provider, store_dir=store.path / "llm_featurizer", seed=seed,
            )
            add_usage(featurizer.usage)
        profile = profile_development_corpus(
            case_paths, n_clusters=n_clusters, k_min=k_min, k_max=k_max, seed=seed,
            featurizer=featurizer,
        )
        store.json("style_profile.json", profile)
        inf = profile["inferred_limits"]
        effective_limits.setdefault("bin_size", inf["bin_size"])
        effective_limits["min_items"] = min(int(effective_limits.get("min_items", inf["min_items"])), int(inf["min_items"]))
        effective_limits["max_items"] = max(int(effective_limits.get("max_items", inf["max_items"])), int(inf["max_items"]))
        effective_limits["min_side"] = min(int(effective_limits.get("min_side", inf["min_side"])), int(inf["min_side"]))
        effective_limits["max_box_side"] = max(int(effective_limits.get("max_box_side", inf["max_box_side"])), int(inf["max_box_side"]))
        effective_limits["max_aspect"] = max(int(effective_limits.get("max_aspect", inf["max_aspect"])), int(inf["max_aspect"]))

    constructors = []
    fallback_slots = n_clusters if isinstance(n_clusters, int) and not isinstance(n_clusters, bool) else 4
    clusters = profile["clusters"] if profile is not None else [None] * max(1, fallback_slots)
    if adversarial_mutations is None or (isinstance(adversarial_mutations, str) and adversarial_mutations.strip().lower() == "auto"):
        adversarial_mutations = len(clusters)
    else:
        adversarial_mutations = int(adversarial_mutations)
    global_scales = profile["global_feature_scales"] if profile is not None else None

    def _init_and_refine(idx: int, cluster: dict | None, tag_prefix: str, attempt_seed: int) -> dict | None:
        ctx = {
            "mode": "zero_shot" if cluster is None else "mimic_init",
            "limits": effective_limits,
            "cluster": cluster,
            "slot_index": idx,
            "previous_code": None,
            "distance_report": None,
        }
        cand, u = _generate_verified_constructor(
            provider, "constructor_init.jinja2", ctx, effective_limits,
            store, f"{tag_prefix}_init", cluster, global_scales,
            max_repairs=max_repairs, seed=attempt_seed, adversarial=False,
            featurizer=featurizer,
        )
        add_usage(u)
        if cand is None:
            return None
        if (provider is not None and cluster is not None and refine_rounds > 0 and
                cand["distance_report"] and cand["distance_report"]["distance"] > 0.35):
            for r_idx in range(refine_rounds):
                if cand["distance_report"]["distance"] <= 0.35:
                    break
                ref_ctx = {
                    "mode": "mimic_refine",
                    "limits": effective_limits,
                    "cluster": cluster,
                    "slot_index": idx,
                    "previous_code": cand["code"],
                    "distance_report": cand["distance_report"],
                }
                refined, u_ref = _generate_verified_constructor(
                    provider, "constructor_init.jinja2", ref_ctx, effective_limits,
                    store, f"{tag_prefix}_ref{r_idx}", cluster, global_scales,
                    max_repairs=max_repairs, seed=attempt_seed + 500 + r_idx, adversarial=False,
                    featurizer=featurizer,
                )
                add_usage(u_ref)
                if (refined is not None and refined["distance_report"] and
                        refined["distance_report"]["distance"] < cand["distance_report"]["distance"]):
                    cand = refined
        return cand

    for idx, cluster in enumerate(clusters):
        cid = f"mimic_{idx:02d}"
        cand = _init_and_refine(idx, cluster, f"synth/{cid}", seed + idx * 31)
        if (provider is not None and cluster is not None and max_cluster_distance > 0 and
                (cand is None or (cand["distance_report"] and cand["distance_report"]["distance"] > max_cluster_distance))):
            retry_cand = _init_and_refine(idx, cluster, f"synth/{cid}_retry", seed + 2000 + idx * 53)
            if retry_cand is not None:
                if (cand is None or not cand.get("distance_report") or
                        retry_cand["distance_report"]["distance"] < cand["distance_report"]["distance"]):
                    cand = retry_cand
        if cand is None:
            continue

        entry = {
            "id": cid,
            "kind": "mimic",
            "target_cluster": cluster["cluster_id"] if cluster else None,
            "description": cand["description"],
            "parameter_space": cand["parameter_space"],
            "cluster_distance": cand["distance_report"]["distance"] if cand["distance_report"] else None,
            "distance_report": cand["distance_report"],
            "code_file": f"constructors/{cid}.py",
        }
        store.text(entry["code_file"], cand["code"])
        entry["code"] = cand["code"]
        constructors.append(entry)

    if not constructors:
        raise RuntimeError("Constructor synthesis failed to produce any valid mimic constructor")

    # Stage 2: Synthesize Adversarial Stress Constructors from Mimic pool
    ops = ("c_bottleneck", "c_order", "c_hybrid")
    mimics = list(constructors)
    for m_idx in range(adversarial_mutations):
        aid = f"adv_{m_idx:02d}"
        parent = mimics[m_idx % len(mimics)]
        op = ops[m_idx % len(ops)]
        donor = mimics[(m_idx + 1) % len(mimics)] if op == "c_hybrid" and len(mimics) > 1 else None
        target_cluster = (
            next((c for c in (profile["clusters"] if profile else []) if c["cluster_id"] == parent["target_cluster"]), None)
        )
        m_ctx = {
            "limits": effective_limits,
            "operator": op,
            "parent_id": parent["id"],
            "parent_description": parent["description"],
            "parent_code": parent["code"],
            "donor_code": donor["code"] if donor else None,
            "solver_feedback": solver_feedback or [],
        }
        adv_cand, u_adv = _generate_verified_constructor(
            provider, "constructor_mutate.jinja2", m_ctx, effective_limits,
            store, f"synth/{aid}_{op}", target_cluster, global_scales,
            max_repairs=max_repairs, seed=seed + 1000 + m_idx * 37, adversarial=True,
            featurizer=featurizer,
        )
        add_usage(u_adv)
        if adv_cand is None:
            continue
        entry = {
            "id": aid,
            "kind": "adversarial",
            "operator": op,
            "parent_constructor": parent["id"],
            "target_cluster": parent["target_cluster"],
            "description": adv_cand["description"],
            "parameter_space": adv_cand["parameter_space"],
            "cluster_distance": adv_cand["distance_report"]["distance"] if adv_cand["distance_report"] else None,
            "code_file": f"constructors/{aid}.py",
        }
        store.text(entry["code_file"], adv_cand["code"])
        entry["code"] = adv_cand["code"]
        constructors.append(entry)

    manifest = {
        "schema_version": "1.0",
        "mode": "blind_dev_induction" if case_paths else "zero_shot_spec",
        "effective_limits": effective_limits,
        "usage": total_usage,
        "constructors": [{k: v for k, v in c.items() if k != "code"} for c in constructors],
    }
    store.json("constructor_pool.json", manifest)
    return {
        "manifest": manifest,
        "constructors": {c["id"]: c for c in constructors},
        "effective_limits": effective_limits,
        "usage": total_usage,
        "profile": profile,
    }
