"""Prepare bounded, anonymized, token-efficient LLM feedback from complete trajectory evidence."""
from copy import deepcopy
from difflib import unified_diff
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, pstdev

from .config import read_json, settings
from .critic import FEEDBACK_REVISION, build_feedback, state_features
from .domain import Item, PlacementCandidate, digest as domain_digest, state_from_data, to_data
from .geometry import validate_candidate


_STALE_STEP_EVIDENCE_KEYS = frozenset({
    "step_index",
    "signal",
    "target_action",
    "reference_action",
    "reference_action_offered_by_target",
    "single_action_probe_gain",
    "single_action_repair_witness",
    "state_signature",
    "packed_boxes_hash",
    "state_before_hash",
    "state_hash",
    "state_before",
    "packed_count",
    "placed_count",
    "current_item",
    "item",
})


def _hash_matches(expected, candidates: tuple[str, ...]) -> bool:
    if not isinstance(expected, str):
        return False
    exp = expected.strip().lower()
    if len(exp) < 8:
        return False
    return any(cand == exp or (len(exp) >= 12 and cand.startswith(exp)) for cand in candidates)


def _state_signature_hashes(state_before: dict) -> tuple[str, ...]:
    placed = state_before.get("placed_items") or []
    geom_ordered = [(tuple(p["position"]), tuple(p["oriented_size"])) for p in placed]
    geom_sorted = sorted(geom_ordered)
    with_id = [(p.get("item_id"), tuple(p["position"]), tuple(p["oriented_size"])) for p in placed]
    compact_text = ",".join(
        f"{p['position'][0]},{p['position'][1]},{p['position'][2]}:"
        f"{p['oriented_size'][0]},{p['oriented_size'][1]},{p['oriented_size'][2]}"
        for p in placed
    )
    return (
        domain_digest(placed),
        domain_digest(geom_ordered),
        domain_digest(geom_sorted),
        domain_digest(with_id),
        domain_digest(state_before),
        hashlib.sha256(compact_text.encode("utf-8")).hexdigest(),
    )


def _item_matches(expected_item, row_item) -> bool:
    if not isinstance(row_item, dict):
        return False
    if isinstance(expected_item, dict):
        if "item_id" in expected_item and expected_item["item_id"] != row_item.get("item_id"):
            return False
        if "size" in expected_item and tuple(expected_item["size"]) != tuple(row_item.get("size") or ()):
            return False
        return "item_id" in expected_item or "size" in expected_item
    if isinstance(expected_item, (list, tuple)) and len(expected_item) == 3:
        return tuple(expected_item) == tuple(row_item.get("size") or ())
    return expected_item == row_item


def _verify_challenge_state_alignment(case: dict, evidence: dict, protocol=None) -> bool:
    """Verify current parent reaches step_index in the same physical state before attaching step hints."""
    step_index = evidence.get("step_index")
    if type(step_index) is not int:
        return False
    row = next(
        (r for r in case.get("traces", []) if r.get("step_index") == step_index),
        None,
    )
    if row is None or not isinstance(row.get("state_before"), dict):
        return False
    state_before = row["state_before"]
    placed = state_before.get("placed_items") or []
    sig = evidence.get("state_signature") if isinstance(evidence.get("state_signature"), dict) else evidence
    expected_hash = sig.get("packed_boxes_hash") or sig.get("state_before_hash") or sig.get("state_hash")
    has_state_before = isinstance(sig.get("state_before"), dict)
    expected_count = sig.get("packed_count") if "packed_count" in sig else sig.get("placed_count")
    expected_item = sig.get("current_item") if "current_item" in sig else sig.get("item")

    # Require an explicit physical state signature (or verified empty-bin step 0 with matching item).
    if expected_hash is None and not has_state_before:
        if not (expected_count == 0 and len(placed) == 0 and expected_item is not None):
            return False
    if has_state_before and sig["state_before"] != state_before:
        return False
    if expected_hash is not None and not _hash_matches(expected_hash, _state_signature_hashes(state_before)):
        return False
    if expected_count is not None and (type(expected_count) is not int or expected_count != len(placed)):
        return False
    if expected_item is not None and not _item_matches(expected_item, row.get("item")):
        return False

    ref = evidence.get("reference_action")
    if ref is not None and protocol is not None:
        if not (isinstance(ref, dict) and "position" in ref and "oriented_size" in ref):
            return False
        row_item = row.get("item")
        if not isinstance(row_item, dict) or "item_id" not in row_item or "size" not in row_item:
            return False
        try:
            state = state_from_data(state_before)
            item = Item(row_item["item_id"], tuple(row_item["size"]))
            cand = PlacementCandidate(
                tuple(ref["position"]),
                tuple(ref["oriented_size"]),
                str(ref.get("source", "reference")),
            )
            if not validate_candidate(state, item, cand, protocol).valid:
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def _format_challenge_evidence(case: dict, evidence: dict, anon_case_id: str, protocol=None) -> dict:
    if _verify_challenge_state_alignment(case, evidence, protocol=protocol):
        return {"case_id": anon_case_id, **evidence, "state_aligned": True}
    instance_meta = {
        k: v for k, v in evidence.items()
        if k not in _STALE_STEP_EVIDENCE_KEYS
    }
    return {"case_id": anon_case_id, **instance_meta, "state_aligned": False}


# Named controls for feedback comparisons; these do not change the search method.
VARIANTS = {
    "terminal": ("terminal", "linear", "mc", "uniform"),
    "trajectory": ("trajectory", "linear", "mc", "uniform"),
    "mc": ("mc", "linear", "mc", "uniform"),
    "value_mc": ("rl", "linear", "mc", "uniform"),
    "td_uniform": ("rl", "linear", "td_lambda", "uniform"),
    "td_gae": ("rl", "linear", "td_lambda", "gae"),
    "td_random": ("rl", "linear", "td_lambda", "random"),
}


def apply_variant(options, name):
    """Change feedback only, keeping MCTS and module rotation controlled."""
    result = deepcopy(options)
    mode, backend, method, selection = VARIANTS[name]
    result["feedback_variant"] = name
    result["search"].update(strategy="mcts", module_selection="round_robin")
    result["critic"].update(
        feedback_mode=mode,
        value_backend=backend,
        value_method=method,
        step_selection=selection,
        candidate_q=(mode == "rl"),
        feedback_layout="controlled",
        preserve_steps=True,
    )
    return result


def summarize_case_metrics(metrics_list, base_metrics_list=None, id_map=None, top_k=5):
    """Compact, family-blind summary of an evaluated case pool (replaces dumping hundreds of raw JSON rows)."""
    valid_vals = [
        float(m["objective"])
        for m in metrics_list
        if m.get("valid_execution") is True and isinstance(m.get("objective"), (int, float))
    ]
    n_total = len(metrics_list)
    summary = {
        "case_count": n_total,
        "valid_count": len(valid_vals),
        "completed_count": sum(1 for m in metrics_list if m.get("completed") is True),
        "mean_objective": round(mean(valid_vals), 6) if valid_vals else None,
        "std_objective": round(pstdev(valid_vals), 6) if len(valid_vals) > 1 else 0.0,
    }
    if valid_vals:
        sv = sorted(valid_vals)
        n = len(sv)
        k_tail = max(1, int(math.ceil(0.10 * n)))
        summary["cvar10"] = round(sum(sv[:k_tail]) / k_tail, 6)
        summary["worst_objective"] = round(sv[0], 6)
        summary["quantiles_p10_p50_p90"] = [
            round(sv[int(0.10 * (n - 1))], 6),
            round(sv[int(0.50 * (n - 1))], 6),
            round(sv[int(0.90 * (n - 1))], 6),
        ]
    if base_metrics_list and len(base_metrics_list) == len(metrics_list):
        diffs = []
        for idx, (bm, cm) in enumerate(zip(base_metrics_list, metrics_list)):
            bo, co = bm.get("objective"), cm.get("objective")
            if isinstance(bo, (int, float)) and isinstance(co, (int, float)):
                raw_id = cm.get("instance_id") or bm.get("instance_id") or f"case_{idx:02d}"
                anon = id_map.get(raw_id, f"case_{idx:02d}") if id_map else f"case_{idx:02d}"
                diffs.append((round(float(co - bo), 6), anon))
        if diffs:
            deltas = [d for d, _ in diffs]
            diffs_sorted = sorted(diffs, key=lambda x: x[0])
            summary["vs_reference"] = {
                "mean_delta": round(sum(deltas) / len(deltas), 6),
                "improved_count": sum(1 for d in deltas if d > 1e-9),
                "regressed_count": sum(1 for d in deltas if d < -1e-9),
                "unchanged_count": sum(1 for d in deltas if abs(d) <= 1e-9),
                "worst_regressions": [{"case_id": cid, "delta": d} for d, cid in diffs_sorted[:top_k] if d < -1e-9],
                "best_gains": [{"case_id": cid, "delta": d} for d, cid in reversed(diffs_sorted[-top_k:]) if d > 1e-9],
            }
    return summary


def _build_anon_id_map(cases) -> dict[str, str]:
    mapping = {}
    for idx, c in enumerate(cases):
        cid = c.get("case_id") or f"case_{idx:02d}"
        iid = (c.get("metrics") or {}).get("instance_id")
        if iid:
            mapping[str(iid)] = cid
    return mapping


def _anonymize_payload(obj, id_map: dict[str, str]):
    """Recursively replace real instance_ids with anonymous case_XX tags to prevent family-name leakage."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "instance_id" and isinstance(v, str):
                out["case_id"] = id_map.get(v, "case_anon")
            elif k in ("selected_case_ids",) and isinstance(v, list):
                out[k] = [id_map.get(str(x), str(x)) if isinstance(x, str) else x for x in v]
            else:
                out[k] = _anonymize_payload(v, id_map)
        return out
    if isinstance(obj, list):
        return [_anonymize_payload(item, id_map) for item in obj]
    if isinstance(obj, str) and obj in id_map:
        return id_map[obj]
    return obj


def _rotation_seed(base_seed: int, parent_name: str, step_count: int, role: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{parent_name}:{step_count}:{role}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def load_feedback(store, cases, config, options):
    """复用同一父程序的完整证据；版本变化时从已有轨迹按需读盘重算。"""
    from .search_state import hydrate_cases_from_node_dir
    full = read_json(store.path / "feedback.json") if (store.path / "feedback.json").exists() else {}
    context = {
        "critic": options["critic"],
        "protocol": to_data(settings(config)[0]),
        "max_candidates": config["generator"]["max_candidates"],
    }
    if full.get("feedback_revision") != FEEDBACK_REVISION or full.get("feedback_context") != context:
        hydrated_cases = hydrate_cases_from_node_dir(store.path, cases)
        model, credit, full = build_feedback(
            hydrated_cases, settings(config)[0], options["critic"], config["generator"]["max_candidates"], store.path
        )
        full["feedback_context"] = context
        store.json("critic.json", model)
        store.jsonl("credit.jsonl", credit)
        store.json("feedback.json", full)
    return full


def prepare_feedback(full, parent, role, elite, events, results, config, options, replay_evidence=None):
    """组装发送给 LLM 的紧凑匿名副本；磁盘完整证据不受字符截断或匿名化影响。"""
    cases = results[parent.name].cases
    parent_metrics = [c["metrics"] for c in cases]
    id_map = _build_anon_id_map(cases)
    feedback = deepcopy(full)
    refinement = options["search"].get("refinement", {})
    protected_rows = {}

    prev_children = []
    for e in [ev for ev in events if ev["parent"] == parent.name][-2:]:
        entry = {k: e[k] for k in ("node", "role", "outcome", "reward", "error") if k in e}
        if "cases" in e and e["cases"]:
            entry["summary"] = summarize_case_metrics(e["cases"], parent_metrics, id_map=id_map, top_k=2)
        prev_children.append(entry)

    raw_max_per_case = [
        int(c["peak_raw_candidates"])
        if "peak_raw_candidates" in c
        else max((len(r["raw_candidates"]) for r in c.get("traces", [])), default=0)
        for c in cases
    ]
    from collections import Counter as _Counter
    from .search_state import summarize_trace_slot_stats
    tot_steps = 0
    tot_raw = 0
    tot_legal = 0
    tot_dups = 0
    tot_invalid = 0
    inv_reasons = _Counter()
    for c in cases:
        ss = c.get("candidate_slot_stats")
        if ss is None and c.get("traces"):
            ss = summarize_trace_slot_stats(c["traces"])
        if ss:
            tot_steps += int(ss.get("steps") or 0)
            tot_raw += int(ss.get("total_raw") or 0)
            tot_legal += int(ss.get("total_legal") or 0)
            tot_dups += int(ss.get("total_duplicates") or 0)
            tot_invalid += int(ss.get("total_invalid") or 0)
            for rk, rv in (ss.get("invalid_reasons") or {}).items():
                inv_reasons[str(rk)] += int(rv or 0)
    wasted_rate = (tot_invalid + tot_dups) / tot_raw if tot_raw > 0 else 0.0
    top_reasons = {
        rk: round(rv / tot_raw, 4)
        for rk, rv in inv_reasons.most_common(3)
        if tot_raw > 0 and rv > 0
    }
    cap = config["generator"]["max_candidates"]
    feedback["search_context"] = {
        "parent": parent.name,
        "parent_depth": parent.depth,
        "module": role,
        "elite": elite,
        "previous_children": prev_children,
        "cross_branch_memory": branch_memory(events, parent.name, role, results, id_map=id_map),
        "candidate_budget": {
            "cap": cap,
            "cases_hitting_cap": sum(1 for v in raw_max_per_case if v >= cap),
            "mean_peak_raw_candidates": round(mean(raw_max_per_case), 2) if raw_max_per_case else 0.0,
            "mean_raw_per_step": round(tot_raw / tot_steps, 2) if tot_steps > 0 else None,
            "mean_legal_per_step": round(tot_legal / tot_steps, 2) if tot_steps > 0 else None,
            "invalid_or_dup_rate": round(wasted_rate, 4) if tot_raw > 0 else None,
            "top_invalid_reasons": top_reasons,
        },
    }

    challenge_evidence = options.get("challenge_evidence", {})
    if challenge_evidence:
        protocol = settings(config)[0] if isinstance(config, dict) and "protocol" in config else None
        parent_node_dir = None
        parent_progs = results[parent.name].programs if hasattr(results[parent.name], "programs") else results[parent.name][0]
        if isinstance(parent_progs, dict) and parent_progs:
            first_prog = next(iter(parent_progs.values()))
            parent_node_dir = Path(first_prog).parent.parent
        ce_entries = []
        for idx, case in enumerate(cases):
            iid = case["metrics"]["instance_id"]
            if iid not in challenge_evidence:
                continue
            eval_case = case
            if not case.get("traces") and parent_node_dir is not None:
                cid = case.get("case_id", f"case_{idx:02d}")
                tp = parent_node_dir / "cases" / cid / "traces" / "dev_episode.jsonl"
                if tp.is_file():
                    rows = [json.loads(ln) for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    eval_case = {**case, "traces": rows}
            ce = _format_challenge_evidence(
                    eval_case,
                    challenge_evidence[iid],
                    id_map.get(iid, case["case_id"]),
                    protocol=protocol,
                )
            if refinement.get("enabled") and ce.get("state_aligned"):
                from .refinement import ground_witness
                row = next(r for r in eval_case["traces"] if r["step_index"] == ce["step_index"])
                ce = ground_witness(ce, row, refinement["max_state_boxes"])
                if ce.get("repair_context"):
                    protected_rows[iid] = row
            ce_entries.append(ce)
        if refinement.get("enabled"):
            aligned = [ce for ce in ce_entries if ce.get("repair_context")]
            rng = random.Random(_rotation_seed(options["search"].get("seed", 0), parent.name, len(events), role))
            rng.shuffle(aligned)
            local = refinement.get("local_repair", {})
            if local.get("enabled"):
                aligned.sort(key=lambda ce: (ce["repair_context"].get("reference_gap_fraction") is None or
                                            ce["repair_context"]["reference_gap_fraction"] > local["radius"]))
            ce_entries = aligned[:refinement["witnesses_per_prompt"]] or ce_entries[:refinement["witnesses_per_prompt"]]
            wanted = {ce["case_id"] for ce in ce_entries if ce.get("repair_context")}
            for case in feedback.get("cases", []):
                iid = case.get("metrics", {}).get("instance_id")
                if id_map.get(iid) not in wanted or iid not in protected_rows:
                    continue
                row = protected_rows[iid]
                steps = case.setdefault("steps", [])
                step = next((s for s in steps if s.get("step_index") == row["step_index"]), None)
                if step is None:
                    step = {k: deepcopy(row[k]) for k in ("step_index", "state_before", "item", "selected") if k in row}
                    steps.insert(0, step)
                step["repair_witness_protected"] = True
        feedback["search_context"]["relative_counterexamples"] = ce_entries
    if refinement.get("enabled"):
        from .refinement import group_comparison
        anchor = results.get("000_initial")
        if anchor is not None:
            values = lambda rows: {c["metrics"]["instance_id"]: c["metrics"]["objective"] for c in rows}
            feedback["search_context"]["refinement_groups"] = group_comparison(
                values(cases), values(anchor.cases), refinement["base_instance_ids"], refinement["max_base_mean_drop"],
                mode=refinement.get("base_preservation", "hard"), penalty_weight=refinement.get("base_penalty_weight", 1.))
        for entry, event in zip(prev_children, [ev for ev in events if ev["parent"] == parent.name][-2:]):
            if event.get("refinement_groups"):
                entry["refinement_groups"] = event["refinement_groups"]
        local = refinement.get("local_repair", {})
        if local.get("enabled"):
            from .local_refinement import ordinary_recovery_evidence
            feedback["search_context"]["ordinary_recovery"] = ordinary_recovery_evidence(
                results, events, refinement["base_instance_ids"], id_map, limit=local["recovery_cases"],
                max_drop=0. if refinement.get("base_preservation") == "soft" else refinement["max_base_mean_drop"])
    if replay_evidence and replay_evidence.get("cases"):
        compact_replay = {
            k: v for k, v in replay_evidence.items()
            if k in ("status", "parent", "donor", "mean_effects", "utilization_summary", "selected_role")
        }
        compact_replay["cases"] = [
            {
                "case_id": id_map.get(r.get("instance_id", ""), "case_anon"),
                "step_index": r.get("step_index"),
                "step_selection": r.get("step_selection"),
                "generator_effect": r.get("generator_effect"),
                "scorer_effect": r.get("scorer_effect"),
                "interaction": r.get("interaction"),
            }
            for r in replay_evidence.get("cases", [])[:8]
        ]
        feedback["search_context"]["controlled_replay"] = compact_replay
    else:
        feedback["search_context"]["replay_status"] = (replay_evidence or {}).get("status", "not_available")

    feedback.pop("feedback_context", None)
    feedback["evaluation_summary"] = summarize_case_metrics(parent_metrics, id_map=id_map)

    trace_cases = options["search"].get("llm_trace_cases")
    dynamic_seed = _rotation_seed(options["search"].get("seed", 0), parent.name, len(events), role)
    if trace_cases is not None:
        select_prompt_traces(
            feedback,
            trace_cases,
            options["search"].get("llm_steps_per_case", 3),
            seed=dynamic_seed,
            priority_instance_ids=set(challenge_evidence) if challenge_evidence else None,
        )
        feedback["cases"] = [c for c in feedback.get("cases", []) if c.get("steps")]

    feedback = _anonymize_payload(feedback, id_map)
    if options["critic"].get("feedback_layout") == "controlled":
        return controlled_feedback(feedback, options)
    return compact_feedback(feedback, options["search"]["max_feedback_chars"])


def _step_blunder_rank(step: dict) -> tuple:
    """Keep terminal step first, then prioritize largest negative GAE/TD blunders (never drop peak blunder by step_index)."""
    is_term = bool(step.get("terminal", False))
    gae = step.get("gae")
    td = step.get("td_error")
    sig = gae if isinstance(gae, (int, float)) else td
    if isinstance(sig, (int, float)):
        # Negative signal = suboptimal move relative to state value -> highest priority
        severity = (-float(sig) + 10.0) if sig < 0 else (0.1 * abs(float(sig)))
    else:
        mc = step.get("mc_return")
        severity = float(abs(mc)) if isinstance(mc, (int, float)) else 0.0
    return (1 if is_term else 0, severity, -int(step.get("step_index", 0)))


def select_prompt_traces(feedback, max_cases, max_steps, seed=0, priority_instance_ids=None):
    """Dynamically rotate trace cases across iterations (challenge + worst-performing + general) and preserve blunder peaks."""
    cases = feedback.get("cases", [])
    candidates = [c for c in cases if c.get("steps")]
    ordered = sorted(candidates, key=lambda case: str(case.get("case_id", "")))
    limit = min(max(0, max_cases), len(ordered))
    rng = random.Random(seed)

    chosen = [c for c in ordered if any(s.get("repair_witness_protected") for s in c.get("steps", []))][:limit]
    chosen_ids = {id(c) for c in chosen}
    if limit > 0:
        # 1. Up to 1/3 quota from challenge counterexamples (rotated by dynamic seed)
        if priority_instance_ids:
            p_pool = [c for c in ordered if id(c) not in chosen_ids and c.get("metrics", {}).get("instance_id") in priority_instance_ids]
            if p_pool:
                p_take = min(len(p_pool), max(1, limit // 3), limit - len(chosen))
                for c in rng.sample(p_pool, p_take):
                    chosen.append(c)
                    chosen_ids.add(id(c))
        # 2. Up to 1/3 quota from bottom-quartile hard cases (rotated by dynamic seed)
        rem_pool = [c for c in ordered if id(c) not in chosen_ids]
        with_obj = [
            c for c in rem_pool
            if isinstance((c.get("metrics") or {}).get("objective"), (int, float))
        ]
        if with_obj and len(chosen) < limit:
            by_obj = sorted(with_obj, key=lambda c: float(c["metrics"]["objective"]))
            hard_pool = by_obj[:max(1, math.ceil(len(by_obj) * 0.25))]
            h_take = min(len(hard_pool), limit - len(chosen), max(1, limit // 3))
            for c in rng.sample(hard_pool, h_take):
                chosen.append(c)
                chosen_ids.add(id(c))
        # 3. Remaining quota uniformly rotated across the rest of the development pool
        rest_pool = [c for c in ordered if id(c) not in chosen_ids]
        if rest_pool and len(chosen) < limit:
            chosen.extend(rng.sample(rest_pool, min(len(rest_pool), limit - len(chosen))))
            chosen_ids = {id(c) for c in chosen}

    omitted = 0
    for case in cases:
        steps = case.get("steps", [])
        if id(case) not in chosen_ids:
            omitted += len(steps)
            case["steps"] = []
            continue
        ranked = sorted(steps, key=lambda s: (bool(s.get("repair_witness_protected")), _step_blunder_rank(s)), reverse=True)
        keep = ranked[:max_steps]
        omitted += len(steps) - len(keep)
        case["steps"] = keep

    feedback["trace_sampling"] = {
        "rule": "rotated stratified cases (challenge + hard quartile + pool); terminal + top blunder steps",
        "seed": seed,
        "selected_case_ids": [c.get("case_id") for c in chosen],
        "max_cases": max_cases,
        "max_steps_per_case": max_steps,
        "omitted_step_count": omitted,
        "scope": "prompt only; full feedback remains archived",
    }


def controlled_feedback(feedback, options):
    """All variants use the same representation; selected steps are never dropped."""
    data = deepcopy(feedback)
    if options["critic"]["feedback_mode"] == "terminal":
        data["search_context"].pop("candidate_budget", None)
    return compact_feedback(data, options["search"]["max_feedback_chars"])


def branch_memory(events, parent, role, cache, id_map=None):
    """跨分支传递紧凑统计摘要及短代码差异（不发送逐例长数组）。"""
    candidates = [e for e in events if e["parent"] != parent and e["role"] == role and e["node"] in cache]
    if not candidates:
        return []
    best = max(candidates, key=lambda e: e.get("reward", 0))
    latest = candidates[-1]
    selected = {e["node"]: e for e in (best, latest)}
    memory = []
    for e in selected.values():
        before = cache[e["parent"]][0][role].read_text(encoding="utf-8").splitlines()
        after = cache[e["node"]][0][role].read_text(encoding="utf-8").splitlines()
        diff = [
            l for l in unified_diff(before, after, n=0)
            if l[:1] in ("+", "-") and not l.startswith(("+++", "---"))
            and l[1:].strip() and not l[1:].lstrip().startswith("#")
        ]
        change = "\n".join(diff)
        pc = e.get("parent_comparison") or {}
        deltas = [d for d in (pc.get("objective_deltas") or []) if isinstance(d, (int, float))]
        memory.append({
            "node": e["node"],
            "parent": e["parent"],
            "role": role,
            "reward": e.get("reward"),
            "mean_delta_vs_parent": round(sum(deltas) / len(deltas), 6) if deltas else None,
            "improved_cases": sum(1 for d in deltas if d > 1e-9),
            "regressed_cases": sum(1 for d in deltas if d < -1e-9),
            "behavior_duplicate_of": e.get("behavior_duplicate_of"),
            "code_change_excerpt": change[:450],
            "excerpt_truncated": len(change) > 450,
        })
    return memory


def _compact_step_dict(step: dict) -> None:
    """Trim redundant verbose geometry/candidate fields in-place while preserving diagnostic signals."""
    if "state_before" in step:
        state = state_from_data(step.pop("state_before"))
        bin_vol = max(1, state.bin_size[0] * state.bin_size[1] * state.bin_size[2])
        packed_vol = sum(p.oriented_size[0] * p.oriented_size[1] * p.oriented_size[2] for p in state.placed_items)
        step["state_summary"] = {
            "bin_size": state.bin_size,
            "current_height": state.current_height,
            "placed_count": len(state.placed_items),
            "utilization": round(packed_vol / bin_vol, 4),
            "recent_placements_xyz_whd": [
                list(p.position) + list(p.oriented_size) for p in state.placed_items[-4:]
            ],
        }
    probe = step.get("coverage_probe")
    if isinstance(probe, dict):
        compact_probe = {
            k: probe[k]
            for k in ("kind", "missed_legal_count", "checked_count", "at_budget")
            if k in probe
        }
        missed = probe.get("missed_examples") or probe.get("examples") or []
        if isinstance(missed, list) and missed:
            compact_probe["missed_example"] = missed[0]
        step["coverage_probe"] = compact_probe
    cands = step.get("candidate_examples")
    if isinstance(cands, list) and len(cands) > 2:
        step["candidate_examples"] = cands[:2]
    for rk in ("gae", "td_error", "mc_return", "value_before", "value_after", "chosen_q", "best_q"):
        if isinstance(step.get(rk), float):
            step[rk] = round(step[rk], 5)


def compact_feedback(full, limit):
    """Compress geometry/history cleanly within `limit` chars without losing aggregate diagnostic signals."""
    from jinja2.utils import htmlsafe_json_dumps

    data = deepcopy(full)
    model = data.get("critic", {})
    data["critic"] = {
        k: model[k]
        for k in (
            "kind", "samples", "cross_instance_rmse",
            "value_status", "effective_feedback_mode", "effective_step_selection",
        )
        if k in model
    }
    ids = {}
    for i, case in enumerate(data.get("cases", [])):
        ids[case.get("case_id", str(i))] = [s["step_index"] for s in case.get("steps", [])]
        for step in case.get("steps", []):
            _compact_step_dict(step)
    steps = [s for c in data.get("cases", []) for s in c.get("steps", [])]
    data["delivery"] = {
        "layout": "preserve_steps_v4_lean_anon",
        "selected_steps": ids,
        "sent_step_count": len(steps),
        "nonterminal_step_count": sum(not s.get("terminal", False) for s in steps),
        "steps_dropped": data.get("trace_sampling", {}).get("omitted_step_count", 0),
        "max_feedback_chars": limit,
    }
    context = data.get("search_context", {})
    children = context.get("previous_children", [])

    def size():
        return len(htmlsafe_json_dumps(data))

    # Stage 1: drop verbose recent box arrays inside state_summary if over budget
    if size() > limit:
        for case in data.get("cases", []):
            for step in case.get("steps", []):
                ss = step.get("state_summary")
                if isinstance(ss, dict):
                    ss.pop("recent_placements_xyz_whd", None)
    # Stage 2: drop candidate_examples if still over budget
    if size() > limit:
        for case in data.get("cases", []):
            for step in case.get("steps", []):
                step.pop("candidate_examples", None)
    # Stage 3: trim replay per-case rows (keeping mean_effects)
    if size() > limit:
        cr = context.get("controlled_replay")
        if isinstance(cr, dict) and isinstance(cr.get("cases"), list) and len(cr["cases"]) > 3:
            cr["cases"] = cr["cases"][:3]
    # Stage 4: pop oldest children & cross-branch memory
    memory = context.get("cross_branch_memory", [])
    while size() > limit and children:
        children.pop(0)
        context["children_omitted_for_budget"] = True
    while size() > limit and memory:
        memory.pop(0)
        context["memory_omitted_for_budget"] = True
    # Stage 5: discard ordinary traces first; grounded repair steps are indivisible.
    cases_list = data.get("cases", [])
    while size() > limit and len(cases_list) > 1:
        removable = next((i for i in range(len(cases_list)-1, -1, -1)
                          if not any(s.get("repair_witness_protected") for s in cases_list[i].get("steps", []))), None)
        if removable is None:
            break
        cases_list.pop(removable)
        data["delivery"]["cases_trimmed_for_budget"] = True
    if size() > limit:
        for case in cases_list:
            if len(case.get("steps", [])) > 1:
                protected = [s for s in case["steps"] if s.get("repair_witness_protected")]
                case["steps"] = protected or case["steps"][:1]
    if size() > limit:
        data["cases"] = [dict(c, steps=[s for s in c.get("steps", []) if s.get("repair_witness_protected")])
                         for c in cases_list if any(s.get("repair_witness_protected") for s in c.get("steps", []))]
        data["delivery"]["cases_trimmed_for_budget"] = True
    final_steps = [s for c in data.get("cases", []) for s in c.get("steps", [])]
    data["delivery"].update(
        selected_steps={c.get("case_id", str(i)): [s["step_index"] for s in c.get("steps", [])]
                        for i,c in enumerate(data.get("cases", []))},
        sent_step_count=len(final_steps), nonterminal_step_count=sum(not s.get("terminal", False) for s in final_steps),
        steps_dropped=data.get("trace_sampling", {}).get("omitted_step_count", 0)+len(steps)-len(final_steps))
    if size() > limit and any(s.get("repair_witness_protected") for s in final_steps):
        # Protected repair/recovery cards outrank optional per-case replay rows.
        # This fallback changes only payloads that would previously have failed.
        replay = context.get("controlled_replay") or {}
        replay_rows = replay.get("cases", [])
        while size() > limit and replay_rows:
            replay_rows.pop()
        if size() > limit:
            for label in ("relative_counterexamples", "ordinary_recovery"):
                for record in context.get(label, []):
                    # Verification already ran; full signatures stay in archived configs/traces.
                    for key in ("state_signature", "state_before", "packed_boxes_hash", "state_before_hash", "state_hash"):
                        record.pop(key, None)
        for cap in (12, 8, 4):
            if size() <= limit:
                break
            for label in ("relative_counterexamples", "ordinary_recovery"):
                for record in context.get(label, []):
                    geometry = (record.get("repair_context") or {}).get("state_geometry") or {}
                    boxes = geometry.get("placed_boxes", [])
                    if len(boxes) > cap:
                        actions = [record[k]["position"] for k in ("target_action", "reference_action") if record.get(k)]
                        if actions:
                            boxes = sorted(boxes, key=lambda b: min(sum(abs(b[i]-a[i]) for i in range(3)) for a in actions))
                        geometry["placed_boxes"] = boxes[:cap]
                        geometry["geometry_truncated"] = True
    if size() > limit and any(s.get("repair_witness_protected") for s in final_steps):
        raise ValueError("Protected repair evidence exceeds feedback budget; increase budget or reduce explicit witness geometry cap")
    return data


def render_diagnostic_card(feedback: dict) -> str:
    """Render compact feedback into a concise (~1.5-2.0 KB) human-readable diagnostic card for the LLM."""
    if not isinstance(feedback, dict):
        return str(feedback)
    lines: list[str] = []
    ev = feedback.get("evaluation_summary") or {}
    if ev:
        q = ev.get("quantiles_p10_p50_p90") or []
        q_str = f"[{q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}]" if len(q) == 3 else "N/A"
        lines.append(
            f"Performance (dev pool, n={ev.get('case_count')}): "
            f"Mean={ev.get('mean_objective')}, CVaR_10%={ev.get('cvar10')}, "
            f"Worst={ev.get('worst_objective')}, Std={ev.get('std_objective')}, "
            f"P10/P50/P90={q_str}, Valid={ev.get('valid_count')}/{ev.get('case_count')}"
        )
    sc = feedback.get("search_context") or {}
    if sc:
        recovery = sc.get("ordinary_recovery", [])
        if recovery:
            lines.append("Ordinary-instance recovery evidence: preserve the original action unless a general geometric condition justifies the change. "
                         "Episode loss is measured; the first action difference is diagnostic and not a causal repair guarantee.")
            for record in recovery:
                lines.append("  Recovery: " + json.dumps(record, separators=(",", ":")))
        groups = sc.get("refinement_groups")
        if groups:
            lines.append("Separate development groups vs original Stage-2 anchor: " + json.dumps(groups, separators=(",", ":")))
            if groups.get("preservation_mode") == "soft":
                lines.append("Ordinary-instance regression incurs the reported continuous soft penalty; there is no hard ordinary-base loss cutoff. "
                             "Trade challenge gains against this cost, preserve effective decisions, and satisfy the unchanged separate retention gate.")
            else:
                lines.append("Improve the extension/challenge instances while preserving ordinary base-instance performance. "
                             "A challenge gain cannot compensate for exceeding the base-mean loss tolerance.")
        for child in sc.get("previous_children", []):
            if child.get("refinement_groups"):
                lines.append("Previous edit group outcome " + str(child.get("node")) + ": " + json.dumps(child["refinement_groups"], separators=(",", ":")))
        cb = sc.get("candidate_budget") or {}
        lines.append(
            f"Search context: parent={sc.get('parent')} (depth={sc.get('parent_depth')}), "
            f"elite={sc.get('elite')}, editing={sc.get('module')}, "
            f"cap_hits={cb.get('cases_hitting_cap', 0)} (cap={cb.get('cap')}, mean_peak={cb.get('mean_peak_raw_candidates')})"
        )
        inv_rate = cb.get("invalid_or_dup_rate")
        if isinstance(inv_rate, (int, float)) and (sc.get("module") == "generator" or inv_rate >= 0.15):
            top_r = cb.get("top_invalid_reasons") or {}
            top_s = ", ".join(f"{k}:{v*100:.1f}%" for k, v in top_r.items()) or "none"
            lines.append(
                f"Candidate slot efficiency: legal={cb.get('mean_legal_per_step')}/{cb.get('mean_raw_per_step')} per step "
                f"(wasted_invalid_or_dup={inv_rate*100:.1f}%, top_waste={top_s})"
            )
        cr = sc.get("controlled_replay")
        if isinstance(cr, dict):
            me = cr.get("mean_effects") or {}
            lines.append(
                f"Controlled counterfactual replay (donor={cr.get('donor')}): "
                f"G_effect={me.get('effect_generator_given_base_scorer')}, "
                f"S_effect={me.get('effect_scorer_given_base_generator')}, "
                f"interaction={me.get('interaction')}, "
                f"high_epistasis={me.get('high_epistasis')}, "
                f"recommended_role={cr.get('selected_role')}"
            )
        prev = sc.get("previous_children") or []
        if prev:
            p_parts = []
            for ch in prev[-2:]:
                vs = (ch.get("summary") or {}).get("vs_reference") or {}
                md = vs.get("mean_delta")
                md_s = f"{md:+.5f}" if isinstance(md, (int, float)) else "N/A"
                p_parts.append(f"{ch.get('node')}({ch.get('outcome')}, rew={ch.get('reward')}, delta={md_s})")
            lines.append("Recent children of parent: " + "; ".join(p_parts))
        mem = sc.get("cross_branch_memory") or []
        if mem:
            m_parts = []
            for m in mem[:2]:
                m_parts.append(
                    f"{m.get('node')}(rew={m.get('reward')}, delta={m.get('mean_delta_vs_parent')}, "
                    f"+{m.get('improved_cases')}/-{m.get('regressed_cases')})"
                )
            lines.append("Cross-branch memory: " + "; ".join(m_parts))
        ce_list = sc.get("relative_counterexamples") or []
        if ce_list:
            ranked_ce = sorted(
                ce_list,
                key=lambda e: (bool(e.get("state_aligned")), float(e.get("relative_objective_gap") or 0.0)),
                reverse=True,
            )[:4]
            lines.append(f"Behavioral-regret counterexamples ({len(ce_list)} total, top {len(ranked_ce)}):")
            for ce in ranked_ce:
                cid = ce.get("case_id", "case")
                gap = ce.get("relative_objective_gap")
                gap_s = f"{gap:+.4f}" if isinstance(gap, (int, float)) else "N/A"
                pg = ce.get("single_action_probe_gain")
                pg_s = f", 1-step_probe_gain={pg:+.4f}" if isinstance(pg, (int, float)) else ""
                if ce.get("state_aligned"):
                    t_act = ce.get("target_action") or {}
                    r_act = ce.get("reference_action") or {}
                    lines.append(
                        f"  [{cid}] signal={ce.get('signal')}, gap={gap_s}{pg_s}, "
                        f"step={ce.get('step_index')}, item={ce.get('current_item')}, "
                        f"offered_by_G={ce.get('reference_action_offered_by_target')}, "
                        f"chosen={t_act.get('position')}/{t_act.get('oriented_size')} vs "
                        f"better={r_act.get('position')}/{r_act.get('oriented_size')}"
                    )
                    if ce.get("repair_context"):
                        lines.append("    VERIFIED repair state and action-feature differences (reference minus chosen): " +
                                     json.dumps(ce["repair_context"], separators=(",", ":")))
                else:
                    lines.append(
                        f"  [{cid}] gap={gap_s}{pg_s} (trajectory already diverged from baseline state)"
                    )
    cases = feedback.get("cases") or []
    if cases:
        lines.append(f"Selected key diagnostic steps ({len(cases)} representative/hard cases):")
        for case in cases[:3]:
            cid = case.get("case_id", "case")
            cm = case.get("metrics") or {}
            c_obj = cm.get("objective")
            c_pl = cm.get("placed_count")
            c_tot = cm.get("total_count")
            c_term = cm.get("termination_reason", "")
            lines.append(f"  [{cid}] final_util={c_obj}, placed={c_pl}/{c_tot}, end={c_term}")
            for st in (case.get("steps") or [])[:2]:
                ss = st.get("state_summary") or {}
                item = st.get("item") or {}
                cc = st.get("candidate_counts") or {}
                cp = st.get("coverage_probe") or {}
                sel = st.get("selected") or {}
                credit = st.get("gae") if st.get("gae") is not None else st.get("td_error")
                cred_s = f"{credit:+.4f}" if isinstance(credit, (int, float)) else "N/A"
                tag = "TERMINAL" if st.get("terminal") else "key_step"
                line = (
                    f"    - step {st.get('step_index')} ({tag}): "
                    f"util={ss.get('utilization')}, h={ss.get('current_height')}, item={item.get('size')}, "
                    f"credit={cred_s}, legal={cc.get('legal')}/{cc.get('raw')}, "
                    f"missed_G={cp.get('missed_legal_count', 0)}"
                )
                if sel:
                    line += f", chosen={sel.get('position')}/{sel.get('oriented_size')}"
                if st.get("diagnosis"):
                    line += f", diag={st.get('diagnosis')}"
                lines.append(line)
                ex = st.get("candidate_examples") or []
                if ex:
                    top_ex = ex[0]
                    cand_d = top_ex.get("candidate") if isinstance(top_ex.get("candidate"), dict) else top_ex
                    pos = cand_d.get("position")
                    osz = cand_d.get("oriented_size")
                    sc_v = top_ex.get("score")
                    q_v = top_ex.get("estimated_q", top_ex.get("q_value", top_ex.get("q")))
                    parts = []
                    if pos is not None:
                        parts.append(f"pos={pos}/{osz}")
                    if isinstance(sc_v, (int, float)):
                        parts.append(f"score={sc_v:.4f}")
                    if isinstance(q_v, (int, float)):
                        parts.append(f"est_q={q_v:.4f}")
                    if parts:
                        lines.append("      alt_candidate: " + ", ".join(parts))
    return "\n".join(lines)
