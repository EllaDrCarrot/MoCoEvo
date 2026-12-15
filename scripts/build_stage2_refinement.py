"""Build equal-budget Stage-2 refinement arms (Stratified-Ref, Hard-Mining, MoCoEvo-VCR).

All arms share the same Stage-1 warm-start policy, stratified base development subset
(48 instances), total pool size (48 + K), disjoint 144-instance retention gate, and
30-iteration search budget.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from instance_side.handoff import _stratified_sample_cases


ROLES = ("generator", "scorer")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_m4_counterexamples(instance_runs: list[Path], max_adv: int) -> list[dict]:
    """Collect deduplicated strict-robust accepted counterexamples from one or more M4 runs."""
    collected: list[dict] = []
    seen_keys: set[str] = set()
    for run_dir in instance_runs:
        run_dir = run_dir.resolve()
        summary = _load_json(run_dir / "summary.json")
        if summary.get("status") != "completed":
            raise ValueError(f"Instance run not completed: {run_dir}")
        archive = _load_json(run_dir / "instance_archive.json")
        probe_path = run_dir / "repair_probes.json"
        probes = (
            {row["id"]: row for row in _load_json(probe_path)["records"]}
            if probe_path.is_file()
            else {}
        )
        for entry in archive.get("instances", []):
            if entry.get("status") != "accepted" or entry.get("counterexample") is None:
                continue
            key = entry.get("key") or f"{run_dir.name}:{entry['id']}"
            if key in seen_keys:
                continue
            export_path = (run_dir / "export" / f"{entry['id']}.json").resolve()
            if not export_path.is_file():
                continue
            seen_keys.add(key)
            rec_probe = probes.get(entry["id"])
            if rec_probe is not None:
                probe_gain = rec_probe.get("gain")
                probe_witness = rec_probe.get("local_repair_witness")
            else:
                inline = entry.get("repair_probe") or {}
                probe_gain = inline.get("gain")
                probe_witness = bool(inline.get("valid") and probe_gain is not None and probe_gain >= 0.01)
            raw_inst = _load_json(export_path)
            inst_id = str(raw_inst.get("instance_id") or entry["id"])
            msv = entry.get("multi_suffix_verify") or {}
            suffix_deltas = msv.get("suffix_deltas") or []
            resamp_pos = sum(1 for v in suffix_deltas[1:] if isinstance(v, (int, float)) and v > 1e-6)
            resamp_neg = sum(1 for v in suffix_deltas[1:] if isinstance(v, (int, float)) and v < -1e-6)
            # Exclude single-suffix flukes that have zero positive resampled suffixes and a negative flip.
            if suffix_deltas and resamp_pos == 0 and resamp_neg > 0:
                continue
            msv_delta_mean = float(msv.get("delta_mean") or 0.0)
            collected.append({
                "source_run": run_dir.name,
                "archive_id": entry["id"],
                "instance_id": inst_id,
                "export_path": str(export_path),
                "gap": float(entry.get("gap") or 0.0),
                "quality": float(entry.get("quality") or 0.0),
                "target_cluster": entry.get("target_cluster"),
                "counterexample": entry["counterexample"],
                "probe_gain": probe_gain,
                "probe_witness": probe_witness,
                "msv_resamp_pos": resamp_pos,
                "msv_delta_mean": msv_delta_mean,
            })
    # Rank by verified multi-suffix consistency first, then quality and gap
    collected.sort(
        key=lambda x: (x["msv_resamp_pos"] >= 1, x["msv_delta_mean"], x["quality"], x["gap"]),
        reverse=True,
    )
    return collected[:max_adv]


def _copy_initial_archive(stage1_run: Path, initial_root: Path, node_names: list[str]) -> int:
    """Copy exact V5 Stage 1 Pareto archive nodes as initial roots for a Stage 2 arm."""
    primary = stage1_run / "nodes" / node_names[0] / "programs"
    if not all((primary / f"{r}.py").is_file() for r in ROLES):
        primary = stage1_run / "programs"
    prog_root = initial_root / "programs"
    prog_root.mkdir(parents=True, exist_ok=True)
    for r in ROLES:
        copy2(primary / f"{r}.py", prog_root / f"{r}.py")

    root0 = initial_root / "nodes" / "000_initial" / "programs"
    root0.mkdir(parents=True, exist_ok=True)
    for r in ROLES:
        copy2(primary / f"{r}.py", root0 / f"{r}.py")

    seen_sigs = {tuple((primary / f"{r}.py").read_bytes() for r in ROLES)}
    extra_idx = 2
    for nname in node_names[1:]:
        ndir = stage1_run / "nodes" / nname / "programs"
        if not all((ndir / f"{r}.py").is_file() for r in ROLES):
            continue
        sig = tuple((ndir / f"{r}.py").read_bytes() for r in ROLES)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        out_dir = initial_root / "nodes" / f"initial_{extra_idx:03d}" / "programs"
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in ROLES:
            copy2(ndir / f"{r}.py", out_dir / f"{r}.py")
        extra_idx += 1
    return extra_idx - 1


def _build_arm(
    arm_dir: Path,
    template: dict,
    template_dir: Path,
    stage1_run: Path,
    archive_nodes: list[str],
    dev_cases: list[str],
    retention_cases: list[str],
    *,
    iterations: int,
    seed: int,
    retention_max_mean_drop: float,
    retention_max_cluster_drop: float,
    max_cmaes_calls: int,
    challenge_evidence: dict | None = None,
) -> dict:
    arm_dir.mkdir(parents=True, exist_ok=True)
    initial_root = arm_dir / "initial"
    n_init = _copy_initial_archive(stage1_run, initial_root, archive_nodes)

    cfg = json.loads(json.dumps(template))
    cfg["base_config"] = str((template_dir / cfg["base_config"]).resolve())
    cfg["development_cases"] = dev_cases
    cfg["retention_cases"] = retention_cases
    cfg["search"]["iterations"] = int(iterations)
    cfg["search"]["seed"] = int(seed)
    cfg["search"]["initial_combinations"] = n_init
    cfg["search"]["retention_max_mean_drop"] = float(retention_max_mean_drop)
    cfg["search"]["retention_max_cluster_drop"] = float(retention_max_cluster_drop)
    if "v4c" in cfg and "bilevel_cmaes" in cfg["v4c"]:
        cfg["v4c"]["bilevel_cmaes"]["max_cmaes_calls"] = int(max_cmaes_calls)
        cfg["v4c"]["bilevel_cmaes"]["proxy_cases"] = min(20, max(12, len(dev_cases) // 3))
        cfg["v4c"]["bilevel_cmaes"]["val_cases"] = min(20, max(12, len(dev_cases) // 3))
    if challenge_evidence:
        cfg["challenge_evidence"] = challenge_evidence
    else:
        cfg.pop("challenge_evidence", None)

    cfg_path = arm_dir / "search_batch.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "arm_dir": str(arm_dir),
        "initial_run": str(initial_root),
        "initial_combinations": n_init,
        "search_config": str(cfg_path),
        "dev_cases_count": len(dev_cases),
        "retention_cases_count": len(retention_cases),
        "challenge_evidence_count": len(challenge_evidence or {}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-run", required=True)
    parser.add_argument("--instance-runs", nargs="+", required=True)
    parser.add_argument("--base-search-config", default="configs/stage1_search.json")
    parser.add_argument(
        "--retention-manifest",
        default="data/splits/disjoint_800/development/retention_manifest.json",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-case-limit", type=int, default=48)
    parser.add_argument("--max-adv", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--retention-max-mean-drop", type=float, default=0.002)
    parser.add_argument("--retention-max-cluster-drop", type=float, default=0.03)
    parser.add_argument("--max-cmaes-calls", type=int, default=6)
    parser.add_argument("--archive-nodes", nargs="+", default=None)
    args = parser.parse_args()

    stage1_run = Path(args.stage1_run).resolve()
    template_path = Path(args.base_search_config).resolve()
    template = _load_json(template_path)
    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Collect verified M4 counterexamples (deduplicated across runs)
    m4_items = _collect_m4_counterexamples([Path(p) for p in args.instance_runs], max_adv=args.max_adv)
    if not m4_items:
        raise RuntimeError("No accepted strict-robust M4 counterexamples found!")
    k_adv = len(m4_items)

    # 2. Load disjoint retention144
    ret_manifest = Path(args.retention_manifest).resolve()
    ret_data = _load_json(ret_manifest)
    retention_cases = [str((ret_manifest.parent / name).resolve()) for name in ret_data["cases"]]

    # 3. Partition disjoint dev96 into shared base_48 and remaining_48
    dev96 = [str((template_path.parent / p).resolve()) for p in template["development_cases"]]
    base_48 = _stratified_sample_cases(dev96, args.base_case_limit, seed=2026)
    base_set = set(base_48)
    remaining = [p for p in dev96 if p not in base_set]
    if len(remaining) < k_adv:
        raise RuntimeError(f"Not enough remaining dev96 cases ({len(remaining)}) to match K={k_adv}")

    # 4. S2-Base extra K: stratified sample from remaining dev96
    extra_base_k = _stratified_sample_cases(remaining, k_adv, seed=2027)

    # 5. S2-Hard extra K: K lowest-objective cases in remaining dev96 for V5 Stage 1 elite (024_scorer)
    s1_summary = _load_json(stage1_run / "summary.json")
    elite_name = s1_summary["elite"]
    elite_pool = _load_json(stage1_run / "nodes" / elite_name / "pool.json")["cases"]
    obj_by_iid = {str(c["instance_id"]): float(c["objective"]) for c in elite_pool}

    rem_scored = []
    for p in remaining:
        iid = str(_load_json(Path(p)).get("instance_id", Path(p).stem))
        rem_scored.append((obj_by_iid.get(iid, 1.0), p, iid))
    rem_scored.sort(key=lambda x: x[0])
    extra_hard_k = [p for _, p, _ in rem_scored[:k_adv]]

    # 6. S2-M4 extra K + challenge_evidence (copy exports locally so instance_id matches cleanly)
    m4_export_dir = out_root / "S2-M4" / "adv_instances"
    m4_export_dir.mkdir(parents=True, exist_ok=True)
    extra_m4_k = []
    challenge_evidence = {}
    for idx, item in enumerate(m4_items):
        raw = _load_json(Path(item["export_path"]))
        unique_iid = f"m4_{idx:02d}_{item['source_run'][-8:]}_{item['archive_id']}"
        raw["instance_id"] = unique_iid
        dst = (m4_export_dir / f"{unique_iid}.json").resolve()
        dst.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        extra_m4_k.append(str(dst))
        ce = item["counterexample"]
        challenge_evidence[unique_iid] = {
            "signal": ce["signal"],
            "step_index": ce["step_index"],
            "state_before_hash": ce.get("state_before_hash"),
            "packed_count": ce.get("packed_count"),
            "current_item": ce.get("current_item"),
            "target_action": ce["target_action"],
            "reference_action": ce["reference_action"],
            "reference_action_offered_by_target": ce["reference_action_offered_by_target"],
            "relative_objective_gap": item["gap"],
            "single_action_probe_gain": item["probe_gain"],
            "single_action_repair_witness": item["probe_witness"],
        }

    # 7. Stage 1 Pareto archive nodes for all arms
    archive_nodes = (
        list(args.archive_nodes)
        if args.archive_nodes
        else [elite_name, "039_generator", "023_scorer", "018_scorer"]
    )
    if archive_nodes[0] != elite_name:
        archive_nodes = [elite_name] + [n for n in archive_nodes if n != elite_name]

    arms = {}
    arms["S2-Base"] = _build_arm(
        out_root / "S2-Base", template, template_path.parent, stage1_run, archive_nodes,
        base_48 + extra_base_k, retention_cases,
        iterations=args.iterations, seed=args.seed,
        retention_max_mean_drop=args.retention_max_mean_drop,
        retention_max_cluster_drop=args.retention_max_cluster_drop,
        max_cmaes_calls=args.max_cmaes_calls,
    )
    arms["S2-Hard"] = _build_arm(
        out_root / "S2-Hard", template, template_path.parent, stage1_run, archive_nodes,
        base_48 + extra_hard_k, retention_cases,
        iterations=args.iterations, seed=args.seed,
        retention_max_mean_drop=args.retention_max_mean_drop,
        retention_max_cluster_drop=args.retention_max_cluster_drop,
        max_cmaes_calls=args.max_cmaes_calls,
    )
    arms["S2-M4"] = _build_arm(
        out_root / "S2-M4", template, template_path.parent, stage1_run, archive_nodes,
        base_48 + extra_m4_k, retention_cases,
        iterations=args.iterations, seed=args.seed,
        retention_max_mean_drop=args.retention_max_mean_drop,
        retention_max_cluster_drop=args.retention_max_cluster_drop,
        max_cmaes_calls=args.max_cmaes_calls,
        challenge_evidence=challenge_evidence,
    )

    manifest = {
        "stage1_run": str(stage1_run),
        "stage1_elite": elite_name,
        "archive_nodes": archive_nodes,
        "base_cases_count": len(base_48),
        "k_extra": k_adv,
        "total_dev_cases_per_arm": len(base_48) + k_adv,
        "retention_cases_count": len(retention_cases),
        "iterations_per_arm": args.iterations,
        "m4_counterexamples": [
            {
                "source_run": m["source_run"],
                "archive_id": m["archive_id"],
                "gap": m["gap"],
                "probe_gain": m["probe_gain"],
                "cluster": m["target_cluster"],
                "signal": m["counterexample"]["signal"],
            }
            for m in m4_items
        ],
        "hard_extra_objectives": [{"iid": iid, "obj": round(obj, 4)} for obj, _, iid in rem_scored[:k_adv]],
        "arms": arms,
    }
    (out_root / "a5_ablation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared 3-way Stage 2 A5 ablation at: {out_root}")
    print(f"Pool size per arm: {len(base_48)} base + {k_adv} extra = {len(base_48) + k_adv} dev cases | retention={len(retention_cases)}")
    print(f"M4 counterexamples: {k_adv} (gaps={[round(m['gap'], 3) for m in m4_items]})")
    print(f"Hard extra objectives: {[round(obj, 3) for obj, _, _ in rem_scored[:k_adv]]}")


if __name__ == "__main__":
    main()
