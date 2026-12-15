"""Prepare both directions of the algorithm–instance batch handoff."""
import json
from pathlib import Path
from shutil import copy2
from llm_ahd_3dbpp.metrics import DEFAULT_HEIGHT_PENALTY, objective_spec


def require_same_objective(instance_config, search_config):
    instance_penalty = instance_config.get("height_penalty", DEFAULT_HEIGHT_PENALTY)
    search_penalty = search_config.get("critic", {}).get("height_penalty", DEFAULT_HEIGHT_PENALTY)
    objective_spec(instance_penalty)
    objective_spec(search_penalty)
    if instance_penalty != search_penalty:
        raise ValueError("Metric mismatch between instance and algorithm rounds: "
                         f"height_penalty={instance_penalty} versus {search_penalty}. "
                         "Re-evaluate instance evidence under the intended metric before handoff.")


import random


def _stratified_sample_cases(case_paths, limit, seed=2026):
    if limit is None or limit >= len(case_paths):
        return list(case_paths)
    if limit <= 0:
        return []
    buckets = {}
    clustered = False
    if len(case_paths) >= 4:
        try:
            from .style_profiler import auto_cluster_standardized, summarize_packing_instance
            vecs = []
            for p in case_paths:
                raw = json.loads(Path(p).read_text(encoding="utf-8"))
                if "bin_size" not in raw or "items" not in raw:
                    raise KeyError("missing geometry")
                vecs.append(summarize_packing_instance({
                    "bin_size": [int(x) for x in raw["bin_size"]],
                    "items": [{"size": [int(v) for v in it["size"]]} for it in raw["items"]],
                }))
            labels, _ = auto_cluster_standardized(vecs, k_min=2, k_max=8, seed=seed)
            for p, lb in zip(case_paths, labels):
                buckets.setdefault(f"cluster_{lb}", []).append(p)
            clustered = True
        except Exception:
            buckets = {}
    if not clustered:
        for p in case_paths:
            fam = None
            try:
                raw = json.loads(Path(p).read_text(encoding="utf-8"))
                if isinstance(raw.get("family"), str) and raw["family"].strip():
                    fam = raw["family"].strip()
            except Exception:
                fam = None
            if not fam:
                name = Path(p).name
                fam = next((f for f in ("cut_1", "cut_2", "pct_discrete", "rs") if f"-{f}-" in name), "other")
            buckets.setdefault(fam, []).append(p)
    rng = random.Random(seed)
    for paths in buckets.values():
        rng.shuffle(paths)
    out = []
    keys = sorted(buckets)
    idx = 0
    while len(out) < limit and any(buckets.values()):
        fam = keys[idx % len(keys)]
        if buckets[fam]:
            out.append(buckets[fam].pop(0))
        idx += 1
    return out


def prepare_batch(instance_run, base_search_config, output, *, max_cases=None,
                  dependency_weight=0.0, retention_manifest=None,
                  retention_max_mean_drop=0.0, retention_max_cluster_drop=None,
                  mix_base_cases=False, base_case_limit=None, base_case_ratio=None,
                  mix_seed=2026):
    """冻结本批对抗实例与旧算法，生成下一次算法侧搜索配置。

    仅传递已验证实例和可观察的同状态行为差异；参考算法源码及离线
    可行布局不进入算法提示词。历史实例只用于精英保留门控。
    支持将对抗实例与基础开发集混池训练（mix_base_cases=True），并支持按固定比例
    （base_case_ratio）切分训练基底与互补防遗忘保留集，兼容多初始组合。
    """
    if base_case_ratio is not None:
        base_case_ratio = float(base_case_ratio)
        if not (0.0 < base_case_ratio <= 1.0):
            raise ValueError(f"base_case_ratio must be in (0, 1], got {base_case_ratio}")
    source = Path(instance_run).resolve()
    destination = Path(output).resolve()
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    archive = json.loads((source / "instance_archive.json").read_text(encoding="utf-8"))
    metadata = json.loads((source / "algorithm_archive.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed" or not archive["instances"]:
        raise ValueError("Require a completed instance run with accepted cases")
    accepted = archive["instances"][:max_cases] if max_cases is not None else archive["instances"]
    if not accepted or any(entry["status"] != "accepted" or entry.get("counterexample") is None
                           for entry in accepted):
        raise ValueError("Batch contains an unverified or non-counterexample instance")
    cases = [(source / "export" / f"{entry['id']}.json").resolve() for entry in accepted]
    if any(not case.is_file() for case in cases):
        raise FileNotFoundError("An archived instance export is missing")
    target = metadata["target"]
    original = source / "algorithms" / target
    template = Path(base_search_config).resolve()
    config = json.loads(template.read_text(encoding="utf-8"))
    source_config = source / "config.effective.json"
    require_same_objective(json.loads(source_config.read_text(encoding="utf-8"))
                           if source_config.is_file() else {}, config)
    destination.mkdir(parents=True, exist_ok=True)
    initial_root = destination / "initial"
    initial = initial_root / "programs"
    initial.mkdir(parents=True, exist_ok=True)
    target_sig = tuple((original / f"{role}.py").read_bytes() for role in ("generator", "scorer"))
    for role in ("generator", "scorer"):
        copy2(original / f"{role}.py", initial / f"{role}.py")
    requested_initials = int(config.get("search", {}).get("initial_combinations", 1))
    if requested_initials > 1:
        seen_sigs = {target_sig}
        extra_idx = 2
        for spec in metadata.get("solvers", []):
            if extra_idx > requested_initials:
                break
            sname = spec.get("name")
            if not sname or sname == target:
                continue
            sdir = source / "algorithms" / sname
            if not all((sdir / f"{role}.py").is_file() for role in ("generator", "scorer")):
                continue
            sig = tuple((sdir / f"{role}.py").read_bytes() for role in ("generator", "scorer"))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            node_dir = initial_root / "nodes" / f"initial_{extra_idx:03d}" / "programs"
            node_dir.mkdir(parents=True, exist_ok=True)
            for role in ("generator", "scorer"):
                copy2(sdir / f"{role}.py", node_dir / f"{role}.py")
            extra_idx += 1
        if extra_idx > 2:
            root0_dir = initial_root / "nodes" / "000_initial" / "programs"
            root0_dir.mkdir(parents=True, exist_ok=True)
            for role in ("generator", "scorer"):
                copy2(original / f"{role}.py", root0_dir / f"{role}.py")
        config.setdefault("search", {})["initial_combinations"] = extra_idx - 1
    config["base_config"] = str((template.parent / config["base_config"]).resolve())
    retention = []
    if retention_manifest is not None:
        historical = Path(retention_manifest).resolve()
        listed = json.loads(historical.read_text(encoding="utf-8"))
        if listed.get("split") != "dev" or not listed.get("cases"):
            raise ValueError("Retention manifest requires nonempty dev cases")
        retention = [str((historical.parent / name).resolve()) for name in listed["cases"]]
        if (len(set(retention)) != len(retention) or
                any(not Path(path).is_file() for path in retention)):
            raise ValueError("Retention cases must be distinct existing files")
        config["retention_cases"] = retention
        config["search"]["retention_max_mean_drop"] = retention_max_mean_drop
        if retention_max_cluster_drop is not None:
            config["search"]["retention_max_cluster_drop"] = retention_max_cluster_drop
    retention_set = set(retention)
    adv_paths = [str(path) for path in cases]
    base_paths = []
    auto_retention_manifest = None
    if mix_base_cases and config.get("development_cases"):
        resolved_base = [str((template.parent / p).resolve()) for p in config["development_cases"]]
        resolved_base = [p for p in resolved_base if p not in retention_set and p not in set(adv_paths)]
        if base_case_ratio is not None:
            ratio_count = max(1, round(len(resolved_base) * base_case_ratio)) if resolved_base else 0
            if retention_manifest is None and base_case_ratio < 1.0 and len(resolved_base) >= 2:
                ratio_count = min(ratio_count, len(resolved_base) - 1)
            target_count = min(ratio_count, base_case_limit) if base_case_limit is not None else ratio_count
            base_paths = _stratified_sample_cases(resolved_base, target_count, seed=mix_seed)
            if retention_manifest is None and base_case_ratio < 1.0:
                base_set = set(base_paths)
                auto_retention = [p for p in resolved_base if p not in base_set]
                if auto_retention:
                    retention = auto_retention
                    config["retention_cases"] = retention
                    config["search"]["retention_max_mean_drop"] = retention_max_mean_drop
                    if retention_max_cluster_drop is not None:
                        config["search"]["retention_max_cluster_drop"] = retention_max_cluster_drop
                    auto_retention_manifest = destination / "auto_retention_manifest.json"
                    auto_retention_manifest.write_text(
                        json.dumps({
                            "schema_version": "1.0",
                            "split": "dev",
                            "purpose": "auto_complementary_retention",
                            "base_case_ratio": base_case_ratio,
                            "base_case_limit": base_case_limit,
                            "mix_seed": mix_seed,
                            "count": len(retention),
                            "cases": retention,
                        }, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
        else:
            base_paths = _stratified_sample_cases(resolved_base, base_case_limit, seed=mix_seed)
    config["development_cases"] = base_paths + adv_paths
    config["search"]["dependency_weight"] = dependency_weight
    # Only observed, same-state behavior evidence enters the algorithm prompt.
    # The reference solver's source code and witness layout remain private to evaluation.
    probe_path = source / "repair_probes.json"
    probes = ({row["id"]: row for row in json.loads(probe_path.read_text(encoding="utf-8"))["records"]}
              if probe_path.is_file() else {})
    def probe_status(entry):
        recorded = probes.get(entry["id"])
        if recorded is not None:
            return recorded["gain"], recorded["local_repair_witness"]
        inline = entry.get("repair_probe")
        if inline is not None:
            gain = inline.get("gain")
            return gain, bool(inline["valid"] and gain is not None and gain >= .01)
        return None, None
    probe_values = {entry["id"]: probe_status(entry) for entry in accepted}
    config["challenge_evidence"] = {
        entry["id"]: {"signal": entry["counterexample"]["signal"],
                      "step_index": entry["counterexample"]["step_index"],
                      "state_before_hash": entry["counterexample"].get("state_before_hash"),
                      "packed_count": entry["counterexample"].get("packed_count"),
                      "current_item": entry["counterexample"].get("current_item"),
                      "target_action": entry["counterexample"]["target_action"],
                      "reference_action": entry["counterexample"]["reference_action"],
                      "reference_action_offered_by_target":
                          entry["counterexample"]["reference_action_offered_by_target"],
                      "relative_objective_gap": entry["gap"],
                      "single_action_probe_gain": probe_values[entry["id"]][0],
                      "single_action_repair_witness": probe_values[entry["id"]][1]}
        for entry in accepted}
    (destination / "search_batch.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"instance_run": str(source), "target": target, "accepted_ids": [a["id"] for a in accepted],
                "instance_paths": [str(p) for p in cases], "base_cases": len(base_paths),
                "base_case_ratio": base_case_ratio,
                "base_case_limit": base_case_limit,
                "total_development_cases": len(config["development_cases"]),
                "initial_run": str(initial_root), "initial_programs": str(initial),
                "retention_manifest": (
                    str(Path(retention_manifest).resolve()) if retention_manifest
                    else (str(auto_retention_manifest) if auto_retention_manifest else None)
                ),
                "retention_cases": len(retention),
                "search_config": str(destination / "search_batch.json"),
                "status": "prepared; algorithm and instance histories remain separately archived"}
    (destination / "handoff_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


ROLES = ("generator", "scorer")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _matches_any_initial_root(old_programs, nodes_dir):
    if not nodes_dir.is_dir():
        return False
    expected = tuple((old_programs / f"{role}.py").read_bytes() for role in ROLES)
    candidates = [nodes_dir / "000_initial"] + sorted(nodes_dir.glob("initial_*"))
    for node in candidates:
        prog_dir = node / "programs"
        if all((prog_dir / f"{role}.py").is_file() for role in ROLES):
            actual = tuple((prog_dir / f"{role}.py").read_bytes() for role in ROLES)
            if actual == expected:
                return True
    return False


def prepare_next_round(instance_run, algorithm_run, output, *, seed=None,
                       batches=2, batch_size=6, mode="adversarial"):
    """冻结更新后的精英算法，并准备下一批实例侧对抗生成。

    先核对算法搜索确实包含旧目标算法起点并使用了该批对抗实例（支持纯对抗池与混池）；
    随后把旧目标和历史参考算法一起保留为对照。这里只准备交接，不声称持续改进。
    """
    source, search, destination = (Path(p).resolve() for p in
                                   (instance_run, algorithm_run, output))
    prior = _read(source / "summary.json")
    after = _read(search / "summary.json")
    if prior["status"] != "completed" or after["status"] != "completed":
        raise ValueError("Both source instance round and algorithm search must be completed")
    if mode not in ("random", "unconditioned", "adversarial"):
        raise ValueError("Unknown instance generation mode")
    if any(type(x) is not int or x < 1 for x in (batches, batch_size)):
        raise ValueError("batches and batch_size must be positive integers")
    archive = _read(source / "instance_archive.json")["instances"]
    if not archive:
        raise ValueError("Prior instance round has no accepted archive")
    previous_target = _read(source / "algorithm_archive.json")["target"]
    old_programs = source / "algorithms" / previous_target
    if not _matches_any_initial_root(old_programs, search / "nodes"):
        raise ValueError("Algorithm search did not start from the prior target")
    search_options = _read(search / "search.config.json")
    exported = {(source / "export" / f"{entry['id']}.json").resolve() for entry in archive}
    development = {Path(path).resolve() for path in search_options["development_cases"]}
    overlap = development & exported
    if not development or not overlap:
        raise ValueError("Algorithm search did not use instances from this instance archive")
    config = _read(source / "config.effective.json")
    require_same_objective(config, search_options)
    task = _read(source / "task.effective.json")
    # The effective task snapshot contains a derived generator.allow_rotations;
    # load_config derives that field again, so save a replayable raw form.
    replay_task = json.loads(json.dumps(task))
    replay_task.get("generator", {}).pop("allow_rotations", None)
    destination.mkdir(parents=True, exist_ok=True)
    task_path = destination / "task.replay.json"
    task_path.write_text(json.dumps(replay_task, ensure_ascii=False, indent=2), encoding="utf-8")
    config.update(task_config=str(task_path),
                  llm_config=task["provider"]["config_file"],
                  runs_dir=str(source.parent.resolve()), mode=mode,
                  seed=config["seed"] + 1 if seed is None else seed,
                  batches=batches, batch_size=batch_size,
                  target="updated_solver", feedback_mode="repair_compact",
                  repair_probe={"enabled": True, "require_gain": True, "min_gain": .01})
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    solvers = []
    seen_programs = set()
    used_names = set()

    def add_solver(name, programs):
        signature = tuple((programs / f"{role}.py").read_bytes() for role in ROLES)
        if signature in seen_programs:
            return
        unique_name = name
        suffix = 2
        while unique_name in used_names:
            unique_name = f"{name}_{suffix}"
            suffix += 1
        solvers.append({"name": unique_name, **{
            role: str((programs / f"{role}.py").resolve()) for role in ROLES}})
        seen_programs.add(signature)
        used_names.add(unique_name)

    add_solver("updated_solver", search / "programs")
    add_solver("previous_solver", old_programs)
    for old in _read(source / "algorithm_archive.json")["solvers"]:
        if old["name"] == previous_target:
            continue
        name = old["name"]
        if name in ("updated_solver", "previous_solver"):
            name = f"historical_{name}"
        add_solver(name, source / "algorithms" / old["name"])
    config["solvers"] = solvers
    config["prior_round"] = {"instance_run": str(source), "algorithm_run": str(search),
                             "prior_archive_ids": [entry["id"] for entry in archive],
                             "algorithm_elite": after["elite"]}
    config_path = destination / "next_instance_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    historical = {"schema_version": "1.0", "split": "dev",
                  "cases": [str(source / "export" / f"{entry['id']}.json") for entry in archive],
                  "metadata": [{"name": f"{entry['id']}.json", "family": "historical_adversarial"}
                               for entry in archive]}
    (destination / "historical_instances.json").write_text(
        json.dumps(historical, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"status": "prepared", "config": str(config_path),
                "historical_manifest": str(destination / "historical_instances.json"),
                "prior_instance_run": str(source), "algorithm_run": str(search),
                "previous_target": previous_target, "new_target": "updated_solver",
                "development_cases_used": len(development),
                "adversarial_cases_used": len(overlap),
                "historical_cases": len(archive)}
    (destination / "transition_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
