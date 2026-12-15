"""Evaluate a frozen (generator, scorer) policy offline with zero LLM calls."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_ahd_3dbpp.artifacts import RunStore
from llm_ahd_3dbpp.config import load_config, load_instance, read_json
from llm_ahd_3dbpp.evaluation import evaluate_pool
from llm_ahd_3dbpp.execution.ast_policy import check_source
from llm_ahd_3dbpp.metrics import DEFAULT_HEIGHT_PENALTY, objective_spec


def load_manifest_cases(manifest_path: str | Path, expected_split: str | None = None):
    """Load all benchmark instances declared in a split manifest."""
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    split = manifest.get("split", expected_split)
    if split not in ("dev", "eval") or (expected_split is not None and split != expected_split):
        raise ValueError(f"Unexpected manifest split {split!r} in {path}")
    paths = []
    for entry in manifest["cases"]:
        name = entry if isinstance(entry, str) else f"{entry['name']}.json"
        paths.append((path.parent / name).resolve())
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Manifest must contain distinct, non-empty case paths")
    instances = [load_instance(case, split) for case in paths]
    return path, instances


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", help="Completed search run directory containing programs/ and config.effective.json")
    source.add_argument("--programs-dir", help="Directory containing frozen generator.py and scorer.py")
    parser.add_argument("--base-config", default="configs/base_disjoint.json", help="Protocol config used with --programs-dir")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--case", action="append", help="Single instance JSON path (repeatable)")
    inputs.add_argument("--manifest", help="Split manifest JSON path (e.g., data/splits/disjoint_800/validation/manifest.json)")
    parser.add_argument("--split", choices=("dev", "eval"), help="Evaluate configured dev/eval manifest")
    parser.add_argument("--output-dir", default="runs/frozen_eval", help="Output directory for frozen evaluation artifacts")
    parser.add_argument("--height-penalty", type=float, default=DEFAULT_HEIGHT_PENALTY)
    args = parser.parse_args()

    if args.run_dir:
        original = Path(args.run_dir).resolve()
        config = read_json(original / "config.effective.json")
        programs = {r: original / "programs" / f"{r}.py" for r in ("generator", "scorer")}
        source_label = str(original)
    else:
        prog_dir = Path(args.programs_dir).resolve()
        config = load_config(args.base_config)
        programs = {r: prog_dir / f"{r}.py" for r in ("generator", "scorer")}
        source_label = str(prog_dir)

    config["objective"] = objective_spec(args.height_penalty)
    for role, path in programs.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen {role} program: {path}")
        check_source(path.read_text(encoding="utf-8"), role)

    manifest = None
    if args.case:
        split = args.split or "eval"
        instances = [load_instance(p, split) for p in args.case]
    else:
        manifest_path = args.manifest or (args.split and config.get("data", {}).get(f"{args.split}_manifest"))
        if not manifest_path:
            manifest_path = ROOT / "data/splits/disjoint_800/validation/manifest.json"
        manifest, instances = load_manifest_cases(manifest_path, expected_split=args.split)
        split = instances[0]["split"]

    out_parent = Path(args.output_dir).resolve()
    out_parent.mkdir(parents=True, exist_ok=True)
    store = RunStore.create(out_parent, "frozen")
    for role, path in list(programs.items()):
        programs[role] = store.text(f"programs/{role}.py", path.read_text(encoding="utf-8"))
    store.json("config.effective.json", config)

    cases = evaluate_pool(store, instances, config, programs, args.height_penalty, split)
    valid = all(c["metrics"]["valid_execution"] for c in cases)
    utils = sorted(float(c["metrics"]["utilization"]) for c in cases)
    k10 = max(1, int(round(0.10 * len(utils))))
    by_family: dict[str, list[float]] = {}
    for c in cases:
        iid = str(c["metrics"]["instance_id"])
        fam = next((f for f in ("cut_1", "cut_2", "pct_discrete", "rs") if f"-{f}-" in iid), "other")
        by_family.setdefault(fam, []).append(float(c["metrics"]["utilization"]))

    summary = {
        "source": source_label,
        "split": split,
        "provider_calls": 0,
        "source_manifest": str(manifest) if manifest else None,
        "case_count": len(cases),
        "mean_utilization": round(mean(utils), 5) if valid else None,
        "cvar_10": round(mean(utils[:k10]), 5) if valid else None,
        "worst_utilization": round(utils[0], 5) if valid else None,
        "by_family": {f: round(mean(vs), 5) for f, vs in sorted(by_family.items())},
        "status": "completed" if valid else "execution_failed",
        "cases": [c["metrics"] for c in cases],
    }
    store.json("summary.json", summary)
    print(f"status={summary['status']}")
    print(f"run_dir={store.path}")
    print(
        f"cases={summary['case_count']} | mean={summary['mean_utilization']:.5f} "
        f"| cvar10={summary['cvar_10']:.5f} | worst={summary['worst_utilization']:.5f}"
    )
    if summary["by_family"]:
        fam_str = ", ".join(f"{k}={v:.5f}" for k, v in summary["by_family"].items())
        print(f"by_family: {fam_str}")
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
