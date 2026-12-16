"""Offline regression tests for the Stage-2 bundle builder."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import build_stage2_refinement as builder


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


def record(name):
    return {
        "id": name, "status": "accepted", "key": name,
        "counterexample": {
            "signal": "candidate_coverage", "step_index": 1,
            "target_action": {"x": 0}, "reference_action": {"x": 1},
            "reference_action_offered_by_target": False,
        },
        "multi_suffix_verify": {
            "valid": True, "robust_blunder": True, "k_valid": 5,
            "suffix_deltas": [0.02] * 5, "delta_mean": 0.02,
        },
    }


class Stage2BundleTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.batch = self.root / "batch"
        self.s1 = self.root / "stage1"
        write(self.batch / "summary.json", {"status": "completed"})

    def archive(self, entries):
        write(self.batch / "instance_archive.json", {"instances": entries})
        for entry in entries:
            write(self.batch / "export" / (entry["id"] + ".json"), {"instance_id": entry["id"]})

    def test_require_explicit_success_and_paired_suffixes(self):
        missing, failed, invalid, short, bad, valid = [
            record(k) for k in ("missing", "failed", "invalid", "short", "bad", "valid")
        ]
        del missing["multi_suffix_verify"]
        failed["multi_suffix_verify"]["robust_blunder"] = False
        invalid["multi_suffix_verify"]["valid"] = False
        short["multi_suffix_verify"].update(k_valid=1, suffix_deltas=[0.2])
        bad["multi_suffix_verify"]["suffix_deltas"][0] = None
        self.archive([missing, failed, invalid, short, bad, valid])
        actual = builder._collect_m4_counterexamples([self.batch], 12)
        self.assertEqual([r["archive_id"] for r in actual], ["valid"])

    def test_rejected_duplicate_does_not_mask_verified_record(self):
        first, second = record("first"), record("second")
        first["key"] = second["key"]
        first["multi_suffix_verify"]["suffix_deltas"] = [0.3, -0.001, 0, 0, 0]
        self.archive([first, second])
        actual = builder._collect_m4_counterexamples([self.batch, self.batch], 12)
        self.assertEqual([r["archive_id"] for r in actual], ["second"])

    def pair(self, name, value):
        folder = self.s1 / "nodes" / name / "programs"
        folder.mkdir(parents=True)
        for role in builder.ROLES:
            (folder / f"{role}.py").write_text(value, encoding="utf-8")

    def test_default_and_explicit_nodes(self):
        self.pair("best", "elite")
        self.pair("extra", "other")
        self.pair("clone", "other")
        self.assertEqual(list(builder._initial_programs(self.s1, "best", [])), ["best"])
        selected = builder._initial_programs(self.s1, "best", ["extra", "best", "clone"])
        self.assertEqual(list(selected), ["best", "extra"])
        with self.assertRaisesRegex(FileNotFoundError, "unknown"):
            builder._initial_programs(self.s1, "best", ["unknown"])

    def test_matching_arms_and_manifest(self):
        self.pair("best", "elite")
        self.pair("extra", "other")
        self.archive([record("verified")])
        write(self.s1 / "summary.json", {"elite": "best"})
        template = builder.ROOT / "configs/stage1_search.json"
        retention = builder.ROOT / "data/splits/disjoint_800/development/retention_manifest.json"
        cases = [{"instance_id": builder._load_json(template.parent / rel)["instance_id"], "objective": i / 100}
                 for i, rel in enumerate(builder._load_json(template)["development_cases"])]
        write(self.s1 / "nodes/best/pool.json", {"cases": cases})
        out = self.root / "arms"
        args = ["build", "--stage1-run", str(self.s1), "--instance-runs", str(self.batch),
                "--output", str(out), "--base-search-config", str(template),
                "--retention-manifest", str(retention), "--archive-nodes", "extra"]
        with patch.object(sys, "argv", args):
            builder.main()
        meta = builder._load_json(out / "a5_ablation_manifest.json")
        self.assertEqual(meta["archive_nodes"], ["best", "extra"])
        self.assertEqual(meta["k_extra"], 1)
        self.assertTrue(meta["m4_counterexamples"][0]["multi_suffix_verify"]["robust_blunder"])
        for arm in ("S2-Base", "S2-Hard", "S2-M4"):
            info = meta["arms"][arm]
            self.assertEqual(info["dev_cases_count"], 49)
            self.assertEqual(info["retention_cases_count"], 144)
            self.assertEqual(info["challenge_evidence_count"], int(arm == "S2-M4"))
            initial = Path(info["initial_run"])
            self.assertEqual((initial / "programs/generator.py").read_text(), "elite")
            self.assertEqual((initial / "nodes/initial_002/programs/scorer.py").read_text(), "other")


if __name__ == "__main__":
    unittest.main()
