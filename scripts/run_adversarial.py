"""Stage-2 verified counterexample refinement (VCR): adversarial instance generation CLI."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from instance_side.pipeline import run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage2_vcr.example.json", help="Adversarial synthesis config JSON")
    parser.add_argument("--provider", choices=("fake", "http"), default="http", help="LLM backend ('fake' for offline smoke tests)")
    parser.add_argument("--mode", choices=("random", "unconditioned", "adversarial"), default=None)
    args = parser.parse_args()
    _, summary = run(args.config, args.provider, args.mode)
    return 0 if summary.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
