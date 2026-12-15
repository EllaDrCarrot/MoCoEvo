"""Stage-1 / Stage-2 modular heuristic coevolution search entry point."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_ahd_3dbpp.feedback import VARIANTS
from llm_ahd_3dbpp.search import run_search
from llm_ahd_3dbpp.search_strategies import STRATEGIES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage1_search.json", help="Search configuration JSON path")
    parser.add_argument("--provider", choices=("fake", "http"), default="http", help="LLM backend ('fake' for offline smoke tests)")
    parser.add_argument("--strategy", choices=STRATEGIES, help="Override search strategy")
    parser.add_argument("--feedback", choices=VARIANTS, help="Override feedback variant")
    parser.add_argument("--initial-run", help="Warm-start from an existing run or initial programs directory")
    parser.add_argument("--seed-policy", help="Baseline seed policy identifier")
    parser.add_argument("--resume", help="Resume an interrupted run directory from checkpoint.json")
    parser.add_argument("--iterations", type=int, help="Override total expansion iteration budget")
    parser.add_argument("--max-llm-responses", type=int, help="Optional hard cap on LLM responses")
    parser.add_argument("--max-evaluated-episodes", type=int, help="Optional hard cap on evaluated simulator episodes")
    parser.add_argument("--max-total-tokens", type=int, help="Optional hard cap on total LLM tokens")
    args = parser.parse_args()

    path, summary = run_search(
        args.config,
        args.provider,
        args.initial_run,
        resume=args.resume,
        iterations=args.iterations,
        seed_policy=args.seed_policy,
        strategy=args.strategy,
        feedback_variant=args.feedback,
        max_llm_responses=args.max_llm_responses,
        max_evaluated_episodes=args.max_evaluated_episodes,
        max_total_tokens=args.max_total_tokens,
    )
    print(f"status={summary['status']}\nrun_dir={path}\nelite={summary['elite']}")
    if summary.get("error"):
        print(summary["error"])
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
