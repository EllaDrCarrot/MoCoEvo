"""PCT EMS candidate baseline with full same-height bottom-support prefiltering."""
from llm_ahd_3dbpp.heuristics.pct_ems import supported_ems_candidates


def generate_candidates(state, item, config):
    return supported_ems_candidates(state, item, config.allow_rotations)[:config.max_candidates]
