"""Packing fitness shared by evaluation, trajectory credit and comparison tools."""
from math import isfinite


DEFAULT_HEIGHT_PENALTY = 0.0


def objective_spec(height_penalty=DEFAULT_HEIGHT_PENALTY):
    """Describe the actual metric; explicit nonzero values support legacy replay."""
    if not isfinite(height_penalty) or height_penalty < 0:
        raise ValueError("height_penalty must be finite and nonnegative")
    return {"name": "utilization" if height_penalty == 0 else "utilization_minus_height_penalty",
            "height_penalty": height_penalty,
            "formula": "utilization" if height_penalty == 0 else
                       f"utilization - {height_penalty} * normalized_height",
            "aggregation": "arithmetic_mean_over_instances"}


def packing_objective(utilization, normalized_height, height_penalty=DEFAULT_HEIGHT_PENALTY):
    return utilization - height_penalty * normalized_height
