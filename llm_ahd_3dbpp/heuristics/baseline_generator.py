"""Axis-aligned face-point candidate generator baseline."""

from llm_ahd_3dbpp.domain import StateView, Item, GeneratorConfig, PlacementCandidate
from llm_ahd_3dbpp.heuristics.primitives import face_points, unique_rotations


def generate_candidates(state: StateView, item: Item, config: GeneratorConfig) -> list[PlacementCandidate]:
    result = []
    for point in face_points(state):
        for size in unique_rotations(item, config.allow_rotations):
            result.append(PlacementCandidate(point, size, "face_points"))
            if len(result) >= config.max_candidates:
                return result
    return result
