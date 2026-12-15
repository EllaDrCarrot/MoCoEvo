"""Original scalar scoring formula inspired by handbook rank_action / PCT low-height [H4, P1]."""

from llm_ahd_3dbpp.domain import StateView, Item, PlacementCandidate, GoalConfig


def score_candidates(state: StateView, item: Item, candidates: list[PlacementCandidate], goal: GoalConfig) -> list[float]:
    width, depth, height = state.bin_size
    scores = []
    for c in candidates:
        x, y, z = c.position
        w, d, h = c.oriented_size
        top = max(state.current_height, z + h)
        envelope_x = max([x + w] + [p.position[0] + p.oriented_size[0] for p in state.placed_items])
        envelope_y = max([y + d] + [p.position[1] + p.oriented_size[1] for p in state.placed_items])
        envelope_fraction = envelope_x * envelope_y * top / (width * depth * height)
        scores.append(-(goal.height_weight * top / height + goal.floor_weight * z / height
                        + goal.compact_weight * envelope_fraction))
    return scores
