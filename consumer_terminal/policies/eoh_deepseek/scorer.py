import math
import itertools
from llm_ahd_3dbpp.domain import StateView, Item, PlacementCandidate, GoalConfig
from llm_ahd_3dbpp.geometry import support_ratio, rectangle_union_area

def score_candidates(state: StateView, item: Item, candidates: list[PlacementCandidate], goal: GoalConfig) -> list[float]:
    """Return one finite float score per legal placement candidate (higher is better)."""
    W, D, H = state.bin_size
    placed = state.placed_items
    n = len(placed)
    placed_data = []
    for p in placed:
        px, py, pz = p.position
        pw, pd, ph = p.oriented_size
        placed_data.append((px, py, pz, pw, pd, ph))
    total_occupied = 0.0
    z_levels = {}
    for px, py, pz, pw, pd, ph in placed_data:
        total_occupied += pw * pd * ph
        top = pz + ph
        if top not in z_levels:
            z_levels[top] = []
        z_levels[top].append((px, py, px + pw, py + pd, pz))
    scores = []
    for c in candidates:
        x, y, z = c.position
        w, d, h = c.oriented_size
        top = z + h
        support_area = 0.0
        pocket_contacts = 0.0
        side_contact_area = 0.0
        top_contact_area = 0.0
        for px, py, pz, pw, pd, ph in placed_data:
            if pz + ph == z:
                ox = max(0.0, min(x + w, px + pw) - max(x, px))
                oy = max(0.0, min(y + d, py + pd) - max(y, py))
                support_area += ox * oy
            if x == px + pw or px == x + w:
                oy = max(0.0, min(y + d, py + pd) - max(y, py))
                oz = max(0.0, min(z + h, pz + ph) - max(z, pz))
                side_contact_area += oy * oz
            if y == py + pd or py == y + d:
                ox = max(0.0, min(x + w, px + pw) - max(x, px))
                oz = max(0.0, min(z + h, pz + ph) - max(z, pz))
                side_contact_area += ox * oz
            if pz == z + h:
                ox = max(0.0, min(x + w, px + pw) - max(x, px))
                oy = max(0.0, min(y + d, py + pd) - max(y, py))
                top_contact_area += ox * oy
            if pz + ph == z:
                ox = max(0.0, min(x + w, px + pw) - max(x, px))
                oy = max(0.0, min(y + d, py + pd) - max(y, py))
                pocket_contacts += ox * oy
        wall_area = 0.0
        if x == 0:
            wall_area += d * h
        if x + w == W:
            wall_area += d * h
        if y == 0:
            wall_area += w * h
        if y + d == D:
            wall_area += w * h
        if z == 0:
            support_area += w * d
        footprint = w * d + 1e-09
        support_ratio_candidate = min(1.0, support_area / footprint)
        enclosure = (side_contact_area + top_contact_area + pocket_contacts + wall_area) / (2.0 * (w * d + w * h + d * h) + 1e-09)
        vertical_slack = max(0.0, H - top) / H
        pocket_score = enclosure * support_ratio_candidate - 0.35 * vertical_slack
        if z == 0:
            pocket_score += 0.12 * (1.0 - min(1.0, top / H))
        item_surface = 2.0 * (w * d + w * h + d * h)
        newly_exposed = item_surface - 2.0 * (support_area + side_contact_area + top_contact_area) - wall_area
        if newly_exposed < 0.0:
            newly_exposed = 0.0
        exposed_penalty = newly_exposed / (H * H + W * D + 1e-09)
        slab_area = 0.0
        for px, py, pz, pw, pd, ph in placed_data:
            overlap_z = max(0.0, min(top, pz + ph) - max(z, pz))
            if overlap_z > 1e-12:
                slab_area += pw * pd
        slab_area += w * d
        slab_density = slab_area / (W * D + 1e-09)
        slab_bonus = min(1.0, slab_density)
        if n > 0:
            height_delta = abs(top - state.current_height) / H
            balance = -height_delta
        else:
            balance = -top / H
        candidate_volume = w * d * h
        void_proxy = (W * D * H - total_occupied - candidate_volume) / (W * D * H + 1e-09)
        volume_term = 1.0 - void_proxy
        hw = goal.height_weight
        fw = goal.floor_weight
        cw = goal.compact_weight
        score = hw * (0.55 * balance + 0.25 * volume_term + 0.2 * slab_bonus) + fw * (0.5 * pocket_score + 0.3 * support_ratio_candidate + 0.2 * volume_term) + cw * (0.45 * pocket_score + 0.3 * slab_bonus + 0.25 * -exposed_penalty)
        score += 1e-06 * (-top / H) + 1e-09 * (-z / H) - 1e-12 * (x + y)
        if not math.isfinite(score):
            score = 0.0
        scores.append(float(score))
    return scores
