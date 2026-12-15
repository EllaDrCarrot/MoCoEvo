import math
import itertools
from llm_ahd_3dbpp.domain import StateView, Item, PlacementCandidate, GoalConfig
from llm_ahd_3dbpp.geometry import support_ratio, rectangle_union_area

def score_candidates(state: StateView, item: Item, candidates: list[PlacementCandidate], goal: GoalConfig) -> list[float]:
    """Return one finite float score per legal placement candidate (higher is better)."""
    if len(candidates) == 1:
        return [0.0]
    W, D, H = state.bin_size
    weights = tuple((float(value) if math.isfinite(value) and value > 0.0 else 0.0 for value in (goal.height_weight, goal.floor_weight, goal.compact_weight)))
    scale = max(weights)
    height_weight, floor_weight, compact_weight = tuple((value / scale for value in weights)) if scale else (1.0, 1.0, 1.0)
    current_height = state.current_height / H
    growth_weight = 0.84 + 0.22 / (0.45 + max(0.0, 1.0 - current_height))

    def height_cost(bottom, top):
        return height_weight * (growth_weight * max(0.0, top - current_height) + 0.11 * top + 0.04 * bottom)
    if not (floor_weight or compact_weight):
        return [-height_cost(c.position[2] / H, (c.position[2] + c.oriented_size[2]) / H) for c in candidates]
    grid = 16
    history_size = 8
    support_loss_weight = 0.4
    elevated_plane_weight = 0.82
    replacement_credit = 0.72
    origin_smoothing = 3.0
    contact_reward = 0.21
    corner_bias = 0.004

    def plane_key(value):
        return round(value, 10)

    def grid_edge(value):
        return max(0, min(grid, math.ceil(value * grid - 0.5)))
    if floor_weight:
        full_row = (1 << grid) - 1
        repeated_rows = [((1 << grid * rows) - 1) // full_row for rows in range(grid + 1)]
        valid_columns = [((1 << grid - width + 1) - 1) * repeated_rows[grid] for width in range(1, grid + 1)]
        tops = {0.0: (1 << grid * grid) - 1}
        covered = {}

    def rectangle_mask(left, right, front, back):
        row = (1 << right - left) - 1 << left
        return row * repeated_rows[back - front] << front * grid

    def fitting_origins(surface, width, depth):
        origins = surface
        span = 1
        while span < width and origins:
            shift = min(span, width - span)
            origins &= origins >> shift
            span += shift
        origins &= valid_columns[width - 1]
        span = 1
        while span < depth and origins:
            shift = min(span, depth - span)
            origins &= origins >> shift * grid
            span += shift
        return origins
    x_min_faces, x_max_faces, y_min_faces, y_max_faces = ({}, {}, {}, {})
    for placed in state.placed_items:
        x, y, z = placed.position
        w, d, h = placed.oriented_size
        x0, x1 = (x / W, (x + w) / W)
        y0, y1 = (y / D, (y + d) / D)
        z0, z1 = (z / H, (z + h) / H)
        if floor_weight:
            footprint = rectangle_mask(grid_edge(x0), grid_edge(x1), grid_edge(y0), grid_edge(y1))
            if footprint:
                bottom_key, top_key = (plane_key(z0), plane_key(z1))
                tops[top_key] = tops.get(top_key, 0) | footprint
                covered[bottom_key] = covered.get(bottom_key, 0) | footprint
        if compact_weight:
            x_min_faces.setdefault(plane_key(x0), []).append((y0, y1, z0, z1))
            x_max_faces.setdefault(plane_key(x1), []).append((y0, y1, z0, z1))
            y_min_faces.setdefault(plane_key(y0), []).append((x0, x1, z0, z1))
            y_max_faces.setdefault(plane_key(y1), []).append((x0, x1, z0, z1))
    probes = []
    if floor_weight:
        recent = [tuple(sorted(item.size))]
        recent.extend((tuple(sorted(p.oriented_size)) for p in state.placed_items[-history_size:]))
        recent.sort(key=lambda edges: (sum((math.log(edge) for edge in edges)), edges))
        last = len(recent) - 1
        seen = set()
        for edges in (recent[(last + 1) // 3], recent[(4 * last + 2) // 5]):
            for w, d, h in itertools.permutations(edges):
                if w <= W and d <= D and (h <= H):
                    probe = (max(1, round(w / W * grid)), max(1, round(d / D * grid)), h / H)
                    if probe not in seen:
                        seen.add(probe)
                        probes.append(probe)
    plane_cache = {}

    def origins_at(level):
        if level not in plane_cache:
            surface = tops.get(level, 0) & ~covered.get(level, 0)
            fits = []
            if surface:
                for width, depth, height in probes:
                    if level + height <= 1.0 + 1e-10:
                        origins = fitting_origins(surface, width, depth)
                        if origins:
                            fits.append((width, depth, height, origins, origins.bit_count()))
            plane_cache[level] = fits
        return plane_cache[level]

    def side_contact(faces, level, wall, start, end, bottom, top):
        if level == wall:
            return 1.0
        span, height = (end - start, top - bottom)
        if span <= 0.0 or height <= 0.0:
            return 0.0
        contact = 0.0
        for lo, hi, zlo, zhi in faces.get(level, ()):
            overlap = min(end, hi) - max(start, lo)
            vertical = min(top, zhi) - max(bottom, zlo)
            if overlap > 0.0 and vertical > 0.0:
                contact += overlap / span * (vertical / height)
        return min(1.0, contact)
    scores = []
    horizontal_scale = max(W, D)
    for candidate in candidates:
        x, y, z = candidate.position
        w, d, h = candidate.oriented_size
        bottom, top = (z / H, (z + h) / H)
        score = -height_cost(bottom, top)
        x0, x1 = (x / W, (x + w) / W)
        y0, y1 = (y / D, (y + d) / D)
        if probes:
            left, right = (grid_edge(x0), grid_edge(x1))
            front, back = (grid_edge(y0), grid_edge(y1))
            columns, rows = (right - left, back - front)
            if columns and rows:
                loss = 0.0
                for width, depth, height, origins, count in origins_at(plane_key(bottom)):
                    blocked = rectangle_mask(max(0, left - width + 1), right, max(0, front - depth + 1), back)
                    removed = (origins & blocked).bit_count()
                    if removed:
                        replacement = 0
                        if top + height <= 1.0 + 1e-10:
                            replacement = max(0, columns - width + 1) * max(0, rows - depth + 1)
                        net_loss = removed - replacement_credit * min(removed, replacement)
                        loss += net_loss / (count + origin_smoothing)
                plane_weight = 1.0 if z == 0 else elevated_plane_weight
                score -= floor_weight * support_loss_weight * plane_weight * loss / len(probes)
        if compact_weight:
            x_contact = side_contact(x_max_faces, plane_key(x0), 0.0, y0, y1, bottom, top) + side_contact(x_min_faces, plane_key(x1), 1.0, y0, y1, bottom, top)
            y_contact = side_contact(y_max_faces, plane_key(y0), 0.0, x0, x1, bottom, top) + side_contact(y_min_faces, plane_key(y1), 1.0, x0, x1, bottom, top)
            width, depth = (w / horizontal_scale, d / horizontal_scale)
            perimeter = 2.0 * (width + depth)
            contact = (depth * x_contact + width * y_contact) / perimeter if perimeter else 0.0
            score += compact_weight * (contact_reward * contact - corner_bias * (x0 + y0))
        scores.append(score)
    return scores
