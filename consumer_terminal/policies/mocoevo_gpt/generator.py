from llm_ahd_3dbpp.domain import PlacementCandidate
from llm_ahd_3dbpp.geometry import is_within_bounds, overlaps, support_ratio
from llm_ahd_3dbpp.heuristics.pct_ems import supported_ems_candidates
from llm_ahd_3dbpp.heuristics.primitives import face_points, unique_rotations


def generate_candidates(state, item, config):
    limit = min(256, config.max_candidates)
    if limit <= 0:
        return []

    result = []
    seen = set()

    def add(candidate):
        key = (candidate.position, candidate.oriented_size)
        if key in seen:
            return False
        seen.add(key)
        if (is_within_bounds(candidate, state.bin_size)
                and not any(overlaps(candidate, box) for box in state.placed_items)
                and support_ratio(candidate, state.placed_items) >= 1.0):
            result.append(candidate)
            return True
        return False

    for candidate in supported_ems_candidates(state, item, config.allow_rotations):
        add(candidate)
        if len(result) >= limit:
            return result

    width, depth, height = state.bin_size
    rotations = unique_rotations(item, config.allow_rotations)
    rotations = tuple(size for size in rotations
                      if size[0] <= width and size[1] <= depth and size[2] <= height)

    # Face points provide useful exposed corners; box edges expand their alignment coverage.
    points = set(face_points(state))
    xs, ys, zs = {0}, {0}, {0}
    for box in state.placed_items:
        x, y, z = box.position
        dx, dy, dz = box.oriented_size
        xs.add(x)
        xs.add(x + dx)
        ys.add(y)
        ys.add(y + dy)
        zs.add(z + dz)
        points.add((x, y, z + dz))
        points.add((x + dx, y, z + dz))
        points.add((x, y + dy, z + dz))
        points.add((x + dx, y + dy, z + dz))

    # Iterate face points first, then a bounded edge-alignment product.
    proposals = []
    for x, y, z in sorted(points, key=lambda p: (p[2], p[1], p[0])):
        for size in rotations:
            proposals.append(((x, y, z), size))

    remaining = max(0, limit - len(result))
    for position, size in proposals:
        add(PlacementCandidate(position, size, "face_anchor"))
        if len(result) >= limit:
            return result

    # Cross-aligned anchors catch placements whose corner is not itself a face point.
    for size in rotations:
        dx, dy, dz = size
        for z in sorted(zs):
            if z + dz > height:
                continue
            for y in sorted(ys):
                if y + dy > depth:
                    continue
                for x in sorted(xs):
                    if x + dx > width:
                        continue
                    add(PlacementCandidate((x, y, z), size, "edge_anchor"))
                    if len(result) >= limit:
                        return result
    return result