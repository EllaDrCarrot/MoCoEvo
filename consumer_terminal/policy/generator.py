"""EMS foundation plus coordinate-plane lattice anchors with strict prefiltering."""
from llm_ahd_3dbpp.domain import PlacementCandidate
from llm_ahd_3dbpp.geometry import is_within_bounds, overlaps, support_ratio
from llm_ahd_3dbpp.heuristics.pct_ems import supported_ems_candidates
from llm_ahd_3dbpp.heuristics.primitives import unique_rotations


def _key(cand):
    return (cand.position, cand.oriented_size)


def _legal(cand, placed, bin_size):
    if not is_within_bounds(cand, bin_size):
        return False
    for p in placed:
        if overlaps(cand, p):
            return False
    return support_ratio(cand, placed) >= 1.0 - 1e-12


def generate_candidates(state, item, config):
    cap = config.max_candidates
    if cap <= 0:
        return []
    allow_rot = config.allow_rotations
    bx, by, bz = state.bin_size
    placed = state.placed_items
    bin_size = state.bin_size
    seen = set()
    out = []

    def try_add(pos, size):
        cand = PlacementCandidate(position=pos, oriented_size=size)
        k = _key(cand)
        if k in seen:
            return False
        seen.add(k)
        if not _legal(cand, placed, bin_size):
            return False
        out.append(cand)
        return True

    # Foundation: fully-supported EMS anchors (parent's proven coverage).
    for c in supported_ems_candidates(state, item, allow_rot):
        k = _key(c)
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
        if len(out) >= cap:
            return out

    rotations = unique_rotations(item, allow_rot)

    # Build candidate coordinate planes from items and walls.
    xs = {0}
    ys = {0}
    zs = {0}
    for p in placed:
        px, py, pz = p.position
        sx, sy, sz = p.oriented_size
        xs.add(px)
        xs.add(px + sx)
        ys.add(py)
        ys.add(py + sy)
        zs.add(pz)
        zs.add(pz + sz)
    # Walls derived per-rotation are clamped in loop.
    xs_list = sorted(xs)
    ys_list = sorted(ys)
    zs_list = sorted(zs)

    def x_positions(size_x):
        vals = set(xs_list)
        if bx - size_x >= 0:
            vals.add(bx - size_x)
        return sorted(v for v in vals if 0 <= v <= bx - size_x)

    def y_positions(size_y):
        vals = set(ys_list)
        if by - size_y >= 0:
            vals.add(by - size_y)
        return sorted(v for v in vals if 0 <= v <= by - size_y)

    # Phase 1: item-face plane lattice (item corners aligned to existing faces).
    for size in rotations:
        sx, sy, sz = size
        xp = x_positions(sx)
        yp = y_positions(sy)
        for z in zs_list:
            if z < 0 or z + sz > bz:
                continue
            for x in xp:
                for y in yp:
                    if len(out) >= cap:
                        return out
                    try_add((x, y, z), size)
        if len(out) >= cap:
            return out

    # Phase 2: top-of-item stacking anchors (extrude from item tops per rotation).
    for p in placed:
        px, py, pz = p.position
        sx_p, sy_p, sz_p = p.oriented_size
        top = pz + sz_p
        corners = (
            (px, py),
            (px + sx_p, py),
            (px, py + sy_p),
            (px + sx_p, py + sy_p),
        )
        for size in rotations:
            sx, sy, sz = size
            if top + sz > bz:
                continue
            for cx, cy in corners:
                for x in (cx - sx, cx):
                    if x < 0 or x + sx > bx:
                        continue
                    for y in (cy - sy, cy):
                        if y < 0 or y + sy > by:
                            continue
                        if len(out) >= cap:
                            return out
                        try_add((x, y, top), size)
            if len(out) >= cap:
                return out
        if len(out) >= cap:
            return out

    return out