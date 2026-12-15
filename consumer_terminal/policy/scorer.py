"""Flat coherent frontier + layer-aware scoring for strict-online 3D BPP."""
import math
from llm_ahd_3dbpp.geometry import support_ratio


def default_params():
    return {
        'contact_w': 0.60,
        'flush_w': 1.52,
        'support_w': 0.38,
        'frontier_w': 1.02,
        'frontier_close_w': 0.30,
        'void_w': 0.26,
        'topclose_w': 0.58,
        'floor_w': 0.26,
        'corridor_w': 0.40,
        'wall_xy_w': 0.18,
        'headroom_w': 0.12,
        'small_pen_w': 0.12,
        'pocket_w': 0.30,
        'flat_w': 0.66,
        'layer_block_w': 0.28,
        'squat_w': 0.22,
        'over_w': 1.10,
    }


def _clamp01(v):
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _contact_area(cand, placed, bin_size):
    x0, y0, z0 = cand.position
    sx, sy, sz = cand.oriented_size
    x1, y1, z1 = x0 + sx, y0 + sy, z0 + sz
    bx, by, bz = bin_size
    area = 0.0
    for p in placed:
        qx, qy, qz = p.position
        qsx, qsy, qsz = p.oriented_size
        qx1, qy1, qz1 = qx + qsx, qy + qsy, qz + qsz
        if x0 == qx1 or x1 == qx:
            oy = min(y1, qy1) - max(y0, qy)
            oz = min(z1, qz1) - max(z0, qz)
            if oy > 0 and oz > 0:
                area += oy * oz
        if y0 == qy1 or y1 == qy:
            ox = min(x1, qx1) - max(x0, qx)
            oz = min(z1, qz1) - max(z0, qz)
            if ox > 0 and oz > 0:
                area += ox * oz
        if z0 == qz1 or z1 == qz:
            ox = min(x1, qx1) - max(x0, qx)
            oy = min(y1, qy1) - max(y0, qy)
            if ox > 0 and oy > 0:
                area += ox * oy
    if x0 == 0:
        area += sy * sz
    if x1 == bx:
        area += sy * sz
    if y0 == 0:
        area += sx * sz
    if y1 == by:
        area += sx * sz
    if z0 == 0:
        area += sx * sy
    return area


def _plane_sets(placed, bin_size):
    bx, by, bz = bin_size
    xs = {0, bx}
    ys = {0, by}
    zs = {0, bz}
    for p in placed:
        qx, qy, qz = p.position
        qsx, qsy, qsz = p.oriented_size
        xs.add(qx)
        xs.add(qx + qsx)
        ys.add(qy)
        ys.add(qy + qsy)
        zs.add(qz)
        zs.add(qz + qsz)
    return xs, ys, zs


def _flushness(coords, cand):
    x0, y0, z0 = cand.position
    sx, sy, sz = cand.oriented_size
    x1, y1, z1 = x0 + sx, y0 + sy, z0 + sz
    xs, ys, zs = coords
    dx0 = min(abs(x0 - v) for v in xs)
    dx1 = min(abs(x1 - v) for v in xs)
    dy0 = min(abs(y0 - v) for v in ys)
    dy1 = min(abs(y1 - v) for v in ys)
    dz0 = min(abs(z0 - v) for v in zs)
    dz1 = min(abs(z1 - v) for v in zs)
    f = (1.0 / (1.0 + dx0) + 1.0 / (1.0 + dx1)
         + 1.0 / (1.0 + dy0) + 1.0 / (1.0 + dy1)
         + 0.6 / (1.0 + dz0) + 0.4 / (1.0 + dz1))
    return f / 6.0


def _top_frontier(state):
    cur_h = state.current_height
    if cur_h > 0:
        return float(cur_h)
    total = 0.0
    wsum = 0.0
    for p in state.placed_items:
        top = p.position[2] + p.oriented_size[2]
        a = float(p.oriented_size[0] * p.oriented_size[1])
        total += top * a
        wsum += a
    if wsum <= 0.0:
        return 0.0
    return total / wsum


def _corridor_penalty(cand, placed, bin_size):
    x0, y0, z0 = cand.position
    sx, sy, sz = cand.oriented_size
    x1, y1 = x0 + sx, y0 + sy
    bx, by, _ = bin_size
    ztop = z0 + sz
    ga_x = float(x0)
    gb_x = float(bx - x1)
    ga_y = float(y0)
    gb_y = float(by - y1)
    for p in placed:
        qx, qy, qz = p.position
        qsx, qsy, qsz = p.oriented_size
        qx1, qy1, qz1 = qx + qsx, qy + qsy, qz + qsz
        if qz1 <= z0 or qz >= ztop:
            continue
        if not (qy1 <= y0 or qy >= y1):
            if qx1 <= x0:
                d = float(x0 - qx1)
                if d < ga_x:
                    ga_x = d
            if qx >= x1:
                d = float(qx - x1)
                if d < gb_x:
                    gb_x = d
        if not (qx1 <= x0 or qx >= x1):
            if qy1 <= y0:
                d = float(y0 - qy1)
                if d < ga_y:
                    ga_y = d
            if qy >= y1:
                d = float(qy - y1)
                if d < gb_y:
                    gb_y = d

    def thin(g):
        if g <= 0.0:
            return 0.0
        return _clamp01(1.0 - g / 4.0) if g < 4.0 else 0.0

    lx = float(bx) if bx > 0 else 1.0
    ly = float(by) if by > 0 else 1.0
    pen = (thin(ga_x) * (1.0 - ga_x / lx) + thin(gb_x) * (1.0 - gb_x / lx)
           + thin(ga_y) * (1.0 - ga_y / ly) + thin(gb_y) * (1.0 - gb_y / ly))
    return _clamp01(pen / 4.0)


def _top_close(cand, placed):
    x0, y0, z0 = cand.position
    sx, sy, sz = cand.oriented_size
    x1, y1, z1 = x0 + sx, y0 + sy, z0 + sz
    if sx <= 0 or sy <= 0:
        return 0.0
    covered = 0
    for p in placed:
        qx, qy, qz = p.position
        qsx, qsy, qsz = p.oriented_size
        if qz < z1:
            continue
        ox = min(x1, qx + qsx) - max(x0, qx)
        oy = min(y1, qy + qsy) - max(y0, qy)
        if ox > 0 and oy > 0:
            covered += ox * oy
    return _clamp01(float(covered) / float(sx * sy))


def _pocket_fit(cand, placed, bin_size):
    x0, y0, z0 = cand.position
    sx, sy, sz = cand.oriented_size
    x1, y1, z1 = x0 + sx, y0 + sy, z0 + sz
    bx, by, _ = bin_size
    span = float(max(sx, sy)) if sx > 0 and sy > 0 else 1.0
    if span <= 0.0:
        return 0.0
    ga_x = float(x0)
    gb_x = float(bx - x1)
    ga_y = float(y0)
    gb_y = float(by - y1)
    for p in placed:
        qx, qy, qz = p.position
        qsx, qsy, qsz = p.oriented_size
        qx1, qy1, qz1 = qx + qsx, qy + qsy, qz + qsz
        if qz1 <= z0 or qz >= z1:
            continue
        if not (qy1 <= y0 or qy >= y1):
            if qx1 <= x0:
                d = float(x0 - qx1)
                if d < ga_x:
                    ga_x = d
            if qx >= x1:
                d = float(qx - x1)
                if d < gb_x:
                    gb_x = d
        if not (qx1 <= x0 or qx >= x1):
            if qy1 <= y0:
                d = float(y0 - qy1)
                if d < ga_y:
                    ga_y = d
            if qy >= y1:
                d = float(qy - y1)
                if d < gb_y:
                    gb_y = d
    snug = ((1.0 - _clamp01(ga_x / (span + 1.0))) +
            (1.0 - _clamp01(gb_x / (span + 1.0))) +
            (1.0 - _clamp01(ga_y / (span + 1.0))) +
            (1.0 - _clamp01(gb_y / (span + 1.0))))
    return _clamp01(snug / 4.0)


def _layer_block(cand, placed):
    x0, y0, z0 = cand.position
    sx, sy, sz = cand.oriented_size
    x1, y1, z1 = x0 + sx, y0 + sy, z0 + sz
    if sx <= 0 or sy <= 0:
        return 0.0
    blocked = 0
    for p in placed:
        qx, qy, qz = p.position
        qsx, qsy, qsz = p.oriented_size
        qz1 = qz + qsz
        if qz1 <= z0 or qz >= z1:
            continue
        ox = min(x1, qx + qsx) - max(x0, qx)
        oy = min(y1, qy + qsy) - max(y0, qy)
        if ox > 0 and oy > 0:
            blocked += ox * oy
    return _clamp01(float(blocked) / float(sx * sy))


def score_candidates(state, item, candidates, goal):
    p = default_params()
    cw = goal.compact_weight if goal.compact_weight > 0 else 0.1
    fw = goal.floor_weight
    hw = goal.height_weight
    bin_size = state.bin_size
    bx, by, bz = bin_size
    bz_f = float(bz) if bz > 0 else 1.0
    foot_bin = float(bx * by) if bx * by > 0 else 1.0
    placed = state.placed_items
    coords = _plane_sets(placed, bin_size)
    frontier = _top_frontier(state)
    if frontier <= 0.0:
        frontier = bz_f
    frontier_span = frontier + 1.0
    scores = []
    for cand in candidates:
        x, y, z = cand.position
        sx, sy, sz = cand.oriented_size
        top = z + sz
        surf = 2.0 * (sx * sy + sx * sz + sy * sz)
        if surf <= 0.0:
            surf = 1.0
        contact_norm = _clamp01(_contact_area(cand, placed, bin_size) / surf)
        flush = _flushness(coords, cand)
        sr = support_ratio(cand, placed)
        if sr < 0.0:
            sr = 0.0
        elif sr > 1.0:
            sr = 1.0
        if top <= frontier:
            frontier_score = 1.0 - (frontier - top) / frontier_span
        else:
            frontier_score = 1.0 - p['over_w'] * (top - frontier) / (bz_f + 1.0)
        frontier_score = _clamp01(frontier_score)
        d_front = abs(top - frontier)
        frontier_close = 1.0 - _clamp01(d_front / frontier_span)
        gap_top = bz_f - top
        void_fit = 1.0 - _clamp01(min(max(gap_top, 0.0), d_front) / (bz_f + 1.0))
        headroom = float(max(0.0, bz - top)) / bz_f
        floor_norm = 1.0 / (1.0 + float(z) / bz_f)
        foot_norm = _clamp01(float(sx * sy) / foot_bin)
        small_pen = 1.0 - foot_norm
        corridor = _corridor_penalty(cand, placed, bin_size)
        topclose = _top_close(cand, placed)
        pocket = _pocket_fit(cand, placed, bin_size)
        layer = _layer_block(cand, placed)
        wall_xy = 0.0
        if x == 0:
            wall_xy += 1.0
        if x + sx == bx:
            wall_xy += 1.0
        if y == 0:
            wall_xy += 1.0
        if y + sy == by:
            wall_xy += 1.0
        wall_xy *= 0.25
        h_norm = _clamp01(float(top) / bz_f)
        flat = foot_norm * (1.0 - _clamp01(sz / bz_f)) * sr
        if top > frontier + 1.0:
            flat *= 0.5
        horiz = float(sx + sy)
        vert = float(sz)
        squat = _clamp01(horiz / (horiz + vert + 1.0))
        s = (p['contact_w'] * contact_norm
             + p['flush_w'] * flush
             + p['support_w'] * sr
             + p['frontier_w'] * cw * frontier_score
             + p['frontier_close_w'] * cw * frontier_close
             + p['void_w'] * cw * void_fit
             + p['topclose_w'] * cw * topclose
             + p['pocket_w'] * cw * pocket
             + p['flat_w'] * cw * flat
             + p['squat_w'] * cw * squat
             + p['floor_w'] * fw * floor_norm
             + p['wall_xy_w'] * wall_xy
             - p['corridor_w'] * corridor
             - p['layer_block_w'] * cw * layer
             - p['headroom_w'] * headroom
             - p['small_pen_w'] * small_pen * (1.0 - cw)
             - 0.1 * hw * h_norm)
        if not math.isfinite(s):
            s = 0.0
        scores.append(float(s))
    return scores