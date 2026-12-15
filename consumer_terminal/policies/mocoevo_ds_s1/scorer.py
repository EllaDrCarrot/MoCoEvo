"""Frontier-coherent contact + flush-dominant void-fit scoring for strict-online 3D BPP."""
import math
from llm_ahd_3dbpp.geometry import support_ratio


def default_params():
    return {
        'contact_w': 0.64,
        'flush_w': 1.60,
        'support_w': 0.36,
        'frontier_w': 1.18,
        'frontier_close_w': 0.38,
        'void_w': 0.30,
        'topclose_w': 0.70,
        'floor_w': 0.24,
        'corridor_w': 0.42,
        'wall_xy_w': 0.20,
        'headroom_w': 0.13,
        'small_pen_w': 0.10,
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


def _flushness(cand, placed, bin_size):
    x0, y0, z0 = cand.position
    sx, sy, sz = cand.oriented_size
    x1, y1, z1 = x0 + sx, y0 + sy, z0 + sz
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
    bx, by, bz = bin_size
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


def score_candidates(state, item, candidates, goal):
    p = default_params()
    contact_w = p['contact_w']
    flush_w = p['flush_w']
    support_w = p['support_w']
    frontier_w = p['frontier_w']
    frontier_close_w = p['frontier_close_w']
    void_w = p['void_w']
    topclose_w = p['topclose_w']
    floor_w = p['floor_w']
    corridor_w = p['corridor_w']
    wall_xy_w = p['wall_xy_w']
    headroom_w = p['headroom_w']
    small_pen_w = p['small_pen_w']
    over_w = p['over_w']
    hw = goal.height_weight
    fw = goal.floor_weight
    cw = goal.compact_weight
    bin_size = state.bin_size
    bx, by, bz = bin_size
    bz_f = float(bz) if bz > 0 else 1.0
    foot_bin = float(bx * by) if bx * by > 0 else 1.0
    placed = state.placed_items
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
        contact = _contact_area(cand, placed, bin_size)
        contact_norm = _clamp01(contact / surf)
        flush = _flushness(cand, placed, bin_size)
        sr = support_ratio(cand, placed)
        if sr < 0.0:
            sr = 0.0
        elif sr > 1.0:
            sr = 1.0
        if top <= frontier:
            frontier_score = 1.0 - (frontier - top) / frontier_span
        else:
            frontier_score = 1.0 - over_w * (top - frontier) / (bz_f + 1.0)
        frontier_score = _clamp01(frontier_score)
        # reward topping exactly at the current frontier (coherent build plane)
        d_front = abs(top - frontier)
        frontier_close = 1.0 - _clamp01(d_front / frontier_span)
        gap_top = bz_f - top
        void_fit = 1.0 - _clamp01(min(gap_top, d_front) / (bz_f + 1.0))
        headroom = float(max(0.0, bz - top)) / bz_f
        floor_norm = 1.0 / (1.0 + float(z) / bz_f)
        foot_norm = _clamp01(float(sx * sy) / foot_bin)
        small_pen = 1.0 - foot_norm
        corridor = _corridor_penalty(cand, placed, bin_size)
        topclose = _top_close(cand, placed)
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
        s = (contact_w * contact_norm
             + flush_w * flush
             + support_w * sr
             + frontier_w * cw * frontier_score
             + frontier_close_w * cw * frontier_close
             + void_w * cw * void_fit
             + topclose_w * cw * topclose
             + floor_w * fw * floor_norm
             + wall_xy_w * wall_xy
             - corridor_w * corridor
             - headroom_w * headroom
             - small_pen_w * small_pen * (1.0 - cw)
             - 0.1 * hw * h_norm)
        if not math.isfinite(s):
            s = 0.0
        scores.append(float(s))
    return scores