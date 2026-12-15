from itertools import permutations
from math import log1p

def default_params():
    return {'edges': (0.19, 0.29, 0.41), 'weights': (0.25, 0.13, 0.19, 0.23, 0.2), 'origins': (0.008, 0.0, 0.0, 0.0, 0.011), 'coverage': 0.941016, 'reserve': 0.269561, 'reserve_scale': 0.104911, 'origin_scale': 0.05716, 'headroom_power': 0.902684, 'boundary': 0.104629, 'stranding': 0.538243, 'contact': 0.044428, 'wall_contact': 0.956739, 'seam': 0.022253, 'elevation': 0.045442, 'growth': 0.049121}

def bounds(box, size, grid):
    return tuple(((v + end * length) * g // n for end in (0, 1) for v, length, g, n in zip(box.position, box.oriented_size, grid, size)))

def rectangle(x, y, right, front, rows):
    return ((1 << right) - (1 << x)) * (rows[front] - rows[y])

def span(mask, dx, dy, stride, expand):
    for length, shift in ((dx, 1), (dy, stride)):
        covered = 1
        while mask and covered < length:
            step = min(covered, length - covered)
            if expand:
                mask |= mask << step * shift
            else:
                mask &= mask >> step * shift
            covered += step
    return mask

def probe_groups(typical, current, size, grid, p):
    edges = [max(1, round(fraction * min(size))) for fraction in p['edges']]
    shapes = [typical, current] + [(edge, edge, edge) for edge in edges]
    groups = {}
    for shape, weight, reserve in zip(shapes, p['weights'], p['origins']):
        rotations = tuple(sorted({tuple((max(1, round(v * g / n)) for v, g, n in zip(rot, grid, size))) for rot in permutations(shape) if all((v <= n for v, n in zip(rot, size)))}))
        if rotations:
            old_weight, old_reserve = groups.get(rotations, (0.0, 0.0))
            groups[rotations] = (old_weight + weight, old_reserve + reserve)
    return tuple(groups.items())

def terrace_value(mask, headroom, grid, stride, floor, groups, p):
    if not mask or headroom == 0:
        return (((0.0, 0.0),) * len(groups), 0.0)
    gx, gy, gz = grid
    depth = (headroom / gz) ** p['headroom_power']
    scale = depth / (gx * gy)
    footprints, values = ({}, [])
    for rotations, (_, reserve) in groups:
        area, anchors = (0, 0)
        for dx, dy, dz in rotations:
            if dz <= headroom:
                key = (dx, dy)
                if key not in footprints:
                    starts = span(mask, dx, dy, stride, False)
                    footprints[key] = (starts, span(starts, dx, dy, stride, True))
                starts, covered = footprints[key]
                area |= covered
                if reserve:
                    anchors |= starts
        values.append((area.bit_count() * scale, anchors.bit_count() * scale))
    horizontal = (mask ^ mask >> 1) & floor & floor >> 1
    vertical = (mask ^ mask >> stride) & floor & floor >> stride
    return (values, (horizontal.bit_count() + vertical.bit_count()) * depth / (gx + gy))

def stranded_change(box, mask, probe, starts, coverage, rows, stride):
    x, y, bottom, right, front, top = box
    dx, dy, dz = probe
    last = len(starts) - 1
    shadow = rectangle(max(0, x - dx + 1), max(0, y - dy + 1), right, front, rows)
    loss = 0
    for level in range(bottom, min(top, last + 1)):
        old = starts[level]
        if old & shadow:
            remaining = span(old & ~shadow, dx, dy, stride, True)
            layers = dz if level == last else 1
            loss += (coverage[level] & ~remaining).bit_count() * layers
    return loss - mask.bit_count() * (top - bottom)

def contact_value(box, boxes, size, p):
    x, y, z, right, front, top = box
    dx, dy, dz = (right - x, front - y, top - z)
    wall = dy * ((x == 0) + (right == size[0])) + dx * ((y == 0) + (front == size[1]))
    contact, seam = (0, 0)
    for a, b, c, e, f, k in boxes:
        vertical = min(top, k) - max(z, c)
        if vertical <= 0:
            continue
        edge = 0
        if right == a or x == e:
            edge += max(0, min(front, f) - max(y, b))
        if front == b or y == f:
            edge += max(0, min(right, e) - max(x, a))
        contact += edge * vertical
        if top == k:
            seam += edge
    return (p['contact'] * (contact / dz + p['wall_contact'] * wall) + p['seam'] * seam) / (2 * (dx + dy))

def score_candidates(state, item, candidates, goal):
    if len(candidates) <= 1:
        return [0.0] * len(candidates)
    p, size = (default_params(), state.bin_size)
    gx, gy, gz = grid = tuple((min(32, n) for n in size))
    stride = gx + 1
    rows = [((1 << y * stride) - 1) // ((1 << stride) - 1) for y in range(gy + 1)]
    floor = rectangle(0, 0, gx, gy, rows)
    occupied = [0] * (gz + 1)
    boxes = [bounds(placed, size, size) for placed in state.placed_items]
    for x, y, bottom, right, front, top in state_boxes(boxes, size, grid):
        mask = rectangle(x, y, right, front, rows)
        for level in range(bottom, top):
            occupied[level] |= mask
    terraces = [floor & ~occupied[0]]
    terraces.extend((occupied[z - 1] & ~occupied[z] for z in range(1, gz + 1)))
    recent = [sorted(box.oriented_size) for box in state.placed_items[-12:]] + [sorted(item.size)]
    typical = tuple((round(sum(axis) / len(axis)) for axis in zip(*recent)))
    groups = probe_groups(typical, item.size, size, grid, p)
    edge = max(1, min(typical[0], round(p['edges'][1] * min(size))))
    probe = ax, ay, az = tuple((max(1, round(edge * g / n)) for g, n in zip(grid, size)))
    starts = [span(floor & ~occupied[z], ax, ay, stride, False) for z in range(gz - az + 1)]
    coverage = [span(mask, ax, ay, stride, True) for mask in starts]
    cache = {}

    def evaluate(mask, level):
        key = (mask, level)
        if key not in cache:
            cache[key] = terrace_value(mask, gz - level, grid, stride, floor, groups, p)
        return cache[key]
    base = [evaluate(mask, z) for z, mask in enumerate(terraces)]
    totals = [(sum((values[i][0] for values, _ in base)), sum((values[i][1] for values, _ in base))) for i in range(len(groups))]
    scores, scale = ([], p['reserve_scale'])
    for candidate in candidates:
        raster = x, y, z, right, front, top = bounds(candidate, size, grid)
        mask = rectangle(x, y, right, front, rows)
        value = 0.0
        if mask and top > z:
            low, high = (evaluate(terraces[z] & ~mask, z), evaluate(terraces[top] | mask, top))
            old_low, old_high = (base[z], base[top])
            value -= p['boundary'] * (low[1] + high[1] - old_low[1] - old_high[1])
            for i, (_, (weight, reserve)) in enumerate(groups):
                area, origins = totals[i]
                delta = low[0][i][0] + high[0][i][0] - old_low[0][i][0] - old_high[0][i][0]
                value += weight * (p['coverage'] * delta + p['reserve'] * scale * log1p(max(-area, delta) / (scale + area)))
                if reserve:
                    change = low[0][i][1] + high[0][i][1] - old_low[0][i][1] - old_high[0][i][1]
                    value += reserve * log1p(max(-origins, change) / (p['origin_scale'] + origins))
            lost = stranded_change(raster, mask, probe, starts, coverage, rows, stride)
            value -= p['stranding'] * lost / (gx * gy * gz)
        box = bounds(candidate, size, size)
        growth = max(0, box[5] - state.current_height)
        value += contact_value(box, boxes, size, p)
        value -= (p['elevation'] * (box[2] + box[5]) * 0.5 + p['growth'] * growth) / size[2]
        scores.append(value)
    return scores

def state_boxes(boxes, size, grid):
    return (tuple((v * g // n for v, g, n in zip(box, grid + grid, size + size))) for box in boxes)
