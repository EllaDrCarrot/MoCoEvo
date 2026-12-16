"""Single geometric truth source. See local docs/代码来源与适配_20260928.md.

Rectangle union and face-contact semantics are adapted from the local teaching
handbook solver; the public API and protocol checks are specific to this project.
"""

from itertools import permutations
from .domain import ErrorCode, Item, PlacementCandidate, ValidationResult, integer_vector


def enumerate_unique_rotations(item: Item):

    return tuple(sorted(set(permutations(item.size))))


def is_within_bounds(candidate, bin_size):

    px, py, pz = candidate.position
    sx, sy, sz = candidate.oriented_size
    bx, by, bz = bin_size
    return 0 <= px and px + sx <= bx and 0 <= py and py + sy <= by and 0 <= pz and pz + sz <= bz


def overlaps(a, b):

    ax, ay, az = a.position
    aw, ad, ah = a.oriented_size
    bx, by, bz = b.position
    bw, bd, bh = b.oriented_size
    return ax < bx + bw and bx < ax + aw and ay < by + bd and by < ay + ad and az < bz + bh and bz < az + ah


def rectangle_union_area(rectangles):
    """Exact union area of axis-aligned rectangles represented as (x0, y0, x1, y1)."""
    rectangles = [r for r in rectangles if r[0] < r[2] and r[1] < r[3]]
    edges = sorted({x for r in rectangles for x in (r[0], r[2])})
    area = 0
    for left, right in zip(edges, edges[1:]):
        spans = sorted((r[1], r[3]) for r in rectangles if r[0] < right and r[2] > left)
        end = None
        covered = 0
        for low, high in spans:
            if end is None:
                covered += high - low
            elif high > end:
                covered += high - max(low, end)
            end = max(high, end) if end is not None else high
        area += (right - left) * covered
    return area


def support_ratio(candidate, placed_items):

    x, y, z = candidate.position
    w, d, _ = candidate.oriented_size
    if z == 0:
        return 1.0
    contacts = []
    for p in placed_items:
        px, py, pz = p.position
        pw, pd, ph = p.oriented_size
        if pz + ph == z:
            contacts.append((max(x, px), max(y, py), min(x + w, px + pw), min(y + d, py + pd)))
    return rectangle_union_area(contacts) / (w * d)

def validate_candidate(state, item, candidate, protocol):

    if (not isinstance(candidate, PlacementCandidate)
            or not integer_vector(candidate.position)
            or not integer_vector(candidate.oriented_size, positive=True)
            or not isinstance(candidate.source, str)):
        return ValidationResult(False, ErrorCode.OUTPUT_SCHEMA)
    rotations = enumerate_unique_rotations(item) if protocol.allow_rotations else (item.size,)
    if candidate.oriented_size not in rotations:
        return ValidationResult(False, ErrorCode.ORIENTATION)
    if not is_within_bounds(candidate, state.bin_size):
        return ValidationResult(False, ErrorCode.BOUNDS)
    if any(overlaps(candidate, p) for p in state.placed_items):
        return ValidationResult(False, ErrorCode.OVERLAP)
    ratio = support_ratio(candidate, state.placed_items)
    if ratio + protocol.support_tolerance < protocol.min_support_ratio:
        return ValidationResult(False, ErrorCode.SUPPORT, ratio)
    return ValidationResult(True, support_ratio=ratio)
