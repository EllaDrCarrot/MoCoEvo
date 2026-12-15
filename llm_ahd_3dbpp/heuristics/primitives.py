"""Proposal-only primitives; see local docs/代码来源与适配_20260928.md."""

from ..geometry import enumerate_unique_rotations


def unique_rotations(item, allow_rotations=True):
    return enumerate_unique_rotations(item) if allow_rotations else (item.size,)


def face_points(state):
    """Origin + three positive face origins; deliberately not a complete EMS/EP algorithm."""
    points = {(0, 0, 0)}
    for p in state.placed_items:
        x, y, z = p.position
        w, d, h = p.oriented_size
        points.update(((x + w, y, z), (x, y + d, z), (x, y, z + h)))
    return tuple(sorted(points, key=lambda p: (p[2], p[1], p[0])))
