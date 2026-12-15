"""PCT EMS extraction. Copyright (c) 2026 Hang Zhao, MIT.

Directly extracted from pct_envs/PctDiscrete0/space.py: GENEMS, Difference,
AddNewEMS, EliminateInscribedEMS, EMSPoint. Removed ZMAP event bookkeeping;
added stable deduplication before containment removal and a StateView adapter.
See third_party/PCT_LICENSE.txt and local docs/代码来源与适配_20260928.md.
"""

from collections import OrderedDict
import threading

from ..domain import PlacementCandidate
from ..geometry import rectangle_union_area

_EMS_CACHE_MAX = 16
_EMS_CACHE = OrderedDict()
_EMS_CACHE_LOCK = threading.Lock()


def IsUsableEMS(xlow, ylow, zlow, x1, y1, z1, x2, y2, z2):
    xd = x2 - x1
    yd = y2 - y1
    zd = z2 - z1
    if ((xd >= xlow) and (yd >= ylow) and (zd >= zlow)):
        return True
    return False

class PCTEmptySpaces:
    def __init__(self, bin_size):
        self.EMS = [[0, 0, 0, bin_size[0], bin_size[1], bin_size[2]]]
        self.low_bound = 1

    def GENEMS(self, itemLocation):
        numofemss = len(self.EMS)
        delflag = set()
        ix1, iy1, iz1, ix2, iy2, iz2 = itemLocation
        for emsIdx in range(numofemss):
            xems1, yems1, zems1, xems2, yems2, zems2 = self.EMS[emsIdx]
            xtmp1 = xems1 if xems1 > ix1 else ix1
            ytmp1 = yems1 if yems1 > iy1 else iy1
            ztmp1 = zems1 if zems1 > iz1 else iz1
            xtmp2 = xems2 if xems2 < ix2 else ix2
            ytmp2 = yems2 if yems2 < iy2 else iy2
            ztmp2 = zems2 if zems2 < iz2 else iz2

            if xtmp1 >= xtmp2 or ytmp1 >= ytmp2 or ztmp1 >= ztmp2:
                continue

            self.Difference(emsIdx, (xtmp1, ytmp1, ztmp1, xtmp2, ytmp2, ztmp2))
            delflag.add(emsIdx)

        if delflag:
            NOEMS = len(self.EMS)
            self.EMS = [self.EMS[i] for i in range(NOEMS) if i not in delflag]
        self.EliminateInscribedEMS()

    def Difference(self, emsID, intersection):
        x1, y1, z1, x2, y2, z2 = self.EMS[emsID]
        x3, y3, z3, x4, y4, z4, = intersection
        if self.low_bound == 0:
            self.low_bound = 0.1
        if IsUsableEMS(self.low_bound, self.low_bound, self.low_bound, x1, y1, z1, x3, y2, z2):
            self.AddNewEMS(x1, y1, z1, x3, y2, z2)
        if IsUsableEMS(self.low_bound, self.low_bound, self.low_bound, x4, y1, z1, x2, y2, z2):
            self.AddNewEMS(x4, y1, z1, x2, y2, z2)
        if IsUsableEMS(self.low_bound, self.low_bound, self.low_bound, x1, y1, z1, x2, y3, z2):
            self.AddNewEMS(x1, y1, z1, x2, y3, z2)
        if IsUsableEMS(self.low_bound, self.low_bound, self.low_bound, x1, y4, z1, x2, y2, z2):
            self.AddNewEMS(x1, y4, z1, x2, y2, z2)
        if IsUsableEMS(self.low_bound, self.low_bound, self.low_bound, x1, y1, z4, x2, y2, z2):
            self.AddNewEMS(x1, y1, z4, x2, y2, z2)

    def AddNewEMS(self, a, b, c, x, y, z):
        self.EMS.append([a, b, c, x, y, z])

    def EliminateInscribedEMS(self):
        unique_ems = [list(e) for e in dict.fromkeys(tuple(e) for e in self.EMS)]
        NOEMS = len(unique_ems)
        kept = []
        for i in range(NOEMS):
            ei = unique_ems[i]
            x0, y0, z0, x1, y1, z1 = ei
            inscribed = False
            for j in range(NOEMS):
                if i == j:
                    continue
                ej = unique_ems[j]
                if (x0 >= ej[0] and y0 >= ej[1] and z0 >= ej[2]
                        and x1 <= ej[3] and y1 <= ej[4] and z1 <= ej[5]):
                    inscribed = True
                    break
            if not inscribed:
                kept.append(ei)
        self.EMS = kept
        return len(kept)

    def EMSPoint(self, next_box, setting):
        posVec = set()
        b0, b1, b2 = next_box
        rotations = [(b0, b1, b2)]
        if b1 != b0:
            rotations.append((b1, b0, b2))
        if setting == 2:
            if not (b0 == b2 and b2 == b1):
                rotations.append((b0, b2, b1))
            if not (b1 == b2 and b2 == b0):
                rotations.append((b1, b2, b0))
            if b2 != b0:
                rotations.append((b2, b0, b1))
            if b2 != b1:
                rotations.append((b2, b1, b0))
        rotations = list(dict.fromkeys(rotations))

        for ems in self.EMS:
            e0, e1, e2, e3, e4, e5 = ems
            dx = e3 - e0
            dy = e4 - e1
            dz = e5 - e2
            for sizex, sizey, sizez in rotations:
                if dx >= sizex and dy >= sizey and dz >= sizez:
                    posVec.add((e0, e1, e2, e0 + sizex, e1 + sizey, e2 + sizez))
                    posVec.add((e3 - sizex, e1, e2, e3, e1 + sizey, e2 + sizez))
                    posVec.add((e0, e4 - sizey, e2, e0 + sizex, e4, e2 + sizez))
                    posVec.add((e3 - sizex, e4 - sizey, e2, e3, e4, e2 + sizez))
        return list(posVec)


def _ems_cache_put(key, ems_tuple):
    with _EMS_CACHE_LOCK:
        _EMS_CACHE[key] = ems_tuple
        _EMS_CACHE.move_to_end(key)
        while len(_EMS_CACHE) > _EMS_CACHE_MAX:
            _EMS_CACHE.popitem(last=False)


def _space_for_state(bin_size, placed_items):
    placed = placed_items if isinstance(placed_items, tuple) else tuple(placed_items)
    key = (bin_size, placed)
    with _EMS_CACHE_LOCK:
        cached = _EMS_CACHE.get(key)
        if cached is not None:
            _EMS_CACHE.move_to_end(key)
            space = PCTEmptySpaces.__new__(PCTEmptySpaces)
            space.EMS = cached
            space.low_bound = 1
            return space
        prev = _EMS_CACHE.get((bin_size, placed[:-1])) if placed else None

    if prev is not None:
        space = PCTEmptySpaces.__new__(PCTEmptySpaces)
        space.EMS = [list(e) for e in prev]
        space.low_bound = 1
        last = placed[-1]
        x, y, z = last.position
        w, d, h = last.oriented_size
        space.GENEMS((x, y, z, x + w, y + d, z + h))
    else:
        space = PCTEmptySpaces(bin_size)
        for placed_box in placed:
            x, y, z = placed_box.position
            w, d, h = placed_box.oriented_size
            space.GENEMS((x, y, z, x + w, y + d, z + h))

    _ems_cache_put(key, tuple(tuple(e) for e in space.EMS))
    return space


def empty_maximal_spaces(state):
    """Return cached immutable 3D empty maximal spaces (x0, y0, z0, x1, y1, z1) for state."""
    space = _space_for_state(state.bin_size, state.placed_items)
    return tuple(tuple(int(v) for v in row) for row in space.EMS)


def ems_candidates(state, item, allow_rotations=True):
    """Rebuild PCT EMS from immutable placed boxes; return deterministic proposals."""
    space = _space_for_state(state.bin_size, state.placed_items)
    candidates = []
    for row in space.EMSPoint(item.size, 2):
        x, y, z, a, b, c = row
        x, y, z, a, b, c = int(x), int(y), int(z), int(a), int(b), int(c)
        size = (a - x, b - y, c - z)
        if allow_rotations or size == item.size:
            candidates.append(PlacementCandidate((x, y, z), size, 'pct_ems'))
    return sorted(candidates, key=lambda c: (c.position[2], c.position[1], c.position[0], c.oriented_size))


def supported_ems_candidates(state, item, allow_rotations=True):
    """Return deterministic PCT EMS corner placements prefiltered for 100% same-height support."""
    raw = ems_candidates(state, item, allow_rotations=allow_rotations)
    if not raw:
        return []
    tops_by_z = {}
    for p in state.placed_items:
        px, py, pz = p.position
        pw, pd, ph = p.oriented_size
        tops_by_z.setdefault(pz + ph, []).append((px, py, px + pw, py + pd))
    supported = []
    for cand in raw:
        x, y, z = cand.position
        if z == 0:
            supported.append(cand)
            continue
        plane = tops_by_z.get(z)
        if not plane:
            continue
        w, d, _ = cand.oriented_size
        x1, y1 = x + w, y + d
        contacts = [
            (max(x, rx0), max(y, ry0), min(x1, rx1), min(y1, ry1))
            for rx0, ry0, rx1, ry1 in plane
            if rx0 < x1 and rx1 > x and ry0 < y1 and ry1 > y
        ]
        if contacts and rectangle_union_area(contacts) >= w * d:
            supported.append(cand)
    return supported

