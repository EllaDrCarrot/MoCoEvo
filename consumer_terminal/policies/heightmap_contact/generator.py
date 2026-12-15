"""Classical 0-LLM integer heightmap candidate generator (full-support level surfaces)."""
from llm_ahd_3dbpp.domain import PlacementCandidate
from llm_ahd_3dbpp.heuristics.primitives import unique_rotations


def build_heightmap(state):
    width, depth, _ = state.bin_size
    grid = [[0] * depth for _ in range(width)]
    for p in state.placed_items:
        px, py, pz = p.position
        pw, pd, ph = p.oriented_size
        top = pz + ph
        for ix in range(px, px + pw):
            row = grid[ix]
            for iy in range(py, py + pd):
                if top > row[iy]:
                    row[iy] = top
    return grid


def side_contact_area(grid, width, depth, x, y, z, w, d, h):
    left = d * h if x == 0 else sum(min(h, max(0, grid[x - 1][j] - z)) for j in range(y, y + d))
    right = d * h if x + w == width else sum(min(h, max(0, grid[x + w][j] - z)) for j in range(y, y + d))
    front = w * h if y == 0 else sum(min(h, max(0, grid[i][y - 1] - z)) for i in range(x, x + w))
    back = w * h if y + d == depth else sum(min(h, max(0, grid[i][y + d] - z)) for i in range(x, x + w))
    return left + right + front + back


def generate_candidates(state, item, config):
    width, depth, height = state.bin_size
    grid = build_heightmap(state)
    rots = sorted(set(unique_rotations(item, config.allow_rotations)))
    scored = []
    for w, d, h in rots:
        if w > width or d > depth or h > height:
            continue
        for x in range(width - w + 1):
            for y in range(depth - d + 1):
                z = grid[x][y]
                if z + h > height:
                    continue
                flat = True
                for ix in range(x, x + w):
                    row = grid[ix]
                    for iy in range(y, y + d):
                        if row[iy] != z:
                            flat = False
                            break
                    if not flat:
                        break
                if not flat:
                    continue
                contact = side_contact_area(grid, width, depth, x, y, z, w, d, h)
                key = (z, -contact, z + h, y, x, w, d, h)
                scored.append((key, PlacementCandidate((x, y, z), (w, d, h), "heightmap")))
    scored.sort(key=lambda pair: pair[0])
    return [pair[1] for pair in scored[:config.max_candidates]]
