"""Classical 0-LLM Lowest-Z + Max-Side-Contact heightmap scorer (DBL-MaxContact)."""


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


def score_candidates(state, item, candidates, goal):
    width, depth, height = state.bin_size
    grid = build_heightmap(state)
    max_area = 2 * (width + depth) * height
    scores = []
    for c in candidates:
        x, y, z = c.position
        w, d, h = c.oriented_size
        left = d * h if x == 0 else sum(min(h, max(0, grid[x - 1][j] - z)) for j in range(y, y + d))
        right = d * h if x + w == width else sum(min(h, max(0, grid[x + w][j] - z)) for j in range(y, y + d))
        front = w * h if y == 0 else sum(min(h, max(0, grid[i][y - 1] - z)) for i in range(x, x + w))
        back = w * h if y + d == depth else sum(min(h, max(0, grid[i][y + d] - z)) for i in range(x, x + w))
        contact = left + right + front + back
        # Strict lexicographic priority: lowest base z, highest side contact, lowest top z+h.
        score = -(z * 100.0) + (contact / max(1, max_area)) * 10.0 - ((z + h) / max(1, height)) * 0.1
        scores.append(float(score))
    return scores
