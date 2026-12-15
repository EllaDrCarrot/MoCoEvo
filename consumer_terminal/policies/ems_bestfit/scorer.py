"""Classical 0-LLM Supported-EMS Best-Fit + Contact scorer (OR Best-Fit reference)."""
from llm_ahd_3dbpp.heuristics.pct_ems import empty_maximal_spaces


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
    bin_vol = max(1, width * depth * height)
    grid = build_heightmap(state)
    ems_list = empty_maximal_spaces(state)
    scores = []
    for c in candidates:
        x, y, z = c.position
        w, d, h = c.oriented_size
        vol = w * d * h
        best_fit_ratio = 0.0
        min_slack = width + depth + height
        for e0, e1, e2, e3, e4, e5 in ems_list:
            if x >= e0 and y >= e1 and z >= e2 and x + w <= e3 and y + d <= e4 and z + h <= e5:
                evol = max(1, (e3 - e0) * (e4 - e1) * (e5 - e2))
                fit = vol / evol
                if fit > best_fit_ratio:
                    best_fit_ratio = fit
                slack = min((x - e0) + (e3 - (x + w)), (y - e1) + (e4 - (y + d)))
                if slack < min_slack:
                    min_slack = slack
        left = d * h if x == 0 else sum(min(h, max(0, grid[x - 1][j] - z)) for j in range(y, y + d))
        right = d * h if x + w == width else sum(min(h, max(0, grid[x + w][j] - z)) for j in range(y, y + d))
        front = w * h if y == 0 else sum(min(h, max(0, grid[i][y - 1] - z)) for i in range(x, x + w))
        back = w * h if y + d == depth else sum(min(h, max(0, grid[i][y + d] - z)) for i in range(x, x + w))
        surf_area = max(1, 2 * (w + d) * h)
        contact_frac = (left + right + front + back) / surf_area
        score = (
            2.5 * contact_frac
            + 1.5 * best_fit_ratio
            - 1.2 * (z / max(1, height))
            - 0.4 * ((z + h) / max(1, height))
            - 0.05 * (min_slack / max(1, max(width, depth)))
            + 0.1 * (vol / bin_vol)
        )
        scores.append(float(score))
    return scores
