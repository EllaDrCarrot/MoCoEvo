"""受约束参数 -> 切分/流式实例 -> 离线布局见证；不执行 LLM 生成的 Python。

支持传统整箱递归切分及主实验对齐的四大分布族（cut_1, cut_2, pct_discrete, rs）。
实例的几何有效性与对算法的挑战性分别验证。
"""
import hashlib
import json
import math
import random
from statistics import mean, pstdev

from llm_ahd_3dbpp.domain import Item, PlacementCandidate
from llm_ahd_3dbpp.environment import OnlineEnvironment

ORDERS = ("random", "small_first", "large_first", "thin_first", "alternating")
FAMILIES = ("cut_1", "cut_2", "pct_discrete", "rs")


def _item_bounds_for_family(limits, family):
    if family is not None:
        custom = (limits.get("family_item_bounds") or {}).get(family)
        if custom is not None:
            return int(custom[0]), int(custom[1])
    return int(limits["min_items"]), int(limits["max_items"])


def validate_recipe(recipe, limits):
    """分布门控由配置决定，LLM 无权修改容器、协议及评价器。"""
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be an object")
    family = recipe.get("family")
    if family is not None:
        allowed = tuple(limits.get("families", FAMILIES))
        if family not in FAMILIES or family not in allowed:
            raise ValueError("unsupported instance family")
    min_items, max_items = _item_bounds_for_family(limits, family)
    if type(recipe.get("count")) is not int or not min_items <= recipe["count"] <= max_items:
        raise ValueError("count outside configured item range")
    if type(recipe.get("seed")) is not int or not 0 <= recipe["seed"] < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    weights = recipe.get("axis_weights")
    if not isinstance(weights, list) or len(weights) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in weights):
        raise ValueError("axis_weights must contain three positive finite numbers")
    bias = recipe.get("cut_bias")
    if type(bias) not in (int, float) or not math.isfinite(bias) or not .1 <= bias <= .9:
        raise ValueError("cut_bias must be between 0.1 and 0.9")
    if recipe.get("order") not in ORDERS:
        raise ValueError("unsupported arrival order")


def mutate(parent, rng, limits):
    """本地伪连接也走真实生成、验证、求解和档案更新流程。"""
    recipe = dict(parent) if parent else {}
    configured_families = limits.get("families")
    family = None
    if configured_families is not None or (parent and parent.get("family") is not None):
        allowed = tuple(configured_families) if configured_families is not None else FAMILIES
        if parent and parent.get("family") in allowed and rng.random() < 0.7:
            family = parent["family"]
        else:
            family = rng.choice(allowed)
        recipe["family"] = family
    min_items, max_items = _item_bounds_for_family(limits, family)
    recipe.update(seed=rng.randrange(2**32), order=rng.choice(ORDERS))
    if parent and parent.get("family") == family and "count" in parent:
        recipe["count"] = max(min_items, min(max_items, parent["count"] + rng.randint(-4, 4)))
    else:
        recipe["count"] = rng.randint(min_items, max_items)
    recipe["axis_weights"] = ([round(max(.1, x * rng.uniform(.7, 1.3)), 3) for x in parent["axis_weights"]]
                              if parent and "axis_weights" in parent
                              else [round(rng.uniform(.3, 3), 3) for _ in range(3)])
    recipe["cut_bias"] = (round(max(.1, min(.9, parent["cut_bias"] + rng.uniform(-.1, .1))), 3)
                          if parent and "cut_bias" in parent
                          else round(rng.uniform(.15, .85), 3))
    return recipe


def _order_indices(indices, sizes, mode, rng):
    out = list(indices)
    if len(out) <= 1:
        return out
    if mode == "random":
        rng.shuffle(out)
    elif mode == "thin_first":
        out.sort(key=lambda i: min(sizes[i]) / max(sizes[i]))
    else:
        out.sort(key=lambda i: math.prod(sizes[i]), reverse=mode == "large_first")
        if mode == "alternating":
            half = len(out) // 2
            paired = [x for pair in zip(out[:half], reversed(out[(len(out) + 1) // 2:])) for x in pair]
            out = paired + (out[half:half + 1] if len(out) % 2 else [])
    return out


def _partition_container(recipe, limits, rng, *, constrained_cut=False):
    bin_size = tuple(limits["bin_size"])
    unit = int(limits["min_side"])
    if constrained_cut and min(bin_size) >= 6:
        max_two_boxes = math.prod(s // 2 for s in bin_size)
        if recipe["count"] <= max(8, max_two_boxes // 2):
            unit = max(unit, 2)
    max_target_side = max(unit * 2, max(bin_size) // 2) if constrained_cut else max(bin_size)
    boxes = [((0, 0, 0), bin_size)]
    while len(boxes) < recipe["count"]:
        splittable = [i for i, (_, size) in enumerate(boxes) if max(size) >= 2 * unit]
        if not splittable:
            raise ValueError("requested count cannot be constructed with min_side")
        if constrained_cut:
            oversized = [i for i in splittable
                         if max(boxes[i][1]) > max_target_side or
                         max(boxes[i][1]) / min(boxes[i][1]) > limits["max_aspect"]]
            pool = oversized if oversized else splittable
        else:
            pool = splittable
        index = rng.choices(pool, weights=[math.prod(boxes[i][1]) for i in pool])[0]
        pos, size = boxes.pop(index)
        axes = [a for a in range(3) if size[a] >= 2 * unit]
        if constrained_cut and max(size) / min(size) > limits["max_aspect"]:
            longest = max(size[a] for a in axes)
            axes = [a for a in axes if size[a] == longest]
        axis = rng.choices(axes, weights=[recipe["axis_weights"][a] for a in axes])[0]
        fraction = recipe["cut_bias"] if rng.random() < .5 else 1 - recipe["cut_bias"]
        cut = max(unit, min(size[axis] - unit, round(size[axis] * fraction)))
        left, right, offset = list(size), list(size), list(pos)
        left[axis], right[axis] = cut, size[axis] - cut
        offset[axis] += cut
        boxes.extend([(pos, tuple(left)), (tuple(offset), tuple(right))])
    return boxes


def _topological_cut2_order(boxes, mode, rng):
    n = len(boxes)
    indeg = [0] * n
    dependents = [[] for _ in range(n)]
    for j in range(n):
        xj, yj, zj = boxes[j][0]
        if zj == 0:
            continue
        wj, dj, _ = boxes[j][1]
        exj, eyj = xj + wj, yj + dj
        for i in range(n):
            if i == j:
                continue
            xi, yi, zi = boxes[i][0]
            wi, di, hi = boxes[i][1]
            if zi + hi != zj:
                continue
            if min(xi + wi, exj) > max(xi, xj) and min(yi + di, eyj) > max(yi, yj):
                indeg[j] += 1
                dependents[i].append(j)
    ready = [i for i in range(n) if indeg[i] == 0]
    order = []
    step = 0
    while ready:
        if mode == "random":
            chosen = rng.choice(ready)
        elif mode == "thin_first":
            chosen = min(ready, key=lambda i: (min(boxes[i][1]) / max(boxes[i][1]), i))
        elif mode == "large_first":
            chosen = max(ready, key=lambda i: (math.prod(boxes[i][1]), -i))
        elif mode == "small_first":
            chosen = min(ready, key=lambda i: (math.prod(boxes[i][1]), i))
        else:  # alternating
            chosen = (max(ready, key=lambda i: (math.prod(boxes[i][1]), -i)) if step % 2 == 0
                      else min(ready, key=lambda i: (math.prod(boxes[i][1]), i)))
        ready.remove(chosen)
        order.append(chosen)
        step += 1
        for dep in dependents[chosen]:
            indeg[dep] -= 1
            if indeg[dep] == 0:
                ready.append(dep)
    if len(order) < n:
        remaining = [i for i in range(n) if i not in set(order)]
        remaining.sort(key=lambda i: (boxes[i][0][2], boxes[i][0][1], boxes[i][0][0]))
        order.extend(remaining)
    return order


def _sample_stream_sizes(recipe, limits, rng, family):
    bin_size = tuple(limits["bin_size"])
    high_side = min(min(bin_size), int(limits.get("max_box_side", max(limits["min_side"], max(bin_size) // 2))))
    if family == "pct_discrete":
        low_side = max(1, int(limits["min_side"]))
    else:  # rs
        low_side = max(2 if high_side >= 2 else 1, int(limits["min_side"]))
    if low_side > high_side:
        low_side = high_side
    domain = list(range(low_side, high_side + 1))
    w_mean = sum(recipe["axis_weights"]) / 3.0
    axis_scales = [w / w_mean for w in recipe["axis_weights"]]
    bias_shift = recipe["cut_bias"] - 0.5
    per_axis_weights = []
    span = max(1, high_side - low_side)
    for a in range(3):
        aw = []
        for s in domain:
            t = (s - low_side) / span
            exponent = 3.0 * bias_shift * (2.0 * t - 1.0) + 0.6 * (axis_scales[a] - 1.0) * (2.0 * t - 1.0)
            aw.append(math.exp(max(-6.0, min(6.0, exponent))))
        per_axis_weights.append(aw)
    raw_sizes = []
    for _ in range(recipe["count"]):
        picked = None
        for _attempt in range(32):
            cand = tuple(rng.choices(domain, weights=per_axis_weights[a])[0] for a in range(3))
            if max(cand) / min(cand) <= limits["max_aspect"]:
                picked = cand
                break
        if picked is None:
            picked = (low_side, low_side, low_side)
        raw_sizes.append(picked)
    ordered_idx = _order_indices(range(len(raw_sizes)), raw_sizes, recipe["order"], rng)
    return [raw_sizes[i] for i in ordered_idx]


def _build_stream_witness(items, bin_size, protocol):
    """Build a contiguous strict-prefix feasible packing witness (never silently skipping mid-stream items)."""
    from llm_ahd_3dbpp.heuristics.primitives import unique_rotations

    bw, bd, bh = bin_size
    roofs = []
    cx = cy = row_d = 0
    placed = []
    for item in items:
        rotations = unique_rotations(Item(item["item_id"], tuple(item["size"])), protocol.allow_rotations)
        chosen = None
        for sx, sy, sz in rotations:
            if cx + sx <= bw and cy + sy <= bd and sz <= bh:
                chosen = ((cx, cy, 0), (sx, sy, sz), "row_cur", None)
                break
            if sx <= bw and cy + row_d + sy <= bd and sz <= bh:
                chosen = ((0, cy + row_d, 0), (sx, sy, sz), "row_next", None)
                break
            for r_idx, (rx, ry, rz, rw, rd) in enumerate(roofs):
                if sx <= rw and sy <= rd and rz + sz <= bh:
                    chosen = ((rx, ry, rz), (sx, sy, sz), "roof", r_idx)
                    break
            if chosen is not None:
                break
        if chosen is None:
            # Strict-online prefix witness stops at the first unpackable item instead of silently skipping it.
            break
        (px, py, pz), (sx, sy, sz), mode, r_idx = chosen
        if mode == "row_cur":
            cx += sx
            row_d = max(row_d, sy)
        elif mode == "row_next":
            cy += row_d
            cx = sx
            row_d = sy
        else:
            rx, ry, rz, rw, rd = roofs.pop(r_idx)
            if rw - sx > 0:
                roofs.append((rx + sx, ry, rz, rw - sx, rd))
            if rd - sy > 0:
                roofs.append((rx, ry + sy, rz, sx, rd - sy))
        placed.append({"item_id": item["item_id"], "position": [px, py, pz], "size": [sx, sy, sz]})
        if pz + sz < bh:
            roofs.append((px, py, pz + sz, sx, sy))
            roofs.sort(key=lambda r: (r[2], r[1], r[0]))
    if not placed:
        raise ValueError("stream witness could not pack even the first item")
    env = OnlineEnvironment(
        tuple(bin_size),
        [Item(items[i]["item_id"], tuple(items[i]["size"])) for i in range(len(placed))],
        protocol,
    )
    for b in placed:
        env.commit(PlacementCandidate(tuple(b["position"]), tuple(b["size"]), "offline_witness"))
    return placed


def construct(recipe, limits, protocol, instance_id):
    """把受约束参数变成确定性的在线物品序列和离线可行见证。

    同一 recipe 的随机种子固定切分/采样与到达顺序。见证仅用于独立验证，
    不提供给在线求解器；返回的描述符用于档案去重与多样性筛选。
    """
    validate_recipe(recipe, limits)
    rng = random.Random(recipe["seed"])
    family = recipe.get("family")
    if family is None:
        boxes = _partition_container(recipe, limits, rng, constrained_cut=False)
        sizes = [b[1] for b in boxes]
        order = _order_indices(range(len(boxes)), sizes, recipe["order"], rng)
        items = [{"item_id": n, "size": list(boxes[i][1])} for n, i in enumerate(order)]
        witness = [{"item_id": n, "position": list(boxes[i][0]), "size": list(boxes[i][1])} for n, i in enumerate(order)]
        witness.sort(key=lambda b: (b["position"][2], b["position"][1], b["position"][0]))
        env = OnlineEnvironment(tuple(limits["bin_size"]), [Item(b["item_id"], tuple(b["size"])) for b in witness], protocol)
        for b in witness:
            env.commit(PlacementCandidate(tuple(b["position"]), tuple(b["size"]), "offline_witness"))
    elif family in ("cut_1", "cut_2"):
        boxes = _partition_container(recipe, limits, rng, constrained_cut=True)
        if family == "cut_1":
            tiers = {}
            for idx, (pos, _) in enumerate(boxes):
                tiers.setdefault(pos[2], []).append(idx)
            sizes = [b[1] for b in boxes]
            order = []
            for z0 in sorted(tiers):
                order.extend(_order_indices(tiers[z0], sizes, recipe["order"], rng))
        else:
            order = _topological_cut2_order(boxes, recipe["order"], rng)
        items = [{"item_id": n, "size": list(boxes[i][1])} for n, i in enumerate(order)]
        witness = [{"item_id": n, "position": list(boxes[i][0]), "size": list(boxes[i][1])} for n, i in enumerate(order)]
        witness.sort(key=lambda b: (b["position"][2], b["position"][1], b["position"][0]))
        env = OnlineEnvironment(tuple(limits["bin_size"]), [Item(b["item_id"], tuple(b["size"])) for b in witness], protocol)
        for b in witness:
            env.commit(PlacementCandidate(tuple(b["position"]), tuple(b["size"]), "offline_witness"))
    else:
        ordered_sizes = _sample_stream_sizes(recipe, limits, rng, family)
        items = [{"item_id": n, "size": list(sz)} for n, sz in enumerate(ordered_sizes)]
        witness = _build_stream_witness(items, tuple(limits["bin_size"]), protocol)

    if any(max(b["size"]) / min(b["size"]) > limits["max_aspect"] for b in items):
        raise ValueError("aspect ratio outside target distribution")
    instance = {"schema_version": "1.0", "instance_id": instance_id, "split": "dev",
                "bin_size": limits["bin_size"], "items": items}
    payload = {"bin_size": instance["bin_size"], "sizes_in_arrival_order": [i["size"] for i in items]}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    volumes = [math.prod(b["size"]) for b in items]
    max_denom = max(1, _item_bounds_for_family(limits, family)[1])
    descriptor = [min(1.0, len(items) / max_denom),
                  min(1.0, mean(max(b["size"]) / min(b["size"]) for b in items) / limits["max_aspect"]),
                  min(1.0, pstdev(volumes) / mean(volumes) if len(volumes) > 1 else 0.0),
                  sum(volumes[:len(volumes) // 2]) / sum(volumes)]
    return instance, witness, key, descriptor


def novelty(descriptor, archive):
    return min((sum(abs(x - y) for x, y in zip(descriptor, a["descriptor"])) / len(descriptor) for a in archive), default=1.)
