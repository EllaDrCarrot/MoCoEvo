"""Environment owns arrival order and placements; policies only receive view()."""

from math import prod
from .domain import ContractError, ErrorCode, PlacedItem, StateView
from .geometry import validate_candidate


class OnlineEnvironment:
    """Online 3D bin-packing environment holding the true container state and arrival stream.

    Exposes only read-only state snapshots via view() and the current arriving item.
    No lookahead, item reordering, skipping, or automatic bin opening is permitted.
    """
    def __init__(self, bin_size, items, protocol):
        self._bin_size = bin_size
        self._items = tuple(items)
        self._protocol = protocol
        self._placed = ()
        self.termination_reason = "all_items_placed" if not self._items else None

    @property
    def done(self):
        return self.termination_reason is not None

    @property
    def current_item(self):
        # 当前协议不跳件，已放数量就是下一件的序列下标。
        return None if self.done else self._items[len(self._placed)]

    def view(self):
        """旧快照不会随之后的 commit 改变，也不暴露未来物品。"""
        return StateView(self._bin_size, self._placed, len(self._placed),
                         max((p.position[2] + p.oriented_size[2] for p in self._placed), default=0))

    def stop(self, reason):
        self.termination_reason = reason

    def commit(self, candidate):
        """验证后放入当前物品并推进序列；position 是最终位置，不自动下落。

        保留此处验证使轨迹重放能检查动作，无需信任保存的 valid 标记。
        """
        if self.done:
            raise ContractError(ErrorCode.PROTOCOL, "geometry", "Episode already terminated")
        result = validate_candidate(self.view(), self.current_item, candidate, self._protocol)
        if not result.valid:
            raise ContractError(result.reason, "geometry", "Cannot commit an invalid placement")
        self._placed += (PlacedItem(self.current_item.item_id, candidate.position, candidate.oriented_size),)
        if len(self._placed) == len(self._items):
            self.stop("all_items_placed")

    def progress(self):
        """完成率按数量算，不是体积利用率；中途终止也保留已放进度。"""
        count, total = len(self._placed), len(self._items)
        return {"all_items_placed": count == total, "placed_count": count, "total_count": total,
                "packing_yield": count / total if total else 1.0,
                "placed_volume": sum(prod(p.oriented_size) for p in self._placed)}


def quality_metrics(state):
    """Call only after a complete, replay-verified episode."""
    volume = sum(prod(p.oriented_size) for p in state.placed_items)
    bin_volume = prod(state.bin_size)
    return {"placed_volume": volume, "container_volume": bin_volume,
            "volume_utilization": volume / bin_volume, "used_height": state.current_height,
            "normalized_height": state.current_height / state.bin_size[2]}
