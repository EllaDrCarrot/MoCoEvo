"""
G/S 的数据字典：定义输入、输出、配置和记录，不执行装箱。

坐标/尺寸均为整数网格单位，三元组顺序为 x（宽）、y（深）、z（高）。
position 是左后下角；oriented_size 是旋转后尺寸，不是右前上角坐标。
frozen 禁止修改字段，tuple 防止策略修改已放物品列表。
"""

from dataclasses import asdict, dataclass, is_dataclass
from enum import StrEnum
import hashlib
import json
from typing import Any

SCHEMA_VERSION = "1.0"
PROTOCOL_VERSION = "online-integer-support-v1"
Vec3 = tuple[int, int, int]


@dataclass(frozen=True)
class Item:
    """
    当前到达物品；G/S 看不到未来序列。
    """
    item_id: int  # 实例内唯一编号，与优先级无关
    size: Vec3  # 原始 (w,d,h)，旋转只交换这三个值


@dataclass(frozen=True)
class PlacedItem:
    """
    已经提交到环境的物品：编号、下角坐标、实际放置尺寸。
    """
    item_id: int
    position: Vec3
    oriented_size: Vec3


@dataclass(frozen=True)
class PlacementCandidate:
    """
    G 提议的位置和姿态，尚未保证合法；source 只记录来源，不参与选择。
    """
    position: Vec3
    oriented_size: Vec3
    source: str = "generated"


@dataclass(frozen=True)
class StateView:
    """
    只读快照，不包含环境对象、未来序列或总物品数。
    """
    bin_size: Vec3  # 容器 (W,D,H)
    placed_items: tuple[PlacedItem, ...]  # 按放入顺序记录
    step_index: int  # 从 0 开始；当前协议下也等于已放数量
    current_height: int  # 已放物品最高顶面 max(z+h)，空容器为 0


@dataclass(frozen=True)
class ProtocolConfig:
    """
    物理规则；用户通常只改旋转开关和支撑比例。
    其余固定规则保留用于运行记录和旧实验重放，不代表实现了多种可选算法。
    整数坐标精确比较，只有支撑面积比例的浮点比较需要容差。
    """
    protocol_version: str = PROTOCOL_VERSION  # 问题语义版本，不是 JSON 格式版本
    allow_rotations: bool = True  # 至多 6 种轴对齐旋转；False 时只用原姿态
    min_support_ratio: float = 1.0  # 底面被同高度顶面支撑的最小比例
    support_tolerance: float = 1e-12  # 比较比例与阈值时的数值容差
    coordinate_tolerance: int = 0  # 整数坐标不使用近似相等
    termination: str = "stop_on_no_legal_candidate"  # 当前物品无合法提议即停止
    deduplication: str = "position_size_keep_first"  # 相同位置和姿态只留首次提议
    tie_break: str = "z_y_x_size_original_index"  # 同分按该顺序升序选择


@dataclass(frozen=True)
class GeneratorConfig:
    """
    给 G 的配置：原始候选数量上限（含重复/非法项）、旋转开关、可用原语。
    allow_rotations 从 ProtocolConfig 派生，避免两处旋转设置不一致。
    """
    max_candidates: int = 256
    allow_rotations: bool = True
    allowed_primitives: tuple[str, ...] = ("face_points", "unique_rotations")


@dataclass(frozen=True)
class GoalConfig:
    """
    给 S 的目标偏好。基线分数是以下加权代价的负数：
    height_weight × 放后整体高度/H
    floor_weight × 候选底面 z/H
    compact_weight × 放后包络体积/容器体积。
    name 当前只支持 low_compact。
    LLM 可设计不同评分，但必须理解每一项目标的物理含义。
    """
    name: str = "low_compact"
    height_weight: float = 1.0
    floor_weight: float = 1.0
    compact_weight: float = 0.1

@dataclass(frozen=True)
class ExecutionConfig:
    """
    生成代码的执行设置，与 INI 中的 LLM 网络超时无关。
    """
    timeout_seconds: float = 5.0  # worker 每次调用的墙钟上限
    max_log_bytes: int = 65536  # stdout、stderr 各自的字节上限
    max_result_bytes: int = 1048576  # 单次结果 JSON 字节上限
    check_determinism: bool = True  # 同输入调用两遍比较；关闭仅用于诊断
    mode: str = "worker"  # 唯一执行方式：每实例复用 worker

    def __post_init__(self):
        # Historical names are aliases only; the per-call process implementation is removed.
        if self.mode in ("subprocess", "episode_subprocess", "inprocess"):
            object.__setattr__(self, "mode", "worker")

class ErrorCode(StrEnum):
    RESPONSE_PARSE = "response_parse_error"
    SYNTAX = "syntax_error"
    FORBIDDEN = "forbidden_construct"
    IMPORT = "import_error"
    INTERFACE = "interface_error"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"
    RUNTIME = "runtime_exception"
    OUTPUT_SCHEMA = "invalid_output_schema"
    NON_FINITE = "non_finite_score"
    LENGTH = "length_mismatch"
    MUTATION = "input_mutation"
    NONDETERMINISM = "nondeterministic_output"
    OUTPUT_LIMIT = "output_limit_exceeded"
    ORIENTATION = "invalid_orientation"
    BOUNDS = "out_of_bounds"
    OVERLAP = "overlap"
    SUPPORT = "insufficient_support"
    NO_CANDIDATE = "no_feasible_candidate"
    PROTOCOL = "protocol_error"
    PROVIDER = "provider_error"
    ARTIFACT = "artifact_write_error"


@dataclass(frozen=True)
class ErrorRecord:
    """
    code=类别，stage=出错阶段，message=详情。

    module_role 为 generator/scorer，框架级错误可为空；step_index 为物品序号，
    生成阶段还没开始装箱，因此没有步号。
    """
    code: ErrorCode
    stage: str
    message: str
    module_role: str | None = None
    step_index: int | None = None


class ContractError(Exception):
    def __init__(self, code, stage, message, module_role=None, step_index=None):
        super().__init__(message)
        self.record = ErrorRecord(ErrorCode(code), stage, message, module_role, step_index)


@dataclass(frozen=True)
class ValidationResult:
    """
    单候选几何结果；reason 是首个失败规则，算到支撑阶段才有 support_ratio。
    """
    valid: bool
    reason: str | None = None
    support_ratio: float | None = None


@dataclass(frozen=True)
class StepTrace:
    """一件物品的轨迹。

    item/state_before/state_after：当前物品及状态变化；raw/unique/legal_candidates：
    G 原始输出、按位置姿态去重、几何筛选后的三个列表。validations 按原始下标
    记录重复来源或几何结果；scores 与 legal_candidates 一一对应；original_indices
    把合法候选映射回原始输出。selected 是最终动作，未放置时为 None。
    tie_break 为同分规则；candidate_counts/invalid_reasons 为数量统计；runtime
    为 G/S 耗时；termination_reason/error 仅在终止/出错时有值。
    """
    step_index: int
    item: dict
    state_before: dict
    state_after: dict
    raw_candidates: list
    unique_candidates: list
    validations: list
    legal_candidates: list
    scores: list
    original_indices: list
    selected: dict | None
    tie_break: str
    candidate_counts: dict
    invalid_reasons: dict
    runtime: dict
    termination_reason: str | None
    error: dict | None
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class ProgramEvaluation:
    """program_id 为源码或程序对的 SHA-256；module_role 标识单模块或程序对。

    各 *_status 区分未运行/通过/失败：响应解析→静态检查→接口→执行→输出结构→
    几何→episode。quality_metrics 只给完整且验证通过的程序对；runtime_metrics
    记录耗时和计数，error_records 汇集错误。schema_version 是记录格式版本。
    """
    program_id: str | None
    module_role: str
    response_parse_status: str = "not_run"
    syntax_policy_status: str = "not_run"
    interface_status: str = "not_run"
    execution_status: str = "not_run"
    output_schema_status: str = "not_run"
    geometry_status: str = "not_run"
    episode_status: str = "not_run"
    quality_metrics: dict | None = None
    runtime_metrics: dict | None = None
    error_records: tuple[ErrorRecord, ...] = ()
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class EpisodeResult:
    """一个实例的一次结果：编号/split、评测、进度、已放序列、终止原因。

    packing_progress 中途失败也保留；placements 保存已放物品；schema_version 为记录版本。
    """
    instance_id: str
    split: str
    evaluation: ProgramEvaluation
    packing_progress: dict
    placements: tuple[PlacedItem, ...]
    termination_reason: str
    schema_version: str = SCHEMA_VERSION


def to_data(value: Any):
    t = type(value)
    if t in (int, float, str, bool) or value is None:
        return value
    if t is PlacedItem:
        return {
            "item_id": value.item_id,
            "position": list(value.position),
            "oriented_size": list(value.oriented_size),
        }
    if t is PlacementCandidate:
        return {
            "position": list(value.position),
            "oriented_size": list(value.oriented_size),
            "source": value.source,
        }
    if t is Item:
        return {
            "item_id": value.item_id,
            "size": list(value.size),
        }
    if t is StateView:
        return {
            "bin_size": list(value.bin_size),
            "placed_items": [
                {
                    "item_id": p.item_id,
                    "position": list(p.position),
                    "oriented_size": list(p.oriented_size),
                }
                if type(p) is PlacedItem
                else to_data(p)
                for p in value.placed_items
            ],
            "step_index": value.step_index,
            "current_height": value.current_height,
        }
    if t is ValidationResult:
        return {
            "valid": value.valid,
            "reason": value.reason,
            "support_ratio": value.support_ratio,
        }
    if t is StepTrace:
        return {
            "step_index": value.step_index,
            "item": to_data(value.item),
            "state_before": to_data(value.state_before),
            "state_after": to_data(value.state_after),
            "raw_candidates": to_data(value.raw_candidates),
            "unique_candidates": to_data(value.unique_candidates),
            "validations": to_data(value.validations),
            "legal_candidates": to_data(value.legal_candidates),
            "scores": to_data(value.scores),
            "original_indices": to_data(value.original_indices),
            "selected": to_data(value.selected),
            "tie_break": value.tie_break,
            "candidate_counts": to_data(value.candidate_counts),
            "invalid_reasons": to_data(value.invalid_reasons),
            "runtime": to_data(value.runtime),
            "termination_reason": value.termination_reason,
            "error": to_data(value.error),
            "schema_version": value.schema_version,
        }
    if is_dataclass(value):
        return to_data(asdict(value))
    if isinstance(value, dict):
        return {str(k): to_data(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_data(v) for v in value]
    return value


def canonical_json(value) -> str:
    return json.dumps(to_data(value), ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def program_id(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def candidate_from_data(data: dict) -> PlacementCandidate:
    return PlacementCandidate(tuple(data["position"]), tuple(data["oriented_size"]), data["source"])


def state_from_data(data: dict) -> StateView:
    placed = tuple(PlacedItem(p["item_id"], tuple(p["position"]), tuple(p["oriented_size"]))
                   for p in data["placed_items"])
    return StateView(tuple(data["bin_size"]), placed, data["step_index"], data["current_height"])


def integer_vector(value, *, positive=False) -> bool:
    return (isinstance(value, tuple) and len(value) == 3
            and all(type(v) is int and (not positive or v > 0) for v in value))
