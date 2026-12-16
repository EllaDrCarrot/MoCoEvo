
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
    item_id: int  
    size: Vec3  


@dataclass(frozen=True)
class PlacedItem:
    item_id: int
    position: Vec3
    oriented_size: Vec3


@dataclass(frozen=True)
class PlacementCandidate:

    position: Vec3
    oriented_size: Vec3
    source: str = "generated"


@dataclass(frozen=True)
class StateView:

    bin_size: Vec3  #  (W,D,H)
    placed_items: tuple[PlacedItem, ...]  
    step_index: int  
    current_height: int  


@dataclass(frozen=True)
class ProtocolConfig:

    protocol_version: str = PROTOCOL_VERSION 
    allow_rotations: bool = True  
    min_support_ratio: float = 1.0  
    support_tolerance: float = 1e-12  
    coordinate_tolerance: int = 0  
    termination: str = "stop_on_no_legal_candidate" 
    deduplication: str = "position_size_keep_first"  
    tie_break: str = "z_y_x_size_original_index"  


@dataclass(frozen=True)
class GeneratorConfig:

    max_candidates: int = 256
    allow_rotations: bool = True
    allowed_primitives: tuple[str, ...] = ("face_points", "unique_rotations")


@dataclass(frozen=True)
class GoalConfig:
 
    name: str = "low_compact"
    height_weight: float = 1.0
    floor_weight: float = 1.0
    compact_weight: float = 0.1

@dataclass(frozen=True)
class ExecutionConfig:

    timeout_seconds: float = 5.0  
    max_log_bytes: int = 65536  #
    max_result_bytes: int = 1048576  
    check_determinism: bool = True  
    mode: str = "worker"  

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

    valid: bool
    reason: str | None = None
    support_ratio: float | None = None


@dataclass(frozen=True)
class StepTrace:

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
