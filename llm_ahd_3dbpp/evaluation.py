"""Trusted G -> validate -> S -> tie-break -> commit -> replay -> metrics loop."""

import atexit
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool
import json
from math import prod
import multiprocessing as mp
import os
from pathlib import Path
import threading
from .metrics import DEFAULT_HEIGHT_PENALTY, objective_spec, packing_objective
from .artifacts import RunStore
from .config import settings
from .domain import digest, program_id
from .execution.subprocess_runner import ProgramExecutor
from .execution.worker import InWorkerExecutor
from time import perf_counter
from .domain import (ContractError, ErrorCode, ErrorRecord, Item, EpisodeResult, ProgramEvaluation, StepTrace,
                     candidate_from_data, to_data)
from .environment import OnlineEnvironment, quality_metrics
from .geometry import validate_candidate


def selection_key(candidate, score, original_index):
    """先最大分数，再依次偏好低 z、低 y、低 x、尺寸字典序、原始下标。"""
    x, y, z = candidate.position
    return (-score, z, y, x, candidate.oriented_size, original_index)


def verify_trace(instance, traces, protocol):
    """Reconstruct actions independently of G/S and verify online order and snapshots."""
    env = OnlineEnvironment(tuple(instance["bin_size"]),
                            [Item(x["item_id"], tuple(x["size"])) for x in instance["items"]], protocol)
    for row in traces:
        if not isinstance(row, dict):
            row = to_data(row)
        if env.done or row["state_before"] != to_data(env.view()) or row["item"] != to_data(env.current_item):
            raise ContractError(ErrorCode.PROTOCOL, "geometry", "Trace violates online order/state")
        if row["selected"] is not None:
            legal = [candidate_from_data(c) for c in row["legal_candidates"]]
            scores, indices = row["scores"], row["original_indices"]
            if not legal or len(legal) != len(scores) or len(indices) != len(legal):
                raise ContractError(ErrorCode.PROTOCOL, "geometry", "Trace action data mismatch")
            chosen = min(range(len(legal)), key=lambda i: selection_key(legal[i], scores[i], indices[i]))
            if to_data(legal[chosen]) != row["selected"]:
                raise ContractError(ErrorCode.PROTOCOL, "geometry", "Trace selection violates score/tie-break")
            env.commit(candidate_from_data(row["selected"]))
        elif row["termination_reason"]:
            env.stop(row["termination_reason"])
        else:
            raise ContractError(ErrorCode.PROTOCOL, "geometry", "Trace step has neither action nor termination")
        if row["state_after"] != to_data(env.view()):
            raise ContractError(ErrorCode.PROTOCOL, "geometry", "Trace state transition mismatch")
    return env


def run_episode(instance, protocol, generator_config, goal, executor, pair_id, prefix_traces=None,
                *, record_traces=True):
    """逐件装箱主循环；G/S 只产生提议/分数，框架负责合法性与状态推进。"""
    items = [Item(x["item_id"], tuple(x["size"])) for x in instance["items"]]
    # A controlled replay fixes the observed prefix and re-executes only its suffix.
    # The prefix is checked independently before any alternative module is called.
    traces = list(prefix_traces or [])
    env = verify_trace(instance, traces, protocol) if traces else OnlineEnvironment(tuple(instance["bin_size"]), items, protocol)
    if traces and (env.done or any(row["selected"] is None for row in traces)):
        raise ValueError("Replay prefix must consist of nonterminal placements")
    errors = []
    totals, reasons = Counter(), Counter()
    times = {"generator_wall_seconds": 0.0, "scorer_wall_seconds": 0.0,
             "generator_call_seconds": 0.0, "scorer_call_seconds": 0.0,
             "generator_calls": 0, "scorer_calls": 0, "function_invocations": 0}
    started = perf_counter()
    statuses = {"syntax_policy_status": "passed", "interface_status": "passed", "execution_status": "not_run",
                "output_schema_status": "not_run", "geometry_status": "not_run"}
    def call_policy(role, inputs):
        """集中记录一次调用的计时；state/item/runtime 来自当前装箱步。"""
        times[f"{role}_calls"] += 1
        call_started = perf_counter()
        try:
            value, measured = executor.call(role, state, item, inputs, goal)
        finally:
            elapsed = perf_counter() - call_started
            times[f"{role}_wall_seconds"] += elapsed
            runtime[f"{role}_wall_seconds"] = elapsed
        times[f"{role}_call_seconds"] += measured["call_seconds"]
        times["function_invocations"] += measured["function_invocations"]
        # 执行器的共同 worker 已检查输出结构和输入未变，无需在主循环再检查一遍。
        statuses["execution_status"] = statuses["output_schema_status"] = "passed"
        return value

    while not env.done:
        state, item = env.view(), env.current_item
        raw, unique, validations, legal, scores, indices = [], [], [], [], [], []
        selected = None
        step_error = None
        runtime = {}
        counts = {"raw": 0, "duplicates": 0, "unique": 0, "invalid": 0, "legal": 0}
        invalid_reasons = Counter()
        try:
            # 1. G 只接收当前状态/物品，返回未保证合法的候选列表。
            raw = call_policy("generator", generator_config)
            counts["raw"] = len(raw)

            # 2. 按 (位置, 姿态) 保留首次提议，再逐一验证几何；保留原始下标用于追溯。
            seen = {}
            for index, candidate in enumerate(raw):
                key = (candidate.position, candidate.oriented_size)
                if key in seen:
                    counts["duplicates"] += 1
                    validations.append({"original_index": index, "duplicate_of": seen[key]})
                    continue
                seen[key] = index
                unique.append(candidate)
                result = validate_candidate(state, item, candidate, protocol)
                validations.append({"original_index": index, **to_data(result)})
                if result.valid:
                    legal.append(candidate)
                    indices.append(index)
                else:
                    invalid_reasons[result.reason] += 1
            counts.update(unique=len(unique), invalid=sum(invalid_reasons.values()), legal=len(legal))
            statuses["geometry_status"] = "passed"
            if not legal:
                env.stop("empty_output" if not raw else "all_candidates_invalid")
                raise ContractError(ErrorCode.NO_CANDIDATE, "episode",
                                    "No legal candidate was proposed; global infeasibility is not proven",
                                    "generator", state.step_index)

            # 3. S 只给合法候选评分，scores[i] 对应 legal[i]，分数越大越好。
            scores = call_policy("scorer", legal)

            # 4. 框架负责处理同分并提交动作；S 本身不修改环境。
            chosen = min(range(len(legal)), key=lambda i: selection_key(legal[i], scores[i], indices[i]))
            selected = legal[chosen]
            env.commit(selected)
        except ContractError as exc:
            errors.append(exc.record)
            step_error = to_data(exc.record)
            if exc.record.stage == "output_schema":
                statuses["execution_status"] = "passed"
            if exc.record.stage in ("syntax_policy", "interface", "execution", "output_schema", "geometry"):
                statuses[f"{exc.record.stage}_status"] = "failed"
            if not env.done:
                env.stop(exc.record.code)
        totals.update(counts)
        reasons.update(invalid_reasons)
        if record_traces:
            traces.append(StepTrace(state.step_index, to_data(item), to_data(state), to_data(env.view()),
                                    to_data(raw), to_data(unique), validations, to_data(legal), scores, indices,
                                    to_data(selected), protocol.tie_break, counts, dict(invalid_reasons), runtime,
                                    env.termination_reason, step_error))
    if record_traces:
        try:
            replayed = verify_trace(instance, traces, protocol)
            if replayed.view() != env.view():
                raise ContractError(ErrorCode.PROTOCOL, "geometry", "Final placement replay mismatch")
            # 轨迹重放验证的是状态推进；不能把 G 尚未运行到的几何阶段记为通过。
            if not traces:  # 空实例无需放置，几何条件自然成立。
                statuses["geometry_status"] = "passed"
        except ContractError as exc:
            errors.append(exc.record)
            statuses["geometry_status"] = "failed"
    elif not instance.get("items") and not errors:
        statuses["geometry_status"] = "passed"
    completed = env.termination_reason == "all_items_placed" and not errors
    times.update(episode_seconds=perf_counter() - started, candidate_counts=dict(totals), invalid_reasons=dict(reasons))
    evaluation = ProgramEvaluation(pair_id, "baseline_pair" if instance.get("policy_kind") == "baseline" else "generated_pair",
                                   response_parse_status="not_applicable",
                                   **statuses, episode_status="completed" if completed else "terminated",
                                   quality_metrics=quality_metrics(env.view()) if completed else None,
                                   runtime_metrics=times, error_records=tuple(errors))
    return EpisodeResult(instance["instance_id"], instance["split"], evaluation, env.progress(),
                         env.view().placed_items, env.termination_reason), traces


def aggregate_logs(store, split, role):
    for stream in ("stdout", "stderr"):
        paths = sorted((store.path / "execution" / split).glob(f"*_{role}/{stream}.txt"))
        content = "".join(f"[{split}/{p.parent.name}]\n{p.read_text(encoding='utf-8', errors='replace')}\n" for p in paths)
        store.text(f"logs/{split}.{role}.{stream}.txt", content)


def _resolve_eval_workers(config, count, max_workers=None):
    if max_workers is None:
        env_val = os.environ.get("AHD_EVAL_WORKERS")
        if env_val is not None and env_val.strip():
            try:
                workers = int(env_val)
            except ValueError as exc:
                raise ValueError(f"Invalid AHD_EVAL_WORKERS={env_val!r}; expected positive integer") from exc
        else:
            cfg_val = config.get("execution", {}).get("max_workers") if isinstance(config, dict) else None
            workers = cfg_val if cfg_val is not None else min(4, os.cpu_count() or 1)
    else:
        workers = max_workers
    if type(workers) is not int or workers < 1:
        raise ValueError(f"max_workers must be a positive integer, got {workers!r}")
    return min(workers, max(1, count))


def _evaluate_split_with_traces(store, split, instance, config, programs, pair_id, prefix_traces=None,
                                *, executor=None, record_traces=True, write_artifacts=True):
    """只评一个 split：配置 → 执行器 → 装箱循环 → 保存结果/轨迹/日志。"""
    protocol, generator, goal, execution = settings(config)
    owns_executor = executor is None
    if owns_executor:
        executor = ProgramExecutor(programs, store.path / "execution" / split, execution, generator.max_candidates)
    else:
        executor.reset_case(store.path / "execution" / split)
    try:
        result, traces = run_episode(instance, protocol, generator, goal, executor, pair_id, prefix_traces)
    finally:
        if owns_executor:
            executor.close()
    trace_rows = ([row if isinstance(row, dict) else to_data(row) for row in traces]
                  if record_traces else [])
    if write_artifacts:
        if record_traces:
            store.jsonl(f"traces/{split}_episode.jsonl", trace_rows)
        store.json(f"evaluations/{split}_episode.json", result)
        for role in programs:
            for stream in ("stdout", "stderr"):
                store.text(f"logs/{split}.{role}.{stream}.txt", executor.get_log(role, stream, split))
    return result, trace_rows


def evaluate_split(store, split, instance, config, programs, pair_id, prefix_traces=None):
    """只评一个 split：配置 → 执行器 → 装箱循环 → 保存结果/轨迹/日志。"""
    return _evaluate_split_with_traces(store, split, instance, config, programs, pair_id, prefix_traces)[0]


_WORKER_CHECK_COUNTS = {}
_POOL_LOCK = threading.Lock()
_PROCESS_POOLS = {}


def _pool_worker_init():
    keep = {
        "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "COMSPEC", "SYSTEMDRIVE",
        "PYTHONPATH", "PYTHONHASHSEED", "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE",
    }
    for key in list(os.environ):
        if key.upper() not in keep:
            os.environ.pop(key, None)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _terminate_pool(pool):
    if pool is None:
        return
    procs = getattr(pool, "_processes", None)
    if isinstance(procs, dict):
        for proc in list(procs.values()):
            try:
                if proc.is_alive():
                    proc.terminate()
            except Exception:
                pass
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass


def _shutdown_all_pools():
    with _POOL_LOCK:
        pools = list(_PROCESS_POOLS.values())
        _PROCESS_POOLS.clear()
    for pool in pools:
        _terminate_pool(pool)


atexit.register(_shutdown_all_pools)


def _get_process_pool(workers: int):
    with _POOL_LOCK:
        pool = _PROCESS_POOLS.get(workers)
        if pool is not None and not getattr(pool, "_broken", False):
            return pool
        if pool is not None:
            _terminate_pool(pool)
        ctx = mp.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_pool_worker_init)
        _PROCESS_POOLS[workers] = pool
        return pool


def _reset_process_pool(workers: int, bad_pool=None):
    with _POOL_LOCK:
        cur = _PROCESS_POOLS.get(workers)
        if bad_pool is None or cur is bad_pool:
            _PROCESS_POOLS.pop(workers, None)
            if cur is not None:
                _terminate_pool(cur)
        elif bad_pool is not None:
            _terminate_pool(bad_pool)


def _build_case_dict(case_id, instance, result, trace_rows, height_penalty):
    errors = [to_data(e) for e in result.evaluation.error_records]
    valid = all(e.code == ErrorCode.NO_CANDIDATE for e in result.evaluation.error_records)
    valid = valid and result.evaluation.geometry_status == "passed"
    utilization = result.packing_progress["placed_volume"] / prod(instance["bin_size"])
    height = max((p.position[2] + p.oriented_size[2] for p in result.placements), default=0) / instance["bin_size"][2]
    # 独立开发适应度：正常的无候选终止也可比较；运行异常没有可接受的 fitness。
    metrics = {
        "instance_id": instance["instance_id"],
        "valid_execution": valid,
        "placed_count": result.packing_progress["placed_count"],
        "total_count": len(instance["items"]),
        "packing_yield": result.packing_progress["packing_yield"],
        "utilization": utilization,
        "normalized_height": height,
        "completed": result.evaluation.episode_status == "completed",
        "objective": packing_objective(utilization, height, height_penalty) if valid else None,
        "episode_seconds": result.evaluation.runtime_metrics["episode_seconds"],
        "termination_reason": result.termination_reason,
    }
    return {"case_id": case_id, "metrics": metrics, "errors": errors, "traces": trace_rows}


def _build_timeout_case_dict(case_id, instance, pair_digest, reason, timeout_seconds):
    rec = ErrorRecord(ErrorCode.TIMEOUT, "execution", reason)
    metrics = {
        "instance_id": instance["instance_id"],
        "valid_execution": False,
        "placed_count": 0,
        "total_count": len(instance["items"]),
        "packing_yield": 0.0,
        "utilization": 0.0,
        "normalized_height": 0.0,
        "completed": False,
        "objective": None,
        "episode_seconds": float(timeout_seconds),
        "termination_reason": ErrorCode.TIMEOUT,
    }
    return {"case_id": case_id, "metrics": metrics, "errors": [to_data(rec)], "traces": []}


def _run_case_worker_task(task):
    (index, instance, split, config, program_strs, height_penalty,
     pair_digest, prefix, store_path_str, record_traces, write_artifacts) = task
    case_id = f"case_{index:02d}"
    protocol, generator, goal, execution = settings(config)
    executor = InWorkerExecutor(program_strs, execution, generator.max_candidates, check_counts=_WORKER_CHECK_COUNTS)
    try:
        result, traces = run_episode(
            instance, protocol, generator, goal, executor, pair_digest, prefix,
            record_traces=record_traces,
        )
    finally:
        executor.close()
    trace_rows = ([row if isinstance(row, dict) else to_data(row) for row in traces]
                  if record_traces else [])
    if write_artifacts:
        case_store = RunStore(Path(store_path_str) / "cases" / case_id)
        if record_traces:
            case_store.jsonl(f"traces/{split}_episode.jsonl", trace_rows)
        case_store.json(f"evaluations/{split}_episode.json", result)
        for role in program_strs:
            for stream in ("stdout", "stderr"):
                case_store.text(f"logs/{split}.{role}.{stream}.txt", executor.get_log(role, stream, split))
    return _build_case_dict(case_id, instance, result, trace_rows, height_penalty)


def evaluate_pool(store, instances, config, programs, height_penalty=DEFAULT_HEIGHT_PENALTY,
                  split="dev", prefixes=None, max_workers=None,
                  *, record_traces=True, write_artifacts=True):
    objective = objective_spec(height_penalty)
    ids = {role: program_id(path.read_text(encoding="utf-8")) for role, path in programs.items()}
    pair_digest = digest(ids)
    if not instances:
        if write_artifacts:
            store.json("pool.json", {"programs": ids, "objective": objective, "cases": []})
        return []
    _, _, _, execution = settings(config)
    program_strs = {role: str(Path(path).resolve()) for role, path in programs.items()}
    store_path_str = str(store.path)
    if write_artifacts:
        (store.path / "cases").mkdir(parents=True, exist_ok=True)
    # Reuse one persistent multi-process pool sized by worker count so 1/4/24/48/96/560 batches pay 0 spawn cost.
    pool_workers = _resolve_eval_workers(config, 1024, None)
    scheduled = sorted(enumerate(instances), key=lambda pair: (-len(pair[1].get("items", ())), pair[0]))
    tasks = [
        (
            index, instance, split, config, program_strs, height_penalty, pair_digest,
            None if prefixes is None else prefixes.get(instance["instance_id"]),
            store_path_str, record_traces, write_artifacts,
        )
        for index, instance in scheduled
    ]
    ordered = [None] * len(instances)
    if os.environ.get("AHD_EVAL_MODE") == "serial_inproc":
        for task in tasks:
            ordered[task[0]] = _run_case_worker_task(task)
    else:
        pool = _get_process_pool(pool_workers)
        futures = {}
        try:
            for task in tasks:
                futures[pool.submit(_run_case_worker_task, task)] = task
            for future, task in futures.items():
                idx, inst = task[0], task[1]
                case_timeout = max(30.0, float(execution.timeout_seconds) * max(10, len(inst.get("items", ())) * 2))
                try:
                    ordered[idx] = future.result(timeout=case_timeout)
                except FuturesTimeoutError:
                    _reset_process_pool(pool_workers, pool)
                    ordered[idx] = _build_timeout_case_dict(
                        f"case_{idx:02d}", inst, pair_digest,
                        "Episode worker exceeded wall-clock timeout; pool terminated",
                        case_timeout,
                    )
                    # Re-submit any unfinished tasks on a fresh pool
                    rem_tasks = [t for f, t in futures.items() if ordered[t[0]] is None]
                    if rem_tasks:
                        fresh_pool = _get_process_pool(pool_workers)
                        rem_futs = {fresh_pool.submit(_run_case_worker_task, t): t for t in rem_tasks}
                        for rf, rt in rem_futs.items():
                            r_timeout = max(30.0, float(execution.timeout_seconds) * max(10, len(rt[1].get("items", ())) * 2))
                            try:
                                ordered[rt[0]] = rf.result(timeout=r_timeout)
                            except (FuturesTimeoutError, BrokenProcessPool):
                                _reset_process_pool(pool_workers, fresh_pool)
                                ordered[rt[0]] = _build_timeout_case_dict(
                                    f"case_{rt[0]:02d}", rt[1], pair_digest,
                                    "Episode worker crashed/timed out", r_timeout,
                                )
                    break
                except BrokenProcessPool:
                    _reset_process_pool(pool_workers, pool)
                    fresh_pool = _get_process_pool(pool_workers)
                    for bf, bt in futures.items():
                        if ordered[bt[0]] is not None:
                            continue
                        b_timeout = max(30.0, float(execution.timeout_seconds) * max(10, len(bt[1].get("items", ())) * 2))
                        try:
                            ordered[bt[0]] = fresh_pool.submit(_run_case_worker_task, bt).result(timeout=b_timeout)
                        except (FuturesTimeoutError, BrokenProcessPool):
                            _reset_process_pool(pool_workers, fresh_pool)
                            ordered[bt[0]] = _build_timeout_case_dict(
                                f"case_{bt[0]:02d}", bt[1], pair_digest,
                                "Episode worker process broke during execution", b_timeout,
                            )
                    break
        finally:
            pass
    cases = ordered
    if write_artifacts:
        store.json("pool.json", {"programs": ids, "objective": objective, "cases": [c["metrics"] for c in cases]})
    return cases

