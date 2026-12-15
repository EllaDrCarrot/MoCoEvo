"""One invocation receives only current state/item; it never loads an instance file."""

import __future__
import builtins
from contextlib import redirect_stdout, redirect_stderr
import ctypes
import importlib
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter
import types
from dataclasses import FrozenInstanceError

from ..domain import (SCHEMA_VERSION, ContractError, ErrorCode, GeneratorConfig, GoalConfig, Item,
                      candidate_from_data, state_from_data, to_data)
from .ast_policy import ALLOWED_IMPORTS, check_source
from .contracts import validate_output

_COMPILED_CACHE = {}
_PROGRAM_CACHE = {}
_MAX_PROGRAM_CACHE = 64


class BoundedLog:
    def __init__(self, path, limit):
        self.stream = Path(path).open("wb")
        self.limit = limit
        self.written = 0
        self.exceeded = False

    def write(self, text):
        payload = str(text).encode("utf-8", errors="replace")
        remaining = self.limit - self.written
        self.stream.write(payload[:remaining])
        self.stream.flush()
        self.written += min(len(payload), remaining)
        if len(payload) > remaining:
            self.exceeded = True
            raise ContractError(ErrorCode.OUTPUT_LIMIT, "execution", "stdout/stderr limit exceeded")
        return len(text)

    def flush(self):
        self.stream.flush()


class BoundedMemoryLog:
    def __init__(self, limit):
        self.chunks = []
        self.limit = limit
        self.written = 0
        self.exceeded = False

    def write(self, text):
        payload = str(text).encode("utf-8", errors="replace")
        remaining = self.limit - self.written
        if remaining > 0 and payload:
            self.chunks.append(payload[:remaining])
        self.written += min(len(payload), remaining)
        if len(payload) > remaining:
            self.exceeded = True
            raise ContractError(ErrorCode.OUTPUT_LIMIT, "execution", "stdout/stderr limit exceeded")
        return len(text)

    def flush(self):
        pass

    def getvalue(self):
        return b"".join(self.chunks).decode("utf-8", errors="replace")


def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in ALLOWED_IMPORTS:
        raise ImportError("Import outside allowed set")
    return importlib.import_module(name)


def load_program(code, role, filename="<generated_policy>"):
    cache_key = (role, code)
    cached = _COMPILED_CACHE.get(cache_key)
    if cached is None:
        name = check_source(code, role)
        compiled = compile(code, filename, "exec", flags=__future__.annotations.compiler_flag)
        if len(_COMPILED_CACHE) >= _MAX_PROGRAM_CACHE:
            _COMPILED_CACHE.clear()
        _COMPILED_CACHE[cache_key] = (name, compiled)
    else:
        name, compiled = cached
    names = "abs all any bool dict enumerate filter float int isinstance len list map max min next range reversed round set sorted str sum tuple zip print Exception ValueError TypeError RuntimeError ZeroDivisionError"
    safe = {name: getattr(builtins, name) for name in names.split()}
    safe["__import__"] = limited_import
    namespace = {"__builtins__": safe, "__name__": "generated_policy"}
    try:
        # The trusted loader uses exec; generated programs may not call it.
        exec(compiled, namespace)
    except (ImportError, NameError) as exc:
        raise ContractError(ErrorCode.IMPORT, "interface", str(exc), role) from exc
    # 入口签名已经由 check_source 验证；这里不重复做 inspect 检查。
    return namespace[name]


def _contains_mutable(value):
    if isinstance(value, (list, dict, set, bytearray)):
        return True
    if isinstance(value, tuple):
        return any(_contains_mutable(item) for item in value)
    return False


def _has_mutable_defaults(fn):
    ns = fn.__globals__
    candidates = [fn] + [
        obj for obj in ns.values()
        if obj is not fn and isinstance(obj, types.FunctionType) and obj.__globals__ is ns
    ]
    for obj in candidates:
        if any(_contains_mutable(v) for v in (obj.__defaults__ or ())):
            return True
        if any(_contains_mutable(v) for v in (obj.__kwdefaults__ or {}).values()):
            return True
    return False


def get_program(program_path, role):
    path_str = str(program_path)
    code = Path(path_str).read_text(encoding="utf-8")
    key = (role, path_str, code)
    fn = _PROGRAM_CACHE.get(key)
    if fn is None:
        fn = load_program(code, role, path_str)
        if not _has_mutable_defaults(fn):
            if len(_PROGRAM_CACHE) >= _MAX_PROGRAM_CACHE:
                _PROGRAM_CACHE.clear()
            _PROGRAM_CACHE[key] = fn
    return fn, code


def run_request(request, *, check_counts=None):
    """两种执行模式共用：还原输入 → 加载 G/S → 调用 → 检查输出与输入未变。

调试时在 output = fn(*current_args) 处打断点，F11 即可进入本次冻结的源码。
"""
    role = request["role"]
    payload = request["payload"]
    state = state_from_data(payload["state"])
    item = Item(payload["item"]["item_id"], tuple(payload["item"]["size"]))
    if role == "generator":
        config = dict(payload["config"])
        config["allowed_primitives"] = tuple(config["allowed_primitives"])
        gen_config = GeneratorConfig(**config)
        orig_candidates = ()
    else:
        orig_candidates = tuple(candidate_from_data(c) for c in payload["candidates"])
        goal = GoalConfig(**payload["goal"])
    program_path = request["program_path"]
    fn, code = get_program(program_path, role)
    exec_cfg = request["execution"]
    if not exec_cfg["check_determinism"]:
        runs = 1
        check_key = None
    elif check_counts is None or exec_cfg.get("check_determinism_all_steps", False):
        runs = 2
        check_key = None
    else:
        check_key = (role, str(program_path), code)
        runs = 2 if check_counts.get(check_key, 0) < 2 else 1
    outputs = []
    primary_call_seconds = 0.0
    for run_idx in range(runs):
        call_started = perf_counter()
        if role == "generator":
            try:
                output = fn(state, item, gen_config)
            except FrozenInstanceError as exc:
                raise ContractError(ErrorCode.MUTATION, "output_schema", str(exc), role) from exc
        else:
            current_candidates = list(orig_candidates)
            try:
                output = fn(state, item, current_candidates, goal)
            except FrozenInstanceError as exc:
                raise ContractError(ErrorCode.MUTATION, "output_schema", str(exc), role) from exc
            finally:
                if len(current_candidates) != len(orig_candidates) or any(
                    a is not b and a != b for a, b in zip(current_candidates, orig_candidates)
                ):
                    raise ContractError(ErrorCode.MUTATION, "output_schema", "Policy changed an input", role)
        elapsed = perf_counter() - call_started
        if run_idx == 0:
            primary_call_seconds = elapsed
        validate_output(role, output, request["max_candidates"], len(orig_candidates))
        outputs.append(to_data(output))
    if check_key is not None:
        check_counts[check_key] = check_counts.get(check_key, 0) + 1
    if len(outputs) == 2 and outputs[0] != outputs[1]:
        raise ContractError(ErrorCode.NONDETERMINISM, "output_schema", "Repeated invocation changed output", role)
    return {"ok": True, "output": outputs[0], "call_seconds": primary_call_seconds,
            "function_invocations": len(outputs)}


def execute_request(request, directory):
    """执行并保存结果；同进程调试和子进程入口使用完全相同的加载/校验代码。"""
    directory = Path(directory)
    limit = request["execution"]["max_log_bytes"]
    stdout = BoundedLog(directory / "stdout.txt", limit)
    stderr = BoundedLog(directory / "stderr.txt", limit)
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = run_request(request)
        if stdout.exceeded or stderr.exceeded:
            raise ContractError(ErrorCode.OUTPUT_LIMIT, "execution", "Policy exceeded the log budget")
    except ContractError as exc:
        response = {"ok": False, "error": to_data(exc.record)}
    except Exception as exc:
        error = ContractError(ErrorCode.RUNTIME, "execution", f"{type(exc).__name__}: {exc}", request["role"])
        response = {"ok": False, "error": to_data(error.record)}
    finally:
        stdout.stream.close()
        stderr.stream.close()
    response["schema_version"] = SCHEMA_VERSION
    encoded = json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > request["execution"]["max_result_bytes"]:
        error = ContractError(ErrorCode.OUTPUT_LIMIT, "output_schema", "Result JSON exceeds byte limit", request["role"])
        encoded = json.dumps({"schema_version": SCHEMA_VERSION, "ok": False, "error": to_data(error.record)}).encode()
    (directory / "result.json").write_bytes(encoded)


def execute_request_inline(request, check_counts=None):
    """In-memory variant for pipe IPC: avoids per-step directories and files."""
    limit = request["execution"]["max_log_bytes"]
    stdout = BoundedMemoryLog(limit)
    stderr = BoundedMemoryLog(limit)
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = run_request(request, check_counts=check_counts)
        if stdout.exceeded or stderr.exceeded:
            raise ContractError(ErrorCode.OUTPUT_LIMIT, "execution", "Policy exceeded the log budget")
    except ContractError as exc:
        response = {"ok": False, "error": to_data(exc.record)}
    except Exception as exc:
        error = ContractError(ErrorCode.RUNTIME, "execution", f"{type(exc).__name__}: {exc}", request["role"])
        response = {"ok": False, "error": to_data(error.record)}
    response["schema_version"] = SCHEMA_VERSION
    encoded = json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > request["execution"]["max_result_bytes"]:
        error = ContractError(ErrorCode.OUTPUT_LIMIT, "output_schema", "Result JSON exceeds byte limit", request["role"])
        response = {"schema_version": SCHEMA_VERSION, "ok": False, "error": to_data(error.record)}
    envelope = {"result": response}
    out_text = stdout.getvalue()
    err_text = stderr.getvalue()
    if out_text:
        envelope["stdout"] = out_text
    if err_text:
        envelope["stderr"] = err_text
    return envelope


def _step_timeout_call(timeout_seconds, fn, *args):
    """Run `fn(*args)` in-process with a wall-clock async-exception watchdog."""
    if not timeout_seconds or timeout_seconds <= 0:
        return fn(*args)
    tid = threading.get_ident()
    triggered = threading.Event()

    class _StepTimeout(BaseException):
        pass

    def _interrupt():
        triggered.set()
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(_StepTimeout))

    timer = threading.Timer(float(timeout_seconds), _interrupt)
    timer.daemon = True
    timer.start()
    try:
        res = fn(*args)
        timer.cancel()
        if triggered.is_set():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), None)
        return res
    except _StepTimeout as exc:
        timer.cancel()
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), None)
        raise ContractError(
            ErrorCode.TIMEOUT, "execution",
            "Worker wall-clock timeout; in-worker episode call aborted",
        ) from exc
    except BaseException:
        timer.cancel()
        if triggered.is_set():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), None)
        raise


class InWorkerExecutor:
    """In-memory episode executor running inside an isolated OS worker process.

    Eliminates per-step JSON serialization and pipe IPC while keeping AST checks,
    per-episode fresh module globals, immutability checks, determinism checks,
    stdout/stderr byte budgets, and wall-clock timeouts.
    """

    def __init__(self, programs, execution, max_candidates, check_counts=None):
        self.programs = {k: str(Path(v).resolve()) for k, v in programs.items()}
        self.execution = execution
        self.max_candidates = max_candidates
        self.calls = 0
        self._logs = {role: {"stdout": [], "stderr": []} for role in programs}
        self._check_counts = {} if check_counts is None else check_counts
        self._episode_fns = {}

    def _get_episode_fn(self, role):
        cached = self._episode_fns.get(role)
        if cached is not None:
            return cached
        path_str = self.programs[role]
        code = Path(path_str).read_text(encoding="utf-8")
        fn = load_program(code, role, path_str)
        pair = (fn, code, path_str)
        if not _has_mutable_defaults(fn):
            self._episode_fns[role] = pair
        return pair

    def get_log(self, role, stream, split=None):
        entries = self._logs.get(role, {}).get(stream, ())
        if split:
            return "".join(f"[{split}/{tag}]\n{text}\n" for tag, text in entries)
        return "".join(f"[{tag}]\n{text}\n" for tag, text in entries)

    def close(self):
        self._episode_fns.clear()

    def call(self, role, state, item, config_or_candidates, goal=None):
        self.calls += 1
        call_tag = f"{self.calls:04d}_{role}"
        started = perf_counter()
        limit = self.execution.max_log_bytes
        stdout = BoundedMemoryLog(limit)
        stderr = BoundedMemoryLog(limit)
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                fn, code, path_str = self._get_episode_fn(role)
                if role == "generator":
                    orig_candidates = ()
                else:
                    orig_candidates = tuple(config_or_candidates)
                if not self.execution.check_determinism:
                    runs = 1
                    check_key = None
                elif getattr(self.execution, "check_determinism_all_steps", False):
                    runs = 2
                    check_key = None
                else:
                    check_key = (role, path_str, code)
                    runs = 2 if self._check_counts.get(check_key, 0) < 2 else 1

                outputs = []
                primary_call_seconds = 0.0
                for run_idx in range(runs):
                    call_started = perf_counter()
                    if role == "generator":
                        try:
                            output = _step_timeout_call(self.execution.timeout_seconds, fn, state, item, config_or_candidates)
                        except FrozenInstanceError as exc:
                            raise ContractError(ErrorCode.MUTATION, "output_schema", str(exc), role, state.step_index) from exc
                    else:
                        current_candidates = list(orig_candidates)
                        try:
                            output = _step_timeout_call(self.execution.timeout_seconds, fn, state, item, current_candidates, goal)
                        except FrozenInstanceError as exc:
                            raise ContractError(ErrorCode.MUTATION, "output_schema", str(exc), role, state.step_index) from exc
                        finally:
                            if len(current_candidates) != len(orig_candidates) or any(
                                a is not b and a != b for a, b in zip(current_candidates, orig_candidates)
                            ):
                                raise ContractError(ErrorCode.MUTATION, "output_schema", "Policy changed an input", role, state.step_index)
                    elapsed = perf_counter() - call_started
                    if run_idx == 0:
                        primary_call_seconds = elapsed
                    validate_output(role, output, self.max_candidates, len(orig_candidates))
                    outputs.append(output)
                if check_key is not None:
                    self._check_counts[check_key] = self._check_counts.get(check_key, 0) + 1
                if len(outputs) == 2 and outputs[0] != outputs[1]:
                    raise ContractError(ErrorCode.NONDETERMINISM, "output_schema", "Repeated invocation changed output", role, state.step_index)
                if stdout.exceeded or stderr.exceeded:
                    raise ContractError(ErrorCode.OUTPUT_LIMIT, "execution", "Policy exceeded the log budget", role, state.step_index)
        except ContractError as exc:
            if exc.record.module_role is None or exc.record.step_index is None:
                raise ContractError(
                    exc.record.code, exc.record.stage, exc.record.message,
                    exc.record.module_role or role,
                    state.step_index if exc.record.step_index is None else exc.record.step_index,
                ) from exc
            raise
        except Exception as exc:
            raise ContractError(ErrorCode.RUNTIME, "execution", f"{type(exc).__name__}: {exc}", role, state.step_index) from exc
        finally:
            out_text = stdout.getvalue()
            err_text = stderr.getvalue()
            if out_text:
                self._logs.setdefault(role, {"stdout": [], "stderr": []})["stdout"].append((call_tag, out_text))
            if err_text:
                self._logs.setdefault(role, {"stdout": [], "stderr": []})["stderr"].append((call_tag, err_text))
        return outputs[0], {
            "wall_seconds": perf_counter() - started,
            "call_seconds": primary_call_seconds,
            "function_invocations": len(outputs),
            "exit_code": 0,
        }


def main():
    # One process per episode; never receive future items.
    protocol_out = sys.stdout
    check_counts = {}
    for line in sys.stdin:
        message = json.loads(line)
        if isinstance(message, dict):
            op = message.get("op")
            if op == "ping":
                protocol_out.write('{"ok": true, "ready": true}\n')
                protocol_out.flush()
            elif op == "reset_episode":
                _PROGRAM_CACHE.clear()
                protocol_out.write('{"ok": true, "reset": true}\n')
                protocol_out.flush()
            else:
                envelope = execute_request_inline(message, check_counts)
                protocol_out.write(json.dumps(envelope, ensure_ascii=True, allow_nan=False) + "\n")
                protocol_out.flush()
        else:
            path = Path(message).resolve()
            os.chdir(path.parent)
            request = json.loads(path.read_text(encoding="utf-8"))
            execute_request(request, path.parent)
            protocol_out.write("done\n")
            protocol_out.flush()


if __name__ == "__main__":
    main()
