"""One worker per episode, shared by fake and HTTP-driven experiments.

The parent owns geometry and episode state; this module handles calls and timeouts.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from queue import Queue, Empty
from threading import Lock, Thread
from time import perf_counter
from ..artifacts import RunStore
from ..domain import (SCHEMA_VERSION, ContractError, ErrorCode, candidate_from_data, to_data)

_POPEN_LOCK = Lock()


class ProgramExecutor:
    """call 输入当前 state/item 和角色配置，输出候选列表或分数列表及计时。"""
    def __init__(self, programs, directory, execution, max_candidates):
        self.programs = {k: Path(v).resolve() for k, v in programs.items()}
        self.directory = Path(directory)
        self.execution = execution
        self.max_candidates = max_candidates
        self.calls = 0
        self.process = None
        self.reader = None
        self.worker_stderr = None
        self._logs = {role: {"stdout": [], "stderr": []} for role in programs}
        self._execution_data = to_data(execution)
        project_root = Path(__file__).resolve().parents[2]
        # Do not forward LLM credentials to generated programs.
        env = {k: v for k, v in os.environ.items() if k.upper() in
               {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "COMSPEC", "SYSTEMDRIVE"}}
        env.update(PYTHONPATH=str(project_root), PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
        self._env = env

    def get_log(self, role, stream, split=None):
        entries = self._logs.get(role, {}).get(stream, ())
        if split:
            return "".join(f"[{split}/{tag}]\n{text}\n" for tag, text in entries)
        return "".join(f"[{tag}]\n{text}\n" for tag, text in entries)

    def reset_case(self, directory):
        """Prepare this executor for the next episode while reusing a live worker process."""
        self.directory = Path(directory)
        self.calls = 0
        self._logs = {role: {"stdout": [], "stderr": []} for role in self.programs}
        if self.process is None:
            return
        if self.process.poll() is not None:
            self.close()
            return
        try:
            self.process.stdin.write('{"op": "reset_episode"}\n')
            self.process.stdin.flush()
            startup_timeout = max(5.0, float(self.execution.timeout_seconds) * 2.0)
            reply = self.replies.get(timeout=startup_timeout)
            if not reply or not json.loads(reply).get("reset"):
                self.close()
        except (Empty, BrokenPipeError, OSError, ValueError):
            self.close()

    def close(self):
        """End this episode's worker, including on timeout or interruption."""
        if self.process is None:
            return
        process = self.process
        self.process = None
        if process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        if self.reader is not None:
            self.reader.join(timeout=2.0)
        try:
            if process.stdout is not None:
                process.stdout.close()
        except OSError:
            pass
        if self.worker_stderr is not None:
            try:
                self.worker_stderr.close()
            except OSError:
                pass
            self.worker_stderr = None

    def _start_worker(self):
        if self.process is not None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        self.worker_stderr = (self.directory / "worker.stderr.txt").open("wb")
        try:
            with _POPEN_LOCK:
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "llm_ahd_3dbpp.execution.worker"],
                    cwd=self.directory, env=self._env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=self.worker_stderr, text=True, encoding="utf-8", bufsize=1)
        except OSError:
            self.worker_stderr.close()
            self.worker_stderr = None
            raise
        self.replies = Queue()
        # A pipe reader allows a per-call deadline on Windows as well as Unix.
        def read_replies():
            try:
                for line in self.process.stdout:
                    self.replies.put(line.strip())
            except (OSError, ValueError):
                pass
            finally:
                self.replies.put(None)
        self.reader = Thread(target=read_replies, daemon=True)
        self.reader.start()
        # Separate Python interpreter/module cold-start latency from per-step algorithm timeouts.
        startup_timeout = max(15.0, float(self.execution.timeout_seconds) * 3.0)
        try:
            self.process.stdin.write('{"op": "ping"}\n')
            self.process.stdin.flush()
            reply = self.replies.get(timeout=startup_timeout)
        except Empty:
            self.close()
            raise subprocess.TimeoutExpired("episode worker startup", startup_timeout) from None
        except (BrokenPipeError, OSError) as exc:
            self.close()
            raise ContractError(ErrorCode.RUNTIME, "execution", f"Episode worker pipe closed during startup: {exc}") from exc
        if not reply or not json.loads(reply).get("ready"):
            self.close()
            raise ContractError(ErrorCode.RUNTIME, "execution", "Episode worker failed startup handshake")

    def _episode_call_inline(self, request, role, step_index):
        self._start_worker()
        line = json.dumps(request, ensure_ascii=True, allow_nan=False) + "\n"
        try:
            self.process.stdin.write(line)
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self.close()
            raise ContractError(ErrorCode.RUNTIME, "execution", f"Episode worker pipe closed: {exc}", role, step_index) from exc
        try:
            reply = self.replies.get(timeout=self.execution.timeout_seconds)
        except Empty:
            self.close()
            raise subprocess.TimeoutExpired("episode worker", self.execution.timeout_seconds) from None
        if not reply:
            self.close()
            raise ContractError(ErrorCode.RUNTIME, "execution", "Episode worker exited without completing the call", role, step_index)
        return json.loads(reply)

    def call(self, role, state, item, config_or_candidates, goal=None):
        self.calls += 1
        call_tag = f"{self.calls:04d}_{role}"
        payload = {"state": to_data(state), "item": to_data(item)}
        if role == "generator":
            payload["config"] = to_data(config_or_candidates)
        else:
            payload.update(candidates=to_data(config_or_candidates), goal=to_data(goal))
        request = {"role": role, "program_path": str(self.programs[role]), "payload": payload,
                   "execution": self._execution_data, "max_candidates": self.max_candidates}
        started = perf_counter()
        try:
            envelope = self._episode_call_inline(request, role, state.step_index)
            for stream in ("stdout", "stderr"):
                text = envelope.get(stream)
                if text:
                    self._logs.setdefault(role, {"stdout": [], "stderr": []})[stream].append((call_tag, text))
            result = envelope["result"]
            if result.get("schema_version") != SCHEMA_VERSION or type(result.get("ok")) is not bool:
                raise ContractError(ErrorCode.OUTPUT_SCHEMA, "output_schema", "Invalid worker envelope", role)
            if not result["ok"]:
                e = result["error"]
                raise ContractError(e["code"], e["stage"], e["message"], role, state.step_index)
            output = result["output"]
            if role == "generator":
                output = [candidate_from_data(c) for c in output]
            return output, {"wall_seconds": perf_counter() - started, "call_seconds": result["call_seconds"],
                            "function_invocations": result["function_invocations"], "exit_code": 0}
        except subprocess.TimeoutExpired as exc:
            # _episode_call_inline kills and waits before reporting a timeout.
            error = ContractError(ErrorCode.TIMEOUT, "execution", "Worker wall-clock timeout; process killed and waited", role, state.step_index)
            RunStore(self.directory / call_tag).json("failure.json", {"error": to_data(error.record)})
            raise error from exc
        except (OSError, KeyError, TypeError, ValueError) as exc:
            error = ContractError(ErrorCode.OUTPUT_SCHEMA, "output_schema", f"Worker result unavailable/invalid: {exc}", role, state.step_index)
            RunStore(self.directory / call_tag).json("failure.json", {"error": to_data(error.record)})
            raise error from exc
        except ContractError as exc:
            RunStore(self.directory / call_tag).json("failure.json", {"error": to_data(exc.record)})
            raise
