"""Local session transport. All packing decisions remain in the existing evaluator."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Lock, Thread
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_ahd_3dbpp.config import load_instance, settings
from llm_ahd_3dbpp.domain import digest, program_id
from measurements import DEFINITIONS


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class Bundle:
    def __init__(self):
        self.manifest = json.loads((HERE / "bundle.json").read_text(encoding="utf-8"))
        self.config = json.loads((HERE / "policy" / "config.json").read_text(encoding="utf-8"))
        settings(self.config)
        self.programs = {r: HERE / "policy" / f"{r}.py" for r in ("generator", "scorer")}
        self.program_ids = {r: program_id(p.read_text(encoding="utf-8")) for r, p in self.programs.items()}
        if self.program_ids != self.manifest["program_ids"]:
            raise ValueError("Frozen G/S program digests do not match bundle.json. Restore snapshot before launch.")
        self.pair_id = digest(self.program_ids)
        self.cases = self.manifest["cases"]
        self.case_map = {row["instance_id"]: row for row in self.cases}

        # Optional unseen non-800 showcase cases (strictly disjoint from Disjoint-800).
        unseen_path = HERE / "unseen_cases" / "catalog.json"
        if unseen_path.exists():
            unseen_data = json.loads(unseen_path.read_text(encoding="utf-8"))
            self.unseen_cases = unseen_data.get("cases", [])
        else:
            self.unseen_cases = []
        self.all_case_map = {**self.case_map, **{row["instance_id"]: row for row in self.unseen_cases}}

        # Optional multi-policy local frozen catalog (zero LLM calls).
        policy_catalog_path = HERE / "policies" / "catalog.json"
        if policy_catalog_path.exists():
            self.policies = json.loads(policy_catalog_path.read_text(encoding="utf-8")).get("policies", [])
        else:
            self.policies = [{
                "id": "default",
                "name": self.manifest["algorithm"],
                "short_name": "MoCoEvo Prototype",
                "category": "MoCoEvo",
                "backbone": "DeepSeek-4.1-flash",
                "val560": 0.75471,
                "badge": "Verified Default",
                "source": self.manifest["source_run"],
                "generator_path": "policy/generator.py",
                "scorer_path": "policy/scorer.py",
                "program_ids": self.program_ids,
                "pair_id": self.pair_id,
            }]
        self.policy_map = {p["id"]: p for p in self.policies}

    def resolve_policy(self, policy_id="default"):
        pid = policy_id or "default"
        if pid not in self.policy_map:
            raise ValueError(f"Unknown local policy: {pid}")
        meta = self.policy_map[pid]
        programs = {
            "generator": HERE / meta["generator_path"],
            "scorer": HERE / meta["scorer_path"],
        }
        actual_ids = {r: program_id(p.read_text(encoding="utf-8")) for r, p in programs.items()}
        if "program_ids" in meta and actual_ids != meta["program_ids"]:
            raise ValueError(f"Frozen program digest mismatch for policy '{pid}'.")
        return programs, actual_ids, digest(actual_ids), meta

    def instance(self, case_id):
        if case_id not in self.all_case_map:
            raise ValueError(f"Case '{case_id}' is not in the local manifest.")
        row = self.all_case_map[case_id]
        split = "eval" if row.get("unseen_non800") else "dev"
        return load_instance(HERE / row["path"], split)

    def public_info(self):
        return {
            "algorithm": self.manifest["algorithm"],
            "source_run": self.manifest.get("source_run", "exported_frozen_policy"),
            "pair_id": self.pair_id,
            "protocol": self.config["protocol"],
            "service_pid": os.getpid(),
            "measurement_definitions": DEFINITIONS,
            "default_policy_id": "default",
            "policies": [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "short_name": p["short_name"],
                    "category": p["category"],
                    "backbone": p["backbone"],
                    "val560": p.get("val560"),
                    "badge": p.get("badge", ""),
                    "pair_id": p["pair_id"],
                }
                for p in self.policies
            ],
            "unseen_cases": [
                {
                    "instance_id": c["instance_id"],
                    "family": c["family"],
                    "label": c.get("label", c["instance_id"]),
                    "summary": c.get("summary", ""),
                    "unseen_non800": True,
                }
                for c in self.unseen_cases
            ],
            "cases": [{"instance_id": c["instance_id"], "family": c["family"]} for c in self.cases],
        }


class Session:
    def __init__(self, bundle, case_id, policy_id="default"):
        self.id = uuid4().hex
        self.case_id = case_id
        self.policy_id = policy_id or "default"
        self.bundle = bundle
        _, self.program_ids, self.pair_id, self.policy_meta = bundle.resolve_policy(self.policy_id)
        self.directory = HERE / "artifacts" / "sessions" / self.id
        self.directory.mkdir(parents=True)
        self.lock = Lock()
        self.queue = Queue()
        self.revision = 0
        self.steps = []
        self.client_timings = {}
        self.completed = None
        self.closed = False
        self.stderr = (self.directory / "worker.stderr.log").open("w", encoding="utf-8")
        # Do not forward API credentials to the local algorithm process.
        keep = {"SYSTEMROOT", "WINDIR", "PATH", "COMSPEC", "SYSTEMDRIVE", "TEMP", "TMP"}
        env = {k: v for k, v in os.environ.items() if k.upper() in keep}
        env.update(PYTHONPATH=str(ROOT), PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8",
                   PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        self.process = subprocess.Popen(
            [sys.executable, str(HERE / "worker.py"), case_id, self.policy_id], cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
            text=True, encoding="utf-8", bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            message = self._receive()
            if message["event"] not in ("ready", "complete"):
                raise RuntimeError("Local worker failed to initialize.")
            self._accept(message)
        except Exception:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                self.queue.put(json.loads(line))
        except (OSError, ValueError) as exc:
            self.queue.put({"event": "error", "message": str(exc)})
        finally:
            self.queue.put(None)

    def _receive(self):
        try:
            message = self.queue.get(timeout=120)
        except Empty:
            raise RuntimeError("Local worker did not respond within timeout. Please restart session.") from None
        if message is None:
            raise RuntimeError("Local worker exited unexpectedly. Inspect worker.stderr.log for details.")
        if message.get("event") == "error":
            raise RuntimeError(message["message"])
        return message

    def _accept(self, message):
        # Windows venv python.exe may be a redirector with a different PID.
        # Memory must target the interpreter that actually runs G/S.
        self.worker_pid = message["worker_pid"]
        self.snapshot = message["snapshot"]
        if message.get("step") is not None:
            self.steps.append(message["step"])
        if message["event"] == "complete":
            self.completed = message
            self.process.wait(timeout=10)
            write_json(self.directory / "episode.json", self.export())

    def state(self):
        return {
            "session_id": self.id, "case_id": self.case_id,
            "policy_id": self.policy_id, "policy_name": self.policy_meta["name"],
            "policy_short": self.policy_meta["short_name"],
            "revision": self.revision,
            "snapshot": self.snapshot, "last_step": self.steps[-1] if self.steps else None,
            "history": self.steps, "done": self.completed is not None, "closed": self.closed,
            "worker_pid": self.worker_pid,
        }

    def _step_unlocked(self):
        if self.completed is not None:
            return
        self.process.stdin.write('{"op":"next"}\n')
        self.process.stdin.flush()
        try:
            self._accept(self._receive())
        except Exception:
            self.close()
            raise
        self.revision += 1

    def step(self, revision):
        with self.lock:
            if revision != self.revision:
                raise ValueError("Session state changed concurrently; duplicate step request ignored.")
            if self.closed:
                raise ValueError("Session is closed. Start a new session to continue.")
            self._step_unlocked()
            return self.state()

    def run_to_end(self, revision, max_steps=None):
        with self.lock:
            if revision != self.revision:
                raise ValueError("Session state changed concurrently; fast-forward request ignored.")
            if self.closed:
                raise ValueError("Session is closed. Start a new session to continue.")
            steps_run = 0
            while self.completed is None and not self.closed:
                if max_steps is not None and steps_run >= max_steps:
                    break
                self._step_unlocked()
                steps_run += 1
            return self.state()

    def record_client_timing(self, data):
        with self.lock:
            revision = data["revision"]
            if type(revision) is not int or not 1 <= revision <= self.revision:
                raise ValueError("Client timing must reference a completed step revision.")
            fields = ("request_ms", "render_js_ms", "ui_response_ms")
            row = {"revision": revision}
            for key in fields:
                value = data.get(key)
                if value is None and key == "ui_response_ms":
                    row[key] = None
                elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("Client timing values must be finite non-negative milliseconds.")
                else:
                    row[key] = value
            row["ui_valid"] = data.get("ui_valid") is True and row["ui_response_ms"] is not None
            if not row["ui_valid"]:
                row["ui_response_ms"] = None
            row["visibility"] = str(data.get("visibility", "unknown"))[:40]
            row["invalid_reason"] = str(data.get("invalid_reason", ""))[:120]
            self.client_timings[revision] = row
            write_json(self.directory / "client_timings.json", list(self.client_timings.values()))
            if self.completed:
                write_json(self.directory / "episode.json", self.export())
            return {"saved": True, "revision": revision}

    def export(self):
        return {
            "schema_version": "1.0", "kind": "consumer_terminal_functional_session",
            "session_id": self.id, "instance_id": self.case_id,
            "policy_id": self.policy_id,
            "algorithm": self.policy_meta["name"] if self.policy_id != "default" else self.bundle.manifest["algorithm"],
            "program_ids": self.program_ids, "config": self.bundle.config,
            "provider_calls": 0, "complete": self.completed is not None,
            "steps": self.steps,
            "client_timings": list(self.client_timings.values()),
            "measurement_definitions": DEFINITIONS,
            "result": self.completed["result"] if self.completed else None,
            "traces": self.completed["traces"] if self.completed else [],
            "timing_note": "Local diagnostic telemetry; field boundaries are defined in measurement_definitions. Decision latency is separated from UI response; episode_seconds includes interactive user wait.",
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                self.process.stdin.write('{"op":"close"}\n')
                self.process.stdin.flush()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        except (OSError, ValueError):
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=5)
        finally:
            for stream in (self.process.stdin, self.process.stdout):
                if stream:
                    stream.close()
            self.stderr.close()


class Terminal:
    def __init__(self):
        self.bundle = Bundle()
        self.current = None
        self.lock = Lock()

    def start(self, case_id, policy_id="default"):
        if case_id not in self.bundle.all_case_map:
            raise ValueError("Please select a valid instance from the local catalog.")
        with self.lock:
            if self.current:
                self.current.close()
            self.current = Session(self.bundle, case_id, policy_id=policy_id)
            return self.current.state()

    def session(self, session_id):
        if self.current is None or self.current.id != session_id:
            raise ValueError("This session has expired or been replaced. Start a new session.")
        return self.current

    def compare(self, case_id, policy_ids):
        """Run deterministic offline comparison of local policies on one instance (zero LLM calls)."""
        from llm_ahd_3dbpp.evaluation import run_episode
        from llm_ahd_3dbpp.execution.worker import InWorkerExecutor
        from time import perf_counter

        instance = self.bundle.instance(case_id)
        cfg = json.loads(json.dumps(self.bundle.config))
        cfg["execution"]["check_determinism"] = False
        protocol, generator, goal, execution = settings(cfg)
        vol = math.prod(instance["bin_size"])
        results = []
        for pid in policy_ids:
            programs, _, pair_id, meta = self.bundle.resolve_policy(pid)
            executor = InWorkerExecutor(programs, execution, generator.max_candidates)
            try:
                t0 = perf_counter()
                res, traces = run_episode(instance, protocol, generator, goal, executor, pair_id)
                elapsed_ms = (perf_counter() - t0) * 1000.0
                prog = res.packing_progress
                util = prog["placed_volume"] / vol
                results.append({
                    "policy_id": pid,
                    "name": meta["name"],
                    "short_name": meta["short_name"],
                    "category": meta["category"],
                    "val560": meta.get("val560"),
                    "utilization": round(util, 6),
                    "placed_count": prog["placed_count"],
                    "total_count": prog["total_count"],
                    "decisions": len(traces),
                    "avg_step_ms": round(elapsed_ms / max(1, len(traces)), 2),
                    "termination_reason": str(res.termination_reason),
                    "valid": res.evaluation.geometry_status == "passed",
                })
            finally:
                executor.close()
        return {"case_id": case_id, "bin_size": instance["bin_size"], "results": results}

    def close(self):
        if self.current:
            self.current.close()
