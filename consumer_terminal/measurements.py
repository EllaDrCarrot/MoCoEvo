"""Prototype-only observation and a fixed four-case development pilot."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import math
import os
import platform
import re
import sys
from time import perf_counter_ns


DEFINITIONS = {
    "version": "local-observation-v1",
    "generator_call_ms": "Existing executor primary G invocation call_seconds * 1000, including unchanged timeout-watchdog wrapper overhead; excludes determinism repeat and executor setup/output validation. Not pure function-body CPU time.",
    "scorer_call_ms": "Existing executor primary S invocation call_seconds * 1000, including timeout watchdog and input-mutation check overhead; null when S was not called. Not pure function-body CPU time.",
    "generator_executor_ms": "Existing executor wall_seconds * 1000; includes setup, sandbox/output checks and any determinism repeat.",
    "scorer_executor_ms": "Same boundary for S; null when not called.",
    "decision_ms": "Dedicated worker: immediately before the G executor call to immediately after original environment commit/stop returns. Includes G/S, executor checks/repeats, deduplication, geometry validation, tie-break and commit. Excludes human wait, worker startup, HTTP/IPC, step trace serialization and final episode replay.",
    "request_ms": "Browser: before fetch to after response.json; includes HTTP, worker transport, trace/response handling, and final replay on the terminal step.",
    "render_js_ms": "Browser synchronous render() execution after response JSON; DOM/SVG construction only, not actual paint.",
    "ui_response_ms": "Browser step handler entry to second requestAnimationFrame after scene DOM update: a paint-opportunity proxy, not physical screen presentation. Null if hidden or frame callbacks time out.",
    "legacy_observed_ms": "Previous prototype observed_ms boundary, retained only as a diagnostic; includes trace handling/final replay. Do not use as decision_ms.",
    "episode_seconds": "Original evaluator value includes user/automation waiting; unsuitable for latency comparison.",
}


class DecisionTimer:
    def __init__(self, clock=perf_counter_ns):
        self.clock = clock
        self.started = None
        self.completed = None

    def begin(self):
        self.completed = None
        self.started = self.clock()

    def finish(self, endpoint):
        ended = self.clock()
        if self.started is not None and self.completed is None:
            self.completed = {"decision_ms": (ended - self.started) / 1_000_000,
                              "decision_endpoint": endpoint}

    def result(self):
        if self.completed is None:
            raise RuntimeError("Decision timer did not reach the environment commit/stop boundary.")
        return dict(self.completed)


@contextmanager
def observe_environment(timer):
    # Only this private, single-episode worker changes its imported class binding.
    # All state changes and checks delegate to the original implementation.
    from llm_ahd_3dbpp import evaluation
    original = evaluation.OnlineEnvironment
    active = []

    class ObservedEnvironment(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._observed_commit_depth = 0
            if not active:
                active.append(self)

        def commit(self, candidate):
            self._observed_commit_depth += 1
            try:
                result = super().commit(candidate)
            finally:
                self._observed_commit_depth -= 1
            if active[0] is self:
                timer.finish("commit")
            return result

        def stop(self, reason):
            result = super().stop(reason)
            if active[0] is self and not self._observed_commit_depth:
                timer.finish("stop")
            return result

    evaluation.OnlineEnvironment = ObservedEnvironment
    try:
        yield
    finally:
        evaluation.OnlineEnvironment = original


def pilot_plan(bundle):
    selected = []
    seen = set()
    for row in bundle.cases:
        if row["family"] not in seen:
            selected.append({"instance_id": row["instance_id"], "family": row["family"]})
            seen.add(row["family"])
    if len(selected) != 4:
        raise ValueError("Development smoke pilot requires exactly 4 cases (1 per family).")
    return {"kind": "development_smoke_pilot", "selection": "First case per family in the existing 16-case development bundle, in manifest order; no score selection.",
            "cases": selected, "repetitions": 1, "warmup": "none; first decisions and determinism repeats retained and flagged",
            "full_performance_experiment": False, "definitions": DEFINITIONS}


def device_info():
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {"cpu": cpu, "logical_cpu_count": os.cpu_count(), "os": platform.platform(),
            "python": sys.version, "python_executable": sys.executable,
            "clock": "time.perf_counter_ns (worker), performance.now (browser)",
            "background_load": "not controlled; development-machine diagnostic only",
            "power_mode": "not controlled/recorded automatically"}


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "median": None, "p95": None, "max": None}

    def quantile(p):
        index = (len(values) - 1) * p
        lo = math.floor(index)
        return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (index - lo)

    return {"n": len(values), "median": quantile(.5), "p95": quantile(.95), "max": values[-1]}


def latency_report(bundle, session_ids, client):
    from runtime import HERE, write_json
    plan = pilot_plan(bundle)
    if len(session_ids) != 4 or len(set(session_ids)) != 4:
        raise ValueError("Latency pilot report requires exactly 4 distinct sessions (1 per family).")
    rows, cases = [], []
    for sid, case in zip(session_ids, plan["cases"]):
        if not isinstance(sid, str) or not re.fullmatch(r"[0-9a-f]{32}", sid):
            raise ValueError("Invalid local session identifier.")
        directory = HERE / "artifacts" / "sessions" / sid
        episode = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
        timings = json.loads((directory / "client_timings.json").read_text(encoding="utf-8"))
        if not episode["complete"] or episode["instance_id"] != case["instance_id"] or episode["program_ids"] != bundle.program_ids:
            raise ValueError("Pilot session does not match the fixed development manifest or default frozen policy.")
        by_revision = {r["revision"]: r for r in timings}
        if set(by_revision) != set(range(1, len(episode["steps"]) + 1)):
            raise ValueError("Client UI timings do not cover all executed steps.")
        for index, step in enumerate(episode["steps"]):
            ui = by_revision[index + 1]
            rows.append({"instance_id": case["instance_id"], "family": case["family"], "session_id": sid,
                         "revision": index + 1, "first_decision": index == 0,
                         "terminal_step": index == len(episode["steps"]) - 1,
                         "selected": step["selected"] is not None, **step["timing"],
                         **{k: v for k, v in ui.items() if k != "revision"}})
        cases.append({**case, "session_id": sid, "decisions": len(episode["steps"]),
                      "placed": episode["result"]["packing_progress"]["placed_count"],
                      "termination_reason": episode["result"]["termination_reason"]})
    fields = ("generator_call_ms", "scorer_call_ms", "generator_executor_ms", "scorer_executor_ms",
              "decision_ms", "request_ms", "render_js_ms", "ui_response_ms")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = HERE / "artifacts" / ("latency_pilot_" + stamp)
    directory.mkdir(parents=True)
    report = {"schema_version": "1.0", "status": "completed", "created_utc": stamp,
              "kind": "local_latency_development_smoke", "full_performance_experiment": False,
              "plan": plan, "device": device_info(), "browser": client,
              "program_ids": bundle.program_ids, "config": bundle.config,
              "case_count": len(cases), "decision_count": len(rows), "cases": cases,
              "valid_ui_count": sum(r["ui_valid"] for r in rows),
              "statistics_ms": {k: distribution([r[k] for r in rows]) for k in fields},
              "quantile_method": "linear interpolation at (n-1)*p; pooled steps from four different cases, not independent repeats",
              "memory_sampling": "disabled in latency pass; measured separately",
              "scope": "One pass, four development instances, no warmup. Includes first-use overhead and unchanged determinism repeats. Not an edge-device or formal benchmark result.",
              "artifacts_directory": str(directory)}
    write_json(directory / "report.json", report)
    write_json(directory / "steps.json", rows)
    with (directory / "steps.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(HERE / "artifacts" / "latency_pilot_latest.json", report)
    return report
