"""Gate the existing run_episode before G calls; never duplicate packing logic."""
import json
from math import prod
import os
import sys
from time import perf_counter

from runtime import Bundle
from measurements import DecisionTimer, observe_environment
from llm_ahd_3dbpp.config import settings
from llm_ahd_3dbpp.domain import to_data
from llm_ahd_3dbpp.evaluation import run_episode
from llm_ahd_3dbpp.execution.worker import InWorkerExecutor


class SessionClosed(BaseException):
    pass


def emit(message):
    message["worker_pid"] = os.getpid()
    print(json.dumps(message, ensure_ascii=False, allow_nan=False), flush=True)


def snapshot(state, item, done=False, reason=None):
    data = to_data(state)
    data["current_item"] = to_data(item)
    data["utilization"] = sum(prod(p["oriented_size"]) for p in data["placed_items"]) / prod(data["bin_size"])
    data.update(done=done, termination_reason=reason)
    return data


class GatedExecutor:
    def __init__(self, inner):
        self.inner = inner
        self.pending = None
        self.timer = DecisionTimer()

    def finish_step(self, after):
        pending = self.pending
        if pending is None:
            return None
        placed = after["placed_items"]
        selected = placed[-1] if len(placed) > pending["state_before"]["step_index"] else None
        top_candidates = pending.get("top_candidates", [])
        if selected is not None and top_candidates:
            sel_pos = selected["position"]
            sel_sz = selected["oriented_size"]
            for c in top_candidates:
                c["is_selected"] = (c["position"] == sel_pos and c["oriented_size"] == sel_sz)
        row = {
            "step_index": pending["state_before"]["step_index"], "item": pending["item"],
            "selected": selected, "raw_candidates": pending.get("raw_candidates", 0),
            "legal_candidates": pending.get("legal_candidates", 0),
            "top_candidates": top_candidates,
            "state_after": after, "observed_ms": (perf_counter() - pending["started"]) * 1000,
            "timing": {**pending["timing"], **self.timer.result()},
        }
        self.pending = None
        return row

    def call(self, role, state, item, config_or_candidates, goal=None):
        if role == "generator":
            current = snapshot(state, item)
            previous = self.finish_step(current)
            emit({"event": "ready" if previous is None else "step", "snapshot": current, "step": previous})
            # The original evaluator has reached this state. No next G/S call
            # happens until the user explicitly advances this one item.
            line = sys.stdin.readline()
            if not line or json.loads(line).get("op") != "next":
                raise SessionClosed()
            self.pending = {"state_before": to_data(state), "item": to_data(item), "started": perf_counter()}
            self.pending["timing"] = {"generator_call_ms": None, "scorer_call_ms": None,
                                      "generator_executor_ms": None, "scorer_executor_ms": None,
                                      "generator_invocations": 0, "scorer_invocations": 0}
        if role == "scorer":
            self.pending["legal_candidates"] = len(config_or_candidates)
        if role == "generator":
            self.timer.begin()
        output, measured = self.inner.call(role, state, item, config_or_candidates, goal)
        self.pending["timing"].update({f"{role}_call_ms": measured["call_seconds"] * 1000,
                                      f"{role}_executor_ms": measured["wall_seconds"] * 1000,
                                      f"{role}_invocations": measured["function_invocations"]})
        if role == "generator":
            self.pending["raw_candidates"] = len(output)
        elif role == "scorer" and isinstance(output, (list, tuple)) and len(output) == len(config_or_candidates):
            scored = []
            for idx, (cand, sc) in enumerate(zip(config_or_candidates, output)):
                try:
                    val = float(sc)
                except (TypeError, ValueError):
                    continue
                if val != val or val in (float("inf"), float("-inf")):
                    continue
                cdata = to_data(cand)
                pos = list(cdata["position"])
                sz = list(cdata["oriented_size"])
                scored.append({
                    "rank_key": (-val, pos[2], pos[1], pos[0], sz, idx),
                    "position": pos,
                    "oriented_size": sz,
                    "score": round(val, 5),
                    "is_selected": False,
                })
            scored.sort(key=lambda r: r["rank_key"])
            self.pending["top_candidates"] = [
                {k: v for k, v in r.items() if k != "rank_key"} for r in scored[:6]
            ]
        return output, measured


def main():
    bundle = Bundle()
    case_id = sys.argv[1]
    policy_id = sys.argv[2] if len(sys.argv) > 2 else "default"
    instance = bundle.instance(case_id)
    programs, _, pair_id, _ = bundle.resolve_policy(policy_id)
    protocol, generator, goal, execution = settings(bundle.config)
    inner = InWorkerExecutor(programs, execution, generator.max_candidates)
    gate = GatedExecutor(inner)
    try:
        with observe_environment(gate.timer):
            result, traces = run_episode(instance, protocol, generator, goal, gate, pair_id)
        # All final state and full traces come from the unmodified evaluator.
        last_state = to_data(traces[-1].state_after) if traces else {
            "bin_size": instance["bin_size"], "placed_items": [], "step_index": 0, "current_height": 0,
        }
        last_state.update(current_item=None, done=True, termination_reason=result.termination_reason,
                          utilization=result.packing_progress["placed_volume"] / prod(instance["bin_size"]))
        emit({"event": "complete", "snapshot": last_state, "step": gate.finish_step(last_state),
              "result": to_data(result), "traces": to_data(traces)})
    except SessionClosed:
        pass
    except Exception as exc:
        emit({"event": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        inner.close()


if __name__ == "__main__":
    main()
