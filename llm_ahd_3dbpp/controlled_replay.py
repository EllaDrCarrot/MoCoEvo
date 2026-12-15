"""Four-way, same-prefix module interventions for observed G/S interactions.

These comparisons describe behavior under fixed inputs and module versions. They do
not by themselves prove that a module caused a failure on unseen instances.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .metrics import objective_spec

from .artifacts import RunStore
from .config import settings
from .evaluation import _resolve_eval_workers, evaluate_pool, verify_trace
from .problems.packing_replay_evidence import describe_comparison


def fixed_prefix(instance, source_traces, step_index, config):
    """Validate a real prefix and stop immediately before the chosen online step."""
    if type(step_index) is not int or not 0 <= step_index < len(instance["items"]):
        raise ValueError("step_index must identify an item in the instance")
    prefix = [row for row in source_traces if row["step_index"] < step_index]
    if len(prefix) != step_index or any(row["step_index"] != i or row["selected"] is None
                                        for i, row in enumerate(prefix)):
        raise ValueError("Source trajectory does not contain a complete placement prefix")
    if prefix:
        env = verify_trace(instance, prefix, settings(config)[0])
        if env.done or env.view().step_index != step_index:
            raise ValueError("Source prefix terminates before the intervention")
    return prefix


def factorial_replay(store, instance, config, base, alternative, source_traces,
                     step_index, height_penalty):
    """Run G0S0, G1S0, G0S1, G1S1 from an identical, verified state."""
    prefix = fixed_prefix(instance, source_traces, step_index, config)
    root = RunStore(Path(store))
    combos = {
        "G0S0": base,
        "G1S0": {"generator": alternative["generator"], "scorer": base["scorer"]},
        "G0S1": {"generator": base["generator"], "scorer": alternative["scorer"]},
        "G1S1": alternative,
    }
    measured, runs = {}, {}
    workers = _resolve_eval_workers(config, len(combos))
    if workers == 1:
        for label, programs in combos.items():
            case = evaluate_pool(RunStore(root.path / label), [instance], config, programs,
                                 height_penalty, split=instance["split"],
                                 prefixes={instance["instance_id"]: prefix}, max_workers=1)[0]
            measured[label] = case["metrics"]
            runs[label] = case
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                label: pool.submit(
                    evaluate_pool, RunStore(root.path / label), [instance], config, programs,
                    height_penalty, instance["split"], {instance["instance_id"]: prefix}, 1
                )
                for label, programs in combos.items()
            }
            for label in combos:
                case = futures[label].result()[0]
                measured[label] = case["metrics"]
                runs[label] = case
    values = {label: row["objective"] for label, row in measured.items()}
    valid = all(row["valid_execution"] and row["objective"] is not None
                for row in measured.values())
    summary = {"instance_id": instance["instance_id"], "step_index": step_index,
               "objective": objective_spec(height_penalty),
               "fixed_prefix_steps": len(prefix), "scores": measured,
               "interaction_valid": valid,
               "effect_generator_given_base_scorer": values["G1S0"]-values["G0S0"] if all(measured[k]["valid_execution"] and values[k] is not None for k in ("G0S0", "G1S0")) else None,
               "effect_scorer_given_base_generator": values["G0S1"]-values["G0S0"] if all(measured[k]["valid_execution"] and values[k] is not None for k in ("G0S0", "G0S1")) else None,
               "interaction": (values["G1S1"]-values["G1S0"]-values["G0S1"]+values["G0S0"])
                              if valid else None}
    summary["comparisons"] = [
        describe_comparison("generator", "G0S0", "G1S0", runs, step_index),
        describe_comparison("scorer", "G0S0", "G0S1", runs, step_index),
    ]
    root.json("factorial_summary.json", summary)
    return summary
