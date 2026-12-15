"""Task-specific hooks for instance generation and evidence extraction."""

from importlib import import_module
from math import prod
from pathlib import Path
from typing import Protocol

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from llm_ahd_3dbpp.config import load_config, settings
from llm_ahd_3dbpp.problems.packing import PackingProblem
from .instances import FAMILIES, construct, mutate, novelty
from .counterexamples import (
    forced_reference_action_probe,
    local_oracle_counterexample,
    relative_counterexample,
)


class InstanceProblem(Protocol):
    roles: tuple[str, ...]

    def validate_distribution(self, limits): ...
    def load_task(self, path): ...
    def protocol(self, task): ...
    def prompt_protocol(self, task): ...
    def render_prompt(self, **context) -> str: ...
    def parse_recipe(self, text): ...
    def mutate(self, parent, rng, limits): ...
    def construct(self, recipe, limits, protocol, name): ...
    def witness_payload(self, witness): ...
    def evaluate(self, store, instance, solvers, task, penalty): ...
    def counterexample(self, target_case, reference_case, target, reference): ...
    def novelty(self, descriptor, archive): ...
    def probe(self, store, instance, task, programs, case, counterexample, penalty): ...
    def stable(self, original, repeated): ...
    def compact_history(self, records, target): ...


class PackingInstanceProblem:
    """The current online 3D packing generator and trusted verifier."""

    roles = PackingProblem.roles

    def validate_distribution(self, limits):
        if len(limits["bin_size"]) != 3 or any(type(x) is not int or x < 1 for x in limits["bin_size"]):
            raise ValueError("bin_size must contain three positive integers")
        if not 2 <= limits["min_items"] <= limits["max_items"] or limits["min_side"] < 1 or limits["max_aspect"] < 1:
            raise ValueError("invalid distribution bounds")
        families = limits.get("families")
        if families is not None:
            if (not isinstance(families, list) or not families or
                    any(f not in FAMILIES for f in families) or len(set(families)) != len(families)):
                raise ValueError(f"families must be a nonempty distinct subset of {FAMILIES}")
        bounds = limits.get("family_item_bounds")
        if bounds is not None:
            if not isinstance(bounds, dict):
                raise ValueError("family_item_bounds must be an object")
            for fam, pair in bounds.items():
                if (fam not in FAMILIES or not isinstance(pair, list) or len(pair) != 2 or
                        any(type(v) is not int for v in pair) or not 2 <= pair[0] <= pair[1]):
                    raise ValueError(f"invalid family_item_bounds for {fam!r}")

    def load_task(self, path):
        return load_config(path)

    def protocol(self, task):
        return settings(task)[0]

    def prompt_protocol(self, task):
        return task["protocol"]

    def render_prompt(self, **context):
        template = Environment(loader=FileSystemLoader(Path(__file__).parent / "prompts"),
                               undefined=StrictUndefined).get_template("instance.jinja2")
        return template.render(**context)

    def parse_recipe(self, text):
        from .pipeline import parse_recipe
        return parse_recipe(text)

    def mutate(self, parent, rng, limits):
        return mutate(parent, rng, limits)

    def construct(self, recipe, limits, protocol, name):
        return construct(recipe, limits, protocol, name)

    def witness_payload(self, witness):
        return {"scope": "offline feasible layout; not an online performance guarantee", "placements": witness}

    def upper_bound(self, instance):
        bin_vol = prod(instance["bin_size"])
        total_vol = sum(prod(it["size"]) for it in instance["items"])
        return min(1.0, total_vol / bin_vol) if bin_vol > 0 else 0.0

    def evaluate(self, store, instance, solvers, task, penalty):
        from .pipeline import evaluate
        return evaluate(store, instance, solvers, task, penalty)

    def evaluate_batch(self, batch_store, batch_entries, solvers, task, penalty):
        from .pipeline import evaluate_batch
        return evaluate_batch(batch_store, batch_entries, solvers, task, penalty)

    def counterexample(self, target_case, reference_case, target, reference):
        return relative_counterexample(target_case, reference_case, target, reference)

    def self_counterexample(self, store, instance, task, target_programs, target_case,
                            target_name, penalty, *, max_steps=3, probe_candidates=512, min_gain=0.01):
        return local_oracle_counterexample(
            store, instance, task, target_programs, target_case, target_name, penalty,
            max_steps=max_steps, probe_candidates=probe_candidates, min_gain=min_gain,
        )

    def novelty(self, descriptor, archive):
        return novelty(descriptor, archive)

    def probe(self, store, instance, task, programs, case, counterexample, penalty):
        return forced_reference_action_probe(store, instance, task, programs, case, counterexample, penalty)

    def stable(self, original, repeated):
        return all(repeated[n]["valid_execution"] and
                   abs(repeated[n]["objective"] - metric["objective"]) < 1e-10 and
                   repeated[n]["placed_count"] == metric["placed_count"] for n, metric in original.items())

    def compact_history(self, records, target):
        from .pipeline import compact_history
        return compact_history(records, target)


def get_instance_problem(spec=None) -> InstanceProblem:
    """Load the built-in packing adapter or trusted project code module:factory."""
    if spec is None or spec == "packing_3d":
        return PackingInstanceProblem()
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(f"Unknown instance problem {spec!r}; use packing_3d or module:factory")
    module_name, factory_name = spec.split(":", 1)
    if not module_name or not factory_name:
        raise ValueError("Instance problem adapter must be module:factory")
    return getattr(import_module(module_name), factory_name)()
