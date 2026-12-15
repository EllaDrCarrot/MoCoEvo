"""Problem adapters used by the generic program-search orchestrator."""

from importlib import import_module
from .base import ProblemAdapter


def get_problem(spec=None) -> ProblemAdapter:
    """Resolve a named built-in problem or an explicit ``module:factory`` adapter.

    The adapter path is trusted project code and must be importable on resume.
    A missing spec denotes the legacy online 3D packing problem.
    """
    if spec is None or spec == "packing_3d":
        from .packing import PackingProblem
        return PackingProblem()
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(f"Unknown problem {spec!r}; use packing_3d or module:factory")
    module_name, factory_name = spec.split(":", 1)
    if not module_name or not factory_name:
        raise ValueError("Problem adapter must be module:factory")
    factory = getattr(import_module(module_name), factory_name)
    return factory()
