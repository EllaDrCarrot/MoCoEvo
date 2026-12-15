"""Deterministic AST policy, SafeRNG wrapper, and subprocess timeout sandbox for LLM instance constructors."""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, pstdev
import subprocess
import sys

from llm_ahd_3dbpp.domain import ProtocolConfig
from .instances import _build_stream_witness

ALLOWED_MODULES = {"math", "itertools"}
FORBIDDEN_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "input", "breakpoint", "help", "type", "object", "id", "hash",
}
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if level != 0 or name not in ALLOWED_MODULES:
        raise ImportError(f"Disallowed module import: {name!r}")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs, "all": all, "any": bool and any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "filter": filter, "float": float, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "next": next, "pow": pow, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "Exception": Exception, "ValueError": ValueError,
    "TypeError": TypeError, "RuntimeError": RuntimeError, "ZeroDivisionError": ZeroDivisionError,
}


class SafeRNG:
    """Deterministic RNG facade preventing raw state access or global entropy."""

    def __init__(self, seed: int):
        self._rng = random.Random(int(seed))

    def random(self) -> float:
        return self._rng.random()

    def uniform(self, a: float, b: float) -> float:
        return self._rng.uniform(float(a), float(b))

    def randint(self, a: int, b: int) -> int:
        return self._rng.randint(int(a), int(b))

    def randrange(self, start: int, stop: int | None = None, step: int = 1) -> int:
        if stop is None:
            return self._rng.randrange(int(start))
        return self._rng.randrange(int(start), int(stop), int(step))

    def choice(self, seq):
        return self._rng.choice(seq)

    def choices(self, population, weights=None, *, cum_weights=None, k: int = 1):
        return self._rng.choices(population, weights=weights, cum_weights=cum_weights, k=int(k))

    def sample(self, population, k: int):
        return self._rng.sample(population, int(k))

    def shuffle(self, x: list) -> None:
        self._rng.shuffle(x)

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        return self._rng.gauss(float(mu), float(sigma))


def check_constructor_source(code: str) -> None:
    """Static check enforcing pure deterministic parameter_space(limits) and build_instance(rng, params, limits)."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Empty constructor code")
    try:
        tree = ast.parse(code)
        compile(tree, "<constructor_policy>", "exec")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error at line {exc.lineno}: {exc.msg}") from exc

    for node in tree.body:
        is_doc = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        if not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)) and not is_doc:
            raise ValueError(f"Line {node.lineno}: Only imports, functions and docstrings allowed at top level")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.Yield, ast.YieldFrom)):
            raise ValueError(f"Line {node.lineno}: Forbidden construct ({type(node).__name__})")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise ValueError(f"Line {node.lineno}: Forbidden identifier {node.id!r}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(f"Line {node.lineno}: Private attribute {node.attr!r} is forbidden")
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise ValueError(f"Line {node.lineno}: Attribute mutation is forbidden")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_MODULES:
                    raise ValueError(f"Line {node.lineno}: Only math and itertools imports are allowed, got {alias.name!r}")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_MODULES or any(a.name == "*" or a.name.startswith("_") for a in node.names):
                raise ValueError(f"Line {node.lineno}: Disallowed from-import {ast.unparse(node)}")
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                raise ValueError(f"Line {node.lineno}: Decorators are not allowed")
            for default_val in node.args.defaults + [v for v in node.args.kw_defaults if v is not None]:
                try:
                    ast.literal_eval(default_val)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Line {node.lineno}: Function defaults must be literals") from exc

    required = {"parameter_space": ["limits"], "build_instance": ["rng", "params", "limits"]}
    found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in required}
    for req_name, req_args in required.items():
        if req_name not in found:
            raise ValueError(f"Missing required function: def {req_name}({', '.join(req_args)})")
        fn = found[req_name]
        args = [a.arg for a in fn.args.args]
        if args != req_args or fn.args.posonlyargs or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or fn.args.defaults:
            raise ValueError(f"Function {req_name} must have exact signature: def {req_name}({', '.join(req_args)})")


def validate_parameter_space(space: dict) -> dict:
    """Validate and canonicalize constructor-declared parameter schema."""
    if not isinstance(space, dict) or len(space) > 10:
        raise ValueError("parameter_space(limits) must return a dict with at most 10 parameters")
    cleaned = {}
    for name, spec in space.items():
        if not isinstance(name, str) or not name.isidentifier() or name in ("seed", "constructor_id"):
            raise ValueError(f"Invalid parameter name {name!r}")
        if not isinstance(spec, dict) or "type" not in spec:
            raise ValueError(f"Parameter {name!r} must specify a dict with 'type'")
        ptype = spec["type"]
        if ptype == "int":
            lo, hi = int(spec["min"]), int(spec["max"])
            if lo > hi:
                raise ValueError(f"Parameter {name!r}: min > max")
            default = int(spec.get("default", (lo + hi) // 2))
            cleaned[name] = {"type": "int", "min": lo, "max": hi, "default": max(lo, min(hi, default))}
        elif ptype == "float":
            lo, hi = float(spec["min"]), float(spec["max"])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError(f"Parameter {name!r}: invalid float bounds")
            default = float(spec.get("default", 0.5 * (lo + hi)))
            cleaned[name] = {"type": "float", "min": lo, "max": hi, "default": max(lo, min(hi, default))}
        elif ptype == "choice":
            choices = list(spec.get("choices") or [])
            if not choices or len(choices) > 12 or any(not isinstance(c, (str, int, float, bool)) for c in choices):
                raise ValueError(f"Parameter {name!r}: invalid choices")
            default = spec.get("default", choices[0])
            if default not in choices:
                default = choices[0]
            cleaned[name] = {"type": "choice", "choices": choices, "default": default}
        elif ptype == "vec3":
            lo, hi = float(spec["min"]), float(spec["max"])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError(f"Parameter {name!r}: invalid vec3 bounds")
            raw_def = list(spec.get("default", [0.5 * (lo + hi)] * 3))
            if len(raw_def) != 3:
                raise ValueError(f"Parameter {name!r}: vec3 default must have length 3")
            cleaned[name] = {"type": "vec3", "min": lo, "max": hi,
                             "default": [max(lo, min(hi, float(v))) for v in raw_def]}
        else:
            raise ValueError(f"Unsupported parameter type {ptype!r} for {name!r}; use int, float, choice, or vec3")
    return cleaned


def coerce_and_validate_params(params: dict | None, space: dict) -> dict:
    raw = dict(params or {})
    out = {}
    for name, spec in space.items():
        val = raw.get(name, spec["default"])
        ptype = spec["type"]
        if ptype == "int":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Parameter {name!r} requires int")
            iv = int(round(val))
            if not spec["min"] <= iv <= spec["max"]:
                raise ValueError(f"Parameter {name!r}={iv} outside [{spec['min']}, {spec['max']}]")
            out[name] = iv
        elif ptype == "float":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Parameter {name!r} requires float")
            fv = float(val)
            if not spec["min"] - 1e-9 <= fv <= spec["max"] + 1e-9:
                raise ValueError(f"Parameter {name!r}={fv} outside [{spec['min']}, {spec['max']}]")
            out[name] = max(spec["min"], min(spec["max"], fv))
        elif ptype == "choice":
            if val not in spec["choices"]:
                raise ValueError(f"Parameter {name!r}={val!r} not in {spec['choices']}")
            out[name] = val
        elif ptype == "vec3":
            if not isinstance(val, (list, tuple)) or len(val) != 3:
                raise ValueError(f"Parameter {name!r} requires length-3 list")
            vec = []
            for x in val:
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                    raise ValueError(f"Parameter {name!r} elements must be finite numbers")
                fx = float(x)
                if not spec["min"] - 1e-9 <= fx <= spec["max"] + 1e-9:
                    raise ValueError(f"Parameter {name!r} element {fx} outside [{spec['min']}, {spec['max']}]")
                vec.append(max(spec["min"], min(spec["max"], round(fx, 4))))
            out[name] = vec
    return out


def sample_or_mutate_params(parent_params: dict | None, space: dict, rng: random.Random) -> dict:
    out = {}
    for name, spec in space.items():
        ptype = spec["type"]
        has_p = parent_params is not None and name in parent_params
        if ptype == "int":
            lo, hi = spec["min"], spec["max"]
            if has_p and rng.random() < 0.75:
                step = max(1, (hi - lo) // 6)
                out[name] = max(lo, min(hi, int(parent_params[name]) + rng.randint(-step, step)))
            else:
                out[name] = rng.randint(lo, hi)
        elif ptype == "float":
            lo, hi = spec["min"], spec["max"]
            if has_p and rng.random() < 0.75:
                span = (hi - lo) * 0.2
                out[name] = round(max(lo, min(hi, float(parent_params[name]) + rng.uniform(-span, span))), 4)
            else:
                out[name] = round(rng.uniform(lo, hi), 4)
        elif ptype == "choice":
            if has_p and parent_params[name] in spec["choices"] and rng.random() < 0.6:
                out[name] = parent_params[name]
            else:
                out[name] = rng.choice(spec["choices"])
        elif ptype == "vec3":
            lo, hi = spec["min"], spec["max"]
            if has_p and isinstance(parent_params[name], list) and len(parent_params[name]) == 3 and rng.random() < 0.75:
                span = (hi - lo) * 0.2
                out[name] = [round(max(lo, min(hi, float(v) + rng.uniform(-span, span))), 3) for v in parent_params[name]]
            else:
                out[name] = [round(rng.uniform(lo, hi), 3) for _ in range(3)]
    return out


def _normalize_raw_output(raw_out, limits: dict, instance_id: str) -> list[list[int]]:
    bin_size = [int(x) for x in limits["bin_size"]]
    min_side = int(limits.get("min_side", 1))
    max_side = int(limits.get("max_box_side", max(bin_size)))
    max_aspect = float(limits.get("max_aspect", max(bin_size)))
    min_items = int(limits["min_items"])
    max_items = int(limits["max_items"])

    if isinstance(raw_out, dict):
        if "bin_size" in raw_out and [int(x) for x in raw_out["bin_size"]] != bin_size:
            raise ValueError(f"Constructor changed bin_size to {raw_out['bin_size']}, expected {bin_size}")
        raw_items = raw_out.get("items")
    elif isinstance(raw_out, (list, tuple)):
        raw_items = raw_out
    else:
        raise ValueError("build_instance must return a dict with 'items' or a list of size triples")

    if not isinstance(raw_items, (list, tuple)) or not (min_items <= len(raw_items) <= max_items):
        raise ValueError(f"{instance_id}: item count {len(raw_items) if isinstance(raw_items, (list, tuple)) else 'invalid'} outside [{min_items}, {max_items}]")

    sizes = []
    for idx, entry in enumerate(raw_items):
        sz = entry["size"] if isinstance(entry, dict) and "size" in entry else entry
        if not isinstance(sz, (list, tuple)) or len(sz) != 3:
            raise ValueError(f"{instance_id}: item {idx} size must be a length-3 sequence")
        triple = []
        for dim_i, val in enumerate(sz):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{instance_id}: item {idx} dim {dim_i}={val!r} must be an integer")
            if not (min_side <= val <= bin_size[dim_i]):
                raise ValueError(f"{instance_id}: item {idx} size {sz} violates side bounds [{min_side}, {bin_size[dim_i]}]")
            triple.append(val)
        if max(triple) / min(triple) > max_aspect + 1e-9:
            raise ValueError(f"{instance_id}: item {idx} size {triple} exceeds max_aspect={max_aspect}")
        sizes.append(triple)
    return sizes


def _execute_inprocess(code: str, jobs: list[dict], limits: dict) -> dict:
    check_constructor_source(code)
    namespace = {"__builtins__": dict(SAFE_BUILTINS)}
    exec(compile(ast.parse(code), "<synthesized_constructor>", "exec"), namespace, namespace)  # noqa: S102
    space = validate_parameter_space(namespace["parameter_space"](json.loads(json.dumps(limits))))
    build_fn = namespace["build_instance"]
    outputs = []
    for job in jobs:
        seed = int(job["seed"])
        if not 0 <= seed < 2**32:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        params = coerce_and_validate_params(job.get("params"), space)
        raw1 = build_fn(SafeRNG(seed), json.loads(json.dumps(params)), json.loads(json.dumps(limits)))
        sizes1 = _normalize_raw_output(raw1, limits, job["instance_id"])
        if job.get("check_determinism", False):
            raw2 = build_fn(SafeRNG(seed), json.loads(json.dumps(params)), json.loads(json.dumps(limits)))
            sizes2 = _normalize_raw_output(raw2, limits, job["instance_id"])
            if sizes1 != sizes2:
                raise ValueError("Non-deterministic build_instance output detected")
        outputs.append({"instance_id": job["instance_id"], "sizes": sizes1, "params": params})
    return {"ok": True, "parameter_space": space, "outputs": outputs}


def run_constructor_sandbox(code: str, jobs: list[dict], limits: dict, *, timeout_seconds: float = 8.0) -> dict:
    """Validate and execute constructor code in an isolated subprocess with a hard timeout."""
    check_constructor_source(code)
    payload = json.dumps({"code": code, "jobs": jobs, "limits": limits})
    root_dir = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-m", "instance_side.constructor_sandbox"],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=root_dir,
        timeout=timeout_seconds,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Subprocess failed").strip()
        raise ValueError(f"Constructor sandbox failed: {err[-600:]}")
    data = json.loads(proc.stdout)
    if not data.get("ok"):
        raise ValueError(data.get("error", "Unknown constructor error"))
    return data


def construct_with_synthesized(code: str, space: dict, recipe: dict, limits: dict,
                               protocol: ProtocolConfig, instance_id: str, *,
                               timeout_seconds: float = 5.0):
    """Construct a verified online 3D packing instance, witness, key, and descriptor from a synthesized constructor."""
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be an object")
    seed = recipe.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    params = coerce_and_validate_params(recipe.get("params"), space)
    result = run_constructor_sandbox(
        code,
        [{"instance_id": instance_id, "seed": seed, "params": params, "check_determinism": False}],
        limits,
        timeout_seconds=timeout_seconds,
    )
    sizes = result["outputs"][0]["sizes"]
    items = [{"item_id": i, "size": sz} for i, sz in enumerate(sizes)]
    witness = _build_stream_witness(items, tuple(limits["bin_size"]), protocol)
    instance = {
        "schema_version": "1.0",
        "instance_id": instance_id,
        "split": "dev",
        "bin_size": list(limits["bin_size"]),
        "items": items,
    }
    payload = {"bin_size": instance["bin_size"], "sizes_in_arrival_order": sizes}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    volumes = [math.prod(sz) for sz in sizes]
    max_denom = max(1, int(limits["max_items"]))
    descriptor = [
        min(1.0, len(items) / max_denom),
        min(1.0, mean(max(sz) / min(sz) for sz in sizes) / max(1.0, float(limits["max_aspect"]))),
        min(1.0, pstdev(volumes) / mean(volumes) if len(volumes) > 1 else 0.0),
        sum(volumes[:len(volumes) // 2]) / sum(volumes),
    ]
    return instance, witness, key, descriptor


def _cli_main() -> None:
    try:
        req = json.loads(sys.stdin.read())
        out = _execute_inprocess(req["code"], req["jobs"], req["limits"])
        sys.stdout.write(json.dumps(out))
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))


if __name__ == "__main__":
    _cli_main()
