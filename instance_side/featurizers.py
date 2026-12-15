"""LLM-authored schema-driven instance featurizer for blind latent-regime discovery.

Zero handcrafted domain feature code: the LLM inspects a few anonymous unlabeled
development JSON snippets and synthesizes a sandboxed pure-Python function
``featurize_instance(instance: dict) -> dict[str, float]``.

Also includes label-free post-hoc clustering evaluation metrics (ARI, NMI, Purity,
Confusion Matrix) strictly for offline auditing against held-out labels.
"""
from __future__ import annotations

import ast
from collections import Counter
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
from typing import Any, Protocol

from llm_ahd_3dbpp.artifacts import RunStore


class InstanceFeaturizer(Protocol):
    name: str
    feature_names: tuple[str, ...]

    def featurize_batch(self, instances: list[dict]) -> list[list[float]]: ...


_ALLOWED_IMPORTS = {"math", "statistics", "collections", "itertools", "functools"}
_FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint", "type", "object",
    "os", "sys", "pathlib", "subprocess", "socket", "shutil", "importlib",
}
_FORBIDDEN_KEYS = {"instance_id", "split", "family", "label", "source", "path", "filename"}


def _check_featurizer_ast(code: str) -> None:
    tree = ast.parse(code)
    fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "featurize_instance" not in fn_names:
        raise ValueError("Code must define top-level function 'featurize_instance(instance)'")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    raise ValueError(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level > 0 or root not in _ALLOWED_IMPORTS:
                raise ValueError(f"Disallowed from-import: {node.module}")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise ValueError(f"Disallowed name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.lower() in _FORBIDDEN_KEYS:
                raise ValueError(f"Featurizer must not access metadata key {node.value!r}")


_SUBPROCESS_RUNNER = r'''
import json, math, statistics, collections, itertools, functools, sys

payload = json.loads(sys.stdin.read())
code = payload["code"]
instances = payload["instances"]

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
    "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
    "KeyError": KeyError, "TypeError": TypeError, "IndexError": IndexError,
}
allowed_modules = {
    "math": math,
    "statistics": statistics,
    "collections": collections,
    "itertools": itertools,
    "functools": functools,
}
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if level != 0 or root not in allowed_modules:
        raise ImportError(f"Disallowed import: {name}")
    return allowed_modules[root]

safe_builtins["__import__"] = _safe_import
env = {"__builtins__": safe_builtins, **allowed_modules}
exec(compile(code, "<llm_featurizer>", "exec"), env, env)
fn = env.get("featurize_instance")
if not callable(fn):
    raise ValueError("featurize_instance is not callable")
outputs = []
for inst in instances:
    out = fn(inst)
    if not isinstance(out, dict):
        raise ValueError("featurize_instance must return a dict")
    outputs.append({str(k): float(v) for k, v in out.items()})
sys.stdout.write(json.dumps({"outputs": outputs}))
'''


def _run_featurizer_subprocess(code: str, instances: list[dict], *, timeout: float = 15.0) -> list[dict[str, float]]:
    """Execute AST-verified featurizer code in an isolated subprocess with hard timeout."""
    _check_featurizer_ast(code)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _SUBPROCESS_RUNNER],
        input=json.dumps({"code": code, "instances": instances}),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = err[-1] if err else f"exit code {proc.returncode}"
        raise ValueError(f"Featurizer sandbox execution failed: {tail}")
    data = json.loads(proc.stdout)
    return data["outputs"]


def _parse_featurizer_response(text: str) -> tuple[str, str]:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            payload = json.loads(raw[start:end + 1])
            code = payload.get("code", "")
            desc = str(payload.get("description", "LLM-authored featurizer")).strip()
            if isinstance(code, str) and "def featurize_instance" in code:
                if code.lstrip().startswith("```"):
                    cl = code.strip().splitlines()
                    code = "\n".join(cl[1:-1] if cl[-1].strip() == "```" else cl[1:]).strip()
                return desc, code
        except Exception:
            pass
    if "```python" in text:
        code = text.split("```python", 1)[1].split("```", 1)[0].strip()
        return "LLM-authored featurizer", code
    if "def featurize_instance" in text:
        idx = text.find("def featurize_instance")
        return "LLM-authored featurizer", text[idx:].strip()
    raise ValueError("Could not parse featurize_instance code from LLM response")


def _offline_llm_featurizer_code() -> str:
    """Generic schema-inspecting fallback used strictly when provider is None (unit tests)."""
    return '''import math
import statistics

def featurize_instance(instance):
    container = instance.get("bin_size") or []
    c_prod = float(math.prod(container)) if container else 1.0
    c_max = float(max(container)) if container else 1.0
    items = instance.get("items") or []
    n = len(items)
    if n == 0:
        return {"n": 0.0, "load": 0.0, "val_cv": 0.0, "ratio_mean": 1.0, "order_shift": 0.5, "adj_delta": 0.0}
    vecs = [list(it["size"]) for it in items]
    prods = [float(math.prod(v)) for v in vecs]
    total_p = sum(prods)
    ratios = [float(max(v)) / max(1.0, float(min(v))) for v in vecs]
    mean_p = total_p / n
    cv_p = (statistics.pstdev(prods) / mean_p) if n > 1 and mean_p > 0 else 0.0
    half = n // 2
    first_half = (sum(prods[:half]) / total_p) if half > 0 and total_p > 0 else 0.5
    adj = statistics.mean(
        sum(abs(vecs[t][a] - vecs[t - 1][a]) for a in range(len(vecs[t]))) / (max(1, len(vecs[t])) * c_max)
        for t in range(1, n)
    ) if n > 1 else 0.0
    return {
        "n": float(n),
        "load": total_p / max(1.0, c_prod),
        "min_elem": float(min(min(v) for v in vecs)),
        "max_elem_norm": float(max(max(v) for v in vecs)) / c_max,
        "val_cv": float(cv_p),
        "ratio_mean": float(statistics.mean(ratios)),
        "order_shift": float(first_half),
        "adj_delta": float(adj),
    }
'''


def _anonymous_json_snippets(instances: list[dict], sample_count: int = 6, seed: int = 2026) -> list[dict]:
    """Build schema-generic anonymized JSON excerpts without hardcoding domain keys."""
    rng = random.Random(seed)
    chosen = rng.sample(instances, min(sample_count, len(instances)))
    snippets = []
    for inst in chosen:
        excerpt: dict[str, Any] = {}
        for k, v in inst.items():
            if str(k).lower() in _FORBIDDEN_KEYS:
                continue
            if isinstance(v, list) and len(v) > 9:
                excerpt[f"{k}_count"] = len(v)
                excerpt[f"{k}_head"] = v[:6]
                excerpt[f"{k}_tail"] = v[-3:]
            else:
                excerpt[k] = v
        snippets.append(excerpt)
    return snippets


class LLMAuthoredFeaturizer:
    """Synthesizes a sandboxed pure-Python featurizer from unlabeled raw JSON snippets."""

    name = "llm_authored"

    def __init__(self, code: str, description: str, feature_names: tuple[str, ...], usage: dict, *, timeout: float = 15.0):
        _check_featurizer_ast(code)
        self.code = code
        self.description = description
        self.feature_names = tuple(feature_names)
        self.usage = dict(usage)
        self.timeout = float(timeout)

    @classmethod
    def synthesize(
        cls,
        instances: list[dict],
        provider,
        *,
        store_dir: str | Path | None = None,
        max_repairs: int = 2,
        seed: int = 2026,
        timeout: float = 15.0,
    ) -> "LLMAuthoredFeaturizer":
        store = RunStore(Path(store_dir)) if store_dir else None
        usage = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        snippets = _anonymous_json_snippets(instances, sample_count=6, seed=seed)

        if provider is None:
            code = _offline_llm_featurizer_code()
            desc = "Offline generic schema featurizer"
            names = cls._validate_on_corpus(code, instances, timeout=timeout)
            return cls(code, desc, names, usage, timeout=timeout)

        system_msg = (
            "You are an expert in unsupervised instance analysis for combinatorial optimization. "
            "You will see anonymous unlabeled JSON snippets of problem instances from an unknown benchmark. "
            "Inspect the JSON schema directly and write a clean pure-Python function "
            "`def featurize_instance(instance: dict) -> dict[str, float]:` "
            "that extracts 6 to 10 informative, directly interpretable, finite numerical features "
            "capturing scale, resource load, element dispersion, structural extremes, and ordering/sequence properties "
            "so instances from distinct latent generative regimes separate cleanly under standardized clustering. "
            "Rules: Use ONLY standard library `math`, `statistics`, `collections`, `itertools`, `functools`, and Python built-ins. "
            "No numpy/scipy/external packages. Never read metadata keys like instance_id/split/family/label/source/path. "
            "Always return a dict with the EXACT same keys and finite float values for every instance. "
            'Return ONLY one JSON object: {"description": "...", "code": "..."}.'
        )
        actual_keys = sorted(
            str(k) for k in instances[0].keys() if str(k).lower() not in _FORBIDDEN_KEYS
        ) if instances else []
        user_msg = (
            f"Actual top-level keys present in every runtime `instance` dict: {json.dumps(actual_keys)}.\n"
            "IMPORTANT: In the display excerpts below, long list fields `<key>` are shown as "
            "`<key>_count`, `<key>_head`, and `<key>_tail` ONLY to keep the prompt compact; "
            "at runtime, read the full list directly from `instance['<key>']` (do NOT read `'<key>_head'` or `'<key>_count'`).\n"
            "Here are 6 anonymous unlabeled instance excerpts:\n"
            + json.dumps(snippets, indent=2)
            + "\nSynthesize `featurize_instance(instance)` now."
        )
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        last_err = None
        for attempt in range(max_repairs + 1):
            if last_err is not None:
                messages.append({
                    "role": "user",
                    "content": f"Previous code failed validation with error: {last_err}\nFix it and return ONLY the JSON object.",
                })
            resp = provider.generate(role="instance_featurizer", messages=messages)
            usage["llm_calls"] += 1
            usage["prompt_tokens"] += resp.prompt_tokens or 0
            usage["completion_tokens"] += resp.completion_tokens or 0
            if store:
                store.text(f"llm_featurizer_attempt{attempt}.raw.txt", resp.text)
            try:
                desc, code = _parse_featurizer_response(resp.text)
                names = cls._validate_on_corpus(code, instances, timeout=timeout)
                if store:
                    store.text("llm_featurizer.py", code)
                    store.json("llm_featurizer_meta.json", {
                        "description": desc,
                        "feature_names": list(names),
                        "usage": usage,
                    })
                return cls(code, desc, names, usage, timeout=timeout)
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                messages.append({"role": "assistant", "content": resp.text})
        raise RuntimeError(f"Failed to synthesize valid LLM featurizer after {max_repairs + 1} attempts: {last_err}")

    @staticmethod
    def _validate_on_corpus(code: str, instances: list[dict], *, timeout: float = 15.0) -> tuple[str, ...]:
        if not instances:
            raise ValueError("Empty corpus")
        outputs = _run_featurizer_subprocess(code, instances, timeout=timeout)
        first = outputs[0]
        if not isinstance(first, dict) or len(first) < 3:
            raise ValueError("featurize_instance must return a dict with at least 3 numeric features")
        keys = tuple(sorted(str(k) for k in first.keys()))
        matrix: list[list[float]] = []
        for idx, out in enumerate(outputs):
            if not isinstance(out, dict) or tuple(sorted(str(k) for k in out.keys())) != keys:
                raise ValueError(f"Inconsistent feature keys on instance {idx}")
            row = []
            for k in keys:
                val = float(out[k])
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite value for feature {k!r} on instance {idx}: {val!r}")
                row.append(val)
            matrix.append(row)
        active = tuple(
            k for j, k in enumerate(keys)
            if len(matrix) == 1 or statistics.pstdev(r[j] for r in matrix) > 1e-12
        )
        if len(active) >= 2:
            return active
        if len(matrix) < 6:
            return active if active else keys
        raise ValueError("Synthesized featurizer produced fewer than 2 non-constant features")

    def featurize_one(self, instance: dict) -> dict[str, float]:
        raw = _run_featurizer_subprocess(self.code, [instance], timeout=self.timeout)[0]
        return {k: float(raw[k]) for k in self.feature_names}

    def featurize_batch(self, instances: list[dict]) -> list[list[float]]:
        if not instances:
            return []
        outputs = _run_featurizer_subprocess(self.code, instances, timeout=self.timeout)
        return [[float(raw[k]) for k in self.feature_names] for raw in outputs]


# ---------------------------------------------------------------------------
# Post-Hoc Clustering Recovery Metrics (Strictly for Offline Evaluation!)
# ---------------------------------------------------------------------------
def _comb2(n: int) -> int:
    return n * (n - 1) // 2


def clustering_recovery_metrics(pred_labels: list[int], true_labels: list[str]) -> dict:
    """Compute Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), Purity, and Confusion Matrix."""
    n = len(pred_labels)
    if n != len(true_labels) or n == 0:
        raise ValueError("pred_labels and true_labels must have equal non-zero length")
    contingency: dict[tuple[int, str], int] = Counter(zip(pred_labels, true_labels))
    pred_counts = Counter(pred_labels)
    true_counts = Counter(true_labels)

    purity_sum = 0
    for c in pred_counts:
        purity_sum += max(contingency[(c, t)] for t in true_counts)
    purity = purity_sum / n

    sum_comb_c = sum(_comb2(v) for v in contingency.values())
    sum_comb_p = sum(_comb2(v) for v in pred_counts.values())
    sum_comb_t = sum(_comb2(v) for v in true_counts.values())
    total_comb = _comb2(n)
    if total_comb == 0:
        ari = 1.0
    else:
        expected = (sum_comb_p * sum_comb_t) / total_comb
        max_idx = 0.5 * (sum_comb_p + sum_comb_t)
        denom = max_idx - expected
        ari = ((sum_comb_c - expected) / denom) if abs(denom) > 1e-12 else 0.0

    mi = 0.0
    for (c, t), nij in contingency.items():
        if nij > 0:
            mi += (nij / n) * math.log((n * nij) / (pred_counts[c] * true_counts[t]))
    h_p = -sum((v / n) * math.log(v / n) for v in pred_counts.values() if v > 0)
    h_t = -sum((v / n) * math.log(v / n) for v in true_counts.values() if v > 0)
    nmi = (2.0 * mi / (h_p + h_t)) if (h_p + h_t) > 1e-12 else 0.0

    true_keys = sorted(true_counts.keys())
    matrix = {
        f"cluster_{c}": {t: contingency.get((c, t), 0) for t in true_keys}
        for c in sorted(pred_counts.keys())
    }
    return {
        "ari": round(ari, 5),
        "nmi": round(nmi, 5),
        "purity": round(purity, 5),
        "pred_k": len(pred_counts),
        "true_k": len(true_counts),
        "confusion_matrix": matrix,
    }
