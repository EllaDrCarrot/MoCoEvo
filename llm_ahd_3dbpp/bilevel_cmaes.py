"""Grey-box symbolic-numeric bilevel coadaptation via orthogonal inner CMA-ES.

Breaks Operator Epistasis between coupled modules (e.g., Generator + Scorer, or ALNS Destroy + Repair)
and eliminates wasting expensive LLM tokens on guessing continuous floating-point weights:

1. Outer loop (LLM): proposes symbolic heuristic structure (optionally declaring explicit
   `def default_params(): return {...}` or local `PARAMS = {...}`; legacy modules are also
   supported automatically via AST continuous-weight extraction).
2. Inner loop (0-LLM Full CMA-ES, Hansen 2016): freezes the newly edited upstream module (G)
   and re-adapts the partner module's continuous parameter vector theta_S on a stratified proxy
   set to maximize the risk-aware objective:
       J(theta) = Mean(U) + lambda_risk * CVaR_10%(U) - lambda_lat * norm_latency
3. Accepts the tuned partner only if AST-verified, 100% valid, and strictly better than theta_0.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .artifacts import RunStore
from .evaluation import evaluate_pool
from .execution.ast_policy import check_source
from .multifidelity_eval import select_stratified_subset
from .pareto_archive import DEFAULT_CVAR_ALPHA, DEFAULT_LATENCY_CAP_MS, summarize_program_objectives


# ---------------------------------------------------------------------------
# 1. Grey-Box Parameter Extraction & AST Injection (100% ast_policy-compliant)
# ---------------------------------------------------------------------------
class _ParamSpec:
    """Internal descriptor for one tunable continuous parameter inside a Python module."""

    def __init__(self, name: str, value: float, kind: str, target_index: int):
        self.name = name
        self.value = float(value)
        self.kind = kind  # "default_params_fn" | "local_params_dict" | "ast_float"
        self.target_index = int(target_index)


def _signed_float_literal(node: ast.AST) -> float | None:
    """Extract a finite float value from Constant or UnaryOp(USub/UAdd, Constant)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        return val if math.isfinite(val) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _signed_float_literal(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _make_number_ast(value: float) -> ast.AST:
    rounded = round(float(value), 6)
    if rounded < 0.0:
        return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=abs(rounded)))
    return ast.Constant(value=rounded)


def _find_explicit_dict_node(tree: ast.Module, role: str) -> tuple[str | None, ast.Dict | None]:
    """Locate either top-level `def default_params(): return {...}` or local `PARAMS = {...}`."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "default_params":
            for stmt in node.body:
                if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Dict):
                    return "default_params_fn", stmt.value
    entry_name = "generate_candidates" if role == "generator" else "score_candidates"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_name:
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    tgt = stmt.targets[0]
                    if isinstance(tgt, ast.Name) and tgt.id.upper() in ("PARAMS", "WEIGHTS", "DEFAULT_PARAMS"):
                        if isinstance(stmt.value, ast.Dict):
                            return "local_params_dict", stmt.value
    return None, None


def _is_tunable_ast_float(val: float, parent: ast.AST | None) -> bool:
    """Filter out sentinel infinities, trivial ints, tolerances, and loop/index constants."""
    if not math.isfinite(val):
        return False
    av = abs(val)
    if av < 1e-4 or av > 1e5:
        return False
    # Skip exact 0.0, 1.0, 2.0 unless explicitly inside a weight multiplication/addition
    if av in (0.0, 1.0, 2.0, 3.0) and not isinstance(parent, ast.BinOp):
        return False
    if isinstance(parent, (ast.Subscript, ast.Slice, ast.Compare)):
        return False
    return True


def extract_tunable_params(code: str, role: str = "scorer", *, max_params: int = 12) -> tuple[str, list[dict[str, Any]]]:
    """Extract continuous tunable parameters from a module without altering execution semantics.

    Returns (mode, specs) where each spec has {"name", "value", "kind", "index"}.
    """
    tree = ast.parse(code)
    mode, dict_node = _find_explicit_dict_node(tree, role)
    if mode is not None and dict_node is not None:
        specs = []
        for idx, (k_node, v_node) in enumerate(zip(dict_node.keys, dict_node.values)):
            if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                val = _signed_float_literal(v_node)
                if val is not None:
                    specs.append({"name": k_node.value, "value": val, "kind": mode, "index": idx})
        if specs:
            return mode, specs[:max_params]

    # Fallback: automatic AST float-weight extraction inside arithmetic expressions
    parent_map: dict[int, ast.AST] = {}
    for p in ast.walk(tree):
        for child in ast.iter_child_nodes(p):
            parent_map[id(child)] = p

    specs = []
    float_idx = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            parent = parent_map.get(id(node))
            # Handle UnaryOp(USub, Constant(float)) cleanly as a single signed parameter
            if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.USub):
                grandparent = parent_map.get(id(parent))
                val = -float(node.value)
                if _is_tunable_ast_float(val, grandparent):
                    specs.append({"name": f"c_{float_idx:02d}", "value": val, "kind": "ast_float", "index": float_idx})
            elif _is_tunable_ast_float(float(node.value), parent):
                specs.append({"name": f"c_{float_idx:02d}", "value": float(node.value), "kind": "ast_float", "index": float_idx})
            float_idx += 1
    return "ast_float", specs[:max_params]


def inject_tuned_params(code: str, role: str, specs: list[dict[str, Any]], new_values: list[float]) -> str:
    """Reconstruct AST-valid Python source with updated parameter values."""
    if len(specs) != len(new_values):
        raise ValueError("specs and new_values length mismatch")
    if not specs:
        return code

    tree = ast.parse(code)
    mode = specs[0]["kind"]
    val_by_idx = {int(s["index"]): float(v) for s, v in zip(specs, new_values)}

    if mode in ("default_params_fn", "local_params_dict"):
        found_mode, dict_node = _find_explicit_dict_node(tree, role)
        if found_mode != mode or dict_node is None:
            raise ValueError("Explicit parameter dictionary disappeared during injection")
        for idx, new_v in val_by_idx.items():
            if 0 <= idx < len(dict_node.values):
                dict_node.values[idx] = _make_number_ast(new_v)
    else:
        # Match exact walk order of float Constants used during extraction
        parent_map: dict[int, ast.AST] = {}
        for p in ast.walk(tree):
            for child in ast.iter_child_nodes(p):
                parent_map[id(child)] = p
        target_nodes: list[tuple[int, ast.Constant]] = []
        float_idx = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                if float_idx in val_by_idx:
                    target_nodes.append((float_idx, node))
                float_idx += 1
        for f_idx, c_node in target_nodes:
            parent = parent_map.get(id(c_node))
            new_v = round(val_by_idx[f_idx], 6)
            if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.USub):
                # Keep sign convention consistent: parent negates c_node.value
                c_node.value = abs(new_v) if new_v <= 0 else -abs(new_v)
            else:
                c_node.value = new_v

    ast.fix_missing_locations(tree)
    new_code = ast.unparse(tree) + "\n"
    check_source(new_code, role)
    return new_code


# ---------------------------------------------------------------------------
# 2. Full Covariance Matrix Adaptation Evolution Strategy (Hansen, 2016)
# ---------------------------------------------------------------------------
class FullCMAES:
    """Exact Hansen (2016) Full CMA-ES minimizer in pure NumPy (supports arbitrary d >= 1)."""

    def __init__(
        self,
        x0: np.ndarray | list[float],
        sigma0: float = 0.35,
        *,
        popsize: int | None = None,
        bounds: tuple[float, float] = (-2.5, 2.5),
        seed: int = 2026,
    ):
        self.mean = np.asarray(x0, dtype=float).copy()
        if self.mean.ndim != 1 or self.mean.size == 0:
            raise ValueError("x0 must be a non-empty 1D vector")
        self.d = int(self.mean.size)
        self.sigma = float(sigma0)
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self.rng = np.random.default_rng(int(seed))

        # Standard Hansen (2016) strategy parameters
        self.lam = int(popsize) if popsize is not None else max(6, 4 + int(3.0 * math.log(self.d + 1)))
        self.mu = max(1, self.lam // 2)
        raw_w = np.array([math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)], dtype=float)
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        self.cc = (4.0 + self.mu_eff / self.d) / (self.d + 4.0 + 2.0 * self.mu_eff / self.d)
        self.cs = (self.mu_eff + 2.0) / (self.d + self.mu_eff + 5.0)
        self.c1 = 2.0 / ((self.d + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((self.d + 2.0) ** 2 + self.mu_eff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (self.d + 1.0)) - 1.0) + self.cs
        self.chi_n = math.sqrt(self.d) * (1.0 - 1.0 / (4.0 * self.d) + 1.0 / (21.0 * self.d * self.d))

        self.pc = np.zeros(self.d, dtype=float)
        self.ps = np.zeros(self.d, dtype=float)
        self.B = np.eye(self.d, dtype=float)
        self.D = np.ones(self.d, dtype=float)
        self.C = np.eye(self.d, dtype=float)
        self.invsqrtC = np.eye(self.d, dtype=float)
        self.generation = 0
        self.best_x = self.mean.copy()
        self.best_f = float("inf")

    def ask(self) -> list[np.ndarray]:
        """Sample `lam` candidate vectors from N(mean, sigma^2 * C) clamped to bounds."""
        lo, hi = self.bounds
        xs = []
        for _ in range(self.lam):
            z = self.rng.standard_normal(self.d)
            y = self.B @ (self.D * z)
            x = np.clip(self.mean + self.sigma * y, lo, hi)
            xs.append(x)
        return xs

    def tell(self, candidates: list[np.ndarray], losses: list[float]) -> None:
        """Update mean, step-size sigma, evolution paths, and full covariance matrix C."""
        if len(candidates) != len(losses) or not candidates:
            raise ValueError("candidates and losses must have equal non-zero length")
        order = np.argsort(np.asarray(losses, dtype=float))
        if float(losses[order[0]]) < self.best_f:
            self.best_f = float(losses[order[0]])
            self.best_x = np.asarray(candidates[order[0]], dtype=float).copy()

        old_mean = self.mean.copy()
        top_xs = np.stack([np.asarray(candidates[i], dtype=float) for i in order[:self.mu]], axis=0)
        self.mean = np.sum(top_xs * self.weights[:, None], axis=0)

        y_w = (self.mean - old_mean) / max(1e-12, self.sigma)
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mu_eff) * (self.invsqrtC @ y_w)
        self.generation += 1
        ps_norm = float(np.linalg.norm(self.ps))
        denom = math.sqrt(max(1e-12, 1.0 - (1.0 - self.cs) ** (2 * self.generation)))
        h_sig = 1.0 if (ps_norm / denom) < (1.4 + 2.0 / (self.d + 1.0)) * self.chi_n else 0.0
        self.pc = (1.0 - self.cc) * self.pc + h_sig * math.sqrt(self.cc * (2.0 - self.cc) * self.mu_eff) * y_w

        # Rank-1 + Rank-mu covariance update
        artmp = (top_xs - old_mean[None, :]) / max(1e-12, self.sigma)
        c_mu_mat = (artmp.T * self.weights[None, :]) @ artmp
        c_1_mat = np.outer(self.pc, self.pc) + (1.0 - h_sig) * self.cc * (2.0 - self.cc) * self.C
        self.C = (1.0 - self.c1 - self.cmu) * self.C + self.c1 * c_1_mat + self.cmu * c_mu_mat
        self.C = 0.5 * (self.C + self.C.T)

        # Step-size adaptation (CSA)
        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0))
        self.sigma = float(min(2.0, max(1e-4, self.sigma)))

        # Symmetric eigendecomposition with safe spectral floor/ceiling
        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.clip(eigvals, 1e-10, 1e6)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.invsqrtC = self.B @ np.diag(1.0 / self.D) @ self.B.T


def _z_to_params(z: np.ndarray, base_values: list[float]) -> list[float]:
    """Map isotropic latent vector z in [-2.5, 2.5]^d to scale-preserving parameter values."""
    out: list[float] = []
    for zi, v0 in zip(z.tolist(), base_values):
        if abs(v0) >= 1e-3:
            # Multiplicative log-scale preserves sign and spans [e^-2.5, e^2.5] ~= [0.08x, 12.2x]
            out.append(float(v0) * math.exp(float(zi)))
        else:
            out.append(float(v0) + 0.25 * float(zi))
    return out


# ---------------------------------------------------------------------------
# 3. Risk-Aware Bilevel Co-Adaptation Runner (0 LLM Tokens!)
# ---------------------------------------------------------------------------
def coadapt_partner_bilevel(
    store: str | Path,
    base_programs: dict[str, Path],
    tune_role: str,
    instances: list[dict],
    config: dict,
    height_penalty: float = 0.0,
    *,
    proxy_cases: int = 24,
    val_cases: int = 24,
    popsize: int = 8,
    max_iters: int = 4,
    sigma0: float = 0.28,
    trust_bound: float = 1.25,
    l2_reg: float = 0.002,
    cvar_lambda: float = 0.30,
    latency_lambda: float = 0.0,
    min_improvement: float = 0.002,
    max_params: int = 12,
    cvar_alpha: float = DEFAULT_CVAR_ALPHA,
    latency_cap_ms: float = DEFAULT_LATENCY_CAP_MS,
    seed: int = 2026,
    base_reference: dict[str, float] | None = None,
    base_penalty_weight: float = 1.,
) -> dict[str, Any]:
    """Tune `tune_role` continuous parameters via 0-LLM Full CMA-ES with two-fold orthogonal validation.

    1. Inner-train split (stratified `proxy_cases`): optimizes
       J_train(z) = Mean_train + cvar_lambda * CVaR_train - latency_lambda * norm_lat - l2_reg * mean(z^2)
       within a conservative trust region z in [-trust_bound, trust_bound]^d.
    2. Orthogonal inner-val split (disjoint stratified `val_cases`): accepts theta* ONLY if
       J_val(theta*) - J_val(theta_0) >= min_improvement and mean_val(theta*) >= mean_val(theta_0) - 0.003,
       preventing small-subset parameter overfitting.
    """
    started = perf_counter()
    root = RunStore(Path(store))
    orig_code = Path(base_programs[tune_role]).read_text(encoding="utf-8")
    mode, specs = extract_tunable_params(orig_code, role=tune_role, max_params=max_params)
    if not specs:
        return {
            "status": "no_tunable_params",
            "improved": False,
            "tune_role": tune_role,
            "llm_tokens_used": 0,
            "evaluated_episodes": 0,
            "seconds": perf_counter() - started,
        }

    # Build two completely disjoint stratified subsets: inner_train + orthogonal inner_val
    n_inst = len(instances)
    if val_cases > 0 and n_inst >= 8:
        n_train = min(int(proxy_cases), max(4, n_inst // 2))
        train_idxs = select_stratified_subset(instances, n_train, seed=seed)
        train_set = set(train_idxs)
        rem_idxs = [i for i in range(n_inst) if i not in train_set]
        rem_insts = [instances[i] for i in rem_idxs]
        val_rel = select_stratified_subset(rem_insts, min(int(val_cases), len(rem_insts)), seed=seed + 7919)
        val_insts = [rem_insts[i] for i in val_rel]
    else:
        train_idxs = select_stratified_subset(instances, min(int(proxy_cases), n_inst), seed=seed)
        val_insts = []
    proxy_insts = [instances[i] for i in train_idxs]
    base_vals = [float(s["value"]) for s in specs]

    def _raw_j(stats: dict[str, Any]) -> float:
        return float(
            stats["mean"]
            + cvar_lambda * stats["cvar10"]
            - latency_lambda * stats["norm_latency"]
        )

    def _eval_params(theta: list[float], tag: str, target_insts: list[dict], z_vec: np.ndarray | None = None) -> dict[str, Any]:
        try:
            cand_code = inject_tuned_params(orig_code, tune_role, specs, theta)
        except Exception as exc:
            return {"valid": False, "score": -1e6, "raw_j": -1e6, "error": str(exc), "episodes": 0}
        cand_path = root.path / "candidates" / f"{tag}_{tune_role}.py"
        cand_path.parent.mkdir(parents=True, exist_ok=True)
        cand_path.write_text(cand_code, encoding="utf-8")
        progs = {**base_programs, tune_role: cand_path}
        cases = evaluate_pool(
            RunStore(root.path / "evals" / tag),
            target_insts,
            config,
            progs,
            height_penalty,
            split=target_insts[0].get("split", "dev"),
            record_traces=False,
            write_artifacts=False,
        )
        stats = summarize_program_objectives(cases, cvar_alpha=cvar_alpha, latency_cap_ms=latency_cap_ms)
        if stats["valid_rate"] < 1.0 - 1e-9:
            return {
                "valid": False,
                "score": -10.0 + stats["mean"],
                "raw_j": -10.0 + stats["mean"],
                "stats": stats,
                "code": cand_code,
                "episodes": len(cases),
            }
        from .refinement import subset_base_penalty
        penalty = subset_base_penalty(cases, base_reference or {}, base_penalty_weight)
        raw_j = _raw_j(stats) - penalty
        reg_pen = float(l2_reg) * float(np.mean(z_vec ** 2)) if (z_vec is not None and l2_reg > 0.0) else 0.0
        return {
            "valid": True,
            "score": float(raw_j - reg_pen),
            "raw_j": float(raw_j),
            "ordinary_base_soft_penalty": penalty,
            "stats": stats,
            "code": cand_code,
            "episodes": len(cases),
        }

    total_eps = 0
    base_res = _eval_params(base_vals, "iter00_base", proxy_insts, np.zeros(len(specs), dtype=float))
    total_eps += base_res["episodes"]
    if not base_res["valid"]:
        return {
            "status": "base_invalid_on_proxy",
            "improved": False,
            "tune_role": tune_role,
            "param_mode": mode,
            "param_count": len(specs),
            "llm_tokens_used": 0,
            "evaluated_episodes": total_eps,
            "seconds": perf_counter() - started,
        }

    best_score = base_res["score"]
    best_raw_j = base_res["raw_j"]
    best_stats = base_res["stats"]
    best_base_penalty = base_res.get("ordinary_base_soft_penalty", 0.)
    best_theta = list(base_vals)
    best_code = orig_code

    tb = max(0.25, float(trust_bound))
    es = FullCMAES(
        np.zeros(len(specs), dtype=float),
        sigma0=sigma0,
        popsize=popsize,
        bounds=(-tb, tb),
        seed=seed,
    )
    history = []
    for gen in range(1, max(1, int(max_iters)) + 1):
        zs = es.ask()
        losses = []
        gen_best = -1e9
        for k_idx, z in enumerate(zs):
            theta = _z_to_params(z, base_vals)
            res = _eval_params(theta, f"gen{gen:02d}_c{k_idx:02d}", proxy_insts, z)
            total_eps += res["episodes"]
            sc = float(res["score"])
            losses.append(-sc)
            if sc > gen_best:
                gen_best = sc
            if res["valid"] and sc > best_score:
                best_score = sc
                best_raw_j = float(res["raw_j"])
                best_stats = res["stats"]
                best_base_penalty = res.get("ordinary_base_soft_penalty", 0.)
                best_theta = theta
                best_code = res["code"]
        es.tell(zs, losses)
        history.append({
            "gen": gen,
            "sigma": round(es.sigma, 5),
            "gen_best_J": round(gen_best, 5),
            "incumbent_J": round(best_score, 5),
        })

    train_improved = (best_raw_j - base_res["raw_j"]) >= float(min_improvement)
    val_summary: dict[str, Any] | None = None
    if train_improved and val_insts:
        val_base = _eval_params(base_vals, "val_base", val_insts)
        val_cand = _eval_params(best_theta, "val_best", val_insts)
        total_eps += val_base["episodes"] + val_cand["episodes"]
        val_j_gain = float(val_cand["raw_j"] - val_base["raw_j"]) if (val_base["valid"] and val_cand["valid"]) else -1.0
        val_mean_delta = (
            float(val_cand["stats"]["mean"] - val_base["stats"]["mean"])
            if (val_base["valid"] and val_cand["valid"])
            else -1.0
        )
        val_passed = (
            bool(val_base["valid"])
            and bool(val_cand["valid"])
            and val_j_gain >= float(min_improvement)
            and val_mean_delta >= -0.003
        )
        val_summary = {
            "val_cases": len(val_insts),
            "val_passed": val_passed,
            "val_j_before": round(val_base["raw_j"], 6) if val_base["valid"] else None,
            "val_j_after": round(val_cand["raw_j"], 6) if val_cand["valid"] else None,
            "val_j_gain": round(val_j_gain, 6),
            "val_mean_before": round(val_base["stats"]["mean"], 5) if val_base["valid"] else None,
            "val_mean_after": round(val_cand["stats"]["mean"], 5) if val_cand["valid"] else None,
            "val_cvar10_before": round(val_base["stats"]["cvar10"], 5) if val_base["valid"] else None,
            "val_cvar10_after": round(val_cand["stats"]["cvar10"], 5) if val_cand["valid"] else None,
        }
        improved = val_passed
        status = "improved" if improved else "rejected_overfit_on_inner_val"
    else:
        improved = train_improved
        status = "improved" if improved else "no_improvement"

    tuned_path = None
    if improved:
        tuned_path = root.path / f"tuned_{tune_role}.py"
        tuned_path.write_text(best_code, encoding="utf-8")

    report = {
        "status": status,
        "improved": improved,
        "tune_role": tune_role,
        "param_mode": mode,
        "param_names": [s["name"] for s in specs],
        "base_reference_cases": len(base_reference or {}),
        "base_penalty_weight": base_penalty_weight if base_reference else 0.,
        "ordinary_base_penalty_before": base_res.get("ordinary_base_soft_penalty", 0.),
        "ordinary_base_penalty_after": best_base_penalty,
        "params_before": [round(v, 6) for v in base_vals],
        "params_after": [round(v, 6) for v in (best_theta if improved else base_vals)],
        "proxy_cases": len(proxy_insts),
        "val_cases": len(val_insts),
        "j_before": round(base_res["raw_j"], 6),
        "j_after": round(best_raw_j, 6),
        "j_gain": round(best_raw_j - base_res["raw_j"], 6),
        "mean_before": round(base_res["stats"]["mean"], 5),
        "mean_after": round(best_stats["mean"], 5),
        "cvar10_before": round(base_res["stats"]["cvar10"], 5),
        "cvar10_after": round(best_stats["cvar10"], 5),
        "p95_ms_before": round(base_res["stats"]["p95_step_latency_ms"], 3),
        "p95_ms_after": round(best_stats["p95_step_latency_ms"], 3),
        "orthogonal_val": val_summary,
        "tuned_code": best_code if improved else None,
        "tuned_path": str(tuned_path) if tuned_path else None,
        "history": history,
        "llm_tokens_used": 0,
        "evaluated_episodes": total_eps,
        "seconds": round(perf_counter() - started, 3),
    }
    root.json("bilevel_cmaes_report.json", {k: v for k, v in report.items() if k != "tuned_code"})
    return report
