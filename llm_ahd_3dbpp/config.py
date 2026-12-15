"""Load once; render prompts and run workers from the same effective settings."""

import json
import math
from math import isfinite
from .metrics import DEFAULT_HEIGHT_PENALTY, objective_spec
from .search_strategies import DEFAULTS as STRATEGY_DEFAULTS, validate_strategy_options

ROLES = ("generator", "scorer")
from pathlib import Path
from .domain import (SCHEMA_VERSION, PROTOCOL_VERSION, ProtocolConfig, GeneratorConfig,
                     GoalConfig, ExecutionConfig, Item, integer_vector, to_data)


def read_json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version in {path}")
    return data


def load_config(path):
    path = Path(path).resolve()
    raw = read_json(path)
    # 配置文件只需写旋转/支撑设置，固定协议字段由默认值补入有效配置。
    # 旧配置如显式写了固定规则，仍检查其值，避免误以为实现了其他规则。
    protocol = ProtocolConfig(**raw.get("protocol", {}))
    defaults = ProtocolConfig()
    for field in ("protocol_version", "coordinate_tolerance", "termination", "deduplication", "tie_break"):
        if getattr(protocol, field) != getattr(defaults, field):
            raise ValueError(f"Protocol v1 does not implement a different {field}")
    if type(protocol.allow_rotations) is not bool:
        raise ValueError("allow_rotations must be boolean")
    if not 0 <= protocol.min_support_ratio <= 1 or not 0 <= protocol.support_tolerance <= 1e-6:
        raise ValueError("Invalid support threshold/tolerance")
    generator = GeneratorConfig(allow_rotations=protocol.allow_rotations, **raw.get("generator", {}))
    generator = GeneratorConfig(generator.max_candidates, generator.allow_rotations, tuple(generator.allowed_primitives))
    if type(generator.max_candidates) is not int or generator.max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if generator.allowed_primitives != GeneratorConfig().allowed_primitives:
        raise ValueError("v1 exposes face_points and unique_rotations")
    goal = GoalConfig(**raw.get("goal", {}))
    if goal.name != "low_compact" or not all(math.isfinite(w) and w >= 0 for w in
                                             (goal.height_weight, goal.floor_weight, goal.compact_weight)):
        raise ValueError("Invalid low_compact goal")
    execution = ExecutionConfig(**raw.get("execution", {}))
    if execution.mode != "worker":
        raise ValueError("execution.mode must be worker")
    if not math.isfinite(execution.timeout_seconds) or execution.timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    if any(type(v) is not int or v < 1024 for v in (execution.max_log_bytes, execution.max_result_bytes)):
        raise ValueError("Output byte limits must be integers >= 1024")
    if type(execution.check_determinism) is not bool:
        raise ValueError("check_determinism must be boolean")
    agent = {"max_repairs": 2, **raw.get("agent", {})}
    if type(agent["max_repairs"]) is not int or not 0 <= agent["max_repairs"] <= 2:
        raise ValueError("max_repairs must be 0, 1 or 2")
    # Paths are relative to the configuration's directory, never to a worker cwd.
    resolved = {k: str((path.parent / raw["data"][k]).resolve()) for k in ("dev", "eval")}
    if resolved["dev"] == resolved["eval"]:
        raise ValueError("dev and eval must be separate files")
    for key in ("dev_manifest", "eval_manifest"):
        if key in raw["data"]:
            resolved[key] = str((path.parent / raw["data"][key]).resolve())
    provider = {"config_file": str((path.parent / raw.get("provider", {}).get("config_file", "llm.local.ini")).resolve())}
    effective = {"schema_version": SCHEMA_VERSION, "protocol": to_data(protocol),
                 "generator": to_data(generator), "goal": to_data(goal), "execution": to_data(execution),
                 "agent": agent, "seed": raw.get("seed", 0), "data": resolved,
                 "runs_dir": str((path.parent / raw.get("runs_dir", "../runs")).resolve()),
                 "provider": provider}
    return effective


def settings(config):
    g = dict(config["generator"])
    g["allowed_primitives"] = tuple(g["allowed_primitives"])
    return (ProtocolConfig(**config["protocol"]), GeneratorConfig(**g),
            GoalConfig(**config["goal"]), ExecutionConfig(**config["execution"]))


def load_instance(path, expected_split):
    data = read_json(path)
    if data["split"] != expected_split:
        raise ValueError(f"Expected {expected_split} split")
    if not integer_vector(tuple(data["bin_size"]), positive=True):
        raise ValueError("Bin dimensions must be positive integers")
    ids = set()
    for raw in data["items"]:
        item = Item(raw["item_id"], tuple(raw["size"]))
        if type(item.item_id) is not int or item.item_id in ids or not integer_vector(item.size, positive=True):
            raise ValueError("Items require unique integer IDs and positive integer sizes")
        ids.add(item.item_id)
    return data


def load_optimization_config(path):
    path = Path(path).resolve()
    raw = read_json(path)
    config = load_config(path.parent / raw["base_config"])
    from .problems import get_problem
    problem_roles = get_problem("packing_3d").roles
    options = {"rounds": 2, "roles": list(problem_roles), "regression_tolerance": 0.0, **raw}  # tolerance labels regressions, not acceptance
    options["critic"] = {"gamma": 1.0, "height_penalty": DEFAULT_HEIGHT_PENALTY, "ridge": 0.01,
                         "top_steps": 3, "candidate_examples": 3, "probe_candidates": 512,
                         "step_selection": "td", "feedback_mode": "rl", "value_gate": "baseline", **raw.get("critic", {})}
    options["development_cases"] = [str((path.parent / p).resolve()) for p in raw["development_cases"]]
    options["retention_cases"] = [str((path.parent / p).resolve()) for p in raw.get("retention_cases", [])]
    if type(options["rounds"]) is not int or options["rounds"] < 0:
        raise ValueError("rounds must be a nonnegative integer")
    if (not options["roles"] or len(set(options["roles"])) != len(options["roles"]) or
            any(r not in problem_roles for r in options["roles"])):
        raise ValueError("roles must be a nonempty unique subset of packing problem modules")
    if not options["development_cases"] or len(set(options["development_cases"])) != len(options["development_cases"]):
        raise ValueError("Use a nonempty, distinct development pool")
    if (len(set(options["retention_cases"])) != len(options["retention_cases"]) or
            set(options["retention_cases"]) & set(options["development_cases"])):
        raise ValueError("Retention cases must be distinct from development cases")
    c = options["critic"]
    if not 0 <= c["gamma"] <= 1 or not isfinite(c["ridge"]) or c["ridge"] <= 0:
        raise ValueError("Require gamma in [0,1] and positive ridge")
    if not isfinite(c["height_penalty"]) or c["height_penalty"] < 0:
        raise ValueError("height_penalty must be nonnegative")
    config["objective"] = objective_spec(c["height_penalty"])
    if any(type(c[k]) is not int or c[k] < 1 for k in ("top_steps", "candidate_examples", "probe_candidates")):
        raise ValueError("Feedback budgets must be positive integers")
    if c["step_selection"] not in ("td", "gae", "uniform", "random"):
        raise ValueError("step_selection must be td, gae, uniform or random")
    if c.get("value_method", "mc") not in ("mc", "td_lambda") or c.get("feedback_mode", "rl") not in ("rl", "mc", "terminal", "trajectory"):
        raise ValueError("Invalid value_method or feedback_mode")
    if c.get("value_backend", "linear") != "linear":
        raise ValueError("Only linear value feedback is supported; PCT feedback was removed")
    if type(c.get("candidate_q", True)) is not bool:
        raise ValueError("candidate_q must be boolean")
    if c.get("value_gate", "baseline") not in ("baseline", "off"):
        raise ValueError("value_gate must be baseline or off (raw ablation)")
    if type(c.get("cross_fit_folds", 0)) is not int or c.get("cross_fit_folds", 0) not in (0, *range(2, 101)):
        raise ValueError("cross_fit_folds must be 0 (leave-one-group-out) or 2..100")
    if not isinstance(c.get("case_groups", {}), dict):
        raise ValueError("case_groups must map case_00 etc. to group names")
    if not 0 <= c.get("trace_lambda", .95) <= 1 or type(c.get("train_iterations", 30)) is not int or c.get("train_iterations", 30) < 1:
        raise ValueError("Invalid lambda or train_iterations")
    if c.get("probe_kind", "supported_ems_bridge") not in ("supported_ems_bridge", "top_corners", "face_points"):
        raise ValueError("Unknown probe_kind")
    if not isfinite(options["regression_tolerance"]) or options["regression_tolerance"] < 0:
        raise ValueError("regression_tolerance must be nonnegative")
    return config, options



def load_search_config(path):
    # A problem adapter owns its input format, environment and module contracts.
    # Legacy search configs have no selector and continue to use packing_3d.
    raw = read_json(Path(path).resolve())
    spec = raw.get("problem", "packing_3d")
    from .problems import get_problem
    problem = get_problem(spec)
    if spec != "packing_3d":
        config, options = problem.load_search_config(Path(path).resolve())
        roles = tuple(problem.roles)
        if (not roles or len(set(roles)) != len(roles) or
                any(not isinstance(r, str) or not r.isidentifier() for r in roles)):
            raise ValueError("Problem roles must be distinct valid identifiers")
        selected = options.get("roles", list(roles))
        if not selected or len(set(selected)) != len(selected) or any(r not in roles for r in selected):
            raise ValueError("Search roles must be a nonempty unique subset of problem roles")
        options["roles"] = list(selected)
        options["search"]["module_roles"] = list(roles)
        options["problem"] = spec
        config["problem"] = spec
        return config, options
    config, options = load_optimization_config(path)
    options["problem"] = spec
    config["problem"] = spec
    search = {**STRATEGY_DEFAULTS, "strategy": "pareto_coevolution", "iterations": 8, "max_depth": 8,
              "action_exploration": .1, "seed": config["seed"],
              "max_feedback_chars": 90000, **options.get("search", {})}
    validate_strategy_options(search)
    for k in ("iterations", "max_depth", "max_feedback_chars"):
        if type(search[k]) is not int or search[k] < (4000 if k == "max_feedback_chars" else 1):
            raise ValueError(f"Invalid search.{k}")
    for k in ("llm_trace_cases", "llm_steps_per_case"):
        if k in search and (type(search[k]) is not int or search[k] < 1):
            raise ValueError(f"Invalid search.{k}")
    if not isfinite(search["action_exploration"]) or search["action_exploration"] < 0:
        raise ValueError("Invalid search.action_exploration")
    if "failure_gain_penalty" in search:
        val = search["failure_gain_penalty"]
        if type(val) is bool or not isinstance(val, (int, float)) or not isfinite(val) or val < 0:
            raise ValueError("search.failure_gain_penalty must be nonnegative")
    for k in ("max_llm_responses", "max_evaluated_episodes"):
        if search.get(k) is not None and (type(search[k]) is not int or search[k] < 1):
            raise ValueError(f"search.{k} must be a positive integer or None")
    options["search"] = search
    refinement = {"enabled": False, "max_base_mean_drop": .002,
                  "base_preservation": "hard", "base_penalty_weight": 1.,
                  "witnesses_per_prompt": 2, "max_state_boxes": 24,
                  "anchor_interval": 4, "bridge_window": 8,
                  "max_bridge_fraction": .5, "max_bridge_streak": 2,
                  **search.get("refinement", {})}
    if type(refinement["enabled"]) is not bool:
        raise ValueError("search.refinement.enabled must be boolean")
    if (refinement["base_preservation"] not in ("hard", "soft") or
            type(refinement["base_penalty_weight"]) is bool or
            not isinstance(refinement["base_penalty_weight"], (int,float)) or
            not isfinite(refinement["base_penalty_weight"]) or refinement["base_penalty_weight"] < 0):
        raise ValueError("Invalid refinement base preservation/penalty")
    if refinement["enabled"]:
        ids = refinement.get("base_instance_ids", [])
        dev_ids = {read_json(Path(p))["instance_id"] for p in options["development_cases"]}
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= dev_ids:
            raise ValueError("refinement.base_instance_ids must be unique development instance IDs")
        for key in ("witnesses_per_prompt", "max_state_boxes", "anchor_interval", "bridge_window", "max_bridge_streak"):
            if type(refinement[key]) is not int or refinement[key] < 1:
                raise ValueError("Invalid refinement." + key)
        if refinement["witnesses_per_prompt"] > search.get("llm_trace_cases", 3):
            raise ValueError("Protected witnesses exceed trace case budget")
        if (not isfinite(refinement["max_base_mean_drop"]) or refinement["max_base_mean_drop"] < 0 or
                not 0 <= refinement["max_bridge_fraction"] <= 1):
            raise ValueError("Invalid refinement preservation/exposure bounds")
    search["refinement"] = refinement
    local = {"enabled": False, "strength": .2, "radius": .12, "recovery_cases": 2,
             **refinement.get("local_repair", {})}
    if type(local["enabled"]) is not bool:
        raise ValueError("refinement.local_repair.enabled must be boolean")
    if local["enabled"]:
        if (not refinement["enabled"] or not isfinite(local["strength"]) or not 0 <= local["strength"] <= .5 or
                not isfinite(local["radius"]) or not 0 <= local["radius"] <= .35 or
                type(local["recovery_cases"]) is not int or not 1 <= local["recovery_cases"] <= 3):
            raise ValueError("Invalid local repair configuration")
    refinement["local_repair"] = local
    search["module_roles"] = list(problem.roles)
    dependencies = search.get("module_dependencies", {role: [peer for peer in options["roles"] if peer != role]
                                                       for role in options["roles"]})
    if (not isinstance(dependencies, dict) or set(dependencies) != set(options["roles"]) or
            any(not isinstance(neighbors, list) or any(n not in options["roles"] or n == role for n in neighbors)
                for role, neighbors in dependencies.items())):
        raise ValueError("search.module_dependencies must map each module to other configured modules")
    search["module_dependencies"] = dependencies
    if not isfinite(search.get("dependency_weight", 0.0)) or search.get("dependency_weight", 0.0) < 0:
        raise ValueError("search.dependency_weight must be finite and nonnegative")
    if (not isinstance(search.get("retention_max_mean_drop", 0.0), (int, float)) or
            not isfinite(search.get("retention_max_mean_drop", 0.0)) or
            search.get("retention_max_mean_drop", 0.0) < 0):
        raise ValueError("search.retention_max_mean_drop must be finite and nonnegative")
    if search.get("retention_max_cluster_drop") is not None:
        val = search["retention_max_cluster_drop"]
        if type(val) is bool or not isinstance(val, (int, float)) or not isfinite(val) or val < 0:
            raise ValueError("search.retention_max_cluster_drop must be finite and nonnegative or None")
    if search.get("seed_first_combination") is not None:
        if search["seed_first_combination"] not in ("face_points", "pct_ems", "heightmap_contact", "ems_bestfit"):
            raise ValueError("search.seed_first_combination must be 'face_points', 'pct_ems', 'heightmap_contact', 'ems_bestfit', or None")
    if type(search.get("seed_generator_all_initials", False)) is not bool:
        raise ValueError("search.seed_generator_all_initials must be boolean")
    replay = {"enabled": False, "max_cases": 2, "fraction": .5, "min_effect": .01,
              **search.get("replay_guidance", {})}
    if (type(replay["enabled"]) is not bool or type(replay["max_cases"]) is not int or
            replay["max_cases"] < 1 or not isinstance(replay["fraction"], (int, float)) or
            not 0 <= replay["fraction"] < 1 or not isinstance(replay["min_effect"], (int, float)) or
            not isfinite(replay["min_effect"]) or replay["min_effect"] < 0):
        raise ValueError("Invalid search.replay_guidance")
    replay["roles"] = list(options["roles"])
    search["replay_guidance"] = replay
    search["module_pool"] = {"enabled": False, **search.get("module_pool", {})}
    if search.get("action_policy", "coverage") not in ("coverage", "contextual"):
        raise ValueError("search.action_policy must be coverage or contextual")
    if (type(search["module_pool"]["enabled"]) is not bool or
            type(search.get("action_coverage", False)) is not bool):
        raise ValueError("search.module_pool.enabled and search.action_coverage must be boolean")
    options["collaboration"] = {"enabled": True, **options.get("collaboration", {})}
    if type(options["collaboration"]["enabled"]) is not bool:
        raise ValueError("collaboration.enabled must be boolean")
    collab = options["collaboration"]
    collab.setdefault("mode", "full" if collab["enabled"] else "single")
    collab.setdefault("max_reviews", 6)
    collab.setdefault("improvement_threshold", .005)
    collab.setdefault("regression_threshold", .05)
    if "rescue_drop_threshold" in collab:
        val = collab["rescue_drop_threshold"]
        if type(val) is bool or not isinstance(val, (int, float)) or not isfinite(val) or val < 0:
            raise ValueError("collaboration.rescue_drop_threshold must be nonnegative")
    if (collab["mode"] not in ("single", "adaptive", "full") or
            type(collab["max_reviews"]) is not int or collab["max_reviews"] < 0 or
            any(not isinstance(collab[k], (int, float)) or not isfinite(collab[k]) or collab[k] < 0
                for k in ("improvement_threshold", "regression_threshold"))):
        raise ValueError("Invalid collaboration settings")
    if type(search.get("initial_combinations", 1)) is not int or not (1 <= search.get("initial_combinations", 1) <= 12):
        raise ValueError("search.initial_combinations must be an integer in 1..12")

    # Coevolution archive, retention gate, multi-fidelity racing, multi-suffix replay, and inner CMA-ES options.
    raw_v4c = options.get("v4c") or {}
    v4c = {
        "archive_mode": str(raw_v4c.get("archive_mode", "legacy_gate")).strip().lower(),
        "include_latency": bool(raw_v4c.get("include_latency", False)),
        "parent_mean_floor_gap": float(raw_v4c.get("parent_mean_floor_gap", 0.025)),
        "cvar_alpha": float(raw_v4c.get("cvar_alpha", 0.10)),
        "latency_cap_ms": float(raw_v4c.get("latency_cap_ms", 500.0)),
        "multifidelity": {
            "enabled": False,
            "fast_cases": 24,
            "confidence_z": 1.65,
            "min_full_evals": 4,
            **(raw_v4c.get("multifidelity") or {}),
        },
        "multi_suffix": {
            "enabled": False,
            "k_suffixes": 5,
            "max_cases": 6,
            "tail_alpha": 0.25,
            "epistasis_threshold": 0.25,
            "max_flip_rate": 0.40,
            **(raw_v4c.get("multi_suffix") or {}),
        },
        "bilevel_cmaes": {
            "enabled": False,
            "on_generator_edit": True,
            "on_high_epistasis": True,
            "proxy_cases": 24,
            "val_cases": 24,
            "popsize": 8,
            "max_iters": 4,
            "sigma0": 0.28,
            "trust_bound": 1.25,
            "l2_reg": 0.002,
            "cvar_lambda": 0.30,
            "latency_lambda": 0.0,
            "min_improvement": 0.002,
            "max_params": 12,
            **(raw_v4c.get("bilevel_cmaes") or {}),
        },
    }
    if v4c["archive_mode"] not in ("legacy_gate", "pareto"):
        raise ValueError("v4c.archive_mode must be 'legacy_gate' or 'pareto'")
    if v4c["multi_suffix"]["enabled"]:
        search["replay_guidance"]["multi_suffix"] = dict(v4c["multi_suffix"])
    options["v4c"] = v4c

    options["critic"].setdefault("seed", config["seed"])
    if options.get("feedback_variant"):
        from .feedback import apply_variant
        options = apply_variant(options, options["feedback_variant"])
    return config, options

