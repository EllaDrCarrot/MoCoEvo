"""Online 3D packing adapter: task contracts, feedback and G/S execution."""

import json
from pathlib import Path

from ..agents.module_agent import ModuleAgent
from ..config import load_instance
from ..execution.ast_policy import check_source, ENTRYPOINTS
from ..evaluation import evaluate_pool
from ..feedback import load_feedback, prepare_feedback
from ..replay_guidance import collect_guidance
from ..search_state import behavior_key, load_node, reward
from ..search_tree import compare_cases


PACKING_GUIDANCE = {
    "generator": "Improve candidate position and orientation coverage for the fixed scorer within the allowed primitives and config.max_candidates budget.",
    "scorer": "Improve ranking of the verified legal candidates supplied by the fixed generator to maximize final container utilization.",
    "review": "Review interactions in candidate coverage, scoring trade-offs, runtime efficiency, and online constraints. Never suggest relaxing protocol rules.",
}


class PackingProblem:
    """Keep the existing online packing protocol and experimental behavior."""

    descriptor = json.loads(Path(__file__).with_name("packing_3d.json").read_text(encoding="utf-8"))
    name = descriptor["id"]
    roles = tuple(module["role"] for module in descriptor["modules"])

    def __init__(self):
        for module in self.descriptor["modules"]:
            if ENTRYPOINTS.get(module["role"]) != (module["entrypoint"], module["arguments"]):
                raise ValueError(f"Packing module interface disagrees with execution contract: {module['role']}")

    def load_instance(self, path, split):
        return load_instance(path, split)

    def read_node(self, store, name, roles):
        return load_node(store, name, roles)

    def evaluate(self, store, instances, config, programs, options, *,
                 record_traces=True, write_artifacts=True):
        return evaluate_pool(
            store, instances, config, programs, options["critic"]["height_penalty"],
            record_traces=record_traces, write_artifacts=write_artifacts,
        )

    def reward(self, cases, options):
        return reward(cases, options["critic"]["height_penalty"])

    def behavior_key(self, cases):
        return behavior_key(cases)

    def compare(self, parent, child, options):
        return compare_cases(parent, child, options["regression_tolerance"])

    def load_feedback(self, store, cases, config, options):
        return load_feedback(store, cases, config, options)

    def module_hint(self, node, feedback):
        cases = feedback.get("cases", [])
        if not cases:
            return None
        # Only hint generator when a clear majority (>=50%) of under-performing cases (<0.72 util)
        # suffer verified terminal coverage misses — avoids false-positive G spam on strong pct_ems.
        missed_cases = sum(
            1 for case in cases
            if float((case.get("metrics") or {}).get("objective") or 0.0) < 0.72
            and any(
                step.get("coverage_probe", {}).get("missed_legal_count", 0)
                and step.get("step_index") == case.get("metrics", {}).get("placed_count")
                for step in case.get("steps", [])
            )
        )
        threshold = max(2, (len(cases) + 1) // 2)
        witnessed = missed_cases >= threshold
        repeated = (node.incoming_role == "generator" and node.parent is not None
                    and node.parent.incoming_role == "generator")
        return "generator" if witnessed and not repeated else None

    def replay_guidance(self, path, parent, cache, instances, config, options):
        return collect_guidance(path, parent, cache, instances, config,
                                options["critic"]["height_penalty"],
                                {**options["search"]["replay_guidance"], "seed": options["search"]["seed"]},
                                options.get("replay_feedback"))

    def prepare_feedback(self, full, parent, role, elite, events, cache, config, options, replay):
        return prepare_feedback(full, parent, role, elite, events, cache, config, options, replay)

    def initial_module(self, role, programs, source_dir, seed_policy, provider, config, store, diversity_note=None):
        if source_dir is not None:
            code = (source_dir / f"{role}.py").read_text(encoding="utf-8")
        elif seed_policy:
            policy_files = {
                "face_points": ("baseline_generator.py", "baseline_scorer.py"),
                "pct_ems": ("pct_ems_generator.py", "baseline_scorer.py"),
                "heightmap_contact": ("heightmap_generator.py", "heightmap_contact_scorer.py"),
                "ems_bestfit": ("pct_ems_generator.py", "ems_bestfit_scorer.py"),
            }
            if seed_policy not in policy_files:
                raise ValueError(f"Unknown packing seed policy: {seed_policy}")
            gen_file, sco_file = policy_files[seed_policy]
            filename = gen_file if role == "generator" else sco_file
            code = (Path(__file__).resolve().parents[1] / "heuristics" / filename).read_text(encoding="utf-8")
        else:
            peer_code = programs["generator"].read_text(encoding="utf-8") if role == "scorer" and "generator" in programs else None
            return ModuleAgent(role).generate(
                provider, config, store, peer_code=peer_code, diversity_note=diversity_note
            )[0]
        check_source(code, role)
        return store.text(f"programs/{role}.py", code)

    def generate(self, role, codes, feedback, context, provider, config, store, **kwargs):
        local = (context or {}).get("local_refinement", {})
        if local.get("enabled"):
            from ..local_refinement import proposal_source, compose_local_scorer, editable_repair_source
            codes = dict(codes)
            if role == "scorer":
                codes["scorer"] = editable_repair_source(codes["scorer"])
            if kwargs.get("draft_code") and role == "scorer":
                kwargs["draft_code"] = proposal_source(kwargs["draft_code"])
        peer = next(r for r in self.roles if r != role)
        peer_limit = int((context or {}).get("peer_code_chars", 3200))
        peer_src = codes[peer]
        if len(peer_src) > peer_limit:
            peer_src = peer_src[:peer_limit] + "\n# ... (peer code truncated for prompt token budget)\n"
        improvement = {"parent_code": codes[role], "peer_code": peer_src,
                       "feedback": feedback, "search_operator": context,
                       "task_guidance": PACKING_GUIDANCE[role], **kwargs}
        path = ModuleAgent(role).generate(provider, config, store, improvement=improvement)[0]
        if local.get("enabled") and role == "scorer":
            from ..domain import program_id
            proposed = path.read_text(encoding="utf-8")
            store.text("local_repair/proposal.py", proposed)
            code = compose_local_scorer(context["anchor_scorer_code"], proposed,
                                        strength=local["strength"], radius=local["radius"])
            check_source(code, role)
            path = store.text("programs/scorer.py", code)
            meta_path = store.path / "programs/scorer.meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta.update(program_id=program_id(code), local_repair=True,
                        anchor_id=program_id(context["anchor_scorer_code"]), proposal_id=program_id(proposed))
            store.json("programs/scorer.meta.json", meta)
            eval_path = store.path / "evaluations/scorer.json"
            evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
            evaluation["program_id"] = program_id(code)
            store.json("evaluations/scorer.json", evaluation)
        return path

    def reviewer(self, role, roles):
        return next((r for r in roles if r != role), None)

    def review(self, reviewer, role, draft, codes, feedback, context, provider, config, store):
        peer_limit = int((context or {}).get("peer_code_chars", 3200))
        own_src = codes[reviewer]
        if len(own_src) > peer_limit:
            own_src = own_src[:peer_limit] + "\n# ... (own code truncated for prompt token budget)\n"
        return ModuleAgent(reviewer).review(provider, config, store, target_role=role,
            target_code=draft, own_code=own_src, feedback=feedback, search_operator=context,
            task_guidance=PACKING_GUIDANCE["review"])

    def promote_revision(self, role, revision_store, child_store):
        for relative in (f"programs/{role}.meta.json", f"evaluations/{role}.json"):
            child_store.text(relative, (revision_store.path / relative).read_text(encoding="utf-8"))

    def action_selector(self):
        from .packing_actions import choose_contextual_action
        return choose_contextual_action
