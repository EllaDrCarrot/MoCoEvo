"""One generation with bounded format/static-policy/interface repairs before evaluation."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter
from ..domain import ContractError, ErrorCode, ProgramEvaluation, program_id, to_data
from ..execution.ast_policy import check_source
from .prompts import build_prompts, build_repair_prompt, build_improvement_prompt, build_peer_review_prompt
from .provider import parse_response

class ModuleAgent:
    """两个角色共享生成流程，消息上下文在每次 generate 内独立创建。"""

    def __init__(self, role):
        self.role = role

    def generate(self, provider, config, store, *, improvement=None, peer_code=None, diversity_note=None) -> tuple[Path, ProgramEvaluation]:
        role = self.role
        system, user = build_prompts(role, config, peer_code, improvement is None, diversity_note=diversity_note)
        store.text(f"prompts/{role}.system.txt", system)
        store.text(f"prompts/{role}.user.txt", user)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if improvement is not None:
            prompt = build_improvement_prompt(role, **improvement)
            store.text(f"prompts/{role}.improve.txt", prompt)
            messages.append({"role": "user", "content": prompt})
        evaluation = ProgramEvaluation(None, role)
        attempts = []
        for attempt in range(config["agent"]["max_repairs"] + 1):
            store.json(f"prompts/{role}.attempt{attempt}.json", {"messages": messages})
            started = perf_counter()
            response = None
            try:
                response = provider.generate(role=role, messages=messages)
                store.text(f"responses/{role}.attempt{attempt}.raw.txt", response.text)
                store.text(f"responses/{role}.raw.txt", response.text)
                usage = {"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens,
                         "cost": response.cost, "seconds": perf_counter() - started}
                attempts.append({"attempt": attempt, **usage})
                store.json(f"responses/{role}.usage.json", {"attempts": attempts})
                code = parse_response(response.text, role)
                evaluation = replace(evaluation, response_parse_status="passed", program_id=program_id(code))
                store.text(f"programs/{role}.attempt{attempt}.py", code)
                check_source(code, role)
                evaluation = replace(evaluation, syntax_policy_status="passed", interface_status="passed", error_records=())
                path = store.text(f"programs/{role}.py", code)
                store.json(f"programs/{role}.meta.json", {"program_id": program_id(code), "module_role": role,
                                                        "frozen": True, "generation_attempts": attempt + 1})
                store.json(f"evaluations/{role}.json", evaluation)
                return path, evaluation
            except ContractError as exc:
                stage = exc.record.stage
                changes: dict[str, object] = {"error_records": (exc.record,)}
                if stage in ("response_parse", "syntax_policy", "interface"):
                    changes[f"{stage}_status"] = "failed"
                if stage == "interface":
                    changes["syntax_policy_status"] = "passed"
                evaluation = replace(evaluation, **changes)
                store.json(f"evaluations/{role}.attempt{attempt}.json", evaluation)
                store.json(f"evaluations/{role}.json", evaluation)
                # 生成阶段的违规可修复；每次仍重新检查，不反馈装箱成绩。
                repairable = exc.record.code in (ErrorCode.RESPONSE_PARSE, ErrorCode.SYNTAX,
                                                 ErrorCode.INTERFACE, ErrorCode.FORBIDDEN)
                if response is None or not repairable or attempt == config["agent"]["max_repairs"]:
                    raise
                messages.extend([{"role": "assistant", "content": response.text},
                                 {"role": "user", "content": build_repair_prompt(role, exc.record)}])
                evaluation = ProgramEvaluation(None, role)
        raise ValueError("agent.max_repairs must be nonnegative")

    def review(self, provider, config, store, *, target_role, target_code, own_code, feedback, search_operator, task_guidance=None):
        """The fixed peer agent critiques the draft's effect on their shared G/S policy."""
        from time import perf_counter
        prompt = build_peer_review_prompt(self.role, target_role, target_code, own_code,
                                          feedback, search_operator, config, task_guidance)
        store.text(f"collaboration/{self.role}.review.prompt.txt", prompt)
        started = perf_counter()
        response = provider.generate(role=self.role, messages=[{"role": "user", "content": prompt}])
        review = response.text.strip()
        store.text(f"collaboration/{self.role}.review.txt", review)
        store.json(f"responses/{self.role}.review.usage.json", {"attempts": [{
            "prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens,
            "cost": response.cost, "seconds": perf_counter() - started}]})
        return review
