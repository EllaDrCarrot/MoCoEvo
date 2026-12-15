"""Render Jinja2 prompt templates from the repository-level prompts/ directory.

Prompt templates are maintained externally under prompts/; this module never reads
development or evaluation instances directly.
"""

from pathlib import Path
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from ..domain import SCHEMA_VERSION
from ..feedback import render_diagnostic_card
from ..metrics import objective_spec
from ..execution.ast_policy import ALLOWED_IMPORTS, ENTRYPOINTS

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
TEMPLATES = Environment(
    loader=FileSystemLoader(PROMPT_DIR, encoding="utf-8"),
    autoescape=False,  # 输出是发给 LLM 的纯文本，不是 HTML。
    undefined=StrictUndefined,  # 模板变量拼错时直接指出，不静默变成空字符串。
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)


def build_prompts(role, config, peer_code=None, initial_generation=False, diversity_note=None):
    entrypoint, args = ENTRYPOINTS[role]
    signature = f"{entrypoint}({', '.join(args)})"
    response = {"schema_version": SCHEMA_VERSION, "module_role": role, "language": "python",
                "entrypoint": entrypoint, "code": f"def {signature}:\n    return []\n"}
    context = {key: config[key] for key in ("protocol", "generator", "goal", "execution")}
    context.update(role=role, signature=signature, peer_code=peer_code,
                   objective=config.get("objective", objective_spec()),
                   initial_generation=initial_generation,
                   diversity_note=diversity_note,
                   allowed_imports={k: sorted(v) if v else "public members" for k, v in ALLOWED_IMPORTS.items()},
                   response_template=response)
    return tuple(TEMPLATES.get_template(name).render(context) for name in ("system.j2", "module.j2"))


def build_repair_prompt(role, error):
    """G/S 共用修复模板；只传检查错误，不传装箱实例或成绩。"""
    return TEMPLATES.get_template("repair.j2").render(
        role=role, stage=error.stage, error_code=error.code.value, error_message=error.message,
    )


def build_improvement_prompt(role, parent_code, peer_code, feedback, search_operator=None,
                             draft_code=None, peer_review=None, task_guidance=None):
    return TEMPLATES.get_template("improve.j2").render(
        role=role, parent_code=parent_code, peer_code=peer_code, feedback=feedback,
        diagnostic_card=render_diagnostic_card(feedback),
        search_operator=search_operator, draft_code=draft_code, peer_review=peer_review,
        task_guidance=task_guidance,
    )


def build_peer_review_prompt(role, target_role, target_code, own_code, feedback, search_operator, config, task_guidance=None):
    return TEMPLATES.get_template("peer_review.j2").render(
        role=role, target_role=target_role, target_code=target_code, own_code=own_code,
        feedback=feedback, diagnostic_card=render_diagnostic_card(feedback),
        search_operator=search_operator, protocol=config["protocol"],
        generator=config["generator"], task_guidance=task_guidance,
    )
