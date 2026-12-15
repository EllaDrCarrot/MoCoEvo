"""Supplier-independent boundary; usage/cost remain nullable."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from ..domain import SCHEMA_VERSION, ContractError, ErrorCode
from ..execution.ast_policy import ENTRYPOINTS


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost: float | None = None


def _builtin_fake_payload(role: str) -> str:
    heuristics_dir = Path(__file__).resolve().parents[1] / "heuristics"
    if role == "generator":
        code = (heuristics_dir / "pct_ems_generator.py").read_text(encoding="utf-8")
        return json.dumps({
            "schema_version": SCHEMA_VERSION,
            "module_role": "generator",
            "language": "python",
            "entrypoint": ENTRYPOINTS["generator"][0],
            "code": code,
        })
    if role == "scorer":
        code = (heuristics_dir / "ems_bestfit_scorer.py").read_text(encoding="utf-8")
        return json.dumps({
            "schema_version": SCHEMA_VERSION,
            "module_role": "scorer",
            "language": "python",
            "entrypoint": ENTRYPOINTS["scorer"][0],
            "code": code,
        })
    if role == "connection_check":
        return "OK"
    if "review" in role:
        return json.dumps({
            "verdict": "approve",
            "issues": [],
            "suggestion": "Deterministic offline review stub.",
        })
    return json.dumps({"description": "offline stub", "code": ""})


class FakeProvider:
    """读固定响应或内置确定性离线模块，不依赖外部测试夹具或网络。"""
    def __init__(self, fixture_dir=None):
        self.fixture_dir = Path(fixture_dir) if fixture_dir else None

    def generate(self, *, role, messages):
        if self.fixture_dir is not None and (self.fixture_dir / f"{role}.json").is_file():
            text = (self.fixture_dir / f"{role}.json").read_text(encoding="utf-8")
        else:
            text = _builtin_fake_payload(role)
        prompt_chars = sum(len(str(m.get("content", ""))) for m in (messages or []))
        return ProviderResponse(
            text=text,
            prompt_tokens=max(1, prompt_chars // 4),
            completion_tokens=max(1, len(text) // 4),
            cost=0.0,
        )


def _extract_python_code_block(text: str, entrypoint: str) -> str | None:
    """Extract native fenced Python code block containing `def <entrypoint>(` (supports Thought + ```python)."""
    matches = re.findall(r"```(?:python|py)?\s*\r?\n(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    def_pat = re.compile(rf"(?m)^\s*def\s+{re.escape(entrypoint)}\s*\(")
    for block in reversed(matches):
        code = block.strip()
        if code and def_pat.search(code):
            return code
    # Also tolerate bare Python code without fences if it defines the entrypoint cleanly and is not JSON
    stripped = text.strip()
    if not stripped.startswith("{") and def_pat.search(stripped):
        # Trim leading Thought prose before first import/def/docstring line
        lines = stripped.splitlines()
        start_idx = 0
        for idx, ln in enumerate(lines):
            s = ln.lstrip()
            if s.startswith(("import ", "from ", "def ", '"""', "'''")):
                start_idx = idx
                break
        candidate = "\n".join(lines[start_idx:]).strip()
        if candidate and def_pat.search(candidate):
            return candidate
    return None


def parse_response(text, role):
    """Extract Python code from either Thought + ```python block or versioned JSON; AST checks follow."""
    try:
        raw = str(text or "").strip()
        entrypoint = ENTRYPOINTS[role][0]
        # 1. Try versioned JSON first if the response is pure JSON (or ```json fenced)
        json_candidate = raw
        lines = raw.splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in ("```json", "```") and lines[-1].strip() == "```":
            json_candidate = "\n".join(lines[1:-1]).strip()
        if json_candidate.startswith("{"):
            try:
                data = json.loads(json_candidate)
                if (isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION
                        and data.get("module_role") == role and data.get("language") == "python"
                        and data.get("entrypoint") == entrypoint
                        and isinstance(data.get("code"), str) and data["code"].strip()):
                    return data["code"]
            except (ValueError, TypeError):
                pass
        # 2. Extract native ```python ... ``` code block (allows concise Thought before code!)
        code = _extract_python_code_block(raw, entrypoint)
        if code:
            return code
        raise ValueError(
            f"Require either a ```python code block defining `def {entrypoint}(...)` "
            f"or versioned JSON with matching role, python language, entrypoint and nonempty code"
        )
    except (ValueError, TypeError) as exc:
        raise ContractError(ErrorCode.RESPONSE_PARSE, "response_parse", str(exc), role) from exc
