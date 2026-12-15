"""Explicit response-code subset. Syntax and entrypoint checks are not a security proof."""

import ast
from ..domain import ContractError, ErrorCode

ENTRYPOINTS = {"generator": ("generate_candidates", ["state", "item", "config"]),
              "scorer": ("score_candidates", ["state", "item", "candidates", "goal"])}
ALLOWED_IMPORTS = {
    "math": None,
    "itertools": None,
    "llm_ahd_3dbpp.domain": {"StateView", "Item", "PlacedItem", "PlacementCandidate", "GeneratorConfig", "GoalConfig"},
    "llm_ahd_3dbpp.heuristics.primitives": {"face_points", "unique_rotations"},
    "llm_ahd_3dbpp.geometry": {"is_within_bounds", "overlaps", "support_ratio", "rectangle_union_area"},
    "llm_ahd_3dbpp.heuristics.pct_ems": {"ems_candidates", "empty_maximal_spaces", "supported_ems_candidates"},
}
FORBIDDEN_NAMES = {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr",
                   "globals", "locals", "vars", "input", "breakpoint", "help", "type", "object", "id", "hash"}


def check_source(code, role):
    """
    静态检查，不执行 G/S，也不判断装箱效果。
    依次检查语法；顶层仅导入/函数/文档；导入白名单、禁止反射/状态写入；
    装饰器和默认值限制；唯一入口的名字、参数名/顺序、无默认值。
    成功返回入口名，失败抛带阶段的 ContractError。

    AST 不推导类型：unique_rotations(item.size) 语法合法，实参类型错误要运行
    才发现。返回值由 contracts.validate_output 检查，几何由 geometry 检查。
    """
    try:
        tree = ast.parse(code)
        compile(tree, "<policy_check>", "exec")
    except SyntaxError as exc:
        raise ContractError(ErrorCode.SYNTAX, "syntax_policy", f"Line {exc.lineno}: {exc.msg}", role) from exc
    for node in tree.body:
        docstring = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        if not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)) and not docstring:
            raise ContractError(ErrorCode.FORBIDDEN, "syntax_policy", "Only imports, functions and docstrings at top level", role)
    for node in ast.walk(tree):
        forbidden = isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.Yield, ast.YieldFrom))
        forbidden |= isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__"))
        forbidden |= isinstance(node, ast.Attribute) and node.attr.startswith("_")
        forbidden |= isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del))
        if forbidden:
            raise ContractError(ErrorCode.FORBIDDEN, "syntax_policy", f"Forbidden construct at line {node.lineno}", role)
        if isinstance(node, ast.Import):
            if any(alias.name not in ("math", "itertools") for alias in node.names):
                raise ContractError(ErrorCode.FORBIDDEN, "syntax_policy",
                                    f"Line {node.lineno}: {ast.unparse(node)}. Only math/itertools module imports allowed; "
                                    "use explicit from-imports for permitted project types/helpers, or remove unused imports", role)
        if isinstance(node, ast.ImportFrom):
            allowed = ALLOWED_IMPORTS.get(node.module, set())
            if node.level or node.module not in ALLOWED_IMPORTS or any(
                    a.name.startswith("_") or a.name == "*" or (allowed is not None and a.name not in allowed) for a in node.names):
                raise ContractError(ErrorCode.FORBIDDEN, "syntax_policy",
                                    f"Line {node.lineno}: {ast.unparse(node)}. Import outside allowed primitives; "
                                    "use only explicitly permitted names, without wildcard or relative imports", role)
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                raise ContractError(ErrorCode.FORBIDDEN, "syntax_policy", "Decorators are not allowed", role)
            try:
                for value in node.args.defaults + [v for v in node.args.kw_defaults if v is not None]:
                    ast.literal_eval(value)
            except (ValueError, TypeError):
                raise ContractError(ErrorCode.FORBIDDEN, "syntax_policy", "Function defaults must be literals", role)
    name, args = ENTRYPOINTS[role]
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(entries) != 1:
        raise ContractError(ErrorCode.INTERFACE, "interface", f"Require exactly one {name}", role)
    a = entries[0].args
    if ([v.arg for v in a.args] != args or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults):
        raise ContractError(ErrorCode.INTERFACE, "interface", f"Required signature: {name}({', '.join(args)})", role)
    return name
