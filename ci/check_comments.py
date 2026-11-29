"""Lint non-docstring comments and displaced prose in ``src/gatac/``."""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC_ROOT = REPO_ROOT / "src" / "gatac"
MAX_QUIRK_CONTINUATIONS = 3

_BARE_DIRECTIVE_PART = (
    r"(?:"
    r"noqa(?::\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*)?"
    r"|type:\s*ignore\[[a-z0-9-]+(?:\s*,\s*[a-z0-9-]+)*\]"
    r"|pragma:\s*no\s+cover"
    r")"
)
_BARE_DIRECTIVE_RE = re.compile(rf"^#\s*{_BARE_DIRECTIVE_PART}(?:\s+#\s*{_BARE_DIRECTIVE_PART})*\s*$")
_PY_QUIRK_RE = re.compile(r"^#\s*QUIRK\(([^()]+)\):\s*(.+)$")
_C_LINE_QUIRK_RE = re.compile(r"^//\s*QUIRK\(([^()]+)\):\s*(.+)$")
_C_BLOCK_QUIRK_RE = re.compile(r"^/\*\s*QUIRK\(([^()]+)\):\s*(.+?)\s*\*/$", re.DOTALL)
_BANNER_LINE_RE = re.compile(r"^(?:#|//)\s*[-=~_*#─═]{3,}\s*$")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

_KERNEL_SOURCE_SPECS: dict[str, tuple[tuple[int, ...], frozenset[str]]] = {
    "RawKernel": ((0,), frozenset({"code"})),
    "RawModule": ((0,), frozenset({"code"})),
    "ElementwiseKernel": (
        (0, 1, 2, 5),
        frozenset({"in_params", "out_params", "operation", "preamble", "loop_prep"}),
    ),
    "ReductionKernel": (
        (0, 1, 2, 3, 4, 5),
        frozenset({"in_params", "out_params", "map_expr", "reduce_expr", "post_map_expr", "identity", "preamble"}),
    ),
}

_EXEMPT_CU_SOURCES: dict[str, frozenset[str]] = {
    "src/gatac/tobias/footprint.py": frozenset({"_minpack_relu.cu"}),
}

_HINT = (
    "Hint: delete narration/banners; in src/gatac/, only bare directives "
    "(# noqa[: CODES], # type: ignore[codes], # pragma: no cover) and "
    "# QUIRK(<external source>): <reason> (external library/GPU/OS bugs or upstream parity only — "
    "do not re-tag narration or move it into docstrings) are allowed. See AGENTS.md."
)


@dataclass(frozen=True)
class Violation:
    """Single lint violation in a source file."""

    path: str
    line: int
    kind: str
    message: str

    def format(self) -> str:
        """Render the violation as a single ``path:line: [kind] message`` line."""
        return f"{self.path}:{self.line}: [{self.kind}] {self.message}"


def _valid_quirk(match: re.Match[str] | None) -> bool:
    if match is None:
        return False
    source = match.group(1).strip()
    reason = match.group(2).strip()
    return bool(source) and bool(_HAS_ALNUM_RE.search(source)) and bool(_HAS_ALNUM_RE.search(reason))


def _check_python_comments(source: str, rel_path: str) -> list[Violation]:
    lines = source.splitlines()
    violations: list[Violation] = []
    try:
        tokens = [tok for tok in tokenize.generate_tokens(io.StringIO(source).readline) if tok.type == tokenize.COMMENT]
    except tokenize.TokenError as exc:
        line_no = exc.args[1][0] if len(exc.args) > 1 and isinstance(exc.args[1], tuple) else 1
        return [Violation(rel_path, line_no, "syntax", f"tokenize error: {exc.args[0]}")]

    active_quirk_col: int | None = None
    active_quirk_line = -10
    active_quirk_cont = 0

    for tok in tokens:
        line_no, col = tok.start
        text = tok.string
        before = lines[line_no - 1][:col].strip() if line_no <= len(lines) else ""
        is_standalone = not before

        if _BARE_DIRECTIVE_RE.match(text):
            active_quirk_col = None
            continue

        if _valid_quirk(_PY_QUIRK_RE.match(text)):
            if is_standalone:
                active_quirk_col = col
                active_quirk_line = line_no
                active_quirk_cont = 0
            else:
                active_quirk_col = None
            continue

        if (
            is_standalone
            and active_quirk_col is not None
            and col == active_quirk_col
            and line_no == active_quirk_line + 1
            and active_quirk_cont < MAX_QUIRK_CONTINUATIONS
            and not _BANNER_LINE_RE.match(text)
            and bool(_HAS_ALNUM_RE.search(text[1:]))
        ):
            active_quirk_line = line_no
            active_quirk_cont += 1
            continue

        active_quirk_col = None
        preview = text if len(text) <= 80 else text[:77] + "..."
        violations.append(Violation(rel_path, line_no, "comment", f"disallowed comment: {preview}"))

    return violations


def _is_str_constant_expr(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _is_disallowed_prose_expr(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Expr):
        return False
    if isinstance(stmt.value, ast.JoinedStr):
        return True
    return isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bytes)


def _is_public_attr_assignment(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assign):
        return (
            len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) and not stmt.targets[0].id.startswith("_")
        )
    if isinstance(stmt, ast.AnnAssign):
        return isinstance(stmt.target, ast.Name) and not stmt.target.id.startswith("_")
    return False


def _check_stmt_block(
    stmts: list[ast.stmt],
    *,
    allow_leading_docstring: bool,
    allow_attr_docstrings: bool,
    rel_path: str,
    violations: list[Violation],
) -> None:
    for idx, stmt in enumerate(stmts):
        if _is_disallowed_prose_expr(stmt):
            violations.append(
                Violation(rel_path, stmt.lineno, "string-stmt", "disallowed standalone f-string/bytes statement")
            )
            continue

        if _is_str_constant_expr(stmt):
            if idx == 0 and allow_leading_docstring:
                continue
            if idx > 0 and allow_attr_docstrings and _is_public_attr_assignment(stmts[idx - 1]):
                continue
            violations.append(
                Violation(rel_path, stmt.lineno, "string-stmt", "disallowed standalone string literal statement")
            )
            continue

        if isinstance(stmt, ast.ClassDef):
            _check_stmt_block(
                stmt.body,
                allow_leading_docstring=True,
                allow_attr_docstrings=True,
                rel_path=rel_path,
                violations=violations,
            )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_stmt_block(
                stmt.body,
                allow_leading_docstring=True,
                allow_attr_docstrings=False,
                rel_path=rel_path,
                violations=violations,
            )
        else:
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list) and child and isinstance(child[0], ast.stmt):
                    _check_stmt_block(
                        child,
                        allow_leading_docstring=False,
                        allow_attr_docstrings=False,
                        rel_path=rel_path,
                        violations=violations,
                    )
            if isinstance(stmt, (ast.Try, ast.TryStar)):
                for handler in stmt.handlers:
                    _check_stmt_block(
                        handler.body,
                        allow_leading_docstring=False,
                        allow_attr_docstrings=False,
                        rel_path=rel_path,
                        violations=violations,
                    )
            elif isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    _check_stmt_block(
                        case.body,
                        allow_leading_docstring=False,
                        allow_attr_docstrings=False,
                        rel_path=rel_path,
                        violations=violations,
                    )


def _check_displaced_strings(tree: ast.Module, rel_path: str) -> list[Violation]:
    violations: list[Violation] = []
    _check_stmt_block(
        tree.body,
        allow_leading_docstring=True,
        allow_attr_docstrings=True,
        rel_path=rel_path,
        violations=violations,
    )
    return violations


def _lex_cuda_comments(code: str, base_line: int, rel_path: str) -> list[Violation]:
    violations: list[Violation] = []
    n = len(code)
    i = 0
    line_offset = 0
    line_start = 0

    active_quirk_col: int | None = None
    active_quirk_line = -10
    active_quirk_cont = 0

    while i < n:
        ch = code[i]
        if ch == "\n":
            line_offset += 1
            i += 1
            line_start = i
            continue

        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                c = code[i]
                if c == "\\" and i + 1 < n:
                    if code[i + 1] == "\n":
                        line_offset += 1
                        line_start = i + 2
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                if c == "\n":
                    line_offset += 1
                    i += 1
                    line_start = i
                    break
                i += 1
            continue

        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            col = i - line_start
            before = code[line_start:i].strip()
            is_standalone = not before
            end = code.find("\n", i)
            if end == -1:
                end = n
            text = code[i:end]
            cur_line = base_line + line_offset

            if _valid_quirk(_C_LINE_QUIRK_RE.match(text)):
                if is_standalone:
                    active_quirk_col = col
                    active_quirk_line = cur_line
                    active_quirk_cont = 0
                else:
                    active_quirk_col = None
            elif (
                is_standalone
                and active_quirk_col is not None
                and col == active_quirk_col
                and cur_line == active_quirk_line + 1
                and active_quirk_cont < MAX_QUIRK_CONTINUATIONS
                and not _BANNER_LINE_RE.match(text)
                and bool(_HAS_ALNUM_RE.search(text[2:]))
            ):
                active_quirk_line = cur_line
                active_quirk_cont += 1
            else:
                active_quirk_col = None
                preview = text if len(text) <= 80 else text[:77] + "..."
                violations.append(Violation(rel_path, cur_line, "cuda-comment", f"disallowed CUDA comment: {preview}"))

            i = end
            continue

        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            active_quirk_col = None
            cur_line = base_line + line_offset
            end = code.find("*/", i + 2)
            if end == -1:
                text = code[i:]
                end_pos = n
            else:
                text = code[i : end + 2]
                end_pos = end + 2
            if not _valid_quirk(_C_BLOCK_QUIRK_RE.match(text)):
                preview = text.splitlines()[0]
                if len(preview) > 80:
                    preview = preview[:77] + "..."
                violations.append(
                    Violation(rel_path, cur_line, "cuda-comment", f"disallowed CUDA block comment: {preview}")
                )
            newlines = text.count("\n")
            if newlines:
                line_offset += newlines
                line_start = i + text.rfind("\n") + 1
            i = end_pos
            continue

        i += 1

    return violations


def _kernel_call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name) and call.func.id in _KERNEL_SOURCE_SPECS:
        return call.func.id
    if isinstance(call.func, ast.Attribute) and call.func.attr in _KERNEL_SOURCE_SPECS:
        return call.func.attr
    return None


def _is_exempt_cu_path_expr(expr: ast.expr, rel_path: str) -> bool:
    allowed_names = _EXEMPT_CU_SOURCES.get(rel_path)
    if not allowed_names:
        return False
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return Path(expr.value).name in allowed_names
    return (
        isinstance(expr, ast.BinOp)
        and isinstance(expr.op, ast.Div)
        and isinstance(expr.right, ast.Constant)
        and isinstance(expr.right.value, str)
        and expr.right.value in allowed_names
    )


def _is_exempt_cu_read(expr: ast.expr, rel_path: str) -> bool:
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "read_text"
        and _is_exempt_cu_path_expr(expr.func.value, rel_path)
    )


def _param_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _assigned_names(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
    return names


def _resolve_cuda_expr(
    expr: ast.expr,
    scopes: list[dict[str, ast.expr | None]],
    rel_path: str,
    seen: frozenset[str] = frozenset(),
) -> list[tuple[int, str]] | None:
    if _is_exempt_cu_read(expr, rel_path):
        return []
    if isinstance(expr, ast.Constant):
        if isinstance(expr.value, str):
            return [(expr.lineno, expr.value)]
        if expr.value is None or isinstance(expr.value, (int, float, bool)):
            return []
        return None
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _resolve_cuda_expr(expr.left, scopes, rel_path, seen)
        right = _resolve_cuda_expr(expr.right, scopes, rel_path, seen)
        if left is None or right is None:
            return None
        return left + right
    if isinstance(expr, ast.JoinedStr):
        parts: list[tuple[int, str]] = []
        for value in expr.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append((value.lineno, value.value))
            elif isinstance(value, ast.FormattedValue):
                nested = _resolve_cuda_expr(value.value, scopes, rel_path, seen)
                if nested is None:
                    return None
                parts.extend(nested)
        return parts
    if isinstance(expr, ast.Name):
        if expr.id in seen:
            return None
        for scope in reversed(scopes):
            if expr.id in scope:
                bound = scope[expr.id]
                if bound is None:
                    return None
                return _resolve_cuda_expr(bound, scopes, rel_path, seen | {expr.id})
        return None
    return None


class _CudaKernelVisitor(ast.NodeVisitor):
    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.scopes: list[dict[str, ast.expr | None]] = []
        self.violations: list[Violation] = []

    def _visit_block(self, stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            self._visit_stmt(stmt)

    def _visit_branch(self, stmts: list[ast.stmt]) -> set[str]:
        saved = dict(self.scopes[-1])
        self._visit_block(stmts)
        mutated = _assigned_names(stmts)
        self.scopes[-1] = saved
        return mutated

    def _visit_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Assign):
            self.visit(stmt.value)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    self.scopes[-1][target.id] = stmt.value
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                self.visit(stmt.value)
                if isinstance(stmt.target, ast.Name):
                    self.scopes[-1][stmt.target.id] = stmt.value
            return
        if isinstance(stmt, ast.AugAssign):
            self.visit(stmt.value)
            if isinstance(stmt.target, ast.Name):
                prev = self.scopes[-1].get(stmt.target.id)
                if prev is not None and isinstance(stmt.op, ast.Add):
                    self.scopes[-1][stmt.target.id] = ast.BinOp(left=prev, op=ast.Add(), right=stmt.value)
                else:
                    self.scopes[-1][stmt.target.id] = None
            return
        if isinstance(stmt, ast.ClassDef):
            self.scopes.append({})
            self._visit_block(stmt.body)
            self.scopes.pop()
            self.scopes[-1][stmt.name] = None
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in stmt.decorator_list:
                self.visit(d)
            for d in (*stmt.args.defaults, *(x for x in stmt.args.kw_defaults if x is not None)):
                self.visit(d)
            self.scopes.append(dict.fromkeys(_param_names(stmt.args), None))
            self._visit_block(stmt.body)
            self.scopes.pop()
            self.scopes[-1][stmt.name] = None
            return
        if isinstance(stmt, ast.If):
            self.visit(stmt.test)
            mutated = self._visit_branch(stmt.body) | self._visit_branch(stmt.orelse)
            for name in mutated:
                self.scopes[-1][name] = None
            return
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            if isinstance(stmt, ast.While):
                self.visit(stmt.test)
            else:
                self.visit(stmt.iter)
            mutated = _assigned_names(stmt.body) | _assigned_names(stmt.orelse)
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                for node in ast.walk(stmt.target):
                    if isinstance(node, ast.Name):
                        mutated.add(node.id)
            for name in mutated:
                self.scopes[-1][name] = None
            self._visit_branch(stmt.body)
            self._visit_branch(stmt.orelse)
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self.visit(item.context_expr)
                if item.optional_vars is not None:
                    for node in ast.walk(item.optional_vars):
                        if isinstance(node, ast.Name):
                            self.scopes[-1][node.id] = None
            self._visit_block(stmt.body)
            return
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            mutated = self._visit_branch(stmt.body) | self._visit_branch(stmt.orelse)
            for handler in stmt.handlers:
                mutated |= self._visit_branch(handler.body)
                if handler.name:
                    mutated.add(handler.name)
            for name in mutated:
                self.scopes[-1][name] = None
            self._visit_block(stmt.finalbody)
            return
        if isinstance(stmt, ast.Match):
            self.visit(stmt.subject)
            mutated = set()
            for case in stmt.cases:
                mutated |= self._visit_branch(case.body)
            for name in mutated:
                self.scopes[-1][name] = None
            return
        self.visit(stmt)

    def visit_Module(self, node: ast.Module) -> None:
        self.scopes.append({})
        self._visit_block(node.body)
        self.scopes.pop()

    def visit_Call(self, node: ast.Call) -> None:
        kernel_name = _kernel_call_name(node)
        if kernel_name is not None:
            pos_indices, kw_names = _KERNEL_SOURCE_SPECS[kernel_name]
            exprs: list[ast.expr] = [node.args[i] for i in pos_indices if i < len(node.args)]
            exprs.extend(kw.value for kw in node.keywords if kw.arg in kw_names)
            if kernel_name == "RawModule":
                for kw in node.keywords:
                    if kw.arg == "path" and not _is_exempt_cu_path_expr(kw.value, self.rel_path):
                        self.violations.append(
                            Violation(
                                self.rel_path,
                                kw.value.lineno,
                                "cuda-unresolved",
                                f"unresolved RawModule path expression: {ast.unparse(kw.value)}",
                            )
                        )
            for expr in exprs:
                resolved = _resolve_cuda_expr(expr, self.scopes, self.rel_path)
                if resolved is None:
                    self.violations.append(
                        Violation(
                            self.rel_path,
                            expr.lineno,
                            "cuda-unresolved",
                            f"unresolved {kernel_name} source expression: {ast.unparse(expr)}",
                        )
                    )
                    continue
                for line_no, text in resolved:
                    self.violations.extend(_lex_cuda_comments(text, line_no, self.rel_path))
        self.generic_visit(node)


def check_source(source: str, rel_path: str) -> list[Violation]:
    """Return all comment, displaced-string, and embedded-CUDA violations for a Python source."""
    violations = _check_python_comments(source, rel_path)
    if any(v.kind == "syntax" for v in violations):
        return violations
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        violations.append(Violation(rel_path, exc.lineno or 1, "syntax", f"syntax error: {exc.msg}"))
        return violations
    violations.extend(_check_displaced_strings(tree, rel_path))
    visitor = _CudaKernelVisitor(rel_path)
    visitor.visit(tree)
    violations.extend(visitor.violations)
    violations.sort(key=lambda v: (v.line, v.kind, v.message))
    return violations


def _to_rel_path(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _discover_python_files(src_root: Path) -> list[Path]:
    return sorted(p for p in src_root.rglob("*.py") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enforce zero prose comments (except QUIRK tags) in src/gatac/.")
    parser.add_argument("files", nargs="*", help="Python files to check (defaults to all files under src/gatac/).")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    paths = [Path(f) for f in args.files] if args.files else _discover_python_files(repo_root / "src" / "gatac")

    failed = False
    for path in paths:
        rel_path = _to_rel_path(path, repo_root)
        violations = check_source(path.read_text(encoding="utf-8"), rel_path)
        if violations:
            failed = True
            for v in violations:
                print(v.format(), file=sys.stderr)

    if failed:
        print(_HINT, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
