"""Fail if backend source files contain explanatory comments.

Shebangs and tool directives such as `# noqa` or `# type: ignore` are allowed
because they affect tooling rather than document the code. Docstrings are not
comments and remain allowed.
"""

from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path

ALLOWED_DIRECTIVE = re.compile(
    r"^#\s*(?:"
    r"noqa(?::\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*)?"
    r"|type:\s*ignore(?:\[[^\]]+\])?"
    r"|pragma:\s*no\s+cover"
    r"|fmt:\s*(?:on|off)"
    r"|pyright:\s*ignore(?:\[[^\]]+\])?"
    r")\s*$"
)

BACKEND_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {".venv", "__pycache__"}
SOURCE_SUFFIXES = {".py", ".mako"}


def _is_allowed_comment(comment: str, line_no: int) -> bool:
    if line_no == 1 and comment.startswith("#!"):
        return True
    return bool(ALLOWED_DIRECTIVE.match(comment))


def _source_files() -> list[Path]:
    files = []
    for path in BACKEND_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        if any(part in EXCLUDED_DIRS for part in path.relative_to(BACKEND_ROOT).parts):
            continue
        files.append(path)
    return sorted(files)


def _python_violations(path: Path, rel: Path) -> list[str]:
    violations = []
    source = path.read_text(encoding="utf-8")
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type != tokenize.COMMENT:
                continue
            if _is_allowed_comment(token.string, token.start[0]):
                continue
            violations.append(f"{rel}:{token.start[0]}: disallowed comment: {token.string}")
    except (tokenize.TokenError, SyntaxError) as exc:
        violations.append(f"{rel}: could not tokenize: {exc}")
    return violations


def _mako_violations(path: Path, rel: Path) -> list[str]:
    violations = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("#"):
            violations.append(f"{rel}:{line_no}: disallowed comment: {line.strip()}")
    return violations


def main() -> int:
    violations: list[str] = []
    for path in _source_files():
        rel = path.relative_to(BACKEND_ROOT)
        if path.suffix == ".py":
            violations.extend(_python_violations(path, rel))
        else:
            violations.extend(_mako_violations(path, rel))
    if violations:
        print("Backend comments are not allowed:", file=sys.stderr)
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        print(
            "Document decisions in docstrings or docs/adr/ instead.",
            file=sys.stderr,
        )
        return 1
    print("No disallowed backend comments found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
