#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Codebase hygiene lint guard for TenzzaDB.

Enforces zero-allowlist structural and naming hygiene across active source,
verification, test, script, and benchmark trees:
  1. Hard <= 2,500 LOC cap on all .h/.hpp/.cpp/.hip/.cu/.py files (including
     generated TileLang artifacts; zero monolith allowlist).
  2. Zero .inc files anywhere in scoped paths.
  3. Zero CR (\r, 0x0D) bytes in scanned files.
  4. Zero opaque _a / _b / _c filename suffixes (e.g. *_a.cpp, *_b.hpp, *_c.hip).
  5. Zero legacy naming prefixes (constructed programmatically for self-check safety).
  6. Zero torch imports in Python files via Python AST (ast.Import / ast.ImportFrom),
     allowing string checks such as ``assert "torch" not in sys.modules``.
  7. Zero hardcoded 8-core CPU thread caps (constructed programmatically).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Sequence

DEFAULT_SCAN_PATHS: tuple[str, ...] = (
    "engine",
    "extension",
    "python/tenzza",
    "verification",
    "tests",
    "scripts",
    "benchmarks/clickbench",
    "Makefile",
)

LOC_CAP_EXTENSIONS: frozenset[str] = frozenset(
    {".h", ".hpp", ".cpp", ".hip", ".cu", ".py"}
)

SCANNED_EXTENSIONS: frozenset[str] = frozenset(
    {".h", ".hpp", ".c", ".cc", ".cpp", ".hip", ".cu", ".cuh", ".py", ".cmake", ".sh"}
)

SCANNED_EXACT_NAMES: frozenset[str] = frozenset({"CMakeLists.txt", "Makefile"})

CLICKBENCH_EXTENSIONLESS_SCRIPTS: frozenset[str] = frozenset(
    {"install", "start", "stop", "check", "data-size", "load", "query"}
)

SKIPPED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "third_party",
        "website",
        "docs",
        ".git",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
    }
)

SKIPPED_REL_PREFIXES: tuple[str, ...] = ("benchmarks/clickbench/results",)

OPAQUE_SUFFIX_RE = re.compile(r"_[abc]$", re.IGNORECASE)

# Programmatically constructed forbidden tokens so this script passes cleanly
# on itself with ZERO allowlist or self-exemption.
_LEGACY_TOK_PRIMARY = "".join(("t", "q", "e", "x"))
_LEGACY_TOK_RUNTIME = "".join(("t", "c", "r"))
_LEGACY_TOK_FAST = "".join(("r", "o", "c", "m", "_", "f", "a", "s", "t"))
_FORBIDDEN_IMPORT_MOD = "".join(("t", "o", "r", "c", "h"))

LEGACY_PRIMARY_RE = re.compile(_LEGACY_TOK_PRIMARY, re.IGNORECASE)
LEGACY_FAST_RE = re.compile(_LEGACY_TOK_FAST, re.IGNORECASE)
# Token-aware match for the 3-letter legacy runtime prefix across snake_case,
# camelCase, PascalCase, SCREAMING_SNAKE_CASE, and standalone words without
# false positives on unrelated English words.
LEGACY_RUNTIME_RE = re.compile(
    r"(?:"
    + r"(?<![A-Za-z])"
    + _LEGACY_TOK_RUNTIME
    + r"(?![a-z])"
    + r"|"
    + r"(?<![A-Z])"
    + _LEGACY_TOK_RUNTIME.upper()
    + r"(?![A-Za-z])"
    + r"|"
    + r"(?<![A-Z])"
    + _LEGACY_TOK_RUNTIME.capitalize()
    + r"(?![a-z])"
    + r")"
)

HARDCODED_THREAD_CAP_PY_RE = re.compile(
    r"\b" + "".join(("MAX_CPU_", "THREADS")) + r"\s*=\s*8\b"
)
HARDCODED_THREAD_CAP_CPP_RE = re.compile(
    r"\b" + "".join(("Value::", "UINTEGER")) + r"\(\s*8\s*\)"
)


@dataclass(frozen=True)
class Violation:
    rel_path: str
    line: int
    rule: str
    detail: str

    def format(self) -> str:
        return f"{self.rel_path}:{self.line}: [{self.rule}] {self.detail}"


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _is_skipped_dir(dir_name: str, parent_parts: tuple[str, ...]) -> bool:
    if dir_name in SKIPPED_DIR_NAMES or dir_name.startswith(".venv"):
        return True
    if dir_name.startswith("build"):
        # Keep tracked tooling under scripts/build/ inside scan scope while
        # skipping all CMake/Ninja build output trees (engine/build*, extension/build*, etc.).
        if parent_parts == ("scripts",) and dir_name == "build":
            return False
        return True
    return False


def _is_skipped_rel_path(rel_posix: str) -> bool:
    for prefix in SKIPPED_REL_PREFIXES:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    parts = Path(rel_posix).parts
    for idx, part in enumerate(parts[:-1]):
        if _is_skipped_dir(part, parts[:idx]):
            return True
    return False


def _is_scanned_file(path: Path, rel_posix: str) -> bool:
    if path.suffix == ".inc":
        return True
    if path.name in SCANNED_EXACT_NAMES:
        return True
    if path.suffix in SCANNED_EXTENSIONS:
        return True
    if (
        path.suffix == ""
        and path.name in CLICKBENCH_EXTENSIONLESS_SCRIPTS
        and rel_posix.startswith("benchmarks/clickbench/")
    ):
        return True
    return False


def collect_target_files(
    root: Path, scan_paths: Sequence[str] = DEFAULT_SCAN_PATHS
) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for rel_target in scan_paths:
        target = root / rel_target
        if not target.exists():
            continue
        if target.is_file():
            rel_posix = target.relative_to(root).as_posix()
            if not _is_skipped_rel_path(rel_posix) and _is_scanned_file(target, rel_posix):
                if target not in seen:
                    seen.add(target)
                    files.append(target)
            continue
        for candidate in sorted(target.rglob("*")):
            if not candidate.is_file():
                continue
            rel_posix = candidate.relative_to(root).as_posix()
            if _is_skipped_rel_path(rel_posix):
                continue
            if not _is_scanned_file(candidate, rel_posix):
                continue
            if candidate not in seen:
                seen.add(candidate)
                files.append(candidate)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def _snippet(line: str, limit: int = 160) -> str:
    s = line.strip()
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _check_python_ast_imports(rel_posix: str, text: str) -> list[Violation]:
    violations: list[Violation] = []
    try:
        tree = ast.parse(text, filename=rel_posix)
    except SyntaxError as exc:
        violations.append(
            Violation(
                rel_posix,
                int(exc.lineno or 1),
                "python_syntax_error",
                f"failed to AST-parse Python file: {exc.msg}",
            )
        )
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == _FORBIDDEN_IMPORT_MOD or name.startswith(_FORBIDDEN_IMPORT_MOD + "."):
                    violations.append(
                        Violation(
                            rel_posix,
                            int(getattr(node, "lineno", 1)),
                            "forbidden_import",
                            f"forbidden import '{name}'",
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == _FORBIDDEN_IMPORT_MOD or mod.startswith(_FORBIDDEN_IMPORT_MOD + "."):
                violations.append(
                    Violation(
                        rel_posix,
                        int(getattr(node, "lineno", 1)),
                        "forbidden_import",
                        f"forbidden 'from {mod} import ...'",
                    )
                )
    return violations


def scan_file(path: Path, root: Path, *, max_loc: int = 2500) -> list[Violation]:
    rel_posix = path.relative_to(root).as_posix()
    violations: list[Violation] = []

    # 1. Zero .inc files anywhere in scoped paths.
    if path.suffix == ".inc":
        violations.append(
            Violation(
                rel_posix,
                0,
                "inc_file",
                ".inc fragment files are forbidden; split into clean standalone headers or TUs",
            )
        )

    # 2. Zero opaque _a / _b / _c filename suffixes.
    if path.suffix and OPAQUE_SUFFIX_RE.search(path.stem):
        violations.append(
            Violation(
                rel_posix,
                0,
                "opaque_suffix",
                f"opaque filename suffix in '{path.name}'; use a semantic filename",
            )
        )

    # 3. Zero legacy prefixes in filenames/paths.
    for rule_name, pattern in (
        ("path_legacy_prefix", LEGACY_PRIMARY_RE),
        ("path_legacy_runtime_prefix", LEGACY_RUNTIME_RE),
        ("path_legacy_fast_prefix", LEGACY_FAST_RE),
    ):
        if pattern.search(rel_posix):
            violations.append(
                Violation(rel_posix, 0, rule_name, f"legacy prefix in path '{rel_posix}'")
            )

    raw_bytes = path.read_bytes()

    # 4. Zero CR (\r, 0x0D) bytes in scanned files.
    if b"\r" in raw_bytes:
        cr_lines = [
            idx for idx, raw_line in enumerate(raw_bytes.split(b"\n"), start=1) if b"\r" in raw_line
        ]
        first_line = cr_lines[0] if cr_lines else 1
        violations.append(
            Violation(
                rel_posix,
                first_line,
                "cr_byte",
                f"found CR (0x0D) byte on {len(cr_lines)} line(s) (first at line {first_line}); use LF line endings",
            )
        )

    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()

    # 5. Hard <= 2,500 LOC cap on all .h/.hpp/.cpp/.hip/.cu/.py files.
    if path.suffix in LOC_CAP_EXTENSIONS and len(lines) > max_loc:
        violations.append(
            Violation(
                rel_posix,
                len(lines),
                "max_loc",
                f"{len(lines)} lines exceeds hard cap of {max_loc} LOC (zero allowlist)",
            )
        )

    # 6. Line-level content checks: legacy prefixes & hardcoded 8-core CPU thread caps.
    for lineno, line in enumerate(lines, start=1):
        if LEGACY_PRIMARY_RE.search(line):
            violations.append(
                Violation(rel_posix, lineno, "legacy_prefix", _snippet(line))
            )
        if LEGACY_RUNTIME_RE.search(line):
            violations.append(
                Violation(rel_posix, lineno, "legacy_runtime_prefix", _snippet(line))
            )
        if LEGACY_FAST_RE.search(line):
            violations.append(
                Violation(rel_posix, lineno, "legacy_fast_prefix", _snippet(line))
            )
        if HARDCODED_THREAD_CAP_PY_RE.search(line) or HARDCODED_THREAD_CAP_CPP_RE.search(line):
            violations.append(
                Violation(rel_posix, lineno, "hardcoded_cpu_thread_cap", _snippet(line))
            )

    # 7. Zero forbidden ML-framework imports in Python files (AST-based).
    if path.suffix == ".py":
        violations.extend(_check_python_ast_imports(rel_posix, text))

    return violations


def check_repo(
    root: Path,
    *,
    scan_paths: Sequence[str] = DEFAULT_SCAN_PATHS,
    max_loc: int = 2500,
) -> tuple[int, list[Violation]]:
    files = collect_target_files(root, scan_paths=scan_paths)
    violations: list[Violation] = []
    for path in files:
        violations.extend(scan_file(path, root, max_loc=max_loc))
    return len(files), violations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce TenzzaDB zero-allowlist code hygiene, LOC cap, naming, and import rules."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_repo_root(),
        help="Repository root directory (default: auto-resolved from scripts/ci/).",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        default=list(DEFAULT_SCAN_PATHS),
        help="Relative paths under --root to scan (default: standard active trees).",
    )
    parser.add_argument(
        "--max-loc",
        type=int,
        default=2500,
        help="Hard maximum LOC cap for .h/.hpp/.cpp/.hip/.cu/.py files (default: 2500).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        print(f"ERROR: repository root does not exist: {root}", file=sys.stderr)
        return 2

    file_count, violations = check_repo(root, scan_paths=args.paths, max_loc=args.max_loc)
    if file_count == 0:
        print(
            f"ERROR: no files found under {root} for paths: {', '.join(args.paths)}",
            file=sys.stderr,
        )
        return 2

    for violation in violations:
        print(violation.format())

    if violations:
        print(
            f"FAIL: found {len(violations)} code hygiene violation(s) across {file_count} files.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: scanned {file_count} files with 0 code hygiene violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
