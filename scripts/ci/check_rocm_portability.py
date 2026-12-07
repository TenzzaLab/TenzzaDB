#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ROCm/HIP portability lint guard for TQEX GPU sources and headers.

Scans HIP implementation files and GPU/TCR headers to prevent unguarded
CUDA-only runtime APIs, CUDA-only warp-sync intrinsics, direct CUDA headers,
and hardcoded 32-bit warp masks (``0xffffffffu``) on shuffle/ballot calls that
would break AMD ROCm HIP wave32/wave64 portability.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Sequence

SCAN_GLOBS: tuple[str, ...] = (
    "native/**/*.hip",
    "native/**/*.hpp",
    "native/**/*.cuh",
    "native/include/**/*.h",
)

SKIPPED_DIRS: frozenset[str] = frozenset({".git", "__pycache__"})

# Intentional CUDA<->HIP compatibility shims and CUDA-only TileLang lowering.
EXCLUDED_REL_PATHS: frozenset[str] = frozenset(
    {
        "native/src/tqex_gpu_compat.hpp",
        "native/runtime/gpu_compat.hpp",
        "native/runtime/tcr_prim_compat.hpp",
        "native/src/tqex_tl_tcr_generated_cuda.cu",
    }
)


@dataclass(frozen=True)
class PortabilityRule:
    name: str
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class Violation:
    rel_path: str
    line: int
    rule: str
    snippet: str

    def format(self) -> str:
        return f"{self.rel_path}:{self.line}: [{self.rule}] {self.snippet}"


LINE_RULES: tuple[PortabilityRule, ...] = (
    PortabilityRule(
        "cuda_api",
        re.compile(
            r"\bcuda(?:Malloc|Free|Memcpy|Memset|Stream|Event|Device|GetError|"
            r"Launch|FuncAttribute|PointerGetAttributes|GetLastError|"
            r"PeekAtLastError|HostAlloc|FreeHost)\w*\b"
        ),
    ),
    PortabilityRule(
        "cuda_warp_sync",
        re.compile(
            r"\b__(?:(?:shfl(?:_up|_down|_xor)?|ballot|any|all)_sync|syncwarp)\b"
        ),
    ),
    PortabilityRule(
        "cuda_header",
        re.compile(r'#\s*include\s*[<"]cuda(?:_runtime(?:_api)?)?\.h[>"]'),
    ),
)

WARP32_MASK_RE = re.compile(
    r"\b__(?:shfl\w*|ballot\w*|any\w*|all\w*)\s*\([^;{}]*?\b0x[fF]{8}[uUlL]*\b",
    re.DOTALL,
)

# Preprocessor directive matchers for tracking explicit ROCm/CUDA backend guards.
_PP_DIRECTIVE_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
_ROCM_POS_MACROS = ("TQEX_GPU_BACKEND_ROCM", "__HIP_PLATFORM_AMD__", "__HIPCC__")
_CUDA_ONLY_MACROS = ("TQEX_GPU_BACKEND_CUDA",)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def strip_cpp_comments(source: str) -> str:
    """Strip C/C++ ``//`` and ``/* ... */`` comments while preserving line count."""
    out: list[str] = []
    i = 0
    n = len(source)
    state = "code"  # code | line_comment | block_comment | string | char

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if state == "code":
            if ch == "/" and nxt == "/":
                out.append("  ")
                i += 2
                state = "line_comment"
            elif ch == "/" and nxt == "*":
                out.append("  ")
                i += 2
                state = "block_comment"
            elif ch == '"':
                out.append(ch)
                i += 1
                state = "string"
            elif ch == "'":
                out.append(ch)
                i += 1
                state = "char"
            else:
                out.append(ch)
                i += 1
        elif state == "line_comment":
            if ch == "\n":
                out.append("\n")
                state = "code"
            else:
                out.append(" ")
            i += 1
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                out.append("  ")
                i += 2
                state = "code"
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        elif state == "string":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
            elif ch == '"':
                i += 1
                state = "code"
            else:
                i += 1
        elif state == "char":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
            elif ch == "'":
                i += 1
                state = "code"
            else:
                i += 1
    return "".join(out)


def _classify_guard(directive: str, expr: str) -> str:
    """Classify a preprocessor guard relative to AMD ROCm compilation.

    Returns:
      - ``"rocm"``: active on ROCm; its ``#else`` branch is CUDA/non-ROCm only.
      - ``"cuda_only"``: inactive on ROCm (explicit ``!defined(__HIP_PLATFORM_AMD__)``,
        ``!defined(TQEX_GPU_BACKEND_ROCM)``, or ``defined(TQEX_GPU_BACKEND_CUDA)``).
      - ``"neutral"``: unrelated guard.
    """
    cond = expr.strip()
    if directive == "ifdef":
        token = cond.split()[0] if cond else ""
        if token in _ROCM_POS_MACROS:
            return "rocm"
        if token in _CUDA_ONLY_MACROS:
            return "cuda_only"
        return "neutral"

    if directive == "ifndef":
        token = cond.split()[0] if cond else ""
        if token in _ROCM_POS_MACROS:
            return "cuda_only"
        return "neutral"

    # #if / #elif
    has_neg_rocm = any(
        re.search(rf"!\s*defined\s*\(?\s*{macro}\b", cond)
        for macro in _ROCM_POS_MACROS
    )
    if has_neg_rocm:
        return "cuda_only"

    has_pos_cuda = any(
        re.search(rf"(?<!\!)\bdefined\s*\(?\s*{macro}\b", cond)
        for macro in _CUDA_ONLY_MACROS
    )
    if has_pos_cuda:
        return "cuda_only"

    has_pos_rocm = any(
        re.search(rf"(?<!\!)\bdefined\s*\(?\s*{macro}\b", cond)
        for macro in _ROCM_POS_MACROS
    )
    if has_pos_rocm:
        return "rocm"

    return "neutral"


def compute_cuda_only_lines(stripped_lines: list[str]) -> list[bool]:
    """Return per-line boolean indicating whether the line is excluded on ROCm."""
    # Stack entries: (kind, in_cuda_only_branch)
    # kind in {"rocm", "cuda_only", "neutral"}
    stack: list[tuple[str, bool]] = []
    cuda_only_flags: list[bool] = []

    for line in stripped_lines:
        m = _PP_DIRECTIVE_RE.match(line)
        if m:
            directive, expr = m.group(1), m.group(2)
            if directive in ("if", "ifdef", "ifndef"):
                kind = _classify_guard(directive, expr)
                stack.append((kind, kind == "cuda_only"))
            elif directive == "elif":
                if stack:
                    prev_kind, _ = stack.pop()
                    kind = _classify_guard("if", expr)
                    if kind == "neutral" and prev_kind == "rocm":
                        # #if defined(ROCM) ... #elif <other> -> ROCm already matched.
                        stack.append(("rocm", True))
                    else:
                        stack.append((kind, kind == "cuda_only"))
            elif directive == "else":
                if stack:
                    kind, _ = stack.pop()
                    if kind == "rocm":
                        stack.append((kind, True))
                    elif kind == "cuda_only":
                        stack.append((kind, False))
                    else:
                        stack.append((kind, False))
            elif directive == "endif":
                if stack:
                    stack.pop()
            cuda_only_flags.append(any(in_cuda for _, in_cuda in stack))
            continue

        cuda_only_flags.append(any(in_cuda for _, in_cuda in stack))

    return cuda_only_flags


def _is_skipped_dir(dir_name: str) -> bool:
    return dir_name in SKIPPED_DIRS or dir_name.startswith("build")


def collect_target_files(root: Path) -> list[Path]:
    files: set[Path] = set()
    for pattern in SCAN_GLOBS:
        for path in root.glob(pattern):
            if not path.is_file():
                continue
            rel_path = path.relative_to(root)
            if any(_is_skipped_dir(part) for part in rel_path.parts[:-1]):
                continue
            rel_posix = rel_path.as_posix()
            if rel_posix in EXCLUDED_REL_PATHS:
                continue
            files.add(path)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def scan_file(path: Path, root: Path) -> list[Violation]:
    rel_posix = path.relative_to(root).as_posix()
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    raw_lines = raw_text.splitlines()
    stripped_text = strip_cpp_comments(raw_text)
    stripped_lines = stripped_text.splitlines()
    cuda_only_lines = compute_cuda_only_lines(stripped_lines)

    violations: list[Violation] = []
    for idx, line in enumerate(stripped_lines):
        if cuda_only_lines[idx]:
            continue
        lineno = idx + 1
        snippet = raw_lines[idx].strip() if idx < len(raw_lines) else line.strip()
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        for rule in LINE_RULES:
            if rule.pattern.search(line):
                violations.append(Violation(rel_posix, lineno, rule.name, snippet))

    # Multi-line aware hardcoded 32-bit warp mask check on shuffle/ballot calls.
    for match in WARP32_MASK_RE.finditer(stripped_text):
        lineno = stripped_text.count("\n", 0, match.start()) + 1
        idx = lineno - 1
        if idx < len(cuda_only_lines) and cuda_only_lines[idx]:
            continue
        snippet = raw_lines[idx].strip() if idx < len(raw_lines) else match.group(0).strip()
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        violations.append(Violation(rel_posix, lineno, "warp32_mask", snippet))

    violations.sort(key=lambda v: (v.line, v.rule))
    return violations


def check_repo(root: Path) -> tuple[int, list[Violation]]:
    files = collect_target_files(root)
    violations: list[Violation] = []
    for path in files:
        violations.extend(scan_file(path, root))
    return len(files), violations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce AMD ROCm/HIP portability across TQEX GPU source and header files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_repo_root(),
        help="Repository root directory (default: auto-resolved from scripts/ci/).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        print(f"ERROR: repository root does not exist: {root}", file=sys.stderr)
        return 2

    file_count, violations = check_repo(root)
    if file_count == 0:
        print(
            f"ERROR: no GPU/HIP source or header files found under {root}",
            file=sys.stderr,
        )
        return 2

    for violation in violations:
        print(violation.format())

    if violations:
        print(
            f"FAIL: found {len(violations)} ROCm portability violation(s) across {file_count} files.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: scanned {file_count} GPU/HIP files with 0 ROCm portability violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
