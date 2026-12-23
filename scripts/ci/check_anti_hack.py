#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anti-hack lint guard for TenzzaDB production source trees.

Enforces that production C++/CUDA/HIP/TileLang/Python sources stay organized by
general SQL operator families with zero benchmark-specific identifiers, wave
campaign names, query IDs, or hardcoded benchmark table/column/literal checks.

AMD ROCm wavefront hardware terms (``wave32``, ``wave64``, ``warpSize``) are
explicitly permitted. There are zero allowlist bypasses.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Sequence

PRODUCTION_TARGETS: tuple[str, ...] = (
    "engine/include",
    "engine/runtime",
    "engine/storage",
    "engine/pipeline",
    "engine/expr",
    "engine/string",
    "engine/ops",
    "engine/server",
    "engine/tilelang",
    "extension/src",
    "python/tenzza",
)

SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh", ".hip", ".inc", ".py"}
)

SKIPPED_DIRS: frozenset[str] = frozenset(
    {"__pycache__", "build", "build-cxx23", "build-fatbin", ".git", ".venv"}
)


@dataclass(frozen=True)
class AntiHackRule:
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


_LEGACY_WAVE_PAT = "".join(("T", "q", "e", "x", "Wave"))

# NOTE: None of these patterns match AMD ROCm hardware terms:
# wave32, wave64, WAVE32, WAVE64, wave32/64, wavefront, warpSize.
CONTENT_RULES: tuple[AntiHackRule, ...] = (
    # Wave campaign / benchmark-sprint identifiers
    AntiHackRule("res_wave", re.compile(r"res_wave", re.IGNORECASE)),
    AntiHackRule("ResWave", re.compile(r"ResWave")),
    AntiHackRule("TenzzaWave", re.compile(r"TenzzaWave")),
    AntiHackRule("LegacyWave", re.compile(_LEGACY_WAVE_PAT)),
    AntiHackRule("kWaveN", re.compile(r"\bkWave[0-9]\w*")),
    AntiHackRule("fast_waveN", re.compile(r"\bfast_wave[0-9]\w*", re.IGNORECASE)),
    # Matches Wave 1..9, Waves 1-4, Wave 2A, wave3, etc., while explicitly
    # excluding multi-digit hardware terms like wave32 / wave64 / WAVE32 / WAVE64.
    AntiHackRule("WaveN", re.compile(r"\bWaves?\s*[1-9](?![0-9])", re.IGNORECASE)),
    # Benchmark & query IDs
    AntiHackRule("ClickBench", re.compile(r"ClickBench", re.IGNORECASE)),
    AntiHackRule("Q0_9", re.compile(r"\bQ0?[0-9]\b")),
    AntiHackRule("Q10_49", re.compile(r"\bQ[1-4][0-9]\b")),
    AntiHackRule("Q6_SCAN", re.compile(r"\bQ6_SCAN\b")),
    # Hardcoded benchmark table/column/literal names
    AntiHackRule(
        "quoted_benchmark_identifier",
        re.compile(
            r"""(["'])(?:l_(?:orderkey|shipdate|extendedprice|discount|returnflag|linestatus)|"""
            r"""o_(?:orderkey|orderdate|custkey)|c_(?:custkey|mktsegment)|ps_(?:partkey|suppkey))\1""",
            re.IGNORECASE,
        ),
    ),
    AntiHackRule(
        "hits_table_comparison",
        re.compile(r"""(?:==|!=)\s*["']hits["']|["']hits["']\s*(?:==|!=)""", re.I),
    ),
    AntiHackRule(
        "benchmark_cardinality_match",
        re.compile(r"(?:==|!=|\bcase\s+)\s*(?:99['_]?997['_]?497|6['_]?001['_]?215)[ul]*\b", re.I),
    ),
    AntiHackRule("quoted_lineitem", re.compile(r"""["']lineitem["']""", re.IGNORECASE)),
    AntiHackRule("quoted_part", re.compile(r"""["']part["']""", re.IGNORECASE)),
    AntiHackRule(
        "SearchEngineID",
        re.compile(
            r"(?:SearchEngineID|SearchEngineId(?![a-z])|(?<![a-zA-Z])(?i:search_?engine_?id)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule(
        "AdvEngineID",
        re.compile(
            r"(?:AdvEngineID|AdvEngineId(?![a-z])|(?<![a-zA-Z])(?i:adv_?engine_?id)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule("Referer", re.compile(r"referer", re.IGNORECASE)),
    AntiHackRule(
        "UserID",
        re.compile(
            r"(?:UserID|UserId(?![a-z])|(?<![a-zA-Z])(?i:user_?id)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule(
        "CounterID",
        re.compile(
            r"(?:CounterID|CounterId(?![a-z])|(?<![a-zA-Z])(?i:counter_?id)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule(
        "EventDate",
        re.compile(
            r"(?:EventDate(?![a-z])|(?<![a-zA-Z])(?i:event_?date)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule(
        "EventTime",
        re.compile(
            r"(?:EventTime(?![a-z])|(?<![a-zA-Z])(?i:event_?time)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule("SearchPhrase", re.compile(r"search_?phrase", re.IGNORECASE)),
    AntiHackRule(
        "WatchID",
        re.compile(
            r"(?:WatchID|WatchId(?![a-z])|(?<![a-zA-Z])(?i:watch_?id)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule(
        "ClientIP",
        re.compile(
            r"(?:ClientIP|ClientIp(?![a-z])|(?<![a-zA-Z])(?i:client_?ip)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule("ResolutionWidth", re.compile(r"resolution_?width", re.IGNORECASE)),
    AntiHackRule(
        "TraficSourceID",
        re.compile(
            r"(?:TraficSourceID|TraficSourceId(?![a-z])|(?<![a-zA-Z])(?i:trafic_?source_?id)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule(
        "MobilePhoneModel", re.compile(r"mobile_?phone_?model", re.IGNORECASE)
    ),
    AntiHackRule(
        "URLHash",
        re.compile(
            r"(?:URLHash|UrlHash|(?<![a-zA-Z])(?i:url_?hash)(?![a-zA-Z]))"
        ),
    ),
    AntiHackRule("Brand#12", re.compile(r"Brand#12")),
    AntiHackRule("SM CASE", re.compile(r"SM CASE")),
    AntiHackRule("DELIVER IN PERSON", re.compile(r"DELIVER IN PERSON")),
    # Hardcoded URL capture specializations and literal byte/hex signatures
    AntiHackRule("IsDefaultUrlCaptureSpec", re.compile(r"\bIsDefaultUrlCaptureSpec\b")),
    AntiHackRule("MakeDefaultUrlCaptureSpec", re.compile(r"\bMakeDefaultUrlCaptureSpec\b")),
    AntiHackRule("ExtractHostSpan", re.compile(r"\bExtractHostSpan\b")),
    AntiHackRule("hex_www_dot", re.compile(r"0x(?:7777772E|2E777777)", re.IGNORECASE)),
    AntiHackRule("hex_http_scheme", re.compile(r"0x68747470(?:733A2F2F|3A2F2F)", re.IGNORECASE)),
    # Derived side-indexes and synthetic masked length-cache keys
    AntiHackRule("d_host_hash", re.compile(r"\bd_host_hash\b")),
    AntiHackRule("d_dict_host_hash", re.compile(r"\bd_dict_host_hash\b")),
    AntiHackRule("GpuVarcharHashIndex", re.compile(r"\bGpuVarcharHashIndex\b")),
    AntiHackRule("EnsureVarcharHashIndex", re.compile(r"\bEnsureVarcharHashIndex\b")),
    AntiHackRule("VNativeSegNlCache", re.compile(r"\bVNativeSegNlCache\b")),
    AntiHackRule("BumpVNativeColAccessCount", re.compile(r"\bBumpVNativeColAccessCount\b")),
    AntiHackRule("BumpSgaVNativeAccessCount", re.compile(r"\bBumpSgaVNativeAccessCount\b")),
    AntiHackRule("TzdbDictPrefixCache", re.compile(r"\bTzdbDictPrefixCache\b")),
    AntiHackRule("TzdbRleCompactRowCounts", re.compile(r"\bTzdbRleCompactRowCounts\b")),
    AntiHackRule("TzdbDictCompactRowCounts", re.compile(r"\bTzdbDictCompactRowCounts\b")),
    AntiHackRule(
        "synthetic_len_col_key",
        re.compile(
            r"(?:0x(?:80000000|A0000000|40000000|60000000)[uU]?\s*\)?\s*\|\s*"
            r"(?:static_cast<[^>]+>\()?[A-Za-z0-9_]*(?:cidx|col_idx)"
            r"|\blen_(?:u16|i32)_cidx\b)",
            re.IGNORECASE,
        ),
    ),
)

PATH_RULES: tuple[AntiHackRule, ...] = (
    AntiHackRule("path:res_wave", re.compile(r"res_wave", re.IGNORECASE)),
    AntiHackRule("path:ClickBench", re.compile(r"ClickBench", re.IGNORECASE)),
)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _is_skipped_dir(dir_name: str) -> bool:
    return dir_name in SKIPPED_DIRS or dir_name.startswith("build") or dir_name.startswith(".venv")


def collect_production_files(root: Path) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for rel_target in PRODUCTION_TARGETS:
        target = root / rel_target
        if not target.exists():
            continue
        if target.is_file():
            if target.suffix in SOURCE_EXTENSIONS and target not in seen:
                seen.add(target)
                files.append(target)
            continue
        for candidate in sorted(target.rglob("*")):
            if not candidate.is_file() or candidate.suffix not in SOURCE_EXTENSIONS:
                continue
            if (
                rel_target == "engine/tilelang"
                and candidate.suffix == ".py"
                and candidate.name.startswith("test_")
            ):
                continue
            rel_parts = candidate.relative_to(target).parts
            if any(_is_skipped_dir(part) for part in rel_parts[:-1]):
                continue
            if candidate not in seen:
                seen.add(candidate)
                files.append(candidate)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def scan_file(path: Path, root: Path) -> list[Violation]:
    rel_posix = path.relative_to(root).as_posix()
    violations: list[Violation] = []

    for rule in PATH_RULES:
        if rule.pattern.search(rel_posix):
            violations.append(Violation(rel_posix, 0, rule.name, rel_posix))

    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), start=1):
        snippet = line.strip()
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        for rule in CONTENT_RULES:
            if rule.pattern.search(line):
                violations.append(Violation(rel_posix, lineno, rule.name, snippet))
    return violations


def check_repo(root: Path) -> tuple[int, list[Violation]]:
    files = collect_production_files(root)
    violations: list[Violation] = []
    for path in files:
        violations.extend(scan_file(path, root))
    return len(files), violations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce anti-hack purity across TenzzaDB production source paths."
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
            f"ERROR: no production source files found under {root} "
            f"(expected at least one of: {', '.join(PRODUCTION_TARGETS)})",
            file=sys.stderr,
        )
        return 2

    for violation in violations:
        print(violation.format())

    if violations:
        print(
            f"FAIL: found {len(violations)} anti-hack violation(s) across {file_count} production files.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: scanned {file_count} production files with 0 anti-hack violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
