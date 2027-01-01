# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU architectural invariants (SC-01, SC-02, SC-04, SC-07, SC-08, SC-09, SC-12, SC-18c, SC-19a-d).

Zero GPU imports or runtime initialization; runs purely over repository sources
(and optionally inspects an already-built libtenzza_engine shared library via nm).
"""

from __future__ import annotations

import functools
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"

SKIP_DIRS = frozenset(
    {
        "build",
        "build-cxx23",
        "build-fatbin",
        ".git",
        ".venv",
        "__pycache__",
        "third_party",
    }
)

_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
    re.DOTALL,
)


def _is_skipped_dir(name: str) -> bool:
    return name in SKIP_DIRS or name.startswith("build-") or name.startswith(".venv")


def _iter_source_files(root: Path, suffixes: frozenset[str]) -> Iterator[Path]:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _is_skipped_dir(d))
        base = Path(dirpath)
        for fname in sorted(filenames):
            p = base / fname
            if p.suffix in suffixes:
                yield p


def _strip_c_comments(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("/"):
            return " " + ("\n" * tok.count("\n"))
        return tok

    return _COMMENT_OR_STRING_RE.sub(_repl, text)


@functools.lru_cache(maxsize=None)
def _read_text_cached(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


@functools.lru_cache(maxsize=None)
def _read_cleaned_cached(path: Path) -> str:
    return _strip_c_comments(_read_text_cached(path))


@functools.lru_cache(maxsize=1)
def _load_anti_hack_cached():
    return _load_anti_hack_module()


@functools.lru_cache(maxsize=None)
def _read_lower_cached(path: Path) -> str:
    return _read_text_cached(path).lower()


_SAFE_PREFILTER_FLAGS = (
    re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE | re.UNICODE | re.ASCII
)
_UNSAFE_INLINE_PREFILTER_FLAGS = re.LOCALE


def _extract_required_lits(parsed) -> tuple[str, ...] | None:
    """Conservative (zero-false-negative) ASCII lowercase literal prefilter from a regex AST."""
    sre_parse = re._parser  # type: ignore[attr-defined]
    best_run = ""
    cur: list[str] = []
    branches: list[tuple[str, ...]] = []
    for op, av in parsed:
        if op is sre_parse.LITERAL and av < 128:
            cur.append(chr(av).lower())
            continue
        if len(cur) > len(best_run):
            best_run = "".join(cur)
        cur = []
        if op is sre_parse.SUBPATTERN:
            _, add_flags, _, subpattern = av
            if add_flags & _UNSAFE_INLINE_PREFILTER_FLAGS:
                continue
            sub = _extract_required_lits(subpattern)
            if sub is not None:
                if len(sub) == 1 and len(sub[0]) > len(best_run):
                    best_run = sub[0]
                elif len(sub) > 1:
                    branches.append(sub)
        elif op is sre_parse.BRANCH:
            branch_lits: list[str] = []
            ok = True
            for br in av[1]:
                bl = _extract_required_lits(br)
                if not bl:
                    ok = False
                    break
                branch_lits.extend(bl)
            if ok and branch_lits:
                branches.append(tuple(dict.fromkeys(branch_lits)))
    if len(cur) > len(best_run):
        best_run = "".join(cur)
    if len(best_run) >= 2:
        return (best_run,)
    if branches:
        best_br = max(branches, key=lambda b: min(len(x) for x in b))
        if min(len(x) for x in best_br) >= 2:
            return best_br
    return None


@functools.lru_cache(maxsize=1)
def _compiled_anti_hack_prefilters():
    anti_hack = _load_anti_hack_cached()
    sre_parse = getattr(re, "_parser", None)
    out = []
    for rule in anti_hack.CONTENT_RULES:
        lits = None
        flags = rule.pattern.flags
        if sre_parse is not None and not (flags & ~_SAFE_PREFILTER_FLAGS):
            try:
                parsed = sre_parse.parse(rule.pattern.pattern, flags)
                candidate = _extract_required_lits(parsed)
                if candidate is not None and all(lit.isascii() for lit in candidate):
                    lits = candidate
            except Exception:
                lits = None
        out.append((rule, lits))
    return tuple(out)


def _scan_anti_hack_rules(path: Path, root: Path, content_rules, path_rules) -> list[str]:
    rel_posix = path.relative_to(root).as_posix()
    violations: list[str] = []
    for rule in path_rules:
        if rule.pattern.search(rel_posix):
            violations.append(f"{rel_posix}:0: [{rule.name}] {rel_posix}")
    file_text = _read_text_cached(path)
    prefilters = _compiled_anti_hack_prefilters()
    if len(prefilters) != len(content_rules):
        prefilters = tuple((r, None) for r in content_rules)
    file_lower: str | None = None
    lines: list[str] | None = None
    for rule, lits in prefilters:
        if lits is not None:
            if file_lower is None:
                file_lower = _read_lower_cached(path)
            if not any(lit in file_lower for lit in lits):
                continue
        pat = rule.pattern
        if "^" not in pat.pattern and "$" not in pat.pattern and pat.search(file_text) is None:
            continue
        if lines is None:
            lines = file_text.splitlines()
        for lineno, line in enumerate(lines, start=1):
            if pat.search(line):
                snippet = line.strip()
                if len(snippet) > 160:
                    snippet = snippet[:157] + "..."
                violations.append(f"{rel_posix}:{lineno}: [{rule.name}] {snippet}")
    return violations


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


# ---------------------------------------------------------------------------
# SC-01: C ABI Freeze (12 headers, 27 ColumnStore vtable slots, 199 exports)
# ---------------------------------------------------------------------------

EXPECTED_ABI_HEADER_COUNT = 12
EXPECTED_COLUMN_STORE_API_SLOTS = 27
EXPECTED_EXPORTED_TENZZA_SYMS = 199


def _parse_header_tenzza_declarations(headers: list[Path]) -> set[str]:
    decls: set[str] = set()
    pure_tag_re = re.compile(r"^(?:struct|enum|union)\s+\w+$")
    fn_re = re.compile(r"\b(tenzza_[A-Za-z0-9_]+)\s*\(")
    for hdr in headers:
        text = _strip_c_comments(hdr.read_text(encoding="utf-8", errors="replace"))
        text = re.sub(r"^\s*#.*$", "", text, flags=re.MULTILINE)
        text = re.sub(r'extern\s+"C"\s*\{', "", text)
        while True:
            collapsed = re.sub(r"\{[^{}]*\}", ";", text)
            if collapsed == text:
                break
            text = collapsed
        for raw_stmt in text.split(";"):
            stmt = " ".join(raw_stmt.split())
            if not stmt or stmt.startswith("typedef ") or pure_tag_re.match(stmt):
                continue
            m = fn_re.search(stmt)
            if m:
                decls.add(m.group(1))
    return decls


def _parse_shared_lib_tenzza_symbols(lib_path: Path) -> set[str]:
    if sys.platform == "darwin":
        cmd = ["nm", "-gU", str(lib_path)]
    else:
        cmd = ["nm", "-D", "--defined-only", str(lib_path)]
    out = subprocess.check_output(cmd, text=True)
    syms: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[1] != "T":
            continue
        name = parts[2]
        if sys.platform == "darwin" and name.startswith("_"):
            name = name[1:]
        if name.startswith("tenzza_"):
            syms.add(name)
    return syms


def test_c_abi_freeze_sc01() -> None:
    include_dir = ENGINE_DIR / "include"
    headers = sorted(include_dir.glob("tenzza_*.h"))
    assert len(headers) == EXPECTED_ABI_HEADER_COUNT, (
        f"Expected {EXPECTED_ABI_HEADER_COUNT} engine/include/tenzza_*.h headers, "
        f"found {len(headers)}: {[h.name for h in headers]}"
    )

    storage_api_text = _strip_c_comments(
        (include_dir / "tenzza_storage_api.h").read_text(encoding="utf-8")
    )
    vtable_match = re.search(
        r"typedef\s+struct\s+TenzzaColumnStoreAPI\s*\{(.*?)\}\s*TenzzaColumnStoreAPI\s*;",
        storage_api_text,
        re.DOTALL,
    )
    assert vtable_match is not None, "TenzzaColumnStoreAPI struct definition not found"
    slots = re.findall(r"\(\s*\*\s*(\w+)\s*\)", vtable_match.group(1))
    assert len(slots) == EXPECTED_COLUMN_STORE_API_SLOTS, (
        f"Expected {EXPECTED_COLUMN_STORE_API_SLOTS} TenzzaColumnStoreAPI slots, "
        f"found {len(slots)}: {slots}"
    )

    hdr_syms = _parse_header_tenzza_declarations(headers)
    assert len(hdr_syms) == EXPECTED_EXPORTED_TENZZA_SYMS, (
        f"Expected {EXPECTED_EXPORTED_TENZZA_SYMS} tenzza_* ABI declarations, "
        f"found {len(hdr_syms)}"
    )

    for lib_name in ("libtenzza_engine.so", "libtenzza_engine.dylib"):
        lib_path = ENGINE_DIR / "build" / lib_name
        if lib_path.is_file():
            lib_syms = _parse_shared_lib_tenzza_symbols(lib_path)
            assert len(lib_syms) == EXPECTED_EXPORTED_TENZZA_SYMS, (
                f"{lib_path.name}: expected {EXPECTED_EXPORTED_TENZZA_SYMS} exported "
                f"tenzza_* symbols, found {len(lib_syms)}"
            )
            assert lib_syms == hdr_syms, (
                f"{lib_path.name} export mismatch: "
                f"only_in_hdr={sorted(hdr_syms - lib_syms)}, "
                f"only_in_lib={sorted(lib_syms - hdr_syms)}"
            )


# ---------------------------------------------------------------------------
# SC-02: Zero Raw FSST Shared-Memory Table Clones
# ---------------------------------------------------------------------------

_FSST_SMEM_RE = re.compile(
    r"__shared__\s+(?:uint64_t|uint8_t)\s+\w*(?:sym|slen|fsst|len)\w*\s*\[\s*256\s*\]",
    re.I,
)

_FSST_SMEM_ALLOWLIST = frozenset(
    {
        "engine/storage/block_fsst_sym_cache.hpp",
    }
)


def test_zero_raw_fsst_smem_arrays_sc02() -> None:
    violations: list[str] = []
    for path in _iter_source_files(ENGINE_DIR, frozenset({".hpp", ".hip", ".cu"})):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in _FSST_SMEM_ALLOWLIST or rel.startswith("engine/metal/"):
            continue
        if "__shared__" not in _read_text_cached(path):
            continue
        cleaned = _read_cleaned_cached(path)
        for match in _FSST_SMEM_RE.finditer(cleaned):
            lineno = _line_number(cleaned, match.start())
            violations.append(f"{rel}:{lineno}: {match.group(0)}")
    assert not violations, "Raw FSST shared-memory arrays found:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# SC-02: Zero Local RAII Device-Buffer or Stream-Sync Clones
# ---------------------------------------------------------------------------

_RAII_DEF_RE = re.compile(
    r"\b(?:struct|class)\s+"
    r"(\w*(?:Scoped|Guard|DevBuf|DeviceBuf|PoolBuf|DevMem|SyncGuard|StreamFence)\w*)"
    r"\b[^;{]*\{"
)

# Exact minimal set of legitimate non-clone guards/adapters/pool wrappers verified
# against engine/ outside engine/runtime/stream_scoped_buf.hpp and engine/metal/.
# Retired clones (ScopedDevBuf, ScopedDeviceRaw, ScopedPoolBuf, ScopedDevMem,
# StreamSyncOnExitGuard, FusedDeviceBuf, LocalDictDevBuf, FixedTempDeviceBuf,
# DefaultStreamFence) are intentionally excluded so reintroduction fails immediately.
_ALLOWED_NON_CLONE_GUARDS = frozenset(
    {
        ("engine/expr/expr_bytecode_vm.hpp", "TransientDictInputGuard"),
        ("engine/expr/jit_codegen/jit_disk_cache.cpp", "FdGuard"),
        ("engine/expr/tzdb_zone.hip", "DeviceGuard"),
        ("engine/ops/agg/agg_common_helpers.hpp", "DeviceBuf"),
        ("engine/ops/agg/agg_res_fixed_internal.hpp", "ResFixedDevBufAdapter"),
        ("engine/ops/setop/ra_ops.hip", "OwnedFlatGuard"),
        ("engine/ops/sort/sort_internal.hpp", "ScopedSortDevBufs"),
        ("engine/pipeline/morsel_scheduler.hip", "ScopedDeviceGuard"),
        ("engine/pipeline/stream_ring.hip", "ScopedDeviceGuard"),
        ("engine/runtime/cancellation.hip", "ScopedDeviceGuard"),
        ("engine/runtime/cancellation.hpp", "ScopedCancelTokenBind"),
        ("engine/runtime/device_pool_alloc.hip", "RingLeaseGuard"),
        ("engine/runtime/device_table.hpp", "DeviceBuffer"),
        ("engine/runtime/gpu_profiler.hip", "ScopedDeviceGuard"),
        ("engine/runtime/gpu_profiler.hpp", "ScopedGpuSpan"),
        ("engine/runtime/memory_arbitrator.hip", "LiveGuard"),
        ("engine/runtime/memory_arbitrator.hip", "ScopedDeviceGuard"),
        ("engine/runtime/scratch_arena_pool.hpp", "ScopedLockLevel"),
        ("engine/server/tenzza_server.cpp", "ScopedWatchdog"),
        ("engine/storage/column_store_internal.hpp", "ColUploadFlightGuard"),
        ("engine/storage/column_store_internal.hpp", "SparseRgUploadFlightGuard"),
        ("engine/storage/fixed_comp_tzdb_upload.hip", "AsyncFixedSessionGuard"),
        ("engine/storage/fixed_comp_tzdb_upload.hip", "OuterRingGuard"),
        ("engine/storage/fixed_comp_tzdb_upload.hip", "ThreadJoinGuard"),
        ("engine/storage/fixed_comp_unpack.hip", "TmpZmGuard"),
        ("engine/storage/fixed_comp_upload.hip", "DevSrcGuard"),
        ("engine/storage/fixed_comp_upload.hip", "MmBufGuard"),
        ("engine/storage/fixed_comp_upload.hip", "TmpDevGuard"),
        ("engine/storage/tzdb_codec_internal.hpp", "ReusableDevBuf"),
        ("engine/storage/varchar_native_tzdb_upload.hip", "AsyncVarchar3Guard"),
        ("engine/storage/varchar_native_tzdb_upload.hip", "AsyncVarcharSessionGuard"),
        ("engine/storage/varchar_native_tzdb_upload.hip", "ThreadJoinGuard"),
        ("engine/string/string_compressed_common.hpp", "ScopedMaterializedFlatS1"),
    }
)


def test_zero_local_raii_device_buf_or_sync_clones_sc02() -> None:
    violations: list[str] = []
    suffixes = frozenset({".hpp", ".hip", ".cu", ".cpp", ".h"})
    for path in _iter_source_files(ENGINE_DIR, suffixes):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == "engine/runtime/stream_scoped_buf.hpp" or rel.startswith("engine/metal/"):
            continue
        cleaned = _read_cleaned_cached(path)
        for match in _RAII_DEF_RE.finditer(cleaned):
            type_name = match.group(1)
            if (rel, type_name) not in _ALLOWED_NON_CLONE_GUARDS:
                lineno = _line_number(cleaned, match.start())
                violations.append(f"{rel}:{lineno}: {type_name}")
    assert not violations, (
        "Unauthorized local RAII device-buffer or sync guard definition(s) found:\n"
        + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# SC-04: Zero Raw Float / -0.0 Canonicalizers Outside Single-Source Semantics
# ---------------------------------------------------------------------------

_INT_SUFFIX = r"(?:u?l{0,2}|l{0,2}u?)?"
_FLOAT_NEG0_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mask32_zero", re.compile(rf"&\s*0x7fffffff{_INT_SUFFIX}\s*\)\s*==\s*0", re.I)),
    ("mask64_zero", re.compile(rf"&\s*0x7fffffffffffffff{_INT_SUFFIX}\s*\)\s*==\s*0", re.I)),
    ("ternary_signed_zero", re.compile(r"==\s*[-+]?0\.0f?\s*\)\s*\?\s*0\.0f?", re.I)),
    (
        "bits_to_neg0",
        re.compile(
            rf"BitsToFloat\(\s*0x80000000{_INT_SUFFIX}\s*\)"
            rf"|BitsToDouble\(\s*0x8000000000000000{_INT_SUFFIX}\s*\)",
            re.I,
        ),
    ),
    (
        "to_bits_eq_neg0",
        re.compile(
            rf"(?:FloatToBits\([^;{{}}]*\)\s*==\s*0x80000000{_INT_SUFFIX}"
            rf"|DoubleToBits\([^;{{}}]*\)\s*==\s*0x8000000000000000{_INT_SUFFIX})",
            re.I | re.DOTALL,
        ),
    ),
)

_FLOAT_NEG0_EXCLUDED_FILES = frozenset(
    {
        "engine/runtime/duckdb_semantics.hpp",
        "engine/common/semantics/duckdb_semantics.hpp",
    }
)


def test_zero_raw_float_neg0_canonicalizers_sc04() -> None:
    violations: list[str] = []
    suffixes = frozenset({".hpp", ".hip", ".cu", ".h", ".cpp", ".mm"})
    for path in _iter_source_files(ENGINE_DIR, suffixes):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if (
            rel in _FLOAT_NEG0_EXCLUDED_FILES
            or rel.startswith("engine/metal/")
            or (rel.startswith("engine/expr/jit_codegen/") and path.suffix == ".cpp")
        ):
            continue
        low = _read_lower_cached(path)
        if (
            "0x7fffffff" not in low
            and "0.0" not in low
            and "bitstofloat" not in low
            and "bitstodouble" not in low
            and "floattobits" not in low
            and "doubletobits" not in low
        ):
            continue
        cleaned = _read_cleaned_cached(path)
        for rule_name, pattern in _FLOAT_NEG0_PATTERNS:
            for match in pattern.finditer(cleaned):
                lineno = _line_number(cleaned, match.start())
                snippet = " ".join(match.group(0).split())[:100]
                violations.append(f"{rel}:{lineno} [{rule_name}]: {snippet}")
    assert not violations, (
        "Raw float/-0.0 canonicalizer pattern(s) found outside duckdb_semantics.hpp:\n"
        + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# SC-04: VarcharNative Segment / Local-Dict Allowlist
# ---------------------------------------------------------------------------

_VNATIVE_SEG_CONST_RE = re.compile(r"\bTENZZA_VNATIVE_SEG_\w+")
_VNATIVE_LOCAL_DICT_READER_RE = re.compile(r"\bVarcharNativeReadLocalDictEntry\b")
_VNATIVE_ENCODER_WRITE_LINE_RE = re.compile(
    r"^\s*new_seg\.encoding\s*=\s*[^=]*TENZZA_VNATIVE_SEG_"
)

# Tightly closed SC-04 non-Metal allowlist for TENZZA_VNATIVE_SEG_* tokens:
# ONLY C ABI enum, single-source VNativeDictView, static_assert bridge, *upload*.hip,
# and encoder-only assignment in varchar_localdict_fsst.hpp (zero raw consumer readers).
_VNATIVE_SEG_ALLOWLIST = frozenset(
    {
        "engine/include/tenzza_storage_api.h",
        "engine/common/storage_views/vn_dict_view.hpp",
        "engine/storage/varchar_native_internal.hpp",
        "engine/storage/varchar_native_upload.hip",
        "engine/storage/varchar_native_tzdb_upload.hip",
    }
)
_VNATIVE_ENCODER_ONLY_FILES = frozenset(
    {
        "engine/storage/varchar_localdict_fsst.hpp",
    }
)
# Metal backend VNativeDictView migration complete (strictly locked to 0 files).
_VNATIVE_METAL_BACKEND_ALLOWLIST: frozenset[str] = frozenset()
# Tightly closed SC-04 allowlist for VarcharNativeReadLocalDictEntry:
# ONLY single-source definition, thin tenzza::tl:: delegating shim, and TZDB uploader.
_VNATIVE_LOCAL_DICT_READER_ALLOWLIST = frozenset(
    {
        "engine/common/storage_views/vn_dict_view.hpp",
        "engine/tilelang/tl_runtime.hpp",
        "engine/storage/varchar_native_tzdb_upload.hip",
    }
)


def test_vnative_seg_allowlist_sc04() -> None:
    violations: list[str] = []
    forbidden_layer_hits: list[str] = []
    suffixes = frozenset({".hpp", ".hip", ".cu", ".h", ".mm"})
    for path in _iter_source_files(ENGINE_DIR, suffixes):
        rel = path.relative_to(REPO_ROOT).as_posix()
        raw = _read_text_cached(path)
        if "TENZZA_VNATIVE_SEG_" not in raw and "VarcharNativeReadLocalDictEntry" not in raw:
            continue
        cleaned = _read_cleaned_cached(path)

        seg_match = _VNATIVE_SEG_CONST_RE.search(cleaned)
        if seg_match is not None:
            lineno = _line_number(cleaned, seg_match.start())
            if rel.startswith(("engine/expr/", "engine/ops/", "engine/string/")):
                forbidden_layer_hits.append(f"{rel}:{lineno}: {seg_match.group(0)}")
            if rel in _VNATIVE_ENCODER_ONLY_FILES:
                for line_idx, line in enumerate(cleaned.splitlines(), start=1):
                    if _VNATIVE_SEG_CONST_RE.search(
                        line
                    ) and not _VNATIVE_ENCODER_WRITE_LINE_RE.search(line):
                        violations.append(
                            f"{rel}:{line_idx}: non-encoder TENZZA_VNATIVE_SEG_* use: {line.strip()}"
                        )
            elif (
                rel not in _VNATIVE_SEG_ALLOWLIST
                and rel not in _VNATIVE_METAL_BACKEND_ALLOWLIST
            ):
                violations.append(f"{rel}:{lineno}: {seg_match.group(0)}")

        rdr_match = _VNATIVE_LOCAL_DICT_READER_RE.search(cleaned)
        if rdr_match is not None:
            lineno = _line_number(cleaned, rdr_match.start())
            if rel.startswith(("engine/expr/", "engine/ops/", "engine/string/")):
                forbidden_layer_hits.append(f"{rel}:{lineno}: {rdr_match.group(0)}")
            if rel not in _VNATIVE_LOCAL_DICT_READER_ALLOWLIST:
                violations.append(f"{rel}:{lineno}: {rdr_match.group(0)}")

    tl_text = _strip_c_comments(
        (ENGINE_DIR / "tilelang" / "tl_runtime.hpp").read_text(encoding="utf-8")
    )
    assert "tenzza::common::storage_views::VarcharNativeReadLocalDictEntry" in tl_text, (
        "engine/tilelang/tl_runtime.hpp must delegate VarcharNativeReadLocalDictEntry "
        "to common/storage_views/vn_dict_view.hpp"
    )
    assert "tenzza::common::storage_views::VarcharNativeReadBackwards" in tl_text, (
        "engine/tilelang/tl_runtime.hpp must delegate VarcharNativeReadBackwards "
        "to common/storage_views/vn_dict_view.hpp"
    )

    assert not forbidden_layer_hits, (
        "Direct VarcharNative segment access forbidden in expr/ops/string:\n"
        + "\n".join(forbidden_layer_hits)
    )
    assert not violations, (
        "Direct VarcharNative segment access outside allowlist:\n" + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# SC-12: Forward-Compatible Include DAG & engine/common Anti-Hack Guard
# ---------------------------------------------------------------------------

_PLAN_FORBIDDEN_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s+[<"](?!duckdb/)((?:[^>"]*/)?(?:executor|optimizer|planner)/[^>"]+)[>"]',
    re.M,
)
_COMMON_FORBIDDEN_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s+[<"](?:\.\./)*(?:ops|expr|string|storage|metal)/',
    re.M,
)


def _load_anti_hack_module():
    script_path = REPO_ROOT / "scripts" / "ci" / "check_anti_hack.py"
    spec = importlib.util.spec_from_file_location("tenzza_check_anti_hack", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_plan_and_common_include_dag_sc12() -> None:
    violations: list[str] = []

    plan_dir = REPO_ROOT / "extension" / "src" / "plan"
    assert plan_dir.is_dir(), "extension/src/plan directory is missing"
    for path in _iter_source_files(plan_dir, frozenset({".hpp", ".h", ".cpp"})):
        rel = path.relative_to(REPO_ROOT).as_posix()
        cleaned = _read_cleaned_cached(path)
        for match in _PLAN_FORBIDDEN_INCLUDE_RE.finditer(cleaned):
            lineno = _line_number(cleaned, match.start())
            violations.append(f"{rel}:{lineno}: {match.group(0).strip()}")

    common_dir = ENGINE_DIR / "common"
    if common_dir.is_dir():
        for path in _iter_source_files(
            common_dir, frozenset({".hpp", ".h", ".hip", ".cu", ".cpp"})
        ):
            rel = path.relative_to(REPO_ROOT).as_posix()
            cleaned = _read_cleaned_cached(path)
            for match in _COMMON_FORBIDDEN_INCLUDE_RE.finditer(cleaned):
                lineno = _line_number(cleaned, match.start())
                violations.append(f"{rel}:{lineno}: {match.group(0).strip()}")
        anti_hack = _load_anti_hack_cached()
        for path in _iter_source_files(common_dir, frozenset(anti_hack.SOURCE_EXTENSIONS)):
            violations.extend(
                _scan_anti_hack_rules(path, REPO_ROOT, anti_hack.CONTENT_RULES, anti_hack.PATH_RULES)
            )

    assert not violations, "Include DAG / engine/common violations:\n" + "\n".join(violations)


_NON_EXECUTOR_EXECUTOR_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s+[<"](?:[^>"]*/)?executor/',
    re.M,
)
_EXT_COMMON_FORBIDDEN_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s+[<"](?:[^>"]*/)?(?:plan|optimizer|planner|executor|storage|abi)/',
    re.M,
)


def test_zero_non_executor_includes_of_executor_sc12() -> None:
    """Lock 0/28 non-executor includes of executor/ and pure-leaf extension/src/common/."""
    ext_src = REPO_ROOT / "extension" / "src"
    suffixes = frozenset({".hpp", ".h", ".cpp", ".cc"})
    executor_violations: list[str] = []
    common_violations: list[str] = []

    for path in _iter_source_files(ext_src, suffixes):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if "#include" not in _read_text_cached(path):
            continue
        cleaned = _read_cleaned_cached(path)
        if (
            not rel.startswith("extension/src/executor/")
            and rel != "extension/src/tenzza_extension.cpp"
        ):
            for match in _NON_EXECUTOR_EXECUTOR_INCLUDE_RE.finditer(cleaned):
                lineno = _line_number(cleaned, match.start())
                executor_violations.append(f"{rel}:{lineno}: {match.group(0).strip()}")
        if rel.startswith("extension/src/common/"):
            for match in _EXT_COMMON_FORBIDDEN_INCLUDE_RE.finditer(cleaned):
                lineno = _line_number(cleaned, match.start())
                common_violations.append(f"{rel}:{lineno}: {match.group(0).strip()}")

    assert not executor_violations, (
        "Non-executor files must have 0 includes of executor/ (SC-12):\n"
        + "\n".join(executor_violations)
    )
    assert not common_violations, (
        "extension/src/common/ leaf files must not include upper layers (SC-12):\n"
        + "\n".join(common_violations)
    )


# ---------------------------------------------------------------------------
# SC-12 / S-5A3: Pure-Host C++20 Check, Purity & Common/Metal Anti-Hack Guard
# ---------------------------------------------------------------------------

_COMMON_FORBIDDEN_RUNTIME_OR_UPWARD_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s+[<"](?:'
    r'(?:[^>"]*/)?(?:cuda_runtime(?:_api)?|cuda|hip_runtime(?:_api)?|gpu_compat|prim_compat)\.(?:h|hpp)'
    r'|(?:hip|cuda|cub|thrust|rocprim|hipcub|Metal|Foundation|QuartzCore)/'
    r'|(?:\.\./)*(?:ops|expr|string|storage|metal|runtime|pipeline|tilelang|server)/'
    r')',
    re.M,
)
_COMMON_FORBIDDEN_DEVICE_SYNTAX_RE = re.compile(r"\b(?:__syncthreads|__global__)\b")


def test_engine_common_pure_host_cxx20_and_purity_sc12() -> None:
    """Single-TU pure-host C++20 -Wall -Wextra -Werror + static purity check over engine/common/**."""
    common_dir = ENGINE_DIR / "common"
    assert common_dir.is_dir(), "engine/common directory is missing"

    common_headers = sorted(_iter_source_files(common_dir, frozenset({".hpp"})))
    assert common_headers, "No headers found under engine/common/**/*.hpp"

    purity_violations: list[str] = []
    for path in _iter_source_files(common_dir, frozenset({".h", ".hpp", ".cpp", ".hip", ".cu"})):
        rel = path.relative_to(REPO_ROOT).as_posix()
        cleaned = _read_cleaned_cached(path)
        for match in _COMMON_FORBIDDEN_RUNTIME_OR_UPWARD_INCLUDE_RE.finditer(cleaned):
            lineno = _line_number(cleaned, match.start())
            purity_violations.append(f"{rel}:{lineno}: forbidden include: {match.group(0).strip()}")
        for match in _COMMON_FORBIDDEN_DEVICE_SYNTAX_RE.finditer(cleaned):
            lineno = _line_number(cleaned, match.start())
            purity_violations.append(f"{rel}:{lineno}: forbidden device syntax: {match.group(0)}")
    assert not purity_violations, (
        "engine/common/** purity violations:\n" + "\n".join(purity_violations)
    )

    tu_lines = [f'#include "{hdr.relative_to(ENGINE_DIR).as_posix()}"' for hdr in common_headers]
    tu_lines.append("int main() { return 0; }")
    tu_src = "\n".join(tu_lines) + "\n"

    proc = subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ENGINE_DIR / 'include'}",
            f"-I{ENGINE_DIR}",
            "-x",
            "c++",
            "-fsyntax-only",
            "-",
        ],
        input=tu_src,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Pure-host C++20 check failed for {len(common_headers)} engine/common/**/*.hpp headers "
        f"(rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    )


def test_engine_common_and_metal_anti_hack_sc12() -> None:
    """Enforce check_anti_hack.py CONTENT_RULES + PATH_RULES across engine/common/** and engine/metal/**."""
    anti_hack = _load_anti_hack_cached()
    content_rules = anti_hack.CONTENT_RULES
    path_rules = anti_hack.PATH_RULES

    scan_targets = (
        (ENGINE_DIR / "common", frozenset({".h", ".hpp", ".cpp"})),
        (ENGINE_DIR / "metal", frozenset({".h", ".hpp", ".mm", ".metal", ".py"})),
    )

    violations: list[str] = []
    scanned_counts: dict[str, int] = {}
    for target_dir, exts in scan_targets:
        assert target_dir.is_dir(), f"Missing target directory: {target_dir}"
        count = 0
        for path in _iter_source_files(target_dir, exts):
            count += 1
            violations.extend(_scan_anti_hack_rules(path, REPO_ROOT, content_rules, path_rules))
        scanned_counts[target_dir.name] = count
        assert count > 0, f"Expected non-zero files in {target_dir}"

    assert not violations, (
        f"Anti-hack violation(s) in engine/common ({scanned_counts.get('common', 0)} files) / "
        f"engine/metal ({scanned_counts.get('metal', 0)} files):\n" + "\n".join(violations)
    )
# ---------------------------------------------------------------------------
# SC-12: Explicit executor/ -> optimizer/ Zero-Include DAG Gate
# ---------------------------------------------------------------------------

_EXECUTOR_OPTIMIZER_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s+[<"](?:[^>"]*/)?optimizer/',
    re.M,
)


def test_zero_executor_includes_of_optimizer_sc12() -> None:
    """Lock 0 includes of optimizer/ inside extension/src/executor/** (SC-12)."""
    exec_dir = REPO_ROOT / "extension" / "src" / "executor"
    assert exec_dir.is_dir(), "extension/src/executor directory is missing"
    violations: list[str] = []
    for path in _iter_source_files(exec_dir, frozenset({".hpp", ".h", ".cpp", ".cc"})):
        raw = _read_text_cached(path)
        if "optimizer/" not in raw:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        cleaned = _read_cleaned_cached(path)
        for match in _EXECUTOR_OPTIMIZER_INCLUDE_RE.finditer(cleaned):
            lineno = _line_number(cleaned, match.start())
            violations.append(f"{rel}:{lineno}: {match.group(0).strip()}")
    assert not violations, (
        "extension/src/executor/** must have 0 includes of optimizer/ (SC-12):\n"
        + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# SC-07: Single-Point Disable-Specializations Policy Containment
# ---------------------------------------------------------------------------

_SC07_POLICY_RE = re.compile(
    r"(?:disable_specializations"
    r"|Is[A-Za-z0-9_]*SpecializationsDisabled[A-Za-z0-9_]*"
    r"|IsNativeDisableSpecializationsThreadActive"
    r"|TENZZA_DISABLE_SPECIALIZATIONS)",
    re.I,
)
_SC07_EXEMPT_EXPR_FLAG_RE = re.compile(r"\bTENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS\b")
_SC07_EXEMPT_OPTION_REG_RE = re.compile(
    r'AddExtensionOption\s*\(\s*"tenzza_disable_specializations"',
    re.DOTALL,
)
_SC07_EXEMPT_FILES = frozenset(
    {
        "extension/src/abi/primitives_loader.cpp",
        "extension/src/abi/primitives_loader.hpp",
    }
)
_SC07_FORBIDDEN_PREFIXES = (
    "extension/src/executor/operators/",
    "extension/src/planner/",
    "extension/src/optimizer/logical/",
    "extension/src/storage/",
    "extension/src/plan/",
)
_SC07_FORBIDDEN_FILES = frozenset(
    {
        "extension/src/abi/ops_dispatch.cpp",
        "extension/src/abi/ops_dispatch.hpp",
    }
)
_SC07_MAX_NON_EXEMPT_HITS = 15


def test_disable_specializations_containment_sc07() -> None:
    """Enforce SC-07: <15 non-exempt policy hits across extension/src/** and 0 in forbidden layers."""
    ext_src = REPO_ROOT / "extension" / "src"
    assert ext_src.is_dir(), "extension/src directory is missing"

    non_exempt_hits: list[str] = []
    forbidden_hits: list[str] = []
    for path in _iter_source_files(ext_src, frozenset({".cpp", ".hpp", ".h", ".cc"})):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in _SC07_EXEMPT_FILES:
            continue
        low = _read_lower_cached(path)
        if "specializations" not in low:
            continue
        cleaned = _read_cleaned_cached(path)
        scrubbed = _SC07_EXEMPT_EXPR_FLAG_RE.sub("", cleaned)
        if rel == "extension/src/tenzza_extension.cpp":
            scrubbed = _SC07_EXEMPT_OPTION_REG_RE.sub('AddExtensionOption("")', scrubbed)
        in_forbidden = rel in _SC07_FORBIDDEN_FILES or rel.startswith(_SC07_FORBIDDEN_PREFIXES)
        for match in _SC07_POLICY_RE.finditer(scrubbed):
            lineno = _line_number(scrubbed, match.start())
            entry = f"{rel}:{lineno}: {match.group(0)}"
            non_exempt_hits.append(entry)
            if in_forbidden:
                forbidden_hits.append(entry)

    assert not forbidden_hits, (
        "SC-07 violation: disable_specializations policy query/branch in forbidden layer:\n"
        + "\n".join(forbidden_hits)
    )
    assert len(non_exempt_hits) >= 1, (
        "SC-07 sanity check: expected canonical policy definition hits in extension/src/common/config_flags.hpp"
    )
    assert len(non_exempt_hits) < _SC07_MAX_NON_EXEMPT_HITS, (
        f"SC-07 violation: {len(non_exempt_hits)} non-exempt policy hits "
        f"(limit < {_SC07_MAX_NON_EXEMPT_HITS}):\n" + "\n".join(non_exempt_hits)
    )


# ---------------------------------------------------------------------------
# SC-08: Canonical Function-Name Routing (Zero Ad-Hoc Lower/CIEquals)
# ---------------------------------------------------------------------------

_SC08_RAW_FUNC_NAME_RE = re.compile(
    r"\bStringUtil::(?:Lower|CIEquals)\s*\([^;{}]*(?:\.|->)function\.name\b",
    re.DOTALL,
)
_SC08_ALLOWED_FILES = frozenset(
    {
        "extension/src/plan/func_alias_canonical.hpp",
        "extension/src/plan/plan_json_serializer.cpp",
    }
)


def test_canonical_function_name_routing_sc08() -> None:
    """Enforce SC-08: 0 uncanonicalized StringUtil::Lower/CIEquals(.*.function.name) outside plan/."""
    ext_src = REPO_ROOT / "extension" / "src"
    violations: list[str] = []
    for path in _iter_source_files(ext_src, frozenset({".cpp", ".hpp", ".h", ".cc"})):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in _SC08_ALLOWED_FILES:
            continue
        raw = _read_text_cached(path)
        if "function.name" not in raw:
            continue
        cleaned = _read_cleaned_cached(path)
        for match in _SC08_RAW_FUNC_NAME_RE.finditer(cleaned):
            lineno = _line_number(cleaned, match.start())
            snippet = " ".join(match.group(0).split())[:120]
            violations.append(f"{rel}:{lineno}: {snippet}")
    assert not violations, (
        "SC-08 violation: uncanonicalized function.name comparison found outside "
        f"{sorted(_SC08_ALLOWED_FILES)}:\n" + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# SC-09: Dual LOC & Per-File Size Budgets
# ---------------------------------------------------------------------------

_SC09_MAX_EXECUTOR_LOC = 45_000
_SC09_MAX_COMBINED_5DIR_LOC = 112_000
_SC09_MAX_EXT_FILE_LOC = 2_500
_SC09_MAX_ENGINE_COMMON_FILE_LOC = 1_500
_SC09_FIVE_DIRS = ("common", "plan", "optimizer", "planner", "executor")


def test_loc_and_file_size_budgets_sc09() -> None:
    """Enforce SC-09 dual LOC ceilings and per-file LOC caps across extension/src and engine/common."""
    ext_src = REPO_ROOT / "extension" / "src"
    assert ext_src.is_dir(), "extension/src directory is missing"
    common_dir = ENGINE_DIR / "common"
    assert common_dir.is_dir(), "engine/common directory is missing"
    cpp_exts = frozenset({".cpp", ".cc", ".hpp", ".h"})

    executor_loc = 0
    combined_loc = 0
    ext_oversized: list[str] = []

    for path in _iter_source_files(ext_src, cpp_exts):
        rel = path.relative_to(REPO_ROOT).as_posix()
        loc = len(_read_text_cached(path).splitlines())
        if loc > _SC09_MAX_EXT_FILE_LOC:
            ext_oversized.append(f"{rel}: {loc} LOC (> {_SC09_MAX_EXT_FILE_LOC})")
        parts = path.relative_to(ext_src).parts
        if parts:
            top = parts[0]
            if top == "executor":
                executor_loc += loc
            if top in _SC09_FIVE_DIRS:
                combined_loc += loc

    common_oversized: list[str] = []
    for path in _iter_source_files(common_dir, cpp_exts):
        rel = path.relative_to(REPO_ROOT).as_posix()
        loc = len(_read_text_cached(path).splitlines())
        if loc > _SC09_MAX_ENGINE_COMMON_FILE_LOC:
            common_oversized.append(f"{rel}: {loc} LOC (> {_SC09_MAX_ENGINE_COMMON_FILE_LOC})")

    assert executor_loc <= _SC09_MAX_EXECUTOR_LOC, (
        f"SC-09 violation: extension/src/executor/** LOC = {executor_loc} > {_SC09_MAX_EXECUTOR_LOC}"
    )
    assert combined_loc <= _SC09_MAX_COMBINED_5DIR_LOC, (
        f"SC-09 violation: combined extension/src/{{common,plan,optimizer,planner,executor}}/** "
        f"LOC = {combined_loc} > {_SC09_MAX_COMBINED_5DIR_LOC}"
    )
    assert not ext_oversized, (
        f"SC-09 violation: extension/src/** files exceeding {_SC09_MAX_EXT_FILE_LOC} LOC:\n"
        + "\n".join(ext_oversized)
    )
    assert not common_oversized, (
        f"SC-09 violation: engine/common/** files exceeding {_SC09_MAX_ENGINE_COMMON_FILE_LOC} LOC:\n"
        + "\n".join(common_oversized)
    )


_SC09_MAX_JIT_CODEGEN_LOC = 18_500
_SC09_RETIRED_PHASE3_FILES = frozenset(
    {
        "engine/ops/agg/agg_tiny_alu_a0.hip",
        "engine/ops/agg/agg_tiny_alu_a4.hip",
        "engine/ops/agg/agg_tiny_alu_device.hpp",
        "engine/ops/agg/agg_tiny_alu_types.hpp",
        "engine/expr/jit_codegen/fused_agg_jit.hpp",
        "engine/expr/jit_codegen/fused_agg_jit.cpp",
        "engine/expr/jit_codegen/fused_agg_snippets.hpp",
        "engine/expr/jit_codegen/fused_agg_snippets.cpp",
        "engine/expr/jit_codegen/fused_agg_nkey.hpp",
        "engine/expr/jit_codegen/fused_agg_nkey.cpp",
        "engine/expr/jit_codegen/fused_filter_jit.hpp",
        "engine/expr/jit_codegen/fused_filter_jit.cpp",
        "engine/expr/jit_codegen/fused_agg_api.hip",
        "engine/expr/jit_codegen/structural_ir.hpp",
        "engine/expr/jit_codegen/structural_ir.cpp",
        "engine/expr/jit_codegen/jit_cache.hpp",
        "engine/expr/jit_codegen/jit_cache.cpp",
        "engine/expr/jit_codegen/cuda_hip_emitter.hpp",
        "engine/expr/jit_codegen/cuda_hip_emitter.cpp",
        "engine/expr/jit_codegen/jit_lane_refill.hpp",
        "engine/tests/jit_structural_ir_test.cpp",
        "engine/expr/tiny_alu_device.hpp",
        "engine/ops/join/join_probe_fast_grouped.hip",
        "engine/ops/join/join_probe_fast_ungrouped.hip",
        "engine/ops/join/join_probe_fast_kernels.hpp",
        "engine/ops/join/join_zeromat_agg.hpp",
        "engine/ops/join/join_zeromat_finalize.hpp",
        "engine/ops/join/join_probe_reduce.hpp",
    }
)
_SC09_RETIRED_PHASE3_BASENAMES = frozenset(Path(p).name for p in _SC09_RETIRED_PHASE3_FILES)
_SC09_RETIRED_PHASE3_HEADERS = frozenset(
    name for name in _SC09_RETIRED_PHASE3_BASENAMES if name.endswith((".hpp", ".h"))
)
_SC09_RETIRED_HEADER_INC_RE = re.compile(
    r'^\s*#\s*include\s+[<"](?:[^>"]*/)?('
    + "|".join(re.escape(h) for h in sorted(_SC09_RETIRED_PHASE3_HEADERS))
    + r')[>"]',
    re.M,
)


def test_stage_jit_retired_files_and_loc_ceiling_sc09() -> None:
    """Enforce SC-09 Phase 3 retirement lock (0 legacy AOT/JIT files or includes) & jit_codegen LOC cap."""
    jit_dir = ENGINE_DIR / "expr" / "jit_codegen"
    assert jit_dir.is_dir(), "engine/expr/jit_codegen directory is missing"

    retired_present = [
        rel for rel in sorted(_SC09_RETIRED_PHASE3_FILES) if (REPO_ROOT / rel).exists()
    ]
    assert not retired_present, (
        "SC-09 violation: retired Phase 3 legacy AOT/JIT file(s) reintroduced:\n"
        + "\n".join(retired_present)
    )

    all_exts = frozenset({".cpp", ".cc", ".hpp", ".h", ".hip", ".cu", ".mm", ".metal"})
    relocated_retired: list[str] = []
    retired_includes: list[str] = []
    for path in _iter_source_files(ENGINE_DIR, all_exts):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.name in _SC09_RETIRED_PHASE3_BASENAMES:
            relocated_retired.append(rel)
        raw = _read_text_cached(path)
        if "#include" not in raw:
            continue
        cleaned = _read_cleaned_cached(path)
        for m in _SC09_RETIRED_HEADER_INC_RE.finditer(cleaned):
            retired_includes.append(
                f"{rel}:{_line_number(cleaned, m.start())}: {m.group(0).strip()}"
            )

    assert not relocated_retired, (
        "SC-09 violation: retired Phase 3 legacy filename(s) present under engine/:\n"
        + "\n".join(relocated_retired)
    )
    assert not retired_includes, (
        "SC-09 violation: live #include of retired Phase 3 header(s) found under engine/:\n"
        + "\n".join(retired_includes)
    )

    jit_codegen_loc = sum(
        len(_read_text_cached(path).splitlines()) for path in _iter_source_files(jit_dir, all_exts)
    )
    assert jit_codegen_loc > 0, "SC-09 sanity check: expected non-zero LOC in engine/expr/jit_codegen/"
    assert jit_codegen_loc <= _SC09_MAX_JIT_CODEGEN_LOC, (
        f"SC-09 violation: engine/expr/jit_codegen/** LOC = {jit_codegen_loc} "
        f"> {_SC09_MAX_JIT_CODEGEN_LOC}"
    )


# ---------------------------------------------------------------------------
# SC-18c: Pipeline Concurrency & Default Stream-0 Sync Hygiene
# ---------------------------------------------------------------------------

_SC18C_DEFAULT_STREAM_SYNC_RE = re.compile(
    r"\b(?:(?:hip|cuda)(?:StreamSynchronize\s*\(\s*(?:0|nullptr|NULL)\s*\)|DeviceSynchronize\s*\(\s*\))"
    r"|(?:tenzza_)?device_sync\s*\()"
)
_SC18C_THREAD_LOCAL_RE = re.compile(r"\bthread_local\b")


def test_pipeline_concurrency_and_stream0_sync_hygiene_sc18c() -> None:
    """Enforce SC-18c: 0 stream-0/device syncs in pipeline/aqe/operators & engine/pipeline, and 0 thread_local statics."""
    exec_dir = REPO_ROOT / "extension" / "src" / "executor"
    suffixes = frozenset({".cpp", ".cc", ".hpp", ".h"})

    exec_targets: list[Path] = []
    for stem in ("pipeline_executor", "aqe_runtime"):
        matched = sorted(
            p for p in exec_dir.glob(f"{stem}.*") if p.is_file() and p.suffix in suffixes
        )
        assert matched, f"SC-18c expected files matching {exec_dir / (stem + '.*')}"
        exec_targets.extend(matched)
    ops_dir = exec_dir / "operators"
    assert ops_dir.is_dir(), "extension/src/executor/operators directory is missing"
    op_files = list(_iter_source_files(ops_dir, suffixes))
    assert op_files, "No source files found under extension/src/executor/operators/**"
    exec_targets.extend(op_files)

    engine_pipe_dir = ENGINE_DIR / "pipeline"
    assert engine_pipe_dir.is_dir(), "engine/pipeline directory is missing"
    engine_pipe_files = list(
        _iter_source_files(engine_pipe_dir, frozenset({".cpp", ".cc", ".hpp", ".h", ".hip", ".cu"}))
    )
    assert engine_pipe_files, "No source files found under engine/pipeline/**"

    sync_violations: list[str] = []
    tl_violations: list[str] = []
    for path in exec_targets:
        rel = path.relative_to(REPO_ROOT).as_posix()
        raw = _read_text_cached(path)
        has_sync_hint = ("Synchronize" in raw) or ("device_sync" in raw)
        has_tl_hint = "thread_local" in raw
        if not has_sync_hint and not has_tl_hint:
            continue
        cleaned = _read_cleaned_cached(path)
        if has_sync_hint:
            for match in _SC18C_DEFAULT_STREAM_SYNC_RE.finditer(cleaned):
                lineno = _line_number(cleaned, match.start())
                sync_violations.append(f"{rel}:{lineno}: {match.group(0)}")
        if has_tl_hint:
            for match in _SC18C_THREAD_LOCAL_RE.finditer(cleaned):
                lineno = _line_number(cleaned, match.start())
                tl_violations.append(f"{rel}:{lineno}: thread_local")

    for path in engine_pipe_files:
        raw = _read_text_cached(path)
        if ("Synchronize" not in raw) and ("device_sync" not in raw):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        cleaned = _read_cleaned_cached(path)
        for match in _SC18C_DEFAULT_STREAM_SYNC_RE.finditer(cleaned):
            lineno = _line_number(cleaned, match.start())
            sync_violations.append(f"{rel}:{lineno}: {match.group(0)}")

    assert not sync_violations, (
        "SC-18c violation: default-stream-0 / whole-device sync in pipeline/aqe/operators or engine/pipeline:\n"
        + "\n".join(sync_violations)
    )
    assert not tl_violations, (
        "SC-18c violation: thread_local mutable static in pipeline/aqe/operators:\n"
        + "\n".join(tl_violations)
    )
# ---------------------------------------------------------------------------
# SC-19a: Zero Try[A-Z]* Definitions/Declarations & Zero ZT-TEMP-ALIAS in executor/
# ---------------------------------------------------------------------------

_SC19A_COMMENT_STR_RE = re.compile(
    r'R"([^\s()\\]{0,16})\(.*?\)\1"'
    r'|"(?:\\.|[^"\\])*"'
    r"|\'(?:\\.|[^\'\\])*\'"
    r'|//[^\n]*'
    r'|/\*.*?\*/',
    re.DOTALL,
)
_SC19A_TOK_RE = re.compile(
    r'""|\'\''
    r'|::|->|&&|\|\||==|!=|<=|>=|<<|>>'
    r'|[A-Za-z_][A-Za-z0-9_]*'
    r'|[0-9][A-Za-z0-9_.]*'
    r'|[^\s]',
)
_SC19A_TRY_NAME_RE = re.compile(r"^Try[A-Z][A-Za-z0-9_]*$")
_SC19A_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SC19A_MACRO_TRY_DEF_RE = re.compile(r"^\s*#\s*define\s+(Try[A-Z][A-Za-z0-9_]*)\b", re.M)
_SC19A_LAMBDA_TRY_DEF_RE = re.compile(r"\b(Try[A-Z][A-Za-z0-9_]*)\s*(?<![=!<>])=\s*\[")
_SC19A_CTRL_FLOW_KW = frozenset(
    {
        "return",
        "co_return",
        "if",
        "else",
        "while",
        "for",
        "switch",
        "case",
        "do",
        "throw",
        "goto",
        "new",
        "delete",
        "sizeof",
        "alignof",
        "typeid",
    }
)
_SC19A_EXPR_ONLY_OPS = frozenset(
    {
        "||",
        "=",
        "==",
        "!=",
        "<=",
        ">=",
        "+",
        "-",
        "/",
        "%",
        "^",
        "|",
        "!",
        "~",
        "?",
        ",",
        "<<",
        ".",
        "->",
    }
)
_SC19A_TRAILING_QUAL_KW = frozenset({"const", "volatile", "override", "final", "mutable"})
_SC19A_DECLTYPE_KW = frozenset({"decltype", "typeof", "__typeof__", "__attribute__"})
_SC19A_BUILTIN_TYPE_KW = frozenset(
    {
        "bool",
        "void",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "signed",
        "unsigned",
        "auto",
        "wchar_t",
        "char8_t",
        "char16_t",
        "char32_t",
        "size_t",
        "ssize_t",
        "ptrdiff_t",
        "int8_t",
        "uint8_t",
        "int16_t",
        "uint16_t",
        "int32_t",
        "uint32_t",
        "int64_t",
        "uint64_t",
        "idx_t",
    }
)
_SC19_EXECUTOR_SUFFIXES = frozenset({".hpp", ".h", ".cpp", ".cc"})


def _strip_comments_and_mask_strings(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        nl = "\n" * tok.count("\n")
        if tok.startswith("/"):
            return " " + nl
        if tok.startswith("'"):
            return "''" + nl
        return '""' + nl

    return _SC19A_COMMENT_STR_RE.sub(_repl, text)


def _tokenize_cpp_without_preprocessor(cleaned: str) -> list[tuple[str, int]]:
    out_lines: list[str] = []
    in_pp = False
    for line in cleaned.splitlines():
        if in_pp:
            out_lines.append("")
            in_pp = line.rstrip().endswith("\\")
            continue
        if line.lstrip().startswith("#"):
            out_lines.append("")
            in_pp = line.rstrip().endswith("\\")
            continue
        out_lines.append(line)
    tokens: list[tuple[str, int]] = []
    for lineno, line in enumerate(out_lines, start=1):
        for m in _SC19A_TOK_RE.finditer(line):
            tokens.append((m.group(0), lineno))
    return tokens


def _param_list_looks_like_decl(param_toks: list[str]) -> bool:
    """Return True if a (...) token slice resembles C++ parameter declarations rather than call args."""
    if not param_toks:
        return False
    # Split on top-level commas
    items: list[list[str]] = []
    cur: list[str] = []
    pd = 0
    ad = 0
    for pt in param_toks:
        if pt == "(":
            pd += 1
        elif pt == ")":
            pd = max(0, pd - 1)
        elif pt == "<":
            ad += 1
        elif pt == ">":
            ad = max(0, ad - 1)
        elif pt == ">>" and ad > 0:
            ad = max(0, ad - 2)
        elif pt == "," and pd == 0 and ad == 0:
            items.append(cur)
            cur = []
            continue
        cur.append(pt)
    if cur:
        items.append(cur)

    for item in items:
        if not item:
            continue
        if any(tok in ("const", "volatile", "*", "&", "&&", "::") for tok in item):
            return True
        if item[0] in _SC19A_BUILTIN_TYPE_KW:
            return True
        # Two consecutive bare identifiers (e.g. `Foo x`) indicate a typed parameter declaration
        if len(item) >= 2 and _SC19A_IDENT_RE.match(item[0]) and _SC19A_IDENT_RE.match(item[1]):
            return True
    return False


def _find_try_func_defs_and_decls(text: str) -> list[tuple[int, str, str]]:
    """Return (lineno, kind, name) for C++ Try[A-Z]* function defs/decls/macros/lambdas (0 call FPs)."""
    cleaned = _strip_comments_and_mask_strings(text)
    hits: list[tuple[int, str, str]] = []
    for m in _SC19A_MACRO_TRY_DEF_RE.finditer(cleaned):
        hits.append((_line_number(cleaned, m.start()), "macro", m.group(1)))
    for m in _SC19A_LAMBDA_TRY_DEF_RE.finditer(cleaned):
        hits.append((_line_number(cleaned, m.start()), "lambda", m.group(1)))

    toks = _tokenize_cpp_without_preprocessor(cleaned)
    n = len(toks)
    pdepth = 0
    bdepth = 0
    for i, (tok, lineno) in enumerate(toks):
        if tok == "(":
            pdepth += 1
            continue
        if tok == ")":
            pdepth = max(0, pdepth - 1)
            continue
        if tok == "[":
            bdepth += 1
            continue
        if tok == "]":
            bdepth = max(0, bdepth - 1)
            continue
        if pdepth != 0 or bdepth != 0 or not _SC19A_TRY_NAME_RE.match(tok):
            continue

        # Optional template args <...> (including nested `>>`) followed by '('
        j = i + 1
        if j < n and toks[j][0] == "<":
            ad = 0
            while j < n:
                t = toks[j][0]
                if t == "<":
                    ad += 1
                elif t == ">":
                    ad -= 1
                    if ad <= 0:
                        j += 1
                        break
                elif t == ">>" and ad > 0:
                    ad = max(0, ad - 2)
                    if ad == 0:
                        j += 1
                        break
                elif t in (";", "{", "}"):
                    break
                j += 1
        if j >= n or toks[j][0] != "(":
            continue

        # Match balanced parameter list (...)
        pd = 0
        k = j
        while k < n:
            if toks[k][0] == "(":
                pd += 1
            elif toks[k][0] == ")":
                pd -= 1
                if pd == 0:
                    break
            k += 1
        if k >= n or toks[k][0] != ")":
            continue
        rparen = k

        # Skip trailing cv/ref/noexcept/override/final/attribute/trailing-return specifiers
        m = rparen + 1
        while m < n:
            t = toks[m][0]
            if t in _SC19A_TRAILING_QUAL_KW or t in ("&", "&&"):
                m += 1
            elif t in ("noexcept", "throw", "__attribute__"):
                m += 1
                if m < n and toks[m][0] == "(":
                    pd2 = 0
                    while m < n:
                        if toks[m][0] == "(":
                            pd2 += 1
                        elif toks[m][0] == ")":
                            pd2 -= 1
                            if pd2 == 0:
                                m += 1
                                break
                        m += 1
            elif t == "[":
                bd2 = 0
                while m < n:
                    if toks[m][0] == "[":
                        bd2 += 1
                    elif toks[m][0] == "]":
                        bd2 -= 1
                        if bd2 == 0:
                            m += 1
                            break
                    m += 1
            elif t == "->":
                m += 1
                ad2 = 0
                pd2 = 0
                while m < n:
                    tt = toks[m][0]
                    if tt == "(":
                        pd2 += 1
                    elif tt == ")":
                        pd2 = max(0, pd2 - 1)
                    elif tt == "<":
                        ad2 += 1
                    elif tt == ">":
                        ad2 = max(0, ad2 - 1)
                    elif tt == ">>" and ad2 > 0:
                        ad2 = max(0, ad2 - 2)
                    elif pd2 == 0 and ad2 == 0 and tt in ("{", ";", "="):
                        break
                    m += 1
            else:
                break

        if m >= n:
            continue
        term = toks[m][0]
        if term == "{":
            kind = "def"
        elif term == ";":
            kind = "decl"
        elif (
            term == "="
            and m + 2 < n
            and toks[m + 1][0] in ("0", "delete", "default")
            and toks[m + 2][0] == ";"
        ):
            kind = "decl"
        else:
            continue

        # Walk back over optional Scope<T>:: qualifier chain before TryName (including nested `>>`)
        name_start = i
        while name_start >= 2 and toks[name_start - 1][0] == "::":
            q = name_start - 2
            if toks[q][0] in (">", ">>"):
                ad = 0
                while q >= 0:
                    qt = toks[q][0]
                    if qt == ">>":
                        ad += 2
                    elif qt == ">":
                        ad += 1
                    elif qt == "<":
                        ad -= 1
                        if ad <= 0:
                            q -= 1
                            break
                    q -= 1
            if q >= 0 and _SC19A_IDENT_RE.match(toks[q][0]):
                name_start = q
            else:
                break
        if name_start >= 1 and toks[name_start - 1][0] == "::":
            name_start -= 1

        # Reject member calls obj.TryFoo(...) or ptr->TryFoo(...)
        if name_start >= 1 and toks[name_start - 1][0] in (".", "->"):
            continue

        # Collect prefix tokens back to statement boundary at depth 0 (handling nested `>>`)
        s = name_start - 1
        pd_b = 0
        bd_b = 0
        ad_b = 0
        while s >= 0:
            t = toks[s][0]
            if t == ")":
                pd_b += 1
            elif t == "(":
                if pd_b == 0:
                    break
                pd_b -= 1
            elif t == "]":
                bd_b += 1
            elif t == "[":
                if bd_b == 0:
                    break
                bd_b -= 1
            elif t == ">>":
                ad_b += 2
            elif t == ">":
                ad_b += 1
            elif t == "<":
                if ad_b > 0:
                    ad_b -= 1
            elif pd_b == 0 and bd_b == 0 and ad_b == 0 and t in (";", "{", "}", ":"):
                break
            s -= 1

        prefix = [toks[idx][0] for idx in range(s + 1, name_start)]
        if not prefix:
            continue

        # Skip leading template<...> (including nested `>>`) or [[...]] attributes
        pi = 0
        while pi < len(prefix):
            if prefix[pi] == "template" and pi + 1 < len(prefix) and prefix[pi + 1] == "<":
                pi += 1
                ad2 = 0
                while pi < len(prefix):
                    pt = prefix[pi]
                    if pt == "<":
                        ad2 += 1
                    elif pt == ">":
                        ad2 -= 1
                        if ad2 <= 0:
                            pi += 1
                            break
                    elif pt == ">>" and ad2 > 0:
                        ad2 = max(0, ad2 - 2)
                        if ad2 == 0:
                            pi += 1
                            break
                    pi += 1
            elif prefix[pi] == "[":
                bd2 = 0
                while pi < len(prefix):
                    if prefix[pi] == "[":
                        bd2 += 1
                    elif prefix[pi] == "]":
                        bd2 -= 1
                        if bd2 == 0:
                            pi += 1
                            break
                    pi += 1
            else:
                break

        ret_toks = prefix[pi:]
        if not ret_toks:
            continue

        # Reject expression/control-flow prefixes (and chained `&&`/`&` before final token)
        bad = False
        pd2 = 0
        ad2 = 0
        last_top: str | None = None
        last_idx = len(ret_toks) - 1
        for idx_r, rt in enumerate(ret_toks):
            if rt == "(":
                pd2 += 1
                continue
            if rt == ")":
                pd2 = max(0, pd2 - 1)
                if pd2 == 0:
                    last_top = ")"
                continue
            if rt == "<":
                ad2 += 1
                continue
            if rt == ">":
                if ad2 > 0:
                    ad2 -= 1
                    if ad2 == 0:
                        last_top = ">"
                    continue
                bad = True
                break
            if rt == ">>":
                if ad2 > 0:
                    ad2 = max(0, ad2 - 2)
                    if ad2 == 0:
                        last_top = ">"
                    continue
                bad = True
                break
            if pd2 > 0 or ad2 > 0:
                continue
            if rt in _SC19A_CTRL_FLOW_KW or rt in _SC19A_EXPR_ONLY_OPS:
                bad = True
                break
            if rt in ("&&", "&") and idx_r != last_idx:
                bad = True
                break
            if rt[0].isdigit():
                bad = True
                break
            last_top = rt
        if bad or last_top is None:
            continue

        # Reject C-style cast prefix like (void)TryFoo(...), keeping decltype(...)/__attribute__(...)
        if ret_toks[-1] == ")":
            pd3 = 0
            lp = len(ret_toks) - 1
            while lp >= 0:
                if ret_toks[lp] == ")":
                    pd3 += 1
                elif ret_toks[lp] == "(":
                    pd3 -= 1
                    if pd3 == 0:
                        break
                lp -= 1
            if lp <= 0 or ret_toks[lp - 1] not in _SC19A_DECLTYPE_KW:
                continue

        if last_top not in (">", "*", "&", "&&", ")") and not _SC19A_IDENT_RE.match(last_top):
            continue

        # Distinguish short-circuit `cond && TryFoo(a, b);` from ref decl `int &&TryFoo(int x);`
        if kind == "decl" and last_top in ("&", "&&") and len(ret_toks) == 2:
            if ret_toks[0] not in _SC19A_BUILTIN_TYPE_KW:
                param_toks = [toks[idx][0] for idx in range(j + 1, rparen)]
                if not _param_list_looks_like_decl(param_toks):
                    continue

        hits.append((lineno, kind, tok))
    return hits


def test_zero_try_route_probing_in_executor_sc19a() -> None:
    """Enforce SC-19a: 0 Try[A-Z]* function defs/decls/lambdas and 0 ZT-TEMP-ALIAS in executor/."""
    exec_dir = REPO_ROOT / "extension" / "src" / "executor"
    assert exec_dir.is_dir(), "extension/src/executor directory is missing"
    files = list(_iter_source_files(exec_dir, _SC19_EXECUTOR_SUFFIXES))
    assert files, "No .hpp/.h/.cpp/.cc files found under extension/src/executor/**"

    try_violations: list[str] = []
    alias_violations: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        raw = _read_text_cached(path)
        if "ZT-TEMP-ALIAS" in raw:
            for lineno, line in enumerate(raw.splitlines(), start=1):
                if "ZT-TEMP-ALIAS" in line:
                    alias_violations.append(f"{rel}:{lineno}: {line.strip()}")
        if "Try" not in raw:
            continue
        for lineno, kind, name in _find_try_func_defs_and_decls(raw):
            try_violations.append(f"{rel}:{lineno}: [{kind}] {name}")

    assert not try_violations, (
        "SC-19a violation: Try[A-Z]* function definitions/declarations/lambdas forbidden in "
        "extension/src/executor/**:\n" + "\n".join(try_violations)
    )
    assert not alias_violations, (
        "SC-19a violation: ZT-TEMP-ALIAS lines forbidden in extension/src/executor/**:\n"
        + "\n".join(alias_violations)
    )


# ---------------------------------------------------------------------------
# SC-19b: Zero Static Estimates in extension/src/executor/
# ---------------------------------------------------------------------------

_SC19B_STATIC_ESTIMATE_RE = re.compile(
    r"\b(?:estimated_cardinality|has_estimated_cardinality|est_ndv|est_max_ndv|selectivity)\b"
)
_SC19B_BREAKER_ESTIMATE_READ_RE = re.compile(
    r"(?:(?:\b(?:b|br|breaker[A-Za-z0-9_]*|stage[A-Za-z0-9_]*)(?:\.|->)|\]\s*(?:\.|->))estimated_rows\b"
    r"|(?:\.|->)estimated_bytes\b)(?!\s*=(?!=))"
)
_SC19B_EXEMPT_RELPATHS = frozenset(
    {
        "extension/src/abi/explain_analyze.hpp",
        "extension/src/abi/explain_analyze.cpp",
    }
)


def _find_static_estimate_hits(text: str) -> list[tuple[int, str]]:
    cleaned = _strip_c_comments(text)
    hits: list[tuple[int, str]] = []
    for m in _SC19B_STATIC_ESTIMATE_RE.finditer(cleaned):
        hits.append((_line_number(cleaned, m.start()), m.group(0)))
    for m in _SC19B_BREAKER_ESTIMATE_READ_RE.finditer(cleaned):
        hits.append((_line_number(cleaned, m.start()), m.group(0)))
    return hits


def test_zero_static_estimates_in_executor_sc19b() -> None:
    """Enforce SC-19b: 0 static planner estimate reads in extension/src/executor/ (excl. explain_analyze)."""
    # Adversarial positive/negative self-check on breaker estimate read guard.
    pos_hits = _find_static_estimate_hits(
        "uint64_t r = ok ? x : br.estimated_rows; uint64_t b = br.estimated_bytes;\n"
        "uint64_t r2 = b.estimated_rows + graph.breakers[i].estimated_rows;\n"
    )
    assert len(pos_hits) == 4, f"SC-19b breaker estimate read guard failed positive check: {pos_hits}"
    neg_hits = _find_static_estimate_hits(
        "br.estimated_rows = actual_rows; br.estimated_bytes = actual_bytes; rec.estimated_rows = 0ULL;\n"
    )
    assert not neg_hits, f"SC-19b breaker estimate read guard false positive on writes: {neg_hits}"

    exec_dir = REPO_ROOT / "extension" / "src" / "executor"
    assert exec_dir.is_dir(), "extension/src/executor directory is missing"
    files = list(_iter_source_files(exec_dir, _SC19_EXECUTOR_SUFFIXES))
    assert files, "No .hpp/.h/.cpp/.cc files found under extension/src/executor/**"

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in _SC19B_EXEMPT_RELPATHS:
            continue
        raw = _read_text_cached(path)
        if not any(
            tok in raw
            for tok in (
                "estimated_cardinality",
                "est_ndv",
                "est_max_ndv",
                "selectivity",
                "estimated_rows",
                "estimated_bytes",
            )
        ):
            continue
        cleaned = _read_cleaned_cached(path)
        for m in _SC19B_STATIC_ESTIMATE_RE.finditer(cleaned):
            lineno = _line_number(cleaned, m.start())
            violations.append(f"{rel}:{lineno}: {m.group(0)}")
        for m in _SC19B_BREAKER_ESTIMATE_READ_RE.finditer(cleaned):
            lineno = _line_number(cleaned, m.start())
            violations.append(f"{rel}:{lineno}: {m.group(0)}")

    assert not violations, (
        "SC-19b violation: static estimate identifiers forbidden in extension/src/executor/** "
        "(excluding extension/src/abi/explain_analyze.{hpp,cpp}):\n" + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# SC-19c: Conservative Data-Feature AOT Gate, 6-Layer Attribution, & ExprOp Table
# ---------------------------------------------------------------------------

_SC19C_UNVERIFIED_GUARD_RE = re.compile(
    r"(?:[!=]=\s*DataFeatureTrust::UnverifiedEstimate"
    r"|DataFeatureTrust::UnverifiedEstimate\s*[!=]=)"
)


def _extract_enum_body(cleaned: str, enum_name: str) -> str:
    m = re.search(rf"\benum\s+class\s+{re.escape(enum_name)}\b[^{{]*\{{([^}}]*)\}}", cleaned, re.S)
    assert m is not None, f"SC-19c violation: missing `enum class {enum_name}`"
    return m.group(1)


def test_conservative_data_feature_aot_gate_sc19c() -> None:
    """Enforce SC-19c: AotGateClass/DataFeatureTrust/OwnerComponent IR, conservative Class-B gating, & kExprOpTable."""
    exec_ir_path = REPO_ROOT / "extension" / "src" / "plan" / "exec_ir.hpp"
    assert exec_ir_path.is_file(), "Missing extension/src/plan/exec_ir.hpp"
    ir_clean = _read_cleaned_cached(exec_ir_path)

    gate_body = _extract_enum_body(ir_clean, "AotGateClass")
    for enumerator in ("None", "ShapeOrEncodingOnly", "DataFeatureDependent"):
        assert re.search(rf"\b{enumerator}\b", gate_body), (
            f"SC-19c violation: AotGateClass missing enumerator {enumerator}"
        )

    trust_body = _extract_enum_body(ir_clean, "DataFeatureTrust")
    for enumerator in (
        "UnverifiedEstimate",
        "HardDomainBound",
        "StorageMetadataExact",
        "BuildSideMeasured",
    ):
        assert re.search(rf"\b{enumerator}\b", trust_body), (
            f"SC-19c violation: DataFeatureTrust missing enumerator {enumerator}"
        )

    owner_body = _extract_enum_body(ir_clean, "OwnerComponent")
    for enumerator in (
        "PlanAdmit",
        "OptimizerRoute",
        "PlannerLower",
        "AqeRuntime",
        "ExecutorExec",
        "EngineKernel",
    ):
        assert re.search(rf"\b{enumerator}\b", owner_body), (
            f"SC-19c violation: OwnerComponent missing enumerator {enumerator}"
        )
    assert re.search(r"\bOwnerTag\s*\(\s*OwnerComponent\b", ir_clean), (
        "SC-19c violation: missing OwnerTag(OwnerComponent) in extension/src/plan/exec_ir.hpp"
    )
    for tag in (
        "[OWNER:PLAN_ADMIT]",
        "[OWNER:OPTIMIZER_ROUTE]",
        "[OWNER:PLANNER_LOWER]",
        "[OWNER:AQE_RUNTIME]",
        "[OWNER:EXECUTOR_EXEC]",
        "[OWNER:ENGINE_KERNEL]",
    ):
        assert tag in ir_clean, f"SC-19c violation: missing {tag} in OwnerTag()"

    # Verify conservative Class-B gating in physical_plan_selector.cpp and cost_selectors/*.cpp
    opt_phys = REPO_ROOT / "extension" / "src" / "optimizer" / "physical"
    selector_cpp = opt_phys / "physical_plan_selector.cpp"
    cost_selectors_dir = opt_phys / "cost_selectors"
    assert selector_cpp.is_file(), "Missing physical_plan_selector.cpp"
    cost_selector_files = sorted(_iter_source_files(cost_selectors_dir, frozenset({".cpp"})))
    assert cost_selector_files, "No .cpp files found under optimizer/physical/cost_selectors/"

    for path in [selector_cpp, *cost_selector_files]:
        rel = path.relative_to(REPO_ROOT).as_posix()
        cleaned = _read_cleaned_cached(path)
        assert "AotGateClass" in cleaned, f"SC-19c violation: {rel} must reference AotGateClass"
        assert "DataFeatureTrust" in cleaned, (
            f"SC-19c violation: {rel} must reference DataFeatureTrust"
        )
        assert "DataFeatureTrust::UnverifiedEstimate" in cleaned, (
            f"SC-19c violation: {rel} must explicitly guard DataFeatureTrust::UnverifiedEstimate"
        )

    # Specifically verify Class-B refusal of UnverifiedEstimate in agg & join selectors
    agg_sel = _read_cleaned_cached(cost_selectors_dir / "agg_and_fusion_selectors.cpp")
    assert _SC19C_UNVERIFIED_GUARD_RE.search(agg_sel), (
        "SC-19c violation: agg_and_fusion_selectors.cpp must refuse UnverifiedEstimate for Class B"
    )
    join_sel = _read_cleaned_cached(cost_selectors_dir / "join_cost_selectors.cpp")
    assert _SC19C_UNVERIFIED_GUARD_RE.search(join_sel), (
        "SC-19c violation: join_cost_selectors.cpp must refuse UnverifiedEstimate for Class B"
    )

    # Verify flat table-driven kExprOpTable dispatch and PhysicalExprPlan IR
    expr_plan_path = REPO_ROOT / "extension" / "src" / "plan" / "expr_exec_plan.hpp"
    assert expr_plan_path.is_file(), "Missing extension/src/plan/expr_exec_plan.hpp"
    expr_plan_clean = _read_cleaned_cached(expr_plan_path)
    _extract_enum_body(expr_plan_clean, "ExprOpDispatchKind")
    assert re.search(r"\bstruct\s+PhysicalExprPlan\b", expr_plan_clean), (
        "SC-19c violation: missing `struct PhysicalExprPlan` in expr_exec_plan.hpp"
    )

    expr_eval_path = REPO_ROOT / "extension" / "src" / "executor" / "expr_eval_recursive.cpp"
    assert expr_eval_path.is_file(), "Missing extension/src/executor/expr_eval_recursive.cpp"
    expr_eval_clean = _read_cleaned_cached(expr_eval_path)
    assert re.search(r"\bkExprOpTable\s*\[", expr_eval_clean), (
        "SC-19c violation: missing flat `kExprOpTable[...]` table-driven dispatch in expr_eval_recursive.cpp"
    )


# ---------------------------------------------------------------------------
# SC-19d: Engine SSOT Semantics, Single VRAM Truth, & DoubleBuffer Radix Sorts
# ---------------------------------------------------------------------------

_SC19D_MEMINFO_RE = re.compile(r"\b(?:hip|cuda)MemGetInfo\b")
_SC19D_WINDIV_RE = re.compile(r"\bWinDivI128[A-Za-z0-9_]*\b")
_SC19D_OLD_EXACT_AVG_INC_RE = re.compile(r'^\s*#\s*include\s+[<"](?:[^>"]*/)?ops/agg/exact_avg\.hpp[>"]', re.M)
_SC19D_RAW_RADIX_SORT_RE = re.compile(
    r"\b(?:cub::DeviceRadixSort|hipcub::DeviceRadixSort|rocprim::radix_sort[A-Za-z0-9_]*)\b"
)
_SC19D_DOUBLEBUFFER_RADIX_TARGETS = (
    "engine/ops/agg/grouped_agg_quantile_hist.hpp",
    "engine/ops/agg/grouped_agg_mode_mad.hpp",
    "engine/ops/window/window_order.hip",
    "engine/expr/expr_in_list.hip",
)


def test_engine_ssot_and_single_vram_truth_sc19d() -> None:
    """Enforce SC-19d: 0 raw MemGetInfo / WinDivI128 clones, SSOT exact_avg.hpp, & DoubleBuffer sorts."""
    engine_exts = frozenset({".h", ".hpp", ".cpp", ".cc", ".hip", ".cu"})
    meminfo_hits: list[str] = []
    windiv_hits: list[str] = []

    for sub in ("ops", "expr", "string"):
        sub_dir = ENGINE_DIR / sub
        assert sub_dir.is_dir(), f"Missing engine/{sub} directory"
        for path in _iter_source_files(sub_dir, engine_exts):
            raw = _read_text_cached(path)
            has_mi = "MemGetInfo" in raw
            has_wd = "WinDivI128" in raw
            if not has_mi and not has_wd:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            cleaned = _read_cleaned_cached(path)
            if has_mi:
                for m in _SC19D_MEMINFO_RE.finditer(cleaned):
                    meminfo_hits.append(f"{rel}:{_line_number(cleaned, m.start())}: {m.group(0)}")
            if has_wd:
                for m in _SC19D_WINDIV_RE.finditer(cleaned):
                    windiv_hits.append(f"{rel}:{_line_number(cleaned, m.start())}: {m.group(0)}")

    old_exact_avg = ENGINE_DIR / "ops" / "agg" / "exact_avg.hpp"
    assert not old_exact_avg.exists(), (
        "SC-19d violation: duplicated engine/ops/agg/exact_avg.hpp must not exist"
    )
    ssot_exact_avg = ENGINE_DIR / "common" / "semantics" / "exact_avg.hpp"
    assert ssot_exact_avg.is_file(), (
        "SC-19d violation: SSOT engine/common/semantics/exact_avg.hpp is missing"
    )
    common_hpp = list(_iter_source_files(ENGINE_DIR / "common", frozenset({".hpp"})))
    assert ssot_exact_avg in common_hpp, (
        "SC-19d violation: engine/common/semantics/exact_avg.hpp must be included in SC-12 common sweep"
    )

    old_inc_hits: list[str] = []
    inc_exts = frozenset({".h", ".hpp", ".cpp", ".cc", ".hip", ".cu", ".mm", ".metal"})
    for root_dir in (ENGINE_DIR, REPO_ROOT / "extension"):
        for path in _iter_source_files(root_dir, inc_exts):
            raw = _read_text_cached(path)
            if "exact_avg.hpp" not in raw:
                continue
            cleaned = _read_cleaned_cached(path)
            rel = path.relative_to(REPO_ROOT).as_posix()
            for m in _SC19D_OLD_EXACT_AVG_INC_RE.finditer(cleaned):
                old_inc_hits.append(
                    f"{rel}:{_line_number(cleaned, m.start())}: {m.group(0).strip()}"
                )

    raw_radix_hits: list[str] = []
    for rel in _SC19D_DOUBLEBUFFER_RADIX_TARGETS:
        p = REPO_ROOT / rel
        assert p.is_file(), f"SC-19d missing DoubleBuffer radix-sort target: {rel}"
        cleaned = _read_cleaned_cached(p)
        for m in _SC19D_RAW_RADIX_SORT_RE.finditer(cleaned):
            raw_radix_hits.append(f"{rel}:{_line_number(cleaned, m.start())}: {m.group(0)}")

    assert not meminfo_hits, (
        "SC-19d violation: raw hipMemGetInfo/cudaMemGetInfo forbidden in engine/{ops,expr,string}:\n"
        + "\n".join(meminfo_hits)
    )
    assert not windiv_hits, (
        "SC-19d violation: duplicated WinDivI128 clones forbidden in engine/{ops,expr,string}:\n"
        + "\n".join(windiv_hits)
    )
    assert not old_inc_hits, (
        "SC-19d violation: stale #include of ops/agg/exact_avg.hpp found:\n"
        + "\n".join(old_inc_hits)
    )
    assert not raw_radix_hits, (
        "SC-19d violation: raw DeviceRadixSort/radix_sort forbidden in DoubleBuffer-converted files:\n"
        + "\n".join(raw_radix_hits)
    )
