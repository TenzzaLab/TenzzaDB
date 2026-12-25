# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU architectural invariants (SC-01, SC-02, SC-04, SC-07, SC-08, SC-09, SC-12, SC-18c).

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
            return "\n" * tok.count("\n")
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
# SC-01: C ABI Freeze (12 headers, 27 ColumnStore vtable slots, 184 exports)
# ---------------------------------------------------------------------------

EXPECTED_ABI_HEADER_COUNT = 12
EXPECTED_COLUMN_STORE_API_SLOTS = 27
EXPECTED_EXPORTED_TENZZA_SYMS = 184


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
        ("engine/expr/jit_codegen/fused_agg_api.hip", "DeviceRestoreGuard"),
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
# Metal backend files pending Metal VNativeDictView migration (strictly locked to 2 files).
_VNATIVE_METAL_BACKEND_ALLOWLIST = frozenset(
    {
        "engine/metal/metal_varchar_native.mm",
        "engine/metal/metal_varchar_store.mm",
    }
)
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

_SC09_MAX_EXECUTOR_LOC = 55_000
_SC09_MAX_COMBINED_5DIR_LOC = 141_000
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
