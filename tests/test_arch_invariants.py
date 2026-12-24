# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU architectural invariants (SC-01, SC-02, SC-04, SC-12).

Zero GPU imports or runtime initialization; runs purely over repository sources
(and optionally inspects an already-built libtenzza_engine shared library via nm).
"""

from __future__ import annotations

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
        cleaned = _strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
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
        cleaned = _strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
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
        # Phase-1/2 temporary 1-file allowlist (scheduled for Slice S-5A3).
        "engine/string/string_hash_encode_ops.hpp",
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
        cleaned = _strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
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

_VNATIVE_SEG_RE = re.compile(r"TENZZA_VNATIVE_SEG_|VarcharNativeReadLocalDictEntry")

_VNATIVE_PERMANENT_ALLOWLIST = frozenset(
    {
        "engine/include/tenzza_storage_api.h",
        "engine/storage/vnative_dict_view.hpp",
        "engine/common/storage_views/vn_dict_view.hpp",
        "engine/storage/varchar_native_internal.hpp",
        "engine/storage/varchar_native_upload.hip",
        "engine/storage/varchar_native_tzdb_upload.hip",
    }
)

_VNATIVE_TEMP_ALLOWLIST = frozenset(
    {
        "engine/storage/column_store_internal.hpp",
        "engine/storage/column_store_local_dict_weights.hip",
        "engine/storage/varchar_localdict_fsst.hpp",
        "engine/tilelang/tl_runtime.hpp",
        "engine/metal/metal_varchar_native.mm",
        "engine/metal/metal_varchar_store.mm",
    }
)

_VNATIVE_ALLOWLIST = _VNATIVE_PERMANENT_ALLOWLIST | _VNATIVE_TEMP_ALLOWLIST


def test_vnative_seg_allowlist_sc04() -> None:
    violations: list[str] = []
    forbidden_layer_hits: list[str] = []
    suffixes = frozenset({".hpp", ".hip", ".cu", ".h", ".mm"})
    for path in _iter_source_files(ENGINE_DIR, suffixes):
        rel = path.relative_to(REPO_ROOT).as_posix()
        cleaned = _strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
        match = _VNATIVE_SEG_RE.search(cleaned)
        if match is None:
            continue
        lineno = _line_number(cleaned, match.start())
        if rel.startswith(("engine/expr/", "engine/ops/", "engine/string/")):
            forbidden_layer_hits.append(f"{rel}:{lineno}: {match.group(0)}")
        if rel not in _VNATIVE_ALLOWLIST:
            violations.append(f"{rel}:{lineno}: {match.group(0)}")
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
    r'^\s*#\s*include\s+[<"]((?:\.\./)*(?:executor|optimizer|planner)/[^>"]+)[>"]',
    re.M,
)
# Temporary Phase-1 leaf allowlist for S-3C gpu_capability_contract.hpp;
# deleted in S-4A1a/S-4A2b when those 3 leaves move to common/ or plan/.
_PLAN_PHASE1_ALLOWED_PLANNER_LEAVES: frozenset[str] = frozenset(
    {
        "planner/func_alias_canonical.hpp",
        "planner/column_type.hpp",
        "planner/expr_cast_policy.hpp",
    }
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
    if plan_dir.is_dir():
        for path in _iter_source_files(plan_dir, frozenset({".hpp", ".h", ".cpp"})):
            rel = path.relative_to(REPO_ROOT).as_posix()
            cleaned = _strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
            for match in _PLAN_FORBIDDEN_INCLUDE_RE.finditer(cleaned):
                if match.group(1) in _PLAN_PHASE1_ALLOWED_PLANNER_LEAVES:
                    continue
                lineno = _line_number(cleaned, match.start())
                violations.append(f"{rel}:{lineno}: {match.group(0).strip()}")

    common_dir = ENGINE_DIR / "common"
    if common_dir.is_dir():
        for path in _iter_source_files(
            common_dir, frozenset({".hpp", ".h", ".hip", ".cu", ".cpp"})
        ):
            rel = path.relative_to(REPO_ROOT).as_posix()
            cleaned = _strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
            for match in _COMMON_FORBIDDEN_INCLUDE_RE.finditer(cleaned):
                lineno = _line_number(cleaned, match.start())
                violations.append(f"{rel}:{lineno}: {match.group(0).strip()}")
        anti_hack = _load_anti_hack_module()
        for path in _iter_source_files(common_dir, frozenset(anti_hack.SOURCE_EXTENSIONS)):
            for v in anti_hack.scan_file(path, REPO_ROOT):
                violations.append(v.format())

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
        cleaned = _strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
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
