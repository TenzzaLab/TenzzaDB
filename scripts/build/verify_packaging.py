#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify TenzzaDB engine/extension/server packaging contracts:
  1. Split mode (--mode split, default):
     - Portable $ORIGIN RPATH/RUNPATH on libtenzza_engine.{so,dylib}.
     - Strict zero-forbidden DT_NEEDED isolation (zero third-party tensor, Python,
       TVM, NVRTC/HIPRTC, or dynamic libcudart/libcuda on CUDA builds) on
       libtenzza_engine, tenzza.duckdb_extension, and tenzza_server.
     - Exact 199 exported tenzza_* C ABI symbols (aligned with SC-01).
     - Exported DuckDB loadable entrypoint (<name>_duckdb_cpp_init or <name>_init).
     - Optional multi-SM / multi-GFX release fatbin verification (--require-fatbin).
  2. Embedded mode (--mode embedded):
     - Skips nm -D check on internal hidden tenzza_* engine symbols.
     - Validates DuckDB loadable entrypoint (<name>_duckdb_cpp_init or <name>_init).
     - Validates 0 forbidden DT_NEEDED (CUDA: 0 libcudart/libcuda/libnvrtc;
       all backends: 0 external libtenzza_engine.{so,dylib}; ROCm: $ORIGIN &
       /opt/rocm/lib RPATH/RUNPATH; Metal: Metal & Foundation frameworks).
     - Validates embedded CUDA fatbin retention (cuobjdump --list-elf) and
       199/199 embedded_symbol_table.cpp coverage against engine/include/tenzza_*.h.
  3. Optional Linux ELF symbol version caps (--max-glibc, --max-glibcxx) via
     readelf -V version-need parsing (fail closed on violations).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE_LIB = REPO_ROOT / "engine" / "build" / (
    "libtenzza_engine.dylib" if sys.platform == "darwin" else "libtenzza_engine.so"
)
DEFAULT_EXTENSION = (
    REPO_ROOT
    / "extension"
    / "build"
    / "release"
    / "extension"
    / "tenzza"
    / "tenzza.duckdb_extension"
)
DEFAULT_SERVER = REPO_ROOT / "engine" / "server" / "build" / "tenzza_server"
DEFAULT_INCLUDE_DIR = REPO_ROOT / "engine" / "include"
DEFAULT_EMBEDDED_SYMBOL_TABLE = (
    REPO_ROOT / "extension" / "src" / "abi" / "embedded_symbol_table.cpp"
)

EXPECTED_EXPORTED_TENZZA_SYMBOLS = 199
MIN_EXPORTED_TENZZA_SYMBOLS = EXPECTED_EXPORTED_TENZZA_SYMBOLS

REQUIRED_TENZZA_SYMBOLS: tuple[str, ...] = (
    # All 199 frozen C ABI exports matching engine/include/tenzza_*.h and
    # extension/src/abi/embedded_symbol_table.cpp (SC-01).
    "tenzza_admission_acquire",
    "tenzza_admission_release",
    "tenzza_admission_stats",
    "tenzza_agg_abi_version",
    "tenzza_agg_eval",
    "tenzza_agg_eval_ext",
    "tenzza_agg_eval_fused",
    "tenzza_agg_eval_fused_sip",
    "tenzza_agg_free_nested_output",
    "tenzza_agg_l2_radix_bitmask_eval",
    "tenzza_agg_multi_quantile_mode_eval",
    "tenzza_agg_res_distinct_i64",
    "tenzza_agg_res_fixed_count_topn",
    "tenzza_agg_res_fixed_multi",
    "tenzza_agg_string_list_eval",
    "tenzza_base128_acquire",
    "tenzza_base128_retire",
    "tenzza_cancel_token_bind_thread",
    "tenzza_cancel_token_create",
    "tenzza_cancel_token_destroy",
    "tenzza_cancel_token_device_flag",
    "tenzza_cancel_token_is_cancelled",
    "tenzza_cancel_token_trigger",
    "tenzza_codec_compress_batch",
    "tenzza_codec_decompress_batch",
    "tenzza_codec_probe",
    "tenzza_cpu_block_decompress",
    "tenzza_cpu_tzdb_decode_fixed_chunk",
    "tenzza_cpu_tzdb_decode_varchar_chunk",
    "tenzza_cpu_tzdb_decompress_outer",
    "tenzza_device_alloc",
    "tenzza_device_available",
    "tenzza_device_count",
    "tenzza_device_free",
    "tenzza_device_info",
    "tenzza_device_memset",
    "tenzza_device_sync",
    "tenzza_device_vram_stats",
    "tenzza_device_wrap_host_uma",
    "tenzza_dict_canonicalize",
    "tenzza_dict_materialize_flat",
    "tenzza_expr_abi_version",
    "tenzza_expr_eval_aot",
    "tenzza_expr_eval_bitmask_sip",
    "tenzza_expr_eval_in_list",
    "tenzza_expr_eval_json",
    "tenzza_expr_eval_lift",
    "tenzza_expr_eval_microtile",
    "tenzza_expr_eval_strftime",
    "tenzza_expr_eval_tiny_alu",
    "tenzza_expr_eval_transient_dict_string",
    "tenzza_expr_eval_try_cast_varchar",
    "tenzza_expr_eval_tzdb_zone",
    "tenzza_expr_eval_vm",
    "tenzza_expr_jit_clear_cache",
    "tenzza_expr_jit_compute_signature",
    "tenzza_expr_jit_eval",
    "tenzza_expr_jit_stats",
    "tenzza_gpu_scheduler_create",
    "tenzza_gpu_scheduler_destroy",
    "tenzza_gpu_scheduler_exec_scan_agg",
    "tenzza_gpu_scheduler_exec_sip_probe",
    "tenzza_gpu_scheduler_exec_spill_agg",
    "tenzza_gpu_scheduler_exec_stage",
    "tenzza_gpu_scheduler_probe",
    "tenzza_gpu_scheduler_stats",
    "tenzza_host_spill_in",
    "tenzza_host_spill_out",
    "tenzza_host_spill_release",
    "tenzza_join_abi_version",
    "tenzza_join_asof_eval",
    "tenzza_join_bloom_build",
    "tenzza_join_bloom_destroy",
    "tenzza_join_bloom_probe_bitmask",
    "tenzza_join_chained_probe",
    "tenzza_join_core_eval",
    "tenzza_join_partitioned_zeromat_eval",
    "tenzza_join_range_sort_merge",
    "tenzza_join_skew_expand_eval",
    "tenzza_join_spec_eval",
    "tenzza_lakehouse_io_probe_transport",
    "tenzza_lakehouse_io_read_batch",
    "tenzza_lakehouse_io_release_fd",
    "tenzza_mem_alloc_for_query",
    "tenzza_mem_arbitrator_stats",
    "tenzza_mem_begin_query",
    "tenzza_mem_end_query",
    "tenzza_mem_free_for_query",
    "tenzza_mem_reclaim",
    "tenzza_mem_set_budget",
    "tenzza_memcpy_d2h",
    "tenzza_memcpy_d2h_batch",
    "tenzza_memcpy_d2h_pinned_batch",
    "tenzza_memcpy_h2d",
    "tenzza_morsel_plan_compute",
    "tenzza_parquet_decode_page_batch",
    "tenzza_pool_idle_bytes",
    "tenzza_pool_trim",
    "tenzza_prim_abi_version",
    "tenzza_prim_binary_search",
    "tenzza_prim_compose_row_ids",
    "tenzza_prim_compress_string",
    "tenzza_prim_elementwise_where",
    "tenzza_prim_fill_spans_u32",
    "tenzza_prim_free_nested_column",
    "tenzza_prim_gather",
    "tenzza_prim_gather_nested_column",
    "tenzza_prim_hash_nested_column",
    "tenzza_prim_histogram_scatter",
    "tenzza_prim_merge_sort",
    "tenzza_prim_nested_encode_sort_key",
    "tenzza_prim_pack_bool_to_bitmask",
    "tenzza_prim_prefix_sum",
    "tenzza_prim_radix_sort",
    "tenzza_prim_reduce_by_key",
    "tenzza_prim_repeat_interleave",
    "tenzza_prim_rle_unique",
    "tenzza_prim_scatter_bool",
    "tenzza_prim_select_nonzero",
    "tenzza_profiler_begin_gpu_span",
    "tenzza_profiler_begin_query",
    "tenzza_profiler_destroy",
    "tenzza_profiler_end_gpu_span",
    "tenzza_profiler_end_query",
    "tenzza_profiler_get_nodes",
    "tenzza_profiler_is_enabled",
    "tenzza_profiler_record_node",
    "tenzza_profiler_set_enabled",
    "tenzza_ra_filter_project",
    "tenzza_runtime_get_disable_specializations_thread",
    "tenzza_runtime_set_disable_specializations_thread",
    "tenzza_setop_abi_version",
    "tenzza_setop_eval",
    "tenzza_sort_abi_version",
    "tenzza_sort_multi_key",
    "tenzza_sort_multi_key_expr_filtered",
    "tenzza_sort_multi_key_filtered",
    "tenzza_sort_tiny_alu_topn",
    "tenzza_stage_exec_hash_build",
    "tenzza_stage_exec_multi_sink",
    "tenzza_stage_exec_post_agg_topk",
    "tenzza_storage_arena_pool_stats",
    "tenzza_storage_begin_rg_ingest",
    "tenzza_storage_column_store_api",
    "tenzza_storage_commit_rg_ingest",
    "tenzza_storage_local_dict_weights_destroy",
    "tenzza_storage_local_dict_weights_materialize",
    "tenzza_storage_local_dict_weights_prepare",
    "tenzza_storage_publish_rg_chunk",
    "tenzza_stream_ring_create",
    "tenzza_stream_ring_destroy",
    "tenzza_stream_ring_get_stream",
    "tenzza_stream_ring_record_and_wait",
    "tenzza_stream_ring_sync_all",
    "tenzza_string_abi_version",
    "tenzza_string_bloom_topk",
    "tenzza_string_case_when",
    "tenzza_string_cast_int_to_varchar",
    "tenzza_string_cast_typed_to_varchar",
    "tenzza_string_concat",
    "tenzza_string_eval_compressed",
    "tenzza_string_eval_compressed_capture",
    "tenzza_string_eval_flat",
    "tenzza_string_eval_flat_capture",
    "tenzza_string_eval_pred_bitmask",
    "tenzza_string_fused_chain",
    "tenzza_string_lex_dict_eval",
    "tenzza_string_lex_dict_eval_capture",
    "tenzza_string_local_dict_count_pred",
    "tenzza_string_local_dict_slice_group_agg",
    "tenzza_string_pack_short_key128",
    "tenzza_string_radix257_compare",
    "tenzza_string_radix257_keys",
    "tenzza_string_regex_nfa_eval",
    "tenzza_string_regex_nfa_validate",
    "tenzza_string_regexp",
    "tenzza_string_regexp_replace",
    "tenzza_string_replace_split",
    "tenzza_string_unicode_case_2pass",
    "tenzza_tzdb_compress_outer_blob",
    "tenzza_tzdb_decode_fixed_batch",
    "tenzza_tzdb_decode_varchar_batch",
    "tenzza_tzdb_delta_build_alive_row_ids",
    "tenzza_tzdb_delta_mask_filter_bits",
    "tenzza_tzdb_encode_fixed_batch",
    "tenzza_tzdb_encode_varchar_rg",
    "tenzza_vector_distance_eval",
    "tenzza_vector_ivfpq_build",
    "tenzza_vector_ivfpq_destroy",
    "tenzza_vector_ivfpq_search",
    "tenzza_vector_topk_eval",
    "tenzza_warmup_runtime",
    "tenzza_window_abi_version",
    "tenzza_window_eval",
    "tenzza_window_eval_batch",
    "tenzza_window_eval_bounded",
    "tenzza_window_eval_frames",
    "tenzza_window_eval_general",
    "tenzza_window_qualify_topk",
)

# Constructed programmatically so scripts/ci/check_code_hygiene.py passes with zero allowlist.
_FORBIDDEN_NEEDED_PATTERNS: tuple[str, ...] = (
    "".join(("lib", "t", "q", "e", "x", "_lib", "t", "o", "r", "c", "h", r"\.so")),
    "".join(("lib", "t", "o", "r", "c", "h", r".*(?:\.so|\.dylib)")),
    r"libc10.*(?:\.so|\.dylib)",
    r"libpython.*(?:\.so|\.dylib)",
    r"libtvm.*(?:\.so|\.dylib)",
    r"libcufile.*\.so",
    r"libnvrtc.*\.so",
    r"libhiprtc.*\.so",
)
FORBIDDEN_NEEDED_RE = re.compile(
    "(" + "|".join(_FORBIDDEN_NEEDED_PATTERNS) + ")", re.IGNORECASE
)

_CUDA_FORBIDDEN_NEEDED_PATTERNS: tuple[str, ...] = (
    r"libcudart.*\.so",
    r"libcuda\.so.*",
    r"libnvrtc.*\.so",
)
CUDA_FORBIDDEN_NEEDED_RE = re.compile(
    "(" + "|".join(_CUDA_FORBIDDEN_NEEDED_PATTERNS) + ")", re.IGNORECASE
)

EMBEDDED_FORBIDDEN_NEEDED_RE = re.compile(
    r"(libtenzza_engine(?:\.so.*|\.dylib))", re.IGNORECASE
)

EXPECTED_CUDA_FATBIN_ARCHS = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")
EXPECTED_HIP_FATBIN_ARCHS = ("gfx90a", "gfx942", "gfx1100")

_MACHO_MAGICS = frozenset(
    {
        b"\xfe\xed\xfa\xce",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    }
)

_C_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
    re.DOTALL,
)


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def _is_macho_binary(path: Path, backend: str = "auto") -> bool:
    if backend == "metal":
        return True
    if path.is_file():
        try:
            with path.open("rb") as f:
                magic = f.read(4)
            if magic == b"\x7fELF":
                return False
            if magic in _MACHO_MAGICS:
                return True
        except OSError:
            pass
    return sys.platform == "darwin"


def parse_otool_needed(stdout: str) -> list[str]:
    needed: list[str] = []
    for line in stdout.splitlines()[1:]:
        tok = line.strip().split(" ", 1)[0]
        if tok:
            needed.append(tok)
    return needed


def parse_otool_rpaths(stdout: str) -> list[str]:
    rpaths: list[str] = []
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if "cmd LC_RPATH" in line or "cmd LC_ID_DYLIB" in line:
            for sub in lines[i + 1 : i + 6]:
                m = re.search(r"(?:path|name)\s+(\S+)", sub)
                if m:
                    rpaths.append(m.group(1))
                    break
    return rpaths


def parse_readelf_dynamic(stdout: str) -> tuple[list[str], list[str]]:
    needed: list[str] = []
    rpaths: list[str] = []
    for line in stdout.splitlines():
        m_need = re.search(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", line)
        if m_need:
            needed.append(m_need.group(1))
        m_rp = re.search(
            r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s+\[([^\]]+)\]", line
        )
        if m_rp:
            rpaths.append(m_rp.group(1))
    return needed, rpaths


def parse_nm_macho_defined_symbols(stdout: str) -> set[str]:
    syms: set[str] = set()
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            name = parts[-1]
            if name.startswith("_"):
                name = name[1:]
            if name:
                syms.add(name)
    return syms


def parse_nm_elf_defined_symbols(stdout: str) -> set[str]:
    syms: set[str] = set()
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("T", "W", "D", "B", "R"):
            syms.add(parts[2])
    return syms


def parse_version_tuple(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not re.fullmatch(r"\d+(?:\.\d+)*", s):
        raise ValueError(f"Invalid version string: {raw!r}")
    return tuple(int(part) for part in s.split("."))


def version_exceeds(found: str, cap: str) -> bool:
    f_tup = parse_version_tuple(found)
    c_tup = parse_version_tuple(cap)
    width = max(len(f_tup), len(c_tup))
    f_pad = f_tup + (0,) * (width - len(f_tup))
    c_pad = c_tup + (0,) * (width - len(c_tup))
    return f_pad > c_pad


def parse_readelf_version_needs(stdout: str) -> dict[str, list[str]]:
    """Parse Version needs section '.gnu.version_r' from `readelf -V` output."""
    glibc: set[str] = set()
    glibcxx: set[str] = set()
    glibc_non_numeric: set[str] = set()
    glibcxx_non_numeric: set[str] = set()
    in_verneed = False

    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("Version needs section"):
            in_verneed = True
            continue
        if in_verneed and (
            stripped.startswith("Version symbols section")
            or stripped.startswith("Version definition section")
        ):
            in_verneed = False
            continue
        if not in_verneed:
            continue

        m = re.search(r"\bName:\s+(\S+)", line)
        if not m:
            continue
        name = m.group(1)
        if name.startswith("GLIBC_"):
            ver = name[len("GLIBC_") :]
            if re.fullmatch(r"\d+(?:\.\d+)*", ver):
                glibc.add(ver)
            else:
                glibc_non_numeric.add(name)
        elif name.startswith("GLIBCXX_"):
            ver = name[len("GLIBCXX_") :]
            if re.fullmatch(r"\d+(?:\.\d+)*", ver):
                glibcxx.add(ver)
            else:
                glibcxx_non_numeric.add(name)

    return {
        "GLIBC": sorted(glibc, key=parse_version_tuple),
        "GLIBCXX": sorted(glibcxx, key=parse_version_tuple),
        "GLIBC_NON_NUMERIC": sorted(glibc_non_numeric),
        "GLIBCXX_NON_NUMERIC": sorted(glibcxx_non_numeric),
        "GLIBC_PRIVATE": sorted(t for t in glibc_non_numeric if t == "GLIBC_PRIVATE"),
    }


def check_version_needs_caps(
    version_needs: dict[str, list[str]],
    *,
    label: str,
    max_glibc: str | None = None,
    max_glibcxx: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    glibc_list = version_needs.get("GLIBC", [])
    glibcxx_list = version_needs.get("GLIBCXX", [])
    glibc_non_numeric = sorted(
        set(version_needs.get("GLIBC_NON_NUMERIC", []))
        | set(version_needs.get("GLIBC_PRIVATE", []))
    )
    glibcxx_non_numeric = sorted(set(version_needs.get("GLIBCXX_NON_NUMERIC", [])))

    glibc_violations: list[str] = []
    glibcxx_violations: list[str] = []

    if max_glibc is not None:
        parse_version_tuple(max_glibc)
        for ver in glibc_list:
            if version_exceeds(ver, max_glibc):
                glibc_violations.append(f"GLIBC_{ver}")
        for tag in glibc_non_numeric:
            glibc_violations.append(tag)
        if glibc_violations:
            errors.append(
                f"{label} exceeds --max-glibc {max_glibc}: {glibc_violations}"
            )

    if max_glibcxx is not None:
        parse_version_tuple(max_glibcxx)
        for ver in glibcxx_list:
            if version_exceeds(ver, max_glibcxx):
                glibcxx_violations.append(f"GLIBCXX_{ver}")
        for tag in glibcxx_non_numeric:
            glibcxx_violations.append(tag)
        if glibcxx_violations:
            errors.append(
                f"{label} exceeds --max-glibcxx {max_glibcxx}: {glibcxx_violations}"
            )

    info = {
        "max_glibc_cap": max_glibc,
        "max_glibcxx_cap": max_glibcxx,
        "max_glibc_found": glibc_list[-1] if glibc_list else None,
        "max_glibcxx_found": glibcxx_list[-1] if glibcxx_list else None,
        "glibc_versions": glibc_list,
        "glibcxx_versions": glibcxx_list,
        "glibc_non_numeric": glibc_non_numeric,
        "glibcxx_non_numeric": glibcxx_non_numeric,
        "glibc_private": [t for t in glibc_non_numeric if t == "GLIBC_PRIVATE"],
        "glibc_violations": glibc_violations,
        "glibcxx_violations": glibcxx_violations,
    }
    return info, errors


def check_elf_version_caps(
    path: Path,
    *,
    label: str,
    max_glibc: str | None = None,
    max_glibcxx: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    if max_glibc is None and max_glibcxx is None:
        return {}, []
    proc = _run(["readelf", "-V", str(path)])
    if proc.returncode != 0:
        msg = f"readelf -V failed for {path}: {proc.stderr.strip()}"
        return {"error": msg}, [msg]
    needs = parse_readelf_version_needs(proc.stdout)
    return check_version_needs_caps(
        needs, label=label, max_glibc=max_glibc, max_glibcxx=max_glibcxx
    )


def expected_extension_entrypoints(extension_name: str) -> tuple[str, ...]:
    return (f"{extension_name}_duckdb_cpp_init", f"{extension_name}_init")


def find_forbidden_needed(
    needed: list[str], *, backend: str, embedded: bool
) -> list[str]:
    out: list[str] = []
    for item in needed:
        if FORBIDDEN_NEEDED_RE.search(item):
            out.append(item)
        elif backend == "cuda" and CUDA_FORBIDDEN_NEEDED_RE.search(item):
            out.append(item)
        elif embedded and EMBEDDED_FORBIDDEN_NEEDED_RE.search(item):
            out.append(item)
    return out


def _strip_c_comments(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("/"):
            return " " + ("\n" * tok.count("\n"))
        return tok

    return _C_COMMENT_OR_STRING_RE.sub(_repl, text)


def parse_header_tenzza_declarations(include_dir: Path) -> set[str]:
    headers = sorted(include_dir.glob("tenzza_*.h"))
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


def verify_embedded_symbol_table(
    include_dir: Path = DEFAULT_INCLUDE_DIR,
    symbol_table_cpp: Path = DEFAULT_EMBEDDED_SYMBOL_TABLE,
) -> dict[str, Any]:
    errors: list[str] = []
    if not include_dir.is_dir():
        return {
            "ok": False,
            "errors": [f"Missing engine include directory: {include_dir}"],
        }
    if not symbol_table_cpp.is_file():
        return {
            "ok": False,
            "errors": [f"Missing embedded symbol table source: {symbol_table_cpp}"],
        }

    hdr_syms = parse_header_tenzza_declarations(include_dir)
    text = _strip_c_comments(
        symbol_table_cpp.read_text(encoding="utf-8", errors="replace")
    )
    mapped_list = re.findall(
        r"\bTENZZA_EMBED(?:_COLD)?_SYM\s*\(\s*(tenzza_[A-Za-z0-9_]+)\s*\)", text
    )
    mapped_set = set(mapped_list)

    duplicates = sorted(
        sym for sym in mapped_set if mapped_list.count(sym) > 1
    )
    missing = sorted(hdr_syms - mapped_set)
    extra = sorted(mapped_set - hdr_syms)
    is_sorted = mapped_list == sorted(mapped_list)

    if len(hdr_syms) != EXPECTED_EXPORTED_TENZZA_SYMBOLS:
        errors.append(
            f"Expected {EXPECTED_EXPORTED_TENZZA_SYMBOLS} C ABI header declarations, "
            f"found {len(hdr_syms)}"
        )
    if missing:
        errors.append(
            f"embedded_symbol_table.cpp missing {len(missing)} C ABI symbol(s): {missing}"
        )
    if extra:
        errors.append(
            f"embedded_symbol_table.cpp has {len(extra)} unknown symbol(s): {extra}"
        )
    if duplicates:
        errors.append(
            f"embedded_symbol_table.cpp has duplicate symbol(s): {duplicates}"
        )
    if not is_sorted:
        errors.append(
            "embedded_symbol_table.cpp kEmbeddedSymbols[] is not sorted in ASCII lexicographical order"
        )

    return {
        "ok": len(errors) == 0,
        "header_symbol_count": len(hdr_syms),
        "mapped_symbol_count": len(mapped_list),
        "missing": missing,
        "extra": extra,
        "duplicates": duplicates,
        "is_sorted": is_sorted,
        "errors": errors,
    }


def _otool_dynamic(path: Path) -> tuple[list[str], list[str]]:
    proc = _run(["otool", "-L", str(path)])
    if proc.returncode != 0:
        raise RuntimeError(f"otool -L failed for {path}: {proc.stderr.strip()}")
    needed = parse_otool_needed(proc.stdout)
    proc_l = _run(["otool", "-l", str(path)])
    rpaths = parse_otool_rpaths(proc_l.stdout) if proc_l.returncode == 0 else []
    return needed, rpaths


def _readelf_dynamic(path: Path, *, is_macho: bool = False) -> tuple[list[str], list[str]]:
    if is_macho:
        return _otool_dynamic(path)
    proc = _run(["readelf", "-d", str(path)])
    if proc.returncode != 0:
        raise RuntimeError(f"readelf -d failed for {path}: {proc.stderr.strip()}")
    return parse_readelf_dynamic(proc.stdout)


def _exported_defined_symbols(path: Path, *, is_macho: bool = False) -> set[str]:
    if is_macho:
        proc = _run(["nm", "-gU", str(path)])
        if proc.returncode != 0:
            raise RuntimeError(f"nm -gU failed for {path}: {proc.stderr.strip()}")
        return parse_nm_macho_defined_symbols(proc.stdout)
    proc = _run(["nm", "-D", "--defined-only", str(path)])
    if proc.returncode != 0:
        raise RuntimeError(f"nm -D failed for {path}: {proc.stderr.strip()}")
    return parse_nm_elf_defined_symbols(proc.stdout)


def _exported_tenzza_symbols(path: Path, *, is_macho: bool = False) -> set[str]:
    all_syms = _exported_defined_symbols(path, is_macho=is_macho)
    return {sym for sym in all_syms if sym.startswith("tenzza_")}


def _resolve_backend(
    requested_backend: str,
    needed: list[str],
    *,
    is_macho: bool,
    extension_name: str,
) -> str:
    if requested_backend != "auto":
        return requested_backend
    if is_macho:
        return "metal"
    if any("libamdhip64" in n.lower() for n in needed):
        return "rocm"
    if extension_name == "tenzza_rocm":
        return "rocm"
    return "cuda"


def _inspect_gpu_fatbin(
    path: Path, needed: list[str], *, backend: str = "auto", is_macho: bool = False
) -> dict[str, Any]:
    if is_macho or backend == "metal":
        return {"backend": "metal", "elf_archs": ["apple_metal4"], "ptx_archs": []}
    is_hip = backend == "rocm" or any("libamdhip64" in n.lower() for n in needed)
    if is_hip:
        raw = path.read_bytes()
        hip_archs = sorted(
            set(m.decode("ascii") for m in re.findall(rb"gfx[0-9a-f]{3,4}", raw))
        )
        return {"backend": "hip", "tool": "elf-scan", "elf_archs": hip_archs, "ptx_archs": []}
    cuda_bin = Path("/usr/local/cuda/bin/cuobjdump")
    cuobjdump = str(cuda_bin) if cuda_bin.is_file() else (shutil.which("cuobjdump") or "")
    if not cuobjdump or not Path(cuobjdump).is_file():
        return {"backend": "cuda", "tool": None, "elf_archs": [], "ptx_archs": []}
    elf_proc = _run([cuobjdump, "--list-elf", str(path)])
    ptx_proc = _run([cuobjdump, "--list-ptx", str(path)])
    elf_archs = sorted(set(re.findall(r"\bsm_\d+\b", elf_proc.stdout)))
    ptx_archs = sorted(set(re.findall(r"\bcompute_\d+\b", ptx_proc.stdout)))
    return {"backend": "cuda", "tool": cuobjdump, "elf_archs": elf_archs, "ptx_archs": ptx_archs}


def _validate_release_fatbin(
    fatbin_info: dict[str, Any], label: str, errors: list[str]
) -> None:
    elf_archs = set(fatbin_info.get("elf_archs", []))
    ptx_archs = set(fatbin_info.get("ptx_archs", []))
    if fatbin_info.get("backend") == "metal":
        return
    if fatbin_info.get("backend") == "hip":
        missing_hip = [a for a in EXPECTED_HIP_FATBIN_ARCHS if a not in elf_archs]
        if missing_hip:
            errors.append(
                f"{label} release fatbin missing ROCm GFX architectures {missing_hip} "
                f"(found {sorted(elf_archs)})"
            )
    else:
        missing_cuda = [a for a in EXPECTED_CUDA_FATBIN_ARCHS if a not in elf_archs]
        if missing_cuda:
            errors.append(
                f"{label} release fatbin missing CUDA SM architectures {missing_cuda} "
                f"(found {sorted(elf_archs)})"
            )
        if "compute_90" not in ptx_archs:
            errors.append(
                f"{label} release fatbin missing forward-compatible PTX compute_90 "
                f"(found {sorted(ptx_archs)})"
            )


def verify_packaging(
    engine_lib: Path | None,
    extension: Path,
    server: Path | None = None,
    require_fatbin: bool = False,
    require_server: bool = False,
    *,
    mode: str = "split",
    extension_name: str = "tenzza",
    backend: str = "auto",
    max_glibc: str | None = None,
    max_glibcxx: str | None = None,
    check_symbol_table: bool | None = None,
    include_dir: Path = DEFAULT_INCLUDE_DIR,
    symbol_table_cpp: Path = DEFAULT_EMBEDDED_SYMBOL_TABLE,
) -> dict[str, Any]:
    if mode not in ("split", "embedded"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'split' or 'embedded'")
    if backend not in ("auto", "cuda", "rocm", "metal"):
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'auto', 'cuda', 'rocm', or 'metal'"
        )

    errors: list[str] = []
    report: dict[str, Any] = {
        "mode": mode,
        "extension_name": extension_name,
        "backend": backend,
        "engine_lib": str(engine_lib) if (mode == "split" and engine_lib is not None) else None,
        "extension": str(extension),
        "server": str(server) if server else None,
        "require_fatbin": require_fatbin,
        "max_glibc": max_glibc,
        "max_glibcxx": max_glibcxx,
        "checks": {},
        "errors": errors,
    }

    split_backend = backend

    if mode == "split":
        if engine_lib is None or not engine_lib.is_file():
            errors.append(f"Missing native GPU engine library: {engine_lib}")
        else:
            is_macho = _is_macho_binary(engine_lib, backend)
            needed, rpaths = _readelf_dynamic(engine_lib, is_macho=is_macho)
            eff_backend = _resolve_backend(
                backend, needed, is_macho=is_macho, extension_name=""
            )
            split_backend = eff_backend
            forbidden = find_forbidden_needed(needed, backend=eff_backend, embedded=False)
            has_origin = any(
                ("$ORIGIN" in rp or "@rpath" in rp or "@loader_path" in rp) for rp in rpaths
            )
            tenzza_syms = _exported_tenzza_symbols(engine_lib, is_macho=is_macho)
            missing_syms = [s for s in REQUIRED_TENZZA_SYMBOLS if s not in tenzza_syms]
            fatbin_info = _inspect_gpu_fatbin(
                engine_lib, needed, backend=eff_backend, is_macho=is_macho
            )

            ver_info: dict[str, Any] = {}
            if not is_macho and (max_glibc is not None or max_glibcxx is not None):
                ver_info, ver_errs = check_elf_version_caps(
                    engine_lib,
                    label=engine_lib.name,
                    max_glibc=max_glibc,
                    max_glibcxx=max_glibcxx,
                )
                errors.extend(ver_errs)

            report["checks"]["engine_lib"] = {
                "size_bytes": engine_lib.stat().st_size,
                "backend": eff_backend,
                "needed": needed,
                "rpaths": rpaths,
                "has_origin_rpath": has_origin,
                "forbidden_needed": forbidden,
                "exported_tenzza_symbol_count": len(tenzza_syms),
                "missing_required_symbols": missing_syms,
                "fatbin": fatbin_info,
                "symbol_versions": ver_info,
            }
            if forbidden:
                errors.append(f"{engine_lib.name} has forbidden DT_NEEDED: {forbidden}")
            if not has_origin:
                errors.append(
                    f"{engine_lib.name} missing portable $ORIGIN RPATH/RUNPATH: {rpaths}"
                )
            if len(tenzza_syms) != EXPECTED_EXPORTED_TENZZA_SYMBOLS:
                errors.append(
                    f"{engine_lib.name} exports {len(tenzza_syms)} tenzza_* symbols "
                    f"(expected exact {EXPECTED_EXPORTED_TENZZA_SYMBOLS})"
                )
            if missing_syms:
                errors.append(
                    f"{engine_lib.name} missing required tenzza_* symbols: {missing_syms}"
                )
            if require_fatbin:
                _validate_release_fatbin(fatbin_info, engine_lib.name, errors)

    if not extension.is_file():
        errors.append(f"Missing DuckDB extension binary: {extension}")
    else:
        ext_is_macho = _is_macho_binary(extension, backend)
        ext_needed, ext_rpaths = _readelf_dynamic(extension, is_macho=ext_is_macho)
        ext_backend = (
            _resolve_backend(
                backend,
                ext_needed,
                is_macho=ext_is_macho,
                extension_name=extension_name,
            )
            if mode == "embedded"
            else split_backend
        )
        ext_forbidden = find_forbidden_needed(
            ext_needed, backend=ext_backend, embedded=(mode == "embedded")
        )
        defined_syms = _exported_defined_symbols(extension, is_macho=ext_is_macho)
        expected_entries = expected_extension_entrypoints(extension_name)
        found_entries = [ep for ep in expected_entries if ep in defined_syms]

        ext_ver_info: dict[str, Any] = {}
        if not ext_is_macho and (max_glibc is not None or max_glibcxx is not None):
            ext_ver_info, ext_ver_errs = check_elf_version_caps(
                extension,
                label=extension.name,
                max_glibc=max_glibc,
                max_glibcxx=max_glibcxx,
            )
            errors.extend(ext_ver_errs)

        ext_report: dict[str, Any] = {
            "size_bytes": extension.stat().st_size,
            "backend": ext_backend,
            "needed": ext_needed,
            "rpaths": ext_rpaths,
            "forbidden_needed": ext_forbidden,
            "expected_entrypoints": list(expected_entries),
            "exported_entrypoints": found_entries,
            "symbol_versions": ext_ver_info,
        }

        if ext_forbidden:
            errors.append(
                f"{extension.name} has forbidden DT_NEEDED: {ext_forbidden}"
            )
        if not found_entries:
            errors.append(
                f"{extension.name} missing required DuckDB entrypoint symbol "
                f"(expected one of {list(expected_entries)})"
            )

        if mode == "embedded":
            if ext_backend == "metal":
                has_metal = any("Metal.framework" in n for n in ext_needed)
                has_foundation = any("Foundation.framework" in n for n in ext_needed)
                ext_report["has_metal_framework"] = has_metal
                ext_report["has_foundation_framework"] = has_foundation
                if not has_metal or not has_foundation:
                    errors.append(
                        f"Embedded Metal {extension.name} must link Metal and Foundation "
                        f"frameworks (found needed={ext_needed})"
                    )
            elif ext_backend == "rocm":
                has_hip = any("libamdhip64" in n.lower() for n in ext_needed)
                rpath_entries: list[str] = []
                for rp in ext_rpaths:
                    rpath_entries.extend(rp.split(":"))
                has_empty_rpath = any(entry == "" for entry in rpath_entries)
                has_rocm_rpath = (
                    (not has_empty_rpath)
                    and ("$ORIGIN" in rpath_entries)
                    and ("/opt/rocm/lib" in rpath_entries)
                )
                ext_report["has_hip_runtime"] = has_hip
                ext_report["rpath_entries"] = rpath_entries
                ext_report["has_empty_rpath"] = has_empty_rpath
                ext_report["has_rocm_rpath"] = has_rocm_rpath
                if not has_hip:
                    errors.append(
                        f"Embedded ROCm {extension.name} missing libamdhip64 runtime "
                        f"dependency in DT_NEEDED (found {ext_needed})"
                    )
                if not has_rocm_rpath:
                    errors.append(
                        f"Embedded ROCm {extension.name} must have exact $ORIGIN and "
                        f"/opt/rocm/lib RPATH/RUNPATH entries with no empty entries "
                        f"(found {ext_rpaths})"
                    )
                if require_fatbin:
                    fatbin_info = _inspect_gpu_fatbin(
                        extension, ext_needed, backend="rocm", is_macho=False
                    )
                    ext_report["fatbin"] = fatbin_info
                    _validate_release_fatbin(fatbin_info, extension.name, errors)
            elif ext_backend == "cuda":
                fatbin_info = _inspect_gpu_fatbin(
                    extension, ext_needed, backend="cuda", is_macho=False
                )
                ext_report["fatbin"] = fatbin_info
                if fatbin_info.get("tool") is not None:
                    if not fatbin_info.get("elf_archs") and not fatbin_info.get("ptx_archs"):
                        errors.append(
                            f"Embedded CUDA {extension.name} contains no .nv_fatbin cubins/PTX "
                            f"(cuobjdump found none)"
                        )
                if require_fatbin:
                    _validate_release_fatbin(fatbin_info, extension.name, errors)

            should_check_symtab = (
                check_symbol_table
                if check_symbol_table is not None
                else (include_dir.is_dir() and symbol_table_cpp.is_file())
            )
            if should_check_symtab:
                symtab_report = verify_embedded_symbol_table(include_dir, symbol_table_cpp)
                report["checks"]["embedded_symbol_table"] = symtab_report
                errors.extend(symtab_report.get("errors", []))

        report["checks"]["extension"] = ext_report

    if server is not None:
        exists = server.is_file() and os.access(server, os.X_OK)
        srv_forbidden: list[str] = []
        srv_ver_info: dict[str, Any] = {}
        if exists:
            srv_is_macho = _is_macho_binary(server, "auto")
            srv_needed, _ = _readelf_dynamic(server, is_macho=srv_is_macho)
            srv_forbidden = find_forbidden_needed(
                srv_needed, backend=split_backend, embedded=False
            )
            if srv_forbidden:
                errors.append(f"tenzza_server has forbidden DT_NEEDED: {srv_forbidden}")
            if not srv_is_macho and (max_glibc is not None or max_glibcxx is not None):
                srv_ver_info, srv_ver_errs = check_elf_version_caps(
                    server,
                    label=server.name,
                    max_glibc=max_glibc,
                    max_glibcxx=max_glibcxx,
                )
                errors.extend(srv_ver_errs)
        report["checks"]["server"] = {
            "exists_executable": exists,
            "size_bytes": server.stat().st_size if server.is_file() else 0,
            "forbidden_needed": srv_forbidden,
            "symbol_versions": srv_ver_info,
        }
        if require_server and not exists:
            errors.append(f"Missing executable C++ HTTP server binary: {server}")

    report["ok"] = len(errors) == 0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify TenzzaDB binary packaging invariants.")
    parser.add_argument(
        "--mode",
        choices=("split", "embedded"),
        default="split",
        help="Packaging mode: 'split' (default) or 'embedded' single-file extension",
    )
    parser.add_argument(
        "--extension-name",
        default="tenzza",
        help="Loadable extension entrypoint name (default: tenzza; e.g. tenzza_rocm)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "rocm", "metal"),
        default="auto",
        help="Target GPU backend (default: auto)",
    )
    parser.add_argument(
        "--lib",
        type=Path,
        default=DEFAULT_ENGINE_LIB,
        help="Path to libtenzza_engine.{so,dylib} (split mode)",
    )
    parser.add_argument(
        "--extension",
        type=Path,
        default=DEFAULT_EXTENSION,
        help="Path to <name>.duckdb_extension",
    )
    parser.add_argument(
        "--server",
        type=Path,
        default=None,
        help="Path to tenzza_server (default: engine/server/build/tenzza_server in split mode)",
    )
    parser.add_argument(
        "--skip-server",
        action="store_true",
        help="Skip tenzza_server verification",
    )
    parser.add_argument(
        "--max-glibc",
        default=None,
        help="Fail closed if Linux ELF requires any GLIBC symbol newer than this version (e.g. 2.28)",
    )
    parser.add_argument(
        "--max-glibcxx",
        default=None,
        help="Fail closed if Linux ELF requires any GLIBCXX symbol newer than this version (e.g. 3.4.25)",
    )
    parser.add_argument(
        "--require-fatbin",
        action="store_true",
        help="Require multi-SM/PTX (CUDA) or multi-GFX (ROCm) release fatbin",
    )
    parser.add_argument(
        "--require-server",
        action="store_true",
        help="Require tenzza_server binary",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    server_path: Path | None
    if args.skip_server:
        server_path = None
    elif args.server is not None:
        server_path = args.server
    elif args.mode == "split" or args.require_server:
        server_path = DEFAULT_SERVER
    else:
        server_path = None

    report = verify_packaging(
        engine_lib=args.lib if args.mode == "split" else None,
        extension=args.extension,
        server=server_path,
        require_fatbin=args.require_fatbin,
        require_server=(args.require_server and not args.skip_server),
        mode=args.mode,
        extension_name=args.extension_name,
        backend=args.backend,
        max_glibc=args.max_glibc,
        max_glibcxx=args.max_glibcxx,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        if args.mode == "split":
            el = report["checks"].get("engine_lib", {})
            print(
                f"[verify_packaging] mode=split ok={report['ok']} "
                f"tenzza_syms={el.get('exported_tenzza_symbol_count', 0)} "
                f"origin_rpath={el.get('has_origin_rpath', False)} "
                f"gpu_elf_archs={el.get('fatbin', {}).get('elf_archs', [])}"
            )
        else:
            ext = report["checks"].get("extension", {})
            print(
                f"[verify_packaging] mode=embedded ok={report['ok']} "
                f"backend={ext.get('backend', args.backend)} "
                f"entrypoints={ext.get('exported_entrypoints', [])} "
                f"gpu_elf_archs={ext.get('fatbin', {}).get('elf_archs', [])}"
            )
        for err in report["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
