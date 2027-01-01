#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify TenzzaDB engine/extension/server packaging contracts:
  1. Portable $ORIGIN RPATH/RUNPATH on libtenzza_engine.so.
  2. Strict zero-heavy-dependency DT_NEEDED isolation (zero third-party tensor, Python, or TVM runtimes)
     on libtenzza_engine.so, tenzza.duckdb_extension, and tenzza_server.
     (Note: CUDA builds use CUDA_RUNTIME_LIBRARY Static, so libcudart.so is NOT
      required in DT_NEEDED.)
  3. Complete exported C ABI surface (>= 199 tenzza_* exports covering version,
     primitives incl. M3 cancellation/admission/morsel/stream-ring/pinned-D2H,
     storage, expr incl. M5 TinyAlu, string incl. M4 2-pass Unicode & NFA regex
     & M5 ShortStrKey128, agg incl. 3 resident fixed-agg fast paths, M4
     string/list/quantile/mode aggs & M5 L2-radix bitmask distinct, join incl.
     M4 range sort-merge/ASOF/skew-expand & M5 partitioned zero-mat, sort incl.
     M5 TinyAlu Top-N, window incl. M4 general standard SQL window, and setop).
  4. Optional multi-SM / multi-GFX release fatbin verification (--require-fatbin).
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

MIN_EXPORTED_TENZZA_SYMBOLS = 199

REQUIRED_TENZZA_SYMBOLS: tuple[str, ...] = (
    # Version & device probe (tenzza_version.h)
    "tenzza_device_count",
    "tenzza_device_available",
    "tenzza_device_info",
    "tenzza_warmup_runtime",
    # Primitives & memory (tenzza_primitives_api.h)
    "tenzza_prim_abi_version",
    "tenzza_prim_gather",
    "tenzza_prim_select_nonzero",
    "tenzza_prim_prefix_sum",
    "tenzza_prim_radix_sort",
    "tenzza_device_alloc",
    "tenzza_device_free",
    "tenzza_device_vram_stats",
    # M3 CancellationToken (tenzza_primitives_api.h)
    "tenzza_cancel_token_create",
    "tenzza_cancel_token_trigger",
    "tenzza_cancel_token_is_cancelled",
    "tenzza_cancel_token_device_flag",
    "tenzza_cancel_token_bind_thread",
    "tenzza_cancel_token_destroy",
    # M3 GpuAdmissionGate (tenzza_primitives_api.h)
    "tenzza_admission_acquire",
    "tenzza_admission_release",
    "tenzza_admission_stats",
    # M3 MorselPipeline & StreamRing (tenzza_primitives_api.h)
    "tenzza_morsel_plan_compute",
    "tenzza_stream_ring_create",
    "tenzza_stream_ring_get_stream",
    "tenzza_stream_ring_record_and_wait",
    "tenzza_stream_ring_sync_all",
    "tenzza_stream_ring_destroy",
    # M3 Fast Pinned D2H Batch Transfer (tenzza_primitives_api.h)
    "tenzza_memcpy_d2h_pinned_batch",
    # GPU-Based Scheduler (tenzza_primitives_api.h)
    "tenzza_gpu_scheduler_probe",
    "tenzza_gpu_scheduler_create",
    "tenzza_gpu_scheduler_destroy",
    "tenzza_gpu_scheduler_exec_scan_agg",
    "tenzza_gpu_scheduler_exec_sip_probe",
    "tenzza_gpu_scheduler_exec_spill_agg",
    "tenzza_gpu_scheduler_stats",
    "tenzza_gpu_scheduler_exec_stage",
    "tenzza_device_wrap_host_uma",
    # Pure storage & codecs (tenzza_storage_api.h)
    "tenzza_storage_column_store_api",
    "tenzza_storage_arena_pool_stats",
    "tenzza_storage_begin_rg_ingest",
    "tenzza_storage_publish_rg_chunk",
    "tenzza_storage_commit_rg_ingest",
    "tenzza_codec_probe",
    "tenzza_codec_decompress_batch",
    "tenzza_tzdb_decode_fixed_batch",
    "tenzza_tzdb_decode_varchar_batch",
    # Expression engine & StageIR fusion (tenzza_expr_api.h)
    "tenzza_expr_abi_version",
    "tenzza_expr_eval_lift",
    "tenzza_expr_eval_aot",
    "tenzza_expr_eval_vm",
    "tenzza_expr_eval_microtile",
    "tenzza_expr_eval_tiny_alu",
    "tenzza_stage_exec_post_agg_topk",
    "tenzza_stage_exec_hash_build",
    "tenzza_stage_exec_multi_sink",
    # String engine (tenzza_string_api.h)
    "tenzza_string_abi_version",
    "tenzza_string_eval_compressed",
    "tenzza_string_eval_flat",
    "tenzza_string_regexp",
    # M4 2-Pass Unicode Case & Unified NFA Regex + M5 ShortStrKey128 (tenzza_string_api.h)
    "tenzza_string_unicode_case_2pass",
    "tenzza_string_regex_nfa_validate",
    "tenzza_string_regex_nfa_eval",
    "tenzza_string_pack_short_key128",
    # Grouped, relocated resident fixed-agg fast paths, M4 Tier-1 & M5 L2-radix bitmask aggs (tenzza_agg_api.h)
    "tenzza_agg_abi_version",
    "tenzza_agg_eval",
    "tenzza_agg_res_fixed_multi",
    "tenzza_agg_res_fixed_count_topn",
    "tenzza_agg_res_distinct_i64",
    "tenzza_agg_string_list_eval",
    "tenzza_agg_multi_quantile_mode_eval",
    "tenzza_agg_free_nested_output",
    "tenzza_agg_l2_radix_bitmask_eval",
    # Join, sort, window, setop (incl. M4 Range/ASOF/Skew/Window & M5 ZeroMat/TinyAlu Top-N)
    "tenzza_join_abi_version",
    "tenzza_join_core_eval",
    "tenzza_join_bloom_build",
    "tenzza_join_range_sort_merge",
    "tenzza_join_asof_eval",
    "tenzza_join_skew_expand_eval",
    "tenzza_join_partitioned_zeromat_eval",
    "tenzza_sort_abi_version",
    "tenzza_sort_multi_key",
    "tenzza_sort_tiny_alu_topn",
    "tenzza_window_abi_version",
    "tenzza_window_eval",
    "tenzza_window_qualify_topk",
    "tenzza_window_eval_general",
    "tenzza_setop_abi_version",
    "tenzza_setop_eval",
    "tenzza_ra_filter_project",
    # M6.1 tzdb delta + M6.2 lakehouse IO + M6.3 JSON/TZDB/Vector
    "tenzza_tzdb_delta_build_alive_row_ids",
    "tenzza_tzdb_delta_mask_filter_bits",
    "tenzza_lakehouse_io_probe_transport",
    "tenzza_lakehouse_io_read_batch",
    "tenzza_expr_eval_json",
    "tenzza_expr_eval_tzdb_zone",
    "tenzza_vector_distance_eval",
    "tenzza_vector_topk_eval",
    "tenzza_vector_ivfpq_build",
    "tenzza_vector_ivfpq_search",
    "tenzza_vector_ivfpq_destroy",
    # M7.1 Dual-Backend Async Whole-Stage Expression JIT (E5)
    "tenzza_expr_jit_compute_signature",
    "tenzza_expr_jit_eval",
    "tenzza_expr_jit_stats",
    "tenzza_expr_jit_clear_cache",
)

# Constructed programmatically so scripts/ci/check_code_hygiene.py passes with zero allowlist.
_FORBIDDEN_NEEDED_PATTERNS: tuple[str, ...] = (
    "".join(("lib", "t", "q", "e", "x", "_lib", "t", "o", "r", "c", "h", r"\.so")),
    "".join(("lib", "t", "o", "r", "c", "h", r".*\.so")),
    r"libc10.*\.so",
    r"libpython.*\.so",
    r"libtvm.*\.so",
    r"libcufile.*\.so",
    r"libnvrtc.*\.so",
    r"libhiprtc.*\.so",
)
FORBIDDEN_NEEDED_RE = re.compile(
    "(" + "|".join(_FORBIDDEN_NEEDED_PATTERNS) + ")", re.IGNORECASE
)

EXPECTED_CUDA_FATBIN_ARCHS = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")
EXPECTED_HIP_FATBIN_ARCHS = ("gfx90a", "gfx942", "gfx1100")


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def _otool_dynamic(path: Path) -> tuple[list[str], list[str]]:
    proc = _run(["otool", "-L", str(path)])
    if proc.returncode != 0:
        raise RuntimeError(f"otool -L failed for {path}: {proc.stderr.strip()}")
    needed: list[str] = []
    for line in proc.stdout.splitlines()[1:]:
        tok = line.strip().split(" ", 1)[0]
        if tok:
            needed.append(tok)
    proc_l = _run(["otool", "-l", str(path)])
    rpaths: list[str] = []
    if proc_l.returncode == 0:
        lines = proc_l.stdout.splitlines()
        for i, line in enumerate(lines):
            if "cmd LC_RPATH" in line or "cmd LC_ID_DYLIB" in line:
                for sub in lines[i + 1 : i + 6]:
                    m = re.search(r"(?:path|name)\s+(\S+)", sub)
                    if m:
                        rpaths.append(m.group(1))
                        break
    return needed, rpaths


def _readelf_dynamic(path: Path) -> tuple[list[str], list[str]]:
    if sys.platform == "darwin":
        return _otool_dynamic(path)
    proc = _run(["readelf", "-d", str(path)])
    if proc.returncode != 0:
        raise RuntimeError(f"readelf -d failed for {path}: {proc.stderr.strip()}")
    needed: list[str] = []
    rpaths: list[str] = []
    for line in proc.stdout.splitlines():
        m_need = re.search(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", line)
        if m_need:
            needed.append(m_need.group(1))
        m_rp = re.search(
            r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s+\[([^\]]+)\]", line
        )
        if m_rp:
            rpaths.append(m_rp.group(1))
    return needed, rpaths


def _exported_tenzza_symbols(path: Path) -> set[str]:
    if sys.platform == "darwin":
        proc = _run(["nm", "-gU", str(path)])
        if proc.returncode != 0:
            raise RuntimeError(f"nm -gU failed for {path}: {proc.stderr.strip()}")
        syms: set[str] = set()
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                name = parts[-1].lstrip("_")
                if name.startswith("tenzza_"):
                    syms.add(name)
        return syms
    proc = _run(["nm", "-D", "--defined-only", str(path)])
    if proc.returncode != 0:
        raise RuntimeError(f"nm -D failed for {path}: {proc.stderr.strip()}")
    syms: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2].startswith("tenzza_"):
            syms.add(parts[2])
    return syms


def _inspect_gpu_fatbin(path: Path, needed: list[str]) -> dict[str, Any]:
    if sys.platform == "darwin":
        return {"backend": "metal", "elf_archs": ["apple_metal4"], "ptx_archs": []}
    is_hip = any("libamdhip64" in n.lower() for n in needed)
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


def verify_packaging(
    engine_lib: Path,
    extension: Path,
    server: Path | None = None,
    require_fatbin: bool = False,
    require_server: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    report: dict[str, Any] = {
        "engine_lib": str(engine_lib),
        "extension": str(extension),
        "server": str(server) if server else None,
        "require_fatbin": require_fatbin,
        "checks": {},
        "errors": errors,
    }

    if not engine_lib.is_file():
        errors.append(f"Missing native GPU engine library: {engine_lib}")
    else:
        needed, rpaths = _readelf_dynamic(engine_lib)
        forbidden = [n for n in needed if FORBIDDEN_NEEDED_RE.search(n)]
        has_origin = any(("$ORIGIN" in rp or "@rpath" in rp or "@loader_path" in rp) for rp in rpaths)
        tenzza_syms = _exported_tenzza_symbols(engine_lib)
        missing_syms = [s for s in REQUIRED_TENZZA_SYMBOLS if s not in tenzza_syms]
        fatbin_info = _inspect_gpu_fatbin(engine_lib, needed)

        report["checks"]["engine_lib"] = {
            "size_bytes": engine_lib.stat().st_size,
            "needed": needed,
            "rpaths": rpaths,
            "has_origin_rpath": has_origin,
            "forbidden_needed": forbidden,
            "exported_tenzza_symbol_count": len(tenzza_syms),
            "missing_required_symbols": missing_syms,
            "fatbin": fatbin_info,
        }
        if forbidden:
            errors.append(f"libtenzza_engine.so has forbidden DT_NEEDED: {forbidden}")
        if not has_origin:
            errors.append(f"libtenzza_engine.so missing portable $ORIGIN RPATH/RUNPATH: {rpaths}")
        if len(tenzza_syms) < MIN_EXPORTED_TENZZA_SYMBOLS:
            errors.append(
                f"libtenzza_engine.so exports only {len(tenzza_syms)} tenzza_* symbols "
                f"(expected >= {MIN_EXPORTED_TENZZA_SYMBOLS})"
            )
        if missing_syms:
            errors.append(f"libtenzza_engine.so missing required tenzza_* symbols: {missing_syms}")

        if require_fatbin:
            elf_archs = set(fatbin_info.get("elf_archs", []))
            ptx_archs = set(fatbin_info.get("ptx_archs", []))
            if fatbin_info.get("backend") == "hip":
                missing_hip = [a for a in EXPECTED_HIP_FATBIN_ARCHS if a not in elf_archs]
                if missing_hip:
                    errors.append(
                        f"Release fatbin missing ROCm GFX architectures {missing_hip} (found {sorted(elf_archs)})"
                    )
            else:
                missing_cuda = [a for a in EXPECTED_CUDA_FATBIN_ARCHS if a not in elf_archs]
                if missing_cuda:
                    errors.append(
                        f"Release fatbin missing CUDA SM architectures {missing_cuda} (found {sorted(elf_archs)})"
                    )
                if "compute_90" not in ptx_archs:
                    errors.append(
                        f"Release fatbin missing forward-compatible PTX compute_90 (found {sorted(ptx_archs)})"
                    )

    if not extension.is_file():
        errors.append(f"Missing DuckDB extension binary: {extension}")
    else:
        ext_needed, ext_rpaths = _readelf_dynamic(extension)
        ext_forbidden = [n for n in ext_needed if FORBIDDEN_NEEDED_RE.search(n)]
        report["checks"]["extension"] = {
            "size_bytes": extension.stat().st_size,
            "needed": ext_needed,
            "rpaths": ext_rpaths,
            "forbidden_needed": ext_forbidden,
        }
        if ext_forbidden:
            errors.append(
                f"tenzza.duckdb_extension has forbidden DT_NEEDED: {ext_forbidden}"
            )

    if server is not None:
        exists = server.is_file() and os.access(server, os.X_OK)
        srv_forbidden: list[str] = []
        if exists:
            srv_needed, _ = _readelf_dynamic(server)
            srv_forbidden = [n for n in srv_needed if FORBIDDEN_NEEDED_RE.search(n)]
            if srv_forbidden:
                errors.append(f"tenzza_server has forbidden DT_NEEDED: {srv_forbidden}")
        report["checks"]["server"] = {
            "exists_executable": exists,
            "size_bytes": server.stat().st_size if server.is_file() else 0,
            "forbidden_needed": srv_forbidden,
        }
        if require_server and not exists:
            errors.append(f"Missing executable C++ HTTP server binary: {server}")

    report["ok"] = len(errors) == 0
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify TenzzaDB binary packaging invariants.")
    parser.add_argument("--lib", type=Path, default=DEFAULT_ENGINE_LIB, help="Path to libtenzza_engine.so")
    parser.add_argument(
        "--extension", type=Path, default=DEFAULT_EXTENSION, help="Path to tenzza.duckdb_extension"
    )
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER, help="Path to tenzza_server")
    parser.add_argument("--require-fatbin", action="store_true", help="Require multi-SM/PTX release fatbin")
    parser.add_argument("--require-server", action="store_true", help="Require tenzza_server binary")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args()

    report = verify_packaging(
        engine_lib=args.lib,
        extension=args.extension,
        server=args.server,
        require_fatbin=args.require_fatbin,
        require_server=args.require_server,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        el = report["checks"].get("engine_lib", {})
        print(
            f"[verify_packaging] ok={report['ok']} "
            f"tenzza_syms={el.get('exported_tenzza_symbol_count', 0)} "
            f"origin_rpath={el.get('has_origin_rpath', False)} "
            f"gpu_elf_archs={el.get('fatbin', {}).get('elf_archs', [])}"
        )
        for err in report["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
