# SPDX-License-Identifier: Apache-2.0
"""Self-prewarmed StageIR read-only seed cache tests (Slice J4).

Verifies:
1. Standalone tenzza_jit_prewarm executable has ZERO libnvrtc/libhiprtc/cudart/cuda/hip
   in DT_NEEDED (pure dlopen-only RTC loading).
2. tenzza_jit_prewarm --dry-run validates & emits >= 25 general StageIR skeletons covering
   EXPR_PROJECT, FILTER_BITMASK, AGG_UNGROUPED, AGG_GROUPED, and TOPN_BLOCK.
3. Offline prewarm into a fresh temp seed dir emits >= 25 valid TZJC v1 .bin files.
4. Cold isolated subprocesses with EMPTY user TENZZA_JIT_DISK_CACHE_DIR and explicit
   TENZZA_JIT_SEED_DIR hit prewarmed seed binaries (0 ms compile, compile_succeeded == 0,
   bit-exact parity against NumPy / DuckDB 1.3.0 oracle) across C ABI & real SQL queries.
5. Strict B5 isolation rules:
   - Default $HOME/.cache/tenzza/jit_seed auto-discovery hits seed when no overrides set.
   - Explicit TENZZA_JIT_DISK_CACHE_DIR (without TENZZA_JIT_SEED_DIR) disables default seed.
   - TENZZA_JIT_SEED_CACHE=0 disables seed hits.
   - TENZZA_JIT_DISK_CACHE=0 disables both user disk and seed cache.
   - tenzza_expr_jit_clear_cache() never modifies/deletes the seed dir and preserves the
     B5 MISS_ENQUEUED cold-miss contract.
6. Corrupting 1 byte in a seed .bin (payload or header) is cleanly rejected via FNV-1a
   checksum without crashing, falling back to clean compilation & exact output.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PREWARM_BIN = REPO_ROOT / "engine" / "build" / "tenzza_jit_prewarm"
ENGINE_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine.so"
EXTENSION_BIN = (
    REPO_ROOT / "extension" / "build" / "release" / "extension" / "tenzza" / "tenzza.duckdb_extension"
)


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    try:
        from tenzza._probe import detect_gpu_device, find_engine_library

        if find_engine_library() is None:
            return None
        return detect_gpu_device()
    except Exception:
        return None


_GPU_DEVICE = _detect_gpu_device()
_REQUIRES_GPU = pytest.mark.skipif(
    _GPU_DEVICE is None or not PREWARM_BIN.is_file() or not ENGINE_LIB.is_file(),
    reason="StageIR seed cache GPU tests require built tenzza_jit_prewarm, libtenzza_engine.so, and GPU",
)


def _subproc_env(extra: dict[str, str | None]) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{REPO_ROOT}"
    env["TENZZA_PROJECT_ROOT"] = str(REPO_ROOT)
    env["TENZZA_ENGINE_LIBRARY"] = str(ENGINE_LIB)
    if EXTENSION_BIN.is_file():
        env["TENZZA_EXTENSION_PATH"] = str(EXTENSION_BIN)
    for k in (
        "TENZZA_JIT_DISK_CACHE",
        "TENZZA_JIT_SEED_CACHE",
        "TENZZA_JIT_DISK_CACHE_DIR",
        "TENZZA_JIT_SEED_DIR",
        "TENZZA_JIT_DISK_CACHE_CLEAR",
        "TENZZA_JIT_SYNC_COMPILE",
        "TENZZA_E5_SYNC_COMPILE",
        "TENZZA_JIT_SYNC",
        "TENZZA_FORCE_VARIANT",
        "TENZZA_DISABLE_SPECIALIZATIONS",
    ):
        env.pop(k, None)
    for k, v in extra.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


def _run_py_subproc(code: str, extra_env: dict[str, str | None], timeout: int = 120) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_subproc_env(extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Subprocess produced no output.\nSTDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def _snapshot_tree(root: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            snap[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


def _prewarm_into(seed_dir: Path) -> list[Path]:
    proc = subprocess.run(
        [str(PREWARM_BIN), "--arch", "auto", "--out-dir", str(seed_dir), "--jobs", "4"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"tenzza_jit_prewarm failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    bins = sorted(seed_dir.rglob("*.bin"))
    assert len(bins) >= 25, f"Expected >= 25 prewarmed .bin files, found {len(bins)}"
    return bins


def test_prewarm_binary_zero_rtc_dt_needed() -> None:
    if not PREWARM_BIN.is_file():
        pytest.skip(f"Missing {PREWARM_BIN}; build engine first")
    assert os.access(PREWARM_BIN, os.X_OK), f"{PREWARM_BIN} is not executable"
    out = subprocess.check_output(["readelf", "-d", str(PREWARM_BIN)], text=True)
    needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)
    assert needed, f"No DT_NEEDED entries parsed from readelf -d:\n{out}"
    forbidden = [
        lib
        for lib in needed
        if re.search(r"nvrtc|hiprtc|cudart|libcuda\.so|amdhip64", lib, re.IGNORECASE)
    ]
    assert not forbidden, (
        f"tenzza_jit_prewarm must NOT link RTC/GPU runtime libraries in DT_NEEDED; "
        f"found forbidden={forbidden} in needed={needed}"
    )


def test_prewarm_dry_run_validates_catalog() -> None:
    if not PREWARM_BIN.is_file():
        pytest.skip(f"Missing {PREWARM_BIN}; build engine first")
    proc = subprocess.run(
        [str(PREWARM_BIN), "--dry-run", "--verbose"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    hashes = re.findall(r"ir_hash=([a-z0-9_]+)", proc.stdout)
    assert len(hashes) >= 25, f"Expected >= 25 skeletons in catalog, got {len(hashes)}"
    assert len(hashes) == len(set(hashes)), "Catalog produced duplicate ir_hash entries"
    prefixes = {h.split("_", 1)[0] + "_" for h in hashes}
    for required in ("e5expr_", "e5filt_", "e5agg_", "e5topn_"):
        assert required in prefixes, f"Catalog missing StageKind prefix {required} (got {prefixes})"


@_REQUIRES_GPU
def test_prewarm_emits_valid_seed_binaries(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed"
    bins = _prewarm_into(seed_dir)
    prefixes = set()
    for b in bins:
        data = b.read_bytes()
        assert len(data) > 48, f"Seed file too small: {b}"
        assert data[:4] == b"TZJC", f"Bad magic in {b}: {data[:4]!r}"
        ver, arch_len, kname_len = struct.unpack_from("<III", data, 4)
        payload_size = struct.unpack_from("<Q", data, 16)[0]
        assert ver == 1, f"Unexpected format version {ver} in {b}"
        assert arch_len > 0 and kname_len > 0 and payload_size > 0
        assert len(data) == 48 + arch_len + kname_len + payload_size
        prefixes.add(b.name.split("_", 1)[0] + "_")
    for required in ("e5expr_", "e5filt_", "e5agg_", "e5topn_"):
        assert required in prefixes, f"Seed binaries missing {required} prefix (got {prefixes})"


_C_ABI_SEED_HIT_SCRIPT = r"""
import ctypes as ct
import json
import os
from pathlib import Path
import numpy as np
from tests.c_abi import test_expr_e3_e4_c_api as vm

lib = ct.CDLL(os.environ["TENZZA_ENGINE_LIBRARY"])

class TenzzaExprJitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]

class TenzzaTableDesc(ct.Structure):
    _fields_ = [
        ("num_cols", ct.c_uint32),
        ("_pad", ct.c_uint32),
        ("row_count", ct.c_uint64),
        ("cols", ct.POINTER(vm.TenzzaColumnView)),
    ]

class TenzzaAggKeySpec(ct.Structure):
    _fields_ = [
        ("col_idx", ct.c_uint32),
        ("is_expr", ct.c_uint8),
        ("collation_is_non_binary", ct.c_uint8),
        ("seg_has_null", ct.c_uint8),
        ("_pad", ct.c_uint8),
        ("expr_program_or_null", ct.POINTER(vm.TenzzaExprProgramDesc)),
        ("d_rle_run_lengths_or_null", ct.c_void_p),
        ("rle_num_runs", ct.c_uint64),
    ]

class TenzzaAggSpec(ct.Structure):
    _fields_ = [
        ("agg_op", ct.c_int32),
        ("value_col_idx", ct.c_uint32),
        ("distinct_tier_hint", ct.c_int32),
        ("collation_is_non_binary", ct.c_uint8),
        ("has_filter_mask", ct.c_uint8),
        ("has_expr_input", ct.c_uint8),
        ("val_transform", ct.c_uint8),
        ("d_filter_bitmask_or_null", ct.c_void_p),
        ("expr_input_or_null", ct.POINTER(vm.TenzzaExprProgramDesc)),
    ]

class TenzzaAggPlanDesc(ct.Structure):
    _fields_ = [
        ("variant_hint", ct.c_int32),
        ("num_keys", ct.c_uint32),
        ("num_aggs", ct.c_uint32),
        ("order_by_agg_idx", ct.c_uint32),
        ("order_desc", ct.c_uint8),
        ("has_limit", ct.c_uint8),
        ("_pad", ct.c_uint8 * 2),
        ("limit_k", ct.c_uint64),
        ("offset_m", ct.c_uint64),
        ("ndv_hint", ct.c_uint64),
        ("vram_budget_bytes", ct.c_uint64),
        ("partition_bits", ct.c_uint32),
        ("tile_rows", ct.c_uint32),
        ("keys", ct.POINTER(TenzzaAggKeySpec)),
        ("aggs", ct.POINTER(TenzzaAggSpec)),
        ("d_global_filter_bitmask_or_null", ct.c_void_p),
    ]

class TenzzaAggResultDesc(ct.Structure):
    _fields_ = [
        ("out_num_groups", ct.c_uint64),
        ("capacity_groups", ct.c_uint64),
        ("executed_variant", ct.c_int32),
        ("spill_triggered", ct.c_uint32),
        ("partitions_processed", ct.c_uint32),
        ("_pad", ct.c_uint32),
        ("peak_scratch_bytes", ct.c_uint64),
        ("d_rep_row_ids_out", ct.c_void_p),
        ("out_key_cols", ct.POINTER(vm.TenzzaColumnView)),
        ("out_agg_cols", ct.POINTER(vm.TenzzaColumnView)),
    ]

class TenzzaSortKeySpec(ct.Structure):
    _fields_ = [
        ("col_idx", ct.c_uint32),
        ("order_flags", ct.c_uint32),
        ("collation_is_non_binary", ct.c_uint8),
        ("use_exact_lex_dict", ct.c_uint8),
        ("_pad", ct.c_uint8 * 2),
    ]

class TenzzaSortPlanDesc(ct.Structure):
    _fields_ = [
        ("num_keys", ct.c_uint32),
        ("stable_tiebreak", ct.c_uint8),
        ("has_limit", ct.c_uint8),
        ("_pad", ct.c_uint8 * 2),
        ("limit_k", ct.c_uint64),
        ("offset_m", ct.c_uint64),
        ("keys", ct.POINTER(TenzzaSortKeySpec)),
    ]

lib.tenzza_expr_jit_eval.argtypes = [
    ct.POINTER(vm.TenzzaExprProgramDesc), ct.POINTER(vm.TenzzaColumnView), ct.c_uint32,
    ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.POINTER(vm.TenzzaColumnView), ct.c_int32,
]
lib.tenzza_expr_jit_eval.restype = ct.c_int32
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(TenzzaExprJitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
lib.tenzza_expr_eval_bitmask_sip.argtypes = [
    ct.POINTER(vm.TenzzaExprProgramDesc), ct.POINTER(vm.TenzzaColumnView), ct.c_uint32,
    ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p,
    ct.POINTER(ct.c_uint64), ct.c_int32,
]
lib.tenzza_expr_eval_bitmask_sip.restype = ct.c_int32
lib.tenzza_agg_eval.argtypes = [
    ct.POINTER(TenzzaTableDesc), ct.POINTER(TenzzaAggPlanDesc),
    ct.POINTER(TenzzaAggResultDesc), ct.c_int32,
]
lib.tenzza_agg_eval.restype = ct.c_int32
lib.tenzza_sort_tiny_alu_topn.argtypes = [
    ct.POINTER(TenzzaTableDesc), ct.POINTER(TenzzaSortPlanDesc),
    ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_int32,
]
lib.tenzza_sort_tiny_alu_topn.restype = ct.c_int32

def get_stats():
    st = TenzzaExprJitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(st)) == 0
    return {
        "cache_hits": st.cache_hits,
        "cache_misses": st.cache_misses,
        "async_enqueued": st.async_enqueued,
        "compile_succeeded": st.compile_succeeded,
        "compile_failed": st.compile_failed,
        "resident_modules": st.resident_modules,
        "total_compile_us": st.total_compile_us,
    }

gpu = vm.GpuRuntime(lib)
try:
    # 1. EXPR_PROJECT (nullable affine: x * 11 + 5, unchecked -> hits expr_i64_affine_unchecked_null)
    vals = np.arange(-2048, 2048, dtype=np.int64)
    valid = np.ones(len(vals), dtype=bool)
    valid[[0, 17, 63, 64, 1023, 4095]] = False
    src = vm._upload_fixed_col(gpu, vals, vm.TENZZA_DTYPE_I64, valid)
    dst_v, dst_d, dst_m = vm._alloc_fixed_dst(gpu, len(vals), vm.TENZZA_DTYPE_I64, 8)
    prog_aff = vm._build_program([
        vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 1, vm.TENZZA_DTYPE_I64, imm_i64=11),
        vm._instr(vm.TENZZA_EOP_MULTIPLY, 2, vm.TENZZA_DTYPE_I64, src0=0, src1=1),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 3, vm.TENZZA_DTYPE_I64, imm_i64=5),
        vm._instr(vm.TENZZA_EOP_ADD, 4, vm.TENZZA_DTYPE_I64, src0=2, src1=3),
    ], output_reg=4, output_dtype=vm.TENZZA_DTYPE_I64, num_inputs=1)
    rc_expr = lib.tenzza_expr_jit_eval(ct.byref(prog_aff), ct.byref(src), 1, None, 0, 0, ct.byref(dst_v), 0)
    assert rc_expr == 0, f"Expected HIT_EXECUTED (0) from seed, got {rc_expr}"
    got_vals = gpu.download(dst_d, len(vals), np.int64)
    got_mask = vm._unpack_valid_bits(gpu.download(dst_m, (len(vals) + 63) // 64, np.uint64), len(vals))
    assert np.array_equal(got_mask, valid)
    assert np.array_equal(got_vals[valid], (vals * 11 + 5)[valid])
    st1 = get_stats()

    # 2. FILTER_BITMASK (I32 range: col >= 10 AND col < 50 -> hits filt_flat_i32_ge_and_lt_nn)
    n_filt = 65536
    f_arr = (np.arange(n_filt, dtype=np.int32) % 100).astype(np.int32)
    f_col = vm._upload_fixed_col(gpu, f_arr, vm.TENZZA_DTYPE_I32, None)
    prog_filt = vm._build_program([
        vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I32, src0=0),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 1, vm.TENZZA_DTYPE_I32, imm_i64=10),
        vm._instr(vm.TENZZA_EOP_GREATER_THAN_OR_EQUAL, 2, vm.TENZZA_DTYPE_BOOL, src0=0, src1=1),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 3, vm.TENZZA_DTYPE_I32, imm_i64=50),
        vm._instr(vm.TENZZA_EOP_LESS_THAN, 4, vm.TENZZA_DTYPE_BOOL, src0=0, src1=3),
        vm._instr(vm.TENZZA_EOP_AND, 5, vm.TENZZA_DTYPE_BOOL, src0=2, src1=4),
    ], output_reg=5, output_dtype=vm.TENZZA_DTYPE_BOOL, num_inputs=1)
    n_words = (n_filt + 63) // 64
    d_bits = gpu.alloc(n_words * 8)
    pop = ct.c_uint64(0)
    rc_filt = lib.tenzza_expr_eval_bitmask_sip(
        ct.byref(prog_filt), ct.byref(f_col), 1, n_filt, None, None, 0, d_bits, ct.byref(pop), 0
    )
    assert rc_filt == 0
    exp_mask = (f_arr >= 10) & (f_arr < 50)
    assert pop.value == int(exp_mask.sum())
    got_fmask = vm._unpack_valid_bits(gpu.download(d_bits, n_words, np.uint64), n_filt)
    assert np.array_equal(got_fmask, exp_mask)
    st2 = get_stats()

    # 3. AGG_GROUPED (SMEM_HASH 1-key I64 COUNT(*) -> hits agg_g_smem_1k_i64_cnt_nn)
    n_agg = 2000000
    g_keys = np.tile(np.arange(16, dtype=np.int64), n_agg // 16)
    key_col = vm._upload_fixed_col(gpu, g_keys, vm.TENZZA_DTYPE_I64, None)
    tbl_agg = TenzzaTableDesc(num_cols=1, _pad=0, row_count=len(g_keys), cols=ct.pointer(key_col))
    kspec = TenzzaAggKeySpec(col_idx=0)
    aspec = TenzzaAggSpec(agg_op=0, value_col_idx=0)
    plan_agg = TenzzaAggPlanDesc(
        variant_hint=0, num_keys=1, num_aggs=1, ndv_hint=16,
        keys=ct.pointer(kspec), aggs=ct.pointer(aspec),
    )
    out_k, out_kd, _ = vm._alloc_fixed_dst(gpu, 64, vm.TENZZA_DTYPE_I64, 8)
    out_c, out_cd, _ = vm._alloc_fixed_dst(gpu, 64, vm.TENZZA_DTYPE_I64, 8)
    res_agg = TenzzaAggResultDesc(
        out_key_cols=ct.pointer(out_k), out_agg_cols=ct.pointer(out_c), capacity_groups=64
    )
    rc_agg = lib.tenzza_agg_eval(ct.byref(tbl_agg), ct.byref(plan_agg), ct.byref(res_agg), 0)
    assert rc_agg == 0
    ng = int(res_agg.out_num_groups)
    assert ng == 16
    rk = gpu.download(out_kd, ng, np.int64)
    rc = gpu.download(out_cd, ng, np.int64)
    assert dict(zip(rk.tolist(), rc.tolist())) == {k: n_agg // 16 for k in range(16)}
    st3 = get_stats()

    # 4. TOPN_BLOCK (1-key I64 DESC NULLS LAST LIMIT 10 -> hits topn_1k_i64_desc_k10_nn)
    n_topn = 16384
    t_vals = ((np.arange(n_topn, dtype=np.int64) * 2654435761) % 1000003).astype(np.int64)
    t_col = vm._upload_fixed_col(gpu, t_vals, vm.TENZZA_DTYPE_I64, None)
    tbl_topn = TenzzaTableDesc(num_cols=1, _pad=0, row_count=n_topn, cols=ct.pointer(t_col))
    sk = TenzzaSortKeySpec(col_idx=0, order_flags=1 | 2) # DESC | NULLS_LAST
    sp = TenzzaSortPlanDesc(num_keys=1, stable_tiebreak=1, has_limit=1, limit_k=10, offset_m=0, keys=ct.pointer(sk))
    d_rids = gpu.alloc(10 * 4)
    out_cnt = ct.c_uint64(0)
    rc_topn = lib.tenzza_sort_tiny_alu_topn(
        ct.byref(tbl_topn), ct.byref(sp), None, None, d_rids, ct.byref(out_cnt), 0
    )
    assert rc_topn == 0 and out_cnt.value == 10
    got_rids = gpu.download(d_rids, 10, np.uint32)
    exp_order = sorted(range(n_topn), key=lambda i: (-int(t_vals[i]), i))[:10]
    assert got_rids.tolist() == exp_order
    st4 = get_stats()

    print(json.dumps({"st1": st1, "st2": st2, "st3": st3, "st4": st4}))
finally:
    gpu.free_all()
"""


@_REQUIRES_GPU
def test_cold_seed_cache_hit_all_stage_kinds_c_abi(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed"
    user_dir = tmp_path / "empty_user_cache"
    user_dir.mkdir()
    _prewarm_into(seed_dir)

    out = _run_py_subproc(
        _C_ABI_SEED_HIT_SCRIPT,
        {
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_SEED_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(user_dir),
            "TENZZA_JIT_SEED_DIR": str(seed_dir),
            "TENZZA_E5_FUSED_AGG_MIN_ROWS": "1",
        },
    )
    # Every single one of the 4 StageKinds (EXPR_PROJECT, FILTER_BITMASK, AGG_GROUPED, TOPN_BLOCK)
    # MUST hit the prewarmed seed cache with ZERO compilation (0 ms compile, compile_succeeded == 0).
    assert out["st1"]["cache_hits"] == 1
    assert out["st2"]["cache_hits"] == 2
    assert out["st3"]["cache_hits"] == 3
    assert out["st4"]["cache_hits"] == 4
    assert out["st4"]["compile_succeeded"] == 0
    assert out["st4"]["async_enqueued"] == 0
    assert out["st4"]["total_compile_us"] == 0
    assert list(user_dir.rglob("*.bin")) == [], "Seed hits must not write to user disk cache"


_SQL_SEED_HIT_SCRIPT = r"""
import ctypes as ct
import json
import os
import duckdb
import tenzza

class TenzzaExprJitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]

db = os.environ["TEST_SEED_DB"]
con = duckdb.connect(db, config={"threads": "2"})
try:
    con.execute(
        "CREATE TABLE seed_sql_t AS "
        "SELECT i::BIGINT AS id, (i % 17)::INTEGER AS g1, "
        "(i % 100)::INTEGER AS a, ((i * 11) % 500)::BIGINT AS val "
        "FROM range(50000) tbl(i); CHECKPOINT;"
    )
    sql_queries = [
        "SELECT id FROM seed_sql_t WHERE a >= 10 AND a < 50 ORDER BY id",
        "SELECT id FROM seed_sql_t WHERE a = 42 ORDER BY id",
        "SELECT id FROM seed_sql_t WHERE a IN (1, 3, 7, 11) ORDER BY id",
        "SELECT COUNT(*) FROM seed_sql_t WHERE a > 20",
    ]
    oracles = [con.execute(q).fetchall() for q in sql_queries]
finally:
    con.close()

lib = ct.CDLL(os.environ["TENZZA_ENGINE_LIBRARY"])
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(TenzzaExprJitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32

tc = tenzza.connect(db, mode="gpu", device=os.environ["TEST_SEED_GPU"], read_only=True, require_native=True, cpu_threads=2)
try:
    per_q = []
    for q, exp in zip(sql_queries, oracles):
        sb = TenzzaExprJitStats()
        lib.tenzza_expr_jit_stats(ct.byref(sb))
        got = tc.execute(q).fetchall()
        assert got == exp, f"Oracle mismatch for {q}"
        sa = TenzzaExprJitStats()
        lib.tenzza_expr_jit_stats(ct.byref(sa))
        per_q.append((q, sa.cache_hits - sb.cache_hits, sa.cache_misses - sb.cache_misses, sa.compile_succeeded - sb.compile_succeeded))
    st = TenzzaExprJitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(st)) == 0
    print(json.dumps({
        "per_q": per_q,
        "cache_hits": st.cache_hits,
        "cache_misses": st.cache_misses,
        "compile_succeeded": st.compile_succeeded,
        "compile_failed": st.compile_failed,
        "total_compile_us": st.total_compile_us,
    }))
finally:
    tc.close()
"""


@_REQUIRES_GPU
def test_cold_seed_cache_hit_real_sql_queries(tmp_path: Path) -> None:
    if not EXTENSION_BIN.is_file():
        pytest.skip(f"Missing {EXTENSION_BIN}; build extension first")
    seed_dir = tmp_path / "seed"
    user_dir = tmp_path / "empty_user_cache"
    user_dir.mkdir()
    db_path = tmp_path / "seed_sql.duckdb"
    _prewarm_into(seed_dir)

    out = _run_py_subproc(
        _SQL_SEED_HIT_SCRIPT,
        {
            "TEST_SEED_DB": str(db_path),
            "TEST_SEED_GPU": _GPU_DEVICE or "cuda:0",
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_SEED_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(user_dir),
            "TENZZA_JIT_SEED_DIR": str(seed_dir),
            "TENZZA_E5_FUSED_AGG_MIN_ROWS": "1",
        },
    )
    assert len(out["per_q"]) == 4, f"Expected 4 SQL query stats entries: {out}"
    assert all(h >= 1 and c == 0 for _, h, _, c in out["per_q"]), (
        f"Every SQL query must hit prewarmed seed cache with 0 compiles: {out['per_q']}"
    )
    assert out["cache_hits"] >= 4, f"Expected all 4 cold SQL queries to hit prewarmed seed cache: {out}"
    assert out["compile_succeeded"] == 0, f"Expected 0 runtime compiles on seeded SQL queries: {out}"
    assert out["total_compile_us"] == 0, f"Expected 0 us runtime compile time on seeded SQL queries: {out}"
    assert out["compile_failed"] == 0
    assert list(user_dir.rglob("*.bin")) == [], "Seed-hit SQL queries must not write to empty user cache"


_SINGLE_EXPR_PROBE_SCRIPT = r"""
import ctypes as ct
import json
import os
import numpy as np
from tests.c_abi import test_expr_e3_e4_c_api as vm

lib = ct.CDLL(os.environ["TENZZA_ENGINE_LIBRARY"])

class TenzzaExprJitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]

lib.tenzza_expr_jit_eval.argtypes = [
    ct.POINTER(vm.TenzzaExprProgramDesc), ct.POINTER(vm.TenzzaColumnView), ct.c_uint32,
    ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.POINTER(vm.TenzzaColumnView), ct.c_int32,
]
lib.tenzza_expr_jit_eval.restype = ct.c_int32
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(TenzzaExprJitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
lib.tenzza_expr_jit_clear_cache.argtypes = []
lib.tenzza_expr_jit_clear_cache.restype = None

def get_stats():
    st = TenzzaExprJitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(st)) == 0
    return {
        "cache_hits": st.cache_hits,
        "cache_misses": st.cache_misses,
        "async_enqueued": st.async_enqueued,
        "compile_succeeded": st.compile_succeeded,
        "compile_failed": st.compile_failed,
        "total_compile_us": st.total_compile_us,
    }

mode = os.environ["PROBE_MODE"]
gpu = vm.GpuRuntime(lib)
try:
    vals = np.arange(-512, 512, dtype=np.int64)
    valid = np.ones(len(vals), dtype=bool)
    valid[[0, 63, 64, 511]] = False
    src = vm._upload_fixed_col(gpu, vals, vm.TENZZA_DTYPE_I64, valid)
    prog = vm._build_program([
        vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 1, vm.TENZZA_DTYPE_I64, imm_i64=3),
        vm._instr(vm.TENZZA_EOP_MULTIPLY, 2, vm.TENZZA_DTYPE_I64, src0=0, src1=1),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 3, vm.TENZZA_DTYPE_I64, imm_i64=7),
        vm._instr(vm.TENZZA_EOP_ADD, 4, vm.TENZZA_DTYPE_I64, src0=2, src1=3),
    ], output_reg=4, output_dtype=vm.TENZZA_DTYPE_I64, num_inputs=1)

    dst1, d1, m1 = vm._alloc_fixed_dst(gpu, len(vals), vm.TENZZA_DTYPE_I64, 8)
    rc1 = lib.tenzza_expr_jit_eval(ct.byref(prog), ct.byref(src), 1, None, 0, 0, ct.byref(dst1), 0)
    st1 = get_stats()

    if mode == "async_only":
        if rc1 == 0:
            got = gpu.download(d1, len(vals), np.int64)
            got_m = vm._unpack_valid_bits(gpu.download(m1, (len(vals) + 63) // 64, np.uint64), len(vals))
            assert np.array_equal(got_m, valid)
            assert np.array_equal(got[valid], (vals * 3 + 7)[valid])
        print(json.dumps({"rc1": rc1, "st1": st1}))
    elif mode == "async_then_sync":
        dst2, d2, m2 = vm._alloc_fixed_dst(gpu, len(vals), vm.TENZZA_DTYPE_I64, 8)
        rc2 = lib.tenzza_expr_jit_eval(ct.byref(prog), ct.byref(src), 1, None, 0, 1, ct.byref(dst2), 0)
        assert rc2 == 0
        got = gpu.download(d2, len(vals), np.int64)
        got_m = vm._unpack_valid_bits(gpu.download(m2, (len(vals) + 63) // 64, np.uint64), len(vals))
        assert np.array_equal(got_m, valid)
        assert np.array_equal(got[valid], (vals * 3 + 7)[valid])
        st2 = get_stats()
        print(json.dumps({"rc1": rc1, "st1": st1, "rc2": rc2, "st2": st2}))
    elif mode == "clear_contract":
        assert rc1 == 0
        lib.tenzza_expr_jit_clear_cache()
        dst2, d2, m2 = vm._alloc_fixed_dst(gpu, len(vals), vm.TENZZA_DTYPE_I64, 8)
        rc2 = lib.tenzza_expr_jit_eval(ct.byref(prog), ct.byref(src), 1, None, 0, 0, ct.byref(dst2), 0)
        st2 = get_stats()
        dst3, d3, m3 = vm._alloc_fixed_dst(gpu, len(vals), vm.TENZZA_DTYPE_I64, 8)
        rc3 = lib.tenzza_expr_jit_eval(ct.byref(prog), ct.byref(src), 1, None, 0, 1, ct.byref(dst3), 0)
        assert rc3 == 0
        got = gpu.download(d3, len(vals), np.int64)
        got_m = vm._unpack_valid_bits(gpu.download(m3, (len(vals) + 63) // 64, np.uint64), len(vals))
        assert np.array_equal(got_m, valid)
        assert np.array_equal(got[valid], (vals * 3 + 7)[valid])
        st3 = get_stats()
        print(json.dumps({"rc1": rc1, "st1": st1, "rc2": rc2, "st2": st2, "rc3": rc3, "st3": st3}))
    else:
        raise ValueError(mode)
finally:
    gpu.free_all()
"""


@_REQUIRES_GPU
def test_seed_cache_b5_isolation_and_disable_toggles(tmp_path: Path) -> None:
    fake_home = tmp_path / "fake_home"
    home_seed = fake_home / ".cache" / "tenzza" / "jit_seed"
    home_user = fake_home / ".cache" / "tenzza" / "jit_cache"
    home_user.mkdir(parents=True)
    _prewarm_into(home_seed)

    # (a) Default $HOME/.cache/tenzza/jit_seed auto-discovery hits seed when no overrides set.
    out_auto = _run_py_subproc(
        _SINGLE_EXPR_PROBE_SCRIPT,
        {
            "PROBE_MODE": "async_only",
            "HOME": str(fake_home),
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_SEED_CACHE": "1",
        },
    )
    assert out_auto["rc1"] == 0, f"Expected HIT_EXECUTED from $HOME seed auto-discovery: {out_auto}"
    assert out_auto["st1"]["cache_hits"] == 1
    assert out_auto["st1"]["compile_succeeded"] == 0
    assert out_auto["st1"]["total_compile_us"] == 0

    # (b) Explicit TENZZA_JIT_DISK_CACHE_DIR without TENZZA_JIT_SEED_DIR disables default seed fallback.
    iso_user = tmp_path / "iso_user"
    iso_user.mkdir()
    out_iso = _run_py_subproc(
        _SINGLE_EXPR_PROBE_SCRIPT,
        {
            "PROBE_MODE": "async_only",
            "HOME": str(fake_home),
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_SEED_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(iso_user),
        },
    )
    assert out_iso["rc1"] == 1, f"Expected MISS_ENQUEUED (1) under B5 temp-dir isolation: {out_iso}"
    assert out_iso["st1"]["cache_hits"] == 0

    # (c) TENZZA_JIT_SEED_CACHE=0 disables seed hits even with explicit TENZZA_JIT_SEED_DIR.
    user_no_seed = tmp_path / "user_no_seed"
    user_no_seed.mkdir()
    out_no_seed = _run_py_subproc(
        _SINGLE_EXPR_PROBE_SCRIPT,
        {
            "PROBE_MODE": "async_only",
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_SEED_CACHE": "0",
            "TENZZA_JIT_DISK_CACHE_DIR": str(user_no_seed),
            "TENZZA_JIT_SEED_DIR": str(home_seed),
        },
    )
    assert out_no_seed["rc1"] == 1, f"Expected MISS_ENQUEUED (1) with TENZZA_JIT_SEED_CACHE=0: {out_no_seed}"
    assert out_no_seed["st1"]["cache_hits"] == 0

    # (d) TENZZA_JIT_DISK_CACHE=0 disables BOTH user disk and seed cache.
    user_no_disk = tmp_path / "user_no_disk"
    user_no_disk.mkdir()
    out_no_disk = _run_py_subproc(
        _SINGLE_EXPR_PROBE_SCRIPT,
        {
            "PROBE_MODE": "async_then_sync",
            "TENZZA_JIT_DISK_CACHE": "0",
            "TENZZA_JIT_SEED_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(user_no_disk),
            "TENZZA_JIT_SEED_DIR": str(home_seed),
        },
    )
    assert out_no_disk["rc1"] == 1, f"Expected MISS_ENQUEUED (1) with TENZZA_JIT_DISK_CACHE=0: {out_no_disk}"
    assert out_no_disk["st1"]["cache_hits"] == 0
    assert out_no_disk["rc2"] == 0
    assert out_no_disk["st2"]["compile_succeeded"] >= 1
    assert list(user_no_disk.rglob("*.bin")) == [], "TENZZA_JIT_DISK_CACHE=0 must not persist .bin files"


@_REQUIRES_GPU
def test_clear_cache_preserves_seed_dir_and_b5_contract(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed"
    user_dir = tmp_path / "user"
    user_dir.mkdir()
    _prewarm_into(seed_dir)
    before_snap = _snapshot_tree(seed_dir)
    assert len(before_snap) >= 25

    out = _run_py_subproc(
        _SINGLE_EXPR_PROBE_SCRIPT,
        {
            "PROBE_MODE": "clear_contract",
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_SEED_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_CLEAR": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(user_dir),
            "TENZZA_JIT_SEED_DIR": str(seed_dir),
        },
    )
    assert out["rc1"] == 0 and out["st1"]["compile_succeeded"] == 0
    assert out["rc2"] == 1, f"Post-clear async lookup must return MISS_ENQUEUED (1): {out}"
    assert out["rc3"] == 0 and out["st3"]["compile_succeeded"] >= 1
    after_snap = _snapshot_tree(seed_dir)
    assert after_snap == before_snap, "tenzza_expr_jit_clear_cache() must NEVER modify or delete seed dir"


@_REQUIRES_GPU
def test_corrupt_seed_binary_rejected_and_recompiled_cleanly(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed"
    _prewarm_into(seed_dir)

    # Resolve the exact e5expr_<hex>.bin filename for our nullable affine program.
    sig_info = _run_py_subproc(
        r"""
import ctypes as ct, json, os
from tests.c_abi import test_expr_e3_e4_c_api as vm
lib = ct.CDLL(os.environ["TENZZA_ENGINE_LIBRARY"])
lib.tenzza_expr_jit_compute_signature.argtypes = [
    ct.POINTER(vm.TenzzaExprProgramDesc), ct.POINTER(vm.TenzzaColumnView), ct.c_uint32,
    ct.c_int32, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
]
lib.tenzza_expr_jit_compute_signature.restype = ct.c_int32
v = vm.TenzzaColumnView()
v.dtype = vm.TENZZA_DTYPE_I64
v.storage_kind = vm.TENZZA_STORAGE_FLAT
v.has_nulls = 1
prog = vm._build_program([
    vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
    vm._instr(vm.TENZZA_EOP_CONSTANT, 1, vm.TENZZA_DTYPE_I64, imm_i64=3),
    vm._instr(vm.TENZZA_EOP_MULTIPLY, 2, vm.TENZZA_DTYPE_I64, src0=0, src1=1),
    vm._instr(vm.TENZZA_EOP_CONSTANT, 3, vm.TENZZA_DTYPE_I64, imm_i64=7),
    vm._instr(vm.TENZZA_EOP_ADD, 4, vm.TENZZA_DTYPE_I64, src0=2, src1=3),
], output_reg=4, output_dtype=vm.TENZZA_DTYPE_I64, num_inputs=1)
lo, hi = ct.c_uint64(0), ct.c_uint64(0)
assert lib.tenzza_expr_jit_compute_signature(ct.byref(prog), ct.byref(v), 1, vm.TENZZA_DTYPE_I64, ct.byref(lo), ct.byref(hi)) == 0
print(json.dumps({"fname": f"e5expr_{hi.value:016x}{lo.value:016x}.bin"}))
""",
        {},
    )
    target_name = sig_info["fname"]
    matches = list(seed_dir.rglob(target_name))
    assert len(matches) == 1, f"Expected prewarmed seed file {target_name}, found {matches}"

    for flip_offset, label in ((-1, "payload_tail"), (8, "header_field")):
        corrupt_seed = tmp_path / f"corrupt_seed_{label}"
        shutil.copytree(seed_dir, corrupt_seed)
        corrupt_file = next(corrupt_seed.rglob(target_name))
        raw = bytearray(corrupt_file.read_bytes())
        raw[flip_offset] ^= 0xFF
        corrupt_file.write_bytes(bytes(raw))
        before_corrupt_sha = hashlib.sha256(corrupt_file.read_bytes()).hexdigest()

        user_dir = tmp_path / f"user_{label}"
        user_dir.mkdir()
        out = _run_py_subproc(
            _SINGLE_EXPR_PROBE_SCRIPT,
            {
                "PROBE_MODE": "async_then_sync",
                "TENZZA_JIT_DISK_CACHE": "1",
                "TENZZA_JIT_SEED_CACHE": "1",
                "TENZZA_JIT_DISK_CACHE_DIR": str(user_dir),
                "TENZZA_JIT_SEED_DIR": str(corrupt_seed),
            },
        )
        assert out["rc1"] == 1, f"[{label}] Corrupt seed must be rejected (MISS_ENQUEUED=1): {out}"
        assert out["st1"]["cache_hits"] == 0
        assert out["rc2"] == 0
        assert out["st2"]["compile_succeeded"] >= 1
        assert list(user_dir.rglob(target_name)), f"[{label}] Clean compile must persist to user dir"
        assert hashlib.sha256(corrupt_file.read_bytes()).hexdigest() == before_corrupt_sha
def test_prewarm_cli_argument_validation() -> None:
    if not PREWARM_BIN.is_file():
        pytest.skip(f"Missing {PREWARM_BIN}; build engine first")

    invalid_cases = [
        ["--jobs", "-1", "--dry-run"],
        ["--jobs", "0", "--dry-run"],
        ["--jobs", "abc", "--dry-run"],
        ["--arch", "", "--dry-run"],
        ["--arch", "--dry-run"],
        ["--arch", "../bad", "--dry-run"],
        ["--out-dir", "", "--dry-run"],
    ]
    for argv in invalid_cases:
        proc = subprocess.run(
            [str(PREWARM_BIN), *argv],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 2, (
            f"Expected exit code 2 for invalid CLI args {argv!r}, got {proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    # ROCm target-ID format (with :feature+/- suffixes) must pass CLI validation & dry-run.
    rocm_proc = subprocess.run(
        [str(PREWARM_BIN), "--arch", "gfx90a:sramecc+:xnack-", "--dry-run"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rocm_proc.returncode == 0, (
        f"Expected exit code 0 for ROCm target-ID dry-run, got {rocm_proc.returncode}:\n"
        f"STDOUT:\n{rocm_proc.stdout}\nSTDERR:\n{rocm_proc.stderr}"
    )
    assert "arch=gfx90a:sramecc+:xnack-" in rocm_proc.stdout


@_REQUIRES_GPU
def test_clear_disk_cache_protects_installed_seed_and_parent_dir(tmp_path: Path) -> None:
    fake_home = tmp_path / "fake_home"
    cache_parent = fake_home / ".cache" / "tenzza"
    installed_seed = cache_parent / "jit_seed"
    sibling_user = cache_parent / "jit_cache"
    sibling_user.mkdir(parents=True)

    _prewarm_into(installed_seed)
    seed_snap = _snapshot_tree(installed_seed)
    assert len(seed_snap) >= 25

    clear_script = r"""
import ctypes as ct, json, os
lib = ct.CDLL(os.environ["TENZZA_ENGINE_LIBRARY"])
lib.tenzza_expr_jit_clear_cache.argtypes = []
lib.tenzza_expr_jit_clear_cache.restype = None
lib.tenzza_expr_jit_clear_cache()
print(json.dumps({"cleared": True}))
"""

    # (a) TENZZA_JIT_DISK_CACHE_DIR == installed_seed (NO TENZZA_JIT_SEED_DIR set):
    #     ClearDiskCache() must protect installed seed dir and leave 100% of files intact.
    _run_py_subproc(
        clear_script,
        {
            "HOME": str(fake_home),
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_CLEAR": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(installed_seed),
        },
    )
    assert _snapshot_tree(installed_seed) == seed_snap, (
        "ClearDiskCache() deleted or modified files when disk cache dir equaled installed seed dir"
    )

    # (b) TENZZA_JIT_DISK_CACHE_DIR == descendant of installed_seed (NO TENZZA_JIT_SEED_DIR set):
    #     ClearDiskCache() must refuse to clear any descendant inside installed seed dir.
    seed_subdirs = [p for p in installed_seed.iterdir() if p.is_dir()]
    assert seed_subdirs, f"Expected arch subdir under {installed_seed}"
    _run_py_subproc(
        clear_script,
        {
            "HOME": str(fake_home),
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_CLEAR": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(seed_subdirs[0]),
        },
    )
    assert _snapshot_tree(installed_seed) == seed_snap, (
        "ClearDiskCache() deleted or modified files when disk cache dir was a seed descendant"
    )

    # (c) TENZZA_JIT_DISK_CACHE_DIR == parent_of_seed_dir (NO TENZZA_JIT_SEED_DIR set):
    #     ClearDiskCache() must delete sibling user .bin files while skipping installed_seed/.
    dummy_user_bin = sibling_user / "dummy_user_entry.bin"
    dummy_user_bin.write_bytes(b"TZJC_dummy")
    assert dummy_user_bin.is_file()
    _run_py_subproc(
        clear_script,
        {
            "HOME": str(fake_home),
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_CLEAR": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(cache_parent),
        },
    )
    assert not dummy_user_bin.exists(), (
        "ClearDiskCache() did not clear sibling user .bin under parent directory"
    )
    assert _snapshot_tree(installed_seed) == seed_snap, (
        "ClearDiskCache() descended into installed seed dir when clearing its parent directory"
    )
