# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for P4-4 (AC-9.2):
1. Direct C ABI `tenzza_storage_{begin,publish,commit}_rg_ingest` (commit, abort, fail-closed)
2. Exact 3-Regime `auto` policy:
   - Regime 1: Small `.tzdb` (0 dlopen / 0 scheduler overhead)
   - Regime 2: OOC tight-VRAM `auto` (resident_bytes == 0, 0 evictions, 0 leak)
   - Regime 3a: Fit-in-VRAM cold Query 1 (Stream-While-Populate -> resident_bytes > 0)
                -> warm Query 2 (`WARM_STORE_REF`, 0 NVMe re-reads)
   - Regime 3b: >=1M-row ultra-selective (<10% sub-pages) cold pure-transient gate
3. Expanded StageIR via `tenzza_gpu_scheduler_exec_stage`:
   computed agg (`SUM(a*(1-b))`), `HAVING`, `DECIMAL128`, `VARCHAR` dict group key,
   `fd_stripped_group_indices`, `TOP_N + OFFSET`, and multi-table SIP join (`DS=0` & `DS=1`).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_gpu_device() -> str | None:
    configured = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if configured.startswith(("cuda:", "gpu:")):
        return configured
    if configured == "cpu":
        return None
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


def _base_env(env_overrides: dict[str, str | None] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    env.pop("TENZZA_SCHEDULER", None)
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    return env


def _run_isolated_python(
    code: str,
    env_overrides: dict[str, str | None] | None = None,
    timeout: int = 240,
):
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=_base_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _write_tzdb_table(
    tmp_path: Path,
    stem: str,
    table_name: str,
    create_sql: str,
    shell_ddl: str,
    codec: str = "zstd",
) -> tuple[Path, Path, Path]:
    import tenzza

    ref_db = tmp_path / f"{stem}_ref.duckdb"
    shell_db = tmp_path / f"{stem}_shell.duckdb"
    tzdb_path = tmp_path / f"{stem}_shell.tzdb"

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(create_sql)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute(shell_ddl)
        shell.execute("CHECKPOINT")
    finally:
        shell.close()

    writer = tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        row = writer.execute(
            f"SELECT * FROM tenzza_write_tzdb(?, '{table_name}', 'SELECT * FROM {table_name}', ?)",
            [str(tzdb_path), codec],
        ).fetchone()
        assert row is not None and row[0] > 0
    finally:
        writer.close()

    return ref_db, shell_db, tzdb_path


_HELPERS = r'''
import ctypes, math, os, pathlib

class _ArbStats(ctypes.Structure):
    _fields_ = [
        ("total_vram_bytes", ctypes.c_uint64),
        ("effective_budget_bytes", ctypes.c_uint64),
        ("store_live_bytes", ctypes.c_uint64),
        ("store_pinned_bytes", ctypes.c_uint64),
        ("query_live_bytes", ctypes.c_uint64),
        ("query_peak_bytes", ctypes.c_uint64),
        ("query_pool_cached_bytes", ctypes.c_uint64),
        ("scratch_live_bytes", ctypes.c_uint64),
        ("host_spill_live_bytes", ctypes.c_uint64),
        ("host_spill_peak_bytes", ctypes.c_uint64),
        ("spill_out_bytes_total", ctypes.c_uint64),
        ("spill_in_bytes_total", ctypes.c_uint64),
        ("driver_alloc_count", ctypes.c_uint64),
        ("slab_reuse_count", ctypes.c_uint64),
        ("reclaim_tier1_count", ctypes.c_uint64),
        ("reclaim_tier2_count", ctypes.c_uint64),
        ("reclaim_tier3_spill_count", ctypes.c_uint64),
        ("unified_memory", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
    ]

def _find_engine_lib() -> ctypes.CDLL:
    eng_path = os.environ.get("TENZZA_ENGINE_LIB") or os.environ.get("TENZZA_ENGINE_LIBRARY")
    if not eng_path:
        for line in pathlib.Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace").splitlines():
            if "libtenzza_engine.so" in line:
                eng_path = line.split()[-1]
                break
    assert eng_path is not None and pathlib.Path(eng_path).is_file(), f"engine lib missing: {eng_path}"
    return ctypes.CDLL(eng_path)

def arb_stats(device_id: int = 0) -> _ArbStats:
    lib = _find_engine_lib()
    fn = lib.tenzza_mem_arbitrator_stats
    fn.argtypes = [ctypes.c_int32, ctypes.POINTER(_ArbStats)]
    fn.restype = ctypes.c_int32
    st = _ArbStats()
    assert fn(device_id, ctypes.byref(st)) == 0
    return st

def read_proc_io_read_bytes() -> int | None:
    p = pathlib.Path("/proc/self/io")
    if not p.is_file():
        return None
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split(":")[1].strip())
    except OSError:
        return None
    return None

def assert_rows_equal(actual, expected, ordered: bool = False, label: str = ""):
    assert len(actual) == len(expected), f"[{label}] row count {len(actual)} != {len(expected)}"
    def sort_key(row):
        out = []
        for c in row:
            if c is None:
                out.append((0, 0.0, ""))
            elif isinstance(c, float) and math.isnan(c):
                out.append((2, 0.0, "nan"))
            elif isinstance(c, (int, float)):
                out.append((1, float(c), ""))
            else:
                out.append((1, 0.0, str(c)))
        return tuple(out)
    a_rows = list(actual) if ordered else sorted(actual, key=sort_key)
    e_rows = list(expected) if ordered else sorted(expected, key=sort_key)
    for idx, (ar, er) in enumerate(zip(a_rows, e_rows)):
        assert len(ar) == len(er), f"[{label}] row {idx} arity mismatch"
        for col_i, (av, ev) in enumerate(zip(ar, er)):
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(av) and math.isnan(ev):
                    continue
                assert math.isclose(av, ev, rel_tol=1e-6, abs_tol=1e-6), (
                    f"[{label}] row {idx} col {col_i}: {av!r} != {ev!r}"
                )
            else:
                assert av == ev, f"[{label}] row {idx} col {col_i}: {av!r} != {ev!r}"
'''


def test_c_abi_rg_ingest_commit_abort_and_fail_closed():
    """Direct C ABI test of tenzza_storage_{begin,publish,commit}_rg_ingest."""
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    script = f"""
{_HELPERS}
import ctypes

lib = _find_engine_lib()

class ColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]

class ColView(ctypes.Structure):
    _fields_ = [
        ("d_data", ctypes.c_void_p),
        ("d_offs", ctypes.c_void_p),
        ("d_lens", ctypes.c_void_p),
        ("d_valid_bits", ctypes.c_void_p),
        ("row_count", ctypes.c_uint64),
        ("byte_count", ctypes.c_uint64),
        ("dtype", ctypes.c_int32),
        ("storage_kind", ctypes.c_int32),
        ("has_nulls", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("store_table_hash", ctypes.c_uint64),
        ("store_table_rows", ctypes.c_uint64),
        ("store_col_idx", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint32),
        ("d_indexed_row_ids", ctypes.c_void_p),
        ("indexed_allow_null_sentinel", ctypes.c_uint8),
        ("_pad3", ctypes.c_uint8 * 7),
        ("d_dict_codes", ctypes.c_void_p),
        ("dict_cardinality", ctypes.c_uint32),
        ("dict_is_canonical", ctypes.c_uint8),
        ("dict_is_sorted_lex", ctypes.c_uint8),
        ("nested_num_children", ctypes.c_uint16),
        ("nested_children", ctypes.c_void_p),
        ("d_dict_valid_bits", ctypes.c_void_p),
        ("fixed_vec_dim", ctypes.c_uint32),
        ("fixed_vec_elem_dtype", ctypes.c_int32),
        ("nested_schema_hash", ctypes.c_uint64),
        ("_reserved_m2", ctypes.c_uint64),
    ]

class BeginDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("table_id", ctypes.c_uint64),
        ("num_columns", ctypes.c_uint32),
        ("num_row_groups", ctypes.c_uint32),
        ("column_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("column_dtypes", ctypes.POINTER(ctypes.c_uint32)),
        ("total_rows", ctypes.c_uint64),
        ("device_id", ctypes.c_int32),
        ("_pad0", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 4),
    ]

class PublishDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("rg_index", ctypes.c_uint32),
        ("col_index", ctypes.c_uint32),
        ("storage_kind", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("row_offset", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("chunk_view", ctypes.POINTER(ColView)),
        ("comp_meta_ptr", ctypes.c_void_p),
        ("comp_meta_bytes", ctypes.c_uint64),
        ("store_bytes", ctypes.c_uint64),
        ("stream", ctypes.c_void_p),
        ("reserved", ctypes.c_uint64 * 4),
    ]

class CommitResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("committed_rgs", ctypes.c_uint64),
        ("committed_bytes", ctypes.c_uint64),
        ("resident_bytes_after", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]

assert ctypes.sizeof(ColView) == 160
assert ctypes.sizeof(BeginDesc) == 88
assert ctypes.sizeof(PublishDesc) == 112
assert ctypes.sizeof(CommitResult) == 48

begin_fn = lib.tenzza_storage_begin_rg_ingest
begin_fn.argtypes = [ctypes.POINTER(BeginDesc), ctypes.POINTER(ctypes.c_uint64)]
begin_fn.restype = ctypes.c_int32

pub_fn = lib.tenzza_storage_publish_rg_chunk
pub_fn.argtypes = [ctypes.c_uint64, ctypes.POINTER(PublishDesc)]
pub_fn.restype = ctypes.c_int32

commit_fn = lib.tenzza_storage_commit_rg_ingest
commit_fn.argtypes = [ctypes.c_uint64, ctypes.c_uint8, ctypes.POINTER(CommitResult)]
commit_fn.restype = ctypes.c_int32

alloc_fn = lib.tenzza_device_alloc
alloc_fn.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32]
alloc_fn.restype = ctypes.c_int32

free_fn = lib.tenzza_device_free
free_fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
free_fn.restype = ctypes.c_int32

h2d_fn = lib.tenzza_memcpy_h2d
h2d_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
h2d_fn.restype = ctypes.c_int32

# 1. Fail-closed invalid argument checks.
h_out = ctypes.c_uint64(0)
assert begin_fn(None, ctypes.byref(h_out)) != 0
bad_begin = BeginDesc()
bad_begin.struct_size = 16
assert begin_fn(ctypes.byref(bad_begin), ctypes.byref(h_out)) != 0
cres = CommitResult()
assert commit_fn(0, 1, ctypes.byref(cres)) != 0
assert commit_fn(999999, 1, ctypes.byref(cres)) != 0
assert pub_fn(0, None) != 0

# Keep explicit C ABI failure checks: I128 and multi-RG VARCHAR must fail up front in begin_rg_ingest.
TENZZA_ERR_UNSUPPORTED = -2
TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_VARCHAR = 11
TENZZA_DTYPE_I128 = 12
TENZZA_STORAGE_FLAT = 0
TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT = 4
TENZZA_RG_INGEST_FLAG_ALLOW_EVICT = 2

st_pre_unsup = arb_stats(0)
cids_u1 = (ctypes.c_uint32 * 1)(0)
cdts_i128 = (ctypes.c_uint32 * 1)(TENZZA_DTYPE_I128)
bdesc_i128 = BeginDesc()
bdesc_i128.struct_size = ctypes.sizeof(BeginDesc)
bdesc_i128.flags = TENZZA_RG_INGEST_FLAG_ALLOW_EVICT
bdesc_i128.table_id = 0xCAFEBABE00000091
bdesc_i128.num_columns = 1
bdesc_i128.num_row_groups = 1
bdesc_i128.column_ids = cids_u1
bdesc_i128.column_dtypes = cdts_i128
bdesc_i128.total_rows = 1024
bdesc_i128.device_id = 0
h_unsup = ctypes.c_uint64(123)
assert begin_fn(ctypes.byref(bdesc_i128), ctypes.byref(h_unsup)) == TENZZA_ERR_UNSUPPORTED
assert h_unsup.value == 0

cdts_v2 = (ctypes.c_uint32 * 1)(TENZZA_DTYPE_VARCHAR)
bdesc_v2 = BeginDesc()
bdesc_v2.struct_size = ctypes.sizeof(BeginDesc)
bdesc_v2.flags = TENZZA_RG_INGEST_FLAG_ALLOW_EVICT
bdesc_v2.table_id = 0xCAFEBABE00000092
bdesc_v2.num_columns = 1
bdesc_v2.num_row_groups = 2
bdesc_v2.column_ids = cids_u1
bdesc_v2.column_dtypes = cdts_v2
bdesc_v2.total_rows = 2048
bdesc_v2.device_id = 0
h_unsup2 = ctypes.c_uint64(456)
assert begin_fn(ctypes.byref(bdesc_v2), ctypes.byref(h_unsup2)) == TENZZA_ERR_UNSUPPORTED
assert h_unsup2.value == 0
st_post_unsup = arb_stats(0)
assert st_post_unsup.query_live_bytes == 0
assert st_post_unsup.store_pinned_bytes == 0
assert st_post_unsup.store_live_bytes == st_pre_unsup.store_live_bytes

# Prepare device test buffers (2 RGs x 2048 rows = 4096 rows of INT64).

rg_rows = 2048
total_rows = rg_rows * 2
h_rg0 = (ctypes.c_int64 * rg_rows)(*[i for i in range(rg_rows)])
h_rg1 = (ctypes.c_int64 * rg_rows)(*[rg_rows + i for i in range(rg_rows)])
d_rg0 = ctypes.c_void_p(0)
d_rg1 = ctypes.c_void_p(0)
assert alloc_fn(rg_rows * 8, ctypes.byref(d_rg0), 0) == 0
assert alloc_fn(rg_rows * 8, ctypes.byref(d_rg1), 0) == 0
assert h2d_fn(d_rg0, h_rg0, rg_rows * 8, 0) == 0
assert h2d_fn(d_rg1, h_rg1, rg_rows * 8, 0) == 0

st_base = arb_stats(0)

# 2. Abort path (commit_flag == 0): must free all staged TENZZA_MEM_POOL_STORE bytes cleanly.
cids = (ctypes.c_uint32 * 1)(0)
cdts = (ctypes.c_uint32 * 1)(TENZZA_DTYPE_I64)
bdesc = BeginDesc()
bdesc.struct_size = ctypes.sizeof(BeginDesc)
bdesc.flags = TENZZA_RG_INGEST_FLAG_ALLOW_EVICT
bdesc.table_id = 0xCAFEBABE00000001
bdesc.num_columns = 1
bdesc.num_row_groups = 2
bdesc.column_ids = cids
bdesc.column_dtypes = cdts
bdesc.total_rows = total_rows
bdesc.device_id = 0
assert begin_fn(ctypes.byref(bdesc), ctypes.byref(h_out)) == 0
assert h_out.value != 0

v0 = ColView()
v0.d_data = d_rg0
v0.row_count = rg_rows
v0.dtype = TENZZA_DTYPE_I64
v0.storage_kind = TENZZA_STORAGE_FLAT
p0 = PublishDesc()
p0.struct_size = ctypes.sizeof(PublishDesc)
p0.rg_index = 0
p0.col_index = 0
p0.storage_kind = TENZZA_STORAGE_FLAT
p0.dtype = TENZZA_DTYPE_I64
p0.row_offset = 0
p0.row_count = rg_rows
p0.chunk_view = ctypes.pointer(v0)
assert pub_fn(h_out.value, ctypes.byref(p0)) == 0
# Duplicate RG publish must fail closed.
assert pub_fn(h_out.value, ctypes.byref(p0)) != 0

assert commit_fn(h_out.value, 0, ctypes.byref(cres)) == 0
assert cres.status == 0
assert cres.committed_rgs == 0
assert cres.committed_bytes == 0
assert cres.resident_bytes_after == st_base.store_live_bytes
st_after_abort = arb_stats(0)
assert st_after_abort.store_live_bytes == st_base.store_live_bytes
assert st_after_abort.store_pinned_bytes == 0

# 3. Commit path (commit_flag == 1): 2 RGs of INT64, plus 1-RG VARCHAR_DICT column.
cids2 = (ctypes.c_uint32 * 1)(0)
cdts2 = (ctypes.c_uint32 * 1)(TENZZA_DTYPE_I64)
bdesc2 = BeginDesc()
bdesc2.struct_size = ctypes.sizeof(BeginDesc)
bdesc2.flags = TENZZA_RG_INGEST_FLAG_ALLOW_EVICT
bdesc2.table_id = 0xCAFEBABE00000002
bdesc2.num_columns = 1
bdesc2.num_row_groups = 2
bdesc2.column_ids = cids2
bdesc2.column_dtypes = cdts2
bdesc2.total_rows = total_rows
bdesc2.device_id = 0
h2 = ctypes.c_uint64(0)
assert begin_fn(ctypes.byref(bdesc2), ctypes.byref(h2)) == 0

v1 = ColView()
v1.d_data = d_rg1
v1.row_count = rg_rows
v1.dtype = TENZZA_DTYPE_I64
v1.storage_kind = TENZZA_STORAGE_FLAT
p1 = PublishDesc()
p1.struct_size = ctypes.sizeof(PublishDesc)
p1.rg_index = 1
p1.col_index = 0
p1.storage_kind = TENZZA_STORAGE_FLAT
p1.dtype = TENZZA_DTYPE_I64
p1.row_offset = rg_rows
p1.row_count = rg_rows
p1.chunk_view = ctypes.pointer(v1)
assert pub_fn(h2.value, ctypes.byref(p0)) == 0
assert pub_fn(h2.value, ctypes.byref(p1)) == 0

cres2 = CommitResult()
assert commit_fn(h2.value, 1, ctypes.byref(cres2)) == 0
assert cres2.status == 0
assert cres2.committed_rgs == 2
assert cres2.committed_bytes > 0
assert cres2.resident_bytes_after > st_base.store_live_bytes

# Build 1-RG VARCHAR dict chunk: entry 0 = "", entry 1 = "alpha", entry 2 = "beta"
h_codes = (ctypes.c_uint32 * total_rows)(*[0xFFFFFFFF if (i % 7 == 0) else (i % 3) for i in range(total_rows)])
h_offs = (ctypes.c_uint32 * 4)(0, 0, 5, 9)
h_lens = (ctypes.c_uint32 * 3)(0, 5, 4)
h_chars = ctypes.create_string_buffer(b"alphabeta", 9)
d_codes, d_offs, d_lens, d_chars = ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0)
assert alloc_fn(total_rows * 4, ctypes.byref(d_codes), 0) == 0
assert alloc_fn(16, ctypes.byref(d_offs), 0) == 0
assert alloc_fn(12, ctypes.byref(d_lens), 0) == 0
assert alloc_fn(16, ctypes.byref(d_chars), 0) == 0
assert h2d_fn(d_codes, h_codes, total_rows * 4, 0) == 0
assert h2d_fn(d_offs, h_offs, 16, 0) == 0
assert h2d_fn(d_lens, h_lens, 12, 0) == 0
assert h2d_fn(d_chars, h_chars, 9, 0) == 0

cids_v = (ctypes.c_uint32 * 1)(1)
cdts_v = (ctypes.c_uint32 * 1)(TENZZA_DTYPE_VARCHAR)
bdesc_v = BeginDesc()
bdesc_v.struct_size = ctypes.sizeof(BeginDesc)
bdesc_v.flags = TENZZA_RG_INGEST_FLAG_ALLOW_EVICT
bdesc_v.table_id = 0xCAFEBABE00000002
bdesc_v.num_columns = 1
bdesc_v.num_row_groups = 1
bdesc_v.column_ids = cids_v
bdesc_v.column_dtypes = cdts_v
bdesc_v.total_rows = total_rows
bdesc_v.device_id = 0
hv = ctypes.c_uint64(0)
assert begin_fn(ctypes.byref(bdesc_v), ctypes.byref(hv)) == 0

vv = ColView()
vv.d_data = d_chars
vv.d_offs = d_offs
vv.d_lens = d_lens
vv.d_dict_codes = d_codes
vv.row_count = total_rows
vv.byte_count = 9
vv.dtype = TENZZA_DTYPE_VARCHAR
vv.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT
vv.dict_cardinality = 3
pv = PublishDesc()
pv.struct_size = ctypes.sizeof(PublishDesc)
pv.rg_index = 0
pv.col_index = 1
pv.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT
pv.dtype = TENZZA_DTYPE_VARCHAR
pv.row_offset = 0
pv.row_count = total_rows
pv.chunk_view = ctypes.pointer(vv)
assert pub_fn(hv.value, ctypes.byref(pv)) == 0

cres_v = CommitResult()
assert commit_fn(hv.value, 1, ctypes.byref(cres_v)) == 0
assert cres_v.status == 0
assert cres_v.committed_rgs == 1
assert cres_v.committed_bytes > 0
assert cres_v.resident_bytes_after > cres2.resident_bytes_after

# 4. Concurrent publish_rg_chunk vs commit/abort race stress test (no UAF, no crash, no leak).
import threading
for rnd in range(16):
    cids_r = (ctypes.c_uint32 * 1)(0)
    cdts_r = (ctypes.c_uint32 * 1)(TENZZA_DTYPE_I64)
    bd_r = BeginDesc()
    bd_r.struct_size = ctypes.sizeof(BeginDesc)
    bd_r.flags = TENZZA_RG_INGEST_FLAG_ALLOW_EVICT
    bd_r.table_id = 0xCAFEBABE00001000 + rnd
    bd_r.num_columns = 1
    bd_r.num_row_groups = 2
    bd_r.column_ids = cids_r
    bd_r.column_dtypes = cdts_r
    bd_r.total_rows = total_rows
    bd_r.device_id = 0
    hr = ctypes.c_uint64(0)
    assert begin_fn(ctypes.byref(bd_r), ctypes.byref(hr)) == 0
    bar = threading.Barrier(3)
    rc_list = [None, None, None]
    def _pub(idx, pdesc):
        bar.wait()
        rc_list[idx] = pub_fn(hr.value, ctypes.byref(pdesc))
    def _fin():
        bar.wait()
        cr = CommitResult()
        rc_list[2] = commit_fn(hr.value, 1 if (rnd % 2 == 0) else 0, ctypes.byref(cr))
    t0 = threading.Thread(target=_pub, args=(0, p0))
    t1 = threading.Thread(target=_pub, args=(1, p1))
    t2 = threading.Thread(target=_fin)
    t0.start(); t1.start(); t2.start()
    t0.join(); t1.join(); t2.join()
    assert all(x is not None for x in rc_list)

# Free our test source buffers and verify 0 query_live_bytes & 0 store_pinned_bytes.
for dp in (d_rg0, d_rg1, d_codes, d_offs, d_lens, d_chars):
    assert free_fn(dp, 0) == 0
st_after_commit = arb_stats(0)
assert st_after_commit.query_live_bytes == 0, st_after_commit.query_live_bytes
assert st_after_commit.store_pinned_bytes == 0, st_after_commit.store_pinned_bytes
assert st_after_commit.store_live_bytes >= cres_v.resident_bytes_after
print("C_ABI_RG_INGEST_OK")
"""
    res = _run_isolated_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "C_ABI_RG_INGEST_OK" in res.stdout


def test_regime1_small_tzdb_zero_dlopen_and_regime2_ooc_auto(tmp_path):
    """Regime 1: small .tzdb preserves 0 dlopen; Regime 2: OOC tight-VRAM auto keeps resident_bytes == 0."""
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    _, small_shell, _ = _write_tzdb_table(
        tmp_path,
        "small_r1",
        "small_t",
        "CREATE TABLE small_t AS SELECT i::BIGINT AS id, (i % 32)::INTEGER AS grp, (i * 3)::BIGINT AS val FROM range(4096) t(i);",
        "CREATE TABLE small_t (id BIGINT, grp INTEGER, val BIGINT);",
        codec="zstd",
    )
    r1_script = f"""
import pathlib, tenzza
with tenzza.connect({str(small_shell)!r}, mode="auto", read_only=True, cpu_threads=2) as con:
    row = con.execute("SELECT COUNT(*), SUM(val) FROM small_t WHERE grp < 10").fetchone()
    assert row is not None and row[0] > 0
    st = tenzza.status(con)
    sc = tenzza.scheduler_stats(con)
    assert st.engine_loaded is False, st
    assert sc.active_scheduler == "cpu", sc
    maps = pathlib.Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    assert "libtenzza_engine.so" not in maps
print("REGIME1_ZERO_DLOPEN_OK")
"""
    res1 = _run_isolated_python(r1_script)
    assert res1.returncode == 0, f"stdout:\n{res1.stdout}\nstderr:\n{res1.stderr}"
    assert "REGIME1_ZERO_DLOPEN_OK" in res1.stdout

    # Regime 2: 4.5M rows x 3 BIGINT cols = 108 MiB > 64 MiB store headroom under 128 MiB budget.
    ooc_ref, ooc_shell, _ = _write_tzdb_table(
        tmp_path,
        "ooc_r2",
        "ooc_t",
        """
        CREATE TABLE ooc_t AS
        SELECT
            (i % 64)::BIGINT AS grp,
            ((i * 17) % 10000)::BIGINT AS a,
            ((i * 31) % 20000)::BIGINT AS b
        FROM range(4500000) t(i);
        """,
        "CREATE TABLE ooc_t (grp BIGINT, a BIGINT, b BIGINT);",
        codec="none",
    )
    r2_script = f"""
{_HELPERS}
import duckdb, tenzza
sql = "SELECT grp, COUNT(*), SUM(a), SUM(b) FROM ooc_t GROUP BY grp"
ref = duckdb.connect({str(ooc_ref)!r}, read_only=True)
exp = ref.execute(sql).fetchall()
ref.close()
with tenzza.connect({str(ooc_shell)!r}, mode="auto", device={gpu_device!r}, scheduler="auto", read_only=True, cpu_threads=4) as con:
    got = con.execute(sql).fetchall()
    assert_rows_equal(got, exp, label="regime2_ooc")
    sc = tenzza.scheduler_stats(con)
    ss = tenzza.storage_stats(con)
    assert sc.scheduler_policy == "auto", sc
    assert sc.active_scheduler == "gpu", sc
    assert sc.gpu_fallback_to_cpu_count == 0, sc
    assert sc.waves_executed > 0, sc
    assert ss["resident_bytes"] == 0, ss
    assert ss["eviction_count"] == 0, ss
    st = arb_stats(0)
    assert st.query_live_bytes == 0, st.query_live_bytes
    assert st.store_pinned_bytes == 0, st.store_pinned_bytes
print("REGIME2_OOC_OK")
"""
    res2 = _run_isolated_python(r2_script, env_overrides={"TENZZA_VRAM_BUDGET_MB": "128"})
    assert res2.returncode == 0, f"stdout:\n{res2.stdout}\nstderr:\n{res2.stderr}"
    assert "REGIME2_OOC_OK" in res2.stdout


def test_regime3_fit_cold_populate_to_warm_zero_reread_and_ultra_selective_gate(tmp_path):
    """Regime 3: Cold Q1 populates store -> Warm Q2 hits WARM_STORE_REF with 0 NVMe re-reads;
    and >=1M-row ultra-selective (<10% sub-pages) cold scan stays pure-transient."""
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    fit_ref, fit_shell, _ = _write_tzdb_table(
        tmp_path,
        "fit_r3",
        "fit_t",
        """
        CREATE TABLE fit_t AS
        SELECT
            CAST(i % 64 AS INTEGER) AS grp,
            CASE WHEN i % 19 = 0 THEN NULL ELSE CAST((i * 13) % 5000 AS BIGINT) END AS amt_i64,
            CAST(((i % 4000) - 2000) / 100.0 AS DECIMAL(12, 2)) AS amt_dec,
            CAST((i % 100) * 0.25 AS DOUBLE) AS amt_f64
        FROM range(245760) t(i);
        """,
        "CREATE TABLE fit_t (grp INTEGER, amt_i64 BIGINT, amt_dec DECIMAL(12, 2), amt_f64 DOUBLE);",
        codec="zstd",
    )

    r3_script = f"""
{_HELPERS}
import duckdb, tenzza

q1 = "SELECT grp, COUNT(*), SUM(amt_i64), SUM(amt_dec), AVG(amt_f64) FROM fit_t GROUP BY grp"
q2 = "SELECT grp, COUNT(*), MIN(amt_i64), MAX(amt_i64), SUM(amt_dec) FROM fit_t WHERE grp < 32 GROUP BY grp"
ref = duckdb.connect({str(fit_ref)!r}, read_only=True)
exp1 = ref.execute(q1).fetchall()
exp2 = ref.execute(q2).fetchall()
ref.close()

with tenzza.connect({str(fit_shell)!r}, mode="gpu", device={gpu_device!r}, scheduler="auto", read_only=True, cpu_threads=4) as con:
    con.execute("SELECT tenzza_warmup()").fetchall()
    assert tenzza.storage_stats(con)["resident_bytes"] == 0
    # Cold Query 1: Stream-While-Populate into TENZZA_MEM_POOL_STORE.
    got1 = con.execute(q1).fetchall()
    assert_rows_equal(got1, exp1, label="r3:cold_q1")
    sc1 = tenzza.scheduler_stats(con)
    ss1 = tenzza.storage_stats(con)
    assert sc1.active_scheduler == "gpu", sc1
    assert sc1.gpu_fallback_to_cpu_count == 0, sc1
    assert sc1.waves_executed > 0, sc1
    assert ss1["storage_backend"] == "tzdb", ss1
    assert ss1["resident_bytes"] > 0, ss1
    assert ss1["rg_loaded"] > 0, ss1
    arb1 = arb_stats(0)
    assert arb1.query_live_bytes == 0, arb1.query_live_bytes
    assert arb1.store_pinned_bytes == 0, arb1.store_pinned_bytes

    # Warm Query 2: WARM_STORE_REF with 0 NVMe re-reads!
    io_before = read_proc_io_read_bytes()
    got2 = con.execute(q2).fetchall()
    io_after = read_proc_io_read_bytes()
    assert_rows_equal(got2, exp2, label="r3:warm_q2")
    sc2 = tenzza.scheduler_stats(con)
    ss2 = tenzza.storage_stats(con)
    assert sc2.active_scheduler == "gpu", sc2
    assert sc2.gpu_fallback_to_cpu_count == 0, sc2
    assert sc2.waves_executed > 0, sc2
    assert sc2.subpages_read == 0, sc2
    assert sc2.coalesced_ios == 0, sc2
    assert ss2["rg_loaded"] == 0, ss2
    if io_before is not None and io_after is not None:
        assert io_after == io_before, f"Warm Q2 re-read {{io_after - io_before}} bytes from disk!"
    arb2 = arb_stats(0)
    assert arb2.query_live_bytes == 0, arb2.query_live_bytes
    assert arb2.store_pinned_bytes == 0, arb2.store_pinned_bytes
print("REGIME3_COLD_WARM_OK")
"""
    res3 = _run_isolated_python(r3_script)
    assert res3.returncode == 0, f"stdout:\n{res3.stdout}\nstderr:\n{res3.stderr}"
    assert "REGIME3_COLD_WARM_OK" in res3.stdout

    # Regime 3b: >=1M-row ultra-selective (<10% sub-pages) cold pure-transient gate.
    ultra_ref, ultra_shell, _ = _write_tzdb_table(
        tmp_path,
        "ultra_r3",
        "ultra_t",
        """
        CREATE TABLE ultra_t AS
        SELECT
            CASE WHEN i >= 12000 AND i < 14000 THEN 7::INTEGER ELSE CAST(100 + (i % 1000) AS INTEGER) END AS sel_k,
            CAST(i % 16 AS INTEGER) AS grp,
            CAST((i * 7) % 10000 AS BIGINT) AS amt
        FROM range(1474560) t(i);
        """,
        "CREATE TABLE ultra_t (sel_k INTEGER, grp INTEGER, amt BIGINT);",
        codec="zstd",
    )
    ultra_script = f"""
{_HELPERS}
import duckdb, tenzza

q_ultra = "SELECT grp, COUNT(*), SUM(amt) FROM ultra_t WHERE sel_k = 7 GROUP BY grp"
q_dense = "SELECT grp, COUNT(*), SUM(amt) FROM ultra_t WHERE sel_k >= 100 GROUP BY grp"
ref = duckdb.connect({str(ultra_ref)!r}, read_only=True)
exp_u = ref.execute(q_ultra).fetchall()
exp_d = ref.execute(q_dense).fetchall()
ref.close()

with tenzza.connect({str(ultra_shell)!r}, mode="gpu", device={gpu_device!r}, scheduler="auto", read_only=True, cpu_threads=4) as con:
    got_u = con.execute(q_ultra).fetchall()
    assert_rows_equal(got_u, exp_u, label="r3b:ultra_sel")
    sc_u = tenzza.scheduler_stats(con)
    ss_u = tenzza.storage_stats(con)
    assert sc_u.active_scheduler == "gpu", sc_u
    assert sc_u.gpu_fallback_to_cpu_count == 0, sc_u
    assert sc_u.subpages_skipped > sc_u.subpages_read * 9, sc_u
    assert ss_u["resident_bytes"] == 0, ss_u
    assert arb_stats(0).query_live_bytes == 0

    # Non-ultra-selective (>=10% sub-pages) cold query populates the store.
    got_d = con.execute(q_dense).fetchall()
    assert_rows_equal(got_d, exp_d, label="r3b:dense_pop")
    ss_d = tenzza.storage_stats(con)
    assert ss_d["resident_bytes"] > 0, ss_d
    assert arb_stats(0).query_live_bytes == 0
    assert arb_stats(0).store_pinned_bytes == 0
print("REGIME3_ULTRA_GATE_OK")
"""
    res_u = _run_isolated_python(ultra_script)
    assert res_u.returncode == 0, f"stdout:\n{res_u.stdout}\nstderr:\n{res_u.stderr}"
    assert "REGIME3_ULTRA_GATE_OK" in res_u.stdout


@pytest.mark.parametrize("ds_flag", ["0", "1"])
def test_stage_ir_computed_agg_having_dec128_vdict_fd_strip_and_join_ds_parity(tmp_path, ds_flag):
    """Expanded StageIR queries through tenzza_gpu_scheduler_exec_stage under DS=0 and DS=1."""
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db, _ = _write_tzdb_table(
        tmp_path,
        f"stage_ir_ds{ds_flag}",
        "stage_t",
        """
        CREATE TABLE stage_t AS
        SELECT
            CAST(i AS BIGINT) AS id,
            CAST(i % 32 AS INTEGER) AS grp,
            CASE WHEN i % 23 = 0 THEN NULL ELSE CAST((i * 11) % 2000 AS BIGINT) END AS amt_i64,
            CAST((10 + (i % 500)) * 1.0 AS DOUBLE) AS price_f64,
            CAST((i % 10) * 0.01 AS DOUBLE) AS disc_f64,
            CAST((1000 + (i % 5000)) / 100.0 AS DECIMAL(12, 2)) AS price_dec,
            CAST((i % 10) / 100.0 AS DECIMAL(4, 2)) AS disc_dec,
            CASE
                WHEN i % 29 = 0 THEN NULL
                WHEN i % 17 = 0 THEN ''
                ELSE 'cat_' || CAST(i % 24 AS VARCHAR)
            END AS cat_str
        FROM range(122880) t(i);
        CREATE TABLE dim_t AS
        SELECT CAST(i AS BIGINT) AS k, CAST(i * 5 AS BIGINT) AS dpay
        FROM range(5000, 5500) t(i);
        """,
        """
        CREATE TABLE stage_t (
            id BIGINT,
            grp INTEGER,
            amt_i64 BIGINT,
            price_f64 DOUBLE,
            disc_f64 DOUBLE,
            price_dec DECIMAL(12, 2),
            disc_dec DECIMAL(4, 2),
            cat_str VARCHAR
        );
        CREATE TABLE dim_t AS
        SELECT CAST(i AS BIGINT) AS k, CAST(i * 5 AS BIGINT) AS dpay
        FROM range(5000, 5500) t(i);
        """,
        codec="zstd",
    )

    script = f"""
{_HELPERS}
import json, duckdb, tenzza

ref = duckdb.connect({str(ref_db)!r}, read_only=True)
queries = [
    ("computed_f64",
     "SELECT grp, COUNT(*), SUM(price_f64 * (1.0 - disc_f64)) AS rev FROM stage_t GROUP BY grp",
     False, False),
    ("computed_dec128",
     "SELECT grp, COUNT(*), SUM(price_dec * (1.00 - disc_dec)) AS rev_dec FROM stage_t GROUP BY grp",
     False, False),
    ("dec128_having_topn_offset",
     "SELECT grp, COUNT(*) AS c, SUM(price_dec) AS s FROM stage_t GROUP BY grp HAVING SUM(price_dec) > 1000.00 AND COUNT(*) >= 100 ORDER BY SUM(price_dec) DESC LIMIT 10 OFFSET 2",
     True, False),
    ("computed_having",
     "SELECT grp, SUM(price_f64 * (1.0 - disc_f64)) AS rev FROM stage_t GROUP BY grp HAVING SUM(price_f64 * (1.0 - disc_f64)) > 500000.0",
     False, False),
    ("vdict_cold_q1",
     "SELECT cat_str, COUNT(*) AS c, SUM(amt_i64) AS s FROM stage_t GROUP BY cat_str",
     False, False),
    ("vdict_warm_q2_having_topn",
     "SELECT cat_str, COUNT(*) AS c, SUM(amt_i64) AS s FROM stage_t WHERE grp < 16 GROUP BY cat_str HAVING COUNT(*) > 5 ORDER BY SUM(amt_i64) DESC LIMIT 8 OFFSET 1",
     True, True),
    ("fd_stripped_dup_keys",
     "SELECT grp, grp AS grp2, COUNT(*), SUM(amt_i64) FROM stage_t GROUP BY grp, grp2",
     False, False),
    ("sip_join_having",
     "SELECT p.grp, COUNT(*), SUM(p.amt_i64), SUM(d.dpay) FROM stage_t p JOIN dim_t d ON p.id = d.k GROUP BY p.grp HAVING SUM(d.dpay) > 0",
     False, False),
]
expected = {{name: ref.execute(sql).fetchall() for name, sql, _, _ in queries}}
ref.close()

with tenzza.connect({str(shell_db)!r}, mode="gpu", device={gpu_device!r}, scheduler="auto", read_only=True, cpu_threads=4) as con:
    forbidden_ds1_tokens = (
        "expr.e5_jit", "tenzza_expr_jit_", "expr.e0", "expr.e1_lift", "expr.e2_tilelang_aot",
        "expr.tiny_alu", "agg.l2_radix", "join.partitioned_zeromat", "sort.tiny_alu_topn",
        "str.short_key128", "str.s4_lex_dict_lut", "str.s5_bloom_topk",
    )
    for name, sql, ordered, check_warm_zero_io in queries:
        got = con.execute(sql).fetchall()
        assert_rows_equal(got, expected[name], ordered=ordered, label=f"ds={ds_flag}:{{name}}")
        sc = tenzza.scheduler_stats(con)
        ss = tenzza.storage_stats(con)
        assert sc.active_scheduler == "gpu", (name, sc)
        assert sc.gpu_fallback_to_cpu_count == 0, (name, sc)
        assert sc.waves_executed > 0, (name, sc)
        if check_warm_zero_io:
            assert sc.subpages_read == 0, (name, sc)
            assert sc.coalesced_ios == 0, (name, sc)
            assert ss["rg_loaded"] == 0, (name, ss)
        if {ds_flag!r} == "1":
            prof_raw = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
            plan_raw = tenzza.status(con).get("last_plan_json") or ""
            prof = json.loads(prof_raw) if prof_raw else {{}}
            assert prof.get("execution_tier") == "Tier1Base", (name, prof.get("execution_tier"))
            for tok in forbidden_ds1_tokens:
                assert tok not in (prof_raw or ""), (name, tok)
                assert tok not in plan_raw, (name, tok)
            assert "fd_stripped_group_indices" not in plan_raw or '"fd_stripped_group_indices":[]' in plan_raw.replace(" ", ""), (name, plan_raw)
        arb = arb_stats(0)
        assert arb.query_live_bytes == 0, (name, arb.query_live_bytes)
        assert arb.store_pinned_bytes == 0, (name, arb.store_pinned_bytes)
print("STAGE_IR_DS_OK")
"""
    res = _run_isolated_python(
        script,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": ds_flag, "TENZZA_PROFILE": "1"},
    )
    assert res.returncode == 0, f"DS={ds_flag} stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "STAGE_IR_DS_OK" in res.stdout


def test_having_scale_changing_decimal_casts_exact_parity(tmp_path):
    """P0-1 regression: scale-changing HAVING casts/comparisons must NEVER silently produce wrong results."""
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db, _ = _write_tzdb_table(
        tmp_path,
        "having_scale_reg",
        "hscale_t",
        """
        CREATE TABLE hscale_t AS
        SELECT
            CAST(i % 20 AS INTEGER) AS grp,
            CAST(100 + (i % 20) * 10 AS BIGINT) AS val,
            CAST((1000 + (i % 20) * 100) / 100.0 AS DECIMAL(12, 2)) AS price
        FROM range(40000) t(i);
        """,
        "CREATE TABLE hscale_t (grp INTEGER, val BIGINT, price DECIMAL(12, 2));",
        codec="zstd",
    )

    script = f"""
{_HELPERS}
import duckdb, tenzza

queries = [
    ("cast_dec_to_bigint",
     "SELECT grp, SUM(price) FROM hscale_t GROUP BY grp HAVING CAST(SUM(price) AS BIGINT) > 35000"),
    ("count_gt_dec",
     "SELECT grp, COUNT(*) FROM hscale_t GROUP BY grp HAVING COUNT(*) > 1000.5"),
    ("sum_int_gt_dec",
     "SELECT grp, SUM(val) FROM hscale_t GROUP BY grp HAVING SUM(val) > 350000.5"),
    ("sum_dec_scale2_vs_scale4",
     "SELECT grp, SUM(price) FROM hscale_t GROUP BY grp HAVING SUM(price) < 35000.1234"),
    ("same_scale_dec_having",
     "SELECT grp, SUM(price) FROM hscale_t GROUP BY grp HAVING SUM(price) > 35000.00"),
]
ref = duckdb.connect({str(ref_db)!r}, read_only=True)
expected = {{name: ref.execute(sql).fetchall() for name, sql in queries}}
ref.close()
assert 0 < len(expected["cast_dec_to_bigint"]) < 20
assert len(expected["count_gt_dec"]) == 20
assert 0 < len(expected["sum_int_gt_dec"]) < 20
assert 0 < len(expected["sum_dec_scale2_vs_scale4"]) < 20

for sched in ("auto", "gpu"):
    with tenzza.connect({str(shell_db)!r}, mode="gpu", device={gpu_device!r}, scheduler=sched, read_only=True, cpu_threads=4) as con:
        for name, sql in queries:
            got = con.execute(sql).fetchall()
            assert_rows_equal(got, expected[name], label=f"{{sched}}:{{name}}")
            arb = arb_stats(0)
            assert arb.query_live_bytes == 0, (sched, name, arb.query_live_bytes)
            assert arb.store_pinned_bytes == 0, (sched, name, arb.store_pinned_bytes)
print("HAVING_SCALE_PARITY_OK")
"""
    res = _run_isolated_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "HAVING_SCALE_PARITY_OK" in res.stdout


def test_wave_overflow_fast_abort_alp_none_and_warm_zero_copy(tmp_path: Path) -> None:
    """P4-FIX regression covering:
    1. B1: WaveFindOrInsertGroup fast-abort when actual_groups >> max_groups (no GPU spin/hang).
    2. B2: CODEC 'none' FLOAT64 (TZDB_INNER_ALP) executing on GpuScheduler with DuckDB parity.
    3. N2 + R1 racecheck: Warm WARM_STORE_REF 1-key, NULL/INT64_MIN sentinel, multi-key,
       heavy-collision SMEM->global spillover, and 7-agg ungrouped execution with 0 NVMe re-reads.
    """
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device required")

    ref_db, shell_db, tzdb_path = _write_tzdb_table(
        tmp_path,
        stem="p4fix_alp_ovf",
        table_name="alp_ovf_t",
        create_sql=(
            "CREATE TABLE alp_ovf_t AS "
            "SELECT i::BIGINT AS id, "
            "       (i % 64)::INTEGER AS grp, "
            "       (i % 200000)::BIGINT AS hi_k, "
            "       (CAST(i % 1000 AS DOUBLE) * 0.25 + 1.5)::DOUBLE AS val_f64, "
            "       (i % 5000)::BIGINT AS val_i64, "
            "       CASE WHEN i % 17 = 0 THEN NULL ELSE (i % 48)::INTEGER END AS grp_null, "
            "       CASE WHEN i % 23 = 0 THEN NULL "
            "            WHEN i % 29 = 0 THEN (-9223372036854775807::BIGINT - 1::BIGINT) "
            "            ELSE (i % 19)::BIGINT END AS k2, "
            "       (i % 512)::INTEGER AS k_spill "
            "FROM range(0, 300000) t(i)"
        ),
        shell_ddl=(
            "CREATE TABLE alp_ovf_t ("
            "id BIGINT, grp INTEGER, hi_k BIGINT, val_f64 DOUBLE, val_i64 BIGINT, "
            "grp_null INTEGER, k2 BIGINT, k_spill INTEGER)"
        ),
        codec="none",
    )

    common_queries = f"""
import time
import duckdb, tenzza

ref = duckdb.connect({str(ref_db)!r}, read_only=True)
q_grp = (
    "SELECT grp, COUNT(*), SUM(val_f64), MIN(val_f64), MAX(val_f64), SUM(val_i64) "
    "FROM alp_ovf_t GROUP BY grp"
)
q_ung = (
    "SELECT COUNT(*), SUM(val_f64), MIN(val_f64), MAX(val_f64), SUM(val_i64), MIN(val_i64), MAX(val_i64) "
    "FROM alp_ovf_t"
)
q_1key_null_min = (
    "SELECT k2, COUNT(*), SUM(val_f64), MIN(val_f64), MAX(val_f64), MIN(val_i64), MAX(val_i64) "
    "FROM alp_ovf_t GROUP BY k2"
)
q_multikey_spill = (
    "SELECT grp_null, k2, COUNT(*), SUM(val_f64), MIN(val_i64), MAX(val_f64) "
    "FROM alp_ovf_t GROUP BY grp_null, k2"
)
q_1key_spill = (
    "SELECT k_spill, COUNT(*), SUM(val_f64), SUM(val_i64) "
    "FROM alp_ovf_t GROUP BY k_spill"
)
q_hi = (
    "SELECT hi_k, COUNT(*) AS c, SUM(val_f64) AS sf "
    "FROM alp_ovf_t GROUP BY hi_k ORDER BY c DESC, hi_k LIMIT 10"
)
q_hi_all = (
    "SELECT hi_k, COUNT(*) AS c, SUM(val_f64) AS sf "
    "FROM alp_ovf_t GROUP BY hi_k"
)
exp_grp = ref.execute(q_grp).fetchall()
exp_ung = ref.execute(q_ung).fetchall()
exp_1key_nm = ref.execute(q_1key_null_min).fetchall()
exp_mk_spill = ref.execute(q_multikey_spill).fetchall()
exp_1key_spill = ref.execute(q_1key_spill).fetchall()
exp_hi = ref.execute(q_hi).fetchall()
exp_hi_all = ref.execute(q_hi_all).fetchall()
ref.close()
"""

    script_gpu = (
        _HELPERS
        + common_queries
        + f"""
# 1. Verify CODEC 'none' wrote TZDB_INNER_ALP for val_f64 and executes on GpuScheduler,
#    and high-NDV overflow fast-aborts cleanly without hanging.
with tenzza.connect({str(shell_db)!r}, mode="gpu", device={gpu_device!r}, scheduler="gpu", read_only=True, cpu_threads=4) as con:
    info_rows = con.execute("SELECT column_name, inner_codecs FROM tenzza_tzdb_info(?)", [{str(tzdb_path)!r}]).fetchall()
    val_codecs = [str(r[1]) for r in info_rows if str(r[0]) == "val_f64"]
    assert any("ALP" in c.upper() for c in val_codecs), f"Expected TZDB_INNER_ALP for CODEC 'none' val_f64, got {{val_codecs}}"

    got_grp = con.execute(q_grp).fetchall()
    sc_grp = tenzza.scheduler_stats(con)
    assert sc_grp.active_scheduler == "gpu", sc_grp
    assert sc_grp.gpu_fallback_to_cpu_count == 0, sc_grp
    assert sc_grp.waves_executed > 0, sc_grp
    assert_rows_equal(got_grp, exp_grp, label="gpu:alp_none_grp")

    got_ung = con.execute(q_ung).fetchall()
    sc_ung = tenzza.scheduler_stats(con)
    assert sc_ung.active_scheduler == "gpu", sc_ung
    assert sc_ung.gpu_fallback_to_cpu_count == 0, sc_ung
    assert sc_ung.waves_executed > 0, sc_ung
    assert_rows_equal(got_ung, exp_ung, label="gpu:alp_none_ung")

    # High-NDV query (200K groups > initial max_groups=16384): must fast-abort overflow & finish quickly!
    t_hi0 = time.perf_counter()
    got_hi_all = con.execute(q_hi_all).fetchall()
    hi_all_elapsed = time.perf_counter() - t_hi0
    assert hi_all_elapsed < 15.0, f"High-NDV overflow (full) took too long ({{hi_all_elapsed:.2f}}s)"
    assert_rows_equal(got_hi_all, exp_hi_all, label="gpu:hi_ndv_overflow_all")

    t_hi1 = time.perf_counter()
    got_hi = con.execute(q_hi).fetchall()
    hi_elapsed = time.perf_counter() - t_hi1
    assert hi_elapsed < 15.0, f"High-NDV overflow (topn) took too long ({{hi_elapsed:.2f}}s)"
    assert_rows_equal(got_hi, exp_hi, ordered=True, label="gpu:hi_ndv_overflow_topn")
    arb = arb_stats(0)
    assert arb.query_live_bytes == 0 and arb.store_pinned_bytes == 0, arb
print("GPU_ALP_OVF_OK")
"""
    )
    res_gpu = _run_isolated_python(script_gpu, timeout=180)
    assert res_gpu.returncode == 0, f"stdout:\n{res_gpu.stdout}\nstderr:\n{res_gpu.stderr}"
    assert "GPU_ALP_OVF_OK" in res_gpu.stdout

    script_auto = (
        _HELPERS
        + common_queries
        + f"""
# 2. Fresh process: verify 'auto' cold Stream-While-Populate -> warm WARM_STORE_REF (0 NVMe re-reads)
#    across 1-key, NULL+INT64_MIN sentinel, multi-key heavy collision/spill, and 7-agg ungrouped paths.
with tenzza.connect({str(shell_db)!r}, mode="gpu", device={gpu_device!r}, scheduler="auto", read_only=True, cpu_threads=4) as con:
    con.execute("SELECT tenzza_warmup()").fetchall()
    assert tenzza.storage_stats(con)["resident_bytes"] == 0
    got1 = con.execute(q_grp).fetchall()
    sc1 = tenzza.scheduler_stats(con)
    ss1 = tenzza.storage_stats(con)
    assert sc1.active_scheduler == "gpu", sc1
    assert sc1.gpu_fallback_to_cpu_count == 0, sc1
    assert sc1.waves_executed > 0, sc1
    assert ss1["resident_bytes"] > 0, ss1
    assert ss1["rg_loaded"] > 0, ss1
    assert_rows_equal(got1, exp_grp, label="auto:cold_q1")

    io_before = read_proc_io_read_bytes()
    got2 = con.execute(q_grp).fetchall()
    io_after = read_proc_io_read_bytes()
    sc2 = tenzza.scheduler_stats(con)
    ss2 = tenzza.storage_stats(con)
    assert sc2.active_scheduler == "gpu", sc2
    assert sc2.gpu_fallback_to_cpu_count == 0, sc2
    assert sc2.waves_executed > 0, sc2
    assert sc2.subpages_read == 0, sc2
    assert sc2.coalesced_ios == 0, sc2
    assert ss2["rg_loaded"] == 0, ss2
    if io_before is not None and io_after is not None:
        assert io_after == io_before, f"Warm Q2 re-read {{io_after - io_before}} bytes from disk!"
    assert_rows_equal(got2, exp_grp, label="auto:warm_q2")

    got_ung2 = con.execute(q_ung).fetchall()
    sc_ung2 = tenzza.scheduler_stats(con)
    ss_ung2 = tenzza.storage_stats(con)
    assert sc_ung2.active_scheduler == "gpu", sc_ung2
    assert sc_ung2.gpu_fallback_to_cpu_count == 0, sc_ung2
    assert sc_ung2.waves_executed > 0, sc_ung2
    assert sc_ung2.subpages_read == 0, sc_ung2
    assert ss_ung2["rg_loaded"] == 0, ss_ung2
    assert_rows_equal(got_ung2, exp_ung, label="auto:warm_ung")

    # Populate & then run warm WARM_STORE_REF for NULL/INT64_MIN 1-key, multi-key+collision/spill, and 1-key spill.
    for lbl, qsql, qexp in (
        ("1key_null_i64min", q_1key_null_min, exp_1key_nm),
        ("multikey_null_spill", q_multikey_spill, exp_mk_spill),
        ("1key_spill_512", q_1key_spill, exp_1key_spill),
    ):
        g_cold = con.execute(qsql).fetchall()
        assert_rows_equal(g_cold, qexp, label=f"auto:cold_{{lbl}}")
        g_warm = con.execute(qsql).fetchall()
        sc_w = tenzza.scheduler_stats(con)
        ss_w = tenzza.storage_stats(con)
        assert sc_w.active_scheduler == "gpu", (lbl, sc_w)
        assert sc_w.gpu_fallback_to_cpu_count == 0, (lbl, sc_w)
        assert sc_w.waves_executed > 0, (lbl, sc_w)
        assert sc_w.subpages_read == 0, (lbl, sc_w)
        assert ss_w["rg_loaded"] == 0, (lbl, ss_w)
        assert_rows_equal(g_warm, qexp, label=f"auto:warm_{{lbl}}")

    t_hi0 = time.perf_counter()
    got_hi2 = con.execute(q_hi).fetchall()
    assert (time.perf_counter() - t_hi0) < 15.0
    assert_rows_equal(got_hi2, exp_hi, ordered=True, label="auto:hi_ndv_limit")
    arb = arb_stats(0)
    assert arb.query_live_bytes == 0 and arb.store_pinned_bytes == 0, arb
print("AUTO_WARM_ALP_OK")
"""
    )
    res_auto = _run_isolated_python(script_auto, timeout=180)
    assert res_auto.returncode == 0, f"stdout:\n{res_auto.stdout}\nstderr:\n{res_auto.stderr}"
    assert "AUTO_WARM_ALP_OK" in res_auto.stdout
