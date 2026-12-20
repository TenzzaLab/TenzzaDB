# SPDX-License-Identifier: Apache-2.0
"""Direct ctypes C ABI tests for Milestone M2 subsystems in libtenzza_engine.so.

Covers:
  1. MemoryArbitrator (query-scoped slab reuse, budget override, 3-tier reclamation)
  2. HostSpillManager (device->host spill out, zero overwrite, restore, release zero-leak)
  3. TransientDict (VARCHAR_DICT_TRANSIENT chained transforms, zero-copy d_dict_codes,
     canonicalization, UTF-8 substring, and flat materialization parity)
  4. Native Nested & Fixed-Vector Primitives (LIST<DOUBLE>, STRUCT(i INT, f FLOAT),
     MAP(VARCHAR, DOUBLE), FIXED_VECTOR FLOAT[4] gather with exact IEEE-754 bit
     preservation, canonical sort-key total order, deterministic hashing, and zero leak)
  5. GpuProfiler (zero-event disabled fast path vs enabled GPU span & node recording)
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tenzza._probe import find_engine_library, is_gpu_available  # noqa: E402
from tests.c_abi.engine_mem import EngineGpuMemory  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen M2 Enum Constants (engine/include/tenzza_{types,primitives_api,expr_api}.h)
# ---------------------------------------------------------------------------

TENZZA_OK = 0

# TenzzaDType
TENZZA_DTYPE_I8 = 0
TENZZA_DTYPE_I16 = 1
TENZZA_DTYPE_I32 = 2
TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_U8 = 4
TENZZA_DTYPE_U16 = 5
TENZZA_DTYPE_U32 = 6
TENZZA_DTYPE_U64 = 7
TENZZA_DTYPE_F32 = 8
TENZZA_DTYPE_F64 = 9
TENZZA_DTYPE_BOOL = 10
TENZZA_DTYPE_VARCHAR = 11
TENZZA_DTYPE_I128 = 12
TENZZA_DTYPE_LIST = 13
TENZZA_DTYPE_STRUCT = 14
TENZZA_DTYPE_MAP = 15
TENZZA_DTYPE_FIXED_VECTOR = 16

# TenzzaColumnStorageKind
TENZZA_STORAGE_FLAT = 0
TENZZA_STORAGE_FIXED_COMP_REF = 1
TENZZA_STORAGE_VARCHAR_NATIVE_REF = 2
TENZZA_STORAGE_VARCHAR_DICT_REF = 3
TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT = 4
TENZZA_STORAGE_NESTED_LIST = 5
TENZZA_STORAGE_NESTED_STRUCT = 6
TENZZA_STORAGE_NESTED_MAP = 7
TENZZA_STORAGE_FIXED_VECTOR = 8

# TenzzaMemoryPoolClass
TENZZA_MEM_POOL_STORE = 0
TENZZA_MEM_POOL_QUERY = 1
TENZZA_MEM_POOL_SCRATCH = 2
TENZZA_MEM_POOL_SPILL_HOST = 3

# TenzzaSpillTier
TENZZA_SPILL_TIER_NONE = 0
TENZZA_SPILL_TIER_PINNED_HOST = 1
TENZZA_SPILL_TIER_NVME_TMP = 2

# TenzzaProfilerSpanKind
TENZZA_PROF_SPAN_KERNEL = 0
TENZZA_PROF_SPAN_H2D = 1
TENZZA_PROF_SPAN_D2H = 2
TENZZA_PROF_SPAN_ALLOC = 3
TENZZA_PROF_SPAN_SYNC = 4

# TenzzaTransientDictOpKind
TENZZA_TDICT_OP_IDENTITY = 0
TENZZA_TDICT_OP_LOWER_ASCII = 1
TENZZA_TDICT_OP_UPPER_ASCII = 2
TENZZA_TDICT_OP_TRIM_WS = 3
TENZZA_TDICT_OP_LTRIM_WS = 4
TENZZA_TDICT_OP_RTRIM_WS = 5
TENZZA_TDICT_OP_SUBSTRING_UTF8 = 6
TENZZA_TDICT_OP_SUBSTRING_ASCII = 7


# ---------------------------------------------------------------------------
# Frozen M2 ctypes Struct Mirrors
# ---------------------------------------------------------------------------


class TenzzaColumnView(ctypes.Structure):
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


class TenzzaMemoryArbitratorStats(ctypes.Structure):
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


class TenzzaSpillHandle(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
        ("device_id", ctypes.c_int32),
        ("tier", ctypes.c_uint32),
    ]


class TenzzaProfilerNodeRecord(ctypes.Structure):
    _fields_ = [
        ("node_id", ctypes.c_uint32),
        ("parent_node_id", ctypes.c_uint32),
        ("op_name", ctypes.c_char * 48),
        ("chosen_variant", ctypes.c_char * 64),
        ("fallback_or_miss_reason", ctypes.c_char * 96),
        ("gpu_kernel_ms", ctypes.c_double),
        ("h2d_ms", ctypes.c_double),
        ("d2h_ms", ctypes.c_double),
        ("alloc_ms", ctypes.c_double),
        ("sync_wait_ms", ctypes.c_double),
        ("host_ms", ctypes.c_double),
        ("rows_in", ctypes.c_uint64),
        ("rows_out", ctypes.c_uint64),
        ("est_ndv", ctypes.c_uint64),
        ("actual_ndv", ctypes.c_uint64),
        ("peak_scratch_bytes", ctypes.c_uint64),
        ("spill_bytes", ctypes.c_uint64),
        ("rg_pruned", ctypes.c_uint32),
        ("rg_total", ctypes.c_uint32),
    ]


class TenzzaTransientDictOpDesc(ctypes.Structure):
    _fields_ = [
        ("op_kind", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("param0", ctypes.c_int64),
        ("param1", ctypes.c_int64),
    ]


assert ctypes.sizeof(TenzzaColumnView) == 160
assert ctypes.sizeof(TenzzaMemoryArbitratorStats) == 144
assert ctypes.sizeof(TenzzaSpillHandle) == 24
assert ctypes.sizeof(TenzzaProfilerNodeRecord) == 320
assert ctypes.sizeof(TenzzaTransientDictOpDesc) == 24


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _pack_valid_bits(valid_bools: list[bool] | np.ndarray) -> np.ndarray:
    arr = np.asarray(valid_bools, dtype=np.bool_)
    n = len(arr)
    num_words = (n + 63) // 64
    if num_words == 0:
        return np.zeros(0, dtype=np.uint64)
    padded = np.zeros(num_words * 64, dtype=np.uint8)
    padded[:n] = arr.astype(np.uint8)
    return np.packbits(padded, bitorder="little").view(np.uint64)


def _unpack_valid_bits(words: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    return np.unpackbits(words.view(np.uint8), bitorder="little")[:n].astype(np.bool_)


def _f64_bits(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _upload_flat_varchar(
    mem: EngineGpuMemory, values: list[str | None]
) -> TenzzaColumnView:
    n = len(values)
    offs = np.zeros(n + 1, dtype=np.uint32)
    lens = np.zeros(n, dtype=np.uint32)
    valid = np.ones(n, dtype=np.bool_)
    chunks: list[bytes] = []
    cursor = 0
    for idx, item in enumerate(values):
        offs[idx] = cursor
        if item is None:
            valid[idx] = False
            lens[idx] = 0
        else:
            raw = item.encode("utf-8")
            chunks.append(raw)
            lens[idx] = len(raw)
            cursor += len(raw)
    offs[n] = cursor
    blob = np.frombuffer(b"".join(chunks), dtype=np.uint8)

    view = TenzzaColumnView()
    view.d_data = mem.upload(blob) if blob.size > 0 else mem.alloc(1, fill_byte=0)
    view.d_offs = mem.upload(offs)
    view.d_lens = mem.upload(lens) if n > 0 else 0
    has_nulls = not bool(np.all(valid))
    if has_nulls:
        view.d_valid_bits = mem.upload(_pack_valid_bits(valid))
        view.has_nulls = 1
    else:
        view.d_valid_bits = 0
        view.has_nulls = 0
    view.row_count = n
    view.byte_count = cursor
    view.dtype = TENZZA_DTYPE_VARCHAR
    view.storage_kind = TENZZA_STORAGE_FLAT
    return view


def _download_flat_varchar_bytes(
    mem: EngineGpuMemory, view: TenzzaColumnView
) -> list[bytes | None]:
    n = int(view.row_count)
    if n == 0:
        return []
    if view.d_valid_bits:
        nwords = (n + 63) // 64
        valid = _unpack_valid_bits(mem.download(int(view.d_valid_bits), nwords, np.uint64), n)
    else:
        valid = np.ones(n, dtype=np.bool_)

    offs = mem.download(int(view.d_offs), n + 1, np.uint32) if view.d_offs else None
    lens = mem.download(int(view.d_lens), n, np.uint32) if view.d_lens else None
    total_bytes = int(view.byte_count)
    if total_bytes == 0 and offs is not None:
        total_bytes = int(offs[n])
    raw_bytes = (
        mem.download(int(view.d_data), total_bytes, np.uint8).tobytes()
        if (total_bytes > 0 and view.d_data)
        else b""
    )

    out: list[bytes | None] = []
    for i in range(n):
        if not bool(valid[i]):
            out.append(None)
            continue
        start = int(offs[i]) if offs is not None else 0
        length = int(lens[i]) if lens is not None else (int(offs[i + 1]) - start)
        out.append(raw_bytes[start : start + length])
    return out


def _download_flat_varchar_str(
    mem: EngineGpuMemory, view: TenzzaColumnView
) -> list[str | None]:
    raw = _download_flat_varchar_bytes(mem, view)
    return [None if item is None else item.decode("utf-8") for item in raw]


def _free_unique_device_ptrs(
    lib: ctypes.CDLL,
    ptrs: list[int | None],
    protected: set[int],
    device_id: int = 0,
) -> None:
    freed: set[int] = set()
    for raw_ptr in ptrs:
        addr = int(raw_ptr or 0)
        if addr == 0 or addr in protected or addr in freed:
            continue
        freed.add(addr)
        rc = lib.tenzza_device_free(ctypes.c_void_p(addr), device_id)
        assert rc == 0, f"tenzza_device_free({addr:#x}) failed with rc={rc}"


def _vram_live_bytes(lib: ctypes.CDLL) -> int:
    live = ctypes.c_uint64(0)
    peak = ctypes.c_uint64(0)
    rc = lib.tenzza_device_vram_stats(ctypes.byref(live), ctypes.byref(peak))
    assert rc == 0, f"tenzza_device_vram_stats failed with rc={rc}"
    return int(live.value)


def _bind_m2_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    # Device stats
    lib.tenzza_device_vram_stats.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.tenzza_device_vram_stats.restype = ctypes.c_int32

    # MemoryArbitrator (7 symbols)
    lib.tenzza_mem_begin_query.argtypes = [
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.tenzza_mem_begin_query.restype = ctypes.c_int32

    lib.tenzza_mem_end_query.argtypes = [ctypes.c_uint64]
    lib.tenzza_mem_end_query.restype = ctypes.c_int32

    lib.tenzza_mem_alloc_for_query.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32,
    ]
    lib.tenzza_mem_alloc_for_query.restype = ctypes.c_int32

    lib.tenzza_mem_free_for_query.argtypes = [
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tenzza_mem_free_for_query.restype = ctypes.c_int32

    lib.tenzza_mem_arbitrator_stats.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(TenzzaMemoryArbitratorStats),
    ]
    lib.tenzza_mem_arbitrator_stats.restype = ctypes.c_int32

    lib.tenzza_mem_set_budget.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    lib.tenzza_mem_set_budget.restype = ctypes.c_int32

    lib.tenzza_mem_reclaim.argtypes = [
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.tenzza_mem_reclaim.restype = ctypes.c_int32

    # HostSpillManager (3 symbols)
    lib.tenzza_host_spill_out.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.POINTER(TenzzaSpillHandle),
    ]
    lib.tenzza_host_spill_out.restype = ctypes.c_int32

    lib.tenzza_host_spill_in.argtypes = [
        ctypes.POINTER(TenzzaSpillHandle),
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tenzza_host_spill_in.restype = ctypes.c_int32

    lib.tenzza_host_spill_release.argtypes = [ctypes.POINTER(TenzzaSpillHandle)]
    lib.tenzza_host_spill_release.restype = ctypes.c_int32

    # TransientDict (3 symbols)
    lib.tenzza_expr_eval_transient_dict_string.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(TenzzaTransientDictOpDesc),
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tenzza_expr_eval_transient_dict_string.restype = ctypes.c_int32

    lib.tenzza_dict_canonicalize.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_dict_canonicalize.restype = ctypes.c_int32

    lib.tenzza_dict_materialize_flat.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_dict_materialize_flat.restype = ctypes.c_int32

    # Native Nested Primitives (4 symbols)
    lib.tenzza_prim_gather_nested_column.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_prim_gather_nested_column.restype = ctypes.c_int32

    lib.tenzza_prim_free_nested_column.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_prim_free_nested_column.restype = None

    lib.tenzza_prim_nested_encode_sort_key.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_prim_nested_encode_sort_key.restype = ctypes.c_int32

    lib.tenzza_prim_hash_nested_column.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tenzza_prim_hash_nested_column.restype = ctypes.c_int32

    # GpuProfiler (9 symbols)
    lib.tenzza_profiler_set_enabled.argtypes = [ctypes.c_int32]
    lib.tenzza_profiler_set_enabled.restype = ctypes.c_int32

    lib.tenzza_profiler_is_enabled.argtypes = []
    lib.tenzza_profiler_is_enabled.restype = ctypes.c_int32

    lib.tenzza_profiler_begin_query.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    lib.tenzza_profiler_begin_query.restype = ctypes.c_int32

    lib.tenzza_profiler_end_query.argtypes = [ctypes.c_uint64, ctypes.c_int32]
    lib.tenzza_profiler_end_query.restype = ctypes.c_int32

    lib.tenzza_profiler_record_node.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(TenzzaProfilerNodeRecord),
    ]
    lib.tenzza_profiler_record_node.restype = ctypes.c_int32

    lib.tenzza_profiler_begin_gpu_span.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.tenzza_profiler_begin_gpu_span.restype = ctypes.c_int32

    lib.tenzza_profiler_end_gpu_span.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.tenzza_profiler_end_gpu_span.restype = ctypes.c_int32

    lib.tenzza_profiler_get_nodes.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(TenzzaProfilerNodeRecord),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.tenzza_profiler_get_nodes.restype = ctypes.c_int32

    lib.tenzza_profiler_destroy.argtypes = [ctypes.c_uint64]
    lib.tenzza_profiler_destroy.restype = ctypes.c_int32

    return lib


@pytest.fixture(scope="module")
def m2_lib():
    lib_path = find_engine_library()
    if lib_path is None or not lib_path.is_file():
        pytest.skip("libtenzza_engine shared library not built")
    if not is_gpu_available(0):
        pytest.skip("GPU device 0 unavailable for M2 C ABI tests")
    lib = ctypes.CDLL(str(lib_path))
    return _bind_m2_abi(lib)


@pytest.fixture()
def gpu_mem(m2_lib):
    mem = EngineGpuMemory(m2_lib, device_id=0)
    try:
        yield mem
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 0. Pure-CPU ABI Layout & Zero-Torch Contract
# ---------------------------------------------------------------------------


def test_m2_abi_struct_layouts_pure_cpu() -> None:
    """Verify exact frozen M2 C11 struct sizes, offsets, and zero-torch runtime."""
    assert "torch" not in sys.modules
    assert ctypes.sizeof(TenzzaColumnView) == 160
    assert TenzzaColumnView.d_dict_codes.offset == 104
    assert TenzzaColumnView.dict_cardinality.offset == 112
    assert TenzzaColumnView.dict_is_canonical.offset == 116
    assert TenzzaColumnView.dict_is_sorted_lex.offset == 117
    assert TenzzaColumnView.nested_num_children.offset == 118
    assert TenzzaColumnView.nested_children.offset == 120
    assert TenzzaColumnView.d_dict_valid_bits.offset == 128
    assert TenzzaColumnView.fixed_vec_dim.offset == 136
    assert TenzzaColumnView.fixed_vec_elem_dtype.offset == 140
    assert TenzzaColumnView.nested_schema_hash.offset == 144
    assert TenzzaColumnView._reserved_m2.offset == 152

    assert ctypes.sizeof(TenzzaMemoryArbitratorStats) == 144
    assert ctypes.sizeof(TenzzaSpillHandle) == 24
    assert ctypes.sizeof(TenzzaProfilerNodeRecord) == 320
    assert ctypes.sizeof(TenzzaTransientDictOpDesc) == 24


# ---------------------------------------------------------------------------
# 1. MemoryArbitrator C ABI Tests
# ---------------------------------------------------------------------------


def test_memory_arbitrator_query_slab_reuse(m2_lib, gpu_mem: EngineGpuMemory) -> None:
    """Steady-state query replay must reuse slabs without new driver allocations."""
    assert "torch" not in sys.modules
    slab_sizes = [1 << 20, 2 << 20, 1 << 20]

    def _run_query_cycle() -> None:
        qid = ctypes.c_uint64(0)
        rc = m2_lib.tenzza_mem_begin_query(0, 64 << 20, ctypes.byref(qid))
        assert rc == TENZZA_OK and qid.value != 0
        ptrs: list[int] = []
        try:
            for sz in slab_sizes:
                ptr = ctypes.c_void_p(0)
                rc = m2_lib.tenzza_mem_alloc_for_query(
                    qid.value, sz, TENZZA_MEM_POOL_QUERY, ctypes.byref(ptr), 0
                )
                assert rc == TENZZA_OK and int(ptr.value or 0) != 0
                addr = int(ptr.value)
                ptrs.append(addr)
                gpu_mem.memset(addr, 0x5A, min(sz, 4096))
        finally:
            for addr in reversed(ptrs):
                rc = m2_lib.tenzza_mem_free_for_query(qid.value, ctypes.c_void_p(addr), 0)
                assert rc == TENZZA_OK
            rc = m2_lib.tenzza_mem_end_query(qid.value)
            assert rc == TENZZA_OK

    # Warm cycle seeds the query slab pool.
    _run_query_cycle()
    st_warm = TenzzaMemoryArbitratorStats()
    assert m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_warm)) == TENZZA_OK
    assert st_warm.total_vram_bytes > 0
    assert st_warm.effective_budget_bytes > 0
    assert st_warm.query_live_bytes == 0

    # Steady-state replay must reuse cached slabs with flat driver_alloc_count.
    _run_query_cycle()
    st_replay = TenzzaMemoryArbitratorStats()
    assert m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_replay)) == TENZZA_OK
    assert st_replay.query_live_bytes == 0
    assert st_replay.slab_reuse_count >= st_warm.slab_reuse_count + len(slab_sizes), (
        f"Expected slab reuse to increase by >= {len(slab_sizes)}: "
        f"warm={st_warm.slab_reuse_count}, replay={st_replay.slab_reuse_count}"
    )
    assert st_replay.driver_alloc_count == st_warm.driver_alloc_count, (
        f"Unexpected driver allocations on steady-state replay: "
        f"warm={st_warm.driver_alloc_count}, replay={st_replay.driver_alloc_count}"
    )


def test_memory_arbitrator_budget_override_and_reclaim(
    m2_lib, gpu_mem: EngineGpuMemory
) -> None:
    """Verify runtime VRAM budget override, 3-tier reclamation, and auto-budget reset."""
    budget_256m = 256 << 20
    try:
        assert m2_lib.tenzza_mem_set_budget(0, budget_256m) == TENZZA_OK
        st_budget = TenzzaMemoryArbitratorStats()
        assert m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_budget)) == TENZZA_OK
        assert 0 < st_budget.effective_budget_bytes <= budget_256m

        # Seed idle cached slabs then trigger reclamation.
        qid = ctypes.c_uint64(0)
        assert m2_lib.tenzza_mem_begin_query(0, 16 << 20, ctypes.byref(qid)) == TENZZA_OK
        ptr = ctypes.c_void_p(0)
        try:
            assert (
                m2_lib.tenzza_mem_alloc_for_query(
                    qid.value, 4 << 20, TENZZA_MEM_POOL_QUERY, ctypes.byref(ptr), 0
                )
                == TENZZA_OK
            )
            gpu_mem.memset(int(ptr.value), 0xAB, 4096)
        finally:
            if ptr.value:
                assert (
                    m2_lib.tenzza_mem_free_for_query(qid.value, ptr, 0) == TENZZA_OK
                )
            assert m2_lib.tenzza_mem_end_query(qid.value) == TENZZA_OK

        st_before_reclaim = TenzzaMemoryArbitratorStats()
        assert (
            m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_before_reclaim))
            == TENZZA_OK
        )

        freed = ctypes.c_uint64(0)
        rc = m2_lib.tenzza_mem_reclaim(0, 2 << 20, ctypes.byref(freed))
        assert rc == TENZZA_OK
        assert freed.value >= 0

        st_after_reclaim = TenzzaMemoryArbitratorStats()
        assert (
            m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_after_reclaim))
            == TENZZA_OK
        )
        assert st_after_reclaim.reclaim_tier1_count >= st_before_reclaim.reclaim_tier1_count
        assert st_after_reclaim.query_live_bytes == 0
    finally:
        # Always restore automatic budget selection (0 = auto).
        assert m2_lib.tenzza_mem_set_budget(0, 0) == TENZZA_OK


# ---------------------------------------------------------------------------
# 2. HostSpillManager C ABI Tests
# ---------------------------------------------------------------------------


def test_host_spill_manager_roundtrip_and_zero_leak(
    m2_lib, gpu_mem: EngineGpuMemory
) -> None:
    """Spill out -> zero device buffer -> spill in -> byte-exact match -> release zero-leak."""
    rng = np.random.default_rng(20261220)
    payload = rng.integers(0, (1 << 63) - 1, size=32_768, dtype=np.uint64)
    nbytes = int(payload.nbytes)
    d_buf = gpu_mem.upload(payload)

    st_before = TenzzaMemoryArbitratorStats()
    assert m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_before)) == TENZZA_OK

    handle = TenzzaSpillHandle()
    released = False
    try:
        rc = m2_lib.tenzza_host_spill_out(
            ctypes.c_void_p(d_buf), nbytes, 0, ctypes.byref(handle)
        )
        assert rc == TENZZA_OK
        assert handle.id != 0
        assert handle.bytes == nbytes
        assert handle.tier in (TENZZA_SPILL_TIER_PINNED_HOST, TENZZA_SPILL_TIER_NVME_TMP)

        st_spilled = TenzzaMemoryArbitratorStats()
        assert m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_spilled)) == TENZZA_OK
        assert st_spilled.host_spill_live_bytes >= st_before.host_spill_live_bytes + nbytes
        assert st_spilled.spill_out_bytes_total >= st_before.spill_out_bytes_total + nbytes

        # Wipe device buffer with zeros and verify wipe before restoring.
        gpu_mem.memset(d_buf, 0, nbytes)
        wiped = gpu_mem.download(d_buf, payload.shape, np.uint64)
        assert int(np.count_nonzero(wiped)) == 0

        # Restore from host spill and assert byte-exact parity.
        rc = m2_lib.tenzza_host_spill_in(ctypes.byref(handle), ctypes.c_void_p(d_buf), 0)
        assert rc == TENZZA_OK
        restored = gpu_mem.download(d_buf, payload.shape, np.uint64)
        assert np.array_equal(restored, payload), "HostSpill round-trip corrupted payload bytes"

        st_restored = TenzzaMemoryArbitratorStats()
        assert m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_restored)) == TENZZA_OK
        assert st_restored.spill_in_bytes_total >= st_before.spill_in_bytes_total + nbytes

        rc = m2_lib.tenzza_host_spill_release(ctypes.byref(handle))
        assert rc == TENZZA_OK
        released = True
    finally:
        if handle.id != 0 and not released:
            m2_lib.tenzza_host_spill_release(ctypes.byref(handle))

    st_final = TenzzaMemoryArbitratorStats()
    assert m2_lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(st_final)) == TENZZA_OK
    assert st_final.host_spill_live_bytes == st_before.host_spill_live_bytes


# ---------------------------------------------------------------------------
# 3. TransientDict (VARCHAR_DICT_TRANSIENT) C ABI Tests
# ---------------------------------------------------------------------------


def _build_transient_dict_view(
    mem: EngineGpuMemory,
    dict_entries: list[str],
    row_codes: list[int],
    row_valid: list[bool] | None = None,
    *,
    is_canonical: int = 1,
) -> TenzzaColumnView:
    dict_flat = _upload_flat_varchar(mem, dict_entries)
    codes_np = np.asarray(row_codes, dtype=np.uint32)
    n = len(row_codes)

    view = TenzzaColumnView()
    view.d_data = dict_flat.d_data
    view.d_offs = dict_flat.d_offs
    view.d_lens = dict_flat.d_lens
    view.byte_count = dict_flat.byte_count
    view.row_count = n
    view.dtype = TENZZA_DTYPE_VARCHAR
    view.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT
    view.d_dict_codes = mem.upload(codes_np)
    view.dict_cardinality = len(dict_entries)
    view.dict_is_canonical = is_canonical
    view.dict_is_sorted_lex = 0
    if row_valid is not None and not all(row_valid):
        view.d_valid_bits = mem.upload(_pack_valid_bits(row_valid))
        view.has_nulls = 1
    else:
        view.d_valid_bits = 0
        view.has_nulls = 0
    return view


def test_transient_dict_trim_upper_canonicalize_and_materialize(
    m2_lib, gpu_mem: EngineGpuMemory
) -> None:
    """Chained TRIM+UPPER shares d_dict_codes zero-copy, canonicalizes duplicates, and matches oracle."""
    dict_entries = [
        "  hello  ",
        "HELLO",
        " hello ",
        "  World ",
        "WORLD",
        "foo",
        "FOO",
        "bar",
    ]
    row_codes = [0, 1, 2, 3, 4, 5, 6, 7, 0, 3, 2, 7]
    row_valid = [True, True, True, True, False, True, True, True, True, False, True, True]
    expected = [
        None if not ok else dict_entries[code].strip().upper()
        for code, ok in zip(row_codes, row_valid)
    ]

    src = _build_transient_dict_view(gpu_mem, dict_entries, row_codes, row_valid)
    protected = set(gpu_mem._ptrs)

    ops = (TenzzaTransientDictOpDesc * 2)()
    ops[0].op_kind = TENZZA_TDICT_OP_TRIM_WS
    ops[1].op_kind = TENZZA_TDICT_OP_UPPER_ASCII

    mid = TenzzaColumnView()
    owns_codes = ctypes.c_uint8(255)
    canon = TenzzaColumnView()
    flat_mid = TenzzaColumnView()
    flat_canon = TenzzaColumnView()
    direct_canon = TenzzaColumnView()
    direct_owns = ctypes.c_uint8(255)
    flat_direct = TenzzaColumnView()

    try:
        # 1. Non-canonical chained transform: must share d_dict_codes zero-copy.
        rc = m2_lib.tenzza_expr_eval_transient_dict_string(
            ctypes.byref(src), ops, 2, 0, ctypes.byref(mid), ctypes.byref(owns_codes), 0
        )
        assert rc == TENZZA_OK
        assert mid.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT
        assert mid.row_count == len(row_codes)
        assert int(mid.d_dict_codes or 0) == int(src.d_dict_codes or 0), (
            "Expected zero-copy d_dict_codes sharing on VARCHAR_DICT_TRANSIENT transform"
        )
        assert owns_codes.value == 0

        rc = m2_lib.tenzza_dict_materialize_flat(
            ctypes.byref(mid), ctypes.byref(flat_mid), 0
        )
        assert rc == TENZZA_OK
        assert _download_flat_varchar_str(gpu_mem, flat_mid) == expected

        # 2. Explicit canonicalization collapses 8 -> 4 unique entries.
        rc = m2_lib.tenzza_dict_canonicalize(ctypes.byref(mid), ctypes.byref(canon), 0)
        assert rc == TENZZA_OK
        assert canon.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT
        assert canon.dict_is_canonical == 1
        assert canon.dict_cardinality == 4, (
            f"Expected 4 canonical dict entries (HELLO, WORLD, FOO, BAR), got {canon.dict_cardinality}"
        )

        rc = m2_lib.tenzza_dict_materialize_flat(
            ctypes.byref(canon), ctypes.byref(flat_canon), 0
        )
        assert rc == TENZZA_OK
        assert _download_flat_varchar_str(gpu_mem, flat_canon) == expected

        # 3. Direct canonicalize=1 path produces identical canonical output.
        rc = m2_lib.tenzza_expr_eval_transient_dict_string(
            ctypes.byref(src),
            ops,
            2,
            1,
            ctypes.byref(direct_canon),
            ctypes.byref(direct_owns),
            0,
        )
        assert rc == TENZZA_OK
        assert direct_canon.dict_is_canonical == 1
        assert direct_canon.dict_cardinality == 4
        rc = m2_lib.tenzza_dict_materialize_flat(
            ctypes.byref(direct_canon), ctypes.byref(flat_direct), 0
        )
        assert rc == TENZZA_OK
        assert _download_flat_varchar_str(gpu_mem, flat_direct) == expected
    finally:
        out_views = (mid, canon, flat_mid, flat_canon, direct_canon, flat_direct)
        ptrs: list[int | None] = []
        for view in out_views:
            ptrs.extend(
                [
                    view.d_data,
                    view.d_offs,
                    view.d_lens,
                    view.d_valid_bits,
                    view.d_dict_codes,
                    view.d_dict_valid_bits,
                ]
            )
        _free_unique_device_ptrs(m2_lib, ptrs, protected)


def test_transient_dict_substring_utf8_and_materialize(
    m2_lib, gpu_mem: EngineGpuMemory
) -> None:
    """Verify UTF-8 codepoint SUBSTRING over VARCHAR_DICT_TRANSIENT with flat materialization."""
    dict_entries = [
        "  café_1234  ",
        "日本語テスト",
        "  αβγδ_xyz ",
        "short",
        "",
    ]
    row_codes = [0, 1, 2, 3, 4, 1, 0]
    row_valid = [True, True, True, False, True, True, True]
    expected = [
        None if not ok else dict_entries[c].strip()[1:5]
        for c, ok in zip(row_codes, row_valid)
    ]

    src = _build_transient_dict_view(gpu_mem, dict_entries, row_codes, row_valid)
    protected = set(gpu_mem._ptrs)

    ops = (TenzzaTransientDictOpDesc * 2)()
    ops[0].op_kind = TENZZA_TDICT_OP_TRIM_WS
    ops[1].op_kind = TENZZA_TDICT_OP_SUBSTRING_UTF8
    ops[1].param0 = 2  # SQL 1-based start position
    ops[1].param1 = 4  # 4 UTF-8 codepoints

    dst = TenzzaColumnView()
    owns_codes = ctypes.c_uint8(0)
    flat = TenzzaColumnView()
    try:
        rc = m2_lib.tenzza_expr_eval_transient_dict_string(
            ctypes.byref(src), ops, 2, 0, ctypes.byref(dst), ctypes.byref(owns_codes), 0
        )
        assert rc == TENZZA_OK
        assert dst.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT
        assert int(dst.d_dict_codes or 0) == int(src.d_dict_codes or 0)
        assert owns_codes.value == 0

        rc = m2_lib.tenzza_dict_materialize_flat(ctypes.byref(dst), ctypes.byref(flat), 0)
        assert rc == TENZZA_OK
        assert _download_flat_varchar_str(gpu_mem, flat) == expected
    finally:
        ptrs: list[int | None] = []
        for view in (dst, flat):
            ptrs.extend(
                [
                    view.d_data,
                    view.d_offs,
                    view.d_lens,
                    view.d_valid_bits,
                    view.d_dict_codes,
                    view.d_dict_valid_bits,
                ]
            )
        _free_unique_device_ptrs(m2_lib, ptrs, protected)


# ---------------------------------------------------------------------------
# 4. Native Nested & Fixed-Vector Primitives C ABI Tests
# ---------------------------------------------------------------------------


def _build_list_f64_view(
    mem: EngineGpuMemory,
    lists: list[list[float | None] | None],
) -> tuple[TenzzaColumnView, ctypes.Array]:
    n = len(lists)
    offs = np.zeros(n + 1, dtype=np.uint32)
    parent_valid = np.ones(n, dtype=np.bool_)
    elem_vals: list[float] = []
    elem_valid: list[bool] = []
    cursor = 0
    for idx, item in enumerate(lists):
        offs[idx] = cursor
        if item is None:
            parent_valid[idx] = False
        else:
            for elem in item:
                if elem is None:
                    elem_vals.append(0.0)
                    elem_valid.append(False)
                else:
                    elem_vals.append(float(elem))
                    elem_valid.append(True)
                cursor += 1
    offs[n] = cursor

    child_arr = (TenzzaColumnView * 1)()
    vals_np = np.asarray(elem_vals, dtype=np.float64)
    child_arr[0].d_data = mem.upload(vals_np) if vals_np.size > 0 else mem.alloc(8, fill_byte=0)
    child_has_nulls = not all(elem_valid)
    child_arr[0].d_valid_bits = mem.upload(_pack_valid_bits(elem_valid)) if child_has_nulls else 0
    child_arr[0].has_nulls = 1 if child_has_nulls else 0
    child_arr[0].row_count = len(elem_vals)
    child_arr[0].dtype = TENZZA_DTYPE_F64
    child_arr[0].storage_kind = TENZZA_STORAGE_FLAT

    parent = TenzzaColumnView()
    parent.d_offs = mem.upload(offs)
    parent_has_nulls = not bool(np.all(parent_valid))
    parent.d_valid_bits = mem.upload(_pack_valid_bits(parent_valid)) if parent_has_nulls else 0
    parent.has_nulls = 1 if parent_has_nulls else 0
    parent.row_count = n
    parent.dtype = TENZZA_DTYPE_LIST
    parent.storage_kind = TENZZA_STORAGE_NESTED_LIST
    parent.nested_num_children = 1
    parent.nested_children = ctypes.addressof(child_arr)
    return parent, child_arr


def _download_list_f64(
    mem: EngineGpuMemory, view: TenzzaColumnView
) -> list[list[float | None] | None]:
    n = int(view.row_count)
    offs = mem.download(int(view.d_offs), n + 1, np.uint32)
    if view.d_valid_bits:
        p_valid = _unpack_valid_bits(
            mem.download(int(view.d_valid_bits), (n + 63) // 64, np.uint64), n
        )
    else:
        p_valid = np.ones(n, dtype=np.bool_)

    assert view.nested_num_children == 1 and view.nested_children
    child = ctypes.cast(view.nested_children, ctypes.POINTER(TenzzaColumnView))[0]
    m = int(child.row_count)
    c_vals = mem.download(int(child.d_data), m, np.float64) if (m > 0 and child.d_data) else np.zeros(0, dtype=np.float64)
    if m > 0 and child.d_valid_bits:
        c_valid = _unpack_valid_bits(
            mem.download(int(child.d_valid_bits), (m + 63) // 64, np.uint64), m
        )
    else:
        c_valid = np.ones(m, dtype=np.bool_)

    out: list[list[float | None] | None] = []
    for i in range(n):
        if not bool(p_valid[i]):
            out.append(None)
            continue
        start, end = int(offs[i]), int(offs[i + 1])
        out.append(
            [None if not bool(c_valid[j]) else float(c_vals[j]) for j in range(start, end)]
        )
    return out


def test_nested_gather_list_double_ieee754_and_zero_leak(
    m2_lib, gpu_mem: EngineGpuMemory
) -> None:
    """Gather LIST<DOUBLE> preserving exact IEEE-754 bits (-0.0, +0.0, NaN, NULLs) with 0 leak."""
    lists: list[list[float | None] | None] = [
        [-0.0, 0.0, float("nan")],
        None,
        [],
        [1.5, None, -0.0, float("-inf"), float("inf")],
    ]
    src, _keepalive_child = _build_list_f64_view(gpu_mem, lists)
    gather_ids = np.array([3, 0, -1, 2, 1, 0], dtype=np.int32)
    d_ids = gpu_mem.upload(gather_ids)

    live_before = _vram_live_bytes(m2_lib)
    dst = TenzzaColumnView()
    try:
        rc = m2_lib.tenzza_prim_gather_nested_column(
            ctypes.byref(src), ctypes.c_void_p(d_ids), len(gather_ids), 1, ctypes.byref(dst), 0
        )
        assert rc == TENZZA_OK
        assert dst.row_count == len(gather_ids)
        assert dst.storage_kind == TENZZA_STORAGE_NESTED_LIST

        got = _download_list_f64(gpu_mem, dst)
        assert got[2] is None  # -1 sentinel -> NULL list
        assert got[3] == []
        assert got[4] is None  # original NULL list

        # Exact IEEE-754 sign-bit preservation on row 0 (gathered from lists[3])
        assert got[0] is not None and len(got[0]) == 5
        assert got[0][0] == 1.5
        assert got[0][1] is None
        assert got[0][2] == 0.0 and math.copysign(1.0, got[0][2]) == -1.0
        assert math.isinf(got[0][3]) and got[0][3] < 0
        assert math.isinf(got[0][4]) and got[0][4] > 0

        # Exact IEEE-754 preservation on duplicated rows 1 and 5 (gathered from lists[0])
        for row_idx in (1, 5):
            row_val = got[row_idx]
            assert row_val is not None and len(row_val) == 3
            assert row_val[0] == 0.0 and math.copysign(1.0, row_val[0]) == -1.0
            assert row_val[1] == 0.0 and math.copysign(1.0, row_val[1]) == 1.0
            assert math.isnan(row_val[2])
    finally:
        m2_lib.tenzza_prim_free_nested_column(ctypes.byref(dst), 0)

    gpu_mem.sync()
    assert _vram_live_bytes(m2_lib) == live_before


def test_nested_gather_struct_map_and_fixed_vector_ieee754(
    m2_lib, gpu_mem: EngineGpuMemory
) -> None:
    """Gather STRUCT(i INT, f FLOAT), MAP(VARCHAR, DOUBLE), and FIXED_VECTOR(FLOAT[4]) bit-exactly."""
    # --- A. STRUCT(i INT, f FLOAT) ---
    struct_i = np.array([10, 20, 30, 40], dtype=np.int32)
    struct_f = np.array([-0.0, 0.0, float("nan"), 3.25], dtype=np.float32)
    struct_parent_valid = [True, True, True, False]
    struct_f_valid = [True, True, True, True]

    s_children = (TenzzaColumnView * 2)()
    s_children[0].d_data = gpu_mem.upload(struct_i)
    s_children[0].row_count = 4
    s_children[0].dtype = TENZZA_DTYPE_I32
    s_children[0].storage_kind = TENZZA_STORAGE_FLAT

    s_children[1].d_data = gpu_mem.upload(struct_f)
    s_children[1].row_count = 4
    s_children[1].dtype = TENZZA_DTYPE_F32
    s_children[1].storage_kind = TENZZA_STORAGE_FLAT
    s_children[1].d_valid_bits = gpu_mem.upload(_pack_valid_bits(struct_f_valid))

    s_view = TenzzaColumnView()
    s_view.row_count = 4
    s_view.dtype = TENZZA_DTYPE_STRUCT
    s_view.storage_kind = TENZZA_STORAGE_NESTED_STRUCT
    s_view.d_valid_bits = gpu_mem.upload(_pack_valid_bits(struct_parent_valid))
    s_view.has_nulls = 1
    s_view.nested_num_children = 2
    s_view.nested_children = ctypes.addressof(s_children)

    # --- B. MAP(VARCHAR, DOUBLE) ---
    map_offs = np.array([0, 2, 2, 4, 4], dtype=np.uint32)
    map_parent_valid = [True, True, True, False]
    map_keys = _upload_flat_varchar(gpu_mem, ["neg_zero", "pos_zero", "nan_k", "null_v"])
    map_vals_np = np.array([-0.0, 0.0, float("nan"), 0.0], dtype=np.float64)
    map_vals_valid = [True, True, True, False]

    m_children = (TenzzaColumnView * 2)()
    m_children[0] = map_keys
    m_children[1].d_data = gpu_mem.upload(map_vals_np)
    m_children[1].d_valid_bits = gpu_mem.upload(_pack_valid_bits(map_vals_valid))
    m_children[1].has_nulls = 1
    m_children[1].row_count = 4
    m_children[1].dtype = TENZZA_DTYPE_F64
    m_children[1].storage_kind = TENZZA_STORAGE_FLAT

    m_view = TenzzaColumnView()
    m_view.d_offs = gpu_mem.upload(map_offs)
    m_view.d_valid_bits = gpu_mem.upload(_pack_valid_bits(map_parent_valid))
    m_view.has_nulls = 1
    m_view.row_count = 4
    m_view.dtype = TENZZA_DTYPE_MAP
    m_view.storage_kind = TENZZA_STORAGE_NESTED_MAP
    m_view.nested_num_children = 2
    m_view.nested_children = ctypes.addressof(m_children)

    # --- C. FIXED_VECTOR FLOAT[4] ---
    fv_vals = np.array(
        [
            [-0.0, 0.0, float("nan"), 1.5],
            [2.0, -3.5, 4.25, -0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    fv_valid = [True, True, False]
    fv_view = TenzzaColumnView()
    fv_view.d_data = gpu_mem.upload(fv_vals.reshape(-1))
    fv_view.d_valid_bits = gpu_mem.upload(_pack_valid_bits(fv_valid))
    fv_view.has_nulls = 1
    fv_view.row_count = 3
    fv_view.dtype = TENZZA_DTYPE_FIXED_VECTOR
    fv_view.storage_kind = TENZZA_STORAGE_FIXED_VECTOR
    fv_view.fixed_vec_dim = 4
    fv_view.fixed_vec_elem_dtype = TENZZA_DTYPE_F32

    ids_4 = gpu_mem.upload(np.array([2, 0, 3, -1, 1], dtype=np.int32))
    ids_3 = gpu_mem.upload(np.array([1, 0, -1, 2], dtype=np.int32))

    live_before = _vram_live_bytes(m2_lib)
    s_dst = TenzzaColumnView()
    m_dst = TenzzaColumnView()
    fv_dst = TenzzaColumnView()
    try:
        # Gather STRUCT
        assert (
            m2_lib.tenzza_prim_gather_nested_column(
                ctypes.byref(s_view), ctypes.c_void_p(ids_4), 5, 1, ctypes.byref(s_dst), 0
            )
            == TENZZA_OK
        )
        assert s_dst.nested_num_children == 2 and s_dst.nested_children
        sc = ctypes.cast(s_dst.nested_children, ctypes.POINTER(TenzzaColumnView))
        got_si = gpu_mem.download(int(sc[0].d_data), 5, np.int32)
        got_sf = gpu_mem.download(int(sc[1].d_data), 5, np.float32)
        got_sv = _unpack_valid_bits(gpu_mem.download(int(s_dst.d_valid_bits), 1, np.uint64), 5)
        assert got_sv.tolist() == [True, True, False, False, True]
        assert int(got_si[0]) == 30 and math.isnan(float(got_sf[0]))
        assert int(got_si[1]) == 10 and _f32_bits(float(got_sf[1])) == _f32_bits(-0.0)
        assert math.copysign(1.0, float(got_sf[1])) == -1.0
        assert int(got_si[4]) == 20 and math.copysign(1.0, float(got_sf[4])) == 1.0

        # Gather MAP(VARCHAR, DOUBLE)
        assert (
            m2_lib.tenzza_prim_gather_nested_column(
                ctypes.byref(m_view), ctypes.c_void_p(ids_4), 5, 1, ctypes.byref(m_dst), 0
            )
            == TENZZA_OK
        )
        assert m_dst.nested_num_children == 2 and m_dst.nested_children
        mc = ctypes.cast(m_dst.nested_children, ctypes.POINTER(TenzzaColumnView))
        got_moffs = gpu_mem.download(int(m_dst.d_offs), 6, np.uint32)
        got_mvalid = _unpack_valid_bits(gpu_mem.download(int(m_dst.d_valid_bits), 1, np.uint64), 5)
        assert got_mvalid.tolist() == [True, True, False, False, True]
        got_mkeys = _download_flat_varchar_str(gpu_mem, mc[0])
        total_kv = int(got_moffs[5])
        got_mvals = gpu_mem.download(int(mc[1].d_data), total_kv, np.float64)
        got_mval_valid = _unpack_valid_bits(
            gpu_mem.download(int(mc[1].d_valid_bits), (total_kv + 63) // 64, np.uint64),
            total_kv,
        )
        # Row 0 came from map[2]: {"nan_k": NaN, "null_v": NULL}
        s0, e0 = int(got_moffs[0]), int(got_moffs[1])
        assert got_mkeys[s0:e0] == ["nan_k", "null_v"]
        assert math.isnan(float(got_mvals[s0])) and bool(got_mval_valid[s0]) is True
        assert bool(got_mval_valid[s0 + 1]) is False
        # Row 1 came from map[0]: {"neg_zero": -0.0, "pos_zero": +0.0}
        s1, e1 = int(got_moffs[1]), int(got_moffs[2])
        assert got_mkeys[s1:e1] == ["neg_zero", "pos_zero"]
        assert _f64_bits(float(got_mvals[s1])) == _f64_bits(-0.0)
        assert math.copysign(1.0, float(got_mvals[s1])) == -1.0
        assert _f64_bits(float(got_mvals[s1 + 1])) == _f64_bits(0.0)
        assert math.copysign(1.0, float(got_mvals[s1 + 1])) == 1.0

        # Gather FIXED_VECTOR FLOAT[4]
        assert (
            m2_lib.tenzza_prim_gather_nested_column(
                ctypes.byref(fv_view), ctypes.c_void_p(ids_3), 4, 1, ctypes.byref(fv_dst), 0
            )
            == TENZZA_OK
        )
        assert fv_dst.storage_kind == TENZZA_STORAGE_FIXED_VECTOR
        assert fv_dst.fixed_vec_dim == 4
        assert fv_dst.fixed_vec_elem_dtype == TENZZA_DTYPE_F32
        got_fv = gpu_mem.download(int(fv_dst.d_data), (4, 4), np.float32)
        got_fvv = _unpack_valid_bits(gpu_mem.download(int(fv_dst.d_valid_bits), 1, np.uint64), 4)
        assert got_fvv.tolist() == [True, True, False, False]
        assert math.copysign(1.0, float(got_fv[0, 3])) == -1.0
        assert math.copysign(1.0, float(got_fv[1, 0])) == -1.0
        assert math.copysign(1.0, float(got_fv[1, 1])) == 1.0
        assert math.isnan(float(got_fv[1, 2]))
        assert float(got_fv[1, 3]) == 1.5
    finally:
        m2_lib.tenzza_prim_free_nested_column(ctypes.byref(s_dst), 0)
        m2_lib.tenzza_prim_free_nested_column(ctypes.byref(m_dst), 0)
        m2_lib.tenzza_prim_free_nested_column(ctypes.byref(fv_dst), 0)

    gpu_mem.sync()
    assert _vram_live_bytes(m2_lib) == live_before


def test_nested_sort_key_order_and_hash_determinism(
    m2_lib, gpu_mem: EngineGpuMemory
) -> None:
    """Verify DuckDB total order on nested sort keys and canonical deterministic hashing."""
    nan_a = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    nan_b = struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000002))[0]
    ordered_lists: list[list[float | None] | None] = [
        [],
        [float("-inf")],
        [-1.0],
        [-0.0],
        [0.0],
        [1.0],
        [float("inf")],
        [nan_a],
        [nan_b],
        [None],
    ]
    src, _keepalive_child = _build_list_f64_view(gpu_mem, ordered_lists)
    protected = set(gpu_mem._ptrs)

    key_view = TenzzaColumnView()
    try:
        rc = m2_lib.tenzza_prim_nested_encode_sort_key(
            ctypes.byref(src), ctypes.byref(key_view), 0
        )
        assert rc == TENZZA_OK
        assert key_view.row_count == len(ordered_lists)
        keys = _download_flat_varchar_bytes(gpu_mem, key_view)
        assert all(k is not None for k in keys)

        k_empty, k_ninf, k_m1, k_m0, k_p0, k_p1, k_pinf, k_nana, k_nanb, k_null = keys
        assert k_empty < k_ninf < k_m1 < k_m0
        assert k_m0 == k_p0, "Canonical sort key must equate -0.0 and +0.0"
        assert k_p0 < k_p1 < k_pinf < k_nana
        assert k_nana == k_nanb, "Canonical sort key must collapse distinct NaN payloads"
        assert k_nana < k_null, "NULL list elements must sort NULLS LAST"

        # Encoding sort keys must never mutate raw -0.0 bit pattern in source view.
        src_roundtrip = _download_list_f64(gpu_mem, src)
        assert src_roundtrip[3] is not None and math.copysign(1.0, src_roundtrip[3][0]) == -1.0
    finally:
        _free_unique_device_ptrs(
            m2_lib,
            [key_view.d_data, key_view.d_offs, key_view.d_lens, key_view.d_valid_bits],
            protected,
        )

    # Deterministic canonical hashing
    n = len(ordered_lists)
    d_hash1 = gpu_mem.alloc(n * 8, fill_byte=0)
    d_hash2 = gpu_mem.alloc(n * 8, fill_byte=0)
    assert m2_lib.tenzza_prim_hash_nested_column(ctypes.byref(src), ctypes.c_void_p(d_hash1), 0) == TENZZA_OK
    assert m2_lib.tenzza_prim_hash_nested_column(ctypes.byref(src), ctypes.c_void_p(d_hash2), 0) == TENZZA_OK
    h1 = gpu_mem.download(d_hash1, n, np.uint64)
    h2 = gpu_mem.download(d_hash2, n, np.uint64)
    assert np.array_equal(h1, h2), "Nested column hash must be deterministic across calls"
    assert int(h1[3]) == int(h1[4]), "hash([-0.0]) must equal hash([+0.0])"
    assert int(h1[7]) == int(h1[8]), "hash([NaN_a]) must equal hash([NaN_b])"
    assert len({int(h1[0]), int(h1[2]), int(h1[3]), int(h1[5]), int(h1[9])}) == 5


# ---------------------------------------------------------------------------
# 5. GpuProfiler C ABI Tests
# ---------------------------------------------------------------------------


def test_gpu_profiler_disabled_fast_path_and_enabled_spans(
    m2_lib, gpu_mem: EngineGpuMemory
) -> None:
    """Verify disabled zero-event fast path vs enabled GPU span & node recording."""
    try:
        # 1. Disabled fast path
        assert m2_lib.tenzza_profiler_set_enabled(0) == TENZZA_OK
        assert m2_lib.tenzza_profiler_is_enabled() == 0

        off_handle = ctypes.c_uint64(0xDEADBEEF)
        assert m2_lib.tenzza_profiler_begin_query(ctypes.byref(off_handle)) == TENZZA_OK
        span_id = ctypes.c_uint32(0)
        assert (
            m2_lib.tenzza_profiler_begin_gpu_span(
                off_handle.value, 1, TENZZA_PROF_SPAN_KERNEL, None, ctypes.byref(span_id)
            )
            == TENZZA_OK
        )
        assert m2_lib.tenzza_profiler_end_gpu_span(off_handle.value, span_id.value, None) == TENZZA_OK
        assert m2_lib.tenzza_profiler_end_query(off_handle.value, 0) == TENZZA_OK
        if off_handle.value != 0:
            out_buf = (TenzzaProfilerNodeRecord * 4)()
            out_cnt = ctypes.c_uint32(99)
            assert (
                m2_lib.tenzza_profiler_get_nodes(
                    off_handle.value, out_buf, 4, ctypes.byref(out_cnt)
                )
                == TENZZA_OK
            )
            assert out_cnt.value == 0
            assert m2_lib.tenzza_profiler_destroy(off_handle.value) == TENZZA_OK

        # 2. Enabled path with real GPU span + node metadata
        assert m2_lib.tenzza_profiler_set_enabled(1) == TENZZA_OK
        assert m2_lib.tenzza_profiler_is_enabled() == 1

        handle = ctypes.c_uint64(0)
        try:
            assert m2_lib.tenzza_profiler_begin_query(ctypes.byref(handle)) == TENZZA_OK
            assert handle.value != 0

            d_tmp = gpu_mem.alloc(1 << 20, fill_byte=0)
            span = ctypes.c_uint32(0)
            assert (
                m2_lib.tenzza_profiler_begin_gpu_span(
                    handle.value, 1, TENZZA_PROF_SPAN_KERNEL, None, ctypes.byref(span)
                )
                == TENZZA_OK
            )
            gpu_mem.memset(d_tmp, 0x3C, 1 << 20)
            assert m2_lib.tenzza_profiler_end_gpu_span(handle.value, span.value, None) == TENZZA_OK

            rec = TenzzaProfilerNodeRecord()
            rec.node_id = 1
            rec.parent_node_id = 0
            rec.op_name = b"GPU_HASH_GROUP_BY"
            rec.chosen_variant = b"agg.l2_radix"
            rec.fallback_or_miss_reason = b""
            rec.rows_in = 1024
            rec.rows_out = 16
            rec.est_ndv = 20
            rec.actual_ndv = 16
            rec.peak_scratch_bytes = 65536
            rec.spill_bytes = 0
            rec.rg_pruned = 1
            rec.rg_total = 4
            assert m2_lib.tenzza_profiler_record_node(handle.value, ctypes.byref(rec)) == TENZZA_OK
            assert m2_lib.tenzza_profiler_end_query(handle.value, 0) == TENZZA_OK

            out_nodes = (TenzzaProfilerNodeRecord * 8)()
            out_count = ctypes.c_uint32(0)
            assert (
                m2_lib.tenzza_profiler_get_nodes(
                    handle.value, out_nodes, 8, ctypes.byref(out_count)
                )
                == TENZZA_OK
            )
            assert out_count.value >= 1
            matched = [out_nodes[i] for i in range(out_count.value) if out_nodes[i].node_id == 1]
            assert len(matched) == 1
            node = matched[0]
            assert node.op_name == b"GPU_HASH_GROUP_BY"
            assert node.chosen_variant == b"agg.l2_radix"
            assert node.rows_in == 1024
            assert node.rows_out == 16
            assert node.est_ndv == 20
            assert node.actual_ndv == 16
            assert node.peak_scratch_bytes == 65536
            assert node.spill_bytes == 0
            assert node.rg_pruned == 1
            assert node.rg_total == 4
            assert node.gpu_kernel_ms >= 0.0
        finally:
            if handle.value != 0:
                assert m2_lib.tenzza_profiler_destroy(handle.value) == TENZZA_OK
    finally:
        assert m2_lib.tenzza_profiler_set_enabled(0) == TENZZA_OK
        assert m2_lib.tenzza_profiler_is_enabled() == 0


def test_sort_non_canonical_lex_dict_secondary_tiebreak(m2_lib, gpu_mem):
    """P1 regression: dict_is_sorted_lex=1 with dict_is_canonical=0 must NOT compare raw codes."""
    if not hasattr(m2_lib, "tenzza_sort_multi_key"):
        pytest.skip("tenzza_sort_multi_key not exported")

    class TenzzaTableDesc(ctypes.Structure):
        _fields_ = [
            ("num_cols", ctypes.c_uint32),
            ("_pad", ctypes.c_uint32),
            ("row_count", ctypes.c_uint64),
            ("cols", ctypes.POINTER(TenzzaColumnView)),
        ]

    class TenzzaSortKeySpec(ctypes.Structure):
        _fields_ = [
            ("col_idx", ctypes.c_uint32),
            ("order_flags", ctypes.c_uint32),
            ("collation_is_non_binary", ctypes.c_uint8),
            ("use_exact_lex_dict", ctypes.c_uint8),
            ("_pad", ctypes.c_uint8 * 2),
        ]

    class TenzzaSortPlanDesc(ctypes.Structure):
        _fields_ = [
            ("num_keys", ctypes.c_uint32),
            ("stable_tiebreak", ctypes.c_uint8),
            ("has_limit", ctypes.c_uint8),
            ("_pad", ctypes.c_uint8 * 2),
            ("limit_k", ctypes.c_uint64),
            ("offset_m", ctypes.c_uint64),
            ("keys", ctypes.POINTER(TenzzaSortKeySpec)),
        ]

    m2_lib.tenzza_sort_multi_key.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaSortPlanDesc),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
    ]
    m2_lib.tenzza_sort_multi_key.restype = ctypes.c_int32

    # Non-canonical sorted dictionary: ["a", "a", "b"] (codes 0 and 1 represent identical "a"!)
    # Rows: (code=1 "a", sec=10), (code=0 "a", sec=30), (code=1 "a", sec=20), (code=2 "b", sec=5)
    # Expected ORDER BY k1 ASC, sec ASC -> rows [0 ("a",10), 2 ("a",20), 1 ("a",30), 3 ("b",5)].
    # If raw codes were compared without dict_is_canonical==1, row 1 (code=0) would wrongly precede row 0!
    k1 = _build_transient_dict_view(
        gpu_mem, ["a", "a", "b"], [1, 0, 1, 2], [True, True, True, True]
    )
    k1.dict_is_canonical = 0
    k1.dict_is_sorted_lex = 1

    d_sec = gpu_mem.upload(np.array([10, 30, 20, 5], dtype=np.int64))
    k2 = TenzzaColumnView()
    k2.dtype = TENZZA_DTYPE_I64
    k2.storage_kind = TENZZA_STORAGE_FLAT
    k2.row_count = 4
    k2.d_data = d_sec

    cols = (TenzzaColumnView * 2)(k1, k2)
    tbl = TenzzaTableDesc(row_count=4, num_cols=2, cols=cols)
    keys = (TenzzaSortKeySpec * 2)()
    keys[0].col_idx = 0
    keys[0].order_flags = 0  # ASC | NULLS_FIRST
    keys[0].use_exact_lex_dict = 0
    keys[1].col_idx = 1
    keys[1].order_flags = 0
    plan = TenzzaSortPlanDesc(num_keys=2, stable_tiebreak=1, has_limit=0, limit_k=0, offset_m=0, keys=keys)

    d_out = gpu_mem.alloc(4 * 4)
    out_cnt = ctypes.c_uint64(0)
    rc = m2_lib.tenzza_sort_multi_key(
        ctypes.byref(tbl), ctypes.byref(plan), d_out, ctypes.byref(out_cnt), 0
    )
    assert rc == TENZZA_OK
    assert out_cnt.value == 4
    got = gpu_mem.download(d_out, (4,), np.uint32).tolist()
    assert got == [0, 2, 1, 3], f"Secondary tie-break failed for non-canonical lex dict: got={got}"
