# SPDX-License-Identifier: Apache-2.0
"""Direct ctypes C ABI tests for GPU-Based Scheduler (7 pure-C11 symbols in libtenzza_engine)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import struct
import sys
import tempfile
import time

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tenzza._probe import find_engine_library, is_gpu_available  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen Pure-C11 Constants & Status Codes
# ---------------------------------------------------------------------------

TENZZA_PRIM_OK = 0
TENZZA_PRIM_ERR_INVALID_ARG = -1
TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS = -6
TENZZA_PRIM_ERR_CANCELLED = -7
TENZZA_PRIM_ERR_IO = -8
TENZZA_PRIM_ERR_UNSUPPORTED = -9

TZDB_SUBPAGE_ROWS = 7680
TZDB_SUBPAGES_PER_RG = 16
TZDB_INNER_CONSTANT = 0
TZDB_INNER_RLE = 1
TZDB_INNER_FOR_BP = 2
TZDB_INNER_RAW_FIXED = 5
TZDB_INNER_BYTE_SPLIT = 6
TZDB_INNER_DICT_BYTE_SPLIT = 7
TZDB_INNER_VARCHAR_RAW = 12
TZDB_VAL_ALL_VALID = 0
TZDB_VAL_BITMASK = 2
TZDB_SP_LAYOUT_WHOLE_RG = 0
TZDB_SP_LAYOUT_CONTIGUOUS_INNER = 1
TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS = 2
TZDB_SP_LAYOUT_PLANAR_INNER = 3
TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR = 4
TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT = 5
TZDB_OUTER_FRAME_MAGIC = 0x424D5A54  # "TZMB"
TENZZA_CODEC_NONE = 0
TENZZA_CODEC_LZ4_RAW = 2
TENZZA_CODEC_ZSTD = 3
TENZZA_CODEC_FLAG_HOST_IO = 0

TENZZA_GPUSCHED_TRANSPORT_NONE = 0
TENZZA_GPUSCHED_PRED_EQ = 0
TENZZA_GPUSCHED_PRED_BETWEEN = 6

TENZZA_GPUSCHED_AGG_COUNT_STAR = 0
TENZZA_GPUSCHED_AGG_COUNT_COL = 1
TENZZA_GPUSCHED_AGG_SUM_I128 = 2
TENZZA_GPUSCHED_AGG_SUM_F64 = 3
TENZZA_GPUSCHED_AGG_MIN_I64 = 4
TENZZA_GPUSCHED_AGG_MAX_I64 = 5

GPU_SCHEDULER_SYMBOLS: tuple[str, ...] = (
    "tenzza_gpu_scheduler_probe",
    "tenzza_gpu_scheduler_create",
    "tenzza_gpu_scheduler_destroy",
    "tenzza_gpu_scheduler_exec_scan_agg",
    "tenzza_gpu_scheduler_exec_sip_probe",
    "tenzza_gpu_scheduler_exec_spill_agg",
    "tenzza_gpu_scheduler_stats",
)

# ---------------------------------------------------------------------------
# Exact Pure-C11 Struct Mirrors (verified against canary_cxx23.cpp)
# ---------------------------------------------------------------------------


class TzdbRgSubPageEntry(ctypes.Structure):
    _fields_ = [
        ("sp_offsets", ctypes.c_uint32 * 17),
        ("header_bytes", ctypes.c_uint32),
        ("valid_offset", ctypes.c_uint32),
        ("valid_bytes", ctypes.c_uint32),
        ("rows_per_sp", ctypes.c_uint16),
        ("num_subpages", ctypes.c_uint8),
        ("layout_kind", ctypes.c_uint8),
        ("flags", ctypes.c_uint32),
        ("aux_u32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class TenzzaGpuSchedulerCaps(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("transport_kind", ctypes.c_uint32),
        ("available", ctypes.c_uint8),
        ("mapped_ring_ok", ctypes.c_uint8),
        ("io_uring_ok", ctypes.c_uint8),
        ("uma_zero_dma", ctypes.c_uint8),
        ("gds_ok", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("recommended_pool_bytes", ctypes.c_uint64),
    ]


class TenzzaGpuSchedulerConfig(ctypes.Structure):
    _fields_ = [
        ("vram_pool_budget_bytes", ctypes.c_uint64),
        ("host_spill_cap_bytes", ctypes.c_uint64),
        ("sq_ring_capacity", ctypes.c_uint32),
        ("wave_budget_ms", ctypes.c_uint32),
        ("max_in_flight_ios", ctypes.c_uint32),
        ("enable_coalescing", ctypes.c_uint8),
        ("prefer_o_direct", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("spill_temp_dir", ctypes.c_char_p),
    ]


class TenzzaGpuSchedulerStats(ctypes.Structure):
    _fields_ = [
        ("waves_executed", ctypes.c_uint64),
        ("subpages_read", ctypes.c_uint64),
        ("subpages_skipped", ctypes.c_uint64),
        ("coalesced_ios", ctypes.c_uint64),
        ("ring_wait_ns", ctypes.c_uint64),
        ("spill_bytes", ctypes.c_uint64),
        ("unspill_bytes", ctypes.c_uint64),
        ("vram_pool_bytes", ctypes.c_uint64),
        ("transport_kind", ctypes.c_uint32),
        ("io_error_count", ctypes.c_uint32),
    ]


class TenzzaGpuSchedColChunkMeta(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int32),
        ("compressed_bytes", ctypes.c_uint32),
        ("file_offset", ctypes.c_uint64),
        ("row_start", ctypes.c_uint64),
        ("uncompressed_bytes", ctypes.c_uint32),
        ("row_count", ctypes.c_uint32),
        ("min_i64", ctypes.c_int64),
        ("max_i64", ctypes.c_int64),
        ("min_f64", ctypes.c_double),
        ("max_f64", ctypes.c_double),
        ("null_count", ctypes.c_uint64),
        ("inner_codec", ctypes.c_uint8),
        ("outer_codec", ctypes.c_uint8),
        ("validity_mode", ctypes.c_uint8),
        ("elem_bytes", ctypes.c_uint8),
        ("is_signed", ctypes.c_uint8),
        ("is_floating", ctypes.c_uint8),
        ("has_zone_map", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("subpage_entry", TzdbRgSubPageEntry),
    ]


class TenzzaGpuSchedPredSpec(ctypes.Structure):
    _fields_ = [
        ("col_slot", ctypes.c_uint32),
        ("op", ctypes.c_uint32),
        ("lo_i64", ctypes.c_int64),
        ("hi_i64", ctypes.c_int64),
        ("lo_f64", ctypes.c_double),
        ("hi_f64", ctypes.c_double),
        ("in_set_vals", ctypes.POINTER(ctypes.c_int64)),
        ("in_set_count", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("e3_prog_or_null", ctypes.c_void_p),
    ]


class TenzzaGpuSchedAggSpec(ctypes.Structure):
    _fields_ = [
        ("agg_op", ctypes.c_uint32),
        ("payload_col_slot", ctypes.c_uint32),
        ("dst_slot", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class TenzzaGpuSchedScanAggDesc(ctypes.Structure):
    _fields_ = [
        ("query_id", ctypes.c_uint64),
        ("cancel_token_handle", ctypes.c_uint64),
        ("num_rgs", ctypes.c_uint32),
        ("num_filter_cols", ctypes.c_uint32),
        ("num_payload_cols", ctypes.c_uint32),
        ("num_preds", ctypes.c_uint32),
        ("num_group_keys", ctypes.c_uint32),
        ("num_aggs", ctypes.c_uint32),
        ("max_groups", ctypes.c_uint32),
        ("limit_k", ctypes.c_uint32),
        ("order_desc", ctypes.c_uint8),
        ("dst_is_device", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("order_agg_slot", ctypes.c_uint32),
        ("filter_chunks", ctypes.POINTER(TenzzaGpuSchedColChunkMeta)),
        ("payload_chunks", ctypes.POINTER(TenzzaGpuSchedColChunkMeta)),
        ("preds", ctypes.POINTER(TenzzaGpuSchedPredSpec)),
        ("group_key_payload_slots", ctypes.POINTER(ctypes.c_uint32)),
        ("aggs", ctypes.POINTER(TenzzaGpuSchedAggSpec)),
        ("out_group_keys", ctypes.POINTER(ctypes.POINTER(ctypes.c_int64))),
        ("out_group_key_valid", ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))),
        ("out_agg_lo", ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64))),
        ("out_agg_hi", ctypes.POINTER(ctypes.POINTER(ctypes.c_int64))),
        ("out_agg_valid", ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))),
    ]


class TenzzaGpuSchedScanAggResult(ctypes.Structure):
    _fields_ = [
        ("out_group_count", ctypes.c_uint64),
        ("matched_rows", ctypes.c_uint64),
        ("stats", TenzzaGpuSchedulerStats),
        ("status", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
    ]


class TenzzaGpuSchedSipProbeDesc(ctypes.Structure):
    _fields_ = [
        ("query_id", ctypes.c_uint64),
        ("cancel_token_handle", ctypes.c_uint64),
        ("d_bloom_bits", ctypes.c_void_p),
        ("bloom_num_bits", ctypes.c_uint64),
        ("bloom_hash_seed", ctypes.c_uint64),
        ("d_ht_keys", ctypes.c_void_p),
        ("d_ht_occupied", ctypes.c_void_p),
        ("d_ht_payloads", ctypes.c_void_p),
        ("ht_slot_count", ctypes.c_uint64),
        ("join_kind", ctypes.c_uint32),
        ("num_rgs", ctypes.c_uint32),
        ("num_probe_key_cols", ctypes.c_uint32),
        ("num_probe_payload_cols", ctypes.c_uint32),
        ("num_probe_preds", ctypes.c_uint32),
        ("num_group_keys", ctypes.c_uint32),
        ("num_aggs", ctypes.c_uint32),
        ("max_groups", ctypes.c_uint32),
        ("dst_is_device", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("probe_key_chunks", ctypes.c_void_p),
        ("probe_payload_chunks", ctypes.c_void_p),
        ("probe_preds", ctypes.c_void_p),
        ("group_key_payload_slots", ctypes.c_void_p),
        ("aggs", ctypes.c_void_p),
        ("out_group_keys", ctypes.c_void_p),
        ("out_group_key_valid", ctypes.c_void_p),
        ("out_agg_lo", ctypes.c_void_p),
        ("out_agg_hi", ctypes.c_void_p),
        ("out_agg_valid", ctypes.c_void_p),
    ]


class TenzzaGpuSchedSipProbeResult(ctypes.Structure):
    _fields_ = [
        ("out_row_or_group_count", ctypes.c_uint64),
        ("matched_rows", ctypes.c_uint64),
        ("bloom_pruned_subpages", ctypes.c_uint64),
        ("stats", TenzzaGpuSchedulerStats),
        ("status", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
    ]


class TenzzaGpuSchedSpillAggDesc(ctypes.Structure):
    _fields_ = [
        ("query_id", ctypes.c_uint64),
        ("cancel_token_handle", ctypes.c_uint64),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("num_rgs", ctypes.c_uint32),
        ("num_input_cols", ctypes.c_uint32),
        ("num_group_keys", ctypes.c_uint32),
        ("num_aggs", ctypes.c_uint32),
        ("num_radix_partitions", ctypes.c_uint32),
        ("max_groups", ctypes.c_uint32),
        ("dst_is_device", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("input_chunks", ctypes.c_void_p),
        ("resident_cols", ctypes.c_void_p),
        ("group_key_col_slots", ctypes.c_void_p),
        ("aggs", ctypes.c_void_p),
        ("out_group_keys", ctypes.c_void_p),
        ("out_group_key_valid", ctypes.c_void_p),
        ("out_agg_lo", ctypes.c_void_p),
        ("out_agg_hi", ctypes.c_void_p),
        ("out_agg_valid", ctypes.c_void_p),
    ]


class TenzzaGpuSchedSpillAggResult(ctypes.Structure):
    _fields_ = [
        ("out_group_count", ctypes.c_uint64),
        ("partitions_spilled", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("stats", TenzzaGpuSchedulerStats),
        ("status", ctypes.c_int32),
        ("_pad1", ctypes.c_uint32),
    ]


class TenzzaCodecCompressPageDesc(ctypes.Structure):
    _fields_ = [
        ("src_offset", ctypes.c_uint64),
        ("dst_offset", ctypes.c_uint64),
        ("uncompressed_bytes", ctypes.c_uint32),
        ("max_compressed_bytes", ctypes.c_uint32),
        ("codec", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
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


def _load_engine() -> ctypes.CDLL:
    lib_path = find_engine_library()
    if not lib_path:
        pytest.skip("libtenzza_engine not built")
    lib = ctypes.CDLL(str(lib_path))

    lib.tenzza_gpu_scheduler_probe.argtypes = [ctypes.c_int32, ctypes.POINTER(TenzzaGpuSchedulerCaps)]
    lib.tenzza_gpu_scheduler_probe.restype = ctypes.c_int32

    lib.tenzza_gpu_scheduler_create.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(TenzzaGpuSchedulerConfig),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.tenzza_gpu_scheduler_create.restype = ctypes.c_int32

    lib.tenzza_gpu_scheduler_destroy.argtypes = [ctypes.c_uint64]
    lib.tenzza_gpu_scheduler_destroy.restype = ctypes.c_int32

    lib.tenzza_gpu_scheduler_exec_scan_agg.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(TenzzaGpuSchedScanAggDesc),
        ctypes.POINTER(TenzzaGpuSchedScanAggResult),
    ]
    lib.tenzza_gpu_scheduler_exec_scan_agg.restype = ctypes.c_int32

    lib.tenzza_gpu_scheduler_exec_sip_probe.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(TenzzaGpuSchedSipProbeDesc),
        ctypes.POINTER(TenzzaGpuSchedSipProbeResult),
    ]
    lib.tenzza_gpu_scheduler_exec_sip_probe.restype = ctypes.c_int32

    lib.tenzza_gpu_scheduler_exec_spill_agg.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(TenzzaGpuSchedSpillAggDesc),
        ctypes.POINTER(TenzzaGpuSchedSpillAggResult),
    ]
    lib.tenzza_gpu_scheduler_exec_spill_agg.restype = ctypes.c_int32

    lib.tenzza_gpu_scheduler_stats.argtypes = [ctypes.c_uint64, ctypes.POINTER(TenzzaGpuSchedulerStats)]
    lib.tenzza_gpu_scheduler_stats.restype = ctypes.c_int32

    lib.tenzza_mem_arbitrator_stats.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(TenzzaMemoryArbitratorStats),
    ]
    lib.tenzza_mem_arbitrator_stats.restype = ctypes.c_int32

    lib.tenzza_cancel_token_create.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64)]
    lib.tenzza_cancel_token_create.restype = ctypes.c_int32
    lib.tenzza_cancel_token_trigger.argtypes = [ctypes.c_uint64]
    lib.tenzza_cancel_token_trigger.restype = ctypes.c_int32
    lib.tenzza_cancel_token_destroy.argtypes = [ctypes.c_uint64]
    lib.tenzza_cancel_token_destroy.restype = ctypes.c_int32

    lib.tenzza_codec_compress_batch.argtypes = [
        ctypes.POINTER(TenzzaCodecCompressPageDesc),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.tenzza_codec_compress_batch.restype = ctypes.c_int32
    return lib


def _write_raw_chunk(
    fd: int,
    cursor: list[int],
    arr: np.ndarray,
    row_start: int,
    is_signed: bool,
    is_floating: bool,
) -> TenzzaGpuSchedColChunkMeta:
    n = int(arr.size)
    elem_b = int(arr.dtype.itemsize)
    hdr = struct.pack("<IIII", n, elem_b, 0, 0)
    payload = hdr + arr.tobytes()
    off = (cursor[0] + 4095) & ~4095
    os.pwrite(fd, payload, off)
    cursor[0] = off + len(payload)

    nsp = min(TZDB_SUBPAGES_PER_RG, (n + TZDB_SUBPAGE_ROWS - 1) // TZDB_SUBPAGE_ROWS)
    meta = TenzzaGpuSchedColChunkMeta()
    meta.fd = fd
    meta.file_offset = off
    meta.compressed_bytes = len(payload)
    meta.uncompressed_bytes = len(payload)
    meta.row_start = row_start
    meta.row_count = n
    meta.inner_codec = TZDB_INNER_RAW_FIXED
    meta.outer_codec = 0
    meta.validity_mode = TZDB_VAL_ALL_VALID
    meta.elem_bytes = elem_b
    meta.is_signed = 1 if is_signed else 0
    meta.is_floating = 1 if is_floating else 0
    meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER
    meta.subpage_entry.num_subpages = nsp
    meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS
    meta.subpage_entry.header_bytes = 16
    for s in range(nsp + 1):
        meta.subpage_entry.sp_offsets[s] = 16 + min(n, s * TZDB_SUBPAGE_ROWS) * elem_b
    return meta


def _write_for_bp_chunk_u16(
    fd: int,
    cursor: list[int],
    vals: np.ndarray,
    row_start: int,
    elem_b: int = 4,
) -> TenzzaGpuSchedColChunkMeta:
    """Encodes values with exact 16-bit bit-width FOR_BP (7680 * 16b = 15360B/sub-page)."""
    n = int(vals.size)
    base_val = int(vals.min())
    deltas = (vals.astype(np.int64) - base_val).astype(np.uint16)
    bw = 16
    hdr = struct.pack("<qIIII", base_val, bw, n, elem_b, 0)
    payload = hdr + deltas.tobytes()
    off = (cursor[0] + 4095) & ~4095
    os.pwrite(fd, payload, off)
    cursor[0] = off + len(payload)

    nsp = min(TZDB_SUBPAGES_PER_RG, (n + TZDB_SUBPAGE_ROWS - 1) // TZDB_SUBPAGE_ROWS)
    meta = TenzzaGpuSchedColChunkMeta()
    meta.fd = fd
    meta.file_offset = off
    meta.compressed_bytes = len(payload)
    meta.uncompressed_bytes = len(payload)
    meta.row_start = row_start
    meta.row_count = n
    meta.min_i64 = base_val
    meta.max_i64 = int(vals.max())
    meta.has_zone_map = 1
    meta.inner_codec = TZDB_INNER_FOR_BP
    meta.outer_codec = 0
    meta.validity_mode = TZDB_VAL_ALL_VALID
    meta.elem_bytes = elem_b
    meta.is_signed = 1
    meta.is_floating = 0
    meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER
    meta.subpage_entry.num_subpages = nsp
    meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS
    meta.subpage_entry.header_bytes = 24
    meta.subpage_entry.aux_u32 = bw
    for s in range(nsp + 1):
        r = min(n, s * TZDB_SUBPAGE_ROWS)
        meta.subpage_entry.sp_offsets[s] = 24 + (r * 2)
    return meta


def test_struct_sizes_and_symbols() -> None:
    assert ctypes.sizeof(TzdbRgSubPageEntry) == 96
    assert ctypes.sizeof(TenzzaGpuSchedulerCaps) == 24
    assert ctypes.sizeof(TenzzaGpuSchedulerConfig) == 40
    assert ctypes.sizeof(TenzzaGpuSchedulerStats) == 72
    assert ctypes.sizeof(TenzzaGpuSchedColChunkMeta) == 176
    assert ctypes.sizeof(TenzzaGpuSchedPredSpec) == 64
    assert ctypes.sizeof(TenzzaGpuSchedAggSpec) == 16
    assert ctypes.sizeof(TenzzaGpuSchedScanAggDesc) == 136
    assert ctypes.sizeof(TenzzaGpuSchedScanAggResult) == 96
    assert ctypes.sizeof(TenzzaGpuSchedSipProbeDesc) == 192
    assert ctypes.sizeof(TenzzaGpuSchedSipProbeResult) == 104
    assert ctypes.sizeof(TenzzaGpuSchedSpillAggDesc) == 128
    assert ctypes.sizeof(TenzzaGpuSchedSpillAggResult) == 96

    lib = _load_engine()
    for sym in GPU_SCHEDULER_SYMBOLS:
        assert hasattr(lib, sym), f"Missing exported symbol: {sym}"


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for GpuScheduler execution tests")
def test_gpu_scheduler_c_api_end_to_end() -> None:
    lib = _load_engine()
    dev = 0

    caps = TenzzaGpuSchedulerCaps()
    assert lib.tenzza_gpu_scheduler_probe(dev, ctypes.byref(caps)) == TENZZA_PRIM_OK
    assert caps.abi_version == 1
    assert caps.available == 1
    assert caps.mapped_ring_ok == 1
    assert caps.transport_kind != TENZZA_GPUSCHED_TRANSPORT_NONE

    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    live_before = arb.query_live_bytes

    cfg = TenzzaGpuSchedulerConfig()
    cfg.vram_pool_budget_bytes = 64 << 20
    cfg.host_spill_cap_bytes = 32 << 20
    cfg.sq_ring_capacity = 1024
    cfg.wave_budget_ms = 2
    cfg.max_in_flight_ios = 64
    cfg.enable_coalescing = 1
    cfg.prefer_o_direct = 1

    handle = ctypes.c_uint64(0)
    assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg), ctypes.byref(handle)) == TENZZA_PRIM_OK
    assert handle.value != 0

    # Zero idle VRAM allocated by create().
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before

    rg_rows = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS
    num_rgs = 4
    cursor = [0]

    with tempfile.NamedTemporaryFile(prefix="tenzza_c_abi_sched_", delete=False) as tf:
        tmp_path = tf.name
    fd = os.open(tmp_path, os.O_RDWR)
    try:
        raw_flt_list: list[TenzzaGpuSchedColChunkMeta] = []
        raw_grp_list: list[TenzzaGpuSchedColChunkMeta] = []
        raw_val_list: list[TenzzaGpuSchedColChunkMeta] = []
        bp_flt_list: list[TenzzaGpuSchedColChunkMeta] = []
        bp_grp_list: list[TenzzaGpuSchedColChunkMeta] = []
        bp_val_list: list[TenzzaGpuSchedColChunkMeta] = []

        sparse_expected: dict[int, list[int]] = {}
        dense_expected: dict[int, list[int]] = {}

        for rg in range(num_rgs):
            r_idx = np.arange(rg_rows, dtype=np.int32)
            flt = (r_idx + rg * 17) % 10000
            active_sp = (rg * 3 + 1) % TZDB_SUBPAGES_PER_RG
            sp_start = active_sp * TZDB_SUBPAGE_ROWS
            hit_pos = sp_start + np.arange(0, TZDB_SUBPAGE_ROWS, 32, dtype=np.int32)
            flt[hit_pos] = 424242

            grp = (r_idx % 16).astype(np.int32)
            val = (r_idx.astype(np.int64) - 50000) * (rg + 1)

            for p in hit_pos:
                g = int(grp[p])
                v = int(val[p])
                entry = sparse_expected.setdefault(g, [0, 0])
                entry[0] += 1
                entry[1] += v

            rs = rg * rg_rows
            raw_flt_list.append(_write_raw_chunk(fd, cursor, flt, rs, True, False))
            raw_grp_list.append(_write_raw_chunk(fd, cursor, grp, rs, True, False))
            raw_val_list.append(_write_raw_chunk(fd, cursor, val, rs, True, False))

            bp_f = (1000 + (r_idx % 2000)).astype(np.int32)
            bp_g = (r_idx % 16).astype(np.int32)
            bp_v = (r_idx % 5000).astype(np.int32)
            mask = (bp_f >= 1000) & (bp_f <= 1999)
            for g_id in range(16):
                gm = mask & (bp_g == g_id)
                entry = dense_expected.setdefault(g_id, [0, 0])
                entry[0] += int(gm.sum())
                entry[1] += int(bp_v[gm].astype(np.int64).sum())

            bp_flt_list.append(_write_for_bp_chunk_u16(fd, cursor, bp_f, rs, 4))
            bp_grp_list.append(_write_for_bp_chunk_u16(fd, cursor, bp_g, rs, 4))
            bp_val_list.append(_write_for_bp_chunk_u16(fd, cursor, bp_v, rs, 4))

        # 1. Sparse RAW_FIXED grouped scan+agg
        flt_arr = (TenzzaGpuSchedColChunkMeta * num_rgs)(*raw_flt_list)
        pay_arr = (TenzzaGpuSchedColChunkMeta * (2 * num_rgs))(*(raw_grp_list + raw_val_list))
        pred = TenzzaGpuSchedPredSpec(col_slot=0, op=TENZZA_GPUSCHED_PRED_EQ, lo_i64=424242)
        gslots = (ctypes.c_uint32 * 1)(0)
        aggs = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 1, 0),
        )
        out_gk = np.zeros(32, dtype=np.int64)
        out_cnt = np.zeros(32, dtype=np.uint64)
        out_sum_lo = np.zeros(32, dtype=np.uint64)
        out_sum_hi = np.zeros(32, dtype=np.int64)
        gk_ptrs = (ctypes.POINTER(ctypes.c_int64) * 1)(out_gk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        lo_ptrs = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_sum_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_ptrs = (ctypes.POINTER(ctypes.c_int64) * 2)(
            None,
            out_sum_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )

        desc = TenzzaGpuSchedScanAggDesc()
        desc.num_rgs = num_rgs
        desc.num_filter_cols = 1
        desc.num_payload_cols = 2
        desc.num_preds = 1
        desc.num_group_keys = 1
        desc.num_aggs = 2
        desc.max_groups = 32
        desc.filter_chunks = flt_arr
        desc.payload_chunks = pay_arr
        desc.preds = ctypes.pointer(pred)
        desc.group_key_payload_slots = gslots
        desc.aggs = aggs
        desc.out_group_keys = gk_ptrs
        desc.out_agg_lo = lo_ptrs
        desc.out_agg_hi = hi_ptrs

        res = TenzzaGpuSchedScanAggResult()
        rc = lib.tenzza_gpu_scheduler_exec_scan_agg(handle, ctypes.byref(desc), ctypes.byref(res))
        assert rc == TENZZA_PRIM_OK and res.status == TENZZA_PRIM_OK
        assert res.stats.waves_executed > 0
        assert res.stats.subpages_read == num_rgs
        assert res.stats.subpages_skipped == num_rgs * (TZDB_SUBPAGES_PER_RG - 1)
        assert res.out_group_count == len(sparse_expected)
        for i in range(int(res.out_group_count)):
            g = int(out_gk[i])
            got_sum = (int(out_sum_hi[i]) << 64) | int(out_sum_lo[i])
            assert int(out_cnt[i]) == sparse_expected[g][0]
            assert got_sum == sparse_expected[g][1]

        assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
        assert arb.query_live_bytes == live_before

        # 2. Dense FOR_BP grouped scan+agg -> verifies coalesced_ios > 0
        bp_flt_arr = (TenzzaGpuSchedColChunkMeta * num_rgs)(*bp_flt_list)
        bp_pay_arr = (TenzzaGpuSchedColChunkMeta * (2 * num_rgs))(*(bp_grp_list + bp_val_list))
        bp_pred = TenzzaGpuSchedPredSpec(
            col_slot=0, op=TENZZA_GPUSCHED_PRED_BETWEEN, lo_i64=1000, hi_i64=1999
        )
        desc.filter_chunks = bp_flt_arr
        desc.payload_chunks = bp_pay_arr
        desc.preds = ctypes.pointer(bp_pred)
        res_bp = TenzzaGpuSchedScanAggResult()
        rc = lib.tenzza_gpu_scheduler_exec_scan_agg(handle, ctypes.byref(desc), ctypes.byref(res_bp))
        assert rc == TENZZA_PRIM_OK and res_bp.status == TENZZA_PRIM_OK
        assert res_bp.stats.subpages_read == num_rgs * TZDB_SUBPAGES_PER_RG
        assert res_bp.stats.coalesced_ios > 0
        assert res_bp.out_group_count == len(dense_expected)
        for i in range(int(res_bp.out_group_count)):
            g = int(out_gk[i])
            got_sum = (int(out_sum_hi[i]) << 64) | int(out_sum_lo[i])
            assert int(out_cnt[i]) == dense_expected[g][0]
            assert got_sum == dense_expected[g][1]

        # 3. Oversized chunk pre-check -> TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS
        tiny_cfg = TenzzaGpuSchedulerConfig()
        tiny_cfg.vram_pool_budget_bytes = 32768
        tiny_h = ctypes.c_uint64(0)
        assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(tiny_cfg), ctypes.byref(tiny_h)) == TENZZA_PRIM_OK
        res_tiny = TenzzaGpuSchedScanAggResult()
        assert lib.tenzza_gpu_scheduler_exec_scan_agg(tiny_h, ctypes.byref(desc), ctypes.byref(res_tiny)) == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS
        assert lib.tenzza_gpu_scheduler_destroy(tiny_h) == TENZZA_PRIM_OK

        # 4. Injected bad fd error abort (< 100 ms) + clean recovery
        bad_flt = [TenzzaGpuSchedColChunkMeta.from_buffer_copy(x) for x in raw_flt_list]
        bad_flt[1].fd = -1
        bad_arr = (TenzzaGpuSchedColChunkMeta * num_rgs)(*bad_flt)
        desc.filter_chunks = bad_arr
        desc.payload_chunks = pay_arr
        desc.preds = ctypes.pointer(pred)
        t0 = time.perf_counter()
        res_err = TenzzaGpuSchedScanAggResult()
        rc_err = lib.tenzza_gpu_scheduler_exec_scan_agg(handle, ctypes.byref(desc), ctypes.byref(res_err))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert rc_err == TENZZA_PRIM_ERR_IO and res_err.status == TENZZA_PRIM_ERR_IO
        assert elapsed_ms < 100.0

        # Recovery on same handle
        desc.filter_chunks = flt_arr
        res_rec = TenzzaGpuSchedScanAggResult()
        assert lib.tenzza_gpu_scheduler_exec_scan_agg(handle, ctypes.byref(desc), ctypes.byref(res_rec)) == TENZZA_PRIM_OK
        assert res_rec.out_group_count == len(sparse_expected)

        # 5. CancellationToken abort + clean recovery
        tok = ctypes.c_uint64(0)
        assert lib.tenzza_cancel_token_create(dev, ctypes.byref(tok)) == TENZZA_PRIM_OK
        assert lib.tenzza_cancel_token_trigger(tok) == TENZZA_PRIM_OK
        desc.cancel_token_handle = tok.value
        res_can = TenzzaGpuSchedScanAggResult()
        assert lib.tenzza_gpu_scheduler_exec_scan_agg(handle, ctypes.byref(desc), ctypes.byref(res_can)) == TENZZA_PRIM_ERR_CANCELLED
        assert lib.tenzza_cancel_token_destroy(tok) == TENZZA_PRIM_OK
        desc.cancel_token_handle = 0

        # 6. Stats & SIP/Spill stubs
        st = TenzzaGpuSchedulerStats()
        assert lib.tenzza_gpu_scheduler_stats(handle, ctypes.byref(st)) == TENZZA_PRIM_OK
        assert st.waves_executed > 0

        sip_d, sip_r = TenzzaGpuSchedSipProbeDesc(), TenzzaGpuSchedSipProbeResult()
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(handle, ctypes.byref(sip_d), ctypes.byref(sip_r)) == TENZZA_PRIM_ERR_UNSUPPORTED

        sp_d, sp_r = TenzzaGpuSchedSpillAggDesc(), TenzzaGpuSchedSpillAggResult()
        assert lib.tenzza_gpu_scheduler_exec_spill_agg(handle, ctypes.byref(sp_d), ctypes.byref(sp_r)) == TENZZA_PRIM_ERR_UNSUPPORTED

        assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
        assert arb.query_live_bytes == live_before
    finally:
        lib.tenzza_gpu_scheduler_destroy(handle)
        os.close(fd)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _encode_zstd_raw_frame(data: bytes) -> bytes:
    out = bytearray(b"\x28\xb5\x2f\xfd\xa0" + struct.pack("<I", len(data)))
    if not data:
        out.extend(b"\x01\x00\x00")
        return bytes(out)
    pos = 0
    while pos < len(data):
        blk = min(65536, len(data) - pos)
        bh = (blk << 3) | (1 if pos + blk == len(data) else 0)
        out.extend(struct.pack("<I", bh)[:3])
        out.extend(data[pos : pos + blk])
        pos += blk
    return bytes(out)


def _compress_outer_block(lib: ctypes.CDLL, raw: bytes, codec: int) -> tuple[bytes, int]:
    if not raw or codec == TENZZA_CODEC_NONE:
        return raw, TENZZA_CODEC_NONE
    if codec == TENZZA_CODEC_ZSTD:
        return _encode_zstd_raw_frame(raw), TENZZA_CODEC_ZSTD
    max_comp = len(raw) * 2 + 4096
    src_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    dst_buf = (ctypes.c_uint8 * max_comp)()
    pd = TenzzaCodecCompressPageDesc(0, 0, len(raw), max_comp, codec, 0)
    out_len = ctypes.c_uint32(0)
    out_st = ctypes.c_int32(0)
    rc = lib.tenzza_codec_compress_batch(
        ctypes.byref(pd),
        1,
        src_buf,
        len(raw),
        dst_buf,
        max_comp,
        TENZZA_CODEC_FLAG_HOST_IO,
        None,
        ctypes.byref(out_len),
        ctypes.byref(out_st),
    )
    if rc == 0 and out_st.value == 0 and out_len.value > 0:
        return bytes(dst_buf[: out_len.value]), codec
    return raw, TENZZA_CODEC_NONE


def _build_outer_frame(
    lib: ctypes.CDLL, blocks: list[bytes], codec: int
) -> tuple[bytes, list[int], int]:
    descs = bytearray()
    pay = bytearray()
    total_uncomp = 0
    hdr_bytes = 16 + len(blocks) * 16
    file_offs: list[int] = []
    for blk in blocks:
        comp, used = _compress_outer_block(lib, blk, codec)
        file_offs.append(hdr_bytes + len(pay))
        descs.extend(struct.pack("<IIIBBBB", len(pay), len(comp), len(blk), used, 0, 0, 0))
        pay.extend(comp)
        total_uncomp += len(blk)
    file_offs.append(hdr_bytes + len(pay))
    fhdr = struct.pack("<IIII", TZDB_OUTER_FRAME_MAGIC, len(blocks), 65536, total_uncomp)
    return bytes(fhdr + descs + pay), file_offs, total_uncomp


def _pwrite_aligned(fd: int, cursor: list[int], data: bytes) -> int:
    off = (cursor[0] + 4095) & ~4095
    os.pwrite(fd, data, off)
    cursor[0] = off + len(data)
    return off


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for GpuScheduler execution tests")
def test_gpu_scheduler_s3a_codecs_outer_and_topn() -> None:
    """Verifies S3a compressed inner codecs, outer-framed sub-pages, VARCHAR_RAW_SPLIT, and Top-N."""
    lib = _load_engine()
    dev = 0

    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    live_before = arb.query_live_bytes

    cfg = TenzzaGpuSchedulerConfig()
    cfg.vram_pool_budget_bytes = 64 << 20
    cfg.host_spill_cap_bytes = 32 << 20
    cfg.sq_ring_capacity = 1024
    cfg.wave_budget_ms = 2
    cfg.max_in_flight_ios = 64
    cfg.enable_coalescing = 1
    cfg.prefer_o_direct = 1

    handle = ctypes.c_uint64(0)
    assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg), ctypes.byref(handle)) == TENZZA_PRIM_OK

    rg_rows = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS
    nsp = TZDB_SUBPAGES_PER_RG
    cursor = [0]

    with tempfile.NamedTemporaryFile(prefix="tenzza_c_abi_s3a_", delete=False) as tf:
        tmp_path = tf.name
    fd = os.open(tmp_path, os.O_RDWR)
    try:
        r_idx = np.arange(rg_rows, dtype=np.int64)
        # Filter RLE column wrapped in LZ4_RAW outer frame: active on sub-pages 2, 3, 11
        flt_vals = np.where(
            np.isin(r_idx // TZDB_SUBPAGE_ROWS, [2, 3, 11]), np.int32(1), np.int32(0)
        )
        # Encode RLE runs
        changes = np.flatnonzero(flt_vals[1:] != flt_vals[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [rg_rows]))
        rvals = flt_vals[starts].astype("<i4")
        rlens = (ends - starts).astype("<u4")
        rle_inner = (
            struct.pack("<IIII", len(rvals), 4, rg_rows, 0) + rvals.tobytes() + rlens.tobytes()
        )
        rle_frame, _, rle_uncomp = _build_outer_frame(lib, [rle_inner], TENZZA_CODEC_LZ4_RAW)
        flt_meta = TenzzaGpuSchedColChunkMeta()
        flt_meta.fd = fd
        flt_meta.file_offset = _pwrite_aligned(fd, cursor, rle_frame)
        flt_meta.compressed_bytes = len(rle_frame)
        flt_meta.uncompressed_bytes = rle_uncomp
        flt_meta.row_count = rg_rows
        flt_meta.inner_codec = TZDB_INNER_RLE
        flt_meta.outer_codec = TENZZA_CODEC_LZ4_RAW
        flt_meta.validity_mode = TZDB_VAL_ALL_VALID
        flt_meta.elem_bytes = 4
        flt_meta.is_signed = 1
        flt_meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_WHOLE_RG

        # Group key: 16 groups encoded as ALIGNED_OUTER_BLOCKS (FOR_BP 16b + LZ4_RAW)
        grp_vals = (r_idx % 16).astype(np.int64)
        grp_hdr = struct.pack("<qIIII", 0, 16, rg_rows, 8, 0)
        grp_u16 = grp_vals.astype("<u2")
        grp_blks = [grp_hdr] + [
            grp_u16[s * TZDB_SUBPAGE_ROWS : (s + 1) * TZDB_SUBPAGE_ROWS].tobytes()
            for s in range(nsp)
        ]
        grp_frame, grp_offs, grp_uncomp = _build_outer_frame(lib, grp_blks, TENZZA_CODEC_LZ4_RAW)
        grp_meta = TenzzaGpuSchedColChunkMeta()
        grp_meta.fd = fd
        grp_meta.file_offset = _pwrite_aligned(fd, cursor, grp_frame)
        grp_meta.compressed_bytes = len(grp_frame)
        grp_meta.uncompressed_bytes = grp_uncomp
        grp_meta.row_count = rg_rows
        grp_meta.inner_codec = TZDB_INNER_FOR_BP
        grp_meta.outer_codec = TENZZA_CODEC_LZ4_RAW
        grp_meta.validity_mode = TZDB_VAL_ALL_VALID
        grp_meta.elem_bytes = 8
        grp_meta.is_signed = 1
        grp_meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS
        grp_meta.subpage_entry.num_subpages = nsp
        grp_meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS
        grp_meta.subpage_entry.header_bytes = 24
        grp_meta.subpage_entry.aux_u32 = 1
        for s in range(nsp + 1):
            grp_meta.subpage_entry.sp_offsets[s] = grp_offs[1 + s]

        # Payload col 1: 2-plane BYTE_SPLIT encoded as ALIGNED_OUTER_PLANAR (ZSTD)
        bs_vals = ((r_idx % 16) * 200 + (r_idx % 97)).astype(np.int64)
        bs_hdr = struct.pack("<QIIIIQ", 0, rg_rows, 8, 2, 0, 0)
        p0 = (bs_vals & 0xFF).astype(np.uint8)
        p1 = ((bs_vals >> 8) & 0xFF).astype(np.uint8)
        bs_blks = (
            [bs_hdr]
            + [p0[s * TZDB_SUBPAGE_ROWS : (s + 1) * TZDB_SUBPAGE_ROWS].tobytes() for s in range(nsp)]
            + [p1[s * TZDB_SUBPAGE_ROWS : (s + 1) * TZDB_SUBPAGE_ROWS].tobytes() for s in range(nsp)]
        )
        bs_frame, bs_offs, bs_uncomp = _build_outer_frame(lib, bs_blks, TENZZA_CODEC_ZSTD)
        bs_meta = TenzzaGpuSchedColChunkMeta()
        bs_meta.fd = fd
        bs_meta.file_offset = _pwrite_aligned(fd, cursor, bs_frame)
        bs_meta.compressed_bytes = len(bs_frame)
        bs_meta.uncompressed_bytes = bs_uncomp
        bs_meta.row_count = rg_rows
        bs_meta.inner_codec = TZDB_INNER_BYTE_SPLIT
        bs_meta.outer_codec = TENZZA_CODEC_ZSTD
        bs_meta.validity_mode = TZDB_VAL_ALL_VALID
        bs_meta.elem_bytes = 8
        bs_meta.is_signed = 1
        bs_meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR
        bs_meta.subpage_entry.num_subpages = nsp
        bs_meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS
        bs_meta.subpage_entry.header_bytes = 32
        bs_meta.subpage_entry.aux_u32 = 1
        bs_meta.subpage_entry.flags = 2 << 8
        bs_meta.subpage_entry.sp_offsets[0] = bs_offs[1]

        # Payload col 2: VARCHAR_RAW_SPLIT under LZ4_RAW (non-overlapping offsets blocks)
        vocab = [f"tok_{i:02d}".encode() for i in range(16)]
        row_lens = np.array([len(vocab[i % 16]) for i in range(rg_rows)], dtype="<u4")
        vc_offs = np.empty(rg_rows + 1, dtype="<u4")
        vc_offs[0] = 0
        np.cumsum(row_lens, out=vc_offs[1:])
        vc_bytes = b"".join(vocab[i % 16] for i in range(rg_rows))
        vc_hdr = struct.pack("<IIII", rg_rows, len(vc_bytes), 0, 0)
        vc_blks = [vc_hdr]
        for s in range(nsp):
            r0 = s * TZDB_SUBPAGE_ROWS
            r1 = min(rg_rows, r0 + TZDB_SUBPAGE_ROWS)
            cnt = (r1 - r0 + 1) if (s + 1 == nsp) else (r1 - r0)
            vc_blks.append(vc_offs[r0 : r0 + cnt].tobytes())
        for s in range(nsp):
            r0 = s * TZDB_SUBPAGE_ROWS
            r1 = min(rg_rows, r0 + TZDB_SUBPAGE_ROWS)
            vc_blks.append(vc_bytes[int(vc_offs[r0]) : int(vc_offs[r1])])
        vc_frame, vc_foffs, vc_uncomp = _build_outer_frame(lib, vc_blks, TENZZA_CODEC_LZ4_RAW)
        vc_meta = TenzzaGpuSchedColChunkMeta()
        vc_meta.fd = fd
        vc_meta.file_offset = _pwrite_aligned(fd, cursor, vc_frame)
        vc_meta.compressed_bytes = len(vc_frame)
        vc_meta.uncompressed_bytes = vc_uncomp
        vc_meta.row_count = rg_rows
        vc_meta.inner_codec = TZDB_INNER_VARCHAR_RAW
        vc_meta.outer_codec = TENZZA_CODEC_LZ4_RAW
        vc_meta.validity_mode = TZDB_VAL_ALL_VALID
        vc_meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT
        vc_meta.subpage_entry.num_subpages = nsp
        vc_meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS
        vc_meta.subpage_entry.header_bytes = 16
        vc_meta.subpage_entry.aux_u32 = 1
        vc_meta.subpage_entry.sp_offsets[0] = vc_foffs[1]

        # Compute exact expected per-group sums over surviving sub-pages 2, 3, 11
        mask = flt_vals == 1
        exp_rows: list[tuple[int, int, int]] = []
        for g in range(16):
            gm = mask & (grp_vals == g)
            exp_rows.append((g, int(gm.sum()), int(bs_vals[gm].sum())))

        # Execute Top-5 DESC & Top-5 ASC on SUM_I128(bs_vals) + COUNT_COL(vc_meta)
        pay_arr = (TenzzaGpuSchedColChunkMeta * 3)(grp_meta, bs_meta, vc_meta)
        pred = TenzzaGpuSchedPredSpec(col_slot=0, op=TENZZA_GPUSCHED_PRED_EQ, lo_i64=1)
        gslots = (ctypes.c_uint32 * 1)(0)
        aggs = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_COL, 2, 1, 0),
        )
        out_gk = np.zeros(16, dtype=np.int64)
        out_sum_lo = np.zeros(16, dtype=np.uint64)
        out_sum_hi = np.zeros(16, dtype=np.int64)
        out_vc_cnt = np.zeros(16, dtype=np.uint64)
        gk_ptrs = (ctypes.POINTER(ctypes.c_int64) * 1)(
            out_gk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        )
        lo_ptrs = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            out_sum_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_vc_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_ptrs = (ctypes.POINTER(ctypes.c_int64) * 2)(
            out_sum_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            None,
        )

        for order_desc in (1, 0):
            desc = TenzzaGpuSchedScanAggDesc()
            desc.num_rgs = 1
            desc.num_filter_cols = 1
            desc.num_payload_cols = 3
            desc.num_preds = 1
            desc.num_group_keys = 1
            desc.num_aggs = 2
            desc.max_groups = 32
            desc.limit_k = 5
            desc.order_desc = order_desc
            desc.order_agg_slot = 0
            desc.filter_chunks = ctypes.pointer(flt_meta)
            desc.payload_chunks = pay_arr
            desc.preds = ctypes.pointer(pred)
            desc.group_key_payload_slots = gslots
            desc.aggs = aggs
            desc.out_group_keys = gk_ptrs
            desc.out_agg_lo = lo_ptrs
            desc.out_agg_hi = hi_ptrs

            res = TenzzaGpuSchedScanAggResult()
            rc = lib.tenzza_gpu_scheduler_exec_scan_agg(handle, ctypes.byref(desc), ctypes.byref(res))
            assert rc == TENZZA_PRIM_OK and res.status == TENZZA_PRIM_OK
            assert res.out_group_count == 5
            assert res.stats.subpages_read == 3
            assert res.stats.subpages_skipped == nsp - 3
            expected_sorted = sorted(
                exp_rows, key=lambda x: (-x[2] if order_desc else x[2], x[0])
            )[:5]
            for i, (eg, ec, es) in enumerate(expected_sorted):
                got_sum = (int(out_sum_hi[i]) << 64) | int(out_sum_lo[i])
                assert int(out_gk[i]) == eg
                assert got_sum == es
                assert int(out_vc_cnt[i]) == ec

        assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
        assert arb.query_live_bytes == live_before
    finally:
        lib.tenzza_gpu_scheduler_destroy(handle)
        os.close(fd)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
