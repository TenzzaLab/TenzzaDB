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
TENZZA_PRIM_ERR_OVERFLOW = -5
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
TENZZA_GPUSCHED_AGG_MIN_F64 = 6
TENZZA_GPUSCHED_AGG_MAX_F64 = 7

TENZZA_GPUSCHED_JOIN_INNER = 0
TENZZA_GPUSCHED_JOIN_SEMI = 1
TENZZA_GPUSCHED_JOIN_ANTI = 2
TENZZA_GPUSCHED_JOIN_LEFT = 3

TENZZA_NO_COL = 0xFFFFFFFF
TENZZA_DTYPE_I32 = 2
TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_U64 = 7
TENZZA_DTYPE_F64 = 9
TENZZA_DTYPE_BOOL = 10
TENZZA_STORAGE_FLAT = 0
TENZZA_EOP_COLUMN = 1
TENZZA_EOP_CONSTANT = 2
TENZZA_EOP_SUBTRACT = 4
TENZZA_EOP_MULTIPLY = 5
TENZZA_EOP_EQUAL = 7
TENZZA_EOP_GREATER_THAN = 11
TENZZA_EOP_GREATER_THAN_OR_EQUAL = 12

TENZZA_MORSEL_COLD_SUBPAGE = 0
TENZZA_MORSEL_COLD_WHOLE_RG = 1
TENZZA_MORSEL_WARM_STORE_REF = 2
TENZZA_MORSEL_SPILL_SLAB = 3

TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG = 1 << 0
TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG = 1 << 1
TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG = 1 << 2
TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE = 1 << 3
TENZZA_SCHED_STAGE_OP_TOP_N = 1 << 4
TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING = 1 << 5

GPU_SCHEDULER_SYMBOLS: tuple[str, ...] = (
    "tenzza_gpu_scheduler_probe",
    "tenzza_gpu_scheduler_create",
    "tenzza_gpu_scheduler_destroy",
    "tenzza_gpu_scheduler_exec_scan_agg",
    "tenzza_gpu_scheduler_exec_sip_probe",
    "tenzza_gpu_scheduler_exec_spill_agg",
    "tenzza_gpu_scheduler_exec_stage",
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


class TenzzaTableDesc(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("row_count", ctypes.c_uint64),
        ("cols", ctypes.c_void_p),
    ]


class TenzzaGpuSchedulerStageReq(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("morsel_kind", ctypes.c_uint32),
        ("stage_op_kind", ctypes.c_uint32),
        ("stage_plan_desc", ctypes.c_void_p),
        ("stage_plan_bytes", ctypes.c_uint64),
        ("stage_ir_blob", ctypes.c_void_p),
        ("stage_ir_blob_bytes", ctypes.c_uint64),
        ("ingest_handle", ctypes.c_uint64),
        ("fd_stripped_group_indices", ctypes.c_void_p),
        ("num_fd_stripped_groups", ctypes.c_uint32),
        ("max_groups_hint", ctypes.c_uint32),
        ("limit_k", ctypes.c_uint64),
        ("offset_m", ctypes.c_uint64),
        ("stream", ctypes.c_void_p),
        ("device_id", ctypes.c_int32),
        ("_pad0", ctypes.c_uint32),
        ("aux_desc", ctypes.c_void_p),
        ("reserved", ctypes.c_uint64 * 4),
    ]


class TenzzaGpuSchedulerStageResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("rows_processed", ctypes.c_uint64),
        ("rows_emitted", ctypes.c_uint64),
        ("out_num_groups", ctypes.c_uint64),
        ("populated_rgs", ctypes.c_uint64),
        ("populated_bytes", ctypes.c_uint64),
        ("executed_morsel_kind", ctypes.c_uint32),
        ("flags_out", ctypes.c_uint32),
        ("stats", TenzzaGpuSchedulerStats),
        ("out_payload", ctypes.c_void_p),
        ("reserved", ctypes.c_uint64 * 4),
    ]


assert ctypes.sizeof(TenzzaTableDesc) == 24
assert ctypes.sizeof(TenzzaGpuSchedulerStageReq) == 144
assert ctypes.sizeof(TenzzaGpuSchedulerStageResult) == 168


class TenzzaExprInstr(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_uint8),
        ("dst_reg", ctypes.c_uint8),
        ("src0_reg", ctypes.c_uint8),
        ("src1_reg", ctypes.c_uint8),
        ("src2_reg", ctypes.c_uint8),
        ("result_type", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("aux_u8", ctypes.c_uint8),
        ("imm_i64", ctypes.c_int64),
        ("imm_u64", ctypes.c_uint64),
    ]


class TenzzaExprStringLit(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_uint16), ("length", ctypes.c_uint16)]


class TenzzaExprProgramDesc(ctypes.Structure):
    _fields_ = [
        ("num_instructions", ctypes.c_uint16),
        ("output_reg", ctypes.c_uint8),
        ("output_dtype", ctypes.c_uint8),
        ("num_inputs", ctypes.c_uint8),
        ("max_live_regs", ctypes.c_uint8),
        ("num_string_lits", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("string_pool_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("string_lits", TenzzaExprStringLit * 16),
        ("string_pool", ctypes.c_uint8 * 256),
        ("instructions", TenzzaExprInstr * 64),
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

    lib.tenzza_gpu_scheduler_exec_stage.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(TenzzaGpuSchedulerStageReq),
        ctypes.POINTER(TenzzaGpuSchedulerStageResult),
    ]
    lib.tenzza_gpu_scheduler_exec_stage.restype = ctypes.c_int32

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

    lib.tenzza_device_alloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32]
    lib.tenzza_device_alloc.restype = ctypes.c_int32
    lib.tenzza_device_free.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.tenzza_device_free.restype = ctypes.c_int32
    lib.tenzza_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    lib.tenzza_memcpy_h2d.restype = ctypes.c_int32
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

        # 3b. Group hash-table overflow -> exact TENZZA_PRIM_ERR_OVERFLOW (never misclassified as ERR_IO)
        desc.filter_chunks = bp_flt_arr
        desc.payload_chunks = bp_pay_arr
        desc.preds = ctypes.pointer(bp_pred)
        desc.max_groups = 4
        res_ovf = TenzzaGpuSchedScanAggResult()
        rc_ovf = lib.tenzza_gpu_scheduler_exec_scan_agg(handle, ctypes.byref(desc), ctypes.byref(res_ovf))
        assert rc_ovf == TENZZA_PRIM_ERR_OVERFLOW and res_ovf.status == TENZZA_PRIM_ERR_OVERFLOW
        assert res_ovf.stats.io_error_count == 0
        desc.max_groups = 32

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

        # 6. Stats & SIP/Spill empty-desc invalid-arg guards
        st = TenzzaGpuSchedulerStats()
        assert lib.tenzza_gpu_scheduler_stats(handle, ctypes.byref(st)) == TENZZA_PRIM_OK
        assert st.waves_executed > 0

        sip_d, sip_r = TenzzaGpuSchedSipProbeDesc(), TenzzaGpuSchedSipProbeResult()
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(handle, ctypes.byref(sip_d), ctypes.byref(sip_r)) == TENZZA_PRIM_ERR_INVALID_ARG

        sp_d, sp_r = TenzzaGpuSchedSpillAggDesc(), TenzzaGpuSchedSpillAggResult()
        assert lib.tenzza_gpu_scheduler_exec_spill_agg(handle, ctypes.byref(sp_d), ctypes.byref(sp_r)) == TENZZA_PRIM_ERR_INVALID_ARG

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


def _mix64(x: int) -> int:
    m = 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 30)) & m
    x = (x * 0xBF58476D1CE4E5B9) & m
    x = (x ^ (x >> 27)) & m
    x = (x * 0x94D049BB133111EB) & m
    return (x ^ (x >> 31)) & m


def _write_raw_chunk_nullable(
    fd: int,
    cursor: list[int],
    arr: np.ndarray,
    valid: np.ndarray | None,
    row_start: int,
    is_signed: bool,
    is_floating: bool,
) -> TenzzaGpuSchedColChunkMeta:
    n = int(arr.size)
    elem_b = int(arr.dtype.itemsize)
    body = bytearray(struct.pack("<IIII", n, elem_b, 0, 0) + arr.tobytes())
    val_off, val_bytes, null_cnt, vmode = 0, 0, 0, TZDB_VAL_ALL_VALID
    if valid is not None:
        vmode = TZDB_VAL_BITMASK
        val_off = (len(body) + 7) & ~7
        body.extend(b"\x00" * (val_off - len(body)))
        vpack = np.packbits(valid.astype(np.uint8), bitorder="little").tobytes()
        val_bytes = len(vpack)
        body.extend(vpack)
        null_cnt = int((valid == 0).sum())
    off = _pwrite_aligned(fd, cursor, bytes(body))
    nsp = min(TZDB_SUBPAGES_PER_RG, (n + TZDB_SUBPAGE_ROWS - 1) // TZDB_SUBPAGE_ROWS)
    meta = TenzzaGpuSchedColChunkMeta()
    meta.fd = fd
    meta.file_offset = off
    meta.compressed_bytes = len(body)
    meta.uncompressed_bytes = len(body)
    meta.row_start = row_start
    meta.row_count = n
    meta.null_count = null_cnt
    meta.inner_codec = TZDB_INNER_RAW_FIXED
    meta.validity_mode = vmode
    meta.elem_bytes = elem_b
    meta.is_signed = 1 if is_signed else 0
    meta.is_floating = 1 if is_floating else 0
    meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER
    meta.subpage_entry.num_subpages = nsp
    meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS
    meta.subpage_entry.header_bytes = 16
    meta.subpage_entry.valid_offset = val_off
    meta.subpage_entry.valid_bytes = val_bytes
    for s in range(nsp + 1):
        meta.subpage_entry.sp_offsets[s] = 16 + min(n, s * TZDB_SUBPAGE_ROWS) * elem_b
    return meta


def _upload_dev_buf(lib: ctypes.CDLL, arr: np.ndarray, dev: int) -> ctypes.c_void_p:
    d_ptr = ctypes.c_void_p(0)
    assert lib.tenzza_device_alloc(arr.nbytes, ctypes.byref(d_ptr), dev) == TENZZA_PRIM_OK
    assert lib.tenzza_memcpy_h2d(d_ptr, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, dev) == TENZZA_PRIM_OK
    return d_ptr


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for GpuScheduler execution tests")
def test_gpu_scheduler_s3b_sip_probe() -> None:
    """Verifies S3b SIP Bloom Join Probe across INNER/SEMI/ANTI/LEFT, NULL keys, skewed build, pair mode."""
    assert ctypes.sizeof(TenzzaColumnView) == 160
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

    bloom_bits, bloom_seed, ht_slots = 8192, 0x51B10042, 1024
    h_bloom = np.zeros(bloom_bits // 64, dtype=np.uint64)
    h_htk = np.zeros(ht_slots, dtype=np.int64)
    h_hto = np.zeros(ht_slots, dtype=np.uint8)
    h_htp = np.zeros(ht_slots, dtype=np.int64)
    build_ref = {777: [100, 200, 300], 888: [50]}
    for k, pays in build_ref.items():
        h1 = _mix64((k & 0xFFFFFFFFFFFFFFFF) ^ bloom_seed)
        h2 = _mix64(h1 ^ 0x9E3779B97F4A7C15)
        for b in (h1 & (bloom_bits - 1), h2 & (bloom_bits - 1), (h1 + h2) & (bloom_bits - 1)):
            h_bloom[b >> 6] |= np.uint64(1 << (b & 63))
        for p in pays:
            sl = h1 & (ht_slots - 1)
            while h_hto[sl] != 0:
                sl = (sl + 1) & (ht_slots - 1)
            h_hto[sl], h_htk[sl], h_htp[sl] = 1, k, p

    d_bloom = _upload_dev_buf(lib, h_bloom, dev)
    d_htk = _upload_dev_buf(lib, h_htk, dev)
    d_hto = _upload_dev_buf(lib, h_hto, dev)
    d_htp = _upload_dev_buf(lib, h_htp, dev)

    with tempfile.NamedTemporaryFile(prefix="tenzza_c_abi_sip_", delete=False) as tf:
        tmp_path = tf.name
    fd = os.open(tmp_path, os.O_RDWR)
    cursor = [0]
    try:
        num_rgs = 2
        rg_rows = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS
        r_local = np.arange(rg_rows, dtype=np.int64)
        sp_idx = r_local // TZDB_SUBPAGE_ROWS
        pk_list: list[TenzzaGpuSchedColChunkMeta] = []
        pf_list: list[TenzzaGpuSchedColChunkMeta] = []
        pg_list: list[TenzzaGpuSchedColChunkMeta] = []
        pv_list: list[TenzzaGpuSchedColChunkMeta] = []
        exp_inner: dict[int, list[int]] = {}
        exp_semi, exp_anti, exp_left_all, exp_left_bn, exp_left_bsum = 0, 0, 0, 0, 0
        for rg in range(num_rgs):
            hot = ((sp_idx == 1) | (sp_idx == 5)) if rg == 0 else (sp_idx == 12)
            jval = (r_local % 11 != 0).astype(np.uint8)
            pflt = np.isin(sp_idx, [1, 5, 12]).astype(np.int32)
            jk = 100000 + rg * 500000 + r_local
            hit_777 = hot & (jval == 1) & (r_local % 34 == 0)
            hit_888 = hot & (jval == 1) & (r_local % 34 == 17)
            jk = np.where(hit_777, np.int64(777), np.where(hit_888, np.int64(888), jk))
            pgrp = (r_local % 8).astype(np.int64)
            pval = ((r_local % 50) + 1).astype(np.int64)
            r0 = rg * rg_rows
            pk_list.append(_write_raw_chunk_nullable(fd, cursor, jk, jval, r0, True, False))
            pf_list.append(_write_raw_chunk(fd, cursor, pflt, r0, True, False))
            pg_list.append(_write_for_bp_chunk_u16(fd, cursor, pgrp, r0, elem_b=8))
            pv_list.append(_write_raw_chunk(fd, cursor, pval, r0, True, False))

            exp_semi += int(hit_777.sum() + hit_888.sum())
            f_mask = pflt == 1
            exp_anti += int((f_mask & ~(hit_777 | hit_888)).sum())
            exp_left_all += int(f_mask.sum() + 2 * (f_mask & hit_777).sum())
            exp_left_bn += int(3 * (f_mask & hit_777).sum() + (f_mask & hit_888).sum())
            exp_left_bsum += int(600 * (f_mask & hit_777).sum() + 50 * (f_mask & hit_888).sum())
            for g in range(8):
                gm7 = hit_777 & (pgrp == g)
                gm8 = hit_888 & (pgrp == g)
                cnt = int(3 * gm7.sum() + gm8.sum())
                if cnt:
                    ps = int(3 * pval[gm7].sum() + pval[gm8].sum())
                    bs = int(600 * gm7.sum() + 50 * gm8.sum())
                    cur = exp_inner.setdefault(g, [0, 0, 0])
                    cur[0] += cnt
                    cur[1] += ps
                    cur[2] += bs

        pk_arr = (TenzzaGpuSchedColChunkMeta * (2 * num_rgs))(*(pk_list + pf_list))
        pp_arr = (TenzzaGpuSchedColChunkMeta * (2 * num_rgs))(*(pg_list + pv_list))
        gslots = (ctypes.c_uint32 * 1)(0)
        aggs = (TenzzaGpuSchedAggSpec * 3)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 1, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, TENZZA_NO_COL, 2, 0),
        )
        out_gk = np.zeros(64, dtype=np.int64)
        out_cnt = np.zeros(64, dtype=np.uint64)
        out_s1_lo = np.zeros(64, dtype=np.uint64)
        out_s1_hi = np.zeros(64, dtype=np.int64)
        out_s2_lo = np.zeros(64, dtype=np.uint64)
        out_s2_hi = np.zeros(64, dtype=np.int64)
        gk_ptrs = (ctypes.POINTER(ctypes.c_int64) * 1)(out_gk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        lo_ptrs = (ctypes.POINTER(ctypes.c_uint64) * 3)(
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_s1_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_s2_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_ptrs = (ctypes.POINTER(ctypes.c_int64) * 3)(
            None,
            out_s1_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_s2_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )

        # 1. INNER grouped agg -> Bloom skips >= 29/32 sub-pages
        sd = TenzzaGpuSchedSipProbeDesc()
        sd.d_bloom_bits, sd.bloom_num_bits, sd.bloom_hash_seed = d_bloom.value, bloom_bits, bloom_seed
        sd.d_ht_keys, sd.d_ht_occupied, sd.d_ht_payloads, sd.ht_slot_count = d_htk.value, d_hto.value, d_htp.value, ht_slots
        sd.join_kind = TENZZA_GPUSCHED_JOIN_INNER
        sd.num_rgs, sd.num_probe_key_cols, sd.num_probe_payload_cols = num_rgs, 2, 2
        sd.num_group_keys, sd.num_aggs, sd.max_groups = 1, 3, 64
        sd.probe_key_chunks = ctypes.addressof(pk_arr)
        sd.probe_payload_chunks = ctypes.addressof(pp_arr)
        sd.group_key_payload_slots = ctypes.addressof(gslots)
        sd.aggs = ctypes.addressof(aggs)
        sd.out_group_keys, sd.out_agg_lo, sd.out_agg_hi = ctypes.addressof(gk_ptrs), ctypes.addressof(lo_ptrs), ctypes.addressof(hi_ptrs)
        sr = TenzzaGpuSchedSipProbeResult()
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(handle, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_OK
        assert sr.stats.subpages_skipped >= 29 and sr.bloom_pruned_subpages >= 29 and sr.stats.waves_executed > 0
        assert sr.out_row_or_group_count == len(exp_inner)
        for i in range(int(sr.out_row_or_group_count)):
            eg = exp_inner[int(out_gk[i])]
            assert int(out_cnt[i]) == eg[0] and int(out_s1_lo[i]) == eg[1] and int(out_s2_lo[i]) == eg[2]

        # 2. SEMI, ANTI, LEFT (with probe pred col1 == 1) + Pair Mode
        pred = TenzzaGpuSchedPredSpec(col_slot=1, op=TENZZA_GPUSCHED_PRED_EQ, lo_i64=1)
        uaggs = (TenzzaGpuSchedAggSpec * 3)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_COL, TENZZA_NO_COL, 1, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, TENZZA_NO_COL, 2, 0),
        )
        sd.num_group_keys, sd.group_key_payload_slots, sd.out_group_keys = 0, 0, 0
        sd.aggs = ctypes.addressof(uaggs)
        sd.join_kind, sd.num_aggs = TENZZA_GPUSCHED_JOIN_SEMI, 1
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(handle, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_OK
        assert int(out_cnt[0]) == exp_semi and sr.bloom_pruned_subpages >= 29

        sd.join_kind, sd.num_probe_preds, sd.probe_preds = TENZZA_GPUSCHED_JOIN_ANTI, 1, ctypes.addressof(pred)
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(handle, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_OK
        assert int(out_cnt[0]) == exp_anti

        sd.join_kind, sd.num_aggs = TENZZA_GPUSCHED_JOIN_LEFT, 3
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(handle, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_OK
        assert int(out_cnt[0]) == exp_left_all and int(out_s1_lo[0]) == exp_left_bn and int(out_s2_lo[0]) == exp_left_bsum

        # Pair Emission Mode
        prids = np.zeros(8192, dtype=np.int64)
        pbpay = np.zeros(8192, dtype=np.uint64)
        pbval = np.zeros(8192, dtype=np.uint8)
        prp = (ctypes.POINTER(ctypes.c_int64) * 1)(prids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        pbpp = (ctypes.POINTER(ctypes.c_uint64) * 1)(pbpay.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
        pbvp = (ctypes.POINTER(ctypes.c_uint8) * 1)(pbval.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        sd.join_kind, sd.num_probe_preds, sd.num_aggs, sd.max_groups = TENZZA_GPUSCHED_JOIN_INNER, 0, 0, 8192
        sd.out_group_keys, sd.out_agg_lo, sd.out_agg_hi, sd.out_agg_valid = ctypes.addressof(prp), ctypes.addressof(pbpp), 0, ctypes.addressof(pbvp)
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(handle, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_OK
        assert sr.out_row_or_group_count == sum(v[0] for v in exp_inner.values()) and np.all(pbval[: sr.out_row_or_group_count] == 1)

        # Zero-match empty build
        sd.ht_slot_count, sd.d_bloom_bits, sd.bloom_num_bits = 0, 0, 0
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(handle, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_OK
        assert sr.out_row_or_group_count == 0 and sr.stats.subpages_skipped == 32
    finally:
        for dp in (d_bloom, d_htk, d_hto, d_htp):
            lib.tenzza_device_free(dp, dev)
        lib.tenzza_gpu_scheduler_destroy(handle)
        os.close(fd)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for GpuScheduler execution tests")
def test_gpu_scheduler_s3b_spill_agg() -> None:
    """Verifies S3b High-NDV Spill/Unspill (Tier-1 Pinned + Tier-2 NVMe, .tzdb + resident, IO err)."""
    lib = _load_engine()
    dev = 0
    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    live_before = arb.query_live_bytes

    cfg = TenzzaGpuSchedulerConfig()
    cfg.vram_pool_budget_bytes = 4 << 20
    cfg.host_spill_cap_bytes = 256 << 10  # Forces Tier-1 pinned -> Tier-2 NVMe temp spillover
    cfg.sq_ring_capacity = 1024
    cfg.wave_budget_ms = 2
    cfg.max_in_flight_ios = 64
    cfg.enable_coalescing = 1
    cfg.prefer_o_direct = 1

    handle = ctypes.c_uint64(0)
    assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg), ctypes.byref(handle)) == TENZZA_PRIM_OK

    with tempfile.NamedTemporaryFile(prefix="tenzza_c_abi_spill_", delete=False) as tf:
        tmp_path = tf.name
    fd = os.open(tmp_path, os.O_RDWR)
    cursor = [0]
    d_rk = ctypes.c_void_p(0)
    d_rv = ctypes.c_void_p(0)
    try:
        num_rgs, rg_rows, ndv = 2, TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS, 16384
        g_chunks, s_chunks, u_chunks = [], [], []
        exp: dict[int, list[int]] = {}
        for rg in range(num_rgs):
            gid = (rg * rg_rows + np.arange(rg_rows, dtype=np.int64)) % ndv
            gk = gid - 8000
            sv = ((np.arange(rg_rows, dtype=np.int64) % 101) - 50).astype(np.int64)
            uv = (np.uint64(1 << 63) + (np.arange(rg_rows, dtype=np.uint64) % 1000)).astype(np.uint64)
            r0 = rg * rg_rows
            g_chunks.append(_write_raw_chunk(fd, cursor, gk, r0, True, False))
            s_chunks.append(_write_raw_chunk(fd, cursor, sv, r0, True, False))
            u_chunks.append(_write_raw_chunk(fd, cursor, uv, r0, False, False))
            for k_val, c_v, s_v, u_v in zip(
                np.arange(ndv, dtype=np.int64) - 8000,
                np.bincount(gid, minlength=ndv),
                np.bincount(gid, weights=sv, minlength=ndv),
                np.bincount(gid, weights=(uv - np.uint64(1 << 63)).astype(np.float64), minlength=ndv),
            ):
                cur = exp.setdefault(int(k_val), [0, 0, 0])
                cur[0] += int(c_v)
                cur[1] += int(round(s_v))
                cur[2] += int(c_v) * (1 << 63) + int(round(u_v))

        in_arr = (TenzzaGpuSchedColChunkMeta * (3 * num_rgs))(*(g_chunks + s_chunks + u_chunks))
        gslots = (ctypes.c_uint32 * 1)(0)
        aggs = (TenzzaGpuSchedAggSpec * 3)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 1, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 2, 2, 0),
        )
        max_g = 32768
        out_gk = np.zeros(max_g, dtype=np.int64)
        out_cnt = np.zeros(max_g, dtype=np.uint64)
        out_s1_lo = np.zeros(max_g, dtype=np.uint64)
        out_s1_hi = np.zeros(max_g, dtype=np.int64)
        out_s2_lo = np.zeros(max_g, dtype=np.uint64)
        out_s2_hi = np.zeros(max_g, dtype=np.int64)
        gk_ptrs = (ctypes.POINTER(ctypes.c_int64) * 1)(out_gk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        lo_ptrs = (ctypes.POINTER(ctypes.c_uint64) * 3)(
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_s1_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_s2_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_ptrs = (ctypes.POINTER(ctypes.c_int64) * 3)(
            None,
            out_s1_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_s2_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )

        # 1. Cold .tzdb High-NDV Spill/Unspill (Tier-1 + Tier-2)
        spd = TenzzaGpuSchedSpillAggDesc()
        spd.vram_budget_bytes = 4 << 20
        spd.num_rgs, spd.num_input_cols, spd.num_group_keys, spd.num_aggs = num_rgs, 3, 1, 3
        spd.num_radix_partitions, spd.max_groups = 16, max_g
        spd.input_chunks = ctypes.addressof(in_arr)
        spd.group_key_col_slots = ctypes.addressof(gslots)
        spd.aggs = ctypes.addressof(aggs)
        spd.out_group_keys, spd.out_agg_lo, spd.out_agg_hi = ctypes.addressof(gk_ptrs), ctypes.addressof(lo_ptrs), ctypes.addressof(hi_ptrs)
        spr = TenzzaGpuSchedSpillAggResult()
        assert lib.tenzza_gpu_scheduler_exec_spill_agg(handle, ctypes.byref(spd), ctypes.byref(spr)) == TENZZA_PRIM_OK
        assert spr.stats.spill_bytes > (256 << 10) and spr.stats.unspill_bytes == spr.stats.spill_bytes
        assert spr.partitions_spilled == 16 and spr.out_group_count == ndv
        for i in range(int(spr.out_group_count)):
            eg = exp[int(out_gk[i])]
            got_s1 = (int(out_s1_hi[i]) << 64) | int(out_s1_lo[i])
            got_s2 = ((int(out_s2_hi[i]) & 0xFFFFFFFFFFFFFFFF) << 64) | int(out_s2_lo[i])
            assert int(out_cnt[i]) == eg[0] and got_s1 == eg[1] and got_s2 == eg[2]

        # 2. Resident VRAM input columns spill/unspill
        res_n, res_ndv = 131072, 8192
        rk = (np.arange(res_n, dtype=np.int64) % res_ndv).astype(np.int64)
        rv = ((np.arange(res_n, dtype=np.int64) % 97) - 40).astype(np.int64)
        d_rk = _upload_dev_buf(lib, rk, dev)
        d_rv = _upload_dev_buf(lib, rv, dev)
        rcols = (TenzzaColumnView * 2)()
        rcols[0].d_data, rcols[0].row_count, rcols[0].dtype, rcols[0].storage_kind = d_rk.value, res_n, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
        rcols[1].d_data, rcols[1].row_count, rcols[1].dtype, rcols[1].storage_kind = d_rv.value, res_n, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
        rdesc = TenzzaGpuSchedSpillAggDesc.from_buffer_copy(spd)
        rdesc.vram_budget_bytes = 2 << 20
        rdesc.num_rgs, rdesc.num_input_cols, rdesc.num_aggs = 1, 2, 2
        rdesc.input_chunks, rdesc.resident_cols = 0, ctypes.addressof(rcols)
        assert lib.tenzza_gpu_scheduler_exec_spill_agg(handle, ctypes.byref(rdesc), ctypes.byref(spr)) == TENZZA_PRIM_OK
        assert spr.stats.spill_bytes > 0 and spr.stats.unspill_bytes == spr.stats.spill_bytes and spr.out_group_count == res_ndv

        # 3. Injected Tier-2 spill I/O error (< 100 ms) + clean zero-VRAM cleanup
        bcfg = TenzzaGpuSchedulerConfig.from_buffer_copy(cfg)
        bcfg.host_spill_cap_bytes = 1
        bcfg.spill_temp_dir = b"/nonexistent_tenzza_spill_dir_xyz"
        bh = ctypes.c_uint64(0)
        assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(bcfg), ctypes.byref(bh)) == TENZZA_PRIM_OK
        t0 = time.perf_counter()
        rc_io = lib.tenzza_gpu_scheduler_exec_spill_agg(bh, ctypes.byref(spd), ctypes.byref(spr))
        assert rc_io == TENZZA_PRIM_ERR_IO and (time.perf_counter() - t0) * 1000.0 < 100.0
        assert lib.tenzza_gpu_scheduler_destroy(bh) == TENZZA_PRIM_OK

        # 4. CancellationToken abort
        tok = ctypes.c_uint64(0)
        assert lib.tenzza_cancel_token_create(dev, ctypes.byref(tok)) == TENZZA_PRIM_OK
        assert lib.tenzza_cancel_token_trigger(tok) == TENZZA_PRIM_OK
        spd.cancel_token_handle = tok.value
        assert lib.tenzza_gpu_scheduler_exec_spill_agg(handle, ctypes.byref(spd), ctypes.byref(spr)) == TENZZA_PRIM_ERR_CANCELLED
        assert lib.tenzza_cancel_token_destroy(tok) == TENZZA_PRIM_OK
    finally:
        if d_rk.value:
            lib.tenzza_device_free(d_rk, dev)
        if d_rv.value:
            lib.tenzza_device_free(d_rv, dev)
        lib.tenzza_gpu_scheduler_destroy(handle)
        os.close(fd)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for GpuScheduler execution tests")
def test_gpu_scheduler_s3b_review_regressions() -> None:
    """Covers S3b review P1/P2 fixes: >1100 Tier-2 NVMe slabs (single FD), float aggs on INT64/UINT64,
    LEFT/ANTI empty build, pair overflow, BOOL E3 probe pred, and row_count/opcode validation."""
    lib = _load_engine()
    dev = 0
    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    live_before = arb.query_live_bytes

    # 1. > 1,100 Tier-2 NVMe spill slabs in a single exec_spill_agg session (zero EMFILE!)
    cfg_many = TenzzaGpuSchedulerConfig()
    cfg_many.vram_pool_budget_bytes = 460 << 10
    cfg_many.host_spill_cap_bytes = 1  # Force ALL slabs to Tier-2 shared unlinked NVMe temp file
    cfg_many.sq_ring_capacity = 1024
    cfg_many.wave_budget_ms = 2
    cfg_many.max_in_flight_ios = 64
    cfg_many.enable_coalescing = 1
    cfg_many.prefer_o_direct = 1

    h_many = ctypes.c_uint64(0)
    assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg_many), ctypes.byref(h_many)) == TENZZA_PRIM_OK
    d_mk, d_mv, d_mu = ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0)
    try:
        n_rows, ndv = 420_000, 512
        idx = np.arange(n_rows, dtype=np.int64)
        mk = (idx % ndv).astype(np.int64)
        mv = ((idx % 101) - 50).astype(np.int64)
        d_mk = _upload_dev_buf(lib, mk, dev)
        d_mv = _upload_dev_buf(lib, mv, dev)
        rcols = (TenzzaColumnView * 2)()
        rcols[0].d_data, rcols[0].row_count, rcols[0].dtype, rcols[0].storage_kind = d_mk.value, n_rows, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
        rcols[1].d_data, rcols[1].row_count, rcols[1].dtype, rcols[1].storage_kind = d_mv.value, n_rows, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT

        gslots = (ctypes.c_uint32 * 1)(0)
        aggs = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 1, 0),
        )
        out_gk = np.zeros(1024, dtype=np.int64)
        out_cnt = np.zeros(1024, dtype=np.uint64)
        out_slo = np.zeros(1024, dtype=np.uint64)
        out_shi = np.zeros(1024, dtype=np.int64)
        gk_p = (ctypes.POINTER(ctypes.c_int64) * 1)(out_gk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        lo_p = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_slo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_p = (ctypes.POINTER(ctypes.c_int64) * 2)(None, out_shi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))

        spd = TenzzaGpuSchedSpillAggDesc()
        spd.vram_budget_bytes = 460 << 10
        spd.num_rgs, spd.num_input_cols, spd.num_group_keys, spd.num_aggs = 1, 2, 1, 2
        spd.num_radix_partitions, spd.max_groups = 32, 1024
        spd.resident_cols = ctypes.addressof(rcols)
        spd.group_key_col_slots = ctypes.addressof(gslots)
        spd.aggs = ctypes.addressof(aggs)
        spd.out_group_keys, spd.out_agg_lo, spd.out_agg_hi = ctypes.addressof(gk_p), ctypes.addressof(lo_p), ctypes.addressof(hi_p)
        spr = TenzzaGpuSchedSpillAggResult()
        assert lib.tenzza_gpu_scheduler_exec_spill_agg(h_many, ctypes.byref(spd), ctypes.byref(spr)) == TENZZA_PRIM_OK
        # 420,000 rows * 24B / 8192B slabs => >= 1,235 Tier-2 slabs (> 1,100, exceeding RLIMIT_NOFILE=1024)
        assert spr.stats.spill_bytes >= 1100 * 8192
        assert spr.stats.unspill_bytes == spr.stats.spill_bytes
        assert spr.partitions_spilled == 32 and spr.out_group_count == ndv
        exp_cnt = np.bincount(mk, minlength=ndv)
        exp_sum = np.bincount(mk, weights=mv, minlength=ndv)
        for i in range(int(spr.out_group_count)):
            g = int(out_gk[i])
            got_s = (int(out_shi[i]) << 64) | int(out_slo[i])
            assert int(out_cnt[i]) == int(exp_cnt[g]) and got_s == int(round(exp_sum[g]))

        # 2. SUM_F64 / MIN_F64 / MAX_F64 over negative INT64 and UINT64 >= 2^63 in exec_spill_agg
        n_f = 65_536
        fk = (np.arange(n_f, dtype=np.int64) % 64).astype(np.int64)
        fi = np.where((np.arange(n_f) % 2) == 0, np.int64(-1000) - (np.arange(n_f, dtype=np.int64) % 100), np.int64(250)).astype(np.int64)
        fu = (np.uint64(1 << 63) + (np.arange(n_f, dtype=np.uint64) % 1000) * np.uint64(1024)).astype(np.uint64)
        d_fk = _upload_dev_buf(lib, fk, dev)
        d_fi = _upload_dev_buf(lib, fi, dev)
        d_mu = _upload_dev_buf(lib, fu, dev)
        try:
            fcols = (TenzzaColumnView * 3)()
            fcols[0].d_data, fcols[0].row_count, fcols[0].dtype, fcols[0].storage_kind = d_fk.value, n_f, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
            fcols[1].d_data, fcols[1].row_count, fcols[1].dtype, fcols[1].storage_kind = d_fi.value, n_f, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
            fcols[2].d_data, fcols[2].row_count, fcols[2].dtype, fcols[2].storage_kind = d_mu.value, n_f, TENZZA_DTYPE_U64, TENZZA_STORAGE_FLAT
            faggs = (TenzzaGpuSchedAggSpec * 6)(
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_F64, 1, 0, 0),
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_MIN_F64, 1, 1, 0),
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_MAX_F64, 1, 2, 0),
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_F64, 2, 3, 0),
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_MIN_F64, 2, 4, 0),
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_MAX_F64, 2, 5, 0),
            )
            f_out = [np.zeros(128, dtype=np.uint64) for _ in range(6)]
            f_lop = (ctypes.POINTER(ctypes.c_uint64) * 6)(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) for a in f_out])
            fdesc = TenzzaGpuSchedSpillAggDesc()
            fdesc.vram_budget_bytes = 2 << 20
            fdesc.num_rgs, fdesc.num_input_cols, fdesc.num_group_keys, fdesc.num_aggs = 1, 3, 1, 6
            fdesc.num_radix_partitions, fdesc.max_groups = 8, 128
            fdesc.resident_cols = ctypes.addressof(fcols)
            fdesc.group_key_col_slots = ctypes.addressof(gslots)
            fdesc.aggs = ctypes.addressof(faggs)
            fdesc.out_group_keys, fdesc.out_agg_lo = ctypes.addressof(gk_p), ctypes.addressof(f_lop)
            # Re-create normal 4 MiB handle for clean run
            cfg_ok = TenzzaGpuSchedulerConfig.from_buffer_copy(cfg_many)
            cfg_ok.vram_pool_budget_bytes = 4 << 20
            h_ok = ctypes.c_uint64(0)
            assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg_ok), ctypes.byref(h_ok)) == TENZZA_PRIM_OK
            try:
                assert lib.tenzza_gpu_scheduler_exec_spill_agg(h_ok, ctypes.byref(fdesc), ctypes.byref(spr)) == TENZZA_PRIM_OK
                assert spr.out_group_count == 64
                vals_f = [a[:64].view(np.float64) for a in f_out]
                for i in range(64):
                    g = int(out_gk[i])
                    gm = fk == g
                    assert np.isfinite(vals_f[0][i]) and vals_f[0][i] == pytest.approx(float(fi[gm].sum()), rel=1e-12)
                    assert vals_f[1][i] == float(fi[gm].min()) and vals_f[2][i] == float(fi[gm].max())
                    assert vals_f[3][i] == pytest.approx(float(fu[gm].astype(np.float64).sum()), rel=1e-12)
                    assert vals_f[4][i] == float(int(fu[gm].min())) and vals_f[5][i] == float(int(fu[gm].max()))

                # Invalid agg_op -> INVALID_ARG
                bad_agg = TenzzaGpuSchedAggSpec(99, 1, 0, 0)
                fdesc.num_aggs, fdesc.aggs = 1, ctypes.addressof(bad_agg)
                assert lib.tenzza_gpu_scheduler_exec_spill_agg(h_ok, ctypes.byref(fdesc), ctypes.byref(spr)) == TENZZA_PRIM_ERR_INVALID_ARG
            finally:
                lib.tenzza_gpu_scheduler_destroy(h_ok)
        finally:
            for p in (d_fk, d_fi, d_mu):
                lib.tenzza_device_free(p, dev)
            d_mu = ctypes.c_void_p(0)
    finally:
        for p in (d_mk, d_mv, d_mu):
            if p.value:
                lib.tenzza_device_free(p, dev)
        lib.tenzza_gpu_scheduler_destroy(h_many)

    # 3. SIP Probe regressions: LEFT/ANTI empty build, pair overflow, BOOL E3 pred, row_count & op validation
    cfg_s = TenzzaGpuSchedulerConfig()
    cfg_s.vram_pool_budget_bytes = 32 << 20
    cfg_s.host_spill_cap_bytes = 16 << 20
    cfg_s.sq_ring_capacity = 1024
    cfg_s.wave_budget_ms = 2
    cfg_s.max_in_flight_ios = 64
    cfg_s.enable_coalescing = 1
    h_s = ctypes.c_uint64(0)
    assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg_s), ctypes.byref(h_s)) == TENZZA_PRIM_OK
    with tempfile.NamedTemporaryFile(prefix="tenzza_c_abi_s3b_reg_", delete=False) as tf:
        tmp_path = tf.name
    fd = os.open(tmp_path, os.O_RDWR)
    cursor = [0]
    d_htk, d_hto, d_htp = ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0)
    try:
        n_rg = 4096
        jk = (np.arange(n_rg, dtype=np.int64) % 16).astype(np.int64)
        jval = (np.arange(n_rg) % 7 != 0).astype(np.uint8)
        bcol = (np.arange(n_rg) % 3 == 0).astype(np.uint8)
        pcol = np.arange(n_rg, dtype=np.int64)
        c_jk = _write_raw_chunk_nullable(fd, cursor, jk, jval, 0, True, False)
        c_bc = _write_raw_chunk(fd, cursor, bcol, 0, False, False)
        c_pc = _write_raw_chunk(fd, cursor, pcol, 0, True, False)
        pk_arr = (TenzzaGpuSchedColChunkMeta * 2)(c_jk, c_bc)
        pp_arr = (TenzzaGpuSchedColChunkMeta * 1)(c_pc)

        out_cnt = np.zeros(4, dtype=np.uint64)
        out_bn = np.zeros(4, dtype=np.uint64)
        lo2 = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_bn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        ag2 = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_COL, 0, 1, 0),
        )

        # (a) LEFT & ANTI with ht_slot_count == 0 (empty Build HT)
        sd = TenzzaGpuSchedSipProbeDesc()
        sd.num_rgs, sd.num_probe_key_cols, sd.num_probe_payload_cols = 1, 2, 1
        sd.num_aggs, sd.max_groups = 2, 16
        sd.probe_key_chunks, sd.probe_payload_chunks = ctypes.addressof(pk_arr), ctypes.addressof(pp_arr)
        sd.aggs, sd.out_agg_lo = ctypes.addressof(ag2), ctypes.addressof(lo2)
        sr = TenzzaGpuSchedSipProbeResult()
        for jk_kind in (TENZZA_GPUSCHED_JOIN_LEFT, TENZZA_GPUSCHED_JOIN_ANTI):
            sd.join_kind = jk_kind
            assert lib.tenzza_gpu_scheduler_exec_sip_probe(h_s, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_OK
            assert int(out_cnt[0]) == n_rg and int(out_bn[0]) == n_rg

        # (b) BOOL E3 probe predicate on 1-byte RAW_FIXED column (tests P1-4 TENZZA_DTYPE_BOOL promotion!)
        e3 = TenzzaExprProgramDesc()
        e3.num_instructions = 1
        e3.output_reg = 0
        e3.output_dtype = TENZZA_DTYPE_BOOL
        e3.num_inputs = 2
        e3.max_live_regs = 1
        e3.instructions[0] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 0, 1, 0, 0, TENZZA_DTYPE_BOOL, 0, 0, 0, 0)
        bpred = TenzzaGpuSchedPredSpec()
        bpred.e3_prog_or_null = ctypes.addressof(e3)
        sd.join_kind = TENZZA_GPUSCHED_JOIN_LEFT
        sd.num_probe_preds, sd.probe_preds = 1, ctypes.addressof(bpred)
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(h_s, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_OK
        assert int(out_cnt[0]) == int((bcol == 1).sum())

        # (c) pair_mode max_groups overflow -> TENZZA_PRIM_ERR_OVERFLOW
        h_htk = np.zeros(64, dtype=np.int64)
        h_hto = np.zeros(64, dtype=np.uint8)
        h_htp = np.zeros(64, dtype=np.int64)
        sl = _mix64(1) & 63
        h_hto[sl], h_htk[sl], h_htp[sl] = 1, 1, 999
        d_htk, d_hto, d_htp = _upload_dev_buf(lib, h_htk, dev), _upload_dev_buf(lib, h_hto, dev), _upload_dev_buf(lib, h_htp, dev)
        prid = np.zeros(4, dtype=np.int64)
        ppay = np.zeros(4, dtype=np.uint64)
        pvp = (ctypes.POINTER(ctypes.c_int64) * 1)(prid.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        ppp = (ctypes.POINTER(ctypes.c_uint64) * 1)(ppay.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
        sd.d_ht_keys, sd.d_ht_occupied, sd.d_ht_payloads, sd.ht_slot_count = d_htk.value, d_hto.value, d_htp.value, 64
        sd.join_kind, sd.num_probe_preds, sd.num_aggs, sd.max_groups = TENZZA_GPUSCHED_JOIN_INNER, 0, 0, 2
        sd.out_group_keys, sd.out_agg_lo = ctypes.addressof(pvp), ctypes.addressof(ppp)
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(h_s, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_ERR_OVERFLOW

        # (d) Mismatched per-RG row_count in both exec_sip_probe (key & payload) and exec_spill_agg + invalid pred op
        bad_pk = (TenzzaGpuSchedColChunkMeta * 2)(c_jk, TenzzaGpuSchedColChunkMeta.from_buffer_copy(c_bc))
        bad_pk[1].row_count = n_rg - 1
        sd.max_groups, sd.probe_key_chunks = 512, ctypes.addressof(bad_pk)
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(h_s, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_ERR_INVALID_ARG
        sd.probe_key_chunks = ctypes.addressof(pk_arr)
        bad_pp = (TenzzaGpuSchedColChunkMeta * 1)(TenzzaGpuSchedColChunkMeta.from_buffer_copy(c_pc))
        bad_pp[0].row_count = n_rg - 1
        sd.probe_payload_chunks = ctypes.addressof(bad_pp)
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(h_s, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_ERR_INVALID_ARG
        sd.probe_payload_chunks = ctypes.addressof(pp_arr)
        bad_pred = TenzzaGpuSchedPredSpec(col_slot=0, op=99)
        sd.num_probe_preds, sd.probe_preds = 1, ctypes.addressof(bad_pred)
        assert lib.tenzza_gpu_scheduler_exec_sip_probe(h_s, ctypes.byref(sd), ctypes.byref(sr)) == TENZZA_PRIM_ERR_INVALID_ARG

        sp_bad = TenzzaGpuSchedSpillAggDesc()
        sp_bad.num_rgs, sp_bad.num_input_cols, sp_bad.num_aggs, sp_bad.max_groups = 1, 2, 1, 16
        sp_bad.input_chunks = ctypes.addressof(bad_pk)
        sp_bad.aggs, sp_bad.out_agg_lo = ctypes.addressof(ag2), ctypes.addressof(lo2)
        sp_res = TenzzaGpuSchedSpillAggResult()
        assert lib.tenzza_gpu_scheduler_exec_spill_agg(h_s, ctypes.byref(sp_bad), ctypes.byref(sp_res)) == TENZZA_PRIM_ERR_INVALID_ARG
    finally:
        for p in (d_htk, d_hto, d_htp):
            if p.value:
                lib.tenzza_device_free(p, dev)
        lib.tenzza_gpu_scheduler_destroy(h_s)
        os.close(fd)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before


def _make_expr_a_mul_one_minus_b(col_a: int, col_b: int, num_inputs: int) -> TenzzaExprProgramDesc:
    prog = TenzzaExprProgramDesc()
    prog.num_instructions = 5
    prog.output_reg = 4
    prog.output_dtype = TENZZA_DTYPE_F64
    prog.num_inputs = num_inputs
    prog.max_live_regs = 5
    prog.instructions[0] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 0, col_a, 0, 0, TENZZA_DTYPE_F64, 0, 0, 0, 0)
    prog.instructions[1] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 1, col_b, 0, 0, TENZZA_DTYPE_F64, 0, 0, 0, 0)
    prog.instructions[2] = TenzzaExprInstr(TENZZA_EOP_CONSTANT, 2, 0, 0, 0, TENZZA_DTYPE_F64, 0, 0, 0x3FF0000000000000, 0)
    prog.instructions[3] = TenzzaExprInstr(TENZZA_EOP_SUBTRACT, 3, 2, 1, 0, TENZZA_DTYPE_F64, 0, 0, 0, 0)
    prog.instructions[4] = TenzzaExprInstr(TENZZA_EOP_MULTIPLY, 4, 0, 3, 0, TENZZA_DTYPE_F64, 0, 0, 0, 0)
    return prog


def _make_having_count_cmp(op: int, thr: int) -> TenzzaExprProgramDesc:
    prog = TenzzaExprProgramDesc()
    prog.num_instructions = 3
    prog.output_reg = 2
    prog.output_dtype = TENZZA_DTYPE_BOOL
    prog.num_inputs = 2
    prog.max_live_regs = 3
    prog.instructions[0] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 0, 0)
    prog.instructions[1] = TenzzaExprInstr(TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, thr, 0)
    prog.instructions[2] = TenzzaExprInstr(op, 2, 0, 1, 0, TENZZA_DTYPE_BOOL, 0, 0, 0, 0)
    return prog


def _make_having_count_ge(thr: int) -> TenzzaExprProgramDesc:
    return _make_having_count_cmp(TENZZA_EOP_GREATER_THAN_OR_EQUAL, thr)


def _pack_wave_stage_blob(comp_prog: TenzzaExprProgramDesc, having_prog: TenzzaExprProgramDesc) -> ctypes.Array:
    raw = struct.pack("<IIII", 0x57535A54, 1, 1, 1) + bytes(comp_prog) + bytes(having_prog)
    return (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)


def test_exec_stage_unified_wave_c_api() -> None:
    """P4-2 AC-9.1: Unified tenzza_gpu_scheduler_exec_stage across COLD_SUBPAGE,
    WARM_STORE_REF (0-I/O + StageEmitter::EmitWaveKernel), SIP_PROBE_AGG, HAVING,
    GPU TopN LIMIT+OFFSET, fd_stripped_group_indices, and DuckDB exact parity."""
    if not is_gpu_available():
        pytest.skip("GPU unavailable")
    import duckdb  # noqa: PLC0415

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
    h = ctypes.c_uint64(0)
    assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg), ctypes.byref(h)) == TENZZA_PRIM_OK

    con = duckdb.connect(":memory:")
    with tempfile.NamedTemporaryFile(prefix="tenzza_c_abi_p4_2_", delete=False) as tf:
        tmp_path = tf.name
    fd = os.open(tmp_path, os.O_RDWR)
    cursor = [0]
    dev_ptrs: list[ctypes.c_void_p] = []
    try:
        # 1. Fail-closed validation (null req/out, bad struct_size, bad handle/morsel_kind)
        req_bad = TenzzaGpuSchedulerStageReq()
        res_bad = TenzzaGpuSchedulerStageResult()
        assert lib.tenzza_gpu_scheduler_exec_stage(h, None, ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG
        assert res_bad.struct_size == ctypes.sizeof(TenzzaGpuSchedulerStageResult)
        assert res_bad.status == TENZZA_PRIM_ERR_INVALID_ARG
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(req_bad), None) == TENZZA_PRIM_ERR_INVALID_ARG
        req_bad.struct_size = 64
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(req_bad), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG
        req_bad.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
        req_bad.device_id = dev
        assert lib.tenzza_gpu_scheduler_exec_stage(0, ctypes.byref(req_bad), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG
        req_bad.morsel_kind = 99
        req_bad.stage_op_kind = TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(req_bad), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG

        # 2. COLD_SUBPAGE: SUM(a*(1-b)) + HAVING + GPU TopN (LIMIT=5, OFFSET=2) + fd_stripped_group_indices
        rg_rows = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS
        r_idx = np.arange(rg_rows, dtype=np.int64)
        flt = np.where(((r_idx // TZDB_SUBPAGE_ROWS) % 4) == 1, 1, 0).astype(np.int32)
        g0 = (r_idx % 16).astype(np.int64)
        g1 = (g0 * 100 + 7).astype(np.int64)
        va = ((g0 + 1) * 10 + (r_idx % 7)).astype(np.float64)
        vb = (0.05 * (r_idx % 5)).astype(np.float64)

        con.register("cold_df", {"flt": flt, "g0": g0, "g1": g1, "a": va, "b": vb})
        expected_cold = con.execute(
            "SELECT g0, g1, COUNT(*) AS c, SUM(a * (1.0 - b)) AS rev "
            "FROM cold_df WHERE flt = 1 GROUP BY g0, g1 HAVING COUNT(*) >= 1500 "
            "ORDER BY rev DESC, g0 ASC LIMIT 5 OFFSET 2"
        ).fetchall()
        assert len(expected_cold) == 5

        c_flt = _write_raw_chunk(fd, cursor, flt, 0, True, False)
        c_g0 = _write_raw_chunk(fd, cursor, g0, 0, True, False)
        c_g1 = _write_raw_chunk(fd, cursor, g1, 0, True, False)
        c_va = _write_raw_chunk(fd, cursor, va, 0, False, True)
        c_vb = _write_raw_chunk(fd, cursor, vb, 0, False, True)
        p_arr = (TenzzaGpuSchedColChunkMeta * 4)(c_g0, c_g1, c_va, c_vb)
        pred = TenzzaGpuSchedPredSpec(col_slot=0, op=TENZZA_GPUSCHED_PRED_EQ, lo_i64=1)
        gslots = (ctypes.c_uint32 * 2)(0, 1)
        fd_strip = (ctypes.c_uint32 * 1)(1)
        aggs = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_F64, TENZZA_NO_COL, 1, 0),
        )
        og0 = np.zeros(32, dtype=np.int64)
        og1 = np.zeros(32, dtype=np.int64)
        ocnt = np.zeros(32, dtype=np.uint64)
        orev = np.zeros(32, dtype=np.uint64)
        og_ptrs = (ctypes.POINTER(ctypes.c_int64) * 2)(
            og0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            og1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        lo_ptrs = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            ocnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            orev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        cdesc = TenzzaGpuSchedScanAggDesc()
        cdesc.num_rgs, cdesc.num_filter_cols, cdesc.num_payload_cols = 1, 1, 4
        cdesc.num_preds, cdesc.num_group_keys, cdesc.num_aggs, cdesc.max_groups = 1, 2, 2, 32
        cdesc.order_desc, cdesc.order_agg_slot = 1, 1
        cdesc.filter_chunks = ctypes.pointer(c_flt)
        cdesc.payload_chunks = ctypes.cast(p_arr, ctypes.POINTER(TenzzaGpuSchedColChunkMeta))
        cdesc.preds = ctypes.pointer(pred)
        cdesc.group_key_payload_slots = gslots
        cdesc.aggs = aggs
        cdesc.out_group_keys = og_ptrs
        cdesc.out_agg_lo = lo_ptrs

        cold_blob = _pack_wave_stage_blob(_make_expr_a_mul_one_minus_b(2, 3, 4), _make_having_count_ge(1500))
        sreq = TenzzaGpuSchedulerStageReq()
        sreq.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
        sreq.morsel_kind = TENZZA_MORSEL_COLD_SUBPAGE
        sreq.stage_op_kind = (
            TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG
            | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
            | TENZZA_SCHED_STAGE_OP_TOP_N
        )
        sreq.stage_plan_desc = ctypes.addressof(cdesc)
        sreq.stage_plan_bytes = ctypes.sizeof(cdesc)
        sreq.stage_ir_blob = ctypes.addressof(cold_blob)
        sreq.stage_ir_blob_bytes = ctypes.sizeof(cold_blob)
        sreq.fd_stripped_group_indices = ctypes.addressof(fd_strip)
        sreq.num_fd_stripped_groups = 1
        sreq.limit_k = 5
        sreq.offset_m = 2
        sreq.device_id = dev
        sres = TenzzaGpuSchedulerStageResult()
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(sreq), ctypes.byref(sres)) == TENZZA_PRIM_OK
        assert sres.executed_morsel_kind == TENZZA_MORSEL_COLD_SUBPAGE
        assert sres.out_num_groups == 5 and sres.rows_emitted == 5 and sres.stats.waves_executed > 0
        rev_f = orev[:5].view(np.float64)
        for i, (eg0, eg1, ecnt, erev) in enumerate(expected_cold):
            assert int(og0[i]) == eg0 and int(og1[i]) == eg1 and int(ocnt[i]) == ecnt
            assert float(rev_f[i]) == pytest.approx(float(erev), rel=1e-11)

        # Bad fd_stripped (stripping all keys -> INVALID_ARG)
        bad_fd = (ctypes.c_uint32 * 2)(0, 1)
        sreq.fd_stripped_group_indices = ctypes.addressof(bad_fd)
        sreq.num_fd_stripped_groups = 2
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(sreq), ctypes.byref(sres)) == TENZZA_PRIM_ERR_INVALID_ARG

        # 3. WARM_STORE_REF zero-I/O GPU morsel stage (150k rows -> 3 morsels via StageEmitter::EmitWaveKernel)
        n_warm = 150000
        wr = np.arange(n_warm, dtype=np.int64)
        wg0 = (wr % 12).astype(np.int64)
        wg1 = (wg0 * 50 + 3).astype(np.int64)
        wa = ((wg0 + 2) * 5 + (wr % 9)).astype(np.float64)
        wb = (0.02 * (wr % 6)).astype(np.float64)
        wflt = np.where((wr % 3) != 0, 1, 0).astype(np.int32)
        con.register("warm_df", {"g0": wg0, "g1": wg1, "a": wa, "b": wb, "flt": wflt})
        expected_warm = con.execute(
            "SELECT g0, g1, COUNT(*) AS c, SUM(a * (1.0 - b)) AS rev "
            "FROM warm_df WHERE flt = 1 GROUP BY g0, g1 HAVING COUNT(*) >= 5000 "
            "ORDER BY rev DESC, g0 ASC LIMIT 4 OFFSET 1"
        ).fetchall()
        assert len(expected_warm) == 4

        d_wg0 = _upload_dev_buf(lib, wg0, dev)
        d_wg1 = _upload_dev_buf(lib, wg1, dev)
        d_wa = _upload_dev_buf(lib, wa, dev)
        d_wb = _upload_dev_buf(lib, wb, dev)
        d_wf = _upload_dev_buf(lib, wflt, dev)
        dev_ptrs.extend([d_wg0, d_wg1, d_wa, d_wb, d_wf])

        wviews = (TenzzaColumnView * 5)()
        for idx, (dptr, dt) in enumerate(
            (
                (d_wg0, TENZZA_DTYPE_I64),
                (d_wg1, TENZZA_DTYPE_I64),
                (d_wa, TENZZA_DTYPE_F64),
                (d_wb, TENZZA_DTYPE_F64),
                (d_wf, TENZZA_DTYPE_I32),
            )
        ):
            wviews[idx].d_data = dptr.value
            wviews[idx].row_count = n_warm
            wviews[idx].dtype = dt
            wviews[idx].storage_kind = TENZZA_STORAGE_FLAT
        wtab = TenzzaTableDesc(num_cols=5, row_count=n_warm, cols=ctypes.addressof(wviews))
        wpred = TenzzaGpuSchedPredSpec(col_slot=4, op=TENZZA_GPUSCHED_PRED_EQ, lo_i64=1)
        wdesc = TenzzaGpuSchedScanAggDesc()
        wdesc.num_rgs, wdesc.num_filter_cols, wdesc.num_payload_cols = 1, 0, 5
        wdesc.num_preds, wdesc.num_group_keys, wdesc.num_aggs, wdesc.max_groups = 1, 2, 2, 32
        wdesc.order_desc, wdesc.order_agg_slot = 1, 1
        wdesc.preds = ctypes.pointer(wpred)
        wdesc.group_key_payload_slots = gslots
        wdesc.aggs = aggs
        wdesc.out_group_keys = og_ptrs
        wdesc.out_agg_lo = lo_ptrs

        warm_blob = _pack_wave_stage_blob(_make_expr_a_mul_one_minus_b(2, 3, 5), _make_having_count_ge(5000))
        wreq = TenzzaGpuSchedulerStageReq()
        wreq.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
        wreq.morsel_kind = TENZZA_MORSEL_WARM_STORE_REF
        wreq.stage_op_kind = (
            TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE
            | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
            | TENZZA_SCHED_STAGE_OP_TOP_N
        )
        wreq.stage_plan_desc = ctypes.addressof(wdesc)
        wreq.stage_plan_bytes = ctypes.sizeof(wdesc)
        wreq.stage_ir_blob = ctypes.addressof(warm_blob)
        wreq.stage_ir_blob_bytes = ctypes.sizeof(warm_blob)
        wreq.fd_stripped_group_indices = ctypes.addressof(fd_strip)
        wreq.num_fd_stripped_groups = 1
        wreq.limit_k = 4
        wreq.offset_m = 1
        wreq.device_id = dev
        wreq.aux_desc = ctypes.addressof(wtab)
        wres = TenzzaGpuSchedulerStageResult()
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(wreq), ctypes.byref(wres)) == TENZZA_PRIM_OK
        assert wres.executed_morsel_kind == TENZZA_MORSEL_WARM_STORE_REF
        assert wres.out_num_groups == 4 and wres.rows_emitted == 4
        assert wres.stats.subpages_read == 0 and wres.stats.coalesced_ios == 0 and wres.stats.spill_bytes == 0
        wrev_f = orev[:4].view(np.float64)
        for i, (eg0, eg1, ecnt, erev) in enumerate(expected_warm):
            assert int(og0[i]) == eg0 and int(og1[i]) == eg1 and int(ocnt[i]) == ecnt
            assert float(wrev_f[i]) == pytest.approx(float(erev), rel=1e-11)

        # 4. SIP_PROBE_AGG stage dispatch via exec_stage (with DuckDB exact parity)
        n_sip = 8192
        jk = (np.arange(n_sip, dtype=np.int64) % 32).astype(np.int64)
        pg = (np.arange(n_sip, dtype=np.int64) % 8).astype(np.int64)
        pv = ((np.arange(n_sip, dtype=np.int64) % 17) + 1).astype(np.int64)
        c_sjk = _write_raw_chunk(fd, cursor, jk, 0, True, False)
        c_spg = _write_raw_chunk(fd, cursor, pg, 0, True, False)
        c_spv = _write_raw_chunk(fd, cursor, pv, 0, True, False)
        sip_pp = (TenzzaGpuSchedColChunkMeta * 2)(c_spg, c_spv)

        ht_slots = 64
        h_htk = np.zeros(ht_slots, dtype=np.int64)
        h_hto = np.zeros(ht_slots, dtype=np.uint8)
        h_htp = np.zeros(ht_slots, dtype=np.int64)
        build_keys = [1, 5, 9]
        for bk in build_keys:
            sl = _mix64(bk) & (ht_slots - 1)
            while h_hto[sl]:
                sl = (sl + 1) & (ht_slots - 1)
            h_hto[sl], h_htk[sl], h_htp[sl] = 1, bk, bk * 10
        d_htk = _upload_dev_buf(lib, h_htk, dev)
        d_hto = _upload_dev_buf(lib, h_hto, dev)
        d_htp = _upload_dev_buf(lib, h_htp, dev)
        dev_ptrs.extend([d_htk, d_hto, d_htp])

        con.register("sip_p", {"jk": jk, "pg": pg, "pv": pv})
        con.register("sip_b", {"bk": np.array(build_keys, dtype=np.int64)})
        expected_sip = dict(
            con.execute(
                "SELECT p.pg, SUM(p.pv) FROM sip_p p INNER JOIN sip_b b ON p.jk = b.bk GROUP BY p.pg"
            ).fetchall()
        )
        sgk = np.zeros(16, dtype=np.int64)
        ssum_lo = np.zeros(16, dtype=np.uint64)
        ssum_hi = np.zeros(16, dtype=np.int64)
        sgk_p = (ctypes.POINTER(ctypes.c_int64) * 1)(sgk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        slo_p = (ctypes.POINTER(ctypes.c_uint64) * 1)(ssum_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
        shi_p = (ctypes.POINTER(ctypes.c_int64) * 1)(ssum_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        sgslot = (ctypes.c_uint32 * 1)(0)
        sagg = (TenzzaGpuSchedAggSpec * 1)(TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 0, 0))
        sdesc = TenzzaGpuSchedSipProbeDesc()
        sdesc.d_ht_keys, sdesc.d_ht_occupied, sdesc.d_ht_payloads = d_htk.value, d_hto.value, d_htp.value
        sdesc.ht_slot_count, sdesc.join_kind = ht_slots, TENZZA_GPUSCHED_JOIN_INNER
        sdesc.num_rgs, sdesc.num_probe_key_cols, sdesc.num_probe_payload_cols = 1, 1, 2
        sdesc.num_group_keys, sdesc.num_aggs, sdesc.max_groups = 1, 1, 16
        sdesc.probe_key_chunks = ctypes.addressof(c_sjk)
        sdesc.probe_payload_chunks = ctypes.addressof(sip_pp)
        sdesc.group_key_payload_slots = ctypes.addressof(sgslot)
        sdesc.aggs = ctypes.addressof(sagg)
        sdesc.out_group_keys, sdesc.out_agg_lo, sdesc.out_agg_hi = (
            ctypes.addressof(sgk_p),
            ctypes.addressof(slo_p),
            ctypes.addressof(shi_p),
        )
        sip_req = TenzzaGpuSchedulerStageReq()
        sip_req.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
        sip_req.morsel_kind = TENZZA_MORSEL_COLD_SUBPAGE
        sip_req.stage_op_kind = TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG
        sip_req.stage_plan_desc = ctypes.addressof(sdesc)
        sip_req.stage_plan_bytes = ctypes.sizeof(sdesc)
        sip_req.device_id = dev
        sip_res = TenzzaGpuSchedulerStageResult()
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(sip_req), ctypes.byref(sip_res)) == TENZZA_PRIM_OK
        assert sip_res.out_num_groups == len(expected_sip)
        got_sip = {int(sgk[i]): int(ssum_lo[i]) for i in range(int(sip_res.out_num_groups))}
        assert got_sip == expected_sip

        # 5. P1-1 Regression: Empty ungrouped WARM_STORE_REF (row_count=0) & COLD_SUBPAGE (num_rgs=0) + HAVING
        hav_eq0 = _make_having_count_cmp(TENZZA_EOP_EQUAL, 0)
        hav_gt0 = _make_having_count_cmp(TENZZA_EOP_GREATER_THAN, 0)
        ecnt = np.full(1, 99, dtype=np.uint64)
        esum = np.full(1, 99, dtype=np.uint64)
        eval_c = np.zeros(1, dtype=np.uint8)
        eval_s = np.ones(1, dtype=np.uint8)
        elo_p = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            ecnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            esum.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        ev_p = (ctypes.POINTER(ctypes.c_uint8) * 2)(
            eval_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            eval_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        eaggs = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_F64, 0, 1, 0),
        )
        # (a) Empty WARM_STORE_REF (row_count=0)
        eview = (TenzzaColumnView * 1)()
        eview[0].dtype = TENZZA_DTYPE_F64
        eview[0].storage_kind = TENZZA_STORAGE_FLAT
        eview[0].row_count = 0
        etab = TenzzaTableDesc(num_cols=1, row_count=0, cols=ctypes.addressof(eview))
        ewdesc = TenzzaGpuSchedScanAggDesc()
        ewdesc.num_rgs, ewdesc.num_payload_cols, ewdesc.num_aggs, ewdesc.max_groups = 1, 1, 2, 1
        ewdesc.aggs, ewdesc.out_agg_lo, ewdesc.out_agg_valid = eaggs, elo_p, ev_p
        for hprog, exp_n in ((hav_eq0, 1), (hav_gt0, 0)):
            ewreq = TenzzaGpuSchedulerStageReq()
            ewreq.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
            ewreq.morsel_kind = TENZZA_MORSEL_WARM_STORE_REF
            ewreq.stage_op_kind = TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
            ewreq.stage_plan_desc, ewreq.stage_plan_bytes = ctypes.addressof(ewdesc), ctypes.sizeof(ewdesc)
            ewreq.stage_ir_blob, ewreq.stage_ir_blob_bytes = ctypes.addressof(hprog), ctypes.sizeof(hprog)
            ewreq.aux_desc, ewreq.device_id = ctypes.addressof(etab), dev
            ewres = TenzzaGpuSchedulerStageResult()
            assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(ewreq), ctypes.byref(ewres)) == TENZZA_PRIM_OK
            assert ewres.out_num_groups == exp_n
            if exp_n == 1:
                assert int(ecnt[0]) == 0 and int(eval_c[0]) == 1 and int(eval_s[0]) == 0

        # (b) Empty COLD_SUBPAGE (num_rgs=0)
        ecdesc = TenzzaGpuSchedScanAggDesc()
        ecdesc.num_rgs, ecdesc.num_payload_cols, ecdesc.num_aggs, ecdesc.max_groups = 0, 1, 2, 1
        ecdesc.payload_chunks = ctypes.pointer(c_va)
        ecdesc.aggs, ecdesc.out_agg_lo, ecdesc.out_agg_valid = eaggs, elo_p, ev_p
        for hprog, exp_n in ((hav_eq0, 1), (hav_gt0, 0)):
            ecreq = TenzzaGpuSchedulerStageReq()
            ecreq.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
            ecreq.morsel_kind = TENZZA_MORSEL_COLD_SUBPAGE
            ecreq.stage_op_kind = TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
            ecreq.stage_plan_desc, ecreq.stage_plan_bytes = ctypes.addressof(ecdesc), ctypes.sizeof(ecdesc)
            ecreq.stage_ir_blob, ecreq.stage_ir_blob_bytes = ctypes.addressof(hprog), ctypes.sizeof(hprog)
            ecreq.device_id = dev
            ecres = TenzzaGpuSchedulerStageResult()
            assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(ecreq), ctypes.byref(ecres)) == TENZZA_PRIM_OK
            assert ecres.out_num_groups == exp_n

        # 6. P1-2 Regression: WARM_STORE_REF RunStageIrExprProjectWave with d_valid_bits != NULL & has_nulls == 0
        n_null = 4096
        nr = np.arange(n_null, dtype=np.int64)
        ng0 = (nr % 4).astype(np.int64)
        na_valid = (nr % 5 != 0)
        na = np.where(na_valid, (nr % 23 + 1).astype(np.float64), np.nan)  # Poisoned NaN on NULL lanes!
        nb = (0.1 * (nr % 4)).astype(np.float64)
        vwords = np.zeros((n_null + 63) // 64, dtype=np.uint64)
        for i in range(n_null):
            if na_valid[i]:
                vwords[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
        d_ng0 = _upload_dev_buf(lib, ng0, dev)
        d_na = _upload_dev_buf(lib, na, dev)
        d_nb = _upload_dev_buf(lib, nb, dev)
        d_nv = _upload_dev_buf(lib, vwords, dev)
        dev_ptrs.extend([d_ng0, d_na, d_nb, d_nv])
        nviews = (TenzzaColumnView * 3)()
        for idx, (dptr, dt) in enumerate(((d_ng0, TENZZA_DTYPE_I64), (d_na, TENZZA_DTYPE_F64), (d_nb, TENZZA_DTYPE_F64))):
            nviews[idx].d_data = dptr.value
            nviews[idx].row_count = n_null
            nviews[idx].dtype = dt
            nviews[idx].storage_kind = TENZZA_STORAGE_FLAT
        nviews[1].d_valid_bits = d_nv.value
        nviews[1].has_nulls = 0  # Deliberately 0 despite non-null d_valid_bits (must normalize!)
        ntab = TenzzaTableDesc(num_cols=3, row_count=n_null, cols=ctypes.addressof(nviews))
        ngslots = (ctypes.c_uint32 * 1)(0)
        ndesc = TenzzaGpuSchedScanAggDesc()
        ndesc.num_rgs, ndesc.num_payload_cols, ndesc.num_group_keys, ndesc.num_aggs, ndesc.max_groups = 1, 3, 1, 2, 16
        ndesc.group_key_payload_slots, ndesc.aggs = ngslots, aggs
        ndesc.out_group_keys, ndesc.out_agg_lo = og_ptrs, lo_ptrs
        nprog = _make_expr_a_mul_one_minus_b(1, 2, 3)
        nreq = TenzzaGpuSchedulerStageReq()
        nreq.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
        nreq.morsel_kind = TENZZA_MORSEL_WARM_STORE_REF
        nreq.stage_op_kind = TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE
        nreq.stage_plan_desc, nreq.stage_plan_bytes = ctypes.addressof(ndesc), ctypes.sizeof(ndesc)
        nreq.stage_ir_blob, nreq.stage_ir_blob_bytes = ctypes.addressof(nprog), ctypes.sizeof(nprog)
        nreq.aux_desc, nreq.device_id = ctypes.addressof(ntab), dev
        nres = TenzzaGpuSchedulerStageResult()
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(nreq), ctypes.byref(nres)) == TENZZA_PRIM_OK
        assert nres.out_num_groups == 4
        nrev_f = orev[:4].view(np.float64)
        got_null_map = {int(og0[i]): float(nrev_f[i]) for i in range(4)}
        for g in range(4):
            m = (ng0 == g) & na_valid
            exp_s = float(np.sum(na[m] * (1.0 - nb[m])))
            assert np.isfinite(got_null_map[g]) and got_null_map[g] == pytest.approx(exp_s, rel=1e-11)

        # 7. P1-3 Regressions: TOP_N with limit_k==0, offset_m==2 AND req.limit_k==0 preserving desc.limit_k
        exp_cold_off2 = con.execute(
            "SELECT g0, COUNT(*) AS c, SUM(a * (1.0 - b)) AS rev FROM cold_df "
            "WHERE flt = 1 GROUP BY g0 HAVING COUNT(*) >= 1500 ORDER BY rev DESC, g0 ASC OFFSET 2"
        ).fetchall()
        exp_cold_lim3 = exp_cold_off2[:3]
        sreq.fd_stripped_group_indices, sreq.num_fd_stripped_groups = ctypes.addressof(fd_strip), 1
        cdesc.limit_k = 0
        sreq.limit_k, sreq.offset_m = 0, 2
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(sreq), ctypes.byref(sres)) == TENZZA_PRIM_OK
        assert sres.out_num_groups == len(exp_cold_off2)
        rev_off2 = orev[: len(exp_cold_off2)].view(np.float64)
        for i, (eg0, ecnt_v, erev) in enumerate(exp_cold_off2):
            assert int(og0[i]) == eg0 and int(ocnt[i]) == ecnt_v and float(rev_off2[i]) == pytest.approx(float(erev), rel=1e-11)

        # req.limit_k == 0 must preserve non-zero desc.limit_k == 3 (both COLD and WARM!)
        cdesc.limit_k = 3
        sreq.limit_k, sreq.offset_m = 0, 2
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(sreq), ctypes.byref(sres)) == TENZZA_PRIM_OK
        assert sres.out_num_groups == 3
        for i, (eg0, ecnt_v, _) in enumerate(exp_cold_lim3):
            assert int(og0[i]) == eg0 and int(ocnt[i]) == ecnt_v

        exp_warm_off2 = con.execute(
            "SELECT g0, COUNT(*) AS c, SUM(a * (1.0 - b)) AS rev FROM warm_df "
            "WHERE flt = 1 GROUP BY g0 HAVING COUNT(*) >= 5000 ORDER BY rev DESC, g0 ASC OFFSET 2"
        ).fetchall()
        wdesc.limit_k = 0
        wreq.limit_k, wreq.offset_m = 0, 2
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(wreq), ctypes.byref(wres)) == TENZZA_PRIM_OK
        assert wres.out_num_groups == len(exp_warm_off2)
        for i, (eg0, ecnt_v, _) in enumerate(exp_warm_off2):
            assert int(og0[i]) == eg0 and int(ocnt[i]) == ecnt_v

        wdesc.limit_k = 3
        wreq.limit_k, wreq.offset_m = 0, 2
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(wreq), ctypes.byref(wres)) == TENZZA_PRIM_OK
        assert wres.out_num_groups == 3
        for i, (eg0, ecnt_v, _) in enumerate(exp_warm_off2[:3]):
            assert int(og0[i]) == eg0 and int(ocnt[i]) == ecnt_v

        # Bad order_agg_slot with TOP_N + limit_k==0 + P2-5 SPILL_RADIX_AGG wrong morsel_kind -> INVALID_ARG
        cdesc.limit_k = 0
        cdesc.order_agg_slot = 9
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(sreq), ctypes.byref(sres)) == TENZZA_PRIM_ERR_INVALID_ARG
        bad_sp = TenzzaGpuSchedSpillAggDesc()
        sp_req = TenzzaGpuSchedulerStageReq()
        sp_req.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
        sp_req.morsel_kind = TENZZA_MORSEL_COLD_SUBPAGE
        sp_req.stage_op_kind = TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG
        sp_req.stage_plan_desc, sp_req.stage_plan_bytes = ctypes.addressof(bad_sp), ctypes.sizeof(bad_sp)
        sp_req.device_id = dev
        assert lib.tenzza_gpu_scheduler_exec_stage(h, ctypes.byref(sp_req), ctypes.byref(sres)) == TENZZA_PRIM_ERR_INVALID_ARG
    finally:
        con.close()
        for p in dev_ptrs:
            if p.value:
                lib.tenzza_device_free(p, dev)
        lib.tenzza_gpu_scheduler_destroy(h)
        os.close(fd)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before
