# SPDX-License-Identifier: Apache-2.0
"""AC-A6 Differential DuckDB 1.3.0 Oracle Matrix for Zero-LibTorch 9-Variant Grouped Aggregation (A0..A8).

Strictly zero LibTorch / PyTorch imports; allocates device memory via libtenzza_engine.so
C ABI (tenzza_device_* / tenzza_memcpy_*) and exercises every variant A0..A8,
3-tier COUNT(DISTINCT), Welford variance/stddev, Prefix64 VARCHAR MIN/MAX, carry-safe I128 SUM,
A2->A4 zero-rescan adaptive spill, A3 !seg_has_null guard, A5 tight-VRAM streaming, and
non-binary collation fail-closed guards against DuckDB 1.3.0 (config={"threads": "4"}).
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
from verification.core.gpu_probe import TenzzaDeviceMemory, engine_library_name, find_engine_library  # noqa: E402

FAST_GPU_LIB = find_engine_library() or (REPO_ROOT / "engine" / "build" / engine_library_name())

# ---------------------------------------------------------------------------
# Frozen Pure-C ABI Constants (tenzza_agg_api.h & tenzza_expr_api.h)
# ---------------------------------------------------------------------------

TENZZA_AGG_ABI_VERSION = 1
TENZZA_AGG_MAX_KEYS = 16
TENZZA_AGG_MAX_AGGS = 16

TENZZA_AGG_OK = 0
TENZZA_AGG_ERR_INVALID_ARG = -1
TENZZA_AGG_ERR_UNSUPPORTED = -2
TENZZA_AGG_ERR_NON_BINARY_COLLATION = -3
TENZZA_AGG_ERR_DEVICE_ALLOC = -4
TENZZA_AGG_ERR_KERNEL_LAUNCH = -5
TENZZA_AGG_ERR_OVERFLOW = -6
TENZZA_AGG_ERR_BUFFER_TOO_SMALL = -7

TENZZA_AGG_VARIANT_AUTO = 0
TENZZA_AGG_VARIANT_A0_TREE_RLE = 1
TENZZA_AGG_VARIANT_A1_SMEM_DIRECT = 2
TENZZA_AGG_VARIANT_A2_SMEM_SPILL = 3
TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG = 4
TENZZA_AGG_VARIANT_A4_GLOBAL_HASH = 5
TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED = 6
TENZZA_AGG_VARIANT_A6_SORT_RADIX257 = 7
TENZZA_AGG_VARIANT_A7_BLOOM_TOPK = 8
TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT = 9

TENZZA_AGG_OP_COUNT_STAR = 0
TENZZA_AGG_OP_COUNT = 1
TENZZA_AGG_OP_SUM_I128 = 2
TENZZA_AGG_OP_SUM_F64 = 3
TENZZA_AGG_OP_AVG = 4
TENZZA_AGG_OP_MIN = 5
TENZZA_AGG_OP_MAX = 6
TENZZA_AGG_OP_COUNT_DISTINCT = 7
TENZZA_AGG_OP_VAR_SAMP = 8
TENZZA_AGG_OP_VAR_POP = 9
TENZZA_AGG_OP_STDDEV_SAMP = 10
TENZZA_AGG_OP_STDDEV_POP = 11

TENZZA_AGG_DISTINCT_AUTO = 0
TENZZA_AGG_DISTINCT_BITSET = 1
TENZZA_AGG_DISTINCT_GROUP_HASH = 2
TENZZA_AGG_DISTINCT_SORT_DEDUP = 3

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

TENZZA_STORAGE_FLAT = 0

TENZZA_EXPR_MAX_INSTRUCTIONS = 64
TENZZA_EXPR_MAX_CONST_STRINGS = 16
TENZZA_EXPR_CONST_STRING_POOL_BYTES = 256
TENZZA_EOP_COLUMN = 1
TENZZA_EOP_CONSTANT = 2
TENZZA_EOP_ADD = 3
TENZZA_EOP_MULTIPLY = 5

NP_BY_DTYPE = {
    TENZZA_DTYPE_I8: np.int8,
    TENZZA_DTYPE_I16: np.int16,
    TENZZA_DTYPE_I32: np.int32,
    TENZZA_DTYPE_I64: np.int64,
    TENZZA_DTYPE_U8: np.uint8,
    TENZZA_DTYPE_U16: np.uint16,
    TENZZA_DTYPE_U32: np.uint32,
    TENZZA_DTYPE_U64: np.uint64,
    TENZZA_DTYPE_F32: np.float32,
    TENZZA_DTYPE_F64: np.float64,
    TENZZA_DTYPE_BOOL: np.uint8,
}
I128_NP_DTYPE = np.dtype([("lo", "<u8"), ("hi", "<i8")])


# ---------------------------------------------------------------------------
# ctypes Struct Layouts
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


class TenzzaTableDesc(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("row_count", ctypes.c_uint64),
        ("cols", ctypes.POINTER(TenzzaColumnView)),
    ]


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
        ("string_lits", TenzzaExprStringLit * TENZZA_EXPR_MAX_CONST_STRINGS),
        ("string_pool", ctypes.c_uint8 * TENZZA_EXPR_CONST_STRING_POOL_BYTES),
        ("instructions", TenzzaExprInstr * TENZZA_EXPR_MAX_INSTRUCTIONS),
    ]


class TenzzaAggKeySpec(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("is_expr", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("seg_has_null", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("expr_program_or_null", ctypes.POINTER(TenzzaExprProgramDesc)),
        ("d_rle_run_lengths_or_null", ctypes.c_void_p),
        ("rle_num_runs", ctypes.c_uint64),
    ]


class TenzzaAggSpec(ctypes.Structure):
    _fields_ = [
        ("agg_op", ctypes.c_int32),
        ("value_col_idx", ctypes.c_uint32),
        ("distinct_tier_hint", ctypes.c_int32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("has_filter_mask", ctypes.c_uint8),
        ("has_expr_input", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("d_filter_bitmask_or_null", ctypes.c_void_p),
        ("expr_input_or_null", ctypes.POINTER(TenzzaExprProgramDesc)),
    ]


class TenzzaAggPlanDesc(ctypes.Structure):
    _fields_ = [
        ("variant_hint", ctypes.c_int32),
        ("num_keys", ctypes.c_uint32),
        ("num_aggs", ctypes.c_uint32),
        ("order_by_agg_idx", ctypes.c_uint32),
        ("order_desc", ctypes.c_uint8),
        ("has_limit", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("limit_k", ctypes.c_uint64),
        ("offset_m", ctypes.c_uint64),
        ("ndv_hint", ctypes.c_uint64),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("partition_bits", ctypes.c_uint32),
        ("tile_rows", ctypes.c_uint32),
        ("keys", ctypes.POINTER(TenzzaAggKeySpec)),
        ("aggs", ctypes.POINTER(TenzzaAggSpec)),
        ("d_global_filter_bitmask_or_null", ctypes.c_void_p),
    ]


class TenzzaAggResultDesc(ctypes.Structure):
    _fields_ = [
        ("out_num_groups", ctypes.c_uint64),
        ("capacity_groups", ctypes.c_uint64),
        ("executed_variant", ctypes.c_int32),
        ("spill_triggered", ctypes.c_uint32),
        ("partitions_processed", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("peak_scratch_bytes", ctypes.c_uint64),
        ("d_rep_row_ids_out", ctypes.c_void_p),
        ("out_key_cols", ctypes.POINTER(TenzzaColumnView)),
        ("out_agg_cols", ctypes.POINTER(TenzzaColumnView)),
    ]


assert ctypes.sizeof(TenzzaColumnView) == 160
assert ctypes.sizeof(TenzzaExprProgramDesc) == 1872


# ---------------------------------------------------------------------------
# Zero-LibTorch GPU Runtime Loader (Backed by libtenzza_engine.so C ABI)
# ---------------------------------------------------------------------------


class GpuRuntime:
    def __init__(self, fast_lib_path: Path) -> None:
        if not fast_lib_path.is_file():
            pytest.skip(f"libtenzza_engine.so not built at {fast_lib_path}")
        self.fast_lib_path = fast_lib_path
        self.fast = ctypes.CDLL(str(fast_lib_path), mode=ctypes.RTLD_LOCAL)
        self._bind_gagg_symbols()
        self._mem = TenzzaDeviceMemory(self.fast, device_id=0, track=False)
        if self._mem.device_count() < 1:
            pytest.skip("No GPU device available for direct ctypes grouped agg tests")

    def _bind_gagg_symbols(self) -> None:
        self.fast.tenzza_agg_abi_version.argtypes = []
        self.fast.tenzza_agg_abi_version.restype = ctypes.c_uint32

        self.fast.tenzza_agg_eval.argtypes = [
            ctypes.POINTER(TenzzaTableDesc),
            ctypes.POINTER(TenzzaAggPlanDesc),
            ctypes.POINTER(TenzzaAggResultDesc),
            ctypes.c_int32,
        ]
        self.fast.tenzza_agg_eval.restype = ctypes.c_int32

    def device_count(self) -> int:
        return self._mem.device_count()

    def alloc(self, nbytes: int) -> int:
        return self._mem.alloc(nbytes)

    def free(self, ptr: int) -> None:
        self._mem.free(ptr)

    def memset(self, ptr: int, byte_val: int, nbytes: int) -> None:
        self._mem.memset(ptr, byte_val, nbytes)

    def upload(self, arr: np.ndarray) -> int:
        return self._mem.upload(arr)

    def download(self, ptr: int, count: int, dtype: Any) -> np.ndarray:
        return self._mem.download(ptr, count, dtype)

    def sync(self) -> None:
        self._mem.sync()


class AllocPool:
    def __init__(self, gpu: GpuRuntime) -> None:
        self.gpu = gpu
        self._ptrs: list[int] = []

    def alloc(self, nbytes: int, fill_byte: int | None = None) -> int:
        p = self.gpu.alloc(nbytes)
        self._ptrs.append(p)
        if fill_byte is not None and nbytes > 0:
            self.gpu.memset(p, fill_byte, nbytes)
        return p

    def upload(self, arr: np.ndarray) -> int:
        p = self.gpu.upload(arr)
        self._ptrs.append(p)
        return p

    def upload_fixed_col(
        self, values: np.ndarray, tenzza_dt: int, valid_bools: np.ndarray | None = None
    ) -> TenzzaColumnView:
        d_data = self.upload(values) if len(values) > 0 else 0
        d_valid = 0
        has_nulls = 0
        if valid_bools is not None and len(values) > 0:
            d_valid = self.upload(pack_validity(valid_bools))
            has_nulls = 1
        return TenzzaColumnView(
            d_data=ctypes.c_void_p(d_data) if d_data else None,
            d_offs=None,
            d_lens=None,
            d_valid_bits=ctypes.c_void_p(d_valid) if d_valid else None,
            row_count=len(values),
            byte_count=0,
            dtype=tenzza_dt,
            storage_kind=TENZZA_STORAGE_FLAT,
            has_nulls=has_nulls,
        )

    def upload_varchar_col(self, strings: list[str | None]) -> TenzzaColumnView:
        n = len(strings)
        offsets = np.empty(n + 1, dtype=np.uint32)
        lengths = np.empty(n, dtype=np.uint32)
        valid = np.empty(n, dtype=np.bool_)
        chunks: list[bytes] = []
        pos = 0
        has_null = False
        for i, s in enumerate(strings):
            offsets[i] = pos
            if s is None:
                valid[i] = False
                lengths[i] = 0
                has_null = True
            else:
                b = s.encode("utf-8")
                valid[i] = True
                lengths[i] = len(b)
                chunks.append(b)
                pos += len(b)
        offsets[n] = pos
        raw = np.frombuffer(b"".join(chunks), dtype=np.uint8) if pos > 0 else np.empty(0, dtype=np.uint8)
        d_data = self.upload(raw) if pos > 0 else self.alloc(1)
        d_off = self.upload(offsets)
        d_len = self.upload(lengths) if n > 0 else self.alloc(4)
        d_val = self.upload(pack_validity(valid)) if (has_null and n > 0) else 0
        return TenzzaColumnView(
            d_data=ctypes.c_void_p(d_data),
            d_offs=ctypes.c_void_p(d_off),
            d_lens=ctypes.c_void_p(d_len),
            d_valid_bits=ctypes.c_void_p(d_val) if d_val else None,
            row_count=n,
            byte_count=pos,
            dtype=TENZZA_DTYPE_VARCHAR,
            storage_kind=TENZZA_STORAGE_FLAT,
            has_nulls=1 if has_null else 0,
        )

    def alloc_out_col(
        self, cap_rows: int, tenzza_dt: int, varchar_cap_bytes: int = 0
    ) -> TenzzaColumnView:
        nwords = max(1, (cap_rows + 63) // 64)
        d_valid = self.alloc(nwords * 8, fill_byte=0xFF)
        if tenzza_dt == TENZZA_DTYPE_VARCHAR:
            cap_b = max(64, int(varchar_cap_bytes))
            d_data = self.alloc(cap_b)
            d_off = self.alloc((cap_rows + 1) * 4, fill_byte=0)
            d_len = self.alloc(max(1, cap_rows) * 4, fill_byte=0)
            return TenzzaColumnView(
                d_data=ctypes.c_void_p(d_data),
                d_offs=ctypes.c_void_p(d_off),
                d_lens=ctypes.c_void_p(d_len),
                d_valid_bits=ctypes.c_void_p(d_valid),
                row_count=cap_rows,
                byte_count=cap_b,
                dtype=TENZZA_DTYPE_VARCHAR,
                storage_kind=TENZZA_STORAGE_FLAT,
                has_nulls=0,
            )
        elem_sz = 16 if tenzza_dt == TENZZA_DTYPE_I128 else int(np.dtype(NP_BY_DTYPE[tenzza_dt]).itemsize)
        d_data = self.alloc(max(1, cap_rows) * elem_sz, fill_byte=0)
        return TenzzaColumnView(
            d_data=ctypes.c_void_p(d_data),
            d_offs=None,
            d_lens=None,
            d_valid_bits=ctypes.c_void_p(d_valid),
            row_count=cap_rows,
            byte_count=0,
            dtype=tenzza_dt,
            storage_kind=TENZZA_STORAGE_FLAT,
            has_nulls=0,
        )

    def close(self) -> None:
        self.gpu.sync()
        for p in reversed(self._ptrs):
            self.gpu.free(p)
        self._ptrs.clear()

    def __enter__(self) -> AllocPool:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def pack_validity(valid_bools: np.ndarray) -> np.ndarray:
    b = np.asarray(valid_bools, dtype=np.bool_)
    n = b.size
    nwords = (n + 63) // 64
    if nwords == 0:
        return np.empty(0, dtype=np.uint64)
    padded = np.zeros(nwords * 64, dtype=np.uint8)
    padded[:n] = b.astype(np.uint8)
    return np.packbits(padded, bitorder="little").view(np.uint64).copy()


def unpack_validity(words: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.bool_)
    bits = np.unpackbits(np.asarray(words, dtype=np.uint64).view(np.uint8), bitorder="little")
    return bits[:n].astype(np.bool_)


def assert_tail_bits_zero(words: np.ndarray, n: int) -> None:
    if n == 0:
        return
    rem = n & 63
    if rem != 0:
        mask = (1 << rem) - 1
        assert (int(words[-1]) & ~mask) == 0, f"dirty tail bits: 0x{int(words[-1]):016x} for n={n}"


def download_col(gpu: GpuRuntime, view: TenzzaColumnView, n: int) -> list[Any]:
    if n == 0:
        return []
    nwords = (n + 63) // 64
    if view.d_valid_bits:
        vwords = gpu.download(int(view.d_valid_bits), nwords, np.uint64)
        assert_tail_bits_zero(vwords, n)
        valid = unpack_validity(vwords, n)
    else:
        valid = np.ones(n, dtype=np.bool_)

    if view.dtype == TENZZA_DTYPE_VARCHAR:
        offs = gpu.download(int(view.d_offs), n + 1, np.uint32)
        total_b = int(offs[n])
        assert total_b == int(view.byte_count)
        raw = gpu.download(int(view.d_data), total_b, np.uint8).tobytes() if total_b > 0 else b""
        out: list[Any] = []
        for i in range(n):
            if not valid[i]:
                out.append(None)
            else:
                out.append(raw[int(offs[i]) : int(offs[i + 1])].decode("utf-8"))
        return out

    if view.dtype == TENZZA_DTYPE_I128:
        arr = gpu.download(int(view.d_data), n, I128_NP_DTYPE)
        return [
            None if not valid[i] else ((int(arr[i]["hi"]) << 64) + int(arr[i]["lo"]))
            for i in range(n)
        ]

    arr = gpu.download(int(view.d_data), n, NP_BY_DTYPE[view.dtype])
    if view.dtype == TENZZA_DTYPE_BOOL:
        return [None if not valid[i] else bool(arr[i]) for i in range(n)]
    if view.dtype in (TENZZA_DTYPE_F32, TENZZA_DTYPE_F64):
        return [None if not valid[i] else float(arr[i]) for i in range(n)]
    return [None if not valid[i] else int(arr[i]) for i in range(n)]


def canonical_key(v: Any) -> Any:
    if v is None:
        return ("N", None)
    if isinstance(v, float):
        if math.isnan(v):
            return ("F", "NaN")
        if v == 0.0:
            return ("F", 0.0)
        return ("F", v)
    return ("V", v)


def assert_val_close(got: Any, exp: Any, label: str = "", rtol: float = 1e-6, atol: float = 1e-6) -> None:
    if exp is None:
        assert got is None, f"{label}: expected NULL, got {got!r}"
        return
    assert got is not None, f"{label}: expected {exp!r}, got NULL"
    if isinstance(exp, float):
        if math.isnan(exp):
            assert isinstance(got, float) and math.isnan(got), f"{label}: expected NaN, got {got!r}"
        elif math.isinf(exp):
            assert got == exp, f"{label}: expected {exp!r}, got {got!r}"
        else:
            assert math.isclose(float(got), exp, rel_tol=rtol, abs_tol=atol), (
                f"{label}: expected {exp!r}, got {got!r}"
            )
    else:
        assert got == exp, f"{label}: expected {exp!r}, got {got!r}"


def assert_grouped_rows_equal(
    got_rows: list[tuple[Any, ...]],
    exp_rows: list[tuple[Any, ...]],
    num_keys: int,
    rtol: float = 1e-6,
    atol: float = 1e-6,
) -> None:
    assert len(got_rows) == len(exp_rows), f"group count mismatch: got {len(got_rows)} vs exp {len(exp_rows)}"
    got_map = {tuple(canonical_key(r[k]) for k in range(num_keys)): r[num_keys:] for r in got_rows}
    exp_map = {tuple(canonical_key(r[k]) for k in range(num_keys)): r[num_keys:] for r in exp_rows}
    assert set(got_map.keys()) == set(exp_map.keys()), (
        f"key set mismatch: missing={len(set(exp_map) - set(got_map))}, extra={len(set(got_map) - set(exp_map))}"
    )
    for k, exp_aggs in exp_map.items():
        got_aggs = got_map[k]
        for a, (gv, ev) in enumerate(zip(got_aggs, exp_aggs)):
            assert_val_close(gv, ev, label=f"key={k} agg[{a}]", rtol=rtol, atol=atol)


def f64_from_bits(bits: int) -> float:
    return float(struct.unpack("<d", struct.pack("<Q", bits))[0])


def run_eval(
    gpu: GpuRuntime,
    cols: list[TenzzaColumnView],
    row_count: int,
    key_specs: list[TenzzaAggKeySpec],
    agg_specs: list[TenzzaAggSpec],
    out_key_views: list[TenzzaColumnView] | None,
    out_agg_views: list[TenzzaColumnView],
    capacity_groups: int,
    *,
    variant_hint: int = TENZZA_AGG_VARIANT_AUTO,
    order_by_agg_idx: int = 0xFFFFFFFF,
    order_desc: int = 0,
    has_limit: int = 0,
    limit_k: int = 0,
    offset_m: int = 0,
    ndv_hint: int = 0,
    vram_budget_bytes: int = 0,
    partition_bits: int = 0,
    tile_rows: int = 0,
    d_global_filter: int = 0,
    d_rep_out: int = 0,
) -> tuple[int, TenzzaAggResultDesc, list[TenzzaColumnView], list[TenzzaColumnView]]:
    col_arr = (TenzzaColumnView * len(cols))(*cols) if cols else None
    table = TenzzaTableDesc(
        num_cols=len(cols),
        row_count=row_count,
        cols=col_arr,
    )
    k_arr = (TenzzaAggKeySpec * len(key_specs))(*key_specs) if key_specs else None
    a_arr = (TenzzaAggSpec * len(agg_specs))(*agg_specs)
    plan = TenzzaAggPlanDesc(
        variant_hint=variant_hint,
        num_keys=len(key_specs),
        num_aggs=len(agg_specs),
        order_by_agg_idx=order_by_agg_idx,
        order_desc=order_desc,
        has_limit=has_limit,
        limit_k=limit_k,
        offset_m=offset_m,
        ndv_hint=ndv_hint,
        vram_budget_bytes=vram_budget_bytes,
        partition_bits=partition_bits,
        tile_rows=tile_rows,
        keys=k_arr,
        aggs=a_arr,
        d_global_filter_bitmask_or_null=ctypes.c_void_p(d_global_filter) if d_global_filter else None,
    )
    ok_arr = (TenzzaColumnView * len(out_key_views))(*out_key_views) if out_key_views else None
    oa_arr = (TenzzaColumnView * len(out_agg_views))(*out_agg_views)
    res = TenzzaAggResultDesc(
        out_num_groups=0,
        capacity_groups=capacity_groups,
        executed_variant=0,
        spill_triggered=0,
        partitions_processed=0,
        peak_scratch_bytes=0,
        d_rep_row_ids_out=ctypes.c_void_p(d_rep_out) if d_rep_out else None,
        out_key_cols=ok_arr,
        out_agg_cols=oa_arr,
    )
    rc = int(gpu.fast.tenzza_agg_eval(ctypes.byref(table), ctypes.byref(plan), ctypes.byref(res), 0))
    ret_keys = [ok_arr[i] for i in range(len(out_key_views))] if out_key_views else []
    ret_aggs = [oa_arr[i] for i in range(len(out_agg_views))]
    return rc, res, ret_keys, ret_aggs


def collect_rows(
    gpu: GpuRuntime,
    key_views: list[TenzzaColumnView],
    agg_views: list[TenzzaColumnView],
    n_groups: int,
) -> list[tuple[Any, ...]]:
    k_cols = [download_col(gpu, kv, n_groups) for kv in key_views]
    a_cols = [download_col(gpu, av, n_groups) for av in agg_views]
    all_cols = k_cols + a_cols
    return [tuple(col[i] for col in all_cols) for i in range(n_groups)]


@pytest.fixture(scope="module")
def gpu() -> GpuRuntime:
    return GpuRuntime(FAST_GPU_LIB)


# ---------------------------------------------------------------------------
# 0. ABI Version, Zero-LibTorch Subprocess Isolation, & Non-Binary Collation Fail-Closed
# ---------------------------------------------------------------------------


def test_abi_version_and_zero_libtorch_subprocess(gpu: GpuRuntime) -> None:
    assert gpu.fast.tenzza_agg_abi_version() == TENZZA_AGG_ABI_VERSION
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "lib.tenzza_agg_abi_version.argtypes = []; "
        "lib.tenzza_agg_abi_version.restype = ctypes.c_uint32; "
        "assert lib.tenzza_agg_abi_version() == 1; "
        "assert hasattr(lib, 'tenzza_agg_eval'); "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtorch' not in maps.lower(); "
        "assert 'libtenzza_engine.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_non_binary_collation_fail_closed(gpu: GpuRuntime) -> None:
    with AllocPool(gpu) as pool:
        col_s = pool.upload_varchar_col(["alpha", "beta", "gamma"])
        out_k = pool.alloc_out_col(8, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=256)
        out_c = pool.alloc_out_col(8, TENZZA_DTYPE_I64)

        # Key with collation_is_non_binary = 1
        rc, _, _, _ = run_eval(
            gpu,
            [col_s],
            3,
            [TenzzaAggKeySpec(col_idx=0, collation_is_non_binary=1)],
            [TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR)],
            [out_k],
            [out_c],
            8,
            variant_hint=TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
        )
        assert rc == TENZZA_AGG_ERR_NON_BINARY_COLLATION

        # Agg with collation_is_non_binary = 1
        out_min = pool.alloc_out_col(8, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=256)
        rc2, _, _, _ = run_eval(
            gpu,
            [col_s],
            3,
            [],
            [TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=0, collation_is_non_binary=1)],
            None,
            [out_min],
            8,
            variant_hint=TENZZA_AGG_VARIANT_A0_TREE_RLE,
        )
        assert rc2 == TENZZA_AGG_ERR_NON_BINARY_COLLATION


# ---------------------------------------------------------------------------
# 1. Variant A0: Ungrouped Tree Reduction (All Agg Ops + Empty + FILTER + NaN + I128)
# ---------------------------------------------------------------------------


def test_a0_ungrouped_all_ops_empty_filter_nan_welford(gpu: GpuRuntime) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # 1a. Empty table (0 rows) -> SQL ungrouped ALWAYS returns 1 row!
        exp_empty = con.execute(
            """
            SELECT COUNT(*), COUNT(x), SUM(x), SUM(f), AVG(f), MIN(f), MAX(f),
                   COUNT(DISTINCT x), VAR_SAMP(w), VAR_POP(w), STDDEV_SAMP(w), STDDEV_POP(w)
            FROM (SELECT 1::BIGINT AS x, 1.0::DOUBLE AS f, 1.0::DOUBLE AS w WHERE FALSE)
            """
        ).fetchall()[0]

        with AllocPool(gpu) as pool:
            empty_i64 = pool.upload_fixed_col(np.empty(0, dtype=np.int64), TENZZA_DTYPE_I64)
            empty_f64 = pool.upload_fixed_col(np.empty(0, dtype=np.float64), TENZZA_DTYPE_F64)
            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_F64, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_POP, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_SAMP, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_POP, value_col_idx=1),
            ]
            out_dts = [
                TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64,
                TENZZA_DTYPE_F64, TENZZA_DTYPE_F64, TENZZA_DTYPE_I64, TENZZA_DTYPE_F64, TENZZA_DTYPE_F64,
                TENZZA_DTYPE_F64, TENZZA_DTYPE_F64,
            ]
            outs = [pool.alloc_out_col(1, dt) for dt in out_dts]
            rc, res, _, ret_a = run_eval(
                gpu, [empty_i64, empty_f64], 0, [], aggs, None, outs, 1,
                variant_hint=TENZZA_AGG_VARIANT_A0_TREE_RLE,
            )
            assert rc == TENZZA_AGG_OK
            assert res.executed_variant == TENZZA_AGG_VARIANT_A0_TREE_RLE
            assert res.out_num_groups == 1
            got_empty = collect_rows(gpu, [], ret_a, 1)[0]
            for i, (gv, ev) in enumerate(zip(got_empty, exp_empty)):
                assert_val_close(gv, ev, label=f"empty_a0[{i}]")

        # 1b. Non-empty with carry-safe I128 (>2^63), NaN/-0.0/+Inf, Welford high-offset,
        # VARCHAR MIN/MAX, global filter + per-agg FILTER, COUNT(DISTINCT)!
        rng = np.random.default_rng(1001)
        n = 4096
        big_i64 = ((1 << 60) + rng.integers(-5000, 5000, size=n, dtype=np.int64)).astype(np.int64)
        big_valid = (np.arange(n) % 17) != 0
        f_vals = rng.normal(loc=100.0, scale=25.0, size=n).astype(np.float64)
        f_vals[3] = -0.0
        f_vals[5] = 0.0
        f_vals[7] = float("inf")
        f_vals[9] = float("-inf")
        f_vals[11] = f64_from_bits(0x7FF8000000000000)
        f_vals[13] = f64_from_bits(0xFFF8000000001234)
        f_valid = (np.arange(n) % 19) != 0
        w_vals = (1e9 + rng.normal(loc=0.0, scale=5.0, size=n)).astype(np.float64)
        w_valid = (np.arange(n) % 23) != 0
        d_vals = rng.integers(-200, 200, size=n, dtype=np.int64)
        d_valid = (np.arange(n) % 11) != 0
        s_vals: list[str | None] = [
            None if (i % 29 == 0) else ("" if i % 47 == 0 else f"shared_prefix_1234_{(i * 37) % 997:04d}")
            for i in range(n)
        ]
        g_filter = (np.arange(n) % 5) != 0
        a_filter = (np.arange(n) % 3) != 0

        con.execute("CREATE TABLE t_a0 (bi BIGINT, fv DOUBLE, wv DOUBLE, dv BIGINT, sv VARCHAR, gf BOOLEAN, af BOOLEAN)")
        rows_py = [
            (
                None if not big_valid[i] else int(big_i64[i]),
                None if not f_valid[i] else float(f_vals[i]),
                None if not w_valid[i] else float(w_vals[i]),
                None if not d_valid[i] else int(d_vals[i]),
                s_vals[i],
                bool(g_filter[i]),
                bool(a_filter[i]),
            )
            for i in range(n)
        ]
        con.executemany("INSERT INTO t_a0 VALUES (?, ?, ?, ?, ?, ?, ?)", rows_py)
        exp = con.execute(
            """
            SELECT
                COUNT(*),
                COUNT(bi) FILTER (WHERE af),
                SUM(bi),
                SUM(wv) FILTER (WHERE af),
                AVG(wv),
                MIN(fv),
                MAX(fv),
                MIN(sv),
                MAX(sv),
                VAR_SAMP(wv),
                VAR_POP(wv),
                STDDEV_SAMP(wv),
                STDDEV_POP(wv),
                COUNT(DISTINCT dv) FILTER (WHERE af),
                COUNT(DISTINCT fv)
            FROM t_a0
            WHERE gf
            """
        ).fetchall()[0]

        with AllocPool(gpu) as pool:
            c_bi = pool.upload_fixed_col(big_i64, TENZZA_DTYPE_I64, big_valid)
            c_fv = pool.upload_fixed_col(f_vals, TENZZA_DTYPE_F64, f_valid)
            c_wv = pool.upload_fixed_col(w_vals, TENZZA_DTYPE_F64, w_valid)
            c_dv = pool.upload_fixed_col(d_vals, TENZZA_DTYPE_I64, d_valid)
            c_sv = pool.upload_varchar_col(s_vals)
            d_gf = pool.upload(pack_validity(g_filter))
            d_af = pool.upload(pack_validity(a_filter))

            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT, value_col_idx=0, has_filter_mask=1, d_filter_bitmask_or_null=ctypes.c_void_p(d_af)),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_F64, value_col_idx=2, has_filter_mask=1, d_filter_bitmask_or_null=ctypes.c_void_p(d_af)),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=4),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=4),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_POP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_SAMP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_POP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=3, has_filter_mask=1, d_filter_bitmask_or_null=ctypes.c_void_p(d_af)),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=1),
            ]
            outs = [
                pool.alloc_out_col(1, TENZZA_DTYPE_I64),
                pool.alloc_out_col(1, TENZZA_DTYPE_I64),
                pool.alloc_out_col(1, TENZZA_DTYPE_I128),
                pool.alloc_out_col(1, TENZZA_DTYPE_F64),
                pool.alloc_out_col(1, TENZZA_DTYPE_F64),
                pool.alloc_out_col(1, TENZZA_DTYPE_F64),
                pool.alloc_out_col(1, TENZZA_DTYPE_F64),
                pool.alloc_out_col(1, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=256),
                pool.alloc_out_col(1, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=256),
                pool.alloc_out_col(1, TENZZA_DTYPE_F64),
                pool.alloc_out_col(1, TENZZA_DTYPE_F64),
                pool.alloc_out_col(1, TENZZA_DTYPE_F64),
                pool.alloc_out_col(1, TENZZA_DTYPE_F64),
                pool.alloc_out_col(1, TENZZA_DTYPE_I64),
                pool.alloc_out_col(1, TENZZA_DTYPE_I64),
            ]
            rc, res, _, ret_a = run_eval(
                gpu, [c_bi, c_fv, c_wv, c_dv, c_sv], n, [], aggs, None, outs, 1,
                variant_hint=TENZZA_AGG_VARIANT_A0_TREE_RLE,
                d_global_filter=d_gf,
            )
            assert rc == TENZZA_AGG_OK
            assert res.executed_variant == TENZZA_AGG_VARIANT_A0_TREE_RLE
            assert res.out_num_groups == 1
            got = collect_rows(gpu, [], ret_a, 1)[0]
            for i, (gv, ev) in enumerate(zip(got, exp)):
                assert_val_close(gv, ev, label=f"a0[{i}]", rtol=1e-5, atol=1e-5)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 2. Variant A1: Direct SMEM Low-NDV (<= 32) + Warp-Replicated Dense Slots
# ---------------------------------------------------------------------------


def test_a1_smem_direct_low_ndv(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1002)
    n = 30_000
    keys = rng.integers(-8, 22, size=n, dtype=np.int32)
    k_valid = (np.arange(n) % 41) != 0
    vals_i = rng.integers(-10_000, 10_000, size=n, dtype=np.int64)
    vals_f = (1e6 + rng.normal(0.0, 15.0, size=n)).astype(np.float64)
    v_valid = (np.arange(n) % 13) != 0
    d_vals = rng.integers(0, 64, size=n, dtype=np.int32)

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.execute("CREATE TABLE t_a1 (k INTEGER, vi BIGINT, vf DOUBLE, dv INTEGER)")
        con.executemany(
            "INSERT INTO t_a1 VALUES (?, ?, ?, ?)",
            [
                (
                    None if not k_valid[i] else int(keys[i]),
                    None if not v_valid[i] else int(vals_i[i]),
                    None if not v_valid[i] else float(vals_f[i]),
                    None if not v_valid[i] else int(d_vals[i]),
                )
                for i in range(n)
            ],
        )
        exp = con.execute(
            """
            SELECT k, COUNT(*), COUNT(vi), SUM(vi), AVG(vf), MIN(vf), MAX(vf),
                   VAR_SAMP(vf), STDDEV_POP(vf), COUNT(DISTINCT dv)
            FROM t_a1 GROUP BY k
            """
        ).fetchall()

        with AllocPool(gpu) as pool:
            c_k = pool.upload_fixed_col(keys, TENZZA_DTYPE_I32, k_valid)
            c_vi = pool.upload_fixed_col(vals_i, TENZZA_DTYPE_I64, v_valid)
            c_vf = pool.upload_fixed_col(vals_f, TENZZA_DTYPE_F64, v_valid)
            c_dv = pool.upload_fixed_col(d_vals, TENZZA_DTYPE_I32, v_valid)
            cap = 64
            out_k = [pool.alloc_out_col(cap, TENZZA_DTYPE_I32)]
            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_POP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=3, distinct_tier_hint=TENZZA_AGG_DISTINCT_BITSET),
            ]
            out_a = [
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
            ]
            rc, res, rk, ra = run_eval(
                gpu, [c_k, c_vi, c_vf, c_dv], n,
                [TenzzaAggKeySpec(col_idx=0)], aggs, out_k, out_a, cap,
                variant_hint=TENZZA_AGG_VARIANT_A1_SMEM_DIRECT, ndv_hint=31,
            )
            assert rc == TENZZA_AGG_OK
            assert res.executed_variant == TENZZA_AGG_VARIANT_A1_SMEM_DIRECT
            got = collect_rows(gpu, rk, ra, int(res.out_num_groups))
            assert_grouped_rows_equal(got, exp, num_keys=1, rtol=1e-5, atol=1e-5)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 3. Variant A2: Heavy-Hitter 90% Zipf Skew AND A2 -> A4 Adaptive Zero-Rescan Spill
# ---------------------------------------------------------------------------


def test_a2_zipf_heavy_hitter_and_adaptive_midscan_spill(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1003)
    con = duckdb.connect(config={"threads": "4"})
    try:
        # 3a. 90% Zipf skew fitting in SMEM (NDV = 100 <= 192 -> spill_triggered == 0)
        n1 = 40_000
        n_hot = int(n1 * 0.90)
        hot_keys = rng.integers(0, 8, size=n_hot, dtype=np.int64)
        tail_keys = rng.integers(8, 100, size=n1 - n_hot, dtype=np.int64)
        keys1 = np.concatenate([hot_keys, tail_keys])
        rng.shuffle(keys1)
        vals1 = rng.integers(-500, 500, size=n1, dtype=np.int64)
        fvals1 = (5e5 + rng.normal(0.0, 7.5, size=n1)).astype(np.float64)

        con.execute("CREATE TABLE t_a2_hot (k BIGINT, vi BIGINT, vf DOUBLE)")
        con.executemany("INSERT INTO t_a2_hot VALUES (?, ?, ?)", [(int(keys1[i]), int(vals1[i]), float(fvals1[i])) for i in range(n1)])
        exp1 = con.execute("SELECT k, COUNT(*), SUM(vi), AVG(vf), MIN(vi), MAX(vi), VAR_SAMP(vf), STDDEV_POP(vf) FROM t_a2_hot GROUP BY k").fetchall()

        with AllocPool(gpu) as pool:
            c_k = pool.upload_fixed_col(keys1, TENZZA_DTYPE_I64)
            c_vi = pool.upload_fixed_col(vals1, TENZZA_DTYPE_I64)
            c_vf = pool.upload_fixed_col(fvals1, TENZZA_DTYPE_F64)
            cap = 256
            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_POP, value_col_idx=2),
            ]
            out_a = [
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
            ]
            rc, res, rk, ra = run_eval(
                gpu, [c_k, c_vi, c_vf], n1,
                [TenzzaAggKeySpec(col_idx=0)], aggs, [pool.alloc_out_col(cap, TENZZA_DTYPE_I64)], out_a, cap,
                variant_hint=TENZZA_AGG_VARIANT_A2_SMEM_SPILL,
            )
            assert rc == TENZZA_AGG_OK
            assert res.spill_triggered == 0
            assert res.executed_variant == TENZZA_AGG_VARIANT_A2_SMEM_SPILL
            assert_grouped_rows_equal(collect_rows(gpu, rk, ra, int(res.out_num_groups)), exp1, num_keys=1, rtol=1e-5, atol=1e-5)

        # 3b. High NDV (4,000 keys > SMEM cap 192) -> MUST adaptively spill mid-scan to A4 with ZERO rescan!
        n2 = 50_000
        keys2 = rng.integers(0, 4_000, size=n2, dtype=np.int64)
        vals2 = rng.integers(-10_000, 10_000, size=n2, dtype=np.int64)
        fvals2 = (1e6 + rng.normal(0.0, 12.0, size=n2)).astype(np.float64)
        con.execute("CREATE TABLE t_a2_spill (k BIGINT, vi BIGINT, vf DOUBLE)")
        con.executemany("INSERT INTO t_a2_spill VALUES (?, ?, ?)", [(int(keys2[i]), int(vals2[i]), float(fvals2[i])) for i in range(n2)])
        exp2 = con.execute("SELECT k, COUNT(*), SUM(vi), AVG(vf), MIN(vi), MAX(vi), VAR_SAMP(vf), STDDEV_POP(vf) FROM t_a2_spill GROUP BY k").fetchall()

        with AllocPool(gpu) as pool:
            c_k = pool.upload_fixed_col(keys2, TENZZA_DTYPE_I64)
            c_vi = pool.upload_fixed_col(vals2, TENZZA_DTYPE_I64)
            c_vf = pool.upload_fixed_col(fvals2, TENZZA_DTYPE_F64)
            cap = 8192
            out_a = [
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
            ]
            rc, res, rk, ra = run_eval(
                gpu, [c_k, c_vi, c_vf], n2,
                [TenzzaAggKeySpec(col_idx=0)], aggs, [pool.alloc_out_col(cap, TENZZA_DTYPE_I64)], out_a, cap,
                variant_hint=TENZZA_AGG_VARIANT_A2_SMEM_SPILL,
            )
            assert rc == TENZZA_AGG_OK
            assert res.spill_triggered == 1
            assert res.executed_variant == TENZZA_AGG_VARIANT_A4_GLOBAL_HASH
            assert_grouped_rows_equal(collect_rows(gpu, rk, ra, int(res.out_num_groups)), exp2, num_keys=1, rtol=1e-5, atol=1e-5)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 4. Variant A3: Strictly !seg_has_null-Gated RLE + Nullable Guard + LocalDict
# ---------------------------------------------------------------------------


def test_a3_rle_nonnull_vs_nullable_guard_and_local_dict(gpu: GpuRuntime) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # 4a. Non-null RLE (seg_has_null = 0): compact run arrays weighted by run_len!
        run_keys = np.array([10, 20, 10, 30, 20, 40], dtype=np.int64)
        run_vals = np.array([5, -3, 7, 100, 9, 2], dtype=np.int64)
        run_lens = np.array([1000, 500, 250, 750, 1200, 300], dtype=np.uint32)
        exp_keys_flat = np.repeat(run_keys, run_lens)
        exp_vals_flat = np.repeat(run_vals, run_lens)

        con.execute("CREATE TABLE t_a3_rle (k BIGINT, v BIGINT)")
        con.executemany("INSERT INTO t_a3_rle VALUES (?, ?)", [(int(exp_keys_flat[i]), int(exp_vals_flat[i])) for i in range(len(exp_keys_flat))])
        exp_rle = con.execute("SELECT k, COUNT(*), COUNT(v), SUM(v), AVG(v), MIN(v), MAX(v), VAR_POP(v) FROM t_a3_rle GROUP BY k").fetchall()

        with AllocPool(gpu) as pool:
            c_rk = pool.upload_fixed_col(run_keys, TENZZA_DTYPE_I64)
            c_rv = pool.upload_fixed_col(run_vals, TENZZA_DTYPE_I64)
            d_rl = pool.upload(run_lens)
            cap = 16
            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_POP, value_col_idx=1),
            ]
            out_a = [
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
            ]
            rc, res, rk, ra = run_eval(
                gpu, [c_rk, c_rv], len(run_keys),
                [TenzzaAggKeySpec(col_idx=0, seg_has_null=0, d_rle_run_lengths_or_null=ctypes.c_void_p(d_rl), rle_num_runs=len(run_keys))],
                aggs, [pool.alloc_out_col(cap, TENZZA_DTYPE_I64)], out_a, cap,
                variant_hint=TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG,
            )
            assert rc == TENZZA_AGG_OK
            assert res.executed_variant == TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG
            assert_grouped_rows_equal(collect_rows(gpu, rk, ra, int(res.out_num_groups)), exp_rle, num_keys=1)

        # 4b. Nullable RLE guard (seg_has_null = 1): NULLs appear INSIDE runs -> MUST fall back cleanly & match DuckDB!
        n_flat = len(exp_keys_flat)
        k_valid_null = np.ones(n_flat, dtype=np.bool_)
        v_valid_null = np.ones(n_flat, dtype=np.bool_)
        k_valid_null[::7] = False
        v_valid_null[::5] = False
        con.execute("CREATE TABLE t_a3_null (k BIGINT, v BIGINT)")
        con.executemany(
            "INSERT INTO t_a3_null VALUES (?, ?)",
            [(None if not k_valid_null[i] else int(exp_keys_flat[i]), None if not v_valid_null[i] else int(exp_vals_flat[i])) for i in range(n_flat)],
        )
        exp_null = con.execute("SELECT k, COUNT(*), COUNT(v), SUM(v), AVG(v), MIN(v), MAX(v), VAR_POP(v) FROM t_a3_null GROUP BY k").fetchall()

        with AllocPool(gpu) as pool:
            c_fk = pool.upload_fixed_col(exp_keys_flat, TENZZA_DTYPE_I64, k_valid_null)
            c_fv = pool.upload_fixed_col(exp_vals_flat, TENZZA_DTYPE_I64, v_valid_null)
            d_rl = pool.upload(run_lens)
            cap = 16
            out_a = [
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
            ]
            rc, res, rk, ra = run_eval(
                gpu, [c_fk, c_fv], n_flat,
                [TenzzaAggKeySpec(col_idx=0, seg_has_null=1, d_rle_run_lengths_or_null=ctypes.c_void_p(d_rl), rle_num_runs=len(run_keys))],
                aggs, [pool.alloc_out_col(cap, TENZZA_DTYPE_I64)], out_a, cap,
                variant_hint=TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG,
            )
            assert rc == TENZZA_AGG_OK
            assert res.executed_variant == TENZZA_AGG_VARIANT_A4_GLOBAL_HASH
            assert_grouped_rows_equal(collect_rows(gpu, rk, ra, int(res.out_num_groups)), exp_null, num_keys=1)

        # 4c. LocalDict dense code pre-aggregation (no RLE, compact U16 codes 0..511)
        rng = np.random.default_rng(1004)
        n_dict = 10_000
        codes = rng.integers(0, 512, size=n_dict, dtype=np.uint16)
        dvals = rng.integers(-100, 100, size=n_dict, dtype=np.int64)
        con.execute("CREATE TABLE t_a3_dict (k USMALLINT, v BIGINT)")
        con.executemany("INSERT INTO t_a3_dict VALUES (?, ?)", [(int(codes[i]), int(dvals[i])) for i in range(n_dict)])
        exp_dict = con.execute("SELECT k, COUNT(*), SUM(v) FROM t_a3_dict GROUP BY k").fetchall()
        with AllocPool(gpu) as pool:
            c_c = pool.upload_fixed_col(codes, TENZZA_DTYPE_U16)
            c_v = pool.upload_fixed_col(dvals, TENZZA_DTYPE_I64)
            cap = 1024
            rc, res, rk, ra = run_eval(
                gpu, [c_c, c_v], n_dict,
                [TenzzaAggKeySpec(col_idx=0, seg_has_null=0)],
                [TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR), TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1)],
                [pool.alloc_out_col(cap, TENZZA_DTYPE_U16)],
                [pool.alloc_out_col(cap, TENZZA_DTYPE_I64), pool.alloc_out_col(cap, TENZZA_DTYPE_I128)],
                cap, variant_hint=TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG,
            )
            assert rc == TENZZA_AGG_OK
            assert res.executed_variant == TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG
            assert_grouped_rows_equal(collect_rows(gpu, rk, ra, int(res.out_num_groups)), exp_dict, num_keys=1)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 5. Variant A4: Multi-Key Mixed (I64 + F64(NaN/-0.0) + VARCHAR >16B + NULLs),
#    Prefix64 String MIN/MAX, Welford, 3-Tier COUNT(DISTINCT), & ExprProgram
# ---------------------------------------------------------------------------


def test_a4_multikey_mixed_prefix64_welford_and_3tier_distinct(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1005)
    n = 12_000
    k_i64 = rng.integers(-5, 6, size=n, dtype=np.int64)
    k_i64_valid = (np.arange(n) % 23) != 0

    f_choices = [
        -0.0,
        0.0,
        1.5,
        -2.5,
        float("inf"),
        float("-inf"),
        f64_from_bits(0x7FF8000000000000),
        f64_from_bits(0xFFF800000000CAFE),
    ]
    k_f64 = np.array([f_choices[int(x)] for x in rng.integers(0, len(f_choices), size=n)], dtype=np.float64)
    k_f64_valid = (np.arange(n) % 19) != 0

    s_pool = [
        None,
        "",
        "short",
        "long_shared_prefix_0123456789_alpha",
        "long_shared_prefix_0123456789_beta",
        "long_shared_prefix_0123456789_gamma_tail",
    ]
    k_str = [s_pool[int(x)] for x in rng.integers(0, len(s_pool), size=n)]

    v_big = ((1 << 58) + rng.integers(-5000, 5000, size=n, dtype=np.int64)).astype(np.int64)
    v_w = (1e8 + rng.normal(0.0, 20.0, size=n)).astype(np.float64)
    v_str: list[str | None] = [
        None if (i % 17 == 0) else ("" if i % 53 == 0 else f"common_prefix_abcdef_{(i * 19) % 313:04d}_z")
        for i in range(n)
    ]
    d_int = rng.integers(-50, 50, size=n, dtype=np.int32)
    d_int_valid = (np.arange(n) % 7) != 0
    d_flt = np.array([f_choices[int(x)] for x in rng.integers(0, len(f_choices), size=n)], dtype=np.float64)
    d_flt_valid = (np.arange(n) % 9) != 0
    d_str: list[str | None] = [
        None if (i % 11 == 0) else f"dist_shared_prefix_123456_{(i * 13) % 29:02d}"
        for i in range(n)
    ]

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE t_a4 (
                ki BIGINT, kf DOUBLE, ks VARCHAR,
                vb BIGINT, vw DOUBLE, vs VARCHAR,
                di INTEGER, df DOUBLE, ds VARCHAR
            )
            """
        )
        con.executemany(
            "INSERT INTO t_a4 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    None if not k_i64_valid[i] else int(k_i64[i]),
                    None if not k_f64_valid[i] else float(k_f64[i]),
                    k_str[i],
                    int(v_big[i]),
                    float(v_w[i]),
                    v_str[i],
                    None if not d_int_valid[i] else int(d_int[i]),
                    None if not d_flt_valid[i] else float(d_flt[i]),
                    d_str[i],
                )
                for i in range(n)
            ],
        )
        exp = con.execute(
            """
            SELECT ki, kf, ks,
                   COUNT(*), SUM(vb), AVG(vw),
                   MIN(vs), MAX(vs),
                   VAR_SAMP(vw), VAR_POP(vw), STDDEV_SAMP(vw), STDDEV_POP(vw),
                   COUNT(DISTINCT di), COUNT(DISTINCT df), COUNT(DISTINCT ds)
            FROM t_a4
            GROUP BY ki, kf, ks
            """
        ).fetchall()

        with AllocPool(gpu) as pool:
            cols = [
                pool.upload_fixed_col(k_i64, TENZZA_DTYPE_I64, k_i64_valid),
                pool.upload_fixed_col(k_f64, TENZZA_DTYPE_F64, k_f64_valid),
                pool.upload_varchar_col(k_str),
                pool.upload_fixed_col(v_big, TENZZA_DTYPE_I64),
                pool.upload_fixed_col(v_w, TENZZA_DTYPE_F64),
                pool.upload_varchar_col(v_str),
                pool.upload_fixed_col(d_int, TENZZA_DTYPE_I32, d_int_valid),
                pool.upload_fixed_col(d_flt, TENZZA_DTYPE_F64, d_flt_valid),
                pool.upload_varchar_col(d_str),
            ]
            cap = 2048
            # Verify ALL 3 COUNT(DISTINCT) tiers forced explicitly!
            for tier in (TENZZA_AGG_DISTINCT_BITSET, TENZZA_AGG_DISTINCT_GROUP_HASH, TENZZA_AGG_DISTINCT_SORT_DEDUP):
                out_k = [
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=cap * 64),
                ]
                aggs = [
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=3),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=4),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=5),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=5),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=4),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_POP, value_col_idx=4),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_SAMP, value_col_idx=4),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_POP, value_col_idx=4),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=6, distinct_tier_hint=tier),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=7, distinct_tier_hint=tier),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=8, distinct_tier_hint=tier),
                ]
                out_a = [
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=cap * 64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=cap * 64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                ]
                rc, res, rk, ra = run_eval(
                    gpu, cols, n,
                    [TenzzaAggKeySpec(col_idx=0), TenzzaAggKeySpec(col_idx=1), TenzzaAggKeySpec(col_idx=2)],
                    aggs, out_k, out_a, cap,
                    variant_hint=TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
                )
                assert rc == TENZZA_AGG_OK
                assert res.executed_variant == TENZZA_AGG_VARIANT_A4_GLOBAL_HASH
                assert_grouped_rows_equal(collect_rows(gpu, rk, ra, int(res.out_num_groups)), exp, num_keys=3, rtol=1e-5, atol=1e-5)
    finally:
        con.close()


def test_expr_program_key_and_agg_input(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1006)
    n = 4096
    c0 = rng.integers(0, 20, size=n, dtype=np.int64)
    c1 = rng.integers(-100, 100, size=n, dtype=np.int64)

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.execute("CREATE TABLE t_expr (a BIGINT, b BIGINT)")
        con.executemany("INSERT INTO t_expr VALUES (?, ?)", [(int(c0[i]), int(c1[i])) for i in range(n)])
        exp = con.execute("SELECT (a + 10) AS k, COUNT(*), SUM(b * 3) FROM t_expr GROUP BY (a + 10)").fetchall()

        # Key program: r0 = col[0], r1 = const(10), r2 = r0 + r1
        key_prog = TenzzaExprProgramDesc(num_instructions=3, output_reg=2, output_dtype=TENZZA_DTYPE_I64, num_inputs=2, max_live_regs=3)
        key_prog.instructions[0] = TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=0, result_type=TENZZA_DTYPE_I64)
        key_prog.instructions[1] = TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=1, result_type=TENZZA_DTYPE_I64, imm_i64=10)
        key_prog.instructions[2] = TenzzaExprInstr(opcode=TENZZA_EOP_ADD, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_I64)

        # Agg program: r0 = col[1], r1 = const(3), r2 = r0 * r1
        agg_prog = TenzzaExprProgramDesc(num_instructions=3, output_reg=2, output_dtype=TENZZA_DTYPE_I64, num_inputs=2, max_live_regs=3)
        agg_prog.instructions[0] = TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=1, result_type=TENZZA_DTYPE_I64)
        agg_prog.instructions[1] = TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=1, result_type=TENZZA_DTYPE_I64, imm_i64=3)
        agg_prog.instructions[2] = TenzzaExprInstr(opcode=TENZZA_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_I64)

        with AllocPool(gpu) as pool:
            v0 = pool.upload_fixed_col(c0, TENZZA_DTYPE_I64)
            v1 = pool.upload_fixed_col(c1, TENZZA_DTYPE_I64)
            cap = 64
            rc, res, rk, ra = run_eval(
                gpu, [v0, v1], n,
                [TenzzaAggKeySpec(col_idx=0, is_expr=1, expr_program_or_null=ctypes.pointer(key_prog))],
                [
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1, has_expr_input=1, expr_input_or_null=ctypes.pointer(agg_prog)),
                ],
                [pool.alloc_out_col(cap, TENZZA_DTYPE_I64)],
                [pool.alloc_out_col(cap, TENZZA_DTYPE_I64), pool.alloc_out_col(cap, TENZZA_DTYPE_I128)],
                cap, variant_hint=TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
            )
            assert rc == TENZZA_AGG_OK
            assert_grouped_rows_equal(collect_rows(gpu, rk, ra, int(res.out_num_groups)), exp, num_keys=1)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 6. Variant A5: Tight-VRAM Streaming Radix-Partitioned High-NDV GroupBy
# ---------------------------------------------------------------------------


def test_a5_tight_vram_streaming_high_ndv(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1007)
    n = 120_000
    ndv = 45_000
    keys = rng.integers(0, ndv, size=n, dtype=np.int64)
    vals_i = rng.integers(-10_000, 10_000, size=n, dtype=np.int64)
    vals_f = rng.normal(50.0, 10.0, size=n).astype(np.float64)
    d_vals = rng.integers(0, 16, size=n, dtype=np.int32)
    s_vals = [f"part_str_{(int(keys[i]) * 7 + (i % 5)) % 997:03d}" for i in range(n)]

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.execute("CREATE TABLE t_a5 (k BIGINT, vi BIGINT, vf DOUBLE, dv INTEGER, sv VARCHAR)")
        con.execute(
            "INSERT INTO t_a5 SELECT * FROM (SELECT unnest(?::BIGINT[]), unnest(?::BIGINT[]), unnest(?::DOUBLE[]), unnest(?::INTEGER[]), unnest(?::VARCHAR[]))",
            [keys.tolist(), vals_i.tolist(), vals_f.tolist(), d_vals.tolist(), s_vals],
        )
        exp = con.execute(
            "SELECT k, COUNT(*), SUM(vi), AVG(vf), MIN(sv), VAR_POP(vf), COUNT(DISTINCT dv) FROM t_a5 GROUP BY k"
        ).fetchall()

        with AllocPool(gpu) as pool:
            c_k = pool.upload_fixed_col(keys, TENZZA_DTYPE_I64)
            c_vi = pool.upload_fixed_col(vals_i, TENZZA_DTYPE_I64)
            c_vf = pool.upload_fixed_col(vals_f, TENZZA_DTYPE_F64)
            c_dv = pool.upload_fixed_col(d_vals, TENZZA_DTYPE_I32)
            c_sv = pool.upload_varchar_col(s_vals)
            cap = ndv + 64
            tight_budget = 16 * 1024 * 1024  # Strict 16 MiB VRAM scratch budget on 120K rows!

            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=4),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_POP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=3),
            ]
            out_a = [
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=cap * 24),
                pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
            ]
            rc, res, rk, ra = run_eval(
                gpu, [c_k, c_vi, c_vf, c_dv, c_sv], n,
                [TenzzaAggKeySpec(col_idx=0)], aggs, [pool.alloc_out_col(cap, TENZZA_DTYPE_I64)], out_a, cap,
                variant_hint=TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED,
                vram_budget_bytes=tight_budget,
                partition_bits=6,
                tile_rows=16384,
            )
            assert rc == TENZZA_AGG_OK
            assert res.executed_variant == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED
            assert res.partitions_processed > 1
            assert 0 < res.peak_scratch_bytes <= tight_budget
            assert_grouped_rows_equal(collect_rows(gpu, rk, ra, int(res.out_num_groups)), exp, num_keys=1, rtol=1e-5, atol=1e-5)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 7. Variant A6: Sort + Base-257 / Canonical Total Order + Segment Reduction
# ---------------------------------------------------------------------------


def test_a6_sort_radix257_strings_and_multikey(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1008)
    n = 15_000
    # Mix of short (<=7B) strings, long (>16B) strings with identical 12-byte prefixes, "", and NULLs!
    s_domain = [
        None,
        "",
        "a",
        "aa",
        "ab",
        "prefix_12345678_alpha_long",
        "prefix_12345678_beta_long",
        "prefix_12345678_gamma_longer_tail",
        "z_tail",
    ]
    k_str = [s_domain[int(x)] for x in rng.integers(0, len(s_domain), size=n)]
    f_dom = [-0.0, 0.0, -3.5, 2.5, float("inf"), f64_from_bits(0x7FF8000000000000)]
    k_flt = np.array([f_dom[int(x)] for x in rng.integers(0, len(f_dom), size=n)], dtype=np.float64)
    vals_i = rng.integers(-1000, 1000, size=n, dtype=np.int64)
    vals_f = (1e5 + rng.normal(0.0, 9.0, size=n)).astype(np.float64)
    d_vals = rng.integers(0, 30, size=n, dtype=np.int32)

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.execute("CREATE TABLE t_a6 (ks VARCHAR, kf DOUBLE, vi BIGINT, vf DOUBLE, dv INTEGER)")
        con.executemany(
            "INSERT INTO t_a6 VALUES (?, ?, ?, ?, ?)",
            [(k_str[i], float(k_flt[i]), int(vals_i[i]), float(vals_f[i]), int(d_vals[i])) for i in range(n)],
        )
        # Single VARCHAR Base-257 test
        exp_str = con.execute(
            "SELECT ks, COUNT(*), SUM(vi), VAR_SAMP(vf), STDDEV_POP(vf), COUNT(DISTINCT dv) FROM t_a6 GROUP BY ks ORDER BY ks NULLS FIRST"
        ).fetchall()
        # Multi-key (VARCHAR + F64) test
        exp_mk = con.execute(
            "SELECT ks, kf, COUNT(*), SUM(vi), AVG(vf), MIN(vf), MAX(vf), VAR_POP(vf) FROM t_a6 GROUP BY ks, kf ORDER BY ks NULLS FIRST, kf NULLS FIRST"
        ).fetchall()

        with AllocPool(gpu) as pool:
            c_ks = pool.upload_varchar_col(k_str)
            c_kf = pool.upload_fixed_col(k_flt, TENZZA_DTYPE_F64)
            c_vi = pool.upload_fixed_col(vals_i, TENZZA_DTYPE_I64)
            c_vf = pool.upload_fixed_col(vals_f, TENZZA_DTYPE_F64)
            c_dv = pool.upload_fixed_col(d_vals, TENZZA_DTYPE_I32)

            cap = 128
            rc1, res1, rk1, ra1 = run_eval(
                gpu, [c_ks, c_kf, c_vi, c_vf, c_dv], n,
                [TenzzaAggKeySpec(col_idx=0)],
                [
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=2),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=3),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_STDDEV_POP, value_col_idx=3),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=4, distinct_tier_hint=TENZZA_AGG_DISTINCT_SORT_DEDUP),
                ],
                [pool.alloc_out_col(cap, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=cap * 64)],
                [
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                ],
                cap, variant_hint=TENZZA_AGG_VARIANT_A6_SORT_RADIX257,
            )
            assert rc1 == TENZZA_AGG_OK
            assert res1.executed_variant == TENZZA_AGG_VARIANT_A6_SORT_RADIX257
            got1 = collect_rows(gpu, rk1, ra1, int(res1.out_num_groups))
            assert len(got1) == len(exp_str)
            for g_row, e_row in zip(got1, exp_str):
                assert g_row[0] == e_row[0]  # Exact sorted order!
                for idx in range(1, len(e_row)):
                    assert_val_close(g_row[idx], e_row[idx], rtol=1e-5, atol=1e-5)

            rc2, res2, rk2, ra2 = run_eval(
                gpu, [c_ks, c_kf, c_vi, c_vf, c_dv], n,
                [TenzzaAggKeySpec(col_idx=0), TenzzaAggKeySpec(col_idx=1)],
                [
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=2),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=3),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=3),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=3),
                    TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_POP, value_col_idx=3),
                ],
                [
                    pool.alloc_out_col(cap, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=cap * 64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                ],
                [
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_I128),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                    pool.alloc_out_col(cap, TENZZA_DTYPE_F64),
                ],
                cap, variant_hint=TENZZA_AGG_VARIANT_A6_SORT_RADIX257,
            )
            assert rc2 == TENZZA_AGG_OK
            assert res2.executed_variant == TENZZA_AGG_VARIANT_A6_SORT_RADIX257
            assert_grouped_rows_equal(collect_rows(gpu, rk2, ra2, int(res2.out_num_groups)), exp_mk, num_keys=2, rtol=1e-5, atol=1e-5)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 8. Variant A7: Bloom Top-K (ORDER BY agg DESC/ASC LIMIT K OFFSET M)
# ---------------------------------------------------------------------------


def test_a7_bloom_topk_limit_offset_desc_and_asc(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1009)
    # 40 heavy hitters with strictly distinct counts (50..440) + 15,000 singleton keys -> triggers L2 Bloom!
    heavy_list = []
    for k in range(40):
        heavy_list.append(np.full(50 + k * 10, k, dtype=np.int64))
    singletons = np.arange(10_000, 25_000, dtype=np.int64)
    keys = np.concatenate(heavy_list + [singletons])
    rng.shuffle(keys)
    n = len(keys)
    vals = (keys % 97 + 1).astype(np.float64)
    v_valid = keys != 10_000  # One group has NULL sum to test NULLS LAST in ASC/DESC!

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.execute("CREATE TABLE t_a7 (k BIGINT, v DOUBLE)")
        con.execute(
            "INSERT INTO t_a7 SELECT * FROM (SELECT unnest(?::BIGINT[]), unnest(?::DOUBLE[]))",
            [keys.tolist(), [None if not v_valid[i] else float(vals[i]) for i in range(n)]],
        )
        exp_desc = con.execute(
            "SELECT k, COUNT(*) AS c, SUM(v) FROM t_a7 GROUP BY k ORDER BY c DESC LIMIT 12 OFFSET 4"
        ).fetchall()
        exp_asc = con.execute(
            "SELECT k, COUNT(*) AS c, SUM(v) AS s FROM t_a7 GROUP BY k ORDER BY s ASC LIMIT 10 OFFSET 2"
        ).fetchall()

        with AllocPool(gpu) as pool:
            c_k = pool.upload_fixed_col(keys, TENZZA_DTYPE_I64)
            c_v = pool.upload_fixed_col(vals, TENZZA_DTYPE_F64, v_valid)
            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_F64, value_col_idx=1),
            ]
            # 8a. ORDER BY COUNT(*) DESC LIMIT 12 OFFSET 4 (capacity_groups == limit_k == 12!)
            rc1, res1, rk1, ra1 = run_eval(
                gpu, [c_k, c_v], n, [TenzzaAggKeySpec(col_idx=0)], aggs,
                [pool.alloc_out_col(12, TENZZA_DTYPE_I64)],
                [pool.alloc_out_col(12, TENZZA_DTYPE_I64), pool.alloc_out_col(12, TENZZA_DTYPE_F64)],
                12, variant_hint=TENZZA_AGG_VARIANT_A7_BLOOM_TOPK,
                order_by_agg_idx=0, order_desc=1, has_limit=1, limit_k=12, offset_m=4,
            )
            assert rc1 == TENZZA_AGG_OK
            assert res1.executed_variant == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK
            assert res1.out_num_groups == 12
            got1 = collect_rows(gpu, rk1, ra1, 12)
            for (gk, gc, gs), (ek, ec, es) in zip(got1, exp_desc):
                assert gk == ek and gc == ec
                assert_val_close(gs, es)

            # 8b. ORDER BY SUM(v) ASC LIMIT 10 OFFSET 2 (NULLS LAST verified!)
            rc2, res2, rk2, ra2 = run_eval(
                gpu, [c_k, c_v], n, [TenzzaAggKeySpec(col_idx=0)], aggs,
                [pool.alloc_out_col(10, TENZZA_DTYPE_I64)],
                [pool.alloc_out_col(10, TENZZA_DTYPE_I64), pool.alloc_out_col(10, TENZZA_DTYPE_F64)],
                10, variant_hint=TENZZA_AGG_VARIANT_A7_BLOOM_TOPK,
                order_by_agg_idx=1, order_desc=0, has_limit=1, limit_k=10, offset_m=2,
            )
            assert rc2 == TENZZA_AGG_OK
            assert res2.executed_variant == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK
            assert res2.out_num_groups == 10
            got2 = collect_rows(gpu, rk2, ra2, 10)
            # Every returned row must have non-NULL sum (since NULL sorts LAST!) and match sorted ASC values.
            assert [round(r[2], 6) for r in got2] == [round(r[2], 6) for r in exp_asc]
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 9. Variant A8: Exact Unordered LIMIT (Every Returned Group Has Exact Full-Table Agg!)
# ---------------------------------------------------------------------------


def test_a8_exact_unordered_limit(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1010)
    n = 40_000
    keys = rng.integers(0, 2_000, size=n, dtype=np.int64)
    vals_i = rng.integers(-5000, 5000, size=n, dtype=np.int64)
    vals_f = (1e4 + rng.normal(0.0, 8.0, size=n)).astype(np.float64)
    d_vals = rng.integers(0, 15, size=n, dtype=np.int32)
    s_vals = [f"u8_str_{(i * 31) % 503:03d}" for i in range(n)]

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.execute("CREATE TABLE t_a8 (k BIGINT, vi BIGINT, vf DOUBLE, dv INTEGER, sv VARCHAR)")
        con.execute(
            "INSERT INTO t_a8 SELECT * FROM (SELECT unnest(?::BIGINT[]), unnest(?::BIGINT[]), unnest(?::DOUBLE[]), unnest(?::INTEGER[]), unnest(?::VARCHAR[]))",
            [keys.tolist(), vals_i.tolist(), vals_f.tolist(), d_vals.tolist(), s_vals],
        )
        full_oracle = {
            r[0]: r[1:]
            for r in con.execute(
                "SELECT k, COUNT(*), SUM(vi), AVG(vf), MIN(sv), VAR_SAMP(vf), COUNT(DISTINCT dv) FROM t_a8 GROUP BY k"
            ).fetchall()
        }

        with AllocPool(gpu) as pool:
            c_k = pool.upload_fixed_col(keys, TENZZA_DTYPE_I64)
            c_vi = pool.upload_fixed_col(vals_i, TENZZA_DTYPE_I64)
            c_vf = pool.upload_fixed_col(vals_f, TENZZA_DTYPE_F64)
            c_dv = pool.upload_fixed_col(d_vals, TENZZA_DTYPE_I32)
            c_sv = pool.upload_varchar_col(s_vals)

            limit_k = 25
            offset_m = 5
            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=4),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=3),
            ]
            out_a = [
                pool.alloc_out_col(limit_k, TENZZA_DTYPE_I64),
                pool.alloc_out_col(limit_k, TENZZA_DTYPE_I128),
                pool.alloc_out_col(limit_k, TENZZA_DTYPE_F64),
                pool.alloc_out_col(limit_k, TENZZA_DTYPE_VARCHAR, varchar_cap_bytes=limit_k * 32),
                pool.alloc_out_col(limit_k, TENZZA_DTYPE_F64),
                pool.alloc_out_col(limit_k, TENZZA_DTYPE_I64),
            ]
            rc, res, rk, ra = run_eval(
                gpu, [c_k, c_vi, c_vf, c_dv, c_sv], n,
                [TenzzaAggKeySpec(col_idx=0)], aggs, [pool.alloc_out_col(limit_k, TENZZA_DTYPE_I64)], out_a,
                limit_k, variant_hint=TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT,
                has_limit=1, limit_k=limit_k, offset_m=offset_m,
            )
            assert rc == TENZZA_AGG_OK
            assert res.executed_variant == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT
            assert res.out_num_groups == limit_k
            got = collect_rows(gpu, rk, ra, limit_k)
            seen_keys: set[int] = set()
            for row in got:
                k_val = row[0]
                assert k_val not in seen_keys, f"duplicate group key {k_val}"
                seen_keys.add(k_val)
                assert k_val in full_oracle, f"unexpected key {k_val}"
                for a_idx, (gv, ev) in enumerate(zip(row[1:], full_oracle[k_val])):
                    assert_val_close(gv, ev, label=f"a8 key={k_val} agg[{a_idx}]", rtol=1e-5, atol=1e-5)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 10. AUTO Cost-Based Variant Selector Verification
# ---------------------------------------------------------------------------


def test_auto_variant_selection(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1011)
    n = 8192
    keys_low = rng.integers(0, 16, size=n, dtype=np.int32)
    vals = rng.integers(1, 50, size=n, dtype=np.int64)
    with AllocPool(gpu) as pool:
        c_k = pool.upload_fixed_col(keys_low, TENZZA_DTYPE_I32)
        c_v = pool.upload_fixed_col(vals, TENZZA_DTYPE_I64)

        # AUTO ungrouped -> A0
        rc, res, _, _ = run_eval(
            gpu, [c_v], n, [], [TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR)],
            None, [pool.alloc_out_col(1, TENZZA_DTYPE_I64)], 1, variant_hint=TENZZA_AGG_VARIANT_AUTO,
        )
        assert rc == TENZZA_AGG_OK and res.executed_variant == TENZZA_AGG_VARIANT_A0_TREE_RLE

        # AUTO low-NDV int -> A1
        rc, res, _, _ = run_eval(
            gpu, [c_k, c_v], n, [TenzzaAggKeySpec(col_idx=0)], [TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR)],
            [pool.alloc_out_col(32, TENZZA_DTYPE_I32)], [pool.alloc_out_col(32, TENZZA_DTYPE_I64)], 32,
            variant_hint=TENZZA_AGG_VARIANT_AUTO, ndv_hint=16,
        )
        assert rc == TENZZA_AGG_OK and res.executed_variant == TENZZA_AGG_VARIANT_A1_SMEM_DIRECT

        # AUTO ordered LIMIT -> A7
        rc, res, _, _ = run_eval(
            gpu, [c_k, c_v], n, [TenzzaAggKeySpec(col_idx=0)], [TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR)],
            [pool.alloc_out_col(5, TENZZA_DTYPE_I32)], [pool.alloc_out_col(5, TENZZA_DTYPE_I64)], 5,
            variant_hint=TENZZA_AGG_VARIANT_AUTO, order_by_agg_idx=0, order_desc=1, has_limit=1, limit_k=5,
        )
        assert rc == TENZZA_AGG_OK and res.executed_variant == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK

        # AUTO unordered LIMIT -> A8
        rc, res, _, _ = run_eval(
            gpu, [c_k, c_v], n, [TenzzaAggKeySpec(col_idx=0)], [TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR)],
            [pool.alloc_out_col(5, TENZZA_DTYPE_I32)], [pool.alloc_out_col(5, TENZZA_DTYPE_I64)], 5,
            variant_hint=TENZZA_AGG_VARIANT_AUTO, has_limit=1, limit_k=5,
        )
        assert rc == TENZZA_AGG_OK and res.executed_variant == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT
