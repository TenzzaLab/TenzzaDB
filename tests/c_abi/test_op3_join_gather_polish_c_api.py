# SPDX-License-Identifier: Apache-2.0
"""OP3 C ABI correctness & sanitizer test suite covering:
  1. Opt-in inline-key SMEM J1 (open-addr & dir_bkt), J2, and J3 (mode 1 <=32b & mode 2 64b)
     across sentinel & edge values: 0, -1, INT32_MIN/MAX, UINT32_MAX, INT64_MIN/MAX,
     UINT64_MAX, -0.0/+0.0, NaN (distinct bit patterns), +/-Inf, NULLs, duplicates.
  2. Vectorized 128-bit uint4 fast-pairs probe (flat non-null i32/u32/i64/u64, 1:1 int4 store
     and multi-match tiles) + 2-barrier ROCm-portable warp-shuffle block scan.
  3. L2-resident J3 super-tiled probe with 4-match register buffering (<=4 and >4 overflow),
     residual predicates, and single-eval Bloom bitmask pushdown.
  4. Single-pass J4/J6 probe (BUFFER_TOO_SMALL overflow retry, DECIMAL128 residual,
     direct BITMASK_OUT for SEMI/ANTI, SINGLE multi-match, RIGHT/FULL unmatched build).
  5. Contiguous sorted-key + single-stream ArenaPool J7 range join & J8 ASOF join across
     all sentinel/edge key values.
  6. Null-free fast gather across all fixed widths (I8..I128), aligned & unaligned pointers,
     edge lengths (0..4099), OOB error, and nullable fallback.
  7. Exact INVALID_ARG vs DEVICE_ALLOC fail-closed checks.
"""

from __future__ import annotations

import ctypes
import math
import struct

import numpy as np
import pytest

from tests.c_abi.join_c_api_helpers import (
    I128_NP_DTYPE,
    TENZZA_DTYPE_BOOL,
    TENZZA_DTYPE_F32,
    TENZZA_DTYPE_F64,
    TENZZA_DTYPE_I8,
    TENZZA_DTYPE_I16,
    TENZZA_DTYPE_I32,
    TENZZA_DTYPE_I64,
    TENZZA_DTYPE_I128,
    TENZZA_DTYPE_U8,
    TENZZA_DTYPE_U16,
    TENZZA_DTYPE_U32,
    TENZZA_DTYPE_U64,
    TENZZA_EOP_COLUMN,
    TENZZA_EOP_LESS_THAN,
    TENZZA_JOIN_ANTI,
    TENZZA_JOIN_CMP_EQ,
    TENZZA_JOIN_CMP_LT,
    TENZZA_JOIN_ERR_BUFFER_TOO_SMALL,
    TENZZA_JOIN_ERR_INVALID_ARG,
    TENZZA_JOIN_FULL,
    TENZZA_JOIN_INNER,
    TENZZA_JOIN_LEFT,
    TENZZA_JOIN_MARK,
    TENZZA_JOIN_OK,
    TENZZA_JOIN_RIGHT,
    TENZZA_JOIN_SEMI,
    TENZZA_JOIN_SINGLE,
    TENZZA_JOIN_SINGLE_MULTI_MATCH,
    TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
    TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
    TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM,
    TENZZA_STORAGE_FIXED_COMP_REF,
    TENZZA_STORAGE_FLAT,
    AllocPool,
    GpuRuntime,
    TenzzaColumnView,
    TenzzaExprInstr,
    TenzzaJoinBloomFilterHandle,
    TenzzaJoinKeySpec,
    TenzzaJoinPlanDesc,
    TenzzaJoinResultDesc,
    TenzzaTableDesc,
    _pyints_to_i128_array,
    assert_tail_bits_zero,
    float64_from_bits,
    make_expr_program,
    make_fixed_col,
    make_gpu_runtime,
    make_table,
    pack_validity,
    unpack_validity,
)

TENZZA_JOIN_VARIANT_J6_SKEW_COOP = 6
TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE = 7
TENZZA_JOIN_VARIANT_J8_ASOF = 8

TENZZA_JOIN_CMP_LE = 2
TENZZA_JOIN_CMP_GT = 3
TENZZA_JOIN_CMP_GE = 4

TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT = 0x01
TENZZA_EXPR_PROG_FLAG_USES_INT128 = 0x01

TENZZA_PRIM_OK = 0
TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS = -6


class TenzzaAsofJoinPlanDesc(ctypes.Structure):
    _fields_ = [
        ("join_kind", ctypes.c_int32),
        ("num_equi_keys", ctypes.c_uint32),
        ("equi_keys_or_null", ctypes.POINTER(TenzzaJoinKeySpec)),
        ("build_asof_col_idx", ctypes.c_uint32),
        ("probe_asof_col_idx", ctypes.c_uint32),
        ("asof_cmp_op", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8 * 6),
    ]


@pytest.fixture(scope="module")
def gpu() -> GpuRuntime:
    rt = make_gpu_runtime()
    eng = rt.engine
    eng.tenzza_join_spec_eval.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaJoinPlanDesc),
        ctypes.POINTER(TenzzaJoinResultDesc),
        ctypes.c_int32,
    ]
    eng.tenzza_join_spec_eval.restype = ctypes.c_int32

    eng.tenzza_join_range_sort_merge.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaJoinPlanDesc),
        ctypes.POINTER(TenzzaJoinResultDesc),
        ctypes.c_int32,
    ]
    eng.tenzza_join_range_sort_merge.restype = ctypes.c_int32

    eng.tenzza_join_asof_eval.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaAsofJoinPlanDesc),
        ctypes.POINTER(TenzzaJoinResultDesc),
        ctypes.c_int32,
    ]
    eng.tenzza_join_asof_eval.restype = ctypes.c_int32

    eng.tenzza_join_bloom_build.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaJoinKeySpec),
        ctypes.c_uint32,
        ctypes.POINTER(TenzzaJoinBloomFilterHandle),
        ctypes.c_int32,
    ]
    eng.tenzza_join_bloom_build.restype = ctypes.c_int32

    eng.tenzza_join_bloom_destroy.argtypes = [ctypes.POINTER(TenzzaJoinBloomFilterHandle)]
    eng.tenzza_join_bloom_destroy.restype = ctypes.c_int32

    eng.tenzza_prim_gather.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    eng.tenzza_prim_gather.restype = ctypes.c_int32
    eng.tenzza_storage_column_store_api.argtypes = []
    eng.tenzza_storage_column_store_api.restype = ctypes.c_void_p
    return rt


class TenzzaColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class TenzzaFixedCompSegInput(ctypes.Structure):
    _fields_ = [
        ("row_start", ctypes.c_uint64),
        ("row_count", ctypes.c_uint32),
        ("encoding", ctypes.c_int32),
        ("src_width", ctypes.c_uint8),
        ("is_signed", ctypes.c_uint8),
        ("seg_has_null", ctypes.c_uint8),
        ("valid_kind", ctypes.c_uint8),
        ("const_val", ctypes.c_int64),
        ("min_val", ctypes.c_int64),
        ("max_val", ctypes.c_int64),
        ("has_minmax", ctypes.c_int32),
        ("entry_count", ctypes.c_uint32),
        ("aux_off", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("payload_ptr", ctypes.c_void_p),
        ("valid_bytes", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("valid_bits_ptr", ctypes.c_void_p),
    ]


TENZZA_VALID_ALL_VALID = 0
TENZZA_VALID_BITMASK = 2
TENZZA_FIXED_SEG_CONST_VAL = 0
TENZZA_FIXED_SEG_UNCOMPRESSED = 4


def _float32_from_bits(bits: int) -> np.float32:
    return np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]


def _canon_key_py(val: object, dtype: int) -> object:
    if dtype in (TENZZA_DTYPE_F32, TENZZA_DTYPE_F64):
        f = float(val)
        if math.isnan(f):
            return ("nan",)
        if f == 0.0:
            return ("num", 0.0)
        return ("num", f)
    return int(val)


def _ref_equi_pairs(
    b_arr: np.ndarray,
    p_arr: np.ndarray,
    dtype: int,
    join_kind: int,
    b_valid: np.ndarray | None = None,
    p_valid: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    bmap: dict[object, list[int]] = {}
    for bi in range(len(b_arr)):
        if b_valid is not None and not bool(b_valid[bi]):
            continue
        bmap.setdefault(_canon_key_py(b_arr[bi], dtype), []).append(bi)

    pairs: list[tuple[int, int]] = []
    bmatched = np.zeros(len(b_arr), dtype=np.bool_)
    for pi in range(len(p_arr)):
        if p_valid is not None and not bool(p_valid[pi]):
            matches: list[int] = []
        else:
            matches = bmap.get(_canon_key_py(p_arr[pi], dtype), [])
        for bi in matches:
            bmatched[bi] = True
        if join_kind in (TENZZA_JOIN_INNER, TENZZA_JOIN_RIGHT):
            for bi in matches:
                pairs.append((pi, bi))
        elif join_kind in (TENZZA_JOIN_LEFT, TENZZA_JOIN_FULL):
            if matches:
                for bi in matches:
                    pairs.append((pi, bi))
            else:
                pairs.append((pi, -1))
        elif join_kind == TENZZA_JOIN_SEMI:
            if matches:
                pairs.append((pi, matches[0]))
        elif join_kind == TENZZA_JOIN_ANTI:
            if not matches:
                pairs.append((pi, -1))
    if join_kind in (TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL):
        for bi in range(len(b_arr)):
            if not bool(bmatched[bi]):
                pairs.append((-1, bi))
    return sorted(pairs)


def _run_core_pairs(
    gpu: GpuRuntime,
    pool: AllocPool,
    b_cols: list[TenzzaColumnView],
    b_rows: int,
    p_cols: list[TenzzaColumnView],
    p_rows: int,
    join_kind: int,
    variant: int,
    cap: int,
    res_prog=None,
    bloom_ptr=None,
    plan_flags: int = 0,
) -> tuple[int, list[tuple[int, int]], TenzzaJoinResultDesc]:
    bt, _bk = make_table(b_cols, b_rows)
    pt, _pk = make_table(p_cols, p_rows)
    ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))
    plan = TenzzaJoinPlanDesc(
        join_kind=join_kind,
        variant_hint=variant,
        num_keys=1,
        keys=ks,
        residual_expr_or_null=ctypes.pointer(res_prog) if res_prog is not None else None,
        bloom_pushdown_or_null=bloom_ptr,
        plan_flags=plan_flags,
    )
    d_po = pool.alloc(max(1, cap) * 4)
    d_bo = pool.alloc(max(1, cap) * 4)
    res = TenzzaJoinResultDesc(
        capacity_pairs=cap,
        d_probe_row_ids_out=d_po,
        d_build_row_ids_out=d_bo,
    )
    rc = gpu.engine.tenzza_join_core_eval(
        ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
    )
    if rc != TENZZA_JOIN_OK:
        return rc, [], res
    n = int(res.out_match_count)
    po = gpu.download(d_po, n, np.int32)
    bo = gpu.download(d_bo, n, np.int32)
    return rc, sorted((int(po[i]), int(bo[i])) for i in range(n)), res


# ---------------------------------------------------------------------------
# 1. Opt-In Inline-Key J1 (Open-Addr & Dir-Bkt), J2, and J3 Edge/Sentinel Keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,b_arr,p_arr",
    [
        (
            TENZZA_DTYPE_I32,
            np.array([0, 0, -1, 1, -(2**31), 2**31 - 1, 0, 42, 42, 42, 42, 42], dtype=np.int32),
            np.array([0, -(2**31), 2**31 - 1, -1, 99, 42, 0, 1], dtype=np.int32),
        ),
        (
            TENZZA_DTYPE_U32,
            np.array([0, 0, 1, 0xFFFFFFFF, 0x80000000, 7, 7], dtype=np.uint32),
            np.array([0, 0xFFFFFFFF, 0x80000000, 2, 7, 0], dtype=np.uint32),
        ),
        (
            TENZZA_DTYPE_I64,
            np.array(
                [0, 0, 0, -1, 1, -(2**63), 2**63 - 1, 123, 123, 123, 123, 123],
                dtype=np.int64,
            ),
            np.array([0, -(2**63), 2**63 - 1, -1, 777, 123, 0, 1], dtype=np.int64),
        ),
        (
            TENZZA_DTYPE_U64,
            np.array([0, 0, 1, 0xFFFFFFFFFFFFFFFF, 0x8000000000000000, 5], dtype=np.uint64),
            np.array([0, 0xFFFFFFFFFFFFFFFF, 0x8000000000000000, 999, 0, 5], dtype=np.uint64),
        ),
        (
            TENZZA_DTYPE_F32,
            np.array(
                [
                    np.float32(0.0),
                    np.float32(-0.0),
                    _float32_from_bits(0x7FC00001),
                    _float32_from_bits(0xFFC00002),
                    np.float32(np.inf),
                    np.float32(-np.inf),
                    np.float32(1.5),
                ],
                dtype=np.float32,
            ),
            np.array(
                [
                    np.float32(-0.0),
                    np.float32(0.0),
                    _float32_from_bits(0x7FC00000),
                    np.float32(np.inf),
                    np.float32(-np.inf),
                    np.float32(2.5),
                    np.float32(1.5),
                ],
                dtype=np.float32,
            ),
        ),
        (
            TENZZA_DTYPE_F64,
            np.array(
                [
                    np.float64(0.0),
                    np.float64(-0.0),
                    float64_from_bits(0x7FF8000000000001),
                    float64_from_bits(0xFFF8000000000002),
                    np.float64(np.inf),
                    np.float64(-np.inf),
                    np.float64(-3.25),
                ],
                dtype=np.float64,
            ),
            np.array(
                [
                    np.float64(-0.0),
                    np.float64(0.0),
                    float64_from_bits(0x7FF8000000000000),
                    np.float64(np.inf),
                    np.float64(-np.inf),
                    np.float64(9.0),
                    np.float64(-3.25),
                ],
                dtype=np.float64,
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "variant",
    [
        TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
        TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_inline_key_j1_j2_j3_sentinel_and_edge_keys(
    gpu: GpuRuntime, dtype: int, b_arr: np.ndarray, p_arr: np.ndarray, variant: int
) -> None:
    with AllocPool(gpu) as pool:
        b_col = make_fixed_col(pool, b_arr, dtype)
        p_col = make_fixed_col(pool, p_arr, dtype)
        for jk in (
            TENZZA_JOIN_INNER,
            TENZZA_JOIN_LEFT,
            TENZZA_JOIN_RIGHT,
            TENZZA_JOIN_FULL,
            TENZZA_JOIN_SEMI,
            TENZZA_JOIN_ANTI,
        ):
            rc, actual, res = _run_core_pairs(
                gpu, pool, [b_col], len(b_arr), [p_col], len(p_arr), jk, variant, 256
            )
            assert rc == TENZZA_JOIN_OK
            assert int(res.executed_variant) == variant
            expected = _ref_equi_pairs(b_arr, p_arr, dtype, jk)
            if jk == TENZZA_JOIN_SEMI:
                assert sorted(p for p, _ in actual) == sorted(p for p, _ in expected)
            else:
                assert actual == expected

        # Direct BITMASK_OUT for SEMI and ANTI (incl. dedup zero side-slot!)
        for jk in (TENZZA_JOIN_SEMI, TENZZA_JOIN_ANTI):
            bt, _bk = make_table([b_col], len(b_arr))
            pt, _pk = make_table([p_col], len(p_arr))
            ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))
            nwords = (len(p_arr) + 63) // 64
            d_bm = pool.alloc(max(1, nwords) * 8)
            plan = TenzzaJoinPlanDesc(
                join_kind=jk,
                variant_hint=variant,
                num_keys=1,
                keys=ks,
                plan_flags=TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT,
            )
            res = TenzzaJoinResultDesc(d_mark_valid_bits_out=d_bm)
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            words = gpu.download(d_bm, nwords, np.uint64)
            assert_tail_bits_zero(words, len(p_arr))
            bits = unpack_validity(words, len(p_arr))
            expected_p = {p for p, _ in _ref_equi_pairs(b_arr, p_arr, dtype, jk)}
            assert {i for i in range(len(p_arr)) if bool(bits[i])} == expected_p
            assert int(res.out_match_count) == len(expected_p)


def test_inline_key_j1_dir_bkt_and_vectorized_uint4_fast_pairs(gpu: GpuRuntime) -> None:
    # Build 1500 rows (> kJ1OpenAddrMaxRows=1024, <= kJ1MaxBuildRows=4096) to exercise J1 dir_bkt,
    # and probe 4103 rows (> 2 full 2048-row super-tiles + tail) to exercise uint4 loads & int4 stores.
    rng = np.random.default_rng(12345)
    for dtype, np_dt in (
        (TENZZA_DTYPE_I32, np.int32),
        (TENZZA_DTYPE_U32, np.uint32),
        (TENZZA_DTYPE_I64, np.int64),
        (TENZZA_DTYPE_U64, np.uint64),
    ):
        b_unique = np.arange(1500, dtype=np_dt)
        b_unique[0] = np_dt(0)
        if np_dt == np.int64:
            b_unique[1] = np.int64(-(2**63))
            b_unique[2] = np.int64(2**63 - 1)
        elif np_dt == np.uint64:
            b_unique[1] = np.uint64(0xFFFFFFFFFFFFFFFF)
        elif np_dt == np.int32:
            b_unique[1] = np.int32(-(2**31))
            b_unique[2] = np.int32(2**31 - 1)
        else:
            b_unique[1] = np.uint32(0xFFFFFFFF)

        # 1:1 dense probe -> hits int4 coalesced store path for i32/u32 and uint4 load path for i64/u64.
        p_idx = rng.integers(0, len(b_unique), size=4103)
        p_dense = b_unique[p_idx].copy()
        # Sparse + duplicate build probe
        p_sparse = p_dense.copy()
        p_sparse[::5] = np_dt(999999)

        with AllocPool(gpu) as pool:
            b_col = make_fixed_col(pool, b_unique, dtype)
            p_dcol = make_fixed_col(pool, p_dense, dtype)
            p_scol = make_fixed_col(pool, p_sparse, dtype)
            for variant in (
                TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
                TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
            ):
                rc, actual, _ = _run_core_pairs(
                    gpu, pool, [b_col], len(b_unique), [p_dcol], len(p_dense),
                    TENZZA_JOIN_INNER, variant, len(p_dense) * 2
                )
                assert rc == TENZZA_JOIN_OK
                assert actual == _ref_equi_pairs(b_unique, p_dense, dtype, TENZZA_JOIN_INNER)

                rc, actual_l, _ = _run_core_pairs(
                    gpu, pool, [b_col], len(b_unique), [p_scol], len(p_sparse),
                    TENZZA_JOIN_LEFT, variant, len(p_sparse) * 2
                )
                assert rc == TENZZA_JOIN_OK
                assert actual_l == _ref_equi_pairs(b_unique, p_sparse, dtype, TENZZA_JOIN_LEFT)


# ---------------------------------------------------------------------------
# 2. J3 Inline-Key Super-Tile, 4-Match Register Buffer (>4 Overflow) & Bloom
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,np_dt", [(TENZZA_DTYPE_I32, np.int32), (TENZZA_DTYPE_I64, np.int64)])
def test_j3_inline_key_regbuf_overflow_residual_and_bloom(
    gpu: GpuRuntime, dtype: int, np_dt
) -> None:
    # Build keys with multiplicities 1, 2, 3, 4, 5, 11, and 48 (covering <=4 regbuf,
    # 5..32 hit_mask fast path, and >32 chain tail fallback), including sentinel key 0 and INT_MIN/MAX.
    b_keys_list: list[int] = []
    b_vals_list: list[int] = []
    sentinel_keys = [0, -1, 1, 10, 20, 30, 40]
    if np_dt == np.int64:
        sentinel_keys.extend([-(2**63), 2**63 - 1])
    else:
        sentinel_keys.extend([-(2**31), 2**31 - 1])
    mults = [1, 2, 3, 4, 5, 11, 48, 2, 4]
    for k, m in zip(sentinel_keys, mults):
        for j in range(m):
            b_keys_list.append(k)
            b_vals_list.append((j % 11) * 10)
    # Add 600 unique filler keys
    for k in range(100, 700):
        b_keys_list.append(k)
        b_vals_list.append(5)

    b_k = np.array(b_keys_list, dtype=np_dt)
    b_v = np.array(b_vals_list, dtype=np.int64)
    p_keys_list = sentinel_keys * 20 + list(range(100, 400)) + [500000 + i for i in range(400)]
    p_k = np.array(p_keys_list, dtype=np_dt)
    p_v = np.array([(i % 7) * 15 for i in range(len(p_k))], dtype=np.int64)

    # Residual predicate: b.v < p.v (col[1] < col[3])
    res_prog = make_expr_program(
        [
            TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=1, result_type=TENZZA_DTYPE_I64),
            TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TENZZA_DTYPE_I64),
            TenzzaExprInstr(
                opcode=TENZZA_EOP_LESS_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_BOOL
            ),
        ],
        output_reg=2,
        output_dtype=TENZZA_DTYPE_BOOL,
        num_inputs=4,
    )

    with AllocPool(gpu) as pool:
        bk_c = make_fixed_col(pool, b_k, dtype)
        bv_c = make_fixed_col(pool, b_v, TENZZA_DTYPE_I64)
        pk_c = make_fixed_col(pool, p_k, dtype)
        pv_c = make_fixed_col(pool, p_v, TENZZA_DTYPE_I64)

        # Build device Bloom filter via C ABI so J3 hits single-eval d_bloom_pass_bits!
        bt_b, _bkeep = make_table([bk_c], len(b_k))
        ks_b = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))
        bloom = TenzzaJoinBloomFilterHandle()
        assert (
            gpu.engine.tenzza_join_bloom_build(ctypes.byref(bt_b), ks_b, 1, ctypes.byref(bloom), 0)
            == TENZZA_JOIN_OK
        )
        try:
            # 1) Pure equi J3 with Bloom pushdown (exercises d_bloom_pass_bits + regbuf <=4 and >4)
            rc, actual, res = _run_core_pairs(
                gpu, pool, [bk_c], len(b_k), [pk_c], len(p_k),
                TENZZA_JOIN_INNER, TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
                16384, bloom_ptr=ctypes.pointer(bloom),
            )
            assert rc == TENZZA_JOIN_OK
            assert int(res.bloom_pruned_rows) > 0
            assert actual == _ref_equi_pairs(b_k, p_k, dtype, TENZZA_JOIN_INNER)

            # 2) J3 with residual predicate (verifies single evaluation & exact 1:N match set)
            rc, actual_res, _ = _run_core_pairs(
                gpu, pool, [bk_c, bv_c], len(b_k), [pk_c, pv_c], len(p_k),
                TENZZA_JOIN_INNER, TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
                16384, res_prog=res_prog, bloom_ptr=ctypes.pointer(bloom),
            )
            assert rc == TENZZA_JOIN_OK
            bmap: dict[int, list[int]] = {}
            for bi, kv in enumerate(b_k):
                bmap.setdefault(int(kv), []).append(bi)
            expected_res = sorted(
                (pi, bi)
                for pi, kv in enumerate(p_k)
                for bi in bmap.get(int(kv), [])
                if int(b_v[bi]) < int(p_v[pi])
            )
            assert actual_res == expected_res
        finally:
            gpu.engine.tenzza_join_bloom_destroy(ctypes.byref(bloom))


# ---------------------------------------------------------------------------
# 3. Single-Pass J6/J4 Probe: Overflow Retry, DECIMAL128 Residual, BITMASK_OUT
# ---------------------------------------------------------------------------


def test_j6_single_pass_overflow_retry_decimal128_and_bitmask(gpu: GpuRuntime) -> None:
    # Build table with:
    #   - heavy skewed key 7 (80 build rows -> triggers kCoopSkew with threshold=4)
    #   - medium keys 0, -1, 100 (1, 5, 3 build rows -> exercises light <=4 and >4 inline append)
    #   - unmatched build key 999
    b_k_list = [7] * 80 + [0] + [-1] * 5 + [100] * 3 + [999]
    b_dec_list = [i * 1000000000000000000 for i in range(len(b_k_list))]
    p_k_list = [7, 0, -1, 100, 7, 404, -1, 7]
    p_dec_list = [40 * 1000000000000000000, 10**18, 3 * 10**18, 86 * 10**18, 10 * 10**18, 0, 10**22, 10**22]

    b_k = np.array(b_k_list, dtype=np.int64)
    p_k = np.array(p_k_list, dtype=np.int64)
    b_dec = _pyints_to_i128_array(b_dec_list)
    p_dec = _pyints_to_i128_array(p_dec_list)

    # DECIMAL128 residual: b.dec < p.dec (col[1] < col[3])
    res_prog = make_expr_program(
        [
            TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=1, result_type=TENZZA_DTYPE_I128),
            TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TENZZA_DTYPE_I128),
            TenzzaExprInstr(
                opcode=TENZZA_EOP_LESS_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_BOOL
            ),
        ],
        output_reg=2,
        output_dtype=TENZZA_DTYPE_BOOL,
        num_inputs=4,
    )
    res_prog.flags = TENZZA_EXPR_PROG_FLAG_USES_INT128

    def _ref_spec(jk: int) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        bmatched = np.zeros(len(b_k), dtype=np.bool_)
        for pi in range(len(p_k)):
            ms = [
                bi
                for bi in range(len(b_k))
                if int(b_k[bi]) == int(p_k[pi]) and b_dec_list[bi] < p_dec_list[pi]
            ]
            for bi in ms:
                bmatched[bi] = True
            if jk in (TENZZA_JOIN_INNER, TENZZA_JOIN_RIGHT):
                pairs.extend((pi, bi) for bi in ms)
            elif jk in (TENZZA_JOIN_LEFT, TENZZA_JOIN_FULL):
                pairs.extend([(pi, bi) for bi in ms] if ms else [(pi, -1)])
            elif jk == TENZZA_JOIN_SEMI and ms:
                pairs.append((pi, ms[0]))
            elif jk == TENZZA_JOIN_ANTI and not ms:
                pairs.append((pi, -1))
        if jk in (TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL):
            for bi in range(len(b_k)):
                if not bool(bmatched[bi]):
                    pairs.append((-1, bi))
        return sorted(pairs)

    with AllocPool(gpu) as pool:
        bt, _bk = make_table(
            [make_fixed_col(pool, b_k, TENZZA_DTYPE_I64), make_fixed_col(pool, b_dec, TENZZA_DTYPE_I128)],
            len(b_k),
        )
        pt, _pk = make_table(
            [make_fixed_col(pool, p_k, TENZZA_DTYPE_I64), make_fixed_col(pool, p_dec, TENZZA_DTYPE_I128)],
            len(p_k),
        )
        ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))

        # 1) INNER with BUFFER_TOO_SMALL retry on single-pass J6
        plan = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_INNER,
            variant_hint=TENZZA_JOIN_VARIANT_J6_SKEW_COOP,
            num_keys=1,
            skew_chain_threshold=4,
            keys=ks,
            residual_expr_or_null=ctypes.pointer(res_prog),
        )
        d_po_small = pool.alloc(5 * 4)
        d_bo_small = pool.alloc(5 * 4)
        res_small = TenzzaJoinResultDesc(
            capacity_pairs=5, d_probe_row_ids_out=d_po_small, d_build_row_ids_out=d_bo_small
        )
        rc = gpu.engine.tenzza_join_spec_eval(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res_small), 0
        )
        assert rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL
        need = int(res_small.out_match_count)
        expected_inner = _ref_spec(TENZZA_JOIN_INNER)
        assert need == len(expected_inner)

        d_po = pool.alloc(need * 4)
        d_bo = pool.alloc(need * 4)
        res_ok = TenzzaJoinResultDesc(
            capacity_pairs=need, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
        )
        rc = gpu.engine.tenzza_join_spec_eval(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res_ok), 0
        )
        assert rc == TENZZA_JOIN_OK
        po = gpu.download(d_po, need, np.int32)
        bo = gpu.download(d_bo, need, np.int32)
        assert sorted((int(po[i]), int(bo[i])) for i in range(need)) == expected_inner

        # 2) LEFT, RIGHT, FULL, SEMI, ANTI on J6 single-pass
        for jk in (TENZZA_JOIN_LEFT, TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL, TENZZA_JOIN_SEMI, TENZZA_JOIN_ANTI):
            exp = _ref_spec(jk)
            cap = max(16, len(exp) + 16)
            dp = pool.alloc(cap * 4)
            db = pool.alloc(cap * 4)
            p2 = TenzzaJoinPlanDesc(
                join_kind=jk,
                variant_hint=TENZZA_JOIN_VARIANT_J6_SKEW_COOP,
                num_keys=1,
                skew_chain_threshold=4,
                keys=ks,
                residual_expr_or_null=ctypes.pointer(res_prog),
            )
            r2 = TenzzaJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=dp, d_build_row_ids_out=db)
            rc = gpu.engine.tenzza_join_spec_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(p2), ctypes.byref(r2), 0
            )
            assert rc == TENZZA_JOIN_OK
            n = int(r2.out_match_count)
            po2 = gpu.download(dp, n, np.int32)
            bo2 = gpu.download(db, n, np.int32)
            got = sorted((int(po2[i]), int(bo2[i])) for i in range(n))
            if jk == TENZZA_JOIN_SEMI:
                assert sorted(x[0] for x in got) == sorted(x[0] for x in exp)
            else:
                assert got == exp

        # 3) Direct BITMASK_OUT on J6 & J4 for SEMI & ANTI
        for var in (TENZZA_JOIN_VARIANT_J6_SKEW_COOP, TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM):
            for jk in (TENZZA_JOIN_SEMI, TENZZA_JOIN_ANTI):
                nwords = (len(p_k) + 63) // 64
                d_bm = pool.alloc(nwords * 8)
                p3 = TenzzaJoinPlanDesc(
                    join_kind=jk,
                    variant_hint=var,
                    num_keys=1,
                    skew_chain_threshold=4,
                    keys=ks,
                    residual_expr_or_null=ctypes.pointer(res_prog),
                    plan_flags=TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT,
                )
                r3 = TenzzaJoinResultDesc(d_mark_valid_bits_out=d_bm)
                rc = gpu.engine.tenzza_join_spec_eval(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(p3), ctypes.byref(r3), 0
                )
                assert rc == TENZZA_JOIN_OK
                words = gpu.download(d_bm, nwords, np.uint64)
                assert_tail_bits_zero(words, len(p_k))
                bits = unpack_validity(words, len(p_k))
                exp_p = {x[0] for x in _ref_spec(jk)}
                assert {i for i in range(len(p_k)) if bool(bits[i])} == exp_p
                assert int(r3.out_match_count) == len(exp_p)

        # 4) SINGLE join returns TENZZA_JOIN_SINGLE_MULTI_MATCH on skewed key
        p_s = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_SINGLE,
            variant_hint=TENZZA_JOIN_VARIANT_J6_SKEW_COOP,
            num_keys=1,
            skew_chain_threshold=4,
            keys=ks,
            residual_expr_or_null=ctypes.pointer(res_prog),
        )
        r_s = TenzzaJoinResultDesc(
            capacity_pairs=len(p_k), d_probe_row_ids_out=pool.alloc(len(p_k) * 4),
            d_build_row_ids_out=pool.alloc(len(p_k) * 4),
        )
        rc = gpu.engine.tenzza_join_spec_eval(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(p_s), ctypes.byref(r_s), 0
        )
        assert rc == TENZZA_JOIN_SINGLE_MULTI_MATCH


# ---------------------------------------------------------------------------
# 4. Contiguous Sorted-Key + ArenaPool J7 Range & J8 ASOF Edge Keys
# ---------------------------------------------------------------------------


def test_j7_range_and_j8_asof_contiguous_arena_edge_keys(gpu: GpuRuntime) -> None:
    # Equi key: I64 with 0, INT64_MIN, INT64_MAX; Range key: F64 with -0.0/+0.0, NaN, +/-Inf.
    b_eq = np.array([0, 0, 0, -(2**63), -(2**63), 2**63 - 1, 2**63 - 1], dtype=np.int64)
    b_rk = np.array(
        [
            np.float64(-np.inf),
            np.float64(-0.0),
            float64_from_bits(0x7FF8000000000001),
            np.float64(-10.0),
            np.float64(10.0),
            np.float64(0.0),
            np.float64(np.inf),
        ],
        dtype=np.float64,
    )
    p_eq = np.array([0, 0, -(2**63), 2**63 - 1, 42], dtype=np.int64)
    p_lo = np.array(
        [
            np.float64(0.0),
            float64_from_bits(0x7FF8000000000000),
            np.float64(5.0),
            np.float64(0.0),
            np.float64(1.0),
        ],
        dtype=np.float64,
    )

    def _f64_order(x: float) -> tuple[int, float]:
        if math.isnan(x):
            return (2, 0.0)
        return (1, 0.0 if x == 0.0 else x)

    with AllocPool(gpu) as pool:
        bt, _bk = make_table(
            [make_fixed_col(pool, b_eq, TENZZA_DTYPE_I64), make_fixed_col(pool, b_rk, TENZZA_DTYPE_F64)],
            len(b_eq),
        )
        pt, _pk = make_table(
            [make_fixed_col(pool, p_eq, TENZZA_DTYPE_I64), make_fixed_col(pool, p_lo, TENZZA_DTYPE_F64)],
            len(p_eq),
        )

        # J7: p.eq == b.eq AND p.lo <= b.rk (probe <= build)
        ks = (TenzzaJoinKeySpec * 2)(
            TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TENZZA_JOIN_CMP_EQ),
            TenzzaJoinKeySpec(build_col_idx=1, probe_col_idx=1, cmp_op=TENZZA_JOIN_CMP_LE),
        )
        for jk in (TENZZA_JOIN_INNER, TENZZA_JOIN_LEFT, TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL, TENZZA_JOIN_SEMI, TENZZA_JOIN_ANTI):
            plan = TenzzaJoinPlanDesc(
                join_kind=jk,
                variant_hint=TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE,
                num_keys=2,
                keys=ks,
            )
            dp = pool.alloc(64 * 4)
            db = pool.alloc(64 * 4)
            res = TenzzaJoinResultDesc(capacity_pairs=64, d_probe_row_ids_out=dp, d_build_row_ids_out=db)
            rc = gpu.engine.tenzza_join_range_sort_merge(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            assert int(res.executed_variant) == TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE
            n = int(res.out_match_count)
            po = gpu.download(dp, n, np.int32)
            bo = gpu.download(db, n, np.int32)
            got = sorted((int(po[i]), int(bo[i])) for i in range(n))

            exp: list[tuple[int, int]] = []
            bm = np.zeros(len(b_eq), dtype=np.bool_)
            for pi in range(len(p_eq)):
                ms = [
                    bi
                    for bi in range(len(b_eq))
                    if int(b_eq[bi]) == int(p_eq[pi])
                    and _f64_order(float(p_lo[pi])) <= _f64_order(float(b_rk[bi]))
                ]
                for bi in ms:
                    bm[bi] = True
                if jk in (TENZZA_JOIN_INNER, TENZZA_JOIN_RIGHT):
                    exp.extend((pi, bi) for bi in ms)
                elif jk in (TENZZA_JOIN_LEFT, TENZZA_JOIN_FULL):
                    exp.extend([(pi, bi) for bi in ms] if ms else [(pi, -1)])
                elif jk == TENZZA_JOIN_SEMI and ms:
                    exp.append((pi, ms[0]))
                elif jk == TENZZA_JOIN_ANTI and not ms:
                    exp.append((pi, -1))
            if jk in (TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL):
                for bi in range(len(b_eq)):
                    if not bool(bm[bi]):
                        exp.append((-1, bi))
            exp.sort()
            if jk == TENZZA_JOIN_SEMI:
                assert sorted(x[0] for x in got) == sorted(x[0] for x in exp)
            else:
                assert got == exp

        # J8 ASOF: p.eq == b.eq AND p.lo >= b.rk (closest build <= probe)
        eks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TENZZA_JOIN_CMP_EQ))
        for jk in (TENZZA_JOIN_INNER, TENZZA_JOIN_LEFT, TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL):
            aplan = TenzzaAsofJoinPlanDesc(
                join_kind=jk,
                num_equi_keys=1,
                equi_keys_or_null=eks,
                build_asof_col_idx=1,
                probe_asof_col_idx=1,
                asof_cmp_op=TENZZA_JOIN_CMP_GE,
            )
            dp = pool.alloc(64 * 4)
            db = pool.alloc(64 * 4)
            res = TenzzaJoinResultDesc(capacity_pairs=64, d_probe_row_ids_out=dp, d_build_row_ids_out=db)
            rc = gpu.engine.tenzza_join_asof_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(aplan), ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            assert int(res.executed_variant) == TENZZA_JOIN_VARIANT_J8_ASOF
            n = int(res.out_match_count)
            po = gpu.download(dp, n, np.int32)
            bo = gpu.download(db, n, np.int32)
            got = sorted((int(po[i]), int(bo[i])) for i in range(n))

            exp_a: list[tuple[int, int]] = []
            bm = np.zeros(len(b_eq), dtype=np.bool_)
            for pi in range(len(p_eq)):
                cands = [
                    (_f64_order(float(b_rk[bi])), bi)
                    for bi in range(len(b_eq))
                    if int(b_eq[bi]) == int(p_eq[pi])
                    and _f64_order(float(p_lo[pi])) >= _f64_order(float(b_rk[bi]))
                ]
                best = max(cands)[1] if cands else -1
                if best >= 0:
                    bm[best] = True
                if jk in (TENZZA_JOIN_INNER, TENZZA_JOIN_RIGHT):
                    if best >= 0:
                        exp_a.append((pi, best))
                else:
                    exp_a.append((pi, best))
            if jk in (TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL):
                for bi in range(len(b_eq)):
                    if not bool(bm[bi]):
                        exp_a.append((-1, bi))
            assert got == sorted(exp_a)


# ---------------------------------------------------------------------------
# 5. Null-Free Fast Gather (All Fixed Widths, Alignment, Lengths, OOB)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,np_dt",
    [
        (TENZZA_DTYPE_I8, np.int8),
        (TENZZA_DTYPE_I16, np.int16),
        (TENZZA_DTYPE_I32, np.int32),
        (TENZZA_DTYPE_I64, np.int64),
        (TENZZA_DTYPE_U8, np.uint8),
        (TENZZA_DTYPE_U16, np.uint16),
        (TENZZA_DTYPE_U32, np.uint32),
        (TENZZA_DTYPE_U64, np.uint64),
        (TENZZA_DTYPE_F32, np.float32),
        (TENZZA_DTYPE_F64, np.float64),
        (TENZZA_DTYPE_BOOL, np.uint8),
        (TENZZA_DTYPE_I128, I128_NP_DTYPE),
    ],
)
def test_null_free_fast_gather_all_fixed_widths(gpu: GpuRuntime, dtype: int, np_dt) -> None:
    rng = np.random.default_rng(777 + dtype)
    src_n = 257
    if dtype == TENZZA_DTYPE_I128:
        src_arr = _pyints_to_i128_array([(i - 100) * (10**25) + i for i in range(src_n)])
    elif dtype == TENZZA_DTYPE_BOOL:
        src_arr = (np.arange(src_n) & 1).astype(np.uint8)
    elif dtype in (TENZZA_DTYPE_F32, TENZZA_DTYPE_F64):
        src_arr = (np.arange(src_n, dtype=np_dt) - np_dt(50.5)) * np_dt(0.25)
    else:
        src_arr = np.arange(src_n, dtype=np_dt)

    with AllocPool(gpu) as pool:
        src_col = make_fixed_col(pool, src_arr, dtype, valid=None)
        assert src_col.d_valid_bits is None

        for out_n in (0, 1, 3, 4, 7, 16, 255, 256, 257, 1025):
            idx = rng.integers(0, src_n, size=out_n, dtype=np.int32)
            d_idx = pool.upload(idx) if out_n > 0 else 0
            elem_sz = int(np.dtype(np_dt).itemsize)
            d_dst = pool.alloc(max(1, out_n) * elem_sz)
            dst_col = TenzzaColumnView(
                d_data=ctypes.c_void_p(d_dst),
                d_valid_bits=None,
                row_count=out_n,
                dtype=dtype,
                storage_kind=TENZZA_STORAGE_FLAT,
            )
            rc = gpu.engine.tenzza_prim_gather(
                ctypes.byref(src_col),
                ctypes.c_void_p(d_idx) if d_idx else None,
                out_n,
                0,
                ctypes.byref(dst_col),
                0,
            )
            assert rc == TENZZA_PRIM_OK
            assert int(dst_col.row_count) == out_n
            assert int(dst_col.has_nulls) == 0
            if out_n > 0:
                got = gpu.download(d_dst, out_n, np_dt)
                np.testing.assert_array_equal(got, src_arr[idx])

        # Unaligned dst/idx sub-slice (offset by 1 element) -> safe scalar fallback, 0 memcheck errors
        idx_u = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70], dtype=np.int32)
        d_idx_u = pool.upload(idx_u)
        elem_sz = int(np.dtype(np_dt).itemsize)
        d_dst_u = pool.alloc((len(idx_u) + 2) * elem_sz)
        dst_unaligned = TenzzaColumnView(
            d_data=ctypes.c_void_p(d_dst_u + elem_sz),
            d_valid_bits=None,
            row_count=len(idx_u) - 1,
            dtype=dtype,
            storage_kind=TENZZA_STORAGE_FLAT,
        )
        rc = gpu.engine.tenzza_prim_gather(
            ctypes.byref(src_col),
            ctypes.c_void_p(d_idx_u + 4),
            len(idx_u) - 1,
            0,
            ctypes.byref(dst_unaligned),
            0,
        )
        assert rc == TENZZA_PRIM_OK
        got_u = gpu.download(d_dst_u + elem_sz, len(idx_u) - 1, np_dt)
        np.testing.assert_array_equal(got_u, src_arr[idx_u[1:]])

        # OOB index on null-free gather -> TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS
        idx_oob = np.array([0, 1, 2, -1, 3, 4, 5, 6], dtype=np.int32)
        d_idx_oob = pool.upload(idx_oob)
        d_dst_oob = pool.alloc(len(idx_oob) * elem_sz)
        dst_oob = TenzzaColumnView(
            d_data=ctypes.c_void_p(d_dst_oob),
            d_valid_bits=None,
            row_count=len(idx_oob),
            dtype=dtype,
            storage_kind=TENZZA_STORAGE_FLAT,
        )
        rc = gpu.engine.tenzza_prim_gather(
            ctypes.byref(src_col), ctypes.c_void_p(d_idx_oob), len(idx_oob), 0, ctypes.byref(dst_oob), 0
        )
        assert rc == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS


def test_exact_invalid_arg_classification_for_missing_store_ref(gpu: GpuRuntime) -> None:
    with AllocPool(gpu) as pool:
        # Bogus FIXED_COMP_REF (non-existent store_table_hash) -> TENZZA_JOIN_ERR_INVALID_ARG
        bad_ref = TenzzaColumnView(
            row_count=4,
            dtype=TENZZA_DTYPE_I64,
            storage_kind=TENZZA_STORAGE_FIXED_COMP_REF,
            store_table_hash=0xDEADBEEFCAFEBABE,
            store_table_rows=4,
            store_col_idx=0,
        )
        ok_col = make_fixed_col(pool, np.arange(4, dtype=np.int64), TENZZA_DTYPE_I64)
        bt, _bk = make_table([bad_ref], 4)
        pt, _pk = make_table([ok_col], 4)
        ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))
        plan = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_INNER,
            variant_hint=TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
            num_keys=1,
            keys=ks,
        )
        res = TenzzaJoinResultDesc(
            capacity_pairs=16, d_probe_row_ids_out=pool.alloc(64), d_build_row_ids_out=pool.alloc(64)
        )
        assert (
            gpu.engine.tenzza_join_core_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            == TENZZA_JOIN_ERR_INVALID_ARG
        )
        plan_spec = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_INNER,
            variant_hint=TENZZA_JOIN_VARIANT_J6_SKEW_COOP,
            num_keys=1,
            keys=ks,
        )
        assert (
            gpu.engine.tenzza_join_spec_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan_spec), ctypes.byref(res), 0
            )
            == TENZZA_JOIN_ERR_INVALID_ARG
        )
        ks_r = (TenzzaJoinKeySpec * 1)(
            TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TENZZA_JOIN_CMP_LT)
        )
        plan_r = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_INNER,
            variant_hint=TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE,
            num_keys=1,
            keys=ks_r,
        )
        assert (
            gpu.engine.tenzza_join_range_sort_merge(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan_r), ctypes.byref(res), 0
            )
            == TENZZA_JOIN_ERR_INVALID_ARG
        )


# ---------------------------------------------------------------------------
# 6. P1-2 Regression Tests: StoreFixed/FixedComp Null-Free Gather, J8 LEFT
#    BUFFER_TOO_SMALL Retry, J7 NULL/Empty/Dup/Multi-Equi, J6 RIGHT/FULL Retry
#    & ANTI 3VL NULL Residual
# ---------------------------------------------------------------------------


def test_null_free_store_fixed_and_fixed_comp_cursor_gather(gpu: GpuRuntime) -> None:
    api_ptr = gpu.engine.tenzza_storage_column_store_api()
    assert api_ptr
    slots = (ctypes.c_void_p * 27).from_address(api_ptr)
    upload_fixed = ctypes.CFUNCTYPE(
        ctypes.c_int,
        TenzzaColKey,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
    )(slots[1])
    upload_fixed_comp = ctypes.CFUNCTYPE(
        ctypes.c_int,
        TenzzaColKey,
        ctypes.POINTER(TenzzaFixedCompSegInput),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    )(slots[13])
    invalidate_table = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)
    )(slots[18])

    table_hash = 0x51A0C30F90010033
    total_rows = 256
    fixed_arr = np.ascontiguousarray(np.arange(total_rows, dtype=np.int32) * 3 - 50)
    key_fixed = TenzzaColKey(table_hash=table_hash, row_count=total_rows, col_idx=0)
    assert upload_fixed(key_fixed, fixed_arr.ctypes.data, 4, None, total_rows, 0) == 0

    # Multi-segment FixedComp: seg0 UNCOMPRESSED (128 valid), seg1 CONST_VAL (64 valid, 777),
    # seg2 UNCOMPRESSED with TENZZA_VALID_BITMASK (64 rows, alternating valid/NULL).
    seg0_vals = np.ascontiguousarray(np.arange(128, dtype=np.int32) * 10 - 20)
    seg2_vals = np.ascontiguousarray(np.arange(64, dtype=np.int32) + 5000)
    seg2_valid = np.array([(i % 2) == 0 for i in range(64)], dtype=np.bool_)
    seg2_vwords = np.ascontiguousarray(pack_validity(seg2_valid))
    segs = (TenzzaFixedCompSegInput * 3)(
        TenzzaFixedCompSegInput(
            row_start=0,
            row_count=128,
            encoding=TENZZA_FIXED_SEG_UNCOMPRESSED,
            src_width=4,
            is_signed=1,
            seg_has_null=0,
            valid_kind=TENZZA_VALID_ALL_VALID,
            payload_bytes=seg0_vals.nbytes,
            payload_ptr=seg0_vals.ctypes.data,
        ),
        TenzzaFixedCompSegInput(
            row_start=128,
            row_count=64,
            encoding=TENZZA_FIXED_SEG_CONST_VAL,
            src_width=4,
            is_signed=1,
            seg_has_null=0,
            valid_kind=TENZZA_VALID_ALL_VALID,
            const_val=777,
        ),
        TenzzaFixedCompSegInput(
            row_start=192,
            row_count=64,
            encoding=TENZZA_FIXED_SEG_UNCOMPRESSED,
            src_width=4,
            is_signed=1,
            seg_has_null=1,
            valid_kind=TENZZA_VALID_BITMASK,
            payload_bytes=seg2_vals.nbytes,
            payload_ptr=seg2_vals.ctypes.data,
            valid_bytes=seg2_vwords.nbytes,
            valid_bits_ptr=seg2_vwords.ctypes.data,
        ),
    )
    key_comp = TenzzaColKey(table_hash=table_hash, row_count=total_rows, col_idx=1)
    assert upload_fixed_comp(key_comp, segs, 3, total_rows, 4, 1, 1) == 0

    comp_expected_vals = np.concatenate(
        [seg0_vals, np.full(64, 777, dtype=np.int32), np.where(seg2_valid, seg2_vals, np.int32(0))]
    )
    comp_expected_valid = np.concatenate(
        [np.ones(128, dtype=np.bool_), np.ones(64, dtype=np.bool_), seg2_valid]
    )

    try:
        with AllocPool(gpu) as pool:
            # 1) GatherFromStoreFixedNullFreeKernel (sequential & indexed, aligned & unaligned, OOB)
            src_fixed_ref = TenzzaColumnView(
                row_count=total_rows,
                dtype=TENZZA_DTYPE_I32,
                storage_kind=TENZZA_STORAGE_FIXED_COMP_REF,
                store_table_hash=table_hash,
                store_table_rows=total_rows,
                store_col_idx=0,
            )
            d_seq = pool.alloc(total_rows * 4)
            dst_seq = TenzzaColumnView(
                d_data=ctypes.c_void_p(d_seq),
                d_valid_bits=None,
                row_count=total_rows,
                dtype=TENZZA_DTYPE_I32,
                storage_kind=TENZZA_STORAGE_FLAT,
            )
            assert (
                gpu.engine.tenzza_prim_gather(
                    ctypes.byref(src_fixed_ref), None, total_rows, 0, ctypes.byref(dst_seq), 0
                )
                == TENZZA_PRIM_OK
            )
            assert int(dst_seq.has_nulls) == 0
            np.testing.assert_array_equal(gpu.download(d_seq, total_rows, np.int32), fixed_arr)

            idx = np.array([255, 0, 127, 64, 192, 193, 194, 5, 13], dtype=np.int32)
            d_idx = pool.upload(idx)
            d_out = pool.alloc(len(idx) * 4)
            dst_idx = TenzzaColumnView(
                d_data=ctypes.c_void_p(d_out),
                d_valid_bits=None,
                row_count=len(idx),
                dtype=TENZZA_DTYPE_I32,
                storage_kind=TENZZA_STORAGE_FLAT,
            )
            assert (
                gpu.engine.tenzza_prim_gather(
                    ctypes.byref(src_fixed_ref),
                    ctypes.c_void_p(d_idx),
                    len(idx),
                    0,
                    ctypes.byref(dst_idx),
                    0,
                )
                == TENZZA_PRIM_OK
            )
            assert int(dst_idx.has_nulls) == 0
            np.testing.assert_array_equal(gpu.download(d_out, len(idx), np.int32), fixed_arr[idx])

            # 2) GatherFromFixedCompCursorNullFreeKernel (dst_out->d_valid_bits == nullptr)
            src_comp_ref = TenzzaColumnView(
                row_count=total_rows,
                dtype=TENZZA_DTYPE_I32,
                storage_kind=TENZZA_STORAGE_FIXED_COMP_REF,
                store_table_hash=table_hash,
                store_table_rows=total_rows,
                store_col_idx=1,
            )
            # 2a) Indexed gather touching ONLY non-null rows (seg0 + seg1) -> has_nulls == 0
            idx_nonnull = np.array([0, 15, 127, 128, 150, 191, 192, 194, 254], dtype=np.int32)
            d_idx_nn = pool.upload(idx_nonnull)
            d_out_nn = pool.alloc(len(idx_nonnull) * 4)
            dst_nn = TenzzaColumnView(
                d_data=ctypes.c_void_p(d_out_nn),
                d_valid_bits=None,
                row_count=len(idx_nonnull),
                dtype=TENZZA_DTYPE_I32,
                storage_kind=TENZZA_STORAGE_FLAT,
            )
            assert (
                gpu.engine.tenzza_prim_gather(
                    ctypes.byref(src_comp_ref),
                    ctypes.c_void_p(d_idx_nn),
                    len(idx_nonnull),
                    0,
                    ctypes.byref(dst_nn),
                    0,
                )
                == TENZZA_PRIM_OK
            )
            assert int(dst_nn.has_nulls) == 0
            np.testing.assert_array_equal(
                gpu.download(d_out_nn, len(idx_nonnull), np.int32), comp_expected_vals[idx_nonnull]
            )

            # 2b) Sequential gather on nullable FixedComp with d_valid_bits == None -> has_nulls == 1
            d_comp_nf = pool.alloc(total_rows * 4)
            dst_comp_nf = TenzzaColumnView(
                d_data=ctypes.c_void_p(d_comp_nf),
                d_valid_bits=None,
                row_count=total_rows,
                dtype=TENZZA_DTYPE_I32,
                storage_kind=TENZZA_STORAGE_FLAT,
            )
            assert (
                gpu.engine.tenzza_prim_gather(
                    ctypes.byref(src_comp_ref), None, total_rows, 0, ctypes.byref(dst_comp_nf), 0
                )
                == TENZZA_PRIM_OK
            )
            assert int(dst_comp_nf.has_nulls) == 1
            np.testing.assert_array_equal(
                gpu.download(d_comp_nf, total_rows, np.int32), comp_expected_vals
            )

            # 2c) Indexed gather on nullable FixedComp with d_valid_bits != None -> exact bitmask
            nwords = (len(idx) + 63) // 64
            d_comp_v = pool.alloc(len(idx) * 4)
            d_comp_vb = pool.alloc(nwords * 8)
            dst_comp_v = TenzzaColumnView(
                d_data=ctypes.c_void_p(d_comp_v),
                d_valid_bits=ctypes.c_void_p(d_comp_vb),
                row_count=len(idx),
                dtype=TENZZA_DTYPE_I32,
                storage_kind=TENZZA_STORAGE_FLAT,
            )
            assert (
                gpu.engine.tenzza_prim_gather(
                    ctypes.byref(src_comp_ref),
                    ctypes.c_void_p(d_idx),
                    len(idx),
                    0,
                    ctypes.byref(dst_comp_v),
                    0,
                )
                == TENZZA_PRIM_OK
            )
            assert int(dst_comp_v.has_nulls) == 1
            words = gpu.download(d_comp_vb, nwords, np.uint64)
            assert_tail_bits_zero(words, len(idx))
            np.testing.assert_array_equal(unpack_validity(words, len(idx)), comp_expected_valid[idx])
            np.testing.assert_array_equal(
                gpu.download(d_comp_v, len(idx), np.int32), comp_expected_vals[idx]
            )
    finally:
        freed = ctypes.c_uint64(0)
        invalidate_table(table_hash, ctypes.byref(freed))


def test_j8_asof_left_retry_and_j7_nulls_empty_dups_multi_equi(gpu: GpuRuntime) -> None:
    with AllocPool(gpu) as pool:
        # 1) J8 ASOF LEFT BUFFER_TOO_SMALL (cap=0 and cap=2) + INVALID_ARG + full retry (P0 UAF fix)
        b_eq = np.array([1, 1, 1, 2, 2], dtype=np.int64)
        b_ts = np.array([10, 20, 30, 5, 15], dtype=np.int64)
        p_eq = np.array([1, 1, 2, 3, 1], dtype=np.int64)
        p_ts = np.array([25, 5, 15, 100, 35], dtype=np.int64)
        bt, _bk = make_table(
            [make_fixed_col(pool, b_eq, TENZZA_DTYPE_I64), make_fixed_col(pool, b_ts, TENZZA_DTYPE_I64)],
            len(b_eq),
        )
        pt, _pk = make_table(
            [make_fixed_col(pool, p_eq, TENZZA_DTYPE_I64), make_fixed_col(pool, p_ts, TENZZA_DTYPE_I64)],
            len(p_eq),
        )
        eks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TENZZA_JOIN_CMP_EQ))
        aplan = TenzzaAsofJoinPlanDesc(
            join_kind=TENZZA_JOIN_LEFT,
            num_equi_keys=1,
            equi_keys_or_null=eks,
            build_asof_col_idx=1,
            probe_asof_col_idx=1,
            asof_cmp_op=TENZZA_JOIN_CMP_GE,
        )
        for small_cap in (0, 2):
            res_s = TenzzaJoinResultDesc(
                capacity_pairs=small_cap,
                d_probe_row_ids_out=pool.alloc(max(1, small_cap) * 4) if small_cap else None,
                d_build_row_ids_out=pool.alloc(max(1, small_cap) * 4) if small_cap else None,
            )
            rc = gpu.engine.tenzza_join_asof_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(aplan), ctypes.byref(res_s), 0
            )
            assert rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL
            assert int(res_s.out_match_count) == len(p_eq)

        res_bad = TenzzaJoinResultDesc(capacity_pairs=len(p_eq), d_probe_row_ids_out=None, d_build_row_ids_out=None)
        assert (
            gpu.engine.tenzza_join_asof_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(aplan), ctypes.byref(res_bad), 0
            )
            == TENZZA_JOIN_ERR_INVALID_ARG
        )

        dp = pool.alloc(len(p_eq) * 4)
        db = pool.alloc(len(p_eq) * 4)
        res_ok = TenzzaJoinResultDesc(capacity_pairs=len(p_eq), d_probe_row_ids_out=dp, d_build_row_ids_out=db)
        assert (
            gpu.engine.tenzza_join_asof_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(aplan), ctypes.byref(res_ok), 0
            )
            == TENZZA_JOIN_OK
        )
        n = int(res_ok.out_match_count)
        assert n == len(p_eq)
        got = sorted((int(p), int(b)) for p, b in zip(gpu.download(dp, n, np.int32), gpu.download(db, n, np.int32)))
        assert got == [(0, 1), (1, -1), (2, 4), (3, -1), (4, 2)]

        # 2) J7: NULL build/probe keys, duplicate build keys across < / <= / > / >=, and 0-row empty sides
        b_rk = np.array([10, 10, 20, 20, 30, 99], dtype=np.int64)
        b_v = np.array([True, True, True, True, True, False], dtype=np.bool_)
        p_rk = np.array([10, 20, 25, 0, 50], dtype=np.int64)
        p_v = np.array([True, True, True, False, True], dtype=np.bool_)
        bt_n, _ = make_table([make_fixed_col(pool, b_rk, TENZZA_DTYPE_I64, valid=b_v)], len(b_rk))
        pt_n, _ = make_table([make_fixed_col(pool, p_rk, TENZZA_DTYPE_I64, valid=p_v)], len(p_rk))
        ops = [
            (TENZZA_JOIN_CMP_LT, lambda pv, bv: pv < bv),
            (TENZZA_JOIN_CMP_LE, lambda pv, bv: pv <= bv),
            (TENZZA_JOIN_CMP_GT, lambda pv, bv: pv > bv),
            (TENZZA_JOIN_CMP_GE, lambda pv, bv: pv >= bv),
        ]
        for cmp_op, fn in ops:
            ks1 = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=cmp_op))
            plan1 = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_LEFT,
                variant_hint=TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE,
                num_keys=1,
                keys=ks1,
            )
            dp1 = pool.alloc(64 * 4)
            db1 = pool.alloc(64 * 4)
            r1 = TenzzaJoinResultDesc(capacity_pairs=64, d_probe_row_ids_out=dp1, d_build_row_ids_out=db1)
            assert (
                gpu.engine.tenzza_join_range_sort_merge(
                    ctypes.byref(bt_n), ctypes.byref(pt_n), ctypes.byref(plan1), ctypes.byref(r1), 0
                )
                == TENZZA_JOIN_OK
            )
            m = int(r1.out_match_count)
            got1 = sorted((int(p), int(b)) for p, b in zip(gpu.download(dp1, m, np.int32), gpu.download(db1, m, np.int32)))
            exp1 = []
            for pi in range(len(p_rk)):
                ms = (
                    [bi for bi in range(len(b_rk)) if bool(b_v[bi]) and fn(int(p_rk[pi]), int(b_rk[bi]))]
                    if bool(p_v[pi])
                    else []
                )
                exp1.extend([(pi, bi) for bi in ms] if ms else [(pi, -1)])
            assert got1 == sorted(exp1)

        # 0-row empty build / probe on J7
        empty_b, _ = make_table([make_fixed_col(pool, np.array([], dtype=np.int64), TENZZA_DTYPE_I64)], 0)
        ks_e = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TENZZA_JOIN_CMP_LT))
        plan_e = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_LEFT,
            variant_hint=TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE,
            num_keys=1,
            keys=ks_e,
        )
        dp_e = pool.alloc(16 * 4)
        db_e = pool.alloc(16 * 4)
        r_e = TenzzaJoinResultDesc(capacity_pairs=16, d_probe_row_ids_out=dp_e, d_build_row_ids_out=db_e)
        assert (
            gpu.engine.tenzza_join_range_sort_merge(
                ctypes.byref(empty_b), ctypes.byref(pt_n), ctypes.byref(plan_e), ctypes.byref(r_e), 0
            )
            == TENZZA_JOIN_OK
        )
        assert int(r_e.out_match_count) == len(p_rk)
        assert sorted(
            (int(p), int(b))
            for p, b in zip(gpu.download(dp_e, len(p_rk), np.int32), gpu.download(db_e, len(p_rk), np.int32))
        ) == [(i, -1) for i in range(len(p_rk))]

        # 3) J7 >= 4 equi keys (5 equi + 1 range = Path A; 5 equi + 1 range + 1 extra residual = Path B)
        # Directly exercises the P1-1 per-allocation ArenaBump alignment fix for mat_equi_cnt == 5.
        nb, np_rows = 33, 25  # non-256B-aligned n_vb_u64 * 8 = 264B so coalesced sizing underestimates!
        b_eqs = [np.array([(i // (k + 1)) % 3 for i in range(nb)], dtype=np.int64) for k in range(5)]
        b_r = np.array([(i * 7) % 19 for i in range(nb)], dtype=np.int64)
        b_ex = np.array([i % 4 for i in range(nb)], dtype=np.int64)
        p_eqs = [np.array([(i // (k + 1)) % 3 for i in range(np_rows)], dtype=np.int64) for k in range(5)]
        p_r = np.array([(i * 5) % 19 for i in range(np_rows)], dtype=np.int64)
        p_ex = np.array([(i + 1) % 4 for i in range(np_rows)], dtype=np.int64)

        bt5, _ = make_table(
            [make_fixed_col(pool, c, TENZZA_DTYPE_I64) for c in (*b_eqs, b_r, b_ex)], nb
        )
        pt5, _ = make_table(
            [make_fixed_col(pool, c, TENZZA_DTYPE_I64) for c in (*p_eqs, p_r, p_ex)], np_rows
        )
        ks_path_a = (TenzzaJoinKeySpec * 6)(
            *[TenzzaJoinKeySpec(build_col_idx=k, probe_col_idx=k, cmp_op=TENZZA_JOIN_CMP_EQ) for k in range(5)],
            TenzzaJoinKeySpec(build_col_idx=5, probe_col_idx=5, cmp_op=TENZZA_JOIN_CMP_LE),
        )
        plan_a = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_INNER,
            variant_hint=TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE,
            num_keys=6,
            keys=ks_path_a,
        )
        dp_a = pool.alloc(1024 * 4)
        db_a = pool.alloc(1024 * 4)
        r_a = TenzzaJoinResultDesc(capacity_pairs=1024, d_probe_row_ids_out=dp_a, d_build_row_ids_out=db_a)
        assert (
            gpu.engine.tenzza_join_range_sort_merge(
                ctypes.byref(bt5), ctypes.byref(pt5), ctypes.byref(plan_a), ctypes.byref(r_a), 0
            )
            == TENZZA_JOIN_OK
        )
        na = int(r_a.out_match_count)
        got_a = sorted((int(p), int(b)) for p, b in zip(gpu.download(dp_a, na, np.int32), gpu.download(db_a, na, np.int32)))
        exp_a = sorted(
            (pi, bi)
            for pi in range(np_rows)
            for bi in range(nb)
            if all(int(b_eqs[k][bi]) == int(p_eqs[k][pi]) for k in range(5))
            and int(p_r[pi]) <= int(b_r[bi])
        )
        assert got_a == exp_a

        # Path B: add residual b_ex < p_ex (build col 6 < probe col 7+6=13)
        res_ex = make_expr_program(
            [
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=6, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=13, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_LESS_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_BOOL
                ),
            ],
            output_reg=2,
            output_dtype=TENZZA_DTYPE_BOOL,
            num_inputs=14,
        )
        plan_b = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_INNER,
            variant_hint=TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE,
            num_keys=6,
            keys=ks_path_a,
            residual_expr_or_null=ctypes.pointer(res_ex),
        )
        r_b = TenzzaJoinResultDesc(capacity_pairs=1024, d_probe_row_ids_out=dp_a, d_build_row_ids_out=db_a)
        assert (
            gpu.engine.tenzza_join_range_sort_merge(
                ctypes.byref(bt5), ctypes.byref(pt5), ctypes.byref(plan_b), ctypes.byref(r_b), 0
            )
            == TENZZA_JOIN_OK
        )
        nb_out = int(r_b.out_match_count)
        got_b = sorted(
            (int(p), int(b)) for p, b in zip(gpu.download(dp_a, nb_out, np.int32), gpu.download(db_a, nb_out, np.int32))
        )
        exp_b = [(pi, bi) for pi, bi in exp_a if int(b_ex[bi]) < int(p_ex[pi])]
        assert got_b == exp_b


def test_j6_single_pass_right_full_retry_and_anti_null_residual_3vl(gpu: GpuRuntime) -> None:
    # Build table with skewed key 7 (10 rows), medium key 1 (3 rows, 1 NULL residual value),
    # and unmatched build keys 88, 99.
    b_k = np.array([7] * 10 + [1, 1, 1, 88, 99], dtype=np.int64)
    b_v = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100, 100, 5, 0, 0], dtype=np.int64)
    b_vv = np.array([True] * 10 + [False, True, False, True, True], dtype=np.bool_)
    # Probe table:
    #   p=0: k=7, v=5 (matches b=0..4)
    #   p=1: k=1, v=50 (only valid build row has b_v=100 >= 50, NULL build rows yield UNKNOWN -> NO match!)
    #   p=2: k=1, v=NULL (residual evaluates to UNKNOWN for all b -> NO match!)
    #   p=3: k=404, v=10 (no equi match)
    #   p=4: k=7, v=100 (matches all 10 build rows of k=7)
    p_k = np.array([7, 1, 1, 404, 7], dtype=np.int64)
    p_v = np.array([5, 50, 0, 10, 100], dtype=np.int64)
    p_vv = np.array([True, True, False, True, True], dtype=np.bool_)

    # Residual: b.v < p.v (col[1] < col[3]); yields UNKNOWN if either b.v or p.v is NULL.
    res_prog = make_expr_program(
        [
            TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=1, result_type=TENZZA_DTYPE_I64),
            TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TENZZA_DTYPE_I64),
            TenzzaExprInstr(
                opcode=TENZZA_EOP_LESS_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_BOOL
            ),
        ],
        output_reg=2,
        output_dtype=TENZZA_DTYPE_BOOL,
        num_inputs=4,
    )

    def _ref(jk: int) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        bm = np.zeros(len(b_k), dtype=np.bool_)
        for pi in range(len(p_k)):
            ms = [
                bi
                for bi in range(len(b_k))
                if int(b_k[bi]) == int(p_k[pi])
                and bool(b_vv[bi])
                and bool(p_vv[pi])
                and int(b_v[bi]) < int(p_v[pi])
            ]
            for bi in ms:
                bm[bi] = True
            if jk in (TENZZA_JOIN_INNER, TENZZA_JOIN_RIGHT):
                pairs.extend((pi, bi) for bi in ms)
            elif jk in (TENZZA_JOIN_LEFT, TENZZA_JOIN_FULL):
                pairs.extend([(pi, bi) for bi in ms] if ms else [(pi, -1)])
            elif jk == TENZZA_JOIN_SEMI and ms:
                pairs.append((pi, ms[0]))
            elif jk == TENZZA_JOIN_ANTI and not ms:
                pairs.append((pi, -1))
        if jk in (TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL):
            for bi in range(len(b_k)):
                if not bool(bm[bi]):
                    pairs.append((-1, bi))
        return sorted(pairs)

    with AllocPool(gpu) as pool:
        bt, _ = make_table(
            [make_fixed_col(pool, b_k, TENZZA_DTYPE_I64), make_fixed_col(pool, b_v, TENZZA_DTYPE_I64, valid=b_vv)],
            len(b_k),
        )
        pt, _ = make_table(
            [make_fixed_col(pool, p_k, TENZZA_DTYPE_I64), make_fixed_col(pool, p_v, TENZZA_DTYPE_I64, valid=p_vv)],
            len(p_k),
        )
        ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))

        # 1) RIGHT and FULL BUFFER_TOO_SMALL retry on single-pass J6
        for jk in (TENZZA_JOIN_RIGHT, TENZZA_JOIN_FULL):
            exp = _ref(jk)
            plan = TenzzaJoinPlanDesc(
                join_kind=jk,
                variant_hint=TENZZA_JOIN_VARIANT_J6_SKEW_COOP,
                num_keys=1,
                skew_chain_threshold=4,
                keys=ks,
                residual_expr_or_null=ctypes.pointer(res_prog),
            )
            r_small = TenzzaJoinResultDesc(
                capacity_pairs=3,
                d_probe_row_ids_out=pool.alloc(3 * 4),
                d_build_row_ids_out=pool.alloc(3 * 4),
            )
            rc = gpu.engine.tenzza_join_spec_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(r_small), 0
            )
            assert rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL
            need = int(r_small.out_match_count)
            assert need == len(exp)

            dp = pool.alloc(need * 4)
            db = pool.alloc(need * 4)
            r_ok = TenzzaJoinResultDesc(capacity_pairs=need, d_probe_row_ids_out=dp, d_build_row_ids_out=db)
            assert (
                gpu.engine.tenzza_join_spec_eval(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(r_ok), 0
                )
                == TENZZA_JOIN_OK
            )
            assert int(r_ok.out_match_count) == need
            got = sorted((int(p), int(b)) for p, b in zip(gpu.download(dp, need, np.int32), gpu.download(db, need, np.int32)))
            assert got == exp

        # 2) ANTI & SEMI with NULL residual (3VL UNKNOWN) in both single-pass and BITMASK_OUT
        for jk in (TENZZA_JOIN_ANTI, TENZZA_JOIN_SEMI):
            exp = _ref(jk)
            plan_sp = TenzzaJoinPlanDesc(
                join_kind=jk,
                variant_hint=TENZZA_JOIN_VARIANT_J6_SKEW_COOP,
                num_keys=1,
                skew_chain_threshold=4,
                keys=ks,
                residual_expr_or_null=ctypes.pointer(res_prog),
            )
            dp = pool.alloc(16 * 4)
            db = pool.alloc(16 * 4)
            r_sp = TenzzaJoinResultDesc(capacity_pairs=16, d_probe_row_ids_out=dp, d_build_row_ids_out=db)
            assert (
                gpu.engine.tenzza_join_spec_eval(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan_sp), ctypes.byref(r_sp), 0
                )
                == TENZZA_JOIN_OK
            )
            n = int(r_sp.out_match_count)
            got_p = sorted(int(x) for x in gpu.download(dp, n, np.int32))
            assert got_p == sorted(x[0] for x in exp)

            nwords = (len(p_k) + 63) // 64
            d_bm = pool.alloc(nwords * 8)
            plan_bm = TenzzaJoinPlanDesc(
                join_kind=jk,
                variant_hint=TENZZA_JOIN_VARIANT_J6_SKEW_COOP,
                num_keys=1,
                skew_chain_threshold=4,
                keys=ks,
                residual_expr_or_null=ctypes.pointer(res_prog),
                plan_flags=TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT,
            )
            r_bm = TenzzaJoinResultDesc(d_mark_valid_bits_out=d_bm)
            assert (
                gpu.engine.tenzza_join_spec_eval(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan_bm), ctypes.byref(r_bm), 0
                )
                == TENZZA_JOIN_OK
            )
            words = gpu.download(d_bm, nwords, np.uint64)
            assert_tail_bits_zero(words, len(p_k))
            bits = unpack_validity(words, len(p_k))
            assert sorted(i for i in range(len(p_k)) if bool(bits[i])) == sorted(x[0] for x in exp)
            assert int(r_bm.out_match_count) == len(exp)
