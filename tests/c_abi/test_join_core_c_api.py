# SPDX-License-Identifier: Apache-2.0
"""Core GPU hash join C ABI tests (J1 SMEM Broadcast, J2 Chained Probe, J3 Radix
Partitioned): ABI/zero-LibTorch isolation, all 8 join kinds, empty sides,
multi-key mixed/NULL/NaN/NDF semantics, heterogeneous string encodings, scale
parity, and tight VRAM budget auto-selection.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import sys

import duckdb
import numpy as np
import pytest

from tests.c_abi.join_c_api_helpers import (
    ENGINE_LIB,
    I128_NP_DTYPE,
    TENZZA_DTYPE_BOOL,
    TENZZA_DTYPE_F32,
    TENZZA_DTYPE_F64,
    TENZZA_DTYPE_I32,
    TENZZA_DTYPE_I64,
    TENZZA_DTYPE_I128,
    TENZZA_DTYPE_U32,
    TENZZA_DTYPE_VARCHAR,
    TENZZA_EOP_CONSTANT,
    TENZZA_JOIN_ANTI,
    TENZZA_JOIN_CMP_LT,
    TENZZA_JOIN_ERR_BUFFER_TOO_SMALL,
    TENZZA_JOIN_ERR_INVALID_ARG,
    TENZZA_JOIN_ERR_NON_BINARY_COLLATION,
    TENZZA_JOIN_ERR_UNSUPPORTED,
    TENZZA_JOIN_FULL,
    TENZZA_JOIN_INNER,
    TENZZA_JOIN_LEFT,
    TENZZA_JOIN_MARK,
    TENZZA_JOIN_OK,
    TENZZA_JOIN_RIGHT,
    TENZZA_JOIN_SEMI,
    TENZZA_JOIN_SINGLE,
    TENZZA_JOIN_SINGLE_MULTI_MATCH,
    TENZZA_JOIN_VARIANT_AUTO,
    TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
    TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
    TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    TENZZA_STORAGE_VARCHAR_NATIVE_REF,
    AllocPool,
    GpuRuntime,
    TenzzaColKey,
    TenzzaColumnView,
    TenzzaExprInstr,
    TenzzaJoinKeySpec,
    TenzzaJoinPlanDesc,
    TenzzaJoinResultDesc,
    TenzzaVarcharNativeSegInput,
    _encode_fsst_seg,
    _encode_local_dict_seg,
    _get_store_fns,
    _pyints_to_i128_array,
    _upload_global_dict_col,
    assert_tail_bits_zero,
    float64_from_bits,
    make_expr_program,
    make_fixed_col,
    make_flat_varchar_col,
    make_gpu_runtime,
    make_table,
    unpack_validity,
)


@pytest.fixture(scope="module")
def gpu() -> GpuRuntime:
    return make_gpu_runtime()


# ---------------------------------------------------------------------------
# 0. Zero-LibTorch Subprocess Isolation & ABI Checks
# ---------------------------------------------------------------------------


def test_zero_libtorch_isolation_and_abi_version(gpu: GpuRuntime) -> None:
    assert gpu.engine.tenzza_join_abi_version() == 1
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(ENGINE_LIB)!r}); "
        "lib.tenzza_join_abi_version.argtypes = []; "
        "lib.tenzza_join_abi_version.restype = ctypes.c_uint32; "
        "assert lib.tenzza_join_abi_version() == 1; "
        "assert hasattr(lib, 'tenzza_join_core_eval'); "
        "assert hasattr(lib, 'tenzza_join_chained_probe'); "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtorch_cpu.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtenzza_engine.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_fail_closed_non_binary_collation_and_validation(gpu: GpuRuntime) -> None:
    with AllocPool(gpu) as pool:
        b_col = make_flat_varchar_col(pool, ["alpha", "beta"])
        p_col = make_flat_varchar_col(pool, ["beta", "gamma"])
        bt, _bk = make_table([b_col], 2)
        pt, _pk = make_table([p_col], 2)

        d_po = pool.alloc(16 * 4)
        d_bo = pool.alloc(16 * 4)
        res = TenzzaJoinResultDesc(
            capacity_pairs=16, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
        )

        # 1. collation_is_non_binary = 1 on key -> TENZZA_JOIN_ERR_NON_BINARY_COLLATION (-3)
        ks = (TenzzaJoinKeySpec * 1)(
            TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, collation_is_non_binary=1)
        )
        plan = TenzzaJoinPlanDesc(
            join_kind=TENZZA_JOIN_INNER, variant_hint=TENZZA_JOIN_VARIANT_AUTO, num_keys=1, keys=ks
        )
        rc = gpu.engine.tenzza_join_core_eval(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TENZZA_JOIN_ERR_NON_BINARY_COLLATION

        # 2. collation_is_non_binary = 1 on residual expr -> -3
        ks[0].collation_is_non_binary = 0
        bad_prog = make_expr_program(
            [TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=0, result_type=TENZZA_DTYPE_BOOL, imm_i64=1)],
            output_reg=0,
            output_dtype=TENZZA_DTYPE_BOOL,
            num_inputs=2,
            collation_non_binary=1,
        )
        plan.residual_expr_or_null = ctypes.pointer(bad_prog)
        rc = gpu.engine.tenzza_join_core_eval(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TENZZA_JOIN_ERR_NON_BINARY_COLLATION

        # 3. Buffer too small -> TENZZA_JOIN_ERR_BUFFER_TOO_SMALL (-7) with exact required count
        plan.residual_expr_or_null = None
        small_res = TenzzaJoinResultDesc(
            capacity_pairs=0, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
        )
        rc = gpu.engine.tenzza_join_core_eval(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(small_res), 0
        )
        assert rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL
        assert small_res.out_match_count == 1

        # 4. Unsupported range cmp_op on core hash join -> TENZZA_JOIN_ERR_UNSUPPORTED (-2)
        ks[0].cmp_op = TENZZA_JOIN_CMP_LT
        rc = gpu.engine.tenzza_join_core_eval(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TENZZA_JOIN_ERR_UNSUPPORTED


# ---------------------------------------------------------------------------
# 1. ALL 8 SQL Join Kinds Across J1, J2, J3 vs DuckDB 1.3.0 Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_hint",
    [
        TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
        TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_all_8_join_kinds_vs_duckdb_oracle(gpu: GpuRuntime, variant_hint: int) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Build has duplicates (key 10 twice, key 20 thrice), unique key 30, unmatched 40, and NULL
        b_vals = [10, 10, 20, 20, 20, 30, 40, None, 50]
        # Probe has matching dup keys, unique match 30, unmatched 99 & 100, and NULLs
        p_vals = [10, 20, 30, 99, None, 10, 100, None, 50]

        con.execute("CREATE TABLE b(bid INT, k BIGINT)")
        con.executemany("INSERT INTO b VALUES (?, ?)", [(i, v) for i, v in enumerate(b_vals)])
        con.execute("CREATE TABLE p(pid INT, k BIGINT)")
        con.executemany("INSERT INTO p VALUES (?, ?)", [(i, v) for i, v in enumerate(p_vals)])

        b_np = np.array([0 if v is None else v for v in b_vals], dtype=np.int64)
        b_v = np.array([v is not None for v in b_vals], dtype=np.bool_)
        p_np = np.array([0 if v is None else v for v in p_vals], dtype=np.int64)
        p_v = np.array([v is not None for v in p_vals], dtype=np.bool_)

        with AllocPool(gpu) as pool:
            bc = make_fixed_col(pool, b_np, TENZZA_DTYPE_I64, b_v)
            pc = make_fixed_col(pool, p_np, TENZZA_DTYPE_I64, p_v)
            bt, _bk = make_table([bc], len(b_vals))
            pt, _pk = make_table([pc], len(p_vals))

            cap = 256
            d_po = pool.alloc(cap * 4)
            d_bo = pool.alloc(cap * 4)
            d_mv = pool.alloc(len(p_vals), fill_byte=0xAA)
            d_mvb = pool.alloc(((len(p_vals) + 63) // 64) * 8, fill_byte=0xFF)
            ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            def run_join(kind: int, build_tbl=bt, probe_tbl=pt):
                plan = TenzzaJoinPlanDesc(
                    join_kind=kind, variant_hint=variant_hint, num_keys=1, keys=ks
                )
                res = TenzzaJoinResultDesc(
                    capacity_pairs=cap,
                    d_probe_row_ids_out=d_po,
                    d_build_row_ids_out=d_bo,
                    d_mark_values_out=d_mv,
                    d_mark_valid_bits_out=d_mvb,
                )
                rc = gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(build_tbl),
                    ctypes.byref(probe_tbl),
                    ctypes.byref(plan),
                    ctypes.byref(res),
                    0,
                )
                return rc, res

            def get_pairs(res: TenzzaJoinResultDesc) -> list[tuple[int, int]]:
                cnt = int(res.out_match_count)
                if cnt == 0:
                    return []
                po = gpu.download(d_po, cnt, np.int32)
                bo = gpu.download(d_bo, cnt, np.int32)
                return sorted((int(po[i]), int(bo[i])) for i in range(cnt))

            # 1. INNER
            rc, res = run_join(TENZZA_JOIN_INNER)
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            assert res.max_chain_len_observed >= 3
            exp = sorted(con.execute("SELECT p.pid, b.bid FROM p INNER JOIN b ON p.k = b.k").fetchall())
            assert get_pairs(res) == exp

            # 2. LEFT
            rc, res = run_join(TENZZA_JOIN_LEFT)
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            exp = sorted(
                (r[0], -1 if r[1] is None else r[1])
                for r in con.execute("SELECT p.pid, b.bid FROM p LEFT JOIN b ON p.k = b.k").fetchall()
            )
            assert get_pairs(res) == exp

            # 3. RIGHT
            rc, res = run_join(TENZZA_JOIN_RIGHT)
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            exp = sorted(
                (-1 if r[0] is None else r[0], r[1])
                for r in con.execute("SELECT p.pid, b.bid FROM p RIGHT JOIN b ON p.k = b.k").fetchall()
            )
            assert get_pairs(res) == exp

            # 4. FULL
            rc, res = run_join(TENZZA_JOIN_FULL)
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            exp = sorted(
                (-1 if r[0] is None else r[0], -1 if r[1] is None else r[1])
                for r in con.execute("SELECT p.pid, b.bid FROM p FULL JOIN b ON p.k = b.k").fetchall()
            )
            assert get_pairs(res) == exp

            # 5. SEMI
            rc, res = run_join(TENZZA_JOIN_SEMI)
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            got_semi = get_pairs(res)
            exp_pids = sorted(r[0] for r in con.execute("SELECT p.pid FROM p SEMI JOIN b ON p.k = b.k").fetchall())
            assert [p for p, _ in got_semi] == exp_pids
            for p_id, b_id in got_semi:
                assert b_id >= 0 and p_vals[p_id] == b_vals[b_id]

            # 6. ANTI
            rc, res = run_join(TENZZA_JOIN_ANTI)
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            exp_anti = sorted(
                (r[0], -1) for r in con.execute("SELECT p.pid FROM p ANTI JOIN b ON p.k = b.k").fetchall()
            )
            assert get_pairs(res) == exp_anti

            # 7a. MARK (build HAS NULL)
            rc, res = run_join(TENZZA_JOIN_MARK)
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            assert res.out_match_count == len(p_vals)
            mv = gpu.download(d_mv, len(p_vals), np.uint8)
            mw = gpu.download(d_mvb, (len(p_vals) + 63) // 64, np.uint64)
            assert_tail_bits_zero(mw, len(p_vals))
            mv_valid = unpack_validity(mw, len(p_vals))
            got_mark = [None if not mv_valid[i] else bool(mv[i]) for i in range(len(p_vals))]
            exp_mark = [
                r[1] for r in con.execute("SELECT p.pid, p.k IN (SELECT k FROM b) FROM p ORDER BY p.pid").fetchall()
            ]
            assert got_mark == exp_mark

            # 7b. MARK (build WITHOUT NULL -> unmatched non-NULL probe rows MUST be False!)
            b_nonull_vals = [10, 20, 30, 50]
            b_nn_col = make_fixed_col(pool, np.array(b_nonull_vals, np.int64), TENZZA_DTYPE_I64)
            bt_nn, _bnnk = make_table([b_nn_col], len(b_nonull_vals))
            rc, res = run_join(TENZZA_JOIN_MARK, build_tbl=bt_nn)
            assert rc == TENZZA_JOIN_OK
            mv = gpu.download(d_mv, len(p_vals), np.uint8)
            mw = gpu.download(d_mvb, (len(p_vals) + 63) // 64, np.uint64)
            assert_tail_bits_zero(mw, len(p_vals))
            mv_valid = unpack_validity(mw, len(p_vals))
            got_mark = [None if not mv_valid[i] else bool(mv[i]) for i in range(len(p_vals))]
            exp_mark = [
                r[1]
                for r in con.execute(
                    "SELECT p.pid, p.k IN (SELECT k FROM b WHERE k IS NOT NULL) FROM p ORDER BY p.pid"
                ).fetchall()
            ]
            assert got_mark == exp_mark

            # 8a. SINGLE (0 or 1 match -> succeeds, matches DuckDB scalar subquery)
            rc, res = run_join(TENZZA_JOIN_SINGLE, build_tbl=bt_nn)
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            con.execute("CREATE OR REPLACE TABLE b_uniq(bid INT, k BIGINT)")
            con.executemany("INSERT INTO b_uniq VALUES (?, ?)", [(i, v) for i, v in enumerate(b_nonull_vals)])
            exp_single = sorted(
                (r[0], -1 if r[1] is None else r[1])
                for r in con.execute(
                    "SELECT p.pid, (SELECT b_uniq.bid FROM b_uniq WHERE b_uniq.k = p.k) FROM p"
                ).fetchall()
            )
            assert get_pairs(res) == exp_single

            # 8b. SINGLE (> 1 match -> MUST return TENZZA_JOIN_SINGLE_MULTI_MATCH == -5!)
            rc, res = run_join(TENZZA_JOIN_SINGLE, build_tbl=bt)
            assert rc == TENZZA_JOIN_SINGLE_MULTI_MATCH
            with pytest.raises(duckdb.InvalidInputException):
                con.execute("SELECT p.pid, (SELECT b.bid FROM b WHERE b.k = p.k) FROM p").fetchall()
    finally:
        con.close()


def test_empty_build_and_empty_probe_all_8_kinds(gpu: GpuRuntime) -> None:
    with AllocPool(gpu) as pool:
        nonempty = make_fixed_col(pool, np.array([1, 2, 3], dtype=np.int64), TENZZA_DTYPE_I64)
        empty = make_fixed_col(pool, np.empty(0, dtype=np.int64), TENZZA_DTYPE_I64)
        t_ne, _k1 = make_table([nonempty], 3)
        t_em, _k2 = make_table([empty], 0)

        d_po = pool.alloc(16 * 4)
        d_bo = pool.alloc(16 * 4)
        d_mv = pool.alloc(8, fill_byte=0xAA)
        d_mvb = pool.alloc(8, fill_byte=0x00)
        ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))

        # Empty build, non-empty probe
        for kind, exp_cnt in [
            (TENZZA_JOIN_INNER, 0),
            (TENZZA_JOIN_SEMI, 0),
            (TENZZA_JOIN_RIGHT, 0),
            (TENZZA_JOIN_LEFT, 3),
            (TENZZA_JOIN_FULL, 3),
            (TENZZA_JOIN_ANTI, 3),
            (TENZZA_JOIN_SINGLE, 3),
            (TENZZA_JOIN_MARK, 3),
        ]:
            plan = TenzzaJoinPlanDesc(join_kind=kind, variant_hint=TENZZA_JOIN_VARIANT_AUTO, num_keys=1, keys=ks)
            res = TenzzaJoinResultDesc(
                capacity_pairs=16,
                d_probe_row_ids_out=d_po,
                d_build_row_ids_out=d_bo,
                d_mark_values_out=d_mv,
                d_mark_valid_bits_out=d_mvb,
            )
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(t_em), ctypes.byref(t_ne), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            assert res.out_match_count == exp_cnt
            if kind == TENZZA_JOIN_MARK:
                mv = gpu.download(d_mv, 3, np.uint8)
                mw = gpu.download(d_mvb, 1, np.uint64)
                assert_tail_bits_zero(mw, 3)
                assert list(mv) == [0, 0, 0]
                assert list(unpack_validity(mw, 3)) == [True, True, True]
            elif exp_cnt == 3:
                po = list(gpu.download(d_po, 3, np.int32))
                bo = list(gpu.download(d_bo, 3, np.int32))
                assert sorted(zip(po, bo)) == [(0, -1), (1, -1), (2, -1)]

        # Non-empty build, empty probe
        for kind, exp_cnt in [
            (TENZZA_JOIN_INNER, 0),
            (TENZZA_JOIN_LEFT, 0),
            (TENZZA_JOIN_SEMI, 0),
            (TENZZA_JOIN_ANTI, 0),
            (TENZZA_JOIN_MARK, 0),
            (TENZZA_JOIN_SINGLE, 0),
            (TENZZA_JOIN_RIGHT, 3),
            (TENZZA_JOIN_FULL, 3),
        ]:
            plan = TenzzaJoinPlanDesc(join_kind=kind, variant_hint=TENZZA_JOIN_VARIANT_AUTO, num_keys=1, keys=ks)
            res = TenzzaJoinResultDesc(capacity_pairs=16, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(t_ne), ctypes.byref(t_em), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            assert res.out_match_count == exp_cnt
            if exp_cnt == 3:
                po = list(gpu.download(d_po, 3, np.int32))
                bo = list(gpu.download(d_bo, 3, np.int32))
                assert sorted(zip(po, bo)) == [(-1, 0), (-1, 1), (-1, 2)]


# ---------------------------------------------------------------------------
# 2. Multi-Key Mixed (I64 + F64(NaN/-0.0) + VARCHAR) & IS NOT DISTINCT FROM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_hint",
    [
        TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
        TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_multi_key_mixed_nan_negzero_varchar_and_ndf(gpu: GpuRuntime, variant_hint: int) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        nan_a = float64_from_bits(0x7FF8000000000000)
        nan_b = float64_from_bits(0xFFF8000000001234)  # distinct NaN payload!

        # Long strings with identical 8-byte prefix ("prefix00...") test Stage-3 exact byte eq!
        b_i64 = [1, 1, 2, 3, None, 4, 5]
        b_f64 = [-0.0, nan_a, 3.5, math.inf, 1.0, 2.5, 0.0]
        b_str = [
            "prefix00_alpha_long",
            "caf\u00e9",
            "prefix00_beta_long",
            "",
            "null_key",
            None,
            "prefix00_gamma_long",
        ]

        p_i64 = [1, 1, 2, 3, None, 4, 5, 1]
        p_f64 = [+0.0, nan_b, 3.5, math.inf, 1.0, 2.5, -0.0, +0.0]
        p_str = [
            "prefix00_alpha_long",
            "caf\u00e9",
            "prefix00_beta_DIFF",  # differs only after 8-byte prefix!
            "",
            "null_key",
            None,
            "prefix00_gamma_long",
            "prefix00_alpha_long",
        ]

        con.execute("CREATE TABLE bm(bid INT, k0 BIGINT, k1 DOUBLE, k2 VARCHAR)")
        con.executemany(
            "INSERT INTO bm VALUES (?, ?, ?, ?)",
            [(i, b_i64[i], float(b_f64[i]), b_str[i]) for i in range(len(b_i64))],
        )
        con.execute("CREATE TABLE pm(pid INT, k0 BIGINT, k1 DOUBLE, k2 VARCHAR)")
        con.executemany(
            "INSERT INTO pm VALUES (?, ?, ?, ?)",
            [(i, p_i64[i], float(p_f64[i]), p_str[i]) for i in range(len(p_i64))],
        )

        with AllocPool(gpu) as pool:
            b_c0 = make_fixed_col(
                pool,
                np.array([0 if v is None else v for v in b_i64], np.int64),
                TENZZA_DTYPE_I64,
                np.array([v is not None for v in b_i64], np.bool_),
            )
            b_c1 = make_fixed_col(pool, np.array(b_f64, np.float64), TENZZA_DTYPE_F64)
            b_c2 = make_flat_varchar_col(pool, b_str)
            bt, _bk = make_table([b_c0, b_c1, b_c2], len(b_i64))

            p_c0 = make_fixed_col(
                pool,
                np.array([0 if v is None else v for v in p_i64], np.int64),
                TENZZA_DTYPE_I64,
                np.array([v is not None for v in p_i64], np.bool_),
            )
            p_c1 = make_fixed_col(pool, np.array(p_f64, np.float64), TENZZA_DTYPE_F64)
            p_c2 = make_flat_varchar_col(pool, p_str)
            pt, _pk = make_table([p_c0, p_c1, p_c2], len(p_i64))

            cap = 128
            d_po = pool.alloc(cap * 4)
            d_bo = pool.alloc(cap * 4)

            # Standard equi-join (NULL != NULL, NaN == NaN, -0.0 == +0.0)
            ks = (TenzzaJoinKeySpec * 3)(
                TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0),
                TenzzaJoinKeySpec(build_col_idx=1, probe_col_idx=1),
                TenzzaJoinKeySpec(build_col_idx=2, probe_col_idx=2),
            )
            plan = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_INNER, variant_hint=variant_hint, num_keys=3, keys=ks
            )
            res = TenzzaJoinResultDesc(
                capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
            )
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK and res.executed_variant == variant_hint
            cnt = int(res.out_match_count)
            got = sorted(
                zip(
                    gpu.download(d_po, cnt, np.int32).tolist(),
                    gpu.download(d_bo, cnt, np.int32).tolist(),
                )
            )
            exp = sorted(
                con.execute(
                    "SELECT pm.pid, bm.bid FROM pm INNER JOIN bm "
                    "ON pm.k0 = bm.k0 AND pm.k1 = bm.k1 AND pm.k2 = bm.k2"
                ).fetchall()
            )
            assert got == exp

            # IS NOT DISTINCT FROM on k0 (via spec flag) & k2 (via mask bit 2) -> NULL == NULL!
            ks_ndf = (TenzzaJoinKeySpec * 3)(
                TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, is_not_distinct_from=1),
                TenzzaJoinKeySpec(build_col_idx=1, probe_col_idx=1),
                TenzzaJoinKeySpec(build_col_idx=2, probe_col_idx=2),
            )
            plan_ndf = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_INNER,
                variant_hint=variant_hint,
                num_keys=3,
                is_not_distinct_from_mask=(1 << 2),
                keys=ks_ndf,
            )
            res_ndf = TenzzaJoinResultDesc(
                capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
            )
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan_ndf), ctypes.byref(res_ndf), 0
            )
            assert rc == TENZZA_JOIN_OK
            cnt = int(res_ndf.out_match_count)
            got_ndf = sorted(
                zip(
                    gpu.download(d_po, cnt, np.int32).tolist(),
                    gpu.download(d_bo, cnt, np.int32).tolist(),
                )
            )
            exp_ndf = sorted(
                con.execute(
                    "SELECT pm.pid, bm.bid FROM pm INNER JOIN bm "
                    "ON pm.k0 IS NOT DISTINCT FROM bm.k0 AND pm.k1 = bm.k1 "
                    "AND pm.k2 IS NOT DISTINCT FROM bm.k2"
                ).fetchall()
            )
            assert got_ndf == exp_ndf
            assert (4, 4) in got_ndf and (5, 5) in got_ndf
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 3. Heterogeneous String Encodings (Flat vs GlobalDict vs LocalDict vs FSST)
# ---------------------------------------------------------------------------


def test_heterogeneous_string_encodings_flat_dict_localdict_fsst(gpu: GpuRuntime) -> None:
    store = _get_store_fns(gpu)
    store["clear_all"]()
    con = duckdb.connect(config={"threads": "4"})
    try:
        b_rows = [
            "https://example.com/a",
            "https://example.com/b",
            "caf\u00e9-long-token",
            "",
            None,
            "https://example.com/a",
            "prefix00_unique",
        ]
        p_rows = [
            "https://example.com/b",
            "",
            None,
            "https://example.com/a",
            "missing-key",
            "caf\u00e9-long-token",
        ]
        con.execute("CREATE TABLE bs(bid INT, s VARCHAR)")
        con.executemany("INSERT INTO bs VALUES (?, ?)", [(i, v) for i, v in enumerate(b_rows)])
        con.execute("CREATE TABLE ps(pid INT, s VARCHAR)")
        con.executemany("INSERT INTO ps VALUES (?, ?)", [(i, v) for i, v in enumerate(p_rows)])
        exp_inner = sorted(con.execute("SELECT ps.pid, bs.bid FROM ps INNER JOIN bs ON ps.s = bs.s").fetchall())
        exp_ndf = sorted(
            con.execute("SELECT ps.pid, bs.bid FROM ps INNER JOIN bs ON ps.s IS NOT DISTINCT FROM bs.s").fetchall()
        )

        # Upload FSST single-seg native column for build
        fsst_syms = [b"https://", b"example.", b".com/", b"caf", b"\xc3\xa9", b"prefix00"]
        seg_fsst, _k_fsst = _encode_fsst_seg(0, b_rows, fsst_syms)
        ck_fsst = TenzzaColKey(table_hash=0xBEEF1001, row_count=len(b_rows), col_idx=0, _pad=0)
        assert store["upload_vnative"](ck_fsst, ctypes.byref(seg_fsst), 1, len(b_rows), 1) == 0
        v_fsst = TenzzaColumnView(
            row_count=len(b_rows),
            dtype=TENZZA_DTYPE_VARCHAR,
            storage_kind=TENZZA_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
            store_table_hash=0xBEEF1001,
            store_table_rows=len(b_rows),
            store_col_idx=0,
        )

        # Upload LocalDict single-seg native column for probe
        seg_ld, _k_ld = _encode_local_dict_seg(0, p_rows)
        ck_ld = TenzzaColKey(table_hash=0xBEEF1002, row_count=len(p_rows), col_idx=0, _pad=0)
        assert store["upload_vnative"](ck_ld, ctypes.byref(seg_ld), 1, len(p_rows), 1) == 0
        v_ld = TenzzaColumnView(
            row_count=len(p_rows),
            dtype=TENZZA_DTYPE_VARCHAR,
            storage_kind=TENZZA_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
            store_table_hash=0xBEEF1002,
            store_table_rows=len(p_rows),
            store_col_idx=0,
        )

        # Upload GlobalDict column for probe
        v_gdict = _upload_global_dict_col(store, 0xBEEF1003, 0, p_rows)

        # Upload multi-segment mixed native column (LocalDict + FSST) for build
        seg_m0, _km0 = _encode_local_dict_seg(0, b_rows[:3])
        seg_m1, _km1 = _encode_fsst_seg(3, b_rows[3:], fsst_syms)
        segs_m = (TenzzaVarcharNativeSegInput * 2)(seg_m0, seg_m1)
        ck_mix = TenzzaColKey(table_hash=0xBEEF1004, row_count=len(b_rows), col_idx=0, _pad=0)
        assert store["upload_vnative"](ck_mix, segs_m, 2, len(b_rows), 1) == 0
        v_mix = TenzzaColumnView(
            row_count=len(b_rows),
            dtype=TENZZA_DTYPE_VARCHAR,
            storage_kind=TENZZA_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
            store_table_hash=0xBEEF1004,
            store_table_rows=len(b_rows),
            store_col_idx=0,
        )

        with AllocPool(gpu) as pool:
            v_flat_p = make_flat_varchar_col(pool, p_rows)
            d_po = pool.alloc(128 * 4)
            d_bo = pool.alloc(128 * 4)

            pairs_to_test = [
                ("FSST_vs_Flat", v_fsst, v_flat_p),
                ("FSST_vs_LocalDict", v_fsst, v_ld),
                ("FSST_vs_GlobalDict", v_fsst, v_gdict),
                ("MixedMultiSeg_vs_GlobalDict", v_mix, v_gdict),
            ]
            for _label, bc, pc in pairs_to_test:
                bt, _bk = make_table([bc], len(b_rows))
                pt, _pk = make_table([pc], len(p_rows))
                for ndf, expected in ((0, exp_inner), (1, exp_ndf)):
                    ks = (TenzzaJoinKeySpec * 1)(
                        TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, is_not_distinct_from=ndf)
                    )
                    plan = TenzzaJoinPlanDesc(
                        join_kind=TENZZA_JOIN_INNER,
                        variant_hint=TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
                        num_keys=1,
                        keys=ks,
                    )
                    res = TenzzaJoinResultDesc(
                        capacity_pairs=128, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
                    )
                    rc = gpu.engine.tenzza_join_core_eval(
                        ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                    )
                    assert rc == TENZZA_JOIN_OK
                    cnt = int(res.out_match_count)
                    got = sorted(
                        zip(
                            gpu.download(d_po, cnt, np.int32).tolist(),
                            gpu.download(d_bo, cnt, np.int32).tolist(),
                        )
                    )
                    assert got == expected
    finally:
        store["clear_all"]()
        con.close()



# ---------------------------------------------------------------------------
# 5. J1 Direct-Bucket SMEM (2,500 rows) & J3 Large Scale Bounded Partitioning
# ---------------------------------------------------------------------------


def test_j1_2500_rows_smem_and_j3_large_scale_parity(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(42042)
    con = duckdb.connect(config={"threads": "4"})
    try:
        # 2,500 build rows (> 1024, <= 4096) exercises J1 2048-bucket SMEM broadcast path!
        b_k = rng.integers(0, 2200, size=2500, dtype=np.int64)
        p_k = rng.integers(0, 3000, size=12000, dtype=np.int64)

        con.execute("CREATE TABLE bs2(bid INT, k BIGINT)")
        con.execute("CREATE TABLE ps2(pid INT, k BIGINT)")
        con.register("b_df", {"bid": np.arange(len(b_k), dtype=np.int32), "k": b_k})
        con.register("p_df", {"pid": np.arange(len(p_k), dtype=np.int32), "k": p_k})
        con.execute("INSERT INTO bs2 SELECT bid, k FROM b_df")
        con.execute("INSERT INTO ps2 SELECT pid, k FROM p_df")

        exp_cnt, exp_sum = con.execute(
            "SELECT COUNT(*), SUM(CAST(ps2.pid AS BIGINT) * 10000 + bs2.bid) "
            "FROM ps2 INNER JOIN bs2 ON ps2.k = bs2.k"
        ).fetchone()

        with AllocPool(gpu) as pool:
            bt, _bk = make_table([make_fixed_col(pool, b_k, TENZZA_DTYPE_I64)], len(b_k))
            pt, _pk = make_table([make_fixed_col(pool, p_k, TENZZA_DTYPE_I64)], len(p_k))
            cap = int(exp_cnt) + 1024
            d_po = pool.alloc(cap * 4)
            d_bo = pool.alloc(cap * 4)
            ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            for vh, pbits in (
                (TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST, 0),
                (TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE, 0),
                (TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED, 6),
            ):
                plan = TenzzaJoinPlanDesc(
                    join_kind=TENZZA_JOIN_INNER,
                    variant_hint=vh,
                    num_keys=1,
                    partition_bits=pbits,
                    keys=ks,
                )
                res = TenzzaJoinResultDesc(
                    capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
                )
                rc = gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                )
                assert rc == TENZZA_JOIN_OK
                assert res.executed_variant == vh
                assert res.out_match_count == exp_cnt
                po = gpu.download(d_po, exp_cnt, np.int32).astype(np.int64)
                bo = gpu.download(d_bo, exp_cnt, np.int32).astype(np.int64)
                assert int((po * 10000 + bo).sum()) == int(exp_sum)
    finally:
        con.close()



@pytest.mark.parametrize("variant_hint", [TENZZA_JOIN_VARIANT_AUTO, TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE, TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED])
def test_mixed_i128_bool_f32_nan_negzero_keys_vs_duckdb(gpu: GpuRuntime, variant_hint: int) -> None:
    """Tests mixed 3-key join across I128 (large +/- >64-bit), BOOL, and F32 (NaN/-0.0/+inf)."""
    con = duckdb.connect(config={"threads": "4"})
    try:
        big_pos = (1 << 90) + 123456789
        big_neg = -((1 << 95) + 987654321)
        b_rows = [
            (big_pos, True, 0.0),
            (big_neg, False, float("nan")),
            (big_pos, True, float("inf")),
            (0, False, -0.0),
            (None, True, 1.0),
        ]
        p_rows = [
            (big_pos, True, -0.0),        # matches row 0 (-0.0 == +0.0)
            (big_neg, False, float("nan")),  # matches row 1 (NaN == NaN)
            (big_pos, False, 0.0),        # BOOL mismatch
            (big_pos, True, float("inf")),   # matches row 2
            (0, False, 0.0),              # matches row 3
            (None, True, 1.0),            # NULL key -> matches only under NDF
        ]
        con.execute("CREATE TABLE mb(bid INT, k0 HUGEINT, k1 BOOLEAN, k2 FLOAT)")
        con.executemany("INSERT INTO mb VALUES (?, ?, ?, ?)", [(i, *r) for i, r in enumerate(b_rows)])
        con.execute("CREATE TABLE mp(pid INT, k0 HUGEINT, k1 BOOLEAN, k2 FLOAT)")
        con.executemany("INSERT INTO mp VALUES (?, ?, ?, ?)", [(i, *r) for i, r in enumerate(p_rows)])

        with AllocPool(gpu) as pool:
            b_k0 = _pyints_to_i128_array([0 if r[0] is None else r[0] for r in b_rows])
            b_k0v = np.array([r[0] is not None for r in b_rows], dtype=np.bool_)
            b_k1 = np.array([1 if r[1] else 0 for r in b_rows], dtype=np.uint8)
            b_k2 = np.array([r[2] for r in b_rows], dtype=np.float32)

            p_k0 = _pyints_to_i128_array([0 if r[0] is None else r[0] for r in p_rows])
            p_k0v = np.array([r[0] is not None for r in p_rows], dtype=np.bool_)
            p_k1 = np.array([1 if r[1] else 0 for r in p_rows], dtype=np.uint8)
            p_k2 = np.array([r[2] for r in p_rows], dtype=np.float32)

            bt, _bk = make_table(
                [
                    make_fixed_col(pool, b_k0, TENZZA_DTYPE_I128, b_k0v),
                    make_fixed_col(pool, b_k1, TENZZA_DTYPE_BOOL),
                    make_fixed_col(pool, b_k2, TENZZA_DTYPE_F32),
                ],
                len(b_rows),
            )
            pt, _pk = make_table(
                [
                    make_fixed_col(pool, p_k0, TENZZA_DTYPE_I128, p_k0v),
                    make_fixed_col(pool, p_k1, TENZZA_DTYPE_BOOL),
                    make_fixed_col(pool, p_k2, TENZZA_DTYPE_F32),
                ],
                len(p_rows),
            )
            d_po = pool.alloc(64 * 4)
            d_bo = pool.alloc(64 * 4)

            for ndf_mask, sql in [
                (
                    0,
                    "SELECT mp.pid, mb.bid FROM mp INNER JOIN mb "
                    "ON mp.k0 = mb.k0 AND mp.k1 = mb.k1 AND mp.k2 = mb.k2",
                ),
                (
                    0b111,
                    "SELECT mp.pid, mb.bid FROM mp INNER JOIN mb "
                    "ON mp.k0 IS NOT DISTINCT FROM mb.k0 "
                    "AND mp.k1 IS NOT DISTINCT FROM mb.k1 "
                    "AND mp.k2 IS NOT DISTINCT FROM mb.k2",
                ),
            ]:
                ks = (TenzzaJoinKeySpec * 3)(
                    TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0),
                    TenzzaJoinKeySpec(build_col_idx=1, probe_col_idx=1),
                    TenzzaJoinKeySpec(build_col_idx=2, probe_col_idx=2),
                )
                plan = TenzzaJoinPlanDesc(
                    join_kind=TENZZA_JOIN_INNER,
                    variant_hint=variant_hint,
                    num_keys=3,
                    is_not_distinct_from_mask=ndf_mask,
                    keys=ks,
                )
                res = TenzzaJoinResultDesc(capacity_pairs=64, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
                rc = gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                )
                assert rc == TENZZA_JOIN_OK
                cnt = int(res.out_match_count)
                got = sorted(
                    zip(gpu.download(d_po, cnt, np.int32).tolist(), gpu.download(d_bo, cnt, np.int32).tolist())
                )
                assert got == sorted(con.execute(sql).fetchall())
    finally:
        con.close()


def test_auto_variant_selection_and_j3_tight_vram_budget(gpu: GpuRuntime) -> None:
    """Verifies AUTO chooses J1 for <=4096 rows, J2 for >4096 with ample VRAM budget,
    and J3_RADIX_PARTITIONED when vram_budget_bytes is tight."""
    rng = np.random.default_rng(314159)
    b_small = rng.integers(0, 1000, size=500, dtype=np.int64)
    b_big = rng.integers(0, 4000, size=5000, dtype=np.int64)
    p_k = rng.integers(0, 4500, size=2000, dtype=np.int64)

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.register("bb_df", {"k": b_big})
        con.register("pp_df", {"k": p_k})
        exp_cnt = con.execute("SELECT COUNT(*) FROM pp_df INNER JOIN bb_df ON pp_df.k = bb_df.k").fetchone()[0]

        with AllocPool(gpu) as pool:
            bt_s, _ks = make_table([make_fixed_col(pool, b_small, TENZZA_DTYPE_I64)], len(b_small))
            bt_b, _kb = make_table([make_fixed_col(pool, b_big, TENZZA_DTYPE_I64)], len(b_big))
            pt, _kp = make_table([make_fixed_col(pool, p_k, TENZZA_DTYPE_I64)], len(p_k))
            cap = int(exp_cnt) + 4096
            d_po = pool.alloc(cap * 4)
            d_bo = pool.alloc(cap * 4)
            ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            # 1. Small build -> AUTO selects J1
            plan1 = TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_INNER, variant_hint=TENZZA_JOIN_VARIANT_AUTO, num_keys=1, keys=ks)
            res1 = TenzzaJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            assert (
                gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(bt_s), ctypes.byref(pt), ctypes.byref(plan1), ctypes.byref(res1), 0
                )
                == TENZZA_JOIN_OK
            )
            assert res1.executed_variant == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST

            # 2. Big build, generous budget -> AUTO selects J2
            plan2 = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_INNER,
                variant_hint=TENZZA_JOIN_VARIANT_AUTO,
                num_keys=1,
                vram_budget_bytes=1 << 28,
                keys=ks,
            )
            res2 = TenzzaJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            assert (
                gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(bt_b), ctypes.byref(pt), ctypes.byref(plan2), ctypes.byref(res2), 0
                )
                == TENZZA_JOIN_OK
            )
            assert res2.executed_variant == TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
            assert res2.out_match_count == exp_cnt

            # 3. Big build, tight VRAM budget -> AUTO selects J3_RADIX_PARTITIONED with identical count!
            plan3 = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_INNER,
                variant_hint=TENZZA_JOIN_VARIANT_AUTO,
                num_keys=1,
                vram_budget_bytes=65536,
                keys=ks,
            )
            res3 = TenzzaJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            assert (
                gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(bt_b), ctypes.byref(pt), ctypes.byref(plan3), ctypes.byref(res3), 0
                )
                == TENZZA_JOIN_OK
            )
            assert res3.executed_variant == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED
            assert res3.out_match_count == exp_cnt
    finally:
        con.close()

