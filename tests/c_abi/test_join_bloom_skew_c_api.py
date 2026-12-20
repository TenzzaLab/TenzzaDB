# SPDX-License-Identifier: Apache-2.0
"""Bloom pushdown, residual predicates, computed expression join keys, MARK join
NULL semantics, and multi-way chained star/snowflake probes with zero-mat
Probe->Expr->Agg sinks C ABI tests.
"""

from __future__ import annotations

import ctypes
import math

import duckdb
import numpy as np
import pytest

from tests.c_abi.join_c_api_helpers import (
    I128_NP_DTYPE,
    TENZZA_AGG_OP_AVG,
    TENZZA_AGG_OP_COUNT,
    TENZZA_AGG_OP_COUNT_STAR,
    TENZZA_AGG_OP_MAX,
    TENZZA_AGG_OP_MIN,
    TENZZA_AGG_OP_SUM_F64,
    TENZZA_AGG_OP_SUM_I128,
    TENZZA_DTYPE_BOOL,
    TENZZA_DTYPE_F64,
    TENZZA_DTYPE_I32,
    TENZZA_DTYPE_I64,
    TENZZA_DTYPE_I128,
    TENZZA_DTYPE_VARCHAR,
    TENZZA_EOP_ADD,
    TENZZA_EOP_AND,
    TENZZA_EOP_CAST,
    TENZZA_EOP_COLUMN,
    TENZZA_EOP_CONSTANT,
    TENZZA_EOP_EQUAL,
    TENZZA_EOP_GREATER_THAN,
    TENZZA_EOP_LESS_THAN,
    TENZZA_EOP_MULTIPLY,
    TENZZA_EOP_SUBTRACT,
    TENZZA_JOIN_ANTI,
    TENZZA_JOIN_ERR_BUFFER_TOO_SMALL,
    TENZZA_JOIN_ERR_EXPR_OVERFLOW,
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
    AllocPool,
    GpuRuntime,
    TenzzaAggKeySpec,
    TenzzaAggPlanDesc,
    TenzzaAggResultDesc,
    TenzzaAggSpec,
    TenzzaColumnView,
    TenzzaExprInstr,
    TenzzaJoinBloomFilterHandle,
    TenzzaJoinKeySpec,
    TenzzaJoinPlanDesc,
    TenzzaJoinResultDesc,
    TenzzaTableDesc,
    assert_tail_bits_zero,
    build_i64_bloom_host,
    i128_array_to_pyints,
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
# 4. Residual Non-Equi Predicate, Overflow, Computed Expr Keys, & Bloom Pushdown
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_hint",
    [
        TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
        TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_residual_predicate_and_overflow_and_bloom_pushdown(gpu: GpuRuntime, variant_hint: int) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Build: (col0=k, col1=bv); Probe: (col0=k, col1=pv)
        # Combined cols for residual: [0]=b.k, [1]=b.bv, [2]=p.k, [3]=p.pv
        b_k = np.array([10, 10, 10, 20, 20, 30], dtype=np.int64)
        b_v = np.array([5, 15, 25, 10, 50, 100], dtype=np.int64)
        p_k = np.array([10, 20, 30, 5, 999, 10], dtype=np.int64)
        p_v = np.array([20, 30, 50, 10, 10, 10], dtype=np.int64)

        con.execute("CREATE TABLE br(bid INT, k BIGINT, bv BIGINT)")
        con.executemany("INSERT INTO br VALUES (?, ?, ?)", [(i, int(b_k[i]), int(b_v[i])) for i in range(len(b_k))])
        con.execute("CREATE TABLE pr(pid INT, k BIGINT, pv BIGINT)")
        con.executemany("INSERT INTO pr VALUES (?, ?, ?)", [(i, int(p_k[i]), int(p_v[i])) for i in range(len(p_k))])

        # Residual predicate: b.bv < p.pv  (col[1] < col[3])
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

        bloom_words, mn, mx, has_zm = build_i64_bloom_host(b_k, None, num_blocks=8)

        with AllocPool(gpu) as pool:
            bt, _bk = make_table(
                [make_fixed_col(pool, b_k, TENZZA_DTYPE_I64), make_fixed_col(pool, b_v, TENZZA_DTYPE_I64)],
                len(b_k),
            )
            pt, _pk = make_table(
                [make_fixed_col(pool, p_k, TENZZA_DTYPE_I64), make_fixed_col(pool, p_v, TENZZA_DTYPE_I64)],
                len(p_k),
            )
            d_bwords = pool.upload(bloom_words)
            bloom_h = TenzzaJoinBloomFilterHandle(
                d_bloom_words=d_bwords,
                num_blocks=8,
                build_row_count=len(b_k),
                has_i64_zonemap=1 if has_zm else 0,
                min_i64=mn,
                max_i64=mx,
                device_id=0,
            )

            d_po = pool.alloc(128 * 4)
            d_bo = pool.alloc(128 * 4)
            ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            for kind, sql in [
                (TENZZA_JOIN_INNER, "SELECT pr.pid, br.bid FROM pr INNER JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
                (TENZZA_JOIN_LEFT, "SELECT pr.pid, br.bid FROM pr LEFT JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
                (TENZZA_JOIN_RIGHT, "SELECT pr.pid, br.bid FROM pr RIGHT JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
                (TENZZA_JOIN_SEMI, "SELECT pr.pid, 0 FROM pr SEMI JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
                (TENZZA_JOIN_ANTI, "SELECT pr.pid, -1 FROM pr ANTI JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
            ]:
                plan = TenzzaJoinPlanDesc(
                    join_kind=kind,
                    variant_hint=variant_hint,
                    num_keys=1,
                    keys=ks,
                    residual_expr_or_null=ctypes.pointer(res_prog),
                    bloom_pushdown_or_null=ctypes.pointer(bloom_h),
                )
                res = TenzzaJoinResultDesc(
                    capacity_pairs=128, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
                )
                rc = gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                )
                assert rc == TENZZA_JOIN_OK
                assert res.bloom_pruned_rows >= 2  # keys 5 (<10) and 999 (>30) pruned!
                cnt = int(res.out_match_count)
                got = sorted(
                    zip(
                        gpu.download(d_po, cnt, np.int32).tolist(),
                        gpu.download(d_bo, cnt, np.int32).tolist(),
                    )
                )
                exp = sorted(
                    (-1 if r[0] is None else r[0], -1 if r[1] is None else r[1])
                    for r in con.execute(sql).fetchall()
                )
                if kind == TENZZA_JOIN_SEMI:
                    assert [p for p, _ in got] == [p for p, _ in exp]
                else:
                    assert got == exp

            # Residual checked I64 overflow -> TENZZA_JOIN_ERR_EXPR_OVERFLOW (-8)!
            b_ov = np.array([10], dtype=np.int64)
            b_big = np.array([np.iinfo(np.int64).max], dtype=np.int64)
            p_ov = np.array([10], dtype=np.int64)
            p_one = np.array([1], dtype=np.int64)
            bt_ov, _k1 = make_table(
                [make_fixed_col(pool, b_ov, TENZZA_DTYPE_I64), make_fixed_col(pool, b_big, TENZZA_DTYPE_I64)], 1
            )
            pt_ov, _k2 = make_table(
                [make_fixed_col(pool, p_ov, TENZZA_DTYPE_I64), make_fixed_col(pool, p_one, TENZZA_DTYPE_I64)], 1
            )
            ovf_prog = make_expr_program(
                [
                    TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=1, result_type=TENZZA_DTYPE_I64),
                    TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TENZZA_DTYPE_I64),
                    TenzzaExprInstr(
                        opcode=TENZZA_EOP_ADD, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_I64, flags=2
                    ),
                    TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=3, result_type=TENZZA_DTYPE_I64, imm_i64=0),
                    TenzzaExprInstr(
                        opcode=TENZZA_EOP_GREATER_THAN,
                        dst_reg=4,
                        src0_reg=2,
                        src1_reg=3,
                        result_type=TENZZA_DTYPE_BOOL,
                    ),
                ],
                output_reg=4,
                output_dtype=TENZZA_DTYPE_BOOL,
                num_inputs=4,
            )
            plan_ov = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_INNER,
                variant_hint=variant_hint,
                num_keys=1,
                keys=ks,
                residual_expr_or_null=ctypes.pointer(ovf_prog),
            )
            res_ov = TenzzaJoinResultDesc(
                capacity_pairs=16, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
            )
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(bt_ov), ctypes.byref(pt_ov), ctypes.byref(plan_ov), ctypes.byref(res_ov), 0
            )
            assert rc == TENZZA_JOIN_ERR_EXPR_OVERFLOW
    finally:
        con.close()


def test_computed_expr_join_key_vs_duckdb(gpu: GpuRuntime) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Join on (probe.x * 2 + 1) = build.y
        b_y = np.array([3, 7, 11, 15, 21], dtype=np.int64)
        p_x = np.array([1, 2, 3, 5, 7, 10], dtype=np.int64)
        con.execute("CREATE TABLE be(bid INT, y BIGINT)")
        con.executemany("INSERT INTO be VALUES (?, ?)", [(i, int(v)) for i, v in enumerate(b_y)])
        con.execute("CREATE TABLE pe(pid INT, x BIGINT)")
        con.executemany("INSERT INTO pe VALUES (?, ?)", [(i, int(v)) for i, v in enumerate(p_x)])

        probe_key_expr = make_expr_program(
            [
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=0, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=1, result_type=TENZZA_DTYPE_I64, imm_i64=2),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_I64
                ),
                TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=3, result_type=TENZZA_DTYPE_I64, imm_i64=1),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_ADD, dst_reg=4, src0_reg=2, src1_reg=3, result_type=TENZZA_DTYPE_I64
                ),
            ],
            output_reg=4,
            output_dtype=TENZZA_DTYPE_I64,
            num_inputs=1,
        )

        with AllocPool(gpu) as pool:
            bt, _bk = make_table([make_fixed_col(pool, b_y, TENZZA_DTYPE_I64)], len(b_y))
            pt, _pk = make_table([make_fixed_col(pool, p_x, TENZZA_DTYPE_I64)], len(p_x))
            d_po = pool.alloc(64 * 4)
            d_bo = pool.alloc(64 * 4)
            ks = (TenzzaJoinKeySpec * 1)(
                TenzzaJoinKeySpec(
                    build_col_idx=0,
                    probe_col_idx=0,
                    has_expr_key=1,
                    build_expr_or_null=None,
                    probe_expr_or_null=ctypes.pointer(probe_key_expr),
                )
            )
            plan = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_INNER, variant_hint=TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE, num_keys=1, keys=ks
            )
            res = TenzzaJoinResultDesc(
                capacity_pairs=64, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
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
            exp = sorted(
                con.execute("SELECT pe.pid, be.bid FROM pe INNER JOIN be ON (pe.x * 2 + 1) = be.y").fetchall()
            )
            assert got == exp
    finally:
        con.close()



# ---------------------------------------------------------------------------
# 6. Zero-Materialization Probe->Expr->Agg Sink (J1/J2/J3 + 4-Way Star Chained!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_hint",
    [
        TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
        TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_zero_mat_probe_expr_agg_ungrouped_and_grouped(gpu: GpuRuntime, variant_hint: int) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Build: [0]=k (I64), [1]=cat (I32), [2]=weight (I64)
        # Probe: [3]=k (I64), [4]=qty (I64), [5]=price (F64)
        b_k = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        b_cat = np.array([10, 20, 10, 30, 20], dtype=np.int32)
        b_w = np.array([2, 3, 5, 7, 11], dtype=np.int64)

        rng = np.random.default_rng(777)
        n_p = 400
        p_k = rng.integers(1, 7, size=n_p, dtype=np.int64)  # key 6 unmatched
        p_qty = rng.integers(-50, 200, size=n_p, dtype=np.int64)
        p_price = rng.uniform(1.0, 50.0, size=n_p).astype(np.float64)

        con.execute("CREATE TABLE zb(k BIGINT, cat INT, w BIGINT)")
        con.execute("CREATE TABLE zp(k BIGINT, qty BIGINT, price DOUBLE)")
        con.register("zb_df", {"k": b_k, "cat": b_cat, "w": b_w})
        con.register("zp_df", {"k": p_k, "qty": p_qty, "price": p_price})
        con.execute("INSERT INTO zb SELECT * FROM zb_df")
        con.execute("INSERT INTO zp SELECT * FROM zp_df")

        # Agg input expr: b.w * p.qty  (combined cols [2] * [4])
        mul_expr = make_expr_program(
            [
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=2, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=4, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_I64
                ),
            ],
            output_reg=2,
            output_dtype=TENZZA_DTYPE_I64,
            num_inputs=6,
        )

        with AllocPool(gpu) as pool:
            bt, _bk = make_table(
                [
                    make_fixed_col(pool, b_k, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, b_cat, TENZZA_DTYPE_I32),
                    make_fixed_col(pool, b_w, TENZZA_DTYPE_I64),
                ],
                len(b_k),
            )
            pt, _pk = make_table(
                [
                    make_fixed_col(pool, p_k, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, p_qty, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, p_price, TENZZA_DTYPE_F64),
                ],
                n_p,
            )

            # Grouped by zb.cat (combined col 1): COUNT(*), SUM_I128(b.w * p.qty), SUM_F64(p.price), MIN(p.qty), MAX(p.qty)
            g_cap = 16
            d_kout = pool.alloc(g_cap * 4)
            d_kvb = pool.alloc(8)
            d_a0 = pool.alloc(g_cap * 8)
            d_a1 = pool.alloc(g_cap * 16)
            d_a2 = pool.alloc(g_cap * 8)
            d_a3 = pool.alloc(g_cap * 8)
            d_a4 = pool.alloc(g_cap * 8)
            d_avb = [pool.alloc(8) for _ in range(5)]

            out_kcols = (TenzzaColumnView * 1)(
                TenzzaColumnView(d_data=d_kout, d_valid_bits=d_kvb, dtype=TENZZA_DTYPE_I32)
            )
            out_acols = (TenzzaColumnView * 5)(
                TenzzaColumnView(d_data=d_a0, d_valid_bits=d_avb[0], dtype=TENZZA_DTYPE_I64),
                TenzzaColumnView(d_data=d_a1, d_valid_bits=d_avb[1], dtype=TENZZA_DTYPE_I128),
                TenzzaColumnView(d_data=d_a2, d_valid_bits=d_avb[2], dtype=TENZZA_DTYPE_F64),
                TenzzaColumnView(d_data=d_a3, d_valid_bits=d_avb[3], dtype=TENZZA_DTYPE_I64),
                TenzzaColumnView(d_data=d_a4, d_valid_bits=d_avb[4], dtype=TENZZA_DTYPE_I64),
            )
            g_keys = (TenzzaAggKeySpec * 1)(TenzzaAggKeySpec(col_idx=1))
            g_aggs = (TenzzaAggSpec * 5)(
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(
                    agg_op=TENZZA_AGG_OP_SUM_I128,
                    has_expr_input=1,
                    expr_input_or_null=ctypes.pointer(mul_expr),
                ),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_F64, value_col_idx=5),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=4),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=4),
            )
            agg_plan = TenzzaAggPlanDesc(num_keys=1, num_aggs=5, keys=g_keys, aggs=g_aggs)
            agg_res = TenzzaAggResultDesc(
                capacity_groups=g_cap, out_key_cols=out_kcols, out_agg_cols=out_acols
            )

            ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))
            plan = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_INNER,
                variant_hint=variant_hint,
                num_keys=1,
                keys=ks,
                enable_zero_mat_agg_sink=1,
                chained_agg_plan_or_null=ctypes.pointer(agg_plan),
            )
            # Zero-materialization: d_probe_row_ids_out and d_build_row_ids_out are NULL!
            res = TenzzaJoinResultDesc(
                capacity_pairs=0,
                d_probe_row_ids_out=None,
                d_build_row_ids_out=None,
                chained_agg_result_or_null=ctypes.pointer(agg_res),
            )
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            assert res.executed_variant == variant_hint
            ng = int(agg_res.out_num_groups)
            assert ng == 3

            got_k = gpu.download(d_kout, ng, np.int32).tolist()
            got_c = gpu.download(d_a0, ng, np.int64).tolist()
            got_s128 = i128_array_to_pyints(gpu.download(d_a1, ng, I128_NP_DTYPE))
            got_sf64 = gpu.download(d_a2, ng, np.float64).tolist()
            got_mn = gpu.download(d_a3, ng, np.int64).tolist()
            got_mx = gpu.download(d_a4, ng, np.int64).tolist()
            got_map = {
                got_k[i]: (got_c[i], got_s128[i], got_sf64[i], got_mn[i], got_mx[i])
                for i in range(ng)
            }

            exp_rows = con.execute(
                "SELECT zb.cat, COUNT(*), SUM(zb.w * zp.qty), SUM(zp.price), MIN(zp.qty), MAX(zp.qty) "
                "FROM zp INNER JOIN zb ON zp.k = zb.k GROUP BY zb.cat"
            ).fetchall()
            assert len(exp_rows) == ng
            for cat, ec, es128, esf64, emn, emx in exp_rows:
                gc, gs128, gsf64, gmn, gmx = got_map[cat]
                assert gc == ec
                assert gs128 == int(es128)
                assert math.isclose(gsf64, esf64, rel_tol=1e-11, abs_tol=1e-9)
                assert gmn == emn
                assert gmx == emx
    finally:
        con.close()


def test_j2_4way_star_chained_probe_with_zero_mat_agg_sink(gpu: GpuRuntime) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        rng = np.random.default_rng(202612)
        # 4 dimension build tables (each 2 cols: [key, attr]) -> combined indices:
        #   dim0: [0]=d0_k (I64), [1]=region (VARCHAR)
        #   dim1: [2]=d1_k (I64), [3]=mult1 (I64)
        #   dim2: [4]=d2_k (I64), [5]=bonus2 (I64)
        #   dim3: [6]=d3_k (I64), [7]=rate3 (F64)
        # Probe fact table (6 cols):
        #   fact: [8]=fk0, [9]=fk1, [10]=fk2, [11]=fk3, [12]=amount (I64), [13]=score (F64)
        d0_k = np.arange(1, 9, dtype=np.int64)
        d0_reg = ["NORTH", "SOUTH", "EAST", "WEST", "NORTH", "SOUTH", "EAST", "WEST"]
        d1_k = np.arange(1, 11, dtype=np.int64)
        d1_m = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.int64)
        d2_k = np.arange(1, 7, dtype=np.int64)
        d2_b = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
        d3_k = np.arange(1, 6, dtype=np.int64)
        d3_r = np.array([1.25, 1.5, 2.0, 0.75, 1.1], dtype=np.float64)

        n_fact = 5000
        fk0 = rng.integers(1, 11, size=n_fact, dtype=np.int64)
        fk1 = rng.integers(1, 13, size=n_fact, dtype=np.int64)
        fk2 = rng.integers(1, 9, size=n_fact, dtype=np.int64)
        fk3 = rng.integers(1, 7, size=n_fact, dtype=np.int64)
        amt = rng.integers(1, 500, size=n_fact, dtype=np.int64)
        score = rng.uniform(0.5, 100.0, size=n_fact).astype(np.float64)

        con.execute("CREATE TABLE d0(k BIGINT, reg VARCHAR)")
        con.executemany("INSERT INTO d0 VALUES (?, ?)", [(int(d0_k[i]), d0_reg[i]) for i in range(len(d0_k))])
        con.execute("CREATE TABLE d1(k BIGINT, m BIGINT)")
        con.executemany("INSERT INTO d1 VALUES (?, ?)", [(int(d1_k[i]), int(d1_m[i])) for i in range(len(d1_k))])
        con.execute("CREATE TABLE d2(k BIGINT, b BIGINT)")
        con.executemany("INSERT INTO d2 VALUES (?, ?)", [(int(d2_k[i]), int(d2_b[i])) for i in range(len(d2_k))])
        con.execute("CREATE TABLE d3(k BIGINT, r DOUBLE)")
        con.executemany("INSERT INTO d3 VALUES (?, ?)", [(int(d3_k[i]), float(d3_r[i])) for i in range(len(d3_k))])
        con.register(
            "fact_df",
            {"fk0": fk0, "fk1": fk1, "fk2": fk2, "fk3": fk3, "amt": amt, "score": score},
        )
        con.execute("CREATE TABLE fact AS SELECT * FROM fact_df")

        # Computed revenue expr over combined cols: fact.amt * d1.m + d2.b  (col[12]*col[3] + col[5])
        rev_expr = make_expr_program(
            [
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=12, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_I64
                ),
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=3, src0_reg=5, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_ADD, dst_reg=4, src0_reg=2, src1_reg=3, result_type=TENZZA_DTYPE_I64
                ),
            ],
            output_reg=4,
            output_dtype=TENZZA_DTYPE_I64,
            num_inputs=14,
        )
        # Computed weighted score expr: fact.score * d3.r  (col[13] * col[7])
        wscore_expr = make_expr_program(
            [
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=13, result_type=TENZZA_DTYPE_F64),
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=7, result_type=TENZZA_DTYPE_F64),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_F64
                ),
            ],
            output_reg=2,
            output_dtype=TENZZA_DTYPE_F64,
            num_inputs=14,
        )

        with AllocPool(gpu) as pool:
            t0, _k0 = make_table(
                [make_fixed_col(pool, d0_k, TENZZA_DTYPE_I64), make_flat_varchar_col(pool, d0_reg)], len(d0_k)
            )
            t1, _k1 = make_table(
                [make_fixed_col(pool, d1_k, TENZZA_DTYPE_I64), make_fixed_col(pool, d1_m, TENZZA_DTYPE_I64)],
                len(d1_k),
            )
            t2, _k2 = make_table(
                [make_fixed_col(pool, d2_k, TENZZA_DTYPE_I64), make_fixed_col(pool, d2_b, TENZZA_DTYPE_I64)],
                len(d2_k),
            )
            t3, _k3 = make_table(
                [make_fixed_col(pool, d3_k, TENZZA_DTYPE_I64), make_fixed_col(pool, d3_r, TENZZA_DTYPE_F64)],
                len(d3_k),
            )
            build_arr = (TenzzaTableDesc * 4)(t0, t1, t2, t3)

            fact_tbl, _kf = make_table(
                [
                    make_fixed_col(pool, fk0, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, fk1, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, fk2, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, fk3, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, amt, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, score, TENZZA_DTYPE_F64),
                ],
                n_fact,
            )

            # Group by d0.reg (VARCHAR, combined col 1)!
            g_cap = 16
            d_kchars = pool.alloc(1024)
            d_koffs = pool.alloc((g_cap + 1) * 4)
            d_klens = pool.alloc(g_cap * 4)
            d_kvb = pool.alloc(8)
            d_cnt = pool.alloc(g_cap * 8)
            d_rev = pool.alloc(g_cap * 16)
            d_wsc = pool.alloc(g_cap * 8)
            d_avb = [pool.alloc(8) for _ in range(3)]

            out_kcols = (TenzzaColumnView * 1)(
                TenzzaColumnView(
                    d_data=d_kchars,
                    d_offs=d_koffs,
                    d_lens=d_klens,
                    d_valid_bits=d_kvb,
                    byte_count=1024,
                    dtype=TENZZA_DTYPE_VARCHAR,
                )
            )
            out_acols = (TenzzaColumnView * 3)(
                TenzzaColumnView(d_data=d_cnt, d_valid_bits=d_avb[0], dtype=TENZZA_DTYPE_I64),
                TenzzaColumnView(d_data=d_rev, d_valid_bits=d_avb[1], dtype=TENZZA_DTYPE_I128),
                TenzzaColumnView(d_data=d_wsc, d_valid_bits=d_avb[2], dtype=TENZZA_DTYPE_F64),
            )
            g_keys = (TenzzaAggKeySpec * 1)(TenzzaAggKeySpec(col_idx=1))
            g_aggs = (TenzzaAggSpec * 3)(
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(
                    agg_op=TENZZA_AGG_OP_SUM_I128,
                    has_expr_input=1,
                    expr_input_or_null=ctypes.pointer(rev_expr),
                ),
                TenzzaAggSpec(
                    agg_op=TENZZA_AGG_OP_SUM_F64,
                    has_expr_input=1,
                    expr_input_or_null=ctypes.pointer(wscore_expr),
                ),
            )
            agg_plan = TenzzaAggPlanDesc(num_keys=1, num_aggs=3, keys=g_keys, aggs=g_aggs)
            agg_res = TenzzaAggResultDesc(
                capacity_groups=g_cap, out_key_cols=out_kcols, out_agg_cols=out_acols
            )

            ks_list = [
                (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=s))
                for s in range(4)
            ]
            stage_plans = (TenzzaJoinPlanDesc * 4)(
                TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_INNER, num_keys=1, keys=ks_list[0]),
                TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_INNER, num_keys=1, keys=ks_list[1]),
                TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_INNER, num_keys=1, keys=ks_list[2]),
                TenzzaJoinPlanDesc(
                    join_kind=TENZZA_JOIN_INNER,
                    num_keys=1,
                    keys=ks_list[3],
                    enable_zero_mat_agg_sink=1,
                    chained_agg_plan_or_null=ctypes.pointer(agg_plan),
                ),
            )
            res = TenzzaJoinResultDesc(
                capacity_pairs=0,
                d_probe_row_ids_out=None,
                d_build_row_ids_out=None,
                chained_agg_result_or_null=ctypes.pointer(agg_res),
            )
            rc = gpu.engine.tenzza_join_chained_probe(
                build_arr, 4, ctypes.byref(fact_tbl), stage_plans, ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            assert res.executed_variant == TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
            ng = int(agg_res.out_num_groups)
            assert ng == 4

            offs = gpu.download(d_koffs, ng + 1, np.uint32)
            raw_chars = gpu.download(d_kchars, int(offs[ng]), np.uint8).tobytes()
            got_regs = [raw_chars[int(offs[i]) : int(offs[i + 1])].decode("utf-8") for i in range(ng)]
            got_cnt = gpu.download(d_cnt, ng, np.int64).tolist()
            got_rev = i128_array_to_pyints(gpu.download(d_rev, ng, I128_NP_DTYPE))
            got_wsc = gpu.download(d_wsc, ng, np.float64).tolist()
            got_map = {got_regs[i]: (got_cnt[i], got_rev[i], got_wsc[i]) for i in range(ng)}

            exp_rows = con.execute(
                "SELECT d0.reg, COUNT(*), SUM(fact.amt * d1.m + d2.b), SUM(fact.score * d3.r) "
                "FROM fact "
                "INNER JOIN d0 ON fact.fk0 = d0.k "
                "INNER JOIN d1 ON fact.fk1 = d1.k "
                "INNER JOIN d2 ON fact.fk2 = d2.k "
                "INNER JOIN d3 ON fact.fk3 = d3.k "
                "GROUP BY d0.reg"
            ).fetchall()
            assert len(exp_rows) == ng
            assert res.out_match_count == sum(r[1] for r in exp_rows)
            for reg, ec, erev, ewsc in exp_rows:
                gc, grev, gwsc = got_map[reg]
                assert gc == ec
                assert grev == int(erev)
                assert math.isclose(gwsc, ewsc, rel_tol=1e-10, abs_tol=1e-8)
    finally:
        con.close()


def _pyints_to_i128_array(vals: list[int]) -> np.ndarray:
    arr = np.empty(len(vals), dtype=I128_NP_DTYPE)
    for i, v in enumerate(vals):
        lo = v & 0xFFFFFFFFFFFFFFFF
        hi = v >> 64
        arr[i]["lo"] = np.uint64(lo)
        arr[i]["hi"] = np.int64(hi)
    return arr


def test_zero_mat_ungrouped_nonempty_and_empty_join_agg(gpu: GpuRuntime) -> None:
    """Verifies ungrouped (num_keys=0) zero-mat agg sink (COUNT*, COUNT, SUM_I128,
    SUM_F64, AVG, MIN, MAX) on both matching joins and 0-match / empty-build joins."""
    con = duckdb.connect(config={"threads": "4"})
    try:
        b_k = np.array([10, 20, 30], dtype=np.int64)
        p_k = np.array([10, 20, 20, 99], dtype=np.int64)
        p_val_i64 = np.array([100, 0, -40, 999], dtype=np.int64)
        p_val_valid = np.array([True, False, True, True], dtype=np.bool_)  # row 1 has NULL value!
        p_val_f64 = np.array([1.5, 0.0, 2.5, 99.0], dtype=np.float64)

        con.execute("CREATE TABLE ub(k BIGINT)")
        con.executemany("INSERT INTO ub VALUES (?)", [(int(v),) for v in b_k])
        con.execute("CREATE TABLE up(k BIGINT, vi BIGINT, vf DOUBLE)")
        con.executemany(
            "INSERT INTO up VALUES (?, ?, ?)",
            [
                (int(p_k[i]), None if not p_val_valid[i] else int(p_val_i64[i]), None if not p_val_valid[i] else float(p_val_f64[i]))
                for i in range(len(p_k))
            ],
        )

        with AllocPool(gpu) as pool:
            bt, _bk = make_table([make_fixed_col(pool, b_k, TENZZA_DTYPE_I64)], len(b_k))
            bt_nomatch, _bkn = make_table(
                [make_fixed_col(pool, np.array([777, 888], dtype=np.int64), TENZZA_DTYPE_I64)], 2
            )
            bt_empty, _bke = make_table(
                [make_fixed_col(pool, np.empty(0, dtype=np.int64), TENZZA_DTYPE_I64)], 0
            )
            pt, _pk = make_table(
                [
                    make_fixed_col(pool, p_k, TENZZA_DTYPE_I64),
                    make_fixed_col(pool, p_val_i64, TENZZA_DTYPE_I64, p_val_valid),
                    make_fixed_col(pool, p_val_f64, TENZZA_DTYPE_F64, p_val_valid),
                ],
                len(p_k),
            )

            # Combined cols: [0]=ub.k, [1]=up.k, [2]=up.vi, [3]=up.vf
            d_outs = [
                pool.alloc(8),   # COUNT(*) -> I64
                pool.alloc(8),   # COUNT(up.vi) -> I64
                pool.alloc(16),  # SUM_I128(up.vi) -> I128
                pool.alloc(8),   # SUM_F64(up.vf) -> F64
                pool.alloc(8),   # AVG(up.vf) -> F64
                pool.alloc(8),   # MIN(up.vi) -> I64
                pool.alloc(8),   # MAX(up.vi) -> I64
            ]
            d_vbs = [pool.alloc(8, fill_byte=0xAA) for _ in range(7)]
            out_acols = (TenzzaColumnView * 7)(
                TenzzaColumnView(d_data=d_outs[0], d_valid_bits=d_vbs[0], dtype=TENZZA_DTYPE_I64),
                TenzzaColumnView(d_data=d_outs[1], d_valid_bits=d_vbs[1], dtype=TENZZA_DTYPE_I64),
                TenzzaColumnView(d_data=d_outs[2], d_valid_bits=d_vbs[2], dtype=TENZZA_DTYPE_I128),
                TenzzaColumnView(d_data=d_outs[3], d_valid_bits=d_vbs[3], dtype=TENZZA_DTYPE_F64),
                TenzzaColumnView(d_data=d_outs[4], d_valid_bits=d_vbs[4], dtype=TENZZA_DTYPE_F64),
                TenzzaColumnView(d_data=d_outs[5], d_valid_bits=d_vbs[5], dtype=TENZZA_DTYPE_I64),
                TenzzaColumnView(d_data=d_outs[6], d_valid_bits=d_vbs[6], dtype=TENZZA_DTYPE_I64),
            )
            g_aggs = (TenzzaAggSpec * 7)(
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_F64, value_col_idx=3),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=3),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=2),
            )
            agg_plan = TenzzaAggPlanDesc(num_keys=0, num_aggs=7, keys=None, aggs=g_aggs)
            ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            def run_ungrouped(build_tbl):
                agg_res = TenzzaAggResultDesc(capacity_groups=1, out_key_cols=None, out_agg_cols=out_acols)
                plan = TenzzaJoinPlanDesc(
                    join_kind=TENZZA_JOIN_INNER,
                    variant_hint=TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
                    num_keys=1,
                    keys=ks,
                    enable_zero_mat_agg_sink=1,
                    chained_agg_plan_or_null=ctypes.pointer(agg_plan),
                )
                res = TenzzaJoinResultDesc(
                    capacity_pairs=0,
                    d_probe_row_ids_out=None,
                    d_build_row_ids_out=None,
                    chained_agg_result_or_null=ctypes.pointer(agg_res),
                )
                rc = gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(build_tbl), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                )
                assert rc == TENZZA_JOIN_OK
                assert agg_res.out_num_groups == 1
                valids = []
                for vb_ptr in d_vbs:
                    w = gpu.download(vb_ptr, 1, np.uint64)
                    assert_tail_bits_zero(w, 1)
                    valids.append(bool(unpack_validity(w, 1)[0]))
                vals = [
                    int(gpu.download(d_outs[0], 1, np.int64)[0]),
                    int(gpu.download(d_outs[1], 1, np.int64)[0]),
                    i128_array_to_pyints(gpu.download(d_outs[2], 1, I128_NP_DTYPE))[0],
                    float(gpu.download(d_outs[3], 1, np.float64)[0]),
                    float(gpu.download(d_outs[4], 1, np.float64)[0]),
                    int(gpu.download(d_outs[5], 1, np.int64)[0]),
                    int(gpu.download(d_outs[6], 1, np.int64)[0]),
                ]
                return [vals[i] if valids[i] else None for i in range(7)]

            # Case 1: non-empty matching join (3 matched rows, 2 non-null values)
            got = run_ungrouped(bt)
            exp = list(
                con.execute(
                    "SELECT COUNT(*), COUNT(up.vi), SUM(up.vi), SUM(up.vf), AVG(up.vf), MIN(up.vi), MAX(up.vi) "
                    "FROM up INNER JOIN ub ON up.k = ub.k"
                ).fetchone()
            )
            assert got[0] == exp[0] and got[1] == exp[1] and got[2] == int(exp[2])
            assert math.isclose(got[3], exp[3], rel_tol=1e-12)
            assert math.isclose(got[4], exp[4], rel_tol=1e-12)
            assert got[5] == exp[5] and got[6] == exp[6]

            # Case 2 & 3: 0-match join AND empty-build join -> 1 group with COUNT*=0, COUNT=0, others NULL!
            for zero_bt in (bt_nomatch, bt_empty):
                got_empty = run_ungrouped(zero_bt)
                assert got_empty == [0, 0, None, None, None, None, None]
    finally:
        con.close()


def test_chained_3way_snowflake_and_single_multi_match(gpu: GpuRuntime) -> None:
    """Tests 3-way snowflake chained join (stage 1 probes via dim0, stage 2 probes via dim1)
    and SINGLE multi-match (-5) propagation inside tenzza_join_chained_probe."""
    con = duckdb.connect(config={"threads": "4"})
    try:
        # dim0: [0]=k0, [1]=fk1   (combined cols 0, 1)
        # dim1: [0]=k1, [1]=fk2   (combined cols 2, 3)
        # dim2: [0]=k2, [1]=tag   (combined cols 4, 5)
        # fact: [0]=fk0, [1]=val  (combined cols 6, 7)
        # Snowflake probe_col_idx convention:
        #   < fact.num_cols (2): reads fact[probe_col_idx]
        #   >= fact.num_cols (2): reads earlier build cols[probe_col_idx - 2]
        #     stage 0: probe_col_idx = 0 -> fact.fk0
        #     stage 1: probe_col_idx = 2 + 1 = 3 -> dim0.fk1
        #     stage 2: probe_col_idx = 2 + 3 = 5 -> dim1.fk2
        d0_k0 = np.array([1, 2, 3, 4], dtype=np.int64)
        d0_fk1 = np.array([10, 20, 30, 99], dtype=np.int64)
        d1_k1 = np.array([10, 20, 30], dtype=np.int64)
        d1_fk2 = np.array([100, 200, 100], dtype=np.int64)
        d2_k2 = np.array([100, 200], dtype=np.int64)
        d2_tag = np.array([7, 13], dtype=np.int64)
        f_fk0 = np.array([1, 2, 3, 4, 5, 1, 2], dtype=np.int64)
        f_val = np.array([10, 20, 30, 40, 50, 60, 70], dtype=np.int64)

        con.execute("CREATE TABLE s_d0(k0 BIGINT, fk1 BIGINT)")
        con.executemany("INSERT INTO s_d0 VALUES (?, ?)", list(zip(d0_k0.tolist(), d0_fk1.tolist())))
        con.execute("CREATE TABLE s_d1(k1 BIGINT, fk2 BIGINT)")
        con.executemany("INSERT INTO s_d1 VALUES (?, ?)", list(zip(d1_k1.tolist(), d1_fk2.tolist())))
        con.execute("CREATE TABLE s_d2(k2 BIGINT, tag BIGINT)")
        con.executemany("INSERT INTO s_d2 VALUES (?, ?)", list(zip(d2_k2.tolist(), d2_tag.tolist())))
        con.execute("CREATE TABLE s_f(fid INT, fk0 BIGINT, val BIGINT)")
        con.executemany(
            "INSERT INTO s_f VALUES (?, ?, ?)",
            [(i, int(f_fk0[i]), int(f_val[i])) for i in range(len(f_fk0))],
        )

        # Agg expr: fact.val * dim2.tag (combined cols [7] * [5])
        mul_expr = make_expr_program(
            [
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=7, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=5, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_I64
                ),
            ],
            output_reg=2,
            output_dtype=TENZZA_DTYPE_I64,
            num_inputs=8,
        )

        with AllocPool(gpu) as pool:
            t0, _k0 = make_table(
                [make_fixed_col(pool, d0_k0, TENZZA_DTYPE_I64), make_fixed_col(pool, d0_fk1, TENZZA_DTYPE_I64)], 4
            )
            t1, _k1 = make_table(
                [make_fixed_col(pool, d1_k1, TENZZA_DTYPE_I64), make_fixed_col(pool, d1_fk2, TENZZA_DTYPE_I64)], 3
            )
            t2, _k2 = make_table(
                [make_fixed_col(pool, d2_k2, TENZZA_DTYPE_I64), make_fixed_col(pool, d2_tag, TENZZA_DTYPE_I64)], 2
            )
            tf, _kf = make_table(
                [make_fixed_col(pool, f_fk0, TENZZA_DTYPE_I64), make_fixed_col(pool, f_val, TENZZA_DTYPE_I64)],
                len(f_fk0),
            )
            builds = (TenzzaTableDesc * 3)(t0, t1, t2)

            ks0 = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))  # fact.fk0
            ks1 = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=3))  # dim0.fk1
            ks2 = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=5))  # dim1.fk2

            d_gk = pool.alloc(8 * 8)
            d_gkvb = pool.alloc(8)
            d_gcnt = pool.alloc(8 * 8)
            d_gsum = pool.alloc(8 * 16)
            d_avb = [pool.alloc(8), pool.alloc(8)]
            out_kcols = (TenzzaColumnView * 1)(
                TenzzaColumnView(d_data=d_gk, d_valid_bits=d_gkvb, dtype=TENZZA_DTYPE_I64)
            )
            out_acols = (TenzzaColumnView * 2)(
                TenzzaColumnView(d_data=d_gcnt, d_valid_bits=d_avb[0], dtype=TENZZA_DTYPE_I64),
                TenzzaColumnView(d_data=d_gsum, d_valid_bits=d_avb[1], dtype=TENZZA_DTYPE_I128),
            )
            g_keys = (TenzzaAggKeySpec * 1)(TenzzaAggKeySpec(col_idx=5))  # group by dim2.tag
            g_aggs = (TenzzaAggSpec * 2)(
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR),
                TenzzaAggSpec(
                    agg_op=TENZZA_AGG_OP_SUM_I128,
                    has_expr_input=1,
                    expr_input_or_null=ctypes.pointer(mul_expr),
                ),
            )
            agg_plan = TenzzaAggPlanDesc(num_keys=1, num_aggs=2, keys=g_keys, aggs=g_aggs)
            agg_res = TenzzaAggResultDesc(capacity_groups=8, out_key_cols=out_kcols, out_agg_cols=out_acols)

            stage_plans = (TenzzaJoinPlanDesc * 3)(
                TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_INNER, num_keys=1, keys=ks0),
                TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_INNER, num_keys=1, keys=ks1),
                TenzzaJoinPlanDesc(
                    join_kind=TENZZA_JOIN_INNER,
                    num_keys=1,
                    keys=ks2,
                    enable_zero_mat_agg_sink=1,
                    chained_agg_plan_or_null=ctypes.pointer(agg_plan),
                ),
            )
            res = TenzzaJoinResultDesc(
                capacity_pairs=0,
                d_probe_row_ids_out=None,
                d_build_row_ids_out=None,
                chained_agg_result_or_null=ctypes.pointer(agg_res),
            )
            rc = gpu.engine.tenzza_join_chained_probe(
                builds, 3, ctypes.byref(tf), stage_plans, ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            ng = int(agg_res.out_num_groups)
            got_k = gpu.download(d_gk, ng, np.int64).tolist()
            got_c = gpu.download(d_gcnt, ng, np.int64).tolist()
            got_s = i128_array_to_pyints(gpu.download(d_gsum, ng, I128_NP_DTYPE))
            got_map = {got_k[i]: (got_c[i], got_s[i]) for i in range(ng)}
            exp = {
                r[0]: (r[1], int(r[2]))
                for r in con.execute(
                    "SELECT s_d2.tag, COUNT(*), SUM(s_f.val * s_d2.tag) "
                    "FROM s_f INNER JOIN s_d0 ON s_f.fk0 = s_d0.k0 "
                    "INNER JOIN s_d1 ON s_d0.fk1 = s_d1.k1 "
                    "INNER JOIN s_d2 ON s_d1.fk2 = s_d2.k2 "
                    "GROUP BY s_d2.tag"
                ).fetchall()
            }
            assert got_map == exp

            # Now test SINGLE multi-match (-5) inside chained_probe when dim2 has duplicate key 100!
            t2_dup, _k2d = make_table(
                [
                    make_fixed_col(pool, np.array([100, 100, 200], dtype=np.int64), TENZZA_DTYPE_I64),
                    make_fixed_col(pool, np.array([7, 8, 13], dtype=np.int64), TENZZA_DTYPE_I64),
                ],
                3,
            )
            builds_dup = (TenzzaTableDesc * 3)(t0, t1, t2_dup)
            d_po = pool.alloc(32 * 4)
            d_bo = pool.alloc(32 * 4)
            sp_single = (TenzzaJoinPlanDesc * 3)(
                TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_INNER, num_keys=1, keys=ks0),
                TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_INNER, num_keys=1, keys=ks1),
                TenzzaJoinPlanDesc(join_kind=TENZZA_JOIN_SINGLE, num_keys=1, keys=ks2),
            )
            res_s = TenzzaJoinResultDesc(capacity_pairs=32, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            rc_s = gpu.engine.tenzza_join_chained_probe(
                builds_dup, 3, ctypes.byref(tf), sp_single, ctypes.byref(res_s), 0
            )
            assert rc_s == TENZZA_JOIN_SINGLE_MULTI_MATCH
    finally:
        con.close()


@pytest.mark.parametrize(
    "variant_hint",
    [
        TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
        TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)

def test_mark_join_residual_null_semantics_vs_duckdb(gpu: GpuRuntime, variant_hint: int) -> None:
    """Verifies 3-valued MARK join semantics when residual predicate evaluates to NULL."""
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Build: key 10 has (lim=NULL, lim=100); key 20 has (lim=NULL); key 30 has (lim=5)
        b_k = [10, 10, 20, 30]
        b_lim = [None, 100, None, 5]
        # Probe:
        #   0: (k=10, v=50) -> matches (10, 100) => TRUE
        #   1: (k=10, v=200) -> (10, NULL) is NULL, (10, 100) is FALSE => NULL
        #   2: (k=20, v=50) -> (20, NULL) is NULL => NULL
        #   3: (k=30, v=50) -> (30, 5) is FALSE => FALSE
        #   4: (k=99, v=50) -> no equi match, build has no NULL key => FALSE
        p_k = [10, 10, 20, 30, 99]
        p_v = [50, 200, 50, 50, 50]

        con.execute("CREATE TABLE mrb(k BIGINT, lim BIGINT)")
        con.executemany("INSERT INTO mrb VALUES (?, ?)", list(zip(b_k, b_lim)))
        con.execute("CREATE TABLE mrp(pid INT, k BIGINT, v BIGINT)")
        con.executemany("INSERT INTO mrp VALUES (?, ?, ?)", [(i, p_k[i], p_v[i]) for i in range(len(p_k))])

        # Residual: probe.v < build.lim -> combined col[3] < col[1]
        res_prog = make_expr_program(
            [
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=3, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=1, src0_reg=1, result_type=TENZZA_DTYPE_I64),
                TenzzaExprInstr(
                    opcode=TENZZA_EOP_LESS_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_BOOL
                ),
            ],
            output_reg=2,
            output_dtype=TENZZA_DTYPE_BOOL,
            num_inputs=4,
        )

        with AllocPool(gpu) as pool:
            bt, _bk = make_table(
                [
                    make_fixed_col(pool, np.array(b_k, dtype=np.int64), TENZZA_DTYPE_I64),
                    make_fixed_col(
                        pool,
                        np.array([0 if x is None else x for x in b_lim], dtype=np.int64),
                        TENZZA_DTYPE_I64,
                        np.array([x is not None for x in b_lim], dtype=np.bool_),
                    ),
                ],
                len(b_k),
            )
            pt, _pk = make_table(
                [
                    make_fixed_col(pool, np.array(p_k, dtype=np.int64), TENZZA_DTYPE_I64),
                    make_fixed_col(pool, np.array(p_v, dtype=np.int64), TENZZA_DTYPE_I64),
                ],
                len(p_k),
            )
            d_mv = pool.alloc(len(p_k), fill_byte=0xAA)
            d_mvb = pool.alloc(8, fill_byte=0xFF)
            ks = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0))
            plan = TenzzaJoinPlanDesc(
                join_kind=TENZZA_JOIN_MARK,
                variant_hint=variant_hint,
                num_keys=1,
                keys=ks,
                residual_expr_or_null=ctypes.pointer(res_prog),
            )
            res = TenzzaJoinResultDesc(
                capacity_pairs=0,
                d_mark_values_out=d_mv,
                d_mark_valid_bits_out=d_mvb,
            )
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TENZZA_JOIN_OK
            mv = gpu.download(d_mv, len(p_k), np.uint8)
            mw = gpu.download(d_mvb, 1, np.uint64)
            assert_tail_bits_zero(mw, len(p_k))
            mvalid = unpack_validity(mw, len(p_k))
            got = [None if not mvalid[i] else bool(mv[i]) for i in range(len(p_k))]
            # Exact DuckDB 1.3.0 MARK-join 3-valued ANY semantics:
            # mrp.v < ANY (SELECT mrb.lim FROM mrb WHERE mrb.k = mrp.k)
            exp = [
                r[1]
                for r in con.execute(
                    "SELECT mrp.pid, mrp.v < ANY (SELECT mrb.lim FROM mrb WHERE mrb.k = mrp.k) "
                    "FROM mrp ORDER BY mrp.pid"
                ).fetchall()
            ]
            assert exp == [True, None, None, False, False]
            assert got == exp
    finally:
        con.close()
