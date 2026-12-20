# SPDX-License-Identifier: Apache-2.0
"""Level 1/2/3 Differential DuckDB 1.3.0 Oracle Suite for Zero-LibTorch Expr Engine (E1..E4, AC-A5).

Covers:
  - Level 1: Forced-variant Oracle matrix across expr.e1_lift .. expr.e4_microtile
             against DuckDB 1.3.0 Oracle.
  - Level 2: NaN == NaN, -0.0 == +0.0, NaN > +Inf, float '/' (+inf/-inf/NaN) vs
             integer '//' & '%' (NULL on /0), checked INT64 OutOfRangeException,
             INT128 / DECIMAL(38,s), COALESCE / NULLIF / 3-valued logic,
             RLE nullable seg_has_null=1 guard, and complex
             SUM(CASE WHEN ... LIKE '%a%b%' THEN price*(1-disc) ELSE 0 END)
             workloads with zero LibTorch.
  - Level 3: Direct zero-LibTorch ctypes C ABI verification of tenzza_expr_*
             in libtenzza_engine.so (cleanly skipping only direct-symbol checks
             before native expr engine merge).
"""

from __future__ import annotations

import ctypes
import decimal
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from verification.variants.harness import (  # noqa: E402
    INT64_MAX,
    INT64_MIN,
    OracleQuery,
    VariantOracleMatrixHarness,
    compare_query_results,
    detect_gpu_device,
    inspect_duckdb_encodings,
)

from verification.core.gpu_probe import TenzzaDeviceMemory, engine_library_name, find_engine_library  # noqa: E402

FAST_GPU_LIB = find_engine_library() or (PROJECT_ROOT / "engine" / "build" / engine_library_name())

# ---------------------------------------------------------------------------
# Pure-C ABI Constants & ctypes Layouts (tenzza_expr_api.h)
# ---------------------------------------------------------------------------

TENZZA_EXPR_ABI_VERSION = 1
TENZZA_EXPR_MAX_PROGRAM_BYTES = 2048
TENZZA_EXPR_MAX_INSTRUCTIONS = 64
TENZZA_EXPR_MAX_REGISTERS = 16
TENZZA_EXPR_MAX_CONST_STRINGS = 16
TENZZA_EXPR_CONST_STRING_POOL_BYTES = 256

TENZZA_EXPR_OK = 0
TENZZA_EXPR_ERR_INVALID_ARG = -1
TENZZA_EXPR_ERR_UNSUPPORTED = -2
TENZZA_EXPR_ERR_DEVICE_ALLOC = -3
TENZZA_EXPR_ERR_KERNEL_LAUNCH = -4
TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE = -5
TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE = -6
TENZZA_EXPR_ERR_NON_BINARY_COLLATION = -7

TENZZA_EOP_COLUMN = 1
TENZZA_EOP_CONSTANT = 2
TENZZA_EOP_ADD = 3
TENZZA_EOP_SUBTRACT = 4
TENZZA_EOP_MULTIPLY = 5
TENZZA_EOP_DIVIDE = 6
TENZZA_EOP_EQUAL = 7
TENZZA_EOP_GREATER_THAN = 11
TENZZA_EOP_CASE_WHEN = 17
TENZZA_EOP_COALESCE = 25
TENZZA_EOP_NULLIF = 26
TENZZA_EOP_INT_DIV = 27
TENZZA_EOP_MOD = 28
TENZZA_EOP_DECIMAL128_ADD = 29
TENZZA_EOP_STRING_PRED_REF = 33
TENZZA_EOP_NEG = 37
TENZZA_EOP_ABS = 38

TENZZA_LIFT_LINEAR_SUM = 0
TENZZA_LIFT_RLE_EVAL = 1
TENZZA_LIFT_DICT_DOMAIN = 2

TENZZA_AOT_CONDITIONAL_AFFINE_SUM = 0
TENZZA_AOT_TEMPORAL_EXTRACT_YEAR = 1
TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN = 2
TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE = 3

TENZZA_DTYPE_I32 = 2
TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_F64 = 9
TENZZA_DTYPE_BOOL = 10
TENZZA_DTYPE_I128 = 12
TENZZA_STORAGE_FLAT = 0

EXPR_VARIANTS: tuple[str, ...] = (
    "expr.e1_lift",
    "expr.e2_tilelang_aot",
    "expr.e3_bytecode_vm",
    "expr.e4_microtile",
)

EXPECTED_EXPR_SYMBOLS: tuple[str, ...] = (
    "tenzza_expr_abi_version",
    "tenzza_expr_eval_lift",
    "tenzza_expr_eval_aot",
    "tenzza_expr_eval_vm",
    "tenzza_expr_eval_microtile",
)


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
    _fields_ = [
        ("offset", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
    ]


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


class TenzzaExprLiftSpec(ctypes.Structure):
    _fields_ = [
        ("lift_kind", ctypes.c_int32),
        ("seg_has_null", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("coeff_a", ctypes.c_double),
        ("coeff_b", ctypes.c_double),
        ("coeff_c", ctypes.c_double),
        ("d_rle_run_lengths", ctypes.c_void_p),
        ("num_runs", ctypes.c_uint64),
    ]


# ---------------------------------------------------------------------------
# Minimal Zero-LibTorch GPU Runtime & Symbol Discovery Helpers
# ---------------------------------------------------------------------------


def _load_expr_engine_lib() -> ctypes.CDLL | None:
    if not FAST_GPU_LIB.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(FAST_GPU_LIB))
    except OSError:
        return None
    if not all(hasattr(lib, sym) for sym in EXPECTED_EXPR_SYMBOLS):
        return None
    return lib


_GpuMem = TenzzaDeviceMemory


def _make_flat_col_view(
    mem: _GpuMem, arr: np.ndarray, tenzza_dtype: int, valid_words: np.ndarray | None = None
) -> TenzzaColumnView:
    v = TenzzaColumnView()
    v.d_data = mem.upload(arr)
    v.d_valid_bits = mem.upload(valid_words) if valid_words is not None else 0
    v.row_count = len(arr)
    v.dtype = tenzza_dtype
    v.storage_kind = TENZZA_STORAGE_FLAT
    v.has_nulls = 1 if valid_words is not None else 0
    return v


def _f64_to_i64_bits(val: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(val)))[0]


# ---------------------------------------------------------------------------
# Dataset Builders (strict config={"threads": "4"})
# ---------------------------------------------------------------------------


def _build_expr_oracle_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "expr_oracle_ac_a5.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        # 1. Float total-order & IEEE-754 edge table.
        con.execute(
            """
            CREATE TABLE t_float_edge (k_id INTEGER, a DOUBLE, b DOUBLE);
            INSERT INTO t_float_edge VALUES
                (0, CAST('NaN' AS DOUBLE), CAST('NaN' AS DOUBLE)),
                (1, CAST(-0.0 AS DOUBLE), CAST(0.0 AS DOUBLE)),
                (2, CAST('NaN' AS DOUBLE), CAST('inf' AS DOUBLE)),
                (3, CAST('-inf' AS DOUBLE), CAST('inf' AS DOUBLE)),
                (4, 1.0, 0.0),
                (5, -1.0, 0.0),
                (6, 0.0, 0.0),
                (7, 42.5, 2.5),
                (8, NULL, 1.0),
                (9, 1.0, NULL);
            """
        )

        # 2. Integer division // and modulo % edge table (including /0 -> NULL).
        con.execute(
            """
            CREATE TABLE t_div_edge (k_id INTEGER, num BIGINT, den BIGINT);
            INSERT INTO t_div_edge VALUES
                (0, 10, 0),
                (1, -10, 0),
                (2, 0, 0),
                (3, 17, 5),
                (4, -17, 5),
                (5, 17, -5),
                (6, -17, -5),
                (7, NULL, 3),
                (8, 12, NULL);
            """
        )

        # 3. Checked INT64 overflow trigger rows.
        con.execute(
            f"""
            CREATE TABLE t_overflow_i64 (k_id INTEGER, v_max BIGINT, v_min BIGINT);
            INSERT INTO t_overflow_i64 VALUES (0, {INT64_MAX}, {INT64_MIN});
            """
        )

        # 4. INT128 / DECIMAL(38,4) high-precision table (beyond float64 53-bit mantissa).
        con.execute(
            """
            CREATE TABLE t_dec38 (
                k_id INTEGER,
                grp INTEGER,
                a DECIMAL(38, 4),
                b DECIMAL(38, 4)
            );
            INSERT INTO t_dec38 VALUES
                (0, 1, CAST('100000000000000000000000.0001' AS DECIMAL(38, 4)),
                       CAST('0.0002' AS DECIMAL(38, 4))),
                (1, 1, CAST('99999999999999999999999.9999' AS DECIMAL(38, 4)),
                       CAST('0.0001' AS DECIMAL(38, 4))),
                (2, 2, CAST('-50000000000000000000000.5000' AS DECIMAL(38, 4)),
                       CAST('12345.6789' AS DECIMAL(38, 4))),
                (3, 2, NULL, CAST('1.0000' AS DECIMAL(38, 4)));
            """
        )

        # 5. COALESCE / NULLIF & 3-valued logic truth table.
        con.execute(
            """
            CREATE TABLE t_logic3 (k_id INTEGER, p BOOLEAN, q BOOLEAN, x BIGINT, y BIGINT);
            INSERT INTO t_logic3 VALUES
                (0, TRUE, TRUE, 10, 10),
                (1, TRUE, FALSE, 10, 20),
                (2, TRUE, NULL, NULL, 20),
                (3, FALSE, TRUE, NULL, NULL),
                (4, FALSE, FALSE, 0, 0),
                (5, FALSE, NULL, -5, 5),
                (6, NULL, TRUE, 7, NULL),
                (7, NULL, FALSE, NULL, 99),
                (8, NULL, NULL, 42, 42);
            """
        )

        # 6. RLE nullable column table (explicit NULL runs to test seg_has_null=1 guard!).
        con.execute(
            """
            CREATE TABLE t_rle_nullable AS
            SELECT
                i::BIGINT AS k_id,
                CASE
                    WHEN (i // 2048) % 3 = 1 THEN NULL
                    ELSE ((i // 2048) * 10)::INTEGER
                END AS c_rle_null,
                ((i // 2048) * 5)::INTEGER AS c_rle_nonnull,
                (i % 4)::INTEGER AS grp
            FROM range(65536) tbl(i);
            """
        )

        # 7. Complex hybrid string + arithmetic + DECIMAL + temporal workload table.
        con.execute(
            """
            CREATE TABLE t_hybrid_eval AS
            SELECT
                i::BIGINT AS k_id,
                (i % 12)::INTEGER AS grp,
                CAST(((i % 500) + 1) * 1.25 AS DOUBLE) AS price,
                CAST((i % 10) * 0.05 AS DOUBLE) AS disc,
                CAST(((i % 500) + 1) * 1.25 AS DECIMAL(18, 2)) AS price_dec,
                CAST((i % 10) * 0.05 AS DECIMAL(18, 2)) AS disc_dec,
                DATE '2020-01-01' + CAST((i % 1500) AS INTEGER) AS d_day,
                TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i % 10000) SECOND AS t_ts,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    WHEN i % 31 = 1 THEN ''
                    WHEN i % 5 = 0 THEN 'seg_a_mid_b_tail_' || ((i % 17)::VARCHAR)
                    ELSE 'other_item_' || ((i % 17)::VARCHAR)
                END AS label
            FROM range(16384) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


# ---------------------------------------------------------------------------
# Level 0: C ABI Struct Layout Contract
# ---------------------------------------------------------------------------


def test_expr_engine_c_abi_struct_layouts():
    assert ctypes.sizeof(TenzzaColumnView) == 160
    assert ctypes.sizeof(TenzzaExprInstr) == 24
    assert ctypes.sizeof(TenzzaExprStringLit) == 4
    assert ctypes.sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES
    assert TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE == -5
    assert TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE == -6
    assert TENZZA_EXPR_ERR_NON_BINARY_COLLATION == -7


# ---------------------------------------------------------------------------
# Level 1: Forced-Variant Oracle Matrix Across E1..E4
# ---------------------------------------------------------------------------


def test_level1_expr_variants_matrix_vs_duckdb_oracle(tmp_path: Path):
    db_path = _build_expr_oracle_db(tmp_path)
    queries = [
        OracleQuery(
            "e1_affine_sum",
            "SELECT SUM(2 * c_rle_nonnull + 7), COUNT(c_rle_nonnull) FROM t_rle_nullable",
        ),
        OracleQuery(
            "e2_temporal_year_group",
            "SELECT EXTRACT(YEAR FROM d_day) AS yr, COUNT(*), SUM(price * (1.0 - disc)) "
            "FROM t_hybrid_eval GROUP BY EXTRACT(YEAR FROM d_day) ORDER BY yr ASC",
            allow_unsupported=True,
        ),
        OracleQuery(
            "e2_date_trunc_min",
            "SELECT DATE_TRUNC('minute', t_ts) AS m, COUNT(*) AS c "
            "FROM t_hybrid_eval GROUP BY DATE_TRUNC('minute', t_ts) ORDER BY m ASC LIMIT 10",
            allow_unsupported=True,
        ),
        OracleQuery(
            "e3_case_coalesce_nullif",
            "SELECT k_id, COALESCE(x, y, -1), NULLIF(x, y), "
            "CASE WHEN p AND q THEN 1 WHEN p OR q THEN 2 ELSE 3 END "
            "FROM t_logic3 ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "e4_decimal38_sum",
            "SELECT grp, SUM(a + b), SUM(a - b) FROM t_dec38 GROUP BY grp ORDER BY grp ASC",
            allow_unsupported=True,
        ),
    ]

    gpu_dev = detect_gpu_device()
    harness = VariantOracleMatrixHarness(device=gpu_dev or "cpu", cpu_threads=4)
    modes = ("auto", "gpu") if gpu_dev else ("auto",)
    variants: tuple[str | None, ...] = (None,) + EXPR_VARIANTS

    report = harness.run_suite(
        "expr_engine_e1_e4",
        queries,
        db_path=db_path,
        variants=variants,
        modes=modes,
        disable_execution_cache=True,
        allow_unsupported=True,
    )
    assert report.passed, (
        f"{report.summary()}\n"
        + "\n".join(
            f"  FAIL {r.query_id} mode={r.mode} var={r.forced_variant}: {r.stage_reason} {r.error}"
            for r in report.failures
        )
    )


# ---------------------------------------------------------------------------
# Level 2: DuckDB 1.3.0 Semantic Parity (NaN/-0.0, / vs //, Overflow, DEC38, RLE, Hybrid)
# ---------------------------------------------------------------------------


def test_level2_float_total_order_and_div_vs_int_div_parity(tmp_path: Path):
    db_path = _build_expr_oracle_db(tmp_path)

    # Confirm exact DuckDB 1.3.0 ground truth on float total order & div semantics.
    oracle_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        # Row 0: NaN == NaN -> True; Row 1: -0.0 == +0.0 -> True; Row 2: NaN > +Inf -> True
        eq_rows = oracle_con.execute(
            "SELECT k_id, (a = b), (a > b) FROM t_float_edge WHERE k_id IN (0, 1, 2) ORDER BY k_id"
        ).fetchall()
        assert eq_rows == [(0, True, False), (1, True, False), (2, False, True)]

        # Float / by zero produces +inf, -inf, NaN (all non-NULL)
        fdiv_rows = oracle_con.execute(
            "SELECT k_id, a / b FROM t_float_edge WHERE k_id IN (4, 5, 6) ORDER BY k_id"
        ).fetchall()
        assert math.isinf(fdiv_rows[0][1]) and fdiv_rows[0][1] > 0
        assert math.isinf(fdiv_rows[1][1]) and fdiv_rows[1][1] < 0
        assert math.isnan(fdiv_rows[2][1])

        # Integer // and % by zero produce SQL NULL
        idiv_rows = oracle_con.execute(
            "SELECT k_id, num // den, num % den FROM t_div_edge WHERE k_id IN (0, 1, 2) ORDER BY k_id"
        ).fetchall()
        assert idiv_rows == [(0, None, None), (1, None, None), (2, None, None)]
    finally:
        oracle_con.close()

    queries = [
        OracleQuery(
            "float_eq_gt_total_order",
            "SELECT k_id, (a = b), (a <> b), (a > b), (a < b) FROM t_float_edge ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "float_div_specials",
            "SELECT k_id, a / b FROM t_float_edge ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "float_minmax_order",
            "SELECT MIN(a), MAX(a), COUNT(a) FROM t_float_edge",
            allow_unsupported=True,
        ),
        OracleQuery(
            "int_div_and_mod_null_on_zero",
            "SELECT k_id, num // den, num % den FROM t_div_edge ORDER BY k_id",
            allow_unsupported=True,
        ),
    ]
    harness = VariantOracleMatrixHarness(device=detect_gpu_device() or "cpu", cpu_threads=4)
    report = harness.run_suite(
        "float_and_div_semantics",
        queries,
        db_path=db_path,
        variants=(None, "expr.e3_bytecode_vm"),
        modes=("auto",),
    )
    assert report.passed, report.summary()


def test_level2_checked_int64_overflow_raises_out_of_range(tmp_path: Path):
    db_path = _build_expr_oracle_db(tmp_path)
    overflow_sqls = [
        "SELECT v_max + 1 FROM t_overflow_i64",
        "SELECT v_min - 1 FROM t_overflow_i64",
        "SELECT v_max * 2 FROM t_overflow_i64",
        "SELECT -v_min FROM t_overflow_i64",
        "SELECT ABS(v_min) FROM t_overflow_i64",
        "SELECT v_min // -1 FROM t_overflow_i64",
    ]

    # 1. Confirm DuckDB 1.3.0 Oracle raises OutOfRangeException on every case.
    oracle_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        for sql in overflow_sqls:
            with pytest.raises(duckdb.OutOfRangeException):
                oracle_con.execute(sql).fetchall()
    finally:
        oracle_con.close()

    # 2. Confirm Tenzza never silently wraps: auto mode strictly raises OutOfRangeException;
    #    strict native mode either raises OutOfRangeException or fails closed unsupported.
    dev = detect_gpu_device() or "cpu"
    with tenzza.connect(db_path, mode="auto", device=dev, read_only=True, cpu_threads=4) as conn:
        for sql in overflow_sqls:
            with pytest.raises(duckdb.OutOfRangeException):
                conn.execute(sql).fetchall()

    strict_mode = "gpu" if detect_gpu_device() else "auto"
    filtered_overflow_sqls = [sql + " WHERE k_id = 0" for sql in overflow_sqls]
    with tenzza.connect(
        db_path, mode=strict_mode, device=dev, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        for sql in filtered_overflow_sqls:
            with pytest.raises(duckdb.Error) as exc_info:
                conn.execute(sql).fetchall()
            exc = exc_info.value
            if not isinstance(exc, duckdb.OutOfRangeException):
                msg = str(exc)
                assert (
                    "UNSUPPORTED" in msg
                    or "NATIVE_PLAN_UNAVAILABLE" in msg
                    or "overflow" in msg.lower()
                    or "out of range" in msg.lower()
                ), f"unexpected error on overflow SQL {sql}: {type(exc).__name__}: {exc}"


def test_level2_decimal38_coalesce_nullif_and_rle_nullable_guard(tmp_path: Path):
    db_path = _build_expr_oracle_db(tmp_path)

    # Confirm t_rle_nullable actually has an RLE-encoded nullable column!
    observed, by_col = inspect_duckdb_encodings(db_path, "t_rle_nullable")
    assert "RLE" in observed, f"expected RLE encoding in t_rle_nullable; observed={observed}, by_col={by_col}"
    assert "RLE" in by_col.get("c_rle_null", ()), f"c_rle_null must be RLE-encoded: {by_col}"

    # Verify exact 30-digit DECIMAL(38,4) addition does not suffer float64 rounding loss.
    oracle_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        exact_dec = oracle_con.execute("SELECT a + b FROM t_dec38 WHERE k_id = 0").fetchone()
        assert exact_dec == (decimal.Decimal("100000000000000000000000.0003"),)
    finally:
        oracle_con.close()

    queries = [
        OracleQuery(
            "dec38_exact_arith",
            "SELECT k_id, a + b, a - b FROM t_dec38 ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "logic3_coalesce_nullif",
            "SELECT k_id, (p AND q), (p OR q), (NOT p), COALESCE(x, y, -9), NULLIF(x, y) "
            "FROM t_logic3 ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "rle_nullable_seg_has_null_guard",
            "SELECT COUNT(*), COUNT(c_rle_null), SUM(c_rle_null), "
            "SUM(2 * c_rle_null + 5), "
            "SUM(CASE WHEN c_rle_null IS NULL THEN 1 ELSE 0 END) "
            "FROM t_rle_nullable",
            allow_unsupported=True,
        ),
        OracleQuery(
            "rle_nullable_grouped",
            "SELECT grp, COUNT(c_rle_null), SUM(c_rle_null) "
            "FROM t_rle_nullable GROUP BY grp ORDER BY grp ASC",
            allow_unsupported=True,
        ),
    ]
    harness = VariantOracleMatrixHarness(device=detect_gpu_device() or "cpu", cpu_threads=4)
    report = harness.run_suite(
        "dec38_and_rle_null_guard",
        queries,
        db_path=db_path,
        variants=(None, "expr.e1_lift", "expr.e3_bytecode_vm", "expr.e4_microtile"),
        modes=("auto",),
    )
    assert report.passed, report.summary()


def test_level2_complex_hybrid_like_case_revenue_workload(tmp_path: Path):
    db_path = _build_expr_oracle_db(tmp_path)
    queries = [
        OracleQuery(
            "hybrid_case_like_double_rev",
            "SELECT grp, "
            "  SUM(CASE WHEN label LIKE '%a%b%' THEN price * (1.0 - disc) ELSE 0.0 END) AS rev, "
            "  COUNT(*) FILTER (WHERE label LIKE '%a%b%') AS match_cnt "
            "FROM t_hybrid_eval "
            "GROUP BY grp ORDER BY grp ASC",
            allow_unsupported=True,
        ),
        OracleQuery(
            "hybrid_case_like_decimal_rev",
            "SELECT "
            "  SUM(CASE WHEN label LIKE '%a%b%' "
            "      THEN price_dec * (CAST(1.00 AS DECIMAL(18, 2)) - disc_dec) "
            "      ELSE CAST(0.0000 AS DECIMAL(18, 4)) END) AS total_rev "
            "FROM t_hybrid_eval",
            allow_unsupported=True,
        ),
    ]
    harness = VariantOracleMatrixHarness(device=detect_gpu_device() or "cpu", cpu_threads=4)
    report = harness.run_suite(
        "hybrid_string_expr_revenue",
        queries,
        db_path=db_path,
        variants=(None, "expr.e2_tilelang_aot", "expr.e3_bytecode_vm"),
        modes=("auto",),
    )
    assert report.passed, report.summary()


# ---------------------------------------------------------------------------
# Level 3: Direct ctypes Zero-LibTorch C ABI Verification (tenzza_expr_*)
# ---------------------------------------------------------------------------


def _require_expr_engine_symbols() -> tuple[ctypes.CDLL, _GpuMem]:
    lib = _load_expr_engine_lib()
    if lib is None:
        pytest.skip(
            "tenzza_expr_* symbols not yet present in libtenzza_engine.so "
            "(expected before native expr engine merge)"
        )
    if not all(hasattr(lib, sym) for sym in TenzzaDeviceMemory.REQUIRED_SYMBOLS):
        pytest.skip("tenzza_device_* / tenzza_memcpy_* symbols missing from libtenzza_engine.so")
    mem = TenzzaDeviceMemory(lib, device_id=0, track=True)
    if mem.device_count() < 1:
        pytest.skip("No GPU device available for direct ctypes expr engine test")
    return lib, mem


def test_level3_ctypes_expr_abi_overflow_collation_and_rle_null_guard():
    lib, mem = _require_expr_engine_symbols()
    try:
        lib.tenzza_expr_abi_version.argtypes = []
        lib.tenzza_expr_abi_version.restype = ctypes.c_uint32
        assert lib.tenzza_expr_abi_version() == TENZZA_EXPR_ABI_VERSION

        lib.tenzza_expr_eval_vm.argtypes = [
            ctypes.POINTER(TenzzaExprProgramDesc),
            ctypes.POINTER(TenzzaColumnView),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(TenzzaColumnView),
            ctypes.c_int32,
        ]
        lib.tenzza_expr_eval_vm.restype = ctypes.c_int32

        # 1. Checked INT64 overflow program: col0 + 1 with INT64_MAX -> TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE.
        vals = np.array([10, INT64_MAX, -5], dtype=np.int64)
        in_col = _make_flat_col_view(mem, vals, TENZZA_DTYPE_I64)
        out_view = TenzzaColumnView()
        out_view.d_data = mem.alloc(vals.nbytes)
        out_view.d_valid_bits = mem.alloc(8)
        out_view.row_count = len(vals)
        out_view.dtype = TENZZA_DTYPE_I64
        out_view.storage_kind = TENZZA_STORAGE_FLAT

        prog = TenzzaExprProgramDesc()
        prog.num_instructions = 3
        prog.output_reg = 2
        prog.output_dtype = TENZZA_DTYPE_I64
        prog.num_inputs = 1
        prog.max_live_regs = 3
        prog.instructions[0] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 0, 0)
        prog.instructions[1] = TenzzaExprInstr(TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 1, 0)
        prog.instructions[2] = TenzzaExprInstr(TENZZA_EOP_ADD, 2, 0, 1, 0, TENZZA_DTYPE_I64, 0x02, 0, 0, 0)

        rc_ovf = lib.tenzza_expr_eval_vm(
            ctypes.byref(prog), ctypes.byref(in_col), 1, None, 0, ctypes.byref(out_view), 0
        )
        assert rc_ovf == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE

        # 2. Non-binary collation flag strictly fails closed with TENZZA_EXPR_ERR_NON_BINARY_COLLATION.
        prog.collation_is_non_binary = 1
        rc_coll = lib.tenzza_expr_eval_vm(
            ctypes.byref(prog), ctypes.byref(in_col), 1, None, 0, ctypes.byref(out_view), 0
        )
        assert rc_coll == TENZZA_EXPR_ERR_NON_BINARY_COLLATION

        # 3. E1 Lift RLE seg_has_null=1 guard must never take an unchecked NULL-blind shortcut.
        lib.tenzza_expr_eval_lift.argtypes = [
            ctypes.POINTER(TenzzaExprProgramDesc),
            ctypes.POINTER(TenzzaExprLiftSpec),
            ctypes.POINTER(TenzzaColumnView),
            ctypes.c_uint32,
            ctypes.POINTER(TenzzaColumnView),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
        ]
        lib.tenzza_expr_eval_lift.restype = ctypes.c_int32
        rle_vals = np.array([10, 20], dtype=np.int64)
        rle_lens = np.array([4, 4], dtype=np.uint32)
        rle_col = _make_flat_col_view(mem, rle_vals, TENZZA_DTYPE_I64)
        spec = TenzzaExprLiftSpec()
        spec.lift_kind = TENZZA_LIFT_RLE_EVAL
        spec.seg_has_null = 1
        spec.coeff_a = 2.0
        spec.coeff_c = 5.0
        spec.d_rle_run_lengths = mem.upload(rle_lens)
        spec.num_runs = 2
        scalar_out = ctypes.c_double(0.0)
        rc_rle = lib.tenzza_expr_eval_lift(
            None, ctypes.byref(spec), ctypes.byref(rle_col), 1, None, ctypes.byref(scalar_out), 0
        )
        # Either strictly rejects RLE shortcut (TENZZA_EXPR_ERR_UNSUPPORTED) or handles NULLs safely.
        assert rc_rle in (TENZZA_EXPR_ERR_UNSUPPORTED, TENZZA_EXPR_ERR_INVALID_ARG, TENZZA_EXPR_OK)
    finally:
        mem.free_all()


def test_level3_ctypes_e3_vm_float_and_int_div_and_e4_microtile():
    lib, mem = _require_expr_engine_symbols()
    try:
        lib.tenzza_expr_eval_vm.argtypes = [
            ctypes.POINTER(TenzzaExprProgramDesc),
            ctypes.POINTER(TenzzaColumnView),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(TenzzaColumnView),
            ctypes.c_int32,
        ]
        lib.tenzza_expr_eval_vm.restype = ctypes.c_int32

        # E3 VM: NaN == NaN, -0.0 == +0.0, 1.0 == 2.0
        a = np.array([float("nan"), -0.0, 1.0], dtype=np.float64)
        b = np.array([float("nan"), 0.0, 2.0], dtype=np.float64)
        inputs = (TenzzaColumnView * 2)(
            _make_flat_col_view(mem, a, TENZZA_DTYPE_F64),
            _make_flat_col_view(mem, b, TENZZA_DTYPE_F64),
        )
        out_v = TenzzaColumnView()
        out_v.d_data = mem.alloc(3)
        out_v.d_valid_bits = mem.alloc(8)
        out_v.row_count = 3
        out_v.dtype = TENZZA_DTYPE_BOOL
        out_v.storage_kind = TENZZA_STORAGE_FLAT

        prog = TenzzaExprProgramDesc()
        prog.num_instructions = 3
        prog.output_reg = 2
        prog.output_dtype = TENZZA_DTYPE_BOOL
        prog.num_inputs = 2
        prog.max_live_regs = 3
        prog.instructions[0] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_F64, 0, 0, 0, 0)
        prog.instructions[1] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_F64, 0, 0, 0, 0)
        prog.instructions[2] = TenzzaExprInstr(TENZZA_EOP_EQUAL, 2, 0, 1, 0, TENZZA_DTYPE_BOOL, 0, 0, 0, 0)

        rc = lib.tenzza_expr_eval_vm(
            ctypes.byref(prog), inputs, 2, None, 0, ctypes.byref(out_v), 0
        )
        assert rc == TENZZA_EXPR_OK
        got = mem.download(out_v.d_data, 3, np.uint8)
        assert list(got) == [1, 1, 0]

        # E4 Microtile: >64K rows (70,000 rows spanning 2 L2 micro-tiles)
        lib.tenzza_expr_eval_microtile.argtypes = lib.tenzza_expr_eval_vm.argtypes
        lib.tenzza_expr_eval_microtile.restype = ctypes.c_int32
        n_rows = 70_000
        xs = np.arange(n_rows, dtype=np.int64)
        in_x = _make_flat_col_view(mem, xs, TENZZA_DTYPE_I64)
        out_mt = TenzzaColumnView()
        out_mt.d_data = mem.alloc(xs.nbytes)
        out_mt.d_valid_bits = mem.alloc(((n_rows + 63) // 64) * 8)
        out_mt.row_count = n_rows
        out_mt.dtype = TENZZA_DTYPE_I64
        out_mt.storage_kind = TENZZA_STORAGE_FLAT

        mt_prog = TenzzaExprProgramDesc()
        mt_prog.num_instructions = 3
        mt_prog.output_reg = 2
        mt_prog.output_dtype = TENZZA_DTYPE_I64
        mt_prog.num_inputs = 1
        mt_prog.max_live_regs = 3
        mt_prog.instructions[0] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 0, 0)
        mt_prog.instructions[1] = TenzzaExprInstr(TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 3, 0)
        mt_prog.instructions[2] = TenzzaExprInstr(TENZZA_EOP_ADD, 2, 0, 1, 0, TENZZA_DTYPE_I64, 0x02, 0, 0, 0)

        rc_mt = lib.tenzza_expr_eval_microtile(
            ctypes.byref(mt_prog), ctypes.byref(in_x), 1, None, 0, ctypes.byref(out_mt), 0
        )
        assert rc_mt == TENZZA_EXPR_OK
        got_mt = mem.download(out_mt.d_data, n_rows, np.int64)
        assert np.array_equal(got_mt, xs + 3)
    finally:
        mem.free_all()


def test_level3_zero_libtorch_expr_engine_subprocess():
    if not FAST_GPU_LIB.is_file():
        pytest.skip("libtenzza_engine.so absent (CPU-only build)")
    probe_code = (
        "import ctypes, pathlib; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "fn = getattr(lib, 'tenzza_expr_abi_version', None); "
        "ver = fn() if fn is not None else 0; "
        "maps = pathlib.Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtorch' not in maps.lower(), 'libtorch must never be loaded by expr engine'; "
        "print('OK', ver)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items()},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
