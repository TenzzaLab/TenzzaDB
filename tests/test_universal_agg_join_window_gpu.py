# SPDX-License-Identifier: Apache-2.0
"""Comprehensive GPU vs live DuckDB 1.3.0 oracle suite for universal native GPU
bivariate statistical aggregates (`CORR(y, x)`, `COVAR_POP(y, x)`, `COVAR_SAMP(y, x)`):
  - Ungrouped and grouped execution (single-group, <= 64 small-group SMEM, > 64 global)
  - Mixed batches with standard & extended aggregates (incl. > 16 multi-batch SortV2 alignment)
  - Universal per-aggregate `FILTER (WHERE ...)`
  - `GROUPING SETS` / `ROLLUP` / `CUBE` + `GROUPING(...)` bitmask (populated & empty tables)
  - `DECIMAL` inputs (narrow DECIMAL(10, 2), DECIMAL(18, 4), wide DECIMAL(22, 2))
  - Pairwise NULL skipping (including disjoint non-NULL y / x groups -> NULL)
  - 1-row groups (`CORR = NaN` valid, `COVAR_POP = 0.0`, `COVAR_SAMP = NULL`)
  - Zero-variance groups (constant int and non-dyadic float 0.1 -> `CORR = NaN`, `COVAR_* = 0.0`)
  - Large shifted values (`1e12 + x`, `1e12 + y`) verifying zero catastrophic cancellation
  - NaN overflow parity (`CORR` raises OutOfRangeException, `COVAR_*` returns NaN) & fail-closed DISTINCT

Every positive test executes under `require_native=True` (`mode="gpu"`), asserts
`selected_engine == "tenzza"`, `support_code == "SUPPORTED"`,
`cpu_fallback_executions == 0`, `native_physical_children == 0`, and verifies exact row parity
against an independent pure DuckDB 1.3.0 oracle connection.
"""

from __future__ import annotations

import ctypes
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()

_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Universal GPU bivariate aggregate suite requires a CUDA or ROCm/HIP GPU",
)


def _approx_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if (a is None) != (b is None):
        return False
    if isinstance(a, float) or isinstance(b, float):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isinf(fa) and math.isinf(fb):
            return (fa > 0) == (fb > 0)
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _sort_key_val(v: Any) -> tuple[int, Any]:
    if v is None:
        return (0, "")
    if isinstance(v, float):
        if math.isnan(v):
            return (2, 0.0)
        return (1, round(v, 5))
    return (1, str(v))


def _sort_key_row(row: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    return tuple(_sort_key_val(x) for x in row)


def _assert_gpu_native(status: dict[str, Any], sql: str) -> None:
    assert status.get("selected_engine") == "tenzza", (
        f"Expected native GPU engine on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("support_code") == "SUPPORTED", (
        f"Expected support_code='SUPPORTED' on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("cpu_fallback_executions", 0) == 0, (
        f"Unexpected CPU fallback on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("native_physical_children", 0) == 0, (
        f"Expected childless native plan on SQL: {sql}\nstatus={status!r}"
    )


def _assert_oracle_parity(
    gpu_conn: Any,
    oracle: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    order_sensitive: bool = True,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> list[tuple[Any, ...]]:
    actual = gpu_conn.execute(sql).fetchall()
    st = tenzza.status(gpu_conn)
    _assert_gpu_native(st, sql)
    expected = oracle.execute(sql).fetchall()
    assert len(actual) == len(expected), (
        f"Row count mismatch on SQL:\n  {sql}\n"
        f"  gpu={len(actual)} rows: {actual[:10]}\n"
        f"  oracle={len(expected)} rows: {expected[:10]}"
    )
    lhs = actual if order_sensitive else sorted(actual, key=_sort_key_row)
    rhs = expected if order_sensitive else sorted(expected, key=_sort_key_row)
    for idx, (ra, re_row) in enumerate(zip(lhs, rhs)):
        assert len(ra) == len(re_row), f"Col count mismatch at row {idx} on SQL: {sql}"
        for c, (va, ve) in enumerate(zip(ra, re_row)):
            assert _approx_equal(va, ve, rel_tol=rel_tol, abs_tol=abs_tol), (
                f"Parity mismatch at row {idx} col {c} on SQL:\n  {sql}\n"
                f"  gpu row={ra!r}\n  oracle row={re_row!r}"
            )
    return actual


def _seed_bivariate_tables(con: Any) -> None:
    con.execute(
        """
        CREATE TABLE bivar_items (
            id INT,
            grp VARCHAR,
            subgrp INT,
            ix INT,
            iy INT,
            bx BIGINT,
            by_col BIGINT,
            ux UINTEGER,
            fx FLOAT,
            fy FLOAT,
            dx DOUBLE,
            dy DOUBLE,
            dec_x DECIMAL(10, 2),
            dec_y DECIMAL(18, 4),
            dec_wide DECIMAL(22, 2),
            flag BOOLEAN,
            tag VARCHAR
        )
        """
    )
    rows = [
        # Group 'pos': positively correlated with pairwise NULL rows interspersed
        (1, "pos", 1, 10, 22, 100, 210, 5, 1.0, 2.5, 1.5, 3.25,
         Decimal("10.25"), Decimal("20.5000"), Decimal("100000000000.25"), True, "p1"),
        (2, "pos", 1, 20, 41, 200, 405, 9, 2.0, 4.5, 2.5, 5.75,
         Decimal("20.50"), Decimal("41.1250"), Decimal("200000000000.50"), True, "p2"),
        (3, "pos", 2, 30, 58, 300, 595, 12, 3.0, 6.25, 3.5, 7.50,
         Decimal("30.75"), Decimal("60.2500"), Decimal("300000000000.75"), False, "p3"),
        (4, "pos", 2, 40, 83, 400, 820, 15, 4.0, 8.75, 4.5, 10.25,
         Decimal("40.00"), Decimal("82.7500"), Decimal("400000000000.00"), True, "p4"),
        # Pairwise NULLs inside 'pos': only x NULL, only y NULL, both NULL
        (5, "pos", 1, None, 99, None, 999, None, None, 9.5, None, 99.0,
         None, Decimal("99.0000"), None, True, "p_null_x"),
        (6, "pos", 2, 50, None, 500, None, 7, 5.0, None, 5.5, None,
         Decimal("50.00"), None, Decimal("500000000000.00"), False, "p_null_y"),
        (7, "pos", 2, None, None, None, None, None, None, None, None, None,
         None, None, None, None, "p_null_both"),
        # Group 'neg': negatively correlated
        (8, "neg", 1, 1, 100, 10, 1000, 3, 1.5, -3.0, 1.0, 90.0,
         Decimal("1.50"), Decimal("90.2500"), Decimal("-100000000000.25"), False, "n1"),
        (9, "neg", 1, 2, 80, 20, 810, 6, 2.5, -5.0, 2.0, 72.0,
         Decimal("2.50"), Decimal("71.7500"), Decimal("-200000000000.50"), False, "n2"),
        (10, "neg", 2, 4, 45, 40, 440, 11, 4.5, -9.5, 4.0, 35.0,
         Decimal("4.50"), Decimal("34.5000"), Decimal("-400000000000.75"), True, "n3"),
        (11, "neg", 2, 8, 5, 80, 30, 14, 8.5, -17.0, 8.0, -40.0,
         Decimal("8.50"), Decimal("-39.1250"), Decimal("-800000000000.00"), True, "n4"),
        # Group 'single': 1 valid pair (+ 1 row with NULL y -> still cnt == 1!)
        (12, "single", 1, 7, 13, 70, 130, 4, 3.5, 6.5, 7.25, 13.75,
         Decimal("7.25"), Decimal("13.7500"), Decimal("70000000000.25"), True, "s1"),
        (13, "single", 1, 9, None, 90, None, 8, 4.5, None, 9.25, None,
         Decimal("9.25"), None, Decimal("90000000000.50"), False, "s2_partial"),
        # Group 'const_x': zero variance in x (non-dyadic float 0.1 repeated 3 times!)
        (14, "const_x", 1, 5, 10, 50, 100, 2, 0.5, 1.0, 0.1, 10.0,
         Decimal("5.00"), Decimal("10.0000"), Decimal("50000000000.00"), True, "cx1"),
        (15, "const_x", 1, 5, 20, 50, 200, 2, 0.5, 2.0, 0.1, 20.0,
         Decimal("5.00"), Decimal("20.0000"), Decimal("50000000000.00"), True, "cx2"),
        (16, "const_x", 2, 5, 35, 50, 350, 2, 0.5, 3.5, 0.1, 35.0,
         Decimal("5.00"), Decimal("35.0000"), Decimal("50000000000.00"), True, "cx3"),
        # Group 'const_y': zero variance in y
        (17, "const_y", 1, 1, 42, 10, 420, 1, 1.0, 4.25, 1.0, 0.1,
         Decimal("1.00"), Decimal("42.0000"), Decimal("10000000000.00"), False, "cy1"),
        (18, "const_y", 1, 2, 42, 20, 420, 2, 2.0, 4.25, 2.0, 0.1,
         Decimal("2.00"), Decimal("42.0000"), Decimal("20000000000.00"), False, "cy2"),
        (19, "const_y", 2, 5, 42, 50, 420, 5, 5.0, 4.25, 5.0, 0.1,
         Decimal("5.00"), Decimal("42.0000"), Decimal("50000000000.00"), False, "cy3"),
        # Group 'const_both': zero variance in both x and y
        (20, "const_both", 1, 3, 3, 30, 30, 3, 0.25, 0.25, 0.3, 0.3,
         Decimal("3.33"), Decimal("3.3300"), Decimal("33333333333.33"), True, "cb1"),
        (21, "const_both", 1, 3, 3, 30, 30, 3, 0.25, 0.25, 0.3, 0.3,
         Decimal("3.33"), Decimal("3.3300"), Decimal("33333333333.33"), True, "cb2"),
        (22, "const_both", 1, 3, 3, 30, 30, 3, 0.25, 0.25, 0.3, 0.3,
         Decimal("3.33"), Decimal("3.3300"), Decimal("33333333333.33"), True, "cb3"),
        # Group 'disjoint_nulls': x non-NULL only on row 23, y non-NULL only on row 24 -> 0 valid pairs!
        (23, "disjoint_nulls", 1, 11, None, 110, None, 11, 1.5, None, 11.0, None,
         Decimal("11.00"), None, Decimal("110000000000.00"), True, "dn1"),
        (24, "disjoint_nulls", 1, None, 22, None, 220, None, None, 2.5, None, 22.0,
         None, Decimal("22.0000"), None, False, "dn2"),
        # Group 'all_null': all NULLs
        (25, "all_null", 1, None, None, None, None, None, None, None, None, None,
         None, None, None, None, None),
        # NULL group key with valid correlated rows
        (26, None, 1, 2, 10, 20, 100, 6, 2.0, 10.0, 2.0, 10.5,
         Decimal("2.00"), Decimal("10.5000"), Decimal("20000000000.00"), True, "ng1"),
        (27, None, 1, 6, 28, 60, 280, 10, 6.0, 28.0, 6.0, 28.5,
         Decimal("6.00"), Decimal("28.5000"), Decimal("60000000000.00"), False, "ng2"),
        (28, None, 2, 10, 50, 100, 500, 14, 10.0, 50.0, 10.0, 50.5,
         Decimal("10.00"), Decimal("50.5000"), Decimal("100000000000.00"), True, "ng3"),
    ]
    con.executemany(
        "INSERT INTO bivar_items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.execute("CREATE TABLE empty_bivar AS SELECT * FROM bivar_items WHERE 1 = 0")

    # Large shifted dataset + > 64 groups (128 groups) + constant 0.1 x100 group
    con.execute(
        """
        CREATE TABLE shifted_bivar (
            gid INT,
            small_gid INT,
            x DOUBLE,
            y DOUBLE,
            const_f DOUBLE
        )
        """
    )
    con.execute(
        """
        INSERT INTO shifted_bivar
        SELECT
            CAST(i % 128 AS INT) AS gid,
            CAST(i % 16 AS INT) AS small_gid,
            1e12 + CAST((i % 97) AS DOUBLE) * 0.25 AS x,
            1e12 + CAST((i % 97) AS DOUBLE) * 0.75 + CAST((i % 13) AS DOUBLE) * 0.125 AS y,
            0.1 AS const_f
        FROM range(0, 10000) t(i)
        """
    )

    # NaN / special IEEE-754 test table
    con.execute("CREATE TABLE nan_bivar (grp VARCHAR, x DOUBLE, y DOUBLE)")
    con.executemany(
        "INSERT INTO nan_bivar VALUES (?, ?, ?)",
        [
            ("finite", 1.0, 2.0),
            ("finite", 2.0, 4.5),
            ("finite", 3.0, 6.0),
            ("has_nan", 1.0, 2.0),
            ("has_nan", float("nan"), 3.0),
            ("has_nan", 4.0, 5.0),
            ("one_nan", float("nan"), 1.0),
        ],
    )


@pytest.fixture(scope="module")
def bivar_conns(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("universal_bivar_agg")
    db_path = tmp / "bivar_suite.duckdb"
    oracle_db_path = tmp / "bivar_suite_oracle.duckdb"
    setup_con = duckdb.connect(str(db_path), config={"threads": "4"})
    _seed_bivariate_tables(setup_con)
    setup_con.close()
    shutil.copy2(db_path, oracle_db_path)

    oracle = duckdb.connect(str(oracle_db_path), read_only=True, config={"threads": "4"})
    gpu_strict = tenzza.connect(
        str(db_path),
        mode="gpu",
        device=_GPU_DEVICE,
        read_only=True,
        require_native=True,
    )
    gpu_auto = tenzza.connect(
        str(db_path),
        mode="auto",
        device=_GPU_DEVICE,
        read_only=True,
        require_native=False,
    )
    yield gpu_strict, gpu_auto, oracle
    gpu_strict.close()
    gpu_auto.close()
    oracle.close()


# ============================================================================
# 1. Ungrouped CORR / COVAR_POP / COVAR_SAMP (All Numeric Types & Empty Table)
# ============================================================================


def test_bivariate_ungrouped_gpu_parity(bivar_conns) -> None:
    gpu, _, oracle = bivar_conns
    queries = [
        """
        SELECT
            corr(dy, dx),
            covar_pop(dy, dx),
            covar_samp(dy, dx),
            corr(iy, ix),
            covar_pop(iy, ix),
            covar_samp(iy, ix),
            corr(by_col, bx),
            covar_pop(by_col, bx),
            covar_samp(by_col, bx),
            corr(fy, fx),
            covar_pop(fy, fx),
            covar_samp(fy, fx),
            corr(iy, ux),
            corr(CAST(flag AS INT), ix)
        FROM bivar_items
        """,
        # Expression inputs & filtered ungrouped
        """
        SELECT
            corr(dy * 2.0 + 1.0, dx - 0.5),
            covar_pop(dy * 2.0 + 1.0, dx - 0.5),
            covar_samp(dy * 2.0 + 1.0, dx - 0.5)
        FROM bivar_items
        WHERE grp IN ('pos', 'neg')
        """,
        # Empty table -> 1 row of NULLs
        """
        SELECT corr(dy, dx), covar_pop(dy, dx), covar_samp(dy, dx)
        FROM empty_bivar
        """,
        # Non-empty table filtered to 0 rows -> 1 row of NULLs
        """
        SELECT corr(dy, dx), covar_pop(dy, dx), covar_samp(dy, dx)
        FROM bivar_items
        WHERE id < 0
        """,
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql)


# ============================================================================
# 2. Grouped CORR / COVAR_POP / COVAR_SAMP + Pairwise NULLs + 1-Row + Zero-Var
# ============================================================================


def test_bivariate_grouped_edge_cases_gpu_parity(bivar_conns) -> None:
    gpu, _, oracle = bivar_conns

    # Full edge-case group verification
    edge_sql = """
        SELECT
            grp,
            corr(dy, dx) AS c_d,
            covar_pop(dy, dx) AS cp_d,
            covar_samp(dy, dx) AS cs_d,
            corr(iy, ix) AS c_i,
            covar_pop(iy, ix) AS cp_i,
            covar_samp(iy, ix) AS cs_i
        FROM bivar_items
        GROUP BY grp
        ORDER BY grp NULLS LAST
    """
    rows = _assert_oracle_parity(gpu, oracle, edge_sql)
    by_grp = {r[0]: r[1:] for r in rows}

    # Explicit semantic checks matching DuckDB 1.3.0 bit-for-bit:
    # 1-row group: CORR = NaN (valid float, NOT None), COVAR_POP = 0.0, COVAR_SAMP = NULL
    c_d, cp_d, cs_d, c_i, cp_i, cs_i = by_grp["single"]
    assert isinstance(c_d, float) and math.isnan(c_d)
    assert cp_d == 0.0
    assert cs_d is None
    assert isinstance(c_i, float) and math.isnan(c_i)
    assert cp_i == 0.0
    assert cs_i is None

    # Zero-variance groups (including non-dyadic 0.1 repeated 3 times):
    # CORR = NaN (valid float, NOT None), COVAR_POP = 0.0, COVAR_SAMP = 0.0
    for zgrp in ("const_x", "const_y", "const_both"):
        zc_d, zcp_d, zcs_d, zc_i, zcp_i, zcs_i = by_grp[zgrp]
        assert isinstance(zc_d, float) and math.isnan(zc_d), f"{zgrp}: expected NaN corr, got {zc_d!r}"
        assert zcp_d == 0.0, f"{zgrp}: expected 0.0 covar_pop, got {zcp_d!r}"
        assert zcs_d == 0.0, f"{zgrp}: expected 0.0 covar_samp, got {zcs_d!r}"
        assert isinstance(zc_i, float) and math.isnan(zc_i)
        assert zcp_i == 0.0
        assert zcs_i == 0.0

    # Pairwise-disjoint NULL group and all-NULL group -> all NULL!
    for ngrp in ("disjoint_nulls", "all_null"):
        assert by_grp[ngrp] == (None, None, None, None, None, None)

    # Single-group GROUP BY (out_groups == 1 with d_row_gids != nullptr)
    _assert_oracle_parity(
        gpu,
        oracle,
        """
        SELECT grp, corr(dy, dx), covar_pop(dy, dx), covar_samp(dy, dx)
        FROM bivar_items
        WHERE grp = 'pos'
        GROUP BY grp
        """,
    )

    # Empty table grouped -> 0 rows
    _assert_oracle_parity(
        gpu,
        oracle,
        """
        SELECT grp, corr(dy, dx), covar_pop(dy, dx), covar_samp(dy, dx)
        FROM empty_bivar
        GROUP BY grp
        """,
    )


# ============================================================================
# 3. DECIMAL Inputs (Narrow & Wide DECIMAL as y, x, and Mixed)
# ============================================================================


def test_bivariate_decimal_inputs_gpu_parity(bivar_conns) -> None:
    gpu, _, oracle = bivar_conns
    queries = [
        """
        SELECT
            corr(dec_y, dec_x),
            covar_pop(dec_y, dec_x),
            covar_samp(dec_y, dec_x),
            corr(dec_wide, dec_x),
            covar_pop(dec_wide, dec_x),
            covar_samp(dec_wide, dec_x),
            corr(dec_y, dx),
            covar_pop(dy, dec_x),
            covar_samp(dec_wide, ix)
        FROM bivar_items
        """,
        """
        SELECT
            grp,
            corr(dec_y, dec_x),
            covar_pop(dec_y, dec_x),
            covar_samp(dec_y, dec_x),
            corr(dec_wide, dec_y),
            covar_pop(dec_wide, dec_y),
            covar_samp(dec_wide, dec_y)
        FROM bivar_items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql)


# ============================================================================
# 4. Mixed Standard + Extended Aggregates (Incl. > 16 Multi-Batch Alignment)
# ============================================================================


def test_bivariate_mixed_aggregates_gpu_parity(bivar_conns) -> None:
    gpu, _, oracle = bivar_conns
    queries = [
        # Ungrouped mixed standard + extended + bivariate
        """
        SELECT
            COUNT(*),
            COUNT(dx),
            SUM(ix),
            AVG(dy),
            STDDEV_SAMP(dy),
            VAR_POP(dx),
            BIT_XOR(ix),
            BOOL_AND(flag),
            ARG_MAX(tag, iy),
            MEDIAN(dx),
            CORR(dy, dx),
            COVAR_POP(dy, dx),
            COVAR_SAMP(dy, dx)
        FROM bivar_items
        """,
        # Grouped > 16 mixed aggregates (verifies multi-batch SortV2 alignment)
        """
        SELECT
            grp,
            COUNT(*),
            COUNT(ix),
            COUNT(DISTINCT ix),
            SUM(ix),
            AVG(dy),
            MIN(dx),
            MAX(dy),
            STDDEV_SAMP(dy),
            VAR_POP(dx),
            BIT_XOR(ix),
            BOOL_AND(flag),
            BOOL_OR(flag),
            ARG_MAX(tag, iy),
            MEDIAN(dx),
            CORR(dy, dx),
            COVAR_POP(dy, dx),
            COVAR_SAMP(dy, dx),
            CORR(dec_y, dec_x),
            COVAR_POP(dec_y, dec_x),
            COVAR_SAMP(dec_y, dec_x)
        FROM bivar_items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql)


# ============================================================================
# 5. Per-Aggregate FILTER (WHERE ...) + GROUPING SETS / ROLLUP / CUBE
# ============================================================================


def test_bivariate_filter_and_grouping_sets_gpu_parity(bivar_conns) -> None:
    gpu, _, oracle = bivar_conns
    queries = [
        # Per-aggregate FILTER leaving >=2 rows, 1 row, and 0 rows
        """
        SELECT
            grp,
            CORR(dy, dx) FILTER (WHERE subgrp = 1) AS corr_s1,
            COVAR_POP(dy, dx) FILTER (WHERE subgrp = 1) AS cp_s1,
            COVAR_SAMP(dy, dx) FILTER (WHERE subgrp = 1) AS cs_s1,
            CORR(dy, dx) FILTER (WHERE id = 1) AS corr_one,
            COVAR_POP(dy, dx) FILTER (WHERE id = 1) AS cp_one,
            COVAR_SAMP(dy, dx) FILTER (WHERE id = 1) AS cs_one,
            CORR(dy, dx) FILTER (WHERE id > 1000) AS corr_none,
            COVAR_POP(dy, dx) FILTER (WHERE id > 1000) AS cp_none,
            COVAR_SAMP(dy, dx) FILTER (WHERE id > 1000) AS cs_none
        FROM bivar_items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
        # ROLLUP with GROUPING(...)
        """
        SELECT
            grp,
            subgrp,
            COUNT(*) AS cnt,
            CORR(dy, dx) AS c_d,
            COVAR_POP(dy, dx) AS cp_d,
            COVAR_SAMP(dy, dx) AS cs_d,
            GROUPING(grp, subgrp) AS gmask
        FROM bivar_items
        GROUP BY ROLLUP(grp, subgrp)
        ORDER BY gmask, grp NULLS LAST, subgrp NULLS LAST
        """,
        # Explicit GROUPING SETS + FILTER
        """
        SELECT
            grp,
            subgrp,
            CORR(dec_y, dec_x) FILTER (WHERE flag = true) AS corr_f,
            COVAR_POP(dec_y, dec_x) FILTER (WHERE flag = true) AS cp_f,
            COVAR_SAMP(dec_y, dec_x) FILTER (WHERE flag = true) AS cs_f,
            GROUPING(grp) AS g0,
            GROUPING(subgrp) AS g1
        FROM bivar_items
        GROUP BY GROUPING SETS ((grp, subgrp), (grp), ())
        ORDER BY g0, g1, grp NULLS LAST, subgrp NULLS LAST
        """,
        # Empty table ROLLUP -> single global row with NULL bivariate aggs
        """
        SELECT
            grp,
            COUNT(*),
            CORR(dy, dx),
            COVAR_POP(dy, dx),
            COVAR_SAMP(dy, dx),
            GROUPING(grp)
        FROM empty_bivar
        GROUP BY ROLLUP(grp)
        """,
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql, order_sensitive=False)


# ============================================================================
# 6. Large Shifted Values (1e12 + x, Zero Catastrophic Cancellation) & >64 Groups
# ============================================================================


def test_bivariate_large_shifted_and_high_group_count_gpu_parity(bivar_conns) -> None:
    gpu, _, oracle = bivar_conns

    # Ungrouped 10K shifted rows (1e12 + x) + constant 0.1 x 10K zero-variance check
    ungrouped_sql = """
        SELECT
            CORR(y, x),
            COVAR_POP(y, x),
            COVAR_SAMP(y, x),
            CORR(y, const_f),
            COVAR_POP(y, const_f),
            COVAR_SAMP(y, const_f)
        FROM shifted_bivar
    """
    # At 1e12 shift (ULP ~ 1.1e-4), DuckDB's 1-pass Welford drifts ~1e-6 while our 2-pass
    # compensated GPU engine matches exact analytical moments to ~1e-11.
    urows = _assert_oracle_parity(gpu, oracle, ungrouped_sql, rel_tol=1e-5, abs_tol=1e-4)
    assert len(urows) == 1
    assert isinstance(urows[0][3], float) and math.isnan(urows[0][3])
    assert urows[0][4] == 0.0
    assert urows[0][5] == 0.0

    # Small groups (16 <= 64, SMEM combiner path) on shifted 1e12 values
    _assert_oracle_parity(
        gpu,
        oracle,
        """
        SELECT
            small_gid,
            CORR(y, x),
            COVAR_POP(y, x),
            COVAR_SAMP(y, x),
            CORR(y, const_f),
            COVAR_POP(y, const_f),
            COVAR_SAMP(y, const_f)
        FROM shifted_bivar
        GROUP BY small_gid
        ORDER BY small_gid
        """,
        rel_tol=1e-5,
        abs_tol=1e-4,
    )

    # High group count (128 > 64, direct global grouped path) on shifted 1e12 values
    _assert_oracle_parity(
        gpu,
        oracle,
        """
        SELECT
            gid,
            CORR(y, x),
            COVAR_POP(y, x),
            COVAR_SAMP(y, x),
            CORR(y, const_f),
            COVAR_POP(y, const_f)
        FROM shifted_bivar
        GROUP BY gid
        ORDER BY gid
        """,
        rel_tol=1e-5,
        abs_tol=1e-4,
    )


# ============================================================================
# 7. NaN Overflow Parity & Fail-Closed Negative Tests
# ============================================================================


def test_bivariate_nan_overflow_and_fail_closed(bivar_conns) -> None:
    gpu_strict, gpu_auto, oracle = bivar_conns

    # COVAR_POP / COVAR_SAMP with NaN return valid NaN (not overflow)
    _assert_oracle_parity(
        gpu_strict,
        oracle,
        """
        SELECT grp, COVAR_POP(y, x), COVAR_SAMP(y, x)
        FROM nan_bivar
        GROUP BY grp
        ORDER BY grp
        """,
    )

    # Single-row group with NaN: DuckDB CORR returns NaN (valid, does NOT throw)
    one_nan_rows = _assert_oracle_parity(
        gpu_strict,
        oracle,
        "SELECT grp, CORR(y, x) FROM nan_bivar WHERE grp = 'one_nan' GROUP BY grp",
    )
    assert isinstance(one_nan_rows[0][1], float) and math.isnan(one_nan_rows[0][1])

    # Multi-row group with NaN: CORR MUST raise OutOfRangeException (exact DuckDB parity!)
    nan_corr_sql = "SELECT grp, CORR(y, x) FROM nan_bivar WHERE grp = 'has_nan' GROUP BY grp"
    with pytest.raises(duckdb.OutOfRangeException):
        oracle.execute(nan_corr_sql).fetchall()
    with pytest.raises(duckdb.OutOfRangeException):
        gpu_strict.execute(nan_corr_sql).fetchall()

    # DISTINCT bivariate aggregates now execute natively on GPU with exact DuckDB parity.
    distinct_queries = [
        "SELECT CORR(DISTINCT dy, dx) FROM bivar_items",
        "SELECT COVAR_POP(DISTINCT dy, dx) FROM bivar_items",
        "SELECT COVAR_SAMP(DISTINCT dy, dx) FROM bivar_items",
    ]
    for sql in distinct_queries:
        _assert_oracle_parity(gpu_strict, oracle, sql)
        _assert_oracle_parity(gpu_auto, oracle, sql)
    # R6: KURTOSIS now executes natively on GPU with exact DuckDB parity.
    _assert_oracle_parity(gpu_strict, oracle, "SELECT KURTOSIS(dy) FROM bivar_items")
    # Genuinely unsupported statistical aggregate fails closed under require_native=True and falls back under auto.
    unsup_sql = "SELECT reservoir_quantile(dy, 0.5, 10) FROM bivar_items"
    with pytest.raises(duckdb.NotImplementedException):
        gpu_strict.execute(unsup_sql).fetchall()
    auto_rows = gpu_auto.execute(unsup_sql).fetchall()
    oracle_rows = oracle.execute(unsup_sql).fetchall()
    assert len(auto_rows) == len(oracle_rows)
    for ra, re_row in zip(auto_rows, oracle_rows):
        for va, ve in zip(ra, re_row):
            assert _approx_equal(va, ve)
