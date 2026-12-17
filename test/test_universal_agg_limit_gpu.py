# SPDX-License-Identifier: Apache-2.0
"""Comprehensive GPU vs live DuckDB 1.3.0 oracle suite for Wave 3 Stage 3.2 Part 1:
  - Extended Aggregates (ops 12..22): ARG_MIN/ARG_MAX, BOOL_AND/BOOL_OR, BIT_AND/BIT_OR/BIT_XOR,
    SUM(DISTINCT)/AVG(DISTINCT), scalar QUANTILE_CONT/QUANTILE_DISC/QUANTILE/MEDIAN
  - Fail-closed negative tests for list-returning quantiles
  - Universal per-aggregate FILTER (WHERE ...) across standard and extended aggregates
  - GROUPING SETS / ROLLUP / CUBE + GROUPING(...) bitmask (including empty-table ROLLUP/CUBE)
  - F11: Unsorted Scan + Filter + LIMIT [OFFSET] per-RG early-stop on multi-RG `.tzdb` tables
  - F12: Filter + inline E3 expression sort key + Top-N / Order-By (incl. checked overflow parity)

Every positive test executes under `require_native=True` (`mode="tqex-gpu"`), asserts
`selected_engine in ("tqex", "tenzza")`, `support_code == "SUPPORTED"`,
`cpu_fallback_executions == 0`, `native_physical_children == 0`, and verifies exact row parity
against an independent pure DuckDB 1.3.0 oracle connection.
"""

from __future__ import annotations

import ctypes
from datetime import date, datetime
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        match = re.fullmatch(r"(?:cuda|rocm|hip):(\d+)", raw)
        if match:
            return f"cuda:{match.group(1)}"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    for lib_name in ("libtqex_rocm_fast.so", "libtqex_libtorch.so"):
        lib_path = PROJECT_ROOT / "native" / "build" / lib_name
        if not lib_path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(lib_path))
            if hasattr(lib, "tqex_grouped_agg_v2_eval_ext_v1"):
                return "cuda:0"
        except Exception:
            pass
    return None


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Wave 3 universal GPU agg/limit suite requires a CUDA or ROCm/HIP GPU",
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
    assert status.get("selected_engine") in ("tqex", "tenzza"), (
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
) -> list[tuple[Any, ...]]:
    actual = gpu_conn.execute(sql).fetchall()
    st = gpu_conn.status()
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
            assert _approx_equal(va, ve), (
                f"Parity mismatch at row {idx} col {c} on SQL:\n  {sql}\n"
                f"  gpu row={ra!r}\n  oracle row={re_row!r}"
            )
    return actual


def _storage_stats_dict(conn: Any) -> dict[str, Any]:
    cur = conn.execute("SELECT * FROM tqex_storage_stats()")
    cols = [d[0] for d in cur.description]
    row = cur.fetchone()
    return dict(zip(cols, row))


def _seed_agg_tables(con: Any) -> None:
    con.execute(
        """
        CREATE TABLE items (
            id INT,
            grp VARCHAR,
            subgrp INT,
            iv INT,
            bv BIGINT,
            uv UINTEGER,
            fv FLOAT,
            dv DOUBLE,
            dec10 DECIMAL(10, 2),
            dec22 DECIMAL(22, 2),
            dt DATE,
            ts TIMESTAMP,
            s VARCHAR,
            flag BOOLEAN
        )
        """
    )
    rows = [
        (1, "A", 1, 10, 100, 7, 1.5, 10.5, Decimal("10.25"), Decimal("100000000000.25"),
         date(2024, 1, 1), datetime(2024, 1, 1, 0, 0, 0), "alpha", True),
        (2, "A", 1, 20, 200, 3, 2.5, 20.5, Decimal("20.50"), Decimal("200000000000.50"),
         date(2024, 1, 2), datetime(2024, 1, 1, 0, 0, 3), "beta", True),
        (3, "A", 1, 20, 200, 3, 2.5, 20.5, Decimal("20.50"), Decimal("200000000000.50"),
         date(2024, 1, 3), datetime(2024, 1, 1, 0, 0, 6), "gamma", True),
        (4, "A", 2, 30, 300, 5, float("nan"), float("nan"), Decimal("30.75"), Decimal("300000000000.75"),
         date(2024, 1, 4), datetime(2024, 1, 1, 0, 0, 9), "delta", False),
        (5, "A", 2, None, 400, None, 4.0, 40.0, None, None,
         None, None, None, None),
        (6, "B", 1, 5, 50, 15, -1.5, -10.5, Decimal("-10.25"), Decimal("-100000000000.25"),
         date(2024, 2, 1), datetime(2024, 2, 1, 12, 0, 0), "zebra", False),
        (7, "B", 1, 5, 50, 12, -1.5, -10.5, Decimal("-20.50"), Decimal("-200000000000.50"),
         date(2024, 2, 5), datetime(2024, 2, 1, 12, 0, 5), "apple", False),
        (8, "B", 2, 15, None, 10, 0.5, 5.25, Decimal("5.00"), Decimal("50000000000.00"),
         date(2024, 2, 10), datetime(2024, 2, 1, 12, 0, 10), "mango", None),
        (9, "C", 1, None, None, None, None, None, None, None,
         None, None, None, None),
        (10, "C", 2, None, None, None, None, None, None, None,
         None, None, None, None),
        (11, None, 1, 42, 420, 6, 3.25, 42.5, Decimal("42.00"), Decimal("420000000000.00"),
         date(2024, 3, 1), datetime(2024, 3, 1, 8, 30, 0), "null_grp_1", True),
        (12, None, 1, 12, 120, 14, 1.25, 12.5, Decimal("12.00"), Decimal("120000000000.00"),
         date(2024, 3, 2), datetime(2024, 3, 2, 8, 30, 0), "null_grp_2", False),
    ]
    con.executemany(
        "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.execute("CREATE TABLE empty_items AS SELECT * FROM items WHERE 1 = 0")


@pytest.fixture(scope="module")
def agg_conns(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("wave3_agg")
    db_path = tmp / "agg_suite.duckdb"
    oracle_db_path = tmp / "agg_suite_oracle.duckdb"
    setup_con = duckdb.connect(str(db_path), config={"threads": "4"})
    _seed_agg_tables(setup_con)
    setup_con.close()
    shutil.copy2(db_path, oracle_db_path)

    oracle = duckdb.connect(str(oracle_db_path), read_only=True, config={"threads": "4"})
    gpu_strict = tqex.connect(
        str(db_path),
        mode="tqex-gpu",
        device=_GPU_DEVICE,
        read_only=True,
        require_native=True,
    )
    gpu_auto = tqex.connect(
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
# 1. Extended Aggregates: ARG_MIN / ARG_MAX
# ============================================================================


def test_arg_min_arg_max_gpu_parity(agg_conns) -> None:
    gpu, _, oracle = agg_conns
    queries = [
        # Ungrouped numeric, float w/ NaN, VARCHAR values & order keys, NULL val/order skipping
        """
        SELECT
            arg_min(s, iv),
            arg_max(s, iv),
            argmin(iv, s),
            argmax(iv, s),
            min_by(s, dv),
            max_by(s, dv),
            arg_min(dec10, dt),
            arg_max(dec10, dt),
            arg_min(s, bv),
            arg_max(s, bv)
        FROM items
        """,
        # Grouped with all-NULL group 'C' and NULL group key
        """
        SELECT
            grp,
            arg_min(s, iv),
            arg_max(s, iv),
            arg_min(iv, dv),
            arg_max(iv, dv),
            arg_min(dec10, s),
            arg_max(dec10, s),
            arg_min(bv, id),
            arg_max(bv, id)
        FROM items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
        # Empty table (ungrouped -> 1 NULL row; grouped -> 0 rows)
        "SELECT arg_min(s, iv), arg_max(iv, s) FROM empty_items",
        "SELECT grp, arg_min(s, iv), arg_max(iv, s) FROM empty_items GROUP BY grp",
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql)


# ============================================================================
# 2. Extended Aggregates: BOOL_AND / BOOL_OR / BIT_AND / BIT_OR / BIT_XOR
# ============================================================================


def test_bool_and_bit_aggregates_gpu_parity(agg_conns) -> None:
    gpu, _, oracle = agg_conns
    queries = [
        """
        SELECT
            bool_and(flag),
            bool_or(flag),
            bit_and(iv),
            bit_or(iv),
            bit_xor(iv),
            bit_and(bv),
            bit_or(bv),
            bit_xor(bv),
            bit_and(uv),
            bit_or(uv),
            bit_xor(uv)
        FROM items
        """,
        """
        SELECT
            grp,
            bool_and(flag),
            bool_or(flag),
            bit_and(iv),
            bit_or(iv),
            bit_xor(iv),
            bit_and(uv),
            bit_or(uv),
            bit_xor(uv)
        FROM items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
        # Empty table
        """
        SELECT bool_and(flag), bool_or(flag), bit_and(iv), bit_or(iv), bit_xor(iv)
        FROM empty_items
        """,
        """
        SELECT grp, bool_and(flag), bit_and(iv), bit_or(iv), bit_xor(iv)
        FROM empty_items
        GROUP BY grp
        """,
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql)


# ============================================================================
# 3. Extended Aggregates: SUM(DISTINCT) / AVG(DISTINCT)
# ============================================================================


def test_sum_avg_distinct_gpu_parity(agg_conns) -> None:
    gpu, _, oracle = agg_conns
    queries = [
        """
        SELECT
            SUM(DISTINCT iv),
            SUM(DISTINCT bv),
            SUM(DISTINCT dv),
            SUM(DISTINCT dec10),
            SUM(DISTINCT dec22),
            AVG(DISTINCT iv),
            AVG(DISTINCT bv),
            AVG(DISTINCT dv),
            AVG(DISTINCT dec10),
            AVG(DISTINCT dec22)
        FROM items
        WHERE NOT isnan(dv) OR dv IS NULL
        """,
        """
        SELECT
            grp,
            COUNT(DISTINCT iv),
            SUM(DISTINCT iv),
            AVG(DISTINCT iv),
            SUM(DISTINCT dec10),
            AVG(DISTINCT dec10),
            SUM(DISTINCT dec22),
            AVG(DISTINCT dec22)
        FROM items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
        # Empty table
        "SELECT SUM(DISTINCT iv), AVG(DISTINCT dec10) FROM empty_items",
        "SELECT grp, SUM(DISTINCT iv), AVG(DISTINCT iv) FROM empty_items GROUP BY grp",
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql)


# ============================================================================
# 4. Scalar QUANTILE_CONT / QUANTILE_DISC / QUANTILE / MEDIAN + Fail-Closed List
# ============================================================================


def test_scalar_quantiles_and_median_gpu_parity(agg_conns) -> None:
    gpu, _, oracle = agg_conns
    queries = [
        # Multiple q values in [0, 1] + DESC + WITHIN GROUP
        """
        SELECT
            quantile_cont(iv, 0.0),
            quantile_cont(iv, 0.25),
            quantile_cont(iv, 0.5),
            quantile_cont(iv, 0.75),
            quantile_cont(iv, 1.0),
            quantile_cont(iv, -0.25),
            percentile_cont(0.25) WITHIN GROUP (ORDER BY iv DESC),
            quantile_disc(iv, 0.0),
            quantile_disc(iv, 0.25),
            quantile_disc(iv, 0.5),
            quantile_disc(iv, 0.75),
            quantile_disc(iv, 1.0),
            quantile_disc(iv, -0.25),
            percentile_disc(0.25) WITHIN GROUP (ORDER BY iv DESC)
        FROM items
        """,
        # Diverse types: FLOAT, DOUBLE, DATE -> TIMESTAMP, TIMESTAMP, narrow & wide DECIMAL, VARCHAR
        """
        SELECT
            quantile_cont(fv, 0.5),
            quantile_cont(dv, 0.5),
            quantile_cont(dt, 0.5),
            quantile_cont(ts, 0.5),
            quantile_cont(dec10, 0.5),
            quantile_cont(dec10, 0.75),
            quantile_cont(dec22, 0.5),
            quantile_disc(dt, 0.5),
            quantile_disc(ts, 0.5),
            quantile_disc(dec10, 0.5),
            quantile_disc(s, 0.5),
            quantile(s, 0.25),
            median(iv),
            median(fv),
            median(dv),
            median(dt),
            median(ts),
            median(dec10),
            median(dec22),
            median(s)
        FROM items
        WHERE NOT isnan(dv) OR dv IS NULL
        """,
        # Grouped quantiles & median across non-empty, 1-element, all-NULL, and NULL-key groups
        """
        SELECT
            grp,
            quantile_cont(iv, 0.5),
            quantile_cont(dec10, 0.5),
            quantile_cont(dt, 0.5),
            quantile_disc(s, 0.5),
            median(bv)
        FROM items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
        # Grouped > 16 mixed standard + extended aggregates (verifies multi-batch SortV2 alignment)
        """
        SELECT
            grp,
            COUNT(*),
            SUM(iv),
            AVG(iv),
            MIN(iv),
            MAX(iv),
            arg_min(s, iv),
            arg_max(s, iv),
            bool_and(flag),
            bool_or(flag),
            bit_and(iv),
            bit_or(iv),
            bit_xor(iv),
            SUM(DISTINCT iv),
            AVG(DISTINCT iv),
            quantile_cont(iv, 0.25),
            quantile_cont(iv, 0.5),
            quantile_cont(dec10, 0.5),
            quantile_cont(dt, 0.5),
            quantile_disc(s, 0.5),
            median(bv)
        FROM items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
        # Empty table
        """
        SELECT quantile_cont(iv, 0.5), quantile_disc(s, 0.5), median(dec10)
        FROM empty_items
        """,
        "SELECT grp, median(iv), quantile_cont(dec10, 0.5) FROM empty_items GROUP BY grp",
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql)


def test_list_quantile_fails_closed_under_require_native(agg_conns) -> None:
    gpu_strict, gpu_auto, oracle = agg_conns
    list_queries = [
        "SELECT quantile_cont(iv, [0.25, 0.75]) FROM items",
        "SELECT quantile_disc(iv, [0.25, 0.75]) FROM items",
        "SELECT grp, quantile(iv, [0.1, 0.5, 0.9]) FROM items GROUP BY grp ORDER BY grp NULLS LAST",
    ]
    for sql in list_queries:
        with pytest.raises(duckdb.NotImplementedException) as exc_info:
            gpu_strict.execute(sql).fetchall()
        assert "NATIVE_PLAN_UNAVAILABLE" in str(exc_info.value) or "list" in str(
            exc_info.value
        ).lower()

        # Under mode="auto" (require_native=False), falls back cleanly to DuckDB with exact parity.
        auto_rows = gpu_auto.execute(sql).fetchall()
        oracle_rows = oracle.execute(sql).fetchall()
        assert auto_rows == oracle_rows


# ============================================================================
# 5. Universal agg FILTER (WHERE ...) Across Standard & Extended Aggregates
# ============================================================================


def test_universal_agg_filter_gpu_parity(agg_conns) -> None:
    gpu, _, oracle = agg_conns
    queries = [
        # Standard aggs with mixed filtered & unfiltered + 0-match FILTER groups
        """
        SELECT
            grp,
            COUNT(*) AS cnt_all,
            COUNT(*) FILTER (WHERE iv >= 20) AS cnt_ge20,
            COUNT(iv) FILTER (WHERE flag = true) AS cnt_flag,
            SUM(bv) FILTER (WHERE iv >= 20) AS sum_ge20,
            AVG(dec10) FILTER (WHERE iv >= 20) AS avg_ge20,
            MIN(s) FILTER (WHERE iv >= 20) AS min_s_ge20,
            MAX(s) FILTER (WHERE s LIKE '%a%') AS max_s_like,
            COUNT(DISTINCT iv) FILTER (WHERE iv >= 20) AS cd_ge20
        FROM items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
        # Extended aggs with FILTER (incl. groups with 0 passing rows -> NULL)
        """
        SELECT
            grp,
            COUNT(*) FILTER (WHERE iv > 1000) AS zero_match_cnt,
            SUM(iv) FILTER (WHERE iv > 1000) AS zero_match_sum,
            arg_min(s, iv) FILTER (WHERE iv >= 10) AS amin_ge10,
            arg_max(s, iv) FILTER (WHERE iv > 1000) AS amax_none,
            bool_and(flag) FILTER (WHERE subgrp = 1) AS band_s1,
            bool_or(flag) FILTER (WHERE subgrp = 2) AS bor_s2,
            bit_and(iv) FILTER (WHERE iv >= 10) AS bitand_ge10,
            bit_or(uv) FILTER (WHERE subgrp = 1) AS bitor_s1,
            SUM(DISTINCT iv) FILTER (WHERE iv >= 10) AS sdist_ge10,
            AVG(DISTINCT dec10) FILTER (WHERE iv >= 10) AS adist_ge10,
            quantile_cont(iv, 0.5) FILTER (WHERE iv >= 10) AS qcont_ge10,
            quantile_disc(s, 0.5) FILTER (WHERE s LIKE '%a%') AS qdisc_like,
            median(dec10) FILTER (WHERE iv > 1000) AS med_none
        FROM items
        GROUP BY grp
        ORDER BY grp NULLS LAST
        """,
        # Ungrouped mixed standard + extended FILTER (incl. 0 passing rows)
        """
        SELECT
            COUNT(*) FILTER (WHERE iv > 9999),
            COUNT(DISTINCT iv) FILTER (WHERE iv > 9999),
            SUM(iv) FILTER (WHERE iv > 9999),
            arg_min(s, iv) FILTER (WHERE flag = true),
            quantile_cont(iv, 0.5) FILTER (WHERE iv >= 10),
            bool_and(flag) FILTER (WHERE subgrp = 1)
        FROM items
        """,
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql)


# ============================================================================
# 6. GROUPING SETS / ROLLUP / CUBE + GROUPING(...) Bitmask (incl. Empty Table)
# ============================================================================


def test_grouping_sets_rollup_cube_gpu_parity(agg_conns) -> None:
    gpu, _, oracle = agg_conns
    queries = [
        # ROLLUP with GROUPING(...) bitmasks and standard + extended aggs
        """
        SELECT
            grp,
            subgrp,
            COUNT(*) AS cnt,
            SUM(iv) AS sum_iv,
            arg_max(s, iv) AS top_s,
            median(iv) AS med_iv,
            GROUPING(grp) AS g_grp,
            GROUPING(subgrp) AS g_sub,
            GROUPING(grp, subgrp) AS g_both
        FROM items
        GROUP BY ROLLUP(grp, subgrp)
        ORDER BY g_both, grp NULLS LAST, subgrp NULLS LAST
        """,
        # CUBE with FILTER + GROUPING(...)
        """
        SELECT
            grp,
            subgrp,
            COUNT(*) AS cnt,
            COUNT(*) FILTER (WHERE flag = true) AS cnt_true,
            SUM(DISTINCT iv) AS sum_dist_iv,
            bool_or(flag) AS any_flag,
            GROUPING(grp, subgrp) AS gmask
        FROM items
        GROUP BY CUBE(grp, subgrp)
        ORDER BY gmask, grp NULLS LAST, subgrp NULLS LAST
        """,
        # Explicit GROUPING SETS (without global empty set, and with empty set)
        """
        SELECT
            grp,
            subgrp,
            COUNT(*) AS cnt,
            bit_or(uv) AS bor_uv,
            GROUPING(grp, subgrp) AS gmask
        FROM items
        GROUP BY GROUPING SETS ((grp, subgrp), (grp), (subgrp), ())
        ORDER BY gmask, grp NULLS LAST, subgrp NULLS LAST
        """,
        """
        SELECT
            grp,
            subgrp,
            COUNT(*) AS cnt,
            GROUPING(grp) AS g0,
            GROUPING(subgrp) AS g1
        FROM items
        GROUP BY GROUPING SETS ((grp), (subgrp))
        ORDER BY g0, g1, grp NULLS LAST, subgrp NULLS LAST
        """,
        # Empty-table ROLLUP & CUBE MUST emit the single global row (NULL, ..., COUNT=0, SUM=NULL, GROUPING=1/3)
        """
        SELECT grp, COUNT(*), SUM(iv), arg_min(s, iv), median(iv), GROUPING(grp)
        FROM empty_items
        GROUP BY ROLLUP(grp)
        """,
        """
        SELECT grp, subgrp, COUNT(*), SUM(bv), GROUPING(grp, subgrp)
        FROM empty_items
        GROUP BY CUBE(grp, subgrp)
        """,
        # Empty-table GROUPING SETS without () emits 0 rows
        """
        SELECT grp, subgrp, COUNT(*), GROUPING(grp, subgrp)
        FROM empty_items
        GROUP BY GROUPING SETS ((grp), (subgrp))
        """,
        # Non-empty table filtered to 0 rows + ROLLUP emits the global row
        """
        SELECT grp, COUNT(*), SUM(iv), GROUPING(grp)
        FROM items
        WHERE id < 0
        GROUP BY ROLLUP(grp)
        """,
    ]
    for sql in queries:
        _assert_oracle_parity(gpu, oracle, sql, order_sensitive=False)


# ============================================================================
# 7. F11: Multi-RG `.tzdb` Per-RG Early-Stop Unsorted LIMIT / OFFSET
# ============================================================================


def test_f11_tzdb_per_rg_early_stop_limit_offset(tmp_path: Path) -> None:
    n_rows = 1_200_000
    rg_size = 100_000  # 12 row groups (>= 10 RGs)

    ref_db = tmp_path / "f11_ref.duckdb"
    shell_db = tmp_path / "big_tz.duckdb"
    tzdb_path = tmp_path / "big_tz.tzdb"

    schema_ddl = """
        CREATE TABLE big_tz (
            id BIGINT,
            grp INT,
            val BIGINT,
            tag VARCHAR
        )
    """
    ref_con = duckdb.connect(str(ref_db), config={"threads": "4"})
    ref_con.execute("PRAGMA threads=1")
    ref_con.execute(schema_ddl)
    ref_con.execute(
        f"""
        INSERT INTO big_tz
        SELECT
            i AS id,
            CAST(i % 100 AS INT) AS grp,
            (i % 1000) - 200 AS val,
            'row_' || CAST(i % 50 AS VARCHAR) AS tag
        FROM range(0, {n_rows}) t(i)
        """
    )
    ref_con.close()

    shell_con = duckdb.connect(str(shell_db), config={"threads": "4"})
    shell_con.execute(schema_ddl)
    shell_con.close()

    writer = tqex.connect(str(ref_db), mode="auto", device=_GPU_DEVICE, cpu_threads=1)
    try:
        writer.execute(
            f"""
            COPY (SELECT * FROM big_tz ORDER BY id) TO '{tzdb_path}'
            (FORMAT TENZZA, TABLE_NAME 'big_tz', RG_SIZE {rg_size})
            """
        )
        info_cur = writer.execute("SELECT * FROM tqex_tzdb_info(?)", [str(tzdb_path)])
        info_cols = [d[0] for d in info_cur.description]
        info_row = dict(zip(info_cols, info_cur.fetchone()))
        total_rgs = int(info_row["num_rgs"])
        assert total_rgs >= 10, f"Expected >= 10 RGs in .tzdb, got {info_row}"
    finally:
        writer.close()

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    oracle.execute("PRAGMA threads=1")
    try:
        # Case A: Cold fresh connection, filter matches densely starting in RG 0 -> early stop!
        sql_a = "SELECT id, grp, val, tag FROM big_tz WHERE val > 10 LIMIT 10 OFFSET 5"
        gpu_a = tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            rows_a = gpu_a.execute(sql_a).fetchall()
            st_a = gpu_a.status()
            _assert_gpu_native(st_a, sql_a)
            sstats_a = _storage_stats_dict(gpu_a)
            assert sstats_a["rg_loaded"] > 0, f"Expected rg_loaded > 0, got {sstats_a}"
            assert sstats_a["rg_loaded"] < total_rgs, (
                f"F11 early-stop MUST load strictly fewer RGs than total_rgs={total_rgs}, "
                f"got {sstats_a}"
            )
            expected_a = oracle.execute(sql_a).fetchall()
            assert rows_a == expected_a
        finally:
            gpu_a.close()

        # Case B: Cold fresh connection with ZoneMap-prunable range + projection + LIMIT/OFFSET.
        sql_b = (
            "SELECT id, val * 2 + 1 AS v2, tag "
            "FROM big_tz "
            "WHERE id >= 500000 AND val > 0 "
            "LIMIT 15 OFFSET 5"
        )
        gpu_b = tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            rows_b = gpu_b.execute(sql_b).fetchall()
            st_b = gpu_b.status()
            _assert_gpu_native(st_b, sql_b)
            sstats_b = _storage_stats_dict(gpu_b)
            assert sstats_b["rg_pruned"] >= 4, (
                f"Expected ZoneMap pruning of early RGs, got {sstats_b}"
            )
            assert 0 < sstats_b["rg_loaded"] < total_rgs, (
                f"Expected early-stop rg_loaded < {total_rgs}, got {sstats_b}"
            )
            expected_b = oracle.execute(sql_b).fetchall()
            assert rows_b == expected_b
        finally:
            gpu_b.close()

        # Case C: LIMIT 0 loads 0 row groups!
        sql_c = "SELECT id, val FROM big_tz WHERE val > 0 LIMIT 0"
        gpu_c = tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            rows_c = gpu_c.execute(sql_c).fetchall()
            _assert_gpu_native(gpu_c.status(), sql_c)
            sstats_c = _storage_stats_dict(gpu_c)
            assert rows_c == []
            assert sstats_c["rg_loaded"] == 0, f"LIMIT 0 should load 0 RGs, got {sstats_c}"
        finally:
            gpu_c.close()

        # Case D: Multi-RG accumulation (`ConcatTcrTablesOnGpu` across multiple batches) + early stop!
        sql_e = "SELECT id, val, tag FROM big_tz WHERE val = 799 LIMIT 250 OFFSET 10"
        gpu_e = tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            rows_e = gpu_e.execute(sql_e).fetchall()
            _assert_gpu_native(gpu_e.status(), sql_e)
            sstats_e = _storage_stats_dict(gpu_e)
            assert 2 <= sstats_e["rg_loaded"] < total_rgs, (
                f"Expected multi-RG accumulation with early stop (2 <= rg_loaded < {total_rgs}), "
                f"got {sstats_e}"
            )
            expected_e = oracle.execute(sql_e).fetchall()
            assert rows_e == expected_e
        finally:
            gpu_e.close()

        # Case E: Extended aggs + GROUPING SETS also run natively over `.tzdb`!
        sql_d = (
            "SELECT grp % 5 AS g5, arg_max(tag, val), median(val), "
            "       SUM(DISTINCT grp), GROUPING(grp % 5) "
            "FROM big_tz WHERE id < 250000 "
            "GROUP BY ROLLUP(grp % 5)"
        )
        gpu_d = tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            read_only=True,
            require_native=True,
        )
        try:
            _assert_oracle_parity(gpu_d, oracle, sql_d, order_sensitive=False)
        finally:
            gpu_d.close()
    finally:
        oracle.close()


# ============================================================================
# 8. F12: Filter + Inline E3 Expression Sort Key + Top-N / Order-By + Overflow
# ============================================================================


def test_f12_filtered_expr_sort_topn_and_overflow_parity(tmp_path: Path) -> None:
    db_path = tmp_path / "f12_sort.duckdb"
    setup_con = duckdb.connect(str(db_path), config={"threads": "4"})
    setup_con.execute(
        """
        CREATE TABLE sdata (
            id INT,
            a INT,
            b INT,
            c BIGINT,
            d BIGINT,
            x DOUBLE,
            tag VARCHAR
        )
        """
    )
    setup_con.execute(
        """
        INSERT INTO sdata
        SELECT
            i AS id,
            CASE WHEN i % 17 = 0 THEN NULL ELSE CAST((i * 37) % 100 - 50 AS INT) END AS a,
            CASE WHEN i % 23 = 0 THEN NULL ELSE CAST((i * 13) % 40 - 20 AS INT) END AS b,
            CASE WHEN i % 19 = 0 THEN NULL ELSE CAST((i * 7) % 200 AS BIGINT) END AS c,
            CAST((i * 3) % 90 AS BIGINT) AS d,
            CAST((i % 50) AS DOUBLE) * 0.5 AS x,
            't_' || CAST(i % 30 AS VARCHAR) AS tag
        FROM range(0, 5000) t(i)
        """
    )
    # Checked INT32 overflow table (2147483647 * 2 overflows INT32!)
    setup_con.execute("CREATE TABLE ovf_t (id INT, a INT, b INT)")
    setup_con.execute(
        """
        INSERT INTO ovf_t VALUES
            (1, 10, 1),
            (2, 20, 2),
            (3, 30, 3),
            (4, 2147483647, 4),
            (5, 5, 5)
        """
    )
    setup_con.close()

    oracle_db_path = tmp_path / "f12_sort_oracle.duckdb"
    shutil.copy2(db_path, oracle_db_path)

    oracle = duckdb.connect(str(oracle_db_path), read_only=True, config={"threads": "4"})
    gpu = tqex.connect(
        str(db_path),
        mode="tqex-gpu",
        device=_GPU_DEVICE,
        read_only=True,
        require_native=True,
    )
    try:
        queries = [
            # Multi-key E3 expr sort keys with DESC/ASC, LIMIT, OFFSET, NULLs & deterministic tiebreak
            """
            SELECT id, a, b, c, d, tag
            FROM sdata
            WHERE id >= 100 AND d <> 0
            ORDER BY (a * 2 + b) DESC NULLS LAST, (c - d) ASC NULLS FIRST, id ASC
            LIMIT 10 OFFSET 5
            """,
            # Computed sort key also selected in output projection
            """
            SELECT id, (a * 2 + b) AS k1, (c - d) AS k2, tag
            FROM sdata
            WHERE d > 10 AND a IS NOT NULL
            ORDER BY k1 DESC NULLS FIRST, k2 ASC NULLS LAST, id ASC
            LIMIT 15 OFFSET 3
            """,
            # Full ORDER BY (no LIMIT) with inline E3 expression keys
            """
            SELECT id, a, b
            FROM sdata
            WHERE id < 250
            ORDER BY (a * 3 - b) ASC NULLS LAST, id ASC
            """,
            # Floating-point expression sort key with NULLS LAST & OFFSET
            """
            SELECT id, x, tag
            FROM sdata
            WHERE id >= 200 AND d < 60
            ORDER BY (x * 1.5 - CAST(d AS DOUBLE)) DESC NULLS LAST, id ASC
            LIMIT 20 OFFSET 10
            """,
            # Zero surviving rows after WHERE -> empty result
            """
            SELECT id, a, b
            FROM sdata
            WHERE id < 0
            ORDER BY (a * 2 + b) DESC, id ASC
            LIMIT 10 OFFSET 5
            """,
            # Overflow row filtered OUT by WHERE -> MUST succeed with exact parity!
            """
            SELECT id, a, b
            FROM ovf_t
            WHERE id <> 4
            ORDER BY (a * 2 + b) DESC, id ASC
            LIMIT 3
            """,
        ]
        for sql in queries:
            _assert_oracle_parity(gpu, oracle, sql, order_sensitive=True)

        # Checked overflow parity: surviving row has INT32_MAX * 2 -> MUST raise OutOfRangeException!
        for ovf_sql in (
            "SELECT id, a, b FROM ovf_t WHERE id >= 1 ORDER BY (a * 2) DESC LIMIT 3",
            "SELECT id, a, b FROM ovf_t ORDER BY (a * 2) DESC LIMIT 10 OFFSET 100",
        ):
            with pytest.raises(duckdb.OutOfRangeException):
                oracle.execute(ovf_sql).fetchall()
            with pytest.raises(duckdb.OutOfRangeException):
                gpu.execute(ovf_sql).fetchall()
    finally:
        gpu.close()
        oracle.close()
