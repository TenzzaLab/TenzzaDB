# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs live DuckDB 1.3.0 parity suite covering:
  1. Lowerer-vs-validator contract hardening (DATE - DATE -> BIGINT, DATE +/- INT -> DATE
     across multi-table joins, narrow DECIMAL arithmetic, SQLNULL in CASE/COALESCE/NULLIF/
     BETWEEN/comparisons, infinity dates).
  2. Extended temporal grouping coverage (EXTRACT/DATE_PART units & aliases, TIME_BUCKET
     with microsecond/month intervals & origin/offset, extended DATE_TRUNC, generalized
     DATE_DIFF, LAST_DAY, and extended GPU STRFTIME specifiers).
  3. Unique analytics coverage (COUNT(DISTINCT) FILTER with temporal functions, order-insensitive
     ORDER BY inside aggregates, idempotent DISTINCT on BIT_AND/BIT_OR/BOOL_AND/BOOL_OR/
     ANY_VALUE/MIN/MAX, general DISTINCT on STDDEV*/VAR*/MEDIAN/QUANTILE*/MODE/BIT_XOR/
     FSUM/FAVG, tuple COUNT(DISTINCT (a, b)), and whole-partition window COUNT/SUM/AVG/MIN/
     MAX(DISTINCT x) OVER (...)).

Every query is checked against a pure DuckDB CPU oracle (`threads=2`) in both default GPU mode
and `TENZZA_DISABLE_SPECIALIZATIONS=1`, asserting `selected_engine == 'tenzza'` and
`cpu_fallback_executions == 0`.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import math
import os
from pathlib import Path
import re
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
    reason="Expr/Temporal/Distinct differential parity suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_zero_fallbacks(status: dict[str, Any], ctx: str) -> None:
    assert status.get("selected_engine") == "tenzza", (
        f"{ctx}: expected selected_engine='tenzza', got status={status!r}"
    )
    assert status.get("support_code") == "SUPPORTED", (
        f"{ctx}: expected support_code='SUPPORTED', got status={status!r}"
    )
    assert status.get("cpu_fallback_executions", 0) == 0, (
        f"{ctx}: unexpected CPU fallback, status={status!r}"
    )


def _values_equal(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, list) and isinstance(ev, list):
        return len(av) == len(ev) and all(_values_equal(x, y) for x, y in zip(av, ev))
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime)) and isinstance(
        ev, (datetime.date, datetime.datetime)
    ):
        return type(av) is type(ev) and av == ev
    return av == ev


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]!r}\nexpected={expected[:10]!r}"
    )
    for r_idx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {r_idx} arity mismatch {len(ar)} != {len(er)}"
        for c_idx, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev), (
                f"{ctx}: mismatch at row {r_idx} col {c_idx}: "
                f"actual={av!r} ({type(av).__name__}) vs expected={ev!r} ({type(ev).__name__})"
            )


def _run_gpu_vs_cpu_matrix(
    db_path: Path,
    queries: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            require_native=True,
            read_only=True,
        )
        try:
            for name, sql in queries:
                actual = con.execute(sql).fetchall()
                ctx = f"disable_spec={disable_spec}/{name}"
                _assert_zero_fallbacks(tenzza.status(con), ctx)
                _assert_rows_equal(actual, expected[name], ctx)
        finally:
            con.close()


# =============================================================================
# 1. Lowerer-vs-Validator Contract Parity (DATE arithmetic, narrow DECIMAL, SQLNULL)
# =============================================================================


def _build_contract_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE orders_t (
                o_orderkey INTEGER NOT NULL,
                o_orderdate DATE,
                o_prio VARCHAR
            );
            CREATE TABLE lineitem_t (
                l_orderkey INTEGER NOT NULL,
                l_linenum INTEGER NOT NULL,
                l_shipdate DATE,
                l_commitdate DATE,
                l_shift_i32 INTEGER,
                l_shift_i64 BIGINT,
                l_price DECIMAL(5, 2),
                l_disc DECIMAL(5, 2),
                l_tax DECIMAL(9, 2),
                l_tag VARCHAR
            );
            INSERT INTO orders_t VALUES
                (1, DATE '1995-03-10', '1-URGENT'),
                (2, DATE '1996-02-29', '2-HIGH'),
                (3, DATE '1969-12-28', '3-MEDIUM'),
                (4, NULL,              '4-NOT SPECIFIED'),
                (5, DATE '2020-01-01', '5-LOW'),
                (6, DATE 'infinity',   '1-URGENT'),
                (7, DATE '-infinity',  '2-HIGH');
            INSERT INTO lineitem_t VALUES
                (1, 1, DATE '1995-03-15', DATE '1995-03-12',  5,   5,  12.34,  0.05,  100.25, 'a'),
                (1, 2, DATE '1995-03-08', DATE '1995-03-20', -3,  -7, -45.50,  0.10,  250.00, NULL),
                (2, 1, DATE '1996-03-05', DATE '1996-02-29',  1, 366,  99.99,  0.02,   15.75, 'b'),
                (2, 2, NULL,              DATE '1996-03-01',  0,   0,  NULL,   0.04,   NULL,  'c'),
                (3, 1, DATE '1970-01-02', DATE '1969-12-31', 10, -10,  50.00,  0.00,    1.00, 'd'),
                (4, 1, DATE '1998-06-01', DATE '1998-05-15',  2,   2,  10.00,  0.01,   20.00, 'e'),
                (5, 1, DATE '2020-01-01', DATE '2019-12-30', 31,  -1,   0.00,  0.08,   -5.50, 'f'),
                (6, 1, DATE '2021-05-01', DATE '2021-05-01',  4,   4,  25.00,  0.03,   30.00, 'g'),
                (7, 1, DATE '2021-05-01', DATE '2021-05-01', -4,  -4,  25.00,  0.03,   30.00, 'h');
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def test_lowerer_validator_contract_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "contract_parity.db"
    _build_contract_db(db_path)

    queries = [
        (
            "join_date_diff_sub_and_add_int",
            """
            SELECT
                o.o_orderkey,
                l.l_linenum,
                l.l_shipdate - o.o_orderdate AS ship_lag,
                l.l_shipdate - l.l_commitdate AS commit_lag,
                l.l_shipdate + l.l_shift_i32 AS ship_plus_i32,
                l.l_shipdate - l.l_shift_i32 AS ship_minus_i32,
                l.l_shipdate + CAST(l.l_shift_i64 AS INTEGER) AS ship_plus_i64,
                l.l_shipdate - CAST(l.l_shift_i64 AS INTEGER) AS ship_minus_i64,
                l.l_shift_i32 + l.l_commitdate AS i32_plus_date
            FROM orders_t o
            JOIN lineitem_t l ON o.o_orderkey = l.l_orderkey
            WHERE o.o_orderkey <= 5
            ORDER BY o.o_orderkey, l.l_linenum
            """,
        ),
        (
            "join_residual_date_sub_predicate",
            """
            SELECT
                o.o_orderkey,
                COUNT(*) AS cnt,
                SUM(l.l_shipdate - o.o_orderdate) AS sum_lag
            FROM orders_t o
            JOIN lineitem_t l
              ON o.o_orderkey = l.l_orderkey
             AND (l.l_shipdate - o.o_orderdate) >= 0
            WHERE o.o_orderkey <= 5
            GROUP BY o.o_orderkey
            ORDER BY o.o_orderkey
            """,
        ),
        (
            "date_sub_with_infinity_and_null",
            """
            SELECT
                o.o_orderkey,
                o.o_orderdate + 5::INTEGER AS d_add,
                o.o_orderdate - 5::INTEGER AS d_sub
            FROM orders_t o
            ORDER BY o.o_orderkey
            """,
        ),
        (
            "narrow_decimal_arithmetic_and_unary",
            """
            SELECT
                l_orderkey,
                l_linenum,
                l_price + l_disc AS s1,
                l_price - l_disc AS s2,
                l_price * l_disc AS prod,
                -l_price AS neg_p,
                ABS(l_price) AS abs_p,
                l_tax + l_price AS mixed_dec
            FROM lineitem_t
            ORDER BY l_orderkey, l_linenum
            """,
        ),
        (
            "sqlnull_case_coalesce_nullif_between",
            """
            SELECT
                l_orderkey,
                l_linenum,
                CASE WHEN l_shift_i32 > 0 THEN NULL ELSE l_price END AS case_null_dec,
                CASE WHEN l_shift_i32 > 0 THEN l_tag ELSE NULL END AS case_null_str,
                COALESCE(NULL, l_shift_i32, 99) AS coal_null_i32,
                COALESCE(NULL, l_shipdate) AS coal_null_date,
                NULLIF(l_shift_i32, NULL) AS nullif_rhs_null,
                NULLIF(NULL, l_shift_i32) AS nullif_lhs_null,
                (l_shift_i32 BETWEEN NULL AND 5) AS btw_null_lo,
                (l_shift_i32 BETWEEN -5 AND NULL) AS btw_null_hi,
                NOT CAST(NULL AS BOOLEAN) AS not_null_bool
            FROM lineitem_t
            ORDER BY l_orderkey, l_linenum
            """,
        ),
    ]
    _run_gpu_vs_cpu_matrix(db_path, queries, monkeypatch)


# =============================================================================
# 2. Area 4 D4 — General Temporal Grouping Coverage
# =============================================================================


def _build_temporal_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE temp_t (
                id INTEGER NOT NULL,
                grp VARCHAR NOT NULL,
                d DATE,
                d2 DATE,
                ts TIMESTAMP,
                ts2 TIMESTAMP,
                val DOUBLE
            );
            INSERT INTO temp_t VALUES
                (1,  'a', DATE '2019-12-30', DATE '2020-01-05', TIMESTAMP '2019-12-30 23:45:12.123456', TIMESTAMP '2020-01-05 01:10:00.654321', 10.0),
                (2,  'a', DATE '2020-01-01', DATE '2020-02-29', TIMESTAMP '2020-01-01 00:00:00.000000', TIMESTAMP '2020-02-29 12:30:45.000001', 20.0),
                (3,  'a', DATE '2020-12-31', DATE '2021-01-01', TIMESTAMP '2020-12-31 12:00:00.500000', TIMESTAMP '2021-01-01 13:15:30.999999', 30.0),
                (4,  'b', DATE '2021-01-01', DATE '2020-12-31', TIMESTAMP '2021-01-01 00:05:09.007008', TIMESTAMP '2020-12-31 23:55:59.000000', 40.0),
                (5,  'b', DATE '2021-01-03', DATE '2021-01-04', TIMESTAMP '2021-01-03 18:22:33.445566', TIMESTAMP '2021-01-04 06:00:00.000000', 50.0),
                (6,  'b', DATE '2021-01-04', DATE '2024-02-29', TIMESTAMP '2021-01-04 09:08:07.000123', TIMESTAMP '2024-02-29 23:59:59.999999', 60.0),
                (7,  'c', DATE '1969-12-31', DATE '1970-01-01', TIMESTAMP '1969-12-31 23:59:59.123456', TIMESTAMP '1970-01-01 00:00:00.000000', 70.0),
                (8,  'c', DATE '1999-12-31', DATE '2000-01-01', TIMESTAMP '1999-12-31 11:59:59.999000', TIMESTAMP '2000-01-01 00:00:01.000000', 80.0),
                (9,  'c', DATE '2000-01-01', DATE '2001-01-01', TIMESTAMP '2000-01-01 00:00:00.000000', TIMESTAMP '2001-01-01 00:00:00.000000', 90.0),
                (10, 'd', DATE '2024-02-29', DATE '2023-02-28', TIMESTAMP '2024-02-29 15:04:05.789012', TIMESTAMP '2023-02-28 15:04:05.000000', 100.0),
                (11, 'd', DATE '2025-07-04', DATE '2025-07-04', TIMESTAMP '2025-07-04 00:00:00.000000', TIMESTAMP '2025-07-04 23:59:59.999999', 110.0),
                (12, 'd', NULL,              DATE '2025-01-01', NULL,                                  TIMESTAMP '2025-01-01 00:00:00.000000', 120.0),
                (13, 'e', DATE 'infinity',   DATE '2025-01-01', TIMESTAMP 'infinity',                  TIMESTAMP '2025-01-01 00:00:00.000000', 130.0),
                (14, 'e', DATE '-infinity',  DATE '2025-01-01', TIMESTAMP '-infinity',                 TIMESTAMP '2025-01-01 00:00:00.000000', 140.0),
                (15, 'e', DATE '1900-02-28', DATE '1900-03-01', TIMESTAMP '1900-02-28 05:06:07.000000', TIMESTAMP '1900-03-01 05:06:07.000000', 150.0);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def test_extended_temporal_grouping_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "temporal_parity.db"
    _build_temporal_db(db_path)

    queries = [
        (
            "extract_date_part_all_units_proj",
            """
            SELECT
                id,
                EXTRACT('isodow' FROM d) AS d_isodow,
                EXTRACT('isoyear' FROM d) AS d_isoyear,
                EXTRACT('yearweek' FROM d) AS d_yearweek,
                EXTRACT('decade' FROM d) AS d_decade,
                EXTRACT('century' FROM d) AS d_century,
                EXTRACT('millennium' FROM d) AS d_millennium,
                EXTRACT('era' FROM d) AS d_era,
                EXTRACT('julian' FROM d) AS d_julian,
                DATE_PART('weekday', d) AS d_weekday,
                DATE_PART('weekofyear', d) AS d_weekofyear,
                isodow(ts) AS ts_isodow,
                isoyear(ts) AS ts_isoyear,
                yearweek(ts) AS ts_yearweek,
                decade(ts) AS ts_decade,
                century(ts) AS ts_century,
                millennium(ts) AS ts_millennium,
                era(ts) AS ts_era,
                millisecond(ts) AS ts_ms,
                microsecond(ts) AS ts_us,
                julian(ts) AS ts_julian
            FROM temp_t
            ORDER BY id
            """,
        ),
        (
            "extract_isoyear_yearweek_groupby",
            """
            SELECT
                EXTRACT('isoyear' FROM d) AS iy,
                EXTRACT('yearweek' FROM d) AS yw,
                EXTRACT('decade' FROM d) AS dec,
                COUNT(*) AS cnt,
                SUM(val) AS sval
            FROM temp_t
            GROUP BY 1, 2, 3
            ORDER BY 1 NULLS LAST, 2 NULLS LAST, 3 NULLS LAST
            """,
        ),
        (
            "time_bucket_micros_and_months_proj",
            """
            SELECT
                id,
                TIME_BUCKET(INTERVAL '7 days', d) AS tb_d_7d,
                TIME_BUCKET(INTERVAL '3 days', d, DATE '2020-01-10') AS tb_d_3d_orig,
                TIME_BUCKET(INTERVAL '7 days', d, INTERVAL '-1 day') AS tb_d_7d_off,
                TIME_BUCKET(INTERVAL '2 months', d) AS tb_d_2m,
                TIME_BUCKET(INTERVAL '1 year', d, DATE '2020-06-01') AS tb_d_1y_orig,
                TIME_BUCKET(INTERVAL '15 minutes', ts) AS tb_ts_15m,
                TIME_BUCKET(INTERVAL '6 hours', ts, TIMESTAMP '2020-01-01 03:00:00') AS tb_ts_6h_orig,
                TIME_BUCKET(INTERVAL '1 hour', ts, INTERVAL '30 minutes') AS tb_ts_1h_off,
                TIME_BUCKET(INTERVAL '3 months', ts) AS tb_ts_3m,
                TIME_BUCKET(INTERVAL '3 months', ts, INTERVAL '1 month') AS tb_ts_3m_off
            FROM temp_t
            ORDER BY id
            """,
        ),
        (
            "time_bucket_groupby",
            """
            SELECT
                TIME_BUCKET(INTERVAL '1 month', ts) AS tb,
                COUNT(*) AS cnt,
                SUM(val) AS sval
            FROM temp_t
            GROUP BY 1
            ORDER BY 1 NULLS LAST
            """,
        ),
        (
            "date_trunc_extended_units_proj_and_groupby",
            """
            SELECT
                id,
                DATE_TRUNC('microsecond', ts) AS tr_us,
                DATE_TRUNC('millisecond', ts) AS tr_ms,
                DATE_TRUNC('decade', ts) AS tr_dec_ts,
                DATE_TRUNC('century', ts) AS tr_cent_ts,
                DATE_TRUNC('millennium', ts) AS tr_mil_ts,
                DATE_TRUNC('decade', d) AS tr_dec_d,
                DATE_TRUNC('century', d) AS tr_cent_d,
                DATE_TRUNC('millennium', d) AS tr_mil_d
            FROM temp_t
            ORDER BY id
            """,
        ),
        (
            "date_trunc_decade_groupby",
            """
            SELECT
                DATE_TRUNC('decade', d) AS dec_d,
                DATE_TRUNC('millisecond', ts) AS ms_ts,
                COUNT(*) AS cnt,
                MIN(id) AS min_id
            FROM temp_t
            GROUP BY 1, 2
            ORDER BY min_id
            """,
        ),
        (
            "date_diff_all_units_and_last_day",
            """
            SELECT
                id,
                DATE_DIFF('year', d, d2) AS dd_y,
                DATE_DIFF('quarter', d, d2) AS dd_q,
                DATE_DIFF('month', d, d2) AS dd_m,
                DATE_DIFF('week', d, d2) AS dd_w,
                DATE_DIFF('day', d, d2) AS dd_d,
                DATE_DIFF('hour', ts, ts2) AS dd_h,
                DATE_DIFF('minute', ts, ts2) AS dd_min,
                DATE_DIFF('second', ts, ts2) AS dd_s,
                DATE_DIFF('millisecond', ts, ts2) AS dd_ms,
                DATE_DIFF('microsecond', ts, ts2) AS dd_us,
                DATE_DIFF('decade', d, d2) AS dd_dec,
                DATE_DIFF('century', d, d2) AS dd_cent,
                DATE_DIFF('millennium', d, d2) AS dd_mil,
                DATE_DIFF('isoyear', d, d2) AS dd_iy,
                LAST_DAY(d) AS ld_d,
                LAST_DAY(ts) AS ld_ts
            FROM temp_t
            ORDER BY id
            """,
        ),
        (
            "strftime_extended_specifiers",
            """
            SELECT
                id,
                STRFTIME(d, '%G-W%V-%u %W/%U %y %h %x') AS s_date,
                STRFTIME(ts, '%G %I:%M:%S.%g.%f %p %T %c') AS s_ts_full,
                STRFTIME(ts, '%H:%M:%S.%g.%f.%n') AS s_ts_ns,
                STRFTIME(ts, '%-d/%-m/%-y %-H:%-I:%-M:%-S %-j %X') AS s_ts_unpad
            FROM temp_t
            ORDER BY id
            """,
        ),
        (
            "strftime_groupby_iso_week",
            """
            SELECT
                STRFTIME(d, '%G-W%V') AS iso_yw,
                COUNT(*) AS cnt,
                SUM(val) AS sval
            FROM temp_t
            GROUP BY 1
            ORDER BY 1 NULLS LAST
            """,
        ),
    ]
    _run_gpu_vs_cpu_matrix(db_path, queries, monkeypatch)


# =============================================================================
# 3. Area 4 D1 — General Unique Analytics Coverage
# =============================================================================


def _build_distinct_analytics_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE u_t (
                id INTEGER NOT NULL,
                grp VARCHAR,
                subgrp INTEGER,
                d DATE,
                d2 DATE,
                x_i32 INTEGER,
                x_dbl DOUBLE,
                x_dec DECIMAL(10, 2),
                x_str VARCHAR,
                bits INTEGER,
                flag BOOLEAN,
                const_grp VARCHAR
            );
            INSERT INTO u_t VALUES
                -- grp 'g1': multiple duplicates + distinct values + NULL
                (1,  'g1', 1, DATE '2024-01-15', DATE '2024-01-20', 10,   10.0, 10.50, 'alpha', 6,  TRUE,  'c1'),
                (2,  'g1', 1, DATE '2024-02-10', DATE '2024-02-18', 10,   10.0, 10.50, 'alpha', 6,  TRUE,  'c1'),
                (3,  'g1', 2, DATE '2024-04-05', DATE '2024-04-25', 20,   20.5, 20.25, 'beta',  3,  TRUE,  'c1'),
                (4,  'g1', 2, DATE '2024-07-19', DATE '2024-07-22', 20,   20.5, 20.25, 'beta',  3,  FALSE, 'c1'),
                (5,  'g1', 2, DATE '2024-10-01', DATE '2024-10-15', 40,   40.0, 40.00, 'gamma', 5,  TRUE,  'c1'),
                (6,  'g1', 1, DATE '2024-11-11', DATE '2024-11-12', NULL, NULL, NULL,  NULL,    NULL, NULL, 'c1'),
                -- grp 'g2': single distinct value repeated (tests STDDEV_SAMP -> NULL, STDDEV_POP -> 0, MODE exact)
                (7,  'g2', 1, DATE '2024-03-01', DATE '2024-03-10', 15,   15.0, 15.00, 'only',  7,  TRUE,  'c2'),
                (8,  'g2', 1, DATE '2024-03-02', DATE '2024-03-12', 15,   15.0, 15.00, 'only',  7,  TRUE,  'c2'),
                (9,  'g2', 2, DATE '2024-06-15', DATE '2024-06-20', NULL, NULL, NULL,  NULL,    7,  TRUE,  'c2'),
                -- grp 'g3': all-NULL values (group MUST still appear with NULL aggs / 0 counts!)
                (10, 'g3', 1, DATE '2024-08-01', DATE '2024-08-05', NULL, NULL, NULL,  NULL,    NULL, NULL, 'c3'),
                (11, 'g3', 1, DATE '2024-09-01', DATE '2024-09-09', NULL, NULL, NULL,  NULL,    NULL, NULL, 'c3'),
                -- grp NULL: NULL partition/group key
                (12, NULL, 1, DATE '2024-05-01', DATE '2024-05-11', 5,    5.0,   5.00, 'n1',    1,  FALSE, 'cn'),
                (13, NULL, 1, DATE '2024-05-02', DATE '2024-05-12', 5,    5.0,   5.00, 'n1',    1,  FALSE, 'cn'),
                (14, NULL, 2, DATE '2024-12-20', DATE '2024-12-30', 25,   25.0, 25.00, 'n2',    2,  FALSE, 'cn');
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def test_unique_analytics_distinct_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "unique_analytics.db"
    _build_distinct_analytics_db(db_path)

    queries = [
        (
            "count_distinct_filter_temporal_fns",
            """
            SELECT
                grp,
                COUNT(DISTINCT x_i32) FILTER (WHERE quarter(d) IN (1, 2)) AS cd_q12,
                COUNT(DISTINCT x_str) FILTER (WHERE dayofweek(d) >= 1 AND isodow(d) <= 5) AS cd_wkday,
                COUNT(DISTINCT x_i32) FILTER (WHERE date_diff('day', d, d2) >= 5) AS cd_ddiff,
                COUNT(DISTINCT x_i32) FILTER (WHERE last_day(d) >= DATE '2024-06-30') AS cd_lday,
                COUNT(DISTINCT x_i32) FILTER (WHERE time_bucket(INTERVAL '3 months', d) >= DATE '2024-04-01') AS cd_tb,
                COUNT(DISTINCT x_i32) FILTER (WHERE strftime(d, '%G') = '2024' AND yearweek(d) >= 202401) AS cd_sf
            FROM u_t
            GROUP BY grp
            ORDER BY grp NULLS LAST
            """,
        ),
        (
            "ordered_and_idempotent_distinct_aggs",
            """
            SELECT
                grp,
                COUNT(DISTINCT x_i32 ORDER BY x_i32 DESC) AS cd_ord,
                SUM(DISTINCT x_i32 ORDER BY x_i32) AS sd_ord,
                AVG(DISTINCT x_dbl ORDER BY x_dbl DESC) AS ad_ord,
                BIT_AND(DISTINCT bits) AS band_d,
                BIT_OR(DISTINCT bits) AS bor_d,
                BOOL_AND(DISTINCT flag) AS bool_and_d,
                BOOL_OR(DISTINCT flag) AS bool_or_d,
                ANY_VALUE(DISTINCT const_grp) AS any_d,
                MIN(DISTINCT x_i32) AS min_d,
                MAX(DISTINCT x_str) AS max_d
            FROM u_t
            GROUP BY grp
            ORDER BY grp NULLS LAST
            """,
        ),
        (
            "general_distinct_stat_quantile_bitwise_kahan_grouped",
            """
            SELECT
                grp,
                COUNT(*) AS total_rows,
                SUM(x_i32) AS plain_sum,
                STDDEV(DISTINCT x_i32) AS sd_i32,
                STDDEV_SAMP(DISTINCT x_dbl) AS sd_samp,
                STDDEV_POP(DISTINCT x_dbl) AS sd_pop,
                VARIANCE(DISTINCT x_dbl) AS var_s,
                VAR_SAMP(DISTINCT x_i32) AS var_samp_i,
                VAR_POP(DISTINCT x_i32) AS var_pop_i,
                MEDIAN(DISTINCT x_i32) AS med_d,
                QUANTILE_CONT(DISTINCT x_dbl, 0.25) AS qc_25,
                QUANTILE_DISC(DISTINCT x_i32, 0.75) AS qd_75,
                QUANTILE_CONT(DISTINCT x_dbl, [0.25, 0.5, 0.75]) AS mqc_d,
                QUANTILE_DISC(DISTINCT x_i32, [0.25, 0.75]) AS mqd_d,
                BIT_XOR(DISTINCT bits) AS bxor_d,
                FSUM(DISTINCT x_dbl) AS fsum_d,
                FAVG(DISTINCT x_dbl) AS favg_d
            FROM u_t
            GROUP BY grp
            ORDER BY grp NULLS LAST
            """,
        ),
        (
            "general_distinct_ungrouped_and_filtered",
            """
            SELECT
                STDDEV_SAMP(DISTINCT x_dbl) AS sd_all,
                VAR_POP(DISTINCT x_i32) AS vp_all,
                MEDIAN(DISTINCT x_i32) AS med_all,
                QUANTILE_CONT(DISTINCT x_dbl, 0.5) FILTER (WHERE subgrp = 1) AS qc_filt,
                BIT_XOR(DISTINCT bits) FILTER (WHERE subgrp = 2) AS bx_filt,
                FSUM(DISTINCT x_dbl) FILTER (WHERE id > 1000) AS fsum_empty,
                FAVG(DISTINCT x_dbl) AS favg_all,
                COUNT(DISTINCT (subgrp, x_i32)) AS cd_pair
            FROM u_t
            """,
        ),
        (
            "general_distinct_with_rollup_and_grouping",
            """
            SELECT
                grp,
                subgrp,
                GROUPING(grp, subgrp) AS gmask,
                COUNT(*) AS cnt,
                STDDEV_POP(DISTINCT x_dbl) AS sd_pop_d,
                MEDIAN(DISTINCT x_i32) AS med_d,
                BIT_XOR(DISTINCT bits) AS bxor_d
            FROM u_t
            GROUP BY ROLLUP (grp, subgrp)
            ORDER BY gmask, grp NULLS LAST, subgrp NULLS LAST
            """,
        ),
        (
            "mode_distinct_deterministic_groups",
            """
            SELECT
                grp,
                MODE(DISTINCT x_i32) AS mode_d_i32,
                MODE(DISTINCT x_str) AS mode_d_str
            FROM u_t
            WHERE grp IN ('g2', 'g3')
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "window_whole_partition_distinct_aggs",
            """
            SELECT
                id,
                COUNT(DISTINCT x_i32) OVER (PARTITION BY grp) AS w_cd_i32,
                COUNT(DISTINCT x_str) OVER (PARTITION BY grp) AS w_cd_str,
                COUNT(DISTINCT (subgrp, x_i32)) OVER (PARTITION BY grp) AS w_cd_pair,
                SUM(DISTINCT x_i32) OVER (PARTITION BY grp) AS w_sd_i32,
                SUM(DISTINCT x_dec) OVER (PARTITION BY grp) AS w_sd_dec,
                AVG(DISTINCT x_dbl) OVER (PARTITION BY grp) AS w_ad_dbl,
                AVG(DISTINCT x_dec) OVER (PARTITION BY grp) AS w_ad_dec,
                MIN(DISTINCT x_i32) OVER (PARTITION BY grp) AS w_min_d,
                MAX(DISTINCT x_str) OVER (PARTITION BY grp) AS w_max_d,
                COUNT(DISTINCT x_i32) OVER () AS w_cd_global,
                SUM(DISTINCT x_i32) OVER () AS w_sd_global,
                AVG(DISTINCT x_dbl) OVER () AS w_ad_global,
                COUNT(DISTINCT x_i32) OVER (
                    PARTITION BY grp ORDER BY id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                ) AS w_cd_explicit_full
            FROM u_t
            ORDER BY id
            """,
        ),
    ]
    _run_gpu_vs_cpu_matrix(db_path, queries, monkeypatch)

    # Also verify MODE(DISTINCT x) on multi-distinct groups returns a valid distinct non-NULL member.
    device = _GPU_DEVICE
    assert device is not None
    con = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True
    )
    try:
        rows = con.execute(
            "SELECT grp, MODE(DISTINCT x_i32) FROM u_t GROUP BY grp ORDER BY grp NULLS LAST"
        ).fetchall()
        _assert_zero_fallbacks(tenzza.status(con), "mode_distinct_membership")
        by_grp = {g: v for g, v in rows}
        assert by_grp["g1"] in {10, 20, 40}
        assert by_grp["g2"] == 15
        assert by_grp["g3"] is None
        assert by_grp[None] in {5, 25}
    finally:
        con.close()


# =============================================================================
# 4. R3 Review Hotfix Regressions (P0-1, P0-2, P1-2, P2-1)
# =============================================================================


def test_r3_review_hotfix_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _GPU_DEVICE
    assert device is not None

    db_path = tmp_path / "r3_hotfix_regressions.db"
    setup_con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        setup_con.execute(
            """
            CREATE TABLE ord_any_t (
                grp VARCHAR,
                ord_k INTEGER,
                val VARCHAR,
                const_v INTEGER
            );
            INSERT INTO ord_any_t VALUES
                ('g1', 10, 'first_asc',  7),
                ('g1', 20, 'mid_val',    7),
                ('g1', 30, 'first_desc', 7),
                ('g2',  1, 'alpha',      9),
                ('g2',  2, 'omega',      9),
                ('g2',  3, NULL,         9);

            CREATE TABLE date_edge_t (
                id INTEGER NOT NULL,
                d DATE,
                n INTEGER
            );
            INSERT INTO date_edge_t VALUES
                (1, DATE 'infinity',   -2147483648),
                (2, DATE '-infinity',  -2147483648),
                (3, NULL,              -2147483648),
                (4, DATE '1970-01-01',  2147483646),
                (5, DATE '1969-12-22', -2147483648),
                (6, DATE '1970-01-01',  NULL),
                (7, DATE 'infinity',    NULL);

            CREATE TABLE date_ovf_plus_t (id INTEGER NOT NULL, d DATE, n INTEGER);
            INSERT INTO date_ovf_plus_t VALUES (1, DATE '1970-01-01', 2147483647);

            CREATE TABLE date_ovf_minus_t (id INTEGER NOT NULL, d DATE, n INTEGER);
            INSERT INTO date_ovf_minus_t VALUES (1, DATE '1970-01-01', 2147483647);

            CREATE TABLE tb_edge_t (
                id INTEGER NOT NULL,
                d DATE,
                orig DATE
            );
            INSERT INTO tb_edge_t VALUES
                (1, DATE '5877642-06-25 (BC)', NULL),
                (2, DATE '5877642-06-25 (BC)', DATE 'infinity'),
                (3, DATE '5877642-06-25 (BC)', DATE '-infinity'),
                (4, DATE 'infinity',            DATE '1970-01-01'),
                (5, DATE 'infinity',            NULL),
                (6, DATE 'infinity',            DATE 'infinity');

            CREATE TABLE tb_ovf_t (id INTEGER NOT NULL, d DATE);
            INSERT INTO tb_ovf_t VALUES (1, DATE '5877642-06-25 (BC)');

            CREATE TABLE empty_tbl (grp VARCHAR, x DOUBLE, xi INTEGER);
            CHECKPOINT;
            """
        )
    finally:
        setup_con.close()

    # P0-1a: Unordered ANY_VALUE(DISTINCT x) / ARBITRARY(DISTINCT x) stays native GPU (0 fallbacks).
    # P0-2a: DATE 'infinity' / NULL +/- (-2147483648)::INT never throws spurious overflow.
    # P1-2a: TIME_BUCKET(BC_MIN_DATE, NULL/infinity origin) returns NULL cleanly (0 spurious overflow).
    # P2-1:  Empty-input multi-point QUANTILE_CONT/QUANTILE_DISC(DISTINCT x, [...]) (ungrouped & grouped).
    native_queries = [
        (
            "p0_1_unordered_any_value_arbitrary_distinct_native",
            """
            SELECT
                grp,
                any_value(DISTINCT const_v) AS av_d,
                arbitrary(DISTINCT const_v) AS arb_d
            FROM ord_any_t
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "p0_2_date_inf_null_int_min_no_spurious_ovf",
            """
            SELECT
                id,
                d - n AS sub_d,
                CASE WHEN id IN (1, 2, 3, 4, 6, 7) THEN d + n ELSE NULL END AS add_d,
                CASE WHEN id IN (1, 2, 3, 4, 6, 7) THEN n + d ELSE NULL END AS comm_add_d,
                CASE WHEN id IN (1, 2, 3, 5) THEN d - (-2147483648)::INT ELSE NULL END AS sub_lit_min
            FROM date_edge_t
            ORDER BY id
            """,
        ),
        (
            "p1_2_time_bucket_bc_min_date_bad_origin_null",
            """
            SELECT
                id,
                time_bucket(INTERVAL '10 days', d, orig) AS tb_days,
                time_bucket(INTERVAL '12 hours', d, orig) AS tb_hours,
                time_bucket(INTERVAL '1 month', d, orig) AS tb_months,
                time_bucket(INTERVAL '10 days', d, NULL::DATE) AS tb_lit_null_orig,
                time_bucket(INTERVAL '10 days', d, DATE 'infinity') AS tb_lit_inf_orig
            FROM tb_edge_t
            ORDER BY id
            """,
        ),
        (
            "p2_1_empty_multipoint_quantile_distinct_ungrouped",
            """
            SELECT
                QUANTILE_CONT(DISTINCT x, [0.25, 0.75]) AS qc,
                QUANTILE_DISC(DISTINCT xi, [0.25, 0.75]) AS qd
            FROM empty_tbl
            """,
        ),
        (
            "p2_1_empty_multipoint_quantile_distinct_grouped",
            """
            SELECT
                grp,
                QUANTILE_CONT(DISTINCT x, [0.25, 0.75]) AS qc,
                QUANTILE_DISC(DISTINCT xi, [0.25, 0.75]) AS qd
            FROM empty_tbl
            GROUP BY grp
            ORDER BY grp
            """,
        ),
    ]
    _run_gpu_vs_cpu_matrix(db_path, native_queries, monkeypatch)

    # P0-1b: Ordered any_value(x ORDER BY ...) and arbitrary(x ORDER BY ...) must NOT drop ORDER BY.
    ord_sql = """
        SELECT
            grp,
            any_value(val ORDER BY ord_k ASC) AS av_asc,
            any_value(val ORDER BY ord_k DESC) AS av_desc,
            arbitrary(val ORDER BY ord_k ASC) AS arb_asc,
            arbitrary(val ORDER BY ord_k DESC) AS arb_desc
        FROM ord_any_t
        GROUP BY grp
        ORDER BY grp
    """
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected_ord = oracle.execute(ord_sql).fetchall()
        # Sanity: ASC and DESC MUST differ so dropping ORDER BY would fail immediately.
        assert expected_ord[0][1] != expected_ord[0][2], expected_ord
        assert expected_ord[0][3] != expected_ord[0][4], expected_ord

        ovf_queries = [
            ("p0_2_date_plus_int32_max", "SELECT d + n FROM date_ovf_plus_t"),
            ("p0_2_date_minus_int32_max", "SELECT d - n FROM date_ovf_minus_t"),
            ("p0_2_date_plus_lit_int32_max", "SELECT d + 2147483647::INT FROM date_ovf_plus_t"),
            ("p0_2_date_minus_lit_int32_max", "SELECT d - 2147483647::INT FROM date_ovf_minus_t"),
            ("p0_2_date_plus_int32_max_nested", "SELECT CAST(d + n AS VARCHAR) FROM date_ovf_plus_t"),
            ("p1_2_time_bucket_bc_min_underflow", "SELECT time_bucket(INTERVAL '2 days', d) FROM tb_ovf_t"),
        ]
        for label, sql in ovf_queries:
            with pytest.raises(duckdb.Error, match="."):
                oracle.execute(sql).fetchall()
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

        # Ordered any_value/arbitrary cleanly falls back to CPU DuckDB (never drops ORDER BY).
        con_fb = tenzza.connect(
            str(db_path), mode="gpu", device=device, require_native=False, read_only=True
        )
        try:
            actual_ord = con_fb.execute(ord_sql).fetchall()
            _assert_rows_equal(actual_ord, expected_ord, f"disable_spec={disable_spec}/p0_1_ord")
        finally:
            con_fb.close()

        # P0-2b & P1-2b: Sentinel collisions throw matching error on GPU (never synthesize +/-infinity).
        con_nat = tenzza.connect(
            str(db_path), mode="gpu", device=device, require_native=True, read_only=True
        )
        try:
            for label, sql in ovf_queries:
                with pytest.raises(Exception, match="."):
                    con_nat.execute(sql).fetchall()
        finally:
            con_nat.close()
