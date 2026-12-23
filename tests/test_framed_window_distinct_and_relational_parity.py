# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs live DuckDB 1.3.0 parity suite covering:
  1. Cumulative & sliding window DISTINCT (COUNT/SUM/AVG/MIN/MAX(DISTINCT ...)) across
     ROWS, RANGE (with ties & NULLs), GROUPS, FILTER, EXCLUDE {CURRENT ROW, GROUP, TIES},
     VARCHAR, composite STRUCT, and empty inputs.
  2. Ordered & sliding extended window aggregates (APPROX_COUNT_DISTINCT, MEDIAN, MODE,
     STDDEV_SAMP, VAR_POP, QUANTILE_CONT/DISC, STRING_AGG, LIST, PRODUCT, ENTROPY,
     BIT_XOR, BOOL_AND/OR) and whole-partition ordered STRING_AGG / LIST.
  3. Calendar-month / calendar-year RANGE BETWEEN INTERVAL windows on DATE, TIMESTAMP,
     and TIMESTAMPTZ (month-end clamping, leap years, NULLs, ASC/DESC, FILTER, EXCLUDE),
     plus DECIMAL(30, 2) bounded RANGE windows.
  4. Relational operators: POSITIONAL JOIN (equal/unequal/empty sides), LIMIT ... PERCENT
     (with OFFSET, 0%/100%/fractional/expression percent), ASOF FULL/RIGHT JOIN, and
     ASOF JOIN with residual predicates.
  5. Extended statistical, regression, top-k, and quantile aggregates: SKEWNESS, KURTOSIS,
     KURTOSIS_POP, MAD (numeric, DECIMAL, DATE/TIMESTAMP/TIME), all 9 REGR_* functions,
     MIN(x, k) / MAX(x, k) / ARG_MIN(v, o, k) / ARG_MAX(v, o, k), ARG_MIN/MAX with ORDER BY,
     unsorted/descending/NULL-entry multi-point QUANTILE_CONT/QUANTILE_DISC, and MODE(INTERVAL).

Every query runs against stock DuckDB 1.3.0 CPU (`config={"threads": "2"}`) in BOTH default
GPU mode and `tenzza_disable_specializations = true` with `mode="gpu"` and asserts
`selected_engine == "tenzza"`, `support_code == "SUPPORTED"`, and `cpu_fallback_executions == 0`.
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
    reason="Framed window DISTINCT and relational parity suite requires a CUDA or ROCm/HIP GPU",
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
        return math.isclose(av, ev, rel_tol=1e-7, abs_tol=1e-7)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime, datetime.time, datetime.timedelta)):
        return type(av) is type(ev) and av == ev
    return av == ev


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch actual={len(actual)} != expected={len(expected)}\n"
        f"actual[:5]={actual[:5]!r}\nexpected[:5]={expected[:5]!r}"
    )
    for row_i, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {row_i} width mismatch {len(ar)} != {len(er)}"
        for col_i, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev), (
                f"{ctx}: row {row_i} col {col_i} mismatch actual={av!r} ({type(av).__name__}) "
                f"!= expected={ev!r} ({type(ev).__name__})"
            )


def _run_parity(
    db_path: Path,
    sql: str,
    *,
    disable_specializations: bool,
    ctx: str,
    timezone: str | None = None,
) -> None:
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        if timezone is not None:
            cpu_con.execute(f"SET TimeZone = '{timezone}'")
        expected = cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()

    assert _GPU_DEVICE is not None
    gpu_con = tenzza.connect(
        str(db_path),
        mode="gpu",
        device=_GPU_DEVICE,
        read_only=True,
        cpu_threads=2,
    )
    try:
        if timezone is not None:
            gpu_con.execute(f"SET TimeZone = '{timezone}'")
        if disable_specializations:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        actual = gpu_con.execute(sql).fetchall()
        status = tenzza.status(gpu_con)
    finally:
        gpu_con.close()

    _assert_zero_fallbacks(status, f"{ctx}[disable_spec={disable_specializations}]")
    _assert_rows_equal(actual, expected, f"{ctx}[disable_spec={disable_specializations}]")


@pytest.fixture(scope="module")
def parity_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("framed_win_rel_parity") / "parity.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("SET TimeZone = 'UTC'")
        # 1. Window table with ties in ordering key, duplicate values, NULLs, filter flags,
        #    calendar dates (including month-ends & leap year 2024-02-29), TIMESTAMPTZ,
        #    and wide DECIMAL(30, 2).
        con.execute(
            """
            CREATE TABLE win_t AS
            SELECT
                i::INTEGER AS id,
                CAST(i % 5 AS INTEGER) AS p,
                CAST((i / 3) % 19 AS INTEGER) AS ord_tie,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST((i * 7) % 13 - 4 AS INTEGER) END AS x_i32,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i * 11) % 17) * 1.25 AS DOUBLE) END AS x_f64,
                CASE WHEN i % 9 = 0 THEN NULL ELSE 'v' || CAST((i * 5) % 7 AS VARCHAR) END AS x_str,
                (i % 3 <> 0) AS keep_flag,
                CAST((i % 7) + 1 AS DOUBLE) AS pos_f64,
                CASE WHEN i % 17 = 0 THEN NULL
                     ELSE DATE '2023-12-28' + CAST((i % 120) AS INTEGER) END AS dt_col,
                CASE WHEN i % 19 = 0 THEN NULL
                     ELSE TIMESTAMP '2023-12-28 06:30:00' + INTERVAL (i % 120) DAY
                          + INTERVAL ((i * 7) % 24) HOUR END AS ts_col,
                CASE WHEN i % 19 = 0 THEN NULL
                     ELSE (TIMESTAMP '2023-12-28 06:30:00' + INTERVAL (i % 120) DAY
                          + INTERVAL ((i * 7) % 24) HOUR)::TIMESTAMPTZ END AS tz_col,
                CASE WHEN i % 15 = 0 THEN NULL
                     ELSE CAST(((i * 17) % 500) AS DECIMAL(15, 2)) END AS dec15_col,
                CASE WHEN i % 23 = 0 THEN NULL
                     ELSE CAST(1000000000000000000.00 + ((i % 40) * 12.50) AS DECIMAL(30, 2)) END AS dec30_col
            FROM range(0, 240) t(i)
            """
        )

        # 2. Empty table matching win_t schema.
        con.execute("CREATE TABLE empty_win_t AS SELECT * FROM win_t WHERE 1 = 0")

        # 3. Statistical / regression / top-k / interval table with edge-case groups:
        #    g=0: normal varied rows, g=1: constant values (zero variance -> skew=NaN, kurt=NULL),
        #    g=2: tiny group (2 rows -> skew=NULL, kurt=NULL, kurt_pop valid),
        #    g=3: 1 row, g=4: all NULL values, g=5: single-side NULLs in x/y, g=6: constant y varied x.
        con.execute(
            """
            CREATE TABLE stats_t (
                id INTEGER,
                g INTEGER,
                x DOUBLE,
                y DOUBLE,
                dec_v DECIMAL(15, 2),
                d_v DATE,
                ts_v TIMESTAMP,
                tm_v TIME,
                iv_v INTERVAL,
                label VARCHAR,
                tie_k INTEGER,
                flag BOOLEAN
            );
            INSERT INTO stats_t VALUES
                (1,  0, 1.0,  2.5,  10.25, DATE '2024-01-01', TIMESTAMP '2024-01-01 00:00:00', TIME '01:00:00', INTERVAL '1 day',    'a1', 10, true),
                (2,  0, 2.0,  4.1,  12.50, DATE '2024-01-03', TIMESTAMP '2024-01-02 12:00:00', TIME '02:30:00', INTERVAL '24 hours', 'a2', 20, true),
                (3,  0, 2.0,  4.1,  12.50, DATE '2024-01-03', TIMESTAMP '2024-01-02 12:00:00', TIME '02:30:00', INTERVAL '2 days',   'a3', 15, true),
                (4,  0, 5.0,  9.8,  20.00, DATE '2024-01-10', TIMESTAMP '2024-01-05 06:00:00', TIME '05:00:00', INTERVAL '1 day',    'a4', 30, true),
                (5,  0, 9.0, 18.2,  35.75, DATE '2024-01-20', TIMESTAMP '2024-01-15 18:00:00', TIME '11:00:00', INTERVAL '3 days',   'a5', 25, false),
                (6,  0, 15.0, 29.0, 50.00, DATE '2024-02-01', TIMESTAMP '2024-01-25 00:00:00', TIME '18:00:00', INTERVAL '24 hours', 'a6', 5,  true),
                (7,  1, 7.0,  3.0,   7.00, DATE '2024-03-01', TIMESTAMP '2024-03-01 00:00:00', TIME '03:00:00', INTERVAL '5 hours',  'b1', 1,  true),
                (8,  1, 7.0,  6.0,   7.00, DATE '2024-03-01', TIMESTAMP '2024-03-01 00:00:00', TIME '03:00:00', INTERVAL '5 hours',  'b2', 2,  true),
                (9,  1, 7.0,  9.0,   7.00, DATE '2024-03-01', TIMESTAMP '2024-03-01 00:00:00', TIME '03:00:00', INTERVAL '10 hours', 'b3', 3,  true),
                (10, 1, 7.0, 12.0,   7.00, DATE '2024-03-01', TIMESTAMP '2024-03-01 00:00:00', TIME '03:00:00', INTERVAL '5 hours',  'b4', 4,  true),
                (11, 2, 3.0,  8.0,   3.00, DATE '2024-04-01', TIMESTAMP '2024-04-01 00:00:00', TIME '04:00:00', INTERVAL '2 days',   'c1', 1,  true),
                (12, 2, 9.0, 20.0,   9.00, DATE '2024-04-05', TIMESTAMP '2024-04-05 00:00:00', TIME '08:00:00', INTERVAL '2 days',   'c2', 2,  true),
                (13, 3, 4.0,  5.0,   4.00, DATE '2024-05-01', TIMESTAMP '2024-05-01 00:00:00', TIME '05:00:00', INTERVAL '1 month',  'd1', 1,  true),
                (14, 4, NULL, NULL,  NULL, NULL,              NULL,                            NULL,            NULL,                NULL, 1,  true),
                (15, 4, NULL, NULL,  NULL, NULL,              NULL,                            NULL,            NULL,                NULL, 2,  false),
                (16, 5, 1.0,  NULL,  1.00, DATE '2024-06-01', TIMESTAMP '2024-06-01 00:00:00', TIME '06:00:00', INTERVAL '1 day',    'e1', 1,  true),
                (17, 5, NULL, 10.0,  2.00, DATE '2024-06-02', TIMESTAMP '2024-06-02 00:00:00', TIME '07:00:00', INTERVAL '1 day',    'e2', 2,  true),
                (18, 5, 2.0,  5.0,   3.00, DATE '2024-06-03', TIMESTAMP '2024-06-03 00:00:00', TIME '08:00:00', INTERVAL '2 days',   'e3', 3,  true),
                (19, 5, 4.0,  9.0,   4.00, DATE '2024-06-04', TIMESTAMP '2024-06-04 00:00:00', TIME '09:00:00', INTERVAL '2 days',   'e4', 4,  true),
                (20, 6, 1.0,  5.0,   5.00, DATE '2024-07-01', TIMESTAMP '2024-07-01 00:00:00', TIME '10:00:00', INTERVAL '3 days',   'f1', 1,  true),
                (21, 6, 3.0,  5.0,   5.00, DATE '2024-07-02', TIMESTAMP '2024-07-02 00:00:00', TIME '11:00:00', INTERVAL '3 days',   'f2', 2,  true),
                (22, 6, 7.0,  5.0,   5.00, DATE '2024-07-03', TIMESTAMP '2024-07-03 00:00:00', TIME '12:00:00', INTERVAL '4 days',   'f3', 3,  true);
            """
        )

        # 4. Tables for POSITIONAL JOIN and ASOF JOIN tests.
        con.execute(
            """
            CREATE TABLE pos_l AS
            SELECT i::INTEGER AS lid, 'L' || i::VARCHAR AS ltxt FROM range(0, 7) t(i);
            CREATE TABLE pos_r AS
            SELECT i::INTEGER AS rid, (i * 10)::BIGINT AS rval FROM range(0, 4) t(i);
            CREATE TABLE pos_empty AS SELECT * FROM pos_r WHERE 1 = 0;

            CREATE TABLE asof_l (
                lid INTEGER,
                sym VARCHAR,
                ts INTEGER,
                flag INTEGER
            );
            INSERT INTO asof_l VALUES
                (1, 'A', 10, 1),
                (2, 'A', 20, 1),
                (3, 'A', 25, 2),
                (4, 'B', 5,  1),
                (5, 'B', 30, 1),
                (6, 'C', 15, 1),
                (7, 'A', NULL, 1);

            CREATE TABLE asof_l_full AS
            SELECT * FROM asof_l WHERE lid <= 6
            UNION ALL
            SELECT 7::INTEGER, NULL::VARCHAR, 15::INTEGER, 1::INTEGER;

            CREATE TABLE asof_r (
                rid INTEGER,
                sym VARCHAR,
                ts INTEGER,
                flag INTEGER,
                px DOUBLE
            );
            INSERT INTO asof_r VALUES
                (101, 'A', 8,  1, 100.5),
                (102, 'A', 18, 2, 101.5),
                (103, 'A', 22, 1, 102.5),
                (104, 'B', 10, 1, 200.0),
                (105, 'B', 25, 2, 205.0),
                (106, 'D', 12, 1, 300.0);

            -- 5. Regression tables for P0-2, P0-3, P1-4, P1-5, P1-6.
            CREATE TABLE cal_inf_t (
                id INTEGER,
                p INTEGER,
                tz TIMESTAMPTZ,
                d DATE,
                x DOUBLE
            );
            INSERT INTO cal_inf_t VALUES
                (1, 0, TIMESTAMPTZ '-infinity',             DATE '2024-02-14', 1.0),
                (2, 0, TIMESTAMPTZ '2024-01-15 00:00:00+00', DATE '2024-02-15', 2.0),
                (3, 0, TIMESTAMPTZ '2024-02-16 00:00:00+00', DATE '2024-03-15', 4.0),
                (4, 0, TIMESTAMPTZ 'infinity',              DATE '2024-03-16', 8.0),
                (5, 1, TIMESTAMPTZ '2024-02-01 00:00:00+00', DATE '2024-02-14', 10.0),
                (6, 1, TIMESTAMPTZ 'infinity',              DATE '2024-03-15', 20.0);

            CREATE TABLE cal_nonfinite_t (
                id INTEGER,
                p INTEGER,
                dt DATE,
                x DOUBLE
            );
            INSERT INTO cal_nonfinite_t VALUES
                (1, 0, DATE '2024-01-01', 'nan'::DOUBLE),
                (2, 0, DATE '2024-01-15', 1.0),
                (3, 1, DATE '2024-01-01', 'inf'::DOUBLE),
                (4, 1, DATE '2024-01-15', '-inf'::DOUBLE),
                (5, 2, DATE '2024-01-01', 1e308),
                (6, 2, DATE '2024-01-15', 1.0),
                (7, 3, DATE '2024-01-01', 10.0),
                (8, 3, DATE '2024-01-15', 20.0),
                (9, 3, DATE '2024-02-05', 10.0);

            CREATE TABLE stats_nonfinite_t (
                g INTEGER,
                x DOUBLE,
                y DOUBLE
            );
            INSERT INTO stats_nonfinite_t VALUES
                (0, 1.0, 5.0),
                (0, 2.0, 5.0),
                (0, 3.0, 5.0),
                (0, 'nan'::DOUBLE, 5.0),
                (1, 1.0, 5.0),
                (1, 2.0, 5.0),
                (1, 3.0, 5.0),
                (1, 'inf'::DOUBLE, 5.0),
                (2, 5.0, 1.0),
                (2, 5.0, 'nan'::DOUBLE),
                (3, 1.0, 1.0),
                (3, 2.0, 'nan'::DOUBLE);

            CREATE TABLE ord_dist_t (
                id INTEGER,
                g INTEGER,
                v VARCHAR,
                o INTEGER,
                z INTEGER
            );
            INSERT INTO ord_dist_t VALUES
                (1, 0, 'a', 1, 10),
                (2, 0, 'b', 1, 20),
                (3, 0, 'c', 1, 30),
                (4, 0, 'a', 1, 40),
                (5, 0, 'c', 1, 80),
                (6, 0, 'd', 2, 50),
                (7, 1, 'x', 1, 10),
                (8, 1, 'y', 1, 60),
                (9, 1, 'y', 1, 90);
            """
        )
    finally:
        con.close()
    return db_path


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize(
    ("name", "sql"),
    [
        # Deliverable 1: Cumulative & sliding window DISTINCT
        (
            "cum_distinct_range_ties_nulls",
            """
            SELECT id,
                   COUNT(DISTINCT x_i32) OVER (PARTITION BY p ORDER BY ord_tie) AS cd_i32,
                   SUM(DISTINCT x_i32) OVER (PARTITION BY p ORDER BY ord_tie) AS sd_i32,
                   AVG(DISTINCT x_f64) OVER (PARTITION BY p ORDER BY ord_tie) AS ad_f64,
                   COUNT(DISTINCT x_str) OVER (PARTITION BY p ORDER BY ord_tie) AS cd_str
            FROM win_t
            ORDER BY id
            """,
        ),
        (
            "cum_distinct_rows_and_filter",
            """
            SELECT id,
                   COUNT(DISTINCT x_i32) FILTER (WHERE keep_flag)
                       OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cd_filt,
                   SUM(DISTINCT x_i32) FILTER (WHERE keep_flag)
                       OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS sd_filt,
                   AVG(DISTINCT x_i32) FILTER (WHERE keep_flag)
                       OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS ad_filt,
                   MIN(DISTINCT x_i32) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS mind,
                   MAX(DISTINCT x_i32) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS maxd
            FROM win_t
            ORDER BY id
            """,
        ),
        (
            "sliding_distinct_rows_groups_exclude",
            """
            SELECT id,
                   COUNT(DISTINCT x_i32) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) AS cd_slide,
                   SUM(DISTINCT x_i32) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW) AS sd_excl,
                   COUNT(DISTINCT x_str) OVER (PARTITION BY p ORDER BY ord_tie GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE GROUP) AS cd_grp_excl,
                   AVG(DISTINCT x_f64) OVER (PARTITION BY p ORDER BY ord_tie RANGE BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE TIES) AS ad_ties
            FROM win_t
            WHERE id < 80
            ORDER BY id
            """,
        ),
        (
            "cum_distinct_empty_table",
            """
            SELECT id,
                   COUNT(DISTINCT x_i32) OVER (PARTITION BY p ORDER BY id) AS c1,
                   SUM(DISTINCT x_i32) OVER (PARTITION BY p ORDER BY id) AS s1
            FROM empty_win_t
            ORDER BY id
            """,
        ),
        # Deliverable 1: Ordered / sliding extended window aggregates & whole-partition ordered STRING_AGG/LIST
        (
            "sliding_extended_window_aggs",
            """
            SELECT id,
                   APPROX_COUNT_DISTINCT(x_i32) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 5 PRECEDING AND CURRENT ROW) AS hll_w,
                   MEDIAN(x_f64) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS med_w,
                   MODE(x_i32) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 5 PRECEDING AND CURRENT ROW) AS mode_w,
                   STDDEV_SAMP(x_f64) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS sd_w,
                   VAR_POP(x_f64) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS vp_w,
                   PRODUCT(pos_f64) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS prod_w,
                   ENTROPY(x_i32) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS ent_w
            FROM win_t
            WHERE id < 60
            ORDER BY id
            """,
        ),
        (
            "sliding_and_whole_partition_ordered_string_list",
            """
            SELECT id,
                   STRING_AGG(x_str, ',') OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS sa_slide,
                   LIST(x_i32) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS lst_slide,
                   STRING_AGG(x_str, '|') OVER (PARTITION BY p ORDER BY id DESC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS sa_full_ord,
                   LIST(x_str) OVER (PARTITION BY p ORDER BY id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS lst_full_ord
            FROM win_t
            WHERE id < 50
            ORDER BY id
            """,
        ),
    ],
)
def test_framed_window_distinct_and_extended_parity(
    parity_db: Path, disable_spec: bool, name: str, sql: str
) -> None:
    _run_parity(parity_db, sql, disable_specializations=disable_spec, ctx=name)


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize(
    ("name", "sql"),
    [
        # Deliverable 2: Calendar-month / calendar-year RANGE on DATE, TIMESTAMP, TIMESTAMPTZ
        (
            "calendar_month_range_date",
            """
            SELECT id,
                   COUNT(*) OVER (PARTITION BY p ORDER BY dt_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS c_star,
                   COUNT(x_i32) OVER (PARTITION BY p ORDER BY dt_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS c_val,
                   SUM(dec15_col) OVER (PARTITION BY p ORDER BY dt_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS s_dec,
                   AVG(x_f64) OVER (PARTITION BY p ORDER BY dt_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND INTERVAL '1 month' FOLLOWING) AS a_f64,
                   FIRST_VALUE(x_i32) OVER (PARTITION BY p ORDER BY dt_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS fv,
                   LAST_VALUE(x_i32) OVER (PARTITION BY p ORDER BY dt_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS lv
            FROM win_t
            ORDER BY id
            """,
        ),
        (
            "calendar_year_range_timestamp_desc_and_distinct",
            """
            SELECT id,
                   SUM(x_i32) FILTER (WHERE keep_flag)
                       OVER (PARTITION BY p ORDER BY ts_col DESC RANGE BETWEEN INTERVAL '1 year' PRECEDING AND CURRENT ROW) AS s_yr_desc,
                   COUNT(DISTINCT x_i32)
                       OVER (PARTITION BY p ORDER BY ts_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS cd_mo,
                   MIN(x_i32)
                       OVER (PARTITION BY p ORDER BY ts_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW) AS mn_excl
            FROM win_t
            WHERE id < 90
            ORDER BY id
            """,
        ),
        (
            "calendar_month_range_timestamptz",
            """
            SELECT id,
                   COUNT(*) OVER (PARTITION BY p ORDER BY tz_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS c_tz,
                   SUM(x_f64) OVER (PARTITION BY p ORDER BY tz_col RANGE BETWEEN INTERVAL '1 month' PRECEDING AND INTERVAL '15 days' FOLLOWING) AS s_tz
            FROM win_t
            ORDER BY id
            """,
        ),
        (
            "wide_decimal30_bounded_range",
            """
            SELECT id,
                   COUNT(*) OVER (PARTITION BY p ORDER BY dec30_col RANGE BETWEEN 50.00 PRECEDING AND 25.00 FOLLOWING) AS c_d30,
                   SUM(dec15_col) OVER (PARTITION BY p ORDER BY dec30_col DESC RANGE BETWEEN 50.00 PRECEDING AND CURRENT ROW) AS s_d30_desc,
                   AVG(x_f64) OVER (PARTITION BY p ORDER BY dec30_col RANGE BETWEEN 25.00 PRECEDING AND 25.00 FOLLOWING) AS a_d30
            FROM win_t
            ORDER BY id
            """,
        ),
        (
            "timestamptz_calendar_range_with_inf_non_utc_offset",
            """
            SELECT id,
                   COUNT(*) OVER (PARTITION BY p ORDER BY tz RANGE BETWEEN INTERVAL '1 month 1 day' PRECEDING AND INTERVAL '1 month 1 day' FOLLOWING) AS c_tz_inf,
                   SUM(x) OVER (PARTITION BY p ORDER BY tz RANGE BETWEEN INTERVAL '1 month 1 day' PRECEDING AND CURRENT ROW) AS s_tz_inf
            FROM cal_inf_t
            ORDER BY id
            """,
        ),
        (
            "date_calendar_range_subday_12_hours_precision",
            """
            SELECT id,
                   COUNT(*) OVER (PARTITION BY p ORDER BY d RANGE BETWEEN INTERVAL '1 month 12 hours' PRECEDING AND CURRENT ROW) AS c_subday,
                   SUM(x) OVER (PARTITION BY p ORDER BY d RANGE BETWEEN INTERVAL '1 month 12 hours' PRECEDING AND CURRENT ROW) AS s_subday
            FROM cal_inf_t
            ORDER BY id
            """,
        ),
        (
            "calendar_range_nonfinite_and_1e308_isolation",
            """
            SELECT id,
                   SUM(x) OVER (PARTITION BY p ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS s_f64,
                   AVG(x) OVER (PARTITION BY p ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS a_f64,
                   SUM(DISTINCT x) OVER (PARTITION BY p ORDER BY dt RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 month' FOLLOWING) AS sd_cum,
                   SUM(DISTINCT x) OVER (PARTITION BY p ORDER BY dt RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) AS sd_win
            FROM cal_nonfinite_t
            ORDER BY id
            """,
        ),
    ],
)
def test_calendar_interval_and_wide_decimal_range_parity(
    parity_db: Path, disable_spec: bool, name: str, sql: str
) -> None:
    tz = "Etc/GMT+5" if "non_utc_offset" in name else ("America/New_York" if "timestamptz" in name else "UTC")
    _run_parity(parity_db, sql, disable_specializations=disable_spec, ctx=name, timezone=tz)


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize(
    ("name", "sql"),
    [
        # Deliverable 3: POSITIONAL JOIN, LIMIT PERCENT, ASOF FULL/residual
        (
            "positional_join_unequal_and_empty",
            """
            SELECT l.lid, l.ltxt, r.rid, r.rval
            FROM (SELECT * FROM pos_l ORDER BY lid) l
            POSITIONAL JOIN (SELECT * FROM pos_r ORDER BY rid) r
            ORDER BY l.lid NULLS LAST, r.rid NULLS LAST
            """,
        ),
        (
            "positional_join_rhs_longer",
            """
            SELECT r.rid, r.rval, l.lid, l.ltxt
            FROM (SELECT * FROM pos_r ORDER BY rid) r
            POSITIONAL JOIN (SELECT * FROM pos_l ORDER BY lid) l
            ORDER BY l.lid NULLS LAST, r.rid NULLS LAST
            """,
        ),
        (
            "positional_join_empty_rhs",
            """
            SELECT l.lid, l.ltxt, e.rid, e.rval
            FROM (SELECT * FROM pos_l ORDER BY lid) l
            POSITIONAL JOIN pos_empty e
            ORDER BY l.lid
            """,
        ),
        (
            "limit_percent_basic",
            "SELECT id, p FROM win_t ORDER BY id LIMIT 25 PERCENT",
        ),
        (
            "limit_percent_with_offset_and_expr",
            "SELECT id, p FROM win_t ORDER BY id LIMIT (10 + 15.5)% OFFSET 10",
        ),
        (
            "limit_percent_zero_and_hundred",
            """
            SELECT COUNT(*) FROM (
                SELECT * FROM (SELECT id FROM win_t ORDER BY id LIMIT 0%)
                UNION ALL
                SELECT * FROM (SELECT id FROM win_t ORDER BY id LIMIT 100%)
            ) t
            """,
        ),
        (
            "limit_expr_percent_union_all_no_cse_collision",
            """
            SELECT COUNT(*), SUM(id) FROM (
                SELECT * FROM (SELECT id FROM win_t ORDER BY id LIMIT (10 + 0)%)
                UNION ALL
                SELECT * FROM (SELECT id FROM win_t ORDER BY id LIMIT (50 + 0)%)
            ) t
            """,
        ),
        (
            "limit_expr_count_and_offset_union_all_no_cse_collision",
            """
            SELECT COUNT(*), SUM(id) FROM (
                SELECT * FROM (SELECT id FROM win_t ORDER BY id LIMIT (1 + 1))
                UNION ALL
                SELECT * FROM (SELECT id FROM win_t ORDER BY id LIMIT (2 + 2))
                UNION ALL
                SELECT * FROM (SELECT id FROM win_t ORDER BY id LIMIT 3 OFFSET (1 + 1))
                UNION ALL
                SELECT * FROM (SELECT id FROM win_t ORDER BY id LIMIT 3 OFFSET (4 + 4))
            ) t
            """,
        ),
        (
            "asof_left_join_with_null_ts",
            """
            SELECT l.lid, l.sym, l.ts, r.rid, r.sym AS rsym, r.ts AS rts, r.px
            FROM asof_l l
            ASOF LEFT JOIN asof_r r ON l.sym = r.sym AND l.ts >= r.ts
            ORDER BY l.lid NULLS LAST, r.rid NULLS LAST
            """,
        ),
        (
            "asof_full_join",
            """
            SELECT l.lid, l.sym, l.ts, r.rid, r.sym AS rsym, r.ts AS rts, r.px
            FROM asof_l_full l
            ASOF FULL JOIN asof_r r ON l.sym = r.sym AND l.ts >= r.ts
            ORDER BY l.lid NULLS LAST, r.rid NULLS LAST
            """,
        ),
        (
            "asof_left_multi_equi_and_post_filter",
            """
            SELECT l.lid, l.sym, l.ts, r.rid, r.px
            FROM asof_l l
            ASOF LEFT JOIN asof_r r ON l.sym = r.sym AND l.flag = r.flag AND l.ts >= r.ts
            WHERE r.rid IS NULL OR (l.flag + r.flag) = 2
            ORDER BY l.lid NULLS LAST, r.rid NULLS LAST
            """,
        ),
        (
            "asof_full_multi_equi_and_post_filter",
            """
            SELECT l.lid, l.sym, l.ts, r.rid, r.px
            FROM asof_l_full l
            ASOF FULL JOIN asof_r r ON l.sym = r.sym AND l.ts >= r.ts
            WHERE l.lid IS NULL OR r.rid IS NULL OR l.flag <> r.flag
            ORDER BY l.lid NULLS LAST, r.rid NULLS LAST
            """,
        ),
    ],
)
def test_positional_limit_percent_and_asof_parity(
    parity_db: Path, disable_spec: bool, name: str, sql: str
) -> None:
    _run_parity(parity_db, sql, disable_specializations=disable_spec, ctx=name)


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize(
    ("name", "sql"),
    [
        # Deliverable 3: Statistical, Regression, Top-K LIST, Ordered ARG_MIN/MAX, Multi-Quantile, MODE(INTERVAL)
        (
            "skewness_kurtosis_grouped_and_distinct",
            """
            SELECT g,
                   SKEWNESS(x) AS sk,
                   KURTOSIS(x) AS ku,
                   KURTOSIS_POP(x) AS kup,
                   SKEWNESS(DISTINCT x) AS sk_d,
                   KURTOSIS_POP(x) FILTER (WHERE flag) AS kup_f
            FROM stats_t
            GROUP BY g
            ORDER BY g
            """,
        ),
        (
            "mad_numeric_decimal_and_temporal",
            """
            SELECT g,
                   MAD(x) AS mad_f64,
                   MAD(DISTINCT x) AS mad_d,
                   MAD(dec_v) AS mad_dec,
                   MAD(d_v) AS mad_date,
                   MAD(ts_v) AS mad_ts,
                   MAD(tm_v) AS mad_time
            FROM stats_t
            GROUP BY g
            ORDER BY g
            """,
        ),
        (
            "all_nine_regression_aggregates",
            """
            SELECT g,
                   REGR_COUNT(y, x) AS rc,
                   REGR_AVGX(y, x) AS ax,
                   REGR_AVGY(y, x) AS ay,
                   REGR_SXX(y, x) AS sxx,
                   REGR_SYY(y, x) AS syy,
                   REGR_SXY(y, x) AS sxy,
                   REGR_SLOPE(y, x) AS slp,
                   REGR_INTERCEPT(y, x) AS icp,
                   REGR_R2(y, x) AS r2,
                   REGR_SLOPE(DISTINCT y, x) FILTER (WHERE flag) AS slp_df
            FROM stats_t
            GROUP BY g
            ORDER BY g
            """,
        ),
        (
            "topk_minmax_and_argminmax_list",
            """
            SELECT g,
                   MIN(x, 3) AS min3,
                   MAX(x, 3) AS max3,
                   MIN(DISTINCT x, 3) AS min3_d,
                   ARG_MIN(label, tie_k, 3) AS amin3,
                   ARG_MAX(label, tie_k, 3) AS amax3,
                   LIST_SORT(ARG_MIN(label, x, 3)) AS amin3_ties_sorted,
                   ARG_MIN(label, tie_k ORDER BY id DESC) AS amin_ord,
                   ARG_MAX(label, tie_k ORDER BY id ASC) AS amax_ord
            FROM stats_t
            GROUP BY g
            ORDER BY g
            """,
        ),
        (
            "multi_quantile_unsorted_and_desc",
            """
            SELECT g,
                   QUANTILE_CONT(x, [0.9, 0.1, 0.5]) AS qc_unsorted,
                   QUANTILE_DISC(x, [0.9, 0.1, 0.5]) AS qd_unsorted,
                   QUANTILE_CONT(x, [-0.25, -0.75]) AS qc_desc,
                   QUANTILE_DISC(x, [-0.25, -0.75]) AS qd_desc
            FROM stats_t
            GROUP BY g
            ORDER BY g
            """,
        ),
        (
            "mode_interval_grouped",
            """
            SELECT g, MODE(iv_v) AS m_iv
            FROM stats_t
            GROUP BY g
            ORDER BY g
            """,
        ),
        (
            "distinct_ordered_mode_and_argmin_agg",
            """
            SELECT g,
                   MODE(DISTINCT v ORDER BY v DESC) AS m_desc,
                   MODE(DISTINCT v ORDER BY v ASC) AS m_asc,
                   ARG_MIN(DISTINCT v, o ORDER BY v DESC) AS am_desc,
                   ARG_MIN(DISTINCT v, o ORDER BY v ASC) AS am_asc,
                   ARG_MIN(DISTINCT v, o, 1 ORDER BY v DESC) AS am1_desc,
                   ARG_MIN(DISTINCT v, o, 1 ORDER BY v ASC) AS am1_asc,
                   ARG_MAX(DISTINCT v, o ORDER BY v DESC) AS ax_desc,
                   ARG_MAX(DISTINCT v, o, 1 ORDER BY v DESC) AS ax1_desc
            FROM ord_dist_t
            GROUP BY g
            ORDER BY g
            """,
        ),
        (
            "distinct_ordered_mode_and_argmin_window_z",
            """
            SELECT id,
                   MODE(DISTINCT v ORDER BY z DESC) OVER (PARTITION BY g) AS mw_desc,
                   MODE(DISTINCT v ORDER BY z ASC) OVER (PARTITION BY g) AS mw_asc,
                   ARG_MIN(DISTINCT v, o ORDER BY z DESC) OVER (PARTITION BY g) AS amw_desc,
                   ARG_MIN(DISTINCT v, o ORDER BY z ASC) OVER (PARTITION BY g) AS amw_asc,
                   ARG_MIN(DISTINCT v, o, 1 ORDER BY z DESC) OVER (PARTITION BY g) AS am1w_desc,
                   ARG_MIN(DISTINCT v, o, 1 ORDER BY z ASC) OVER (PARTITION BY g) AS am1w_asc
            FROM ord_dist_t
            ORDER BY id
            """,
        ),
        (
            "regr_r2_const_x_nan_y_returns_null",
            """
            SELECT g, REGR_R2(y, x) AS r2
            FROM stats_nonfinite_t
            WHERE g = 2
            GROUP BY g
            """,
        ),
    ],
)
def test_statistical_regression_topk_and_quantile_parity(
    parity_db: Path, disable_spec: bool, name: str, sql: str
) -> None:
    _run_parity(parity_db, sql, disable_specializations=disable_spec, ctx=name)


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize(
    ("name", "sql"),
    [
        ("kurtosis_nan_throws", "SELECT KURTOSIS(x) FROM stats_nonfinite_t WHERE g = 0"),
        ("kurtosis_inf_throws", "SELECT KURTOSIS(x) FROM stats_nonfinite_t WHERE g = 1"),
        ("kurtosis_pop_nan_throws", "SELECT KURTOSIS_POP(x) FROM stats_nonfinite_t WHERE g = 0"),
        ("kurtosis_pop_inf_throws", "SELECT KURTOSIS_POP(x) FROM stats_nonfinite_t WHERE g = 1"),
        ("regr_r2_nan_x_const_y_throws", "SELECT REGR_R2(y, x) FROM stats_nonfinite_t WHERE g = 0"),
        ("regr_r2_var_x_nan_y_throws", "SELECT REGR_R2(y, x) FROM stats_nonfinite_t WHERE g = 3"),
    ],
)
def test_kurtosis_and_regr_r2_nonfinite_error_parity(
    parity_db: Path, disable_spec: bool, name: str, sql: str
) -> None:
    cpu_con = duckdb.connect(str(parity_db), read_only=True, config={"threads": "2"})
    try:
        with pytest.raises(duckdb.OutOfRangeException):
            cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()

    assert _GPU_DEVICE is not None
    gpu_con = tenzza.connect(
        str(parity_db),
        mode="gpu",
        device=_GPU_DEVICE,
        read_only=True,
        cpu_threads=2,
    )
    try:
        if disable_spec:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        with pytest.raises(duckdb.OutOfRangeException) as exc_info:
            gpu_con.execute(sql).fetchall()
        assert "NATIVE_PLAN_UNAVAILABLE" not in str(exc_info.value), (
            f"{name}[disable_spec={disable_spec}]: unexpected plan rejection: {exc_info.value}"
        )
    finally:
        gpu_con.close()
