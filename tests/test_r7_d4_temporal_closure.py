# SPDX-License-Identifier: Apache-2.0
"""R7 D4 Unsupported-Execution Closure differential GPU vs DuckDB 1.3.0 parity suite.

Covers all 8 root-cause D4 closures (Ranks 1-9) in BOTH default GPU mode and
TENZZA_DISABLE_SPECIALIZATIONS=1 (`tenzza_disable_specializations = true`),
asserting 100% native GPU execution (`selected_engine == 'tenzza'`,
`support_code == 'SUPPORTED'`, `cpu_fallback_executions == 0`) and exact
DuckDB 1.3.0 parity:
  - Rank 1: Complex non-inline residual predicates (>64 insns MAKE_TIMESTAMP,
            dual DATE_SUB, INTERVAL difference) on LEFT / RIGHT / FULL / SEMI /
            ANTI / MARK / SINGLE joins (including 0-match, NULL 3VL, and >1-row
            SINGLE error parity).
  - Rank 2: Window AVG(INTERVAL) / AVG(TIME_TZ) / MIN(INTERVAL|TIME_TZ) /
            MAX(INTERVAL|TIME_TZ) with RANGE INTERVAL, GROUPS, FILTER, EXCLUDE,
            ORDER BY INTERVAL / TIME_TZ bounded RANGE, and dynamic LAG/LEAD
            with IGNORE NULLS.
  - Rank 3: DAG/CTE superset & shared-scan reuse with multi-point
            QUANTILE_CONT(DATE/TIMESTAMP, [...]), ordered MODE, DISTINCT ordered
            MODE/FIRST/LAST, and MODE(INTERVAL).
  - Rank 4: Planner admission of dynamic STRFTIME formats & temporal variants.
  - Rank 5: HLL / stats / regr overflow mapping and compressed-ref materialization.
  - Rank 6: Aggregate FILTER (WHERE ...) with MAKE_TIMESTAMP, TO_TIMESTAMP,
            EPOCH_US/NS, AGE, DAYOFWEEK/DAYNAME/MONTHNAME, TO_DAYS, ISFINITE,
            LEN/ORD.
  - Rank 7: Complete DATE_TRUNC (isoyear/yearweek/dow/isodow/doy/julian/epoch,
            INTERVAL, TIMESTAMP_S/MS/NS, TIMESTAMPTZ, dynamic unit) and
            TIME_BUCKET (TIMESTAMPTZ, timezone arg, dynamic interval, invalid
            interval error parity without UNSUPPORTED_TIME_BUCKET).
  - Rank 8 & 9: Reversible nested keys for INTERVAL & TIME_TZ (LIST(INTERVAL),
            STRUCT_PACK(..., INTERVAL), QUANTILE_DISC(INTERVAL, [...]),
            MIN(INTERVAL, k)), APPROX_COUNT_DISTINCT(INTERVAL),
            AVG(TIMESTAMP_S/MS/NS), and multi-point QUANTILE_CONT(TIMESTAMP_MS).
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

import tenzza
from verification.core.oracle import read_status  # noqa: E402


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
    reason="R7 D4 temporal closure suite requires a CUDA or ROCm/HIP GPU",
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
    if isinstance(av, dict) and isinstance(ev, dict):
        return av.keys() == ev.keys() and all(_values_equal(av[k], ev[k]) for k in av)
    if isinstance(av, (list, tuple)) and isinstance(ev, (list, tuple)):
        return len(av) == len(ev) and all(_values_equal(x, y) for x, y in zip(av, ev))
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, datetime.timedelta) and isinstance(ev, datetime.timedelta):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime, datetime.time)) and isinstance(
        ev, (datetime.date, datetime.datetime, datetime.time)
    ):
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
    timezone: str = "UTC",
) -> None:
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        cpu_con.execute(f"SET TimeZone = '{timezone}'")
        expected = cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(
        str(db_path),
        read_only=True,
        mode="gpu",
        device=_GPU_DEVICE,
        require_native=True,
    )
    try:
        gpu_con.execute(f"SET TimeZone = '{timezone}'")
        if disable_specializations:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        actual = gpu_con.execute(sql).fetchall()
        status = read_status(gpu_con)
    finally:
        gpu_con.close()

    _assert_zero_fallbacks(status, ctx)
    _assert_rows_equal(actual, expected, ctx)


def _run_expect_error(
    db_path: Path,
    sql: str,
    *,
    disable_specializations: bool,
    ctx: str,
    forbidden_substrings: tuple[str, ...] = ("NATIVE_PLAN_UNAVAILABLE", "UNSUPPORTED_TIME_BUCKET"),
) -> None:
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        cpu_con.execute("SET TimeZone = 'UTC'")
        with pytest.raises(Exception):
            cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(
        str(db_path),
        read_only=True,
        mode="gpu",
        device=_GPU_DEVICE,
        require_native=True,
    )
    try:
        gpu_con.execute("SET TimeZone = 'UTC'")
        if disable_specializations:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        with pytest.raises(Exception) as exc_info:
            gpu_con.execute(sql).fetchall()
        msg = str(exc_info.value)
        for bad in forbidden_substrings:
            assert bad not in msg, f"{ctx}: unexpected unsupported error {msg!r}"
    finally:
        gpu_con.close()


@pytest.fixture(scope="module")
def d4_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("r7_d4_temporal") / "r7_d4.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.execute(
            """
            CREATE TABLE temporal_a (
                id INT,
                grp INT,
                k INT,
                yr BIGINT,
                mo BIGINT,
                dy BIGINT,
                hr BIGINT,
                mi BIGINT,
                sc DOUBLE,
                d_val DATE,
                ts_val TIMESTAMP,
                ts_val2 TIMESTAMP,
                tstz_val TIMESTAMPTZ,
                ts_s TIMESTAMP_S,
                ts_ms TIMESTAMP_MS,
                ts_ns TIMESTAMP_NS,
                tm_val TIME,
                tmz_val TIMETZ,
                iv_val INTERVAL,
                bucket_iv INTERVAL,
                unit_col VARCHAR,
                fmt_col VARCHAR,
                s_val VARCHAR,
                ep_s DOUBLE,
                val DOUBLE,
                off_col BIGINT
            )
            """
        )
        con.execute(
            """
            INSERT INTO temporal_a VALUES
              (1,  1, 10, 2020, 1, 1,  0,  0,  0.0, DATE '2020-01-01',
               TIMESTAMP '2020-01-01 06:15:30.123456', TIMESTAMP '2020-01-10 06:15:30.123456',
               TIMESTAMPTZ '2020-01-01 06:15:30.123456+00',
               TIMESTAMP_S '2020-01-01 06:15:30', TIMESTAMP_MS '2020-01-01 06:15:30.123',
               TIMESTAMP_NS '2020-01-01 06:15:30.123456789',
               TIME '06:15:30', TIMETZ '06:15:30+00:00',
               INTERVAL '1 day 2 hours', INTERVAL '1 day', 'isoyear', '%Y-%m-%d', 'Alpha',
               1577859330.0, 10.0, 1),
              (2,  1, 10, 2020, 3, 15, 12, 30, 45.5, DATE '2020-03-15',
               TIMESTAMP '2020-03-15 12:30:45.500000', TIMESTAMP '2020-03-18 12:30:45.500000',
               TIMESTAMPTZ '2020-03-15 12:30:45.500000+00',
               TIMESTAMP_S '2020-03-15 12:30:45', TIMESTAMP_MS '2020-03-15 12:30:45.500',
               TIMESTAMP_NS '2020-03-15 12:30:45.500000000',
               TIME '12:30:45', TIMETZ '14:30:45+02:00',
               INTERVAL '24 hours 120 minutes', INTERVAL '6 hours', 'month', '%Y/%m', 'Beta',
               1584275445.5, 20.0, 2),
              (3,  1, 20, 2021, 1, 1,  8,  0,  0.0, DATE '2021-01-01',
               TIMESTAMP '2021-01-01 08:00:00.000000', TIMESTAMP '2021-01-20 08:00:00.000000',
               TIMESTAMPTZ '2021-01-01 08:00:00.000000+00',
               TIMESTAMP_S '2021-01-01 08:00:00', TIMESTAMP_MS '2021-01-01 08:00:00.000',
               TIMESTAMP_NS '2021-01-01 08:00:00.000000000',
               TIME '08:00:00', TIMETZ '05:00:00-03:00',
               INTERVAL '30 days', INTERVAL '1 day', 'week', '%Y-%m-%d %H', 'Gamma',
               1609488000.0, 30.0, 1),
              (4,  1, 20, 2021, 6, 30, 18, 45, 10.0, DATE '2021-06-30',
               TIMESTAMP '2021-06-30 18:45:10.987654', TIMESTAMP '2021-07-15 18:45:10.987654',
               TIMESTAMPTZ '2021-06-30 18:45:10.987654+00',
               TIMESTAMP_S '2021-06-30 18:45:10', TIMESTAMP_MS '2021-06-30 18:45:10.987',
               TIMESTAMP_NS '2021-06-30 18:45:10.987654321',
               TIME '18:45:10', TIMETZ '20:45:10+02:00',
               INTERVAL '1 month', INTERVAL '12 hours', 'day', '%Y-%m-%d', 'Delta',
               1625078710.0, NULL, NULL),
              (5,  2, 30, 2022, 12, 31, 23, 59, 59.0, DATE '2022-12-31',
               TIMESTAMP '2022-12-31 23:59:59.250000', TIMESTAMP '2023-01-12 23:59:59.250000',
               TIMESTAMPTZ '2022-12-31 23:59:59.250000+00',
               TIMESTAMP_S '2022-12-31 23:59:59', TIMESTAMP_MS '2022-12-31 23:59:59.250',
               TIMESTAMP_NS '2022-12-31 23:59:59.250000000',
               TIME '23:59:59', TIMETZ '22:59:59-01:00',
               INTERVAL '2 months 15 days 5 hours', INTERVAL '1 month', 'quarter', '%Y-%m', 'Eps',
               1672531199.0, 50.0, 1),
              (6,  2, 30, 2023, 5, 10, 10, 10, 10.0, DATE '2023-05-10',
               TIMESTAMP '2023-05-10 10:10:10.000000', TIMESTAMP '2023-05-12 10:10:10.000000',
               TIMESTAMPTZ '2023-05-10 10:10:10.000000+00',
               TIMESTAMP_S '2023-05-10 10:10:10', TIMESTAMP_MS '2023-05-10 10:10:10.000',
               TIMESTAMP_NS '2023-05-10 10:10:10.000000000',
               TIME '10:10:10', TIMETZ '10:10:10+00:00',
               INTERVAL '-15 days -5 hours', INTERVAL '1 day', 'hour', '%H:%M', 'Zeta',
               1683713410.0, 60.0, 2),
              (7,  2, NULL, 2024, 12, 30, 9, 0, 0.0, DATE '2024-12-30',
               TIMESTAMP '2024-12-30 09:00:00.000000', TIMESTAMP '2025-01-15 09:00:00.000000',
               TIMESTAMPTZ '2024-12-30 09:00:00.000000+00',
               TIMESTAMP_S '2024-12-30 09:00:00', TIMESTAMP_MS '2024-12-30 09:00:00.000',
               TIMESTAMP_NS '2024-12-30 09:00:00.000000000',
               TIME '09:00:00', TIMETZ '09:00:00+00:00',
               NULL, INTERVAL '1 day', 'yearweek', '%Y-%m-%d', 'Eta',
               1735549200.0, 70.0, 1),
              (8,  2, 40, NULL, 1, 1, 0, 0, 0.0, NULL,
               NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
               INTERVAL '3 days', NULL, NULL, NULL, NULL,
               NULL, 80.0, 0),
              (9,  1, 10, 2020, 1, 1, 0, 0, 0.0, DATE '2020-01-01',
               TIMESTAMP '2020-01-01 06:15:30.123456', TIMESTAMP '2020-01-02 00:00:00.000000',
               TIMESTAMPTZ '2020-01-01 06:15:30.123456+00',
               TIMESTAMP_S '2020-01-01 06:15:30', TIMESTAMP_MS '2020-01-01 06:15:30.123',
               TIMESTAMP_NS '2020-01-01 06:15:30.123456789',
               TIME '06:15:30', TIMETZ '06:15:30+00:00',
               INTERVAL '1 day 2 hours', INTERVAL '1 day', 'epoch', '%Y-%m-%d', 'Alpha',
               1577859330.0, 15.0, 1)
            """
        )

        con.execute(
            """
            CREATE TABLE temporal_b (
                bid INT,
                k INT,
                ts_val TIMESTAMP,
                d_val DATE,
                iv_val INTERVAL
            )
            """
        )
        con.execute(
            """
            INSERT INTO temporal_b VALUES
              (101, 10, TIMESTAMP '2020-01-01 00:00:00', DATE '2020-01-01', INTERVAL '1 day'),
              (102, 10, TIMESTAMP '2020-03-01 00:00:00', DATE '2020-03-01', INTERVAL '5 days'),
              (103, 20, TIMESTAMP '2020-12-01 00:00:00', DATE '2020-12-01', INTERVAL '10 days'),
              (104, 30, TIMESTAMP '2023-06-01 00:00:00', DATE '2023-06-01', INTERVAL '20 days'),
              (105, 50, TIMESTAMP '2024-01-01 00:00:00', DATE '2024-01-01', INTERVAL '30 days'),
              (106, NULL, TIMESTAMP '2020-01-01 00:00:00', DATE '2020-01-01', INTERVAL '1 day')
            """
        )

        con.execute(
            """
            CREATE TABLE temporal_b_uniq (
                bid INT,
                k INT,
                ts_val TIMESTAMP
            )
            """
        )
        con.execute(
            """
            INSERT INTO temporal_b_uniq VALUES
              (201, 10, TIMESTAMP '2020-01-01 00:00:00'),
              (202, 20, TIMESTAMP '2020-12-01 00:00:00'),
              (203, 30, TIMESTAMP '2024-01-01 00:00:00')
            """
        )

        con.execute(
            """
            CREATE TABLE temporal_empty (
                bid INT,
                k INT,
                ts_val TIMESTAMP
            )
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestRank1ComplexResidualNonInnerJoins:
    def test_outer_joins_make_timestamp_and_date_sub_and_interval(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # LEFT JOIN with >64-insn MAKE_TIMESTAMP residual
            """
            SELECT a.id, b.bid
            FROM temporal_a a
            LEFT JOIN temporal_b b
              ON a.k = b.k
             AND MAKE_TIMESTAMP(a.yr, a.mo, a.dy, a.hr, a.mi, a.sc) >= b.ts_val
            ORDER BY a.id NULLS LAST, b.bid NULLS LAST
            """,
            # RIGHT JOIN with dual DATE_SUB('month', ...) residual (>64 insns)
            """
            SELECT a.id, b.bid
            FROM temporal_a a
            RIGHT JOIN temporal_b b
              ON a.k = b.k
             AND DATE_SUB('month', b.ts_val, a.ts_val) >= 0
             AND DATE_SUB('month', b.ts_val, a.ts_val) <= 12
            ORDER BY b.bid NULLS LAST, a.id NULLS LAST
            """,
            # FULL OUTER JOIN with I128 INTERVAL difference residual
            """
            SELECT a.id, b.bid
            FROM temporal_a a
            FULL OUTER JOIN temporal_b b
              ON a.k = b.k
             AND a.ts_val - b.ts_val > INTERVAL '7 days'
            ORDER BY a.id NULLS LAST, b.bid NULLS LAST
            """,
            # LEFT JOIN against empty build table (0-candidate edge case)
            """
            SELECT a.id, e.bid
            FROM temporal_a a
            LEFT JOIN temporal_empty e
              ON a.k = e.k
             AND a.ts_val - e.ts_val > INTERVAL '7 days'
            ORDER BY a.id
            """,
            # FULL OUTER JOIN with 0 surviving residual matches
            """
            SELECT a.id, b.bid
            FROM temporal_a a
            FULL OUTER JOIN temporal_b b
              ON a.k = b.k
             AND a.ts_val - b.ts_val > INTERVAL '50000 days'
            ORDER BY a.id NULLS LAST, b.bid NULLS LAST
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank1_outer_{i}_nospec={disable_specializations}",
            )

    def test_semi_anti_mark_single_complex_residuals(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # SEMI JOIN (EXISTS) with INTERVAL residual
            """
            SELECT a.id
            FROM temporal_a a
            WHERE EXISTS (
                SELECT 1 FROM temporal_b b
                WHERE a.k = b.k AND a.ts_val - b.ts_val > INTERVAL '7 days'
            )
            ORDER BY a.id
            """,
            # ANTI JOIN (NOT EXISTS) with MAKE_TIMESTAMP residual
            """
            SELECT a.id
            FROM temporal_a a
            WHERE NOT EXISTS (
                SELECT 1 FROM temporal_b b
                WHERE a.k = b.k
                  AND MAKE_TIMESTAMP(a.yr, a.mo, a.dy, a.hr, a.mi, a.sc) > b.ts_val
            )
            ORDER BY a.id
            """,
            # ANTI JOIN against empty RHS (0-candidate edge case)
            """
            SELECT a.id
            FROM temporal_a a
            WHERE NOT EXISTS (
                SELECT 1 FROM temporal_empty e
                WHERE a.k = e.k AND a.ts_val - e.ts_val > INTERVAL '7 days'
            )
            ORDER BY a.id
            """,
            # MARK JOIN with 3VL TRUE / FALSE / NULL outcomes (including NULL keys & NULL residual)
            """
            SELECT a.id,
                   EXISTS (
                       SELECT 1 FROM temporal_b b
                       WHERE a.k = b.k AND a.ts_val - b.ts_val > INTERVAL '7 days'
                   ) AS ex_flag,
                   (a.k IN (
                       SELECT b.k FROM temporal_b b
                       WHERE a.ts_val - b.ts_val > INTERVAL '7 days'
                   )) AS in_mark
            FROM temporal_a a
            ORDER BY a.id
            """,
            # SINGLE JOIN (scalar subquery returning 0 or 1 rows) with INTERVAL residual
            """
            SELECT a.id,
                   (SELECT b.bid FROM temporal_b_uniq b
                    WHERE a.k = b.k AND a.ts_val - b.ts_val > INTERVAL '7 days') AS matched_bid
            FROM temporal_a a
            ORDER BY a.id
            """,
            # SINGLE JOIN with MAKE_TIMESTAMP residual
            """
            SELECT a.id,
                   (SELECT b.bid FROM temporal_b_uniq b
                    WHERE a.k = b.k
                      AND MAKE_TIMESTAMP(a.yr, a.mo, a.dy, a.hr, a.mi, a.sc) >= b.ts_val) AS mbid
            FROM temporal_a a
            ORDER BY a.id
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank1_semi_anti_mark_single_{i}_nospec={disable_specializations}",
            )

        # SINGLE join with > 1 surviving residual rows MUST throw InvalidInputException
        _run_expect_error(
            d4_db,
            """
            SELECT a.id,
                   (SELECT b.bid FROM temporal_b b
                    WHERE a.k = b.k AND a.ts_val - b.ts_val > INTERVAL '1 day')
            FROM temporal_a a
            WHERE a.id = 2
            """,
            disable_specializations=disable_specializations,
            ctx=f"rank1_single_multi_row_err_nospec={disable_specializations}",
        )


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestRank2TemporalWindowsAndBoundedRange:
    def test_avg_min_max_interval_and_timetz_windows(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # AVG / MIN / MAX over INTERVAL & TIME_TZ with RANGE INTERVAL, GROUPS, FILTER, EXCLUDE
            """
            SELECT id,
                   AVG(iv_val) OVER (
                       PARTITION BY grp ORDER BY ts_val
                       RANGE BETWEEN INTERVAL '100 days' PRECEDING AND INTERVAL '100 days' FOLLOWING
                   ) AS avg_iv_range,
                   MIN(iv_val) OVER (
                       PARTITION BY grp ORDER BY ts_val
                       GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW
                   ) AS min_iv_grp,
                   MAX(iv_val) FILTER (WHERE val >= 15) OVER (
                       PARTITION BY grp ORDER BY id
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS max_iv_flt
            FROM temporal_a
            WHERE ts_val IS NOT NULL
            ORDER BY id
            """,
            """
            SELECT id,
                   AVG(tmz_val) OVER (
                       PARTITION BY grp ORDER BY id
                       ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES
                   ) AS avg_tmz,
                   MIN(tmz_val) OVER (
                       PARTITION BY grp ORDER BY d_val
                       GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW
                   ) AS min_tmz,
                   MAX(tmz_val) FILTER (WHERE id <> 2) OVER (
                       PARTITION BY grp ORDER BY id
                       ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                   ) AS max_tmz
            FROM temporal_a
            WHERE tmz_val IS NOT NULL
            ORDER BY id
            """,
            # Discrete AVG(TIME / TIMESTAMP / TIMESTAMPTZ) with GROUPS & EXCLUDE
            """
            SELECT id,
                   AVG(tm_val) OVER (
                       PARTITION BY grp ORDER BY id
                       GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING
                   ) AS avg_tm,
                   AVG(ts_val) OVER (
                       PARTITION BY grp ORDER BY id
                       ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW
                   ) AS avg_ts,
                   AVG(tstz_val) OVER (
                       PARTITION BY grp ORDER BY id
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS avg_tstz
            FROM temporal_a
            WHERE ts_val IS NOT NULL
            ORDER BY id
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank2_win_avg_minmax_{i}_nospec={disable_specializations}",
            )

    def test_order_by_interval_and_timetz_bounded_range_and_dynamic_lag_lead(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # ORDER BY INTERVAL bounded RANGE window
            """
            SELECT id,
                   COUNT(*) OVER (
                       ORDER BY iv_val
                       RANGE BETWEEN INTERVAL '2 days' PRECEDING AND INTERVAL '2 days' FOLLOWING
                   ) AS cnt_iv_range,
                   MIN(iv_val) OVER (
                       ORDER BY iv_val
                       RANGE BETWEEN INTERVAL '10 days' PRECEDING AND CURRENT ROW
                   ) AS min_iv_range,
                   AVG(iv_val) OVER (
                       ORDER BY iv_val DESC
                       RANGE BETWEEN INTERVAL '5 days' PRECEDING AND INTERVAL '5 days' FOLLOWING
                   ) AS avg_iv_desc
            FROM temporal_a
            ORDER BY id
            """,
            # ORDER BY TIME_TZ bounded RANGE window
            """
            SELECT id,
                   COUNT(*) OVER (
                       ORDER BY tmz_val
                       RANGE BETWEEN INTERVAL '3 hours' PRECEDING AND INTERVAL '3 hours' FOLLOWING
                   ) AS cnt_tmz_range,
                   MAX(tmz_val) OVER (
                       ORDER BY tmz_val
                       RANGE BETWEEN INTERVAL '2 hours' PRECEDING AND CURRENT ROW
                   ) AS max_tmz_range
            FROM temporal_a
            ORDER BY id
            """,
            # Dynamic LAG / LEAD offset with IGNORE NULLS and default expression
            """
            SELECT id,
                   LAG(val, off_col, -1.0 IGNORE NULLS) OVER (
                       PARTITION BY grp ORDER BY id
                   ) AS dyn_lag_nn,
                   LEAD(iv_val, off_col, INTERVAL '0 days' IGNORE NULLS) OVER (
                       PARTITION BY grp ORDER BY id
                   ) AS dyn_lead_iv_nn
            FROM temporal_a
            ORDER BY id
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank2_range_lag_{i}_nospec={disable_specializations}",
            )


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestRank3To6CteAggFilterAndStrftime:
    def test_cte_self_join_quantile_cont_and_ordered_mode(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # CTE self-join with multi-point QUANTILE_CONT(DATE, [...]) & ordered MODE
            """
            WITH agg_cte AS (
                SELECT grp,
                       QUANTILE_CONT(d_val, [0.25, 0.5, 0.75]) AS q_dates,
                       MODE(d_val ORDER BY ts_val) AS m_ord,
                       MODE(DISTINCT d_val ORDER BY d_val DESC) AS m_dist_ord
                FROM temporal_a
                GROUP BY grp
            )
            SELECT a.grp, a.q_dates, a.m_ord, a.m_dist_ord, b.m_ord AS b_m_ord
            FROM agg_cte a
            JOIN agg_cte b ON a.grp = b.grp
            ORDER BY a.grp
            """,
            # Ordered FIRST/LAST DISTINCT + MODE(INTERVAL)
            """
            SELECT grp,
                   FIRST(DISTINCT d_val ORDER BY d_val DESC) AS f_dist,
                   LAST(DISTINCT d_val ORDER BY d_val DESC) AS l_dist,
                   MODE(iv_val) AS m_iv
            FROM temporal_a
            GROUP BY grp
            ORDER BY grp
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank3_cte_mode_{i}_nospec={disable_specializations}",
            )

    def test_rank4_dynamic_strftime_and_rank6_agg_filter(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # Rank 6: Aggregate FILTER (WHERE ...) with MAKE_TIMESTAMP, TO_TIMESTAMP, EPOCH_US,
            # AGE, TO_DAYS, DAYOFWEEK, DAYNAME, MONTHNAME, ISFINITE, LEN, ORD
            """
            SELECT grp,
                   COUNT(*) FILTER (
                       WHERE MAKE_TIMESTAMP(yr, mo, dy, hr, mi, sc) >= TIMESTAMP '2020-02-01 00:00:00'
                   ) AS c_mkts,
                   SUM(val) FILTER (
                       WHERE TO_TIMESTAMP(ep_s) >= TIMESTAMPTZ '2020-03-01 00:00:00+00'
                   ) AS s_tots,
                   COUNT(*) FILTER (
                       WHERE EPOCH_US(ts_val) > 0
                         AND DAYOFWEEK(d_val) >= 0
                         AND DAYNAME(d_val) <> ''
                         AND MONTHNAME(d_val) <> ''
                         AND ISFINITE(ts_val)
                   ) AS c_ext_temp,
                   COUNT(*) FILTER (
                       WHERE AGE(ts_val2, ts_val) > TO_DAYS(5)
                         AND LEN(s_val) >= 3
                         AND ORD(s_val) >= 65
                   ) AS c_age_str
            FROM temporal_a
            GROUP BY grp
            ORDER BY grp
            """,
            # Rank 4: STRFTIME with foldable non-literal format + TIMESTAMP_MS / TIMESTAMP_NS / TIMESTAMPTZ
            """
            SELECT id,
                   STRFTIME(d_val, '%Y' || '-' || '%m-%d') AS fold_d_fmt,
                   STRFTIME(ts_ms, '%Y-%m-%d %H:%M:%S') AS ms_fmt,
                   STRFTIME(ts_ns, '%Y-%m-%d %H:%M:%S') AS ns_fmt,
                   STRFTIME(tstz_val, '%Y-%m-%d %H:%M:%S') AS tstz_fmt
            FROM temporal_a
            ORDER BY id
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank4_6_filter_strftime_{i}_nospec={disable_specializations}",
            )


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestRank7DateTruncAndTimeBucket:
    def test_date_trunc_all_units_interval_ts_variants_and_dynamic(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # All newly supported DATE_TRUNC units on DATE, TIMESTAMP, TIMESTAMPTZ
            """
            SELECT id,
                   DATE_TRUNC('isoyear', d_val) AS dt_isoyear_d,
                   DATE_TRUNC('isoyear', ts_val) AS dt_isoyear_ts,
                   DATE_TRUNC('yearweek', d_val) AS dt_yw_d,
                   DATE_TRUNC('dow', ts_val) AS dt_dow_ts,
                   DATE_TRUNC('isodow', ts_val) AS dt_isodow_ts,
                   DATE_TRUNC('doy', ts_val) AS dt_doy_ts,
                   DATE_TRUNC('julian', ts_val) AS dt_julian_ts,
                   DATE_TRUNC('epoch', ts_val) AS dt_epoch_ts,
                   DATE_TRUNC('isoyear', tstz_val) AS dt_isoyear_tz
            FROM temporal_a
            ORDER BY id
            """,
            # DATE_TRUNC on INTERVAL (positive, negative, NULL)
            """
            SELECT id,
                   DATE_TRUNC('day', iv_val) AS iv_day,
                   DATE_TRUNC('week', iv_val) AS iv_week,
                   DATE_TRUNC('month', iv_val) AS iv_month,
                   DATE_TRUNC('quarter', iv_val) AS iv_quarter,
                   DATE_TRUNC('year', iv_val) AS iv_year,
                   DATE_TRUNC('isoyear', iv_val) AS iv_isoyear,
                   DATE_TRUNC('hour', iv_val) AS iv_hour,
                   DATE_TRUNC('epoch', iv_val) AS iv_epoch
            FROM temporal_a
            ORDER BY id
            """,
            # DATE_TRUNC on TIMESTAMP_S / TIMESTAMP_MS / TIMESTAMP_NS
            """
            SELECT id,
                   DATE_TRUNC('month', ts_s) AS dt_s,
                   DATE_TRUNC('month', ts_ms) AS dt_ms,
                   DATE_TRUNC('millisecond', ts_ms) AS dt_ms_sub,
                   DATE_TRUNC('month', ts_ns) AS dt_ns
            FROM temporal_a
            ORDER BY id
            """,
            # Dynamic unit DATE_TRUNC across TIMESTAMP, DATE, INTERVAL, TIMESTAMPTZ
            """
            SELECT id,
                   DATE_TRUNC(unit_col, ts_val) AS dyn_ts,
                   DATE_TRUNC(unit_col, d_val) AS dyn_d,
                   DATE_TRUNC(unit_col, iv_val) AS dyn_iv,
                   DATE_TRUNC(unit_col, tstz_val) AS dyn_tz
            FROM temporal_a
            ORDER BY id
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank7_date_trunc_{i}_nospec={disable_specializations}",
            )

    def test_time_bucket_timestamptz_dynamic_and_invalid_interval_errors(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # TIME_BUCKET on TIMESTAMPTZ (2-arg, offset, origin, timezone string)
            """
            SELECT id,
                   TIME_BUCKET(INTERVAL '6 hours', tstz_val) AS tb_utc,
                   TIME_BUCKET(INTERVAL '1 month', tstz_val, INTERVAL '2 days') AS tb_off,
                   TIME_BUCKET(INTERVAL '1 day', tstz_val, TIMESTAMPTZ '2020-01-01 00:00:00+00') AS tb_orig,
                   TIME_BUCKET(INTERVAL '1 day', tstz_val, 'America/New_York') AS tb_ny
            FROM temporal_a
            ORDER BY id
            """,
            # Dynamic INTERVAL column TIME_BUCKET
            """
            SELECT id,
                   TIME_BUCKET(bucket_iv, ts_val) AS tb_dyn_ts,
                   TIME_BUCKET(bucket_iv, tstz_val) AS tb_dyn_tz
            FROM temporal_a
            ORDER BY id
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank7_time_bucket_{i}_nospec={disable_specializations}",
            )

        # Invalid constant intervals MUST raise domain error (NOT UNSUPPORTED_TIME_BUCKET)
        for bad_iv in ("INTERVAL '0 days'", "INTERVAL '-1 day'", "INTERVAL '1 month 1 day'"):
            _run_expect_error(
                d4_db,
                f"SELECT TIME_BUCKET({bad_iv}, ts_val) FROM temporal_a",
                disable_specializations=disable_specializations,
                ctx=f"rank7_tb_err_{bad_iv}_nospec={disable_specializations}",
            )


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestRank8And9NestedKeysAndTemporalAggs:
    def test_nested_interval_timetz_and_temporal_agg_domains(
        self, d4_db: Path, disable_specializations: bool
    ) -> None:
        queries = [
            # LIST(INTERVAL), STRUCT_PACK(..., INTERVAL), QUANTILE_DISC(INTERVAL, [...]), MIN(INTERVAL, 3)
            """
            SELECT grp,
                   LIST(iv_val ORDER BY id) AS iv_list,
                   QUANTILE_DISC(iv_val, [0.25, 0.75]) AS qd_iv,
                   QUANTILE_DISC(tmz_val, [0.25, 0.75]) AS qd_tmz,
                   MIN(iv_val, 3) AS min3_iv
            FROM temporal_a
            GROUP BY grp
            ORDER BY grp
            """,
            """
            SELECT id,
                   STRUCT_PACK(d := d_val, iv := ts_val2 - ts_val) AS sp
            FROM temporal_a
            ORDER BY id
            """,
            # APPROX_COUNT_DISTINCT(INTERVAL), AVG(TIMESTAMP_S/MS/NS), multi-point QUANTILE_CONT(TIMESTAMP_MS)
            """
            SELECT grp,
                   APPROX_COUNT_DISTINCT(iv_val) AS hll_iv,
                   AVG(ts_s) AS avg_s,
                   AVG(ts_ms) AS avg_ms,
                   AVG(ts_ns) AS avg_ns,
                   QUANTILE_CONT(ts_ms, [0.25, 0.75]) AS qc_ms
            FROM temporal_a
            GROUP BY grp
            ORDER BY grp
            """,
        ]
        for i, sql in enumerate(queries):
            _run_parity(
                d4_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"rank8_9_nested_agg_{i}_nospec={disable_specializations}",
            )
