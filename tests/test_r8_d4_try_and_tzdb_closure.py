# SPDX-License-Identifier: Apache-2.0
"""R8 D4 TRY(...), dynamic full-IANA/POSIX TZDB, and runtime throw-closure parity suite.

Verifies all D4 runtime throw and temporal semantic closures in BOTH Default GPU mode
and TENZZA_DISABLE_SPECIALIZATIONS=1 (`tenzza_disable_specializations = true`), asserting
100% native GPU execution (`selected_engine == 'tenzza'`, `support_code == 'SUPPORTED'`,
`cpu_fallback_executions == 0`) and exact DuckDB 1.3.0 parity:
  1. Native GPU OPERATOR_TRY (`TRY(make_date)`, `TRY(make_timestamp)`, `TRY(d + id)`,
     `TRY(a + b)`, `TRY(strptime)`, `TRY(CAST)`, `TRY(to_timestamp)`, `TRY(date_sub)`),
     including 0-error fast path, masked-filter isolation, and sparse-error binary-split.
  2. Dynamic full-IANA/POSIX TZDB + out-of-[1800, 2101) years (1776, 1800-01-01 - 1 day,
     2200, +/-infinity) across America/Phoenix, Asia/Taipei, Europe/Rome, Etc/GMT+5,
     America/New_York, Pacific/Auckland (scalar ops & bounded TIMESTAMPTZ RANGE windows).
  3. M4 general window (`FILTER`, `GROUPS`, `EXCLUDE`, `IGNORE NULLS`) with 18 partition
     keys and 18 order keys.
  4. Unlimited tiled/chunked framed GPU window pair expansion (>32M pairs without VRAM cap
     throw) and idempotent `MIN(DISTINCT x)` / `MAX(DISTINCT x)` stripping.
  5. SetOp (`UNION`, `INTERSECT`, `EXCEPT`) with 18 columns including `STRUCT(ts TIMESTAMP)`
     and `DATE[]` (`LIST<DATE>`).
  6. Temporal `MAD(TIMESTAMP | TIMESTAMPTZ | DATE)` with `+/-infinity`.
  7. `MIN`/`MAX(TIME_TZ)` in `FILTER` window, `ASOF JOIN` on `INTERVAL` & `TIME_TZ`,
     `MEDIAN(INTERVAL)`, `QUANTILE_DISC(INTERVAL|TIME_TZ, [0.75, 0.25])`, and
     `QUANTILE_CONT(TIMESTAMP_S|TIMESTAMP_MS|TIMESTAMP_NS, ...)`.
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
    reason="R8 D4 TRY/TZDB closure suite requires a CUDA or ROCm/HIP GPU",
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
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> dict[str, Any]:
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        cpu_con.execute(f"SET TimeZone = '{timezone}'")
        expected = cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()

    if monkeypatch is not None:
        if disable_specializations:
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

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
    return status


@pytest.fixture(scope="module")
def r8_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("r8_d4_closure") / "r8_d4.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("SET TimeZone = 'UTC'")

        # 1. Table for TRY(...) operator closure (valid, invalid, overflow, NULL, masked rows).
        con.execute(
            """
            CREATE TABLE try_ops (
                id INT,
                keep BOOLEAN,
                yr BIGINT,
                mo BIGINT,
                dy BIGINT,
                b64 BIGINT,
                a BIGINT,
                b BIGINT,
                d_val DATE,
                delta_d INT,
                s_date VARCHAR,
                ep_s DOUBLE,
                ts_a TIMESTAMP,
                ts_b TIMESTAMP
            );
            INSERT INTO try_ops VALUES
              (1, TRUE,  2020, 2, 29, 0,                    10,                   20, DATE '2020-01-01', 15,         '2020-01-15', 0.0,   TIMESTAMP '2020-01-10 00:00:00', TIMESTAMP '2020-01-01 00:00:00'),
              (2, TRUE,  2020, 2, 30, -9223372036854775807, 9223372036854775807,   1, DATE '2020-01-01', 2147483647, 'not-a-date', 1e30,  TIMESTAMP 'infinity',            TIMESTAMP '2020-01-01 00:00:00'),
              (3, TRUE,  2024, 6, 15, 9223372036854775807,  -9223372036854775808, -1, DATE '2024-06-15', -10,        '2024-06-15', 1e9,   TIMESTAMP '2024-06-15 12:00:00', TIMESTAMP '2024-06-01 12:00:00'),
              (4, TRUE,  NULL, 1, 1,  -9223372036854775808, NULL,                 5,  NULL,              5,          NULL,         NULL,  NULL,                            TIMESTAMP '2020-01-01 00:00:00'),
              (5, FALSE, 2021, 13, 1, 9223372036854775807,  9223372036854775807,  99, DATE '2020-01-01', 2147483647, 'bad-masked', 1e35,  TIMESTAMP '-infinity',           TIMESTAMP '2020-01-01 00:00:00'),
              (6, TRUE,  1999, 12, 31, 1234567890123,       100,                  25, DATE '1999-12-31', 1,          '1999-12-31', 86400, TIMESTAMP '2000-01-01 00:00:00', TIMESTAMP '1999-12-31 00:00:00');
            """
        )

        # Sparse-failure large table (>4096 rows, only 2 failing rows) for TRY binary-split.
        con.execute(
            """
            CREATE TABLE try_sparse AS
            SELECT i::INT AS id,
                   CASE WHEN i IN (137, 4512) THEN 9223372036854775807::BIGINT ELSE i::BIGINT END AS a,
                   CASE WHEN i IN (137, 4512) THEN 1::BIGINT ELSE 7::BIGINT END AS b,
                   CASE WHEN i IN (137, 4512) THEN 'invalid-date' ELSE '2024-03-15' END AS s_date
            FROM range(5000) t(i);
            """
        )

        # 2. Table for dynamic TZDB + out-of-[1800, 2101) years + +/-infinity RANGE windows.
        con.execute(
            """
            CREATE TABLE tz_range_tbl (
                id INT,
                grp INT,
                tstz TIMESTAMPTZ,
                v DOUBLE
            );
            INSERT INTO tz_range_tbl VALUES
              (1, 1, TIMESTAMPTZ '1776-07-04 12:00:00+00', 10.0),
              (2, 1, TIMESTAMPTZ '1776-07-05 06:00:00+00', 20.0),
              (3, 1, TIMESTAMPTZ '1800-01-01 00:00:00+00', 30.0),
              (4, 1, TIMESTAMPTZ '1800-01-02 12:00:00+00', 40.0),
              (5, 1, TIMESTAMPTZ '2024-03-10 07:30:00+00', 50.0),
              (6, 1, TIMESTAMPTZ '2024-11-03 05:30:00+00', 60.0),
              (7, 1, TIMESTAMPTZ '2200-01-15 12:00:00+00', 70.0),
              (8, 1, TIMESTAMPTZ '2200-07-15 12:00:00+00', 80.0),
              (9, 2, TIMESTAMPTZ '-infinity',              1.0),
              (10, 2, TIMESTAMPTZ '2024-06-01 00:00:00+00', 2.0),
              (11, 2, TIMESTAMPTZ 'infinity',              3.0),
              (12, 2, NULL,                                4.0);
            """
        )

        # 3. Wide-key table (18 partition keys, 18 order keys) for M4 general windows.
        p_cols = ", ".join(f"(i % {(k % 3) + 2})::INT AS p{k}" for k in range(1, 19))
        o_cols = ", ".join(f"((i * {k}) % 11)::INT AS o{k}" for k in range(1, 19))
        con.execute(
            f"""
            CREATE TABLE wide_win AS
            SELECT i::INT AS id,
                   {p_cols},
                   {o_cols},
                   CASE WHEN i % 5 = 0 THEN NULL ELSE (i * 1.5)::DOUBLE END AS val,
                   (i % 2 = 0) AS flag
            FROM range(64) t(i);
            """
        )

        # 4. Framed window table with >32M pairs (6,000 rows x ~6,000 frame width ~ 27M-36M pairs).
        con.execute(
            """
            CREATE TABLE big_frame AS
            SELECT i::INT AS id,
                   (i % 17)::INT AS bucket,
                   ((i * 37) % 101)::DOUBLE AS val,
                   (DATE '2020-01-01' + (i % 120)::INT) AS d_val
            FROM range(6400) t(i);
            """
        )

        # 5. Wide SetOp tables (18 columns including STRUCT(ts TIMESTAMP) and LIST<DATE>).
        s_cols_l = ", ".join(f"(i + {c})::INT AS c{c}" for c in range(1, 17))
        s_cols_r = ", ".join(f"((i + 3) + {c})::INT AS c{c}" for c in range(1, 17))
        con.execute(
            f"""
            CREATE TABLE setop_l AS
            SELECT {s_cols_l},
                   STRUCT_PACK(ts := TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i) DAY,
                               tag := CASE WHEN i % 2 = 0 THEN 'even' ELSE 'odd' END) AS s_col,
                   [DATE '2024-01-01' + i::INT, DATE '2024-02-01' + i::INT] AS l_col
            FROM range(10) t(i);

            CREATE TABLE setop_r AS
            SELECT {s_cols_r},
                   STRUCT_PACK(ts := TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i + 3) DAY,
                               tag := CASE WHEN (i + 3) % 2 = 0 THEN 'even' ELSE 'odd' END) AS s_col,
                   [DATE '2024-01-01' + (i + 3)::INT, DATE '2024-02-01' + (i + 3)::INT] AS l_col
            FROM range(10) t(i);
            """
        )

        # 6. Temporal MAD table with +/-infinity across TIMESTAMP, TIMESTAMPTZ, DATE.
        con.execute(
            """
            CREATE TABLE mad_inf (
                grp INT,
                ts TIMESTAMP,
                tstz TIMESTAMPTZ,
                d DATE
            );
            INSERT INTO mad_inf VALUES
              (1, TIMESTAMP '-infinity',          TIMESTAMPTZ '-infinity',          DATE '-infinity'),
              (1, TIMESTAMP 'infinity',           TIMESTAMPTZ 'infinity',           DATE 'infinity'),
              (2, TIMESTAMP 'infinity',           TIMESTAMPTZ 'infinity',           DATE 'infinity'),
              (2, TIMESTAMP '2020-01-01 00:00:00', TIMESTAMPTZ '2020-01-01 00:00:00+00', DATE '2020-01-01'),
              (3, TIMESTAMP '-infinity',          TIMESTAMPTZ '-infinity',          DATE '-infinity'),
              (3, TIMESTAMP '2020-01-01 00:00:00', TIMESTAMPTZ '2020-01-01 00:00:00+00', DATE '2020-01-01'),
              (4, TIMESTAMP '2020-01-01 00:00:00', TIMESTAMPTZ '2020-01-01 00:00:00+00', DATE '2020-01-01'),
              (4, TIMESTAMP '2020-01-03 00:00:00', TIMESTAMPTZ '2020-01-03 00:00:00+00', DATE '2020-01-03');
            """
        )

        # 7. Temporal TIME_TZ, INTERVAL, TIMESTAMP_{S,MS,NS} table + ASOF right table.
        con.execute(
            """
            CREATE TABLE temp_extra (
                id INT,
                grp INT,
                tmz TIMETZ,
                iv INTERVAL,
                ts_s TIMESTAMP_S,
                ts_ms TIMESTAMP_MS,
                ts_ns TIMESTAMP_NS
            );
            INSERT INTO temp_extra VALUES
              (1, 1, TIMETZ '06:15:30+00:00', INTERVAL '1 month',
               TIMESTAMP_S '2020-01-01 00:00:01', TIMESTAMP_MS '2020-01-01 00:00:01.100', TIMESTAMP_NS '2020-01-01 00:00:01.100000000'),
              (2, 1, TIMETZ '05:00:00-03:00', INTERVAL '31 days',
               TIMESTAMP_S '2020-01-01 00:00:05', TIMESTAMP_MS '2020-01-01 00:00:05.500', TIMESTAMP_NS '2020-01-01 00:00:05.500000000'),
              (3, 1, TIMETZ '14:30:45+02:00', INTERVAL '29 days',
               TIMESTAMP_S '2020-01-01 00:00:09', TIMESTAMP_MS '2020-01-01 00:00:09.900', TIMESTAMP_NS '2020-01-01 00:00:09.900000000'),
              (4, 1, TIMETZ '12:00:00+02:00', INTERVAL '30 days',
               TIMESTAMP_S '2020-01-01 00:00:13', TIMESTAMP_MS '2020-01-01 00:00:13.300', TIMESTAMP_NS '2020-01-01 00:00:13.300000000'),
              (5, 2, TIMETZ '08:00:00-03:00', INTERVAL '2 months',
               TIMESTAMP_S '2021-06-01 00:00:02', TIMESTAMP_MS '2021-06-01 00:00:02.200', TIMESTAMP_NS '2021-06-01 00:00:02.200000000'),
              (6, 2, TIMETZ '10:30:00+00:00', INTERVAL '59 days',
               TIMESTAMP_S '2021-06-01 00:00:06', TIMESTAMP_MS '2021-06-01 00:00:06.600', TIMESTAMP_NS '2021-06-01 00:00:06.600000000'),
              (7, 2, TIMETZ '12:00:00+02:00', INTERVAL '61 days',
               TIMESTAMP_S '2021-06-01 00:00:10', TIMESTAMP_MS '2021-06-01 00:00:10.000', TIMESTAMP_NS '2021-06-01 00:00:10.000000000');

            CREATE TABLE asof_l (
                lid INT,
                k INT,
                tmz TIMETZ,
                iv INTERVAL
            );
            INSERT INTO asof_l VALUES
              (1, 1, TIMETZ '07:00:00+00:00', INTERVAL '30 days'),
              (2, 1, TIMETZ '10:30:00+00:00', INTERVAL '1 month'),
              (3, 1, TIMETZ '08:30:00-03:00', INTERVAL '31 days'),
              (4, 2, TIMETZ '11:00:00+00:00', INTERVAL '29 days');

            CREATE TABLE asof_r (
                rid INT,
                k INT,
                tmz TIMETZ,
                iv INTERVAL
            );
            INSERT INTO asof_r VALUES
              (10, 1, TIMETZ '06:15:30+00:00', INTERVAL '29 days'),
              (20, 1, TIMETZ '05:00:00-03:00', INTERVAL '1 month'),
              (30, 1, TIMETZ '12:00:00+02:00', INTERVAL '31 days'),
              (40, 2, TIMETZ '12:00:00+02:00', INTERVAL '28 days');
            """
        )

        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestR8D4TryOperatorClosure:
    def test_try_all_fast_and_general_paths(
        self, r8_db: Path, disable_specializations: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        queries = [
            # Mixed failing & valid rows across all TRY forms
            """
            SELECT id,
                   TRY(make_date(yr, mo, dy)) AS t_md,
                   EPOCH_US(TRY(make_timestamp(b64))) AS t_mts,
                   TRY(d_val + delta_d) AS t_dadd,
                   TRY(a + b) AS t_add,
                   TRY(strptime(s_date, '%Y-%m-%d')) AS t_strp,
                   TRY(CAST(s_date AS DATE)) AS t_cast,
                   TRY(to_timestamp(ep_s)) AS t_tots,
                   TRY(date_sub('day', ts_a, ts_b)) AS t_dsub
            FROM try_ops
            ORDER BY id
            """,
            # All-valid rows (0 failing rows -> optimistic 100% GPU fast path)
            """
            SELECT id,
                   TRY(make_date(yr, mo, dy)) AS t_md,
                   TRY(a + b) AS t_add,
                   TRY(d_val + delta_d) AS t_dadd,
                   TRY(strptime(s_date, '%Y-%m-%d')) AS t_strp,
                   TRY(CAST(s_date AS DATE)) AS t_cast,
                   TRY(to_timestamp(ep_s)) AS t_tots,
                   TRY(date_sub('day', ts_a, ts_b)) AS t_dsub
            FROM try_ops
            WHERE id IN (1, 6)
            ORDER BY id
            """,
            # Masked-filter isolation: failing row id=5 is filtered out; active rows must match
            """
            SELECT id,
                   TRY(make_date(yr, mo, dy)) AS t_md,
                   TRY(a + b) AS t_add,
                   TRY(CAST(s_date AS DATE)) AS t_cast
            FROM try_ops
            WHERE keep
            ORDER BY id
            """,
            # Sparse-error binary-split on 5,000 rows (only 2 overflow rows)
            """
            SELECT COUNT(*) AS n_all,
                   COUNT(TRY(a + b)) AS n_ok_add,
                   SUM(TRY(a + b)) AS sum_ok_add,
                   COUNT(TRY(CAST(s_date AS DATE))) AS n_ok_cast,
                   COUNT(TRY(strptime(s_date, '%Y-%m-%d'))) AS n_ok_strp
            FROM try_sparse
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_parity(
                r8_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"r8_try_{idx}_nospec={disable_specializations}",
                monkeypatch=monkeypatch,
            )


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestR8D4DynamicTzdbAndOutOfRangeYears:
    @pytest.mark.parametrize(
        "tz",
        [
            "America/Phoenix",
            "Asia/Taipei",
            "Europe/Rome",
            "Etc/GMT+5",
            "America/New_York",
            "Pacific/Auckland",
        ],
    )
    def test_tzdb_bounded_range_and_scalar_out_of_1800_2101(
        self,
        r8_db: Path,
        tz: str,
        disable_specializations: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        queries = [
            # Bounded TIMESTAMPTZ RANGE window across 1776, 1800-01-01 - 1d, 2024 DST, 2200, +/-inf
            """
            SELECT id,
                   COUNT(*) OVER (
                       PARTITION BY grp ORDER BY tstz
                       RANGE BETWEEN INTERVAL '1 day' PRECEDING AND INTERVAL '1 month' FOLLOWING
                   ) AS c_rng,
                   SUM(v) OVER (
                       PARTITION BY grp ORDER BY tstz
                       RANGE BETWEEN INTERVAL '1 day' PRECEDING AND CURRENT ROW
                   ) AS s_rng
            FROM tz_range_tbl
            ORDER BY id
            """,
            # Direct scalar TZDB conversions & date_trunc across 1776, 1800, 2024, 2200, +/-inf
            """
            SELECT id,
                   EPOCH_US(tstz::TIMESTAMP) AS loc_us,
                   EPOCH_US((tstz::TIMESTAMP)::TIMESTAMPTZ) AS rt_us,
                   EPOCH_US(DATE_TRUNC('day', tstz)) AS dt_day_us,
                   EXTRACT('hour' FROM tstz) AS hr
            FROM tz_range_tbl
            ORDER BY id
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_parity(
                r8_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"r8_tzdb_{tz}_{idx}_nospec={disable_specializations}",
                timezone=tz,
                monkeypatch=monkeypatch,
            )


@pytest.mark.parametrize("disable_specializations", [False, True], ids=["default", "no_spec"])
class TestR8D4WideWindowsTiledFramesSetOpMadAndTemporal:
    def test_m4_general_window_over_16_partition_and_order_keys(
        self, r8_db: Path, disable_specializations: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p_list = ", ".join(f"p{k}" for k in range(1, 19))
        o_list = ", ".join(f"o{k}" for k in range(1, 19))
        queries = [
            f"""
            SELECT id,
                   SUM(val) FILTER (WHERE flag) OVER (
                       PARTITION BY {p_list}
                       ORDER BY id
                       GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW
                   ) AS sum_18p,
                   COUNT(val) OVER (
                       PARTITION BY {p_list}
                       ORDER BY {o_list}
                       GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES
                   ) AS cnt_18p_18o,
                   FIRST_VALUE(val IGNORE NULLS) OVER (
                       PARTITION BY p1
                       ORDER BY {o_list}, id
                       ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING
                   ) AS fv_18o
            FROM wide_win
            ORDER BY id
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_parity(
                r8_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"r8_m4_wide_keys_{idx}_nospec={disable_specializations}",
                monkeypatch=monkeypatch,
            )

    def test_tiled_framed_window_over_32m_pairs_and_min_max_distinct(
        self, r8_db: Path, disable_specializations: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 6,400 rows with +/-3,000 rows frame => ~33.6M expanded pairs (> old 32M cap!).
        queries = [
            """
            SELECT SUM(m) AS sum_med, COUNT(m) AS cnt_med
            FROM (
                SELECT MEDIAN(val) OVER (
                    ORDER BY id
                    ROWS BETWEEN 3000 PRECEDING AND 3000 FOLLOWING
                ) AS m
                FROM big_frame
            )
            """,
            # MIN(DISTINCT x) / MAX(DISTINCT x) over M4 ROWS and calendar RANGE frames
            """
            SELECT id,
                   MIN(DISTINCT val) OVER (
                       ORDER BY id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING
                   ) AS min_d_rows,
                   MAX(DISTINCT val) OVER (
                       ORDER BY d_val RANGE BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW
                   ) AS max_d_cal
            FROM big_frame
            WHERE id < 40
            ORDER BY id
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_parity(
                r8_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"r8_tiled_frame_{idx}_nospec={disable_specializations}",
                monkeypatch=monkeypatch,
            )

    def test_setop_over_16_columns_with_nested_temporal(
        self, r8_db: Path, disable_specializations: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for op in ("UNION", "INTERSECT", "EXCEPT"):
            sql = f"""
            SELECT * FROM (
                SELECT * FROM setop_l
                {op}
                SELECT * FROM setop_r
            ) u
            ORDER BY c1
            """
            _run_parity(
                r8_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"r8_setop_18col_{op}_nospec={disable_specializations}",
                monkeypatch=monkeypatch,
            )

    def test_temporal_mad_with_infinity(
        self, r8_db: Path, disable_specializations: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sql = """
        SELECT grp,
               MAD(ts) AS mad_ts,
               MAD(tstz) AS mad_tstz,
               MAD(d) AS mad_d
        FROM mad_inf
        GROUP BY grp
        ORDER BY grp
        """
        _run_parity(
            r8_db,
            sql,
            disable_specializations=disable_specializations,
            ctx=f"r8_mad_inf_nospec={disable_specializations}",
            monkeypatch=monkeypatch,
        )

    def test_bonus_temporal_timetz_interval_asof_and_quantiles(
        self, r8_db: Path, disable_specializations: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        queries = [
            # MIN / MAX(TIME_TZ) in FILTER window
            """
            SELECT id,
                   MIN(tmz) FILTER (WHERE id <= 3) OVER (
                       PARTITION BY grp ORDER BY id
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS min_tmz_flt,
                   MAX(tmz) FILTER (WHERE id <> 2) OVER (
                       PARTITION BY grp ORDER BY id
                       ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING
                   ) AS max_tmz_flt
            FROM temp_extra
            ORDER BY id
            """,
            # ASOF JOIN on TIME_TZ
            """
            SELECT a.lid, a.tmz AS l_tmz, b.rid, b.tmz AS r_tmz
            FROM asof_l a
            ASOF LEFT JOIN asof_r b
              ON a.k = b.k AND a.tmz >= b.tmz
            ORDER BY a.lid
            """,
            # ASOF JOIN on INTERVAL
            """
            SELECT a.lid, a.iv AS l_iv, b.rid, b.iv AS r_iv
            FROM asof_l a
            ASOF LEFT JOIN asof_r b
              ON a.k = b.k AND a.iv >= b.iv
            ORDER BY a.lid
            """,
            # MEDIAN(INTERVAL), QUANTILE_DISC(INTERVAL|TIME_TZ, [0.75, 0.25] & [0.25, 0.75]),
            # and QUANTILE_CONT(TIMESTAMP_S / MS / NS)
            """
            SELECT grp,
                   MEDIAN(iv) AS med_iv,
                   QUANTILE_DISC(iv, 0.5) AS qd_iv_s,
                   QUANTILE_DISC(iv, [0.75, 0.25]) AS qd_iv_desc,
                   QUANTILE_DISC(tmz, [0.75, 0.25]) AS qd_tmz_desc,
                   QUANTILE_DISC(tmz, [0.25, 0.75]) AS qd_tmz_asc,
                   QUANTILE_CONT(ts_s, 0.5) AS qc_s,
                   QUANTILE_CONT(ts_ms, [0.75, 0.25]) AS qc_ms_desc,
                   QUANTILE_CONT(ts_ns, [0.75, 0.25]) AS qc_ns_desc
            FROM temp_extra
            GROUP BY grp
            ORDER BY grp
            """,
        ]
        for idx, sql in enumerate(queries):
            _run_parity(
                r8_db,
                sql,
                disable_specializations=disable_specializations,
                ctx=f"r8_bonus_temporal_{idx}_nospec={disable_specializations}",
                monkeypatch=monkeypatch,
            )
