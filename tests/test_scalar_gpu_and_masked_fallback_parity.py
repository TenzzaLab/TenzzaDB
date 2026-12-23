# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs DuckDB 1.3.0 CPU parity suite covering:
  1. Masked EvaluateLeafNodeViaDuckDB compaction (honoring filter_bitmask for fixed-width
     and VARCHAR fallback expressions, 0-survivor fast path, and host_scalar_rows == surviving).
  2. Native GPU lowering for DATE_SUB/DATESUB (all calendar & sub-month units, negative spans,
     leap days, end-of-month clamping, NULL, +/-infinity), TO_TIMESTAMP, EPOCH_US, EPOCH_NS,
     MAKE_TIMESTAMP (1-arg & 6-arg), and BIT_COUNT (signed/negative/0/INT64_MIN/NULL).
  3. Native GPU 2-column dynamic string ops (CONTAINS, STRPOS/INSTR/POSITION,
     PREFIX/STARTS_WITH/^@, SUFFIX/ENDS_WITH), dynamic SUBSTRING/SUBSTR/LEFT/RIGHT,
     UTF-8 aware REVERSE, and dynamic REPEAT.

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
    reason="Scalar GPU & masked fallback parity suite requires a CUDA or ROCm/HIP GPU",
)


def _extract_host_scalar_rows(status: dict[str, Any]) -> int:
    msg = str(status.get("support_message") or "")
    m = re.search(r"host_scalar_rows=(\d+)", msg)
    return int(m.group(1)) if m else 0


def _assert_native_ok(status: dict[str, Any], ctx: str) -> None:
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


def _run_parity_matrix(
    db_path: Path,
    queries: list[tuple[str, str, int | None]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    init_sql: list[str] | None = None,
) -> None:
    """Runs `(name, sql, max_host_scalar_rows)` against CPU oracle and GPU (disable_spec=0,1)."""
    device = _GPU_DEVICE
    assert device is not None
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        for stmt in init_sql or []:
            oracle.execute(stmt)
        expected = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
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
            for stmt in init_sql or []:
                con.execute(stmt)
            for name, sql, max_host_rows in queries:
                actual = con.execute(sql).fetchall()
                st = tenzza.status(con)
                ctx = f"disable_spec={disable_spec}/{name}"
                _assert_native_ok(st, ctx)
                _assert_rows_equal(actual, expected[name], ctx)
                if max_host_rows is not None:
                    got_host = _extract_host_scalar_rows(st)
                    assert got_host <= max_host_rows, (
                        f"{ctx}: expected host_scalar_rows <= {max_host_rows}, got {got_host} "
                        f"(status={st!r})"
                    )
        finally:
            con.close()


@pytest.fixture(scope="module")
def scalar_parity_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("scalar_gpu_parity") / "parity.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("SET TimeZone = 'UTC'")

        # 1. Filtered fallback compaction table (20,000 rows, 300 with flag=1, 50 with flag=2).
        con.execute(
            """
            CREATE TABLE t_masked AS
            SELECT
                i::INTEGER AS id,
                CASE
                    WHEN i % 1000 = 0 THEN NULL
                    WHEN i < 300 THEN 1
                    WHEN i < 350 THEN 2
                    ELSE 0
                END::INTEGER AS flag,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN ''
                    WHEN i % 5 = 0 THEN 'utf8_caf\u00e9_' || CAST(i AS VARCHAR)
                    ELSE 'payload_row_' || CAST(i AS VARCHAR) || '_tail'
                END::VARCHAR AS s
            FROM range(20000) t(i);
            """
        )

        # 2. Temporal & bitwise scalar test table (edge cases + bulk rows).
        con.execute(
            """
            CREATE TABLE t_temporal (
                id INTEGER,
                d1 DATE,
                d2 DATE,
                ts1 TIMESTAMP,
                ts2 TIMESTAMP,
                tstz TIMESTAMPTZ,
                epoch_d DOUBLE,
                us_i64 BIGINT,
                yr BIGINT,
                mo BIGINT,
                dy BIGINT,
                hr BIGINT,
                mn BIGINT,
                sc DOUBLE,
                b8 TINYINT,
                b16 SMALLINT,
                b32 INTEGER,
                b64 BIGINT
            );
            """
        )
        edge_rows = [
            # Normal forward span
            (
                1,
                "2020-01-15",
                "2024-06-20",
                "2020-01-15 08:30:45.123456",
                "2024-06-20 14:15:30.654321",
                "2024-06-20 14:15:30.654321+00",
                1718892930.654321,
                1718892930654321,
                2024,
                6,
                20,
                14,
                15,
                30.654321,
                0,
                0,
                0,
                0,
            ),
            # Reverse (negative) span
            (
                2,
                "2025-03-10",
                "2020-01-15",
                "2025-03-10 23:00:00",
                "2020-01-15 01:00:00",
                "2020-01-15 01:00:00+00",
                0.0,
                0,
                1970,
                1,
                1,
                0,
                0,
                0.0,
                -1,
                -1,
                -1,
                -1,
            ),
            # Exact end-of-month clamping: Jan 31 -> Feb 29 (leap) with t2 < t1
            (
                3,
                "2020-01-31",
                "2020-02-29",
                "2020-01-31 14:00:00",
                "2020-02-29 10:00:00",
                "2020-02-29 10:00:00+00",
                -86400.5,
                -86400500000,
                2020,
                2,
                29,
                23,
                59,
                59.999999,
                -128,
                -32768,
                -2147483648,
                -9223372036854775808,
            ),
            # End-of-month clamping: Jan 31 -> Feb 29 (leap) with t2 > t1
            (
                4,
                "2020-01-31",
                "2020-02-29",
                "2020-01-31 10:00:00",
                "2020-02-29 14:00:00",
                "2020-02-29 14:00:00+00",
                1700000000.25,
                1700000000250000,
                2020,
                2,
                29,
                24,
                0,
                0.0,
                127,
                32767,
                2147483647,
                9223372036854775807,
            ),
            # End-of-month non-leap: Jan 31 -> Feb 28 and Jan 28 -> Feb 29
            (
                5,
                "2021-01-31",
                "2021-02-28",
                "2020-01-28 14:00:00",
                "2020-02-29 10:00:00",
                "2021-02-28 12:00:00+00",
                946684800.125,
                946684800125000,
                2000,
                2,
                29,
                12,
                34,
                56.789,
                85,
                21845,
                1431655765,
                6148914691236517205,
            ),
            # Same day, t2 < t1 across month end (Jan 29 -> Feb 29)
            (
                6,
                "2020-01-29",
                "2020-02-29",
                "2020-01-29 14:00:00",
                "2020-02-29 10:00:00",
                "1969-12-31 23:59:59.500000+00",
                -0.5,
                -500000,
                1969,
                12,
                31,
                23,
                59,
                59.5,
                -86,
                -21846,
                -1431655766,
                -6148914691236517206,
            ),
            # Sub-24h crossing midnight: date_sub('day') == 0 (unlike date_diff == 1)
            (
                7,
                "1960-05-01",
                "1985-11-30",
                "2020-01-01 23:00:00",
                "2020-01-02 01:00:00",
                "1985-11-30 00:00:00+00",
                -315619200.0,
                -315619200000000,
                1960,
                1,
                1,
                0,
                0,
                0.0,
                1,
                257,
                65537,
                4294967297,
            ),
            # Reversed sub-24h crossing midnight: date_sub('day') == 0
            (
                8,
                "1985-11-30",
                "1960-05-01",
                "2020-01-02 01:00:00",
                "2020-01-01 23:00:00",
                "2035-07-04 06:07:08.000009+00",
                2067142028.000009,
                2067142028000009,
                2035,
                7,
                4,
                6,
                7,
                8.000009,
                -2,
                -2,
                -2,
                -2,
            ),
            # Multi-century / millennium span
            (
                9,
                "0500-03-15",
                "2500-03-14",
                "1900-02-28 12:00:00",
                "2100-02-28 11:59:59.999999",
                "2000-01-01 00:00:00+00",
                946684800.0,
                946684800000000,
                1900,
                2,
                28,
                11,
                59,
                59.0,
                42,
                1023,
                1048575,
                281474976710655,
            ),
            # Equal dates & timestamps
            (
                10,
                "2023-08-15",
                "2023-08-15",
                "2023-08-15 12:34:56.789012",
                "2023-08-15 12:34:56.789012",
                "2023-08-15 12:34:56.789012+00",
                1692102896.789012,
                1692102896789012,
                2023,
                8,
                15,
                12,
                34,
                56.789012,
                7,
                -7,
                777,
                -777,
            ),
            # NULLs
            (
                11,
                None,
                "2023-08-15",
                None,
                "2023-08-15 12:00:00",
                None,
                None,
                None,
                None,
                1,
                1,
                0,
                0,
                0.0,
                None,
                None,
                None,
                None,
            ),
            (
                12,
                "2023-08-15",
                None,
                "2023-08-15 12:00:00",
                None,
                "2023-08-15 12:00:00+00",
                12345.0,
                12345000000,
                2023,
                8,
                15,
                None,
                0,
                0.0,
                3,
                3,
                3,
                3,
            ),
            # +/-infinity dates & timestamps
            (
                13,
                "infinity",
                "2023-08-15",
                "infinity",
                "2023-08-15 12:00:00",
                "infinity",
                1000.0,
                1000000000,
                2023,
                8,
                15,
                0,
                None,
                0.0,
                15,
                255,
                65535,
                -9223372036854775807,
            ),
            (
                14,
                "2023-08-15",
                "-infinity",
                "2023-08-15 12:00:00",
                "-infinity",
                "-infinity",
                -1000.0,
                -1000000000,
                2023,
                8,
                15,
                0,
                0,
                None,
                -16,
                -256,
                -65536,
                9223372036854775806,
            ),
        ]
        con.executemany(
            """
            INSERT INTO t_temporal VALUES (
                ?, CAST(? AS DATE), CAST(? AS DATE),
                CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMPTZ),
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            edge_rows,
        )
        # Add 2,000 synthetic rows so columnar chunks exercise full GPU execution.
        con.execute(
            """
            INSERT INTO t_temporal
            SELECT
                (100 + i)::INTEGER,
                DATE '2015-01-01' + ((i * 7) % 3650)::INTEGER,
                DATE '2018-01-01' + ((i * 11) % 3650)::INTEGER,
                TIMESTAMP '2015-01-01 00:00:00' + INTERVAL (i * 3719) SECOND,
                TIMESTAMP '2018-01-01 00:00:00' + INTERVAL (i * 5113) SECOND,
                (TIMESTAMP '2018-01-01 00:00:00' + INTERVAL (i * 5113) SECOND)::TIMESTAMPTZ,
                (1500000000.0 + i * 123.456)::DOUBLE,
                (1500000000000000 + i * 123456)::BIGINT,
                (2000 + (i % 30))::BIGINT,
                (1 + (i % 12))::BIGINT,
                (1 + (i % 28))::BIGINT,
                (i % 24)::BIGINT,
                (i % 60)::BIGINT,
                ((i % 60) + (i % 1000) / 1000.0)::DOUBLE,
                ((i % 255) - 128)::TINYINT,
                ((i * 131) % 65535 - 32768)::SMALLINT,
                ((i * 2654435761) % 2147483647 - 1000000000)::INTEGER,
                ((i - 1000) * 1000000000003)::BIGINT
            FROM range(2000) t(i);
            """
        )

        # 3. Dynamic 2-column string ops & REVERSE table (ASCII, UTF-8, empty, NULLs, negative indices).
        con.execute(
            """
            CREATE TABLE t_str (
                id INTEGER,
                flag INTEGER,
                hay VARCHAR,
                ndl VARCHAR,
                s_pos BIGINT,
                s_len BIGINT,
                n_i32 INTEGER,
                rep_n BIGINT
            );
            """
        )
        str_edges = [
            (1, 1, "https://example.org/path/query", "example", 9, 7, 5, 2),
            (2, 1, "https://example.org/path/query", "https://", 1, 8, 8, 1),
            (3, 1, "https://example.org/path/query", "query", -5, 5, -6, 0),
            (4, 1, "https://example.org/path/query", "missing", 0, 5, 0, -3),
            (5, 1, "https://example.org/path/query", "", 4, -2, -100, 3),
            (6, 1, "", "", 1, 5, 5, 4),
            (7, 1, "", "a", -1, 1, -1, 2),
            (8, 1, "caf\u00e9_r\u00e9sum\u00e9", "\u00e9", 2, 5, 4, 2),
            (9, 1, "caf\u00e9_r\u00e9sum\u00e9", "caf\u00e9", -4, 3, -3, 1),
            (10, 1, "caf\u00e9_r\u00e9sum\u00e9", "sum\u00e9", 0, 1, 2, 2),
            (11, 1, "\u043f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440", "\u043c\u0438\u0440", 3, 4, 6, 2),
            (12, 1, "\u4f60\u597d\u4e16\u754c\u6d4b\u8bd5", "\u4e16\u754c", -3, 2, -2, 3),
            (13, 1, "a\U0001f986b\U0001f680c", "\U0001f986b", 2, 3, 3, 2),
            (14, 1, "a\U0001f986b\U0001f680c", "\U0001f680c", -2, -2, -2, 1),
            (15, 1, "e\u0301x_y", "x", 1, 4, 2, 2),
            (16, 1, "abcdef", "cd", 4, -2, 100, 0),
            (17, 1, "abcdef", "ef", -2, -2, -2, 2),
            (18, 1, "abcdef", "ab", -10, 2, 3, 1),
            (19, 1, "abcdef", "abcdefg", 10, 5, -9223372036854775808, 1),
            (20, 1, None, "abc", 1, 3, 3, 2),
            (21, 1, "abcdef", None, 2, 2, 2, 2),
            (22, 1, "abcdef", "bc", None, 2, 2, 2),
            (23, 1, "abcdef", "bc", 2, None, None, None),
            (24, 0, "masked_out_row_value", "out", 3, 4, 4, 2),
        ]
        # Note: n_i32 is INTEGER so clamp INT64_MIN into s_pos/s_len row instead.
        fixed_edges = [
            (r[0], r[1], r[2], r[3], r[4], r[5], r[6] if r[6] is None or abs(r[6]) < 2**31 else -1, r[7])
            for r in str_edges
        ]
        con.executemany("INSERT INTO t_str VALUES (?, ?, ?, ?, ?, ?, ?, ?)", fixed_edges)
        con.execute(
            """
            INSERT INTO t_str VALUES
                (25, 1, 'abcdef', 'def', -9223372036854775808, 2, 2, 1),
                (26, 1, 'hello_world', 'world', 9223372036854775807, 2, 2, 1)
            """
        )
        # Add 4,000 rows including repeated dictionary strings & varied substrings.
        con.execute(
            """
            INSERT INTO t_str
            SELECT
                (100 + i)::INTEGER,
                CASE WHEN i % 20 = 0 THEN 1 ELSE 0 END::INTEGER,
                CASE (i % 6)
                    WHEN 0 THEN 'https://docs.example.com/v1/item/' || CAST(i % 50 AS VARCHAR)
                    WHEN 1 THEN 'caf\u00e9/menu/' || CAST(i % 40 AS VARCHAR) || '/\u0442\u0435\u0441\u0442'
                    WHEN 2 THEN '\u4f60\u597d_' || CAST(i % 30 AS VARCHAR) || '_\U0001f986'
                    WHEN 3 THEN ''
                    WHEN 4 THEN NULL
                    ELSE 'alpha_beta_gamma_' || CAST(i % 25 AS VARCHAR)
                END::VARCHAR,
                CASE (i % 7)
                    WHEN 0 THEN 'example.com'
                    WHEN 1 THEN 'https://'
                    WHEN 2 THEN '/\u0442\u0435\u0441\u0442'
                    WHEN 3 THEN ''
                    WHEN 4 THEN 'beta'
                    WHEN 5 THEN NULL
                    ELSE '\U0001f986'
                END::VARCHAR,
                ((i % 25) - 8)::BIGINT,
                ((i % 15) - 3)::BIGINT,
                ((i % 17) - 6)::INTEGER,
                ((i % 5) - 1)::BIGINT
            FROM range(4000) t(i);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def test_masked_host_scalar_fallback_compaction_parity(
    scalar_parity_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify EvaluateLeafNodeViaDuckDB honors filter_bitmask (VARCHAR + fixed-width + 0 rows)."""
    queries: list[tuple[str, str, int | None]] = [
        (
            "masked_md5_projection",
            "SELECT id, MD5(s) FROM t_masked WHERE flag = 1 ORDER BY id",
            300,
        ),
        (
            "masked_md5_agg",
            "SELECT COUNT(*), MIN(MD5(s)), MAX(MD5(s)) FROM t_masked WHERE flag = 1",
            300,
        ),
        (
            "masked_md5_zero_survivors",
            "SELECT id, MD5(s) FROM t_masked WHERE flag = 999 ORDER BY id",
            0,
        ),
        (
            "masked_md5_nonnull_filter",
            "SELECT id, MD5(s) FROM t_masked WHERE flag = 1 AND s IS NOT NULL ORDER BY id",
            300,
        ),
        (
            "masked_fixed_width_levenshtein",
            "SELECT id, LEVENSHTEIN(s, 'payload_row') FROM t_masked WHERE flag = 1 ORDER BY id",
            300,
        ),
        (
            "masked_conjunction_inside_or",
            "SELECT id FROM t_masked WHERE (flag = 1 AND MD5(s) <> '') OR flag = 2 ORDER BY id",
            300,
        ),
    ]
    _run_parity_matrix(scalar_parity_db, queries, monkeypatch)


def test_temporal_and_bitwise_gpu_lowering_parity(
    scalar_parity_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify DATE_SUB, TO_TIMESTAMP, EPOCH_US/NS, MAKE_TIMESTAMP, and BIT_COUNT on GPU."""
    queries: list[tuple[str, str, int | None]] = [
        (
            "date_sub_date_calendar_units",
            """
            SELECT id,
                   DATE_SUB('year', d1, d2),
                   DATE_SUB('isoyear', d1, d2),
                   DATE_SUB('quarter', d1, d2),
                   DATE_SUB('month', d1, d2),
                   DATE_SUB('decade', d1, d2),
                   DATE_SUB('century', d1, d2),
                   DATE_SUB('millennium', d1, d2),
                   DATESUB('month', d2, d1)
            FROM t_temporal
            ORDER BY id
            """,
            0,
        ),
        (
            "date_sub_date_submonth_units",
            """
            SELECT id,
                   DATE_SUB('week', d1, d2),
                   DATE_SUB('day', d1, d2),
                   DATE_SUB('hour', d1, d2),
                   DATE_SUB('minute', d1, d2),
                   DATE_SUB('second', d1, d2),
                   DATE_SUB('millisecond', d1, d2),
                   DATE_SUB('microsecond', d1, d2)
            FROM t_temporal
            ORDER BY id
            """,
            0,
        ),
        (
            "date_sub_timestamp_all_units",
            """
            SELECT id,
                   DATE_SUB('year', ts1, ts2),
                   DATE_SUB('quarter', ts1, ts2),
                   DATE_SUB('month', ts1, ts2),
                   DATE_SUB('week', ts1, ts2),
                   DATE_SUB('day', ts1, ts2),
                   DATE_SUB('hour', ts1, ts2),
                   DATE_SUB('minute', ts1, ts2),
                   DATE_SUB('second', ts1, ts2),
                   DATE_SUB('millisecond', ts1, ts2),
                   DATE_SUB('microsecond', ts1, ts2),
                   DATE_SUB('month', ts2, ts1)
            FROM t_temporal
            ORDER BY id
            """,
            0,
        ),
        (
            "date_sub_null_unit",
            "SELECT id, DATE_SUB(NULL::VARCHAR, d1, d2) FROM t_temporal WHERE id <= 14 ORDER BY id",
            0,
        ),
        (
            "to_timestamp_and_epoch_us_ns",
            """
            SELECT id,
                   TO_TIMESTAMP(epoch_d),
                   EPOCH_US(ts1),
                   EPOCH_US(d1),
                   EPOCH_US(tstz),
                   EPOCH_NS(ts1),
                   EPOCH_NS(d1),
                   EPOCH_NS(tstz)
            FROM t_temporal
            WHERE id <> 9
            ORDER BY id
            """,
            0,
        ),
        (
            "make_timestamp_1arg_and_6arg",
            """
            SELECT id,
                   MAKE_TIMESTAMP(us_i64),
                   MAKE_TIMESTAMP(yr, mo, dy, hr, mn, sc)
            FROM t_temporal
            ORDER BY id
            """,
            0,
        ),
        (
            "bit_count_all_signed_widths",
            """
            SELECT id,
                   BIT_COUNT(b8),
                   BIT_COUNT(b16),
                   BIT_COUNT(b32),
                   BIT_COUNT(b64)
            FROM t_temporal
            ORDER BY id
            """,
            0,
        ),
    ]
    _run_parity_matrix(
        scalar_parity_db,
        queries,
        monkeypatch,
        init_sql=["SET TimeZone = 'UTC'"],
    )


def test_dynamic_string_ops_and_reverse_parity(
    scalar_parity_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 2-col CONTAINS/STRPOS/PREFIX/SUFFIX, dynamic SUBSTRING/LEFT/RIGHT, REVERSE, REPEAT."""
    queries: list[tuple[str, str, int | None]] = [
        (
            "dynamic_2col_contains_prefix_suffix",
            """
            SELECT id,
                   CONTAINS(hay, ndl),
                   PREFIX(hay, ndl),
                   STARTS_WITH(hay, ndl),
                   hay ^@ ndl,
                   SUFFIX(hay, ndl),
                   ENDS_WITH(hay, ndl)
            FROM t_str
            ORDER BY id
            """,
            0,
        ),
        (
            "dynamic_2col_strpos_instr_position",
            """
            SELECT id,
                   STRPOS(hay, ndl),
                   INSTR(hay, ndl),
                   POSITION(ndl IN hay)
            FROM t_str
            ORDER BY id
            """,
            0,
        ),
        (
            "dynamic_substring_2arg_3arg",
            """
            SELECT id,
                   SUBSTRING(hay, s_pos),
                   SUBSTR(hay, s_pos, s_len),
                   SUBSTRING(hay, 4, -2),
                   SUBSTRING(hay, -2, -2)
            FROM t_str
            WHERE id NOT IN (25, 26)
            ORDER BY id
            """,
            0,
        ),
        (
            "dynamic_left_right",
            """
            SELECT id,
                   LEFT(hay, n_i32),
                   RIGHT(hay, n_i32),
                   LEFT(hay, s_pos),
                   RIGHT(hay, s_pos)
            FROM t_str
            WHERE id <> 26
            ORDER BY id
            """,
            0,
        ),
        (
            "dynamic_right_i64_max",
            "SELECT id, RIGHT(hay, s_pos) FROM t_str WHERE id IN (25, 26) ORDER BY id",
            0,
        ),
        (
            "reverse_and_repeat_utf8",
            """
            SELECT id,
                   REVERSE(hay),
                   REVERSE(REVERSE(hay)) = hay,
                   REPEAT(ndl, rep_n),
                   BIT_COUNT(LENGTH(REVERSE(hay)))
            FROM t_str
            ORDER BY id
            """,
            0,
        ),
        (
            "filtered_dynamic_string_ops",
            """
            SELECT id,
                   CONTAINS(hay, ndl),
                   STRPOS(hay, ndl),
                   SUBSTRING(hay, s_pos, s_len),
                   REVERSE(hay)
            FROM t_str
            WHERE flag = 1 AND id NOT IN (25, 26)
            ORDER BY id
            """,
            0,
        ),
        (
            "where_2col_contains_and_strpos",
            """
            SELECT id
            FROM t_str
            WHERE CONTAINS(hay, ndl) AND STRPOS(hay, ndl) > 0
            ORDER BY id
            """,
            0,
        ),
    ]
    _run_parity_matrix(scalar_parity_db, queries, monkeypatch)


def test_scalar_out_of_range_errors_match_duckdb(
    scalar_parity_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify out-of-range SUBSTRING offset and invalid MAKE_TIMESTAMP fail closed like DuckDB."""
    device = _GPU_DEVICE
    assert device is not None
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    con = tenzza.connect(
        str(scalar_parity_db),
        mode="gpu",
        device=device,
        require_native=True,
        read_only=True,
    )
    try:
        with pytest.raises(duckdb.Error):
            con.execute("SELECT SUBSTRING(hay, s_pos, 2) FROM t_str WHERE id = 26").fetchall()
        with pytest.raises(duckdb.Error):
            con.execute(
                "SELECT MAKE_TIMESTAMP(yr, mo, dy, hr + 25, mn, sc) FROM t_temporal WHERE id = 1"
            ).fetchall()
        with pytest.raises(duckdb.Error):
            con.execute(
                "SELECT MAKE_TIMESTAMP(b64) FROM t_temporal WHERE id = 4"
            ).fetchall()
        with pytest.raises(duckdb.Error):
            con.execute(
                "SELECT MAKE_TIMESTAMP(b64) FROM t_temporal WHERE id = 3"
            ).fetchall()
    finally:
        con.close()


def test_p03_p04_3vl_and_zero_arg_masked_fallback_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5 review regressions:
    - P0-3: Exact 3VL FALSE vs NULL semantics for AND inside JOIN keys, BETWEEN, IN, and CASE.
    - P0-4: Filtered queries with 0-arg fallback functions (`version()`, `random()`, `uuid()`).
    """
    db_path = tmp_path / "r5_p03_p04.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t_3vl (
                id INTEGER,
                a INTEGER,
                s VARCHAR,
                flag BOOLEAN
            );
            INSERT INTO t_3vl VALUES
                (1, 1, 'abc', TRUE),
                (2, 1, 'zzz', FALSE),
                (3, NULL, 'zzz', FALSE),
                (4, NULL, 'abc', FALSE),
                (5, 2, 'abc', FALSE),
                (6, NULL, NULL, NULL),
                (7, 1, NULL, FALSE);

            CREATE TABLE t_3vl_r (
                flag BOOLEAN,
                lbl VARCHAR
            );
            INSERT INTO t_3vl_r VALUES (FALSE, 'F'), (TRUE, 'T');

            CREATE TABLE t_zero_arg AS
            SELECT i::INTEGER AS id, (i % 2)::INTEGER AS flag
            FROM range(64) t(i);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries: list[tuple[str, str, int | None]] = [
        (
            "p03_join_key_and_3vl",
            """
            SELECT l.id, r.lbl
            FROM t_3vl l
            JOIN t_3vl_r r ON (l.a = 1 AND MD5(l.s) = 'abc') = r.flag
            ORDER BY l.id, r.lbl
            """,
            None,
        ),
        (
            "p03_between_false_and_false_3vl",
            """
            SELECT id
            FROM t_3vl
            WHERE (a = 1 AND MD5(s) = 'abc') BETWEEN FALSE AND FALSE
            ORDER BY id
            """,
            None,
        ),
        (
            "p03_in_false_3vl",
            """
            SELECT id
            FROM t_3vl
            WHERE (a = 1 AND MD5(s) = 'abc') IN (FALSE)
            ORDER BY id
            """,
            None,
        ),
        (
            "p03_case_between_3vl",
            """
            SELECT id
            FROM t_3vl
            WHERE (CASE WHEN (a = 1 AND MD5(s) = 'abc') BETWEEN FALSE AND FALSE
                        THEN 'y' ELSE 'n' END) = 'y'
            ORDER BY id
            """,
            None,
        ),
        (
            "p04_filtered_version_zero_arg",
            "SELECT id FROM t_zero_arg WHERE flag = 1 AND version() <> '' ORDER BY id",
            None,
        ),
        (
            "p04_filtered_random_zero_arg",
            "SELECT COUNT(*) FROM t_zero_arg WHERE flag = 1 AND random() >= 0.0",
            None,
        ),
        (
            "p04_filtered_uuid_zero_arg",
            "SELECT COUNT(*) FROM t_zero_arg WHERE flag = 1 AND LENGTH(uuid()::VARCHAR) > 0",
            None,
        ),
        (
            "p04_filtered_zero_survivors_random",
            "SELECT COUNT(*) FROM t_zero_arg WHERE flag = 99 AND random() >= 0.0",
            0,
        ),
    ]
    _run_parity_matrix(db_path, queries, monkeypatch)


def test_p11_p12_p13_make_timestamp_and_complex_reverse_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5 review regressions:
    - P1-1: Exact 1-arg & 6-arg MAKE_TIMESTAMP finiteness (`INT64_MIN` finite, `+/-INT64_MAX` error).
    - P1-2: 6-arg MAKE_TIMESTAMP NULL short-circuit before MAKE_DATE and `d64 * 86400e6`.
    - P1-3: Complex UAX #29 REVERSE (flags, Hangul Jamo, Arabic, Devanagari, Japanese marks, ZWJ).
    """
    db_path = tmp_path / "r5_p11_p12_p13.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t_ts_edge (
                id INTEGER,
                b64 BIGINT,
                yr BIGINT,
                mo BIGINT,
                dy BIGINT,
                hr BIGINT,
                mn BIGINT,
                sc DOUBLE
            );
            INSERT INTO t_ts_edge VALUES
                (1, -9223372036854775808, 2024, 2, 30, NULL, 0, 0.0),
                (2, -9223372036854775807, 294277, 1, 1, NULL, 0, 0.0),
                (3, -9223372036854775806, 2024, 2, 29, 24, 0, 0.0),
                (4,  9223372036854775806, 294247, 1, 10, 4, 0, 54.775806),
                (5,  9223372036854775807, 294247, 1, 10, 4, 0, 54.775807),
                (6,  NULL,                2024, 2, 30, 12, 0, NULL);

            CREATE TABLE t_rev_uax29 (
                id INTEGER,
                flag INTEGER,
                s VARCHAR
            );
            """
        )
        con.executemany(
            "INSERT INTO t_rev_uax29 VALUES (?, ?, ?)",
            [
                (1, 1, "🇺🇸"),
                (2, 1, "🇺🇸🇨🇦"),
                (3, 1, "각"),
                (4, 1, "مَرْحَبًا"),
                (5, 1, "नमस्ते"),
                (6, 1, "がぎ"),
                (7, 1, "👨‍👩‍👧‍👦"),
                (8, 1, "👍🏽"),
                (9, 1, "café_hello"),
                (10, 0, "🇺🇸"),
                (11, 1, None),
            ],
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries: list[tuple[str, str, int | None]] = [
        (
            "p11_make_timestamp_int64_min_and_finite_edges",
            """
            SELECT id, EPOCH_US(MAKE_TIMESTAMP(b64))
            FROM t_ts_edge
            WHERE id IN (1, 3, 4, 6)
            ORDER BY id
            """,
            0,
        ),
        (
            "p12_make_timestamp_6arg_null_before_invalid_or_overflow_date",
            """
            SELECT id, MAKE_TIMESTAMP(yr, mo, dy, hr, mn, sc)
            FROM t_ts_edge
            WHERE id IN (1, 2, 3, 4, 6)
            ORDER BY id
            """,
            0,
        ),
        (
            "p13_reverse_uax29_complex_graphemes_unfiltered",
            "SELECT id, REVERSE(s) FROM t_rev_uax29 ORDER BY id",
            None,
        ),
        (
            "p13_reverse_uax29_complex_graphemes_filtered",
            "SELECT id, REVERSE(s) FROM t_rev_uax29 WHERE flag = 1 ORDER BY id",
            None,
        ),
    ]
    _run_parity_matrix(db_path, queries, monkeypatch)

    # Verify exact error parity on -INT64_MAX (-9223372036854775807 = ninfinity), +INT64_MAX,
    # and 6-arg +INT64_MAX in BOTH default and disable_specializations=1 modes.
    device = _GPU_DEVICE
    assert device is not None
    error_queries = [
        "SELECT EPOCH_US(MAKE_TIMESTAMP(b64)) FROM t_ts_edge WHERE id = 2",
        "SELECT EPOCH_US(MAKE_TIMESTAMP(b64)) FROM t_ts_edge WHERE id = 5",
        "SELECT MAKE_TIMESTAMP(yr, mo, dy, hr, mn, sc) FROM t_ts_edge WHERE id = 5",
    ]
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        for sql in error_queries:
            with pytest.raises(duckdb.Error):
                oracle.execute(sql).fetchall()
    finally:
        oracle.close()

    for disable_spec in (False, True):
        if disable_spec:
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        gpu_con = tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            require_native=True,
            read_only=True,
        )
        try:
            for sql in error_queries:
                with pytest.raises(duckdb.Error):
                    gpu_con.execute(sql).fetchall()
        finally:
            gpu_con.close()
