# SPDX-License-Identifier: Apache-2.0
"""Comprehensive GPU vs live DuckDB 1.3.0 oracle suite for Wave 2 Universal Expr & String Engine.

Every positive test executes under `require_native=True` (`mode="tqex-gpu"` / `tqex_required=true`),
asserts `selected_engine == "tqex"`, `support_code == "SUPPORTED"`, `cpu_fallback_executions == 0`,
`native_physical_children == 0`, and verifies exact row-for-row parity (including NULLs, NaN,
edge cases, and compressed `.tzdb` storage) against an independent pure DuckDB 1.3.0 connection.

Every negative fail-closed test verifies:
  1. Under `require_native=True`, unsupported constructs fail closed with `NotImplementedException`
     containing `NATIVE_PLAN_UNAVAILABLE`.
  2. Under `mode="auto"` (`require_native=False`), DuckDB-valid unsupported constructs fall back
     cleanly to DuckDB CPU with exact oracle parity.
"""

from __future__ import annotations

import ctypes
from datetime import date, datetime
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
            if hasattr(lib, "tqex_backend_available"):
                lib.tqex_backend_available.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                ]
                lib.tqex_backend_available.restype = ctypes.c_int32
                err = ctypes.create_string_buffer(256)
                if lib.tqex_backend_available(0, err, len(err)) == 1:
                    return "cuda:0"
            elif hasattr(lib, "tqex_expr_engine_abi_version_v1"):
                return "cuda:0"
        except Exception:
            pass
    return None


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Wave 2 universal GPU expr/string suite requires a CUDA or ROCm/HIP GPU",
)


def _norm_val(v: Any) -> Any:
    if isinstance(v, float) and math.isnan(v):
        return ("__NAN__",)
    if isinstance(v, float) and v == 0.0:
        return 0.0
    return v


def _norm_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return [tuple(_norm_val(x) for x in r) for r in rows]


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
) -> list[tuple[Any, ...]]:
    actual = gpu_conn.execute(sql).fetchall()
    st = gpu_conn.status()
    _assert_gpu_native(st, sql)
    expected = oracle.execute(sql).fetchall()
    assert _norm_rows(actual) == _norm_rows(expected), (
        f"GPU vs DuckDB 1.3.0 mismatch on SQL:\n  {sql}\n"
        f"  actual  ={actual[:10]}\n"
        f"  expected={expected[:10]}"
    )
    return actual


def _populate_core_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE w2_core (
            id INT,
            i INT,
            b BIGINT,
            x DOUBLE,
            flag BOOLEAN,
            d DATE,
            ts TIMESTAMP,
            dec10 DECIMAL(10, 2),
            dec4 DECIMAL(4, 2),
            dec24 DECIMAL(24, 4),
            s_num VARCHAR,
            s_txt VARCHAR,
            s_aux VARCHAR
        )
        """
    )
    rows: list[tuple[Any, ...]] = [
        (
            0, 1, 0, 2.5, True,
            date(2024, 1, 31), datetime(2024, 1, 31, 14, 25, 36),
            Decimal("123.45"), Decimal("12.45"), Decimal("12345678901234.5678"),
            "42", "Привет Мир Café", "alpha/beta/gamma",
        ),
        (
            1, 2, 1700000000123, -2.5, False,
            date(2023, 1, 31), datetime(2023, 1, 31, 23, 59, 59),
            Decimal("-123.45"), Decimal("-12.45"), Decimal("-987654321098.4321"),
            "  -99  ", "  xxCafé Ñoñoxx  ", "a/b/c/d",
        ),
        (
            2, 3, -86400000, -128.4, None,
            date(2020, 2, 29), datetime(1969, 12, 31, 23, 30, 15),
            Decimal("99.95"), Decimal("9.95"), Decimal("0.0055"),
            "not_a_num", "héllo世界", "item-123-end",
        ),
        (
            3, 1000, 1000, -0.4, True,
            date(1970, 1, 1), datetime(2024, 7, 4, 8, 5, 9),
            Decimal("0.00"), Decimal("0.00"), Decimal("100.5000"),
            "999999999999999999999", "aaa-aa-a", "FOO-42-bar",
        ),
        (
            4, -5, -1, float("nan"), False,
            date(2024, 12, 31), datetime(2024, 12, 31, 0, 0, 0),
            Decimal("15.50"), Decimal("15.50"), Decimal("-0.0055"),
            "3.14159", "é中helloé中", "aé中",
        ),
        (
            5, 50, 86400000, float("inf"), None,
            date(1900, 3, 1), datetime(2025, 3, 31, 12, 0, 0),
            Decimal("-15.50"), Decimal("-15.50"), Decimal("42.1250"),
            "true", "", "onlyone",
        ),
        (
            6, 250, -3600000, float("-inf"), True,
            date(2024, 2, 29), datetime(2024, 2, 29, 6, 30, 0),
            Decimal("555.55"), Decimal("55.55"), Decimal("9999.9999"),
            "2024-02-29", None, None,
        ),
        (
            7, None, None, None, None,
            None, None,
            None, None, None,
            None, "Ёжик в Тумане", "key=VAL_99",
        ),
        (
            8, 499, 5000, 1e20, False,
            date(2023, 6, 15), datetime(2023, 6, 15, 18, 45, 30),
            Decimal("12.34"), Decimal("1.23"), Decimal("12.3456"),
            "2024-06-15 10:20:30", "xyABxy", "foo-999-baz",
        ),
        (
            9, 12, 123456789, -0.0, True,
            date(2000, 1, 1), datetime(2000, 1, 1, 0, 0, 1),
            Decimal("-0.05"), Decimal("-0.05"), Decimal("-12.3456"),
            "123.45", "Test-Case-77", "p1|p2|p3",
        ),
    ]
    con.executemany(
        "INSERT INTO w2_core VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )

    # Extra table for invalid make_date parity and fail-closed Unicode tests.
    con.execute("CREATE TABLE w2_neg (id INT, y INT, m INT, d INT, s VARCHAR, dt DATE)")
    con.executemany(
        "INSERT INTO w2_neg VALUES (?, ?, ?, ?, ?, ?)",
        [
            (0, 2023, 2, 29, "straße", date(2024, 1, 15)),
            (1, 2024, 13, 1, "İstanbul", date(2024, 6, 1)),
            (2, 2024, 2, 29, "normal", date(2024, 12, 31)),
        ],
    )


@pytest.fixture(scope="module")
def w2_env(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("w2_universal_gpu")
    db_path = tmp / "w2_flat.db"
    oracle_path = tmp / "w2_oracle.db"

    for p in (db_path, oracle_path):
        c = duckdb.connect(str(p), config={"threads": "4"})
        try:
            _populate_core_tables(c)
            c.execute("CHECKPOINT")
        finally:
            c.close()

    # Also build a compressed companion `.tzdb` table over 4,096 rows (multi-block compressed
    # LocalDict / FOR_BP storage) to verify Wave 2 operators directly on compressed storage.
    tz_ref = tmp / "w2_tz_ref.db"
    tz_shell = tmp / "w2_tz.db"
    tz_file = tmp / "w2_tz.tzdb"
    tz_oracle = tmp / "w2_tz_oracle.db"
    for p in (tz_ref, tz_oracle):
        c = duckdb.connect(str(p), config={"threads": "4"})
        try:
            _populate_core_tables(c)
            c.execute(
                """
                CREATE TABLE w2_comp AS
                SELECT
                    CAST(r AS INT) AS id,
                    w.i,
                    w.b,
                    w.x,
                    w.flag,
                    w.d,
                    w.ts,
                    w.dec10,
                    w.s_num,
                    w.s_txt,
                    w.s_aux
                FROM range(0, 4096) t(r)
                JOIN w2_core w ON (r % 10) = w.id
                """
            )
            c.execute("CHECKPOINT")
        finally:
            c.close()

    sh = duckdb.connect(str(tz_shell), config={"threads": "4"})
    try:
        sh.execute(
            """
            CREATE TABLE w2_comp (
                id INT,
                i INT,
                b BIGINT,
                x DOUBLE,
                flag BOOLEAN,
                d DATE,
                ts TIMESTAMP,
                dec10 DECIMAL(10, 2),
                s_num VARCHAR,
                s_txt VARCHAR,
                s_aux VARCHAR
            )
            """
        )
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    writer = tqex.connect(str(tz_ref), mode="auto", device=_GPU_DEVICE)
    try:
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'w2_comp', 'SELECT * FROM w2_comp', 'auto')",
            [str(tz_file)],
        ).fetchone()
        assert wrow is not None and wrow[0] == 4096
    finally:
        writer.close()

    gpu_flat = tqex.connect(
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
    oracle_flat = duckdb.connect(str(oracle_path), read_only=True, config={"threads": "4"})

    gpu_tz = tqex.connect(
        str(tz_shell),
        mode="tqex-gpu",
        device=_GPU_DEVICE,
        read_only=True,
        require_native=True,
    )
    oracle_tz = duckdb.connect(str(tz_oracle), read_only=True, config={"threads": "4"})

    yield {
        "gpu_flat": gpu_flat,
        "gpu_auto": gpu_auto,
        "oracle_flat": oracle_flat,
        "gpu_tz": gpu_tz,
        "oracle_tz": oracle_tz,
    }

    gpu_flat.close()
    gpu_auto.close()
    oracle_flat.close()
    gpu_tz.close()
    oracle_tz.close()


# =============================================================================
# 1. TRY_CAST (numeric overflow/NaN/Inf/neg->unsigned, DATE<->TS, VARCHAR->*)
# =============================================================================


def test_try_cast_numeric_and_temporal(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               TRY_CAST(x AS INTEGER),
               TRY_CAST(x AS TINYINT),
               TRY_CAST(x AS UTINYINT),
               TRY_CAST(x AS BIGINT),
               TRY_CAST(i AS UTINYINT),
               TRY_CAST(i AS TINYINT),
               TRY_CAST(d AS TIMESTAMP),
               TRY_CAST(ts AS DATE)
        FROM w2_core
        ORDER BY id
        """,
    )


def test_try_cast_varchar_flat_and_tzdb(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               TRY_CAST(s_num AS INTEGER),
               TRY_CAST(s_num AS BIGINT),
               TRY_CAST(s_num AS UTINYINT),
               TRY_CAST(s_num AS DOUBLE),
               TRY_CAST(s_num AS BOOLEAN),
               TRY_CAST(s_num AS DATE),
               TRY_CAST(s_num AS TIMESTAMP),
               TRY_CAST(s_num AS DECIMAL(10, 2))
        FROM w2_core
        ORDER BY id
        """,
    )
    # Also directly over compressed .tzdb VARCHAR column (zero CPU unpack).
    gtz, otz = w2_env["gpu_tz"], w2_env["oracle_tz"]
    _assert_oracle_parity(
        gtz, otz,
        """
        SELECT id,
               TRY_CAST(s_num AS INTEGER),
               TRY_CAST(s_num AS DOUBLE),
               TRY_CAST(s_num AS DATE),
               TRY_CAST(s_num AS DECIMAL(10, 2))
        FROM w2_comp
        WHERE id < 50
        ORDER BY id
        """,
    )


# =============================================================================
# 2. IS [NOT] TRUE / FALSE & IS [NOT] DISTINCT FROM
# =============================================================================


def test_is_bool_and_distinct_from(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               flag IS TRUE,
               flag IS FALSE,
               flag IS NOT TRUE,
               flag IS NOT FALSE,
               i IS DISTINCT FROM 2,
               i IS NOT DISTINCT FROM 2,
               x IS DISTINCT FROM x,
               x IS NOT DISTINCT FROM x,
               s_txt IS DISTINCT FROM 'xyABxy',
               s_txt IS NOT DISTINCT FROM 'xyABxy'
        FROM w2_core
        ORDER BY id
        """,
    )
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               (flag IS NOT TRUE) AND (i IS DISTINCT FROM 50),
               CASE WHEN (flag IS FALSE) OR (i IS NOT DISTINCT FROM 2) THEN 1 ELSE 0 END
        FROM w2_core
        ORDER BY id
        """,
    )
    _assert_oracle_parity(
        g, o,
        "SELECT SUM(CASE WHEN (flag IS NOT TRUE) AND (i IS DISTINCT FROM 50) THEN 1 ELSE 0 END) FROM w2_core",
    )


# =============================================================================
# 3. Large Constant IN / NOT IN (50+, 500+, NULLs, NaN, VARCHAR, .tzdb)
# =============================================================================


def test_in_list_large_numeric_float_varchar_and_nulls(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]

    in_60 = ", ".join(str(k) for k in range(1, 61))
    in_550 = ", ".join(str(k) for k in range(1, 551))
    _assert_oracle_parity(
        g, o,
        f"""
        SELECT id,
               i IN ({in_60}),
               i NOT IN ({in_60}),
               i IN ({in_60}, NULL),
               i NOT IN ({in_60}, NULL),
               i IN ({in_550}),
               i NOT IN ({in_550})
        FROM w2_core
        ORDER BY id
        """,
    )
    _assert_oracle_parity(
        g, o,
        f"SELECT id FROM w2_core WHERE i NOT IN ({in_60}) ORDER BY id",
    )
    _assert_oracle_parity(
        g, o,
        f"SELECT id FROM w2_core WHERE i NOT IN ({in_60}, NULL) ORDER BY id",
    )

    # Double IN with NaN and -0.0 / +0.0 parity.
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               x IN (2.5, -2.5, 0.0, CAST('nan' AS DOUBLE), 999.0),
               x NOT IN (2.5, CAST('nan' AS DOUBLE), NULL)
        FROM w2_core
        ORDER BY id
        """,
    )

    # VARCHAR IN / NOT IN with and without NULL, flat and compressed .tzdb.
    str_list = ", ".join(
        ["'Привет Мир Café'", "'héllo世界'", "'xyABxy'", "''"]
        + [f"'dummy_{k}'" for k in range(40)]
    )
    _assert_oracle_parity(
        g, o,
        f"""
        SELECT id,
               s_txt IN ({str_list}),
               s_txt NOT IN ({str_list}),
               s_txt IN ({str_list}, NULL),
               s_txt NOT IN ({str_list}, NULL)
        FROM w2_core
        ORDER BY id
        """,
    )
    gtz, otz = w2_env["gpu_tz"], w2_env["oracle_tz"]
    _assert_oracle_parity(
        gtz, otz,
        f"""
        SELECT SUM(CASE WHEN s_txt IN ({str_list}) AND i NOT IN ({in_60}) THEN 1 ELSE 0 END),
               SUM(CASE WHEN s_txt NOT IN ({str_list}, NULL) THEN 1 ELSE 0 END)
        FROM w2_comp
        """,
    )


# =============================================================================
# 4. Temporal: EPOCH_MS, MAKE_DATE (+ error parity), STRFTIME, Month INTERVAL
# =============================================================================


def test_temporal_epoch_ms_make_date_and_month_interval(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               EPOCH_MS(b),
               MAKE_DATE(2024, CASE WHEN i BETWEEN 1 AND 12 THEN i ELSE 2 END, 28),
               d + INTERVAL 1 MONTH,
               d - INTERVAL 1 MONTH,
               ts + INTERVAL '1 year 2 months 3 days',
               ts - INTERVAL '2 months 5 hours',
               TRY_CAST(s_num AS DATE) + INTERVAL 1 MONTH
        FROM w2_core
        ORDER BY id
        """,
    )
    # Verify exact calendar month-end clamping on leap vs non-leap years.
    rows = _assert_oracle_parity(
        g, o,
        "SELECT id, CAST(d + INTERVAL 1 MONTH AS DATE) FROM w2_core WHERE id <= 1 ORDER BY id",
    )
    assert rows == [(0, date(2024, 2, 29)), (1, date(2023, 2, 28))]

    # Invalid MAKE_DATE (2023-02-29) must raise an out-of-range / conversion error (GPU raises OutOfRangeException).
    with pytest.raises((duckdb.ConversionException, duckdb.OutOfRangeException)):
        o.execute("SELECT MAKE_DATE(y, m, d) FROM w2_neg WHERE id = 0").fetchall()
    with pytest.raises(duckdb.OutOfRangeException):
        g.execute("SELECT MAKE_DATE(y, m, d) FROM w2_neg WHERE id = 0").fetchall()


def test_strftime_all_specifiers_and_fail_closed(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    auto = w2_env["gpu_auto"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               STRFTIME(d, '%Y-%m-%d'),
               STRFTIME('%Y/%m/%d (%a %A %b %B)', d),
               STRFTIME(ts, '%Y-%m-%d %H:%M:%S j=%j w=%w u=%u V=%V %%'),
               STRFTIME(d, 'UTF8-年份-%Y-%m')
        FROM w2_core
        ORDER BY id
        """,
    )
    # Unsupported specifier %Z must fail closed under require_native=True...
    bad_sql = "SELECT STRFTIME(dt, '%Y %Z') FROM w2_neg"
    with pytest.raises(duckdb.NotImplementedException) as exc_info:
        g.execute(bad_sql).fetchall()
    assert "NATIVE_PLAN_UNAVAILABLE" in str(exc_info.value) or "UNSUPPORTED_STRFTIME" in str(
        exc_info.value
    )
    # ...and fall back cleanly to DuckDB CPU under mode='auto' without require_native.
    auto_res = auto.execute(bad_sql).fetchall()
    exp_res = o.execute(bad_sql).fetchall()
    assert auto_res == exp_res


# =============================================================================
# 5. DECIMAL Scale-Aware ROUND & TRUNC (I64 & I128)
# =============================================================================


def test_decimal_round_and_trunc(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               ROUND(dec10),
               ROUND(dec10, 1),
               ROUND(dec10, 0),
               ROUND(dec10, -1),
               ROUND(dec10, 4),
               TRUNC(dec10),
               ROUND(dec4, 1),
               TRUNC(dec4),
               ROUND(dec24, 2),
               ROUND(dec24, -2),
               TRUNC(dec24)
        FROM w2_core
        ORDER BY id
        """,
    )


# =============================================================================
# 6. 1:1 BMP UTF-8 LOWER / UPPER (+ Fail-Closed on ß & İ)
# =============================================================================


def test_utf8_bmp_lower_upper_and_fail_closed(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    auto = w2_env["gpu_auto"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id, LOWER(s_txt), UPPER(s_txt)
        FROM w2_core
        ORDER BY id
        """,
    )
    # Compressed .tzdb VARCHAR column.
    gtz, otz = w2_env["gpu_tz"], w2_env["oracle_tz"]
    _assert_oracle_parity(
        gtz, otz,
        """
        SELECT id, LOWER(s_txt), UPPER(s_txt)
        FROM w2_comp
        WHERE id < 50
        ORDER BY id
        """,
    )
    # Full 1,114,112-codepoint DuckDB 1.3.0 Unicode parity natively on GPU (including
    # byte-length-changing UPPER('ß') -> 'ẞ' and LOWER('İ') -> 'i' under require_native=True).
    for sql in (
        "SELECT UPPER(s), LOWER(s) FROM w2_neg WHERE id = 0",
        "SELECT UPPER(s), LOWER(s) FROM w2_neg WHERE id = 1",
    ):
        _assert_oracle_parity(g, o, sql)
    # Fail-closed on unsupported inline regex flag under require_native=True with clean auto fallback.
    bad_re = "SELECT REGEXP_MATCHES(s, '(?i)a') FROM w2_neg WHERE id = 2"
    with pytest.raises(duckdb.NotImplementedException) as exc_info:
        g.execute(bad_re).fetchall()
    assert "NATIVE_PLAN_UNAVAILABLE" in str(exc_info.value)
    assert auto.execute(bad_re).fetchall() == o.execute(bad_re).fetchall()


# =============================================================================
# 7. 2-Arg TRIM / LTRIM / RTRIM & Signed UTF-8 LEFT / RIGHT
# =============================================================================


def test_trim_chars_and_signed_left_right(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               TRIM(s_txt, ' x'),
               LTRIM(s_txt, ' xy'),
               RTRIM(s_txt, ' xy'),
               TRIM(s_txt, 'é中'),
               TRIM(s_txt, ''),
               LEFT(s_txt, 3),
               RIGHT(s_txt, 3),
               LEFT(s_txt, 0),
               RIGHT(s_txt, 0),
               LEFT(s_txt, -2),
               RIGHT(s_txt, -2),
               LEFT(s_txt, -20),
               RIGHT(s_txt, -20)
        FROM w2_core
        ORDER BY id
        """,
    )
    gtz, otz = w2_env["gpu_tz"], w2_env["oracle_tz"]
    _assert_oracle_parity(
        gtz, otz,
        """
        SELECT id, TRIM(s_txt, ' xyé中'), LEFT(s_txt, -2), RIGHT(s_txt, -2)
        FROM w2_comp
        WHERE id < 50
        ORDER BY id
        """,
    )


# =============================================================================
# 8. CONCAT, ||, CONCAT_WS
# =============================================================================


def test_string_concat_variants(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               CONCAT(s_txt, '-', s_aux),
               CONCAT(s_txt, NULL, s_aux),
               s_txt || '-' || s_aux || '!',
               CONCAT_WS('|', s_txt, s_aux, 'tail'),
               CONCAT_WS(',', s_txt, NULL, s_aux),
               CONCAT_WS(CAST(NULL AS VARCHAR), s_txt, s_aux)
        FROM w2_core
        ORDER BY id
        """,
    )
    gtz, otz = w2_env["gpu_tz"], w2_env["oracle_tz"]
    _assert_oracle_parity(
        gtz, otz,
        """
        SELECT id,
               CONCAT(s_txt, ':', s_aux),
               s_txt || '/' || s_aux,
               CONCAT_WS('-', s_txt, s_aux)
        FROM w2_comp
        WHERE id < 50
        ORDER BY id
        """,
    )


# =============================================================================
# 9. REPLACE & SPLIT_PART
# =============================================================================


def test_replace_and_split_part(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               REPLACE(s_txt, 'aa', 'B'),
               REPLACE(s_txt, 'x', ''),
               REPLACE(s_txt, '', 'Z'),
               SPLIT_PART(s_aux, '/', 1),
               SPLIT_PART(s_aux, '/', 2),
               SPLIT_PART(s_aux, '/', 10),
               SPLIT_PART(s_aux, '/', -1),
               SPLIT_PART(s_aux, '/', -2),
               SPLIT_PART(s_aux, '/', -10),
               SPLIT_PART(s_aux, '', 2),
               SPLIT_PART(s_aux, '', -1),
               SPLIT_PART(s_aux, '/', 0)
        FROM w2_core
        ORDER BY id
        """,
    )
    gtz, otz = w2_env["gpu_tz"], w2_env["oracle_tz"]
    _assert_oracle_parity(
        gtz, otz,
        """
        SELECT id,
               REPLACE(s_aux, '/', '::'),
               SPLIT_PART(s_aux, '/', 2),
               SPLIT_PART(s_aux, '/', -1)
        FROM w2_comp
        WHERE id < 50
        ORDER BY id
        """,
    )


# =============================================================================
# 10. REGEXP_MATCHES, REGEXP_FULL_MATCH, REGEXP_EXTRACT (+ Fail-Closed)
# =============================================================================


def test_regexp_matches_full_match_extract_and_fail_closed(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               REGEXP_MATCHES(s_aux, '[a-z]+-[0-9]+'),
               REGEXP_MATCHES(s_aux, 'foo-[0-9]+', 'i'),
               REGEXP_FULL_MATCH(s_aux, '[A-Za-z]+-[0-9]+-[a-z]+'),
               REGEXP_FULL_MATCH(s_aux, '^[a-z]+/[a-z]+/[a-z]+$'),
               REGEXP_EXTRACT(s_aux, '([A-Za-z]+)-([0-9]+)', 1),
               REGEXP_EXTRACT(s_aux, '([A-Za-z]+)-([0-9]+)', 2),
               REGEXP_EXTRACT(s_aux, '(foo|item)-([0-9]+)', 2, 'i'),
               REGEXP_EXTRACT(s_aux, 'no_match_([0-9]+)', 1)
        FROM w2_core
        ORDER BY id
        """,
    )
    gtz, otz = w2_env["gpu_tz"], w2_env["oracle_tz"]
    _assert_oracle_parity(
        gtz, otz,
        """
        SELECT id,
               REGEXP_MATCHES(s_aux, '[a-z]+-[0-9]+', 'i'),
               REGEXP_EXTRACT(s_aux, '([A-Za-z]+)-([0-9]+)', 2)
        FROM w2_comp
        WHERE id < 50
        ORDER BY id
        """,
    )
    # Lookahead '(?=a)' is rejected by DuckDB's own RE2 binder on both CPU and GPU.
    with pytest.raises(duckdb.InvalidInputException):
        o.execute("SELECT REGEXP_MATCHES(s_aux, '(?=a)') FROM w2_core").fetchall()
    with pytest.raises(duckdb.InvalidInputException):
        g.execute("SELECT REGEXP_MATCHES(s_aux, '(?=a)') FROM w2_core").fetchall()

    # RE2-valid patterns/options outside GPU NFA subset must fail closed under require_native=True
    # and fall back cleanly to DuckDB CPU under mode='auto'.
    auto = w2_env["gpu_auto"]
    for unsup_sql in (
        r"SELECT REGEXP_MATCHES(s_aux, '\p{L}+') FROM w2_core ORDER BY id",
        "SELECT REGEXP_MATCHES(s_aux, '^foo-[0-9]+', 'm') FROM w2_core ORDER BY id",
    ):
        with pytest.raises(duckdb.NotImplementedException) as exc_info:
            g.execute(unsup_sql).fetchall()
        assert "NATIVE_PLAN_UNAVAILABLE" in str(exc_info.value) or "UNSUPPORTED_REGEXP" in str(
            exc_info.value
        )
        assert auto.execute(unsup_sql).fetchall() == o.execute(unsup_sql).fetchall()


# =============================================================================
# 11. Generic Multi-Branch VARCHAR CASE WHEN (Flat + Compressed .tzdb)
# =============================================================================


def test_multi_branch_varchar_case_when(w2_env):
    g, o = w2_env["gpu_flat"], w2_env["oracle_flat"]
    _assert_oracle_parity(
        g, o,
        """
        SELECT id,
               CASE
                   WHEN i = 1 THEN s_txt
                   WHEN i = 2 THEN 'branch_two'
                   WHEN i > 100 THEN s_aux
                   WHEN flag IS FALSE THEN 'flag_false'
                   ELSE 'default_other'
               END,
               CASE
                   WHEN i = 1 THEN 'first'
                   WHEN i = 2 THEN s_aux
                   WHEN i = 3 THEN UPPER(s_txt)
               END
        FROM w2_core
        ORDER BY id
        """,
    )
    gtz, otz = w2_env["gpu_tz"], w2_env["oracle_tz"]
    _assert_oracle_parity(
        gtz, otz,
        """
        SELECT id,
               CASE
                   WHEN i = 1 THEN s_txt
                   WHEN i = 2 THEN s_aux
                   WHEN i > 100 THEN 'big_val'
                   ELSE NULL
               END
        FROM w2_comp
        WHERE id < 50
        ORDER BY id
        """,
    )


# =============================================================================
# 12. Inline FSST Composed String Ops & Unicode Case-Conversion Parity
# =============================================================================


def test_fsst_inline_composed_strings_and_unicode_case_agg(w2_env, tmp_path):
    """Verifies inline FSST streaming in extended string ops (REPLACE, SPLIT_PART,
    CONCAT/CONCAT_WS, REGEXP, CASE WHEN) composed with full-Unicode LOWER/UPPER/TRIM
    over an FSST-compressed .tzdb table under tqex_required=true."""
    import duckdb
    import tqex

    ref_path = tmp_path / "fsst_ref.db"
    shell_path = tmp_path / "fsst_comp.db"
    tz_path = tmp_path / "fsst_comp.tzdb"
    setup = duckdb.connect(str(ref_path), config={"threads": "4"})
    setup.execute(
        """
        CREATE TABLE fsst_t AS
        SELECT
            i::BIGINT AS id,
            (i % 7)::INT AS grp,
            CASE (i % 6)
                WHEN 0 THEN 'https://example.org/straße/Path/' || CAST(i % 97 AS VARCHAR)
                WHEN 1 THEN 'http://www.İstanbul.test/alpha/beta/' || CAST(i % 53 AS VARCHAR)
                WHEN 2 THEN '  Привет—Мир/item/' || CAST(i % 41 AS VARCHAR) || '  '
                WHEN 3 THEN 'https://sub.domain.net/foo/bar/baz/' || CAST(i % 29 AS VARCHAR)
                WHEN 4 THEN ''
                ELSE NULL
            END AS url_s,
            CASE (i % 4)
                WHEN 0 THEN 'TAG-αβγ-' || CAST(i % 13 AS VARCHAR)
                WHEN 1 THEN 'ß-suffix'
                WHEN 2 THEN ''
                ELSE NULL
            END AS tag_s
        FROM range(150000) t(i)
        """
    )
    setup.execute("CHECKPOINT")
    setup.close()

    sh = duckdb.connect(str(shell_path), config={"threads": "4"})
    sh.execute("CREATE TABLE fsst_t (id BIGINT, grp INT, url_s VARCHAR, tag_s VARCHAR)")
    sh.execute("CHECKPOINT")
    sh.close()

    writer = tqex.connect(str(ref_path), mode="auto", device=_GPU_DEVICE)
    try:
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'fsst_t', 'SELECT * FROM fsst_t', 'auto')",
            [str(tz_path)],
        ).fetchone()
        assert wrow is not None and wrow[0] == 150000
    finally:
        writer.close()

    gpu = tqex.connect(
        str(shell_path), mode="tqex-gpu", device=_GPU_DEVICE, read_only=True, require_native=True
    )
    ora = duckdb.connect(str(ref_path), read_only=True, config={"threads": "4"})
    try:
        for sql in (
            """
            SELECT LOWER(REPLACE(url_s, 'https://', '')) AS u, COUNT(*) AS c
            FROM fsst_t
            WHERE id >= 10000
            GROUP BY u
            ORDER BY c DESC, u ASC
            LIMIT 15
            """,
            """
            SELECT UPPER(SPLIT_PART(url_s, '/', 3)) AS host_u,
                   LOWER(SPLIT_PART(url_s, '/', -1)) AS tail_l,
                   COUNT(*) AS c
            FROM fsst_t
            WHERE url_s IS NOT NULL
            GROUP BY host_u, tail_l
            ORDER BY c DESC, host_u ASC, tail_l ASC
            LIMIT 15
            """,
            """
            SELECT COUNT(*),
                   MIN(LOWER(TRIM(url_s))),
                   MAX(UPPER(TRIM(url_s))),
                   AVG(STRLEN(REPLACE(url_s, 'http://', 'https://')))
            FROM fsst_t
            WHERE LOWER(REPLACE(url_s, 'www.', '')) LIKE '%istanbul%'
               OR LOWER(TRIM(url_s)) LIKE '%привет%'
            """,
            """
            SELECT grp,
                   COUNT(*) AS c,
                   MIN(LOWER(CONCAT_WS('|', url_s, tag_s))) AS min_cw,
                   MAX(UPPER(CASE WHEN grp < 3 THEN url_s ELSE tag_s END)) AS max_cs
            FROM fsst_t
            GROUP BY grp
            ORDER BY grp
            """,
            """
            SELECT id, LOWER(REGEXP_EXTRACT(url_s, '^https?://([^/]+)', 1)) AS clean_u
            FROM fsst_t
            WHERE url_s IS NOT NULL AND REGEXP_MATCHES(url_s, '^https?://')
            ORDER BY clean_u DESC, id ASC
            LIMIT 10
            """,
        ):
            _assert_oracle_parity(gpu, ora, sql)
    finally:
        gpu.close()
        ora.close()
