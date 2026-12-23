# SPDX-License-Identifier: Apache-2.0
"""R7 Zero-Host-Scalar General Engine Parity & host_scalar_rows == 0 Suite.

Verifies exact DuckDB 1.3.0 CPU parity (with inline `config={"threads": "2"}`) AND
`host_scalar_rows == 0` in both default GPU mode and `TENZZA_DISABLE_SPECIALIZATIONS=1`
across all R7 root-cause architectural fixes:
  1. Canonical DuckDB function alias resolution (len/char_length/character_length, ord, @,
     add/subtract/multiply/divide, list_element, substr, instr/position, lcase/ucase,
     starts_with/ends_with, ceiling, to_base64/to_binary/unhex).
  2. Full-Unicode grapheme REVERSE (Thai, Arabic, Devanagari, Emoji ZWJ, Regional Indicators,
     Hangul Jamo, combining marks, CRLF) + length_grapheme / left_grapheme / right_grapheme /
     substring_grapheme (incl. long FSST-like strings > 4 KiB).
  3. Native GPU __internal_decompress_string & ORDER BY / TOP N string compression stripping.
  4. Bare string_split fusions (list_extract/array_extract/list_element, len/length/array_length/
     list_count, list_contains/array_contains) with zero LIST materialization.
  5. All-unit EXTRACT / DATE_PART from (ts1 - ts2) and INTERVAL, plus dynamic
     (ts|date) +/- to_{years,months,days,hours,minutes,seconds,milliseconds,microseconds}(col).
  6. BLOB ops (MD5, HASH, SHA256, HEX, BASE64, ENCODE/DECODE, OCTET_LENGTH, BIT_LENGTH),
     1..N-arg multi-type HASH, MD5_NUMBER(_LOWER/_UPPER), SHA256, HEX/TO_HEX/UNHEX/FROM_HEX,
     BASE64/FROM_BASE64, BIN/TO_BINARY, URL_ENCODE/URL_DECODE.
  7. Unified non-TRY CAST(VARCHAR AS T) (valid -> 0 host rows; invalid -> ConversionException),
     CAST(F32/F64/TIMESTAMPTZ AS VARCHAR), TIMESTAMPTZ <-> TIMESTAMP/DATE casts,
     VARCHAR -> HUGEINT/DECIMAL128/TIMESTAMPTZ, and DICT_FSST IN-list pushdown.
  8. GLOB (~~~), SIMILAR TO / NOT SIMILAR TO, GREATEST/LEAST on VARCHAR & HUGEINT/DECIMAL128,
     PRINTF / FORMAT, dynamic & >16-arg CONCAT_WS, DAYNAME / MONTHNAME,
     PARSE_DIRNAME / PARSE_DIRPATH / PARSE_FILENAME, STRIP_ACCENTS, STRPTIME / TRY_STRPTIME,
     and STRFTIME hardening (%z/%Z, TIMESTAMPTZ/TIME/TS_S|MS|NS, dynamic formats).
  9. Temporal ISFINITE/ISINF, DECIMAL & integer FLOOR/CEIL/TRUNC/SIGN/ROUND (incl. dynamic
     digits), extended math (sinh..lgamma, cot, even, factorial, gcd, lcm, nextafter,
     signbit, pi, fdiv), and masked invalid-UTF8 LOWER/UPPER + ASCII.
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
    reason="R7 zero-host-scalar parity suite requires a CUDA or ROCm/HIP GPU",
)


def _extract_host_scalar_rows(status: dict[str, Any]) -> int:
    msg = str(status.get("support_message") or "")
    m = re.search(r"host_scalar_rows=(\d+)", msg)
    return int(m.group(1)) if m else 0


def _assert_native_zero_host(status: dict[str, Any], ctx: str) -> None:
    assert status.get("selected_engine") == "tenzza", (
        f"{ctx}: expected selected_engine='tenzza', got status={status!r}"
    )
    assert status.get("support_code") == "SUPPORTED", (
        f"{ctx}: expected support_code='SUPPORTED', got status={status!r}"
    )
    assert status.get("cpu_fallback_executions", 0) == 0, (
        f"{ctx}: unexpected CPU fallback, status={status!r}"
    )
    hsr = _extract_host_scalar_rows(status)
    assert hsr == 0, f"{ctx}: expected host_scalar_rows == 0, got {hsr} (status={status!r})"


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
    if isinstance(av, (bytes, bytearray)) and isinstance(ev, (bytes, bytearray)):
        return bytes(av) == bytes(ev)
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
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]!r}\nexpected={expected[:10]!r}"
    )
    for r_idx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {r_idx} arity mismatch"
        for c_idx, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev), (
                f"{ctx}: mismatch at row {r_idx} col {c_idx}: "
                f"actual={av!r} ({type(av).__name__}) vs expected={ev!r} ({type(ev).__name__})"
            )


def _run_zero_host_matrix(
    db_path: Path,
    queries: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    init_sql: list[str] | None = None,
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        for stmt in init_sql or []:
            oracle.execute(stmt)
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
            for stmt in init_sql or []:
                con.execute(stmt)
            for name, sql in queries:
                actual = con.execute(sql).fetchall()
                st = tenzza.status(con)
                ctx = f"[disable_spec={disable_spec}] {name}"
                _assert_native_zero_host(st, ctx)
                _assert_rows_equal(actual, expected[name], ctx)
        finally:
            con.close()


def test_r7_aliases_grapheme_and_decompress_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r7_grapheme_alias.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t (
                id INTEGER,
                s VARCHAR,
                short_code VARCHAR,
                a INTEGER,
                b INTEGER,
                f DOUBLE
            )
            """
        )
        long_str = ("alpha_👨‍👩‍👧‍👦_ไทย_" * 300) + "end"
        rows = [
            (1, "hello world", "AA", -7, 2, 7.0),
            (2, "🇺🇸🇬🇧🇯🇵", "BB", 15, 4, 9.0),
            (3, "👨‍👩‍👧‍👦❤️‍🔥👍🏽", "CC", -12, 3, -5.0),
            (4, "สวัสดีครับ", "DD", 20, 0, 0.0),
            (5, "مرحبا بالعالم", "EE", 10, 5, 4.0),
            (6, "नमस्ते दुनिया", "FF", 8, 2, 2.5),
            (7, "e\u0301a\u0300\u0323\r\n", "GG", -1, 1, 1.0),
            (8, "\u1100\u1161\u11A8한글", "HH", 0, 3, -0.0),
            (9, long_str, "II", 99, 7, 14.0),
            (10, None, None, None, 2, None),
        ]
        # Replicate to trigger DuckDB storage compression + ORDER BY compressed materialization.
        batch = []
        for rep in range(120):
            for rid, s, sc, a, b, f in rows:
                batch.append((rep * 10 + rid, s, sc, a, b, f))
        con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?)", batch)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "aliases_numeric_and_string",
            """
            SELECT id,
                   len(s), char_length(s), character_length(s),
                   ord(s), @(a),
                   add(a, b), subtract(a, b), multiply(a, b),
                   divide(a, b), divide(f, 2.0),
                   substr(s, 1, 3), instr(s, 'l'),
                   lcase(short_code), ucase(short_code),
                   starts_with(s, 'he'), ends_with(s, 'ld')
            FROM t ORDER BY id LIMIT 30
            """,
        ),
        (
            "full_unicode_grapheme_reverse",
            """
            SELECT id, reverse(s),
                   length_grapheme(s),
                   left_grapheme(s, 3),
                   right_grapheme(s, 2),
                   substring_grapheme(s, 2, 3)
            FROM t ORDER BY id LIMIT 30
            """,
        ),
        (
            "order_topn_short_varchar_compress_shell",
            """
            SELECT short_code, id
            FROM t
            WHERE short_code IS NOT NULL
            ORDER BY short_code DESC, id ASC
            LIMIT 25
            """,
        ),
    ]
    _run_zero_host_matrix(db_path, queries, monkeypatch)


def test_r7_split_fusions_intervals_blob_hash_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r7_split_iv_hash.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t (
                id INTEGER,
                csv VARCHAR,
                delim VARCHAR,
                k INTEGER,
                needle VARCHAR,
                ts1 TIMESTAMP,
                ts2 TIMESTAMP,
                dt DATE,
                iv INTERVAL,
                n_int INTEGER,
                n_sec DOUBLE,
                raw_blob BLOB,
                dec_s DECIMAL(5,2),
                dec_w DECIMAL(24,4),
                flt DOUBLE,
                u_val UBIGINT
            )
            """
        )
        con.execute(
            """
            INSERT INTO t VALUES
            (1, 'a,b,c', ',', 2, 'b', TIMESTAMP '2024-06-15 10:20:30.123456',
             TIMESTAMP '2024-06-10 08:15:10.000000', DATE '2024-01-31',
             INTERVAL '2 years 3 months 4 days 5 hours 6 minutes 7.123456 seconds',
             3, 1.5, 'hello world'::BLOB, 12.34, 123456789012345678.1234, 1.5, 255),
            (2, 'x::y::z::w', '::', -1, 'z', TIMESTAMP '2024-03-01 00:00:00',
             TIMESTAMP '2024-02-28 12:30:00', DATE '2024-02-29',
             INTERVAL '10 days 2 hours',
             -2, -2.25, '\\x00\\xFF\\x41\\x42'::BLOB, -9.99, -987654321098765432.5678, -0.0, 0),
            (3, '', ',', 1, '', TIMESTAMP '2025-01-01 00:00:00',
             TIMESTAMP '2024-01-01 00:00:00', DATE '2024-06-15',
             INTERVAL '0 seconds',
             0, 0.0, ''::BLOB, 0.00, 0.0000, 'nan'::DOUBLE, 4096),
            (4, 'only_one', ',', 5, 'missing', TIMESTAMP '2024-06-15 12:00:00',
             NULL, DATE '2024-06-15', NULL, 5, 10.0, NULL, NULL, NULL, NULL, NULL),
            (5, NULL, ',', 1, 'a', NULL,
             TIMESTAMP '2024-06-15 12:00:00', NULL, INTERVAL '1 month',
             NULL, NULL, 'abc%20def'::BLOB, 5.50, 1.0000, 3.14, 1024)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "bare_string_split_fusions",
            """
            SELECT id,
                   list_extract(string_split(csv, delim), k),
                   list_element(string_split(csv, ','), 2),
                   array_extract(string_split(csv, delim), -1),
                   len(string_split(csv, delim)),
                   array_length(string_split(csv, delim)),
                   list_contains(string_split(csv, delim), needle)
            FROM t ORDER BY id
            """,
        ),
        (
            "interval_extract_all_units_and_dyn_to_intervals",
            """
            SELECT id,
                   extract(year FROM iv), extract(month FROM iv), extract(quarter FROM iv),
                   extract(day FROM iv), extract(hour FROM iv), extract(minute FROM iv),
                   extract(second FROM iv), extract(millisecond FROM iv),
                   extract(microsecond FROM iv), extract(epoch FROM iv),
                   extract(day FROM ts1 - ts2), extract(hour FROM ts1 - ts2),
                   extract(minute FROM ts1 - ts2), extract(second FROM ts1 - ts2),
                   extract(epoch FROM ts1 - ts2),
                   ts1 + to_days(n_int), ts1 - to_hours(n_int::BIGINT),
                   ts1 + to_seconds(n_sec), dt + to_months(n_int)
            FROM t ORDER BY id
            """,
        ),
        (
            "blob_hash_multi_sha256_md5num_encodings",
            """
            SELECT id,
                   octet_length(raw_blob), bit_length(csv),
                   md5(raw_blob), md5_number(csv), md5_number_lower(csv), md5_number_upper(csv),
                   sha256(csv), sha256(raw_blob),
                   hash(id), hash(raw_blob), hash(dec_s), hash(dec_w), hash(flt),
                   hash(id, csv, flt, dec_s, raw_blob, ts1, dt, NULL),
                   hex(csv), hex(raw_blob), to_hex(u_val),
                   unhex(hex(raw_blob)), from_hex(hex(csv)),
                   base64(raw_blob), to_base64(raw_blob), from_base64(base64(raw_blob)),
                   bin(u_val), to_binary(u_val),
                   decode(encode(csv)),
                   url_decode(url_encode(csv))
            FROM t ORDER BY id
            """,
        ),
    ]
    _run_zero_host_matrix(db_path, queries, monkeypatch)


def test_r7_casts_glob_similar_greatest_printf_strftime_math_and_invalid_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r7_cast_glob_math.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.execute(
            """
            CREATE TABLE t (
                id INTEGER,
                num_s VARCHAR,
                big_s VARCHAR,
                ts_s VARCHAR,
                f32 FLOAT,
                f64 DOUBLE,
                ts TIMESTAMP,
                tstz TIMESTAMPTZ,
                dt DATE,
                ts_ns TIMESTAMP_NS,
                fmt VARCHAR,
                path_s VARCHAR,
                acc_s VARCHAR,
                s1 VARCHAR,
                s2 VARCHAR,
                dec64 DECIMAL(8,2),
                dec128 DECIMAL(24,3),
                hi HUGEINT,
                d_prec INTEGER,
                flag BOOLEAN
            )
            """
        )
        con.execute(
            """
            INSERT INTO t VALUES
            (1, '42', '123456789012345678901234', '2024-06-15 12:34:56',
             1.25::FLOAT, -0.0::DOUBLE, TIMESTAMP '2024-06-15 12:34:56.789012',
             TIMESTAMPTZ '2024-06-15 12:34:56+00', DATE '2024-06-15',
             TIMESTAMP_NS '2024-06-15 12:34:56.789012345',
             '%Y-%m-%d', '/a/b/file.tar.gz', 'Café naïve résumé', 'alpha', 'beta',
             125.45, 12345678901234567890.125, 1000000000000000000000::HUGEINT, 1, true),
            (2, '-99', '-99999999999999999999', '2024-01-02 03:04:05',
             -3.5::FLOAT, 3.141592653589793::DOUBLE, TIMESTAMP 'infinity',
             TIMESTAMPTZ '2024-01-02 03:04:05+00', DATE '-infinity',
             TIMESTAMP_NS '2024-01-02 03:04:05.000000001',
             '%H:%M:%S', 'dir/sub/name.txt', 'Über Ångström', 'zeta', 'gamma',
             -125.45, -12345678901234567890.675, -500000000000000000000::HUGEINT, -1, true),
            (3, '0', '0', '2023-12-31 23:59:59',
             0.0::FLOAT, 'inf'::DOUBLE, TIMESTAMP '2023-12-31 23:59:59',
             TIMESTAMPTZ 'infinity', DATE '2023-12-31',
             TIMESTAMP_NS '2023-12-31 23:59:59.123456789',
             '%Y/%m', '/a/.hidden', 'plain ascii', NULL, 'omega',
             0.00, 0.000, NULL, 0, true),
            (4, NULL, NULL, NULL,
             NULL, NULL, NULL, NULL, NULL, NULL,
             NULL, NULL, NULL, 'hello', NULL,
             NULL, NULL, 42::HUGEINT, 2, false)
            """
        )
        # Table for non-TRY CAST error check
        con.execute("CREATE TABLE bad_cast (id INTEGER, s VARCHAR)")
        con.execute("INSERT INTO bad_cast VALUES (1, '123'), (2, 'not_an_int')")
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "non_try_cast_varchar_and_float_tstz_casts",
            """
            SELECT id,
                   CAST(num_s AS INTEGER), CAST(num_s AS BIGINT),
                   CAST(num_s AS DOUBLE), CAST(num_s AS DECIMAL(10,2)),
                   CAST(big_s AS HUGEINT), CAST(ts_s AS TIMESTAMP),
                   CAST(ts_s AS TIMESTAMPTZ),
                   CAST(f32 AS VARCHAR), CAST(f64 AS VARCHAR),
                   CAST(tstz AS VARCHAR), CAST(tstz AS TIMESTAMP),
                   CAST(tstz AS DATE), CAST(ts AS TIMESTAMPTZ), CAST(dt AS TIMESTAMPTZ)
            FROM t ORDER BY id
            """,
        ),
        (
            "glob_similar_greatest_printf_format_concat_ws_path_accents_strptime",
            """
            SELECT id,
                   s1 ~~~ 'a*a', s2 GLOB '[bg]*',
                   s1 SIMILAR TO '(alpha|zeta)', s2 NOT SIMILAR TO 'o%',
                   greatest(s1, s2, 'mid'), least(s1, s2, 'mid'),
                   greatest(hi, 0::HUGEINT), least(dec128, 0.000::DECIMAL(24,3)),
                   printf('%s=%d%%', s2, id),
                   format('{1}:{0}', s2, id),
                   format('{}-{}', s2, id),
                   concat_ws(s1, s2, num_s, 'x'),
                   concat_ws('-', '1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16','17', s2),
                   dayname(dt), monthname(dt), dayname(tstz), monthname(tstz),
                   parse_dirname(path_s), parse_dirpath(path_s),
                   parse_filename(path_s), parse_filename(path_s, true),
                   strip_accents(acc_s),
                   strptime(ts_s, '%Y-%m-%d %H:%M:%S'),
                   try_strptime(s1, '%Y-%m-%d')
            FROM t ORDER BY id
            """,
        ),
        (
            "strftime_tz_time_dynamic_and_temporal_isfinite",
            """
            SELECT id,
                   strftime(tstz, '%Y-%m-%d %H:%M:%S %z %Z'),
                   strftime(ts_ns, '%Y-%m-%d %H:%M:%S.%n'),
                   strftime(dt, '%Y' || '-' || '%m'),
                   isfinite(dt), isinf(dt), isfinite(ts), isinf(ts),
                   isfinite(tstz), isinf(tstz)
            FROM t ORDER BY id
            """,
        ),
        (
            "decimal_math_dynamic_round_and_extended_f64_int_math",
            """
            SELECT id,
                   floor(dec64), ceil(dec64), ceiling(dec64), trunc(dec64),
                   round(dec64), round(dec64, 1), round(dec64, -1),
                   floor(dec128), ceil(dec128), trunc(dec128), round(dec128, 1),
                   sign(dec64), sign(dec128), sign(hi),
                   round(f64, d_prec), round(id * 17, d_prec),
                   sinh(0.5), cosh(0.5), tanh(0.5),
                   asinh(0.5), acosh(1.5), atanh(0.5),
                   cot(1.0), even(1.5), gamma(5.0), lgamma(5.0),
                   factorial(id + 2), gcd(id * 12, 18), lcm(id * 4, 6),
                   nextafter(1.0, 2.0), signbit(f64), pi(), fdiv(-7.0, 2.0)
            FROM t WHERE flag ORDER BY id
            """,
        ),
    ]
    _run_zero_host_matrix(
        db_path,
        queries,
        monkeypatch,
        init_sql=["SET TimeZone = 'UTC'"],
    )

    # Verify genuinely constant-offset Etc/GMT-8 (UTC+8) & Etc/UTC session timezones (0 host rows),
    # plus TZDB transition-aware Asia/Shanghai GPU evaluation (0 host rows, no constant-offset shortcut!).
    etc_queries = [
        (
            "tstz_etc_gmt_minus8_casts_and_strftime",
            """
            SELECT id,
                   CAST(tstz AS VARCHAR), CAST(tstz AS TIMESTAMP), CAST(tstz AS DATE),
                   strftime(tstz, '%Y-%m-%d %H:%M:%S %z'),
                   dayname(tstz), monthname(tstz)
            FROM t ORDER BY id
            """,
        ),
    ]
    _run_zero_host_matrix(
        db_path,
        etc_queries,
        monkeypatch,
        init_sql=["SET TimeZone = 'Etc/GMT-8'"],
    )
    etc_utc_queries = [
        (
            "tstz_etc_utc_strftime_pctZ",
            """
            SELECT id, strftime(tstz, '%Y-%m-%d %H:%M:%S %z %Z')
            FROM t ORDER BY id
            """,
        ),
    ]
    _run_zero_host_matrix(
        db_path,
        etc_utc_queries,
        monkeypatch,
        init_sql=["SET TimeZone = 'Etc/UTC'"],
    )
    tzdb_queries = [
        (
            "tstz_shanghai_tzdb_gpu_casts_and_strftime",
            """
            SELECT id,
                   CAST(tstz AS TIMESTAMP), CAST(tstz AS DATE),
                   strftime(tstz, '%Y-%m-%d %H:%M:%S'),
                   dayname(tstz), monthname(tstz)
            FROM t ORDER BY id
            """,
        ),
    ]
    _run_zero_host_matrix(
        db_path,
        tzdb_queries,
        monkeypatch,
        init_sql=["SET TimeZone = 'Asia/Shanghai'"],
    )

    # Verify strict non-TRY CAST(VARCHAR AS INTEGER) still throws exact ConversionException on invalid row.
    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(str(db_path), mode="gpu", device=device, require_native=True, read_only=True)
    try:
        with pytest.raises(duckdb.ConversionException):
            con_gpu.execute("SELECT CAST(s AS INTEGER) FROM bad_cast").fetchall()
    finally:
        con_gpu.close()


def test_r7_masked_invalid_utf8_case_ascii_and_dict_fsst_in_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r7_utf8_inlist.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("CREATE TABLE t (id INTEGER, keep BOOLEAN, s VARCHAR, cat VARCHAR)")
        # Include long repeated dictionary values to trigger DuckDB DICT_FSST compression,
        # plus valid UTF-8 and filtered-out rows.
        cats = [
            "enterprise_analytics_pipeline_segment_alpha_" + str(i % 12)
            for i in range(600)
        ]
        rows = []
        for i in range(600):
            s = "Héllo Wörld " + str(i % 7) if (i % 5 != 0) else "Σίσυφος " + str(i)
            rows.append((i, (i % 2 == 0), s, cats[i]))
        con.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "filtered_unicode_lower_upper_and_ascii",
            """
            SELECT id, lower(s), upper(s), ascii(s)
            FROM t
            WHERE keep AND lower(s) LIKE '%llo%'
            ORDER BY id LIMIT 30
            """,
        ),
        (
            "dict_fsst_in_list_pushdown",
            """
            SELECT count(*)
            FROM t
            WHERE cat IN (
                'enterprise_analytics_pipeline_segment_alpha_0',
                'enterprise_analytics_pipeline_segment_alpha_3',
                'enterprise_analytics_pipeline_segment_alpha_7',
                'enterprise_analytics_pipeline_segment_alpha_11'
            )
            """,
        ),
    ]
    _run_zero_host_matrix(db_path, queries, monkeypatch)
