# SPDX-License-Identifier: Apache-2.0
"""R8 D2 Correctness Fixes & Zero-Host-Scalar Parity Suite.

Verifies exact DuckDB 1.3.0 CPU parity (inline `config={"threads": "2"}`) AND
`host_scalar_rows == 0` in both default GPU mode and `TENZZA_DISABLE_SPECIALIZATIONS=1`:

Part 1 — D2 & 1F Correctness Fixes:
  1. PARSE_DIRNAME / PARSE_DIRPATH / PARSE_FILENAME default separator ('both_slash'
     even on Linux) + explicit 'system'/'forward_slash'/'backslash'/NULL + trim_ext.
  2. URL_DECODE literal '%' passthrough for incomplete/non-hex sequences + decoded
     UTF-8 validation throwing exact InvalidInputException ("decoded value is invalid UTF8")
     and DECODE(BLOB) throwing ConversionException on invalid UTF-8.
  3. FORMAT('{}', DECIMAL) exact DuckDB 1.3.0 parity across all DECIMAL widths & scales.
  4. TRY_STRPTIME / STRPTIME special values ('infinity', '-infinity', 'epoch') and
     %a/%A/%w/%u/%T/%c/%x/%X specifiers.
  5. MD5_NUMBER_LOWER(x) + MD5_NUMBER_UPPER(x) in the same SELECT/WHERE/GROUP BY/ORDER BY
     (CSE BIT wrapper inlining; no NotImplementedException: BIT).

Part 2 — Smoking Guns #1-#3 & Tier-1/Tier-2 Zero-Host-Scalar Closures:
  1. Smoking Gun #1: TRY_CAST / CAST on FSST >192B columns retries flat seamlessly (0 host rows).
  2. Smoking Gun #2: Non-ASCII ILIKE & dynamic ILIKE on >4KB FSST columns (0 host rows).
  3. Smoking Gun #3: CSE-hoisted string_split / regexp_split_to_array / string_split_regex /
     regexp_extract_all / parse_path under GROUP BY / WHERE / ORDER BY / SELECT (0 host rows).
  4. Bracket string slicing (array_slice/list_slice) & indexing (array_extract/list_extract)
     on VARCHAR (UTF-8 codepoints, negative indices, open/NULL bounds).
  5. array_has, list_position/array_position/list_indexof/array_indexof, list_first, list_last
     over string_split; len/[idx]/list_first/list_last over regexp_extract_all,
     string_split_regex/regexp_split_to_array, and parse_path; regexp_escape; UTF-8 Cyrillic
     character classes in GPU regex.
  6. Full printf & format specifiers (width, zero-pad, align, sign, #, %f/%e/%g/%x/%X/%o,
     {:b}), to_base, sha1, unbin/from_binary, hamming/mismatches, jaccard, jaro_similarity,
     jaro_winkler_similarity.
  7. Aliases (!__postfix, greatest_common_divisor, least_common_multiple, array_has, ^@),
     age, make_time, make_timestamp_ns, make_timestamptz, standalone TIMESTAMP diffs &
     DATE/TS +/- to_* interval, EXTRACT/DATE_PART & DATE_DIFF/DATE_SUB on TIME/TSTZ/TS_S|MS|NS,
     extended GPU casts (INTERVAL->VARCHAR, VARCHAR->TIME/UUID/BLOB/UHUGEINT/TS_S|MS|NS,
     UHUGEINT<->numeric), masked CastColumnOnGpu fallback, DECIMAL %, DECIMAL(w<=9) binary
     arithmetic, and HUGEINT // & %.

Calibration Sentinel:
  - Explicitly verifies `levenshtein` remains CPU-only (`host_scalar_rows > 0` or CPU fallback).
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
import uuid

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
    reason="R8 D2 & zero-host-scalar suite requires a CUDA or ROCm/HIP GPU",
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
    if isinstance(av, uuid.UUID) and isinstance(ev, uuid.UUID):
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


# ---------------------------------------------------------------------------
# PART 1: All 5 D2 & 1F Correctness Fixes
# ---------------------------------------------------------------------------


def test_r8_part1_five_d2_correctness_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_part1_d2.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE paths (id INTEGER, p VARCHAR);
            INSERT INTO paths VALUES
                (1, 'a\\b\\c'),
                (2, 'a/b\\c'),
                (3, 'a\\b/c'),
                (4, '///'),
                (5, '\\\\\\'),
                (6, '/a'),
                (7, '\\a'),
                (8, 'C:\\dir\\sub\\archive.tar.gz'),
                (9, '.hidden'),
                (10, 'dir/.hidden'),
                (11, ''),
                (12, NULL);

            CREATE TABLE urls (id INTEGER, u VARCHAR);
            INSERT INTO urls VALUES
                (1, '100%'),
                (2, '%2'),
                (3, '%ZZ'),
                (4, 'hello%20world+100%25%'),
                (5, '%D0%9C%D0%BE%D1%81%D0%BA%D0%B2%D0%B0'),
                (6, '%2Fapi%3Fk%3Dv%26x%3D1'),
                (7, NULL);

            CREATE TABLE bad_utf8 (id INTEGER, u VARCHAR, b BLOB);
            INSERT INTO bad_utf8 VALUES
                (1, 'ok%20value', '\\x61\\x62'::BLOB),
                (2, '%FF', '\\xFF'::BLOB);

            CREATE TABLE decs (
                id INTEGER,
                d18 DECIMAL(18, 4),
                d10 DECIMAL(10, 2),
                d38 DECIMAL(38, 2)
            );
            """
        )
        dec_rows = [
            (0, Decimal("-0.4589"), Decimal("12.30"), Decimal("12345678901234567890.12")),
            (1, Decimal("0.0000"), Decimal("0.00"), Decimal("-0.01")),
            (2, Decimal("12345.6789"), Decimal("-99.95"), Decimal("9999999999999999999999999.99")),
            (3, None, None, None),
        ]
        for i in range(4, 204):
            val4 = Decimal(f"{(i - 103) * 137 - 4589}") / Decimal(10000)
            val2 = Decimal(f"{(i - 50) * 19}") / Decimal(100)
            val38 = Decimal(f"{(i - 100) * 123456789012345}") / Decimal(100)
            dec_rows.append((i, val4, val2, val38))
        con.executemany("INSERT INTO decs VALUES (?, ?, ?, ?)", dec_rows)

        con.execute(
            """
            CREATE TABLE strp (id INTEGER, s VARCHAR, d_full VARCHAR, d_iso VARCHAR);
            INSERT INTO strp VALUES
                (1, 'infinity', 'Mon, 2024-06-17 14:25:36', '2024-06-17 14:25:36'),
                (2, '-infinity', 'Tuesday, 2024-06-18 09:05:01', '2024-06-18 09:05:01'),
                (3, '  INFINITY ', 'Wed 3 2024-06-19 23:59:59', '2024-06-19 23:59:59'),
                (4, 'epoch', 'Thu 4 2024-06-20 00:00:00', '2024-06-20 00:00:00'),
                (5, '2024-07-04', 'Fri 5 2024-06-21 12:34:56', '2024-06-21 12:34:56'),
                (6, 'not-a-date', 'Sun 0 2024-06-23 01:02:03', '2024-06-23 01:02:03'),
                (7, NULL, NULL, NULL);

            CREATE TABLE hashes (id INTEGER, k VARCHAR, grp INTEGER);
            INSERT INTO hashes VALUES
                (1, 'alpha', 1),
                (2, 'beta', 1),
                (3, 'gamma', 2),
                (4, 'alpha', 2),
                (5, '', 1),
                (6, NULL, 2);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "parse_path_default_both_slash_and_explicit_seps",
            """
            SELECT id,
                   parse_dirname(p),
                   parse_dirpath(p),
                   parse_filename(p),
                   parse_filename(p, true),
                   parse_dirname(p, 'system'),
                   parse_dirpath(p, 'forward_slash'),
                   parse_dirname(p, 'backslash'),
                   parse_dirpath(p, 'backslash'),
                   parse_filename(p, false, 'backslash'),
                   parse_dirname(p, 'both_slash'),
                   parse_dirname(p, NULL)
            FROM paths ORDER BY id
            """,
        ),
        (
            "url_decode_literal_percent_passthrough",
            """
            SELECT id, url_decode(u) FROM urls ORDER BY id
            """,
        ),
        (
            "format_decimal_exact_parity",
            """
            SELECT id,
                   format('{}', d18),
                   format('{}', d10),
                   format('{}', d38),
                   format('v={}|{}', d18, d10)
            FROM decs ORDER BY id
            """,
        ),
        (
            "strptime_and_try_strptime_specials_and_extra_specs",
            """
            SELECT id,
                   try_strptime(s, '%Y-%m-%d'),
                   CASE WHEN id <= 5 THEN strptime(s, '%Y-%m-%d') ELSE NULL END,
                   strptime(d_iso, '%x %T'),
                   strptime(d_iso, '%x %X'),
                   strptime(d_iso, '%c'),
                   try_strptime(d_full, '%a, %Y-%m-%d %T'),
                   try_strptime(d_full, '%A, %Y-%m-%d %H:%M:%S'),
                   try_strptime(d_full, '%a %u %Y-%m-%d %T'),
                   try_strptime(d_full, '%a %w %Y-%m-%d %T')
            FROM strp ORDER BY id
            """,
        ),
        (
            "md5_number_lower_and_upper_same_query_select_filter_agg",
            """
            SELECT id,
                   md5_number_lower(k),
                   md5_number_upper(k),
                   md5_number(k)
            FROM hashes
            WHERE k IS NULL OR md5_number_lower(k) != md5_number_upper(k)
            ORDER BY id
            """,
        ),
        (
            "md5_number_lower_and_upper_group_by",
            """
            SELECT grp,
                   count(*),
                   min(md5_number_lower(k)),
                   max(md5_number_upper(k))
            FROM hashes
            GROUP BY grp
            ORDER BY grp
            """,
        ),
    ]
    _run_zero_host_matrix(db_path, queries, monkeypatch, init_sql=["SET TimeZone = 'UTC'"])

    # Verify error semantics for invalid UTF-8 in URL_DECODE and DECODE(BLOB).
    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True
    )
    try:
        with pytest.raises(duckdb.InvalidInputException, match="invalid UTF8"):
            con_gpu.execute("SELECT url_decode(u) FROM bad_utf8").fetchall()
        with pytest.raises(duckdb.ConversionException):
            con_gpu.execute("SELECT decode(b) FROM bad_utf8").fetchall()
        # Masked-out invalid row must succeed cleanly with 0 host rows!
        res = con_gpu.execute("SELECT id, url_decode(u) FROM bad_utf8 WHERE id = 1").fetchall()
        _assert_native_zero_host(tenzza.status(con_gpu), "url_decode_masked_valid")
        assert res == [(1, "ok value")]
    finally:
        con_gpu.close()


# ---------------------------------------------------------------------------
# PART 2: Smoking Guns #1-#3 (FSST >192B TRY_CAST, >4KB Non-ASCII/Dynamic ILIKE, CSE Split)
# ---------------------------------------------------------------------------


def test_r8_smoking_guns_fsst_try_cast_ilike_and_cse_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_smoking_guns.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE sg (
                id INTEGER,
                long_s VARCHAR,
                valid_long_num VARCHAR,
                big_utf8 VARCHAR,
                needle VARCHAR,
                path_col VARCHAR,
                csv_col VARCHAR
            )
            """
        )
        # >2,500 rows with repetitive long strings (>300B and >5KB) trigger DuckDB FSST compression.
        con.execute(
            """
            INSERT INTO sg
            SELECT
                i::INTEGER AS id,
                CASE
                    WHEN i % 10 = 0 THEN CAST(100000 + i AS VARCHAR)
                    WHEN i % 10 = 1 THEN '2024-0' || CAST((i % 9) + 1 AS VARCHAR) || '-15'
                    WHEN i % 10 = 2 THEN CAST((i % 50) + 0.25 AS VARCHAR)
                    ELSE repeat('https://example.org/analytics/event/segment/payload/param=value&key=', 5)
                         || CAST(i AS VARCHAR) || '_tail_not_numeric'
                END AS long_s,
                repeat(' ', 220) || CAST(i * 7 - 500 AS VARCHAR) AS valid_long_num,
                CASE
                    WHEN i % 5 = 0 THEN repeat('новостной_поток_данных_сегмент_альфа_бета_', 70)
                                        || 'Москва_город_' || CAST(i AS VARCHAR)
                    WHEN i % 5 = 1 THEN repeat('distributed_query_engine_storage_segment_chunk_', 110)
                                        || 'München_Ümlaut_' || CAST(i AS VARCHAR)
                    ELSE repeat('distributed_query_engine_storage_segment_chunk_', 110)
                         || 'plain_token_' || CAST(i % 17 AS VARCHAR)
                END AS big_utf8,
                CASE
                    WHEN i % 5 = 0 THEN 'москва'
                    WHEN i % 5 = 1 THEN 'münchen'
                    ELSE 'token_' || CAST(i % 17 AS VARCHAR)
                END AS needle,
                '/org/team_' || CAST(i % 7 AS VARCHAR) || '/proj_' || CAST(i % 11 AS VARCHAR)
                    || '/item_' || CAST(i % 13 AS VARCHAR) || '.json' AS path_col,
                'k' || CAST(i % 5 AS VARCHAR) || ':v' || CAST(i % 7 AS VARCHAR)
                    || ':tag' || CAST(i % 3 AS VARCHAR) || ':end' AS csv_col
            FROM range(2500) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "sg1_try_cast_and_cast_on_fsst_over_192b",
            """
            SELECT count(*),
                   count(TRY_CAST(long_s AS BIGINT)),
                   sum(TRY_CAST(long_s AS BIGINT)),
                   count(TRY_CAST(long_s AS DOUBLE)),
                   count(TRY_CAST(long_s AS DATE)),
                   sum(CAST(valid_long_num AS BIGINT))
            FROM sg
            """,
        ),
        (
            "sg2_non_ascii_and_dynamic_ilike_over_4kb_fsst",
            """
            SELECT count(*) FILTER (WHERE big_utf8 ILIKE '%Москва%'),
                   count(*) FILTER (WHERE big_utf8 ILIKE '%ümlaut%'),
                   count(*) FILTER (WHERE big_utf8 ILIKE '%' || needle || '%')
            FROM sg
            """,
        ),
        (
            "sg3_cse_string_split_under_group_by_and_where",
            """
            SELECT string_split(csv_col, ':')[1] AS head_tok,
                   count(*) AS cnt,
                   sum(len(string_split(csv_col, ':'))) AS total_parts,
                   sum(CASE WHEN array_has(string_split(csv_col, ':'), 'tag1') THEN 1 ELSE 0 END) AS has_t1,
                   min(list_last(string_split(csv_col, ':'))) AS last_tok
            FROM sg
            WHERE len(string_split(csv_col, ':')) >= 3
              AND string_split(csv_col, ':')[2] IS NOT NULL
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        (
            "sg3_cse_regex_split_extract_all_and_parse_path_under_group_by",
            """
            SELECT parse_path(path_col)[2] AS root_dir,
                   count(*) AS cnt,
                   sum(len(parse_path(path_col))) AS path_depth,
                   sum(len(regexp_extract_all(path_col, '[0-9]+'))) AS num_digits,
                   min(regexp_split_to_array(csv_col, ':')[1]) AS rsplit_first,
                   max(list_last(regexp_extract_all(path_col, '[a-z]+'))) AS last_word
            FROM sg
            WHERE len(parse_path(path_col)) >= 4
            GROUP BY 1
            ORDER BY 1
            """,
        ),
    ]
    _run_zero_host_matrix(db_path, queries, monkeypatch)


# ---------------------------------------------------------------------------
# PART 2 (Tier 1): Bracket String Slicing/Indexing, Split/Regex/Path Fusions, Unicode Regex
# ---------------------------------------------------------------------------


def test_r8_tier1_slicing_list_fusions_and_unicode_regex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_tier1_str_regex.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t (
                id INTEGER,
                s VARCHAR,
                p VARCHAR,
                bi INTEGER,
                ei INTEGER,
                idx INTEGER
            );
            INSERT INTO t VALUES
                (1, 'abcdefghij', 'a/b/c/d', 2, 6, 2),
                (2, 'Привет, Мир!', '/usr/local/bin/app', 1, 6, -1),
                (3, 'Москва-2025-Питер', 'C:\\work\\proj\\main.cpp', -5, -1, 3),
                (4, 'hello.world*(test)+[1]', 'one,two,three,four', 0, 4, 1),
                (5, 'αβγδεζηθ', 'x--y--z', 3, 20, 0),
                (6, '', '', 1, 5, 1),
                (7, NULL, NULL, NULL, NULL, NULL);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "varchar_bracket_slice_and_extract",
            """
            SELECT id,
                   s[1:5],
                   s[-4:],
                   s[:3],
                   s[:],
                   s[0:3],
                   s[bi:ei],
                   list_slice(s, 2, -2),
                   s[1],
                   s[-1],
                   s[0],
                   s[99],
                   s[idx],
                   list_extract(s, 2)
            FROM t ORDER BY id
            """,
        ),
        (
            "string_split_array_has_position_first_last",
            """
            SELECT id,
                   array_has(string_split(p, '/'), 'b'),
                   list_position(string_split(p, '/'), 'c'),
                   array_position(string_split(p, ','), 'three'),
                   list_indexof(string_split(p, '--'), 'y'),
                   array_indexof(string_split(p, '/'), 'missing'),
                   list_first(string_split(p, '/')),
                   list_last(string_split(p, '/'))
            FROM t ORDER BY id
            """,
        ),
        (
            "regex_extract_all_split_regex_and_parse_path_fusions",
            """
            SELECT id,
                   len(regexp_extract_all(s, '[0-9]+')),
                   regexp_extract_all(s, '[0-9]+')[1],
                   list_first(regexp_extract_all(s, '[a-z]+')),
                   list_last(regexp_extract_all(s, '[a-z]+')),
                   len(string_split_regex(p, '[/\\\\,-]+')),
                   regexp_split_to_array(p, '[/\\\\,-]+')[1],
                   list_last(regexp_split_to_array(p, '[/\\\\,-]+')),
                   len(parse_path(p)),
                   parse_path(p)[1],
                   parse_path(p)[-1],
                   list_first(parse_path(p, 'backslash')),
                   list_last(parse_path(p, 'forward_slash'))
            FROM t ORDER BY id
            """,
        ),
        (
            "regexp_escape_and_unicode_cyrillic_regex",
            """
            SELECT id,
                   regexp_escape(s),
                   regexp_matches(s, '[а-яА-Я]+'),
                   regexp_matches(s, 'москва', 'i'),
                   regexp_full_match(s, '[а-яА-Я,-0-9 ]+'),
                   regexp_extract(s, '([а-яА-Я]+)', 1),
                   regexp_replace(s, '[а-яА-Я]+', 'RU', 'g'),
                   len(regexp_extract_all(s, '[а-яА-Я]+')),
                   regexp_extract_all(s, '[а-яА-Я]+')[1]
            FROM t ORDER BY id
            """,
        ),
    ]
    _run_zero_host_matrix(db_path, queries, monkeypatch)


# ---------------------------------------------------------------------------
# PART 2 (Tier 2a): Extended printf/format, to_base, sha1, unbin, similarity
# ---------------------------------------------------------------------------


def test_r8_tier2_printf_format_encode_and_similarity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_tier2_fmt_sim.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t (
                id INTEGER,
                n BIGINT,
                u UBIGINT,
                x DOUBLE,
                d DECIMAL(10, 3),
                s VARCHAR,
                s2 VARCHAR,
                b BLOB,
                bin_s VARCHAR
            );
            INSERT INTO t VALUES
                (1, 42, 42, 0.15, 12.345, 'hello', 'hallo', '\\x00\\x01\\x02'::BLOB, '01000001'),
                (2, -7, 255, 0.25, -0.458, 'martha', 'marhta', 'abc'::BLOB, '101'),
                (3, 0, 0, 1.005, 0.000, 'dwayne', 'duane', ''::BLOB, '111100001010'),
                (4, 1024, 18446744073709551615, CAST('-0.0' AS DOUBLE), 99.999, 'kitten', 'kittin', '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdefX'::BLOB, '0'),
                (5, -255, 65535, 1234567.5, -1.250, 'same', 'same', 'test'::BLOB, '00000000'),
                (6, 15, 15, 0.0000123, 5.500, 'abcd', 'efgh', 'zz'::BLOB, '11111111'),
                (7, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);

            CREATE TABLE bad_ham (a VARCHAR, b VARCHAR);
            INSERT INTO bad_ham VALUES ('abc', 'abcd');
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "printf_full_specifiers",
            """
            SELECT id,
                   printf('%04d|%+d|% 5d|%-8s', n, n, n, s),
                   printf('%x|%X|%#x|%o|%#o|%u', n, n, n, n, n, n),
                   printf('%04d|%u', u, u),
                   printf('%f|%.2f|%.0f|%e|%E|%g|%G', x, x, x, x, x, x, x),
                   printf('%.2f', d)
            FROM t ORDER BY id
            """,
        ),
        (
            "format_full_specifiers",
            """
            SELECT id,
                   format('{:04d}|{:+05d}|{:x}|{:X}|{:#x}|{:o}|{:b}|{:#b}', n, n, n, n, n, n, n, n),
                   format('{:d}|{:x}', u, u),
                   format('{:.2f}|{:.0f}|{:e}|{:g}', x, x, x, x),
                   format('{:.2f}', d),
                   format('{:>10}|{:<10}|{:^10}|{:*^9}', s, s, s, s)
            FROM t ORDER BY id
            """,
        ),
        (
            "to_base_sha1_unbin_and_similarity",
            """
            SELECT id,
                   to_base(abs(n), 2),
                   to_base(abs(n), 16),
                   to_base(abs(n), 16, 6),
                   to_base(abs(n), 36),
                   sha1(s),
                   sha1(b),
                   unbin(bin_s),
                   from_binary(bin_s),
                   jaccard(s, s2),
                   jaro_similarity(s, s2),
                   jaro_similarity(s, s2, 0.7),
                   jaro_winkler_similarity(s, s2),
                   jaro_winkler_similarity(s, s2, 0.8)
            FROM t ORDER BY id
            """,
        ),
        (
            "hamming_and_mismatches_equal_length",
            """
            SELECT id,
                   hamming(s, s2),
                   mismatches(s, s2)
            FROM t
            WHERE s IS NULL OR length(s) = length(s2)
            ORDER BY id
            """,
        ),
    ]
    _run_zero_host_matrix(db_path, queries, monkeypatch)

    # Error parity: hamming on unequal lengths & to_base on negative number throw InvalidInputException.
    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True
    )
    try:
        with pytest.raises(duckdb.InvalidInputException):
            con_gpu.execute("SELECT hamming(a, b) FROM bad_ham").fetchall()
        with pytest.raises(duckdb.InvalidInputException):
            con_gpu.execute("SELECT to_base(n, 16) FROM t WHERE id = 2").fetchall()
    finally:
        con_gpu.close()


# ---------------------------------------------------------------------------
# PART 2 (Tier 2b): Aliases, Temporal, Casts, Masked Fallback, Decimal & Hugeint Arith
# ---------------------------------------------------------------------------


def test_r8_tier2_aliases_temporal_casts_and_arithmetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "r8_tier2_temp_cast.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.execute(
            """
            CREATE TABLE t (
                id INTEGER,
                k INTEGER,
                s VARCHAR,
                pfx VARCHAR,
                dt DATE,
                tm TIME,
                tm2 TIME,
                ts TIMESTAMP,
                ts2 TIMESTAMP,
                ts_s TIMESTAMP_S,
                ts_s2 TIMESTAMP_S,
                ts_ms TIMESTAMP_MS,
                ts_ms2 TIMESTAMP_MS,
                ts_ns TIMESTAMP_NS,
                ts_ns2 TIMESTAMP_NS,
                tstz TIMESTAMPTZ,
                tstz2 TIMESTAMPTZ,
                iv INTERVAL,
                str_tm VARCHAR,
                str_uuid VARCHAR,
                str_blob VARCHAR,
                str_u128 VARCHAR,
                str_ts VARCHAR,
                u128 UHUGEINT,
                h1 HUGEINT,
                h2 HUGEINT,
                d4a DECIMAL(4, 2),
                d4b DECIMAL(4, 2),
                d8a DECIMAL(8, 2),
                d8b DECIMAL(8, 2),
                d18a DECIMAL(18, 4),
                d18b DECIMAL(18, 4),
                d38a DECIMAL(38, 2),
                d38b DECIMAL(38, 2)
            );
            INSERT INTO t VALUES
                (1, 3, 'prefix_hello', 'prefix_', DATE '2024-03-15',
                 TIME '08:15:30.125', TIME '14:45:10.625',
                 TIMESTAMP '2024-06-20 12:30:00', TIMESTAMP '2020-01-10 06:15:00',
                 TIMESTAMP_S '2024-06-20 12:30:05', TIMESTAMP_S '2024-06-19 10:00:00',
                 TIMESTAMP_MS '2024-06-20 12:30:05.250', TIMESTAMP_MS '2024-06-20 10:15:00.125',
                 TIMESTAMP_NS '2024-06-20 12:30:05.123456789', TIMESTAMP_NS '2024-06-20 12:00:00.000000001',
                 TIMESTAMPTZ '2024-06-20 12:30:00+00', TIMESTAMPTZ '2024-06-18 09:00:00+00',
                 INTERVAL '2 years 3 months 5 days 04:05:06',
                 '13:45:30.5', '12345678-1234-5678-9abc-def012345678', 'hello\\x20world',
                 '123456789012345678901234567890', '2024-06-20 12:30:05.125',
                 9876543210::UHUGEINT, 100000000000000000005::HUGEINT, 7::HUGEINT,
                 12.50, 3.25, 1000.50, 25.00, 12345.6789, 10.2500, 99999999999999.75, 13.50),
                (2, 5, 'other_str', 'prefix_', DATE '2023-11-01',
                 TIME '23:59:59.999999', TIME '00:00:01.000001',
                 TIMESTAMP '2023-02-28 00:00:00', TIMESTAMP '2024-03-01 12:00:00',
                 TIMESTAMP_S '2023-02-28 00:00:00', TIMESTAMP_S '2023-03-05 00:00:00',
                 TIMESTAMP_MS '2023-02-28 00:00:00.500', TIMESTAMP_MS '2023-02-28 00:01:00.000',
                 TIMESTAMP_NS '2023-02-28 00:00:00.500000000', TIMESTAMP_NS '2023-02-28 00:00:02.000000000',
                 TIMESTAMPTZ '2023-02-28 00:00:00+00', TIMESTAMPTZ '2023-03-02 06:00:00+00',
                 INTERVAL '-5 days',
                 '00:05:09', '00000000-0000-0000-0000-000000000001', 'abc',
                 '42', '2023-02-28 00:00:00',
                 42::UHUGEINT, -100000000000000000005::HUGEINT, 7::HUGEINT,
                 -5.50, 2.00, -250.25, 10.00, -500.1250, 3.0000, -12345678901234.25, 7.00),
                (3, 0, 'exact', 'ex', DATE '2020-02-29',
                 TIME '00:00:00', TIME '12:00:00',
                 TIMESTAMP '2020-02-29 10:00:00', TIMESTAMP '2020-02-29 10:00:00',
                 TIMESTAMP_S '2020-02-29 10:00:00', TIMESTAMP_S '2020-02-29 10:00:00',
                 TIMESTAMP_MS '2020-02-29 10:00:00.000', TIMESTAMP_MS '2020-02-29 10:00:00.000',
                 TIMESTAMP_NS '2020-02-29 10:00:00.000000000', TIMESTAMP_NS '2020-02-29 10:00:00.000000000',
                 TIMESTAMPTZ '2020-02-29 10:00:00+00', TIMESTAMPTZ '2020-02-29 10:00:00+00',
                 INTERVAL '0 seconds',
                 'bad_time', 'not-a-uuid', '\\xZZ', '-5', 'bad_ts',
                 0::UHUGEINT, 10::HUGEINT, 0::HUGEINT,
                 4.00, 0.00, 10.00, 0.00, 10.0000, 0.0000, 10.00, 0.00),
                (4, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                 NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                 NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "aliases_postfix_factorial_gcd_lcm_prefix_op",
            """
            SELECT id,
                   k!,
                   greatest_common_divisor(k * 6, 18),
                   least_common_multiple(k + 1, 6),
                   s ^@ pfx
            FROM t ORDER BY id
            """,
        ),
        (
            "temporal_age_make_intervals_and_standalone_diff",
            """
            SELECT id,
                   age(ts, ts2),
                   make_time(12, 30, 15.25),
                   make_timestamp_ns(1700000000123456789 + COALESCE(k, 0) * 1000),
                   make_timestamptz(2024, 6, 15, 10, 20, 30.5, 'UTC'),
                   ts - ts2,
                   ts_s - ts_s2,
                   ts_ms - ts_ms2,
                   ts_ns - ts_ns2,
                   dt + to_days(k),
                   dt - to_days(k),
                   ts + to_hours(k)
            FROM t ORDER BY id
            """,
        ),
        (
            "extract_and_date_diff_sub_on_time_ts_res_tstz",
            """
            SELECT id,
                   extract('hour' FROM tm),
                   extract('minute' FROM tm),
                   extract('second' FROM tm),
                   date_part('epoch', tm),
                   extract('year' FROM ts_s),
                   extract('millisecond' FROM ts_ms),
                   extract('epoch' FROM ts_ns),
                   date_diff('hour', tm, tm2),
                   date_sub('hour', tm, tm2),
                   date_diff('minute', tm, tm2),
                   date_sub('minute', tm, tm2),
                   date_diff('day', ts_s, ts_s2),
                   date_sub('hour', ts_ms, ts_ms2),
                   date_diff('second', ts_ns, ts_ns2),
                   date_diff('day', tstz, tstz2),
                   date_sub('hour', tstz, tstz2)
            FROM t ORDER BY id
            """,
        ),
        (
            "casts_interval_time_uuid_blob_uhugeint_ts_res_valid_and_try",
            """
            SELECT id,
                   CAST(iv AS VARCHAR),
                   TRY_CAST(str_tm AS TIME),
                   TRY_CAST(str_uuid AS UUID),
                   TRY_CAST(str_blob AS BLOB),
                   TRY_CAST(str_u128 AS UHUGEINT),
                   TRY_CAST(str_ts AS TIMESTAMP_S),
                   TRY_CAST(str_ts AS TIMESTAMP_MS),
                   TRY_CAST(str_ts AS TIMESTAMP_NS),
                   CAST(u128 AS BIGINT),
                   CAST(u128 AS UBIGINT),
                   CAST(u128 AS DOUBLE),
                   CAST(u128 AS HUGEINT),
                   CAST(COALESCE(k, 0) AS UHUGEINT)
            FROM t ORDER BY id
            """,
        ),
        (
            "strict_casts_on_filtered_valid_rows",
            """
            SELECT id,
                   CAST(str_tm AS TIME),
                   CAST(str_uuid AS UUID),
                   CAST(str_blob AS BLOB),
                   CAST(str_u128 AS UHUGEINT),
                   CAST(str_ts AS TIMESTAMP_MS)
            FROM t
            WHERE id IN (1, 2)
            ORDER BY id
            """,
        ),
        (
            "decimal_narrow_arith_decimal_mod_and_hugeint_div_mod",
            """
            SELECT id,
                   d4a + d4b,
                   d4a - d4b,
                   d4a * d4b,
                   d4a / NULLIF(d4b, 0),
                   d8a + d8b,
                   d8a - d8b,
                   d8a * d8b,
                   d8a / NULLIF(d8b, 0),
                   d4a % d4b,
                   d8a % d8b,
                   d18a % d18b,
                   d38a % d38b,
                   h1 // h2,
                   h1 % h2,
                   h1 / NULLIF(h2, 0)
            FROM t ORDER BY id
            """,
        ),
    ]
    _run_zero_host_matrix(db_path, queries, monkeypatch, init_sql=["SET TimeZone = 'UTC'"])

    # Strict CAST on invalid row must throw ConversionException.
    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True
    )
    try:
        with pytest.raises(duckdb.ConversionException):
            con_gpu.execute("SELECT CAST(str_uuid AS UUID) FROM t WHERE id = 3").fetchall()
        with pytest.raises(duckdb.ConversionException):
            con_gpu.execute("SELECT CAST(str_tm AS TIME) FROM t WHERE id = 3").fetchall()
    finally:
        con_gpu.close()


# ---------------------------------------------------------------------------
# CALIBRATION SENTINEL: levenshtein MUST remain CPU-only!
# ---------------------------------------------------------------------------


def test_r8_calibration_sentinel_levenshtein_stays_cpu_only(tmp_path: Path) -> None:
    db_path = tmp_path / "r8_lev_sentinel.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("CREATE TABLE t (id INTEGER, a VARCHAR, b VARCHAR)")
        con.executemany(
            "INSERT INTO t VALUES (?, ?, ?)",
            [(i, f"kitten_{i}", f"sitting_{i}") for i in range(1, 33)],
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = oracle.execute("SELECT id, levenshtein(a, b) FROM t ORDER BY id").fetchall()
    finally:
        oracle.close()

    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(str(db_path), mode="gpu", device=device, read_only=True)
    try:
        actual = con_gpu.execute("SELECT id, levenshtein(a, b) FROM t ORDER BY id").fetchall()
        st = tenzza.status(con_gpu)
        _assert_rows_equal(actual, expected, "levenshtein_sentinel")
        hsr = _extract_host_scalar_rows(st)
        cpu_fb = int(st.get("cpu_fallback_executions", 0) or 0)
        assert hsr > 0 or cpu_fb > 0 or st.get("selected_engine") != "tenzza", (
            f"CALIBRATION SENTINEL VIOLATION: levenshtein must remain CPU-only, got status={st!r}"
        )
    finally:
        con_gpu.close()
