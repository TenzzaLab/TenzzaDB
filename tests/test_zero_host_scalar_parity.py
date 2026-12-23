# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs DuckDB 1.3.0 CPU parity & zero-host-scalar-rows suite covering:
  1. REVERSE on ASCII, Cyrillic, Euro ('€'), tab ('\\t'), CRLF, U+FFFD, U+FEFF,
     U+00AD, Georgian, Armenian, Arabic, combining marks, NULLs (host_scalar_rows == 0),
     and a mixed 5,000-row batch with 1 flag emoji ('🇺🇸') asserting per-row fallback
     (host_scalar_rows == 1 instead of 5,000).
  2. Flat / computed STRPOS / INSTR / POSITION with constant & dynamic needles
     (including inside SUBSTRING(s, STRPOS(s, '//') + 2, 10), after LOWER, and under
     TENZZA_DISABLE_SPECIALIZATIONS=1).
  3. Active LIKE / NOT LIKE / ILIKE / NOT ILIKE ... ESCAPE (both direct & computed,
     ASCII & UTF-8), plus dynamic 2-col and 3-col LIKE / ILIKE patterns.
  4. Dynamic SPLIT_PART (dynamic delim, positive/negative/0 idx, empty delim, NULLs),
     dynamic REPLACE, 1-arg Unicode-Zs & dynamic 2-arg TRIM / LTRIM / RTRIM,
     UTF-8 LPAD / RPAD, TRANSLATE, ASCII, UNICODE, CHR, BIT_LENGTH, MD5, and HASH.
  5. EPOCH_MS (TIMESTAMP, TIMESTAMPTZ, DATE, TIME + +/-infinity -> NULL),
     EXTRACT(EPOCH FROM ts1 - ts2) / DATE_PART('epoch', ts1 - ts2),
     and (ts1 - ts2) <cmp> INTERVAL '...'.
  6. Common math functions: LOG2, CBRT, SIN, COS, TAN, ASIN, ACOS, ATAN, ATAN2,
     2-arg LOG(b, x), DEGREES, RADIANS, ISNAN, ISINF, ISFINITE, plus compositions
     like ROUND(LOG2(x), 2) and FLOOR(SIN(x) * 100).
  7. Exception parity for invalid inputs / domain errors.

Every query is checked against a pure DuckDB CPU oracle (`threads=2`) in both default
GPU mode and `TENZZA_DISABLE_SPECIALIZATIONS=1`.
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
    reason="Zero host-scalar-rows parity suite requires a CUDA or ROCm/HIP GPU",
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
        assert len(ar) == len(er), f"{ctx}: row {r_idx} arity mismatch {len(ar)} != {len(er)}"
        for c_idx, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev), (
                f"{ctx}: mismatch at row {r_idx} col {c_idx}: "
                f"actual={av!r} ({type(av).__name__}) vs expected={ev!r} ({type(ev).__name__})"
            )


def _run_parity_matrix(
    db_path: Path,
    queries: list[tuple[str, str, int]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    init_sql: list[str] | None = None,
    exact_host_rows: set[str] | None = None,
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

    exact_set = exact_host_rows or set()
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
                got_host = _extract_host_scalar_rows(st)
                if name in exact_set:
                    assert got_host == max_host_rows, (
                        f"{ctx}: expected exact host_scalar_rows == {max_host_rows}, "
                        f"got {got_host} (status={st!r})"
                    )
                else:
                    assert got_host <= max_host_rows, (
                        f"{ctx}: expected host_scalar_rows <= {max_host_rows}, "
                        f"got {got_host} (status={st!r})"
                    )
        finally:
            con.close()


@pytest.fixture(scope="module")
def zero_host_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("zero_host_scalar_parity") / "parity.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("SET TimeZone = 'UTC'")

        # 1. REVERSE tables: safe Unicode/currency/tab/CRLF table + mixed 1-flag-emoji table.
        con.execute("CREATE TABLE t_rev_safe (id INTEGER, s VARCHAR);")
        safe_rows: list[tuple[int, str | None]] = [
            (0, None),
            (1, ""),
            (2, "abcdef"),
            (3, "Привет, мир!"),
            (4, "price: 42€\tEUR"),
            (5, "line1\r\nline2\t€"),
            (6, "bad\ufffdchar\ufeffbom\u00adsoft"),
            (7, "გამარჯობა"),  # Georgian
            (8, "Բարև"),       # Armenian
            (9, "مرحبا"),      # Arabic
            (10, "e\u0301a\u0308"),  # Combining marks (Latin + U+0301 / U+0308)
            (11, "\t\u0301x"),  # Control char before combining mark (UAX #29 GB4!)
            (12, "\r\n\u0301y"),  # CRLF before combining mark
            (13, "\u00ad\u0301z"),  # Soft hyphen (CONTROL) before combining mark
        ]
        for i in range(14, 2000):
            if i % 41 == 0:
                safe_rows.append((i, None))
            elif i % 7 == 0:
                safe_rows.append((i, f"Товар_{i}\t{i}€"))
            elif i % 11 == 0:
                safe_rows.append((i, f"row\ufffd{i}\u00adtail"))
            else:
                safe_rows.append((i, f"https://example.org/item_{i}/path?k=v"))
        con.executemany("INSERT INTO t_rev_safe VALUES (?, ?)", safe_rows)

        con.execute("CREATE TABLE t_rev_mixed (id INTEGER, flag INTEGER, s VARCHAR);")
        mixed_rows: list[tuple[int, int, str | None]] = []
        for i in range(5000):
            if i == 2500:
                # Exactly ONE row with a regional-indicator flag emoji ('🇺🇸').
                mixed_rows.append((i, 1, "hello \U0001f1fa\U0001f1f8 world"))
            elif i % 500 == 0:
                mixed_rows.append((i, 0, None))
            elif i % 13 == 0:
                mixed_rows.append((i, 1, f"цена {i}€\tпривет"))
            else:
                mixed_rows.append((i, i % 2, f"sample_string_{i}_xyz"))
        con.executemany("INSERT INTO t_rev_mixed VALUES (?, ?, ?)", mixed_rows)

        # 2. General scalar string table (STRPOS, LIKE/ESCAPE, SPLIT_PART, REPLACE, TRIM,
        #    LPAD/RPAD, TRANSLATE, ASCII/UNICODE/CHR/BIT_LENGTH/MD5/HASH).
        con.execute(
            """
            CREATE TABLE t_str (
                id INTEGER,
                s VARCHAR,
                pat VARCHAR,
                esc VARCHAR,
                delim VARCHAR,
                idx INTEGER,
                from_s VARCHAR,
                to_s VARCHAR,
                pad_len INTEGER,
                pad_s VARCHAR,
                cp INTEGER
            );
            """
        )
        str_rows: list[tuple[Any, ...]] = [
            (0, None, "%a%", "!", "/", 1, "a", "A", 8, "0", None),
            (1, "", "", "!", ",", 1, "", "x", 0, "", 65),
            (2, "https://sub.example.com/a_b/100%/end", "%a!_b%100!%%", "!", "/", 3, "a_b", "X_Y", 5, "*", 0x20AC),
            (3, "https://other.org/aXb/1000/end", "%a!_b%", "!", "/", -1, "other", "NEW", 12, ".-", 0x0416),
            (4, "  \u00a0\u3000hello world\u2003\u00a0 ", "%HELLO%", "!", " ", 2, "world", "GPU", 15, "é!", 0x1F600),
            (5, "\tkeep_tabs\n", "%_tabs%", "!", "_", 0, "keep", "KEEP", -3, "", 97),
            (6, "Привет Мир_Тест!", "%мир!_тест%", "!", "_", 2, "Мир", "Вселенная", 20, "★☆", 128),
            (7, "abc123def123ghi", "%123%", "!", "123", 2, "123", "", 4, "0", 0x4E2D),
            (8, "éèêë", "é__ë", "!", "", 2, "é", "E", 6, "αβ", 0x03B1),
            (9, "xxxyyyzzz", "%yyy%", "", "y", -2, "xy", "Z", 10, "xy", 48),
            (10, "a!b%c_d", "a!!b!%c!_d", "!", "!", 2, "!", "::", 8, "+", 33),
            (11, "100% pure_gold", "%!%%!_%", "!", " ", -1, "pure", "PURE", 3, "0", 36),
            (12, "alpha:beta:gamma", None, "!", ":", 2, ":", "-", 6, "0", 66),
            (13, "alpha:beta:gamma", "%beta%", None, ":", 1, None, "-", 6, "0", 67),
            (14, "café_BAR_100%", "%CAFÉ!_bar%", "!", "_", -1, "BAR", "baz", 14, "≈", 0x00E9),
            (15, "___trim_me___", "%trim%", "!", "_", 4, "_", ".", 2, "!", 90),
        ]
        for i in range(16, 1200):
            s_val = f"https://host{i % 17}.net/dir_{i % 5}/page_{i}?q=100%_{i}"
            pat_val = f"%dir!_{i % 5}%" if (i % 3 == 0) else f"%HOST{i % 17}%"
            delim_val = "/" if (i % 2 == 0) else "_"
            idx_val = ((i % 7) - 3)  # covers -3, -2, -1, 0, 1, 2, 3
            from_val = f"dir_{i % 5}" if (i % 4 == 0) else "net"
            to_val = "DIR" if (i % 4 == 0) else "org"
            pad_len = (i % 25) - 2
            pad_s = "0" if (i % 2 == 0) else "ab"
            cp_val = 65 + (i % 26)
            str_rows.append(
                (i, s_val, pat_val, "!", delim_val, idx_val, from_val, to_val, pad_len, pad_s, cp_val)
            )
        con.executemany(
            "INSERT INTO t_str VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", str_rows
        )

        # 2b. Edge-case LIKE / ILIKE ESCAPE table (P0-5: ESCAPE '%', trailing escape,
        #     and case-sensitive vs case-insensitive escape letter parity with DuckDB 1.3.0).
        con.execute(
            """
            CREATE TABLE t_like_edge (
                id INTEGER,
                s VARCHAR,
                pat VARCHAR,
                esc VARCHAR
            );
            INSERT INTO t_like_edge VALUES
                (1,  '',      '%%',    '%'),
                (2,  '%',     '%%',    '%'),
                (3,  'a',     '%%',    '%'),
                (4,  'a',     'a%%',   '%'),
                (5,  'a%',    'a%%',   '%'),
                (6,  '',      '%',     '%'),
                (7,  '',      '\\',    '\\'),
                (8,  'a',     'b\\',   '\\'),
                (9,  'a',     'a\\',   '\\'),
                (10, 'ab%c',  'ABa%C', 'a'),
                (11, 'ab%c',  'ABa%C', 'A'),
                (12, 'b%c',   'ABa%C', 'a'),
                (13, 'b%c',   'ABa%C', 'A'),
                (14, 'abaxc', 'ABA%C', 'A'),
                (15, 'ab%c',  'ABA%C', 'a'),
                (16, 'b%c',   'ABA%C', 'a'),
                (17, 'ab%c',  'ab%c',  'A'),
                (18, 'ab%c',  'ab%c',  'a');

            CREATE TABLE t_like_err (
                id INTEGER,
                s VARCHAR,
                pat VARCHAR,
                esc VARCHAR
            );
            INSERT INTO t_like_err VALUES
                (1, 'ab', 'a\\', '\\'),
                (2, 'x',  '%',   '%');
            """
        )

        # 3. Temporal table (EPOCH_MS + TIMESTAMP - TIMESTAMP + +/-infinity).
        con.execute(
            """
            CREATE TABLE t_ts (
                id INTEGER,
                d DATE,
                t TIME,
                ts1 TIMESTAMP,
                ts2 TIMESTAMP,
                tstz TIMESTAMPTZ,
                ts_inf TIMESTAMP,
                d_inf DATE
            );
            """
        )
        ts_rows: list[tuple[Any, ...]] = [
            (0, None, None, None, None, None, None, None),
            (
                1,
                "1970-01-01",
                "00:00:00.000000",
                "1970-01-01 00:00:00.000000",
                "1970-01-01 00:00:00.000000",
                "1970-01-01 00:00:00+00",
                "infinity",
                "infinity",
            ),
            (
                2,
                "1969-12-31",
                "23:59:59.999999",
                "1969-12-31 23:59:59.999999",
                "1970-01-01 00:00:00.000000",
                "1969-12-31 23:59:59.999999+00",
                "-infinity",
                "-infinity",
            ),
            (
                3,
                "2024-06-15",
                "12:34:56.789123",
                "2024-06-15 14:30:00.500000",
                "2024-06-15 13:00:00.250000",
                "2024-06-15 14:30:00.500000+00",
                "2024-06-15 14:30:00.500000",
                "2024-06-15",
            ),
            (
                4,
                "2020-02-29",
                "06:00:00.001000",
                "2020-02-29 06:00:00.000000",
                "2020-03-01 06:00:00.000000",
                "2020-02-29 06:00:00+00",
                "2020-02-29 06:00:00",
                "2020-02-29",
            ),
            (
                5,
                "2025-12-31",
                "18:45:10.000500",
                "2025-12-31 18:45:10.000500",
                "2025-12-01 18:45:10.000500",
                "2025-12-31 18:45:10.000500+00",
                "infinity",
                "-infinity",
            ),
        ]
        for i in range(6, 600):
            day_off = i % 365
            sec_off = (i * 137) % 86400
            d_str = (datetime.date(2023, 1, 1) + datetime.timedelta(days=day_off)).isoformat()
            base_dt = datetime.datetime(2023, 1, 1) + datetime.timedelta(
                days=day_off, seconds=sec_off, microseconds=(i * 997) % 1000000
            )
            diff_sec = ((i % 200) - 100) * 60 + (i % 59)
            dt2 = base_dt - datetime.timedelta(seconds=diff_sec)
            t_str = base_dt.time().isoformat(timespec="microseconds")
            ts_rows.append(
                (
                    i,
                    d_str,
                    t_str,
                    base_dt.isoformat(sep=" "),
                    dt2.isoformat(sep=" "),
                    base_dt.isoformat(sep=" ") + "+00",
                    base_dt.isoformat(sep=" "),
                    d_str,
                )
            )
        con.executemany(
            "INSERT INTO t_ts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", ts_rows
        )

        # 3b. Filtered temporal extremes table (P1-3: CASE / WHERE bitmask must prevent
        #     filtered-out +/-infinity and epoch_ns-overflowing rows from throwing).
        con.execute(
            """
            CREATE TABLE t_ts_masked (
                id INTEGER,
                allow_ns BOOLEAN,
                ts1 TIMESTAMP,
                ts2 TIMESTAMP,
                d DATE
            );
            INSERT INTO t_ts_masked VALUES
                (1, true,  TIMESTAMP '2024-01-02 00:00:00', TIMESTAMP '2024-01-01 00:00:00', DATE '2024-01-02'),
                (2, false, TIMESTAMP 'infinity',            TIMESTAMP '2024-01-01 00:00:00', DATE 'infinity'),
                (3, false, TIMESTAMP '2024-01-02 00:00:00', TIMESTAMP '-infinity',           DATE '-infinity'),
                (4, false, TIMESTAMP '294247-01-01 00:00:00', TIMESTAMP '1970-01-01 00:00:00', DATE '5881580-07-10'),
                (5, true,  TIMESTAMP '2024-01-03 12:00:00', TIMESTAMP '2024-01-03 00:00:00', DATE '2024-01-03'),
                (6, true,  NULL,                            TIMESTAMP '2024-01-01 00:00:00', NULL);
            """
        )

        # 4. Math table (positive domain, unit interval [-1,1], general, NaN/Inf/NULL).
        con.execute(
            """
            CREATE TABLE t_math (
                id INTEGER,
                x DOUBLE,
                pos_x DOUBLE,
                unit_x DOUBLE,
                y DOUBLE,
                base_x DOUBLE,
                f32 FLOAT,
                f64 DOUBLE
            );
            """
        )
        math_rows: list[tuple[Any, ...]] = [
            (0, None, None, None, None, None, None, None),
            (1, 0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0),
            (2, -1.0, 2.0, -1.0, -1.0, 10.0, float("nan"), float("nan")),
            (3, 1.0, 8.0, 1.0, 0.0, 2.0, float("inf"), float("inf")),
            (4, 3.141592653589793, 16.0, 0.5, -2.5, 4.0, float("-inf"), float("-inf")),
            (5, -27.0, 0.125, -0.5, 4.25, 0.5, -0.0, -0.0),
            (6, 180.0, 1024.0, 0.25, -0.75, 8.0, 1.5, -42.25),
        ]
        for i in range(7, 500):
            xv = (i - 250) * 0.125
            px = 0.05 + (i % 100) * 0.75
            ux = -0.95 + (i % 190) * 0.01
            yv = ((i % 60) - 30) * 0.3
            bx = 2.0 + (i % 15) * 0.5
            f32_v = float("nan") if i % 53 == 0 else (float("inf") if i % 59 == 0 else float(xv))
            f64_v = float("-inf") if i % 61 == 0 else (float("nan") if i % 67 == 0 else xv)
            math_rows.append((i, xv, px, ux, yv, bx, f32_v, f64_v))
        con.executemany(
            "INSERT INTO t_math VALUES (?, ?, ?, ?, ?, ?, ?, ?)", math_rows
        )
    finally:
        con.close()
    return db_path


def test_reverse_expanded_unicode_and_per_row_fallback(
    zero_host_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries: list[tuple[str, str, int]] = [
        (
            "reverse_all_safe_unicode_currency_tab_crlf",
            "SELECT id, REVERSE(s) FROM t_rev_safe ORDER BY id",
            0,
        ),
        (
            "reverse_after_lower_flat",
            "SELECT id, REVERSE(LOWER(s)) FROM t_rev_safe WHERE id < 200 ORDER BY id",
            0,
        ),
        (
            "reverse_mixed_single_flag_emoji_per_row_fallback",
            "SELECT id, REVERSE(s) FROM t_rev_mixed ORDER BY id",
            1,
        ),
        (
            "reverse_mixed_flag_filtered_out_zero_host",
            "SELECT id, REVERSE(s) FROM t_rev_mixed WHERE flag = 0 ORDER BY id",
            0,
        ),
    ]
    _run_parity_matrix(
        zero_host_db,
        queries,
        monkeypatch,
        exact_host_rows={"reverse_mixed_single_flag_emoji_per_row_fallback"},
    )


def test_flat_strpos_const_and_dynamic_zero_host(
    zero_host_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries: list[tuple[str, str, int]] = [
        (
            "strpos_direct_const",
            "SELECT id, STRPOS(s, '//'), INSTR(s, 'example'), POSITION('net' IN s) "
            "FROM t_str ORDER BY id",
            0,
        ),
        (
            "strpos_inside_substring_after_lower",
            "SELECT id, SUBSTRING(LOWER(s), STRPOS(LOWER(s), '//') + 2, 10) "
            "FROM t_str WHERE id < 400 ORDER BY id",
            0,
        ),
        (
            "strpos_after_trim_flat",
            "SELECT id, STRPOS(TRIM(s), '_') FROM t_str ORDER BY id",
            0,
        ),
        (
            "strpos_dynamic_needle",
            "SELECT id, STRPOS(s, delim) FROM t_str ORDER BY id",
            0,
        ),
    ]
    _run_parity_matrix(zero_host_db, queries, monkeypatch)


def test_like_escape_and_dynamic_like_ilike_zero_host(
    zero_host_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries: list[tuple[str, str, int]] = [
        (
            "like_active_escape_direct",
            "SELECT id, s LIKE '%a!_b%' ESCAPE '!', s NOT LIKE '%100!%%' ESCAPE '!' "
            "FROM t_str ORDER BY id",
            0,
        ),
        (
            "ilike_active_escape_ascii_and_utf8",
            "SELECT id, s ILIKE '%A!_B%' ESCAPE '!', s ILIKE '%мир!_тест%' ESCAPE '!', "
            "s NOT ILIKE '%CAFÉ!_bar%' ESCAPE '!' FROM t_str ORDER BY id",
            0,
        ),
        (
            "like_escape_computed_haystack",
            "SELECT id, LOWER(s) LIKE '%dir!_2%' ESCAPE '!' FROM t_str ORDER BY id",
            0,
        ),
        (
            "like_escape_literal_escape_char",
            "SELECT id, s LIKE 'a!!b!%c!_d' ESCAPE '!' FROM t_str ORDER BY id",
            0,
        ),
        (
            "dynamic_like_2col_concat_pattern",
            "SELECT id, s LIKE '%' || from_s || '%' FROM t_str ORDER BY id",
            0,
        ),
        (
            "dynamic_not_like_and_ilike_2col",
            "SELECT id, s NOT LIKE '%' || from_s || '%', s ILIKE '%' || UPPER(from_s) || '%' "
            "FROM t_str ORDER BY id",
            0,
        ),
        (
            "dynamic_like_3col_escape",
            "SELECT id, like_escape(s, pat, esc), not_like_escape(s, pat, esc), "
            "ilike_escape(s, pat, esc), not_ilike_escape(s, pat, esc) "
            "FROM t_str ORDER BY id",
            0,
        ),
        (
            "like_ilike_escape_edge_dynamic_3col",
            "SELECT id, like_escape(s, pat, esc), not_like_escape(s, pat, esc), "
            "ilike_escape(s, pat, esc), not_ilike_escape(s, pat, esc) "
            "FROM t_like_edge ORDER BY id",
            0,
        ),
        (
            "like_escape_percent_const_and_trailing_no_error_parity",
            "SELECT id, s LIKE '%%' ESCAPE '%', s LIKE 'a%%' ESCAPE '%', "
            "s ILIKE '%%' ESCAPE '%', s ILIKE 'a%%' ESCAPE '%' "
            "FROM t_like_edge WHERE id <= 5 ORDER BY id",
            0,
        ),
        (
            "like_escape_trailing_empty_and_mismatch_const",
            "SELECT id, "
            "CASE WHEN id = 6 THEN s LIKE '%' ESCAPE '%' "
            "     WHEN id = 7 THEN s LIKE '\\' ESCAPE '\\' "
            "     WHEN id = 8 THEN s LIKE 'b\\' ESCAPE '\\' "
            "     WHEN id = 9 THEN s LIKE 'a\\' ESCAPE '\\' "
            "     ELSE NULL END "
            "FROM t_like_edge WHERE id BETWEEN 6 AND 9 ORDER BY id",
            0,
        ),
        (
            "ilike_escape_letter_case_const_parity",
            "SELECT id, s ILIKE 'ABa%C' ESCAPE 'a', s ILIKE 'ABa%C' ESCAPE 'A', "
            "s ILIKE 'ABA%C' ESCAPE 'a', s ILIKE 'ABA%C' ESCAPE 'A' "
            "FROM t_like_edge WHERE id >= 10 ORDER BY id",
            0,
        ),
    ]
    _run_parity_matrix(zero_host_db, queries, monkeypatch)


def test_dynamic_string_scalars_and_hashes_zero_host(
    zero_host_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries: list[tuple[str, str, int]] = [
        (
            "dynamic_split_part",
            "SELECT id, SPLIT_PART(s, delim, idx), SPLIT_PART(s, '/', idx), "
            "SPLIT_PART(s, delim, 2) FROM t_str ORDER BY id",
            0,
        ),
        (
            "dynamic_replace",
            "SELECT id, REPLACE(s, from_s, to_s), REPLACE(s, from_s, 'CONST'), "
            "REPLACE(s, '/', to_s) FROM t_str ORDER BY id",
            0,
        ),
        (
            "trim_unicode_zs_and_dynamic_chars",
            "SELECT id, TRIM(s), LTRIM(s), RTRIM(s), "
            "TRIM(s, delim), LTRIM(s, '_ '), RTRIM(s, delim || ' ') "
            "FROM t_str ORDER BY id",
            0,
        ),
        (
            "lpad_rpad_utf8_and_dynamic",
            "SELECT id, LPAD(s, pad_len, '0'), RPAD(s, pad_len, pad_s), "
            "LPAD(from_s, 8, '★☆') FROM t_str WHERE pad_s <> '' ORDER BY id",
            0,
        ),
        (
            "translate_ascii_and_utf8",
            "SELECT id, TRANSLATE(s, 'aeiou_', 'AEIOU'), "
            "TRANSLATE(s, from_s, to_s), TRANSLATE(s, 'éМир', 'Eмир') "
            "FROM t_str ORDER BY id",
            0,
        ),
        (
            "ascii_unicode_chr_bit_length",
            "SELECT id, ASCII(s), UNICODE(s), CHR(cp), BIT_LENGTH(s), "
            "BIT_LENGTH(LOWER(s)) FROM t_str ORDER BY id",
            0,
        ),
        (
            "md5_and_hash_varchar",
            "SELECT id, MD5(s), HASH(s) FROM t_str ORDER BY id",
            0,
        ),
    ]
    _run_parity_matrix(zero_host_db, queries, monkeypatch)


def test_epoch_ms_and_timestamp_diff_zero_host(
    zero_host_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries: list[tuple[str, str, int]] = [
        (
            "epoch_ms_all_temporal_types_and_inf",
            "SELECT id, EPOCH_MS(ts1), EPOCH_MS(tstz), EPOCH_MS(d), EPOCH_MS(t), "
            "EPOCH_MS(ts_inf), EPOCH_MS(d_inf) FROM t_ts ORDER BY id",
            0,
        ),
        (
            "extract_epoch_from_ts_diff",
            "SELECT id, EXTRACT(EPOCH FROM ts1 - ts2), DATE_PART('epoch', ts1 - ts2), "
            "EPOCH(ts1 - ts2), EPOCH_MS(ts1 - ts2), EPOCH_US(ts1 - ts2) "
            "FROM t_ts ORDER BY id",
            0,
        ),
        (
            "ts_diff_interval_comparisons",
            "SELECT id, (ts1 - ts2) > INTERVAL '1 hour', (ts1 - ts2) <= INTERVAL '30 minutes', "
            "(ts1 - ts2) = INTERVAL '0 seconds', INTERVAL '1 day' < (ts1 - ts2), "
            "(ts1 - ts2) >= INTERVAL '1 month' FROM t_ts ORDER BY id",
            0,
        ),
        (
            "ts_diff_interval_filter_where",
            "SELECT COUNT(*) FROM t_ts WHERE (ts1 - ts2) > INTERVAL '1 hour'",
            0,
        ),
        (
            "masked_case_ts_diff_and_epoch_ms_inf_filter",
            "SELECT id, "
            "CASE WHEN isfinite(ts1) AND isfinite(ts2) THEN epoch(ts1 - ts2) ELSE NULL END, "
            "CASE WHEN allow_ns THEN epoch_ns(ts1 - ts2) ELSE NULL END, "
            "CASE WHEN isfinite(d) THEN epoch_ms(d) ELSE NULL END "
            "FROM t_ts_masked ORDER BY id",
            0,
        ),
        (
            "filtered_where_ts_diff_and_epoch_ms_inf",
            "SELECT id, epoch(ts1 - ts2), epoch_ns(ts1 - ts2), epoch_ms(d) "
            "FROM t_ts_masked WHERE allow_ns ORDER BY id",
            0,
        ),
    ]
    _run_parity_matrix(zero_host_db, queries, monkeypatch, init_sql=["SET TimeZone = 'UTC'"])


def test_common_math_and_float_predicates_zero_host(
    zero_host_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries: list[tuple[str, str, int]] = [
        (
            "log2_cbrt_degrees_radians",
            "SELECT id, LOG2(pos_x), CBRT(x), DEGREES(x), RADIANS(x), "
            "LOG(base_x, pos_x) FROM t_math ORDER BY id",
            0,
        ),
        (
            "trig_and_inverse_trig",
            "SELECT id, SIN(x), COS(x), TAN(x), ASIN(unit_x), ACOS(unit_x), "
            "ATAN(x), ATAN2(y, x) FROM t_math ORDER BY id",
            0,
        ),
        (
            "composed_math_with_vm_wrappers",
            "SELECT id, ROUND(LOG2(pos_x), 3), FLOOR(SIN(x) * 100.0), "
            "SQRT(ABS(CBRT(x))) FROM t_math ORDER BY id",
            0,
        ),
        (
            "isnan_isinf_isfinite_float_double_temporal",
            "SELECT id, ISNAN(f32), ISINF(f32), ISFINITE(f32), "
            "ISNAN(f64), ISINF(f64), ISFINITE(f64) FROM t_math ORDER BY id",
            0,
        ),
        (
            "isinf_isfinite_date_timestamp",
            "SELECT id, ISINF(ts_inf), ISFINITE(ts_inf), ISINF(d_inf), ISFINITE(d_inf) "
            "FROM t_ts ORDER BY id",
            0,
        ),
    ]
    _run_parity_matrix(zero_host_db, queries, monkeypatch)


def test_scalar_exception_parity(
    zero_host_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    error_cases = [
        ("lpad_empty_pad", "SELECT LPAD('ab', 5, '') FROM t_str WHERE id = 2", duckdb.InvalidInputException),
        ("chr_negative", "SELECT CHR(-1) FROM t_str WHERE id = 2", duckdb.InvalidInputException),
        ("log2_zero", "SELECT LOG2(0.0) FROM t_math WHERE id = 1", duckdb.OutOfRangeException),
        ("asin_oob", "SELECT ASIN(2.0) FROM t_math WHERE id = 1", duckdb.InvalidInputException),
        ("like_bad_escape", "SELECT like_escape(s, '%a%', '!!') FROM t_str WHERE id = 2", duckdb.SyntaxException),
        ("like_trailing_bs_err_dynamic", "SELECT like_escape(s, pat, esc) FROM t_like_err WHERE id = 1", duckdb.SyntaxException),
        ("like_trailing_bs_err_const", "SELECT s LIKE 'a\\' ESCAPE '\\' FROM t_like_err WHERE id = 1", duckdb.SyntaxException),
        ("like_trailing_pct_err_dynamic", "SELECT like_escape(s, pat, esc) FROM t_like_err WHERE id = 2", duckdb.SyntaxException),
        ("like_trailing_pct_err_const", "SELECT s LIKE '%' ESCAPE '%' FROM t_like_err WHERE id = 2", duckdb.SyntaxException),
        ("ts_diff_infinite", "SELECT EXTRACT(EPOCH FROM ts_inf - ts1) FROM t_ts WHERE id = 1", duckdb.InvalidInputException),
    ]
    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(zero_host_db),
            mode="gpu",
            device=device,
            require_native=True,
            read_only=True,
        )
        try:
            for name, sql, exc_type in error_cases:
                with pytest.raises(exc_type):
                    con.execute(sql).fetchall()
        finally:
            con.close()
