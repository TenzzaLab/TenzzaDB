# SPDX-License-Identifier: Apache-2.0
"""Regression tests for native multi-format strptime and fail-closed strptime/JSON admission."""

from __future__ import annotations

import json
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
from tenzza._probe import detect_gpu_device  # noqa: E402


def _gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    return raw or detect_gpu_device()


def _extract_host_scalar_rows(status: dict[str, Any]) -> int:
    msg = str(status.get("support_message") or "")
    m = re.search(r"host_scalar_rows=(\d+)", msg)
    return int(m.group(1)) if m else 0


def _assert_gpu_native_zero_host(con: Any, ctx: str) -> None:
    st = tenzza.status(con)
    assert st.get("selected_engine") == "tenzza", f"{ctx}: {st}"
    assert st.get("support_code") == "SUPPORTED", f"{ctx}: {st}"
    assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{ctx}: {st}"
    assert _extract_host_scalar_rows(st) == 0, f"{ctx}: unexpected host_scalar_rows: {st}"


def _build_strptime_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE strp_t (
            id INTEGER,
            s VARCHAR,
            s_tz VARCHAR,
            s_ns VARCHAR,
            s_iso VARCHAR,
            s_ambig VARCHAR,
            s_zone VARCHAR,
            s_edge VARCHAR
        )
        """
    )
    rows = [
        (1, "2024/03/15", "2024/03/15 12:30:00 +0200", "2024/03/15 01:02:03.123456789", "2024-W11-5", "01/02/2024", "2024-03-15 UTC", "2023-02-30"),
        (2, "2024-03-16", "2024-03-16 08:15:00 -04:00", "2024-03-16", "2024-W11-6", "03/04/2024", "2024-03-16 UTC", "2023-04-31"),
        (3, "17-03-2024", "2024-03-17", "2024-03-17 23:59:59.987654321", "2024-W11-7", "05/06/2024", "2024-03-17 UTC", "02/30/2024"),
        (4, "  2024/03/18  ", "2024/03/18 00:00:00 +00:00", "2024/03/18 00:00:00.000000001", "2024-W12-1", "07/08/2024", "2024-03-18 UTC", "2023-13-01"),
        (5, None, None, None, None, None, None, None),
        (6, "infinity", "infinity", "infinity", "2024-W12-2", "09/10/2024", "2024-03-19 UTC", "2024-02-29"),
        (7, "-infinity", "-infinity", "-infinity", "2024-W12-3", "11/12/2024", "2024-03-20 UTC", "2262-04-11 23:47:16.854775807"),
        (8, "epoch", "epoch", "epoch", "2024-W12-4", "12/01/2024", "2024-03-21 UTC", "2500-01-01"),
        (9, "not-a-date", "not-a-tz", "2500-01-01", "2024-W12-5", "bad-date", "2024-03-22 UTC", "NULL"),
        (10, "2024-02-30", "2024-02-30 00:00:00 +0000", "bad-ns", "2024-W12-6", "2024-03-23", "2024-03-23 UTC", "  NULL  "),
        (11, "NULL", "NULL", "NULL", "2024-W12-7", "NULL", "2024-03-24 UTC", "null"),
        (12, "  NULL  ", "  NULL  ", "  NULL  ", "2024-W13-1", "  NULL  ", "2024-03-25 UTC", "2023-04-32"),
    ]
    con.executemany("INSERT INTO strp_t VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute("CHECKPOINT")


def _build_json_table(con: duckdb.DuckDBPyConnection) -> None:
    deep16: Any = "leaf16"
    for k in range(16, 0, -1):
        deep16 = {f"k{k}": deep16}
    deep17: Any = "leaf17"
    for k in range(17, 0, -1):
        deep17 = {f"k{k}": deep17}

    rows = [
        (
            1,
            json.dumps(
                {
                    "a": {"b": [{"c": 10}, {"c": 20}, {"c": "hit"}]},
                    "0": "zero_key",
                    "a/b": "slash_val",
                    "m~n": "tilde_val",
                    "a~1b": "tilde_one",
                    "": "empty_key",
                    "a.b": "dot_key",
                    '"a"': "dquoted_key",
                    "'a'": "squoted_key",
                    "\u96ea": "snow",
                },
                separators=(",", ":"),
            ),
            "[1, 2, 3]",
            "$.a.b[2].c",
        ),
        (2, json.dumps([100, 200, {"k": "v"}], separators=(",", ":")), "[10, 20]", "/0"),
        (3, json.dumps(deep16, separators=(",", ":")), "[]", "$.k1"),
        (4, json.dumps(deep17, separators=(",", ":")), "[42]", "$.k1"),
        (5, json.dumps({"a": {"b": [1, 2, 3]}}, separators=(",", ":")), None, "$.a.b[0]"),
        (6, None, None, "$.a"),
    ]
    con.execute("CREATE TABLE json_t (id INTEGER, doc VARCHAR, arr VARCHAR, p VARCHAR)")
    con.executemany("INSERT INTO json_t VALUES (?, ?, ?, ?)", rows)
    con.execute("CHECKPOINT")


NATIVE_STRPTIME_QUERIES: tuple[tuple[str, str], ...] = (
    (
        "multi_fmt_try_strptime_ts",
        "SELECT id, try_strptime(s, ['%Y/%m/%d', '%Y-%m-%d', '%d-%m-%Y']) FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_try_op_strptime_ts",
        "SELECT id, TRY(strptime(s, ['%Y/%m/%d', '%Y-%m-%d', '%d-%m-%Y'])) FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_strict_filtered_ts",
        "SELECT id, strptime(s, ['%Y/%m/%d', '%Y-%m-%d', '%d-%m-%Y']) "
        "FROM strp_t WHERE id <= 8 ORDER BY id",
    ),
    (
        "multi_fmt_priority_mdy",
        "SELECT id, try_strptime(s_ambig, ['%m/%d/%Y', '%d/%m/%Y']) FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_priority_dmy",
        "SELECT id, try_strptime(s_ambig, ['%d/%m/%Y', '%m/%d/%Y']) FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_null_elem_literal_prefix",
        "SELECT id, "
        "try_strptime(s, [NULL, '%Y-%m-%d', '%Y/%m/%d']), "
        "TRY(strptime(s, [NULL, '%Y-%m-%d', '%Y/%m/%d'])), "
        "try_strptime(s_edge, [NULL, '%Y-%m-%d']), "
        "TRY(strptime(s_edge, [NULL, '%Y-%m-%d'])) "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_null_elem_strict_literal",
        "SELECT id, strptime(s, [NULL, '%Y-%m-%d', '%Y/%m/%d']) "
        "FROM strp_t WHERE id IN (1, 2, 4, 5, 6, 7, 8, 11, 12) ORDER BY id",
    ),
    (
        "multi_fmt_all_null_elems_literal",
        "SELECT id, "
        "try_strptime(s, CAST([NULL, NULL] AS VARCHAR[])), "
        "TRY(strptime(s, CAST([NULL, NULL] AS VARCHAR[]))) "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_all_null_elems_strict",
        "SELECT id, strptime(s, CAST([NULL, NULL] AS VARCHAR[])) "
        "FROM strp_t WHERE id IN (5, 11, 12) ORDER BY id",
    ),
    (
        "multi_fmt_null_list",
        "SELECT id, strptime(s, CAST(NULL AS VARCHAR[])), try_strptime(s, CAST(NULL AS VARCHAR[])) "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_null_input",
        "SELECT id, strptime(CAST(NULL AS VARCHAR), ['%Y/%m/%d', '%Y-%m-%d']) "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_tstz_mixed",
        "SELECT id, try_strptime(s_tz, ['%Y/%m/%d %H:%M:%S %z', '%Y-%m-%d %H:%M:%S %z', '%Y-%m-%d']), "
        "TRY(strptime(s_tz, ['%Y/%m/%d %H:%M:%S %z', '%Y-%m-%d %H:%M:%S %z', '%Y-%m-%d'])) "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_tstz_strict_filtered",
        "SELECT id, strptime(s_tz, ['%Y/%m/%d %H:%M:%S %z', '%Y-%m-%d %H:%M:%S %z', '%Y-%m-%d']) "
        "FROM strp_t WHERE id <= 8 ORDER BY id",
    ),
    (
        "multi_fmt_try_is_null",
        "SELECT id, TRY(strptime(s, ['%Y/%m/%d', '%Y-%m-%d']) IS NULL) FROM strp_t ORDER BY id",
    ),
    # Keep each distinct multi-format strptime/try_strptime pair in its own SELECT:
    # DuckDB 1.3.0 has upstream CSE/OPERATOR_TRY quirks (StrpTimeBindData & multi-TRY
    # replay over a nullable input column) that corrupt later columns on CPU itself.
    (
        "multi_fmt_calendar_range_early_exit_ymd_ymj",
        "SELECT id, "
        "try_strptime(s_edge, ['%Y-%m-%d', '%Y-%m-%j']), "
        "TRY(strptime(s_edge, ['%Y-%m-%d', '%Y-%m-%j'])) "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_calendar_range_early_exit_ymd_literals",
        "SELECT id, "
        "try_strptime(s_edge, ['%Y-%m-%d', '2023-02-30', '2023-04-31', '2023-13-01', '2023-04-32']), "
        "TRY(strptime(s_edge, ['%Y-%m-%d', '2023-02-30', '2023-04-31', '2023-13-01', '2023-04-32'])) "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_calendar_range_early_exit_mdy_mjy",
        "SELECT id, "
        "try_strptime(s_edge, ['%m/%d/%Y', '%m/%j/%Y']), "
        "TRY(strptime(s_edge, ['%m/%d/%Y', '%m/%j/%Y'])) "
        "FROM strp_t ORDER BY id",
    ),
)

NATIVE_STRPTIME_NS_QUERIES: tuple[tuple[str, str], ...] = (
    (
        "multi_fmt_ts_ns_try",
        "SELECT id, "
        "try_strptime(s_ns, ['%Y/%m/%d %H:%M:%S.%n', '%Y-%m-%d %H:%M:%S.%n', '%Y-%m-%d']) AS a, "
        "TRY(strptime(s_ns, ['%Y/%m/%d %H:%M:%S.%n', '%Y-%m-%d %H:%M:%S.%n', '%Y-%m-%d'])) AS b "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_ts_ns_strict_filtered",
        "SELECT id, "
        "strptime(s_ns, ['%Y/%m/%d %H:%M:%S.%n', '%Y-%m-%d %H:%M:%S.%n', '%Y-%m-%d']) AS a "
        "FROM strp_t WHERE id <= 8 ORDER BY id",
    ),
    # Split across separate SELECTs for the same DuckDB 1.3.0 multi-TRY/StrpTimeBindData quirk above.
    (
        "multi_fmt_ts_ns_range_early_exit_2500",
        "SELECT id, "
        "try_strptime(s_edge, ['%Y-%m-%d', '%Y/%m/%d %H:%M:%S.%n', '2500-01-01']) AS a, "
        "TRY(strptime(s_edge, ['%Y-%m-%d', '%Y/%m/%d %H:%M:%S.%n', '2500-01-01'])) AS b "
        "FROM strp_t ORDER BY id",
    ),
    (
        "multi_fmt_ts_ns_range_early_exit_2262",
        "SELECT id, "
        "try_strptime(s_edge, ['%Y-%m-%d %H:%M:%S.%n', '2262-04-11 23:47:16.854775807']) AS c, "
        "TRY(strptime(s_edge, ['%Y-%m-%d %H:%M:%S.%n', '2262-04-11 23:47:16.854775807'])) AS d "
        "FROM strp_t ORDER BY id",
    ),
)

UNSUPPORTED_STRPTIME_QUERIES: tuple[tuple[str, str], ...] = (
    ("unsup_iso_week_strict", "SELECT id, strptime(s_iso, '%G-W%V-%u') FROM strp_t ORDER BY id"),
    ("unsup_iso_week_try", "SELECT id, try_strptime(s_iso, '%G-W%V-%u') FROM strp_t ORDER BY id"),
    ("unsup_tz_name_Z", "SELECT id, try_strptime(s_zone, '%Y-%m-%d %Z') FROM strp_t ORDER BY id"),
    (
        "unsup_list_mixed_iso_week",
        "SELECT id, try_strptime(s_iso, ['%Y/%m/%d', '%G-W%V-%u']) FROM strp_t ORDER BY id",
    ),
)

_DEEP16_PATH = "$." + ".".join(f"k{i}" for i in range(1, 17))
_DEEP17_PATH = "$." + ".".join(f"k{i}" for i in range(1, 18))

NATIVE_JSON_QUERIES: tuple[tuple[str, str], ...] = (
    # DuckDB constant-folds CAST(NULL AS VARCHAR) path to NULL before GPU execution.
    ("null_path", "SELECT id, json_extract(doc, CAST(NULL AS VARCHAR)) FROM json_t ORDER BY id"),
    (
        "json_extract_variants",
        "SELECT id, "
        "json_extract(doc, '$.a.b[2].c'), "
        "json_extract_string(doc, '$.a.b[2].c'), "
        "doc -> '$.a.b[2].c', "
        "doc ->> '$.a.b[2].c', "
        "json_extract_path(doc, 'a'), "
        "json_extract_path_text(doc, 'a') "
        "FROM json_t ORDER BY id",
    ),
    (
        "json_inspect_1arg_and_2arg",
        "SELECT id, "
        "json_type(doc), "
        "json_type(doc, '$.a.b[2].c'), "
        "json_array_length(arr), "
        "json_array_length(doc, '$.a.b'), "
        "json_exists(doc, '$.a.b[2].c'), "
        "json_exists(doc, '$') "
        "FROM json_t ORDER BY id",
    ),
    (
        "json_quoted_unicode_and_depth16",
        f"SELECT id, "
        f"json_extract_string(doc, '$.\"a/b\"'), "
        f"json_extract_string(doc, '$.a.b'), "
        f"json_extract_string(doc, 'a.b'), "
        f"json_extract_string(doc, '$.\u96ea'), "
        f"json_extract_string(doc, '{_DEEP16_PATH}'), "
        f"json_extract(doc, '$') "
        f"FROM json_t ORDER BY id",
    ),
)

UNSUPPORTED_JSON_QUERIES: tuple[tuple[str, str], ...] = (
    ("ptr_root_empty", "SELECT id, json_extract(doc, '') FROM json_t ORDER BY id"),
    ("ptr_empty_key", "SELECT id, json_extract(doc, '/') FROM json_t ORDER BY id"),
    ("ptr_nested", "SELECT id, json_extract(doc, '/a/b/2/c') FROM json_t ORDER BY id"),
    ("ptr_index_zero", "SELECT id, json_extract(doc, '/0') FROM json_t ORDER BY id"),
    ("ptr_escape_slash", "SELECT id, json_extract_string(doc, '/a~1b') FROM json_t ORDER BY id"),
    ("ptr_escape_tilde", "SELECT id, json_extract_string(doc, '/m~0n') FROM json_t ORDER BY id"),
    ("ptr_json_type", "SELECT id, json_type(doc, '/0') FROM json_t ORDER BY id"),
    ("ptr_json_array_len", "SELECT id, json_array_length(doc, '/a/b') FROM json_t ORDER BY id"),
    ("ptr_json_exists", "SELECT id, json_exists(doc, '/0') FROM json_t ORDER BY id"),
    ("dyn_path_extract", "SELECT id, json_extract(doc, p) FROM json_t ORDER BY id"),
    ("dyn_path_extract_str", "SELECT id, json_extract_string(doc, p) FROM json_t ORDER BY id"),
    ("int_idx_extract", "SELECT id, doc -> 0 FROM json_t ORDER BY id"),
    ("int_idx_extract_str", "SELECT id, doc ->> 0 FROM json_t ORDER BY id"),
    ("neg_int_idx", "SELECT id, doc -> -1 FROM json_t ORDER BY id"),
    ("list_path_extract", "SELECT id, json_extract(doc, ['$.a', '$.0']) FROM json_t ORDER BY id"),
    ("wildcard_path", "SELECT id, json_extract(doc, '$.a.*') FROM json_t ORDER BY id"),
    ("neg_bracket_idx", "SELECT id, json_extract(doc, '$.a.b[-1]') FROM json_t ORDER BY id"),
    ("end_rel_bracket_idx", "SELECT id, json_extract(doc, '$.a.b[#-1]') FROM json_t ORDER BY id"),
    ("recursive_descent", "SELECT id, json_extract(doc, '$..b') FROM json_t ORDER BY id"),
    ("depth_17_path", f"SELECT id, json_extract_string(doc, '{_DEEP17_PATH}') FROM json_t ORDER BY id"),
    ("unrooted_dquoted", "SELECT id, json_extract_string(doc, '\"a\"') FROM json_t ORDER BY id"),
    ("unrooted_squoted", "SELECT id, json_extract_string(doc, '''a''') FROM json_t ORDER BY id"),
    ("rooted_squoted", "SELECT id, json_extract_string(doc, '$.''a''') FROM json_t ORDER BY id"),
)


def _fetchnumpy_exact(con: Any, sql: str) -> dict[str, tuple[Any, list[Any]]]:
    cols = con.execute(sql).fetchnumpy()
    return {k: (v.dtype, v.astype("int64").tolist()) for k, v in cols.items()}


def test_cpu_duckdb_reference_queries_valid() -> None:
    """Pure CPU DuckDB 1.3.0 sanity check covering every SQL query and exception in this suite."""
    with duckdb.connect(config={"threads": "2"}) as con:
        con.execute("SET TimeZone='UTC'")
        _build_strptime_table(con)
        _build_json_table(con)
        for name, sql in (
            NATIVE_STRPTIME_QUERIES
            + UNSUPPORTED_STRPTIME_QUERIES
            + NATIVE_JSON_QUERIES
            + UNSUPPORTED_JSON_QUERIES
        ):
            rows = con.execute(sql).fetchall()
            assert len(rows) > 0, (name, sql)
        for name, sql in NATIVE_STRPTIME_NS_QUERIES:
            cols = _fetchnumpy_exact(con, sql)
            assert len(cols) > 0, (name, sql)
        with pytest.raises(duckdb.InvalidInputException):
            con.execute(
                "SELECT id, strptime(s, ['%Y/%m/%d', '%Y-%m-%d']) FROM strp_t WHERE id = 9"
            ).fetchall()
        with pytest.raises(duckdb.ConversionException):
            con.execute(
                "SELECT id, strptime(s_edge, ['%Y-%m-%d', '%Y-%m-%j']) FROM strp_t WHERE id = 1"
            ).fetchall()
        with pytest.raises(duckdb.ConversionException):
            con.execute(
                "SELECT id, strptime(s_edge, ['%Y-%m-%d', '%Y/%m/%d %H:%M:%S.%n', '2500-01-01']) "
                "FROM strp_t WHERE id = 8"
            ).fetchall()


@pytest.mark.parametrize("disabled", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("tz", ["UTC", "America/New_York"])
def test_multi_format_strptime_native_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: bool, tz: str
) -> None:
    device = _gpu_device()
    if not device:
        pytest.skip("Native GPU required")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    db = tmp_path / f"strp_{tz.replace('/', '_')}.duckdb"
    with duckdb.connect(str(db), config={"threads": "2"}) as cpu:
        cpu.execute(f"SET TimeZone='{tz}'")
        _build_strptime_table(cpu)
        exp_rows = {name: cpu.execute(sql).fetchall() for name, sql in NATIVE_STRPTIME_QUERIES}
        exp_ns = {name: _fetchnumpy_exact(cpu, sql) for name, sql in NATIVE_STRPTIME_NS_QUERIES}
        exp_try_coal = [
            cpu.execute(
                "SELECT id, TRY(COALESCE(strptime(s, ['%Y/%m/%d', '%Y-%m-%d']), TIMESTAMP '2000-01-01')) "
                "FROM strp_t WHERE id = ?",
                [r[0]],
            ).fetchone()
            for r in cpu.execute("SELECT id FROM strp_t ORDER BY id").fetchall()
        ]
        exp_try_coal_range = [
            cpu.execute(
                "SELECT id, TRY(COALESCE(strptime(s_edge, ['%Y-%m-%d', '%Y-%m-%j']), TIMESTAMP '2000-01-01')) "
                "FROM strp_t WHERE id = ?",
                [r[0]],
            ).fetchone()
            for r in cpu.execute("SELECT id FROM strp_t ORDER BY id").fetchall()
        ]

    with tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute(f"SET TimeZone='{tz}'")
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for name, sql in NATIVE_STRPTIME_QUERIES:
            actual = gpu.execute(sql).fetchall()
            _assert_gpu_native_zero_host(gpu, f"{name}[tz={tz},DS={int(disabled)}]")
            assert actual == exp_rows[name], (name, tz, actual, exp_rows[name])

        for name, sql in NATIVE_STRPTIME_NS_QUERIES:
            actual_ns = _fetchnumpy_exact(gpu, sql)
            _assert_gpu_native_zero_host(gpu, f"{name}[tz={tz},DS={int(disabled)}]")
            assert actual_ns == exp_ns[name], (name, tz)

        actual_coal = gpu.execute(
            "SELECT id, TRY(COALESCE(strptime(s, ['%Y/%m/%d', '%Y-%m-%d']), TIMESTAMP '2000-01-01')) "
            "FROM strp_t ORDER BY id"
        ).fetchall()
        _assert_gpu_native_zero_host(gpu, f"try_coalesce[tz={tz},DS={int(disabled)}]")
        assert actual_coal == exp_try_coal

        actual_coal_range = gpu.execute(
            "SELECT id, TRY(COALESCE(strptime(s_edge, ['%Y-%m-%d', '%Y-%m-%j']), TIMESTAMP '2000-01-01')) "
            "FROM strp_t ORDER BY id"
        ).fetchall()
        _assert_gpu_native_zero_host(gpu, f"try_coalesce_range[tz={tz},DS={int(disabled)}]")
        assert actual_coal_range == exp_try_coal_range

        # Strict syntactic mismatch raises InvalidInputException; strict syntactic-match + range/calendar
        # failure exits early and raises ConversionException without consulting later formats.
        with pytest.raises(duckdb.InvalidInputException):
            gpu.execute(
                "SELECT id, strptime(s, ['%Y/%m/%d', '%Y-%m-%d']) FROM strp_t WHERE id = 9"
            ).fetchall()
        with pytest.raises(duckdb.ConversionException):
            gpu.execute(
                "SELECT id, strptime(s_edge, ['%Y-%m-%d', '%Y-%m-%j']) FROM strp_t WHERE id = 1"
            ).fetchall()
        with pytest.raises(duckdb.ConversionException):
            gpu.execute(
                "SELECT id, strptime(s_edge, ['%Y-%m-%d', '%Y/%m/%d %H:%M:%S.%n', '2500-01-01']) "
                "FROM strp_t WHERE id = 8"
            ).fetchall()


@pytest.mark.parametrize("disabled", [False, True], ids=["DS0", "DS1"])
def test_strptime_unsupported_formats_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: bool
) -> None:
    device = _gpu_device()
    if not device:
        pytest.skip("Native GPU required")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    db = tmp_path / "strp_unsup.duckdb"
    with duckdb.connect(str(db), config={"threads": "2"}) as cpu:
        cpu.execute("SET TimeZone='UTC'")
        _build_strptime_table(cpu)
        expected = {name: cpu.execute(sql).fetchall() for name, sql in UNSUPPORTED_STRPTIME_QUERIES}

    with tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu_strict:
        gpu_strict.execute("SET TimeZone='UTC'")
        gpu_strict.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for name, sql in UNSUPPORTED_STRPTIME_QUERIES:
            with pytest.raises(duckdb.NotImplementedException):
                gpu_strict.execute(sql).fetchall()

    with tenzza.connect(
        str(db), mode="auto", device=device, read_only=True, cpu_threads=2
    ) as gpu_auto:
        gpu_auto.execute("SET TimeZone='UTC'")
        gpu_auto.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for name, sql in UNSUPPORTED_STRPTIME_QUERIES:
            actual = gpu_auto.execute(sql).fetchall()
            st = tenzza.status(gpu_auto)
            assert _extract_host_scalar_rows(st) == 0, (name, st)
            assert actual == expected[name], (name, actual, expected[name])


@pytest.mark.parametrize("disabled", [False, True], ids=["DS0", "DS1"])
def test_json_supported_native_and_unsupported_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: bool
) -> None:
    device = _gpu_device()
    if not device:
        pytest.skip("Native GPU required")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    db = tmp_path / "json_admit.duckdb"
    with duckdb.connect(str(db), config={"threads": "2"}) as cpu:
        _build_json_table(cpu)
        exp_native = {name: cpu.execute(sql).fetchall() for name, sql in NATIVE_JSON_QUERIES}
        exp_unsup = {name: cpu.execute(sql).fetchall() for name, sql in UNSUPPORTED_JSON_QUERIES}

    with tenzza.connect(
        str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    ) as gpu_strict:
        gpu_strict.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for name, sql in NATIVE_JSON_QUERIES:
            actual = gpu_strict.execute(sql).fetchall()
            _assert_gpu_native_zero_host(gpu_strict, f"{name}[DS={int(disabled)}]")
            assert actual == exp_native[name], (name, actual, exp_native[name])

        for name, sql in UNSUPPORTED_JSON_QUERIES:
            with pytest.raises(duckdb.NotImplementedException):
                gpu_strict.execute(sql).fetchall()

    with tenzza.connect(
        str(db), mode="auto", device=device, read_only=True, cpu_threads=2
    ) as gpu_auto:
        gpu_auto.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for name, sql in UNSUPPORTED_JSON_QUERIES:
            actual = gpu_auto.execute(sql).fetchall()
            st = tenzza.status(gpu_auto)
            assert _extract_host_scalar_rows(st) == 0, (name, st)
            assert actual == exp_unsup[name], (name, actual, exp_unsup[name])
