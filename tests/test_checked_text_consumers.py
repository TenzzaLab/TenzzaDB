# SPDX-License-Identifier: Apache-2.0
"""Regression tests for SQL TRY over strict VARCHAR casts with NULL-consuming parents."""

from __future__ import annotations

import datetime
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_REPRO_SETUP = """
CREATE TABLE repro AS
SELECT
    i::INTEGER AS i,
    CASE i % 8
        WHEN 0 THEN NULL
        WHEN 1 THEN 'bad'
        WHEN 2 THEN '1'
        WHEN 3 THEN '2 days'
        WHEN 4 THEN '10'
        WHEN 5 THEN '2001-01-01'
        WHEN 6 THEN '2147483647'
        ELSE '-1'
    END AS s,
    CASE i % 3
        WHEN 0 THEN TRUE
        WHEN 1 THEN FALSE
        ELSE NULL
    END AS b,
    CASE i % 2
        WHEN 0 THEN INTERVAL '1 day'
        ELSE INTERVAL '3 days'
    END AS iv,
    CASE i % 6
        WHEN 0 THEN NULL
        WHEN 1 THEN '7'
        WHEN 2 THEN 'bad'
        WHEN 3 THEN '2020-02-02'
        WHEN 4 THEN '-5'
        ELSE '100'
    END AS t,
    CASE i % 3
        WHEN 0 THEN NULL
        WHEN 1 THEN 50
        ELSE 70
    END::INTEGER AS a,
    CASE i % 3
        WHEN 0 THEN TRUE
        WHEN 1 THEN FALSE
        ELSE NULL
    END AS c,
    CASE i % 3
        WHEN 0 THEN DATE '2020-01-31'
        WHEN 1 THEN NULL
        ELSE DATE '2021-06-15'
    END AS d,
    CASE WHEN i % 3 = 1 THEN -1 WHEN i % 6 = 0 THEN 49 ELSE 65 END::INTEGER AS bad_code,
    CASE WHEN i % 2 = 0 THEN 9223372036854775807 ELSE 10 END::BIGINT AS a_big
FROM range(48) r(i);
"""

_INTERVAL_ERR_SETUP = """
CREATE TABLE iv_err AS
SELECT
    i::INTEGER AS i,
    CASE i % 8
        WHEN 0 THEN NULL
        WHEN 1 THEN 'invalid'
        WHEN 2 THEN '2 days'
        WHEN 3 THEN '2147483648 days'
        WHEN 4 THEN '2147483647 days 1 day'
        WHEN 5 THEN '1:02:03'
        WHEN 6 THEN '999999999999999999999999 seconds'
        ELSE ''
    END AS s,
    CASE i % 2
        WHEN 0 THEN INTERVAL '1 day'
        ELSE INTERVAL '5 days'
    END AS iv,
    CASE i % 2
        WHEN 0 THEN DATE '2020-01-31'
        ELSE NULL
    END AS d
FROM range(32) r(i);
"""

_EXT_TYPES_SETUP = """
CREATE TABLE ext_t AS
SELECT
    i::INTEGER AS i,
    CASE i % 4
        WHEN 0 THEN NULL
        WHEN 1 THEN 'bad'
        WHEN 2 THEN '12:34:56'
        ELSE '01:02:03'
    END AS s_time,
    CASE i % 4
        WHEN 0 THEN NULL
        WHEN 1 THEN 'bad-uuid'
        WHEN 2 THEN '00000000-0000-0000-0000-000000000002'
        ELSE '12345678-1234-5678-1234-567812345678'
    END AS s_uuid,
    CASE i % 4
        WHEN 0 THEN NULL
        WHEN 1 THEN 'not-a-ts'
        WHEN 2 THEN '2022-03-04 05:06:07.123456789'
        ELSE '1999-12-31 23:59:59'
    END AS s_ts_ns,
    CASE i % 4
        WHEN 0 THEN NULL
        WHEN 1 THEN '\\xZZ'
        WHEN 2 THEN '\\x41'
        ELSE 'ok'
    END AS s_blob,
    CASE i % 4
        WHEN 0 THEN NULL
        WHEN 1 THEN '-5'
        WHEN 2 THEN '100'
        ELSE '18446744073709551616'
    END AS s_u128,
    CASE i % 4
        WHEN 0 THEN NULL
        WHEN 1 THEN 'bad'
        WHEN 2 THEN '12.34'
        ELSE '-50.25'
    END AS s_dec,
    CASE i % 4
        WHEN 0 THEN NULL
        WHEN 1 THEN 'maybe'
        WHEN 2 THEN 'true'
        ELSE 'false'
    END AS s_bool,
    CASE i % 4
        WHEN 0 THEN NULL
        WHEN 1 THEN 'bad'
        WHEN 2 THEN '2023-05-06'
        ELSE '1999-01-02'
    END AS s_date
FROM range(32) r(i);
"""

# Exact 11 proven-bug expressions from the repro (7 integer + 4 interval).
_PROVEN_BUG_EXPRS = (
    "TRY(greatest(s::integer, 42))",
    "TRY(least(s::integer, 42))",
    "TRY(hash(s::integer))",
    "TRY(concat(s::integer::varchar, '!'))",
    "TRY(coalesce(s::integer + 1, 42))",
    "TRY(s::integer IS DISTINCT FROM 42)",
    "TRY((s::int > 0) OR b)",
    "TRY(hash(s::interval))",
    "TRY(least(day(s::interval), 1))",
    "TRY(greatest(s::interval, iv))",
    "TRY(concat((s::interval)::varchar, '!'))",
)

# General multi-argument NULL consumers, eager vs lazy logicals, overflow, chains,
# short-circuit guards, TRY_CAST separation, and nested inner TRY.
_GENERAL_CONSUMER_EXPRS = (
    "TRY(greatest(s::integer, t::integer, 42))",
    "TRY(least(s::integer, t::integer, 42))",
    "TRY(greatest(s::integer + 1, 42))",
    "TRY(hash(s::integer, t::date))",
    "TRY(concat_ws(',', s::integer::varchar, t::integer::varchar, '!'))",
    "TRY(NULLIF(1, s::integer))",
    "TRY(1 IN (s::integer, 1))",
    "TRY(5 BETWEEN s::integer AND 10)",
    "TRY(s::integer IS NOT DISTINCT FROM 42)",
    "TRY((s::integer > 0) AND b)",
    "TRY(b OR (s::integer > 0))",
    "TRY(greatest((s::integer::varchar)::bigint, 42))",
    "TRY(coalesce(a, s::integer, 42))",
    "TRY(coalesce(s::integer, t::integer))",
    "TRY(coalesce(s::date, t::date))",
    "TRY(coalesce(s::integer, t::integer, 42))",
    "TRY(coalesce(s::integer + 1, t::integer, 42))",
    "TRY(CASE WHEN c THEN s::integer ELSE 42 END)",
    "TRY(CASE WHEN c THEN 42 ELSE s::integer END)",
    "TRY(CASE WHEN s::integer > 0 THEN 1 ELSE 2 END)",
    "TRY(CASE WHEN c THEN 1 WHEN s::integer > 0 THEN 2 ELSE 3 END)",
    "TRY(CASE WHEN b OR (s::integer > 0) THEN 1 ELSE 2 END)",
    "TRY(CASE WHEN b AND (s::integer > 0) THEN 1 ELSE 2 END)",
    "TRY(greatest(coalesce(a, s::integer), 42))",
    "TRY(hash(CASE WHEN c THEN s::integer ELSE 42 END))",
    "TRY(CASE WHEN c THEN (chr(bad_code) || '1')::integer ELSE 42 END)",
    "TRY(CASE WHEN a IS NOT NULL THEN 10 WHEN a_big + 1 > 0 THEN s::integer ELSE 42 END)",
    "TRY(greatest(TRY_CAST(s AS INTEGER), 42))",
    "TRY(coalesce(TRY_CAST(s AS INTEGER) + 1, 42))",
    "TRY(TRY_CAST(s AS INTEGER) IS DISTINCT FROM 42)",
    "TRY(greatest(TRY(s::integer), 42))",
    "TRY(coalesce(TRY(s::integer), t::integer, 42))",
)

_INTERVAL_ERR_EXPRS = (
    "TRY(greatest(TRY_CAST(s AS INTERVAL), iv))::VARCHAR",
    "TRY(hash(TRY_CAST(s AS INTERVAL)))",
    "TRY(concat((TRY_CAST(s AS INTERVAL))::VARCHAR, '!'))",
    "TRY(least(day(TRY_CAST(s AS INTERVAL)), 1))",
    "TRY(coalesce(TRY_CAST(s AS INTERVAL), iv))::VARCHAR",
    "TRY(greatest(s::INTERVAL, iv))::VARCHAR",
    "TRY(hash(s::INTERVAL))",
    "TRY(concat((s::INTERVAL)::VARCHAR, '!'))",
    "TRY(coalesce(d + s::INTERVAL, TIMESTAMP '2021-02-03'))",
    "TRY(coalesce(d + TRY_CAST(s AS INTERVAL), TIMESTAMP '2021-02-03'))",
)

_EXT_TYPE_EXPRS = (
    "TRY(greatest(s_time::TIME, TIME '10:00:00'))",
    "TRY(hash(s_time::TIME))",
    "TRY(coalesce(s_time::TIME, TIME '10:00:00'))",
    "TRY(greatest(s_uuid::UUID, UUID '00000000-0000-0000-0000-000000000001'))",
    "TRY(hash(s_uuid::UUID))",
    "TRY(coalesce(s_uuid::UUID, UUID '00000000-0000-0000-0000-000000000001'))",
    "TRY(greatest(s_ts_ns::TIMESTAMP_NS, TIMESTAMP_NS '2020-01-01 00:00:00'))",
    "TRY(hash(s_ts_ns::TIMESTAMP_NS))",
    "TRY(coalesce(s_ts_ns::TIMESTAMP_NS, TIMESTAMP_NS '2020-01-01 00:00:00'))",
    "TRY(greatest(s_blob::BLOB, '\\x01'::BLOB))",
    "TRY(hash(s_blob::BLOB))",
    "TRY(coalesce(s_blob::BLOB, '\\x01'::BLOB))",
    "TRY(greatest(s_u128::UHUGEINT, 42::UHUGEINT))",
    "TRY(hash(s_u128::UHUGEINT))",
    "TRY(coalesce(s_u128::UHUGEINT, 42::UHUGEINT))",
    "TRY(greatest(s_dec::DECIMAL(10, 2), 42.50::DECIMAL(10, 2)))",
    "TRY(greatest(s_dec::DOUBLE, 42.5::DOUBLE))",
    "TRY(greatest(s_bool::BOOLEAN, FALSE))",
    "TRY(greatest(s_date::DATE, DATE '2020-01-01'))",
    "TRY(concat(s_date::DATE::VARCHAR, '!'))",
)


_EAGER_OR_EXPR = "TRY(b OR (s::integer > 0))"
_EAGER_OR_ORACLE = (
    "CASE WHEN s IS NOT NULL AND try_cast(s AS INTEGER) IS NULL "
    "THEN NULL ELSE b OR (try_cast(s AS INTEGER) > 0) END"
)
_STRICT_INTERVAL_CAST_SQL = "SELECT greatest(s::interval, iv) FROM repro WHERE i % 5 <> 4"

# Host-sourced / host-guarded expressions that must preserve pre-extraction
# masked-host scope, exact host accounting, and connection health under strict
# TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1 checking.
_HOST_NFC_EXPR = "TRY(coalesce(cast(nfc_normalize(s) as integer), -1))"
_HOST_NFC_INACTIVE_CASE_EXPR = (
    "TRY(CASE WHEN i % 100 = 99 THEN coalesce(cast(nfc_normalize(s) as integer), -1) ELSE 99 END)"
)
_HOST_NFC_SHORT_CIRCUIT_COALESCE_EXPR = (
    "TRY(coalesce(a, cast(nfc_normalize(s) as integer), -1))"
)
_HOST_LEV_EXPR = (
    "TRY(coalesce(cast((levenshtein(s, '1')::varchar || "
    "CASE WHEN s = 'bad' THEN 'x' ELSE '' END) as integer), -1))"
)
_HOST_LEV_INACTIVE_CASE_EXPR = (
    "TRY(CASE WHEN i % 100 = 99 THEN coalesce(cast((levenshtein(s, '1')::varchar || "
    "CASE WHEN s = 'bad' THEN 'x' ELSE '' END) as integer), -1) ELSE 99 END)"
)
_HOST_GUARD_CASE_EXPR = (
    "TRY(CASE WHEN nfc_normalize(s) = '1' THEN greatest(t::integer, 42) ELSE -1 END)"
)

# Wide native COALESCE (>16 native prefix args before a checked text cast) must
# retain native GPU scope with zero host_scalar_rows.
_WIDE_INT_COALESCE_EXPR = (
    "TRY(coalesce("
    + ", ".join(f"CASE WHEN i % 100 = {50 + k} THEN a END" for k in range(1, 18))
    + ", a, s::integer, 42))"
)
_WIDE_IV_COALESCE_EXPR = (
    "TRY(coalesce("
    + ", ".join(f"CASE WHEN i % 100 = {50 + k} THEN iv END" for k in range(1, 18))
    + ", s::interval, iv))::VARCHAR"
)


def _cpu_rowwise_oracle(cpu, table: str, expr: str, row_ids: list[int]) -> list[tuple[int, object]]:
    """Evaluate one row per independent CPU DuckDB 1.3.0 query to avoid cast hoisting/TRY replay."""
    out: list[tuple[int, object]] = []
    for rid in row_ids:
        val = cpu.execute(f"SELECT {expr} FROM {table} WHERE i = {rid}").fetchone()[0]
        out.append((rid, val))
    return out


def _assert_native_zero_host(gpu, sql: str) -> list[tuple[object, ...]]:
    rows = gpu.execute(sql).fetchall()
    status = tenzza.status(gpu)
    assert status["selected_engine"] == "tenzza", (sql, status)
    assert status["cpu_fallback_executions"] == 0, (sql, status)
    assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""), (
        sql,
        status,
    )
    return rows


def _assert_gpu_host_scope(
    gpu, sql: str, *, expect_host_rows: bool
) -> list[tuple[object, ...]]:
    rows = gpu.execute(sql).fetchall()
    status = tenzza.status(gpu)
    assert status["selected_engine"] == "tenzza", (sql, status)
    assert status["cpu_fallback_executions"] == 0, (sql, status)
    has_host = bool(re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""))
    assert has_host == expect_host_rows, (sql, expect_host_rows, status)
    return rows


@pytest.fixture(scope="module")
def checked_text_db_and_oracles(tmp_path_factory):
    db_path = str(tmp_path_factory.mktemp("checked_text_consumers") / "checked.duckdb")
    repro_all_ids = list(range(48))
    repro_filtered_ids = [i for i in repro_all_ids if i % 5 != 4]
    assert len(repro_filtered_ids) == 39
    iv_ids = list(range(32))
    ext_ids = list(range(32))

    with duckdb.connect(db_path, config={"threads": 2}) as cpu:
        cpu.execute(_REPRO_SETUP)
        cpu.execute(_INTERVAL_ERR_SETUP)
        cpu.execute(_EXT_TYPES_SETUP)

        proven_filtered = {
            expr: _cpu_rowwise_oracle(cpu, "repro", expr, repro_filtered_ids)
            for expr in _PROVEN_BUG_EXPRS
        }
        proven_unfiltered = {
            expr: _cpu_rowwise_oracle(cpu, "repro", expr, repro_all_ids)
            for expr in _PROVEN_BUG_EXPRS
        }
        general_filtered: dict[str, list[tuple[int, object]]] = {}
        for expr in _GENERAL_CONSUMER_EXPRS:
            if expr == _EAGER_OR_EXPR:
                # DuckDB 1.3.0 single-row WHERE i = 1 TRY replay has a known bug on
                # TRY(b OR (s::integer > 0)) for ('bad', FALSE); use an explicit
                # independent nonthrowing oracle and cross-check with ordered vector
                # projection on CPU DuckDB.
                oracle_rows = cpu.execute(
                    f"SELECT i, {_EAGER_OR_ORACLE} FROM repro WHERE i % 5 <> 4 ORDER BY i"
                ).fetchall()
                vector_rows = cpu.execute(
                    f"SELECT i, {_EAGER_OR_EXPR} FROM repro WHERE i % 5 <> 4 ORDER BY i"
                ).fetchall()
                assert oracle_rows == vector_rows, (oracle_rows, vector_rows)
                general_filtered[expr] = oracle_rows
            else:
                general_filtered[expr] = _cpu_rowwise_oracle(cpu, "repro", expr, repro_filtered_ids)
        iv_expected = {
            expr: _cpu_rowwise_oracle(cpu, "iv_err", expr, iv_ids)
            for expr in _INTERVAL_ERR_EXPRS
        }
        ext_expected = {
            expr: _cpu_rowwise_oracle(cpu, "ext_t", expr, ext_ids)
            for expr in _EXT_TYPE_EXPRS
        }
        host_nfc_filtered = _cpu_rowwise_oracle(cpu, "repro", _HOST_NFC_EXPR, repro_filtered_ids)
        host_nfc_bad = _cpu_rowwise_oracle(
            cpu, "repro", _HOST_NFC_EXPR, [i for i in repro_all_ids if i % 8 == 1]
        )
        host_lev_filtered = _cpu_rowwise_oracle(cpu, "repro", _HOST_LEV_EXPR, repro_filtered_ids)
        host_guard_case_filtered = _cpu_rowwise_oracle(
            cpu, "repro", _HOST_GUARD_CASE_EXPR, repro_filtered_ids
        )
        wide_int_coalesce_filtered = _cpu_rowwise_oracle(
            cpu, "repro", _WIDE_INT_COALESCE_EXPR, repro_filtered_ids
        )
        wide_iv_coalesce_filtered = _cpu_rowwise_oracle(
            cpu, "repro", _WIDE_IV_COALESCE_EXPR, repro_filtered_ids
        )

        # Sanity-check key semantic distinctions directly on the CPU oracle:
        # 1) Genuine NULL (i=0) vs conversion error (i=1, 'bad') vs overflow (i=6, '2147483647')
        assert proven_unfiltered["TRY(greatest(s::integer, 42))"][0] == (0, 42)
        assert proven_unfiltered["TRY(greatest(s::integer, 42))"][1] == (1, None)
        assert proven_unfiltered["TRY(coalesce(s::integer + 1, 42))"][0] == (0, 42)
        assert proven_unfiltered["TRY(coalesce(s::integer + 1, 42))"][1] == (1, None)
        assert proven_unfiltered["TRY(coalesce(s::integer + 1, 42))"][6] == (6, None)
        assert proven_unfiltered["TRY(s::integer IS DISTINCT FROM 42)"][0] == (0, True)
        assert proven_unfiltered["TRY(s::integer IS DISTINCT FROM 42)"][1] == (1, None)
        assert proven_unfiltered["TRY((s::int > 0) OR b)"][0] == (0, True)
        assert proven_unfiltered["TRY((s::int > 0) OR b)"][1] == (1, None)
        assert proven_unfiltered["TRY((s::int > 0) OR b)"][9] == (9, None)  # s='bad', b=TRUE
        eager_or_map = dict(general_filtered[_EAGER_OR_EXPR])
        assert eager_or_map[0] is True  # s=NULL, b=TRUE
        assert eager_or_map[1] is None  # s='bad', b=FALSE
        assert eager_or_map[17] is None  # s='bad', b=NULL
        assert eager_or_map[33] is None  # s='bad', b=TRUE
        # 2) Short-circuit CASE WHEN vs eager top-level OR:
        #    i=33 has i%8=1 (s='bad'), i%3=0 (b=TRUE), and i%5=3 (survives WHERE i%5<>4).
        assert dict(proven_filtered["TRY((s::int > 0) OR b)"])[33] is None
        assert dict(general_filtered["TRY(CASE WHEN b OR (s::integer > 0) THEN 1 ELSE 2 END)"])[33] == 1
        # 3) Guard short-circuit protects overflowing second WHEN (i=2: a=70, a_big=INT64_MAX)
        #    while live overflowing second WHEN nulls outer TRY (i=0: a=NULL, a_big=INT64_MAX).
        guard_ovf = dict(
            general_filtered["TRY(CASE WHEN a IS NOT NULL THEN 10 WHEN a_big + 1 > 0 THEN s::integer ELSE 42 END)"]
        )
        assert guard_ovf[2] == 10 and guard_ovf[0] is None
        # 4) Inner TRY turns cast error into genuine NULL consumed by outer greatest.
        assert dict(general_filtered["TRY(greatest(TRY(s::integer), 42))"])[1] == 42
        # 4b) Direct two-argument COALESCE with checked text cast in final arm:
        #     genuine NULL + bad tail -> NULL; valid head + bad tail -> lazy short-circuit;
        #     bad head + valid tail -> NULL (error must not fall back).
        coal_int = dict(general_filtered["TRY(coalesce(s::integer, t::integer))"])
        assert coal_int[0] is None  # s=NULL, t=NULL
        assert coal_int[1] is None  # s='bad', t='7'
        assert coal_int[2] == 1  # s='1', t='bad' (lazy unused bad tail)
        assert coal_int[8] is None  # s=NULL, t='bad'
        assert coal_int[16] == -5  # s=NULL, t='-5'
        coal_date = dict(general_filtered["TRY(coalesce(s::date, t::date))"])
        assert coal_date[0] is None  # s=NULL, t=NULL
        assert coal_date[5] == datetime.date(2001, 1, 1)  # s='2001-01-01', t='100' (lazy unused bad tail)
        assert coal_date[8] is None  # s=NULL, t='bad'
        assert coal_date[33] is None  # s='bad', t='2020-02-02'
        # 5) Interval syntax error (i=1) vs numeric overflow (i=3) under TRY_CAST vs strict CAST.
        assert iv_expected["TRY(greatest(TRY_CAST(s AS INTERVAL), iv))::VARCHAR"][0] == (0, "1 day")
        assert iv_expected["TRY(greatest(TRY_CAST(s AS INTERVAL), iv))::VARCHAR"][1] == (1, "5 days")
        assert iv_expected["TRY(greatest(TRY_CAST(s AS INTERVAL), iv))::VARCHAR"][3] == (3, None)
        assert iv_expected["TRY(greatest(s::INTERVAL, iv))::VARCHAR"][0] == (0, "1 day")
        assert iv_expected["TRY(greatest(s::INTERVAL, iv))::VARCHAR"][1] == (1, None)
        assert iv_expected["TRY(greatest(s::INTERVAL, iv))::VARCHAR"][3] == (3, None)
        assert dict(iv_expected["TRY(coalesce(d + TRY_CAST(s AS INTERVAL), TIMESTAMP '2021-02-03'))"])[1] is not None
        assert dict(iv_expected["TRY(coalesce(d + s::INTERVAL, TIMESTAMP '2021-02-03'))"])[1] is None
        # 6) Host-sourced / host-guarded / wide COALESCE semantic sanity checks.
        assert dict(host_nfc_filtered)[0] == -1 and dict(host_nfc_filtered)[1] is None
        assert dict(host_nfc_filtered)[2] == 1
        assert len(host_nfc_bad) == 6 and all(v is None for _, v in host_nfc_bad)
        assert dict(host_lev_filtered)[0] == -1 and dict(host_lev_filtered)[1] is None
        assert dict(host_lev_filtered)[2] == 0
        assert dict(host_guard_case_filtered)[0] == -1 and dict(host_guard_case_filtered)[2] is None
        assert dict(host_guard_case_filtered)[18] == 42
        assert dict(wide_int_coalesce_filtered)[0] == 42
        assert dict(wide_int_coalesce_filtered)[1] == 50
        assert dict(wide_int_coalesce_filtered)[33] is None
        assert dict(wide_iv_coalesce_filtered)[0] == "1 day"
        assert dict(wide_iv_coalesce_filtered)[1] is None
        assert dict(wide_iv_coalesce_filtered)[3] == "2 days"

        # Verify strict casts OUTSIDE user SQL TRY still throw exact DuckDB exceptions on CPU.
        strict_checks = (
            ("SELECT greatest(s::integer, 42) FROM repro WHERE i % 5 <> 4", duckdb.ConversionException),
            ("SELECT TRY_CAST(s AS INTERVAL) FROM iv_err WHERE i = 3", duckdb.InvalidInputException),
            ("SELECT TRY_CAST(s AS INTERVAL) FROM iv_err WHERE i = 4", duckdb.OutOfRangeException),
            ("SELECT greatest(s_time::TIME, TIME '10:00:00') FROM ext_t", duckdb.ConversionException),
            ("SELECT greatest(s_uuid::UUID, UUID '00000000-0000-0000-0000-000000000001') FROM ext_t",
             duckdb.ConversionException),
        )
        for sql, exc_type in strict_checks:
            with pytest.raises(exc_type):
                cpu.execute(sql).fetchall()
        with pytest.raises(duckdb.ConversionException):
            cpu.execute(_STRICT_INTERVAL_CAST_SQL).fetchall()

    return {
        "db_path": db_path,
        "proven_filtered": proven_filtered,
        "proven_unfiltered": proven_unfiltered,
        "general_filtered": general_filtered,
        "iv_expected": iv_expected,
        "ext_expected": ext_expected,
        "host_nfc_filtered": host_nfc_filtered,
        "host_nfc_bad": host_nfc_bad,
        "host_lev_filtered": host_lev_filtered,
        "host_guard_case_filtered": host_guard_case_filtered,
        "wide_int_coalesce_filtered": wide_int_coalesce_filtered,
        "wide_iv_coalesce_filtered": wide_iv_coalesce_filtered,
        "strict_checks": strict_checks,
    }


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
@pytest.mark.parametrize("strict_env", [False, True], ids=["default_env", "strict_env"])
def test_checked_text_null_consumers_native(checked_text_db_and_oracles, monkeypatch, disabled, strict_env):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    if strict_env:
        monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    else:
        monkeypatch.delenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", raising=False)

    data = checked_text_db_and_oracles
    with tenzza.connect(
        data["db_path"],
        device=device,
        mode="gpu",
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")

        # 1. Exact 11 proven-bug queries on filtered (39 rows) and unfiltered (48 rows) repro table.
        for expr, expected in data["proven_filtered"].items():
            sql = f"SELECT i, {expr} FROM repro WHERE i % 5 <> 4 ORDER BY i"
            actual = _assert_native_zero_host(gpu, sql)
            assert actual == expected, (expr, disabled, strict_env)

        for expr, expected in data["proven_unfiltered"].items():
            sql = f"SELECT i, {expr} FROM repro ORDER BY i"
            actual = _assert_native_zero_host(gpu, sql)
            assert actual == expected, (expr, disabled, strict_env)

        # Edge masks: empty filter and all-failing active rows.
        for expr in (
            "TRY(greatest(s::integer, 42))",
            "TRY(concat((s::interval)::varchar, '!'))",
        ):
            assert _assert_native_zero_host(
                gpu, f"SELECT i, {expr} FROM repro WHERE 1 = 0 ORDER BY i"
            ) == []
            all_bad = _assert_native_zero_host(
                gpu, f"SELECT i, {expr} FROM repro WHERE s = 'bad' ORDER BY i"
            )
            assert len(all_bad) == 6 and all(v is None for _, v in all_bad), (expr, all_bad)

        # 2. General multi-arg NULL consumers, lazy short-circuit guards, TRY_CAST & nested TRY.
        for expr, expected in data["general_filtered"].items():
            sql = f"SELECT i, {expr} FROM repro WHERE i % 5 <> 4 ORDER BY i"
            actual = _assert_native_zero_host(gpu, sql)
            assert actual == expected, (expr, disabled, strict_env)

        # Focused two-arg COALESCE slices: s=NULL with t='bad' and real lazy unused bad tails.
        assert _assert_native_zero_host(
            gpu,
            "SELECT i, TRY(coalesce(s::integer, t::integer)) FROM repro "
            "WHERE s IS NULL AND t = 'bad' ORDER BY i",
        ) == [(8, None), (32, None)], (disabled, strict_env)
        assert _assert_native_zero_host(
            gpu,
            "SELECT i, TRY(coalesce(s::integer, t::integer)) FROM repro "
            "WHERE s = '1' AND t = 'bad' ORDER BY i",
        ) == [(2, 1), (26, 1)], (disabled, strict_env)
        assert _assert_native_zero_host(
            gpu,
            "SELECT i, TRY(coalesce(s::date, t::date)) FROM repro "
            "WHERE s IS NULL AND t = 'bad' ORDER BY i",
        ) == [(8, None), (32, None)], (disabled, strict_env)
        assert _assert_native_zero_host(
            gpu,
            "SELECT i, TRY(coalesce(s::date, t::date)) FROM repro "
            "WHERE s = '2001-01-01' AND t = '100' ORDER BY i",
        ) == [(5, datetime.date(2001, 1, 1)), (29, datetime.date(2001, 1, 1))], (
            disabled,
            strict_env,
        )

        # 3. Interval syntax vs numeric overflow under TRY_CAST vs strict CAST.
        for expr, expected in data["iv_expected"].items():
            sql = f"SELECT i, {expr} FROM iv_err WHERE i % 5 <> 4 ORDER BY i"
            actual = _assert_native_zero_host(gpu, sql)
            assert actual == [row for row in expected if row[0] % 5 != 4], (expr, disabled, strict_env)
            sql_all = f"SELECT i, {expr} FROM iv_err ORDER BY i"
            actual_all = _assert_native_zero_host(gpu, sql_all)
            assert actual_all == expected, (expr, disabled, strict_env)

        # 4. Extended VARCHAR cast targets under NULL-consuming parents.
        for expr, expected in data["ext_expected"].items():
            sql = f"SELECT i, {expr} FROM ext_t WHERE i % 5 <> 4 ORDER BY i"
            actual = _assert_native_zero_host(gpu, sql)
            assert actual == [row for row in expected if row[0] % 5 != 4], (expr, disabled, strict_env)

        # 5. Wide native COALESCE (>16 prefix args) retains native zero-host scope.
        assert (
            _assert_native_zero_host(
                gpu, f"SELECT i, {_WIDE_INT_COALESCE_EXPR} FROM repro WHERE i % 5 <> 4 ORDER BY i"
            )
            == data["wide_int_coalesce_filtered"]
        ), (disabled, strict_env)
        assert (
            _assert_native_zero_host(
                gpu, f"SELECT i, {_WIDE_IV_COALESCE_EXPR} FROM repro WHERE i % 5 <> 4 ORDER BY i"
            )
            == data["wide_iv_coalesce_filtered"]
        ), (disabled, strict_env)

        # 6. Non-native / allowed-host sources and host-guarded conditions preserve
        #    pre-extraction masked-host scope, exact host accounting, inactive-mask
        #    suppression, and connection health under TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1.
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_NFC_EXPR} FROM repro WHERE i % 5 <> 4 ORDER BY i",
                expect_host_rows=True,
            )
            == data["host_nfc_filtered"]
        ), (disabled, strict_env)
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_NFC_EXPR} FROM repro WHERE s = 'bad' ORDER BY i",
                expect_host_rows=True,
            )
            == data["host_nfc_bad"]
        ), (disabled, strict_env)
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_NFC_EXPR} FROM repro WHERE i % 100 = 99 ORDER BY i",
                expect_host_rows=False,
            )
            == []
        ), (disabled, strict_env)
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_NFC_INACTIVE_CASE_EXPR} FROM repro ORDER BY i",
                expect_host_rows=False,
            )
            == [(i, 99) for i in range(48)]
        ), (disabled, strict_env)
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_NFC_SHORT_CIRCUIT_COALESCE_EXPR} FROM repro WHERE a IS NOT NULL ORDER BY i",
                expect_host_rows=False,
            )
            == [(i, 50 if i % 3 == 1 else 70) for i in range(48) if i % 3 != 0]
        ), (disabled, strict_env)
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_LEV_EXPR} FROM repro WHERE i % 5 <> 4 ORDER BY i",
                expect_host_rows=True,
            )
            == data["host_lev_filtered"]
        ), (disabled, strict_env)
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_LEV_EXPR} FROM repro WHERE i % 100 = 99 ORDER BY i",
                expect_host_rows=False,
            )
            == []
        ), (disabled, strict_env)
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_LEV_INACTIVE_CASE_EXPR} FROM repro ORDER BY i",
                expect_host_rows=False,
            )
            == [(i, 99) for i in range(48)]
        ), (disabled, strict_env)
        assert (
            _assert_gpu_host_scope(
                gpu,
                f"SELECT i, {_HOST_GUARD_CASE_EXPR} FROM repro WHERE i % 5 <> 4 ORDER BY i",
                expect_host_rows=True,
            )
            == data["host_guard_case_filtered"]
        ), (disabled, strict_env)

        # 7. Strict casts outside SQL TRY preserve exact DuckDB exception types,
        #    while strict VARCHAR -> INTERVAL outside SQL TRY is explicitly refused
        #    in strict GPU mode (gpu_capability_contract.hpp).
        for sql, exc_type in data["strict_checks"]:
            with pytest.raises(exc_type):
                gpu.execute(sql).fetchall()
        with pytest.raises(
            duckdb.NotImplementedException,
            match=r"UNSUPPORTED_GPU_CAST: VARCHAR -> INTERVAL",
        ):
            gpu.execute(_STRICT_INTERVAL_CAST_SQL).fetchall()

        # 8. Connection remains healthy and usable on native GPU after host-scoped
        #    TRY evaluations, strict conversion exceptions, and strict GPU cast refusal.
        assert (
            _assert_native_zero_host(
                gpu,
                "SELECT i, TRY(greatest(s::integer, 42)) FROM repro WHERE i % 5 <> 4 ORDER BY i",
            )
            == data["proven_filtered"]["TRY(greatest(s::integer, 42))"]
        ), (disabled, strict_env)

    # 9. In AUTO mode, strict VARCHAR -> INTERVAL outside SQL TRY falls back
    #    cleanly to CPU and raises the exact DuckDB ConversionException.
    with tenzza.connect(
        data["db_path"],
        device=device,
        mode="auto",
        read_only=True,
        cpu_threads=2,
    ) as auto_con:
        auto_con.execute(f"SET tenzza_disable_specializations={disabled}")
        with pytest.raises(duckdb.ConversionException):
            auto_con.execute(_STRICT_INTERVAL_CAST_SQL).fetchall()
