# SPDX-License-Identifier: Apache-2.0
"""Targeted native regressions for VM null-on-error CheckedText guards and text-cast arithmetic."""

from __future__ import annotations

import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP_SQL = """
CREATE TABLE all_ovf AS
SELECT
    i::INTEGER AS i,
    '2147483647' AS s,
    '10' AS t,
    -1::INTEGER AS bad_code
FROM range(128) r(i);

CREATE TABLE guard_mix AS
SELECT
    i::INTEGER AS i,
    CASE
        WHEN i IN (7, 73) THEN '2147483647'
        WHEN i % 16 = 0 THEN NULL
        WHEN i % 23 = 5 THEN 'bad'
        WHEN i % 11 = 3 THEN '-5'
        ELSE '10'
    END AS s,
    CASE
        WHEN i % 12 = 0 THEN NULL
        WHEN i % 10 = 1 OR i = 80 THEN 'bad'
        WHEN i % 19 = 2 THEN '2147483647'
        ELSE '7'
    END AS t,
    CASE
        WHEN i % 14 = 0 THEN NULL
        WHEN i % 9 = 4 THEN 'bad'
        ELSE '5'
    END AS u,
    CASE
        WHEN i IN (16, 64) THEN 2147483647
        WHEN i = 0 THEN 100
        WHEN i % 8 = 0 THEN NULL
        WHEN i IN (10, 42) THEN 2147483647
        ELSE 100
    END::INTEGER AS a,
    CASE
        WHEN i % 6 IN (0, 1) THEN 9223372036854775807
        WHEN i % 6 = 2 THEN NULL
        WHEN i % 6 = 3 THEN -5
        ELSE 12
    END::BIGINT AS a_big,
    CASE i % 3
        WHEN 0 THEN TRUE
        WHEN 1 THEN FALSE
        ELSE NULL
    END AS c,
    CASE
        WHEN i % 16 = 0 THEN 49
        ELSE -1
    END::INTEGER AS bad_code
FROM range(128) r(i);

CREATE TABLE tail_cases AS
SELECT * FROM (VALUES
    (0::INTEGER, '5'::VARCHAR,          'bad'::VARCHAR, '9'::VARCHAR,   -1::INTEGER),
    (1::INTEGER, NULL::VARCHAR,         'bad'::VARCHAR, '9'::VARCHAR,   -1::INTEGER),
    (2::INTEGER, NULL::VARCHAR,         '10'::VARCHAR,  'bad'::VARCHAR, 49::INTEGER),
    (3::INTEGER, NULL::VARCHAR,         NULL::VARCHAR,  'bad'::VARCHAR, 49::INTEGER),
    (4::INTEGER, NULL::VARCHAR,         NULL::VARCHAR,  NULL::VARCHAR,  49::INTEGER),
    (5::INTEGER, '2147483647'::VARCHAR, '10'::VARCHAR,  '9'::VARCHAR,   -1::INTEGER),
    (6::INTEGER, '2147483647'::VARCHAR, 'bad'::VARCHAR, 'bad'::VARCHAR, -1::INTEGER),
    (7::INTEGER, 'bad'::VARCHAR,        '10'::VARCHAR,  '9'::VARCHAR,   -1::INTEGER)
) v(i, s, t, u, bad_code);
"""

_GUARD_MIX_EXPRS = (
    # Prefix overflow guard in COALESCE (rare overflow, genuine NULL, invalid parse)
    "TRY(coalesce(s::INTEGER + 1, t::INTEGER, 42))",
    "TRY(coalesce(s::INTEGER + 1, t::INTEGER))",
    # Collapsed multi-arm COALESCE prefix guard with intermediate overflow and valid arms
    "TRY(coalesce(s::INTEGER + 1, a + 1, t::INTEGER, 42))",
    "TRY(coalesce(s::INTEGER + 1, t::INTEGER + 1, u::INTEGER, 42))",
    # Lazy unselected fallible tail must not execute on valid head or overflowing head
    "TRY(coalesce(s::INTEGER + 1, (chr(bad_code) || '1')::INTEGER, 42))",
    # CASE WHEN guards (IsTrue / IsNotTrue) with overflow vs genuine NULL vs unselected overflow
    "TRY(CASE WHEN s::INTEGER + 1 > 0 THEN t::INTEGER ELSE u::INTEGER END)",
    "TRY(CASE WHEN c THEN 10 WHEN a_big + 1 > 0 THEN t::INTEGER ELSE u::INTEGER END)",
    "TRY(CASE WHEN c THEN 10 WHEN s::INTEGER + 1 > 0 THEN (chr(bad_code) || '1')::INTEGER ELSE 42 END)",
    # Simple strict/try VARCHAR casts in arithmetic and CASE arms
    "TRY(s::INTEGER + 1)",
    "TRY(TRY_CAST(s AS INTEGER) + 1)",
    "TRY(s::INTEGER + t::INTEGER)",
    "TRY(coalesce(TRY_CAST(s AS INTEGER) + 1, 42))",
    "TRY(CASE WHEN c THEN s::INTEGER + 1 ELSE 42 END)",
)

_TAIL_EXPRS = (
    "TRY(coalesce(s::INTEGER + 1, t::INTEGER, 42))",
    "TRY(coalesce(s::INTEGER + 1, t::INTEGER))",
    "TRY(coalesce(s::INTEGER + 1, t::INTEGER, u::INTEGER, 42))",
    "TRY(coalesce(s::INTEGER + 1, (chr(bad_code) || '1')::INTEGER, 42))",
    "TRY(s::INTEGER + 1)",
)

_ALL_OVF_COUNT_EXPRS = (
    "count(TRY(coalesce(s::INTEGER + 1, t::INTEGER, 42)))",
    "count(TRY(coalesce(s::INTEGER + 1, (chr(bad_code) || '1')::INTEGER, 42)))",
    "count(TRY(s::INTEGER + 1))",
    "count(TRY(TRY_CAST(s AS INTEGER) + 1))",
)


def _cpu_rowwise_oracle(
    cpu: duckdb.DuckDBPyConnection, table: str, expr: str, row_ids: list[int]
) -> list[tuple[int, object]]:
    """Evaluate one row per independent CPU DuckDB 1.3.0 query for exact rowwise TRY semantics."""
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


@pytest.fixture(scope="module")
def guard_vm_db_and_oracles(tmp_path_factory):
    db_path = str(tmp_path_factory.mktemp("checked_text_guard_vm") / "guard_vm.duckdb")
    mix_all_ids = list(range(128))
    mix_filtered_ids = [i for i in mix_all_ids if i % 5 != 4]
    tail_ids = list(range(8))

    with duckdb.connect(db_path, config={"threads": 2}) as cpu:
        cpu.execute(_SETUP_SQL)

        mix_all = {
            expr: _cpu_rowwise_oracle(cpu, "guard_mix", expr, mix_all_ids)
            for expr in _GUARD_MIX_EXPRS
        }
        mix_filtered = {
            expr: [row for row in rows if row[0] % 5 != 4] for expr, rows in mix_all.items()
        }
        tail_expected = {
            expr: _cpu_rowwise_oracle(cpu, "tail_cases", expr, tail_ids)
            for expr in _TAIL_EXPRS
        }

        # Verify critical semantic distinctions on CPU oracle:
        # 0: first-valid head lazily skips invalid tail -> 6
        # 1: genuine NULL head + invalid tail -> NULL (never 42)
        # 2: genuine NULL head + valid tail -> 10 (skips invalid u)
        # 3: genuine NULLs + invalid final tail -> NULL
        # 4: all genuine NULLs -> 42 (or NULL without constant tail)
        # 5: overflow head + valid tail -> NULL (overflow never mistaken for genuine NULL)
        # 6: overflow head + invalid/fallible tails -> NULL
        # 7: parse-error head + valid tail -> NULL
        c3 = dict(tail_expected["TRY(coalesce(s::INTEGER + 1, t::INTEGER, 42))"])
        assert c3 == {0: 6, 1: None, 2: 10, 3: 42, 4: 42, 5: None, 6: None, 7: None}
        c2 = dict(tail_expected["TRY(coalesce(s::INTEGER + 1, t::INTEGER))"])
        assert c2 == {0: 6, 1: None, 2: 10, 3: None, 4: None, 5: None, 6: None, 7: None}
        c4 = dict(tail_expected["TRY(coalesce(s::INTEGER + 1, t::INTEGER, u::INTEGER, 42))"])
        assert c4 == {0: 6, 1: None, 2: 10, 3: None, 4: 42, 5: None, 6: None, 7: None}
        cf = dict(tail_expected["TRY(coalesce(s::INTEGER + 1, (chr(bad_code) || '1')::INTEGER, 42))"])
        assert cf == {0: 6, 1: None, 2: 11, 3: 11, 4: 11, 5: None, 6: None, 7: None}

        # Rare overflow in guard_mix: i=7 overflows in arm 0 (NULL), i=10 lazily skips
        # overflowing arm 1 (11), i=16 overflows in arm 1 after genuine NULL (NULL),
        # i=0 takes valid arm 1 (101), i=32 takes valid t (7), i=48 takes constant tail (42),
        # i=80 hits invalid t after genuine NULLs (NULL). In CASE, i=12 skips unselected
        # a_big overflow (10) while i=1 fails on active a_big overflow (NULL).
        mix_c4 = dict(mix_all["TRY(coalesce(s::INTEGER + 1, a + 1, t::INTEGER, 42))"])
        assert mix_c4[0] == 101 and mix_c4[7] is None and mix_c4[10] == 11
        assert mix_c4[16] is None and mix_c4[32] == 7 and mix_c4[48] == 42 and mix_c4[80] is None
        mix_case = dict(
            mix_all["TRY(CASE WHEN c THEN 10 WHEN a_big + 1 > 0 THEN t::INTEGER ELSE u::INTEGER END)"]
        )
        assert mix_case[12] == 10 and mix_case[1] is None

    return {
        "db_path": db_path,
        "mix_all": mix_all,
        "mix_filtered": mix_filtered,
        "tail_expected": tail_expected,
    }


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_checked_text_guard_vm_native(guard_vm_db_and_oracles, monkeypatch, disabled: int) -> None:
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")

    data = guard_vm_db_and_oracles
    with tenzza.connect(
        data["db_path"],
        device=device,
        mode="gpu",
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")

        # 1. All-overflow inputs: overflow must invalidate every row without selecting tails.
        for agg_expr in _ALL_OVF_COUNT_EXPRS:
            rows = _assert_native_zero_host(gpu, f"SELECT {agg_expr} FROM all_ovf")
            assert rows == [(0,)], (agg_expr, disabled, rows)

        # 2. First-valid / genuine-NULL / final-invalid / overflow / fallible tail matrix.
        for expr, expected in data["tail_expected"].items():
            actual = _assert_native_zero_host(
                gpu, f"SELECT i, {expr} FROM tail_cases ORDER BY i"
            )
            assert actual == expected, (expr, disabled)

        # Targeted single-slice edge masks (empty, first-valid with invalid tail,
        # genuine NULL with invalid tail, all-overflow slice).
        assert _assert_native_zero_host(
            gpu,
            "SELECT i, TRY(coalesce(s::INTEGER + 1, t::INTEGER, 42)) "
            "FROM tail_cases WHERE 1 = 0 ORDER BY i",
        ) == []
        assert _assert_native_zero_host(
            gpu,
            "SELECT i, TRY(coalesce(s::INTEGER + 1, t::INTEGER)) "
            "FROM tail_cases WHERE i = 0 ORDER BY i",
        ) == [(0, 6)]
        assert _assert_native_zero_host(
            gpu,
            "SELECT i, TRY(coalesce(s::INTEGER + 1, t::INTEGER)) "
            "FROM tail_cases WHERE i = 1 ORDER BY i",
        ) == [(1, None)]
        assert _assert_native_zero_host(
            gpu,
            "SELECT i, TRY(coalesce(s::INTEGER + 1, (chr(bad_code) || '1')::INTEGER, 42)) "
            "FROM tail_cases WHERE s = '2147483647' ORDER BY i",
        ) == [(5, None), (6, None)]

        # 3. Rare-overflow / nullable / lazy CASE / chained COALESCE / simple TRY(s::INT + 1)
        #    on both unfiltered and filtered tables.
        for expr, expected in data["mix_all"].items():
            actual = _assert_native_zero_host(
                gpu, f"SELECT i, {expr} FROM guard_mix ORDER BY i"
            )
            assert actual == expected, (expr, disabled)

        for expr, expected in data["mix_filtered"].items():
            actual = _assert_native_zero_host(
                gpu, f"SELECT i, {expr} FROM guard_mix WHERE i % 5 <> 4 ORDER BY i"
            )
            assert actual == expected, (expr, disabled)
