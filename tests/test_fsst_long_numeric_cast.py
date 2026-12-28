# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Regressions for long (>256B) FSST and DICT_FSST VARCHAR TRY_CAST / CAST parity."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import Any

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

_HOST_ROWS_RE = re.compile(r"host_(?:scalar|projection|sort)_rows=[1-9]")


def _gpu_device() -> str:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    return device


def _cuda_hip_device() -> str:
    device = _gpu_device()
    if device.startswith("metal"):
        pytest.skip("CUDA/HIP native engine required for ResolveTryCastFsstOverflow tests")
    return device


def _export_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = 16384
) -> Path:
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as ref:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
        col_defs = ", ".join(
            f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
        )
    with duckdb.connect(str(shell_db), config={"threads": 2}) as sh:
        sh.execute(f"CREATE TABLE {table_name} ({col_defs})")
        sh.execute("CHECKPOINT")
    tzdb_path = shell_db.with_suffix(".tzdb")
    quoted_tzdb = str(tzdb_path).replace("'", "''")
    with tenzza.connect(str(ref_db), mode="auto", device=device, cpu_threads=2) as writer:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{quoted_tzdb}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    return tzdb_path


def _value_typed_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, float):
        if math.isnan(actual) and math.isnan(expected):
            return True
        if math.isinf(actual) and math.isinf(expected):
            return (actual > 0) == (expected > 0)
        return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    return actual == expected


def _assert_rows_typed_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], sql: str) -> None:
    assert len(actual) == len(expected), (sql, len(actual), len(expected), actual[:5], expected[:5])
    for idx, (ra, re_row) in enumerate(zip(actual, expected)):
        assert len(ra) == len(re_row), (sql, idx, ra, re_row)
        for col_idx, (va, ve) in enumerate(zip(ra, re_row)):
            assert _value_typed_equal(va, ve), (
                f"Typed mismatch at row {idx}, col {col_idx} for {sql}: "
                f"actual={va!r} ({type(va).__name__}) vs expected={ve!r} ({type(ve).__name__})"
            )


def _assert_native_no_host(gpu: Any, prev_native: int, sql: str) -> None:
    status = tenzza.status(gpu)
    assert status["selected_engine"] == "tenzza", (sql, status)
    assert status["support_code"] == "SUPPORTED", (sql, status)
    assert int(status["native_query_executions"]) > prev_native, (sql, prev_native, status)
    assert int(status["cpu_fallback_executions"]) == 0, (sql, status)
    assert not _HOST_ROWS_RE.search(status.get("support_message") or ""), (sql, status)


def _prepare_db(path: str, dict_fsst_path: str) -> None:
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        cpu.execute("PRAGMA force_compression='fsst'")
        cpu.execute(
            """
            CREATE TABLE raw AS
            SELECT
                i,
                '0x' || repeat('0', 300) || CASE i % 2 WHEN 0 THEN 'FF' ELSE 'FE' END AS x,
                '2024-01-01 12:34:56.' || repeat('1', 300) || i::VARCHAR AS ts,
                '0b' || repeat('0', 300) || '11' AS b,
                '12:34:55.' || repeat('3', 300) || i::VARCHAR AS t
            FROM range(8192) t(i)
            """
        )
        cpu.execute(
            """
            CREATE TABLE edge_fsst AS
            SELECT
                i,
                CASE i % 16
                    WHEN 0 THEN '   ' || chr(9) || '0x' || repeat('0', 300) || 'FF'
                    WHEN 1 THEN '0X' || repeat('0_0_', 80) || 'F_E'
                    WHEN 2 THEN '0b' || repeat('0', 300) || '1011'
                    WHEN 3 THEN '0B' || repeat('0_0_', 80) || '1_1'
                    WHEN 4 THEN '0x' || repeat('0', 300) || 'ZZ'
                    WHEN 5 THEN '0x' || repeat('0', 300) || 'FF   '
                    WHEN 6 THEN '0b' || repeat('0', 300) || '12'
                    WHEN 7 THEN '-' || repeat('0', 300)
                    WHEN 8 THEN repeat('0', 300) || '123.6' || repeat(' ', 40)
                    WHEN 9 THEN '1.' || repeat('0', 300) || 'e2'
                    WHEN 10 THEN '1e' || repeat('0', 300) || '2.'
                    WHEN 11 THEN 'https://service.example.org/catalog/' || repeat('seg/', 80) || i::VARCHAR
                    WHEN 12 THEN ''
                    WHEN 13 THEN repeat(' ', 300)
                    WHEN 14 THEN NULL
                    ELSE '-0.' || repeat('0', 300) || '5e302'
                END AS s_num,
                CASE i % 10
                    WHEN 0 THEN '+-' || repeat('0', 300) || '1.5'
                    WHEN 1 THEN 'nan(' || repeat('a', 300) || ')'
                    WHEN 2 THEN '  -infinity' || repeat(' ', 300)
                    WHEN 3 THEN '1.' || repeat('2', 300)
                    WHEN 4 THEN 'nan(' || repeat('a', 260) || '/bad)'
                    WHEN 5 THEN 'https://service.example.org/float/' || repeat('path/', 70) || i::VARCHAR
                    WHEN 6 THEN '  0.' || repeat('0', 300) || '125e303'
                    WHEN 7 THEN ''
                    WHEN 8 THEN NULL
                    ELSE '42.25'
                END AS s_flt,
                CASE i % 12
                    WHEN 0 THEN '2024-01-01 12:34:56.' || repeat('1', 300) || i::VARCHAR
                    WHEN 1 THEN '2024-01-01T12:34:56.' || repeat('2', 300) || 'Z'
                    WHEN 2 THEN '2024-01-01 12:34:56.' || repeat('3', 300) || '+02:00'
                    WHEN 3 THEN '2024-01-01 12:34:56.' || repeat('4', 300) || ' UTC'
                    WHEN 4 THEN repeat('0', 300) || '2024-01-01 12:34:56'
                    WHEN 5 THEN '2024-01-01 12:34:56.' || repeat('1', 235) || chr(9)
                    WHEN 6 THEN '12:34:55.' || repeat('5', 300) || '+05:30'
                    WHEN 7 THEN '12:34:55.' || repeat('6', 300) || i::VARCHAR
                    WHEN 8 THEN 'epoch' || repeat(' ', 300)
                    WHEN 9 THEN '-infinity' || repeat(' ', 300)
                    WHEN 10 THEN 'https://service.example.org/time/' || repeat('dir/', 75) || i::VARCHAR
                    ELSE NULL
                END AS s_temp,
                CASE i % 8
                    WHEN 0 THEN '@ ' || repeat('0', 300) || '1 day'
                    WHEN 1 THEN repeat(' ', 280) || '2 hours 30 minutes'
                    WHEN 2 THEN '1.' || repeat('5', 300) || ' seconds'
                    WHEN 3 THEN 'https://service.example.org/iv/' || repeat('part/', 75) || i::VARCHAR
                    WHEN 4 THEN 'true'
                    WHEN 5 THEN 'false' || repeat(' ', 300)
                    WHEN 6 THEN ''
                    ELSE NULL
                END AS s_misc
            FROM range(4096) t(i)
            """
        )
        cpu.execute(
            """
            CREATE TABLE strict_fsst AS
            SELECT
                i,
                CASE
                    WHEN i < 4096 THEN '0x' || repeat('0', 300) || CASE i % 2 WHEN 0 THEN 'FF' ELSE 'FE' END
                    ELSE '0x' || repeat('0', 300) || 'ZZ'
                END AS x,
                CASE
                    WHEN i < 4096 THEN '2024-01-01 12:34:56.' || repeat('1', 300) || i::VARCHAR
                    ELSE 'https://service.example.org/bad/' || repeat('tail/', 70) || i::VARCHAR
                END AS ts
            FROM range(8192) t(i)
            """
        )
        cpu.execute("CHECKPOINT")
    with duckdb.connect(config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        quoted = dict_fsst_path.replace("'", "''")
        cpu.execute(f"ATTACH '{quoted}' AS dfdb (STORAGE_VERSION 'latest')")
        cpu.execute("SET force_compression = 'dict_fsst'")
        cpu.execute(
            """
            CREATE TABLE dfdb.dict_fsst_tbl AS
            SELECT
                i,
                CASE i % 6
                    WHEN 0 THEN '0x' || repeat('0', 300) || printf('%02X', 160 + (i % 64))
                    WHEN 1 THEN '0x' || repeat('0', 300) || printf('%02X', 128 + (i % 64))
                    WHEN 2 THEN '0b' || repeat('0', 300) || '11'
                    WHEN 3 THEN 'https://service.example.org/dict/' || (i % 64)::VARCHAR || '/' || repeat('seg/', 80)
                    WHEN 4 THEN NULL
                    ELSE '0x' || repeat('0', 300) || 'ZZ_' || (i % 32)::VARCHAR
                END AS x,
                CASE i % 4
                    WHEN 0 THEN '2024-01-01 12:34:56.' || repeat('1', 300) || (i % 64)::VARCHAR
                    WHEN 1 THEN '2024-01-01 12:34:56.' || repeat('2', 300) || (i % 64)::VARCHAR || '+02:00'
                    WHEN 2 THEN 'https://service.example.org/dictts/' || (i % 64)::VARCHAR || '/' || repeat('seg/', 80)
                    ELSE NULL
                END AS ts
            FROM range(8192) t(i)
            """
        )
        cpu.execute("CHECKPOINT dfdb")


def _assert_column_compressions(path: str, dict_fsst_path: str) -> None:
    with duckdb.connect(path, read_only=True, config={"threads": 2}) as cpu:
        for table, cols in (
            ("raw", ("x", "ts", "b", "t")),
            ("edge_fsst", ("s_num", "s_flt", "s_temp", "s_misc")),
            ("strict_fsst", ("x", "ts")),
        ):
            for col in cols:
                comps = {
                    str(r[0])
                    for r in cpu.execute(
                        f"SELECT DISTINCT compression FROM pragma_storage_info('{table}') "
                        f"WHERE column_name = '{col}' AND segment_type <> 'VALIDITY'"
                    ).fetchall()
                }
                assert "FSST" in comps, f"Expected FSST on {table}.{col}, got {comps}"
    with duckdb.connect(dict_fsst_path, read_only=True, config={"threads": 2}) as cpu:
        for col in ("x", "ts"):
            comps = {
                str(r[0])
                for r in cpu.execute(
                    f"SELECT DISTINCT compression FROM pragma_storage_info('dict_fsst_tbl') "
                    f"WHERE column_name = '{col}' AND segment_type <> 'VALIDITY'"
                ).fetchall()
            }
            assert "DICT_FSST" in comps, f"Expected DICT_FSST on dict_fsst_tbl.{col}, got {comps}"


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_fsst_long_numeric_and_temporal_try_cast(tmp_path, monkeypatch, disabled):
    device = _gpu_device()
    db_path = str(tmp_path / "fsst_long_cast.db")
    dict_fsst_path = str(tmp_path / "dict_fsst_long_cast.db")
    _prepare_db(db_path, dict_fsst_path)
    _assert_column_compressions(db_path, dict_fsst_path)

    is_metal = device.startswith("metal")
    queries: list[str] = [
        # Core repro aggregates, projections, and filters
        "SELECT count(try_cast(x AS BIGINT)), sum(try_cast(x AS BIGINT)), count(try_cast(ts AS TIMESTAMP)) FROM raw",
        "SELECT count(try_cast(b AS INTEGER)), sum(try_cast(b AS INTEGER)) FROM raw",
        "SELECT i, try_cast(x AS BIGINT), try_cast(b AS INTEGER), try_cast(ts AS TIMESTAMP) FROM raw WHERE i < 32 ORDER BY i",
        "SELECT i % 4 AS g, count(try_cast(x AS BIGINT)), sum(try_cast(x AS BIGINT)), min(try_cast(ts AS TIMESTAMP)) FROM raw GROUP BY 1 ORDER BY 1",
        "SELECT count(*) FROM raw WHERE try_cast(x AS BIGINT) = 255",
        "SELECT count(*) FROM raw WHERE try_cast(b AS INTEGER) = 3 AND i % 2 = 1",
        "SELECT count(*) FROM raw WHERE try_cast(ts AS TIMESTAMP) >= TIMESTAMP '2024-01-01 12:34:56.111111'",
        # Mixed valid/invalid long FSST numeric, float, temporal, bool, interval, URL, NULL
        (
            "SELECT count(try_cast(s_num AS BIGINT)), sum(try_cast(s_num AS BIGINT)), "
            "count(try_cast(s_num AS INTEGER)), count(try_cast(s_num AS UBIGINT)), "
            "count(try_cast(s_num AS DECIMAL(18, 4))) FROM edge_fsst"
        ),
        (
            "SELECT i, try_cast(s_num AS BIGINT), try_cast(s_num AS UBIGINT), "
            "try_cast(s_num AS DECIMAL(18, 4)) FROM edge_fsst WHERE i < 64 ORDER BY i"
        ),
        "SELECT count(*) FROM edge_fsst WHERE try_cast(s_num AS BIGINT) IS NOT NULL",
        "SELECT count(*) FROM edge_fsst WHERE try_cast(s_num AS UBIGINT) = 0",
        "SELECT count(try_cast(s_flt AS DOUBLE)), count(try_cast(s_flt AS FLOAT)) FROM edge_fsst",
        "SELECT i, try_cast(s_flt AS DOUBLE), try_cast(s_flt AS FLOAT) FROM edge_fsst WHERE i < 40 ORDER BY i",
        "SELECT count(*) FROM edge_fsst WHERE try_cast(s_flt AS DOUBLE) < 0",
        "SELECT count(try_cast(s_temp AS DATE)), count(try_cast(s_temp AS TIMESTAMP)) FROM edge_fsst",
        "SELECT i, try_cast(s_temp AS DATE), try_cast(s_temp AS TIMESTAMP) FROM edge_fsst WHERE i < 48 ORDER BY i",
        "SELECT count(*) FROM edge_fsst WHERE try_cast(s_temp AS TIMESTAMP) IS NOT NULL",
        "SELECT count(try_cast(s_misc AS BOOLEAN)), count(try_cast(s_misc AS INTERVAL)) FROM edge_fsst",
        "SELECT i, try_cast(s_misc AS BOOLEAN), try_cast(s_misc AS INTERVAL) FROM edge_fsst WHERE i < 32 ORDER BY i",
        "SELECT count(*) FROM edge_fsst WHERE try(try_cast(s_misc AS INTERVAL) IS NULL)",
    ]
    if not is_metal:
        queries.extend(
            [
                "SELECT count(try_cast(t AS TIME)), count(try_cast(t AS TIMETZ)) FROM raw",
                "SELECT count(*) FROM raw WHERE try_cast(t AS TIME) = TIME '12:34:55.333333'",
                "SELECT count(*) FROM raw WHERE try_cast(t AS TIMETZ) IS NOT NULL",
                (
                    "SELECT count(try_cast(s_temp AS DATE)), count(try_cast(s_temp AS TIMESTAMP)), "
                    "count(try_cast(s_temp AS TIMESTAMPTZ)), count(try_cast(s_temp AS TIMETZ)) "
                    "FROM edge_fsst"
                ),
                (
                    "SELECT i, try_cast(s_temp AS DATE), try_cast(s_temp AS TIMESTAMP), "
                    "try_cast(s_temp AS TIMESTAMPTZ), try_cast(s_temp AS TIMETZ) "
                    "FROM edge_fsst WHERE i < 48 ORDER BY i"
                ),
                # Filtered strict CAST with active row mask excluding invalid long FSST rows
                "SELECT count(*) FROM strict_fsst WHERE i < 4096 AND CAST(x AS BIGINT) = 255",
                "SELECT sum(CAST(x AS BIGINT)), count(CAST(ts AS TIMESTAMP)) FROM strict_fsst WHERE i < 4096",
                "SELECT count(try_cast(s_num AS HUGEINT)), count(try_cast(s_num AS DECIMAL(38, 6))) FROM edge_fsst",
                "SELECT i, try_cast(s_num AS HUGEINT), try_cast(s_num AS DECIMAL(38, 6)) FROM edge_fsst WHERE i < 48 ORDER BY i",
            ]
        )

    strict_fail_queries = [
        "SELECT count(CAST(x AS BIGINT)) FROM strict_fsst",
        "SELECT count(CAST(ts AS TIMESTAMP)) FROM strict_fsst",
    ]

    dict_queries = [
        "SELECT count(try_cast(x AS BIGINT)), sum(try_cast(x AS BIGINT)), count(try_cast(ts AS TIMESTAMP)) FROM dict_fsst_tbl",
        "SELECT count(*) FROM dict_fsst_tbl WHERE try_cast(x AS BIGINT) IN (3, 160, 192)",
    ]
    if not is_metal:
        dict_queries.extend(
            [
                "SELECT i, try_cast(x AS BIGINT), try_cast(ts AS TIMESTAMPTZ) FROM dict_fsst_tbl WHERE i < 24 ORDER BY i",
                "SELECT sum(CAST(x AS BIGINT)) FROM dict_fsst_tbl WHERE i % 6 < 3",
            ]
        )
    dict_strict_fail_queries = [
        "SELECT count(CAST(x AS BIGINT)) FROM dict_fsst_tbl",
    ]

    with duckdb.connect(db_path, read_only=True, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        expected = [cpu.execute(sql).fetchall() for sql in queries]
        for sql in strict_fail_queries:
            with pytest.raises(duckdb.ConversionException):
                cpu.execute(sql).fetchall()

    with duckdb.connect(dict_fsst_path, read_only=True, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        dict_expected = [cpu.execute(sql).fetchall() for sql in dict_queries]
        for sql in dict_strict_fail_queries:
            with pytest.raises(duckdb.ConversionException):
                cpu.execute(sql).fetchall()

    # Exact sanity assertions on the headline repro values
    assert expected[0] == [(8192, 2084864, 8192)]
    assert expected[1] == [(8192, 24576)]
    if not is_metal:
        assert expected[20] == [(8192, 8192)]

    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(
        db_path,
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET TimeZone = 'UTC'")
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        for sql, exp_rows in zip(queries, expected):
            prev_native = int(tenzza.status(gpu)["native_query_executions"])
            actual = gpu.execute(sql).fetchall()
            _assert_rows_typed_equal(actual, exp_rows, sql)
            _assert_native_no_host(gpu, prev_native, sql)
        for sql in strict_fail_queries:
            with pytest.raises(duckdb.ConversionException):
                gpu.execute(sql).fetchall()

    with tenzza.connect(
        dict_fsst_path,
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET TimeZone = 'UTC'")
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        for sql, exp_rows in zip(dict_queries, dict_expected):
            prev_native = int(tenzza.status(gpu)["native_query_executions"])
            actual = gpu.execute(sql).fetchall()
            _assert_rows_typed_equal(actual, exp_rows, sql)
            _assert_native_no_host(gpu, prev_native, sql)
        for sql in dict_strict_fail_queries:
            with pytest.raises(duckdb.ConversionException):
                gpu.execute(sql).fetchall()


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_fsst_overflow_multitile_multibatch_and_tight_budget(tmp_path, monkeypatch, disabled):
    """Exercise >262,144 overflowing FSST rows and >64 MiB total decoded bytes across
    multiple tiles and decode batches, plus tight live headroom (~6 MiB) with zero evictions.
    """
    device = _cuda_hip_device()
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))

    db_path = str(tmp_path / "fsst_multitile.db")
    row_count = 270336  # 262,144 + 8,192 (> kMaxTileOvfItems, ~78.38 MiB total decoded bytes)
    with duckdb.connect(db_path, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        cpu.execute("PRAGMA force_compression='fsst'")
        cpu.execute(
            f"""
            CREATE TABLE big_fsst AS
            SELECT
                i,
                '0x' || repeat('0', 300) || CASE i % 4
                    WHEN 0 THEN 'FF'
                    WHEN 1 THEN 'FE'
                    WHEN 2 THEN '01'
                    ELSE 'ZZ'
                END AS x
            FROM range({row_count}) t(i)
            """
        )
        cpu.execute("CHECKPOINT")

    queries = [
        "SELECT count(try_cast(x AS BIGINT)), sum(try_cast(x AS BIGINT)) FROM big_fsst",
        "SELECT count(*) FROM big_fsst WHERE try_cast(x AS BIGINT) = 255",
        (
            "SELECT i, try_cast(x AS BIGINT) FROM big_fsst "
            "WHERE i IN (0, 1, 2, 3, 262143, 262144, 262145, 262146, 262147, 270335) ORDER BY i"
        ),
        "SELECT count(CAST(x AS BIGINT)), sum(CAST(x AS BIGINT)) FROM big_fsst WHERE i % 4 <> 3",
    ]
    tight_query = "SELECT sum(try_cast(x AS BIGINT)) FROM big_fsst"
    strict_fail_sql = "SELECT count(CAST(x AS BIGINT)) FROM big_fsst"

    with duckdb.connect(db_path, read_only=True, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        comps = {
            str(r[0])
            for r in cpu.execute(
                "SELECT DISTINCT compression FROM pragma_storage_info('big_fsst') "
                "WHERE column_name = 'x' AND segment_type <> 'VALIDITY'"
            ).fetchall()
        }
        assert "FSST" in comps, f"Expected FSST on big_fsst.x, got {comps}"
        total_bytes = int(cpu.execute("SELECT sum(strlen(x)) FROM big_fsst").fetchone()[0])
        assert total_bytes > (64 << 20), f"Expected >64 MiB total bytes, got {total_bytes}"
        expected = [cpu.execute(sql).fetchall() for sql in queries]
        tight_expected = cpu.execute(tight_query).fetchall()
        with pytest.raises(duckdb.ConversionException):
            cpu.execute(strict_fail_sql).fetchall()

    assert expected[0] == [(202752, 34467840)]
    assert tight_expected == [(34467840,)]

    with tenzza.connect(
        db_path,
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET TimeZone = 'UTC'")
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        ev_before = int(tenzza.storage_stats(gpu)["eviction_count"])
        for sql, exp_rows in zip(queries, expected):
            prev_native = int(tenzza.status(gpu)["native_query_executions"])
            actual = gpu.execute(sql).fetchall()
            _assert_rows_typed_equal(actual, exp_rows, sql)
            _assert_native_no_host(gpu, prev_native, sql)
            assert int(tenzza.storage_stats(gpu)["eviction_count"]) == ev_before, sql

        # Warm the single-column tight query shape, then clamp live headroom to ~8 MiB
        # above live store+scratch (~6 MiB entering ResolveTryCastFsstOverflow after dst_out).
        actual_warm = gpu.execute(tight_query).fetchall()
        _assert_rows_typed_equal(actual_warm, tight_expected, tight_query)
        live = int(
            gpu.execute(
                "SELECT store_live_bytes + query_live_bytes + scratch_live_bytes "
                "FROM tenzza_memory_stats()"
            ).fetchone()[0]
        )
        budget_mb = ((live + (8 << 20)) + (1 << 20) - 1) >> 20
        monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(budget_mb))
        ev_tight = int(tenzza.storage_stats(gpu)["eviction_count"])
        prev_native = int(tenzza.status(gpu)["native_query_executions"])
        actual_tight = gpu.execute(tight_query).fetchall()
        _assert_rows_typed_equal(actual_tight, tight_expected, tight_query)
        _assert_native_no_host(gpu, prev_native, tight_query)
        assert int(tenzza.storage_stats(gpu)["eviction_count"]) == ev_tight, (
            f"Unexpected eviction under tight budget ({budget_mb} MiB, live={live})"
        )

        monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
        with pytest.raises(duckdb.ConversionException):
            gpu.execute(strict_fail_sql).fetchall()


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_tzdb_compacted_dict_fsst_long_try_cast(tmp_path, monkeypatch, disabled):
    """Exercise real device-resident compacted DICT_FSST via .tzdb (>=64 distinct entries
    and >=4 MiB unique bytes after dedup so GPU compacts LOCAL_DICT into DICT_FSST) across
    BIGINT, wide HUGEINT, DECIMAL(18, 4), DECIMAL(38, 6), DATE, TIMESTAMP, TIMESTAMPTZ,
    malformed strings, and strict CAST.
    """
    device = _cuda_hip_device()
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    ref_db = tmp_path / "tzdb_dict_fsst_ref.duckdb"
    shell_db = tmp_path / "tzdb_dict_fsst_shell.duckdb"
    with duckdb.connect(str(ref_db), config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        cpu.execute(
            """
            CREATE TABLE tzdb_dict_fsst AS
            SELECT
                i::INTEGER AS i,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 43 = 0 THEN '42'
                    WHEN i % 2048 < 512 THEN '0x' || repeat('0', 3080) || printf('%04X', i % 512)
                    WHEN i % 2048 < 1024 THEN repeat('0', 3052) || '123456789012345678901234' || printf('%04d', i % 512)
                    WHEN i % 2048 < 1280 THEN repeat('0', 3072) || printf('%04d', i % 256) || '.1250'
                    WHEN i % 2048 < 1536 THEN '0x' || repeat('0', 3080) || 'ZZ' || printf('%02X', i % 256)
                    ELSE 'https://service.example.org/dict/' || printf('%04d', i % 512)
                         || '/' || repeat('alpha_beta_gamma_delta_', 132)
                END AS x,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 2048 < 768 THEN '2024-01-01 12:34:56.' || repeat('1', 3070) || printf('%04d', i % 768)
                    WHEN i % 2048 < 1280 THEN '2024-01-01 12:34:56.' || repeat('2', 3064) || printf('%04d', i % 512) || '+02:00'
                    WHEN i % 2048 < 1408 THEN repeat('0', 3060) || '2024-01-01 12:34:56'
                    WHEN i % 2048 < 1536 THEN 'epoch' || repeat(' ', 3075)
                    ELSE 'https://service.example.org/dictts/' || printf('%04d', i % 512)
                         || '/' || repeat('alpha_beta_gamma_delta_', 132)
                END AS ts
            FROM range(65536) t(i)
            """
        )
        cpu.execute("CHECKPOINT")

    tzdb_path = _export_tzdb(ref_db, shell_db, "tzdb_dict_fsst", device, rg_size=16384)
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))

    q_x_load = "SELECT count(try_cast(x AS BIGINT)), sum(try_cast(x AS BIGINT)) FROM tzdb_dict_fsst"
    q_ts_load = (
        "SELECT count(try_cast(ts AS DATE)), count(try_cast(ts AS TIMESTAMP)), "
        "count(try_cast(ts AS TIMESTAMPTZ)) FROM tzdb_dict_fsst"
    )
    extra_queries = [
        (
            "SELECT count(try_cast(x AS HUGEINT)), count(try_cast(x AS DECIMAL(18, 4))), "
            "count(try_cast(x AS DECIMAL(38, 6))) FROM tzdb_dict_fsst"
        ),
        (
            "SELECT i, try_cast(x AS BIGINT), try_cast(x AS HUGEINT), "
            "try_cast(x AS DECIMAL(18, 4)), try_cast(x AS DECIMAL(38, 6)), "
            "try_cast(ts AS DATE), try_cast(ts AS TIMESTAMP), try_cast(ts AS TIMESTAMPTZ) "
            "FROM tzdb_dict_fsst WHERE i IN (0, 1, 41, 43, 511, 512, 1024, 1280, 1408, 1536) "
            "ORDER BY i"
        ),
        "SELECT count(*) FROM tzdb_dict_fsst WHERE try_cast(x AS BIGINT) IN (0, 42, 255, 511)",
        (
            "SELECT sum(CAST(x AS BIGINT)) FROM tzdb_dict_fsst "
            "WHERE i % 41 <> 0 AND (i % 43 = 0 OR i % 2048 < 512)"
        ),
    ]
    strict_fail_sql = "SELECT count(CAST(x AS BIGINT)) FROM tzdb_dict_fsst"

    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        uniq_ne_x, uniq_bytes_x = cpu.execute(
            """
            SELECT count(DISTINCT x) FILTER (WHERE x IS NOT NULL AND x <> ''),
                   (SELECT sum(strlen(x)) FROM (SELECT DISTINCT x FROM tzdb_dict_fsst WHERE x IS NOT NULL))
            FROM tzdb_dict_fsst
            """
        ).fetchone()
        uniq_ne_ts, uniq_bytes_ts = cpu.execute(
            """
            SELECT count(DISTINCT ts) FILTER (WHERE ts IS NOT NULL AND ts <> ''),
                   (SELECT sum(strlen(ts)) FROM (SELECT DISTINCT ts FROM tzdb_dict_fsst WHERE ts IS NOT NULL))
            FROM tzdb_dict_fsst
            """
        ).fetchone()
        assert int(uniq_ne_x) >= 64 and int(uniq_bytes_x) >= (4 << 20), (uniq_ne_x, uniq_bytes_x)
        assert int(uniq_ne_ts) >= 64 and int(uniq_bytes_ts) >= (4 << 20), (uniq_ne_ts, uniq_bytes_ts)

        exp_x_load = cpu.execute(q_x_load).fetchall()
        exp_ts_load = cpu.execute(q_ts_load).fetchall()
        exp_extra = [cpu.execute(sql).fetchall() for sql in extra_queries]
        with pytest.raises(duckdb.ConversionException):
            cpu.execute(strict_fail_sql).fetchall()

    with tenzza.connect(
        str(shell_db),
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET TimeZone = 'UTC'")
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        assert len(gpu.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(tzdb_path)]).fetchall()) > 0

        st0 = tenzza.storage_stats(gpu)
        r0 = int(st0.get("resident_bytes", 0))
        ev0 = int(st0.get("eviction_count", 0))

        prev_native = int(tenzza.status(gpu)["native_query_executions"])
        actual_x = gpu.execute(q_x_load).fetchall()
        _assert_rows_typed_equal(actual_x, exp_x_load, q_x_load)
        _assert_native_no_host(gpu, prev_native, q_x_load)
        st_x = tenzza.storage_stats(gpu)
        r1 = int(st_x.get("resident_bytes", 0))
        assert st_x["storage_backend"] == "tzdb" and st_x["col_layout"] == "COL_VARCHAR_NATIVE_COMP", st_x
        assert r1 > r0 and r1 - r0 < int(uniq_bytes_x), (
            f"Expected compacted DICT_FSST on x: {st_x}, delta={r1 - r0}, uniq={uniq_bytes_x}"
        )
        assert int(st_x["eviction_count"]) == ev0, st_x

        prev_native = int(tenzza.status(gpu)["native_query_executions"])
        actual_ts = gpu.execute(q_ts_load).fetchall()
        _assert_rows_typed_equal(actual_ts, exp_ts_load, q_ts_load)
        _assert_native_no_host(gpu, prev_native, q_ts_load)
        st_ts = tenzza.storage_stats(gpu)
        r2 = int(st_ts.get("resident_bytes", 0))
        assert st_ts["storage_backend"] == "tzdb" and st_ts["col_layout"] == "COL_VARCHAR_NATIVE_COMP", st_ts
        assert r2 > r1 and r2 - r1 < int(uniq_bytes_ts), (
            f"Expected compacted DICT_FSST on ts: {st_ts}, delta={r2 - r1}, uniq={uniq_bytes_ts}"
        )
        assert int(st_ts["eviction_count"]) == ev0, st_ts

        for sql, exp_rows in zip(extra_queries, exp_extra):
            prev_native = int(tenzza.status(gpu)["native_query_executions"])
            actual = gpu.execute(sql).fetchall()
            _assert_rows_typed_equal(actual, exp_rows, sql)
            _assert_native_no_host(gpu, prev_native, sql)
            assert int(tenzza.storage_stats(gpu)["eviction_count"]) == ev0, sql

        with pytest.raises(duckdb.ConversionException):
            gpu.execute(strict_fail_sql).fetchall()


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_tzdb_dict_fsst_filtered_huge_entry_and_tight_vram_graceful_error(
    tmp_path, monkeypatch, disabled
):
    """Verify two critical tight-VRAM invariants on compacted .tzdb DICT_FSST:
      1. Filtered-out / unreferenced huge overflowing dictionary entries (6 MiB) are never
         decoded when excluded by an active filter bitmask (`WHERE i > 0`), so the remaining
         active overflowing entries multi-batch cleanly inside tight (~4 MiB) headroom with
         exact DuckDB 1.3.0 parity and zero evictions.
      2. When that same 6 MiB entry IS active under tight headroom (< 6 MiB),
         ResolveTryCastFsstOverflow fails gracefully with TENZZA_EXPR_ERR_DEVICE_ALLOC
         (no OOM crash, zero store evictions, no silent wrong NULL), and lifting the clamp
         restores exact parity including the 6 MiB value (= 255).
    """
    device = _cuda_hip_device()
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    ref_db = tmp_path / "tzdb_dict_fsst_tight_ref.duckdb"
    shell_db = tmp_path / "tzdb_dict_fsst_tight_shell.duckdb"
    with duckdb.connect(str(ref_db), config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        cpu.execute(
            """
            CREATE TABLE tzdb_dict_fsst_tight AS
            SELECT
                i::INTEGER AS i,
                CASE
                    WHEN i = 0 THEN '0x' || repeat('0', 6291456) || 'FF'
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 2048 < 1024 THEN '0x' || repeat('0', 3080) || printf('%04X', i % 1024)
                    WHEN i % 2048 < 1536 THEN '0x' || repeat('0', 3080) || 'ZZ' || printf('%02X', i % 512)
                    ELSE 'https://service.example.org/tight/' || printf('%04d', i % 512)
                         || '/' || repeat('alpha_beta_gamma_delta_', 132)
                END AS x
            FROM range(65536) t(i)
            """
        )
        cpu.execute("CHECKPOINT")

    tzdb_path = _export_tzdb(ref_db, shell_db, "tzdb_dict_fsst_tight", device, rg_size=16384)
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))

    q_filtered = "SELECT sum(try_cast(x AS BIGINT)) FROM tzdb_dict_fsst_tight WHERE i > 0"
    q_all = "SELECT sum(try_cast(x AS BIGINT)) FROM tzdb_dict_fsst_tight"

    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone = 'UTC'")
        uniq_ne_x, uniq_bytes_x = cpu.execute(
            """
            SELECT count(DISTINCT x) FILTER (WHERE x IS NOT NULL AND x <> ''),
                   (SELECT sum(strlen(x)) FROM (SELECT DISTINCT x FROM tzdb_dict_fsst_tight WHERE x IS NOT NULL))
            FROM tzdb_dict_fsst_tight
            """
        ).fetchone()
        assert int(uniq_ne_x) >= 64 and int(uniq_bytes_x) >= (10 << 20), (uniq_ne_x, uniq_bytes_x)
        exp_filtered = cpu.execute(q_filtered).fetchall()
        exp_all = cpu.execute(q_all).fetchall()
        assert exp_all[0][0] == exp_filtered[0][0] + 255, (exp_all, exp_filtered)

    with tenzza.connect(
        str(shell_db),
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET TimeZone = 'UTC'")
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        assert len(gpu.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(tzdb_path)]).fetchall()) > 0

        st0 = tenzza.storage_stats(gpu)
        r0 = int(st0.get("resident_bytes", 0))
        ev0 = int(st0.get("eviction_count", 0))

        # Warm both `i` and `x` via the filtered query and verify compacted DICT_FSST residency.
        prev_native = int(tenzza.status(gpu)["native_query_executions"])
        actual_warm = gpu.execute(q_filtered).fetchall()
        _assert_rows_typed_equal(actual_warm, exp_filtered, q_filtered)
        _assert_native_no_host(gpu, prev_native, q_filtered)
        st_warm = tenzza.storage_stats(gpu)
        r1 = int(st_warm.get("resident_bytes", 0))
        assert (
            st_warm["storage_backend"] == "tzdb"
            and st_warm["col_layout"] == "COL_VARCHAR_NATIVE_COMP"
        ), st_warm
        assert r1 > r0 and r1 - r0 < int(uniq_bytes_x), (
            f"Expected compacted DICT_FSST on x: {st_warm}, delta={r1 - r0}, uniq={uniq_bytes_x}"
        )
        assert int(st_warm["eviction_count"]) == ev0, st_warm

        # Clamp live headroom to ~4 MiB above current live store+query+scratch (~3.4..4.4 MiB
        # entering ResolveTryCastFsstOverflow -> safe_live_budget <= ~3.3 MiB < 6 MiB).
        live = int(
            gpu.execute(
                "SELECT store_live_bytes + query_live_bytes + scratch_live_bytes "
                "FROM tenzza_memory_stats()"
            ).fetchone()[0]
        )
        budget_mb = ((live + (4 << 20)) + (1 << 20) - 1) >> 20
        monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(budget_mb))
        ev_tight = int(tenzza.storage_stats(gpu)["eviction_count"])

        # 1. Filtered-out 6 MiB entry MUST NOT be decoded -> succeeds cleanly with 0 evictions.
        prev_native = int(tenzza.status(gpu)["native_query_executions"])
        actual_filt_tight = gpu.execute(q_filtered).fetchall()
        _assert_rows_typed_equal(actual_filt_tight, exp_filtered, q_filtered)
        _assert_native_no_host(gpu, prev_native, q_filtered)
        assert int(tenzza.storage_stats(gpu)["eviction_count"]) == ev_tight, (
            f"Unexpected eviction on filtered tight-VRAM query (budget={budget_mb} MiB, live={live})"
        )

        # 2. Unfiltered query includes active 6 MiB entry (> max_single_decode_cap) -> graceful
        #    TENZZA_EXPR_ERR_DEVICE_ALLOC error, zero evictions, and no silent wrong NULL.
        with pytest.raises(duckdb.Error) as exc_info:
            gpu.execute(q_all).fetchall()
        err_msg = str(exc_info.value)
        assert (
            "device allocation failed" in err_msg.lower()
            or "tenzza_expr_eval_try_cast_varchar" in err_msg
        ), f"Unexpected tight-VRAM error message: {err_msg}"
        assert int(tenzza.storage_stats(gpu)["eviction_count"]) == ev_tight, (
            f"Unexpected eviction on single-entry headroom rejection (budget={budget_mb} MiB)"
        )

        # 3. Release clamp and verify clean full recovery with exact DuckDB 1.3.0 parity.
        monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
        prev_native = int(tenzza.status(gpu)["native_query_executions"])
        actual_recovered = gpu.execute(q_all).fetchall()
        _assert_rows_typed_equal(actual_recovered, exp_all, q_all)
        _assert_native_no_host(gpu, prev_native, q_all)
        assert int(tenzza.storage_stats(gpu)["eviction_count"]) == ev_tight, q_all
