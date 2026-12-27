# SPDX-License-Identifier: Apache-2.0
# The temporal handling and synchronization changes are licensed under LicenseRef-MITNAR-1.0.
"""Validate device temporal parsing against DuckDB with exact timestamp units."""

from __future__ import annotations

import os
from pathlib import Path
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


def _load_inputs(con: duckdb.DuckDBPyConnection) -> None:
    offsets = [
        "+01", "-00:30", "+0230", "-04:30:15", "+12:", "+05:30:", "+02:60", "+99:90",
        "+023015", "+02:0304", "+0203:45", "Z", "z", "+1", "+00:00:01!", "", None,
    ]
    nanos = [
        "1677-09-21 12:00:00.123", "1677-09-22 00:00:00.001",
        "2262-04-11 23:47:16.854775806", "2262-04-11 23:47:16.854775807",
        "2262-04-11 23:47:16.854775808", "2024-02-29 00:00:00.123456789",
        "2023-02-29 00:00:00.123456789", "epoch", "infinity", "-infinity", None,
    ]
    zoned = [
        "2023-12-31 23:59:59.999999999+00", "2024-01-01 00:00:00.000000500-01:30",
        "2024-01-01 00:00:00.000000499+02", "2024-01-01 00:00:00.000001500Z",
        "2024-01-01 00:00:00.1-00:00:03", "2023-02-29 00:00:00.5+00", None,
    ]
    ordinals = [
        "2023-Feb-001", "2023-Feb-035", "2023-Feb-366", "2024-Mar-060",
        "2024-Jan-000", "2024-Feb-367", "2023-Bad-035", "2024-02-29-001",
        "2023-02-29-060", "2023-02-28-367", "2023-002-003", None,
    ]
    offsets.extend(["  +05:30", " +00  ", "  epoch", "  -infinity"])
    columns = [offsets, nanos, zoned, ordinals]
    count = max(map(len, columns))
    rows = [(i, *(col[i % len(col)] for col in columns)) for i in range(count)]
    con.execute("CREATE TABLE cases(id INT, offstr VARCHAR, ns VARCHAR, zoned VARCHAR, ordinal VARCHAR)")
    con.executemany("INSERT INTO cases VALUES (?, ?, ?, ?, ?)", rows)
    con.execute(
        "CREATE TABLE samples AS SELECT i * ? + id AS k, offstr, ns, zoned, ordinal "
        "FROM cases CROSS JOIN range(256) t(i)", [count]
    )


def _queries() -> list[str]:
    sql = []
    for column, fmt in [
        ("offstr", "%z"),
        ("ns", "%Y-%m-%d %H:%M:%S.%n"),
        ("zoned", "%Y-%m-%d %H:%M:%S.%n%z"),
        ("ordinal", "%Y-%b-%j"),
        ("ordinal", "%Y-%m-%d-%j"),
        ("ordinal", "%Y-%j-%j"),
    ]:
        # Exercise the stored column and a materialized string expression.
        sql.append(
            f"SELECT try_strptime({column}, '{fmt}') AS parsed, "
            f"try(strptime({column}, '{fmt}')) AS guarded, "
            f"try_strptime(substring('!' || {column}, 2), '{fmt}') AS derived "
            "FROM samples ORDER BY k"
        )
    sql.append(
        "SELECT try_cast(zoned AS TIMESTAMP) AS ts, try_cast(zoned AS TIMESTAMP_MS) AS ms, "
        "try_cast(zoned AS TIMESTAMP_NS) AS ns FROM samples ORDER BY k"
    )
    sql.append("SELECT epoch_us(try_cast(zoned AS TIME)) AS tod FROM samples ORDER BY k")
    return sql


def _results(con: duckdb.DuckDBPyConnection, sql: str) -> dict:
    # Python datetime loses sub-microsecond values. Keep the native unit and NULL mask.
    columns = con.execute(sql).fetchnumpy()
    return {name: (v.dtype, v.astype('int64').tolist()) for name, v in columns.items()}


@pytest.mark.parametrize("disabled", [False, True])
def test_temporal_parsing_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: bool) -> None:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("A native device is required for temporal parsing")
    db = tmp_path / "temporal.duckdb"
    with duckdb.connect(str(db), config={"threads": "2"}) as cpu:
        cpu.execute("SET TimeZone='UTC'")
        _load_inputs(cpu)
        expected = {sql: _results(cpu, sql) for sql in _queries()}

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True) as gpu:
        gpu.execute("SET TimeZone='UTC'")
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, oracle in expected.items():
            actual = _results(gpu, sql)
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza", (sql, status)
            assert status["support_code"] == "SUPPORTED", (sql, status)
            assert status["cpu_fallback_executions"] == 0, (sql, status)
            assert not re.search(r"host_scalar_rows=[1-9]", str(status["support_message"])), (sql, status)
            assert actual == oracle, sql


@pytest.mark.parametrize("disabled", [False, True])
def test_temporal_construction_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: bool) -> None:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("A native device is required for temporal construction")
    db = str(tmp_path / "construction.duckdb")
    queries = [
        "SELECT id, epoch_us(to_seconds(z)), epoch_us(TIMESTAMP '1970-01-01' + to_seconds(z)) "
        "FROM edges ORDER BY id",
        "SELECT id, epoch_us(to_milliseconds(ms)), epoch_us(TIMESTAMP '1970-01-01' + to_milliseconds(ms)) "
        "FROM edges ORDER BY id",
        "SELECT id, make_time(12,10,sec), epoch_us(make_timestamptz(2024, 2, d, h, 0, 0.125, 'UTC')) "
        "FROM edges ORDER BY id",
        "SELECT id, TRY(make_timestamp_ns(ns)) IS NULL FROM edges ORDER BY id",
        "SELECT id, make_timestamp_ns(ns) IS NULL FROM edges WHERE id >= 2 ORDER BY id",
    ]
    with duckdb.connect(db, config={"threads": "2"}) as cpu:
        cpu.execute("SET TimeZone='UTC'")
        cpu.execute("""
            CREATE TABLE edges AS
            SELECT id, z::DOUBLE AS z, ms::DOUBLE AS ms, sec::DOUBLE AS sec,
                   d::BIGINT AS d, h::BIGINT AS h, ns::BIGINT AS ns
            FROM (VALUES
                (0, 9100000000000, 9100000000000000, 60.0, 30, 31, 9223372036854775807),
                (1,-9100000000000,-9100000000000000, 0.0000005, 29, 12, -9223372036854775807),
                (2, 0.0000015, 0.0015, 59.9999999, 1, 0, 0),
                (3, 1.25, 1.25, 12.012345, 1, 11, 12345678),
                (4, NULL, NULL, NULL, NULL, NULL, NULL)
            ) t(id,z,ms,sec,d,h,ns)
        """)
        expected = [cpu.execute(q).fetchall() for q in queries]
        assert expected[0][0][1:] == (9100000000000000000, 9100000000000000000)
        assert expected[3] == [(0, True), (1, True), (2, False), (3, False), (4, True)]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True) as gpu:
        gpu.execute("SET TimeZone='UTC'")
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for q, rows in zip(queries, expected):
            assert gpu.execute(q).fetchall() == rows, q
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert not re.search(r"host_scalar_rows=[1-9]", str(status["support_message"])), status
        with pytest.raises(duckdb.ConversionException):
            gpu.execute("SELECT make_timestamp_ns(ns) FROM edges").fetchall()
