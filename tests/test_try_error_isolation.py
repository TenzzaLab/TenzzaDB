# SPDX-License-Identifier: Apache-2.0
"""TRY keeps row errors separate from input NULLs and unrelated exceptions."""

import os
import re
import sys

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_CREATE = """
CREATE TABLE t AS
SELECT i::INTEGER AS id,
       CASE WHEN i%7=0 THEN NULL WHEN i%3=0 THEN i ELSE 9223372036854775807 END::BIGINT AS a,
       CASE WHEN i%7=0 THEN NULL WHEN i%3=0 THEN '12' ELSE 'bad' END AS s,
       CASE WHEN i%9=0 THEN NULL WHEN i%2=0 THEN 31 ELSE 12 END::BIGINT AS h,
       CASE WHEN i%9=0 THEN NULL WHEN i%2=0 THEN 30 ELSE 29 END::BIGINT AS d,
       CASE WHEN i%5=0 THEN 999999 ELSE 2024 END::BIGINT AS y
FROM range(8193) r(i);
CREATE TABLE edge AS
SELECT id, z, TIMESTAMP '1970-01-01' AS ts FROM (VALUES
    (0, 9100000000000::DOUBLE), (1, -9100000000000), (2, 9223372036854.77),
    (3, 9223372036854.78), (4, 9223372036854.775), (5, -9223372036854.775),
    (6, -9223372036854776), (7, 9223372036854776), (8, 9100000000000000),
    (9, -9100000000000000), (10, 0.0000005), (11, 0.0000015), (12, 1e308),
    (13, 'Infinity'::DOUBLE), (14, 'NaN'::DOUBLE), (15, NULL)
) v(id,z)
"""

# DuckDB 1.3.0's scalar TRY replay allocates a one-row intermediate.
# A failing CASE/COALESCE can write at the original selection index. For
# those projections use a non-throwing reference over the same input rows.
def _probe(expr, reference=None, source="t"):
    suffix = f" FROM {source} ORDER BY id"
    return f"SELECT id, {expr}{suffix}", f"SELECT id, {reference or expr}{suffix}"


_PROBES = (
    _probe("TRY(a+1)"),
    _probe("TRY(coalesce(a+1, -7))", "CASE WHEN a IS NULL THEN -7 ELSE TRY_CAST(a::HUGEINT + 1 AS BIGINT) END"),
    _probe("TRY((a+1) IS NULL)", source="t WHERE id%4<>2"),
    _probe("TRY(CASE WHEN id%2=0 THEN 3 ELSE a+1 END)",
           "CASE WHEN id%2=0 THEN 3 ELSE TRY_CAST(a::HUGEINT + 1 AS BIGINT) END"),
    _probe("TRY(s::INTEGER + 10)"),
    _probe("TRY(make_date(2024, 2, d)), TRY(make_time(h, 0, 0))"),
    _probe("TRY(make_timestamptz(y, 2, d, 0, 0, 0, 'UTC'))"),
    _probe("make_timestamptz(2024, 2, d, h, 0, 0.125, 'UTC')"),
    _probe("TRY(coalesce(s::INTEGER, -19))", "TRY_CAST(coalesce(s, '-19') AS INTEGER)"),
    _probe("TRY((s::INTEGER) IS NULL)"),
    _probe("TRY((s::INTEGER) IS NOT NULL)"),
    _probe("TRY(coalesce(s::INTEGER, CASE WHEN s IS NULL THEN id ELSE a+1 END))",
           "TRY_CAST(coalesce(s, id::VARCHAR) AS BIGINT)"),
    _probe("TRY(CASE WHEN id%2=3 THEN s::INTERVAL ELSE INTERVAL '1 day' END)"),
    _probe("TRY(CASE WHEN id%2=3 THEN damerau_levenshtein(s, 'a') ELSE 4 END)"),
    _probe("epoch_us(TRY(to_seconds(z)))", source="edge"),
    _probe("epoch_us(TRY(to_milliseconds(z)))", source="edge"),
    _probe("epoch_us(TRY(ts + to_seconds(z)))", source="edge"),
    _probe("epoch_us(TRY(ts - to_milliseconds(z)))", source="edge"),
)


@pytest.mark.parametrize("disable", [False, True], ids=["DS0", "DS1"])
def test_try_row_errors(tmp_path, monkeypatch, disable):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu" or device.startswith("metal") or sys.platform == "darwin":
        pytest.skip("Row-level error reporting requires CUDA or ROCm")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disable)))
    db = str(tmp_path / "errors.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone='UTC'")
        cpu.execute(_CREATE)
        expected = [cpu.execute(reference).fetchall() for _, reference in _PROBES]
        for rows in expected:
            assert all(prev[0] < cur[0] for prev, cur in zip(rows, rows[1:]))

    con = tenzza.connect(db, mode="gpu", read_only=True, device=device, require_native=True, cpu_threads=2)
    try:
        con.execute("SET TimeZone='UTC'")
        if disable:
            con.execute("SET tenzza_disable_specializations = true")
        for (sql, _), rows in zip(_PROBES, expected):
            actual = con.execute(sql).fetchall()
            status = tenzza.status(con)
            assert status["selected_engine"] == "tenzza", (sql, status)
            assert status["cpu_fallback_executions"] == 0, (sql, status)
            assert not re.search(r"host_scalar_rows=[1-9]", status["support_message"] or ""), (sql, status)
            assert actual == rows, sql
        with pytest.raises(duckdb.OutOfRangeException):
            con.execute("SELECT TRY(a + 1), a + 2 FROM t").fetchall()
        for expr in ("to_seconds(z)", "to_milliseconds(z)", "ts+to_seconds(z)", "ts-to_milliseconds(z)"):
            with pytest.raises(duckdb.OutOfRangeException):
                con.execute(f"SELECT {expr} FROM edge").fetchall()
        with pytest.raises(duckdb.ConversionException):
            con.execute("SELECT make_timestamptz(y, 2, d, 0, 0, 0, 'UTC') FROM t").fetchall()
    finally:
        con.close()
