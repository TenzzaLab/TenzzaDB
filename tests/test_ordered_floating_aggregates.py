# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Ordered reductions follow DuckDB's incremental update and finalization order."""
import os

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _setup(cpu):
    cpu.execute("""CREATE TABLE fp AS SELECT * FROM (VALUES
        (0,0,0,1e30::DOUBLE), (0,1,2,-1e30), (0,2,1,1.0),
        (1,0,0,1e16), (1,1,3,1.0), (1,2,2,1.0), (1,3,1,-1e16),
        (2,0,0,1.0), (2,1,1,1.1102230246251565e-16),
        (3,0,NULL,NULL), (3,1,1,NULL),
        (4,0,0,1e300), (4,1,2,1e300), (4,2,1,1e-300), (4,3,3,1e-300),
        (5,0,NULL,1e30), (5,1,0,-1e30), (5,2,1,1.0), (5,3,NULL,NULL),
        (6,0,0,'Infinity'::DOUBLE), (7,0,1,'NaN'::DOUBLE)
    ) t(g,i,j,v)""")
    cpu.execute("""CREATE TABLE blocks AS SELECT i, i%67 AS g,
        CASE i%3 WHEN 0 THEN 1e20::DOUBLE WHEN 1 THEN 1.0 ELSE -1e20 END AS v
        FROM range(12345) t(i)""")
    cpu.execute("PRAGMA force_compression = 'uncompressed'")
    cpu.execute("""CREATE TABLE signed_zeros AS
        SELECT * FROM (VALUES ('-0'::DOUBLE), ('0'::DOUBLE), (6.0), (6.0)) t(x)""")
    cpu.execute("CHECKPOINT")


def _queries():
    wide = ", ".join([f"i%{k} DESC" for k in range(2, 19)] + ["i"])
    return [
        "SELECT sum(v ORDER BY i), sum(v ORDER BY j), avg(v ORDER BY i), avg(v ORDER BY j), "
        "fsum(v ORDER BY i), fsum(v ORDER BY j) FROM fp WHERE g=0",
        "SELECT g, sum(v ORDER BY j NULLS FIRST,i), avg(v ORDER BY j DESC NULLS LAST,i), "
        "fsum(v ORDER BY i), favg(v ORDER BY i), product(v ORDER BY j,i) FROM fp GROUP BY g ORDER BY g",
        "SELECT g, sumkahan(v ORDER BY i), kahan_sum(v ORDER BY j,i), sum(v ORDER BY i), "
        "avg(v ORDER BY i) FILTER (WHERE i>1), count(*) FROM fp GROUP BY g ORDER BY g",
        "SELECT product(v ORDER BY i), product(v ORDER BY j) FROM fp WHERE g=4",
        "SELECT g, sum(DISTINCT v ORDER BY abs(v) DESC,v), avg(DISTINCT v ORDER BY abs(v),v), "
        "fsum(DISTINCT v ORDER BY v DESC) FROM fp WHERE g<4 GROUP BY g ORDER BY g",
        "SELECT sum(v::FLOAT ORDER BY i DESC), avg(v::FLOAT ORDER BY i) FROM fp WHERE g=0",
        "SELECT g, sum(v ORDER BY i), fsum(v ORDER BY i DESC), favg(v ORDER BY i) "
        "FILTER (WHERE i%5<>0) FROM blocks GROUP BY g ORDER BY g",
        f"SELECT sum(v ORDER BY {wide}), avg(v ORDER BY i DESC) FROM blocks",
        "SELECT avg(DISTINCT x ORDER BY signbit(x)), favg(DISTINCT x ORDER BY signbit(x)), "
        "avg(DISTINCT x ORDER BY x) FROM signed_zeros",
    ]


@pytest.mark.parametrize("disabled", [0, 1])
def test_ordered_floating_reductions(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "ordered_float.db")
    queries = _queries()
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        _setup(cpu)
        expected = [cpu.execute(sql).fetchall() for sql in queries]
        assert expected[0] == [(1.0, 0.0, 1 / 3, 0.0, 1.0, 0.0)]
        assert expected[-1] == [(2.0, 2.0, 3.0)]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(db, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, rows in zip(queries, expected):
            # Compare signed zeros exactly and treat NaNs in equal positions as equal.
            assert repr(gpu.execute(sql).fetchall()) == repr(rows), sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
