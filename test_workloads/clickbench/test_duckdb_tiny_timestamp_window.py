import ctypes
import os

import duckdb
import pytest


def test_timestamp_string_prefix_ties_and_fallback(tmp_path, monkeypatch, capfd):
    if os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE") != "cuda:0":
        pytest.skip("requires a ROCm GPU")
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    path = tmp_path / "raw_timestamp_window.duckdb"
    with duckdb.connect(str(path), config={"threads": 8}) as con:
        con.execute("""
            CREATE TABLE events AS SELECT
                make_timestamp((i//20)*1000000) ts,
                CASE WHEN i%19=0 THEN NULL WHEN i%13=0 THEN ''
                     ELSE chr(65+(i%23)::INTEGER) || chr(0) || (i%109)::VARCHAR END s
            FROM range(10000000) t(i)
        """)
        base = "SELECT s FROM events WHERE s <> '' {} ORDER BY ts, s LIMIT 10"
        queries = [
            (base.format(""), True),
            (base.format("AND ts >= TIMESTAMP '1970-01-02'"), False),
        ]
        expected = [con.execute(sql).fetchall() for sql, _ in queries]
    monkeypatch.setenv("TQEX_BOUND_PROFILE", "1")
    engine = _TqexSqlExecutor(database_path=path, mode="tqex-gpu", device="cuda:0", require_native=True)
    try:
        for (sql, accelerated), oracle in zip(queries, expected):
            _, _, rows, status = engine.measure(0, sql)
            assert list(rows) == oracle
            assert status["cpu_fallback_executions"] == status["native_physical_children"] == 0
            trace = capfd.readouterr().err
            admitted = "window timestamp_prefix rows=" in trace or "window timestamp_point_fetch rows=" in trace
            assert admitted == accelerated, trace
    finally:
        engine.close()
