import ctypes
import os

import duckdb
import pytest


def test_timestamp_prefix_window_and_retry(tmp_path, monkeypatch, capfd):
    if os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE") != "cuda:0":
        pytest.skip("requires a ROCm GPU")
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    path = tmp_path / "timestamp_prefix.duckdb"
    with duckdb.connect(str(path), config={"threads": 8}) as cpu:
        cpu.execute("""
            CREATE TABLE events AS SELECT
                make_timestamp(i*1000000) AS event_time,
                CASE WHEN i%1000 <> 0 AND i < 70000 THEN 'test-dense-key'
                     WHEN i%1000 <> 0 THEN ''
                     WHEN i < 50000 THEN 'test-first-key'
                     WHEN i BETWEEN 1000000 AND 1100000 THEN 'test-later-key'
                     WHEN i > 9920000 THEN 'test-tail-key'
                     ELSE '' END AS url,
                i AS row_value,
                (i%7)::SMALLINT AS code, (i%3)::SMALLINT AS code2,
                'payload' AS message, 'other' AS label,
                (i%19)::SMALLINT AS code3, (i%32)::SMALLINT AS code4,
                (i%41)::SMALLINT AS code5
            FROM range(10000000) t(i)
        """)
        test_cases = []
        for needle, order, trace in (
            ("first", "ASC", "window timestamp_prefix rows="),
            ("later", "ASC", "window timestamp_prefix_retry rows=0"),
            ("dense", "ASC", "window timestamp_prefix_retry rows="),
            ("tail", "DESC", "window timestamp_prefix rows="),
        ):
            sql = f"SELECT * FROM events WHERE url LIKE '%{needle}%' ORDER BY event_time {order} LIMIT 10"
            test_cases.append((sql, cpu.execute(sql).fetchall(), trace))
    monkeypatch.setenv("TQEX_BOUND_PROFILE", "1")
    target = _TqexSqlExecutor(database_path=path, mode="tqex-gpu", device="cuda:0", require_native=True)
    try:
        for sql, expected, trace in test_cases:
            _, _, rows, status = target.measure(0, sql)
            assert list(rows) == expected
            assert status["cpu_fallback_executions"] == status["native_physical_children"] == 0
            assert trace in capfd.readouterr().err
    finally:
        target.close()
