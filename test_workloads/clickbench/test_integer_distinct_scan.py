"""Exact first-execution numeric group windows, including native retry."""
import ctypes
import os
import subprocess
import sys

import duckdb.duckdb
import pytest


def test_integer_distinct_scan(tmp_path, capfd, monkeypatch):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires ROCm integer DISTINCT')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    path = tmp_path / 'integer.duckdb'
    with duckdb.connect(str(path)) as db:
        db.execute("""create table t as select case i%11 when 0 then null when 1 then
            -2147483647-1 when 2 then 2147483647 else (i%11)::integer end k,
            case when i%11=0 then null when i%3=0 then 0 when i%7=0 then
            '-9223372036854775808'::bigint when i%17=0 then 9223372036854775807
            else i%101-50 end v, case when i%11=0 or i%5=0 then null else
            (i%127-100)::smallint end s from range(10000000) x(i)""")
    monkeypatch.setenv('TQEX_INT_DISTINCT_TRACE', '1')
    for agg, order, limit, offset in [
        ('k, count(distinct v) d', 'd', 64, 0),
        ('sum(s), k, count(distinct v) d', 'd', 4, 2),
        ('count(distinct v) d, avg(s), k', 'd', 4, 15),
        ('avg(s), count(*) c, k, count(distinct v) d, sum(s)', 'c', 64, 0),
    ]:
        sql = f'select {agg} from t group by k order by {order} desc'
        with duckdb.connect(str(path)) as db:
            cur = db.execute(sql)
            rank = [col[0] for col in cur.description].index(order)
            oracle = cur.fetchall()
        ex = _TqexSqlExecutor(database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True)
        try:
            ex.configure_first_execution()
            _, _, rows, status = ex.measure(0, f'{sql} limit {limit} offset {offset}')
            assert [r[rank] for r in rows] == [r[rank] for r in oracle[offset:offset+limit]]
            assert set(rows) <= set(oracle) and len(set(rows)) == len(rows)
            assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
            assert 'TQEX_INT_DISTINCT complete' in capfd.readouterr().err
        finally:
            ex.close()

    # Numeric aggregates have no VARCHAR dictionary requests. The default
    # dictionary policy must still allow the same streaming executor.
    sql = 'SELECT k, COUNT(DISTINCT v) AS n FROM t GROUP BY k ORDER BY n DESC LIMIT 64'
    with duckdb.connect(str(path), read_only=True, config={'threads': 8}) as db:
        expected = db.execute(sql).fetchall()
    executor = _TqexSqlExecutor(database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True)
    try:
        _, _, rows, status = executor.measure(0, sql)
        assert len(rows) == len(expected) and set(rows) == set(expected)
        assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        assert 'TQEX_INT_DISTINCT complete' in capfd.readouterr().err
    finally:
        executor.close()

    # The extension reads its budget once per process.
    env = dict(os.environ, TQEX_RESIDENT_EXECUTION_HEADROOM_BYTES=str(16 << 20))
    child = subprocess.run([sys.executable, '-m', 'test_workloads.clickbench.test_integer_distinct_scan',
                            str(path)], env=env, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr
    assert 'TQEX_INT_DISTINCT complete' not in child.stderr


if __name__ == '__main__':
    from pathlib import Path
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor
    path = Path(sys.argv[1])
    sql = 'select k, count(distinct v) n from t group by k order by n desc limit 64'
    with duckdb.connect(str(path)) as db:
        expected = db.execute(sql).fetchall()
    ex = _TqexSqlExecutor(database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True)
    try:
        ex.configure_first_execution()
        _, _, rows, status = ex.measure(0, sql)
        assert len(rows) == len(expected) and set(rows) == set(expected)
        assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
    finally:
        ex.close()
