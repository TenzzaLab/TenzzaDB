"""Check the cold small-window rowid path, including the fetched payload."""
import ctypes
import os

import duckdb.duckdb
import pytest


def test_late_fetch_storage_window(tmp_path, capfd, monkeypatch):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires the ROCm window backend')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.TPCH.benchmark_native_vs_duckdb import _TqexSqlExecutor

    db = tmp_path / 'samples.duckdb'
    with duckdb.connect(str(db)) as con:
        con.execute("""create table samples as select i id,
            case when i%3=0 then null else i%67 end rank_key,
            case when i%1021=0 then repeat('x', 13 + i%64) || chr(0) || 'match' || repeat('x', i%2)
                 when i%1021=1 then repeat('x', 40) || 'matxh' || repeat('x', 40)
                 else 'other' end tag,
            i%101 payload, i%17 extra from range(10000000) r(i)""")
        monkeypatch.setenv('TQEX_BOUND_PROFILE', '1')
    for order, tag, offset in [('asc', 'match', 0), ('desc', 'match', 5), ('asc', 'absent', 0)]:
        sql = (f"select * from samples where tag like '%{tag}%' "
               f"order by rank_key {order} nulls last limit 10 offset {offset}")
        with duckdb.connect(str(db), read_only=True) as oracle:
            expected = oracle.execute(sql).fetchall()
        ex = _TqexSqlExecutor(database_path=db, mode='tqex-gpu', device='cuda:0', require_native=True)
        try:
            ex.configure_first_execution()
            _, _, rows, status = ex.measure(0, sql)
        finally:
            ex.close()
        assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        assert [r[1] for r in rows] == [r[1] for r in expected]
        assert len({r[0] for r in rows}) == len(rows)
        for i, key, marker, payload, extra in rows:
            assert 0 <= i < 10000000 and i % 1021 == 0
            assert (key, marker, payload, extra) == (
                None if i % 3 == 0 else i % 67,
                'x' * (13 + i % 64) + '\0match' + 'x' * (i % 2),
                i % 101,
                i % 17,
            )
        trace = capfd.readouterr().err
        if expected:
            assert 'feedback forwarded=' in trace
            assert 'window phase=seed' not in trace
