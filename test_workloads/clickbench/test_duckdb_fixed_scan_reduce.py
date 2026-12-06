"""SQL admission and exact results for query-local fixed-width reductions."""
import ctypes
import os

import duckdb
import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason='ROCm required'
)


def assert_matches_duckdb(path, queries, trace, capfd, *, strict_first=False):
    import duckdb.duckdb as duckdb_lib

    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

    ctypes.CDLL(duckdb_lib.__file__, mode=ctypes.RTLD_GLOBAL)
    with duckdb.connect(str(path), read_only=True, config={'threads': 8}) as reference:
        expected = [reference.execute(sql).fetchall() for sql in queries]
    for sql, rows in zip(queries, expected):
        engine = _TqexSqlExecutor(
            database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True
        )
        try:
            if strict_first:
                engine.configure_first_execution()
            _, _, actual, status = engine.measure(0, sql)
            assert list(actual) == rows, sql
            assert status['native_physical_children'] == 0
            assert status['cpu_fallback_executions'] == 0
            log = capfd.readouterr().err
            if trace and os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') == 'cuda:0':
                assert trace in log, sql
        finally:
            engine.close()


def test_integer_affine_sum_with_nulls_and_empty_table(tmp_path, monkeypatch, capfd):
    path = tmp_path / 'affine.duckdb'
    with duckdb.connect(str(path), config={'threads': 8}) as con:
        con.execute('CREATE TABLE mixed AS SELECT '
                    '(CASE WHEN i % 11 = 0 THEN NULL ELSE i % 17 - 12 END)::SMALLINT k '
                    'FROM range(1400000) t(i)')
        con.execute('CREATE TABLE nulls(k SMALLINT)')
        con.execute('INSERT INTO nulls VALUES (NULL), (NULL)')
        con.execute('CREATE TABLE empty(k SMALLINT)')
    monkeypatch.setenv('TQEX_FIXED_SCAN_REDUCE_TRACE', '1')
    select = 'SELECT sum(k), sum(k+1), sum(k+8) FROM {}'
    # Empty/all-NULL statistics may keep the generic plan. Both results
    # must still preserve SQL SUM's NULL and COUNT's zero.
    assert_matches_duckdb(path, [select.format('mixed')], 'path=affine_integer_sum', capfd,
                          strict_first=True)
    assert_matches_duckdb(path, [select.format('nulls'), select.format('empty')], None, capfd)


def test_integer_grouped_affine_output_and_offset(tmp_path, monkeypatch, capfd):
    path = tmp_path / 'groups.duckdb'
    with duckdb.connect(str(path), config={'threads': 8}) as con:
        con.execute('CREATE TABLE groups(k INTEGER)')
        for count, key in enumerate((None, -20, 0, 90, 2**31 - 1), 1):
            con.execute('INSERT INTO groups SELECT ?::INTEGER FROM range(?)', [key, count])
        con.execute('INSERT INTO groups VALUES (NULL), (NULL), (NULL), (NULL), (NULL)')
    monkeypatch.setenv('TQEX_NUMERIC_COUNT_TRACE', '1')
    sql = ('SELECT k, k-1, k-2, count(*) n FROM groups '
           'GROUP BY k, k-1, k-2 ORDER BY n DESC LIMIT 3 OFFSET 1')
    assert_matches_duckdb(path, [sql], 'TQEX_NUMERIC_COUNT finish rc=0', capfd,
                          strict_first=True)


def test_storage_filtered_minutes_boundaries_and_null_order(tmp_path, monkeypatch, capfd):
    path = tmp_path / 'minutes.duckdb'
    with duckdb.connect(str(path), config={'threads': 8}) as con:
        con.execute("CREATE TABLE events AS SELECT 0 id, TIMESTAMP '1970-01-01' ts "
                    "FROM range(10000000)")
        con.execute("INSERT INTO events VALUES (1, '1969-12-31 23:59:59.999999'), "
                    "(1, '1969-12-31 23:59:00'), (1, '1970-01-01 00:00:01'), "
                    "(1, '1970-01-01 00:02:00'), (1, NULL), (1, NULL), (2, '1970-01-01')")
        con.execute("INSERT INTO events VALUES (3, 'infinity'), (3, '-infinity'), (3, NULL), "
                    "(4, '1970-01-01'), (4, '1971-01-01')")
    # The fixture crosses the scan pushdown threshold by a few rows.
    monkeypatch.setenv('TQEX_NATIVE_GROUPED_MAX_GROUPS', '11000000')
    monkeypatch.setenv('TQEX_FIXED_SCAN_REDUCE_TRACE', '1')
    select = ("SELECT date_trunc('minute', ts) m, count(*) n FROM events "
              "WHERE id={} GROUP BY m ORDER BY m {} LIMIT 2 OFFSET 1")
    assert_matches_duckdb(path, [select.format(1, order) for order in
                               ('ASC NULLS FIRST', 'DESC NULLS LAST', 'ASC NULLS LAST')],
                          'path=minute_count', capfd)
    assert_matches_duckdb(path, [select.format(key, 'ASC NULLS FIRST') for key in (3, 4)],
                          None, capfd)
