"""Exact BIGINT count ranking, including bounded-native rescan."""
import ctypes
from pathlib import Path
import tempfile
import unittest

import duckdb
import torch


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
class NumericCountTest(unittest.TestCase):
    def test_smallint_full_window(self):
        import duckdb.duckdb as duckdb_lib
        ctypes.CDLL(duckdb_lib.__file__, mode=ctypes.RTLD_GLOBAL)
        from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'small.duckdb'
            with duckdb.connect(str(path), config={"threads": 1}) as c:
                c.execute('CREATE TABLE t(k SMALLINT)')
                c.executemany('INSERT INTO t VALUES (?)', [(None,), (None,), (-32768,), (32767,), (0,), (-1,), (1,)])
                c.execute('CREATE TABLE narrow AS SELECT (i%19)::SMALLINT k FROM range(100003) t(i)')
                c.execute('INSERT INTO narrow VALUES (NULL)')
                # Enough row groups for parallel scan: sparse survivors fit in one
                # packet per worker; dense survivors also exercise normal flushes.
                c.execute('CREATE TABLE packets AS SELECT (CASE WHEN i%97=0 THEN NULL '
                          'ELSE i%31 END)::SMALLINT k FROM range(4194307) t(i)')
                for n in (1024, 1025):
                    c.execute(f'CREATE TABLE g{n} AS SELECT (i-512)::SMALLINT k FROM range({n}) t(i)')
                query = 'SELECT k,count(*) c FROM {} {} GROUP BY k ORDER BY c DESC'
                queries = [query.format('narrow',''), query.format('narrow','WHERE k<>0'),
                           query.format('packets',''), query.format('packets','WHERE k < 3'),
                           query.format('t','')+' LIMIT 10', query.format('t','WHERE k<0')+' LIMIT 10',
                           query.format('g1024','')+' LIMIT 10',query.format('g1025','')+' LIMIT 10']
                refs = [c.execute(sql).fetchall() for sql in queries]
            for sql, ref in zip(queries, refs):
                with self.subTest(sql=sql):
                    e = _TqexSqlExecutor(database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True)
                    try:
                        e.configure_first_execution()
                        _, _, rows, status = e.measure(0, sql)
                        if 'FROM g102' in sql:
                            bound = 1025 if 'g1025' in sql else 1024
                            self.assertEqual(len(set(rows)),len(ref))
                            self.assertTrue(all(-512 <= k < bound-512 and count == 1 for k,count in rows))
                        else:
                            self.assertCountEqual(rows, ref)
                        self.assertEqual([r[1] for r in rows], [r[1] for r in ref])
                        self.assertEqual(status['native_physical_children'], 0)
                        self.assertEqual(status['cpu_fallback_executions'], 0)
                    finally:
                        e.close()

    def test_window_and_rescan(self):
        import duckdb.duckdb as duckdb_lib
        ctypes.CDLL(duckdb_lib.__file__, mode=ctypes.RTLD_GLOBAL)
        from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'keys.duckdb'
            with duckdb.connect(str(path), config={"threads": 1}) as c:
                c.execute('CREATE TABLE t(k BIGINT)')
                for n, k in enumerate((None, 0, -(1<<63), (1<<63)-1, -1, 17), 1):
                    c.execute('INSERT INTO t SELECT ?::BIGINT FROM range(?)', [k, n])
                c.execute('CREATE TABLE tied AS SELECT i::BIGINT k FROM range(2049) t(i)')
                c.execute('CREATE TABLE empty(k BIGINT)')
                fmt = 'SELECT k,COUNT(*) c FROM {} GROUP BY k ORDER BY c DESC LIMIT {}'
                cases = [(fmt.format('t', 10), False), (fmt.format('t', '3 OFFSET 2'), False),
                         (fmt.format('empty', 10), False), (fmt.format('tied', 10), True)]
                refs = [c.execute(sql).fetchall() for sql, _ in cases]
            for (sql, tied), ref in zip(cases, refs):
                with self.subTest(sql=sql):
                    e = _TqexSqlExecutor(database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True)
                    try:
                        e.configure_first_execution()
                        _, _, rows, status = e.measure(0, sql)
                        if tied:
                            self.assertEqual(len(rows), len(ref))
                            self.assertEqual(len(set(rows)), len(ref))
                            self.assertTrue(all(0 <= k < 2049 and count == 1 for k, count in rows))
                        else:
                            self.assertEqual(list(rows), ref)
                        self.assertEqual(status['native_physical_children'], 0)
                        self.assertEqual(status['cpu_fallback_executions'], 0)
                    finally:
                        e.close()
