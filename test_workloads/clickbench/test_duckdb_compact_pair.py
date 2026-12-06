"""Strict query-local pair counts and the opt-out from execution residency."""
import ctypes
from pathlib import Path
import tempfile
import unittest

import duckdb
import torch


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm device required')
class CompactPairTest(unittest.TestCase):
    def test_frozen_unordered_groups(self):
        import duckdb.duckdb as duckdb_lib
        ctypes.CDLL(duckdb_lib.__file__, mode=ctypes.RTLD_GLOBAL)
        from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frozen.duckdb'
            with duckdb.connect(str(path), config={"threads": 1}) as oracle:
                # This includes repeated seed keys, NULL and embedded-NUL keys,
                # and enough matching rows to exceed the small counter budget.
                oracle.execute("""CREATE TABLE dense AS SELECT CASE WHEN i%3=0
                    THEN NULL ELSE (-9223372036854775808)::BIGINT END a,
                    CASE i%3 WHEN 0 THEN NULL WHEN 1 THEN '' ELSE 'x'||chr(0)||'y' END b
                    FROM range(300003) t(i)""")
                oracle.execute("""CREATE TABLE sparse AS SELECT CASE WHEN i%7=0
                    THEN NULL ELSE i%13003 END::BIGINT a,
                    CASE i%3 WHEN 0 THEN NULL WHEN 1 THEN '' ELSE 'x'||chr(0)||'y' END b
                    FROM range(300003) t(i)""")
                expected = {table: set(oracle.execute(
                    f'SELECT a,b,count(*) FROM {table} GROUP BY a,b').fetchall())
                    for table in ('dense', 'sparse')}
            for table, limit, offset in [('dense', 3, 0), ('dense', 9, 0),
                                         ('sparse', 10, 0), ('sparse', 10, 2)]:
                sql = f'SELECT a,b,count(*) FROM {table} GROUP BY a,b LIMIT {limit} OFFSET {offset}'
                executor = _TqexSqlExecutor(database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True)
                try:
                    executor.configure_first_execution()
                    _, _, rows, status = executor.measure(0, sql)
                finally:
                    executor.close()
                self.assertEqual(status['native_physical_children'], 0)
                self.assertEqual(status['cpu_fallback_executions'], 0)
                self.assertEqual(len(set(rows)), min(limit, len(expected[table]) - offset))
                self.assertTrue(set(rows).issubset(expected[table]))

    def test_timestamp_minute_triplets(self):
        import duckdb.duckdb as duckdb_lib
        ctypes.CDLL(duckdb_lib.__file__, mode=ctypes.RTLD_GLOBAL)
        from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'triples.duckdb'
            with duckdb.connect(str(path), config={"threads": 1}) as oracle:
                oracle.execute("""CREATE TABLE t AS SELECT CASE WHEN i%3=0 THEN NULL ELSE i%5 END a,
                    CASE i%4 WHEN 0 THEN NULL WHEN 1 THEN '' ELSE 'x'||chr(0)||'y' END b,
                    CASE i%9 WHEN 0 THEN NULL WHEN 1 THEN TIMESTAMP 'infinity'
                    WHEN 2 THEN TIMESTAMP '-infinity' WHEN 3 THEN make_timestamp(-1)
                    WHEN 4 THEN make_timestamp(-3600000001) WHEN 5 THEN make_timestamp(3600000000)
                    WHEN 6 THEN make_timestamp(-60000000) WHEN 7 THEN make_timestamp(0)
                    ELSE make_timestamp(3660000000) END ts FROM range(250003) t(i)""")
                queries = ['SELECT '+order+',count(*) n FROM t GROUP BY 1,2,3 '
                           'ORDER BY n DESC LIMIT 1024' for order in
                           ('a,b,extract(minute from ts)', 'extract(minute from ts),b,a')]
                expected = [oracle.execute(sql).fetchall() for sql in queries]
            for sql, ref in zip(queries, expected):
                e = _TqexSqlExecutor(database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True)
                try:
                    e.configure_first_execution()
                    _, _, rows, status = e.measure(0, sql)
                    self.assertCountEqual(rows, ref)
                    self.assertEqual([r[-1] for r in rows], [r[-1] for r in ref])
                    self.assertEqual(status['native_physical_children'], 0)
                    self.assertEqual(status['cpu_fallback_executions'], 0)
                finally:
                    e.close()

    def test_exact_pairs_and_residency(self):
        import duckdb.duckdb as duckdb_lib
        ctypes.CDLL(duckdb_lib.__file__, mode=ctypes.RTLD_GLOBAL)
        from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pairs.duckdb'
            with duckdb.connect(str(path), config={"threads": 1}) as oracle:
                oracle.execute("""CREATE TABLE t AS SELECT CASE i%11 WHEN 0 THEN NULL
                    WHEN 1 THEN -9223372036854775808::HUGEINT ELSE i%17-8 END::BIGINT a,
                    CASE i%7 WHEN 0 THEN NULL WHEN 1 THEN '' WHEN 2 THEN 'x'||chr(0)
                    WHEN 3 THEN 'x'||chr(0)||'y' ELSE chr(38634) END b
                    FROM range(250000) t(i)""")
                ref = oracle.execute('SELECT a,b,count(*) n,min(rowid) f FROM t '
                                     'GROUP BY a,b ORDER BY n DESC,f').fetchall()
            expected = [(a,b,n) for a,b,n,_ in ref]
            def connect():
                return _TqexSqlExecutor(database_path=path, mode='tqex-gpu',
                                        device='cuda:0', require_native=True)
            sql = 'SELECT a,b,count(*) n FROM t GROUP BY a,b ORDER BY n DESC LIMIT 1024'
            for strict_from_start in (True, False):
                e = connect()
                try:
                    if not strict_from_start:
                        normal = [e.measure(0, sql)[3] for _ in range(4)]
                        self.assertTrue(any(s['aggregate_batch_cache_bytes'] > 0 and
                                            not s['aggregate_batch_cache_hit'] for s in normal))
                        self.assertTrue(normal[-1]['aggregate_batch_cache_hit'])
                        e.connection.execute('SET tqex_execution_cache=false')
                        disabled = e.measure(0, sql)[3]
                        self.assertEqual(disabled['aggregate_batch_cache_bytes'], 0)
                        self.assertFalse(disabled['aggregate_batch_cache_hit'])
                        continue  # A populated connection is never a strict first execution.
                    e.configure_first_execution()
                    for query, wanted in ((sql, expected),
                            ('SELECT b,a,count(*) n FROM t GROUP BY b,a ORDER BY n DESC '
                             'LIMIT 19 OFFSET 3', [(b,a,n) for a,b,n in expected[3:22]])):
                        _, _, rows, status = e.measure(0, query)
                        self.assertEqual(list(rows), wanted)
                        self.assertEqual(status['aggregate_batch_cache_bytes'], 0)
                        self.assertFalse(status['aggregate_batch_cache_hit'])
                        self.assertEqual(status['native_physical_children'], 0)
                        self.assertEqual(status['cpu_fallback_executions'], 0)
                    rows = e.measure(0, 'SELECT a,b,count(*) FROM t GROUP BY a,b LIMIT 10')[2]
                    self.assertEqual(len(set(rows)), 10)
                    self.assertTrue(set(rows).issubset(expected))
                finally:
                    e.close()


if __name__ == '__main__':
    unittest.main()
