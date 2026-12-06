"""Query-local filtered UTF-8 length averages and candidate overflow recovery."""
import ctypes
from pathlib import Path
import tempfile
import unittest

import duckdb
import torch


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
class FusedLengthAverageTest(unittest.TestCase):
    def test_sql_and_rescan(self):
        import duckdb.duckdb as duckdb_lib
        ctypes.CDLL(duckdb_lib.__file__, mode=ctypes.RTLD_GLOBAL)
        from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'rows.duckdb'
            with duckdb.connect(str(path), config={"threads": 1}) as c:
                c.execute('CREATE TABLE t(k INTEGER,s VARCHAR)')
                c.executemany('INSERT INTO t VALUES (?,?)', [
                    (None, '\u4e2d'), (None, None), (None, ''), (-2**31, 'x\0x'),
                    (-2**31, '\U0001f600yz'), (-1, ''), (-1, None), (0, 'abcd'),
                    (0, 'bcde'), (2**31-1, 'ab')])
                c.execute("CREATE TABLE many AS SELECT i::INTEGER k, repeat('z', i+1) s FROM range(1025) t(i)")
                fmt = "SELECT k,AVG(length(s)) l,COUNT(*) c FROM {} WHERE s<>'' GROUP BY k HAVING COUNT(*)>{} ORDER BY l DESC LIMIT 25 {}"
                queries = [fmt.format('t',cut,offset) for cut,offset in
                           [(0,''), (1,''), (0,'OFFSET 2'), (5,'')]]
                queries.append(fmt.format('many',0,''))
                queries.append(fmt.format('t', 0, '').replace('length(s)', 'strlen(s)'))
                c.execute('CREATE TABLE referers(Referer VARCHAR)')
                c.executemany('INSERT INTO referers VALUES (?)', [
                    ('https://www.alpha.example/\u4e2d',), ('https://alpha.example/\U0001f600',),
                    ('https://beta.example/abcd',), ('https://beta.example/abcde',),
                    ('',), (None,),
                ])
                queries.append(
                    r"SELECT regexp_replace(Referer, '^https?://(?:www\.)?([^/]+)/.*$', '\1') k, "
                    "AVG(strlen(Referer)) l, COUNT(*) c, MIN(Referer) FROM referers "
                    "WHERE Referer<>'' GROUP BY k HAVING COUNT(*)>0 ORDER BY l DESC LIMIT 25"
                )
                expected = [c.execute(q).fetchall() for q in queries]
            for q, ref in zip(queries, expected):
                with self.subTest(q=q):
                    e = _TqexSqlExecutor(database_path=path, mode='tqex-gpu', device='cuda:0', require_native=True)
                    try:
                        e.configure_first_execution()
                        _, _, rows, s = e.measure(0, q)
                        self.assertEqual(list(rows),ref)
                        self.assertEqual(s['native_physical_children'],0)
                        self.assertEqual(s['cpu_fallback_executions'],0)
                    finally:
                        e.close()
