"""Order and skew retry for selective, pushed integer projections."""
import ctypes
from pathlib import Path
import tempfile
import unittest

import duckdb
import torch


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
class SparseScanTest(unittest.TestCase):
    def test_parallel_order_and_skew_retry(self):
        import duckdb.duckdb as duckdb_lib
        ctypes.CDLL(duckdb_lib.__file__, mode=ctypes.RTLD_GLOBAL)
        from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / 'sparse.duckdb'
            with duckdb.connect(str(db), config={"threads": 1}) as conn:
                conn.execute('SET threads=1')
                conn.execute('''CREATE TABLE t AS SELECT i AS pos,
                    CASE WHEN i % 500003 = 0 THEN -1 WHEN i < 4100 THEN -2
                         WHEN i % 12 = 0 THEN NULL ELSE i END AS k,
                    CASE WHEN i % 2 = 0 THEN NULL ELSE (i%99)::INT END AS payload
                    FROM range(10000009) r(i)''')
                queries = [f'SELECT pos,k,payload FROM t WHERE k={key}'
                           for key in (-1, -2, 5001, 84)]
                expected = [conn.execute(q).fetchall() for q in queries]
            self.assertEqual([len(rows) for rows in expected], [20, 4099, 1, 0])
            for q, ref in zip(queries, expected):
                with self.subTest(sql=q):
                    engine = _TqexSqlExecutor(database_path=db, mode='tqex-gpu',
                                              device='cuda:0', require_native=True)
                    try:
                        engine.configure_first_execution()
                        _, _, rows, status = engine.measure(0, q)
                        self.assertEqual(list(rows), ref)
                        self.assertEqual(status['native_physical_children'], 0)
                        self.assertEqual(status['cpu_fallback_executions'], 0)
                    finally:
                        engine.close()
