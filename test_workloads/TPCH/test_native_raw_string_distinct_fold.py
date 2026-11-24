"""SQL-level coverage for scan-local duplicate folding; use built ROCm artifacts."""
import ctypes
import os
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv('TQEX_DUCKDB_EXTENSION') and os.getenv('TQEX_LIBTORCH_LIBRARY'),
                     'requires the native extension and library')
class RawStringDistinctFold(unittest.TestCase):
    def test_query_shapes(self):
        import duckdb
        import duckdb.duckdb as lib
        import torch
        import tqex

        if not torch.cuda.is_available():
            self.skipTest('requires a GPU')
        ctypes.CDLL(lib.__file__, mode=ctypes.RTLD_GLOBAL)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'fold.duckdb'
            cases = [
                'SELECT count(DISTINCT text_key) FROM t',
                'SELECT count(DISTINCT text_key), count(*) FROM t',
                'SELECT count(DISTINCT text_key) FROM t WHERE flag > 0',
                'SELECT count(DISTINCT null_key) FROM t',
                'SELECT count(DISTINCT unique_key) FROM t',
                'SELECT count(DISTINCT text_key) FROM empty_t',
                'SELECT count(DISTINCT mixed_key) FROM partitioned',
                'SELECT count(DISTINCT dispersed_key) FROM partitioned',
            ]
            with duckdb.connect(str(db)) as con:
                con.execute("""CREATE TABLE t AS SELECT CASE
                    WHEN i % 131 = 1 THEN NULL WHEN i % 31 = 2 THEN ''
                    WHEN i % 17 = 3 THEN 'long-prefix-common' || chr(0) || (i % 183)::VARCHAR
                    WHEN i % 4096 < 2048 THEN 'long-prefix-common' || chr(0) || 'a'
                    ELSE 'long-prefix-common' || chr(0) || 'b' END AS text_key,
                    NULL::VARCHAR AS null_key, i::VARCHAR AS unique_key,
                    (i % 7)::BIGINT AS flag FROM range(80003) r(i)""")
                con.execute('CREATE TABLE empty_t(text_key VARCHAR)')
                # Cross the parallel-scan admission threshold. Long payloads must
                # outlive their producer's next scan; keys recur across partitions.
                con.execute("""CREATE TABLE partitioned AS SELECT CASE
                    WHEN i % 97 = 1 THEN NULL WHEN i % 31 = 2 THEN ''
                    WHEN i % 17 = 0 THEN 'long-prefix' || chr(0) || (i % 30011)::VARCHAR
                    ELSE 'long-prefix' || chr(0) || 'common' END AS mixed_key,
                    'long-prefix' || chr(0) || (i % 170003)::VARCHAR AS dispersed_key
                    FROM range(4200001) r(i)""")
                expected = [con.execute(sql).fetchall() for sql in cases]
            for sql, rows in zip(cases, expected):
                with self.subTest(sql=sql):
                    con = tqex.connect(db, mode='tqex-gpu', device='cuda:0', require_native=True,
                                       read_only=True, extension_path=os.environ['TQEX_DUCKDB_EXTENSION'])
                    try:
                        con.execute('SET tqex_execution_cache=false')
                        for option in ('tqex_string_dictionary_cache', 'tqex_resident_column_cache', 'tqex_cuda_graph'):
                            con.execute(f"SET {option}='off'")
                        self.assertEqual(con.execute(sql).fetchall(), rows)
                        status = con.status()
                        self.assertEqual(status['selected_engine'], 'tqex')
                        self.assertEqual(status['cpu_fallback_executions'], 0)
                    finally:
                        con.close()
