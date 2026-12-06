"""Isolated budget settings and a full all-groups oracle for mid-scan retry."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import duckdb.duckdb
import torch


def check_windows(path):
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _TqexSqlExecutor

    with duckdb.connect(str(path), read_only=True, config={'threads': 4}) as oracle:
        expected = oracle.execute('SELECT k, count(*) AS n, min(rowid) AS first_id '
                                  'FROM t GROUP BY k ORDER BY n DESC, first_id').fetchall()
    for limit, offset in ((1024, 0), (25, 8), (10, 1000)):
        executor = _TqexSqlExecutor(database_path=path, mode='tqex-gpu',
                                    device='cuda:0', require_native=True)
        try:
            executor.configure_first_execution()
            sql = (f'SELECT 7, k, count(*) AS n FROM t GROUP BY 1, k '
                   f'ORDER BY n DESC LIMIT {limit} OFFSET {offset}')
            _, _, rows, status = executor.measure(0, sql)
            assert list(rows) == [(7, k, n) for k, n, _ in expected[offset:offset+limit]]
            assert status['selected_engine'] == 'tqex'
            assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        finally:
            executor.close()


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm device required')
class TestCompactCountRecovery(unittest.TestCase):
    def test_same_snapshot_rescan(self):
        libpath = os.getenv('TQEX_LIBTORCH_LIBRARY')
        if not libpath or not hasattr(ctypes.CDLL(libpath), 'tqex_rocm_compact_count_v1'):
            self.skipTest('requires ROCm compact-count backend')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'mixed.duckdb'
            with duckdb.connect(str(path), config={'threads': 4}) as db:
                db.execute("CREATE TABLE t AS SELECT CASE i%13 WHEN 0 THEN NULL WHEN 1 THEN '' "
                           "WHEN 2 THEN 'x'||chr(0)||'y' WHEN 3 THEN 'x'||chr(0) "
                           "WHEN 4 THEN chr(38634) ELSE 'value'||CAST(i%711 AS VARCHAR) END AS k "
                           "FROM range(1200000) t(i)")
            for budget, marker in ((2 << 30, 'complete rows_read=1200000'),
                                   (64 << 20, 'retry rows_read=[1-9][0-9]*')):
                result = subprocess.run([sys.executable, __file__, str(path)],
                                        capture_output=True, text=True, timeout=120,
                                        env=dict(os.environ, TQEX_COMPACT_COUNT_TRACE='1',
                                                 TQEX_RESIDENT_EXECUTION_HEADROOM_BYTES=str(budget)))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertRegex(result.stderr, 'TQEX_COMPACT_COUNT ' + marker)


if __name__ == '__main__':
    check_windows(Path(sys.argv[1]))
