"""Exercise segment boundaries and make a recovered read-only database veto base decoding."""
import ctypes
import os
import re
import subprocess
import sys

import duckdb.duckdb
import pytest


def test_segmented_text_checkpoint_and_replay(tmp_path, capfd, monkeypatch):
    if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0':
        pytest.skip('requires ROCm text contains')
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    from test_workloads.TPCH.benchmark_native_vs_duckdb import _TqexSqlExecutor

    db = tmp_path / 'split.duckdb'
    with duckdb.connect(str(db), config={'threads': 1}) as con:
        con.execute("SET force_compression='fsst'")
        con.execute('CREATE TABLE t(i BIGINT, k VARCHAR, v VARCHAR)')
        con.execute("""INSERT INTO t SELECT i, CASE WHEN i%7=0 THEN '' ELSE (i%5)::VARCHAR END,
            CASE WHEN i=1 THEN NULL WHEN i%10007=0 THEN 'hit'||chr(0)||i::VARCHAR
                 WHEN i<500000 THEN md5(i::VARCHAR)||i::VARCHAR ELSE 'no' END
            FROM range(10000000) r(i)""")
        con.execute('CHECKPOINT')
        con.execute('DELETE FROM t WHERE i=10007')
    monkeypatch.setenv('TQEX_SMALL_GROUP_TRACE', '1')
    sql = "SELECT k, min(v), count(*) n FROM t WHERE k<>'' AND v LIKE '%hit%' GROUP BY k ORDER BY n DESC LIMIT 10"
    clean_rows = None
    for clean in (True, False):
        if not clean:
            # Explicit exit after commit leaves replayable changes, without closing/checkpointing.
            subprocess.run([sys.executable, '-c', """
import duckdb, os, sys
c = duckdb.connect(sys.argv[1], config={'threads': 1}); c.execute('BEGIN')
c.execute("UPDATE t SET v='hit' || chr(0) || 'updated' WHERE i=31")
c.execute('DELETE FROM t WHERE i=20014'); c.execute('COMMIT'); os._exit(0)
""", str(db)], check=True)
        with duckdb.connect(str(db), read_only=True, config={'threads': 1}) as con:
            expected = con.execute(sql).fetchall()
            wal = con.execute('SELECT wal_size FROM pragma_database_size() WHERE database_name=current_database()').fetchone()[0]
            assert (wal.split()[0] == '0') == clean
        if clean:
            clean_rows = sorted(expected)
        else:
            assert sorted(expected) != clean_rows
        ex = _TqexSqlExecutor(database_path=db, mode='tqex-gpu', device='cuda:0', require_native=True)
        try:
            _, _, rows, status = ex.measure(0, sql)
        finally:
            ex.close()
        assert sorted(rows) == sorted(expected)
        assert [r[2] for r in rows] == [r[2] for r in expected]
        assert status['selected_engine'] == 'tqex'
        assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        trace = capfd.readouterr().err
        assert 'streamed text contains matched=' in trace
        workers = re.findall(r'segmented text groups=(\d+) regular=(\d+) crossed=(\d+)', trace)
        if clean:
            assert workers and all(sum(map(int, counts)) > 0 for counts in zip(*workers))
        else:
            assert not workers
