"""Exercise the ordinary source-tree install, not the benchmark harness."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') != 'cuda:0' or
                    not sys.platform.startswith('linux'), reason='requires a Linux ROCm build')
def test_default_rocm_text_query(tmp_path):
    import duckdb

    root = Path(__file__).resolve().parents[2]
    db = tmp_path / 'local.duckdb'
    with duckdb.connect(str(db), config={'threads': 2}) as con:
        con.execute("""create table t as select (i%5)::varchar k,
            case when i%10007=0 then 'hit' else 'no' end v from range(10000000) r(i)""")

    env = {k: v for k, v in os.environ.items() if not k.startswith('TQEX_')}
    env.update(LD_DEBUG='files')
    # -I and an explicit source root avoid ambient PYTHONPATH/sitecustomize and
    # ensure the test does not find a native/build relative to its working dir.
    child = subprocess.run([sys.executable, '-I', '-c', '''
import sys
sys.path.insert(0, sys.argv[1])
import tqex
with tqex.connect(sys.argv[2], mode="tqex-gpu", device="cuda:0", read_only=True, require_native=True) as con:
    rows = con.execute("SELECT k,min(v),count(*) n FROM t WHERE k<>'' AND v LIKE '%hit%' GROUP BY k ORDER BY n DESC LIMIT 10").fetchall()
    assert sorted(rows) == [(str(i), 'hit', 200) for i in range(5)], rows
    s = con.status()
    assert s['selected_engine'] == 'tqex' and s['cpu_fallback_executions'] == s['native_physical_children'] == 0, s
''', str(root), str(db)], env=env, cwd=tmp_path, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr[-5000:]
    assert any('calling init:' in line and 'libtqex_rocm_fast.so' in line
               for line in child.stderr.splitlines()), 'did not load lightweight ROCm module'
