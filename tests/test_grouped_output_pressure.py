# SPDX-License-Identifier: Apache-2.0
"""Exercise representative-row gathers and partitioned ROLLUP with a live memory budget."""
import os
import sys

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP hash aggregation")
@pytest.mark.parametrize("disabled", [False, True])
def test_fixed_groups_under_pressure(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    rows = 1 << 22
    db = str(tmp_path / "groups.db")
    queries = [
        """SELECT count(*), count(x), sum(x), sum(y), sum(x-y)
           FROM (SELECT x, y FROM points WHERE keep GROUP BY x, y) g""",
        """SELECT count(*), sum(n), min(n), max(n), sum(y)
           FROM (SELECT y, count(*) AS n FROM points GROUP BY ROLLUP(y)) g""",
    ]
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(f"""
            CREATE TABLE points AS SELECT
                CASE WHEN i % 17 != 0 THEN (i % 100019) * 4294967311 END AS x,
                (i % 630117) * 2147483659 AS y, i % 23 != 0 AS keep
            FROM range({rows}) s(i)
        """)
        expected = [cpu.execute(q).fetchall() for q in queries]
    with tenzza.connect(db, mode="gpu", read_only=True, require_native=True,
                        device=device, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        gpu.execute("SELECT sum(hash(x)), sum(hash(y)), sum(hash(keep)) FROM points").fetchall()
        live = gpu.execute("SELECT store_live_bytes + scratch_live_bytes FROM tenzza_memory_stats()").fetchone()[0]
        # Space for the actual result, less than full key and hash-table capacities together.
        monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str((live + 26 * rows + (1 << 20) - 1) >> 20))
        ev = tenzza.storage_stats(gpu)["eviction_count"]
        for q, result in zip(queries, expected):
            assert gpu.execute(q).fetchall() == result
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
            assert tenzza.storage_stats(gpu)["eviction_count"] == ev
