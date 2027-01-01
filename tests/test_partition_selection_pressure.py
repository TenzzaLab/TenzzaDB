# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Stable partition selection under a measured VRAM budget."""

import json
import os
import sys

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP partition admission")
def test_partitioned_distinct_selection_pressure(tmp_path, monkeypatch):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    shell = tmp_path / "parts.db"
    rows = (16 << 20) + 37
    source = f"""
        SELECT (i % 1019)::SMALLINT AS g,
               -- Domain span > 255 so both DS=0 and DS=1 exercise PartitionedDistinct
               -- rather than the verified <=255 bitmask-distinct metadata shortcut.
               CASE WHEN i % 13 <> 0 THEN ((i * 37) % 263)::INTEGER END AS v
        FROM range({rows}) t(i)
    """
    query = """
        SELECT g, count(*), count(v), count(DISTINCT v)
        FROM parts GROUP BY g ORDER BY g
    """
    with duckdb.connect(str(shell), config={"threads": 2}) as cpu:
        cpu.execute("CREATE TABLE parts (g SMALLINT, v INTEGER)")
        expected = cpu.execute(query.replace("FROM parts", f"FROM ({source}) q")).fetchall()
    with tenzza.connect(":memory:", device=device, cpu_threads=2) as writer:
        writer.execute(f"COPY ({source}) TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza)")
    with tenzza.connect(str(shell), mode="gpu", read_only=True, require_native=True,
                        device=device, cpu_threads=2) as gpu:
        gpu.execute("SET tenzza_profile = true")
        gpu.execute("SELECT sum(hash(g)), sum(hash(v)) FROM parts").fetchall()
        for disabled in (False, True):
            gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
            resident, scratch = gpu.execute(
                "SELECT store_live_bytes, scratch_live_bytes FROM tenzza_memory_stats()"
            ).fetchone()
            assert resident > 0
            # Enough for a partition and its live hash state. Full-size
            # IDs, bucket labels and byte masks alone consume six bytes/row.
            budget = (resident + scratch + 6 * rows + (1 << 20) - 1) >> 20
            monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(budget))
            before = tenzza.storage_stats(gpu)["eviction_count"]
            assert gpu.execute(query).fetchall() == expected
            status = tenzza.status(gpu)
            profile = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert tenzza.storage_stats(gpu)["eviction_count"] == before
            assert any(t["to_strategy"] == "PartitionedDistinct" for t in profile["aqe_triggers"])


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP chunked expression evaluation")
def test_chunked_fixed_output_pressure(tmp_path, monkeypatch):
    """A nullable middle chunk is followed by a short all-valid tail."""
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    shell = tmp_path / "chunks.db"
    rows = (8 << 20) + 37
    source = f"""
        SELECT CASE WHEN i BETWEEN 2000000 AND 5000000 AND i%13 = 0 THEN NULL
                    WHEN i BETWEEN 2000000 AND 5000000 AND i%11 = 0 THEN 'bad'
                    ELSE (i%103)::VARCHAR END AS token FROM range({rows}) t(i)
    """
    queries = [
        "SELECT sum(hash(token)) FROM chunks",
        "SELECT count(v), sum(v), min(v), max(v) FROM (SELECT try_cast(token AS INTEGER) AS v FROM chunks) q",
        "SELECT sum(hash(token)) FROM chunks WHERE token <> 'bad'",
    ]
    with duckdb.connect(str(shell), config={"threads": 2}) as cpu:
        cpu.execute("CREATE TABLE chunks (token VARCHAR)")
        expected = [cpu.execute(q.replace("FROM chunks", f"FROM ({source}) s")).fetchall() for q in queries]
    with tenzza.connect(":memory:", device=device, cpu_threads=2) as writer:
        writer.execute(f"COPY ({source}) TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza)")
    with tenzza.connect(str(shell), mode="gpu", read_only=True, require_native=True,
                        device=device, cpu_threads=2) as gpu:
        gpu.execute("SET tenzza_disable_specializations = true")
        gpu.execute("SELECT sum(strlen(token)) FROM chunks").fetchall()
        live = gpu.execute(
            "SELECT store_live_bytes + scratch_live_bytes FROM tenzza_memory_stats()"
        ).fetchone()[0]
        # A 16-byte result and one bounded morsel fit, two full copies do not.
        monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str((live + 25 * rows + (1 << 20) - 1) >> 20))
        before = tenzza.storage_stats(gpu)["eviction_count"]
        for query, result in zip(queries, expected):
            assert gpu.execute(query).fetchall() == result
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert tenzza.storage_stats(gpu)["eviction_count"] == before
