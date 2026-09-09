"""Warm numeric predicate graphs keep SQL mask and transaction semantics."""

import os
from collections import Counter

import duckdb
import pytest

import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_numeric_filter_graph_replays_changed_literals_and_empty_selections(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA graph execution")
    database = tmp_path / "numeric-filter.duckdb"
    with duckdb.connect(str(database), config={"threads": 4}) as setup:
        setup.execute(
            "CREATE TABLE events AS SELECT i AS row_id, "
            "CASE WHEN i%13=0 THEN NULL ELSE (i%13-6)::INTEGER END AS a, "
            "CASE WHEN i%17=0 THEN NULL ELSE i%17-8 END AS b FROM range(32771) t(i)"
        )
        queries = [
            "SELECT row_id,a,b FROM events WHERE a IN (-1,6) AND b >= -3 AND b <= 7",
            "SELECT row_id,a,b FROM events WHERE a IN (-1,5) AND b >= -3 AND b <= 7",
            "SELECT row_id,a,b FROM events WHERE a = 2 AND b = 1 AND row_id = 100",
            "SELECT row_id,a,b FROM events WHERE a IS NULL AND b <> 2",
        ]
        expected = [setup.execute(query).fetchall() for query in queries]
    assert expected[0] and expected[1] and expected[3]
    assert not expected[2]
    with tqex.connect(database, read_only=True, mode=mode, device=device,
                      require_native=True) as target:
        for index in [0, 1, 2, 0, 3, 1]:
            for policy in ["off", "auto"]:
                target.execute(f"SET tqex_cuda_graph='{policy}'")
                for _ in range(3):
                    assert Counter(target.execute(queries[index]).fetchall()) == Counter(expected[index])
                status = target.status()
                assert status["selected_engine"] == "tqex"
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
                assert status["aggregate_batch_cache_hit"]
                if policy == "auto":
                    assert status["cuda_graph_captured"]
                    assert status["cuda_graph_hit"]
                    assert status["cuda_graph_replay_count"] >= 1
                    assert status["cuda_graph_reason"] == "NUMERIC_FILTER_GRAPH_REPLAY"
                else:
                    assert not status["cuda_graph_hit"]
        target.execute("BEGIN TRANSACTION")
        try:
            assert Counter(target.execute(queries[0]).fetchall()) == Counter(expected[0])
            status = target.status()
            assert not status["aggregate_batch_cache_hit"]
            assert not status["cuda_graph_hit"]
            assert status["cpu_fallback_executions"] == 0
        finally:
            target.execute("ROLLBACK")
