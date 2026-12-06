"""Whole-SQL prepared row-window replay, with real changing predicates."""
import os
import json

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_row_window_graph_matches_sql_and_reuses_changed_selection(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA Graph capture")
    database = tmp_path / "row-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE labels AS SELECT "
        "CAST(CASE WHEN i % 13 = 0 THEN NULL ELSE i % 7 - 3 END AS BIGINT) AS tick, "
        "CASE WHEN i % 17 = 0 THEN NULL WHEN i % 11 = 0 THEN '' "
        "ELSE '词组' || CAST(i % 29 AS VARCHAR) END AS label FROM range(2000) t(i)"
    )
    queries = [
        "SELECT label FROM labels WHERE label <> '' ORDER BY label ASC NULLS LAST LIMIT 9 OFFSET 2",
        "SELECT label FROM labels WHERE label <> '词组1' ORDER BY label ASC NULLS LAST LIMIT 9 OFFSET 2",
        "SELECT label FROM labels WHERE label <> '' ORDER BY label DESC NULLS FIRST LIMIT 7 OFFSET 1",
        "SELECT label FROM labels WHERE tick >= -2 "
        "ORDER BY tick ASC NULLS FIRST, label DESC NULLS LAST LIMIT 8 OFFSET 3",
        "SELECT label FROM labels WHERE tick >= 1 "
        "ORDER BY tick ASC NULLS FIRST, label DESC NULLS LAST LIMIT 8 OFFSET 3",
        "SELECT label FROM labels WHERE label <> '' "
        "ORDER BY tick DESC NULLS FIRST, label ASC NULLS LAST LIMIT 11 OFFSET 1",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        target.execute("SET tqex_string_dictionary_cache='required'")
        previous_replays = 0
        for index in [0, 1, 0, 2, 3, 4, 3, 5]:
            for iteration in range(3):
                actual = target.execute(queries[index]).fetchall()
                assert actual == expected[index], json.dumps({
                    "index": index, "iteration": iteration, "query": queries[index],
                    "actual": actual, "expected": expected[index], "status": target.status(),
                }, ensure_ascii=False, default=str)
            status = target.status()
            assert status["cuda_graph_hit"]
            assert status["cuda_graph_reason"] == "ROW_TOPN_WINDOW_REPLAY"
            assert status["aggregate_batch_cache_hit"]
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
            # The first two predicates differ only in their constant, so the
            # same input-derived program must consume a new selection.
            if index == 1:
                assert status["cuda_graph_replay_count"] > previous_replays
            previous_replays = status["cuda_graph_replay_count"]
        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(queries[5]).fetchall() == expected[5]
        assert not target.status()["cuda_graph_hit"]
        assert target.status()["cpu_fallback_executions"] == 0
        target.execute("SET tqex_cuda_graph='auto'")
        assert target.execute(queries[5]).fetchall() == expected[5]
        assert target.status()["cuda_graph_hit"]
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_nonintegral_sort_key_keeps_ordinary_native_path(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA native execution")
    database = tmp_path / "float-row-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute("CREATE TABLE labels AS SELECT CAST(i AS DOUBLE) / 3 AS score, "
                  "'item' || CAST(i AS VARCHAR) AS label FROM range(31) t(i)")
    query = "SELECT label FROM labels WHERE label <> '' ORDER BY score, label LIMIT 5 OFFSET 1"
    expected = setup.execute(query).fetchall()
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            assert target.execute(query).fetchall() == expected
            assert not target.status()["cuda_graph_hit"]
            assert target.status()["native_physical_children"] == 0
            assert target.status()["cpu_fallback_executions"] == 0
    finally:
        target.close()
