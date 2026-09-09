"""Existing minute COUNT SQL uses an optional warm bounded histogram program."""

import os
from pathlib import Path

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_temporal_cold_warm_selection_order_nulls_and_offset(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA temporal capture")
    database = tmp_path / "temporal-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute(
        "CREATE TABLE events AS SELECT "
        "CASE WHEN i % 257 = 0 THEN NULL "
        "WHEN i % 263 = 0 THEN TIMESTAMP 'infinity' "
        "WHEN i % 269 = 0 THEN TIMESTAMP '-infinity' "
        "ELSE make_timestamp(-120000001 + i * 1000000) END AS event_time, "
        "CAST(i % 2 AS INTEGER) AS flag, CAST(i % 2 AS INTEGER) AS mirror "
        "FROM range(8192) AS r(i)"
    )
    prefix = "SELECT date_trunc('minute', event_time) AS m, COUNT(*) AS n FROM events "
    queries = [
        prefix + "GROUP BY m ORDER BY m ASC NULLS LAST LIMIT 200",
        prefix + "WHERE flag = 0 GROUP BY m ORDER BY m DESC NULLS FIRST LIMIT 7 OFFSET 2",
        prefix + "WHERE flag = 1 GROUP BY m ORDER BY m ASC NULLS FIRST LIMIT 7 OFFSET 1",
        prefix + "WHERE flag = 0 AND mirror = 1 GROUP BY m ORDER BY m DESC NULLS FIRST LIMIT 7 OFFSET 2",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index in (0, 1, 2, 3, 0):
            for _ in range(5):
                assert target.execute(queries[index]).fetchall() == expected[index]
                status = target.status()
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
            assert status["aggregate_batch_cache_hit"]
            assert status["cuda_graph_hit"]
            # Consumer graph status takes precedence over the filter graph.
            assert status["cuda_graph_reason"] == "PREPARED_TEMPORAL_COUNT_WINDOW_REPLAY"
        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(queries[1]).fetchall() == expected[1]
        assert not target.status()["cuda_graph_hit"]
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            assert target.execute(queries[1]).fetchall() == expected[1]
        assert target.status()["cuda_graph_reason"] == "PREPARED_TEMPORAL_COUNT_WINDOW_REPLAY"
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_temporal_wide_domain_keeps_exact_native_old_path(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA temporal admission")
    database = tmp_path / "temporal-wide.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute("CREATE TABLE events AS SELECT TIMESTAMP '2024-01-01' + i * INTERVAL '1 day' AS event_time "
                  "FROM range(100) AS r(i)")
    query = ("SELECT date_trunc('minute', event_time) AS m, COUNT(*) AS n FROM events "
             "GROUP BY m ORDER BY m DESC NULLS LAST LIMIT 7 OFFSET 2")
    expected = setup.execute(query).fetchall()
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(5):
            assert target.execute(query).fetchall() == expected
            status = target.status()
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
            assert status["cuda_graph_reason"] != "PREPARED_TEMPORAL_COUNT_WINDOW_REPLAY"
        assert status["aggregate_batch_cache_hit"]
    finally:
        target.close()


def test_temporal_helper_is_warm_only_and_does_not_swallow_execution_errors():
    root = Path(__file__).resolve().parents[2]
    helper = (root / "duckdb_extension/src/tqex/execution/prepared_temporal_count_window_sql.cpp").read_text()
    physical = (root / "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    assert "!warm_resident" in helper
    assert "TryGetNativeTemporalMinuteCountShape(plan, shape, reason)" in helper
    assert "slots[shape.timestamp_source] >= raw_column_count" in helper
    assert "if (!program && !AdmissionMiss(preparation_reason))" in helper
    assert "catch (" not in helper
    assert "ExecutePreparedTemporalCountWindow(" in helper
    temporal_branch = physical.split("string temporal_reason;", 1)[1].split(
        "state.grouped_temporal_minute_count_consumed = true;", 1)[0]
    assert "state.resident_cache_hit && state.resident_cache_entry->complete" in temporal_branch
    assert "TryExecutePreparedTemporalCountWindowSQL(" in temporal_branch
    assert "ExportTemporalCountOnceMinuteOrderedWindow(" in temporal_branch
