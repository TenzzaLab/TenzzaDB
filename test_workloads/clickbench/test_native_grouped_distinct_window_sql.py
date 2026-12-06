"""Whole-SQL qualification of input-indexed grouped DISTINCT graph replay."""
import os
from pathlib import Path

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("keys,distinct_type", [(1, "INTEGER"), (2, "BIGINT")])
def test_grouped_distinct_window_projection_and_null_distinct(tmp_path, mode, keys, distinct_type):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA graph capture")
    database = tmp_path / "numeric-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute(
        "CREATE TABLE events AS SELECT CAST(g AS INTEGER) AS region, "
        "CAST(-g * 10000000000000000 AS BIGINT) AS channel, "
        "CAST(i % 7 - 3 AS INTEGER) AS amount, CAST(i % 19 - 9 AS INTEGER) AS width, "
        f"CAST(CASE WHEN g % 3 = 0 OR i % 5 = 0 THEN NULL ELSE i % 11 END AS {distinct_type}) AS visitor "
        "FROM range(1, 13) AS grp(g), LATERAL range(g * 11) AS input_rows(i)"
    )
    key_sql = "region" if keys == 1 else "region, channel"
    # Output permutation differs from aggregate execution order and the
    # ClickBench ordering. Unique group sizes make COUNT Top-K deterministic.
    queries = [
        f"SELECT {key_sql}, SUM(amount), COUNT(*) AS c, AVG(width), COUNT(DISTINCT visitor) "
        f"FROM events GROUP BY {key_sql} ORDER BY c DESC LIMIT 10",
        f"SELECT AVG(width), COUNT(DISTINCT visitor), {key_sql}, COUNT(*) AS c, SUM(amount) "
        f"FROM events GROUP BY {key_sql} ORDER BY c DESC LIMIT 7",
    ]
    expected = [setup.execute(sql).fetchall() for sql in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index in [0, 1, 0]:
            for _ in range(3):
                assert target.execute(queries[index]).fetchall() == expected[index]
            status = target.status()
            assert status["cuda_graph_hit"]
            assert status["cuda_graph_reason"] == "GROUPED_DISTINCT_WINDOW_REPLAY"
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
            assert status["aggregate_batch_cache_hit"]
        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(queries[0]).fetchall() == expected[0]
        assert not target.status()["cuda_graph_hit"]
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_bigint_sum_and_avg_inputs_keep_grouped_distinct_replay(tmp_path, mode):
    """BIGINT SUM/AVG carriers admit: ClickBench stores integer columns as BIGINT."""
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA graph capture")
    database = tmp_path / "bigint-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute(
        "CREATE TABLE events AS SELECT CAST(g AS BIGINT) AS region, "
        "CAST(i * 3 AS BIGINT) AS amount, CAST(i % 17 AS BIGINT) AS width, "
        "CAST(i % 11 AS BIGINT) AS visitor "
        "FROM range(1, 13) AS grp(g), LATERAL range(g * 11) AS input_rows(i)"
    )
    query = ("SELECT region, SUM(amount), COUNT(*) AS c, AVG(width), COUNT(DISTINCT visitor) "
             "FROM events GROUP BY region ORDER BY c DESC LIMIT 10")
    expected = setup.execute(query).fetchall()
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        # The first execution builds the resident batch; replay starts warm.
        assert target.execute(query).fetchall() == expected
        for _ in range(3):
            assert target.execute(query).fetchall() == expected
            status = target.status()
            assert status["cuda_graph_reason"] == "GROUPED_DISTINCT_WINDOW_REPLAY"
            assert status["cuda_graph_hit"]
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_out_of_range_bigint_sum_declines_replay_but_stays_native(tmp_path, mode):
    """Values beyond the declared accumulation bound fall back, never overflow."""
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA native execution")
    database = tmp_path / "bigint-range-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute(
        "CREATE TABLE events AS SELECT CAST(i % 5 AS BIGINT) AS region, "
        "CAST(i * 900000000000000 AS BIGINT) AS amount, CAST(i % 19 AS BIGINT) AS width, "
        "CAST(i % 3 AS BIGINT) AS visitor FROM range(131) AS input_rows(i)"
    )
    query = ("SELECT region, SUM(amount), COUNT(*) AS c, AVG(width), COUNT(DISTINCT visitor) "
             "FROM events GROUP BY region ORDER BY c DESC LIMIT 10")
    expected = setup.execute(query).fetchall()
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        assert sorted(target.execute(query).fetchall()) == sorted(expected)
        for _ in range(3):
            assert sorted(target.execute(query).fetchall()) == sorted(expected)
            status = target.status()
            assert not status["cuda_graph_hit"]
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_rejected_nullable_sum_keeps_general_native_state(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA native execution")
    database = tmp_path / "nullable-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute("CREATE TABLE events AS SELECT CAST(i % 5 AS INTEGER) AS k, "
                  "CAST(CASE WHEN i % 7 = 0 THEN NULL ELSE i % 13 END AS INTEGER) AS amount, "
                  "CAST(i % 19 AS INTEGER) AS width, i % 3 AS visitor FROM range(131) t(i)")
    query = ("SELECT k, COUNT(*) AS c, SUM(amount), AVG(width), COUNT(DISTINCT visitor) "
             "FROM events GROUP BY k ORDER BY c DESC LIMIT 10")
    expected = setup.execute(query).fetchall()
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            assert sorted(target.execute(query).fetchall()) == sorted(expected)
            status = target.status()
            assert not status["cuda_graph_hit"]
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
    finally:
        target.close()


def test_program_is_admitted_before_general_state_is_skipped():
    root = Path(__file__).resolve().parents[2]
    physical = (root / "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    constructor = physical.split("TqexExecutionSourceState(ClientContext", 1)[1].split(
        "void UpdateUngroupedAggregates", 1)[0]
    assert constructor.index("TryPrepareGroupedDistinctWindow(") < constructor.index(
        "if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled &&")
    helper = (root / "duckdb_extension/src/tqex/execution/grouped_distinct_window.cpp").read_text()
    assert "lease.Shrink" in helper and "lease.Commit" in helper
    assert "plan.grouped_output_sources[i]" in helper
    for forbidden in ('"Q10"', '"RegionID"', '"hits"'):
        assert forbidden not in helper
