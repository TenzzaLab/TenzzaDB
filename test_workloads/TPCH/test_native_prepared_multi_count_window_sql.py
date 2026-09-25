"""Raw multi-key COUNT Graph SQL contracts, without query-name admission."""
import os
import json
from pathlib import Path

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_case_keys_pin_dictionary_owners_and_replay_changed_predicates(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "case-owner.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE events AS SELECT g::INTEGER AS tenant, "
        "CASE WHEN g=5 THEN NULL ELSE (g%3)::INTEGER END AS flag_a, "
        "CASE WHEN g=7 THEN NULL ELSE (g%2)::INTEGER END AS flag_b, "
        "CASE WHEN g=6 THEN NULL WHEN g=12 THEN '' ELSE '雪-' || g::VARCHAR END AS label_a, "
        "CASE WHEN g=12 THEN NULL ELSE 'other-' || g::VARCHAR END AS label_b, "
        "CASE WHEN g=9 THEN NULL ELSE 'dst-' || (g%4)::VARCHAR END AS destination "
        "FROM range(1,25) groups(g), LATERAL range(g+10) copies(i)"
    )
    queries = [
        "SELECT tenant,flag_a,flag_b,"
        f"CASE WHEN flag_a=0 AND flag_b=0 THEN {source} ELSE '' END AS category,"
        "destination,COUNT(*) AS n FROM events "
        f"WHERE tenant>={minimum} GROUP BY tenant,flag_a,flag_b,category,destination "
        f"ORDER BY n {direction} LIMIT 7 OFFSET {offset}"
        for source, minimum, direction, offset in [
            ("label_a", 1, "DESC", 2),
            ("label_b", 5, "ASC", 1),
            ("label_a", 8, "ASC", 0),
        ]
    ]
    expected = [setup.execute(sql).fetchall() for sql in queries]
    setup.close()
    with tqex.connect(database, mode=mode, device=device, read_only=True,
                      require_native=True, cpu_threads=4) as target:
        for graph in ("auto", "off", "auto"):
            target.execute(f"SET tqex_cuda_graph='{graph}'")
            for index in (0, 1, 2, 0):
                for _ in range(4):
                    assert target.execute(queries[index]).fetchall() == expected[index]
                status = target.status()
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
                assert status["aggregate_batch_cache_hit"]
                if graph == "auto":
                    assert status["cuda_graph_hit"]
                    assert status["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        # Replacing the dictionary owner must also replace the derived CASE
        # domain and decoder, even when the SQL returns to an earlier shape.
        for policy in ("off", "auto"):
            target.execute(f"SET tqex_string_dictionary_cache='{policy}'")
            for _ in range(4):
                assert target.execute(queries[0]).fetchall() == expected[0]
        assert target.status()["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("keys", ["bucket, label", "wide, day", "bucket, other"])
def test_raw_keys_dates_nulls_projection_and_changing_selection(tmp_path, mode, keys):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "raw-groups.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE events AS SELECT CAST(g AS INTEGER) bucket, CAST(100-g AS INTEGER) other, "
        "CAST(g * -100000000000000000 AS BIGINT) wide, "
        "CASE WHEN g = 7 THEN NULL ELSE DATE '2020-01-01' + CAST(g AS INTEGER) END AS day, "
        "CASE WHEN g = 5 THEN NULL ELSE '词组' || CAST(g AS VARCHAR) END AS label, "
        "g AS pick, TIMESTAMP '2020-01-01' + g * INTERVAL '1 minute' AS stamp "
        "FROM range(1,18) grp(g), LATERAL range(g + 10) input(i)"
    )
    # Group sizes are all different. Filtering whole groups preserves that
    # uniqueness, so the full SQL-to-tuples oracle is exact without tie allowances.
    queries = [
        f"SELECT {keys}, COUNT(*) c FROM events WHERE pick >= 1 GROUP BY {keys} ORDER BY c DESC LIMIT 5 OFFSET 2",
        f"SELECT {keys}, COUNT(*) c FROM events WHERE pick >= 8 GROUP BY {keys} ORDER BY c DESC LIMIT 5 OFFSET 2",
        f"SELECT COUNT(*) c, {keys} FROM events WHERE pick >= 1 GROUP BY {keys} ORDER BY c ASC LIMIT 6 OFFSET 1",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    derived = ("SELECT bucket, extract(minute FROM stamp) m, COUNT(*) c FROM events "
               "GROUP BY bucket, m ORDER BY c DESC LIMIT 5")
    expected_derived = setup.execute(derived).fetchall()
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                          cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index in (0, 1, 0, 2):
            for iteration in range(3):
                actual = target.execute(queries[index]).fetchall()
                assert actual == expected[index], json.dumps({"keys": keys, "index": index, "iteration": iteration,
                    "query": queries[index], "actual": actual, "expected": expected[index],
                    "status": target.status()}, default=str, ensure_ascii=False)
            status = target.status()
            detail = json.dumps({"keys": keys, "index": index, "iteration": iteration, "query": queries[index],
                                 "status": status}, default=str, ensure_ascii=False)
            assert status["cuda_graph_hit"], detail
            assert status["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY", detail
            assert status["aggregate_batch_cache_hit"]
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(queries[2]).fetchall() == expected[2]
        assert not target.status()["cuda_graph_hit"]
        target.execute("SET tqex_cuda_graph='auto'")
        assert target.execute(queries[2]).fetchall() == expected[2]
        assert target.status()["cuda_graph_hit"]
        # A derived key remains the existing native operator's responsibility.
        assert target.execute(derived).fetchall() == expected_derived
        assert target.status()["cuda_graph_reason"] != "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        assert target.status()["cpu_fallback_executions"] == 0
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_offset_10000_empty_selection_still_replays_full_input_groups(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "large-offset.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute("CREATE TABLE events AS SELECT i % 149 AS a, i // 149 AS b, "
                  "i % 2 AS f, i % 2 AS h FROM range(20001) input(i)")
    query = ("SELECT a,b,COUNT(*) c FROM events WHERE f=0 AND h=1 "
             "GROUP BY a,b ORDER BY c DESC LIMIT 10 OFFSET 10000")
    assert setup.execute(query).fetchall() == []
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                          cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            assert target.execute(query).fetchall() == []
        assert target.status()["cuda_graph_hit"]
        assert target.status()["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        assert target.status()["native_physical_children"] == 0
        assert target.status()["cpu_fallback_executions"] == 0
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_two_existing_warmups_prepare_before_first_replay(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "prewarm.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute("CREATE TABLE events AS SELECT CAST(g AS INTEGER) bucket, "
                  "'label' || CAST(g AS VARCHAR) AS label FROM range(1,8) grp(g), LATERAL range(g+3) t(i)")
    query = ("SELECT bucket,label,COUNT(*) c FROM events WHERE label <> '' "
             "GROUP BY bucket,label ORDER BY c DESC LIMIT 4")
    expected = setup.execute(query).fetchall()
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                          cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        target.execute("SET tqex_string_dictionary_cache='required'")
        # Exactly the two existing benchmark warmups: dictionary publication,
        # then complete input admission plus index/capture. No extra execution.
        for _ in range(2):
            assert target.execute(query).fetchall() == expected
        warm = target.status()
        assert warm["cuda_graph_captured"], json.dumps(warm, default=str)
        assert not warm["cuda_graph_hit"]
        assert warm["cuda_graph_replay_count"] == 0
        assert warm["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_PREWARM"
        assert target.execute(query).fetchall() == expected
        replay = target.status()
        assert replay["aggregate_batch_cache_hit"]
        assert replay["cuda_graph_hit"] and replay["cuda_graph_captured"]
        assert replay["cuda_graph_replay_count"] == 1
        assert replay["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        assert replay["native_physical_children"] == 0
        assert replay["cpu_fallback_executions"] == 0
    finally:
        target.close()


def test_cold_prewarm_publishes_only_successful_temporary_cache():
    source = (Path(__file__).resolve().parents[2] /
              "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    method = source.split("void MaybePrewarmPreparedMultiCountWindow(", 1)[1].split(
        "void MaybePrepareGroupedTopNPipeline(", 1)[0]
    assert "shared_ptr<NativePreparedMultiCountWindowCache> prepared;" in method
    assert "*varchar_dictionary_ledger, prepared, reason" in method
    assert method.index("if (admitted)") < method.index("cached.prepared_multi_count_window = std::move(prepared)")
    assert "prepared_multi_count_window_enabled =" not in method
