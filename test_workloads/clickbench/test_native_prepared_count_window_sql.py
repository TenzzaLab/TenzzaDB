"""Whole-query prepared COUNT/DISTINCT windows over immutable resident inputs."""
import os
import json
from pathlib import Path

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("key", ["label", "number"])
@pytest.mark.parametrize("distinct", [False, True])
def test_prepared_count_preserves_cold_and_warm_filtered_outputs(tmp_path, mode, key, distinct):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared window")
    database = tmp_path / "count-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute(
        "CREATE TABLE events AS SELECT "
        "CASE WHEN g % 5 = 0 THEN NULL WHEN g = 1 THEN '' ELSE 'key-' || CAST(g AS VARCHAR) END AS label, "
        "CASE WHEN g % 5 = 0 THEN NULL ELSE g END AS number, "
        "CASE WHEN g % 3 = 0 THEN NULL ELSE i % (g + 2) END AS visitor, "
        "CAST(i % 2 AS INTEGER) AS flag "
        "FROM range(12) AS grp(g), LATERAL range((g + 1) * 17) AS items(i)"
    )
    aggregate = "COUNT(DISTINCT visitor)" if distinct else "COUNT(*)"
    predicate = "label <> ''" if key == "label" else "flag = 0"
    queries = [
        f"SELECT {key}, {aggregate} AS n FROM events GROUP BY {key} ORDER BY n DESC LIMIT 20",
        f"SELECT {aggregate} AS n, {key} FROM events WHERE {predicate} "
        f"GROUP BY {key} ORDER BY n ASC LIMIT 20",
        f"SELECT {key}, {aggregate} AS n FROM events WHERE flag = 1 "
        f"GROUP BY {key} ORDER BY n DESC LIMIT 20",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index in [0, 1, 2, 0]:
            # Assert the cold execution too: it must keep an ordinary native
            # state until a complete batch, capture and ledger lease exist.
            for _ in range(5):
                actual = target.execute(queries[index]).fetchall()
                assert sorted(actual, key=repr) == sorted(expected[index], key=repr)
                metric_column = 0 if index == 1 else 1
                metrics = [row[metric_column] for row in actual]
                assert metrics == sorted(metrics, reverse=(index != 1))
                status = target.status()
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
            assert status["cuda_graph_hit"]
            assert status["cuda_graph_reason"] == "PREPARED_COUNT_WINDOW_REPLAY"
            assert status["aggregate_batch_cache_hit"]
        target.execute("SET tqex_cuda_graph='off'")
        assert sorted(target.execute(queries[0]).fetchall(), key=repr) == sorted(expected[0], key=repr)
        assert not target.status()["cuda_graph_hit"]
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            assert sorted(target.execute(queries[0]).fetchall(), key=repr) == sorted(expected[0], key=repr)
        assert target.status()["cuda_graph_hit"]
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_count_large_offset_and_zero_selected_rows(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared window")
    database = tmp_path / "offset-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    # 1,012 groups with distinct counts: the OFFSET 1000 boundary has no ties.
    setup.execute("CREATE TABLE events AS SELECT CAST(g AS VARCHAR) AS label, "
                  "CAST(i % 2 AS INTEGER) AS flag, CAST(i % 2 AS INTEGER) AS mirror "
                  "FROM range(1,1013) AS grp(g), "
                  "LATERAL range(g) AS items(i)")
    query = "SELECT label, COUNT(*) AS n FROM events GROUP BY label ORDER BY n DESC LIMIT 10 OFFSET 1000"
    # Both constants are inside their individual column statistics. The
    # correlation yields no selected rows at execution without being folded
    # into an EMPTY_RESULT logical operator before native scan lowering.
    empty = query.replace("FROM events ", "FROM events WHERE flag = 0 AND mirror = 1 ")
    expected = setup.execute(query).fetchall()
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(5):
            assert target.execute(query).fetchall() == expected
        assert target.status()["cuda_graph_reason"] == "PREPARED_COUNT_WINDOW_REPLAY"
        for _ in range(5):
            assert target.execute(empty).fetchall() == []
            assert target.status()["native_physical_children"] == 0
            assert target.status()["cpu_fallback_executions"] == 0
    finally:
        target.close()


def test_count_sidecars_are_retained_before_prepared_state_can_skip_generic():
    root = Path(__file__).resolve().parents[2]
    source = (root / "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    constructor = source.split("TqexExecutionSourceState(ClientContext", 1)[1].split("void UpdateUngroupedAggregates", 1)[0]
    skip = ("if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled && !prepared_count_window_enabled &&\n"
            "                !prepared_multi_count_window_enabled && !prepared_multi_distinct_window_enabled && !prepared_avg_window_enabled)")
    assert constructor.index("TryPreparePreparedCountWindow(") < constructor.index(skip)
    assert constructor.index("TryPreparePreparedMultiCountWindow(") < constructor.index(skip)
    assert constructor.index("TryPreparePreparedMultiDistinctWindow(") < constructor.index(skip)
    assert constructor.index("TryPreparePreparedAvgWindow(") < constructor.index(skip)
    assert "plan.varchar_dictionary_requests.empty() || cached.dictionary_sidecars_retained" in constructor
    assert "CanReplayGroupedStringMin(plan) || retain_count_sidecars" in source
    assert "dictionary_sidecars_retained = retain_count_sidecars" in source


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("key", ["label", "number"])
def test_prepared_count_typed_literal_outputs_and_cache_identity(tmp_path, mode, key):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared window")
    database = tmp_path / "literal-window.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute("CREATE TABLE events AS SELECT CAST(g AS VARCHAR) AS label, g AS number "
                  "FROM range(1,13) AS grp(g), LATERAL range(g * 7) AS items(i)")
    queries = [
        f"SELECT CAST(7 AS SMALLINT) AS tag, {key}, COUNT(*) AS n FROM events "
        f"GROUP BY 1, {key} ORDER BY n DESC LIMIT 10",
        f"SELECT CAST(7 AS BIGINT) AS tag, {key}, COUNT(*) AS n FROM events "
        f"GROUP BY 1, {key} ORDER BY n DESC LIMIT 10",
        f"SELECT COUNT(*) AS n, CAST(-11 AS INTEGER) AS tag, {key} FROM events "
        f"GROUP BY 2, {key} ORDER BY n DESC LIMIT 10",
        f"SELECT CAST(9223372036854775807 AS BIGINT) AS hi, {key}, "
        f"CAST(-128 AS TINYINT) AS lo, COUNT(*) AS n FROM events "
        f"GROUP BY 1, {key}, 3 ORDER BY n DESC LIMIT 10",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        # Same value/different type, changed value, projection permutation and
        # multiple literals exercise the signature and aggregate source offset.
        for index in [0, 1, 2, 3, 0]:
            for _ in range(5):
                assert target.execute(queries[index]).fetchall() == expected[index]
                assert target.status()["native_physical_children"] == 0
                assert target.status()["cpu_fallback_executions"] == 0
            assert target.status()["cuda_graph_hit"]
            assert target.status()["cuda_graph_reason"] == "PREPARED_COUNT_WINDOW_REPLAY"
        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(queries[3]).fetchall() == expected[3]
        assert not target.status()["cuda_graph_hit"]
    finally:
        target.close()


def test_prepared_count_literal_signature_preserves_type_and_value():
    root = Path(__file__).resolve().parents[2]
    helper = (root / "duckdb_extension/src/tqex/execution/prepared_count_window_sql.cpp").read_text()
    assert "1 + plan.grouped_literal_outputs.size()" in helper
    assert "literal.value.type().ToString(), literal.value.ToString()" in helper
    assert "std::to_string(part.size())" in helper
    assert "source == shape.aggregate_source" in helper
    assert "columns[c].push_back(plan.grouped_literal_outputs[source - 1].value)" in helper


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("key_type", ["INTEGER", "BIGINT"])
def test_full_count_order_returns_all_256_keys_plus_null(tmp_path, mode, key_type):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared full COUNT")
    database = tmp_path / "full-count.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE records AS SELECT "
        f"CAST(CASE WHEN i%257=256 THEN NULL ELSE i%257 END AS {key_type}) AS k, "
        "i%2 AS gate, i%2 AS mirror FROM range(16391) t(i)"
    )
    queries = [
        "SELECT k,COUNT(*) AS n FROM records GROUP BY k ORDER BY n DESC",
        "SELECT k,COUNT(*) AS n FROM records WHERE k<>1 GROUP BY k ORDER BY n DESC",
        "SELECT k,COUNT(*) AS n FROM records WHERE gate=0 AND mirror=1 GROUP BY k ORDER BY n DESC",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    assert len(expected[0]) == 257
    assert any(key is None for key, _ in expected[0])
    assert not expected[2]
    with tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True) as target:
        for policy in ["off", "auto"]:
            target.execute(f"SET tqex_cuda_graph='{policy}'")
            for index in [0, 1, 2, 0]:
                for _ in range(3):
                    actual = target.execute(queries[index]).fetchall()
                    # Full SQL output, no LIMIT: check every key and count,
                    # while allowing any valid order among equal counts.
                    assert len(actual) == len(expected[index])
                    assert sorted(actual, key=repr) == sorted(expected[index], key=repr)
                    assert [row[1] for row in actual] == sorted((r[1] for r in actual), reverse=True)
                status = target.status()
                assert status["selected_engine"] == "tqex"
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
                if policy == "auto":
                    assert status["cuda_graph_hit"], json.dumps(
                        {"query": queries[index], "status": status}, ensure_ascii=False, sort_keys=True
                    )
                    assert status["cuda_graph_reason"] == "PREPARED_COUNT_WINDOW_REPLAY"
                else:
                    assert not status["cuda_graph_hit"]


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_full_count_rejects_raw_domain_wider_than_filtered_utinyint_proof(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA native COUNT")
    database = tmp_path / "wide-full-count.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute("CREATE TABLE records AS SELECT (i%512)::INTEGER AS k FROM range(16387) t(i)")
    # The optimizer can prove UTINYINT only AFTER filtering. The prepared
    # index covers all 512 raw groups and must decline a 257-capacity program.
    query = ("SELECT k,COUNT(*) AS n FROM records WHERE k>=0 AND k<=255 "
             "GROUP BY k ORDER BY n DESC")
    expected = setup.execute(query).fetchall()
    setup.close()
    assert len(expected) == 256
    with tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True) as target:
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            actual = target.execute(query).fetchall()
            assert len(actual) == 256
            assert sorted(actual, key=repr) == sorted(expected, key=repr)
            assert [row[1] for row in actual] == sorted((r[1] for r in actual), reverse=True)
        status = target.status()
        assert status["selected_engine"] == "tqex"
        assert status["native_physical_children"] == 0
        assert status["cpu_fallback_executions"] == 0
        assert status["cuda_graph_reason"] != "PREPARED_COUNT_WINDOW_REPLAY"


@pytest.mark.parametrize("key_type", ["INTEGER", "BIGINT"])
def test_full_count_lowering_has_output_types_before_physical_fallback(
    tmp_path, monkeypatch, capfd, key_type
):
    database = tmp_path / "count-output-types.duckdb"
    with duckdb.connect(str(database), config={"threads": 4}) as setup:
        setup.execute(
            "CREATE TABLE records AS SELECT "
            f"CAST(CASE WHEN i%257=256 THEN NULL ELSE i%257 END AS {key_type}) AS k "
            "FROM range(1028) t(i)"
        )
        query = "SELECT k,COUNT(*) AS n FROM records GROUP BY k ORDER BY n DESC"
        expected = setup.execute(query).fetchall()
    monkeypatch.setenv("TQEX_PREPARED_COUNT_TRACE", "1")
    capfd.readouterr()
    with tqex.connect(database, mode="tqex-hybrid", device="cpu", read_only=True,
                      require_native=True) as target:
        actual = target.execute(query).fetchall()
        assert sorted(actual, key=repr) == sorted(expected, key=repr)
        status = target.status()
        assert status["native_physical_children"] == 0
        assert status["cpu_fallback_executions"] == 0
    # This is the NativePlan observed by shape qualification, before the
    # physical operator can conceal missing types with its fallback schema.
    trace = capfd.readouterr().err
    entries = [line for line in trace.splitlines() if "stage=shape_enter" in line]
    assert entries, trace
    assert all("output_types=2" in line and "output_sources=[0,1]" in line
               for line in entries), trace
