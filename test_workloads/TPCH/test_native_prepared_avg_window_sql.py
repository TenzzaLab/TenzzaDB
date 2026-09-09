"""Whole-SQL AVG(length(VARCHAR)) / COUNT HAVING prepared-window contract."""
import os
import json

import duckdb
import pytest
import tqex


@pytest.fixture
def avg_fixture(tmp_path):
    database = tmp_path / "prepared-average.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute(
        "CREATE TABLE observations AS SELECT "
        "CASE WHEN g=11 THEN NULL ELSE CAST(g AS INTEGER) END AS bucket, "
        "CASE WHEN g=11 THEN NULL ELSE g END AS wide_bucket, "
        "CASE WHEN g=7 OR i%7=0 THEN NULL WHEN i%11=0 THEN '' "
        "ELSE repeat('雪', CAST(g+1 AS INTEGER)) || 'é💡' END AS uri, "
        "CASE WHEN g=7 OR i%7=0 THEN NULL WHEN i%11=0 THEN '' "
        "ELSE repeat('é', CAST(14-g AS INTEGER)) || '💡' END AS other_uri, "
        "CAST(i%2 AS INTEGER) AS parity, CAST(i%2 AS INTEGER) AS parity_copy, "
        "CAST(CASE WHEN i=0 THEN 1 ELSE 0 END AS INTEGER) AS marker "
        "FROM range(12) AS groupset(g), LATERAL range((g+2)*16) AS items(i)"
    )
    setup.close()
    return database


def assert_native_status(target, *, graph, query_index=None, query=None, iteration=None):
    status = target.status()
    detail = json.dumps({"query_index": query_index, "query": query, "iteration": iteration,
                         "status": status}, ensure_ascii=False, default=str)
    assert status["native_physical_children"] == 0, detail
    assert status["cpu_fallback_executions"] == 0, detail
    assert status["selected_engine"] == "tqex", detail
    if graph:
        assert status["aggregate_batch_cache_hit"], detail
        assert status["cuda_graph_hit"], detail
        assert status["cuda_graph_reason"] == "PREPARED_AVG_WINDOW_REPLAY", detail
    return status


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("key", ["bucket", "wide_bucket"])
def test_prepared_avg_utf8_nulls_having_order_offset_and_source_identity(avg_fixture, mode, key):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared AVG replay")
    queries = [
        # Q28-like shape, with unrelated table/column names and a low threshold.
        f"SELECT {key}, AVG(length(uri)) AS mean, COUNT(*) AS n FROM observations "
        f"WHERE uri<>'' GROUP BY {key} HAVING COUNT(*)>10 ORDER BY mean DESC LIMIT 25",
        # The all-NULL URI group qualifies by activity while its AVG stays NULL.
        f"SELECT {key}, AVG(length(uri)) AS mean, COUNT(*) AS n FROM observations "
        f"GROUP BY {key} HAVING COUNT(*)>10 ORDER BY mean ASC NULLS FIRST LIMIT 25",
        # Output permutation plus a numeric mask, another threshold and OFFSET.
        f"SELECT COUNT(*) AS n, AVG(length(uri)) AS mean, {key} FROM observations "
        f"WHERE parity=0 GROUP BY {key} HAVING COUNT(*)>40 "
        f"ORDER BY mean DESC NULLS LAST LIMIT 4 OFFSET 1",
        f"SELECT {key}, AVG(length(uri)) AS mean, COUNT(*) AS n FROM observations "
        f"GROUP BY {key} HAVING COUNT(*)>0 ORDER BY mean DESC NULLS FIRST LIMIT 3",
        # Distinct source column/domain and feature values must change ordering.
        f"SELECT {key}, AVG(length(other_uri)) AS mean, COUNT(*) AS n FROM observations "
        f"WHERE other_uri<>'' GROUP BY {key} HAVING COUNT(*)>10 ORDER BY mean DESC LIMIT 5",
    ]
    oracle = duckdb.connect(str(avg_fixture), read_only=True, config={"threads": 8})
    try:
        expected = [oracle.execute(query).fetchall() for query in queries]
    finally:
        oracle.close()
    # Exact UTF-8 codepoint lengths, not byte lengths: 雪 + é + 💡 is 3.
    assert next(row[1] for row in expected[0] if row[0] == 0) == 3.0
    assert any(row[0] is None for row in expected[0])
    assert expected[1][0][1] is None
    assert expected[3][0][1] is None

    target = tqex.connect(avg_fixture, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        # Five executions allow initial dictionary publication, producer LUT
        # warmup and capture; all cold results are checked as well as replay.
        for index in [0, 1, 2, 3, 4, 0]:
            for iteration in range(5):
                actual = target.execute(queries[index]).fetchall()
                assert actual == expected[index], json.dumps({"query_index": index, "query": queries[index],
                    "iteration": iteration, "actual": actual, "expected": expected[index]}, ensure_ascii=False, default=str)
                assert_native_status(target, graph=False, query_index=index, query=queries[index], iteration=iteration)
            assert_native_status(target, graph=True, query_index=index, query=queries[index], iteration=iteration)
        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(queries[0]).fetchall() == expected[0]
        assert not assert_native_status(target, graph=False, query_index=0, query=queries[0], iteration="off")["cuda_graph_hit"]
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            assert target.execute(queries[0]).fetchall() == expected[0]
        assert_native_status(target, graph=True, query_index=0, query=queries[0], iteration="auto_return")
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_avg_runtime_empty_selection_and_having_window(avg_fixture, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared AVG replay")
    # All predicates use values present in their column statistics. The empty
    # cases execute selection/HAVING instead of requiring EMPTY_RESULT lowering.
    queries = [
        "SELECT bucket, AVG(length(uri)) AS mean, COUNT(*) AS n FROM observations "
        "WHERE marker=1 GROUP BY bucket HAVING COUNT(*)>10 ORDER BY mean DESC LIMIT 10",
        "SELECT bucket, AVG(length(uri)) AS mean, COUNT(*) AS n FROM observations "
        "WHERE parity=0 AND parity_copy=1 GROUP BY bucket HAVING COUNT(*)>10 "
        "ORDER BY mean ASC NULLS LAST LIMIT 10",
        "SELECT bucket, AVG(length(uri)) AS mean, COUNT(*) AS n FROM observations "
        "WHERE uri<>'' GROUP BY bucket HAVING COUNT(*)>10 "
        "ORDER BY mean DESC LIMIT 10 OFFSET 20",
    ]
    oracle = duckdb.connect(str(avg_fixture), read_only=True, config={"threads": 8})
    try:
        assert [oracle.execute(query).fetchall() for query in queries] == [[], [], []]
    finally:
        oracle.close()
    target = tqex.connect(avg_fixture, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index, query in enumerate(queries):
            for iteration in range(5):
                assert target.execute(query).fetchall() == [], json.dumps({"query_index": index, "query": query,
                    "iteration": iteration}, ensure_ascii=False)
                assert_native_status(target, graph=False, query_index=index, query=query, iteration=iteration)
            # OFFSET beyond the complete candidate bound legitimately uses the
            # ordinary native path because its prepared output capacity is zero.
            if index != 2:
                assert_native_status(target, graph=True, query_index=index, query=query, iteration=iteration)
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_avg_does_not_admit_length_of_derived_varchar(avg_fixture, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires configured native CUDA execution")
    query = ("SELECT bucket,AVG(length(upper(uri))) AS mean,COUNT(*) AS n FROM observations "
             "GROUP BY bucket HAVING COUNT(*)>10 ORDER BY mean DESC LIMIT 25")
    with tqex.connect(avg_fixture, read_only=True, mode=mode, device=device, require_native=True) as target:
        with pytest.raises(duckdb.NotImplementedException, match="NATIVE_PLAN_UNAVAILABLE"):
            target.execute(query).fetchall()
        assert target.status()["cpu_fallback_executions"] == 0
