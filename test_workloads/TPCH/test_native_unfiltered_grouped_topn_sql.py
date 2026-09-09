"""Unfiltered numeric groups reuse the bounded grouped Top-N graph program."""

import os
from pathlib import Path

import duckdb
import pytest
import tqex


def test_grouped_topn_lowering_keeps_filter_and_shape_bounds():
    root = Path(__file__).resolve().parents[2]
    source = (root / "duckdb_extension/src/tqex/native_plan.cpp").read_text()
    qualifier = source.split("bool TryGetNativeGroupedTopNPipelineShape(", 1)[1].split(
        "bool TryGetNativeNumericPairCountWindowShape(", 1
    )[0]
    assert "(!plan.string_filters.empty() &&" in qualifier
    assert "if (!plan.string_filters.empty()) {" in qualifier
    assert "plan.string_filters.size() != 1" in qualifier
    assert "plan.string_filters[0].kind != TQEX_STRING_PREDICATE_NE" in qualifier
    assert "!plan.filter_clauses.empty()" in qualifier
    assert "!plan.expression_instructions.empty()" in qualifier
    assert 'reject("DICTIONARY_NOT_CODE_ONLY")' in qualifier
    assert "TQEX_GROUPED_TOPN_PIPELINE_MAX_ROWS" in qualifier
    assert 'reject("OUTPUT_MAPPING")' in qualifier
    for forbidden in ('"Q33"', '"WatchID"', '"hits"'):
        assert forbidden not in qualifier


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("wide_keys", [False, True])
def test_unfiltered_grouped_topn_graph_replays_exact_sql(tmp_path, mode, wide_keys):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA graph replay")
    database = tmp_path / "numeric-groups.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    # Distinct group sizes make the COUNT ordering deterministic. Wide keys
    # force exact lexicographic preparation when mixed-radix packing overflows.
    key0 = "g * 10000000000000000" if wide_keys else "g"
    key1 = "-g * 10000000000000000" if wide_keys else "g * 2"
    setup.execute(
        "CREATE TABLE events AS SELECT "
        f"CAST({key0} AS BIGINT) AS a, CAST({key1} AS BIGINT) AS b, "
        "CAST(g - 7 AS INTEGER) AS amount, "
        "CAST(i % 19 - 9 AS INTEGER) AS width "
        "FROM range(1, 13) AS grp(g), LATERAL range(g * 100) AS input_rows(i)"
    )
    query = (
        "SELECT a, b, COUNT(*) AS c, SUM(amount), AVG(width) FROM events "
        "GROUP BY a, b ORDER BY c DESC LIMIT 10"
    )
    filtered = query.replace("FROM events ", "FROM events WHERE amount >= 0 ")
    expected = setup.execute(query).fetchall()
    expected_filtered = setup.execute(filtered).fetchall()
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device,
                          require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(4):
            assert target.execute(query).fetchall() == expected
        status = target.status()
        assert status["cuda_graph_hit"]
        assert status["cuda_graph_reason"] == "HIT"
        assert status["native_physical_children"] == 0
        assert status["cpu_fallback_executions"] == 0

        # An unsupported graph predicate remains native eager execution and
        # must never replay the unfiltered selection from the captured program.
        assert target.execute(filtered).fetchall() == expected_filtered
        assert not target.status()["cuda_graph_hit"]
        assert target.status()["cpu_fallback_executions"] == 0
        assert target.status()["native_physical_children"] == 0

        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(query).fetchall() == expected
        assert not target.status()["cuda_graph_hit"]
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            assert target.execute(query).fetchall() == expected
        assert target.status()["cuda_graph_hit"]
        assert target.status()["native_physical_children"] == 0
        assert target.status()["cpu_fallback_executions"] == 0
    finally:
        target.close()
