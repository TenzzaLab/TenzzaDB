"""Prepared mixed-key DISTINCT must export active groups with zero results."""
import json
import os
from pathlib import Path

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("value", ["wide_value", "small_value"])
def test_mixed_distinct_preserves_zero_distinct_groups_and_changed_sources(tmp_path, mode, value):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared DISTINCT")
    database = tmp_path / "mixed-distinct.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE events AS SELECT "
        "CAST(CASE WHEN g=2 THEN NULL ELSE g END AS INTEGER) AS bucket, "
        "CASE WHEN g=5 THEN NULL ELSE '词组' || CAST(g AS VARCHAR) END AS label, "
        "CASE WHEN g=3 OR i%5=0 THEN NULL "
        "ELSE -9000000000000000000::BIGINT + (i%(g+1))*100000000000000000::BIGINT END AS wide_value, "
        "CAST(CASE WHEN g=3 OR i%5=0 THEN NULL ELSE i%(g+1)-4 END AS INTEGER) AS small_value, "
        "g AS pick, i%2 AS flag, i%2 AS mirror FROM range(1,9) groups(g), LATERAL range((g+1)*3) input(i)"
    )
    other_value = "small_value" if value == "wide_value" else "wide_value"
    cases = [
        (value, "pick>=1", "DESC", 20, 0),
        (value, "pick>=5", "DESC", 5, 1),
        (value, f"{value} IS NULL", "ASC", 20, 0),
        (value, "pick>=1", "ASC", 5, 1),
        (other_value, "label<>''", "DESC", 20, 0),
        (value, "flag=0 AND mirror=1", "DESC", 20, 0),
        (value, "label<>''", "ASC", 20, 0, True),
    ]
    bases = []
    for case in cases:
        column, predicate = case[:2]
        outputs = (f"COUNT(DISTINCT {column}) AS n,bucket,label" if len(case) > 5 else
                   f"bucket,label,COUNT(DISTINCT {column}) AS n")
        bases.append(f"SELECT {outputs} FROM events WHERE {predicate} GROUP BY bucket,label")
    references = [setup.execute(base).fetchall() for base in bases]
    setup.close()
    assert any(row[2] == 0 for row in references[0])
    assert references[2] and all(row[2] == 0 for row in references[2])
    assert not references[5]
    with tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                      cpu_threads=4) as target:
        first_auto_checked = False
        for policy in ["off", "auto"]:
            target.execute(f"SET tqex_cuda_graph='{policy}'")
            for index in [0, 1, 2, 3, 4, 5, 6, 0]:
                _, _, direction, limit, offset = cases[index][:5]
                count_first = len(cases[index]) > 5
                sql = f"{bases[index]} ORDER BY n {direction} LIMIT {limit} OFFSET {offset}"
                reference = {(tuple(row[1:]), row[0]) if count_first else (tuple(row[:2]), row[2])
                             for row in references[index]}
                reference = dict(reference)
                for iteration in range(3):
                    rows = target.execute(sql).fetchall()
                    observed = target.status()
                    detail = json.dumps({"query": sql, "iteration": iteration,
                                         "rows": rows, "status": observed}, ensure_ascii=False, default=str)
                    if policy == "auto" and not first_auto_checked:
                        # OFF ended on this same raw-input query. Its proved
                        # immutable dictionary sidecars must be reusable at the
                        # first AUTO execution, without a fresh cold scan.
                        assert observed["aggregate_batch_cache_hit"], detail
                        assert observed["cuda_graph_hit"], detail
                        assert observed["cuda_graph_reason"] == "PREPARED_MULTI_DISTINCT_WINDOW_REPLAY", detail
                        first_auto_checked = True
                    if count_first:
                        rows = [(row[1], row[2], row[0]) for row in rows]
                    assert len(rows) == min(limit, max(0, len(reference)-offset)), detail
                    assert len({tuple(row[:2]) for row in rows}) == len(rows), detail
                    assert all(tuple(row[:2]) in reference and row[2] == reference[tuple(row[:2])]
                               for row in rows), detail
                    assert [row[2] for row in rows] == sorted(reference.values(), reverse=direction == "DESC")[
                        offset:offset+limit], detail
                status = target.status()
                assert status["selected_engine"] == "tqex"
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
                if policy == "auto":
                    assert status["aggregate_batch_cache_hit"], detail
                    assert status["cuda_graph_hit"], detail
                    assert status["cuda_graph_reason"] == "PREPARED_MULTI_DISTINCT_WINDOW_REPLAY", detail


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_two_warmups_publish_distinct_graph_without_consuming_cold_result(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared DISTINCT")
    database = tmp_path / "distinct-prewarm.duckdb"
    with duckdb.connect(str(database), config={"threads": 4}) as setup:
        setup.execute("CREATE TABLE events AS SELECT CAST(g AS INTEGER) AS bucket, "
                      "'label' || CAST(g AS VARCHAR) AS label, CAST(i%g AS BIGINT) AS value "
                      "FROM range(1,8) grp(g), LATERAL range(g*3) input(i)")
        query = ("SELECT COUNT(DISTINCT value) AS n,bucket,label FROM events WHERE label<>'' "
                 "GROUP BY bucket,label ORDER BY n ASC LIMIT 4")
        expected = setup.execute(query).fetchall()
    with tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                      cpu_threads=4) as target:
        target.execute("SET tqex_cuda_graph='auto'")
        target.execute("SET tqex_string_dictionary_cache='required'")
        for _ in range(2):
            assert target.execute(query).fetchall() == expected
        warm = target.status()
        detail = json.dumps(warm, default=str)
        assert warm["cuda_graph_captured"] and not warm["cuda_graph_hit"], detail
        assert warm["cuda_graph_replay_count"] == 0, detail
        assert warm["cuda_graph_reason"] == "PREPARED_MULTI_DISTINCT_WINDOW_PREWARM", detail
        assert target.execute(query).fetchall() == expected
        replay = target.status()
        assert replay["cuda_graph_hit"] and replay["aggregate_batch_cache_hit"]
        assert replay["cuda_graph_replay_count"] == 1
        assert replay["cuda_graph_reason"] == "PREPARED_MULTI_DISTINCT_WINDOW_REPLAY"
        assert replay["native_physical_children"] == 0 and replay["cpu_fallback_executions"] == 0


def test_distinct_cold_prewarm_does_not_enable_execution_until_successful_admission():
    source = (Path(__file__).resolve().parents[2] /
              "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    method = source.split("void MaybePrewarmPreparedMultiDistinctWindow(", 1)[1].split(
        "void MaybePrepareGroupedTopNPipeline(", 1)[0]
    assert "shared_ptr<NativePreparedMultiDistinctWindowCache> prepared;" in method
    assert "*varchar_dictionary_ledger, prepared, reason" in method
    assert method.index("if (admitted)") < method.index("cached.prepared_multi_distinct_window = std::move(prepared)")
    assert "prepared_multi_distinct_window_enabled =" not in method
