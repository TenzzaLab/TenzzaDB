import os

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_integer_rank_inputs_are_charged_and_recompute_filtered_groups(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires CUDA")
    rows = 40003
    database = tmp_path / "numeric-rank.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute(
        "CREATE TABLE records AS SELECT "
        "CASE WHEN i%11=0 THEN NULL WHEN i%17=0 THEN 9223372036854775807::BIGINT "
        "ELSE -9223372036854775807::BIGINT + (i%97)*90000000000000000::BIGINT END AS k, "
        "CASE WHEN i%7=0 THEN NULL ELSE CAST(i%3 AS VARCHAR) END AS label "
        f"FROM range({rows}) t(i)"
    )
    queries = [
        "SELECT k,label,COUNT(*) AS n FROM records GROUP BY k,label ORDER BY n DESC LIMIT 1000",
        "SELECT k,label,COUNT(*) AS n FROM records WHERE label <> '1' "
        "GROUP BY k,label ORDER BY n DESC LIMIT 1000",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        statuses = []
        for _ in range(4):
            actual = target.execute(queries[0]).fetchall()
            assert sorted(actual, key=repr) == sorted(expected[0], key=repr)
            statuses.append(target.status())
        admitted = [s["aggregate_batch_cache_bytes"] for s in statuses
                    if not s["aggregate_batch_cache_hit"] and s["aggregate_batch_cache_bytes"]]
        assert admitted, "must observe immutable input admission before ranked replay"
        assert statuses[-1]["aggregate_batch_cache_hit"]
        assert statuses[-1]["aggregate_batch_cache_bytes"] >= min(admitted) + rows * 4
        for index in [1, 0, 1]:
            for _ in range(3):
                actual = target.execute(queries[index]).fetchall()
                assert sorted(actual, key=repr) == sorted(expected[index], key=repr)
                assert [r[2] for r in actual] == sorted([r[2] for r in actual], reverse=True)
            status = target.status()
            assert status["aggregate_batch_cache_hit"]
            assert status["selected_engine"] == "tqex"
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
    finally:
        target.close()
