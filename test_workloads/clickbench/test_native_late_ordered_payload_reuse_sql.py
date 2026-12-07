"""Reuse already-scanned VARCHAR output after a proven ROWID late Top-N."""
import json
import os

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("key", ["tick", "stamp"])
def test_existing_single_varchar_payload_reuses_row_window(tmp_path, mode, key):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "ordered-payload.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE events AS SELECT CASE WHEN i=19999 THEN NULL ELSE i END AS tick, "
        "CASE WHEN i=19999 THEN NULL ELSE TIMESTAMP '2020-01-01' + i * INTERVAL '1 second' END AS stamp, "
        "CASE WHEN i%17=0 THEN NULL WHEN i%19=0 THEN '' ELSE '词组' || CAST(i AS VARCHAR) END AS payload, "
        "'extra' || CAST(i AS VARCHAR) AS extra FROM range(20000) input(i)"
    )
    queries = [
        f"SELECT payload FROM events WHERE payload <> '' ORDER BY {key} {direction} NULLS {nulls} LIMIT 7 OFFSET 2"
        for direction, nulls in (("ASC", "FIRST"), ("DESC", "LAST"))
    ]
    # Non-NULL sort keys are unique and there is only one NULL sort key, so
    # exact tuple equality does not depend on an arbitrary ORDER BY tie choice.
    expected = [setup.execute(query).fetchall() for query in queries]
    late_queries = [
        f"SELECT * FROM events WHERE payload <> '' ORDER BY {key} LIMIT 7 OFFSET 2",
        f"SELECT extra FROM events WHERE payload <> '' ORDER BY {key} LIMIT 7 OFFSET 2",
    ]
    late_expected = [setup.execute(query).fetchall() for query in late_queries]
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                          cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index, query in enumerate(queries):
            for _ in range(3):
                actual = target.execute(query).fetchall()
                assert actual == expected[index], (query, actual, expected[index])
            status = target.status()
            detail = json.dumps(status, ensure_ascii=False, default=str)
            assert "existing resident VARCHAR payload" in status["support_message"], detail
            assert status["cuda_graph_hit"], detail
            assert status["cuda_graph_reason"] == "ROW_TOPN_WINDOW_REPLAY", detail
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(queries[-1]).fetchall() == expected[-1]
        assert not target.status()["cuda_graph_hit"]
        target.execute("SET tqex_cuda_graph='auto'")
        # Multiple outputs and a payload absent from the narrow scan retain
        # the ordinary selected-row fetch implementation.
        for query, expected_rows in zip(late_queries, late_expected):
            assert target.execute(query).fetchall() == expected_rows
            status = target.status()
            assert "selected-row storage fetch" in status["support_message"]
            assert status["cuda_graph_reason"] != "ROW_TOPN_WINDOW_REPLAY"
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
    finally:
        target.close()
