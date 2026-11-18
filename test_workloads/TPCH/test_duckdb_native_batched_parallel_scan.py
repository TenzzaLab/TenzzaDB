"""SQL contracts for batched hand-off on the parallel native scan schedule.

The parallel scan used to hand the consumer one 2048-row block per scan call.
For selective numeric predicates that made the parallel schedule lose badly to
the serial path (ClickBench Q2/Q8), so grouped numeric-key scans were forced
serial. Workers now accumulate 32K-row batches before handing them off; these
tests keep the batched schedule exact for both grouped and ungrouped shapes.
"""

import os
from collections import Counter

import duckdb
import pytest

import tqex


# The planner keeps filters on the device below the storage pushdown cutoff.
ROWS = 10_000_000


@pytest.fixture(scope="module")
def batched_database(tmp_path_factory):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires a real CUDA/HIP device for the parallel scan")
    database = tmp_path_factory.mktemp("batched") / "batched.duckdb"
    with duckdb.connect(str(database), config={"threads": 8}) as setup:
        setup.execute(
            "CREATE TABLE items AS SELECT i AS row_id, "
            "i % 32 AS key, CASE WHEN i % 19 = 0 THEN NULL "
            "WHEN i % 199 = 0 THEN i % 7 ELSE 0 END AS sparse "
            "FROM range(?) t(i)",
            [ROWS],
        )
    return database, device


def _oracle(database, sql):
    with duckdb.connect(
        str(database), read_only=True, config={"threads": 8}
    ) as oracle:
        return oracle.execute(sql).fetchall()


def _assert_execution(connection, sql, expected):
    rows = connection.execute(sql).fetchall()
    assert len(rows) == len(expected)
    for left, right in zip(sorted(rows), sorted(expected)):
        assert left == right
    status = connection.status()
    assert status["selected_engine"] == "tqex"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_selective_grouped_numeric_filter_uses_batched_parallel_scan(
    batched_database, mode
):
    database, device = batched_database
    queries = [
        "SELECT key, COUNT(*) FROM items WHERE key <> 0 "
        "GROUP BY key ORDER BY COUNT(*) DESC",
        "SELECT key, COUNT(*) FROM items WHERE sparse <> 0 "
        "GROUP BY key ORDER BY COUNT(*) DESC",
    ]
    expected = [_oracle(database, query) for query in queries]
    with tqex.connect(
        database,
        read_only=True,
        mode=mode,
        device=device,
        require_native=True,
    ) as connection:
        for _ in range(3):
            for query, rows in zip(queries, expected):
                _assert_execution(connection, query, rows)


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_pushed_filtered_projection_streams_exact_rows(batched_database, mode):
    database, device = batched_database
    queries = [
        "SELECT key, row_id, key FROM items WHERE sparse = 5",
        "SELECT row_id, sparse FROM items WHERE sparse <> 0 AND row_id IN (199, 398, 597)",
    ]
    expected = [_oracle(database, query) for query in queries]
    assert len(expected[0]) > 2048
    assert len(expected[1]) == 3
    with tqex.connect(database, read_only=True, mode=mode, device=device,
                      require_native=True) as connection:
        for query, rows in zip(queries, expected):
            _assert_execution(connection, query, rows)


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_selective_ungrouped_numeric_filter_uses_batched_parallel_scan(
    batched_database, mode
):
    database, device = batched_database
    queries = [
        "SELECT COUNT(*) FROM items WHERE key <> 0",
        "SELECT COUNT(*), SUM(key) FROM items WHERE sparse <> 0",
        "SELECT COUNT(*) FROM items WHERE sparse = 5",
    ]
    expected = [_oracle(database, query) for query in queries]
    with tqex.connect(
        database,
        read_only=True,
        mode=mode,
        device=device,
        require_native=True,
    ) as connection:
        for _ in range(2):
            for query, rows in zip(queries, expected):
                _assert_execution(connection, query, rows)
