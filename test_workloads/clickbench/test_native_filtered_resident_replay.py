"""SQL contracts for bounded numeric filtered-scan input residency."""

import os
from collections import Counter

import duckdb
import pytest

import tqex


@pytest.fixture
def filtered_database(tmp_path):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA filtered-scan input residency")
    database = tmp_path / "filtered.duckdb"
    with duckdb.connect(str(database), config={"threads": 8}) as setup:
        setup.execute(
            "CREATE TABLE items AS SELECT i AS row_id, "
            "CASE WHEN i % 17 = 0 THEN NULL ELSE 2 * (i % 23) END AS key, "
            "CASE WHEN i % 7 = 0 THEN NULL ELSE i * 3 END AS payload "
            "FROM range(16387) t(i)"
        )
    return database, device


def _oracle(database, sql):
    with duckdb.connect(str(database), read_only=True, config={"threads": 8}) as oracle:
        return oracle.execute(sql).fetchall()


def _assert_execution(connection, sql, expected, *, hit):
    # No ORDER BY: compare multisets, including duplicate and NULL values.
    assert Counter(connection.execute(sql).fetchall()) == Counter(expected)
    status = connection.status()
    assert status["selected_engine"] == "tqex"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert bool(status["aggregate_batch_cache_hit"]) is hit


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_filtered_replay_resets_selection_and_keeps_nullable_outputs(filtered_database, mode):
    database, device = filtered_database
    queries = [
        "SELECT row_id, payload FROM items WHERE key = 2",
        "SELECT row_id, payload FROM items WHERE key = 4",
        # Odd keys are absent but inside the column statistics range, so the
        # optimizer cannot replace this with an EMPTY_RESULT plan.
        "SELECT row_id, payload FROM items WHERE key = 3",
    ]
    expected = [_oracle(database, query) for query in queries]
    assert expected[0] and any(row[1] is None for row in expected[0])
    assert not expected[2]
    with tqex.connect(database, read_only=True, mode=mode, device=device,
                      require_native=True) as connection:
        # An empty selection must still finish publishing the raw input batch.
        _assert_execution(connection, queries[2], expected[2], hit=False)
        for index in [0, 1, 2, 0, 1]:
            _assert_execution(connection, queries[index], expected[index], hit=True)


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_filtered_replay_projects_new_columns_and_paginates(filtered_database, mode):
    database, device = filtered_database
    queries = [
        "SELECT key FROM items WHERE key >= 2",
        "SELECT row_id, payload FROM items WHERE key >= 2",
        "SELECT payload, row_id, key FROM items WHERE key >= 2",
        "SELECT key FROM items WHERE key >= 2",
    ]
    expected = [_oracle(database, query) for query in queries]
    assert all(len(rows) > 4096 for rows in expected)
    with tqex.connect(database, read_only=True, mode=mode, device=device,
                      require_native=True) as connection:
        for query, rows in zip(queries, expected):
            # Projection changes may need a new raw-column cache entry. The
            # second execution must replay and emit every output chunk once.
            assert Counter(connection.execute(query).fetchall()) == Counter(rows)
            _assert_execution(connection, query, rows, hit=True)


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_filtered_replay_does_not_reuse_inputs_inside_transaction(filtered_database, mode):
    database, device = filtered_database
    query = "SELECT row_id, payload FROM items WHERE key = 2"
    expected = _oracle(database, query)
    with tqex.connect(database, read_only=True, mode=mode, device=device,
                      require_native=True) as connection:
        _assert_execution(connection, query, expected, hit=False)
        _assert_execution(connection, query, expected, hit=True)
        connection.execute("BEGIN TRANSACTION")
        try:
            for _ in range(2):
                _assert_execution(connection, query, expected, hit=False)
        finally:
            connection.execute("ROLLBACK")
        # Re-entering autocommit may retain or rebuild the input cache, but
        # repeated execution must become eligible again.
        assert Counter(connection.execute(query).fetchall()) == Counter(expected)
        _assert_execution(connection, query, expected, hit=True)
