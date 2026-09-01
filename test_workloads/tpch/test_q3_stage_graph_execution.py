import os

import pytest
import torch

from test_workloads.tpch.test_q3_stage_graph_plan import (
    SF1_DATABASE,
    _assert_supported,
    _connect,
    _create_synthetic_tables,
    _canonical_q3,
    _prepare_required,
    _status,
    _synthetic_query,
)


def _execute_prepared_after_mutation(connection, query, name, mutation):
    status = _prepare_required(connection, name, query)
    mutation(connection)
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    expected = connection.execute(query).fetchall()
    connection.execute("SET tqex_execution_mode='tqex-hybrid'")
    connection.execute("SET tqex_device='cpu'")
    connection.execute("SET tqex_required=true")
    actual = connection.execute(f"EXECUTE {name}").fetchall()
    _assert_supported(status)
    assert _status(connection)["cpu_fallback_executions"] == 0
    assert actual == expected
    return actual


def test_q3_chained_hash_preserves_duplicates_and_nulls():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)

        def add_edges(current):
            current.execute(
                """
                INSERT INTO audience VALUES (1, 'GREEN'), (NULL, 'GREEN');
                INSERT INTO sales VALUES
                    (14, 3, DATE '2021-01-04', NULL),
                    (15, NULL, DATE '2021-01-05', 9);
                INSERT INTO entries VALUES
                    (14, 5.00, 0.00, DATE '2022-01-06'),
                    (15, 7.00, 0.00, DATE '2022-01-07'),
                    (NULL, 8.00, 0.00, DATE '2022-01-08');
                """
            )

        result = _execute_prepared_after_mutation(
            connection, _synthetic_query(), "q3_duplicates_nulls", add_edges
        )
    finally:
        connection.close()
    assert len(result) == 2


def test_q3_chained_hash_empty_build_returns_empty_without_fallback():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute_prepared_after_mutation(
            connection,
            _synthetic_query(),
            "q3_empty_build",
            lambda current: current.execute("DELETE FROM audience"),
        )
    finally:
        connection.close()
    assert result == []


def test_q3_sf1_matches_duckdb_with_zero_fallback():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q3 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        query = _canonical_q3()
        expected = connection.execute(query).fetchall()
        status = _prepare_required(connection, "q3_sf1_execution", query)
        actual = connection.execute("EXECUTE q3_sf1_execution").fetchall()
        final_status = _status(connection)
    finally:
        connection.close()
    _assert_supported(status)
    assert final_status["cpu_fallback_executions"] == 0
    assert actual == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q3_sf1_matches_duckdb_with_zero_fallback_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q3 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        query = _canonical_q3()
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        expected = connection.execute(query).fetchall()
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute("SET tqex_device='cuda:0'")
        connection.execute("SET tqex_required=true")
        connection.execute(f"PREPARE q3_sf1_{mode.replace('-', '_')} AS {query}")
        prepare_status = _status(connection)
        actual = connection.execute(
            f"EXECUTE q3_sf1_{mode.replace('-', '_')}"
        ).fetchall()
        final_status = _status(connection)
    finally:
        connection.close()
    _assert_supported(prepare_status)
    assert final_status["cpu_fallback_executions"] == 0
    assert actual == expected


@pytest.mark.skipif(
    os.environ.get("TQEX_RUN_STAGE_MULTIMORSEL") != "1",
    reason="set TQEX_RUN_STAGE_MULTIMORSEL=1 for the bounded >1M-row lane",
)
def test_q3_chained_hash_streams_multiple_lineitem_morsels():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)

        def replace_entries(current):
            current.execute("DELETE FROM entries")
            current.execute(
                """
                INSERT INTO entries
                SELECT 11::BIGINT AS sale_ref,
                       1.00::DECIMAL(15,2) AS amount,
                       0.00::DECIMAL(15,2) AS rebate,
                       DATE '2022-01-02' AS dispatch_date
                FROM range(1048600)
                """
            )

        result = _execute_prepared_after_mutation(
            connection, _synthetic_query(), "q3_multi_morsel", replace_entries
        )
    finally:
        connection.close()
    assert len(result) == 1
    assert str(result[0][1]) == "1048600.0000"
