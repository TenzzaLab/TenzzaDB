import pytest
import torch

from test_workloads.tpch.test_q13_stage_graph_plan import (
    SF1_DATABASE,
    _assert_supported,
    _canonical_q13,
    _connect,
    _create_synthetic_tables,
    _prepare_required,
    _status,
    _synthetic_query,
)


def _execute_with_oracle(connection, query, name):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    expected = connection.execute(query).fetchall()
    status = _prepare_required(connection, name, query)
    actual = connection.execute(f"EXECUTE {name}").fetchall()
    final_status = _status(connection)
    _assert_supported(status)
    assert final_status["native_physical_children"] == 0
    assert final_status["cpu_fallback_executions"] == 0
    assert actual == expected
    return actual


def test_q13_left_join_preserves_duplicates_nulls_and_order_ties():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute_with_oracle(
            connection, _synthetic_query(), "q13_duplicates_nulls"
        )
    finally:
        connection.close()
    assert result == [(3, 2), (2, 2), (0, 2)]


def test_q13_empty_build_emits_zero_count_group_without_fallback():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query()
        status = _prepare_required(connection, "q13_empty_build", query)
        connection.execute("DELETE FROM events")
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        expected = connection.execute(query).fetchall()
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        result = connection.execute("EXECUTE q13_empty_build").fetchall()
        final_status = _status(connection)
    finally:
        connection.close()
    _assert_supported(status)
    assert final_status["native_physical_children"] == 0
    assert final_status["cpu_fallback_executions"] == 0
    assert result == expected
    assert result == [(0, 6)]


def test_q13_sf1_matches_duckdb_with_zero_fallback():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q13 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        result = _execute_with_oracle(
            connection, _canonical_q13(), "q13_sf1_execution"
        )
    finally:
        connection.close()
    assert len(result) == 42


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q13_sf1_matches_duckdb_with_zero_fallback_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q13 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        query = _canonical_q13()
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        expected = connection.execute(query).fetchall()
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute("SET tqex_device='cuda:0'")
        connection.execute("SET tqex_required=true")
        name = f"q13_sf1_{mode.replace('-', '_')}"
        connection.execute(f"PREPARE {name} AS {query}")
        prepare_status = _status(connection)
        actual = connection.execute(f"EXECUTE {name}").fetchall()
        final_status = _status(connection)
    finally:
        connection.close()
    _assert_supported(prepare_status)
    assert final_status["native_physical_children"] == 0
    assert final_status["cpu_fallback_executions"] == 0
    assert actual == expected
