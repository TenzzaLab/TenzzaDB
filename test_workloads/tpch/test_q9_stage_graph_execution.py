import pytest
import torch

from test_workloads.tpch.test_q9_stage_graph_plan import (
    SF1_DATABASE,
    _assert_supported,
    _canonical_q9,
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


def test_q9_synthetic_profit_year_and_composite_order_match_duckdb():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute_with_oracle(
            connection, _synthetic_query(), "q9_synthetic_execution"
        )
    finally:
        connection.close()
    assert [(row[0], row[1], str(row[2])) for row in result] == [
        ("ALPHA", 2021, "80.0000"),
        ("BETA", 2022, "129.0000"),
    ]


def test_q9_sf1_matches_duckdb_with_zero_fallback():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q9 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        result = _execute_with_oracle(
            connection, _canonical_q9(), "q9_sf1_execution"
        )
    finally:
        connection.close()
    assert len(result) == 175


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q9_sf1_matches_duckdb_with_zero_fallback_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q9 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        query = _canonical_q9()
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        expected = connection.execute(query).fetchall()
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute("SET tqex_device='cuda:0'")
        connection.execute("SET tqex_required=true")
        name = f"q9_sf1_{mode.replace('-', '_')}"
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
