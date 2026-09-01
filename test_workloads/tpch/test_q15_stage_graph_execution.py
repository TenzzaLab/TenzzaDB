from decimal import Decimal

import pytest
import torch

from test_workloads.tpch.test_q15_stage_graph_plan import (
    SF1_DATABASE,
    _assert_supported,
    _canonical_q15,
    _connect,
    _create_synthetic_tables,
    _status,
    _synthetic_query,
)


def _execute_with_oracle(connection, query, name, mode, device):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    expected = connection.execute(query).fetchall()
    connection.execute(f"SET tqex_execution_mode='{mode}'")
    connection.execute(f"SET tqex_device='{device}'")
    connection.execute("SET tqex_required=true")
    connection.execute(f"PREPARE {name} AS {query.rstrip().rstrip(';')}")
    prepare_status = _status(connection)
    actual = connection.execute(f"EXECUTE {name}").fetchall()
    final_status = _status(connection)
    _assert_supported(prepare_status)
    assert final_status["native_physical_children"] == 0
    assert final_status["cpu_fallback_executions"] == 0
    assert actual == expected
    return actual


def test_q15_synthetic_revenue_cte_max_ties_match_duckdb_cpu():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute_with_oracle(
            connection,
            _synthetic_query(),
            "q15_synthetic",
            "tqex-hybrid",
            "cpu",
        )
    finally:
        connection.close()
    assert result == [
        (3, "blue", "west", "300", Decimal("90.0000000")),
        (7, "amber", "east", "700", Decimal("90.0000000")),
    ]


def test_q15_sf1_matches_duckdb_with_zero_fallback_cpu():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q15 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_with_oracle(
            connection,
            _canonical_q15(),
            "q15_sf1_cpu",
            "tqex-hybrid",
            "cpu",
        )
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q15_sf1_matches_duckdb_with_zero_fallback_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q15 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_with_oracle(
            connection,
            _canonical_q15(),
            f"q15_sf1_{mode.replace('-', '_')}",
            mode,
            "cuda:0",
        )
    finally:
        connection.close()
