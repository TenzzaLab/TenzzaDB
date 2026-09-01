import pytest
import torch

from test_workloads.tpch.queries import load_tpch_queries
from test_workloads.tpch.test_q19_native_execution import (
    SF1_DATABASE,
    _connect,
    _status,
)


def _q16():
    return load_tpch_queries()[15].sql


def _execute_exact(connection, mode, device):
    query = _q16()
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    expected = connection.execute(query).fetchall()
    connection.execute(f"SET tqex_execution_mode='{mode}'")
    connection.execute(f"SET tqex_device='{device}'")
    connection.execute("SET tqex_required=true")
    actual = connection.execute(query).fetchall()
    status = _status(connection)
    assert len(actual) > 2048
    assert actual == expected
    assert status["support_code"] == "SUPPORTED"
    assert status["selected_engine"] == "tqex"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    return actual


def test_q16_sf1_matches_duckdb_across_paginated_cpu_output():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q16 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        assert len(_execute_exact(connection, "tqex-hybrid", "cpu")) == 18314
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q16_sf1_matches_duckdb_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q16 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_exact(connection, mode, "cuda:0")
    finally:
        connection.close()
