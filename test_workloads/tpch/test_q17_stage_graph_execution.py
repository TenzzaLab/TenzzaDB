import pytest
import torch

from test_workloads.tpch.queries import load_tpch_queries
from test_workloads.tpch.test_q19_native_execution import (
    SF1_DATABASE,
    _connect,
    _status,
)


def _canonical_q17():
    return load_tpch_queries()[16].sql


def _execute_exact(connection, query, mode, device):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    expected = connection.execute(query).fetchall()
    connection.execute(f"SET tqex_execution_mode='{mode}'")
    connection.execute(f"SET tqex_device='{device}'")
    connection.execute("SET tqex_required=true")
    actual = connection.execute(query).fetchall()
    status = _status(connection)
    assert actual == expected
    assert status["support_code"] == "SUPPORTED"
    assert status["selected_engine"] == "tqex"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    return actual


def test_correlated_avg_lookup_synthetic_matches_duckdb_cpu():
    connection = _connect()
    try:
        connection.execute(
            """
            CREATE TABLE items(item_key BIGINT, label VARCHAR, box VARCHAR);
            CREATE TABLE events(
                item_key BIGINT,
                quantity DECIMAL(15,2),
                amount DECIMAL(15,2)
            );
            INSERT INTO items VALUES
                (1, 'chosen', 'small'),
                (2, 'other', 'small');
            INSERT INTO events VALUES
                (1, 1.00, 100.00),
                (1, 9.00, 200.00),
                (1, 10.00, 300.00),
                (2, 1.00, 900.00);
            """
        )
        query = """
            SELECT sum(amount) / 5.0 AS result
            FROM events, items
            WHERE events.item_key = items.item_key
              AND label = 'chosen'
              AND box = 'small'
              AND quantity < (
                  SELECT 0.3 * avg(quantity)
                  FROM events
                  WHERE events.item_key = items.item_key
              )
        """
        assert _execute_exact(connection, query, "tqex-hybrid", "cpu") == [
            (20.0,)
        ]
    finally:
        connection.close()


def test_q17_sf1_matches_duckdb_cpu():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q17 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_exact(connection, _canonical_q17(), "tqex-hybrid", "cpu")
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q17_sf1_matches_duckdb_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q17 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_exact(connection, _canonical_q17(), mode, "cuda:0")
    finally:
        connection.close()
