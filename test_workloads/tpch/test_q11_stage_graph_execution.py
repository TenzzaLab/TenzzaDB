import pytest
import torch

from test_workloads.tpch.queries import load_tpch_queries
from test_workloads.tpch.test_q19_native_execution import (
    SF1_DATABASE,
    _connect,
    _status,
)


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


def _q11():
    return load_tpch_queries()[10].sql


def test_shared_global_and_grouped_sum_synthetic_cpu():
    connection = _connect()
    try:
        connection.execute(
            """
            CREATE TABLE offers(
                product_key BIGINT, vendor_key BIGINT,
                cost DECIMAL(15,2), quantity INTEGER
            );
            CREATE TABLE vendors(vendor_key BIGINT, area_key BIGINT);
            CREATE TABLE areas(area_key BIGINT, label VARCHAR);
            INSERT INTO areas VALUES (1, 'chosen'), (2, 'other');
            INSERT INTO vendors VALUES (10, 1), (20, 2);
            INSERT INTO offers VALUES
                (1, 10, 2.00, 5),
                (2, 10, 4.00, 5),
                (3, 20, 100.00, 1);
            """
        )
        query = """
            SELECT product_key, sum(cost * quantity) AS value
            FROM offers, vendors, areas
            WHERE offers.vendor_key = vendors.vendor_key
              AND vendors.area_key = areas.area_key
              AND label = 'chosen'
            GROUP BY product_key
            HAVING sum(cost * quantity) > (
                SELECT sum(cost * quantity) * 0.1000000000
                FROM offers, vendors, areas
                WHERE offers.vendor_key = vendors.vendor_key
                  AND vendors.area_key = areas.area_key
                  AND label = 'chosen'
            )
            ORDER BY value DESC
        """
        assert _execute_exact(connection, query, "tqex-hybrid", "cpu") == [
            (2, 20.00),
            (1, 10.00),
        ]
    finally:
        connection.close()


def test_q11_sf1_matches_duckdb_cpu():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q11 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_exact(connection, _q11(), "tqex-hybrid", "cpu")
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q11_sf1_matches_duckdb_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q11 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_exact(connection, _q11(), mode, "cuda:0")
    finally:
        connection.close()
