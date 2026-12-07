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


def _q21():
    return load_tpch_queries()[20].sql


def test_correlated_extrema_count_top100_synthetic_cpu():
    connection = _connect()
    try:
        connection.execute(
            """
            CREATE TABLE businesses(
                business_id BIGINT, country_id BIGINT, business_name VARCHAR
            );
            CREATE TABLE countries(country_id BIGINT, country_name VARCHAR);
            CREATE TABLE purchases(purchase_id BIGINT, status VARCHAR);
            CREATE TABLE shipments(
                purchase_id BIGINT, business_id BIGINT,
                commit_date DATE, receipt_date DATE
            );
            INSERT INTO countries VALUES (1, 'FOCUS'), (2, 'OTHER');
            INSERT INTO businesses VALUES
                (10, 1, 'Business A'),
                (20, 1, 'Business B'),
                (30, 1, 'Business C'),
                (40, 2, 'Business D');
            INSERT INTO purchases VALUES
                (1, 'F'), (2, 'F'), (3, 'F'), (4, 'F'), (5, 'O');
            INSERT INTO shipments VALUES
                (1, 10, DATE '1995-01-01', DATE '1995-01-03'),
                (1, 20, DATE '1995-01-03', DATE '1995-01-03'),
                (2, 10, DATE '1995-02-01', DATE '1995-02-03'),
                (2, 30, DATE '1995-02-01', DATE '1995-02-04'),
                (3, 20, DATE '1995-03-01', DATE '1995-03-02'),
                (4, 10, DATE '1995-04-01', DATE '1995-04-02'),
                (4, 20, DATE '1995-04-02', DATE '1995-04-02'),
                (5, 10, DATE '1995-05-01', DATE '1995-05-02'),
                (5, 20, DATE '1995-05-02', DATE '1995-05-02');
            """
        )
        query = """
            SELECT business_name, count(*) AS waiting
            FROM businesses, shipments first_ship, purchases, countries
            WHERE businesses.business_id = first_ship.business_id
              AND purchases.purchase_id = first_ship.purchase_id
              AND purchases.status = 'F'
              AND first_ship.receipt_date > first_ship.commit_date
              AND EXISTS (
                  SELECT 1 FROM shipments other_ship
                  WHERE other_ship.purchase_id = first_ship.purchase_id
                    AND other_ship.business_id <> first_ship.business_id
              )
              AND NOT EXISTS (
                  SELECT 1 FROM shipments late_ship
                  WHERE late_ship.purchase_id = first_ship.purchase_id
                    AND late_ship.business_id <> first_ship.business_id
                    AND late_ship.receipt_date > late_ship.commit_date
              )
              AND businesses.country_id = countries.country_id
              AND country_name = 'FOCUS'
            GROUP BY business_name
            ORDER BY waiting DESC, business_name ASC
            LIMIT 100
        """
        assert _execute_exact(
            connection, query, "tqex-hybrid", "cpu"
        ) == [("Business A", 2)]
    finally:
        connection.close()


def test_q21_sf1_matches_duckdb_cpu():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q21 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_exact(connection, _q21(), "tqex-hybrid", "cpu")
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q21_sf1_matches_duckdb_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q21 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_exact(connection, _q21(), mode, "cuda:0")
    finally:
        connection.close()
