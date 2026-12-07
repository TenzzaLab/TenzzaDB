import os
import sys
from pathlib import Path

import duckdb
import pytest
import torch

from test_workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH
from test_workloads.tpch.queries import load_tpch_queries


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SF1_DATABASE = PROJECT_ROOT / "test_workloads" / "tpch" / "tpch-sf1.duckdb"
TQEX_EXTENSION = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)
LIBTORCH_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
LIBTORCH_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME


def _connect(database=":memory:", *, read_only=False):
    for required in (TQEX_EXTENSION, LIBTORCH_LIBRARY, TPCH_EXTENSION_PATH):
        if not Path(required).is_file():
            pytest.skip(f"required Q7 fixture is missing: {required}")
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_LIBRARY)
    connection = duckdb.connect(
        str(database),
        read_only=read_only,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "6GB",
            "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
        },
    )
    extension = str(TQEX_EXTENSION).replace("'", "''")
    connection.execute(f"LOAD '{extension}'")
    return connection


def _status(connection):
    row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
    return dict(zip([item[0] for item in connection.description], row))


def _assert_supported(status):
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert "stage graph" in status["support_message"].lower()


def _canonical_q7():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[6].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE countries (country_key INTEGER, country_name VARCHAR);
        CREATE TABLE vendors (vendor_key BIGINT, country_ref INTEGER);
        CREATE TABLE buyers (buyer_key BIGINT, country_ref INTEGER);
        CREATE TABLE purchases (purchase_key BIGINT, buyer_ref BIGINT);
        CREATE TABLE facts (
            vendor_ref BIGINT,
            purchase_ref BIGINT,
            ship_date DATE,
            extended_price DECIMAL(15,2),
            discount DECIMAL(15,2)
        );
        INSERT INTO countries VALUES
            (1, 'ALPHA'), (2, 'BETA'), (3, 'OTHER');
        INSERT INTO vendors VALUES (10, 1), (20, 2);
        INSERT INTO buyers VALUES (100, 2), (200, 1);
        INSERT INTO purchases VALUES
            (1000, 100), (2000, 200), (3000, 100);
        INSERT INTO facts VALUES
            (10, 1000, DATE '2021-03-01', 100.00, 0.10),
            (20, 2000, DATE '2022-04-01', 200.00, 0.25),
            (10, 3000, DATE '2019-01-01', 300.00, 0.00);
        """
    )


def _synthetic_q7():
    return """
        SELECT supplier_country, customer_country, ship_year,
               sum(volume) AS revenue
        FROM (
            SELECT supplier_side.country_name AS supplier_country,
                   customer_side.country_name AS customer_country,
                   extract(year FROM ship_date) AS ship_year,
                   extended_price * (1.00 - discount) AS volume
            FROM vendors, facts, purchases, buyers,
                 countries supplier_side, countries customer_side
            WHERE vendor_key = vendor_ref
              AND purchase_key = purchase_ref
              AND buyer_key = buyer_ref
              AND vendors.country_ref = supplier_side.country_key
              AND buyers.country_ref = customer_side.country_key
              AND (
                    (supplier_side.country_name = 'ALPHA'
                     AND customer_side.country_name = 'BETA')
                 OR (supplier_side.country_name = 'BETA'
                     AND customer_side.country_name = 'ALPHA')
              )
              AND ship_date >= DATE '2021-01-01'
              AND ship_date < DATE '2023-01-01'
        ) shipping
        GROUP BY supplier_country, customer_country, ship_year
        ORDER BY supplier_country, customer_country, ship_year
    """


def _execute(connection, query, mode, device):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    expected = connection.execute(query).fetchall()
    connection.execute(f"SET tqex_execution_mode='{mode}'")
    connection.execute(f"SET tqex_device='{device}'")
    connection.execute("SET tqex_required=true")
    actual = connection.execute(query).fetchall()
    status = _status(connection)
    _assert_supported(status)
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert actual == expected
    return actual


def test_q7_synthetic_residual_or_year_and_composite_order():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute(connection, _synthetic_q7(), "tqex-hybrid", "cpu")
    finally:
        connection.close()
    assert [(row[0], row[1], row[2], str(row[3])) for row in result] == [
        ("ALPHA", "BETA", 2021, "90.0000"),
        ("BETA", "ALPHA", 2022, "150.0000"),
    ]


def test_q7_sf1_matches_duckdb_with_zero_fallback_cpu():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q7 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        result = _execute(connection, _canonical_q7(), "tqex-hybrid", "cpu")
    finally:
        connection.close()
    assert len(result) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q7_sf1_matches_duckdb_with_zero_fallback_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q7 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute(connection, _canonical_q7(), mode, "cuda:0")
    finally:
        connection.close()
