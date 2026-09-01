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
            pytest.skip(f"required Q8 fixture is missing: {required}")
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


def _canonical_q8():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[7].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE areas (area_key INTEGER, area_name VARCHAR);
        CREATE TABLE countries (
            country_key INTEGER,
            area_ref INTEGER,
            country_name VARCHAR
        );
        CREATE TABLE buyers (buyer_key BIGINT, country_ref INTEGER);
        CREATE TABLE purchases (
            purchase_key BIGINT,
            buyer_ref BIGINT,
            purchase_date DATE
        );
        CREATE TABLE vendors (vendor_key BIGINT, country_ref INTEGER);
        CREATE TABLE items (item_key BIGINT, item_type VARCHAR);
        CREATE TABLE facts (
            purchase_ref BIGINT,
            item_ref BIGINT,
            vendor_ref BIGINT,
            extended_price DECIMAL(15,2),
            discount DECIMAL(15,2)
        );
        INSERT INTO areas VALUES (1, 'FOCUS'), (2, 'OTHER');
        INSERT INTO countries VALUES
            (100, 1, 'CUSTOMERLAND'),
            (200, 2, 'TARGETLAND'),
            (300, 2, 'OTHERLAND');
        INSERT INTO buyers VALUES (1, 100);
        INSERT INTO purchases VALUES
            (10, 1, DATE '2021-01-01'),
            (20, 1, DATE '2022-01-01');
        INSERT INTO vendors VALUES (501, 200), (502, 300);
        INSERT INTO items VALUES (1000, 'TARGET TYPE'), (2000, 'OTHER TYPE');
        INSERT INTO facts VALUES
            (10, 1000, 501, 100.00, 0.10),
            (20, 1000, 502, 200.00, 0.25),
            (20, 2000, 501, 999.00, 0.00);
        """
    )


def _synthetic_q8():
    return """
        SELECT purchase_year,
               sum(CASE WHEN supplier_country = 'TARGETLAND'
                        THEN volume ELSE 0 END) / sum(volume) AS market_share
        FROM (
            SELECT extract(year FROM purchase_date) AS purchase_year,
                   extended_price * (1.00 - discount) AS volume,
                   supplier_side.country_name AS supplier_country
            FROM items, vendors, facts, purchases, buyers,
                 countries customer_side, countries supplier_side, areas
            WHERE item_key = item_ref
              AND vendor_key = vendor_ref
              AND purchase_key = purchase_ref
              AND buyer_key = buyer_ref
              AND buyers.country_ref = customer_side.country_key
              AND customer_side.area_ref = area_key
              AND area_name = 'FOCUS'
              AND vendors.country_ref = supplier_side.country_key
              AND purchase_date >= DATE '2021-01-01'
              AND purchase_date < DATE '2023-01-01'
              AND item_type = 'TARGET TYPE'
        ) market_rows
        GROUP BY purchase_year
        ORDER BY purchase_year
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


def test_q8_synthetic_case_double_sum_and_ratio():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute(connection, _synthetic_q8(), "tqex-hybrid", "cpu")
    finally:
        connection.close()
    assert result == [(2021, 1.0), (2022, 0.0)]


def test_q8_sf1_matches_duckdb_with_zero_fallback_cpu():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q8 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        result = _execute(connection, _canonical_q8(), "tqex-hybrid", "cpu")
    finally:
        connection.close()
    assert len(result) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q8_sf1_matches_duckdb_with_zero_fallback_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q8 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute(connection, _canonical_q8(), mode, "cuda:0")
    finally:
        connection.close()
