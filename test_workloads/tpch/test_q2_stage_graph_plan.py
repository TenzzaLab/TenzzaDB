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
            pytest.skip(f"required Q2 plan fixture is missing: {required}")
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


def _prepare_required(connection, name, query):
    connection.execute("SET tqex_execution_mode='tqex-hybrid'")
    connection.execute("SET tqex_device='cpu'")
    connection.execute("SET tqex_required=true")
    connection.execute(f"PREPARE {name} AS {query.rstrip().rstrip(';')}")
    return _status(connection)


def _assert_supported(status):
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert "correlated min" in status["support_message"].lower()
    assert "row_top_n" in status["support_message"].lower()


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
    _assert_supported(status)
    return actual


def _canonical_q2():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[1].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE products (
            product_key BIGINT,
            product_size INTEGER,
            product_kind VARCHAR,
            manufacturer VARCHAR
        );
        CREATE TABLE vendors (
            vendor_key BIGINT,
            country_ref BIGINT,
            balance DECIMAL(15,2),
            vendor_label VARCHAR,
            location VARCHAR,
            telephone VARCHAR,
            note VARCHAR
        );
        CREATE TABLE offers (
            product_ref BIGINT,
            vendor_ref BIGINT,
            unit_cost DECIMAL(15,2)
        );
        CREATE TABLE countries (
            country_key BIGINT,
            area_ref BIGINT,
            country_label VARCHAR
        );
        CREATE TABLE areas (area_key BIGINT, area_label VARCHAR);
        INSERT INTO areas VALUES (1, 'FOCUS'), (2, 'OTHER');
        INSERT INTO countries VALUES
            (10, 1, 'Alpha'),
            (20, 2, 'Beta');
        INSERT INTO vendors VALUES
            (100, 10, 90.00, 'Vendor A', 'Addr A', 'Phone A', 'Note A'),
            (200, 10, 80.00, 'Vendor B', 'Addr B', 'Phone B', 'Note B'),
            (300, 20, 99.00, 'Vendor C', 'Addr C', 'Phone C', 'Note C');
        INSERT INTO products VALUES
            (1, 27, 'TEST ALLOY', 'Maker A'),
            (2, 27, 'OTHER ALLOY', 'Maker B'),
            (3, 12, 'TEST ALLOY', 'Maker C');
        INSERT INTO offers VALUES
            (1, 100, 5.00),
            (1, 200, 4.00),
            (2, 100, 3.00),
            (2, 200, 3.00),
            (3, 100, 1.00),
            (1, 300, 1.00);
        """
    )


def _synthetic_query():
    return """
        SELECT balance,
               vendor_label,
               country_label,
               product_key,
               manufacturer,
               location,
               telephone,
               note
        FROM products, vendors, offers, countries, areas
        WHERE product_key = product_ref
          AND vendor_key = vendor_ref
          AND product_size = 27
          AND product_kind LIKE '%ALLOY'
          AND country_ref = country_key
          AND area_ref = area_key
          AND area_label = 'FOCUS'
          AND unit_cost = (
              SELECT min(unit_cost)
              FROM offers, vendors, countries, areas
              WHERE product_key = product_ref
                AND vendor_key = vendor_ref
                AND country_ref = country_key
                AND area_ref = area_key
                AND area_label = 'FOCUS'
          )
        ORDER BY balance DESC,
                 country_label,
                 vendor_label,
                 product_key
        LIMIT 100
    """


def test_q2_accepts_arbitrary_schema_and_bound_literals():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        actual = _execute_exact(
            connection, _synthetic_query(), "tqex-hybrid", "cpu"
        )
    finally:
        connection.close()
    assert len(actual) == 3


def test_canonical_q2_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q2 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        actual = _execute_exact(
            connection, _canonical_q2(), "tqex-hybrid", "cpu"
        )
    finally:
        connection.close()
    assert len(actual) == 100


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q2_sf1_matches_duckdb_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q2 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_exact(connection, _canonical_q2(), mode, "cuda:0")
    finally:
        connection.close()


def test_q2_non_minimum_correlated_aggregate_fails_closed():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query().replace(
            "SELECT min(unit_cost)", "SELECT max(unit_cost)", 1
        )
        with pytest.raises(duckdb.Error):
            _prepare_required(connection, "rejected_q2", query)
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] != "SUPPORTED"
