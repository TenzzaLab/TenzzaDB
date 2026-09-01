import os
import sys
from pathlib import Path

import duckdb
import pytest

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
            pytest.skip(f"required Q5 fixture is missing: {required}")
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
    assert "stage graph" in status["support_message"].lower()


def _canonical_q5():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[4].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE continents (continent_key INTEGER, continent_label VARCHAR);
        CREATE TABLE countries (
            country_key INTEGER,
            continent_ref INTEGER,
            country_label VARCHAR
        );
        CREATE TABLE buyers (buyer_key BIGINT, country_ref INTEGER);
        CREATE TABLE purchases (
            purchase_key BIGINT,
            buyer_ref BIGINT,
            purchase_date DATE
        );
        CREATE TABLE vendors (vendor_key BIGINT, country_ref INTEGER);
        CREATE TABLE facts (
            purchase_ref BIGINT,
            vendor_ref BIGINT,
            amount DECIMAL(15,2),
            rebate DECIMAL(15,2)
        );
        INSERT INTO continents VALUES (1, 'FOCUS'), (2, 'OTHER');
        INSERT INTO countries VALUES
            (10, 1, 'A'), (20, 1, 'B'), (30, 2, 'C');
        INSERT INTO buyers VALUES (1, 10), (2, 20), (3, 30);
        INSERT INTO purchases VALUES
            (101, 1, DATE '2021-03-01'),
            (102, 2, DATE '2021-04-01'),
            (103, 3, DATE '2021-05-01'),
            (104, 1, DATE '2023-01-01');
        INSERT INTO vendors VALUES
            (501, 10), (502, 20), (503, 30), (504, 20);
        INSERT INTO facts VALUES
            (101, 501, 100.00, 0.10),
            (101, 504, 999.00, 0.00),
            (102, 502, 200.00, 0.25),
            (103, 503, 300.00, 0.00),
            (104, 501, 400.00, 0.00);
        """
    )


def _synthetic_query():
    return """
        SELECT country_label,
               sum(amount * (1.00 - rebate)) AS revenue
        FROM buyers, purchases, facts, vendors, countries, continents
        WHERE buyer_key = buyer_ref
          AND purchase_ref = purchase_key
          AND vendor_ref = vendor_key
          AND buyers.country_ref = vendors.country_ref
          AND vendors.country_ref = country_key
          AND continent_ref = continent_key
          AND continent_label = 'FOCUS'
          AND purchase_date >= DATE '2021-01-01'
          AND purchase_date < DATE '2022-01-01'
        GROUP BY country_label
        ORDER BY revenue DESC
    """


def test_canonical_q5_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q5 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q5", _canonical_q5())
    finally:
        connection.close()
    _assert_supported(status)


def test_q5_accepts_arbitrary_schema_and_bound_literals():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(connection, "synthetic_q5", _synthetic_query())
    finally:
        connection.close()
    _assert_supported(status)


def test_q5_non_revenue_expression_fails_closed():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query().replace(
            "amount * (1.00 - rebate)", "amount + (1.00 - rebate)"
        )
        with pytest.raises(duckdb.Error):
            _prepare_required(connection, "rejected_q5", query)
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] != "SUPPORTED"
