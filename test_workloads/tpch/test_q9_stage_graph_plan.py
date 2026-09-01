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
            pytest.skip(f"required Q9 fixture is missing: {required}")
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


def _canonical_q9():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[8].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE items (item_key BIGINT, item_name VARCHAR);
        CREATE TABLE vendors (vendor_key BIGINT, country_ref INTEGER);
        CREATE TABLE facts (
            purchase_ref BIGINT,
            item_ref BIGINT,
            vendor_ref BIGINT,
            extended_price DECIMAL(15,2),
            discount DECIMAL(15,2),
            quantity DECIMAL(15,2)
        );
        CREATE TABLE costs (
            item_ref BIGINT,
            vendor_ref BIGINT,
            supply_cost DECIMAL(15,2)
        );
        CREATE TABLE purchases (purchase_key BIGINT, purchase_date DATE);
        CREATE TABLE countries (country_key INTEGER, country_name VARCHAR);

        INSERT INTO items VALUES (1, 'green item'), (2, 'blue item');
        INSERT INTO vendors VALUES (10, 100), (20, 200);
        INSERT INTO purchases VALUES
            (1000, DATE '2021-01-01'), (2000, DATE '2022-01-01');
        INSERT INTO countries VALUES (100, 'ALPHA'), (200, 'BETA');
        INSERT INTO costs VALUES
            (1, 10, 5.00), (1, 20, 7.00), (2, 20, 9.00);
        INSERT INTO facts VALUES
            (1000, 1, 10, 100.00, 0.10, 2.00),
            (2000, 1, 20, 200.00, 0.25, 3.00),
            (2000, 2, 20, 300.00, 0.00, 4.00);
        """
    )


def _synthetic_query():
    return """
        SELECT country_name,
               extract(year FROM purchase_date) AS purchase_year,
               sum(
                   extended_price * (1.00 - discount)
                   - supply_cost * quantity
               ) AS profit
        FROM items, vendors, facts, costs, purchases, countries
        WHERE vendor_key = facts.vendor_ref
          AND costs.vendor_ref = facts.vendor_ref
          AND costs.item_ref = facts.item_ref
          AND item_key = facts.item_ref
          AND purchase_key = purchase_ref
          AND country_ref = country_key
          AND item_name LIKE '%green%'
        GROUP BY country_name, extract(year FROM purchase_date)
        ORDER BY country_name ASC, purchase_year DESC
    """


def test_canonical_q9_prepares_mixed_component_order_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q9 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q9", _canonical_q9())
    finally:
        connection.close()
    _assert_supported(status)


def test_q9_synthetic_shape_and_near_miss_contract():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query()
        status = _prepare_required(connection, "synthetic_q9", query)
        with pytest.raises(duckdb.Error):
            _prepare_required(
                connection,
                "rejected_q9",
                query.replace("supply_cost * quantity", "supply_cost + quantity"),
            )
        rejected = _status(connection)
    finally:
        connection.close()
    _assert_supported(status)
    assert rejected["support_code"] != "SUPPORTED"
