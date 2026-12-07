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
            pytest.skip(f"required Q20 fixture is missing: {required}")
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
    connection.execute(f"LOAD '{TQEX_EXTENSION}'")
    return connection


def _status(connection):
    row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
    return dict(zip([item[0] for item in connection.description], row))


def _execute_with_oracle(connection, query, name, mode, device):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    expected = connection.execute(query).fetchall()
    connection.execute(f"SET tqex_execution_mode='{mode}'")
    connection.execute(f"SET tqex_device='{device}'")
    connection.execute("SET tqex_required=true")
    connection.execute(f"PREPARE {name} AS {query.rstrip().rstrip(';')}")
    prepared = _status(connection)
    actual = connection.execute(f"EXECUTE {name}").fetchall()
    final = _status(connection)
    assert prepared["selected_engine"] == "tqex"
    assert prepared["support_code"] == "SUPPORTED"
    assert prepared["native_physical_children"] == 0
    assert final["cpu_fallback_executions"] == 0
    assert actual == expected
    return actual


def _canonical_q20():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[19].sql


def _synthetic_q20():
    return """
        SELECT display_name, location_text
        FROM vendors, countries
        WHERE vendor_id IN (
            SELECT vendor_ref
            FROM inventory
            WHERE part_ref IN (
                SELECT item_id
                FROM items
                WHERE item_label LIKE 'cedar%'
            )
              AND available_units > (
                  SELECT 0.25 * sum(shipped_units)
                  FROM shipments
                  WHERE shipped_item = part_ref
                    AND shipped_vendor = vendor_ref
                    AND shipped_on >= DATE '2023-03-01'
                    AND shipped_on < DATE '2023-07-01'
              )
        )
          AND country_ref = country_id
          AND country_label = 'NORTH'
        ORDER BY display_name
    """


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE items(item_id BIGINT, item_label VARCHAR);
        CREATE TABLE inventory(
            part_ref BIGINT, vendor_ref BIGINT, available_units BIGINT
        );
        CREATE TABLE shipments(
            shipped_item BIGINT,
            shipped_vendor BIGINT,
            shipped_units DECIMAL(10,2),
            shipped_on DATE
        );
        CREATE TABLE vendors(
            vendor_id BIGINT,
            country_ref BIGINT,
            display_name VARCHAR,
            location_text VARCHAR
        );
        CREATE TABLE countries(country_id BIGINT, country_label VARCHAR);

        INSERT INTO items VALUES
            (10, 'cedar-one'), (11, 'cedar-two'), (12, 'oak');
        INSERT INTO inventory VALUES
            (10, 100, 20), (11, 101, 5), (10, 102, 8),
            (12, 103, 100), (11, 105, 10);
        INSERT INTO shipments VALUES
            (10, 100, 40.00, DATE '2023-04-01'),
            (11, 101, 24.00, DATE '2023-05-01'),
            (10, 102, 16.00, DATE '2023-06-01'),
            (11, 105, 20.00, DATE '2023-03-15'),
            (11, 105, 999.00, DATE '2024-01-01');
        INSERT INTO vendors VALUES
            (100, 1, 'beta', 'east'),
            (101, 1, 'gamma', 'west'),
            (102, 2, 'delta', 'south'),
            (103, 1, 'omega', 'north'),
            (105, 1, 'alpha', 'center');
        INSERT INTO countries VALUES (1, 'NORTH'), (2, 'SOUTH');

        -- Keep this fixture bounded while giving DuckDB realistic enough
        -- cardinalities to retain the canonical RIGHT_SEMI association.
        INSERT INTO items
            SELECT 1000 + i, 'other-' || i::VARCHAR FROM range(5000) t(i);
        INSERT INTO vendors
            SELECT 1000 + i, 2, 'dummy-' || i::VARCHAR, 'none'
            FROM range(1000) t(i);
        INSERT INTO countries
            SELECT 100 + i, 'OTHER-' || i::VARCHAR FROM range(24) t(i);
        INSERT INTO inventory
            SELECT 1000 + (i % 5000), 1000 + (i % 1000), 1
            FROM range(20000) t(i);
        """
    )


def test_q20_synthetic_composite_lookup_scaled_sum_and_full_order_cpu():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute_with_oracle(
            connection,
            _synthetic_q20(),
            "q20_synthetic",
            "tqex-hybrid",
            "cpu",
        )
    finally:
        connection.close()
    assert result == [("alpha", "center"), ("beta", "east")]


def test_q20_sf1_matches_duckdb_with_zero_fallback_cpu():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q20 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_with_oracle(
            connection, _canonical_q20(), "q20_sf1_cpu", "tqex-hybrid", "cpu"
        )
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q20_sf1_matches_duckdb_with_zero_fallback_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q20 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _execute_with_oracle(
            connection,
            _canonical_q20(),
            f"q20_sf1_{mode.replace('-', '_')}",
            mode,
            "cuda:0",
        )
    finally:
        connection.close()
