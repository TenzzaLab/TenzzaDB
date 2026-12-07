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
            pytest.skip(f"required Q15 plan fixture is missing: {required}")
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


def _canonical_q15():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[14].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE partners (
            partner_key BIGINT,
            display_name VARCHAR,
            location_text VARCHAR,
            contact_text VARCHAR
        );
        CREATE TABLE movements (
            partner_ref BIGINT,
            gross_amount DECIMAL(13,3),
            rebate DECIMAL(6,4),
            moved_on DATE
        );

        INSERT INTO partners VALUES
            (7, 'amber', 'east', '700'),
            (3, 'blue', 'west', '300'),
            (9, 'gray', 'north', '900');
        INSERT INTO movements VALUES
            (7, 100.000, 0.1000, DATE '2024-02-02'),
            (3, 90.000, 0.0000, DATE '2024-02-03'),
            (9, 12.500, 0.2000, DATE '2024-05-01');
        """
    )


def _synthetic_query():
    return """
        WITH proceeds AS (
            SELECT partner_ref AS partner_no,
                   sum(gross_amount * (1 - rebate)) AS total_proceeds
            FROM movements
            WHERE moved_on >= DATE '2024-02-01'
              AND moved_on < DATE '2024-04-17'
            GROUP BY partner_no
        )
        SELECT partner_key,
               display_name,
               location_text,
               contact_text,
               total_proceeds
        FROM partners, proceeds
        WHERE partner_key = partner_no
          AND total_proceeds = (
              SELECT max(total_proceeds)
              FROM proceeds
          )
        ORDER BY partner_key ASC
    """


def test_q15_accepts_arbitrary_schema_date_window_and_max_ties():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(connection, "synthetic_q15", _synthetic_query())
    finally:
        connection.close()
    _assert_supported(status)


def test_canonical_q15_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q15 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q15", _canonical_q15())
    finally:
        connection.close()
    _assert_supported(status)
