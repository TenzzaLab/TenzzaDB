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
            pytest.skip(f"required Q22 plan fixture is missing: {required}")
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


def _canonical_q22():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[21].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE profiles (
            profile_id BIGINT,
            credit DECIMAL(12,3),
            contact VARCHAR
        );
        CREATE TABLE activities (activity_id BIGINT, owner_ref BIGINT);

        INSERT INTO profiles VALUES
            (1, 12.345, '42-alpha'),
            (2, 23.456, '77-beta'),
            (3, -1.000, '88-gamma'),
            (4, 99.125, '99-other'),
            (5, 30.001, '42-zeta');
        INSERT INTO activities VALUES (101, 2), (102, 4);
        """
    )


def _synthetic_query():
    return """
        SELECT prefix_code,
               count(*) AS profile_count,
               sum(credit) AS total_credit
        FROM (
            SELECT substring(contact FROM 1 FOR 2) AS prefix_code,
                   credit
            FROM profiles
            WHERE substring(contact FROM 1 FOR 2) IN ('42', '77', '88')
              AND credit > (
                  SELECT avg(credit)
                  FROM profiles
                  WHERE credit > 0.000
                    AND substring(contact FROM 1 FOR 2)
                        IN ('42', '77', '88')
              )
              AND NOT EXISTS (
                  SELECT *
                  FROM activities
                  WHERE owner_ref = profile_id
              )
        ) eligible
        GROUP BY prefix_code
        ORDER BY prefix_code ASC
    """


def test_q22_accepts_arbitrary_schema_codes_and_decimal_scale():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(connection, "synthetic_q22", _synthetic_query())
    finally:
        connection.close()
    _assert_supported(status)


def test_canonical_q22_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q22 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q22", _canonical_q22())
    finally:
        connection.close()
    _assert_supported(status)
