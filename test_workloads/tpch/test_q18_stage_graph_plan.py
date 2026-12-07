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
            pytest.skip(f"required Q18 plan fixture is missing: {required}")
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


def _canonical_q18():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[17].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE principals (
            principal_id BIGINT,
            display_label VARCHAR
        );
        CREATE TABLE documents (
            document_id BIGINT,
            principal_ref BIGINT,
            created_on DATE,
            stated_value DECIMAL(15,2)
        );
        CREATE TABLE entries (
            document_ref BIGINT,
            units DECIMAL(12,2)
        );

        INSERT INTO principals VALUES (1, 'alpha'), (2, 'beta');
        INSERT INTO documents VALUES
            (101, 1, DATE '2024-01-03', 90.25),
            (102, 2, DATE '2024-01-02', 91.50);
        INSERT INTO entries VALUES
            (101, 7.50), (101, 8.25), (102, 1.00);
        """
    )


def _synthetic_query():
    return """
        SELECT
            display_label,
            principal_id,
            document_id,
            created_on,
            stated_value,
            sum(units)
        FROM principals, documents, entries
        WHERE document_id IN (
            SELECT document_ref
            FROM entries
            GROUP BY document_ref
            HAVING sum(units) > 12.34
        )
          AND principal_id = principal_ref
          AND document_id = entries.document_ref
        GROUP BY
            display_label,
            principal_id,
            document_id,
            created_on,
            stated_value
        ORDER BY stated_value DESC, created_on ASC
        LIMIT 37
    """


def test_q18_accepts_arbitrary_schema_and_bound_threshold():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(connection, "synthetic_q18", _synthetic_query())
    finally:
        connection.close()
    _assert_supported(status)


def test_canonical_q18_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q18 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q18", _canonical_q18())
    finally:
        connection.close()
    _assert_supported(status)
