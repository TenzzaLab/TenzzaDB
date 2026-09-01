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


def _require_runtime():
    for required in (TQEX_EXTENSION, LIBTORCH_LIBRARY, TPCH_EXTENSION_PATH):
        if not Path(required).is_file():
            pytest.skip(f"required Q19 execution fixture is missing: {required}")


def _connect(database=":memory:", *, read_only=False):
    _require_runtime()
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


def _canonical_q19():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[18].sql


def _assert_exact_native(connection, query, mode, device):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    oracle = connection.execute(query).fetchone()

    connection.execute(f"SET tqex_execution_mode='{mode}'")
    connection.execute(f"SET tqex_device='{device}'")
    connection.execute("SET tqex_required=true")
    native = connection.execute(query).fetchone()
    status = _status(connection)

    assert native == oracle
    assert status["requested_mode"] == mode
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert status["native_query_executions"] >= 1


def _create_synthetic_schema(connection):
    connection.execute(
        """
        CREATE TABLE part (
            p_partkey BIGINT,
            p_name VARCHAR,
            p_mfgr VARCHAR,
            p_brand VARCHAR,
            p_type VARCHAR,
            p_size INTEGER,
            p_container VARCHAR,
            p_retailprice DECIMAL(15,2),
            p_comment VARCHAR
        );
        CREATE TABLE lineitem (
            l_orderkey BIGINT,
            l_partkey BIGINT,
            l_suppkey BIGINT,
            l_linenumber BIGINT,
            l_quantity DECIMAL(15,2),
            l_extendedprice DECIMAL(15,2),
            l_discount DECIMAL(15,2),
            l_tax DECIMAL(15,2),
            l_returnflag VARCHAR,
            l_linestatus VARCHAR,
            l_shipdate DATE,
            l_commitdate DATE,
            l_receiptdate DATE,
            l_shipinstruct VARCHAR,
            l_shipmode VARCHAR,
            l_comment VARCHAR
        );
        """
    )


def _insert_synthetic_rows(connection):
    parts = [
        (1, "p1", "m", "Brand#12", "t", 5, "SM CASE", 1, ""),
        (1, "p1-duplicate", "m", "Brand#12", "t", 5, "SM CASE", 1, ""),
        (2, "p2", "m", "Brand#23", "t", 10, "MED BOX", 1, ""),
        (3, "p3", "m", "Brand#34", "t", 15, "LG PKG", 1, ""),
        (4, "bad-size", "m", "Brand#12", "t", 6, "SM BOX", 1, ""),
        (6, "null-brand", "m", None, "t", 5, "SM CASE", 1, ""),
        (7, "null-container", "m", "Brand#12", "t", 5, None, 1, ""),
        (10255, "stats-guard", "m", "Brand#99", "t", 99, "JUMBO JAR", 1, ""),
    ]
    connection.executemany(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", parts
    )
    lineitems = [
        (1, 1, 1, 1, 1, 100, 0.05, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR", ""),
        (2, 2, 1, 1, 10, 200, 0.10, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR REG", ""),
        (3, 3, 1, 1, 30, 300, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR", ""),
        (4, 4, 1, 1, 5, 400, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR", ""),
        (5, 1, 1, 1, 12, 500, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR", ""),
        (6, 2, 1, 1, 9, 600, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR", ""),
        (7, 3, 1, 1, 20, 700, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "SHIP", ""),
        (8, 3, 1, 1, 20, 800, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "TAKE BACK RETURN", "AIR", ""),
        (9, None, 1, 1, 1, 900, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR", ""),
        (10, 6, 1, 1, 1, 1000, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR", ""),
        (11, 7, 1, 1, 1, 1100, 0.00, 0, "N", "O", "1995-01-01", "1995-01-01", "1995-01-01", "DELIVER IN PERSON", "AIR", ""),
    ]
    connection.executemany(
        "INSERT INTO lineitem VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        lineitems,
    )
    connection.execute(
        """
        INSERT INTO lineitem
        SELECT 1000 + i, 10000 + i, 1, 1,
               CASE WHEN i = 0 THEN 100 ELSE 1 END::DECIMAL(15,2),
               1::DECIMAL(15,2), 0::DECIMAL(15,2), 0::DECIMAL(15,2),
               'N', 'O', DATE '1995-01-01', DATE '1995-01-01',
               DATE '1995-01-01', 'DELIVER IN PERSON', 'AIR', ''
        FROM range(256) AS filler(i)
        """
    )


def test_q19_synthetic_duplicates_nulls_and_all_branches_are_exact_on_cpu():
    connection = _connect()
    try:
        _create_synthetic_schema(connection)
        _insert_synthetic_rows(connection)
        _assert_exact_native(connection, _canonical_q19(), "tqex-hybrid", "cpu")
    finally:
        connection.close()


def test_q19_synthetic_no_match_returns_null_sum_on_cpu():
    connection = _connect()
    try:
        _create_synthetic_schema(connection)
        connection.execute(
            "INSERT INTO part VALUES (1, 'p', 'm', 'Brand#12', 't', 5, 'SM CASE', 1, '')"
        )
        connection.execute(
            "INSERT INTO part VALUES (10255, 'stats-guard', 'm', 'Brand#99', 't', 99, 'JUMBO JAR', 1, '')"
        )
        connection.execute(
            "INSERT INTO lineitem VALUES (1, 1, 1, 1, 100, 100, 0, 0, 'N', 'O', DATE '1995-01-01', DATE '1995-01-01', DATE '1995-01-01', 'DELIVER IN PERSON', 'AIR', '')"
        )
        connection.execute(
            """
            INSERT INTO lineitem
            SELECT 1000 + i, 10000 + i, 1, 1,
                   CASE WHEN i = 0 THEN 100 ELSE 1 END::DECIMAL(15,2),
                   1::DECIMAL(15,2), 0::DECIMAL(15,2), 0::DECIMAL(15,2),
                   'N', 'O', DATE '1995-01-01', DATE '1995-01-01',
                   DATE '1995-01-01', 'DELIVER IN PERSON', 'AIR', ''
            FROM range(256) AS filler(i)
            """
        )
        _assert_exact_native(connection, _canonical_q19(), "tqex-hybrid", "cpu")
    finally:
        connection.close()


def test_q19_sf1_matches_duckdb_oracle_in_required_native_cpu_mode():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q19 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _assert_exact_native(connection, _canonical_q19(), "tqex-hybrid", "cpu")
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q19_sf1_matches_duckdb_oracle_on_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q19 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        _assert_exact_native(connection, _canonical_q19(), mode, "cuda:0")
    finally:
        connection.close()
