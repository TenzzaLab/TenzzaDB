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


def _require_runtime():
    for required in (TQEX_EXTENSION, LIBTORCH_LIBRARY, TPCH_EXTENSION_PATH):
        if not Path(required).is_file():
            pytest.skip(f"required Q12 plan fixture is missing: {required}")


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


def _prepare_required(connection, name, query):
    connection.execute("SET tqex_execution_mode='tqex-hybrid'")
    connection.execute("SET tqex_device='cpu'")
    connection.execute("SET tqex_required=true")
    connection.execute(f"PREPARE {name} AS {query.rstrip().rstrip(';')}")
    return _status(connection)


def _canonical_q12():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[11].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE alpha (a_key BIGINT, a_priority VARCHAR);
        CREATE TABLE beta (
            b_key BIGINT,
            b_mode VARCHAR,
            b_commit DATE,
            b_receipt DATE,
            b_ship DATE
        );
        INSERT INTO alpha
        SELECT i, CASE WHEN i % 3 = 0 THEN 'RED' ELSE 'BLUE' END
        FROM range(-1000, 1001) t(i);
        INSERT INTO beta VALUES
            (1, 'RAIL', DATE '2021-01-02', DATE '2021-01-03', DATE '2021-01-01'),
            (2, 'ROAD', DATE '2021-02-02', DATE '2021-02-03', DATE '2021-02-01'),
            (3, 'AIR',  DATE '2021-03-02', DATE '2021-03-03', DATE '2021-03-01'),
            (-1000, 'RAIL', DATE '2020-01-02', DATE '2020-01-03', DATE '2020-01-01'),
            (1000, 'ROAD', DATE '2023-01-02', DATE '2023-01-03', DATE '2023-01-01');
        """
    )


def _synthetic_query(
    priority_a="RED",
    priority_b="BLUE",
    mode_a="RAIL",
    mode_b="ROAD",
    receipt_lower="2021-01-01",
    receipt_upper="2022-01-01",
    permute_public_outputs=False,
):
    high = f"""sum(CASE WHEN a_priority = '{priority_a}' OR a_priority = '{priority_b}'
                        THEN 1 ELSE 0 END) AS high_count"""
    low = f"""sum(CASE WHEN a_priority <> '{priority_a}' AND a_priority <> '{priority_b}'
                        THEN 1 ELSE 0 END) AS low_count"""
    public_outputs = (
        f"{high}, b_mode, {low}"
        if permute_public_outputs
        else f"b_mode, {high}, {low}"
    )
    return f"""
        SELECT {public_outputs}
        FROM alpha, beta
        WHERE a_key = b_key
          AND b_mode IN ('{mode_a}', '{mode_b}')
          AND b_commit < b_receipt
          AND b_ship < b_commit
          AND b_receipt >= DATE '{receipt_lower}'
          AND b_receipt < DATE '{receipt_upper}'
        GROUP BY b_mode
        ORDER BY b_mode
    """


def _assert_supported(status):
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert "stage graph" in status["support_message"].lower()


def _assert_direct_reaches_tqex_physical(connection, query):
    connection.execute("SET tqex_execution_mode='tqex-hybrid'")
    connection.execute("SET tqex_device='cpu'")
    connection.execute("SET tqex_required=true")
    rows = connection.execute(query).fetchall()
    status = _status(connection)
    _assert_supported(status)
    assert status["physical_handoffs"] >= 1
    assert status["native_query_plans"] >= 1
    assert status["native_query_executions"] >= 1
    return rows


def test_canonical_q12_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q12 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q12", _canonical_q12())
    finally:
        connection.close()
    _assert_supported(status)


def test_canonical_q12_direct_sql_reaches_tqex_physical_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q12 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        rows = _assert_direct_reaches_tqex_physical(
            connection, _canonical_q12()
        )
    finally:
        connection.close()
    assert rows == [("MAIL", 6202, 9324), ("SHIP", 6200, 9262)]


def test_q12_direct_sql_accepts_a_legal_public_output_permutation():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        rows = _assert_direct_reaches_tqex_physical(
            connection,
            _synthetic_query(permute_public_outputs=True),
        )
    finally:
        connection.close()
    assert rows == [(1, "RAIL", 0), (1, "ROAD", 0)]


@pytest.mark.parametrize(
    "receipt_lower,receipt_upper",
    [("2020-06-01", "2021-06-01"), ("2021-02-01", "2022-07-01")],
)
def test_q12_shape_accepts_arbitrary_bound_date_windows(
    receipt_lower, receipt_upper
):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(
            connection,
            "synthetic_q12_dates",
            _synthetic_query(
                receipt_lower=receipt_lower, receipt_upper=receipt_upper
            ),
        )
    finally:
        connection.close()
    _assert_supported(status)


def test_q12_prepared_program_lifetime_survives_repeated_close():
    for iteration in range(20):
        connection = _connect()
        try:
            _create_synthetic_tables(connection)
            status = _prepare_required(
                connection, f"synthetic_q12_{iteration}", _synthetic_query()
            )
            _assert_supported(status)
            if iteration % 2 == 0:
                connection.execute(f"DEALLOCATE synthetic_q12_{iteration}")
        finally:
            connection.close()


@pytest.mark.parametrize(
    "priority_a,priority_b,mode_a,mode_b",
    [
        ("RED", "BLUE", "RAIL", "ROAD"),
        ("P0", "P9", "CANAL", "TRUCK"),
    ],
)
def test_q12_shape_accepts_synthetic_schema_and_arbitrary_bound_literals(
    priority_a, priority_b, mode_a, mode_b
):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(
            connection,
            "synthetic_q12",
            _synthetic_query(priority_a, priority_b, mode_a, mode_b),
        )
    finally:
        connection.close()
    _assert_supported(status)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace("a_priority <> 'RED' AND a_priority <> 'BLUE'", "a_priority <> 'RED' OR a_priority <> 'BLUE'"),
        lambda sql: sql.replace("a_priority <> 'BLUE'", "a_priority <> 'GREEN'"),
        lambda sql: sql.replace("a_key = b_key", "a_key < b_key"),
        lambda sql: sql.replace("AND b_ship < b_commit", ""),
        lambda sql: sql.replace("b_mode IN ('RAIL', 'ROAD')", "b_mode IN ('RAIL', 'ROAD', 'AIR')"),
        lambda sql: sql.replace("ORDER BY b_mode", "ORDER BY b_mode DESC"),
        lambda sql: sql.replace("a_priority = 'RED'", "CAST(a_priority AS BLOB) = CAST('RED' AS BLOB)", 1),
        lambda sql: sql.replace("SELECT b_mode,", "SELECT b_mode, b_mode,", 1),
    ],
    ids=[
        "low_or",
        "low_literal_mismatch",
        "non_equality_join",
        "missing_date_edge",
        "three_modes",
        "descending_order",
        "priority_cast",
        "duplicate_public_output",
    ],
)
def test_q12_structural_near_misses_fail_closed(mutator):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "PREPARE altered_q12 AS " + mutator(_synthetic_query()).strip()
            )
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] != "SUPPORTED"
    assert status["selected_engine"] == "none"
    assert status["cpu_fallback_executions"] == 0


def test_q12_lowering_source_has_no_canonical_names_or_literals():
    source = (
        PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
    ).read_text(encoding="utf-8")
    marker = source.split("struct StageGroupedJoinShape", 1)[1].split(
        "struct GroupedFullOrderScanShape", 1
    )[0]
    for forbidden in (
        "lineitem",
        "orders",
        "l_shipmode",
        "o_orderpriority",
        "MAIL",
        "SHIP",
        "1-URGENT",
        "2-HIGH",
        "1994-01-01",
        "1995-01-01",
    ):
        assert f'"{forbidden}"' not in marker
