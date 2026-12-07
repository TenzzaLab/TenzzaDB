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
            pytest.skip(f"required Q4 plan fixture is missing: {required}")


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


def _canonical_q4():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[3].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE candidates (
            candidate_key BIGINT,
            candidate_priority VARCHAR,
            candidate_date DATE,
            candidate_extra BIGINT
        );
        CREATE TABLE events (
            event_key BIGINT,
            event_commit DATE,
            event_receipt DATE,
            event_extra BIGINT
        );
        INSERT INTO candidates VALUES
            (1, 'P3', DATE '2021-01-02', 11),
            (2, 'P1', DATE '2021-06-02', 12),
            (3, 'P2', DATE '2023-01-02', 13),
            (4, NULL, DATE '2021-03-02', 14);
        INSERT INTO events VALUES
            (1, DATE '2021-02-01', DATE '2021-02-02', 11),
            (1, DATE '2021-02-03', DATE '2021-02-04', 11),
            (2, DATE '2021-03-04', DATE '2021-03-03', 12),
            (3, DATE '2021-04-01', DATE '2021-04-02', 13),
            (4, DATE '2021-05-01', DATE '2021-05-02', 14);
        """
    )


def _synthetic_query(
    lower="2021-01-01", upper="2022-01-01", *, reverse_outputs=False
):
    public_outputs = (
        "count(*) AS candidate_count, candidate_priority"
        if reverse_outputs
        else "candidate_priority, count(*) AS candidate_count"
    )
    return f"""
        SELECT {public_outputs}
        FROM candidates
        WHERE candidate_date >= DATE '{lower}'
          AND candidate_date < DATE '{upper}'
          AND EXISTS (
              SELECT *
              FROM events
              WHERE event_key = candidate_key
                AND event_commit < event_receipt
          )
        GROUP BY candidate_priority
        ORDER BY candidate_priority
    """


def _assert_supported(status):
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert "stage graph" in status["support_message"].lower()


def test_canonical_q4_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q4 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q4", _canonical_q4())
    finally:
        connection.close()
    _assert_supported(status)


@pytest.mark.parametrize(
    "lower,upper",
    [("2020-06-01", "2021-06-01"), ("2021-02-01", "2024-07-01")],
)
def test_q4_shape_accepts_arbitrary_schema_and_bound_date_windows(
    lower, upper
):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(
            connection,
            "synthetic_q4",
            _synthetic_query(lower=lower, upper=upper),
        )
    finally:
        connection.close()
    _assert_supported(status)


def test_q4_accepts_reverse_public_projection_for_prepare_and_execution():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query(reverse_outputs=True)
        status = _prepare_required(connection, "reverse_q4", query)
        _assert_supported(status)
        prepared_rows = connection.execute("EXECUTE reverse_q4").fetchall()
        prepared_status = _status(connection)
        _assert_supported(prepared_status)

        direct_rows = connection.execute(query).fetchall()
        direct_status = _status(connection)
        _assert_supported(direct_status)
    finally:
        connection.close()
    assert prepared_rows == [(1, "P3"), (1, None)]
    assert direct_rows == prepared_rows


def test_q4_prepared_program_lifetime_survives_repeated_close():
    for iteration in range(20):
        connection = _connect()
        try:
            _create_synthetic_tables(connection)
            status = _prepare_required(
                connection, f"synthetic_q4_{iteration}", _synthetic_query()
            )
            _assert_supported(status)
            if iteration % 2 == 0:
                connection.execute(f"DEALLOCATE synthetic_q4_{iteration}")
        finally:
            connection.close()


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace(
            "SELECT candidate_priority, count(*) AS candidate_count",
            "SELECT candidate_priority, candidate_priority, count(*) AS candidate_count",
        ),
        lambda sql: sql.replace(
            "SELECT candidate_priority, count(*) AS candidate_count",
            "SELECT candidate_priority",
        ),
        lambda sql: sql.replace("count(*)", "count(candidate_priority)"),
        lambda sql: sql.replace("count(*)", "count(DISTINCT candidate_key)"),
        lambda sql: sql.replace("AND EXISTS", "AND NOT EXISTS"),
        lambda sql: sql.replace(
            "event_key = candidate_key", "event_key < candidate_key"
        ),
        lambda sql: sql.replace(
            "event_key = candidate_key",
            "CAST(event_key AS VARCHAR) = CAST(candidate_key AS VARCHAR)",
        ),
        lambda sql: sql.replace(
            "AND EXISTS (\n              SELECT *\n              FROM events\n              WHERE event_key = candidate_key\n                AND event_commit < event_receipt\n          )",
            "AND candidate_key IN (\n              SELECT event_key FROM events\n              WHERE event_commit < event_receipt\n          )",
        ),
        lambda sql: sql.replace(
            "AND event_commit < event_receipt",
            "AND event_commit < event_receipt AND event_extra = candidate_key",
        ),
        lambda sql: sql.replace(
            "AND event_commit < event_receipt",
            "AND event_commit < event_receipt AND event_extra = candidate_extra",
        ),
        lambda sql: sql.replace(
            "GROUP BY candidate_priority",
            "GROUP BY candidate_priority, candidate_date",
        ),
        lambda sql: sql.replace(
            "SELECT candidate_priority,",
            "SELECT candidate_priority COLLATE NOCASE AS candidate_priority,",
            1,
        ).replace(
            "GROUP BY candidate_priority",
            "GROUP BY candidate_priority COLLATE NOCASE",
        ),
        lambda sql: sql.replace(
            "ORDER BY candidate_priority", "ORDER BY candidate_priority DESC"
        ),
        lambda sql: sql.replace(
            "ORDER BY candidate_priority", "ORDER BY candidate_count"
        ),
    ],
    ids=[
        "duplicate_output",
        "missing_count_output",
        "count_value",
        "count_distinct",
        "not_exists",
        "non_equality",
        "cast_correlation",
        "non_delimiter_orientation",
        "duplicate_eliminated_wrong_key",
        "extra_correlation_key",
        "extra_group_key",
        "collated_group",
        "descending_group_order",
        "aggregate_order",
    ],
)
def test_q4_structural_near_misses_fail_closed(mutator):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "PREPARE altered_q4 AS " + mutator(_synthetic_query()).strip()
            )
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] != "SUPPORTED"
    assert status["selected_engine"] == "none"
    assert status["cpu_fallback_executions"] == 0


def test_q4_lowering_source_has_no_workload_identity_or_fixed_literals():
    source = (
        PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
    ).read_text(encoding="utf-8")
    marker = source.split("struct StageCorrelatedSemiShape", 1)[1].split(
        "struct GroupedFullOrderScanShape", 1
    )[0]
    for forbidden in (
        "orders",
        "lineitem",
        "o_orderkey",
        "o_orderpriority",
        "o_orderdate",
        "l_orderkey",
        "l_commitdate",
        "l_receiptdate",
        "1993-07-01",
        "1993-10-01",
        "Q4",
    ):
        assert f'"{forbidden}"' not in marker
    assert "STANDARD_VECTOR_SIZE" in marker
    assert "4096" not in marker
