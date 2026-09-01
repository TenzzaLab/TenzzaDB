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
            pytest.skip(f"required Q13 plan fixture is missing: {required}")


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


def _assert_supported(status):
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert "stage graph" in status["support_message"].lower()


def _canonical_q13():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[12].sql


def _create_synthetic_tables(connection, *, empty_events=False):
    connection.execute(
        """
        CREATE TABLE people (person_id BIGINT);
        CREATE TABLE events (
            event_id BIGINT,
            person_ref BIGINT,
            note VARCHAR
        );
        INSERT INTO people VALUES (1), (2), (3), (4), (5), (6);
        """
    )
    if not empty_events:
        connection.execute(
            """
            INSERT INTO events VALUES
                (11, 1, 'ordinary'),
                (12, 1, 'ordinary'),
                (13, 1, 'ordinary'),
                (21, 2, 'ordinary'),
                (22, 2, 'ordinary'),
                (23, 2, 'ordinary'),
                (31, 3, 'ordinary'),
                (32, 3, 'ordinary'),
                (41, 4, 'ordinary'),
                (42, 4, 'ordinary'),
                (51, 5, 'very blocked middle note'),
                (61, 6, NULL);
            """
        )


def _synthetic_query(
    *,
    pattern="%blocked%note%",
    public_outputs="event_count, count(*) AS people_distribution",
):
    return f"""
        SELECT {public_outputs}
        FROM (
            SELECT person_id, count(event_id)
            FROM people
            LEFT OUTER JOIN events
              ON person_id = person_ref
             AND note NOT LIKE '{pattern}'
            GROUP BY person_id
        ) AS per_person (person_id, event_count)
        GROUP BY event_count
        ORDER BY people_distribution DESC, event_count DESC
    """


def test_canonical_q13_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q13 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q13", _canonical_q13())
    finally:
        connection.close()
    _assert_supported(status)


@pytest.mark.parametrize("pattern", ["%blocked%note%", "%never%matches%"])
def test_q13_accepts_arbitrary_schema_and_ordered_like_literal(pattern):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(
            connection,
            "synthetic_q13",
            _synthetic_query(pattern=pattern),
        )
    finally:
        connection.close()
    _assert_supported(status)


def test_q13_accepts_public_output_permutation():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query(
            public_outputs="count(*) AS people_distribution, event_count"
        )
        described = connection.execute("DESCRIBE " + query).fetchall()
        status = _prepare_required(connection, "permuted_q13", query)
    finally:
        connection.close()
    _assert_supported(status)
    assert [row[1] for row in described] == ["BIGINT", "BIGINT"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace(
            "people_distribution DESC, event_count DESC",
            "people_distribution DESC, event_count ASC",
        ),
        lambda sql: sql.replace("count(event_id)", "count(*)", 1),
        lambda sql: sql.replace("LEFT OUTER JOIN", "INNER JOIN", 1),
        lambda sql: sql.replace("AND note NOT LIKE '%blocked%note%'", "", 1),
        lambda sql: sql.replace("note NOT LIKE", "note LIKE", 1),
        lambda sql: sql.replace("count(*) AS people_distribution", "count(DISTINCT person_id) AS people_distribution", 1),
    ],
)
def test_q13_near_miss_shapes_fail_closed(mutator):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        with pytest.raises(duckdb.Error):
            _prepare_required(connection, "rejected_q13", mutator(_synthetic_query()))
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] != "SUPPORTED"
