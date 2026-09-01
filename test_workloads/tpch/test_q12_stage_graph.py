import os
import sys
import tempfile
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
NATIVE_PLAN_SOURCE = PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
PHYSICAL_SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "physical_tqex_execution.cpp"
)

EXPECTED_SCHEMA = [
    ("l_shipmode", "VARCHAR"),
    ("high_line_count", "HUGEINT"),
    ("low_line_count", "HUGEINT"),
]
EXPECTED_SF1_ROWS = [("MAIL", 6202, 9324), ("SHIP", 6200, 9262)]
EXPECTED_SYNTHETIC_ROWS = [("MAIL", 1, 1), ("SHIP", 1, 0)]


def _require_runtime(*, sf1=False):
    required = [TQEX_EXTENSION, LIBTORCH_LIBRARY, TPCH_EXTENSION_PATH]
    if sf1:
        required.append(SF1_DATABASE)
    for path in required:
        if not Path(path).is_file():
            pytest.skip(f"required Q12 fixture is missing: {path}")


def _connect(database=":memory:", *, read_only=False, sf1=False):
    _require_runtime(sf1=sf1)
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_LIBRARY)
    temp_directory = Path(tempfile.gettempdir()) / "tqex-q12-duckdb-tmp"
    temp_directory.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(
        str(database),
        read_only=read_only,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "6GB",
            "temp_directory": str(temp_directory),
        },
    )
    extension = str(TQEX_EXTENSION).replace("'", "''")
    connection.execute(f"LOAD '{extension}'")
    return connection


def _status(connection):
    row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
    return dict(zip([item[0] for item in connection.description], row))


def _canonical_q12():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[11].sql.rstrip().rstrip(";")


def _describe(connection, sql):
    return [
        (row[0], row[1])
        for row in connection.execute(f"DESCRIBE ({sql})").fetchall()
    ]


def _oracle_and_native(connection, sql, mode, device):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    oracle_schema = _describe(connection, sql)
    oracle_rows = connection.execute(sql).fetchall()
    oracle_runtime_schema = [
        (item[0], str(item[1])) for item in connection.description
    ]

    connection.execute(f"SET tqex_execution_mode='{mode}'")
    connection.execute(f"SET tqex_device='{device}'")
    connection.execute("SET tqex_required=true")
    native_rows = connection.execute(sql).fetchall()
    native_runtime_schema = [
        (item[0], str(item[1])) for item in connection.description
    ]
    return (
        oracle_schema,
        oracle_runtime_schema,
        oracle_rows,
        native_runtime_schema,
        native_rows,
        _status(connection),
    )


def _assert_native_result(connection, sql, mode, device, expected_rows):
    (
        oracle_schema,
        oracle_runtime_schema,
        oracle_rows,
        native_runtime_schema,
        native_rows,
        status,
    ) = _oracle_and_native(connection, sql, mode, device)
    assert oracle_schema == EXPECTED_SCHEMA
    assert native_runtime_schema == oracle_runtime_schema
    assert oracle_rows == expected_rows
    assert native_rows == expected_rows
    assert status["requested_mode"] == mode
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert status["native_query_executions"] >= 1


def _create_synthetic_tables(connection):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    connection.execute(
        "CREATE TABLE q12_orders("
        "o_orderkey BIGINT, o_orderpriority VARCHAR)"
    )
    connection.execute(
        "INSERT INTO q12_orders VALUES "
        "(1, '1-URGENT'), (2, '3-MEDIUM'), (3, '2-HIGH'), (4, NULL)"
    )
    connection.execute(
        "CREATE TABLE q12_lineitem("
        "l_orderkey BIGINT, l_shipmode VARCHAR, l_commitdate DATE, "
        "l_receiptdate DATE, l_shipdate DATE)"
    )
    connection.execute(
        "INSERT INTO q12_lineitem VALUES "
        # Qualifying MAIL high.
        "(1, 'MAIL', DATE '1994-06-02', DATE '1994-06-03', DATE '1994-06-01'), "
        # Exact duplicate RAIL lineitems prove excluded modes do not leak through the join.
        "(1, 'RAIL', DATE '1994-06-02', DATE '1994-06-03', DATE '1994-06-01'), "
        "(1, 'RAIL', DATE '1994-06-02', DATE '1994-06-03', DATE '1994-06-01'), "
        # Strict date inequalities reject equality.
        "(1, 'MAIL', DATE '1994-06-03', DATE '1994-06-03', DATE '1994-06-01'), "
        "(1, 'SHIP', DATE '1994-06-02', DATE '1994-06-03', DATE '1994-06-02'), "
        # Lower receipt boundary is inclusive and contributes MAIL low.
        "(2, 'MAIL', DATE '1993-12-31', DATE '1994-01-01', DATE '1993-12-30'), "
        # Upper receipt boundary and the row below the lower boundary are excluded.
        "(2, 'MAIL', DATE '1994-12-31', DATE '1995-01-01', DATE '1994-12-30'), "
        "(2, 'SHIP', DATE '1993-12-30', DATE '1993-12-31', DATE '1993-12-29'), "
        # Qualifying SHIP high.
        "(3, 'SHIP', DATE '1994-07-02', DATE '1994-07-03', DATE '1994-07-01'), "
        # NULL priority makes both CASE predicates UNKNOWN, contributing 0/0.
        "(4, 'SHIP', DATE '1994-08-02', DATE '1994-08-03', DATE '1994-08-01')"
    )


def _synthetic_q12():
    return """
        SELECT
            l_shipmode,
            sum(CASE WHEN o_orderpriority = '1-URGENT'
                    OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END)
                AS high_line_count,
            sum(CASE WHEN o_orderpriority <> '1-URGENT'
                    AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END)
                AS low_line_count
        FROM q12_orders, q12_lineitem
        WHERE o_orderkey = l_orderkey
          AND l_shipmode IN ('MAIL', 'SHIP')
          AND l_commitdate < l_receiptdate
          AND l_shipdate < l_commitdate
          AND l_receiptdate >= DATE '1994-01-01'
          AND l_receiptdate < DATE '1995-01-01'
        GROUP BY l_shipmode
        ORDER BY l_shipmode
    """.strip()


def test_canonical_q12_sf1_matches_exact_childless_native_cpu():
    connection = _connect(SF1_DATABASE, read_only=True, sf1=True)
    try:
        _assert_native_result(
            connection,
            _canonical_q12(),
            "tqex-hybrid",
            "cpu",
            EXPECTED_SF1_ROWS,
        )
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_canonical_q12_sf1_matches_exact_childless_native_cuda(mode):
    connection = _connect(SF1_DATABASE, read_only=True, sf1=True)
    try:
        _assert_native_result(
            connection, _canonical_q12(), mode, "cuda:0", EXPECTED_SF1_ROWS
        )
    finally:
        connection.close()


def test_synthetic_q12_covers_join_multiplicity_dates_modes_and_null_priority():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        _assert_native_result(
            connection,
            _synthetic_q12(),
            "tqex-hybrid",
            "cpu",
            EXPECTED_SYNTHETIC_ROWS,
        )
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("mutation", "case_name"),
    [
        ("DELETE FROM q12_lineitem", "empty_build_scan"),
        (
            "UPDATE q12_lineitem SET l_shipmode='RAIL'",
            "selection_removes_entire_build",
        ),
        ("DELETE FROM q12_orders", "join_produces_zero_groups"),
    ],
)
def test_synthetic_q12_empty_runtime_boundaries_return_zero_rows(
    mutation, case_name
):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute(
            f"PREPARE {case_name} AS " + _synthetic_q12()
        )
        prepared = _status(connection)
        assert prepared["support_code"] == "SUPPORTED"
        assert prepared["native_physical_children"] == 0

        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        connection.execute(mutation)

        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        before_execute = _status(connection)
        rows = connection.execute(f"EXECUTE {case_name}").fetchall()
        status = _status(connection)
        assert rows == []
        assert status["native_query_executions"] == (
            before_execute["native_query_executions"] + 1
        )
        assert status["cpu_fallback_executions"] == 0
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("mutator", "expected_rows"),
    [
        (
            lambda sql: sql.replace("'MAIL', 'SHIP'", "'MAIL', 'RAIL'", 1),
            [("MAIL", 1, 1), ("RAIL", 2, 0)],
        ),
        (
            lambda sql: sql.replace("'2-HIGH'", "'3-MEDIUM'"),
            [("MAIL", 2, 0), ("SHIP", 0, 1)],
        ),
        (
            lambda sql: sql.replace(
                "DATE '1994-01-01'", "DATE '1994-06-01'", 1
            ),
            [("MAIL", 1, 0), ("SHIP", 1, 0)],
        ),
    ],
    ids=["shipmode_literals", "priority_literals", "date_window"],
)
def test_synthetic_q12_bound_literal_variants_remain_generic_native(
    mutator, expected_rows
):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        canonical = _synthetic_q12()
        altered = mutator(canonical)
        assert altered != canonical
        _assert_native_result(
            connection,
            altered,
            "tqex-hybrid",
            "cpu",
            expected_rows,
        )
    finally:
        connection.close()


def _cast_output(sql):
    return (
        "SELECT l_shipmode, CAST(high_line_count AS DOUBLE) AS high_line_count, "
        "low_line_count FROM (" + sql + ") AS altered_q12"
    )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace("o_orderkey = l_orderkey", "o_orderkey <> l_orderkey", 1),
        lambda sql: sql.replace(
            "\n    AND l_shipdate < l_commitdate", "", 1
        ),
        lambda sql: sql.replace(
            "l_commitdate < l_receiptdate",
            "l_commitdate > l_receiptdate",
            1,
        ),
        lambda sql: sql.replace(
            "\n            OR o_orderpriority",
            "\n            AND o_orderpriority",
            1,
        ),
        lambda sql: sql.replace(
            "GROUP BY\n    l_shipmode",
            "GROUP BY\n    l_shipmode, o_orderpriority",
            1,
        ),
        lambda sql: sql.replace(
            "ORDER BY\n    l_shipmode", "ORDER BY\n    high_line_count", 1
        ),
        _cast_output,
        lambda sql: sql.replace(
            "sum(\n        CASE WHEN",
            "sum(DISTINCT\n        CASE WHEN",
            1,
        ),
        lambda sql: sql.replace(
            "END) AS high_line_count",
            "END) FILTER (WHERE l_shipmode = 'MAIL') AS high_line_count",
            1,
        ),
    ],
    ids=[
        "join_predicate",
        "date_predicate_removed",
        "date_predicate_direction",
        "case_boolean_shape",
        "group_keys",
        "order_key",
        "output_cast",
        "distinct_aggregate",
        "filtered_aggregate",
    ],
)
def test_canonical_q12_near_miss_semantics_fail_closed(mutator):
    canonical = _canonical_q12()
    altered = mutator(canonical)
    assert altered != canonical
    connection = _connect(SF1_DATABASE, read_only=True, sf1=True)
    try:
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.Error):
            connection.execute("PREPARE altered_q12 AS " + altered)
        status = _status(connection)
        assert status["support_code"] != "SUPPORTED"
        assert status["selected_engine"] == "none"
        assert status["cpu_fallback_executions"] == 0
    finally:
        connection.close()


def test_q12_stage_graph_has_no_query_identity_or_sql_text_markers():
    production = NATIVE_PLAN_SOURCE.read_text(
        encoding="utf-8"
    ) + PHYSICAL_SOURCE.read_text(encoding="utf-8")
    for forbidden in (
        "LowerTpchQ12",
        "IsTpchQ12",
        "o_orderpriority",
        "l_shipmode",
        "1-URGENT",
        "2-HIGH",
    ):
        assert forbidden not in production


def test_q12_stage_graph_uses_bounded_group_key_and_actual_state_ledgers():
    physical = PHYSICAL_SOURCE.read_text(encoding="utf-8")
    stage = physical.split("SourceResultType ExecuteNativeStageGraph", 1)[1].split(
        "} // namespace", 1
    )[0]
    for required in (
        "CreatePersistentHashJoinBounded",
        "PersistentHashJoinCurrentPayloadBytes",
        "CreateGroupKeyBounded",
        "GroupKeyCurrentPayloadBytes",
        "GroupKeyPeakPayloadBytes",
        "NativeStageEvaluateWorkspaceUpper",
    ):
        assert required in stage
    assert "CreateGroupKey(" not in stage

    backend = (
        PROJECT_ROOT
        / "duckdb_extension"
        / "src"
        / "tqex"
        / "native_aggregate_backend.cpp"
    ).read_text(encoding="utf-8")
    assert "requirements.persistent_hash_join &&" in backend
    assert '"tqex_group_key_state_create_bounded"' in backend
    assert '"tqex_group_key_state_current_payload_bytes"' in backend
    assert '"tqex_group_key_state_peak_payload_bytes"' in backend
