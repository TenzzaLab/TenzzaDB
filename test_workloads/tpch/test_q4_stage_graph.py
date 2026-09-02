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
BACKEND_SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "native_aggregate_backend.cpp"
)

EXPECTED_SCHEMA = [("o_orderpriority", "VARCHAR"), ("order_count", "BIGINT")]
EXPECTED_SF1_ROWS = [
    ("1-URGENT", 10594),
    ("2-HIGH", 10476),
    ("3-MEDIUM", 10410),
    ("4-NOT SPECIFIED", 10556),
    ("5-LOW", 10487),
]
EXPECTED_SYNTHETIC_ROWS = [
    ("", 1),
    ("1-URGENT", 2),
    ("common-prefix-00000001", 1),
    ("common-prefix-00000002", 1),
    ("dupline", 1),
    ("lower", 1),
    ("nul\x00value", 1),
    ("优先", 1),
    (None, 1),
]


def _require_runtime(*, sf1=False):
    required = [TQEX_EXTENSION, LIBTORCH_LIBRARY, TPCH_EXTENSION_PATH]
    if sf1:
        required.append(SF1_DATABASE)
    for path in required:
        if not Path(path).is_file():
            pytest.skip(f"required Q4 fixture is missing: {path}")


def _connect(database=":memory:", *, read_only=False, sf1=False):
    _require_runtime(sf1=sf1)
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_LIBRARY)
    temp_directory = Path(tempfile.gettempdir()) / "tqex-q4-duckdb-tmp"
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


def _canonical_q4():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[3].sql.rstrip().rstrip(";")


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


def _assert_native_result(
    connection, sql, mode, device, expected_schema, expected_rows
):
    (
        oracle_schema,
        oracle_runtime_schema,
        oracle_rows,
        native_runtime_schema,
        native_rows,
        status,
    ) = _oracle_and_native(connection, sql, mode, device)
    assert oracle_schema == expected_schema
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
        "CREATE TABLE candidate_orders("
        "order_id BIGINT, placed_on DATE, priority_label VARCHAR)"
    )
    connection.executemany(
        "INSERT INTO candidate_orders VALUES (?, ?, ?)",
        [
            (1, "1997-02-01", "1-URGENT"),
            # Duplicate build rows are distinct orders and both must count.
            (1, "1997-02-01", "1-URGENT"),
            (2, "1997-02-02", None),
            (3, "1997-02-03", ""),
            (4, "1997-02-04", "优先"),
            (5, "1997-02-05", "common-prefix-00000001"),
            (6, "1997-02-06", "common-prefix-00000002"),
            # Inclusive lower boundary.
            (7, "1997-01-01", "lower"),
            # Exclusive upper boundary and below-lower row.
            (8, "1997-04-01", "upper"),
            (9, "1996-12-31", "below"),
            (10, "1997-02-10", "nul\x00value"),
            (11, "1997-02-11", "nonqual"),
            (12, "1997-02-12", "nomatch"),
            (None, "1997-02-13", "nulljoin"),
            (14, "1997-02-14", "dupline"),
            (15, None, "nulldate"),
        ],
    )
    connection.execute(
        "CREATE TABLE qualifying_events("
        "parent_id BIGINT, promised_on DATE, received_on DATE)"
    )
    connection.executemany(
        "INSERT INTO qualifying_events VALUES (?, ?, ?)",
        [
            # Duplicate qualifying probe rows must still mark each build row once.
            (1, "1997-02-05", "1997-02-06"),
            (1, "1997-02-07", "1997-02-08"),
            (2, "1997-02-05", "1997-02-06"),
            (3, "1997-02-05", "1997-02-06"),
            (4, "1997-02-05", "1997-02-06"),
            (5, "1997-02-05", "1997-02-06"),
            (6, "1997-02-05", "1997-02-06"),
            (7, "1997-02-05", "1997-02-06"),
            (8, "1997-02-05", "1997-02-06"),
            (9, "1997-02-05", "1997-02-06"),
            (10, "1997-02-05", "1997-02-06"),
            # Equal and NULL dates do not satisfy the strict predicate.
            (11, "1997-02-05", "1997-02-05"),
            (11, None, "1997-02-06"),
            # SQL NULL join keys never match.
            (None, "1997-02-05", "1997-02-06"),
            (14, "1997-02-05", "1997-02-06"),
            (14, "1997-03-05", "1997-03-06"),
        ],
    )


def _synthetic_q4(lower="1997-01-01", upper="1997-04-01"):
    return f"""
        SELECT priority_label AS prio, count(*) AS order_count
        FROM candidate_orders
        WHERE placed_on >= DATE '{lower}'
          AND placed_on < DATE '{upper}'
          AND EXISTS (
              SELECT *
              FROM qualifying_events
              WHERE parent_id = order_id
                AND promised_on < received_on
          )
        GROUP BY priority_label
        ORDER BY priority_label
    """.strip()


def test_canonical_q4_sf1_matches_exact_childless_native_cpu():
    connection = _connect(SF1_DATABASE, read_only=True, sf1=True)
    try:
        _assert_native_result(
            connection,
            _canonical_q4(),
            "tqex-hybrid",
            "cpu",
            EXPECTED_SCHEMA,
            EXPECTED_SF1_ROWS,
        )
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_canonical_q4_sf1_matches_exact_childless_native_cuda(mode):
    connection = _connect(SF1_DATABASE, read_only=True, sf1=True)
    try:
        _assert_native_result(
            connection,
            _canonical_q4(),
            mode,
            "cuda:0",
            EXPECTED_SCHEMA,
            EXPECTED_SF1_ROWS,
        )
    finally:
        connection.close()


def test_synthetic_q4_exact_semi_join_dates_nulls_and_varchar_bytes():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        _assert_native_result(
            connection,
            _synthetic_q4(),
            "tqex-hybrid",
            "cpu",
            [("prio", "VARCHAR"), ("order_count", "BIGINT")],
            EXPECTED_SYNTHETIC_ROWS,
        )
    finally:
        connection.close()


def test_synthetic_q4_prepared_execution_is_childless_and_exact():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute("PREPARE exact_q4 AS " + _synthetic_q4())
        prepared = _status(connection)
        assert prepared["support_code"] == "SUPPORTED"
        assert prepared["native_physical_children"] == 0
        before_execute = prepared["native_query_executions"]
        rows = connection.execute("EXECUTE exact_q4").fetchall()
        status = _status(connection)
        assert rows == EXPECTED_SYNTHETIC_ROWS
        assert status["native_query_executions"] == before_execute + 1
        assert status["cpu_fallback_executions"] == 0
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("mutation", "case_name"),
    [
        ("DELETE FROM candidate_orders", "empty_build"),
        ("DELETE FROM qualifying_events", "empty_probe"),
        (
            "UPDATE qualifying_events SET promised_on=received_on",
            "zero_match",
        ),
        (
            "UPDATE candidate_orders SET placed_on=DATE '1997-04-01'",
            "selection_removes_build",
        ),
    ],
)
def test_synthetic_q4_empty_runtime_boundaries_return_zero_rows(
    mutation, case_name
):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute(f"PREPARE {case_name} AS " + _synthetic_q4())
        assert _status(connection)["support_code"] == "SUPPORTED"

        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        connection.execute(mutation)

        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        before_execute = _status(connection)["native_query_executions"]
        rows = connection.execute(f"EXECUTE {case_name}").fetchall()
        status = _status(connection)
        assert rows == []
        assert status["native_query_executions"] == before_execute + 1
        assert status["cpu_fallback_executions"] == 0
    finally:
        connection.close()


def test_synthetic_q4_arbitrary_date_window_remains_generic_native():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        _assert_native_result(
            connection,
            _synthetic_q4("1997-02-02", "1997-02-05"),
            "tqex-hybrid",
            "cpu",
            [("prio", "VARCHAR"), ("order_count", "BIGINT")],
            [("", 1), ("优先", 1), (None, 1)],
        )
    finally:
        connection.close()


def test_q4_prepare_execute_close_lifecycle_is_repeatable():
    for cycle in range(8):
        connection = _connect()
        try:
            _create_synthetic_tables(connection)
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            connection.execute(f"PREPARE lifecycle_{cycle} AS " + _synthetic_q4())
            assert connection.execute(f"EXECUTE lifecycle_{cycle}").fetchall() == (
                EXPECTED_SYNTHETIC_ROWS
            )
            status = _status(connection)
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
        finally:
            connection.close()


def test_q4_stage_graph_has_no_query_identity_or_sql_text_markers():
    production = NATIVE_PLAN_SOURCE.read_text(
        encoding="utf-8"
    ) + PHYSICAL_SOURCE.read_text(encoding="utf-8")
    for forbidden in (
        "LowerTpchQ4",
        "IsTpchQ4",
        "candidate_orders",
        "qualifying_events",
        "o_orderpriority",
        "1993-07-01",
        "1993-10-01",
    ):
        assert forbidden not in production


def test_q4_stage_graph_uses_resident_semi_match_windows_and_hard_ledgers():
    physical = PHYSICAL_SOURCE.read_text(encoding="utf-8")
    stage = physical.split("SourceResultType ExecuteNativeStageGraph", 1)[1].split(
        "} // namespace", 1
    )[0]
    for required in (
        "AccumulatePersistentHashJoinBuildMatches",
        "FinalizePersistentHashJoinBuildMatches",
        "ProjectPersistentHashJoinMatchedBuildWindow",
        "PersistentHashJoinCurrentPayloadBytes",
        "GroupKeyCurrentPayloadBytes",
        "GroupKeyPeakPayloadBytes",
    ):
        assert required in stage
    # Other generic StageGraph branches may inspect a bounded selection, while
    # the Q4 build-output path is proven resident by the APIs above.
    for forbidden in ("fetchall", "DataFrame"):
        assert forbidden not in stage

    backend = BACKEND_SOURCE.read_text(encoding="utf-8")
    for required in (
        '"tqex_hash_join_state_create_build_output_bounded"',
        '"tqex_hash_join_state_accumulate_build_matches"',
        '"tqex_hash_join_state_finalize_build_matches"',
        '"tqex_hash_join_state_project_matched_build_window"',
    ):
        assert required in backend


def test_q4_stage_graph_one_shot_output_cap_is_explicit():
    planner = NATIVE_PLAN_SOURCE.read_text(encoding="utf-8")
    semi_builder = planner.split("BuildStageCorrelatedSemiPlan", 1)[1].split(
        "unique_ptr<NativePlan>", 1
    )[0]
    assert semi_builder.count("STANDARD_VECTOR_SIZE") >= 2
    assert "4096" not in semi_builder

    physical = PHYSICAL_SOURCE.read_text(encoding="utf-8")
    stage = physical.split("SourceResultType ExecuteNativeStageGraph", 1)[1].split(
        "} // namespace", 1
    )[0]
    assert "graph.Budget().max_final_rows > STANDARD_VECTOR_SIZE" in stage
    assert "native stage one-shot final output budget exceeds" in stage


def test_stage_grouped_update_workspace_formula_matches_audited_boundaries():
    def total(rows, capacity, *, count_specs=0, int32_sum_specs=0):
        chunk_rows = min(rows, 1 << 20)
        owned = 8 * capacity * count_specs + 40 * capacity * int32_sum_specs
        retained = rows * (10 if int32_sum_specs else 9)
        transient = 0
        if count_specs:
            transient = max(
                24 * chunk_rows + 17 * capacity,
                16 * chunk_rows + 25 * capacity,
            )
        if int32_sum_specs:
            transient = max(
                transient,
                69 * chunk_rows + 41 * capacity,
                20 * chunk_rows + 89 * capacity,
            )
        return owned + retained + transient + 4096

    assert total(1 << 20, 2048, count_specs=1) == 34_658_304
    assert total(1 << 20, 2, int32_sum_specs=2) == 82_841_842

    physical = PHYSICAL_SOURCE.read_text(encoding="utf-8")
    stage = physical.split("SourceResultType ExecuteNativeStageGraph", 1)[1].split(
        "} // namespace", 1
    )[0]
    assert "NativeStageGroupedUpdateWorkspaceUpper" in physical
    assert "NativeStageGroupedReservePayloadUpper" in physical
    assert "const auto reserve_and_update_grouped = [&](" in stage
    assert stage.count("reserve_and_update_grouped(") == 2
    assert '"grouped reserve overlap"' in stage
    assert '"grouped update workspace"' in stage
