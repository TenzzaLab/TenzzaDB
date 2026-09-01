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
            pytest.skip(f"required Q3 plan fixture is missing: {required}")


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


def _canonical_q3():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[2].sql


def _create_synthetic_tables(connection):
    connection.execute(
        """
        CREATE TABLE audience (person_key BIGINT, cohort VARCHAR);
        CREATE TABLE sales (
            sale_key BIGINT,
            person_ref BIGINT,
            sale_date DATE,
            rank_code INTEGER
        );
        CREATE TABLE entries (
            sale_ref BIGINT,
            amount DECIMAL(15,2),
            rebate DECIMAL(15,2),
            dispatch_date DATE
        );
        INSERT INTO audience VALUES (1, 'GREEN'), (2, 'BLUE'), (3, 'GREEN');
        INSERT INTO sales VALUES
            (11, 1, DATE '2021-01-01', 7),
            (12, 2, DATE '2021-01-02', 3),
            (13, 3, DATE '2023-01-01', 4);
        INSERT INTO entries VALUES
            (11, 10.00, 0.10, DATE '2022-01-02'),
            (11, 20.00, 0.25, DATE '2022-01-03'),
            (12, 99.00, 0.00, DATE '2022-01-04'),
            (13, 50.00, 0.10, DATE '2024-01-01'),
            (99,  1.00, 0.00, DATE '2020-01-01'),
            (98,  1.00, 0.00, DATE '2025-01-01');
        """
    )


def _synthetic_query(
    *,
    segment="GREEN",
    cutoff="2022-01-01",
    public_outputs=(
        "sale_ref, sum(amount * (1.00 - rebate)) AS revenue, "
        "sale_date, rank_code"
    ),
    limit=10,
):
    return f"""
        SELECT {public_outputs}
        FROM audience, sales, entries
        WHERE cohort = '{segment}'
          AND person_key = person_ref
          AND sale_ref = sale_key
          AND sale_date < DATE '{cutoff}'
          AND dispatch_date > DATE '{cutoff}'
        GROUP BY sale_ref, sale_date, rank_code
        ORDER BY sum(amount * (1.00 - rebate)) DESC, sale_date ASC
        LIMIT {limit}
    """


def _assert_supported(status):
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert "stage graph" in status["support_message"].lower()


def test_canonical_q3_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q3 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q3", _canonical_q3())
    finally:
        connection.close()
    _assert_supported(status)


@pytest.mark.parametrize(
    "segment,cutoff",
    [("GREEN", "2022-01-01"), ("BLUE", "2022-06-09")],
)
def test_q3_accepts_arbitrary_schema_and_bound_literals(segment, cutoff):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(
            connection,
            "synthetic_q3",
            _synthetic_query(segment=segment, cutoff=cutoff),
        )
    finally:
        connection.close()
    _assert_supported(status)


def test_q3_accepts_public_output_permutation_with_exact_types():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query(
            public_outputs=(
                "rank_code, sum(amount * (1.00 - rebate)) AS revenue, "
                "sale_ref, sale_date"
            )
        )
        described = connection.execute("DESCRIBE " + query).fetchall()
        status = _prepare_required(
            connection,
            "permuted_q3",
            query,
        )
    finally:
        connection.close()
    _assert_supported(status)
    assert [row[1] for row in described] == [
        "INTEGER",
        "DECIMAL(38,4)",
        "BIGINT",
        "DATE",
    ]


def test_q3_prepared_program_lifetime_survives_repeated_close():
    for iteration in range(20):
        connection = _connect()
        try:
            _create_synthetic_tables(connection)
            status = _prepare_required(
                connection, f"synthetic_q3_{iteration}", _synthetic_query()
            )
            _assert_supported(status)
            if iteration % 2 == 0:
                connection.execute(f"DEALLOCATE synthetic_q3_{iteration}")
        finally:
            connection.close()


def test_q3_prepared_plan_does_not_execute_optimizer_join_range_hints():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query()
        status = _prepare_required(connection, "q3_growth_after_prepare", query)
        connection.execute(
            """
            INSERT INTO audience VALUES (1000, 'GREEN');
            INSERT INTO sales VALUES
                (9001, 1000, DATE '2021-01-03', 8);
            INSERT INTO entries VALUES
                (9001, 42.00, 0.00, DATE '2022-01-04');
            """
        )

        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        expected = connection.execute(query).fetchall()

        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        actual = connection.execute("EXECUTE q3_growth_after_prepare").fetchall()
        execution_status = _status(connection)
    finally:
        connection.close()
    _assert_supported(status)
    assert execution_status["cpu_fallback_executions"] == 0
    assert actual == expected
    assert any(row[0] == 9001 for row in actual)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace("AND sale_ref = sale_key", "").replace(
            "AND dispatch_date > DATE '2022-01-01'", ""
        ).replace(
            "FROM audience, sales, entries",
            "FROM audience, sales LEFT JOIN entries "
            "ON sale_ref = sale_key "
            "AND dispatch_date > DATE '2022-01-01'",
        ),
        lambda sql: sql.replace("person_key = person_ref", "person_key < person_ref"),
        lambda sql: sql.replace("AND sale_ref = sale_key", "AND (sale_ref = sale_key OR sale_ref = person_ref)"),
        lambda sql: sql.replace("sum(amount * (1.00 - rebate))", "sum(DISTINCT amount * (1.00 - rebate))", 1),
        lambda sql: sql.replace("GROUP BY sale_ref, sale_date, rank_code", "GROUP BY sale_ref, sale_date, rank_code HAVING count(*) > 0"),
        lambda sql: sql.replace("amount * (1.00 - rebate)", "CAST(amount AS DOUBLE) * (1.00 - rebate)", 1),
        lambda sql: sql.replace("amount * (1.00 - rebate)", "sqrt(amount) * (1.00 - rebate)", 1),
        lambda sql: sql.replace("FROM audience, sales, entries", "FROM audience, sales, entries, (SELECT 1 AS extra_key) extra"),
        lambda sql: sql.replace("DESC, sale_date ASC", "ASC, sale_date ASC"),
        lambda sql: sql.replace("DESC, sale_date ASC", "DESC, sale_date DESC"),
        lambda sql: sql.replace("LIMIT 10", "LIMIT 9"),
        lambda sql: sql.replace("sale_date < DATE '2022-01-01'", "sale_date <= DATE '2022-01-01'"),
        lambda sql: sql.replace("dispatch_date > DATE '2022-01-01'", "dispatch_date >= DATE '2022-01-01'"),
    ],
    ids=[
        "left_join",
        "non_equality",
        "or_join",
        "distinct",
        "having",
        "cast",
        "udf",
        "extra_table",
        "wrong_revenue_order",
        "wrong_date_order",
        "wrong_limit",
        "wrong_orders_date_edge",
        "wrong_lineitem_date_edge",
    ],
)
def test_q3_structural_near_misses_fail_closed(mutator):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "PREPARE altered_q3 AS " + mutator(_synthetic_query()).strip()
            )
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] != "SUPPORTED"
    assert status["selected_engine"] == "none"
    assert status["cpu_fallback_executions"] == 0


def test_q3_accepts_duckdb_internal_compression_wrappers():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q3 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "compressed_q3", _canonical_q3())
    finally:
        connection.close()
    assert "__internal_compress_integral" in status["last_plan_json"]
    _assert_supported(status)


def test_q3_lowering_source_has_no_workload_identity_or_fixed_literals():
    source = (
        PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
    ).read_text(encoding="utf-8")
    marker = source.split("struct StageRevenueTopNShape", 1)[1].split(
        "struct StageSevenKeyRevenueTopNShape", 1
    )[0]
    for forbidden in (
        "customer",
        "orders",
        "lineitem",
        "c_mktsegment",
        "o_orderdate",
        "l_shipdate",
        "BUILDING",
        "1995-03-15",
        "Q3",
    ):
        assert f'"{forbidden}"' not in marker
    customer_runtime = marker.split(
        "void BuildStageRevenueCustomerRuntime", 1
    )[1].split("void BuildStageRevenueDateRuntime", 1)[0]
    assert "REVENUE_CUSTOMER_KEY" not in customer_runtime
    assert "AddStageExpressionConstant" not in customer_runtime
    assert "customer_key_bounds" not in marker


def test_q3_hash_state_caps_cover_the_sf10_projection():
    source = (
        PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
    ).read_text(encoding="utf-8")
    marker = source.split("struct StageRevenueTopNShape", 1)[1].split(
        "struct StageSevenKeyRevenueTopNShape", 1
    )[0]
    builds = marker.split(
        "vector<NativeHashBuildStageSpec> build_specs;", 1
    )[1].split("vector<NativeHashProbeStageSpec> probe_specs;", 1)[0]
    assert "vector<NativeSlotId> {}, 262144" in builds
    assert "1024ULL * 1024ULL" in builds
    assert "1048576, 2ULL * 1024ULL * 1024ULL" in builds
    assert "10ULL * 1024ULL * 1024ULL" in marker
