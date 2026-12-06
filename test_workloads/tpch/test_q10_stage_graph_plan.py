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
            pytest.skip(f"required Q10 plan fixture is missing: {required}")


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
    if sys.platform.startswith("linux"):
        from tqex.connection import _export_duckdb_symbols

        _export_duckdb_symbols()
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


def _canonical_q10():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[9].sql


def _create_synthetic_tables(
    connection, *, primary_keys=False, unique_keys=False, nullable_unique_keys=False
):
    if sum((primary_keys, unique_keys, nullable_unique_keys)) > 1:
        raise ValueError("synthetic keys require exactly one constraint mode")
    if primary_keys:
        key_constraint = " PRIMARY KEY"
    elif unique_keys:
        key_constraint = " NOT NULL UNIQUE"
    elif nullable_unique_keys:
        key_constraint = " UNIQUE"
    else:
        key_constraint = ""
    connection.execute(
        f"""
        CREATE TABLE regions (
            region_key INTEGER{key_constraint},
            region_label VARCHAR
        );
        CREATE TABLE accounts (
            account_key BIGINT{key_constraint},
            region_ref INTEGER,
            account_name VARCHAR,
            account_balance DECIMAL(15,2),
            account_phone VARCHAR,
            account_address VARCHAR,
            account_note VARCHAR
        );
        CREATE TABLE purchases (
            purchase_key BIGINT,
            account_ref BIGINT,
            purchase_date DATE
        );
        CREATE TABLE adjustments (
            purchase_ref BIGINT,
            amount DECIMAL(15,2),
            rebate DECIMAL(15,2),
            adjustment_kind VARCHAR
        );
        INSERT INTO regions VALUES (1, 'NORTH'), (2, 'SOUTH');
        INSERT INTO accounts VALUES
            (11, 1, 'Ada', 12.50, '111', 'A', 'first'),
            (12, 2, 'Bea', -3.25, '222', 'B', 'second');
        INSERT INTO purchases VALUES
            (101, 11, DATE '2021-02-01'),
            (102, 12, DATE '2021-03-01'),
            (103, 11, DATE '2019-03-01'),
            (104, 12, DATE '2024-03-01');
        INSERT INTO adjustments VALUES
            (101, 10.00, 0.10, 'RETURNED'),
            (102, 20.00, 0.25, 'RETURNED'),
            (102, 99.00, 0.00, 'KEPT'),
            (103, 1.00, 0.00, 'RETURNED'),
            (104, 1.00, 0.00, 'RETURNED');
        """
    )


def _synthetic_query(
    *,
    lower="2021-01-01",
    upper="2022-01-01",
    flag="RETURNED",
    public_outputs=(
        "account_key, account_name, "
        "sum(amount * (1.00 - rebate)) AS total_value, "
        "account_balance, region_label, account_address, "
        "account_phone, account_note"
    ),
    group_by=(
        "account_key, account_name, account_balance, account_phone, "
        "region_label, account_address, account_note"
    ),
    nulls_order="",
    limit=20,
):
    nulls_clause = f" {nulls_order}" if nulls_order else ""
    return f"""
        SELECT {public_outputs}
        FROM accounts, purchases, adjustments, regions
        WHERE account_key = account_ref
          AND purchase_ref = purchase_key
          AND purchase_date >= DATE '{lower}'
          AND purchase_date < DATE '{upper}'
          AND adjustment_kind = '{flag}'
          AND region_ref = region_key
        GROUP BY {group_by}
        ORDER BY sum(amount * (1.00 - rebate)) DESC{nulls_clause}
        LIMIT {limit}
    """


def _assert_supported(status):
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert "stage graph" in status["support_message"].lower()


def _assert_representative_supported(status):
    _assert_supported(status)
    assert "schema-proven representative grouping" in status["support_message"].lower()


def test_canonical_q10_prepares_as_childless_stage_graph_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q10 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "canonical_q10", _canonical_q10())
    finally:
        connection.close()
    _assert_representative_supported(status)


@pytest.mark.parametrize(
    "lower,upper,flag",
    [
        ("2021-01-01", "2022-01-01", "RETURNED"),
        ("2020-06-03", "2023-07-09", "KEPT"),
    ],
)
def test_q10_accepts_arbitrary_schema_and_bound_literals(lower, upper, flag):
    connection = _connect()
    try:
        _create_synthetic_tables(connection, primary_keys=True)
        status = _prepare_required(
            connection,
            "synthetic_q10",
            _synthetic_query(lower=lower, upper=upper, flag=flag),
        )
    finally:
        connection.close()
    _assert_representative_supported(status)


def test_q10_without_schema_proof_preserves_full_composite_grouping():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        status = _prepare_required(
            connection, "synthetic_q10_full_key", _synthetic_query()
        )
    finally:
        connection.close()
    _assert_supported(status)
    assert "representative grouping" not in status["support_message"].lower()


def test_q10_accepts_non_null_unique_schema_proof():
    connection = _connect()
    try:
        _create_synthetic_tables(connection, unique_keys=True)
        status = _prepare_required(
            connection, "synthetic_q10_unique", _synthetic_query()
        )
    finally:
        connection.close()
    _assert_representative_supported(status)


def test_q10_nullable_unique_does_not_prove_representative_grouping():
    connection = _connect()
    try:
        _create_synthetic_tables(connection, nullable_unique_keys=True)
        status = _prepare_required(
            connection, "synthetic_q10_nullable_unique", _synthetic_query()
        )
    finally:
        connection.close()
    _assert_supported(status)
    assert "representative grouping" not in status["support_message"].lower()


@pytest.mark.parametrize("missing_key", ["entity", "dimension"])
def test_q10_requires_complete_schema_proof_for_representative_grouping(missing_key):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        if missing_key != "entity":
            connection.execute("ALTER TABLE accounts ADD PRIMARY KEY (account_key)")
        if missing_key != "dimension":
            connection.execute("ALTER TABLE regions ADD PRIMARY KEY (region_key)")
        status = _prepare_required(
            connection, f"synthetic_q10_missing_{missing_key}", _synthetic_query()
        )
    finally:
        connection.close()
    _assert_supported(status)
    assert "representative grouping" not in status["support_message"].lower()


def test_q10_accepts_exact_public_output_permutation():
    connection = _connect()
    try:
        _create_synthetic_tables(connection, primary_keys=True)
        query = _synthetic_query(
            public_outputs=(
                "account_note, region_label, account_key, "
                "sum(amount * (1.00 - rebate)) AS total_value, "
                "account_phone, account_balance, account_name, "
                "account_address"
            )
        )
        described = connection.execute("DESCRIBE " + query).fetchall()
        status = _prepare_required(connection, "permuted_q10", query)
    finally:
        connection.close()
    _assert_representative_supported(status)
    assert [row[1] for row in described] == [
        "VARCHAR",
        "VARCHAR",
        "BIGINT",
        "DECIMAL(38,4)",
        "VARCHAR",
        "DECIMAL(15,2)",
        "VARCHAR",
        "VARCHAR",
    ]


def test_q10_prepared_program_lifetime_survives_repeated_close():
    for iteration in range(20):
        connection = _connect()
        try:
            _create_synthetic_tables(connection)
            status = _prepare_required(
                connection,
                f"synthetic_q10_{iteration}",
                _synthetic_query(),
            )
            _assert_supported(status)
            if iteration % 2 == 0:
                connection.execute(f"DEALLOCATE synthetic_q10_{iteration}")
        finally:
            connection.close()


def test_q10_prepared_plan_does_not_execute_optimizer_join_range_hints():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query()
        status = _prepare_required(connection, "q10_growth_after_prepare", query)
        connection.execute(
            """
            INSERT INTO regions VALUES (99, 'WEST');
            INSERT INTO accounts VALUES
                (1000, 99, 'Cy', 7.50, '999', 'C', 'late');
            INSERT INTO purchases VALUES
                (9001, 1000, DATE '2021-04-01');
            INSERT INTO adjustments VALUES
                (9001, 50.00, 0.10, 'RETURNED');
            """
        )

        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        expected = connection.execute(query).fetchall()

        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        actual = connection.execute("EXECUTE q10_growth_after_prepare").fetchall()
        execution_status = _status(connection)
    finally:
        connection.close()
    _assert_supported(status)
    assert execution_status["cpu_fallback_executions"] == 0
    assert actual == expected
    assert any(row[0] == 1000 for row in actual)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace("LIMIT 20", "LIMIT 19"),
        lambda sql: sql.replace("DESC", "ASC"),
        lambda sql: sql.replace(
            "DESC\n        LIMIT", "DESC, account_name ASC\n        LIMIT"
        ),
        lambda sql: sql.replace(
            "purchase_date >= DATE", "purchase_date > DATE"
        ),
        lambda sql: sql.replace(
            "purchase_date < DATE", "purchase_date <= DATE"
        ),
        lambda sql: sql.replace("account_key = account_ref", "account_key < account_ref"),
        lambda sql: sql.replace(
            "AND purchase_ref = purchase_key",
            "AND purchase_ref = purchase_key\n          AND account_key < 12",
        ),
        lambda sql: sql.replace(
            "FROM accounts, purchases, adjustments, regions",
            "FROM accounts LEFT JOIN regions ON region_ref = region_key, "
            "purchases, adjustments",
        ).replace("          AND region_ref = region_key\n", ""),
        lambda sql: sql.replace(
            "adjustment_kind = 'RETURNED'",
            "adjustment_kind LIKE 'RET%'",
        ),
        lambda sql: sql.replace(
            "sum(amount * (1.00 - rebate))",
            "sum(DISTINCT amount * (1.00 - rebate))",
            1,
        ),
        lambda sql: sql.replace(
            "amount * (1.00 - rebate)",
            "CAST(amount AS DOUBLE) * (1.00 - rebate)",
            1,
        ),
        lambda sql: sql.replace(
            "account_phone, region_label, account_address, account_note",
            "account_phone, region_label, account_address, account_note, purchase_date",
        ),
    ],
    ids=[
        "wrong_limit",
        "ascending_revenue",
        "extra_order_key",
        "open_lower_date",
        "closed_upper_date",
        "non_equality_join",
        "explicit_numeric_predicate",
        "left_join",
        "non_exact_string_filter",
        "distinct_sum",
        "double_product",
        "eighth_group_key",
    ],
)
def test_q10_structural_near_misses_fail_closed(mutator):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "PREPARE altered_q10 AS "
                + mutator(_synthetic_query()).strip()
            )
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] != "SUPPORTED"
    assert status["selected_engine"] == "none"
    assert status["cpu_fallback_executions"] == 0


def test_q10_accepts_duckdb_internal_compression_wrappers():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q10 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        status = _prepare_required(connection, "compressed_q10", _canonical_q10())
    finally:
        connection.close()
    assert "__internal_compress" in status["last_plan_json"]
    _assert_supported(status)


def test_existing_stage_graph_plan_lowerers_still_prepare_on_sf1():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required stage-graph SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        queries = load_tpch_queries(TPCH_EXTENSION_PATH)
        for qid in (3, 4, 12):
            status = _prepare_required(
                connection, f"stage_graph_q{qid}", queries[qid - 1].sql
            )
            _assert_supported(status)
    finally:
        connection.close()


def test_q10_lowering_source_is_shape_driven_and_bounded():
    source = (
        PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
    ).read_text(encoding="utf-8")
    marker = source.split("struct StageSevenKeyRevenueTopNShape", 1)[1].split(
        "struct StageCorrelatedSemiShape", 1
    )[0]
    for forbidden in (
        "customer",
        "orders",
        "lineitem",
        "nation",
        "c_custkey",
        "l_returnflag",
        "1993-10-01",
        "1994-01-01",
        "Q10",
    ):
        assert f'"{forbidden}"' not in marker
    assert marker.count("262144ULL") == 2
    assert "roles.representative_grouping ? 2ULL * 1024ULL * 1024ULL" in marker
    assert "roles.representative_grouping ? 8ULL * 1024ULL * 1024ULL" in marker
    assert marker.count("build_morsel_rows") == 4
    assert marker.count("fact_morsel_rows") == 3
    assert "1024ULL * 1024ULL, 20," in marker
    assert "1024ULL * 1024ULL, 2048" not in marker
    assert "10ULL * 1024ULL * 1024ULL" in marker
    assert "6ULL * 1024ULL * 1024ULL * 1024ULL" in marker
    assert "SEVEN_REVENUE_SUM, true" in marker
    assert "SEVEN_SELECTED_GROUP_ID, 20, 0, true" in marker
    assert "join_range_hint_columns" not in marker
    assert "SEVEN_ENTITY_EVALUATE" not in marker
    assert "SEVEN_ENTITY_PREDICATE" not in marker
    assert "GetConstraints()" in marker
    assert "UniqueConstraint" in marker
    assert "entity_key_group_position" in marker
    assert "NativeRepresentativePayloadMode::PROVEN_DETERMINANT" in marker
    assert "SEVEN_DATED_JOIN_GROUP_ID" in marker
    assert "SEVEN_FINAL_GROUP_ID" in marker
    assert "? SEVEN_GROUP_ENCODE" in marker
    assert "? SEVEN_FACT_HASH_PROBE" in marker
    assert "if (!roles.representative_grouping)" in marker
    assert "SEVEN_MATCH_COUNT" in marker
    assert "NativeStageAggregateKind::COUNT_STAR" in marker
    assert "roles.representative_grouping ? 56 : 53" in marker


def test_stage_graph_composite_requirements_select_bounded_v3_surface():
    source = (
        PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
    ).read_text(encoding="utf-8")
    requirements = source.split("BackendRequirementsForPlan", 1)[1].split(
        "PrepareTqexPlan", 1
    )[0]
    assert "group.key_slots.size() > 1" in requirements
    assert "requirements.composite_group_key = true" in requirements
    assert "requirements.bounded_composite_group_key = true" in requirements
    assert "requirements.representative_payload" in requirements
    assert "!group.representative_payload_slots.empty()" in requirements
