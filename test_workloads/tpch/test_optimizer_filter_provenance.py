import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

import duckdb
import pytest

from test_workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH
from test_workloads.tpch.queries import load_tpch_queries
from test_workloads.tpch.test_q10_stage_graph_plan import (
    _assert_supported,
    _connect,
    _create_synthetic_tables,
    _prepare_required,
    _status,
    _synthetic_query,
)
from test_workloads.tpch.test_q19_native_plan import (
    _canonical_q19,
    _connect as _connect_q19,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPTIMIZER_EXTENSION_ARCHIVE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "libtqex_planner_extension.a"
)
DUCKDB_SHARED_LIBRARY = (
    PROJECT_ROOT / "duckdb_extension" / "build" / "release" / "src"
)
SF1_DATABASE = PROJECT_ROOT / "test_workloads" / "tpch" / "tpch-sf1.duckdb"


def _with_predicate(query, predicate):
    return query.replace(
        "AND purchase_ref = purchase_key",
        f"AND purchase_ref = purchase_key\n          AND {predicate}",
    )


def _capture_unfinalized_explain_candidate(connection):
    connection.execute("SET tqex_execution_mode='auto'")
    connection.execute("SET tqex_device='cpu'")
    connection.execute("SET tqex_required=false")
    connection.execute("EXPLAIN " + _synthetic_query().strip())


def _prepare_without_optimizer(connection, name="unrelated_after_explain"):
    connection.execute("PRAGMA disable_optimizer")
    connection.execute(f"PREPARE {name} AS SELECT 42 AS answer")
    return _status(connection)


def _assert_no_explain_candidate_leaked(status):
    assert status["selected_engine"] == "duckdb"
    assert status["support_code"] == "NATIVE_PLAN_UNAVAILABLE"
    assert status["support_plan_path"] == ""
    assert "complete childless TQEX plan lowering is not available" in status[
        "support_message"
    ]


def test_unfinalized_explain_candidate_does_not_cross_query_epoch():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        _capture_unfinalized_explain_candidate(connection)
        status = _prepare_without_optimizer(connection)
    finally:
        connection.close()
    _assert_no_explain_candidate_leaked(status)


def test_status_query_invalidates_unfinalized_optimizer_candidate():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        _capture_unfinalized_explain_candidate(connection)
        _status(connection)
        status = _prepare_without_optimizer(connection, "after_status")
    finally:
        connection.close()
    _assert_no_explain_candidate_leaked(status)


def test_duckdb_mode_invalidates_unfinalized_optimizer_candidate():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        _capture_unfinalized_explain_candidate(connection)
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("PREPARE duckdb_only AS SELECT 7 AS answer")
        connection.execute("SET tqex_execution_mode='auto'")
        status = _prepare_without_optimizer(connection, "after_duckdb")
    finally:
        connection.close()
    _assert_no_explain_candidate_leaked(status)


def test_prepare_failure_invalidates_unfinalized_optimizer_candidate():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        _capture_unfinalized_explain_candidate(connection)
        with pytest.raises(duckdb.BinderException):
            connection.execute("PREPARE broken AS SELECT missing_column")
        status = _prepare_without_optimizer(connection, "after_failed_prepare")
    finally:
        connection.close()
    _assert_no_explain_candidate_leaked(status)


def test_internal_query_boundary_preserves_outer_optimizer_epoch():
    compiler = shutil.which("c++")
    duckdb_library = DUCKDB_SHARED_LIBRARY / "libduckdb.so"
    if (
        not compiler
        or not OPTIMIZER_EXTENSION_ARCHIVE.is_file()
        or not duckdb_library.is_file()
    ):
        pytest.skip("the focused optimizer epoch C++ harness is unavailable")
    source = textwrap.dedent(
        r"""
        #include "tqex_optimizer_hook.hpp"
        #include "duckdb.hpp"
        #include <cassert>

        int main() {
            duckdb::DuckDB database(nullptr);
            duckdb::Connection connection(database);
            auto state = duckdb::tqex::GetOrCreateTqexState(*connection.context);
            state->QueryBegin(*connection.context);
            const auto outer_epoch = state->BeginOptimizerPlanning();
            duckdb::tqex::TqexSemanticFilterCapture filters;
            filters.complete = true;
            assert(state->CaptureSemanticFilters(outer_epoch, std::move(filters)));

            state->BeginInternalPlanning();
            state->QueryBegin(*connection.context);
            state->QueryEnd(*connection.context, nullptr);
            state->EndInternalPlanning();

            duckdb::tqex::TqexOptimizerEpoch post_epoch;
            duckdb::tqex::TqexSemanticFilterCapture captured;
            assert(state->TakeSemanticFiltersForPost(post_epoch, captured));
            assert(post_epoch == outer_epoch);
            duckdb::tqex::NativePlanCandidate candidate;
            candidate.decision = duckdb::tqex::TqexSupportDecision(
                false,
                duckdb::tqex::TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "epoch test");
            assert(state->CaptureNativeCandidate(post_epoch, std::move(candidate)));
            bool reject_duckdb_fallback = true;
            bool epoch_matched = false;
            const auto consumed = state->TakeNativeCandidate(
                reject_duckdb_fallback, epoch_matched);
            assert(epoch_matched);
            assert(!reject_duckdb_fallback);
            assert(consumed.decision.message == "epoch test");
            state->QueryEnd(*connection.context, nullptr);
            return 0;
        }
        """
    )
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        source_path = temporary_path / "optimizer_epoch_internal_test.cpp"
        binary_path = temporary_path / "optimizer_epoch_internal_test"
        source_path.write_text(source, encoding="utf-8")
        subprocess.run(
            [
                compiler,
                "-std=c++20",
                f"-I{PROJECT_ROOT / 'duckdb_extension' / 'src' / 'include'}",
                f"-I{PROJECT_ROOT / 'native' / 'include'}",
                f"-I{PROJECT_ROOT / 'third_party' / 'duckdb' / 'src' / 'include'}",
                str(source_path),
                str(OPTIMIZER_EXTENSION_ARCHIVE),
                f"-L{DUCKDB_SHARED_LIBRARY}",
                "-lduckdb",
                "-ldl",
                "-pthread",
                f"-Wl,-rpath,{DUCKDB_SHARED_LIBRARY}",
                "-o",
                str(binary_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [str(binary_path)], check=True, capture_output=True, text=True
        )


def test_canonical_q19_whitelisted_or_survives_multi_join_provenance():
    connection = _connect_q19()
    try:
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute("PREPARE provenance_q19 AS " + _canonical_q19())
        status = _status(connection)
    finally:
        connection.close()
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0


def test_canonical_q6_strict_decimal_and_date_filters_are_not_ambiguous():
    connection = _connect_q19()
    try:
        query = load_tpch_queries(TPCH_EXTENSION_PATH)[5].sql.rstrip().rstrip(";")
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute("PREPARE provenance_q6 AS " + query)
        status = _status(connection)
    finally:
        connection.close()
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0


def test_canonical_q16_mark_chunk_get_in_survives_provenance():
    connection = _connect_q19()
    try:
        query = load_tpch_queries(TPCH_EXTENSION_PATH)[15].sql.rstrip().rstrip(";")
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute("PREPARE provenance_q16 AS " + query)
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] == "UNSUPPORTED_EXPRESSION"
    assert "ambiguous integral predicate" not in status["support_message"]
    assert "multi-join revenue requires" in status["support_message"]


def test_q16_derived_numeric_in_key_remains_fail_closed():
    connection = _connect_q19()
    try:
        query = load_tpch_queries(TPCH_EXTENSION_PATH)[15].sql.replace(
            "p_size IN (", "p_size + 0 IN ("
        )
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute("PREPARE derived_q16 AS " + query.rstrip().rstrip(";"))
        status = _status(connection)
    finally:
        connection.close()
    assert status["selected_engine"] == "none"
    assert status["support_code"] == "UNSUPPORTED_EXPRESSION"
    assert "ambiguous integral predicate" in status["support_message"]


@pytest.mark.parametrize("query_id", [16, 22])
def test_duckdb_mode_never_applies_native_provenance_rejection(query_id):
    connection = _connect_q19()
    try:
        query = load_tpch_queries(TPCH_EXTENSION_PATH)[query_id - 1].sql
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=true")
        rows = connection.execute(query).fetchall()
        status = _status(connection)
    finally:
        connection.close()
    assert rows
    assert status["requested_mode"] == "duckdb"
    assert status["selected_engine"] == "duckdb"
    assert status["support_code"] == "MODE_DUCKDB"


def test_unconfigured_oracle_stays_outside_database_wide_optimizer_hook():
    oracle = duckdb.connect(
        str(SF1_DATABASE),
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "6GB",
            "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
        },
    )
    target = _connect_q19()
    try:
        queries = load_tpch_queries(TPCH_EXTENSION_PATH)
        target.execute("SET tqex_execution_mode='duckdb'")
        target.execute("SET tqex_required=true")
        for connection in (oracle, target):
            connection.execute(queries[0].sql).fetchall()
        q16_rows = oracle.execute(queries[15].sql).fetchall()
        q22_rows = oracle.execute(queries[21].sql).fetchall()
    finally:
        target.close()
        oracle.close()
    assert q16_rows
    assert q22_rows


def test_explicit_tqex_gpu_setting_opts_connection_into_optimizer_hook():
    connection = _connect()
    try:
        connection.execute("CREATE TABLE explicit_mode(a INTEGER)")
        connection.execute("INSERT INTO explicit_mode VALUES (1), (2)")
        connection.execute("SET tqex_execution_mode='tqex-gpu'")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "SELECT a FROM explicit_mode ORDER BY a"
            ).fetchall()
        status = _status(connection)
    finally:
        connection.close()
    assert status["requested_mode"] == "tqex-gpu"
    assert status["selected_engine"] == "none"
    assert status["support_code"] == "UNSUPPORTED_EXPRESSION"


def test_explicit_required_setting_opts_default_auto_mode_into_hook():
    connection = _connect()
    try:
        connection.execute("CREATE TABLE explicit_required(a INTEGER)")
        connection.execute("INSERT INTO explicit_required VALUES (1), (2)")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "SELECT a FROM explicit_required ORDER BY a"
            ).fetchall()
        status = _status(connection)
    finally:
        connection.close()
    assert status["requested_mode"] == "auto"
    assert status["selected_engine"] == "none"
    assert status["support_code"] == "UNSUPPORTED_EXPRESSION"


def test_foldable_direct_constant_is_preserved_after_prepare_time_stats_change():
    connection = _connect()
    try:
        connection.execute("CREATE TABLE foldable_filter(a INTEGER)")
        connection.execute("INSERT INTO foldable_filter VALUES (1), (2)")
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute(
            "PREPARE foldable_bound AS "
            "SELECT SUM(a) FROM foldable_filter WHERE a <= 1 + 1"
        )
        connection.execute("INSERT INTO foldable_filter VALUES (100)")
        actual = connection.execute("EXECUTE foldable_bound").fetchone()
        status = _status(connection)
    finally:
        connection.close()
    assert actual == (3,)
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"


@pytest.mark.parametrize(
    "predicate",
    [
        "account_key < 12",
        "account_key <= 12",
        "CAST(account_key AS HUGEINT) <= CAST(12 AS HUGEINT)",
    ],
)
def test_explicit_integral_join_key_predicate_is_never_treated_as_optimizer_hint(
    predicate,
):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "PREPARE explicit_key_filter AS "
                + _with_predicate(_synthetic_query(), predicate).strip()
            )
        status = _status(connection)
    finally:
        connection.close()
    assert status["support_code"] != "SUPPORTED"
    assert status["selected_engine"] == "none"
    assert "extra semantic filter" in status["support_message"]


def test_failed_explicit_filter_capture_does_not_leak_into_next_prepare():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        with pytest.raises(duckdb.NotImplementedException):
            _prepare_required(
                connection,
                "rejected_explicit",
                _with_predicate(_synthetic_query(), "account_key <= 12"),
            )
        status = _prepare_required(connection, "plain_after_rejected", _synthetic_query())
    finally:
        connection.close()
    _assert_supported(status)


def test_semantic_filter_capture_is_isolated_per_connection():
    first = _connect()
    second = _connect()
    try:
        _create_synthetic_tables(first)
        _create_synthetic_tables(second)
        with pytest.raises(duckdb.NotImplementedException):
            _prepare_required(
                first,
                "first_explicit",
                _with_predicate(_synthetic_query(), "account_key <= 12"),
            )
        second_status = _prepare_required(second, "second_plain", _synthetic_query())
    finally:
        first.close()
        second.close()
    _assert_supported(second_status)


def test_duckdb_fallback_keeps_stats_elided_explicit_join_key_predicate():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _with_predicate(_synthetic_query(), "account_key <= 12")
        connection.execute("SET tqex_execution_mode='auto'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=false")
        connection.execute("PREPARE fallback_explicit AS " + query.strip())
        prepare_status = _status(connection)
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
        actual = connection.execute("EXECUTE fallback_explicit").fetchall()
        connection.execute("SET tqex_execution_mode='duckdb'")
        expected = connection.execute(query).fetchall()
    finally:
        connection.close()
    assert prepare_status["selected_engine"] == "duckdb"
    assert prepare_status["support_code"] != "SUPPORTED"
    assert actual == expected
    assert all(row[0] <= 12 for row in actual)


@pytest.mark.parametrize(
    "predicate", ["account_key + 0 <= 12", "amount + 0 <= 99.00"]
)
def test_unresolved_integral_expression_fails_closed(predicate):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _with_predicate(_synthetic_query(), predicate)
        with pytest.raises(duckdb.NotImplementedException):
            _prepare_required(connection, "ambiguous_join_key", query)
        status = _status(connection)
    finally:
        connection.close()
    assert status["selected_engine"] == "none"
    assert status["support_code"] == "UNSUPPORTED_EXPRESSION"
    assert "ambiguous integral predicate" in status["support_message"]


def test_non_join_integral_filter_elided_by_stats_is_restored_for_fallback():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        connection.execute(
            "ALTER TABLE adjustments ADD COLUMN bucket INTEGER DEFAULT 2"
        )
        query = _with_predicate(_synthetic_query(), "bucket <= 2")
        connection.execute("SET tqex_execution_mode='auto'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=false")
        connection.execute("PREPARE bucket_fallback AS " + query.strip())
        prepare_status = _status(connection)
        connection.execute(
            """
            INSERT INTO regions VALUES (99, 'WEST');
            INSERT INTO accounts VALUES
                (1000, 99, 'Cy', 7.50, '999', 'C', 'late');
            INSERT INTO purchases VALUES
                (9001, 1000, DATE '2021-04-01');
            INSERT INTO adjustments
                (purchase_ref, amount, rebate, adjustment_kind, bucket)
                VALUES (9001, 50.00, 0.10, 'RETURNED', 100);
            """
        )
        actual = connection.execute("EXECUTE bucket_fallback").fetchall()
        connection.execute("SET tqex_execution_mode='duckdb'")
        expected = connection.execute(query).fetchall()
    finally:
        connection.close()
    assert prepare_status["selected_engine"] == "duckdb"
    assert prepare_status["support_code"] != "SUPPORTED"
    assert actual == expected
    assert all(row[0] != 1000 for row in actual)


def test_non_constantfilter_comparison_blocks_unsafe_auto_fallback():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _with_predicate(
            _synthetic_query(), "account_key IS DISTINCT FROM 12"
        )
        connection.execute("SET tqex_execution_mode='auto'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=false")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute("PREPARE distinct_fallback AS " + query.strip())
        prepare_status = _status(connection)
    finally:
        connection.close()
    assert prepare_status["selected_engine"] == "none"
    assert prepare_status["support_code"] == "UNSUPPORTED_EXPRESSION"


@pytest.mark.parametrize("predicate", ["a IN (1, 2)", "a <= 2 OR a = 99"])
def test_stats_elided_incomplete_single_scan_filter_fails_closed(predicate):
    connection = _connect()
    try:
        connection.execute("CREATE TABLE values_to_filter(a INTEGER)")
        connection.execute("INSERT INTO values_to_filter VALUES (1), (2)")
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "PREPARE elided_filter AS SELECT SUM(a) "
                f"FROM values_to_filter WHERE {predicate}"
            )
        status = _status(connection)
        connection.execute("SET tqex_execution_mode='auto'")
        connection.execute("SET tqex_required=false")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "PREPARE elided_auto AS SELECT SUM(a) "
                f"FROM values_to_filter WHERE {predicate}"
            )
    finally:
        connection.close()
    assert status["selected_engine"] == "none"
    assert status["support_code"] == "UNSUPPORTED_EXPRESSION"
    assert "ambiguous integral predicate" in status["support_message"]


def test_elided_or_is_not_confused_with_another_required_filter_on_same_column():
    connection = _connect()
    try:
        connection.execute("CREATE TABLE overlapping_filters(a INTEGER)")
        connection.execute("INSERT INTO overlapping_filters VALUES (1), (2), (3)")
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute(
                "PREPARE overlapping AS SELECT SUM(a) FROM overlapping_filters "
                "WHERE (a <= 3 OR a = 99) AND a > 1"
            )
        status = _status(connection)
    finally:
        connection.close()
    assert status["selected_engine"] == "none"
    assert status["support_code"] == "UNSUPPORTED_EXPRESSION"


def test_optimizer_provenance_source_does_not_use_workload_identity_or_sql_text():
    source = "\n".join(
        (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        for rel in (
            "duckdb_extension/src/tqex_optimizer_hook.cpp",
            "duckdb_extension/src/planner/tqex_semantic_filter_provenance.hpp",
            "duckdb_extension/src/planner/tqex_semantic_filter_provenance.cpp",
        )
    )
    for forbidden in (
        '"customer"',
        '"orders"',
        '"lineitem"',
        '"Q3"',
        '"Q10"',
        "query_string",
        "sql_text",
    ):
        assert forbidden not in source
    assert "VerifyIncompleteSemanticFiltersSurvive" in source
    assert "CaptureContainsPassthroughColumn" in source
    assert "CanonicalSemanticFilter" in source
    assert "scan_count != 1" not in source
    assert "!PromoteSemanticFilter(optional.child_filter" not in source
    assert "BoundCastExpression::CastIsInvertible" in source
