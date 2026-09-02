import pytest
import torch

from test_workloads.tpch.test_q10_stage_graph_plan import (
    SF1_DATABASE,
    _assert_supported,
    _assert_representative_supported,
    _canonical_q10,
    _connect,
    _create_synthetic_tables,
    _prepare_required,
    _status,
    _synthetic_query,
)


def _execute_with_oracle(connection, query, name):
    expected = connection.execute(query).fetchall()
    status = _prepare_required(connection, name, query)
    actual = connection.execute(f"EXECUTE {name}").fetchall()
    final_status = _status(connection)
    _assert_supported(status)
    assert final_status["cpu_fallback_executions"] == 0
    assert final_status["native_query_executions"] >= 1
    assert actual == expected
    return actual


def _execute_prepared_after_mutation(connection, query, name, mutation):
    status = _prepare_required(connection, name, query)
    mutation(connection)
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    expected = connection.execute(query).fetchall()
    connection.execute("SET tqex_execution_mode='tqex-hybrid'")
    connection.execute("SET tqex_device='cpu'")
    connection.execute("SET tqex_required=true")
    actual = connection.execute(f"EXECUTE {name}").fetchall()
    final_status = _status(connection)
    _assert_supported(status)
    assert final_status["native_physical_children"] == 0
    assert final_status["cpu_fallback_executions"] == 0
    assert final_status["native_query_executions"] >= 1
    assert actual == expected
    return actual


def test_q10_three_hash_mixed_composite_matches_duckdb():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute_with_oracle(
            connection, _synthetic_query(), "q10_mixed_composite"
        )
    finally:
        connection.close()
    assert len(result) == 2


def test_q10_schema_proven_representative_grouping_matches_duckdb():
    connection = _connect()
    try:
        _create_synthetic_tables(connection, primary_keys=True)
        query = _synthetic_query()
        expected = connection.execute(query).fetchall()
        prepare_status = _prepare_required(
            connection, "q10_representative_grouping", query
        )
        actual = connection.execute(
            "EXECUTE q10_representative_grouping"
        ).fetchall()
        final_status = _status(connection)
    finally:
        connection.close()
    _assert_representative_supported(prepare_status)
    assert final_status["cpu_fallback_executions"] == 0
    assert actual == expected


def test_q10_early_grouping_does_not_emit_entities_without_matching_facts():
    connection = _connect()
    try:
        _create_synthetic_tables(connection, primary_keys=True)
        connection.execute(
            "INSERT INTO accounts VALUES "
            "(99, 1, 'unmatched', 0.00, 'x', 'x', 'x')"
        )
        result = _execute_with_oracle(
            connection, _synthetic_query(), "q10_unmatched_entity"
        )
    finally:
        connection.close()
    assert len(result) == 2
    assert all(row[0] != 99 for row in result)


def test_q10_early_grouping_nulls_first_keeps_seen_null_group_only():
    connection = _connect()
    try:
        _create_synthetic_tables(connection, primary_keys=True)
        connection.execute(
            """
            INSERT INTO accounts VALUES
                (13, 1, 'seen-null', 1.00, 'n', 'n', 'n'),
                (99, 1, 'unmatched', 0.00, 'x', 'x', 'x');
            INSERT INTO purchases VALUES
                (105, 13, DATE '2021-04-01');
            INSERT INTO adjustments VALUES
                (105, 10.00, NULL, 'RETURNED');
            """
        )
        result = _execute_with_oracle(
            connection,
            _synthetic_query(nulls_order="NULLS FIRST"),
            "q10_seen_nulls_first",
        )
    finally:
        connection.close()
    assert result[0][0] == 13
    assert all(row[0] != 99 for row in result)


def test_q10_representative_identity_can_follow_payload_in_group_order():
    connection = _connect()
    try:
        _create_synthetic_tables(connection, primary_keys=True)
        query = _synthetic_query(
            group_by=(
                "account_name, account_key, account_balance, account_phone, "
                "region_label, account_address, account_note"
            )
        )
        result = _execute_with_oracle(
            connection, query, "q10_representative_nonleading_identity"
        )
    finally:
        connection.close()
    assert len(result) == 2


def test_q10_prepared_plan_preserves_null_and_new_key_semantics():
    connection = _connect()
    try:
        _create_synthetic_tables(connection, primary_keys=True)

        def add_null_and_new_keys(current):
            current.execute(
                """
                INSERT INTO regions VALUES (3, NULL);
                INSERT INTO accounts VALUES
                    (13, 1, NULL, NULL, NULL, NULL, NULL),
                    (14, NULL, 'no-region', 1.00, 'x', 'x', 'x'),
                    (15, 3, 'null-region-label', 2.00, '', '', '');
                INSERT INTO purchases VALUES
                    (105, 13, DATE '2021-04-01'),
                    (106, 14, DATE '2021-05-01'),
                    (107, 15, DATE '2021-06-01'),
                    (108, NULL, DATE '2021-07-01');
                INSERT INTO adjustments VALUES
                    (105, 10.00, NULL, 'RETURNED'),
                    (105, NULL, 0.00, 'RETURNED'),
                    (105, 99.00, 0.00, NULL),
                    (106, 50.00, 0.00, 'RETURNED'),
                    (107, 5.00, 0.00, 'RETURNED'),
                    (NULL, 8.00, 0.00, 'RETURNED');
                """
            )

        result = _execute_prepared_after_mutation(
            connection,
            _synthetic_query(),
            "q10_null_and_new_keys",
            add_null_and_new_keys,
        )
    finally:
        connection.close()
    assert len(result) == 4
    assert any(row[0] == 13 and row[1] is None and row[2] is None for row in result)
    assert any(row[0] == 15 and row[4] is None for row in result)


@pytest.mark.parametrize("empty_table", ["regions", "purchases", "accounts"])
def test_q10_empty_intermediate_build_returns_empty_without_fallback(empty_table):
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        result = _execute_prepared_after_mutation(
            connection,
            _synthetic_query(),
            f"q10_empty_{empty_table}",
            lambda current: current.execute(f"DELETE FROM {empty_table}"),
        )
    finally:
        connection.close()
    assert result == []


def test_q10_public_output_permutation_exports_selected_varchar_exactly():
    connection = _connect()
    try:
        _create_synthetic_tables(connection)
        query = _synthetic_query(
            public_outputs=(
                "account_note, region_label, account_key, "
                "sum(amount * (1.00 - rebate)) AS total_value, "
                "account_phone, account_balance, account_name, "
                "account_address"
            )
        )
        result = _execute_with_oracle(
            connection, query, "q10_selected_varchar_permutation"
        )
    finally:
        connection.close()
    assert result[0][0] == "second"
    assert result[0][1] == "SOUTH"
    assert result[0][4] == "222"
    assert result[0][6] == "Bea"
    assert result[0][7] == "B"


def test_q10_sf1_matches_duckdb_with_zero_fallback():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q10 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        result = _execute_with_oracle(
            connection, _canonical_q10(), "q10_sf1_execution"
        )
    finally:
        connection.close()
    assert len(result) == 20


def test_q10_sf1_prepared_stage_scan_cache_hits_without_reloading():
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q10 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        query = _canonical_q10()
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        expected = connection.execute(query).fetchall()
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute(f"PREPARE q10_stage_cache AS {query}")
        first = connection.execute("EXECUTE q10_stage_cache").fetchall()
        first_status = _status(connection)
        second = connection.execute("EXECUTE q10_stage_cache").fetchall()
        second_status = _status(connection)
    finally:
        connection.close()
    assert first == expected
    assert second == expected
    assert first_status["stage_scan_cache_hit"] is False
    assert first_status["stage_scan_cache_bytes"] > 0
    assert second_status["stage_scan_cache_hit"] is True
    assert second_status["stage_scan_cache_bytes"] == first_status["stage_scan_cache_bytes"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_q10_sf1_matches_duckdb_with_zero_fallback_cuda(mode):
    if not SF1_DATABASE.is_file():
        pytest.skip(f"required Q10 SF1 fixture is missing: {SF1_DATABASE}")
    connection = _connect(SF1_DATABASE, read_only=True)
    try:
        query = _canonical_q10()
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        expected = connection.execute(query).fetchall()
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute("SET tqex_device='cuda:0'")
        connection.execute("SET tqex_required=true")
        connection.execute(f"PREPARE q10_sf1_{mode.replace('-', '_')} AS {query}")
        prepare_status = _status(connection)
        actual = connection.execute(
            f"EXECUTE q10_sf1_{mode.replace('-', '_')}"
        ).fetchall()
        final_status = _status(connection)
    finally:
        connection.close()
    _assert_supported(prepare_status)
    assert final_status["cpu_fallback_executions"] == 0
    assert actual == expected
