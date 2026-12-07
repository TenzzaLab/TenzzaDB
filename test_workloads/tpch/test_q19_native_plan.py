import json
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


def _require_fixtures():
    for required in (
        SF1_DATABASE,
        TQEX_EXTENSION,
        LIBTORCH_LIBRARY,
        TPCH_EXTENSION_PATH,
    ):
        if not Path(required).is_file():
            pytest.skip(f"required Q19 plan fixture is missing: {required}")


def _connect():
    _require_fixtures()
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_LIBRARY)
    if sys.platform.startswith("linux"):
        from tqex.connection import _export_duckdb_symbols

        _export_duckdb_symbols()
    connection = duckdb.connect(
        str(SF1_DATABASE),
        read_only=True,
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


def _connect_memory():
    for required in (TQEX_EXTENSION, LIBTORCH_LIBRARY):
        if not Path(required).is_file():
            pytest.skip(f"required native runtime is missing: {required}")
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_LIBRARY)
    if sys.platform.startswith("linux"):
        from tqex.connection import _export_duckdb_symbols

        _export_duckdb_symbols()
    connection = duckdb.connect(
        ":memory:",
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "2GB",
        },
    )
    extension = str(TQEX_EXTENSION).replace("'", "''")
    connection.execute(f"LOAD '{extension}'")
    return connection


def _status(connection):
    row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
    return dict(zip([item[0] for item in connection.description], row))


def _canonical_q19():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[18].sql.rstrip().rstrip(";")


def test_canonical_q19_optimized_plan_has_filtered_fact_probe_and_part_build():
    connection = _connect()
    try:
        raw = connection.execute(
            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
            [_canonical_q19()],
        ).fetchone()[0]
    finally:
        connection.close()

    plan = json.loads(raw)
    assert plan["op"] == "PROJECTION"
    aggregate = plan["children"][0]
    assert aggregate["op"] == "HASH_GROUP_BY"
    assert aggregate["params"]["groups"] == []
    assert len(aggregate["params"]["aggregates"]) == 1
    assert aggregate["params"]["aggregates"][0]["func"].lower() == "sum"
    source = aggregate["children"][0]
    while source["op"] == "FILTER":
        source = source["children"][0]
    assert source["op"] == "JOIN"
    assert source["params"]["join_type"] == "INNER"
    assert len(source["params"]["conditions"]) == 1
    probe, build = source["children"]
    while probe["op"] == "FILTER":
        probe = probe["children"][0]
    assert probe["op"] == build["op"] == "TABLE_SCAN"
    assert probe["params"]["table"].lower() == "lineitem"
    assert build["params"]["table"].lower() == "part"
    assert probe["params"]["column_ids"] == [1, 4, 14, 13, 5, 6]
    assert build["params"]["column_ids"] == [0, 3, 6, 5]


def test_canonical_q19_prepares_as_childless_required_native_cpu_plan():
    connection = _connect()
    try:
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute("PREPARE tqex_q19 AS " + _canonical_q19())
        status = _status(connection)
    finally:
        connection.close()

    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert status["native_query_plans"] >= 1
    assert "persistent native specs" in status["support_message"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace("Brand#12", "Brand#13", 1),
        lambda sql: sql.replace("'SM CASE'", "'SM CAN'", 1),
        lambda sql: sql.replace("l_quantity <= 1 + 10", "l_quantity <= 1 + 9", 1),
        lambda sql: sql.replace("AND l_quantity >= 10", "", 1),
        lambda sql: sql.replace("AND l_quantity >= 20", "", 1),
    ],
    ids=[
        "brand",
        "container",
        "quantity_range",
        "visible_quantity_lower_10",
        "visible_quantity_lower_20",
    ],
)
def test_constant_mutated_q19_executes_natively_and_matches_duckdb_oracle(mutator):
    query = mutator(_canonical_q19())
    connection = _connect()
    try:
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        oracle = connection.execute(query).fetchone()

        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        native = connection.execute(query).fetchone()
        status = _status(connection)
    finally:
        connection.close()

    assert native == oracle
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert "persistent native specs" in status["support_message"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace("p_partkey = l_partkey", "p_partkey < l_partkey"),
        lambda sql: sql.replace("p_size BETWEEN 1 AND 5", "CAST(p_size AS DOUBLE) BETWEEN 1 AND 5", 1),
        lambda sql: sql.replace(
            "sum(l_extendedprice * (1 - l_discount)) AS revenue",
            "CAST(sum(l_extendedprice * (1 - l_discount)) AS DOUBLE) AS revenue",
            1,
        ),
    ],
    ids=[
        "join",
        "input_cast",
        "aggregate_output_cast",
    ],
)
def test_altered_q19_semantics_fail_closed_during_required_native_prepare(mutator):
    connection = _connect()
    try:
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.NotImplementedException):
            connection.execute("PREPARE altered_q19 AS " + mutator(_canonical_q19()))
        status = _status(connection)
    finally:
        connection.close()

    assert status["support_code"] != "SUPPORTED"
    assert status["selected_engine"] == "none"
    assert status["cpu_fallback_executions"] == 0


@pytest.mark.parametrize(
    "mutator",
    [
        lambda sql: sql.replace("AND l_quantity >= 1", "", 1),
        lambda sql: sql.replace("p_size BETWEEN 1 AND 5", "p_size <= 5", 1),
        lambda sql: sql.replace("p_size BETWEEN 1 AND 10", "p_size <= 10", 1),
        lambda sql: sql.replace("p_size BETWEEN 1 AND 15", "p_size <= 15", 1),
    ],
    ids=[
        "optimizer_elided_quantity_lower",
        "optimizer_elided_small_size_lower",
        "optimizer_elided_medium_size_lower",
        "optimizer_elided_large_size_lower",
    ],
)
def test_optimizer_elided_lower_bound_near_miss_uses_the_same_bound_plan(mutator):
    canonical = _canonical_q19()
    altered = mutator(canonical)
    connection = _connect()
    try:
        canonical_plan = connection.execute(
            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
            [canonical],
        ).fetchone()[0]
        altered_plan = connection.execute(
            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
            [altered],
        ).fetchone()[0]
        assert json.loads(altered_plan) == json.loads(canonical_plan)

        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        connection.execute("PREPARE equivalent_q19 AS " + altered)
        status = _status(connection)
    finally:
        connection.close()

    assert status["support_code"] == "SUPPORTED"
    assert status["selected_engine"] == "tqex"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0


def test_generalized_join_aggregates_on_renamed_tables_and_reordered_columns():
    connection = _connect_memory()
    try:
        # Completely renamed tables and reordered column layouts compared to TPC-H.
        connection.execute(
            """
            CREATE TABLE catalog_items (
                packaging VARCHAR,
                weight_band INTEGER,
                category VARCHAR,
                maker VARCHAR,
                item_id BIGINT
            );
            CREATE TABLE sales_lines (
                disc DECIMAL(15, 2),
                delivery_note VARCHAR,
                ship_dt DATE,
                amount DECIMAL(15, 2),
                units DECIMAL(15, 2),
                carrier VARCHAR,
                item_id BIGINT
            );
            INSERT INTO catalog_items VALUES
                ('CRATE', 0,  'LOW WEIGHT',    'Maker#A', 100),
                ('CRATE', 4,  'VIP STANDARD',  'Maker#A', 101),
                ('DRUM',  7,  'REGULAR STEEL', 'Maker#A', 102),
                ('POUCH', 12, 'VIP PREMIUM',   'Maker#B', 103),
                ('TUBE',  25, 'ECONOMY BRASS', 'Maker#B', 104),
                ('BOX',   3,  'VIP MINI',      'Maker#C', 105);
            INSERT INTO sales_lines VALUES
                (0.01, 'HANDOFF', DATE '2024-03-02', 50.00,  1.00,  'EXPRESS', 100),
                (0.05, 'HANDOFF', DATE '2024-03-05', 100.00, 6.00,  'EXPRESS', 101),
                (0.10, 'HANDOFF', DATE '2024-03-15', 200.00, 8.00,  'COURIER', 102),
                (0.02, 'HANDOFF', DATE '2024-03-20', 300.00, 16.00, 'EXPRESS', 103),
                (0.04, 'DROP',    DATE '2024-03-22', 400.00, 5.00,  'EXPRESS', 101),
                (0.00, 'HANDOFF', DATE '2024-04-02', 500.00, 18.00, 'COURIER', 103),
                (0.08, 'HANDOFF', DATE '2024-03-28', 150.00, 22.00, 'MAIL',    104),
                (0.03, 'HANDOFF', DATE '2024-03-10', 250.00, 4.00,  'EXPRESS', 105);
            """
        )

        ratio_sql = """
            SELECT
                250.00 * SUM(
                    CASE WHEN ci.category LIKE 'VIP%'
                         THEN sl.amount * (1 - sl.disc)
                         ELSE 0 END
                ) / SUM(sl.amount * (1 - sl.disc)) AS vip_index
            FROM sales_lines sl
            JOIN catalog_items ci ON sl.item_id = ci.item_id
            WHERE sl.ship_dt >= DATE '2024-03-01'
              AND sl.ship_dt < DATE '2024-04-01'
        """

        filtered_sql = """
            SELECT SUM(sl.amount * (1 - sl.disc)) AS net_sales
            FROM sales_lines sl, catalog_items ci
            WHERE (
                ci.item_id = sl.item_id
                AND ci.maker = 'Maker#A'
                AND ci.packaging IN ('CRATE', 'DRUM')
                AND sl.units >= 2 AND sl.units <= 10
                AND ci.weight_band BETWEEN 1 AND 8
                AND sl.carrier IN ('EXPRESS', 'COURIER')
                AND sl.delivery_note = 'HANDOFF'
            ) OR (
                ci.item_id = sl.item_id
                AND ci.maker = 'Maker#B'
                AND ci.packaging IN ('POUCH', 'TUBE')
                AND sl.units >= 12 AND sl.units <= 20
                AND ci.weight_band BETWEEN 1 AND 15
                AND sl.carrier IN ('EXPRESS', 'COURIER')
                AND sl.delivery_note = 'HANDOFF'
            )
        """

        filtered_ansi_sql = """
            SELECT SUM(sl.amount * (1 - sl.disc)) AS net_sales
            FROM sales_lines sl
            JOIN catalog_items ci ON ci.item_id = sl.item_id
            WHERE ci.maker = 'Maker#A'
              AND ci.packaging IN ('CRATE', 'DRUM')
              AND sl.units >= 2 AND sl.units <= 10
              AND ci.weight_band >= 1 AND ci.weight_band <= 8
              AND sl.carrier IN ('EXPRESS', 'COURIER')
              AND sl.delivery_note = 'HANDOFF'
        """

        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        ratio_oracle = connection.execute(ratio_sql).fetchone()
        filtered_oracle = connection.execute(filtered_sql).fetchone()
        filtered_ansi_oracle = connection.execute(filtered_ansi_sql).fetchone()
        assert ratio_oracle is not None and ratio_oracle[0] is not None
        assert filtered_oracle is not None and filtered_oracle[0] is not None
        assert filtered_ansi_oracle is not None and filtered_ansi_oracle[0] is not None

        modes = [("tqex-hybrid", "cpu")]
        if torch.cuda.is_available():
            modes.append(("tqex-gpu", "cuda:0"))

        for mode, device in modes:
            connection.execute(f"SET tqex_execution_mode='{mode}'")
            connection.execute(f"SET tqex_device='{device}'")
            connection.execute("SET tqex_required=true")

            ratio_native = connection.execute(ratio_sql).fetchone()
            ratio_status = _status(connection)
            assert ratio_native[0] == pytest.approx(ratio_oracle[0], rel=1e-12, abs=1e-12)
            assert ratio_status["selected_engine"] == "tqex"
            assert ratio_status["support_code"] == "SUPPORTED"
            assert ratio_status["native_physical_children"] == 0
            assert ratio_status["cpu_fallback_executions"] == 0
            assert "persistent native ATen" in ratio_status["support_message"]

            for sql, expected in (
                (filtered_sql, filtered_oracle),
                (filtered_ansi_sql, filtered_ansi_oracle),
            ):
                filtered_native = connection.execute(sql).fetchone()
                filtered_status = _status(connection)
                assert filtered_native == expected
                assert filtered_status["selected_engine"] == "tqex"
                assert filtered_status["support_code"] == "SUPPORTED"
                assert filtered_status["native_physical_children"] == 0
                assert filtered_status["cpu_fallback_executions"] == 0
                assert "persistent native specs" in filtered_status["support_message"]
    finally:
        connection.close()
