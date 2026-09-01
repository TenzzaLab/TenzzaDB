import json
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
        lambda sql: sql.replace("p_partkey = l_partkey", "p_partkey < l_partkey"),
        lambda sql: sql.replace("p_size BETWEEN 1 AND 5", "CAST(p_size AS DOUBLE) BETWEEN 1 AND 5", 1),
        lambda sql: sql.replace("AND l_quantity >= 10", "", 1),
        lambda sql: sql.replace("AND l_quantity >= 20", "", 1),
        lambda sql: sql.replace(
            "sum(l_extendedprice * (1 - l_discount)) AS revenue",
            "CAST(sum(l_extendedprice * (1 - l_discount)) AS DOUBLE) AS revenue",
            1,
        ),
    ],
    ids=[
        "brand",
        "container",
        "quantity_range",
        "join",
        "input_cast",
        "visible_quantity_lower_10",
        "visible_quantity_lower_20",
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
