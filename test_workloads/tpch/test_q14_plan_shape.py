import json
from pathlib import Path

import duckdb
import pytest

from test_workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH
from test_workloads.tpch.queries import load_tpch_queries


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TQEX_EXTENSION = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)
SF10_DATABASE = PROJECT_ROOT / "test_workloads" / "tpch" / "tpch-sf10.duckdb"


def test_canonical_q14_is_inner_join_two_decimal_sums_and_post_ratio():
    if not SF10_DATABASE.is_file() or not TQEX_EXTENSION.is_file():
        pytest.skip("TPC-H SF10 database and TQEX extension are required")

    query = load_tpch_queries(TPCH_EXTENSION_PATH)[13].sql
    connection = duckdb.connect(
        str(SF10_DATABASE),
        config={"allow_unsigned_extensions": "true", "threads": "8"},
    )
    try:
        connection.execute(f"LOAD '{TQEX_EXTENSION}'")
        raw = connection.execute(
            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
            [query],
        ).fetchone()[0]
        plan = json.loads(raw)
        canonical = query.rstrip().rstrip(";")
        result_type = connection.execute(
            f"SELECT typeof(promo_revenue) FROM ({canonical}) AS q LIMIT 1"
        ).fetchone()[0]
    finally:
        connection.close()

    assert plan["op"] == "PROJECTION"
    assert result_type == "DOUBLE"
    post_expression = plan["params"]["exprs"][0]["expr"]
    assert post_expression["fn"] == "divide"

    aggregate = plan["children"][0]
    assert aggregate["op"] == "HASH_GROUP_BY"
    assert aggregate["params"]["groups"] == []
    assert len(aggregate["params"]["aggregates"]) == 2
    assert all(item["func"].lower() == "sum" for item in aggregate["params"]["aggregates"])
    assert aggregate["params"]["aggregates"][0]["input"]["case"][0]["when"]["fn"] == "prefix"

    join = aggregate["children"][0]
    assert join["op"] == "JOIN"
    assert join["params"]["join_type"] == "INNER"
    assert len(join["params"]["conditions"]) == 1
    assert join["params"]["conditions"][0]["op"] == "EQUAL"

    left, right = join["children"]
    assert left["op"] == right["op"] == "TABLE_SCAN"
    assert left["params"]["table"].lower() == "lineitem"
    assert right["params"]["table"].lower() == "part"
    assert left["params"]["column_ids"] == [1, 10, 5, 6]
    assert right["params"]["column_ids"] == [0, 4]
