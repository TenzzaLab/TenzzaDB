"""JSONBench Q2 through the declarative JSON physical-plan path."""

import torch

from src.compile import compile_json_query
from test_workloads.JSON.jsonbench_plan_benchmark import (
    benchmark_plan,
    run_cold_plan,
    run_hot_plan,
    run_warm_plan,
)


SQL = """
SELECT j.commit.collection AS event,
       COUNT(*) AS count,
       COUNT(DISTINCT j.did) AS users
FROM bluesky
WHERE j.kind = 'commit' AND j.commit.operation = 'create'
GROUP BY event
ORDER BY count DESC
"""
PLAN = compile_json_query(SQL)


def filter_commit_create(table, args=None):
    root = table.get_column_by_id("J")
    return (
        root.get_subcolumn_by_path("kind").eq("commit")
        & root.get_subcolumn_by_path("commit.operation").eq("create")
    )


def filter_commit_create_index(table, args=None):
    return torch.nonzero(filter_commit_create(table), as_tuple=True)[0]


def run_cold_query():
    return run_cold_plan(PLAN, display_rows=15)


def run_hot_query(table):
    return run_hot_plan(table, PLAN)


def run_warm_query(table):
    return run_warm_plan(table, PLAN)


def benchmark_jsonbench_q2():
    return benchmark_plan(
        "Q2", SQL, PLAN, clickhouse_hot=0.040, display_rows=15
    )


if __name__ == "__main__":
    benchmark_jsonbench_q2()
