"""JSONBench Q1 through the declarative JSON physical-plan path."""

from src.compile import compile_json_query
from test_workloads.JSON.jsonbench_plan_benchmark import (
    benchmark_plan,
    run_cold_plan,
    run_hot_plan,
    run_warm_plan,
)


SQL = """
SELECT j.commit.collection AS event, COUNT(*) AS count
FROM bluesky
GROUP BY event
ORDER BY count DESC
"""
PLAN = compile_json_query(SQL)


def run_cold_query():
    return run_cold_plan(PLAN, display_rows=10)


def run_hot_query(table):
    return run_hot_plan(table, PLAN)


def run_warm_query(table):
    return run_warm_plan(table, PLAN)


def benchmark_bluesky():
    return benchmark_plan(
        "Q1", SQL, PLAN, clickhouse_hot=0.010, display_rows=10
    )


if __name__ == "__main__":
    benchmark_bluesky()
