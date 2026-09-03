"""JSONBench Q5 through the declarative JSON physical-plan path."""

from src.compile import compile_json_query
from test_workloads.JSON.jsonbench_plan_benchmark import (
    benchmark_plan,
    run_cold_plan,
    run_hot_plan,
    run_warm_plan,
)


SQL = """
SELECT j.did AS user_id,
       FLOOR(MAX(j.time_us) / 1000) - FLOOR(MIN(j.time_us) / 1000)
           AS activity_span
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.operation = 'create'
  AND j.commit.collection = 'app.bsky.feed.post'
GROUP BY user_id
ORDER BY activity_span DESC
LIMIT 3
"""
PLAN = compile_json_query(SQL)


def filter_commit_create_post(table, args=None):
    root = table.get_column_by_id("J")
    return (
        root.get_subcolumn_by_path("kind").eq("commit")
        & root.get_subcolumn_by_path("commit.operation").eq("create")
        & root.get_subcolumn_by_path("commit.collection").eq(
            "app.bsky.feed.post"
        )
    )


def run_cold_query():
    return run_cold_plan(PLAN, display_rows=3)


def run_hot_query(table):
    return run_hot_plan(table, PLAN)


def run_warm_query(table):
    return run_warm_plan(table, PLAN)


def benchmark_jsonbench_q5():
    return benchmark_plan(
        "Q5", SQL, PLAN, clickhouse_hot=0.038, display_rows=3
    )


if __name__ == "__main__":
    benchmark_jsonbench_q5()
