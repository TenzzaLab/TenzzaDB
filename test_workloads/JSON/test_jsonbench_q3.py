"""JSONBench Q3 through the declarative JSON physical-plan path."""

import torch

from src.compile import compile_json_query
from src.runtime.domain_aggregate import encoded_physical_values, encoded_slice
from src.storage import Column, DataType
from test_workloads.JSON.jsonbench_plan_benchmark import (
    benchmark_plan,
    run_cold_plan,
    run_hot_plan,
    run_warm_plan,
)


COLLECTIONS = (
    "app.bsky.feed.post",
    "app.bsky.feed.repost",
    "app.bsky.feed.like",
)

SQL = """
SELECT j.commit.collection AS event,
       EXTRACT(HOUR FROM j.time_us) AS hour,
       COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.operation = 'create'
  AND j.commit.collection IN (
      'app.bsky.feed.post',
      'app.bsky.feed.repost',
      'app.bsky.feed.like'
  )
GROUP BY event, hour
ORDER BY hour, event
"""
PLAN = compile_json_query(SQL)


def filter_commit_create_collections(table, args=None):
    root = table.get_column_by_id("J")
    return (
        root.get_subcolumn_by_path("kind").eq("commit")
        & root.get_subcolumn_by_path("commit.operation").eq("create")
        & root.get_subcolumn_by_path("commit.collection").isin(COLLECTIONS)
    )


def filter_commit_create_collections_index(table, args=None):
    return torch.nonzero(
        filter_commit_create_collections(table), as_tuple=True
    )[0]


def extract_hour_optimized(time_us_col, device):
    values = encoded_physical_values(time_us_col)
    values = encoded_slice(values, 0, values.numel()).to(torch.int64)
    hours = ((values // 1_000_000) % 86_400) // 3_600
    return Column(hours, dtype=DataType.int, device=device, raw_min_max=[0, 23])


def run_cold_query():
    return run_cold_plan(PLAN, display_rows=10)


def run_hot_query(table):
    return run_hot_plan(table, PLAN)


def run_warm_query(table):
    return run_warm_plan(table, PLAN)


def benchmark_jsonbench_q3():
    return benchmark_plan(
        "Q3", SQL, PLAN, clickhouse_hot=0.036, display_rows=10
    )


if __name__ == "__main__":
    benchmark_jsonbench_q3()
