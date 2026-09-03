"""JSONBench Q6-Q12 through the declarative JSON physical-plan path."""

import os
import sys
import time

import torch

home_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.append(home_path)

import config
from src.context import DB_Context, Table_Manager
from src.compile import compile_json_query
from src.runtime import execute_json_plan
from src.storage.decoder import print_table
from test_workloads.JSON import json_config
from test_workloads.JSON.benchmark_utils import (
    BenchmarkRunner,
    gpu_sync,
    print_metric,
    print_stage_time,
)


SQL_Q6 = """
SELECT j.commit.collection AS event, COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.operation = 'create'
  AND ARRAY_CONTAINS(j.commit.record.langs, 'en')
GROUP BY event
ORDER BY count DESC
"""

SQL_Q7 = """
SELECT ARRAY_LENGTH(j.commit.record.embed.images) AS image_count, COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit' AND j.commit.operation = 'create'
GROUP BY image_count
ORDER BY count DESC
"""

SQL_Q8 = """
SELECT JSON_TYPE(j.commit.record.subject) AS subject_type, COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.record.subject IS NOT NULL
GROUP BY subject_type
ORDER BY count DESC
"""

SQL_Q9 = """
SELECT j.commit.record.$type AS record_type, COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.operation = 'create'
  AND ARRAY_LENGTH(j.commit.record.facets) > 0
GROUP BY record_type
ORDER BY count DESC
"""

SQL_Q10 = """
SELECT ARRAY_LENGTH(j.commit.record.tags) > 0 AS has_tags,
       ARRAY_LENGTH(j.commit.record.facets) > 0 AS has_facets,
       COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit' AND j.commit.operation = 'create'
GROUP BY has_tags, has_facets
ORDER BY count DESC
"""

SQL_Q11 = """
SELECT ARRAY_LENGTH(j.commit.record.embed.images) AS image_count,
       j.commit.record.embed.aspectRatio.height IS NOT NULL AS has_aspect_ratio,
       COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.operation = 'create'
  AND ARRAY_LENGTH(j.commit.record.embed.images) > 0
GROUP BY image_count, has_aspect_ratio
ORDER BY count DESC
"""

SQL_Q12 = """
SELECT JSON_TYPE(j.commit.record.subject) AS subject_type,
       j.commit.collection AS collection,
       COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.record.subject IS NOT NULL
GROUP BY subject_type, collection
ORDER BY count DESC
"""


SQL_BY_QUERY = {
    'Q6': SQL_Q6,
    'Q7': SQL_Q7,
    'Q8': SQL_Q8,
    'Q9': SQL_Q9,
    'Q10': SQL_Q10,
    'Q11': SQL_Q11,
    'Q12': SQL_Q12,
}
PLAN_BY_QUERY = {
    name: compile_json_query(sql) for name, sql in SQL_BY_QUERY.items()
}


def _load_bluesky(plan):
    table_buffer = Table_Manager(json_config.database_name)
    load_options = {}
    if not getattr(json_config, 'jsonbench_lazy_string_payload', True):
        json_columns = (
            plan.requirement_maps().get('eager_string_paths') or {}
        )
        load_options['eager_string_paths'] = {
            column: None for column in json_columns
        }
    context = table_buffer.create_new_context_from_plan(
        plan,
        device=config.master_device,
        **load_options,
    )
    return context, context.get_table_by_name(plan.table_name)


def _run_plan(table, plan):
    return execute_json_plan(table, plan)


def _top_print(table, n=10):
    if getattr(json_config, 'jsonbench_print_results', True):
        top_idx = torch.arange(min(n, table.length), device=table.device)
        print_table(table.apply_index(top_idx), max_rows=n)


def _cold_template(query_name, plan):
    device = config.master_device
    load_start = time.time()
    context, table = _load_bluesky(plan)
    gpu_sync(device)
    load_time = time.time() - load_start
    print_metric("原始数据", f"{table.length:,} 行")
    print_stage_time("表加载", load_time)

    result, stages, selected_rows = _run_plan(table, plan)
    query_time = sum(stages.values())

    print_metric("参与聚合行数", f"{selected_rows:,}")
    for name, elapsed in stages.items():
        print_stage_time(name.upper(), elapsed)
    print_stage_time("查询执行", query_time)
    _top_print(result, n=10)

    total_time = time.time() - load_start
    print_stage_time("总时间", total_time)
    return {
        'load_time': load_time,
        'query_time': query_time,
        'total_time': total_time,
        'table': table,
        'result': result,
        'stages': stages,
    }


def _hot_template(table, query_name, plan):
    start = time.time()
    result, _, _ = _run_plan(table, plan)
    gpu_sync(config.master_device)
    return {'time': time.time() - start, 'result': result}


def _warm_template(table, query_name, plan):
    start = time.time()
    table_gpu = table.to_device(config.master_device, non_blocking=True)
    result, _, _ = _run_plan(table_gpu, plan)
    gpu_sync(config.master_device)
    return {'time': time.time() - start, 'table': table_gpu, 'result': result}


def _benchmark(query_name):
    sql = SQL_BY_QUERY[query_name]
    plan = PLAN_BY_QUERY[query_name]
    runner = BenchmarkRunner(
        query_name=query_name,
        sql=sql,
        cold_run_func=lambda: _cold_template(query_name, plan),
        warm_run_func=lambda table: _warm_template(table, query_name, plan),
        hot_run_func=lambda table: _hot_template(table, query_name, plan),
        device=config.master_device,
        ch_baseline=None,
    )
    return runner.run()


def benchmark_jsonbench_q6():
    return _benchmark('Q6')


def benchmark_jsonbench_q7():
    return _benchmark('Q7')


def benchmark_jsonbench_q8():
    return _benchmark('Q8')


def benchmark_jsonbench_q9():
    return _benchmark('Q9')


def benchmark_jsonbench_q10():
    return _benchmark('Q10')


def benchmark_jsonbench_q11():
    return _benchmark('Q11')


def benchmark_jsonbench_q12():
    return _benchmark('Q12')


def run_jsonbench_plus(queries=None):
    mapping = {
        'Q6': benchmark_jsonbench_q6,
        'Q7': benchmark_jsonbench_q7,
        'Q8': benchmark_jsonbench_q8,
        'Q9': benchmark_jsonbench_q9,
        'Q10': benchmark_jsonbench_q10,
        'Q11': benchmark_jsonbench_q11,
        'Q12': benchmark_jsonbench_q12,
    }
    queries = queries or list(mapping)
    return {query: mapping[query]() for query in queries}


if __name__ == '__main__':
    run_jsonbench_plus(sys.argv[1:] or None)
