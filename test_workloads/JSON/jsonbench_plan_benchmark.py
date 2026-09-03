"""Shared benchmark boundary for declarative JSON physical plans."""

from __future__ import annotations

import time

import torch

import config
from src.context import Table_Manager
from src.runtime import execute_json_plan
from src.storage.decoder import print_table
from test_workloads.JSON import json_config
from test_workloads.JSON.benchmark_utils import (
    BenchmarkRunner,
    gpu_sync,
    print_metric,
    print_stage_time,
)


def load_plan_table(plan):
    manager = Table_Manager(json_config.database_name)
    load_options = {}
    if not getattr(json_config, "jsonbench_lazy_string_payload", True):
        json_columns = (
            plan.requirement_maps().get("eager_string_paths") or {}
        )
        load_options["eager_string_paths"] = {
            column: None for column in json_columns
        }
    context = manager.create_new_context_from_plan(
        plan,
        device=config.master_device,
        **load_options,
    )
    return context, context.get_table_by_name(plan.table_name)


def run_cold_plan(plan, *, display_rows=10):
    load_started = time.time()
    _, table = load_plan_table(plan)
    gpu_sync(config.master_device)
    load_time = time.time() - load_started

    print_metric("原始数据", f"{table.length:,} 行")
    print_stage_time("表加载", load_time)

    result, stages, selected_rows = execute_json_plan(table, plan)
    query_time = sum(stages.values())
    print_metric("参与聚合行数", f"{selected_rows:,}")
    print_metric("分组数量", result.length)
    for name, elapsed in stages.items():
        print_stage_time(name.upper(), elapsed)
    print_stage_time("查询执行", query_time)

    if getattr(json_config, "jsonbench_print_results", True):
        index = torch.arange(
            min(display_rows, result.length),
            device=config.master_device,
            dtype=torch.int64,
        )
        print_table(result.apply_index(index), max_rows=display_rows)

    total_time = time.time() - load_started
    print_stage_time("总时间", total_time)
    return {
        "load_time": load_time,
        "query_time": query_time,
        "total_time": total_time,
        "table": table,
        "result": result,
        "stages": stages,
    }


def run_hot_plan(table, plan):
    started = time.time()
    result, _, _ = execute_json_plan(table, plan)
    gpu_sync(config.master_device)
    return {"time": time.time() - started, "result": result}


def run_warm_plan(table, plan):
    started = time.time()
    table_gpu = table.to_device(config.master_device, non_blocking=True)
    result, _, _ = execute_json_plan(table_gpu, plan)
    gpu_sync(config.master_device)
    return {"time": time.time() - started, "table": table_gpu, "result": result}


def benchmark_plan(
    query_name,
    sql,
    plan,
    *,
    clickhouse_hot,
    display_rows=10,
):
    runner = BenchmarkRunner(
        query_name=query_name,
        sql=sql,
        cold_run_func=lambda: run_cold_plan(plan, display_rows=display_rows),
        warm_run_func=lambda table: run_warm_plan(table, plan),
        hot_run_func=lambda table: run_hot_plan(table, plan),
        device=config.master_device,
        ch_baseline=clickhouse_hot,
    )
    return runner.run()
