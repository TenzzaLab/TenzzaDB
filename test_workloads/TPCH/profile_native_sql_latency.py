"""Diagnose warm SQL latency components; this is not a performance gate.

Uses the acceptance runner's connection/settings and complete SQL operations.
Additional clocks and optional NVTX instrumentation make these diagnostic
samples unsuitable for replacing the formal DuckDB/Python comparisons.
"""
import argparse
import json
import resource
import statistics
import time

import torch

from test_workloads.TPCH.benchmark_native_vs_python import (
    MAX_CPU_CORES, _DuckDBExecutor, _TqexSqlExecutor, _compare_with_oracle,
)
from test_workloads.TPCH.info.sqls import sqls


def allocator(device):
    stats = torch.cuda.memory_stats(device)
    return {key: stats.get(key, 0) for key in (
        "allocated_bytes.all.current", "reserved_bytes.all.current",
        "inactive_split_bytes.all.current", "num_alloc_retries", "num_ooms",
    )}


def measure(connection, sql, device):
    before = connection.status()
    pre_start = time.perf_counter()
    torch.cuda.synchronize(device)
    pre_end = time.perf_counter()
    cpu_start = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    cursor = connection.execute(sql)
    executed = time.perf_counter()
    rows = tuple(cursor.fetchall())
    fetched = time.perf_counter()
    names = [str(item[0]) for item in cursor.description]
    described = time.perf_counter()
    torch.cuda.synchronize(device)
    end = time.perf_counter()
    cpu_end = resource.getrusage(resource.RUSAGE_SELF)
    status = connection.status()
    if (status["selected_engine"] != "tqex" or status["native_physical_children"] != 0
            or status["cpu_fallback_executions"] != before["cpu_fallback_executions"]):
        raise RuntimeError("native ownership/fallback contract failed")
    sample = {
        "pre_sync_ms_excluded": (pre_end - pre_start) * 1000,
        "execute_ms": (executed - start) * 1000,
        "fetch_tuple_ms": (fetched - executed) * 1000,
        "description_ms": (described - fetched) * 1000,
        "post_sync_ms": (end - described) * 1000,
        "complete_sql_ms": (end - start) * 1000,
        "process_cpu_ms": ((cpu_end.ru_utime + cpu_end.ru_stime)
                           - (cpu_start.ru_utime + cpu_start.ru_stime)) * 1000,
        "voluntary_switches": cpu_end.ru_nvcsw - cpu_start.ru_nvcsw,
        "involuntary_switches": cpu_end.ru_nivcsw - cpu_start.ru_nivcsw,
        "cache_hit": status["aggregate_batch_cache_hit"],
        "cache_bytes": status["aggregate_batch_cache_bytes"],
        "graph_hit": status["cuda_graph_hit"],
        "graph_reason": status["cuda_graph_reason"],
        "row_count": len(rows),
    }
    return sample, names, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--query", type=int, required=True)
    parser.add_argument("--prefix", default="", help="Comma-separated native SQL history, or 'before'")
    parser.add_argument("--mode", choices=["tqex-gpu", "tqex-hybrid"], default="tqex-gpu")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--prefix-runs", type=int, default=9)
    parser.add_argument("--interleave-duckdb", action="store_true",
                        help="Match the formal native/DuckDB per-query parity order")
    parser.add_argument("--profile", action="store_true", help="CUDA profiler start/stop and NVTX ranges")
    args = parser.parse_args()
    if not 1 <= args.query <= 43 or args.runs < 1 or args.warmups < 0 or args.prefix_runs < 1:
        parser.error("invalid query or sample counts")
    prefix = list(range(1, args.query)) if args.prefix == "before" else [
        int(value) for value in args.prefix.split(",") if value]
    if len(prefix) > 43 or any(not 1 <= value <= 43 for value in prefix):
        parser.error("invalid native history")
    torch.set_num_threads(MAX_CPU_CORES)
    if torch.get_num_interop_threads() != MAX_CPU_CORES:
        torch.set_num_interop_threads(MAX_CPU_CORES)
    executor = _TqexSqlExecutor(database_path=args.database, mode=args.mode,
                              device=args.device, require_native=True)
    duckdb_executor = None
    samples, outputs, warmup_samples = [], [], []
    try:
        if args.interleave_duckdb:
            duckdb_executor = _DuckDBExecutor(args.database)
        for qid in prefix:
            history_executors = [executor]
            if duckdb_executor:
                history_executors = ([duckdb_executor, executor] if qid % 2
                                     else [executor, duckdb_executor])
            for history in history_executors:
                for _ in range(args.prefix_runs):
                    history.measure(qid, sqls[qid - 1])
        sql = sqls[args.query - 1]
        if duckdb_executor and args.query % 2:
            for _ in range(args.prefix_runs):
                duckdb_executor.measure(args.query, sql)
        for _ in range(args.warmups):
            elapsed, _, _, status = executor.measure(args.query, sql)
            warmup_samples.append({"complete_sql_ms": elapsed * 1000, "status": status})
        before_allocator = allocator(args.device)
        if args.profile:
            torch.cuda.cudart().cudaProfilerStart()
        try:
            for index in range(args.runs):
                if args.profile:
                    torch.cuda.nvtx.range_push(f"Q{args.query}:sample:{index}")
                try:
                    sample, names, rows = measure(executor.connection, sql, args.device)
                    samples.append(sample)
                    outputs.append((names, rows))
                finally:
                    if args.profile:
                        torch.cuda.nvtx.range_pop()
        finally:
            if args.profile:
                torch.cuda.cudart().cudaProfilerStop()
        after_allocator = allocator(args.device)
        # Use exactly the same database-level configuration as the native
        # connection (including temp_directory), with a DuckDB-only context.
        oracle_executor = _TqexSqlExecutor(database_path=args.database, mode="duckdb",
                                          device="cpu", require_native=False)
        oracle = oracle_executor.connection
        try:
            cursor = oracle.execute(sql)
            description, expected = cursor.description, cursor.fetchall()
            for names, rows in outputs:
                correct, detail = _compare_with_oracle("clickbench", args.query, names, rows,
                    description, expected, oracle_connection=oracle)
                if not correct:
                    raise RuntimeError(detail)
        finally:
            oracle.close()
        timing_keys = [key for key in samples[0] if key.endswith("_ms")]
        print(json.dumps({
            "scope": "diagnostic only; instrumented complete SQL, not a dual-baseline gate",
            "mode": args.mode, "device": args.device,
            "hardware": torch.cuda.get_device_name(args.device), "qid": args.query,
            "sql": sql, "prefix_queries": prefix, "prefix_runs": args.prefix_runs,
            "interleaved_duckdb": args.interleave_duckdb,
            "warmups": args.warmups, "runs": args.runs, "profiled": args.profile,
            "warmup_samples": warmup_samples,
            "allocator_before": before_allocator, "allocator_after": after_allocator,
            "medians": {key: statistics.median(sample[key] for sample in samples)
                        for key in timing_keys},
            "samples": samples, "oracle": "PASS", "fallbacks": 0, "children": 0,
        }, indent=2))
    finally:
        if duckdb_executor:
            duckdb_executor.close()
        executor.connection.close()


if __name__ == "__main__":
    main()
