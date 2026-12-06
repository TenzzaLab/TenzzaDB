"""Diagnose warm SQL latency components; this is not a performance gate.

Uses the acceptance runner's connection/settings and complete SQL operations.
Additional clocks and optional NVTX instrumentation make these diagnostic
samples unsuitable for replacing the formal DuckDB comparison.
"""
import argparse
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from test_workloads.clickbench.benchmark_native_vs_duckdb import (
    MAX_CPU_CORES, _DuckDBExecutor, _TqexSqlExecutor, _compare_with_oracle,
)
from test_workloads.clickbench.info.sqls import sqls


def allocator(device):
    if not device.startswith("cuda"):
        return {}
    stats = torch.cuda.memory_stats(device)
    return {key: stats.get(key, 0) for key in (
        "allocated_bytes.all.current", "reserved_bytes.all.current",
        "inactive_split_bytes.all.current", "num_alloc_retries", "num_ooms",
    )}


def _dense_input_enabled() -> bool:
    """Mirrors FilteredResidentInputRequested: on unless explicitly disabled."""
    value = os.environ.get("TQEX_FILTERED_RESIDENT_INPUT")
    if not value:
        return True
    return value.strip().lower() not in ("0", "off", "false")


def _sync(device):
    # The same diagnostic also runs against the CPU backend, so the
    # host-side floor can be measured on a machine without a GPU.
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def measure(connection, sql, device):
    before = connection.status()
    pre_start = time.perf_counter()
    _sync(device)
    pre_end = time.perf_counter()
    cpu_start = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    cursor = connection.execute(sql)
    executed = time.perf_counter()
    rows = tuple(cursor.fetchall())
    fetched = time.perf_counter()
    names = [str(item[0]) for item in cursor.description]
    described = time.perf_counter()
    _sync(device)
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


def dense_ab_pairs(executor, sql, device, pairs, outputs):
    """Alternates the dense replay input off/on inside a single process.

    A cross-process A/B inherits whatever drift the machine picked up between
    the two runs, and on this workload that drift is as large as the effect
    under test. Alternating inside one process, one connection and one resident
    cache removes it. The dense input is materialized once per predicate, so the
    first ON sample pays for it while the median reports the warm steady state
    that a benchmark with warmups actually measures.
    """
    off, on = [], []
    for index in range(pairs):
        # Flip which side runs first so a monotonic drift cannot favour one.
        for enabled in ((False, True) if index % 2 == 0 else (True, False)):
            os.environ["TQEX_FILTERED_RESIDENT_INPUT"] = "1" if enabled else "0"
            sample, names, rows = measure(executor.connection, sql, device)
            sample["dense_swap"] = enabled
            outputs.append((names, rows))
            (on if enabled else off).append(sample)
    return off, on


def interleaved_samples(executor, duckdb_executor, qid, sql, device, runs, profiled,
                        samples, outputs, duckdb_samples):
    """Collects native samples with a same-parity DuckDB sample beside each one.

    The pairs keep the native/DuckDB ratio from being read across machine
    states; eval order is left to the caller.
    """
    for index in range(runs):
        if profiled:
            torch.cuda.nvtx.range_push(f"Q{qid}:sample:{index}")
        try:
            if duckdb_executor and index % 2:
                duckdb_samples.append(duckdb_executor.measure(qid, sql)[0] * 1000)
            sample, names, rows = measure(executor.connection, sql, device)
            samples.append(sample)
            outputs.append((names, rows))
        finally:
            if profiled:
                torch.cuda.nvtx.range_pop()
        if duckdb_executor and not index % 2:
            duckdb_samples.append(duckdb_executor.measure(qid, sql)[0] * 1000)


def summarize_dense_ab(off_samples, on_samples):
    """Reports the paired dense-swap effect, including the build-charged firsts.

    ``dense_on_over_off`` below 1 means the swap won; the first samples are kept
    beside the medians so a materialization cost can be told from a steady cost.
    The paired ratio is taken inside each pair before the median, so a monotonic
    drift across the run cancels instead of loading onto one side.
    """
    off_median = statistics.median(sample["complete_sql_ms"] for sample in off_samples)
    on_median = statistics.median(sample["complete_sql_ms"] for sample in on_samples)
    return {
        "pairs": len(on_samples),
        "dense_off_median_ms": off_median,
        "dense_on_median_ms": on_median,
        "dense_on_over_off": on_median / off_median,
        "dense_on_over_off_paired": statistics.median(
            on["complete_sql_ms"] / off["complete_sql_ms"]
            for off, on in zip(off_samples, on_samples)),
        "dense_off_first_sample_ms": off_samples[0]["complete_sql_ms"],
        "dense_on_first_sample_ms": on_samples[0]["complete_sql_ms"],
        "dense_off_samples_ms": [sample["complete_sql_ms"] for sample in off_samples],
        "dense_on_samples_ms": [sample["complete_sql_ms"] for sample in on_samples],
    }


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
    parser.add_argument("--dense-ab", action="store_true",
                        help="Alternate TQEX_FILTERED_RESIDENT_INPUT off/on in one process")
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
    samples, outputs, warmup_samples, duckdb_samples = [], [], [], []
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
        dense_ab_off = dense_ab_on = None
        try:
            if args.dense_ab:
                dense_ab_off, dense_ab_on = dense_ab_pairs(
                    executor, sql, args.device, args.runs, outputs)
                samples.extend(dense_ab_on)
            if not args.dense_ab:
                interleaved_samples(executor, duckdb_executor, args.query, sql,
                                    args.device, args.runs, args.profile,
                                    samples, outputs, duckdb_samples)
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
        medians = {key: statistics.median(sample[key] for sample in samples)
                   for key in timing_keys}
        duckdb_median = statistics.median(duckdb_samples) if duckdb_samples else None
        ratio = (duckdb_median / medians["complete_sql_ms"]
                 if duckdb_median else float("nan"))
        dense_ab_report = None
        if args.dense_ab:
            dense_ab_report = summarize_dense_ab(dense_ab_off, dense_ab_on)
        # One machine-readable line so an A/B does not need JSON spelunking.
        if dense_ab_report:
            ab_line = (f"dense_ab=1 pairs={dense_ab_report['pairs']} "
                       f"dense_off_ms={dense_ab_report['dense_off_median_ms']:.3f} "
                       f"dense_on_ms={dense_ab_report['dense_on_median_ms']:.3f} "
                       f"dense_on_over_off={dense_ab_report['dense_on_over_off']:.3f} "
                       f"paired_ratio={dense_ab_report['dense_on_over_off_paired']:.3f}")
        else:
            ab_line = (f"native_over_duckdb={ratio:.3f} runs={args.runs} "
                       f"warmups={args.warmups} "
                       f"filtered_resident_input={int(_dense_input_enabled())}")
        print(f"SUMMARY qid={args.query} native_median_ms={medians['complete_sql_ms']:.3f} "
              f"duckdb_median_ms={duckdb_median if duckdb_median is None else format(duckdb_median, '.3f')} "
              f"{ab_line} "
              f"cache_bytes={statistics.median(sample['cache_bytes'] for sample in samples)}",
              file=sys.stderr)
        print(json.dumps({
            "scope": "diagnostic only; instrumented complete SQL, not a dual-baseline gate",
            "mode": args.mode, "device": args.device,
            "hardware": (torch.cuda.get_device_name(args.device)
                         if args.device.startswith("cuda") else "cpu-backend"),
            "sql": sql, "prefix_queries": prefix, "prefix_runs": args.prefix_runs,
            "interleaved_duckdb": args.interleave_duckdb,
            "warmups": args.warmups, "runs": args.runs, "profiled": args.profile,
            "warmup_samples": warmup_samples,
            "duckdb_samples_ms": duckdb_samples,
            "duckdb_median_ms": (statistics.median(duckdb_samples)
                                 if duckdb_samples else None),
            "dense_ab": dense_ab_report,
            "allocator_before": before_allocator, "allocator_after": after_allocator,
            "medians": medians,
            "samples": samples, "oracle": "PASS", "fallbacks": 0, "children": 0,
        }, indent=2))
    finally:
        if duckdb_executor:
            duckdb_executor.close()
        executor.connection.close()


if __name__ == "__main__":
    main()
