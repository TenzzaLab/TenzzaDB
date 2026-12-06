"""ClickBench Hot Run scoring with independent embedded-engine processes."""

from __future__ import annotations

import contextlib
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from test_workloads.clickbench import benchmark_native_vs_duckdb as bench

_ATTEMPTS = 3
_ATTEMPT_TIMEOUT_SECONDS = 300


def _leaderboard_queries():
    queries = bench._load_clickbench_queries()
    # The upstream DuckDB entry measures byte length in these two queries.
    return [
        replace(query, sql=query.sql.replace("AVG(length(", "AVG(STRLEN("))
        if query.qid in (28, 29) else query
        for query in queries
    ]


def _reset_cache(database: Path, mode: str) -> None:
    if mode == "system":
        os.sync()
        Path("/proc/sys/vm/drop_caches").write_text("3\n")
    else:
        # Explicit local approximation for containers without a writable
        # drop_caches. DONTNEED is advisory and targets only this database.
        with database.open("rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _measure_child(database, device, native_mode, role, qid, result_file, sql=None):
    qid = int(qid)
    if sql is None:
        sql = bench._load_clickbench_queries()[qid - 1].sql
    try:
        executor = bench._build_executor(
            role=role,
            database_path=database,
            device=device,
            native_mode=native_mode,
            require_native=True,
        )
        with contextlib.closing(executor):
            measured = bench._measure_executor(executor, qid=qid, sql=sql)
        record = measured, ""
    except Exception as error:
        record = None, f"{type(error).__name__}: {error}"
    with Path(result_file).open("wb") as stream:
        pickle.dump(record, stream)


def _attempt(database, device, native_mode, role, query):
    with tempfile.TemporaryDirectory(prefix="clickbench-attempt-") as scratch:
        result = Path(scratch) / "result"
        command = [
            sys.executable, "-m", "test_workloads.clickbench.clickbench_hot_run",
            str(database), device, native_mode, role, str(query.qid), str(result), query.sql,
        ]
        try:
            completed = subprocess.run(command, timeout=_ATTEMPT_TIMEOUT_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            return None, "query worker timed out"
        if completed.returncode or not result.is_file():
            return None, f"query worker failed (exit {completed.returncode})"
        # The private directory and the worker are owned by this benchmark.
        with result.open("rb") as stream:
            return pickle.load(stream)


def _check_attempt(measured, error, role, query, oracle, description, rows):
    if measured is None:
        return {"seconds": None, "oracle_ok": False, "detail": error, "status": {}}
    elapsed, columns, candidate, status = measured
    valid, detail = bench._compare_with_oracle(
        "clickbench",
        query.qid,
        columns,
        candidate,
        description,
        rows,
        oracle_connection=oracle,
        query_sql=query.sql,
    )
    if role == "native":
        requirement = bench._runner_requirement_error(
            selected_engine=status["selected_engine"],
            support_code=status["support_code"],
            native_physical_children=status["native_physical_children"],
            fallback_delta=status["cpu_fallback_executions"],
            require_native=True,
        )
        if requirement is not None:
            valid, detail = False, requirement
    valid = valid and math.isfinite(elapsed) and elapsed >= 0
    return {
        "seconds": elapsed if valid else None,
        "oracle_ok": valid,
        "detail": detail,
        "status": status,
    }


def _hot_seconds(attempts):
    second, third = (attempts[index]["seconds"] for index in (1, 2))
    if second is None or third is None:
        return None
    return min(second, third)


def run_hot_benchmark(arguments: Any, device: str) -> int:
    database = Path(arguments.database).expanduser().resolve()
    cache_reset = arguments.hot_cache_reset
    if cache_reset == "system" and not os.access("/proc/sys/vm/drop_caches", os.W_OK):
        raise RuntimeError(
            "System cache reset requires writable /proc/sys/vm/drop_caches. "
            "Use --hot-cache-reset database for a separately labeled file-cache approximation."
        )
    rows = bench._clickbench_row_count(database)
    if arguments.rows is not None and rows != arguments.rows:
        raise ValueError(f"database has {rows:,} rows, expected {arguments.rows:,}")
    bench._configure_full_scale_native_capacities(rows)
    bench._validate_gpu_health(device)
    queries = bench._select_queries(_leaderboard_queries(), arguments.queries)
    results = []
    print(
        f"clickbench-hot rows={rows} queries={len(queries)} device={device} "
        f"threads={bench.MAX_CPU_CORES} memory_limit={bench.DUCKDB_MEMORY_LIMIT} "
        f"cache_reset={cache_reset}",
        flush=True,
    )
    for query in queries:
        roles = ("duckdb", "native") if query.qid % 2 else ("native", "duckdb")
        samples = {}
        for role in roles:
            _reset_cache(database, cache_reset)
            samples[role] = [
                _attempt(database, device, arguments.native_mode, role, query)
                for _ in range(_ATTEMPTS)
            ]

        with contextlib.closing(bench._DuckDBExecutor(database)) as baseline:
            oracle = baseline.connection
            cursor = oracle.execute(query.sql)
            description = tuple(cursor.description)
            expected = tuple(cursor.fetchall())
            attempts = {
                role: [
                    _check_attempt(measured, error, role, query, oracle, description, expected)
                    for measured, error in samples[role]
                ]
                for role in roles
            }
        hot = {role: _hot_seconds(attempts[role]) for role in roles}
        result = {"qid": query.qid, "sql": query.sql, "hot_seconds": hot, "attempts": attempts}
        results.append(result)
        print(f"Q{query.qid:02} {json.dumps(hot)}", flush=True)

    comparable = [r["hot_seconds"] for r in results if None not in r["hot_seconds"].values()]
    wins = sum(sample["native"] < sample["duckdb"] for sample in comparable)
    # The dashboard applies a 10ms shift and a geometric mean. For this
    # two-engine comparison the common per-query baseline cancels in the ratio.
    comparable_ratio = math.exp(_mean_log_ratio(comparable)) if comparable else None
    ratio = comparable_ratio if len(comparable) == len(queries) else None
    report = {
        "method": "clickbench_hot_min_of_attempts_2_and_3",
        "cache_reset": cache_reset,
        "process_scope": "fresh_embedded_process_per_attempt",
        "timing_scope": "sql_execution_to_python_rows_excluding_process_setup",
        "rows": rows,
        "device": device,
        "duckdb_version": bench.duckdb.__version__,
        "threads": bench.MAX_CPU_CORES,
        "memory_limit": bench.DUCKDB_MEMORY_LIMIT,
        "comparable_queries": len(comparable),
        "native_wins": wins,
        "native_to_duckdb_shifted_geomean": ratio,
        "comparable_shifted_geomean": comparable_ratio,
        "results": results,
    }
    if arguments.results_json:
        bench._write_json_atomic(arguments.results_json, report)
    print(f"native_wins={wins}/{len(comparable)} native_to_duckdb={ratio}", flush=True)
    return int(len(comparable) != len(queries))


def _mean_log_ratio(samples):
    return math.fsum(
        math.log((0.010 + sample["native"]) / (0.010 + sample["duckdb"]))
        for sample in samples
    ) / len(samples)


if __name__ == "__main__":
    _measure_child(*sys.argv[1:])
