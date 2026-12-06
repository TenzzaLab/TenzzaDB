"""Run a bounded large-scale DuckDB CPU versus current-native diagnostic.

This entry point intentionally does not construct or execute the historical
master/Python baseline.  It is useful for ClickBench 10M and TPC-H SF10
diagnosis, but its output is not an acceptance result.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import duckdb

from test_workloads.clickbench.clickbench_helpers import _validated_cpu_threads
from test_workloads.clickbench.benchmark_native_vs_duckdb import (
    DUCKDB_MEMORY_LIMIT,
    MAX_CPU_CORES,
    TIMING_SCOPE,
    QuerySpec,
    RunnerOutcome,
    _compare_with_oracle,
    _DuckDBExecutor,
    _duckdb_temp_directory,
    _memory_limit_bytes,
    _pure_gpu_residency_error,
    _resolve_device,
    _runner_requirement_error,
    _run_samples,
    _select_queries,
    _summarize_samples,
    _TqexSqlExecutor,
    _validate_gpu_health,
    _write_json_atomic,
)
from test_workloads.clickbench.info.sqls import sqls as clickbench_sqls


def _load_queries(workload: str) -> list[QuerySpec]:
    if workload == "clickbench":
        return [
            QuerySpec(qid=index + 1, sql=sql)
            for index, sql in enumerate(clickbench_sqls)
        ]
    if workload == "tpch":
        from test_workloads.tpch.queries import load_tpch_queries

        return [
            QuerySpec(qid=query.qid, sql=query.sql)
            for query in load_tpch_queries()
        ]
    raise ValueError(f"unsupported workload: {workload}")


DEFAULT_WARMUPS = 1
DEFAULT_RUNS = 3
REPORT_KIND = "large_scale_diagnostic"
RUNNER_SCHEDULE = "per_query_alternating_sequential"
TPCH_EXACT_SCALE_TABLES = {
    "customer": 150_000,
    "orders": 1_500_000,
    "part": 200_000,
    "partsupp": 800_000,
    "supplier": 10_000,
}
TPCH_STATIC_TABLES = {"nation": 25, "region": 5}


@dataclass(frozen=True)
class ScaleEvidence:
    requested_rows: int | None
    observed_rows: int | None
    requested_scale_factor: float | None
    observed_scale_factor: float | None
    table_rows: dict[str, int]


@dataclass
class DiagnosticQueryResult:
    qid: int
    sql: str
    runner_order: list[str]
    oracle_row_count: int
    oracle_schema: list[str]
    oracle_status: str
    oracle_detail: str
    duckdb: RunnerOutcome
    native: RunnerOutcome
    duckdb_ms: float | None
    native_ms: float | None
    speedup_vs_duckdb: float | None
    timing_valid: bool
    status: str
    detail: str


@dataclass
class DiagnosticReport:
    schema_version: int
    report_kind: str
    diagnostic_not_acceptance: bool
    acceptance: bool
    workload: str
    database: str
    rows: int | None
    scale_factor: float | None
    scale_evidence: ScaleEvidence
    query_count: int
    queries_selector: str
    native_mode: str
    device: str
    require_native: bool
    legacy_baseline: str
    duckdb_baseline: str
    oracle: str
    runner_schedule: str
    timing_scope: str
    cuda_synchronized: bool
    warmups: int
    runs: int
    max_cpu_cores: int
    duckdb_memory_limit: str
    observed_duckdb_threads: int
    observed_native_threads: int
    observed_oracle_threads: int
    observed_duckdb_memory_limit: str
    observed_native_memory_limit: str
    observed_oracle_memory_limit: str
    database_access: str
    results: list[DiagnosticQueryResult]

    @property
    def passed(self) -> bool:
        return bool(self.results) and all(result.status == "PASS" for result in self.results)


def _exact_table_count(connection: duckdb.DuckDBPyConnection, table_name: str) -> int:
    return int(connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])


def _inspect_scale(
    connection: duckdb.DuckDBPyConnection,
    *,
    workload: str,
    rows: int | None,
    scale_factor: float | None,
) -> ScaleEvidence:
    """Prove the requested scale from exact table counts on the input database."""

    if workload == "clickbench":
        if rows is None or rows <= 0:
            raise ValueError("ClickBench diagnostics require --rows greater than zero")
        if scale_factor is not None:
            raise ValueError("ClickBench diagnostics use --rows, not --scale-factor")
        observed_rows = _exact_table_count(connection, "hits")
        if observed_rows != rows:
            raise ValueError(
                f"--rows={rows:,} does not match exact hits count {observed_rows:,}"
            )
        return ScaleEvidence(rows, observed_rows, None, None, {"hits": observed_rows})

    if workload != "tpch":
        raise ValueError(f"unsupported workload: {workload}")
    if rows is not None:
        raise ValueError("TPC-H diagnostics use --scale-factor, not --rows")
    if scale_factor is None or not math.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("TPC-H diagnostics require a finite --scale-factor greater than zero")

    expected_counts = {
        table_name: int(round(base_rows * scale_factor))
        for table_name, base_rows in TPCH_EXACT_SCALE_TABLES.items()
    }
    expected_counts.update(TPCH_STATIC_TABLES)
    table_rows: dict[str, int] = {}
    mismatches: list[str] = []
    for table_name, expected in expected_counts.items():
        observed = _exact_table_count(connection, table_name)
        table_rows[table_name] = observed
        if observed != expected:
            mismatches.append(
                f"{table_name}: observed={observed:,}, expected={expected:,}"
            )
    if mismatches:
        raise ValueError(
            f"database does not prove TPC-H SF{scale_factor:g}: " + "; ".join(mismatches)
        )
    return ScaleEvidence(None, None, scale_factor, scale_factor, table_rows)


def _open_oracle(database_path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(
        str(database_path),
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": _validated_cpu_threads(MAX_CPU_CORES),
            "memory_limit": DUCKDB_MEMORY_LIMIT,
            # DuckDB requires concurrent connections to one file to use the
            # same configuration.  This is still an independent connection;
            # it merely shares the bounded spill directory with both runners.
            "temp_directory": _duckdb_temp_directory("shared"),
        },
    )


def _observe_oracle_resources(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[int, str]:
    threads = int(connection.execute("SELECT current_setting('threads')").fetchone()[0])
    memory_limit = str(
        connection.execute("SELECT current_setting('memory_limit')").fetchone()[0]
    )
    return threads, memory_limit


def _validate_observed_resources(
    *,
    threads: dict[str, int | None],
    memory_limits: dict[str, str | None],
) -> None:
    for owner, observed in threads.items():
        if observed is None or not 1 <= observed <= MAX_CPU_CORES:
            raise RuntimeError(
                f"{owner} reports {observed!r} CPU threads; expected 1..{MAX_CPU_CORES}"
            )
    configured_memory_bytes = _memory_limit_bytes(DUCKDB_MEMORY_LIMIT)
    for owner, observed in memory_limits.items():
        if not observed:
            raise RuntimeError(f"{owner} memory-limit observation is missing")
        try:
            observed_bytes = _memory_limit_bytes(observed)
        except ValueError as exception:
            raise RuntimeError(
                f"{owner} reports an invalid memory limit: {observed!r}"
            ) from exception
        if observed_bytes > configured_memory_bytes:
            raise RuntimeError(
                f"{owner} reports memory_limit={observed}; expected <= {DUCKDB_MEMORY_LIMIT}"
            )


def _normalize_native_mode(native_mode: str) -> str:
    if native_mode == "hybrid":
        return "tqex-hybrid"
    if native_mode not in ("tqex-gpu", "tqex-hybrid"):
        raise ValueError("native_mode must be tqex-gpu or tqex-hybrid")
    return native_mode


def _positive_median_seconds(outcome: RunnerOutcome) -> float | None:
    if outcome.median is None or not math.isfinite(outcome.median) or outcome.median <= 0:
        return None
    return outcome.median


def run_diagnostic(
    *,
    workload: str,
    database: str | os.PathLike[str],
    rows: int | None,
    scale_factor: float | None,
    queries: str,
    native_mode: str,
    device: str,
    warmups: int,
    runs: int,
    require_native: bool,
) -> DiagnosticReport:
    if warmups < 0:
        raise ValueError("warmups must be >= 0")
    if runs < 1:
        raise ValueError("runs must be >= 1")
    if workload not in ("clickbench", "tpch"):
        raise ValueError(f"unsupported workload: {workload}")
    native_mode = _normalize_native_mode(native_mode)
    device = _resolve_device(device)
    _validate_gpu_health(device)

    database_path = Path(database).expanduser().resolve()
    selected_queries = _select_queries(_load_queries(workload), queries)
    if not selected_queries:
        raise ValueError("query selector did not select any queries")

    startup = contextlib.ExitStack()
    try:
        oracle = _open_oracle(database_path)
        startup.callback(oracle.close)
        scale_evidence = _inspect_scale(
            oracle,
            workload=workload,
            rows=rows,
            scale_factor=scale_factor,
        )
        observed_oracle_threads, observed_oracle_memory = _observe_oracle_resources(
            oracle
        )

        duckdb_executor = _DuckDBExecutor(database_path)
        startup.callback(duckdb_executor.close)
        native_executor = _TqexSqlExecutor(
            database_path=database_path,
            mode=native_mode,
            device=device,
            require_native=require_native,
        )
        startup.callback(native_executor.close)

        observed_duckdb_threads = duckdb_executor.duckdb_threads()
        observed_native_threads = native_executor.duckdb_threads()
        observed_duckdb_memory = duckdb_executor.duckdb_memory_limit()
        observed_native_memory = native_executor.duckdb_memory_limit()
        _validate_observed_resources(
            threads={
                "timed DuckDB baseline": observed_duckdb_threads,
                "native planner DuckDB": observed_native_threads,
                "independent oracle DuckDB": observed_oracle_threads,
            },
            memory_limits={
                "timed DuckDB baseline": observed_duckdb_memory,
                "native planner DuckDB": observed_native_memory,
                "independent oracle DuckDB": observed_oracle_memory,
            },
        )
        cleanup = startup.pop_all()
    except Exception:
        startup.close()
        raise

    results: list[DiagnosticQueryResult] = []
    try:
        for query_index, query in enumerate(selected_queries):
            oracle_description: Sequence[tuple[Any, ...]] = []
            oracle_rows: tuple[tuple[Any, ...], ...] = tuple()
            oracle_error = ""
            try:
                oracle_cursor = oracle.execute(query.sql)
                oracle_description = tuple(oracle_cursor.description)
                oracle_rows = tuple(oracle_cursor.fetchall())
            except Exception as exception:  # noqa: BLE001 - isolate each diagnostic query
                oracle_error = f"{type(exception).__name__}: {exception}"

            runner_order = (
                ["duckdb", "native"]
                if query_index % 2 == 0
                else ["native", "duckdb"]
            )
            executors = {"duckdb": duckdb_executor, "native": native_executor}
            runner_outputs = {}
            for runner_name in runner_order:
                runner_outputs[runner_name] = _run_samples(
                    executors[runner_name],
                    qid=query.qid,
                    sql=query.sql,
                    warmups=warmups,
                    runs=runs,
                )

            duckdb_samples, duckdb_columns, duckdb_rows, duckdb_status, duckdb_error = (
                runner_outputs["duckdb"]
            )
            native_samples, native_columns, native_rows, native_status, native_error = (
                runner_outputs["native"]
            )
            duckdb_summary = _summarize_samples(
                duckdb_samples, len(duckdb_rows), duckdb_status
            )
            native_summary = _summarize_samples(
                native_samples, len(native_rows), native_status
            )

            comparisons: dict[str, tuple[bool, str]] = {}
            for runner_name, columns, candidate_rows, runner_error in (
                ("duckdb", duckdb_columns, duckdb_rows, duckdb_error),
                ("native", native_columns, native_rows, native_error),
            ):
                if oracle_error:
                    comparisons[runner_name] = (False, f"oracle failed: {oracle_error}")
                elif runner_error:
                    comparisons[runner_name] = (
                        False,
                        f"{runner_name} failed: {runner_error}",
                    )
                else:
                    comparisons[runner_name] = _compare_with_oracle(
                        workload,
                        query.qid,
                        columns,
                        candidate_rows,
                        oracle_description,
                        oracle_rows,
                        oracle_connection=oracle,
                    )

            duckdb_ok, duckdb_detail = comparisons["duckdb"]
            native_ok, native_detail = comparisons["native"]
            requirement_error = _runner_requirement_error(
                selected_engine=native_summary.selected_engine,
                support_code=native_summary.support_code,
                native_physical_children=native_summary.native_physical_children,
                fallback_delta=native_summary.cpu_fallback_executions,
                require_native=require_native,
            )
            residency_error = None
            if device.startswith("cuda:"):
                residency_error = _pure_gpu_residency_error(
                    native_mode, native_summary
                )

            duckdb_median = _positive_median_seconds(duckdb_summary)
            native_median = _positive_median_seconds(native_summary)
            speedup_vs_duckdb = (
                duckdb_median / native_median
                if duckdb_median is not None and native_median is not None
                else None
            )
            timing_valid = (
                duckdb_median is not None
                and native_median is not None
                and residency_error is None
            )

            detail_parts: list[str] = []
            if oracle_error:
                detail_parts.append(f"oracle failed: {oracle_error}")
            if duckdb_error:
                detail_parts.append(f"DuckDB failed: {duckdb_error}")
            elif not duckdb_ok and not oracle_error:
                detail_parts.append(f"DuckDB oracle mismatch: {duckdb_detail}")
            if native_error:
                detail_parts.append(f"native failed: {native_error}")
            elif not native_ok and not oracle_error:
                detail_parts.append(f"native oracle mismatch: {native_detail}")
            if requirement_error:
                detail_parts.append(requirement_error)
            if residency_error:
                detail_parts.append(residency_error)
            if not timing_valid and not duckdb_error and not native_error and not residency_error:
                detail_parts.append("DuckDB/native positive finite median is missing")
            if speedup_vs_duckdb is not None:
                detail_parts.append(
                    f"diagnostic speedup_vs_duckdb={speedup_vs_duckdb:.3f}; no acceptance gate"
                )

            passed = (
                duckdb_ok
                and native_ok
                and not oracle_error
                and not duckdb_error
                and not native_error
                and requirement_error is None
                and timing_valid
            )
            results.append(
                DiagnosticQueryResult(
                    qid=query.qid,
                    sql=query.sql,
                    runner_order=runner_order,
                    oracle_row_count=len(oracle_rows),
                    oracle_schema=[str(column[0]) for column in oracle_description],
                    oracle_status="PASS" if duckdb_ok and native_ok else "FAIL",
                    oracle_detail=(
                        f"DuckDB: {duckdb_detail}; native: {native_detail}"
                    ),
                    duckdb=duckdb_summary,
                    native=native_summary,
                    duckdb_ms=duckdb_median * 1000.0 if duckdb_median is not None else None,
                    native_ms=native_median * 1000.0 if native_median is not None else None,
                    speedup_vs_duckdb=speedup_vs_duckdb,
                    timing_valid=timing_valid,
                    status="PASS" if passed else "FAIL",
                    detail="; ".join(detail_parts),
                )
            )
    finally:
        cleanup.close()

    return DiagnosticReport(
        schema_version=1,
        report_kind=REPORT_KIND,
        diagnostic_not_acceptance=True,
        acceptance=False,
        workload=workload,
        database=str(database_path),
        rows=scale_evidence.observed_rows,
        scale_factor=scale_evidence.observed_scale_factor,
        scale_evidence=scale_evidence,
        query_count=len(results),
        queries_selector=queries,
        native_mode=native_mode,
        device=device,
        require_native=require_native,
        legacy_baseline="not_run",
        duckdb_baseline=f"duckdb-{duckdb.__version__}-cpu",
        oracle="independent_duckdb_cpu_connection",
        runner_schedule=RUNNER_SCHEDULE,
        timing_scope=TIMING_SCOPE,
        cuda_synchronized=device.startswith("cuda:"),
        warmups=warmups,
        runs=runs,
        max_cpu_cores=MAX_CPU_CORES,
        duckdb_memory_limit=DUCKDB_MEMORY_LIMIT,
        observed_duckdb_threads=int(observed_duckdb_threads),
        observed_native_threads=int(observed_native_threads),
        observed_oracle_threads=observed_oracle_threads,
        observed_duckdb_memory_limit=str(observed_duckdb_memory),
        observed_native_memory_limit=str(observed_native_memory),
        observed_oracle_memory_limit=observed_oracle_memory,
        database_access="read_only",
        results=results,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnostic-only large-scale DuckDB CPU versus current native benchmark; "
            "does not run the legacy master/Python baseline"
        )
    )
    parser.add_argument("--workload", choices=("clickbench", "tpch"), required=True)
    parser.add_argument("--database", required=True, help="Existing read-only DuckDB database")
    parser.add_argument("--rows", type=int, help="Required exact ClickBench hits row count")
    parser.add_argument(
        "--scale-factor",
        "--scale",
        dest="scale_factor",
        type=float,
        help="Required TPC-H scale factor proved from deterministic table counts",
    )
    parser.add_argument(
        "--queries",
        default="all",
        help="Comma-separated 1-based query ids, or 'all'",
    )
    parser.add_argument(
        "--native-mode",
        default="tqex-gpu",
        choices=("tqex-gpu", "tqex-hybrid", "hybrid"),
    )
    parser.add_argument(
        "--device",
        required=True,
        help="Current native device: cpu, cuda, gpu, or cuda:N",
    )
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument(
        "--require-native",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require childless current-native execution with zero fallback (default: true)",
    )
    parser.add_argument("--results-json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    report = run_diagnostic(
        workload=arguments.workload,
        database=arguments.database,
        rows=arguments.rows,
        scale_factor=arguments.scale_factor,
        queries=arguments.queries,
        native_mode=arguments.native_mode,
        device=arguments.device,
        warmups=arguments.warmups,
        runs=arguments.runs,
        require_native=arguments.require_native,
    )

    scale_label = (
        f"rows={report.rows:,}"
        if report.rows is not None
        else f"scale_factor={report.scale_factor:g}"
    )
    print(
        f"report_kind={report.report_kind} diagnostic_not_acceptance=true "
        f"acceptance=false legacy_baseline=not_run workload={report.workload} "
        f"database={report.database} {scale_label} native={report.native_mode} "
        f"device={report.device} require_native={str(report.require_native).lower()} "
        f"warmups={report.warmups} runs={report.runs} schedule={report.runner_schedule} "
        f"cpu_cores<={report.max_cpu_cores} memory_limit={report.duckdb_memory_limit}"
    )
    for result in report.results:
        speedup = (
            "-"
            if result.speedup_vs_duckdb is None
            else f"{result.speedup_vs_duckdb:.3f}"
        )
        print(
            f"Q{result.qid:02} {result.status} order={'->'.join(result.runner_order)} "
            f"duckdb_ms={result.duckdb_ms} native_ms={result.native_ms} "
            f"speedup_vs_duckdb={speedup} engine={result.native.selected_engine} "
            f"support={result.native.support_code} "
            f"children={result.native.native_physical_children} "
            f"fallbacks={result.native.cpu_fallback_executions} "
            f"scan_ns={result.native.native_scan_time_ns} "
            f"append_ns={result.native.native_append_time_ns} "
            f"compute_ns={result.native.native_compute_time_ns} "
            f"stage_cache={result.native.stage_scan_cache_bytes}/"
            f"{'hit' if result.native.stage_scan_cache_hit else 'miss'} "
            f"joined_cache={result.native.joined_result_cache_bytes}/"
            f"{'hit' if result.native.joined_result_cache_hit else 'miss'} "
            f"detail={result.detail}"
        )

    if arguments.results_json:
        _write_json_atomic(arguments.results_json, asdict(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
