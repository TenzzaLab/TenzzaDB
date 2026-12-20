"""Run canonical TPC-H SQL through one declared whole-query engine."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import tenzza
from verification.core.oracle import read_status

from .queries import TpchQuery, load_tpch_queries

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DUCKDB_TEMP_DIRECTORY = Path(tempfile.gettempdir()) / "tenzza-tpch-run"

@dataclass
class TpchRunResult:
    qid: int
    runtimes: list[float]
    rows: int
    selected_engine: str
    duckdb_fallbacks: int
    error: str


def _select_queries(queries: list[TpchQuery], selector: str) -> list[TpchQuery]:
    if selector == "all":
        return queries
    requested = {int(value) for value in selector.split(",")}
    missing = requested - {query.qid for query in queries}
    if missing:
        raise ValueError(f"unknown TPC-H query ids: {sorted(missing)}")
    return [query for query in queries if query.qid in requested]


def run_tpch(
    database_path: str | os.PathLike[str],
    *,
    mode: str,
    require_native: bool,
    device: str = "auto",
    queries: str = "all",
    runs: int = 3,
) -> list[TpchRunResult]:
    if runs < 1:
        raise ValueError("runs must be at least one")
    selected_queries = _select_queries(load_tpch_queries(), queries)
    connection = tenzza.connect(
        database_path,
        mode=mode,
        device=device,
        require_native=require_native,
        read_only=True,
        memory_limit="6GB",
        temp_directory=DUCKDB_TEMP_DIRECTORY,
    )
    results: list[TpchRunResult] = []
    try:
        for query in selected_queries:
            runtimes: list[float] = []
            row_count = 0
            error = ""
            before_fallbacks = (
                int(read_status(connection)["cpu_fallback_executions"])
                if mode != "duckdb"
                else 0
            )
            for _ in range(runs):
                started = time.perf_counter()
                try:
                    rows = connection.execute(query.sql).fetchall()
                    row_count = len(rows)
                    runtimes.append(time.perf_counter() - started)
                except Exception as exception:  # noqa: BLE001 - query-level benchmark record
                    error = f"{type(exception).__name__}: {exception}"
                    break
            if mode == "duckdb":
                selected_engine = "duckdb"
                fallbacks = 0
            else:
                snapshot = read_status(connection)
                selected_engine = snapshot["selected_engine"]
                fallbacks = int(snapshot["cpu_fallback_executions"]) - before_fallbacks
            results.append(
                TpchRunResult(
                    qid=query.qid,
                    runtimes=runtimes,
                    rows=row_count,
                    selected_engine=selected_engine,
                    duckdb_fallbacks=fallbacks,
                    error=error,
                )
            )
    finally:
        connection.close()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run canonical TPC-H SQL through TenzzaDB")
    parser.add_argument("--database", required=True)
    parser.add_argument("--mode", choices=tenzza.MODE_VALUES, default="duckdb")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--queries", default="all")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--results-json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    results = run_tpch(
        arguments.database,
        mode=arguments.mode,
        device=arguments.device,
        require_native=arguments.require_native,
        queries=arguments.queries,
        runs=arguments.runs,
    )
    for result in results:
        times = ", ".join(f"{runtime:.6f}" for runtime in result.runtimes) or "-"
        suffix = f" error={result.error}" if result.error else ""
        print(
            f"Q{result.qid:02} engine={result.selected_engine} rows={result.rows} "
            f"fallbacks={result.duckdb_fallbacks} runs=[{times}]{suffix}"
        )
    if arguments.results_json:
        Path(arguments.results_json).write_text(
            json.dumps([asdict(result) for result in results], indent=2),
            encoding="utf-8",
        )
    return 0 if all(not result.error for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
