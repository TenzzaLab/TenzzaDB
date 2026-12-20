"""Compare canonical TPC-H SQL results with a DuckDB oracle."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

import duckdb

import tenzza
from verification.core.oracle import read_status

from .queries import TpchQuery, load_tpch_queries

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DUCKDB_TEMP_ROOT = Path(tempfile.gettempdir()) / "tenzza-tpch-verify"
DUCKDB_MEMORY_LIMIT = "6GB"


def _spill_directory(role: str) -> str:
    path = (DUCKDB_TEMP_ROOT / role).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


@dataclass
class TpchVerificationResult:
    qid: int
    status: str
    detail: str
    elapsed: float
    selected_engine: str
    duckdb_fallbacks: int


def _value_equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, float) or isinstance(right, float):
        left_value = float(left)
        right_value = float(right)
        if math.isnan(left_value) or math.isnan(right_value):
            return math.isnan(left_value) and math.isnan(right_value)
        return math.isclose(left_value, right_value, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(left, Decimal) or isinstance(right, Decimal):
        return Decimal(left) == Decimal(right)
    return left == right


def _compare_materialized(
    oracle_description,
    oracle_rows,
    target_description,
    target_rows,
) -> tuple[bool, str]:
    if oracle_description != target_description:
        return False, f"schema differs: target={target_description}, oracle={oracle_description}"
    if len(oracle_rows) != len(target_rows):
        return False, f"row count differs: target={len(target_rows)}, oracle={len(oracle_rows)}"
    for row_index, (target_row, oracle_row) in enumerate(zip(target_rows, oracle_rows)):
        if len(target_row) != len(oracle_row):
            return False, f"column count differs at row {row_index}"
        for column_index, (target_value, oracle_value) in enumerate(zip(target_row, oracle_row)):
            if not _value_equal(target_value, oracle_value):
                return False, (
                    f"value differs at row {row_index}, column {column_index}: "
                    f"target={target_value!r}, oracle={oracle_value!r}"
                )
    return True, f"exact schema and {len(target_rows)} rows"


def _compare_results(oracle_cursor, target_cursor) -> tuple[bool, str]:
    return _compare_materialized(
        [(item[0], str(item[1])) for item in oracle_cursor.description],
        oracle_cursor.fetchall(),
        [(item[0], str(item[1])) for item in target_cursor.description],
        target_cursor.fetchall(),
    )


def _select_queries(queries: list[TpchQuery], selector: str) -> list[TpchQuery]:
    if selector == "all":
        return queries
    requested = {int(value) for value in selector.split(",")}
    available = {query.qid for query in queries}
    missing = requested - available
    if missing:
        raise ValueError(f"unknown TPC-H query ids: {sorted(missing)}")
    return [query for query in queries if query.qid in requested]


def verify_tpch(
    database_path: str | os.PathLike[str],
    *,
    mode: str,
    require_native: bool,
    device: str = "auto",
    queries: str = "all",
) -> list[TpchVerificationResult]:
    database = str(Path(database_path).expanduser().resolve())
    selected_queries = _select_queries(load_tpch_queries(), queries)
    oracle = duckdb.connect(
        database,
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": DUCKDB_MEMORY_LIMIT,
            "temp_directory": _spill_directory("shared"),
        },
    )
    target = None
    results: list[TpchVerificationResult] = []
    try:
        target = tenzza.connect(
            database,
            mode=mode,
            device=device,
            require_native=require_native,
            read_only=True,
            cpu_threads=4,
            memory_limit=DUCKDB_MEMORY_LIMIT,
            temp_directory=_spill_directory("shared"),
        )
        for query in selected_queries:
            started = time.perf_counter()
            before_fallbacks = (
                int(read_status(target)["cpu_fallback_executions"])
                if mode != "duckdb"
                else 0
            )
            try:
                oracle_cursor = oracle.execute(query.sql)
                oracle_description = [
                    (item[0], str(item[1])) for item in oracle_cursor.description
                ]
                oracle_rows = oracle_cursor.fetchall()
                del oracle_cursor
                target_cursor = target.execute(query.sql)
                target_description = [
                    (item[0], str(item[1])) for item in target_cursor.description
                ]
                target_rows = target_cursor.fetchall()
                matches, detail = _compare_materialized(
                    oracle_description,
                    oracle_rows,
                    target_description,
                    target_rows,
                )
                status = "PASS" if matches else "MISMATCH"
                # DuckDBPyConnection.execute returns the connection as the
                # cursor. Release these aliases before the status query so the
                # completed native source (and its resident-cache lock) can be
                # torn down deterministically.
                del target_cursor
            except Exception as exception:  # noqa: BLE001 - per-query verification record
                status = "FAIL"
                detail = f"{type(exception).__name__}: {exception}"
            elapsed = time.perf_counter() - started
            if mode == "duckdb":
                selected_engine = "duckdb"
                fallbacks = 0
            else:
                snapshot = read_status(target)
                selected_engine = snapshot["selected_engine"]
                fallbacks = int(snapshot["cpu_fallback_executions"]) - before_fallbacks
            results.append(
                TpchVerificationResult(
                    qid=query.qid,
                    status=status,
                    detail=detail,
                    elapsed=elapsed,
                    selected_engine=selected_engine,
                    duckdb_fallbacks=fallbacks,
                )
            )
    finally:
        if target is not None:
            target.close()
        oracle.close()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify canonical TPC-H SQL against DuckDB")
    parser.add_argument("--database", required=True)
    parser.add_argument("--mode", choices=tenzza.MODE_VALUES, default="gpu")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--queries", default="all")
    parser.add_argument("--results-json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    results = verify_tpch(
        arguments.database,
        mode=arguments.mode,
        device=arguments.device,
        require_native=arguments.require_native,
        queries=arguments.queries,
    )
    for result in results:
        print(f"Q{result.qid:02} {result.status:<8} {result.detail}")
    if arguments.results_json:
        Path(arguments.results_json).write_text(
            json.dumps([asdict(result) for result in results], indent=2),
            encoding="utf-8",
        )
    return 0 if all(result.status == "PASS" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
