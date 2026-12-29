"""Command-line interface for executing standard SQL through TenzzaDB."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Iterable, Sequence

from ._probe import default_cpu_threads
from .connection import (
    DEFAULT_MEMORY_LIMIT,
    FUSION_VALUES,
    MODE_VALUES,
    SCHEDULER_VALUES,
    STORAGE_STATS_COLUMNS,
    connect,
    normalize_mode,
    scheduler_stats as fetch_scheduler_stats,
    status as fetch_status,
    storage_stats as fetch_storage_stats,
)


def _resolve_sql_text(
    query: str | None,
    file_path: str | None,
    positional_sql: str | None,
) -> str:
    sources = [
        source
        for source in (query, file_path, positional_sql)
        if source is not None
    ]
    if not sources:
        raise ValueError("one of --query, --file, or a positional SQL query is required")
    if len(sources) > 1:
        raise ValueError("specify only one of --query, --file, or positional SQL query")
    if query is not None:
        return query
    if positional_sql is not None:
        return positional_sql
    assert file_path is not None
    if file_path == "-":
        return sys.stdin.read()
    return Path(file_path).read_text(encoding="utf-8")


def _cell(value: object) -> str:
    return "NULL" if value is None else str(value)


def _write_csv(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    if not headers:
        return
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)


def _json_headers(headers: Sequence[str]) -> list[str]:
    # Reserve every original name before assigning suffixes to duplicates.
    reserved = set(headers)
    next_suffix: dict[str, int] = {}
    names = []
    for name in headers:
        if name not in next_suffix:
            names.append(name)
            next_suffix[name] = 1
            continue
        suffix = next_suffix[name]
        while f"{name}_{suffix}" in reserved:
            suffix += 1
        alias = f"{name}_{suffix}"
        next_suffix[name] = suffix + 1
        reserved.add(alias)
        names.append(alias)
    return names


def _json_value(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else str(value)
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {_json_value(key): _json_value(item) for key, item in value.items()}
    return value


def _write_json(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    names = _json_headers(headers)
    payload = [dict(zip(names, map(_json_value, row), strict=True)) for row in rows]
    json.dump(payload, sys.stdout, default=str, ensure_ascii=False, allow_nan=False)
    sys.stdout.write("\n")


def _write_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    if not headers:
        return
    rendered = [[_cell(value) for value in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in rendered:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    print(" | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rendered:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def _build_status_payload(connection) -> dict[str, object]:
    payload: dict[str, object] = dict(fetch_status(connection))
    try:
        storage = fetch_storage_stats(connection)
    except Exception:
        storage = {}
    for key in STORAGE_STATS_COLUMNS:
        if key in storage:
            payload[key] = storage[key]
    for key, value in storage.items():
        payload.setdefault(key, value)
    try:
        sched = fetch_scheduler_stats(connection)
    except Exception as exc:
        if "invalid tenzza_scheduler" in str(exc).lower():
            raise
        sched = None
    if sched is not None:
        payload["scheduler_policy"] = sched["scheduler_policy"]
        payload["active_scheduler"] = sched["active_scheduler"]
        payload["gpu_scheduler_waves_executed"] = sched["waves_executed"]
        payload["gpu_scheduler_subpages_read"] = sched["subpages_read"]
        payload["gpu_scheduler_subpages_skipped"] = sched["subpages_skipped"]
        payload["gpu_scheduler_coalesced_ios"] = sched["coalesced_ios"]
        payload["gpu_scheduler_spill_bytes"] = sched["spill_bytes"]
        payload["gpu_scheduler_unspill_bytes"] = sched["unspill_bytes"]
        payload["gpu_scheduler_io_transport"] = sched["io_transport"]
    return payload


def _run_sql(arguments: argparse.Namespace) -> int:
    sql = _resolve_sql_text(arguments.query, arguments.file, arguments.sql)
    with connect(
        arguments.database,
        mode=arguments.mode,
        device=arguments.device,
        required=arguments.required,
        fusion=arguments.fusion,
        scheduler=arguments.scheduler,
        cpu_threads=arguments.cpu_threads,
        read_only=arguments.read_only,
        memory_limit=arguments.memory_limit,
        temp_directory=arguments.temp_directory,
        extension_path=arguments.extension,
        engine_library=arguments.engine_library,
    ) as connection:
        cursor = connection.execute(sql)
        headers = [item[0] for item in cursor.description] if cursor.description else []
        rows = cursor.fetchall() if headers else []
        if arguments.format == "json":
            _write_json(headers, rows)
        elif arguments.format == "csv":
            _write_csv(headers, rows)
        else:
            _write_table(headers, rows)
        if arguments.show_status:
            status_payload = _build_status_payload(connection)
            print(
                json.dumps(status_payload, default=str, ensure_ascii=False),
                file=sys.stderr,
            )
    return 0


def _dynamic_default_cpu_threads() -> int | None:
    try:
        return default_cpu_threads()
    except ValueError:
        return None


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog or "tenzza")
    subparsers = parser.add_subparsers(dest="command", required=True)
    sql_parser = subparsers.add_parser("sql", help="execute SQL or a SQL file")
    sql_parser.add_argument(
        "--database",
        "--db",
        dest="database",
        default=":memory:",
        help="DuckDB database path (default: :memory:)",
    )
    sql_parser.add_argument(
        "--mode",
        choices=MODE_VALUES,
        default="auto",
        help="execution mode: auto (default), duckdb, or gpu",
    )
    sql_parser.add_argument(
        "--device",
        default="auto",
        help="target device: auto (default), cpu, gpu, cuda:N, or gpu:N",
    )
    sql_parser.add_argument(
        "--required",
        "--require-native",
        dest="required",
        action="store_true",
        help="fail closed if the query cannot execute natively on GPU",
    )
    sql_parser.add_argument(
        "--fusion",
        choices=FUSION_VALUES,
        default="auto",
        help="expression fusion policy: auto (default), on, or off",
    )
    sql_parser.add_argument(
        "--scheduler",
        choices=SCHEDULER_VALUES,
        default=None,
        help="dual-scheduler policy: auto | cpu | gpu (default: inherit TENZZA_SCHEDULER or auto)",
    )
    sql_parser.add_argument(
        "--read-only",
        action="store_true",
        help="open the database read-only (enables safe resident scan reuse)",
    )
    detected_threads = _dynamic_default_cpu_threads()
    threads_desc = (
        f"CPU thread count (>= 1; default: {detected_threads} from TENZZA_MAX_CPU_THREADS / host CPUs)"
        if detected_threads is not None
        else "CPU thread count (>= 1; default: TENZZA_MAX_CPU_THREADS or host CPU count)"
    )
    sql_parser.add_argument(
        "--cpu-threads",
        type=int,
        default=detected_threads,
        help=threads_desc,
    )
    sql_parser.add_argument(
        "--memory-limit",
        default=DEFAULT_MEMORY_LIMIT,
        help=f"per-connection DuckDB memory limit (default: {DEFAULT_MEMORY_LIMIT})",
    )
    sql_parser.add_argument(
        "--temp-directory",
        default=None,
        help="DuckDB spill directory",
    )
    sql_parser.add_argument(
        "--extension",
        default=None,
        help="explicit path to tenzza.duckdb_extension",
    )
    sql_parser.add_argument(
        "--engine-library",
        default=None,
        help="explicit path to libtenzza_engine shared library",
    )
    sql_parser.add_argument(
        "--format",
        choices=("table", "csv", "json"),
        default="table",
        help="result output format: table (default), csv, or json",
    )
    sql_parser.add_argument(
        "--show-status",
        action="store_true",
        help="emit JSON execution status (26-col), storage stats (9-col), and scheduler stats to stderr",
    )
    source = sql_parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--query", default=None, help="inline SQL query string")
    source.add_argument("--file", default=None, help="UTF-8 SQL file, or - for stdin")
    sql_parser.add_argument(
        "sql",
        nargs="?",
        default=None,
        help="optional positional SQL query (alternative to --query / --file)",
    )
    sql_parser.set_defaults(handler=_run_sql)
    return parser


_GPU_UNAVAILABLE_MARKERS = (
    "gpu_implementation_unavailable",
    "backend_unavailable",
    "mode 'gpu' requires",
    "requires an available gpu",
    "device unavailable",
    "no gpu",
    "gpu device",
    "cuda",
    "rocm",
    "hip",
    "metal",
)


def _is_gpu_unavailable_error(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _GPU_UNAVAILABLE_MARKERS)


def _has_recovery_hint(message: str) -> bool:
    return "--mode auto" in message or "tenzza_execution_mode='auto'" in message


def _format_cli_error(arguments: argparse.Namespace, exception: Exception) -> str:
    message = str(exception).strip()
    if isinstance(exception, FileNotFoundError) or _has_recovery_hint(message):
        return message

    mode_val = getattr(arguments, "mode", None)
    try:
        is_gpu_mode = mode_val is not None and normalize_mode(mode_val) == "gpu"
    except ValueError:
        is_gpu_mode = False
    is_required = bool(getattr(arguments, "required", False))

    if is_gpu_mode and _is_gpu_unavailable_error(message):
        return (
            f"{message}\n"
            "tenzza: hint: `--mode gpu` requires an available GPU device. "
            "Use `--mode auto` (or `SET tenzza_execution_mode='auto'`) to allow "
            "automatic DuckDB CPU fallback, or `--mode duckdb` for CPU-only execution."
        )
    if is_gpu_mode or is_required:
        return (
            f"{message}\n"
            "tenzza: hint: strict GPU execution (`--mode gpu` / `--required`) failed closed "
            "for this query. Re-run with `--mode auto` (or `SET tenzza_execution_mode='auto'` "
            "and `SET tenzza_required=false`) to allow automatic DuckDB CPU fallback."
        )
    return message


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "sql":
        provided = sum(
            item is not None
            for item in (arguments.query, arguments.file, arguments.sql)
        )
        if provided == 0:
            parser.error("one of --query, --file, or a positional SQL query is required")
        if provided > 1:
            parser.error("specify only one of --query, --file, or positional SQL query")
    try:
        return arguments.handler(arguments)
    except Exception as exception:  # noqa: BLE001 - CLI boundary renders the underlying error
        print(f"tenzza: {_format_cli_error(arguments, exception)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
