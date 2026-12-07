"""Command-line interface for executing user SQL through TQEX."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

from .connection import FUSION_VALUES, MODE_VALUES, connect


def _read_sql(query: str | None, file_path: str | None) -> str:
    if query is not None:
        return query
    if file_path == "-":
        return sys.stdin.read()
    return Path(file_path).read_text(encoding="utf-8")


def _cell(value) -> str:
    return "NULL" if value is None else str(value)


def _write_csv(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)


def _write_json(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    payload = [dict(zip(headers, row)) for row in rows]
    json.dump(payload, sys.stdout, default=str, ensure_ascii=False)
    sys.stdout.write("\n")


def _write_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    rendered = [[_cell(value) for value in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in rendered:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    print(" | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rendered:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def _run_sql(arguments: argparse.Namespace) -> int:
    sql = _read_sql(arguments.query, arguments.file)
    with connect(
        arguments.database,
        mode=arguments.mode,
        device=arguments.device,
        require_native=arguments.require_native,
        fusion=arguments.fusion,
        cpu_threads=arguments.cpu_threads,
        read_only=arguments.read_only,
        memory_limit=arguments.memory_limit,
        temp_directory=arguments.temp_directory,
        extension_path=arguments.extension,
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
            status_payload = connection.status()
            try:
                storage = connection.storage_stats()
            except Exception:
                storage = {}
            for key in ("storage_backend", "io_transport", "rg_pruned", "rg_loaded"):
                if key in storage:
                    status_payload[key] = storage[key]
            print(json.dumps(status_payload, default=str, ensure_ascii=False), file=sys.stderr)
    return 0


def _default_prog() -> str:
    invoked = Path(sys.argv[0]).name if sys.argv else "tqex"
    return invoked if invoked in {"tenzza", "tqex"} else "tqex"


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog or _default_prog())
    subparsers = parser.add_subparsers(dest="command", required=True)
    sql_parser = subparsers.add_parser("sql", help="execute SQL or a SQL file")
    sql_parser.add_argument("--database", default=":memory:")
    sql_parser.add_argument("--mode", choices=MODE_VALUES, default="auto")
    sql_parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    sql_parser.add_argument("--require-native", action="store_true")
    sql_parser.add_argument(
        "--fusion",
        choices=FUSION_VALUES,
        default="auto",
        help="fixed-width WHERE/SELECT fusion policy",
    )
    sql_parser.add_argument(
        "--read-only",
        action="store_true",
        help="open the database read-only (enables safe resident scan reuse)",
    )
    sql_parser.add_argument(
        "--cpu-threads",
        type=int,
        default=8,
        help="CPU thread cap (1-8; default 8)",
    )
    sql_parser.add_argument(
        "--memory-limit",
        default="6GB",
        help="per-connection DuckDB memory limit (default 6GB)",
    )
    sql_parser.add_argument(
        "--temp-directory",
        default=None,
        help="DuckDB spill directory",
    )
    sql_parser.add_argument("--extension", default=None)
    sql_parser.add_argument("--format", choices=("table", "csv", "json"), default="table")
    sql_parser.add_argument("--show-status", action="store_true")
    source = sql_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--query")
    source.add_argument("--file", help="UTF-8 SQL file, or - for stdin")
    sql_parser.set_defaults(handler=_run_sql)
    return parser


_GPU_UNAVAILABLE_MARKERS = (
    "gpu_implementation_unavailable",
    "backend_unavailable",
    "tqex-gpu cannot use",
    "cuda",
    "rocm",
    "hip",
    "no gpu",
    "gpu device",
)


def _is_gpu_unavailable_error(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _GPU_UNAVAILABLE_MARKERS)


def _format_cli_error(arguments: argparse.Namespace, exception: Exception) -> str:
    message = str(exception).strip()
    if (
        getattr(arguments, "mode", None) in ("tqex-gpu", "gpu")
        and _is_gpu_unavailable_error(message)
        and "--mode tqex-hybrid --device cpu" not in message
    ):
        return (
            f"{message}\n"
            "tqex: hint: `--mode tqex-gpu` requires an available GPU device. "
            "Use `--mode tqex-hybrid --device cpu` for native CPU execution "
            "or `--mode auto` to allow DuckDB fallback."
        )
    return message


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        return arguments.handler(arguments)
    except Exception as exception:  # noqa: BLE001 - CLI boundary renders the underlying error
        print(f"tqex: {_format_cli_error(arguments, exception)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
