"""Benchmark qualified WHERE/SELECT/aggregate fusion against the unfused path."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=5_000_000)
    parser.add_argument("--threshold", type=int, default=1_000_000)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def validate_arguments(arguments: argparse.Namespace) -> None:
    if arguments.rows <= 0:
        raise ValueError("--rows must be positive")
    if arguments.threshold < 0 or arguments.threshold >= arguments.rows:
        raise ValueError("--threshold must be in [0, rows)")
    if arguments.warmups < 1:
        raise ValueError("--warmups must be at least 1")
    if arguments.repeats < 3:
        raise ValueError("--repeats must be at least 3")
    if not 1 <= arguments.cpu_threads <= 8:
        raise ValueError("--cpu-threads must be between 1 and 8")


def status(connection) -> dict[str, object]:
    row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
    return dict(zip((item[0] for item in connection.description), row))


def run_benchmark(arguments: argparse.Namespace) -> dict[str, object]:
    validate_arguments(arguments)
    previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
    if arguments.native_library:
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(arguments.native_library.resolve())
    try:
        with tqex.connect(
            mode="duckdb",
            device="cpu",
            fusion="off",
            cpu_threads=arguments.cpu_threads,
            extension_path=arguments.extension,
        ) as connection:
            connection.execute(
                "CREATE TABLE fusion_bench AS "
                f"SELECT range::INTEGER AS a FROM range({arguments.rows})"
            )
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            query = (
                "SELECT SUM(a * 2 + 1) FROM fusion_bench "
                f"WHERE a >= {arguments.threshold}"
            )
            for policy in ("off", "auto"):
                connection.execute(f"SET tqex_expression_fusion='{policy}'")
                connection.execute(f"PREPARE fusion_{policy} AS {query}")
                for _ in range(arguments.warmups):
                    connection.execute(f"EXECUTE fusion_{policy}").fetchone()

            samples: dict[str, list[float]] = {"off": [], "auto": []}
            results: dict[str, object] = {}
            selected: dict[str, bool] = {}
            for iteration in range(arguments.repeats):
                order = ("off", "auto") if iteration % 2 == 0 else ("auto", "off")
                for policy in order:
                    started = time.perf_counter()
                    result = connection.execute(f"EXECUTE fusion_{policy}").fetchone()[0]
                    samples[policy].append(time.perf_counter() - started)
                    results[policy] = result
                    selected[policy] = bool(status(connection)["expression_fusion_selected"])

            if results["off"] != results["auto"]:
                raise AssertionError(
                    f"fusion result mismatch: off={results['off']!r}, auto={results['auto']!r}"
                )
            off_median = statistics.median(samples["off"])
            auto_median = statistics.median(samples["auto"])
            return {
                "schema_version": 1,
                "workload": "filtered affine projection plus linear aggregate",
                "rows": arguments.rows,
                "threshold": arguments.threshold,
                "query": query,
                "cpu_threads": arguments.cpu_threads,
                "warmups": arguments.warmups,
                "repeats": arguments.repeats,
                "execution_order": "alternating off/auto then auto/off",
                "host": {
                    "processor": platform.processor(),
                    "platform": platform.platform(),
                },
                "result": results["auto"],
                "off": {
                    "seconds": samples["off"],
                    "median_seconds": off_median,
                    "fusion_selected": selected["off"],
                },
                "auto": {
                    "seconds": samples["auto"],
                    "median_seconds": auto_median,
                    "fusion_selected": selected["auto"],
                },
                "speedup_vs_off": off_median / auto_median,
            }
    finally:
        if previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = previous_library


def main() -> int:
    arguments = build_parser().parse_args()
    payload = run_benchmark(arguments)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        arguments.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
