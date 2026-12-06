"""Alternate prepared grouped-update off/auto executions on ClickBench."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import duckdb
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test_workloads.clickbench.clickbench_helpers import _validated_cpu_threads
from test_workloads.clickbench.info.sqls import sqls


DEFAULT_DATABASE = (
    PROJECT_ROOT
    / "test_workloads"
    / "clickbench"
    / "generate_data"
    / "clickbench-small-1000000.duckdb"
)
DEFAULT_EXTENSION = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)
DEFAULT_NATIVE_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--query-id", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument(
        "--mode", choices=("tqex-gpu", "tqex-hybrid"), default="tqex-hybrid"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--candidate-policy", choices=("auto", "required"), default="auto"
    )
    parser.add_argument("--extension", type=Path, default=DEFAULT_EXTENSION)
    parser.add_argument(
        "--native-library", type=Path, default=DEFAULT_NATIVE_LIBRARY
    )
    parser.add_argument("--output", type=Path)
    return parser


def validate_arguments(arguments: argparse.Namespace) -> None:
    if not 1 <= arguments.query_id <= len(sqls):
        raise ValueError(f"--query-id must be between 1 and {len(sqls)}")
    if arguments.warmups < 1:
        raise ValueError("--warmups must be at least 1")
    if arguments.repeats < 3:
        raise ValueError("--repeats must be at least 3")
    if not 1 <= arguments.cpu_threads <= 8:
        raise ValueError("--cpu-threads must be between 1 and 8")
    for label, path in (
        ("database", arguments.database),
        ("extension", arguments.extension),
        ("native library", arguments.native_library),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")


def run_benchmark(arguments: argparse.Namespace) -> dict[str, object]:
    validate_arguments(arguments)
    previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(
        arguments.native_library.resolve()
    )
    connection = duckdb.connect(
        str(arguments.database.resolve()),
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": _validated_cpu_threads(arguments.cpu_threads),
            "memory_limit": "6GB",
            "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
        },
    )
    try:
        extension = str(arguments.extension.resolve()).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        connection.execute(f"SET tqex_execution_mode='{arguments.mode}'")
        connection.execute(f"SET tqex_device='{arguments.device}'")
        connection.execute("SET tqex_required=true")
        query = sqls[arguments.query_id - 1].rstrip().rstrip(";")
        policies = ("off", arguments.candidate_policy)
        for policy in policies:
            connection.execute(f"SET tqex_grouped_update_many='{policy}'")
            connection.execute(f"PREPARE grouped_{policy} AS {query}")
            for _ in range(arguments.warmups):
                connection.execute(f"EXECUTE grouped_{policy}").fetchall()

        samples: dict[str, list[float]] = {policy: [] for policy in policies}
        results: dict[str, list[tuple[object, ...]]] = {}
        for iteration in range(arguments.repeats):
            order = policies if iteration % 2 == 0 else tuple(reversed(policies))
            for policy in order:
                if arguments.device.startswith("cuda:"):
                    torch.cuda.synchronize(arguments.device)
                started = time.perf_counter()
                results[policy] = connection.execute(
                    f"EXECUTE grouped_{policy}"
                ).fetchall()
                if arguments.device.startswith("cuda:"):
                    torch.cuda.synchronize(arguments.device)
                samples[policy].append(time.perf_counter() - started)

        candidate = arguments.candidate_policy
        if results["off"] != results[candidate]:
            raise AssertionError(
                f"grouped-update result mismatch for ClickBench Q{arguments.query_id}"
            )
        off_median = statistics.median(samples["off"])
        candidate_median = statistics.median(samples[candidate])
        return {
            "schema_version": 1,
            "workload": "ClickBench",
            "query_id": arguments.query_id,
            "database": str(arguments.database.resolve()),
            "cpu_threads": arguments.cpu_threads,
            "memory_limit": "6GB",
            "mode": arguments.mode,
            "device": arguments.device,
            "candidate_policy": candidate,
            "warmups": arguments.warmups,
            "repeats": arguments.repeats,
            "execution_order": "alternating off/auto then auto/off",
            "result_rows": len(results[candidate]),
            "exact_equal": True,
            "off": {
                "seconds": samples["off"],
                "median_seconds": off_median,
            },
            "candidate": {
                "seconds": samples[candidate],
                "median_seconds": candidate_median,
            },
            "speedup_vs_off": off_median / candidate_median,
        }
    finally:
        connection.close()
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
