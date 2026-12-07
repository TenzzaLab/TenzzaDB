from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import torch

from test_workloads.tpch.prepare_tpch import prepare_tpch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLICKBENCH_DATABASE = PROJECT_ROOT / "test_workloads" / "clickbench" / "generate_data" / "clickbench-small-1000000.duckdb"
CLICKBENCH_ORACLE_DATABASE = CLICKBENCH_DATABASE
CLICKBENCH_HITS_CSV = PROJECT_ROOT / "test_workloads" / "clickbench" / "generate_data" / "hits-small-1000000.csv"
TPCH_SF1_DATABASE = PROJECT_ROOT / "test_workloads" / "tpch" / "tpch-sf1.duckdb"
MAX_CPU_CORES = 8
DUCKDB_MEMORY_LIMIT = "6GB"
DEFAULT_DEVICE = "cuda:0"
DEFAULT_PER_QUERY_TIMEOUT = 120


@dataclass(frozen=True)
class WorkloadConfig:
    workload: str
    query_ids: list[int]
    verifier_command: list[str]
    database: Path
    extra_args: list[str]


def _clickbench_config() -> WorkloadConfig:
    return WorkloadConfig(
        workload="clickbench",
        query_ids=list(range(1, 44)),
        verifier_command=[sys.executable, "test_workloads/clickbench/verify_clickbench.py"],
        database=CLICKBENCH_DATABASE,
        extra_args=[
            "--hits-csv",
            str(CLICKBENCH_HITS_CSV),
            "--oracle-db",
            str(CLICKBENCH_ORACLE_DATABASE),
        ],
    )


def _tpch_config() -> WorkloadConfig:
    return WorkloadConfig(
        workload="tpch",
        query_ids=list(range(1, 23)),
        verifier_command=[sys.executable, "-m", "test_workloads.tpch.verify_tpch"],
        database=TPCH_SF1_DATABASE,
        extra_args=[],
    )


def _normalize_csv_selector(raw: str | None, available: Sequence[str]) -> list[str]:
    if raw is None:
        return list(available)
    requested = [token.strip() for token in raw.split(",") if token.strip()]
    if not requested:
        return list(available)
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(f"unknown selector values: {missing}")
    requested_set = set(requested)
    return [value for value in available if value in requested_set]


def _ensure_workload_inputs(config: WorkloadConfig) -> None:
    if config.workload == "clickbench":
        if not config.database.is_file():
            raise FileNotFoundError(f"ClickBench 1M database is missing: {config.database}")
        if not CLICKBENCH_HITS_CSV.is_file():
            raise FileNotFoundError(f"ClickBench 1M CSV is missing: {CLICKBENCH_HITS_CSV}")
        return
    if config.workload == "tpch" and not config.database.is_file():
        prepare_tpch(config.database, scale_factor=1.0, force=False)


def _cuda_preflight(device: str) -> tuple[bool, str]:
    if not str(device).startswith("cuda"):
        return True, "OK"
    try:
        probe = subprocess.run(
            ["nvidia-smi"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception as exception:  # noqa: BLE001
        return False, f"nvidia-smi failed: {type(exception).__name__}: {exception}"
    if probe.returncode != 0:
        detail = (probe.stderr or probe.stdout).strip() or f"exit={probe.returncode}"
        return False, detail
    try:
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() is false"
        tensor = torch.arange(1024, dtype=torch.float32, device=device)
        tensor.square().sum().item()
        torch.cuda.synchronize(device)
        del tensor
    except Exception as exception:  # noqa: BLE001
        return False, f"torch cuda probe failed: {type(exception).__name__}: {exception}"
    return True, "OK"


def _fallback_record(qid: int, detail: str) -> dict[str, Any]:
    return {
        "qid": qid,
        "status": "FAIL",
        "detail": detail,
        "selected_engine": "none",
        "support_code": "UNKNOWN",
        "native_physical_children": 0,
        "fallback_delta": 0,
    }


def _run_single_query(
    config: WorkloadConfig,
    *,
    mode: str,
    device: str,
    qid: int,
    per_query_timeout: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"{config.workload}-q{qid:02}-") as temporary_directory:
        results_json = Path(temporary_directory) / "result.json"
        command = [
            *config.verifier_command,
            "--database",
            str(config.database),
            "--mode",
            mode,
            "--device",
            device,
            "--require-native",
            "--queries",
            str(qid),
            "--results-json",
            str(results_json),
            *config.extra_args,
        ]
        environment = dict(os.environ)
        environment["TQEX_REQUIRE_LIBTORCH"] = "1"
        try:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=per_query_timeout,
                check=False,
                env=environment,
            )
        except subprocess.TimeoutExpired as exception:
            return _fallback_record(qid, f"TimeoutExpired: exceeded {per_query_timeout}s")
        except Exception as exception:  # noqa: BLE001
            return _fallback_record(qid, f"{type(exception).__name__}: {exception}")
        if results_json.is_file():
            try:
                payload = json.loads(results_json.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exception:
                return _fallback_record(qid, f"JSONDecodeError: {exception}")
            if isinstance(payload, list) and payload:
                record = dict(payload[0])
                record.setdefault("qid", qid)
                return record
            if isinstance(payload, dict):
                payload.setdefault("qid", qid)
                return payload
        detail_parts = [f"verifier exit={completed.returncode}"]
        if completed.stdout.strip():
            detail_parts.append(completed.stdout.strip().splitlines()[-1])
        if completed.stderr.strip():
            detail_parts.append(completed.stderr.strip().splitlines()[-1])
        return _fallback_record(qid, "; ".join(detail_parts))


def run_mode_support(
    config: WorkloadConfig,
    *,
    mode: str,
    requested_device: str,
    per_query_timeout: int,
) -> dict[str, Any]:
    preflight_ok, preflight_detail = _cuda_preflight(requested_device)
    classification_only = requested_device.startswith("cuda") and not preflight_ok
    if classification_only and mode == "tqex-gpu":
        results = [
            _fallback_record(
                qid,
                "GPU_UNAVAILABLE: pure-GPU support was not executed; CPU hybrid results are not substituted",
            )
            for qid in config.query_ids
        ]
        return {
            "mode": mode,
            "requested_device": requested_device,
            "requested_device_status": "UNAVAILABLE",
            "requested_device_detail": preflight_detail,
            "classification_only": False,
            "classification_device": None,
            "classification_mode": None,
            "pass": 0,
            "mismatch": 0,
            "fail": len(results),
            "duckdb_fallbacks": 0,
            "passing_query_ids": [],
            "blocked_query_ids": list(config.query_ids),
            "query_results": results,
        }
    classification_device = "cpu" if classification_only else requested_device
    classification_mode = "tqex-hybrid" if classification_only else mode
    results = [
        _run_single_query(
            config,
            mode=classification_mode,
            device=classification_device,
            qid=qid,
            per_query_timeout=per_query_timeout,
        )
        for qid in config.query_ids
    ]
    passing = [int(record["qid"]) for record in results if record.get("status") == "PASS"]
    mismatches = [record for record in results if record.get("status") == "MISMATCH"]
    failures = [record for record in results if record.get("status") == "FAIL"]
    return {
        "mode": mode,
        "requested_device": requested_device,
        "requested_device_status": "OK" if preflight_ok else "UNAVAILABLE",
        "requested_device_detail": preflight_detail,
        "classification_only": classification_only,
        "classification_device": classification_device,
        "classification_mode": classification_mode,
        "pass": len(passing),
        "mismatch": len(mismatches),
        "fail": len(failures),
        "duckdb_fallbacks": sum(int(record.get("fallback_delta", 0)) for record in results),
        "passing_query_ids": passing,
        "blocked_query_ids": [int(record["qid"]) for record in results if record.get("status") != "PASS"],
        "query_results": results,
    }


def build_support_matrix(
    *,
    device: str = DEFAULT_DEVICE,
    per_query_timeout: int = DEFAULT_PER_QUERY_TIMEOUT,
    workloads: Sequence[str] | None = None,
    modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    selected_workloads = _normalize_csv_selector(workloads and ",".join(workloads), ("clickbench", "tpch"))
    selected_modes = _normalize_csv_selector(modes and ",".join(modes), ("tqex-gpu", "tqex-hybrid"))
    workload_configs = {
        "clickbench": _clickbench_config(),
        "tpch": _tpch_config(),
    }
    report_workloads = []
    for workload_name in selected_workloads:
        config = workload_configs[workload_name]
        _ensure_workload_inputs(config)
        report_workloads.append(
            {
                "workload": config.workload,
                "database": str(config.database),
                "query_count": len(config.query_ids),
                "max_cpu_cores": MAX_CPU_CORES,
                "duckdb_memory_limit": DUCKDB_MEMORY_LIMIT,
                "modes": {
                    mode: run_mode_support(
                        config,
                        mode=mode,
                        requested_device=device,
                        per_query_timeout=per_query_timeout,
                    )
                    for mode in selected_modes
                },
            }
        )
    return {
        "schema_version": 1,
        "date": date.today().isoformat(),
        "requested_device": device,
        "per_query_timeout_sec": per_query_timeout,
        "max_cpu_cores": MAX_CPU_CORES,
        "duckdb_memory_limit": DUCKDB_MEMORY_LIMIT,
        "workloads": report_workloads,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a memory-safe required-native support matrix for ClickBench 1M and TPC-H SF1"
    )
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Requested execution device, e.g. cuda:0 or cpu")
    parser.add_argument("--per-query-timeout", type=int, default=DEFAULT_PER_QUERY_TIMEOUT)
    parser.add_argument("--workloads", default="clickbench,tpch")
    parser.add_argument("--modes", default="tqex-gpu,tqex-hybrid")
    parser.add_argument("--results-json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    report = build_support_matrix(
        device=arguments.device,
        per_query_timeout=arguments.per_query_timeout,
        workloads=_normalize_csv_selector(arguments.workloads, ("clickbench", "tpch")),
        modes=_normalize_csv_selector(arguments.modes, ("tqex-gpu", "tqex-hybrid")),
    )
    if arguments.results_json:
        destination = Path(arguments.results_json).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
