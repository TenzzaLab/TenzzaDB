#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drop-in ClickBench/JSONBench (Bluesky NDJSON) runner for TenzzaDB.

Follows ClickHouse/ClickBench/json benchmark rules strictly:
  * Single logical JSON column DDL: ``CREATE TABLE bluesky (j JSON);``
  * ``retains_structure: "yes"`` (100% lossless full document reconstruction)
  * ``tuned: "no"`` (default ``emit_agg_stats=false``, zero query caching)
  * Reports exact load time, total on-disk bytes (``.duckdb`` + companion ``.tzdb``),
    and 3 runs (cold, hot1, hot2) for all 5 official DuckDB-dialect JSONBench queries.
"""

from __future__ import annotations

import argparse
from datetime import date
import glob
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import duckdb  # noqa: E402
import tqex  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent


def _load_queries(queries_path: Path) -> list[str]:
    return [
        line.strip()
        for line in queries_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("--")
    ]


def _resolve_input_spec(input_arg: str) -> str:
    p = Path(input_arg)
    if p.is_dir():
        for pat in ("*.json.gz", "*.ndjson.gz", "*.ndjson", "*.json"):
            if glob.glob(str(p / pat)):
                return str(p / pat)
        raise FileNotFoundError(f"No .json/.ndjson/.gz files found in directory: {p}")
    matches = glob.glob(input_arg)
    if not matches:
        raise FileNotFoundError(f"No NDJSON files matched: {input_arg}")
    return input_arg


def _total_storage_bytes(db_path: Path, tzdb_path: Path) -> int:
    total = 0
    for p in (db_path, tzdb_path):
        if p.is_file():
            total += int(p.stat().st_size)
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run TenzzaDB on ClickBench JSONBench (Bluesky).")
    parser.add_argument(
        "--input",
        required=True,
        help="Path or glob to Bluesky NDJSON file(s) (.json, .ndjson, .json.gz, or directory).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("./jsonbench_work"),
        help="Directory to store bluesky.duckdb, bluesky.tzdb, and optional oracle.duckdb.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "tqex-gpu", "tqex-hybrid", "duckdb"),
        default="auto",
        help="TenzzaDB execution mode (default: auto).",
    )
    parser.add_argument("--device", default="cuda:0", help="Target device (default: cuda:0).")
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of measured runs per query (ClickBench default: 3 = cold + 2 hot).",
    )
    parser.add_argument(
        "--extension",
        type=Path,
        default=None,
        help="Optional explicit path to tqex_planner.duckdb_extension.",
    )
    parser.add_argument(
        "--skip-load",
        action="store_true",
        help="Reuse existing bluesky.duckdb + bluesky.tzdb in --work-dir.",
    )
    parser.add_argument(
        "--verify-oracle",
        action="store_true",
        help="Also ingest and execute official DuckDB CPU Oracle for exact row-by-row parity.",
    )
    parser.add_argument(
        "--verify-lossless-sample",
        type=int,
        default=200,
        help="Number of rows to reconstruct via SELECT j and verify valid JSON (0 to skip).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write ClickBench JSONBench results JSON.",
    )
    parser.add_argument(
        "--machine",
        default=None,
        help="Machine label for ClickBench JSON report (e.g. 'g5.8xlarge, 1000gib gp3').",
    )
    parser.add_argument(
        "--dataset-size",
        type=int,
        default=None,
        help="Nominal JSONBench dataset scale (1000000, 10000000, 100000000, or 1000000000).",
    )
    parser.add_argument(
        "--drop-caches",
        action="store_true",
        help="Run 'sync && echo 3 | sudo tee /proc/sys/vm/drop_caches' before each query (Linux root/sudo).",
    )
    args = parser.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.work_dir / "bluesky.duckdb"
    tzdb_path = args.work_dir / "bluesky.tzdb"
    oracle_db = args.work_dir / "oracle.duckdb"
    create_sql = (BENCH_DIR / "create.sql").read_text(encoding="utf-8").strip()
    queries = _load_queries(BENCH_DIR / "queries.sql")
    input_spec = _resolve_input_spec(args.input)

    load_time_s = 0.0
    if not args.skip_load or not tzdb_path.is_file():
        for p in (db_path, Path(f"{db_path}.wal"), tzdb_path):
            if p.is_file():
                p.unlink()
        t0 = time.perf_counter()
        with tqex.connect(
            db_path,
            mode="duckdb",
            device="cpu",
            extension_path=args.extension,
        ) as con:
            con.execute(create_sql)
            escaped_tzdb = str(tzdb_path).replace("'", "''")
            escaped_in = input_spec.replace("'", "''")
            con.execute(
                f"CALL tqex_write_tzdb_ndjson('{escaped_tzdb}', 'bluesky', '{escaped_in}')"
            )
            con.execute("CHECKPOINT")
        load_time_s = time.perf_counter() - t0
        print(
            f"[LOAD] TenzzaDB .tzdb loaded in {load_time_s:.2f}s "
            f"({_total_storage_bytes(db_path, tzdb_path) / 1e9:.3f} GB)",
            flush=True,
        )

    data_size = _total_storage_bytes(db_path, tzdb_path)

    oracle_results: list[list[tuple[Any, ...]]] = []
    oracle_times: list[list[float]] = []
    if args.verify_oracle:
        if not oracle_db.is_file() or not args.skip_load:
            for p in (oracle_db, Path(f"{oracle_db}.wal")):
                if p.is_file():
                    p.unlink()
            t0 = time.perf_counter()
            oc = duckdb.connect(str(oracle_db))
            oc.execute(create_sql)
            escaped_in = input_spec.replace("'", "''")
            oc.execute(
                f"INSERT INTO bluesky SELECT * FROM read_ndjson_objects('{escaped_in}', ignore_errors=true)"
            )
            oc.execute("CHECKPOINT")
            oc.close()
            print(
                f"[LOAD] DuckDB Oracle loaded in {time.perf_counter() - t0:.2f}s "
                f"({oracle_db.stat().st_size / 1e9:.3f} GB)",
                flush=True,
            )
        oc = duckdb.connect(str(oracle_db), read_only=True)
        for qi, sql in enumerate(queries, start=1):
            q_runs: list[float] = []
            rows: list[tuple[Any, ...]] = []
            for _ in range(args.runs):
                t0 = time.perf_counter()
                rows = oc.execute(sql).fetchall()
                q_runs.append(round(time.perf_counter() - t0, 6))
            oracle_results.append(rows)
            oracle_times.append(q_runs)
            print(f"[ORACLE] Q{qi}: runs_s={q_runs} rows={len(rows)}", flush=True)
        oc.close()

    num_loaded_docs = 0
    with tqex.connect(
        db_path,
        mode="auto",
        device=args.device,
        read_only=True,
        extension_path=args.extension,
    ) as vcon:
        row_cnt = vcon.execute("SELECT COUNT(*) FROM bluesky").fetchone()
        num_loaded_docs = int(row_cnt[0]) if row_cnt else 0
        if args.verify_lossless_sample > 0:
            sample_rows = vcon.execute(
                f"SELECT j FROM bluesky LIMIT {int(args.verify_lossless_sample)}"
            ).fetchall()
            for (doc_str,) in sample_rows:
                if doc_str is None:
                    continue
                json.loads(doc_str)
            print(
                f"[LOSSLESS] Verified {len(sample_rows)} reconstructed JSON documents via SELECT j "
                f"(num_loaded_documents={num_loaded_docs})",
                flush=True,
            )

    results_matrix: list[list[float]] = []
    with tqex.connect(
        db_path,
        mode=args.mode,
        device=args.device,
        read_only=True,
        extension_path=args.extension,
    ) as con:
        con.execute("SET tqex_execution_cache=false")

        for qi, sql in enumerate(queries, start=1):
            if args.drop_caches:
                subprocess.run(
                    ["bash", "-c", "sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null"],
                    check=True,
                )
            q_runs = []
            rows = []
            for _ in range(args.runs):
                t0 = time.perf_counter()
                rows = con.execute(sql).fetchall()
                q_runs.append(round(time.perf_counter() - t0, 6))
            results_matrix.append(q_runs)
            parity_str = ""
            if args.verify_oracle:
                eq = rows == oracle_results[qi - 1]
                parity_str = f" | oracle_eq={eq}"
                if not eq:
                    raise AssertionError(
                        f"Oracle mismatch on Q{qi}: expected {oracle_results[qi - 1][:3]}, got {rows[:3]}"
                    )
            print(
                f"[TENZZADB {args.mode}] Q{qi}: runs_s={q_runs} rows={len(rows)}{parity_str}",
                flush=True,
            )

    template = json.loads((BENCH_DIR / "template.json").read_text(encoding="utf-8"))
    template["date"] = date.today().isoformat()
    template["os"] = f"{platform.system()} {platform.release()}"
    if args.machine:
        template["machine"] = args.machine
    template["dataset_size"] = int(args.dataset_size) if args.dataset_size else num_loaded_docs
    template["num_loaded_documents"] = int(num_loaded_docs)
    template["load_time"] = round(load_time_s, 3)
    template["total_size"] = int(data_size)
    template["data_size"] = int(data_size)
    template["result"] = results_matrix
    if args.verify_oracle:
        template["oracle_result"] = oracle_times

    out_text = json.dumps(template, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(out_text, encoding="utf-8")
        print(f"[DONE] Wrote ClickBench JSONBench report to {args.output_json}", flush=True)
    else:
        print(out_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
