# SPDX-License-Identifier: Apache-2.0
"""Generalization & perturbation execution harness, oracle runner, and standalone CLI."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import re
import sys
import time
from typing import Any, Sequence

import duckdb

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.compare import compare_query_results, parse_sql_structure  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import read_status  # noqa: E402
from verification.generalization.perturbation_queries import (  # noqa: E402
    CLICKBENCH_DIR,
    CLICKBENCH_QUERIES_SQL,
    PerturbationQuery,
    compute_having_threshold,
    generate_random_analytical_queries,
    generate_random_perturbations,
    get_all_fixed_queries,
    get_fixed_perturbation_queries,
    get_fixed_query_tuples,
    get_pr4148_queries,
    load_official_clickbench_queries,
)

CLICKBENCH_1M_DB = (
    PROJECT_ROOT
    / "verification"
    / "workloads"
    / "clickbench"
    / "generate_data"
    / "clickbench-small-1000000.duckdb"
)
CLICKBENCH_100M_REF_DB = (
    PROJECT_ROOT
    / "verification"
    / "workloads"
    / "clickbench"
    / "generate_data"
    / "clickbench-official-99997497.duckdb"
)
_ENV_BENCH_DB = os.environ.get("TENZZA_BENCH_DB", "").strip()
DEFAULT_100M_TZDB_SHELL: pathlib.Path | None = pathlib.Path(_ENV_BENCH_DB) if _ENV_BENCH_DB else None


@dataclasses.dataclass
class QueryBenchmarkResult:
    layer: str
    family: str
    variant_name: str
    sql: str
    base_qid: int | None
    mutations: list[str]
    oracle_ok: bool
    oracle_reason: str
    row_count: int
    tenzza_runs_ms: list[float]
    tenzza_hot_ms: float | None
    duckdb_runs_ms: list[float]
    duckdb_hot_ms: float | None
    run2_over_run3: float | None
    tenzza_over_duckdb: float | None
    selected_engine: str
    kernel_tier: str
    operator_family: str
    physical_variant: str
    support_code: str
    support_message: str
    cpu_fallback_delta: int
    native_exec_delta: int
    derived_cache_flag: bool
    perf_cliff_flag: bool
    gpu_fallback_flag: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# Telemetry, Oracle Verification, and Benchmark Execution Engine
# ---------------------------------------------------------------------------


def _read_status(con: Any) -> dict[str, Any]:
    """Read ``tenzza_status()`` (26 columns) safely outside query timing."""
    try:
        return read_status(con)
    except Exception:
        return {}


def _hot_ms(runs_ms: Sequence[float]) -> float | None:
    if not runs_ms:
        return None
    if len(runs_ms) >= 2:
        return float(min(runs_ms[1:]))
    return float(runs_ms[0])


def _run_tenzza_query_in_subprocess(
    *,
    tenzza_path: pathlib.Path,
    sql: str,
    runs: int,
    mode: str,
    device: str,
    cpu_threads: int,
) -> tuple[list[float], list[list[Any]], str | None, dict[str, Any], dict[str, Any]]:
    """Run one query for ``runs`` tries inside an isolated fresh Python subprocess."""
    import subprocess

    worker = r"""
import json, os, sys, time
sys.path.insert(0, os.path.join(sys.argv[1], "python"))
sys.path.insert(0, sys.argv[1])
import tenzza
from verification.core.oracle import read_status as _read_tenzza_status
from benchmarks.clickbench.server import serialize_json_cell

tenzza_db, sql, runs_s, mode, device, threads_s = sys.argv[2:8]
runs = int(runs_s)
threads = int(threads_s)
os.environ["TENZZA_CLICKBENCH_TRACE_STATUS"] = "1"

def read_status(con):
    try:
        st = _read_tenzza_status(con)
        return {k: serialize_json_cell(v) for k, v in st.items()}
    except Exception:
        return {}

con = tenzza.connect(tenzza_db, mode=mode, device=device, read_only=True, cpu_threads=threads)
runs_ms = []
rows_per_run = []
err = None
before_st = {}
last_st = {}
try:
    con.execute("SELECT 1").fetchall()
    before_st = read_status(con)
    last_st = before_st
    for _ in range(runs):
        t0 = time.perf_counter()
        try:
            rows = con.execute(sql).fetchall()
            runs_ms.append((time.perf_counter() - t0) * 1000.0)
            rows_per_run.append([[serialize_json_cell(c) for c in r] for r in rows])
        except Exception as exc:
            err = f"tenzza_error: {exc}"
            last_st = read_status(con)
            break
        last_st = read_status(con)
finally:
    con.close()

print("TENZZA_SUBPROC_JSON:" + json.dumps({
    "runs_ms": runs_ms,
    "rows_per_run": rows_per_run,
    "err": err,
    "before_st": before_st,
    "last_st": last_st,
}))
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            worker,
            str(PROJECT_ROOT),
            os.fspath(tenzza_path),
            sql,
            str(max(1, runs)),
            mode,
            device,
            str(max(1, cpu_threads)),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    marker = "TENZZA_SUBPROC_JSON:"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            data = json.loads(line[len(marker):])
            return (
                [float(x) for x in data["runs_ms"]],
                data["rows_per_run"],
                data["err"],
                data["before_st"],
                data["last_st"],
            )
    err_detail = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
    return [], [], f"tenzza_subproc_crash: {err_detail[-400:]}", {}, {}


def _validated_cpu_threads(cpu_threads: int) -> str:
    max_cores = max(1, os.cpu_count() or 1)
    if (
        isinstance(cpu_threads, bool)
        or not isinstance(cpu_threads, int)
        or not 1 <= cpu_threads <= max_cores
    ):
        raise ValueError(f"cpu_threads must be between 1 and {max_cores}; got {cpu_threads!r}")
    return str(cpu_threads)


def run_perturbation_suite(
    *,
    queries: Sequence[PerturbationQuery],
    tenzza_db: str | os.PathLike[str],
    ref_db: str | os.PathLike[str],
    runs: int = 3,
    mode: str = "auto",
    device: str | None = None,
    duckdb_threads: int | None = None,
    cliff_ratio: float = 2.0,
    cliff_min_ms: float = 20.0,
    max_run2_run3_ratio: float = 3.0,
    fresh_process: bool = False,
    verbose: bool = False,
) -> list[QueryBenchmarkResult]:
    """Execute queries on TenzzaDB and stock DuckDB 1.3.0 with 3-stage Oracle verification."""
    import tenzza

    if duckdb_threads is None:
        duckdb_threads = max(1, os.cpu_count() or 1)
    os.environ["TENZZA_CLICKBENCH_TRACE_STATUS"] = "1"
    chosen_device = device if device else (detect_gpu_device() or "cpu")
    expect_gpu = chosen_device != "cpu" and mode != "duckdb"
    tenzza_path = pathlib.Path(os.fspath(tenzza_db)).resolve()
    ref_path = pathlib.Path(os.fspath(ref_db)).resolve()
    same_db_file = tenzza_path == ref_path

    # Phase 1: Run stock DuckDB 1.3.0 baseline first, then close ref_con cleanly so
    # opening tenzza_db never hits DuckDB's same-file differing-config error and
    # neither engine shares buffer-pool state during timing.
    duck_records: list[tuple[list[float], list[tuple[Any, ...]] | None, str | None]] = []
    eff_threads = int(_validated_cpu_threads(duckdb_threads))
    ref_con = duckdb.connect(
        os.fspath(ref_path),
        read_only=True,
        config={"threads": "4"},
    )
    if eff_threads != 4:
        ref_con.execute(f"SET threads = {eff_threads}")
    try:
        ref_con.execute("SELECT 1").fetchall()
        for qi, q in enumerate(queries, start=1):
            duck_runs_ms: list[float] = []
            ref_rows: list[tuple[Any, ...]] | None = None
            duck_err: str | None = None
            for _ in range(max(1, runs)):
                t0 = time.perf_counter()
                try:
                    rows = ref_con.execute(q.sql).fetchall()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    duck_runs_ms.append(dt_ms)
                    ref_rows = rows
                except Exception as exc:
                    duck_err = f"duckdb_error: {exc}"
                    break
            duck_records.append((duck_runs_ms, ref_rows, duck_err))
            if verbose:
                hot_dk = _hot_ms(duck_runs_ms)
                dk_s = f"{hot_dk:.1f}ms" if hot_dk is not None else "ERR"
                print(f"  [duckdb {qi:2d}/{len(queries)}] {q.variant_name:38s} hot={dk_s}", flush=True)
    finally:
        ref_con.close()

    # Phase 2: Run TenzzaDB queries & capture per-query tenzza_status() outside timing.
    tz_records: list[
        tuple[
            list[float],
            list[list[Any]],
            str | None,
            dict[str, Any],
            dict[str, Any],
        ]
    ] = []
    if fresh_process:
        for qi, (q, (_dk_runs, ref_rows, duck_err)) in enumerate(
            zip(queries, duck_records), start=1
        ):
            if duck_err is not None or ref_rows is None:
                tz_records.append(([], [], duck_err, {}, {}))
                continue
            tz_runs_ms, tz_rows_per_run, tz_err, before_st, last_st = (
                _run_tenzza_query_in_subprocess(
                    tenzza_path=tenzza_path,
                    sql=q.sql,
                    runs=runs,
                    mode=mode,
                    device=chosen_device,
                    cpu_threads=duckdb_threads,
                )
            )
            tz_records.append((tz_runs_ms, tz_rows_per_run, tz_err, before_st, last_st))
            if verbose:
                hot_tz = _hot_ms(tz_runs_ms)
                tz_s = f"{hot_tz:.1f}ms" if hot_tz is not None else "ERR"
                print(
                    f"  [tenzza-fresh {qi:2d}/{len(queries)}] {q.variant_name:38s} hot={tz_s} "
                    f"engine={last_st.get('selected_engine', '')}/{last_st.get('kernel_tier', '')}",
                    flush=True,
                )
    else:
        tz_con = tenzza.connect(
            os.fspath(tenzza_path),
            mode=mode,
            device=chosen_device,
            read_only=True,
            cpu_threads=max(1, duckdb_threads),
        )
        try:
            tz_con.execute("SELECT 1").fetchall()
            for qi, (q, (_dk_runs, ref_rows, duck_err)) in enumerate(
                zip(queries, duck_records), start=1
            ):
                if duck_err is not None or ref_rows is None:
                    tz_records.append(([], [], duck_err, {}, {}))
                    continue
                tz_runs_ms = []
                tz_rows_per_run = []
                tz_err = None
                before_st = _read_status(tz_con)
                last_st = before_st
                for _ in range(max(1, runs)):
                    t0 = time.perf_counter()
                    try:
                        cand_rows = tz_con.execute(q.sql).fetchall()
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        tz_runs_ms.append(dt_ms)
                        tz_rows_per_run.append(cand_rows)
                    except Exception as exc:
                        tz_err = f"tenzza_error: {exc}"
                        last_st = _read_status(tz_con)
                        break
                    last_st = _read_status(tz_con)
                tz_records.append((tz_runs_ms, tz_rows_per_run, tz_err, before_st, last_st))
                if verbose:
                    hot_tz = _hot_ms(tz_runs_ms)
                    tz_s = f"{hot_tz:.1f}ms" if hot_tz is not None else "ERR"
                    print(
                        f"  [tenzza {qi:2d}/{len(queries)}] {q.variant_name:38s} hot={tz_s} "
                        f"engine={last_st.get('selected_engine', '')}/{last_st.get('kernel_tier', '')}",
                        flush=True,
                    )
        finally:
            tz_con.close()

    # Phase 3: 3-stage DuckDB 1.3.0 Oracle verification (safe even when tenzza_db == ref_db
    # since tz_con is closed before compare_query_results opens ref_db for Stage 3 tie checks).
    results: list[QueryBenchmarkResult] = []
    for q, (duck_runs_ms, ref_rows, duck_err), (
        tz_runs_ms,
        tz_rows_per_run,
        tz_err,
        before_st,
        last_st,
    ) in zip(queries, duck_records, tz_records):
        if duck_err is not None or ref_rows is None:
            res = QueryBenchmarkResult(
                layer=q.layer,
                family=q.family,
                variant_name=q.variant_name,
                sql=q.sql,
                base_qid=q.base_qid,
                mutations=list(q.mutations),
                oracle_ok=False,
                oracle_reason=duck_err or "duckdb_missing_rows",
                row_count=0,
                tenzza_runs_ms=[],
                tenzza_hot_ms=None,
                duckdb_runs_ms=[round(x, 3) for x in duck_runs_ms],
                duckdb_hot_ms=round(_hot_ms(duck_runs_ms), 3) if duck_runs_ms else None,
                run2_over_run3=None,
                tenzza_over_duckdb=None,
                selected_engine="",
                kernel_tier="",
                operator_family="",
                physical_variant="",
                support_code="",
                support_message="",
                cpu_fallback_delta=0,
                native_exec_delta=0,
                derived_cache_flag=False,
                perf_cliff_flag=False,
                gpu_fallback_flag=False,
                error=duck_err,
            )
            results.append(res)
            if verbose:
                _print_result_line(res)
            continue

        oracle_ok = tz_err is None and len(tz_rows_per_run) == max(1, runs)
        oracle_reason = tz_err or "ok"
        if oracle_ok:
            for run_idx, cand_rows in enumerate(tz_rows_per_run, start=1):
                ok, reason = compare_query_results(cand_rows, ref_rows, q.sql, db_path=ref_path)
                if not ok:
                    oracle_ok = False
                    oracle_reason = f"run{run_idx}: {reason}"
                    break
                oracle_reason = reason

        tz_hot = _hot_ms(tz_runs_ms)
        dk_hot = _hot_ms(duck_runs_ms)
        r2_r3: float | None = None
        if len(tz_runs_ms) >= 3 and tz_runs_ms[2] > 0.0:
            r2_r3 = tz_runs_ms[1] / tz_runs_ms[2]
        tz_dk: float | None = None
        if tz_hot is not None and dk_hot is not None and dk_hot > 0.0:
            tz_dk = tz_hot / dk_hot

        fb_delta = int(last_st.get("cpu_fallback_executions", 0) or 0) - int(
            before_st.get("cpu_fallback_executions", 0) or 0
        )
        ne_delta = int(last_st.get("native_query_executions", 0) or 0) - int(
            before_st.get("native_query_executions", 0) or 0
        )

        selected_engine = str(last_st.get("selected_engine") or "")
        kernel_tier = str(last_st.get("kernel_tier") or "")
        operator_family = str(last_st.get("operator_family") or "")
        physical_variant = str(last_st.get("physical_variant") or "")
        support_code = str(last_st.get("support_code") or "")
        support_message = str(last_st.get("support_message") or "")

        derived_cache_flag = bool(
            r2_r3 is not None
            and len(tz_runs_ms) >= 3
            and tz_runs_ms[1] >= 5.0
            and r2_r3 >= max_run2_run3_ratio
        )
        perf_cliff_flag = bool(
            tz_dk is not None
            and tz_hot is not None
            and tz_hot >= cliff_min_ms
            and tz_dk >= cliff_ratio
        )
        gpu_fallback_flag = bool(
            expect_gpu
            and (
                fb_delta > 0
                or selected_engine.lower() in ("duckdb", "cpu_fallback", "")
                or kernel_tier.lower() == "duckdb_fallback"
                or support_code.upper() not in ("SUPPORTED", "")
            )
        )

        res = QueryBenchmarkResult(
            layer=q.layer,
            family=q.family,
            variant_name=q.variant_name,
            sql=q.sql,
            base_qid=q.base_qid,
            mutations=list(q.mutations),
            oracle_ok=oracle_ok,
            oracle_reason=oracle_reason,
            row_count=len(ref_rows),
            tenzza_runs_ms=[round(x, 3) for x in tz_runs_ms],
            tenzza_hot_ms=round(tz_hot, 3) if tz_hot is not None else None,
            duckdb_runs_ms=[round(x, 3) for x in duck_runs_ms],
            duckdb_hot_ms=round(dk_hot, 3) if dk_hot is not None else None,
            run2_over_run3=round(r2_r3, 3) if r2_r3 is not None else None,
            tenzza_over_duckdb=round(tz_dk, 3) if tz_dk is not None else None,
            selected_engine=selected_engine,
            kernel_tier=kernel_tier,
            operator_family=operator_family,
            physical_variant=physical_variant,
            support_code=support_code,
            support_message=support_message,
            cpu_fallback_delta=fb_delta,
            native_exec_delta=ne_delta,
            derived_cache_flag=derived_cache_flag,
            perf_cliff_flag=perf_cliff_flag,
            gpu_fallback_flag=gpu_fallback_flag,
            error=tz_err,
        )
        results.append(res)
        if verbose:
            _print_result_line(res)

    _ = same_db_file
    return results


def _print_result_line(r: QueryBenchmarkResult) -> None:
    runs_str = "/".join(f"{x:6.1f}" for x in r.tenzza_runs_ms) if r.tenzza_runs_ms else "ERR"
    tz_s = f"{r.tenzza_hot_ms:7.2f}" if r.tenzza_hot_ms is not None else "    ERR"
    dk_s = f"{r.duckdb_hot_ms:7.2f}" if r.duckdb_hot_ms is not None else "    ERR"
    ratio_s = f"{r.tenzza_over_duckdb:6.2f}x" if r.tenzza_over_duckdb is not None else "   N/A "
    r23_s = f"{r.run2_over_run3:5.2f}x" if r.run2_over_run3 is not None else "  N/A "
    flags = []
    if not r.oracle_ok:
        flags.append("ORACLE_FAIL")
    if r.gpu_fallback_flag:
        flags.append("FALLBACK")
    if r.perf_cliff_flag:
        flags.append("CLIFF")
    if r.derived_cache_flag:
        flags.append("R2/R3_ANOM")
    flag_s = ",".join(flags) if flags else "OK"
    print(
        f"[{r.layer:19s}] {r.variant_name:38s} | {'PASS' if r.oracle_ok else 'FAIL':4s} | "
        f"r1/2/3={runs_str:20s} ms | hot={tz_s} vs dk={dk_s} ({ratio_s}) | "
        f"r2/r3={r23_s} | {r.selected_engine or '-':6s}/{r.kernel_tier or '-':8s}/"
        f"{r.operator_family or '-':18s}/{r.support_code or '-':12s} | {flag_s}",
        flush=True,
    )


def summarize_results(results: Sequence[QueryBenchmarkResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.oracle_ok)
    fallbacks = sum(1 for r in results if r.gpu_fallback_flag)
    cliffs = sum(1 for r in results if r.perf_cliff_flag)
    r23_anoms = sum(1 for r in results if r.derived_cache_flag)

    ratios = [
        r.tenzza_over_duckdb
        for r in results
        if r.oracle_ok and r.tenzza_over_duckdb is not None and r.tenzza_over_duckdb > 0
    ]
    geomean_tz_over_dk = (
        math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else None
    )

    by_layer: dict[str, dict[str, Any]] = {}
    for layer_name in ("pr4148", "fixed_perturbation", "random_perturbation", "random_generated"):
        sub = [r for r in results if r.layer == layer_name]
        if not sub:
            continue
        sub_ratios = [
            r.tenzza_over_duckdb
            for r in sub
            if r.oracle_ok and r.tenzza_over_duckdb is not None and r.tenzza_over_duckdb > 0
        ]
        by_layer[layer_name] = {
            "total": len(sub),
            "oracle_passed": sum(1 for r in sub if r.oracle_ok),
            "gpu_fallbacks": sum(1 for r in sub if r.gpu_fallback_flag),
            "perf_cliffs": sum(1 for r in sub if r.perf_cliff_flag),
            "run2_run3_anomalies": sum(1 for r in sub if r.derived_cache_flag),
            "geomean_tenzza_over_duckdb": (
                round(math.exp(sum(math.log(x) for x in sub_ratios) / len(sub_ratios)), 4)
                if sub_ratios
                else None
            ),
        }

    return {
        "total": total,
        "oracle_passed": passed,
        "oracle_failed": total - passed,
        "gpu_fallbacks": fallbacks,
        "perf_cliffs": cliffs,
        "run2_run3_anomalies": r23_anoms,
        "geomean_tenzza_over_duckdb": (
            round(geomean_tz_over_dk, 4) if geomean_tz_over_dk is not None else None
        ),
        "by_layer": by_layer,
    }


def _assert_strict_gpu(results: Sequence[QueryBenchmarkResult]) -> None:
    failures: list[str] = []
    for r in results:
        if not r.oracle_ok:
            failures.append(f"{r.variant_name}: oracle failed ({r.oracle_reason})")
        if r.gpu_fallback_flag:
            failures.append(
                f"{r.variant_name}: GPU fallback (engine={r.selected_engine!r}, "
                f"support={r.support_code!r}, fb_delta={r.cpu_fallback_delta})"
            )
        if r.perf_cliff_flag:
            failures.append(
                f"{r.variant_name}: perf cliff vs DuckDB "
                f"({r.tenzza_hot_ms}ms vs {r.duckdb_hot_ms}ms, {r.tenzza_over_duckdb}x)"
            )
        if r.derived_cache_flag:
            failures.append(
                f"{r.variant_name}: anomalous run2/run3 ratio ({r.run2_over_run3}x, runs={r.tenzza_runs_ms})"
            )
    assert not failures, "Strict GPU generalization check failed:\n  " + "\n  ".join(failures)


# ---------------------------------------------------------------------------

# Standalone CLI Benchmark Entry Point
# ---------------------------------------------------------------------------


def _detect_table_row_count(ref_db: pathlib.Path) -> int:
    con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        return int(con.execute("SELECT COUNT(*) FROM hits").fetchone()[0])
    finally:
        con.close()


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ClickBench Anti-Overfitting Perturbation & Randomized Generalization Benchmark"
    )
    parser.add_argument(
        "--tenzza-db",
        type=pathlib.Path,
        default=DEFAULT_100M_TZDB_SHELL if (DEFAULT_100M_TZDB_SHELL and DEFAULT_100M_TZDB_SHELL.is_file()) else CLICKBENCH_1M_DB,
        help="Path to TenzzaDB database or companion .tzdb schema shell (e.g. hits.db).",
    )
    parser.add_argument(
        "--ref-db",
        type=pathlib.Path,
        default=None,
        help="Path to stock DuckDB 1.3.0 reference database (defaults to --tenzza-db or 100M ref).",
    )
    parser.add_argument("--runs", type=int, default=3, help="Number of consecutive runs per query (default: 3).")
    parser.add_argument("--mode", default="auto", choices=("auto", "gpu", "duckdb"), help="TenzzaDB execution mode.")
    parser.add_argument("--device", default=None, help="Device override (e.g. cuda:0, cpu). Defaults to auto GPU.")
    parser.add_argument(
        "--duckdb-threads",
        type=int,
        default=max(1, os.cpu_count() or 4),
        help="CPU thread count for stock DuckDB 1.3.0 baseline.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for Layers 3 & 4 (default: 42).")
    parser.add_argument(
        "--num-random-perturbations",
        type=int,
        default=20,
        help="Number of Layer 3 randomly perturbed ClickBench queries (default: 20).",
    )
    parser.add_argument(
        "--num-random-generated",
        type=int,
        default=20,
        help="Number of Layer 4 grammar-generated random analytical queries (default: 20).",
    )
    parser.add_argument(
        "--layers",
        default="all",
        help="Comma-separated layers to run: all, pr4148, fixed, random-perturb, random-gen.",
    )
    parser.add_argument("--filter", default="", help="Optional regex filter on family/variant_name.")
    parser.add_argument(
        "--fresh-process",
        action="store_true",
        help="Run each TenzzaDB query in an isolated fresh subprocess (ClickBench restart protocol).",
    )
    parser.add_argument(
        "--strict-gpu",
        action="store_true",
        help="Fail non-zero on any oracle error, GPU->CPU fallback, perf cliff, or run2/run3 anomaly.",
    )
    parser.add_argument("--cliff-ratio", type=float, default=2.0, help="Flag tenzza/duckdb >= this ratio (default: 2.0).")
    parser.add_argument("--cliff-min-ms", type=float, default=20.0, help="Min tenzza_hot_ms to flag a cliff (default: 20.0).")
    parser.add_argument(
        "--max-run2-run3-ratio",
        type=float,
        default=3.0,
        help="Flag run2_ms/run3_ms >= this ratio when run2_ms >= 5ms (default: 3.0).",
    )
    parser.add_argument("--json-out", type=pathlib.Path, default=None, help="Optional path to write JSON benchmark report.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    tenzza_db: pathlib.Path = args.tenzza_db.expanduser().resolve()
    if args.ref_db is not None:
        ref_db: pathlib.Path = args.ref_db.expanduser().resolve()
    elif DEFAULT_100M_TZDB_SHELL and tenzza_db == DEFAULT_100M_TZDB_SHELL.resolve() and CLICKBENCH_100M_REF_DB.is_file():
        ref_db = CLICKBENCH_100M_REF_DB.resolve()
    else:
        ref_db = tenzza_db

    if not tenzza_db.is_file():
        print(f"ERROR: --tenzza-db not found: {tenzza_db}", file=sys.stderr)
        return 2
    if not ref_db.is_file():
        print(f"ERROR: --ref-db not found: {ref_db}", file=sys.stderr)
        return 2

    row_count = _detect_table_row_count(ref_db)
    layer_tokens = {tok.strip().lower() for tok in args.layers.split(",") if tok.strip()}
    run_all = "all" in layer_tokens

    queries: list[PerturbationQuery] = []
    if run_all or "pr4148" in layer_tokens:
        queries.extend(get_pr4148_queries(row_count=row_count))
    if run_all or "fixed" in layer_tokens:
        queries.extend(get_fixed_perturbation_queries(row_count=row_count))
    if run_all or "random-perturb" in layer_tokens or "random_perturbation" in layer_tokens:
        queries.extend(
            generate_random_perturbations(
                seed=args.seed, count=args.num_random_perturbations, row_count=row_count
            )
        )
    if run_all or "random-gen" in layer_tokens or "random_generated" in layer_tokens:
        queries.extend(
            generate_random_analytical_queries(
                seed=args.seed, count=args.num_random_generated, row_count=row_count
            )
        )

    if args.filter:
        pat = re.compile(args.filter, flags=re.IGNORECASE)
        queries = [q for q in queries if pat.search(q.family) or pat.search(q.variant_name)]

    chosen_device = args.device if args.device else (detect_gpu_device() or "cpu")
    print(
        f"=== ClickBench Generalization & Perturbation Suite ===\n"
        f"tenzza_db={tenzza_db}\n"
        f"ref_db={ref_db} (rows={row_count:,}, having_threshold={compute_having_threshold(row_count)})\n"
        f"queries={len(queries)} runs={args.runs} mode={args.mode} device={chosen_device} "
        f"duckdb_threads={args.duckdb_threads} seed={args.seed} strict_gpu={args.strict_gpu}",
        flush=True,
    )

    results = run_perturbation_suite(
        queries=queries,
        tenzza_db=tenzza_db,
        ref_db=ref_db,
        runs=args.runs,
        mode=args.mode,
        device=chosen_device,
        duckdb_threads=args.duckdb_threads,
        cliff_ratio=args.cliff_ratio,
        cliff_min_ms=args.cliff_min_ms,
        max_run2_run3_ratio=args.max_run2_run3_ratio,
        fresh_process=args.fresh_process,
        verbose=True,
    )
    summary = summarize_results(results)
    print("\n=== Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.json_out is not None:
        out_path = args.json_out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "tenzza_db": str(tenzza_db),
                "ref_db": str(ref_db),
                "row_count": row_count,
                "runs": args.runs,
                "mode": args.mode,
                "device": chosen_device,
                "duckdb_threads": args.duckdb_threads,
                "seed": args.seed,
                "num_random_perturbations": args.num_random_perturbations,
                "num_random_generated": args.num_random_generated,
                "strict_gpu": args.strict_gpu,
            },
            "summary": summary,
            "results": [r.to_dict() for r in results],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {out_path}", flush=True)

    if summary["oracle_failed"] > 0:
        return 1
    if args.strict_gpu and (
        summary["gpu_fallbacks"] > 0
        or summary["perf_cliffs"] > 0
        or summary["run2_run3_anomalies"] > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
