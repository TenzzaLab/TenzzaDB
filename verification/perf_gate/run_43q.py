# SPDX-License-Identifier: Apache-2.0
"""TenzzaDB-native 43-query ClickBench 100M performance gate runner."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import sys
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.compare import compare_query_results
from verification.core.oracle import read_storage_stats
from verification.perf_gate.common import (
    DEFAULT_CLICKBENCH_QUERIES_SQL,
    connect_tenzza,
    device_details,
    is_gpu_device,
    load_queries_sql,
    require_gpu_executed,
    resolve_device,
    resolve_required_path,
    run_query_cold_hot,
    query_gpu_used_vram_mib,
    sample_vram_gib,
    smooth_geomean_s,
    write_json_report,
)


def _load_oracle_answers(path: Path) -> dict[int, list[Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    answers: dict[int, list[Any]] = {}
    if isinstance(raw, dict):
        src = raw.get("queries", raw)
        if isinstance(src, dict):
            for key, val in src.items():
                qid = int(str(key).lstrip("qQ"))
                rows = val.get("rows", val) if isinstance(val, dict) else val
                answers[qid] = list(rows)
        elif isinstance(src, list):
            for idx, item in enumerate(src, start=1):
                qid = int(item.get("qid", idx)) if isinstance(item, dict) else idx
                rows = item.get("rows", []) if isinstance(item, dict) else item
                answers[qid] = list(rows)
    elif isinstance(raw, list):
        for idx, item in enumerate(raw, start=1):
            qid = int(item.get("qid", idx)) if isinstance(item, dict) else idx
            rows = item.get("rows", []) if isinstance(item, dict) else item
            answers[qid] = list(rows)
    return answers


def run_43q(
    *,
    db_path: Path,
    queries_path: Path = DEFAULT_CLICKBENCH_QUERIES_SQL,
    oracle_json: Path | None = None,
    device: str = "cuda:0",
    mode: str = "gpu",
    hot_runs: int = 3,
    cpu_threads: int | None = None,
    require_native: bool = False,
    warmup: bool = True,
    profile: bool = False,
) -> dict[str, Any]:
    """Execute 1 cold + ``hot_runs`` hot runs for all 43 ClickBench queries via ``tenzza``."""
    queries = load_queries_sql(queries_path)
    oracle_map = _load_oracle_answers(oracle_json) if oracle_json is not None else {}
    eff_device = resolve_device(device)
    dev_idx = int(eff_device.split(":")[1]) if ":" in eff_device else 0
    hw = device_details(eff_device)

    records: list[dict[str, Any]] = []
    peak_vram_gib = 0.0
    baseline_external_mib = float(query_gpu_used_vram_mib(device_id=dev_idx) or 0.0)
    evictions_before = 0
    evictions_after = 0

    with connect_tenzza(
        db_path,
        mode=mode,
        device=eff_device,
        cpu_threads=cpu_threads,
        require_native=require_native,
    ) as con:
        if warmup and is_gpu_device(eff_device):
            try:
                con.execute("SELECT * FROM tenzza_warmup()").fetchall()
            except Exception:
                pass
        ss_init = read_storage_stats(con)
        evictions_before = int(ss_init.get("eviction_count", 0) or 0)
        peak_vram_gib = max(peak_vram_gib, sample_vram_gib(ss_init, device_id=dev_idx, baseline_external_mib=baseline_external_mib))

        for qid, sql in enumerate(queries, start=1):
            rec, got_rows = run_query_cold_hot(
                con,
                sql,
                hot_runs=hot_runs,
                capture_rows=(qid in oracle_map),
                device_id=dev_idx,
                profile=profile,
                baseline_external_mib=baseline_external_mib,
            )
            rec["qid"] = qid
            rec["sql"] = sql
            if qid in oracle_map and rec["ok"] and got_rows is not None:
                ok, reason = compare_query_results(got_rows, oracle_map[qid], sql)
                rec["oracle_ok"] = ok
                rec["oracle_reason"] = reason
                if not ok:
                    rec["ok"] = False
            peak_vram_gib = max(peak_vram_gib, float(rec["peak_vram_gib"]))
            records.append(rec)

        ss_end = read_storage_stats(con)
        evictions_after = int(ss_end.get("eviction_count", 0) or 0)
        peak_vram_gib = max(peak_vram_gib, sample_vram_gib(ss_end, device_id=dev_idx, baseline_external_mib=baseline_external_mib))

    cold_ms_vals = [float(r["cold_ms"]) for r in records if r["cold_ms"] is not None]
    hot_min_ms_vals = [float(r["hot_min_ms"]) for r in records if r["hot_min_ms"] is not None]
    hot_med_ms_vals = [float(r["hot_median_ms"]) for r in records if r["hot_median_ms"] is not None]
    passed = sum(1 for r in records if r["ok"])
    gpu_cases_executed = sum(1 for r in records if r["gpu_executed"])

    smooth_gm_s_val = (
        smooth_geomean_s([ms / 1000.0 for ms in hot_min_ms_vals], shift_s=0.01)
        if hot_min_ms_vals
        else None
    )

    summary: dict[str, Any] = {
        "benchmark": "clickbench_43q",
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "db_path": str(db_path),
        "queries_path": str(queries_path),
        "mode": mode,
        "hardware": hw,
        "hot_runs": hot_runs,
        "profile_enabled": bool(profile),
        "queries_total": len(queries),
        "queries_passed": passed,
        "gpu_cases_executed": gpu_cases_executed,
        "cold_sum_ms": round(sum(cold_ms_vals), 3),
        "cold_sum_s": round(sum(cold_ms_vals) / 1000.0, 4),
        "hot_sum_ms": round(sum(hot_min_ms_vals), 3),
        "hot_sum_s": round(sum(hot_min_ms_vals) / 1000.0, 4),
        "hot_median_sum_ms": round(sum(hot_med_ms_vals), 3),
        "smooth_gm_s": round(smooth_gm_s_val, 6) if smooth_gm_s_val is not None else None,
        "smooth_gm_ms": round(smooth_gm_s_val * 1000.0, 3) if smooth_gm_s_val is not None else None,
        "peak_vram_gib": round(peak_vram_gib, 4),
        "baseline_external_vram_gib": round(baseline_external_mib / 1024.0, 4),
        "peak_gpu_total_vram_gib": round(peak_vram_gib + baseline_external_mib / 1024.0, 4),
        "evictions_before": evictions_before,
        "evictions_after": evictions_after,
        "evictions_delta": evictions_after - evictions_before,
        "oracle_checked": len(oracle_map),
        "oracle_passed": sum(1 for r in records if r.get("oracle_ok") is True),
        "queries": records,
    }
    if is_gpu_device(eff_device):
        require_gpu_executed(summary, device=eff_device, context="perf_gate.run_43q")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TenzzaDB-native 43Q ClickBench 100M perf gate runner.")
    p.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Path to hits.db (or set TENZZA_BENCH_DB / TENZZA_CLICKBENCH_DB).",
    )
    p.add_argument(
        "--queries",
        type=Path,
        default=DEFAULT_CLICKBENCH_QUERIES_SQL,
        help="Path to ClickBench queries.sql (default: benchmarks/clickbench/queries.sql).",
    )
    p.add_argument("--oracle-json", type=Path, default=None, help="Optional DuckDB oracle answers JSON.")
    p.add_argument("--device", default="cuda:0", help="Target device (default: cuda:0).")
    p.add_argument("--mode", default="gpu", choices=("gpu", "auto", "duckdb"), help="Execution mode.")
    p.add_argument("--hot-runs", type=int, default=3, help="Number of hot repetitions after cold run.")
    p.add_argument("--threads", type=int, default=None, help="Optional DuckDB CPU thread cap.")
    p.add_argument("--require-native", action="store_true", help="Fail closed on CPU fallback.")
    p.add_argument("--no-warmup", action="store_true", help="Skip tenzza_warmup() pre-warm.")
    p.add_argument(
        "--profile",
        action="store_true",
        help="Capture post-timing EXPLAIN ANALYZE profiler JSON via tenzza_last_profile_json() per query.",
    )
    p.add_argument("--out", type=Path, default=None, help="Output JSON report path (default: stdout).")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    db_path = resolve_required_path(args.db, ("TENZZA_BENCH_DB", "TENZZA_CLICKBENCH_DB"), "--db")
    report = run_43q(
        db_path=db_path,
        queries_path=args.queries.expanduser().resolve(),
        oracle_json=args.oracle_json.expanduser().resolve() if args.oracle_json else None,
        device=args.device,
        mode=args.mode,
        hot_runs=args.hot_runs,
        cpu_threads=args.threads,
        require_native=args.require_native,
        warmup=not args.no_warmup,
        profile=args.profile,
    )
    write_json_report(report, args.out)
    return 0 if report["queries_passed"] == report["queries_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
