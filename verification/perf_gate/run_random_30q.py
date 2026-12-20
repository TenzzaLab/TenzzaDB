# SPDX-License-Identifier: Apache-2.0
"""TenzzaDB-native public ClickBench/random 30Q 100M performance gate runner."""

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

from verification.core.oracle import read_storage_stats
from verification.perf_gate.common import (
    connect_tenzza,
    device_details,
    geomean,
    is_gpu_device,
    require_gpu_executed,
    resolve_device,
    resolve_required_path,
    run_query_cold_hot,
    query_gpu_used_vram_mib,
    sample_vram_gib,
    smooth_geomean_s,
    write_json_report,
)


def _load_random_queries(path: Path) -> list[tuple[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_queries = payload.get("queries") if isinstance(payload, dict) else payload
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError(f"Expected non-empty 'queries' list in {path}")
    items: list[tuple[str, str]] = []
    for idx, entry in enumerate(raw_queries, start=1):
        if isinstance(entry, dict):
            qid = str(entry.get("id") or f"q{idx:03d}")
            sql = str(entry.get("sql") or "").strip()
        elif isinstance(entry, str):
            qid = f"q{idx:03d}"
            sql = entry.strip()
        else:
            raise ValueError(f"Unsupported query entry at index {idx} in {path}")
        if not sql:
            raise ValueError(f"Empty SQL for {qid} in {path}")
        items.append((qid, sql))
    return items


def run_random_30q(
    *,
    db_path: Path,
    random_json: Path,
    device: str = "cuda:0",
    mode: str = "gpu",
    hot_runs: int = 3,
    cpu_threads: int | None = None,
    require_native: bool = False,
    warmup: bool = True,
    profile: bool = False,
) -> dict[str, Any]:
    """Execute 1 cold + ``hot_runs`` hot runs across the public ClickBench/random 30Q JSON."""
    queries = _load_random_queries(random_json)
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

        for qid, sql in queries:
            rec, _ = run_query_cold_hot(
                con,
                sql,
                hot_runs=hot_runs,
                device_id=dev_idx,
                profile=profile,
                baseline_external_mib=baseline_external_mib,
            )
            rec["query_id"] = qid
            rec["sql"] = sql
            peak_vram_gib = max(peak_vram_gib, float(rec["peak_vram_gib"]))
            records.append(rec)

        ss_end = read_storage_stats(con)
        evictions_after = int(ss_end.get("eviction_count", 0) or 0)
        peak_vram_gib = max(peak_vram_gib, sample_vram_gib(ss_end, device_id=dev_idx, baseline_external_mib=baseline_external_mib))

    cold_vals = [float(r["cold_ms"]) for r in records if r["cold_ms"] is not None]
    hot_min_vals = [float(r["hot_min_ms"]) for r in records if r["ok"] and r["hot_min_ms"] is not None]
    hot_med_vals = [float(r["hot_median_ms"]) for r in records if r["ok"] and r["hot_median_ms"] is not None]
    passed = sum(1 for r in records if r["ok"])
    gpu_cases_executed = sum(1 for r in records if r["gpu_executed"])

    summary: dict[str, Any] = {
        "benchmark": "clickbench_random_30q",
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "db_path": str(db_path),
        "random_json": str(random_json),
        "mode": mode,
        "hardware": hw,
        "hot_runs": hot_runs,
        "profile_enabled": bool(profile),
        "queries_total": len(queries),
        "queries_passed": passed,
        "gpu_cases_executed": gpu_cases_executed,
        "cold_sum_ms": round(sum(cold_vals), 3),
        "hot_sum_ms": round(sum(hot_min_vals), 3),
        "hot_gm_ms": round(geomean(hot_min_vals), 4) if hot_min_vals else None,
        "hot_median_gm_ms": round(geomean(hot_med_vals), 4) if hot_med_vals else None,
        "smooth_gm_ms": (
            round(smooth_geomean_s([ms / 1000.0 for ms in hot_min_vals], shift_s=0.01) * 1000.0, 4)
            if hot_min_vals
            else None
        ),
        "peak_vram_gib": round(peak_vram_gib, 4),
        "baseline_external_vram_gib": round(baseline_external_mib / 1024.0, 4),
        "peak_gpu_total_vram_gib": round(peak_vram_gib + baseline_external_mib / 1024.0, 4),
        "evictions_before": evictions_before,
        "evictions_after": evictions_after,
        "evictions_delta": evictions_after - evictions_before,
        "queries": records,
    }
    if is_gpu_device(eff_device):
        require_gpu_executed(summary, device=eff_device, context="perf_gate.run_random_30q")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TenzzaDB-native public ClickBench/random 30Q runner.")
    p.add_argument("--db", type=Path, default=None, help="Path to hits.db (or TENZZA_BENCH_DB).")
    p.add_argument(
        "--random-json",
        type=Path,
        default=None,
        help="Path to public ClickBench/random JSON (or TENZZA_RANDOM_30Q_JSON).",
    )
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
    random_json = resolve_required_path(
        args.random_json, ("TENZZA_RANDOM_30Q_JSON",), "--random-json"
    )
    report = run_random_30q(
        db_path=db_path,
        random_json=random_json,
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
