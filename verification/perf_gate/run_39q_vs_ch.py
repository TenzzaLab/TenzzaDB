# SPDX-License-Identifier: Apache-2.0
"""TenzzaDB-native paired 39Q performance gate vs local 32-thread ClickHouse baseline."""

from __future__ import annotations

import argparse
from collections import defaultdict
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
    load_queries_sql,
    require_gpu_executed,
    resolve_device,
    resolve_required_path,
    run_query_cold_hot,
    query_gpu_used_vram_mib,
    sample_vram_gib,
    write_json_report,
)


def _load_baseline_entries(baseline_path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "queries" in raw and isinstance(raw["queries"], dict):
        return {str(k): dict(v) for k, v in raw["queries"].items() if isinstance(v, dict)}
    if isinstance(raw, dict):
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    raise ValueError(f"Unsupported ClickHouse baseline JSON structure in {baseline_path}")


def _load_query_sql_map(
    baseline: dict[str, dict[str, Any]],
    queries_json: Path | None,
    queries_sql: Path | None,
) -> dict[str, str]:
    sql_map: dict[str, str] = {}
    for qid, meta in baseline.items():
        if isinstance(meta.get("sql"), str) and meta["sql"].strip():
            sql_map[qid] = meta["sql"].strip()

    if queries_json is not None:
        raw = json.loads(queries_json.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            src = raw.get("queries", raw)
            if isinstance(src, dict):
                for qid, val in src.items():
                    sql = val.get("sql") if isinstance(val, dict) else val
                    if isinstance(sql, str) and sql.strip():
                        sql_map[str(qid)] = sql.strip()
            elif isinstance(src, list):
                for item in src:
                    if isinstance(item, dict) and item.get("id") and item.get("sql"):
                        sql_map[str(item["id"])] = str(item["sql"]).strip()
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("id") and item.get("sql"):
                    sql_map[str(item["id"])] = str(item["sql"]).strip()

    if queries_sql is not None:
        stmts = load_queries_sql(queries_sql)
        ordered_keys = list(baseline.keys())
        for qid, stmt in zip(ordered_keys, stmts):
            sql_map.setdefault(qid, stmt)

    return sql_map


def run_39q_vs_ch(
    *,
    db_path: Path,
    ch_baseline_path: Path,
    queries_json: Path | None = None,
    queries_sql: Path | None = None,
    device: str = "cuda:0",
    mode: str = "gpu",
    hot_runs: int = 3,
    cpu_threads: int | None = None,
    require_native: bool = False,
    warmup: bool = True,
    profile: bool = False,
) -> dict[str, Any]:
    """Execute paired queries against a local 32-thread ClickHouse baseline JSON."""
    baseline = _load_baseline_entries(ch_baseline_path)
    sql_map = _load_query_sql_map(baseline, queries_json, queries_sql)
    missing_sql = [qid for qid in baseline if qid not in sql_map]
    if missing_sql:
        raise ValueError(
            "Missing SQL definitions for baseline query IDs "
            f"(first 5: {missing_sql[:5]}). Pass --queries-json / TENZZA_39Q_QUERIES_JSON "
            "or include 'sql' fields inside --ch-baseline."
        )

    eff_device = resolve_device(device)
    dev_idx = int(eff_device.split(":")[1]) if ":" in eff_device else 0
    hw = device_details(eff_device)

    records: list[dict[str, Any]] = []
    family_speedups: dict[str, list[float]] = defaultdict(list)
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

        for qid, ch_entry in baseline.items():
            sql = sql_map[qid]
            family = str(ch_entry.get("family", qid.split("_", 1)[0]))
            ch_med = float(ch_entry["median_ms"])
            rec, _ = run_query_cold_hot(
                con,
                sql,
                hot_runs=hot_runs,
                device_id=dev_idx,
                profile=profile,
                baseline_external_mib=baseline_external_mib,
            )
            tz_med = rec["hot_median_ms"]
            speedup = (ch_med / float(tz_med)) if (tz_med is not None and float(tz_med) > 0.0) else None
            rec.update(
                query_id=qid,
                family=family,
                sql=sql,
                ch_median_ms=round(ch_med, 4),
                speedup_vs_ch=round(speedup, 4) if speedup is not None else None,
            )
            if rec["ok"] and speedup is not None:
                family_speedups[family].append(speedup)
            peak_vram_gib = max(peak_vram_gib, float(rec["peak_vram_gib"]))
            records.append(rec)

        ss_end = read_storage_stats(con)
        evictions_after = int(ss_end.get("eviction_count", 0) or 0)
        peak_vram_gib = max(peak_vram_gib, sample_vram_gib(ss_end, device_id=dev_idx, baseline_external_mib=baseline_external_mib))

    all_speedups = [float(r["speedup_vs_ch"]) for r in records if r["ok"] and r["speedup_vs_ch"]]
    passed = sum(1 for r in records if r["ok"])
    gpu_cases_executed = sum(1 for r in records if r["gpu_executed"])

    summary: dict[str, Any] = {
        "benchmark": "paired_39q_vs_ch",
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "db_path": str(db_path),
        "ch_baseline_path": str(ch_baseline_path),
        "mode": mode,
        "hardware": hw,
        "hot_runs": hot_runs,
        "profile_enabled": bool(profile),
        "queries_total": len(baseline),
        "queries_passed": passed,
        "gpu_cases_executed": gpu_cases_executed,
        "geomean_speedup": round(geomean(all_speedups), 4) if all_speedups else None,
        "by_family_geomean_speedup": {
            fam: round(geomean(vals), 4) for fam, vals in sorted(family_speedups.items()) if vals
        },
        "peak_vram_gib": round(peak_vram_gib, 4),
        "baseline_external_vram_gib": round(baseline_external_mib / 1024.0, 4),
        "peak_gpu_total_vram_gib": round(peak_vram_gib + baseline_external_mib / 1024.0, 4),
        "evictions_before": evictions_before,
        "evictions_after": evictions_after,
        "evictions_delta": evictions_after - evictions_before,
        "queries": records,
    }
    if is_gpu_device(eff_device):
        require_gpu_executed(summary, device=eff_device, context="perf_gate.run_39q_vs_ch")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paired 39Q perf gate vs local 32-thread ClickHouse baseline.")
    p.add_argument("--db", type=Path, default=None, help="Path to hits.db (or TENZZA_BENCH_DB).")
    p.add_argument(
        "--ch-baseline",
        type=Path,
        default=None,
        help="Path to local 32t ClickHouse baseline JSON (or TENZZA_CH_BASELINE_JSON).",
    )
    p.add_argument(
        "--queries-json",
        type=Path,
        default=None,
        help="Optional public JSON mapping 39Q IDs to SQL (or TENZZA_39Q_QUERIES_JSON).",
    )
    p.add_argument(
        "--queries-sql",
        type=Path,
        default=None,
        help="Optional line-oriented SQL file aligned with --ch-baseline keys.",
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
    ch_baseline = resolve_required_path(
        args.ch_baseline, ("TENZZA_CH_BASELINE_JSON",), "--ch-baseline"
    )
    q_json: Path | None = None
    try:
        q_json = resolve_required_path(
            args.queries_json, ("TENZZA_39Q_QUERIES_JSON",), "--queries-json"
        )
    except ValueError:
        q_json = None
    report = run_39q_vs_ch(
        db_path=db_path,
        ch_baseline_path=ch_baseline,
        queries_json=q_json,
        queries_sql=args.queries_sql.expanduser().resolve() if args.queries_sql else None,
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
