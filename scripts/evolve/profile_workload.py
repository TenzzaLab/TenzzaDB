#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Workload hotspot profiler for autonomous kernel evolution.

Profiles a general SQL workload (or structured execution trace JSON) via
``tenzza_status()`` and ``tenzza_storage_stats()``, aggregates latency by
``(logical_op_class, physical_variant, operator_family, fallback_reason)``,
and emits a sanitized machine-readable JSON hotspot dossier with zero raw
table/column/query-literal leakage.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Sequence

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_SRC = PROJECT_ROOT / "python"
for _p in (str(PYTHON_SRC), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402

VALID_LOGICAL_OP_CLASSES: tuple[str, ...] = (
    "SCAN_FILTER",
    "EXPR_EVAL",
    "STRING_OP",
    "GROUPED_AGG",
    "UNGROUPED_AGG",
    "HASH_JOIN",
    "SORT_TOPN",
    "WINDOW",
    "SET_OP",
    "LIMIT_OFFSET",
)

_VARIANT_PREFIX_TO_OP_CLASS: tuple[tuple[str, str], ...] = (
    ("scan.", "SCAN_FILTER"),
    ("expr.", "EXPR_EVAL"),
    ("str.", "STRING_OP"),
    ("agg.a0_", "UNGROUPED_AGG"),
    ("agg.u", "UNGROUPED_AGG"),
    ("agg.", "GROUPED_AGG"),
    ("join.", "HASH_JOIN"),
    ("sort.", "SORT_TOPN"),
    ("window.", "WINDOW"),
    ("setop.", "SET_OP"),
    ("limit.", "LIMIT_OFFSET"),
)

_FAMILY_TO_OP_CLASS: dict[str, str] = {
    "point_select_fixed": "SCAN_FILTER",
    "streaming_sparse_filtered_scan": "SCAN_FILTER",
    "storage_pruned_empty": "SCAN_FILTER",
    "filtered_scan": "SCAN_FILTER",
    "empty_result": "SCAN_FILTER",
    "linear_aggregate_scan": "EXPR_EVAL",
    "constant_row": "EXPR_EVAL",
    "expression_get": "EXPR_EVAL",
    "filtered_string_contains_count": "STRING_OP",
    "streaming_text_min": "STRING_OP",
    "filtered_string_contains_grouped_agg": "STRING_OP",
    "ungrouped_string_distinct": "STRING_OP",
    "grouped_string_key_agg": "STRING_OP",
    "grouped_string_count_topn": "STRING_OP",
    "grouped_string_distinct_agg": "STRING_OP",
    "grouped_fixed_length_avg_topn": "STRING_OP",
    "streaming_length_avg": "STRING_OP",
    "ungrouped_fixed_aggregate": "UNGROUPED_AGG",
    "storage_minmax": "UNGROUPED_AGG",
    "ungrouped_fixed_distinct": "UNGROUPED_AGG",
    "streaming_fixed_integer_sum": "UNGROUPED_AGG",
    "ungrouped_aggregate_scan": "UNGROUPED_AGG",
    "grouped_fixed_count_topn": "GROUPED_AGG",
    "subtree_grouped_fixed_multi_agg": "GROUPED_AGG",
    "selective_grouped_topn": "GROUPED_AGG",
    "grouped_aggregate_scan": "GROUPED_AGG",
    "grouped_pair_heavy_agg": "GROUPED_AGG",
    "grouped_fixed_distinct_topn": "GROUPED_AGG",
    "grouped_composite_string_count_topn": "GROUPED_AGG",
    "streaming_numeric_count": "GROUPED_AGG",
    "streaming_fixed_distinct": "GROUPED_AGG",
    "streaming_pair_stats": "GROUPED_AGG",
    "streaming_temporal_count": "GROUPED_AGG",
    "streaming_sparse_fixed_count": "GROUPED_AGG",
    "streaming_compact_count": "GROUPED_AGG",
    "streaming_compact_case": "GROUPED_AGG",
    "join_ungrouped_aggregate": "HASH_JOIN",
    "stage_graph": "HASH_JOIN",
    "persistent_join_decimal_agg": "HASH_JOIN",
    "filtered_order_topn": "SORT_TOPN",
    "ordered_filtered_scan": "SORT_TOPN",
    "window": "WINDOW",
    "set_op": "SET_OP",
    "limit_unordered_fast": "LIMIT_OFFSET",
    "limit_slice": "LIMIT_OFFSET",
}


def classify_logical_op_class(
    *,
    physical_variant: str = "",
    operator_family: str = "",
    kernel_tier: str = "",
    hint: str = "",
) -> str:
    """Map telemetry fields onto one of the 10 bounded LogicalOpClass names (or FALLBACK)."""
    norm_hint = hint.strip().upper()
    if norm_hint in VALID_LOGICAL_OP_CLASSES:
        return norm_hint

    variant = (physical_variant or "").strip().lower()
    for prefix, op_cls in _VARIANT_PREFIX_TO_OP_CLASS:
        if variant.startswith(prefix):
            return op_cls

    family = (operator_family or "").strip().lower()
    if family in _FAMILY_TO_OP_CLASS:
        return _FAMILY_TO_OP_CLASS[family]

    tier = (kernel_tier or "").strip().lower()
    if tier == "duckdb_fallback" or family in ("duckdb", "subtree_cpu_fallback") or variant == "duckdb":
        return "FALLBACK"

    return "SCAN_FILTER"


def derive_fallback_reason(status: dict[str, Any]) -> str:
    """Return empty string for native executions or a normalized fallback reason."""
    selected_engine = str(status.get("selected_engine", "")).strip().lower()
    kernel_tier = str(status.get("kernel_tier", "")).strip().lower()
    operator_family = str(status.get("operator_family", "")).strip().lower()
    support_code = str(status.get("support_code", "")).strip()

    if selected_engine == "tenzza" and kernel_tier not in ("duckdb_fallback", "none"):
        return ""
    if operator_family == "subtree_cpu_fallback":
        return "subtree_cpu_fallback"
    if support_code and support_code not in ("SUPPORTED", "NOT_EVALUATED"):
        return support_code
    if kernel_tier == "duckdb_fallback" or selected_engine == "duckdb":
        return "duckdb_fallback"
    return "unexecuted"


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def anonymize_query_id(raw_id: str, sql_text: str) -> str:
    """Produce a leakage-free deterministic fingerprint for a profiled statement."""
    digest = hashlib.sha256(f"{raw_id}\n{sql_text}".encode("utf-8")).hexdigest()[:12]
    return f"stmt_{digest}"


@dataclass(frozen=True)
class TraceSample:
    stmt_fingerprint: str
    elapsed_ms: float
    logical_op_class: str
    physical_variant: str
    operator_family: str
    kernel_tier: str
    fallback_reason: str
    selected_engine: str
    native_compute_ms: float
    native_scan_ms: float
    storage_backend: str
    io_transport: str
    col_layout: str
    rg_pruned: int
    rg_loaded: int
    rg_scan_fallback_count: int
    eviction_count: int
    resident_bytes: int
    row_count: int


def aggregate_hotspots(
    samples: Sequence[TraceSample],
    *,
    top_k: int = 10,
) -> dict[str, Any]:
    """Aggregate execution samples by (logical_op_class, physical_variant, operator_family, fallback_reason)."""
    buckets: dict[tuple[str, str, str, str], list[TraceSample]] = {}
    for sample in samples:
        key = (
            sample.logical_op_class,
            sample.physical_variant or "none",
            sample.operator_family or "none",
            sample.fallback_reason,
        )
        buckets.setdefault(key, []).append(sample)

    total_ms = sum(s.elapsed_ms for s in samples)
    hotspots: list[dict[str, Any]] = []
    for (op_cls, variant, family, fb_reason), items in buckets.items():
        latencies = sorted(s.elapsed_ms for s in items)
        bucket_total = sum(latencies)
        share_pct = (bucket_total / total_ms * 100.0) if total_ms > 0.0 else 0.0
        unique_stmts = sorted({s.stmt_fingerprint for s in items})
        tiers = sorted({s.kernel_tier for s in items if s.kernel_tier})
        backends = sorted({s.storage_backend for s in items if s.storage_backend})
        transports = sorted({s.io_transport for s in items if s.io_transport})
        layouts = sorted({s.col_layout for s in items if s.col_layout})

        hotspots.append(
            {
                "logical_op_class": op_cls,
                "physical_variant": variant,
                "operator_family": family,
                "fallback_reason": fb_reason,
                "kernel_tiers": tiers,
                "statement_count": len(unique_stmts),
                "execution_count": len(items),
                "total_ms": round(bucket_total, 4),
                "mean_ms": round(statistics.fmean(latencies), 4),
                "p50_ms": round(_percentile(latencies, 50.0), 4),
                "p95_ms": round(_percentile(latencies, 95.0), 4),
                "max_ms": round(latencies[-1], 4),
                "share_pct": round(share_pct, 2),
                "native_compute_ms_total": round(sum(s.native_compute_ms for s in items), 4),
                "native_scan_ms_total": round(sum(s.native_scan_ms for s in items), 4),
                "storage_backends": backends,
                "io_transports": transports,
                "col_layouts": layouts,
                "rg_pruned_total": sum(s.rg_pruned for s in items),
                "rg_loaded_total": sum(s.rg_loaded for s in items),
                "rg_scan_fallback_total": sum(s.rg_scan_fallback_count for s in items),
                "eviction_count_max": max((s.eviction_count for s in items), default=0),
                "resident_bytes_max": max((s.resident_bytes for s in items), default=0),
                "statement_fingerprints": unique_stmts,
            }
        )

    hotspots.sort(
        key=lambda item: (
            -float(item["total_ms"]),
            item["logical_op_class"],
            item["physical_variant"],
            item["operator_family"],
        )
    )
    ranked = hotspots[: max(1, int(top_k))]

    top_gap: dict[str, Any] | None = None
    if ranked:
        lead = ranked[0]
        if lead["fallback_reason"]:
            gap_kind = "fallback_gap"
        elif "tier1" in lead["kernel_tiers"] and "tier2" not in lead["kernel_tiers"]:
            gap_kind = "tier_upgrade_opportunity"
        else:
            gap_kind = "fused_kernel_optimization"
        top_gap = {
            "logical_op_class": lead["logical_op_class"],
            "current_physical_variant": lead["physical_variant"],
            "current_operator_family": lead["operator_family"],
            "fallback_reason": lead["fallback_reason"],
            "gap_kind": gap_kind,
            "latency_share_pct": lead["share_pct"],
            "total_ms": lead["total_ms"],
        }

    return {
        "schema_version": 1,
        "total_samples": len(samples),
        "total_elapsed_ms": round(total_ms, 4),
        "unique_buckets": len(hotspots),
        "top_hotspot": top_gap,
        "hotspots": ranked,
    }


def _build_synthetic_workload_db(db_path: Path, row_count: int = 8192) -> list[dict[str, str]]:
    """Build a strictly neutral synthetic checkpointed table and query list."""
    con = duckdb.connect(os.fspath(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE t_prof_synth AS
            SELECT
                CAST(i AS BIGINT) AS k_id,
                CAST(i % 24 AS INTEGER) AS k_grp,
                CAST(i % 5 AS SMALLINT) AS k_flag,
                CAST(((i * 37) % 10000) - 500 AS BIGINT) AS v_num,
                CASE
                    WHEN i % 8 = 0 THEN ''
                    WHEN i % 8 IN (1, 2) THEN 'tok_alpha_' || CAST(i % 16 AS VARCHAR)
                    WHEN i % 8 IN (3, 4) THEN 'tok_beta_' || CAST(i % 16 AS VARCHAR)
                    ELSE 'tok_gamma_' || CAST(i % 32 AS VARCHAR)
                END AS s_val
            FROM range({int(row_count)}) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    return [
        {
            "id": "synth_ungrp_agg",
            "logical_op_class_hint": "UNGROUPED_AGG",
            "sql": "SELECT COUNT(*), SUM(v_num) FROM t_prof_synth",
        },
        {
            "id": "synth_grp_topn",
            "logical_op_class_hint": "GROUPED_AGG",
            "sql": (
                "SELECT k_grp, COUNT(*) AS cnt "
                "FROM t_prof_synth GROUP BY k_grp ORDER BY cnt DESC LIMIT 5"
            ),
        },
        {
            "id": "synth_str_contains",
            "logical_op_class_hint": "STRING_OP",
            "sql": "SELECT COUNT(*) FROM t_prof_synth WHERE s_val LIKE '%alpha%'",
        },
        {
            "id": "synth_filtered_topn",
            "logical_op_class_hint": "SORT_TOPN",
            "sql": (
                "SELECT k_grp, v_num FROM t_prof_synth "
                "WHERE k_flag = 1 ORDER BY v_num DESC LIMIT 10"
            ),
        },
    ]


def _load_workload_queries(
    *,
    workload_spec_path: Path | None,
    sql_file_path: Path | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Load query list and optional setup SQL from spec JSON or SQL file."""
    if workload_spec_path is not None:
        raw = json.loads(workload_spec_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            queries = [
                (
                    {"id": f"q_{idx}", "sql": str(item)}
                    if isinstance(item, str)
                    else dict(item)
                )
                for idx, item in enumerate(raw)
            ]
            return queries, None
        if isinstance(raw, dict):
            queries = [
                (
                    {"id": f"q_{idx}", "sql": str(item)}
                    if isinstance(item, str)
                    else dict(item)
                )
                for idx, item in enumerate(raw.get("queries", []))
            ]
            setup_sql = raw.get("setup_sql")
            return queries, str(setup_sql) if setup_sql else None
        raise ValueError(f"Unsupported workload spec format in {workload_spec_path}")

    if sql_file_path is not None:
        text = sql_file_path.read_text(encoding="utf-8")
        stmts = [s.strip() for s in text.split(";") if s.strip()]
        return [{"id": f"sql_{idx}", "sql": stmt} for idx, stmt in enumerate(stmts)], None

    return [], None


def profile_trace_json(trace_path: Path, *, top_k: int = 10) -> dict[str, Any]:
    """Aggregate hotspots from a pre-recorded structured execution trace JSON."""
    payload = json.loads(trace_path.read_text(encoding="utf-8"))
    entries = payload.get("samples", payload) if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        raise ValueError(f"Trace JSON must be a list or dict with 'samples': {trace_path}")

    samples: list[TraceSample] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        status_obj = entry.get("status", entry)
        storage_obj = entry.get("storage_stats", entry)
        variant = str(status_obj.get("physical_variant", "") or "")
        family = str(status_obj.get("operator_family", "") or "")
        tier = str(status_obj.get("kernel_tier", "") or "")
        hint = str(entry.get("logical_op_class", "") or "")
        fb_reason = str(entry.get("fallback_reason", "") or derive_fallback_reason(status_obj))
        op_cls = classify_logical_op_class(
            physical_variant=variant,
            operator_family=family,
            kernel_tier=tier,
            hint=hint,
        )
        raw_id = str(entry.get("id", f"trace_{idx}"))
        samples.append(
            TraceSample(
                stmt_fingerprint=anonymize_query_id(raw_id, raw_id),
                elapsed_ms=float(entry.get("elapsed_ms", 0.0)),
                logical_op_class=op_cls,
                physical_variant=variant,
                operator_family=family,
                kernel_tier=tier,
                fallback_reason=fb_reason,
                selected_engine=str(status_obj.get("selected_engine", "") or ""),
                native_compute_ms=float(status_obj.get("native_compute_time_ns", 0.0)) / 1e6,
                native_scan_ms=float(status_obj.get("native_scan_time_ns", 0.0)) / 1e6,
                storage_backend=str(storage_obj.get("storage_backend", "duckdb") or "duckdb"),
                io_transport=str(storage_obj.get("io_transport", "pread") or "pread"),
                col_layout=str(storage_obj.get("col_layout", "COL_ABSENT") or "COL_ABSENT"),
                rg_pruned=int(storage_obj.get("rg_pruned", 0) or 0),
                rg_loaded=int(storage_obj.get("rg_loaded", 0) or 0),
                rg_scan_fallback_count=int(storage_obj.get("rg_scan_fallback_count", 0) or 0),
                eviction_count=int(storage_obj.get("eviction_count", 0) or 0),
                resident_bytes=int(storage_obj.get("resident_bytes", 0) or 0),
                row_count=int(entry.get("row_count", 0) or 0),
            )
        )

    report = aggregate_hotspots(samples, top_k=top_k)
    report["source"] = "trace_json"
    return report


def profile_live_workload(
    *,
    database: str | Path,
    queries: Sequence[dict[str, Any]],
    mode: str = "auto",
    device: str = "auto",
    read_only: bool = False,
    cpu_threads: int = 4,
    warmup: int = 1,
    repeats: int = 3,
    extension_path: Path | None = None,
    disable_execution_cache: bool = False,
    top_k: int = 10,
) -> dict[str, Any]:
    """Execute SQL statements via tenzza.connect and aggregate status/storage hotspots."""
    samples: list[TraceSample] = []
    with tenzza.connect(
        os.fspath(database),
        mode=mode,
        device=device,
        read_only=read_only,
        cpu_threads=cpu_threads,
        extension_path=extension_path,
    ) as conn:
        _ = disable_execution_cache

        for idx, item in enumerate(queries):
            sql = str(item["sql"])
            raw_id = str(item.get("id", f"q_{idx}"))
            hint = str(item.get("logical_op_class_hint", item.get("logical_op_class", "")) or "")
            q_repeats = int(item.get("repeats", repeats))
            fp = anonymize_query_id(raw_id, sql)

            for _ in range(max(0, warmup)):
                conn.execute(sql).fetchall()

            for _ in range(max(1, q_repeats)):
                t0 = time.perf_counter()
                rows = conn.execute(sql).fetchall()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                status = conn.status() if callable(getattr(conn, "status", None)) else tenzza.status(conn)
                try:
                    storage = conn.storage_stats() if callable(getattr(conn, "storage_stats", None)) else tenzza.storage_stats(conn)
                except Exception:
                    storage = {}
                variant = str(status.get("physical_variant", "") or "")
                family = str(status.get("operator_family", "") or "")
                tier = str(status.get("kernel_tier", "") or "")
                fb_reason = derive_fallback_reason(status)
                op_cls = classify_logical_op_class(
                    physical_variant=variant,
                    operator_family=family,
                    kernel_tier=tier,
                    hint=hint,
                )
                samples.append(
                    TraceSample(
                        stmt_fingerprint=fp,
                        elapsed_ms=elapsed_ms,
                        logical_op_class=op_cls,
                        physical_variant=variant,
                        operator_family=family,
                        kernel_tier=tier,
                        fallback_reason=fb_reason,
                        selected_engine=str(status.get("selected_engine", "") or ""),
                        native_compute_ms=float(status.get("native_compute_time_ns", 0) or 0) / 1e6,
                        native_scan_ms=float(status.get("native_scan_time_ns", 0) or 0) / 1e6,
                        storage_backend=str(storage.get("storage_backend", "duckdb") or "duckdb"),
                        io_transport=str(storage.get("io_transport", "pread") or "pread"),
                        col_layout=str(storage.get("col_layout", "COL_ABSENT") or "COL_ABSENT"),
                        rg_pruned=int(storage.get("rg_pruned", 0) or 0),
                        rg_loaded=int(storage.get("rg_loaded", 0) or 0),
                        rg_scan_fallback_count=int(storage.get("rg_scan_fallback_count", 0) or 0),
                        eviction_count=int(storage.get("eviction_count", 0) or 0),
                        resident_bytes=int(storage.get("resident_bytes", 0) or 0),
                        row_count=len(rows),
                    )
                )

    report = aggregate_hotspots(samples, top_k=top_k)
    report["source"] = "live_sql"
    report["execution_config"] = {
        "mode": mode,
        "device": device,
        "read_only": read_only,
        "cpu_threads": cpu_threads,
        "warmup": warmup,
        "repeats": repeats,
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Profile SQL workloads or structured execution traces via tenzza_status() "
            "and tenzza_storage_stats(), emitting a sanitized JSON hotspot dossier."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--workload-spec",
        type=Path,
        help="Path to JSON workload spec containing queries (and optional setup_sql).",
    )
    source.add_argument(
        "--sql-file",
        type=Path,
        help="Path to a UTF-8 SQL file (semicolon-delimited statements) to profile.",
    )
    source.add_argument(
        "--trace-json",
        type=Path,
        help="Path to pre-recorded execution trace JSON for offline hotspot aggregation.",
    )
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Run a built-in neutral synthetic multi-operator workload for smoke profiling.",
    )
    parser.add_argument(
        "--database",
        default=":memory:",
        help="Target DuckDB database path (ignored for --trace-json / --synthetic).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "gpu", "duckdb"),
        default="auto",
        help="Execution mode (default: auto).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device: auto, cpu, gpu, cuda:N, or gpu:N (default: auto).",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Open DuckDB database read-only to enable compressed GPU residency.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="DuckDB CPU thread cap (1..host cores; default: 4).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup iterations per query before timing (default: 1).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed iterations per query (default: 3).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=8192,
        help="Row count for --synthetic table generation (default: 8192).",
    )
    parser.add_argument(
        "--disable-execution-cache",
        action="store_true",
        help="Disable small-table execution cache so physical kernels execute directly.",
    )
    parser.add_argument(
        "--extension",
        type=Path,
        default=None,
        help="Optional explicit path to tenzza.duckdb_extension.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Maximum hotspot buckets to emit (default: 10).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path to write the JSON hotspot dossier.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    max_threads = max(1, int(os.environ.get("TENZZA_MAX_CPU_THREADS", "0") or 0) or (os.cpu_count() or 1))
    if not 1 <= args.cpu_threads <= max_threads:
        print(f"ERROR: --cpu-threads must be between 1 and {max_threads}.", file=sys.stderr)
        return 2

    if args.trace_json is not None:
        if not args.trace_json.is_file():
            print(f"ERROR: trace JSON not found: {args.trace_json}", file=sys.stderr)
            return 2
        report = profile_trace_json(args.trace_json, top_k=args.top_k)
    elif args.synthetic:
        with tempfile.TemporaryDirectory(prefix="tenzza_profile_") as td:
            db_path = Path(td) / "synthetic_profile.duckdb"
            queries = _build_synthetic_workload_db(db_path, row_count=args.synthetic_rows)
            report = profile_live_workload(
                database=db_path,
                queries=queries,
                mode=args.mode,
                device=args.device,
                read_only=True,
                cpu_threads=args.cpu_threads,
                warmup=args.warmup,
                repeats=args.repeats,
                extension_path=args.extension,
                disable_execution_cache=args.disable_execution_cache,
                top_k=args.top_k,
            )
    else:
        queries, setup_sql = _load_workload_queries(
            workload_spec_path=args.workload_spec,
            sql_file_path=args.sql_file,
        )
        if not queries:
            print("ERROR: workload contains zero SQL queries.", file=sys.stderr)
            return 2
        if setup_sql and args.database == ":memory:":
            with tempfile.TemporaryDirectory(prefix="tenzza_profile_") as td:
                db_path = Path(td) / "workload_profile.duckdb"
                setup_con = duckdb.connect(os.fspath(db_path), config={"threads": "4"})
                try:
                    setup_con.execute(setup_sql)
                    setup_con.execute("CHECKPOINT")
                finally:
                    setup_con.close()
                report = profile_live_workload(
                    database=db_path,
                    queries=queries,
                    mode=args.mode,
                    device=args.device,
                    read_only=True,
                    cpu_threads=args.cpu_threads,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    extension_path=args.extension,
                    disable_execution_cache=args.disable_execution_cache,
                    top_k=args.top_k,
                )
        else:
            report = profile_live_workload(
                database=args.database,
                queries=queries,
                mode=args.mode,
                device=args.device,
                read_only=args.read_only,
                cpu_threads=args.cpu_threads,
                warmup=args.warmup,
                repeats=args.repeats,
                extension_path=args.extension,
                disable_execution_cache=args.disable_execution_cache,
                top_k=args.top_k,
            )

    rendered = json.dumps(report, indent=2, sort_keys=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
