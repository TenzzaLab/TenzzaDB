# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for TenzzaDB-native 100M performance gate runners (zero PyTorch)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.gpu_probe import (
    device_details,
    is_gpu_device,
    query_gpu_used_vram_mib,
    require_gpu_executed,
    resolve_device,
)
from verification.core.oracle import read_status, read_storage_stats

DEFAULT_CLICKBENCH_QUERIES_SQL = PROJECT_ROOT / "benchmarks" / "clickbench" / "queries.sql"


def resolve_required_path(
    cli_value: Path | str | None,
    env_vars: Sequence[str],
    flag_name: str,
) -> Path:
    """Resolve an input artifact path from CLI option or TENZZA_* environment variable."""
    raw: str | Path | None = cli_value
    if raw is None or str(raw).strip() == "":
        for key in env_vars:
            val = os.environ.get(key, "").strip()
            if val:
                raw = val
                break
    if raw is None or str(raw).strip() == "":
        env_hint = " or ".join(env_vars)
        raise ValueError(f"Missing required path: provide {flag_name} or set {env_hint}")
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{flag_name} path not found: {path}")
    return path


def load_queries_sql(path: Path = DEFAULT_CLICKBENCH_QUERIES_SQL) -> list[str]:
    """Load non-empty SQL statements line-by-line from a ClickBench queries.sql file."""
    return [
        ln.strip()
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("--")
    ]


def geomean(values: Sequence[float]) -> float:
    """Compute strict positive geometric mean."""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("Cannot compute geometric mean of empty sequence")
    if any(v <= 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError(f"Geometric mean requires strictly positive finite values; got {vals[:5]}")
    return math.exp(math.fsum(math.log(v) for v in vals) / len(vals))


def smooth_geomean_s(times_s: Sequence[float], shift_s: float = 0.01) -> float:
    """Compute ClickBench shifted geometric mean: exp(mean(log(t_i + 0.01))) - 0.01."""
    vals = [float(v) for v in times_s]
    if not vals:
        raise ValueError("Cannot compute smooth geometric mean of empty sequence")
    if any(v < 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError("Smooth geometric mean requires non-negative finite durations")
    return math.exp(math.fsum(math.log(v + shift_s) for v in vals) / len(vals)) - shift_s


def sample_vram_gib(
    storage_stats: dict[str, Any] | None = None,
    *,
    device_id: int = 0,
    baseline_external_mib: float = 0.0,
) -> float:
    """Sample current TenzzaDB process VRAM in GiB (subtracting pre-connect external GPU usage)."""
    candidates: list[float] = []
    smi_mib = query_gpu_used_vram_mib(device_id=device_id)
    if smi_mib is not None and math.isfinite(smi_mib):
        proc_mib = max(0.0, smi_mib - max(0.0, baseline_external_mib))
        candidates.append(proc_mib / 1024.0)
    if storage_stats:
        res_bytes = int(storage_stats.get("resident_bytes", 0) or 0)
        if res_bytes > 0:
            candidates.append(res_bytes / float(1 << 30))
    return max(candidates) if candidates else 0.0


def connect_tenzza(
    db_path: Path,
    *,
    mode: str = "gpu",
    device: str = "cuda:0",
    cpu_threads: int | None = None,
    require_native: bool = False,
    memory_limit: str = "16GB",
):
    """Open a read-only TenzzaDB connection over a DuckDB / companion .tzdb database."""
    import tenzza

    eff_device = resolve_device(device)
    eff_threads = cpu_threads if cpu_threads is not None else max(1, os.cpu_count() or 1)
    return tenzza.connect(
        str(db_path),
        mode=mode,
        device=eff_device,
        require_native=require_native,
        cpu_threads=eff_threads,
        memory_limit=memory_limit,
        read_only=True,
    )


def _detect_profile_json_sql(con: Any) -> str:
    """Resolve SELECT form for tenzza_last_profile_json() (table or scalar function)."""
    try:
        rows = con.execute(
            "SELECT function_type FROM duckdb_functions() "
            "WHERE function_name = 'tenzza_last_profile_json'"
        ).fetchall()
        types = {str(r[0]).lower() for r in rows if r and r[0] is not None}
        if types and "table" not in types:
            return "SELECT tenzza_last_profile_json()"
    except Exception:
        pass
    return "SELECT * FROM tenzza_last_profile_json()"


def capture_query_profile(con: Any, sql: str) -> dict[str, Any] | None:
    """Capture per-node GPU profiler JSON via EXPLAIN ANALYZE AFTER hot timing completes."""
    clean_sql = sql.strip().rstrip(";").strip()
    if not clean_sql:
        return None
    profile_sql = _detect_profile_json_sql(con)
    try:
        con.execute(f"EXPLAIN ANALYZE {clean_sql}").fetchall()
        row = con.execute(profile_sql).fetchone()
        if row is None or not row[0]:
            return None
        parsed = json.loads(str(row[0]))
        if isinstance(parsed, list):
            return {"nodes": parsed}
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def run_query_cold_hot(
    con: Any,
    sql: str,
    *,
    hot_runs: int = 3,
    capture_rows: bool = False,
    device_id: int = 0,
    profile: bool = False,
    baseline_external_mib: float = 0.0,
) -> tuple[dict[str, Any], list[tuple[Any, ...]] | None]:
    """Execute 1 cold run + ``hot_runs`` hot runs and collect 26-col status & VRAM.

    When ``profile=True``, profiler JSON is captured via a separate post-timing
    ``EXPLAIN ANALYZE`` pass so hot timing measurements remain 100% uninstrumented.
    """
    if hot_runs < 1:
        raise ValueError("hot_runs must be >= 1")
    st_before = read_status(con)
    cold_ms: float | None = None
    hot_ms: list[float] = []
    rows_out: list[tuple[Any, ...]] | None = None
    row_count = 0
    error: str | None = None
    peak_vram_gib = 0.0

    for run_idx in range(1 + hot_runs):
        t0 = time.perf_counter()
        try:
            rows = con.execute(sql).fetchall()
            dt_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        row_count = len(rows)
        if run_idx == 0:
            cold_ms = dt_ms
            if capture_rows:
                rows_out = rows
        else:
            hot_ms.append(dt_ms)

    st_after = read_status(con)
    ss_after = read_storage_stats(con)
    peak_vram_gib = max(peak_vram_gib, sample_vram_gib(ss_after, device_id=device_id, baseline_external_mib=baseline_external_mib))

    native_delta = int(st_after.get("native_query_executions", 0) or 0) - int(
        st_before.get("native_query_executions", 0) or 0
    )
    fallback_delta = int(st_after.get("cpu_fallback_executions", 0) or 0) - int(
        st_before.get("cpu_fallback_executions", 0) or 0
    )
    selected_engine = str(st_after.get("selected_engine", "") or "")
    children = int(st_after.get("native_physical_children", 0) or 0)
    gpu_executed = (
        error is None
        and native_delta > 0
        and fallback_delta == 0
        and selected_engine == "tenzza"
        and children == 0
    )

    record = {
        "ok": error is None and len(hot_ms) == hot_runs,
        "error": error,
        "row_count": row_count,
        "cold_ms": round(cold_ms, 4) if cold_ms is not None else None,
        "hot_runs_ms": [round(x, 4) for x in hot_ms],
        "hot_min_ms": round(min(hot_ms), 4) if hot_ms else None,
        "hot_median_ms": round(statistics.median(hot_ms), 4) if hot_ms else None,
        "selected_engine": selected_engine,
        "physical_variant": str(st_after.get("physical_variant", "") or ""),
        "kernel_tier": str(st_after.get("kernel_tier", "") or ""),
        "operator_family": str(st_after.get("operator_family", "") or ""),
        "support_code": str(st_after.get("support_code", "") or ""),
        "native_exec_delta": native_delta,
        "cpu_fallback_delta": fallback_delta,
        "gpu_executed": gpu_executed,
        "last_error": str(st_after.get("last_error", "") or ""),
        "resident_bytes": int(ss_after.get("resident_bytes", 0) or 0),
        "eviction_count": int(ss_after.get("eviction_count", 0) or 0),
        "peak_vram_gib": round(peak_vram_gib, 4),
    }
    if profile and error is None:
        prof_payload = capture_query_profile(con, sql)
        record["profile"] = prof_payload
        if isinstance(prof_payload, dict) and isinstance(prof_payload.get("nodes"), list):
            record["profile_variants"] = [
                str(node.get("chosen_variant", "") or "")
                for node in prof_payload["nodes"]
                if isinstance(node, dict) and str(node.get("chosen_variant", "") or "")
            ]
    return record, rows_out


def write_json_report(payload: dict[str, Any], out_path: Path | None) -> None:
    """Serialize report JSON cleanly with LF newline to file or stdout."""
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)


__all__ = [
    "DEFAULT_CLICKBENCH_QUERIES_SQL",
    "PROJECT_ROOT",
    "capture_query_profile",
    "connect_tenzza",
    "device_details",
    "geomean",
    "is_gpu_device",
    "load_queries_sql",
    "require_gpu_executed",
    "resolve_device",
    "resolve_required_path",
    "run_query_cold_hot",
    "sample_vram_gib",
    "smooth_geomean_s",
    "write_json_report",
]
