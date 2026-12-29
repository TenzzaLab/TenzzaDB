#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-NVMe ext4 O_DIRECT cold-run & tight-VRAM OOC benchmark harness (Spec v3 AC-8 / V3).

Compares TenzzaDB `GpuScheduler` (`tenzza_scheduler='gpu'`) against `CpuScheduler`
(`tenzza_scheduler='cpu'`) across 4 cold/out-of-core `.tzdb` vNext workloads using
fresh interleaved subprocesses (`cpu -> gpu -> cpu -> gpu`), asserting:
  1. Target `--data-dir` resides on real `ext4` (not `tmpfs`/`ramfs`).
  2. `os.O_DIRECT` + 4 KiB page-aligned read succeeds directly on the `.tzdb` file.
  3. Every cold measurement subprocess starts with `tenzza_storage_stats().resident_bytes == 0`
     after dropping OS page cache via `posix_fadvise(..., POSIX_FADV_DONTNEED)`.
  4. Bit-exact parity across every run, `active_scheduler == 'gpu'`,
     `gpu_fallback_to_cpu_count == 0`, `waves_executed > 0`, and `io_transport == 'io_uring'`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _candidate in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_DATA_DIR = Path("/home/hzhang/.cache/tenzza/bench_ooc")
DEFAULT_VRAM_BUDGET_MB = 256
DEFAULT_INTERLEAVE = 2
DEFAULT_ROWS_PER_256MB = 50_000_000  # ~2.80 GiB .tzdb vNext (~11.2x 256 MiB budget)
DIM_SEL_ROWS = 2_048

ALL_WORKLOAD_NAMES: tuple[str, ...] = (
    "sparse_selective_cold_scan",
    "cold_sip_bloom_join",
    "ooc_dense_cold_scan",
    "ooc_high_ndv_spill_agg",
)

WORKLOAD_SPECS: dict[str, dict[str, Any]] = {
    "sparse_selective_cold_scan": {
        "sql": (
            "SELECT grp, COUNT(*) AS cnt, SUM(p0) AS s0, SUM(p1) AS s1, SUM(p2) AS s2, "
            "SUM(p3) AS s3, SUM(p4) AS s4, SUM(p5) AS s5, SUM(val) AS sv "
            "FROM fact_ooc WHERE sel_k = 7 GROUP BY grp"
        ),
        "speedup_target": 2.0,
        "require_subpages_skipped": True,
        "require_coalesced_ios": False,
        "require_spill": False,
    },
    "cold_sip_bloom_join": {
        "sql": (
            "SELECT f.grp, COUNT(*) AS cnt, SUM(f.p0) AS s0, SUM(f.p1) AS s1, "
            "SUM(f.p2) AS s2, SUM(f.p3) AS s3, SUM(f.val) AS sv, SUM(d.dpay) AS sd "
            "FROM fact_ooc f JOIN dim_sel d ON f.join_k = d.k GROUP BY f.grp"
        ),
        "speedup_target": 1.5,
        "require_subpages_skipped": True,
        "require_coalesced_ios": False,
        "require_spill": False,
    },
    "ooc_dense_cold_scan": {
        "sql": (
            "SELECT grp, COUNT(*) AS cnt, SUM(p0) AS s0, SUM(p1) AS s1, SUM(p2) AS s2, "
            "SUM(p3) AS s3, SUM(p4) AS s4, SUM(p5) AS s5, SUM(val) AS sv "
            "FROM fact_ooc WHERE id >= 0 GROUP BY grp"
        ),
        "speedup_target": 1.25,
        "require_subpages_skipped": False,
        "require_coalesced_ios": True,
        "require_spill": False,
    },
    "ooc_high_ndv_spill_agg": {
        "sql": (
            "SELECT hi_ndv_k, COUNT(*) AS cnt, SUM(val) AS sv, MIN(val) AS mnv, MAX(val) AS mxv "
            "FROM fact_ooc GROUP BY hi_ndv_k"
        ),
        "speedup_target": None,
        "require_subpages_skipped": False,
        "require_coalesced_ios": False,
        "require_spill": True,
    },
}


class _ArbitratorStats(ctypes.Structure):
    _fields_ = [
        ("total_vram_bytes", ctypes.c_uint64),
        ("effective_budget_bytes", ctypes.c_uint64),
        ("store_live_bytes", ctypes.c_uint64),
        ("store_pinned_bytes", ctypes.c_uint64),
        ("query_live_bytes", ctypes.c_uint64),
        ("query_peak_bytes", ctypes.c_uint64),
        ("query_pool_cached_bytes", ctypes.c_uint64),
        ("scratch_live_bytes", ctypes.c_uint64),
        ("host_spill_live_bytes", ctypes.c_uint64),
        ("host_spill_peak_bytes", ctypes.c_uint64),
        ("spill_out_bytes_total", ctypes.c_uint64),
        ("spill_in_bytes_total", ctypes.c_uint64),
        ("driver_alloc_count", ctypes.c_uint64),
        ("slab_reuse_count", ctypes.c_uint64),
        ("reclaim_tier1_count", ctypes.c_uint64),
        ("reclaim_tier2_count", ctypes.c_uint64),
        ("reclaim_tier3_spill_count", ctypes.c_uint64),
        ("unified_memory", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
    ]


def _query_live_vram_bytes(device_id: int = 0) -> int | None:
    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return None
    eng_path = None
    for line in maps_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "libtenzza_engine.so" in line:
            eng_path = line.split()[-1]
            break
    if eng_path is None:
        return None
    lib = ctypes.CDLL(eng_path)
    fn = lib.tenzza_mem_arbitrator_stats
    fn.argtypes = [ctypes.c_int32, ctypes.POINTER(_ArbitratorStats)]
    fn.restype = ctypes.c_int32
    st = _ArbitratorStats()
    if fn(device_id, ctypes.byref(st)) != 0:
        return None
    return int(st.query_live_bytes)


def _check_ext4_filesystem(data_dir: Path, allow_non_ext4: bool) -> str:
    data_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["df", "-T", str(data_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"unexpected `df -T` output for {data_dir}: {proc.stdout!r}")
    fs_type = lines[-1].split()[1]
    if fs_type != "ext4" and not allow_non_ext4:
        raise RuntimeError(
            f"--data-dir {data_dir} resides on filesystem '{fs_type}', not real 'ext4' "
            "(tmpfs/ramfs benchmarks are forbidden by AC-8; pass --allow-non-ext4 only "
            "for non-AC-8 testing)"
        )
    return fs_type


def _probe_o_direct(tzdb_path: Path) -> dict[str, Any]:
    if not hasattr(os, "O_DIRECT"):
        raise RuntimeError("os.O_DIRECT is unavailable on this platform")
    flags = os.O_RDONLY | os.O_DIRECT
    fd = os.open(str(tzdb_path), flags)
    try:
        mm = mmap.mmap(-1, 4096)
        try:
            n_read = os.preadv(fd, [mm], 0)
            if n_read != 4096:
                raise RuntimeError(f"O_DIRECT aligned read returned {n_read} bytes (expected 4096)")
            magic = bytes(mm[:8])
            if magic != b"TZDB0001":
                raise RuntimeError(f"O_DIRECT read bad .tzdb magic {magic!r} from {tzdb_path}")
        finally:
            mm.close()
    finally:
        os.close(fd)
    return {"o_direct_ok": True, "magic": "TZDB0001", "aligned_bytes_read": 4096}


def _drop_os_page_cache(paths: list[Path]) -> None:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    for p in paths:
        if not p.is_file():
            continue
        fd = os.open(str(p), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _compute_default_rows(vram_budget_mb: int) -> int:
    # Target ~2.8-3.2 GiB on disk at 256 MiB (~11-13x OOC) and scale cleanly for larger budgets.
    scale = max(1.0, float(vram_budget_mb) / 256.0)
    return int(DEFAULT_ROWS_PER_256MB * scale)


def _compute_hi_ndv(rows: int) -> int:
    if rows >= 20_000_000:
        return 2_000_000
    if rows >= 8_000_000:
        return 1_000_000
    return max(16_384, rows // 8)


def _worktree_subprocess_env(vram_budget_mb: int) -> dict[str, str]:
    env = os.environ.copy()
    py_entries = [str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)]
    existing_py = env.get("PYTHONPATH", "")
    if existing_py:
        for item in existing_py.split(os.pathsep):
            if item and item not in py_entries:
                py_entries.append(item)
    env["PYTHONPATH"] = os.pathsep.join(py_entries)
    env.setdefault("TENZZA_PROJECT_ROOT", str(PROJECT_ROOT))
    default_ext = (
        PROJECT_ROOT
        / "extension"
        / "build"
        / "release"
        / "extension"
        / "tenzza"
        / "tenzza.duckdb_extension"
    )
    if default_ext.is_file():
        env.setdefault("TENZZA_EXTENSION_PATH", str(default_ext))
    env["TENZZA_VRAM_BUDGET_MB"] = str(vram_budget_mb)
    env.pop("TENZZA_SCHEDULER", None)
    return env


def _ensure_dataset(
    data_dir: Path,
    rows: int,
    regenerate: bool,
    cpu_threads: int,
) -> dict[str, Any]:
    import duckdb
    import tenzza

    shell_db = data_dir / "bench_ooc.duckdb"
    tzdb_path = data_dir / "bench_ooc.fact_ooc.tzdb"
    manifest_path = data_dir / "manifest.json"
    hi_ndv = _compute_hi_ndv(rows)

    if not regenerate and manifest_path.is_file() and shell_db.is_file() and tzdb_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("schema_version") == MANIFEST_SCHEMA_VERSION
                and manifest.get("rows") == rows
                and manifest.get("hi_ndv") == hi_ndv
                and manifest.get("has_subpage_index") is True
                and int(manifest.get("tzdb_bytes", 0)) == tzdb_path.stat().st_size
            ):
                manifest["reused"] = True
                return manifest
        except (ValueError, OSError):
            pass

    t0 = time.perf_counter()
    for stale in (shell_db, Path(str(shell_db) + ".wal"), tzdb_path, manifest_path):
        if stale.exists():
            stale.unlink()

    # 1. Create shell DuckDB with 0-row fact_ooc stub + populated small dim_sel dimension.
    shell = duckdb.connect(str(shell_db), config={"threads": str(cpu_threads)})
    try:
        shell.execute(
            f"""
            CREATE TABLE fact_ooc (
                id BIGINT,
                sel_k INTEGER,
                join_k BIGINT,
                grp INTEGER,
                hi_ndv_k BIGINT,
                p0 BIGINT,
                p1 BIGINT,
                p2 BIGINT,
                p3 BIGINT,
                p4 BIGINT,
                p5 BIGINT,
                val BIGINT
            );
            CREATE TABLE dim_sel AS
            SELECT
                CAST(i AS BIGINT) AS k,
                CAST(i * 10 + 1 AS BIGINT) AS dpay
            FROM range({DIM_SEL_ROWS}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        shell.close()

    # 2. Stream-generate multi-GB .tzdb vNext directly via COPY (FORMAT TENZZA, SUBPAGE_INDEX true).
    #    - sel_k = 7 occurs ONLY in sub-page 0 of every RG (15/16 payload sub-pages skipped)
    #    - join_k matches dim_sel [0..2047] ONLY in sub-page 0 of every RG (15/16 Bloom-pruned)
    #    - p0..p5, val use 56-bit pseudo-random signed integers -> ~7-8B/row CONTIGUOUS_INNER
    gen_con = tenzza.connect(
        ":memory:",
        mode="auto",
        device="cpu",
        cpu_threads=cpu_threads,
        memory_limit="8GB",
    )
    try:
        gen_sql = f"""
        COPY (
            SELECT
                CAST(i AS BIGINT) AS id,
                CASE
                    WHEN (i % 122880) < 7680 AND (i % 16) = 0 THEN 7::INTEGER
                    ELSE CAST(100 + ((i * 2654435761) & 65535) AS INTEGER)
                END AS sel_k,
                CASE
                    WHEN (i % 122880) < 7680 AND (i % 8) = 0 THEN CAST(i % {DIM_SEL_ROWS} AS BIGINT)
                    ELSE CAST(1000000 + ((i * 2654435761) & 16777215) AS BIGINT)
                END AS join_k,
                CAST(((i * 2654435761) >> 24) & 63 AS INTEGER) AS grp,
                CAST((i * 104729) % {hi_ndv} AS BIGINT) AS hi_ndv_k,
                CAST((hash(i + 1) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p0,
                CAST((hash(i + 2) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p1,
                CAST((hash(i + 3) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p2,
                CAST((hash(i + 4) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p3,
                CAST((hash(i + 5) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p4,
                CAST((hash(i + 6) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p5,
                CAST((hash(i + 7) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS val
            FROM range({rows}) t(i)
        ) TO '{tzdb_path}' (FORMAT TENZZA, CODEC 'none', SUBPAGE_INDEX true)
        """
        gen_con.execute(gen_sql)

        info_rows = gen_con.execute(
            "SELECT * FROM tenzza_tzdb_info(?)", [str(tzdb_path)]
        ).fetchall()
        if not info_rows or not all(bool(r[7]) is True for r in info_rows):
            raise RuntimeError(
                f"Generated .tzdb missing has_subpage_index=True: {info_rows!r}"
            )
    finally:
        gen_con.close()

    # Touch shell_db mtime older than tzdb_path to ensure companion freshness check passes cleanly.
    tz_stat = tzdb_path.stat()
    if shell_db.stat().st_mtime_ns >= tz_stat.st_mtime_ns:
        older_ns = tz_stat.st_mtime_ns - 1_000_000
        os.utime(shell_db, ns=(older_ns, older_ns))

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "rows": rows,
        "hi_ndv": hi_ndv,
        "dim_sel_rows": DIM_SEL_ROWS,
        "shell_db": str(shell_db),
        "tzdb_path": str(tzdb_path),
        "tzdb_bytes": tz_stat.st_size,
        "tzdb_gib": round(tz_stat.st_size / float(1024**3), 4),
        "has_subpage_index": True,
        "gen_elapsed_sec": round(time.perf_counter() - t0, 3),
        "reused": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _digest_rows(rows: list[tuple[Any, ...]]) -> dict[str, Any]:
    rows_sorted = sorted(rows, key=lambda r: tuple("" if v is None else v for v in r))
    hasher = hashlib.sha256()
    for row in rows_sorted:
        hasher.update(("|".join("NULL" if v is None else str(v) for v in row) + "\n").encode("utf-8"))
    out: dict[str, Any] = {
        "row_count": len(rows_sorted),
        "sha256": hasher.hexdigest(),
    }
    if len(rows_sorted) <= 256:
        out["sample_rows"] = [[None if v is None else str(v) for v in r] for r in rows_sorted[:8]]
    return out


def _run_worker(worker_spec_json: str) -> int:
    import tenzza

    spec = json.loads(worker_spec_json)
    shell_db = spec["shell_db"]
    scheduler = spec["scheduler"]
    device = spec["device"]
    cpu_threads = int(spec["cpu_threads"])
    workload_name = spec["workload"]
    sql = WORKLOAD_SPECS[workload_name]["sql"]

    with tenzza.connect(
        shell_db,
        mode="auto",
        device=device,
        scheduler=scheduler,
        read_only=True,
        cpu_threads=cpu_threads,
        memory_limit="8GB",
    ) as con:
        t_warm = time.perf_counter()
        tenzza.warmup(con)
        warmup_ms = (time.perf_counter() - t_warm) * 1000.0

        pre_storage = tenzza.storage_stats(con)
        pre_resident_bytes = int(pre_storage["resident_bytes"])
        if pre_resident_bytes != 0:
            raise RuntimeError(
                f"Cold-start invariant violated before query: resident_bytes={pre_resident_bytes} != 0"
            )

        t0 = time.perf_counter()
        rows = con.execute(sql).fetchall()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        post_sched = tenzza.scheduler_stats(con).to_dict()
        post_storage = dict(tenzza.storage_stats(con))
        post_status = tenzza.status(con).to_dict()
        post_query_live_vram = _query_live_vram_bytes(0)

    digest = _digest_rows(rows)
    result = {
        "workload": workload_name,
        "scheduler": scheduler,
        "warmup_ms": round(warmup_ms, 3),
        "elapsed_ms": round(elapsed_ms, 3),
        "pre_resident_bytes": pre_resident_bytes,
        "post_query_live_vram_bytes": post_query_live_vram,
        "digest": digest,
        "scheduler_stats": post_sched,
        "storage_stats": post_storage,
        "status_summary": {
            "selected_engine": post_status["selected_engine"],
            "physical_variant": post_status["physical_variant"],
            "kernel_tier": post_status["kernel_tier"],
            "cpu_fallback_executions": int(post_status["cpu_fallback_executions"]),
            "native_query_executions": int(post_status["native_query_executions"]),
            "last_error": post_status["last_error"],
        },
    }
    print(json.dumps(result))
    return 0


def _spawn_cold_run(
    *,
    shell_db: Path,
    tzdb_path: Path,
    workload: str,
    scheduler: str,
    device: str,
    vram_budget_mb: int,
    cpu_threads: int,
) -> dict[str, Any]:
    _drop_os_page_cache([tzdb_path, shell_db])
    worker_spec = json.dumps(
        {
            "shell_db": str(shell_db),
            "workload": workload,
            "scheduler": scheduler,
            "device": device,
            "cpu_threads": cpu_threads,
        }
    )
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--_worker-spec", worker_spec],
        cwd=PROJECT_ROOT,
        env=_worktree_subprocess_env(vram_budget_mb),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Cold worker failed (workload={workload}, scheduler={scheduler}, rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"Empty worker output for workload={workload}, scheduler={scheduler}")
    return json.loads(lines[-1])


def _resolve_device(explicit: str | None) -> str:
    if explicit:
        return explicit
    from tenzza._probe import detect_gpu_device

    detected = detect_gpu_device()
    if detected is None:
        raise RuntimeError("No GPU device detected; pass --device explicitly on a GPU host")
    return detected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_gpu_scheduler_ooc.py",
        description=(
            "Real-NVMe ext4 O_DIRECT cold-run & tight-VRAM OOC benchmark comparing "
            "GpuScheduler vs CpuScheduler in interleaved fresh subprocesses (Spec v3 AC-8)."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory on real ext4 NVMe storage for .tzdb dataset (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--vram-budget-mb",
        type=int,
        default=DEFAULT_VRAM_BUDGET_MB,
        help=f"TENZZA_VRAM_BUDGET_MB cap per cold subprocess (default: {DEFAULT_VRAM_BUDGET_MB})",
    )
    parser.add_argument(
        "--interleave",
        type=int,
        default=DEFAULT_INTERLEAVE,
        help=f"Number of interleaved cpu->gpu rounds per workload (default: {DEFAULT_INTERLEAVE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write structured JSON benchmark report",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Force regeneration of the .tzdb vNext dataset in --data-dir",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help=(
            "Optional row count override (default sizes .tzdb >= 10x VRAM budget, "
            f"e.g. {DEFAULT_ROWS_PER_256MB:,} rows at 256 MiB)"
        ),
    )
    parser.add_argument(
        "--workloads",
        default=",".join(ALL_WORKLOAD_NAMES),
        help=f"Comma-separated subset of workloads (default: {','.join(ALL_WORKLOAD_NAMES)})",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional GPU device specifier (default: auto-detect)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="Per-subprocess DuckDB CPU thread count (default: 4)",
    )
    parser.add_argument(
        "--allow-non-ext4",
        action="store_true",
        help="Test-only override allowing non-ext4 filesystems (never enabled by default)",
    )
    parser.add_argument(
        "--no-enforce-perf-targets",
        action="store_true",
        help="Do not fail exit code on AC-8 speedup / OOC-ratio thresholds (smoke testing only)",
    )
    parser.add_argument("--_worker-spec", default=None, help=argparse.SUPPRESS)
    return parser


def _print_summary_table(report: dict[str, Any]) -> None:
    print("\n=== TenzzaDB GpuScheduler Real-NVMe ext4 O_DIRECT Cold/OOC Benchmark ===")
    ds = report["dataset"]
    print(
        f"Data dir: {report['data_dir']} (fs={report['fs_type']}, O_DIRECT={report['o_direct_probe']['o_direct_ok']})\n"
        f"Dataset : {ds['rows']:,} rows, {ds['tzdb_gib']:.3f} GiB .tzdb vNext "
        f"({report['ooc_ratio']:.2f}x of {report['vram_budget_mb']} MiB VRAM budget, "
        f"reused={ds['reused']})"
    )
    header = (
        f"{'Workload':<28} {'CPU med(ms)':>11} {'GPU med(ms)':>11} {'Speedup':>8} "
        f"{'Waves':>6} {'SP_Read':>8} {'SP_Skip':>8} {'CoalIO':>7} {'SpillMB':>8} {'Transport':>9} {'AC-8':>6}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, w in report["workloads"].items():
        tel = w["gpu_telemetry"]
        spill_mb = tel["spill_bytes"] / float(1024**2)
        status = "PASS" if w["ac8_pass"] else "FAIL"
        print(
            f"{name:<28} {w['cpu_median_ms']:>11.2f} {w['gpu_median_ms']:>11.2f} "
            f"{w['speedup_median']:>7.2f}x {tel['waves_executed']:>6} {tel['subpages_read']:>8} "
            f"{tel['subpages_skipped']:>8} {tel['coalesced_ios']:>7} {spill_mb:>8.1f} "
            f"{tel['io_transport']:>9} {status:>6}"
        )
    print(f"\nOverall correctness & cold-start gates: {'PASS' if report['all_functional_pass'] else 'FAIL'}")
    print(f"Overall AC-8 gates                    : {'PASS' if report['all_ac8_pass'] else 'FAIL'}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args._worker_spec is not None:
        return _run_worker(args._worker_spec)

    if args.vram_budget_mb <= 0:
        parser.error("--vram-budget-mb must be > 0")
    if args.interleave <= 0:
        parser.error("--interleave must be >= 1")

    selected_workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    unknown = [w for w in selected_workloads if w not in WORKLOAD_SPECS]
    if unknown or not selected_workloads:
        parser.error(
            f"invalid --workloads {unknown!r}; valid choices are {', '.join(ALL_WORKLOAD_NAMES)}"
        )

    rows = args.rows if args.rows is not None else _compute_default_rows(args.vram_budget_mb)
    if rows < 122_881:
        parser.error("--rows must be >= 122881 so multi-RG 16-way sub-pages are active")

    device = _resolve_device(args.device)
    fs_type = _check_ext4_filesystem(args.data_dir, args.allow_non_ext4)
    dataset = _ensure_dataset(args.data_dir, rows, args.regenerate, args.cpu_threads)
    shell_db = Path(dataset["shell_db"])
    tzdb_path = Path(dataset["tzdb_path"])
    o_direct_probe = _probe_o_direct(tzdb_path)

    budget_bytes = args.vram_budget_mb * 1024 * 1024
    ooc_ratio = dataset["tzdb_bytes"] / float(budget_bytes)

    workload_reports: dict[str, Any] = {}
    all_functional_pass = True
    all_ac8_pass = True

    for wname in selected_workloads:
        spec = WORKLOAD_SPECS[wname]
        cpu_runs: list[dict[str, Any]] = []
        gpu_runs: list[dict[str, Any]] = []

        for _round in range(args.interleave):
            cpu_runs.append(
                _spawn_cold_run(
                    shell_db=shell_db,
                    tzdb_path=tzdb_path,
                    workload=wname,
                    scheduler="cpu",
                    device=device,
                    vram_budget_mb=args.vram_budget_mb,
                    cpu_threads=args.cpu_threads,
                )
            )
            gpu_runs.append(
                _spawn_cold_run(
                    shell_db=shell_db,
                    tzdb_path=tzdb_path,
                    workload=wname,
                    scheduler="gpu",
                    device=device,
                    vram_budget_mb=args.vram_budget_mb,
                    cpu_threads=args.cpu_threads,
                )
            )

        # Bit-exact parity across all runs (CPU and GPU).
        ref_digest = cpu_runs[0]["digest"]
        parity_ok = all(
            r["digest"]["row_count"] == ref_digest["row_count"]
            and r["digest"]["sha256"] == ref_digest["sha256"]
            for r in (*cpu_runs, *gpu_runs)
        )
        cold_start_ok = all(r["pre_resident_bytes"] == 0 for r in (*cpu_runs, *gpu_runs))

        gpu_checks: list[str] = []
        if not parity_ok:
            gpu_checks.append("parity_mismatch")
        if not cold_start_ok:
            gpu_checks.append("resident_bytes_nonzero_at_start")

        for idx, gr in enumerate(gpu_runs):
            st = gr["scheduler_stats"]
            if st["active_scheduler"] != "gpu":
                gpu_checks.append(f"run{idx}:active_scheduler={st['active_scheduler']}")
            if int(st["gpu_fallback_to_cpu_count"]) != 0:
                gpu_checks.append(f"run{idx}:fallback={st['gpu_fallback_to_cpu_count']}")
            if int(st["waves_executed"]) <= 0:
                gpu_checks.append(f"run{idx}:waves_executed=0")
            if st["io_transport"] != "io_uring":
                gpu_checks.append(f"run{idx}:io_transport={st['io_transport']}")
            if spec["require_subpages_skipped"] and int(st["subpages_skipped"]) <= 0:
                gpu_checks.append(f"run{idx}:subpages_skipped=0")
            if spec["require_coalesced_ios"] and int(st["coalesced_ios"]) <= 0:
                gpu_checks.append(f"run{idx}:coalesced_ios=0")
            if gr["post_query_live_vram_bytes"] not in (None, 0):
                gpu_checks.append(f"run{idx}:vram_leak={gr['post_query_live_vram_bytes']}")

        cpu_times = [r["elapsed_ms"] for r in cpu_runs]
        gpu_times = [r["elapsed_ms"] for r in gpu_runs]
        cpu_med = statistics.median(cpu_times)
        gpu_med = statistics.median(gpu_times)
        cpu_min = min(cpu_times)
        gpu_min = min(gpu_times)
        speedup_med = cpu_med / gpu_med if gpu_med > 0 else 0.0
        speedup_min = cpu_min / gpu_min if gpu_min > 0 else 0.0

        last_gpu_st = gpu_runs[-1]["scheduler_stats"]
        ac8_failures = list(gpu_checks)
        if spec["require_spill"]:
            for idx, gr in enumerate(gpu_runs):
                st = gr["scheduler_stats"]
                if int(st["spill_bytes"]) <= 0 or int(st["unspill_bytes"]) <= 0:
                    ac8_failures.append(
                        f"run{idx}:spill={st['spill_bytes']},unspill={st['unspill_bytes']}"
                    )
                if int(gr["storage_stats"]["eviction_count"]) != 0:
                    ac8_failures.append(f"run{idx}:eviction_count={gr['storage_stats']['eviction_count']}")
        target = spec["speedup_target"]
        if target is not None and speedup_med < float(target):
            ac8_failures.append(f"speedup={speedup_med:.2f}x<{target:.2f}x")

        functional_pass = len(gpu_checks) == 0
        ac8_pass = len(ac8_failures) == 0
        all_functional_pass = all_functional_pass and functional_pass
        all_ac8_pass = all_ac8_pass and ac8_pass

        workload_reports[wname] = {
            "cpu_runs_ms": cpu_times,
            "gpu_runs_ms": gpu_times,
            "cpu_median_ms": round(cpu_med, 3),
            "cpu_min_ms": round(cpu_min, 3),
            "gpu_median_ms": round(gpu_med, 3),
            "gpu_min_ms": round(gpu_min, 3),
            "speedup_median": round(speedup_med, 3),
            "speedup_min": round(speedup_min, 3),
            "speedup_target": target,
            "parity_ok": parity_ok,
            "cold_start_ok": cold_start_ok,
            "result_digest": ref_digest,
            "gpu_telemetry": {
                "active_scheduler": last_gpu_st["active_scheduler"],
                "io_transport": last_gpu_st["io_transport"],
                "gpu_fallback_to_cpu_count": int(last_gpu_st["gpu_fallback_to_cpu_count"]),
                "waves_executed": int(last_gpu_st["waves_executed"]),
                "subpages_read": int(last_gpu_st["subpages_read"]),
                "subpages_skipped": int(last_gpu_st["subpages_skipped"]),
                "coalesced_ios": int(last_gpu_st["coalesced_ios"]),
                "ring_wait_us": int(last_gpu_st["ring_wait_us"]),
                "spill_bytes": int(last_gpu_st["spill_bytes"]),
                "unspill_bytes": int(last_gpu_st["unspill_bytes"]),
                "vram_pool_bytes": int(last_gpu_st["vram_pool_bytes"]),
            },
            "cpu_status_summary": cpu_runs[-1]["status_summary"],
            "functional_pass": functional_pass,
            "ac8_pass": ac8_pass,
            "failures": ac8_failures,
        }

    if not args.no_enforce_perf_targets and ooc_ratio < 5.0:
        all_ac8_pass = False

    report = {
        "schema_version": 1,
        "data_dir": str(args.data_dir),
        "fs_type": fs_type,
        "o_direct_probe": o_direct_probe,
        "device": device,
        "vram_budget_mb": args.vram_budget_mb,
        "interleave": args.interleave,
        "ooc_ratio": round(ooc_ratio, 3),
        "dataset": dataset,
        "workloads": workload_reports,
        "all_functional_pass": all_functional_pass,
        "all_ac8_pass": all_ac8_pass,
    }
    _print_summary_table(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.output}")

    if not all_functional_pass:
        return 1
    if not args.no_enforce_perf_targets and not all_ac8_pass:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
