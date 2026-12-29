# SPDX-License-Identifier: Apache-2.0
"""Regression tests for non-blocking async FusedAggModuleCache (e5filt / e5agg):

1. Cold cache miss on unforced queries never stalls on synchronous NVRTC/hipRTC
   compilation, falls back cleanly on GPU (0 CPU fallbacks, exact DuckDB parity),
   populates the in-memory & persistent disk cache asynchronously in the background,
   and hits synchronously on subsequent runs and warm process restarts.
2. Explicit sync forcing (TENZZA_JIT_SYNC_COMPILE=1) deterministically compiles
   and populates the disk cache synchronously on Run 1.
3. Short-lived processes exiting while background e5filt/e5agg compiles are in
   flight (TENZZA_JIT_DISK_CACHE=0) join cleanly with 0 SIGABRT / 0 SIGSEGV.
4. Pure-CPU DuckDB 1.3.0 oracle sanity check verifies the test dataset & queries
   even on CPU-only environments.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    try:
        from tenzza._probe import detect_gpu_device, find_engine_library

        if find_engine_library() is None:
            return None
        return detect_gpu_device()
    except Exception:
        return None


_GPU_DEVICE = _detect_gpu_device()
_REQUIRES_GPU = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="E5 async JIT GPU tests require a built native engine and GPU device",
)

N_ROWS = 40_000


def _build_test_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE async_e5_t AS
            SELECT
                i::BIGINT AS id,
                (i % 17)::INTEGER AS g1,
                (i % 11)::INTEGER AS g2,
                CASE WHEN i % 23 = 0 THEN NULL ELSE (i % 100)::INTEGER END AS a,
                CASE WHEN i % 29 = 0 THEN NULL ELSE ((i * 7) % 100)::INTEGER END AS b,
                CASE WHEN i % 31 = 0 THEN NULL ELSE ((i * 13) % 60)::INTEGER END AS c,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (((i * 11) % 500) - 200)::BIGINT END AS val
            FROM range({N_ROWS}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def _make_queries(lo_a: int, hi_b: int, mod_k: int) -> dict[str, str]:
    return {
        # Plain ORDER BY without LIMIT avoids ExecuteFusedExprSortTopN interception and uses
        # non-throwing fixed-width predicates on >= 32,768 rows so StoreScanFixedBits routes
        # directly through EvalFixedPredsDirectToBitmaskOnGpu -> TryRunE5BitmaskFilter (e5filt_*).
        "e5_filter_proj": (
            f"SELECT id, a, b FROM async_e5_t "
            f"WHERE a > {lo_a} AND b < {hi_b} AND (c >= {mod_k} OR a >= {lo_a + 30}) "
            f"AND g1 = {mod_k} AND g2 = {(mod_k + 2) % 11} "
            f"ORDER BY id"
        ),
        "e5_ungrouped_agg": (
            f"SELECT COUNT(*) AS cnt, SUM(val) AS sv, "
            f"SUM(((a * 3 + b * 5) - (c * 2)) + CASE WHEN a > {lo_a + 15} THEN b ELSE c END) AS se "
            f"FROM async_e5_t "
            f"WHERE a > {lo_a} AND b < {hi_b} AND ((a + b) % {mod_k}) <> 0"
        ),
        "e5_grouped_agg": (
            f"SELECT (g1 % 7) AS k1, (g2 % 5) AS k2, COUNT(*) AS cnt, "
            f"SUM(val) AS sv, MIN(val) AS mn, MAX(val) AS mx "
            f"FROM async_e5_t "
            f"WHERE a >= {lo_a} AND b <= {hi_b} "
            f"GROUP BY 1, 2 ORDER BY 1, 2"
        ),
    }


def _norm_rows(rows: list[Any]) -> list[tuple[Any, ...]]:
    return [tuple(r) for r in rows]


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}"
    )
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for ci, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(ev):
                    assert math.isnan(av), f"{ctx}: row {idx} col {ci}: {av!r} != NaN"
                else:
                    assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                        f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                    )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _run_cpu_oracle(db_path: Path, queries: dict[str, str]) -> dict[str, list[tuple[Any, ...]]]:
    con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        return {name: con.execute(sql).fetchall() for name, sql in queries.items()}
    finally:
        con.close()


def _run_isolated_python(
    script: str,
    env_overrides: dict[str, str | None],
) -> dict[str, Any]:
    env = os.environ.copy()
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed with rc={proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"Missing RESULT_JSON line in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


_TEARDOWN_DISTINCT_QUERIES: tuple[str, ...] = (
    (
        "SELECT id, a, b FROM async_e5_t "
        "WHERE a > 5 AND b < 85 AND (c >= 4 OR b <= 60) AND g1 = 3 AND g2 = 2 "
        "ORDER BY id"
    ),
    (
        "SELECT id, a, c FROM async_e5_t "
        "WHERE a >= 10 AND (b < 70 OR c > 10) AND val IS NOT NULL AND g1 = 4 AND g2 = 5 "
        "ORDER BY id"
    ),
    (
        "SELECT COUNT(*), SUM(val), SUM(a * 3 + b * 5) "
        "FROM async_e5_t WHERE a > 8 AND b < 80"
    ),
    (
        "SELECT (g1 % 7) AS gk, COUNT(*), MIN(val), MAX(val), AVG(val) "
        "FROM async_e5_t WHERE a > 4 AND c < 50 GROUP BY 1"
    ),
    (
        "SELECT (g1 % 5) AS k1, (g2 % 4) AS k2, COUNT(*), "
        "SUM(CASE WHEN a > 20 THEN val + b ELSE val - c END) "
        "FROM async_e5_t WHERE b >= 5 AND a <= 90 GROUP BY 1, 2"
    ),
)


def test_e5_async_queries_duckdb_cpu_oracle_sanity(tmp_path: Path) -> None:
    """Pure-CPU DuckDB 1.3.0 dry-run validating dataset & query invariants."""
    db_path = tmp_path / "cpu_oracle.duckdb"
    _build_test_db(db_path)

    q1 = _make_queries(lo_a=10, hi_b=85, mod_k=5)
    q2 = _make_queries(lo_a=18, hi_b=75, mod_k=7)
    r1 = _run_cpu_oracle(db_path, q1)
    r2 = _run_cpu_oracle(db_path, q2)

    assert len(r1["e5_filter_proj"]) > 0
    assert len(r2["e5_filter_proj"]) > 0
    assert r1["e5_filter_proj"] != r2["e5_filter_proj"]
    assert r1["e5_ungrouped_agg"][0][0] > 0
    assert r2["e5_ungrouped_agg"][0][0] > 0
    assert len(r1["e5_grouped_agg"]) == 35
    assert len(r2["e5_grouped_agg"]) == 35
    # Verify perturbed literals produce distinct results while sharing identical IR structure.
    assert r1["e5_ungrouped_agg"] != r2["e5_ungrouped_agg"]

    td = _run_cpu_oracle(db_path, {f"td_{i}": sql for i, sql in enumerate(_TEARDOWN_DISTINCT_QUERIES)})
    assert all(len(rows) > 0 for rows in td.values())


@_REQUIRES_GPU
def test_e5_cold_miss_nonblocking_and_warm_reuse_parity(tmp_path: Path) -> None:
    """Cold miss must execute non-blocking on GPU, warm disk cache asynchronously,
    and reuse cached binaries across literal perturbations & fresh restarts.
    """
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / "async_cold_warm.duckdb"
    jit_cache_dir = tmp_path / "jit_cache"
    jit_cache_dir.mkdir(parents=True, exist_ok=True)
    _build_test_db(db_path)

    q1 = _make_queries(lo_a=10, hi_b=85, mod_k=5)
    q2 = _make_queries(lo_a=18, hi_b=75, mod_k=7)
    exp1 = _run_cpu_oracle(db_path, q1)
    exp2 = _run_cpu_oracle(db_path, q2)

    cold_script = f"""
import json
import sys
import time
from pathlib import Path

for p in ({str(PROJECT_ROOT)!r}, {str(PROJECT_ROOT / "python")!r}):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza

db_path = {str(db_path)!r}
device = {device!r}
jit_cache_dir = Path({str(jit_cache_dir)!r})
q1 = {json.dumps(q1)}
q2 = {json.dumps(q2)}

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2)
try:
    # Warm up connection & table scan metadata before timing cold E5 queries.
    warm_cnt = con.execute("SELECT COUNT(*) FROM async_e5_t").fetchall()
    assert warm_cnt == [({N_ROWS},)], warm_cnt

    t0 = time.perf_counter()
    cold_res = {{k: con.execute(sql).fetchall() for k, sql in q1.items()}}
    cold_ms = (time.perf_counter() - t0) * 1000.0
    bins_immediate = sorted(p.name for p in jit_cache_dir.rglob("*.bin"))
    st_cold = tenzza.status(con)

    # Wait for background async worker to populate BOTH e5filt_ and e5agg_ disk binaries
    # and settle all queued compiles before running perturbed warm queries.
    deadline = time.monotonic() + 15.0
    bins_after = []
    stable_since = None
    while time.monotonic() < deadline:
        cur_bins = sorted(p.name for p in jit_cache_dir.rglob("*.bin"))
        has_filt = any(name.startswith("e5filt_") for name in cur_bins)
        has_agg = any(name.startswith("e5agg_") for name in cur_bins)
        if has_filt and has_agg:
            if cur_bins != bins_after:
                bins_after = cur_bins
                stable_since = time.monotonic()
            elif stable_since is not None and (
                sum(name.startswith("e5agg_") for name in cur_bins) >= 2
                or (time.monotonic() - stable_since) >= 0.5
            ):
                break
        else:
            bins_after = cur_bins
            stable_since = None
        time.sleep(0.02)

    # Perturb every literal constant while keeping structural IR identical -> warm hit.
    t1 = time.perf_counter()
    warm_res = {{k: con.execute(sql).fetchall() for k, sql in q2.items()}}
    warm_ms = (time.perf_counter() - t1) * 1000.0
    bins_after_warm = sorted(p.name for p in jit_cache_dir.rglob("*.bin"))
    st_warm = tenzza.status(con)
finally:
    con.close()

print("RESULT_JSON:" + json.dumps({{
    "cold_res": cold_res,
    "warm_res": warm_res,
    "cold_ms": cold_ms,
    "warm_ms": warm_ms,
    "cold_fallback": int(st_cold["cpu_fallback_executions"]),
    "warm_fallback": int(st_warm["cpu_fallback_executions"]),
    "native_execs": int(st_warm["native_query_executions"]),
    "bins_immediate": bins_immediate,
    "bins": bins_after,
    "bins_after_warm": bins_after_warm,
}}))
"""
    base_env: dict[str, str | None] = {
        "TENZZA_E5_FUSED_AGG_MIN_ROWS": "1000",
        "TENZZA_JIT_DISK_CACHE": "1",
        "TENZZA_JIT_DISK_CACHE_DIR": str(jit_cache_dir),
        "TENZZA_FORCE_VARIANT": None,
        "TENZZA_JIT_SYNC_COMPILE": None,
        "TENZZA_E5_SYNC_COMPILE": None,
        "TENZZA_JIT_SYNC": None,
        "TENZZA_DISABLE_SPECIALIZATIONS": None,
    }
    out = _run_isolated_python(cold_script, base_env)
    assert out["cold_fallback"] == 0, out
    assert out["warm_fallback"] == 0, out
    assert out["native_execs"] >= 7, out
    assert any(n.startswith("e5filt_") for n in out["bins"]), (
        f"Expected async background e5filt_*.bin population, got {out['bins']}"
    )
    assert any(n.startswith("e5agg_") for n in out["bins"]), (
        f"Expected async background e5agg_*.bin population, got {out['bins']}"
    )
    assert out["cold_ms"] < 300.0 or len(out["bins_immediate"]) < len(out["bins"]), (
        f"Cold unforced queries appeared to stall synchronously on NVRTC: "
        f"cold_ms={out['cold_ms']:.2f}, immediate={out['bins_immediate']}, after={out['bins']}"
    )
    assert out["bins_after_warm"] == out["bins"], (
        f"Literal perturbation unexpectedly wrote new .bin files: "
        f"before={out['bins']} after={out['bins_after_warm']}"
    )
    for name in q1:
        _assert_rows_equal(_norm_rows(out["cold_res"][name]), exp1[name], f"cold:{name}")
        _assert_rows_equal(_norm_rows(out["warm_res"][name]), exp2[name], f"warm:{name}")

    # Fresh process restart with warm disk cache must load cached .bin synchronously on Run 1
    # without compiling or writing any new .bin files.
    restart_script = f"""
import json
import sys
from pathlib import Path

for p in ({str(PROJECT_ROOT)!r}, {str(PROJECT_ROOT / "python")!r}):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza

jit_cache_dir = Path({str(jit_cache_dir)!r})
con = tenzza.connect({str(db_path)!r}, mode="gpu", device={device!r}, read_only=True, require_native=True, cpu_threads=2)
try:
    res = {{k: con.execute(sql).fetchall() for k, sql in {json.dumps(q2)}.items()}}
    st = tenzza.status(con)
finally:
    con.close()
bins_after_restart = sorted(p.name for p in jit_cache_dir.rglob("*.bin"))

print("RESULT_JSON:" + json.dumps({{
    "res": res,
    "fallback": int(st["cpu_fallback_executions"]),
    "native_execs": int(st["native_query_executions"]),
    "bins_after_restart": bins_after_restart,
}}))
"""
    out_restart = _run_isolated_python(restart_script, base_env)
    assert out_restart["fallback"] == 0, out_restart
    assert out_restart["native_execs"] >= 3, out_restart
    assert out_restart["bins_after_restart"] == out["bins"], (
        f"Warm restart wrote unexpected new .bin files: "
        f"expected={out['bins']} got={out_restart['bins_after_restart']}"
    )
    for name in q2:
        _assert_rows_equal(_norm_rows(out_restart["res"][name]), exp2[name], f"restart:{name}")


@_REQUIRES_GPU
def test_e5_sync_compile_env_writes_disk_cache_on_run1(tmp_path: Path) -> None:
    """TENZZA_JIT_SYNC_COMPILE=1 must compile synchronously on Run 1 with zero polling."""
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / "sync_run1.duckdb"
    jit_cache_dir = tmp_path / "sync_jit_cache"
    jit_cache_dir.mkdir(parents=True, exist_ok=True)
    _build_test_db(db_path)

    queries = _make_queries(lo_a=12, hi_b=80, mod_k=5)
    expected = _run_cpu_oracle(db_path, queries)

    script = f"""
import json
import sys
from pathlib import Path

for p in ({str(PROJECT_ROOT)!r}, {str(PROJECT_ROOT / "python")!r}):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza

jit_cache_dir = Path({str(jit_cache_dir)!r})
queries = {json.dumps(queries)}

con = tenzza.connect({str(db_path)!r}, mode="gpu", device={device!r}, read_only=True, require_native=True, cpu_threads=2)
try:
    res = {{k: con.execute(sql).fetchall() for k, sql in queries.items()}}
    bins_immediate = sorted(p.name for p in jit_cache_dir.rglob("*.bin"))
    st = tenzza.status(con)
finally:
    con.close()

print("RESULT_JSON:" + json.dumps({{
    "res": res,
    "bins_immediate": bins_immediate,
    "fallback": int(st["cpu_fallback_executions"]),
    "native_execs": int(st["native_query_executions"]),
}}))
"""
    out = _run_isolated_python(
        script,
        {
            "TENZZA_E5_FUSED_AGG_MIN_ROWS": "1000",
            "TENZZA_JIT_SYNC_COMPILE": "1",
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(jit_cache_dir),
            "TENZZA_FORCE_VARIANT": None,
            "TENZZA_DISABLE_SPECIALIZATIONS": None,
        },
    )
    assert out["fallback"] == 0, out
    assert out["native_execs"] >= 3, out
    for name in queries:
        _assert_rows_equal(_norm_rows(out["res"][name]), expected[name], f"sync_run1:{name}")
    assert any(b.startswith(("e5filt_", "e5agg_")) for b in out["bins_immediate"]), (
        f"Expected immediate Run-1 e5filt/e5agg .bin under TENZZA_JIT_SYNC_COMPILE=1, got {out['bins_immediate']}"
    )


@_REQUIRES_GPU
def test_e5_async_compile_process_exit_teardown_stability(tmp_path: Path) -> None:
    """Process exit while background e5filt/e5agg NVRTC compiles are in flight must never crash."""
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / "teardown_e5.duckdb"
    _build_test_db(db_path)

    subproc_script = r"""
import json
import sys

project_root = sys.argv[1]
db_path = sys.argv[2]
device = sys.argv[3]
queries = json.loads(sys.argv[4])

for p in (project_root, project_root + "/python"):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2)
# Enqueue structurally distinct e5filt and e5agg IR shapes so multiple distinct jobs
# are queued / actively compiling in the background worker during sys.exit(0).
for sql in queries:
    _ = con.execute(sql).fetchall()
con.close()
sys.exit(0)
"""
    env = os.environ.copy()
    env["TENZZA_JIT_DISK_CACHE"] = "0"
    env["TENZZA_E5_FUSED_AGG_MIN_ROWS"] = "1000"
    env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    env.pop("TENZZA_JIT_SYNC_COMPILE", None)
    env.pop("TENZZA_E5_SYNC_COMPILE", None)
    env.pop("TENZZA_FORCE_VARIANT", None)

    queries_json = json.dumps(list(_TEARDOWN_DISTINCT_QUERIES))
    for trial in range(6):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                subproc_script,
                str(PROJECT_ROOT),
                str(db_path),
                device,
                queries_json,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Async E5 teardown trial {trial} failed with rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
