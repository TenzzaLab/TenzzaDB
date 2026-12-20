# SPDX-License-Identifier: Apache-2.0
"""Tight-VRAM (256 MiB) & HostSpill Chaos Suite for M2 MemoryArbitrator.

Verifies zero OOM, zero crashes, zero sticky GPU errors, exact DuckDB CPU Oracle parity,
and consistent zero-leak ``tenzza_memory_stats()`` telemetry across multi-column scans,
high-NDV GROUP BY, JOIN, and SORT under a 256 MiB VRAM budget (via both
``TENZZA_VRAM_BUDGET_MB=256`` and ``tenzza_mem_set_budget``).
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.chaos.chaos_helpers import (  # noqa: E402
    CHAOS_DUCKDB_THREADS,
    TIGHT_VRAM_BUDGET_BYTES,
    _GPU_DEVICE,
    _assert_no_sticky_gpu_error,
    _assert_oracle_parity,
    _build_companion_tzdb,
    _clear_gpu_column_store,
    _require_gpu_device,
    _verify_status_and_storage_stats,
)
from verification.core.gpu_probe import find_engine_library  # noqa: E402
from verification.core.oracle import read_status, scoped_env  # noqa: E402

pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="MemoryArbitrator chaos suite requires an available CUDA or ROCm/HIP GPU device",
)


def _set_runtime_vram_budget(budget_bytes: int, device_id: int = 0) -> bool:
    """Invoke tenzza_mem_set_budget(device_id, budget_bytes) on libtenzza_engine."""
    lib_path = find_engine_library()
    if lib_path is None or not lib_path.is_file():
        return False
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.tenzza_mem_set_budget
    fn.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    fn.restype = ctypes.c_int32
    rc = int(fn(ctypes.c_int32(device_id), ctypes.c_uint64(max(0, int(budget_bytes)))))
    assert rc == 0, f"tenzza_mem_set_budget({device_id}, {budget_bytes}) failed with rc={rc}"
    return True


def _read_and_validate_memory_stats(
    con: Any,
    *,
    label: str = "",
    max_effective_budget_bytes: int | None = None,
) -> dict[str, Any]:
    """Read tenzza_memory_stats(), verify observer safety, consistency, and 0 leaked bytes."""
    st_before = read_status(con)
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    rows = cur.fetchall()
    cols = [desc[0] for desc in cur.description]
    st_after = read_status(con)

    assert len(rows) == 1, f"[{label}] Expected 1 row from tenzza_memory_stats(), got {len(rows)}"
    assert len(cols) >= 10, f"[{label}] Unexpectedly narrow tenzza_memory_stats() schema: {cols}"
    assert st_after == st_before, (
        f"[{label}] tenzza_memory_stats() unexpectedly mutated tenzza_status()"
    )

    stats = dict(zip(cols, rows[0]))
    for col_name, val in stats.items():
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)):
            assert val >= 0, f"[{label}] Negative counter in tenzza_memory_stats(): {col_name}={val}"

    assert "query_live_bytes" in stats, f"[{label}] Missing query_live_bytes in {cols}"
    assert int(stats["query_live_bytes"]) == 0, (
        f"[{label}] Leaked query bytes after query completion: {stats}"
    )

    if "host_spill_live_bytes" in stats:
        assert int(stats["host_spill_live_bytes"]) == 0, (
            f"[{label}] Leaked host spill bytes after completion: {stats}"
        )

    if "query_peak_bytes" in stats:
        assert int(stats["query_peak_bytes"]) >= int(stats["query_live_bytes"]), stats

    if "store_live_bytes" in stats and "store_pinned_bytes" in stats:
        assert int(stats["store_pinned_bytes"]) <= int(stats["store_live_bytes"]), stats

    if "total_vram_bytes" in stats and "effective_budget_bytes" in stats:
        total_vram = int(stats["total_vram_bytes"])
        eff_budget = int(stats["effective_budget_bytes"])
        assert total_vram > 0, f"[{label}] Expected positive total_vram_bytes: {stats}"
        assert eff_budget > 0, f"[{label}] Expected positive effective_budget_bytes: {stats}"
        assert eff_budget <= total_vram, f"[{label}] Budget exceeds total VRAM: {stats}"
        if max_effective_budget_bytes is not None:
            assert eff_budget <= max_effective_budget_bytes, (
                f"[{label}] Expected effective_budget_bytes <= {max_effective_budget_bytes}, "
                f"got {eff_budget}"
            )

    return stats


def _build_arbitrator_workload_fixture(
    case_dir: Path,
    *,
    device: str,
    fact_rows: int = 300_000,
    dim_rows: int = 20_000,
) -> tuple[Path, Path, Path]:
    """Create a multi-column fact (.tzdb companion) + dimension table exceeding 256 MiB."""
    wide_str_exprs = ",\n            ".join(
        f"md5((i + {k * 1_000_000})::VARCHAR) || md5((i + {k * 1_000_000 + 1})::VARCHAR) "
        f"|| md5((i + {k * 1_000_000 + 2})::VARCHAR) AS w{k}"
        for k in range(8)
    )
    create_fact_sql = f"""
        CREATE TABLE arb_fact AS
        SELECT
            CAST(i AS BIGINT) AS id,
            CAST(i % {dim_rows} AS INTEGER) AS dim_id,
            CAST((i * 2654435761) % 65536 AS BIGINT) AS high_ndv_k,
            'k_' || CAST((i * 11400714819323198485 >> 48) & 32767 AS VARCHAR) AS high_ndv_s,
            CAST(((i % 2003) - 1000) * 0.25 AS DOUBLE) AS metric,
            CAST((i * 31) % 1000000 AS BIGINT) AS payload_i64,
            CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(i % 128 AS INTEGER) END AS grp_small,
            {wide_str_exprs}
        FROM range({fact_rows}) t(i)
    """
    ref_db, shell_db, tzdb_path = _build_companion_tzdb(
        case_dir, "arb_fact", create_fact_sql, device=device, outer_codec="lz4"
    )

    dim_sql = f"""
        CREATE TABLE arb_dim AS
        SELECT
            CAST(i AS INTEGER) AS dim_id,
            CAST(i % 32 AS SMALLINT) AS region_id,
            'region_' || CAST(i % 32 AS VARCHAR) AS region_name,
            CAST((i % 97) * 1.5 AS DOUBLE) AS weight
        FROM range({dim_rows}) t(i)
    """
    for db_path in (ref_db, shell_db):
        con = duckdb.connect(str(db_path), config={"threads": "4"})
        try:
            con.execute(dim_sql)
            con.execute("CHECKPOINT")
        finally:
            con.close()

    return ref_db, shell_db, tzdb_path


def _workload_queries() -> list[tuple[str, str, bool]]:
    """Return (label, sql, ordered) pairs exercising scans, high-NDV GROUP BY, JOIN, and SORT."""
    return [
        (
            "multicol_scan_w0_w3",
            "SELECT COUNT(*), SUM(payload_i64), MIN(metric), MAX(metric) "
            "FROM arb_fact WHERE w0 LIKE '%a%' OR w1 LIKE '%b%' OR w2 LIKE '%c%' OR w3 LIKE '%d%'",
            True,
        ),
        (
            "multicol_scan_w4_w7",
            "SELECT COUNT(*), AVG(metric) "
            "FROM arb_fact WHERE w4 LIKE '%1%' OR w5 LIKE '%2%' OR w6 LIKE '%3%' OR w7 LIKE '%4%'",
            True,
        ),
        (
            "high_ndv_int_groupby",
            "SELECT high_ndv_k, COUNT(*) AS cnt, SUM(payload_i64) AS s "
            "FROM arb_fact GROUP BY high_ndv_k ORDER BY s DESC, high_ndv_k ASC LIMIT 25",
            True,
        ),
        (
            "high_ndv_str_groupby",
            "SELECT high_ndv_s, COUNT(*) AS cnt, AVG(metric) AS avg_m "
            "FROM arb_fact GROUP BY high_ndv_s ORDER BY cnt DESC, high_ndv_s ASC LIMIT 25",
            True,
        ),
        (
            "high_ndv_count_distinct",
            "SELECT COUNT(DISTINCT high_ndv_k), COUNT(DISTINCT high_ndv_s), COUNT(DISTINCT dim_id) "
            "FROM arb_fact",
            True,
        ),
        (
            "join_fact_dim_agg",
            "SELECT d.region_id, d.region_name, COUNT(*) AS c, SUM(f.metric * d.weight) AS weighted "
            "FROM arb_fact f JOIN arb_dim d ON f.dim_id = d.dim_id "
            "GROUP BY d.region_id, d.region_name ORDER BY d.region_id ASC",
            True,
        ),
        (
            "join_filtered_topn",
            "SELECT f.id, f.dim_id, d.region_name, f.metric "
            "FROM arb_fact f JOIN arb_dim d ON f.dim_id = d.dim_id "
            "WHERE f.grp_small IS NOT NULL AND f.grp_small < 16 "
            "ORDER BY f.metric DESC, f.id ASC LIMIT 30",
            True,
        ),
        (
            "multi_key_sort_topn",
            "SELECT id, high_ndv_k, metric, payload_i64 "
            "FROM arb_fact ORDER BY metric DESC, payload_i64 ASC, id ASC LIMIT 50",
            True,
        ),
        (
            "post_pressure_rescan_w0",
            "SELECT grp_small, COUNT(*) AS c, SUM(LENGTH(w0)) AS len_sum "
            "FROM arb_fact GROUP BY grp_small ORDER BY grp_small ASC NULLS LAST LIMIT 20",
            True,
        ),
    ]


class TestMemoryArbitratorTightVramChaos:
    """Stress MemoryArbitrator & HostSpill under tight 256 MiB VRAM constraints."""

    def test_tight_vram_256mb_multicolumn_groupby_join_sort_parity(
        self, tmp_path: Path
    ) -> None:
        device = _require_gpu_device()
        case_dir = tmp_path / "tight_vram_256mb"
        ref_db, shell_db, _tzdb_path = _build_arbitrator_workload_fixture(
            case_dir, device=device
        )
        queries = _workload_queries()

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": "4"}
        )
        try:
            expected_map = {
                name: oracle.execute(sql).fetchall() for name, sql, _ in queries
            }
        finally:
            oracle.close()

        _clear_gpu_column_store()
        budget_env = {
            "TENZZA_VRAM_BUDGET_MB": "256",
            "TENZZA_GPU_STORE_BUDGET_BYTES": str(TIGHT_VRAM_BUDGET_BYTES),
        }
        try:
            _set_runtime_vram_budget(TIGHT_VRAM_BUDGET_BYTES, device_id=0)
            with scoped_env(budget_env):
                with tenzza.connect(
                    str(shell_db),
                    mode="gpu",
                    device=device,
                    read_only=True,
                    cpu_threads=CHAOS_DUCKDB_THREADS,
                ) as con:
                    gpu_executed = 0
                    for name, sql, ordered in queries:
                        st_before = read_status(con)
                        got = con.execute(sql).fetchall()
                        st_after, _sstats = _verify_status_and_storage_stats(con, label=name)
                        _assert_oracle_parity(
                            got, expected_map[name], ordered=ordered, label=f"256m_{name}"
                        )
                        native_delta = int(st_after["native_query_executions"]) - int(
                            st_before["native_query_executions"]
                        )
                        if native_delta > 0 and st_after["selected_engine"] == "tenzza":
                            gpu_executed += 1
                        _read_and_validate_memory_stats(
                            con,
                            label=f"256m_{name}",
                            max_effective_budget_bytes=TIGHT_VRAM_BUDGET_BYTES,
                        )

                    assert gpu_executed >= len(queries) // 2, (
                        f"Anti-false-green: expected majority GPU execution under 256 MiB budget, "
                        f"got {gpu_executed}/{len(queries)}"
                    )
        finally:
            _set_runtime_vram_budget(0, device_id=0)
            _clear_gpu_column_store()

    def test_tight_vram_subprocess_env_budget_and_recovery(self, tmp_path: Path) -> None:
        """Verify fresh-process TENZZA_VRAM_BUDGET_MB=256 initialization, parity, and 0 leaks."""
        device = _require_gpu_device()
        case_dir = tmp_path / "tight_vram_subproc"
        ref_db, shell_db, _tzdb_path = _build_arbitrator_workload_fixture(
            case_dir, device=device, fact_rows=200_000, dim_rows=10_000
        )
        subset = [
            _workload_queries()[0],
            _workload_queries()[2],
            _workload_queries()[5],
            _workload_queries()[7],
        ]

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": "4"}
        )
        try:
            expected_rows = {name: oracle.execute(sql).fetchall() for name, sql, _ in subset}
        finally:
            oracle.close()

        worker_script = """
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
db_path = sys.argv[2]
device = sys.argv[3]
queries = json.loads(sys.argv[4])
sys.path.insert(0, str(root / "python"))
sys.path.insert(0, str(root))
import tenzza
out = {"results": {}, "gpu_executed": 0, "memory_stats": {}}
with tenzza.connect(db_path, mode="gpu", device=device, read_only=True, cpu_threads=4) as con:
    for name, sql in queries:
        st0 = tenzza.status(con)
        rows = con.execute(sql).fetchall()
        st1 = tenzza.status(con)
        if int(st1["native_query_executions"]) > int(st0["native_query_executions"]):
            out["gpu_executed"] += 1
        out["results"][name] = [list(r) for r in rows]
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    row = cur.fetchone()
    out["memory_stats"] = dict(zip(cols, row))
print(json.dumps(out))
"""
        env = dict(os.environ)
        env["TENZZA_VRAM_BUDGET_MB"] = "256"
        env["TENZZA_GPU_STORE_BUDGET_BYTES"] = str(TIGHT_VRAM_BUDGET_BYTES)
        env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)])

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                worker_script,
                str(PROJECT_ROOT),
                str(shell_db),
                device,
                json.dumps([[name, sql] for name, sql, _ in subset]),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Subprocess failed under TENZZA_VRAM_BUDGET_MB=256 (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert int(payload["gpu_executed"]) > 0, "Expected GPU execution in 256 MiB subprocess"
        for name, _sql, ordered in subset:
            got = [tuple(r) for r in payload["results"][name]]
            _assert_oracle_parity(got, expected_rows[name], ordered=ordered, label=f"subproc_{name}")

        mstats = payload["memory_stats"]
        assert int(mstats["query_live_bytes"]) == 0, mstats
        assert int(mstats.get("host_spill_live_bytes", 0)) == 0, mstats
        assert 0 < int(mstats["effective_budget_bytes"]) <= TIGHT_VRAM_BUDGET_BYTES, mstats
        for k, v in mstats.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert v >= 0, f"Negative counter {k}={v}"

    def test_budget_drop_reclaim_and_restore_zero_leak(self, tmp_path: Path) -> None:
        """Drop VRAM budget mid-session to 256 MiB, execute heavy ops, then restore auto budget."""
        device = _require_gpu_device()
        case_dir = tmp_path / "budget_drop_restore"
        ref_db, shell_db, _tzdb_path = _build_arbitrator_workload_fixture(
            case_dir, device=device, fact_rows=180_000, dim_rows=10_000
        )
        canary_sql = (
            "SELECT high_ndv_k, COUNT(*) AS c, SUM(payload_i64) AS s "
            "FROM arb_fact GROUP BY high_ndv_k ORDER BY s DESC, high_ndv_k ASC LIMIT 10"
        )
        join_sql = (
            "SELECT d.region_id, COUNT(*) AS c, AVG(f.metric) AS a "
            "FROM arb_fact f JOIN arb_dim d ON f.dim_id = d.dim_id "
            "GROUP BY d.region_id ORDER BY d.region_id ASC"
        )

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": "4"}
        )
        try:
            exp_canary = oracle.execute(canary_sql).fetchall()
            exp_join = oracle.execute(join_sql).fetchall()
        finally:
            oracle.close()

        try:
            with tenzza.connect(
                str(shell_db),
                mode="gpu",
                device=device,
                read_only=True,
                cpu_threads=CHAOS_DUCKDB_THREADS,
            ) as con:
                # Phase 1: default auto budget
                got1 = con.execute(canary_sql).fetchall()
                _assert_oracle_parity(got1, exp_canary, ordered=True, label="auto_canary")
                _read_and_validate_memory_stats(con, label="phase1_auto")

                # Phase 2: drop budget to 256 MiB dynamically
                _set_runtime_vram_budget(TIGHT_VRAM_BUDGET_BYTES, device_id=0)
                got2 = con.execute(join_sql).fetchall()
                _assert_oracle_parity(got2, exp_join, ordered=True, label="tight_join")
                got3 = con.execute(canary_sql).fetchall()
                _assert_oracle_parity(got3, exp_canary, ordered=True, label="tight_canary")
                _read_and_validate_memory_stats(
                    con,
                    label="phase2_256m",
                    max_effective_budget_bytes=TIGHT_VRAM_BUDGET_BYTES,
                )

                # Phase 3: restore auto budget (0) and verify healthy execution
                _set_runtime_vram_budget(0, device_id=0)
                got4 = con.execute(canary_sql).fetchall()
                _assert_oracle_parity(got4, exp_canary, ordered=True, label="restored_canary")
                st_final, _ = _verify_status_and_storage_stats(con, label="phase3_restored")
                _assert_no_sticky_gpu_error(st_final, label="phase3_restored")
                _read_and_validate_memory_stats(con, label="phase3_restored")
        finally:
            _set_runtime_vram_budget(0, device_id=0)
