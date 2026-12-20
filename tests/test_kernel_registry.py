# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for declarative KernelRegistry, KernelSelector, and 26-col tenzza_status()."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from tenzza._probe import detect_gpu_device  # noqa: E402


EXPECTED_STATUS_COLUMNS: tuple[str, ...] = (
    "extension_version",
    "execution_mode",
    "required",
    "device",
    "engine_loaded",
    "gpu_available",
    "gpu_device_count",
    "active_cpu_threads",
    "max_cpu_cores",
    "native_query_executions",
    "cpu_fallback_executions",
    "native_physical_children",
    "selected_engine",
    "physical_variant",
    "kernel_tier",
    "operator_family",
    "support_code",
    "support_message",
    "expression_fusion_policy",
    "expression_fusion_selected",
    "captured_plans",
    "last_plan_json",
    "native_scan_time_ns",
    "native_append_time_ns",
    "native_compute_time_ns",
    "last_error",
)


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        match = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if match:
            return f"cuda:{match.group(1)}" if raw.startswith("cuda:") else f"gpu:{match.group(1)}"
    return detect_gpu_device()


def _create_metrics_db(tmp_path: Path, row_count: int = 4096) -> Path:
    db_path = tmp_path / "metrics.duckdb"
    conn = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        conn.execute(
            f"""
            CREATE TABLE metrics AS
            SELECT
                CAST(i AS BIGINT) AS row_id,
                CAST(i % 16 AS INTEGER) AS region_id,
                CAST((i % 7) + 1 AS BIGINT) AS amount,
                CAST(i % 3 AS SMALLINT) AS status,
                CASE
                    WHEN i % 5 = 0 THEN 'svc/alpha/route-' || CAST(i % 20 AS VARCHAR)
                    ELSE 'svc/beta/route-' || CAST(i % 20 AS VARCHAR)
                END AS label
            FROM range({row_count}) t(i)
            """
        )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()
    return db_path


def _run_cli(*args: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    env.pop("TENZZA_FORCE_VARIANT", None)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "tenzza", *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )


def test_tenzza_status_26_columns_and_non_mutation(monkeypatch):
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    with tenzza.connect(":memory:", mode="auto", device="cpu", cpu_threads=4) as conn:
        cur = conn.execute("SELECT * FROM tenzza_status()")
        cols = tuple(desc[0] for desc in cur.description)
        row = cur.fetchone()
        assert len(cols) == 26, f"expected 26 columns, got {len(cols)}"
        assert cols == EXPECTED_STATUS_COLUMNS
        assert cols[13] == "physical_variant"
        assert row is not None and len(row) == 26
        assert row[13] == ""

        # Calling status() twice and calling tenzza_storage_stats() must never self-wipe.
        st1 = tenzza.status(conn)
        st2 = tenzza.status(conn)
        assert st1 == st2
        assert len(st1) == 26
        _ = tenzza.storage_stats(conn)
        st3 = tenzza.status(conn)
        assert st3 == st1


def test_physical_variant_populated_across_native_prepared_and_fallback_cpu(tmp_path, monkeypatch):
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    db_path = _create_metrics_db(tmp_path, row_count=512)

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected_sum = oracle.execute("SELECT SUM(amount) FROM metrics").fetchone()
        expected_ordered = oracle.execute("SELECT amount FROM metrics ORDER BY amount").fetchall()
    finally:
        oracle.close()

    with tenzza.connect(db_path, mode="duckdb", read_only=True, cpu_threads=4) as conn:
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone() == (512,)
        st = tenzza.status(conn)
        assert st == tenzza.status(conn)
        assert st["selected_engine"] == "duckdb"
        assert st["kernel_tier"] == "duckdb_fallback"
        assert st["operator_family"] == "duckdb"
        assert st["physical_variant"] == "duckdb"

    with tenzza.connect(db_path, mode="auto", device="cpu", read_only=True, cpu_threads=4) as conn:
        assert conn.execute("SELECT 40 + 2").fetchone() == (42,)
        s_const = tenzza.status(conn)
        assert s_const == tenzza.status(conn)
        assert s_const["kernel_tier"] not in ("", "none", "duckdb_fallback")
        assert s_const["operator_family"] == "constant_row"
        assert s_const["physical_variant"] == "expr.e2_constant_row"

        # Regular DuckDB table queries on device="cpu" cleanly fall back to DuckDB (zero LibTorch CPU).
        assert conn.execute("SELECT SUM(amount) FROM metrics").fetchone() == expected_sum
        s_ungrp = tenzza.status(conn)
        assert s_ungrp == tenzza.status(conn)
        assert s_ungrp["selected_engine"] == "duckdb"
        assert s_ungrp["kernel_tier"] == "duckdb_fallback"
        assert s_ungrp["operator_family"] == "duckdb"
        assert s_ungrp["physical_variant"] == "duckdb"

        rows = conn.execute(
            "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        assert len(rows) == 5
        s_grp = tenzza.status(conn)
        assert s_grp == tenzza.status(conn)
        assert s_grp["selected_engine"] == "duckdb"
        assert s_grp["kernel_tier"] == "duckdb_fallback"
        assert s_grp["operator_family"] == "duckdb"
        assert s_grp["physical_variant"] == "duckdb"

        assert conn.execute("SELECT amount FROM metrics ORDER BY amount").fetchall() == expected_ordered
        s_fb = tenzza.status(conn)
        assert s_fb == tenzza.status(conn)
        assert s_fb["kernel_tier"] == "duckdb_fallback"
        assert s_fb["operator_family"] == "duckdb"
        assert s_fb["physical_variant"] == "duckdb"

        # Prepared statement prepare-only resets physical_variant cleanly; interleaved EXECUTE updates it.
        conn.execute("PREPARE p_const AS SELECT 40 + 2")
        s_prep = tenzza.status(conn)
        assert s_prep["kernel_tier"] == "none"
        assert s_prep["operator_family"] == ""
        assert s_prep["physical_variant"] == ""

        conn.execute("PREPARE p_ord AS SELECT amount FROM metrics ORDER BY amount")
        assert conn.execute("EXECUTE p_const").fetchone() == (42,)
        assert tenzza.status(conn)["physical_variant"] == "expr.e2_constant_row"

        assert conn.execute("EXECUTE p_ord").fetchall() == expected_ordered
        assert tenzza.status(conn)["physical_variant"] == "duckdb"

        assert conn.execute("EXECUTE p_const").fetchone() == (42,)
        assert tenzza.status(conn)["physical_variant"] == "expr.e2_constant_row"


def test_force_physical_variant_valid_and_fail_closed_unknown_cpu(tmp_path, monkeypatch):
    db_path = _create_metrics_db(tmp_path, row_count=256)

    # 1. Unforced CONSTANT_ROW succeeds on CPU under require_native=True; forced variants fail closed without GPU.
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    with tenzza.connect(
        db_path, mode="auto", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        assert conn.execute("SELECT 40 + 2").fetchone() == (42,)
        st = tenzza.status(conn)
        assert st == tenzza.status(conn)
        assert st["selected_engine"] == "tenzza"
        assert st["operator_family"] == "constant_row"
        assert st["physical_variant"] == "expr.e2_constant_row"

    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a4_global_hash")
    with tenzza.connect(
        db_path, mode="auto", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute("SELECT SUM(amount) FROM metrics").fetchall()
        st = tenzza.status(conn)
        assert st["support_code"] in ("UNSUPPORTED_OPERATION", "UNSUPPORTED_EXPRESSION")
        assert st["selected_engine"] == "none"

    # 2. Unknown physical variant strictly fails closed under require_native / auto.
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "nonexistent_variant_xyz")
    with tenzza.connect(
        db_path, mode="auto", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="UNKNOWN_PHYSICAL_VARIANT"):
            conn.execute("SELECT SUM(amount) FROM metrics").fetchall()
        st = tenzza.status(conn)
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["last_error"]
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["support_message"]
        assert st["selected_engine"] == "none"
        assert st["physical_variant"] == ""

    # 3. Unknown physical variant in auto mode (non-required) records UNSUPPORTED_OPERATION and refuses native execution.
    with tenzza.connect(
        db_path, mode="auto", device="cpu", read_only=True, require_native=False, cpu_threads=4
    ) as conn:
        res = conn.execute("SELECT SUM(amount) FROM metrics").fetchone()
        assert res is not None and res[0] > 0
        st = tenzza.status(conn)
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["last_error"]
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["support_message"]
        assert st["selected_engine"] == "duckdb"
        assert st["physical_variant"] == "duckdb"

    # 4. GPU-only variants on CPU strictly fail closed with INELIGIBLE_FORCED_VARIANT.
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "join.j1_smem_broadcast")
    with tenzza.connect(
        db_path, mode="auto", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute("SELECT SUM(amount) FROM metrics").fetchall()
        st = tenzza.status(conn)
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "INELIGIBLE_FORCED_VARIANT" in st["last_error"]

    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a1_smem_direct")
    with tenzza.connect(
        db_path, mode="auto", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute(
                "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
            ).fetchall()
        st = tenzza.status(conn)
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "INELIGIBLE_FORCED_VARIANT" in st["last_error"]

    # On device="cpu" without LibTorch, forcing a GPU-only variant fails closed with INELIGIBLE_FORCED_VARIANT.
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a4_global_hash")
    with tenzza.connect(
        db_path, mode="auto", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute(
                "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
            ).fetchall()
        st = tenzza.status(conn)
        assert st["support_code"] in ("UNSUPPORTED_OPERATION", "UNSUPPORTED_EXPRESSION")
        assert st["selected_engine"] == "none"

    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

    # 5. CLI subprocess verification for native CONSTANT_ROW on CPU and fail-closed unknown variant.
    ok_cli = _run_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "auto",
        "--device",
        "cpu",
        "--cpu-threads",
        "4",
        "--read-only",
        "--require-native",
        "--show-status",
        "--format",
        "json",
        "--query",
        "SELECT 40 + 2 AS ans",
    )
    assert ok_cli.returncode == 0, ok_cli.stderr
    assert json.loads(ok_cli.stdout) == [{"ans": 42}]
    cli_status = json.loads([ln for ln in ok_cli.stderr.splitlines() if ln.strip()][-1])
    assert cli_status["physical_variant"] == "expr.e2_constant_row"
    assert cli_status["operator_family"] == "constant_row"

    bad_cli = _run_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "auto",
        "--device",
        "cpu",
        "--cpu-threads",
        "4",
        "--read-only",
        "--require-native",
        "--query",
        "SELECT SUM(amount) FROM metrics",
        env_overrides={"TENZZA_FORCE_VARIANT": "nonexistent_variant_xyz"},
    )
    assert bad_cli.returncode != 0
    assert "UNKNOWN_PHYSICAL_VARIANT" in bad_cli.stderr


def test_gpu_physical_variant_telemetry_and_forced_override(tmp_path, monkeypatch):
    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device is not available")

    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    db_path = _create_metrics_db(tmp_path, row_count=8192)

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected_grouped = oracle.execute(
            "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
    finally:
        oracle.close()

    expected_cases = [
        (
            "SELECT COUNT(*), SUM(amount) FROM metrics",
            "ungrouped_fixed_aggregate",
            "agg.a0_tree_rle",
        ),
        (
            "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id",
            "grouped_fixed_count_topn",
            "agg.a1_smem_direct",
        ),
        (
            "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5",
            "grouped_agg_bloom_topk",
            "agg.a7_bloom_topk",
        ),
        (
            "SELECT COUNT(*) FROM metrics WHERE label LIKE '%alpha%'",
            "ungrouped_fixed_aggregate",
            "agg.a0_tree_rle",
        ),
        (
            "SELECT amount FROM metrics WHERE row_id = 42",
            "expression_get",
            "expr.e3_bytecode_vm",
        ),
        (
            "SELECT MIN(amount), MAX(amount) FROM metrics",
            "storage_minmax",
            "agg.u1_storage_minmax",
        ),
    ]

    with tenzza.connect(
        db_path, mode="gpu", device=gpu_device, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        for sql, expected_family, expected_variant in expected_cases:
            rows = conn.execute(sql).fetchall()
            assert rows
            st = tenzza.status(conn)
            assert st == tenzza.status(conn)
            assert len(st) == 26
            assert st["kernel_tier"] == "fused"
            assert st["operator_family"] == expected_family
            assert st["physical_variant"] == expected_variant

    # Valid forced variant on GPU grouped aggregation genuinely dispatches A5 on GPU and emits forced variant.
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a5_radix_partitioned")
    with tenzza.connect(
        db_path, mode="gpu", device=gpu_device, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        actual_grouped = conn.execute(
            "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        assert len(actual_grouped) == len(expected_grouped)
        assert [r[1] for r in actual_grouped] == [r[1] for r in expected_grouped]
        st = tenzza.status(conn)
        assert st["kernel_tier"] == "fused"
        assert st["operator_family"] in {
            "grouped_fixed_count_topn",
            "grouped_pair_heavy_agg",
            "grouped_aggregate_scan",
        }
        assert st["physical_variant"] == "agg.a5_radix_partitioned"

    # Honest fail-closed guard: forcing a join variant on a non-join GPU query MUST fail closed
    # rather than falsely relabeling physical_variant.
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "join.j1_smem_broadcast")
    with tenzza.connect(
        db_path, mode="gpu", device=gpu_device, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute("SELECT SUM(amount) FROM metrics").fetchall()
        st = tenzza.status(conn)
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "INELIGIBLE_FORCED_VARIANT" in st["last_error"]

    # Unknown forced variant strictly fails closed under mode="gpu".
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "nonexistent_variant_xyz")
    with tenzza.connect(
        db_path, mode="gpu", device=gpu_device, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="UNKNOWN_PHYSICAL_VARIANT"):
            conn.execute("SELECT COUNT(*) FROM metrics").fetchall()
        st = tenzza.status(conn)
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["last_error"]


def test_cpp11_kernel_registry_unit_test_binary():
    build_root = PROJECT_ROOT / "extension" / "build" / "release"
    candidates = sorted(build_root.rglob("tenzza_kernel_registry_test")) if build_root.is_dir() else []
    assert candidates, f"tenzza_kernel_registry_test binary not found under {build_root}"
    proc = subprocess.run(
        [str(candidates[0])],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK:" in proc.stdout
