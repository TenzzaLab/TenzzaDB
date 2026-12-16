# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for declarative KernelRegistry, KernelSelector, and col 73 physical_variant."""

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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402


EXPECTED_LEGACY_72_COLUMNS: tuple[str, ...] = (
    "captured_plans",
    "finalized_plans",
    "physical_handoffs",
    "cpu_fallback_executions",
    "previous_plan_json",
    "last_plan_json",
    "physical_handoff_enabled",
    "last_error",
    "last_native_error",
    "requested_mode",
    "selected_engine",
    "support_code",
    "support_message",
    "support_plan_path",
    "native_physical_children",
    "native_query_plans",
    "native_query_executions",
    "max_cpu_cores",
    "native_scan_time_ns",
    "native_append_time_ns",
    "native_compute_time_ns",
    "expression_fusion_policy",
    "expression_fusion_selected",
    "stage_scan_cache_bytes",
    "stage_scan_cache_hit",
    "joined_result_cache_bytes",
    "joined_result_cache_hit",
    "lex_dictionary_cache_hit",
    "lex_dictionary_cache_reason",
    "lex_dictionary_cache_hits",
    "lex_dictionary_cache_misses",
    "lex_dictionary_cache_builds",
    "lex_dictionary_cache_admission_rejections",
    "lex_dictionary_cache_evictions",
    "lex_dictionary_cache_resident_bytes",
    "lex_dictionary_cache_query_bytes",
    "lex_dictionary_cache_peak_bytes",
    "lex_dictionary_cache_requested_peak_bytes",
    "lex_dictionary_cache_available_bytes",
    "lex_dictionary_cache_reserved_headroom_bytes",
    "lex_dictionary_cache_columns_requested",
    "lex_dictionary_cache_columns_hit",
    "lex_dictionary_cache_policy",
    "column_page_cache_hit",
    "column_page_cache_reason",
    "column_page_cache_hits",
    "column_page_cache_misses",
    "column_page_cache_builds",
    "column_page_cache_admission_rejections",
    "column_page_cache_evictions",
    "column_page_cache_resident_bytes",
    "column_page_cache_query_bytes",
    "column_page_cache_peak_bytes",
    "column_page_cache_requested_peak_bytes",
    "column_page_cache_available_bytes",
    "column_page_cache_reserved_headroom_bytes",
    "column_page_cache_pages_requested",
    "column_page_cache_pages_hit",
    "column_page_cache_pages_built",
    "column_page_cache_columns_requested",
    "column_page_cache_columns_hit",
    "column_page_cache_policy",
    "aggregate_batch_cache_bytes",
    "aggregate_batch_cache_hit",
    "cuda_graph_policy",
    "cuda_graph_eligible",
    "cuda_graph_captured",
    "cuda_graph_hit",
    "cuda_graph_replay_count",
    "cuda_graph_reason",
    "kernel_tier",
    "operator_family",
)


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        match = re.fullmatch(r"(?:cuda|rocm|hip):(\d+)", raw)
        if match:
            return f"cuda:{match.group(1)}"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return None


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
    env.pop("TQEX_FORCE_PHYSICAL_VARIANT", None)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "tqex", *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )


def test_hook_status_73_columns_preserve_existing_72_and_append_physical_variant(monkeypatch):
    monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
    with tqex.connect(":memory:", mode="auto", device="cpu", cpu_threads=4) as conn:
        cur = conn.execute("SELECT * FROM tqex_hook_status()")
        cols = tuple(desc[0] for desc in cur.description)
        row = cur.fetchone()
        assert len(cols) == 73, f"expected 73 columns, got {len(cols)}"
        assert cols[:72] == EXPECTED_LEGACY_72_COLUMNS
        assert cols[72] == "physical_variant"
        assert row is not None and len(row) == 73
        assert row[72] == ""

        # Calling status() twice and calling tqex_storage_stats() must never self-wipe.
        st1 = conn.status()
        st2 = conn.status()
        assert st1 == st2
        assert len(st1) == 73
        _ = conn.storage_stats()
        st3 = conn.status()
        assert st3 == st1


def test_physical_variant_populated_across_native_prepared_and_fallback_cpu(tmp_path, monkeypatch):
    monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
    db_path = _create_metrics_db(tmp_path, row_count=512)

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected_sum = oracle.execute("SELECT SUM(amount) FROM metrics").fetchone()
        expected_ordered = oracle.execute("SELECT amount FROM metrics ORDER BY amount").fetchall()
    finally:
        oracle.close()

    with tqex.connect(db_path, mode="duckdb", read_only=True, cpu_threads=4) as conn:
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone() == (512,)
        st = conn.status()
        assert st == conn.status()
        assert st["selected_engine"] == "duckdb"
        assert st["kernel_tier"] == "duckdb_fallback"
        assert st["operator_family"] == "duckdb"
        assert st["physical_variant"] == "duckdb"

    with tqex.connect(db_path, mode="auto", device="cpu", read_only=True, cpu_threads=4) as conn:
        assert conn.execute("SELECT 40 + 2").fetchone() == (42,)
        s_const = conn.status()
        assert s_const == conn.status()
        assert s_const["kernel_tier"] == "tcr_pipeline"
        assert s_const["operator_family"] == "tcr_constant_row"
        assert s_const["physical_variant"] == "expr.e2_constant_row"

        assert conn.execute("SELECT SUM(amount) FROM metrics").fetchone() == expected_sum
        s_ungrp = conn.status()
        assert s_ungrp == conn.status()
        assert s_ungrp["kernel_tier"] == "tcr_pipeline"
        assert s_ungrp["operator_family"] == "tcr_ungrouped_aggregate_scan"
        assert s_ungrp["physical_variant"] == "agg.u4_tcr_ungrouped"

        rows = conn.execute(
            "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        assert len(rows) == 5
        s_grp = conn.status()
        assert s_grp == conn.status()
        assert s_grp["kernel_tier"] == "tcr_pipeline"
        assert s_grp["operator_family"] == "tcr_grouped_aggregate_scan"
        assert s_grp["physical_variant"] == "agg.a4_global_hash"

        assert conn.execute("SELECT amount FROM metrics ORDER BY amount").fetchall() == expected_ordered
        s_fb = conn.status()
        assert s_fb == conn.status()
        assert s_fb["kernel_tier"] == "duckdb_fallback"
        assert s_fb["operator_family"] == "duckdb"
        assert s_fb["physical_variant"] == "duckdb"

        # Prepared statement prepare-only resets physical_variant cleanly; interleaved EXECUTE updates it.
        conn.execute("PREPARE p_sum AS SELECT SUM(amount) FROM metrics")
        s_prep = conn.status()
        assert s_prep["kernel_tier"] == "none"
        assert s_prep["operator_family"] == ""
        assert s_prep["physical_variant"] == ""

        conn.execute("PREPARE p_ord AS SELECT amount FROM metrics ORDER BY amount")
        assert conn.execute("EXECUTE p_sum").fetchone() == expected_sum
        assert conn.status()["physical_variant"] == "agg.u4_tcr_ungrouped"

        assert conn.execute("EXECUTE p_ord").fetchall() == expected_ordered
        assert conn.status()["physical_variant"] == "duckdb"

        assert conn.execute("EXECUTE p_sum").fetchone() == expected_sum
        assert conn.status()["physical_variant"] == "agg.u4_tcr_ungrouped"


def test_force_physical_variant_valid_and_fail_closed_unknown_cpu(tmp_path, monkeypatch):
    db_path = _create_metrics_db(tmp_path, row_count=256)

    # 1. Valid CPU-eligible forced variant overrides default variant while preserving operator_family.
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "expr.e3_bytecode_vm")
    with tqex.connect(
        db_path, mode="tqex-hybrid", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        assert conn.execute("SELECT 40 + 2").fetchone() == (42,)
        st = conn.status()
        assert st == conn.status()
        assert st["selected_engine"] == "tqex"
        assert st["operator_family"] == "tcr_constant_row"
        assert st["physical_variant"] == "expr.e3_bytecode_vm"

    # 2. Unknown physical variant strictly fails closed under require_native / tqex-hybrid.
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "nonexistent_variant_xyz")
    with tqex.connect(
        db_path, mode="tqex-hybrid", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="UNKNOWN_PHYSICAL_VARIANT"):
            conn.execute("SELECT SUM(amount) FROM metrics").fetchall()
        st = conn.status()
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["last_native_error"]
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["support_message"]
        assert st["selected_engine"] == "none"
        assert st["physical_variant"] == ""

    # 3. Unknown physical variant in auto mode (non-required) records UNSUPPORTED_OPERATION and refuses native execution.
    with tqex.connect(
        db_path, mode="auto", device="cpu", read_only=True, require_native=False, cpu_threads=4
    ) as conn:
        res = conn.execute("SELECT SUM(amount) FROM metrics").fetchone()
        assert res is not None and res[0] > 0
        st = conn.status()
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["last_native_error"]
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["support_message"]
        assert st["selected_engine"] == "duckdb"
        assert st["physical_variant"] == "duckdb"

    # 4. Ineligible wrong-class or GPU-only variant on CPU strictly fails closed.
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "join.j1_broadcast")
    with tqex.connect(
        db_path, mode="tqex-hybrid", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute("SELECT SUM(amount) FROM metrics").fetchall()
        st = conn.status()
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "INELIGIBLE_FORCED_VARIANT" in st["last_native_error"]

    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "agg.a1_smem_direct")
    with tqex.connect(
        db_path, mode="tqex-hybrid", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute(
                "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
            ).fetchall()
        st = conn.status()
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "INELIGIBLE_FORCED_VARIANT" in st["last_native_error"]

    # Valid CPU-eligible grouped override succeeds on the exact same grouped query.
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "agg.a4_global_hash")
    with tqex.connect(
        db_path, mode="tqex-hybrid", device="cpu", read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        rows = conn.execute(
            "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        assert len(rows) == 5
        st = conn.status()
        assert st["selected_engine"] == "tqex"
        assert st["operator_family"] == "tcr_grouped_aggregate_scan"
        assert st["physical_variant"] == "agg.a4_global_hash"

    monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)

    # 5. CLI subprocess verification for valid forced variant and fail-closed unknown variant.
    ok_cli = _run_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "tqex-hybrid",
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
        env_overrides={"TQEX_FORCE_PHYSICAL_VARIANT": "expr.e3_bytecode_vm"},
    )
    assert ok_cli.returncode == 0, ok_cli.stderr
    assert json.loads(ok_cli.stdout) == [{"ans": 42}]
    cli_status = json.loads([ln for ln in ok_cli.stderr.splitlines() if ln.strip()][-1])
    assert cli_status["physical_variant"] == "expr.e3_bytecode_vm"
    assert cli_status["operator_family"] == "tcr_constant_row"

    bad_cli = _run_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "tqex-hybrid",
        "--device",
        "cpu",
        "--cpu-threads",
        "4",
        "--read-only",
        "--require-native",
        "--query",
        "SELECT SUM(amount) FROM metrics",
        env_overrides={"TQEX_FORCE_PHYSICAL_VARIANT": "nonexistent_variant_xyz"},
    )
    assert bad_cli.returncode != 0
    assert "UNKNOWN_PHYSICAL_VARIANT" in bad_cli.stderr


def test_gpu_physical_variant_telemetry_and_forced_override(tmp_path, monkeypatch):
    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device is not available")

    monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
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
            "tcr_expression_get",
            "expr.e3_bytecode_vm",
        ),
        (
            "SELECT MIN(amount), MAX(amount) FROM metrics",
            "storage_minmax",
            "agg.u1_storage_minmax",
        ),
    ]

    with tqex.connect(
        db_path, mode="tqex-gpu", device=gpu_device, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        conn.execute("SET tqex_execution_cache=false")
        for sql, expected_family, expected_variant in expected_cases:
            rows = conn.execute(sql).fetchall()
            assert rows
            st = conn.status()
            assert st == conn.status()
            assert len(st) == 73
            assert st["kernel_tier"] == "fused"
            assert st["operator_family"] == expected_family
            assert st["physical_variant"] == expected_variant

    # Valid forced variant on GPU grouped aggregation genuinely dispatches A5 on GPU and emits forced variant.
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "agg.a5_radix_partitioned")
    with tqex.connect(
        db_path, mode="tqex-gpu", device=gpu_device, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        conn.execute("SET tqex_execution_cache=false")
        actual_grouped = conn.execute(
            "SELECT region_id, COUNT(*) AS cnt FROM metrics GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        assert len(actual_grouped) == len(expected_grouped)
        assert [r[1] for r in actual_grouped] == [r[1] for r in expected_grouped]
        st = conn.status()
        assert st["kernel_tier"] == "fused"
        assert st["operator_family"] in {
            "grouped_fixed_count_topn",
            "grouped_pair_heavy_agg",
            "tcr_grouped_aggregate_scan",
        }
        assert st["physical_variant"] == "agg.a5_radix_partitioned"

    # Honest fail-closed guard: forcing a join variant on a non-join GPU query MUST fail closed
    # rather than falsely relabeling physical_variant.
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "join.j1_smem_broadcast")
    with tqex.connect(
        db_path, mode="tqex-gpu", device=gpu_device, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        conn.execute("SET tqex_execution_cache=false")
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute("SELECT SUM(amount) FROM metrics").fetchall()
        st = conn.status()
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "INELIGIBLE_FORCED_VARIANT" in st["last_native_error"]

    # Unknown forced variant strictly fails closed under mode="tqex-gpu".
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "nonexistent_variant_xyz")
    with tqex.connect(
        db_path, mode="tqex-gpu", device=gpu_device, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        with pytest.raises(duckdb.Error, match="UNKNOWN_PHYSICAL_VARIANT"):
            conn.execute("SELECT COUNT(*) FROM metrics").fetchall()
        st = conn.status()
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["last_native_error"]


def test_cpp11_kernel_registry_unit_test_binary():
    build_root = PROJECT_ROOT / "duckdb_extension" / "build" / "release"
    candidates = sorted(build_root.rglob("tqex_kernel_registry_test")) if build_root.is_dir() else []
    assert candidates, f"tqex_kernel_registry_test binary not found under {build_root}"
    proc = subprocess.run(
        [str(candidates[0])],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK:" in proc.stdout
