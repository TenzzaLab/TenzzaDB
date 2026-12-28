# SPDX-License-Identifier: Apache-2.0
# The regression harness changes are licensed under LicenseRef-MITNAR-1.0.
"""End-to-end GPU tests for Wave 1 (Slice S-4F1b):
Shape-First AOT, AQE RuntimeStatsCache Feedback Loop, & DS=0 <= DS=1 No-Cliff Gate.

Verifies:
  1. Run-1 measured aggregate breaker actuals flow through RuntimeStatsCache::Instance()
     into Run-2 PropagatePlanStats and adjust physical strategy selection.
  2. Star-Join + High-NDV Fact-Key GROUP BY (small dim <= 4096 rows x 2M fact rows,
     500K+ distinct fact groups): 3-way exact parity (DS=0 == DS=1 == DuckDB CPU),
     0 timeouts, 0 CPU fallbacks, fails closed from inline ZeroMat, and DS=0 <= 1.25 * DS=1.
  3. Star-Join + Small-NDV Dim-Key GROUP BY (<= 500 dim groups x 2M fact rows):
     executes natively via materialized COMPARISON_JOIN + AGGREGATE with exact
     3-way parity, 0 CPU fallbacks, and DS=0 <= 1.25 * DS=1 no-cliff performance.
  4. Multi-shape No-Cliff synthetic guard across low/medium/high NDV, heavy skew, and
     VARCHAR dim-key grouping: 3-way exact parity + DS=0 <= 1.25 * DS=1 (5 ms floor).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import read_status  # noqa: E402


def _require_gpu() -> str:
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("Shape-First AQE / No-Cliff GPU tests require an available GPU")
    return dev


def _norm_cell(v: Any) -> tuple[int, Any]:
    if v is None:
        return (0, None)
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, (int, float)):
        f = float(v)
        if math.isnan(f):
            return (2, "NaN")
        return (3, round(f, 4))
    return (4, str(v))


def _assert_multiset_parity(
    got: list[tuple[Any, ...]],
    ref: list[tuple[Any, ...]],
    *,
    label: str,
) -> None:
    assert len(got) == len(ref), f"[{label}] row count mismatch: got={len(got)} ref={len(ref)}"
    sg = sorted(got, key=lambda r: tuple(_norm_cell(x) for x in r))
    sr = sorted(ref, key=lambda r: tuple(_norm_cell(x) for x in r))
    for idx, (ra, rb) in enumerate(zip(sg, sr)):
        assert len(ra) == len(rb), f"[{label}] col width mismatch at row {idx}"
        for va, vb in zip(ra, rb):
            if va is None or vb is None:
                assert va is None and vb is None, f"[{label}] NULL mismatch at row {idx}: {ra} vs {rb}"
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                assert math.isclose(float(va), float(vb), rel_tol=1e-6, abs_tol=1e-6), (
                    f"[{label}] numeric mismatch at row {idx}: {ra} vs {rb}"
                )
            else:
                assert va == vb, f"[{label}] value mismatch at row {idx}: {ra} vs {rb}"


def _warmup_gpu_clocks(con: Any, warmup_sql: str, passes: int = 3) -> None:
    """Ramp GPU clocks (WSL2 WDDM P8 -> P0) before timing No-Cliff comparisons."""
    con.execute("SET tenzza_disable_specializations = false")
    for _ in range(passes):
        con.execute(warmup_sql).fetchall()


def _time_hot_ms(con: Any, sql: str, runs: int = 3) -> tuple[list[tuple[Any, ...]], float, dict[str, Any]]:
    # Warm pass + measured hot passes (min reduces scheduling jitter).
    rows = con.execute(sql).fetchall()
    best_ms = float("inf")
    for _ in range(runs):
        t0 = time.perf_counter()
        rows = con.execute(sql).fetchall()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if dt_ms < best_ms:
            best_ms = dt_ms
    st = read_status(con)
    return rows, best_ms, st


def _time_interleaved_ds0_ds1(
    con: Any,
    sql: str,
    runs: int = 5,
) -> tuple[
    list[tuple[Any, ...]],
    float,
    dict[str, Any],
    list[tuple[Any, ...]],
    float,
    dict[str, Any],
]:
    """Warm both modes twice then interleave DS=0 / DS=1 hot passes to cancel WDDM clock/thermal drift."""
    for _ in range(2):
        con.execute("SET tenzza_disable_specializations = false")
        r0 = con.execute(sql).fetchall()
        st0 = read_status(con)

        con.execute("SET tenzza_disable_specializations = true")
        r1 = con.execute(sql).fetchall()
        st1 = read_status(con)

    best0 = float("inf")
    best1 = float("inf")
    for idx in range(runs):
        order = (False, True) if (idx % 2 == 0) else (True, False)
        for disable_spec in order:
            con.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            t0 = time.perf_counter()
            rows = con.execute(sql).fetchall()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if disable_spec:
                r1 = rows
                st1 = read_status(con)
                if dt_ms < best1:
                    best1 = dt_ms
            else:
                r0 = rows
                st0 = read_status(con)
                if dt_ms < best0:
                    best0 = dt_ms
    return r0, best0, st0, r1, best1, st1


def _assert_no_cliff(ds0_ms: float, ds1_ms: float, *, label: str) -> None:
    if ds0_ms - ds1_ms <= 5.0:
        return
    assert ds0_ms <= 1.25 * ds1_ms, (
        f"[{label}] No-Cliff violation: DS=0 ({ds0_ms:.2f} ms) > 1.25 * DS=1 ({ds1_ms:.2f} ms)"
    )


def test_aqe_runtime_stats_cache_run1_to_run2_feedback(tmp_path: Path) -> None:
    """Run-1 measured aggregate actuals flow via RuntimeStatsCache::Instance() into Run-2 plan."""
    dev = _require_gpu()
    db_path = tmp_path / "aqe_feedback.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 2})
    init_con.execute(
        """
        CREATE TABLE aqe_src AS
        SELECT
            i::BIGINT AS id,
            (i % 200000)::INT AS wide_k,
            ((i * 7) % 10)::INT AS hidden_small_k,
            (i % 97)::BIGINT AS val
        FROM range(0, 400000) t(i);
        """
    )
    init_con.close()

    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": 2})
    sql_a1_switch = (
        "SELECT gk, SUM(vd) AS s, COUNT(*) AS c FROM ("
        "  SELECT ((id * 7) % 10)::INT AS gk, val::DOUBLE AS vd FROM aqe_src "
        "  UNION ALL "
        "  SELECT ((id * 7) % 10)::INT AS gk, val::DOUBLE AS vd FROM aqe_src"
        ") u GROUP BY gk"
    )
    sql_shrink = (
        "SELECT ((id * 7) % 10) AS gk, SUM(val) AS s, COUNT(*) AS c "
        "FROM aqe_src GROUP BY 1"
    )
    sql_grow = (
        "SELECT wide_k, SUM(val) AS s "
        "FROM aqe_src "
        "WHERE id >= 0 AND wide_k >= 0 AND val >= 0 AND (id % 2 = 0 OR id % 2 = 1) "
        "GROUP BY wide_k"
    )
    ref_a1 = cpu_con.execute(sql_a1_switch).fetchall()
    ref_rows = cpu_con.execute(sql_shrink).fetchall()
    ref_grow = cpu_con.execute(sql_grow).fetchall()
    cpu_con.close()

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        gpu_con.execute("SET tenzza_disable_specializations = false")
        gpu_con.execute("SET tenzza_profile = true")

        # 1) Strategy switch A4 -> A1 via RuntimeStatsCache::Instance():
        # Run 1 has unverified post-UNION group cardinality -> conservatively executes
        # agg.a4_global_hash, measures exact actual_ndv=10, and populates RuntimeStatsCache.
        # Run 2 reads verified est_ndv=10 from RuntimeStatsCache and switches to agg.a1_smem_direct!
        a1_r1 = gpu_con.execute(sql_a1_switch).fetchall()
        st_a1 = read_status(gpu_con)
        assert int(st_a1["cpu_fallback_executions"]) == 0
        _assert_multiset_parity(a1_r1, ref_a1, label="aqe_a1_switch_run1")
        prof_a1_1 = json.loads(gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        agg_a1_1 = [n for n in prof_a1_1.get("nodes", []) if n.get("op_name") == "AGGREGATE"]
        assert agg_a1_1, f"expected AGGREGATE node in A1 Run 1 profile: {prof_a1_1}"
        assert int(agg_a1_1[0]["actual_ndv"]) == 10
        assert str(agg_a1_1[0]["chosen_variant"]) == "agg.a4_global_hash", (
            f"Run 1 unverified post-UNION agg must stay safe on agg.a4_global_hash, got {agg_a1_1[0]}"
        )

        a1_r2 = gpu_con.execute(sql_a1_switch).fetchall()
        st_a2 = read_status(gpu_con)
        assert int(st_a2["cpu_fallback_executions"]) == 0
        _assert_multiset_parity(a1_r2, ref_a1, label="aqe_a1_switch_run2")
        prof_a1_2 = json.loads(gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        agg_a1_2 = [n for n in prof_a1_2.get("nodes", []) if n.get("op_name") == "AGGREGATE"]
        assert agg_a1_2, f"expected AGGREGATE node in A1 Run 2 profile: {prof_a1_2}"
        assert int(agg_a1_2[0]["est_ndv"]) == 10, (
            f"expected Run 2 AQE est_ndv == 10 from RuntimeStatsCache, got {agg_a1_2[0]}"
        )
        assert str(agg_a1_2[0]["chosen_variant"]) == "agg.a1_smem_direct", (
            f"expected Run 2 AQE to steer physical variant to agg.a1_smem_direct, got {agg_a1_2[0]}"
        )

        # 2) Computed GROUP BY key over 400K rows: static NDV > 1000 on Run 1 -> exact 10 on Run 2.
        rows1 = gpu_con.execute(sql_shrink).fetchall()
        st1 = read_status(gpu_con)
        assert int(st1["cpu_fallback_executions"]) == 0
        _assert_multiset_parity(rows1, ref_rows, label="aqe_shrink_run1")
        prof1 = json.loads(gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        agg_nodes1 = [n for n in prof1.get("nodes", []) if n.get("op_name") == "AGGREGATE"]
        assert agg_nodes1, f"expected AGGREGATE node in Run 1 profile: {prof1}"
        est_ndv_run1 = int(agg_nodes1[0]["est_ndv"])
        act_ndv_run1 = int(agg_nodes1[0]["actual_ndv"])

        rows2 = gpu_con.execute(sql_shrink).fetchall()
        st2 = read_status(gpu_con)
        assert int(st2["cpu_fallback_executions"]) == 0
        _assert_multiset_parity(rows2, ref_rows, label="aqe_shrink_run2")
        prof2 = json.loads(gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        agg_nodes2 = [n for n in prof2.get("nodes", []) if n.get("op_name") == "AGGREGATE"]
        assert agg_nodes2, f"expected AGGREGATE node in Run 2 profile: {prof2}"
        est_ndv_run2 = int(agg_nodes2[0]["est_ndv"])

        assert est_ndv_run1 > 1000, f"expected uncached high static est_ndv on Run 1, got {est_ndv_run1}"
        assert act_ndv_run1 == 10, f"expected Run 1 actual_ndv == 10, got {act_ndv_run1}"
        assert est_ndv_run2 == 10, f"expected Run 2 AQE est_ndv == 10 from RuntimeStatsCache, got {est_ndv_run2}"

        # 3) Reverse direction: heavily correlated multi-column predicate underestimates post-filter
        # NDV statically, while actual distinct groups = 200,000 -> Run 2 learns true NDV!
        g1 = gpu_con.execute(sql_grow).fetchall()
        _assert_multiset_parity(g1, ref_grow, label="aqe_grow_run1")
        g2 = gpu_con.execute(sql_grow).fetchall()
        _assert_multiset_parity(g2, ref_grow, label="aqe_grow_run2")
        prof_g2 = json.loads(gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        agg_g2 = [n for n in prof_g2.get("nodes", []) if n.get("op_name") == "AGGREGATE"]
        assert agg_g2 and int(agg_g2[0]["est_ndv"]) == 200000, (
            f"expected Run 2 AQE est_ndv == 200000, got {agg_g2}"
        )
        assert str(agg_g2[0]["chosen_variant"]) != "agg.a1_smem_direct"
    finally:
        gpu_con.close()


def test_star_join_high_ndv_fact_key_and_small_dim_key(tmp_path: Path) -> None:
    """Star-Join high-NDV fact-key and small-NDV dim-key execute natively without cliff."""
    dev = _require_gpu()
    db_path = tmp_path / "star_join_no_cliff.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 2})
    init_con.execute(
        """
        CREATE TABLE dim_d AS
        SELECT
            i::INT AS dk,
            (i % 200)::INT AS d_grp,
            ('cat_' || (i % 200)::VARCHAR) AS d_label,
            CASE WHEN i < 300 THEN 1 ELSE 0 END AS active_flag
        FROM range(0, 365) t(i);

        CREATE TABLE fact_f AS
        SELECT
            (i % 365)::INT AS dk,
            (i % 600000)::INT AS fact_cust_sk,
            (i % 500)::BIGINT AS amount
        FROM range(0, 2200000) t(i);
        """
    )
    init_con.close()

    sql_high_fact = """
        SELECT f.fact_cust_sk, SUM(f.amount) AS total_amt, COUNT(*) AS cnt
        FROM fact_f f
        JOIN dim_d d ON f.dk = d.dk
        WHERE d.active_flag = 1
        GROUP BY f.fact_cust_sk
    """
    sql_small_dim = """
        SELECT d.d_grp, SUM(f.amount) AS total_amt, COUNT(*) AS cnt
        FROM fact_f f
        JOIN dim_d d ON f.dk = d.dk
        WHERE d.active_flag = 1
        GROUP BY d.d_grp
    """
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": 2})
    ref_high = cpu_con.execute(sql_high_fact).fetchall()
    ref_dim = cpu_con.execute(sql_small_dim).fetchall()
    cpu_con.close()
    assert len(ref_high) >= 500000
    assert len(ref_dim) <= 500

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        # Case A: High-NDV fact-table GROUP BY (600K distinct groups, dim <= 4096 rows)
        gpu_con.execute("SET tenzza_profile = true")
        gpu_con.execute("SET tenzza_disable_specializations = false")
        rows_ds0, ms_ds0, st0 = _time_hot_ms(gpu_con, sql_high_fact, runs=3)
        prof_high = json.loads(gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert int(st0["cpu_fallback_executions"]) == 0
        # Verify high-NDV fact-key StarJoin failed closed (materialized join + dedicated agg,
        # NOT inline StarJoin ZeroMat).
        high_ops = [n.get("op_name") for n in prof_high.get("nodes", [])]
        assert "COMPARISON_JOIN" in high_ops, (
            f"high-NDV fact-key agg must fail closed to materialized COMPARISON_JOIN + agg: {high_ops}"
        )
        high_aggs = [n for n in prof_high.get("nodes", []) if n.get("op_name") == "AGGREGATE"]
        assert high_aggs and int(high_aggs[0]["actual_ndv"]) >= 500000

        gpu_con.execute("SET tenzza_disable_specializations = true")
        rows_ds1, ms_ds1, st1 = _time_hot_ms(gpu_con, sql_high_fact, runs=3)
        assert int(st1["cpu_fallback_executions"]) == 0

        _assert_multiset_parity(rows_ds0, ref_high, label="high_ndv_fact_ds0")
        _assert_multiset_parity(rows_ds1, ref_high, label="high_ndv_fact_ds1")
        _assert_no_cliff(ms_ds0, ms_ds1, label="star_join_high_ndv_fact_key")

        # Case B: Small-NDV dim-table fixed-width GROUP BY (<= 200 dim groups) -> materialized native join + agg!
        gpu_con.execute("SET tenzza_disable_specializations = false")
        dim_ds0, dim_ms0, dst0 = _time_hot_ms(gpu_con, sql_small_dim, runs=3)
        prof_dim = json.loads(gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert int(dst0["cpu_fallback_executions"]) == 0
        dim_ops = [n.get("op_name") for n in prof_dim.get("nodes", [])]
        assert "COMPARISON_JOIN" in dim_ops and "AGGREGATE" in dim_ops, (
            f"small bounded fixed dim-key agg should execute via materialized COMPARISON_JOIN + AGGREGATE: {dim_ops}"
        )

        gpu_con.execute("SET tenzza_disable_specializations = true")
        dim_ds1, dim_ms1, dst1 = _time_hot_ms(gpu_con, sql_small_dim, runs=3)
        assert int(dst1["cpu_fallback_executions"]) == 0

        _assert_multiset_parity(dim_ds0, ref_dim, label="small_dim_ds0")
        _assert_multiset_parity(dim_ds1, ref_dim, label="small_dim_ds1")
        _assert_no_cliff(dim_ms0, dim_ms1, label="star_join_small_ndv_dim_key")
    finally:
        gpu_con.close()


def test_multi_shape_distribution_no_cliff_guard(tmp_path: Path) -> None:
    """DS=0 <= 1.25 * DS=1 (5 ms floor) + 3-way parity across low/med/high NDV, skew & VARCHAR."""
    dev = _require_gpu()
    db_path = tmp_path / "multi_dist_guard.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 2})
    init_con.execute(
        """
        CREATE TABLE dim_s AS
        SELECT
            i::INT AS dk,
            (i % 16)::INT AS low_g,
            ('lbl_' || (i % 128)::VARCHAR) AS str_g
        FROM range(0, 512) t(i);

        CREATE TABLE fact_m AS
        SELECT
            (i % 512)::INT AS dk,
            (i % 16)::INT AS k_low,
            (i % 10000)::INT AS k_med,
            (i % 400000)::INT AS k_high,
            CASE WHEN (i % 5) < 4 THEN (i % 4)::INT ELSE (4 + (i % 200000))::INT END AS k_skew,
            (i % 1000)::BIGINT AS val
        FROM range(0, 1500000) t(i);
        """
    )
    init_con.close()

    queries = [
        ("low_ndv_fact", "SELECT f.k_low, SUM(f.val), COUNT(*) FROM fact_m f JOIN dim_s d ON f.dk = d.dk GROUP BY f.k_low"),
        ("med_ndv_fact", "SELECT f.k_med, SUM(f.val), COUNT(*) FROM fact_m f JOIN dim_s d ON f.dk = d.dk GROUP BY f.k_med"),
        ("high_ndv_fact", "SELECT f.k_high, SUM(f.val), COUNT(*) FROM fact_m f JOIN dim_s d ON f.dk = d.dk GROUP BY f.k_high"),
        ("heavy_skew_fact", "SELECT f.k_skew, SUM(f.val), COUNT(*) FROM fact_m f JOIN dim_s d ON f.dk = d.dk GROUP BY f.k_skew"),
        ("varchar_dim_key", "SELECT d.str_g, SUM(f.val), COUNT(*) FROM fact_m f JOIN dim_s d ON f.dk = d.dk GROUP BY d.str_g"),
        ("multi_key_dim_fact", "SELECT d.low_g, f.k_med, SUM(f.val) FROM fact_m f JOIN dim_s d ON f.dk = d.dk GROUP BY d.low_g, f.k_med"),
    ]
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": 2})
    refs = {label: cpu_con.execute(sql).fetchall() for label, sql in queries}
    cpu_con.close()

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        _warmup_gpu_clocks(
            gpu_con,
            "SELECT COUNT(*), SUM(val) FROM fact_m",
            passes=3,
        )
        for label, sql in queries:
            ref = refs[label]

            r0, ms0, st0, r1, ms1, st1 = _time_interleaved_ds0_ds1(gpu_con, sql)
            assert int(st0["cpu_fallback_executions"]) == 0, f"[{label}] DS=0 CPU fallback"
            assert int(st1["cpu_fallback_executions"]) == 0, f"[{label}] DS=1 CPU fallback"

            _assert_multiset_parity(r0, ref, label=f"{label}_ds0")
            _assert_multiset_parity(r1, ref, label=f"{label}_ds1")
            _assert_no_cliff(ms0, ms1, label=label)
    finally:
        gpu_con.close()
