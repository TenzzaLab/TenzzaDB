# SPDX-License-Identifier: Apache-2.0
"""End-to-end SQL tests for Milestone M3 GPU Post-Optimizer, DagCteCache, CSE,
GpuAdmissionGate observability, MorselPipeline equivalence, and Arrow D2H parity.

Covers:
  1. GpuPostOptimizer stripping DuckDB __internal_compress_* / __internal_decompress_*
     shells over bounded integer / date / short-string ORDER BY, TOP_N, GROUP BY, JOIN.
  2. Multi-way INNER join reordering (large fact LEFT vs RIGHT of small dimensions).
  3. DagCteCache duplicate-subtree sharing (CTE self-join & multi-consumer CTE) and
     4-way UNION ALL aggregate-superset subsumption (both WITH-CTE and inline branches).
  4. Plan-scoped cross-projection CSE (duplicate arithmetic / CASE / string expressions).
  5. tenzza_admission_stats() 8-column schema & strict read-only non-mutation while
     preserving the frozen 26-column tenzza_status() and 9-column tenzza_storage_stats().
  6. SET tenzza_morsel_rows = 4096 vs 0 dynamic toggling & exact equivalence.
  7. Fast pinned D2H .arrow() / Arrow C Data Interface / .fetchnumpy() output parity.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from typing import Any

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import (  # noqa: E402
    TENZZA_STATUS_COLUMNS,
    TENZZA_STORAGE_STATS_COLUMNS,
    read_status,
    read_storage_stats,
)

TENZZA_ADMISSION_STATS_COLUMNS: tuple[str, ...] = (
    "fast_lane_admitted",
    "heavy_lane_admitted",
    "morsel_spill_admitted",
    "queued_waiters",
    "total_wait_events",
    "cancelled_while_waiting",
    "active_grants",
    "reserved_vram_bytes",
)


def _require_gpu() -> str:
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("M3 optimizer/CTE/Arrow GPU SQL tests require an available GPU")
    return dev


def _cell_approx_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _assert_rows_parity(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    *,
    label: str,
) -> None:
    assert len(actual) == len(expected), (
        f"[{label}] row count mismatch: actual={len(actual)} expected={len(expected)}\n"
        f"  actual[:5]={actual[:5]!r}\n  expected[:5]={expected[:5]!r}"
    )
    for row_idx, (ra, re_row) in enumerate(zip(actual, expected)):
        assert len(ra) == len(re_row), f"[{label}] col count mismatch at row {row_idx}"
        for col_idx, (va, ve) in enumerate(zip(ra, re_row)):
            assert _cell_approx_equal(va, ve), (
                f"[{label}] mismatch at row {row_idx} col {col_idx}:\n"
                f"  actual  ={ra!r}\n  expected={re_row!r}"
            )


def _assert_gpu_native_and_parity(
    gpu_con: Any,
    oracle_con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    label: str,
) -> list[tuple[Any, ...]]:
    actual = gpu_con.execute(sql).fetchall()
    st = read_status(gpu_con)
    assert len(st) == 26, f"[{label}] expected 26-column tenzza_status(), got {len(st)}"
    assert st["selected_engine"] == "tenzza", (
        f"[{label}] expected selected_engine='tenzza' on SQL:\n  {sql}\nstatus={st!r}"
    )
    assert st["support_code"] == "SUPPORTED", (
        f"[{label}] expected support_code='SUPPORTED', got {st['support_code']!r}"
    )
    assert int(st["cpu_fallback_executions"]) == 0, (
        f"[{label}] unexpected CPU fallback: {st!r}"
    )
    expected = oracle_con.execute(sql).fetchall()
    _assert_rows_parity(actual, expected, label=label)
    return actual


def _build_m3_fixture_db(db_path: Path, *, fact_rows: int = 120_000) -> Path:
    """Create a checkpointed multi-table DuckDB database for M3 optimizer/CTE/Arrow tests."""
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        # Bounded integers, narrow dates, and short strings (< 8B) to trigger DuckDB
        # COMPRESSED_MATERIALIZATION (__internal_compress_* / __internal_decompress_*).
        con.execute(
            f"""
            CREATE TABLE opt_fact AS
            SELECT
                i::BIGINT AS id,
                (1000 + (i % 120))::BIGINT AS narrow_i64,
                (50000 + (i % 200))::INTEGER AS narrow_i32,
                (i % 32)::INTEGER AS k_grp,
                (i % 64)::INTEGER AS dim1_id,
                (i % 32)::INTEGER AS dim2_id,
                CASE WHEN i % 7 = 0 THEN -1 WHEN i % 7 = 1 THEN 0 ELSE (i % 5) END::SMALLINT AS k_flag,
                CAST(((i * 19) % 4000) - 500 AS BIGINT) AS v_i64,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    ELSE CAST(((i % 300) - 150) * 0.25 AS DOUBLE)
                END AS v_dbl,
                CAST(DATE '2024-06-01' + CAST(i % 25 AS INTEGER) AS DATE) AS narrow_dt,
                'k' || LPAD((i % 90)::VARCHAR, 2, '0') AS short_code,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 13 = 1 THEN '  alpha_' || (i % 20)::VARCHAR || '  '
                    WHEN i % 13 = 2 THEN '  café_' || (i % 15)::VARCHAR || '  '
                    ELSE '  tag_' || (i % 40)::VARCHAR || '  '
                END AS label
            FROM range({fact_rows}) t(i);
            """
        )
        con.execute(
            """
            CREATE TABLE opt_dim1 AS
            SELECT
                i::INTEGER AS dim1_id,
                (i % 8)::INTEGER AS tier_id,
                'tier_' || (i % 8)::VARCHAR AS tier_name,
                CAST((i % 11) + 1 AS DOUBLE) * 0.5 AS dim1_weight
            FROM range(64) t(i);
            """
        )
        con.execute(
            """
            CREATE TABLE opt_dim2 AS
            SELECT
                i::INTEGER AS dim2_id,
                'zone_' || (i % 4)::VARCHAR AS zone_name,
                CAST(((i % 5) + 1) * 10 AS INTEGER) AS zone_bonus
            FROM range(32) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


# ---------------------------------------------------------------------------
# 0. Pure-CPU Contract Sanity
# ---------------------------------------------------------------------------


def test_m3_sql_contract_constants_pure_cpu() -> None:
    """Verify frozen 26/9/8 column schemas and zero PyTorch import."""
    assert "torch" not in sys.modules
    assert len(TENZZA_STATUS_COLUMNS) == 26
    assert len(TENZZA_STORAGE_STATS_COLUMNS) == 9
    assert len(TENZZA_ADMISSION_STATS_COLUMNS) == 8


# ---------------------------------------------------------------------------
# 1. Compress-Shell Stripping (__internal_compress_* / __internal_decompress_*)
# ---------------------------------------------------------------------------


def test_gpu_post_optimizer_compress_shell_stripping(tmp_path: Path) -> None:
    """Verify ORDER BY / TOP_N / GROUP BY over bounded ints & short strings run on GPU cleanly."""
    device = _require_gpu()
    db_path = _build_m3_fixture_db(tmp_path / "m3_compress.duckdb", fact_rows=80_000)

    queries = [
        (
            "compress_topn_bounded_int_str",
            "SELECT id, narrow_i64, narrow_i32, narrow_dt, short_code "
            "FROM opt_fact WHERE k_flag >= 0 "
            "ORDER BY narrow_i64 DESC, short_code ASC, id ASC LIMIT 64",
        ),
        (
            "compress_orderby_short_code_date",
            "SELECT narrow_i32, short_code, narrow_dt, id "
            "FROM opt_fact WHERE id < 2048 "
            "ORDER BY short_code DESC, narrow_dt ASC, narrow_i32 ASC, id ASC",
        ),
        (
            "compress_groupby_topn_short_code",
            "SELECT short_code, narrow_dt, COUNT(*) AS cnt, SUM(narrow_i64) AS s "
            "FROM opt_fact GROUP BY short_code, narrow_dt "
            "ORDER BY cnt DESC, short_code ASC, narrow_dt ASC LIMIT 30",
        ),
    ]

    with (
        tenzza.connect(str(db_path), mode="duckdb", device="cpu", read_only=True, cpu_threads=4) as oracle,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as gpu_con,
    ):
        for label, sql in queries:
            _assert_gpu_native_and_parity(gpu_con, oracle, sql, label=label)


# ---------------------------------------------------------------------------
# 2. GPU Join Reordering (Large Fact Left vs Small Dim Left)
# ---------------------------------------------------------------------------


def test_gpu_post_optimizer_multiway_inner_join_reordering(tmp_path: Path) -> None:
    """Verify multi-way INNER joins produce identical GPU-native results in both join orders."""
    device = _require_gpu()
    db_path = _build_m3_fixture_db(tmp_path / "m3_join_reorder.duckdb", fact_rows=120_000)

    sql_fact_left_2way = (
        "SELECT d1.tier_id, d1.tier_name, COUNT(*) AS c, "
        "SUM(f.v_i64) AS sum_v, SUM(f.v_dbl * d1.dim1_weight) AS weighted "
        "FROM opt_fact f "
        "JOIN opt_dim1 d1 ON f.dim1_id = d1.dim1_id "
        "WHERE f.k_flag >= 0 "
        "GROUP BY d1.tier_id, d1.tier_name ORDER BY d1.tier_id ASC"
    )
    sql_dim_left_2way = (
        "SELECT d1.tier_id, d1.tier_name, COUNT(*) AS c, "
        "SUM(f.v_i64) AS sum_v, SUM(f.v_dbl * d1.dim1_weight) AS weighted "
        "FROM opt_dim1 d1 "
        "JOIN opt_fact f ON d1.dim1_id = f.dim1_id "
        "WHERE f.k_flag >= 0 "
        "GROUP BY d1.tier_id, d1.tier_name ORDER BY d1.tier_id ASC"
    )
    sql_fact_left_3way = (
        "SELECT d1.tier_name, d2.zone_name, COUNT(*) AS c, "
        "SUM(f.v_i64 + d2.zone_bonus) AS total_v "
        "FROM opt_fact f "
        "JOIN opt_dim1 d1 ON f.dim1_id = d1.dim1_id "
        "JOIN opt_dim2 d2 ON f.dim2_id = d2.dim2_id "
        "WHERE f.k_flag <> -1 "
        "GROUP BY d1.tier_name, d2.zone_name "
        "ORDER BY d1.tier_name ASC, d2.zone_name ASC"
    )
    sql_dims_left_3way = (
        "SELECT d1.tier_name, d2.zone_name, COUNT(*) AS c, "
        "SUM(f.v_i64 + d2.zone_bonus) AS total_v "
        "FROM opt_dim2 d2 "
        "JOIN opt_fact f ON d2.dim2_id = f.dim2_id "
        "JOIN opt_dim1 d1 ON d1.dim1_id = f.dim1_id "
        "WHERE f.k_flag <> -1 "
        "GROUP BY d1.tier_name, d2.zone_name "
        "ORDER BY d1.tier_name ASC, d2.zone_name ASC"
    )

    with (
        tenzza.connect(str(db_path), mode="duckdb", device="cpu", read_only=True, cpu_threads=4) as oracle,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as gpu_con,
    ):
        r_fl2 = _assert_gpu_native_and_parity(gpu_con, oracle, sql_fact_left_2way, label="2way_fl")
        r_dl2 = _assert_gpu_native_and_parity(gpu_con, oracle, sql_dim_left_2way, label="2way_dl")
        _assert_rows_parity(r_fl2, r_dl2, label="2way_fact_left_vs_dim_left")

        r_fl3 = _assert_gpu_native_and_parity(gpu_con, oracle, sql_fact_left_3way, label="3way_fl")
        r_dl3 = _assert_gpu_native_and_parity(gpu_con, oracle, sql_dims_left_3way, label="3way_dl")
        _assert_rows_parity(r_fl3, r_dl3, label="3way_fact_left_vs_dims_left")


# ---------------------------------------------------------------------------
# 3. DagCteCache (Self-Join CTE & 4-Way UNION ALL Aggregate-Superset Subsumption)
# ---------------------------------------------------------------------------


def test_dag_cte_cache_self_join_and_union_all_agg_subsumption(tmp_path: Path) -> None:
    """Verify multi-branch CTE self-joins and 4-way UNION ALL agg subsumption run on GPU."""
    device = _require_gpu()
    db_path = _build_m3_fixture_db(tmp_path / "m3_dag_cte.duckdb", fact_rows=100_000)

    sql_cte_self_join = """
        WITH grp_cte AS (
            SELECT
                k_grp,
                COUNT(*) AS cnt,
                SUM(v_i64) AS sum_v,
                AVG(v_dbl) AS avg_v
            FROM opt_fact
            WHERE k_flag >= 0
            GROUP BY k_grp
        )
        SELECT
            a.k_grp,
            a.cnt AS cnt_a,
            b.cnt AS cnt_b,
            CAST(a.sum_v + b.sum_v AS DOUBLE) AS pair_sum,
            a.avg_v - b.avg_v AS diff_avg
        FROM grp_cte a
        JOIN grp_cte b ON a.k_grp = ((b.k_grp + 1) % 32)
        ORDER BY a.k_grp ASC
    """

    sql_cte_three_way_ref = """
        WITH grp_stats AS (
            SELECT
                k_grp,
                COUNT(*) AS cnt,
                SUM(v_i64) AS sum_v
            FROM opt_fact
            WHERE k_flag <> -1
            GROUP BY k_grp
        )
        SELECT
            a.k_grp,
            a.cnt,
            b.sum_v AS next_sum,
            c.cnt AS prev_cnt
        FROM grp_stats a
        JOIN grp_stats b ON a.k_grp = ((b.k_grp + 1) % 32)
        JOIN grp_stats c ON a.k_grp = ((c.k_grp + 31) % 32)
        ORDER BY a.k_grp ASC
    """

    sql_cte_4way_union_all = """
        WITH base_agg AS (
            SELECT
                k_grp,
                COUNT(*) AS cnt,
                SUM(v_i64) AS sum_v,
                MIN(v_i64) AS min_v,
                MAX(v_i64) AS max_v
            FROM opt_fact
            WHERE k_flag <> -1
            GROUP BY k_grp
        )
        SELECT 1 AS branch_id, k_grp, CAST(cnt AS DOUBLE) AS metric FROM base_agg
        UNION ALL
        SELECT 2 AS branch_id, k_grp, CAST(sum_v AS DOUBLE) AS metric FROM base_agg
        UNION ALL
        SELECT 3 AS branch_id, k_grp, CAST(min_v AS DOUBLE) AS metric FROM base_agg
        UNION ALL
        SELECT 4 AS branch_id, k_grp, CAST(max_v AS DOUBLE) AS metric FROM base_agg
        ORDER BY branch_id ASC, k_grp ASC
    """

    sql_inline_4way_agg_subsumption = """
        SELECT 1 AS branch_id, k_grp, CAST(COUNT(*) AS DOUBLE) AS metric
        FROM opt_fact WHERE k_flag <> -1 GROUP BY k_grp
        UNION ALL
        SELECT 2 AS branch_id, k_grp, CAST(SUM(v_i64) AS DOUBLE) AS metric
        FROM opt_fact WHERE k_flag <> -1 GROUP BY k_grp
        UNION ALL
        SELECT 3 AS branch_id, k_grp, CAST(MIN(v_dbl) AS DOUBLE) AS metric
        FROM opt_fact WHERE k_flag <> -1 GROUP BY k_grp
        UNION ALL
        SELECT 4 AS branch_id, k_grp, CAST(MAX(v_dbl) AS DOUBLE) AS metric
        FROM opt_fact WHERE k_flag <> -1 GROUP BY k_grp
        ORDER BY branch_id ASC, k_grp ASC
    """

    with (
        tenzza.connect(str(db_path), mode="duckdb", device="cpu", read_only=True, cpu_threads=4) as oracle,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as gpu_con,
    ):
        _assert_gpu_native_and_parity(gpu_con, oracle, sql_cte_self_join, label="cte_self_join")
        _assert_gpu_native_and_parity(gpu_con, oracle, sql_cte_three_way_ref, label="cte_3way")
        _assert_gpu_native_and_parity(
            gpu_con, oracle, sql_cte_4way_union_all, label="cte_4way_union_all"
        )
        _assert_gpu_native_and_parity(
            gpu_con, oracle, sql_inline_4way_agg_subsumption, label="inline_4way_agg_subsumption"
        )


# ---------------------------------------------------------------------------
# 4. Plan-Scoped Cross-Projection CSE
# ---------------------------------------------------------------------------


def test_plan_scoped_cross_projection_cse(tmp_path: Path) -> None:
    """Verify duplicate arithmetic, CASE, and string expressions across projections match Oracle."""
    device = _require_gpu()
    db_path = _build_m3_fixture_db(tmp_path / "m3_cse.duckdb", fact_rows=80_000)

    sql_cse_proj = """
        SELECT
            id,
            ((v_i64 * 7 + 13) % 97) + 1 AS e1,
            (((v_i64 * 7 + 13) % 97) + 1) * 2 AS e2,
            CASE
                WHEN ((v_i64 * 7 + 13) % 97) > 40 THEN ((v_i64 * 7 + 13) % 97)
                ELSE -((v_i64 * 7 + 13) % 97)
            END AS e3,
            UPPER(TRIM(label)) AS s1,
            STRLEN(UPPER(TRIM(label))) AS s2
        FROM opt_fact
        WHERE ((v_i64 * 7 + 13) % 97) >= 10 AND label IS NOT NULL
        ORDER BY id ASC
        LIMIT 250
    """
    sql_cse_agg = """
        SELECT
            k_grp,
            SUM(((v_i64 * 3 + 5) % 89)) AS s1,
            MIN(((v_i64 * 3 + 5) % 89)) AS mn1,
            MAX(((v_i64 * 3 + 5) % 89)) AS mx1,
            COUNT(*) AS cnt
        FROM opt_fact
        WHERE ((v_i64 * 3 + 5) % 89) > 5
        GROUP BY k_grp
        ORDER BY k_grp ASC
    """

    with (
        tenzza.connect(str(db_path), mode="duckdb", device="cpu", read_only=True, cpu_threads=4) as oracle,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as gpu_con,
    ):
        _assert_gpu_native_and_parity(gpu_con, oracle, sql_cse_proj, label="cse_projection")
        _assert_gpu_native_and_parity(gpu_con, oracle, sql_cse_agg, label="cse_agg")


# ---------------------------------------------------------------------------
# 5. tenzza_admission_stats() Schema, Read-Only Safety & Frozen 26-Col Status
# ---------------------------------------------------------------------------


def test_admission_stats_schema_observer_safety_and_26col_status(tmp_path: Path) -> None:
    """Verify tenzza_admission_stats() is 8-col read-only and tenzza_status() stays exact 26 cols."""
    device = _require_gpu()
    db_path = _build_m3_fixture_db(tmp_path / "m3_adm_stats.duckdb", fact_rows=40_000)

    with tenzza.connect(
        str(db_path),
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=4,
    ) as gpu_con:
        gpu_con.execute(
            "SELECT k_grp, COUNT(*), SUM(v_i64) FROM opt_fact GROUP BY k_grp ORDER BY k_grp"
        ).fetchall()

        cur_st = gpu_con.execute("SELECT * FROM tenzza_status()")
        st_cols = tuple(d[0] for d in cur_st.description)
        assert len(st_cols) == 26
        assert st_cols == TENZZA_STATUS_COLUMNS

        st_before = read_status(gpu_con)
        ss_before = read_storage_stats(gpu_con)
        assert st_before["selected_engine"] == "tenzza"

        cur_adm = gpu_con.execute("SELECT * FROM tenzza_admission_stats()")
        adm_cols = tuple(d[0] for d in cur_adm.description)
        adm_rows = cur_adm.fetchall()
        assert adm_cols == TENZZA_ADMISSION_STATS_COLUMNS, (
            f"Unexpected tenzza_admission_stats() columns: {adm_cols}"
        )
        assert len(adm_rows) == 1
        adm = dict(zip(adm_cols, adm_rows[0]))
        for key, val in adm.items():
            assert isinstance(val, int) and not isinstance(val, bool) and val >= 0, (
                f"Invalid admission stat {key}={val!r}"
            )
        total_admitted = (
            adm["fast_lane_admitted"]
            + adm["heavy_lane_admitted"]
            + adm["morsel_spill_admitted"]
        )
        assert total_admitted >= 1, f"Expected >= 1 admitted GPU query: {adm}"
        assert adm["active_grants"] == 0, adm
        assert adm["reserved_vram_bytes"] == 0, adm
        assert adm["queued_waiters"] == 0, adm

        # Strict read-only observer safety
        st_after = read_status(gpu_con)
        ss_after = read_storage_stats(gpu_con)
        assert st_after == st_before, "tenzza_admission_stats() mutated tenzza_status()"
        assert ss_after == ss_before, "tenzza_admission_stats() mutated tenzza_storage_stats()"
        assert len(st_after) == 26


# ---------------------------------------------------------------------------
# 6. SET tenzza_morsel_rows = 4096 vs 0 Exact Equivalence
# ---------------------------------------------------------------------------


def test_morsel_rows_4096_vs_0_exact_equivalence(tmp_path: Path) -> None:
    """Toggle SET tenzza_morsel_rows between 0 and 4096 and assert 100% Oracle parity."""
    device = _require_gpu()
    db_path = _build_m3_fixture_db(tmp_path / "m3_morsel_toggle.duckdb", fact_rows=50_000)

    queries = [
        (
            "morsel_ungrouped_agg",
            "SELECT COUNT(*), COUNT(v_dbl), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_dbl) "
            "FROM opt_fact WHERE k_flag >= 0",
        ),
        (
            "morsel_grouped_agg",
            "SELECT k_grp, COUNT(*) AS c, SUM(v_i64) AS s, AVG(v_dbl) AS a "
            "FROM opt_fact GROUP BY k_grp ORDER BY s DESC, k_grp ASC",
        ),
        (
            "morsel_join_agg",
            "SELECT d1.tier_id, COUNT(*) AS c, SUM(f.v_i64) AS s "
            "FROM opt_fact f JOIN opt_dim1 d1 ON f.dim1_id = d1.dim1_id "
            "GROUP BY d1.tier_id ORDER BY d1.tier_id ASC",
        ),
        (
            "morsel_topn",
            "SELECT id, k_grp, v_i64, short_code FROM opt_fact "
            "WHERE label IS NOT NULL ORDER BY v_i64 DESC, id ASC LIMIT 40 OFFSET 5",
        ),
        (
            "morsel_window",
            "SELECT k_grp, id, v_i64, rn FROM ("
            "SELECT k_grp, id, v_i64, "
            "ROW_NUMBER() OVER (PARTITION BY k_grp ORDER BY v_i64 DESC, id ASC) AS rn "
            "FROM opt_fact WHERE k_flag >= 0"
            ") w WHERE rn <= 3 ORDER BY k_grp ASC, rn ASC",
        ),
    ]

    with (
        tenzza.connect(str(db_path), mode="duckdb", device="cpu", read_only=True, cpu_threads=4) as oracle,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as gpu_con,
    ):
        for label, sql in queries:
            gpu_con.execute("SET tenzza_morsel_rows = 0")
            rows_full = _assert_gpu_native_and_parity(
                gpu_con, oracle, sql, label=f"{label}_full0"
            )
            gpu_con.execute("SET tenzza_morsel_rows = 4096")
            rows_morsel = _assert_gpu_native_and_parity(
                gpu_con, oracle, sql, label=f"{label}_morsel4096"
            )
            gpu_con.execute("SET tenzza_morsel_rows = 0")
            rows_full_again = _assert_gpu_native_and_parity(
                gpu_con, oracle, sql, label=f"{label}_full0_again"
            )
            _assert_rows_parity(rows_morsel, rows_full, label=f"{label}_4096_vs_0")
            _assert_rows_parity(rows_full_again, rows_full, label=f"{label}_0_repeat")


# ---------------------------------------------------------------------------
# 7. .arrow() / Arrow C Stream / .fetchnumpy() Output Parity
# ---------------------------------------------------------------------------


def test_arrow_and_numpy_output_parity(tmp_path: Path) -> None:
    """Verify GPU SQL output matches DuckDB Oracle through .arrow(), Arrow C stream, and NumPy."""
    device = _require_gpu()
    db_path = _build_m3_fixture_db(tmp_path / "m3_arrow_out.duckdb", fact_rows=60_000)

    sql = (
        "SELECT id, narrow_i64, k_grp, v_i64, v_dbl, narrow_dt, short_code, label "
        "FROM opt_fact WHERE id < 55000 ORDER BY id ASC"
    )
    has_pyarrow = importlib.util.find_spec("pyarrow") is not None

    with (
        tenzza.connect(str(db_path), mode="duckdb", device="cpu", read_only=True, cpu_threads=4) as oracle,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as gpu_con,
    ):
        ref_rows = oracle.execute(sql).fetchall()
        ref_np = oracle.execute(sql).fetchnumpy()
        ref_arrow = oracle.execute(sql).arrow() if has_pyarrow else None

        # 1. Standard fetchall + GPU engine verification
        got_rows = _assert_gpu_native_and_parity(gpu_con, oracle, sql, label="arrow_fetchall")
        assert len(got_rows) == 55_000

        # 2. .fetchnumpy() columnar parity
        got_np = gpu_con.execute(sql).fetchnumpy()
        assert list(got_np.keys()) == list(ref_np.keys())
        for col in ref_np:
            a, e = got_np[col], ref_np[col]
            mask_a = np.ma.getmaskarray(a)
            mask_e = np.ma.getmaskarray(e)
            assert np.array_equal(mask_a, mask_e), f"NULL mask mismatch on col {col}"
            valid = ~mask_e
            if np.any(valid):
                va, ve = np.asarray(a)[valid], np.asarray(e)[valid]
                if np.issubdtype(ve.dtype, np.floating):
                    assert np.allclose(va, ve, rtol=0.0, atol=0.0, equal_nan=True), col
                else:
                    assert np.array_equal(va, ve), col

        # 3. PyArrow .arrow() parity when pyarrow is installed
        if has_pyarrow and ref_arrow is not None:
            got_arrow = gpu_con.execute(sql).arrow()
            assert got_arrow.num_rows == 55_000
            assert got_arrow.column_names == ref_arrow.column_names
            assert got_arrow.equals(ref_arrow)

        # 4. Arrow C Data Interface (__arrow_c_stream__) round-trip parity
        verifier = duckdb.connect(":memory:", config={"threads": "2"})
        try:
            class _ArrowCStreamAdapter:
                def __init__(self, rel):
                    self._rel = rel
                def __arrow_c_stream__(self, requested_schema=None):
                    return self._rel.__arrow_c_stream__(requested_schema)
            stream_rows = verifier.from_arrow(_ArrowCStreamAdapter(gpu_con.sql(sql))).fetchall()
            _assert_rows_parity(stream_rows, ref_rows, label="arrow_c_stream_roundtrip")
        finally:
            verifier.close()


def test_morsel_unfiltered_projection_and_expr_agg_no_cse_aliasing(tmp_path: Path) -> None:
    """P0-2 regression: recycled DevicePool slabs across morsels must never alias Plan-Scoped CSE."""
    device = _require_gpu()
    db_path = tmp_path / "m3_morsel_cse_p02.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        builder.execute(
            """
            CREATE TABLE tm AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 10 AS INTEGER) AS g,
                CASE WHEN i % 10 = 0 THEN NULL ELSE CAST(i AS BIGINT) END AS b
            FROM range(12288) t(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    queries = [
        ("unfiltered_proj", "SELECT id + 1 AS x FROM tm ORDER BY x ASC"),
        (
            "unfiltered_expr_agg_all_null_grp",
            "SELECT g, COUNT(*) AS cnt, SUM(b + 1) AS s, AVG(b + 1) AS a "
            "FROM tm GROUP BY g ORDER BY g ASC",
        ),
    ]
    with (
        tenzza.connect(str(db_path), mode="duckdb", device="cpu", read_only=True, cpu_threads=4) as oracle,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as gpu_con,
    ):
        gpu_con.execute("SET tenzza_morsel_rows = 4096")
        for label, sql in queries:
            got = gpu_con.execute(sql).fetchall()
            ref = oracle.execute(sql).fetchall()
            assert got == ref, f"Morsel P0-2 regression mismatch on {label}: got[:5]={got[:5]} ref[:5]={ref[:5]}"
