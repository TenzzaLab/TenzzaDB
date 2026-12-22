# SPDX-License-Identifier: Apache-2.0
"""End-to-end GPU SQL parity tests for:
  1. Unified GPU Pipeline Fusion Boundary Planner (star join-probe-expr-agg,
     scan-expr-topn, whole-stage E5 JIT, lean AOT, dict-preserving vs non-dict
     consumers, and disable_specializations non-override).
  2. Rollup Aggregate Subsumption Pass 2.5 (finer GROUP BY -> coarser GROUP BY
     and global ungrouped rollup, consumer-before-producer execution order,
     0-row empty filtered inputs, all-NULL slices, AVG rollup over integer /
     DECIMAL / DOUBLE with NULLs, and negative semantic guards for COUNT(DISTINCT)
     and mismatched WHERE filters).

All queries are verified 100% against DuckDB CPU (config={"threads": "2"}).
"""

from __future__ import annotations

from decimal import Decimal
import math
import shutil
from pathlib import Path
import sys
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
        pytest.skip("GPU optimizer fusion & rollup tests require an available GPU")
    return dev


def _cell_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, Decimal) and isinstance(b, Decimal):
        return a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float, Decimal)) and isinstance(b, (int, float, Decimal)):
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
            assert _cell_equal(va, ve), (
                f"[{label}] mismatch at row {row_idx} col {col_idx}:\n"
                f"  actual  ={ra!r}\n  expected={re_row!r}"
            )


def _assert_gpu_parity(
    gpu_con: Any,
    cpu_con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    label: str,
) -> list[tuple[Any, ...]]:
    actual = gpu_con.execute(sql).fetchall()
    st = read_status(gpu_con)
    assert st["selected_engine"] == "tenzza", (
        f"[{label}] expected selected_engine='tenzza' on SQL:\n  {sql}\nstatus={st!r}"
    )
    assert st["support_code"] == "SUPPORTED", (
        f"[{label}] expected support_code='SUPPORTED', got {st['support_code']!r}"
    )
    assert int(st["cpu_fallback_executions"]) == 0, (
        f"[{label}] unexpected CPU fallback: {st!r}"
    )
    expected = cpu_con.execute(sql).fetchall()
    _assert_rows_parity(actual, expected, label=label)
    return actual


def _build_fixture_db(db_path: Path, *, n_rows: int = 32_000) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE t AS
            SELECT
                i::BIGINT AS id,
                (i % 16)::INTEGER AS a,
                (i % 64)::INTEGER AS b,
                (i % 128)::INTEGER AS dim_id,
                CASE
                    WHEN i % 16 = 15 THEN NULL
                    WHEN i % 7 = 0 THEN NULL
                    ELSE CAST(((i * 37) % 1000) - 250 AS BIGINT)
                END AS v,
                CASE
                    WHEN i % 16 = 15 THEN NULL
                    WHEN i % 11 = 0 THEN NULL
                    ELSE CAST((((i * 29) % 2000) - 500) * 0.25 AS DOUBLE)
                END AS v_dbl,
                CASE
                    WHEN i % 16 = 15 THEN NULL
                    WHEN i % 9 = 0 THEN NULL
                    ELSE CAST((((i * 13) % 10000) - 2000) / 100.0 AS DECIMAL(10, 2))
                END AS v_dec,
                (i % 20)::INTEGER AS dup_val,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    ELSE 'cat_' || LPAD((i % 24)::VARCHAR, 2, '0')
                END AS cat_str
            FROM range({n_rows}) r(i);
            """
        )
        con.execute(
            """
            CREATE TABLE dim_a AS
            SELECT
                i::INTEGER AS dim_id,
                (i % 8)::INTEGER AS region_id,
                'reg_' || (i % 8)::VARCHAR AS region_name,
                CAST((i % 7) + 1 AS BIGINT) AS dim_weight
            FROM range(128) r(i);
            """
        )
        con.execute(
            """
            CREATE TABLE tiny_t AS
            SELECT
                i::INTEGER AS a,
                (i % 4)::INTEGER AS b,
                CAST(i * 3 AS BIGINT) AS v,
                's_' || (i % 5)::VARCHAR AS s
            FROM range(64) r(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def test_rollup_and_fusion_module_cpu_contract() -> None:
    """Pure-CPU sanity check: zero torch import."""
    assert "torch" not in sys.modules


def test_rollup_subsumption_multilevel_and_zero_row(tmp_path: Path) -> None:
    """Verify fine(a,b) -> coarse(a) -> global_tot() rollup on non-empty, 0-row, and all-NULL."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "rollup_core.duckdb")

    queries = [
        (
            "rollup_fine_coarse_global_nonempty",
            """
            WITH fine AS (
                SELECT a, b, COUNT(*) AS cnt, SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
                GROUP BY a, b
            ),
            coarse AS (
                SELECT a, COUNT(*) AS cnt, SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
                GROUP BY a
            ),
            global_tot AS (
                SELECT COUNT(*) AS cnt, SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
            )
            SELECT 1 AS lvl, a, b, cnt, sv, mnv, mxv FROM fine
            UNION ALL
            SELECT 2 AS lvl, a, -1 AS b, cnt, sv, mnv, mxv FROM coarse
            UNION ALL
            SELECT 3 AS lvl, -1 AS a, -1 AS b, cnt, sv, mnv, mxv FROM global_tot
            ORDER BY lvl, a, b
            """,
        ),
        (
            "rollup_consumer_before_producer_order",
            """
            WITH global_tot AS (
                SELECT COUNT(*) AS cnt, COUNT(v) AS cnt_v, SUM(v) AS sv
                FROM t
                WHERE a >= 0
            ),
            coarse AS (
                SELECT a, COUNT(*) AS cnt, COUNT(v) AS cnt_v, SUM(v) AS sv
                FROM t
                WHERE a >= 0
                GROUP BY a
            ),
            fine AS (
                SELECT a, b, COUNT(*) AS cnt, COUNT(v) AS cnt_v, SUM(v) AS sv
                FROM t
                WHERE a >= 0
                GROUP BY a, b
            )
            SELECT 0 AS lvl, -1 AS a, -1 AS b, cnt, cnt_v, sv FROM global_tot
            UNION ALL
            SELECT 1 AS lvl, a, -1 AS b, cnt, cnt_v, sv FROM coarse
            UNION ALL
            SELECT 2 AS lvl, a, b, cnt, cnt_v, sv FROM fine
            ORDER BY lvl, a, b
            """,
        ),
        (
            "rollup_zero_row_empty_filtered_inputs",
            """
            WITH fine AS (
                SELECT a, b, COUNT(*) AS cnt, COUNT(v) AS cnt_v,
                       SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
                WHERE id < 0
                GROUP BY a, b
            ),
            coarse AS (
                SELECT a, COUNT(*) AS cnt, COUNT(v) AS cnt_v,
                       SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
                WHERE id < 0
                GROUP BY a
            ),
            global_tot AS (
                SELECT COUNT(*) AS cnt, COUNT(v) AS cnt_v,
                       SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
                WHERE id < 0
            )
            SELECT 1 AS lvl, a, b, cnt, cnt_v, sv, mnv, mxv FROM fine
            UNION ALL
            SELECT 2 AS lvl, a, -1 AS b, cnt, cnt_v, sv, mnv, mxv FROM coarse
            UNION ALL
            SELECT 3 AS lvl, -1 AS a, -1 AS b, cnt, cnt_v, sv, mnv, mxv FROM global_tot
            ORDER BY lvl, a, b
            """,
        ),
        (
            "rollup_all_null_slice",
            """
            WITH fine AS (
                SELECT a, b, COUNT(*) AS cnt, COUNT(v) AS cnt_v,
                       SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
                WHERE a = 15
                GROUP BY a, b
            ),
            coarse AS (
                SELECT a, COUNT(*) AS cnt, COUNT(v) AS cnt_v,
                       SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
                WHERE a = 15
                GROUP BY a
            ),
            global_tot AS (
                SELECT COUNT(*) AS cnt, COUNT(v) AS cnt_v,
                       SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv
                FROM t
                WHERE a = 15
            )
            SELECT 1 AS lvl, a, b, cnt, cnt_v, sv, mnv, mxv FROM fine
            UNION ALL
            SELECT 2 AS lvl, a, -1 AS b, cnt, cnt_v, sv, mnv, mxv FROM coarse
            UNION ALL
            SELECT 3 AS lvl, -1 AS a, -1 AS b, cnt, cnt_v, sv, mnv, mxv FROM global_tot
            ORDER BY lvl, a, b
            """,
        ),
    ]

    with (
        duckdb.connect(str(shutil.copy2(db_path, db_path.with_suffix(".cpu.duckdb"))), read_only=True, config={"threads": "2"}) as cpu_con,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=2,
        ) as gpu_con,
    ):
        for label, sql in queries:
            rows = _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
            if label == "rollup_zero_row_empty_filtered_inputs":
                # Ungrouped global rollup over 0 rows must produce 1 row with COUNT=0, SUM/MIN/MAX=NULL.
                assert rows == [(3, -1, -1, 0, 0, None, None, None)]


def test_rollup_subsumption_avg_from_sum_count(tmp_path: Path) -> None:
    """Verify AVG(x) rollup from (SUM(x), COUNT(x)) across BIGINT, DECIMAL, DOUBLE, and 0-row."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "rollup_avg.duckdb")

    queries = [
        (
            "rollup_avg_int_dec_dbl_nonempty",
            """
            WITH fine AS (
                SELECT a, b,
                       SUM(v) AS sv, COUNT(v) AS cv,
                       SUM(v_dbl) AS sd, COUNT(v_dbl) AS cd,
                       SUM(v_dec) AS sdec, COUNT(v_dec) AS cdec
                FROM t
                GROUP BY a, b
            ),
            coarse AS (
                SELECT a, AVG(v) AS av, AVG(v_dbl) AS ad, AVG(v_dec) AS adec
                FROM t
                GROUP BY a
            ),
            global_tot AS (
                SELECT AVG(v) AS av, AVG(v_dbl) AS ad, AVG(v_dec) AS adec
                FROM t
            )
            SELECT 1 AS lvl, a, AVG(sv) * 0.0 AS av, COUNT(*) * 1.0 AS ad, 0.0 AS adec
            FROM fine GROUP BY a
            UNION ALL
            SELECT 2 AS lvl, a, av, ad, adec FROM coarse
            UNION ALL
            SELECT 3 AS lvl, -1 AS a, av, ad, adec FROM global_tot
            ORDER BY lvl, a
            """,
        ),
        (
            "rollup_avg_zero_row_empty",
            """
            WITH fine AS (
                SELECT a, b, SUM(v) AS sv, COUNT(v) AS cv, SUM(v_dbl) AS sd, COUNT(v_dbl) AS cd
                FROM t
                WHERE id < 0
                GROUP BY a, b
            ),
            coarse AS (
                SELECT a, AVG(v) AS av, AVG(v_dbl) AS ad
                FROM t
                WHERE id < 0
                GROUP BY a
            ),
            global_tot AS (
                SELECT COUNT(*) AS cnt, AVG(v) AS av, AVG(v_dbl) AS ad
                FROM t
                WHERE id < 0
            )
            SELECT 1 AS lvl, a, sv::DOUBLE AS av, sd AS ad FROM fine
            UNION ALL
            SELECT 2 AS lvl, a, av, ad FROM coarse
            UNION ALL
            SELECT 3 AS lvl, cnt::INTEGER AS a, av, ad FROM global_tot
            ORDER BY lvl, a
            """,
        ),
    ]

    with (
        duckdb.connect(str(shutil.copy2(db_path, db_path.with_suffix(".cpu.duckdb"))), read_only=True, config={"threads": "2"}) as cpu_con,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=2,
        ) as gpu_con,
    ):
        for label, sql in queries:
            rows = _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
            if label == "rollup_avg_zero_row_empty":
                assert rows == [(3, 0, None, None)]


def test_rollup_subsumption_negative_guards(tmp_path: Path) -> None:
    """COUNT(DISTINCT), mismatched WHERE predicates, and AVG without COUNT(x) MUST NOT subsume."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "rollup_neg.duckdb")

    queries = [
        (
            "neg_count_distinct_must_not_subsume",
            """
            WITH fine AS (
                SELECT a, b, COUNT(DISTINCT dup_val) AS cd, COUNT(*) AS cnt
                FROM t
                GROUP BY a, b
            ),
            coarse AS (
                SELECT a, COUNT(DISTINCT dup_val) AS cd, COUNT(*) AS cnt
                FROM t
                GROUP BY a
            ),
            global_tot AS (
                SELECT COUNT(DISTINCT dup_val) AS cd, COUNT(*) AS cnt
                FROM t
            )
            SELECT 1 AS lvl, a, b, cd, cnt FROM fine
            UNION ALL
            SELECT 2 AS lvl, a, -1 AS b, cd, cnt FROM coarse
            UNION ALL
            SELECT 3 AS lvl, -1 AS a, -1 AS b, cd, cnt FROM global_tot
            ORDER BY lvl, a, b
            """,
        ),
        (
            "neg_mismatched_where_must_not_subsume",
            """
            WITH fine AS (
                SELECT a, b, COUNT(*) AS cnt, SUM(v) AS sv
                FROM t
                WHERE a < 8
                GROUP BY a, b
            ),
            coarse AS (
                SELECT a, COUNT(*) AS cnt, SUM(v) AS sv
                FROM t
                WHERE a < 12
                GROUP BY a
            ),
            global_tot AS (
                SELECT COUNT(*) AS cnt, SUM(v) AS sv
                FROM t
                WHERE v > 0
            )
            SELECT 1 AS lvl, a, b, cnt, sv FROM fine
            UNION ALL
            SELECT 2 AS lvl, a, -1 AS b, cnt, sv FROM coarse
            UNION ALL
            SELECT 3 AS lvl, -1 AS a, -1 AS b, cnt, sv FROM global_tot
            ORDER BY lvl, a, b
            """,
        ),
        (
            "neg_avg_without_exact_count_must_not_subsume",
            """
            WITH fine AS (
                SELECT a, b, COUNT(*) AS cnt, SUM(v) AS sv
                FROM t
                GROUP BY a, b
            ),
            coarse AS (
                SELECT a, AVG(v) AS av
                FROM t
                GROUP BY a
            )
            SELECT 1 AS lvl, a, SUM(cnt)::DOUBLE AS x FROM fine GROUP BY a
            UNION ALL
            SELECT 2 AS lvl, a, av AS x FROM coarse
            ORDER BY lvl, a
            """,
        ),
    ]

    with (
        duckdb.connect(str(shutil.copy2(db_path, db_path.with_suffix(".cpu.duckdb"))), read_only=True, config={"threads": "2"}) as cpu_con,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=2,
        ) as gpu_con,
    ):
        for label, sql in queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)


def test_fusion_boundary_planner_and_dict_demand_parity(tmp_path: Path) -> None:
    """Verify all fusion boundary kinds, dict demand paths, and disable_specializations parity."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "fusion_boundary.duckdb")

    queries = [
        (
            "fusion_star_join_probe_expr_agg",
            """
            SELECT d.region_id, COUNT(*) AS cnt, SUM(t.v * d.dim_weight) AS weighted_sum
            FROM t
            INNER JOIN dim_a d ON t.dim_id = d.dim_id
            WHERE t.a < 12 AND d.dim_weight >= 2
            GROUP BY d.region_id
            ORDER BY d.region_id
            """,
        ),
        (
            "fusion_scan_expr_topn",
            """
            SELECT id, a, v, (v * 3 + a) AS score
            FROM t
            WHERE v IS NOT NULL AND a < 10
            ORDER BY (v * 3 + a) DESC, id ASC
            LIMIT 25
            """,
        ),
        (
            "fusion_whole_stage_e5_jit_scalar_dag",
            """
            SELECT a,
                   COUNT(*) AS cnt,
                   SUM(CASE WHEN v > 0 THEN v * 2 + b ELSE -v + 1 END) AS expr_sum
            FROM t
            WHERE (a + b) % 3 = 0 AND v IS NOT NULL
            GROUP BY a
            ORDER BY a
            """,
        ),
        (
            "fusion_lean_aot_tiny_table",
            """
            SELECT a, COUNT(*) AS cnt, SUM(v) AS sv
            FROM tiny_t
            WHERE s LIKE 's_%'
            GROUP BY a
            ORDER BY a
            """,
        ),
        (
            "dict_demand_preserving_vs_non_dict",
            """
            SELECT cat_str, COUNT(*) AS cnt, COUNT(cat_str) AS non_null_cnt,
                   MIN(cat_str) AS mn, MAX(cat_str) AS mx
            FROM t
            WHERE cat_str IS NOT NULL AND cat_str LIKE 'cat_%'
            GROUP BY cat_str
            ORDER BY cat_str
            """,
        ),
        (
            "dict_demand_non_dict_concat_consumer",
            """
            SELECT CONCAT(cat_str, '_', a::VARCHAR) AS tag, COUNT(*) AS cnt
            FROM t
            WHERE cat_str IS NOT NULL AND a < 4
            GROUP BY 1
            ORDER BY 1
            LIMIT 20
            """,
        ),
    ]

    with (
        duckdb.connect(str(shutil.copy2(db_path, db_path.with_suffix(".cpu.duckdb"))), read_only=True, config={"threads": "2"}) as cpu_con,
        tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=2,
        ) as gpu_con,
    ):
        for label, sql in queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)

        # Verify disabling specializations preserves exact parity without override.
        gpu_con.execute("SET tenzza_disable_specializations = true")
        for label, sql in queries[:3]:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=f"{label}_nospec")
        gpu_con.execute("SET tenzza_disable_specializations = false")
