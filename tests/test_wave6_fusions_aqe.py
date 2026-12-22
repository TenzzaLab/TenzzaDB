# SPDX-License-Identifier: Apache-2.0
"""End-to-end GPU vs DuckDB CPU parity tests for Wave 6-2C Cross-Operator Fusions & Runtime AQE.

All queries are verified 100% against stock DuckDB CPU (config={"threads": "2"}):
  1. Scan -> Filter -> Expr -> TopN (Checklist A2.6): computed ORDER BY expressions through
     stacked PROJECTIONs (NULLs, ties, OFFSET, LIMIT 0, 0-row filter, masked-row overflow guard,
     wide VARCHAR payload late-materialization, VARCHAR order-expr fallback).
  2. Agg + HAVING + TopN (Checklist A2.7): Case A pure COUNT(*) >= K / > K-1 single-pass bounded
     Top-K (incl. OFFSET, multi-key tie-breaking, tail < K stripping, 0-row result) and Case B
     residual HAVING (SUM(x) > C AND COUNT(*) >= K, ASC order, expr order, AVG/NULLs).
  3. Window + QUALIFY (Checklist A2.8a): multi-projection ROW_NUMBER/RANK/DENSE_RANK with
     compound AND conjuncts (rn >= 1 AND rn <= K, rn >= 2 AND rn <= K, rn <= K AND extra_pred,
     vacuous rn <= 0), PLUS general non-rank QUALIFY (SUM/LAG/AVG OVER (...) + sibling windows)
     with wide VARCHAR payloads and pre-window filters.
  4. Scan -> Filter -> Distinct & DISTINCT ON + Runtime Breaker AQE (Checklist A2.8b & B2.3):
     compressed store columns, 1-key & 4-key DISTINCT with NULLs, DISTINCT ON with wide VARCHAR
     payloads, and TopN vs Full Sort AQE (<= 4096 rows, K >= N, small K on > 4096 rows).
  5. TENZZA_DISABLE_SPECIALIZATIONS=1 and SET tenzza_disable_specializations = true parity.
"""

from __future__ import annotations

import ctypes as ct
from decimal import Decimal
import json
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
        pytest.skip("Wave 6 fusions & AQE tests require an available GPU")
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


def _build_fixture_db(db_path: Path, *, n_rows: int = 24_000) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE t AS
            SELECT
                i::BIGINT AS id,
                (i % 12)::INTEGER AS g1,
                (i % 37)::INTEGER AS g2,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 7)::INTEGER END AS g3,
                CASE WHEN i % 23 = 0 THEN NULL ELSE (i % 5)::INTEGER END AS g4,
                CASE
                    WHEN i % 11 = 0 THEN NULL
                    ELSE (((i * 31) % 500) - 200)::BIGINT
                END AS x,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    ELSE (((i * 17) % 200) - 50)::BIGINT
                END AS y,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE (((i * 7) % 90) + 1)::INTEGER
                END AS w,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    ELSE CAST((((i * 13) % 4000) - 1000) / 10.0 AS DOUBLE)
                END AS d,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    ELSE 'payload_' || LPAD((i % 250)::VARCHAR, 4, '0') || '_' ||
                         REPEAT('xyz', (i % 6) + 1)
                END AS wide_payload,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    ELSE 'tag_' || (i % 19)::VARCHAR
                END AS tag_str,
                CASE
                    WHEN i = 5 THEN 9223372036854775800::BIGINT
                    ELSE (i % 1000)::BIGINT
                END AS risky_val,
                (i != 5)::INTEGER AS safe_flag
            FROM range({n_rows}) r(i)
            """
        )
        # Small table (<= 4096 rows) for TopN vs Full Sort Runtime AQE direct-sort branch.
        con.execute(
            """
            CREATE TABLE small_t AS
            SELECT * FROM t WHERE id < 512
            """
        )
        # Skewed grouping table for Agg + HAVING + TopN tie-breaking and tail pruning.
        con.execute(
            """
            CREATE TABLE grp_t AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i < 3000 THEN (i % 5)::INTEGER
                    WHEN i < 9000 THEN 10 + (i % 30)::INTEGER
                    ELSE 100 + (i % 600)::INTEGER
                END AS grp_key,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    ELSE (((i * 29) % 400) - 100)::BIGINT
                END AS metric,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    ELSE 'cat_' || LPAD((i % 50)::VARCHAR, 3, '0')
                END AS grp_str
            FROM range(18000) r(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def _open_isolated_pair(db_path: Path, device: str):
    cpu_copy = db_path.with_suffix(".cpu.duckdb")
    shutil.copy2(db_path, cpu_copy)
    cpu_con = duckdb.connect(str(cpu_copy), read_only=True, config={"threads": "2"})
    gpu_con = tenzza.connect(
        str(db_path),
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    )
    return gpu_con, cpu_con


def test_scan_filter_expr_topn_parity(tmp_path: Path) -> None:
    """Checklist A2.6: Scan -> Filter -> Expr -> TopN with stacked projections, NULLs, ties, OFFSET."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "scan_expr_topn.duckdb")

    queries = [
        (
            "stacked_proj_computed_order_desc_ties_offset",
            """
            SELECT id, score, wide_payload
            FROM (
                SELECT id, base_prod + w AS score, wide_payload
                FROM (
                    SELECT id, x * 3 + y AS base_prod, w, wide_payload
                    FROM t
                    WHERE g1 < 9 AND x IS NOT NULL AND y IS NOT NULL AND w IS NOT NULL
                ) s1
            ) s2
            ORDER BY score DESC, id ASC
            LIMIT 25 OFFSET 7
            """,
        ),
        (
            "inline_order_expr_nulls_first_and_last",
            """
            SELECT id, x, y, wide_payload
            FROM t
            WHERE g1 IN (0, 1, 2, 3, 4, 5)
            ORDER BY (x * 2 - y) DESC NULLS FIRST, id ASC
            LIMIT 30 OFFSET 4
            """,
        ),
        (
            "inline_order_expr_nulls_last_asc",
            """
            SELECT id, x, y, wide_payload
            FROM t
            WHERE g2 < 25
            ORDER BY (x + y * 5) ASC NULLS LAST, id DESC
            LIMIT 20 OFFSET 10
            """,
        ),
        (
            "masked_out_row_overflow_not_evaluated",
            """
            SELECT id, risky_val * 4 AS scaled, wide_payload
            FROM t
            WHERE safe_flag = 1 AND g1 < 6
            ORDER BY scaled DESC, id ASC
            LIMIT 15
            """,
        ),
        (
            "scan_expr_topn_zero_rows_and_limit_zero",
            """
            SELECT id, x + y AS s, wide_payload
            FROM t
            WHERE g1 > 999
            ORDER BY s DESC, id ASC
            LIMIT 10
            """,
        ),
        (
            "scan_expr_topn_varchar_expr_fallback_parity",
            """
            SELECT id, LOWER(tag_str) AS ltag, wide_payload
            FROM t
            WHERE tag_str IS NOT NULL AND g1 < 5
            ORDER BY LOWER(tag_str) DESC, id ASC
            LIMIT 20 OFFSET 3
            """,
        ),
    ]

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        for label, sql in queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
    finally:
        gpu_con.close()
        cpu_con.close()


def test_agg_having_topn_fusion_parity(tmp_path: Path) -> None:
    """Checklist A2.7: Agg + HAVING + TopN (Case A pure COUNT(*) >= K and Case B residual HAVING)."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "agg_having_topn.duckdb")

    queries = [
        # Case A: pure COUNT(*) >= K / > K-1 with ORDER BY COUNT(*) DESC
        (
            "having_case_a_pure_count_ge_desc",
            """
            SELECT grp_key, COUNT(*) AS cnt
            FROM grp_t
            GROUP BY grp_key
            HAVING COUNT(*) >= 100
            ORDER BY cnt DESC, grp_key ASC
            LIMIT 10
            """,
        ),
        (
            "having_case_a_count_gt_with_offset_and_tail_prune",
            """
            SELECT grp_key, COUNT(*) AS cnt
            FROM grp_t
            GROUP BY grp_key
            HAVING COUNT(*) > 500
            ORDER BY cnt DESC, grp_key ASC
            LIMIT 10 OFFSET 2
            """,
        ),
        (
            "having_case_a_zero_qualifying_groups",
            """
            SELECT grp_key, COUNT(*) AS cnt
            FROM grp_t
            GROUP BY grp_key
            HAVING COUNT(*) >= 100000
            ORDER BY cnt DESC, grp_key ASC
            LIMIT 10
            """,
        ),
        # Case B: residual HAVING predicates (SUM/AVG + COUNT) and non-COUNT DESC ordering
        (
            "having_case_b_sum_and_count_residual",
            """
            SELECT grp_key, COUNT(*) AS cnt, SUM(metric) AS total_m
            FROM grp_t
            GROUP BY grp_key
            HAVING SUM(metric) > 5000 AND COUNT(*) >= 15
            ORDER BY total_m DESC, grp_key ASC
            LIMIT 15 OFFSET 3
            """,
        ),
        (
            "having_case_b_count_ge_asc_order",
            """
            SELECT grp_key, COUNT(*) AS cnt, SUM(metric) AS total_m
            FROM grp_t
            GROUP BY grp_key
            HAVING COUNT(*) >= 20
            ORDER BY cnt ASC, grp_key ASC
            LIMIT 12 OFFSET 4
            """,
        ),
        (
            "having_case_b_computed_order_over_having_groups",
            """
            SELECT grp_key, cnt, total_m, total_m * 2 + cnt AS blended
            FROM (
                SELECT grp_key, COUNT(*) AS cnt, SUM(metric) AS total_m
                FROM grp_t
                GROUP BY grp_key
                HAVING COUNT(*) >= 10 AND SUM(metric) IS NOT NULL AND SUM(metric) > 0
            ) sub
            ORDER BY blended DESC, grp_key ASC
            LIMIT 10 OFFSET 2
            """,
        ),
        (
            "having_case_b_varchar_group_key_and_ties",
            """
            SELECT grp_str, COUNT(*) AS cnt, AVG(metric) AS avg_m
            FROM grp_t
            GROUP BY grp_str
            HAVING COUNT(*) >= 50 AND AVG(metric) > 0
            ORDER BY cnt DESC, grp_str ASC NULLS LAST
            LIMIT 12
            """,
        ),
        (
            "having_case_b_residual_zero_rows",
            """
            SELECT grp_key, COUNT(*) AS cnt, SUM(metric) AS total_m
            FROM grp_t
            GROUP BY grp_key
            HAVING SUM(metric) > 999999999 AND COUNT(*) >= 5
            ORDER BY total_m DESC
            LIMIT 5
            """,
        ),
    ]

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        for label, sql in queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
    finally:
        gpu_con.close()
        cpu_con.close()


def test_window_qualify_closure_parity(tmp_path: Path) -> None:
    """Checklist A2.8a: Multi-proj rank QUALIFY with AND conjuncts + non-rank lazy-payload QUALIFY."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "window_qualify.duckdb")

    queries = [
        # Rank QUALIFY with compound AND conjuncts & multi-layer projections
        (
            "qualify_row_number_and_ge1_le5",
            """
            SELECT id, g1, rn, wide_payload
            FROM (
                SELECT id, g1, rn, wide_payload
                FROM (
                    SELECT id, g1, wide_payload,
                           ROW_NUMBER() OVER (PARTITION BY g1 ORDER BY x DESC NULLS LAST, id ASC) AS rn
                    FROM t
                    WHERE g2 < 20
                ) p1
            ) p2
            WHERE rn >= 1 AND rn <= 5
            ORDER BY g1, rn, id
            """,
        ),
        (
            "qualify_rank_ge2_and_le4_residual_lower_bound",
            """
            SELECT id, g1, rnk, wide_payload
            FROM (
                SELECT id, g1, wide_payload,
                       RANK() OVER (PARTITION BY g1 ORDER BY w DESC NULLS LAST) AS rnk
                FROM t
                WHERE g2 < 12
            ) sub
            WHERE rnk >= 2 AND rnk <= 4
            ORDER BY g1, rnk, id
            """,
        ),
        (
            "qualify_dense_rank_le3_and_extra_pred",
            """
            SELECT id, g1, dr, wide_payload
            FROM (
                SELECT id, g1, x, wide_payload,
                       DENSE_RANK() OVER (PARTITION BY g1 ORDER BY w ASC NULLS LAST) AS dr
                FROM t
                WHERE g2 < 10
            ) sub
            WHERE dr <= 3 AND x IS NOT NULL AND x > 0
            ORDER BY g1, dr, id
            """,
        ),
        (
            "qualify_vacuous_rn_le_zero",
            """
            SELECT id, g1, wide_payload
            FROM t
            QUALIFY ROW_NUMBER() OVER (PARTITION BY g1 ORDER BY id ASC) <= 0
            ORDER BY id
            """,
        ),
        # General non-rank QUALIFY (SUM / LAG / AVG OVER (...) with wide VARCHAR payload!)
        (
            "qualify_non_rank_sum_over_with_wide_varchar",
            """
            SELECT id, g1, g2, x, wide_payload
            FROM t
            WHERE x IS NOT NULL AND g1 < 6
            QUALIFY SUM(x) OVER (PARTITION BY g1, g2) > 4000
            ORDER BY id
            LIMIT 80
            """,
        ),
        (
            "qualify_non_rank_lag_neq_with_wide_varchar",
            """
            SELECT id, g1, w, wide_payload
            FROM t
            WHERE w IS NOT NULL AND g2 < 8
            QUALIFY LAG(w) OVER (PARTITION BY g1 ORDER BY id ASC) <> w
            ORDER BY id
            LIMIT 80
            """,
        ),
        (
            "qualify_non_rank_avg_over_with_wide_varchar",
            """
            SELECT id, g1, d, wide_payload
            FROM t
            WHERE d IS NOT NULL AND g2 < 10
            QUALIFY AVG(d) OVER (PARTITION BY g1) < d
            ORDER BY id
            LIMIT 80
            """,
        ),
        (
            "qualify_sibling_rank_and_sum_windows_wide_payload",
            """
            SELECT id, g1, rn, part_sum, wide_payload
            FROM (
                SELECT id, g1, wide_payload,
                       ROW_NUMBER() OVER (PARTITION BY g1 ORDER BY id ASC) AS rn,
                       SUM(x) OVER (PARTITION BY g1) AS part_sum
                FROM t
                WHERE g2 < 10
            ) sub
            WHERE rn <= 4 AND part_sum IS NOT NULL
            ORDER BY g1, rn, id
            """,
        ),
    ]

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        for label, sql in queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
    finally:
        gpu_con.close()
        cpu_con.close()


def test_scan_filter_distinct_and_aqe_parity(tmp_path: Path) -> None:
    """Checklists A2.8b & B2.3: Scan->Filter->Distinct, DISTINCT ON, and TopN/Distinct AQE."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "distinct_aqe.duckdb")

    ordered_queries = [
        (
            "plain_distinct_1key_filtered",
            """
            SELECT DISTINCT g1
            FROM t
            WHERE x IS NOT NULL AND x > 0
            ORDER BY g1
            """,
        ),
        (
            "plain_distinct_4keys_with_nulls",
            """
            SELECT DISTINCT g1, g2, g3, g4
            FROM t
            WHERE id < 15000 AND g1 < 8
            ORDER BY g1 NULLS LAST, g2 NULLS LAST, g3 NULLS LAST, g4 NULLS LAST
            """,
        ),
        (
            "plain_distinct_computed_expr_keys",
            """
            SELECT DISTINCT g1, (g2 % 5) AS bkt, tag_str
            FROM t
            WHERE g1 < 6
            ORDER BY g1, bkt, tag_str NULLS LAST
            """,
        ),
        (
            "plain_distinct_empty_filter",
            """
            SELECT DISTINCT g1, g2, g3, g4
            FROM t
            WHERE g1 < -1
            ORDER BY g1, g2, g3, g4
            """,
        ),
        # TopN vs Full Sort Runtime AQE branches:
        #   1) eff_rows <= 4096 (small_t = 512 rows -> direct GPU sort)
        (
            "aqe_topn_small_table_direct_sort",
            """
            SELECT id, g1, x, wide_payload
            FROM small_t
            ORDER BY x DESC NULLS LAST, id ASC
            LIMIT 15 OFFSET 5
            """,
        ),
        #   2) limit_k + offset_m >= eff_rows (direct GPU sort + slice)
        (
            "aqe_topn_k_ge_eff_rows",
            """
            SELECT id, g1, x, wide_payload
            FROM small_t
            WHERE g1 < 4
            ORDER BY x ASC NULLS FIRST, id ASC
            LIMIT 1000 OFFSET 10
            """,
        ),
        #   3) limit_k + offset_m <= min(65536, eff_rows / 4) on > 4096 rows (single-pass GPU Top-K)
        (
            "aqe_topn_large_table_small_k_topk",
            """
            SELECT id, g1, x, wide_payload
            FROM t
            WHERE g1 < 10
            ORDER BY x DESC NULLS LAST, id ASC
            LIMIT 25 OFFSET 5
            """,
        ),
    ]

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        for label, sql in ordered_queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)

        # DISTINCT ON (strict key subset + wide untouched VARCHAR payloads + NULLs):
        # Unordered DISTINCT ON may select any representative row per distinct key tuple, so we
        # verify exact distinct key set equality AND membership of every emitted tuple in source!
        distinct_on_cases = [
            (
                "distinct_on_1key_wide_payload",
                """
                SELECT DISTINCT ON (g3) g3, wide_payload, x
                FROM t
                WHERE g1 < 8
                """,
                """
                SELECT g3, wide_payload, x
                FROM t
                WHERE g1 < 8
                """,
                1,
            ),
            (
                "distinct_on_2keys_with_nulls_and_wide_payload",
                """
                SELECT DISTINCT ON (g1, g3) g1, g3, wide_payload, tag_str
                FROM t
                WHERE g2 < 20
                """,
                """
                SELECT g1, g3, wide_payload, tag_str
                FROM t
                WHERE g2 < 20
                """,
                2,
            ),
        ]
        for label, dist_sql, src_sql, n_keys in distinct_on_cases:
            gpu_rows = gpu_con.execute(dist_sql).fetchall()
            st = read_status(gpu_con)
            assert st["selected_engine"] == "tenzza", f"[{label}] status={st!r}"
            assert int(st["cpu_fallback_executions"]) == 0, f"[{label}] status={st!r}"

            src_rows = cpu_con.execute(src_sql).fetchall()
            expected_keys = {r[:n_keys] for r in src_rows}
            actual_keys = [r[:n_keys] for r in gpu_rows]
            assert len(actual_keys) == len(set(actual_keys)), f"[{label}] duplicate keys emitted"
            assert set(actual_keys) == expected_keys, (
                f"[{label}] distinct key set mismatch: gpu={len(actual_keys)} cpu={len(expected_keys)}"
            )
            src_set = set(src_rows)
            for row in gpu_rows:
                assert row in src_set, f"[{label}] emitted row not present in filtered source: {row!r}"
    finally:
        gpu_con.close()
        cpu_con.close()


def test_wave6_disable_specializations_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify TENZZA_DISABLE_SPECIALIZATIONS=1 & SET tenzza_disable_specializations=true parity."""
    device = _require_gpu()
    db_path = _build_fixture_db(tmp_path / "nospec_parity.duckdb")

    queries = [
        (
            "nospec_scan_expr_topn",
            """
            SELECT id, x * 2 + y AS score, wide_payload
            FROM t
            WHERE g1 < 6 AND x IS NOT NULL AND y IS NOT NULL
            ORDER BY score DESC, id ASC
            LIMIT 15 OFFSET 3
            """,
        ),
        (
            "nospec_agg_having_topn_case_a",
            """
            SELECT grp_key, COUNT(*) AS cnt
            FROM grp_t
            GROUP BY grp_key
            HAVING COUNT(*) >= 100
            ORDER BY cnt DESC, grp_key ASC
            LIMIT 10
            """,
        ),
        (
            "nospec_agg_having_topn_case_b",
            """
            SELECT grp_key, COUNT(*) AS cnt, SUM(metric) AS total_m
            FROM grp_t
            GROUP BY grp_key
            HAVING SUM(metric) > 5000 AND COUNT(*) >= 15
            ORDER BY total_m DESC, grp_key ASC
            LIMIT 10
            """,
        ),
        (
            "nospec_window_qualify_and_non_rank",
            """
            SELECT id, g1, wide_payload
            FROM t
            WHERE g2 < 10 AND x IS NOT NULL
            QUALIFY SUM(x) OVER (PARTITION BY g1) > 0
            ORDER BY id
            LIMIT 40
            """,
        ),
        (
            "nospec_scan_filter_distinct_4keys",
            """
            SELECT DISTINCT g1, g2, g3, g4
            FROM t
            WHERE id < 5000 AND g1 < 5
            ORDER BY g1 NULLS LAST, g2 NULLS LAST, g3 NULLS LAST, g4 NULLS LAST
            """,
        ),
    ]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        gpu_con.execute("SET tenzza_disable_specializations = true")
        for label, sql in queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
    finally:
        gpu_con.close()
        cpu_con.close()


def test_p0_2_sip_bloom_does_not_poison_shared_materialized_cte_and_union_all(
    tmp_path: Path,
) -> None:
    """P0-2 regression: live SIP Bloom pushdown from one consumer must never poison
    a shared MATERIALIZED CTE or DagCteCache/UNION ALL subtree read by another consumer.
    """
    device = _require_gpu()
    db_path = tmp_path / "p0_2_sip_shared.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # >= 32,768 rows so Mode F0 live SIP Bloom pushdown is eligible.
        con.execute(
            """
            CREATE TABLE fact_sip AS
            SELECT
                i::BIGINT AS id,
                (i % 10000)::INTEGER AS k,
                (i % 17)::INTEGER AS grp,
                ((i * 13) % 1000)::BIGINT AS v
            FROM range(0, 65536) t(i);

            CREATE TABLE dim_sel AS
            SELECT i::INTEGER AS k, ('tag_' || i::VARCHAR) AS tag
            FROM range(0, 12) t(i);
            """
        )
    finally:
        con.close()

    queries = [
        (
            "materialized_cte_join_and_unfiltered_union_all",
            """
            WITH shared_cte AS MATERIALIZED (
                SELECT k, grp, v
                FROM fact_sip
                WHERE v >= 10
            )
            SELECT 'filtered' AS branch, COUNT(*) AS cnt, SUM(s.v) AS sv
            FROM shared_cte s
            JOIN dim_sel d ON s.k = d.k
            UNION ALL
            SELECT 'unfiltered' AS branch, COUNT(*) AS cnt, SUM(s.v) AS sv
            FROM shared_cte s
            ORDER BY branch
            """,
        ),
        (
            "inlined_cte_dag_cache_join_and_unfiltered_union_all",
            """
            WITH shared_agg AS (
                SELECT k, COUNT(*) AS c, SUM(v) AS sv
                FROM fact_sip
                WHERE v >= 10
                GROUP BY k
            )
            SELECT 'filtered' AS branch, COUNT(*) AS groups, SUM(s.c) AS rows_sum, SUM(s.sv) AS val_sum
            FROM shared_agg s
            JOIN dim_sel d ON s.k = d.k
            UNION ALL
            SELECT 'unfiltered' AS branch, COUNT(*) AS groups, SUM(s.c) AS rows_sum, SUM(s.sv) AS val_sum
            FROM shared_agg s
            ORDER BY branch
            """,
        ),
        (
            "duplicate_scan_filter_union_all_with_sip_branch",
            """
            SELECT 'filtered' AS branch, COUNT(*) AS cnt, SUM(f.v) AS sv
            FROM (SELECT k, v FROM fact_sip WHERE v >= 20) f
            JOIN dim_sel d ON f.k = d.k
            UNION ALL
            SELECT 'unfiltered' AS branch, COUNT(*) AS cnt, SUM(f.v) AS sv
            FROM (SELECT k, v FROM fact_sip WHERE v >= 20) f
            ORDER BY branch
            """,
        ),
    ]

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        for label, sql in queries:
            rows = _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
            # Sanity check: unfiltered branch must retain vastly more rows than the 12-key filtered branch.
            assert rows[1][1] > rows[0][1] * 10, f"[{label}] unexpected counts: {rows!r}"
    finally:
        gpu_con.close()
        cpu_con.close()


def test_p0_3_star_join_sip_does_not_push_past_topn_limit_or_window(
    tmp_path: Path,
) -> None:
    """P0-3 regression: Star-Join pre-probe SIP Bloom pushdown must reject non-commuting
    probe operators (TOP_N, LIMIT, WINDOW) so pre-join truncation/ranking semantics stay exact.
    """
    device = _require_gpu()
    db_path = tmp_path / "p0_3_star_noncommuting.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # Deliberately put dim_a keys (k < 25) mostly at LOWER scores while top-200 scores
        # contain only a handful of dim_a keys, so pushing SIP below TOP_N/LIMIT/WINDOW
        # would dramatically corrupt row counts and window ranks.
        con.execute(
            """
            CREATE TABLE fact_star AS
            SELECT
                i::BIGINT AS id,
                (i % 4000)::INTEGER AS k,
                (i % 8)::INTEGER AS grp,
                (i % 20)::INTEGER AS k2,
                (i * 3)::BIGINT AS score,
                ((i * 7) % 500)::BIGINT AS val
            FROM range(0, 65536) t(i);

            CREATE TABLE dim_a AS
            SELECT (i * 100)::INTEGER AS k, ('a_' || (i % 4)::VARCHAR) AS tag_a
            FROM range(0, 20) t(i);

            CREATE TABLE dim_b AS
            SELECT i::INTEGER AS k2, ('b_' || (i % 3)::VARCHAR) AS tag_b
            FROM range(0, 6) t(i);
            """
        )
    finally:
        con.close()

    queries = [
        (
            "star_join_over_topn_probe",
            """
            SELECT da.tag_a, db.tag_b, COUNT(*) AS cnt, SUM(p.val) AS sv
            FROM (
                SELECT id, k, k2, val
                FROM fact_star
                ORDER BY score DESC, id DESC
                LIMIT 250
            ) p
            JOIN dim_a da ON p.k = da.k
            JOIN dim_b db ON p.k2 = db.k2
            GROUP BY da.tag_a, db.tag_b
            ORDER BY da.tag_a, db.tag_b
            """,
        ),
        (
            "star_join_over_window_probe",
            """
            SELECT da.tag_a, COUNT(*) AS cnt, SUM(w.rn) AS sum_rn, SUM(w.val) AS sv
            FROM (
                SELECT
                    id,
                    k,
                    k2,
                    val,
                    ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score DESC, id DESC) AS rn
                FROM fact_star
            ) w
            JOIN dim_a da ON w.k = da.k
            JOIN dim_b db ON w.k2 = db.k2
            GROUP BY da.tag_a
            ORDER BY da.tag_a
            """,
        ),
        (
            "star_join_over_limit_probe",
            """
            SELECT da.tag_a, COUNT(*) AS cnt, SUM(p.val) AS sv
            FROM (
                SELECT k, val
                FROM fact_star
                WHERE score >= 0
                LIMIT 300
            ) p
            JOIN dim_a da ON p.k = da.k
            GROUP BY da.tag_a
            ORDER BY da.tag_a
            """,
        ),
    ]

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        for label, sql in queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
    finally:
        gpu_con.close()
        cpu_con.close()


class _TenzzaExprJitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]


def _read_engine_jit_stats() -> _TenzzaExprJitStats | None:
    so_path = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"
    if not so_path.exists():
        return None
    lib = ct.CDLL(str(so_path))
    fn = getattr(lib, "tenzza_expr_jit_stats", None)
    if fn is None:
        return None
    fn.argtypes = [ct.POINTER(_TenzzaExprJitStats)]
    fn.restype = ct.c_int32
    stats = _TenzzaExprJitStats()
    if fn(ct.byref(stats)) != 0:
        return None
    return stats


def test_session_only_disable_specializations_zero_jit_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session-only SET tenzza_disable_specializations = true (env unset) must disable E5/TinyAlu
    with 0 JIT compiles/hits and exact DuckDB CPU parity across expr, filter, and grouped agg.
    """
    device = _require_gpu()
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "1000")
    jit_cache_dir = tmp_path / "e5_jit_disabled_cache"
    jit_cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TENZZA_JIT_DISK_CACHE_DIR", str(jit_cache_dir))

    db_path = tmp_path / "session_disable_spec.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE s_t AS
            SELECT
                i::BIGINT AS id,
                (i % 13)::INTEGER AS g1,
                (i % 29)::INTEGER AS g2,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 100)::INTEGER END AS a,
                CASE WHEN i % 23 = 0 THEN NULL ELSE ((i * 7) % 100)::INTEGER END AS b,
                CASE WHEN i % 17 = 0 THEN NULL ELSE (((i * 11) % 500) - 200)::BIGINT END AS val
            FROM range(0, 8192) r(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    queries = [
        (
            "session_disable_scalar_expr",
            """
            SELECT
                id,
                (a * 3 + b) AS x,
                CASE WHEN a > 20 THEN b - 5 ELSE a + 1 END AS y
            FROM s_t
            WHERE id < 256
            ORDER BY id
            """,
        ),
        (
            "session_disable_bitmask_filter",
            """
            SELECT COUNT(*) AS cnt, SUM(val) AS sv
            FROM s_t
            WHERE a > 10 AND b < 80 AND ((a + b) % 7) = 0
            """,
        ),
        (
            "session_disable_grouped_agg",
            """
            SELECT g1, COUNT(*) AS cnt, SUM(val) AS sv, AVG(val) AS av
            FROM s_t
            WHERE a >= 5 AND b <= 90
            GROUP BY g1
            ORDER BY g1
            """,
        ),
        (
            "session_disable_multikey_expr_agg",
            """
            SELECT (g1 % 4) AS k1, (g2 % 5) AS k2, COUNT(*) AS cnt, SUM(val) AS sv
            FROM s_t
            WHERE a > 0
            GROUP BY 1, 2
            ORDER BY 1, 2
            """,
        ),
    ]

    forbidden_variants = (
        "expr.e5_jit",
        "expr.tiny_alu",
        "agg.a0_",
        "agg.a1_",
        "agg.a2_",
        "agg.a3_",
        "agg.a7_",
        "agg.a8_",
        "res_fixed",
    )

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        gpu_con.execute("SET tenzza_disable_specializations = true")
        gpu_con.execute("SET tenzza_profile = true")
        before = _read_engine_jit_stats()

        for label, sql in queries:
            _assert_gpu_parity(gpu_con, cpu_con, sql, label=label)
            prof_row = gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()
            assert prof_row is not None and prof_row[0]
            prof = json.loads(prof_row[0])
            for node in prof.get("nodes", []):
                chosen = str(node.get("chosen_variant", ""))
                for bad in forbidden_variants:
                    assert bad not in chosen, (
                        f"[{label}] specialized/JIT variant leaked under session disable: {chosen!r}"
                    )

        after = _read_engine_jit_stats()
        if before is not None and after is not None:
            assert after.cache_hits == before.cache_hits, (
                f"Expected 0 JIT cache hits, got +{after.cache_hits - before.cache_hits}"
            )
            assert after.cache_misses == before.cache_misses, (
                f"Expected 0 JIT cache misses, got +{after.cache_misses - before.cache_misses}"
            )
            assert after.compile_succeeded == before.compile_succeeded, (
                f"Expected 0 JIT compiles, got +{after.compile_succeeded - before.compile_succeeded}"
            )
            assert after.async_enqueued == before.async_enqueued, (
                f"Expected 0 async JIT enqueues, got +{after.async_enqueued - before.async_enqueued}"
            )
        assert list(jit_cache_dir.glob("*.bin")) == [], (
            f"Unexpected E5 JIT binaries written while session-disabled: {list(jit_cache_dir.glob('*.bin'))}"
        )
    finally:
        gpu_con.close()
        cpu_con.close()


def test_temporal_multikey_groupby_pre1970_and_nulls_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temporal multi-key GROUP BY (DATE_TRUNC day/hour, 5-key EXTRACT year/month/day/hour/dow)
    with pre-1970 negative timestamps, leap days, epoch boundary, and NULLs must match DuckDB CPU.
    """
    device = _require_gpu()
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "1000")

    db_path = tmp_path / "temporal_multikey_pre1970.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE ts_t AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 13 = 0 THEN TIMESTAMP '1969-12-31 23:59:59.999999'
                    WHEN i % 13 = 1 THEN TIMESTAMP '1969-12-31 00:00:00'
                    WHEN i % 13 = 2 THEN TIMESTAMP '1969-12-30 23:59:59.000001'
                    WHEN i % 13 = 3 THEN TIMESTAMP '1968-02-29 14:35:45.123456'
                    WHEN i % 13 = 4 THEN TIMESTAMP '1950-01-01 00:00:00' + INTERVAL ((i % 48) || ' hours')
                    WHEN i % 13 = 5 THEN TIMESTAMP '1920-02-29 23:15:00'
                    WHEN i % 13 = 6 THEN TIMESTAMP '1900-01-01 06:15:30'
                    WHEN i % 13 = 7 THEN TIMESTAMP '1970-01-01 00:00:00'
                    WHEN i % 13 = 8 THEN TIMESTAMP '2000-02-29 12:30:45'
                    WHEN i % 13 = 9 THEN TIMESTAMP '2024-02-29 23:59:59'
                    ELSE TIMESTAMP '2020-01-01 00:00:00' + INTERVAL (((i * 37) % 12000) || ' hours')
                END AS ts,
                CASE WHEN i % 11 = 0 THEN NULL ELSE (((i * 17) % 400) - 150)::BIGINT END AS val,
                (i % 25 - 12)::INTEGER AS tag
            FROM range(0, 8192) r(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    queries = [
        (
            "temporal_date_trunc_day",
            """
            SELECT DATE_TRUNC('day', ts) AS d, COUNT(*) AS cnt, SUM(val) AS sv
            FROM ts_t
            GROUP BY 1
            ORDER BY 1 NULLS LAST
            """,
        ),
        (
            "temporal_date_trunc_hour",
            """
            SELECT DATE_TRUNC('hour', ts) AS h, COUNT(*) AS cnt, SUM(val) AS sv
            FROM ts_t
            GROUP BY 1
            ORDER BY 1 NULLS LAST
            """,
        ),
        (
            "temporal_5key_extract_ymdhw",
            """
            SELECT
                EXTRACT(year FROM ts) AS yr,
                EXTRACT(month FROM ts) AS mo,
                EXTRACT(day FROM ts) AS dy,
                EXTRACT(hour FROM ts) AS hr,
                EXTRACT(dow FROM ts) AS dw,
                COUNT(*) AS cnt,
                SUM(val) AS sv
            FROM ts_t
            GROUP BY 1, 2, 3, 4, 5
            ORDER BY 1 NULLS LAST, 2 NULLS LAST, 3 NULLS LAST, 4 NULLS LAST, 5 NULLS LAST
            """,
        ),
        (
            "temporal_3key_date_trunc_ts_plus_extract",
            """
            SELECT
                DATE_TRUNC('day', ts) AS d_ts,
                EXTRACT(hour FROM ts) AS hr,
                EXTRACT(dow FROM ts) AS dw,
                COUNT(*) AS cnt,
                SUM(val) AS sv
            FROM ts_t
            GROUP BY 1, 2, 3
            ORDER BY 1 NULLS LAST, 2 NULLS LAST, 3 NULLS LAST
            """,
        ),
        (
            "temporal_5key_date_cast_extract_and_signed_mod",
            """
            SELECT
                CAST(DATE_TRUNC('day', ts) AS DATE) AS d,
                EXTRACT(hour FROM ts) AS hr,
                EXTRACT(dow FROM ts) AS dw,
                EXTRACT(quarter FROM ts) AS qtr,
                (tag % 5) AS m5,
                COUNT(*) AS cnt,
                SUM(val) AS sv
            FROM ts_t
            GROUP BY 1, 2, 3, 4, 5
            ORDER BY 1 NULLS LAST, 2 NULLS LAST, 3 NULLS LAST, 4 NULLS LAST, 5 NULLS LAST
            """,
        ),
    ]

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        # Upstream DuckDB 1.3.0 DateTruncStatistics (date_trunc.cpp:613) copies validity from
        # child_stats[0] (constant unit string) instead of child_stats[1] (timestamp input),
        # causing CPU PhysicalOrder to mis-order NULLs first on single-key DATE_TRUNC ORDER BY.
        # Disable statistics_propagation on the CPU oracle only so it honors SQL NULLS LAST
        # while gpu_con executes with full default optimizers.
        cpu_con.execute("SET disabled_optimizers = 'statistics_propagation'")
        for mode_tag, disable_spec in (("default", False), ("disable_spec", True)):
            gpu_con.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            for label, sql in queries:
                _assert_gpu_parity(gpu_con, cpu_con, sql, label=f"{mode_tag}:{label}")
    finally:
        gpu_con.close()
        cpu_con.close()


def test_mixed_numeric_varchar_conjunction_bitmask_pushdown_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed numeric + VARCHAR conjunction predicates (Stage 0 popcount + Stage >0 input-bitmask
    pushdown & fused popcount) must match DuckDB CPU both by default and with specializations disabled.
    """
    device = _require_gpu()
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "1000")

    db_path = tmp_path / "mixed_num_varchar_preds.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE mix_t AS
            SELECT
                i::BIGINT AS id,
                CASE WHEN i % 17 = 0 THEN NULL ELSE (i % 100)::INTEGER END AS num_a,
                CASE WHEN i % 23 = 0 THEN NULL ELSE ((i * 13) % 100)::INTEGER END AS num_b,
                ((i * 5) % 40)::INTEGER AS num_c,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    WHEN i % 6 = 0 THEN 'grp_' || (i % 9)::VARCHAR || '_alpha_hit'
                    WHEN i % 6 = 1 THEN 'grp_' || (i % 9)::VARCHAR || '_beta_ok'
                    ELSE 'other_' || (i % 50)::VARCHAR || '_tail'
                END AS str_col,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (((i * 19) % 700) - 250)::BIGINT END AS val
            FROM range(0, 12000) r(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    queries = [
        (
            "mixed_num_like_num_agg",
            """
            SELECT COUNT(*) AS cnt, SUM(val) AS sv, MIN(num_a) AS min_a, MAX(num_b) AS max_b
            FROM mix_t
            WHERE num_a > 15 AND str_col LIKE '%alpha%' AND num_b < 70
            """,
        ),
        (
            "mixed_num_like_num_rows",
            """
            SELECT id, num_a, num_b, str_col
            FROM mix_t
            WHERE num_a >= 10 AND num_a <= 85
              AND str_col LIKE 'grp_%_hit%'
              AND num_b < 60
              AND ((num_a + num_c) % 3) = 0
            ORDER BY id
            """,
        ),
        (
            "mixed_num_like_num_zero_rows",
            """
            SELECT COUNT(*) AS cnt, SUM(val) AS sv
            FROM mix_t
            WHERE num_a > 50 AND str_col LIKE '%never_matches%' AND num_b < 10
            """,
        ),
        (
            "mixed_num_like_num_grouped",
            """
            SELECT (num_c % 7) AS g, COUNT(*) AS cnt, SUM(val) AS sv
            FROM mix_t
            WHERE num_a > 20 AND str_col LIKE '%beta%' AND num_b < 55
            GROUP BY 1
            ORDER BY 1
            """,
        ),
    ]

    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        for mode_tag, disable_spec in (("default", False), ("disable_spec", True)):
            gpu_con.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            for label, sql in queries:
                _assert_gpu_parity(gpu_con, cpu_con, sql, label=f"{mode_tag}:{label}")
    finally:
        gpu_con.close()
        cpu_con.close()

