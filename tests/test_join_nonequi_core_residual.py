# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Universal Scalar Non-Equi Join Folding into `join_core_eval`.

Covers:
  1. INNER, LEFT, RIGHT, FULL, SEMI, and ANTI joins with 1 and 2 equi keys (`dual_fixed`)
     plus 1 and 2 scalar non-equi conditions (`<`, `<=`, `>`, `>=`, `!=`, `IS DISTINCT FROM`),
     both standalone and combined with an existing `join_predicate` (`OR`/`AND`/arithmetic).
  2. Data types: INTEGER, BIGINT, DECIMAL(12,2), DATE, and DOUBLE (including NULLs,
     duplicate keys, `-0.0` vs `+0.0`, `NaN`, `-Inf`, `+Inf`).
  3. Build/probe side swapping: small-left vs small-right INNER joins with asymmetric
     inequalities (`<`, `<=`, `>`, `>=`) verifying exact operand direction preservation.
  4. High-cardinality 150K x 50K Q72-style 2-equi-key + scalar non-equi joins exercising
     `join.j3_radix_partitioned` + `dual_fixed` + inline residual (both auto and forced J3),
     plus explicit `TENZZA_FORCE_VARIANT=join.j6_skew_coop` override preservation and clean
     fallback on VARCHAR non-equi and MARK joins.
  5. Exact DuckDB 1.3.0 parity, `selected_engine == "tenzza"`, `cpu_fallback_executions == 0`,
     `0` evictions, and core-variant routing (never leaking `join.j6_skew_coop` or
     `join.j4_semi_bloom` on eligible scalar non-equi joins) under BOTH DS=0 and DS=1.
"""

from __future__ import annotations

from decimal import Decimal
import json
import math
from pathlib import Path
import shutil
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

CORE_JOIN_VARIANTS = {
    "join.j1_smem_broadcast",
    "join.j2_chained_probe",
    "join.j3_radix_partitioned",
}
TIER1_CORE_JOIN_VARIANTS = {
    "join.j2_chained_probe",
    "join.j3_radix_partitioned",
}


def _require_gpu() -> str:
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("Scalar non-equi core-residual join tests require a GPU")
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


def _extract_join_variants(gpu_con: Any) -> list[str]:
    raw = gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    prof = json.loads(raw)
    return [
        str(n.get("chosen_variant", ""))
        for n in prof.get("nodes", [])
        if str(n.get("chosen_variant", "")).startswith("join.")
    ]


def _assert_gpu_query(
    gpu_con: Any,
    cpu_con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    label: str,
    disable_spec: bool,
    expect_core_join: bool = True,
    expect_variant: str | None = None,
    allow_empty_sip_shortcircuit: bool = False,
) -> list[str]:
    evict_before = int(tenzza.storage_stats(gpu_con).get("eviction_count", 0))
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
    evict_after = int(tenzza.storage_stats(gpu_con).get("eviction_count", 0))
    assert evict_after == evict_before, (
        f"[{label}] unexpected eviction delta: before={evict_before} after={evict_after}"
    )
    expected = cpu_con.execute(sql).fetchall()
    _assert_rows_parity(actual, expected, label=label)

    jvars = _extract_join_variants(gpu_con)
    # Runtime-measured SIP is Tier1Base-eligible, so empty-build INNER/ANTI joins take the
    # identical zero-row / unmatched-probe short-circuit in both DS=0 and DS=1.
    if not allow_empty_sip_shortcircuit:
        assert jvars, f"[{label}] expected at least one executed join variant in profile"
    if expect_core_join:
        allowed = TIER1_CORE_JOIN_VARIANTS if disable_spec else CORE_JOIN_VARIANTS
        for v in jvars:
            assert v != "join.j6_skew_coop", (
                f"[{label}] eligible scalar non-equi join regressed to join.j6_skew_coop: {jvars}"
            )
            assert v != "join.j4_semi_bloom", (
                f"[{label}] eligible scalar non-equi join leaked join.j4_semi_bloom: {jvars}"
            )
            assert v in allowed, (
                f"[{label}] expected core join variant in {sorted(allowed)}, got {jvars}"
            )
    if expect_variant is not None:
        assert expect_variant in jvars, (
            f"[{label}] expected forced/target variant {expect_variant!r} in {jvars}"
        )
    return jvars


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
    gpu_con.execute("SET tenzza_profile = true")
    return gpu_con, cpu_con


def _build_edge_case_db(db_path: Path) -> Path:
    """Seed multi-type join tables with duplicates, NULLs, float specials, and asymmetric sizes."""
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE lhs_main (
                id INT,
                k1 INT,
                k2 BIGINT,
                qty INT,
                bigv BIGINT,
                amt DECIMAL(12, 2),
                dt DATE,
                dbl DOUBLE,
                tag INT,
                txt VARCHAR
            );
            CREATE TABLE rhs_main (
                id INT,
                k1 INT,
                k2 BIGINT,
                qty INT,
                bigv BIGINT,
                amt DECIMAL(12, 2),
                dt DATE,
                dbl DOUBLE,
                tag INT,
                txt VARCHAR
            );
            """
        )
        # 240 left rows with duplicate keys, NULL keys, NULL payloads, and float edge values
        # (-0.0, +0.0, NaN, -Inf, +Inf).
        con.execute(
            """
            INSERT INTO lhs_main
            SELECT
                i AS id,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 17) END AS k1,
                CASE WHEN i % 23 = 0 THEN NULL ELSE CAST((i % 7) * 10000000000 AS BIGINT) END AS k2,
                CASE WHEN i % 11 = 0 THEN NULL ELSE (i * 7) % 40 - 10 END AS qty,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i * 13) % 50) - 20 AS BIGINT) * 1000000000 END AS bigv,
                CASE WHEN i % 17 = 0 THEN NULL ELSE CAST(((i * 37) % 5000 - 1500) / 100.0 AS DECIMAL(12, 2)) END AS amt,
                CASE WHEN i % 15 = 0 THEN NULL ELSE DATE '2022-01-01' + CAST((i * 5) % 60 AS INT) END AS dt,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    WHEN i % 29 = 1 THEN CAST('NaN' AS DOUBLE)
                    WHEN i % 29 = 2 THEN -0.0
                    WHEN i % 29 = 3 THEN 0.0
                    WHEN i % 29 = 4 THEN CAST('-Infinity' AS DOUBLE)
                    WHEN i % 29 = 5 THEN CAST('Infinity' AS DOUBLE)
                    ELSE CAST(((i * 11) % 31) - 15 AS DOUBLE) * 0.5
                END AS dbl,
                (i % 5) AS tag,
                CASE WHEN i % 9 = 0 THEN NULL ELSE 'l_' || LPAD(CAST(i % 12 AS VARCHAR), 2, '0') END AS txt
            FROM range(240) t(i);
            """
        )
        # 180 right rows with overlapping & non-overlapping keys, duplicates, NULLs, float specials.
        con.execute(
            """
            INSERT INTO rhs_main
            SELECT
                j AS id,
                CASE WHEN j % 17 = 0 THEN NULL ELSE (j % 19) END AS k1,
                CASE WHEN j % 21 = 0 THEN NULL ELSE CAST((j % 7) * 10000000000 AS BIGINT) END AS k2,
                CASE WHEN j % 13 = 0 THEN NULL ELSE (j * 5) % 40 - 10 END AS qty,
                CASE WHEN j % 11 = 0 THEN NULL ELSE CAST(((j * 17) % 50) - 20 AS BIGINT) * 1000000000 END AS bigv,
                CASE WHEN j % 19 = 0 THEN NULL ELSE CAST(((j * 29) % 5000 - 1500) / 100.0 AS DECIMAL(12, 2)) END AS amt,
                CASE WHEN j % 14 = 0 THEN NULL ELSE DATE '2022-01-01' + CAST((j * 7) % 60 AS INT) END AS dt,
                CASE
                    WHEN j % 23 = 0 THEN NULL
                    WHEN j % 23 = 1 THEN CAST('NaN' AS DOUBLE)
                    WHEN j % 23 = 2 THEN -0.0
                    WHEN j % 23 = 3 THEN 0.0
                    WHEN j % 23 = 4 THEN CAST('-Infinity' AS DOUBLE)
                    WHEN j % 23 = 5 THEN CAST('Infinity' AS DOUBLE)
                    ELSE CAST(((j * 7) % 31) - 15 AS DOUBLE) * 0.5
                END AS dbl,
                (j % 5) AS tag,
                CASE WHEN j % 8 = 0 THEN NULL ELSE 'l_' || LPAD(CAST(j % 12 AS VARCHAR), 2, '0') END AS txt
            FROM range(180) t(j);
            """
        )
        # Asymmetric side-swap tables: small_side (200 rows) vs large_side (8,000 rows).
        con.execute(
            """
            CREATE TABLE small_side AS
            SELECT
                i AS id,
                (i % 40) AS k1,
                (i % 10) AS k2,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (i * 3) % 100 END AS qty,
                CAST(((i * 19) % 2000) / 100.0 AS DECIMAL(12, 2)) AS amt
            FROM range(200) t(i);

            CREATE TABLE large_side AS
            SELECT
                j AS id,
                (j % 45) AS k1,
                (j % 10) AS k2,
                CASE WHEN j % 17 = 0 THEN NULL ELSE (j * 7) % 100 END AS qty,
                CAST(((j * 23) % 2000) / 100.0 AS DECIMAL(12, 2)) AS amt
            FROM range(8000) t(j);
            """
        )
    finally:
        con.close()
    return db_path


def _edge_case_queries() -> list[tuple[str, str, bool]]:
    """Return `(label, sql, expect_core_join)` covering all join kinds, ops, types & fallbacks."""
    return [
        # --- 1 equi key + 1 non-equi across all 5 comparison ops & join kinds ---
        (
            "inner_1eq_lt_int",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.qty < r.qty ORDER BY l.id, r.id",
            True,
        ),
        (
            "left_1eq_le_bigint",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.bigv <= r.bigv ORDER BY l.id, r.id NULLS LAST",
            True,
        ),
        (
            "right_1eq_gt_decimal",
            "SELECT l.id, r.id FROM lhs_main l RIGHT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.amt > r.amt ORDER BY r.id, l.id NULLS LAST",
            True,
        ),
        (
            "full_1eq_ge_date",
            "SELECT l.id, r.id FROM lhs_main l FULL OUTER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.dt >= r.dt ORDER BY l.id NULLS LAST, r.id NULLS LAST",
            True,
        ),
        (
            "semi_1eq_neq_int",
            "SELECT l.id FROM lhs_main l "
            "WHERE EXISTS (SELECT 1 FROM rhs_main r WHERE l.k1 = r.k1 AND l.qty <> r.qty) "
            "ORDER BY l.id",
            True,
        ),
        (
            "anti_1eq_lt_date",
            "SELECT l.id FROM lhs_main l "
            "WHERE NOT EXISTS (SELECT 1 FROM rhs_main r WHERE l.k1 = r.k1 AND l.dt < r.dt) "
            "ORDER BY l.id",
            True,
        ),
        # --- 2 equi keys (`dual_fixed`) + 1 and 2 non-equi conditions ---
        (
            "inner_2eq_1nonequi_q72_shape",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty < r.qty ORDER BY l.id, r.id",
            True,
        ),
        (
            "left_2eq_2nonequi_dec_date",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.amt <= r.amt AND l.dt > r.dt "
            "ORDER BY l.id, r.id NULLS LAST",
            True,
        ),
        (
            "right_2eq_2nonequi_int_neq",
            "SELECT l.id, r.id FROM lhs_main l RIGHT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty >= r.qty AND l.bigv <> r.bigv "
            "ORDER BY r.id, l.id NULLS LAST",
            True,
        ),
        (
            "semi_2eq_2nonequi_dec_int",
            "SELECT l.id FROM lhs_main l "
            "WHERE EXISTS (SELECT 1 FROM rhs_main r "
            "WHERE l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty < r.qty AND l.amt >= r.amt) "
            "ORDER BY l.id",
            True,
        ),
        (
            "anti_2eq_2nonequi_dec_int",
            "SELECT l.id FROM lhs_main l "
            "WHERE NOT EXISTS (SELECT 1 FROM rhs_main r "
            "WHERE l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty <= r.qty AND l.amt > r.amt) "
            "ORDER BY l.id",
            True,
        ),
        # --- DOUBLE special values (NaN, -0.0, +0.0, -Inf, +Inf, NULL) & IS DISTINCT FROM ---
        (
            "inner_2eq_double_lt_specials",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.dbl < r.dbl ORDER BY l.id, r.id",
            True,
        ),
        (
            "left_1eq_double_le_specials",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.dbl <= r.dbl ORDER BY l.id, r.id NULLS LAST",
            True,
        ),
        (
            "inner_1eq_double_is_distinct_from",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.dbl IS DISTINCT FROM r.dbl ORDER BY l.id, r.id",
            True,
        ),
        (
            "left_ndf_equi_and_lt_int",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON l.k1 IS NOT DISTINCT FROM r.k1 AND l.qty < r.qty "
            "ORDER BY l.id, r.id NULLS LAST",
            True,
        ),
        # (a) Non-equi BEFORE an IS NOT DISTINCT FROM equi key (verifies ndf_mask bit compaction)
        (
            "inner_nonequi_before_ndf_equi",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.qty < r.qty AND l.k1 IS NOT DISTINCT FROM r.k1 "
            "ORDER BY l.id, r.id",
            True,
        ),
        (
            "left_nonequi_before_ndf_equi",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON l.qty < r.qty AND l.k1 IS NOT DISTINCT FROM r.k1 "
            "ORDER BY l.id, r.id NULLS LAST",
            True,
        ),
        # (b) 0-row build & 0-row probe (`RunEmptyCoreJoin` with folded scalar non-equi residual)
        (
            "empty_build_inner_nonequi",
            "SELECT l.id, r.id FROM lhs_main l "
            "INNER JOIN (SELECT * FROM rhs_main WHERE id < 0) r "
            "ON l.k1 = r.k1 AND l.qty < r.qty ORDER BY l.id, r.id",
            True,
        ),
        (
            "empty_build_left_nonequi",
            "SELECT l.id, r.id FROM lhs_main l "
            "LEFT JOIN (SELECT * FROM rhs_main WHERE id < 0) r "
            "ON l.k1 = r.k1 AND l.qty < r.qty ORDER BY l.id, r.id NULLS LAST",
            True,
        ),
        (
            "empty_probe_left_nonequi",
            "SELECT l.id, r.id FROM (SELECT * FROM lhs_main WHERE id < 0) l "
            "LEFT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.qty < r.qty ORDER BY l.id, r.id NULLS LAST",
            True,
        ),
        (
            "empty_probe_full_nonequi",
            "SELECT l.id, r.id FROM (SELECT * FROM lhs_main WHERE id < 0) l "
            "FULL OUTER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.qty < r.qty ORDER BY l.id NULLS LAST, r.id NULLS LAST",
            True,
        ),
        (
            "empty_build_anti_nonequi",
            "SELECT l.id FROM lhs_main l "
            "ANTI JOIN (SELECT * FROM rhs_main WHERE id < 0) r "
            "ON l.k1 = r.k1 AND l.qty < r.qty ORDER BY l.id",
            True,
        ),
        # (c) Expression non-equi (`l.qty + 1 < r.qty * 2`)
        (
            "inner_2eq_expr_nonequi",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND (l.qty + 1) < (r.qty * 2) "
            "ORDER BY l.id, r.id",
            True,
        ),
        (
            "left_2eq_expr_nonequi",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND (l.qty + 1) < (r.qty * 2) "
            "ORDER BY l.id, r.id NULLS LAST",
            True,
        ),
        # (d) Foldable scalar non-equi + non-inlineable LIKE/OR residual predicate
        (
            "inner_nonequi_plus_postfilter_like_or",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty < r.qty "
            "AND (l.txt LIKE '%0_' OR r.txt LIKE '%1_') ORDER BY l.id, r.id",
            True,
        ),
        (
            "semi_nonequi_plus_postfilter_like_or",
            "SELECT l.id FROM lhs_main l "
            "WHERE EXISTS (SELECT 1 FROM rhs_main r "
            "WHERE l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty < r.qty "
            "AND (l.txt LIKE '%0_' OR r.txt LIKE '%1_')) ORDER BY l.id",
            True,
        ),
        (
            "anti_nonequi_plus_postfilter_like_or",
            "SELECT l.id FROM lhs_main l "
            "WHERE NOT EXISTS (SELECT 1 FROM rhs_main r "
            "WHERE l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty < r.qty "
            "AND (l.txt LIKE '%0_' OR r.txt LIKE '%1_')) ORDER BY l.id",
            True,
        ),
        # Note: DuckDB 1.3.0 binds LEFT JOIN with arbitrary (LIKE/OR) ON conjuncts as
        # LOGICAL_ANY_JOIN (`plan_joinref.cpp:191-243`, executing via J5_RANGE_NLJ or
        # disjunctive rewrite) rather than LOGICAL_COMPARISON_JOIN; keep parity coverage.
        (
            "left_nonequi_plus_postfilter_like_or",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty < r.qty "
            "AND (l.txt LIKE '%0_' OR r.txt LIKE '%1_') ORDER BY l.id, r.id NULLS LAST",
            False,
        ),
        (
            "left_disjunctive_equi_nonequi_plus_like",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON ((l.k1 = r.k1 AND l.k2 = r.k2) OR (l.k1 = r.k1 AND l.tag = r.tag)) "
            "AND l.qty < r.qty AND l.txt LIKE (r.txt || '%') "
            "ORDER BY l.id, r.id NULLS LAST",
            False,
        ),
        # --- Combined non-equi conditions + existing `join_predicate` (OR / AND / arithmetic) ---
        (
            "inner_2eq_nonequi_plus_or_arith_pred",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty < r.qty "
            "AND ((l.qty + r.qty) > 10 OR l.tag = r.tag) "
            "ORDER BY l.id, r.id",
            True,
        ),
        (
            "left_2eq_2nonequi_plus_or_pred",
            "SELECT l.id, r.id FROM lhs_main l LEFT JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.k2 = r.k2 AND l.amt <= r.amt AND l.dt >= r.dt "
            "AND ((l.bigv - r.bigv) <> 0 OR l.tag = 0) "
            "ORDER BY l.id, r.id NULLS LAST",
            False,
        ),
        (
            "semi_2eq_nonequi_plus_or_pred",
            "SELECT l.id FROM lhs_main l "
            "WHERE EXISTS (SELECT 1 FROM rhs_main r "
            "WHERE l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty < r.qty "
            "AND ((l.qty * 2) < r.qty OR l.tag = r.tag)) "
            "ORDER BY l.id",
            True,
        ),
        (
            "anti_2eq_nonequi_plus_or_pred",
            "SELECT l.id FROM lhs_main l "
            "WHERE NOT EXISTS (SELECT 1 FROM rhs_main r "
            "WHERE l.k1 = r.k1 AND l.k2 = r.k2 AND l.qty > r.qty "
            "AND (l.amt < r.amt OR l.tag = r.tag)) "
            "ORDER BY l.id",
            True,
        ),
        # --- Swapped build sides (small-left vs small-right) with asymmetric < / > ---
        (
            "swap_small_left_inner_lt",
            "SELECT COUNT(*), SUM(s.qty), SUM(l.qty), SUM(s.amt) "
            "FROM small_side s INNER JOIN large_side l "
            "ON s.k1 = l.k1 AND s.k2 = l.k2 AND s.qty < l.qty AND s.amt <= l.amt",
            True,
        ),
        (
            "swap_small_right_inner_lt",
            "SELECT COUNT(*), SUM(l.qty), SUM(s.qty), SUM(l.amt) "
            "FROM large_side l INNER JOIN small_side s "
            "ON l.k1 = s.k1 AND l.k2 = s.k2 AND l.qty < s.qty AND l.amt <= s.amt",
            True,
        ),
        (
            "swap_small_left_inner_gt_plus_or",
            "SELECT COUNT(*), SUM(s.id + l.id) "
            "FROM small_side s INNER JOIN large_side l "
            "ON s.k1 = l.k1 AND s.k2 = l.k2 AND s.qty > l.qty "
            "AND ((s.qty - l.qty) > 5 OR s.amt >= l.amt)",
            True,
        ),
        (
            "swap_small_right_inner_gt_plus_or",
            "SELECT COUNT(*), SUM(l.id + s.id) "
            "FROM large_side l INNER JOIN small_side s "
            "ON l.k1 = s.k1 AND l.k2 = s.k2 AND l.qty > s.qty "
            "AND ((l.qty - s.qty) > 5 OR l.amt >= s.amt)",
            True,
        ),
        # --- Clean fallback sanity: VARCHAR non-equi & MARK join remain exact on spec path ---
        (
            "fallback_varchar_nonequi",
            "SELECT l.id, r.id FROM lhs_main l INNER JOIN rhs_main r "
            "ON l.k1 = r.k1 AND l.txt < r.txt ORDER BY l.id, r.id",
            False,
        ),
        (
            "fallback_mark_nonequi_in",
            "SELECT l.id, (l.k1 IN (SELECT r.k1 FROM rhs_main r WHERE l.qty < r.qty)) AS hit "
            "FROM lhs_main l WHERE l.id < 40 ORDER BY l.id",
            False,
        ),
    ]


def _build_high_card_db(db_path: Path) -> Path:
    """Build 150K x 50K Q72-style 2-equi-key + scalar non-equi tables for J3 + dual_fixed."""
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE inv_like AS
            SELECT
                i AS inv_id,
                CASE WHEN i % 101 = 0 THEN NULL ELSE CAST((i % 25000) AS INT) END AS item_sk,
                CAST((i % 10) AS INT) AS date_sk,
                CASE WHEN i % 37 = 0 THEN NULL ELSE CAST((i * 17) % 120 AS INT) END AS qty_on_hand,
                CAST(((i * 13) % 5000) / 100.0 AS DECIMAL(12, 2)) AS unit_cost,
                DATE '2023-01-01' + CAST((i % 365) AS INT) AS snap_dt
            FROM range(150000) t(i);

            CREATE TABLE cs_like AS
            SELECT
                j AS cs_id,
                CASE WHEN j % 97 = 0 THEN NULL ELSE CAST((j % 25000) AS INT) END AS item_sk,
                CAST((j % 10) AS INT) AS date_sk,
                CASE WHEN j % 41 = 0 THEN NULL ELSE CAST((j * 29) % 120 AS INT) END AS cs_qty,
                CAST(((j * 19) % 5000) / 100.0 AS DECIMAL(12, 2)) AS sales_price,
                DATE '2023-01-01' + CAST((j % 365) AS INT) AS order_dt
            FROM range(50000) t(j);
            """
        )
    finally:
        con.close()
    return db_path


def _high_card_queries() -> list[tuple[str, str]]:
    """Q72-style 150K x 50K 2-equi-key + scalar non-equi joins across join kinds & directions."""
    return [
        (
            "hc_inner_q72_inv_lt_cs",
            "SELECT COUNT(*), SUM(i.qty_on_hand), SUM(c.cs_qty), SUM(c.sales_price) "
            "FROM inv_like i INNER JOIN cs_like c "
            "ON i.item_sk = c.item_sk AND i.date_sk = c.date_sk AND i.qty_on_hand < c.cs_qty",
        ),
        (
            "hc_inner_swapped_cs_gt_inv",
            "SELECT COUNT(*), SUM(c.cs_qty), SUM(i.qty_on_hand), SUM(i.unit_cost) "
            "FROM cs_like c INNER JOIN inv_like i "
            "ON c.item_sk = i.item_sk AND c.date_sk = i.date_sk AND c.cs_qty > i.qty_on_hand",
        ),
        (
            "hc_left_q72_inv_lt_cs",
            "SELECT COUNT(*), COUNT(c.cs_id), SUM(COALESCE(c.cs_qty, 0)) "
            "FROM inv_like i LEFT JOIN cs_like c "
            "ON i.item_sk = c.item_sk AND i.date_sk = c.date_sk AND i.qty_on_hand < c.cs_qty",
        ),
        (
            "hc_right_q72_2nonequi",
            "SELECT COUNT(*), COUNT(i.inv_id), SUM(COALESCE(i.qty_on_hand, 0)) "
            "FROM inv_like i RIGHT JOIN cs_like c "
            "ON i.item_sk = c.item_sk AND i.date_sk = c.date_sk "
            "AND i.qty_on_hand <= c.cs_qty AND i.unit_cost < c.sales_price",
        ),
        (
            "hc_semi_2nonequi_plus_pred",
            "SELECT COUNT(*), SUM(c.cs_qty) FROM cs_like c "
            "WHERE EXISTS (SELECT 1 FROM inv_like i "
            "WHERE i.item_sk = c.item_sk AND i.date_sk = c.date_sk "
            "AND i.qty_on_hand < c.cs_qty AND i.snap_dt <= c.order_dt "
            "AND ((i.qty_on_hand + c.cs_qty) > 30 OR i.unit_cost < c.sales_price))",
        ),
        (
            "hc_anti_2nonequi",
            "SELECT COUNT(*), SUM(c.cs_qty) FROM cs_like c "
            "WHERE NOT EXISTS (SELECT 1 FROM inv_like i "
            "WHERE i.item_sk = c.item_sk AND i.date_sk = c.date_sk "
            "AND i.qty_on_hand < c.cs_qty AND i.unit_cost <= c.sales_price)",
        ),
    ]


def test_scalar_nonequi_core_join_kinds_and_types_ds0_ds1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact parity, core-variant routing (no J6), 0 fallbacks, and 0 evictions in DS=0 & DS=1."""
    dev = _require_gpu()
    db_path = _build_edge_case_db(tmp_path / "nonequi_edge.duckdb")
    gpu_con, cpu_con = _open_isolated_pair(db_path, dev)
    try:
        edge_qs = _edge_case_queries()
        edge_by_label = {lbl: sql for lbl, sql, _ in edge_qs}
        sip_empty_shortcircuit_labels = {
            "empty_build_inner_nonequi",
            "empty_build_anti_nonequi",
        }
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        for mode_tag, disable_spec in (("ds0", False), ("ds1", True)):
            gpu_con.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            for label, sql, expect_core in edge_qs:
                _assert_gpu_query(
                    gpu_con,
                    cpu_con,
                    sql,
                    label=f"{mode_tag}:{label}",
                    disable_spec=disable_spec,
                    expect_core_join=expect_core,
                    allow_empty_sip_shortcircuit=(label in sip_empty_shortcircuit_labels),
                )
            # Positive plan-time cap check: forced core J2 succeeds on scalar-foldable non-equi,
            # and bypasses Tier-2 SIP build-first short-circuit so RunEmptyCoreJoin runs in DS=0 & DS=1.
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", "join.j2_chained_probe")
            try:
                for force_lbl in (
                    "inner_2eq_1nonequi_q72_shape",
                    "empty_build_inner_nonequi",
                    "empty_build_anti_nonequi",
                ):
                    _assert_gpu_query(
                        gpu_con,
                        cpu_con,
                        edge_by_label[force_lbl],
                        label=f"{mode_tag}:force_j2:{force_lbl}",
                        disable_spec=disable_spec,
                        expect_core_join=True,
                        expect_variant="join.j2_chained_probe",
                    )
            finally:
                monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
            # Negative check: non-foldable VARCHAR non-equi & MARK/0-equi MUST still reject forced J3.
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", "join.j3_radix_partitioned")
            try:
                for bad_lbl in ("fallback_varchar_nonequi", "fallback_mark_nonequi_in"):
                    with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
                        gpu_con.execute(edge_by_label[bad_lbl]).fetchall()
            finally:
                monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    finally:
        gpu_con.close()
        cpu_con.close()


def test_scalar_nonequi_high_card_j3_dual_fixed_ds0_ds1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 150K x 50K 2-equi-key + scalar non-equi runs via core / J3 + dual_fixed in DS=0 & DS=1."""
    dev = _require_gpu()
    db_path = _build_high_card_db(tmp_path / "nonequi_hc.duckdb")
    gpu_con, cpu_con = _open_isolated_pair(db_path, dev)
    try:
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        for mode_tag, disable_spec in (("ds0", False), ("ds1", True)):
            gpu_con.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            # 1. Auto dispatch: must use core join (J1/J2/J3), never J6_SKEW_COOP.
            for label, sql in _high_card_queries():
                _assert_gpu_query(
                    gpu_con,
                    cpu_con,
                    sql,
                    label=f"{mode_tag}:auto:{label}",
                    disable_spec=disable_spec,
                    expect_core_join=True,
                )

            # 2. Deterministic J3 + dual_fixed + inline residual verification (regardless of GPU L2 size).
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", "join.j3_radix_partitioned")
            try:
                for label, sql in _high_card_queries():
                    _assert_gpu_query(
                        gpu_con,
                        cpu_con,
                        sql,
                        label=f"{mode_tag}:j3:{label}",
                        disable_spec=disable_spec,
                        expect_core_join=True,
                        expect_variant="join.j3_radix_partitioned",
                    )
            finally:
                monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

            # 3. Explicit forced spec variant (join.j6_skew_coop) remains honored cleanly.
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", "join.j6_skew_coop")
            try:
                label, sql = _high_card_queries()[0]
                _assert_gpu_query(
                    gpu_con,
                    cpu_con,
                    sql,
                    label=f"{mode_tag}:force_j6:{label}",
                    disable_spec=disable_spec,
                    expect_core_join=False,
                    expect_variant="join.j6_skew_coop",
                )
            finally:
                monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    finally:
        gpu_con.close()
        cpu_con.close()
