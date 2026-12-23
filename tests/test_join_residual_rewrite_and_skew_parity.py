# SPDX-License-Identifier: Apache-2.0
"""End-to-end GPU vs DuckDB CPU parity tests for:
  1. Algebraic Extremal / Distinct-2 Rewrite & Build-Tuple Dedup for Residual
     SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI / MARK Joins:
     - Skewed keys across INT32, BIGINT, DOUBLE (incl. -0.0/+0.0/NaN/-inf/+inf),
       DECIMAL(12,2), DECIMAL(30,4), DATE, TIMESTAMP, and VARCHAR
     - Comparison operators <, <=, >, >=, <> on all-NULL, mixed-NULL, and empty builds
     - Exact 3-valued MARK semantics (TRUE / FALSE / NULL), filtered probes, and
       general multi-term build-tuple deduplication
  2. O(P + B) Disjunctive OR Equi-Join Decomposition:
     - 2-way & 3-way OR equi-joins and conjunctive branches across INNER, LEFT, RIGHT,
       SEMI, ANTI, and MARK joins (including VARCHAR keys and NULL-branch matches)
     - Strict duplicate-free verification when multiple OR branches match simultaneously
  3. L2-Partitioned Dedup HashSet for SEMI / ANTI Aggs & DELIM_JOIN (IS NOT DISTINCT FROM):
     - Ungrouped COUNT(*) and GROUP BY aggs over medium (>= 4,096) & high-NDV (> 160K)
       SEMI / ANTI builds across INT32, BIGINT, VARCHAR, and 2-key joins
     - Correlated DELIM_JOIN (IS NOT DISTINCT FROM) with NULL==NULL matching on 1-key
       scalar/VARCHAR and 2-key narrow/wide keys
  4. Multi-Key Tie-Breakers in Ordered DISTINCT ON:
     - Case A (single-pass 64-bit packed U64): INT32+INT32, DATE+UINTEGER, nullable
       INT32+SMALLINT, nullable BOOLEAN+INT32 across ASC/DESC x NULLS FIRST/LAST
     - Case B (2-step tie-break): TIMESTAMP+BIGINT (both unique early-exit & heavy ties),
       BIGINT+BIGINT, DOUBLE (NaN/-0.0/+0.0)+BIGINT, FLOAT+INT32, VARCHAR+VARCHAR,
       DECIMAL(30,4)+INT32, nullable INT32+INT32, filtered StoreScan & join child
  5. Exact parity under BOTH default mode and `SET tenzza_disable_specializations = true`.
"""

from __future__ import annotations

from decimal import Decimal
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


def _require_gpu() -> str:
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("Join residual rewrite / skew / DISTINCT ON parity tests require a GPU")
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


def _run_both_modes(
    db_path: Path,
    device: str,
    queries: list[tuple[str, str]],
) -> None:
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


# =============================================================================
# 1. Residual SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI / MARK Extremal & Dedup
# =============================================================================


def _build_residual_skew_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # Skewed build table: 40,000 rows collapsed onto ~25 hot keys (~1,600 dupes/key):
        # - k = 0: ALL residual value columns are NULL (all-NULL group)
        # - k in 1..5: mixed NULL and non-NULL residual values (tests 3-valued MARK UNKNOWN)
        # - k in 6..10: single unique value per key (tests `<>` where min == max!)
        # - k in 11..24: wide range of values (tests `<, <=, >, >=, <>` with heavy dupes)
        # - k = NULL: NULL equi-join keys
        # - k in 25..29: present only in probe (unmatched keys)
        con.execute(
            """
            CREATE TABLE skew_build AS
            SELECT
                i::BIGINT AS bid,
                CASE WHEN i % 100 = 99 THEN NULL ELSE (i % 25)::INTEGER END AS k,
                CASE
                    WHEN (i % 25) = 0 THEN NULL
                    WHEN (i % 25) BETWEEN 1 AND 5 AND (i % 7 = 0) THEN NULL
                    WHEN (i % 25) BETWEEN 6 AND 10 THEN ((i % 25) * 100)::INTEGER
                    ELSE (((i * 37) % 1000) - 500)::INTEGER
                END AS v_i32,
                CASE
                    WHEN (i % 25) = 0 THEN NULL
                    WHEN (i % 25) BETWEEN 1 AND 5 AND (i % 5 = 0) THEN NULL
                    WHEN (i % 25) BETWEEN 6 AND 10 THEN ((i % 25) * 1000)::BIGINT
                    ELSE ((((i * 97) % 2000) - 1000)::BIGINT * 100000)
                END AS v_i64,
                CASE
                    WHEN (i % 25) = 0 THEN NULL
                    WHEN (i % 25) = 1 AND (i % 11 = 0) THEN NULL
                    WHEN (i % 25) = 11 AND i < 100 THEN CAST('NaN' AS DOUBLE)
                    WHEN (i % 25) = 12 AND i < 100 THEN CAST('-inf' AS DOUBLE)
                    WHEN (i % 25) = 13 AND i < 100 THEN CAST('inf' AS DOUBLE)
                    WHEN (i % 25) = 14 AND (i % 2 = 0) THEN -0.0::DOUBLE
                    WHEN (i % 25) = 14 THEN 0.0::DOUBLE
                    ELSE (((i * 19) % 400) - 200)::DOUBLE / 4.0
                END AS v_f64,
                CASE
                    WHEN (i % 25) = 0 THEN NULL
                    WHEN (i % 25) BETWEEN 1 AND 5 AND (i % 9 = 0) THEN NULL
                    ELSE CAST((((i * 23) % 5000) - 2500) AS DECIMAL(12, 2)) / 100
                END::DECIMAL(12, 2) AS v_dec64,
                CASE
                    WHEN (i % 25) = 0 THEN NULL
                    WHEN (i % 25) BETWEEN 1 AND 5 AND (i % 9 = 0) THEN NULL
                    ELSE (CAST((((i * 29) % 4000) - 2000) AS DECIMAL(30, 4)) * 1000000)
                END::DECIMAL(30, 4) AS v_dec128,
                CASE
                    WHEN (i % 25) = 0 THEN NULL
                    WHEN (i % 25) BETWEEN 1 AND 5 AND (i % 8 = 0) THEN NULL
                    WHEN (i % 25) BETWEEN 6 AND 10 THEN DATE '2022-01-01' + INTERVAL (i % 25) DAY
                    ELSE DATE '2020-01-01' + INTERVAL ((i * 13) % 1200) DAY
                END::DATE AS v_date,
                CASE
                    WHEN (i % 25) = 0 THEN NULL
                    WHEN (i % 25) BETWEEN 1 AND 5 AND (i % 8 = 0) THEN NULL
                    ELSE TIMESTAMP '2021-01-01 00:00:00' + INTERVAL ((i * 53) % 86400) SECOND
                END AS v_ts,
                CASE
                    WHEN (i % 25) = 0 THEN NULL
                    WHEN (i % 25) BETWEEN 1 AND 5 AND (i % 6 = 0) THEN NULL
                    WHEN (i % 25) BETWEEN 6 AND 10 THEN 'const_' || LPAD((i % 25)::VARCHAR, 2, '0')
                    ELSE 'str_' || LPAD(((i * 41) % 200)::VARCHAR, 4, '0')
                END AS v_str
            FROM range(40000) r(i)
            """
        )
        con.execute(
            """
            CREATE TABLE skew_probe AS
            SELECT
                i::BIGINT AS pid,
                CASE WHEN i % 60 = 59 THEN NULL ELSE (i % 30)::INTEGER END AS k,
                (i % 7)::INTEGER AS grp,
                (i % 3 != 0)::INTEGER AS flag,
                CASE
                    WHEN i % 40 = 0 THEN NULL
                    WHEN (i % 30) BETWEEN 6 AND 10 AND (i % 2 = 0) THEN ((i % 30) * 100)::INTEGER
                    ELSE (((i * 29) % 1200) - 600)::INTEGER
                END AS v_i32,
                CASE
                    WHEN i % 40 = 1 THEN NULL
                    WHEN (i % 30) BETWEEN 6 AND 10 AND (i % 2 = 0) THEN ((i % 30) * 1000)::BIGINT
                    ELSE ((((i * 71) % 2400) - 1200)::BIGINT * 100000)
                END AS v_i64,
                CASE
                    WHEN i % 40 = 2 THEN NULL
                    WHEN (i % 30) = 11 AND (i % 5 = 0) THEN CAST('NaN' AS DOUBLE)
                    WHEN (i % 30) = 12 AND (i % 5 = 0) THEN CAST('-inf' AS DOUBLE)
                    WHEN (i % 30) = 13 AND (i % 5 = 0) THEN CAST('inf' AS DOUBLE)
                    WHEN (i % 30) = 14 AND (i % 2 = 0) THEN 0.0::DOUBLE
                    ELSE (((i * 17) % 450) - 225)::DOUBLE / 4.0
                END AS v_f64,
                CASE
                    WHEN i % 40 = 3 THEN NULL
                    ELSE CAST((((i * 31) % 5500) - 2750) AS DECIMAL(12, 2)) / 100
                END::DECIMAL(12, 2) AS v_dec64,
                CASE
                    WHEN i % 40 = 3 THEN NULL
                    ELSE (CAST((((i * 31) % 4500) - 2250) AS DECIMAL(30, 4)) * 1000000)
                END::DECIMAL(30, 4) AS v_dec128,
                CASE
                    WHEN i % 40 = 4 THEN NULL
                    WHEN (i % 30) BETWEEN 6 AND 10 AND (i % 2 = 0) THEN DATE '2022-01-01' + INTERVAL (i % 30) DAY
                    ELSE DATE '2020-01-01' + INTERVAL ((i * 17) % 1300) DAY
                END::DATE AS v_date,
                CASE
                    WHEN i % 40 = 5 THEN NULL
                    ELSE TIMESTAMP '2021-01-01 00:00:00' + INTERVAL ((i * 37) % 90000) SECOND
                END AS v_ts,
                CASE
                    WHEN i % 40 = 6 THEN NULL
                    WHEN (i % 30) BETWEEN 6 AND 10 AND (i % 2 = 0) THEN 'const_' || LPAD((i % 30)::VARCHAR, 2, '0')
                    ELSE 'str_' || LPAD(((i * 31) % 240)::VARCHAR, 4, '0')
                END AS v_str
            FROM range(6000) r(i)
            """
        )
        con.execute("CREATE TABLE empty_build AS SELECT * FROM skew_build WHERE 1 = 0")
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def test_residual_semi_anti_mark_extremal_and_dedup_parity(tmp_path: Path) -> None:
    """Extremal/distinct-2 rewrite & build-tuple dedup across all ops, types, NULLs, and modes."""
    device = _require_gpu()
    db_path = _build_residual_skew_db(tmp_path / "residual_skew.duckdb")

    queries: list[tuple[str, str]] = [
        # --- EXISTS (SEMI) across <, <=, >, >=, <> on numeric, float/NaN, DECIMAL, DATE, TS, VARCHAR ---
        (
            "exists_i32_lt",
            """
            SELECT COUNT(*), SUM(p.pid), MIN(p.v_i32), MAX(p.v_i32)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_i32 < b.v_i32)
            """,
        ),
        (
            "exists_i32_le",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_i32 <= b.v_i32)
            """,
        ),
        (
            "exists_i64_gt_flipped",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND b.v_i64 < p.v_i64)
            """,
        ),
        (
            "exists_i64_ge",
            """
            SELECT p.grp, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_i64 >= b.v_i64)
            GROUP BY p.grp
            ORDER BY p.grp
            """,
        ),
        (
            "exists_i32_neq",
            """
            SELECT p.k, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_i32 <> b.v_i32)
            GROUP BY p.k
            ORDER BY p.k NULLS LAST
            """,
        ),
        (
            "exists_f64_lt_nan_inf",
            """
            SELECT p.k, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_f64 < b.v_f64)
            GROUP BY p.k
            ORDER BY p.k NULLS LAST
            """,
        ),
        (
            "exists_f64_neq_nan_zero",
            """
            SELECT p.k, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_f64 <> b.v_f64)
            GROUP BY p.k
            ORDER BY p.k NULLS LAST
            """,
        ),
        (
            "exists_dec64_le",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_dec64 <= b.v_dec64)
            """,
        ),
        (
            "exists_dec128_gt",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_dec128 > b.v_dec128)
            """,
        ),
        (
            "exists_date_gt",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_date > b.v_date)
            """,
        ),
        (
            "exists_ts_le",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_ts <= b.v_ts)
            """,
        ),
        (
            "exists_varchar_lt",
            """
            SELECT p.k, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_str < b.v_str)
            GROUP BY p.k
            ORDER BY p.k NULLS LAST
            """,
        ),
        (
            "exists_varchar_ge",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_str >= b.v_str)
            """,
        ),
        (
            "exists_varchar_neq",
            """
            SELECT p.k, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_str <> b.v_str)
            GROUP BY p.k
            ORDER BY p.k NULLS LAST
            """,
        ),
        # --- NOT EXISTS (ANTI) across <, >=, <> on numeric, DATE, VARCHAR, and filtered probe ---
        (
            "not_exists_i32_gt",
            """
            SELECT p.k, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE NOT EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND b.v_i32 > p.v_i32)
            GROUP BY p.k
            ORDER BY p.k NULLS LAST
            """,
        ),
        (
            "not_exists_i32_neq",
            """
            SELECT p.k, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE NOT EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_i32 <> b.v_i32)
            GROUP BY p.k
            ORDER BY p.k NULLS LAST
            """,
        ),
        (
            "not_exists_date_ge_filtered_probe",
            """
            SELECT p.grp, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE p.flag = 1
              AND NOT EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_date >= b.v_date)
            GROUP BY p.grp
            ORDER BY p.grp
            """,
        ),
        (
            "not_exists_varchar_lt",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE NOT EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_str < b.v_str)
            """,
        ),
        (
            "not_exists_varchar_neq",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE NOT EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_str <> b.v_str)
            """,
        ),
        # --- MARK join (exact 3-valued TRUE / FALSE / NULL semantics!) ---
        (
            "mark_exists_i64_lt",
            """
            SELECT p.k,
                   EXISTS (SELECT 1 FROM skew_build b WHERE b.k = p.k AND p.v_i64 < b.v_i64) AS m,
                   COUNT(*) AS cnt,
                   SUM(p.pid) AS spid
            FROM skew_probe p
            GROUP BY 1, 2
            ORDER BY 1 NULLS LAST, 2 NULLS LAST
            """,
        ),
        (
            "mark_any_i32_lt_three_valued",
            """
            SELECT p.k,
                   (p.v_i32 < ANY (SELECT b.v_i32 FROM skew_build b WHERE b.k = p.k)) AS m,
                   COUNT(*) AS cnt
            FROM skew_probe p
            GROUP BY 1, 2
            ORDER BY 1 NULLS LAST, 2 NULLS LAST
            """,
        ),
        (
            "mark_any_i32_neq_three_valued",
            """
            SELECT p.k,
                   (p.v_i32 <> ANY (SELECT b.v_i32 FROM skew_build b WHERE b.k = p.k)) AS m,
                   COUNT(*) AS cnt
            FROM skew_probe p
            GROUP BY 1, 2
            ORDER BY 1 NULLS LAST, 2 NULLS LAST
            """,
        ),
        (
            "mark_any_varchar_gt_three_valued",
            """
            SELECT p.k,
                   (p.v_str > ANY (SELECT b.v_str FROM skew_build b WHERE b.k = p.k)) AS m,
                   COUNT(*) AS cnt
            FROM skew_probe p
            GROUP BY 1, 2
            ORDER BY 1 NULLS LAST, 2 NULLS LAST
            """,
        ),
        # --- Empty build edge cases ---
        (
            "empty_build_exists_and_not_exists",
            """
            SELECT
                (SELECT COUNT(*) FROM skew_probe p
                 WHERE EXISTS (SELECT 1 FROM empty_build b WHERE b.k = p.k AND p.v_i32 < b.v_i32)) AS c_ex,
                (SELECT COUNT(*) FROM skew_probe p
                 WHERE NOT EXISTS (SELECT 1 FROM empty_build b WHERE b.k = p.k AND p.v_i32 <> b.v_i32)) AS c_nex
            """,
        ),
        # --- Non-bare residual expressions on probe & build ---
        (
            "exists_expr_residual",
            """
            SELECT COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (
                SELECT 1 FROM skew_build b
                WHERE b.k = p.k AND (p.v_i32 + 10) < (b.v_i32 * 2)
            )
            """,
        ),
        # --- Deliverable 1B: Multi-term residual triggering build-tuple deduplication ---
        (
            "exists_multi_term_build_dedup",
            """
            SELECT p.grp, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE EXISTS (
                SELECT 1 FROM skew_build b
                WHERE b.k = p.k AND b.v_i32 > p.v_i32 AND b.v_i64 < p.v_i64
            )
            GROUP BY p.grp
            ORDER BY p.grp
            """,
        ),
        (
            "not_exists_multi_term_build_dedup",
            """
            SELECT p.grp, COUNT(*), SUM(p.pid)
            FROM skew_probe p
            WHERE NOT EXISTS (
                SELECT 1 FROM skew_build b
                WHERE b.k = p.k AND b.v_i32 >= p.v_i32 AND b.v_str < p.v_str
            )
            GROUP BY p.grp
            ORDER BY p.grp
            """,
        ),
    ]
    _run_both_modes(db_path, device, queries)


# =============================================================================
# 2. Disjunctive OR Equi-Join Decomposition (INNER, LEFT, RIGHT, SEMI, ANTI, MARK)
# =============================================================================


def _build_disjunctive_or_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # Careful overlaps so many rows match ONLY branch 1, ONLY branch 2, BOTH branches
        # (proving 0 duplicate pairs on INNER/LEFT/RIGHT!), NULL on branch 1 + match on branch 2,
        # match on branch 1 + NULL on branch 2, and neither branch matching!
        con.execute(
            """
            CREATE TABLE or_left AS
            SELECT
                i::INTEGER AS lid,
                CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 150)::INTEGER END AS k1,
                CASE WHEN i % 13 = 0 THEN NULL ELSE ((i * 3) % 150)::INTEGER END AS k2,
                CASE WHEN i % 17 = 0 THEN NULL ELSE ((i * 7) % 200)::BIGINT END AS k3,
                (i % 5)::INTEGER AS tag,
                (i % 4 != 0)::INTEGER AS flag,
                CASE WHEN i % 19 = 0 THEN NULL ELSE 'la_' || LPAD((i % 120)::VARCHAR, 3, '0') END AS s1,
                CASE WHEN i % 23 = 0 THEN NULL ELSE 'lb_' || LPAD(((i * 5) % 120)::VARCHAR, 3, '0') END AS s2,
                (i * 10)::BIGINT AS lval
            FROM range(4000) r(i)
            """
        )
        con.execute(
            """
            CREATE TABLE or_right AS
            SELECT
                i::INTEGER AS rid,
                CASE WHEN i % 9 = 0 THEN NULL ELSE (i % 100)::INTEGER END AS k1,
                CASE WHEN i % 10 = 0 THEN NULL ELSE ((i * 3) % 100)::INTEGER END AS k2,
                CASE WHEN i % 14 = 0 THEN NULL ELSE ((i * 7) % 140)::BIGINT END AS k3,
                (i % 5)::INTEGER AS tag,
                CASE WHEN i % 15 = 0 THEN NULL ELSE 'la_' || LPAD((i % 80)::VARCHAR, 3, '0') END AS s1,
                CASE WHEN i % 16 = 0 THEN NULL ELSE 'lb_' || LPAD(((i * 5) % 80)::VARCHAR, 3, '0') END AS s2,
                (i * 100 + 7)::BIGINT AS rval
            FROM range(600) r(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def test_disjunctive_or_equi_join_parity(tmp_path: Path) -> None:
    """O(P + B) disjunctive OR equi-join across INNER, LEFT, RIGHT, SEMI, ANTI, and MARK."""
    device = _require_gpu()
    db_path = _build_disjunctive_or_db(tmp_path / "disjunctive_or.duckdb")

    queries: list[tuple[str, str]] = [
        (
            "inner_2way_or_no_dups",
            """
            SELECT COUNT(*) AS cnt,
                   SUM(a.lval + b.rval) AS s_val,
                   SUM(CASE WHEN a.k1 = b.k1 AND a.k2 = b.k2 THEN 1 ELSE 0 END) AS both_cnt,
                   SUM(CASE WHEN a.k1 IS NULL AND a.k2 = b.k2 THEN 1 ELSE 0 END) AS null_b1_cnt
            FROM or_left a
            INNER JOIN or_right b ON a.k1 = b.k1 OR a.k2 = b.k2
            """,
        ),
        (
            "inner_3way_or",
            """
            SELECT COUNT(*) AS cnt, SUM(a.lid::BIGINT * 1000 + b.rid::BIGINT) AS chk
            FROM or_left a
            INNER JOIN or_right b ON a.k1 = b.k1 OR a.k2 = b.k2 OR a.k3 = b.k3
            """,
        ),
        (
            "inner_varchar_2way_or",
            """
            SELECT COUNT(*) AS cnt, SUM(a.lval), SUM(b.rval)
            FROM or_left a
            INNER JOIN or_right b ON a.s1 = b.s1 OR a.s2 = b.s2
            """,
        ),
        (
            "inner_conjunctive_branch_or",
            """
            SELECT COUNT(*) AS cnt, SUM(a.lval + b.rval) AS s_val
            FROM or_left a
            INNER JOIN or_right b ON (a.k1 = b.k1 AND a.tag = b.tag) OR a.k2 = b.k2
            """,
        ),
        (
            "left_2way_or",
            """
            SELECT COUNT(*) AS cnt,
                   COUNT(b.rid) AS matched_cnt,
                   SUM(COALESCE(a.lval, 0)) AS sl,
                   SUM(COALESCE(b.rval, 0)) AS sr
            FROM or_left a
            LEFT JOIN or_right b ON a.k1 = b.k1 OR a.k2 = b.k2
            """,
        ),
        (
            "right_2way_or",
            """
            SELECT COUNT(*) AS cnt,
                   COUNT(a.lid) AS matched_cnt,
                   SUM(COALESCE(a.lval, 0)) AS sl,
                   SUM(COALESCE(b.rval, 0)) AS sr
            FROM or_left a
            RIGHT JOIN or_right b ON a.k1 = b.k1 OR a.k2 = b.k2
            """,
        ),
        (
            "semi_2way_or_filtered_probe",
            """
            SELECT a.tag, COUNT(*), SUM(a.lval)
            FROM or_left a
            WHERE a.flag = 1
              AND EXISTS (SELECT 1 FROM or_right b WHERE b.k1 = a.k1 OR b.k2 = a.k2)
            GROUP BY a.tag
            ORDER BY a.tag
            """,
        ),
        (
            "anti_2way_or_filtered_probe",
            """
            SELECT a.tag, COUNT(*), SUM(a.lval)
            FROM or_left a
            WHERE a.flag = 1
              AND NOT EXISTS (SELECT 1 FROM or_right b WHERE b.k1 = a.k1 OR b.k2 = a.k2)
            GROUP BY a.tag
            ORDER BY a.tag
            """,
        ),
        (
            "mark_2way_or",
            """
            SELECT a.tag,
                   EXISTS (SELECT 1 FROM or_right b WHERE b.k1 = a.k1 OR b.k2 = a.k2) AS m,
                   COUNT(*),
                   SUM(a.lval)
            FROM or_left a
            GROUP BY 1, 2
            ORDER BY 1, 2 NULLS LAST
            """,
        ),
    ]
    _run_both_modes(db_path, device, queries)


# =============================================================================
# 3. SEMI / ANTI Aggs & DELIM_JOIN (IS NOT DISTINCT FROM) Dedup HashSet
# =============================================================================


def _build_semi_agg_and_delim_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # Medium build (8,000 rows: exercises lowered >= 4,096 Tier-1 dedup gate!)
        con.execute(
            """
            CREATE TABLE semi_dim_med AS
            SELECT
                CASE WHEN i % 500 = 0 THEN NULL ELSE (i % 3000)::INTEGER END AS k_i32,
                CASE WHEN i % 500 = 1 THEN NULL ELSE ((i % 3000)::BIGINT * 1000003) END AS k_i64,
                CASE WHEN i % 500 = 2 THEN NULL ELSE 'med_' || LPAD((i % 3000)::VARCHAR, 5, '0') END AS k_str,
                CASE WHEN i % 400 = 0 THEN NULL ELSE (i % 50)::SMALLINT END AS n_k0,
                CASE WHEN i % 400 = 1 THEN NULL ELSE (i % 120)::INTEGER END AS n_k1
            FROM range(8000) r(i)
            """
        )
        # High-NDV build (260,000 rows, ~200K distinct keys: exercises Tier-2 L2-partitioned dedup!)
        con.execute(
            """
            CREATE TABLE semi_dim_hi AS
            SELECT
                CASE WHEN i % 2000 = 0 THEN NULL ELSE (i % 200000)::INTEGER END AS k_i32,
                CASE WHEN i % 2000 = 1 THEN NULL ELSE ((i % 200000)::BIGINT * 1000003) END AS k_i64,
                CASE WHEN i % 2000 = 2 THEN NULL ELSE 'hi_' || LPAD((i % 200000)::VARCHAR, 6, '0') END AS k_str,
                CASE WHEN i % 1500 = 0 THEN NULL ELSE (i % 400)::SMALLINT END AS n_k0,
                CASE WHEN i % 1500 = 1 THEN NULL ELSE (i % 500)::INTEGER END AS n_k1
            FROM range(260000) r(i)
            """
        )
        # Fact table probing both medium and high-NDV builds
        con.execute(
            """
            CREATE TABLE semi_fact AS
            SELECT
                i::BIGINT AS fid,
                (i % 11)::INTEGER AS grp,
                (i % 4 != 0)::INTEGER AS flag,
                ((i * 17) % 1000)::BIGINT AS val,
                CASE WHEN i % 250 = 0 THEN NULL ELSE (i % 4500)::INTEGER END AS k_i32_m,
                CASE WHEN i % 250 = 1 THEN NULL ELSE ((i % 4500)::BIGINT * 1000003) END AS k_i64_m,
                CASE WHEN i % 250 = 2 THEN NULL ELSE 'med_' || LPAD((i % 4500)::VARCHAR, 5, '0') END AS k_str_m,
                CASE WHEN i % 200 = 0 THEN NULL ELSE (i % 70)::SMALLINT END AS n_k0_m,
                CASE WHEN i % 200 = 1 THEN NULL ELSE (i % 160)::INTEGER END AS n_k1_m,
                CASE WHEN i % 300 = 0 THEN NULL ELSE ((i * 11) % 300000)::INTEGER END AS k_i32_h,
                CASE WHEN i % 300 = 1 THEN NULL ELSE (((i * 11) % 300000)::BIGINT * 1000003) END AS k_i64_h,
                CASE WHEN i % 300 = 2 THEN NULL ELSE 'hi_' || LPAD(((i * 11) % 300000)::VARCHAR, 6, '0') END AS k_str_h,
                CASE WHEN i % 250 = 0 THEN NULL ELSE (i % 500)::SMALLINT END AS n_k0_h,
                CASE WHEN i % 250 = 1 THEN NULL ELSE (i % 650)::INTEGER END AS n_k1_h
            FROM range(30000) r(i)
            """
        )
        # All-NULL build for NDF edge testing
        con.execute(
            """
            CREATE TABLE semi_dim_all_null AS
            SELECT CAST(NULL AS INTEGER) AS k_i32, CAST(NULL AS VARCHAR) AS k_str
            FROM range(5000) r(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def test_semi_anti_agg_and_delim_dedup_parity(tmp_path: Path) -> None:
    """COUNT(*), GROUP BY, and DELIM_JOIN (IS NOT DISTINCT FROM) over Tier-1 & Tier-2 dedup."""
    device = _require_gpu()
    db_path = _build_semi_agg_and_delim_db(tmp_path / "semi_agg_delim.duckdb")

    queries: list[tuple[str, str]] = [
        # --- Ungrouped COUNT(*) over Tier-1 (medium) & Tier-2 (high-NDV) SEMI/ANTI ---
        (
            "count_star_semi_med_i32",
            "SELECT COUNT(*) FROM semi_fact f WHERE EXISTS (SELECT 1 FROM semi_dim_med d WHERE d.k_i32 = f.k_i32_m)",
        ),
        (
            "count_star_anti_med_i32_filtered",
            "SELECT COUNT(*) FROM semi_fact f WHERE f.flag = 1 AND NOT EXISTS (SELECT 1 FROM semi_dim_med d WHERE d.k_i32 = f.k_i32_m)",
        ),
        (
            "count_star_semi_hi_i64",
            "SELECT COUNT(*) FROM semi_fact f WHERE EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.k_i64 = f.k_i64_h)",
        ),
        (
            "count_star_anti_hi_i64_filtered",
            "SELECT COUNT(*) FROM semi_fact f WHERE f.flag = 1 AND NOT EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.k_i64 = f.k_i64_h)",
        ),
        (
            "count_star_semi_hi_varchar",
            "SELECT COUNT(*) FROM semi_fact f WHERE EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.k_str = f.k_str_h)",
        ),
        (
            "count_star_anti_hi_varchar",
            "SELECT COUNT(*) FROM semi_fact f WHERE NOT EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.k_str = f.k_str_h)",
        ),
        (
            "count_star_semi_hi_2key",
            """
            SELECT COUNT(*) FROM semi_fact f
            WHERE EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.n_k0 = f.n_k0_h AND d.n_k1 = f.n_k1_h)
            """,
        ),
        # --- GROUP BY + multi-agg over Tier-1 & Tier-2 SEMI/ANTI ---
        (
            "groupby_semi_med_i32",
            """
            SELECT f.grp, COUNT(*), SUM(f.val), MIN(f.val), MAX(f.val)
            FROM semi_fact f
            WHERE EXISTS (SELECT 1 FROM semi_dim_med d WHERE d.k_i32 = f.k_i32_m)
            GROUP BY f.grp
            ORDER BY f.grp
            """,
        ),
        (
            "groupby_anti_hi_i64_filtered",
            """
            SELECT f.grp, COUNT(*), SUM(f.val), AVG(f.val)
            FROM semi_fact f
            WHERE f.flag = 1
              AND NOT EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.k_i64 = f.k_i64_h)
            GROUP BY f.grp
            ORDER BY f.grp
            """,
        ),
        (
            "groupby_semi_hi_varchar",
            """
            SELECT f.grp, COUNT(*), SUM(f.val)
            FROM semi_fact f
            WHERE EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.k_str = f.k_str_h)
            GROUP BY f.grp
            ORDER BY f.grp
            """,
        ),
        # --- DELIM_JOIN / IS NOT DISTINCT FROM (1-key scalar, 1-key VARCHAR, 2-key packed NDF, all-NULL) ---
        (
            "ndf_semi_med_i32_count",
            """
            SELECT COUNT(*)
            FROM semi_fact f
            WHERE EXISTS (SELECT 1 FROM semi_dim_med d WHERE d.k_i32 IS NOT DISTINCT FROM f.k_i32_m)
            """,
        ),
        (
            "ndf_anti_hi_i32_groupby",
            """
            SELECT f.grp, COUNT(*), SUM(f.val)
            FROM semi_fact f
            WHERE NOT EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.k_i32 IS NOT DISTINCT FROM f.k_i32_h)
            GROUP BY f.grp
            ORDER BY f.grp
            """,
        ),
        (
            "ndf_semi_hi_varchar_count",
            """
            SELECT COUNT(*)
            FROM semi_fact f
            WHERE EXISTS (SELECT 1 FROM semi_dim_hi d WHERE d.k_str IS NOT DISTINCT FROM f.k_str_h)
            """,
        ),
        (
            "ndf_anti_med_varchar_mark",
            """
            SELECT f.grp,
                   EXISTS (SELECT 1 FROM semi_dim_med d WHERE d.k_str IS NOT DISTINCT FROM f.k_str_m) AS m,
                   COUNT(*)
            FROM semi_fact f
            GROUP BY 1, 2
            ORDER BY 1, 2 NULLS LAST
            """,
        ),
        (
            "ndf_2key_packed_med_semi_anti",
            """
            SELECT
                (SELECT COUNT(*) FROM semi_fact f
                 WHERE EXISTS (
                     SELECT 1 FROM semi_dim_med d
                     WHERE d.n_k0 IS NOT DISTINCT FROM f.n_k0_m
                       AND d.n_k1 IS NOT DISTINCT FROM f.n_k1_m
                 )) AS c_semi,
                (SELECT COUNT(*) FROM semi_fact f
                 WHERE NOT EXISTS (
                     SELECT 1 FROM semi_dim_med d
                     WHERE d.n_k0 IS NOT DISTINCT FROM f.n_k0_m
                       AND d.n_k1 IS NOT DISTINCT FROM f.n_k1_m
                 )) AS c_anti
            """,
        ),
        (
            "ndf_2key_packed_hi_semi_groupby",
            """
            SELECT f.grp, COUNT(*), SUM(f.val)
            FROM semi_fact f
            WHERE EXISTS (
                SELECT 1 FROM semi_dim_hi d
                WHERE d.n_k0 IS NOT DISTINCT FROM f.n_k0_h
                  AND d.n_k1 IS NOT DISTINCT FROM f.n_k1_h
            )
            GROUP BY f.grp
            ORDER BY f.grp
            """,
        ),
        (
            "ndf_all_null_build_semi_anti_mark",
            """
            SELECT
                (SELECT COUNT(*) FROM semi_fact f
                 WHERE EXISTS (SELECT 1 FROM semi_dim_all_null d WHERE d.k_i32 IS NOT DISTINCT FROM f.k_i32_m)) AS c_semi,
                (SELECT COUNT(*) FROM semi_fact f
                 WHERE NOT EXISTS (SELECT 1 FROM semi_dim_all_null d WHERE d.k_str IS NOT DISTINCT FROM f.k_str_m)) AS c_anti
            """,
        ),
    ]
    _run_both_modes(db_path, device, queries)


# =============================================================================
# 4. Multi-Key Tie-Breakers in Ordered DISTINCT ON (Case A Packed & Case B 2-Step)
# =============================================================================


def _build_distinct_on_two_key_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # 20,000 rows across 250 groups + NULL group:
        # - Heavy ties on v1 (only 3 distinct values per group!), uniquely broken by v2!
        # - Group k1 = 0: ALL v1 are NULL, broken uniquely by v2!
        # - Group k1 = 1: ALL v2 are NULL (with distinct v1)!
        # - Groups k1 in 2..30: mixed NULL and non-NULL on BOTH v1 and v2 (unique winning row)!
        # - Groups k1 in 31..249: non-null heavy ties + unique-v1 column (`u_ts`) for early-exit test!
        con.execute(
            """
            CREATE TABLE don2_tbl AS
            WITH base AS (
                SELECT
                    i::BIGINT AS row_id,
                    CASE WHEN i % 251 = 250 THEN NULL ELSE (i % 250)::INTEGER END AS k1,
                    (i % 5)::INTEGER AS k2,
                    (i // 250)::INTEGER AS seq,
                    (i % 4 != 0)::INTEGER AS flag
                FROM range(20000) r(i)
            )
            SELECT
                row_id,
                k1,
                k2,
                flag,
                -- Non-null 32-bit + 32-bit pair (Case A 64-bit packed: 32 + 32 == 64)
                (((seq % 3) * 100 - 100) + (COALESCE(k1, 0) % 7))::INTEGER AS nn_i32_a,
                (100000 - row_id)::INTEGER AS nn_i32_b,
                -- Non-null DATE + UINTEGER pair (Case A 64-bit packed)
                (DATE '2021-01-01' + INTERVAL ((seq % 4) * 30) DAY)::DATE AS nn_date,
                (row_id + 10)::UINTEGER AS nn_u32,
                -- Nullable INT32 + SMALLINT pair (Case A 64-bit packed: 33 + 17 = 50 <= 64)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq < 4 THEN NULL
                    ELSE (((seq % 3) * 50) - 50)::INTEGER
                END AS null_i32,
                CASE
                    WHEN k1 = 1 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq IN (1, 5) THEN NULL
                    ELSE ((seq * 17 - 700) % 10000)::SMALLINT
                END AS null_i16,
                -- Nullable BOOLEAN + INT32 pair (Case A 64-bit packed: 2 + 33 = 35 <= 64)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq < 3 THEN NULL
                    ELSE (seq % 2 = 0)
                END AS null_bool,
                -- Nullable INT32 #2 (with null_i32 -> 33 + 33 = 66 > 64 -> Case B!)
                CASE
                    WHEN k1 = 1 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq IN (0, 6) THEN NULL
                    ELSE (50000 - row_id)::INTEGER
                END AS null_i32_b,
                -- Unique TIMESTAMP per group + BIGINT tie-breaker (Case B early-exit `tie_count == G`!)
                TIMESTAMP '2023-01-01 00:00:00' + INTERVAL (row_id * 3) SECOND AS uniq_ts,
                -- Tied TIMESTAMP + unique BIGINT (Case B compact Pass-2!)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq < 3 THEN NULL
                    ELSE TIMESTAMP '2023-01-01 00:00:00' + INTERVAL ((seq % 3) * 3600) SECOND
                END AS tie_ts,
                CASE
                    WHEN k1 = 1 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq = 2 THEN NULL
                    ELSE (1000000000000 - row_id * 17)::BIGINT
                END AS tie_i64,
                -- DOUBLE with NaN / -inf / +inf / -0.0 / +0.0 ties broken by tie_i64 (Case B!)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq < 2 THEN NULL
                    WHEN k1 = 40 AND seq < 4 THEN CAST('NaN' AS DOUBLE)
                    WHEN k1 = 41 AND seq < 4 THEN CAST('-inf' AS DOUBLE)
                    WHEN k1 = 42 AND seq < 4 THEN CAST('inf' AS DOUBLE)
                    WHEN k1 = 43 AND seq = 0 THEN -0.0::DOUBLE
                    WHEN k1 = 43 AND seq = 1 THEN 0.0::DOUBLE
                    WHEN k1 = 43 AND seq = 2 THEN -0.0::DOUBLE
                    WHEN k1 = 43 THEN ((seq % 2) * 1.5 + 1.5)::DOUBLE
                    ELSE ((seq % 3) * 1.5 - 1.5)::DOUBLE
                END AS tie_f64,
                -- FLOAT + INT32 (Case B!)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq < 2 THEN NULL
                    ELSE ((seq % 3) * 2.5 - 2.5)::FLOAT
                END AS tie_f32,
                -- VARCHAR + VARCHAR (Case B!)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq < 3 THEN NULL
                    ELSE 'grp_v_' || LPAD((seq % 3)::VARCHAR, 2, '0')
                END AS tie_s1,
                CASE
                    WHEN k1 = 1 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq = 1 THEN NULL
                    ELSE 'tb_' || LPAD((50000 - row_id)::VARCHAR, 6, '0')
                END AS tie_s2,
                -- DECIMAL(30,4) (I128) + INT32 (Case B!)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 2 AND 30 AND seq < 2 THEN NULL
                    ELSE (CAST((seq % 3) - 1 AS DECIMAL(30, 4)) * 100000000)
                END::DECIMAL(30, 4) AS tie_dec128,
                -- Wide payload for StoreScan late materialization
                'payload_' || LPAD(row_id::VARCHAR, 6, '0') || '_' || REPEAT('xyz123', 8) AS wide_val
            FROM base
            """
        )
        con.execute(
            """
            CREATE TABLE don2_dim AS
            SELECT i::INTEGER AS k1, 'd_' || LPAD(i::VARCHAR, 3, '0') AS dlabel
            FROM range(180) r(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def test_distinct_on_two_key_tiebreaker_parity(tmp_path: Path) -> None:
    """Ordered DISTINCT ON with 2 non-key tie-breakers (Case A packed U64 & Case B 2-step)."""
    device = _require_gpu()
    db_path = _build_distinct_on_two_key_db(tmp_path / "distinct_on_two_key.duckdb")

    queries: list[tuple[str, str]] = [
        # --- Case A: 64-bit packed U64 single-pass ---
        (
            "caseA_nn_i32_i32_desc_asc",
            """
            SELECT DISTINCT ON (k1) k1, row_id, nn_i32_a, nn_i32_b, wide_val
            FROM don2_tbl
            ORDER BY k1 NULLS LAST, nn_i32_a DESC, nn_i32_b ASC
            """,
        ),
        (
            "caseA_nn_date_u32_asc_desc",
            """
            SELECT DISTINCT ON (k1) k1, row_id, nn_date, nn_u32
            FROM don2_tbl
            ORDER BY k1 NULLS LAST, nn_date ASC, nn_u32 DESC
            """,
        ),
        (
            "caseA_null_i32_i16_nf_nl",
            """
            SELECT DISTINCT ON (k1) k1, null_i32, null_i16, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, null_i32 ASC NULLS FIRST, null_i16 DESC NULLS LAST
            """,
        ),
        (
            "caseA_null_i32_i16_nl_nf",
            """
            SELECT DISTINCT ON (k1) k1, null_i32, null_i16, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, null_i32 DESC NULLS LAST, null_i16 ASC NULLS FIRST
            """,
        ),
        (
            "caseA_null_bool_i32_filtered",
            """
            SELECT DISTINCT ON (k1) k1, null_bool, nn_i32_b, wide_val
            FROM don2_tbl
            WHERE flag = 1
            ORDER BY k1 NULLS LAST, null_bool DESC NULLS FIRST, nn_i32_b ASC
            """,
        ),
        # --- Case B: General 2-step tie-break ---
        (
            "caseB_uniq_ts_early_exit",
            """
            SELECT DISTINCT ON (k1) k1, row_id, uniq_ts, tie_i64, wide_val
            FROM don2_tbl
            ORDER BY k1 NULLS LAST, uniq_ts DESC, tie_i64 ASC
            """,
        ),
        (
            "caseB_tie_ts_i64_desc_nf_asc_nl",
            """
            SELECT DISTINCT ON (k1) k1, tie_ts, tie_i64, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, tie_ts DESC NULLS FIRST, tie_i64 ASC NULLS LAST
            """,
        ),
        (
            "caseB_tie_ts_i64_asc_nl_desc_nf",
            """
            SELECT DISTINCT ON (k1) k1, tie_ts, tie_i64, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, tie_ts ASC NULLS LAST, tie_i64 DESC NULLS FIRST
            """,
        ),
        (
            "caseB_all_null_v2_group_proj_v1_v2",
            """
            SELECT DISTINCT ON (k1) k1, tie_ts, tie_i64
            FROM don2_tbl
            ORDER BY k1 NULLS LAST, tie_ts ASC NULLS LAST, tie_i64 DESC NULLS LAST
            """,
        ),
        (
            "caseB_nullable_i32_i32_overflow64",
            """
            SELECT DISTINCT ON (k1) k1, null_i32, null_i32_b, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, null_i32 DESC NULLS FIRST, null_i32_b ASC NULLS LAST
            """,
        ),
        (
            "caseB_double_nan_negzero_i64",
            """
            SELECT DISTINCT ON (k1) k1, tie_f64, tie_i64, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, tie_f64 DESC NULLS LAST, tie_i64 ASC NULLS LAST
            """,
        ),
        (
            "caseB_double_asc_nf_i64_desc_nf",
            """
            SELECT DISTINCT ON (k1) k1, tie_f64, tie_i64, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, tie_f64 ASC NULLS FIRST, tie_i64 DESC NULLS FIRST
            """,
        ),
        (
            "caseB_float_i32",
            """
            SELECT DISTINCT ON (k1) k1, tie_f32, nn_i32_b, row_id
            FROM don2_tbl
            ORDER BY k1 NULLS LAST, tie_f32 ASC NULLS FIRST, nn_i32_b DESC
            """,
        ),
        (
            "caseB_varchar_varchar_nf_nl",
            """
            SELECT DISTINCT ON (k1) k1, tie_s1, tie_s2, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, tie_s1 ASC NULLS FIRST, tie_s2 DESC NULLS LAST
            """,
        ),
        (
            "caseB_varchar_varchar_desc_nl_asc_nf",
            """
            SELECT DISTINCT ON (k1) k1, tie_s1, tie_s2, row_id
            FROM don2_tbl
            WHERE k1 IS NULL OR k1 != 1
            ORDER BY k1 NULLS LAST, tie_s1 DESC NULLS LAST, tie_s2 ASC NULLS FIRST
            """,
        ),
        (
            "caseB_dec128_i32",
            """
            SELECT DISTINCT ON (k1) k1, tie_dec128, nn_i32_b, row_id
            FROM don2_tbl
            ORDER BY k1 NULLS LAST, tie_dec128 DESC NULLS LAST, nn_i32_b ASC
            """,
        ),
        (
            "caseB_multi_distinct_keys_filtered_store",
            """
            SELECT DISTINCT ON (k1, k2) k1, k2, tie_ts, tie_i64, wide_val
            FROM don2_tbl
            WHERE flag = 1 AND (k1 IS NULL OR k1 != 1)
            ORDER BY k1 NULLS LAST, k2, tie_ts DESC NULLS LAST, tie_i64 ASC NULLS LAST
            """,
        ),
        (
            "caseB_non_storescan_join_child",
            """
            SELECT DISTINCT ON (t.k1) t.k1, d.dlabel, t.tie_ts, t.tie_i64, t.row_id
            FROM don2_tbl t
            INNER JOIN don2_dim d ON t.k1 = d.k1
            WHERE t.k1 != 1
            ORDER BY t.k1, t.tie_ts DESC NULLS LAST, t.tie_i64 ASC NULLS LAST
            """,
        ),
        (
            "caseB_sqlnull_order_folding",
            """
            SELECT DISTINCT ON (k1) k1, row_id, nn_i32_b
            FROM don2_tbl
            ORDER BY k1 NULLS LAST, CAST(NULL AS INTEGER), nn_i32_b ASC
            """,
        ),
        (
            "caseB_empty_filtered_input",
            """
            SELECT DISTINCT ON (k1) k1, tie_ts, tie_i64
            FROM don2_tbl
            WHERE flag = 999
            ORDER BY k1, tie_ts DESC, tie_i64 ASC
            """,
        ),
    ]
    _run_both_modes(db_path, device, queries)


def test_correlated_exists_delim_join_flatten_and_disjunctive_count_star_ie_parity(
    tmp_path: Path,
) -> None:
    """Parity for correlated EXISTS/NOT EXISTS DELIM_JOIN flattening and
    inclusion-exclusion zero-materialization COUNT(*) over disjunctive OR equi-joins."""
    device = _require_gpu()
    db_path = tmp_path / "delim_and_or_ie.db"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE events AS
            SELECT
                i::BIGINT AS watch_id,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 7)::INTEGER END AS region_id,
                CASE WHEN i % 23 = 0 THEN NULL ELSE (i % 11)::INTEGER END AS counter_id,
                CASE WHEN i % 29 = 0 THEN NULL ELSE (i % 5)::INTEGER END AS extra_id,
                CASE WHEN i % 17 = 0 THEN NULL
                     ELSE TIMESTAMP '2013-07-01 00:00:00' + INTERVAL (i % 41) SECOND
                END AS event_time,
                (i % 4)::SMALLINT AS adv_engine_id
            FROM range(600) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE probes AS
            SELECT
                (i % 7)::INTEGER AS region_id,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 11)::INTEGER END AS counter_id,
                CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 5)::INTEGER END AS extra_id
            FROM range(180) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "corr_exists_gt_ts",
            """
            SELECT COUNT(*)
            FROM events h1
            WHERE EXISTS (
                SELECT 1 FROM events h2
                WHERE h2.region_id = h1.region_id
                  AND h2.event_time > h1.event_time
                  AND h2.adv_engine_id = 2
            )
            """,
        ),
        (
            "corr_not_exists_gt_ts",
            """
            SELECT COUNT(*)
            FROM events h1
            WHERE NOT EXISTS (
                SELECT 1 FROM events h2
                WHERE h2.region_id = h1.region_id
                  AND h2.event_time > h1.event_time
                  AND h2.adv_engine_id = 2
            )
            """,
        ),
        (
            "corr_exists_neq_i64",
            """
            SELECT COUNT(*)
            FROM events h1
            WHERE EXISTS (
                SELECT 1 FROM events h2
                WHERE h2.region_id = h1.region_id
                  AND h2.watch_id <> h1.watch_id
                  AND h2.adv_engine_id = 2
            )
            """,
        ),
        (
            "corr_not_exists_neq_i64",
            """
            SELECT COUNT(*)
            FROM events h1
            WHERE NOT EXISTS (
                SELECT 1 FROM events h2
                WHERE h2.region_id = h1.region_id
                  AND h2.watch_id <> h1.watch_id
                  AND h2.adv_engine_id = 2
            )
            """,
        ),
        (
            "corr_exists_empty_subquery",
            """
            SELECT COUNT(*)
            FROM events h1
            WHERE EXISTS (
                SELECT 1 FROM events h2
                WHERE h2.region_id = h1.region_id
                  AND h2.event_time > h1.event_time
                  AND h2.adv_engine_id = 99
            )
            """,
        ),
        (
            "corr_not_exists_empty_subquery",
            """
            SELECT COUNT(*)
            FROM events h1
            WHERE NOT EXISTS (
                SELECT 1 FROM events h2
                WHERE h2.region_id = h1.region_id
                  AND h2.event_time > h1.event_time
                  AND h2.adv_engine_id = 99
            )
            """,
        ),
        (
            "disj_2way_or_count_star_with_nulls_and_dups",
            """
            SELECT COUNT(*)
            FROM events h1
            JOIN probes h2
              ON h1.region_id = h2.region_id OR h1.counter_id = h2.counter_id
            """,
        ),
        (
            "disj_3way_or_count_star",
            """
            SELECT COUNT(*)
            FROM events h1
            JOIN probes h2
              ON h1.region_id = h2.region_id
              OR h1.counter_id = h2.counter_id
              OR h1.extra_id = h2.extra_id
            """,
        ),
        (
            "disj_2way_or_ndf_count_star",
            """
            SELECT COUNT(*)
            FROM events h1
            JOIN probes h2
              ON h1.region_id IS NOT DISTINCT FROM h2.region_id
              OR h1.counter_id IS NOT DISTINCT FROM h2.counter_id
            """,
        ),
        (
            "disj_2way_or_limit_subquery_count_star",
            """
            SELECT COUNT(*)
            FROM events h1
            JOIN (
                SELECT region_id, counter_id
                FROM events
                WHERE adv_engine_id = 2
                ORDER BY watch_id
                LIMIT 40
            ) h2
              ON h1.region_id = h2.region_id OR h1.counter_id = h2.counter_id
            """,
        ),
    ]
    _run_both_modes(db_path, device, queries)


def test_p01_p02_filtered_late_override_and_disjunctive_semi_anti_regression(
    tmp_path: Path,
) -> None:
    """R5 review regressions:
    - P0-1: Filtered SEMI/ANTI join with late_override + non-bare probe expr (`p.v + 1 < b.v`)
      on a wide probe table returning trailing columns.
    - P0-2: Filtered disjunctive OR SEMI/ANTI join with shared_and + non-equi branch +
      I128/VARCHAR IS NOT DISTINCT FROM branches.
    """
    device = _require_gpu()
    db_path = tmp_path / "r5_review_join_regressions.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE wide_probe AS
            SELECT
                i::INTEGER AS id,
                (i % 40)::INTEGER AS k,
                (i % 100)::BIGINT AS v,
                CASE WHEN i % 5 = 0 THEN 1 ELSE 0 END::INTEGER AS f,
                ('p1_' || CAST(i AS VARCHAR))::VARCHAR AS p1,
                ('p2_' || CAST(i * 3 AS VARCHAR))::VARCHAR AS p2,
                (i * 7)::BIGINT AS p3,
                (i * 11)::BIGINT AS p4,
                ('tail_' || CAST(i % 97 AS VARCHAR))::VARCHAR AS tail_col
            FROM range(6000) t(i);

            CREATE TABLE wide_build AS
            SELECT
                (i % 40)::INTEGER AS k,
                ((i * 13) % 100)::BIGINT AS v
            FROM range(240) t(i);

            CREATE TABLE disj_probe AS
            SELECT
                i::INTEGER AS id,
                CASE WHEN i % 3 = 0 THEN 1 ELSE 0 END::INTEGER AS f,
                CASE WHEN i % 17 = 0 THEN NULL ELSE (i % 35)::INTEGER END AS k1,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 35)::HUGEINT END AS k_i128,
                CASE WHEN i % 23 = 0 THEN NULL ELSE ('s_' || CAST(i % 35 AS VARCHAR)) END AS k_str,
                (i % 100)::INTEGER AS x,
                (i % 50)::INTEGER AS y,
                ('payload_' || CAST(i % 41 AS VARCHAR))::VARCHAR AS tail_s
            FROM range(3000) t(i);

            CREATE TABLE disj_build AS
            SELECT
                CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 35)::INTEGER END AS k1,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 35)::HUGEINT END AS k_i128,
                CASE WHEN i % 15 = 0 THEN NULL ELSE ('s_' || CAST(i % 35 AS VARCHAR)) END AS k_str,
                ((i * 7) % 100)::INTEGER AS x,
                ((i * 3) % 50)::INTEGER AS y
            FROM range(150) t(i);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries: list[tuple[str, str]] = [
        # P0-1: late_override + non-bare probe expr + trailing columns (SEMI & ANTI, select * & explicit)
        (
            "p01_filtered_semi_late_override_non_bare_trailing_cols",
            """
            SELECT p.id, p.p1, p.p2, p.p3, p.p4, p.tail_col
            FROM wide_probe p
            WHERE (p.id % 5) = 0
              AND EXISTS (
                  SELECT 1 FROM wide_build b
                  WHERE b.k = p.k AND (p.v + 1) < b.v
              )
            ORDER BY p.id
            """,
        ),
        (
            "p01_filtered_anti_late_override_non_bare_select_star",
            """
            SELECT *
            FROM wide_probe p
            WHERE p.f = 1
              AND NOT EXISTS (
                  SELECT 1 FROM wide_build b
                  WHERE b.k = p.k AND (p.v + 1) < b.v
              )
            ORDER BY p.id
            """,
        ),
        (
            "p01_filtered_semi_late_override_neq_non_bare",
            """
            SELECT p.id, p.p3, p.tail_col
            FROM wide_probe p
            WHERE (p.id % 7) = 0
              AND EXISTS (
                  SELECT 1 FROM wide_build b
                  WHERE b.k = p.k AND (p.v * 2 - p.v) <> b.v
              )
            ORDER BY p.id
            """,
        ),
        # P0-2: filtered disjunctive OR SEMI/ANTI with shared_and + non-equi + I128/VARCHAR NDF
        (
            "p02_filtered_disj_semi_shared_and_nonequi_i128_ndf",
            """
            SELECT p.id, p.tail_s
            FROM disj_probe p
            WHERE (p.id % 3) = 0
              AND EXISTS (
                  SELECT 1 FROM disj_build b
                  WHERE p.x < b.x
                    AND ((p.k1 = b.k1 AND p.y <> b.y)
                         OR (p.k_i128 IS NOT DISTINCT FROM b.k_i128))
              )
            ORDER BY p.id
            """,
        ),
        (
            "p02_filtered_disj_anti_shared_and_nonequi_varchar_ndf",
            """
            SELECT p.id, p.tail_s
            FROM disj_probe p
            WHERE p.f = 1
              AND NOT EXISTS (
                  SELECT 1 FROM disj_build b
                  WHERE p.x < b.x
                    AND ((p.k1 = b.k1 AND p.y <> b.y)
                         OR (p.k_str IS NOT DISTINCT FROM b.k_str))
              )
            ORDER BY p.id
            """,
        ),
        (
            "p02_filtered_disj_semi_non_bare_key_and_i128_ndf",
            """
            SELECT p.id, p.tail_s
            FROM disj_probe p
            WHERE (p.id % 4) = 0
              AND EXISTS (
                  SELECT 1 FROM disj_build b
                  WHERE ((p.k1 + 1) = (b.k1 + 1))
                     OR (p.k_i128 IS NOT DISTINCT FROM b.k_i128)
                     OR (p.k_str IS NOT DISTINCT FROM b.k_str)
              )
            ORDER BY p.id
            """,
        ),
    ]
    _run_both_modes(db_path, device, queries)
