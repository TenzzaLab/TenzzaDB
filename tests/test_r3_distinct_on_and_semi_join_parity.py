# SPDX-License-Identifier: Apache-2.0
"""End-to-end GPU vs DuckDB CPU parity tests for:
  1. Single-Pass GPU ARG_MIN/ARG_MAX Ordered DISTINCT ON:
     - INT32, BIGINT, DOUBLE (incl. -0.0/+0.0/NaN), DATE, TIMESTAMP, VARCHAR keys & payloads
     - All-NULL v groups and mixed NULL/non-NULL v groups under ASC/DESC x NULLS FIRST/LAST
     - Multi-column tie-breakers (ORDER BY k, v1, v2) verifying tie-breakers are never dropped
     - Filtered StoreScan (filter_bitmask + StoreRef late materialization) & non-StoreScan inputs
     - Redundant key-only ORDER BY and 0-row filtered inputs
  2. High-NDV L2-Partitioned Dedup HashSet for SEMI / ANTI / MARK joins:
     - > 300,000 distinct build keys (exceeding the 131K single-table cap)
     - BIGINT, INT32, DOUBLE (-0.0/+0.0/NaN), 2-key packed 64-bit, 2-key 128-bit, and VARCHAR
     - NULL keys in build & probe across EXISTS, NOT EXISTS, IN, NOT IN, and filtered probe
  3. Filtered Self-Join SIP Bloom Pushdown & ANTI Join Bloom Fast-Pass:
     - Filtered INNER self-joins (both sides), DISTINCT/AGG reduced self-joins
     - Filtered SEMI and ANTI self-joins with NULLs, residual predicates, and all-NULL builds
  4. Exact parity under BOTH default mode and `SET tenzza_disable_specializations = true`.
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
        pytest.skip("Ordered DISTINCT ON / high-NDV SEMI-ANTI parity tests require an available GPU")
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
# 1. Ordered DISTINCT ON (ARG_MIN / ARG_MAX Single-Pass Fast Path)
# =============================================================================


def _build_distinct_on_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # 24,000 rows across 400 groups (k1 in 0..399 + NULL group):
        # - Group k1 = 0: ALL order values are NULL (all-NULL group stress test).
        # - Groups k1 in 1..49: EXACTLY ONE row has NULL order value (row_in_grp == 0),
        #   remaining rows have distinct non-null order values -> deterministic winner
        #   under BOTH NULLS FIRST (picks the unique NULL row!) and NULLS LAST!
        # - Groups k1 in 50..99: MULTIPLE rows have NULL order values (tests NULLS FIRST
        #   vs NULLS LAST when projecting key + order value).
        # - Groups k1 in 100..399: all non-null unique order values, plus intentional ties
        #   on `tie_v1` broken by `tie_v2` to verify multi-column tie-breakers are preserved.
        con.execute(
            """
            CREATE TABLE d_tbl AS
            WITH base AS (
                SELECT
                    i::BIGINT AS row_id,
                    CASE WHEN i % 401 = 400 THEN NULL ELSE (i % 400)::INTEGER END AS k1,
                    (i % 7)::INTEGER AS k2,
                    (i // 400)::INTEGER AS seq_in_grp,
                    (i % 5 != 0)::INTEGER AS flag
                FROM range(24000) r(i)
            )
            SELECT
                row_id,
                k1,
                k2,
                flag,
                -- INT32 order key (unique per group for non-nulls; all-NULL for k1=0; single-NULL for 1..49)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 1 AND 49 AND seq_in_grp = 0 THEN NULL
                    WHEN k1 BETWEEN 50 AND 99 AND seq_in_grp < 3 THEN NULL
                    ELSE (((seq_in_grp * 37 + COALESCE(k1, 999)) % 5000) * 100 + seq_in_grp - 250000)::INTEGER
                END AS v_i32,
                -- BIGINT order key
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 1 AND 49 AND seq_in_grp = 1 THEN NULL
                    WHEN k1 BETWEEN 50 AND 99 AND seq_in_grp < 2 THEN NULL
                    ELSE ((((seq_in_grp * 97 + COALESCE(k1, 17)) % 10000)::BIGINT - 5000) * 1000000 + row_id)
                END AS v_i64,
                -- DOUBLE order key including -0.0, +0.0, NaN, -inf, +inf
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 1 AND 49 AND seq_in_grp = 2 THEN NULL
                    WHEN k1 = 101 AND seq_in_grp = 0 THEN CAST('NaN' AS DOUBLE)
                    WHEN k1 = 102 AND seq_in_grp = 0 THEN CAST('-inf' AS DOUBLE)
                    WHEN k1 = 103 AND seq_in_grp = 0 THEN CAST('inf' AS DOUBLE)
                    WHEN k1 = 104 AND seq_in_grp = 0 THEN -0.0::DOUBLE
                    WHEN k1 = 104 AND seq_in_grp = 1 THEN 0.0::DOUBLE
                    ELSE ((seq_in_grp * 19 + COALESCE(k1, 5)) % 2000 - 1000)::DOUBLE + (row_id::DOUBLE / 1000000.0)
                END AS v_f64,
                -- DATE order key
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 1 AND 49 AND seq_in_grp = 3 THEN NULL
                    ELSE DATE '2020-01-01' + INTERVAL ((seq_in_grp * 13 + COALESCE(k1, 11)) % 1500) DAY + INTERVAL (seq_in_grp) DAY
                END::DATE AS v_date,
                -- TIMESTAMP order key
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 1 AND 49 AND seq_in_grp = 4 THEN NULL
                    ELSE TIMESTAMP '2022-06-01 00:00:00' + INTERVAL (row_id * 7 + (seq_in_grp * 11) % 53) SECOND
                END AS v_ts,
                -- VARCHAR order key (unique per group for non-nulls)
                CASE
                    WHEN k1 = 0 THEN NULL
                    WHEN k1 BETWEEN 1 AND 49 AND seq_in_grp = 5 THEN NULL
                    ELSE 'ord_' || LPAD((((seq_in_grp * 43 + COALESCE(k1, 3)) % 997))::VARCHAR, 4, '0')
                         || '_' || LPAD(row_id::VARCHAR, 6, '0')
                END AS v_str,
                -- Intentional tie-breaking columns: many rows share tie_v1, broken uniquely by tie_v2
                CASE
                    WHEN k1 = 0 THEN NULL
                    ELSE ((seq_in_grp % 4) * 10)::INTEGER
                END AS tie_v1,
                (1000000 - row_id)::BIGINT AS tie_v2,
                -- Wide VARCHAR payload (> 80 bytes) to exercise late materialization
                CASE
                    WHEN row_id % 29 = 0 THEN NULL
                    ELSE 'wide_payload_' || LPAD(row_id::VARCHAR, 6, '0') || '_' ||
                         REPEAT('abcdefghij', 6 + (row_id % 4))
                END AS wide_payload
            FROM base
            """
        )
        # Small lookup table for non-StoreScan (join child) ordered DISTINCT ON test.
        con.execute(
            """
            CREATE TABLE d_dim AS
            SELECT (i)::INTEGER AS k1, 'dim_' || LPAD(i::VARCHAR, 4, '0') AS dim_label
            FROM range(250) r(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def test_ordered_distinct_on_argmax_parity(tmp_path: Path) -> None:
    """Ordered DISTINCT ON across types, NULLS FIRST/LAST, ties, filters, and StoreScan/non-StoreScan."""
    device = _require_gpu()
    db_path = _build_distinct_on_db(tmp_path / "distinct_on_argmax.duckdb")

    queries = [
        # 1. INT32: all 4 combinations of ASC/DESC x NULLS FIRST/LAST on unique-per-group + single-NULL groups
        (
            "i32_asc_nulls_last_wide_payload",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i32, row_id, wide_payload
                FROM d_tbl
                WHERE k1 IS NULL OR k1 NOT BETWEEN 50 AND 99 AND k1 != 0
                ORDER BY k1 ASC NULLS LAST, v_i32 ASC NULLS LAST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "i32_asc_nulls_first_wide_payload",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i32, row_id, wide_payload
                FROM d_tbl
                WHERE k1 IS NULL OR k1 NOT BETWEEN 50 AND 99 AND k1 != 0
                ORDER BY k1 ASC NULLS LAST, v_i32 ASC NULLS FIRST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "i32_desc_nulls_last_wide_payload",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i32, row_id, wide_payload
                FROM d_tbl
                WHERE k1 IS NULL OR k1 NOT BETWEEN 50 AND 99 AND k1 != 0
                ORDER BY k1 ASC NULLS LAST, v_i32 DESC NULLS LAST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "i32_desc_nulls_first_wide_payload",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i32, row_id, wide_payload
                FROM d_tbl
                WHERE k1 IS NULL OR k1 NOT BETWEEN 50 AND 99 AND k1 != 0
                ORDER BY k1 ASC NULLS LAST, v_i32 DESC NULLS FIRST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        # 2. All-NULL group (k1=0) + multi-NULL groups (k1 in 50..99): verify exact winning v_i32!
        (
            "i32_all_null_and_multi_null_asc_nulls_last",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i32
                FROM d_tbl
                ORDER BY k1, v_i32 ASC NULLS LAST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "i32_all_null_and_multi_null_asc_nulls_first",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i32
                FROM d_tbl
                ORDER BY k1, v_i32 ASC NULLS FIRST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "i32_all_null_and_multi_null_desc_nulls_last",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i32
                FROM d_tbl
                ORDER BY k1, v_i32 DESC NULLS LAST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "i32_all_null_and_multi_null_desc_nulls_first",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i32
                FROM d_tbl
                ORDER BY k1, v_i32 DESC NULLS FIRST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        # 3. BIGINT order key + filtered StoreScan (`WHERE flag = 1`)
        (
            "i64_filtered_asc_nulls_last",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i64, wide_payload
                FROM d_tbl
                WHERE flag = 1 AND k1 BETWEEN 1 AND 49
                ORDER BY k1, v_i64 ASC NULLS LAST
            ) t ORDER BY k1
            """,
        ),
        (
            "i64_filtered_desc_nulls_first",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_i64, wide_payload
                FROM d_tbl
                WHERE flag = 1 AND k1 BETWEEN 1 AND 49
                ORDER BY k1, v_i64 DESC NULLS FIRST
            ) t ORDER BY k1
            """,
        ),
        # 4. DOUBLE order key with NaN, -inf, +inf, -0.0/+0.0, NULLs
        (
            "f64_asc_nulls_last_special_floats",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_f64
                FROM d_tbl
                ORDER BY k1, v_f64 ASC NULLS LAST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "f64_desc_nulls_first_special_floats",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_f64
                FROM d_tbl
                ORDER BY k1, v_f64 DESC NULLS FIRST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        # 5. DATE & TIMESTAMP order keys
        (
            "date_desc_nulls_last",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_date
                FROM d_tbl
                ORDER BY k1, v_date DESC NULLS LAST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "date_asc_nulls_first",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_date
                FROM d_tbl
                ORDER BY k1, v_date ASC NULLS FIRST
            ) t ORDER BY k1 NULLS LAST
            """,
        ),
        (
            "timestamp_desc_nulls_last_wide",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_ts, row_id, wide_payload
                FROM d_tbl
                WHERE k1 BETWEEN 1 AND 150
                ORDER BY k1, v_ts DESC NULLS LAST
            ) t ORDER BY k1
            """,
        ),
        (
            "timestamp_asc_nulls_first_wide",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_ts, row_id, wide_payload
                FROM d_tbl
                WHERE k1 BETWEEN 1 AND 150
                ORDER BY k1, v_ts ASC NULLS FIRST
            ) t ORDER BY k1
            """,
        ),
        # 6. VARCHAR order key + wide VARCHAR payload
        (
            "varchar_order_asc_nulls_last",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_str, row_id, wide_payload
                FROM d_tbl
                WHERE k1 BETWEEN 1 AND 200
                ORDER BY k1, v_str ASC NULLS LAST
            ) t ORDER BY k1
            """,
        ),
        (
            "varchar_order_desc_nulls_first",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, v_str, row_id, wide_payload
                FROM d_tbl
                WHERE k1 BETWEEN 1 AND 200
                ORDER BY k1, v_str DESC NULLS FIRST
            ) t ORDER BY k1
            """,
        ),
        # 7. Multi-key DISTINCT ON (k1, k2) with filtered input
        (
            "two_key_distinct_on_ts_desc",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1, k2) k1, k2, v_ts, row_id, wide_payload
                FROM d_tbl
                WHERE flag = 1 AND k1 BETWEEN 100 AND 199
                ORDER BY k1, k2, v_ts DESC NULLS LAST
            ) t ORDER BY k1, k2
            """,
        ),
        # 8. CRITICAL TIE-BREAKER SAFETY: ORDER BY k1, tie_v1 ASC, tie_v2 DESC (2 non-key order exprs!)
        #    Single-pass ARG_MIN must NOT drop tie_v2; full tie-break order must match DuckDB CPU 100%!
        (
            "tie_breaker_two_order_cols_preserved",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1) k1, tie_v1, tie_v2, row_id, wide_payload
                FROM d_tbl
                WHERE k1 BETWEEN 100 AND 299
                ORDER BY k1 ASC, tie_v1 ASC NULLS LAST, tie_v2 DESC NULLS LAST
            ) t ORDER BY k1
            """,
        ),
        # 9. Non-StoreScan input (JOIN child -> DeviceTable path TryExecuteOrderedDistinctOnAsArgMinMax)
        (
            "non_storescan_join_child_argmax",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (a.k1) a.k1, d.dim_label, a.v_ts, a.row_id, a.wide_payload
                FROM d_tbl a
                INNER JOIN d_dim d ON a.k1 = d.k1
                WHERE a.flag = 1 AND a.k1 BETWEEN 1 AND 200
                ORDER BY a.k1, a.v_ts DESC NULLS LAST
            ) t ORDER BY k1
            """,
        ),
        # 10. Redundant key-only ORDER BY (0 non-key order expressions) & 0-row filtered input
        (
            "key_only_order_by",
            """
            SELECT * FROM (
                SELECT DISTINCT ON (k1, k2) k1, k2
                FROM d_tbl
                WHERE k1 BETWEEN 1 AND 40
                ORDER BY k1, k2
            ) t ORDER BY k1, k2
            """,
        ),
        (
            "empty_filtered_distinct_on",
            """
            SELECT DISTINCT ON (k1) k1, v_i64, wide_payload
            FROM d_tbl
            WHERE k1 > 999999
            ORDER BY k1, v_i64 DESC NULLS LAST
            """,
        ),
    ]

    _run_both_modes(db_path, device, queries)

    # P2-3 regression: OrderType::ORDER_DEFAULT respects session default_order ('DESC' vs 'ASC').
    default_order_sql = """
        SELECT * FROM (
            SELECT DISTINCT ON (k1) k1, v_i64, row_id, wide_payload
            FROM d_tbl
            WHERE k1 BETWEEN 1 AND 200
            ORDER BY k1, v_i64
        ) t ORDER BY k1
    """
    gpu_con, cpu_con = _open_isolated_pair(db_path, device)
    try:
        cpu_con.execute("SET default_order = 'ASC'")
        asc_ref = cpu_con.execute(default_order_sql).fetchall()
        cpu_con.execute("SET default_order = 'DESC'")
        desc_ref = cpu_con.execute(default_order_sql).fetchall()
        assert asc_ref != desc_ref, "default_order='DESC' must change DISTINCT ON winner"

        gpu_con.execute("SET default_order = 'DESC'")
        for mode_tag, disable_spec in (("default", False), ("disable_spec", True)):
            gpu_con.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            _assert_gpu_parity(
                gpu_con,
                cpu_con,
                default_order_sql,
                label=f"{mode_tag}:p2_3_distinct_on_default_order_desc",
            )
    finally:
        gpu_con.close()
        cpu_con.close()


# =============================================================================
# 2. High-NDV L2-Partitioned Dedup HashSet (> 300K Distinct Build Keys)
# =============================================================================


def _build_high_ndv_semi_anti_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # 360,000 build rows with > 310,000 distinct keys (exceeds old 131K single-table cap!),
        # including duplicate rows, 0 keys, negative keys, NULLs, -0.0/+0.0/NaN, and VARCHARs.
        con.execute(
            """
            CREATE TABLE b_high AS
            SELECT
                i::BIGINT AS row_id,
                CASE
                    WHEN i % 997 = 0 THEN NULL
                    WHEN i < 310000 THEN (i - 5000)::BIGINT
                    ELSE ((i - 310000) * 3 - 5000)::BIGINT
                END AS k_i64,
                CASE
                    WHEN i % 991 = 0 THEN NULL
                    WHEN i < 310000 THEN (i - 5000)::INTEGER
                    ELSE ((i - 310000) * 3 - 5000)::INTEGER
                END AS k_i32,
                CASE
                    WHEN i % 1009 = 0 THEN NULL
                    ELSE ((i % 310000) // 100)::INTEGER
                END AS k_p0,
                CASE
                    WHEN i % 1013 = 0 THEN NULL
                    ELSE ((i % 310000) % 100)::INTEGER
                END AS k_p1,
                CASE
                    WHEN i % 1019 = 0 THEN NULL
                    WHEN i < 310000 THEN (i * 1000003)::BIGINT
                    ELSE ((i - 310000) * 1000003)::BIGINT
                END AS k_w0,
                CASE
                    WHEN i % 1021 = 0 THEN NULL
                    WHEN i < 310000 THEN (i * 7 + 13)::BIGINT
                    ELSE ((i - 310000) * 7 + 13)::BIGINT
                END AS k_w1,
                CASE
                    WHEN i % 997 = 0 THEN NULL
                    WHEN i = 1 THEN -0.0::DOUBLE
                    WHEN i = 2 THEN CAST('NaN' AS DOUBLE)
                    WHEN i < 310000 THEN (i - 5000)::DOUBLE * 0.5
                    ELSE ((i - 310000) * 3 - 5000)::DOUBLE * 0.5
                END AS k_f64,
                CASE
                    WHEN i % 997 = 0 THEN NULL
                    WHEN i = 3 THEN ''
                    WHEN i < 310000 THEN
                        CASE WHEN i % 4 = 0
                             THEN 'long_key_prefix_' || LPAD(i::VARCHAR, 7, '0') || '_suffix_abcdef'
                             ELSE 'k_' || i::VARCHAR
                        END
                    ELSE
                        CASE WHEN (i - 310000) % 4 = 0
                             THEN 'long_key_prefix_' || LPAD((i - 310000)::VARCHAR, 7, '0') || '_suffix_abcdef'
                             ELSE 'k_' || (i - 310000)::VARCHAR
                        END
                END AS k_str
            FROM range(360000) r(i)
            """
        )
        # Non-null variant of high-NDV build for clean NOT IN (MARK) non-null vs null-build tests.
        con.execute(
            """
            CREATE TABLE b_high_nonnull AS
            SELECT k_i64, k_i32, k_f64, k_str
            FROM b_high
            WHERE k_i64 IS NOT NULL AND k_i32 IS NOT NULL AND k_f64 IS NOT NULL AND k_str IS NOT NULL
            """
        )
        # 420,000 probe rows with partial overlap (~60% match, ~40% miss), 0, -0.0/+0.0/NaN, NULLs.
        con.execute(
            """
            CREATE TABLE p_high AS
            SELECT
                i::BIGINT AS pid,
                (i % 4 != 0)::INTEGER AS p_flag,
                CASE
                    WHEN i % 887 = 0 THEN NULL
                    WHEN i % 2 = 0 THEN ((i // 2) * 2 - 5000)::BIGINT
                    ELSE (400000 + i)::BIGINT
                END AS k_i64,
                CASE
                    WHEN i % 883 = 0 THEN NULL
                    WHEN i % 2 = 0 THEN ((i // 2) * 2 - 5000)::INTEGER
                    ELSE (400000 + i)::INTEGER
                END AS k_i32,
                CASE
                    WHEN i % 881 = 0 THEN NULL
                    WHEN i < 300000 THEN (i // 100)::INTEGER
                    ELSE (5000 + (i % 4000))::INTEGER
                END AS k_p0,
                CASE
                    WHEN i % 877 = 0 THEN NULL
                    WHEN i < 300000 THEN (i % 100)::INTEGER
                    ELSE (i % 100)::INTEGER
                END AS k_p1,
                CASE
                    WHEN i % 863 = 0 THEN NULL
                    WHEN i % 3 != 0 THEN ((i % 350000) * 1000003)::BIGINT
                    ELSE ((400000 + i) * 1000003)::BIGINT
                END AS k_w0,
                CASE
                    WHEN i % 859 = 0 THEN NULL
                    WHEN i % 3 != 0 THEN ((i % 350000) * 7 + 13)::BIGINT
                    ELSE ((400000 + i) * 7 + 13)::BIGINT
                END AS k_w1,
                CASE
                    WHEN i % 887 = 0 THEN NULL
                    WHEN i = 1 THEN 0.0::DOUBLE
                    WHEN i = 2 THEN -0.0::DOUBLE
                    WHEN i = 3 THEN CAST('NaN' AS DOUBLE)
                    WHEN i % 2 = 0 THEN ((i // 2) * 2 - 5000)::DOUBLE * 0.5
                    ELSE (400000 + i)::DOUBLE * 0.5
                END AS k_f64,
                CASE
                    WHEN i % 887 = 0 THEN NULL
                    WHEN i = 4 THEN ''
                    WHEN i < 240000 THEN
                        CASE WHEN i % 4 = 0
                             THEN 'long_key_prefix_' || LPAD(i::VARCHAR, 7, '0') || '_suffix_abcdef'
                             ELSE 'k_' || i::VARCHAR
                        END
                    ELSE 'miss_' || i::VARCHAR
                END AS k_str,
                ((i * 17) % 1000)::BIGINT AS metric
            FROM range(420000) r(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def test_high_ndv_partitioned_dedup_semi_anti_mark_parity(tmp_path: Path) -> None:
    """High-NDV (> 300K distinct keys) SEMI, ANTI, and MARK joins across BIGINT/INT32/DOUBLE/2-key/VARCHAR."""
    device = _require_gpu()
    db_path = _build_high_ndv_semi_anti_db(tmp_path / "high_ndv_semi_anti.duckdb")

    queries = [
        # 1. BIGINT high-NDV: EXISTS (SEMI), NOT EXISTS (ANTI), filtered probe (bitmask aliasing!)
        (
            "bigint_high_ndv_semi_exists",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm, MIN(pid) AS mn, MAX(pid) AS mx
            FROM p_high p
            WHERE EXISTS (SELECT 1 FROM b_high b WHERE b.k_i64 = p.k_i64)
            """,
        ),
        (
            "bigint_high_ndv_anti_not_exists",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm, MIN(pid) AS mn, MAX(pid) AS mx
            FROM p_high p
            WHERE NOT EXISTS (SELECT 1 FROM b_high b WHERE b.k_i64 = p.k_i64)
            """,
        ),
        (
            "bigint_high_ndv_filtered_probe_semi",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE p.p_flag = 1
              AND EXISTS (SELECT 1 FROM b_high b WHERE b.k_i64 = p.k_i64)
            """,
        ),
        (
            "bigint_high_ndv_filtered_probe_anti",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE p.p_flag = 1
              AND NOT EXISTS (SELECT 1 FROM b_high b WHERE b.k_i64 = p.k_i64)
            """,
        ),
        # 2. BIGINT MARK joins: IN & NOT IN with NULLs in build vs non-null build (SQL 3-valued logic!)
        (
            "bigint_high_ndv_in_with_nulls",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE p.k_i64 IN (SELECT b.k_i64 FROM b_high b)
            """,
        ),
        (
            "bigint_high_ndv_not_in_build_has_null",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE p.k_i64 NOT IN (SELECT b.k_i64 FROM b_high b)
            """,
        ),
        (
            "bigint_high_ndv_not_in_build_nonnull",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE p.k_i64 NOT IN (SELECT b.k_i64 FROM b_high_nonnull b)
            """,
        ),
        (
            "bigint_high_ndv_mark_projection_3vl",
            """
            SELECT
                COUNT(*) AS tot,
                SUM(CASE WHEN (p.k_i64 IN (SELECT b.k_i64 FROM b_high b)) IS TRUE THEN 1 ELSE 0 END) AS t_cnt,
                SUM(CASE WHEN (p.k_i64 IN (SELECT b.k_i64 FROM b_high b)) IS FALSE THEN 1 ELSE 0 END) AS f_cnt,
                SUM(CASE WHEN (p.k_i64 IN (SELECT b.k_i64 FROM b_high b)) IS NULL THEN 1 ELSE 0 END) AS n_cnt
            FROM p_high p
            """,
        ),
        # 3. INT32 high-NDV SEMI / ANTI
        (
            "int32_high_ndv_semi_and_anti",
            """
            SELECT
                (SELECT COUNT(*) FROM p_high p WHERE EXISTS (SELECT 1 FROM b_high b WHERE b.k_i32 = p.k_i32)) AS semi_cnt,
                (SELECT COUNT(*) FROM p_high p WHERE NOT EXISTS (SELECT 1 FROM b_high b WHERE b.k_i32 = p.k_i32)) AS anti_cnt
            """,
        ),
        # 4. DOUBLE high-NDV with -0.0, +0.0, NaN, and NULLs (verifies DuckDB 1.3.0 total-order equality!)
        (
            "double_high_ndv_semi_nan_negzero",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm,
                   SUM(CASE WHEN p.pid IN (1, 2, 3) THEN 1 ELSE 0 END) AS special_hits
            FROM p_high p
            WHERE EXISTS (SELECT 1 FROM b_high b WHERE b.k_f64 = p.k_f64)
            """,
        ),
        (
            "double_high_ndv_anti_nan_negzero",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm,
                   SUM(CASE WHEN p.pid IN (1, 2, 3) THEN 1 ELSE 0 END) AS special_hits
            FROM p_high p
            WHERE NOT EXISTS (SELECT 1 FROM b_high b WHERE b.k_f64 = p.k_f64)
            """,
        ),
        (
            "double_high_ndv_mark_not_in_nonnull",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE p.k_f64 NOT IN (SELECT b.k_f64 FROM b_high_nonnull b)
            """,
        ),
        # 5. 2-key packed 64-bit (INT32, INT32) & 2-key 128-bit (BIGINT, BIGINT) high-NDV SEMI / ANTI
        (
            "two_key_packed64_semi",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE EXISTS (SELECT 1 FROM b_high b WHERE b.k_p0 = p.k_p0 AND b.k_p1 = p.k_p1)
            """,
        ),
        (
            "two_key_packed64_anti",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE NOT EXISTS (SELECT 1 FROM b_high b WHERE b.k_p0 = p.k_p0 AND b.k_p1 = p.k_p1)
            """,
        ),
        (
            "two_key_128bit_semi",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE EXISTS (SELECT 1 FROM b_high b WHERE b.k_w0 = p.k_w0 AND b.k_w1 = p.k_w1)
            """,
        ),
        (
            "two_key_128bit_anti",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE NOT EXISTS (SELECT 1 FROM b_high b WHERE b.k_w0 = p.k_w0 AND b.k_w1 = p.k_w1)
            """,
        ),
        # 6. VARCHAR high-NDV (> 310K distinct strings, empty string, short & long strings, NULLs!)
        (
            "varchar_high_ndv_semi_exists",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm,
                   SUM(CASE WHEN p.pid = 4 THEN 1 ELSE 0 END) AS empty_str_hit
            FROM p_high p
            WHERE EXISTS (SELECT 1 FROM b_high b WHERE b.k_str = p.k_str)
            """,
        ),
        (
            "varchar_high_ndv_anti_not_exists",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm,
                   SUM(CASE WHEN p.pid = 4 THEN 1 ELSE 0 END) AS empty_str_hit
            FROM p_high p
            WHERE NOT EXISTS (SELECT 1 FROM b_high b WHERE b.k_str = p.k_str)
            """,
        ),
        (
            "varchar_high_ndv_filtered_probe_anti",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE p.p_flag = 1
              AND NOT EXISTS (SELECT 1 FROM b_high b WHERE b.k_str = p.k_str)
            """,
        ),
        (
            "varchar_high_ndv_not_in_nonnull",
            """
            SELECT COUNT(*) AS cnt, SUM(metric) AS sm
            FROM p_high p
            WHERE p.k_str NOT IN (SELECT b.k_str FROM b_high_nonnull b)
            """,
        ),
    ]

    _run_both_modes(db_path, device, queries)


# =============================================================================
# 3. Filtered Self-Join SIP Bloom Pushdown & ANTI Join Bloom Fast-Pass
# =============================================================================


def _build_self_join_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # 120,000 rows:
        # - flag = 1 on ~10% of rows (~12,000 rows > 4,096 J1 threshold, well below 0.7 * 120,000!)
        # - sparse_flag = 1 on ~8% of rows with disjoint key subset (strong Bloom selectivity!)
        # - NULL keys on ~2% of rows
        # - all_null_flag = 1 only on rows where k_i64 IS NULL (all-NULL build ANTI test!)
        con.execute(
            """
            CREATE TABLE sj_t AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i % 50 = 0 THEN NULL
                    WHEN i < 12000 THEN (i % 6000)::BIGINT
                    ELSE (6000 + (i % 90000))::BIGINT
                END AS k_i64,
                CASE
                    WHEN i % 53 = 0 THEN NULL
                    WHEN i < 12000 THEN 's_' || LPAD((i % 5000)::VARCHAR, 5, '0')
                    ELSE 'p_' || LPAD((i % 80000)::VARCHAR, 6, '0')
                END AS k_str,
                (i < 12000 AND i % 50 != 0)::INTEGER AS flag,
                (i >= 100000 AND i < 110000)::INTEGER AS mid_flag,
                (i % 50 = 0)::INTEGER AS all_null_flag,
                ((i * 13) % 500)::BIGINT AS val
            FROM range(120000) r(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def test_filtered_self_join_sip_and_anti_bloom_parity(tmp_path: Path) -> None:
    """Filtered self-joins (INNER/SEMI/ANTI, both sides, DISTINCT/AGG build, residual ANTI, all-NULL ANTI)."""
    device = _require_gpu()
    db_path = _build_self_join_db(tmp_path / "self_join_sip_anti.duckdb")

    queries = [
        # 1. Filtered INNER self-join: filter on RHS (`t2.flag = 1`)
        (
            "self_join_inner_rhs_filtered",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val + t2.val) AS sv
            FROM sj_t t1
            INNER JOIN sj_t t2 ON t1.k_i64 = t2.k_i64
            WHERE t2.flag = 1
            """,
        ),
        # 2. Filtered INNER self-join: filter on LHS (`t1.flag = 1`) -> tests build/probe side selection!
        (
            "self_join_inner_lhs_filtered",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val + t2.val) AS sv
            FROM sj_t t1
            INNER JOIN sj_t t2 ON t1.k_i64 = t2.k_i64
            WHERE t1.flag = 1
            """,
        ),
        # 3. Reduced self-join with DISTINCT / GROUP BY on build side
        (
            "self_join_inner_distinct_reduced_build",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val) AS sv
            FROM sj_t t1
            INNER JOIN (
                SELECT DISTINCT k_i64 FROM sj_t WHERE mid_flag = 1
            ) t2 ON t1.k_i64 = t2.k_i64
            """,
        ),
        # 4. Filtered SEMI self-join (BIGINT & VARCHAR)
        (
            "self_join_semi_filtered_bigint",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val) AS sv
            FROM sj_t t1
            WHERE EXISTS (
                SELECT 1 FROM sj_t t2 WHERE t2.k_i64 = t1.k_i64 AND t2.flag = 1
            )
            """,
        ),
        (
            "self_join_semi_filtered_varchar",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val) AS sv
            FROM sj_t t1
            WHERE EXISTS (
                SELECT 1 FROM sj_t t2 WHERE t2.k_str = t1.k_str AND t2.flag = 1
            )
            """,
        ),
        # 5. Filtered ANTI self-join (BIGINT & VARCHAR) -> exercises ANTI Bloom fast-accept pass!
        (
            "self_join_anti_filtered_bigint",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val) AS sv, MIN(t1.id) AS mn, MAX(t1.id) AS mx
            FROM sj_t t1
            WHERE NOT EXISTS (
                SELECT 1 FROM sj_t t2 WHERE t2.k_i64 = t1.k_i64 AND t2.flag = 1
            )
            """,
        ),
        (
            "self_join_anti_filtered_varchar",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val) AS sv
            FROM sj_t t1
            WHERE NOT EXISTS (
                SELECT 1 FROM sj_t t2 WHERE t2.k_str = t1.k_str AND t2.flag = 1
            )
            """,
        ),
        # 6. ANTI self-join with inequality/residual predicate -> exercises join_probe_core inline ANTI Bloom!
        (
            "self_join_anti_with_inequality_residual",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val) AS sv
            FROM sj_t t1
            WHERE NOT EXISTS (
                SELECT 1 FROM sj_t t2
                WHERE t2.k_i64 = t1.k_i64 AND t2.flag = 1 AND t1.val > t2.val
            )
            """,
        ),
        # 7. ANTI self-join with filtered probe AND filtered build (exercises bitmask + Bloom fast-accept!)
        (
            "self_join_anti_both_filtered",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val) AS sv
            FROM sj_t t1
            WHERE t1.val >= 100
              AND NOT EXISTS (
                  SELECT 1 FROM sj_t t2 WHERE t2.k_i64 = t1.k_i64 AND t2.mid_flag = 1
              )
            """,
        ),
        # 8. ANTI self-join where build has ONLY NULL keys (100% of probe rows MUST survive!)
        (
            "self_join_anti_all_null_build",
            """
            SELECT COUNT(*) AS cnt, SUM(t1.val) AS sv
            FROM sj_t t1
            WHERE NOT EXISTS (
                SELECT 1 FROM sj_t t2 WHERE t2.k_i64 = t1.k_i64 AND t2.all_null_flag = 1
            )
            """,
        ),
    ]

    _run_both_modes(db_path, device, queries)
