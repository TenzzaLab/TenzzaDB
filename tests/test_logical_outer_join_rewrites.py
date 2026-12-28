# SPDX-License-Identifier: Apache-2.0
"""End-to-end differential DuckDB 1.3.0 parity & white-box optimizer suite for
universal outer-join logical algebra rules:
  1. LeftJoinIsNullToAnti:
       FILTER(b_eq_key IS NULL [AND a_only_preds...]) over LEFT OUTER JOIN(A, B)
       -> ANTI JOIN(A, B) when b_eq_key participates in COMPARE_EQUAL (`=`)
       and zero B bindings are referenced above FILTER.
  2. PushJoinBelowOuterJoin:
       Preserved-side INNER / SEMI / ANTI join pushdown below LEFT / RIGHT / SEMI / ANTI
       when upper join predicates reference only A and C (zero B refs) and cardinality /
       selectivity guards prevent many-to-many blowup.

Verifies exact DuckDB 1.3.0 parity, cpu_fallback_executions == 0, 0 evictions,
VerifyLogicalPlanInvariants enabled, and EXPLAIN fired_rules in BOTH DS=0 and DS=1.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip|metal):(\d+)", raw)
        if m:
            if raw.startswith("cuda:"):
                return f"cuda:{m.group(1)}"
            if raw.startswith("metal:"):
                return f"metal:{m.group(1)}"
            return f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="End-to-end outer-join logical rewrite parity suite requires a GPU",
)


def build_outer_join_test_db(db_path: Path) -> None:
    """Populate deterministic tables covering NULL keys, duplicates, empty tables,
    selective dimensions, expanding many-to-many joins, and nullable non-key payloads."""
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # Left/fact table: 40,000 rows including NULL k1, duplicate k1, NULL k2, wide values.
        con.execute(
            """
            CREATE TABLE oj_fact AS
            SELECT
                i::INTEGER AS id,
                CASE
                    WHEN i % 500 = 0 THEN NULL::INTEGER
                    WHEN i % 7 = 0 THEN (i - (i % 14))::INTEGER
                    ELSE i::INTEGER
                END AS k1,
                CASE
                    WHEN i % 500 = 0 THEN NULL::BIGINT
                    ELSE i::BIGINT
                END AS k1_big,
                CASE
                    WHEN i % 400 = 1 THEN NULL::INTEGER
                    ELSE (i % 200)::INTEGER
                END AS k2,
                ((i // 7) % 25)::INTEGER AS k3,
                ((i * 13) % 1000 - 200)::BIGINT AS val
            FROM range(40000) t(i)
            """
        )

        # Right table: 8,000 rows including NULL rk1 (multiple!), duplicate rk1, and NULL rval on
        # matched non-NULL rk1 rows so non-key IS NULL and IS NOT DISTINCT FROM diverge cleanly
        # from ANTI JOIN if mishandled.
        con.execute(
            """
            CREATE TABLE oj_right AS
            SELECT
                CASE
                    WHEN i < 3 THEN NULL::INTEGER
                    WHEN i % 11 = 0 THEN ((i - 1) * 3)::INTEGER
                    ELSE (i * 3)::INTEGER
                END AS rk1,
                CASE
                    WHEN i < 3 THEN NULL::INTEGER
                    ELSE ((i * 3) % 200)::INTEGER
                END AS rk2,
                CASE
                    WHEN i % 10 = 0 THEN NULL::BIGINT
                    ELSE ((i * 7) % 900 - 150)::BIGINT
                END AS rval
            FROM range(8000) t(i)
            """
        )

        # Selective dimension 1 (200 rows; d1f = 1 selects ~20 rows -> 10% selectivity).
        con.execute(
            """
            CREATE TABLE oj_dim1 AS
            SELECT
                i::INTEGER AS d1k,
                (i % 10)::INTEGER AS d1f,
                (i * 11)::INTEGER AS d1p
            FROM range(200) t(i)
            """
        )

        # Selective dimension 2 (25 rows; d2f = 2 selects ~5 rows -> 20% selectivity).
        con.execute(
            """
            CREATE TABLE oj_dim2 AS
            SELECT
                i::INTEGER AS d2k,
                (i % 5)::INTEGER AS d2f,
                (i * 17)::INTEGER AS d2p
            FROM range(25) t(i)
            """
        )

        # Expanding dimension with duplicate join keys (many-to-many blowup guard test).
        con.execute(
            """
            CREATE TABLE oj_dup_c AS
            SELECT
                (i % 50)::INTEGER AS ck,
                i::INTEGER AS cextra
            FROM range(2500) t(i)
            """
        )

        # Empty left and empty right tables.
        con.execute(
            """
            CREATE TABLE oj_empty_l (
                id INTEGER,
                k1 INTEGER,
                k2 INTEGER,
                val BIGINT
            )
            """
        )
        con.execute(
            """
            CREATE TABLE oj_empty_r (
                rk1 INTEGER,
                rk2 INTEGER,
                rval BIGINT
            )
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


# Each tuple: (name, sql, expected_fired_rules, forbidden_fired_rules)
OUTER_JOIN_REWRITE_CASES: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
    # --- Rule 1: LeftJoinIsNullToAnti positive cases ---
    (
        "anti_basic_null_and_dups",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val,
               COUNT(f.k1)::BIGINT AS non_null_k1
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        WHERE r.rk1 IS NULL
        """,
        ("LeftJoinIsNullToAnti",),
        (),
    ),
    (
        "anti_with_residual_predicate",
        """
        SELECT f.k3, COUNT(*)::BIGINT AS cnt, SUM(f.val)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1 AND f.val > r.rval
        WHERE r.rk1 IS NULL
        GROUP BY f.k3
        ORDER BY f.k3
        """,
        ("LeftJoinIsNullToAnti",),
        (),
    ),
    (
        "anti_composite_keys_and_extra_left_filter",
        """
        SELECT f.k3, COUNT(*)::BIGINT AS cnt, SUM(f.val)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1 AND f.k2 = r.rk2
        WHERE r.rk1 IS NULL AND f.val > 50
        GROUP BY f.k3
        ORDER BY f.k3
        """,
        ("LeftJoinIsNullToAnti",),
        (),
    ),
    (
        "anti_implicit_cast_key",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1_big = r.rk1
        WHERE r.rk1 IS NULL
        """,
        ("LeftJoinIsNullToAnti",),
        (),
    ),
    (
        "anti_empty_right_table",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_empty_r r ON f.k1 = r.rk1
        WHERE r.rk1 IS NULL
        """,
        ("LeftJoinIsNullToAnti",),
        (),
    ),
    (
        "anti_empty_left_table",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_empty_l f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        WHERE r.rk1 IS NULL
        """,
        (),
        (),
    ),
    (
        "anti_filtered_empty_left_table",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        WHERE r.rk1 IS NULL AND f.val > 999999
        """,
        ("LeftJoinIsNullToAnti",),
        (),
    ),
    (
        "anti_runtime_empty_left_and_right_subquery",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM (SELECT * FROM oj_fact WHERE (val % 1000) = 999) f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        WHERE r.rk1 IS NULL
        """,
        ("LeftJoinIsNullToAnti",),
        (),
    ),
    (
        "anti_runtime_empty_right_subquery",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN (SELECT * FROM oj_right WHERE (rval % 1000) = 999) r ON f.k1 = r.rk1
        WHERE r.rk1 IS NULL
        """,
        ("LeftJoinIsNullToAnti",),
        (),
    ),
    # --- Rule 2: PushJoinBelowOuterJoin positive cases ---
    (
        "push_inner_below_left_single",
        """
        SELECT d1.d1p, COUNT(*)::BIGINT AS cnt,
               SUM(f.val)::BIGINT AS s_val, COALESCE(SUM(r.rval), 0)::BIGINT AS s_rval
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        INNER JOIN oj_dim1 d1 ON f.k2 = d1.d1k
        WHERE d1.d1f = 1
        GROUP BY d1.d1p
        ORDER BY d1.d1p
        """,
        ("PushJoinBelowOuterJoin",),
        (),
    ),
    (
        "push_inner_below_left_multiway_chain",
        """
        SELECT d1.d1p, d2.d2p, COUNT(*)::BIGINT AS cnt,
               SUM(f.val)::BIGINT AS s_val, COALESCE(SUM(r.rval), 0)::BIGINT AS s_rval
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        INNER JOIN oj_dim1 d1 ON f.k2 = d1.d1k
        INNER JOIN oj_dim2 d2 ON f.k3 = d2.d2k
        WHERE d1.d1f = 1 AND d2.d2f = 2
        GROUP BY d1.d1p, d2.d2p
        ORDER BY d1.d1p, d2.d2p
        """,
        ("PushJoinBelowOuterJoin",),
        (),
    ),
    (
        "push_inner_below_left_symmetric_cte",
        """
        WITH lr AS (
            SELECT f.id, f.k2, f.val, r.rval
            FROM oj_fact f
            LEFT JOIN oj_right r ON f.k1 = r.rk1
        )
        SELECT d1.d1p, COUNT(*)::BIGINT AS cnt,
               SUM(lr.val)::BIGINT AS s_val, COALESCE(SUM(lr.rval), 0)::BIGINT AS s_rval
        FROM oj_dim1 d1
        INNER JOIN lr ON d1.d1k = lr.k2
        WHERE d1.d1f = 3
        GROUP BY d1.d1p
        ORDER BY d1.d1p
        """,
        ("PushJoinBelowOuterJoin",),
        (),
    ),
    (
        "push_semi_below_left",
        """
        SELECT f.k3, COUNT(*)::BIGINT AS cnt,
               SUM(f.val)::BIGINT AS s_val, COALESCE(SUM(r.rval), 0)::BIGINT AS s_rval
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        WHERE f.k2 IN (SELECT d1k FROM oj_dim1 WHERE d1f = 1)
        GROUP BY f.k3
        ORDER BY f.k3
        """,
        ("PushJoinBelowOuterJoin",),
        (),
    ),
    (
        "push_inner_below_left_with_residual",
        """
        SELECT d1.d1p, COUNT(*)::BIGINT AS cnt,
               SUM(f.val)::BIGINT AS s_val, COALESCE(SUM(r.rval), 0)::BIGINT AS s_rval
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1 AND f.val > r.rval
        INNER JOIN oj_dim1 d1 ON f.k2 = d1.d1k
        WHERE d1.d1f = 2
        GROUP BY d1.d1p
        ORDER BY d1.d1p
        """,
        ("PushJoinBelowOuterJoin",),
        (),
    ),
    # --- Combined Cascade: Rule 1 (LEFT->ANTI) + Rule 2 (INNER pushed below ANTI) ---
    (
        "cascade_anti_plus_multiway_inner",
        """
        SELECT d1.d1p, d2.d2p, COUNT(*)::BIGINT AS cnt, SUM(f.val)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1 AND f.k2 = r.rk2
        INNER JOIN oj_dim1 d1 ON f.k2 = d1.d1k
        INNER JOIN oj_dim2 d2 ON f.k3 = d2.d2k
        WHERE r.rk1 IS NULL AND d1.d1f = 1 AND d2.d2f = 2
        GROUP BY d1.d1p, d2.d2p
        ORDER BY d1.d1p, d2.d2p
        """,
        ("LeftJoinIsNullToAnti", "PushJoinBelowOuterJoin"),
        (),
    ),
    # --- Negative / Fail-Closed Guard Cases (MUST NOT rewrite + exact parity!) ---
    (
        "neg_coalesce_rhs_above_filter_blocks_anti",
        """
        SELECT COUNT(*)::BIGINT AS cnt, SUM(COALESCE(r.rval, 7))::BIGINT AS s_coal
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        WHERE r.rk1 IS NULL
        """,
        (),
        ("LeftJoinIsNullToAnti",),
    ),
    (
        "neg_is_not_distinct_from_blocks_anti",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 IS NOT DISTINCT FROM r.rk1
        WHERE r.rk1 IS NULL
        """,
        (),
        ("LeftJoinIsNullToAnti",),
    ),
    (
        "neg_non_key_rhs_is_null_blocks_anti",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        WHERE r.rval IS NULL
        """,
        (),
        ("LeftJoinIsNullToAnti",),
    ),
    (
        "neg_or_filter_blocks_anti",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        WHERE r.rk1 IS NULL OR f.k3 = 0
        """,
        (),
        ("LeftJoinIsNullToAnti",),
    ),
    (
        "neg_upper_inner_refs_rhs_via_coalesce_blocks_push",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM oj_fact f
        LEFT JOIN oj_right r ON f.k1 = r.rk1
        INNER JOIN oj_dim1 d1 ON COALESCE(r.rk2, 1) = d1.d1k
        WHERE d1.d1f = 1
        """,
        (),
        ("PushJoinBelowOuterJoin",),
    ),
    (
        "neg_many_to_many_expansion_blocks_push",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM (SELECT * FROM oj_fact WHERE id < 2000) f
        LEFT JOIN (SELECT * FROM oj_right WHERE rk1 < 4000) r ON f.k1 = r.rk1
        INNER JOIN oj_dup_c c ON f.k2 = c.ck
        """,
        (),
        ("PushJoinBelowOuterJoin",),
    ),
    (
        "neg_full_outer_join_blocks_push",
        """
        SELECT COUNT(*)::BIGINT AS cnt, COALESCE(SUM(f.val), 0)::BIGINT AS s_val
        FROM (SELECT * FROM oj_fact WHERE id < 4000) f
        FULL OUTER JOIN (SELECT * FROM oj_right WHERE rk1 < 6000) r ON f.k1 = r.rk1
        INNER JOIN oj_dim1 d1 ON f.k2 = d1.d1k
        WHERE d1.d1f = 1
        """,
        (),
        ("PushJoinBelowOuterJoin",),
    ),
]


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]}\nexpected={expected[:10]}"
    )
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for ci, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                    f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


@pytest.fixture(scope="module")
def outer_join_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("outer_join_rewrites") / "outer_join_rewrites.duckdb"
    build_outer_join_test_db(db_path)
    return db_path


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_logical_outer_join_rewrites_parity_and_firing(
    outer_join_db: Path,
    disable_spec: bool,
) -> None:
    oracle = duckdb.connect(str(outer_join_db), read_only=True, config={"threads": "2"})
    try:
        expected_map = {
            name: oracle.execute(sql).fetchall()
            for name, sql, _, _ in OUTER_JOIN_REWRITE_CASES
        }
    finally:
        oracle.close()

    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(outer_join_db),
        mode="gpu",
        device=device,
        require_native=True,
        read_only=True,
        cpu_threads=2,
    )
    try:
        con_gpu.execute("SET tenzza_verify_plan_invariants = true")
        con_gpu.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        con_gpu.execute("SET explain_output = 'all'")

        ev_before = int(tenzza.storage_stats(con_gpu).get("eviction_count", 0))
        for name, sql, expected_rules, forbidden_rules in OUTER_JOIN_REWRITE_CASES:
            tag = f"{name}[{'DS1' if disable_spec else 'DS0'}]"

            # 1. White-box EXPLAIN check of fired_rules (both DS=0 and DS=1 run universal rules).
            explain_rows = con_gpu.execute("EXPLAIN (FORMAT JSON) " + sql).fetchall()
            logical_opt_text = "\n".join(
                str(val) for key, val in explain_rows if key == "logical_opt"
            )
            assert logical_opt_text, f"{tag}: missing logical_opt in EXPLAIN"
            for rname in expected_rules:
                assert rname in logical_opt_text, (
                    f"{tag}: expected rule {rname} to fire in logical_opt:\n{logical_opt_text}"
                )
            for rname in forbidden_rules:
                assert rname not in logical_opt_text, (
                    f"{tag}: rule {rname} MUST NOT fire in logical_opt:\n{logical_opt_text}"
                )

            # 2. Native GPU execution + exact DuckDB 1.3.0 parity + 0 fallback + 0 evictions.
            actual = con_gpu.execute(sql).fetchall()
            st = tenzza.status(con_gpu)
            ev_after = int(tenzza.storage_stats(con_gpu).get("eviction_count", 0))
            assert st.get("selected_engine") == "tenzza", f"{tag}: {st}"
            assert st.get("support_code") == "SUPPORTED", f"{tag}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{tag}: {st}"
            assert ev_after == ev_before, f"{tag}: evictions {ev_before} -> {ev_after}"
            _assert_rows_equal(actual, expected_map[name], tag)
    finally:
        con_gpu.close()
