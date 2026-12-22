# SPDX-License-Identifier: Apache-2.0
"""SIP Bloom Barriers, Empty-String vs NULL Validity Matrix, and Metamorphic Oracle.

Covers Codex Audit Rank #3:
  1. Empty-string "" vs NULL validity preservation matrix across DuckDB native,
     `.tzdb` (LOCAL_DICT + ALL_NULL RG + flat encodings), and Local Parquet:
     LOWER, UPPER, TRIM, LTRIM, RTRIM, LEFT(s, 0), RIGHT(s, 0),
     SUBSTRING(s, 999, 5), REPLACE(s, 'a', '') on "", "   ", "a", "  AbC  ",
     "café", and NULL — both pre-grouping `(rid, out IS NULL, STRLEN(out), out)`
     (DuckDB byte/octet length) and in `GROUP BY out`, across BOTH default GPU and
     `SET tenzza_disable_specializations = true`.
  2. SIP Bloom multi-consumer & barrier metamorphic oracle:
     - Multi-consumer MATERIALIZED CTE and UNION ALL with disjoint join predicates
       AND reversed consumer evaluation order (unfiltered reader before AND after
       filtered join consumer).
     - Star-join with TOP_N, LIMIT, WINDOW, DISTINCT ON, and SET_OP barriers
       inside the probe subtree, asserting exact DuckDB CPU parity and positive
       native GPU execution.
  3. Metamorphic NoREC and TLP (Ternary Logic Partitioning) checks across
     NaN, NULL, "", pre-1970 negative timestamps, leap days, INT64_MIN/MAX,
     and DECIMAL(38, 6).
"""

from __future__ import annotations

import math
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import read_status, sql_quote_path  # noqa: E402

STRING_MATRIX_ROWS = 4096
STRING_RG_SIZE = 1024

# Probe row count MUST exceed kLiveSipMinRows (32,768) so live Join SIP Bloom
# construction and scan pushdown are actively exercised on GPU.
SIP_FACT_ROWS = 49_152

EMPTY_STRING_FUNCTIONS: tuple[tuple[str, str], ...] = (
    ("lower", "LOWER({col})"),
    ("upper", "UPPER({col})"),
    ("trim", "TRIM({col})"),
    ("ltrim", "LTRIM({col})"),
    ("rtrim", "RTRIM({col})"),
    ("left_0", "LEFT({col}, 0)"),
    ("right_0", "RIGHT({col}, 0)"),
    ("substr_oob", "SUBSTRING({col}, 999, 5)"),
    ("replace_to_empty", "REPLACE({col}, 'a', '')"),
)

# Multi-RG table exposing 3 distinct .tzdb string storage encodings simultaneously:
#   - s_local_dict: low-cardinality 6-value vocabulary -> LOCAL_DICT in every RG
#   - s_all_null_rg: RG 0 and RG 2 are ALL_NULL; RG 1 is LOCAL_DICT; RG 3 is flat + 6 tokens
#   - s_flat: >900 distinct strings per 1024-row RG -> flat raw VARCHAR + all 6 tokens
STRING_MATRIX_SQL = f"""
SELECT
    i::BIGINT AS rid,
    CASE (i % 6)
        WHEN 0 THEN ''
        WHEN 1 THEN '   '
        WHEN 2 THEN 'a'
        WHEN 3 THEN '  AbC  '
        WHEN 4 THEN 'café'
        ELSE NULL
    END AS s_local_dict,
    CASE
        WHEN i < 1024 THEN CAST(NULL AS VARCHAR)
        WHEN i < 2048 THEN
            CASE (i % 6)
                WHEN 0 THEN ''
                WHEN 1 THEN '   '
                WHEN 2 THEN 'a'
                WHEN 3 THEN '  AbC  '
                WHEN 4 THEN 'café'
                ELSE NULL
            END
        WHEN i < 3072 THEN CAST(NULL AS VARCHAR)
        WHEN (i - 3072) < 60 THEN
            CASE (i % 6)
                WHEN 0 THEN ''
                WHEN 1 THEN '   '
                WHEN 2 THEN 'a'
                WHEN 3 THEN '  AbC  '
                WHEN 4 THEN 'café'
                ELSE NULL
            END
        ELSE 'rg3_flat_unique_' || CAST(i AS VARCHAR) || '_café'
    END AS s_all_null_rg,
    CASE
        WHEN (i % 1024) < 36 THEN
            CASE (i % 6)
                WHEN 0 THEN ''
                WHEN 1 THEN '   '
                WHEN 2 THEN 'a'
                WHEN 3 THEN '  AbC  '
                WHEN 4 THEN 'café'
                ELSE NULL
            END
        ELSE 'flat_row_' || CAST(i AS VARCHAR) || '_AbC_café'
    END AS s_flat
FROM range(0, {STRING_MATRIX_ROWS}) t(i)
"""

METAMORPHIC_DATASET_SQL = """
SELECT
    i::BIGINT AS rid,
    CAST((i % 37) - 18 AS BIGINT) AS metric_i64,
    CASE
        WHEN i IN (0, 511, 2048, 4095) THEN CAST('NaN' AS FLOAT)
        WHEN i IN (1, 1025) THEN CAST('-0.0' AS FLOAT)
        WHEN i IN (2, 1026) THEN CAST('0.0' AS FLOAT)
        WHEN i = 3 THEN CAST('-inf' AS FLOAT)
        WHEN i = 4 THEN CAST('+inf' AS FLOAT)
        WHEN i % 19 = 0 THEN NULL
        ELSE CAST(((i % 61) - 30) * 0.5 AS FLOAT)
    END AS f32,
    CASE
        WHEN i IN (5, 512, 2049, 4094) THEN CAST('NaN' AS DOUBLE)
        WHEN i IN (6, 1027) THEN CAST('-0.0' AS DOUBLE)
        WHEN i IN (7, 1028) THEN CAST('0.0' AS DOUBLE)
        WHEN i = 8 THEN CAST('-inf' AS DOUBLE)
        WHEN i = 9 THEN CAST('+inf' AS DOUBLE)
        WHEN i % 23 = 0 THEN NULL
        ELSE CAST(((i % 81) - 40) * 0.5 AS DOUBLE)
    END AS f64,
    CASE
        WHEN i % 11 = 0 THEN NULL
        WHEN i % 7 = 0 THEN ''
        WHEN i % 13 = 0 THEN '   '
        WHEN i % 5 = 0 THEN 'CafÉ_' || CAST(i % 9 AS VARCHAR)
        ELSE 'alpha_' || CAST(i % 17 AS VARCHAR)
    END AS s,
    CASE
        WHEN i = 0 THEN CAST('-9223372036854775808' AS BIGINT)
        WHEN i = 1 THEN CAST('9223372036854775807' AS BIGINT)
        WHEN i % 29 = 0 THEN NULL
        ELSE CAST((i - 2048) * 997 AS BIGINT)
    END AS i64,
    CASE
        WHEN i % 31 = 0 THEN NULL
        ELSE CAST((i - 2048) * 123456789012.345678 AS DECIMAL(38, 6))
    END AS d38,
    CASE
        WHEN i = 0 THEN TIMESTAMP '1900-01-01 00:00:00'
        WHEN i = 1 THEN TIMESTAMP '1960-02-29 12:34:56'
        WHEN i = 2 THEN TIMESTAMP '1969-12-31 23:59:59'
        WHEN i = 3 THEN TIMESTAMP '1970-01-01 00:00:00'
        WHEN i = 4 THEN TIMESTAMP '2000-02-29 06:00:00'
        WHEN i = 5 THEN TIMESTAMP '2024-02-29 23:59:59'
        WHEN i % 37 = 0 THEN NULL
        ELSE TIMESTAMP '1965-01-01 00:00:00' + INTERVAL (i * 86400) SECOND
    END AS ts
FROM range(0, 4096) t(i)
"""

METAMORPHIC_PREDICATES: tuple[tuple[str, str], ...] = (
    ("f64_gt_10", "f64 > 10.0"),
    ("f64_ge_neg5_ne_1", "f64 >= -5.0 AND f64 != 1.0"),
    ("f32_lt_0_or_gt_12", "f32 < 0.0 OR f32 > 12.0"),
    ("s_eq_empty", "s = ''"),
    ("s_trim_empty", "TRIM(s) = ''"),
    ("s_lower_like_cafe", "LOWER(s) LIKE '%caf%'"),
    ("ts_pre_1970", "ts < TIMESTAMP '1970-01-01 00:00:00'"),
    ("d38_gt_zero", "d38 > CAST('0.000000' AS DECIMAL(38, 6))"),
    (
        "i64_neg_or_max",
        "i64 < 0 OR i64 = CAST('9223372036854775807' AS BIGINT)",
    ),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _require_gpu_device() -> str:
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU device required for SIP & empty-string metamorphic suite")
    return device


def _assert_rows_exact(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch actual={len(actual)} != expected={len(expected)}"
    )
    for row_i, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {row_i} width {len(ar)} != {len(er)}"
        for col_i, (av, ev) in enumerate(zip(ar, er)):
            if ev is None or av is None:
                assert av is None and ev is None, (
                    f"{ctx}: row {row_i} col {col_i} NULL/empty mismatch actual={av!r} expected={ev!r}"
                )
            elif isinstance(ev, float) and isinstance(av, float):
                if math.isnan(ev) or math.isnan(av):
                    assert math.isnan(av) and math.isnan(ev), (
                        f"{ctx}: row {row_i} col {col_i} NaN mismatch actual={av!r} expected={ev!r}"
                    )
                else:
                    assert av == ev, f"{ctx}: row {row_i} col {col_i} {av!r} != {ev!r}"
            elif isinstance(ev, Decimal) or isinstance(av, Decimal):
                assert isinstance(av, Decimal) and isinstance(ev, Decimal) and av == ev, (
                    f"{ctx}: row {row_i} col {col_i} Decimal mismatch actual={av!r} expected={ev!r}"
                )
            else:
                assert type(av) is type(ev) and av == ev, (
                    f"{ctx}: row {row_i} col {col_i} mismatch actual={av!r} ({type(av).__name__}) "
                    f"expected={ev!r} ({type(ev).__name__})"
                )


def _run_gpu_checked(
    gpu_con: Any,
    sql: str,
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> list[tuple[Any, ...]]:
    before = read_status(gpu_con)
    actual = gpu_con.execute(sql).fetchall()
    after = read_status(gpu_con)
    native_delta = int(after["native_query_executions"]) - int(before["native_query_executions"])
    fallback_delta = int(after["cpu_fallback_executions"]) - int(before["cpu_fallback_executions"])
    assert fallback_delta == 0, (
        f"{ctx}: unexpected CPU fallback delta={fallback_delta} "
        f"(support_code={after.get('support_code')!r}, msg={after.get('support_message')!r})"
    )
    assert native_delta > 0, (
        f"{ctx}: expected native_query_executions > 0, got delta={native_delta} "
        f"(selected_engine={after.get('selected_engine')!r}, support_code={after.get('support_code')!r})"
    )
    _assert_rows_exact(actual, expected, ctx)
    return actual


# ---------------------------------------------------------------------------
# 1. Empty-String "" vs NULL Validity Preservation Matrix
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def string_matrix_stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = _require_gpu_device()
    base = tmp_path_factory.mktemp("empty_string_matrix")
    native_db = base / "str_native.duckdb"
    shell_db = base / "str_companion.db"
    tzdb_path = base / "str_companion.tzdb"
    pq_path = base / "str_matrix.parquet"

    cpu_con = duckdb.connect(str(native_db), config={"threads": "2"})
    try:
        cpu_con.execute(f"CREATE TABLE str_matrix AS {STRING_MATRIX_SQL}")
        cpu_con.execute("CHECKPOINT")
        cols = cpu_con.execute("DESCRIBE str_matrix").fetchall()
        cpu_con.execute(
            f"COPY str_matrix TO '{sql_quote_path(pq_path)}' "
            f"(FORMAT PARQUET, COMPRESSION 'SNAPPY', ROW_GROUP_SIZE {STRING_RG_SIZE})"
        )

        oracle_pre: dict[tuple[str, str], list[tuple[Any, ...]]] = {}
        oracle_grp: dict[tuple[str, str], list[tuple[Any, ...]]] = {}
        for col in ("s_local_dict", "s_all_null_rg", "s_flat"):
            for fn_name, expr_tpl in EMPTY_STRING_FUNCTIONS:
                expr = expr_tpl.format(col=col)
                pre_sql = (
                    f"SELECT rid, ({expr}) IS NULL AS is_null, "
                    f"STRLEN({expr}) AS byte_len, ({expr}) AS out_val "
                    "FROM str_matrix "
                    "WHERE rid < 60 OR (rid >= 1024 AND rid < 1084) OR (rid >= 3072 AND rid < 3132) "
                    "ORDER BY rid"
                )
                grp_sql = (
                    f"SELECT ({expr}) AS out_val, ({expr}) IS NULL AS is_null, "
                    "COUNT(*) AS cnt, MIN(rid) AS min_rid "
                    "FROM str_matrix "
                    "GROUP BY 1, 2 "
                    "ORDER BY 1 NULLS FIRST, 2"
                )
                oracle_pre[(col, fn_name)] = cpu_con.execute(pre_sql).fetchall()
                oracle_grp[(col, fn_name)] = cpu_con.execute(grp_sql).fetchall()
    finally:
        cpu_con.close()

    # Build 0-row shell DB + companion .tzdb with RG_SIZE=1024 to expose LOCAL_DICT, ALL_NULL RG, and flat.
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if str(c[2]).upper() == "NO" else "")
        for c in cols
    )
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute(f"CREATE TABLE str_matrix ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    w = tenzza.connect(str(native_db), mode="auto", device=device, cpu_threads=2)
    try:
        w.execute(
            f"COPY (SELECT * FROM str_matrix) TO '{sql_quote_path(tzdb_path)}' "
            f"(FORMAT TENZZA, CODEC 'auto', RG_SIZE {STRING_RG_SIZE}, AGG_STATS false, TABLE_NAME 'str_matrix')"
        )
    finally:
        w.close()

    return {
        "device": device,
        "native_db": native_db,
        "shell_db": shell_db,
        "tzdb_path": tzdb_path,
        "pq_path": pq_path,
        "oracle_pre": oracle_pre,
        "oracle_grp": oracle_grp,
    }


@pytest.mark.parametrize("backend", ["duckdb_native", "tzdb_companion", "parquet"])
@pytest.mark.parametrize("disable_spec", [False, True])
def test_empty_string_vs_null_validity_matrix(
    string_matrix_stores: dict[str, Any],
    backend: str,
    disable_spec: bool,
) -> None:
    """Verify empty-string "" NEVER turns into NULL across LOWER/UPPER/TRIM/LTRIM/
    RTRIM/LEFT(_,0)/RIGHT(_,0)/SUBSTRING(_,999,5)/REPLACE(_,'a','') before and
    inside GROUP BY, under BOTH default GPU and Tier-1 disable_specializations.
    """
    device = string_matrix_stores["device"]
    oracle_pre = string_matrix_stores["oracle_pre"]
    oracle_grp = string_matrix_stores["oracle_grp"]

    if backend == "duckdb_native":
        db_target = str(string_matrix_stores["native_db"])
        src = "str_matrix"
        ro = True
    elif backend == "tzdb_companion":
        db_target = str(string_matrix_stores["shell_db"])
        src = "str_matrix"
        ro = True
    else:
        db_target = ":memory:"
        src = f"read_parquet('{sql_quote_path(string_matrix_stores['pq_path'])}')"
        ro = False

    gpu_con = tenzza.connect(db_target, mode="gpu", device=device, read_only=ro, cpu_threads=2)
    try:
        if disable_spec:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        spec_tag = "nospec" if disable_spec else "default"

        for col in ("s_local_dict", "s_all_null_rg", "s_flat"):
            for fn_name, expr_tpl in EMPTY_STRING_FUNCTIONS:
                expr = expr_tpl.format(col=col)
                pre_sql = (
                    f"SELECT rid, ({expr}) IS NULL AS is_null, "
                    f"STRLEN({expr}) AS byte_len, ({expr}) AS out_val "
                    f"FROM {src} "
                    "WHERE rid < 60 OR (rid >= 1024 AND rid < 1084) OR (rid >= 3072 AND rid < 3132) "
                    "ORDER BY rid"
                )
                pre_rows = _run_gpu_checked(
                    gpu_con,
                    pre_sql,
                    oracle_pre[(col, fn_name)],
                    f"empty_str_pre/{backend}/{spec_tag}/{col}/{fn_name}",
                )
                # Explicit semantic check: every "" output MUST have is_null=False & octet_length=0.
                empty_rows = [r for r in pre_rows if r[3] == ""]
                assert len(empty_rows) > 0, (
                    f"Expected non-empty set of '' rows for {col}/{fn_name}"
                )
                for rid, is_null, byte_len, out_val in empty_rows:
                    assert is_null is False and byte_len == 0 and out_val == "", (
                        f"Empty-string validity violation rid={rid}: {(is_null, byte_len, out_val)!r}"
                    )

                grp_sql = (
                    f"SELECT ({expr}) AS out_val, ({expr}) IS NULL AS is_null, "
                    "COUNT(*) AS cnt, MIN(rid) AS min_rid "
                    f"FROM {src} "
                    "GROUP BY 1, 2 "
                    "ORDER BY 1 NULLS FIRST, 2"
                )
                grp_rows = _run_gpu_checked(
                    gpu_con,
                    grp_sql,
                    oracle_grp[(col, fn_name)],
                    f"empty_str_grp/{backend}/{spec_tag}/{col}/{fn_name}",
                )
                # Both NULL group (None, True) and empty-string group ("", False) MUST coexist!
                group_keys = {(r[0], r[1]) for r in grp_rows}
                assert (None, True) in group_keys, f"Missing NULL group in {col}/{fn_name}"
                assert ("", False) in group_keys, f"Missing '' group in {col}/{fn_name}"
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# 2. SIP Bloom Multi-Consumer & Barrier Metamorphic Oracle
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sip_db(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = _require_gpu_device()
    base = tmp_path_factory.mktemp("sip_barriers")
    db_path = base / "sip_barriers.duckdb"

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE fact AS
            SELECT
                i::BIGINT AS id,
                CAST(i % 256 AS BIGINT) AS k1,
                CAST(500 + ((i // 16) % 256) AS BIGINT) AS k2,
                CAST(i % 64 AS INTEGER) AS grp,
                CAST(((i * 31) % 1000) - 250 AS BIGINT) AS val
            FROM range(0, {SIP_FACT_ROWS}) t(i);

            CREATE TABLE const_fact AS
            SELECT
                1::BIGINT AS k1,
                500::BIGINT AS k2,
                7::BIGINT AS val
            FROM range(0, {SIP_FACT_ROWS}) t(i);

            CREATE TABLE dim_a AS
            SELECT i::BIGINT AS k, (i * 3)::BIGINT AS w
            FROM range(0, 16) t(i);

            CREATE TABLE dim_b AS
            SELECT (500 + i)::BIGINT AS k, (i * 5)::BIGINT AS w
            FROM range(0, 32) t(i);

            CREATE TABLE dim_c AS
            SELECT (128 + i)::BIGINT AS k, (i * 11)::BIGINT AS w
            FROM range(0, 16) t(i);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    return {"device": device, "db_path": db_path}


SIP_BARRIER_QUERIES: tuple[tuple[str, str], ...] = (
    # 2a. Multi-consumer MATERIALIZED CTE: filtered join FIRST, unfiltered reader SECOND, disjoint join THIRD.
    (
        "cte_multi_consumer_filtered_then_unfiltered",
        """
        WITH shared AS MATERIALIZED (
            SELECT id, k1, k2, grp, val FROM fact
        )
        SELECT tag, cnt, sval FROM (
            SELECT 'filtered_a' AS tag, COUNT(*) AS cnt, SUM(s.val) AS sval
            FROM shared s JOIN dim_a d ON s.k1 = d.k
            UNION ALL
            SELECT 'unfiltered' AS tag, COUNT(*) AS cnt, SUM(s.val) AS sval
            FROM shared s
            UNION ALL
            SELECT 'filtered_b' AS tag, COUNT(*) AS cnt, SUM(s.val) AS sval
            FROM shared s JOIN dim_b d ON s.k2 = d.k
        ) u
        ORDER BY tag
        """,
    ),
    # 2b. Multi-consumer MATERIALIZED CTE: REVERSED order (unfiltered reader FIRST, disjoint filtered joins AFTER).
    (
        "cte_multi_consumer_unfiltered_then_filtered",
        """
        WITH shared AS MATERIALIZED (
            SELECT id, k1, k2, grp, val FROM fact
        )
        SELECT tag, cnt, sval FROM (
            SELECT 'unfiltered' AS tag, COUNT(*) AS cnt, SUM(s.val) AS sval
            FROM shared s
            UNION ALL
            SELECT 'filtered_b' AS tag, COUNT(*) AS cnt, SUM(s.val) AS sval
            FROM shared s JOIN dim_b d ON s.k2 = d.k
            UNION ALL
            SELECT 'filtered_a' AS tag, COUNT(*) AS cnt, SUM(s.val) AS sval
            FROM shared s JOIN dim_a d ON s.k1 = d.k
            UNION ALL
            SELECT 'filtered_c' AS tag, COUNT(*) AS cnt, SUM(s.val) AS sval
            FROM shared s JOIN dim_c d ON s.k1 = d.k
        ) u
        ORDER BY tag
        """,
    ),
    # 2c. Multi-consumer UNION ALL with disjoint join predicates (Order 1: filtered_a before unfiltered).
    (
        "union_all_disjoint_filtered_first",
        """
        SELECT tag, cnt, sval FROM (
            SELECT 'a' AS tag, COUNT(*) AS cnt, SUM(f.val) AS sval
            FROM fact f JOIN dim_a d ON f.k1 = d.k
            UNION ALL
            SELECT 'all' AS tag, COUNT(*) AS cnt, SUM(f.val) AS sval
            FROM fact f
            UNION ALL
            SELECT 'b' AS tag, COUNT(*) AS cnt, SUM(f.val) AS sval
            FROM fact f JOIN dim_b d ON f.k2 = d.k
        ) q
        ORDER BY tag
        """,
    ),
    # 2d. Multi-consumer UNION ALL with disjoint join predicates (Order 2: unfiltered before filtered_b/a).
    (
        "union_all_disjoint_unfiltered_first",
        """
        SELECT tag, cnt, sval FROM (
            SELECT 'all' AS tag, COUNT(*) AS cnt, SUM(f.val) AS sval
            FROM fact f
            UNION ALL
            SELECT 'b' AS tag, COUNT(*) AS cnt, SUM(f.val) AS sval
            FROM fact f JOIN dim_b d ON f.k2 = d.k
            UNION ALL
            SELECT 'a' AS tag, COUNT(*) AS cnt, SUM(f.val) AS sval
            FROM fact f JOIN dim_a d ON f.k1 = d.k
        ) q
        ORDER BY tag
        """,
    ),
    # 2e. Star-join with TOP_N barrier inside probe subtree.
    (
        "star_join_top_n_barrier",
        """
        SELECT COUNT(*) AS cnt, COALESCE(SUM(p.val + a.w + b.w), 0) AS total
        FROM (
            SELECT id, k1, k2, val
            FROM fact
            ORDER BY val DESC, id ASC
            LIMIT 12000
        ) p
        JOIN dim_a a ON p.k1 = a.k
        JOIN dim_b b ON p.k2 = b.k
        """,
    ),
    # 2f. Star-join with deterministic LIMIT barrier inside probe subtree.
    (
        "star_join_limit_barrier",
        """
        SELECT COUNT(*) AS cnt, COALESCE(SUM(p.val + a.w + b.w), 0) AS total
        FROM (
            SELECT k1, k2, val
            FROM const_fact
            LIMIT 5000
        ) p
        JOIN dim_a a ON p.k1 = a.k
        JOIN dim_b b ON p.k2 = b.k
        """,
    ),
    # 2g. Star-join with WINDOW barrier inside probe subtree (ROW_NUMBER + partition SUM).
    (
        "star_join_window_barrier",
        """
        SELECT
            COUNT(*) AS cnt,
            COALESCE(SUM(p.rn), 0) AS sum_rn,
            COALESCE(SUM(p.part_sum), 0) AS sum_part,
            COALESCE(SUM(a.w + b.w), 0) AS sum_w
        FROM (
            SELECT
                id,
                k1,
                k2,
                ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id) AS rn,
                SUM(val) OVER (PARTITION BY grp) AS part_sum
            FROM fact
        ) p
        JOIN dim_a a ON p.k1 = a.k
        JOIN dim_b b ON p.k2 = b.k
        """,
    ),
    # 2h. Star-join with DISTINCT ON barrier inside probe subtree.
    (
        "star_join_distinct_on_barrier",
        """
        SELECT
            COUNT(*) AS cnt,
            COALESCE(SUM(p.val), 0) AS sum_val,
            MIN(p.id) AS min_id
        FROM (
            SELECT DISTINCT ON (grp)
                id, grp, k1, k2, val
            FROM fact
            ORDER BY grp, val DESC, id ASC
        ) p
        JOIN dim_a a ON p.k1 = a.k
        """,
    ),
    # 2i. Star-join with SET_OP (EXCEPT) barrier inside probe subtree.
    (
        "star_join_set_op_except_barrier",
        """
        SELECT COUNT(*) AS cnt, COALESCE(SUM(p.k1 + a.w + b.w), 0) AS total
        FROM (
            SELECT k1, k2 FROM fact WHERE grp < 40
            EXCEPT
            SELECT k1, k2 FROM fact WHERE grp >= 20
        ) p
        JOIN dim_a a ON p.k1 = a.k
        JOIN dim_b b ON p.k2 = b.k
        """,
    ),
    # 2j. Star-join with SET_OP (INTERSECT) barrier inside probe subtree.
    (
        "star_join_set_op_intersect_barrier",
        """
        SELECT COUNT(*) AS cnt, COALESCE(SUM(p.k1 + a.w + b.w), 0) AS total
        FROM (
            SELECT k1, k2 FROM fact WHERE id < 36000
            INTERSECT
            SELECT k1, k2 FROM fact WHERE id >= 12000
        ) p
        JOIN dim_a a ON p.k1 = a.k
        JOIN dim_b b ON p.k2 = b.k
        """,
    ),
)


@pytest.mark.parametrize("disable_spec", [False, True])
def test_sip_bloom_multi_consumer_and_barriers(
    sip_db: dict[str, Any], disable_spec: bool
) -> None:
    device = sip_db["device"]
    db_path = sip_db["db_path"]

    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: cpu_con.execute(sql).fetchall() for name, sql in SIP_BARRIER_QUERIES}
    finally:
        cpu_con.close()

    # Non-vacuity check: every star-join barrier query MUST produce > 0 matched rows!
    for bname in (
        "star_join_top_n_barrier",
        "star_join_limit_barrier",
        "star_join_window_barrier",
        "star_join_distinct_on_barrier",
        "star_join_set_op_except_barrier",
        "star_join_set_op_intersect_barrier",
    ):
        assert int(expected[bname][0][0]) > 0, (
            f"Vacuous SIP barrier query {bname}: expected positive match count, got {expected[bname]}"
        )

    # Metamorphic check: CTE consumer order must yield IDENTICAL counts for filtered_a/filtered_b/unfiltered.
    cte_fwd = {r[0]: (r[1], r[2]) for r in expected["cte_multi_consumer_filtered_then_unfiltered"]}
    cte_rev = {r[0]: (r[1], r[2]) for r in expected["cte_multi_consumer_unfiltered_then_filtered"]}
    assert cte_fwd["unfiltered"][0] == SIP_FACT_ROWS
    for k in ("filtered_a", "filtered_b", "unfiltered"):
        assert cte_fwd[k] == cte_rev[k]

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=device, read_only=True, cpu_threads=2
    )
    try:
        if disable_spec:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        spec_tag = "nospec" if disable_spec else "default"

        got_map: dict[str, list[tuple[Any, ...]]] = {}
        for name, sql in SIP_BARRIER_QUERIES:
            got_map[name] = _run_gpu_checked(
                gpu_con, sql, expected[name], f"sip_barrier/{spec_tag}/{name}"
            )

        # Metamorphic check on GPU outputs themselves: forward vs reversed consumer order MUST agree.
        g_fwd = {r[0]: (r[1], r[2]) for r in got_map["cte_multi_consumer_filtered_then_unfiltered"]}
        g_rev = {r[0]: (r[1], r[2]) for r in got_map["cte_multi_consumer_unfiltered_then_filtered"]}
        for k in ("filtered_a", "filtered_b", "unfiltered"):
            assert g_fwd[k] == g_rev[k], f"SIP leak between CTE consumers for {k}: {g_fwd[k]} != {g_rev[k]}"
        assert got_map["union_all_disjoint_filtered_first"] == got_map["union_all_disjoint_unfiltered_first"]
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# 3. Metamorphic NoREC & TLP (Ternary Logic Partitioning) Checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("disable_spec", [False, True])
def test_metamorphic_norec_and_tlp_adversarial_types(
    tmp_path: Path, disable_spec: bool
) -> None:
    """Verify Ternary Logic Partitioning (P OR NOT P OR P IS NULL == unfiltered)
    and NoREC (WHERE P count == SUM(CASE WHEN P THEN 1 ELSE 0 END)) across
    NaN, NULL, "", pre-1970 negative timestamps, leap days, INT64_MIN/MAX,
    and DECIMAL(38, 6).
    """
    device = _require_gpu_device()
    db_path = tmp_path / f"meta_{'nospec' if disable_spec else 'default'}.duckdb"

    cpu_con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        cpu_con.execute(f"CREATE TABLE adv_meta AS {METAMORPHIC_DATASET_SQL}")
        cpu_con.execute("CHECKPOINT")
        base_totals = cpu_con.execute(
            "SELECT COUNT(*), SUM(metric_i64), SUM(d38) FROM adv_meta"
        ).fetchone()
        cpu_expected: dict[str, tuple[Any, ...]] = {}
        for pname, pred in METAMORPHIC_PREDICATES:
            c_true = cpu_con.execute(
                f"SELECT COUNT(*), COALESCE(SUM(metric_i64), 0), COALESCE(SUM(d38), CAST('0.000000' AS DECIMAL(38, 6))) "
                f"FROM adv_meta WHERE ({pred})"
            ).fetchone()
            c_false = cpu_con.execute(
                f"SELECT COUNT(*), COALESCE(SUM(metric_i64), 0), COALESCE(SUM(d38), CAST('0.000000' AS DECIMAL(38, 6))) "
                f"FROM adv_meta WHERE NOT ({pred})"
            ).fetchone()
            c_null = cpu_con.execute(
                f"SELECT COUNT(*), COALESCE(SUM(metric_i64), 0), COALESCE(SUM(d38), CAST('0.000000' AS DECIMAL(38, 6))) "
                f"FROM adv_meta WHERE ({pred}) IS NULL"
            ).fetchone()
            # Sanity-check TLP identity on CPU oracle itself.
            assert c_true[0] + c_false[0] + c_null[0] == base_totals[0], f"CPU TLP count failed on {pname}"
            assert c_true[1] + c_false[1] + c_null[1] == base_totals[1], f"CPU TLP sum_i64 failed on {pname}"
            assert c_true[2] + c_false[2] + c_null[2] == base_totals[2], f"CPU TLP sum_d38 failed on {pname}"
            cpu_expected[pname] = (c_true, c_false, c_null)
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=device, read_only=True, cpu_threads=2
    )
    try:
        if disable_spec:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        spec_tag = "nospec" if disable_spec else "default"

        gpu_base = _run_gpu_checked(
            gpu_con,
            "SELECT COUNT(*), SUM(metric_i64), SUM(d38) FROM adv_meta",
            [base_totals],
            f"meta_base/{spec_tag}",
        )[0]

        for pname, pred in METAMORPHIC_PREDICATES:
            exp_t, exp_f, exp_n = cpu_expected[pname]

            # TLP 3-way disjoint partitions (COUNT + SUM(metric_i64) + SUM(d38)).
            g_true = _run_gpu_checked(
                gpu_con,
                f"SELECT COUNT(*), COALESCE(SUM(metric_i64), 0), COALESCE(SUM(d38), CAST('0.000000' AS DECIMAL(38, 6))) "
                f"FROM adv_meta WHERE ({pred})",
                [exp_t],
                f"tlp_true/{spec_tag}/{pname}",
            )[0]
            g_false = _run_gpu_checked(
                gpu_con,
                f"SELECT COUNT(*), COALESCE(SUM(metric_i64), 0), COALESCE(SUM(d38), CAST('0.000000' AS DECIMAL(38, 6))) "
                f"FROM adv_meta WHERE NOT ({pred})",
                [exp_f],
                f"tlp_false/{spec_tag}/{pname}",
            )[0]
            g_null = _run_gpu_checked(
                gpu_con,
                f"SELECT COUNT(*), COALESCE(SUM(metric_i64), 0), COALESCE(SUM(d38), CAST('0.000000' AS DECIMAL(38, 6))) "
                f"FROM adv_meta WHERE ({pred}) IS NULL",
                [exp_n],
                f"tlp_null/{spec_tag}/{pname}",
            )[0]

            assert g_true[0] + g_false[0] + g_null[0] == gpu_base[0], (
                f"GPU TLP count identity failed on {spec_tag}/{pname}"
            )
            assert g_true[1] + g_false[1] + g_null[1] == gpu_base[1], (
                f"GPU TLP sum_i64 identity failed on {spec_tag}/{pname}"
            )
            assert g_true[2] + g_false[2] + g_null[2] == gpu_base[2], (
                f"GPU TLP sum_d38 identity failed on {spec_tag}/{pname}"
            )

            # TLP combined disjunction: WHERE (P) OR NOT (P) OR (P) IS NULL == unfiltered count.
            _run_gpu_checked(
                gpu_con,
                f"SELECT COUNT(*) FROM adv_meta WHERE ({pred}) OR (NOT ({pred})) OR (({pred}) IS NULL)",
                [(base_totals[0],)],
                f"tlp_disjunction/{spec_tag}/{pname}",
            )

            # NoREC: optimized WHERE (P) count MUST equal unoptimized CASE WHEN scalar sum.
            norec_row = _run_gpu_checked(
                gpu_con,
                f"SELECT COALESCE(SUM(CASE WHEN ({pred}) THEN 1 ELSE 0 END), 0) FROM adv_meta",
                [(exp_t[0],)],
                f"norec/{spec_tag}/{pname}",
            )[0]
            assert norec_row[0] == g_true[0], (
                f"NoREC mismatch on {spec_tag}/{pname}: scalar={norec_row[0]} != where={g_true[0]}"
            )
    finally:
        gpu_con.close()


def test_distinct_on_order_by_dag_cse_no_collision(tmp_path: Path) -> None:
    """Two DISTINCT ON (k) subqueries with opposite ORDER BY must never collide in DagCteCache."""
    device = _require_gpu_device()
    db_path = tmp_path / "distinct_on_cse.duckdb"

    q_asc_desc = """
        SELECT a.k, a.v AS first_v, b.v AS last_v
        FROM (SELECT DISTINCT ON (k) k, v FROM dist_t ORDER BY v ASC NULLS LAST) a
        JOIN (SELECT DISTINCT ON (k) k, v FROM dist_t ORDER BY v DESC NULLS LAST) b
          ON a.k = b.k
        ORDER BY a.k
    """
    q_nulls_order = """
        SELECT a.k, a.v AS first_v, b.v AS last_v
        FROM (SELECT DISTINCT ON (k) k, v FROM dist_t ORDER BY v ASC NULLS FIRST) a
        JOIN (SELECT DISTINCT ON (k) k, v FROM dist_t ORDER BY v ASC NULLS LAST) b
          ON a.k = b.k
        ORDER BY a.k
    """

    cpu_con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        cpu_con.execute(
            """
            CREATE TABLE dist_t AS
            SELECT
                CAST(i % 16 AS BIGINT) AS k,
                CASE WHEN i % 5 = 0 THEN NULL ELSE CAST(i AS BIGINT) END AS v
            FROM range(0, 2048) r(i)
            """
        )
        cpu_con.execute("CHECKPOINT")
        exp_asc_desc = cpu_con.execute(q_asc_desc).fetchall()
        exp_nulls_order = cpu_con.execute(q_nulls_order).fetchall()
    finally:
        cpu_con.close()

    assert len(exp_asc_desc) == 16
    assert all(first_v != last_v for _, first_v, last_v in exp_asc_desc)
    assert len(exp_nulls_order) == 16
    assert all(first_v is None and last_v is not None and first_v != last_v for _, first_v, last_v in exp_nulls_order)

    gpu_con = tenzza.connect(str(db_path), mode="gpu", device=device, read_only=True, cpu_threads=2)
    try:
        got_asc_desc = _run_gpu_checked(gpu_con, q_asc_desc, exp_asc_desc, "distinct_on_cse/asc_vs_desc")
        assert all(first_v != last_v for _, first_v, last_v in got_asc_desc)
        got_nulls_order = _run_gpu_checked(
            gpu_con, q_nulls_order, exp_nulls_order, "distinct_on_cse/nulls_first_vs_last"
        )
        assert all(first_v != last_v for _, first_v, last_v in got_nulls_order)
    finally:
        gpu_con.close()
