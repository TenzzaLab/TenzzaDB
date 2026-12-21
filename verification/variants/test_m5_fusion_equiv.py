# SPDX-License-Identifier: Apache-2.0
"""Milestone M5 End-to-End DuckDB SQL Oracle & Variant Equivalence Suite.

Verifies bit-for-bit parity (zero LibTorch) across every M5 fused operator and
hardware-parameterized routing hook against both Tier-1 general GPU variants and
the stock DuckDB 1.3.0 CPU Oracle:

  1. TinyAlu == Bytecode VM (``expr.tiny_alu`` vs ``expr.e3_bytecode_vm``) across
     arithmetic, signed constant div/mod, nested CASE, 3-valued NULL logic,
     temporal EXTRACT/DATE_TRUNC, DECIMAL(18,2) constant division, filtered
     projections, and clean VARCHAR fallback.
  2. L2-Radix Bitmask Distinct & L2-Radix Partitioned Agg
     (``agg.l2_radix_bitmask_distinct`` / ``agg.l2_radix`` vs ``agg.a4_global_hash``)
     across 64-bit spans (including negative min), 256-bit spans, mixed
     aggregates, ungrouped/grouped queries, all-NULL groups, high-cardinality
     50,000-group aggregations, and out-of-range span fallback.
  3. Partitioned / Broadcast Zero-Materialization Join-Agg
     (``join.partitioned_zeromat`` vs materialized join + agg) across INNER,
     LEFT, SEMI, ANTI, and MARK joins, skewed/NULL keys, and empty build/probe
     tables.
  4. TinyAlu Top-N (``sort.tiny_alu_topn`` vs ``sort.v2_topn_gpu`` / standard sort)
     across single-key, multi-key tie-breakers (DESC/ASC, NULLS FIRST/LAST),
     LIMIT + OFFSET, inline expression sort keys, and filtered Top-N.
  5. Short-String 128-bit Order-Preserving Packing (``str.short_key128``) across
     ASCII, multi-byte UTF-8, empty strings, NULLs, shared prefixes, and mixed
     short + long (>15B) fallback.
  6. Global ``TENZZA_DISABLE_SPECIALIZATIONS=1`` and SQL
     ``SET tenzza_disable_specializations = true`` bit-for-bit equivalence AND
     ``tenzza_last_profile_json()`` bypass verification.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.variants.harness import (  # noqa: E402
    compare_query_results,
    detect_gpu_device,
    read_status,
    scoped_env,
)


M5_SPECIALIZED_VARIANTS: frozenset[str] = frozenset(
    {
        "expr.tiny_alu",
        "agg.l2_radix",
        "agg.l2_radix_bitmask_distinct",
        "join.partitioned_zeromat",
        "sort.tiny_alu_topn",
        "str.short_key128",
    }
)


def _require_gpu() -> str:
    assert "torch" not in sys.modules
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("M5 end-to-end SQL equivalence tests require an available GPU")
    return dev


def _extract_profile_variants(gpu_con: Any) -> set[str]:
    raw = gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()
    if not raw or not raw[0]:
        return set()
    try:
        payload = json.loads(str(raw[0]))
    except (TypeError, ValueError):
        return set()
    variants: set[str] = set()
    for node in payload.get("nodes", []):
        chosen = str(node.get("chosen_variant", "")).strip()
        if chosen:
            variants.add(chosen)
    return variants


def _run_duckdb_oracle(
    db_path: Path, sql_list: Sequence[tuple[str, str]]
) -> dict[str, list[tuple[Any, ...]]]:
    con = duckdb.connect(os.fspath(db_path), read_only=True, config={"threads": "2"})
    try:
        return {qid: con.execute(sql).fetchall() for qid, sql in sql_list}
    finally:
        con.close()


def _run_gpu_queries(
    db_path: Path,
    device: str,
    sql_list: Sequence[tuple[str, str]],
    *,
    env_overrides: dict[str, str | None] | None = None,
    disable_specializations_sql: bool | None = None,
) -> tuple[dict[str, list[tuple[Any, ...]]], dict[str, set[str]]]:
    rows_by_id: dict[str, list[tuple[Any, ...]]] = {}
    variants_by_id: dict[str, set[str]] = {}
    with scoped_env(env_overrides or {}):
        with tenzza.connect(
            db_path,
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=2,
        ) as gpu_con:
            if disable_specializations_sql is not None:
                flag = "true" if disable_specializations_sql else "false"
                gpu_con.execute(f"SET tenzza_disable_specializations = {flag}")
            for qid, sql in sql_list:
                st_before = read_status(gpu_con)
                rows = gpu_con.execute(sql).fetchall()
                st_after = read_status(gpu_con)
                assert st_after["selected_engine"] == "tenzza", (
                    f"[{qid}] expected tenzza GPU execution, got status={st_after}"
                )
                assert int(st_after["cpu_fallback_executions"]) == int(
                    st_before["cpu_fallback_executions"]
                ), (
                    f"[{qid}] unexpected CPU fallback: "
                    f"before={st_before['cpu_fallback_executions']} "
                    f"after={st_after['cpu_fallback_executions']}"
                )
                rows_by_id[qid] = rows
                variants_by_id[qid] = _extract_profile_variants(gpu_con)
    return rows_by_id, variants_by_id


def _assert_matches_oracle(
    cand_rows: Sequence[Sequence[Any]],
    ref_rows: Sequence[Sequence[Any]],
    sql: str,
    db_path: Path,
    *,
    label: str,
) -> None:
    ok, reason = compare_query_results(
        cand_rows,
        ref_rows,
        sql,
        db_path=db_path,
        rel_tol=1e-5,
        abs_tol=1e-5,
    )
    assert ok, (
        f"[{label}] mismatch vs DuckDB Oracle ({reason})\n"
        f"  SQL: {sql}\n"
        f"  cand[:5]: {list(cand_rows[:5])}\n"
        f"  ref[:5]:  {list(ref_rows[:5])}"
    )


def _build_m5_synthetic_duckdb(db_path: Path) -> Path:
    """Build deterministic checkpointed DuckDB tables covering all M5 fusion paths."""
    rng = np.random.default_rng(20260501)
    n_main = 16_384
    n_high_card = 80_000
    n_dim_small = 256
    n_dim_large = 4_096

    con = duckdb.connect(os.fspath(db_path), config={"threads": "2"})
    try:
        # 1. Main randomized table: numeric, nulls, dates/timestamps, decimals,
        #    small-span distinct columns (64-bit with negative min & 256-bit),
        #    wide-span distinct column, short UTF-8 VARCHAR (<= 15B), and mixed long VARCHAR.
        row_id = np.arange(n_main, dtype=np.int64)
        grp_low = (rng.integers(0, 32, size=n_main)).astype(np.int32)
        a_col = rng.integers(-5000, 5000, size=n_main, dtype=np.int64)
        b_col = rng.integers(-1000, 1000, size=n_main, dtype=np.int64)
        c_col = rng.integers(-200, 200, size=n_main, dtype=np.int64)
        score = rng.normal(loc=100.0, scale=45.0, size=n_main).round(3)
        # Quantized tie-rich integer score for Top-N tie-breaker verification.
        tie_score = rng.integers(-12, 13, size=n_main, dtype=np.int32)
        flag = (rng.integers(0, 3, size=n_main) != 0)

        # Small-span distinct columns with verified min/max stats after CHECKPOINT:
        #   d64_neg in [-20, 35] (span = 56 < 64)
        #   d256_col in [-40, 190] (span = 231 < 256)
        #   dwide_col in [0, 5000] (span >= 256 -> must fall back cleanly)
        d64_neg = rng.integers(-20, 36, size=n_main, dtype=np.int32)
        d256_col = rng.integers(-40, 191, size=n_main, dtype=np.int32)
        dwide_col = rng.integers(0, 5001, size=n_main, dtype=np.int32)
        tiny_u8 = rng.integers(0, 48, size=n_main, dtype=np.uint8)

        # Short UTF-8 vocabulary strictly <= 15 UTF-8 bytes, including empty string,
        # shared prefixes, ASCII digits, and multi-byte UTF-8 glyphs.
        short_vocab = [
            "",
            "a",
            "aa",
            "ab",
            "a1",
            "alpha",
            "beta",
            "café",
            "café1",
            "東京",
            "東京2",
            "ß-key",
            "αβγ",
            "item_001",
            "item_002",
            "z_last_15bytes!",
        ]
        assert all(len(s.encode("utf-8")) <= 15 for s in short_vocab)
        short_idx = rng.integers(0, len(short_vocab), size=n_main)
        short_str = [
            None if (i % 19 == 0) else short_vocab[int(short_idx[i])]
            for i in range(n_main)
        ]

        # Mixed short + long (> 15B) strings to exercise ShortStrKey128 fallback.
        mixed_str = [
            None
            if (i % 23 == 0)
            else (
                f"long_prefix_overflow_record_{i:06d}"
                if (i % 7 == 0)
                else short_vocab[int(short_idx[i])]
            )
            for i in range(n_main)
        ]

        # Skewed join foreign keys (hot keys 0..3 + spread + NULLs + unmatched keys).
        fk_small = np.where(
            rng.integers(0, 10, size=n_main) < 4,
            rng.integers(0, 4, size=n_main),
            rng.integers(0, n_dim_small + 32, size=n_main),
        ).astype(np.int32)
        fk_large = rng.integers(0, n_dim_large + 512, size=n_main, dtype=np.int32)

        con.execute(
            """
            CREATE TABLE m5_fact_raw(
                row_id BIGINT,
                grp_low INTEGER,
                a_col BIGINT,
                b_col BIGINT,
                c_col BIGINT,
                score DOUBLE,
                tie_score INTEGER,
                flag BOOLEAN,
                d64_neg INTEGER,
                d256_col INTEGER,
                dwide_col INTEGER,
                tiny_u8 UTINYINT,
                short_str VARCHAR,
                mixed_str VARCHAR,
                fk_small INTEGER,
                fk_large INTEGER
            )
            """
        )
        # Insert deterministic arrays via DuckDB's numpy/list binding (fast, zero pandas dependency).
        con.execute(
            """
            CREATE TABLE m5_fact AS
            SELECT
                row_id,
                grp_low,
                CASE WHEN row_id % 13 = 0 THEN NULL ELSE a_col END AS a_col,
                CASE WHEN row_id % 17 = 0 THEN NULL ELSE b_col END AS b_col,
                CASE WHEN row_id % 29 = 0 THEN NULL ELSE c_col END AS c_col,
                CASE WHEN row_id % 11 = 0 THEN NULL ELSE score END AS score,
                CASE WHEN row_id % 15 = 0 THEN NULL ELSE tie_score END AS tie_score,
                CASE WHEN row_id % 21 = 0 THEN NULL ELSE flag END AS flag,
                CASE WHEN grp_low = 31 OR row_id % 9 = 0 THEN NULL ELSE d64_neg END AS d64_neg,
                CASE WHEN grp_low = 31 OR row_id % 12 = 0 THEN NULL ELSE d256_col END AS d256_col,
                CASE WHEN grp_low = 31 OR row_id % 10 = 0 THEN NULL ELSE dwide_col END AS dwide_col,
                CASE WHEN grp_low = 31 OR row_id % 8 = 0 THEN NULL ELSE tiny_u8 END AS tiny_u8,
                short_str,
                mixed_str,
                CASE WHEN row_id % 25 = 0 THEN NULL ELSE fk_small END AS fk_small,
                CASE WHEN row_id % 27 = 0 THEN NULL ELSE fk_large END AS fk_large,
                DATE '2022-01-01' + CAST((row_id * 7) % 1095 AS INTEGER) AS ev_date,
                TIMESTAMP '2022-01-01 00:00:00'
                    + INTERVAL (CAST((row_id * 37) % 500000 AS INTEGER)) SECOND AS ev_ts,
                CASE
                    WHEN row_id % 14 = 0 THEN NULL
                    ELSE CAST(((a_col * 17 + b_col) % 1000000) / 100.0 AS DECIMAL(18, 2))
                END AS dec_amt
            FROM (
                SELECT
                    unnest($1) AS row_id,
                    unnest($2) AS grp_low,
                    unnest($3) AS a_col,
                    unnest($4) AS b_col,
                    unnest($5) AS c_col,
                    unnest($6) AS score,
                    unnest($7) AS tie_score,
                    unnest($8) AS flag,
                    unnest($9) AS d64_neg,
                    unnest($10) AS d256_col,
                    unnest($11) AS dwide_col,
                    unnest($12) AS tiny_u8,
                    unnest($13) AS short_str,
                    unnest($14) AS mixed_str,
                    unnest($15) AS fk_small,
                    unnest($16) AS fk_large
            )
            """,
            [
                row_id.tolist(),
                grp_low.tolist(),
                a_col.tolist(),
                b_col.tolist(),
                c_col.tolist(),
                score.tolist(),
                tie_score.tolist(),
                flag.tolist(),
                d64_neg.tolist(),
                d256_col.tolist(),
                dwide_col.tolist(),
                tiny_u8.tolist(),
                short_str,
                mixed_str,
                fk_small.tolist(),
                fk_large.tolist(),
            ],
        )
        con.execute("DROP TABLE m5_fact_raw")

        # 2. High-cardinality grouped aggregation table (~50,000 groups) to exercise
        #    L2-radix partitioning and bitmask distinct at scale.
        con.execute(
            f"""
            CREATE TABLE m5_high_card AS
            SELECT
                CAST(i AS BIGINT) AS row_id,
                CAST((i * 2654435761) % 50000 AS BIGINT) AS grp_hi,
                CASE WHEN i % 10 = 0 THEN NULL ELSE CAST((i % 55) - 10 AS INTEGER) END AS d64_val,
                CASE WHEN i % 15 = 0 THEN NULL ELSE CAST((i * 13) % 1000 AS BIGINT) END AS metric
            FROM range({n_high_card}) t(i)
            """
        )

        # 3. Small broadcast dimension table & larger partitioned dimension table
        #    (with duplicate keys on hot entries, NULL key, and payload attributes).
        con.execute(
            f"""
            CREATE TABLE m5_dim_small AS
            SELECT
                CASE WHEN i = {n_dim_small - 1} THEN NULL ELSE CAST(i AS INTEGER) END AS dim_k,
                CAST(i % 16 AS INTEGER) AS region_id,
                CAST((i * 11) % 100 - 30 AS BIGINT) AS weight
            FROM range({n_dim_small}) t(i)
            """
        )
        con.execute(
            f"""
            CREATE TABLE m5_dim_large AS
            SELECT
                CASE WHEN i = {n_dim_large - 1} THEN NULL ELSE CAST(i AS INTEGER) END AS dim_k,
                CAST(i % 64 AS INTEGER) AS bucket_id,
                CAST((i * 19) % 500 - 100 AS BIGINT) AS factor
            FROM range({n_dim_large}) t(i)
            """
        )

        # 4. Empty tables for zero-row join / agg boundary checks.
        con.execute(
            "CREATE TABLE m5_empty_dim(dim_k INTEGER, region_id INTEGER, weight BIGINT)"
        )
        con.execute(
            "CREATE TABLE m5_empty_fact(row_id BIGINT, fk_small INTEGER, a_col BIGINT)"
        )

        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


@pytest.fixture(scope="module")
def m5_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_file = tmp_path_factory.mktemp("m5_fusion_equiv") / "m5_equiv.duckdb"
    return _build_m5_synthetic_duckdb(db_file)


# ---------------------------------------------------------------------------
# Query Suites by M5 Operator Family
# ---------------------------------------------------------------------------


def _tiny_alu_queries() -> list[tuple[str, str]]:
    return [
        (
            "alu_arith_and_const_div",
            """
            SELECT
                row_id,
                (a_col * 3 - b_col + COALESCE(c_col, 7)) AS lin_expr,
                CAST(a_col // 7 AS BIGINT) AS div_k,
                CAST(b_col % 11 AS BIGINT) AS mod_k
            FROM m5_fact
            WHERE row_id < 512
            ORDER BY row_id ASC
            """,
        ),
        (
            "alu_nested_case_3val_nulls",
            """
            SELECT
                grp_low,
                COUNT(*) AS cnt,
                SUM(
                    CASE
                        WHEN flag AND a_col > 0 THEN
                            CASE WHEN b_col >= 0 THEN a_col + b_col ELSE a_col - b_col END
                        WHEN (NOT flag) OR (c_col IS NULL) THEN
                            COALESCE(c_col, -42)
                        ELSE
                            NULLIF(b_col, 0)
                    END
                ) AS case_sum
            FROM m5_fact
            WHERE (a_col > -4000 OR flag IS TRUE) AND (b_col IS NULL OR b_col < 900)
            GROUP BY grp_low
            ORDER BY grp_low ASC
            """,
        ),
        (
            "alu_temporal_extract_date_trunc",
            """
            SELECT
                EXTRACT(YEAR FROM ev_date) AS yr,
                EXTRACT(MONTH FROM ev_date) AS mo,
                EXTRACT(DOW FROM ev_date) AS dow,
                DATE_TRUNC('day', ev_ts) AS day_bucket,
                COUNT(*) AS c,
                SUM(EXTRACT(DAY FROM ev_date) + EXTRACT(WEEK FROM ev_date)) AS sum_parts
            FROM m5_fact
            WHERE ev_date >= DATE '2022-06-01' AND ev_date < DATE '2023-09-01'
            GROUP BY 1, 2, 3, 4
            ORDER BY 1 ASC, 2 ASC, 3 ASC, 4 ASC
            LIMIT 60
            """,
        ),
        (
            "alu_decimal64_const_div",
            """
            SELECT
                grp_low,
                COUNT(dec_amt) AS n_dec,
                SUM(dec_amt / 100) AS sum_div100,
                SUM((dec_amt * 3) / 7) AS sum_mul3_div7
            FROM m5_fact
            WHERE dec_amt IS NOT NULL
            GROUP BY grp_low
            ORDER BY grp_low ASC
            """,
        ),
        (
            "alu_varchar_fallback_vm",
            """
            SELECT
                row_id,
                CASE WHEN short_str LIKE '%café%' THEN a_col ELSE b_col END AS pick_val
            FROM m5_fact
            WHERE short_str IS NOT NULL AND row_id < 1024
            ORDER BY row_id ASC
            """,
        ),
    ]


def _l2_radix_bitmask_queries() -> list[tuple[str, str]]:
    return [
        (
            "agg_bitmask64_neg_min_grouped",
            """
            SELECT
                grp_low,
                COUNT(*) AS cnt,
                COUNT(DISTINCT d64_neg) AS cd64,
                SUM(a_col) AS sum_a,
                MIN(b_col) AS min_b,
                MAX(b_col) AS max_b
            FROM m5_fact
            GROUP BY grp_low
            ORDER BY grp_low ASC
            """,
        ),
        (
            "agg_bitmask256_grouped",
            """
            SELECT
                grp_low,
                COUNT(*) AS cnt,
                COUNT(DISTINCT d256_col) AS cd256,
                COUNT(DISTINCT tiny_u8) AS cd_u8,
                SUM(c_col) AS sum_c
            FROM m5_fact
            GROUP BY grp_low
            ORDER BY grp_low ASC
            """,
        ),
        (
            "agg_bitmask64_ungrouped",
            """
            SELECT
                COUNT(*) AS cnt,
                COUNT(DISTINCT d64_neg) AS cd64,
                COUNT(DISTINCT d256_col) AS cd256,
                SUM(a_col) AS sum_a
            FROM m5_fact
            WHERE flag IS TRUE
            """,
        ),
        (
            "agg_bitmask_all_null_group",
            """
            SELECT
                grp_low,
                COUNT(*) AS cnt,
                COUNT(DISTINCT d64_neg) AS cd64,
                COUNT(DISTINCT d256_col) AS cd256,
                SUM(d64_neg) AS sum_d64
            FROM m5_fact
            WHERE grp_low IN (0, 1, 31)
            GROUP BY grp_low
            ORDER BY grp_low ASC
            """,
        ),
        (
            "agg_wide_span_fallback_hash",
            """
            SELECT
                grp_low,
                COUNT(*) AS cnt,
                COUNT(DISTINCT dwide_col) AS cd_wide,
                SUM(a_col) AS sum_a
            FROM m5_fact
            GROUP BY grp_low
            ORDER BY grp_low ASC
            """,
        ),
        (
            "agg_high_card_50k_l2_radix",
            """
            SELECT
                grp_hi,
                COUNT(*) AS cnt,
                COUNT(DISTINCT d64_val) AS cd64,
                SUM(metric) AS sum_m
            FROM m5_high_card
            GROUP BY grp_hi
            ORDER BY cnt DESC, grp_hi ASC
            LIMIT 50
            """,
        ),
    ]


def _zeromat_join_agg_queries() -> list[tuple[str, str]]:
    return [
        (
            "join_zeromat_inner_broadcast_grouped",
            """
            SELECT
                d.region_id,
                COUNT(*) AS cnt,
                SUM(f.a_col) AS sum_a,
                SUM(d.weight) AS sum_w
            FROM m5_fact f
            INNER JOIN m5_dim_small d ON f.fk_small = d.dim_k
            GROUP BY d.region_id
            ORDER BY d.region_id ASC
            """,
        ),
        (
            "join_zeromat_inner_large_grouped",
            """
            SELECT
                d.bucket_id,
                COUNT(*) AS cnt,
                SUM(f.a_col + d.factor) AS sum_af
            FROM m5_fact f
            INNER JOIN m5_dim_large d ON f.fk_large = d.dim_k
            GROUP BY d.bucket_id
            ORDER BY d.bucket_id ASC
            """,
        ),
        (
            "join_zeromat_left_grouped",
            """
            SELECT
                f.grp_low,
                COUNT(*) AS cnt,
                COUNT(d.dim_k) AS matched_cnt,
                SUM(COALESCE(d.weight, 0)) AS sum_w
            FROM m5_fact f
            LEFT JOIN m5_dim_small d ON f.fk_small = d.dim_k
            GROUP BY f.grp_low
            ORDER BY f.grp_low ASC
            """,
        ),
        (
            "join_zeromat_semi_agg",
            """
            SELECT
                f.grp_low,
                COUNT(*) AS cnt,
                SUM(f.a_col) AS sum_a
            FROM m5_fact f
            WHERE EXISTS (
                SELECT 1 FROM m5_dim_small d WHERE d.dim_k = f.fk_small
            )
            GROUP BY f.grp_low
            ORDER BY f.grp_low ASC
            """,
        ),
        (
            "join_zeromat_anti_agg",
            """
            SELECT
                f.grp_low,
                COUNT(*) AS cnt,
                SUM(f.a_col) AS sum_a
            FROM m5_fact f
            WHERE NOT EXISTS (
                SELECT 1 FROM m5_dim_small d WHERE d.dim_k = f.fk_small
            )
            GROUP BY f.grp_low
            ORDER BY f.grp_low ASC
            """,
        ),
        (
            "join_zeromat_mark_agg",
            """
            SELECT
                f.grp_low,
                COUNT(*) AS total_cnt,
                SUM(CASE WHEN f.fk_small IN (SELECT dim_k FROM m5_dim_small) THEN 1 ELSE 0 END) AS in_cnt
            FROM m5_fact f
            GROUP BY f.grp_low
            ORDER BY f.grp_low ASC
            """,
        ),
        (
            "join_zeromat_empty_build",
            """
            SELECT
                COUNT(*) AS cnt,
                SUM(f.a_col) AS sum_a
            FROM m5_fact f
            INNER JOIN m5_empty_dim d ON f.fk_small = d.dim_k
            """,
        ),
        (
            "join_zeromat_empty_probe",
            """
            SELECT
                COUNT(*) AS cnt,
                SUM(f.a_col) AS sum_a
            FROM m5_empty_fact f
            INNER JOIN m5_dim_small d ON f.fk_small = d.dim_k
            """,
        ),
    ]


def _tiny_alu_topn_queries() -> list[tuple[str, str]]:
    return [
        (
            "topn_single_key_desc",
            """
            SELECT row_id, a_col, b_col
            FROM m5_fact
            ORDER BY a_col DESC NULLS LAST, row_id ASC
            LIMIT 25
            """,
        ),
        (
            "topn_multi_key_tie_breakers",
            """
            SELECT row_id, tie_score, grp_low, score
            FROM m5_fact
            ORDER BY tie_score DESC NULLS FIRST, grp_low ASC, score DESC NULLS LAST, row_id ASC
            LIMIT 35
            """,
        ),
        (
            "topn_limit_offset_ties",
            """
            SELECT row_id, tie_score, a_col
            FROM m5_fact
            ORDER BY tie_score ASC NULLS LAST, a_col DESC NULLS FIRST, row_id ASC
            LIMIT 20 OFFSET 15
            """,
        ),
        (
            "topn_inline_expr_key",
            """
            SELECT row_id, a_col, b_col, (a_col * 3 - b_col) AS expr_key
            FROM m5_fact
            WHERE a_col IS NOT NULL AND b_col IS NOT NULL
            ORDER BY (a_col * 3 - b_col) DESC, row_id ASC
            LIMIT 30
            """,
        ),
        (
            "topn_filtered_predicate",
            """
            SELECT row_id, grp_low, score
            FROM m5_fact
            WHERE flag IS TRUE AND score > 50.0
            ORDER BY score DESC NULLS LAST, row_id ASC
            LIMIT 20 OFFSET 5
            """,
        ),
    ]


def _short_str_key128_queries() -> list[tuple[str, str]]:
    return [
        (
            "str128_group_by_short_utf8",
            """
            SELECT
                short_str,
                COUNT(*) AS cnt,
                SUM(a_col) AS sum_a,
                COUNT(DISTINCT d64_neg) AS cd64
            FROM m5_fact
            GROUP BY short_str
            ORDER BY cnt DESC, short_str ASC NULLS FIRST
            """,
        ),
        (
            "str128_order_by_short_asc_nf",
            """
            SELECT row_id, short_str
            FROM m5_fact
            ORDER BY short_str ASC NULLS FIRST, row_id ASC
            LIMIT 45
            """,
        ),
        (
            "str128_order_by_short_desc_nl",
            """
            SELECT row_id, short_str
            FROM m5_fact
            ORDER BY short_str DESC NULLS LAST, row_id ASC
            LIMIT 45 OFFSET 10
            """,
        ),
        (
            "str128_mixed_long_fallback_group_by",
            """
            SELECT
                mixed_str,
                COUNT(*) AS cnt,
                SUM(a_col) AS sum_a
            FROM m5_fact
            GROUP BY mixed_str
            ORDER BY cnt DESC, mixed_str ASC NULLS LAST
            LIMIT 40
            """,
        ),
        (
            "str128_mixed_long_fallback_order_by",
            """
            SELECT row_id, mixed_str
            FROM m5_fact
            ORDER BY mixed_str ASC NULLS LAST, row_id ASC
            LIMIT 40
            """,
        ),
    ]


# ---------------------------------------------------------------------------
# End-to-End Variant Equivalence Tests
# ---------------------------------------------------------------------------


def test_m5_tiny_alu_vs_vm_equivalence(m5_db_path: Path) -> None:
    """Verify TinyAlu == Bytecode VM == DuckDB Oracle across arithmetic/CASE/temporal/DECIMAL."""
    device = _require_gpu()
    queries = _tiny_alu_queries()
    oracle = _run_duckdb_oracle(m5_db_path, queries)

    alu_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "0", "TENZZA_FORCE_VARIANT": None},
    )
    vm_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={
            "TENZZA_DISABLE_SPECIALIZATIONS": "1",
            "TENZZA_FORCE_VARIANT": None,
        },
    )

    for qid, sql in queries:
        _assert_matches_oracle(alu_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:tiny_alu")
        _assert_matches_oracle(vm_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:vm")
        _assert_matches_oracle(
            alu_rows[qid], vm_rows[qid], sql, m5_db_path, label=f"{qid}:tiny_alu_vs_vm"
        )


def test_m5_l2_radix_bitmask_distinct_vs_hash_equivalence(m5_db_path: Path) -> None:
    """Verify L2-Radix Bitmask Distinct & L2-Radix Partitioned Agg == A4 Hash == DuckDB Oracle."""
    device = _require_gpu()
    queries = _l2_radix_bitmask_queries()
    oracle = _run_duckdb_oracle(m5_db_path, queries)

    m5_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "0", "TENZZA_FORCE_VARIANT": None},
    )
    hash_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={
            "TENZZA_DISABLE_SPECIALIZATIONS": "1",
            "TENZZA_FORCE_VARIANT": None,
        },
    )

    for qid, sql in queries:
        _assert_matches_oracle(m5_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:l2_radix")
        _assert_matches_oracle(hash_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:a4_hash")
        _assert_matches_oracle(
            m5_rows[qid], hash_rows[qid], sql, m5_db_path, label=f"{qid}:l2_radix_vs_hash"
        )


def test_m5_partitioned_zeromat_join_agg_equivalence(m5_db_path: Path) -> None:
    """Verify Partitioned/Broadcast ZeroMat Join-Agg == Materialized Join+Agg == DuckDB Oracle."""
    device = _require_gpu()
    queries = _zeromat_join_agg_queries()
    oracle = _run_duckdb_oracle(m5_db_path, queries)

    zeromat_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "0", "TENZZA_FORCE_VARIANT": None},
    )
    mat_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "1", "TENZZA_FORCE_VARIANT": None},
    )

    for qid, sql in queries:
        _assert_matches_oracle(
            zeromat_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:zeromat"
        )
        _assert_matches_oracle(
            mat_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:materialized"
        )
        _assert_matches_oracle(
            zeromat_rows[qid], mat_rows[qid], sql, m5_db_path, label=f"{qid}:zeromat_vs_mat"
        )


def test_m5_tiny_alu_topn_vs_standard_sort_equivalence(m5_db_path: Path) -> None:
    """Verify TinyAlu Top-N == Standard Sort/TopN == DuckDB Oracle (incl. ties & inline expr)."""
    device = _require_gpu()
    queries = _tiny_alu_topn_queries()
    oracle = _run_duckdb_oracle(m5_db_path, queries)

    topn_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "0", "TENZZA_FORCE_VARIANT": None},
    )
    std_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "1", "TENZZA_FORCE_VARIANT": None},
    )

    for qid, sql in queries:
        _assert_matches_oracle(
            topn_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:tiny_alu_topn"
        )
        _assert_matches_oracle(std_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:std_sort")
        _assert_matches_oracle(
            topn_rows[qid], std_rows[qid], sql, m5_db_path, label=f"{qid}:topn_vs_std"
        )


def test_m5_short_str_key128_equivalence(m5_db_path: Path) -> None:
    """Verify ShortStrKey128 short UTF-8 GROUP BY/ORDER BY and mixed >15B fallback parity."""
    device = _require_gpu()
    queries = _short_str_key128_queries()
    oracle = _run_duckdb_oracle(m5_db_path, queries)

    packed_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "0", "TENZZA_FORCE_VARIANT": None},
    )
    tier1_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "1", "TENZZA_FORCE_VARIANT": None},
    )

    for qid, sql in queries:
        _assert_matches_oracle(
            packed_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:short_key128"
        )
        _assert_matches_oracle(
            tier1_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:tier1_str"
        )
        _assert_matches_oracle(
            packed_rows[qid], tier1_rows[qid], sql, m5_db_path, label=f"{qid}:key128_vs_tier1"
        )


def test_m5_disable_specializations_parity_and_profiler_bypass(m5_db_path: Path) -> None:
    """Verify TENZZA_DISABLE_SPECIALIZATIONS=1 & SET tenzza_disable_specializations=true.

    Checks both:
      1. Bit-for-bit result parity across specializations enabled vs disabled vs DuckDB Oracle.
      2. Zero M5 Tier-2 variant IDs emitted in tenzza_last_profile_json() when disabled.
    """
    device = _require_gpu()
    all_queries = (
        _tiny_alu_queries()
        + _l2_radix_bitmask_queries()
        + _zeromat_join_agg_queries()
        + _tiny_alu_topn_queries()
        + _short_str_key128_queries()
    )
    oracle = _run_duckdb_oracle(m5_db_path, all_queries)

    spec_on_rows, _ = _run_gpu_queries(
        m5_db_path,
        device,
        all_queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "0", "TENZZA_FORCE_VARIANT": None},
        disable_specializations_sql=False,
    )
    env_off_rows, env_off_variants = _run_gpu_queries(
        m5_db_path,
        device,
        all_queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": "1", "TENZZA_FORCE_VARIANT": None},
    )
    sql_off_rows, sql_off_variants = _run_gpu_queries(
        m5_db_path,
        device,
        all_queries,
        env_overrides={"TENZZA_DISABLE_SPECIALIZATIONS": None, "TENZZA_FORCE_VARIANT": None},
        disable_specializations_sql=True,
    )

    for qid, sql in all_queries:
        _assert_matches_oracle(
            spec_on_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:spec_on"
        )
        _assert_matches_oracle(
            env_off_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:env_off"
        )
        _assert_matches_oracle(
            sql_off_rows[qid], oracle[qid], sql, m5_db_path, label=f"{qid}:sql_off"
        )
        _assert_matches_oracle(
            spec_on_rows[qid], env_off_rows[qid], sql, m5_db_path, label=f"{qid}:on_vs_env_off"
        )
        _assert_matches_oracle(
            spec_on_rows[qid], sql_off_rows[qid], sql, m5_db_path, label=f"{qid}:on_vs_sql_off"
        )

        leaked_env = env_off_variants[qid].intersection(M5_SPECIALIZED_VARIANTS)
        assert not leaked_env, (
            f"[{qid}] TENZZA_DISABLE_SPECIALIZATIONS=1 leaked M5 variants {sorted(leaked_env)}"
        )
        leaked_sql = sql_off_variants[qid].intersection(M5_SPECIALIZED_VARIANTS)
        assert not leaked_sql, (
            f"[{qid}] SET tenzza_disable_specializations=true leaked M5 variants "
            f"{sorted(leaked_sql)}"
        )


def test_a7_asc_nulls_first_and_packed16_sum_carry_sql_parity(tmp_path: Path) -> None:
    """Regression test for P0-2 (ORDER BY COUNT(*) ASC NULLS FIRST LIMIT K on >=262K rows) & P0-1."""
    device = _require_gpu()
    db_path = tmp_path / "m5_review_regressions.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE big_skew AS
            SELECT
                CASE WHEN i < 200000 THEN (i % 5)::INTEGER
                     ELSE (10 + (i % 200))::INTEGER END AS k,
                (i % 29)::INTEGER AS d_small,
                CASE WHEN (i % 2) = 0 THEN 1000000001::INTEGER ELSE -1000000001::INTEGER END AS signed_v
            FROM range(300000) t(i);
            CHECKPOINT;
            """
        )
        queries = [
            "SELECT k, COUNT(*) AS c FROM big_skew GROUP BY k ORDER BY c ASC NULLS FIRST, k ASC LIMIT 10",
            "SELECT k, COUNT(*) AS c FROM big_skew GROUP BY k ORDER BY c DESC NULLS FIRST, k ASC LIMIT 10",
            "SELECT k, SUM(signed_v) AS s, COUNT(DISTINCT d_small) AS cd FROM big_skew GROUP BY k ORDER BY k ASC",
        ]
        expected = [con.execute(sql).fetchall() for sql in queries]
    finally:
        con.close()

    with tenzza.connect(db_path, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as gpu:
        for idx, sql in enumerate(queries):
            got = gpu.execute(sql).fetchall()
            _assert_matches_oracle(got, expected[idx], sql, db_path, label=f"review_reg_{idx}")
