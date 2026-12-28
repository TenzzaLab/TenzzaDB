# SPDX-License-Identifier: Apache-2.0
"""Regression tests for universal nullable FOR+BitPacking, nullable RLE,
nullable CONST_VAL, and nullable integer/DECIMAL/DATE width narrowing in
`engine/storage/fixed_comp_tzdb_upload.hip`.

Verifies:
  1. Multi-RG `.tzdb` table (524,425 rows = 8 full RGs of 65,536 rows + 1 partial
     tail RG of 137 rows, non-multiple of 64/2048) covering:
     - Nullable INT64 / INT32 / UINTEGER / USMALLINT / DECIMAL(12,2) / DATE
       columns with 0.1%, 5%, 50%, and 100% (all-NULL RG) NULL rates.
     - Mixed all-valid RGs, bitmask RGs, all-NULL RGs, and partial-word tail RGs
       within the SAME column.
     - Nullable FOR+BitPacking (narrow delta range on wide INT64 / DECIMAL / DATE).
     - Nullable signed & unsigned integer width narrowing (INT64 in [-1000, 1000] -> INT16,
       INT64 near INT32_MIN/INT32_MAX -> INT32, INT32 in [0, 63] -> INT8,
       UINTEGER in [0, 5000] -> UINT16, USMALLINT in [0, 100] -> UINT8).
     - Nullable RLE + mixed all-valid/bitmask RGs.
     - Nullable CONST_VAL (constant non-NULL value with 50% NULLs) + all-NULL RG.
  2. Exact DuckDB 1.3.0 parity across scans, filters (IS NULL, IS NOT NULL,
     =, <, BETWEEN, IN), joins, grouped/ungrouped aggs (SUM, AVG, MIN, MAX,
     COUNT, COUNT(DISTINCT)), sorts, and windows in BOTH DS=0 and DS=1
     (`TENZZA_DISABLE_SPECIALIZATIONS` unset and `"1"`).
  3. `storage_backend == "tzdb"`, `cpu_fallback_executions == 0`,
     `eviction_count == 0`, and `resident_bytes` significantly smaller than
     raw uncompressed flat size (proving nullable VRAM compression engaged).
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402

TAIL_RG_ROWS = 137
N_ROWS = 524_288 + TAIL_RG_ROWS
RG_SIZE = 65_536

# Raw flat byte width of the 11 nullable fixed-width columns in `nullable_facts`:
#   grp_key (4) + narrow_i64_neg (8) + for_bp_i64 (8) + boundary_i64 (8) +
#   dec_12_2 (8) + ev_date (4) + half_null_const (8) + rle_nullable (4) +
#   mixed_null_rates (4) + u32_narrow_nullable (4) + u16_narrow_1b (2)
#   = 62 bytes/row -> 32,514,350 bytes (31.0 MiB) before bitmasks.
RAW_NULLABLE_BYTES_PER_ROW = 4 + 8 + 8 + 8 + 8 + 4 + 8 + 4 + 4 + 4 + 2
RAW_NULLABLE_FLAT_BYTES = N_ROWS * RAW_NULLABLE_BYTES_PER_ROW


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Nullable FixedComp VRAM compression suite requires a CUDA or ROCm/HIP GPU",
)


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
                if math.isnan(ev):
                    assert math.isnan(av), f"{ctx}: row {idx} col {ci}: {av!r} != NaN"
                else:
                    assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                        f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                    )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _json_encode_val(v: Any) -> Any:
    if isinstance(v, Decimal):
        return {"__decimal__": str(v)}
    if isinstance(v, datetime.date) and not isinstance(v, datetime.datetime):
        return {"__date__": v.isoformat()}
    return v


def _json_decode_val(v: Any) -> Any:
    if isinstance(v, dict):
        if "__decimal__" in v:
            return Decimal(v["__decimal__"])
        if "__date__" in v:
            return datetime.date.fromisoformat(v["__date__"])
    return v


def _create_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    schemas: list[tuple[str, str]] = []
    try:
        for tbl in tables:
            cols = ref.execute(f"DESCRIBE {tbl}").fetchall()
            col_defs = ", ".join(
                f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
            )
            schemas.append((tbl, col_defs))
    finally:
        ref.close()

    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        for tbl, col_defs in schemas:
            sh.execute(f"CREATE TABLE {tbl} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _export_companion_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = RG_SIZE
) -> Path:
    _create_shell_db(shell_db, ref_db, [table_name])
    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=device, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    finally:
        writer.close()
    return tzdb_path


def _copy_dim_tables_to_shell(shell_db: Path, ref_db: Path) -> None:
    con = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        con.execute(f"ATTACH '{ref_db}' AS src (READ_ONLY)")
        con.execute("CREATE TABLE dim_keys AS SELECT * FROM src.dim_keys")
        con.execute("CREATE TABLE dim_rle AS SELECT * FROM src.dim_rle")
        con.execute("DETACH src")
        con.execute("CHECKPOINT")
    finally:
        con.close()


def build_nullable_fixed_comp_db(db_path: Path, n_rows: int = N_ROWS) -> None:
    """Build a 524,425-row (8 full RGs x 65,536 + partial 9th tail RG of 137 rows)
    synthetic dataset exercising:
      - grp_key (INT32 -> 1B narrowed): RG 0-1 all-valid, RG 2-8 0.1% NULLs.
      - narrow_i64_neg (INT64 -> 2B narrowed): [-1000, 1000] with 5% NULLs.
      - for_bp_i64 (INT64 -> 10-bit FOR_BP): RG 0 all-valid, RG 1-5 & 7-8 5% NULLs,
        RG 6 100% all-NULL, values in [10_000_000_000, 10_000_000_999].
      - boundary_i64 (INT64 -> 4B narrowed): values at INT32_MIN/INT32_MAX boundary
        with 5% NULLs.
      - dec_12_2 (DECIMAL(12,2) / INT64 -> 4B + 18-bit FOR_BP): [-1000.00, 1000.00]
        with 5% NULLs and RG 5 100% all-NULL.
      - ev_date (DATE / INT32 -> 11-bit FOR_BP): 1800-day range with 0.1% NULLs.
      - half_null_const (INT64): RG 0-3 nullable CONST_VAL (42, 50% NULLs),
        RG 4-6 & 8 1B narrowed [-50, 50] (50% NULLs), RG 7 100% all-NULL.
      - rle_nullable (INT32 -> nullable RLE): RG 0-5 & 8 run-aligned 5% NULLs,
        RG 6 all-valid RLE, RG 7 run-aligned 50% NULLs.
      - mixed_null_rates (INT32 -> 2B narrowed + FOR_BP): RG 0-1 0% NULL,
        RG 2-3 0.1% NULL, RG 4-5 50% NULL, RG 6 100% NULL, RG 7-8 5% NULL.
      - u32_narrow_nullable (UINTEGER -> 2B unsigned narrowed): [0, 5000] with
        RG 0-1 all-valid, RG 2-5 & 7-8 5% NULLs, RG 6 100% all-NULL.
      - u16_narrow_1b (USMALLINT -> 1B unsigned narrowed): [0, 100] with 5% NULLs
        across all RGs including partial tail RG 8.
    """
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE nullable_facts AS
            SELECT
                i::BIGINT AS row_id,
                CASE
                    WHEN (i // {RG_SIZE}) < 2 THEN (i % 64)::INTEGER
                    WHEN i % 997 = 0 OR i = 524355 THEN NULL
                    ELSE (i % 64)::INTEGER
                END AS grp_key,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    ELSE (((i * 37) % 2001) - 1000)::BIGINT
                END AS narrow_i64_neg,
                CASE
                    WHEN (i // {RG_SIZE}) = 6 THEN NULL
                    WHEN (i // {RG_SIZE}) = 0 THEN (10000000000 + ((i * 17) % 1000))::BIGINT
                    WHEN i % 23 = 0 THEN NULL
                    ELSE (10000000000 + ((i * 17) % 1000))::BIGINT
                END AS for_bp_i64,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN -2147483648::BIGINT
                    WHEN i % 7 = 1 THEN 2147483647::BIGINT
                    WHEN i % 7 = 2 THEN -2147483647::BIGINT
                    WHEN i % 7 = 3 THEN 2147483646::BIGINT
                    ELSE (((i * 1000003) % 2000000) - 1000000)::BIGINT
                END AS boundary_i64,
                CASE
                    WHEN (i // {RG_SIZE}) = 5 THEN NULL
                    WHEN i % 29 = 0 THEN NULL
                    ELSE CAST(((((i * 29) % 200001) - 100000)::DOUBLE) / 100.0 AS DECIMAL(12,2))
                END AS dec_12_2,
                CASE
                    WHEN i % 1009 = 0 OR i = 524355 THEN NULL
                    ELSE DATE '2020-01-01' + ((i * 13) % 1800)::INTEGER
                END AS ev_date,
                CASE
                    WHEN (i // {RG_SIZE}) = 7 THEN NULL
                    WHEN i % 2 = 0 THEN NULL
                    WHEN (i // {RG_SIZE}) < 4 THEN 42::BIGINT
                    ELSE (((i * 7) % 101) - 50)::BIGINT
                END AS half_null_const,
                CASE
                    WHEN (i // {RG_SIZE}) = 6 THEN ((i // 128) % 200)::INTEGER
                    WHEN (i // {RG_SIZE}) = 7 AND ((i // 64) % 2 = 0) THEN NULL
                    WHEN (i // 128) % 20 = 0 OR (i >= 524288 AND ((i - 524288) // 16) % 3 = 1) THEN NULL
                    ELSE ((i // 128) % 200)::INTEGER
                END AS rle_nullable,
                CASE
                    WHEN (i // {RG_SIZE}) < 2 THEN (((i * 23) % 500) - 250)::INTEGER
                    WHEN (i // {RG_SIZE}) < 4 THEN
                        CASE WHEN i % 1013 = 0 THEN NULL ELSE (((i * 23) % 500) - 250)::INTEGER END
                    WHEN (i // {RG_SIZE}) < 6 THEN
                        CASE WHEN i % 2 = 1 THEN NULL ELSE (((i * 23) % 500) - 250)::INTEGER END
                    WHEN (i // {RG_SIZE}) = 6 THEN NULL
                    ELSE
                        CASE WHEN i % 21 = 0 THEN NULL ELSE (((i * 23) % 500) - 250)::INTEGER END
                END AS mixed_null_rates,
                CASE
                    WHEN (i // {RG_SIZE}) = 6 THEN NULL
                    WHEN (i // {RG_SIZE}) < 2 THEN ((i * 11) % 121)::UINTEGER
                    WHEN i % 31 = 0 THEN NULL
                    ELSE ((i * 41) % 5001)::UINTEGER
                END AS u32_narrow_nullable,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    ELSE ((i * 13) % 101)::USMALLINT
                END AS u16_narrow_1b
            FROM range({n_rows}) t(i);

            CREATE TABLE dim_keys AS
            SELECT
                k::INTEGER AS grp_key,
                ((k % 8) + 1)::INTEGER AS tier_id,
                (k * 10 - 300)::BIGINT AS weight_val
            FROM range(64) t(k);

            CREATE TABLE dim_rle AS
            SELECT
                (k * 5)::INTEGER AS rle_val,
                (k % 7)::INTEGER AS bucket_id
            FROM range(40) t(k);

            CHECKPOINT;
            """
        )
    finally:
        con.close()


SINGLE_TABLE_PARITY_QUERIES: list[tuple[str, str]] = [
    # 1. Scans across mixed all-valid, bitmask, all-NULL, and partial tail RGs
    (
        "scan_mixed_rgs_sample",
        "SELECT row_id, grp_key, narrow_i64_neg, for_bp_i64, boundary_i64, "
        "dec_12_2, ev_date, half_null_const, rle_nullable, mixed_null_rates, "
        "u32_narrow_nullable, u16_narrow_1b "
        "FROM nullable_facts "
        "WHERE row_id IN (0, 1, 20, 65535, 65536, 131072, 327680, 393216, 458752, 524288, 524355, 524424) "
        "ORDER BY row_id",
    ),
    (
        "scan_partial_tail_rg_exact",
        "SELECT row_id, grp_key, narrow_i64_neg, for_bp_i64, boundary_i64, "
        "dec_12_2, ev_date, half_null_const, rle_nullable, mixed_null_rates, "
        "u32_narrow_nullable, u16_narrow_1b "
        "FROM nullable_facts WHERE row_id >= 524288 ORDER BY row_id",
    ),
    # 2. Filters: IS NULL, IS NOT NULL, =, <, BETWEEN, IN
    (
        "filter_is_null_counts",
        "SELECT "
        "COUNT(*) FILTER (WHERE grp_key IS NULL), "
        "COUNT(*) FILTER (WHERE narrow_i64_neg IS NULL), "
        "COUNT(*) FILTER (WHERE for_bp_i64 IS NULL), "
        "COUNT(*) FILTER (WHERE boundary_i64 IS NULL), "
        "COUNT(*) FILTER (WHERE dec_12_2 IS NULL), "
        "COUNT(*) FILTER (WHERE ev_date IS NULL), "
        "COUNT(*) FILTER (WHERE half_null_const IS NULL), "
        "COUNT(*) FILTER (WHERE rle_nullable IS NULL), "
        "COUNT(*) FILTER (WHERE mixed_null_rates IS NULL), "
        "COUNT(*) FILTER (WHERE u32_narrow_nullable IS NULL), "
        "COUNT(*) FILTER (WHERE u16_narrow_1b IS NULL) "
        "FROM nullable_facts",
    ),
    (
        "filter_is_not_null_and_eq_neg_boundary",
        "SELECT COUNT(*), SUM(narrow_i64_neg), MIN(boundary_i64), MAX(boundary_i64) "
        "FROM nullable_facts "
        "WHERE for_bp_i64 IS NOT NULL AND boundary_i64 = -2147483648",
    ),
    (
        "filter_eq_const_val_hit_and_miss",
        "SELECT "
        "COUNT(*) FILTER (WHERE half_null_const = 42), "
        "COUNT(*) FILTER (WHERE half_null_const = -50), "
        "COUNT(*) FILTER (WHERE half_null_const = 999) "
        "FROM nullable_facts",
    ),
    (
        "filter_lt_negative_and_decimal_date",
        "SELECT COUNT(*), SUM(narrow_i64_neg), SUM(dec_12_2), MIN(ev_date), MAX(ev_date) "
        "FROM nullable_facts "
        "WHERE narrow_i64_neg < -500 AND dec_12_2 < -250.00 AND ev_date < DATE '2022-06-01'",
    ),
    (
        "filter_between_for_bp_and_date",
        "SELECT COUNT(*), SUM(for_bp_i64), AVG(dec_12_2), MIN(for_bp_i64), MAX(for_bp_i64) "
        "FROM nullable_facts "
        "WHERE for_bp_i64 BETWEEN 10000000100 AND 10000000350 "
        "AND ev_date BETWEEN DATE '2021-01-01' AND DATE '2023-12-31'",
    ),
    (
        "filter_in_narrow_rle_const",
        "SELECT COUNT(*), SUM(boundary_i64), SUM(mixed_null_rates), AVG(narrow_i64_neg) "
        "FROM nullable_facts "
        "WHERE grp_key IN (0, 7, 31, 63) "
        "AND rle_nullable IN (0, 5, 42, 100, 199) "
        "AND half_null_const IN (-50, -10, 0, 42)",
    ),
    # 3. Ungrouped Aggs (SUM, AVG, MIN, MAX, COUNT, COUNT(DISTINCT))
    (
        "ungrouped_all_cols_summary",
        "SELECT COUNT(*), "
        "COUNT(grp_key), SUM(grp_key), MIN(grp_key), MAX(grp_key), "
        "COUNT(narrow_i64_neg), SUM(narrow_i64_neg), AVG(narrow_i64_neg), "
        "MIN(narrow_i64_neg), MAX(narrow_i64_neg), "
        "COUNT(for_bp_i64), SUM(for_bp_i64), MIN(for_bp_i64), MAX(for_bp_i64), "
        "COUNT(boundary_i64), SUM(boundary_i64), MIN(boundary_i64), MAX(boundary_i64), "
        "COUNT(dec_12_2), SUM(dec_12_2), AVG(dec_12_2), MIN(dec_12_2), MAX(dec_12_2), "
        "COUNT(ev_date), MIN(ev_date), MAX(ev_date), "
        "COUNT(half_null_const), SUM(half_null_const), MIN(half_null_const), MAX(half_null_const), "
        "COUNT(rle_nullable), SUM(rle_nullable), MIN(rle_nullable), MAX(rle_nullable), "
        "COUNT(mixed_null_rates), SUM(mixed_null_rates), MIN(mixed_null_rates), MAX(mixed_null_rates), "
        "COUNT(u32_narrow_nullable), SUM(u32_narrow_nullable), MIN(u32_narrow_nullable), MAX(u32_narrow_nullable), "
        "COUNT(u16_narrow_1b), SUM(u16_narrow_1b), MIN(u16_narrow_1b), MAX(u16_narrow_1b) "
        "FROM nullable_facts",
    ),
    (
        "ungrouped_all_null_rg_slices",
        "SELECT COUNT(*), COUNT(for_bp_i64), SUM(for_bp_i64), MIN(for_bp_i64), "
        "COUNT(mixed_null_rates), SUM(mixed_null_rates), COUNT(u32_narrow_nullable) "
        "FROM nullable_facts WHERE row_id >= 393216 AND row_id < 458752",
    ),
    (
        "ungrouped_count_distinct_all_encodings",
        "SELECT COUNT(DISTINCT grp_key), COUNT(DISTINCT narrow_i64_neg), "
        "COUNT(DISTINCT for_bp_i64), COUNT(DISTINCT dec_12_2), "
        "COUNT(DISTINCT ev_date), COUNT(DISTINCT half_null_const), "
        "COUNT(DISTINCT rle_nullable), COUNT(DISTINCT mixed_null_rates), "
        "COUNT(DISTINCT u32_narrow_nullable), COUNT(DISTINCT u16_narrow_1b) "
        "FROM nullable_facts",
    ),
    (
        "filter_unsigned_narrow_predicates",
        "SELECT COUNT(*), SUM(u32_narrow_nullable), AVG(u16_narrow_1b), "
        "MIN(u32_narrow_nullable), MAX(u16_narrow_1b) "
        "FROM nullable_facts "
        "WHERE u32_narrow_nullable BETWEEN 50 AND 2500 "
        "AND u16_narrow_1b IN (0, 13, 42, 99, 100)",
    ),
    # 4. Grouped Aggs (including NULL groups, narrowed/FOR_BP/RLE/CONST keys, COUNT(DISTINCT))
    (
        "grouped_by_nullable_grp_key",
        "SELECT grp_key, COUNT(*) AS c, COUNT(for_bp_i64) AS c_bp, "
        "SUM(narrow_i64_neg) AS s_neg, AVG(dec_12_2) AS avg_dec, "
        "MIN(boundary_i64) AS mn_b, MAX(boundary_i64) AS mx_b, "
        "COUNT(DISTINCT rle_nullable) AS ndv_rle "
        "FROM nullable_facts "
        "GROUP BY grp_key ORDER BY grp_key NULLS FIRST",
    ),
    (
        "grouped_by_nullable_const_col",
        "SELECT half_null_const, COUNT(*) AS c, SUM(narrow_i64_neg) AS s_neg, "
        "MIN(ev_date) AS mn_d, MAX(ev_date) AS mx_d "
        "FROM nullable_facts "
        "GROUP BY half_null_const ORDER BY half_null_const NULLS FIRST LIMIT 30",
    ),
    (
        "grouped_by_nullable_rle_col",
        "SELECT rle_nullable, COUNT(*) AS c, COUNT(for_bp_i64) AS c_bp, "
        "SUM(dec_12_2) AS s_dec, COUNT(DISTINCT grp_key) AS ndv_g "
        "FROM nullable_facts "
        "GROUP BY rle_nullable ORDER BY c DESC, rle_nullable NULLS LAST LIMIT 25",
    ),
    (
        "grouped_by_nullable_date_for_bp",
        "SELECT ev_date, COUNT(*) AS c, SUM(mixed_null_rates) AS s_mix, "
        "MIN(for_bp_i64) AS mn_bp, MAX(for_bp_i64) AS mx_bp "
        "FROM nullable_facts "
        "WHERE ev_date IS NOT NULL "
        "GROUP BY ev_date ORDER BY ev_date LIMIT 30",
    ),
    # 5. Sorts (NULLS FIRST / NULLS LAST across FOR_BP, boundary, decimal, date)
    (
        "sort_for_bp_nulls_first",
        "SELECT row_id, for_bp_i64, narrow_i64_neg, dec_12_2 "
        "FROM nullable_facts "
        "ORDER BY for_bp_i64 ASC NULLS FIRST, row_id ASC LIMIT 40",
    ),
    (
        "sort_boundary_desc_nulls_last",
        "SELECT row_id, boundary_i64, half_null_const, ev_date "
        "FROM nullable_facts "
        "ORDER BY boundary_i64 DESC NULLS LAST, row_id ASC LIMIT 40",
    ),
    (
        "sort_decimal_and_neg_multi_key",
        "SELECT row_id, dec_12_2, narrow_i64_neg, mixed_null_rates "
        "FROM nullable_facts "
        "WHERE dec_12_2 IS NOT NULL "
        "ORDER BY dec_12_2 ASC, narrow_i64_neg DESC NULLS FIRST, row_id ASC LIMIT 40",
    ),
    # 6. Windows (ROW_NUMBER, SUM/COUNT/MIN/MAX OVER PARTITION BY nullable compressed cols)
    (
        "window_row_number_and_part_sum",
        "SELECT row_id, grp_key, for_bp_i64, rn, part_sum_neg, part_cnt_dec FROM ("
        "  SELECT row_id, grp_key, for_bp_i64, "
        "    ROW_NUMBER() OVER (PARTITION BY grp_key ORDER BY for_bp_i64 DESC NULLS LAST, row_id ASC) AS rn, "
        "    SUM(narrow_i64_neg) OVER (PARTITION BY grp_key) AS part_sum_neg, "
        "    COUNT(dec_12_2) OVER (PARTITION BY grp_key) AS part_cnt_dec "
        "  FROM nullable_facts"
        ") sub WHERE rn <= 2 ORDER BY grp_key NULLS FIRST, rn, row_id",
    ),
    (
        "window_rle_partition_minmax",
        "SELECT rle_nullable, COUNT(*) AS c, MIN(win_min_b), MAX(win_max_d) FROM ("
        "  SELECT rle_nullable, "
        "    MIN(boundary_i64) OVER (PARTITION BY rle_nullable) AS win_min_b, "
        "    MAX(ev_date) OVER (PARTITION BY rle_nullable) AS win_max_d "
        "  FROM nullable_facts"
        ") sub GROUP BY rle_nullable ORDER BY rle_nullable NULLS FIRST LIMIT 25",
    ),
]

JOIN_PARITY_QUERIES: list[tuple[str, str]] = [
    (
        "inner_join_on_nullable_narrow_grp_key",
        "SELECT d.tier_id, COUNT(*) AS c, SUM(f.narrow_i64_neg + d.weight_val) AS s_adj, "
        "SUM(f.dec_12_2) AS s_dec, MIN(f.for_bp_i64) AS mn_bp, MAX(f.boundary_i64) AS mx_b "
        "FROM nullable_facts f INNER JOIN dim_keys d ON f.grp_key = d.grp_key "
        "GROUP BY d.tier_id ORDER BY d.tier_id",
    ),
    (
        "left_join_preserves_null_keys",
        "SELECT d.tier_id, COUNT(*) AS c, COUNT(f.grp_key) AS c_k, "
        "SUM(f.half_null_const) AS s_const, SUM(f.mixed_null_rates) AS s_mix "
        "FROM nullable_facts f LEFT JOIN dim_keys d ON f.grp_key = d.grp_key "
        "GROUP BY d.tier_id ORDER BY d.tier_id NULLS FIRST",
    ),
    (
        "inner_join_on_nullable_rle",
        "SELECT d.bucket_id, COUNT(*) AS c, AVG(f.dec_12_2) AS avg_dec, "
        "MIN(f.ev_date) AS mn_d, MAX(f.ev_date) AS mx_d "
        "FROM nullable_facts f INNER JOIN dim_rle d ON f.rle_nullable = d.rle_val "
        "GROUP BY d.bucket_id ORDER BY d.bucket_id",
    ),
]

VRAM_PROBE_QUERY = (
    "SELECT "
    "COUNT(grp_key), SUM(narrow_i64_neg), SUM(for_bp_i64), SUM(boundary_i64), "
    "SUM(dec_12_2), MIN(ev_date), SUM(half_null_const), SUM(rle_nullable), "
    "SUM(mixed_null_rates), SUM(u32_narrow_nullable), SUM(u16_narrow_1b) "
    "FROM nullable_facts"
)


@pytest.fixture(scope="module")
def nullable_fixed_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("nullable_fixed_comp_vram")
    ref_db = base / "nullable_facts_ref.db"
    shell_db = base / "nullable_facts_tzdb.db"
    build_nullable_fixed_comp_db(ref_db, n_rows=N_ROWS)
    _export_companion_tzdb(ref_db, shell_db, "nullable_facts", _GPU_DEVICE, rg_size=RG_SIZE)
    _copy_dim_tables_to_shell(shell_db, ref_db)
    return ref_db, shell_db


def test_nullable_fixed_comp_full_parity_ds0_and_ds1(
    nullable_fixed_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact DuckDB 1.3.0 parity across scans, filters, aggs, joins, sorts,
    and windows over nullable FOR_BP / RLE / CONST_VAL / width-narrowed .tzdb columns
    in BOTH DS=0 and DS=1, with storage_backend == 'tzdb', zero CPU fallbacks, and
    zero evictions."""
    ref_db, shell_db = nullable_fixed_fixture
    all_queries = SINGLE_TABLE_PARITY_QUERIES + JOIN_PARITY_QUERIES

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in all_queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

        con = tenzza.connect(
            str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=2
        )
        try:
            ev_baseline = int(tenzza.storage_stats(con)["eviction_count"])
            for name, sql in SINGLE_TABLE_PARITY_QUERIES:
                st0 = tenzza.status(con)
                got = con.execute(sql).fetchall()
                st1 = tenzza.status(con)
                sstats = tenzza.storage_stats(con)
                _assert_rows_equal(got, expected[name], f"[ds={disable_spec}] {name}")
                assert int(st1["native_query_executions"]) > int(st0["native_query_executions"]), (
                    f"[ds={disable_spec}] {name}: expected native GPU execution, got {st1}"
                )
                assert int(st1["cpu_fallback_executions"]) == 0, (
                    f"[ds={disable_spec}] {name}: unexpected CPU fallback: {st1}"
                )
                assert sstats["storage_backend"] == "tzdb", (
                    f"[ds={disable_spec}] {name}: expected storage_backend='tzdb', got {sstats}"
                )
                assert int(sstats["eviction_count"]) - ev_baseline == 0, (
                    f"[ds={disable_spec}] {name}: unexpected store eviction: {sstats} (baseline={ev_baseline})"
                )

            for name, sql in JOIN_PARITY_QUERIES:
                st0 = tenzza.status(con)
                got = con.execute(sql).fetchall()
                st1 = tenzza.status(con)
                sstats = tenzza.storage_stats(con)
                _assert_rows_equal(got, expected[name], f"[ds={disable_spec}] {name}")
                assert int(st1["native_query_executions"]) > int(st0["native_query_executions"]), (
                    f"[ds={disable_spec}] {name}: expected native GPU execution, got {st1}"
                )
                assert int(st1["cpu_fallback_executions"]) == 0, (
                    f"[ds={disable_spec}] {name}: unexpected CPU fallback: {st1}"
                )
                assert int(sstats["eviction_count"]) - ev_baseline == 0, (
                    f"[ds={disable_spec}] {name}: unexpected store eviction: {sstats} (baseline={ev_baseline})"
                )
        finally:
            con.close()


def test_nullable_fixed_comp_vram_residency_reduction(
    nullable_fixed_fixture: tuple[Path, Path],
) -> None:
    """Measure clean-process GPU `resident_bytes` after loading all 9 nullable fixed-width
    columns of `nullable_facts` in BOTH DS=0 and DS=1, proving nullable FOR_BP / RLE /
    CONST_VAL / width narrowing dramatically shrinks VRAM vs raw flat uncompressed size."""
    ref_db, shell_db = nullable_fixed_fixture

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected_row = oracle.execute(VRAM_PROBE_QUERY).fetchall()
    finally:
        oracle.close()

    worker = """
import datetime, json, sys
from decimal import Decimal
from pathlib import Path

root = Path(sys.argv[1])
db_path = sys.argv[2]
device = sys.argv[3]
sql = sys.argv[4]
sys.path.insert(0, str(root / "python"))
sys.path.insert(0, str(root))
import tenzza

def enc(v):
    if isinstance(v, Decimal):
        return {"__decimal__": str(v)}
    if isinstance(v, datetime.date) and not isinstance(v, datetime.datetime):
        return {"__date__": v.isoformat()}
    return v

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True, cpu_threads=2)
try:
    rows = con.execute(sql).fetchall()
    st = tenzza.status(con)
    ss = tenzza.storage_stats(con)
    print(json.dumps({
        "rows": [[enc(c) for c in r] for r in rows],
        "status": {
            "native_query_executions": int(st["native_query_executions"]),
            "cpu_fallback_executions": int(st["cpu_fallback_executions"]),
        },
        "storage_stats": {
            "storage_backend": str(ss["storage_backend"]),
            "resident_bytes": int(ss["resident_bytes"]),
            "eviction_count": int(ss["eviction_count"]),
        },
    }))
finally:
    con.close()
"""

    for disable_spec in ("0", "1"):
        env = dict(os.environ)
        if disable_spec == "1":
            env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
        else:
            env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
        env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)])

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                worker,
                str(PROJECT_ROOT),
                str(shell_db),
                _GPU_DEVICE,
                VRAM_PROBE_QUERY,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert proc.returncode == 0, (
            f"[ds={disable_spec}] VRAM probe subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        got_rows = [tuple(_json_decode_val(c) for c in r) for r in payload["rows"]]
        _assert_rows_equal(got_rows, expected_row, f"[ds={disable_spec}] vram_probe_query")

        st = payload["status"]
        ss = payload["storage_stats"]
        assert st["native_query_executions"] >= 1, f"[ds={disable_spec}] expected GPU exec: {st}"
        assert st["cpu_fallback_executions"] == 0, f"[ds={disable_spec}] unexpected fallback: {st}"
        assert ss["storage_backend"] == "tzdb", f"[ds={disable_spec}] expected tzdb backend: {ss}"
        assert ss["eviction_count"] == 0, f"[ds={disable_spec}] unexpected eviction: {ss}"

        resident = int(ss["resident_bytes"])
        assert resident > 0, f"[ds={disable_spec}] expected positive resident_bytes: {ss}"
        # Raw flat size of the 11 nullable columns is 31.0 MiB (32,514,350 bytes) before bitmasks;
        # universal nullable narrowing + FOR_BP + RLE + nullable CONST_VAL shrinks them to ~8-10 MiB.
        max_expected_bytes = int(RAW_NULLABLE_FLAT_BYTES * 0.45)
        assert resident < max_expected_bytes, (
            f"[ds={disable_spec}] Expected nullable compression to keep resident_bytes < "
            f"{max_expected_bytes:,} bytes (45% of raw flat {RAW_NULLABLE_FLAT_BYTES:,} bytes), "
            f"got {resident:,} bytes ({100.0 * resident / RAW_NULLABLE_FLAT_BYTES:.1f}%)"
        )
