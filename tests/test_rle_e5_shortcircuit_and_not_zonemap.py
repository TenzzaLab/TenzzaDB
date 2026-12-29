# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Regressions for B1 cooperative SMEM RLE decode, B2 lazy AND short-circuiting,
and B3 SQL-3VL-sound De Morgan OPERATOR_NOT / COMPARE_NOT_IN ZoneMap pruning.

Covers both DS=0 (E5 JIT enabled) and DS=1 (TENZZA_DISABLE_SPECIALIZATIONS=1) on a
multi-row-group .tzdb companion table (>=500k rows) with:
  - Sparse RLE columns (avg run length 3..6), >256-run tiles, >512-run SMEM-overflow
    fallback tiles, single-run tiles, unit-run tiles, and mixed NULLs in RLE;
  - Compound BETWEEN + IN + NOT IN + NOT(OR) + NOT(AND) + NOT(BETWEEN) + NOT(IS NULL)
    + NOT(flag) + NULLs + 0-row matches + shared filter/payload columns + checked
    overflow preservation;
  - Exact DuckDB 1.3.0 parity, 100% native GPU execution, and 0 storage evictions.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

_HOST_ROWS_RE = re.compile(r"host_(?:scalar|projection|sort)_rows=[1-9]")

N_ROWS = 524_288
RG_SIZE = 65_536

# 8 row groups (RG 0..7) of 65,536 rows each = 524,288 rows (> default 500k E5 threshold).
# BIGINT RLE columns use 60-bit value spread so TZDB size-selection deterministically picks
# TZDB_INNER_RLE over FOR_BP for avg run lengths 3..6 (12/run_len < ~7.5 bytes/row).
TEST_SCHEMA_SQL = f"""
CREATE TABLE rle_zm_t AS
WITH base AS (
    SELECT
        i::BIGINT AS i,
        (i // {RG_SIZE})::INTEGER AS rg,
        (i % {RG_SIZE})::BIGINT AS off
    FROM range({N_ROWS}) t(i)
)
SELECT
    i,
    -- Sparse RLE avg run len ~3 (~341 runs per 1024-row tile -> >256-run SMEM decode) + NULLs
    CASE WHEN off % 1009 = 0 THEN NULL::BIGINT
         ELSE ((((off // 3) * 1000003 + rg * 97) % 997) - 498) * 1000000000000000::BIGINT
    END AS rle_avg3,
    -- Sparse RLE avg run len ~5 (~205 runs per 1024-row tile)
    ((((off // 5) * 2654435761 + rg * 31) % 991) + 1) * 1000000000000000::BIGINT AS rle_avg5,
    -- Sparse RLE avg run len ~6 (~171 runs per 1024-row tile) + sparse NULLs
    CASE WHEN off % 2053 = 0 THEN NULL::BIGINT
         ELSE ((((off // 6) * 40503 + rg * 17) % 509) - 254) * 1000000000000000::BIGINT
    END AS rle_avg6,
    -- Mixed-mode RLE (overall avg run len ~3.6 -> RLE & rle_runs*2 <= rle_rows):
    --   off in [0, 4096):     single-run constant stretch (rle_mode=1)
    --   off in [4096, 6144):  unit runs len=1 (rle_mode=2, 1024 runs/tile)
    --   off in [6144, 8192):  len 1,1,2 pattern (~768 runs/tile > 512 -> SMEM overflow fallback)
    --   off >= 8192:          len-4 runs (rle_mode=3, 256 runs/tile -> SMEM decode)
    CASE
        WHEN off < 4096 THEN (rg + 1) * 1000000000000000::BIGINT
        WHEN off < 6144 THEN (((off * 1000003) % 997) + 1) * 1000000000000000::BIGINT
        WHEN off < 8192 THEN ((((off - (CASE WHEN off % 4 = 3 THEN 1 ELSE 0 END)) * 1000033) % 997) + 1)
                             * 1000000000000000::BIGINT
        ELSE ((((off // 4) * 1000037 + rg * 13) % 997) + 1) * 1000000000000000::BIGINT
    END AS rle_mixed,
    -- 32-bit signed RLE avg run len ~4 (~256 runs/tile, 31-bit spread -> guaranteed RLE)
    ((((off // 4) * 1103515245 + rg * 12345) & 2147483647) - 1073741824)::INTEGER AS rle_i32_avg4,
    -- Cheap narrow flat/BP columns for B2 lazy short-circuit ordering
    (i % 100)::SMALLINT AS k_small,
    CASE WHEN i % 13 = 0 THEN NULL::SMALLINT ELSE (i % 20)::SMALLINT END AS k_null_s16,
    -- B3 ZoneMap tag across 8 RGs:
    --   RG 0: const 1              RG 1: mixed 1 & NULL (critical 3VL!)
    --   RG 2: all NULL             RG 3: const 2
    --   RG 4: mixed 2 & NULL       RG 5: range 10..20 + NULLs
    --   RG 6: range 30..40         RG 7: range 1..5
    CASE rg
        WHEN 0 THEN 1::INTEGER
        WHEN 1 THEN CASE WHEN off % 4 = 0 THEN NULL::INTEGER ELSE 1::INTEGER END
        WHEN 2 THEN NULL::INTEGER
        WHEN 3 THEN 2::INTEGER
        WHEN 4 THEN CASE WHEN off % 5 = 0 THEN NULL::INTEGER ELSE 2::INTEGER END
        WHEN 5 THEN CASE WHEN off % 17 = 0 THEN NULL::INTEGER ELSE (10 + (off % 11))::INTEGER END
        WHEN 6 THEN (30 + (off % 11))::INTEGER
        ELSE (1 + (off % 5))::INTEGER
    END AS zm_tag,
    -- Second ZoneMap column for multi-column De Morgan NOT(OR) / NOT(AND)
    CASE rg
        WHEN 0 THEN 100::INTEGER
        WHEN 1 THEN CASE WHEN off % 6 = 0 THEN NULL::INTEGER ELSE 100::INTEGER END
        WHEN 2 THEN NULL::INTEGER
        WHEN 3 THEN 100::INTEGER
        WHEN 4 THEN CASE WHEN off % 7 = 0 THEN NULL::INTEGER ELSE (100 + (off % 6))::INTEGER END
        WHEN 5 THEN CASE WHEN off % 11 = 0 THEN NULL::INTEGER ELSE 100::INTEGER END
        WHEN 6 THEN (200 + (off % 11))::INTEGER
        ELSE CASE WHEN off % 9 = 0 THEN NULL::INTEGER ELSE (99 + (off % 4))::INTEGER END
    END AS zm_b,
    -- Boolean ZoneMap column for WHERE flag / WHERE NOT flag
    CASE rg
        WHEN 0 THEN TRUE
        WHEN 1 THEN CASE WHEN off % 3 = 0 THEN NULL::BOOLEAN ELSE TRUE END
        WHEN 2 THEN NULL::BOOLEAN
        WHEN 3 THEN FALSE
        WHEN 4 THEN CASE WHEN off % 3 = 0 THEN NULL::BOOLEAN ELSE FALSE END
        ELSE CASE WHEN off % 5 = 0 THEN NULL::BOOLEAN ELSE (off % 2 = 0) END
    END AS zm_flag,
    -- Payload & checked-overflow columns
    ((i % 97) - 40)::BIGINT AS val,
    CASE WHEN i % 100 = 99 THEN 2147483647::INTEGER ELSE 1::INTEGER END AS ovf_x
FROM base
"""

PARITY_QUERIES: tuple[tuple[str, str], ...] = (
    # --- B1: Sparse RLE (avg run 3..6, >256-run & >512-run tiles, NULLs, modes 1/2/3) ---
    (
        "b1_rle_avg3_a0_agg",
        "SELECT count(*), count(rle_avg3), sum(rle_avg3 // 1000000000000000), "
        "min(rle_avg3), max(rle_avg3) FROM rle_zm_t "
        "WHERE rle_avg3 > 0 AND rle_avg5 > 200000000000000000",
    ),
    (
        "b1_rle_mixed_all_modes_a0",
        "SELECT count(*), sum(val), min(rle_mixed), max(rle_mixed) FROM rle_zm_t "
        "WHERE rle_mixed BETWEEN 10000000000000000 AND 600000000000000000 "
        "AND rle_i32_avg4 >= -200000000 AND rle_i32_avg4 <= 200000000",
    ),
    (
        "b1_rle_mixed_grouped_b",
        "SELECT k_small % 8 AS g, count(*), sum(val), sum(rle_i32_avg4) "
        "FROM rle_zm_t "
        "WHERE rle_avg3 IS NOT NULL AND rle_mixed > 300000000000000000 "
        "AND rle_avg6 BETWEEN -100000000000000000 AND 100000000000000000 "
        "GROUP BY 1 ORDER BY 1",
    ),
    (
        "b1_rle_f0_ordered_sample",
        "SELECT i, rle_avg3, rle_mixed, rle_i32_avg4 FROM rle_zm_t "
        "WHERE i BETWEEN 4090 AND 8200 AND rle_mixed > 500000000000000000 "
        "ORDER BY i LIMIT 64",
    ),
    # --- B2: Lazy column loading & top-level AND short-circuiting ---
    (
        "b2_rle_first_vs_flat_range",
        "SELECT count(*), sum(val), min(rle_avg3), max(rle_avg5) FROM rle_zm_t "
        "WHERE rle_avg3 > -100000000000000000 AND rle_avg5 < 500000000000000000 "
        "AND k_small BETWEEN 10 AND 18 AND k_null_s16 IN (2, 4, 6, 8, 10)",
    ),
    (
        "b2_flat_first_identical_result",
        "SELECT count(*), sum(val), min(rle_avg3), max(rle_avg5) FROM rle_zm_t "
        "WHERE k_small BETWEEN 10 AND 18 AND k_null_s16 IN (2, 4, 6, 8, 10) "
        "AND rle_avg3 > -100000000000000000 AND rle_avg5 < 500000000000000000",
    ),
    (
        "b2_shared_filter_payload_grouped",
        "SELECT k_small, count(*), sum(val), min(rle_avg6), max(rle_avg6) FROM rle_zm_t "
        "WHERE rle_avg6 IS NOT NULL AND k_small IN (3, 17, 42, 77) "
        "AND CAST(k_small AS BIGINT) >= 3 AND rle_avg3 < 200000000000000000 "
        "GROUP BY k_small ORDER BY k_small",
    ),
    (
        "b2_zero_row_contradiction",
        "SELECT count(*), sum(val), min(rle_avg3), max(rle_mixed) FROM rle_zm_t "
        "WHERE k_small BETWEEN 50 AND 60 AND k_small BETWEEN 70 AND 80 "
        "AND rle_avg3 > 0 AND rle_mixed > 0",
    ),
    (
        "b2_zero_row_rle_miss",
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE k_small BETWEEN 0 AND 99 AND rle_avg5 = 999999999999999999",
    ),
    (
        "b2_null_in_list_and_rle",
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE k_null_s16 IN (1, 5, NULL) AND k_small BETWEEN 0 AND 50 "
        "AND rle_avg3 IS NOT NULL",
    ),
    # --- B3: Sound De Morgan OPERATOR_NOT & COMPARE_NOT_IN ZoneMap pruning (SQL 3VL) ---
    (
        "b3_not_in_prunes_const_and_mixed_null_rgs",
        "SELECT count(*), sum(val), min(zm_tag), max(zm_tag) FROM rle_zm_t "
        "WHERE zm_tag NOT IN (1, 2)",
    ),
    (
        "b3_not_in_with_null_always_false",
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE zm_tag NOT IN (1, NULL)",
    ),
    (
        "b3_not_of_not_in_with_null_3vl_soundness",
        # Critical SQL 3VL check: zm_tag=1 makes (1 NOT IN (1, NULL)) = FALSE -> NOT FALSE = TRUE!
        # Must keep RG 0 (const 1), RG 1 (mixed 1 & NULL), and RG 7 (1..5), excluding NULL rows!
        "SELECT count(*), sum(val), min(zm_tag), max(zm_tag) FROM rle_zm_t "
        "WHERE NOT (zm_tag NOT IN (1, NULL))",
    ),
    (
        "b3_double_not_of_not_in_with_null",
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE NOT (NOT (zm_tag NOT IN (1, NULL)))",
    ),
    (
        "b3_not_of_in_with_null",
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE NOT (zm_tag IN (1, NULL))",
    ),
    (
        "b3_not_of_in_no_null",
        "SELECT count(*), sum(val), min(zm_tag), max(zm_tag) FROM rle_zm_t "
        "WHERE NOT (zm_tag IN (1, 2, 10, 30))",
    ),
    (
        "b3_demorgan_not_or_mixed_null",
        # NOT (zm_tag = 1 OR zm_b = 100) <=> zm_tag != 1 AND zm_b != 100 (with 3VL NULL rejection)
        "SELECT count(*), sum(val), min(zm_tag), max(zm_b) FROM rle_zm_t "
        "WHERE NOT (zm_tag = 1 OR zm_b = 100)",
    ),
    (
        "b3_demorgan_not_and_mixed_null",
        # NOT (zm_tag = 1 AND zm_b = 100) <=> zm_tag != 1 OR zm_b != 100
        # Row with zm_tag=2, zm_b=NULL -> (F AND U)=F -> NOT F = TRUE! Must NOT drop!
        "SELECT count(*), sum(val), count(zm_tag), count(zm_b) FROM rle_zm_t "
        "WHERE NOT (zm_tag = 1 AND zm_b = 100)",
    ),
    (
        "b3_demorgan_not_between",
        "SELECT count(*), sum(val), min(zm_tag), max(zm_tag) FROM rle_zm_t "
        "WHERE NOT (zm_tag BETWEEN 1 AND 20)",
    ),
    (
        "b3_not_is_null_and_not_is_not_null",
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE NOT (zm_tag IS NULL) AND NOT (zm_b IS NOT NULL)",
    ),
    (
        "b3_not_bool_col",
        "SELECT count(*), sum(val) FROM rle_zm_t WHERE NOT zm_flag",
    ),
    (
        "b3_not_bool_or_cmp",
        "SELECT count(*), sum(val) FROM rle_zm_t WHERE NOT (zm_flag OR zm_tag = 1)",
    ),
    (
        "b3_not_in_null_or_valid_branch",
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE zm_tag NOT IN (1, NULL) OR zm_b = 205",
    ),
    (
        "b3_not_of_not_in_null_and_cmp",
        # 3VL: when zm_tag=1 and zm_b IS NULL, (F AND U)=F -> NOT F = TRUE! RG 1 must survive!
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE NOT (zm_tag NOT IN (1, NULL) AND zm_b = 100)",
    ),
    (
        "b3_not_of_not_in_null_or_cmp",
        # 3VL: when zm_tag=1 and zm_b=99, (F OR F)=F -> NOT F = TRUE!
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE NOT (zm_tag NOT IN (1, NULL) OR zm_b = 100)",
    ),
    (
        "b3_zero_row_not_lt",
        "SELECT count(*), sum(val) FROM rle_zm_t WHERE NOT (zm_tag < 50)",
    ),
    # --- Combined B1 + B2 + B3 end-to-end ---
    (
        "b123_combined_grouped_not_or_between_rle",
        "SELECT zm_tag, count(*), sum(val), min(rle_avg3), max(rle_mixed) "
        "FROM rle_zm_t "
        "WHERE NOT (zm_tag = 1 OR zm_b = 100) "
        "AND zm_tag NOT IN (2, 11, 31) "
        "AND k_small BETWEEN 5 AND 45 "
        "AND rle_avg3 > -250000000000000000 "
        "AND rle_mixed >= 1000000000000000 "
        "GROUP BY zm_tag ORDER BY zm_tag",
    ),
    (
        "b2_guarded_overflow_by_cheap_range",
        # ovf_x is INT_MAX only when k_small = 99; k_small BETWEEN 0 AND 10 guards it cleanly.
        "SELECT count(*), sum(val) FROM rle_zm_t "
        "WHERE k_small BETWEEN 0 AND 10 AND ovf_x + 1 > (k_small - 5)::INTEGER AND rle_avg3 > 0",
    ),
)

# Checked arithmetic overflow MUST NOT be suppressed by B2 clause reordering.
# Column RHS (`> k_small::INTEGER`) prevents DuckDB MoveConstants from folding `ovf_x + 1`.
OVERFLOW_QUERIES: tuple[tuple[str, str], ...] = (
    (
        "b2_throwing_add_before_two_col_nonthrowing",
        # k_small = val is non-throwing and FALSE on every k_small=99 row (val <= 56),
        # so reordering it ahead of ovf_x + 1 > k_small::INTEGER would illegally suppress OutOfRangeException.
        "SELECT count(*) FROM rle_zm_t "
        "WHERE ovf_x + 1 > k_small::INTEGER AND k_small = val",
    ),
    (
        "b2_throwing_add_strict_is_true",
        "SELECT count(*) FROM rle_zm_t "
        "WHERE (ovf_x + 1 > k_small::INTEGER) IS TRUE AND rle_avg3 IS NOT NULL",
    ),
)


def _gpu_device() -> str:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


@pytest.fixture(scope="module")
def rle_zm_archive(tmp_path_factory):
    device = _gpu_device()
    root = tmp_path_factory.mktemp("rle_e5_not_zm")
    ref_db = root / "ref.db"
    archive = root / "rle_zm_t.tzdb"
    with duckdb.connect(str(ref_db), config={"threads": 2}) as cpu:
        cpu.execute(TEST_SCHEMA_SQL)
        cpu.execute("CHECKPOINT")
        expected = {tag: cpu.execute(sql).fetchall() for tag, sql in PARITY_QUERIES}
        for tag, sql in OVERFLOW_QUERIES:
            with pytest.raises(duckdb.OutOfRangeException):
                cpu.execute(sql).fetchall()
    quoted = str(archive).replace("'", "''")
    with tenzza.connect(str(ref_db), mode="auto", device=device, read_only=True, cpu_threads=2) as w:
        w.execute(f"COPY rle_zm_t TO '{quoted}' (FORMAT tenzza, RG_SIZE {RG_SIZE})")
    return ref_db, archive, expected


def _make_consumer(ref_db: Path, archive: Path, case_dir: Path) -> Path:
    case_dir.mkdir(parents=True, exist_ok=True)
    db, tzdb = case_dir / "rle_zm_t.db", case_dir / "rle_zm_t.tzdb"
    shutil.copyfile(ref_db, db)
    shutil.copyfile(archive, tzdb)
    db_st, tz_st = os.stat(db), os.stat(tzdb)
    if tz_st.st_mtime_ns < db_st.st_mtime_ns:
        os.utime(tzdb, ns=(db_st.st_atime_ns, db_st.st_mtime_ns + 1000))
    return db


@pytest.mark.parametrize("disabled", [False, True], ids=["ds0", "ds1"])
def test_rle_e5_shortcircuit_and_not_zonemap_parity(
    tmp_path: Path, monkeypatch, rle_zm_archive, disabled: bool
) -> None:
    device = _gpu_device()
    ref_db, archive, expected = rle_zm_archive
    db = _make_consumer(ref_db, archive, tmp_path / f"consumer_ds{int(disabled)}")

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")

    with tenzza.connect(
        str(db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])

        for tag, sql in PARITY_QUERIES:
            prev_native = int(tenzza.status(gpu)["native_query_executions"])
            actual = gpu.execute(sql).fetchall()
            st = tenzza.status(gpu)
            ss = tenzza.storage_stats(gpu)
            ctx = f"ds={int(disabled)} {tag}"
            assert st["selected_engine"] == "tenzza", (ctx, st)
            assert int(st["native_query_executions"]) > prev_native, (ctx, prev_native, st)
            assert int(st["cpu_fallback_executions"]) == 0, (ctx, st)
            assert not _HOST_ROWS_RE.search(st["support_message"] or ""), (ctx, st)
            assert ss["storage_backend"] == "tzdb", (ctx, ss)
            assert int(ss["eviction_count"]) == ev0, (ctx, ev0, ss)
            assert actual == expected[tag], (ctx, actual, expected[tag])

        # Verify B2 does not unsafely reorder/suppress checked integer overflow.
        for tag, sql in OVERFLOW_QUERIES:
            with pytest.raises(duckdb.OutOfRangeException):
                gpu.execute(sql).fetchall()
            st = tenzza.status(gpu)
            assert int(st["cpu_fallback_executions"]) == 0, (f"ds={int(disabled)} {tag}", st)
