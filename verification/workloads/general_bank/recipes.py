# SPDX-License-Identifier: Apache-2.0
"""Deterministic, seed-pinned synthetic dataset builders for the Graduated General Bank.

All 8 adversarial synthetic distributions are generated purely in Python + DuckDB
(`config={"threads": "2"}`) inside a caller-provided temporary directory — zero
binary files are committed to git and zero external network I/O is performed.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Callable

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.oracle import sql_quote_path  # noqa: E402


@dataclass(frozen=True)
class MaterializedDataset:
    """Paths required to evaluate one graduated dataset on CPU oracle and GPU candidate."""

    tier: str
    recipe: str
    candidate_db: Path
    oracle_db: Path
    read_only: bool = True


# ---------------------------------------------------------------------------
# 1. Zipf Skew + 1:N Join Blowup
# ---------------------------------------------------------------------------
def _build_zipf_join_skew(work_dir: Path, _device: str) -> MaterializedDataset:
    db_path = work_dir / "zipf_join_skew.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # Pure-SQL deterministic power-law skew + 1:N exploding dimension (fast: < 0.05s).
        con.execute(
            """
            CREATE TABLE fact_skew AS
            SELECT
                i::BIGINT AS rid,
                CASE
                    WHEN i % 53 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN 0::BIGINT
                    ELSE CAST(
                        FLOOR(POWER((((i * 2654435761) % 1000003) / 1000003.0), 4.0) * 512.0)
                        AS BIGINT
                    )
                END AS join_key,
                CAST(i % 31 AS INTEGER) AS grp,
                CAST(((i * 37) % 1001) - 500 AS BIGINT) AS val
            FROM range(0, 16384) t(i);

            CREATE TABLE dim_blowup AS
            WITH expanded AS (
                SELECT
                    k::BIGINT AS join_key,
                    m::INTEGER AS dup_idx
                FROM range(0, 128) keys(k),
                     range(0, 8) dups(m)
                WHERE m < CASE WHEN k = 0 THEN 8 WHEN k < 8 THEN 5 WHEN k < 32 THEN 2 ELSE 1 END
            )
            SELECT
                ROW_NUMBER() OVER (ORDER BY join_key, dup_idx) - 1 AS dim_id,
                join_key,
                CAST((join_key * 3 + dup_idx) % 97 AS INTEGER) AS weight,
                'tier_' || CAST(join_key % 6 AS VARCHAR) || '_dup_' || CAST(dup_idx AS VARCHAR) AS label
            FROM expanded
            UNION ALL
            SELECT 999999::BIGINT AS dim_id, NULL::BIGINT AS join_key, 0::INTEGER AS weight, 'null_dim_key' AS label;
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return MaterializedDataset("synthetic", "zipf_join_skew", db_path, db_path)


# ---------------------------------------------------------------------------
# 2. High-NULL + "" + UTF-8 + Whitespace
# ---------------------------------------------------------------------------
def _build_high_null_utf8_strings(work_dir: Path, _device: str) -> MaterializedDataset:
    db_path = work_dir / "high_null_utf8_strings.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE text_adv AS
            SELECT
                i::BIGINT AS rid,
                CAST(i % 19 AS INTEGER) AS grp,
                CASE
                    WHEN i % 5 IN (0, 1) THEN NULL
                    WHEN i % 11 = 0 THEN ''
                    WHEN i % 13 = 0 THEN '   '
                    WHEN i % 17 = 0 THEN '  AbC_café  '
                    WHEN i % 23 = 0 THEN 'a'
                    WHEN i % 29 = 0 THEN 'café_' || CAST(i % 7 AS VARCHAR)
                    WHEN i % 31 = 0 THEN '日本語_' || CAST(i % 5 AS VARCHAR)
                    WHEN i % 37 = 0 THEN 'αβγ-测试-' || CAST(i % 4 AS VARCHAR)
                    WHEN i % 41 = 0 THEN '🚀_Straße_' || CAST(i % 3 AS VARCHAR)
                    ELSE 'tok_' || CAST(i % 25 AS VARCHAR)
                END AS txt,
                CASE
                    WHEN i % 3 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN ''
                    WHEN i % 9 = 0 THEN '   '
                    ELSE 'cat_' || CAST(i % 12 AS VARCHAR)
                END AS tag
            FROM range(0, 8192) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return MaterializedDataset("synthetic", "high_null_utf8_strings", db_path, db_path)


# ---------------------------------------------------------------------------
# 3. IEEE NaN / -0.0 / +-inf + INT64_MIN / INT64_MAX + DECIMAL(38, 6)
# ---------------------------------------------------------------------------
def _build_ieee_numeric_extremes(work_dir: Path, _device: str) -> MaterializedDataset:
    db_path = work_dir / "ieee_numeric_extremes.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE num_extremes AS
            SELECT
                i::BIGINT AS rid,
                CAST(i % 17 AS INTEGER) AS grp,
                CASE
                    WHEN i IN (0, 2048, 4096, 8191) THEN CAST('NaN' AS FLOAT)
                    WHEN i IN (1, 4097) THEN CAST('-0.0' AS FLOAT)
                    WHEN i IN (2, 4098) THEN CAST('0.0' AS FLOAT)
                    WHEN i = 3 THEN CAST('-inf' AS FLOAT)
                    WHEN i = 4 THEN CAST('+inf' AS FLOAT)
                    WHEN i % 29 = 0 THEN NULL
                    ELSE CAST(((i % 101) - 50) * 0.5 AS FLOAT)
                END AS f32,
                CASE
                    WHEN i IN (5, 2050, 4100, 8190) THEN CAST('NaN' AS DOUBLE)
                    WHEN i IN (6, 4101) THEN CAST('-0.0' AS DOUBLE)
                    WHEN i IN (7, 4102) THEN CAST('0.0' AS DOUBLE)
                    WHEN i = 8 THEN CAST('-inf' AS DOUBLE)
                    WHEN i = 9 THEN CAST('+inf' AS DOUBLE)
                    WHEN i % 31 = 0 THEN NULL
                    ELSE CAST(((i % 121) - 60) * 0.5 AS DOUBLE)
                END AS f64,
                CASE
                    WHEN i = 0 THEN CAST('-9223372036854775808' AS BIGINT)
                    WHEN i = 1 THEN CAST('9223372036854775807' AS BIGINT)
                    WHEN i = 2 THEN 0::BIGINT
                    WHEN i = 3 THEN -1::BIGINT
                    WHEN i % 37 = 0 THEN NULL
                    ELSE CAST((i - 4096) * 1000003 AS BIGINT)
                END AS i64,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    ELSE CAST((i - 4096) * 1.25 AS DECIMAL(15, 2))
                END AS d15,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    ELSE CAST((i - 4096) * 123456789012.345678 AS DECIMAL(38, 6))
                END AS d38
            FROM range(0, 8192) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return MaterializedDataset("synthetic", "ieee_numeric_extremes", db_path, db_path)


# ---------------------------------------------------------------------------
# 4. Pre-1970 Negative Timestamps + Leap Days
# ---------------------------------------------------------------------------
def _build_temporal_pre1970_leap(work_dir: Path, _device: str) -> MaterializedDataset:
    db_path = work_dir / "temporal_pre1970_leap.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE temporal_edge AS
            SELECT
                i::BIGINT AS rid,
                CAST(i % 12 AS INTEGER) AS bucket,
                CASE
                    WHEN i = 0 THEN DATE '1900-01-01'
                    WHEN i = 1 THEN DATE '1900-03-01'
                    WHEN i = 2 THEN DATE '1960-02-29'
                    WHEN i = 3 THEN DATE '1969-12-31'
                    WHEN i = 4 THEN DATE '1970-01-01'
                    WHEN i = 5 THEN DATE '1996-02-29'
                    WHEN i = 6 THEN DATE '2000-02-29'
                    WHEN i = 7 THEN DATE '2024-02-29'
                    WHEN i = 8 THEN DATE '2100-03-01'
                    WHEN i % 23 = 0 THEN NULL
                    ELSE DATE '1950-01-01' + CAST(i * 4 AS INTEGER)
                END AS d_val,
                CASE
                    WHEN i = 0 THEN TIMESTAMP '1900-01-01 00:00:00'
                    WHEN i = 1 THEN TIMESTAMP '1960-02-29 12:34:56'
                    WHEN i = 2 THEN TIMESTAMP '1969-12-31 23:59:59'
                    WHEN i = 3 THEN TIMESTAMP '1970-01-01 00:00:00'
                    WHEN i = 4 THEN TIMESTAMP '2000-02-29 06:00:00'
                    WHEN i = 5 THEN TIMESTAMP '2024-02-29 23:59:59'
                    WHEN i % 29 = 0 THEN NULL
                    ELSE TIMESTAMP '1965-01-01 00:00:00' + INTERVAL (i * 14400) SECOND
                END AS ts_val,
                CAST((i % 97) - 48 AS BIGINT) AS metric
            FROM range(0, 8192) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return MaterializedDataset("synthetic", "temporal_pre1970_leap", db_path, db_path)


# ---------------------------------------------------------------------------
# 5. Dictionary Cardinality Spectrum
# ---------------------------------------------------------------------------
def _build_dict_cardinality_spectrum(work_dir: Path, _device: str) -> MaterializedDataset:
    db_path = work_dir / "dict_cardinality_spectrum.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE dict_spectrum AS
            SELECT
                i::BIGINT AS rid,
                'singleton_const' AS c_const,
                'tiny_' || CAST(i % 4 AS VARCHAR) AS c_tiny,
                'small_' || CAST(i % 32 AS VARCHAR) AS c_small,
                'med_' || CAST(i % 512 AS VARCHAR) AS c_med,
                'high_unique_' || CAST(i AS VARCHAR) AS c_high,
                CAST(NULL AS VARCHAR) AS c_all_null,
                CASE (i % 6)
                    WHEN 0 THEN ''
                    WHEN 1 THEN '   '
                    WHEN 2 THEN NULL
                    WHEN 3 THEN 'café'
                    WHEN 4 THEN 'alpha'
                    ELSE 'beta'
                END AS c_mixed_empty,
                CAST((i % 251) - 100 AS BIGINT) AS amt
            FROM range(0, 8192) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return MaterializedDataset("synthetic", "dict_cardinality_spectrum", db_path, db_path)


# ---------------------------------------------------------------------------
# 6. Boundary Row Counts (0/1/255/256/257/1025) + 64-Column Wide Table
# ---------------------------------------------------------------------------
def _build_boundary_rowcounts_wide64(work_dir: Path, _device: str) -> MaterializedDataset:
    db_path = work_dir / "boundary_rowcounts_wide64.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        for n in (0, 1, 255, 256, 257, 1025):
            con.execute(
                f"""
                CREATE TABLE t_{n} AS
                SELECT
                    i::BIGINT AS rid,
                    CAST(i % 17 AS INTEGER) AS k,
                    CASE WHEN i % 5 = 0 THEN NULL ELSE CAST(i * 3 - 10 AS BIGINT) END AS v,
                    CASE WHEN i % 7 = 0 THEN '' WHEN i % 11 = 0 THEN NULL ELSE 's_' || CAST(i % 9 AS VARCHAR) END AS s
                FROM range(0, {n}) t(i)
                """
            )

        wide_exprs = ["i::BIGINT AS rid"]
        for c in range(1, 64):
            kind = c % 6
            if kind == 1:
                wide_exprs.append(f"CAST((i + {c}) % 1000 AS INTEGER) AS c{c:02d}")
            elif kind == 2:
                wide_exprs.append(
                    f"CASE WHEN (i + {c}) % 13 = 0 THEN NULL ELSE CAST((i * {c + 1}) - 500 AS BIGINT) END AS c{c:02d}"
                )
            elif kind == 3:
                wide_exprs.append(f"CAST(((i + {c}) % 200) * 0.25 AS DOUBLE) AS c{c:02d}")
            elif kind == 4:
                wide_exprs.append(
                    f"CAST(((i + {c}) % 500 - 250) * 1.25 AS DECIMAL(18, 2)) AS c{c:02d}"
                )
            elif kind == 5:
                wide_exprs.append(
                    f"DATE '2020-01-01' + CAST((i + {c}) % 365 AS INTEGER) AS c{c:02d}"
                )
            else:
                wide_exprs.append(
                    f"CASE WHEN (i + {c}) % 19 = 0 THEN '' WHEN (i + {c}) % 23 = 0 THEN NULL "
                    f"ELSE 'w{c:02d}_' || CAST((i + {c}) % 11 AS VARCHAR) END AS c{c:02d}"
                )
        assert len(wide_exprs) == 64
        con.execute(
            f"CREATE TABLE wide_64 AS SELECT {', '.join(wide_exprs)} FROM range(0, 2048) t(i)"
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return MaterializedDataset("synthetic", "boundary_rowcounts_wide64", db_path, db_path)


# ---------------------------------------------------------------------------
# 7. Multi-File Local Parquet + Hive Partitioning + NaN
# ---------------------------------------------------------------------------
def _build_parquet_multifile_hive_nan(work_dir: Path, _device: str) -> MaterializedDataset:
    db_path = work_dir / "parquet_multifile_hive_nan.duckdb"
    pq_root = work_dir / "parquet_hive_lake"
    shards = (
        ("us", 2024, 0, "SNAPPY"),
        ("eu", 2024, 2048, "UNCOMPRESSED"),
        ("ap", 2025, 4096, "SNAPPY"),
        ("us", 2025, 6144, "UNCOMPRESSED"),
    )

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        for idx, (region, yr, base_rid, codec) in enumerate(shards):
            shard_dir = pq_root / f"region={region}" / f"yr={yr}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            shard_file = shard_dir / f"part_{idx}.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT
                        ({base_rid} + i)::BIGINT AS rid,
                        CAST(i % 13 AS INTEGER) AS grp,
                        CASE
                            WHEN i IN (0, 1024, 2047) THEN CAST('NaN' AS DOUBLE)
                            WHEN i = 1 THEN CAST('-0.0' AS DOUBLE)
                            WHEN i = 2 THEN CAST('+inf' AS DOUBLE)
                            WHEN i = 3 THEN CAST('-inf' AS DOUBLE)
                            WHEN i % 29 = 0 THEN NULL
                            ELSE CAST(((i % 81) - 40) * 0.5 AS DOUBLE)
                        END AS metric,
                        CASE
                            WHEN i % 17 = 0 THEN NULL
                            WHEN i % 13 = 0 THEN ''
                            WHEN i % 19 = 0 THEN '   '
                            WHEN i % 11 = 0 THEN 'café_' || CAST(i % 5 AS VARCHAR)
                            ELSE 'lbl_' || CAST(i % 15 AS VARCHAR)
                        END AS label
                    FROM range(0, 2048) t(i)
                ) TO '{sql_quote_path(shard_file)}'
                (FORMAT PARQUET, COMPRESSION '{codec}', ROW_GROUP_SIZE 1024)
                """
            )

        glob_sql = sql_quote_path(pq_root / "region=*" / "yr=*" / "*.parquet")
        con.execute(
            f"""
            CREATE VIEW pq_hive_events AS
            SELECT * FROM read_parquet('{glob_sql}', hive_partitioning=true)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return MaterializedDataset("synthetic", "parquet_multifile_hive_nan", db_path, db_path)


# ---------------------------------------------------------------------------
# 8. .tzdb Multi-RG + Skip-Index / Companion Shell
# ---------------------------------------------------------------------------
def _build_tzdb_multirg_skip_index(work_dir: Path, device: str) -> MaterializedDataset:
    ref_db = work_dir / "tzdb_multirg_ref.duckdb"
    shell_db = work_dir / "tzdb_multirg_companion.db"
    tzdb_path = work_dir / "tzdb_multirg_companion.tzdb"

    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE tz_events AS
            SELECT
                i::BIGINT AS rid,
                CAST(i // 2048 AS INTEGER) AS rg_bucket,
                CAST(i % 31 AS INTEGER) AS grp,
                CASE
                    WHEN i IN (0, 2050, 6200, 8191) THEN CAST('NaN' AS DOUBLE)
                    WHEN i IN (1, 4097) THEN CAST('-0.0' AS DOUBLE)
                    WHEN i % 37 = 0 THEN NULL
                    ELSE CAST(((i // 2048) * 100) + ((i % 40) - 20) * 0.5 AS DOUBLE)
                END AS score,
                CASE
                    WHEN i < 2048 THEN CAST(NULL AS VARCHAR)
                    WHEN i % 11 = 0 THEN ''
                    WHEN i % 13 = 0 THEN '   '
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN 'café_' || CAST(i % 6 AS VARCHAR)
                    ELSE 'cat_' || CAST(i % 16 AS VARCHAR)
                END AS cat,
                CAST((i - 4096) * 1.50 AS DECIMAL(15, 2)) AS amount
            FROM range(0, 8192) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE tz_events").fetchall()
    finally:
        con.close()

    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if str(c[2]).upper() == "NO" else "")
        for c in cols
    )
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute(f"CREATE TABLE tz_events ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    import tenzza  # noqa: E402

    writer_mode = "duckdb" if device == "cpu" else "auto"
    writer = tenzza.connect(str(ref_db), mode=writer_mode, device=device, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM tz_events) TO '{sql_quote_path(tzdb_path)}' "
            "(FORMAT TENZZA, CODEC 'auto', RG_SIZE 2048, AGG_STATS false, TABLE_NAME 'tz_events')"
        )
    finally:
        writer.close()

    return MaterializedDataset("synthetic", "tzdb_multirg_skip_index", shell_db, ref_db)


SYNTHETIC_RECIPES: dict[str, Callable[[Path, str], MaterializedDataset]] = {
    "zipf_join_skew": _build_zipf_join_skew,
    "high_null_utf8_strings": _build_high_null_utf8_strings,
    "ieee_numeric_extremes": _build_ieee_numeric_extremes,
    "temporal_pre1970_leap": _build_temporal_pre1970_leap,
    "dict_cardinality_spectrum": _build_dict_cardinality_spectrum,
    "boundary_rowcounts_wide64": _build_boundary_rowcounts_wide64,
    "parquet_multifile_hive_nan": _build_parquet_multifile_hive_nan,
    "tzdb_multirg_skip_index": _build_tzdb_multirg_skip_index,
}


def materialize_dataset(
    tier: str,
    recipe: str,
    work_dir: Path,
    *,
    device: str = "cpu",
    clickbench_db: Path | None = None,
) -> MaterializedDataset:
    """Materialize or resolve a dataset for `tier` and `recipe`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if tier == "synthetic":
        builder = SYNTHETIC_RECIPES.get(recipe)
        if builder is None:
            raise KeyError(
                f"Unknown synthetic dataset_recipe {recipe!r}; expected one of {sorted(SYNTHETIC_RECIPES)}"
            )
        return builder(work_dir, device)

    if tier == "tpch_sf1":
        existing = PROJECT_ROOT / "verification" / "workloads" / "tpch" / "tpch-sf1.duckdb"
        if existing.is_file():
            return MaterializedDataset("tpch_sf1", recipe, existing, existing)
        from verification.workloads.tpch.prepare_tpch import prepare_tpch

        generated = prepare_tpch(work_dir / "tpch-sf1.duckdb", scale_factor=1.0)
        return MaterializedDataset("tpch_sf1", recipe, generated, generated)

    if tier == "clickbench_100m":
        candidates = [
            clickbench_db,
            Path(os.environ["TENZZA_GENERAL_BANK_CLICKBENCH_DB"])
            if os.environ.get("TENZZA_GENERAL_BANK_CLICKBENCH_DB")
            else None,
            Path(os.environ["TENZZA_BENCH_DB"]) if os.environ.get("TENZZA_BENCH_DB") else None,
            Path(os.environ["TENZZA_CLICKBENCH_DB"]) if os.environ.get("TENZZA_CLICKBENCH_DB") else None,
            PROJECT_ROOT
            / "verification"
            / "workloads"
            / "clickbench"
            / "generate_data"
            / "clickbench-official-99997497.duckdb",
        ]
        for cand in candidates:
            if cand is not None and cand.is_file():
                ref_db = (
                    PROJECT_ROOT
                    / "verification"
                    / "workloads"
                    / "clickbench"
                    / "generate_data"
                    / "clickbench-official-99997497.duckdb"
                )
                oracle = ref_db if ref_db.is_file() and cand.with_suffix(".tzdb").is_file() else cand
                return MaterializedDataset("clickbench_100m", recipe, cand, oracle)
        raise FileNotFoundError(
            "ClickBench 100M dataset not found; pass --clickbench-db or set TENZZA_GENERAL_BANK_CLICKBENCH_DB"
        )

    raise ValueError(f"Unsupported tier: {tier!r}")
