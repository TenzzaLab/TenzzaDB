# SPDX-License-Identifier: Apache-2.0
"""Comprehensive GPU parity, zero-flat-decode, and sanitizer tests for AC-5.1:
Unified WeightedDomainPlan (GPU RLE + LocalDict + GlobalDict weighted aggregation).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device

FORBIDDEN_TIER2_TOKENS: tuple[str, ...] = (
    "agg.a0_tree_rle",
    "agg.a1_smem_direct",
    "agg.a2_smem_spill",
    "agg.a3_compressed_preagg",
    "agg.a7_bloom_topk",
    "agg.a8_unordered_limit",
    "agg.u1_storage_minmax",
    "res_fixed",
    "local_dict",
    "expr.e0",
    "expr.e1_lift",
    "expr.e2_tilelang_aot",
)


def _require_gpu() -> str:
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


def _read_mem_stats(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    assert len(rows) == 1
    return {k: int(v) for k, v in zip(cols, rows[0]) if isinstance(v, (int, float))}


def _assert_cell_exact(actual, expected, ctx: str, float_rtol: float = 0.0) -> None:
    if expected is None:
        assert actual is None, f"{ctx}: expected None, got {actual!r}"
        return
    if isinstance(expected, float):
        assert isinstance(actual, float), f"{ctx}: expected float, got {actual!r}"
        if math.isnan(expected):
            assert math.isnan(actual), f"{ctx}: expected NaN, got {actual!r}"
            return
        if float_rtol > 0.0:
            assert math.isclose(actual, expected, rel_tol=float_rtol, abs_tol=1e-12), (
                f"{ctx}: {actual!r} != {expected!r}"
            )
        else:
            assert actual == expected and actual.hex() == expected.hex(), (
                f"{ctx}: {actual!r} ({actual.hex()}) != {expected!r} ({expected.hex()})"
            )
        return
    assert actual == expected, f"{ctx}: {actual!r} != {expected!r}"


def _assert_rows_exact(actual, expected, ctx: str, float_rtol: float = 0.0) -> None:
    assert len(actual) == len(expected), f"{ctx}: len {len(actual)} != {len(expected)}"
    for ri, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}[row {ri}]: width {len(ar)} != {len(er)}"
        for ci, (a, e) in enumerate(zip(ar, er)):
            _assert_cell_exact(a, e, f"{ctx}[row {ri}, col {ci}]", float_rtol=float_rtol)


def _assert_gpu_clean(
    con: duckdb.DuckDBPyConnection, ev_before: int, disabled: int, ctx: str
) -> dict:
    st = tenzza.status(con)
    assert st["selected_engine"] == "tenzza", (ctx, st)
    assert int(st["cpu_fallback_executions"]) == 0, (ctx, st)
    assert st["physical_variant"] != "agg.a3_compressed_preagg", (ctx, st)
    sstats = tenzza.storage_stats(con)
    assert int(sstats.get("eviction_count", 0)) == ev_before, (ctx, sstats)
    mstats = _read_mem_stats(con)
    assert int(mstats["query_live_bytes"]) == 0, (ctx, mstats)
    if disabled == 1:
        prof = ""
        try:
            prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0] or ""
        except Exception:
            prof = ""
        haystack = " ".join(
            [str(st.get("chosen_variant", "")), str(st.get("physical_variant", "")), prof]
        )
        for tok in FORBIDDEN_TIER2_TOKENS:
            assert tok not in haystack, f"{ctx}: Tier-2 leak {tok!r} under DS=1: {st}"
    return sstats


def _build_tzdb_table(
    tmp_path: Path,
    device: str,
    name: str,
    create_sql: str,
    insert_sql: str,
    rg_size: int = 65536,
) -> tuple[Path, Path]:
    src = tmp_path / f"{name}_src.db"
    shell = tmp_path / f"{name}.db"
    with duckdb.connect(str(src), config={"threads": 4}) as cpu:
        cpu.execute(create_sql)
        cpu.execute(insert_sql)
        cpu.execute("CHECKPOINT")
    with duckdb.connect(str(shell), config={"threads": 2}) as db:
        db.execute(create_sql)
        db.execute("CHECKPOINT")
    with tenzza.connect(str(src), mode="auto", device=device, cpu_threads=4) as writer:
        writer.execute(
            f"COPY {name} TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza, RG_SIZE {rg_size})"
        )
    return src, shell


@pytest.fixture(scope="module")
def large_rle_tzdb(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    """2,100,032-row (~2.1M) .tzdb table with high-run-length RLE columns, word-boundary
    transitions (63/64/65), 1-row runs, extreme INT64 values, DECIMAL(18,2), NULL bitmaps,
    and an ALL_NULL column.
    """
    device = _require_gpu()
    tmp = tmp_path_factory.mktemp("rle_2m")
    # Note: 2,100,032 % 64 == 32 -> exercises partial trailing 64-bit word too!
    # Wait: 2,100,032 = 32813 * 64; let's use 2,100,037 (mod 64 == 37) for partial tail!
    n_rows = 2_100_037
    create_sql = """
        CREATE TABLE rle2m (
            id BIGINT NOT NULL,
            rle_i64 BIGINT NOT NULL,
            rle_extreme BIGINT NOT NULL,
            rle_bit INTEGER NOT NULL,
            rle_nullable BIGINT,
            rle_all_null BIGINT,
            rle_dec DECIMAL(18, 2) NOT NULL,
            rle_key INTEGER NOT NULL,
            rle_key_null INTEGER,
            filt_flag TINYINT NOT NULL
        )
    """
    # Carefully engineered run structure:
    # - 1-row runs at i=0, i=63, i=64, i=65, i=127, i=128
    # - ~1,050 high-run-length runs of ~2,000 rows each across the 2.1M rows
    # - rle_extreme uses +/- 4,611,686,018,427,387,903 (~INT64_MAX/2) so SUM exceeds 2^64 (I128!)
    # - rle_nullable has NULLs on specific runs AND sparse bitmap NULLs across runs
    # - rle_all_null is completely NULL
    insert_sql = f"""
        INSERT INTO rle2m
        SELECT
            i AS id,
            CASE
                WHEN i = 0 THEN 11
                WHEN i = 63 THEN -63
                WHEN i = 64 THEN 64
                WHEN i = 65 THEN -65
                WHEN i = 127 THEN 127
                WHEN i = 128 THEN -128
                ELSE ((i // 2000) % 250) - 125
            END AS rle_i64,
            CASE
                WHEN (i // 2000) % 3 = 0 THEN 4611686018427387903
                WHEN (i // 2000) % 3 = 1 THEN -2305843009213693951
                ELSE 4611686018427387900
            END AS rle_extreme,
            CAST(
                CASE
                    WHEN i IN (63, 64, 65) THEN 1048575
                    ELSE (((i // 2000) % 16) * 257) + 15
                END AS INTEGER
            ) AS rle_bit,
            CASE
                WHEN (i // 2000) % 11 = 0 THEN NULL
                WHEN i % 97 = 0 THEN NULL
                ELSE ((i // 2000) % 100) * 7 - 300
            END AS rle_nullable,
            CAST(NULL AS BIGINT) AS rle_all_null,
            CAST(((i // 2000) % 400) - 200 AS DECIMAL(18, 2)) + CAST(0.25 AS DECIMAL(18, 2)) AS rle_dec,
            CAST((i // 4000) % 64 AS INTEGER) AS rle_key,
            CASE
                WHEN (i // 4000) % 9 = 0 THEN NULL
                WHEN i % 131 = 0 THEN NULL
                ELSE CAST((i // 4000) % 32 AS INTEGER)
            END AS rle_key_null,
            CAST(CASE WHEN i % 5 = 0 THEN 1 ELSE 0 END AS TINYINT) AS filt_flag
        FROM range({n_rows}) t(i)
    """
    src, shell = _build_tzdb_table(tmp, device, "rle2m", create_sql, insert_sql, rg_size=65536)
    return src, shell, device


@pytest.mark.parametrize("disabled", [0, 1])
def test_rle_weighted_ungrouped_all_ops_filters_and_i128(
    large_rle_tzdb: tuple[Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Verify exact GPU RLE weighted aggregation for all ops, WHERE filters across word/run
    boundaries, per-agg FILTER (WHERE ...), NULL bitmaps, ALL_NULL, I128 non-wraparound, and DECIMAL.
    """
    src, shell, device = large_rle_tzdb
    queries = [
        # 1. Unfiltered all-ops + extreme INT64 I128 SUM + ALL_NULL + DECIMAL AVG
        (
            "unfiltered_all_ops",
            """
            SELECT
                COUNT(*),
                COUNT(rle_i64),
                SUM(rle_i64),
                AVG(rle_i64),
                MIN(rle_i64),
                MAX(rle_i64),
                BIT_AND(rle_bit),
                BIT_OR(rle_bit),
                BIT_XOR(rle_bit),
                SUM(rle_extreme),
                COUNT(rle_nullable),
                SUM(rle_nullable),
                AVG(rle_nullable),
                COUNT(rle_all_null),
                SUM(rle_all_null),
                SUM(rle_dec),
                AVG(rle_dec)
            FROM rle2m
            """,
        ),
        # 2. ANY_VALUE checks (separate verification since any valid value is legal)
        # 3. Filtered across word boundaries (63/64/65), 1-row runs, and partial tail
        (
            "filtered_word_boundaries_and_tail",
            """
            SELECT
                COUNT(*),
                COUNT(rle_i64),
                SUM(rle_i64),
                AVG(rle_i64),
                MIN(rle_i64),
                MAX(rle_i64),
                BIT_AND(rle_bit),
                BIT_OR(rle_bit),
                BIT_XOR(rle_bit),
                SUM(rle_extreme),
                SUM(rle_nullable),
                AVG(rle_dec)
            FROM rle2m
            WHERE id >= 63 AND id < 2100035 AND (id % 13 <> 0)
            """,
        ),
        # 4. Exact 63/64/65 word-boundary tiny slice (2 rows: 63, 64) + even-weight BIT_XOR
        (
            "word_boundary_63_64_slice",
            """
            SELECT
                COUNT(*),
                COUNT(rle_i64),
                SUM(rle_i64),
                MIN(rle_i64),
                MAX(rle_i64),
                BIT_AND(rle_bit),
                BIT_OR(rle_bit),
                BIT_XOR(rle_bit)
            FROM rle2m
            WHERE id >= 63 AND id < 65
            """,
        ),
        # 5. Single-row slice at word boundary id = 64
        (
            "single_row_boundary_64",
            """
            SELECT COUNT(*), COUNT(rle_i64), SUM(rle_i64), BIT_XOR(rle_bit)
            FROM rle2m WHERE id = 64
            """,
        ),
        # 6. All-false global WHERE -> COUNT=0, others NULL
        (
            "empty_global_where",
            """
            SELECT
                COUNT(*), COUNT(rle_i64), SUM(rle_i64), AVG(rle_i64),
                MIN(rle_i64), MAX(rle_i64), BIT_AND(rle_bit), BIT_OR(rle_bit), BIT_XOR(rle_bit)
            FROM rle2m WHERE id < 0
            """,
        ),
        # 7. Per-agg FILTER (WHERE ...) including all-false FILTER and even-weight BIT_XOR (=0, not NULL!)
        (
            "per_agg_filter_clauses",
            """
            SELECT
                COUNT(*) FILTER (WHERE filt_flag = 1),
                COUNT(rle_nullable) FILTER (WHERE filt_flag = 1),
                SUM(rle_i64) FILTER (WHERE filt_flag = 1),
                AVG(rle_i64) FILTER (WHERE filt_flag = 1),
                MIN(rle_i64) FILTER (WHERE id >= 63 AND id <= 65),
                MAX(rle_i64) FILTER (WHERE id >= 63 AND id <= 65),
                BIT_XOR(rle_bit) FILTER (WHERE id >= 63 AND id < 65),
                BIT_AND(rle_bit) FILTER (WHERE filt_flag = 1),
                BIT_OR(rle_bit) FILTER (WHERE filt_flag = 1),
                COUNT(rle_i64) FILTER (WHERE id < 0),
                SUM(rle_i64) FILTER (WHERE id < 0),
                BIT_XOR(rle_bit) FILTER (WHERE id < 0)
            FROM rle2m
            WHERE id >= 0 AND id < 2100037
            """,
        ),
    ]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with duckdb.connect(str(src), read_only=True, config={"threads": 4}) as cpu, tenzza.connect(
        str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=4
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for tag, sql in queries:
            expected = cpu.execute(sql).fetchall()
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            actual = gpu.execute(sql).fetchall()
            _assert_rows_exact(actual, expected, f"{tag}_ds={disabled}")
            _assert_gpu_clean(gpu, ev0, disabled, f"{tag}_ds={disabled}")

        # Verify ANY_VALUE semantics (returns an actual non-null element, or NULL when all-null/empty)
        ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        av_row = gpu.execute(
            """
            SELECT
                ANY_VALUE(rle_i64),
                ANY_VALUE(rle_all_null),
                ANY_VALUE(rle_i64) FILTER (WHERE id = 64),
                ANY_VALUE(rle_i64) FILTER (WHERE id < 0)
            FROM rle2m
            """
        ).fetchone()
        assert av_row[0] is not None and -128 <= av_row[0] <= 127
        assert av_row[1] is None
        assert av_row[2] == 64
        assert av_row[3] is None
        _assert_gpu_clean(gpu, ev0, disabled, f"any_value_ds={disabled}")


@pytest.mark.parametrize("disabled", [0, 1])
def test_rle_weighted_grouped_and_mixed_codec_rgs(
    tmp_path: Path,
    large_rle_tzdb: tuple[Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Verify grouped RLE weighted agg (with nullable key, same-col & distinct-col aggs, FILTER,
    ORDER BY + LIMIT) AND mixed-codec RGs (RG0=RLE, RG1=CONST, RG2=BP/high-NDV, RG3=ALL_NULL).
    """
    src_2m, shell_2m, device = large_rle_tzdb
    grouped_queries = [
        (
            "grouped_rle_key_all_ops",
            """
            SELECT
                rle_key,
                COUNT(*),
                COUNT(rle_nullable),
                SUM(rle_i64),
                AVG(rle_i64),
                MIN(rle_i64),
                MAX(rle_i64),
                BIT_AND(rle_bit),
                BIT_OR(rle_bit),
                BIT_XOR(rle_bit),
                SUM(rle_extreme),
                AVG(rle_dec)
            FROM rle2m
            WHERE id >= 63 AND (id % 7 <> 0)
            GROUP BY rle_key
            ORDER BY rle_key NULLS FIRST
            """,
        ),
        (
            "grouped_nullable_key_and_per_agg_filter",
            """
            SELECT
                rle_key_null,
                COUNT(*),
                COUNT(rle_key_null),
                SUM(rle_key_null),
                SUM(rle_i64) FILTER (WHERE filt_flag = 1),
                BIT_XOR(rle_bit) FILTER (WHERE filt_flag = 1),
                MIN(rle_nullable)
            FROM rle2m
            WHERE id < 2000000
            GROUP BY rle_key_null
            ORDER BY rle_key_null NULLS FIRST
            """,
        ),
        (
            "grouped_rle_topk",
            """
            SELECT rle_key, SUM(rle_i64) AS s, COUNT(*) AS c
            FROM rle2m
            GROUP BY rle_key
            ORDER BY s DESC, rle_key ASC
            LIMIT 10
            """,
        ),
    ]

    # Build mixed-codec table (RG_SIZE=16384 -> 4 distinct RGs):
    # RG0 [0..16384): RLE runs
    # RG1 [16384..32768): CONST value (42)
    # RG2 [32768..49152): high-entropy BitPacking/Uncompressed values
    # RG3 [49152..65536): ALL_NULL on v_mixed, RLE with NULL bitmap on k_mixed
    create_mix = """
        CREATE TABLE mixed_rgs (
            id BIGINT NOT NULL,
            k_mixed INTEGER,
            v_mixed BIGINT,
            b_mixed INTEGER NOT NULL
        )
    """
    insert_mix = """
        INSERT INTO mixed_rgs
        SELECT
            i AS id,
            CASE
                WHEN i < 16384 THEN CAST((i // 512) % 8 AS INTEGER)
                WHEN i < 32768 THEN 7
                WHEN i < 49152 THEN CAST((i * 1103515245 + 12345) % 13 AS INTEGER)
                WHEN i % 19 = 0 THEN NULL
                ELSE CAST((i // 1024) % 8 AS INTEGER)
            END AS k_mixed,
            CASE
                WHEN i < 16384 THEN ((i // 256) % 20) * 10 - 100
                WHEN i < 32768 THEN 42
                WHEN i < 49152 THEN ((i * 2654435761) % 100000) - 50000
                ELSE NULL
            END AS v_mixed,
            CAST(
                CASE
                    WHEN i < 16384 THEN ((i // 512) % 8) + 16
                    WHEN i < 32768 THEN 255
                    WHEN i < 49152 THEN (i % 1024) + 16
                    ELSE 31
                END AS INTEGER
            ) AS b_mixed
        FROM range(65536) t(i)
    """
    src_mix, shell_mix = _build_tzdb_table(
        tmp_path, device, "mixed_rgs", create_mix, insert_mix, rg_size=16384
    )
    mixed_queries = [
        (
            "mixed_codec_ungrouped",
            """
            SELECT
                COUNT(*), COUNT(v_mixed), SUM(v_mixed), AVG(v_mixed),
                MIN(v_mixed), MAX(v_mixed), BIT_AND(b_mixed), BIT_OR(b_mixed), BIT_XOR(b_mixed)
            FROM mixed_rgs
            WHERE id % 3 <> 0
            """,
        ),
        (
            "mixed_codec_grouped",
            """
            SELECT
                k_mixed, COUNT(*), COUNT(v_mixed), SUM(v_mixed), AVG(v_mixed),
                MIN(v_mixed), MAX(v_mixed), BIT_AND(b_mixed), BIT_OR(b_mixed), BIT_XOR(b_mixed)
            FROM mixed_rgs
            WHERE id % 5 <> 0
            GROUP BY k_mixed
            ORDER BY k_mixed NULLS FIRST
            """,
        ),
    ]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with duckdb.connect(str(src_2m), read_only=True, config={"threads": 4}) as cpu, tenzza.connect(
        str(shell_2m), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=4
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for tag, sql in grouped_queries:
            expected = cpu.execute(sql).fetchall()
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            actual = gpu.execute(sql).fetchall()
            _assert_rows_exact(actual, expected, f"{tag}_ds={disabled}")
            _assert_gpu_clean(gpu, ev0, disabled, f"{tag}_ds={disabled}")

    with duckdb.connect(str(src_mix), read_only=True, config={"threads": 2}) as cpu, tenzza.connect(
        str(shell_mix), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for tag, sql in mixed_queries:
            expected = cpu.execute(sql).fetchall()
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            actual = gpu.execute(sql).fetchall()
            _assert_rows_exact(actual, expected, f"{tag}_ds={disabled}")
            _assert_gpu_clean(gpu, ev0, disabled, f"{tag}_ds={disabled}")


@pytest.mark.parametrize("disabled", [0, 1])
def test_weighted_domain_unified_rle_localdict_globaldict_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Verify unified WeightedDomainPlan parity across FixedCompRle, M1B LocalDict, and GlobalDict."""
    device = _require_gpu()
    create_sql = """
        CREATE TABLE unified_wd (
            id BIGINT NOT NULL,
            rle_grp INTEGER NOT NULL,
            rle_val BIGINT NOT NULL,
            local_dict_str VARCHAR,
            global_dict_str VARCHAR NOT NULL
        )
    """
    insert_sql = """
        INSERT INTO unified_wd
        SELECT
            i AS id,
            CAST((i // 1024) % 32 AS INTEGER) AS rle_grp,
            ((i // 1024) % 32) * 100 - 1500 AS rle_val,
            CASE
                WHEN i % 41 = 0 THEN NULL
                ELSE 'https://host' || CAST(i % 24 AS VARCHAR) || '.example.org/p/' || CAST(i % 6 AS VARCHAR)
            END AS local_dict_str,
            'tier-' || CAST(i % 8 AS VARCHAR) AS global_dict_str
        FROM range(196608) t(i)
    """
    src, shell = _build_tzdb_table(
        tmp_path, device, "unified_wd", create_sql, insert_sql, rg_size=16384
    )
    queries = [
        # 1. FixedCompRle weighted domain
        (
            "wd_rle",
            "SELECT rle_grp, COUNT(*), SUM(rle_val), AVG(rle_val), MIN(rle_val), MAX(rle_val) "
            "FROM unified_wd GROUP BY rle_grp ORDER BY rle_grp",
        ),
        # 2. LocalDict weighted domain (M1B)
        (
            "wd_local_dict",
            "SELECT REGEXP_REPLACE(local_dict_str, '^https?://([^/]+)/.*$', '\\1') AS h, "
            "COUNT(*) AS c, SUM(STRLEN(local_dict_str)) AS sl, AVG(STRLEN(local_dict_str)) AS al "
            "FROM unified_wd WHERE local_dict_str IS NOT NULL GROUP BY h ORDER BY h",
        ),
        # 3. GlobalDict / low-NDV dict weighted domain
        (
            "wd_global_dict",
            "SELECT global_dict_str, COUNT(*), SUM(STRLEN(global_dict_str)), MIN(global_dict_str) "
            "FROM unified_wd GROUP BY global_dict_str ORDER BY global_dict_str",
        ),
        # 4. P1-5: COUNT(*) FILTER (WHERE <varchar_expr>) must not be shadowed by FixedCompRle
        (
            "wd_count_star_varchar_filter_local",
            "SELECT COUNT(*) FILTER (WHERE REGEXP_MATCHES(local_dict_str, '^https://host1[0-9]\\.')) "
            "FROM unified_wd",
        ),
        (
            "wd_count_star_varchar_filter_global",
            "SELECT COUNT(*) FILTER (WHERE global_dict_str IN ('tier-1', 'tier-3', 'tier-5')) "
            "FROM unified_wd",
        ),
    ]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with duckdb.connect(str(src), read_only=True, config={"threads": 4}) as cpu, tenzza.connect(
        str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=4
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for tag, sql in queries:
            expected = cpu.execute(sql).fetchall()
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            actual = gpu.execute(sql).fetchall()
            _assert_rows_exact(actual, expected, f"{tag}_ds={disabled}")
            _assert_gpu_clean(gpu, ev0, disabled, f"{tag}_ds={disabled}")


@pytest.mark.parametrize("disabled", [0, 1])
def test_rle_weighted_zero_flat_decode_and_speedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Verify 0 flat N-row decode on a fresh 2.1M-row RLE .tzdb table in BOTH DS=0 and DS=1
    (delta resident_bytes << N * 8) and fast execution vs flat CPU baseline.
    """
    device = _require_gpu()
    n_rows = 2_100_037
    flat_i64_bytes = n_rows * 8  # ~16.8 MiB per unpacked 64-bit column
    tbl = f"rle2m_zfd_ds{disabled}"
    create_sql = f"""
        CREATE TABLE {tbl} (
            rle_key INTEGER NOT NULL,
            rle_i64 BIGINT NOT NULL,
            rle_bit INTEGER NOT NULL
        )
    """
    insert_sql = f"""
        INSERT INTO {tbl}
        SELECT
            CAST((i // 3000) % 64 AS INTEGER) AS rle_key,
            CAST(((i // 2000) % 250) - 125 AS BIGINT) AS rle_i64,
            CAST((((i // 2000) % 16) * 257) + 15 AS INTEGER) AS rle_bit
        FROM range({n_rows}) t(i)
    """
    src, shell = _build_tzdb_table(tmp_path, device, tbl, create_sql, insert_sql, rg_size=65536)

    rle_ungrouped_sql = f"""
        SELECT
            COUNT(*), COUNT(rle_i64), SUM(rle_i64), AVG(rle_i64),
            MIN(rle_i64), MAX(rle_i64), BIT_AND(rle_bit), BIT_OR(rle_bit), BIT_XOR(rle_bit)
        FROM {tbl}
    """
    rle_filtered_sql = f"""
        SELECT COUNT(*), SUM(rle_i64), AVG(rle_i64), BIT_XOR(rle_bit)
        FROM {tbl}
        WHERE rle_key >= 8 AND rle_key < 40
    """
    rle_grouped_sql = f"""
        SELECT rle_key, COUNT(*), SUM(rle_i64), AVG(rle_i64), MIN(rle_i64), MAX(rle_i64)
        FROM {tbl}
        GROUP BY rle_key
        ORDER BY rle_key
    """

    with duckdb.connect(str(src), read_only=True, config={"threads": 4}) as cpu:
        exp_u = cpu.execute(rle_ungrouped_sql).fetchall()
        exp_f = cpu.execute(rle_filtered_sql).fetchall()
        exp_g = cpu.execute(rle_grouped_sql).fetchall()
        t_cpu0 = time.perf_counter()
        for _ in range(3):
            cpu.execute(rle_ungrouped_sql).fetchall()
        cpu_ms = (time.perf_counter() - t_cpu0) * 1000.0 / 3.0

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(
        str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=4
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        s0 = tenzza.storage_stats(gpu)
        ev0 = int(s0.get("eviction_count", 0))
        res_before = int(s0.get("resident_bytes", 0))

        # Cold + warm runs on fresh compressed RLE storage
        res_u = gpu.execute(rle_ungrouped_sql).fetchall()
        _assert_rows_exact(res_u, exp_u, f"zero_decode_u_ds={disabled}", float_rtol=1e-12)
        _assert_gpu_clean(gpu, ev0, disabled, f"zero_decode_u_ds={disabled}")
        if disabled == 0:
            assert tenzza.status(gpu)["physical_variant"] == "agg.a0_tree_rle"

        res_f = gpu.execute(rle_filtered_sql).fetchall()
        _assert_rows_exact(res_f, exp_f, f"zero_decode_f_ds={disabled}", float_rtol=1e-12)
        _assert_gpu_clean(gpu, ev0, disabled, f"zero_decode_f_ds={disabled}")

        res_g = gpu.execute(rle_grouped_sql).fetchall()
        _assert_rows_exact(res_g, exp_g, f"zero_decode_g_ds={disabled}", float_rtol=1e-12)
        sstats_g = _assert_gpu_clean(gpu, ev0, disabled, f"zero_decode_g_ds={disabled}")

        # 3 columns touched (rle_i64=8B, rle_bit=4B, rle_key=4B => flat >= 33.6 MiB).
        # With zero flat N-row decode, delta resident_bytes MUST be tiny (< 1 MiB << 16.8 MiB!).
        delta_bytes = int(sstats_g.get("resident_bytes", 0)) - res_before
        assert 0 < delta_bytes < flat_i64_bytes // 16, (
            f"Expected zero flat N-row decode (delta_bytes={delta_bytes} << "
            f"flat_i64_bytes={flat_i64_bytes}); before={res_before}, stats={sstats_g}"
        )

        # Warm latency check: RLE weighted agg on 2.1M rows must beat flat scan & stay fast
        t0 = time.perf_counter()
        for _ in range(5):
            gpu.execute(rle_ungrouped_sql).fetchall()
        rle_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        assert rle_ms < max(cpu_ms, 50.0), (
            f"RLE weighted agg unexpectedly slower than baseline: gpu={rle_ms:.2f}ms vs cpu={cpu_ms:.2f}ms"
        )


@pytest.mark.parametrize("disabled", [0, 1])
def test_rle_weighted_edge_regressions_p0_p1_p2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Regression suite for P0-1 (ALL_NULL grouped RG), P0-3 (masked-out FILTER overflow),
    FLOAT/DOUBLE weighted ops (-0.0/+0.0/NaN/+-inf), and INT64_MIN/MAX + SUM_CHECKED_I128 overflow.
    """
    device = _require_gpu()
    tbl = f"rle_edge_ds{disabled}"
    create_sql = f"""
        CREATE TABLE {tbl} (
            id BIGINT NOT NULL,
            k_all_null_rg INTEGER,
            v_rle BIGINT NOT NULL,
            f32_rle FLOAT,
            f64_rle DOUBLE,
            i64_extremes BIGINT NOT NULL,
            tiny_ovf TINYINT NOT NULL,
            huge_ovf HUGEINT NOT NULL
        )
    """
    # RG size 16384 x 3 RGs = 49152 rows:
    # - RG0 (0..16383): k_all_null_rg is ALL NULL (valid_kind == TENZZA_VALID_ALL_NULL)
    # - RG1 (16384..32767): k_all_null_rg has RLE runs (0..7)
    # - RG2 (32768..49151): k_all_null_rg is ALL NULL again
    # - f32_rle / f64_rle cover -0.0, +0.0, NaN, +inf, -inf, finite values, and NULL runs
    # - i64_extremes covers INT64_MAX and INT64_MIN exact I128 weighted sums
    # - tiny_ovf is 127 on id < 1000 (masked-out rows) and 10 on id >= 1000
    insert_sql = f"""
        INSERT INTO {tbl}
        SELECT
            i AS id,
            CASE
                WHEN i < 16384 OR i >= 32768 THEN NULL
                ELSE CAST(((i - 16384) // 2048) % 8 AS INTEGER)
            END AS k_all_null_rg,
            CAST(CASE WHEN i < 16384 THEN 10 WHEN i < 32768 THEN 20 ELSE 30 END AS BIGINT) AS v_rle,
            CAST(
                CASE ((i // 1024) % 8)
                    WHEN 0 THEN -0.0
                    WHEN 1 THEN 0.0
                    WHEN 2 THEN 1.5
                    WHEN 3 THEN -2.25
                    WHEN 4 THEN 'nan'::FLOAT
                    WHEN 5 THEN 'inf'::FLOAT
                    WHEN 6 THEN '-inf'::FLOAT
                    ELSE NULL
                END AS FLOAT
            ) AS f32_rle,
            CAST(
                CASE ((i // 1024) % 8)
                    WHEN 0 THEN -0.0
                    WHEN 1 THEN 0.0
                    WHEN 2 THEN 3.125
                    WHEN 3 THEN -4.5
                    WHEN 4 THEN 'nan'::DOUBLE
                    WHEN 5 THEN 'inf'::DOUBLE
                    WHEN 6 THEN '-inf'::DOUBLE
                    ELSE NULL
                END AS DOUBLE
            ) AS f64_rle,
            CASE
                WHEN (i // 2048) % 2 = 0 THEN 9223372036854775807::BIGINT
                ELSE CAST('-9223372036854775808' AS BIGINT)
            END AS i64_extremes,
            CAST(CASE WHEN i < 1000 THEN 127 ELSE 10 END AS TINYINT) AS tiny_ovf,
            CASE
                WHEN i < 2 THEN 170141183460469231731687303715884105727::HUGEINT
                ELSE 1::HUGEINT
            END AS huge_ovf
        FROM range(49152) t(i)
    """
    src, shell = _build_tzdb_table(tmp_path, device, tbl, create_sql, insert_sql, rg_size=16384)

    queries: list[tuple[str, str, float]] = [
        # P0-1: Grouped ALL_NULL RGs alongside RLE RG (unfiltered, filtered, and per-agg FILTER)
        (
            "p0_1_all_null_rg_grouped",
            f"SELECT k_all_null_rg, COUNT(*), COUNT(k_all_null_rg), COUNT(v_rle), "
            f"SUM(v_rle), AVG(v_rle), MIN(v_rle), MAX(v_rle) "
            f"FROM {tbl} GROUP BY k_all_null_rg ORDER BY k_all_null_rg NULLS LAST",
            1e-12,
        ),
        (
            "p0_1_all_null_rg_where_and_filter",
            f"SELECT k_all_null_rg, COUNT(*), "
            f"SUM(v_rle) FILTER (WHERE v_rle >= 20), "
            f"COUNT(v_rle) FILTER (WHERE v_rle = 10) "
            f"FROM {tbl} WHERE id >= 5000 AND id < 45000 "
            f"GROUP BY k_all_null_rg ORDER BY k_all_null_rg NULLS LAST",
            1e-12,
        ),
        # FLOAT/DOUBLE weighted ops including -0.0/+0.0/NaN/+-inf and NULLs
        (
            "float_rle_minmax_all_specials",
            f"SELECT COUNT(*), COUNT(f32_rle), COUNT(f64_rle), "
            f"MIN(f32_rle), MAX(f32_rle), MIN(f64_rle), MAX(f64_rle) "
            f"FROM {tbl}",
            0.0,
        ),
        (
            "float_rle_sum_avg_finite_and_signed_zero",
            f"SELECT COUNT(f32_rle), SUM(f32_rle), AVG(f32_rle), "
            f"COUNT(f64_rle), SUM(f64_rle), AVG(f64_rle), "
            f"MIN(f64_rle), MAX(f64_rle) "
            f"FROM {tbl} WHERE ((id // 1024) % 8) IN (0, 1, 2, 3, 7)",
            1e-9,
        ),
        (
            "float_rle_grouped_with_specials",
            f"SELECT f64_rle, COUNT(*), COUNT(f64_rle), MIN(v_rle), MAX(v_rle), SUM(v_rle) "
            f"FROM {tbl} GROUP BY f64_rle ORDER BY f64_rle NULLS LAST",
            1e-12,
        ),
        # INT64_MIN & INT64_MAX exact I128 weighted arithmetic (0 wraparound)
        (
            "i64_min_max_exact_i128",
            f"SELECT COUNT(*), SUM(i64_extremes), AVG(i64_extremes), "
            f"MIN(i64_extremes), MAX(i64_extremes), "
            f"BIT_AND(i64_extremes), BIT_OR(i64_extremes), BIT_XOR(i64_extremes) "
            f"FROM {tbl}",
            1e-12,
        ),
        # P0-3: Per-agg FILTER expression that would overflow on masked-out rows (id < 1000)
        (
            "p0_3_masked_filter_overflow_ungrouped",
            f"SELECT COUNT(*), "
            f"SUM(v_rle) FILTER (WHERE (tiny_ovf + tiny_ovf) > 15), "
            f"AVG(v_rle) FILTER (WHERE (tiny_ovf + tiny_ovf) > 15) "
            f"FROM {tbl} WHERE id >= 1000",
            1e-12,
        ),
        (
            "p0_3_masked_filter_overflow_grouped",
            f"SELECT k_all_null_rg, COUNT(*), "
            f"SUM(v_rle) FILTER (WHERE (tiny_ovf + tiny_ovf) > 15) "
            f"FROM {tbl} WHERE id >= 1000 "
            f"GROUP BY k_all_null_rg ORDER BY k_all_null_rg NULLS LAST",
            1e-12,
        ),
    ]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with duckdb.connect(str(src), read_only=True, config={"threads": 4}) as cpu, tenzza.connect(
        str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=4
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for tag, sql, rtol in queries:
            expected = cpu.execute(sql).fetchall()
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            actual = gpu.execute(sql).fetchall()
            _assert_rows_exact(actual, expected, f"{tag}_ds={disabled}", float_rtol=rtol)
            _assert_gpu_clean(gpu, ev0, disabled, f"{tag}_ds={disabled}")
            if tag == "p0_1_all_null_rg_grouped":
                # Verify NULL group received ALL 32,768 rows from RG0 + RG2 (0 row loss!)
                null_row = [r for r in actual if r[0] is None]
                assert len(null_row) == 1 and null_row[0][1] == 32768 and null_row[0][2] == 0

        # Unmasked FILTER overflow must still raise OutOfRangeException on both CPU and GPU
        unmasked_ovf_sql = (
            f"SELECT SUM(v_rle) FILTER (WHERE (tiny_ovf + tiny_ovf) > 15) FROM {tbl}"
        )
        with pytest.raises(duckdb.OutOfRangeException):
            cpu.execute(unmasked_ovf_sql).fetchall()
        with pytest.raises(duckdb.OutOfRangeException):
            gpu.execute(unmasked_ovf_sql).fetchall()

        # SUM_CHECKED_I128 overflow must raise OutOfRangeException on both CPU and GPU
        huge_ovf_sql = f"SELECT SUM(huge_ovf) FROM {tbl}"
        with pytest.raises(duckdb.OutOfRangeException):
            cpu.execute(huge_ovf_sql).fetchall()
        with pytest.raises(duckdb.OutOfRangeException):
            gpu.execute(huge_ovf_sql).fetchall()
        assert int(_read_mem_stats(gpu)["query_live_bytes"]) == 0
