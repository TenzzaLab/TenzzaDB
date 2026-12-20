# SPDX-License-Identifier: Apache-2.0
"""General runtime optimization verification suite for companion `.tzdb` GPU execution.

Validates 5 general operator-level optimizations against a live DuckDB CPU oracle
on synthetic, non-benchmark tables across Cold and Hot executions:

1. Sparse-RG pruning & multi-tier equality scan in point-select lookups
   (0 matches, <64 matches, 64..1023 matches, 1024..2048 matches, >2048 matches,
   wide payload projections, and 35%..80% RG pruning ratios).
2. Wide-row late materialization & progressive sparse-RG batching in filtered
   ORDER BY ... LIMIT Top-N (48-column mixed-codec `.tzdb` table, ASC/DESC/OFFSET/ties/NULLs).
3. General algebraic CSE for ungrouped multi-aggregate SUM/AVG/COUNT/MIN/MAX over
   affine integer expressions `scale * col + offset` (unfiltered, filtered, empty-match,
   all-NULL, >16 aggregates, multi-column, and SQL overflow fail-closed parity).
4. Substream dict-only COUNT(DISTINCT varchar) & RLE-aware COUNT(DISTINCT fixed)
   (NULLs, empty strings, all-NULL, all-empty, INT64_MIN/MAX, mixed RLE+non-RLE).
5. Cost-ordered predicate-first late materialization for multi-filter grouped string scans
   and substream LENGTH/STRLEN-only fast path (dense & sparse keys, NULLs, empty strings,
   and strict multi-byte UTF-8 codepoint fallback parity).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import duckdb
import pytest

import tenzza


from tenzza._probe import detect_gpu_device


_GPU_DEVICE = detect_gpu_device()


def _gpu_available() -> bool:
    if _GPU_DEVICE is None:
        return False
    try:
        con = tenzza.connect(":memory:", mode="gpu", device=_GPU_DEVICE)
        con.execute("SELECT 1").fetchall()
        con.close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _gpu_available(), reason="GPU backend unavailable")


def _assert_rows_equal(
    got: list[tuple[Any, ...]],
    exp: list[tuple[Any, ...]],
    *,
    ordered: bool = True,
    rtol: float = 1e-9,
    label: str = "",
) -> None:
    assert len(got) == len(exp), f"{label}: row count mismatch {len(got)} vs {len(exp)}"
    if not ordered:
        def _sort_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
            return tuple((v is None, "" if v is None else str(v)) for v in row)
        got = sorted(got, key=_sort_key)
        exp = sorted(exp, key=_sort_key)
    for r_idx, (r1, r2) in enumerate(zip(got, exp)):
        assert len(r1) == len(r2), f"{label}: col count mismatch at row {r_idx}"
        for c_idx, (v1, v2) in enumerate(zip(r1, r2)):
            if v1 is None or v2 is None:
                assert v1 is None and v2 is None, (
                    f"{label}: NULL mismatch at ({r_idx},{c_idx}): {v1!r} vs {v2!r}"
                )
            elif isinstance(v1, float) or isinstance(v2, float):
                assert math.isclose(float(v1), float(v2), rel_tol=rtol, abs_tol=1e-9), (
                    f"{label}: float mismatch at ({r_idx},{c_idx}): {v1!r} vs {v2!r}"
                )
            else:
                assert v1 == v2, f"{label}: mismatch at ({r_idx},{c_idx}): {v1!r} vs {v2!r}"


def _build_companion_tzdb(
    tmp_path: Path,
    table_name: str,
    create_sql: str,
    schema_sql: str,
    outer_codec: str = "auto",
) -> tuple[Path, Path, Path]:
    ref_db = tmp_path / f"{table_name}_ref.duckdb"
    shell_db = tmp_path / f"{table_name}_shell.duckdb"
    tz_path = tmp_path / f"{table_name}.tzdb"

    con = tenzza.connect(str(ref_db), mode="gpu", device=_GPU_DEVICE or "auto")
    try:
        con.execute(create_sql)
        con.execute(
            "SELECT * FROM tenzza_write_tzdb(?, ?, ?, ?)",
            [str(tz_path), table_name, f"SELECT * FROM {table_name}", outer_codec],
        )
        con.execute("CHECKPOINT;")
    finally:
        con.close()

    shell = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto")
    try:
        shell.execute(f"CREATE TABLE {table_name} ({schema_sql});")
        shell.execute("CHECKPOINT;")
    finally:
        shell.close()

    return ref_db, shell_db, tz_path


def _storage_stats(con: Any) -> dict[str, Any]:
    cols = [
        "rg_pruned",
        "rg_loaded",
        "col_layout",
        "compressed_segs_loaded",
        "rg_scan_fallback_count",
        "eviction_count",
        "resident_bytes",
        "storage_backend",
        "io_transport",
    ]
    row = con.execute("SELECT * FROM tenzza_storage_stats()").fetchone()
    return dict(zip(cols, row))


# ============================================================================
# 1. Sparse RG Pruning & Multi-Tier Equality Scan in Point Select
# ============================================================================
def test_sparse_point_select_pruning_and_multi_match_tiers(tmp_path: Path) -> None:
    # 3,200,000 rows -> ~26 RGs (122,880 rows/RG).
    # Partition k into disjoint ranges per block so ZoneMap + Bloom64 cleanly prune RGs:
    #   - target_zero: 0 matches (pruned completely)
    #   - target_small (777_777_777): 5 matches in 2 RGs (<64 Tier-1 fast pass)
    #   - target_mid (888_888_888): 180 matches across 3 RGs (64..1023 Tier-2 chunked pass)
    #   - target_large (999_999_999): 1500 matches in 2 RGs (1024..2048 Tier-2 split/RG pass)
    #   - target_overflow (555_555_555): 2600 matches in 2 RGs (>2048 clean fallback)
    ref_db, shell_db, tz_path = _build_companion_tzdb(
        tmp_path,
        "pts",
        """
        CREATE TABLE pts AS
        SELECT
            CASE
                WHEN i IN (1000, 1001, 1002, 260000, 260001) THEN 777777777::BIGINT
                WHEN (i >= 520000 AND i < 520060)
                  OR (i >= 1040000 AND i < 1040060)
                  OR (i >= 1560000 AND i < 1560060) THEN 888888888::BIGINT
                WHEN (i >= 2000000 AND i < 2001200)
                  OR (i >= 2500000 AND i < 2500300) THEN 999999999::BIGINT
                WHEN (i >= 2800000 AND i < 2802600) THEN 555555555::BIGINT
                ELSE (i // 100000) * 10000000::BIGINT + (i % 99999)::BIGINT
            END AS k,
            (i % 1000)::INT AS v_int,
            'payload_' || (i % 50)::VARCHAR AS v_str
        FROM range(3200000) t(i);
        """,
        "k BIGINT, v_int INTEGER, v_str VARCHAR",
    )

    ref = tenzza.connect(str(ref_db), mode="duckdb")
    try:
        # Query total RG count from .tzdb metadata
        info = ref.execute(
            "SELECT num_rgs FROM tenzza_tzdb_info(?)", [str(tz_path)]
        ).fetchone()
        total_rgs = int(info[0])
        assert total_rgs >= 12

        # Use a fresh read-only connection per point value to verify cold sparse loading
        cases = [
            ("zero_out_of_range", "SELECT k FROM pts WHERE k = -123456789", True),
            ("zero_in_range", "SELECT k FROM pts WHERE k = 5000000", True),
            ("tier1_small", "SELECT k FROM pts WHERE k = 777777777", True),
            ("tier2_mid", "SELECT k FROM pts WHERE k = 888888888", True),
            ("tier2_large", "SELECT k FROM pts WHERE k = 999999999", True),
            ("wide_payload", "SELECT k, v_int, v_str FROM pts WHERE k = 777777777", True),
            ("overflow_gt_2048", "SELECT k FROM pts WHERE k = 555555555", False),
        ]
        for label, sql, expect_sparse_pruned in cases:
            exp = ref.execute(sql).fetchall()
            con = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto", read_only=True)
            try:
                got_cold = con.execute(sql).fetchall()
                hs_cold = tenzza.status(con)
                st_cold = _storage_stats(con)
                _assert_rows_equal(got_cold, exp, ordered=False, label=f"{label}_cold")
                assert hs_cold["selected_engine"] == "tenzza", f"{label}_cold: {hs_cold}"
                assert hs_cold["cpu_fallback_executions"] == 0, f"{label}_cold: {hs_cold}"
                assert hs_cold["native_physical_children"] == 0, f"{label}_cold: {hs_cold}"
                assert st_cold["rg_scan_fallback_count"] == 0, f"{label}_cold: {st_cold}"
                if label == "zero_out_of_range":
                    # .tzdb ZoneMap statistics prune out-of-range lookups at plan time (0 RGs / 0 segs).
                    assert st_cold["rg_loaded"] == 0 and st_cold["compressed_segs_loaded"] == 0, (
                        f"{label}: expected plan-time ZoneMap pruning with 0 I/O, got {st_cold}"
                    )
                elif expect_sparse_pruned:
                    # Unified native GPU late-materialization never loads full cold payload columns (<= 1 column's RGs).
                    assert st_cold["compressed_segs_loaded"] <= total_rgs, (
                        f"{label}: expected <= {total_rgs} compressed segs loaded, got {st_cold}"
                    )
                # Hot repeat on same connection
                got_hot = con.execute(sql).fetchall()
                hs_hot = tenzza.status(con)
                _assert_rows_equal(got_hot, exp, ordered=False, label=f"{label}_hot")
                assert hs_hot["selected_engine"] == "tenzza", f"{label}_hot: {hs_hot}"
                assert hs_hot["cpu_fallback_executions"] == 0, f"{label}_hot: {hs_hot}"
            finally:
                con.close()
    finally:
        ref.close()


# ============================================================================
# 2. Wide-Row Late Materialization in Filtered Top-N
# ============================================================================
def test_wide_row_filtered_topn_late_materialization(tmp_path: Path) -> None:
    # Build a 48-column mixed-codec .tzdb table (delta-friendly timestamps/ids, RLE, dict strings, NULLs)
    extra_selects = []
    extra_schema = []
    for c in range(44):
        if c % 4 == 0:
            # Monotonic delta-friendly BIGINT
            extra_selects.append(f"(1000000 + i * {c + 1})::BIGINT AS c{c}")
            extra_schema.append(f"c{c} BIGINT")
        elif c % 4 == 1:
            # RLE-friendly SMALLINT with periodic NULLs
            extra_selects.append(
                f"CASE WHEN i % 97 = 0 THEN NULL ELSE ((i // 200) % 50)::SMALLINT END AS c{c}"
            )
            extra_schema.append(f"c{c} SMALLINT")
        elif c % 4 == 2:
            # Dictionary VARCHAR with periodic NULLs
            extra_selects.append(
                f"CASE WHEN i % 113 = 0 THEN NULL ELSE 'val_' || ((i + {c}) % 40)::VARCHAR END AS c{c}"
            )
            extra_schema.append(f"c{c} VARCHAR")
        else:
            # Regular INT
            extra_selects.append(f"((i * 17 + {c}) % 100000)::INT AS c{c}")
            extra_schema.append(f"c{c} INTEGER")

    create_sql = f"""
        CREATE TABLE wide AS
        SELECT
            ((i % 200000) + (i // 400000) * 50000)::BIGINT AS ts,
            CASE
                WHEN i % 901 = 7 THEN 'https://example.org/needle/item_' || (i % 25)::VARCHAR
                WHEN i % 50 = 0 THEN NULL
                ELSE 'https://other.net/path/' || (i % 100)::VARCHAR
            END AS url,
            (i % 10)::INT AS grp,
            i::BIGINT AS row_uid,
            {', '.join(extra_selects)}
        FROM range(1500000) t(i);
    """
    schema_sql = (
        "ts BIGINT, url VARCHAR, grp INTEGER, row_uid BIGINT, " + ", ".join(extra_schema)
    )
    ref_db, shell_db, _ = _build_companion_tzdb(tmp_path, "wide", create_sql, schema_sql)

    ref = tenzza.connect(str(ref_db), mode="duckdb")
    con = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto", read_only=True)
    try:
        queries = [
            (
                "wide_asc_top10",
                "SELECT * FROM wide WHERE url LIKE '%needle%' ORDER BY ts ASC, row_uid ASC LIMIT 10",
            ),
            (
                "wide_desc_offset",
                "SELECT * FROM wide WHERE url LIKE '%needle%' ORDER BY ts DESC, row_uid DESC LIMIT 10 OFFSET 5",
            ),
            (
                "wide_single_key_asc",
                "SELECT * FROM wide WHERE url LIKE '%needle%' AND grp = 1 ORDER BY ts ASC LIMIT 10",
            ),
        ]
        for label, sql in queries:
            exp = ref.execute(sql).fetchall()
            for phase in ("cold", "hot"):
                got = con.execute(sql).fetchall()
                if "row_uid" in sql:
                    _assert_rows_equal(got, exp, ordered=True, label=f"{label}_{phase}")
                else:
                    # Single-key ORDER BY may tie on ts; verify exact count and multiset of ts bounds
                    assert len(got) == len(exp) == 10
                    assert [r[0] for r in got] == [r[0] for r in exp]
                    # Every returned row must satisfy the predicate
                    for r in got:
                        assert r[1] is not None and "needle" in r[1] and r[2] == 1
    finally:
        con.close()
        ref.close()


# ============================================================================
# 3. General Algebraic CSE for Multi-Aggregate SUM(col + c) / AVG(col + c)
# ============================================================================
def test_algebraic_cse_multi_agg_sum_avg(tmp_path: Path) -> None:
    ref_db, shell_db, _ = _build_companion_tzdb(
        tmp_path,
        "cse",
        """
        CREATE TABLE cse AS
        SELECT
            CASE WHEN i % 11 = 0 THEN NULL ELSE ((i % 2001) - 1000)::INT END AS x,
            CASE WHEN i % 13 = 0 THEN NULL ELSE ((i % 501) - 250)::BIGINT END AS b,
            (i % 10)::INT AS y,
            NULL::INT AS all_null_col
        FROM range(1000000) t(i);
        """,
        "x INTEGER, b BIGINT, y INTEGER, all_null_col INTEGER",
    )

    ref = tenzza.connect(str(ref_db), mode="duckdb")
    con = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto", read_only=True)
    try:
        sum_90 = ", ".join(f"SUM(x + {k})" for k in range(90))
        sum_20_flt = ", ".join(f"SUM(x + {k - 10})" for k in range(20))
        avg_25_mix = ", ".join(
            [f"SUM(x + {k})" for k in range(10)]
            + [f"AVG(x - {k})" for k in range(10)]
            + [
                "SUM(2 * x + 3)",
                "AVG(3 * x - 7)",
                "COUNT(x)",
                "COUNT(x + 5)",
                "MIN(x)",
                "MAX(x)",
                "MIN(x + 2)",
                "MAX(x - 2)",
                "COUNT(*)",
            ]
        )
        queries = [
            ("sum_90", f"SELECT {sum_90} FROM cse"),
            ("sum_20_filtered", f"SELECT {sum_20_flt} FROM cse WHERE y >= 4"),
            ("avg_25_mixed", f"SELECT {avg_25_mix} FROM cse"),
            ("avg_25_filtered", f"SELECT {avg_25_mix} FROM cse WHERE y <> 0 AND y < 7"),
            (
                "multi_base_cols",
                "SELECT SUM(x), SUM(x + 7), AVG(x - 3), SUM(b), SUM(b - 11), AVG(b + 5), COUNT(x), COUNT(b) "
                "FROM cse WHERE y > 2",
            ),
            (
                "empty_filter",
                "SELECT SUM(x), SUM(x + 1), AVG(x + 2), MIN(x), MAX(x), COUNT(x), COUNT(*) "
                "FROM cse WHERE y > 9999",
            ),
            (
                "all_null_col",
                "SELECT SUM(all_null_col), SUM(all_null_col + 5), AVG(all_null_col + 1), "
                "MIN(all_null_col), MAX(all_null_col), COUNT(all_null_col), COUNT(*) FROM cse",
            ),
        ]
        for label, sql in queries:
            exp = ref.execute(sql).fetchall()
            for phase in ("cold", "hot"):
                got = con.execute(sql).fetchall()
                _assert_rows_equal(got, exp, ordered=True, label=f"{label}_{phase}")
                hs = con.execute(
                    "SELECT cpu_fallback_executions FROM tenzza_status()"
                ).fetchone()
                assert hs[0] == 0, f"{label}_{phase}: unexpected CPU fallback"
    finally:
        con.close()
        ref.close()


def test_algebraic_cse_overflow_fails_closed(tmp_path: Path) -> None:
    # INT32_MAX + 1 must raise OutOfRangeException just like DuckDB CPU!
    ref_db, shell_db, _ = _build_companion_tzdb(
        tmp_path,
        "ovf",
        """
        CREATE TABLE ovf AS
        SELECT CASE WHEN i = 10 THEN 2147483647::INT ELSE 1::INT END AS x
        FROM range(10000) t(i);
        """,
        "x INTEGER",
    )
    con = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto", read_only=True)
    try:
        with pytest.raises(duckdb.OutOfRangeException):
            con.execute("SELECT SUM(x), AVG(x + 1) FROM ovf").fetchall()
    finally:
        con.close()


# ============================================================================
# 4. Dict-Only COUNT(DISTINCT varchar) & RLE-Aware COUNT(DISTINCT fixed)
# ============================================================================
def test_dict_only_varchar_and_rle_fixed_distinct(tmp_path: Path) -> None:
    ref_db, shell_db, _ = _build_companion_tzdb(
        tmp_path,
        "dist",
        """
        CREATE TABLE dist AS
        SELECT
            CASE
                WHEN i % 5000 = 0 THEN NULL
                WHEN i % 1000 = 1 THEN ''
                ELSE 'tok_' || ((i // 3) % 7500)::VARCHAR
            END AS s_dict,
            NULL::VARCHAR AS s_all_null,
            ''::VARCHAR AS s_all_empty,
            CASE
                WHEN i = 0 THEN CAST('-9223372036854775808' AS BIGINT)
                WHEN i = 1 THEN 9223372036854775807::BIGINT
                WHEN i = 2 THEN 0::BIGINT
                WHEN i % 777 = 0 THEN NULL
                ELSE ((i // 400) - 2000)::BIGINT
            END AS b_rle,
            NULL::BIGINT AS b_all_null
        FROM range(1200000) t(i);
        """,
        "s_dict VARCHAR, s_all_null VARCHAR, s_all_empty VARCHAR, b_rle BIGINT, b_all_null BIGINT",
    )

    ref = tenzza.connect(str(ref_db), mode="duckdb")
    con = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto", read_only=True)
    try:
        queries = [
            ("str_dict", "SELECT COUNT(DISTINCT s_dict) FROM dist"),
            ("str_all_null", "SELECT COUNT(DISTINCT s_all_null) FROM dist"),
            ("str_all_empty", "SELECT COUNT(DISTINCT s_all_empty) FROM dist"),
            ("fixed_rle", "SELECT COUNT(DISTINCT b_rle) FROM dist"),
            ("fixed_all_null", "SELECT COUNT(DISTINCT b_all_null) FROM dist"),
        ]
        for label, sql in queries:
            exp = ref.execute(sql).fetchall()
            for phase in ("cold", "hot"):
                got = con.execute(sql).fetchall()
                _assert_rows_equal(got, exp, ordered=True, label=f"{label}_{phase}")
                st = _storage_stats(con)
                assert st["storage_backend"] == "tzdb", f"{label}_{phase}: expected tzdb backend, got {st}"
    finally:
        con.close()
        ref.close()


# ============================================================================
# 5. Cost-Ordered Multi-Filter Late Materialization & Substream LENGTH-Only
# ============================================================================
def test_cost_ordered_multi_filter_and_substream_length(tmp_path: Path) -> None:
    ref_db, shell_db, tz_path = _build_companion_tzdb(
        tmp_path,
        "strmf",
        """
        CREATE TABLE strmf AS
        SELECT
            (i % 80)::SMALLINT AS dense_k,
            ((i % 80) * 1000000::BIGINT) AS sparse_k,
            (i // 100)::BIGINT AS uid,
            CASE
                WHEN i % 15 = 0 THEN NULL
                WHEN i % 7 = 0 THEN ''
                ELSE 'https://example.org/p/' || repeat('a', (i % 80)::INT + 1)
            END AS ascii_url,
            CASE
                WHEN i % 19 = 0 THEN NULL
                WHEN i % 9 = 0 THEN ''
                WHEN i % 3 = 0 THEN 'café_' || repeat('é', ((i % 80) // 3)::INT + 1)
                WHEN i % 3 = 1 THEN '日本語_' || repeat('語', ((i % 80) // 4)::INT + 1)
                ELSE 'rocket_🚀_' || repeat('x', (i % 80)::INT + 1)
            END AS utf8_title,
            CASE
                WHEN i % 2500 = 13 THEN 'grp_' || (i % 12)::VARCHAR
                WHEN i % 2500 = 14 THEN NULL
                ELSE ''
            END AS small_key,
            CASE
                WHEN i % 2500 = 13 AND i % 2 = 0 THEN 'alpha_hit_' || repeat('z', 20)
                ELSE 'other_' || repeat('q', 180)
            END AS big_payload,
            CASE
                WHEN i % 2500 = 13 THEN 'tag_alpha_' || (i % 5)::VARCHAR
                ELSE 'tag_none'
            END AS small_tag
        FROM range(1500000) t(i);
        """,
        "dense_k SMALLINT, sparse_k BIGINT, uid BIGINT, ascii_url VARCHAR, utf8_title VARCHAR, "
        "small_key VARCHAR, big_payload VARCHAR, small_tag VARCHAR",
    )

    ref = tenzza.connect(str(ref_db), mode="duckdb")
    try:
        total_rgs = int(
            ref.execute("SELECT num_rgs FROM tenzza_tzdb_info(?)", [str(tz_path)]).fetchone()[0]
        )

        # 5A: Multi-filter predicate-first grouped string scans
        mf_queries = [
            (
                "two_pos_likes_cost_ordered",
                "SELECT small_key, COUNT(*), MIN(big_payload), COUNT(DISTINCT uid) "
                "FROM strmf "
                "WHERE big_payload LIKE '%alpha%' AND small_tag LIKE '%alpha%' AND small_key <> '' "
                "GROUP BY small_key ORDER BY 2 DESC LIMIT 10",
            ),
            (
                "pos_and_neg_like",
                "SELECT small_key, COUNT(*), MIN(ascii_url), COUNT(DISTINCT uid) "
                "FROM strmf "
                "WHERE small_tag LIKE '%alpha%' AND big_payload NOT LIKE '%q%' AND small_key <> '' "
                "GROUP BY small_key ORDER BY 2 DESC LIMIT 10",
            ),
        ]
        for label, sql in mf_queries:
            exp = ref.execute(sql).fetchall()
            con = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto", read_only=True)
            try:
                got_cold = con.execute(sql).fetchall()
                st_cold = _storage_stats(con)
                _assert_rows_equal(got_cold, exp, ordered=False, label=f"{label}_cold")
                # Must NOT load all 4 columns x total_rgs upfront into VRAM!
                assert st_cold["compressed_segs_loaded"] < total_rgs * 4, (
                    f"{label}_cold: expected predicate-first late-mat/pruning (<{total_rgs * 4} segs), got {st_cold}"
                )
                got_hot = con.execute(sql).fetchall()
                _assert_rows_equal(got_hot, exp, ordered=False, label=f"{label}_hot")
            finally:
                con.close()

        # 5B: Substream LENGTH/STRLEN-only fast path & multi-byte UTF-8 fallback
        len_queries = [
            (
                "ascii_length_dense",
                "SELECT dense_k, AVG(LENGTH(ascii_url)), COUNT(*) AS c FROM strmf "
                "WHERE ascii_url <> '' GROUP BY dense_k HAVING COUNT(*) > 100 ORDER BY 2 DESC LIMIT 10",
            ),
            (
                "ascii_strlen_dense",
                "SELECT dense_k, AVG(STRLEN(ascii_url)), COUNT(*) AS c FROM strmf "
                "WHERE ascii_url <> '' GROUP BY dense_k HAVING COUNT(*) > 100 ORDER BY 2 DESC LIMIT 10",
            ),
            (
                "ascii_length_sparse_key",
                "SELECT sparse_k, AVG(LENGTH(ascii_url)), COUNT(*) AS c FROM strmf "
                "WHERE ascii_url <> '' GROUP BY sparse_k HAVING COUNT(*) > 100 ORDER BY 2 DESC LIMIT 10",
            ),
            (
                "utf8_strlen_bytes",
                "SELECT dense_k, AVG(STRLEN(utf8_title)), COUNT(*) AS c FROM strmf "
                "WHERE utf8_title <> '' GROUP BY dense_k HAVING COUNT(*) > 100 ORDER BY 2 DESC LIMIT 10",
            ),
            (
                "utf8_length_codepoints_substream",
                "SELECT dense_k, AVG(LENGTH(utf8_title)), COUNT(*) AS c FROM strmf "
                "WHERE utf8_title <> '' GROUP BY dense_k HAVING COUNT(*) > 100 ORDER BY 2 DESC LIMIT 10",
            ),
        ]
        # Sanity check: multi-byte UTF-8 column actually has byte length != char length!
        exp_bytes = ref.execute(len_queries[3][1]).fetchall()
        exp_chars = ref.execute(len_queries[4][1]).fetchall()
        assert exp_bytes[0][1] > exp_chars[0][1] + 0.5, (
            f"Test fixture sanity failed: byte avg {exp_bytes[0][1]} vs char avg {exp_chars[0][1]}"
        )

        for label, sql in len_queries:
            exp = ref.execute(sql).fetchall()
            con = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto", read_only=True)
            try:
                for phase in ("cold", "hot"):
                    got = con.execute(sql).fetchall()
                    hs = tenzza.status(con)
                    st = _storage_stats(con)
                    _assert_rows_equal(got, exp, ordered=True, label=f"{label}_{phase}")
                    assert hs["selected_engine"] == "tenzza", f"{label}_{phase}: {hs}"
                    assert hs["cpu_fallback_executions"] == 0, f"{label}_{phase}: {hs}"
                    assert hs["native_physical_children"] == 0, f"{label}_{phase}: {hs}"
                    assert st["rg_scan_fallback_count"] == 0, f"{label}_{phase}: {st}"
                    if label == "utf8_length_codepoints_substream":
                        # Unified zero-copy GPU evaluates UTF-8 LENGTH(s) directly on resident
                        # COL_VARCHAR_NATIVE_COMP (or compact COL_VARCHAR_FLAT / COL_ABSENT on warm reuse).
                        assert st["col_layout"] in {
                            "COL_VARCHAR_NATIVE_COMP",
                            "COL_VARCHAR_FLAT",
                            "COL_ABSENT",
                        }, (
                            f"{label}_{phase}: expected zero-copy/resident UTF-8 length layout, got {st}"
                        )
            finally:
                con.close()

        # Verify byte-length (STRLEN) and codepoint-length (LENGTH) cache keys never collide
        # when executed sequentially on the same connection.
        con = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE or "auto", read_only=True)
        try:
            got_b = con.execute(len_queries[3][1]).fetchall()
            got_c = con.execute(len_queries[4][1]).fetchall()
            got_b2 = con.execute(len_queries[3][1]).fetchall()
            got_c2 = con.execute(len_queries[4][1]).fetchall()
            _assert_rows_equal(got_b, exp_bytes, ordered=True, label="same_conn_strlen_cold")
            _assert_rows_equal(got_c, exp_chars, ordered=True, label="same_conn_length_cold")
            _assert_rows_equal(got_b2, exp_bytes, ordered=True, label="same_conn_strlen_hot")
            _assert_rows_equal(got_c2, exp_chars, ordered=True, label="same_conn_length_hot")
        finally:
            con.close()
    finally:
        ref.close()
