# SPDX-License-Identifier: Apache-2.0
"""Regression tests for GPU deduplicated FSST compaction, 8-byte RLE & FOR+BitPacking,
bounded chunked VARCHAR aggregation (default and TENZZA_DISABLE_SPECIALIZATIONS=1),
and DATE/TIMESTAMP +/-infinity +/- INTERVAL parity.
"""

from __future__ import annotations

import math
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
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="FSST compaction, 8B fixed-comp, and chunked agg suite requires a CUDA or ROCm/HIP GPU",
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
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = 16384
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


def _build_fsst_and_fixed_comp_db(db_path: Path, n_rows: int = 240_000) -> None:
    """Build a multi-RG table with:
    - Repeated long structured VARCHAR columns (>8 MiB unique dict bytes across ~48K unique values)
      including NULL, '', multi-byte UTF-8, and embedded newlines to trigger GPU FSST compaction.
    - 8-byte BIGINT with long runs to exercise 8-byte RLE in fixed_comp_tzdb_upload.
    - 8-byte TIMESTAMP with 38-41-bit delta range to exercise 8-byte FOR+BitPacking.
    """
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE web_events AS
            SELECT
                i::BIGINT AS row_id,
                ((i // 8) * 100000000003 + 7)::BIGINT AS rle_i64,
                (TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i * 13) SECOND)::TIMESTAMP AS for_ts,
                (i % 128)::INTEGER AS bucket_id,
                CASE
                    WHEN i % 73 = 0 THEN NULL
                    WHEN i % 11 = 0 THEN ''
                    ELSE 'tag_' || (i % 400)::VARCHAR
                END AS tag_str,
                CASE
                    WHEN i % 97 = 0 THEN NULL
                    WHEN i % 43 = 0 THEN ''
                    WHEN i % 37 = 0 THEN
                        'https://host' || (i % 24)::VARCHAR || '.example.org/utf8-测试-'
                        || (i % 12000)::VARCHAR || '/line1' || chr(10) || 'line2/'
                        || repeat('path_segment_', 10)
                    WHEN i % 19 = 0 THEN
                        'https://needle' || (i % 16)::VARCHAR || '.example.org/catalog/item/'
                        || (i % 18000)::VARCHAR || '/' || repeat('alpha_beta_', 12)
                    ELSE
                        'https://cdn' || (i % 32)::VARCHAR || '.example.net/articles/archive/'
                        || (i % 28000)::VARCHAR || '/' || repeat('common_token_', 11)
                END AS big_uri,
                CASE
                    WHEN i % 89 = 0 THEN NULL
                    WHEN i % 13 = 0 THEN ''
                    ELSE
                        'https://www.ref' || (i % 20)::VARCHAR || '.example.com/search/results/'
                        || (i % 22000)::VARCHAR || '/' || repeat('ref_payload_', 11)
                END AS big_ref
            FROM range({n_rows}) t(i);

            CREATE TABLE dim_rle AS
            SELECT
                (k * 100000000003 + 7)::BIGINT AS rle_i64,
                ('grp_' || (k % 17)::VARCHAR) AS grp_name
            FROM range(0, 30000, 10) t(k);

            CREATE TABLE dim_uri AS
            SELECT DISTINCT big_uri, (length(big_uri) % 13)::INTEGER AS uri_tier
            FROM web_events
            WHERE big_uri IS NOT NULL AND (row_id % 19 = 0)
            LIMIT 250;

            CHECKPOINT;
            """
        )
    finally:
        con.close()


def _copy_dim_tables_to_shell(shell_db: Path, ref_db: Path) -> None:
    con = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        con.execute(f"ATTACH '{ref_db}' AS src (READ_ONLY)")
        con.execute("CREATE TABLE dim_rle AS SELECT * FROM src.dim_rle")
        con.execute("CREATE TABLE dim_uri AS SELECT * FROM src.dim_uri")
        con.execute("DETACH src")
        con.execute("CHECKPOINT")
    finally:
        con.close()


@pytest.fixture(scope="module")
def vram_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("fsst_fixed_chunked")
    ref_db = base / "web_events_ref.db"
    shell_db = base / "web_events_tzdb.db"
    _build_fsst_and_fixed_comp_db(ref_db)
    _export_companion_tzdb(ref_db, shell_db, "web_events", _GPU_DEVICE, rg_size=16384)
    _copy_dim_tables_to_shell(shell_db, ref_db)
    return ref_db, shell_db


def test_fsst_compaction_and_8byte_fixed_comp_parity(
    vram_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact parity across SELECT, WHERE, LIKE, GROUP BY, COUNT(DISTINCT), and JOIN
    over FSST-compacted VARCHAR, 8-byte RLE BIGINT, and 8-byte FOR+BitPacking TIMESTAMP."""
    ref_db, shell_db = vram_fixture
    queries = [
        (
            "select_null_empty_utf8_nl",
            "SELECT row_id, rle_i64, for_ts, big_uri "
            "FROM web_events WHERE row_id < 400 ORDER BY row_id",
        ),
        (
            "where_8b_rle_and_for_ts",
            "SELECT COUNT(*), MIN(rle_i64), MAX(rle_i64), MIN(for_ts), MAX(for_ts) "
            "FROM web_events "
            "WHERE rle_i64 BETWEEN 500000000000000 AND 1500000000000000 "
            "AND for_ts >= TIMESTAMP '2024-01-10 00:00:00' "
            "AND for_ts < TIMESTAMP '2024-01-25 00:00:00'",
        ),
        (
            "like_on_fsst_ascii_and_utf8",
            "SELECT "
            "SUM(CASE WHEN big_uri LIKE '%needle%' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN big_uri LIKE '%utf8-测试-%' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN big_uri IS NULL THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN big_uri = '' THEN 1 ELSE 0 END) "
            "FROM web_events",
        ),
        (
            "group_by_8b_rle_and_ts",
            "SELECT rle_i64, COUNT(*) AS c, MIN(for_ts), MAX(for_ts) "
            "FROM web_events WHERE rle_i64 < 50000000000000 "
            "GROUP BY rle_i64 ORDER BY rle_i64 LIMIT 30",
        ),
        (
            "count_distinct_fsst_and_8b",
            "SELECT bucket_id % 8 AS b, COUNT(DISTINCT big_uri), COUNT(DISTINCT rle_i64), "
            "COUNT(DISTINCT for_ts) "
            "FROM web_events GROUP BY 1 ORDER BY 1",
        ),
        (
            "join_on_8b_rle",
            "SELECT d.grp_name, COUNT(*) AS c, MIN(w.for_ts), MIN(w.big_uri) "
            "FROM web_events w INNER JOIN dim_rle d ON w.rle_i64 = d.rle_i64 "
            "GROUP BY d.grp_name ORDER BY d.grp_name",
        ),
        (
            "join_on_fsst_varchar",
            "SELECT d.uri_tier, COUNT(*) AS c, MIN(w.rle_i64) "
            "FROM web_events w INNER JOIN dim_uri d ON w.big_uri = d.big_uri "
            "GROUP BY d.uri_tier ORDER BY d.uri_tier",
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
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
            gpu_runs = 0
            for name, sql in queries:
                st0 = tenzza.status(con)
                got = con.execute(sql).fetchall()
                st1 = tenzza.status(con)
                if int(st1["native_query_executions"]) > int(st0["native_query_executions"]):
                    gpu_runs += 1
                _assert_rows_equal(got, expected[name], f"[ds={disable_spec}] {name}")
            assert gpu_runs == len(queries), (
                f"Expected native GPU execution for all queries (ds={disable_spec}), "
                f"got {gpu_runs}/{len(queries)}"
            )
            st_final = tenzza.status(con)
            assert int(st_final.get("eviction_count", 0)) == 0, (
                f"Unexpected store evictions under sufficient VRAM (ds={disable_spec}): {st_final}"
            )
        finally:
            con.close()


def test_computed_varchar_group_by_and_filtered_wide_min_parity(
    vram_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify computed VARCHAR GROUP BY (SPLIT_PART, REGEXP_REPLACE, LOWER) with ORDER BY LIMIT,
    HAVING, filtered wide MIN(varchar), and mixed COUNT(DISTINCT) + MIN(varchar) in both
    default and TENZZA_DISABLE_SPECIALIZATIONS=1 modes."""
    ref_db, shell_db = vram_fixture
    queries = [
        (
            "split_part_topn",
            "SELECT SPLIT_PART(big_uri, '/', 3) AS host, COUNT(*) AS c "
            "FROM web_events WHERE big_uri IS NOT NULL "
            "GROUP BY 1 ORDER BY c DESC, 1 ASC LIMIT 10",
        ),
        (
            "split_part_having_topn",
            "SELECT SPLIT_PART(big_uri, '/', 3) AS host, COUNT(*) AS c "
            "FROM web_events WHERE big_uri IS NOT NULL "
            "GROUP BY 1 HAVING COUNT(*) > 500 ORDER BY c DESC, 1 ASC LIMIT 10",
        ),
        (
            "regexp_replace_avg_len_min_topn",
            "SELECT REGEXP_REPLACE(big_ref, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS dom, "
            "AVG(LENGTH(big_ref)) AS avg_l, COUNT(*) AS c, MIN(big_ref) AS sample_ref "
            "FROM web_events WHERE big_ref <> '' "
            "GROUP BY 1 HAVING COUNT(*) > 500 ORDER BY c DESC, 1 ASC LIMIT 10",
        ),
        (
            "lower_group_by_topn",
            "SELECT LOWER(SPLIT_PART(big_ref, '/', 3)) AS ldom, COUNT(*) AS c, MAX(big_ref) "
            "FROM web_events WHERE big_ref IS NOT NULL "
            "GROUP BY 1 ORDER BY c DESC, 1 ASC LIMIT 10",
        ),
        (
            "filtered_wide_min_topn",
            "SELECT tag_str, MIN(big_uri) AS u, COUNT(*) AS c "
            "FROM web_events WHERE big_uri LIKE '%needle%' AND tag_str <> '' "
            "GROUP BY tag_str ORDER BY c DESC, tag_str ASC LIMIT 10",
        ),
        (
            "mixed_count_distinct_and_wide_min",
            "SELECT tag_str, MIN(big_uri) AS u, MIN(big_ref) AS r, COUNT(*) AS c, "
            "COUNT(DISTINCT rle_i64) AS ndv_rle "
            "FROM web_events WHERE tag_str <> '' "
            "GROUP BY tag_str ORDER BY c DESC, tag_str ASC LIMIT 10",
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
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
            gpu_runs = 0
            for name, sql in queries:
                st0 = tenzza.status(con)
                got = con.execute(sql).fetchall()
                st1 = tenzza.status(con)
                if int(st1["native_query_executions"]) > int(st0["native_query_executions"]):
                    gpu_runs += 1
                _assert_rows_equal(got, expected[name], f"[ds={disable_spec}] {name}")
            assert gpu_runs == len(queries), (
                f"Expected native GPU execution for all queries (ds={disable_spec}), "
                f"got {gpu_runs}/{len(queries)}"
            )
            st_final = tenzza.status(con)
            assert int(st_final.get("eviction_count", 0)) == 0, (
                f"Unexpected store evictions during chunked agg (ds={disable_spec}): {st_final}"
            )
        finally:
            con.close()


def test_fused_date_timestamp_infinity_interval_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify DATE/TIMESTAMP +/-infinity +/- INTERVAL preserves +/-infinity without
    OutOfRangeException and rejects out-of-range finite results matching DuckDB 1.3.0."""
    db_path = tmp_path / "temporal_inf.db"
    setup = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        setup.execute(
            """
            CREATE TABLE t_inf (id INTEGER, d DATE, ts TIMESTAMP);
            INSERT INTO t_inf VALUES
                (0, DATE 'infinity', TIMESTAMP 'infinity'),
                (1, DATE '-infinity', TIMESTAMP '-infinity'),
                (2, DATE '2024-02-29', TIMESTAMP '2024-02-29 12:34:56.123456'),
                (3, DATE '1970-01-01', TIMESTAMP '1970-01-01 00:00:00'),
                (4, NULL, NULL);

            CREATE TABLE t_only_inf (id INTEGER, ts TIMESTAMP);
            INSERT INTO t_only_inf VALUES
                (0, TIMESTAMP 'infinity'),
                (1, TIMESTAMP '-infinity'),
                (2, NULL);

            CREATE TABLE t_ovf_pos (id INTEGER, d DATE);
            INSERT INTO t_ovf_pos VALUES (0, DATE '5881580-07-10');

            CREATE TABLE t_ovf_neg (id INTEGER, d DATE);
            INSERT INTO t_ovf_neg VALUES (0, DATE '5877641-06-25 (BC)');

            CREATE TABLE t_ovf_ts (id INTEGER, ts TIMESTAMP);
            INSERT INTO t_ovf_ts VALUES (0, TIMESTAMP '294247-01-09 04:00:54.775806');
            CHECKPOINT;
            """
        )
    finally:
        setup.close()

    parity_queries = [
        ("date_plus_1d", "SELECT id, d + INTERVAL '1 day' FROM t_inf ORDER BY id"),
        ("date_minus_1d", "SELECT id, d - INTERVAL '1 day' FROM t_inf ORDER BY id"),
        ("date_plus_1m", "SELECT id, d + INTERVAL '1 month' FROM t_inf ORDER BY id"),
        ("date_minus_1m", "SELECT id, d - INTERVAL '1 month' FROM t_inf ORDER BY id"),
        ("date_plus_1h_to_ts", "SELECT id, d + INTERVAL '1 hour' FROM t_inf ORDER BY id"),
        ("date_minus_30min_to_ts", "SELECT id, d - INTERVAL '30 minutes' FROM t_inf ORDER BY id"),
        (
            "date_plus_m_d_h",
            "SELECT id, d + INTERVAL '1 month 5 days 2 hours' FROM t_inf ORDER BY id",
        ),
        ("ts_plus_1d", "SELECT id, ts + INTERVAL '1 day' FROM t_inf ORDER BY id"),
        ("ts_minus_1d", "SELECT id, ts - INTERVAL '1 day' FROM t_inf ORDER BY id"),
        ("ts_plus_1m_500us", "SELECT id, ts + INTERVAL '1 month 500 microseconds' FROM t_inf ORDER BY id"),
        ("ts_minus_500us", "SELECT id, ts - INTERVAL '500 microseconds' FROM t_inf ORDER BY id"),
        (
            "ts_only_inf_huge_interval",
            "SELECT id, ts + INTERVAL '200000000 days' FROM t_only_inf ORDER BY id",
        ),
    ]

    overflow_queries = [
        "SELECT d + INTERVAL '1 day' FROM t_ovf_pos",
        "SELECT d - INTERVAL '1 day' FROM t_ovf_neg",
        "SELECT ts + INTERVAL '10 days' FROM t_ovf_ts",
    ]

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in parity_queries}
        for sql in overflow_queries:
            with pytest.raises((duckdb.OutOfRangeException, duckdb.ConversionException)):
                oracle.execute(sql).fetchall()
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(db_path), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=2
        )
        try:
            for name, sql in parity_queries:
                got = con.execute(sql).fetchall()
                _assert_rows_equal(got, expected[name], f"[ds={disable_spec}] {name}")
            for sql in overflow_queries:
                with pytest.raises((duckdb.OutOfRangeException, duckdb.ConversionException)):
                    con.execute(sql).fetchall()
        finally:
            con.close()


def _build_dict_fsst_s1_cms_db(db_path: Path, n_rows: int = 760_000) -> None:
    """Build a multi-RG table whose VARCHAR column compacts into TENZZA_VNATIVE_SEG_DICT_FSST
    with >262,144 unique entries so S1 slice-agg activates both CMS Pass-1 (FsstHostExtractAndHash)
    and cached Pass-2 (DictFsstSliceAggKernel have_cached=true) when HAVING COUNT(*) >= 4.

    Uses distinct prime/spaced moduli so every top group has a strictly unique count (avoiding
    tie-ordering ambiguity without adding a secondary ORDER BY tie-break key that would bypass S1).
    """
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE s1_edge_urls AS
            SELECT
                i::BIGINT AS row_id,
                CASE
                    WHEN i % 1009 = 0 THEN NULL
                    WHEN i % 1013 = 0 THEN ''
                    WHEN i % 199 = 1 THEN '   '
                    WHEN i % 293 = 2 THEN '     '
                    WHEN i % 193 = 3 THEN
                        'http://example.com/path/to/page' || chr(10) || 'more'
                    WHEN i % 211 = 4 THEN
                        'https://www.site.org/a/b' || chr(10) || 'c'
                    WHEN i % 229 = 5 THEN
                        'http://longnl.example.com/alpha/beta/gamma/delta/epsilon/zeta'
                        || chr(10) || 'tail_after_newline_payload'
                    WHEN i % 251 = 6 THEN
                        'https://www.deepnl.example.org/p0/p1/p2/p3/p4/p5/p6/p7/p8'
                        || chr(10) || 'after_nl_end'
                    WHEN i % 263 = 7 THEN
                        '  trimmed_hot_0  '
                    WHEN i % 277 = 8 THEN
                        '  trimmed_hot_1  '
                    WHEN i % 151 = 9 THEN
                        'https://ultra0.example.org/'
                        || repeat('abcdefghij_', 46) || 'TAIL_0_END'
                    WHEN i % 163 = 10 THEN
                        'https://ultra1.example.org/'
                        || repeat('klmnopqrst_', 46) || 'TAIL_1_END'
                    WHEN i % 11 = 0 THEN
                        'https://www.top0.example.com/articles/sec/'
                        || (i % 40)::VARCHAR || '/' || repeat('common_url_token_', 4)
                    WHEN i % 13 = 0 THEN
                        'https://www.top1.example.com/articles/sec/'
                        || (i % 40)::VARCHAR || '/' || repeat('common_url_token_', 4)
                    WHEN i % 17 = 0 THEN
                        'http://plain0.example.net/items/view/'
                        || (i % 30)::VARCHAR || '/' || repeat('common_url_token_', 4)
                    WHEN i % 19 = 0 THEN
                        'http://plain1.example.net/items/view/'
                        || (i % 30)::VARCHAR || '/' || repeat('common_url_token_', 4)
                    ELSE
                        'https://u' || ((i % 380000) % 5000)::VARCHAR
                        || '.filler.example.com/path/seg/' || (i % 380000)::VARCHAR
                        || '/' || repeat('common_url_token_', 4)
                END AS url
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


@pytest.fixture(scope="module")
def dict_fsst_s1_cms_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("dict_fsst_s1_cms")
    ref_db = base / "s1_edge_urls_ref.db"
    shell_db = base / "s1_edge_urls_tzdb.db"
    _build_dict_fsst_s1_cms_db(ref_db)
    _export_companion_tzdb(ref_db, shell_db, "s1_edge_urls", _GPU_DEVICE, rg_size=16384)
    return ref_db, shell_db


def test_dict_fsst_s1_host_extract_newline_after_slash_parity(
    dict_fsst_s1_cms_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1 regression: HOST_EXTRACT S1 over DICT_FSST on URLs containing '\n' after '/'
    must return the exact full untransformed string key and exact group counts in both
    use_cms_cache=true (HAVING COUNT(*) >= 4) and use_cms_cache=false (no HAVING) paths,
    under both default and TENZZA_DISABLE_SPECIALIZATIONS=1."""
    ref_db, shell_db = dict_fsst_s1_cms_fixture
    queries = [
        (
            "host_extract_cms_cache_count",
            "SELECT REGEXP_REPLACE(url, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS h, "
            "COUNT(*) AS c "
            "FROM s1_edge_urls WHERE url <> '' "
            "GROUP BY 1 HAVING COUNT(*) >= 4 ORDER BY c DESC LIMIT 12",
        ),
        (
            "host_extract_cms_cache_q28_shape",
            "SELECT REGEXP_REPLACE(url, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS h, "
            "AVG(LENGTH(url)) AS avg_l, COUNT(*) AS c, MIN(url) AS min_u "
            "FROM s1_edge_urls WHERE url <> '' "
            "GROUP BY 1 HAVING COUNT(*) >= 4 ORDER BY c DESC LIMIT 12",
        ),
        (
            "host_extract_no_cms_count",
            "SELECT REGEXP_REPLACE(url, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS h, "
            "COUNT(*) AS c "
            "FROM s1_edge_urls WHERE url <> '' "
            "GROUP BY 1 ORDER BY c DESC LIMIT 12",
        ),
    ]

    expected_nl_keys = {
        "http://example.com/path/to/page\nmore",
        "https://www.site.org/a/b\nc",
        "http://longnl.example.com/alpha/beta/gamma/delta/epsilon/zeta\ntail_after_newline_payload",
        "https://www.deepnl.example.org/p0/p1/p2/p3/p4/p5/p6/p7/p8\nafter_nl_end",
    }

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        distinct_urls = oracle.execute("SELECT COUNT(DISTINCT url) FROM s1_edge_urls").fetchone()[0]
        assert distinct_urls > 262_144, (
            f"Expected >262,144 distinct entries to activate S1 CMS, got {distinct_urls}"
        )
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for name in ("host_extract_cms_cache_count", "host_extract_no_cms_count"):
        present = {row[0] for row in expected[name]}
        assert expected_nl_keys.issubset(present), (
            f"{name}: oracle missing expected newline-after-slash keys: "
            f"{expected_nl_keys - present}"
        )
        counts = [row[1] for row in expected[name]]
        assert len(counts) == len(set(counts)), (
            f"{name}: expected strictly distinct top-12 counts, got {counts}"
        )

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=2
        )
        try:
            gpu_runs = 0
            for name, sql in queries:
                st0 = tenzza.status(con)
                got = con.execute(sql).fetchall()
                st1 = tenzza.status(con)
                if int(st1["native_query_executions"]) > int(st0["native_query_executions"]):
                    gpu_runs += 1
                if disable_spec == "0":
                    assert st1.get("physical_variant") != "agg.a3_compressed_preagg", (
                        f"{name}: retired agg.a3_compressed_preagg must not run, got {st1}"
                    )
                _assert_rows_equal(got, expected[name], f"[ds={disable_spec}] {name}")
            assert gpu_runs == len(queries), (
                f"Expected native GPU execution for all HOST_EXTRACT queries (ds={disable_spec}), "
                f"got {gpu_runs}/{len(queries)}"
            )
            st_final = tenzza.status(con)
            assert int(st_final.get("eviction_count", 0)) == 0, (
                f"Unexpected store evictions (ds={disable_spec}): {st_final}"
            )
        finally:
            con.close()


def test_dict_fsst_s1_empty_slice_filter_neq_empty_parity(
    dict_fsst_s1_cms_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-2 regression: SUBSTRING(col, 500, 10) and TRIM(col) with WHERE col <> '' over
    DICT_FSST must preserve all non-empty rows whose transformed slice is empty ''
    (zero dropped rows) in both CMS-cached (HAVING COUNT(*) >= 4) and non-CMS paths,
    under both default and TENZZA_DISABLE_SPECIALIZATIONS=1."""
    ref_db, shell_db = dict_fsst_s1_cms_fixture
    queries = [
        (
            "substring_500_10_no_cms",
            "SELECT SUBSTRING(url, 500, 10) AS k, COUNT(*) AS c "
            "FROM s1_edge_urls WHERE url <> '' "
            "GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
            True,
        ),
        (
            "substring_500_10_cms_cache",
            "SELECT SUBSTRING(url, 500, 10) AS k, COUNT(*) AS c "
            "FROM s1_edge_urls WHERE url <> '' "
            "GROUP BY 1 HAVING COUNT(*) >= 4 ORDER BY 2 DESC LIMIT 10",
            True,
        ),
        (
            "trim_ws_no_cms",
            "SELECT TRIM(url) AS k, COUNT(*) AS c "
            "FROM s1_edge_urls WHERE url <> '' "
            "GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
            False,
        ),
        (
            "trim_ws_cms_cache",
            "SELECT TRIM(url) AS k, COUNT(*) AS c "
            "FROM s1_edge_urls WHERE url <> '' "
            "GROUP BY 1 HAVING COUNT(*) >= 4 ORDER BY 2 DESC LIMIT 10",
            False,
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
    finally:
        oracle.close()

    for name, rows in expected.items():
        empty_counts = [row[1] for row in rows if row[0] == ""]
        assert len(empty_counts) == 1 and empty_counts[0] > 0, (
            f"{name}: expected positive '' group in oracle rows, got {rows[:5]}"
        )
        counts = [row[1] for row in rows]
        assert len(counts) == len(set(counts)), (
            f"{name}: expected strictly distinct top-10 counts, got {counts}"
        )

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=2
        )
        try:
            gpu_runs = 0
            for name, sql, expect_s1 in queries:
                st0 = tenzza.status(con)
                got = con.execute(sql).fetchall()
                st1 = tenzza.status(con)
                if int(st1["native_query_executions"]) > int(st0["native_query_executions"]):
                    gpu_runs += 1
                if disable_spec == "0" and expect_s1:
                    assert st1.get("physical_variant") != "agg.a3_compressed_preagg", (
                        f"{name}: retired agg.a3_compressed_preagg must not run, got {st1}"
                    )
                _assert_rows_equal(got, expected[name], f"[ds={disable_spec}] {name}")
            assert gpu_runs == len(queries), (
                f"Expected native GPU execution for all empty-slice queries (ds={disable_spec}), "
                f"got {gpu_runs}/{len(queries)}"
            )
            st_final = tenzza.status(con)
            assert int(st_final.get("eviction_count", 0)) == 0, (
                f"Unexpected store evictions (ds={disable_spec}): {st_final}"
            )
        finally:
            con.close()


def test_mixed_chunked_agg_repeated_parity_ds0_ds1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N1 regression: repeated mixed chunked aggregate (>4M rows with IndexedStoreRef VARCHAR,
    COUNT(DISTINCT) / STDDEV_SAMP + decomposable VARCHAR MIN/MAX & SUM/AVG, WHERE bitmask,
    agg FILTER (WHERE ...), and LEFT JOIN NULL keys) must match DuckDB across 10x runs in
    both DS=0 and DS=1 with zero group count mismatches and zero CPU fallbacks.
    """
    ref_db = tmp_path / "mixed_chunked_ref.duckdb"
    shell_db = tmp_path / "mixed_chunked_shell.duckdb"

    ref = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        ref.execute(
            """
            CREATE TABLE dim_items AS
            SELECT
                i::INTEGER AS item_sk,
                ('item_' || lpad(CAST(i AS VARCHAR), 6, '0') || '_' || repeat('desc', 10))::VARCHAR AS item_desc,
                ('cat_' || CAST(i % 25 AS VARCHAR))::VARCHAR AS item_cat
            FROM range(0, 2000) t(i)
            """
        )
        ref.execute(
            """
            CREATE TABLE fact_sales AS
            SELECT
                (i % 2000)::INTEGER AS item_sk,
                (i % 40)::INTEGER AS store_sk,
                (i % 10000)::INTEGER AS cust_sk,
                ((i * 7) % 100)::INTEGER AS qty,
                (CAST((i * 13) % 500 AS DOUBLE) * 0.5)::DOUBLE AS price
            FROM range(0, 4200000) t(i)
            """
        )
        ref.execute("CHECKPOINT")
    finally:
        ref.close()

    _create_shell_db(shell_db, ref_db, ["dim_items", "fact_sales"])
    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE, cpu_threads=4)
    try:
        for tbl in ("dim_items", "fact_sales"):
            tz_p = shell_db.with_name(f"{shell_db.stem}.{tbl}.tzdb")
            writer.execute(
                f"COPY (SELECT * FROM {tbl}) TO '{tz_p}' (FORMAT tenzza, RG_SIZE 65536)"
            )
    finally:
        writer.close()

    queries = [
        (
            "mixed_cd_minv_sum",
            """
            SELECT f.store_sk, f.item_sk % 200 AS ik,
                   COUNT(DISTINCT f.cust_sk) AS cd_cust,
                   MIN(d.item_desc) AS min_d,
                   MAX(d.item_desc) AS max_d,
                   SUM(f.qty) AS sum_q,
                   AVG(f.price) AS avg_p,
                   COUNT(*) AS cnt
            FROM fact_sales f
            JOIN dim_items d ON f.item_sk = d.item_sk
            WHERE f.qty > 15
            GROUP BY f.store_sk, f.item_sk % 200
            ORDER BY cnt DESC, f.store_sk, ik
            LIMIT 25
            """,
        ),
        (
            "mixed_stddev_filter_leftjoin",
            """
            SELECT f.store_sk, d.item_cat,
                   COUNT(DISTINCT f.cust_sk) FILTER (WHERE f.qty > 50) AS cd_hi,
                   STDDEV_SAMP(f.price) AS sd_p,
                   MIN(d.item_desc) FILTER (WHERE f.qty <= 50) AS min_lo,
                   SUM(f.qty) AS sum_q
            FROM fact_sales f
            LEFT JOIN dim_items d ON f.item_sk = d.item_sk AND d.item_sk < 1800
            GROUP BY f.store_sk, d.item_cat
            ORDER BY sum_q DESC, f.store_sk, d.item_cat
            LIMIT 25
            """,
        ),
        (
            "mixed_empty_filtered",
            """
            SELECT f.store_sk,
                   COUNT(DISTINCT f.cust_sk) AS cd_cust,
                   MIN(d.item_desc) AS min_d,
                   SUM(f.qty) AS sum_q
            FROM fact_sales f
            JOIN dim_items d ON f.item_sk = d.item_sk
            WHERE f.qty > 999
            GROUP BY f.store_sk
            ORDER BY f.store_sk
            """,
        ),
    ]

    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    try:
        expected = {name: ref.execute(sql).fetchall() for name, sql in queries}
    finally:
        ref.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=4
        )
        try:
            for it in range(10):
                for name, sql in queries:
                    st0 = tenzza.status(con)
                    got = con.execute(sql).fetchall()
                    st1 = tenzza.status(con)
                    assert int(st1["native_query_executions"]) > int(st0["native_query_executions"]), (
                        f"Fallback on ds={disable_spec} it={it} {name}: {st1}"
                    )
                    _assert_rows_equal(got, expected[name], f"[ds={disable_spec} it={it}] {name}")
            st_final = tenzza.status(con)
            assert int(st_final.get("eviction_count", 0)) == 0, st_final
        finally:
            con.close()
