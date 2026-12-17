# SPDX-License-Identifier: Apache-2.0
"""Wave 2 end-to-end verification for Tenzza Native .tzdb GPU columnar storage,
GPU cascaded compression (LZ4_RAW / RANS_32 / LZ4_RANS / Sorted Front-Coding Dict),
runtime pre-warm, durable append, companion discovery, and CPU fallback rewrite.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.clickbench.verify_oracle import compare_query_results  # noqa: E402
import tqex  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    for dev in ("/dev/kfd", "/dev/nvidiactl"):
        if os.path.exists(dev):
            return "cuda:0"
    return None


DUCKDB_BUILD_THREADS = 4


def _build_synthetic_source_db(db_path: Path, n_rows: int = 260_000) -> None:
    """Create a diverse non-benchmark synthetic DuckDB reference table."""
    con = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE events (
                id BIGINT NOT NULL,
                tenant_id INTEGER NOT NULL,
                device_kind SMALLINT NOT NULL,
                flag TINYINT NOT NULL,
                ev_date DATE NOT NULL,
                ev_ts TIMESTAMP NOT NULL,
                metric DOUBLE NOT NULL,
                nullable_val INTEGER,
                const_str VARCHAR NOT NULL,
                category VARCHAR NOT NULL,
                endpoint VARCHAR NOT NULL,
                referrer VARCHAR NOT NULL,
                note VARCHAR
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO events
            SELECT
                i AS id,
                CAST((i // 1000) % 64 AS INTEGER) AS tenant_id,
                CAST(i % 12 AS SMALLINT) AS device_kind,
                CAST(CASE WHEN i % 17 = 0 THEN 1 ELSE 0 END AS TINYINT) AS flag,
                DATE '2024-01-01' + CAST((i // 8000) % 45 AS INTEGER) AS ev_date,
                TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i * 3) SECOND AS ev_ts,
                CAST((i % 997) * 0.25 AS DOUBLE) AS metric,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST(i % 5000 AS INTEGER) END AS nullable_val,
                'constant-label' AS const_str,
                CASE WHEN i % 5 = 0 THEN '' ELSE 'cat-' || CAST(i % 40 AS VARCHAR) END AS category,
                'https://svc' || CAST(i % 25 AS VARCHAR) || '.example.org/api/v' || CAST(i % 4 AS VARCHAR)
                    || '/item/' || CAST(i % 3000 AS VARCHAR)
                    || CASE WHEN i % 19 = 0 THEN '?q=needle&tag=alpha' ELSE '?q=other' END AS endpoint,
                CASE
                    WHEN i % 7 = 0 THEN ''
                    ELSE 'https://www.ref' || CAST(i % 18 AS VARCHAR) || '.net/path/' || CAST(i % 400 AS VARCHAR)
                END AS referrer,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 9 = 0 THEN ''
                    ELSE 'utf8-测试-' || CAST(i % 200 AS VARCHAR)
                END AS note
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _create_empty_shell_db(shell_db: Path, ref_db: Path) -> None:
    """Create a 0-row DuckDB catalog shell matching the reference table schema."""
    ref = duckdb.connect(
        str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)}
    )
    try:
        cols = ref.execute("DESCRIBE events").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)
    shell = duckdb.connect(str(shell_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        shell.execute(f"CREATE TABLE events ({col_defs})")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()


def test_warmup_runtime_zero_resident_bytes(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")
    db_path = tmp_path / "empty.db"
    probe = """
import json, sys, tqex
db_path, device = sys.argv[1], sys.argv[2]
con = tqex.connect(db_path, mode="auto", device=device)
try:
    warmed = con.execute("SELECT tqex_warmup_runtime()").fetchone()[0]
    cur = con.execute("SELECT * FROM tqex_storage_stats()")
    stats = dict(zip([d[0] for d in cur.description], cur.fetchone()))
    print(json.dumps({"warmed": warmed, "resident_bytes": stats["resident_bytes"], "rg_loaded": stats["rg_loaded"]}))
finally:
    con.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(db_path), device],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    res = json.loads(proc.stdout.strip())
    assert res["warmed"] is True
    assert res["resident_bytes"] == 0
    assert res["rg_loaded"] == 0


@pytest.mark.parametrize("outer_codec", ["auto", "zstd", "lz4_rans", "lz4", "rans", "none"])
def test_tzdb_codecs_write_scan_and_append(tmp_path: Path, outer_codec: str) -> None:
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    ref_db = tmp_path / "ref.db"
    _build_synthetic_source_db(ref_db, n_rows=280_000)
    tzdb_path = tmp_path / f"events_{outer_codec}.tzdb"

    con = tqex.connect(str(ref_db), mode="tqex-gpu", device=device)
    try:
        row = con.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'events', 'SELECT * FROM events', ?)",
            [str(tzdb_path), outer_codec],
        ).fetchone()
        assert row is not None
        rows_written, file_bytes, num_stripes, num_rgs, _elapsed = row
        assert rows_written == 280_000
        assert file_bytes > 4096
        assert num_stripes >= 1
        assert num_rgs >= 2

        info_rows = con.execute("SELECT * FROM tqex_tzdb_info(?)", [str(tzdb_path)]).fetchall()
        assert len(info_rows) == 13
        if outer_codec in ("auto", "zstd", "lz4_rans", "lz4"):
            # Compressed .tzdb should be substantially smaller than raw uncompressed bytes.
            tot_comp = sum(r[3] for r in info_rows)
            tot_uncomp = sum(r[4] for r in info_rows)
            assert tot_comp < tot_uncomp

        # Direct CPU scan via tqex_scan_tzdb matches reference table bit-exactly
        scan_agg = con.execute(
            """
            SELECT COUNT(*), SUM(id), SUM(tenant_id), COUNT(nullable_val),
                   MIN(ev_date), MAX(ev_date), COUNT(DISTINCT category),
                   SUM(CASE WHEN endpoint LIKE '%needle%' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN note IS NULL THEN 1 ELSE 0 END)
            FROM tqex_scan_tzdb(?)
            """,
            [str(tzdb_path)],
        ).fetchone()
        ref_agg = con.execute(
            """
            SELECT COUNT(*), SUM(id), SUM(tenant_id), COUNT(nullable_val),
                   MIN(ev_date), MAX(ev_date), COUNT(DISTINCT category),
                   SUM(CASE WHEN endpoint LIKE '%needle%' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN note IS NULL THEN 1 ELSE 0 END)
            FROM events
            """
        ).fetchone()
        assert scan_agg == ref_agg

        # Durable atomic append into non-empty .tzdb
        app_row = con.execute(
            "SELECT * FROM tqex_append_tzdb(?, 'SELECT * FROM events LIMIT 5000', ?)",
            [str(tzdb_path), outer_codec],
        ).fetchone()
        assert app_row[0] == 5000
        assert app_row[1] == 285_000
        cnt_after = con.execute("SELECT COUNT(*) FROM tqex_scan_tzdb(?)", [str(tzdb_path)]).fetchone()[0]
        assert cnt_after == 285_000
    finally:
        con.close()


def test_tzdb_companion_gpu_execution_and_cpu_fallback_oracle(tmp_path: Path) -> None:
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    ref_db = tmp_path / "ref.db"
    _build_synthetic_source_db(ref_db, n_rows=260_000)

    shell_db = tmp_path / "events.db"
    tzdb_path = tmp_path / "events.tzdb"
    _create_empty_shell_db(shell_db, ref_db)

    # Populate events.tzdb from ref.db
    writer = tqex.connect(str(ref_db), mode="auto", device=device)
    try:
        res = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'events', 'SELECT * FROM events', 'auto')",
            [str(tzdb_path)],
        ).fetchone()
        assert res[0] == 260_000
    finally:
        writer.close()

    # Verify shell_db stays tiny (< 512 KB) while events.tzdb holds the compressed data
    assert shell_db.stat().st_size < 512 * 1024
    assert tzdb_path.stat().st_size < ref_db.stat().st_size

    queries = [
        # Metadata-only COUNT(*) & MIN/MAX
        "SELECT COUNT(*) FROM events",
        "SELECT MIN(ev_date), MAX(ev_date) FROM events",
        # Fixed aggs & distinct
        "SELECT SUM(flag), COUNT(*), AVG(tenant_id) FROM events",
        "SELECT COUNT(DISTINCT id) FROM events",
        "SELECT tenant_id, COUNT(DISTINCT id) AS u FROM events GROUP BY tenant_id ORDER BY u DESC LIMIT 10",
        # String LIKE / contains
        "SELECT COUNT(*) FROM events WHERE endpoint LIKE '%needle%'",
        "SELECT category, MIN(endpoint), COUNT(*) AS c FROM events WHERE endpoint LIKE '%needle%' AND category <> '' GROUP BY category ORDER BY c DESC LIMIT 10",
        # Multi-key (int + string) COUNT(DISTINCT) — Q11 shape
        "SELECT device_kind, category, COUNT(DISTINCT id) AS u FROM events WHERE category <> '' GROUP BY device_kind, category ORDER BY u DESC LIMIT 10",
        # String COUNT(*) Top-N — Q33 shape
        "SELECT endpoint, COUNT(*) AS c FROM events GROUP BY endpoint ORDER BY c DESC LIMIT 10",
        # Composite int + string COUNT(*) — Q14 shape
        "SELECT device_kind, category, COUNT(*) AS c FROM events WHERE category <> '' GROUP BY device_kind, category ORDER BY c DESC LIMIT 10",
        # AVG(STRLEN) — Q27 shape
        "SELECT tenant_id, AVG(STRLEN(endpoint)) AS l, COUNT(*) AS c FROM events WHERE endpoint <> '' GROUP BY tenant_id ORDER BY c DESC LIMIT 10",
        # Host capture — Q28 shape
        "SELECT REGEXP_REPLACE(referrer, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS k, AVG(STRLEN(referrer)), COUNT(*) AS c, MIN(referrer) FROM events WHERE referrer <> '' GROUP BY k HAVING COUNT(*) > 100 ORDER BY c DESC LIMIT 10",
        # Affine grouped determinant ZoneMap validation — Q35 shape
        "SELECT tenant_id, tenant_id - 1, tenant_id - 2, COUNT(*) AS c FROM events GROUP BY tenant_id, tenant_id - 1, tenant_id - 2 ORDER BY c DESC LIMIT 10",
        # Sparse RG ZoneMap pruning — Q36..Q42 shape
        "SELECT endpoint, COUNT(*) AS pv FROM events WHERE tenant_id = 7 AND ev_date >= DATE '2024-01-10' AND ev_date <= DATE '2024-01-25' GROUP BY endpoint ORDER BY pv DESC LIMIT 10",
        # Late-materialized SELECT * Top-N — Q23 shape
        "SELECT * FROM events WHERE endpoint LIKE '%needle%' ORDER BY ev_ts LIMIT 10",
        # Nullable UTF-8 string check
        "SELECT COUNT(*), COUNT(note), COUNT(DISTINCT note) FROM events WHERE note IS NOT NULL",
        # Window function forcing CPU fallback rewrite to tqex_scan_tzdb
        "SELECT id, tenant_id, ROW_NUMBER() OVER (PARTITION BY tenant_id ORDER BY id DESC) AS rn FROM events WHERE tenant_id = 3 ORDER BY rn LIMIT 15",
    ]

    ref_con = duckdb.connect(
        str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)}
    )
    try:
        expected_map = {sql: ref_con.execute(sql).fetchall() for sql in queries}
    finally:
        ref_con.close()

    gpu_con = tqex.connect(str(shell_db), mode="tqex-gpu", device=device, read_only=True)
    cpu_con = tqex.connect(str(shell_db), mode="auto", device="cpu", read_only=True)
    try:
        for sql in queries:
            expected = expected_map[sql]
            # 1) GPU / hybrid execution over companion .tzdb
            actual_gpu = gpu_con.execute(sql).fetchall()
            ok, reason = compare_query_results(actual_gpu, expected, sql, db_path=str(ref_db))
            assert ok, f"GPU .tzdb oracle mismatch on `{sql}`: {reason}"
            # 2) Forced CPU fallback mode over companion .tzdb (exercises RewriteRemainingTzdbScans)
            actual_cpu = cpu_con.execute(sql).fetchall()
            ok_cpu, reason_cpu = compare_query_results(actual_cpu, expected, sql, db_path=str(ref_db))
            assert ok_cpu, f"CPU fallback .tzdb oracle mismatch on `{sql}`: {reason_cpu}"
        # Prove companion .tzdb queries genuinely executed on GPU (not silent CPU fallback)
        hcols = [d[0] for d in gpu_con.execute("SELECT * FROM tqex_hook_status()").description]
        hrow = dict(zip(hcols, gpu_con.execute("SELECT * FROM tqex_hook_status()").fetchone()))
        scols = [d[0] for d in gpu_con.execute("SELECT * FROM tqex_storage_stats()").description]
        srow = dict(zip(scols, gpu_con.execute("SELECT * FROM tqex_storage_stats()").fetchone()))
        assert hrow["physical_handoffs"] >= 10, f"Expected GPU handoffs on companion .tzdb, got {hrow['physical_handoffs']}"
        assert srow["resident_bytes"] > 0, f"Expected resident GPU VRAM bytes on companion .tzdb, got {srow}"
    finally:
        gpu_con.close()
        cpu_con.close()
@pytest.mark.parametrize("outer_codec", ["zstd", "lz4"])
def test_tzdb_wave2_general_codecs_and_streaming_parity(tmp_path: Path, outer_codec: str) -> None:
    """Verify Wave 2 general codecs (BYTE_SPLIT FOR/ZigZag-Delta, DICT_BYTE_SPLIT 1B/2B,
    VARCHAR_DICT_SUBSTREAM 1B/2B, 64 KiB Zstd/LZ4) + double-buffered streaming pinned-ring upload
    and sparse RG reads match live DuckDB bit-exactly on GPU and CPU."""
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    ref_db = tmp_path / f"wave2_ref_{outer_codec}.db"
    shell_db = tmp_path / f"wave2_shell_{outer_codec}.db"
    tzdb_path = tmp_path / f"wave2_shell_{outer_codec}.tzdb"

    n_rows = 260_000
    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE w2 (
                ts_delta BIGINT NOT NULL,
                wide_for BIGINT NOT NULL,
                dict_1b BIGINT NOT NULL,
                dict_2b BIGINT NOT NULL,
                small_rle INTEGER NOT NULL,
                const_i64 BIGINT NOT NULL,
                all_null_i32 INTEGER,
                nullable_bs BIGINT,
                dbl_val DOUBLE NOT NULL,
                str_dict_1b VARCHAR,
                str_dict_2b VARCHAR,
                str_all_null VARCHAR,
                str_high_card VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO w2
            SELECT
                1700000000000 + i * 100 + CAST((i % 7) - 3 AS BIGINT) AS ts_delta,
                1000000000 + CAST((i * 2654435761) % 500000 AS BIGINT) AS wide_for,
                100000000000 + CAST((i * 37) % 120 AS BIGINT) * 1000003 AS dict_1b,
                200000000000 + CAST((i * 97) % 2500 AS BIGINT) * 1000033 AS dict_2b,
                CAST(i // 500 AS INTEGER) AS small_rle,
                424242424242::BIGINT AS const_i64,
                CAST(NULL AS INTEGER) AS all_null_i32,
                CASE WHEN i % 11 = 0 THEN NULL ELSE 50000000 + CAST((i * 7919) % 200000 AS BIGINT) END AS nullable_bs,
                CAST((i % 997) * 0.125 - 10.5 AS DOUBLE) AS dbl_val,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 13 = 0 THEN ''
                    ELSE 'alpha-β-' || CAST(i % 50 AS VARCHAR)
                END AS str_dict_1b,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN ''
                    ELSE 'https://cdn' || CAST(i % 30 AS VARCHAR) || '.example.org/p/' || CAST(i % 3500 AS VARCHAR)
                         || CASE WHEN i % 29 = 0 THEN '?hit=yes' ELSE '' END
                END AS str_dict_2b,
                CAST(NULL AS VARCHAR) AS str_all_null,
                'uniq-' || CAST(i AS VARCHAR) || '-tail' AS str_high_card
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE w2").fetchall()
    finally:
        con.close()

    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)
    sh = duckdb.connect(str(shell_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        sh.execute(f"CREATE TABLE w2 ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    writer = tqex.connect(str(ref_db), mode="auto", device=device)
    try:
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'w2', 'SELECT * FROM w2', ?)",
            [str(tzdb_path), outer_codec],
        ).fetchone()
        assert wrow[0] == n_rows
        info = {r[0]: (r[5], r[6]) for r in writer.execute("SELECT * FROM tqex_tzdb_info(?)", [str(tzdb_path)]).fetchall()}
        assert "BYTE_SPLIT" in info["ts_delta"][0]
        assert "BYTE_SPLIT" in info["wide_for"][0]
        assert "DICT_BYTE_SPLIT" in info["dict_1b"][0]
        assert "DICT_BYTE_SPLIT" in info["dict_2b"][0]
        assert "RLE" in info["small_rle"][0]
        assert "CONSTANT" in info["const_i64"][0]
        assert "BYTE_SPLIT" in info["dbl_val"][0]
        assert "VARCHAR_DICT_SUBSTREAM" in info["str_dict_1b"][0]
        assert "VARCHAR_DICT_SUBSTREAM" in info["str_dict_2b"][0]
        assert "VARCHAR_RAW" in info["str_high_card"][0]
        expected_outer = "ZSTD" if outer_codec == "zstd" else "LZ4_RAW"
        assert expected_outer in info["str_dict_2b"][1]
    finally:
        writer.close()

    queries = [
        "SELECT COUNT(*), SUM(ts_delta), MIN(ts_delta), MAX(ts_delta), SUM(wide_for), SUM(const_i64) FROM w2",
        "SELECT COUNT(all_null_i32), COUNT(nullable_bs), SUM(nullable_bs), AVG(dbl_val) FROM w2",
        "SELECT dict_1b, COUNT(*) AS c, SUM(wide_for) FROM w2 GROUP BY dict_1b ORDER BY c DESC, dict_1b LIMIT 10",
        "SELECT dict_2b, COUNT(DISTINCT ts_delta) AS u FROM w2 GROUP BY dict_2b ORDER BY u DESC, dict_2b LIMIT 10",
        "SELECT str_dict_1b, COUNT(*) AS c FROM w2 GROUP BY str_dict_1b ORDER BY c DESC, str_dict_1b LIMIT 15",
        "SELECT str_dict_2b, COUNT(*) AS c FROM w2 WHERE str_dict_2b LIKE '%hit=yes%' GROUP BY str_dict_2b ORDER BY c DESC, str_dict_2b LIMIT 10",
        "SELECT COUNT(*), COUNT(str_dict_1b), COUNT(str_all_null), SUM(CASE WHEN str_dict_1b = '' THEN 1 ELSE 0 END) FROM w2",
        r"SELECT REGEXP_REPLACE(str_dict_2b, '^https?://(?:www\.)?([^/]+)/.*$', '\1') AS h, COUNT(*) AS c, AVG(STRLEN(str_dict_2b)) FROM w2 WHERE str_dict_2b IS NOT NULL AND str_dict_2b <> '' GROUP BY h ORDER BY c DESC LIMIT 10",
        "SELECT COUNT(DISTINCT str_high_card), MIN(str_high_card), MAX(str_high_card) FROM w2 WHERE small_rle = 120",
        "SELECT small_rle, str_dict_1b, COUNT(*) AS c FROM w2 WHERE small_rle BETWEEN 100 AND 105 GROUP BY small_rle, str_dict_1b ORDER BY c DESC LIMIT 10",
        "SELECT ts_delta, dict_1b, str_dict_1b, str_high_card FROM w2 WHERE str_dict_2b LIKE '%hit=yes%' ORDER BY ts_delta LIMIT 10",
    ]

    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        expected_map = {sql: ref_con.execute(sql).fetchall() for sql in queries}
    finally:
        ref_con.close()

    gpu_con = tqex.connect(str(shell_db), mode="tqex-gpu", device=device, read_only=True)
    cpu_con = tqex.connect(str(shell_db), mode="auto", device="cpu", read_only=True)
    try:
        for sql in queries:
            exp = expected_map[sql]
            got_gpu = gpu_con.execute(sql).fetchall()
            ok, reason = compare_query_results(got_gpu, exp, sql, db_path=str(ref_db))
            assert ok, f"[{outer_codec}] GPU .tzdb mismatch on `{sql}`: {reason}"
            got_cpu = cpu_con.execute(sql).fetchall()
            ok_c, reason_c = compare_query_results(got_cpu, exp, sql, db_path=str(ref_db))
            assert ok_c, f"[{outer_codec}] CPU .tzdb mismatch on `{sql}`: {reason_c}"
        hcols = [d[0] for d in gpu_con.execute("SELECT * FROM tqex_hook_status()").description]
        hrow = dict(zip(hcols, gpu_con.execute("SELECT * FROM tqex_hook_status()").fetchone()))
        scols = [d[0] for d in gpu_con.execute("SELECT * FROM tqex_storage_stats()").description]
        srow = dict(zip(scols, gpu_con.execute("SELECT * FROM tqex_storage_stats()").fetchone()))
        assert hrow["physical_handoffs"] >= 8, f"[{outer_codec}] Expected GPU handoffs, got {hrow['physical_handoffs']}"
        assert srow["resident_bytes"] > 0, f"[{outer_codec}] Expected GPU VRAM bytes, got {srow}"
    finally:
        gpu_con.close()
        cpu_con.close()
def test_tzdb_concurrent_pair_heavy_and_filtered_topn(tmp_path: Path) -> None:
    """Regression test: 8-way concurrent sparse-nonempty PairHeavyAgg + FilteredTopN on .tzdb."""
    from concurrent.futures import ThreadPoolExecutor

    device = _detect_gpu_device()
    if not device:
        pytest.skip("GPU device required")

    ref_db = tmp_path / "conc_ref.db"
    shell_db = tmp_path / "conc.db"
    tzdb_path = tmp_path / "conc.tzdb"
    n_rows = 250_000

    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE c_hits (
                ts BIGINT NOT NULL,
                k0 INTEGER NOT NULL,
                k1 INTEGER NOT NULL,
                m_sum SMALLINT NOT NULL,
                m_avg INTEGER NOT NULL,
                phrase VARCHAR NOT NULL,
                url VARCHAR NOT NULL
            )
            """
        )
        # Sparse non-empty phrase (~5% non-empty with empty 256-row blocks) stresses tile_tot==0
        # wave barrier synchronization in PairVNativeCompactNonEmptyKernel and FlexTopN sub-tiles.
        con.execute(
            f"""
            INSERT INTO c_hits
            SELECT
                1700000000 + CAST(((i * 997) % 50000) AS BIGINT) AS ts,
                CAST(i % 23 AS INTEGER) AS k0,
                CAST((i * 17) % 1000 AS INTEGER) AS k1,
                CAST(i % 3 AS SMALLINT) AS m_sum,
                CAST(800 + (i % 600) AS INTEGER) AS m_avg,
                CASE WHEN (i % 1024) < 48 THEN 'term-' || CAST(i % 64 AS VARCHAR) ELSE '' END AS phrase,
                CASE
                    WHEN i % 41 = 0 THEN 'https://search.example.org/q?x=needle&id=' || CAST(i % 2000 AS VARCHAR)
                    ELSE 'https://cdn.example.org/p/' || CAST(i % 4000 AS VARCHAR)
                END AS url
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE c_hits").fetchall()
    finally:
        con.close()

    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)
    sh = duckdb.connect(str(shell_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        sh.execute(f"CREATE TABLE c_hits ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    writer = tqex.connect(str(ref_db), mode="auto", device=device)
    try:
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'c_hits', 'SELECT * FROM c_hits', 'zstd')",
            [str(tzdb_path)],
        ).fetchone()
        assert wrow[0] == n_rows
    finally:
        writer.close()

    queries = [
        "SELECT k0, k1, COUNT(*) AS c, SUM(m_sum), AVG(m_avg) FROM c_hits WHERE phrase <> '' GROUP BY k0, k1 ORDER BY c DESC LIMIT 10",
        "SELECT ts, k0, k1, url FROM c_hits WHERE url LIKE '%needle%' ORDER BY ts LIMIT 10",
        "SELECT phrase FROM c_hits WHERE phrase <> '' ORDER BY ts, phrase LIMIT 10",
    ]
    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        expected = {sql: ref_con.execute(sql).fetchall() for sql in queries}
    finally:
        ref_con.close()

    # Warm all columns as full-resident first so concurrent queries hit both PairHeavyAgg and
    # RunFilteredTopNFixedPrimaryFlex concurrently across multiple streams.
    warm_con = tqex.connect(str(shell_db), mode="tqex-gpu", device=device, read_only=True)
    try:
        warm_con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT url), COUNT(DISTINCT phrase), SUM(ts) FROM c_hits"
        ).fetchall()
        for sql in queries:
            got = warm_con.execute(sql).fetchall()
            ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
            assert ok, f"Warmup mismatch on `{sql}`: {reason}"

        # Also verify an unconfigured child cursor (CPU fallback via tqex_scan_tzdb) does not
        # inherit 0-row shell statistics into DuckDB's CompressedMaterialization optimizer.
        cpu_cursor = warm_con.cursor()
        try:
            for sql in queries:
                got = cpu_cursor.execute(sql).fetchall()
                ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
                assert ok, f"CPU-fallback cursor mismatch on `{sql}`: {reason}"
        finally:
            cpu_cursor.close()

        def _worker(tid: int) -> int:
            local_con = warm_con.cursor()
            try:
                local_con.execute("SET tqex_execution_mode='tqex-gpu'")
                local_con.execute(f"SET tqex_device='{device}'")
                local_con.execute("SET tqex_required=true")
                for it in range(12):
                    sql = queries[(tid + it) % len(queries)]
                    got = local_con.execute(sql).fetchall()
                    ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
                    assert ok, f"Concurrent worker {tid} iter {it} mismatch on `{sql}`: {reason}"
                return 12
            finally:
                local_con.close()

        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = list(pool.map(_worker, range(8)))
        assert sum(counts) == 96
    finally:
        warm_con.close()


def test_tzdb_v2_rg_agg_stats_pushdown_and_preopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify .tzdb v2 metadata pre-open, default OFF TzdbRgAggStats compliance (block sums &
    per-value counts disabled by default; SUM/AVG genuinely scans column data while standard
    ZoneMap COUNT(*)/MIN/MAX remains enabled), and explicit AGG_STATS true / env opt-in."""
    device = _detect_gpu_device()
    if not device:
        pytest.skip("GPU device required")

    monkeypatch.delenv("TQEX_TZDB_EMIT_AGG_STATS", raising=False)

    ref_db = tmp_path / "agg_ref.db"
    n_rows = 280_000

    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE agg_t (
                adv SMALLINT NOT NULL,
                width SMALLINT NOT NULL,
                uid BIGINT NOT NULL,
                signed_v INTEGER NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO agg_t
            SELECT
                CAST(CASE WHEN i % 7 = 0 THEN (i % 50) + 1 ELSE 0 END AS SMALLINT) AS adv,
                CAST(800 + (i % 1200) AS SMALLINT) AS width,
                CAST(1000000000000000 + (i * 1234567) % 900000000000 AS BIGINT) AS uid,
                CAST((i % 2001) - 1000 AS INTEGER) AS signed_v
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE agg_t").fetchall()
    finally:
        con.close()

    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)

    def _make_shell(stem: str) -> tuple[Path, Path]:
        sdb = tmp_path / f"{stem}.db"
        tpath = tmp_path / f"{stem}.tzdb"
        sh = duckdb.connect(str(sdb), config={"threads": str(DUCKDB_BUILD_THREADS)})
        try:
            sh.execute(f"CREATE TABLE agg_t ({col_defs})")
            sh.execute("CHECKPOINT")
        finally:
            sh.close()
        return sdb, tpath

    def _substream_row(conn: duckdb.DuckDBPyConnection, path: Path, col: str) -> dict:
        cur = conn.execute("SELECT * FROM tqex_tzdb_substream_stats(?, ?)", [str(path), col])
        return dict(zip([d[0] for d in cur.description], cur.fetchone()))

    queries = [
        "SELECT COUNT(*) FROM agg_t WHERE adv <> 0",
        "SELECT COUNT(*) FROM agg_t WHERE adv = 0",
        "SELECT SUM(adv), COUNT(*), AVG(width) FROM agg_t",
        "SELECT AVG(uid) FROM agg_t",
        "SELECT SUM(signed_v), AVG(signed_v), COUNT(signed_v) FROM agg_t",
        "SELECT SUM(width), SUM(width + 1), SUM(width + 2), SUM(width + 10) FROM agg_t",
    ]
    zonemap_queries = [
        "SELECT COUNT(*) FROM agg_t",
        "SELECT MIN(width), MAX(width) FROM agg_t",
    ]
    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        expected = {sql: ref_con.execute(sql).fetchall() for sql in queries + zonemap_queries}
    finally:
        ref_con.close()

    # (a) Default .tzdb write MUST have has_agg_stats == False (PR #4148 compliance).
    default_shell, default_tzdb = _make_shell("agg_default")
    optin_shell, optin_tzdb = _make_shell("agg_optin")
    env_tzdb = tmp_path / "agg_env.tzdb"
    env_override_off_tzdb = tmp_path / "agg_env_off.tzdb"

    writer = tqex.connect(str(ref_db), mode="auto", device=device)
    try:
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'agg_t', 'SELECT * FROM agg_t', 'zstd')",
            [str(default_tzdb)],
        ).fetchone()
        assert wrow[0] == n_rows
        st_default = _substream_row(writer, default_tzdb, "adv")
        assert st_default["has_agg_stats"] is False, f"Default write must disable agg_stats: {st_default}"

        # (b) Explicit COPY ... (FORMAT TENZZA, AGG_STATS true, RG_SIZE 65536) opt-in.
        writer.execute(
            f"COPY (SELECT * FROM agg_t) TO '{optin_tzdb}' "
            "(FORMAT TENZZA, CODEC 'zstd', RG_SIZE 65536, AGG_STATS true)"
        )
        st_optin = _substream_row(writer, optin_tzdb, "adv")
        assert st_optin["has_agg_stats"] is True, f"AGG_STATS true must emit agg_stats: {st_optin}"

        # (c) Env TQEX_TZDB_EMIT_AGG_STATS=1 opt-in + explicit AGG_STATS false override.
        monkeypatch.setenv("TQEX_TZDB_EMIT_AGG_STATS", "1")
        writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'agg_t', 'SELECT * FROM agg_t', 'zstd')",
            [str(env_tzdb)],
        )
        assert _substream_row(writer, env_tzdb, "adv")["has_agg_stats"] is True
        writer.execute(
            f"COPY (SELECT * FROM agg_t) TO '{env_override_off_tzdb}' "
            "(FORMAT TENZZA, CODEC 'zstd', AGG_STATS false)"
        )
        assert _substream_row(writer, env_override_off_tzdb, "adv")["has_agg_stats"] is False
        monkeypatch.delenv("TQEX_TZDB_EMIT_AGG_STATS", raising=False)
    finally:
        writer.close()

    # Verify (a): default file scans column data genuinely for SUM/AVG/boundary-COUNT,
    # while standard ZoneMap COUNT(*) / MIN / MAX stays metadata-only (0 RGs loaded).
    gpu_def = tqex.connect(str(default_shell), mode="tqex-gpu", device=device, read_only=True)
    try:
        gpu_def.execute("SELECT tqex_warmup_runtime()").fetchall()
        scols = [d[0] for d in gpu_def.execute("SELECT * FROM tqex_storage_stats()").description]
        s0 = dict(zip(scols, gpu_def.execute("SELECT * FROM tqex_storage_stats()").fetchone()))
        assert s0["rg_loaded"] == 0, f"Pre-open should load 0 RGs, got {s0}"

        for sql in zonemap_queries:
            got = gpu_def.execute(sql).fetchall()
            ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
            assert ok, f"Standard ZoneMap mismatch on `{sql}`: {reason}"
            srow = dict(zip(scols, gpu_def.execute("SELECT * FROM tqex_storage_stats()").fetchone()))
            assert srow["rg_loaded"] == 0, f"Expected ZoneMap 0 RG loaded on `{sql}`, got {srow}"

        # First query touching each column must genuinely scan column data (rg_loaded > 0).
        first_scan_queries = [
            "SELECT COUNT(*) FROM agg_t WHERE adv <> 0",
            "SELECT AVG(uid) FROM agg_t",
            "SELECT SUM(signed_v), AVG(signed_v), COUNT(signed_v) FROM agg_t",
            "SELECT SUM(width), SUM(width + 1), SUM(width + 2), SUM(width + 10) FROM agg_t",
        ]
        for sql in first_scan_queries:
            got = gpu_def.execute(sql).fetchall()
            ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
            assert ok, f"Default .tzdb scan mismatch on `{sql}`: {reason}"
            srow = dict(zip(scols, gpu_def.execute("SELECT * FROM tqex_storage_stats()").fetchone()))
            assert (
                srow["rg_loaded"] > 0 or srow["compressed_segs_loaded"] > 0
            ), f"Default .tzdb (agg_stats=off) must genuinely scan data on `{sql}`, got {srow}"

        for sql in queries:
            got = gpu_def.execute(sql).fetchall()
            ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
            assert ok, f"Default .tzdb mismatch on `{sql}`: {reason}"
    finally:
        gpu_def.close()

    # Verify (b): explicit AGG_STATS true opt-in emits and uses TzdbRgAggStats cleanly
    # for filtered COUNT(*) metadata pushdown (0 RGs loaded, all RGs pruned), while general
    # SUM/AVG/arithmetic-CSE aggregates execute natively on GPU over compressed .tzdb columns.
    metadata_count_queries = {
        "SELECT COUNT(*) FROM agg_t WHERE adv <> 0",
        "SELECT COUNT(*) FROM agg_t WHERE adv = 0",
    }
    gpu_opt = tqex.connect(str(optin_shell), mode="tqex-gpu", device=device, read_only=True)
    try:
        gpu_opt.execute("SELECT tqex_warmup_runtime()").fetchall()
        scols = [d[0] for d in gpu_opt.execute("SELECT * FROM tqex_storage_stats()").description]
        s0 = dict(zip(scols, gpu_opt.execute("SELECT * FROM tqex_storage_stats()").fetchone()))
        assert s0["rg_loaded"] == 0, f"Pre-open should load 0 RGs, got {s0}"

        for sql in queries:
            got = gpu_opt.execute(sql).fetchall()
            ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
            assert ok, f"Opt-in RG agg stats pushdown mismatch on `{sql}`: {reason}"
            st = gpu_opt.status()
            assert st["selected_engine"] == "tqex", f"Expected GPU execution on `{sql}`, got {st}"
            assert st["kernel_tier"] == "fused", f"Expected fused GPU execution on `{sql}`, got {st}"
            assert st["cpu_fallback_executions"] == 0, f"Unexpected CPU fallback on `{sql}`, got {st}"
            srow = dict(zip(scols, gpu_opt.execute("SELECT * FROM tqex_storage_stats()").fetchone()))
            assert srow["rg_scan_fallback_count"] == 0, f"Unexpected scan fallback on `{sql}`, got {srow}"
            if sql in metadata_count_queries:
                assert srow["rg_loaded"] == 0, f"Expected metadata-only 0 RG loaded on `{sql}`, got {srow}"
                assert srow["rg_pruned"] >= 2, f"Expected all RGs pruned via metadata on `{sql}`, got {srow}"
            else:
                assert srow["storage_backend"] == "tzdb", f"Expected tzdb backend on `{sql}`, got {srow}"
    finally:
        gpu_opt.close()


def test_tzdb_v2_gcd_scaled_fc_dict_and_ref_delta_codecs(tmp_path: Path) -> None:
    """Verify GCD-scaled BYTE_SPLIT, Front-Coded VARCHAR dicts, and depth-1 cross-column ref codecs."""
    device = _detect_gpu_device()
    if not device:
        pytest.skip("GPU device required")

    ref_db = tmp_path / "v2_ref.db"
    shell_db = tmp_path / "v2.db"
    tzdb_path = tmp_path / "v2.tzdb"
    n_rows = 260_000

    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE v2_t (
                ts_base TIMESTAMP NOT NULL,
                ts_local TIMESTAMP NOT NULL,
                ts_client TIMESTAMP NOT NULL,
                ip_base INTEGER NOT NULL,
                ip_remote INTEGER NOT NULL,
                url_base VARCHAR NOT NULL,
                url_orig VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO v2_t
            SELECT
                TIMESTAMP '2026-01-01 00:00:00' + to_seconds(CAST((i * 7) % 1000000 AS BIGINT)) AS ts_base,
                TIMESTAMP '2026-01-01 04:00:00' + to_seconds(CAST((i * 7) % 1000000 AS BIGINT)) AS ts_local,
                TIMESTAMP '2026-01-01 00:00:00' + to_seconds(CAST(((i * 7) % 1000000) + ((i % 11) - 5) AS BIGINT)) AS ts_client,
                CAST(10000000 + (i * 31) % 500000 AS INTEGER) AS ip_base,
                CASE WHEN i % 10 < 8 THEN CAST(10000000 + (i * 31) % 500000 AS INTEGER)
                     ELSE CAST(20000000 + (i % 5000) AS INTEGER) END AS ip_remote,
                'https://analytics.example.org/v2/catalog/item/page/' || CAST((i * 13) % 6000 AS VARCHAR) || '/detail' AS url_base,
                CASE
                    WHEN i % 10 < 6 THEN 'https://analytics.example.org/v2/catalog/item/page/' || CAST((i * 13) % 6000 AS VARCHAR) || '/detail'
                    WHEN i % 10 < 9 THEN ''
                    ELSE 'https://redirect.example.net/alt/' || CAST(i % 400 AS VARCHAR)
                END AS url_orig
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE v2_t").fetchall()
    finally:
        con.close()

    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)
    sh = duckdb.connect(str(shell_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        sh.execute(f"CREATE TABLE v2_t ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    writer = tqex.connect(str(ref_db), mode="auto", device=device)
    try:
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'v2_t', 'SELECT * FROM v2_t', 'zstd')",
            [str(tzdb_path)],
        ).fetchone()
        assert wrow[0] == n_rows
        info_rows = writer.execute(
            "SELECT column_name, inner_codecs FROM tqex_tzdb_info(?)",
            [str(tzdb_path)],
        ).fetchall()
        codecs_by_col = {cname: str(icodecs) for cname, icodecs in info_rows}
        assert "FIXED_REF_DELTA" in codecs_by_col.get("ts_local", ""), f"Expected FIXED_REF_DELTA on ts_local: {codecs_by_col}"
        assert "FIXED_REF_DELTA" in codecs_by_col.get("ip_remote", ""), f"Expected FIXED_REF_DELTA on ip_remote: {codecs_by_col}"
        assert "VARCHAR_REF_MASK" in codecs_by_col.get("url_orig", ""), f"Expected VARCHAR_REF_MASK on url_orig: {codecs_by_col}"
    finally:
        writer.close()

    queries = [
        "SELECT MIN(ts_base), MAX(ts_base), MIN(ts_local), MAX(ts_local) FROM v2_t",
        "SELECT COUNT(*), SUM(ip_remote), AVG(ip_remote) FROM v2_t",
        "SELECT COUNT(DISTINCT ts_client), COUNT(DISTINCT ip_remote) FROM v2_t",
        "SELECT COUNT(*) FROM v2_t WHERE url_orig LIKE '%redirect.example.net%'",
        "SELECT url_orig, COUNT(*) AS c FROM v2_t WHERE url_orig <> '' GROUP BY url_orig ORDER BY c DESC, url_orig LIMIT 10",
        "SELECT ts_base, ts_local, ts_client, ip_remote, url_base, url_orig FROM v2_t WHERE ip_remote = 20000042 ORDER BY ts_base LIMIT 15",
        "SELECT ts_local, url_orig FROM v2_t WHERE url_base LIKE '%/42/detail' ORDER BY ts_local LIMIT 15",
    ]
    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        expected = {sql: ref_con.execute(sql).fetchall() for sql in queries}
    finally:
        ref_con.close()

    gpu_con = tqex.connect(str(shell_db), mode="tqex-gpu", device=device, read_only=True)
    cpu_con = tqex.connect(str(shell_db), mode="auto", device="cpu", read_only=True)
    try:
        for sql in queries:
            exp = expected[sql]
            got_gpu = gpu_con.execute(sql).fetchall()
            ok, reason = compare_query_results(got_gpu, exp, sql, db_path=str(ref_db))
            assert ok, f"GPU v2 codec mismatch on `{sql}`: {reason}"
            got_cpu = cpu_con.execute(sql).fetchall()
            ok_c, reason_c = compare_query_results(got_cpu, exp, sql, db_path=str(ref_db))
            assert ok_c, f"CPU v2 codec mismatch on `{sql}`: {reason_c}"
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("outer_codec", ["zstd", "lz4", "none"])
def test_tzdb_varchar_substreams_rle_unique_and_wide_for_bp(
    tmp_path: Path, outer_codec: str
) -> None:
    """Verify VARCHAR substream-only dictionary & length readers (skipping dict_bytes / codes),
    all-ASCII ZoneMap flag, RLE unique-values extractor (incl. >65535-row RLE runs), and
    exact-width 60-bit FOR_BP on incompressible 64-bit integers."""
    device = _detect_gpu_device()
    if not device:
        pytest.skip("GPU device required")

    ref_db = tmp_path / f"sub_ref_{outer_codec}.db"
    shell_db = tmp_path / f"sub_shell_{outer_codec}.db"
    tzdb_path = tmp_path / f"sub_shell_{outer_codec}.tzdb"
    n_rows = 300_000

    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE sub_t (
                rle_long_runs INTEGER NOT NULL,
                rle_small INTEGER NOT NULL,
                wide_rand_60b BIGINT NOT NULL,
                nullable_int INTEGER,
                url_wide VARCHAR NOT NULL,
                note_utf8 VARCHAR,
                const_ascii VARCHAR NOT NULL,
                all_null_str VARCHAR,
                raw_unique_str VARCHAR NOT NULL
            )
            """
        )
        # url_wide uses ~2000 long (~220B) distinct ASCII URLs so dict_bytes >> codes on disk.
        # wide_rand_60b uses hash-mixed 60-bit values (incompressible -> 60-bit FOR_BP).
        # rle_long_runs has runs of 90,000 rows (> 65535) to verify 262K-RG GPU RLE splitting.
        con.execute(
            f"""
            INSERT INTO sub_t
            SELECT
                CAST(i // 90000 AS INTEGER) AS rle_long_runs,
                CAST((i // 400) % 250 AS INTEGER) AS rle_small,
                CAST(
                    (hash(i * 1315423911 + 17) & 1152921504606846975::UBIGINT)
                    AS BIGINT
                ) AS wide_rand_60b,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST((i * 7919) % 40000 AS INTEGER) END AS nullable_int,
                CASE
                    WHEN i % 19 = 0 THEN ''
                    ELSE 'https://cdn-' || CAST((i * 17) % 120 AS VARCHAR)
                         || '.storage.example.org/assets/'
                         || md5('a-' || CAST((i * 31) % 4000 AS VARCHAR))
                         || md5('b-' || CAST((i * 31) % 4000 AS VARCHAR))
                         || md5('c-' || CAST((i * 31) % 4000 AS VARCHAR))
                         || md5('d-' || CAST((i * 31) % 4000 AS VARCHAR))
                END AS url_wide,
                CASE
                    WHEN i % 11 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN ''
                    ELSE 'utf8-测试-' || CAST(i % 150 AS VARCHAR)
                END AS note_utf8,
                'constant-ascii-value' AS const_ascii,
                CAST(NULL AS VARCHAR) AS all_null_str,
                'unique-row-' || CAST(i AS VARCHAR) || '-payload-' || CAST(i * 7 AS VARCHAR) AS raw_unique_str
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE sub_t").fetchall()
        oracle = {}
        for col in ("url_wide", "note_utf8", "const_ascii", "all_null_str"):
            oracle[col] = con.execute(
                f"""
                SELECT COUNT(DISTINCT {col}),
                       COUNT({col}),
                       COALESCE(SUM(OCTET_LENGTH(ENCODE({col}))), 0),
                       SUM(CASE WHEN {col} IS NOT NULL AND {col} <> '' THEN 1 ELSE 0 END)
                FROM sub_t
                """
            ).fetchone()
        for col in ("rle_long_runs", "rle_small", "wide_rand_60b", "nullable_int"):
            oracle[col] = con.execute(f"SELECT COUNT(DISTINCT {col}) FROM sub_t").fetchone()[0]
    finally:
        con.close()

    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)
    sh = duckdb.connect(str(shell_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        sh.execute(f"CREATE TABLE sub_t ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    writer = tqex.connect(str(ref_db), mode="auto", device=device)
    try:
        # Use single-RG + multi-RG (RG_SIZE 262144 default -> 2 RGs for 300K rows).
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'sub_t', 'SELECT * FROM sub_t', ?)",
            [str(tzdb_path), outer_codec],
        ).fetchone()
        assert wrow[0] == n_rows

        info_rows = writer.execute("SELECT * FROM tqex_tzdb_info(?)", [str(tzdb_path)]).fetchall()
        info_by_col = {r[0]: r for r in info_rows}
        assert "RLE" in info_by_col["rle_long_runs"][5]
        assert "RLE" in info_by_col["rle_small"][5]
        assert "FOR_BP" in info_by_col["wide_rand_60b"][5], (
            f"[{outer_codec}] Expected 60-bit FOR_BP on wide_rand_60b, got {info_by_col['wide_rand_60b']}"
        )
        assert "VARCHAR_DICT_SUBSTREAM" in info_by_col["url_wide"][5]
        assert "VARCHAR_DICT_SUBSTREAM" in info_by_col["note_utf8"][5]
        assert "VARCHAR_RAW" in info_by_col["raw_unique_str"][5]

        def _probe(col: str) -> dict:
            cur = writer.execute("SELECT * FROM tqex_tzdb_substream_stats(?, ?)", [str(tzdb_path), col])
            return dict(zip([d[0] for d in cur.description], cur.fetchone()))

        # 1. Wide ASCII VARCHAR dict substream tests
        st_url = _probe("url_wide")
        assert st_url["has_agg_stats"] is False
        assert st_url["compressed_bytes"] == info_by_col["url_wide"][3]
        assert st_url["all_ascii"] is True
        assert st_url["used_dict_only"] is True
        assert st_url["dict_distinct_count"] == oracle["url_wide"][0]
        assert st_url["dict_non_null_rows"] == oracle["url_wide"][1]
        assert st_url["used_len_only"] is True
        assert st_url["len_valid_rows"] == oracle["url_wide"][1]
        assert st_url["len_sum"] == oracle["url_wide"][2]
        assert st_url["len_nonempty_rows"] == oracle["url_wide"][3]
        # Verify length-only substream read skipped dict_bytes across ALL codecs (zstd/lz4/none)!
        assert st_url["len_bytes_read"] < st_url["compressed_bytes"] * 0.65, (
            f"[{outer_codec}] Expected length-only read to skip dict_bytes, got {st_url}"
        )
        assert st_url["dict_bytes_read"] < st_url["compressed_bytes"], (
            f"[{outer_codec}] Expected dict-only read to skip codes, got {st_url}"
        )

        # 2. Nullable UTF-8 non-ASCII VARCHAR dict substream tests
        st_note = _probe("note_utf8")
        assert st_note["all_ascii"] is False
        assert st_note["used_dict_only"] is True
        assert st_note["dict_distinct_count"] == oracle["note_utf8"][0]
        assert st_note["dict_non_null_rows"] == oracle["note_utf8"][1]
        assert st_note["used_len_only"] is True
        assert st_note["len_valid_rows"] == oracle["note_utf8"][1]
        assert st_note["len_sum"] == oracle["note_utf8"][2]
        assert st_note["len_nonempty_rows"] == oracle["note_utf8"][3]

        # 3. Constant ASCII & all-NULL VARCHAR columns
        st_const = _probe("const_ascii")
        assert st_const["all_ascii"] is True
        assert st_const["used_dict_only"] is True
        assert st_const["dict_distinct_count"] == oracle["const_ascii"][0]
        assert st_const["used_len_only"] is True
        assert st_const["len_sum"] == oracle["const_ascii"][2]

        st_null = _probe("all_null_str")
        assert st_null["used_dict_only"] is True
        assert st_null["dict_distinct_count"] == 0
        assert st_null["used_len_only"] is True
        assert st_null["len_valid_rows"] == 0
        assert st_null["len_sum"] == 0

        # 4. High-cardinality VARCHAR_RAW cleanly declines substream-only paths
        st_raw = _probe("raw_unique_str")
        assert st_raw["used_dict_only"] is False
        assert st_raw["used_len_only"] is False

        # 5. Fixed RLE unique values & mixed non-RLE fallback
        st_rle_long = _probe("rle_long_runs")
        assert st_rle_long["rle_all_rle"] is True
        assert st_rle_long["rle_val_count"] < 100
        assert st_rle_long["rle_distinct_count"] == oracle["rle_long_runs"]

        st_rle_sm = _probe("rle_small")
        assert st_rle_sm["rle_all_rle"] is True
        assert st_rle_sm["rle_val_count"] < 2000
        assert st_rle_sm["rle_distinct_count"] == oracle["rle_small"]

        st_for60 = _probe("wide_rand_60b")
        assert st_for60["rle_all_rle"] is False
        assert st_for60["rle_distinct_count"] == oracle["wide_rand_60b"]

        st_null_i = _probe("nullable_int")
        assert st_null_i["rle_all_rle"] is False
        assert st_null_i["rle_distinct_count"] == oracle["nullable_int"]
    finally:
        writer.close()

    # 6. End-to-end GPU & CPU query parity on 60-bit FOR_BP, >65535 RLE runs, and substream cols.
    queries = [
        "SELECT rle_long_runs, COUNT(*), SUM(wide_rand_60b), MIN(wide_rand_60b), MAX(wide_rand_60b) FROM sub_t GROUP BY rle_long_runs ORDER BY rle_long_runs",
        "SELECT COUNT(DISTINCT rle_small), COUNT(DISTINCT wide_rand_60b), COUNT(DISTINCT nullable_int) FROM sub_t",
        "SELECT COUNT(DISTINCT url_wide), AVG(STRLEN(url_wide)), COUNT(DISTINCT note_utf8), AVG(STRLEN(note_utf8)) FROM sub_t",
        "SELECT rle_long_runs, wide_rand_60b, url_wide, note_utf8 FROM sub_t WHERE rle_small = 42 ORDER BY wide_rand_60b LIMIT 15",
    ]
    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        expected = {sql: ref_con.execute(sql).fetchall() for sql in queries}
    finally:
        ref_con.close()

    gpu_con = tqex.connect(str(shell_db), mode="tqex-gpu", device=device, read_only=True)
    cpu_con = tqex.connect(str(shell_db), mode="auto", device="cpu", read_only=True)
    try:
        for sql in queries:
            got_gpu = gpu_con.execute(sql).fetchall()
            ok, reason = compare_query_results(got_gpu, expected[sql], sql, db_path=str(ref_db))
            assert ok, f"[{outer_codec}] GPU parity mismatch on `{sql}`: {reason}"
            got_cpu = cpu_con.execute(sql).fetchall()
            ok_c, reason_c = compare_query_results(got_cpu, expected[sql], sql, db_path=str(ref_db))
            assert ok_c, f"[{outer_codec}] CPU parity mismatch on `{sql}`: {reason_c}"
    finally:
        gpu_con.close()
        cpu_con.close()


def test_wave44_tzdb_cpu_fast_path_all_shapes_and_zero_gpu_load(tmp_path: Path) -> None:
    """Verify all 4 general cost-based compressed-domain CPU .tzdb execution shapes:
    1) ungrouped & linear aggregates (incl. RLE/CONSTANT & NULLs),
    2) small/pruned grouped aggregates (fixed, VARCHAR, DATE_TRUNC, EXTRACT_MINUTE, CASE),
    3) selective point-equality FILTERED_SCAN,
    4) ZoneMap-guided fixed-key Top-K ORDERED_FILTERED_SCAN.
    Verifies exact DuckDB oracle parity, exact `tzdb_cpu_*` operator families, zero GPU `.so`
    load in a fresh subprocess, and clean forced `--mode tqex-gpu` parity."""
    import subprocess
    import sys

    ref_db = tmp_path / "w44_ref.db"
    shell_db = tmp_path / "w44_shell.db"
    tzdb_path = tmp_path / "w44_t.tzdb"
    n_rows = 260_000

    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE w44_t (
                cid INTEGER NOT NULL,
                adv SMALLINT NOT NULL,
                width SMALLINT NOT NULL,
                uid BIGINT NOT NULL,
                ts TIMESTAMP NOT NULL,
                flag1 SMALLINT NOT NULL,
                flag2 SMALLINT NOT NULL,
                phrase VARCHAR NOT NULL,
                url VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO w44_t
            SELECT
                CAST(CASE WHEN i < 6000 THEN 62 ELSE (i / 10000) + 100 END AS INTEGER) AS cid,
                CAST(CASE WHEN i % 11 = 0 THEN (i % 7) + 1 ELSE 0 END AS SMALLINT) AS adv,
                CAST(800 + (i % 64) * 16 AS SMALLINT) AS width,
                CAST(100000000 + i * 17 AS BIGINT) AS uid,
                TIMESTAMP '2024-07-01 00:00:00' + INTERVAL (i) SECOND AS ts,
                CAST(CASE WHEN i % 5 = 0 THEN 0 ELSE 1 END AS SMALLINT) AS flag1,
                CAST(CASE WHEN i % 3 = 0 THEN 0 ELSE 1 END AS SMALLINT) AS flag2,
                CASE
                    WHEN i % 4 = 0 THEN ''
                    ELSE 'term_' || lpad(CAST((i * 31) % 500 AS VARCHAR), 4, '0')
                END AS phrase,
                CASE
                    WHEN i % 13 = 0 THEN 'https://example.org/needle/' || CAST(i % 200 AS VARCHAR)
                    ELSE 'https://example.org/item/' || CAST(i % 500 AS VARCHAR)
                END AS url
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE w44_t").fetchall()
    finally:
        con.close()

    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)
    sh = duckdb.connect(str(shell_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        sh.execute(f"CREATE TABLE w44_t ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    writer = tqex.connect(str(ref_db), mode="auto", device="cpu")
    try:
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'w44_t', 'SELECT * FROM w44_t', 'zstd')",
            [str(tzdb_path)],
        ).fetchone()
        assert wrow[0] == n_rows
    finally:
        writer.close()

    shape_queries = [
        ("tzdb_cpu_ungrouped_agg", "SELECT COUNT(*) FROM w44_t WHERE adv <> 0"),
        ("tzdb_cpu_ungrouped_agg", "SELECT SUM(adv), COUNT(*), AVG(width) FROM w44_t"),
        ("tzdb_cpu_ungrouped_agg", "SELECT AVG(uid) FROM w44_t"),
        (
            "tzdb_cpu_linear_agg",
            "SELECT SUM(width), SUM(width + 1), SUM(width + 2), SUM(width + 3) FROM w44_t",
        ),
        (
            "tzdb_cpu_grouped_agg",
            "SELECT adv, COUNT(*) FROM w44_t WHERE adv <> 0 GROUP BY adv ORDER BY COUNT(*) DESC",
        ),
        (
            "tzdb_cpu_grouped_agg",
            "SELECT url, COUNT(*) AS c FROM w44_t WHERE cid = 62 AND ts >= TIMESTAMP '2024-07-01 00:10:00' AND ts <= TIMESTAMP '2024-07-01 01:30:00' GROUP BY url ORDER BY c DESC LIMIT 10",
        ),
        (
            "tzdb_cpu_grouped_agg",
            "SELECT DATE_TRUNC('minute', ts) AS m, COUNT(*) AS c FROM w44_t WHERE cid = 62 GROUP BY m ORDER BY m ASC LIMIT 15",
        ),
        (
            "tzdb_cpu_grouped_agg",
            "SELECT CASE WHEN flag1 = 0 AND flag2 = 0 THEN phrase ELSE '' END AS p, COUNT(*) AS c FROM w44_t WHERE cid = 62 GROUP BY p ORDER BY c DESC LIMIT 10",
        ),
        (
            "tzdb_cpu_point_select",
            "SELECT uid, cid, adv, phrase FROM w44_t WHERE uid = 100001700",
        ),
        (
            "tzdb_cpu_zonemap_topk",
            "SELECT ts, uid, url FROM w44_t WHERE url LIKE '%needle%' ORDER BY ts ASC LIMIT 10",
        ),
        (
            "tzdb_cpu_zonemap_topk",
            "SELECT ts, phrase FROM w44_t WHERE phrase <> '' ORDER BY ts DESC LIMIT 10 OFFSET 2",
        ),
    ]

    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        expected = {sql: ref_con.execute(sql).fetchall() for _, sql in shape_queries}
    finally:
        ref_con.close()

    # Subprocess check: ALL 4 shapes execute in mode='auto' with exact `tzdb_cpu_*` families
    # and ZERO load of `libtqex_rocm_fast.so` or `libtorch`.
    probe_code = """
import json, pathlib, sys
import tqex
shell_db, queries_json = sys.argv[1], sys.argv[2]
queries = json.loads(queries_json)
con = tqex.connect(shell_db, mode="auto", read_only=True)
out = []
try:
    for exp_fam, sql in queries:
        rows = con.execute(sql).fetchall()
        st = con.status()
        out.append({"sql": sql, "exp_fam": exp_fam, "fam": st.get("operator_family"), "tier": st.get("kernel_tier"), "n": len(rows)})
    maps = pathlib.Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    print(json.dumps({
        "results": out,
        "has_fast_so": "libtqex_rocm_fast.so" in maps,
        "has_libtorch": "libtorch" in maps.lower(),
    }))
finally:
    con.close()
"""
    import json

    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(shell_db), json.dumps(shape_queries)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["has_fast_so"] is False, (
        "All 4 CPU-routed .tzdb shapes must execute with zero libtqex_rocm_fast.so load"
    )
    assert payload["has_libtorch"] is False
    for rec in payload["results"]:
        assert rec["tier"] == "fused", f"Expected fused tier on `{rec['sql']}`, got {rec}"
        assert rec["fam"] == rec["exp_fam"], (
            f"Expected {rec['exp_fam']} on `{rec['sql']}`, got {rec['fam']}"
        )

    # Full value-level oracle parity in BOTH mode='auto' (CPU .tzdb) and forced mode='tqex-gpu'.
    auto_con = tqex.connect(str(shell_db), mode="auto", read_only=True)
    try:
        for _, sql in shape_queries:
            got = auto_con.execute(sql).fetchall()
            ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
            assert ok, f"Wave 4.4 CPU .tzdb parity mismatch on `{sql}`: {reason}"
    finally:
        auto_con.close()

    device = _detect_gpu_device()
    if device:
        gpu_con = tqex.connect(str(shell_db), mode="tqex-gpu", device=device, read_only=True)
        try:
            for _, sql in shape_queries:
                got = gpu_con.execute(sql).fetchall()
                ok, reason = compare_query_results(got, expected[sql], sql, db_path=str(ref_db))
                assert ok, f"Forced GPU parity mismatch on `{sql}`: {reason}"
        finally:
            gpu_con.close()


def test_tzdb_companion_writable_dml_and_vram_invalidation(tmp_path: Path) -> None:
    """Verify companion .tzdb invalidation on writable DML/DDL and preservation of 0-row stubs."""
    import json
    import os
    import shutil
    import subprocess
    import sys
    import time

    device = _detect_gpu_device()
    run_mode = "tqex-gpu" if device else "auto"
    run_device = device if device else "cpu"

    n_rows = 20_000
    expected_sum = sum((i * 17) % 10_000 for i in range(n_rows))

    def _create_ledger_db(db_file: Path) -> None:
        con = duckdb.connect(str(db_file), config={"threads": str(DUCKDB_BUILD_THREADS)})
        try:
            con.execute(
                """
                CREATE TABLE ledger (
                    id BIGINT NOT NULL,
                    grp INTEGER NOT NULL,
                    amount BIGINT NOT NULL,
                    label VARCHAR NOT NULL
                )
                """
            )
            con.execute(
                f"""
                INSERT INTO ledger
                SELECT
                    i::BIGINT AS id,
                    (i % 64)::INTEGER AS grp,
                    ((i * 17) % 10000)::BIGINT AS amount,
                    'row_' || (i % 512)::VARCHAR AS label
                FROM range({n_rows}) t(i)
                """
            )
            con.execute("CHECKPOINT")
        finally:
            con.close()

    def _storage_stats_row(con) -> dict[str, object]:
        cur = con.execute("SELECT * FROM tqex_storage_stats()")
        cols = [d[0] for d in cur.description]
        return dict(zip(cols, cur.fetchone()))

    app_db = tmp_path / "ledger_app.db"
    app_tzdb = tmp_path / "ledger_app.tzdb"
    _create_ledger_db(app_db)

    # Write companion .tzdb from the populated writable database.
    time.sleep(0.05)
    con = tqex.connect(str(app_db), mode=run_mode, device=run_device)
    try:
        wrow = con.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'ledger', 'SELECT * FROM ledger', 'zstd')",
            [str(app_tzdb)],
        ).fetchone()
        assert wrow is not None and wrow[0] == n_rows

        # 1. Clean initial query over companion .tzdb loads into GPU VRAM when GPU is active.
        st_before_q0 = _storage_stats_row(con)
        base_bytes_q0 = int(st_before_q0["resident_bytes"])
        row0 = con.execute("SELECT COUNT(*), SUM(amount) FROM ledger").fetchone()
        assert row0 == (n_rows, expected_sum)
        st0 = _storage_stats_row(con)
        if device:
            assert st0["storage_backend"] == "tzdb", f"Expected tzdb backend, got {st0}"
            assert int(st0["resident_bytes"]) > base_bytes_q0, (
                f"Expected resident VRAM bytes to grow from {base_bytes_q0}, got {st0}"
            )

        # 2. INSERT must immediately evict companion .tzdb VRAM and never return stale rows.
        con.execute("INSERT INTO ledger VALUES (999999, 7, 123456, 'fresh_insert')")
        if device:
            st_after_ins = _storage_stats_row(con)
            assert int(st_after_ins["resident_bytes"]) <= base_bytes_q0, (
                f"Expected immediate VRAM eviction back to <= {base_bytes_q0} after INSERT, "
                f"got {st_after_ins}"
            )
        row_ins = con.execute("SELECT COUNT(*), SUM(amount) FROM ledger").fetchone()
        assert row_ins == (n_rows + 1, expected_sum + 123_456)

        # 3. DELETE restores row count and must never return stale rows.
        con.execute("DELETE FROM ledger WHERE id = 999999")
        row_del = con.execute("SELECT COUNT(*), SUM(amount) FROM ledger").fetchone()
        assert row_del == (n_rows, expected_sum)

        # 4. Same-row-count UPDATE + CHECKPOINT (same session AND across process restart).
        time.sleep(0.05)
        con.execute(
            "UPDATE ledger SET amount = amount + 1000, label = 'updated_lbl' WHERE id < 100"
        )
        row_upd = con.execute(
            """
            SELECT COUNT(*), SUM(amount),
                   SUM(CASE WHEN label = 'updated_lbl' THEN 1 ELSE 0 END)
            FROM ledger
            """
        ).fetchone()
        assert row_upd == (n_rows, expected_sum + 100_000, 100)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    # Cross-restart verification in a brand-new process (both writable and read-only connections).
    restart_probe = """
import json, sys, tqex
db_path, mode, device = sys.argv[1], sys.argv[2], sys.argv[3]
out = {}
for ro in (False, True):
    con = tqex.connect(db_path, mode=mode, device=device, read_only=ro)
    try:
        r = con.execute(
            "SELECT COUNT(*), SUM(amount), "
            "SUM(CASE WHEN label = 'updated_lbl' THEN 1 ELSE 0 END) FROM ledger"
        ).fetchone()
        out[str(ro)] = [int(r[0]), int(r[1]), int(r[2])]
    finally:
        con.close()
print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", restart_probe, str(app_db), run_mode, run_device],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    restart_res = json.loads(proc.stdout.strip())
    assert restart_res["False"] == [n_rows, expected_sum + 100_000, 100]
    assert restart_res["True"] == [n_rows, expected_sum + 100_000, 100]

    # 5. CREATE OR REPLACE TABLE must immediately evict VRAM and never return stale rows.
    app2_db = tmp_path / "ledger_replace.db"
    app2_tzdb = tmp_path / "ledger_replace.tzdb"
    _create_ledger_db(app2_db)
    time.sleep(0.05)
    con2 = tqex.connect(str(app2_db), mode=run_mode, device=run_device)
    try:
        con2.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'ledger', 'SELECT * FROM ledger', 'zstd')",
            [str(app2_tzdb)],
        ).fetchone()
        st_before_rep = _storage_stats_row(con2)
        base_bytes_rep = int(st_before_rep["resident_bytes"])
        assert con2.execute("SELECT COUNT(*), SUM(amount) FROM ledger").fetchone() == (
            n_rows,
            expected_sum,
        )
        if device:
            assert int(_storage_stats_row(con2)["resident_bytes"]) > base_bytes_rep
        con2.execute(
            """
            CREATE OR REPLACE TABLE ledger AS
            SELECT 1::BIGINT AS id, 1::INTEGER AS grp, 777::BIGINT AS amount,
                   'replaced'::VARCHAR AS label
            """
        )
        if device:
            st_rep = _storage_stats_row(con2)
            assert int(st_rep["resident_bytes"]) <= base_bytes_rep, (
                f"Expected immediate VRAM eviction back to <= {base_bytes_rep} after "
                f"CREATE OR REPLACE TABLE, got {st_rep}"
            )
        assert con2.execute(
            "SELECT COUNT(*), SUM(amount), MIN(label) FROM ledger"
        ).fetchone() == (1, 777, "replaced")
    finally:
        con2.close()

    # 6. Read-only 0-row metadata stub paired with companion .tzdb (even with stub mtime > .tzdb)
    # must continue discovering and executing on GPU via .tzdb seamlessly.
    stub_dir = tmp_path / "stub_case"
    stub_dir.mkdir()
    stub_db = stub_dir / "ledger_stub.db"
    stub_tzdb = stub_dir / "ledger_stub.tzdb"
    shutil.copy2(app_tzdb, stub_tzdb)
    time.sleep(0.05)
    sh = duckdb.connect(str(stub_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        sh.execute(
            """
            CREATE TABLE ledger (
                id BIGINT NOT NULL,
                grp INTEGER NOT NULL,
                amount BIGINT NOT NULL,
                label VARCHAR NOT NULL
            )
            """
        )
        sh.execute("CHECKPOINT")
    finally:
        sh.close()
    assert os.stat(stub_db).st_mtime >= os.stat(stub_tzdb).st_mtime

    stub_con = tqex.connect(str(stub_db), mode=run_mode, device=run_device, read_only=True)
    try:
        srow = stub_con.execute("SELECT COUNT(*), SUM(amount) FROM ledger").fetchone()
        assert srow == (n_rows, expected_sum)
        if device:
            st_stub = _storage_stats_row(stub_con)
            assert st_stub["storage_backend"] == "tzdb", (
                f"Expected read-only 0-row stub to execute via tzdb, got {st_stub}"
            )
            assert int(st_stub["resident_bytes"]) > 0, (
                f"Expected read-only 0-row stub to load GPU VRAM via tzdb, got {st_stub}"
            )
    finally:
        stub_con.close()
