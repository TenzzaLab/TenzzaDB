# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification for cold-run .tzdb async I/O transports, multi-stage
streaming wave overlap across compressed fixed/RLE/VARCHAR columns, legacy
compatibility, and opt-in per-RG Split-Block Bloom + Trigram skip indexes.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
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


def _assert_rows_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: row count {len(actual)} != {len(expected)}"
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for col_i, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                    f"{ctx}: row {idx} col {col_i} {av!r} != {ev!r}"
                )
            else:
                assert av == ev, f"{ctx}: row {idx} col {col_i} {av!r} != {ev!r}"


def _build_skip_index_source_db(db_path: Path, rg_size: int = 4096, num_rgs: int = 16) -> None:
    """Create a synthetic multi-RG table where every RG shares identical min/max
    bounds and >500 distinct values (saturating 64-bit bloom64), so only the
    per-RG Split-Block Bloom and Trigram Bloom can prune non-matching RGs.
    """
    n_rows = rg_size * num_rgs
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE items (
                id BIGINT NOT NULL,
                interleaved_key BIGINT NOT NULL,
                interleaved_i32 INTEGER,
                signed_zero DOUBLE NOT NULL,
                tag VARCHAR,
                const_col INTEGER NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO items
            SELECT
                i AS id,
                CASE
                    WHEN (i % {rg_size}) = 0 THEN 0::BIGINT
                    WHEN (i % {rg_size}) = 1 THEN 1000000::BIGINT
                    ELSE (1000 + (i // {rg_size}) * 1000 + ((i % {rg_size}) % 500))::BIGINT
                END AS interleaved_key,
                CASE
                    WHEN (i % {rg_size}) = 0 THEN 0::INTEGER
                    WHEN (i % {rg_size}) = 1 THEN 1000000::INTEGER
                    WHEN (i % {rg_size}) % 29 = 0 THEN NULL
                    ELSE (1000 + (i // {rg_size}) * 1000 + ((i % {rg_size}) % 500))::INTEGER
                END AS interleaved_i32,
                CASE
                    WHEN i = {3 * rg_size + 10} THEN -0.0::DOUBLE
                    WHEN i = {5 * rg_size + 10} THEN 0.0::DOUBLE
                    WHEN (i % {rg_size}) = 0 THEN -10000.0::DOUBLE
                    WHEN (i % {rg_size}) = 1 THEN 10000.0::DOUBLE
                    ELSE CAST((i // {rg_size}) * 100 + ((i % {rg_size}) % 80) + 1 AS DOUBLE) * 0.5
                END AS signed_zero,
                CASE
                    WHEN (i % {rg_size}) = 0 THEN 'aaa_pad_000000000000000000000000000000'
                    WHEN (i % {rg_size}) = 1 THEN 'zzz_pad_999999999999999999999999999999'
                    WHEN i = {4 * rg_size + 15} THEN 'mid_quantum_beacon_777_payload'
                    WHEN i = {7 * rg_size + 25} THEN 'mid_MiXeD_PhOeNiX_999_payload'
                    WHEN i = {11 * rg_size + 35} THEN 'mid_caf\u00e9_latte_888_payload'
                    WHEN i = {11 * rg_size + 36} THEN 'mid_CAF\u00c9_ESPRESSO_888_payload'
                    WHEN (i % {rg_size}) % 31 = 0 THEN NULL
                    WHEN (i % {rg_size}) % 37 = 0 THEN ''
                    ELSE 'mid_rg' || CAST(i // {rg_size} AS VARCHAR)
                         || '_k' || CAST((i % {rg_size}) % 400 AS VARCHAR)
                         || '_tail_0123456789'
                END AS tag,
                77::INTEGER AS const_col
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _create_shell_db(shell_db: Path, ref_db: Path, table_name: str) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
    )
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute(f"CREATE TABLE {table_name} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _storage_stats_dict(con: Any) -> dict[str, Any]:
    cur = con.execute("SELECT * FROM tenzza_storage_stats()")
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchone()))


def test_tzdb_skip_index_bloom_and_trigram_pruning_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify opt-in Split-Block Bloom and Trigram skip indexes prune RGs on
    saturated-bloom64 point/IN lookups and mid-string LIKE/ILIKE/contains, while
    failing open cleanly on NOT LIKE, short needles, non-ASCII ILIKE, wrapped
    expressions, -0.0 floats, and NULLs with 100% parity against DuckDB CPU.
    """
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    ref_db = tmp_path / "skip_ref.db"
    _build_skip_index_source_db(ref_db, rg_size=4096, num_rgs=16)

    skip_env_tzdb = tmp_path / "skip_env.tzdb"
    skip_opt_shell = tmp_path / "skip_opt.db"
    skip_opt_tzdb = tmp_path / "skip_opt.tzdb"
    _create_shell_db(skip_opt_shell, ref_db, "items")

    writer = tenzza.connect(str(ref_db), mode="auto", device=device)
    try:
        # 1) Write via TENZZA_TZDB_EMIT_SKIP_INDEX=1 env opt-in.
        monkeypatch.setenv("TENZZA_TZDB_EMIT_SKIP_INDEX", "1")
        writer.execute(
            f"COPY (SELECT * FROM items) TO '{skip_env_tzdb}' "
            "(FORMAT tenzza, CODEC 'lz4', RG_SIZE 4096)"
        )
        monkeypatch.delenv("TENZZA_TZDB_EMIT_SKIP_INDEX", raising=False)

        # 2) Write via explicit COPY ... (FORMAT tenzza, SKIP_INDEX true).
        writer.execute(
            f"COPY (SELECT * FROM items) TO '{skip_opt_tzdb}' "
            "(FORMAT tenzza, CODEC 'zstd', RG_SIZE 4096, SKIP_INDEX true)"
        )
    finally:
        writer.close()

    pruning_queries = [
        ("eq_i64", "SELECT COUNT(*), COALESCE(SUM(id), 0) FROM {src} WHERE interleaved_key = 5042", 10),
        ("in_i64", "SELECT COUNT(*), COALESCE(SUM(id), 0) FROM {src} WHERE interleaved_key IN (5042, 10123)", 8),
        ("miss_i64", "SELECT COUNT(*) FROM {src} WHERE interleaved_key = 777777", 14),
        ("eq_i32", "SELECT COUNT(*), COALESCE(SUM(id), 0) FROM {src} WHERE interleaved_i32 = 8125", 10),
        ("eq_str", "SELECT COUNT(*), MIN(id) FROM {src} WHERE tag = 'mid_quantum_beacon_777_payload'", 10),
        ("like_mid", "SELECT COUNT(*), MIN(id) FROM {src} WHERE tag LIKE '%quantum_beacon%'", 10),
        ("ilike_mid", "SELECT COUNT(*), MIN(id) FROM {src} WHERE tag ILIKE '%mixed_phoenix%'", 10),
        ("contains_mid", "SELECT COUNT(*), MIN(id) FROM {src} WHERE contains(tag, 'quantum_beacon')", 10),
    ]
    fail_open_queries = [
        ("not_like", "SELECT COUNT(*) FROM {src} WHERE tag NOT LIKE '%quantum_beacon%'"),
        ("not_ilike", "SELECT COUNT(*) FROM {src} WHERE tag NOT ILIKE '%mixed_phoenix%'"),
        ("short_like", "SELECT COUNT(*) FROM {src} WHERE tag LIKE '%77%'"),
        ("utf8_ilike", "SELECT COUNT(*), COALESCE(SUM(id), 0) FROM {src} WHERE tag ILIKE '%caf\u00e9%'"),
        ("wrapped_lower", "SELECT COUNT(*), MIN(id) FROM {src} WHERE contains(lower(tag), 'mixed_phoenix')"),
        ("neg_zero_eq", "SELECT COUNT(*), COALESCE(SUM(id), 0) FROM {src} WHERE signed_zero = 0.0"),
        ("null_i32", "SELECT COUNT(*) FROM {src} WHERE interleaved_i32 IS NULL"),
        ("null_str", "SELECT COUNT(*) FROM {src} WHERE tag IS NULL"),
        ("const_eq", "SELECT COUNT(*) FROM {src} WHERE const_col = 77"),
    ]

    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected: dict[str, list[tuple[Any, ...]]] = {}
        for name, tmpl, _min_pruned in pruning_queries:
            expected[name] = ref_con.execute(tmpl.format(src="items")).fetchall()
        for name, tmpl in fail_open_queries:
            expected[name] = ref_con.execute(tmpl.format(src="items")).fetchall()
    finally:
        ref_con.close()

    # Check both env-emitted and COPY-option-emitted .tzdb files via tenzza_scan_tzdb.
    scan_con = tenzza.connect(str(tmp_path / "scan_host.db"), mode="auto", device=device)
    try:
        for label, tzdb_file in [("env", skip_env_tzdb), ("copy_opt", skip_opt_tzdb)]:
            src_expr = f"tenzza_scan_tzdb('{tzdb_file}')"
            for name, tmpl, min_pruned in pruning_queries:
                got = scan_con.execute(tmpl.format(src=src_expr)).fetchall()
                _assert_rows_equal(got, expected[name], f"{label}/{name}")
                st = _storage_stats_dict(scan_con)
                assert st["rg_pruned"] >= min_pruned, (
                    f"{label}/{name}: expected rg_pruned >= {min_pruned}, got {st}"
                )
            for name, tmpl in fail_open_queries:
                got = scan_con.execute(tmpl.format(src=src_expr)).fetchall()
                _assert_rows_equal(got, expected[name], f"{label}/{name}")
    finally:
        scan_con.close()

    # Verify companion GPU execution over skip-index .tzdb matches DuckDB CPU 100%.
    gpu_con = tenzza.connect(str(skip_opt_shell), mode="gpu", device=device, read_only=True)
    try:
        for name, tmpl, _min_pruned in pruning_queries:
            got = gpu_con.execute(tmpl.format(src="items")).fetchall()
            _assert_rows_equal(got, expected[name], f"gpu_companion/{name}")
        for name, tmpl in fail_open_queries:
            got = gpu_con.execute(tmpl.format(src="items")).fetchall()
            _assert_rows_equal(got, expected[name], f"gpu_companion/{name}")
    finally:
        gpu_con.close()


def test_tzdb_legacy_backward_compat_no_skip_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify .tzdb files written without TZDB_FOOTER_FLAG_SKIP_INDEX open cleanly,
    explicit SKIP_INDEX false overrides TENZZA_TZDB_EMIT_SKIP_INDEX=1, and both
    CPU scan and companion GPU execution match DuckDB CPU 100%.
    """
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    ref_db = tmp_path / "legacy_ref.db"
    _build_skip_index_source_db(ref_db, rg_size=4096, num_rgs=8)

    legacy_shell = tmp_path / "legacy.db"
    legacy_tzdb = tmp_path / "legacy.tzdb"
    override_tzdb = tmp_path / "override_off.tzdb"
    _create_shell_db(legacy_shell, ref_db, "items")

    writer = tenzza.connect(str(ref_db), mode="auto", device=device)
    try:
        monkeypatch.delenv("TENZZA_TZDB_EMIT_SKIP_INDEX", raising=False)
        writer.execute(
            f"COPY (SELECT * FROM items) TO '{legacy_tzdb}' "
            "(FORMAT tenzza, CODEC 'lz4', RG_SIZE 4096)"
        )
        # Explicit SKIP_INDEX false must suppress skip-index even when env is set.
        monkeypatch.setenv("TENZZA_TZDB_EMIT_SKIP_INDEX", "1")
        writer.execute(
            f"COPY (SELECT * FROM items) TO '{override_tzdb}' "
            "(FORMAT tenzza, CODEC 'lz4', RG_SIZE 4096, SKIP_INDEX false)"
        )
        monkeypatch.delenv("TENZZA_TZDB_EMIT_SKIP_INDEX", raising=False)
    finally:
        writer.close()

    queries = [
        "SELECT COUNT(*), SUM(id), SUM(interleaved_key) FROM {src}",
        "SELECT COUNT(*), COALESCE(SUM(id), 0) FROM {src} WHERE interleaved_key = 5042",
        "SELECT COUNT(*), COALESCE(SUM(id), 0) FROM {src} WHERE interleaved_key IN (2005, 5042)",
        "SELECT COUNT(*), MIN(id) FROM {src} WHERE tag LIKE '%quantum_beacon%'",
        "SELECT COUNT(*), MIN(id) FROM {src} WHERE tag ILIKE '%mixed_phoenix%'",
        "SELECT COUNT(*) FROM {src} WHERE tag NOT LIKE '%quantum_beacon%'",
        "SELECT COUNT(*), COALESCE(SUM(id), 0) FROM {src} WHERE signed_zero = 0.0",
    ]
    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = [ref_con.execute(q.format(src="items")).fetchall() for q in queries]
    finally:
        ref_con.close()

    scan_con = tenzza.connect(str(tmp_path / "legacy_scan.db"), mode="auto", device=device)
    try:
        for path_label, path_obj in [("legacy", legacy_tzdb), ("override_off", override_tzdb)]:
            src_expr = f"tenzza_scan_tzdb('{path_obj}')"
            for q, exp in zip(queries, expected):
                got = scan_con.execute(q.format(src=src_expr)).fetchall()
                _assert_rows_equal(got, exp, f"{path_label}: {q}")
            # Confirm no skip-index pruning occurred on saturated-bloom interleaved lookup.
            scan_con.execute(
                f"SELECT COUNT(*) FROM {src_expr} WHERE interleaved_key = 5042"
            ).fetchall()
            st = _storage_stats_dict(scan_con)
            assert st["rg_pruned"] == 0, f"{path_label}: expected 0 pruned RGs without skip index, got {st}"
    finally:
        scan_con.close()

    gpu_con = tenzza.connect(str(legacy_shell), mode="gpu", device=device, read_only=True)
    try:
        for q, exp in zip(queries, expected):
            got = gpu_con.execute(q.format(src="items")).fetchall()
            _assert_rows_equal(got, exp, f"legacy_gpu: {q}")
    finally:
        gpu_con.close()


def _build_streaming_wave_source_db(db_path: Path, n_rows: int = 262_144) -> None:
    """Create a multi-RG dataset exercising RLE, FOR-BP, nullable fixed, and
    high/low-cardinality VARCHAR columns across multi-stage streaming waves.
    """
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE stream_events (
                row_id BIGINT NOT NULL,
                rle_bucket INTEGER NOT NULL,
                for_metric BIGINT NOT NULL,
                nullable_code INTEGER,
                ratio DOUBLE NOT NULL,
                low_card_str VARCHAR NOT NULL,
                payload_str VARCHAR NOT NULL,
                opt_note VARCHAR
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO stream_events
            SELECT
                i AS row_id,
                CAST(i // 400 AS INTEGER) AS rle_bucket,
                1000000000::BIGINT + CAST((i * 2654435761) % 400000 AS BIGINT) AS for_metric,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST((i * 17) % 10000 AS INTEGER) END AS nullable_code,
                CAST((i % 509) * 0.125 - 12.0 AS DOUBLE) AS ratio,
                'grp-' || CAST(i % 48 AS VARCHAR) AS low_card_str,
                'https://node' || CAST(i % 32 AS VARCHAR)
                    || '.service.local/v2/item/' || CAST(i % 4000 AS VARCHAR)
                    || CASE WHEN i % 23 = 0 THEN '?tag=aurora' ELSE '?tag=base' END AS payload_str,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 11 = 0 THEN ''
                    ELSE 'note-\u03b1-' || CAST(i % 150 AS VARCHAR)
                END AS opt_note
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


@pytest.mark.parametrize(
    "transport,outer_codec,direct_io",
    [
        ("pread", "lz4", "0"),
        ("pread", "zstd", "0"),
        ("pread", "none", "0"),
        ("pread", "lz4", "1"),
        ("io_uring", "lz4", "0"),
        ("io_uring", "zstd", "0"),
    ],
)
def test_tzdb_cold_run_waves_transports_and_compressed_overlap(
    tmp_path: Path, transport: str, outer_codec: str, direct_io: str
) -> None:
    """Verify cold-run streaming GPU loads under pread and io_uring (and direct I/O)
    across LZ4, Zstd, and uncompressed outer codecs with RLE + FOR-BP + VARCHAR
    columns match DuckDB CPU 100%.
    """
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    ref_db = tmp_path / f"wave_ref_{transport}_{outer_codec}_{direct_io}.db"
    shell_db = tmp_path / f"wave_{transport}_{outer_codec}_{direct_io}.db"
    tzdb_path = tmp_path / f"wave_{transport}_{outer_codec}_{direct_io}.tzdb"

    _build_streaming_wave_source_db(ref_db, n_rows=262_144)
    _create_shell_db(shell_db, ref_db, "stream_events")

    writer = tenzza.connect(str(ref_db), mode="auto", device=device)
    try:
        writer.execute(
            f"COPY (SELECT * FROM stream_events) TO '{tzdb_path}' "
            f"(FORMAT tenzza, CODEC '{outer_codec}', RG_SIZE 32768)"
        )
    finally:
        writer.close()

    queries = [
        "SELECT COUNT(*), SUM(row_id), SUM(rle_bucket), SUM(for_metric), COUNT(nullable_code) FROM stream_events",
        "SELECT rle_bucket % 16 AS b, COUNT(*) AS c, SUM(for_metric) AS s FROM stream_events GROUP BY b ORDER BY b",
        "SELECT low_card_str, COUNT(*) AS c, SUM(rle_bucket) AS s FROM stream_events WHERE nullable_code IS NOT NULL GROUP BY low_card_str ORDER BY c DESC, low_card_str ASC LIMIT 12",
        "SELECT COUNT(*), SUM(STRLEN(payload_str)) FROM stream_events WHERE payload_str LIKE '%aurora%'",
        "SELECT low_card_str, AVG(STRLEN(payload_str)) AS avg_l, COUNT(*) AS c FROM stream_events WHERE opt_note IS NOT NULL GROUP BY low_card_str ORDER BY low_card_str LIMIT 10",
    ]

    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = [ref_con.execute(q).fetchall() for q in queries]
    finally:
        ref_con.close()

    # Run cold-start GPU queries in an isolated subprocess so transport selection,
    # O_DIRECT policy, and 0-VRAM multi-wave streaming loads execute fresh.
    probe = """
import json, sys, tenzza
shell_db, device, queries_json = sys.argv[1], sys.argv[2], sys.argv[3]
queries = json.loads(queries_json)
con = tenzza.connect(shell_db, mode="gpu", device=device, read_only=True)
try:
    results = []
    for q in queries:
        rows = con.execute(q).fetchall()
        results.append([[v for v in r] for r in rows])
    cur = con.execute("SELECT * FROM tenzza_storage_stats()")
    stats = dict(zip([d[0] for d in cur.description], cur.fetchone()))
    print(json.dumps({"results": results, "storage_backend": stats.get("storage_backend"), "resident_bytes": stats.get("resident_bytes", 0)}))
finally:
    con.close()
"""
    env = os.environ.copy()
    env["TENZZA_IO_TRANSPORT"] = transport
    env["TENZZA_TZDB_DIRECT_IO"] = direct_io
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(shell_db), device, json.dumps(queries)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=120,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["storage_backend"] == "tzdb", f"Expected tzdb backend, got {payload}"
    assert payload["resident_bytes"] > 0, f"Expected GPU resident bytes after wave load, got {payload}"
    for q, got_rows, exp_rows in zip(queries, payload["results"], expected):
        got_tuples = [tuple(r) for r in got_rows]
        _assert_rows_equal(got_tuples, exp_rows, f"{transport}/{outer_codec}/direct={direct_io}: {q}")


def test_p1_5_uncommitted_dml_on_tzdb_companion_rowid_semi_join(tmp_path: Path) -> None:
    """P1-5 regression: TryResolveTzdbHandleForScan must reject the .tzdb companion
    when the DuckDB table has uncommitted UPDATE or equal-row-count DELETE+INSERT
    mutations during a rowid-probe semi-join.
    """
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    gpu_db = tmp_path / "p1_5_dml_gpu.db"
    cpu_db = tmp_path / "p1_5_dml_cpu.db"
    tzdb_path = tmp_path / "p1_5_dml_gpu.tzdb"

    init_sql = """
        CREATE TABLE fact AS
        SELECT
            i::BIGINT AS id,
            (i % 500)::BIGINT AS k,
            ('orig_' || i::VARCHAR) AS payload
        FROM range(0, 8192) t(i);

        CREATE TABLE dim_keys AS
        SELECT (i * 10)::BIGINT AS k
        FROM range(0, 20) t(i);
    """
    for p in (gpu_db, cpu_db):
        c = duckdb.connect(str(p), config={"threads": "2"})
        try:
            c.execute(init_sql)
        finally:
            c.close()

    # Build .tzdb companion alongside gpu_db matching fact's committed row count.
    w = tenzza.connect(str(gpu_db), mode="auto", device=device)
    try:
        w.execute(f"COPY (SELECT * FROM fact) TO '{tzdb_path}' (FORMAT tenzza, RG_SIZE 4096)")
    finally:
        w.close()

    semi_sql = """
        SELECT id, k, payload
        FROM fact
        WHERE k IN (SELECT k FROM dim_keys)
        ORDER BY id
    """

    gpu_con = tenzza.connect(str(gpu_db), mode="gpu", device=device)
    cpu_con = duckdb.connect(str(cpu_db), config={"threads": "2"})
    try:
        # 1. Baseline committed state matches CPU 100%.
        _assert_rows_equal(gpu_con.execute(semi_sql).fetchall(), cpu_con.execute(semi_sql).fetchall(), "baseline")

        # 2. Uncommitted UPDATE (same total_rows as .tzdb companion!) must be visible.
        gpu_con.execute("BEGIN TRANSACTION")
        cpu_con.execute("BEGIN TRANSACTION")
        upd_sql = "UPDATE fact SET payload = 'mutated_' || id::VARCHAR WHERE id IN (0, 10, 20)"
        gpu_con.execute(upd_sql)
        cpu_con.execute(upd_sql)
        got_upd = gpu_con.execute(semi_sql).fetchall()
        exp_upd = cpu_con.execute(semi_sql).fetchall()
        _assert_rows_equal(got_upd, exp_upd, "uncommitted_update")
        assert got_upd[0] == (0, 0, "mutated_0")

        # 3. Uncommitted DELETE + INSERT preserving exact total_rows must be visible.
        dml_sql = [
            "DELETE FROM fact WHERE id = 30",
            "INSERT INTO fact VALUES (99999, 30, 'reinserted_30')",
        ]
        for s in dml_sql:
            gpu_con.execute(s)
            cpu_con.execute(s)
        got_di = gpu_con.execute(semi_sql).fetchall()
        exp_di = cpu_con.execute(semi_sql).fetchall()
        _assert_rows_equal(got_di, exp_di, "uncommitted_delete_insert")
        assert got_di[-1] == (99999, 30, "reinserted_30")

        # 4. ROLLBACK restores exact committed baseline.
        gpu_con.execute("ROLLBACK")
        cpu_con.execute("ROLLBACK")
        _assert_rows_equal(gpu_con.execute(semi_sql).fetchall(), cpu_con.execute(semi_sql).fetchall(), "post_rollback")
    finally:
        gpu_con.close()
        cpu_con.close()


def _assert_rows_equal_nan(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: row count {len(actual)} != {len(expected)}"
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for col_i, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(av) and math.isnan(ev):
                    continue
                assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                    f"{ctx}: row {idx} col {col_i} {av!r} != {ev!r}"
                )
            else:
                assert av == ev, f"{ctx}: row {idx} col {col_i} {av!r} != {ev!r}"


def test_p1_c_tzdb_float_zonemap_nan_pruning_parity(tmp_path: Path) -> None:
    """P1-C regression: .tzdb float/double ZoneMap pruning must fail open on
    >, >=, and != so NaN rows are never dropped under DuckDB total-order semantics
    (NaN > finite is TRUE) in both tenzza_scan_tzdb and GPU companion scans.
    """
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    ref_db = tmp_path / "p1_c_nan_ref.db"
    shell_db = tmp_path / "p1_c_nan_shell.db"
    tzdb_path = tmp_path / "p1_c_nan_shell.tzdb"

    # 4 row groups (RG_SIZE=1024):
    # - RG 0: finite values in [1.0, 5.0] plus NaN -> finite max <= 10.0
    # - RG 1: constant finite 1.0 plus NaN -> finite min == max == 1.0
    # - RG 2: finite values in [11.0, 20.0], no NaN
    # - RG 3: NULL, -inf, +inf, -0.0, 0.0, 10.0, NaN
    ref = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        ref.execute(
            """
            CREATE TABLE nan_tbl AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i IN (7, 500) THEN 'nan'::FLOAT
                    WHEN i < 1024 THEN (1.0 + (i % 5))::FLOAT
                    WHEN i = 1500 THEN 'nan'::FLOAT
                    WHEN i < 2048 THEN 1.0::FLOAT
                    WHEN i < 3072 THEN (11.0 + (i % 10))::FLOAT
                    WHEN i = 3100 THEN NULL::FLOAT
                    WHEN i = 3101 THEN '-inf'::FLOAT
                    WHEN i = 3102 THEN 'inf'::FLOAT
                    WHEN i = 3103 THEN (-0.0)::FLOAT
                    WHEN i = 3104 THEN 0.0::FLOAT
                    WHEN i = 3105 THEN 10.0::FLOAT
                    WHEN i = 3106 THEN 'nan'::FLOAT
                    ELSE 2.0::FLOAT
                END AS f32,
                CASE
                    WHEN i IN (7, 500) THEN 'nan'::DOUBLE
                    WHEN i < 1024 THEN (1.0 + (i % 5))::DOUBLE
                    WHEN i = 1500 THEN 'nan'::DOUBLE
                    WHEN i < 2048 THEN 1.0::DOUBLE
                    WHEN i < 3072 THEN (11.0 + (i % 10))::DOUBLE
                    WHEN i = 3100 THEN NULL::DOUBLE
                    WHEN i = 3101 THEN '-inf'::DOUBLE
                    WHEN i = 3102 THEN 'inf'::DOUBLE
                    WHEN i = 3103 THEN (-0.0)::DOUBLE
                    WHEN i = 3104 THEN 0.0::DOUBLE
                    WHEN i = 3105 THEN 10.0::DOUBLE
                    WHEN i = 3106 THEN 'nan'::DOUBLE
                    ELSE 2.0::DOUBLE
                END AS f64
            FROM range(0, 4096) t(i)
            """
        )
        ref.execute("CHECKPOINT")
    finally:
        ref.close()

    _create_shell_db(shell_db, ref_db, "nan_tbl")
    writer = tenzza.connect(str(ref_db), mode="auto", device=device)
    try:
        writer.execute(
            f"COPY (SELECT * FROM nan_tbl) TO '{tzdb_path}' (FORMAT tenzza, RG_SIZE 1024)"
        )
    finally:
        writer.close()

    queries = [
        ("f32_gt", "SELECT id, f32 FROM {src} WHERE f32 > 10.0 ORDER BY id"),
        ("f32_ge", "SELECT id, f32 FROM {src} WHERE f32 >= 10.0 ORDER BY id"),
        ("f32_ne", "SELECT id, f32 FROM {src} WHERE f32 != 1.0 ORDER BY id"),
        ("f32_lt", "SELECT id, f32 FROM {src} WHERE f32 < 2.0 ORDER BY id"),
        ("f32_eq", "SELECT id, f32 FROM {src} WHERE f32 = 5.0 ORDER BY id"),
        ("f64_gt", "SELECT id, f64 FROM {src} WHERE f64 > 10.0 ORDER BY id"),
        ("f64_ge", "SELECT id, f64 FROM {src} WHERE f64 >= 10.0 ORDER BY id"),
        ("f64_ne", "SELECT id, f64 FROM {src} WHERE f64 != 1.0 ORDER BY id"),
        ("f64_lt", "SELECT id, f64 FROM {src} WHERE f64 < 2.0 ORDER BY id"),
        ("f64_eq", "SELECT id, f64 FROM {src} WHERE f64 = 5.0 ORDER BY id"),
    ]

    cpu_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: cpu_con.execute(sql.format(src="nan_tbl")).fetchall() for name, sql in queries}
    finally:
        cpu_con.close()

    # Sanity-check that DuckDB CPU indeed includes the NaN rows from RG 0/1/3 on >, >=, !=.
    for key in ("f32_gt", "f32_ge", "f32_ne", "f64_gt", "f64_ge", "f64_ne"):
        ids = {r[0] for r in expected[key]}
        assert {7, 500, 1500, 3106}.issubset(ids), f"Expected NaN rows in {key}"

    # 1. Direct tenzza_scan_tzdb path (tzdb_table_function.cpp).
    scan_con = tenzza.connect(str(tmp_path / "scan_host.db"), mode="auto", device=device)
    try:
        src = f"tenzza_scan_tzdb('{tzdb_path}')"
        for name, sql in queries:
            got = scan_con.execute(sql.format(src=src)).fetchall()
            _assert_rows_equal_nan(got, expected[name], f"tenzza_scan_tzdb/{name}")
    finally:
        scan_con.close()

    # 2. Companion GPU .tzdb path (row_group_pruner.hpp).
    gpu_con = tenzza.connect(str(shell_db), mode="gpu", device=device, read_only=True)
    try:
        for name, sql in queries:
            got = gpu_con.execute(sql.format(src="nan_tbl")).fetchall()
            _assert_rows_equal_nan(got, expected[name], f"gpu_companion/{name}")
    finally:
        gpu_con.close()
