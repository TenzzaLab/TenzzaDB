# SPDX-License-Identifier: Apache-2.0
"""Tests for Vortex direct storage adapter, `read_vortex(path)`, 9-col `tenzza_storage_stats()`,
Python driver `storage_stats()`, CLI `--show-status` merge, and multi-connection isolation.
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


def _load_fixture_module():
    fixture_py = PROJECT_ROOT / "tests" / "fixtures" / "generate_vortex_fixture.py"
    spec = importlib.util.spec_from_file_location("vortex_fixture_oracle", fixture_py)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FIXTURE_MOD = _load_fixture_module()
COLUMN_SPEC = _FIXTURE_MOD.COLUMN_SPEC
FIXTURE_PATH = _FIXTURE_MOD.FIXTURE_PATH
ORACLE_VERIFIED_ROWS_SHA256 = _FIXTURE_MOD.ORACLE_VERIFIED_ROWS_SHA256
ROW_COUNT = _FIXTURE_MOD.ROW_COUNT
build_expected_rows = _FIXTURE_MOD.build_expected_rows
compute_rows_sha256 = _FIXTURE_MOD.compute_rows_sha256
expected_oracle_summary = _FIXTURE_MOD.expected_oracle_summary

EXPECTED_STORAGE_STATS_COLUMNS: tuple[str, ...] = (
    "rg_pruned",
    "rg_loaded",
    "col_layout",
    "compressed_segs_loaded",
    "rg_scan_fallback_count",
    "eviction_count",
    "resident_bytes",
    "storage_backend",
    "io_transport",
)


def _run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    return subprocess.run(
        [sys.executable, "-m", "tenzza", *arguments],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


def _quote_sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def test_vortex_golden_fixture_has_real_vtxf_header_and_footer():
    assert FIXTURE_PATH.is_file(), f"missing golden fixture: {FIXTURE_PATH}"
    raw = FIXTURE_PATH.read_bytes()
    assert len(raw) <= 256 * 1024, f"fixture too large: {len(raw)} bytes"
    assert raw[:4] == b"VTXF"
    assert raw[-4:] == b"VTXF"
    version, postscript_len = struct.unpack_from("<HH", raw, len(raw) - 8)
    assert version == 1
    assert 16 <= postscript_len < len(raw) - 12


@pytest.mark.parametrize("mode", ["duckdb", "auto"])
def test_read_vortex_matches_official_vortex_oracle_row_for_row(mode: str):
    expected_rows = build_expected_rows(ROW_COUNT)
    summary = expected_oracle_summary(ROW_COUNT)
    assert summary["rows_sha256"] == ORACLE_VERIFIED_ROWS_SHA256
    sql_path = _quote_sql_path(FIXTURE_PATH)

    with tenzza.connect(mode=mode, device="cpu", cpu_threads=4) as conn:
        # 1. Exact schema check via DESCRIBE
        desc = conn.execute(f"DESCRIBE SELECT * FROM read_vortex('{sql_path}')").fetchall()
        schema = [(row[0], row[1]) for row in desc]
        assert schema == list(COLUMN_SPEC)

        # 2. Exact row-for-row parity (including NULLs, empty strings "", FastLanes, FSST, Dict, RLE, ALP, Bool)
        cursor = conn.execute(f"SELECT * FROM read_vortex('{sql_path}')")
        actual_rows = cursor.fetchall()
        assert len(actual_rows) == ROW_COUNT
        assert actual_rows == expected_rows
        assert compute_rows_sha256(actual_rows) == ORACLE_VERIFIED_ROWS_SHA256

        # 3. Verify SQL aggregates, NULL counts, empty strings, and LIKE predicates
        agg = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(*) - COUNT(row_id) AS null_row_id,
                COUNT(*) - COUNT(event_ts) AS null_event_ts,
                COUNT(*) - COUNT(metric) AS null_metric,
                COUNT(*) - COUNT(url) AS null_url,
                COUNT(*) - COUNT(tag) AS null_tag,
                SUM(CASE WHEN url = '' THEN 1 ELSE 0 END) AS empty_urls,
                SUM(CASE WHEN tag = '' THEN 1 ELSE 0 END) AS empty_tags,
                SUM(row_id) AS sum_row_id,
                SUM(event_ts) AS sum_event_ts,
                SUM(metric) AS sum_metric,
                SUM(const_code) AS sum_const_code,
                SUM(bucket_id) AS sum_bucket_id,
                SUM(CASE WHEN is_active THEN 1 ELSE 0 END) AS active_cnt
            FROM read_vortex('{sql_path}')
            """
        ).fetchone()

        assert agg[0] == ROW_COUNT
        assert agg[1] == summary["null_counts"]["row_id"]
        assert agg[2] == summary["null_counts"]["event_ts"]
        assert agg[3] == summary["null_counts"]["metric"]
        assert agg[4] == summary["null_counts"]["url"]
        assert agg[5] == summary["null_counts"]["tag"]
        assert agg[6] == summary["empty_url_count"]
        assert agg[7] == summary["empty_tag_count"]
        assert agg[8] == summary["sum_row_id"]
        assert agg[9] == summary["sum_event_ts"]
        assert math.isclose(agg[10], summary["sum_metric"], rel_tol=0.0, abs_tol=1e-6)
        assert agg[11] == summary["sum_const_code"]
        assert agg[12] == summary["sum_bucket_id"]
        assert agg[13] == summary["true_active_count"]

        # 4. Storage stats record storage_backend='vortex' & active io_transport tier
        stats = tenzza.storage_stats(conn)
        assert tuple(stats.keys()) == EXPECTED_STORAGE_STATS_COLUMNS
        assert stats["storage_backend"] == "vortex"
        assert stats["io_transport"] in {"pread", "io_uring", "gds"}
        assert stats["rg_loaded"] >= 1
        assert stats["compressed_segs_loaded"] >= len(COLUMN_SPEC)


def test_read_vortex_fails_closed_on_corrupted_future_and_truncated_files(tmp_path: Path):
    golden = FIXTURE_PATH.read_bytes()

    # 1. Corrupted leading magic
    bad_head = tmp_path / "bad_head_magic.vortex"
    bad_head.write_bytes(b"NOPE" + golden[4:])

    # 2. Corrupted trailing magic
    bad_tail = tmp_path / "bad_tail_magic.vortex"
    bad_tail.write_bytes(golden[:-4] + b"NOPE")

    # 3. Future VTXF footer version (version = 99)
    future_ver = tmp_path / "future_version.vortex"
    _, ps_len = struct.unpack_from("<HH", golden, len(golden) - 8)
    future_ver.write_bytes(golden[:-8] + struct.pack("<HH", 99, ps_len) + b"VTXF")

    # 4. Truncated file (too small)
    tiny_trunc = tmp_path / "truncated_tiny.vortex"
    tiny_trunc.write_bytes(b"VTXF\x00\x01")

    # 5. Truncated payload with valid VTXF magic + bogus postscript_len
    trunc_ps = tmp_path / "truncated_postscript.vortex"
    trunc_ps.write_bytes(b"VTXF" + b"\x00" * 32 + struct.pack("<HH", 1, 5000) + b"VTXF")

    # 6. Corrupted FlatBuffer postscript bytes inside valid length bounds
    corrupt_fb = tmp_path / "corrupt_postscript_fb.vortex"
    corrupt_fb.write_bytes(
        golden[: len(golden) - 8 - ps_len]
        + (b"\xff" * ps_len)
        + golden[len(golden) - 8 :]
    )

    with tenzza.connect(mode="duckdb", cpu_threads=4) as conn:
        for bad_path in (bad_head, bad_tail, future_ver, tiny_trunc, trunc_ps, corrupt_fb):
            sql_path = _quote_sql_path(bad_path)
            with pytest.raises(duckdb.Error, match="UNSUPPORTED_VORTEX_LAYOUT"):
                conn.execute(f"SELECT * FROM read_vortex('{sql_path}')").fetchall()


def test_storage_stats_nine_column_schema_and_cli_show_status_merge():
    sql_path = _quote_sql_path(FIXTURE_PATH)

    # 1. Verify exact 9-column schema and non-mutation of 26-column tenzza_status()
    with tenzza.connect(mode="duckdb", cpu_threads=4) as conn:
        res = conn.execute("SELECT * FROM tenzza_storage_stats()")
        cols = tuple(desc[0] for desc in res.description)
        rows = res.fetchall()
        assert cols == EXPECTED_STORAGE_STATS_COLUMNS
        assert len(rows) == 1

        st_before = tenzza.status(conn)
        assert len(st_before) == 26
        assert "physical_variant" in st_before
        stats = tenzza.storage_stats(conn)
        st_after = tenzza.status(conn)
        assert st_before == st_after
        assert tuple(stats.keys()) == EXPECTED_STORAGE_STATS_COLUMNS
        assert stats["storage_backend"] == "duckdb"
        assert stats["io_transport"] == "pread"

    # 2. Verify CLI `sql --show-status` merges storage_backend, io_transport, rg_pruned, rg_loaded
    cli_vortex = _run_cli(
        "sql",
        "--mode",
        "duckdb",
        "--cpu-threads",
        "4",
        "--show-status",
        "--format",
        "json",
        "--query",
        f"SELECT COUNT(*) AS cnt, SUM(const_code) AS total FROM read_vortex('{sql_path}')",
    )
    assert cli_vortex.returncode == 0, cli_vortex.stderr
    assert json.loads(cli_vortex.stdout) == [{"cnt": ROW_COUNT, "total": ROW_COUNT * 42}]
    stderr_lines = [line.strip() for line in cli_vortex.stderr.splitlines() if line.strip()]
    assert stderr_lines, f"expected JSON status on stderr, got: {cli_vortex.stderr!r}"
    status_json = json.loads(stderr_lines[-1])
    assert status_json["storage_backend"] == "vortex"
    assert status_json["io_transport"] in {"pread", "io_uring", "gds"}
    assert status_json["rg_pruned"] == 0
    assert status_json["rg_loaded"] >= 1
    assert status_json["selected_engine"] == "duckdb"

    # 3. Verify default non-Vortex CLI query also includes the 4 storage telemetry keys
    cli_duck = _run_cli(
        "sql",
        "--mode",
        "duckdb",
        "--cpu-threads",
        "4",
        "--show-status",
        "--format",
        "json",
        "--query",
        "SELECT 7 AS v",
    )
    assert cli_duck.returncode == 0, cli_duck.stderr
    assert json.loads(cli_duck.stdout) == [{"v": 7}]
    duck_status = json.loads(
        [line.strip() for line in cli_duck.stderr.splitlines() if line.strip()][-1]
    )
    assert duck_status["storage_backend"] == "duckdb"
    assert duck_status["io_transport"] == "pread"
    assert "rg_pruned" in duck_status
    assert "rg_loaded" in duck_status


def test_storage_stats_multi_connection_isolation(tmp_path: Path):
    """Concurrent connections must keep their own connection-local storage_stats() state."""
    sql_path = _quote_sql_path(FIXTURE_PATH)

    # Also test a direct duckdb.connect() (with bounded threads <= 8) loading the extension,
    # alongside two separate tenzza.connect() instances running concurrently.
    db_file = tmp_path / "plain.duckdb"
    setup_con = duckdb.connect(str(db_file), config={"threads": "4"})
    try:
        setup_con.execute("CREATE TABLE plain_t AS SELECT i AS k FROM range(128) t(i)")
        setup_con.execute("CHECKPOINT")
    finally:
        setup_con.close()

    barrier = threading.Barrier(2)
    results: dict[str, list[dict[str, object]]] = {"vortex": [], "duckdb": []}

    def worker_vortex() -> None:
        with tenzza.connect(mode="duckdb", cpu_threads=4) as conn_v:
            barrier.wait(timeout=15.0)
            for _ in range(12):
                cnt = conn_v.execute(
                    f"SELECT COUNT(*) FROM read_vortex('{sql_path}')"
                ).fetchone()[0]
                assert cnt == ROW_COUNT
                results["vortex"].append(tenzza.storage_stats(conn_v))

    def worker_duckdb() -> None:
        with tenzza.connect(db_file, mode="duckdb", read_only=True, cpu_threads=4) as conn_d:
            barrier.wait(timeout=15.0)
            for _ in range(12):
                cnt = conn_d.execute("SELECT COUNT(*) FROM plain_t").fetchone()[0]
                assert cnt == 128
                results["duckdb"].append(tenzza.storage_stats(conn_d))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_v = pool.submit(worker_vortex)
        f_d = pool.submit(worker_duckdb)
        f_v.result()
        f_d.result()

    assert len(results["vortex"]) == 12
    assert len(results["duckdb"]) == 12
    for snap in results["vortex"]:
        assert snap["storage_backend"] == "vortex"
        assert snap["io_transport"] in {"pread", "io_uring", "gds"}
        assert snap["rg_loaded"] == 1
        assert snap["compressed_segs_loaded"] == len(COLUMN_SPEC)
    for snap in results["duckdb"]:
        assert snap["storage_backend"] == "duckdb"
        assert snap["io_transport"] == "pread"
        assert snap["rg_loaded"] == 0
        assert snap["compressed_segs_loaded"] == 0


def test_vortex_forced_pread_transport_env(monkeypatch: pytest.MonkeyPatch):
    """Forcing TENZZA_IO_TRANSPORT=pread must strictly select pread."""
    monkeypatch.setenv("TENZZA_IO_TRANSPORT", "pread")
    sql_path = _quote_sql_path(FIXTURE_PATH)
    with tenzza.connect(mode="duckdb", device="cpu", cpu_threads=4) as conn:
        cnt = conn.execute(f"SELECT COUNT(*) FROM read_vortex('{sql_path}')").fetchone()[0]
        assert cnt == ROW_COUNT
        stats = tenzza.storage_stats(conn)
        assert stats["storage_backend"] == "vortex"
        assert stats["io_transport"] == "pread"
