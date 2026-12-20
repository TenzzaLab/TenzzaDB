"""Tests for W1A-2 zero-decompression storage adapters and Zero-Ingest Parquet load mode."""

from __future__ import annotations

import os
import pathlib
import re
import socket
import subprocess
import sys
import time

import duckdb
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
CLICKBENCH_DIR = PROJECT_ROOT / "benchmarks" / "clickbench"
EXT_BUILD_DIR = PROJECT_ROOT / "extension" / "build"


def _find_storage_adapters_test_binary() -> pathlib.Path | None:
    if not EXT_BUILD_DIR.is_dir():
        return None
    for candidate in sorted(EXT_BUILD_DIR.rglob("tenzza_storage_adapters_test")):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _find_built_extension() -> pathlib.Path | None:
    if not EXT_BUILD_DIR.is_dir():
        return None
    for candidate in sorted(EXT_BUILD_DIR.rglob("tenzza.duckdb_extension")):
        if candidate.is_file():
            return candidate
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_check(env: dict[str, str], cwd: pathlib.Path, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        proc = subprocess.run(
            [str(CLICKBENCH_DIR / "check")],
            cwd=str(cwd),
            env=env,
            capture_output=True,
        )
        if proc.returncode == 0:
            return
        time.sleep(0.05)
    log_path = pathlib.Path(env["BENCH_TENZZA_LOGFILE"])
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    raise AssertionError(f"./check did not pass within {timeout_s}s; server.log:\n{log_txt}")


def test_cpp_storage_adapters_unit_suite():
    """Run tenzza_storage_adapters_test covering AsyncIoTransport, ParquetDirectAdapter, and DuckDBSegmentAdapter."""
    binary = _find_storage_adapters_test_binary()
    if binary is None:
        pytest.skip("tenzza_storage_adapters_test binary not built under extension/build")

    proc = subprocess.run(
        [str(binary)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"tenzza_storage_adapters_test failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "[PASS] AsyncIoTransport" in proc.stdout
    assert "[PASS] ParquetBindEligibilityCheck" in proc.stdout
    assert "[PASS] ParquetDirectAdapter" in proc.stdout
    assert "[PASS] DuckDBSegmentAdapter" in proc.stdout
    assert "ALL STORAGE ADAPTER TESTS PASSED." in proc.stdout


def test_loadable_extension_resolves_parquet_and_storage_symbols():
    """Verify tenzza.duckdb_extension loads cleanly in Python DuckDB 1.3.0 with zero missing symbols."""
    ext_path = _find_built_extension()
    if ext_path is None:
        pytest.skip("tenzza.duckdb_extension not built under extension/build")

    import tenzza

    con = tenzza.connect(
        ":memory:",
        mode="auto",
        device="cpu",
        cpu_threads=4,
        extension_path=ext_path,
    )
    try:
        row = con.execute("SELECT 42").fetchone()
        assert row == (42,)
        stats_row = con.execute("SELECT * FROM tenzza_storage_stats()").fetchone()
        assert stats_row is not None
    finally:
        con.close()


def test_load_parquet_sql_contract():
    sql_path = CLICKBENCH_DIR / "load_parquet.sql"
    assert sql_path.is_file(), "benchmarks/clickbench/load_parquet.sql must exist"
    text = sql_path.read_text(encoding="utf-8")
    assert "CREATE OR REPLACE VIEW hits AS" in text
    assert "read_parquet('hits.parquet')" in text
    assert b"\r\n" not in sql_path.read_bytes()

    load_script = CLICKBENCH_DIR / "load"
    assert load_script.is_file() and os.access(load_script, os.X_OK)
    assert b"\r\n" not in load_script.read_bytes()


def test_clickbench_zero_ingest_parquet_mode_fast_load_and_parity(tmp_path):
    """Verify BENCH_TENZZA_STORAGE_MODE=parquet creates a <1 MB catalog view in <1.0s with exact SQL parity."""
    num_rows = 20000
    parquet_path = tmp_path / "hits.parquet"
    db_path = tmp_path / "hits.db"
    pid_path = tmp_path / "server.pid"
    log_path = tmp_path / "server.log"
    port = _pick_free_port()

    # Build a bounded temp Parquet dataset using DuckDB with bounded CPU threads.
    gen_con = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        escaped_pq = str(parquet_path).replace("'", "''")
        gen_con.execute(
            f"""
            COPY (
                SELECT
                    CAST(i AS BIGINT) AS id,
                    CAST((i * 17) % 1000 AS INTEGER) AS metric,
                    CASE WHEN i % 10 = 0 THEN NULL ELSE CAST(i % 25 AS INTEGER) END AS grp_id,
                    'cat_' || CAST(i % 12 AS VARCHAR) AS label
                FROM range(0, {num_rows}) AS t(i)
            ) TO '{escaped_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 5000);
            """
        )
        expected_agg = gen_con.execute(
            f"SELECT COUNT(*), SUM(metric), COUNT(grp_id), SUM(grp_id) FROM read_parquet('{escaped_pq}')"
        ).fetchone()
        expected_grouped = gen_con.execute(
            f"SELECT label, COUNT(*) AS c, SUM(metric) AS s "
            f"FROM read_parquet('{escaped_pq}') GROUP BY label ORDER BY label ASC"
        ).fetchall()
    finally:
        gen_con.close()

    assert parquet_path.is_file() and parquet_path.stat().st_size > 0

    env = os.environ.copy()
    env["BENCH_TENZZA_PORT"] = str(port)
    env["BENCH_TENZZA_DB"] = str(db_path)
    env["BENCH_TENZZA_PARQUET"] = str(parquet_path)
    env["BENCH_TENZZA_PIDFILE"] = str(pid_path)
    env["BENCH_TENZZA_LOGFILE"] = str(log_path)
    env["BENCH_TENZZA_STORAGE_MODE"] = "parquet"
    env["TENZZA_PYTHON"] = sys.executable
    env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["RANDOM_SKIP_SYNC"] = "1"

    def run_script(name: str, *, stdin_sql: str | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(CLICKBENCH_DIR / name)],
            input=stdin_sql,
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=check,
            timeout=120,
        )

    try:
        # Start server before ./load (matches ClickBench drop-in contract).
        run_script("start")
        _wait_check(env, tmp_path)

        t0 = time.perf_counter()
        load_res = run_script("load")
        wall_elapsed = time.perf_counter() - t0
        assert "Load (server-reported):" in load_res.stdout

        m = re.search(r"Load \(server-reported\):\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)s", load_res.stdout)
        assert m is not None, f"unexpected load stdout: {load_res.stdout!r}"
        server_load_s = float(m.group(1))
        assert server_load_s < 1.0, f"Zero-Ingest Parquet server load_time too slow: {server_load_s:.4f}s"
        assert wall_elapsed < 1.0, f"Zero-Ingest Parquet wall load_time too slow: {wall_elapsed:.4f}s"

        # Catalog DB must stay tiny (< 1 MB) with only the view definition (zero Parquet re-encoding).
        assert db_path.is_file()
        assert db_path.stat().st_size < 1024 * 1024, (
            f"Zero-Ingest Parquet catalog DB unexpectedly large: {db_path.stat().st_size} bytes"
        )

        # Verify hits is a VIEW backed by read_parquet, not an ingested base table.
        meta_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
        try:
            views = meta_con.execute(
                "SELECT view_name, sql FROM duckdb_views() WHERE NOT internal AND view_name = 'hits'"
            ).fetchall()
            tables = meta_con.execute(
                "SELECT table_name FROM duckdb_tables() WHERE NOT internal AND table_name = 'hits'"
            ).fetchall()
            assert len(views) == 1 and "read_parquet" in views[0][1]
            assert len(tables) == 0
        finally:
            meta_con.close()

        # Verify exact SQL row-count and sum parity via live ./query!
        q_agg = run_script(
            "query",
            stdin_sql="SELECT COUNT(*), SUM(metric), COUNT(grp_id), SUM(grp_id) FROM hits;\n",
        )
        got_agg = tuple(int(cell) for cell in q_agg.stdout.strip().split("\t"))
        assert got_agg == expected_agg, f"aggregate parity mismatch: {got_agg} != {expected_agg}"

        q_grp = run_script(
            "query",
            stdin_sql="SELECT label, COUNT(*) AS c, SUM(metric) AS s FROM hits GROUP BY label ORDER BY label ASC;\n",
        )
        got_grouped = [
            (parts[0], int(parts[1]), int(parts[2]))
            for line in q_grp.stdout.splitlines()
            if line.strip()
            for parts in [line.split("\t")]
        ]
        assert got_grouped == expected_grouped, (
            f"grouped parity mismatch: {got_grouped} != {expected_grouped}"
        )

        # Idempotent reload must not rebuild DB_PATH.
        st_before = db_path.stat()
        reload_res = run_script("load")
        assert "Load (server-reported):" in reload_res.stdout
        st_after = db_path.stat()
        assert st_after.st_ino == st_before.st_ino
        assert st_after.st_mtime_ns == st_before.st_mtime_ns

        # Also verify BENCH_TENZZA_ZERO_INGEST_PARQUET=1 starts server automatically if stopped.
        run_script("stop")
        env_alt = dict(env)
        env_alt.pop("BENCH_TENZZA_STORAGE_MODE", None)
        env_alt["BENCH_TENZZA_ZERO_INGEST_PARQUET"] = "1"
        alt_db = tmp_path / "hits_alt.db"
        env_alt["BENCH_TENZZA_DB"] = str(alt_db)
        alt_load = subprocess.run(
            [str(CLICKBENCH_DIR / "load")],
            cwd=str(tmp_path),
            env=env_alt,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        assert "Load (server-reported):" in alt_load.stdout
        assert alt_db.is_file() and alt_db.stat().st_size < 1024 * 1024
        q_cnt = subprocess.run(
            [str(CLICKBENCH_DIR / "query")],
            input="SELECT COUNT(*) FROM hits;\n",
            cwd=str(tmp_path),
            env=env_alt,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert int(q_cnt.stdout.strip()) == num_rows
    finally:
        run_script("stop", check=False)
