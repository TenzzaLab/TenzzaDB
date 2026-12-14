# SPDX-License-Identifier: Apache-2.0
"""Tests for Zero-GIL C++ HTTP/TSV server (`tenzza_http_server`) and GPU concurrency pool."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

import duckdb
import pytest

import tqex

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_BIN = REPO_ROOT / "native" / "server" / "build" / "tenzza_http_server"
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"
EXTENSION_PATH = (
    REPO_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)


class TqexArenaPoolStats(ctypes.Structure):
    _fields_ = [
        ("total_slots", ctypes.c_uint32),
        ("fast_slots", ctypes.c_uint32),
        ("heavy_slots", ctypes.c_uint32),
        ("active_fast_slots", ctypes.c_uint32),
        ("active_heavy_slots", ctypes.c_uint32),
        ("max_concurrent_active", ctypes.c_uint32),
        ("fast_acquires", ctypes.c_uint64),
        ("heavy_acquires", ctypes.c_uint64),
        ("fast_wait_ns", ctypes.c_uint64),
        ("heavy_wait_ns", ctypes.c_uint64),
        ("dynamic_borrow_bytes", ctypes.c_uint64),
        ("dynamic_borrow_peak_bytes", ctypes.c_uint64),
        ("single_flight_coalesced", ctypes.c_uint64),
    ]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        method=method,
        headers=headers or {},
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, hdrs, exc.read()


def _wait_health(port: int, proc: subprocess.Popen[bytes], timeout_s: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise AssertionError(
                f"tenzza_http_server exited early ({proc.returncode}): "
                f"stdout={out.decode('utf-8', 'replace')} stderr={err.decode('utf-8', 'replace')}"
            )
        try:
            code, _, body = _http_request(port, "GET", "/health", timeout=2.0)
            if code == 200:
                return json.loads(body.decode("utf-8"))
        except Exception:
            time.sleep(0.05)
    raise AssertionError("tenzza_http_server did not become healthy before timeout")


def _stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _start_cpp_server(
    port: int,
    db_path: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.Popen[bytes]:
    if not SERVER_BIN.is_file():
        pytest.skip(f"tenzza_http_server not built at {SERVER_BIN}")
    env = os.environ.copy()
    env.update(
        {
            "TQEX_PROJECT_ROOT": str(REPO_ROOT),
            "TQEX_DUCKDB_EXTENSION": str(EXTENSION_PATH),
            "BENCH_TQEX_HOST": "127.0.0.1",
            "BENCH_TQEX_PORT": str(port),
            "BENCH_TQEX_DB": str(db_path),
            "BENCH_TQEX_THREADS": "4",
            "BENCH_TQEX_MODE": "auto",
            "BENCH_TQEX_READ_ONLY": "1",
        }
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.Popen(
        [str(SERVER_BIN)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _create_synthetic_db(db_path: Path, num_rows: int = 220_000) -> None:
    conn = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        conn.execute(
            f"""
            CREATE TABLE events AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(
                    CASE
                        WHEN (i % 100) < 30 THEN 0
                        WHEN (i % 100) < 55 THEN 1
                        WHEN (i % 100) < 75 THEN 2
                        WHEN (i % 100) < 90 THEN 3
                        ELSE 4
                    END AS INTEGER
                ) AS grp,
                CAST((i * 13) % 1000 AS BIGINT) AS metric,
                CASE WHEN i % 10 = 0 THEN NULL ELSE 'item_' || CAST(i % 64 AS VARCHAR) END AS tag
            FROM range({num_rows}) t(i)
            """
        )
        conn.execute("CHECKPOINT")
    finally:
        conn.close()


def _probe_arena_pool_stats() -> tuple[ctypes.CDLL, object] | None:
    if not FAST_GPU_LIB.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(FAST_GPU_LIB))
        fn = getattr(lib, "tqex_gpu_arena_pool_stats_v1", None)
        if fn is None:
            return None
        fn.argtypes = [ctypes.POINTER(TqexArenaPoolStats)]
        fn.restype = ctypes.c_int
        return lib, fn
    except OSError:
        return None


def test_cpp_server_protocol_parity_and_lifecycle(tmp_path: Path):
    db_path = tmp_path / "parity.duckdb"
    pq_path = tmp_path / "parity.parquet"
    port = _pick_free_port()

    proc = _start_cpp_server(port, db_path, extra_env={"BENCH_TQEX_MODE": "duckdb", "BENCH_TQEX_DEVICE": "cpu"})
    try:
        # /health must return 200 immediately even before db_path exists.
        health = _wait_health(port, proc)
        assert health["status"] == "ok"
        assert health["server"] == "cpp"
        assert health["runtime_mode"] == "FAST_ONLY"

        # Now create the database and trigger /load.
        conn = duckdb.connect(str(db_path), config={"threads": "4"})
        try:
            conn.execute(
                """
                CREATE TABLE types_t AS
                SELECT
                    1 AS i_val,
                    CAST(NULL AS INTEGER) AS null_val,
                    TRUE AS b_true,
                    FALSE AS b_false,
                    CAST(3.5 AS DOUBLE) AS d_val,
                    CAST('NaN' AS DOUBLE) AS d_nan,
                    CAST('inf' AS DOUBLE) AS d_inf,
                    CAST('-inf' AS DOUBLE) AS d_ninf,
                    CAST(12.34 AS DECIMAL(10, 2)) AS dec_val,
                    DATE '2026-12-07' AS dt_val,
                    TIMESTAMP '2026-12-07 08:30:00' AS ts_val,
                    'a\tb\nc\\d' AS esc_str
                """
            )
            conn.execute("CHECKPOINT")
        finally:
            conn.close()

        code, _, body = _http_request(port, "POST", "/load", body=b"")
        assert code == 200, body
        load_payload = json.loads(body.decode("utf-8"))
        assert load_payload["status"] == "ok"
        assert float(load_payload["elapsed"]) >= 0.0

        # /data-size reports exact .duckdb file size.
        code, _, body = _http_request(port, "GET", "/data-size")
        assert code == 200
        assert json.loads(body.decode("utf-8"))["bytes"] == db_path.stat().st_size

        # TSV mode via Accept: text/tab-separated-values + X-TQEX-Elapsed header.
        code, hdrs, body = _http_request(
            port,
            "POST",
            "/query",
            body=b"SELECT * FROM types_t",
            headers={
                "Content-Type": "text/plain; charset=utf-8",
                "Accept": "text/tab-separated-values",
            },
        )
        assert code == 200, body
        assert "x-tqex-elapsed" in hdrs and float(hdrs["x-tqex-elapsed"]) >= 0.0
        tsv_line = body.decode("utf-8").rstrip("\n")
        assert tsv_line == (
            "1\tNULL\ttrue\tfalse\t3.5\tNaN\tinf\t-inf\t12.34\t"
            "2026-12-07\t2026-12-07 08:30:00\ta\\tb\\nc\\\\d"
        )

        # JSON body {"sql": "..."} + JSON response parity.
        code, hdrs, body = _http_request(
            port,
            "POST",
            "/query?format=json",
            body=json.dumps({"sql": "SELECT i_val, dec_val FROM types_t"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert code == 200, body
        assert "x-tqex-elapsed" in hdrs
        jres = json.loads(body.decode("utf-8"))
        assert jres["columns"] == ["i_val", "dec_val"]
        assert jres["rows"] == [[1, "12.34"]]
        assert jres["output"] == "1\t12.34"

        # SQL error returns 400/500 JSON cleanly without crashing server.
        code, _, body = _http_request(
            port,
            "POST",
            "/query",
            body=b"SELECT * FROM nonexistent_table_xyz",
            headers={"Content-Type": "text/plain", "Accept": "text/tab-separated-values"},
        )
        assert code in (400, 500)
        assert "error" in json.loads(body.decode("utf-8"))

        # Server remains healthy after SQL error.
        code, _, body = _http_request(
            port,
            "POST",
            "/query",
            body=b"SELECT 42",
            headers={"Content-Type": "text/plain", "Accept": "text/tab-separated-values"},
        )
        assert code == 200
        assert body.decode("utf-8").strip() == "42"
    finally:
        _stop_server(proc)
    assert proc.returncode == 0

    # Verify Zero-Ingest Parquet view catalog /data-size includes parquet bytes.
    view_db = tmp_path / "view_catalog.duckdb"
    conn = duckdb.connect(str(view_db), config={"threads": "4"})
    try:
        conn.execute(f"COPY (SELECT i AS id FROM range(10000) t(i)) TO '{pq_path}' (FORMAT PARQUET)")
        conn.execute(f"CREATE VIEW hits_view AS SELECT * FROM read_parquet('{pq_path}')")
        conn.execute("CHECKPOINT")
    finally:
        conn.close()

    port2 = _pick_free_port()
    proc2 = _start_cpp_server(
        port2,
        view_db,
        extra_env={
            "BENCH_TQEX_PARQUET": str(pq_path),
            "BENCH_TQEX_STORAGE_MODE": "parquet",
            "BENCH_TQEX_MODE": "duckdb",
            "BENCH_TQEX_DEVICE": "cpu",
        },
    )
    try:
        _wait_health(port2, proc2)
        code, _, body = _http_request(port2, "GET", "/data-size")
        assert code == 200
        reported = json.loads(body.decode("utf-8"))["bytes"]
        assert reported == view_db.stat().st_size + pq_path.stat().st_size
    finally:
        _stop_server(proc2)


def test_cpp_server_10_connection_concurrent_stress_and_fast_only(tmp_path: Path):
    db_path = tmp_path / "stress.duckdb"
    _create_synthetic_db(db_path, num_rows=220_000)

    # Compute exact DuckDB CPU oracle answers first.
    queries = [
        "SELECT COUNT(*) FROM events",
        "SELECT SUM(metric) FROM events",
        "SELECT grp, COUNT(*) FROM events GROUP BY grp ORDER BY COUNT(*) DESC LIMIT 5",
        "SELECT MIN(metric), MAX(metric) FROM events",
        "SELECT COUNT(DISTINCT id) FROM events",
    ]
    oracle_conn = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected_tsv: list[str] = []
        for sql in queries:
            rows = oracle_conn.execute(sql).fetchall()
            lines = ["\t".join("NULL" if v is None else str(v) for v in row) for row in rows]
            expected_tsv.append("\n".join(lines))
    finally:
        oracle_conn.close()

    port = _pick_free_port()
    proc = _start_cpp_server(port, db_path, extra_env={"BENCH_TQEX_WORKERS": "16"})
    try:
        _wait_health(port, proc)
        code, _, body = _http_request(port, "POST", "/load", body=b"")
        assert code == 200, body

        def _worker(worker_id: int) -> list[float]:
            latencies: list[float] = []
            for step in range(8):
                q_idx = (worker_id + step) % len(queries)
                t0 = time.perf_counter()
                rc, hdrs, raw = _http_request(
                    port,
                    "POST",
                    "/query",
                    body=queries[q_idx].encode("utf-8"),
                    headers={
                        "Content-Type": "text/plain; charset=utf-8",
                        "Accept": "text/tab-separated-values",
                    },
                )
                assert rc == 200, f"worker={worker_id} step={step} rc={rc} body={raw!r}"
                assert "x-tqex-elapsed" in hdrs
                assert raw.decode("utf-8").strip() == expected_tsv[q_idx]
                latencies.append(time.perf_counter() - t0)
            return latencies

        # Fire 10 concurrent HTTP worker connections (80 total queries).
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(_worker, i) for i in range(10)]
            all_lat = [lat for fut in futs for lat in fut.result()]
        assert len(all_lat) == 80

        # Confirm server stayed in FAST_ONLY mode (never loaded libtqex_libtorch.so).
        code, _, status_raw = _http_request(port, "GET", "/status")
        assert code == 200
        status = json.loads(status_raw.decode("utf-8"))
        assert status["server"] == "cpp"
        assert status["runtime_mode"] == "FAST_ONLY"
    finally:
        _stop_server(proc)
    assert proc.returncode == 0


def test_gpu_concurrency_scaling_antihol_and_race_free_storage_stats(tmp_path: Path):
    db_path = tmp_path / "pool_scaling.duckdb"
    _create_synthetic_db(db_path, num_rows=250_000)

    # 1. Verify race-free concurrent tqex_storage_stats() across 4 concurrent sessions.
    with tqex.connect(str(db_path), mode="auto", cpu_threads=4, read_only=True) as root_conn:
        def _conn_worker(idx: int) -> dict:
            cur = root_conn.cursor()
            try:
                val = cur.execute(f"SELECT COUNT(*) FROM events WHERE grp = {idx % 5}").fetchone()[0]
                assert val > 0
                row = cur.execute("SELECT * FROM tqex_storage_stats()").fetchone()
                cols = [d[0] for d in cur.description]
                return dict(zip(cols, row))
            finally:
                cur.close()

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [fut.result() for fut in [pool.submit(_conn_worker, i) for i in range(8)]]
    assert len(results) == 8
    for stats in results:
        assert "rg_pruned" in stats
        assert "rg_loaded" in stats
        assert "resident_bytes" in stats

    # 2. If ScratchArenaPool (W1A-5) is linked into libtqex_rocm_fast.so, exercise
    #    8-way concurrent GPU scaling and Anti-HOL Fast Lane P99 isolation.
    probe = _probe_arena_pool_stats()
    if probe is None:
        return
    _, stats_fn = probe
    before = TqexArenaPoolStats()
    assert stats_fn(ctypes.byref(before)) == 0
    assert before.total_slots >= 4
    assert before.fast_slots >= 2

    port = _pick_free_port()
    proc = _start_cpp_server(port, db_path, extra_env={"BENCH_TQEX_WORKERS": "16"})
    try:
        _wait_health(port, proc)
        assert _http_request(port, "POST", "/load", body=b"")[0] == 200
        fast_sql = b"SELECT COUNT(*) FROM events WHERE grp = 3"
        heavy_sql = b"SELECT tag, COUNT(*), SUM(metric) FROM events WHERE tag IS NOT NULL GROUP BY tag ORDER BY COUNT(*) DESC LIMIT 20"

        # Warm caches once.
        for sql in (fast_sql, heavy_sql):
            assert _http_request(port, "POST", "/query", body=sql, headers={"Accept": "text/tab-separated-values"})[0] == 200

        # Measure serialized baseline QPS (1 connection, 32 fast queries).
        t0 = time.perf_counter()
        for _ in range(32):
            rc, _, _ = _http_request(port, "POST", "/query", body=fast_sql, headers={"Accept": "text/tab-separated-values"})
            assert rc == 200
        serial_qps = 32.0 / max(1e-6, time.perf_counter() - t0)

        # Measure 8-way concurrent QPS + Anti-HOL Fast Lane latency under concurrent Heavy Lane queries.
        fast_lats: list[float] = []

        def _fast_burst() -> list[float]:
            out: list[float] = []
            for _ in range(12):
                st = time.perf_counter()
                rc, _, _ = _http_request(port, "POST", "/query", body=fast_sql, headers={"Accept": "text/tab-separated-values"})
                assert rc == 200
                out.append(time.perf_counter() - st)
            return out

        def _heavy_burst() -> int:
            for _ in range(6):
                rc, _, _ = _http_request(port, "POST", "/query", body=heavy_sql, headers={"Accept": "text/tab-separated-values"})
                assert rc == 200
            return 6

        t1 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=10) as pool:
            heavy_futs = [pool.submit(_heavy_burst) for _ in range(2)]
            fast_futs = [pool.submit(_fast_burst) for _ in range(8)]
            for fut in fast_futs:
                fast_lats.extend(fut.result())
            for fut in heavy_futs:
                assert fut.result() == 6
        concurrent_elapsed = max(1e-6, time.perf_counter() - t1)
        concurrent_qps = (8 * 12 + 2 * 6) / concurrent_elapsed
        p99_ms = statistics.quantiles(fast_lats, n=100)[-1] * 1000.0
        assert concurrent_qps >= serial_qps * 1.5, (
            f"expected concurrent QPS scaling: concurrent={concurrent_qps:.1f} vs serial={serial_qps:.1f}"
        )
        assert p99_ms < 500.0, f"Fast Lane P99 latency too high under Heavy Lane load: {p99_ms:.2f} ms"
    finally:
        _stop_server(proc)
