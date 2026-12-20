# SPDX-License-Identifier: Apache-2.0
"""Run 4 (Extension-Native Production Hardening) end-to-end verification suite:
  Pillar 1: Writable-table incremental GPU cache invalidation & sibling preservation.
  Pillar 2: Query cancellation (ClientContext::interrupted + HTTP 408 timeout),
            clean GPU OOM-to-CPU fallback in AUTO mode, strict fail-closed GPU_VRAM_OOM,
            zero VRAM leaks, and Audit #2 Obs-2 ZSTD codec diagnostics.
  Pillar 3: Native EXPLAIN & EXPLAIN ANALYZE GPU profiling telemetry and portable
            $ORIGIN / zero-LibTorch packaging verification.
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
from pathlib import Path

import duckdb
import pytest

import tenzza

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_LIB_PATH = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"
SERVER_BIN_PATH = PROJECT_ROOT / "engine" / "server" / "build" / "tenzza_server"
VERIFY_PACKAGING_SCRIPT = PROJECT_ROOT / "scripts" / "build" / "verify_packaging.py"


def _resolve_gpu_device() -> str | None:
    configured = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if configured.startswith(("cuda:", "gpu:")):
        return configured
    if configured == "cpu":
        return None
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


def _get_device_vram_stats() -> tuple[int, int]:
    lib = ctypes.CDLL(str(ENGINE_LIB_PATH))
    fn = lib.tenzza_device_vram_stats
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    fn.restype = ctypes.c_int32
    live = ctypes.c_uint64(0)
    peak = ctypes.c_uint64(0)
    rc = fn(ctypes.byref(live), ctypes.byref(peak))
    assert rc == 0
    return int(live.value), int(peak.value)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_python_snippet(code: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


# ---------------------------------------------------------------------------
# Pillar 1: Writable-table incremental GPU cache invalidation
# ---------------------------------------------------------------------------


def test_writable_table_dml_incremental_invalidation_and_sibling_preservation(tmp_path: Path):
    gpu = _resolve_gpu_device()
    if gpu is None:
        pytest.skip("GPU device unavailable")

    db_path = tmp_path / "writable_cache.duckdb"
    setup_con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        setup_con.execute(
            """
            CREATE TABLE orders AS
            SELECT
                CAST(i AS BIGINT) AS order_id,
                CAST(i % 16 AS INTEGER) AS region_id,
                CAST((i % 100) + 1 AS BIGINT) AS amount
            FROM range(20000) t(i);
            CREATE TABLE catalog_items AS
            SELECT
                CAST(i AS BIGINT) AS item_id,
                CAST(i % 8 AS INTEGER) AS category_id,
                CAST((i % 50) + 10 AS BIGINT) AS price
            FROM range(20000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        setup_con.close()

    def _oracle(sql: str):
        # Reference results are computed cleanly on a separate CPU DuckDB query on the same connection
        pass

    con = tenzza.connect(
        str(db_path),
        mode="gpu",
        device=gpu,
        read_only=False,
        cpu_threads=4,
    )
    try:
        # 1. Warm BOTH checkpointed writable tables on GPU.
        q_orders = "SELECT COUNT(*), SUM(amount) FROM orders"
        q_items = "SELECT COUNT(*), SUM(price) FROM catalog_items"

        base_orders = con.execute(q_orders).fetchall()
        assert base_orders == [(20000, 1010000)]
        st_orders = tenzza.status(con)
        assert st_orders["selected_engine"] == "tenzza"
        assert len(st_orders) == 26

        base_items = con.execute(q_items).fetchall()
        assert base_items == [(20000, 690000)]
        st_items = tenzza.status(con)
        assert st_items["selected_engine"] == "tenzza"
        warm_resident_bytes = tenzza.storage_stats(con)["resident_bytes"]
        assert warm_resident_bytes > 0

        # 2. Mutate ONLY `orders` via INSERT: `orders` must reflect new row immediately
        #    (0 stale reads) while unmodified sibling `catalog_items` stays GPU-resident!
        con.execute("INSERT INTO orders VALUES (999999, 1, 5000)")
        after_insert = con.execute(q_orders).fetchall()
        assert after_insert == [(20001, 1015000)]

        # Sibling table still executes on GPU and retains cached bytes!
        after_sibling = con.execute(q_items).fetchall()
        assert after_sibling == [(20000, 690000)]
        assert tenzza.status(con)["selected_engine"] == "tenzza"
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        # 3. UPDATE and DELETE on `orders` must also see immediate fresh values.
        con.execute("UPDATE orders SET amount = amount + 1000 WHERE order_id = 999999")
        assert con.execute(q_orders).fetchall() == [(20001, 1016000)]

        con.execute("DELETE FROM orders WHERE order_id = 999999")
        assert con.execute(q_orders).fetchall() == [(20000, 1010000)]

        # 4. Transactional uncommitted write + ROLLBACK must never leak stale data or evict sibling.
        con.execute("BEGIN TRANSACTION")
        con.execute("INSERT INTO orders VALUES (888888, 2, 7777)")
        assert con.execute(q_orders).fetchall() == [(20001, 1017777)]
        con.execute("ROLLBACK")
        assert con.execute(q_orders).fetchall() == [(20000, 1010000)]
        assert con.execute(q_items).fetchall() == [(20000, 690000)]

        # 5. CHECKPOINT brings `orders` back to clean checkpointed state; verify re-cache + exactness.
        con.execute("INSERT INTO orders VALUES (777777, 3, 2500)")
        con.execute("CHECKPOINT")
        assert con.execute(q_orders).fetchall() == [(20001, 1012500)]
        assert tenzza.status(con)["selected_engine"] == "tenzza"
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        # 6. ALTER TABLE and DROP TABLE cleanly invalidate without crashing.
        con.execute("ALTER TABLE orders ADD COLUMN extra_tag INTEGER DEFAULT 3")
        assert con.execute("SELECT COUNT(*), SUM(extra_tag) FROM orders").fetchall() == [
            (20001, 60003)
        ]
        con.execute("DROP TABLE orders")
        assert con.execute(q_items).fetchall() == [(20000, 690000)]
    finally:
        con.close()


@pytest.mark.parametrize("exec_mode", ["gpu", "auto"])
def test_writable_table_adversarial_mvcc_prepared_returning_and_plain_cursor(
    tmp_path: Path, exec_mode: str
):
    """Regression suite for Audit #3 B1: guarantees zero stale reads on writable
    persistent tables under uncommitted DELETE/UPDATE + COMMIT, prepared EXECUTE,
    UPDATE/DELETE ... RETURNING, and plain DuckDB cursor DML, while preserving
    unmodified sibling tables GPU-resident."""
    gpu = _resolve_gpu_device()
    if gpu is None:
        pytest.skip("GPU device unavailable")

    db_path = tmp_path / f"adversarial_mvcc_{exec_mode}.duckdb"
    setup_con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        setup_con.execute(
            """
            CREATE TABLE orders AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST((i % 100) + 1 AS BIGINT) AS amount
            FROM range(20000) t(i);
            CREATE TABLE catalog_items AS
            SELECT
                CAST(i AS BIGINT) AS item_id,
                CAST((i % 50) + 10 AS BIGINT) AS price
            FROM range(20000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        setup_con.close()

    con = tenzza.connect(
        str(db_path),
        mode=exec_mode,
        device=gpu,
        read_only=False,
        cpu_threads=4,
    )
    try:
        q_orders = "SELECT COUNT(*), SUM(amount) FROM orders"
        q_items = "SELECT COUNT(*), SUM(price) FROM catalog_items"

        # Warm both tables on GPU (verifies sibling catalog_items caches cleanly).
        assert con.execute(q_orders).fetchall() == [(20000, 1010000)]
        assert con.execute(q_items).fetchall() == [(20000, 690000)]
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        # 1. Uncommitted DELETE inside BEGIN TRANSACTION + post-COMMIT persistence.
        con.execute("BEGIN TRANSACTION")
        con.execute("DELETE FROM orders WHERE id < 1000")
        assert con.execute(q_orders).fetchall() == [(19000, 959500)]
        # Unmodified sibling remains GPU-resident during transaction.
        assert con.execute(q_items).fetchall() == [(20000, 690000)]
        assert tenzza.storage_stats(con)["resident_bytes"] > 0
        con.execute("COMMIT")
        assert con.execute(q_orders).fetchall() == [(19000, 959500)]
        assert con.execute(q_items).fetchall() == [(20000, 690000)]

        # Re-checkpoint so `orders` re-enters GPU resident store cleanly.
        con.execute("CHECKPOINT")
        assert con.execute(q_orders).fetchall() == [(19000, 959500)]
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        # 2. Uncommitted UPDATE inside BEGIN TRANSACTION + post-COMMIT persistence.
        con.execute("BEGIN TRANSACTION")
        con.execute("UPDATE orders SET amount = 9999 WHERE id >= 1000 AND id < 2000")
        # 1000 rows changed from sum 50500 -> 9999000 (+9948500)
        expected_after_upd = (19000, 959500 - 50500 + 9999000)
        assert con.execute(q_orders).fetchall() == [expected_after_upd]
        con.execute("COMMIT")
        assert con.execute(q_orders).fetchall() == [expected_after_upd]
        assert con.execute(q_items).fetchall() == [(20000, 690000)]

        # Re-checkpoint cleanly before testing prepared DML.
        con.execute("CHECKPOINT")
        assert con.execute(q_orders).fetchall() == [expected_after_upd]
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        # 3. Prepared UPDATE and DELETE (PREPARE + EXECUTE).
        con.execute("PREPARE upd_q AS UPDATE orders SET amount = 5000 WHERE id >= 2000 AND id < 3000")
        con.execute("EXECUTE upd_q")
        expected_after_prep_upd = (19000, expected_after_upd[1] - 50500 + 5000000)
        assert con.execute(q_orders).fetchall() == [expected_after_prep_upd]
        assert con.execute(q_items).fetchall() == [(20000, 690000)]
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        con.execute("PREPARE del_q AS DELETE FROM orders WHERE id >= 19000")
        con.execute("EXECUTE del_q")
        expected_after_prep_del = (18000, expected_after_prep_upd[1] - 50500)
        assert con.execute(q_orders).fetchall() == [expected_after_prep_del]

        # Re-checkpoint cleanly before testing RETURNING and plain cursor DML.
        con.execute("CHECKPOINT")
        assert con.execute(q_orders).fetchall() == [expected_after_prep_del]
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        # 4. UPDATE ... RETURNING & DELETE ... RETURNING (wrapped under LOGICAL_PROJECTION).
        ret_upd = con.execute(
            "UPDATE orders SET amount = 1000 WHERE id >= 3000 AND id < 3010 RETURNING id"
        ).fetchall()
        assert len(ret_upd) == 10
        # ids 3000..3009 had amount 1..10 (sum 55) -> now 10*1000 = 10000
        expected_after_ret_upd = (18000, expected_after_prep_del[1] - 55 + 10000)
        assert con.execute(q_orders).fetchall() == [expected_after_ret_upd]

        ret_del = con.execute(
            "DELETE FROM orders WHERE id >= 3000 AND id < 3010 RETURNING id"
        ).fetchall()
        assert len(ret_del) == 10
        expected_after_ret_del = (17990, expected_after_ret_upd[1] - 10000)
        assert con.execute(q_orders).fetchall() == [expected_after_ret_del]

        # Re-checkpoint cleanly before testing plain DuckDB cursor DML (hook disabled).
        con.execute("CHECKPOINT")
        assert con.execute(q_orders).fetchall() == [expected_after_ret_del]
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        # 5. Plain DuckDB cursor without Tenzza hook enabled mutating `orders`.
        plain_cur = con.cursor()
        try:
            plain_cur.execute("SET tenzza_execution_mode='duckdb'")
            plain_cur.execute("UPDATE orders SET amount = 1 WHERE id >= 4000 AND id < 5000")
        finally:
            plain_cur.close()
        expected_after_plain = (17990, expected_after_ret_del[1] - 50500 + 1000)
        assert con.execute(q_orders).fetchall() == [expected_after_plain]
        # Sibling `catalog_items` still untouched and GPU-resident!
        assert con.execute(q_items).fetchall() == [(20000, 690000)]
        assert tenzza.storage_stats(con)["resident_bytes"] > 0

        # Final CHECKPOINT + re-read parity check against pure DuckDB CPU.
        con.execute("CHECKPOINT")
        gpu_final = con.execute(q_orders).fetchall()
        assert gpu_final == [expected_after_plain]
        con.execute("SET tenzza_execution_mode='duckdb'")
        assert con.execute(q_orders).fetchall() == gpu_final
    finally:
        con.close()


def test_c_abi_store_invalidate_table_and_evict_to_free():
    if _resolve_gpu_device() is None:
        pytest.skip("GPU device unavailable")
    if not ENGINE_LIB_PATH.is_file():
        pytest.skip(f"Missing {ENGINE_LIB_PATH}")

    code = r"""
import ctypes, pathlib

lib = ctypes.CDLL(str(pathlib.Path("engine/build/libtenzza_engine.so").resolve()))

class TenzzaColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]

class TenzzaColumnStoreAPI(ctypes.Structure):
    _fields_ = [
        ("has_col", ctypes.CFUNCTYPE(ctypes.c_int32, TenzzaColKey)),
        ("upload_fixed", ctypes.CFUNCTYPE(ctypes.c_int, TenzzaColKey, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32)),
        ("upload_varchar_flat", ctypes.c_void_p),
        ("upload_varchar_comp", ctypes.c_void_p),
        ("clear_all", ctypes.CFUNCTYPE(None)),
        ("resident_bytes", ctypes.CFUNCTYPE(ctypes.c_uint64)),
        ("_pad_slots", ctypes.c_void_p * 12),
        ("invalidate_table", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64))),
        ("evict_to_free", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64))),
    ]

get_api = lib.tenzza_storage_column_store_api
get_api.restype = ctypes.POINTER(TenzzaColumnStoreAPI)
api_ptr = get_api()
assert bool(api_ptr), "tenzza_storage_column_store_api returned NULL"
api = api_ptr.contents
assert bool(api.invalidate_table), "invalidate_table slot is NULL"
assert bool(api.evict_to_free), "evict_to_free slot is NULL"

# Upload two distinct tables into GpuStoreManager.
n = 16384
arr = (ctypes.c_int64 * n)(*range(n))
k_a = TenzzaColKey(0x1111222233334444, n, 0, 0)
k_b = TenzzaColKey(0x5555666677778888, n, 0, 0)
assert api.upload_fixed(k_a, ctypes.cast(arr, ctypes.c_void_p), 8, None, n, 0) == 0
assert api.upload_fixed(k_b, ctypes.cast(arr, ctypes.c_void_p), 8, None, n, 0) == 0
assert api.has_col(k_a) != 0 and api.has_col(k_b) != 0
before_bytes = api.resident_bytes()
assert before_bytes > 0 and before_bytes % 2 == 0
expected_one = before_bytes // 2

# Surgical single-table invalidation: ONLY table A is evicted, sibling table B stays GPU-resident!
freed_a = ctypes.c_uint64(0)
assert api.invalidate_table(ctypes.c_uint64(0x1111222233334444), ctypes.byref(freed_a)) == 0
assert freed_a.value == expected_one, f"Expected {expected_one}, got {freed_a.value}"
assert api.has_col(k_a) == 0, "Table A should have been evicted"
assert api.has_col(k_b) != 0, "Sibling table B must remain GPU-resident"
assert api.resident_bytes() == expected_one

# On-demand LRU eviction reclaims table B cleanly.
freed_b = ctypes.c_uint64(0)
assert api.evict_to_free(ctypes.c_uint64(expected_one), ctypes.byref(freed_b)) == 0
assert freed_b.value == expected_one, f"Expected {expected_one}, got {freed_b.value}"
assert api.has_col(k_b) == 0
assert api.resident_bytes() == 0
print("C_ABI_STORE_INVALIDATION_OK")
"""
    proc = _run_python_snippet(code)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "C_ABI_STORE_INVALIDATION_OK" in proc.stdout


# ---------------------------------------------------------------------------
# Pillar 2: Query cancellation (DuckDB interrupt + HTTP 408) & GPU OOM fallback
# ---------------------------------------------------------------------------


def test_gpu_query_cancellation_zero_vram_leak():
    gpu = _resolve_gpu_device()
    if gpu is None:
        pytest.skip("GPU device unavailable")

    code = f"""
import ctypes, pathlib, threading, time
import duckdb, tenzza

lib = ctypes.CDLL(str(pathlib.Path("engine/build/libtenzza_engine.so").resolve()))
vram_fn = lib.tenzza_device_vram_stats
vram_fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
vram_fn.restype = ctypes.c_int32

def live_vram():
    live = ctypes.c_uint64(0)
    peak = ctypes.c_uint64(0)
    assert vram_fn(ctypes.byref(live), ctypes.byref(peak)) == 0
    return int(live.value), int(peak.value)

con = tenzza.connect(":memory:", mode="gpu", device={gpu!r}, cpu_threads=4)
con.execute("CREATE TABLE big_a AS SELECT CAST(i AS BIGINT) AS k, CAST(i % 97 AS BIGINT) AS v FROM range(200000) t(i)")
con.execute("CREATE TABLE big_b AS SELECT CAST(i % 1000 AS BIGINT) AS k, CAST(i AS BIGINT) AS w FROM range(200000) t(i)")

# Trigger mid-query interrupt from a background thread on a heavy join/agg query.
def killer():
    time.sleep(0.03)
    con.interrupt()

t = threading.Thread(target=killer, daemon=True)
t.start()
interrupted = False
try:
    con.execute(
        "SELECT a.v, COUNT(*), SUM(b.w) "
        "FROM big_a a JOIN big_b b ON (a.k % 1000) = b.k "
        "GROUP BY a.v ORDER BY a.v"
    ).fetchall()
except duckdb.InterruptException:
    interrupted = True
t.join(timeout=5.0)
assert interrupted, "Expected InterruptException from con.interrupt()"

live_after, _ = live_vram()
assert live_after == 0, f"VRAM leak detected after interrupt: live_bytes={{live_after}}"

# Connection must remain completely healthy after cancellation.
res = con.execute("SELECT COUNT(*), SUM(v) FROM big_a WHERE k < 100").fetchall()
assert res == [(100, sum(i % 97 for i in range(100)))]
live_final, _ = live_vram()
assert live_final == 0, f"VRAM leak detected after follow-up query: live_bytes={{live_final}}"
con.close()
print("GPU_CANCEL_ZERO_LEAK_OK")
"""
    proc = _run_python_snippet(code)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "GPU_CANCEL_ZERO_LEAK_OK" in proc.stdout


def test_http_server_query_timeout_returns_408(tmp_path: Path):
    if not SERVER_BIN_PATH.is_file():
        pytest.skip(f"Missing {SERVER_BIN_PATH}; build with make build-server")

    db_path = tmp_path / "http_timeout.duckdb"
    setup_con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        setup_con.execute(
            """
            CREATE TABLE t1 AS SELECT CAST(i AS BIGINT) AS k, CAST(i % 100 AS BIGINT) AS v FROM range(120000) t(i);
            CREATE TABLE t2 AS SELECT CAST(i % 100 AS BIGINT) AS k, CAST(i AS BIGINT) AS w FROM range(120000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        setup_con.close()

    port = _find_free_port()
    gpu = _resolve_gpu_device() or "cpu"
    env = os.environ.copy()
    env.update(
        {
            "BENCH_TENZZA_HOST": "127.0.0.1",
            "BENCH_TENZZA_PORT": str(port),
            "BENCH_TENZZA_DB": str(db_path),
            "BENCH_TENZZA_MODE": "auto",
            "BENCH_TENZZA_DEVICE": gpu,
            "BENCH_TENZZA_THREADS": "4",
            "BENCH_TENZZA_WORKERS": "16",
            "TENZZA_PROJECT_ROOT": str(PROJECT_ROOT),
        }
    )
    server = subprocess.Popen(
        [str(SERVER_BIN_PATH)],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 15.0
        ready = False
        while time.time() < deadline:
            try:
                with _NO_PROXY_OPENER.open(f"{base_url}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.1)
        assert ready, "tenzza_server failed to start"

        # Warm DB handle via /load first so timeout measures query execution, not DB open.
        req_load = urllib.request.Request(f"{base_url}/load", data=b"", method="POST")
        with _NO_PROXY_OPENER.open(req_load, timeout=15.0) as resp:
            assert resp.status == 200

        # Send a heavy Cartesian/self-join query with a tight 30ms timeout -> must return HTTP 408!
        heavy_sql = (
            "SELECT COUNT(*) FROM range(50000) a(x) JOIN range(50000) b(y) ON (a.x % 10) = (b.y % 10)"
        )
        req_timeout = urllib.request.Request(
            f"{base_url}/query?format=json",
            data=heavy_sql.encode("utf-8"),
            headers={
                "Content-Type": "text/plain",
                "X-Query-Timeout-Ms": "30",
            },
            method="POST",
        )
        got_408 = False
        try:
            with _NO_PROXY_OPENER.open(req_timeout, timeout=15.0) as resp:
                pytest.fail(f"Expected HTTP 408 timeout, got {resp.status}")
        except urllib.error.HTTPError as err:
            assert err.code == 408, f"Expected HTTP 408, got {err.code}: {err.read().decode()}"
            body = json.loads(err.read().decode("utf-8"))
            assert "timed out" in body.get("error", "").lower() or "interrupt" in body.get("error", "").lower()
            got_408 = True
        assert got_408

        # Follow-up normal query must succeed with HTTP 200 (pool stays healthy).
        req_ok = urllib.request.Request(
            f"{base_url}/query?format=json",
            data=b"SELECT COUNT(*), SUM(v) FROM t1 WHERE k < 50",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req_ok, timeout=15.0) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["rows"] == [[50, sum(range(50))]]
    finally:
        server.terminate()
        try:
            server.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5.0)


def test_gpu_oom_auto_fallback_and_strict_fail_closed_zero_vram_leak():
    gpu = _resolve_gpu_device()
    if gpu is None:
        pytest.skip("GPU device unavailable")

    # 1. AUTO mode without require_native: deterministic OOM must fall back cleanly to DuckDB CPU
    #    inside the active transaction (including temp tables + joins + aggregations) with 0 leak.
    auto_code = f"""
import ctypes, pathlib
import duckdb, tenzza

lib = ctypes.CDLL(str(pathlib.Path("engine/build/libtenzza_engine.so").resolve()))
vram_fn = lib.tenzza_device_vram_stats
vram_fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
vram_fn.restype = ctypes.c_int32

con = tenzza.connect(":memory:", mode="auto", device={gpu!r}, cpu_threads=4)
con.execute("CREATE TEMP TABLE sales AS SELECT CAST(i AS BIGINT) AS id, CAST(i % 7 AS INTEGER) AS grp, CAST((i * 3) % 50 AS BIGINT) AS amt FROM range(8192) t(i)")
con.execute("CREATE TEMP TABLE dims AS SELECT CAST(i AS INTEGER) AS grp, CAST(i * 10 AS BIGINT) AS weight FROM range(7) t(i)")

sql = (
    "SELECT s.grp, COUNT(*) AS cnt, SUM(s.amt + d.weight) AS total "
    "FROM sales s JOIN dims d ON s.grp = d.grp "
    "GROUP BY s.grp ORDER BY s.grp"
)
got = con.execute(sql).fetchall()
st = tenzza.status(con)
assert st["selected_engine"] == "duckdb", f"Unexpected engine: {{st['selected_engine']}}"
assert st["support_code"] == "MEMORY_ADMISSION_REJECTED", f"Unexpected support_code: {{st['support_code']}}"
assert st["cpu_fallback_executions"] >= 1, f"Expected cpu_fallback_executions >= 1: {{st['cpu_fallback_executions']}}"
assert st["kernel_tier"] == "duckdb_fallback", f"Unexpected kernel_tier: {{st['kernel_tier']}}"

# Verify bit-exact parity with pure DuckDB CPU on the same temp tables.
con.execute("SET tenzza_execution_mode='duckdb'")
expected = con.execute(sql).fetchall()
assert got == expected, f"OOM CPU fallback mismatch: {{got}} != {{expected}}"

live = ctypes.c_uint64(0)
peak = ctypes.c_uint64(0)
assert vram_fn(ctypes.byref(live), ctypes.byref(peak)) == 0
assert live.value == 0, f"VRAM leak after AUTO OOM fallback: live={{live.value}}"
con.close()
print("OOM_AUTO_FALLBACK_OK")
"""
    auto_proc = _run_python_snippet(
        auto_code, env_overrides={"TENZZA_TEST_FORCE_GPU_OOM_BYTES": "1024"}
    )
    assert auto_proc.returncode == 0, f"stderr={auto_proc.stderr}\nstdout={auto_proc.stdout}"
    assert "OOM_AUTO_FALLBACK_OK" in auto_proc.stdout

    # 2. Strict mode (gpu): deterministic OOM must FAIL CLOSED with OutOfMemoryException("GPU_VRAM_OOM: ...")
    strict_code = f"""
import ctypes, pathlib
import duckdb, tenzza

lib = ctypes.CDLL(str(pathlib.Path("engine/build/libtenzza_engine.so").resolve()))
vram_fn = lib.tenzza_device_vram_stats
vram_fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
vram_fn.restype = ctypes.c_int32

con = tenzza.connect(":memory:", mode="gpu", device={gpu!r}, cpu_threads=4)
con.execute("CREATE TEMP TABLE sales AS SELECT CAST(i AS BIGINT) AS id, CAST(i % 7 AS INTEGER) AS grp, CAST((i * 3) % 50 AS BIGINT) AS amt FROM range(8192) t(i)")

failed_closed = False
err_text = ""
try:
    con.execute("SELECT grp, SUM(amt) FROM sales GROUP BY grp ORDER BY grp").fetchall()
except duckdb.OutOfMemoryException as exc:
    failed_closed = True
    err_text = str(exc)

assert failed_closed, "Strict gpu must fail closed with OutOfMemoryException on GPU OOM"
assert "GPU_VRAM_OOM" in err_text, f"Expected GPU_VRAM_OOM diagnostic, got: {{err_text}}"
st = tenzza.status(con)
assert st["support_code"] == "MEMORY_ADMISSION_REJECTED", f"Unexpected support_code: {{st['support_code']}}"

live = ctypes.c_uint64(0)
peak = ctypes.c_uint64(0)
assert vram_fn(ctypes.byref(live), ctypes.byref(peak)) == 0
assert live.value == 0, f"VRAM leak after strict OOM: live={{live.value}}"
con.close()
print("OOM_STRICT_FAIL_CLOSED_OK")
"""
    strict_proc = _run_python_snippet(
        strict_code, env_overrides={"TENZZA_TEST_FORCE_GPU_OOM_BYTES": "1024"}
    )
    assert strict_proc.returncode == 0, f"stderr={strict_proc.stderr}\nstdout={strict_proc.stdout}"
    assert "OOM_STRICT_FAIL_CLOSED_OK" in strict_proc.stdout


def test_zstd_parquet_strict_error_surfaces_outer_block_codec(tmp_path: Path):
    gpu = _resolve_gpu_device()
    if gpu is None:
        pytest.skip("GPU device unavailable")

    zstd_path = tmp_path / "zstd_events.parquet"
    gzip_path = tmp_path / "gzip_events.parquet"
    zstd_sql = str(zstd_path).replace("'", "''")
    gzip_sql = str(gzip_path).replace("'", "''")
    builder = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        builder.execute(
            f"COPY (SELECT CAST(i AS BIGINT) AS k, CAST(i * 2 AS BIGINT) AS v FROM range(4096) t(i)) "
            f"TO '{zstd_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        builder.execute(
            f"COPY (SELECT CAST(i AS BIGINT) AS k, CAST(i * 2 AS BIGINT) AS v FROM range(4096) t(i)) "
            f"TO '{gzip_sql}' (FORMAT PARQUET, COMPRESSION GZIP)"
        )
    finally:
        builder.close()

    # Portable RFC 8878 GPU Zstd executes ZSTD Parquet natively on GPU even in strict gpu mode.
    strict_con = tenzza.connect(":memory:", mode="gpu", device=gpu, cpu_threads=4)
    try:
        explain_text = "\n".join(
            str(r[-1])
            for r in strict_con.execute(
                f"EXPLAIN SELECT COUNT(*), SUM(v) FROM read_parquet('{zstd_sql}')"
            ).fetchall()
        )
        assert "TENZZA_GPU_FRAGMENT_ROOT" in explain_text
        assert strict_con.execute(
            f"SELECT COUNT(*), SUM(v) FROM read_parquet('{zstd_sql}')"
        ).fetchall() == [(4096, 4096 * 4095)]

        # Unsupported outer block codecs (GZIP without optional nvCOMP gzip) must fail closed
        # with the exact outer block codec diagnostic (Audit #2 Obs-2).
        with pytest.raises(duckdb.NotImplementedException) as exc_info:
            strict_con.execute(f"SELECT COUNT(*), SUM(v) FROM read_parquet('{gzip_sql}')").fetchall()
        assert "outer block codec" in str(exc_info.value).lower()
    finally:
        strict_con.close()

    # Auto mode must transparently fall back to DuckDB CPU for unsupported codecs with exact results.
    auto_con = tenzza.connect(":memory:", mode="auto", device=gpu, cpu_threads=4)
    try:
        rows = auto_con.execute(f"SELECT COUNT(*), SUM(v) FROM read_parquet('{gzip_sql}')").fetchall()
        assert rows == [(4096, 4096 * 4095)]
    finally:
        auto_con.close()


# ---------------------------------------------------------------------------
# Pillar 3: Native EXPLAIN & EXPLAIN ANALYZE GPU Telemetry & Packaging
# ---------------------------------------------------------------------------


def test_explain_and_explain_analyze_gpu_telemetry(tmp_path: Path):
    gpu = _resolve_gpu_device()
    if gpu is None:
        pytest.skip("GPU device unavailable")

    # 1. Native GPU fragment root: EXPLAIN & EXPLAIN ANALYZE (text + JSON)
    con = tenzza.connect(":memory:", mode="gpu", device=gpu, cpu_threads=4)
    try:
        con.execute(
            "CREATE TABLE items AS SELECT CAST(i AS BIGINT) AS id, CAST(i % 16 AS INTEGER) AS cat, CAST(i * 5 AS BIGINT) AS val FROM range(10000) t(i)"
        )
        sql = "SELECT cat, COUNT(*) AS c, SUM(val) AS s FROM items WHERE id >= 100 GROUP BY cat ORDER BY s DESC LIMIT 5"

        explain_rows = con.execute("EXPLAIN " + sql).fetchall()
        explain_text = "\n".join(str(r[-1]) for r in explain_rows)
        assert "TENZZA_GPU_FRAGMENT_ROOT" in explain_text
        assert "TenzzaDB GPU" in explain_text
        assert "storage" in explain_text

        analyze_rows = con.execute("EXPLAIN ANALYZE " + sql).fetchall()
        analyze_text = "\n".join(str(r[-1]) for r in analyze_rows)
        assert "TENZZA_GPU_FRAGMENT_ROOT" in analyze_text
        assert "TenzzaDB GPU" in analyze_text
        assert "gpu_kernels" in analyze_text
        assert "gpu_time_ms" in analyze_text
        assert "operator_family" in analyze_text

        json_rows = con.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + sql).fetchall()
        json_text = "\n".join(str(r[-1]) for r in json_rows)
        assert "TenzzaDB GPU" in json_text
        assert "gpu_time_ms" in json_text
    finally:
        con.close()

    # 2. Persistent read-only table fast path (TENZZA_EXECUTION): EXPLAIN ANALYZE telemetry
    db_path = tmp_path / "explain_ro.duckdb"
    setup = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        setup.execute(
            "CREATE TABLE metrics AS SELECT CAST(i % 32 AS INTEGER) AS k, CAST(i AS BIGINT) AS v FROM range(20000) t(i); CHECKPOINT;"
        )
    finally:
        setup.close()

    ro_con = tenzza.connect(str(db_path), mode="gpu", device=gpu, read_only=True, cpu_threads=4)
    try:
        ro_analyze = "\n".join(
            str(r[-1])
            for r in ro_con.execute("EXPLAIN ANALYZE SELECT COUNT(*), SUM(v) FROM metrics").fetchall()
        )
        assert "TenzzaDB GPU" in ro_analyze
        assert "gpu_time_ms" in ro_analyze
    finally:
        ro_con.close()

    # 3. EXPLAIN ANALYZE under AUTO OOM CPU fallback must succeed cleanly (outer profiler intact!)
    oom_explain_code = f"""
import tenzza
con = tenzza.connect(":memory:", mode="auto", device={gpu!r}, cpu_threads=4)
con.execute("CREATE TEMP TABLE t AS SELECT CAST(i % 8 AS INTEGER) AS k, CAST(i AS BIGINT) AS v FROM range(4096) t(i)")
out = "\\n".join(str(r[-1]) for r in con.execute("EXPLAIN ANALYZE SELECT k, SUM(v) FROM t GROUP BY k ORDER BY k").fetchall())
assert "oom_cpu_fallback" in out, f"Expected oom_cpu_fallback in EXPLAIN ANALYZE:\\n{{out}}"
assert "TenzzaDB CPU Fallback" in out, f"Expected TenzzaDB CPU Fallback engine label:\\n{{out}}"
con.close()
print("EXPLAIN_ANALYZE_OOM_FALLBACK_OK")
"""
    oom_proc = _run_python_snippet(
        oom_explain_code, env_overrides={"TENZZA_TEST_FORCE_GPU_OOM_BYTES": "1024"}
    )
    assert oom_proc.returncode == 0, f"stderr={oom_proc.stderr}\nstdout={oom_proc.stdout}"
    assert "EXPLAIN_ANALYZE_OOM_FALLBACK_OK" in oom_proc.stdout


def test_verify_packaging_script_passes():
    if not ENGINE_LIB_PATH.is_file():
        pytest.skip(f"Missing {ENGINE_LIB_PATH}")
    proc = subprocess.run(
        [sys.executable, str(VERIFY_PACKAGING_SCRIPT), "--require-server", "--json"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"verify_packaging failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    el = payload["checks"]["engine_lib"]
    assert el["has_origin_rpath"] is True
    assert el["forbidden_needed"] == []
    assert el["exported_tenzza_symbol_count"] >= 90
    assert el["missing_required_symbols"] == []
    ext = payload["checks"]["extension"]
    assert ext["forbidden_needed"] == []
