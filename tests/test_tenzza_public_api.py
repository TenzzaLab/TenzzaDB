"""End-to-end tests for the DuckDB-first public `tenzza` Python API, CLI, and GPU VRAM pinning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_gpu_device() -> str | None:
    configured = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if configured.startswith(("cuda:", "gpu:")):
        return configured
    if configured == "cpu":
        return None
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


def _run_tenzza_cli(*arguments, cwd=PROJECT_ROOT, env_overrides=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return subprocess.run(
        [sys.executable, "-m", "tenzza", *arguments],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


def _run_isolated_python(code: str, env_overrides: dict[str, str] | None = None):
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
    )


def _create_sample_db(tmp_path: Path, row_count: int = 4096) -> Path:
    db_path = tmp_path / "analytics.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE events AS
            SELECT
                CAST(i AS BIGINT) AS event_id,
                CAST(i % 16 AS INTEGER) AS region_id,
                CAST((i * 37) % 10000 AS BIGINT) AS amount,
                CASE
                    WHEN i % 4 = 0 THEN 'https://shop.example.com/checkout/cart'
                    WHEN i % 4 = 1 THEN 'https://shop.example.com/checkout/pay'
                    ELSE 'https://docs.example.com/guide'
                END AS url
            FROM range({row_count}) t(i);
            CREATE TABLE sibling AS
            SELECT CAST(i AS BIGINT) AS k, CAST(i % 7 AS INTEGER) AS grp
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def test_tenzza_enable_disable_idempotent_and_returns_genuine_duckdb_connection(tmp_path):
    import tenzza

    db_path = _create_sample_db(tmp_path, row_count=512)
    orig_connect = duckdb.connect
    try:
        assert not tenzza.is_enabled()
        tenzza.enable(mode="auto", device="cpu", cpu_threads=4)
        assert tenzza.is_enabled()
        # Calling enable() twice must update defaults idempotently without losing orig_connect.
        tenzza.enable(mode="auto", device="cpu", cpu_threads=4)
        assert tenzza.is_enabled()

        with duckdb.connect(str(db_path), read_only=True, config={"threads": "4"}) as con:
            assert isinstance(con, duckdb.DuckDBPyConnection)
            assert con.execute("SELECT current_setting('threads')").fetchone()[0] == 4
            # CONSTANT_ROW executes natively on device="cpu" with zero self-wipe.
            assert con.execute("SELECT 40 + 2").fetchone() == (42,)
            st_const = tenzza.status(con)
            assert st_const["selected_engine"] == "tenzza"
            assert st_const["operator_family"] == "constant_row"
            assert st_const == tenzza.status(con)
            # Regular DuckDB table query cleanly falls back to DuckDB on device="cpu" (no LibTorch CPU).
            assert con.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone()[0] == 512
            st = tenzza.status(con)
            assert st["selected_engine"] == "duckdb"
            assert st["kernel_tier"] == "duckdb_fallback"
            assert st == tenzza.status(con)  # zero self-wipe
            ss = tenzza.storage_stats(con)
            assert "resident_bytes" in ss and "eviction_count" in ss
            # Non-copyable DuckDB metadata table functions must never crash with InternalException:
            # fall back cleanly to DuckDB in auto mode.
            meta_rows = con.execute(
                "SELECT DISTINCT persistent FROM pragma_storage_info('events')"
            ).fetchall()
            assert meta_rows == [(True,)]

        # When a GPU is available, tenzza.enable(mode="auto", device=gpu_dev) runs table SQL natively.
        gpu_dev = _resolve_gpu_device()
        if gpu_dev is not None:
            tenzza.enable(mode="auto", device=gpu_dev, cpu_threads=4)
            with duckdb.connect(str(db_path), read_only=True, config={"threads": "4"}) as con:
                assert isinstance(con, duckdb.DuckDBPyConnection)
                assert con.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone()[0] == 512
                st_gpu = tenzza.status(con)
                assert st_gpu["selected_engine"] == "tenzza"
                assert st_gpu["kernel_tier"] not in ("", "none", "duckdb_fallback")
                assert st_gpu == tenzza.status(con)
    finally:
        tenzza.disable()

    assert not tenzza.is_enabled()
    assert duckdb.connect is orig_connect

    # Also verify bare `duckdb.connect(db, read_only=True)` inherits `cpu_threads=4` from tenzza.enable().
    sub = _run_isolated_python(
        f"""
import duckdb, tenzza
tenzza.enable(mode="auto", device="cpu", cpu_threads=4)
with duckdb.connect({str(db_path)!r}, read_only=True) as con:
    assert isinstance(con, duckdb.DuckDBPyConnection)
    assert con.execute("SELECT current_setting('threads')").fetchone()[0] == 4
    assert con.execute("SELECT COUNT(*) FROM events").fetchone() == (512,)
    assert len(tenzza.status(con)) == 26
tenzza.disable()
print("ENABLE_BARE_OK")
"""
    )
    assert sub.returncode == 0, f"stdout:\n{sub.stdout}\nstderr:\n{sub.stderr}"
    assert "ENABLE_BARE_OK" in sub.stdout


def test_tenzza_load_and_connect_mode_aliases_and_validation(tmp_path):
    import tenzza

    db_path = _create_sample_db(tmp_path, row_count=256)

    # Explicit per-connection tenzza.load() without global hook.
    raw = duckdb.connect(
        str(db_path),
        read_only=True,
        config={"allow_unsigned_extensions": "true", "threads": "4"},
    )
    try:
        returned = tenzza.load(raw, mode="auto", device="cpu")
        assert returned is raw
        assert isinstance(returned, duckdb.DuckDBPyConnection)
        assert raw.execute("SELECT COUNT(*) FROM events").fetchone() == (256,)
        assert len(tenzza.status(raw)) == 26
        # Calling load() again to switch mode on an already-loaded connection succeeds cleanly.
        tenzza.load(raw, mode="duckdb", device="cpu")
        assert raw.execute("SELECT COUNT(*) FROM events").fetchone() == (256,)
        assert tenzza.status(raw)["selected_engine"] == "duckdb"
    finally:
        raw.close()

    # tenzza.connect() returns a genuine DuckDBPyConnection and accepts v2 modes.
    for mode in ("auto", "duckdb"):
        with tenzza.connect(db_path, mode=mode, device="cpu", read_only=True, cpu_threads=4) as con:
            assert isinstance(con, duckdb.DuckDBPyConnection)
            assert con.execute("SELECT 40 + 2").fetchone() == (42,)

    # Reject mode="gpu" with device="cpu" upfront with actionable hint.
    with pytest.raises(ValueError, match="--mode auto"):
        tenzza.connect(mode="gpu", device="cpu")


def test_tenzza_cli_normalizes_engine_and_accepts_public_modes(tmp_path):
    db_path = _create_sample_db(tmp_path, row_count=256)
    res = _run_tenzza_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "auto",
        "--device",
        "cpu",
        "--read-only",
        "--format",
        "json",
        "--show-status",
        "--query",
        "SELECT COUNT(*) AS n FROM events",
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout) == [{"n": 256}]
    status_lines = [line.strip() for line in res.stderr.splitlines() if line.strip()]
    status_payload = json.loads(status_lines[-1])
    assert status_payload["selected_engine"] in ("tenzza", "duckdb")
    assert "last_error" in status_payload

    # Failure hint for --mode gpu --device cpu uses `tenzza:` and `--mode auto`.
    bad = _run_tenzza_cli("sql", "--mode", "gpu", "--device", "cpu", "--query", "SELECT 1")
    assert bad.returncode == 1
    assert "Traceback" not in bad.stderr
    assert "tenzza:" in bad.stderr
    assert "--mode auto" in bad.stderr


def test_tenzza_connection_wrapper_and_status_26_col_contract(tmp_path):
    import tenzza

    db_path = _create_sample_db(tmp_path, row_count=128)
    with tenzza.TenzzaConnection.connect(
        db_path, mode="duckdb", device="cpu", read_only=True, cpu_threads=4
    ) as con:
        assert isinstance(con, tenzza.TenzzaConnection)
        assert con.execute("SELECT COUNT(*) FROM events").fetchone() == (128,)
        st = con.status()
        assert len(st) == 26
        assert st.selected_engine == "duckdb"
        assert st["selected_engine"] == "duckdb"
        assert "resident_bytes" in con.storage_stats()


def test_tenzza_pin_input_validation_and_uncheckpointed_rejection(tmp_path):
    import tenzza

    with tenzza.connect(":memory:", mode="auto", device="cpu", cpu_threads=4) as con:
        con.execute("CREATE TABLE mem_tbl(x BIGINT)")
        con.execute("INSERT INTO mem_tbl VALUES (1), (2)")
        with pytest.raises(ValueError, match="non-empty table name"):
            tenzza.pin(con, "")
        with pytest.raises(ValueError, match="not a string"):
            tenzza.pin(con, "mem_tbl", columns="x")
        with pytest.raises(ValueError, match="cannot be empty"):
            tenzza.pin(con, "mem_tbl", columns=[])
        # Pinning an in-memory table must fail closed cleanly.
        with pytest.raises(duckdb.InvalidInputException):
            tenzza.pin(con, "mem_tbl")


def test_gpu_pin_unpin_lru_eviction_immunity_budget_cap_and_dml_invalidation(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("CUDA/ROCm GPU is not available")

    db_path = _create_sample_db(tmp_path, row_count=8192)

    # 1. End-to-end GPU pin/unpin (table + column subset), SQL CALL, status preservation,
    #    evict_to_free immunity, and DML invalidation on a writable checkpointed DB.
    script = f"""
import ctypes, json, os
from pathlib import Path
import duckdb, tenzza

db = {str(db_path)!r}
tenzza.enable(mode="gpu", device={gpu_device!r}, require_native=True, cpu_threads=4)
con = duckdb.connect(db, read_only=True)
assert isinstance(con, duckdb.DuckDBPyConnection)

# Run a native GPU query first and record status to prove pin/unpin do not self-wipe status.
before_val = con.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone()
before_status = tenzza.status(con)
assert before_status["selected_engine"] == "tenzza"
assert before_status["kernel_tier"] == "fused"

# Column-subset pin via Python API.
p_sub = tenzza.pin(con, "events", columns=["region_id", "url"])
assert p_sub["status"] == "pinned", p_sub
assert p_sub["pinned_columns"] == 2
assert p_sub["pinned_bytes"] > 0
assert tenzza.status(con) == before_status

# Full-table pin via SQL CALL increases pinned_bytes further.
p_full_row = con.execute("CALL tenzza_pin('events')").fetchone()
p_full = dict(zip(["table_name", "pinned_columns", "pinned_bytes", "status"], p_full_row))
assert p_full["status"] == "pinned", p_full
assert p_full["pinned_columns"] == 4
assert p_full["pinned_bytes"] >= p_sub["pinned_bytes"]

# Load sibling table (unpinned) into GPU resident store.
assert con.execute("SELECT COUNT(*), SUM(k) FROM sibling").fetchone()[0] == 8192
stats_before_evict = tenzza.storage_stats(con)
assert stats_before_evict["resident_bytes"] > p_full["pinned_bytes"]

# Trigger evict_to_free directly on libtenzza_engine.so: unpinned sibling MUST evict,
# while pinned `events` MUST survive untouched!
lib_path = Path("engine/build/libtenzza_engine.so").resolve()
lib = ctypes.CDLL(str(lib_path), mode=os.RTLD_NOLOAD | ctypes.RTLD_LOCAL)

class TenzzaColumnStoreAPIHead(ctypes.Structure):
    pass

# Call pinned_bytes & evict_to_free via C ABI struct offsets using a tiny ctypes probe:
# Better: locate store pointer via tenzza_storage_column_store_api and inspect tail pointers.
c_void_p = ctypes.c_void_p
lib.tenzza_storage_column_store_api.restype = ctypes.POINTER(c_void_p)
api_ptrs = lib.tenzza_storage_column_store_api()
# Exact 27-slot TenzzaColumnStoreAPI (engine/include/tenzza_storage_api.h):
# evict_to_free@[19], pinned_bytes@[21]
EVICT_IDX = 19
PINNED_BYTES_IDX = 21
evict_fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64))(api_ptrs[EVICT_IDX])
pinned_bytes_fn = ctypes.CFUNCTYPE(ctypes.c_uint64)(api_ptrs[PINNED_BYTES_IDX])

pinned_before = pinned_bytes_fn()
assert pinned_before == p_full["pinned_bytes"], (pinned_before, p_full)

freed = ctypes.c_uint64(0)
assert evict_fn(1 << 30, ctypes.byref(freed)) == 0
assert freed.value > 0, "expected unpinned sibling columns to be evicted"
pinned_after = pinned_bytes_fn()
assert pinned_after == pinned_before, f"pinned bytes changed under evict_to_free: {{pinned_before}} -> {{pinned_after}}"
stats_after_evict = tenzza.storage_stats(con)
assert stats_after_evict["resident_bytes"] >= pinned_after

# Unpin events via Python API -> pinned_bytes drops to 0 and evict_to_free now reclaims it.
u = tenzza.unpin(con, "events")
assert u["status"] == "unpinned", u
assert u["pinned_bytes"] == 0
assert pinned_bytes_fn() == 0
freed2 = ctypes.c_uint64(0)
assert evict_fn(1 << 30, ctypes.byref(freed2)) == 0
assert freed2.value > 0
assert tenzza.storage_stats(con)["resident_bytes"] == 0

con.close()
tenzza.disable()

# 2. Writable checkpointed table: pin it, run INSERT -> DML invalidation MUST evict
#    the pinned table cleanly so there are 0 stale reads; after CHECKPOINT & reopen,
#    re-pinning pins all 8193 rows cleanly!
with tenzza.connect(db, mode="auto", device={gpu_device!r}, read_only=False, cpu_threads=4) as wcon:
    wp = tenzza.pin(wcon, "events")
    assert wp["status"] == "pinned" and wp["pinned_bytes"] > 0
    assert pinned_bytes_fn() > 0
    wcon.execute("INSERT INTO events VALUES (999999, 1, 777, 'https://new.example.com')")
    assert pinned_bytes_fn() == 0, "DML INSERT must invalidate pinned GPU table immediately"
    cnt, total_amt = wcon.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone()
    assert cnt == 8193
    assert total_amt == before_val[1] + 777
    wcon.execute("CHECKPOINT")

with tenzza.connect(db, mode="auto", device={gpu_device!r}, read_only=True, cpu_threads=4) as rcon:
    wp2 = tenzza.pin(rcon, "events")
    assert wp2["status"] == "pinned" and wp2["pinned_bytes"] > 0
    assert rcon.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone() == (8193, before_val[1] + 777)
    tenzza.unpin(rcon, "events")
    assert pinned_bytes_fn() == 0

print("PIN_E2E_OK")
"""
    res = _run_isolated_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "PIN_E2E_OK" in res.stdout

    # 3. Verify strict <= 80% VRAM pin cap rejection (atomic fail-closed via TENZZA_GPU_PIN_BUDGET_BYTES).
    cap_script = f"""
import duckdb, tenzza

with tenzza.connect({str(db_path)!r}, mode="auto", device={gpu_device!r}, read_only=True, cpu_threads=4) as con:
    try:
        tenzza.pin(con, "events")
        raise SystemExit("EXPECTED_OOM")
    except duckdb.OutOfMemoryException as exc:
        assert "80%" in str(exc) or "pin budget" in str(exc).lower(), str(exc)
print("PIN_CAP_OK")
"""
    cap_res = _run_isolated_python(cap_script, env_overrides={"TENZZA_GPU_PIN_BUDGET_BYTES": "64"})
    assert cap_res.returncode == 0, f"stdout:\n{cap_res.stdout}\nstderr:\n{cap_res.stderr}"
    assert "PIN_CAP_OK" in cap_res.stdout


def test_tenzza_enable_concurrent_connect_and_reload_preserves_status(tmp_path):
    db_path = _create_sample_db(tmp_path, row_count=512)
    gpu_device = _resolve_gpu_device()
    modes = [("auto", "cpu", False)]
    if gpu_device is not None:
        modes.extend([("auto", gpu_device, False), ("gpu", gpu_device, True)])

    for mode, device, req_native in modes:
        script = f"""
import threading
import duckdb, tenzza

db = {str(db_path)!r}
tenzza.enable(mode={mode!r}, device={device!r}, require_native={req_native!r}, cpu_threads=4)
barrier = threading.Barrier(6)
results = []
errors = []
lock = threading.Lock()

def worker():
    try:
        barrier.wait()
        with duckdb.connect(db, read_only=True) as con:
            assert isinstance(con, duckdb.DuckDBPyConnection)
            row = con.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone()
            st = tenzza.status(con)
            assert st["selected_engine"] in ("tenzza", "duckdb"), st
            # Re-calling tenzza.load() on an already-loaded strict connection must
            # not fail or clear kernel_tier telemetry.
            tier_before = st["kernel_tier"]
            tenzza.load(con, mode={mode!r}, device={device!r}, require_native={req_native!r})
            assert tenzza.status(con)["kernel_tier"] == tier_before
            with lock:
                results.append(row)
    except Exception as exc:
        with lock:
            errors.append(repr(exc))

threads = [threading.Thread(target=worker) for _ in range(6)]
for t in threads:
    t.start()
for t in threads:
    t.join()

tenzza.disable()
assert not errors, f"concurrent errors: {{errors}}"
assert len(results) == 6
assert len(set(results)) == 1 and results[0][0] == 512
print("CONCURRENT_OK")
"""
        res = _run_isolated_python(script)
        assert res.returncode == 0, f"mode={mode} device={device}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        assert "CONCURRENT_OK" in res.stdout


def test_tenzza_pin_quoted_identifiers_with_embedded_quotes(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("CUDA/ROCm GPU is not available")

    db_path = tmp_path / "quoted_pin.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    con.execute('CREATE TABLE "q""tbl" ("q""col" BIGINT, "my.col" VARCHAR)')
    con.execute('INSERT INTO "q""tbl" SELECT i, \'v\' || i::VARCHAR FROM range(256) t(i)')
    con.execute("CHECKPOINT")
    con.close()

    script = f"""
import tenzza

with tenzza.connect({str(db_path)!r}, mode="gpu", device={gpu_device!r}, require_native=True, read_only=True, cpu_threads=4) as con:
    res_sub = tenzza.pin(con, '"q""tbl"', columns=['"q""col"', '"my.col"'])
    assert res_sub["status"] == "pinned", res_sub
    assert res_sub["pinned_columns"] == 2
    assert res_sub["pinned_bytes"] > 0

    res_full = tenzza.pin(con, '"q""tbl"')
    assert res_full["status"] == "pinned", res_full
    assert res_full["pinned_columns"] == 2

    res_unpin = tenzza.unpin(con, '"q""tbl"', columns=['"q""col"'])
    assert res_unpin["status"] == "unpinned", res_unpin
    assert res_unpin["pinned_columns"] == 1

    res_unpin_all = tenzza.unpin(con, '"q""tbl"')
    assert res_unpin_all["status"] == "unpinned", res_unpin_all
    assert res_unpin_all["pinned_bytes"] == 0
print("QUOTED_PIN_OK")
"""
    res = _run_isolated_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "QUOTED_PIN_OK" in res.stdout

