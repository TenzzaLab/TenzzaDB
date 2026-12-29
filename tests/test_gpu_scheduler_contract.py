# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the Dual-Scheduler control & telemetry surface (AC-3, UJ-1, UJ-2)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SCHEDULER_STATS_COLUMNS: tuple[str, ...] = (
    "scheduler_policy",
    "active_scheduler",
    "gpu_scheduler_available",
    "io_transport",
    "gpu_queries_executed",
    "cpu_queries_executed",
    "gpu_fallback_to_cpu_count",
    "last_fallback_reason",
    "waves_executed",
    "subpages_read",
    "subpages_skipped",
    "coalesced_ios",
    "ring_wait_us",
    "spill_bytes",
    "unspill_bytes",
    "vram_pool_bytes",
)

EXPECTED_CLI_SCHEDULER_KEYS: tuple[str, ...] = (
    "scheduler_policy",
    "active_scheduler",
    "gpu_scheduler_waves_executed",
    "gpu_scheduler_subpages_read",
    "gpu_scheduler_subpages_skipped",
    "gpu_scheduler_coalesced_ios",
    "gpu_scheduler_spill_bytes",
    "gpu_scheduler_unspill_bytes",
    "gpu_scheduler_io_transport",
)


def _resolve_gpu_device() -> str | None:
    configured = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if configured.startswith(("cuda:", "gpu:")):
        return configured
    if configured == "cpu":
        return None
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


def _base_env(env_overrides: dict[str, str | None] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    env.pop("TENZZA_SCHEDULER", None)
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    return env


def _run_cli(*arguments: str, env_overrides: dict[str, str | None] | None = None):
    return subprocess.run(
        [sys.executable, "-m", "tenzza", *arguments],
        cwd=PROJECT_ROOT,
        env=_base_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _run_isolated_python(
    code: str, env_overrides: dict[str, str | None] | None = None
):
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=_base_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _create_sample_db(tmp_path: Path, row_count: int = 512) -> Path:
    db_path = tmp_path / "sched_sample.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE events AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 16 AS INTEGER) AS grp,
                CAST((i * 19) % 1000 AS BIGINT) AS amount
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def _create_companion_tzdb(tmp_path: Path, row_count: int = 4096) -> tuple[Path, Path]:
    import tenzza

    ref_db = tmp_path / "items_ref.duckdb"
    shell_db = tmp_path / "items_shell.duckdb"
    tzdb_path = tmp_path / "items_shell.tzdb"

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE items AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 100 AS INTEGER) AS val,
                CAST((i * 7) % 500 AS BIGINT) AS amt
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute("CREATE TABLE items (id BIGINT, val INTEGER, amt BIGINT)")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()

    writer = tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        row = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'items', 'SELECT * FROM items', 'zstd')",
            [str(tzdb_path)],
        ).fetchone()
        assert row is not None and row[0] == row_count
    finally:
        writer.close()

    return shell_db, tzdb_path


def test_sql_tenzza_scheduler_option_case_insensitive_and_invalid_recovery(monkeypatch):
    import tenzza

    monkeypatch.delenv("TENZZA_SCHEDULER", raising=False)
    with tenzza.connect(mode="auto", device="cpu", cpu_threads=2) as con:
        assert con.execute("SELECT current_setting('tenzza_scheduler')").fetchone() == ("auto",)
        assert tenzza.scheduler_stats(con).scheduler_policy == "auto"

        for raw_val, expected in (
            ("cpu", "cpu"),
            ("gpu", "gpu"),
            ("auto", "auto"),
            ("CPU", "cpu"),
            ("Gpu", "gpu"),
            (" AUTO ", "auto"),
        ):
            con.execute(f"SET tenzza_scheduler = '{raw_val}'")
            assert con.execute("SELECT current_setting('tenzza_scheduler')").fetchone() == (
                expected,
            )
            assert tenzza.scheduler_stats(con).scheduler_policy == expected

        con.execute("SET tenzza_scheduler = 'cpu'")
        with pytest.raises(
            duckdb.InvalidInputException,
            match="invalid tenzza_scheduler 'turbo'; expected auto, cpu, or gpu",
        ):
            con.execute("SET tenzza_scheduler = 'turbo'")

        with pytest.raises(duckdb.InvalidInputException, match="invalid tenzza_scheduler"):
            con.execute("SET tenzza_scheduler = NULL")

        # Same-session recovery: no sticky error, previous valid setting preserved.
        assert con.execute("SELECT 40 + 2").fetchone() == (42,)
        stats = tenzza.scheduler_stats(con)
        assert stats.scheduler_policy == "cpu"
        assert stats.active_scheduler == "cpu"


def test_env_tenzza_scheduler_inheritance_override_and_invalid_error():
    # 1. TENZZA_SCHEDULER inheritance when scheduler=None, explicit SET overrides env,
    #    and session-local overrides do not leak to subsequent connections.
    script = """
import duckdb, tenzza

with tenzza.connect(mode="auto", device="cpu", cpu_threads=2) as con:
    st0 = tenzza.scheduler_stats(con)
    assert st0.scheduler_policy == "gpu", st0
    # Explicit SET tenzza_scheduler='auto' overrides TENZZA_SCHEDULER=gpu (SettingScope::LOCAL).
    con.execute("SET tenzza_scheduler = 'auto'")
    assert tenzza.scheduler_stats(con).scheduler_policy == "auto"
    con.execute("SET tenzza_scheduler = 'cpu'")
    assert tenzza.scheduler_stats(con).scheduler_policy == "cpu"
    # DuckDB RESET sets the local extension variable back to its registered default ('auto').
    con.execute("RESET tenzza_scheduler")
    assert tenzza.scheduler_stats(con).scheduler_policy == "auto"

# A fresh connection with scheduler=None still inherits TENZZA_SCHEDULER=gpu.
with tenzza.connect(mode="auto", device="cpu", cpu_threads=2) as con2:
    assert tenzza.scheduler_stats(con2).scheduler_policy == "gpu"

with tenzza.connect(mode="auto", device="cpu", scheduler="auto", cpu_threads=2) as con3:
    assert tenzza.scheduler_stats(con3).scheduler_policy == "auto"

print("ENV_OVERRIDE_OK")
"""
    res = _run_isolated_python(script, env_overrides={"TENZZA_SCHEDULER": "GPU"})
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "ENV_OVERRIDE_OK" in res.stdout

    # 2. Invalid TENZZA_SCHEDULER raises InvalidInputException (never silently ignored).
    invalid_script = """
import duckdb, tenzza

with tenzza.connect(mode="auto", device="cpu", cpu_threads=2) as con:
    for sql in ("SELECT * FROM tenzza_scheduler_stats()", "SELECT 1"):
        try:
            con.execute(sql).fetchall()
            raise SystemExit(f"EXPECTED_INVALID_INPUT for {sql}")
        except duckdb.InvalidInputException as exc:
            assert "invalid tenzza_scheduler 'turbo'" in str(exc), str(exc)
print("ENV_INVALID_OK")
"""
    res_bad = _run_isolated_python(
        invalid_script, env_overrides={"TENZZA_SCHEDULER": "turbo"}
    )
    assert res_bad.returncode == 0, f"stdout:\n{res_bad.stdout}\nstderr:\n{res_bad.stderr}"
    assert "ENV_INVALID_OK" in res_bad.stdout


def test_status_26_col_storage_9_col_and_scheduler_16_col_schemas_zero_dlopen(tmp_path):
    # 1. Fresh subprocess: verify exact column widths, initial values, ZERO dlopen,
    #    and hook exemption under --mode gpu --require-native.
    probe_script = f"""
import pathlib
import tenzza

expected_sched_cols = {EXPECTED_SCHEDULER_STATS_COLUMNS!r}
assert tenzza.SCHEDULER_STATS_COLUMNS == expected_sched_cols
assert len(tenzza.STATUS_COLUMNS) == 26
assert len(tenzza.STORAGE_STATS_COLUMNS) == 9
assert len(tenzza.SCHEDULER_STATS_COLUMNS) == 16

with tenzza.connect(mode="gpu", device="auto", require_native=True, cpu_threads=2) as con:
    st0 = tenzza.status(con)
    assert tuple(st0.keys()) == tenzza.STATUS_COLUMNS
    assert len(st0) == 26
    assert st0.engine_loaded is False

    ss0 = tenzza.storage_stats(con)
    assert tuple(ss0.keys()) == tenzza.STORAGE_STATS_COLUMNS
    assert len(ss0) == 9

    # Must succeed under strict mode="gpu", require_native=True without wiping status
    # and without loading libtenzza_engine.so!
    cur = con.execute("SELECT * FROM tenzza_scheduler_stats()")
    cols = tuple(item[0] for item in cur.description)
    row = cur.fetchone()
    assert cols == expected_sched_cols, cols
    assert row is not None and len(row) == 16

    sched = tenzza.scheduler_stats(con)
    assert isinstance(sched, tenzza.TenzzaSchedulerStats)
    assert tuple(sched.keys()) == expected_sched_cols
    assert sched.scheduler_policy == "auto"
    assert sched.active_scheduler == "none"
    assert sched.gpu_scheduler_available is False
    assert sched.io_transport == "none"
    assert sched.gpu_queries_executed == 0
    assert sched.cpu_queries_executed == 0
    assert sched.gpu_fallback_to_cpu_count == 0
    assert sched.last_fallback_reason == ""
    assert sched.waves_executed == 0
    assert sched.subpages_read == 0
    assert sched.subpages_skipped == 0
    assert sched.coalesced_ios == 0
    assert sched.ring_wait_us == 0
    assert sched.spill_bytes == 0
    assert sched.unspill_bytes == 0
    assert sched.vram_pool_bytes == 0

    st1 = tenzza.status(con)
    assert st1 == st0
    assert st1.engine_loaded is False

    maps_path = pathlib.Path("/proc/self/maps")
    if maps_path.is_file():
        maps = maps_path.read_text(encoding="utf-8", errors="replace")
        assert "libtenzza_engine.so" not in maps, "tenzza_scheduler_stats() triggered dlopen!"

print("ZERO_DLOPEN_CONTRACT_OK")
"""
    res = _run_isolated_python(probe_script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "ZERO_DLOPEN_CONTRACT_OK" in res.stdout

    # 2. If GPU is available, verify tenzza_scheduler_stats() after a native GPU query
    #    under mode="gpu", require_native=True preserves tenzza_status() and reports
    #    gpu_scheduler_available == True.
    gpu_device = _resolve_gpu_device()
    if gpu_device is not None:
        db_path = _create_sample_db(tmp_path, row_count=512)
        gpu_script = f"""
import tenzza

with tenzza.connect(
    {str(db_path)!r},
    mode="gpu",
    device={gpu_device!r},
    require_native=True,
    read_only=True,
    cpu_threads=2,
) as con:
    row = con.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone()
    assert row[0] == 512
    st_before = tenzza.status(con)
    assert st_before.selected_engine == "tenzza"
    assert st_before.engine_loaded is True

    sched = tenzza.scheduler_stats(con)
    assert len(sched) == 16
    assert sched.gpu_scheduler_available is True
    # Zero self-wipe of tenzza_status() under strict mode!
    assert tenzza.status(con) == st_before

print("GPU_STRICT_EXEMPT_OK")
"""
        gpu_res = _run_isolated_python(gpu_script)
        assert gpu_res.returncode == 0, f"stdout:\n{gpu_res.stdout}\nstderr:\n{gpu_res.stderr}"
        assert "GPU_STRICT_EXEMPT_OK" in gpu_res.stdout


def test_python_api_connect_enable_load_wrapper_and_validation(monkeypatch):
    import tenzza

    monkeypatch.delenv("TENZZA_SCHEDULER", raising=False)
    assert tenzza.SCHEDULER_VALUES == ("auto", "cpu", "gpu")
    assert tenzza.SCHEDULER_STATS_COLUMNS == EXPECTED_SCHEDULER_STATS_COLUMNS

    for bad_sched in ("turbo", "", "  ", 123):
        with pytest.raises(ValueError, match="scheduler must be one of auto, cpu, gpu"):
            tenzza.connect(mode="auto", device="cpu", scheduler=bad_sched)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="scheduler must be one of auto, cpu, gpu"):
            tenzza.enable(mode="auto", device="cpu", scheduler=bad_sched)  # type: ignore[arg-type]

    # connect(scheduler=...) and TenzzaSchedulerStats dict/JSON/property parity
    with tenzza.connect(mode="auto", device="cpu", scheduler="CPU", cpu_threads=2) as con:
        sched = tenzza.scheduler_stats(con)
        assert isinstance(sched, tenzza.TenzzaSchedulerStats)
        assert sched.scheduler_policy == "cpu"
        assert sched["scheduler_policy"] == "cpu"
        serialized = json.loads(json.dumps(sched))
        assert serialized == sched.to_dict()

        # Re-calling load() without scheduler preserves existing session setting.
        tenzza.load(con, mode="auto", device="cpu")
        assert tenzza.scheduler_stats(con).scheduler_policy == "cpu"

        with pytest.raises(ValueError, match="scheduler must be one of auto, cpu, gpu"):
            tenzza.load(con, mode="auto", device="cpu", scheduler="turbo")

    # TenzzaConnection wrapper
    with tenzza.TenzzaConnection.connect(
        mode="auto", device="cpu", scheduler="cpu", cpu_threads=2
    ) as wrapped:
        assert wrapped.scheduler_stats().scheduler_policy == "cpu"
        wrapped.configure(mode="auto", device="cpu", scheduler="auto")
        assert wrapped.scheduler_stats().scheduler_policy == "auto"

    # enable(scheduler=...) & enable(scheduler=None) env inheritance
    enable_script = """
import duckdb, tenzza

tenzza.enable(mode="auto", device="cpu", cpu_threads=2)
try:
    with duckdb.connect(":memory:") as con:
        assert tenzza.scheduler_stats(con).scheduler_policy == "cpu"
    tenzza.enable(mode="auto", device="cpu", scheduler="auto", cpu_threads=2)
    with duckdb.connect(":memory:") as con:
        assert tenzza.scheduler_stats(con).scheduler_policy == "auto"
finally:
    tenzza.disable()
print("ENABLE_SCHED_OK")
"""
    res = _run_isolated_python(enable_script, env_overrides={"TENZZA_SCHEDULER": "cpu"})
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "ENABLE_SCHED_OK" in res.stdout


def test_cli_scheduler_flag_env_inheritance_and_show_status_json():
    import tenzza

    # 1. Help documents --scheduler and --show-status
    help_res = _run_cli("sql", "--help")
    assert help_res.returncode == 0, help_res.stderr
    assert "--scheduler" in help_res.stdout
    assert "auto" in help_res.stdout and "cpu" in help_res.stdout and "gpu" in help_res.stdout

    # 2. Explicit --scheduler values emit valid JSON on stderr with all 26 + 9 + 9 keys
    for sched_val in ("auto", "cpu", "gpu"):
        res = _run_cli(
            "sql",
            "--mode",
            "auto",
            "--device",
            "cpu",
            "--scheduler",
            sched_val,
            "--show-status",
            "--format",
            "json",
            "--query",
            "SELECT 40 + 2 AS ans",
        )
        assert res.returncode == 0, f"scheduler={sched_val}\nstderr:\n{res.stderr}"
        assert json.loads(res.stdout) == [{"ans": 42}]
        stderr_lines = [line.strip() for line in res.stderr.splitlines() if line.strip()]
        assert stderr_lines, f"missing --show-status JSON for scheduler={sched_val}"
        payload = json.loads(stderr_lines[-1])
        for key in tenzza.STATUS_COLUMNS:
            assert key in payload, f"missing status key {key}"
        for key in tenzza.STORAGE_STATS_COLUMNS:
            assert key in payload, f"missing storage key {key}"
        for key in EXPECTED_CLI_SCHEDULER_KEYS:
            assert key in payload, f"missing scheduler key {key}"
        assert payload["scheduler_policy"] == sched_val
        assert payload["active_scheduler"] == "cpu"
        assert payload["gpu_scheduler_io_transport"] == "none"

    # 3. Omitting --scheduler preserves TENZZA_SCHEDULER env var
    env_res = _run_cli(
        "sql",
        "--mode",
        "auto",
        "--device",
        "cpu",
        "--show-status",
        "--format",
        "json",
        "--query",
        "SELECT 1 AS ok",
        env_overrides={"TENZZA_SCHEDULER": "cpu"},
    )
    assert env_res.returncode == 0, env_res.stderr
    env_payload = json.loads(
        [line.strip() for line in env_res.stderr.splitlines() if line.strip()][-1]
    )
    assert env_payload["scheduler_policy"] == "cpu"

    # 4. Invalid --scheduler rejected cleanly
    bad_res = _run_cli("sql", "--scheduler", "turbo", "--query", "SELECT 1")
    assert bad_res.returncode != 0
    assert "Traceback" not in bad_res.stderr


def test_duckdb_mode_none_and_cpu_device_gpu_fallback_single_owner_telemetry(
    tmp_path, monkeypatch
):
    import tenzza

    monkeypatch.delenv("TENZZA_SCHEDULER", raising=False)
    db_path = _create_sample_db(tmp_path, row_count=256)

    # 1. DUCKDB mode records active_scheduler == "none" without bumping execution counters
    with tenzza.connect(db_path, mode="duckdb", read_only=True, cpu_threads=2) as con:
        assert con.execute("SELECT COUNT(*) FROM events").fetchone() == (256,)
        st = tenzza.scheduler_stats(con)
        assert st.active_scheduler == "none"
        assert st.cpu_queries_executed == 0
        assert st.gpu_queries_executed == 0
        assert st.gpu_fallback_to_cpu_count == 0

        # Switching to auto executes on CPU, then switching back to duckdb sets active_scheduler="none"
        con.execute("SET tenzza_execution_mode = 'auto'")
        con.execute("SET tenzza_device = 'cpu'")
        assert con.execute("SELECT 40 + 2").fetchone() == (42,)
        st_cpu = tenzza.scheduler_stats(con)
        assert st_cpu.active_scheduler == "cpu"
        assert st_cpu.cpu_queries_executed == 1

        con.execute("SET tenzza_execution_mode = 'duckdb'")
        assert con.execute("SELECT COUNT(*) FROM events").fetchone() == (256,)
        st_none = tenzza.scheduler_stats(con)
        assert st_none.active_scheduler == "none"
        assert st_none.cpu_queries_executed == 1

    # 2. auto + device='cpu' + scheduler='gpu' + required=false records exact single-count fallback
    with tenzza.connect(
        db_path,
        mode="auto",
        device="cpu",
        scheduler="gpu",
        required=False,
        read_only=True,
        cpu_threads=2,
    ) as con:
        assert con.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone()[0] == 256
        st1 = tenzza.scheduler_stats(con)
        assert st1.scheduler_policy == "gpu"
        assert st1.active_scheduler == "cpu"
        assert st1.cpu_queries_executed == 1
        assert st1.gpu_fallback_to_cpu_count == 1
        assert st1.last_fallback_reason == "[OWNER:AQE_RUNTIME] cpu_device_selected"

        # PREPARE must NOT increment execution counters; EXECUTE increments by exactly 1.
        con.execute("PREPARE p_evt AS SELECT COUNT(*), SUM(amount) FROM events")
        st_prep = tenzza.scheduler_stats(con)
        assert st_prep.cpu_queries_executed == 1
        assert st_prep.gpu_fallback_to_cpu_count == 1

        assert con.execute("EXECUTE p_evt").fetchone()[0] == 256
        st_exec = tenzza.scheduler_stats(con)
        assert st_exec.cpu_queries_executed == 2
        assert st_exec.gpu_fallback_to_cpu_count == 2
        assert st_exec.last_fallback_reason == "[OWNER:AQE_RUNTIME] cpu_device_selected"

        # required=true on device='cpu' still fails closed cleanly.
        con.execute("SET tenzza_required = true")
        with pytest.raises(duckdb.NotImplementedException, match="BACKEND_UNAVAILABLE"):
            con.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchall()


def test_tzdb_scheduler_gpu_bypasses_small_cpu_plan_and_prepared_rebind(tmp_path):
    shell_db, _ = _create_companion_tzdb(tmp_path, row_count=4096)

    # 1. Default auto policy preserves small .tzdb CPU fast path with ZERO libtenzza_engine.so load
    auto_script = f"""
import pathlib, tenzza

with tenzza.connect({str(shell_db)!r}, mode="auto", read_only=True, cpu_threads=2) as con:
    cnt = con.execute("SELECT COUNT(*) FROM items WHERE val > 10").fetchone()[0]
    assert cnt > 0
    st = tenzza.status(con)
    sched = tenzza.scheduler_stats(con)
    assert st.selected_engine == "tenzza"
    assert st.operator_family == "tzdb_cpu_ungrouped_agg", st
    assert st.engine_loaded is False
    assert sched.scheduler_policy == "auto"
    assert sched.active_scheduler == "cpu"
    assert sched.cpu_queries_executed == 1
    assert sched.gpu_scheduler_available is False
    maps_path = pathlib.Path("/proc/self/maps")
    if maps_path.is_file():
        assert "libtenzza_engine.so" not in maps_path.read_text(encoding="utf-8", errors="replace")
print("TZDB_AUTO_ZERO_DLOPEN_OK")
"""
    res_auto = _run_isolated_python(auto_script)
    assert res_auto.returncode == 0, f"stdout:\n{res_auto.stdout}\nstderr:\n{res_auto.stderr}"
    assert "TZDB_AUTO_ZERO_DLOPEN_OK" in res_auto.stdout

    # 2. scheduler='gpu' on device='cpu' bypasses IsSmallTzdbCpuPlanEligible and records fallback
    cpu_gpu_sched_script = f"""
import tenzza

with tenzza.connect(
    {str(shell_db)!r}, mode="auto", device="cpu", scheduler="gpu", read_only=True, cpu_threads=2
) as con:
    cnt = con.execute("SELECT COUNT(*) FROM items WHERE val > 10").fetchone()[0]
    assert cnt > 0
    sched = tenzza.scheduler_stats(con)
    assert sched.scheduler_policy == "gpu"
    assert sched.active_scheduler == "cpu"
    assert sched.gpu_fallback_to_cpu_count == 1
    assert sched.last_fallback_reason == "[OWNER:AQE_RUNTIME] cpu_device_selected"
print("TZDB_CPU_DEVICE_FALLBACK_OK")
"""
    res_cpu = _run_isolated_python(cpu_gpu_sched_script)
    assert res_cpu.returncode == 0, f"stdout:\n{res_cpu.stdout}\nstderr:\n{res_cpu.stderr}"
    assert "TZDB_CPU_DEVICE_FALLBACK_OK" in res_cpu.stdout

    # 3. Prepared LogicalTzdbCpuSource statement rebinds cleanly when switching to scheduler='gpu'
    gpu_device = _resolve_gpu_device()
    if gpu_device is not None:
        rebind_script = f"""
import tenzza

with tenzza.connect(
    {str(shell_db)!r}, mode="auto", device={gpu_device!r}, read_only=True, cpu_threads=2
) as con:
    con.execute("PREPARE p_tz AS SELECT COUNT(*) FROM items WHERE val > 10")
    r_auto = con.execute("EXECUTE p_tz").fetchone()
    st_auto = tenzza.status(con)
    assert st_auto.operator_family == "tzdb_cpu_ungrouped_agg", st_auto
    assert st_auto.engine_loaded is False

    con.execute("SET tenzza_scheduler = 'gpu'")
    r_gpu = con.execute("EXECUTE p_tz").fetchone()
    assert r_gpu == r_auto
    st_gpu = tenzza.status(con)
    assert st_gpu.selected_engine == "tenzza", st_gpu
    assert st_gpu.operator_family != "tzdb_cpu_ungrouped_agg", st_gpu
    assert st_gpu.engine_loaded is True
    sched = tenzza.scheduler_stats(con)
    assert sched.scheduler_policy == "gpu"
    assert sched.gpu_scheduler_available is True
print("TZDB_PREPARED_REBIND_OK")
"""
        res_rebind = _run_isolated_python(rebind_script)
        assert res_rebind.returncode == 0, (
            f"stdout:\n{res_rebind.stdout}\nstderr:\n{res_rebind.stderr}"
        )
        assert "TZDB_PREPARED_REBIND_OK" in res_rebind.stdout


def test_concurrent_connections_zero_scheduler_stats_races(tmp_path, monkeypatch):
    import tenzza

    monkeypatch.delenv("TENZZA_SCHEDULER", raising=False)
    db_path = _create_sample_db(tmp_path, row_count=256)

    profiles = [
        ("duckdb", "cpu", "auto", "none", False),
        ("auto", "cpu", "cpu", "cpu", False),
        ("auto", "cpu", "gpu", "cpu", True),
        ("auto", "cpu", "auto", "cpu", False),
        ("duckdb", "cpu", "gpu", "none", False),
        ("auto", "cpu", "gpu", "cpu", True),
        ("auto", "cpu", "cpu", "cpu", False),
        ("auto", "cpu", "gpu", "cpu", True),
    ]
    barrier = threading.Barrier(len(profiles))
    errors: list[str] = []
    err_lock = threading.Lock()
    iterations = 15

    def worker(idx: int, mode: str, device: str, sched: str, exp_active: str, exp_fallback: bool):
        try:
            with tenzza.connect(
                db_path,
                mode=mode,
                device=device,
                scheduler=sched,
                read_only=True,
                cpu_threads=2,
            ) as con:
                barrier.wait(timeout=15)
                for step in range(1, iterations + 1):
                    row = con.execute("SELECT COUNT(*), SUM(amount) FROM events").fetchone()
                    assert row is not None and row[0] == 256
                    stats = tenzza.scheduler_stats(con)
                    assert stats.scheduler_policy == sched, (idx, step, stats)
                    assert stats.active_scheduler == exp_active, (idx, step, stats)
                    if mode == "duckdb":
                        assert stats.cpu_queries_executed == 0, (idx, step, stats)
                        assert stats.gpu_fallback_to_cpu_count == 0, (idx, step, stats)
                    else:
                        assert stats.cpu_queries_executed == step, (idx, step, stats)
                        if exp_fallback:
                            assert stats.gpu_fallback_to_cpu_count == step, (idx, step, stats)
                            assert (
                                stats.last_fallback_reason
                                == "[OWNER:AQE_RUNTIME] cpu_device_selected"
                            ), (idx, step, stats)
                        else:
                            assert stats.gpu_fallback_to_cpu_count == 0, (idx, step, stats)
                            assert stats.last_fallback_reason == "", (idx, step, stats)
        except Exception as exc:  # noqa: BLE001
            with err_lock:
                errors.append(f"worker {idx}: {exc!r}")

    threads = [
        threading.Thread(target=worker, args=(i, *cfg)) for i, cfg in enumerate(profiles)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
        assert not t.is_alive(), "concurrent worker thread timed out"

    assert not errors, "concurrent scheduler stats race(s):\n" + "\n".join(errors)
