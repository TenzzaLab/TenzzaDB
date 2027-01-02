# SPDX-License-Identifier: Apache-2.0
"""Contract tests for default-on lazy `LOAD tenzza;`, GPU-eligibility triggers,
`LOGICAL_PREPARE` decoupling, `tenzza_auto_download`, and structured support codes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_STATUS_COLUMNS: tuple[str, ...] = (
    "extension_version",
    "execution_mode",
    "required",
    "device",
    "engine_loaded",
    "gpu_available",
    "gpu_device_count",
    "active_cpu_threads",
    "max_cpu_cores",
    "native_query_executions",
    "cpu_fallback_executions",
    "native_physical_children",
    "selected_engine",
    "physical_variant",
    "kernel_tier",
    "operator_family",
    "support_code",
    "support_message",
    "expression_fusion_policy",
    "expression_fusion_selected",
    "captured_plans",
    "last_plan_json",
    "native_scan_time_ns",
    "native_append_time_ns",
    "native_compute_time_ns",
    "last_error",
)


def _find_built_extension() -> Path:
    from tenzza._probe import find_extension_path

    ext = find_extension_path()
    if ext is None or not ext.is_file():
        pytest.skip("required tenzza.duckdb_extension is missing")
    return ext


def _find_built_engine() -> Path | None:
    from tenzza._probe import find_engine_library

    return find_engine_library()


def _has_gpu_hardware_node() -> bool:
    if sys.platform == "darwin":
        return os.uname().machine == "arm64"
    return any(
        os.path.exists(node)
        for node in ("/dev/kfd", "/dev/nvidiactl", "/dev/nvidia0", "/dev/dxg")
    )


def _detect_gpu_device() -> str | None:
    configured = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if configured == "cpu":
        return None
    if configured.startswith(("cuda:", "gpu:")):
        return configured
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


def _create_nums_db(tmp_path: Path, row_count: int = 2048) -> Path:
    db_path = tmp_path / "nums.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE nums AS
            SELECT i::BIGINT AS id, (i % 8)::INTEGER AS grp, (i * 3)::BIGINT AS val
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def _run_subprocess(
    code: str,
    *,
    env_overrides: dict[str, str | None] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    # Ensure isolated subprocesses never inherit eager warmup.
    env.pop("BENCH_TENZZA_EAGER_WARMUP", None)
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


_SUBPROCESS_HELPERS = r"""
import json
import os
import time
import duckdb
from tenzza.connection import _export_duckdb_symbols

def open_raw_and_load(ext_path: str, db_path: str = ":memory:", read_only: bool = False):
    _export_duckdb_symbols()
    con = duckdb.connect(
        db_path,
        read_only=read_only,
        config={"allow_unsigned_extensions": "true", "threads": "4"},
    )
    t0 = time.perf_counter()
    con.execute(f"LOAD '{ext_path}'")
    load_ms = (time.perf_counter() - t0) * 1000.0
    return con, load_ms

def read_status(con):
    cur = con.execute("SELECT * FROM tenzza_status()")
    cols = tuple(d[0] for d in cur.description)
    row = cur.fetchone()
    return cols, dict(zip(cols, row))
"""


def test_cold_load_lazy_non_analytical_guards_and_lazy_prepare_rebind() -> None:
    ext = _find_built_extension()
    engine = _find_built_engine()
    gpu_device = _detect_gpu_device()
    if gpu_device is None or engine is None:
        pytest.skip("GPU device and libtenzza_engine required for GPU activation check")

    script = (
        _SUBPROCESS_HELPERS
        + f"""
con, load_ms = open_raw_and_load({str(ext)!r})
cols0, st0 = read_status(con)
cols0_b, st0_b = read_status(con)
assert len(cols0) == 26, len(cols0)
assert st0 == st0_b, "tenzza_status() must never self-mutate"
assert st0["execution_mode"] == "auto", st0
assert st0["device"] == "auto", st0
assert st0["required"] is False, st0
assert st0["engine_loaded"] is False, st0
assert st0["gpu_available"] is False, st0
assert st0["support_code"] == "NOT_EVALUATED", st0

# Zero-GPU constant_row claim must remain intact before GPU readiness probing.
assert con.execute("SELECT 40 + 2").fetchone() == (42,)
_, st_const = read_status(con)
assert st_const["selected_engine"] == "tenzza", st_const
assert st_const["operator_family"] == "constant_row", st_const
assert st_const["engine_loaded"] is False, st_const
assert st_const["gpu_available"] is False, st_const
assert st_const == read_status(con)[1], "zero self-mutation after constant_row"

# DDL, DML, SHOW TABLES, DESCRIBE, catalog functions, plain EXPLAIN, and lazy PREPARE
# must all keep engine_loaded = False.
con.execute("CREATE TABLE scratch(id BIGINT, grp INT, val BIGINT)")
assert read_status(con)[1]["engine_loaded"] is False

con.execute(
    "INSERT INTO scratch SELECT i::BIGINT, (i % 8)::INT, (i * 3)::BIGINT FROM range(512) t(i)"
)
assert read_status(con)[1]["engine_loaded"] is False

assert len(con.execute("SHOW TABLES").fetchall()) >= 1
assert read_status(con)[1]["engine_loaded"] is False

assert len(con.execute("DESCRIBE scratch").fetchall()) == 3
assert read_status(con)[1]["engine_loaded"] is False

assert len(con.execute("SELECT extension_name FROM duckdb_extensions()").fetchall()) >= 1
assert read_status(con)[1]["engine_loaded"] is False

assert len(con.execute("SELECT name FROM sqlite_master").fetchall()) >= 1
assert read_status(con)[1]["engine_loaded"] is False

explain_rows = con.execute("EXPLAIN SELECT grp, SUM(val) FROM scratch GROUP BY grp").fetchall()
assert len(explain_rows) >= 1
assert read_status(con)[1]["engine_loaded"] is False

# Cold PREPARE in auto mode stays lazy (0 dlopen, 0 GPU init).
con.execute(
    "PREPARE lazy_q AS SELECT grp, COUNT(*) AS cnt, SUM(val) AS total "
    "FROM scratch GROUP BY grp ORDER BY grp"
)
_, st_prep = read_status(con)
assert st_prep["engine_loaded"] is False, st_prep
assert st_prep["gpu_available"] is False, st_prep

# First EXECUTE rebinds the lazily prepared plan onto GPU with ZERO prior SET!
rows_exec1 = con.execute("EXECUTE lazy_q").fetchall()
assert len(rows_exec1) == 8
assert sum(r[1] for r in rows_exec1) == 512
assert sum(r[2] for r in rows_exec1) == sum(i * 3 for i in range(512))
_, st_exec1 = read_status(con)
assert st_exec1["selected_engine"] == "tenzza", st_exec1
assert st_exec1["support_code"] == "SUPPORTED", st_exec1
assert st_exec1["engine_loaded"] is True, st_exec1
assert st_exec1["gpu_available"] is True, st_exec1
assert st_exec1["native_query_executions"] >= 1, st_exec1
assert st_exec1 == read_status(con)[1], "zero self-mutation after GPU execution"

# Second EXECUTE also runs on GPU.
rows_exec2 = con.execute("EXECUTE lazy_q").fetchall()
assert rows_exec2 == rows_exec1
_, st_exec2 = read_status(con)
assert st_exec2["selected_engine"] == "tenzza", st_exec2
assert st_exec2["support_code"] == "SUPPORTED", st_exec2

print(json.dumps({{"load_ms": load_ms, "cols": list(cols0)}}))
"""
    )
    proc = _run_subprocess(
        script, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)}
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert tuple(payload["cols"]) == EXPECTED_STATUS_COLUMNS
    assert payload["load_ms"] < 20.0, f"cold LOAD exceeded 20 ms budget: {payload['load_ms']:.2f} ms"


def test_default_on_first_analytical_select_without_set_and_duckdb_mode_disable(
    tmp_path: Path,
) -> None:
    ext = _find_built_extension()
    engine = _find_built_engine()
    gpu_device = _detect_gpu_device()
    if gpu_device is None or engine is None:
        pytest.skip("GPU device and libtenzza_engine required for GPU activation check")

    db_path = _create_nums_db(tmp_path, row_count=2048)
    expected_sum = sum(i * 3 for i in range(2048))

    script = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)

# Immediate analytical SELECT right after LOAD with ZERO prior SET and ZERO prior status()!
assert con.execute("SELECT SUM(val) FROM nums").fetchone() == ({expected_sum},)
_, st_gpu = read_status(con)
assert st_gpu["execution_mode"] == "auto", st_gpu
assert st_gpu["selected_engine"] == "tenzza", st_gpu
assert st_gpu["support_code"] == "SUPPORTED", st_gpu
assert st_gpu["engine_loaded"] is True, st_gpu
assert st_gpu["gpu_available"] is True, st_gpu

# A fresh connection on the same DatabaseInstance activates automatically without SET.
con2 = con.cursor()
assert con2.execute("SELECT COUNT(*), SUM(val) FROM nums").fetchone() == (2048, {expected_sum})
_, st_con2 = read_status(con2)
assert st_con2["selected_engine"] == "tenzza", st_con2
assert st_con2["support_code"] == "SUPPORTED", st_con2
con2.close()

# SET tenzza_execution_mode = 'duckdb' disables GPU cleanly.
con.execute("SET tenzza_execution_mode = 'duckdb'")
assert con.execute("SELECT SUM(val) FROM nums").fetchone() == ({expected_sum},)
_, st_duck = read_status(con)
assert st_duck["execution_mode"] == "duckdb", st_duck
assert st_duck["selected_engine"] == "duckdb", st_duck
assert st_duck["support_code"] == "MODE_DUCKDB", st_duck
assert st_duck["kernel_tier"] == "duckdb_fallback", st_duck
print("DEFAULT_ON_OK")
"""
    )
    proc = _run_subprocess(
        script, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)}
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "DEFAULT_ON_OK" in proc.stdout


def test_cold_prepare_in_gpu_required_mode_uses_local_readiness(tmp_path: Path) -> None:
    ext = _find_built_extension()
    engine = _find_built_engine()
    gpu_device = _detect_gpu_device()
    if gpu_device is None or engine is None:
        pytest.skip("GPU device and libtenzza_engine required for strict GPU PREPARE check")

    db_path = _create_nums_db(tmp_path, row_count=1000)
    expected_sum = sum(i * 3 for i in range(1000))

    script = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)
con.execute("SET tenzza_execution_mode = 'gpu'")
con.execute("SET tenzza_required = true")
con.execute("PREPARE strict_q AS SELECT SUM(val) FROM nums")
_, st = read_status(con)
assert st["selected_engine"] == "tenzza", st
assert st["support_code"] == "SUPPORTED", st
assert st["engine_loaded"] is True, st
assert con.execute("EXECUTE strict_q").fetchone() == ({expected_sum},)
print("COLD_PREPARE_STRICT_OK")
"""
    )
    proc = _run_subprocess(
        script, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)}
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "COLD_PREPARE_STRICT_OK" in proc.stdout


def test_device_cpu_reports_backend_unavailable_in_auto_and_gpu_modes(tmp_path: Path) -> None:
    ext = _find_built_extension()
    db_path = _create_nums_db(tmp_path, row_count=1000)
    expected_sum = sum(i * 3 for i in range(1000))

    script = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)
con.execute("SET tenzza_device = 'cpu'")

# Constant-row zero-GPU claim stays active on device='cpu' with engine_loaded=False.
assert con.execute("SELECT 40 + 2").fetchone() == (42,)
_, st_const = read_status(con)
assert st_const["selected_engine"] == "tenzza", st_const
assert st_const["operator_family"] == "constant_row", st_const
assert st_const["engine_loaded"] is False, st_const

# Analytical SELECT in auto mode on device='cpu' falls back with BACKEND_UNAVAILABLE!
assert con.execute("SELECT SUM(val) FROM nums").fetchone() == ({expected_sum},)
_, st_auto = read_status(con)
assert st_auto["execution_mode"] == "auto", st_auto
assert st_auto["selected_engine"] == "duckdb", st_auto
assert st_auto["support_code"] == "BACKEND_UNAVAILABLE", st_auto
assert st_auto["engine_loaded"] is False, st_auto
assert st_auto == read_status(con)[1], "zero self-mutation on BACKEND_UNAVAILABLE"

# Analytical SELECT in gpu mode on device='cpu' throws and reports BACKEND_UNAVAILABLE!
con.execute("SET tenzza_execution_mode = 'gpu'")
threw = False
try:
    con.execute("SELECT SUM(val) FROM nums").fetchall()
except duckdb.NotImplementedException as exc:
    threw = "BACKEND_UNAVAILABLE" in str(exc)
assert threw, "expected NotImplementedException with BACKEND_UNAVAILABLE"
_, st_gpu = read_status(con)
assert st_gpu["execution_mode"] == "gpu", st_gpu
assert st_gpu["selected_engine"] == "none", st_gpu
assert st_gpu["support_code"] == "BACKEND_UNAVAILABLE", st_gpu
assert st_gpu["engine_loaded"] is False, st_gpu
print("CPU_BACKEND_UNAVAILABLE_OK")
"""
    )
    proc = _run_subprocess(script)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "CPU_BACKEND_UNAVAILABLE_OK" in proc.stdout


def test_tenzza_auto_download_setting_offline_override_and_missing_engine_codes(
    tmp_path: Path,
) -> None:
    ext = _find_built_extension()
    has_gpu_node = _has_gpu_hardware_node()
    expected_missing_code = "ENGINE_NOT_INSTALLED" if has_gpu_node else "NO_GPU_DEVICE"
    db_path = _create_nums_db(tmp_path, row_count=1000)
    expected_sum = sum(i * 3 for i in range(1000))

    # 1. Default setting, SET/RESET, and missing engine support code in auto & gpu modes.
    script_online = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)
assert con.execute("SELECT current_setting('tenzza_auto_download')").fetchone() == (True,)

assert con.execute("SELECT SUM(val) FROM nums").fetchone() == ({expected_sum},)
_, st_online = read_status(con)
assert st_online["selected_engine"] == "duckdb", st_online
assert st_online["support_code"] == {expected_missing_code!r}, st_online
assert "auto-download disabled" not in st_online["support_message"], st_online

con.execute("SET tenzza_auto_download = false")
assert con.execute("SELECT current_setting('tenzza_auto_download')").fetchone() == (False,)
assert con.execute("SELECT SUM(val) FROM nums").fetchone() == ({expected_sum},)
_, st_disabled = read_status(con)
assert st_disabled["selected_engine"] == "duckdb", st_disabled
assert st_disabled["support_code"] == {expected_missing_code!r}, st_disabled
if {has_gpu_node!r}:
    assert "auto-download disabled" in st_disabled["support_message"], st_disabled

con.execute("RESET tenzza_auto_download")
assert con.execute("SELECT current_setting('tenzza_auto_download')").fetchone() == (True,)

# Strict gpu mode surfaces the same structured readiness code instead of generic NATIVE_PLAN_UNAVAILABLE.
con.execute("SET tenzza_execution_mode = 'gpu'")
threw = False
try:
    con.execute("SELECT SUM(val) FROM nums").fetchall()
except duckdb.NotImplementedException as exc:
    threw = {expected_missing_code!r} in str(exc)
assert threw, "expected NotImplementedException with structured readiness code"
_, st_strict = read_status(con)
assert st_strict["selected_engine"] == "none", st_strict
assert st_strict["support_code"] == {expected_missing_code!r}, st_strict
print("AUTO_DOWNLOAD_AND_MISSING_CODE_OK")
"""
    )
    proc_online = _run_subprocess(
        script_online,
        env_overrides={
            "TENZZA_ENGINE_LIBRARY": "/nonexistent/tenzza/libtenzza_engine.so",
            "TENZZA_OFFLINE": None,
        },
    )
    assert proc_online.returncode == 0, (
        f"stdout:\n{proc_online.stdout}\nstderr:\n{proc_online.stderr}"
    )
    assert "AUTO_DOWNLOAD_AND_MISSING_CODE_OK" in proc_online.stdout

    # 2. TENZZA_OFFLINE=1 overrides tenzza_auto_download=true cleanly.
    if has_gpu_node:
        script_offline = (
            _SUBPROCESS_HELPERS
            + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)
assert con.execute("SELECT current_setting('tenzza_auto_download')").fetchone() == (True,)
assert con.execute("SELECT SUM(val) FROM nums").fetchone() == ({expected_sum},)
_, st_off = read_status(con)
assert st_off["selected_engine"] == "duckdb", st_off
assert st_off["support_code"] == "ENGINE_NOT_INSTALLED", st_off
assert "auto-download disabled" in st_off["support_message"], st_off
print("TENZZA_OFFLINE_OK")
"""
        )
        proc_offline = _run_subprocess(
            script_offline,
            env_overrides={
                "TENZZA_ENGINE_LIBRARY": "/nonexistent/tenzza/libtenzza_engine.so",
                "TENZZA_OFFLINE": "1",
            },
        )
        assert proc_offline.returncode == 0, (
            f"stdout:\n{proc_offline.stdout}\nstderr:\n{proc_offline.stderr}"
        )
        assert "TENZZA_OFFLINE_OK" in proc_offline.stdout


def test_driver_unsupported_code_when_engine_probe_finds_no_usable_device(
    tmp_path: Path,
) -> None:
    ext = _find_built_extension()
    engine = _find_built_engine()
    if not _has_gpu_hardware_node() or engine is None:
        pytest.skip("GPU device node and libtenzza_engine required to test probe failure")

    db_path = _create_nums_db(tmp_path, row_count=1000)
    expected_sum = sum(i * 3 for i in range(1000))

    script = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)
# Engine loads cleanly on Query #1 (no prior status/SET), but CUDA_VISIBLE_DEVICES=""
# makes device probe fail -> DRIVER_UNSUPPORTED in auto and gpu modes.
assert con.execute("SELECT SUM(val) FROM nums").fetchone() == ({expected_sum},)
_, st_auto = read_status(con)
assert st_auto["selected_engine"] == "duckdb", st_auto
assert st_auto["support_code"] == "DRIVER_UNSUPPORTED", st_auto

con.execute("SET tenzza_execution_mode = 'gpu'")
threw = False
try:
    con.execute("SELECT SUM(val) FROM nums").fetchall()
except duckdb.NotImplementedException as exc:
    threw = "DRIVER_UNSUPPORTED" in str(exc)
assert threw, "expected NotImplementedException with DRIVER_UNSUPPORTED"
_, st_gpu = read_status(con)
assert st_gpu["selected_engine"] == "none", st_gpu
assert st_gpu["support_code"] == "DRIVER_UNSUPPORTED", st_gpu
print("DRIVER_UNSUPPORTED_OK")
"""
    )
    proc = _run_subprocess(
        script,
        env_overrides={
            "TENZZA_ENGINE_LIBRARY": str(engine),
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
        },
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "DRIVER_UNSUPPORTED_OK" in proc.stdout


def test_checkpoint_and_force_checkpoint_keep_engine_unloaded(tmp_path: Path) -> None:
    ext = _find_built_extension()
    db_path = tmp_path / "ckpt.duckdb"

    script = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=False)
con.execute("CREATE TABLE t(x BIGINT)")
con.execute("INSERT INTO t VALUES (1), (2), (3)")
con.execute("CHECKPOINT")
_, st1 = read_status(con)
assert st1["engine_loaded"] is False, st1
assert st1["gpu_available"] is False, st1

con.execute("FORCE CHECKPOINT")
_, st2 = read_status(con)
assert st2["engine_loaded"] is False, st2
assert st2["gpu_available"] is False, st2

# Even under strict gpu + required mode, CHECKPOINT and FORCE CHECKPOINT never throw or load GPU.
con.execute("SET tenzza_execution_mode = 'gpu'")
con.execute("SET tenzza_required = true")
con.execute("CHECKPOINT")
con.execute("FORCE CHECKPOINT")
_, st3 = read_status(con)
assert st3["engine_loaded"] is False, st3
assert st3["gpu_available"] is False, st3
print("CHECKPOINT_LAZY_OK")
"""
    )
    proc = _run_subprocess(script)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "CHECKPOINT_LAZY_OK" in proc.stdout


def test_warm_cpu_fallback_prepared_does_not_spuriously_rebind_after_lazy_prepare(
    tmp_path: Path,
) -> None:
    ext = _find_built_extension()
    engine = _find_built_engine()
    gpu_device = _detect_gpu_device()
    if gpu_device is None or engine is None:
        pytest.skip("GPU device and libtenzza_engine required for lazy prepare rebind check")

    db_path = _create_nums_db(tmp_path, row_count=1000)
    expected_sum = sum(i * 3 for i in range(1000))

    script = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)

# 1. Cold PREPARE in auto mode stays lazy and records selected_engine='duckdb'.
con.execute("PREPARE lazy_q AS SELECT SUM(val) FROM nums")
_, st_prep = read_status(con)
assert st_prep["engine_loaded"] is False, st_prep
assert st_prep["selected_engine"] == "duckdb", st_prep

# 2. First EXECUTE rebinds lazy_q onto GPU.
assert con.execute("EXECUTE lazy_q").fetchone() == ({expected_sum},)
_, st_exec = read_status(con)
assert st_exec["selected_engine"] == "tenzza", st_exec
assert st_exec["support_code"] == "SUPPORTED", st_exec
assert st_exec["engine_loaded"] is True, st_exec

# 3. Warm CPU-fallback prepared statement (duckdb_extensions()) must NOT rebind on EXECUTE!
con.execute("PREPARE ext_q AS SELECT extension_name FROM duckdb_extensions()")
_, st_before = read_status(con)
captured_before = st_before["captured_plans"]

for _ in range(3):
    rows = con.execute("EXECUTE ext_q").fetchall()
    assert len(rows) >= 1

_, st_after = read_status(con)
assert st_after["captured_plans"] == captured_before, (
    f"warm CPU-fallback EXECUTE spuriously rebound: {{captured_before}} -> {{st_after['captured_plans']}}"
)
print("NO_SPURIOUS_REBIND_OK")
"""
    )
    proc = _run_subprocess(
        script, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)}
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "NO_SPURIOUS_REBIND_OK" in proc.stdout


def test_c_api_duckdb_prepare_strict_gpu_and_lazy_auto(tmp_path: Path) -> None:
    libduckdb = PROJECT_ROOT / "extension" / "build" / "release" / "src" / "libduckdb.so"
    if not libduckdb.is_file():
        pytest.skip("requires built libduckdb.so for DuckDB C API duckdb_prepare test")
    engine = _find_built_engine()
    gpu_device = _detect_gpu_device()
    if gpu_device is None or engine is None:
        pytest.skip("GPU device and libtenzza_engine required for C API prepare check")

    db_path = _create_nums_db(tmp_path, row_count=1000)
    expected_sum = sum(i * 3 for i in range(1000))

    c_api_harness = f"""
import ctypes

class DuckDBResult(ctypes.Structure):
    _fields_ = [
        ("deprecated_column_count", ctypes.c_uint64),
        ("deprecated_row_count", ctypes.c_uint64),
        ("deprecated_rows_changed", ctypes.c_uint64),
        ("deprecated_columns", ctypes.c_void_p),
        ("deprecated_error_message", ctypes.c_char_p),
        ("internal_data", ctypes.c_void_p),
    ]

lib = ctypes.CDLL({str(libduckdb)!r})
lib.duckdb_create_config.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_create_config.restype = ctypes.c_int
lib.duckdb_set_config.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
lib.duckdb_set_config.restype = ctypes.c_int
lib.duckdb_destroy_config.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_open_ext.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
lib.duckdb_open_ext.restype = ctypes.c_int
lib.duckdb_close.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_connect.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_connect.restype = ctypes.c_int
lib.duckdb_disconnect.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_query.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(DuckDBResult)]
lib.duckdb_query.restype = ctypes.c_int
lib.duckdb_prepare.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_prepare.restype = ctypes.c_int
lib.duckdb_prepare_error.argtypes = [ctypes.c_void_p]
lib.duckdb_prepare_error.restype = ctypes.c_char_p
lib.duckdb_execute_prepared.argtypes = [ctypes.c_void_p, ctypes.POINTER(DuckDBResult)]
lib.duckdb_execute_prepared.restype = ctypes.c_int
lib.duckdb_destroy_prepare.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_destroy_result.argtypes = [ctypes.POINTER(DuckDBResult)]
lib.duckdb_value_varchar.argtypes = [ctypes.POINTER(DuckDBResult), ctypes.c_uint64, ctypes.c_uint64]
lib.duckdb_value_varchar.restype = ctypes.c_void_p
lib.duckdb_value_boolean.argtypes = [ctypes.POINTER(DuckDBResult), ctypes.c_uint64, ctypes.c_uint64]
lib.duckdb_value_boolean.restype = ctypes.c_bool
lib.duckdb_value_int64.argtypes = [ctypes.POINTER(DuckDBResult), ctypes.c_uint64, ctypes.c_uint64]
lib.duckdb_value_int64.restype = ctypes.c_int64
lib.duckdb_free.argtypes = [ctypes.c_void_p]

def open_c_con(path: str):
    cfg = ctypes.c_void_p()
    assert lib.duckdb_create_config(ctypes.byref(cfg)) == 0
    assert lib.duckdb_set_config(cfg, b"access_mode", b"READ_ONLY") == 0
    db = ctypes.c_void_p()
    err = ctypes.c_char_p()
    rc = lib.duckdb_open_ext(path.encode(), ctypes.byref(db), cfg, ctypes.byref(err))
    lib.duckdb_destroy_config(ctypes.byref(cfg))
    assert rc == 0, f"open failed: {{err.value}}"
    con = ctypes.c_void_p()
    assert lib.duckdb_connect(db, ctypes.byref(con)) == 0
    return db, con

def run_sql(con, sql: str):
    res = DuckDBResult()
    rc = lib.duckdb_query(con, sql.encode(), ctypes.byref(res))
    lib.duckdb_destroy_result(ctypes.byref(res))
    assert rc == 0, f"query failed: {{sql}}"

def read_c_status(con):
    res = DuckDBResult()
    rc = lib.duckdb_query(
        con,
        b"SELECT engine_loaded, selected_engine, support_code FROM tenzza_status()",
        ctypes.byref(res),
    )
    assert rc == 0
    eng_loaded = bool(lib.duckdb_value_boolean(ctypes.byref(res), 0, 0))
    sel_ptr = lib.duckdb_value_varchar(ctypes.byref(res), 1, 0)
    code_ptr = lib.duckdb_value_varchar(ctypes.byref(res), 2, 0)
    sel = ctypes.string_at(sel_ptr).decode()
    code = ctypes.string_at(code_ptr).decode()
    lib.duckdb_free(sel_ptr)
    lib.duckdb_free(code_ptr)
    lib.duckdb_destroy_result(ctypes.byref(res))
    return eng_loaded, sel, code
"""

    # (a1) Strict gpu + device='cpu': duckdb_prepare MUST reject with BACKEND_UNAVAILABLE!
    script_cpu = (
        c_api_harness
        + f"""
db, con = open_c_con({str(db_path)!r})
run_sql(con, "SET tenzza_execution_mode = 'gpu'")
run_sql(con, "SET tenzza_device = 'cpu'")
run_sql(con, "SET tenzza_required = true")
stmt = ctypes.c_void_p()
rc = lib.duckdb_prepare(con, b"SELECT SUM(val) FROM nums", ctypes.byref(stmt))
err = lib.duckdb_prepare_error(stmt)
err_text = err.decode() if err else ""
lib.duckdb_destroy_prepare(ctypes.byref(stmt))
assert rc != 0 and "BACKEND_UNAVAILABLE" in err_text, (rc, err_text)
eng_loaded, sel, code = read_c_status(con)
assert eng_loaded is False and sel == "none" and code == "BACKEND_UNAVAILABLE", (eng_loaded, sel, code)
lib.duckdb_disconnect(ctypes.byref(con))
lib.duckdb_close(ctypes.byref(db))
print("C_API_GPU_CPU_REJECT_OK")
"""
    )
    p1 = _run_subprocess(script_cpu, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)})
    assert p1.returncode == 0, f"stdout:\n{p1.stdout}\nstderr:\n{p1.stderr}"
    assert "C_API_GPU_CPU_REJECT_OK" in p1.stdout

    # (a2) Strict gpu + auto: duckdb_extensions() fails at prepare WITHOUT loading GPU;
    #      analytical prepare loads eagerly and executes on GPU!
    script_strict = (
        c_api_harness
        + f"""
db, con = open_c_con({str(db_path)!r})
run_sql(con, "SET tenzza_execution_mode = 'gpu'")
run_sql(con, "SET tenzza_required = true")

stmt_ext = ctypes.c_void_p()
rc_ext = lib.duckdb_prepare(con, b"SELECT extension_name FROM duckdb_extensions()", ctypes.byref(stmt_ext))
err_ext = lib.duckdb_prepare_error(stmt_ext)
err_ext_text = err_ext.decode() if err_ext else ""
lib.duckdb_destroy_prepare(ctypes.byref(stmt_ext))
assert rc_ext != 0 and "NATIVE_PLAN_UNAVAILABLE" in err_ext_text, (rc_ext, err_ext_text)
eng_loaded, sel, code = read_c_status(con)
assert eng_loaded is False, f"duckdb_extensions() must not load GPU in strict mode: {{(eng_loaded, sel, code)}}"

stmt_gpu = ctypes.c_void_p()
rc_gpu = lib.duckdb_prepare(con, b"SELECT SUM(val) FROM nums", ctypes.byref(stmt_gpu))
assert rc_gpu == 0, lib.duckdb_prepare_error(stmt_gpu)
eng_loaded2, sel2, code2 = read_c_status(con)
assert eng_loaded2 is True and sel2 == "tenzza" and code2 == "SUPPORTED", (eng_loaded2, sel2, code2)

res = DuckDBResult()
assert lib.duckdb_execute_prepared(stmt_gpu, ctypes.byref(res)) == 0
got = lib.duckdb_value_int64(ctypes.byref(res), 0, 0)
lib.duckdb_destroy_result(ctypes.byref(res))
lib.duckdb_destroy_prepare(ctypes.byref(stmt_gpu))
assert got == {expected_sum}, got
lib.duckdb_disconnect(ctypes.byref(con))
lib.duckdb_close(ctypes.byref(db))
print("C_API_STRICT_OK")
"""
    )
    p2 = _run_subprocess(script_strict, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)})
    assert p2.returncode == 0, f"stdout:\n{p2.stdout}\nstderr:\n{p2.stderr}"
    assert "C_API_STRICT_OK" in p2.stdout

    # (a3) Auto mode cold duckdb_prepare stays lazy, then duckdb_execute_prepared rebinds onto GPU!
    script_auto = (
        c_api_harness
        + f"""
db, con = open_c_con({str(db_path)!r})
stmt = ctypes.c_void_p()
assert lib.duckdb_prepare(con, b"SELECT SUM(val) FROM nums", ctypes.byref(stmt)) == 0
eng_loaded, sel, code = read_c_status(con)
assert eng_loaded is False and sel == "duckdb", (eng_loaded, sel, code)

res = DuckDBResult()
assert lib.duckdb_execute_prepared(stmt, ctypes.byref(res)) == 0
got = lib.duckdb_value_int64(ctypes.byref(res), 0, 0)
lib.duckdb_destroy_result(ctypes.byref(res))
lib.duckdb_destroy_prepare(ctypes.byref(stmt))
assert got == {expected_sum}, got
eng_loaded2, sel2, code2 = read_c_status(con)
assert eng_loaded2 is True and sel2 == "tenzza" and code2 == "SUPPORTED", (eng_loaded2, sel2, code2)
lib.duckdb_disconnect(ctypes.byref(con))
lib.duckdb_close(ctypes.byref(db))
print("C_API_AUTO_LAZY_REBIND_OK")
"""
    )
    p3 = _run_subprocess(script_auto, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)})
    assert p3.returncode == 0, f"stdout:\n{p3.stdout}\nstderr:\n{p3.stderr}"
    assert "C_API_AUTO_LAZY_REBIND_OK" in p3.stdout


def test_deferred_prepare_strict_gpu_and_required_fail_closed_on_cpu_device(
    tmp_path: Path,
) -> None:
    ext = _find_built_extension()
    engine = _find_built_engine()
    gpu_device = _detect_gpu_device()
    db_path = _create_nums_db(tmp_path, row_count=1000)
    expected_sum = sum(i * 3 for i in range(1000))
    can_verify_gpu_recovery = gpu_device is not None and engine is not None

    # 1. SQL PREPARE deferred in auto mode MUST fail closed (0 dlopen) on EXECUTE when
    #    mode='gpu' or required=true with device='cpu', including repeated EXECUTE, and
    #    still rebind cleanly onto GPU once device='auto' is restored.
    script_sql = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)
con.execute("PREPARE q_def AS SELECT SUM(val) FROM nums")
_, st_prep = read_status(con)
assert st_prep["engine_loaded"] is False and st_prep["selected_engine"] == "duckdb", st_prep

# (a) mode='gpu' + device='cpu' fails closed on 1st and 2nd EXECUTE with 0 dlopen.
con.execute("SET tenzza_execution_mode = 'gpu'")
con.execute("SET tenzza_device = 'cpu'")
for attempt in (1, 2):
    threw = False
    try:
        con.execute("EXECUTE q_def").fetchall()
    except duckdb.NotImplementedException as exc:
        msg = str(exc)
        threw = "NATIVE_PLAN_UNAVAILABLE" in msg and "BACKEND_UNAVAILABLE" in msg
    assert threw, f"attempt {{attempt}}: expected BACKEND_UNAVAILABLE"
    _, st = read_status(con)
    assert st["engine_loaded"] is False, st
    assert st["selected_engine"] == "none", st
    assert st["support_code"] == "BACKEND_UNAVAILABLE", st

# (b) mode='auto' + required=true + device='cpu' also fails closed with 0 dlopen.
con.execute("SET tenzza_execution_mode = 'auto'")
con.execute("SET tenzza_required = true")
threw_req = False
try:
    con.execute("EXECUTE q_def").fetchall()
except duckdb.NotImplementedException as exc:
    msg = str(exc)
    threw_req = "NATIVE_PLAN_UNAVAILABLE" in msg and "BACKEND_UNAVAILABLE" in msg
assert threw_req, "required=true + device='cpu' must fail closed"
_, st_req = read_status(con)
assert st_req["engine_loaded"] is False, st_req
assert st_req["selected_engine"] == "none", st_req
assert st_req["support_code"] == "BACKEND_UNAVAILABLE", st_req

if {can_verify_gpu_recovery!r}:
    con.execute("SET tenzza_device = 'auto'")
    assert con.execute("EXECUTE q_def").fetchone() == ({expected_sum},)
    _, st_gpu = read_status(con)
    assert st_gpu["engine_loaded"] is True, st_gpu
    assert st_gpu["selected_engine"] == "tenzza", st_gpu
    assert st_gpu["support_code"] == "SUPPORTED", st_gpu
print("SQL_DEFERRED_STRICT_CPU_FAIL_CLOSED_OK")
"""
    )
    env_ov = {"TENZZA_ENGINE_LIBRARY": str(engine)} if engine is not None else None
    proc_sql = _run_subprocess(script_sql, env_overrides=env_ov)
    assert proc_sql.returncode == 0, f"stdout:\n{proc_sql.stdout}\nstderr:\n{proc_sql.stderr}"
    assert "SQL_DEFERRED_STRICT_CPU_FAIL_CLOSED_OK" in proc_sql.stdout

    # 2. C API duckdb_prepare deferred in auto mode MUST fail closed (0 dlopen) on
    #    duckdb_execute_prepared under mode='gpu' or required=true with device='cpu'.
    libduckdb = PROJECT_ROOT / "extension" / "build" / "release" / "src" / "libduckdb.so"
    if not libduckdb.is_file():
        return
    script_c = f"""
import ctypes

class DuckDBResult(ctypes.Structure):
    _fields_ = [
        ("deprecated_column_count", ctypes.c_uint64),
        ("deprecated_row_count", ctypes.c_uint64),
        ("deprecated_rows_changed", ctypes.c_uint64),
        ("deprecated_columns", ctypes.c_void_p),
        ("deprecated_error_message", ctypes.c_char_p),
        ("internal_data", ctypes.c_void_p),
    ]

lib = ctypes.CDLL({str(libduckdb)!r})
lib.duckdb_create_config.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_create_config.restype = ctypes.c_int
lib.duckdb_set_config.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
lib.duckdb_set_config.restype = ctypes.c_int
lib.duckdb_destroy_config.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_open_ext.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
lib.duckdb_open_ext.restype = ctypes.c_int
lib.duckdb_close.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_connect.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_connect.restype = ctypes.c_int
lib.duckdb_disconnect.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_query.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(DuckDBResult)]
lib.duckdb_query.restype = ctypes.c_int
lib.duckdb_prepare.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_prepare.restype = ctypes.c_int
lib.duckdb_execute_prepared.argtypes = [ctypes.c_void_p, ctypes.POINTER(DuckDBResult)]
lib.duckdb_execute_prepared.restype = ctypes.c_int
lib.duckdb_result_error.argtypes = [ctypes.POINTER(DuckDBResult)]
lib.duckdb_result_error.restype = ctypes.c_char_p
lib.duckdb_destroy_prepare.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_destroy_result.argtypes = [ctypes.POINTER(DuckDBResult)]
lib.duckdb_value_varchar.argtypes = [ctypes.POINTER(DuckDBResult), ctypes.c_uint64, ctypes.c_uint64]
lib.duckdb_value_varchar.restype = ctypes.c_void_p
lib.duckdb_value_boolean.argtypes = [ctypes.POINTER(DuckDBResult), ctypes.c_uint64, ctypes.c_uint64]
lib.duckdb_value_boolean.restype = ctypes.c_bool
lib.duckdb_free.argtypes = [ctypes.c_void_p]

cfg = ctypes.c_void_p()
assert lib.duckdb_create_config(ctypes.byref(cfg)) == 0
assert lib.duckdb_set_config(cfg, b"access_mode", b"READ_ONLY") == 0
db = ctypes.c_void_p()
err = ctypes.c_char_p()
assert lib.duckdb_open_ext({str(db_path)!r}.encode(), ctypes.byref(db), cfg, ctypes.byref(err)) == 0
lib.duckdb_destroy_config(ctypes.byref(cfg))
con = ctypes.c_void_p()
assert lib.duckdb_connect(db, ctypes.byref(con)) == 0

def run_sql(sql: str):
    res = DuckDBResult()
    rc = lib.duckdb_query(con, sql.encode(), ctypes.byref(res))
    lib.duckdb_destroy_result(ctypes.byref(res))
    assert rc == 0, sql

def read_c_status():
    res = DuckDBResult()
    assert lib.duckdb_query(con, b"SELECT engine_loaded, selected_engine, support_code FROM tenzza_status()", ctypes.byref(res)) == 0
    eng = bool(lib.duckdb_value_boolean(ctypes.byref(res), 0, 0))
    p_sel = lib.duckdb_value_varchar(ctypes.byref(res), 1, 0)
    p_code = lib.duckdb_value_varchar(ctypes.byref(res), 2, 0)
    sel = ctypes.string_at(p_sel).decode()
    code = ctypes.string_at(p_code).decode()
    lib.duckdb_free(p_sel)
    lib.duckdb_free(p_code)
    lib.duckdb_destroy_result(ctypes.byref(res))
    return eng, sel, code

stmt = ctypes.c_void_p()
assert lib.duckdb_prepare(con, b"SELECT SUM(val) FROM nums", ctypes.byref(stmt)) == 0
assert read_c_status()[:2] == (False, "duckdb")

for setup in (
    ("SET tenzza_execution_mode = 'gpu'", "SET tenzza_device = 'cpu'"),
    ("SET tenzza_execution_mode = 'auto'", "SET tenzza_required = true", "SET tenzza_device = 'cpu'"),
):
    for s in setup:
        run_sql(s)
    res = DuckDBResult()
    rc = lib.duckdb_execute_prepared(stmt, ctypes.byref(res))
    err_b = lib.duckdb_result_error(ctypes.byref(res))
    err_s = err_b.decode() if err_b else ""
    lib.duckdb_destroy_result(ctypes.byref(res))
    assert rc != 0 and "BACKEND_UNAVAILABLE" in err_s, (rc, err_s)
    assert read_c_status() == (False, "none", "BACKEND_UNAVAILABLE")

lib.duckdb_destroy_prepare(ctypes.byref(stmt))
lib.duckdb_disconnect(ctypes.byref(con))
lib.duckdb_close(ctypes.byref(db))
print("C_API_DEFERRED_STRICT_CPU_FAIL_CLOSED_OK")
"""
    proc_c = _run_subprocess(script_c, env_overrides=env_ov)
    assert proc_c.returncode == 0, f"stdout:\n{proc_c.stdout}\nstderr:\n{proc_c.stderr}"
    assert "C_API_DEFERRED_STRICT_CPU_FAIL_CLOSED_OK" in proc_c.stdout


def test_duckdb_mode_prepare_rebinds_when_switching_to_auto_or_gpu(
    tmp_path: Path,
) -> None:
    ext = _find_built_extension()
    engine = _find_built_engine()
    gpu_device = _detect_gpu_device()
    if gpu_device is None or engine is None:
        pytest.skip("GPU device and libtenzza_engine required for duckdb->auto/gpu rebind check")

    db_path = _create_nums_db(tmp_path, row_count=1000)
    expected_sum = sum(i * 3 for i in range(1000))

    # 1. SQL PREPARE in duckdb mode stays on duckdb while mode='duckdb', then cleanly
    #    rebinds onto GPU when switching to mode='auto' or mode='gpu', and fails closed
    #    under mode='gpu' + device='cpu'.
    script_sql = (
        _SUBPROCESS_HELPERS
        + f"""
con, _ = open_raw_and_load({str(ext)!r}, {str(db_path)!r}, read_only=True)
con.execute("SET tenzza_execution_mode = 'duckdb'")
con.execute("PREPARE q_to_auto AS SELECT SUM(val) FROM nums")
con.execute("PREPARE q_to_gpu AS SELECT COUNT(*), SUM(val) FROM nums")
con.execute("PREPARE q_to_strict_cpu AS SELECT SUM(val) FROM nums")

# Executing while still in duckdb mode must stay on duckdb with 0 dlopen.
assert con.execute("EXECUTE q_to_auto").fetchone() == ({expected_sum},)
_, st_duck = read_status(con)
assert st_duck["engine_loaded"] is False, st_duck
assert st_duck["selected_engine"] == "duckdb", st_duck
assert st_duck["support_code"] == "MODE_DUCKDB", st_duck

# Switching to mode='gpu' + device='cpu' BEFORE engine load fails closed with 0 dlopen.
con.execute("SET tenzza_execution_mode = 'gpu'")
con.execute("SET tenzza_device = 'cpu'")
threw_cpu = False
try:
    con.execute("EXECUTE q_to_strict_cpu").fetchall()
except duckdb.NotImplementedException as exc:
    threw_cpu = "BACKEND_UNAVAILABLE" in str(exc)
assert threw_cpu, "expected BACKEND_UNAVAILABLE after duckdb->gpu+cpu switch"
_, st_cpu = read_status(con)
assert st_cpu["engine_loaded"] is False and st_cpu["support_code"] == "BACKEND_UNAVAILABLE", st_cpu

# Switching to mode='auto' + device='auto' rebinds q_to_auto onto GPU!
con.execute("SET tenzza_device = 'auto'")
con.execute("SET tenzza_execution_mode = 'auto'")
assert con.execute("EXECUTE q_to_auto").fetchone() == ({expected_sum},)
_, st_auto = read_status(con)
assert st_auto["engine_loaded"] is True, st_auto
assert st_auto["selected_engine"] == "tenzza", st_auto
assert st_auto["support_code"] == "SUPPORTED", st_auto

# Switching to mode='gpu' rebinds q_to_gpu onto GPU!
con.execute("SET tenzza_execution_mode = 'gpu'")
assert con.execute("EXECUTE q_to_gpu").fetchone() == (1000, {expected_sum})
_, st_gpu = read_status(con)
assert st_gpu["engine_loaded"] is True, st_gpu
assert st_gpu["selected_engine"] == "tenzza", st_gpu
assert st_gpu["support_code"] == "SUPPORTED", st_gpu
print("SQL_DUCKDB_PREPARE_REBIND_OK")
"""
    )
    proc_sql = _run_subprocess(script_sql, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)})
    assert proc_sql.returncode == 0, f"stdout:\n{proc_sql.stdout}\nstderr:\n{proc_sql.stderr}"
    assert "SQL_DUCKDB_PREPARE_REBIND_OK" in proc_sql.stdout

    # 2. C API duckdb_prepare in duckdb mode rebinds cleanly onto GPU after switching to auto.
    libduckdb = PROJECT_ROOT / "extension" / "build" / "release" / "src" / "libduckdb.so"
    if not libduckdb.is_file():
        return
    script_c = f"""
import ctypes

class DuckDBResult(ctypes.Structure):
    _fields_ = [
        ("deprecated_column_count", ctypes.c_uint64),
        ("deprecated_row_count", ctypes.c_uint64),
        ("deprecated_rows_changed", ctypes.c_uint64),
        ("deprecated_columns", ctypes.c_void_p),
        ("deprecated_error_message", ctypes.c_char_p),
        ("internal_data", ctypes.c_void_p),
    ]

lib = ctypes.CDLL({str(libduckdb)!r})
lib.duckdb_create_config.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_create_config.restype = ctypes.c_int
lib.duckdb_set_config.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
lib.duckdb_set_config.restype = ctypes.c_int
lib.duckdb_destroy_config.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_open_ext.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
lib.duckdb_open_ext.restype = ctypes.c_int
lib.duckdb_close.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_connect.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_connect.restype = ctypes.c_int
lib.duckdb_disconnect.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_query.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(DuckDBResult)]
lib.duckdb_query.restype = ctypes.c_int
lib.duckdb_prepare.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_prepare.restype = ctypes.c_int
lib.duckdb_execute_prepared.argtypes = [ctypes.c_void_p, ctypes.POINTER(DuckDBResult)]
lib.duckdb_execute_prepared.restype = ctypes.c_int
lib.duckdb_destroy_prepare.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.duckdb_destroy_result.argtypes = [ctypes.POINTER(DuckDBResult)]
lib.duckdb_value_varchar.argtypes = [ctypes.POINTER(DuckDBResult), ctypes.c_uint64, ctypes.c_uint64]
lib.duckdb_value_varchar.restype = ctypes.c_void_p
lib.duckdb_value_boolean.argtypes = [ctypes.POINTER(DuckDBResult), ctypes.c_uint64, ctypes.c_uint64]
lib.duckdb_value_boolean.restype = ctypes.c_bool
lib.duckdb_value_int64.argtypes = [ctypes.POINTER(DuckDBResult), ctypes.c_uint64, ctypes.c_uint64]
lib.duckdb_value_int64.restype = ctypes.c_int64
lib.duckdb_free.argtypes = [ctypes.c_void_p]

cfg = ctypes.c_void_p()
assert lib.duckdb_create_config(ctypes.byref(cfg)) == 0
assert lib.duckdb_set_config(cfg, b"access_mode", b"READ_ONLY") == 0
db = ctypes.c_void_p()
err = ctypes.c_char_p()
assert lib.duckdb_open_ext({str(db_path)!r}.encode(), ctypes.byref(db), cfg, ctypes.byref(err)) == 0
lib.duckdb_destroy_config(ctypes.byref(cfg))
con = ctypes.c_void_p()
assert lib.duckdb_connect(db, ctypes.byref(con)) == 0

def run_sql(sql: str):
    res = DuckDBResult()
    rc = lib.duckdb_query(con, sql.encode(), ctypes.byref(res))
    lib.duckdb_destroy_result(ctypes.byref(res))
    assert rc == 0, sql

def read_c_status():
    res = DuckDBResult()
    assert lib.duckdb_query(con, b"SELECT engine_loaded, selected_engine, support_code FROM tenzza_status()", ctypes.byref(res)) == 0
    eng = bool(lib.duckdb_value_boolean(ctypes.byref(res), 0, 0))
    p_sel = lib.duckdb_value_varchar(ctypes.byref(res), 1, 0)
    p_code = lib.duckdb_value_varchar(ctypes.byref(res), 2, 0)
    sel = ctypes.string_at(p_sel).decode()
    code = ctypes.string_at(p_code).decode()
    lib.duckdb_free(p_sel)
    lib.duckdb_free(p_code)
    lib.duckdb_destroy_result(ctypes.byref(res))
    return eng, sel, code

run_sql("SET tenzza_execution_mode = 'duckdb'")
stmt = ctypes.c_void_p()
assert lib.duckdb_prepare(con, b"SELECT SUM(val) FROM nums", ctypes.byref(stmt)) == 0
assert read_c_status() == (False, "duckdb", "MODE_DUCKDB")

run_sql("SET tenzza_execution_mode = 'auto'")
res = DuckDBResult()
assert lib.duckdb_execute_prepared(stmt, ctypes.byref(res)) == 0
got = lib.duckdb_value_int64(ctypes.byref(res), 0, 0)
lib.duckdb_destroy_result(ctypes.byref(res))
assert got == {expected_sum}, got
assert read_c_status() == (True, "tenzza", "SUPPORTED")

lib.duckdb_destroy_prepare(ctypes.byref(stmt))
lib.duckdb_disconnect(ctypes.byref(con))
lib.duckdb_close(ctypes.byref(db))
print("C_API_DUCKDB_PREPARE_REBIND_OK")
"""
    proc_c = _run_subprocess(script_c, env_overrides={"TENZZA_ENGINE_LIBRARY": str(engine)})
    assert proc_c.returncode == 0, f"stdout:\n{proc_c.stdout}\nstderr:\n{proc_c.stderr}"
    assert "C_API_DUCKDB_PREPARE_REBIND_OK" in proc_c.stdout


