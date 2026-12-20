# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for verification.core, verification.differential, and verification.perf_gate."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.compare import (
    compare,
    compare_query_results,
    digest,
    encode,
)
from verification.core.gpu_probe import (
    TenzzaDeviceMemory,
    is_gpu_device,
    require_gpu_executed,
    resolve_device,
)
from verification.core.oracle import (
    TENZZA_STATUS_COLUMNS,
    TENZZA_STORAGE_STATS_COLUMNS,
    read_status,
    read_storage_stats,
    scoped_env,
    sql_quote_path,
)
from verification.differential import physical
from verification.perf_gate.common import geomean, smooth_geomean_s
from verification.perf_gate.gate_check import evaluate_gates


def test_status_and_storage_schemas_match_v2_freeze() -> None:
    assert len(TENZZA_STATUS_COLUMNS) == 26
    assert "last_error" in TENZZA_STATUS_COLUMNS
    assert "native_query_executions" in TENZZA_STATUS_COLUMNS
    assert "expression_fusion_policy" in TENZZA_STATUS_COLUMNS
    assert "expression_fusion_selected" in TENZZA_STATUS_COLUMNS
    assert "last_plan_json" in TENZZA_STATUS_COLUMNS
    assert len(TENZZA_STORAGE_STATS_COLUMNS) == 9


def test_gpu_probe_device_resolution_and_anti_false_green() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("gpu") == "cuda:0"
    assert resolve_device("gpu:2") == "cuda:2"
    assert resolve_device("cuda:1") == "cuda:1"
    assert is_gpu_device("cuda:0") is True
    assert is_gpu_device("gpu") is True
    assert is_gpu_device("cpu") is False

    # Anti-false-green guard allows CPU runs with 0 GPU cases.
    require_gpu_executed({"gpu_cases_executed": 0}, device="cpu")
    # Passes when GPU cases executed > 0.
    require_gpu_executed({"gpu_cases_executed": 5}, device="cuda:0")
    # Fails closed when GPU target executed 0 GPU cases.
    with pytest.raises(RuntimeError, match="Anti-false-green"):
        require_gpu_executed({"gpu_cases_executed": 0}, device="cuda:0")
    with pytest.raises(RuntimeError, match="Anti-false-green"):
        require_gpu_executed({"gpu_cases_executed": 0}, device="gpu")


def test_core_comparators_and_oracle_helpers() -> None:
    ans_a = {"types": ["INTEGER", "VARCHAR"], "rows": [[1, "a"], [2, "b"]]}
    ans_b = {"types": ["INTEGER", "VARCHAR"], "rows": [[2, "b"], [1, "a"]]}
    assert compare(ans_a, ans_b, ordered=False) == ""
    assert compare(ans_a, ans_b, ordered=True) != ""
    assert digest(ans_a, ordered=False) == digest(ans_b, ordered=False)
    assert encode(1.5)[0] == "f"

    ok, _reason = compare_query_results(
        [(1, "alpha"), (2, "beta")],
        [(2, "beta"), (1, "alpha")],
        "SELECT id, name FROM t",
    )
    assert ok is True

    assert sql_quote_path("/tmp/a'b.db") == "/tmp/a''b.db"
    with scoped_env({"TENZZA_UNIT_TEST_TMP": "42"}):
        assert os.environ.get("TENZZA_UNIT_TEST_TMP") == "42"
    assert "TENZZA_UNIT_TEST_TMP" not in os.environ

    class _MockConn:
        def status(self):
            return {"selected_engine": "tenzza", "last_error": ""}

        def storage_stats(self):
            return {"eviction_count": 0, "resident_bytes": 1024}

    assert read_status(_MockConn())["selected_engine"] == "tenzza"
    assert read_storage_stats(_MockConn())["resident_bytes"] == 1024


def test_differential_physical_profiles_zero_retired_cache_settings() -> None:
    assert physical.FORCE == "TENZZA_FORCE_VARIANT"
    plans = physical.profiles()
    assert len(plans) > 0
    for plan in plans:
        for setting_name in plan["settings"]:
            assert setting_name.startswith("tenzza_")
            assert "cache" not in setting_name
            assert "update_many" not in setting_name
    snap = physical.telemetry({
        "execution_mode": "gpu",
        "operator_family": "agg",
        "support_code": "SUPPORTED",
        "expression_fusion_policy": "auto",
        "expression_fusion_selected": True,
        "last_error": "",
    })
    assert snap["execution_mode"] == "gpu"
    assert snap["expression_fusion_selected"] is True


def test_perf_gate_math_and_threshold_evaluator() -> None:
    assert math.isclose(geomean([4.0, 9.0]), 6.0, rel_tol=1e-9)
    assert math.isclose(smooth_geomean_s([0.01, 0.01], shift_s=0.01), 0.01, rel_tol=1e-9)

    ok_verdict = evaluate_gates(
        report_43q={
            "queries_total": 43,
            "queries_passed": 43,
            "gpu_cases_executed": 43,
            "cold_sum_s": 2.45,
            "hot_sum_ms": 212.0,
            "peak_vram_gib": 18.2,
            "evictions_before": 0,
            "evictions_after": 0,
        },
        report_39q={
            "queries_total": 39,
            "queries_passed": 39,
            "gpu_cases_executed": 39,
            "geomean_speedup": 17.8,
        },
        report_random_30q={
            "queries_total": 30,
            "queries_passed": 30,
            "gpu_cases_executed": 30,
            "hot_gm_ms": 24.5,
            "evictions_delta": 0,
        },
    )
    assert ok_verdict["passed"] is True
    assert ok_verdict["verdict"] == "PASS"

    fail_verdict = evaluate_gates(
        report_43q={
            "queries_total": 43,
            "queries_passed": 43,
            "gpu_cases_executed": 43,
            "cold_sum_s": 3.5,
            "hot_sum_ms": 260.0,
            "peak_vram_gib": 22.0,
            "evictions_before": 0,
            "evictions_after": 2,
        }
    )
    assert fail_verdict["passed"] is False
    assert fail_verdict["verdict"] == "FAIL"


def test_tenzza_device_memory_pure_c_abi_binding() -> None:
    import ctypes
    import numpy as np

    storage: dict[int, bytearray] = {}
    next_addr = [0x1000]
    sync_calls = [0]

    class _FakeFn:
        def __init__(self, impl):
            self._impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._impl(*args)

    def _dev_count(out_ptr):
        out_ptr._obj.value = 1
        return 0

    def _alloc(nbytes, out_ptr, _dev_id):
        addr = next_addr[0]
        next_addr[0] += max(64, int(nbytes.value))
        storage[addr] = bytearray(int(nbytes.value))
        out_ptr._obj.value = addr
        return 0

    def _free(ptr, _dev_id):
        storage.pop(int(ptr.value), None)
        return 0

    def _h2d(d_dst, h_src, nbytes, _dev_id):
        n = int(nbytes.value)
        storage[int(d_dst.value)][:n] = ctypes.string_at(int(h_src.value), n)
        return 0

    def _d2h(h_dst, d_src, nbytes, _dev_id):
        n = int(nbytes.value)
        buf = bytes(storage[int(d_src.value)][:n])
        ctypes.memmove(int(h_dst.value), buf, n)
        return 0

    def _memset(d_dst, byte_val, nbytes, _dev_id):
        n = int(nbytes.value)
        storage[int(d_dst.value)][:n] = bytes([int(byte_val) & 0xFF]) * n
        return 0

    def _sync(_dev_id):
        sync_calls[0] += 1
        return 0

    class _FakeEngineLib:
        tenzza_device_count = _FakeFn(_dev_count)
        tenzza_device_alloc = _FakeFn(_alloc)
        tenzza_device_free = _FakeFn(_free)
        tenzza_memcpy_h2d = _FakeFn(_h2d)
        tenzza_memcpy_d2h = _FakeFn(_d2h)
        tenzza_device_memset = _FakeFn(_memset)
        tenzza_device_sync = _FakeFn(_sync)

    mem = TenzzaDeviceMemory(_FakeEngineLib(), device_id=0, track=True)
    assert mem.device_count() == 1
    src = np.array([10, 20, 30, 40], dtype=np.int64)
    d_ptr = mem.upload(src)
    got = mem.download(d_ptr, 4, np.int64)
    assert got.tolist() == [10, 20, 30, 40]
    mem.memset(d_ptr, 0, src.nbytes)
    assert mem.download(d_ptr, 4, np.int64).tolist() == [0, 0, 0, 0]
    mem.free_all()
    assert sync_calls[0] == 1
    assert not storage
