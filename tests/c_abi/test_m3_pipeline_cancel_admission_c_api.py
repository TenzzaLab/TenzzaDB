# SPDX-License-Identifier: Apache-2.0
"""Direct ctypes C ABI tests for Milestone M3 subsystems in libtenzza_engine.so.

Covers all 16 new pure-C11 M3 symbols (engine/include/tenzza_primitives_api.h):
  1. Cooperative CancellationToken (6):
     tenzza_cancel_token_{create,trigger,is_cancelled,device_flag,bind_thread,destroy}
  2. VRAM-Aware GpuAdmissionGate (3):
     tenzza_admission_{acquire,release,stats}
  3. MorselPipeline & Multi-Stream StreamRing (6):
     tenzza_morsel_plan_compute,
     tenzza_stream_ring_{create,get_stream,record_and_wait,sync_all,destroy}
  4. Fast Pinned D2H Batch Transfer (1):
     tenzza_memcpy_d2h_pinned_batch
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tenzza._probe import find_engine_library, is_gpu_available  # noqa: E402
from tests.c_abi.engine_mem import EngineGpuMemory  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen M3 Status & Enum Constants (tenzza_version.h, tenzza_primitives_api.h)
# ---------------------------------------------------------------------------

TENZZA_OK = 0
TENZZA_ERR_CANCELLED = -11

TENZZA_PRIM_OK = 0
TENZZA_PRIM_ERR_INVALID_ARG = -1
TENZZA_PRIM_ERR_CANCELLED = -7

TENZZA_ADMISSION_LANE_FAST = 0
TENZZA_ADMISSION_LANE_HEAVY = 1
TENZZA_ADMISSION_LANE_MORSEL_SPILL = 2

M3_EXPORTED_SYMBOLS: tuple[str, ...] = (
    # CancellationToken (6)
    "tenzza_cancel_token_create",
    "tenzza_cancel_token_trigger",
    "tenzza_cancel_token_is_cancelled",
    "tenzza_cancel_token_device_flag",
    "tenzza_cancel_token_bind_thread",
    "tenzza_cancel_token_destroy",
    # GpuAdmissionGate (3)
    "tenzza_admission_acquire",
    "tenzza_admission_release",
    "tenzza_admission_stats",
    # MorselPipeline & StreamRing (6)
    "tenzza_morsel_plan_compute",
    "tenzza_stream_ring_create",
    "tenzza_stream_ring_get_stream",
    "tenzza_stream_ring_record_and_wait",
    "tenzza_stream_ring_sync_all",
    "tenzza_stream_ring_destroy",
    # Fast Pinned D2H Batch Transfer (1)
    "tenzza_memcpy_d2h_pinned_batch",
)

# ---------------------------------------------------------------------------
# Frozen M3 ctypes Struct Mirrors (verified against engine/tests/canary_cxx23.cpp)
# ---------------------------------------------------------------------------


class TenzzaMemoryArbitratorStats(ctypes.Structure):
    _fields_ = [
        ("total_vram_bytes", ctypes.c_uint64),
        ("effective_budget_bytes", ctypes.c_uint64),
        ("store_live_bytes", ctypes.c_uint64),
        ("store_pinned_bytes", ctypes.c_uint64),
        ("query_live_bytes", ctypes.c_uint64),
        ("query_peak_bytes", ctypes.c_uint64),
        ("query_pool_cached_bytes", ctypes.c_uint64),
        ("scratch_live_bytes", ctypes.c_uint64),
        ("host_spill_live_bytes", ctypes.c_uint64),
        ("host_spill_peak_bytes", ctypes.c_uint64),
        ("spill_out_bytes_total", ctypes.c_uint64),
        ("spill_in_bytes_total", ctypes.c_uint64),
        ("driver_alloc_count", ctypes.c_uint64),
        ("slab_reuse_count", ctypes.c_uint64),
        ("reclaim_tier1_count", ctypes.c_uint64),
        ("reclaim_tier2_count", ctypes.c_uint64),
        ("reclaim_tier3_spill_count", ctypes.c_uint64),
        ("unified_memory", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
    ]


class TenzzaAdmissionRequest(ctypes.Structure):
    _fields_ = [
        ("query_id", ctypes.c_uint64),
        ("estimated_vram_bytes", ctypes.c_uint64),
        ("cancel_token_handle", ctypes.c_uint64),
        ("timeout_ms", ctypes.c_uint32),
        ("allow_morsel_spill", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class TenzzaAdmissionGrant(ctypes.Structure):
    _fields_ = [
        ("grant_id", ctypes.c_uint64),
        ("granted_vram_bytes", ctypes.c_uint64),
        ("recommended_morsel_rows", ctypes.c_uint64),
        ("lane", ctypes.c_uint8),
        ("use_morsel_pipeline", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
    ]


class TenzzaAdmissionStats(ctypes.Structure):
    _fields_ = [
        ("fast_lane_admitted", ctypes.c_uint64),
        ("heavy_lane_admitted", ctypes.c_uint64),
        ("morsel_spill_admitted", ctypes.c_uint64),
        ("queued_waiters", ctypes.c_uint64),
        ("total_wait_events", ctypes.c_uint64),
        ("cancelled_while_waiting", ctypes.c_uint64),
        ("active_grants", ctypes.c_uint64),
        ("reserved_vram_bytes", ctypes.c_uint64),
    ]


class TenzzaMorselPlan(ctypes.Structure):
    _fields_ = [
        ("total_rows", ctypes.c_uint64),
        ("morsel_rows", ctypes.c_uint64),
        ("num_streams", ctypes.c_uint32),
        ("adaptive_resident_fast_path", ctypes.c_uint8),
        ("force_morsel_mode", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("estimated_vram_bytes", ctypes.c_uint64),
        ("available_vram_bytes", ctypes.c_uint64),
    ]


class TenzzaMorselRange(ctypes.Structure):
    _fields_ = [
        ("morsel_idx", ctypes.c_uint32),
        ("stream_slot", ctypes.c_uint32),
        ("row_offset", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
    ]


assert ctypes.sizeof(TenzzaMemoryArbitratorStats) == 144
assert ctypes.sizeof(TenzzaAdmissionRequest) == 32
assert ctypes.sizeof(TenzzaAdmissionGrant) == 32
assert ctypes.sizeof(TenzzaAdmissionStats) == 64
assert ctypes.sizeof(TenzzaMorselPlan) == 40
assert ctypes.sizeof(TenzzaMorselRange) == 24


# ---------------------------------------------------------------------------
# ABI Binder & Fixtures
# ---------------------------------------------------------------------------


def bind_m3_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind all 16 M3 C ABI symbols plus memory/VRAM telemetry helpers."""
    # CancellationToken (6)
    lib.tenzza_cancel_token_create.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64)]
    lib.tenzza_cancel_token_create.restype = ctypes.c_int32

    lib.tenzza_cancel_token_trigger.argtypes = [ctypes.c_uint64]
    lib.tenzza_cancel_token_trigger.restype = ctypes.c_int32

    lib.tenzza_cancel_token_is_cancelled.argtypes = [ctypes.c_uint64]
    lib.tenzza_cancel_token_is_cancelled.restype = ctypes.c_int32

    lib.tenzza_cancel_token_device_flag.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.tenzza_cancel_token_device_flag.restype = ctypes.c_int32

    lib.tenzza_cancel_token_bind_thread.argtypes = [ctypes.c_uint64]
    lib.tenzza_cancel_token_bind_thread.restype = ctypes.c_int32

    lib.tenzza_cancel_token_destroy.argtypes = [ctypes.c_uint64]
    lib.tenzza_cancel_token_destroy.restype = ctypes.c_int32

    # GpuAdmissionGate (3)
    lib.tenzza_admission_acquire.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(TenzzaAdmissionRequest),
        ctypes.POINTER(TenzzaAdmissionGrant),
    ]
    lib.tenzza_admission_acquire.restype = ctypes.c_int32

    lib.tenzza_admission_release.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    lib.tenzza_admission_release.restype = ctypes.c_int32

    lib.tenzza_admission_stats.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(TenzzaAdmissionStats),
    ]
    lib.tenzza_admission_stats.restype = ctypes.c_int32

    # MorselPipeline & StreamRing (6)
    lib.tenzza_morsel_plan_compute.argtypes = [
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(TenzzaMorselPlan),
    ]
    lib.tenzza_morsel_plan_compute.restype = ctypes.c_int32

    lib.tenzza_stream_ring_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.tenzza_stream_ring_create.restype = ctypes.c_int32

    lib.tenzza_stream_ring_get_stream.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.tenzza_stream_ring_get_stream.restype = ctypes.c_int32

    lib.tenzza_stream_ring_record_and_wait.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.tenzza_stream_ring_record_and_wait.restype = ctypes.c_int32

    lib.tenzza_stream_ring_sync_all.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.tenzza_stream_ring_sync_all.restype = ctypes.c_int32

    lib.tenzza_stream_ring_destroy.argtypes = [ctypes.c_uint64]
    lib.tenzza_stream_ring_destroy.restype = ctypes.c_int32

    # Fast Pinned D2H Batch Transfer (1)
    lib.tenzza_memcpy_d2h_pinned_batch.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.tenzza_memcpy_d2h_pinned_batch.restype = ctypes.c_int32

    # Memory / VRAM stats helpers
    lib.tenzza_mem_arbitrator_stats.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(TenzzaMemoryArbitratorStats),
    ]
    lib.tenzza_mem_arbitrator_stats.restype = ctypes.c_int32

    lib.tenzza_device_vram_stats.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.tenzza_device_vram_stats.restype = ctypes.c_int32
    return lib


@pytest.fixture(scope="module")
def m3_lib() -> ctypes.CDLL:
    if not is_gpu_available():
        pytest.skip("M3 C ABI tests require an available CUDA or ROCm/HIP GPU")
    lib_path = find_engine_library()
    if lib_path is None or not lib_path.is_file():
        pytest.skip("libtenzza_engine shared library is not built")
    lib = ctypes.CDLL(str(lib_path))
    return bind_m3_abi(lib)


def _read_admission_stats(lib: ctypes.CDLL, device_id: int = 0) -> TenzzaAdmissionStats:
    stats = TenzzaAdmissionStats()
    rc = int(lib.tenzza_admission_stats(device_id, ctypes.byref(stats)))
    assert rc == TENZZA_PRIM_OK, f"tenzza_admission_stats failed with rc={rc}"
    return stats


def _admission_headroom_bytes(lib: ctypes.CDLL, device_id: int = 0) -> int:
    """Compute available admission headroom matching GpuAdmissionGate::QueryHeadroomOutsideLock."""
    mstats = TenzzaMemoryArbitratorStats()
    rc = int(lib.tenzza_mem_arbitrator_stats(device_id, ctypes.byref(mstats)))
    assert rc == TENZZA_PRIM_OK, f"tenzza_mem_arbitrator_stats failed with rc={rc}"
    total_vram = int(mstats.total_vram_bytes) or (8192 * 1024 * 1024)
    soft_ceiling = (
        int(mstats.effective_budget_bytes)
        if int(mstats.effective_budget_bytes) > 0
        else (total_vram * 78) // 100
    )
    store_live = int(mstats.store_live_bytes)
    store_pinned = int(mstats.store_pinned_bytes)
    if store_live < soft_ceiling:
        headroom = soft_ceiling - store_live
    elif store_pinned < soft_ceiling:
        headroom = soft_ceiling - store_pinned
    else:
        headroom = soft_ceiling
    assert headroom > 0, f"Expected positive GPU VRAM admission headroom, got {headroom}"
    return headroom


# ---------------------------------------------------------------------------
# 0. Pure-CPU ABI Layout & Symbol Count Sanity
# ---------------------------------------------------------------------------


def test_m3_abi_struct_layouts_pure_cpu() -> None:
    """Verify frozen M3 pure-C11 struct byte sizes and zero PyTorch dependency."""
    assert "torch" not in sys.modules
    assert len(M3_EXPORTED_SYMBOLS) == 16
    assert ctypes.sizeof(TenzzaAdmissionRequest) == 32
    assert ctypes.sizeof(TenzzaAdmissionGrant) == 32
    assert ctypes.sizeof(TenzzaAdmissionStats) == 64
    assert ctypes.sizeof(TenzzaMorselPlan) == 40
    assert ctypes.sizeof(TenzzaMorselRange) == 24
    assert TENZZA_PRIM_ERR_CANCELLED == -7
    assert TENZZA_ERR_CANCELLED == -11


def test_m3_all_16_symbols_exported(m3_lib: ctypes.CDLL) -> None:
    """Confirm all 16 M3 C ABI symbols resolve cleanly on libtenzza_engine."""
    for sym in M3_EXPORTED_SYMBOLS:
        assert getattr(m3_lib, sym, None) is not None, f"Missing M3 symbol: {sym}"


# ---------------------------------------------------------------------------
# 1. Cooperative CancellationToken C ABI (6 symbols)
# ---------------------------------------------------------------------------


def test_cancel_token_lifecycle_device_flag_bind_and_sub_ms_trigger(
    m3_lib: ctypes.CDLL,
) -> None:
    """Verify CancellationToken create, device_flag, bind_thread, <1ms trigger, and destroy safety."""
    # Safe 0-handle operations
    assert int(m3_lib.tenzza_cancel_token_is_cancelled(0)) == 0
    assert int(m3_lib.tenzza_cancel_token_destroy(0)) == TENZZA_PRIM_OK
    assert int(m3_lib.tenzza_cancel_token_bind_thread(0)) == TENZZA_PRIM_OK

    # Null output argument fails cleanly
    assert int(m3_lib.tenzza_cancel_token_create(0, None)) == TENZZA_PRIM_ERR_INVALID_ARG
    d_flag_null = ctypes.c_void_p(0)
    assert int(m3_lib.tenzza_cancel_token_device_flag(0, ctypes.byref(d_flag_null))) != 0

    tok = ctypes.c_uint64(0)
    rc = int(m3_lib.tenzza_cancel_token_create(0, ctypes.byref(tok)))
    assert rc == TENZZA_PRIM_OK
    handle = int(tok.value)
    assert handle != 0

    try:
        assert int(m3_lib.tenzza_cancel_token_is_cancelled(handle)) == 0

        d_flag = ctypes.c_void_p(0)
        rc = int(m3_lib.tenzza_cancel_token_device_flag(handle, ctypes.byref(d_flag)))
        assert rc == TENZZA_PRIM_OK
        assert d_flag.value not in (None, 0), "Expected non-null device-mapped abort flag pointer"

        # Bind & unbind on host thread
        assert int(m3_lib.tenzza_cancel_token_bind_thread(handle)) == TENZZA_PRIM_OK
        try:
            # Trigger must be lock-free and propagate to is_cancelled == 1 in < 1 ms
            t0 = time.perf_counter()
            rc_trig = int(m3_lib.tenzza_cancel_token_trigger(handle))
            cancelled = int(m3_lib.tenzza_cancel_token_is_cancelled(handle))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert rc_trig == TENZZA_PRIM_OK
            assert cancelled == 1
            assert elapsed_ms < 1.0, f"cancel trigger took {elapsed_ms:.3f} ms (expected < 1 ms)"

            # Idempotent re-trigger stays cancelled
            assert int(m3_lib.tenzza_cancel_token_trigger(handle)) == TENZZA_PRIM_OK
            assert int(m3_lib.tenzza_cancel_token_is_cancelled(handle)) == 1
        finally:
            assert int(m3_lib.tenzza_cancel_token_bind_thread(0)) == TENZZA_PRIM_OK
    finally:
        rc_destroy = int(m3_lib.tenzza_cancel_token_destroy(handle))
        assert rc_destroy == TENZZA_PRIM_OK

    # Re-destroy & post-destroy query safety (must never crash)
    rc_redestroy = int(m3_lib.tenzza_cancel_token_destroy(handle))
    assert rc_redestroy in (TENZZA_PRIM_OK, TENZZA_PRIM_ERR_INVALID_ARG)
    assert int(m3_lib.tenzza_cancel_token_is_cancelled(handle)) == 0


def test_cancel_token_cross_thread_visibility(m3_lib: ctypes.CDLL) -> None:
    """Verify cross-thread trigger is visible to another bound thread in < 1 ms."""
    tok = ctypes.c_uint64(0)
    assert int(m3_lib.tenzza_cancel_token_create(0, ctypes.byref(tok))) == TENZZA_PRIM_OK
    handle = int(tok.value)
    ready = threading.Event()
    observed_ts: list[float] = []

    def _watcher() -> None:
        assert int(m3_lib.tenzza_cancel_token_bind_thread(handle)) == TENZZA_PRIM_OK
        try:
            ready.set()
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                if int(m3_lib.tenzza_cancel_token_is_cancelled(handle)) == 1:
                    observed_ts.append(time.perf_counter())
                    return
        finally:
            m3_lib.tenzza_cancel_token_bind_thread(0)

    try:
        th = threading.Thread(target=_watcher)
        th.start()
        assert ready.wait(timeout=2.0)
        t_trig = time.perf_counter()
        assert int(m3_lib.tenzza_cancel_token_trigger(handle)) == TENZZA_PRIM_OK
        th.join(timeout=2.0)
        assert not th.is_alive()
        assert len(observed_ts) == 1
        delta_ms = (observed_ts[0] - t_trig) * 1000.0
        assert delta_ms < 2.0, f"Cross-thread cancel visibility took {delta_ms:.3f} ms"
    finally:
        m3_lib.tenzza_cancel_token_destroy(handle)


# ---------------------------------------------------------------------------
# 2. MorselPlan Compute C ABI (1 symbol)
# ---------------------------------------------------------------------------


def test_morsel_plan_compute_resident_fast_path_force_morsel_and_1b_rows(
    m3_lib: ctypes.CDLL,
) -> None:
    """Verify adaptive resident fast path, forced morsel sizing, and 1B-row out-of-core plan."""
    assert int(m3_lib.tenzza_morsel_plan_compute(0, 1000, 16, 1, 0, None)) == (
        TENZZA_PRIM_ERR_INVALID_ARG
    )

    # Case 1: Small VRAM-resident table fitting comfortably inside VRAM -> adaptive fast path
    plan_fast = TenzzaMorselPlan()
    rc = int(
        m3_lib.tenzza_morsel_plan_compute(
            0,
            1_000_000,
            16,
            1,  # is_vram_resident
            0,  # force_morsel
            ctypes.byref(plan_fast),
        )
    )
    assert rc == TENZZA_PRIM_OK
    assert int(plan_fast.total_rows) == 1_000_000
    assert int(plan_fast.adaptive_resident_fast_path) == 1
    assert int(plan_fast.force_morsel_mode) == 0
    assert int(plan_fast.morsel_rows) == 1_000_000
    assert int(plan_fast.available_vram_bytes) > 0
    assert int(plan_fast.estimated_vram_bytes) > 0

    # Case 2: Resident table with force_morsel=1 -> multi-morsel streaming plan
    plan_forced = TenzzaMorselPlan()
    rc = int(
        m3_lib.tenzza_morsel_plan_compute(
            0,
            8_000_000,
            32,
            1,  # is_vram_resident
            1,  # force_morsel
            ctypes.byref(plan_forced),
        )
    )
    assert rc == TENZZA_PRIM_OK
    assert int(plan_forced.total_rows) == 8_000_000
    assert int(plan_forced.adaptive_resident_fast_path) == 0
    assert int(plan_forced.force_morsel_mode) == 1
    assert 262_144 <= int(plan_forced.morsel_rows) <= 4_194_304, (
        f"Expected morsel_rows in [262144, 4194304], got {plan_forced.morsel_rows}"
    )
    assert int(plan_forced.num_streams) in (2, 3), (
        f"Expected num_streams in {{2, 3}}, got {plan_forced.num_streams}"
    )

    # Case 3: 1B-row out-of-core table (total_rows = 1_000_000_000) -> bounded morsel streaming
    plan_1b = TenzzaMorselPlan()
    rc = int(
        m3_lib.tenzza_morsel_plan_compute(
            0,
            1_000_000_000,
            64,
            0,  # is_vram_resident
            0,  # force_morsel
            ctypes.byref(plan_1b),
        )
    )
    assert rc == TENZZA_PRIM_OK
    assert int(plan_1b.total_rows) == 1_000_000_000
    assert int(plan_1b.adaptive_resident_fast_path) == 0
    assert 262_144 <= int(plan_1b.morsel_rows) <= 4_194_304, (
        f"1B-row morsel_rows out of bounds: {plan_1b.morsel_rows}"
    )
    assert int(plan_1b.num_streams) in (2, 3), (
        f"1B-row num_streams out of bounds: {plan_1b.num_streams}"
    )
    assert int(plan_1b.available_vram_bytes) > 0
    assert int(plan_1b.estimated_vram_bytes) > 0


# ---------------------------------------------------------------------------
# 3. Multi-Stream StreamRing C ABI (5 symbols)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_streams", [2, 3])
def test_stream_ring_create_get_sync_and_cancelled_wait_under_2ms(
    m3_lib: ctypes.CDLL, num_streams: int
) -> None:
    """Verify 2/3-stream StreamRing creation, opaque handles, clean sync, and <2ms cancel abort."""
    assert int(m3_lib.tenzza_stream_ring_destroy(0)) == TENZZA_PRIM_OK
    assert int(m3_lib.tenzza_stream_ring_create(0, num_streams, None)) == (
        TENZZA_PRIM_ERR_INVALID_ARG
    )

    ring = ctypes.c_uint64(0)
    rc = int(m3_lib.tenzza_stream_ring_create(0, num_streams, ctypes.byref(ring)))
    assert rc == TENZZA_PRIM_OK
    ring_h = int(ring.value)
    assert ring_h != 0

    tok = ctypes.c_uint64(0)
    assert int(m3_lib.tenzza_cancel_token_create(0, ctypes.byref(tok))) == TENZZA_PRIM_OK
    tok_h = int(tok.value)

    try:
        seen_streams: set[int] = set()
        for slot in range(num_streams):
            stream_ptr = ctypes.c_void_p(0)
            rc_get = int(
                m3_lib.tenzza_stream_ring_get_stream(ring_h, slot, ctypes.byref(stream_ptr))
            )
            assert rc_get == TENZZA_PRIM_OK
            assert stream_ptr.value not in (None, 0), f"slot {slot} returned null stream"
            seen_streams.add(int(stream_ptr.value))
        assert len(seen_streams) == num_streams, "Expected distinct stream handles per ring slot"

        # Out-of-bounds slot rejected cleanly
        bad_stream = ctypes.c_void_p(0)
        assert int(
            m3_lib.tenzza_stream_ring_get_stream(ring_h, num_streams, ctypes.byref(bad_stream))
        ) != TENZZA_PRIM_OK

        # Clean wait without cancel token and with untriggered cancel token
        for slot in range(num_streams):
            assert int(m3_lib.tenzza_stream_ring_record_and_wait(ring_h, slot, 0)) == (
                TENZZA_PRIM_OK
            )
            assert int(m3_lib.tenzza_stream_ring_record_and_wait(ring_h, slot, tok_h)) == (
                TENZZA_PRIM_OK
            )
        assert int(m3_lib.tenzza_stream_ring_sync_all(ring_h, 0)) == TENZZA_PRIM_OK
        assert int(m3_lib.tenzza_stream_ring_sync_all(ring_h, tok_h)) == TENZZA_PRIM_OK

        # Trigger token -> record_and_wait & sync_all must abort with CANCELLED (-7) in < 2 ms
        assert int(m3_lib.tenzza_cancel_token_trigger(tok_h)) == TENZZA_PRIM_OK

        t0 = time.perf_counter()
        rc_wait = int(m3_lib.tenzza_stream_ring_record_and_wait(ring_h, 0, tok_h))
        wait_ms = (time.perf_counter() - t0) * 1000.0
        assert rc_wait == TENZZA_PRIM_ERR_CANCELLED, (
            f"Expected TENZZA_PRIM_ERR_CANCELLED (-7), got {rc_wait}"
        )
        assert wait_ms < 2.0, f"Cancelled record_and_wait took {wait_ms:.3f} ms (expected < 2 ms)"

        t1 = time.perf_counter()
        rc_sync = int(m3_lib.tenzza_stream_ring_sync_all(ring_h, tok_h))
        sync_ms = (time.perf_counter() - t1) * 1000.0
        assert rc_sync == TENZZA_PRIM_ERR_CANCELLED, (
            f"Expected TENZZA_PRIM_ERR_CANCELLED (-7) from sync_all, got {rc_sync}"
        )
        assert sync_ms < 2.0, f"Cancelled sync_all took {sync_ms:.3f} ms (expected < 2 ms)"
    finally:
        m3_lib.tenzza_cancel_token_destroy(tok_h)
        assert int(m3_lib.tenzza_stream_ring_destroy(ring_h)) == TENZZA_PRIM_OK


# ---------------------------------------------------------------------------
# 4. VRAM-Aware GpuAdmissionGate C ABI (3 symbols)
# ---------------------------------------------------------------------------


def test_admission_fast_heavy_and_morsel_spill_lanes(m3_lib: ctypes.CDLL) -> None:
    """Verify Fast Lane, Heavy Lane, and Morsel Spill Lane grants & stats accounting."""
    assert int(m3_lib.tenzza_admission_release(0, 0)) == TENZZA_PRIM_OK
    assert int(m3_lib.tenzza_admission_stats(0, None)) == TENZZA_PRIM_ERR_INVALID_ARG
    assert int(m3_lib.tenzza_admission_acquire(0, None, None)) == TENZZA_PRIM_ERR_INVALID_ARG

    eff_budget = _admission_headroom_bytes(m3_lib, 0)
    st0 = _read_admission_stats(m3_lib, 0)
    assert int(st0.active_grants) == 0

    # 1. Fast Lane: small request (2 MiB) -> immediate grant on FAST lane
    req_fast = TenzzaAdmissionRequest(
        query_id=101,
        estimated_vram_bytes=2 * 1024 * 1024,
        cancel_token_handle=0,
        timeout_ms=5000,
        allow_morsel_spill=1,
    )
    grant_fast = TenzzaAdmissionGrant()
    rc = int(m3_lib.tenzza_admission_acquire(0, ctypes.byref(req_fast), ctypes.byref(grant_fast)))
    assert rc == TENZZA_PRIM_OK
    try:
        assert int(grant_fast.grant_id) != 0
        assert int(grant_fast.lane) == TENZZA_ADMISSION_LANE_FAST
        assert int(grant_fast.granted_vram_bytes) > 0
        st_mid = _read_admission_stats(m3_lib, 0)
        assert int(st_mid.fast_lane_admitted) >= int(st0.fast_lane_admitted) + 1
        assert int(st_mid.active_grants) >= 1
    finally:
        assert int(m3_lib.tenzza_admission_release(0, grant_fast.grant_id)) == TENZZA_PRIM_OK

    # 2. Heavy Lane: exceeds fast-lane cap (512 MiB) while fitting cleanly within headroom
    heavy_bytes = max(513 * 1024 * 1024, int(eff_budget * 0.45))
    heavy_bytes = min(heavy_bytes, int(eff_budget * 0.80))
    req_heavy = TenzzaAdmissionRequest(
        query_id=102,
        estimated_vram_bytes=heavy_bytes,
        cancel_token_handle=0,
        timeout_ms=5000,
        allow_morsel_spill=0,
    )
    grant_heavy = TenzzaAdmissionGrant()
    st_before_heavy = _read_admission_stats(m3_lib, 0)
    rc = int(
        m3_lib.tenzza_admission_acquire(0, ctypes.byref(req_heavy), ctypes.byref(grant_heavy))
    )
    assert rc == TENZZA_PRIM_OK, f"Heavy lane acquire({heavy_bytes}) failed rc={rc}"
    try:
        assert int(grant_heavy.grant_id) != 0
        assert int(grant_heavy.lane) == TENZZA_ADMISSION_LANE_HEAVY
        assert int(grant_heavy.granted_vram_bytes) > 0
        st_heavy = _read_admission_stats(m3_lib, 0)
        assert int(st_heavy.heavy_lane_admitted) >= int(st_before_heavy.heavy_lane_admitted) + 1
        assert int(st_heavy.reserved_vram_bytes) >= int(grant_heavy.granted_vram_bytes)
    finally:
        assert int(m3_lib.tenzza_admission_release(0, grant_heavy.grant_id)) == TENZZA_PRIM_OK

    # 3. Morsel Spill Lane: request exceeding total VRAM with allow_morsel_spill=1
    oversized_bytes = max(eff_budget * 4, 64 * 1024 * 1024 * 1024)
    req_spill = TenzzaAdmissionRequest(
        query_id=103,
        estimated_vram_bytes=oversized_bytes,
        cancel_token_handle=0,
        timeout_ms=5000,
        allow_morsel_spill=1,
    )
    grant_spill = TenzzaAdmissionGrant()
    st_before_spill = _read_admission_stats(m3_lib, 0)
    rc = int(
        m3_lib.tenzza_admission_acquire(0, ctypes.byref(req_spill), ctypes.byref(grant_spill))
    )
    assert rc == TENZZA_PRIM_OK, f"Morsel spill acquire failed rc={rc}"
    try:
        assert int(grant_spill.grant_id) != 0
        assert int(grant_spill.lane) == TENZZA_ADMISSION_LANE_MORSEL_SPILL
        assert int(grant_spill.use_morsel_pipeline) == 1
        assert int(grant_spill.recommended_morsel_rows) > 0
        st_spill = _read_admission_stats(m3_lib, 0)
        assert int(st_spill.morsel_spill_admitted) >= int(st_before_spill.morsel_spill_admitted) + 1
    finally:
        assert int(m3_lib.tenzza_admission_release(0, grant_spill.grant_id)) == TENZZA_PRIM_OK

    st_final = _read_admission_stats(m3_lib, 0)
    assert int(st_final.active_grants) == 0
    assert int(st_final.reserved_vram_bytes) == 0


def test_admission_multithreaded_interruptible_queue_under_5ms(m3_lib: ctypes.CDLL) -> None:
    """Thread A holds heavy VRAM reservation; Thread B queues and unblocks in <5ms on cancel."""
    eff_budget = _admission_headroom_bytes(m3_lib, 0)
    st_before = _read_admission_stats(m3_lib, 0)
    assert int(st_before.active_grants) == 0

    held_grants: list[tuple[int, int]] = []  # (grant_id, granted_bytes)

    tok_b = ctypes.c_uint64(0)
    assert int(m3_lib.tenzza_cancel_token_create(0, ctypes.byref(tok_b))) == TENZZA_PRIM_OK
    tok_b_h = int(tok_b.value)

    try:
        # Acquire heavy reservation(s) in Thread A until > 60% of available headroom is reserved.
        target_chunk = min(int(eff_budget * 0.85), max(513 * 1024 * 1024, int(eff_budget * 0.65)))
        for attempt_frac in (0.65, 0.50, 0.40, 0.30):
            req_bytes = min(
                int(eff_budget * 0.85),
                max(513 * 1024 * 1024, int(eff_budget * attempt_frac)),
            )
            req_a = TenzzaAdmissionRequest(
                query_id=200 + len(held_grants),
                estimated_vram_bytes=req_bytes,
                cancel_token_handle=0,
                timeout_ms=2000,
                allow_morsel_spill=0,
            )
            grant_a = TenzzaAdmissionGrant()
            rc_a = int(
                m3_lib.tenzza_admission_acquire(0, ctypes.byref(req_a), ctypes.byref(grant_a))
            )
            if rc_a == TENZZA_PRIM_OK and int(grant_a.grant_id) != 0:
                held_grants.append((int(grant_a.grant_id), int(grant_a.granted_vram_bytes)))
                target_chunk = int(grant_a.granted_vram_bytes)
                break

        assert held_grants, "Failed to acquire initial heavy admission reservation"

        # Top up with a second reservation if first reservation did not pass half the budget.
        total_held = sum(b for _, b in held_grants)
        while total_held <= eff_budget // 2 and len(held_grants) < 4:
            req_extra = TenzzaAdmissionRequest(
                query_id=210 + len(held_grants),
                estimated_vram_bytes=target_chunk,
                cancel_token_handle=0,
                timeout_ms=500,
                allow_morsel_spill=0,
            )
            grant_extra = TenzzaAdmissionGrant()
            rc_extra = int(
                m3_lib.tenzza_admission_acquire(
                    0, ctypes.byref(req_extra), ctypes.byref(grant_extra)
                )
            )
            if rc_extra != TENZZA_PRIM_OK or int(grant_extra.grant_id) == 0:
                break
            held_grants.append((int(grant_extra.grant_id), int(grant_extra.granted_vram_bytes)))
            total_held += int(grant_extra.granted_vram_bytes)

        # Thread B requests `target_chunk` (valid heavy request that cannot fit alongside held).
        req_b_bytes = max(target_chunk, eff_budget - total_held + 64 * 1024 * 1024)
        req_b_bytes = min(req_b_bytes, max(target_chunk, int(eff_budget * 0.65)))

        b_started = threading.Event()
        b_result: dict[str, Any] = {}

        def _thread_b() -> None:
            req_b = TenzzaAdmissionRequest(
                query_id=299,
                estimated_vram_bytes=req_b_bytes,
                cancel_token_handle=tok_b_h,
                timeout_ms=10_000,
                allow_morsel_spill=0,
            )
            grant_b = TenzzaAdmissionGrant()
            b_started.set()
            rc_b = int(
                m3_lib.tenzza_admission_acquire(0, ctypes.byref(req_b), ctypes.byref(grant_b))
            )
            t_done = time.perf_counter()
            b_result["rc"] = rc_b
            b_result["grant_id"] = int(grant_b.grant_id)
            b_result["t_unblock"] = t_done

        th_b = threading.Thread(target=_thread_b)
        th_b.start()
        assert b_started.wait(timeout=2.0)

        # Wait until Thread B is visibly parked inside GpuAdmissionGate's wait queue.
        saw_queued = False
        wait_deadline = time.perf_counter() + 2.0
        while time.perf_counter() < wait_deadline:
            st_q = _read_admission_stats(m3_lib, 0)
            if int(st_q.queued_waiters) >= 1:
                saw_queued = True
                break
            if not th_b.is_alive():
                break
            time.sleep(0.001)

        assert saw_queued, (
            f"Thread B did not enter admission wait queue (total_held={total_held}, "
            f"req_b_bytes={req_b_bytes}, eff_budget={eff_budget}, b_result={b_result})"
        )

        # Trigger cancellation token -> Thread B must wake up in < 5 ms with CANCELLED (-7)
        t_trigger = time.perf_counter()
        assert int(m3_lib.tenzza_cancel_token_trigger(tok_b_h)) == TENZZA_PRIM_OK
        th_b.join(timeout=5.0)
        assert not th_b.is_alive(), "Thread B failed to unblock after cancel trigger"

        if b_result.get("grant_id", 0) != 0:
            m3_lib.tenzza_admission_release(0, b_result["grant_id"])

        assert b_result["rc"] == TENZZA_PRIM_ERR_CANCELLED, (
            f"Expected TENZZA_PRIM_ERR_CANCELLED (-7), got {b_result}"
        )
        unblock_ms = (float(b_result["t_unblock"]) - t_trigger) * 1000.0
        assert unblock_ms < 5.0, (
            f"Cancelled admission waiter took {unblock_ms:.3f} ms to unblock (expected < 5 ms)"
        )

        st_after = _read_admission_stats(m3_lib, 0)
        assert int(st_after.cancelled_while_waiting) >= int(st_before.cancelled_while_waiting) + 1
        assert int(st_after.total_wait_events) >= int(st_before.total_wait_events) + 1
        assert int(st_after.queued_waiters) == 0
    finally:
        for gid, _ in reversed(held_grants):
            m3_lib.tenzza_admission_release(0, gid)
        m3_lib.tenzza_cancel_token_destroy(tok_b_h)

    st_final = _read_admission_stats(m3_lib, 0)
    assert int(st_final.active_grants) == 0
    assert int(st_final.reserved_vram_bytes) == 0


# ---------------------------------------------------------------------------
# 5. Fast Pinned D2H Batch Transfer C ABI (1 symbol)
# ---------------------------------------------------------------------------


def test_memcpy_d2h_pinned_batch_multi_mib_exactness_and_cancel(
    m3_lib: ctypes.CDLL,
) -> None:
    """Verify multi-buffer D2H byte-exactness (>4 MiB ring boundaries) and cancel abort."""
    live0 = ctypes.c_uint64(0)
    peak0 = ctypes.c_uint64(0)
    assert int(m3_lib.tenzza_device_vram_stats(ctypes.byref(live0), ctypes.byref(peak0))) == 0

    # Empty batch (num_bufs == 0) is a clean no-op
    assert int(m3_lib.tenzza_memcpy_d2h_pinned_batch(0, None, None, None, 0, 0)) == (
        TENZZA_PRIM_OK
    )

    rng = np.random.default_rng(20261220)
    # Cover tiny unaligned, 4 KiB page, 256 KiB medium, and two > 4 MiB buffers crossing ring chunks
    buf_sizes = (
        13,
        4_096,
        256 * 1024 + 7,
        5 * 1024 * 1024 + 29,
        6 * 1024 * 1024 + 137,
    )
    src_arrays = [rng.integers(0, 256, size=sz, dtype=np.uint8) for sz in buf_sizes]
    dst_arrays = [np.zeros(sz, dtype=np.uint8) for sz in buf_sizes]

    mem = EngineGpuMemory(m3_lib, device_id=0)
    tok = ctypes.c_uint64(0)
    assert int(m3_lib.tenzza_cancel_token_create(0, ctypes.byref(tok))) == TENZZA_PRIM_OK
    tok_h = int(tok.value)

    try:
        d_ptrs = [mem.upload(arr) for arr in src_arrays]
        n = len(buf_sizes)
        h_dsts = (ctypes.c_void_p * n)(*[arr.ctypes.data for arr in dst_arrays])
        d_srcs = (ctypes.c_void_p * n)(*d_ptrs)
        bytes_arr = (ctypes.c_uint64 * n)(*buf_sizes)

        # 1. Batch copy without cancel token -> byte-exact across all buffers
        rc = int(m3_lib.tenzza_memcpy_d2h_pinned_batch(0, h_dsts, d_srcs, bytes_arr, n, 0))
        assert rc == TENZZA_PRIM_OK, f"tenzza_memcpy_d2h_pinned_batch failed with rc={rc}"
        for idx, (expected, actual) in enumerate(zip(src_arrays, dst_arrays)):
            assert np.array_equal(actual, expected), (
                f"D2H batch mismatch on buffer {idx} (size={len(expected)} bytes)"
            )

        # 2. Batch copy with active untriggered cancel token -> byte-exact
        for dst in dst_arrays:
            dst.fill(0)
        rc = int(m3_lib.tenzza_memcpy_d2h_pinned_batch(0, h_dsts, d_srcs, bytes_arr, n, tok_h))
        assert rc == TENZZA_PRIM_OK
        for idx, (expected, actual) in enumerate(zip(src_arrays, dst_arrays)):
            assert np.array_equal(actual, expected), (
                f"D2H batch mismatch with active token on buffer {idx}"
            )

        # 3. Triggered cancel token -> immediate abort with TENZZA_PRIM_ERR_CANCELLED (-7)
        assert int(m3_lib.tenzza_cancel_token_trigger(tok_h)) == TENZZA_PRIM_OK
        t0 = time.perf_counter()
        rc_cancel = int(
            m3_lib.tenzza_memcpy_d2h_pinned_batch(0, h_dsts, d_srcs, bytes_arr, n, tok_h)
        )
        cancel_ms = (time.perf_counter() - t0) * 1000.0
        assert rc_cancel == TENZZA_PRIM_ERR_CANCELLED, (
            f"Expected TENZZA_PRIM_ERR_CANCELLED (-7) on cancelled D2H batch, got {rc_cancel}"
        )
        assert cancel_ms < 5.0, f"Cancelled D2H batch took {cancel_ms:.3f} ms"
    finally:
        m3_lib.tenzza_cancel_token_destroy(tok_h)
        mem.free_all()

    live1 = ctypes.c_uint64(0)
    peak1 = ctypes.c_uint64(0)
    assert int(m3_lib.tenzza_device_vram_stats(ctypes.byref(live1), ctypes.byref(peak1))) == 0
    assert int(live1.value) == int(live0.value), (
        f"VRAM leak after pinned D2H batch test: before={live0.value} after={live1.value}"
    )


def test_cancel_token_device_flag_transitions_zero_to_one_in_vram(m3_lib):
    """P0-1 regression: tenzza_cancel_token_trigger must write 1 to *d_flag in device VRAM."""
    tok = ctypes.c_uint64(0)
    assert m3_lib.tenzza_cancel_token_create(0, ctypes.byref(tok)) == TENZZA_PRIM_OK
    try:
        d_flag = ctypes.c_void_p(0)
        assert m3_lib.tenzza_cancel_token_device_flag(tok.value, ctypes.byref(d_flag)) == TENZZA_PRIM_OK
        assert d_flag.value not in (None, 0)

        val = ctypes.c_uint32(0xDEADBEEF)
        assert m3_lib.tenzza_memcpy_d2h(ctypes.byref(val), d_flag.value, 4, 0) == TENZZA_PRIM_OK
        assert val.value == 0, f"Expected initial *d_flag == 0, got {val.value}"

        assert m3_lib.tenzza_cancel_token_trigger(tok.value) == TENZZA_PRIM_OK
        deadline = time.perf_counter() + 0.05
        while time.perf_counter() < deadline:
            assert m3_lib.tenzza_memcpy_d2h(ctypes.byref(val), d_flag.value, 4, 0) == TENZZA_PRIM_OK
            if val.value == 1:
                break
            time.sleep(0.0005)
        assert val.value == 1, f"Expected *d_flag == 1 after trigger, got {val.value}"
    finally:
        assert m3_lib.tenzza_cancel_token_destroy(tok.value) == TENZZA_PRIM_OK
