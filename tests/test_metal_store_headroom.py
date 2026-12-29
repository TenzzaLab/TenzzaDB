# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Regression tests for Apple Metal store global pin accounting and TZDB peak headroom bounds."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys

import duckdb
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL_STORE_SRC = REPO_ROOT / "engine" / "metal" / "metal_column_store.mm"
TZDB_LOADER_SRC = REPO_ROOT / "extension" / "src" / "storage" / "tzdb_gpu_rg_loader.cpp"
METAL_ENGINE_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine.dylib"


class _TenzzaColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _TenzzaColumnStoreAPI(ctypes.Structure):
    _fields_ = [
        ("has_col", ctypes.c_void_p),                    # [0]
        ("upload_fixed", ctypes.c_void_p),               # [1]
        ("upload_varchar_flat", ctypes.c_void_p),        # [2]
        ("upload_varchar_comp", ctypes.c_void_p),        # [3]
        ("clear_all", ctypes.c_void_p),                  # [4]
        ("resident_bytes", ctypes.c_void_p),             # [5]
        ("dict_builder_create", ctypes.c_void_p),        # [6]
        ("dict_builder_push_dict_seg", ctypes.c_void_p), # [7]
        ("dict_builder_push_fsst_seg", ctypes.c_void_p), # [8]
        ("dict_builder_push_flat_rows", ctypes.c_void_p),# [9]
        ("dict_builder_mark_nulls", ctypes.c_void_p),    # [10]
        ("dict_builder_finish", ctypes.c_void_p),        # [11]
        ("dict_builder_destroy", ctypes.c_void_p),       # [12]
        ("upload_fixed_comp", ctypes.c_void_p),          # [13]
        ("upload_varchar_native_comp", ctypes.c_void_p), # [14]
        ("get_storage_stats", ctypes.c_void_p),          # [15]
        ("gpu_decompress_batch", ctypes.c_void_p),       # [16]
        ("arena_pool_stats", ctypes.c_void_p),           # [17]
        ("invalidate_table", ctypes.c_void_p),           # [18]
        ("evict_to_free", ctypes.c_void_p),              # [19]
        ("set_table_pinned", ctypes.c_void_p),           # [20]
        ("pinned_bytes", ctypes.c_void_p),               # [21]
        ("warmup_runtime", ctypes.c_void_p),             # [22]
        ("upload_tzdb_fixed_col", ctypes.c_void_p),      # [23]
        ("upload_tzdb_varchar_col", ctypes.c_void_p),    # [24]
        ("upload_tzdb_fixed_stream", ctypes.c_void_p),   # [25]
        ("upload_tzdb_varchar_stream", ctypes.c_void_p), # [26]
    ]


def _extract_braced_block(text: str, marker: str) -> str:
    idx = text.index(marker)
    brace_start = text.index("{", idx)
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : pos + 1]
    raise AssertionError(f"Unclosed block after {marker}")


def test_metal_set_table_pinned_contract_returns_global_bytes_after_locks() -> None:
    """Static contract check for Issue 1 across Metal fixed & varchar stores."""
    src = METAL_STORE_SRC.read_text(encoding="utf-8")
    body = _extract_braced_block(src, "result.set_table_pinned =")

    # Must not accumulate per-call local bytes or leave unused local counters.
    assert "uint64_t bytes" not in body
    assert "bytes +=" not in body
    assert "*pinnedOut = m8::pinnedStoreBytes();" in body

    # Fixed lock scope must close before varcharSetTablePinned and before pinnedStoreBytes().
    fixed_lock_pos = body.index("std::lock_guard lock(store.mutex);")
    fixed_scope_end = body.index("}", fixed_lock_pos)
    varchar_pos = body.index("m8::varcharSetTablePinned(")
    global_out_pos = body.index("m8::pinnedStoreBytes()")
    assert fixed_lock_pos < fixed_scope_end < varchar_pos < global_out_pos


def test_equal_size_multi_pin_guard_protocol_model() -> None:
    """Behavioral oracle proving equal-size columns leak under per-call pinnedOut but not global."""

    def _run_guard_sequence(return_global: bool) -> dict[tuple[str, int], bool]:
        cols: dict[tuple[str, int], list[int | bool]] = {
            ("fixed", 0): [32768, True],   # pre-existing user pin
            ("fixed", 1): [32768, False],  # equal-size cold/hot column A
            ("fixed", 2): [32768, False],  # equal-size cold/hot column B
            ("varchar", 3): [32768, False],
            ("varchar", 4): [32768, False],
        }

        def global_pinned() -> int:
            return sum(int(v[0]) for v in cols.values() if v[1])

        def set_pinned(key: tuple[str, int], pin: bool) -> int:
            cols[key][1] = pin
            if return_global:
                return global_pinned()
            return int(cols[key][0]) if pin else 0

        owned: list[tuple[str, int]] = []
        for k in [("fixed", 0), ("fixed", 1), ("fixed", 2), ("varchar", 3), ("varchar", 4)]:
            before = global_pinned()
            after = set_pinned(k, True)
            if after > before:
                owned.append(k)
        for k in reversed(owned):
            set_pinned(k, False)
        return {k: bool(v[1]) for k, v in cols.items()}

    # Buggy per-call reporting leaks equal-size columns permanently pinned.
    buggy = _run_guard_sequence(return_global=False)
    assert buggy[("fixed", 1)] is True or buggy[("fixed", 2)] is True

    # Global reporting releases every owned pin while preserving the pre-existing user pin.
    fixed = _run_guard_sequence(return_global=True)
    assert fixed == {
        ("fixed", 0): True,
        ("fixed", 1): False,
        ("fixed", 2): False,
        ("varchar", 3): False,
        ("varchar", 4): False,
    }


def test_apple_metal_tzdb_peak_bound_contract_and_cuda_preservation() -> None:
    """Static contract check for Issue 2 Apple-only peak estimator and CUDA/ROCm preservation."""
    src = TZDB_LOADER_SRC.read_text(encoding="utf-8")
    est_fn = _extract_braced_block(src, "uint64_t EstimateTzdbFullColGpuBytesStorage(")

    assert "#ifdef __APPLE__" in est_fn
    assert "BoundTzdbFixedColMetalPeakGpuBytesUpper(" in est_fn
    assert "BoundTzdbVarcharColMetalPeakGpuBytesUpper(" in est_fn
    # Non-Apple path must still dispatch to the exact CUDA/ROCm upper-bound functions.
    assert "BoundTzdbFixedColGpuBytesUpper(" in est_fn
    assert "BoundTzdbVarcharColGpuBytesUpper(" in est_fn
    assert "std::numeric_limits<uint64_t>::max()" in est_fn

    fixed_metal = _extract_braced_block(src, "uint64_t BoundTzdbFixedColMetalPeakGpuBytesUpper(")
    varchar_metal = _extract_braced_block(src, "uint64_t BoundTzdbVarcharColMetalPeakGpuBytesUpper(")

    # Fixed Metal peak covers >=64 MiB wave, flat+second store copy, validity, float/constant,
    # decode scratch, and fail-closed saturation.
    assert "MetalComputeWaveCapU64(" in fixed_metal
    assert "d_flat_peak" in fixed_metal and "d_store_final_peak" in fixed_metal
    assert "d_bits_peak" in fixed_metal and "d_bounds_peak" in fixed_metal
    assert "fail_closed" in fixed_metal

    # Varchar Metal peak covers >=64 MiB wave, >=4B/row dCodes + remappedCodes, DictPacked/FSST,
    # NativeLocalDict, validity, decode scratch, and fail-closed saturation.
    assert "MetalComputeWaveCapU64(" in varchar_metal
    assert "SatMulU64(total_rows, 4ULL)" in varchar_metal
    assert "d_codes_peak" in varchar_metal and "d_valid_store_peak" in varchar_metal
    assert "ld_packed_stream" in varchar_metal and "fail_closed" in varchar_metal

    # BoundTzdbFixedColGpuBytesUpper & BoundTzdbVarcharColGpuBytesUpper stay HIP/CUDA-only (no Apple override).
    hip_fixed = _extract_braced_block(src, "uint64_t BoundTzdbFixedColGpuBytesUpper(")
    hip_varchar = _extract_braced_block(src, "uint64_t BoundTzdbVarcharColGpuBytesUpper(")
    assert "__APPLE__" not in hip_fixed
    assert "__APPLE__" not in hip_varchar
    # Zero new Try* helpers introduced.
    assert re.search(r"\bTry[A-Z]\w*Metal", src) is None


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Apple Silicon Metal library required",
)
def test_metal_c_abi_multiple_equal_size_pins_fixed_and_varchar() -> None:
    """Direct Metal C ABI regression test for Issue 1 across equal-size fixed & varchar cols."""
    if not METAL_ENGINE_LIB.is_file():
        pytest.skip(f"Built Metal engine library not found at {METAL_ENGINE_LIB}")

    lib = ctypes.CDLL(str(METAL_ENGINE_LIB))
    lib.tenzza_storage_column_store_api.restype = ctypes.POINTER(_TenzzaColumnStoreAPI)
    lib.tenzza_storage_column_store_api.argtypes = []
    api_ptr = lib.tenzza_storage_column_store_api()
    assert api_ptr
    api = api_ptr.contents

    clear_all = ctypes.CFUNCTYPE(None)(api.clear_all)
    pinned_bytes_fn = ctypes.CFUNCTYPE(ctypes.c_uint64)(api.pinned_bytes)
    set_table_pinned = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
    )(api.set_table_pinned)
    upload_fixed = ctypes.CFUNCTYPE(
        ctypes.c_int,
        _TenzzaColKey,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
    )(api.upload_fixed)
    upload_varchar_flat = ctypes.CFUNCTYPE(
        ctypes.c_int,
        _TenzzaColKey,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    )(api.upload_varchar_flat)

    clear_all()
    try:
        rows = 4096
        h_user = 0x55AA112233445501
        h_work = 0x55AA112233445502

        fixed_payload = (ctypes.c_int64 * rows)(*range(rows))
        # Equal-size fixed columns: user col (h_user, 0) and two work cols (h_work, 0 & 1).
        for th, cid in ((h_user, 0), (h_work, 0), (h_work, 1)):
            key = _TenzzaColKey(th, rows, cid, 0)
            assert upload_fixed(key, ctypes.byref(fixed_payload), 8, None, rows, 0) == 0

        # Two equal-size flat varchar columns on h_work (cols 2 & 3).
        raw_str = b"abcd" * rows
        str_buf = ctypes.create_string_buffer(raw_str, len(raw_str))
        ends = (ctypes.c_uint32 * (rows + 1))(*(i * 4 for i in range(rows + 1)))
        ne_ids = (ctypes.c_uint32 * rows)(*range(rows))
        for cid in (2, 3):
            key = _TenzzaColKey(h_work, rows, cid, 0)
            rc = upload_varchar_flat(
                key,
                ctypes.byref(str_buf),
                len(raw_str),
                ctypes.byref(ends),
                ctypes.byref(ne_ids),
                rows,
                None,
                rows,
                0,
                0,
            )
            assert rc == 0

        # Pre-existing user pin on h_user col 0.
        out = ctypes.c_uint64(0)
        c0 = ctypes.c_uint32(0)
        assert set_table_pinned(h_user, ctypes.byref(c0), 1, 1, ctypes.byref(out)) == 0
        user_pin_bytes = out.value
        assert user_pin_bytes == pinned_bytes_fn()
        assert user_pin_bytes == rows * 8

        # Simulate ScopedColdUploadPinGuard / ScopedStoreRefPinGuard across pre-existing user pin
        # plus equal-size fixed (0, 1) and equal-size varchar (2, 3) columns.
        owned: list[tuple[int, int]] = []
        for th, cid in ((h_user, 0), (h_work, 0), (h_work, 1), (h_work, 2), (h_work, 3)):
            before = pinned_bytes_fn()
            after = ctypes.c_uint64(before)
            c_arr = ctypes.c_uint32(cid)
            assert set_table_pinned(th, ctypes.byref(c_arr), 1, 1, ctypes.byref(after)) == 0
            assert after.value == pinned_bytes_fn()
            if (th, cid) == (h_user, 0):
                assert after.value == before
            else:
                assert after.value > before, (
                    f"Equal-size pin for ({hex(th)}, col={cid}) did not raise global pinnedOut: "
                    f"before={before}, after={after.value}"
                )
                owned.append((th, cid))

        assert owned == [(h_work, 0), (h_work, 1), (h_work, 2), (h_work, 3)]

        # Releasing owned pins returns global remaining pinned bytes (not 0 while user pin stays).
        for th, cid in reversed(owned):
            after = ctypes.c_uint64(0)
            c_arr = ctypes.c_uint32(cid)
            assert set_table_pinned(th, ctypes.byref(c_arr), 1, 0, ctypes.byref(after)) == 0
            assert after.value == pinned_bytes_fn()
            assert after.value >= user_pin_bytes

        assert pinned_bytes_fn() == user_pin_bytes

        # Finally release user pin -> 0 global pinned bytes.
        after = ctypes.c_uint64(1)
        assert set_table_pinned(h_user, ctypes.byref(c0), 1, 0, ctypes.byref(after)) == 0
        assert after.value == 0
        assert pinned_bytes_fn() == 0
    finally:
        clear_all()


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Apple Silicon Metal SQL runtime required",
)
def test_metal_tzdb_tight_budget_cold_load_and_warm_passthrough(tmp_path, monkeypatch) -> None:
    """End-to-end Apple Silicon regression for Issue 2 tight-budget TZDB cold-load gating."""
    if not METAL_ENGINE_LIB.is_file():
        pytest.skip(f"Built Metal engine library not found at {METAL_ENGINE_LIB}")
    import tenzza

    rows = 262_144
    source_db = tmp_path / "metal_cold_src.db"
    stream_db = tmp_path / "metal_cold_stream.db"
    stream_tzdb = stream_db.with_suffix(".tzdb")

    q_const_float_rollup = """
        SELECT count(*), sum(n), sum(sf)
        FROM (
            SELECT c_const, count(*) AS n, sum(f_val) AS sf
            FROM metal_cold_stream
            GROUP BY ROLLUP(c_const)
        ) g
    """
    q_scalar_dict = "SELECT count(lower(s_dict)), count(*) FROM metal_cold_stream"

    with duckdb.connect(str(source_db), config={"threads": 2}) as cpu:
        cpu.execute(
            f"""
            CREATE TABLE metal_cold_stream AS SELECT
                42::BIGINT AS c_const,
                (i::DOUBLE * 1.125 + 0.5) AS f_val,
                CASE WHEN i % 17 != 0 THEN 'lbl_' || CAST(i % 64 AS VARCHAR) END AS s_dict
            FROM range({rows}) s(i)
            """
        )
        cpu.execute("CHECKPOINT")
        exp_rollup = cpu.execute(q_const_float_rollup).fetchall()
        exp_scalar = cpu.execute(q_scalar_dict).fetchall()

    shutil.copyfile(source_db, stream_db)
    with tenzza.connect(
        str(source_db), mode="auto", read_only=True, engine_library=METAL_ENGINE_LIB, cpu_threads=2
    ) as writer:
        writer.execute(f"COPY metal_cold_stream TO '{stream_tzdb}' (FORMAT tenzza)")
    db_stat = os.stat(stream_db)
    tz_stat = os.stat(stream_tzdb)
    if tz_stat.st_mtime_ns < db_stat.st_mtime_ns:
        os.utime(stream_tzdb, ns=(db_stat.st_atime_ns, db_stat.st_mtime_ns + 1000))

    # Tight budget (96 MiB): smaller than Metal's >=64 MiB wave + 2x flat peak, so optional
    # WholeCompressedColdLoad must NOT fire, while SQL execution stays exact and eviction-free.
    monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", "96")
    with tenzza.connect(
        str(stream_db),
        mode="gpu",
        read_only=True,
        require_native=True,
        engine_library=METAL_ENGINE_LIB,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET tenzza_profile = true")
        ev0 = tenzza.storage_stats(gpu)["eviction_count"]
        assert gpu.execute(q_const_float_rollup).fetchall() == exp_rollup
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert not any(
            t.get("to_strategy") == "WholeCompressedColdLoad"
            for t in prof.get("aqe_triggers", [])
        ), prof
        assert gpu.execute(q_scalar_dict).fetchall() == exp_scalar
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0

        # Warm the columns cleanly without tight cap, then confirm warm passthrough still works.
        monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
        gpu.execute("SELECT sum(hash(c_const)), sum(hash(f_val)) FROM metal_cold_stream").fetchall()
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
        monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", "96")
        assert gpu.execute(q_const_float_rollup).fetchall() == exp_rollup
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
