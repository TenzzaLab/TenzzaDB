# SPDX-License-Identifier: Apache-2.0
"""Smoke tests for loading and probing the zero-LibTorch ``libtenzza_engine`` library.

Verifies C11 ABI symbol exports, ``tenzza_device_count``, ``tenzza_device_available``,
``tenzza_device_info`` (including Apple Silicon / APU ``unified_memory``),
``tenzza_warmup_runtime``, the 27-slot pure storage ``TenzzaColumnStoreAPI`` vtable,
all 8 subsystem ABI versions, and strict zero-LibTorch ELF/process isolation.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from tenzza._probe import (
    detect_gpu_device,
    engine_library_filename,
    find_engine_library,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY_PATH = PROJECT_ROOT / "engine" / "build" / engine_library_filename()
ERROR_CAPACITY = 256
EXPECTED_ABI_VERSION = 1

TENZZA_BACKEND_UNKNOWN = 0
TENZZA_BACKEND_CUDA = 1
TENZZA_BACKEND_ROCM = 2
TENZZA_BACKEND_METAL = 3

CORE_C_ABI_SYMBOLS = (
    "tenzza_device_count",
    "tenzza_device_available",
    "tenzza_device_info",
    "tenzza_warmup_runtime",
    "tenzza_storage_column_store_api",
    "tenzza_storage_arena_pool_stats",
    "tenzza_codec_probe",
    "tenzza_codec_decompress_batch",
    "tenzza_codec_compress_batch",
    "tenzza_device_alloc",
    "tenzza_device_free",
    "tenzza_memcpy_h2d",
    "tenzza_memcpy_d2h",
    "tenzza_device_vram_stats",
    "tenzza_prim_abi_version",
    "tenzza_expr_abi_version",
    "tenzza_string_abi_version",
    "tenzza_agg_abi_version",
    "tenzza_join_abi_version",
    "tenzza_sort_abi_version",
    "tenzza_window_abi_version",
    "tenzza_setop_abi_version",
)

SUBSYSTEM_ABI_VERSION_SYMBOLS = (
    "tenzza_prim_abi_version",
    "tenzza_expr_abi_version",
    "tenzza_string_abi_version",
    "tenzza_agg_abi_version",
    "tenzza_join_abi_version",
    "tenzza_sort_abi_version",
    "tenzza_window_abi_version",
    "tenzza_setop_abi_version",
)

COLUMN_STORE_SLOT_NAMES = (
    "has_col",
    "upload_fixed",
    "upload_varchar_flat",
    "upload_varchar_comp",
    "clear_all",
    "resident_bytes",
    "dict_builder_create",
    "dict_builder_push_dict_seg",
    "dict_builder_push_fsst_seg",
    "dict_builder_push_flat_rows",
    "dict_builder_mark_nulls",
    "dict_builder_finish",
    "dict_builder_destroy",
    "upload_fixed_comp",
    "upload_varchar_native_comp",
    "get_storage_stats",
    "gpu_decompress_batch",
    "arena_pool_stats",
    "invalidate_table",
    "evict_to_free",
    "set_table_pinned",
    "pinned_bytes",
    "warmup_runtime",
    "upload_tzdb_fixed_col",
    "upload_tzdb_varchar_col",
    "upload_tzdb_fixed_stream",
    "upload_tzdb_varchar_stream",
)


class TenzzaDeviceInfo(ctypes.Structure):
    """Exact ctypes mirror of ``TenzzaDeviceInfo`` in ``engine/include/tenzza_version.h``."""

    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("backend_kind", ctypes.c_int32),
        ("total_vram_bytes", ctypes.c_uint64),
        ("l2_cache_bytes", ctypes.c_uint64),
        ("multiprocessor_count", ctypes.c_uint32),
        ("warp_size", ctypes.c_uint32),
        ("max_shared_mem_per_block", ctypes.c_uint32),
        ("unified_memory", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("name", ctypes.c_char * 128),
    ]


class TenzzaColumnStoreAPI(ctypes.Structure):
    """Exact 27-slot pure storage vtable in ``engine/include/tenzza_storage_api.h``."""

    _fields_ = [(name, ctypes.c_void_p) for name in COLUMN_STORE_SLOT_NAMES]


assert ctypes.sizeof(TenzzaDeviceInfo) == 168
assert len(COLUMN_STORE_SLOT_NAMES) == 27
assert ctypes.sizeof(TenzzaColumnStoreAPI) == 27 * ctypes.sizeof(ctypes.c_void_p)


def _resolve_library_path() -> Path:
    override = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    discovered = find_engine_library()
    return discovered if discovered is not None else DEFAULT_LIBRARY_PATH


def _require_or_skip_library() -> Path:
    path = _resolve_library_path()
    if not path.is_file():
        if os.environ.get("TENZZA_TEST_ENGINE_REQUIRED") == "1":
            raise AssertionError(f"Tenzza engine shared library is missing: {path}")
        raise unittest.SkipTest(f"Tenzza engine shared library has not been built: {path}")
    return path


class NativeEngineLibrarySmokeTests(unittest.TestCase):
    def test_zero_libtorch_needed_and_process_isolation(self) -> None:
        lib_path = _require_or_skip_library()

        if sys.platform.startswith("linux"):
            readelf = shutil.which("readelf")
            if readelf:
                proc = subprocess.run(
                    [readelf, "-d", str(lib_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                needed_lines = [
                    line for line in proc.stdout.splitlines() if "(NEEDED)" in line
                ]
                for line in needed_lines:
                    lowered = line.lower()
                    self.assertNotIn("libtorch", lowered, f"Forbidden NEEDED entry: {line}")
                    self.assertNotIn("libc10", lowered, f"Forbidden NEEDED entry: {line}")

            probe = (
                "import ctypes, sys; from pathlib import Path; "
                f"lib = ctypes.CDLL({str(lib_path)!r}); "
                "assert hasattr(lib, 'tenzza_device_count'); "
                "assert hasattr(lib, 'tenzza_device_info'); "
                "assert hasattr(lib, 'tenzza_storage_column_store_api'); "
                "assert 'to' + 'rch' not in sys.modules; "
                "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
                "assert 'libtorch' not in maps.lower(); "
                f"assert {lib_path.name!r} in maps"
            )
            subprocess.run([sys.executable, "-c", probe], check=True)

    def test_exports_core_c_abi_symbols_and_subsystem_versions(self) -> None:
        lib_path = _require_or_skip_library()
        lib = ctypes.CDLL(str(lib_path))

        for symbol in CORE_C_ABI_SYMBOLS:
            self.assertTrue(
                hasattr(lib, symbol),
                f"{lib_path} is missing required C ABI symbol {symbol}",
            )

        for ver_sym in SUBSYSTEM_ABI_VERSION_SYMBOLS:
            fn = getattr(lib, ver_sym)
            fn.argtypes = []
            fn.restype = ctypes.c_uint32
            self.assertEqual(fn(), EXPECTED_ABI_VERSION, f"{ver_sym} returned unexpected ABI version")

    def test_storage_column_store_api_has_all_27_populated_slots(self) -> None:
        lib_path = _require_or_skip_library()
        lib = ctypes.CDLL(str(lib_path))

        fn = lib.tenzza_storage_column_store_api
        fn.argtypes = []
        fn.restype = ctypes.POINTER(TenzzaColumnStoreAPI)

        api_ptr = fn()
        self.assertTrue(bool(api_ptr), "tenzza_storage_column_store_api() returned NULL")
        api = api_ptr.contents
        for idx, slot_name in enumerate(COLUMN_STORE_SLOT_NAMES):
            addr = getattr(api, slot_name)
            self.assertIsNotNone(addr, f"TenzzaColumnStoreAPI slot [{idx}] ({slot_name}) is NULL")
            self.assertNotEqual(addr, 0, f"TenzzaColumnStoreAPI slot [{idx}] ({slot_name}) is 0")

        direct_decompress = ctypes.cast(lib.tenzza_codec_decompress_batch, ctypes.c_void_p).value
        self.assertEqual(api.gpu_decompress_batch, direct_decompress)
        direct_arena = ctypes.cast(lib.tenzza_storage_arena_pool_stats, ctypes.c_void_p).value
        self.assertEqual(api.arena_pool_stats, direct_arena)

    def test_device_count_available_info_and_error_handling(self) -> None:
        lib_path = _require_or_skip_library()
        lib = ctypes.CDLL(str(lib_path))

        lib.tenzza_device_count.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        lib.tenzza_device_count.restype = ctypes.c_int32

        lib.tenzza_device_available.argtypes = [ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
        lib.tenzza_device_available.restype = ctypes.c_int32

        lib.tenzza_device_info.argtypes = [ctypes.c_int32, ctypes.POINTER(TenzzaDeviceInfo)]
        lib.tenzza_device_info.restype = ctypes.c_int32

        self.assertNotEqual(lib.tenzza_device_count(None), 0)
        self.assertLess(lib.tenzza_device_info(0, None), 0)

        err_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(lib.tenzza_device_available(-1, err_buf, ERROR_CAPACITY), 0)
        info_bad = TenzzaDeviceInfo()
        self.assertLess(lib.tenzza_device_info(-1, ctypes.byref(info_bad)), 0)
        self.assertLess(lib.tenzza_device_info(9999, ctypes.byref(info_bad)), 0)

        count = ctypes.c_int32(-1)
        rc = lib.tenzza_device_count(ctypes.byref(count))
        if detect_gpu_device() is None and rc != 0:
            self.skipTest("No GPU device visible on host")

        self.assertEqual(rc, 0)
        self.assertGreaterEqual(count.value, 0)
        if count.value == 0:
            self.skipTest("0 visible GPU devices on host")

        err_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
        avail = lib.tenzza_device_available(0, err_buf, ERROR_CAPACITY)
        self.assertEqual(
            avail,
            1,
            f"tenzza_device_available(0) failed: {err_buf.value.decode('utf-8', errors='replace')}",
        )

        info = TenzzaDeviceInfo()
        info_rc = lib.tenzza_device_info(0, ctypes.byref(info))
        self.assertEqual(info_rc, 0, f"tenzza_device_info(0) failed with status={info_rc}")
        self.assertEqual(info.device_id, 0)
        self.assertIn(
            info.backend_kind,
            (TENZZA_BACKEND_CUDA, TENZZA_BACKEND_ROCM, TENZZA_BACKEND_METAL),
        )
        self.assertGreater(info.total_vram_bytes, 0)
        self.assertGreater(info.multiprocessor_count, 0)
        self.assertIn(info.warp_size, (32, 64))
        self.assertIn(info.unified_memory, (0, 1))
        name = info.name.decode("utf-8", errors="replace").strip("\x00")
        self.assertTrue(len(name) > 0, "TenzzaDeviceInfo.name must be non-empty")

        lib.tenzza_device_alloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32]
        lib.tenzza_device_alloc.restype = ctypes.c_int32
        lib.tenzza_device_free.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.tenzza_device_free.restype = ctypes.c_int32
        lib.tenzza_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
        lib.tenzza_memcpy_h2d.restype = ctypes.c_int32
        lib.tenzza_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
        lib.tenzza_memcpy_d2h.restype = ctypes.c_int32
        lib.tenzza_device_vram_stats.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.tenzza_device_vram_stats.restype = ctypes.c_int32

        payload = b"TenzzaDB-v2-zero-LibTorch-ABI-smoke!" * 4
        d_ptr = ctypes.c_void_p(0)
        self.assertEqual(lib.tenzza_device_alloc(len(payload), ctypes.byref(d_ptr), 0), 0)
        try:
            src = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
            dst = (ctypes.c_uint8 * len(payload))()
            self.assertEqual(lib.tenzza_memcpy_h2d(d_ptr, ctypes.addressof(src), len(payload), 0), 0)
            self.assertEqual(lib.tenzza_memcpy_d2h(ctypes.addressof(dst), d_ptr, len(payload), 0), 0)
            self.assertEqual(bytes(dst), payload)
        finally:
            self.assertEqual(lib.tenzza_device_free(d_ptr, 0), 0)

        live = ctypes.c_uint64(0)
        peak = ctypes.c_uint64(0)
        self.assertEqual(lib.tenzza_device_vram_stats(ctypes.byref(live), ctypes.byref(peak)), 0)
        self.assertGreaterEqual(peak.value, len(payload))


if __name__ == "__main__":
    unittest.main()
