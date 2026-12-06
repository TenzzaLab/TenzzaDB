"""Smoke tests for loading and executing the native LibTorch shared library.

Exercises C ABI symbol resolution, version/backend health, error handling, and
registered ``torch.ops.tqex`` operators without importing any legacy ``src/``
Python modules.
"""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY_PATH = PROJECT_ROOT / "native" / "build" / _LIBRARY_NAME
ERROR_CAPACITY = 256
EXPECTED_C_API_VERSION = 2

CORE_C_ABI_SYMBOLS = (
    "tqex_c_api_version",
    "tqex_backend_available",
    "tqex_avg_dense",
    "tqex_avg_state_create",
    "tqex_avg_state_update",
    "tqex_avg_state_finalize",
    "tqex_avg_state_destroy",
)


class _AvgResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("value", ctypes.c_double),
        ("error", ctypes.c_char * ERROR_CAPACITY),
    ]


def _resolve_library_path() -> Path:
    override = os.environ.get("TQEX_LIBTORCH_LIBRARY")
    return Path(override).expanduser().resolve() if override else DEFAULT_LIBRARY_PATH


def _require_or_skip_library() -> Path:
    path = _resolve_library_path()
    if not path.is_file():
        if os.environ.get("TQEX_TEST_LIBTORCH_REQUIRED") == "1":
            raise AssertionError(f"LibTorch shared library is missing: {path}")
        raise unittest.SkipTest(f"LibTorch shared library has not been built: {path}")
    return path


class NativeLibrarySmokeTests(unittest.TestCase):
    _loaded_ops_path: Path | None = None

    @classmethod
    def _ensure_torch_ops_loaded(cls, path: Path) -> None:
        if cls._loaded_ops_path != path:
            torch.ops.load_library(str(path))
            cls._loaded_ops_path = path

    def _assert_count_distinct_cases(self, device: str) -> None:
        count_distinct = torch.ops.tqex.count_distinct

        distinct_data = torch.tensor([1, 1, 2, 1, 3, 3], dtype=torch.int64, device=device)
        group_id = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(
                count_distinct(distinct_data, group_id, 2),
                torch.tensor([2, 2], dtype=torch.int64, device=device),
            )
        )

        interleaved_data = torch.tensor([1, 1, 1], dtype=torch.int64, device=device)
        interleaved_groups = torch.tensor([0, 1, 0], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(
                count_distinct(interleaved_data, interleaved_groups, 2),
                torch.tensor([1, 1], dtype=torch.int64, device=device),
            )
        )

        code_data = torch.tensor([7, 7, 7, 7], dtype=torch.int32, device=device)
        code_groups = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(
                count_distinct(code_data, code_groups, 2),
                torch.tensor([1, 1], dtype=torch.int64, device=device),
            )
        )

        empty = torch.empty(0, dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(
                count_distinct(empty, empty, 0),
                torch.empty(0, dtype=torch.int64, device=device),
            )
        )

    def _assert_grouped_numeric_reduce_cases(self, device: str) -> None:
        grouped_numeric_reduce = torch.ops.tqex.grouped_numeric_reduce

        int_data = torch.tensor([-3, 5, -7, 11], dtype=torch.int32, device=device)
        int_groups = torch.tensor([0, 2, 0, 2], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(int_data, int_groups, 4, "sum"),
                torch.tensor([-10, 0, 16, 0], dtype=torch.int32, device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(int_data, int_groups, 4, "min"),
                torch.tensor([-7, 0, 5, 0], dtype=torch.int32, device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(int_data, int_groups, 4, "max"),
                torch.tensor([-3, 0, 11, 0], dtype=torch.int32, device=device),
            )
        )

        float_data = torch.tensor([1.5, -2.25, 3.75], dtype=torch.float32, device=device)
        float_groups = torch.tensor([0, 2, 0], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.allclose(
                grouped_numeric_reduce(float_data, float_groups, 4, "sum"),
                torch.tensor([5.25, 0.0, -2.25, 0.0], dtype=torch.float32, device=device),
            )
        )
        self.assertTrue(
            torch.allclose(
                grouped_numeric_reduce(float_data, float_groups, 4, "min"),
                torch.tensor([1.5, 0.0, -2.25, 0.0], dtype=torch.float32, device=device),
            )
        )
        self.assertTrue(
            torch.allclose(
                grouped_numeric_reduce(float_data, float_groups, 4, "max"),
                torch.tensor([3.75, 0.0, -2.25, 0.0], dtype=torch.float32, device=device),
            )
        )

        empty = torch.empty(0, dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(empty, empty, 0, "sum"),
                torch.empty(0, dtype=torch.int64, device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(empty, empty, 3, "sum"),
                torch.zeros(3, dtype=torch.int64, device=device),
            )
        )

    def test_missing_library_fails_clearly(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "tqex-missing-libtorch.so"
            with self.assertRaises(OSError):
                ctypes.CDLL(str(missing))
            with self.assertRaises((OSError, RuntimeError)):
                torch.ops.load_library(str(missing))

    def test_c_abi_symbols_version_and_error_handling(self):
        path = _require_or_skip_library()
        library = ctypes.CDLL(str(path))

        for symbol in CORE_C_ABI_SYMBOLS:
            self.assertTrue(
                hasattr(library, symbol),
                f"Expected C ABI symbol {symbol!r} in {path}",
            )

        library.tqex_c_api_version.restype = ctypes.c_uint32
        self.assertEqual(library.tqex_c_api_version(), EXPECTED_C_API_VERSION)

        library.tqex_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_backend_available.restype = ctypes.c_int32
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            library.tqex_backend_available(-1, error, len(error)),
            1,
            error.value.decode("utf-8", errors="replace"),
        )

        library.tqex_avg_dense.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_AvgResult),
        ]
        library.tqex_avg_dense.restype = ctypes.c_int32

        values = (ctypes.c_int64 * 3)(2, 4, 9)
        result = _AvgResult()
        status = library.tqex_avg_dense(
            ctypes.cast(values, ctypes.c_void_p),
            len(values),
            2,  # TQEX_SCALAR_INT64
            -1,  # CPU
            ctypes.byref(result),
        )
        self.assertEqual(status, 0, result.error.decode("utf-8", errors="replace"))
        self.assertEqual(result.status, 0)
        self.assertEqual(result.is_null, 0)
        self.assertAlmostEqual(result.value, 5.0)

        invalid_result = _AvgResult()
        invalid_status = library.tqex_avg_dense(
            ctypes.cast(values, ctypes.c_void_p),
            1,
            999,
            -1,
            ctypes.byref(invalid_result),
        )
        self.assertNotEqual(invalid_status, 0)
        self.assertEqual(invalid_result.status, invalid_status)
        self.assertIn("scalar type", invalid_result.error.decode("utf-8", errors="replace"))

    def test_native_cpu_torch_ops_match_torch(self):
        path = _require_or_skip_library()
        self._ensure_torch_ops_loaded(path)

        data = torch.tensor([3, 5, 7, 11], dtype=torch.int64)
        mask = torch.tensor([False, True, True, False])
        index = torch.tensor([3, 0], dtype=torch.int64)

        self.assertTrue(
            torch.equal(
                torch.ops.tqex.filter_indices(mask),
                torch.nonzero(mask).flatten(),
            )
        )
        self.assertTrue(torch.equal(torch.ops.tqex.filter_values(data, mask), data[mask]))
        self.assertTrue(torch.equal(torch.ops.tqex.gather_rows(data, index), data[index]))

        self._assert_count_distinct_cases("cpu")
        self._assert_grouped_numeric_reduce_cases("cpu")

        enum_encode = torch.tensor([2, 0, 2, 1, 1], dtype=torch.int32)
        enum_groups = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64)
        self.assertTrue(
            torch.equal(
                torch.ops.tqex.string_minmax_representatives(
                    enum_encode, enum_groups, 2, True, True
                ),
                torch.tensor([0, 1], dtype=torch.int64),
            )
        )
        self.assertTrue(
            torch.equal(
                torch.ops.tqex.string_minmax_representatives(
                    enum_encode, enum_groups, 2, True, False
                ),
                torch.tensor([2, 2], dtype=torch.int64),
            )
        )

        raw_encode = torch.tensor([5, 5, 2, 2], dtype=torch.int64)
        raw_groups = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
        self.assertTrue(
            torch.equal(
                torch.ops.tqex.string_minmax_representatives(
                    raw_encode, raw_groups, 2, False, True
                ),
                torch.tensor([2, 2], dtype=torch.int64),
            )
        )
        self.assertTrue(
            torch.equal(
                torch.ops.tqex.string_minmax_representatives(
                    raw_encode, raw_groups, 2, False, False
                ),
                torch.tensor([0, 0], dtype=torch.int64),
            )
        )

    def test_native_torch_ops_reject_invalid_inputs(self):
        path = _require_or_skip_library()
        self._ensure_torch_ops_loaded(path)

        with self.assertRaisesRegex(RuntimeError, "boolean mask"):
            torch.ops.tqex.filter_indices(torch.tensor([1, 0], dtype=torch.int64))
        with self.assertRaisesRegex(RuntimeError, "lengths differ"):
            torch.ops.tqex.filter_values(
                torch.tensor([1, 2], dtype=torch.int64),
                torch.tensor([True], dtype=torch.bool),
            )
        with self.assertRaisesRegex(RuntimeError, "one of sum, min, or max"):
            torch.ops.tqex.grouped_numeric_reduce(
                torch.tensor([1, 2], dtype=torch.int64),
                torch.tensor([0, 0], dtype=torch.int64),
                1,
                "invalid",
            )
        with self.assertRaisesRegex(RuntimeError, "non-negative"):
            torch.ops.tqex.count_distinct(
                torch.tensor([1], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
                -1,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_native_cuda_ops_and_backend_match_torch(self):
        path = _require_or_skip_library()
        self._ensure_torch_ops_loaded(path)

        library = ctypes.CDLL(str(path))
        library.tqex_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_backend_available.restype = ctypes.c_int32
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            library.tqex_backend_available(0, error, len(error)),
            1,
            error.value.decode("utf-8", errors="replace"),
        )

        data = torch.arange(1024, device="cuda:0")
        mask = data.remainder(3).eq(0)
        index = torch.tensor([1000, 7, 3], device="cuda:0")
        self.assertTrue(
            torch.equal(
                torch.ops.tqex.filter_indices(mask),
                torch.nonzero(mask).flatten(),
            )
        )
        self.assertTrue(torch.equal(torch.ops.tqex.filter_values(data, mask), data[mask]))
        self.assertTrue(torch.equal(torch.ops.tqex.gather_rows(data, index), data[index]))
        self._assert_count_distinct_cases("cuda:0")
        self._assert_grouped_numeric_reduce_cases("cuda:0")


if __name__ == "__main__":
    unittest.main()
