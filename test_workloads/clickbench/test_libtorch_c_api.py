import ctypes
import os
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class AvgResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("value", ctypes.c_double),
        ("error", ctypes.c_char * ERROR_CAPACITY),
    ]


class LibtorchCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY)).resolve()
        if not path.is_file():
            if os.environ.get("TQEX_TEST_LIBTORCH_REQUIRED") == "1":
                raise AssertionError(f"LibTorch shared library is missing: {path}")
            raise unittest.SkipTest("LibTorch shared library has not been built")
        cls.library = ctypes.CDLL(str(path))
        cls.library.tqex_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_backend_available.restype = ctypes.c_int32
        cls.library.tqex_avg_dense.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(AvgResult),
        ]
        cls.library.tqex_avg_dense.restype = ctypes.c_int32
        cls.library.tqex_avg_state_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_avg_state_create.restype = ctypes.c_int32
        cls.library.tqex_avg_state_update.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_avg_state_update.restype = ctypes.c_int32
        cls.library.tqex_avg_state_finalize.argtypes = [ctypes.c_void_p, ctypes.POINTER(AvgResult)]
        cls.library.tqex_avg_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_avg_state_destroy.argtypes = [ctypes.c_void_p]

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.library.tqex_backend_available(device_index, error, len(error))
        return available == 1, error.value.decode("utf-8", errors="replace")

    def average(self, values, scalar_type, device_index=-1):
        result = AvgResult()
        pointer = ctypes.cast(values, ctypes.c_void_p) if values is not None else None
        count = len(values) if values is not None else 0
        status = self.library.tqex_avg_dense(pointer, count, scalar_type, device_index, ctypes.byref(result))
        return status, result

    def test_version_and_cpu_health(self):
        self.assertEqual(self.library.tqex_c_api_version(), 2)
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)

    def test_cpu_average_supported_types(self):
        cases = [
            ((ctypes.c_int32 * 3)(1, 2, 6), 1, 3.0),
            ((ctypes.c_int64 * 2)(2**62, 2**62), 2, float(2**62)),
            ((ctypes.c_float * 3)(1.5, -2.25, 3.75), 3, 1.0),
            ((ctypes.c_double * 4)(1.0, 2.0, 3.0, 4.0), 4, 2.5),
        ]
        for values, scalar_type, expected in cases:
            with self.subTest(scalar_type=scalar_type):
                status, result = self.average(values, scalar_type)
                self.assertEqual(status, 0, result.error.decode())
                self.assertEqual(result.status, 0)
                self.assertEqual(result.is_null, 0)
                self.assertAlmostEqual(result.value, expected)

    def test_empty_input_is_null_and_invalid_type_reports_error(self):
        status, result = self.average(None, 1)
        self.assertEqual(status, 0)
        self.assertEqual(result.is_null, 1)

        values = (ctypes.c_int32 * 1)(1)
        status, result = self.average(values, 999)
        self.assertNotEqual(status, 0)
        self.assertEqual(result.status, status)
        self.assertIn("scalar type", result.error.decode())

    def test_streaming_state_combines_multiple_chunks(self):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_avg_state_create(2, -1, ctypes.byref(state), error, len(error)),
            0,
            error.value.decode(),
        )
        try:
            for values in ((ctypes.c_int64 * 2)(1, 3), (ctypes.c_int64 * 2)(5, 7)):
                self.assertEqual(
                    self.library.tqex_avg_state_update(
                        state, ctypes.cast(values, ctypes.c_void_p), len(values), error, len(error)
                    ),
                    0,
                    error.value.decode(),
                )
            result = AvgResult()
            self.assertEqual(self.library.tqex_avg_state_finalize(state, ctypes.byref(result)), 0)
            self.assertEqual(result.is_null, 0)
            self.assertEqual(result.value, 4.0)
        finally:
            self.library.tqex_avg_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_average(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        values = (ctypes.c_int64 * 4)(1, 3, 5, 7)
        status, result = self.average(values, 2, device_index=0)
        self.assertEqual(status, 0, result.error.decode())
        self.assertEqual(result.is_null, 0)
        self.assertEqual(result.value, 4.0)


if __name__ == "__main__":
    unittest.main()
