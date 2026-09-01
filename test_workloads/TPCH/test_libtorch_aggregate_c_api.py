import ctypes
import math
import os
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class AggregateSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
    ]


class AggregateResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("value_kind", ctypes.c_int32),
        ("int64_value", ctypes.c_int64),
        ("double_value", ctypes.c_double),
        ("int128_lower", ctypes.c_uint64),
        ("int128_upper", ctypes.c_int64),
        ("error", ctypes.c_char * ERROR_CAPACITY),
    ]


class AggregateCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY)).resolve()
        if not path.is_file():
            if os.environ.get("TQEX_TEST_LIBTORCH_REQUIRED") == "1":
                raise AssertionError(f"LibTorch shared library is missing: {path}")
            raise unittest.SkipTest("LibTorch shared library has not been built")
        cls.library = ctypes.CDLL(str(path))
        cls.library.tqex_aggregate_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_aggregate_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_backend_available.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_create.argtypes = [
            ctypes.POINTER(AggregateSpec),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_create.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_update.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_update.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(AggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_destroy.argtypes = [ctypes.c_void_p]

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.library.tqex_aggregate_backend_available(device_index, error, len(error))
        return available == 1, error.value.decode("utf-8", errors="replace")

    def create_state(self, specs, device_index=-1):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        spec_array = (AggregateSpec * len(specs))(*specs)
        status = self.library.tqex_aggregate_state_create(
            spec_array, len(specs), device_index, ctypes.byref(state), error, len(error)
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def update_state(self, state, input_index, values, scalar_type, count=None, validity=None, device_index=-1):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        pointer = ctypes.cast(values, ctypes.c_void_p) if values is not None else None
        if count is None:
            row_count = len(values) if values is not None else 0
        else:
            row_count = count
        validity_ptr = ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
        return self.library.tqex_aggregate_state_update(
            state, input_index, pointer, row_count, validity_ptr, error, len(error)
        ), error.value.decode("utf-8", errors="replace")

    def finalize_state(self, state, spec_count):
        results = (AggregateResult * spec_count)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_aggregate_state_finalize(state, results, spec_count, error, len(error))
        return status, list(results), error.value.decode("utf-8", errors="replace")

    def test_version_and_cpu_health(self):
        self.assertEqual(self.library.tqex_aggregate_c_api_version(), 4)
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)

    def test_empty_state_and_null_semantics(self):
        specs = [
            AggregateSpec(3, 2, 0),  # SUM int64
            AggregateSpec(4, 1, 1),  # MIN int32, DATE carrier
            AggregateSpec(6, 4, 2),  # AVG float64
        ]
        status, state, error = self.create_state(specs)
        self.assertEqual(status, 0, error)
        try:
            status, results, error = self.finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].is_null, 1)
            self.assertEqual(results[0].value_kind, 3)
            self.assertEqual(results[0].int64_value, 0)
            self.assertEqual(results[1].is_null, 1)
            self.assertEqual(results[1].value_kind, 1)
            self.assertEqual(results[2].is_null, 1)
            self.assertEqual(results[2].value_kind, 2)
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    def test_multiple_specs_and_validity_mask(self):
        specs = [
            AggregateSpec(1, 1, -1),  # COUNT_STAR
            AggregateSpec(2, 1, 0),   # COUNT_VALUE over slot 0
            AggregateSpec(3, 1, 0),   # SUM over slot 0, returns exact int64
            AggregateSpec(6, 4, 1),   # AVG over slot 1
        ]
        status, state, error = self.create_state(specs)
        self.assertEqual(status, 0, error)
        try:
            count_only_status, count_only_error = self.update_state(state, -1, None, 1, count=4)
            self.assertEqual(count_only_status, 0, count_only_error)

            int_values = (ctypes.c_int32 * 4)(1, 2, 3, 4)
            validity = (ctypes.c_uint8 * 4)(1, 0, 1, 1)
            status, error = self.update_state(state, 0, int_values, 1, validity=validity)
            self.assertEqual(status, 0, error)

            float_values = (ctypes.c_double * 3)(1.5, 2.5, 3.5)
            status, error = self.update_state(state, 1, float_values, 4)
            self.assertEqual(status, 0, error)

            status, results, error = self.finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].value_kind, 1)
            self.assertEqual(results[0].int64_value, 4)
            self.assertEqual(results[1].value_kind, 1)
            self.assertEqual(results[1].int64_value, 3)
            self.assertEqual(results[2].value_kind, 3)
            self.assertEqual(results[2].int128_lower, 8)
            self.assertEqual(results[2].int128_upper, 0)
            self.assertEqual(results[3].value_kind, 2)
            self.assertAlmostEqual(results[3].double_value, 7.5 / 3.0)
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    def test_streaming_integer_min_max_and_null_filtering(self):
        specs = [
            AggregateSpec(4, 1, 0),  # MIN int32
            AggregateSpec(5, 1, 0),  # MAX int32
            AggregateSpec(3, 2, 1),  # SUM int64
            AggregateSpec(2, 2, 1),  # COUNT_VALUE int64
        ]
        status, state, error = self.create_state(specs)
        self.assertEqual(status, 0, error)
        try:
            first_values = (ctypes.c_int32 * 3)(5, -7, 9)
            first_validity = (ctypes.c_uint8 * 3)(0, 1, 1)
            self.assertEqual(self.update_state(state, 0, first_values, 1, validity=first_validity)[0], 0)
            first_int64 = (ctypes.c_int64 * 2)(2**40, -2**39)
            first_int64_validity = (ctypes.c_uint8 * 2)(1, 0)
            self.assertEqual(self.update_state(state, 1, first_int64, 2, validity=first_int64_validity)[0], 0)

            second_values = (ctypes.c_int32 * 2)(11, -13)
            second_validity = (ctypes.c_uint8 * 2)(1, 1)
            self.assertEqual(self.update_state(state, 0, second_values, 1, validity=second_validity)[0], 0)
            second_int64 = (ctypes.c_int64 * 1)(17)
            self.assertEqual(self.update_state(state, 1, second_int64, 2)[0], 0)

            status, results, error = self.finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].value_kind, 1)
            self.assertEqual(results[0].int64_value, -13)
            self.assertEqual(results[1].value_kind, 1)
            self.assertEqual(results[1].int64_value, 11)
            self.assertEqual(results[2].value_kind, 3)
            self.assertEqual(results[2].int128_lower, 2**40 + 17)
            self.assertEqual(results[2].int128_upper, 0)
            self.assertEqual(results[3].value_kind, 1)
            self.assertEqual(results[3].int64_value, 2)
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    def test_float_nan_ordering_matches_duckdb_min_max(self):
        specs = [
            AggregateSpec(3, 4, 0),  # SUM float64
            AggregateSpec(4, 4, 0),  # MIN float64
            AggregateSpec(5, 4, 0),  # MAX float64
            AggregateSpec(6, 4, 0),  # AVG float64
        ]
        status, state, error = self.create_state(specs)
        self.assertEqual(status, 0, error)
        try:
            first = (ctypes.c_double * 1)(math.nan)
            second = (ctypes.c_double * 1)(1.0)
            self.assertEqual(self.update_state(state, 0, first, 4)[0], 0)
            self.assertEqual(self.update_state(state, 0, second, 4)[0], 0)

            status, results, error = self.finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertTrue(math.isnan(results[0].double_value))
            self.assertEqual(results[1].double_value, 1.0)
            self.assertTrue(math.isnan(results[2].double_value))
            self.assertTrue(math.isnan(results[3].double_value))
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    def test_count_overflow_fails_instead_of_wrapping(self):
        specs = [AggregateSpec(1, 1, -1)]
        status, state, error = self.create_state(specs)
        self.assertEqual(status, 0, error)
        try:
            status, error = self.update_state(state, -1, None, 1, count=2**63 - 1)
            self.assertEqual(status, 0, error)
            status, error = self.update_state(state, -1, None, 1, count=1)
            self.assertNotEqual(status, 0)
            self.assertIn("overflow", error)
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    def test_integer_sum_returns_full_signed_128_bit_result(self):
        specs = [AggregateSpec(3, 2, 0)]
        status, state, error = self.create_state(specs)
        self.assertEqual(status, 0, error)
        try:
            values = (ctypes.c_int64 * 2)(2**63 - 1, 1)
            status, error = self.update_state(state, 0, values, 2)
            self.assertEqual(status, 0, error)
            status, results, error = self.finalize_state(state, 1)
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].value_kind, 3)
            self.assertEqual(results[0].int128_upper, 0)
            self.assertEqual(results[0].int128_lower, 2**63)
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    def test_count_distinct_merges_streaming_integer_updates(self):
        specs = [AggregateSpec(7, 2, 0)]
        status, state, error = self.create_state(specs)
        self.assertEqual(status, 0, error)
        try:
            first = (ctypes.c_int64 * 4)(1, 1, 2, 99)
            validity = (ctypes.c_uint8 * 4)(1, 1, 1, 0)
            self.assertEqual(self.update_state(state, 0, first, 2, validity=validity)[0], 0)
            second = (ctypes.c_int64 * 3)(2, 3, 3)
            self.assertEqual(self.update_state(state, 0, second, 2)[0], 0)
            status, results, error = self.finalize_state(state, 1)
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].int64_value, 3)
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_smoke(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        specs = [
            AggregateSpec(3, 3, 0),  # SUM float32
            AggregateSpec(6, 4, 1),  # AVG float64
        ]
        status, state, error = self.create_state(specs, device_index=0)
        self.assertEqual(status, 0, error)
        try:
            float32_values = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
            self.assertEqual(self.update_state(state, 0, float32_values, 3)[0], 0)
            float64_values = (ctypes.c_double * 4)(10.0, 20.0, 30.0, 40.0)
            self.assertEqual(self.update_state(state, 1, float64_values, 4)[0], 0)

            status, results, error = self.finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].value_kind, 2)
            self.assertAlmostEqual(results[0].double_value, 10.0)
            self.assertEqual(results[1].value_kind, 2)
            self.assertAlmostEqual(results[1].double_value, 25.0)
        finally:
            self.library.tqex_aggregate_state_destroy(state)


if __name__ == "__main__":
    unittest.main()
