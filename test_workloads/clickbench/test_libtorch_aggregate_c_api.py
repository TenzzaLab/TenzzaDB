import ctypes
import math
import os
import statistics
import time
import unittest
from array import array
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


class AggregateBatchInput(ctypes.Structure):
    _fields_ = [
        ("input_index", ctypes.c_int32),
        ("data_slot", ctypes.c_int32),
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
        cls.library.tqex_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_update_many_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(AggregateBatchInput),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_update_many_batch.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(AggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_destroy.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_create.restype = ctypes.c_int32
        cls.library.tqex_batch_add_column.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_add_column.restype = ctypes.c_int32
        cls.library.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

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

    def create_batch(self, row_count, device_index=-1):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        return status, batch, error.value.decode("utf-8", errors="replace")

    def add_batch_column(self, batch, values, scalar_type, validity=None):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        validity_ptr = (
            ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8))
            if validity is not None
            else None
        )
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(values, ctypes.c_void_p),
            scalar_type,
            validity_ptr,
            ctypes.byref(slot),
            error,
            len(error),
        )
        return status, slot.value, error.value.decode("utf-8", errors="replace")

    def intersect_batch_selection(self, batch, bool_slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_intersect_selection_bool_slot(
            batch, bool_slot, error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def update_batch(self, state, batch, input_index, column_slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_aggregate_state_update_batch(
            state, input_index, batch, column_slot, error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def update_many_batch(self, state, batch, inputs):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        descriptors = (
            (AggregateBatchInput * len(inputs))(*inputs) if inputs else None
        )
        status = self.library.tqex_aggregate_state_update_many_batch(
            state, batch, descriptors, len(inputs), error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def finalize_state(self, state, spec_count):
        results = (AggregateResult * spec_count)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_aggregate_state_finalize(state, results, spec_count, error, len(error))
        return status, list(results), error.value.decode("utf-8", errors="replace")

    def test_version_and_cpu_health(self):
        self.assertEqual(self.library.tqex_aggregate_c_api_version(), 5)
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

    def _run_update_many_batch_parity(self, device_index):
        specs = [
            AggregateSpec(1, 2, -1),
            AggregateSpec(2, 2, 0),
            AggregateSpec(3, 2, 0),
            AggregateSpec(2, 1, 1),
            AggregateSpec(3, 1, 1),
            AggregateSpec(6, 1, 1),
            AggregateSpec(2, 4, 2),
            AggregateSpec(3, 4, 2),
            AggregateSpec(6, 4, 2),
        ]
        status, repeated_state, error = self.create_state(
            specs, device_index=device_index
        )
        self.assertEqual(status, 0, error)
        status, many_state, error = self.create_state(
            specs, device_index=device_index
        )
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(10, device_index=device_index)
            self.assertEqual(status, 0, error)
            int64_values = (ctypes.c_int64 * 10)(
                (1 << 63) - 1,
                1,
                -(1 << 63),
                -1,
                5,
                10,
                100,
                200,
                -((1 << 63) - 1),
                (1 << 63) - 1,
            )
            int64_validity = (ctypes.c_uint8 * 10)(1, 0, 1, 1, 1, 1, 1, 1, 1, 1)
            int32_values = (ctypes.c_int32 * 10)(
                (1 << 31) - 1,
                1,
                -(1 << 31),
                -1,
                5,
                -5,
                7,
                8,
                -((1 << 31) - 1),
                (1 << 31) - 1,
            )
            int32_validity = (ctypes.c_uint8 * 10)(1, 1, 1, 0, 1, 1, 1, 1, 1, 1)
            float64_values = (ctypes.c_double * 10)(
                1.5, 2.5, 3.0, 4.0, -1.0, 2.0, 8.0, 9.0, 0.5, 5.0
            )
            float64_validity = (ctypes.c_uint8 * 10)(1, 1, 1, 1, 0, 1, 1, 1, 1, 1)
            selection = (ctypes.c_uint8 * 10)(1, 1, 1, 1, 1, 1, 0, 1, 1, 1)

            status, int64_slot, error = self.add_batch_column(
                batch, int64_values, 2, validity=int64_validity
            )
            self.assertEqual(status, 0, error)
            status, int32_slot, error = self.add_batch_column(
                batch, int32_values, 1, validity=int32_validity
            )
            self.assertEqual(status, 0, error)
            status, float64_slot, error = self.add_batch_column(
                batch, float64_values, 4, validity=float64_validity
            )
            self.assertEqual(status, 0, error)
            status, selection_slot, error = self.add_batch_column(
                batch, selection, 5
            )
            self.assertEqual(status, 0, error)
            status, error = self.intersect_batch_selection(batch, selection_slot)
            self.assertEqual(status, 0, error)

            inputs = [
                AggregateBatchInput(-1, -1),
                AggregateBatchInput(0, int64_slot),
                AggregateBatchInput(1, int32_slot),
                AggregateBatchInput(2, float64_slot),
            ]
            for _ in range(2):
                for descriptor in inputs:
                    status, error = self.update_batch(
                        repeated_state,
                        batch,
                        descriptor.input_index,
                        descriptor.data_slot,
                    )
                    self.assertEqual(status, 0, error)
                status, error = self.update_many_batch(many_state, batch, inputs)
                self.assertEqual(status, 0, error)

            status, repeated, error = self.finalize_state(
                repeated_state, len(specs)
            )
            self.assertEqual(status, 0, error)
            status, many, error = self.finalize_state(many_state, len(specs))
            self.assertEqual(status, 0, error)

            def packed(results):
                return [
                    (
                        item.is_null,
                        item.value_kind,
                        item.int64_value,
                        item.double_value,
                        item.int128_lower,
                        item.int128_upper,
                    )
                    for item in results
                ]

            self.assertEqual(packed(many), packed(repeated))
            self.assertEqual(many[0].int64_value, 18)
            self.assertEqual(many[1].int64_value, 16)
            self.assertEqual(many[2].int128_upper, 0)
            self.assertEqual(many[2].int128_lower, 426)
            self.assertAlmostEqual(many[5].double_value, 1.0)
            return packed(many)
        finally:
            if batch:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_aggregate_state_destroy(many_state)
            self.library.tqex_aggregate_state_destroy(repeated_state)

    def test_update_many_batch_matches_repeated_exact_int128_nulls_cpu(self):
        self._run_update_many_batch_parity(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_update_many_batch_matches_repeated_and_cpu(self):
        self.assertEqual(
            self._run_update_many_batch_parity(0),
            self._run_update_many_batch_parity(-1),
        )

    @unittest.skipUnless(
        os.environ.get("TQEX_RUN_AGGREGATE_MICROBENCHMARK") == "1",
        "set TQEX_RUN_AGGREGATE_MICROBENCHMARK=1 to run",
    )
    def test_q3_update_many_batch_microbenchmark(self):
        device_index = (
            0
            if os.environ.get("TQEX_AGGREGATE_MICROBENCH_DEVICE", "cuda") == "cuda"
            and torch.cuda.is_available()
            else -1
        )
        row_count = int(
            os.environ.get("TQEX_AGGREGATE_MICROBENCH_ROWS", str(1 << 18))
        )
        adv_buffer = array("i", (index % 16 for index in range(row_count)))
        width_buffer = array("i", (1024 + index % 2048 for index in range(row_count)))
        adv_values = (ctypes.c_int32 * row_count).from_buffer(adv_buffer)
        width_values = (ctypes.c_int32 * row_count).from_buffer(width_buffer)
        specs = [
            AggregateSpec(3, 1, 0),
            AggregateSpec(1, 1, -1),
            AggregateSpec(6, 1, 1),
        ]
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(
                row_count, device_index=device_index
            )
            self.assertEqual(status, 0, error)
            status, adv_slot, error = self.add_batch_column(batch, adv_values, 1)
            self.assertEqual(status, 0, error)
            status, width_slot, error = self.add_batch_column(batch, width_values, 1)
            self.assertEqual(status, 0, error)
            inputs = [
                AggregateBatchInput(0, adv_slot),
                AggregateBatchInput(-1, -1),
                AggregateBatchInput(1, width_slot),
            ]

            def run(use_many):
                status, state, error = self.create_state(
                    specs, device_index=device_index
                )
                self.assertEqual(status, 0, error)
                try:
                    if device_index >= 0:
                        torch.cuda.synchronize(device_index)
                    started = time.perf_counter()
                    if use_many:
                        status, error = self.update_many_batch(state, batch, inputs)
                        self.assertEqual(status, 0, error)
                    else:
                        for descriptor in inputs:
                            status, error = self.update_batch(
                                state,
                                batch,
                                descriptor.input_index,
                                descriptor.data_slot,
                            )
                            self.assertEqual(status, 0, error)
                    status, _, error = self.finalize_state(state, len(specs))
                    self.assertEqual(status, 0, error)
                    if device_index >= 0:
                        torch.cuda.synchronize(device_index)
                    return time.perf_counter() - started
                finally:
                    self.library.tqex_aggregate_state_destroy(state)

            run(False)
            run(True)
            repeated_samples = [run(False) for _ in range(5)]
            many_samples = [run(True) for _ in range(5)]
            repeated_median = statistics.median(repeated_samples)
            many_median = statistics.median(many_samples)
            self.assertGreater(repeated_median, 0.0)
            self.assertGreater(many_median, 0.0)
            print(
                "aggregate_update_many_batch_ab "
                f"device={'cuda:0' if device_index >= 0 else 'cpu'} "
                f"rows={row_count} "
                f"repeated_ms={repeated_median * 1000:.3f} "
                f"many_ms={many_median * 1000:.3f} "
                f"speedup={repeated_median / many_median:.3f}x"
            )
        finally:
            if batch:
                self.library.tqex_batch_destroy(batch)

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
