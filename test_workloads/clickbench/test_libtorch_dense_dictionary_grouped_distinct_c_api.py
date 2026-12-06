import ctypes
import os
import statistics
import time
import unittest
from array import array
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class GroupedDistinctOnceOrderSpec(ctypes.Structure):
    _fields_ = [
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class DenseDictionaryGroupedDistinctCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not LIBRARY.is_file():
            raise unittest.SkipTest("LibTorch native library has not been built")
        cls.library = ctypes.CDLL(str(LIBRARY))
        lib = cls.library
        lib.tqex_grouped_aggregate_c_api_version.restype = ctypes.c_uint32
        lib.tqex_grouped_aggregate_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_aggregate_backend_available.restype = ctypes.c_int32
        lib.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_create.restype = ctypes.c_int32
        lib.tqex_batch_add_column.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_add_column.restype = ctypes.c_int32
        lib.tqex_batch_add_string_column.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_add_string_column.restype = ctypes.c_int32
        lib.tqex_batch_attach_dictionary_domain.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
        lib.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        lib.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

        lib.tqex_grouped_dictionary_distinct_once_create_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(GroupedDistinctOnceOrderSpec),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_dictionary_distinct_once_create_batch.restype = (
            ctypes.c_int32
        )
        lib.tqex_grouped_dictionary_distinct_once_row_count.argtypes = [
            ctypes.c_void_p
        ]
        lib.tqex_grouped_dictionary_distinct_once_row_count.restype = (
            ctypes.c_int64
        )
        lib.tqex_grouped_dictionary_distinct_once_export_count.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_dictionary_distinct_once_export_count.restype = (
            ctypes.c_int32
        )
        lib.tqex_grouped_dictionary_distinct_once_destroy.argtypes = [
            ctypes.c_void_p
        ]

        # Generic one-shot is the 1M A/B baseline. It first discovers numeric
        # groups and maps every pair back through searchsorted.
        lib.tqex_grouped_distinct_once_create_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_distinct_once_create_batch.restype = ctypes.c_int32
        lib.tqex_grouped_distinct_once_export_count_ordered.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedDistinctOnceOrderSpec),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_distinct_once_export_count_ordered.restype = ctypes.c_int32
        lib.tqex_grouped_distinct_once_destroy.argtypes = [ctypes.c_void_p]

    @staticmethod
    def _error(buffer):
        return buffer.value.decode("utf-8", errors="replace")

    def _check(self, status, error):
        self.assertEqual(status, 0, self._error(error))

    def _create_batch(self, row_count, device_index):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self._check(
            self.library.tqex_batch_create(
                row_count, device_index, ctypes.byref(batch), error, len(error)
            ),
            error,
        )
        return batch

    def _add_column(self, batch, values, scalar_type, validity=None):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        validity_buffer = (
            (ctypes.c_uint8 * len(validity))(*validity)
            if validity is not None
            else None
        )
        self._check(
            self.library.tqex_batch_add_column(
                batch,
                ctypes.cast(values, ctypes.c_void_p),
                scalar_type,
                validity_buffer,
                ctypes.byref(slot),
                error,
                len(error),
            ),
            error,
        )
        return slot.value

    def _add_dictionary_string(
        self, batch, strings, codes, cardinality, validity=None, domain_id=41
    ):
        offsets = [0]
        payload = bytearray()
        for value in strings:
            payload.extend(value)
            offsets.append(len(payload))
        offsets_buffer = (ctypes.c_int64 * len(offsets))(*offsets)
        payload_buffer = (
            (ctypes.c_uint8 * len(payload))(*payload) if payload else None
        )
        validity_buffer = (
            (ctypes.c_uint8 * len(validity))(*validity)
            if validity is not None
            else None
        )
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self._check(
            self.library.tqex_batch_add_string_column(
                batch,
                offsets_buffer,
                payload_buffer,
                len(payload),
                validity_buffer,
                None,
                ctypes.byref(slot),
                error,
                len(error),
            ),
            error,
        )
        code_buffer = (ctypes.c_int32 * len(codes))(*codes)
        domain = DictionaryDomain(domain_id, cardinality, 2)
        self._check(
            self.library.tqex_batch_attach_dictionary_domain(
                batch,
                slot.value,
                code_buffer,
                len(codes),
                ctypes.byref(domain),
                error,
                len(error),
            ),
            error,
        )
        return slot.value

    def _run_dense(self, batch, group_slot, value_slot, row_count, order):
        result = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self._check(
            self.library.tqex_grouped_dictionary_distinct_once_create_batch(
                batch,
                group_slot,
                value_slot,
                row_count,
                ctypes.byref(order),
                ctypes.byref(result),
                error,
                len(error),
            ),
            error,
        )
        try:
            count = self.library.tqex_grouped_dictionary_distinct_once_row_count(
                result
            )
            codes = (ctypes.c_int32 * count)()
            validity = (ctypes.c_uint8 * count)()
            counts = (ctypes.c_int64 * count)()
            written = ctypes.c_int64(-1)
            self._check(
                self.library.tqex_grouped_dictionary_distinct_once_export_count(
                    result,
                    codes,
                    validity,
                    counts,
                    count,
                    ctypes.byref(written),
                    error,
                    len(error),
                ),
                error,
            )
            return [
                (codes[index] if validity[index] else None, counts[index])
                for index in range(written.value)
            ]
        finally:
            self.library.tqex_grouped_dictionary_distinct_once_destroy(result)

    def _exact_case(self, device_index):
        strings = [b"c"] * 12
        codes = [2, 2, 0, 0, 4, 4, 0, 0, 2, 3, 3, 1]
        group_validity = [1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1]
        values = (ctypes.c_int64 * 12)(
            10,
            10,
            7,
            8,
            30,
            31,
            11,
            99,
            12,
            -(1 << 63),
            (1 << 63) - 1,
            77,
        )
        value_validity = [1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1]
        selection = (ctypes.c_uint8 * 12)(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0)
        batch = self._create_batch(12, device_index)
        try:
            group_slot = self._add_dictionary_string(
                batch, strings, codes, 6, group_validity
            )
            value_slot = self._add_column(batch, values, 2, value_validity)
            selection_slot = self._add_column(batch, selection, 5)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self._check(
                self.library.tqex_batch_intersect_selection_bool_slot(
                    batch, selection_slot, error, len(error)
                ),
                error,
            )
            return self._run_dense(
                batch,
                group_slot,
                value_slot,
                12,
                GroupedDistinctOnceOrderSpec(1, 0, 10, 0),
            )
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_cpu_exact_activity_nulls_gaps_ties_and_int64_edges(self):
        self.assertEqual(self.library.tqex_grouped_aggregate_c_api_version(), 13)
        self.assertEqual(
            self._exact_case(-1),
            [(2, 2), (3, 2), (0, 1), (None, 1), (4, 0)],
        )

    def test_cpu_empty_limit_offset_and_limit_cap(self):
        empty = self._create_batch(0, -1)
        try:
            group_slot = self._add_dictionary_string(empty, [], [], 4)
            values = (ctypes.c_int32 * 0)()
            value_slot = self._add_column(empty, values, 1)
            self.assertEqual(
                self._run_dense(
                    empty,
                    group_slot,
                    value_slot,
                    0,
                    GroupedDistinctOnceOrderSpec(1, 0, 10, 0),
                ),
                [],
            )
        finally:
            self.library.tqex_batch_destroy(empty)

        batch = self._create_batch(4, -1)
        result = ctypes.c_void_p()
        try:
            group_slot = self._add_dictionary_string(
                batch, [b"a", b"b", b"c", b"a"], [0, 1, 2, 0], 3
            )
            values = (ctypes.c_int32 * 4)(7, 8, 9, 10)
            value_slot = self._add_column(batch, values, 1)
            self.assertEqual(
                self._run_dense(
                    batch,
                    group_slot,
                    value_slot,
                    4,
                    GroupedDistinctOnceOrderSpec(1, 0, 1, 1),
                ),
                [(1, 1)],
            )
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            bad_order = GroupedDistinctOnceOrderSpec(1, 0, 10_001, 0)
            status = self.library.tqex_grouped_dictionary_distinct_once_create_batch(
                batch,
                group_slot,
                value_slot,
                4,
                ctypes.byref(bad_order),
                ctypes.byref(result),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("10000", self._error(error))
            self.assertFalse(result.value)
        finally:
            self.library.tqex_grouped_dictionary_distinct_once_destroy(result)
            self.library.tqex_batch_destroy(batch)

    def test_cpu_rejects_non_authoritative_group_dictionary(self):
        batch = self._create_batch(1, -1)
        result = ctypes.c_void_p()
        try:
            offsets = (ctypes.c_int64 * 2)(0, 1)
            payload = (ctypes.c_uint8 * 1)(ord("x"))
            slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self._check(
                self.library.tqex_batch_add_string_column(
                    batch,
                    offsets,
                    payload,
                    1,
                    None,
                    None,
                    ctypes.byref(slot),
                    error,
                    len(error),
                ),
                error,
            )
            values = (ctypes.c_int64 * 1)(7)
            value_slot = self._add_column(batch, values, 2)
            order = GroupedDistinctOnceOrderSpec(1, 0, 10, 0)
            status = self.library.tqex_grouped_dictionary_distinct_once_create_batch(
                batch,
                slot.value,
                value_slot,
                1,
                ctypes.byref(order),
                ctypes.byref(result),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("authoritative", self._error(error))
            self.assertFalse(result.value)
        finally:
            self.library.tqex_grouped_dictionary_distinct_once_destroy(result)
            self.library.tqex_batch_destroy(batch)

    def test_cuda_matches_cpu_when_available(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        if self.library.tqex_grouped_aggregate_backend_available(
            0, error, len(error)
        ) != 1:
            self.skipTest(self._error(error) or "CUDA backend unavailable")
        self.assertEqual(self._exact_case(0), self._exact_case(-1))

    def _time_dense(self, batch, group_slot, value_slot, row_count):
        started = time.perf_counter()
        self._run_dense(
            batch,
            group_slot,
            value_slot,
            row_count,
            GroupedDistinctOnceOrderSpec(1, 0, 10, 0),
        )
        return time.perf_counter() - started

    def _time_generic(self, batch, group_slot, value_slot, row_count):
        result = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        started = time.perf_counter()
        self._check(
            self.library.tqex_grouped_distinct_once_create_batch(
                batch,
                group_slot,
                value_slot,
                row_count,
                ctypes.byref(result),
                error,
                len(error),
            ),
            error,
        )
        try:
            keys = (ctypes.c_int64 * 10)()
            validity = (ctypes.c_uint8 * 10)()
            counts = (ctypes.c_int64 * 10)()
            written = ctypes.c_int64(-1)
            order = GroupedDistinctOnceOrderSpec(1, 0, 10, 0)
            self._check(
                self.library.tqex_grouped_distinct_once_export_count_ordered(
                    result,
                    ctypes.byref(order),
                    keys,
                    validity,
                    counts,
                    10,
                    ctypes.byref(written),
                    error,
                    len(error),
                ),
                error,
            )
            self.assertEqual(written.value, 10)
            return time.perf_counter() - started
        finally:
            self.library.tqex_grouped_distinct_once_destroy(result)

    def _run_1m_comparison(self, device_index):
        row_count = 1_000_000
        codes = array("i", (index % 4096 for index in range(row_count)))
        values = array(
            "q", ((index * 1_000_003) % 250_000 for index in range(row_count))
        )
        offsets = [b""] * row_count
        batch = self._create_batch(row_count, device_index)
        code_buffer = (ctypes.c_int32 * row_count).from_buffer(codes)
        value_buffer = (ctypes.c_int64 * row_count).from_buffer(values)
        try:
            string_slot = self._add_dictionary_string(
                batch, offsets, codes, 4096, domain_id=77
            )
            numeric_group_slot = self._add_column(batch, code_buffer, 1)
            value_slot = self._add_column(batch, value_buffer, 2)
            self._time_dense(batch, string_slot, value_slot, row_count)
            self._time_generic(batch, numeric_group_slot, value_slot, row_count)
            dense = [
                self._time_dense(batch, string_slot, value_slot, row_count)
                for _ in range(3)
            ]
            generic = [
                self._time_generic(
                    batch, numeric_group_slot, value_slot, row_count
                )
                for _ in range(3)
            ]
            dense_median = statistics.median(dense)
            generic_median = statistics.median(generic)
            print(
                "dense-dictionary-grouped-distinct-1m "
                f"device={'cuda:0' if device_index == 0 else 'cpu'} "
                f"dense={dense_median * 1000:.3f}ms "
                f"generic={generic_median * 1000:.3f}ms "
                f"speedup={generic_median / dense_median:.3f}x"
            )
            return dense_median, generic_median
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(
        os.environ.get("TQEX_RUN_1M_MICRO") == "1",
        "set TQEX_RUN_1M_MICRO=1 for the 1M dense dictionary CPU A/B",
    )
    def test_cpu_1m_beats_generic_group_discovery(self):
        dense, generic = self._run_1m_comparison(-1)
        self.assertLess(dense, generic)

    @unittest.skipUnless(
        os.environ.get("TQEX_RUN_1M_CUDA_MICRO") == "1",
        "set TQEX_RUN_1M_CUDA_MICRO=1 for the 1M dense dictionary CUDA A/B",
    )
    def test_cuda_1m_beats_generic_group_discovery(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        if self.library.tqex_grouped_aggregate_backend_available(
            0, error, len(error)
        ) != 1:
            self.skipTest(self._error(error) or "CUDA backend unavailable")
        dense, generic = self._run_1m_comparison(0)
        self.assertLess(dense, generic)


if __name__ == "__main__":
    unittest.main()
