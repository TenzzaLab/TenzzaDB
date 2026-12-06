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


class GroupedDistinctOnceOrderSpec(ctypes.Structure):
    _fields_ = [
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class GroupedAggregateSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
    ]


class GroupedTopNSpec(ctypes.Structure):
    _fields_ = [
        ("aggregate_index", ctypes.c_int32),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("active_group_count", ctypes.c_int64),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class GroupedDistinctOnceCApiTests(unittest.TestCase):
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
        lib.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        lib.tqex_batch_truncate_columns.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_truncate_columns.restype = ctypes.c_int32
        lib.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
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
        lib.tqex_grouped_distinct_once_group_count.argtypes = [ctypes.c_void_p]
        lib.tqex_grouped_distinct_once_group_count.restype = ctypes.c_int64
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

        # The 1M comparison intentionally uses the production resident encoder
        # plus the existing streaming distinct LSM as its old-path baseline.
        lib.tqex_group_key_state_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_group_key_state_create.restype = ctypes.c_int32
        lib.tqex_group_key_state_encode_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_group_key_state_encode_batch.restype = ctypes.c_int32
        lib.tqex_group_key_active_group_count.argtypes = [ctypes.c_void_p]
        lib.tqex_group_key_active_group_count.restype = ctypes.c_int64
        lib.tqex_group_key_state_destroy.argtypes = [ctypes.c_void_p]
        lib.tqex_grouped_aggregate_state_create.argtypes = [
            ctypes.POINTER(GroupedAggregateSpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_aggregate_state_create.restype = ctypes.c_int32
        lib.tqex_grouped_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_aggregate_state_update_batch.restype = ctypes.c_int32
        lib.tqex_grouped_aggregate_state_select_topn_group_ids.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedTopNSpec),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_aggregate_state_select_topn_group_ids.restype = ctypes.c_int32
        lib.tqex_grouped_aggregate_state_destroy.argtypes = [ctypes.c_void_p]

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
        validity_pointer = (
            ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8))
            if validity is not None
            else None
        )
        self._check(
            self.library.tqex_batch_add_column(
                batch,
                ctypes.cast(values, ctypes.c_void_p),
                scalar_type,
                validity_pointer,
                ctypes.byref(slot),
                error,
                len(error),
            ),
            error,
        )
        return slot.value

    def _run_case(self, device_index, scalar_type):
        ctype = ctypes.c_int32 if scalar_type == 1 else ctypes.c_int64
        groups = (ctype * 9)(2, 2, 1, 1, 3, 3, 41, 9, 7)
        values = (ctype * 9)(10, 10, 7, 8, 30, 31, 11, 12, 99)
        group_validity = (ctypes.c_uint8 * 9)(1, 1, 1, 1, 1, 1, 0, 1, 1)
        value_validity = (ctypes.c_uint8 * 9)(1, 1, 1, 0, 0, 0, 1, 1, 1)
        selection = (ctypes.c_uint8 * 9)(1, 1, 1, 1, 1, 1, 1, 0, 0)
        batch = self._create_batch(9, device_index)
        result = ctypes.c_void_p()
        try:
            group_slot = self._add_column(
                batch, groups, scalar_type, group_validity
            )
            value_slot = self._add_column(
                batch, values, scalar_type, value_validity
            )
            selection_slot = self._add_column(batch, selection, 5)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self._check(
                self.library.tqex_batch_intersect_selection_bool_slot(
                    batch, selection_slot, error, len(error)
                ),
                error,
            )
            self._check(
                self.library.tqex_grouped_distinct_once_create_batch(
                    batch,
                    group_slot,
                    value_slot,
                    9,
                    ctypes.byref(result),
                    error,
                    len(error),
                ),
                error,
            )
            self.assertEqual(
                self.library.tqex_grouped_distinct_once_group_count(result), 4
            )
            keys = (ctypes.c_int64 * 4)()
            validity = (ctypes.c_uint8 * 4)()
            counts = (ctypes.c_int64 * 4)()
            written = ctypes.c_int64(-1)
            order = GroupedDistinctOnceOrderSpec(1, 1, 4, 0)
            self._check(
                self.library.tqex_grouped_distinct_once_export_count_ordered(
                    result,
                    ctypes.byref(order),
                    keys,
                    validity,
                    counts,
                    4,
                    ctypes.byref(written),
                    error,
                    len(error),
                ),
                error,
            )
            return [
                (keys[index] if validity[index] else None, counts[index])
                for index in range(written.value)
            ]
        finally:
            self.library.tqex_grouped_distinct_once_destroy(result)
            self.library.tqex_batch_destroy(batch)

    def test_cpu_null_selection_and_fixed_width_types(self):
        expected = [(None, 1), (1, 1), (2, 1), (3, 0)]
        self.assertEqual(self._run_case(-1, 1), expected)
        self.assertEqual(self._run_case(-1, 2), expected)
        self.assertEqual(self.library.tqex_grouped_aggregate_c_api_version(), 13)

    def test_cpu_limit_offset_and_morsel_cap(self):
        groups = (ctypes.c_int32 * 4)(3, 1, 2, 1)
        values = (ctypes.c_int64 * 4)(7, 9, 7, 10)
        batch = self._create_batch(4, -1)
        result = ctypes.c_void_p()
        try:
            group_slot = self._add_column(batch, groups, 1)
            value_slot = self._add_column(batch, values, 2)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_distinct_once_create_batch(
                batch,
                group_slot,
                value_slot,
                3,
                ctypes.byref(result),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("morsel cap", self._error(error))
            self.assertFalse(result.value)

            self._check(
                self.library.tqex_grouped_distinct_once_create_batch(
                    batch,
                    group_slot,
                    value_slot,
                    4,
                    ctypes.byref(result),
                    error,
                    len(error),
                ),
                error,
            )
            keys = (ctypes.c_int64 * 1)()
            validity = (ctypes.c_uint8 * 1)()
            counts = (ctypes.c_int64 * 1)()
            written = ctypes.c_int64(-1)
            order = GroupedDistinctOnceOrderSpec(1, 0, 1, 1)
            self._check(
                self.library.tqex_grouped_distinct_once_export_count_ordered(
                    result,
                    ctypes.byref(order),
                    keys,
                    validity,
                    counts,
                    1,
                    ctypes.byref(written),
                    error,
                    len(error),
                ),
                error,
            )
            self.assertEqual((written.value, keys[0], validity[0], counts[0]), (1, 2, 1, 1))
        finally:
            self.library.tqex_grouped_distinct_once_destroy(result)
            self.library.tqex_batch_destroy(batch)

    def test_cuda_matches_cpu_when_available(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        if self.library.tqex_grouped_aggregate_backend_available(
            0, error, len(error)
        ) != 1:
            self.skipTest(self._error(error) or "CUDA backend unavailable")
        self.assertEqual(self._run_case(0, 1), self._run_case(-1, 1))
        self.assertEqual(self._run_case(0, 2), self._run_case(-1, 2))

    def _run_one_shot_top10(self, batch, group_slot, value_slot, row_count):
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

    def _run_old_encode_lsm_top10(self, batch, group_slot, value_slot):
        key_state = ctypes.c_void_p()
        aggregate_state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        started = time.perf_counter()
        self._check(
            self.library.tqex_group_key_state_create(
                1, -1, ctypes.byref(key_state), error, len(error)
            ),
            error,
        )
        try:
            group_id_slot = ctypes.c_int32(-1)
            self._check(
                self.library.tqex_group_key_state_encode_batch(
                    key_state,
                    batch,
                    group_slot,
                    ctypes.byref(group_id_slot),
                    error,
                    len(error),
                ),
                error,
            )
            group_count = self.library.tqex_group_key_active_group_count(key_state)
            spec = GroupedAggregateSpec(7, 2, 0)
            self._check(
                self.library.tqex_grouped_aggregate_state_create(
                    ctypes.byref(spec),
                    1,
                    group_count,
                    2,
                    -1,
                    ctypes.byref(aggregate_state),
                    error,
                    len(error),
                ),
                error,
            )
            self._check(
                self.library.tqex_grouped_aggregate_state_update_batch(
                    aggregate_state,
                    0,
                    batch,
                    group_id_slot.value,
                    value_slot,
                    error,
                    len(error),
                ),
                error,
            )
            selected = (ctypes.c_int64 * 10)()
            written = ctypes.c_int64(-1)
            topn = GroupedTopNSpec(0, 1, 0, group_count, 10, 0)
            self._check(
                self.library.tqex_grouped_aggregate_state_select_topn_group_ids(
                    aggregate_state,
                    ctypes.byref(topn),
                    selected,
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
            self.library.tqex_grouped_aggregate_state_destroy(aggregate_state)
            self.library.tqex_group_key_state_destroy(key_state)
            self._check(
                self.library.tqex_batch_truncate_columns(
                    batch, 2, error, len(error)
                ),
                error,
            )

    @unittest.skipUnless(
        os.environ.get("TQEX_RUN_1M_MICRO") == "1",
        "set TQEX_RUN_1M_MICRO=1 for the 1M resident comparison",
    )
    def test_cpu_1m_beats_group_encode_plus_distinct_lsm(self):
        row_count = 1_000_000
        groups = array("i", (index % 120 for index in range(row_count)))
        values = array(
            "q", ((index * 1_000_003) % 250_000 for index in range(row_count))
        )
        batch = self._create_batch(row_count, -1)
        group_buffer = (ctypes.c_int32 * row_count).from_buffer(groups)
        value_buffer = (ctypes.c_int64 * row_count).from_buffer(values)
        try:
            group_slot = self._add_column(batch, group_buffer, 1)
            value_slot = self._add_column(batch, value_buffer, 2)
            self._run_one_shot_top10(batch, group_slot, value_slot, row_count)
            self._run_old_encode_lsm_top10(batch, group_slot, value_slot)
            one_shot = [
                self._run_one_shot_top10(
                    batch, group_slot, value_slot, row_count
                )
                for _ in range(3)
            ]
            old_path = [
                self._run_old_encode_lsm_top10(batch, group_slot, value_slot)
                for _ in range(3)
            ]
            one_shot_median = statistics.median(one_shot)
            old_path_median = statistics.median(old_path)
            print(
                "grouped-distinct-1m "
                f"one-shot={one_shot_median * 1000:.3f}ms "
                f"encode-lsm={old_path_median * 1000:.3f}ms "
                f"speedup={old_path_median / one_shot_median:.3f}x"
            )
            self.assertLess(one_shot_median, old_path_median)
        finally:
            self.library.tqex_batch_destroy(batch)


if __name__ == "__main__":
    unittest.main()
