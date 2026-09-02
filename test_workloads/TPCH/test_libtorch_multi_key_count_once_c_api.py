import ctypes
import unittest
from collections import Counter
from pathlib import Path

import torch

from test_workloads.TPCH import test_libtorch_composite_group_key_c_api as composite


ERROR_CAPACITY = composite.ERROR_CAPACITY
ScalarType = composite.ScalarType


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_multi_key_count_once_c_api.cpp"
HEADER = PROJECT_ROOT / "native" / "include" / "tqex_multi_key_count_once_c_api.h"
MAX_KEYS = 8


class Key(ctypes.Structure):
    _fields_ = [
        ("slot", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
    ]


class Spec(ctypes.Structure):
    _fields_ = [
        ("key_count", ctypes.c_int32),
        ("keys", Key * MAX_KEYS),
        ("descending", ctypes.c_int32),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class Domain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class Row(ctypes.Structure):
    _fields_ = [
        ("key_values", ctypes.c_int64 * MAX_KEYS),
        ("key_validity", ctypes.c_int64 * MAX_KEYS),
        ("count", ctypes.c_int64),
    ]


class MultiKeyCountOnceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        composite.CompositeGroupKeyTest.setUpClass()
        cls.helper = composite.CompositeGroupKeyTest("runTest")
        cls.library = composite.CompositeGroupKeyTest.library
        lib = cls.library
        lib.tqex_multi_key_count_once_c_api_version.restype = ctypes.c_uint32
        lib.tqex_multi_key_count_once_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_multi_key_count_once_backend_available.restype = ctypes.c_int32
        lib.tqex_multi_key_count_once_export_ordered.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Spec),
            ctypes.POINTER(Row),
            ctypes.c_int64,
            ctypes.POINTER(Domain),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_multi_key_count_once_export_ordered.restype = ctypes.c_int32

    def _run(self, device_index):
        values = [
            (1, 10, 2),
            (1, 10, 2),
            (1, 10, 0),
            (None, 10, 1),
            (None, 10, 1),
            (2, None, 3),
            (2, None, 3),
            (2, None, 3),
            (9, 99, 0),
        ]
        selection = [1] * 8 + [0]
        batch = self.helper.create_batch(len(values), device_index)
        state_keepalive = None
        try:
            first = self.helper.add_column(
                batch,
                ScalarType.INT32,
                [0 if row[0] is None else row[0] for row in values],
                [row[0] is not None for row in values],
            )
            second = self.helper.add_column(
                batch,
                ScalarType.INT64,
                [0 if row[1] is None else row[1] for row in values],
                [row[1] is not None for row in values],
            )
            strings = [b"", b"a\x00b", "雪".encode(), b"\xff"]
            third = self.helper.add_string_column(
                batch, [strings[row[2]] for row in values]
            )
            state_keepalive = self.helper.attach_dictionary_domain(
                batch, third, [row[2] for row in values], 7001, 4
            )
            selector = self.helper.add_column(
                batch, ScalarType.INT32, selection
            )
            self.helper.apply_selection(batch, selector)
            keys = (Key * MAX_KEYS)()
            keys[0] = Key(first, 1, 1)
            keys[1] = Key(second, 2, 0)
            keys[2] = Key(third, 6, 1)
            spec = Spec(3, keys, 1, 10, 0)
            rows = (Row * 10)()
            domains = (Domain * MAX_KEYS)()
            written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_multi_key_count_once_export_ordered(
                batch,
                ctypes.byref(spec),
                rows,
                10,
                domains,
                MAX_KEYS,
                ctypes.byref(written),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode())
            actual = [
                (
                    tuple(
                        rows[index].key_values[key]
                        if rows[index].key_validity[key]
                        else None
                        for key in range(3)
                    ),
                    rows[index].count,
                )
                for index in range(written.value)
            ]
            selected = [row for row, keep in zip(values, selection) if keep]
            counts = Counter(selected)

            def key_rank(row):
                key, count = row
                return (
                    -count,
                    (0, 0) if key[0] is None else (1, key[0]),
                    (1, 0) if key[1] is None else (0, key[1]),
                    (0, 0) if key[2] is None else (1, key[2]),
                )

            expected = sorted(counts.items(), key=key_rank)
            self.assertEqual(actual, expected)
            self.assertEqual((domains[0].id, domains[0].semantics), (0, 0))
            self.assertEqual((domains[1].id, domains[1].semantics), (0, 0))
            self.assertEqual(
                (domains[2].id, domains[2].cardinality, domains[2].semantics),
                (7001, 4, 2),
            )
            return actual
        finally:
            self.assertIsNotNone(state_keepalive)
            self.library.tqex_batch_destroy(batch)

    def test_version_cpu_exact_selection_nulls_and_dictionary_domain(self):
        self.assertEqual(self.library.tqex_multi_key_count_once_c_api_version(), 1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_multi_key_count_once_backend_available(
                -1, error, len(error)
            ),
            1,
            error.value.decode(),
        )
        self._run(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_matches_cpu(self):
        self.assertEqual(self._run(0), self._run(-1))

    def test_source_is_tensorized_and_one_selected_transfer(self):
        source = SOURCE.read_text(encoding="utf-8")
        header = HEADER.read_text(encoding="utf-8")
        self.assertNotIn("for (int64_t row", source)
        self.assertNotIn("while (", source)
        self.assertEqual(source.count(".to(at::kCPU)"), 1)
        self.assertIn("StableLexOrder", source)
        self.assertIn("at::topk", source)
        self.assertIn("at::stack(columns, 1).contiguous()", source)
        self.assertIn("sizeof(tqex_multi_key_count_once_row)", source)
        self.assertIn("TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS 8u", header)
        self.assertIn("SPDX-License-Identifier: Apache-2.0", source)


if __name__ == "__main__":
    unittest.main()
