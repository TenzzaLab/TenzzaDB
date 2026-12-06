import ctypes
import json
import unittest
from collections import Counter
from pathlib import Path

import torch

from test_workloads.clickbench import test_libtorch_composite_group_key_c_api as composite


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

    def test_distinct_preserves_null_only_groups_and_ignores_duplicate_values(self):
        function = self.library.tqex_multi_key_count_distinct_once_export_ordered
        function.argtypes = [ctypes.c_void_p, ctypes.POINTER(Spec), ctypes.POINTER(Key),
                             ctypes.POINTER(Row), ctypes.c_int64, ctypes.POINTER(Domain),
                             ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
                             ctypes.c_char_p, ctypes.c_size_t]
        function.restype = ctypes.c_int32
        for device in (-1, 0):
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            if device == 0 and not self.library.tqex_multi_key_count_once_backend_available(
                    device, error, len(error)):
                continue
            with self.subTest(device=device):
                batch = self.helper.create_batch(9, device)
                try:
                    first = self.helper.add_column(batch, ScalarType.INT32,
                        [1, 1, 1, 1, 2, 2, 0, 0, 3], [1, 1, 1, 1, 1, 1, 0, 0, 1])
                    second = self.helper.add_column(batch, ScalarType.INT64,
                        [10, 10, 10, 10, 20, 20, 30, 30, 40])
                    value = self.helper.add_column(batch, ScalarType.INT64,
                        [0, 0, 8, 0, 0, 0, 2**62, 2**62, 5],
                        [1, 1, 1, 0, 0, 0, 1, 1, 1])
                    string_value = self.helper.add_string_column(batch,
                        [b'', b'', b'eight', b'', b'', b'', b'wide', b'wide', b'eight'],
                        [1, 1, 1, 0, 0, 0, 1, 1, 1])
                    _dictionary_keepalive = self.helper.attach_dictionary_domain(
                        batch, string_value, [0, 0, 1, 0, 0, 0, 2, 2, 1], 7701, 3)
                    selector = self.helper.add_column(batch, ScalarType.INT32,
                        [1, 1, 1, 1, 1, 1, 1, 1, 0])
                    self.helper.apply_selection(batch, selector)
                    keys = (Key * MAX_KEYS)()
                    keys[0], keys[1] = Key(first, 1, 1), Key(second, 2, 0)
                    for descriptor in (Key(value, 2, 0), Key(string_value, 6, 0)):
                        for descending, limit, offset, expected in (
                            (1, 10, 0, [((1, 10), 2), ((None, 30), 1), ((2, 20), 0)]),
                            (0, 2, 1, [((None, 30), 1), ((1, 10), 2)]),
                        ):
                            spec = Spec(2, keys, descending, limit, offset)
                            rows, domains = (Row * 10)(), (Domain * MAX_KEYS)()
                            written = ctypes.c_int64(-1)
                            status = function(batch, ctypes.byref(spec), ctypes.byref(descriptor),
                                rows, 10, domains, MAX_KEYS, ctypes.byref(written), error, len(error))
                            self.assertEqual(status, 0, error.value.decode())
                            actual = [(tuple(rows[i].key_values[k] if rows[i].key_validity[k] else None
                                             for k in range(2)), rows[i].count)
                                      for i in range(written.value)]
                            self.assertEqual(actual, expected)
                    descriptor.slot = 999
                    self.assertNotEqual(function(batch, ctypes.byref(spec), ctypes.byref(descriptor),
                        rows, 10, domains, MAX_KEYS, ctypes.byref(written), error, len(error)), 0)
                    self.assertEqual(written.value, 0)
                finally:
                    self.helper.library.tqex_batch_destroy(batch)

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

    def test_cpu_packed_keys_overflow_boundaries_nulls_and_signed_extrema(self):
        # Dictionary/dictionary fits INT32, INT32/dictionary fits INT64,
        # INT32/INT32 exceeds INT64, and INT64 must remain a separate sort.
        patterns = [
            [None, 0, 1, 2, 1, 0, None],
            [None, -(2**31), -1, 0, 1, 2**31 - 1, 0],
            [None, -(2**63), -1, 0, 1, 2**63 - 1, 0],
        ]
        for types in ((6, 6), (1, 6), (6, 1), (1, 1), (2, 6, 1),
                      (6, 6, 6, 6, 6, 6, 6, 6), (1, 6, 1, 6, 2, 6, 1, 6)):
            for filtered in (False, True):
                with self.subTest(types=types, filtered=filtered):
                    # Coprime row strides create ties, independent NULLs and
                    # extrema in every significance position.
                    values = [tuple(patterns[{6: 0, 1: 1, 2: 2}[kind]][
                        (row // (7 ** (index % 2)) + index * 3) % 7]
                        for index, kind in enumerate(types)) for row in range(147)]
                    batch = self.helper.create_batch(len(values), -1)
                    keepalive = []
                    try:
                        keys = (Key * MAX_KEYS)()
                        for index, kind in enumerate(types):
                            column = [row[index] for row in values]
                            validity = [value is not None for value in column]
                            null_payload = 0 if kind == 6 else (-(2**31) if kind == 1 else -(2**63))
                            raw = [null_payload if value is None else value for value in column]
                            if kind == 6:
                                slot = self.helper.add_string_column(batch,
                                    [[b"", b"a", b"z"][value] for value in raw], validity)
                                keepalive.append(self.helper.attach_dictionary_domain(
                                    batch, slot, raw, 8100 + index, 3))
                            else:
                                slot = self.helper.add_column(batch,
                                    ScalarType.INT32 if kind == 1 else ScalarType.INT64,
                                    raw, validity)
                            keys[index] = Key(slot, kind, index % 2)
                        selected = values
                        if filtered:
                            mask = [int(index % 3 != 0) for index in range(len(values))]
                            slot = self.helper.add_column(batch, ScalarType.INT32, mask)
                            self.helper.apply_selection(batch, slot)
                            selected = [row for row, keep in zip(values, mask) if keep]
                        counts = Counter(selected)
                        for descending in (0, 1):
                            def rank(item):
                                row, count = item
                                return ((-count if descending else count), *(
                                    ((0 if index % 2 else 1), 0) if value is None
                                    else ((1 if index % 2 else 0), value)
                                    for index, value in enumerate(row)))

                            spec = Spec(len(types), keys, descending, 13, 2)
                            rows, domains = (Row * 13)(), (Domain * MAX_KEYS)()
                            written = ctypes.c_int64(-1)
                            error = ctypes.create_string_buffer(ERROR_CAPACITY)
                            status = self.library.tqex_multi_key_count_once_export_ordered(
                                batch, ctypes.byref(spec), rows, 13, domains, MAX_KEYS,
                                ctypes.byref(written), error, len(error))
                            self.assertEqual(status, 0, error.value.decode())
                            actual = [(tuple(rows[i].key_values[k]
                                if rows[i].key_validity[k] else None for k in range(len(types))),
                                rows[i].count) for i in range(written.value)]
                            self.assertEqual(actual, sorted(counts.items(), key=rank)[2:15])
                            self.assertTrue(all(rows[i].key_values[k] == 0
                                for i in range(written.value) for k in range(len(types))
                                if not rows[i].key_validity[k]))
                    finally:
                        self.library.tqex_batch_destroy(batch)

    def test_cpu_full_packed_count_distinct_nulls_and_windows(self):
        function = self.library.tqex_multi_key_count_distinct_once_export_ordered
        function.argtypes = [ctypes.c_void_p, ctypes.POINTER(Spec), ctypes.POINTER(Key),
                             ctypes.POINTER(Row), ctypes.c_int64, ctypes.POINTER(Domain),
                             ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
                             ctypes.c_char_p, ctypes.c_size_t]
        function.restype = ctypes.c_int32
        inputs = [(None, None, None), (None, None, None),
                  (-(2**31), 0, -(2**63)), (-(2**31), 0, -(2**63)),
                  (0, 1, 0), (0, 1, 0), (0, 1, 2**63 - 1), (0, 1, None),
                  (2**31 - 1, 1, None), (2**31 - 1, 1, None),
                  (0, None, 7), (0, None, 8)]
        for selection in (None, [int(i % 5 != 0) for i in range(len(inputs))],
                          [0] * len(inputs)):
            batch = self.helper.create_batch(len(inputs), -1)
            try:
                first = self.helper.add_column(batch, ScalarType.INT32,
                    [row[0] or 0 for row in inputs], [row[0] is not None for row in inputs])
                second = self.helper.add_string_column(batch,
                    [b"a" if row[1] else b"" for row in inputs],
                    [row[1] is not None for row in inputs])
                keepalive = self.helper.attach_dictionary_domain(batch, second,
                    [row[1] or 0 for row in inputs], 8400, 2)
                value = self.helper.add_column(batch, ScalarType.INT64,
                    [row[2] or 0 for row in inputs], [row[2] is not None for row in inputs])
                selected = inputs
                if selection is not None:
                    selector = self.helper.add_column(batch, ScalarType.INT32, selection)
                    self.helper.apply_selection(batch, selector)
                    selected = [row for row, keep in zip(inputs, selection) if keep]
                count_oracle = Counter(row[:2] for row in selected)
                distinct_oracle = {key: len({row[2] for row in selected
                    if row[:2] == key and row[2] is not None}) for key in count_oracle}
                for nulls in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    keys = (Key * MAX_KEYS)()
                    keys[0], keys[1] = Key(first, 1, nulls[0]), Key(second, 6, nulls[1])
                    for distinct, oracle in ((False, count_oracle), (True, distinct_oracle)):
                        for descending in (0, 1):
                            def rank(item):
                                key, count = item
                                return ((-count if descending else count), *(
                                    ((0 if nulls[k] else 1), 0) if cell is None
                                    else ((1 if nulls[k] else 0), cell)
                                    for k, cell in enumerate(key)))

                            expected = sorted(oracle.items(), key=rank)
                            for limit, offset in ((20, 0), (2, 1), (0, 0), (3, 99)):
                                with self.subTest(selection=selection, nulls=nulls,
                                                  distinct=distinct, descending=descending,
                                                  limit=limit, offset=offset):
                                    spec = Spec(2, keys, descending, limit, offset)
                                    rows, domains = (Row * 20)(), (Domain * MAX_KEYS)()
                                    written = ctypes.c_int64(-1)
                                    error = ctypes.create_string_buffer(ERROR_CAPACITY)
                                    args = [batch, ctypes.byref(spec)]
                                    if distinct:
                                        descriptor = Key(value, 2, 0)
                                        args.append(ctypes.byref(descriptor))
                                    args.extend([rows, 20, domains, MAX_KEYS,
                                                 ctypes.byref(written), error, len(error)])
                                    export = function if distinct else self.library.tqex_multi_key_count_once_export_ordered
                                    self.assertEqual(export(*args), 0, error.value.decode())
                                    actual = [(tuple(rows[i].key_values[k] if rows[i].key_validity[k]
                                              else None for k in range(2)), rows[i].count)
                                              for i in range(written.value)]
                                    self.assertEqual(actual, expected[offset:offset + limit])
                                    self.assertEqual(domains[1].id, 8400)
                self.assertIsNotNone(keepalive)
            finally:
                self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_matches_cpu(self):
        self.assertEqual(self._run(0), self._run(-1))

    def _run_numeric_ranks(self, device):
        lib = self.library
        create = lib.tqex_numeric_order_rank_create
        create.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
                           ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
        create.restype = ctypes.c_int32
        destroy = lib.tqex_numeric_order_rank_destroy
        destroy.argtypes = [ctypes.c_void_p]
        destroy.restype = None
        ranked = lib.tqex_multi_key_count_once_export_ordered_with_numeric_ranks
        ranked.argtypes = [ctypes.c_void_p, ctypes.POINTER(Spec),
                          ctypes.POINTER(ctypes.c_void_p), ctypes.c_int64,
                          ctypes.POINTER(Row), ctypes.c_int64, ctypes.POINTER(Domain),
                          ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
                          ctypes.c_char_p, ctypes.c_size_t]
        ranked.restype = ctypes.c_int32
        inputs = [(None, 0, None, 0), (-(2**63), -(2**31), None, 1),
                  (2**63 - 1, 2**31 - 1, None, None), (-7, None, None, 0),
                  (0, -1, None, 1), (0, 1, None, 0)] * 2
        batch = self.helper.create_batch(len(inputs), device)
        handles = []
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        try:
            slots = [self.helper.add_column(batch, kind,
                    [row[index] if row[index] is not None else
                     (-(2**31) if kind == ScalarType.INT32 else -(2**63)) for row in inputs],
                [row[index] is not None for row in inputs])
                for index, kind in enumerate((ScalarType.INT64, ScalarType.INT32, ScalarType.INT64))]
            string_slot = self.helper.add_string_column(batch,
                [b"a" if row[3] else b"" for row in inputs],
                [row[3] is not None for row in inputs])
            keepalive = self.helper.attach_dictionary_domain(batch, string_slot,
                [row[3] or 0 for row in inputs], 8700, 2)
            # A byte-identical but separately owned column must reject the handle.
            clone_slot = self.helper.add_column(batch, ScalarType.INT64,
                [row[0] or 0 for row in inputs], [row[0] is not None for row in inputs])
            mask = [int(i % 3 != 0) for i in range(len(inputs))]
            selector = self.helper.add_column(batch, ScalarType.INT32, mask)
            empty_selector = self.helper.add_column(batch, ScalarType.INT32, [0] * len(inputs))
            self.helper.apply_selection(batch, selector)
            for slot in slots:
                handle = ctypes.c_void_p()
                self.assertEqual(create(batch, slot, 4 * len(inputs),
                    65536 + 128 * len(inputs), ctypes.byref(handle), error, len(error)),
                    0, error.value.decode())
                handles.append(handle)
            ranks = (ctypes.c_void_p * 4)(*handles, None)
            for select_slot, selected in ((selector, [row for row, keep in zip(inputs, mask) if keep]),
                                          (None, inputs), (empty_selector, [])):
                self.assertEqual(lib.tqex_batch_reset_selection(batch, error, len(error)), 0)
                if select_slot is not None:
                    self.helper.apply_selection(batch, select_slot)
                for nulls_first in (0, 1):
                    keys = (Key * MAX_KEYS)()
                    for index, (slot, kind) in enumerate(zip(slots + [string_slot], (2, 1, 2, 6))):
                        keys[index] = Key(slot, kind, nulls_first if index % 2 else 1 - nulls_first)
                    for descending in (0, 1):
                        for limit, offset in ((20, 0), (2, 1), (0, 0), (3, 99)):
                            spec = Spec(4, keys, descending, limit, offset)
                            def rank(item):
                                key, count = item
                                return ((-count if descending else count), *(
                                    ((0 if keys[k].nulls_first else 1), 0) if value is None
                                    else ((1 if keys[k].nulls_first else 0), value)
                                    for k, value in enumerate(key)))

                            expected = sorted(Counter(selected).items(), key=rank)[offset:offset + limit]
                            for sidecars in (None, ranks, (ctypes.c_void_p * 4)(),
                                             (ctypes.c_void_p * 4)(handles[0], None, None, None)):
                                rows, domains = (Row * 20)(), (Domain * MAX_KEYS)()
                                written = ctypes.c_int64(-1)
                                args = [batch, ctypes.byref(spec)]
                                if sidecars is not None:
                                    args.extend([sidecars, 4])
                                args.extend([rows, 20, domains, MAX_KEYS,
                                             ctypes.byref(written), error, len(error)])
                                export = lib.tqex_multi_key_count_once_export_ordered if sidecars is None else ranked
                                self.assertEqual(export(*args), 0, error.value.decode())
                                actual = [(tuple(rows[i].key_values[k] if rows[i].key_validity[k]
                                    else None for k in range(4)), rows[i].count)
                                    for i in range(written.value)]
                                self.assertEqual(actual, expected)
                                self.assertTrue(all(rows[i].key_values[k] == 0
                                    for i in range(written.value) for k in range(4)
                                    if not rows[i].key_validity[k]))
                                self.assertEqual([(domains[k].id, domains[k].cardinality, domains[k].semantics)
                                                  for k in range(3)], [(0, 0, 0)] * 3)
            # Invalid arrays and mismatched sources fail even for an empty selection.
            for bad_ranks, count, bad_slot, reason in (
                (None, 4, slots[0], b"NUMERIC_RANK_ARRAY_INVALID"),
                (ranks, 3, slots[0], b"NUMERIC_RANK_ARRAY_INVALID"),
                (ranks, 4, clone_slot, b"NUMERIC_RANK_SOURCE_MISMATCH"),
            ):
                spec.keys[0].slot = bad_slot
                written.value = -1
                self.assertNotEqual(ranked(batch, ctypes.byref(spec), bad_ranks, count,
                    rows, 20, domains, MAX_KEYS, ctypes.byref(written), error, len(error)), 0)
                self.assertEqual(written.value, 0)
                self.assertIn(reason, error.value)
            spec.keys[0] = Key(string_slot, 6, 0)
            self.assertNotEqual(ranked(batch, ctypes.byref(spec), ranks, 4,
                rows, 20, domains, MAX_KEYS, ctypes.byref(written), error, len(error)), 0)
            self.assertIn(b"NUMERIC_RANK_UNSUPPORTED_TYPE", error.value)
            self.assertIsNotNone(keepalive)
        finally:
            for handle in handles:
                destroy(handle)
            lib.tqex_batch_destroy(batch)

    def test_cpu_full_packed_equal_counts_select_original_window_keys(self):
        distinct = self.library.tqex_multi_key_count_distinct_once_export_ordered
        distinct.argtypes = [ctypes.c_void_p, ctypes.POINTER(Spec), ctypes.POINTER(Key),
                             ctypes.POINTER(Row), ctypes.c_int64, ctypes.POINTER(Domain),
                             ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
                             ctypes.c_char_p, ctypes.c_size_t]
        distinct.restype = ctypes.c_int32
        # Input positions, group ordinals and selected-window positions differ.
        keys_input = [(2, 1), (None, 0), (-1, None), (0, 0)] * 2
        batch = self.helper.create_batch(len(keys_input), -1)
        try:
            first = self.helper.add_column(batch, ScalarType.INT32,
                [row[0] or 0 for row in keys_input], [row[0] is not None for row in keys_input])
            second = self.helper.add_string_column(batch,
                [b"z" if row[1] else b"" for row in keys_input],
                [row[1] is not None for row in keys_input])
            keepalive = self.helper.attach_dictionary_domain(batch, second,
                [row[1] or 0 for row in keys_input], 8900, 2)
            value = self.helper.add_column(batch, ScalarType.INT64, [2**63 - 1] * len(keys_input))
            descriptor = Key(value, 2, 0)
            for nulls_first in (0, 1):
                keys = (Key * MAX_KEYS)()
                keys[0], keys[1] = Key(first, 1, nulls_first), Key(second, 6, 1 - nulls_first)
                expected_keys = sorted(set(keys_input), key=lambda row: tuple(
                    ((0 if keys[k].nulls_first else 1), 0) if cell is None
                    else ((1 if keys[k].nulls_first else 0), cell)
                    for k, cell in enumerate(row)))
                for descending in (0, 1):
                    for limit, offset in ((1, 2), (3, 1), (0, 0), (2, 99)):
                        for use_distinct in (False, True):
                            spec = Spec(2, keys, descending, limit, offset)
                            rows, domains = (Row * 4)(), (Domain * MAX_KEYS)()
                            written = ctypes.c_int64(-1)
                            error = ctypes.create_string_buffer(ERROR_CAPACITY)
                            args = [batch, ctypes.byref(spec)]
                            if use_distinct:
                                args.append(ctypes.byref(descriptor))
                            args.extend([rows, 4, domains, MAX_KEYS,
                                         ctypes.byref(written), error, len(error)])
                            export = distinct if use_distinct else self.library.tqex_multi_key_count_once_export_ordered
                            self.assertEqual(export(*args), 0, error.value.decode())
                            actual = [(tuple(rows[i].key_values[k] if rows[i].key_validity[k]
                                       else None for k in range(2)), rows[i].count)
                                      for i in range(written.value)]
                            self.assertEqual(actual, [(key, 1 if use_distinct else 2)
                                for key in expected_keys[offset:offset + limit]])
            self.assertIsNotNone(keepalive)
        finally:
            self.library.tqex_batch_destroy(batch)

    def _run_dynamic_int64_ranges(self, device):
        lo, hi = -(1 << 63), (1 << 63) - 1
        for first in ([0, 59, None, 0, 59, None],
                      [lo, lo + 2, None, lo, lo + 2, None],
                      [hi - 2, hi, None, hi - 2, hi, None],
                      [lo, hi, None, lo, hi, None], [None] * 6, []):
            n = len(first)
            inputs = [(value, hi - 4 + i % 2, i % 2) for i, value in enumerate(first)]
            for filtered in (False, True):
                batch = self.helper.create_batch(n, device)
                try:
                    keys = (Key * MAX_KEYS)()
                    for column in range(2):
                        values = [row[column] for row in inputs]
                        slot = self.helper.add_column(batch, ScalarType.INT64,
                            [value if value is not None else (lo if i % 2 else hi)
                             for i, value in enumerate(values)],
                            [value is not None for value in values])
                        keys[column] = Key(slot, 2, column % 2)
                    slot = self.helper.add_string_column(batch, [b"a" if row[2] == 0 else b"b" for row in inputs])
                    keepalive = self.helper.attach_dictionary_domain(batch, slot,
                        [row[2] for row in inputs], 8811, 2)
                    keys[2] = Key(slot, 6, 0)
                    mask = [int(not filtered or i not in (1, 4)) for i in range(n)]
                    if filtered:
                        selector = self.helper.add_column(batch, ScalarType.INT32, mask)
                        self.helper.apply_selection(batch, selector)
                    counts = Counter(row for row, selected in zip(inputs, mask) if selected)
                    for descending in (0, 1):
                        spec = Spec(3, keys, descending, 10, 1)
                        rows, domains, written = (Row * 10)(), (Domain * MAX_KEYS)(), ctypes.c_int64(-1)
                        error = ctypes.create_string_buffer(ERROR_CAPACITY)
                        self.assertEqual(self.library.tqex_multi_key_count_once_export_ordered(
                            batch, ctypes.byref(spec), rows, 10, domains, MAX_KEYS,
                            ctypes.byref(written), error, len(error)), 0, error.value.decode())
                        def ordering(item):
                            row, count = item
                            return (-count if descending else count, *[
                                ((0 if key % 2 else 1), 0) if value is None else
                                ((1 if key % 2 else 0), value) for key, value in enumerate(row)])
                        expected = sorted(counts.items(), key=ordering)[1:11]
                        actual = [(tuple(row.key_values[i] if row.key_validity[i] else None
                                         for i in range(3)), row.count) for row in rows[:written.value]]
                        self.assertEqual(actual, expected)
                    self.assertIsNotNone(keepalive)
                finally:
                    self.library.tqex_batch_destroy(batch)

    def test_cpu_dynamic_int64_ranges_preserve_extremes_nulls_and_filters(self):
        self._run_dynamic_int64_ranges(-1)

    def test_cuda_dynamic_int64_ranges_preserve_extremes_nulls_and_filters(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self._run_dynamic_int64_ranges(0)

    def test_cpu_numeric_ranks_preserve_original_values_and_selection(self):
        self._run_numeric_ranks(-1)

    def _run_unordered_bounded(self, device):
        lib = self.library
        export = lib.tqex_multi_key_count_once_export_unordered_bounded
        export.argtypes = [ctypes.c_void_p, ctypes.POINTER(Spec),
                           ctypes.POINTER(ctypes.c_void_p), ctypes.c_int64,
                           ctypes.POINTER(Row), ctypes.c_int64, ctypes.POINTER(Domain),
                           ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
                           ctypes.c_char_p, ctypes.c_size_t]
        export.restype = ctypes.c_int32
        create = lib.tqex_numeric_order_rank_create
        create.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
                           ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
        create.restype = ctypes.c_int32
        lib.tqex_numeric_order_rank_destroy.argtypes = [ctypes.c_void_p]
        lib.tqex_numeric_order_rank_destroy.restype = None
        cases = [
            ([(None if i % 41 == 0 else i % 37 - 18, None if i % 43 == 0 else i % 3)
              for i in range(6000)], False, False),
            ([(i // 100, 0) for i in range(5000)], False, False),
            ([(None, None)] * 200, False, False),
            ([(0, 0)] * 4096 + [(i, 1) for i in range(1, 905)], False, True),
            ([(value, i % 3) for i, value in enumerate([-(2**63), 2**63 - 1, None, -7] * 80)], True, False),
            ([], False, False),
        ]
        for inputs, use_rank, prefix_miss in cases:
            batch = self.helper.create_batch(len(inputs), device)
            handle = ctypes.c_void_p()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            try:
                first = self.helper.add_column(batch, ScalarType.INT64 if use_rank else ScalarType.INT32,
                    [row[0] if row[0] is not None else (-(2**63) if use_rank else -(2**31))
                     for row in inputs], [row[0] is not None for row in inputs])
                second = self.helper.add_string_column(batch,
                    [[b"", b"a", b"z"][row[1] or 0] for row in inputs],
                    [row[1] is not None for row in inputs])
                keepalive = self.helper.attach_dictionary_domain(batch, second,
                    [row[1] or 0 for row in inputs], 9100, 3)
                ranks = None
                if use_rank:
                    self.assertEqual(create(batch, first, 4 * len(inputs), 65536 + 128 * len(inputs),
                        ctypes.byref(handle), error, len(error)), 0, error.value.decode())
                    ranks = (ctypes.c_void_p * 2)(handle, None)
                keys = (Key * MAX_KEYS)()
                keys[0], keys[1] = Key(first, 2 if use_rank else 1, 1), Key(second, 6, 0)
                oracle = Counter(inputs)

                def call(spec, sidecars=ranks, rank_count=None):
                    rows = (Row * 64)()
                    ctypes.memset(rows, 0x5A, ctypes.sizeof(rows))
                    before = bytes(rows)
                    domains, written = (Domain * MAX_KEYS)(), ctypes.c_int64(-1)
                    count = (2 if sidecars is not None else 0) if rank_count is None else rank_count
                    status = export(batch, ctypes.byref(spec), sidecars, count,
                        rows, 64, domains, MAX_KEYS, ctypes.byref(written), error, len(error))
                    if status:
                        self.assertEqual(written.value, 0)
                        self.assertEqual(bytes(rows), before)
                    else:
                        actual = [(tuple(rows[i].key_values[k] if rows[i].key_validity[k]
                                   else None for k in range(2)), rows[i].count)
                                  for i in range(written.value)]
                        self.assertEqual(len(actual), min(spec.limit, max(0, len(oracle) - spec.offset)))
                        self.assertEqual(len({key for key, _ in actual}), len(actual))
                        self.assertTrue(all(oracle[key] == count for key, count in actual))
                        self.assertTrue(all(rows[i].key_values[k] == 0
                            for i in range(written.value) for k in range(2)
                            if not rows[i].key_validity[k]))
                        self.assertEqual((domains[0].id, domains[0].cardinality, domains[0].semantics), (0, 0, 0))
                        self.assertEqual((domains[1].id, domains[1].cardinality, domains[1].semantics), (9100, 3, 2))
                    return status

                for descending in (0, 1):
                    for limit, offset in ((10, 0), (5, 3), (0, 3)):
                        status = call(Spec(2, keys, descending, limit, offset))
                        self.assertEqual(status, 2 if prefix_miss and limit else 0, error.value.decode())
                self.assertEqual(call(Spec(2, keys, 1, 65, 0)), 2)
                self.assertIn(b"UNORDERED_COUNT_WINDOW_TOO_LARGE", error.value)
                self.assertEqual(call(Spec(2, keys, 1, 10, 0), rank_count=1), 1)
                self.assertIn(b"NUMERIC_RANK_ARRAY_INVALID", error.value)
                invalid = Spec(2, keys, 1, 0, 0)
                invalid.keys[0].slot = 999
                self.assertEqual(call(invalid), 1)
                if use_rank:
                    self.assertEqual(call(Spec(2, keys, 1, 10, 0), None), 2)
                    self.assertIn(b"UNORDERED_COUNT_KEY_NOT_FULLY_PACKABLE", error.value)
                if inputs:
                    selector = self.helper.add_column(batch, ScalarType.INT32, [1] * len(inputs))
                    self.helper.apply_selection(batch, selector)
                    self.assertEqual(call(Spec(2, keys, 1, 10, 0)), 2)
                    self.assertIn(b"UNORDERED_COUNT_SELECTION_NOT_PRISTINE", error.value)
                self.assertIsNotNone(keepalive)
            finally:
                lib.tqex_numeric_order_rank_destroy(handle)
                lib.tqex_batch_destroy(batch)

    def test_cpu_unordered_bounded_full_counts_or_admission_miss(self):
        self._run_unordered_bounded(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_unordered_bounded_full_counts_or_admission_miss(self):
        self._run_unordered_bounded(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_numeric_ranks_preserve_original_values_and_selection(self):
        self._run_numeric_ranks(0)

    def test_source_is_tensorized_and_one_selected_transfer(self):
        source = SOURCE.read_text(encoding="utf-8")
        header = HEADER.read_text(encoding="utf-8")
        self.assertNotIn("for (int64_t row", source)
        self.assertNotIn("while (", source)
        count_export = source.split("static int32_t ExportCounts", 1)[1].split(
            'extern "C" int32_t tqex_multi_key_count_once_export_ordered', 1)[0]
        self.assertEqual(count_export.count(".to(at::kCPU)"), 1)
        window_export = source.split('extern "C" int32_t tqex_grouped_window_export', 1)[1]
        self.assertEqual(window_export.count(".to(at::kCPU)"), 1)
        self.assertIn("StableLexOrder", source)
        self.assertIn("at::topk", source)
        self.assertIn("at::stack(columns, 1).contiguous()", source)
        self.assertIn("sizeof(tqex_multi_key_count_once_row)", source)
        self.assertIn("TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS 8u", header)
        self.assertIn("SPDX-License-Identifier: Apache-2.0", source)


def test_cpu_trace_is_opt_in_and_reports_packed_metadata(monkeypatch, capfd):
    MultiKeyCountOnceTests.setUpClass()
    lib = MultiKeyCountOnceTests.library
    helper = MultiKeyCountOnceTests.helper
    batch = helper.create_batch(3, -1)
    try:
        first = helper.add_column(batch, ScalarType.INT32, [2, 2, 1])
        second = helper.add_string_column(batch, [b"a", b"a", b"b"])
        keepalive = helper.attach_dictionary_domain(batch, second, [0, 0, 1], 9900, 2)
        keys = (Key * MAX_KEYS)()
        keys[0], keys[1] = Key(first, 1, 0), Key(second, 6, 1)
        spec = Spec(2, keys, 1, 1, 1)
        rows, domains = (Row * 1)(), (Domain * MAX_KEYS)()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)

        def execute():
            assert lib.tqex_multi_key_count_once_export_ordered(batch, ctypes.byref(spec),
                rows, 1, domains, MAX_KEYS, ctypes.byref(written), error, len(error)) == 0, error.value
            assert written.value == 1
            assert tuple(rows[0].key_values[:2]) == (1, 1)
            assert rows[0].count == 1

        monkeypatch.delenv("TQEX_MULTI_KEY_TRACE", raising=False)
        capfd.readouterr()
        execute()
        assert "tqex_multi_key_trace" not in capfd.readouterr().err
        monkeypatch.setenv("TQEX_MULTI_KEY_TRACE", "1")
        execute()
        records = [json.loads(line) for line in capfd.readouterr().err.splitlines()
                   if line.startswith('{"tqex_multi_key_trace":')]
        assert len(records) == 1
        trace = records[0]
        assert trace["api"] == "ordered" and trace["status"] == 0
        assert trace["input_rows"] == trace["selected_rows"] == 3
        assert trace["group_count"] == 2 and trace["output_rows"] == 1
        assert trace["offset"] == 1 and trace["full_packed"]
        assert trace["deferred_values"] and trace["unpacked_keys"] == 0
        assert trace["segment_products"] == [((1 << 32) + 1) * 3]
        assert [key["radix"] for key in trace["keys"]] == [(1 << 32) + 1, 3]
        assert trace["keys"][1]["dictionary_id"] == 9900
        assert all(not key["numeric_rank"] and not key["code_domain"] for key in trace["keys"])
        MultiKeyCountOnceTests("runTest")._run(-1)
        fallback = [json.loads(line) for line in capfd.readouterr().err.splitlines()
                    if line.startswith('{"tqex_multi_key_trace":')]
        assert len(fallback) == 1
        assert fallback[0]["full_packed"]
        assert fallback[0]["unpacked_keys"] == 0
        assert fallback[0]["segment_products"] == [((1 << 32) + 1) * 2 * 5]
        assert fallback[0]["keys"][1]["range_source"] == "dynamic_int64"
        assert fallback[0]["keys"][1]["range_min"] == 10
        assert fallback[0]["keys"][1]["range_max"] == 10
        assert fallback[0]["keys"][1]["radix"] == 2
        assert fallback[0]["selected_rows"] == 8 and fallback[0]["group_count"] == 4
        MultiKeyCountOnceTests("runTest")._run_dynamic_int64_ranges(-1)
        ranges = [json.loads(line) for line in capfd.readouterr().err.splitlines()
                  if line.startswith('{"tqex_multi_key_trace":')]
        assert any(not record["full_packed"] and record["keys"][0]["range_source"] == "dynamic_rejected"
                   and record["keys"][0]["range_min"] == -(1 << 63)
                   and record["keys"][0]["range_max"] == (1 << 63) - 1 for record in ranges)
        assert any(record["full_packed"] and record["keys"][0]["range_source"] == "dynamic_int64"
                   and record["keys"][0]["range_min"] == (1 << 63) - 3
                   and record["keys"][0]["radix"] == 4 for record in ranges)
        assert any(record["full_packed"] and record["keys"][0]["range_min"] >
                   record["keys"][0]["range_max"] and record["keys"][0]["radix"] == 1
                   for record in ranges)
        assert keepalive is not None
    finally:
        lib.tqex_batch_destroy(batch)


def test_trace_implementation_does_not_read_device_contents():
    source = SOURCE.read_text(encoding="utf-8")
    trace = source.split("struct MultiKeyTrace {", 1)[1].split("static_assert", 1)[0]
    for forbidden in (".item", "at::", "synchronize", "data_ptr", "cudaMemcpy"):
        assert forbidden not in trace


if __name__ == "__main__":
    unittest.main()
