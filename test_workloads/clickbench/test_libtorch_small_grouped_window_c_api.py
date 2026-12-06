import ctypes
import itertools
import unittest

from test_workloads.clickbench import test_libtorch_grouped_window_c_api as window
from test_workloads.clickbench.test_libtorch_multi_key_count_once_c_api import Key, Spec, Domain, ScalarType


class SmallGroupedWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        window.GroupedWindowTests.setUpClass()
        cls.library = window.GroupedWindowTests.library
        cls.helper = window.GroupedWindowTests.helper
        cls.create = cls.library.tqex_small_grouped_window_create
        cls.create.argtypes = [ctypes.POINTER(Spec), ctypes.POINTER(window.Aggregate),
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
        cls.create.restype = ctypes.c_int32
        cls.execute = cls.library.tqex_small_grouped_window_execute
        cls.execute.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(window.WindowRow),
            ctypes.c_int64, ctypes.POINTER(Domain), ctypes.c_int64, ctypes.POINTER(Domain),
            ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t]
        cls.execute.restype = ctypes.c_int32
        cls.library.tqex_small_grouped_window_destroy.argtypes = [ctypes.c_void_p]
        cls.library.tqex_small_grouped_window_graph_enabled.argtypes = [ctypes.c_void_p]
        cls.library.tqex_small_grouped_window_reserved_bytes.argtypes = [ctypes.c_void_p]
        cls.library.tqex_small_grouped_window_reserved_bytes.restype = ctypes.c_int64

    def test_version_requires_measured_graph_accounting(self):
        self.assertEqual(self.library.tqex_small_grouped_window_c_api_version(), 2)

    def test_graph_pool_budget_includes_allocator_granularity(self):
        error = ctypes.create_string_buffer(256)
        if not self.library.tqex_multi_key_count_once_backend_available(0, error, 256):
            self.skipTest("CUDA is not available")
        keys = (Key * 8)()
        keys[0] = Key(0, 1, 0)
        spec = Spec(1, keys, 1, 10, 0)
        aggregates = (window.Aggregate * 1)(window.Aggregate(1, Key(-1, 0, 0)))
        state = ctypes.c_void_p()
        try:
            result = self.create(ctypes.byref(spec), aggregates, 1, 0, 16, 0, 1,
                                 1200000, ctypes.byref(state), error, 256)
            self.assertEqual(result, 1, "a 2 MiB private pool must not fit a 1.2 MB budget")
            self.assertFalse(state)
            self.assertIn(b"workspace budget", error.value)
        finally:
            self.library.tqex_small_grouped_window_destroy(state)
        state = ctypes.c_void_p()
        try:
            self.assertEqual(self.create(ctypes.byref(spec), aggregates, 1, 0, 16, 0, 1,
                             64 << 20, ctypes.byref(state), error, 256), 0, error.value)
            self.assertGreater(self.library.tqex_small_grouped_window_reserved_bytes(state), 2 << 20)
        finally:
            self.library.tqex_small_grouped_window_destroy(state)

    def test_eager_and_graph_recompute_mutated_inputs_and_reject_capacity(self):
        configurations = itertools.product(
            [(-1, 0), (0, 0), (0, 1)], [1, 2], [0, 1], [0, 1], [0, 1, 8]
        )
        for (device, graph), key_count, descending, order, offset in configurations:
            error = ctypes.create_string_buffer(256)
            if device == 0 and not self.library.tqex_multi_key_count_once_backend_available(device, error, 256):
                continue
            with self.subTest(device=device, graph=graph, keys=key_count,
                              descending=descending, order=order, offset=offset):
                keys = (Key * 8)()
                keys[0] = Key(0, 1, 0)
                keys[1] = Key(1, 2, 1)
                spec = Spec(key_count, keys, descending, 10, offset)
                aggregates = (window.Aggregate * 4)(window.Aggregate(1, Key(-1,0,0)),
                    window.Aggregate(2, Key(1,2,0)), window.Aggregate(3, Key(2,6,0)),
                    window.Aggregate(4, Key(1,2,0)))
                state = ctypes.c_void_p()
                self.assertNotEqual(self.create(ctypes.byref(spec), aggregates, 4, order,
                    16, device, graph, 1, ctypes.byref(state), error, 256), 0)
                self.assertFalse(state)
                self.assertEqual(self.create(ctypes.byref(spec), aggregates, 4, order,
                    16, device, graph, 64 << 20, ctypes.byref(state), error, 256), 0, error.value)
                self.assertEqual(self.library.tqex_small_grouped_window_graph_enabled(state), graph)
                self.assertGreater(self.library.tqex_small_grouped_window_reserved_bytes(state), 0)
                try:
                    for groups, values, selected in [
                        ([1,1,2,None], [7,7,None,-2**63], [1,1,1,1]),
                        ([3,3,3], [2,9,2], [1,1,1]),
                        ([3,3], [2,9], [0,0]),
                        ([1] * 17, [1] * 17, [1] * 17),
                        ([1,1,2,None], [7,7,None,-2**63], [1,1,1,1]),
                    ]:
                        batch = self.helper.create_batch(len(groups), device)
                        try:
                            self.helper.add_column(batch, ScalarType.INT32,
                                [g or 0 for g in groups], [g is not None for g in groups])
                            self.helper.add_column(batch, ScalarType.INT64,
                                [v or 0 for v in values], [v is not None for v in values])
                            slot = self.helper.add_string_column(batch, [b'a'] * len(groups),
                                                                 [v is not None for v in values])
                            _owner = self.helper.attach_dictionary_domain(batch, slot,
                                [1 if v is not None else 0 for v in values], 7901, 2)
                            selector = self.helper.add_column(batch, ScalarType.INT32, selected)
                            self.helper.apply_selection(batch, selector)
                            rows, domains, aggregate_domains = (window.WindowRow * 10)(), (Domain * 8)(), (Domain * 8)()
                            written = ctypes.c_int64(-1)
                            result = self.execute(state, batch, rows, 10, domains, 8,
                                aggregate_domains, 8, ctypes.byref(written), error, 256)
                            if sum(selected) > 16:
                                self.assertEqual(result, 2)
                                self.assertEqual(written.value, 0)
                                continue
                            self.assertEqual(result, 0, error.value)
                            expected_rows = (window.WindowRow * 10)()
                            expected_domains = (Domain * 8)()
                            expected_aggregate_domains = (Domain * 8)()
                            expected_count = ctypes.c_int64(-1)
                            self.assertEqual(window.GroupedWindowTests.export(batch, ctypes.byref(spec),
                                aggregates, 4, order, expected_rows, 10, expected_domains, 8,
                                expected_aggregate_domains, 8,
                                ctypes.byref(expected_count), error, 256), 0, error.value)
                            self.assertEqual(written.value, expected_count.value)
                            self.assertEqual(bytes(domains), bytes(expected_domains))
                            self.assertEqual(bytes(aggregate_domains), bytes(expected_aggregate_domains))
                            self.assertEqual(bytes(rows)[:written.value * ctypes.sizeof(window.WindowRow)],
                                             bytes(expected_rows)[:written.value * ctypes.sizeof(window.WindowRow)])
                        finally:
                            self.library.tqex_batch_destroy(batch)
                finally:
                    self.library.tqex_small_grouped_window_destroy(state)
