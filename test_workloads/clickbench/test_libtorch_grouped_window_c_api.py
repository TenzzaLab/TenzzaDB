import ctypes
import unittest

from test_workloads.clickbench.test_libtorch_multi_key_count_once_c_api import (
    Key, Spec, Domain, MAX_KEYS, ERROR_CAPACITY, ScalarType,
)
from test_workloads.clickbench import test_libtorch_multi_key_count_once_c_api as count_once


class Aggregate(ctypes.Structure):
    _fields_ = [('kind', ctypes.c_int32), ('value', Key)]


class WindowRow(ctypes.Structure):
    _fields_ = [('keys', ctypes.c_int64 * 8), ('key_validity', ctypes.c_int64 * 8),
                ('values', ctypes.c_int64 * 8), ('validity', ctypes.c_int64 * 8)]


class GroupedWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        count_once.MultiKeyCountOnceTests.setUpClass()
        cls.helper = count_once.MultiKeyCountOnceTests.helper
        cls.library = count_once.MultiKeyCountOnceTests.library
        cls.export = cls.library.tqex_grouped_window_export
        cls.export.argtypes = [ctypes.c_void_p, ctypes.POINTER(Spec), ctypes.POINTER(Aggregate),
            ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(WindowRow), ctypes.c_int64,
            ctypes.POINTER(Domain), ctypes.c_int64, ctypes.POINTER(Domain), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t]
        cls.export.restype = ctypes.c_int32

    def test_shared_counts_distinct_and_minmax_keep_null_groups(self):
        for device in (-1, 0):
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            if device == 0 and not self.library.tqex_multi_key_count_once_backend_available(
                    device, error, len(error)):
                continue
            with self.subTest(device=device):
                batch = self.helper.create_batch(9, device)
                try:
                    group = self.helper.add_column(batch, ScalarType.INT32, [1,1,1,2,2,3,3,4,4])
                    validity = [1,1,0,0,0,1,1,1,1]
                    value = self.helper.add_column(batch, ScalarType.INT64,
                        [-2**63,-2**63,0,0,0,7,8,10,11], validity)
                    edge = self.helper.add_column(batch, ScalarType.INT64,
                        [2**63 - 1] * 9, validity)
                    strings = self.helper.add_string_column(batch,
                        [b'z',b'a',b'',b'',b'',b'c',b'b',b'd',b'd'], validity)
                    _keepalive = self.helper.attach_dictionary_domain(
                        batch, strings, [5,1,0,0,0,3,2,4,4], 7801, 6)
                    selector = self.helper.add_column(batch, ScalarType.INT32, [1,1,1,1,1,1,1,0,0])
                    self.helper.apply_selection(batch, selector)
                    keys = (Key * MAX_KEYS)()
                    keys[0] = Key(group, 1, 0)
                    spec = Spec(1, keys, 1, 10, 0)
                    aggregates = (Aggregate * 5)(Aggregate(1, Key(-1,0,0)),
                        Aggregate(2, Key(value,2,0)), Aggregate(3, Key(strings,6,0)),
                        Aggregate(4, Key(value,2,0)), Aggregate(3, Key(edge,2,0)))
                    rows = (WindowRow * 10)()
                    key_domains, domains = (Domain * 8)(), (Domain * 8)()
                    written = ctypes.c_int64(-1)

                    def run(order):
                        status = self.export(batch, ctypes.byref(spec), aggregates, 5, order,
                            rows, 10, key_domains, 8, domains, 8,
                            ctypes.byref(written), error, len(error))
                        self.assertEqual(status, 0, error.value.decode())
                        return [(rows[i].keys[0], tuple(rows[i].values[a] if rows[i].validity[a]
                                                       else None for a in range(5)))
                                for i in range(written.value)]

                    expected = [(1,(3,1,1,-2**63,2**63-1)),
                                (2,(2,0,None,None,None)), (3,(2,2,2,8,2**63-1))]
                    self.assertEqual(run(0), expected)
                    self.assertEqual(domains[2].id, 7801)
                    spec.descending, spec.limit, spec.offset = 0, 2, 1
                    self.assertEqual(run(1), [expected[0], expected[2]])
                    status = self.export(batch, ctypes.byref(spec), aggregates, 5, 2,
                        rows, 10, key_domains, 8, domains, 8, ctypes.byref(written), error, len(error))
                    self.assertNotEqual(status, 0)
                    self.assertEqual(written.value, 0)
                    empty = self.helper.add_column(batch, ScalarType.INT32, [0] * 9)
                    self.helper.apply_selection(batch, empty)
                    self.assertEqual(run(0), [])
                finally:
                    self.library.tqex_batch_destroy(batch)
