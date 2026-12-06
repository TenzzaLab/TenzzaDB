import ctypes as C
import os
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


U = C.c_uint32
P = C.c_void_p


class Packet(C.Structure):
    _fields_ = [(k, P) for k in ('bytes', 'ends', 'codes', 'ids')] + [
        (k, U) for k in ('nbytes', 'entries', 'rows')]


class Winner(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ('token', 'count', 'first')]


Emit = C.CFUNCTYPE(C.c_int, P, U, C.POINTER(Winner), P, U)


class API(C.Structure):
    _fields_ = [
        ('create', C.CFUNCTYPE(C.c_int, U, U, C.c_uint64, C.POINTER(P), C.c_char_p)),
        ('push', C.CFUNCTYPE(C.c_int, P, U, C.POINTER(Packet), C.c_char_p)),
        ('finish', C.CFUNCTYPE(C.c_int, P, U, Emit, P, C.c_char_p)),
        ('destroy', C.CFUNCTYPE(None, P)),
    ]


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm device required')
class TestCompactCount(unittest.TestCase):
    def test_conditional_packet_validation(self):
        default = Path(__file__).resolve().parents[2] / 'native/build/libtqex_libtorch.so'
        lib = C.CDLL(os.environ.get('TQEX_LIBTORCH_LIBRARY', str(default)))
        if not hasattr(lib, 'tqex_rocm_compact_case_count_v1'):
            self.skipTest('conditional count API not built')
        getter = lib.tqex_rocm_compact_case_count_v1
        getter.restype = C.POINTER(API)
        api, msg, session = getter().contents, C.create_string_buffer(256), P()
        self.assertEqual(api.create(4, 1, 64 << 20, C.byref(session), msg), 0)
        raw = (C.c_uint8 * 27)()
        ends, codes, pos = (U * 2)(0, 27), (U * 1)(0), (C.c_int64 * 1)(0)
        packet = Packet(*(C.addressof(x) for x in (raw, ends, codes, pos)), 27, 1, 1)
        try:
            for count, code, error in ((0, 0, b'extent'), (3, 0, b'extent'), (2, 1, b'code')):
                raw[4], codes[0] = count, code
                self.assertEqual(api.push(session, 0, C.byref(packet), msg), -1)
                self.assertIn(error, msg.value)
        finally:
            api.destroy(session)

    def test_concurrent_collision_groups_and_budget(self):
        self._check_collision_groups('v1', 10000, 64 << 20)

    def test_filtered_text_word_hash(self):
        self._check_collision_groups('v1', 10000, 64 << 20,
                                     symbol='tqex_rocm_compact_text_count_v1')

    def test_owned_collision_groups_and_budget(self):
        self._check_collision_groups('v2', (1 << 24) + 1, 2 << 30)

    def test_concurrent_distinct_packets_with_oversized_staging(self):
        default = Path(__file__).resolve().parents[2] / 'native/build/libtqex_libtorch.so'
        lib = C.CDLL(os.environ.get('TQEX_LIBTORCH_LIBRARY', str(default)))
        if not hasattr(lib, 'tqex_rocm_compact_distinct_v1'):
            self.skipTest('ROCm compact distinct API not built')
        getter = lib.tqex_rocm_compact_distinct_v1
        getter.restype = C.POINTER(API)
        api, session, msg = getter().contents, P(), C.create_string_buffer(256)
        self.assertEqual(api.create(131072, 2, 128 << 20, C.byref(session), msg), 0, msg.value)
        group = b'a\0b'
        large_group = b'z' * 1024

        def push(worker, rows, first):
            entries = [struct.pack('=Bq', value is not None, value or 0) + key
                       for key, value in rows]
            offsets = [0]
            for entry in entries:
                offsets.append(offsets[-1] + len(entry))
            n = len(rows)
            raw = C.create_string_buffer(b''.join(entries))
            ends, codes, pos = (U * (n + 1))(*offsets), (U * n)(*range(n)), (C.c_int64 * n)(*range(first, first + n))
            packet = Packet(*(C.addressof(x) for x in (raw, ends, codes, pos)), offsets[-1], n, n)
            error = C.create_string_buffer(256)
            self.assertEqual(api.push(session, worker, C.byref(packet), error), 0, error.value)

        def producer(worker):
            first = worker * 10000
            push(worker, [(group, -1), (b'', None)], first)
            if worker == 0:
                push(worker, [(large_group, i % 128) for i in range(2200)], first + 2)
            push(worker, [(group, -1), (group, worker), (b'', None)], first + 5000)

        result = []

        @Emit
        def capture(_, index, winner, ptr, length):
            result.append((C.string_at(ptr, length), winner.contents.count, winner.contents.first))
            return 0

        try:
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(producer, range(2)))
            self.assertEqual(api.finish(session, 10, capture, None, msg), 0, msg.value)
            self.assertEqual(result, [(large_group, 128, 2), (group, 3, 0), (b'', 0, 1)])
        finally:
            api.destroy(session)

    def test_wide_owned_collision_groups_and_budget(self):
        if torch.cuda.mem_get_info()[0] < (8 << 30):
            self.skipTest('wide owned-key tier requires 8 GiB free')
        self._check_collision_groups('v2', 1 << 26, 8 << 30)

    def _check_collision_groups(self, version, bound, budget, symbol=None):
        default = Path(__file__).resolve().parents[2] / 'native/build/libtqex_libtorch.so'
        lib = C.CDLL(os.environ.get('TQEX_LIBTORCH_LIBRARY', str(default)))
        if not hasattr(lib, 'tqex_rocm_compact_count_v1'):
            self.skipTest('ROCm string kernels not built')
        symbol = symbol or 'tqex_rocm_compact_count_' + version
        if not hasattr(lib, symbol):
            self.skipTest(f'{symbol} not built')
        getter = getattr(lib, symbol)
        getter.restype = C.POINTER(API)
        api = getter().contents
        msg = C.create_string_buffer(256)
        session = P()
        self.assertEqual(api.create(10000, 2, 1, C.byref(session), msg), 1)
        self.assertFalse(session.value)
        if version == 'v1':
            self.assertEqual(api.create((1 << 24) + 1, 2, budget, C.byref(session), msg), -1)
            self.assertFalse(session.value)
        self.assertEqual(api.create(bound, 2, budget, C.byref(session), msg), 0)
        # The first two keys collide under 32-bit FNV-1a before its final mixing.
        keys = [bytes.fromhex('deaffa35ed36fcb0'), bytes.fromhex('ffab4d08e6e495fb'),
                b'', b'left\0side', None]
        first = 1 << 35

        def producer(worker):
            for batch in range(8):
                raw = C.create_string_buffer(b''.join(keys[:-1]))
                ends = (U * 5)(0, 8, 16, 16, 25)
                codes = (U * 500)(*([0, 1, 2, 3, 0xffffffff] * 100))
                start = first + (2 * batch + worker) * 500
                pos = (C.c_int64 * 500)(*range(start, start + 500))
                packet = Packet(*(C.addressof(x) for x in (raw, ends, codes, pos)), 25, 4, 500)
                error = C.create_string_buffer(256)
                self.assertEqual(api.push(session, worker, C.byref(packet), error), 0, error.value)

        result = []

        @Emit
        def capture(_, index, winner, ptr, length):
            value = None if length == 0xffffffff else C.string_at(ptr, length)
            result.append((value, winner.contents.count, winner.contents.first))
            return 0

        try:
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(producer, range(2)))
            self.assertEqual(api.finish(session, 10, capture, None, msg), 0, msg.value)
            self.assertEqual(result, [(key, 1600, first+i) for i, key in enumerate(keys)])
        finally:
            api.destroy(session)
