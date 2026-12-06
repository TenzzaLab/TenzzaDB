import ctypes as C
import os

import pytest


class Text(C.Structure):
    _fields_ = [('ends', C.c_void_p), ('data', C.c_void_p), ('valid', C.c_void_p), ('nbytes', C.c_uint32)]


class Group(C.Structure):
    _fields_ = [('first', C.c_uint32), ('minimum', C.c_uint32), ('count', C.c_uint32)]


def packet(rows):
    ends = [0]
    for value in rows:
        ends.append(ends[-1] + len(value))
    offsets = (C.c_int64 * len(ends))(*ends)
    data = C.create_string_buffer(b''.join(rows))
    return Text(C.addressof(offsets), C.addressof(data), None, ends[-1]), (offsets, data)


def test_fast_hip_probe_and_multitile_ties():
    path = os.getenv('TQEX_TEST_FAST_HIP_LIBRARY')
    if not path:
        pytest.skip('requires the optional pure HIP module')
    module = C.CDLL(path)
    err = C.create_string_buffer(256)
    probe = module.tqex_rocm_fast_device_available
    probe.argtypes = [C.c_int, C.c_char_p, C.c_size_t]
    assert probe(-1, err, len(err)) == 0 and err.value
    assert probe(0, err, len(err)) == 1
    n = 1301
    keys = [i.to_bytes(2, 'little') for i in range(n)]
    keys_packet, keys_storage = packet(keys + keys[::-1])
    values_packet, values_storage = packet([b'z'] * n + [b'a\0b'] * n)
    out = (Group * 1010)()
    written = C.c_uint32()
    run = module.tqex_rocm_small_text_min_count_v1
    run.argtypes = [Text, Text, C.c_uint32, C.c_uint32, C.POINTER(Group), C.POINTER(C.c_uint32), C.c_char_p]
    assert run(keys_packet, values_packet, 2*n, len(out), out, C.byref(written), err) == 0, err.value
    assert written.value == len(out)
    assert [(v.count, v.first, v.minimum) for v in out] == [(2, i+1, 2*n-i) for i in range(len(out))]
