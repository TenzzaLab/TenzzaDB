import ctypes as C
import os

import pytest
import torch


def test_async_contains_slots():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip('ROCm required')
    path = os.getenv('TQEX_TEST_FAST_HIP_LIBRARY')
    if not path:
        pytest.skip('requires the optional pure HIP module')
    lib = C.CDLL(path)
    u, b, p = C.c_uint32, C.c_uint8, C.c_void_p
    bp, up = C.POINTER(b), C.POINTER(u)

    class Slot(C.Structure):
        _fields_ = [('bytes', bp), ('valid', bp), ('flags', bp), ('ends', up)]

    class API(C.Structure):
        _fields_ = [('create', C.CFUNCTYPE(C.c_int, u, u, bp, u, C.POINTER(p), C.POINTER(Slot), C.c_char_p)),
                    ('submit', C.CFUNCTYPE(C.c_int, p, u, u, C.c_char_p)),
                    ('wait', C.CFUNCTYPE(C.c_int, p, u, C.c_char_p)),
                    ('destroy', C.CFUNCTYPE(None, p))]

    lib.tqex_rocm_async_contains_v1.restype = C.POINTER(API)
    api = lib.tqex_rocm_async_contains_v1().contents
    err, worker, slots = C.create_string_buffer(256), p(), (Slot * 2)()
    needle = (b * 2)(0, 97)
    assert api.create(3, 8, needle, 2, C.byref(worker), slots, err) == 0, err.value
    try:
        for i, data in enumerate((b'\0a\0ax', b'a\0a\0x')):
            s = slots[i]
            C.memmove(s.bytes, data, len(data))
            for j, end in enumerate([0, 2, 4, 5]):
                s.ends[j] = end
            for j, valid in enumerate([1, 0, 1]):
                s.valid[j] = valid
            assert api.submit(worker, i, 3, err) == 0, err.value
            assert api.submit(worker, i, 3, err) == -1
        for i in (1, 0):
            assert api.wait(worker, i, err) == 0, err.value
            assert slots[i].flags[:3] == [int(i == 0), 0, 0]
        slots[0].ends[3] = 9
        assert api.submit(worker, 0, 3, err) == -1
        slots[0].ends[3] = 5
        assert api.submit(worker, 0, 3, err) == 0
    finally:
        api.destroy(worker)
