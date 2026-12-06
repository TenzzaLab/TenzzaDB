"""The raw host-input ROCm window must return exact, stable input row IDs."""
import ctypes as c
import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch


class Key(c.Structure):
    _fields_ = [(k, c.c_int32) for k in ('type', 'desc', 'null_first')] + [
        (k, c.c_void_p) for k in ('values', 'valid', 'bytes')] + [('nbytes', c.c_int64)]


def check_exact_window(n, keep, reverse, barrier=None):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip('requires ROCm')
    library = os.getenv('TQEX_LIBTORCH_LIBRARY')
    if not library:
        pytest.skip('requires a built ROCm backend')
    call = c.CDLL(library).tqex_rocm_host_window_v1
    call.argtypes = [c.POINTER(Key), c.c_int, c.c_int64, c.c_int, c.c_int,
                     c.POINTER(c.c_int64), c.c_size_t, c.c_char_p, c.c_size_t]
    pool = [b'', b'\0', b'\0\xff', b'x'*40, b'x'*40+b'\0', b'x'*40+b'\xff']
    strings = [pool[(i*11) % len(pool)] for i in range(n)]
    ints = [(i*17) % 23 - 11 for i in range(n)]
    packed = b''.join(strings)
    offsets = [0]
    for s in strings:
        offsets.append(offsets[-1] + len(s))
    carriers = [(c.c_int64*(n+1))(*offsets), (c.c_int64*n)(*ints), c.create_string_buffer(packed)]
    masks = [(c.c_ubyte*n)(*(255 if i % p else 0 for i in range(n))) for p in [13, 19]]
    ptr = c.addressof
    keys = [Key(5, reverse, not reverse, ptr(carriers[0]), ptr(masks[0]), ptr(carriers[2]), len(packed)),
            Key(2, not reverse, reverse, ptr(carriers[1]), ptr(masks[1]), None, 0)]
    order = [1, 0] if reverse else [0, 1]

    def compare(a, b):
        for j in order:
            k, mask, values = keys[j], masks[j], (strings, ints)[j]
            if bool(mask[a]) != bool(mask[b]):
                return 1 if bool(mask[a]) == bool(k.null_first) else -1
            if mask[a] and values[a] != values[b]:
                return 1 if (values[a] < values[b]) == bool(k.desc) else -1
        return a-b

    expected = sorted(range(n), key=functools.cmp_to_key(compare))[:keep]
    out = (c.c_int64*len(expected))()
    error = c.create_string_buffer(256)
    if barrier is not None:
        barrier.wait(timeout=30)
    assert call((Key*2)(*(keys[j] for j in order)), 2, n, keep, 0, out, len(out), error, 256) == 0, error.value
    assert list(out) == expected


@pytest.mark.parametrize('n,keep', [(1, 16), (32, 32), (255, 1), (257, 17), (65539, 32)])
@pytest.mark.parametrize('reverse', [False, True])
def test_exact_window(n, keep, reverse):
    check_exact_window(n, keep, reverse)


def test_concurrent_window_calls():
    barrier = threading.Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(check_exact_window, n, k, rev, barrier)
                   for n, k, rev in [(65539, 32, True), (8193, 7, False)]]
        for f in futures:
            f.result()
