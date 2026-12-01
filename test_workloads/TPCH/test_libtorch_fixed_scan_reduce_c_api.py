"""ROCm fixed-width reduction entry points and their packet semantics."""
import ctypes
import os
from pathlib import Path

import pytest
import torch


class SumCount(ctypes.Structure):
    _fields_ = [('sum', ctypes.c_int64), ('count', ctypes.c_uint64)]


Void = ctypes.c_void_p
UInt = ctypes.c_uint
Byte = ctypes.POINTER(ctypes.c_uint8)
UInt32 = ctypes.POINTER(ctypes.c_uint32)


class FixedScanReduceAPI(ctypes.Structure):
    _fields_ = [
        ('create_sum', ctypes.CFUNCTYPE(Void, UInt, UInt)),
        ('push_sum', ctypes.CFUNCTYPE(ctypes.c_int, Void, UInt, Void, Byte, UInt)),
        ('finish_sum', ctypes.CFUNCTYPE(ctypes.c_int, Void, ctypes.POINTER(SumCount))),
        ('destroy_sum', ctypes.CFUNCTYPE(None, Void)),
        ('histogram', ctypes.CFUNCTYPE(ctypes.c_int, UInt32, UInt, UInt, UInt32)),
    ]


@pytest.fixture(scope='module')
def fixed_scan_api():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip('ROCm device required')
    root = Path(__file__).resolve().parents[2]
    default = root / 'native' / 'build' / 'libtqex_libtorch.so'
    lib = ctypes.CDLL(os.environ.get('TQEX_LIBTORCH_LIBRARY', str(default)))
    try:
        load = lib.tqex_rocm_fixed_scan_reduce_v1
    except AttributeError:
        if os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE') == 'cuda:0':
            raise
        pytest.skip('library built without ROCm fixed-scan kernels')
    load.restype = ctypes.POINTER(FixedScanReduceAPI)
    return lib, load().contents


def test_integer_sum_across_packets_and_workers(fixed_scan_api):
    _, api = fixed_scan_api
    state = api.create_sum(2, 4)
    assert state
    result = SumCount()
    try:
        assert api.finish_sum(state, ctypes.byref(result)) == 0
        assert (result.sum, result.count) == (0, 0)
        values = (ctypes.c_int32 * 4)(-(2**31), -7, 2**31 - 1, 9)
        validity = (ctypes.c_uint8 * 4)(1, 1, 0, 0)
        assert api.push_sum(state, 1, values, validity, 4) == 0
        assert api.push_sum(state, 0, values, None, 4) == 0
        assert api.push_sum(state, 1, values, validity, 4) == 0
        assert api.finish_sum(state, ctypes.byref(result)) == 0
        assert (result.sum, result.count) == (-2**32 - 13, 8)
    finally:
        api.destroy_sum(state)


def test_sparse_histogram_clears_empty_bins(fixed_scan_api):
    _, api = fixed_scan_api
    values = (ctypes.c_uint32 * 7)(3, 0, 3, 7, 3, 1, 7)
    counts = (ctypes.c_uint32 * 8)(*(99,) * 8)
    assert api.histogram(values, len(values), len(counts), counts) == 0
    assert list(counts) == [1, 1, 0, 3, 0, 0, 0, 2]
