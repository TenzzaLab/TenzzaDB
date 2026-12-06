import ctypes as C
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch


class Input(C.Structure):
    _fields_ = [
        ("wide_key", C.c_int64),
        ("narrow_key", C.c_int32),
        ("sum_value", C.c_int16),
        ("avg_value", C.c_int16),
        ("valid", C.c_uint8),
    ]


class Result(C.Structure):
    _fields_ = [
        ("key", Input),
        ("sum", C.c_int64),
        ("avg_sum", C.c_int64),
        ("count", C.c_uint32),
        ("sum_count", C.c_uint32),
        ("avg_count", C.c_uint32),
    ]


class API(C.Structure):
    _fields_ = [
        ("create", C.CFUNCTYPE(C.c_void_p, C.c_uint64)),
        ("push", C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(Input), C.c_uint)),
        ("finish", C.CFUNCTYPE(
            C.c_int, C.c_void_p, C.c_uint, C.POINTER(Result), C.POINTER(C.c_uint)
        )),
        ("destroy", C.CFUNCTYPE(None, C.c_void_p)),
    ]


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="ROCm required")
def test_pair_stats_concurrent_packets_and_exact_payloads():
    default = Path(__file__).resolve().parents[2] / "native/build/libtqex_libtorch.so"
    lib = C.CDLL(os.environ.get("TQEX_LIBTORCH_LIBRARY", str(default)))
    if not hasattr(lib, "tqex_rocm_pair_stats_v1"):
        pytest.skip("ROCm pair aggregate API not built")
    getter = lib.tqex_rocm_pair_stats_v1
    getter.restype = C.POINTER(API)
    api = getter().contents
    assert not api.create(1)
    session = api.create(1 << 30)
    assert session

    large = (-(1 << 63), (1 << 31) - 1)
    packets = [
        [(*large, -32768, 17, 15), (0, 0, 0, -8, 8), (0, 0, 100, 0, 7)],
        [(*large, 32767, 0, 7), (0, 0, 4, 0, 4), (*large, -9, -11, 15)],
    ]

    def push(rows):
        packed = (Input * len(rows))(*(Input(*row) for row in rows))
        return api.push(session, packed, len(rows))

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(push, packets)) == [0, 0]
        output, count = (Result * 32)(), C.c_uint()
        assert api.finish(session, 32, output, C.byref(count)) == 0
        assert count.value == 3
        assert [
            ((r.key.wide_key, r.key.narrow_key, r.key.valid & 3),
             r.count, r.sum, r.sum_count, r.avg_sum, r.avg_count)
            for r in output[:count.value]
        ] == [
            ((*large, 3), 3, -10, 3, 6, 2),
            ((0, 0, 0), 2, 4, 1, -8, 1),
            ((0, 0, 3), 1, 100, 1, 0, 0),
        ]
    finally:
        api.destroy(session)
