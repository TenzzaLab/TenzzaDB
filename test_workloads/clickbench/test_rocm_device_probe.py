"""Check both ROCm health probes, including failure and device restoration."""
import ctypes
import os

import pytest
import torch


@pytest.mark.parametrize('symbol', ['tqex_sort_backend_available',
                                    'tqex_string_dictionary_backend_available'])
def test_device_probe_reports_device_errors(symbol):
    library = os.getenv('TQEX_LIBTORCH_LIBRARY')
    if not library or not torch.version.hip or not torch.cuda.is_available():
        pytest.skip('requires a ROCm backend')
    fn = getattr(ctypes.CDLL(library), symbol)
    fn.argtypes = [ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int32
    initial = torch.cuda.current_device()
    count = torch.cuda.device_count()
    for device, expected in [((initial + 1) % count, 1), (count, 0), (initial, 1), (-1, 1)]:
        error = ctypes.create_string_buffer(256)
        assert fn(device, error, len(error)) == expected, error.value
        assert bool(error.value) == (expected == 0)
        assert torch.cuda.current_device() == initial
