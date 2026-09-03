"""Safe dtype selection for query-time structural metadata."""

import torch


def compact_signed_dtype(min_value: int, max_value: int) -> torch.dtype:
    if -128 <= min_value and max_value <= 127:
        return torch.int8
    if -32768 <= min_value and max_value <= 32767:
        return torch.int16
    if -(1 << 31) <= min_value and max_value < (1 << 31):
        return torch.int32
    return torch.int64


def offset_dtype(max_offset: int) -> torch.dtype:
    if 0 <= max_offset < (1 << 31):
        return torch.int32
    return torch.int64
