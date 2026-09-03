"""Exact query-independent unsigned integer bit-packing."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def pack_unsigned_words(
    values: np.ndarray, bit_width: int
) -> np.ndarray:
    values = np.asarray(values).reshape(-1)
    if bit_width <= 0 or bit_width >= 32:
        raise ValueError("bit_width must be in [1, 31]")
    unsigned = values.astype(np.uint32, copy=False)
    positions = np.arange(unsigned.size, dtype=np.uint64) * bit_width
    word_index = positions // 32
    shift = positions % 32
    # The trailing sentinel permits one unconditional cross-word load.
    words = np.zeros(
        (unsigned.size * bit_width + 31) // 32 + 1,
        dtype=np.uint32,
    )
    np.bitwise_or.at(
        words,
        word_index,
        unsigned << shift.astype(np.uint32),
    )
    spill = shift + bit_width > 32
    if spill.any():
        np.bitwise_or.at(
            words,
            word_index[spill] + 1,
            unsigned[spill]
            >> (32 - shift[spill]).astype(np.uint32),
        )
    return words


def unpack_unsigned_cpu(
    words: np.ndarray,
    count: int,
    bit_width: int,
    dtype: np.dtype,
) -> torch.Tensor:
    words = np.asarray(words, dtype=np.uint32).reshape(-1)
    if bit_width <= 0 or bit_width >= 32:
        raise ValueError("bit_width must be in [1, 31]")
    required = (count * bit_width + 31) // 32 + 1
    if words.size != required:
        raise ValueError(f"expected {required} packed words, got {words.size}")
    positions = np.arange(count, dtype=np.uint64) * bit_width
    word_index = positions // 32
    shift = positions % 32
    joined = (
        words[word_index].astype(np.uint64)
        | (words[word_index + 1].astype(np.uint64) << 32)
    )
    values = (joined >> shift) & ((1 << bit_width) - 1)
    return torch.from_numpy(values.astype(dtype, copy=False))


if triton is not None:
    @triton.jit
    def _unpack_kernel(
        words,
        output,
        row_start,
        count,
        bit_width,
        BLOCK: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = rows < count
        bit = (rows.to(tl.int64) + row_start) * bit_width
        word_index = bit // 32
        shift = bit % 32
        low = tl.load(words + word_index, mask=valid, other=0)
        high = tl.load(words + word_index + 1, mask=valid, other=0)
        joined = (
            (low.to(tl.int64) & 0xFFFFFFFF)
            | ((high.to(tl.int64) & 0xFFFFFFFF) << 32)
        )
        value = (joined >> shift) & ((1 << bit_width) - 1)
        tl.store(output + rows, value, mask=valid)

    @triton.jit
    def _equals_kernel(
        words,
        output,
        row_start,
        count,
        bit_width,
        expected,
        BLOCK: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = rows < count
        bit = (rows.to(tl.int64) + row_start) * bit_width
        word_index = bit // 32
        shift = bit % 32
        low = tl.load(words + word_index, mask=valid, other=0)
        high = tl.load(words + word_index + 1, mask=valid, other=0)
        joined = (
            (low.to(tl.int64) & 0xFFFFFFFF)
            | ((high.to(tl.int64) & 0xFFFFFFFF) << 32)
        )
        value = (joined >> shift) & ((1 << bit_width) - 1)
        tl.store(output + rows, value == expected, mask=valid)


def unpack_unsigned_cuda_slice(
    words: torch.Tensor,
    row_start: int,
    row_end: int,
    bit_width: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if words.device.type != "cuda" or words.dtype != torch.int32:
        raise TypeError("packed words must be CUDA int32")
    if bit_width <= 0 or bit_width >= 32:
        raise ValueError("bit_width must be in [1, 31]")
    if row_start < 0 or row_end < row_start:
        raise ValueError("invalid packed row range")
    capacity = ((words.numel() - 1) * 32) // bit_width
    if row_end > capacity:
        raise ValueError(
            f"packed row range ends at {row_end}, capacity is {capacity}"
        )
    if triton is None:
        raise RuntimeError("Triton is required for CUDA bitpack decode")
    count = row_end - row_start
    output = torch.empty(count, dtype=dtype, device=words.device)
    if count == 0:
        return output
    original_path = os.environ.get("PATH")
    if shutil.which("ldconfig") is None:
        tool_dirs = [
            path for path in ("/usr/sbin", "/sbin")
            if os.path.isfile(os.path.join(path, "ldconfig"))
        ]
        if tool_dirs:
            os.environ["PATH"] = os.pathsep.join(
                tool_dirs + ([original_path] if original_path else [])
            )
    try:
        block = 256
        _unpack_kernel[(triton.cdiv(count, block),)](
            words,
            output,
            row_start,
            count=count,
            bit_width=bit_width,
            BLOCK=block,
        )
    finally:
        if original_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = original_path
    return output


def unpack_unsigned_cuda(
    words: torch.Tensor,
    count: int,
    bit_width: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    required = (count * bit_width + 31) // 32 + 1
    if words.numel() != required:
        raise ValueError(f"expected {required} packed words, got {words.numel()}")
    return unpack_unsigned_cuda_slice(
        words, 0, count, bit_width, dtype
    )


@dataclass(frozen=True)
class PackedUnsignedTensor:
    """Packed integer values with query-independent CUDA operations."""

    words: torch.Tensor
    count: int
    bit_width: int
    dtype: torch.dtype
    value_base: int = 0

    def __post_init__(self):
        if self.words.device.type not in {"cpu", "cuda"}:
            raise TypeError("packed words must be CPU or CUDA tensors")
        if self.words.dtype != torch.int32:
            raise TypeError("packed words must use int32 bit patterns")
        required = (self.count * self.bit_width + 31) // 32 + 1
        if self.words.numel() != required:
            raise ValueError(
                f"expected {required} packed words, got {self.words.numel()}"
            )

    @property
    def device(self):
        return self.words.device

    def numel(self) -> int:
        return self.count

    def decode(self) -> torch.Tensor:
        return self.decode_slice(0, self.count)

    def decode_slice(self, start: int, end: int) -> torch.Tensor:
        if start < 0 or end < start or end > self.count:
            raise ValueError("invalid packed row range")
        if self.words.device.type == "cpu":
            decoded = unpack_unsigned_cpu(
                self.words.detach().numpy().view(np.uint32),
                self.count,
                self.bit_width,
                torch.empty(0, dtype=self.dtype).numpy().dtype,
            )
            decoded = decoded[start:end]
        else:
            decoded = unpack_unsigned_cuda_slice(
                self.words, start, end, self.bit_width, self.dtype
            )
        if self.value_base:
            decoded.add_(self.value_base)
        return decoded

    def equals_slice(
        self, start: int, end: int, expected: int
    ) -> torch.Tensor:
        if start < 0 or end < start or end > self.count:
            raise ValueError("invalid packed row range")
        count = end - start
        output = torch.empty(
            count, dtype=torch.bool, device=self.words.device
        )
        if count == 0:
            return output
        encoded_expected = expected - self.value_base
        if encoded_expected < 0 or encoded_expected >= (1 << self.bit_width):
            output.zero_()
            return output
        if self.words.device.type == "cpu":
            return self.decode_slice(start, end) == expected
        if triton is None:
            raise RuntimeError("Triton is required for CUDA bitpack compare")
        block = 256
        _equals_kernel[(triton.cdiv(count, block),)](
            self.words,
            output,
            start,
            count,
            self.bit_width,
            encoded_expected,
            BLOCK=block,
        )
        return output

    def to(self, device, non_blocking=False):
        target = torch.device(device)
        if self.words.device == target:
            return self
        return PackedUnsignedTensor(
            self.words.to(target, non_blocking=non_blocking),
            self.count,
            self.bit_width,
            self.dtype,
            self.value_base,
        )

    def pin_memory(self):
        if self.words.device.type != "cpu":
            return self
        return PackedUnsignedTensor(
            self.words if self.words.is_pinned() else self.words.pin_memory(),
            self.count,
            self.bit_width,
            self.dtype,
            self.value_base,
        )
