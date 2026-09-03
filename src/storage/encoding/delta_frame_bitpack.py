"""Exact query-independent delta-frame bit-packing for int64 values."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from src.storage.encoding.block_delta import _run_with_triton_tools
from src.storage.encoding.unsigned_bitpack import pack_unsigned_words


def _zigzag_encode(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.int64)
    return ((values << 1) ^ (values >> 63)).astype(np.uint64, copy=False)


def pack_int64_delta_frames(values: np.ndarray, frame_elements: int = 128):
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    if frame_elements <= 1:
        raise ValueError("frame_elements must be greater than one")
    first_values = []
    widths = []
    offsets = [0]
    packed_frames = []
    for start in range(0, values.size, frame_elements):
        frame = values[start:start + frame_elements]
        first_values.append(int(frame[0]))
        deltas = np.diff(frame)
        encoded = _zigzag_encode(deltas)
        width = max(1, int(encoded.max(initial=0)).bit_length())
        if width > 32:
            return None
        if width == 32:
            words = np.concatenate((
                encoded.astype(np.uint32, copy=False),
                np.zeros(1, dtype=np.uint32),
            ))
        else:
            words = pack_unsigned_words(
                encoded.astype(np.uint32, copy=False), width
            )
        widths.append(width)
        packed_frames.append(words)
        offsets.append(offsets[-1] + int(words.size))
    return (
        np.concatenate(packed_frames).astype(np.uint32, copy=False)
        if packed_frames else np.empty(0, dtype=np.uint32),
        np.asarray(first_values, dtype=np.int64),
        np.asarray(widths, dtype=np.uint8),
        np.asarray(
            offsets,
            dtype=(
                np.int32
                if offsets[-1] <= np.iinfo(np.int32).max
                else np.int64
            ),
        ),
    )


def unpack_int64_delta_frames_cpu(
    words: np.ndarray,
    first_values: np.ndarray,
    widths: np.ndarray,
    word_offsets: np.ndarray,
    count: int,
    frame_elements: int,
) -> np.ndarray:
    from src.storage.encoding.unsigned_bitpack import unpack_unsigned_cpu

    output = np.empty(count, dtype=np.int64)
    words = np.asarray(words, dtype=np.uint32)
    for frame_index, start in enumerate(range(0, count, frame_elements)):
        end = min(count, start + frame_elements)
        delta_count = end - start - 1
        output[start] = int(first_values[frame_index])
        if delta_count <= 0:
            continue
        width = int(widths[frame_index])
        begin_word = int(word_offsets[frame_index])
        end_word = int(word_offsets[frame_index + 1])
        if width == 32:
            encoded = words[
                begin_word:begin_word + delta_count
            ].astype(np.int64)
        else:
            encoded = unpack_unsigned_cpu(
                words[begin_word:end_word],
                delta_count,
                width,
                np.dtype(np.int64),
            ).numpy()
        delta = (
            (encoded >> 1).astype(np.int64)
            ^ -(encoded & 1).astype(np.int64)
        )
        output[start + 1:end] = (
            int(first_values[frame_index])
            + np.cumsum(delta, dtype=np.int64)
        )
    return output


if triton is not None:
    @triton.jit
    def _decode_delta_frames_kernel(
        words,
        first_values,
        widths,
        word_offsets,
        output,
        count,
        frame_elements: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        frame = tl.program_id(0)
        local = tl.arange(0, BLOCK)
        row = frame * frame_elements + local
        valid = (local < frame_elements) & (row < count)
        width = tl.load(widths + frame).to(tl.int64)
        delta_index = local - 1
        bit = delta_index.to(tl.int64) * width
        word = tl.load(word_offsets + frame) + bit // 32
        shift = bit % 32
        has_delta = valid & (local > 0)
        low = tl.load(words + word, mask=has_delta, other=0).to(tl.int64)
        high = tl.load(
            words + word + 1, mask=has_delta, other=0
        ).to(tl.int64)
        joined = (low & 0xFFFFFFFF) | ((high & 0xFFFFFFFF) << 32)
        encoded = (joined >> shift) & ((1 << width) - 1)
        delta = (encoded >> 1) ^ -(encoded & 1)
        delta = tl.where(has_delta, delta, 0)
        value = tl.load(first_values + frame) + tl.cumsum(delta, axis=0)
        tl.store(output + row, value, mask=valid)

    @triton.jit
    def _decode_delta_frame_slice_kernel(
        words,
        first_values,
        widths,
        word_offsets,
        output,
        row_start,
        slice_count,
        total_count,
        first_frame,
        frame_elements: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        frame = first_frame + tl.program_id(0)
        local = tl.arange(0, BLOCK)
        row = frame * frame_elements + local
        valid = (local < frame_elements) & (row < total_count)
        width = tl.load(widths + frame).to(tl.int64)
        delta_index = local - 1
        bit = delta_index.to(tl.int64) * width
        word = tl.load(word_offsets + frame) + bit // 32
        shift = bit % 32
        has_delta = valid & (local > 0)
        low = tl.load(words + word, mask=has_delta, other=0).to(tl.int64)
        high = tl.load(
            words + word + 1, mask=has_delta, other=0
        ).to(tl.int64)
        joined = (low & 0xFFFFFFFF) | ((high & 0xFFFFFFFF) << 32)
        encoded = (joined >> shift) & ((1 << width) - 1)
        delta = (encoded >> 1) ^ -(encoded & 1)
        delta = tl.where(has_delta, delta, 0)
        value = tl.load(first_values + frame) + tl.cumsum(delta, axis=0)
        selected = (
            valid
            & (row >= row_start)
            & (row < row_start + slice_count)
        )
        tl.store(output + row - row_start, value, mask=selected)


@dataclass(frozen=True)
class PackedInt64DeltaFrames:
    words: torch.Tensor
    first_values: torch.Tensor
    widths: torch.Tensor
    word_offsets: torch.Tensor
    count: int
    frame_elements: int

    def __post_init__(self):
        tensors = (
            self.words,
            self.first_values,
            self.widths,
            self.word_offsets,
        )
        devices = {tensor.device for tensor in tensors}
        if len(devices) != 1 or self.words.device.type not in {"cpu", "cuda"}:
            raise ValueError(
                "packed delta-frame tensors must share a CPU or CUDA device"
            )
        if self.words.dtype != torch.int32:
            raise TypeError("packed delta-frame words must be int32 bit patterns")
        if self.first_values.dtype != torch.int64:
            raise TypeError("packed delta-frame first values must be int64")
        if self.widths.dtype != torch.uint8:
            raise TypeError("packed delta-frame widths must be uint8")
        if self.word_offsets.dtype not in {torch.int32, torch.int64}:
            raise TypeError("packed delta-frame offsets must be int32 or int64")
        if self.frame_elements <= 1 or self.count < 0:
            raise ValueError("invalid packed delta-frame dimensions")
        frame_count = (
            self.count + self.frame_elements - 1
        ) // self.frame_elements
        if self.first_values.numel() != frame_count:
            raise ValueError("packed delta-frame first-value count mismatch")
        if self.widths.numel() != frame_count:
            raise ValueError("packed delta-frame width count mismatch")
        if self.word_offsets.numel() != frame_count + 1:
            raise ValueError("packed delta-frame offset count mismatch")

    @property
    def device(self):
        return self.words.device

    @property
    def dtype(self):
        return torch.int64

    def numel(self):
        return self.count

    def decode_slice(self, start: int, end: int):
        if start < 0 or end < start or end > self.count:
            raise IndexError("invalid packed delta-frame row range")
        if self.words.device.type == "cpu":
            decoded = unpack_int64_delta_frames_cpu(
                self.words.detach().numpy().view(np.uint32),
                self.first_values.detach().numpy(),
                self.widths.detach().numpy(),
                self.word_offsets.detach().numpy(),
                self.count,
                self.frame_elements,
            )
            return torch.from_numpy(decoded[start:end])
        slice_count = end - start
        output = torch.empty(
            slice_count, dtype=torch.int64, device=self.words.device
        )
        if slice_count == 0:
            return output
        if triton is None:
            raise RuntimeError("Triton is required for delta-frame decode")
        first_frame = start // self.frame_elements
        last_frame = (end - 1) // self.frame_elements
        frame_count = last_frame - first_frame + 1
        block = triton.next_power_of_2(self.frame_elements)
        _run_with_triton_tools(
            lambda: _decode_delta_frame_slice_kernel[(frame_count,)](
                self.words,
                self.first_values,
                self.widths,
                self.word_offsets,
                output,
                start,
                slice_count,
                self.count,
                first_frame,
                frame_elements=int(self.frame_elements),
                BLOCK=block,
            )
        )
        return output

    def decode(self):
        if self.words.device.type == "cpu":
            return self.decode_slice(0, self.count)
        if triton is None:
            raise RuntimeError("Triton is required for delta-frame decode")
        output = torch.empty(
            self.count, dtype=torch.int64, device=self.words.device
        )
        if self.count == 0:
            return output
        block = triton.next_power_of_2(self.frame_elements)
        frame_count = (
            self.count + self.frame_elements - 1
        ) // self.frame_elements
        _run_with_triton_tools(
            lambda: _decode_delta_frames_kernel[(frame_count,)](
                self.words,
                self.first_values,
                self.widths,
                self.word_offsets,
                output,
                self.count,
                frame_elements=int(self.frame_elements),
                BLOCK=block,
            )
        )
        return output

    def to(self, device, non_blocking=False):
        target = torch.device(device)
        if self.words.device == target:
            return self
        return PackedInt64DeltaFrames(
            self.words.to(target, non_blocking=non_blocking),
            self.first_values.to(target, non_blocking=non_blocking),
            self.widths.to(target, non_blocking=non_blocking),
            self.word_offsets.to(target, non_blocking=non_blocking),
            self.count,
            self.frame_elements,
        )

    def pin_memory(self):
        if self.words.device.type != "cpu":
            return self

        def pin(tensor):
            return tensor if tensor.is_pinned() else tensor.pin_memory()

        return PackedInt64DeltaFrames(
            pin(self.words),
            pin(self.first_values),
            pin(self.widths),
            pin(self.word_offsets),
            self.count,
            self.frame_elements,
        )
