"""Query-independent frame-of-reference bit-packing for exact int64 values."""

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


DEFAULT_FRAME_CANDIDATES = (128, 256, 512, 1024, 4096)


def estimate_int64_frame_storage(
    values: np.ndarray, frame_elements: int
) -> int | None:
    """Return exact encoded bytes without constructing packed frame words."""
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    if frame_elements <= 0:
        raise ValueError("frame_elements must be positive")
    if values.size == 0:
        return None
    starts = np.arange(0, values.size, frame_elements, dtype=np.int64)
    minima = np.minimum.reduceat(values, starts)
    maxima = np.maximum.reduceat(values, starts)
    spans = (maxima.astype(object) - minima.astype(object)).tolist()
    widths = np.asarray(
        [max(1, int(span).bit_length()) for span in spans],
        dtype=np.int64,
    )
    if np.any(widths >= 32):
        return None
    counts = np.minimum(frame_elements, values.size - starts)
    # Each independently packed frame carries one trailing sentinel word.
    word_counts = (counts * widths + 31) // 32 + 1
    frame_count = starts.size
    return int(
        word_counts.sum(dtype=np.int64) * 4
        + frame_count * 8
        + frame_count
        + (frame_count + 1) * 8
    )


def select_int64_frame_elements(
    values: np.ndarray,
    candidates=DEFAULT_FRAME_CANDIDATES,
) -> int | None:
    """Choose the exact smallest query-independent frame representation."""
    best = None
    for frame_elements in candidates:
        encoded_bytes = estimate_int64_frame_storage(
            values, int(frame_elements)
        )
        if encoded_bytes is None:
            continue
        candidate = (encoded_bytes, int(frame_elements))
        if best is None or candidate < best:
            best = candidate
    return None if best is None else best[1]


def pack_int64_frames(values: np.ndarray, frame_elements: int):
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    if frame_elements <= 0:
        raise ValueError("frame_elements must be positive")
    bases = []
    widths = []
    offsets = [0]
    packed_frames = []
    for start in range(0, values.size, frame_elements):
        frame = values[start:start + frame_elements]
        base = int(frame.min())
        maximum = int(frame.max())
        width = max(1, (maximum - base).bit_length())
        if width >= 32:
            return None
        words = pack_unsigned_words(
            (frame - base).astype(np.uint32, copy=False), width
        )
        bases.append(base)
        widths.append(width)
        packed_frames.append(words)
        offsets.append(offsets[-1] + int(words.size))
    return (
        np.concatenate(packed_frames).astype(np.uint32, copy=False)
        if packed_frames else np.empty(0, dtype=np.uint32),
        np.asarray(bases, dtype=np.int64),
        np.asarray(widths, dtype=np.uint8),
        np.asarray(offsets, dtype=np.int64),
    )


def unpack_int64_frames_cpu(
    words: np.ndarray,
    bases: np.ndarray,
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
        begin_word = int(word_offsets[frame_index])
        end_word = int(word_offsets[frame_index + 1])
        decoded = unpack_unsigned_cpu(
            words[begin_word:end_word],
            end - start,
            int(widths[frame_index]),
            np.dtype(np.int64),
        ).numpy()
        output[start:end] = decoded + int(bases[frame_index])
    return output


if triton is not None:
    @triton.jit
    def _decode_frame_slice_kernel(
        words,
        bases,
        widths,
        word_offsets,
        output,
        row_start,
        count: tl.constexpr,
        frame_elements: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < count
        rows = row_start + offsets
        frame = rows // frame_elements
        local = rows - frame * frame_elements
        width = tl.load(widths + frame, mask=valid, other=1).to(tl.int64)
        bit = local.to(tl.int64) * width
        word = tl.load(
            word_offsets + frame, mask=valid, other=0
        ) + bit // 32
        shift = bit % 32
        low = tl.load(words + word, mask=valid, other=0).to(tl.int64)
        high = tl.load(words + word + 1, mask=valid, other=0).to(tl.int64)
        joined = (low & 0xFFFFFFFF) | ((high & 0xFFFFFFFF) << 32)
        delta = (joined >> shift) & ((1 << width) - 1)
        base = tl.load(bases + frame, mask=valid, other=0)
        tl.store(output + offsets, base + delta, mask=valid)


@dataclass(frozen=True)
class PackedInt64Frames:
    words: torch.Tensor
    bases: torch.Tensor
    widths: torch.Tensor
    word_offsets: torch.Tensor
    count: int
    frame_elements: int

    def __post_init__(self):
        tensors = (self.words, self.bases, self.widths, self.word_offsets)
        devices = {tensor.device for tensor in tensors}
        if len(devices) != 1 or self.words.device.type not in {"cpu", "cuda"}:
            raise ValueError("packed frame tensors must share a CPU or CUDA device")
        if self.words.dtype != torch.int32:
            raise TypeError("packed frame words must be int32 bit patterns")
        if self.bases.dtype != torch.int64:
            raise TypeError("packed frame bases must be int64")
        if self.widths.dtype != torch.uint8:
            raise TypeError("packed frame widths must be uint8")
        if self.word_offsets.dtype != torch.int64:
            raise TypeError("packed frame offsets must be int64")
        if self.frame_elements <= 0 or self.count < 0:
            raise ValueError("invalid packed frame dimensions")
        frame_count = (
            self.count + self.frame_elements - 1
        ) // self.frame_elements
        if self.bases.numel() != frame_count:
            raise ValueError("packed frame base count mismatch")
        if self.widths.numel() != frame_count:
            raise ValueError("packed frame width count mismatch")
        if self.word_offsets.numel() != frame_count + 1:
            raise ValueError("packed frame offset count mismatch")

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
            raise IndexError("invalid packed frame row range")
        if self.words.device.type == "cpu":
            decoded = unpack_int64_frames_cpu(
                self.words.detach().numpy().view(np.uint32),
                self.bases.detach().numpy(),
                self.widths.detach().numpy(),
                self.word_offsets.detach().numpy(),
                self.count,
                self.frame_elements,
            )
            return torch.from_numpy(decoded[start:end])
        count = end - start
        output = torch.empty(count, dtype=torch.int64, device=self.device)
        if count == 0:
            return output
        if triton is None:
            raise RuntimeError("Triton is required for packed frame decode")
        block = 256
        _run_with_triton_tools(
            lambda: _decode_frame_slice_kernel[
                (triton.cdiv(count, block),)
            ](
                self.words,
                self.bases,
                self.widths,
                self.word_offsets,
                output,
                start,
                count=count,
                frame_elements=int(self.frame_elements),
                BLOCK=block,
            )
        )
        return output

    def decode(self):
        return self.decode_slice(0, self.count)

    def to(self, device, non_blocking=False):
        target = torch.device(device)
        if self.words.device == target:
            return self
        return PackedInt64Frames(
            self.words.to(target, non_blocking=non_blocking),
            self.bases.to(target, non_blocking=non_blocking),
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

        return PackedInt64Frames(
            pin(self.words),
            pin(self.bases),
            pin(self.widths),
            pin(self.word_offsets),
            self.count,
            self.frame_elements,
        )
