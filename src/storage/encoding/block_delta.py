"""Exact block-delta decoding for compact int64 resources."""

from __future__ import annotations

import numpy as np
import os
import shutil
import torch
from dataclasses import dataclass

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _decode_kernel(
        encoded_ptr,
        bases_ptr,
        output_ptr,
        count: tl.constexpr,
        elements_per_block: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < count
        signed = tl.load(encoded_ptr + offsets, mask=mask, other=0)
        delta = signed.to(tl.int64) & 0xFFFFFFFF
        base = tl.load(
            bases_ptr + offsets // elements_per_block,
            mask=mask,
            other=0,
        )
        tl.store(output_ptr + offsets, base + delta, mask=mask)

    @triton.jit
    def _decode_slice_kernel(
        encoded_ptr,
        bases_ptr,
        output_ptr,
        start,
        count: tl.constexpr,
        elements_per_block: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < count
        rows = start + offsets
        signed = tl.load(encoded_ptr + rows, mask=mask, other=0)
        delta = signed.to(tl.int64) & 0xFFFFFFFF
        base = tl.load(
            bases_ptr + rows // elements_per_block,
            mask=mask,
            other=0,
        )
        tl.store(output_ptr + offsets, base + delta, mask=mask)


@dataclass(frozen=True)
class PackedBlockDeltaTensor:
    """Device-transferable block deltas with selective CUDA decoding."""

    encoded: torch.Tensor
    bases: torch.Tensor
    count: int
    block_elements: int

    def __post_init__(self):
        if (
            self.encoded.device != self.bases.device
            or self.encoded.device.type not in {"cpu", "cuda"}
        ):
            raise ValueError(
                "packed block-delta tensors must share a CPU or CUDA device"
            )
        if self.encoded.dtype != torch.int32 or self.bases.dtype != torch.int64:
            raise TypeError("expected int32 deltas and int64 block bases")
        if self.count < 0 or self.count > self.encoded.numel():
            raise ValueError("count must fit the encoded tensor")
        if self.block_elements <= 0:
            raise ValueError("block_elements must be positive")
        expected_bases = (
            self.count + self.block_elements - 1
        ) // self.block_elements
        if self.bases.numel() != expected_bases:
            raise ValueError(
                f"expected {expected_bases} block bases, got {self.bases.numel()}"
            )

    @property
    def device(self):
        return self.encoded.device

    @property
    def dtype(self):
        return torch.int64

    def numel(self) -> int:
        return self.count

    def decode_slice(self, start: int, end: int) -> torch.Tensor:
        if start < 0 or end < start or end > self.count:
            raise IndexError(
                f"invalid block-delta slice [{start}:{end}] for {self.count} values"
            )
        count = end - start
        if count == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        if self.encoded.device.type == "cpu":
            decoded = decode_block_delta_cpu(
                self.encoded.detach().numpy(),
                self.bases.detach().numpy(),
                self.block_elements,
            )
            return decoded[start:end]
        if triton is None:
            raise RuntimeError("Triton is required for CUDA block-delta decode")
        output = torch.empty(count, dtype=torch.int64, device=self.device)
        block = 256
        _run_with_triton_tools(
            lambda: _decode_slice_kernel[(triton.cdiv(count, block),)](
                self.encoded,
                self.bases,
                output,
                start,
                count=count,
                elements_per_block=int(self.block_elements),
                BLOCK=block,
            )
        )
        return output

    def decode(self) -> torch.Tensor:
        return self.decode_slice(0, self.count)

    def to(self, device, non_blocking=False):
        target = torch.device(device)
        if self.encoded.device == target:
            return self
        return PackedBlockDeltaTensor(
            self.encoded.to(target, non_blocking=non_blocking),
            self.bases.to(target, non_blocking=non_blocking),
            self.count,
            self.block_elements,
        )

    def pin_memory(self):
        if self.encoded.device.type != "cpu":
            return self
        return PackedBlockDeltaTensor(
            (
                self.encoded
                if self.encoded.is_pinned()
                else self.encoded.pin_memory()
            ),
            self.bases if self.bases.is_pinned() else self.bases.pin_memory(),
            self.count,
            self.block_elements,
        )


def _run_with_triton_tools(callable_):
    """Run a Triton launch with system linker tools temporarily discoverable."""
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
        return callable_()
    finally:
        if original_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = original_path


def decode_block_delta_cpu(
    encoded: np.ndarray,
    bases: np.ndarray,
    block_elements: int,
) -> torch.Tensor:
    encoded = np.asarray(encoded, dtype=np.int32).reshape(-1)
    bases = np.asarray(bases, dtype=np.int64).reshape(-1)
    if block_elements <= 0:
        raise ValueError("block_elements must be positive")
    expected_bases = (
        encoded.size + block_elements - 1
    ) // block_elements
    if bases.size != expected_bases:
        raise ValueError(
            f"expected {expected_bases} block bases, got {bases.size}"
        )
    output = np.empty(encoded.size, dtype=np.int64)
    for block_index, start in enumerate(
        range(0, encoded.size, block_elements)
    ):
        end = min(encoded.size, start + block_elements)
        unsigned = encoded[start:end].astype(
            np.uint32, copy=False
        ).astype(np.int64)
        output[start:end] = unsigned + bases[block_index]
    return torch.from_numpy(output)


def decode_block_delta_cuda(
    encoded: torch.Tensor,
    bases: torch.Tensor,
    block_elements: int,
) -> torch.Tensor:
    if encoded.device.type != "cuda" or bases.device.type != "cuda":
        raise ValueError("CUDA block-delta decode requires CUDA tensors")
    if encoded.dtype != torch.int32 or bases.dtype != torch.int64:
        raise TypeError("expected int32 deltas and int64 block bases")
    if triton is None:
        raise RuntimeError("Triton is required for CUDA block-delta decode")
    if block_elements <= 0:
        raise ValueError("block_elements must be positive")
    expected_bases = (
        encoded.numel() + block_elements - 1
    ) // block_elements
    if bases.numel() != expected_bases:
        raise ValueError(
            f"expected {expected_bases} block bases, got {bases.numel()}"
        )
    if encoded.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=encoded.device)

    output = torch.empty(
        encoded.numel(), dtype=torch.int64, device=encoded.device
    )
    block = 256
    _run_with_triton_tools(
        lambda: _decode_kernel[(triton.cdiv(encoded.numel(), block),)](
            encoded,
            bases,
            output,
            count=encoded.numel(),
            elements_per_block=int(block_elements),
            BLOCK=block,
        )
    )
    return output
