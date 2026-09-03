import numpy as np
import pytest
import torch

from src.storage.columns.array_column import ArrayColumn
from src.storage.encoding.block_delta import PackedBlockDeltaTensor
from src.storage.columns.column import CharColumn, get_tensor_occupation
from src.storage.datatype import DataType
from src.storage.encoding.delta_frame_bitpack import (
    PackedInt64DeltaFrames,
    pack_int64_delta_frames,
)
from src.storage.encoding.frame_bitpack import (
    PackedInt64Frames,
    pack_int64_frames,
)
from src.storage.encoding.unsigned_bitpack import (
    PackedUnsignedTensor,
    pack_unsigned_words,
)


def _int32_bits(values):
    return torch.from_numpy(values.view(np.int32))


def test_cpu_packed_types_decode_exactly():
    unsigned_values = np.asarray([0, 3, 1, 7, 2, 5], dtype=np.uint8)
    unsigned = PackedUnsignedTensor(
        _int32_bits(pack_unsigned_words(unsigned_values, 3)),
        unsigned_values.size,
        3,
        torch.uint8,
    )
    assert torch.equal(unsigned.decode(), torch.from_numpy(unsigned_values))

    frame_values = np.asarray(
        [-20, -19, -16, 5, 8, 9, 12], dtype=np.int64
    )
    words, bases, widths, offsets = pack_int64_frames(frame_values, 4)
    frames = PackedInt64Frames(
        _int32_bits(words),
        torch.from_numpy(bases),
        torch.from_numpy(widths),
        torch.from_numpy(offsets),
        frame_values.size,
        4,
    )
    assert torch.equal(frames.decode(), torch.from_numpy(frame_values))
    assert get_tensor_occupation(frames) == sum(
        tensor.element_size() * tensor.numel()
        for tensor in (frames.words, frames.bases, frames.widths, frames.word_offsets)
    )

    delta_values = np.asarray(
        [100, 102, 99, 104, -8, -3, -3], dtype=np.int64
    )
    words, first, widths, offsets = pack_int64_delta_frames(
        delta_values, 4
    )
    delta_frames = PackedInt64DeltaFrames(
        _int32_bits(words),
        torch.from_numpy(first),
        torch.from_numpy(widths),
        torch.from_numpy(offsets),
        delta_values.size,
        4,
    )
    assert torch.equal(
        delta_frames.decode(), torch.from_numpy(delta_values)
    )

    encoded = torch.tensor([0, 2, -1, 3], dtype=torch.int32)
    block_delta = PackedBlockDeltaTensor(
        encoded,
        torch.tensor([10], dtype=torch.int64),
        encoded.numel(),
        encoded.numel(),
    )
    expected = torch.tensor(
        [10, 12, 10 + (1 << 32) - 1, 13], dtype=torch.int64
    )
    assert torch.equal(block_delta.decode(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nested_packed_char_column_survives_warm_roundtrip():
    values = np.asarray([0, 1, 2, 1, 0, 2], dtype=np.uint8)
    packed = PackedUnsignedTensor(
        _int32_bits(pack_unsigned_words(values, 2)).to("cuda"),
        values.size,
        2,
        torch.uint8,
    )
    elements = CharColumn(
        dtype=DataType.string,
        data=None,
        device="cuda:0",
        enum=True,
        raw_min_max=[0, 2],
        display_values=["a", "b", "c"],
        packed_encode=packed,
    )
    arrays = ArrayColumn(
        torch.tensor([0, 2, 3, 6], dtype=torch.int64, device="cuda"),
        elements,
        device="cuda:0",
    )

    cpu = arrays.to_device("cpu").pin_memory()
    assert cpu.elements.packed_encode.words.device.type == "cpu"
    assert cpu.elements.packed_encode.words.is_pinned()

    restored = cpu.to_device("cuda:0", non_blocking=True)
    torch.cuda.synchronize()
    assert restored.elements.encode is None
    assert restored.elements.packed_encode.words.device.type == "cuda"
    assert torch.equal(
        restored.elements.packed_encode.decode().cpu(),
        torch.from_numpy(values),
    )
    assert torch.equal(
        restored.contains_slice("b", 0, restored.get_length()).cpu(),
        torch.tensor([True, False, True]),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("encoding", ["frame", "delta_frame", "block_delta"])
def test_packed_numeric_column_survives_warm_roundtrip(encoding):
    values = np.asarray(
        [-20, -19, -16, 5, 8, 9, 12, 12, 15], dtype=np.int64
    )
    if encoding == "frame":
        words, bases, widths, offsets = pack_int64_frames(values, 4)
        packed = PackedInt64Frames(
            _int32_bits(words).to("cuda"),
            torch.from_numpy(bases).to("cuda"),
            torch.from_numpy(widths).to("cuda"),
            torch.from_numpy(offsets).to("cuda"),
            values.size,
            4,
        )
    elif encoding == "delta_frame":
        words, first, widths, offsets = pack_int64_delta_frames(values, 4)
        packed = PackedInt64DeltaFrames(
            _int32_bits(words).to("cuda"),
            torch.from_numpy(first).to("cuda"),
            torch.from_numpy(widths).to("cuda"),
            torch.from_numpy(offsets).to("cuda"),
            values.size,
            4,
        )
    else:
        base = int(values.min())
        deltas = (values - base).astype(np.uint32)
        packed = PackedBlockDeltaTensor(
            _int32_bits(deltas).to("cuda"),
            torch.tensor([base], dtype=torch.int64, device="cuda"),
            values.size,
            values.size,
        )

    from src.storage.columns.column import Column

    gpu = Column(
        data=packed,
        dtype=DataType.int,
        device="cuda:0",
        raw_min_max=[int(values.min()), int(values.max())],
    )
    cpu = gpu.to_device("cpu").pin_memory()
    restored = cpu.to_device("cuda:0", non_blocking=True)
    torch.cuda.synchronize()

    assert restored.data.device.type == "cuda"
    assert torch.equal(restored.data.decode().cpu(), torch.from_numpy(values))
