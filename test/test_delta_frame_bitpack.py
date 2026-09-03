import numpy as np
import pytest
import torch

from src.storage.encoding.delta_frame_bitpack import (
    PackedInt64DeltaFrames,
    pack_int64_delta_frames,
)


def test_delta_frame_round_trip_inputs():
    rng = np.random.default_rng(7)
    values = np.cumsum(
        rng.integers(-1000, 1001, size=1031, dtype=np.int64)
    ) - 10**15
    packed = pack_int64_delta_frames(values, 128)
    assert packed[3].dtype == np.int32
    assert packed is not None
    words, first, widths, offsets = packed
    assert first.shape == (9,)
    assert offsets.shape == (10,)
    assert widths.min() > 0
    assert words.dtype == np.uint32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("count", [1, 127, 128, 129, 1031])
def test_delta_frame_cuda_exact(count):
    rng = np.random.default_rng(count)
    values = np.cumsum(
        rng.integers(-1000, 1001, size=count, dtype=np.int64)
    ) - 10**15
    words, first, widths, offsets = pack_int64_delta_frames(values, 128)
    physical = PackedInt64DeltaFrames(
        words=torch.from_numpy(words.view(np.int32)).cuda(),
        first_values=torch.from_numpy(first).cuda(),
        widths=torch.from_numpy(widths).cuda(),
        word_offsets=torch.from_numpy(offsets).cuda(),
        count=count,
        frame_elements=128,
    )
    assert torch.equal(
        physical.decode().cpu(), torch.from_numpy(values.copy())
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "count,start,end",
    [
        (1031, 0, 0),
        (1031, 0, 1),
        (1031, 17, 91),
        (1031, 127, 129),
        (1031, 128, 512),
        (1031, 255, 777),
        (1031, 1024, 1031),
    ],
)
def test_delta_frame_cuda_slice_exact(count, start, end):
    rng = np.random.default_rng(count + start + end)
    values = np.cumsum(
        rng.integers(-1000, 1001, size=count, dtype=np.int64)
    ) - 10**15
    words, first, widths, offsets = pack_int64_delta_frames(values, 128)
    physical = PackedInt64DeltaFrames(
        words=torch.from_numpy(words.view(np.int32)).cuda(),
        first_values=torch.from_numpy(first).cuda(),
        widths=torch.from_numpy(widths).cuda(),
        word_offsets=torch.from_numpy(offsets).cuda(),
        count=count,
        frame_elements=128,
    )

    assert torch.equal(
        physical.decode_slice(start, end).cpu(),
        torch.from_numpy(values[start:end].copy()),
    )


def test_delta_frame_falls_back_for_wide_deltas():
    values = np.asarray([0, 1 << 40], dtype=np.int64)
    assert pack_int64_delta_frames(values, 128) is None


def test_delta_frame_accepts_full_uint32_delta():
    values = np.asarray([0, (1 << 30) + 1], dtype=np.int64)
    packed = pack_int64_delta_frames(values, 128)
    assert packed is not None
    assert packed[2].tolist() == [32]
