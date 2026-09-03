import numpy as np
import pytest
import torch

from src.storage.encoding.frame_bitpack import (
    PackedInt64Frames,
    estimate_int64_frame_storage,
    pack_int64_frames,
    select_int64_frame_elements,
)


def test_pack_int64_frames_round_trip_metadata():
    values = np.asarray(
        [-9, -8, 0, 17, 2**40, 2**40 + 5, 2**40 + 2],
        dtype=np.int64,
    )
    words, bases, widths, offsets = pack_int64_frames(values, 4)

    assert bases.tolist() == [-9, 2**40]
    assert widths.tolist() == [5, 3]
    assert offsets[0] == 0
    assert offsets[-1] == words.size


def test_pack_int64_frames_rejects_wide_frame():
    values = np.asarray([0, 2**32], dtype=np.int64)
    assert pack_int64_frames(values, 2) is None


def test_adaptive_frames_choose_smallest_exact_representation():
    values = np.arange(4096, dtype=np.int64) * 1000
    candidates = (128, 256, 4096)
    estimates = {
        size: estimate_int64_frame_storage(values, size)
        for size in candidates
    }

    selected = select_int64_frame_elements(values, candidates)

    assert selected == min(estimates, key=estimates.get)
    packed = pack_int64_frames(values, selected)
    assert packed is not None
    words, bases, widths, offsets = packed
    actual = words.nbytes + bases.nbytes + widths.nbytes + offsets.nbytes
    assert actual == estimates[selected]


def test_adaptive_frames_ignore_candidates_with_wide_spans():
    values = np.asarray([0, 2**32, 2**32 + 1, 2**32 + 2], dtype=np.int64)

    assert estimate_int64_frame_storage(values, 4) is None
    assert select_int64_frame_elements(values, (4, 2, 1)) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("frame_elements", [1, 3, 4, 7, 256])
def test_packed_int64_frames_cuda_exact(frame_elements):
    rng = np.random.default_rng(20260726)
    values = (
        np.int64(-2**42)
        + rng.integers(0, 100_000, 1027, dtype=np.int64)
    )
    packed = pack_int64_frames(values, frame_elements)
    assert packed is not None
    words, bases, widths, offsets = packed
    physical = PackedInt64Frames(
        torch.from_numpy(words.view(np.int32)).cuda(),
        torch.from_numpy(bases).cuda(),
        torch.from_numpy(widths).cuda(),
        torch.from_numpy(offsets).cuda(),
        values.size,
        frame_elements,
    )

    assert torch.equal(physical.decode().cpu(), torch.from_numpy(values))
    assert torch.equal(
        physical.decode_slice(17, 1001).cpu(),
        torch.from_numpy(values[17:1001]),
    )
