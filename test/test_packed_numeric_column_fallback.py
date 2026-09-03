import numpy as np
import torch

from src.storage.columns.column import Column
from src.storage.datatype import DataType
from src.storage.encoding.delta_frame_bitpack import (
    PackedInt64DeltaFrames,
    pack_int64_delta_frames,
)


def _packed_column(values):
    values = np.asarray(values, dtype=np.int64)
    words, first, widths, offsets = pack_int64_delta_frames(values, 4)
    physical = PackedInt64DeltaFrames(
        words=torch.from_numpy(words.view(np.int32)),
        first_values=torch.from_numpy(first),
        widths=torch.from_numpy(widths),
        word_offsets=torch.from_numpy(offsets),
        count=values.size,
        frame_elements=4,
    )
    return Column(physical, dtype=DataType.int, device="cpu")


def test_packed_numeric_apply_index_decodes_exactly():
    values = np.asarray(
        [-100, -97, -91, -90, 4, 9, 20, 21, 45], dtype=np.int64
    )
    column = _packed_column(values)
    index = torch.tensor([8, 1, 4, 0, 7])

    selected = column.apply_index(index)

    assert torch.equal(selected.get_data(), torch.from_numpy(values)[index])


def test_packed_numeric_apply_mask_decodes_exactly():
    values = np.asarray(
        [-100, -97, -91, -90, 4, 9, 20, 21, 45], dtype=np.int64
    )
    column = _packed_column(values)
    mask = torch.tensor(
        [True, False, True, False, False, True, False, True, False]
    )

    selected = column.apply_mask(mask)

    assert torch.equal(selected.get_data(), torch.from_numpy(values)[mask])
