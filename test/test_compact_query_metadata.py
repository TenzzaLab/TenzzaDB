import torch
import pytest

from src.storage.columns.compact_metadata import compact_signed_dtype, offset_dtype
from src.storage import Column, DataType
from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.variant_column import VariantColumn


def test_compact_signed_dtype_boundaries():
    assert compact_signed_dtype(-1, 3) == torch.int8
    assert compact_signed_dtype(-129, 128) == torch.int16
    assert compact_signed_dtype(-(1 << 15) - 1, 1 << 15) == torch.int32
    assert compact_signed_dtype(-(1 << 31) - 1, 1 << 31) == torch.int64


def test_offset_dtype_preserves_large_offsets():
    assert offset_dtype(0) == torch.int32
    assert offset_dtype((1 << 31) - 1) == torch.int32
    assert offset_dtype(1 << 31) == torch.int64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_transfer_compacts_structural_metadata_without_changing_values():
    values = Column(
        torch.tensor([10, 20, 30], dtype=torch.int64),
        dtype=DataType.int,
        device='cpu',
    )
    which = torch.tensor([0, -1, 0, 0], dtype=torch.int64)
    offsets = torch.tensor([0, 0, 1, 2], dtype=torch.int64)
    isnull = which < 0
    variant = VariantColumn(
        {0: values}, which, offsets, dtype=DataType.variant,
        device='cpu', isnull=isnull,
    )
    array = ArrayColumn(
        torch.tensor([0, 2, 2, 4], dtype=torch.int64),
        variant,
        dtype=DataType.array,
        device='cpu',
        isnull=torch.tensor([False, True, False]),
    )

    moved = array.to_device('cuda:0')

    assert moved.row_offsets.dtype == torch.int32
    assert moved.elements.offsets.dtype == torch.int32
    assert moved.elements._which_dtype == torch.int8
    assert moved.row_offsets.cpu().tolist() == [0, 2, 2, 4]
    assert moved.elements.data.cpu().tolist() == [0, -1, 0, 0]
    assert moved.elements.offsets.cpu().tolist() == [0, 0, 1, 2]
    assert moved.isnull.cpu().tolist() == [False, True, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_metadata_only_array_preserves_state_and_offset_width():
    placeholder = Column(
        torch.empty(0, dtype=torch.int64),
        dtype=DataType.int,
        device='cpu',
    )
    array = ArrayColumn(
        torch.tensor([0, 0, 0], dtype=torch.int64),
        placeholder,
        dtype=DataType.array,
        device='cpu',
    )
    array.elements_loaded = False

    moved = array.to_device('cuda:0')

    assert moved.elements_loaded is False
    assert moved.row_offsets.dtype == torch.int64
