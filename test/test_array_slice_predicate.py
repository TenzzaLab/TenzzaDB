import torch

from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import CharColumn
from src.storage.datatype import DataType


def _enum_array():
    elements = CharColumn(
        dtype=DataType.string,
        data=None,
        device="cpu",
        enum=True,
        encode=torch.tensor([0, 1, 2, 1, 0], dtype=torch.int8),
        display_values=["en", "fr", "de"],
        isnull=torch.tensor([False, False, False, True, False]),
    )
    return ArrayColumn(
        torch.tensor([0, 2, 2, 4, 5], dtype=torch.int64),
        elements,
        dtype=DataType.array,
        device="cpu",
        isnull=torch.tensor([False, False, False, True]),
    )


def test_contains_slice_reduces_contiguous_element_range_exactly():
    arrays = _enum_array()

    assert arrays.contains_slice("en", 0, 4).tolist() == [
        True,
        False,
        False,
        False,
    ]
    assert arrays.contains_slice("fr", 1, 3).tolist() == [False, False]
    assert arrays.contains_slice("missing", 0, 4).tolist() == [
        False,
        False,
        False,
        False,
    ]


def test_contains_slice_applies_candidate_mask_without_changing_shape():
    arrays = _enum_array()
    candidates = torch.tensor([False, True, True])

    result = arrays.contains_slice("en", 0, 3, candidates)

    assert result.tolist() == [False, False, False]
