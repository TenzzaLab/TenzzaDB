import numpy as np
import torch

from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import CharColumn, Column
from src.storage.datatype import DataType
from src.storage.encoding.unsigned_bitpack import (
    PackedUnsignedTensor,
    pack_unsigned_words,
)


def _packed_char(values, display_values, isnull=None):
    values = np.asarray(values, dtype=np.uint8)
    bit_width = max(1, int(values.max(initial=0)).bit_length())
    words = pack_unsigned_words(values, bit_width).view(np.int32)
    packed = PackedUnsignedTensor(
        torch.from_numpy(words),
        values.size,
        bit_width,
        torch.uint8,
    )
    return CharColumn(
        dtype=DataType.string,
        data=None,
        device="cpu",
        enum=True,
        isnull=isnull,
        raw_min_max=[0, len(display_values) - 1],
        display_values=display_values,
        packed_encode=packed,
    )


def test_packed_enum_isin_and_index_preserve_logical_row_space():
    column = _packed_char(
        [0, 1, 2, 3, 1, 0, 3, 2],
        ["zero", "one", "two", "three"],
    )

    expected = torch.tensor(
        [False, True, True, False, True, False, False, True]
    )
    assert torch.equal(column.isin(["one", "two"]), expected)

    index = torch.tensor([7, 4, 0, 3, 2])
    selected = column.apply_index(index)
    assert selected.packed_encode is None
    assert selected.get_length() == index.numel()
    assert torch.equal(
        selected.eq("two"),
        torch.tensor([True, False, False, False, True]),
    )
    assert torch.equal(
        selected.isin(["one", "two"]),
        torch.tensor([True, True, False, False, True]),
    )


def test_packed_enum_array_contains_at_selected_indices_is_exact():
    elements = _packed_char(
        [0, 1, 2, 1, 0, 2, 2],
        ["de", "en", "fr"],
    )
    arrays = ArrayColumn(
        torch.tensor([0, 2, 3, 5, 7], dtype=torch.int64),
        elements,
        device="cpu",
    )

    selected = torch.tensor([3, 0, 2], dtype=torch.long)
    assert torch.equal(
        arrays.contains_at_indices("en", selected),
        torch.tensor([False, True, True]),
    )
    assert torch.equal(
        arrays.contains_slice("en", 0, arrays.get_length()),
        torch.tensor([True, False, True, False]),
    )


def test_packed_enum_index_with_null_marks_only_appended_tail():
    column = _packed_char([0, 1, 2], ["a", "b", "c"])
    selected = column.apply_index_with_null(
        torch.tensor([2, 1, 0, 0]), null_num=2
    )

    assert torch.equal(
        selected.isnull,
        torch.tensor([False, False, True, True]),
    )


def test_numeric_index_with_null_marks_only_unmatched_tail():
    column = Column(
        torch.tensor([10, 20, 30]),
        dtype=DataType.int,
        device="cpu",
    )
    selected = column.apply_index_with_null(
        torch.tensor([2, 1, 0, 0]), null_num=2
    )

    assert torch.equal(
        selected.isnull,
        torch.tensor([False, False, True, True]),
    )
