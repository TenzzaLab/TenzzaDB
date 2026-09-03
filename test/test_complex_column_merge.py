import torch

from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import CharColumn, Column
from src.storage.columns.json_column import JsonColumn
from src.storage.columns.tensor_string import VarChar_String
from src.storage.columns.variant_column import VariantColumn
from src.storage.datatype import DataType


def _ints(values):
    return Column(
        torch.tensor(values, dtype=torch.int64),
        dtype=DataType.int, device='cpu', raw_min_max=[0, max(values or [0])])


def test_array_merge_rebases_offsets_and_payload():
    left = ArrayColumn(
        torch.tensor([0, 2, 2]), _ints([1, 2]), device='cpu')
    right = ArrayColumn(
        torch.tensor([0, 1, 3]), _ints([3, 4, 5]), device='cpu')
    merged = ArrayColumn.merge([left, right])
    assert merged.row_offsets.tolist() == [0, 2, 2, 3, 5]
    assert merged.elements.data.tolist() == [1, 2, 3, 4, 5]


def test_variant_merge_rebases_each_subtype_independently():
    left = VariantColumn(
        {0: _ints([10]), 1: _ints([20])},
        torch.tensor([0, 1]), torch.tensor([0, 0]), device='cpu')
    right = VariantColumn(
        {0: _ints([11, 12]), 1: _ints([21])},
        torch.tensor([0, 0, 1]), torch.tensor([0, 1, 0]), device='cpu')
    merged = VariantColumn.merge([left, right])
    assert merged.data.tolist() == [0, 1, 0, 0, 1]
    assert merged.offsets.tolist() == [0, 0, 1, 2, 1]
    assert merged.sub_columns[0].data.tolist() == [10, 11, 12]
    assert merged.sub_columns[1].data.tolist() == [20, 21]


def test_json_merge_fills_paths_missing_from_one_fragment_with_nulls():
    left = JsonColumn({'a': _ints([1, 2])}, device='cpu', use_fst=True)
    right = JsonColumn({'b': _ints([3])}, device='cpu', use_fst=True)
    merged = JsonColumn.merge([left, right])
    assert merged.get_length() == 3
    a = merged.get_subcolumn_by_path('a')
    b = merged.get_subcolumn_by_path('b')
    assert a.data.tolist() == [1, 2, 0]
    assert a.isnull.tolist() == [False, False, True]
    assert b.data.tolist() == [0, 0, 3]
    assert b.isnull.tolist() == [True, True, False]


def test_varchar_merge_rebases_starts_without_mutating_inputs():
    left = VarChar_String(
        torch.tensor([1, 2]), torch.tensor([0, 1]),
        torch.tensor(list(b'abb'), dtype=torch.uint8), 'cpu', 2)
    right = VarChar_String(
        torch.tensor([1]), torch.tensor([0]),
        torch.tensor(list(b'c'), dtype=torch.uint8), 'cpu', 1)
    right_starts = right.str_start.clone()
    merged = VarChar_String.merge([left, right])
    assert merged.str_start.tolist() == [0, 1, 3]
    assert merged.str_length.tolist() == [1, 2, 1]
    assert right.str_start.tolist() == right_starts.tolist()


def test_enum_string_merge_reconciles_different_dictionaries():
    left = CharColumn(
        dtype=DataType.enum, data=None, device='cpu', enum=True,
        encode=torch.tensor([0, 1]), display_values=['en', 'fr'])
    right = CharColumn(
        dtype=DataType.enum, data=None, device='cpu', enum=True,
        encode=torch.tensor([0, 1]), display_values=['fr', 'zh'])
    merged = CharColumn.merge([left, right])
    assert merged._display_values == ['en', 'fr', 'zh']
    assert merged.encode.tolist() == [0, 1, 1, 2]
