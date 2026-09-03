import torch

from src.storage.columns.column import CharColumn, Column
from src.storage.datatype import DataType
from src.storage.columns.variant_column import VariantColumn


def test_variant_offsets_are_loaded_only_on_first_access():
    calls = []

    def load_offsets():
        calls.append(True)
        return torch.tensor([0, 1, 0], dtype=torch.int32)

    column = VariantColumn(
        {
            0: CharColumn(
                dtype=DataType.string,
                data=None,
                device="cpu",
                enum=True,
                encode=torch.tensor([0, 1]),
            ),
            1: Column(
                torch.empty(0, dtype=torch.int8),
                dtype=DataType.object,
                device="cpu",
            ),
        },
        torch.tensor([0, 0, 1], dtype=torch.int8),
        None,
        device="cpu",
        offset_loader=load_offsets,
        row_count=3,
    )

    assert column.get_length() == 3
    assert column.data.tolist() == [0, 0, 1]
    assert column.offsets_loaded() is False
    assert calls == []

    assert column.offsets.tolist() == [0, 1, 0]
    assert column.offsets_loaded() is True
    assert len(calls) == 1
    assert column.offsets.tolist() == [0, 1, 0]
    assert len(calls) == 1


def test_variant_device_copy_and_clone_preserve_lazy_offsets():
    calls = []

    def load_offsets():
        calls.append(True)
        return torch.tensor([0, 1, 0], dtype=torch.int32)

    column = VariantColumn(
        {
            0: CharColumn(
                dtype=DataType.string,
                data=None,
                device="cpu",
                enum=True,
                encode=torch.tensor([0, 1]),
            ),
            1: Column(
                torch.empty(0, dtype=torch.int8),
                dtype=DataType.object,
                device="cpu",
            ),
        },
        torch.tensor([0, 0, 1], dtype=torch.int8),
        None,
        device="cpu",
        offset_loader=load_offsets,
        row_count=3,
    )

    copied = column.to_device("cpu")
    cloned = column.clone()
    assert copied.offsets_loaded() is False
    assert cloned.offsets_loaded() is False
    assert calls == []

    assert copied.offsets.tolist() == [0, 1, 0]
    assert calls == [True]
    assert column.offsets_loaded() is True
    assert cloned.offsets_loaded() is False


def test_variant_with_pruned_nonmatching_subtype_compares_exactly():
    strings = CharColumn(
        dtype=DataType.string,
        data=None,
        device="cpu",
        enum=True,
        encode=torch.tensor([0, 1, 0], dtype=torch.int8),
        display_values=["en", "fr"],
    )
    column = VariantColumn(
        {0: strings},
        torch.tensor([0, 1, 0, 1], dtype=torch.int8),
        torch.tensor([0, 0, 2, 0], dtype=torch.int32),
        device="cpu",
        row_count=4,
    )

    assert column.eq("en").tolist() == [True, False, True, False]
