import torch

from src.runtime.physical_warmup import (
    _warmup_delta_prefix_offsets,
    _packed_delta_column,
    warmup_packed_domain_operators,
)


def test_physical_operator_warmup_is_noop_on_cpu():
    warmup_packed_domain_operators(torch.device("cpu"))


def test_synthetic_packed_delta_column_roundtrips_exactly():
    values = torch.tensor(
        [
            -(1 << 42),
            -(1 << 42) + 3,
            -(1 << 42) - 2,
            -(1 << 42) + 17,
            -(1 << 42) + 19,
        ],
        dtype=torch.int64,
    ).numpy()
    column = _packed_delta_column(values, torch.device("cpu"))

    assert column.get_length() == len(values)
    assert torch.equal(column.get_data(), torch.from_numpy(values))
    assert column.raw_min_max == [int(values.min()), int(values.max())]


def test_delta_prefix_offset_warmup_is_exact_on_cpu():
    offsets = _warmup_delta_prefix_offsets(torch.device("cpu"), 5)
    assert offsets.tolist() == [0, 1, 3, 6, 10, 11]
