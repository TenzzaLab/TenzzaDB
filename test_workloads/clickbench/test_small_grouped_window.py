import pytest
import torch

from test_workloads.clickbench.benchmark_small_grouped_window import (
    decode, reference, small_grouped_window,
)


@pytest.mark.parametrize('rows', [1, 7, 32])
@pytest.mark.parametrize('key_count', [1, 2, 3])
def test_small_window_matches_complete_group_reference(rows, key_count):
    generator = torch.Generator().manual_seed(rows * 11 + key_count)
    keys = torch.randint(-2, 4, (rows, key_count), generator=generator)
    key_valid = torch.rand(rows, key_count, generator=generator) > .2
    values = torch.randint(-5, 6, (rows, 4), generator=generator)
    valid = torch.rand(rows, 4, generator=generator) > .3
    selection = torch.rand(rows, generator=generator) > .2
    values[0, 2] = torch.iinfo(torch.int64).max
    values[0, 3] = torch.iinfo(torch.int64).min
    valid[0] = True
    selection[0] = True
    kinds = (1, 2, 3, 4)
    args = (keys, key_valid, values, valid, selection, kinds, 6)
    assert decode(small_grouped_window(*args), key_count, 4) == reference(*args)
    selection.zero_()
    assert decode(small_grouped_window(*args), key_count, 4) == []


def test_small_window_rejects_unbounded_work():
    with pytest.raises(ValueError, match='bounded'):
        small_grouped_window(torch.zeros(513, 1, dtype=torch.int64),
                             torch.ones(513, 1, dtype=torch.bool),
                             torch.zeros(513, 1, dtype=torch.int64),
                             torch.ones(513, 1, dtype=torch.bool),
                             torch.ones(513, dtype=torch.bool), (1,), 10)
