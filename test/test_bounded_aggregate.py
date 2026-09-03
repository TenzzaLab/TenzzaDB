import torch

from src.runtime.bounded_aggregate import (
    MAX_DENSE_COUNT_BINS,
    accumulate_domain_counts,
    add_dense_counts,
    finish_domain_counts,
    merge_unique_counts,
    merge_unique_minmax,
    merge_unique_values,
    nonzero_dense_counts,
)


def test_dense_count_accumulator_merges_exact_chunks():
    counts = add_dense_counts(None, torch.tensor([0, 2, 2]), domain=4)
    counts = add_dense_counts(counts, torch.tensor([1, 2, 3, 3]), domain=4)
    keys, values = nonzero_dense_counts(counts, offset=5)

    assert torch.equal(keys, torch.tensor([5, 6, 7, 8]))
    assert torch.equal(values, torch.tensor([1, 1, 3, 2]))


def test_dense_count_accumulator_rejects_out_of_domain_values():
    try:
        add_dense_counts(None, torch.tensor([0, 4]), domain=4)
    except ValueError as exc:
        assert 'outside' in str(exc)
    else:
        raise AssertionError('expected an out-of-domain error')


def test_domain_count_accumulator_falls_back_for_large_sparse_domain():
    keys, counts = accumulate_domain_counts(
        None,
        None,
        torch.tensor([2, 2, MAX_DENSE_COUNT_BINS]),
        domain=MAX_DENSE_COUNT_BINS + 1,
    )
    keys, counts = finish_domain_counts(
        keys, counts, MAX_DENSE_COUNT_BINS + 1, device='cpu'
    )

    result = dict(zip(keys.tolist(), counts.tolist()))
    assert result == {2: 2, MAX_DENSE_COUNT_BINS: 1}


def test_merge_unique_values_matches_single_pass_unique():
    accumulated = None
    chunks = [
        torch.tensor([8, 3, 8, 2], dtype=torch.int32),
        torch.tensor([2, 7, 3], dtype=torch.int64),
    ]
    for chunk in chunks:
        accumulated = merge_unique_values(accumulated, chunk)
    assert torch.equal(
        torch.sort(accumulated).values,
        torch.unique(torch.cat([chunk.to(torch.int64) for chunk in chunks]), sorted=True),
    )


def test_merge_unique_counts_matches_single_pass_unique():
    chunks = [
        torch.tensor([4, 2, 4, 9, 2], dtype=torch.int64),
        torch.tensor([], dtype=torch.int64),
        torch.tensor([9, 7, 4, 7, 7], dtype=torch.int64),
    ]
    accumulated_keys = None
    accumulated_counts = None
    for chunk in chunks:
        keys, counts = torch.unique(chunk, sorted=False, return_counts=True)
        accumulated_keys, accumulated_counts = merge_unique_counts(
            accumulated_keys, accumulated_counts, keys, counts
        )

    expected_keys, expected_counts = torch.unique(
        torch.cat(chunks), sorted=True, return_counts=True
    )
    order = torch.argsort(accumulated_keys)
    assert torch.equal(accumulated_keys[order], expected_keys)
    assert torch.equal(accumulated_counts[order], expected_counts)


def test_merge_unique_counts_accumulates_large_counts_exactly():
    keys, counts = merge_unique_counts(
        torch.tensor([3], dtype=torch.int64),
        torch.tensor([2**31], dtype=torch.int64),
        torch.tensor([3, 5], dtype=torch.int64),
        torch.tensor([11, 13], dtype=torch.int64),
    )
    values = dict(zip(keys.tolist(), counts.tolist()))
    assert values == {3: 2**31 + 11, 5: 13}


def test_merge_unique_minmax_accumulates_exact_extrema():
    keys, mins, maxs = merge_unique_minmax(
        None,
        None,
        None,
        torch.tensor([2, 1, 2, 3]),
        torch.tensor([20, 15, 10, 30]),
    )
    keys, mins, maxs = merge_unique_minmax(
        keys,
        mins,
        maxs,
        torch.tensor([1, 2, 3, 3]),
        torch.tensor([5, 25, 40, 12]),
    )
    got = {
        int(key): (int(minimum), int(maximum))
        for key, minimum, maximum in zip(keys, mins, maxs)
    }
    assert got == {1: (5, 15), 2: (10, 25), 3: (12, 40)}
