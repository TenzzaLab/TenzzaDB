import numpy as np
import pytest
import torch

from src.runtime.domain_aggregate import (
    DomainAggregateNotApplicable,
    encoded_bounds,
    encoded_isin,
    encoded_physical_values,
    group_count_by_domain,
    group_count_distinct_by_encoded_domain,
    group_minmax_by_encoded_domain,
    take_encoded_group_labels,
)
from src.storage.columns.column import CharColumn
from src.storage.datatype import DataType
from src.storage.encoding.unsigned_bitpack import (
    PackedUnsignedTensor,
    pack_unsigned_words,
)
from src.storage.columns.variant_column import GatheredEncodedTensor


class SliceOnlyEncodedTensor:
    def __init__(self, values):
        self.values = values
        self.device = values.device
        self.dtype = values.dtype
        self.decoded_slices = []

    def numel(self):
        return self.values.numel()

    def decode_slice(self, start, end):
        self.decoded_slices.append((start, end))
        return self.values[start:end]

    def decode(self):
        raise AssertionError("bounded aggregate must not decode the full column")


def test_enum_group_labels_decode_dictionary_codes_directly(monkeypatch):
    values = np.asarray([0, 1, 2, 1, 0, 2], dtype=np.uint8)
    packed = PackedUnsignedTensor(
        torch.from_numpy(pack_unsigned_words(values, 2).view(np.int32)),
        values.size,
        2,
        torch.uint8,
    )
    monkeypatch.setattr(
        PackedUnsignedTensor,
        "decode",
        lambda self: (_ for _ in ()).throw(
            AssertionError("final labels must not decode all row codes")
        ),
    )
    monkeypatch.setattr(
        PackedUnsignedTensor,
        "equals_slice",
        lambda self, start, end, expected: (_ for _ in ()).throw(
            AssertionError("enum result labels must not rescan row codes")
        ),
    )

    class Accessor:
        def take(self, indices):
            source = np.asarray(["a", "b", "c"])
            return source[np.asarray(indices)]

    column = CharColumn(
        dtype=DataType.string,
        data=None,
        device="cpu",
        enum=True,
        raw_min_max=[0, 2],
        packed_encode=packed,
        string_accessor=Accessor(),
    )
    result = take_encoded_group_labels(
        column, torch.tensor([2, 0], dtype=torch.int64)
    )

    assert result.get_result_cpu_strings().tolist() == ["c", "a"]


def test_group_count_distinct_uses_exact_encoded_pair_domain(monkeypatch):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "4")
    groups = torch.tensor([0, 0, 1, 1, 2, 2, 2, 0], dtype=torch.int32)
    distinct = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2], dtype=torch.int32)
    selected = torch.tensor(
        [True, True, True, True, False, True, True, True]
    )

    result = group_count_distinct_by_encoded_domain(
        groups,
        distinct,
        lambda start, end: selected[start:end],
        group_domain=3,
        distinct_domain=3,
    )

    assert result.keys.tolist() == [0, 1, 2]
    assert result.counts.tolist() == [3, 2, 2]
    assert result.distinct_counts.tolist() == [2, 2, 2]
    assert result.selected_rows == 7
    assert result.state_bytes == 33


def test_group_count_by_domain_accepts_derived_chunk_keys(monkeypatch):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    selected = torch.tensor(
        [True, False, True, True, True, False, True]
    )
    keys = torch.tensor([5, 6, 7, 5, 7, 6, 7], dtype=torch.int16)

    result = group_count_by_domain(
        keys.numel(),
        lambda start, end: selected[start:end],
        lambda start, end: keys[start:end],
        key_domain=3,
        key_offset=5,
        device=keys.device,
    )

    assert result.keys.tolist() == [5, 7]
    assert result.counts.tolist() == [2, 3]
    assert result.selected_rows == 5
    assert result.state_bytes == 24


def test_group_count_by_domain_accepts_fused_selected_keys(monkeypatch):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    selected = torch.tensor(
        [True, False, True, True, True, False, True]
    )
    keys = torch.tensor([5, 6, 7, 5, 7, 6, 7], dtype=torch.int16)
    calls = []

    def selected_keys(start, end):
        calls.append((start, end))
        return keys[start:end][selected[start:end]]

    result = group_count_by_domain(
        keys.numel(),
        None,
        None,
        selected_key_source=selected_keys,
        key_domain=3,
        key_offset=5,
        device=keys.device,
    )

    assert result.keys.tolist() == [5, 7]
    assert result.counts.tolist() == [2, 3]
    assert result.selected_rows == 5
    assert result.state_bytes == 24
    assert calls == [(0, 3), (3, 6), (6, 7)]


def test_group_count_by_domain_fused_selected_keys_support_empty_chunks():
    keys = torch.tensor([1, 2, 1], dtype=torch.int16)

    result = group_count_by_domain(
        keys.numel(),
        None,
        None,
        selected_key_source=lambda start, end: keys[start:end][
            torch.zeros(end - start, dtype=torch.bool)
        ],
        key_domain=2,
        key_offset=1,
        chunk_rows=2,
        device=keys.device,
    )

    assert result.keys.numel() == 0
    assert result.counts.numel() == 0
    assert result.selected_rows == 0


def test_group_count_by_domain_rejects_ambiguous_fused_sources():
    keys = torch.tensor([1], dtype=torch.int64)

    with pytest.raises(ValueError, match="mutually exclusive"):
        group_count_by_domain(
            1,
            lambda start, end: torch.ones(end - start, dtype=torch.bool),
            keys,
            selected_key_source=lambda start, end: keys[start:end],
        )


def test_group_count_by_domain_sparse_fallback_is_exact():
    keys = torch.tensor([100, 2, 100, 9, 2, 9, 9], dtype=torch.int64)

    result = group_count_by_domain(
        keys.numel(),
        None,
        keys,
        chunk_rows=2,
    )
    observed = dict(zip(result.keys.tolist(), result.counts.tolist()))

    assert observed == {2: 2, 9: 3, 100: 2}
    assert result.selected_rows == keys.numel()


def test_group_count_by_domain_sparse_fallback_obeys_state_budget(
    monkeypatch,
):
    monkeypatch.setenv("TCR_DENSE_AGGREGATE_MAX_STATE_BYTES", "48")
    keys = torch.tensor([1, 2, 3, 4], dtype=torch.int64)

    with pytest.raises(DomainAggregateNotApplicable, match="budget"):
        group_count_by_domain(
            keys.numel(),
            None,
            keys,
            chunk_rows=2,
        )


def test_group_count_by_domain_accepts_empty_zero_domain():
    keys = torch.empty(0, dtype=torch.int64)

    result = group_count_by_domain(
        0,
        None,
        keys,
        key_domain=0,
    )

    assert result.keys.numel() == 0
    assert result.counts.numel() == 0
    assert result.selected_rows == 0
    assert result.state_bytes == 0


def test_group_count_by_domain_rejects_nonpositive_chunk_size():
    keys = torch.tensor([1], dtype=torch.int64)

    with pytest.raises(ValueError, match="chunk_rows"):
        group_count_by_domain(
            1,
            None,
            keys,
            chunk_rows=0,
        )


def test_encoded_isin_uses_runtime_enum_dictionary():
    class EnumColumn:
        enum = True
        isnull = None

        def _enum_lookup_code(self, value):
            return {"a": 0, "b": 1, "c": 2}.get(value)

    codes = torch.tensor([0, 1, 2, 1, 0], dtype=torch.int8)
    result = encoded_isin(EnumColumn(), codes, 1, 5, ["a", "c"])

    assert result.tolist() == [False, True, False, True]


def test_gathered_encoded_tensor_decodes_only_logical_slice():
    source = torch.tensor([9, 4, 7, 2], dtype=torch.int16)
    offsets = torch.tensor([3, 1, -1, 0], dtype=torch.int32)
    isnull = torch.tensor([False, False, True, False])
    gathered = GatheredEncodedTensor(source, offsets, isnull)

    assert gathered.decode_slice(1, 4).tolist() == [4, -1, 9]
    assert gathered.equals_slice(0, 3, 2).tolist() == [
        True,
        False,
        False,
    ]


def test_gathered_encoded_tensor_handles_all_null_empty_source():
    gathered = GatheredEncodedTensor(
        torch.empty(0, dtype=torch.int16),
        torch.tensor([-1, -1], dtype=torch.int32),
        torch.tensor([True, True]),
    )

    assert gathered.decode_slice(0, 2).tolist() == [-1, -1]


def test_gathered_encoded_tensor_rejects_invalid_nonnull_offset():
    gathered = GatheredEncodedTensor(
        torch.tensor([3], dtype=torch.int16),
        torch.tensor([1], dtype=torch.int32),
    )

    with pytest.raises(IndexError, match="outside"):
        gathered.decode_slice(0, 1)


def test_group_count_distinct_excludes_null_distinct_values():
    groups = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
    distinct = torch.tensor([0, 1, 1, 1], dtype=torch.int32)
    isnull = torch.tensor([False, True, False, True])

    result = group_count_distinct_by_encoded_domain(
        groups,
        distinct,
        lambda start, end: torch.ones(end - start, dtype=torch.bool),
        group_domain=2,
        distinct_domain=2,
        distinct_isnull=isnull,
        chunk_rows=2,
    )

    assert result.counts.tolist() == [3, 1]
    assert result.distinct_counts.tolist() == [2, 0]


def test_group_count_distinct_accepts_fused_selected_pairs():
    groups = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
    distinct = torch.tensor([0, 1, 1, 1], dtype=torch.int32)

    def selected_pairs(start, end):
        selected = torch.tensor([True, False, True, True])[start:end]
        keys = groups[start:end][selected]
        values = distinct[start:end][selected]
        valid = torch.tensor([True, True, False, True])[start:end][selected]
        return keys, values, valid

    result = group_count_distinct_by_encoded_domain(
        groups,
        distinct,
        None,
        selected_pair_source=selected_pairs,
        group_domain=2,
        distinct_domain=2,
        chunk_rows=2,
    )

    assert result.keys.tolist() == [0, 1]
    assert result.counts.tolist() == [2, 1]
    assert result.distinct_counts.tolist() == [1, 1]
    assert result.selected_rows == 3


def test_group_count_distinct_decodes_only_requested_slices():
    groups = SliceOnlyEncodedTensor(
        torch.tensor([0, 0, 1, 1, 0], dtype=torch.int32)
    )
    distinct = SliceOnlyEncodedTensor(
        torch.tensor([0, 1, 0, 1, 1], dtype=torch.int32)
    )

    result = group_count_distinct_by_encoded_domain(
        groups,
        distinct,
        lambda start, end: torch.ones(end - start, dtype=torch.bool),
        group_domain=2,
        distinct_domain=2,
        chunk_rows=2,
    )

    assert result.counts.tolist() == [3, 2]
    assert result.distinct_counts.tolist() == [2, 2]
    assert groups.decoded_slices == [(0, 2), (2, 4), (4, 5)]
    assert distinct.decoded_slices == [(0, 2), (2, 4), (4, 5)]


def test_group_count_distinct_supports_negative_domain_offsets():
    groups = torch.tensor([-1, -1, 1, 1], dtype=torch.int32)
    distinct = torch.tensor([-1, 3, 3, 4], dtype=torch.int32)
    isnull = torch.tensor([True, False, False, False])

    result = group_count_distinct_by_encoded_domain(
        groups,
        distinct,
        lambda start, end: torch.ones(end - start, dtype=torch.bool),
        group_domain=3,
        distinct_domain=6,
        group_offset=-1,
        distinct_offset=-1,
        group_raw_min_max=(-1, 1),
        distinct_raw_min_max=(-1, 4),
        distinct_isnull=isnull,
        chunk_rows=2,
    )

    assert result.keys.tolist() == [-1, 1]
    assert result.counts.tolist() == [2, 2]
    assert result.distinct_counts.tolist() == [1, 2]


def test_group_minmax_is_exact_across_chunks(monkeypatch):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    groups = torch.tensor([0, 0, 1, 1, 2, 2, 0], dtype=torch.int32)
    values = torch.tensor([9, 3, 7, 8, 2, 11, 12], dtype=torch.int64)
    selected = torch.tensor([True, True, True, False, True, True, True])

    result = group_minmax_by_encoded_domain(
        groups,
        values,
        lambda start, end: selected[start:end],
        group_domain=3,
    )

    assert result.keys.tolist() == [0, 1, 2]
    assert result.minimums.tolist() == [3, 7, 2]
    assert result.maximums.tolist() == [12, 7, 11]
    assert result.selected_rows == 6
    assert result.state_bytes == 51


def test_group_minmax_accepts_fused_selected_pairs():
    groups = torch.tensor([0, 0, 1, 1, 2], dtype=torch.int32)
    values = torch.tensor([9, 3, 7, 8, 2], dtype=torch.int64)
    selected = torch.tensor([True, False, True, True, True])

    def selected_pairs(start, end):
        mask = selected[start:end]
        return groups[start:end][mask], values[start:end][mask]

    result = group_minmax_by_encoded_domain(
        groups,
        values,
        None,
        selected_pair_source=selected_pairs,
        group_domain=3,
        chunk_rows=2,
    )

    assert result.keys.tolist() == [0, 1, 2]
    assert result.minimums.tolist() == [9, 7, 2]
    assert result.maximums.tolist() == [9, 8, 2]
    assert result.selected_rows == 4


def test_group_minmax_rejects_non_positive_explicit_chunk_size():
    groups = torch.tensor([0], dtype=torch.int32)
    values = torch.tensor([1], dtype=torch.int64)

    with pytest.raises(ValueError, match="chunk_rows must be positive"):
        group_minmax_by_encoded_domain(
            groups,
            values,
            lambda start, end: torch.ones(end - start, dtype=torch.bool),
            group_domain=1,
            chunk_rows=0,
        )


def test_group_minmax_supports_negative_domain_offset():
    groups = torch.tensor([-1, -1, 1], dtype=torch.int32)
    values = torch.tensor([9, 3, 7], dtype=torch.int64)

    result = group_minmax_by_encoded_domain(
        groups,
        values,
        lambda start, end: torch.ones(end - start, dtype=torch.bool),
        group_domain=3,
        group_offset=-1,
        raw_min_max=(-1, 1),
        chunk_rows=2,
    )

    assert result.keys.tolist() == [-1, 1]
    assert result.minimums.tolist() == [3, 7]
    assert result.maximums.tolist() == [9, 7]


def test_group_minmax_decodes_only_requested_value_slices():
    groups = SliceOnlyEncodedTensor(
        torch.tensor([0, 0, 1, 1, 0], dtype=torch.int32)
    )
    values = SliceOnlyEncodedTensor(
        torch.tensor([9, 3, 7, 8, 12], dtype=torch.int64)
    )

    result = group_minmax_by_encoded_domain(
        groups,
        values,
        lambda start, end: torch.ones(end - start, dtype=torch.bool),
        group_domain=2,
        chunk_rows=2,
    )

    assert result.minimums.tolist() == [3, 7]
    assert result.maximums.tolist() == [12, 8]
    assert groups.decoded_slices == [(0, 2), (2, 4), (4, 5)]
    assert values.decoded_slices == [(0, 2), (2, 4), (4, 5)]


def test_encoded_physical_values_does_not_trigger_eager_decode():
    packed = SliceOnlyEncodedTensor(torch.tensor([1, 2], dtype=torch.int64))

    class NumericColumn:
        data = packed

        def get_data(self):
            raise AssertionError("physical value access must not call get_data")

    assert encoded_physical_values(NumericColumn()) is packed


def test_encoded_bounds_scans_packed_values_by_chunk(monkeypatch):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "2")
    packed = SliceOnlyEncodedTensor(
        torch.tensor([5, -1, 7, 3, 4], dtype=torch.int32)
    )

    class EncodedColumn:
        raw_min_max = None

        def get_groupby_raw_min_max(self):
            return None

    assert encoded_bounds(EncodedColumn(), packed) == (-1, 7)
    assert packed.decoded_slices == [(0, 2), (2, 4), (4, 5)]


def test_dense_state_budget_rejects_oversized_plan(monkeypatch):
    monkeypatch.setenv("TCR_DENSE_AGGREGATE_MAX_STATE_BYTES", "16")
    groups = torch.tensor([0], dtype=torch.int32)
    values = torch.tensor([1], dtype=torch.int64)

    with pytest.raises(DomainAggregateNotApplicable, match="budget"):
        group_minmax_by_encoded_domain(
            groups,
            values,
            lambda start, end: torch.ones(end - start, dtype=torch.bool),
            group_domain=2,
        )


def test_configured_domain_cannot_exclude_observed_codes():
    groups = torch.tensor([0, 2], dtype=torch.int32)
    values = torch.tensor([1, 2], dtype=torch.int64)

    with pytest.raises(DomainAggregateNotApplicable, match="cannot address"):
        group_minmax_by_encoded_domain(
            groups,
            values,
            lambda start, end: torch.ones(end - start, dtype=torch.bool),
            group_domain=2,
        )


def test_domain_plan_can_be_disabled(monkeypatch):
    monkeypatch.setenv("TCR_DISABLE_DENSE_DOMAIN_AGGREGATE", "1")
    groups = torch.tensor([0], dtype=torch.int32)
    values = torch.tensor([1], dtype=torch.int64)

    with pytest.raises(DomainAggregateNotApplicable, match="disabled"):
        group_minmax_by_encoded_domain(
            groups,
            values,
            lambda start, end: torch.ones(end - start, dtype=torch.bool),
        )
