"""Exact direct-addressed aggregation for compact encoded key domains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import config

from src.runtime.aggregate_policy import query_chunk_rows
from src.runtime.bounded_aggregate import (
    merge_unique_counts,
    merge_unique_minmax,
    merge_unique_values,
)

class DomainAggregateNotApplicable(RuntimeError):
    """Raised when a dense-domain physical plan does not fit its resource budget."""


@dataclass(frozen=True)
class DomainMinMaxResult:
    keys: torch.Tensor
    minimums: torch.Tensor
    maximums: torch.Tensor
    selected_rows: int
    state_bytes: int


@dataclass(frozen=True)
class DomainCountDistinctResult:
    keys: torch.Tensor
    counts: torch.Tensor
    distinct_counts: torch.Tensor
    selected_rows: int
    state_bytes: int


@dataclass(frozen=True)
class DomainCountResult:
    keys: torch.Tensor
    counts: torch.Tensor
    selected_rows: int
    state_bytes: int


def domain_aggregate_enabled() -> bool:
    return config.packed_execution_config().dense_domain_aggregate


def _encoded_min_max(codes, raw_min_max=None):
    if raw_min_max is not None:
        return int(raw_min_max[0]), int(raw_min_max[1])
    if codes.numel() == 0:
        return None
    chunk_rows = query_chunk_rows(codes.numel())
    minimum = None
    maximum = None
    for start in range(0, codes.numel(), chunk_rows):
        end = min(codes.numel(), start + chunk_rows)
        values = encoded_slice(codes, start, end)
        chunk_min = int(values.min().item())
        chunk_max = int(values.max().item())
        minimum = chunk_min if minimum is None else min(minimum, chunk_min)
        maximum = chunk_max if maximum is None else max(maximum, chunk_max)
    return minimum, maximum


def encoded_domain_size(
    codes,
    raw_min_max=None,
    *,
    label: str = "group key",
    key_offset: int = 0,
) -> int:
    """Return the addressable size of an encoded key domain."""
    bounds = _encoded_min_max(codes, raw_min_max)
    if bounds is None:
        return 0
    min_code, max_code = bounds
    if min_code < key_offset:
        raise DomainAggregateNotApplicable(
            f"{label} minimum {min_code} is below offset {key_offset}"
        )
    return max_code - key_offset + 1


def _validated_domain_size(
    codes,
    configured_domain: int | None,
    raw_min_max,
    *,
    label: str,
    key_offset: int = 0,
) -> int:
    if configured_domain is not None and raw_min_max is None:
        if configured_domain < 0:
            raise ValueError(f"{label} domain must be non-negative")
        return configured_domain
    observed_domain = encoded_domain_size(
        codes, raw_min_max, label=label, key_offset=key_offset
    )
    if configured_domain is None:
        return observed_domain
    if configured_domain < observed_domain:
        raise DomainAggregateNotApplicable(
            f"{label} domain {configured_domain:,} cannot address observed "
            f"domain {observed_domain:,}"
        )
    return configured_domain


def encoded_equals(column, codes: torch.Tensor, start: int, end: int, value):
    """Compare an encoded column slice without materializing global row ids."""
    if getattr(column, "enum", False):
        code = column._enum_lookup_code(value)
        if code is None:
            return torch.zeros(
                end - start, dtype=torch.bool, device=codes.device
            )
        if hasattr(codes, "equals_slice"):
            result = codes.equals_slice(start, end, code)
        else:
            result = codes[start:end] == code
        isnull = getattr(column, "isnull", None)
        if isnull is not None:
            result &= ~isnull[start:end]
        return result

    row_index = torch.arange(
        start, end, dtype=torch.int64, device=column.device
    )
    return column.apply_index(row_index).eq(value)


def encoded_isin(column, codes, start: int, end: int, values):
    """Compare an encoded column slice with runtime values."""
    values = tuple(values)
    if not values:
        return torch.zeros(
            end - start, dtype=torch.bool, device=codes.device
        )
    result = encoded_equals(column, codes, start, end, values[0])
    for value in values[1:]:
        result |= encoded_equals(column, codes, start, end, value)
    return result


def encoded_physical_codes(column):
    """Return codes in the most compact form supported by the operator."""
    getter = getattr(column, "get_physical_codes_for_groupby", None)
    return getter() if getter is not None else column.get_data_for_groupby()


def encoded_physical_values(column):
    """Return a numeric column's physical representation without eager decode."""
    values = getattr(column, "data", None)
    return values if values is not None else column.get_data()


def encoded_bounds(column, codes=None):
    """Return logical encoded bounds, preferring persisted metadata."""
    getter = getattr(column, "get_groupby_raw_min_max", None)
    if getter is not None:
        bounds = getter()
        if bounds is not None:
            return int(bounds[0]), int(bounds[1])
    bounds = getattr(column, "raw_min_max", None)
    if bounds is not None:
        return int(bounds[0]), int(bounds[1])
    codes = encoded_physical_codes(column) if codes is None else codes
    bounds = _encoded_min_max(codes)
    if bounds is None:
        return 0, 0
    return bounds


def encoded_slice(codes, start: int, end: int) -> torch.Tensor:
    """Decode only the requested logical range of an encoded tensor."""
    decoder = getattr(codes, "decode_slice", None)
    return decoder(start, end) if decoder is not None else codes[start:end]


_encoded_slice = encoded_slice


def take_encoded_group_labels(column, keys: torch.Tensor):
    """Decode only selected group labels from an encoded source column."""
    if getattr(column, "enum", False):
        return column.select_dictionary_codes(keys)

    codes = encoded_physical_codes(column)
    chunk_rows = query_chunk_rows(codes.numel())
    row_ids = []
    for key in keys.to(device=codes.device, dtype=codes.dtype):
        found = None
        for start in range(0, codes.numel(), chunk_rows):
            end = min(codes.numel(), start + chunk_rows)
            if hasattr(codes, "equals_slice"):
                equal = codes.equals_slice(start, end, int(key))
            else:
                equal = codes[start:end] == key
            local = torch.nonzero(equal, as_tuple=True)[0]
            if local.numel() > 0:
                found = start + int(local[0])
                break
        if found is None:
            raise RuntimeError(f"No source row found for group key {int(key)}")
        row_ids.append(found)
    index = torch.tensor(row_ids, dtype=torch.int64, device=codes.device)
    return column.apply_index(index)


def _state_budget(required_bytes: int, operation: str) -> int:
    budget = (
        config.packed_execution_config().dense_aggregate_max_state_bytes
    )
    if required_bytes > budget:
        raise DomainAggregateNotApplicable(
            f"{operation} needs {required_bytes:,} bytes of dense state; "
            f"budget is {budget:,}"
        )
    return required_bytes


def _selected_local_rows(
    selector: Callable[[int, int], torch.Tensor],
    start: int,
    end: int,
) -> torch.Tensor:
    selected = selector(start, end)
    if not isinstance(selected, torch.Tensor) or selected.dtype != torch.bool:
        raise TypeError("chunk selector must return a boolean torch.Tensor")
    if selected.numel() != end - start:
        raise ValueError(
            f"chunk selector returned {selected.numel()} rows, expected {end - start}"
        )
    return torch.nonzero(selected, as_tuple=True)[0]


def _key_slice(key_source, start: int, end: int) -> torch.Tensor:
    values = (
        key_source(start, end)
        if callable(key_source)
        else encoded_slice(key_source, start, end)
    )
    if not isinstance(values, torch.Tensor):
        raise TypeError("chunk key source must return a torch.Tensor")
    if values.numel() != end - start:
        raise ValueError(
            f"chunk key source returned {values.numel()} rows, expected {end - start}"
        )
    return values


def _merge_sparse_counts(
    keys: torch.Tensor | None,
    counts: torch.Tensor | None,
    chunk_keys: torch.Tensor,
    chunk_counts: torch.Tensor,
):
    if keys is None:
        return chunk_keys, chunk_counts
    merged_keys = torch.cat((keys, chunk_keys))
    merged_counts = torch.cat((counts, chunk_counts))
    unique_keys, inverse = torch.unique(
        merged_keys, sorted=False, return_inverse=True
    )
    result_counts = torch.zeros(
        unique_keys.numel(), dtype=torch.int64, device=merged_keys.device
    )
    result_counts.scatter_add_(0, inverse, merged_counts.to(torch.int64))
    return unique_keys, result_counts


def group_count_by_domain(
    row_count: int,
    selector: Callable[[int, int], torch.Tensor] | None,
    key_source,
    *,
    selected_key_source: Callable[[int, int], torch.Tensor] | None = None,
    key_domain: int | None = None,
    key_offset: int = 0,
    chunk_rows: int | None = None,
    device=None,
) -> DomainCountResult:
    """
    Compute exact bounded-memory grouped COUNT over an integer key.

    ``selector`` and ``key_source`` are evaluated one logical range at a time.
    ``key_source`` may be a tensor-like packed physical column or a callable
    returning a derived key for the requested range. Alternatively,
    ``selected_key_source`` may fuse filtering and key derivation and return
    only selected keys for each range. A known finite domain uses
    direct-addressed state; otherwise exact sparse chunk results are merged.
    """
    if row_count < 0:
        raise ValueError("row_count must be non-negative")
    if key_domain is not None and key_domain < 0:
        raise ValueError("key_domain must be non-negative")
    if key_domain == 0 and row_count != 0:
        raise ValueError("zero key domain is valid only for an empty input")
    if selected_key_source is not None and (
        selector is not None or key_source is not None
    ):
        raise ValueError(
            "selected_key_source is mutually exclusive with selector/key_source"
        )
    if selected_key_source is None and key_source is None:
        raise ValueError("key_source or selected_key_source is required")
    if device is None:
        device = getattr(key_source, "device", None)
    if device is None:
        raise ValueError("device is required for callable key sources")
    if (
        selected_key_source is None
        and not callable(key_source)
        and key_source.numel() != row_count
    ):
        raise ValueError("key source length must match row_count")

    if key_domain is not None:
        state_bytes = _state_budget(
            key_domain * torch.empty((), dtype=torch.int64).element_size(),
            "grouped COUNT",
        )
        counts = torch.zeros(
            key_domain, dtype=torch.int64, device=device
        )
        sparse_keys = None
        sparse_counts = None
    else:
        state_bytes = 0
        counts = None
        sparse_keys = None
        sparse_counts = None

    chunk_rows = (
        query_chunk_rows(row_count)
        if chunk_rows is None
        else int(chunk_rows)
    )
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    selected_rows = 0

    for start in range(0, row_count, chunk_rows):
        end = min(row_count, start + chunk_rows)
        if selected_key_source is not None:
            values = selected_key_source(start, end)
            if not isinstance(values, torch.Tensor):
                raise TypeError(
                    "selected key source must return a torch.Tensor"
                )
            if values.dim() != 1:
                raise ValueError(
                    "selected key source must return a one-dimensional tensor"
                )
            if values.numel() > end - start:
                raise ValueError(
                    "selected key source returned more keys than input rows"
                )
            selected_rows += values.numel()
            local = None
        elif selector is None:
            local = None
            selected_rows += end - start
            values = _key_slice(key_source, start, end)
        else:
            local = _selected_local_rows(selector, start, end)
            selected_rows += int(local.numel())
            if local.numel() == 0:
                continue
            values = _key_slice(key_source, start, end)
        if local is not None and local.numel() == 0:
            continue
        if local is not None:
            values = values.index_select(0, local)
        values = values.to(torch.int64)
        if key_domain is not None:
            normalized = values - key_offset
            chunk_counts = torch.bincount(
                normalized, minlength=key_domain
            )
            if chunk_counts.numel() != key_domain:
                raise DomainAggregateNotApplicable(
                    "group key falls outside the configured domain"
                )
            counts.add_(chunk_counts)
        else:
            chunk_keys, chunk_counts = torch.unique(
                values, sorted=False, return_counts=True
            )
            sparse_keys, sparse_counts = _merge_sparse_counts(
                sparse_keys,
                sparse_counts,
                chunk_keys.to(torch.int64),
                chunk_counts.to(torch.int64),
            )
            state_bytes = _state_budget(
                sparse_keys.numel() * sparse_keys.element_size()
                + sparse_counts.numel() * sparse_counts.element_size(),
                "sparse grouped COUNT",
            )

    if key_domain is not None:
        present = counts > 0
        keys = (
            torch.nonzero(present, as_tuple=True)[0].to(torch.int64)
            + key_offset
        )
        result_counts = counts[present]
    elif sparse_keys is None:
        keys = torch.empty(0, dtype=torch.int64, device=device)
        result_counts = torch.empty(0, dtype=torch.int64, device=device)
    else:
        keys = sparse_keys
        result_counts = sparse_counts
        state_bytes = (
            keys.numel() * keys.element_size()
            + result_counts.numel() * result_counts.element_size()
        )

    return DomainCountResult(
        keys=keys,
        counts=result_counts,
        selected_rows=selected_rows,
        state_bytes=state_bytes,
    )


def group_minmax_by_encoded_domain(
    group_codes,
    values,
    selector: Callable[[int, int], torch.Tensor] | None,
    *,
    selected_pair_source: Callable[
        [int, int], tuple[torch.Tensor, torch.Tensor]
    ] | None = None,
    group_domain: int | None = None,
    group_offset: int = 0,
    raw_min_max=None,
    need_min: bool = True,
    need_max: bool = True,
    chunk_rows: int | None = None,
) -> DomainMinMaxResult:
    """Compute exact grouped MIN/MAX with direct-addressed reduction state.

    ``selected_pair_source`` may fuse filtering with physical key/value
    derivation. It returns only selected keys and values for each input range.
    """
    if not domain_aggregate_enabled():
        raise DomainAggregateNotApplicable(
            "dense-domain aggregation is disabled"
        )
    if not need_min and not need_max:
        raise ValueError("at least one of need_min or need_max must be true")
    if group_codes.numel() != values.numel():
        raise ValueError("group codes and values must have the same length")
    if group_codes.device != values.device:
        raise ValueError("group codes and values must be on the same device")
    if selected_pair_source is not None and selector is not None:
        raise ValueError(
            "selected_pair_source is mutually exclusive with selector"
        )
    if selected_pair_source is None and selector is None:
        raise ValueError("selector or selected_pair_source is required")
    group_domain = _validated_domain_size(
        group_codes,
        group_domain,
        raw_min_max,
        label="group key",
        key_offset=group_offset,
    )
    if group_domain < 1:
        empty = torch.empty(
            0, dtype=torch.int64, device=group_codes.device
        )
        return DomainMinMaxResult(empty, empty, empty, 0, 0)

    state_bytes = _state_budget(
        group_domain
        * (
            1
            + (torch.empty((), dtype=torch.int64).element_size() if need_min else 0)
            + (torch.empty((), dtype=torch.int64).element_size() if need_max else 0)
        ),
        "grouped MIN/MAX",
    )
    info = torch.iinfo(torch.int64)
    minimums = (
        torch.full(
            (group_domain,), info.max, dtype=torch.int64,
            device=group_codes.device,
        )
        if need_min else None
    )
    maximums = (
        torch.full(
            (group_domain,), info.min, dtype=torch.int64,
            device=group_codes.device,
        )
        if need_max else None
    )
    present = torch.zeros(
        group_domain, dtype=torch.bool, device=group_codes.device
    )

    chunk_rows = (
        query_chunk_rows(group_codes.numel())
        if chunk_rows is None
        else int(chunk_rows)
    )
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    selected_rows = 0
    for start in range(0, group_codes.numel(), chunk_rows):
        end = min(group_codes.numel(), start + chunk_rows)
        if selected_pair_source is not None:
            pair = selected_pair_source(start, end)
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(
                    "selected_pair_source must return a (keys, values) tuple"
                )
            keys, chunk_values = pair
            if not isinstance(keys, torch.Tensor) or not isinstance(
                chunk_values, torch.Tensor
            ):
                raise TypeError(
                    "selected_pair_source must return torch tensors"
                )
            if keys.dim() != 1 or chunk_values.dim() != 1:
                raise ValueError("selected keys and values must be one-dimensional")
            if keys.numel() != chunk_values.numel():
                raise ValueError(
                    "selected keys and values must have the same length"
                )
            if keys.numel() > end - start:
                raise ValueError(
                    "selected_pair_source returned more rows than input"
                )
            selected_rows += int(keys.numel())
            keys = keys.to(torch.int64) - group_offset
            chunk_values = chunk_values.to(torch.int64)
        else:
            local = _selected_local_rows(selector, start, end)
            selected_rows += int(local.numel())
            if local.numel() == 0:
                continue
            keys = _encoded_slice(
                group_codes, start, end
            ).index_select(0, local).to(torch.int64) - group_offset
            chunk_values = _encoded_slice(
                values, start, end
            ).index_select(0, local).to(torch.int64)
        if keys.numel() == 0:
            continue
        if keys.numel() and (
            int(keys.min().item()) < 0 or int(keys.max().item()) >= group_domain
        ):
            raise DomainAggregateNotApplicable(
                "configured domain cannot address group key"
            )
        if minimums is not None:
            minimums.scatter_reduce_(
                0, keys, chunk_values, reduce="amin", include_self=True
            )
        if maximums is not None:
            maximums.scatter_reduce_(
                0, keys, chunk_values, reduce="amax", include_self=True
            )
        present.index_fill_(0, keys, True)

    normalized_keys = torch.nonzero(present, as_tuple=True)[0].to(torch.int64)
    keys = normalized_keys + group_offset
    empty = torch.empty(0, dtype=torch.int64, device=group_codes.device)
    return DomainMinMaxResult(
        keys=keys,
        minimums=(
            minimums.index_select(0, normalized_keys)
            if minimums is not None else empty
        ),
        maximums=(
            maximums.index_select(0, normalized_keys)
            if maximums is not None else empty
        ),
        selected_rows=selected_rows,
        state_bytes=state_bytes,
    )


def group_count_distinct_by_encoded_domain(
    group_codes,
    distinct_codes,
    selector: Callable[[int, int], torch.Tensor] | None,
    *,
    selected_pair_source: Callable[
        [int, int],
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    ] | None = None,
    group_domain: int | None = None,
    distinct_domain: int | None = None,
    group_offset: int = 0,
    distinct_offset: int = 0,
    group_raw_min_max=None,
    distinct_raw_min_max=None,
    distinct_isnull: torch.Tensor | None = None,
    chunk_rows: int | None = None,
) -> DomainCountDistinctResult:
    """Compute exact grouped COUNT(*) and COUNT(DISTINCT key).

    ``selected_pair_source`` may return selected group keys, distinct keys,
    and an optional validity mask without materializing global row ids.
    """
    if not domain_aggregate_enabled():
        raise DomainAggregateNotApplicable(
            "dense-domain aggregation is disabled"
        )
    if group_codes.numel() != distinct_codes.numel():
        raise ValueError("group and distinct codes must have the same length")
    if distinct_isnull is not None and distinct_isnull.numel() != group_codes.numel():
        raise ValueError("distinct null mask must match the encoded columns")
    if group_codes.device != distinct_codes.device:
        raise ValueError(
            "group and distinct codes must be on the same device"
        )
    if distinct_isnull is not None and distinct_isnull.device != group_codes.device:
        raise ValueError(
            "distinct null mask must be on the encoded columns' device"
        )
    if selected_pair_source is not None and selector is not None:
        raise ValueError(
            "selected_pair_source is mutually exclusive with selector"
        )
    if selected_pair_source is None and selector is None:
        raise ValueError("selector or selected_pair_source is required")
    if selected_pair_source is not None and distinct_isnull is not None:
        raise ValueError(
            "selected_pair_source must carry its own distinct validity mask"
        )
    group_domain = _validated_domain_size(
        group_codes,
        group_domain,
        group_raw_min_max,
        label="group key",
        key_offset=group_offset,
    )
    distinct_domain = _validated_domain_size(
        distinct_codes,
        distinct_domain,
        distinct_raw_min_max,
        label="distinct key",
        key_offset=distinct_offset,
    )
    if group_domain < 1 or distinct_domain < 1:
        empty = torch.empty(
            0, dtype=torch.int64, device=group_codes.device
        )
        return DomainCountDistinctResult(empty, empty, empty, 0, 0)

    pair_domain = group_domain * distinct_domain
    state_bytes = _state_budget(
        pair_domain + group_domain * torch.empty(
            (), dtype=torch.int64
        ).element_size(),
        "grouped COUNT DISTINCT",
    )
    counts = torch.zeros(
        group_domain, dtype=torch.int64, device=group_codes.device
    )
    seen = torch.zeros(
        pair_domain, dtype=torch.bool, device=group_codes.device
    )

    chunk_rows = (
        query_chunk_rows(group_codes.numel())
        if chunk_rows is None
        else int(chunk_rows)
    )
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    selected_rows = 0
    for start in range(0, group_codes.numel(), chunk_rows):
        end = min(group_codes.numel(), start + chunk_rows)
        if selected_pair_source is not None:
            pair = selected_pair_source(start, end)
            if not isinstance(pair, tuple) or len(pair) not in {2, 3}:
                raise TypeError(
                    "selected_pair_source must return (groups, distinct[, valid])"
                )
            chunk_groups, chunk_distinct = pair[:2]
            valid = pair[2] if len(pair) == 3 else None
            if not isinstance(chunk_groups, torch.Tensor) or not isinstance(
                chunk_distinct, torch.Tensor
            ):
                raise TypeError(
                    "selected_pair_source must return torch tensors"
                )
            if chunk_groups.dim() != 1 or chunk_distinct.dim() != 1:
                raise ValueError("selected pair tensors must be one-dimensional")
            if chunk_groups.numel() != chunk_distinct.numel():
                raise ValueError(
                    "selected group and distinct keys must have the same length"
                )
            if chunk_groups.numel() > end - start:
                raise ValueError(
                    "selected_pair_source returned more rows than input"
                )
            if valid is not None and (
                not isinstance(valid, torch.Tensor)
                or valid.dtype != torch.bool
                or valid.dim() != 1
                or valid.numel() != chunk_groups.numel()
            ):
                raise ValueError(
                    "selected distinct validity must be a matching boolean tensor"
                )
            selected_rows += int(chunk_groups.numel())
            chunk_groups = chunk_groups.to(torch.int64) - group_offset
            chunk_distinct = chunk_distinct.to(torch.int64) - distinct_offset
        else:
            local = _selected_local_rows(selector, start, end)
            selected_rows += int(local.numel())
            if local.numel() == 0:
                continue
            chunk_groups = _encoded_slice(
                group_codes, start, end
            ).index_select(0, local).to(torch.int64) - group_offset
            chunk_distinct = _encoded_slice(
                distinct_codes, start, end
            ).index_select(0, local).to(torch.int64) - distinct_offset
            valid = (
                ~distinct_isnull[start:end].index_select(0, local)
                if distinct_isnull is not None
                else None
            )
        if chunk_groups.numel() == 0:
            continue
        if chunk_groups.numel() and (
            int(chunk_groups.min().item()) < 0
            or int(chunk_groups.max().item()) >= group_domain
        ):
            raise DomainAggregateNotApplicable(
                "configured domain cannot address group key"
            )
        counts.add_(
            torch.bincount(chunk_groups, minlength=group_domain)
        )

        if valid is not None:
            chunk_groups = chunk_groups[valid]
            chunk_distinct = chunk_distinct[valid]
        if chunk_distinct.numel() == 0:
            continue
        if (
            int(chunk_distinct.min().item()) < 0
            or int(chunk_distinct.max().item()) >= distinct_domain
        ):
            raise DomainAggregateNotApplicable(
                "configured domain cannot address distinct key"
            )
        pair_keys = chunk_groups * distinct_domain + chunk_distinct
        seen.index_fill_(0, pair_keys, True)

    distinct_counts = seen.view(
        group_domain, distinct_domain
    ).sum(dim=1, dtype=torch.int64)
    normalized_keys = torch.nonzero(counts, as_tuple=True)[0].to(torch.int64)
    keys = normalized_keys + group_offset
    return DomainCountDistinctResult(
        keys=keys,
        counts=counts.index_select(0, normalized_keys),
        distinct_counts=distinct_counts.index_select(0, normalized_keys),
        selected_rows=selected_rows,
        state_bytes=state_bytes,
    )


def group_count_distinct_by_sparse_pairs(
    row_count: int,
    selected_pair_source: Callable[
        [int, int],
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    ],
    *,
    group_domain: int,
    distinct_domain: int,
    chunk_rows: int | None = None,
) -> DomainCountDistinctResult:
    """Compute exact COUNT(*) and COUNT(DISTINCT) from observed pairs only."""
    if row_count < 0:
        raise ValueError("row_count must be non-negative")
    if group_domain < 1 or distinct_domain < 1:
        raise ValueError("sparse pair domains must be positive")
    if group_domain * distinct_domain > torch.iinfo(torch.int64).max:
        raise DomainAggregateNotApplicable(
            "grouped COUNT DISTINCT pair encoding exceeds int64"
        )
    chunk_rows = query_chunk_rows(row_count) if chunk_rows is None else int(chunk_rows)
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")

    count_keys = None
    counts = None
    unique_pairs = None
    selected_rows = 0
    device = None
    for start in range(0, row_count, chunk_rows):
        end = min(row_count, start + chunk_rows)
        pair = selected_pair_source(start, end)
        if not isinstance(pair, tuple) or len(pair) not in {2, 3}:
            raise TypeError(
                "selected_pair_source must return (groups, distinct[, valid])"
            )
        groups, distinct = pair[:2]
        valid = pair[2] if len(pair) == 3 else None
        if (
            not isinstance(groups, torch.Tensor)
            or not isinstance(distinct, torch.Tensor)
            or groups.dim() != 1
            or distinct.dim() != 1
            or groups.numel() != distinct.numel()
            or groups.numel() > end - start
        ):
            raise ValueError("selected sparse pair tensors are invalid")
        if valid is not None and (
            not isinstance(valid, torch.Tensor)
            or valid.dtype != torch.bool
            or valid.dim() != 1
            or valid.numel() != groups.numel()
        ):
            raise ValueError("selected distinct validity mask is invalid")
        device = groups.device
        groups = groups.to(torch.int64)
        distinct = distinct.to(torch.int64)
        selected_rows += int(groups.numel())
        if groups.numel() == 0:
            continue
        if int(groups.min().item()) < 0 or int(groups.max().item()) >= group_domain:
            raise DomainAggregateNotApplicable(
                "configured domain cannot address sparse group key"
            )
        chunk_keys, chunk_counts = torch.unique(
            groups, sorted=False, return_counts=True
        )
        count_keys, counts = merge_unique_counts(
            count_keys, counts, chunk_keys, chunk_counts
        )
        if valid is not None:
            groups = groups[valid]
            distinct = distinct[valid]
        if distinct.numel() == 0:
            continue
        if (
            int(distinct.min().item()) < 0
            or int(distinct.max().item()) >= distinct_domain
        ):
            raise DomainAggregateNotApplicable(
                "configured domain cannot address sparse distinct key"
            )
        unique_pairs = merge_unique_values(
            unique_pairs, groups * distinct_domain + distinct
        )
        pair_bytes = 0 if unique_pairs is None else unique_pairs.numel() * 8
        count_bytes = 0 if count_keys is None else count_keys.numel() * 16
        _state_budget(pair_bytes + count_bytes, "sparse grouped COUNT DISTINCT")

    if count_keys is None:
        device = "cpu" if device is None else device
        empty = torch.empty(0, dtype=torch.int64, device=device)
        return DomainCountDistinctResult(empty, empty, empty, selected_rows, 0)

    order = torch.argsort(count_keys)
    keys = count_keys.index_select(0, order)
    counts = counts.index_select(0, order)
    distinct_counts = torch.zeros_like(counts)
    if unique_pairs is not None and unique_pairs.numel() > 0:
        pair_groups = torch.div(
            unique_pairs, distinct_domain, rounding_mode="floor"
        )
        distinct_keys, per_group = torch.unique(
            pair_groups, sorted=True, return_counts=True
        )
        positions = torch.searchsorted(keys, distinct_keys)
        distinct_counts.index_copy_(0, positions, per_group.to(torch.int64))
    state_bytes = keys.numel() * 16 + (
        0 if unique_pairs is None else unique_pairs.numel() * 8
    )
    return DomainCountDistinctResult(
        keys, counts, distinct_counts, selected_rows, state_bytes
    )


def group_minmax_by_sparse_keys(
    row_count: int,
    selected_pair_source: Callable[
        [int, int], tuple[torch.Tensor, torch.Tensor]
    ],
    *,
    chunk_rows: int | None = None,
) -> DomainMinMaxResult:
    """Compute exact grouped MIN/MAX with state proportional to observed keys."""
    if row_count < 0:
        raise ValueError("row_count must be non-negative")
    chunk_rows = query_chunk_rows(row_count) if chunk_rows is None else int(chunk_rows)
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    keys = minimums = maximums = None
    selected_rows = 0
    device = None
    for start in range(0, row_count, chunk_rows):
        end = min(row_count, start + chunk_rows)
        pair = selected_pair_source(start, end)
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not isinstance(pair[0], torch.Tensor)
            or not isinstance(pair[1], torch.Tensor)
            or pair[0].dim() != 1
            or pair[1].dim() != 1
            or pair[0].numel() != pair[1].numel()
            or pair[0].numel() > end - start
        ):
            raise ValueError("selected sparse MIN/MAX pair tensors are invalid")
        chunk_keys, chunk_values = pair
        device = chunk_keys.device
        selected_rows += int(chunk_keys.numel())
        keys, minimums, maximums = merge_unique_minmax(
            keys, minimums, maximums, chunk_keys, chunk_values
        )
        state_bytes = 0 if keys is None else keys.numel() * 24
        _state_budget(state_bytes, "sparse grouped MIN/MAX")

    if keys is None:
        device = "cpu" if device is None else device
        empty = torch.empty(0, dtype=torch.int64, device=device)
        return DomainMinMaxResult(empty, empty, empty, selected_rows, 0)
    order = torch.argsort(keys)
    keys = keys.index_select(0, order)
    minimums = minimums.index_select(0, order)
    maximums = maximums.index_select(0, order)
    return DomainMinMaxResult(
        keys, minimums, maximums, selected_rows, keys.numel() * 24
    )
