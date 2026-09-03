import torch


MAX_DENSE_COUNT_BINS = 1_000_000


def add_dense_counts(
    accumulated: torch.Tensor | None,
    values: torch.Tensor,
    domain: int,
) -> torch.Tensor:
    """Accumulate exact counts for a known non-negative dense key domain."""
    if domain < 1:
        raise ValueError(f'dense count domain must be positive, got {domain}')
    if accumulated is None:
        accumulated = torch.zeros(domain, dtype=torch.int64, device=values.device)
    elif accumulated.numel() != domain:
        raise ValueError(
            f'dense count accumulator has {accumulated.numel()} bins, expected {domain}'
        )
    if values.numel() == 0:
        return accumulated

    chunk_counts = torch.bincount(values.to(torch.int64), minlength=domain)
    if chunk_counts.numel() != domain:
        raise ValueError('dense count value is outside the configured domain')
    accumulated.add_(chunk_counts)
    return accumulated


def nonzero_dense_counts(
    counts: torch.Tensor,
    offset: torch.Tensor | int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact sparse keys/counts from a dense count accumulator."""
    present = counts > 0
    keys = torch.nonzero(present, as_tuple=True)[0].to(torch.int64)
    if isinstance(offset, torch.Tensor):
        keys = keys + offset.to(dtype=torch.int64, device=keys.device)
    else:
        keys = keys + int(offset)
    return keys, counts[present]


def merge_unique_values(
    accumulated: torch.Tensor | None,
    values: torch.Tensor,
) -> torch.Tensor:
    """Merge exact unique values while retaining only distinct state."""
    if values.numel() == 0:
        if accumulated is None:
            return values.to(torch.int64)
        return accumulated
    values = values.to(torch.int64)
    if accumulated is None or accumulated.numel() == 0:
        return torch.unique(values, sorted=False)
    return torch.unique(torch.cat((accumulated, values)), sorted=False)


def merge_unique_counts(
    accumulated_keys: torch.Tensor | None,
    accumulated_counts: torch.Tensor | None,
    keys: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge exact per-chunk unique counts without retaining row-sized tensors."""
    if keys.numel() == 0:
        if accumulated_keys is None:
            return keys.to(torch.int64), counts.to(torch.int64)
        return accumulated_keys, accumulated_counts

    keys = keys.to(torch.int64)
    counts = counts.to(torch.int64)
    if accumulated_keys is None or accumulated_keys.numel() == 0:
        return keys, counts

    combined_keys = torch.cat((accumulated_keys, keys))
    combined_counts = torch.cat((accumulated_counts, counts))
    unique_keys, inverse = torch.unique(combined_keys, sorted=False, return_inverse=True)
    merged_counts = torch.zeros(
        unique_keys.numel(), dtype=torch.int64, device=unique_keys.device
    )
    merged_counts.scatter_add_(0, inverse, combined_counts)
    return unique_keys, merged_counts


def accumulate_domain_counts(
    accumulated_keys: torch.Tensor | None,
    accumulated_counts: torch.Tensor | None,
    values: torch.Tensor,
    domain: int,
    offset: torch.Tensor | int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Accumulate exact counts, using dense bins only for a bounded domain."""
    if domain <= MAX_DENSE_COUNT_BINS:
        return None, add_dense_counts(accumulated_counts, values - offset, domain)
    chunk_keys, chunk_counts = torch.unique(
        values, sorted=False, return_counts=True
    )
    return merge_unique_counts(
        accumulated_keys, accumulated_counts, chunk_keys, chunk_counts
    )


def finish_domain_counts(
    accumulated_keys: torch.Tensor | None,
    accumulated_counts: torch.Tensor | None,
    domain: int,
    device: torch.device | str,
    offset: torch.Tensor | int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finalize an adaptive exact count accumulator as sparse keys/counts."""
    if domain <= MAX_DENSE_COUNT_BINS:
        if accumulated_counts is None:
            accumulated_counts = torch.zeros(
                domain, dtype=torch.int64, device=device
            )
        return nonzero_dense_counts(accumulated_counts, offset)
    if accumulated_keys is None:
        empty = torch.empty(0, dtype=torch.int64, device=device)
        return empty, empty
    return accumulated_keys, accumulated_counts


def merge_unique_minmax(
    accumulated_keys: torch.Tensor | None,
    accumulated_mins: torch.Tensor | None,
    accumulated_maxs: torch.Tensor | None,
    keys: torch.Tensor,
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge exact minimum and maximum values for integer grouping keys."""
    keys = keys.to(torch.int64)
    values = values.to(torch.int64)
    if keys.numel() == 0:
        if accumulated_keys is None:
            empty = values.new_empty(0)
            return keys, empty, empty
        return accumulated_keys, accumulated_mins, accumulated_maxs

    unique_keys, inverse = torch.unique(keys, sorted=False, return_inverse=True)
    info = torch.iinfo(values.dtype)
    mins = torch.full(
        (unique_keys.numel(),), info.max, dtype=values.dtype, device=values.device
    )
    maxs = torch.full(
        (unique_keys.numel(),), info.min, dtype=values.dtype, device=values.device
    )
    mins.scatter_reduce_(0, inverse, values, reduce='amin', include_self=True)
    maxs.scatter_reduce_(0, inverse, values, reduce='amax', include_self=True)

    if accumulated_keys is None or accumulated_keys.numel() == 0:
        return unique_keys, mins, maxs

    combined_keys = torch.cat((accumulated_keys.to(torch.int64), unique_keys))
    combined_mins = torch.cat((accumulated_mins.to(torch.int64), mins))
    combined_maxs = torch.cat((accumulated_maxs.to(torch.int64), maxs))
    merged_keys, merged_inverse = torch.unique(
        combined_keys, sorted=False, return_inverse=True
    )
    merged_mins = torch.full(
        (merged_keys.numel(),), info.max, dtype=torch.int64, device=keys.device
    )
    merged_maxs = torch.full(
        (merged_keys.numel(),), info.min, dtype=torch.int64, device=keys.device
    )
    merged_mins.scatter_reduce_(
        0, merged_inverse, combined_mins, reduce='amin', include_self=True
    )
    merged_maxs.scatter_reduce_(
        0, merged_inverse, combined_maxs, reduce='amax', include_self=True
    )
    return merged_keys, merged_mins, merged_maxs
