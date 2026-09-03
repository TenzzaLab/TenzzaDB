"""Explicit, query-independent aggregate execution policy."""

from __future__ import annotations

import config

def direct_aggregate_enabled() -> bool:
    """Return whether callers explicitly selected direct aggregation."""
    return config.packed_execution_config().aggregate_operator == "direct"


def query_chunk_rows(row_count: int) -> int:
    """Return the explicit memory-bounding chunk size.

    Operator selection is deliberately not consulted here.
    """
    if row_count < 0:
        raise ValueError("row_count must be non-negative")
    if row_count == 0:
        return 1
    configured = config.packed_execution_config().query_chunk_rows
    return min(row_count, configured)
