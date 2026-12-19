# SPDX-License-Identifier: Apache-2.0
"""Stable input contract for all the query generators."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    sql: str
    reference: str | None = None  # Optional, independent formulation of the same answer.
    ordered: bool | tuple[int, ...] = False  # True for total orders, indices for ties.
    error: str | None = None     # Expected DuckDB exception class, e.g. OutOfRangeException.
    require_device: bool = False # Reject reported scalar/projection/sort work on the host.
    strict: bool = True          # A capability boundary may request automatic mode only.
