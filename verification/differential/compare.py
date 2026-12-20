# SPDX-License-Identifier: Apache-2.0
"""Typed results with bag, total-order and ordered peer-group semantics.

Re-exported from ``verification.core.compare`` to maintain a single comparator
implementation across all verification pillars.
"""
from __future__ import annotations

from verification.core.compare import (
    compare,
    compare_rows,
    digest,
    encode,
    fetch,
    same_value,
)

__all__ = [
    "compare",
    "compare_rows",
    "digest",
    "encode",
    "fetch",
    "same_value",
]
