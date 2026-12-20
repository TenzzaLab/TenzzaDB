# SPDX-License-Identifier: Apache-2.0
"""Prepare pure DuckDB answers before any native extension is loaded.

Re-exported from ``verification.core.oracle`` to maintain a single DuckDB Oracle
implementation across all verification pillars.
"""
from __future__ import annotations

from verification.core.oracle import (
    TENZZA_STATUS_COLUMNS,
    TENZZA_STORAGE_STATS_COLUMNS,
    answer,
    one_select,
    prepare,
    read_status,
    read_storage_stats,
)

__all__ = [
    "TENZZA_STATUS_COLUMNS",
    "TENZZA_STORAGE_STATS_COLUMNS",
    "answer",
    "one_select",
    "prepare",
    "read_status",
    "read_storage_stats",
]
