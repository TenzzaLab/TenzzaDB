"""Public DuckDB-first Python API for TenzzaDB."""

from .connection import (
    DEFAULT_MEMORY_LIMIT,
    DEVICE_PATTERN,
    FUSION_VALUES,
    MAX_CPU_THREADS,
    MODE_VALUES,
    PUBLIC_MODE_VALUES,
    connect,
    disable,
    enable,
    is_enabled,
    load,
    pin,
    status,
    storage_stats,
    unpin,
)

__all__ = [
    "DEFAULT_MEMORY_LIMIT",
    "DEVICE_PATTERN",
    "FUSION_VALUES",
    "MAX_CPU_THREADS",
    "MODE_VALUES",
    "PUBLIC_MODE_VALUES",
    "connect",
    "disable",
    "enable",
    "is_enabled",
    "load",
    "pin",
    "status",
    "storage_stats",
    "unpin",
]
