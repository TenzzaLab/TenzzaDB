"""Backwards-compatibility shim for the legacy ``tqex`` namespace.

New code should prefer ``import tenzza`` (``tenzza.enable()``, ``tenzza.connect()``,
``tenzza.load()``, ``tenzza.status()``, ``tenzza.pin()``, ``tenzza.unpin()``).
"""

from tenzza import disable, enable, is_enabled, load, pin, status, storage_stats, unpin
from .connection import (
    DEFAULT_MEMORY_LIMIT,
    DEVICE_PATTERN,
    MAX_CPU_THREADS,
    MODE_VALUES,
    TqexConnection,
    connect,
)

__all__ = [
    "DEFAULT_MEMORY_LIMIT",
    "DEVICE_PATTERN",
    "MAX_CPU_THREADS",
    "MODE_VALUES",
    "TqexConnection",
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
