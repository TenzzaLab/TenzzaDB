"""Thin backwards-compatibility DuckDB connection driver for TQEX."""

from __future__ import annotations

import os
from typing import Any, Sequence

import duckdb

from tenzza.connection import (
    DEFAULT_EXTENSION_PATH,
    DEFAULT_MEMORY_LIMIT,
    DEVICE_PATTERN,
    FUSION_VALUES,
    MAX_CPU_THREADS,
    MODE_VALUES,
    PROJECT_ROOT,
    _export_duckdb_symbols,
    _extension_path,
    connect as _tenzza_connect,
    pin as _tenzza_pin,
    status as _tenzza_status,
    storage_stats as _tenzza_storage_stats,
    unpin as _tenzza_unpin,
)


class TqexConnection:
    """Backwards-compatible DuckDB connection wrapper preserving raw ``tqex`` telemetry."""

    def __init__(self, connection: duckdb.DuckDBPyConnection):
        self._connection = connection

    def execute(self, query: str, parameters: Any = None):
        if parameters is None:
            return self._connection.execute(query)
        return self._connection.execute(query, parameters)

    def status(self) -> dict[str, Any]:
        return _tenzza_status(self._connection, normalize_engine=False)

    def storage_stats(self) -> dict[str, Any]:
        return _tenzza_storage_stats(self._connection)

    def pin(self, table: str, columns: Sequence[str] | None = None) -> dict[str, Any]:
        return _tenzza_pin(self._connection, table, columns=columns)

    def unpin(self, table: str, columns: Sequence[str] | None = None) -> dict[str, Any]:
        return _tenzza_unpin(self._connection, table, columns=columns)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "TqexConnection":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __getattr__(self, name: str):
        return getattr(self._connection, name)


def connect(
    database: str | os.PathLike[str] = ":memory:",
    *,
    mode: str = "auto",
    device: str = "auto",
    require_native: bool = False,
    fusion: str = "auto",
    cpu_threads: int = MAX_CPU_THREADS,
    read_only: bool = False,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    temp_directory: str | os.PathLike[str] | None = None,
    extension_path: str | os.PathLike[str] | None = None,
) -> TqexConnection:
    """Open DuckDB, load TenzzaDB/TQEX, and return a backwards-compatible TqexConnection."""

    connection = _tenzza_connect(
        database,
        mode=mode,
        device=device,
        require_native=require_native,
        fusion=fusion,
        cpu_threads=cpu_threads,
        read_only=read_only,
        memory_limit=memory_limit,
        temp_directory=temp_directory,
        extension_path=extension_path,
        _legacy_hint=True,
    )
    return TqexConnection(connection)


__all__ = [
    "DEFAULT_EXTENSION_PATH",
    "DEFAULT_MEMORY_LIMIT",
    "DEVICE_PATTERN",
    "FUSION_VALUES",
    "MAX_CPU_THREADS",
    "MODE_VALUES",
    "PROJECT_ROOT",
    "TqexConnection",
    "_export_duckdb_symbols",
    "_extension_path",
    "connect",
]
