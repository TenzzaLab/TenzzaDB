"""Thin DuckDB connection driver for whole-query TQEX execution modes."""

from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb


MODE_VALUES = ("duckdb", "auto", "tqex-gpu", "tqex-hybrid")
FUSION_VALUES = ("off", "auto", "required")
MAX_CPU_THREADS = 8
DEFAULT_MEMORY_LIMIT = "6GB"
DEVICE_PATTERN = re.compile(r"^(?:auto|cpu|cuda:\d+)$")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTENSION_PATH = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)


def _extension_path(explicit_path: str | os.PathLike[str] | None) -> Path:
    configured = explicit_path or os.environ.get("TQEX_DUCKDB_EXTENSION")
    if configured:
        candidates = [Path(configured).expanduser()]
    else:
        configured_root = os.environ.get("TQEX_PROJECT_ROOT")
        roots = [PROJECT_ROOT, Path.cwd()]
        if configured_root:
            roots.insert(0, Path(configured_root).expanduser())
        candidates = [
            root
            / "duckdb_extension"
            / "build"
            / "release"
            / "extension"
            / "tqex_planner"
            / "tqex_planner.duckdb_extension"
            for root in roots
        ]
    resolved = [path.resolve() for path in candidates]
    for path in resolved:
        if path.is_file():
            return path
    attempted = ", ".join(str(path) for path in resolved)
    raise FileNotFoundError(
        "TQEX DuckDB extension (tqex_planner.duckdb_extension) is missing. "
        f"Expected at: {attempted}. "
        "Build it with `make build` (or `make -C duckdb_extension`), "
        "or set TQEX_DUCKDB_EXTENSION to an existing build."
    )


@lru_cache(maxsize=1)
def _export_duckdb_symbols():
    # The Linux C++ extension resolves DuckDB symbols against the already loaded
    # Python wheel. Promote that same module, never a second copy of libduckdb.
    import ctypes
    from duckdb import duckdb as native_module

    return ctypes.CDLL(native_module.__file__, mode=os.RTLD_NOLOAD | os.RTLD_GLOBAL)


class TqexConnection:
    """A DuckDB connection configured for one whole-query execution mode."""

    def __init__(self, connection: duckdb.DuckDBPyConnection):
        self._connection = connection

    def execute(self, query: str, parameters: Any = None):
        if parameters is None:
            return self._connection.execute(query)
        return self._connection.execute(query, parameters)

    def status(self) -> dict[str, Any]:
        row = self._connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip((item[0] for item in self._connection.description), row))

    def storage_stats(self) -> dict[str, Any]:
        row = self._connection.execute("SELECT * FROM tqex_storage_stats()").fetchone()
        return dict(zip((item[0] for item in self._connection.description), row))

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
    """Open DuckDB, load TQEX, and select a whole-query execution mode."""

    if mode not in MODE_VALUES:
        raise ValueError(f"mode must be one of {', '.join(MODE_VALUES)}; got {mode!r}")
    fusion = fusion.lower()
    if fusion not in FUSION_VALUES:
        raise ValueError(
            f"fusion must be one of {', '.join(FUSION_VALUES)}; got {fusion!r}"
        )
    device = device.lower()
    if not DEVICE_PATTERN.fullmatch(device):
        raise ValueError(f"device must be auto, cpu, or cuda:N; got {device!r}")
    if mode == "tqex-gpu" and device == "cpu":
        raise ValueError(
            "mode 'tqex-gpu' requires a CUDA/ROCm GPU and cannot use device 'cpu'. "
            "Use `--mode tqex-hybrid --device cpu` for native CPU execution or `--mode auto`."
        )
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or not 1 <= cpu_threads <= MAX_CPU_THREADS:
        raise ValueError(f"cpu_threads must be between 1 and {MAX_CPU_THREADS}; got {cpu_threads!r}")
    if not isinstance(read_only, bool):
        raise ValueError(f"read_only must be a boolean; got {read_only!r}")
    if not isinstance(memory_limit, str) or not re.fullmatch(r"[1-9]\d*(?:KB|MB|GB|TB)", memory_limit.upper()):
        raise ValueError(
            "memory_limit must be a positive DuckDB size such as '6GB'; "
            f"got {memory_limit!r}"
        )
    thread_text = str(cpu_threads)
    os.environ["OMP_NUM_THREADS"] = thread_text
    os.environ["MKL_NUM_THREADS"] = thread_text
    os.environ["TQEX_MAX_CPU_THREADS"] = thread_text
    connection_config = {
        "allow_unsigned_extensions": "true",
        "threads": thread_text,
        "memory_limit": memory_limit.upper(),
    }
    if temp_directory is not None:
        spill_path = Path(temp_directory).expanduser().resolve()
        spill_path.mkdir(parents=True, exist_ok=True)
        connection_config["temp_directory"] = os.fspath(spill_path)
    connection = duckdb.connect(
        os.fspath(database),
        read_only=read_only,
        config=connection_config,
    )
    try:
        quoted_extension = str(_extension_path(extension_path)).replace("'", "''")
        if sys.platform.startswith("linux"):
            _export_duckdb_symbols()
        connection.execute(f"LOAD '{quoted_extension}'")
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute(f"SET tqex_device='{device}'")
        connection.execute(f"SET tqex_required={'true' if require_native else 'false'}")
        connection.execute(f"SET tqex_expression_fusion='{fusion}'")
    except Exception:
        connection.close()
        raise
    return TqexConnection(connection)
