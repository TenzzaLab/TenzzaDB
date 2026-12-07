"""DuckDB-first connection integration, telemetry, and GPU VRAM pinning for TenzzaDB."""

from __future__ import annotations

import os
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

import duckdb


PUBLIC_MODE_VALUES = ("auto", "gpu", "hybrid", "duckdb")
MODE_VALUES = ("duckdb", "auto", "gpu", "hybrid", "tqex-gpu", "tqex-hybrid")
_MODE_TO_CANONICAL = {
    "duckdb": "duckdb",
    "auto": "auto",
    "gpu": "tqex-gpu",
    "tqex-gpu": "tqex-gpu",
    "hybrid": "tqex-hybrid",
    "tqex-hybrid": "tqex-hybrid",
}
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

_ENABLE_LOCK = threading.RLock()
_LOAD_LOCK = threading.RLock()
_ORIG_DUCKDB_CONNECT: Callable[..., duckdb.DuckDBPyConnection] | None = None
_ENABLED = False
_ENABLE_DEFAULTS: dict[str, Any] = {}


def _extension_path(explicit_path: str | os.PathLike[str] | None) -> Path:
    configured = (
        explicit_path
        or os.environ.get("TENZZA_DUCKDB_EXTENSION")
        or os.environ.get("TQEX_DUCKDB_EXTENSION")
    )
    if configured:
        candidates = [Path(configured).expanduser()]
    else:
        configured_root = (
            os.environ.get("TENZZA_PROJECT_ROOT") or os.environ.get("TQEX_PROJECT_ROOT")
        )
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


def normalize_mode(mode: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"mode must be one of {', '.join(MODE_VALUES)}; got {mode!r}")
    normalized = mode.strip().lower()
    canonical = _MODE_TO_CANONICAL.get(normalized)
    if canonical is None:
        raise ValueError(f"mode must be one of {', '.join(MODE_VALUES)}; got {mode!r}")
    return canonical


def _validate_runtime_options(
    *,
    mode: str,
    device: str,
    fusion: str,
    legacy_hint: bool = False,
) -> tuple[str, str, str]:
    canonical_mode = normalize_mode(mode)
    if not isinstance(fusion, str) or fusion.lower() not in FUSION_VALUES:
        raise ValueError(
            f"fusion must be one of {', '.join(FUSION_VALUES)}; got {fusion!r}"
        )
    fusion_norm = fusion.lower()
    if not isinstance(device, str) or not DEVICE_PATTERN.fullmatch(device.lower()):
        raise ValueError(f"device must be auto, cpu, or cuda:N; got {device!r}")
    device_norm = device.lower()
    if canonical_mode == "tqex-gpu" and device_norm == "cpu":
        if legacy_hint:
            raise ValueError(
                "mode 'tqex-gpu' requires a CUDA/ROCm GPU and cannot use device 'cpu'. "
                "Use `--mode tqex-hybrid --device cpu` for native CPU execution or `--mode auto`."
            )
        raise ValueError(
            f"mode {mode!r} requires a CUDA/ROCm GPU and cannot use device 'cpu'. "
            "Use `--mode hybrid --device cpu` for native CPU execution or `--mode auto`."
        )
    return canonical_mode, device_norm, fusion_norm


def _validate_connection_limits(
    *,
    cpu_threads: int,
    read_only: bool,
    memory_limit: str | None,
) -> tuple[str, str | None]:
    if (
        isinstance(cpu_threads, bool)
        or not isinstance(cpu_threads, int)
        or not 1 <= cpu_threads <= MAX_CPU_THREADS
    ):
        raise ValueError(
            f"cpu_threads must be between 1 and {MAX_CPU_THREADS}; got {cpu_threads!r}"
        )
    if not isinstance(read_only, bool):
        raise ValueError(f"read_only must be a boolean; got {read_only!r}")
    limit_text: str | None = None
    if memory_limit is not None:
        if not isinstance(memory_limit, str) or not re.fullmatch(
            r"[1-9]\d*(?:KB|MB|GB|TB)", memory_limit.upper()
        ):
            raise ValueError(
                "memory_limit must be a positive DuckDB size such as '6GB'; "
                f"got {memory_limit!r}"
            )
        limit_text = memory_limit.upper()
    return str(cpu_threads), limit_text


def _raw_connection(connection: Any) -> duckdb.DuckDBPyConnection:
    inner = getattr(connection, "_connection", None)
    if inner is not None:
        return inner
    return connection


def _sql_quote_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _is_extension_loaded(connection: duckdb.DuckDBPyConnection) -> bool:
    # Probe the extension's exempted status table function rather than
    # duckdb_extensions(): the latter fails under strict mode="gpu" and resets
    # kernel_tier, whereas tqex_hook_status() is read-only and exempted in both
    # logical and physical planner hooks.
    try:
        row = connection.execute("SELECT 1 FROM tqex_hook_status()").fetchone()
        return row is not None
    except Exception:
        return False


def load(
    connection: Any,
    *,
    mode: str = "auto",
    device: str = "auto",
    require_native: bool = False,
    fusion: str = "auto",
    extension_path: str | os.PathLike[str] | None = None,
    _legacy_hint: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Attach TenzzaDB to an existing DuckDB connection and configure execution options."""

    canonical_mode, device_norm, fusion_norm = _validate_runtime_options(
        mode=mode, device=device, fusion=fusion, legacy_hint=_legacy_hint
    )
    raw = _raw_connection(connection)
    with _LOAD_LOCK:
        if not _is_extension_loaded(raw):
            quoted_extension = str(_extension_path(extension_path)).replace("'", "''")
            if sys.platform.startswith("linux"):
                _export_duckdb_symbols()
            raw.execute(f"LOAD '{quoted_extension}'")
    raw.execute(f"SET tqex_execution_mode='{canonical_mode}'")
    raw.execute(f"SET tqex_device='{device_norm}'")
    raw.execute(f"SET tqex_required={'true' if require_native else 'false'}")
    raw.execute(f"SET tqex_expression_fusion='{fusion_norm}'")
    return raw


def _base_duckdb_connect() -> Callable[..., duckdb.DuckDBPyConnection]:
    with _ENABLE_LOCK:
        if _ORIG_DUCKDB_CONNECT is not None:
            return _ORIG_DUCKDB_CONNECT
    return duckdb.connect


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
    _legacy_hint: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Open a genuine DuckDB connection with TenzzaDB loaded and configured."""

    _validate_runtime_options(
        mode=mode, device=device, fusion=fusion, legacy_hint=_legacy_hint
    )
    if memory_limit is None:
        raise ValueError(
            "memory_limit must be a positive DuckDB size such as '6GB'; got None"
        )
    thread_text, limit_text = _validate_connection_limits(
        cpu_threads=cpu_threads, read_only=read_only, memory_limit=memory_limit
    )
    os.environ["OMP_NUM_THREADS"] = thread_text
    os.environ["MKL_NUM_THREADS"] = thread_text
    os.environ["TQEX_MAX_CPU_THREADS"] = thread_text
    connection_config: dict[str, Any] = {
        "allow_unsigned_extensions": "true",
        "threads": thread_text,
    }
    if limit_text is not None:
        connection_config["memory_limit"] = limit_text
    if temp_directory is not None:
        spill_path = Path(temp_directory).expanduser().resolve()
        spill_path.mkdir(parents=True, exist_ok=True)
        connection_config["temp_directory"] = os.fspath(spill_path)

    base_connect = _base_duckdb_connect()
    with _LOAD_LOCK:
        connection = base_connect(
            os.fspath(database),
            read_only=read_only,
            config=connection_config,
        )
        try:
            load(
                connection,
                mode=mode,
                device=device,
                require_native=require_native,
                fusion=fusion,
                extension_path=extension_path,
                _legacy_hint=_legacy_hint,
            )
        except Exception:
            connection.close()
            raise
    return connection


def enable(
    *,
    mode: str = "auto",
    device: str = "auto",
    require_native: bool = False,
    fusion: str = "auto",
    cpu_threads: int = MAX_CPU_THREADS,
    memory_limit: str | None = DEFAULT_MEMORY_LIMIT,
    temp_directory: str | os.PathLike[str] | None = None,
    extension_path: str | os.PathLike[str] | None = None,
) -> None:
    """Globally hook ``duckdb.connect`` so standard DuckDB connections run with TenzzaDB.

    Idempotent: calling ``tenzza.enable(...)`` again updates the active defaults without
    double-wrapping ``duckdb.connect``. Call ``tenzza.disable()`` to restore stock DuckDB.
    """

    global _ORIG_DUCKDB_CONNECT, _ENABLED
    _validate_runtime_options(mode=mode, device=device, fusion=fusion)
    thread_text, limit_text = _validate_connection_limits(
        cpu_threads=cpu_threads, read_only=False, memory_limit=memory_limit
    )
    if sys.platform.startswith("linux"):
        _export_duckdb_symbols()

    with _ENABLE_LOCK:
        if _ORIG_DUCKDB_CONNECT is None:
            _ORIG_DUCKDB_CONNECT = duckdb.connect
        _ENABLE_DEFAULTS.clear()
        _ENABLE_DEFAULTS.update(
            {
                "mode": mode,
                "device": device,
                "require_native": require_native,
                "fusion": fusion,
                "thread_text": thread_text,
                "memory_limit": limit_text,
                "temp_directory": temp_directory,
                "extension_path": extension_path,
            }
        )

        orig_connect = _ORIG_DUCKDB_CONNECT

        def _tenzza_duckdb_connect(
            database: Any = ":memory:",
            read_only: bool = False,
            config: dict[str, Any] | None = None,
        ) -> duckdb.DuckDBPyConnection:
            with _ENABLE_LOCK:
                defaults = dict(_ENABLE_DEFAULTS)
            merged_config: dict[str, Any] = dict(config) if config is not None else {}
            merged_config.setdefault("allow_unsigned_extensions", "true")
            merged_config.setdefault("threads", defaults["thread_text"])
            if defaults["memory_limit"] is not None:
                merged_config.setdefault("memory_limit", defaults["memory_limit"])
            if defaults["temp_directory"] is not None and "temp_directory" not in merged_config:
                spill_path = Path(defaults["temp_directory"]).expanduser().resolve()
                spill_path.mkdir(parents=True, exist_ok=True)
                merged_config["temp_directory"] = os.fspath(spill_path)

            active_threads = str(merged_config.get("threads", defaults["thread_text"]))
            os.environ["OMP_NUM_THREADS"] = active_threads
            os.environ["MKL_NUM_THREADS"] = active_threads
            os.environ["TQEX_MAX_CPU_THREADS"] = active_threads

            with _LOAD_LOCK:
                con = orig_connect(database, read_only=read_only, config=merged_config)
                try:
                    load(
                        con,
                        mode=defaults["mode"],
                        device=defaults["device"],
                        require_native=defaults["require_native"],
                        fusion=defaults["fusion"],
                        extension_path=defaults["extension_path"],
                    )
                except Exception:
                    con.close()
                    raise
            return con

        duckdb.connect = _tenzza_duckdb_connect
        _ENABLED = True


def disable() -> None:
    """Restore the original unhooked ``duckdb.connect`` function."""

    global _ENABLED
    with _ENABLE_LOCK:
        if _ORIG_DUCKDB_CONNECT is not None:
            duckdb.connect = _ORIG_DUCKDB_CONNECT
        _ENABLED = False


def is_enabled() -> bool:
    """Return True if ``tenzza.enable()`` is currently active."""

    with _ENABLE_LOCK:
        return _ENABLED


def status(connection: Any, *, normalize_engine: bool = True) -> dict[str, Any]:
    """Return the read-only 73-column execution status snapshot for a DuckDB connection."""

    raw = _raw_connection(connection)
    cursor = raw.execute("SELECT * FROM tqex_hook_status()")
    row = cursor.fetchone()
    payload = dict(zip((item[0] for item in cursor.description), row))
    if normalize_engine and payload.get("selected_engine") == "tqex":
        payload["selected_engine"] = "tenzza"
    return payload


def storage_stats(connection: Any) -> dict[str, Any]:
    """Return the read-only 9-column storage and VRAM cache telemetry snapshot."""

    raw = _raw_connection(connection)
    cursor = raw.execute("SELECT * FROM tqex_storage_stats()")
    row = cursor.fetchone()
    return dict(zip((item[0] for item in cursor.description), row))


def _pin_call(
    connection: Any,
    fn_name: str,
    table: str,
    columns: Sequence[str] | None,
) -> dict[str, Any]:
    if not isinstance(table, str) or not table.strip():
        raise ValueError(f"{fn_name} requires a non-empty table name string; got {table!r}")
    table_lit = _sql_quote_string(table.strip())
    if columns is None:
        sql = f"CALL {fn_name}({table_lit})"
    else:
        if isinstance(columns, (str, bytes)):
            raise ValueError(
                f"{fn_name} columns must be a sequence of column names (e.g. ['col1']), not a string"
            )
        col_list = list(columns)
        if not col_list:
            raise ValueError(f"{fn_name} columns list cannot be empty")
        quoted_cols: list[str] = []
        for col in col_list:
            if not isinstance(col, str) or not col.strip():
                raise ValueError(f"{fn_name} column names must be non-empty strings; got {col!r}")
            quoted_cols.append(_sql_quote_string(col.strip()))
        sql = f"CALL {fn_name}({table_lit}, [{', '.join(quoted_cols)}])"

    raw = _raw_connection(connection)
    cursor = raw.execute(sql)
    row = cursor.fetchone()
    return dict(zip((item[0] for item in cursor.description), row))


def pin(
    connection: Any,
    table: str,
    columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Explicitly warm and pin a table (or selected columns) in the GPU VRAM LRU cache.

    Pinned columns are protected from LRU and OOM eviction, capped cleanly at <= 80%
    of the unified VRAM store budget, and automatically invalidated by DML writes.
    """

    return _pin_call(connection, "tenzza_pin", table, columns)


def unpin(
    connection: Any,
    table: str,
    columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Release pinned GPU VRAM columns back to automatic LRU eviction."""

    return _pin_call(connection, "tenzza_unpin", table, columns)
