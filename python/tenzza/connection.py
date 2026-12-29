"""DuckDB-first connection integration, telemetry, warmup, and VRAM pinning for TenzzaDB."""

from __future__ import annotations

import os
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import duckdb

from ._probe import (
    DEVICE_PATTERN,
    PROJECT_ROOT,
    default_cpu_threads,
    engine_library_path as resolve_engine_library_path,
    extension_path as resolve_extension_path,
    find_engine_library,
)


MODE_VALUES: tuple[str, ...] = ("auto", "duckdb", "gpu")
PUBLIC_MODE_VALUES: tuple[str, ...] = MODE_VALUES
FUSION_VALUES: tuple[str, ...] = ("auto", "on", "off")
SCHEDULER_VALUES: tuple[str, ...] = ("auto", "cpu", "gpu")
DEFAULT_MEMORY_LIMIT = "6GB"
DEFAULT_EXTENSION_PATH = (
    PROJECT_ROOT
    / "extension"
    / "build"
    / "release"
    / "extension"
    / "tenzza"
    / "tenzza.duckdb_extension"
)

STATUS_COLUMNS: tuple[str, ...] = (
    "extension_version",
    "execution_mode",
    "required",
    "device",
    "engine_loaded",
    "gpu_available",
    "gpu_device_count",
    "active_cpu_threads",
    "max_cpu_cores",
    "native_query_executions",
    "cpu_fallback_executions",
    "native_physical_children",
    "selected_engine",
    "physical_variant",
    "kernel_tier",
    "operator_family",
    "support_code",
    "support_message",
    "expression_fusion_policy",
    "expression_fusion_selected",
    "captured_plans",
    "last_plan_json",
    "native_scan_time_ns",
    "native_append_time_ns",
    "native_compute_time_ns",
    "last_error",
)

STORAGE_STATS_COLUMNS: tuple[str, ...] = (
    "rg_pruned",
    "rg_loaded",
    "col_layout",
    "compressed_segs_loaded",
    "rg_scan_fallback_count",
    "eviction_count",
    "resident_bytes",
    "storage_backend",
    "io_transport",
)

SCHEDULER_STATS_COLUMNS: tuple[str, ...] = (
    "scheduler_policy",
    "active_scheduler",
    "gpu_scheduler_available",
    "io_transport",
    "gpu_queries_executed",
    "cpu_queries_executed",
    "gpu_fallback_to_cpu_count",
    "last_fallback_reason",
    "waves_executed",
    "subpages_read",
    "subpages_skipped",
    "coalesced_ios",
    "ring_wait_us",
    "spill_bytes",
    "unspill_bytes",
    "vram_pool_bytes",
)

_MEMORY_LIMIT_PATTERN = re.compile(r"^[1-9]\d*(?:K|M|G|T)I?B$", re.IGNORECASE)

_ENABLE_LOCK = threading.RLock()
_LOAD_LOCK = threading.RLock()
_ORIG_DUCKDB_CONNECT: Callable[..., duckdb.DuckDBPyConnection] | None = None
_ENABLED = False
_ENABLE_DEFAULTS: dict[str, Any] = {}


class TenzzaStatus(dict[str, Any]):
    """Read-only 26-column execution status snapshot aligned with ``tenzza_status()``.

    Supports both typed attribute access (``st.selected_engine``) and standard
    dictionary / JSON serialization (``st["selected_engine"]``, ``json.dumps(st)``).
    """

    COLUMNS: tuple[str, ...] = STATUS_COLUMNS

    @classmethod
    def from_row(cls, columns: Sequence[str], row: Sequence[Any]) -> TenzzaStatus:
        if len(columns) != len(row):
            raise ValueError(
                f"tenzza_status() column/value length mismatch: {len(columns)} vs {len(row)}"
            )
        return cls(zip(columns, row))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> TenzzaStatus:
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return dict(self)

    def __repr__(self) -> str:
        return f"TenzzaStatus({dict.__repr__(self)})"

    @property
    def extension_version(self) -> str:
        return str(self["extension_version"])

    @property
    def execution_mode(self) -> str:
        return str(self["execution_mode"])

    @property
    def required(self) -> bool:
        return bool(self["required"])

    @property
    def device(self) -> str:
        return str(self["device"])

    @property
    def engine_loaded(self) -> bool:
        return bool(self["engine_loaded"])

    @property
    def gpu_available(self) -> bool:
        return bool(self["gpu_available"])

    @property
    def gpu_device_count(self) -> int:
        return int(self["gpu_device_count"])

    @property
    def active_cpu_threads(self) -> int:
        return int(self["active_cpu_threads"])

    @property
    def max_cpu_cores(self) -> int:
        return int(self["max_cpu_cores"])

    @property
    def native_query_executions(self) -> int:
        return int(self["native_query_executions"])

    @property
    def cpu_fallback_executions(self) -> int:
        return int(self["cpu_fallback_executions"])

    @property
    def native_physical_children(self) -> int:
        return int(self["native_physical_children"])

    @property
    def selected_engine(self) -> str:
        return str(self["selected_engine"])

    @property
    def physical_variant(self) -> str:
        return str(self["physical_variant"])

    @property
    def kernel_tier(self) -> str:
        return str(self["kernel_tier"])

    @property
    def operator_family(self) -> str:
        return str(self["operator_family"])

    @property
    def support_code(self) -> str:
        return str(self["support_code"])

    @property
    def support_message(self) -> str:
        return str(self["support_message"])

    @property
    def expression_fusion_policy(self) -> str:
        return str(self["expression_fusion_policy"])

    @property
    def expression_fusion_selected(self) -> bool:
        return bool(self["expression_fusion_selected"])

    @property
    def captured_plans(self) -> int:
        return int(self["captured_plans"])

    @property
    def last_plan_json(self) -> str:
        return str(self["last_plan_json"])

    @property
    def native_scan_time_ns(self) -> int:
        return int(self["native_scan_time_ns"])

    @property
    def native_append_time_ns(self) -> int:
        return int(self["native_append_time_ns"])

    @property
    def native_compute_time_ns(self) -> int:
        return int(self["native_compute_time_ns"])

    @property
    def last_error(self) -> str:
        return str(self["last_error"])


class TenzzaSchedulerStats(dict[str, Any]):
    """Read-only 16-column dual-scheduler telemetry aligned with ``tenzza_scheduler_stats()``.

    Supports both typed attribute access (``st.active_scheduler``) and standard
    dictionary / JSON serialization (``st["active_scheduler"]``, ``json.dumps(st)``).
    """

    COLUMNS: tuple[str, ...] = SCHEDULER_STATS_COLUMNS

    @classmethod
    def from_row(cls, columns: Sequence[str], row: Sequence[Any]) -> TenzzaSchedulerStats:
        if len(columns) != len(row):
            raise ValueError(
                f"tenzza_scheduler_stats() column/value length mismatch: {len(columns)} vs {len(row)}"
            )
        return cls(zip(columns, row))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> TenzzaSchedulerStats:
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return dict(self)

    def __repr__(self) -> str:
        return f"TenzzaSchedulerStats({dict.__repr__(self)})"

    @property
    def scheduler_policy(self) -> str:
        return str(self["scheduler_policy"])

    @property
    def active_scheduler(self) -> str:
        return str(self["active_scheduler"])

    @property
    def gpu_scheduler_available(self) -> bool:
        return bool(self["gpu_scheduler_available"])

    @property
    def io_transport(self) -> str:
        return str(self["io_transport"])

    @property
    def gpu_queries_executed(self) -> int:
        return int(self["gpu_queries_executed"])

    @property
    def cpu_queries_executed(self) -> int:
        return int(self["cpu_queries_executed"])

    @property
    def gpu_fallback_to_cpu_count(self) -> int:
        return int(self["gpu_fallback_to_cpu_count"])

    @property
    def last_fallback_reason(self) -> str:
        return str(self["last_fallback_reason"])

    @property
    def waves_executed(self) -> int:
        return int(self["waves_executed"])

    @property
    def subpages_read(self) -> int:
        return int(self["subpages_read"])

    @property
    def subpages_skipped(self) -> int:
        return int(self["subpages_skipped"])

    @property
    def coalesced_ios(self) -> int:
        return int(self["coalesced_ios"])

    @property
    def ring_wait_us(self) -> int:
        return int(self["ring_wait_us"])

    @property
    def spill_bytes(self) -> int:
        return int(self["spill_bytes"])

    @property
    def unspill_bytes(self) -> int:
        return int(self["unspill_bytes"])

    @property
    def vram_pool_bytes(self) -> int:
        return int(self["vram_pool_bytes"])


def _extension_path(explicit_path: str | os.PathLike[str] | None) -> Path:
    resolved = resolve_extension_path(explicit_path, required=True)
    assert resolved is not None
    return resolved


def _configure_engine_library(
    ext_file: Path,
    explicit_engine_library: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Populate ``TENZZA_ENGINE_LIBRARY`` when discovered so no manual LD_LIBRARY_PATH is needed."""

    if explicit_engine_library is not None and os.fspath(explicit_engine_library) != "":
        lib_path = resolve_engine_library_path(
            explicit_engine_library, extension_hint=ext_file, required=True
        )
        assert lib_path is not None
        os.environ["TENZZA_ENGINE_LIBRARY"] = os.fspath(lib_path)
        return lib_path

    configured = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()

    discovered = find_engine_library(extension_hint=ext_file)
    if discovered is not None:
        os.environ["TENZZA_ENGINE_LIBRARY"] = os.fspath(discovered)
    return discovered


@lru_cache(maxsize=1)
def _export_duckdb_symbols():
    # The Linux C++ extension resolves DuckDB symbols against the already loaded
    # Python wheel. Promote that same module, never a second copy of libduckdb.
    import ctypes
    from duckdb import duckdb as native_module

    if hasattr(os, "RTLD_NOLOAD") and hasattr(os, "RTLD_GLOBAL"):
        return ctypes.CDLL(native_module.__file__, mode=os.RTLD_NOLOAD | os.RTLD_GLOBAL)
    return None


def normalize_mode(mode: str) -> str:
    """Validate and normalize execution mode to ``auto``, ``duckdb``, or ``gpu``."""

    if not isinstance(mode, str):
        raise ValueError(f"mode must be one of {', '.join(MODE_VALUES)}; got {mode!r}")
    normalized = mode.strip().lower()
    if normalized not in MODE_VALUES:
        raise ValueError(f"mode must be one of {', '.join(MODE_VALUES)}; got {mode!r}")
    return normalized


def normalize_device(device: str) -> str:
    """Validate and normalize device specifier (``auto``, ``cpu``, ``gpu``, ``cuda:N``, ``gpu:N``, ``metal:N``)."""

    if not isinstance(device, str):
        raise ValueError(
            f"device must be auto, cpu, gpu, cuda:N, gpu:N, or metal:N; got {device!r}"
        )
    normalized = device.strip().lower()
    if not DEVICE_PATTERN.fullmatch(normalized):
        raise ValueError(
            f"device must be auto, cpu, gpu, cuda:N, gpu:N, or metal:N; got {device!r}"
        )
    return normalized


def normalize_fusion(fusion: str) -> str:
    """Validate and normalize expression fusion policy to ``auto``, ``on``, or ``off``."""

    if not isinstance(fusion, str):
        raise ValueError(
            f"fusion must be one of {', '.join(FUSION_VALUES)}; got {fusion!r}"
        )
    normalized = fusion.strip().lower()
    if normalized not in FUSION_VALUES:
        raise ValueError(
            f"fusion must be one of {', '.join(FUSION_VALUES)}; got {fusion!r}"
        )
    return normalized


def normalize_scheduler(scheduler: str) -> str:
    """Validate and normalize dual-scheduler policy to ``auto``, ``cpu``, or ``gpu``."""

    if not isinstance(scheduler, str):
        raise ValueError(
            f"scheduler must be one of {', '.join(SCHEDULER_VALUES)}; got {scheduler!r}"
        )
    normalized = scheduler.strip().lower()
    if normalized not in SCHEDULER_VALUES:
        raise ValueError(
            f"scheduler must be one of {', '.join(SCHEDULER_VALUES)}; got {scheduler!r}"
        )
    return normalized


def _resolve_required(
    required: bool | None,
    require_native: bool | None,
) -> bool:
    if required is not None and not isinstance(required, bool):
        raise ValueError(f"required must be a boolean; got {required!r}")
    if require_native is not None and not isinstance(require_native, bool):
        raise ValueError(f"require_native must be a boolean; got {require_native!r}")
    if required is not None and require_native is not None and required != require_native:
        raise ValueError(
            f"conflicting required={required!r} and require_native={require_native!r}"
        )
    if required is not None:
        return required
    if require_native is not None:
        return require_native
    return False


def _validate_runtime_options(
    *,
    mode: str,
    device: str,
    fusion: str,
    scheduler: str | None = None,
    required: bool | None = None,
    require_native: bool | None = None,
) -> tuple[str, str, str, bool, str | None]:
    canonical_mode = normalize_mode(mode)
    device_norm = normalize_device(device)
    fusion_norm = normalize_fusion(fusion)
    scheduler_norm = normalize_scheduler(scheduler) if scheduler is not None else None
    is_required = _resolve_required(required, require_native)
    if canonical_mode == "gpu" and device_norm == "cpu":
        raise ValueError(
            "mode 'gpu' requires an available GPU device and cannot use device 'cpu'. "
            "Use `--mode auto` (or `SET tenzza_execution_mode='auto'`) for automatic "
            "DuckDB CPU fallback, or `--mode duckdb`."
        )
    return canonical_mode, device_norm, fusion_norm, is_required, scheduler_norm


def _validate_connection_limits(
    *,
    cpu_threads: int | None,
    read_only: bool,
    memory_limit: str | None,
) -> tuple[str, str | None]:
    resolved_threads = default_cpu_threads() if cpu_threads is None else cpu_threads
    if (
        isinstance(resolved_threads, bool)
        or not isinstance(resolved_threads, int)
        or resolved_threads < 1
    ):
        raise ValueError(
            f"cpu_threads must be a positive integer (>= 1); got {cpu_threads!r}"
        )
    if not isinstance(read_only, bool):
        raise ValueError(f"read_only must be a boolean; got {read_only!r}")
    limit_text: str | None = None
    if memory_limit is not None:
        if not isinstance(memory_limit, str) or not _MEMORY_LIMIT_PATTERN.fullmatch(
            memory_limit.strip()
        ):
            raise ValueError(
                "memory_limit must be a positive DuckDB size such as '6GB'; "
                f"got {memory_limit!r}"
            )
        limit_text = memory_limit.strip().upper()
    return str(resolved_threads), limit_text


def _raw_connection(connection: Any) -> duckdb.DuckDBPyConnection:
    inner = getattr(connection, "_connection", None)
    if inner is not None:
        return inner
    return connection


def _sql_quote_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _is_extension_loaded(connection: duckdb.DuckDBPyConnection) -> bool:
    # Probe the extension's exempted read-only status table function rather than
    # duckdb_extensions(): the latter can trigger strict-mode checks or alter
    # telemetry, whereas tenzza_status() is strictly read-only and non-mutating.
    try:
        row = connection.execute("SELECT 1 FROM tenzza_status()").fetchone()
        return row is not None
    except Exception:
        return False


def load(
    connection: Any,
    *,
    mode: str = "auto",
    device: str = "auto",
    required: bool | None = None,
    require_native: bool | None = None,
    fusion: str = "auto",
    scheduler: str | None = None,
    extension_path: str | os.PathLike[str] | None = None,
    engine_library: str | os.PathLike[str] | None = None,
) -> duckdb.DuckDBPyConnection:
    """Attach TenzzaDB to an existing DuckDB connection and configure execution options."""

    (
        canonical_mode,
        device_norm,
        fusion_norm,
        is_required,
        scheduler_norm,
    ) = _validate_runtime_options(
        mode=mode,
        device=device,
        fusion=fusion,
        scheduler=scheduler,
        required=required,
        require_native=require_native,
    )
    raw = _raw_connection(connection)
    with _LOAD_LOCK:
        if not _is_extension_loaded(raw):
            ext_file = _extension_path(extension_path)
            _configure_engine_library(ext_file, engine_library)
            quoted_extension = str(ext_file).replace("'", "''")
            if sys.platform.startswith("linux"):
                _export_duckdb_symbols()
            raw.execute(f"LOAD '{quoted_extension}'")
    raw.execute(f"SET tenzza_execution_mode='{canonical_mode}'")
    sql_device = (
        f"gpu:{device_norm.split(':', 1)[1]}"
        if device_norm.startswith("metal:")
        else device_norm
    )
    raw.execute(f"SET tenzza_device='{sql_device}'")
    raw.execute(f"SET tenzza_required={'true' if is_required else 'false'}")
    raw.execute(f"SET tenzza_expression_fusion='{fusion_norm}'")
    if scheduler_norm is not None:
        raw.execute(f"SET tenzza_scheduler='{scheduler_norm}'")
    if sys.platform == "darwin" and canonical_mode == "auto" and find_engine_library():
        warmup(raw)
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
    required: bool | None = None,
    require_native: bool | None = None,
    fusion: str = "auto",
    scheduler: str | None = None,
    cpu_threads: int | None = None,
    read_only: bool = False,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    temp_directory: str | os.PathLike[str] | None = None,
    extension_path: str | os.PathLike[str] | None = None,
    engine_library: str | os.PathLike[str] | None = None,
) -> duckdb.DuckDBPyConnection:
    """Open a genuine DuckDB connection with TenzzaDB loaded and configured."""

    _validate_runtime_options(
        mode=mode,
        device=device,
        fusion=fusion,
        scheduler=scheduler,
        required=required,
        require_native=require_native,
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
                required=required,
                require_native=require_native,
                fusion=fusion,
                scheduler=scheduler,
                extension_path=extension_path,
                engine_library=engine_library,
            )
        except Exception:
            connection.close()
            raise
    return connection


def enable(
    *,
    mode: str = "auto",
    device: str = "auto",
    required: bool | None = None,
    require_native: bool | None = None,
    fusion: str = "auto",
    scheduler: str | None = None,
    cpu_threads: int | None = None,
    memory_limit: str | None = DEFAULT_MEMORY_LIMIT,
    temp_directory: str | os.PathLike[str] | None = None,
    extension_path: str | os.PathLike[str] | None = None,
    engine_library: str | os.PathLike[str] | None = None,
) -> None:
    """Globally hook ``duckdb.connect`` so standard DuckDB connections run with TenzzaDB.

    Idempotent: calling ``tenzza.enable(...)`` again updates the active defaults without
    double-wrapping ``duckdb.connect``. Call ``tenzza.disable()`` to restore stock DuckDB.
    """

    global _ORIG_DUCKDB_CONNECT, _ENABLED
    _, _, _, is_required, scheduler_norm = _validate_runtime_options(
        mode=mode,
        device=device,
        fusion=fusion,
        scheduler=scheduler,
        required=required,
        require_native=require_native,
    )
    _, limit_text = _validate_connection_limits(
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
                "required": is_required,
                "fusion": fusion,
                "scheduler": scheduler_norm,
                "cpu_threads": cpu_threads,
                "memory_limit": limit_text,
                "temp_directory": temp_directory,
                "extension_path": extension_path,
                "engine_library": engine_library,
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
            resolved_threads = (
                default_cpu_threads()
                if defaults["cpu_threads"] is None
                else defaults["cpu_threads"]
            )
            default_thread_text = str(resolved_threads)
            merged_config: dict[str, Any] = dict(config) if config is not None else {}
            merged_config.setdefault("allow_unsigned_extensions", "true")
            merged_config.setdefault("threads", default_thread_text)
            if defaults["memory_limit"] is not None:
                merged_config.setdefault("memory_limit", defaults["memory_limit"])
            if (
                defaults["temp_directory"] is not None
                and "temp_directory" not in merged_config
            ):
                spill_path = Path(defaults["temp_directory"]).expanduser().resolve()
                spill_path.mkdir(parents=True, exist_ok=True)
                merged_config["temp_directory"] = os.fspath(spill_path)

            active_threads = str(merged_config.get("threads", default_thread_text))
            os.environ["OMP_NUM_THREADS"] = active_threads
            os.environ["MKL_NUM_THREADS"] = active_threads

            with _LOAD_LOCK:
                con = orig_connect(database, read_only=read_only, config=merged_config)
                try:
                    load(
                        con,
                        mode=defaults["mode"],
                        device=defaults["device"],
                        required=defaults["required"],
                        fusion=defaults["fusion"],
                        scheduler=defaults["scheduler"],
                        extension_path=defaults["extension_path"],
                        engine_library=defaults["engine_library"],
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
    """Return ``True`` if ``tenzza.enable()`` is currently active."""

    with _ENABLE_LOCK:
        return _ENABLED


def status(connection: Any) -> TenzzaStatus:
    """Return the read-only 26-column execution status snapshot for a DuckDB connection."""

    raw = _raw_connection(connection)
    cursor = raw.execute("SELECT * FROM tenzza_status()")
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError("tenzza_status() returned no rows")
    columns = tuple(item[0] for item in cursor.description)
    return TenzzaStatus.from_row(columns, row)


def storage_stats(connection: Any) -> dict[str, Any]:
    """Return the read-only 9-column storage and VRAM cache telemetry snapshot."""

    raw = _raw_connection(connection)
    cursor = raw.execute("SELECT * FROM tenzza_storage_stats()")
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError("tenzza_storage_stats() returned no rows")
    return dict(zip((item[0] for item in cursor.description), row))


def scheduler_stats(connection: Any) -> TenzzaSchedulerStats:
    """Return the read-only 16-column dual-scheduler telemetry snapshot."""

    raw = _raw_connection(connection)
    cursor = raw.execute("SELECT * FROM tenzza_scheduler_stats()")
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError("tenzza_scheduler_stats() returned no rows")
    columns = tuple(item[0] for item in cursor.description)
    return TenzzaSchedulerStats.from_row(columns, row)


def warmup(connection: Any) -> bool:
    """Pre-warm the GPU runtime context, kernel modules, and storage metadata pools."""

    raw = _raw_connection(connection)
    row = raw.execute("SELECT tenzza_warmup()").fetchone()
    return bool(row and row[0])


def _pin_call(
    connection: Any,
    fn_name: str,
    table: str,
    columns: Sequence[str] | None,
) -> dict[str, Any]:
    if not isinstance(table, str) or not table.strip():
        raise ValueError(
            f"{fn_name} requires a non-empty table name string; got {table!r}"
        )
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
                raise ValueError(
                    f"{fn_name} column names must be non-empty strings; got {col!r}"
                )
            quoted_cols.append(_sql_quote_string(col.strip()))
        sql = f"CALL {fn_name}({table_lit}, [{', '.join(quoted_cols)}])"

    raw = _raw_connection(connection)
    cursor = raw.execute(sql)
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError(f"{fn_name}() returned no rows")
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


class TenzzaConnection:
    """Ergonomic DuckDB connection wrapper exposing TenzzaDB helpers as methods."""

    def __init__(self, connection: duckdb.DuckDBPyConnection):
        if connection is None or not hasattr(connection, "execute"):
            raise TypeError(
                f"TenzzaConnection requires a DuckDB connection; got {type(connection).__name__}"
            )
        self._connection = connection

    @classmethod
    def connect(
        cls,
        database: str | os.PathLike[str] = ":memory:",
        *,
        mode: str = "auto",
        device: str = "auto",
        required: bool | None = None,
        require_native: bool | None = None,
        fusion: str = "auto",
        scheduler: str | None = None,
        cpu_threads: int | None = None,
        read_only: bool = False,
        memory_limit: str = DEFAULT_MEMORY_LIMIT,
        temp_directory: str | os.PathLike[str] | None = None,
        extension_path: str | os.PathLike[str] | None = None,
        engine_library: str | os.PathLike[str] | None = None,
    ) -> TenzzaConnection:
        raw = connect(
            database,
            mode=mode,
            device=device,
            required=required,
            require_native=require_native,
            fusion=fusion,
            scheduler=scheduler,
            cpu_threads=cpu_threads,
            read_only=read_only,
            memory_limit=memory_limit,
            temp_directory=temp_directory,
            extension_path=extension_path,
            engine_library=engine_library,
        )
        return cls(raw)

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return self._connection

    def execute(self, query: str, parameters: Any = None):
        if parameters is None:
            return self._connection.execute(query)
        return self._connection.execute(query, parameters)

    def configure(
        self,
        *,
        mode: str = "auto",
        device: str = "auto",
        required: bool | None = None,
        require_native: bool | None = None,
        fusion: str = "auto",
        scheduler: str | None = None,
    ) -> TenzzaConnection:
        load(
            self._connection,
            mode=mode,
            device=device,
            required=required,
            require_native=require_native,
            fusion=fusion,
            scheduler=scheduler,
        )
        return self

    def status(self) -> TenzzaStatus:
        return status(self._connection)

    def storage_stats(self) -> dict[str, Any]:
        return storage_stats(self._connection)

    def scheduler_stats(self) -> TenzzaSchedulerStats:
        return scheduler_stats(self._connection)

    def warmup(self) -> bool:
        return warmup(self._connection)

    def pin(
        self,
        table: str,
        columns: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return pin(self._connection, table, columns=columns)

    def unpin(
        self,
        table: str,
        columns: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return unpin(self._connection, table, columns=columns)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> TenzzaConnection:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __getattr__(self, name: str):
        return getattr(self._connection, name)


__all__ = [
    "DEFAULT_EXTENSION_PATH",
    "DEFAULT_MEMORY_LIMIT",
    "DEVICE_PATTERN",
    "FUSION_VALUES",
    "MODE_VALUES",
    "PROJECT_ROOT",
    "PUBLIC_MODE_VALUES",
    "SCHEDULER_STATS_COLUMNS",
    "SCHEDULER_VALUES",
    "STATUS_COLUMNS",
    "STORAGE_STATS_COLUMNS",
    "TenzzaConnection",
    "TenzzaSchedulerStats",
    "TenzzaStatus",
    "connect",
    "default_cpu_threads",
    "disable",
    "enable",
    "is_enabled",
    "load",
    "normalize_device",
    "normalize_fusion",
    "normalize_mode",
    "normalize_scheduler",
    "pin",
    "scheduler_stats",
    "status",
    "storage_stats",
    "unpin",
    "warmup",
]
