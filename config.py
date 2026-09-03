"""TCR 全局运行配置（系统级）

说明：
1. 这里仅保留系统运行配置（存储路径、I/O 模式、算子开关等）。
2. JSONBench 任务级配置统一放在 `test_workloads/JSON/json_config.py`。
3. 当前项目只保留 manifest-addressed Arena 选择式加载路径。
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass


# =========================
# 基础工具函数
# =========================
def _sanitize_positive_int_env(var_name: str) -> None:
    """线程相关环境变量校验：非正整数时强制改为 1。"""
    value = os.getenv(var_name)
    if value is None:
        return
    try:
        parsed = int(str(value).strip())
        if parsed > 0:
            os.environ[var_name] = str(parsed)
            return
    except Exception:
        pass
    os.environ[var_name] = '1'


def _env_bool(var_name: str, default: bool) -> bool:
    """读取布尔环境变量。"""
    raw = os.getenv(var_name)
    if raw is None:
        return default
    return str(raw).strip().lower() not in ('0', '', 'false', 'no', 'off')


def _env_int(var_name: str, default: int, min_value: int | None = None) -> int:
    """读取整型环境变量并做最小值保护。"""
    try:
        value = int(os.getenv(var_name, str(default)) or default)
    except Exception:
        value = default
    if min_value is not None and value < min_value:
        value = min_value
    return value


def _env_choice(var_name: str, default: str, choices: tuple[str, ...]) -> str:
    """Read and validate an enumerated environment variable."""
    value = str(os.getenv(var_name, default)).strip().lower()
    if value not in choices:
        raise ValueError(
            f'{var_name} must be one of {choices}; got {value!r}'
        )
    return value


def _env_positive_int_or_auto(var_name: str, default: str) -> int | str:
    """Read either a positive integer or the literal ``auto``."""
    value = str(os.getenv(var_name, default)).strip().lower()
    if value == 'auto':
        return value
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(
            f'{var_name} must be a positive integer or auto'
        ) from exc
    if parsed < 1:
        raise ValueError(f'{var_name} must be a positive integer or auto')
    return parsed


def _env_positive_int(
    var_name: str, default: int, *, min_value: int = 1
) -> int:
    """Read an integer and reject malformed or undersized values."""
    requirement = (
        'a positive integer'
        if min_value == 1
        else f'an integer >= {min_value}'
    )
    value = str(os.getenv(var_name, str(default))).strip()
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f'{var_name} must be {requirement}') from exc
    if parsed < min_value:
        raise ValueError(f'{var_name} must be {requirement}')
    return parsed


# =========================
# 线程库环境变量保护
# =========================
for _thread_env in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    _sanitize_positive_int_env(_thread_env)


# =========================
# 基础运行参数
# =========================
metadata_root = os.getenv('TCR_METADATA_ROOT', 'metadata')

# 数据存储根目录（默认指向 JSON workload 存储目录）
storage_root = os.getenv('TCR_STORAGE_ROOT', '/home/zyt/TCR/test_workloads/JSON/storage')


# Arena transport policy. KvikIO is only eligible for packed ranges selected by
# the manifest plan; all other resources use mmap plus an exact H2D copy.
_TRANSPORT_MODES = ('auto', 'plain', 'kvikio')
transport_mode = os.getenv('TCR_TRANSPORT', 'auto')
if transport_mode not in _TRANSPORT_MODES:
    raise RuntimeError(f'Unsupported TCR_TRANSPORT={transport_mode}')


def set_transport_mode(new_mode: str) -> None:
    """Set the Arena transport mode and its derived KvikIO switch."""
    global transport_mode, use_kvikio
    if new_mode not in _TRANSPORT_MODES:
        raise ValueError(
            f'Unsupported transport_mode={new_mode}; '
            f'expected one of {_TRANSPORT_MODES}'
        )
    transport_mode = new_mode
    use_kvikio = transport_mode != 'plain'


# Profiling removed.


# =========================
# 设备与加载并行
# =========================
master_device = os.getenv('TCR_MASTER_DEVICE', 'cuda:0')

# A single worker is the serial mode; larger values enable bounded parallelism.
columnar_num_workers = _env_int('TCR_COLUMNAR_NUM_WORKERS', 12, min_value=1)
columnar_verbose = _env_bool('TCR_COLUMNAR_VERBOSE', False)


# =========================
# I/O 加速细项
# =========================
set_transport_mode(transport_mode)

gds_threshold = _env_int('TCR_GDS_THRESHOLD_BYTES', 15 * 1024 * 1024, min_value=0)
gds_num_threads = _env_int('TCR_GDS_NUM_THREADS', 8, min_value=1)
gds_compat_auto_calibrate = _env_bool(
    'TCR_GDS_COMPAT_AUTO_CALIBRATE', True)
gds_compat_calibration_status = 'not_run'
gds_compat_packed_batch_threshold = _env_int(
    'TCR_GDS_COMPAT_PACKED_BATCH_THRESHOLD_BYTES',
    128 * 1024 * 1024,
    min_value=0,
)
gds_compat_prewarm_requests = _env_int(
    'TCR_GDS_COMPAT_PREWARM_REQUESTS', 4, min_value=1)
gds_compat_prewarm_bytes = _env_int(
    'TCR_GDS_COMPAT_PREWARM_BYTES', 64 * 1024 * 1024, min_value=4096)
physical_io_strict = _env_bool('TCR_PHYSICAL_IO_STRICT', False)

compact_query_metadata = _env_bool('TCR_COMPACT_QUERY_METADATA', True)
compact_query_variant_metadata = _env_bool(
    'TCR_COMPACT_QUERY_VARIANT_METADATA', compact_query_metadata)
compact_query_array_metadata = _env_bool(
    'TCR_COMPACT_QUERY_ARRAY_METADATA', compact_query_metadata)

# Query-independent enum dictionary sidecars.
enum_sidecar_enabled = _env_bool('TCR_ENUM_SIDECAR', True)
enum_sidecar_inline_max_values = _env_int(
    'TCR_ENUM_SIDECAR_INLINE_MAX_VALUES', 65536, min_value=0)


@dataclass(frozen=True)
class PackedStorageConfig:
    """Query-independent Arena encoding policy resolved from the environment."""

    bool_bits: bool
    offset_int32: bool
    array_offset_delta: bool
    int64_block_delta: bool
    int64_block_elements: int
    int64_frame_bitpack: bool
    int64_frame_elements: int | str
    int64_delta_frame: bool
    int64_delta_frame_elements: int
    unsigned_bitpack: bool
    unsigned_min_elements: int
    storage_alignment: int
    offset_delta_chunk_elements: int
    source_write_chunk_bytes: int
    arena_dir: str
    enum_inline_max_values: int


def packed_storage_config() -> PackedStorageConfig:
    """Return the complete physical encoding policy used by Init."""
    return PackedStorageConfig(
        bool_bits=_env_bool('TCR_PACKED_BOOL_BITS', False),
        offset_int32=_env_bool('TCR_PACKED_OFFSET_INT32', False),
        array_offset_delta=_env_bool(
            'TCR_PACKED_ARRAY_OFFSET_DELTA', False
        ),
        int64_block_delta=_env_bool(
            'TCR_PACKED_INT64_BLOCK_DELTA', False
        ),
        int64_block_elements=_env_int(
            'TCR_PACKED_INT64_BLOCK_ELEMENTS', 1_000_000, min_value=1
        ),
        int64_frame_bitpack=_env_bool(
            'TCR_PACKED_INT64_FRAME_BITPACK', False
        ),
        int64_frame_elements=_env_positive_int_or_auto(
            'TCR_PACKED_INT64_FRAME_ELEMENTS', '4096'
        ),
        int64_delta_frame=_env_bool(
            'TCR_PACKED_INT64_DELTA_FRAME', False
        ),
        int64_delta_frame_elements=_env_positive_int(
            'TCR_PACKED_INT64_DELTA_FRAME_ELEMENTS', 224, min_value=2
        ),
        unsigned_bitpack=_env_bool(
            'TCR_PACKED_UNSIGNED_BITPACK', False
        ),
        unsigned_min_elements=_env_int(
            'TCR_PACKED_UNSIGNED_MIN_ELEMENTS', 1024, min_value=1
        ),
        storage_alignment=_env_int(
            'TCR_PACKED_STORAGE_ALIGNMENT', 4096, min_value=1
        ),
        offset_delta_chunk_elements=_env_int(
            'TCR_PACKED_OFFSET_DELTA_CHUNK_ELEMENTS',
            16 << 20,
            min_value=2,
        ),
        source_write_chunk_bytes=_env_int(
            'TCR_PACKED_SOURCE_WRITE_CHUNK_BYTES',
            64 << 20,
            min_value=1,
        ),
        arena_dir=os.path.abspath(os.path.expanduser(arena_dir))
        if (arena_dir := os.getenv('TCR_PACKED_STORAGE_ARENA_DIR', '').strip())
        else '',
        enum_inline_max_values=_env_int(
            'TCR_PACKED_ENUM_INLINE_MAX_VALUES', 256, min_value=0
        ),
    )


@dataclass(frozen=True)
class PackedExecutionConfig:
    """Query-independent physical operator and memory-bounding policy."""

    packed_unsigned_direct: bool
    frame_bitpack_direct: bool
    block_delta_direct: bool
    array_length_direct: bool
    aggregate_operator: str
    query_chunk_rows: int
    dense_domain_aggregate: bool
    dense_aggregate_max_state_bytes: int


def packed_execution_config() -> PackedExecutionConfig:
    """Return the complete packed-operator execution policy."""
    return PackedExecutionConfig(
        packed_unsigned_direct=_env_bool(
            'TCR_PACKED_UNSIGNED_DIRECT', False
        ),
        frame_bitpack_direct=_env_bool(
            'TCR_FRAME_BITPACK_DIRECT', False
        ),
        block_delta_direct=_env_bool('TCR_BLOCK_DELTA_DIRECT', False),
        array_length_direct=_env_bool('TCR_ARRAY_LENGTH_DIRECT', True),
        aggregate_operator=_env_choice(
            'TCR_AGGREGATE_OPERATOR', 'generic', ('generic', 'direct')
        ),
        query_chunk_rows=_env_positive_int(
            'TCR_QUERY_CHUNK_ROWS', 10_000_000
        ),
        dense_domain_aggregate=not _env_bool(
            'TCR_DISABLE_DENSE_DOMAIN_AGGREGATE', False
        ),
        dense_aggregate_max_state_bytes=_env_int(
            'TCR_DENSE_AGGREGATE_MAX_STATE_BYTES',
            2 * 1024**3,
            min_value=1,
        ),
    )


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved physical execution policy for logs and reproducible runs."""

    metadata_root: str
    storage_root: str
    transport_mode: str
    master_device: str
    use_kvikio: bool
    gds_num_threads: int
    gds_threshold: int
    gds_compat_packed_batch_threshold: int
    gds_compat_auto_calibrate: bool
    gds_compat_calibration_status: str
    gds_compat_prewarm_requests: int
    gds_compat_prewarm_bytes: int
    physical_io_strict: bool
    columnar_num_workers: int
    columnar_verbose: bool
    compact_query_metadata: bool
    compact_query_variant_metadata: bool
    compact_query_array_metadata: bool
    enum_sidecar_enabled: bool
    enum_sidecar_inline_max_values: int
    packed_storage: PackedStorageConfig
    packed_execution: PackedExecutionConfig

    def to_dict(self) -> dict:
        return asdict(self)


def runtime_config() -> RuntimeConfig:
    """Capture one immutable, serializable configuration snapshot."""
    return RuntimeConfig(
        metadata_root=metadata_root,
        storage_root=storage_root,
        transport_mode=transport_mode,
        master_device=master_device,
        use_kvikio=use_kvikio,
        gds_num_threads=gds_num_threads,
        gds_threshold=gds_threshold,
        gds_compat_packed_batch_threshold=(
            gds_compat_packed_batch_threshold
        ),
        gds_compat_auto_calibrate=gds_compat_auto_calibrate,
        gds_compat_calibration_status=gds_compat_calibration_status,
        gds_compat_prewarm_requests=gds_compat_prewarm_requests,
        gds_compat_prewarm_bytes=gds_compat_prewarm_bytes,
        physical_io_strict=physical_io_strict,
        columnar_num_workers=columnar_num_workers,
        columnar_verbose=columnar_verbose,
        compact_query_metadata=compact_query_metadata,
        compact_query_variant_metadata=compact_query_variant_metadata,
        compact_query_array_metadata=compact_query_array_metadata,
        enum_sidecar_enabled=enum_sidecar_enabled,
        enum_sidecar_inline_max_values=enum_sidecar_inline_max_values,
        packed_storage=packed_storage_config(),
        packed_execution=packed_execution_config(),
    )
