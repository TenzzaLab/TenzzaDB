"""Shared zero-dependency GPU probe and native artifact discovery for TenzzaDB.

All GPU driver and native library probes are strictly lazy: importing this
module never loads CUDA, ROCm/HIP, Metal, or ``libtenzza_engine`` and never
spawns external CLI tools.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path


DEVICE_PATTERN = re.compile(r"^(?:auto|cpu|gpu|(?:cuda|gpu|metal):\d+)$")
PACKAGE_DIR = Path(__file__).resolve().parent
_RESOLVED_PARENTS = Path(__file__).resolve().parents
PROJECT_ROOT = _RESOLVED_PARENTS[2] if len(_RESOLVED_PARENTS) > 2 else _RESOLVED_PARENTS[-1]

BACKEND_NAMES: dict[int, str] = {
    0: "unknown",
    1: "cuda",
    2: "rocm",
    3: "metal",
}

_ENGINE_LIB_LOCK = threading.RLock()
_ENGINE_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_SUBPROCESS_TIMEOUT_SECS = 3.0


class _CTenzzaDeviceInfo(ctypes.Structure):
    """Exact ctypes mirror of ``TenzzaDeviceInfo`` in ``engine/include/tenzza_version.h``."""

    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("backend_kind", ctypes.c_int32),
        ("total_vram_bytes", ctypes.c_uint64),
        ("l2_cache_bytes", ctypes.c_uint64),
        ("multiprocessor_count", ctypes.c_uint32),
        ("warp_size", ctypes.c_uint32),
        ("max_shared_mem_per_block", ctypes.c_uint32),
        ("unified_memory", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("name", ctypes.c_char * 128),
    ]


@dataclass(frozen=True)
class DeviceInfo:
    """Hardware-agnostic device capability summary from ``tenzza_device_info``."""

    device_id: int
    backend_kind: int
    backend: str
    total_vram_bytes: int
    l2_cache_bytes: int
    multiprocessor_count: int
    warp_size: int
    max_shared_mem_per_block: int
    unified_memory: bool
    name: str


def engine_library_filename(platform: str | None = None) -> str:
    """Return the platform-native filename for the TenzzaDB engine library."""

    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        return "libtenzza_engine.dylib"
    if plat == "win32":
        return "tenzza_engine.dll"
    return "libtenzza_engine.so"


def _candidate_roots() -> list[Path]:
    raw_roots: list[Path] = []
    configured_root = os.environ.get("TENZZA_PROJECT_ROOT", "").strip()
    if configured_root:
        raw_roots.append(Path(configured_root).expanduser())
    raw_roots.append(PROJECT_ROOT)
    try:
        raw_roots.append(Path.cwd())
    except OSError:
        pass

    roots: list[Path] = []
    seen: set[Path] = set()
    for root in raw_roots:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _engine_library_candidates(
    explicit_path: str | os.PathLike[str] | None = None,
    *,
    extension_hint: str | os.PathLike[str] | None = None,
    platform: str | None = None,
) -> list[Path]:
    if explicit_path is not None and os.fspath(explicit_path) != "":
        return [Path(explicit_path).expanduser().resolve()]

    env_path = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if env_path:
        return [Path(env_path).expanduser().resolve()]

    lib_name = engine_library_filename(platform)
    candidates: list[Path] = [
        PACKAGE_DIR / lib_name,
        PACKAGE_DIR / "lib" / lib_name,
    ]
    if extension_hint is not None and os.fspath(extension_hint) != "":
        ext_dir = Path(extension_hint).expanduser().resolve().parent
        candidates.append(ext_dir / lib_name)
        candidates.append(ext_dir / "lib" / lib_name)

    for root in _candidate_roots():
        candidates.append(root / "engine" / "build" / lib_name)
        candidates.append(root / "engine" / "build" / "release" / lib_name)
        candidates.append(root / "engine" / "build" / "lib" / lib_name)

    return _dedupe_paths(candidates)


def find_engine_library(
    explicit_path: str | os.PathLike[str] | None = None,
    *,
    extension_hint: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Locate ``libtenzza_engine.{so,dylib,dll}`` without loading it."""

    for candidate in _engine_library_candidates(
        explicit_path, extension_hint=extension_hint
    ):
        if candidate.is_file():
            return candidate
    return None


def engine_library_path(
    explicit_path: str | os.PathLike[str] | None = None,
    *,
    extension_hint: str | os.PathLike[str] | None = None,
    required: bool = False,
) -> Path | None:
    """Resolve the path to ``libtenzza_engine.{so,dylib,dll}``."""

    candidates = _engine_library_candidates(
        explicit_path, extension_hint=extension_hint
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if required:
        attempted = ", ".join(str(path) for path in candidates)
        lib_name = engine_library_filename()
        raise FileNotFoundError(
            f"TenzzaDB native engine library ({lib_name}) is missing. "
            f"Checked: {attempted}. "
            "Build it with `make build` (or `make -C engine build`), "
            "or set TENZZA_ENGINE_LIBRARY to an existing build."
        )
    return None


def _extension_candidates(
    explicit_path: str | os.PathLike[str] | None = None,
) -> list[Path]:
    if explicit_path is not None and os.fspath(explicit_path) != "":
        return [Path(explicit_path).expanduser().resolve()]

    env_path = (
        os.environ.get("TENZZA_EXTENSION_PATH", "").strip()
        or os.environ.get("TENZZA_DUCKDB_EXTENSION", "").strip()
    )
    if env_path:
        return [Path(env_path).expanduser().resolve()]

    ext_name = "tenzza.duckdb_extension"
    candidates: list[Path] = [
        PACKAGE_DIR / ext_name,
        PACKAGE_DIR / "extensions" / ext_name,
    ]
    for root in _candidate_roots():
        release_dir = root / "extension" / "build" / "release"
        candidates.append(release_dir / "extension" / "tenzza" / ext_name)
        repo_dir = release_dir / "repository"
        if repo_dir.is_dir():
            candidates.extend(sorted(repo_dir.glob(f"**/{ext_name}")))
        else:
            candidates.append(repo_dir / ext_name)

    return _dedupe_paths(candidates)


def find_extension_path(
    explicit_path: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Locate ``tenzza.duckdb_extension`` without loading it."""

    for candidate in _extension_candidates(explicit_path):
        if candidate.is_file():
            return candidate
    return None


def extension_path(
    explicit_path: str | os.PathLike[str] | None = None,
    *,
    required: bool = False,
) -> Path | None:
    """Resolve the path to ``tenzza.duckdb_extension``."""

    candidates = _extension_candidates(explicit_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if required:
        attempted = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            "TenzzaDB DuckDB extension (tenzza.duckdb_extension) is missing. "
            f"Checked: {attempted}. "
            "Build it with `make build` (or `make -C extension`), "
            "or set TENZZA_EXTENSION_PATH to an existing build."
        )
    return None


def default_cpu_threads() -> int:
    """Return dynamic CPU thread count: ``TENZZA_MAX_CPU_THREADS`` or ``os.cpu_count()``."""

    raw = os.environ.get("TENZZA_MAX_CPU_THREADS")
    if raw is not None and raw.strip() != "":
        text = raw.strip()
        try:
            parsed = int(text)
        except ValueError as exc:
            raise ValueError(
                f"TENZZA_MAX_CPU_THREADS must be a positive integer; got {raw!r}"
            ) from exc
        if parsed < 1:
            raise ValueError(
                f"TENZZA_MAX_CPU_THREADS must be a positive integer; got {raw!r}"
            )
        return parsed

    detected = os.cpu_count()
    return detected if isinstance(detected, int) and detected > 0 else 1


def _load_engine_library() -> ctypes.CDLL | None:
    lib_path = find_engine_library()
    if lib_path is None:
        return None
    with _ENGINE_LIB_LOCK:
        cached = _ENGINE_LIB_CACHE.get(lib_path)
        if cached is not None:
            return cached
        try:
            handle = ctypes.CDLL(os.fspath(lib_path))
        except OSError:
            return None
        _ENGINE_LIB_CACHE[lib_path] = handle
        return handle


def _visible_env_limit(var_names: tuple[str, ...]) -> int | None:
    """Interpret GPU visibility env vars: 0 if hidden, positive count if listed, else None."""

    for name in var_names:
        if name not in os.environ:
            continue
        raw = os.environ[name].strip()
        if raw == "" or raw in ("-1", "NoDevFiles", "nodevfiles"):
            return 0
        entries = [part.strip() for part in raw.split(",") if part.strip()]
        if not entries or all(part == "-1" for part in entries):
            return 0
        return len([part for part in entries if part != "-1"])
    return None


def _probe_engine_device_count() -> tuple[int, str] | None:
    lib = _load_engine_library()
    if lib is None:
        return None
    try:
        fn = lib.tenzza_device_count
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        fn.restype = ctypes.c_int32
        count = ctypes.c_int32(0)
        rc = int(fn(ctypes.byref(count)))
    except (AttributeError, OSError):
        return None
    if rc != 0 or count.value < 0:
        return None
    backend = "unknown"
    if count.value > 0:
        info = query_device_info(0)
        if info is not None:
            backend = info.backend
    return int(count.value), backend


def _probe_cuda_ctypes() -> int | None:
    candidates = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
    for soname in candidates:
        try:
            libcuda = ctypes.CDLL(soname)
            cu_init = libcuda.cuInit
            cu_init.argtypes = [ctypes.c_uint]
            cu_init.restype = ctypes.c_int
            if int(cu_init(0)) != 0:
                continue
            cu_count = libcuda.cuDeviceGetCount
            cu_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
            cu_count.restype = ctypes.c_int
            count = ctypes.c_int(0)
            if int(cu_count(ctypes.byref(count))) == 0 and count.value >= 0:
                return int(count.value)
        except (AttributeError, OSError):
            continue
    return None


def _probe_rocm_ctypes() -> int | None:
    if sys.platform in ("darwin", "win32"):
        return None
    for soname in ("libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5"):
        try:
            libhip = ctypes.CDLL(soname)
            hip_count = libhip.hipGetDeviceCount
            hip_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
            hip_count.restype = ctypes.c_int
            count = ctypes.c_int(0)
            if int(hip_count(ctypes.byref(count))) == 0 and count.value >= 0:
                return int(count.value)
        except (AttributeError, OSError):
            continue
    return None


def _probe_nvidia_smi() -> int:
    visible_limit = _visible_env_limit(("CUDA_VISIBLE_DEVICES",))
    if visible_limit == 0:
        return 0
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_SECS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    if proc.returncode != 0:
        return 0
    count = sum(1 for line in proc.stdout.splitlines() if line.strip())
    if visible_limit is not None:
        return min(count, visible_limit)
    return count


def _probe_rocm_smi() -> int:
    visible_limit = _visible_env_limit(("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
    if visible_limit == 0:
        return 0
    exe = shutil.which("rocm-smi")
    if not exe:
        return 0
    try:
        proc = subprocess.run(
            [exe, "--showid", "--csv"],
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_SECS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    if proc.returncode != 0:
        return 0
    count = 0
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        first_col = stripped.split(",", 1)[0].strip().lower()
        if re.fullmatch(r"card\d+", first_col):
            count += 1
    if visible_limit is not None:
        return min(count, visible_limit)
    return count


def _probe_darwin_metal() -> int:
    """Placeholder Metal display probe for Apple Silicon macOS hosts."""

    if sys.platform != "darwin":
        return 0
    exe = shutil.which("system_profiler")
    if not exe:
        return 0
    try:
        proc = subprocess.run(
            [exe, "SPDisplaysDataType"],
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_SECS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    if proc.returncode != 0:
        return 0
    return sum(
        1
        for line in proc.stdout.splitlines()
        if "metal support:" in line.lower() and "supported" in line.lower()
    )


def _probe_devices_with_backend() -> tuple[int, str, bool]:
    """Return ``(device_count, backend_name, probed_via_engine)``."""

    engine_res = _probe_engine_device_count()
    if engine_res is not None:
        return engine_res[0], engine_res[1], True

    if sys.platform == "darwin":
        metal_count = _probe_darwin_metal()
        return (metal_count, "metal", False) if metal_count > 0 else (0, "unknown", False)

    cuda_count = _probe_cuda_ctypes()
    if cuda_count is not None and cuda_count > 0:
        return cuda_count, "cuda", False

    rocm_count = _probe_rocm_ctypes()
    if rocm_count is not None and rocm_count > 0:
        return rocm_count, "rocm", False

    smi_cuda = _probe_nvidia_smi()
    if smi_cuda > 0:
        return smi_cuda, "cuda", False

    smi_rocm = _probe_rocm_smi()
    if smi_rocm > 0:
        return smi_rocm, "rocm", False

    return 0, "unknown", False


def query_device_info(device_id: int = 0) -> DeviceInfo | None:
    """Query hardware-agnostic device metadata from ``tenzza_device_info`` when available."""

    if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
        return None
    lib = _load_engine_library()
    if lib is None:
        return None
    try:
        fn = lib.tenzza_device_info
        fn.argtypes = [ctypes.c_int32, ctypes.POINTER(_CTenzzaDeviceInfo)]
        fn.restype = ctypes.c_int32
        raw = _CTenzzaDeviceInfo()
        rc = int(fn(ctypes.c_int32(device_id), ctypes.byref(raw)))
    except (AttributeError, OSError):
        return None
    if rc != 0:
        return None
    backend_kind = int(raw.backend_kind)
    return DeviceInfo(
        device_id=int(raw.device_id),
        backend_kind=backend_kind,
        backend=BACKEND_NAMES.get(backend_kind, "unknown"),
        total_vram_bytes=int(raw.total_vram_bytes),
        l2_cache_bytes=int(raw.l2_cache_bytes),
        multiprocessor_count=int(raw.multiprocessor_count),
        warp_size=int(raw.warp_size),
        max_shared_mem_per_block=int(raw.max_shared_mem_per_block),
        unified_memory=bool(raw.unified_memory),
        name=raw.name.decode("utf-8", errors="replace").rstrip("\x00"),
    )


def gpu_device_count() -> int:
    """Return the number of visible GPU devices without importing heavy ML frameworks."""

    count, _, _ = _probe_devices_with_backend()
    return count


def _engine_device_available(device_id: int) -> bool | None:
    lib = _load_engine_library()
    if lib is None:
        return None
    try:
        fn = lib.tenzza_device_available
        fn.argtypes = [ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
        fn.restype = ctypes.c_int32
        err_buf = ctypes.create_string_buffer(256)
        return int(fn(ctypes.c_int32(device_id), err_buf, ctypes.c_size_t(len(err_buf)))) == 1
    except (AttributeError, OSError):
        return None


def is_gpu_available(device_id: int = 0) -> bool:
    """Return ``True`` when GPU ``device_id`` is visible and healthy."""

    if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
        return False
    engine_avail = _engine_device_available(device_id)
    if engine_avail is not None:
        return engine_avail
    return gpu_device_count() > device_id


def detect_gpu_device() -> str | None:
    """Return a canonical GPU device specifier (e.g. ``cuda:0`` or ``gpu:0``), or ``None``."""

    count, backend, via_engine = _probe_devices_with_backend()
    if count <= 0:
        return None
    if via_engine:
        avail = _engine_device_available(0)
        if avail is False:
            return None
    if backend == "cuda":
        return "cuda:0"
    if backend in ("rocm", "metal"):
        return "gpu:0"
    return "gpu:0"


def resolve_device(preferred: str | None = None) -> str:
    """Normalize and resolve a device preference (``auto``, ``cpu``, ``gpu``, ``cuda:N``, ``gpu:N``, ``metal:N``)."""

    raw = preferred
    if raw is None:
        env_device = os.environ.get("TENZZA_DEVICE", "").strip()
        raw = env_device if env_device else "auto"

    if not isinstance(raw, str):
        raise ValueError(
            f"device must be auto, cpu, gpu, cuda:N, gpu:N, or metal:N; got {raw!r}"
        )
    normalized = raw.strip().lower()
    if not DEVICE_PATTERN.fullmatch(normalized):
        raise ValueError(
            f"device must be auto, cpu, gpu, cuda:N, gpu:N, or metal:N; got {raw!r}"
        )

    if normalized == "cpu":
        return "cpu"
    if ":" in normalized:
        return normalized
    if normalized == "gpu":
        detected = detect_gpu_device()
        return detected if detected is not None else "gpu"
    detected = detect_gpu_device()
    return detected if detected is not None else "cpu"


__all__ = [
    "BACKEND_NAMES",
    "DEVICE_PATTERN",
    "DeviceInfo",
    "PACKAGE_DIR",
    "PROJECT_ROOT",
    "default_cpu_threads",
    "detect_gpu_device",
    "engine_library_filename",
    "engine_library_path",
    "extension_path",
    "find_engine_library",
    "find_extension_path",
    "gpu_device_count",
    "is_gpu_available",
    "query_device_info",
    "resolve_device",
]
