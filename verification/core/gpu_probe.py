# SPDX-License-Identifier: Apache-2.0
"""Shared zero-PyTorch GPU probe and anti-false-green guard for verification."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = PROJECT_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))


def engine_library_name() -> str:
    """Return the platform-specific libtenzza_engine shared library filename."""
    if sys.platform == "darwin":
        return "libtenzza_engine.dylib"
    if sys.platform.startswith("win"):
        return "tenzza_engine.dll"
    return "libtenzza_engine.so"


def find_extension_path(root: Path | None = None) -> Path:
    """Resolve tenzza.duckdb_extension honoring TENZZA_EXTENSION_PATH."""
    env_path = os.environ.get("TENZZA_EXTENSION_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()
    base = Path(root).resolve() if root is not None else PROJECT_ROOT
    return (
        base
        / "extension"
        / "build"
        / "release"
        / "extension"
        / "tenzza"
        / "tenzza.duckdb_extension"
    )


def _import_probe():
    """Import tenzza._probe directly (shared probe contract)."""
    from tenzza import _probe  # type: ignore[import-not-found]
    return _probe


def find_engine_library(root: Path | None = None) -> Path | None:
    """Resolve libtenzza_engine.{so,dylib,dll} via tenzza._probe."""
    if root is not None:
        candidate = Path(root).resolve() / "engine" / "build" / engine_library_name()
        if candidate.is_file():
            return candidate
    try:
        lib = _import_probe().find_engine_library()
        if lib is not None:
            return Path(lib)
    except Exception:
        pass
    env_lib = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if env_lib:
        p = Path(env_lib).expanduser().resolve()
        if p.is_file():
            return p
    default_lib = PROJECT_ROOT / "engine" / "build" / engine_library_name()
    return default_lib if default_lib.is_file() else None


def gpu_device_count() -> int:
    """Return visible GPU device count via tenzza._probe (zero PyTorch)."""
    try:
        return int(_import_probe().gpu_device_count())
    except Exception:
        pass
    lib_path = find_engine_library()
    if lib_path is not None and lib_path.is_file():
        try:
            lib = ctypes.CDLL(str(lib_path))
            fn = lib.tenzza_device_count
            fn.argtypes = [ctypes.POINTER(ctypes.c_int32)]
            fn.restype = ctypes.c_int32
            cnt = ctypes.c_int32(0)
            if int(fn(ctypes.byref(cnt))) == 0 and cnt.value >= 0:
                return int(cnt.value)
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if res.returncode == 0:
                lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
                return len(lines)
        except Exception:
            pass
    return 0


def is_gpu_available(device_id: int = 0) -> bool:
    """Return True iff the given GPU device index is usable via tenzza._probe."""
    try:
        return bool(_import_probe().is_gpu_available(device_id))
    except Exception:
        pass
    lib_path = find_engine_library()
    if lib_path is not None and lib_path.is_file():
        try:
            lib = ctypes.CDLL(str(lib_path))
            fn = lib.tenzza_device_available
            fn.argtypes = [ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
            fn.restype = ctypes.c_int32
            err = ctypes.create_string_buffer(256)
            return int(fn(int(device_id), err, len(err))) == 1
        except Exception:
            pass
    return gpu_device_count() > int(device_id)


def _parse_gpu_index(raw: str) -> int | None:
    norm = raw.strip().lower()
    if norm == "gpu":
        return 0
    match = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", norm)
    if match:
        return int(match.group(1))
    return None


def detect_gpu_device() -> str | None:
    """Detect an available CUDA/ROCm/Metal GPU device, honoring CPU overrides."""
    raw = (
        os.environ.get("TENZZA_TEST_DEVICE")
        or os.environ.get("TENZZA_DEVICE")
        or ""
    ).strip().lower()
    if raw == "cpu":
        return None
    if raw and raw != "auto":
        idx = _parse_gpu_index(raw)
        if idx is not None:
            return f"cuda:{idx}" if is_gpu_available(idx) else None
    if is_gpu_available(0):
        return "cuda:0"
    return None


def resolve_device(preferred: str | None = None) -> str:
    """Resolve target execution device ('cpu' or 'cuda:N')."""
    if preferred is not None:
        norm = preferred.strip().lower()
        if norm == "cpu":
            return "cpu"
        if norm == "auto":
            return detect_gpu_device() or "cpu"
        idx = _parse_gpu_index(norm)
        if idx is not None:
            return f"cuda:{idx}"
        raise ValueError(
            f"Unsupported device {preferred!r}; expected 'cpu', 'auto', 'gpu', or 'cuda:N'"
        )
    return detect_gpu_device() or "cpu"


def is_gpu_device(device: str) -> bool:
    """Return True iff device targets a GPU ('gpu', 'cuda:N', 'gpu:N', 'rocm:N', 'hip:N')."""
    norm = str(device).strip().lower()
    return norm == "gpu" or norm.startswith(("cuda:", "gpu:", "rocm:", "hip:"))


class _TenzzaDeviceInfo(ctypes.Structure):
    """Pure-C ABI mirror of TenzzaDeviceInfo (engine/include/tenzza_version.h)."""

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


_BACKEND_NAMES = {
    0: "unknown",
    1: "cuda",
    2: "rocm",
    3: "metal",
}


def device_details(device: str, *, root: Path | None = None) -> dict[str, Any]:
    """Probe hardware device details via tenzza_device_info / CLI (zero PyTorch)."""
    norm = resolve_device(device) if device != "cpu" else "cpu"
    if norm == "cpu":
        return {"device": "cpu", "gpu_executed": False}
    idx = _parse_gpu_index(norm)
    if idx is None:
        raise ValueError(f"Unsupported GPU device {device!r}")
    if not is_gpu_available(idx):
        raise RuntimeError(f"Requested GPU unavailable: {device}")

    details: dict[str, Any] = {
        "device": norm,
        "device_index": idx,
        "backend": "unknown",
        "gpu": None,
        "driver": None,
        "vram_bytes": None,
        "l2_cache_bytes": None,
        "units": None,
        "warp_size": None,
        "max_shared_mem_per_block": None,
        "unified_memory": None,
    }

    lib_path = find_engine_library(root)
    if lib_path is not None and lib_path.is_file():
        try:
            lib = ctypes.CDLL(str(lib_path))
            fn = getattr(lib, "tenzza_device_info", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_int32, ctypes.POINTER(_TenzzaDeviceInfo)]
                fn.restype = ctypes.c_int32
                info = _TenzzaDeviceInfo()
                if fn(idx, ctypes.byref(info)) == 0:
                    name = info.name.decode("utf-8", errors="replace").strip("\x00").strip()
                    details.update(
                        backend=_BACKEND_NAMES.get(int(info.backend_kind), "unknown"),
                        gpu=name or None,
                        vram_bytes=int(info.total_vram_bytes) or None,
                        l2_cache_bytes=int(info.l2_cache_bytes) or None,
                        units=int(info.multiprocessor_count) or None,
                        warp_size=int(info.warp_size) or None,
                        max_shared_mem_per_block=int(info.max_shared_mem_per_block) or None,
                        unified_memory=bool(info.unified_memory),
                    )
        except Exception:
            pass

    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={idx}",
                    "--query-gpu=name,driver_version,memory.total,uuid",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.splitlines()[0].split(",")]
                if len(parts) >= 4:
                    if not details["gpu"]:
                        details["gpu"] = parts[0]
                    details["driver"] = parts[1]
                    if not details["vram_bytes"]:
                        details["vram_bytes"] = int(float(parts[2]) * 1024 * 1024)
                    details["gpu_uuid"] = parts[3]
                    if details["backend"] == "unknown":
                        details["backend"] = "cuda"
        except Exception:
            pass
    return details


def query_gpu_used_vram_mib(device_id: int = 0) -> float | None:
    """Sample current GPU memory.used in MiB via nvidia-smi (zero PyTorch)."""
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={device_id}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return float(res.stdout.splitlines()[0].strip())
        except Exception:
            pass
    return None


def require_gpu_executed(
    summary: dict[str, Any],
    *,
    device: str | None = None,
    context: str = "verification campaign",
) -> None:
    """Fail-closed anti-false-green guard asserting GPU cases actually executed.

    On GPU targets (or GPU hosts when device is not explicitly 'cpu'), raises
    RuntimeError if ``summary['gpu_cases_executed'] <= 0``.
    """
    eff_device = device
    if eff_device is None:
        hw = summary.get("hardware")
        if isinstance(hw, dict) and hw.get("device"):
            eff_device = str(hw["device"])
    if eff_device is not None and str(eff_device).strip().lower() == "cpu":
        return
    should_require = (
        is_gpu_device(eff_device) if eff_device is not None else is_gpu_available(0)
    )
    if not should_require:
        return
    executed = int(summary.get("gpu_cases_executed", 0) or 0)
    if executed <= 0:
        raise RuntimeError(
            f"Anti-false-green guard triggered for {context}: device={eff_device!r} "
            f"reported gpu_cases_executed={executed} (expected > 0). "
            f"Summary keys={sorted(summary.keys())}"
        )




class TenzzaDeviceMemory:
    """Portable zero-PyTorch device allocator backed solely by libtenzza_engine C ABI.

    Uses ``tenzza_device_{count,alloc,free,memset,sync}`` and ``tenzza_memcpy_{h2d,d2h}``
    exported directly from ``libtenzza_engine.{so,dylib,dll}`` without opening any
    external vendor runtime shared library.
    """

    REQUIRED_SYMBOLS: tuple[str, ...] = (
        "tenzza_device_count",
        "tenzza_device_alloc",
        "tenzza_device_free",
        "tenzza_memcpy_h2d",
        "tenzza_memcpy_d2h",
        "tenzza_device_memset",
        "tenzza_device_sync",
    )

    def __init__(self, lib: Any, *, device_id: int = 0, track: bool = True) -> None:
        self.lib = lib
        self.device_id = int(device_id)
        self._track = bool(track)
        self._ptrs: list[int] = []

        self._device_count = lib.tenzza_device_count
        self._device_count.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        self._device_count.restype = ctypes.c_int32

        self._alloc = lib.tenzza_device_alloc
        self._alloc.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
        ]
        self._alloc.restype = ctypes.c_int32

        self._free = lib.tenzza_device_free
        self._free.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self._free.restype = ctypes.c_int32

        self._h2d = lib.tenzza_memcpy_h2d
        self._h2d.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
        ]
        self._h2d.restype = ctypes.c_int32

        self._d2h = lib.tenzza_memcpy_d2h
        self._d2h.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
        ]
        self._d2h.restype = ctypes.c_int32

        self._memset = lib.tenzza_device_memset
        self._memset.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_int32,
        ]
        self._memset.restype = ctypes.c_int32

        self._sync = lib.tenzza_device_sync
        self._sync.argtypes = [ctypes.c_int32]
        self._sync.restype = ctypes.c_int32

    def device_count(self) -> int:
        cnt = ctypes.c_int32(0)
        rc = int(self._device_count(ctypes.byref(cnt)))
        return int(cnt.value) if rc == 0 else 0

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p(0)
        req = max(1, int(nbytes))
        rc = int(self._alloc(ctypes.c_uint64(req), ctypes.byref(ptr), self.device_id))
        assert rc == 0, f"tenzza_device_alloc({req}) failed: {rc}"
        addr = int(ptr.value or 0)
        if self._track and addr:
            self._ptrs.append(addr)
        return addr

    def free(self, addr: int) -> None:
        if addr:
            rc = int(self._free(ctypes.c_void_p(int(addr)), self.device_id))
            assert rc == 0, f"tenzza_device_free({addr:#x}) failed: {rc}"

    def memset(self, addr: int, byte_val: int, nbytes: int) -> None:
        if nbytes > 0:
            rc = int(
                self._memset(
                    ctypes.c_void_p(int(addr)),
                    int(byte_val),
                    ctypes.c_uint64(int(nbytes)),
                    self.device_id,
                )
            )
            assert rc == 0, f"tenzza_device_memset({nbytes}) failed: {rc}"

    def upload(self, arr: Any) -> int:
        import numpy as np

        c = np.ascontiguousarray(arr)
        addr = self.alloc(max(1, int(c.nbytes)))
        if c.nbytes > 0:
            rc = int(
                self._h2d(
                    ctypes.c_void_p(addr),
                    ctypes.c_void_p(int(c.ctypes.data)),
                    ctypes.c_uint64(int(c.nbytes)),
                    self.device_id,
                )
            )
            assert rc == 0, f"tenzza_memcpy_h2d({c.nbytes}) failed: {rc}"
        return addr

    def download(self, addr: int, shape: int | tuple[int, ...], dtype: Any) -> Any:
        import numpy as np

        out = np.empty(shape, dtype=dtype)
        if out.nbytes > 0:
            rc = int(
                self._d2h(
                    ctypes.c_void_p(int(out.ctypes.data)),
                    ctypes.c_void_p(int(addr)),
                    ctypes.c_uint64(int(out.nbytes)),
                    self.device_id,
                )
            )
            assert rc == 0, f"tenzza_memcpy_d2h({out.nbytes}) failed: {rc}"
        return out

    def sync(self) -> None:
        rc = int(self._sync(self.device_id))
        assert rc == 0, f"tenzza_device_sync({self.device_id}) failed: {rc}"

    def free_all(self) -> None:
        self.sync()
        while self._ptrs:
            self.free(self._ptrs.pop())


__all__ = [
    "PROJECT_ROOT",
    "TenzzaDeviceMemory",
    "detect_gpu_device",
    "device_details",
    "engine_library_name",
    "find_engine_library",
    "find_extension_path",
    "gpu_device_count",
    "is_gpu_available",
    "is_gpu_device",
    "query_gpu_used_vram_mib",
    "require_gpu_executed",
    "resolve_device",
]
