# SPDX-License-Identifier: Apache-2.0
"""Portable device memory & sync helpers backed by ``libtenzza_engine`` C11 ABI.

Uses ``tenzza_device_{count,alloc,free,memset,sync}`` and
``tenzza_memcpy_{h2d,d2h}`` directly from ``libtenzza_engine.{so,dylib,dll}``
with zero dynamic vendor runtime ``CDLL`` dependencies.
"""

from __future__ import annotations

import ctypes
import numpy as np


def bind_engine_device_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind the portable device probe, allocation, memset, copy, and sync symbols."""
    lib.tenzza_device_count.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    lib.tenzza_device_count.restype = ctypes.c_int32

    lib.tenzza_device_alloc.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32,
    ]
    lib.tenzza_device_alloc.restype = ctypes.c_int32

    lib.tenzza_device_free.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.tenzza_device_free.restype = ctypes.c_int32

    lib.tenzza_memcpy_h2d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
    ]
    lib.tenzza_memcpy_h2d.restype = ctypes.c_int32

    lib.tenzza_memcpy_d2h.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
    ]
    lib.tenzza_memcpy_d2h.restype = ctypes.c_int32

    lib.tenzza_device_memset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int32,
    ]
    lib.tenzza_device_memset.restype = ctypes.c_int32

    lib.tenzza_device_sync.argtypes = [ctypes.c_int32]
    lib.tenzza_device_sync.restype = ctypes.c_int32
    return lib


class EngineGpuMemory:
    """Scoped GPU memory helper backed solely by ``libtenzza_engine`` C ABI."""

    def __init__(self, engine_lib: ctypes.CDLL, device_id: int = 0) -> None:
        self.engine = bind_engine_device_abi(engine_lib)
        self.device_id = int(device_id)
        self._ptrs: list[int] = []

    def device_count(self) -> int:
        cnt = ctypes.c_int32(0)
        rc = self.engine.tenzza_device_count(ctypes.byref(cnt))
        return int(cnt.value) if rc == 0 else 0

    def sync(self) -> None:
        rc = self.engine.tenzza_device_sync(self.device_id)
        assert rc == 0, f"tenzza_device_sync({self.device_id}) failed with rc={rc}"

    def alloc(self, nbytes: int, fill_byte: int | None = None) -> int:
        alloc_size = max(1, int(nbytes))
        ptr = ctypes.c_void_p(0)
        rc = self.engine.tenzza_device_alloc(alloc_size, ctypes.byref(ptr), self.device_id)
        assert rc == 0, f"tenzza_device_alloc({alloc_size}) failed with rc={rc}"
        addr = int(ptr.value)
        self._ptrs.append(addr)
        if fill_byte is not None:
            rc = self.engine.tenzza_device_memset(
                ctypes.c_void_p(addr), int(fill_byte), alloc_size, self.device_id
            )
            assert rc == 0, f"tenzza_device_memset failed with rc={rc}"
        return addr

    def free(self, addr: int) -> None:
        if addr:
            rc = self.engine.tenzza_device_free(ctypes.c_void_p(addr), self.device_id)
            assert rc == 0, f"tenzza_device_free failed with rc={rc}"

    def memset(self, addr: int, byte_val: int, nbytes: int) -> None:
        if nbytes > 0:
            rc = self.engine.tenzza_device_memset(
                ctypes.c_void_p(addr), int(byte_val), int(nbytes), self.device_id
            )
            assert rc == 0, f"tenzza_device_memset failed with rc={rc}"

    def upload(self, arr: np.ndarray) -> int:
        c_arr = np.ascontiguousarray(arr)
        nbytes = c_arr.nbytes
        addr = self.alloc(max(1, nbytes))
        if nbytes > 0:
            rc = self.engine.tenzza_memcpy_h2d(
                ctypes.c_void_p(addr),
                ctypes.c_void_p(c_arr.ctypes.data),
                nbytes,
                self.device_id,
            )
            assert rc == 0, f"tenzza_memcpy_h2d({nbytes}) failed with rc={rc}"
        return addr

    def download(
        self, addr: int, shape: tuple[int, ...] | int, dtype
    ) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        if out.nbytes > 0:
            rc = self.engine.tenzza_memcpy_d2h(
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_void_p(addr),
                out.nbytes,
                self.device_id,
            )
            assert rc == 0, f"tenzza_memcpy_d2h({out.nbytes}) failed with rc={rc}"
        return out

    def download_struct(self, addr: int, cls: type[ctypes.Structure]):
        obj = cls()
        rc = self.engine.tenzza_memcpy_d2h(
            ctypes.byref(obj),
            ctypes.c_void_p(addr),
            ctypes.sizeof(cls),
            self.device_id,
        )
        assert rc == 0, f"tenzza_memcpy_d2h(struct) failed with rc={rc}"
        return obj

    def free_all(self) -> None:
        self.engine.tenzza_device_sync(self.device_id)
        while self._ptrs:
            addr = self._ptrs.pop()
            if addr:
                self.engine.tenzza_device_free(ctypes.c_void_p(addr), self.device_id)
