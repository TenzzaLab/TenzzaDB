"""Optional GDS transport for manifest-addressed Arena ranges.

This module deliberately owns no storage-format policy. Callers provide a
validated Arena path, byte offset, byte count, dtype, and logical shape. GDS
availability is resolved lazily so importing the storage stack never allocates
GPU memory, writes probe files, or performs filesystem discovery.
"""

from __future__ import annotations

import concurrent.futures
import gc
import os
import sys
import tempfile
from functools import lru_cache
from typing import Optional, Tuple

import torch

import config


_transport_ready: Optional[bool] = None
_compat_pool_ready: Optional[bool] = None


@lru_cache(maxsize=1)
def _kvikio_module():
    """Import and validate the optional transport backend on first use."""
    if sys.platform != 'linux':
        raise RuntimeError('GDS is supported only on Linux')
    if not torch.cuda.is_available():
        raise RuntimeError('GDS requires a CUDA device')
    try:
        import kvikio
        import kvikio.defaults as kvikio_defaults
    except ImportError as exc:
        raise RuntimeError('KvikIO is unavailable') from exc
    try:
        kvikio_defaults.set({'num_threads': int(config.gds_num_threads)})
    except Exception as exc:
        raise RuntimeError('KvikIO thread-pool configuration failed') from exc
    return kvikio


def should_use_gds_range(
    file_path: str,
    nbytes: int,
    *,
    allow_compat: bool = False,
) -> bool:
    """Return whether a planned packed Arena range may use KvikIO."""
    return bool(
        config.use_kvikio
        and allow_compat
        and _transport_ready is not False
        and int(nbytes) >= int(config.gds_threshold)
        and os.path.isfile(file_path)
    )


def prewarm_gds_transport() -> bool:
    """Initialize KvikIO outside Cold with a query-independent 4 KiB round trip."""
    global _transport_ready
    if not config.use_kvikio:
        return False
    if _transport_ready is not None:
        return _transport_ready

    path = None
    try:
        kvikio = _kvikio_module()
        path = os.path.join(
            tempfile.gettempdir(), f'tcr-kvikio-prewarm-{os.getpid()}.bin')
        source = torch.zeros(1024, dtype=torch.float32, device=config.master_device)
        with kvikio.CuFile(path, 'w') as handle:
            written_bytes = handle.write(source)
        if int(written_bytes) != 4096:
            raise RuntimeError(
                f'KvikIO prewarm expected to write 4096 bytes, got {written_bytes}')
        buffer = torch.empty(1024, dtype=torch.float32, device=config.master_device)
        with kvikio.CuFile(path, 'r') as handle:
            read_bytes = handle.read(buffer)
        if int(read_bytes) != 4096:
            raise RuntimeError(
                f'KvikIO prewarm expected 4096 bytes, got {read_bytes}')
        torch.cuda.synchronize(buffer.device)
        _transport_ready = True
    except Exception:
        _transport_ready = False
    finally:
        if path is not None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
    return _transport_ready


def _compat_prewarm_directory() -> str:
    """Choose the storage filesystem without opening benchmark resources."""
    candidate = os.path.abspath(str(config.storage_root))
    while not os.path.isdir(candidate):
        parent = os.path.dirname(candidate)
        if parent == candidate:
            return tempfile.gettempdir()
        candidate = parent
    return candidate


def prewarm_gds_compat_pool() -> bool:
    """Prime generic large compatibility reads outside the Cold boundary.

    KvikIO's compatibility path lazily initializes state for concurrent large
    reads. A 4 KiB capability probe does not exercise that path, so the first
    real query otherwise pays the one-time cost. This warmup uses only sparse
    zero-filled temporary ranges whose fixed size and concurrency come from
    transport configuration; it never opens an Arena or inspects a query plan.
    """
    global _compat_pool_ready
    if not config.use_kvikio:
        return False
    if _compat_pool_ready is not None:
        return _compat_pool_ready
    if not prewarm_gds_transport():
        _compat_pool_ready = False
        return False

    path = None
    buffers = []
    try:
        kvikio = _kvikio_module()
        request_count = min(
            int(config.gds_compat_prewarm_requests),
            max(1, int(config.gds_num_threads) // 2),
        )
        request_bytes = int(config.gds_compat_prewarm_bytes)
        directory = _compat_prewarm_directory()
        fd, path = tempfile.mkstemp(
            prefix='.tcr-kvikio-compat-prewarm-',
            suffix='.bin',
            dir=directory,
        )
        try:
            os.ftruncate(fd, request_count * request_bytes)
        finally:
            os.close(fd)

        buffers = [
            torch.empty(
                request_bytes,
                dtype=torch.uint8,
                device=config.master_device,
            )
            for _ in range(request_count)
        ]

        def read_range(index: int) -> int:
            with kvikio.CuFile(path, 'r') as handle:
                return int(handle.read(
                    buffers[index], file_offset=index * request_bytes))

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=request_count
        ) as executor:
            read_bytes = list(executor.map(read_range, range(request_count)))
        if any(value != request_bytes for value in read_bytes):
            raise RuntimeError(
                'KvikIO compatibility prewarm returned a short read')
        torch.cuda.synchronize(torch.device(config.master_device))
        _compat_pool_ready = True
    except Exception:
        _compat_pool_ready = False
    finally:
        buffers.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if path is not None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
    return _compat_pool_ready


def load_tensor_gds_range(
    file_path: str,
    dtype: torch.dtype,
    nbytes: int,
    offset: int,
    shape: Optional[Tuple[int, ...]] = None,
    device: str = 'cuda:0',
) -> torch.Tensor:
    """Read one validated Arena range directly into a CUDA tensor."""
    nbytes = int(nbytes)
    offset = int(offset)
    target = torch.device(device)
    if target.type != 'cuda':
        raise ValueError('GDS range loads require a CUDA target')
    if nbytes < 0 or offset < 0:
        raise ValueError('GDS range offset and length must be non-negative')

    element_size = torch.empty(0, dtype=dtype).element_size()
    if nbytes % element_size != 0:
        raise ValueError(
            f'Range size {nbytes} not divisible by element size {element_size}')
    count = nbytes // element_size
    normalized_shape = tuple(
        int(dim) for dim in ((count,) if shape is None else shape)
    )
    expected = 1
    for dim in normalized_shape:
        if dim < 0:
            raise ValueError('GDS range shape dimensions must be non-negative')
        expected *= dim
    if expected != count:
        raise ValueError(
            f'Range shape {normalized_shape} does not match {count} elements')

    tensor = torch.empty(normalized_shape, dtype=dtype, device=target)
    if nbytes == 0:
        return tensor

    kvikio = _kvikio_module()
    with kvikio.CuFile(file_path, 'r') as handle:
        read_bytes = handle.read(tensor, file_offset=offset)
    if int(read_bytes) != nbytes:
        raise RuntimeError(f'Expected to read {nbytes} bytes, got {read_bytes}')
    return tensor
