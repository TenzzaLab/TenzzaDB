"""Query-independent calibration for compatibility range transport.

The calibration writes deterministic temporary bytes on the storage
filesystem, compares the production mmap/H2D shape with KvikIO compatibility
reads, evicts every measured range between trials, and caches only the timing
policy. It never opens table resources or inspects a query plan.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import hashlib
import json
import mmap
import os
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np
import torch


MIB = 1 << 20
SCHEMA_VERSION = 1
DEFAULT_SIZES_MIB = (4, 8, 16, 32, 64, 128)
DEFAULT_RANGE_COUNTS = (1, 2, 4, 8)


def partition_ranges(
    total_bytes: int,
    range_count: int,
) -> tuple[tuple[int, int], ...]:
    if total_bytes < range_count:
        raise ValueError('total bytes must be at least the range count')
    base, remainder = divmod(total_bytes, range_count)
    output = []
    offset = 0
    for index in range(range_count):
        size = base + (1 if index < remainder else 0)
        output.append((offset, size))
        offset += size
    return tuple(output)


def recommend_threshold(
    rows: list[dict],
    sizes_mib: tuple[int, ...],
    range_counts: tuple[int, ...],
    required_speedup: float,
) -> int | None:
    """Return the smallest total-size suffix that wins for every shape."""
    ratios = {
        (int(row['total_mib']), int(row['range_count'])):
            float(row['paired_ratio_kvikio_over_mmap'])
        for row in rows
    }
    limit = 1.0 - required_speedup
    for candidate in sizes_mib:
        suffix = [size for size in sizes_mib if size >= candidate]
        if all(
            ratios.get((size, count), float('inf')) <= limit
            for size in suffix
            for count in range_counts
        ):
            return candidate
    return None


def recommend_thresholds_by_range_count(
    rows: list[dict],
    sizes_mib: tuple[int, ...],
    range_counts: tuple[int, ...],
    required_speedup: float,
) -> dict[int, int | None]:
    return {
        count: recommend_threshold(
            rows, sizes_mib, (count,), required_speedup)
        for count in range_counts
    }


def _write_allocated_file(path: Path, nbytes: int) -> None:
    chunk_bytes = min(4 * MIB, nbytes)
    pattern = np.arange(chunk_bytes, dtype=np.uint8).tobytes()
    remaining = nbytes
    with path.open('wb', buffering=0) as handle:
        while remaining:
            current = min(remaining, chunk_bytes)
            handle.write(pattern[:current])
            remaining -= current
        os.fsync(handle.fileno())


def _evict(path: Path, ranges: tuple[tuple[int, int], ...]) -> None:
    if not hasattr(os, 'posix_fadvise') or not hasattr(os, 'POSIX_FADV_DONTNEED'):
        raise RuntimeError('POSIX_FADV_DONTNEED is required for calibration')
    descriptor = os.open(path, os.O_RDONLY)
    try:
        for offset, nbytes in ranges:
            os.posix_fadvise(
                descriptor, offset, nbytes, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)


def _samples(tensors: list[torch.Tensor]) -> tuple[tuple[int, ...], ...]:
    output = []
    for tensor in tensors:
        count = tensor.numel()
        positions = sorted({0, count // 2, count - 1}) if count else []
        output.append(tuple(int(tensor[position].item()) for position in positions))
    return tuple(output)


def _configure_kvikio(workers: int):
    try:
        import kvikio
        import kvikio.defaults as kvikio_defaults
    except ImportError as exc:
        raise RuntimeError('KvikIO is unavailable') from exc
    kvikio_defaults.set({'num_threads': int(workers)})
    return kvikio


def _prewarm_kvikio(kvikio, path: Path, device: torch.device, workers: int) -> None:
    request_count = min(4, max(1, workers // 2))
    request_bytes = min(64 * MIB, path.stat().st_size // request_count)
    ranges = tuple(
        (index * request_bytes, request_bytes)
        for index in range(request_count)
    )

    def load(item):
        offset, nbytes = item
        tensor = torch.empty(nbytes, dtype=torch.uint8, device=device)
        with kvikio.CuFile(str(path), 'r') as handle:
            read_bytes = handle.read(tensor, file_offset=offset)
        if int(read_bytes) != nbytes:
            raise RuntimeError('KvikIO prewarm returned a short read')
        return tensor

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=request_count
    ) as executor:
        tensors = list(executor.map(load, ranges))
    torch.cuda.synchronize(device)
    del tensors
    gc.collect()
    torch.cuda.empty_cache()


def _mmap_h2d(
    path: Path,
    ranges: tuple[tuple[int, int], ...],
    device: torch.device,
    workers: int,
) -> tuple[float, tuple[tuple[int, ...], ...]]:
    descriptor = os.open(path, os.O_RDONLY)
    mapped = mmap.mmap(descriptor, 0, access=mmap.ACCESS_COPY)
    started = time.perf_counter()
    try:
        def load(item):
            offset, nbytes = item
            host = np.frombuffer(
                mapped, dtype=np.uint8, count=nbytes, offset=offset)
            return torch.from_numpy(host).to(device=device)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(workers, len(ranges))
        ) as executor:
            tensors = list(executor.map(load, ranges))
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        samples = _samples(tensors)
        del tensors
    finally:
        mapped.close()
        os.close(descriptor)
    return seconds, samples


def _kvikio_h2d(
    kvikio,
    path: Path,
    ranges: tuple[tuple[int, int], ...],
    device: torch.device,
    workers: int,
) -> tuple[float, tuple[tuple[int, ...], ...]]:
    started = time.perf_counter()

    def load(item):
        offset, nbytes = item
        tensor = torch.empty(nbytes, dtype=torch.uint8, device=device)
        with kvikio.CuFile(str(path), 'r') as handle:
            read_bytes = handle.read(tensor, file_offset=offset)
        if int(read_bytes) != nbytes:
            raise RuntimeError(f'Expected to read {nbytes} bytes, got {read_bytes}')
        return tensor

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(workers, len(ranges))
    ) as executor:
        tensors = list(executor.map(load, ranges))
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    samples = _samples(tensors)
    del tensors
    return seconds, samples


def run_calibration(
    directory: Path,
    *,
    device: torch.device,
    sizes_mib: tuple[int, ...] = DEFAULT_SIZES_MIB,
    range_counts: tuple[int, ...] = DEFAULT_RANGE_COUNTS,
    trials: int = 3,
    workers: int = 8,
    required_speedup: float = 0.05,
) -> dict:
    """Measure and return a conservative compatibility transport policy."""
    if trials < 3:
        raise ValueError('calibration requires at least three trials')
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('transport calibration requires CUDA')
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    kvikio = _configure_kvikio(workers)
    descriptor, raw_path = tempfile.mkstemp(
        prefix='.tcr-transport-calibration-', suffix='.bin', dir=directory)
    os.close(descriptor)
    path = Path(raw_path)
    rows = []
    started = time.perf_counter()
    try:
        _write_allocated_file(path, max(sizes_mib) * MIB)
        _prewarm_kvikio(kvikio, path, device, workers)
        for total_mib in sizes_mib:
            for range_count in range_counts:
                ranges = partition_ranges(total_mib * MIB, range_count)
                paired = []
                mmap_times = []
                kvikio_times = []
                for trial in range(trials):
                    order = (
                        ('mmap', 'kvikio')
                        if trial % 2 == 0 else ('kvikio', 'mmap')
                    )
                    observed = {}
                    samples = {}
                    for method in order:
                        _evict(path, ranges)
                        if method == 'mmap':
                            seconds, sample = _mmap_h2d(
                                path, ranges, device, workers)
                            mmap_times.append(seconds)
                        else:
                            seconds, sample = _kvikio_h2d(
                                kvikio, path, ranges, device, workers)
                            kvikio_times.append(seconds)
                        observed[method] = seconds
                        samples[method] = sample
                        gc.collect()
                    if samples['mmap'] != samples['kvikio']:
                        raise RuntimeError('transport methods returned different bytes')
                    paired.append(observed['kvikio'] / observed['mmap'])
                rows.append({
                    'total_mib': total_mib,
                    'range_count': range_count,
                    'range_mib': total_mib / range_count,
                    'trials': trials,
                    'mmap_median_ms': statistics.median(mmap_times) * 1000,
                    'kvikio_median_ms': statistics.median(kvikio_times) * 1000,
                    'paired_ratio_kvikio_over_mmap': statistics.median(paired),
                    'kvikio_wins': sum(value < 1.0 for value in paired),
                })
    finally:
        path.unlink(missing_ok=True)

    by_count = recommend_thresholds_by_range_count(
        rows, sizes_mib, range_counts, required_speedup)
    return {
        'schema_version': SCHEMA_VERSION,
        'duration_seconds': time.perf_counter() - started,
        'directory': str(directory),
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device),
        'workers': workers,
        'sizes_mib': sizes_mib,
        'range_counts': range_counts,
        'trials': trials,
        'required_speedup': required_speedup,
        'recommended_threshold_mib': recommend_threshold(
            rows, sizes_mib, range_counts, required_speedup),
        'recommended_thresholds_mib_by_range_count': by_count,
        'recommended_single_range_mib': by_count.get(1),
        'rows': rows,
    }


def _storage_directory(storage_root: str) -> Path:
    candidate = Path(storage_root).expanduser().resolve()
    while not candidate.is_dir():
        if candidate.parent == candidate:
            return Path(tempfile.gettempdir())
        candidate = candidate.parent
    return candidate


def _fingerprint(directory: Path, device: torch.device, workers: int) -> dict:
    import kvikio

    properties = torch.cuda.get_device_properties(device)
    return {
        'schema_version': SCHEMA_VERSION,
        'filesystem_device': int(directory.stat().st_dev),
        'gpu_name': properties.name,
        'gpu_capability': [properties.major, properties.minor],
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'kvikio_version': getattr(kvikio, '__version__', 'unknown'),
        'workers': workers,
        'sizes_mib': list(DEFAULT_SIZES_MIB),
        'range_counts': list(DEFAULT_RANGE_COUNTS),
        'trials': 3,
        'required_speedup': 0.05,
    }


@contextlib.contextmanager
def _cache_lock(path: Path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def apply_compat_transport_calibration() -> dict | None:
    """Load or run calibration, then update in-process transport thresholds."""
    import config

    if not getattr(config, 'gds_compat_auto_calibrate', True):
        config.gds_compat_calibration_status = 'disabled'
        return None
    if not (
        config.use_kvikio
        and config.transport_mode == 'auto'
        and torch.cuda.is_available()
    ):
        config.gds_compat_calibration_status = 'ineligible'
        return None
    if (
        'TCR_GDS_THRESHOLD_BYTES' in os.environ
        or 'TCR_GDS_COMPAT_PACKED_BATCH_THRESHOLD_BYTES' in os.environ
    ):
        config.gds_compat_calibration_status = 'explicit'
        return None

    directory = _storage_directory(config.storage_root)
    device = torch.device(config.master_device)
    workers = int(config.gds_num_threads)
    try:
        fingerprint = _fingerprint(directory, device, workers)
        digest = hashlib.sha256(
            json.dumps(fingerprint, sort_keys=True).encode('utf-8')
        ).hexdigest()[:20]
        cache_root = Path(os.getenv(
            'TCR_GDS_COMPAT_CALIBRATION_CACHE_DIR',
            str(Path.home() / '.cache' / 'tcr'),
        )).expanduser()
        cache_path = cache_root / f'compat-transport-{digest}.json'
        lock_path = cache_path.with_suffix('.lock')
        refresh = os.getenv(
            'TCR_GDS_COMPAT_CALIBRATION_REFRESH', '0'
        ).strip().lower() in {'1', 'true', 'yes', 'on'}
        with _cache_lock(lock_path):
            result = None
            source = 'measured'
            if cache_path.is_file() and not refresh:
                try:
                    cached = json.loads(cache_path.read_text(encoding='utf-8'))
                except (OSError, TypeError, ValueError):
                    cached = {}
                if cached.get('fingerprint') == fingerprint:
                    result = cached.get('result')
                    source = 'cache'
            if result is None:
                result = run_calibration(
                    directory,
                    device=device,
                    workers=workers,
                )
                payload = {'fingerprint': fingerprint, 'result': result}
                cache_root.mkdir(parents=True, exist_ok=True)
                descriptor, temp_name = tempfile.mkstemp(
                    prefix=f'.{cache_path.name}.', dir=cache_root)
                try:
                    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
                        json.dump(payload, handle, sort_keys=True)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temp_name, cache_path)
                finally:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(temp_name)

        batch_mib = result.get('recommended_threshold_mib')
        range_mib = result.get('recommended_single_range_mib')
        if batch_mib is None or range_mib is None:
            config.gds_compat_calibration_status = 'inconclusive'
            return result
        config.gds_compat_packed_batch_threshold = int(batch_mib) * MIB
        config.gds_threshold = int(range_mib) * MIB
        config.gds_compat_calibration_status = source
        return result
    except Exception as exc:
        # Calibration is an optimization only. Preserve validated defaults on
        # unsupported filesystems, optional dependency failures, or I/O noise.
        config.gds_compat_calibration_status = f'fallback:{type(exc).__name__}'
        return None
