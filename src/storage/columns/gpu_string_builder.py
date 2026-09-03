"""GPU helpers for building TCR string columns from cuDF columns.

The functions in this module are intentionally optional: they are used by the
next JSON init prototype, but importing the storage package must not require
cuDF/CuPy to be present.
"""

from __future__ import annotations

import mmap
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import config

from src.storage.columns.column import CharColumn
from src.storage.datatype import DataType
from src.storage.columns.tensor_string import VarChar_String
from src.utils.init_profiler import profile_span, record_event


_DIRECT_CATEGORY_MAX_ROWS = int(
    os.getenv("TCR_JSON_GPU_DIRECT_CATEGORY_MAX_ROWS", "20000000")
)
_CATEGORY_PARTITIONS = int(os.getenv("TCR_JSON_GPU_CATEGORY_PARTITIONS", "32"))
_CATEGORY_CHUNK_ROWS = int(os.getenv("TCR_JSON_GPU_CATEGORY_CHUNK_ROWS", "5000000"))
_CATEGORY_PARTITION_TARGET_ROWS = int(
    os.getenv("TCR_JSON_GPU_CATEGORY_PARTITION_TARGET_ROWS", "1000000")
)
_CATEGORY_READ_BATCH_ROWS = int(
    os.getenv("TCR_JSON_GPU_CATEGORY_READ_BATCH_ROWS", "5000000")
)


def _discard_memmap_pages(*arrays: Any) -> None:
    """Release resident pages for disk-backed arrays without invalidating them."""
    if not hasattr(mmap, "MADV_DONTNEED"):
        return
    discarded = set()
    for array in arrays:
        current = array
        while current is not None:
            if isinstance(current, np.memmap):
                mapped = getattr(current, "_mmap", None)
                if mapped is not None and id(mapped) not in discarded:
                    mapped.madvise(mmap.MADV_DONTNEED)
                    discarded.add(id(mapped))
                break
            current = getattr(current, "base", None)


def _trim_cupy_allocator_cache(cupy: Any) -> int:
    """Release free CuPy blocks between bounded factorization batches."""
    enabled = os.getenv("TCR_JSON_GPU_TRIM_CUPY_POOL", "0").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return 0
    pool = cupy.get_default_memory_pool()
    before = int(pool.total_bytes())
    pool.free_all_blocks()
    return max(0, before - int(pool.total_bytes()))


def _record_gpu_allocator_snapshot(cupy: Any, stage: str, **extra: Any) -> None:
    enabled = os.getenv("TCR_JSON_GPU_PROFILE_ALLOCATOR", "0").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return
    free_bytes, total_bytes = cupy.cuda.runtime.memGetInfo()
    pool = cupy.get_default_memory_pool()
    record_event(
        "gpu_string_builder:allocator_snapshot", 0.0, stage=stage,
        device_used_bytes=int(total_bytes - free_bytes),
        cupy_pool_used_bytes=int(pool.used_bytes()),
        cupy_pool_total_bytes=int(pool.total_bytes()), **extra,
    )


def _native_rows_are_dense(rows: np.ndarray, row_count: int) -> bool:
    """Check row identity in bounded chunks without allocating a dense index."""
    if int(rows.size) != int(row_count):
        return False
    chunk_rows = 1_000_000
    for start in range(0, row_count, chunk_rows):
        end = min(row_count, start + chunk_rows)
        expected = np.arange(start, end, dtype=rows.dtype)
        if not np.array_equal(rows[start:end], expected):
            return False
    return True


def _require_gpu_deps():
    try:
        import cupy  # type: ignore
        import cudf  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on GPU environment
        raise RuntimeError("GPU string builder requires cudf and cupy") from exc
    return cudf, cupy


def _cupy_to_torch(array: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensor = torch.utils.dlpack.from_dlpack(array)
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    # Clone to detach from the cuDF/CuPy owner lifetime while keeping the copy
    # device-to-device. This is still much cheaper than host round-trips.
    return tensor.clone()


def _cudf_values_to_torch(values: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    _, cupy = _require_gpu_deps()
    array = cupy.asarray(values)
    if dtype is torch.bool:
        return _cupy_to_torch(array.astype("uint8"), dtype=torch.uint8).bool()
    if dtype is torch.int32 and array.dtype.kind == "u":
        array = array.astype("int32")
    return _cupy_to_torch(array, dtype=dtype)


def _series_from_native_slice(lengths: Any, chars: Any, start: int, end: int) -> Any:
    """Construct a cuDF string Series for one bounded native-buffer slice."""
    cudf, cupy = _require_gpu_deps()
    from cudf.core.buffer import as_buffer
    from cudf.core.column import NumericalColumn, StringColumn

    slice_lengths = lengths[start:end]
    byte_start = int(cupy.sum(lengths[:start], dtype=cupy.int64).item()) if start else 0
    byte_count = int(cupy.sum(slice_lengths, dtype=cupy.int64).item())
    offsets = cupy.empty(end - start + 1, dtype=cupy.int32)
    offsets[0] = 0
    offsets[1:] = cupy.cumsum(slice_lengths, dtype=cupy.int32)
    offsets_col = NumericalColumn(
        data=as_buffer(offsets), size=end - start + 1, dtype=np.dtype("int32")
    )
    string_col = StringColumn(
        data=as_buffer(chars[byte_start:byte_start + byte_count]),
        size=end - start, dtype=np.dtype("object"), children=(offsets_col,),
    )
    return cudf.Series._from_column(string_col)


def _series_from_host_native_slice(
    lengths: np.ndarray, starts: np.ndarray, chars: np.ndarray,
    start: int, end: int,
) -> Any:
    """Upload one bounded host-native string slice to cuDF."""
    _, cupy = _require_gpu_deps()
    slice_lengths = cupy.asarray(lengths[start:end], dtype=cupy.int32)
    if start < end:
        byte_start = int(starts[start])
        byte_end = int(starts[end - 1]) + int(lengths[end - 1])
    else:
        byte_start = byte_end = 0
    slice_chars = cupy.asarray(chars[byte_start:byte_end], dtype=cupy.uint8)
    return _series_from_native_slice(
        slice_lengths, slice_chars, 0, end - start,
    )


def _factorize_partitioned_native_strings(
    rows: np.ndarray, lengths: np.ndarray, starts: np.ndarray, chars: np.ndarray,
    has_missing: bool, row_count: int,
    enum_threshold: int,
) -> tuple[Any, Any | None, int, int]:
    """Exactly factorize strings through disk-backed hash partitions.

    Hashes select a partition only. cuDF still compares complete strings within
    each partition, so hash collisions cannot merge distinct values. Partition
    shards are persisted between the hash and category passes so neither the
    source column nor all chunk hashes remain resident on the GPU.
    """
    cudf, cupy = _require_gpu_deps()
    present_count = int(lengths.size)
    partition_count = max(
        _CATEGORY_PARTITIONS,
        (present_count + _CATEGORY_PARTITION_TARGET_ROWS - 1)
        // _CATEGORY_PARTITION_TARGET_ROWS,
    )
    codes = np.empty(row_count, dtype=np.int32)
    category_parts = []
    retain_categories = True
    code_offset = 0
    missing_code = 0
    spool_parent = os.getenv("TCR_JSON_GPU_CATEGORY_SPOOL_DIR", "").strip() or None
    if spool_parent:
        Path(spool_parent).mkdir(parents=True, exist_ok=True)
    spool_dir = Path(tempfile.mkdtemp(prefix="tcr-string-category-", dir=spool_parent))
    partition_files: list[list[str]] = [[] for _ in range(partition_count)]
    try:
        for chunk_index, start in enumerate(
            range(0, present_count, _CATEGORY_CHUNK_ROWS)
        ):
            end = min(present_count, start + _CATEGORY_CHUNK_ROWS)
            series = _series_from_host_native_slice(
                lengths, starts, chars, start, end,
            )
            hashes = cupy.asarray(
                series.hash_values(method="xxhash64", seed=0).values,
                dtype=cupy.uint64,
            )
            partition_ids = (hashes % partition_count).astype(cupy.uint32)
            for partition in cupy.asnumpy(cupy.unique(partition_ids)).tolist():
                partition = int(partition)
                mask = partition_ids == partition
                positions = cupy.nonzero(mask)[0].astype(cupy.int64) + start
                shard = cudf.DataFrame({
                    "position": positions,
                    "value": series[mask].reset_index(drop=True),
                })
                shard_path = spool_dir / f"p{partition:05d}-{chunk_index:05d}.parquet"
                shard.to_parquet(shard_path, index=False)
                partition_files[partition].append(str(shard_path))
                del shard, positions, mask
            del partition_ids, hashes, series
            _trim_cupy_allocator_cache(cupy)
            _record_gpu_allocator_snapshot(
                cupy, "chunk", chunk_index=chunk_index,
                present_rows=present_count,
            )
            _discard_memmap_pages(lengths, starts, chars)

        if has_missing:
            sentinel = cudf.Series([""])
            sentinel_hash = cupy.asarray(
                sentinel.hash_values(method="xxhash64", seed=0).values,
                dtype=cupy.uint64,
            )
            partition = int((sentinel_hash % partition_count).item())
            shard_path = spool_dir / f"p{partition:05d}-sentinel.parquet"
            cudf.DataFrame({
                "position": cupy.asarray([present_count], dtype=cupy.int64),
                "value": sentinel,
            }).to_parquet(shard_path, index=False)
            partition_files[partition].append(str(shard_path))

        import pyarrow.parquet as pq

        for partition_index, files in enumerate(partition_files):
            if not files:
                continue

            file_rows = [
                int(pq.ParquetFile(file_path).metadata.num_rows)
                for file_path in files
            ]
            total_partition_rows = sum(file_rows)
            if total_partition_rows <= _CATEGORY_READ_BATCH_ROWS:
                batches = [files]
            else:
                batches = []
                batch = []
                batch_rows = 0
                for file_path, rows_in_file in zip(files, file_rows):
                    if batch and batch_rows + rows_in_file > _CATEGORY_READ_BATCH_ROWS:
                        batches.append(batch)
                        batch = []
                        batch_rows = 0
                    batch.append(file_path)
                    batch_rows += rows_in_file
                if batch:
                    batches.append(batch)

            partition_category_codes: dict[str, int] = {}
            partition_categories: list[str] = []
            for batch_index, batch_files in enumerate(batches):
                frame = cudf.read_parquet(batch_files)
                partition_series = frame["value"]
                cat = partition_series.astype("category")
                categories = cat.cat.categories
                category_values = cudf.Series(categories).to_arrow().to_pylist()
                local_to_partition = np.empty(len(category_values), dtype=np.int32)
                for local_code, category_value in enumerate(category_values):
                    partition_code = partition_category_codes.get(category_value)
                    if partition_code is None:
                        partition_code = len(partition_categories)
                        partition_category_codes[category_value] = partition_code
                        partition_categories.append(category_value)
                    local_to_partition[local_code] = partition_code

                partition_codes = cupy.asarray(
                    cat.cat.codes.values, dtype=cupy.int32
                )
                mapped_codes = cupy.asarray(local_to_partition)[partition_codes]
                positions = cupy.asarray(
                    frame["position"].values, dtype=cupy.int64
                )
                host_positions = cupy.asnumpy(positions)
                host_codes = cupy.asnumpy(mapped_codes) + code_offset
                sentinel = host_positions == present_count
                if has_missing and sentinel.any():
                    missing_code = int(host_codes[sentinel][0])
                present_positions = host_positions[~sentinel]
                if present_positions.size:
                    codes[present_positions] = host_codes[~sentinel]
                del (
                    frame, cat, categories, partition_codes, mapped_codes,
                    positions, partition_series,
                )
                _trim_cupy_allocator_cache(cupy)
                _record_gpu_allocator_snapshot(
                    cupy, "partition_batch",
                    partition_index=partition_index,
                    batch_index=batch_index,
                    batch_rows=len(host_positions),
                    partition_rows=total_partition_rows,
                )

            if retain_categories:
                category_parts.append(cudf.Series(partition_categories))
            code_offset += len(partition_categories)
            if retain_categories and code_offset * enum_threshold >= row_count:
                category_parts.clear()
                retain_categories = False
            _trim_cupy_allocator_cache(cupy)
            _record_gpu_allocator_snapshot(
                cupy, "partition", partition_index=partition_index,
                present_rows=present_count, code_offset=code_offset,
                retain_categories=retain_categories,
            )
    finally:
        shutil.rmtree(spool_dir, ignore_errors=True)
        _trim_cupy_allocator_cache(cupy)

    categories = None
    if has_missing:
        # Expand compact present-row codes into the same allocation. Since
        # rows[i] >= i, descending chunks cannot overwrite unconsumed input.
        expand_rows = max(1, int(os.getenv(
            "TCR_JSON_GPU_DENSE_CODE_EXPAND_ROWS", "1000000"
        )))
        for end in range(present_count, 0, -expand_rows):
            start = max(0, end - expand_rows)
            values = codes[start:end].copy()
            codes[rows[start:end]] = values
        missing = np.ones(row_count, dtype=np.bool_)
        missing[rows] = False
        codes[missing] = missing_code
    if retain_categories:
        categories = (
            category_parts[0] if len(category_parts) == 1
            else cudf.concat(category_parts, ignore_index=True)
        )
    return codes, categories, code_offset, missing_code


def _varchar_from_native_dense(
    rows: Any, lengths: Any, chars: Any, row_count: int,
    max_length_hint: int, device: str,
) -> VarChar_String:
    """Build the complete payload with 64-bit starts, avoiding cuDF offsets."""
    _, cupy = _require_gpu_deps()
    dense_lengths = cupy.zeros(row_count, dtype=cupy.int32)
    if rows.size:
        dense_lengths[rows] = lengths
    offsets = cupy.empty(row_count + 1, dtype=cupy.int64)
    offsets[0] = 0
    offsets[1:] = cupy.cumsum(dense_lengths, dtype=cupy.int64)
    starts = _cupy_to_torch(offsets[:-1], dtype=torch.int64).to(device)
    if max_length_hint < 256:
        lengths_tensor = _cupy_to_torch(
            dense_lengths.astype(cupy.uint8), dtype=torch.uint8
        ).to(device)
    elif max_length_hint < 32768:
        lengths_tensor = _cupy_to_torch(
            dense_lengths.astype(cupy.int16), dtype=torch.int16
        ).to(device)
    else:
        lengths_tensor = _cupy_to_torch(dense_lengths, dtype=torch.int32).to(device)
    chars_tensor = _cupy_to_torch(chars, dtype=torch.uint8).to(device)
    return VarChar_String(
        lengths_tensor, starts, chars_tensor, device=device, str_num=row_count,
    )


def varchar_from_cudf_string_column(series: Any, device: str = "cuda:0",
                                    max_length_hint: int | None = None) -> VarChar_String:
    """Build a ``VarChar_String`` from a null-free cuDF string Series."""
    _require_gpu_deps()
    col = series._column
    offsets = _cudf_values_to_torch(col.children[0].values, dtype=torch.int64).to(device)
    chars = _cudf_values_to_torch(col.data, dtype=torch.uint8).to(device)
    starts = offsets[:-1].contiguous()
    lengths_i64 = (offsets[1:] - offsets[:-1]).contiguous()
    max_length = (
        max(0, int(max_length_hint))
        if max_length_hint is not None
        else (int(lengths_i64.max().item()) if lengths_i64.numel() else 0)
    )
    if max_length < 256:
        lengths = lengths_i64.to(torch.uint8)
    elif max_length < 32768:
        lengths = lengths_i64.to(torch.int16)
    else:
        lengths = lengths_i64.to(torch.int32)
    return VarChar_String(lengths, starts, chars, device=device, str_num=int(series.shape[0]))


def char_column_from_cudf_series(series: Any, device: str = "cuda:0",
                                 enum_threshold: int = 10,
                                 known_null_free: bool = False,
                                 max_length_hint: int | None = None) -> CharColumn:
    """Build a query-ready ``CharColumn`` from a cuDF string Series.

    The result preserves the existing TCR string-column contract:
    dictionary codes are eager, nulls are represented by an ``isnull`` mask, and
    low-cardinality columns store only the category payload.
    """
    cudf, _ = _require_gpu_deps()
    if not isinstance(series, cudf.Series):
        series = cudf.Series(series)
    if not str(series.dtype) == "object":
        series = series.astype("str")

    if known_null_free:
        null_mask = None
        has_null = False
        filled = series
    else:
        null_mask = series.isnull()
        has_null = bool(null_mask.any())
        filled = series.fillna("")
    with profile_span("gpu_string_builder:category", rows=int(len(filled))):
        cat = filled.astype("category")
    categories = cat.cat.categories
    unique_count = int(len(categories))
    row_count = int(len(filled))

    with profile_span("gpu_string_builder:codes", rows=row_count):
        encode = _cudf_values_to_torch(cat.cat.codes.values, dtype=torch.int32).to(device)
    isnull = None
    if has_null:
        isnull = _cudf_values_to_torch(null_mask.values, dtype=torch.bool).to(device)

    raw_min_max = [0, max(0, unique_count - 1)]
    if unique_count * enum_threshold < row_count:
        with profile_span("gpu_string_builder:dictionary", values=unique_count):
            tcr_string = varchar_from_cudf_string_column(
                categories, device=device, max_length_hint=max_length_hint)
        with profile_span("gpu_string_builder:display_to_host", values=unique_count):
            display_values = [str(v) for v in categories.to_pandas().tolist()]
        col = CharColumn(dtype=DataType.enum, data=tcr_string, device=device,
                         isnull=isnull, enum=True, raw_min_max=raw_min_max,
                         encode=encode, display_values=display_values)
        col._value_to_code = {v: i for i, v in enumerate(display_values)}
        return col

    with profile_span("gpu_string_builder:full_payload", rows=row_count):
        tcr_string = varchar_from_cudf_string_column(
            filled, device=device, max_length_hint=max_length_hint)
    return CharColumn(dtype=DataType.string, data=tcr_string, device=device,
                      isnull=isnull, enum=False, raw_min_max=raw_min_max,
                      encode=encode)


def char_column_from_native_buffers(meta: Any, row_count: int, device: str = "cuda:0",
                                    enum_threshold: int = 10) -> CharColumn:
    """Build a query-ready string column from native packed UTF-8 buffers."""
    cudf, cupy = _require_gpu_deps()
    from cudf.core.buffer import as_buffer
    from cudf.core.column import NumericalColumn, StringColumn

    with profile_span("gpu_string_builder:native_to_device", rows=row_count):
        rows_host = np.asarray(meta.get("string_rows", []))
        if rows_host.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
            rows_host = rows_host.astype(np.int32, copy=False)
        lengths_host = np.asarray(meta.get("string_lengths", []))
        if not np.issubdtype(lengths_host.dtype, np.integer):
            lengths_host = lengths_host.astype(np.int32, copy=False)
        max_length_hint = int(lengths_host.max()) if lengths_host.size else 0
        starts_host = np.asarray(meta.get("string_starts", []), dtype=np.int64)
        chars_host = np.asarray(meta.get("string_bytes", []), dtype=np.uint8)

    # Categorize only present values. Expanding a sparse path to ``row_count``
    # before factorization makes cuDF hash millions of synthetic empty strings.
    has_missing = rows_host.size < row_count or len(meta.get("null_rows", []))
    factorized_size = int(rows_host.size) + int(has_missing)
    use_large_factorizer = factorized_size > _DIRECT_CATEGORY_MAX_ROWS
    sparse_series = None
    if not use_large_factorizer:
        rows = cupy.asarray(rows_host, dtype=cupy.int64)
        lengths = cupy.asarray(lengths_host, dtype=cupy.int32)
        chars = cupy.asarray(chars_host, dtype=cupy.uint8)
        with profile_span(
            "gpu_string_builder:sparse_offsets", rows=row_count,
            present_rows=int(rows_host.size),
        ):
            sparse_offsets = cupy.empty(factorized_size + 1, dtype=cupy.int32)
            sparse_offsets[0] = 0
            sparse_offsets[1:int(rows_host.size) + 1] = cupy.cumsum(
                lengths, dtype=cupy.int32
            )
            if has_missing:
                # Absent/null rows use the empty-string category code in
                # addition to the null mask; some group-by paths consume codes.
                sparse_offsets[-1] = sparse_offsets[int(rows_host.size)]
        sparse_offsets_col = NumericalColumn(
            data=as_buffer(sparse_offsets), size=factorized_size + 1,
            dtype=np.dtype("int32"),
        )
        sparse_string_col = StringColumn(
            data=as_buffer(chars), size=factorized_size, dtype=np.dtype("object"),
            children=(sparse_offsets_col,),
        )
        sparse_series = cudf.Series._from_column(sparse_string_col)

    with profile_span(
        "gpu_string_builder:sparse_category", rows=row_count,
        present_rows=int(rows_host.size), large_factorizer=use_large_factorizer,
    ):
        if use_large_factorizer:
            factorized_codes, categories, unique_count, missing_code = (
                _factorize_partitioned_native_strings(
                    rows_host, lengths_host, starts_host, chars_host, has_missing,
                    row_count, enum_threshold,
                )
            )
            _discard_memmap_pages(rows_host, lengths_host, starts_host, chars_host)
        else:
            cat = sparse_series.astype("category")
            categories = cat.cat.categories
            factorized_codes = cupy.asarray(cat.cat.codes.values, dtype=cupy.int32)
            unique_count = int(len(categories))

    with profile_span(
        "gpu_string_builder:dense_codes", rows=row_count,
        present_rows=int(rows_host.size),
    ):
        if use_large_factorizer:
            encode = torch.from_numpy(factorized_codes)
        else:
            missing_code = factorized_codes[-1] if has_missing else 0
            dense_codes = cupy.full(row_count, missing_code, dtype=cupy.int32)
            if rows.size:
                dense_codes[rows] = factorized_codes[:int(rows.size)]
            encode = _cupy_to_torch(dense_codes, dtype=torch.int32).to(device)

    isnull = None
    if has_missing:
        with profile_span(
            "gpu_string_builder:dense_null_mask", rows=row_count,
            present_rows=int(rows_host.size),
        ):
            if use_large_factorizer:
                present = np.zeros(row_count, dtype=np.bool_)
                if rows_host.size:
                    present[rows_host] = True
                isnull = torch.from_numpy(~present)
            else:
                present = cupy.zeros(row_count, dtype=cupy.bool_)
                if rows.size:
                    present[rows] = True
                # PyTorch 2.1 cannot import a boolean DLPack tensor directly.
                # Route through the existing uint8 compatibility conversion.
                isnull = _cudf_values_to_torch(~present, dtype=torch.bool).to(device)

    raw_min_max = [0, max(0, unique_count - 1)]
    if unique_count * enum_threshold < row_count:
        if categories is None:
            raise RuntimeError("Partitioned enum factorization lost its categories")
        with profile_span("gpu_string_builder:sparse_dictionary", values=unique_count):
            tcr_string = varchar_from_cudf_string_column(
                categories, device=device, max_length_hint=max_length_hint)
        from src.storage.io.raw_tensor import raw_tensor_arena_active
        packed_inline_limit = (
            config.packed_storage_config().enum_inline_max_values
        )
        keep_display_values = not raw_tensor_arena_active() or unique_count <= packed_inline_limit
        display_values = None
        if keep_display_values:
            with profile_span("gpu_string_builder:sparse_display_to_host", values=unique_count):
                display_values = [str(v) for v in categories.to_pandas().tolist()]
        output_device = device
        if use_large_factorizer:
            tcr_string = tcr_string.to_device("cpu")
            output_device = "cpu"
        col = CharColumn(
            dtype=DataType.enum, data=tcr_string, device=output_device, isnull=isnull,
            enum=True, raw_min_max=raw_min_max, encode=encode,
            display_values=display_values,
        )
        if display_values is not None:
            col._value_to_code = {v: i for i, v in enumerate(display_values)}
        return col

    # High-cardinality paths still retain their complete eager string payload.
    # Only the factorization above is sparse; the persisted/query-ready contract
    # remains the same as the previous dense builder.
    with profile_span("gpu_string_builder:full_payload", rows=row_count):
        if use_large_factorizer:
            if not has_missing and _native_rows_are_dense(rows_host, row_count):
                dense_starts = starts_host
                dense_lengths = lengths_host
            else:
                dense_starts = np.zeros(row_count, dtype=np.int64)
                dense_lengths = np.zeros(row_count, dtype=np.int32)
                if rows_host.size:
                    dense_starts[rows_host] = starts_host
                    dense_lengths[rows_host] = lengths_host
            length_dtype = (
                np.uint8 if max_length_hint < 256
                else np.int16 if max_length_hint < 32768
                else np.int32
            )
            tcr_string = VarChar_String(
                torch.from_numpy(dense_lengths.astype(length_dtype, copy=False)),
                torch.from_numpy(dense_starts),
                torch.from_numpy(chars_host),
                device="cpu", str_num=row_count,
            )
            if isinstance(chars_host, np.memmap):
                tcr_string._char_arr_source = chars_host
            _discard_memmap_pages(
                rows_host, lengths_host, starts_host, chars_host)
        else:
            tcr_string = _varchar_from_native_dense(
                rows, lengths, chars, row_count, max_length_hint, device,
            )
    output_device = "cpu" if use_large_factorizer else device
    return CharColumn(
        dtype=DataType.string, data=tcr_string, device=output_device, isnull=isnull,
        enum=False, raw_min_max=raw_min_max, encode=encode,
    )
