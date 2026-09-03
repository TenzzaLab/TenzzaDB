"""Raw tensor resource helpers for manifest-driven loading."""

from __future__ import annotations

import hashlib
import mmap
import os
import threading
from contextlib import contextmanager

import numpy as np
import torch
import config
from src.utils.init_profiler import add_counter, profile_span


_ACTIVE_ARENA = None
_ARENA_MMAPS = {}
_ARENA_MMAP_LOCK = threading.Lock()
_UNSIGNED_BITPACK_ROLES = frozenset({
    'column_data',
    'encode',
    'variant_which',
    'variant_offsets',
})
_BASED_BITPACK_ROLES = frozenset({'variant_which', 'variant_offsets'})


def _packed_bool_bits_enabled() -> bool:
    return config.packed_storage_config().bool_bits


def _packed_offset_int32_enabled() -> bool:
    return config.packed_storage_config().offset_int32


def _packed_array_offset_delta_enabled() -> bool:
    return config.packed_storage_config().array_offset_delta


def _packed_int64_block_delta_enabled() -> bool:
    return config.packed_storage_config().int64_block_delta


def _packed_int64_frame_bitpack_enabled() -> bool:
    return config.packed_storage_config().int64_frame_bitpack


def _packed_int64_delta_frame_enabled() -> bool:
    return config.packed_storage_config().int64_delta_frame


def _packed_unsigned_bitpack_enabled() -> bool:
    return config.packed_storage_config().unsigned_bitpack


def _get_arena_mmap(path: str):
    absolute = os.path.abspath(path)
    with _ARENA_MMAP_LOCK:
        mapped = _ARENA_MMAPS.get(absolute)
        if mapped is None:
            with open(absolute, 'rb') as f:
                # Private writable mapping keeps torch.from_numpy safe without
                # allowing query-side tensor mutations to alter persisted data.
                mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
            _ARENA_MMAPS[absolute] = mapped
        return mapped


def discard_arena_mmap_pages(paths) -> dict[str, int]:
    """Discard resident pages for cached Arena mappings below ``paths``.

    A persistent engine intentionally retains the virtual mappings, but a
    Cold-storage trial must not inherit their resident pages. File-level
    ``POSIX_FADV_DONTNEED`` alone cannot invalidate page-table entries held by
    these live mappings, so the benchmark protocol applies both mechanisms.
    """
    roots = tuple(os.path.abspath(os.fspath(path)) for path in paths)
    selected = []
    with _ARENA_MMAP_LOCK:
        for path, mapped in _ARENA_MMAPS.items():
            if any(
                os.path.commonpath((root, path)) == root
                for root in roots
            ):
                selected.append((path, mapped))

    discarded_files = 0
    discarded_bytes = 0
    for _path, mapped in selected:
        try:
            mapped.madvise(mmap.MADV_DONTNEED)
        except (AttributeError, OSError, ValueError) as exc:
            raise RuntimeError(
                "failed to discard cached Arena mmap pages"
            ) from exc
        discarded_files += 1
        discarded_bytes += len(mapped)
    return {
        'arena_mmap_evicted_files': discarded_files,
        'arena_mmap_evicted_bytes': discarded_bytes,
    }


def raw_tensor_arena_active() -> bool:
    return _ACTIVE_ARENA is not None


class _RawTensorArenaWriter:
    def __init__(self, table_dir: str, alignment: int = 4096):
        self.table_dir = os.path.abspath(table_dir)
        self.path = os.path.join(self.table_dir, '_tensors.arena')
        self.alignment = max(1, int(alignment))
        self.offset = 0
        self.resource_count = 0
        self._file = None
        self.metadata = {
            'format': 'raw_tensor_arena_v2',
            'resource': os.path.basename(self.path),
            'alignment': self.alignment,
            'resource_count': 0,
            'nbytes': 0,
        }

    def _prepare_external_path(self) -> None:
        external_dir = config.packed_storage_config().arena_dir
        if not external_dir:
            return
        os.makedirs(external_dir, exist_ok=True)
        table_key = hashlib.sha1(self.table_dir.encode('utf-8')).hexdigest()[:16]
        target = os.path.join(
            external_dir,
            f'{os.path.basename(self.table_dir)}-{table_key}.arena',
        )

        if os.path.lexists(self.path):
            if os.path.islink(self.path) and os.path.realpath(self.path) == target:
                return
            os.unlink(self.path)
        os.symlink(target, self.path)

    def __enter__(self):
        global _ACTIVE_ARENA
        if _ACTIVE_ARENA is not None:
            raise RuntimeError('nested raw tensor arenas are not supported')
        os.makedirs(self.table_dir, exist_ok=True)
        self._prepare_external_path()
        self._file = open(self.path, 'wb')
        _ACTIVE_ARENA = self
        return self.metadata

    def __exit__(self, exc_type, exc, tb):
        global _ACTIVE_ARENA
        try:
            if self._file is not None:
                self._file.flush()
                self._file.close()
        finally:
            _ACTIVE_ARENA = None
        self.metadata['resource_count'] = self.resource_count
        self.metadata['nbytes'] = self.offset

    def write(self, tensor: torch.Tensor, logical_path: str, role: str | None) -> dict:
        aligned = ((self.offset + self.alignment - 1) // self.alignment) * self.alignment
        if aligned > self.offset:
            self._file.seek(aligned)
        array = tensor.numpy()
        array.tofile(self._file)
        nbytes = int(array.nbytes)
        self.offset = aligned + nbytes
        self.resource_count += 1

        meta = raw_tensor_meta(logical_path, tensor, role=role)
        meta.update({
            'format': 'raw_tensor_arena',
            'resource': os.path.relpath(self.path, os.path.dirname(logical_path)),
            'offset': aligned,
            'nbytes': nbytes,
        })
        return meta

    def write_packed_bool(self, tensor: torch.Tensor, logical_path: str,
                          role: str | None) -> dict:
        aligned = ((self.offset + self.alignment - 1) // self.alignment) * self.alignment
        if aligned > self.offset:
            self._file.seek(aligned)
        array = tensor.numpy().reshape(-1)
        packed = np.packbits(array, bitorder='little')
        packed.tofile(self._file)
        nbytes = int(packed.nbytes)
        self.offset = aligned + nbytes
        self.resource_count += 1

        meta = raw_tensor_meta(logical_path, tensor, role=role)
        meta.update({
            'format': 'raw_tensor_arena',
            'resource': os.path.relpath(self.path, os.path.dirname(logical_path)),
            'offset': aligned,
            'nbytes': nbytes,
            'storage_dtype': 'uint8',
            'logical_dtype': 'bool',
            'encoding': 'bitpack_little',
        })
        return meta

    def write_compact_int64(self, tensor: torch.Tensor, logical_path: str,
                            role: str | None) -> dict:
        array = tensor.numpy()
        if array.size and (
            int(array.min()) < np.iinfo(np.int32).min
            or int(array.max()) > np.iinfo(np.int32).max
        ):
            return self.write(tensor, logical_path, role)

        aligned = ((self.offset + self.alignment - 1) // self.alignment) * self.alignment
        if aligned > self.offset:
            self._file.seek(aligned)
        compact = array.astype(np.int32, copy=False)
        compact.tofile(self._file)
        nbytes = int(compact.nbytes)
        self.offset = aligned + nbytes
        self.resource_count += 1

        meta = raw_tensor_meta(logical_path, tensor, role=role)
        meta.update({
            'format': 'raw_tensor_arena',
            'resource': os.path.relpath(self.path, os.path.dirname(logical_path)),
            'offset': aligned,
            'nbytes': nbytes,
            'storage_dtype': 'int32',
            'logical_dtype': 'int64',
        })
        return meta

    def write_delta_offsets(self, tensor: torch.Tensor, logical_path: str,
                            role: str | None) -> dict | None:
        array = tensor.numpy().reshape(-1)
        if array.size == 0 or array.dtype.kind not in {'i', 'u'}:
            return None

        chunk_elements = config.packed_storage_config().offset_delta_chunk_elements
        max_delta = 0
        for start in range(0, int(array.size) - 1, chunk_elements):
            end = min(int(array.size), start + chunk_elements + 1)
            delta = np.subtract(
                array[start + 1:end],
                array[start:end - 1],
                dtype=np.int64,
            )
            if delta.size and int(delta.min()) < 0:
                return None
            if delta.size:
                max_delta = max(max_delta, int(delta.max()))

        if max_delta <= np.iinfo(np.uint8).max:
            storage_dtype = np.dtype(np.uint8)
        elif max_delta <= np.iinfo(np.int32).max:
            storage_dtype = np.dtype(np.int32)
        else:
            return None

        aligned = ((self.offset + self.alignment - 1) // self.alignment) * self.alignment
        if aligned > self.offset:
            self._file.seek(aligned)
        for start in range(0, int(array.size) - 1, chunk_elements):
            end = min(int(array.size), start + chunk_elements + 1)
            delta = np.subtract(
                array[start + 1:end],
                array[start:end - 1],
                dtype=np.int64,
            ).astype(storage_dtype, copy=False)
            delta.tofile(self._file)

        encoded_numel = int(array.size) - 1
        nbytes = encoded_numel * int(storage_dtype.itemsize)
        self.offset = aligned + nbytes
        self.resource_count += 1
        meta = raw_tensor_meta(logical_path, tensor, role=role)
        meta.update({
            'format': 'raw_tensor_arena',
            'resource': os.path.relpath(self.path, os.path.dirname(logical_path)),
            'offset': aligned,
            'nbytes': nbytes,
            'storage_dtype': storage_dtype.name,
            'encoding': 'delta_prefix_sum',
            'encoded_numel': encoded_numel,
            'base_value': int(array[0]),
        })
        return meta

    def write_block_delta_int64(self, tensor: torch.Tensor, logical_path: str,
                                role: str | None) -> dict | None:
        array = tensor.numpy().reshape(-1)
        if array.size == 0 or array.dtype != np.dtype(np.int64):
            return None
        block_elements = config.packed_storage_config().int64_block_elements
        bases = []
        for start in range(0, int(array.size), block_elements):
            block = array[start:start + block_elements]
            block_min = int(block.min())
            if int(block.max()) - block_min > np.iinfo(np.uint32).max:
                return None
            bases.append(block_min)

        aligned = (
            (self.offset + self.alignment - 1) // self.alignment
        ) * self.alignment
        if aligned > self.offset:
            self._file.seek(aligned)
        for block_index, start in enumerate(
            range(0, int(array.size), block_elements)
        ):
            delta = np.subtract(
                array[start:start + block_elements],
                bases[block_index],
                dtype=np.int64,
            ).astype(np.uint32, copy=False)
            delta.tofile(self._file)
        encoded_nbytes = int(array.size) * np.dtype(np.uint32).itemsize
        bases_offset = aligned + encoded_nbytes
        bases_array = np.asarray(bases, dtype=np.int64)
        bases_array.tofile(self._file)
        bases_nbytes = int(bases_array.nbytes)

        self.offset = bases_offset + bases_nbytes
        self.resource_count += 1
        meta = raw_tensor_meta(logical_path, tensor, role=role)
        meta.update({
            'format': 'raw_tensor_arena',
            'resource': os.path.relpath(
                self.path, os.path.dirname(logical_path)
            ),
            'offset': aligned,
            'nbytes': encoded_nbytes + bases_nbytes,
            'encoded_nbytes': encoded_nbytes,
            'storage_dtype': 'int32',
            'encoded_dtype': 'uint32',
            'logical_dtype': 'int64',
            'encoding': 'block_delta_unsigned',
            'block_elements': block_elements,
            'block_count': len(bases),
            'bases_offset': bases_offset,
            'bases_nbytes': bases_nbytes,
        })
        return meta

    def write_frame_bitpack_int64(
        self, tensor: torch.Tensor, logical_path: str, role: str | None
    ) -> dict | None:
        from src.storage.encoding.frame_bitpack import (
            pack_int64_frames,
            select_int64_frame_elements,
        )

        array = tensor.numpy().reshape(-1)
        if array.size == 0 or array.dtype != np.dtype(np.int64):
            return None
        storage_config = config.packed_storage_config()
        configured = storage_config.int64_frame_elements
        if configured == 'auto':
            frame_elements = select_int64_frame_elements(array)
            if frame_elements is None:
                return None
        else:
            frame_elements = max(1, int(configured))
        packed = pack_int64_frames(array, frame_elements)
        if packed is None:
            return None
        encoding = 'frame_bitpack_int64_v1'
        if _packed_int64_delta_frame_enabled():
            from src.storage.encoding.delta_frame_bitpack import (
                pack_int64_delta_frames,
            )
            delta_frame_elements = storage_config.int64_delta_frame_elements
            delta_packed = pack_int64_delta_frames(
                array, delta_frame_elements
            )
            if (
                delta_packed is not None
                and sum(item.nbytes for item in delta_packed)
                < sum(item.nbytes for item in packed)
            ):
                packed = delta_packed
                frame_elements = delta_frame_elements
                encoding = 'delta_frame_bitpack_int64_v1'
        words, bases, widths, word_offsets = packed
        encoded_nbytes = int(words.nbytes)
        metadata_nbytes = int(
            bases.nbytes + widths.nbytes + word_offsets.nbytes
        )
        if encoded_nbytes + metadata_nbytes >= int(array.nbytes):
            return None

        aligned = (
            (self.offset + self.alignment - 1) // self.alignment
        ) * self.alignment
        if aligned > self.offset:
            self._file.seek(aligned)
        words.tofile(self._file)
        bases_offset = (aligned + encoded_nbytes + 7) // 8 * 8
        self._file.seek(bases_offset)
        bases.tofile(self._file)
        widths_offset = bases_offset + int(bases.nbytes)
        widths.tofile(self._file)
        offsets_offset = (widths_offset + int(widths.nbytes) + 7) // 8 * 8
        self._file.seek(offsets_offset)
        word_offsets.tofile(self._file)
        end_offset = offsets_offset + int(word_offsets.nbytes)

        self.offset = end_offset
        self.resource_count += 1
        meta = raw_tensor_meta(logical_path, tensor, role=role)
        meta.update({
            'format': 'raw_tensor_arena',
            'resource': os.path.relpath(
                self.path, os.path.dirname(logical_path)
            ),
            'offset': aligned,
            'nbytes': end_offset - aligned,
            'encoded_nbytes': encoded_nbytes,
            'word_count': int(words.size),
            'storage_dtype': 'int32',
            'logical_dtype': 'int64',
            'encoding': encoding,
            'frame_elements': frame_elements,
            'frame_count': int(bases.size),
            'bases_offset': bases_offset,
            'bases_nbytes': int(bases.nbytes),
            'widths_offset': widths_offset,
            'widths_nbytes': int(widths.nbytes),
            'offsets_offset': offsets_offset,
            'offsets_nbytes': int(word_offsets.nbytes),
            'offsets_dtype': str(word_offsets.dtype),
        })
        return meta

    def write_unsigned_bitpack(self, tensor: torch.Tensor, logical_path: str,
                               role: str | None) -> dict | None:
        from src.storage.encoding.unsigned_bitpack import pack_unsigned_words

        array = tensor.numpy().reshape(-1)
        if (
            array.size == 0
            or array.size < config.packed_storage_config().unsigned_min_elements
            or array.dtype.kind not in {'i', 'u'}
        ):
            return None
        minimum = int(array.min())
        maximum = int(array.max())
        if minimum < 0 and role not in _BASED_BITPACK_ROLES:
            return None
        value_base = minimum if minimum < 0 else 0
        bit_width = max(1, (maximum - value_base).bit_length())
        if bit_width >= min(32, array.dtype.itemsize * 8):
            return None
        packed_values = (
            array.astype(np.int64, copy=False) - value_base
            if value_base
            else array
        )
        words = pack_unsigned_words(packed_values, bit_width)
        if words.nbytes >= array.nbytes:
            return None
        aligned = (
            (self.offset + self.alignment - 1) // self.alignment
        ) * self.alignment
        if aligned > self.offset:
            self._file.seek(aligned)
        words.tofile(self._file)
        self.offset = aligned + int(words.nbytes)
        self.resource_count += 1
        meta = raw_tensor_meta(logical_path, tensor, role=role)
        meta.update({
            'format': 'raw_tensor_arena',
            'resource': os.path.relpath(
                self.path, os.path.dirname(logical_path)
            ),
            'offset': aligned,
            'nbytes': int(words.nbytes),
            'storage_dtype': 'int32',
            'logical_dtype': str(tensor.dtype).replace('torch.', ''),
            'encoding': 'unsigned_bitpack_v1',
            'bit_width': bit_width,
            'word_count': int(words.size),
            'value_min': minimum,
            'value_max': maximum,
            'value_base': value_base,
        })
        return meta

    def write_array_chunks(self, chunks, logical_path: str, role: str | None,
                           storage_dtype: np.dtype, shape: tuple[int, ...],
                           logical_dtype: str) -> dict:
        aligned = ((self.offset + self.alignment - 1) // self.alignment) * self.alignment
        if aligned > self.offset:
            self._file.seek(aligned)
        expected_numel = int(np.prod(shape, dtype=np.int64))
        written_numel = 0
        for chunk in chunks:
            array = np.ascontiguousarray(chunk, dtype=storage_dtype).reshape(-1)
            array.tofile(self._file)
            written_numel += int(array.size)
        if written_numel != expected_numel:
            raise ValueError(
                f'chunked tensor element count mismatch: expected {expected_numel}, '
                f'wrote {written_numel}'
            )
        nbytes = written_numel * int(storage_dtype.itemsize)
        self.offset = aligned + nbytes
        self.resource_count += 1
        return {
            'format': 'raw_tensor_arena',
            'resource': os.path.relpath(self.path, os.path.dirname(logical_path)),
            'dtype': storage_dtype.name,
            'storage_dtype': storage_dtype.name,
            'logical_dtype': logical_dtype,
            'shape': list(shape),
            'numel': written_numel,
            'nbytes': nbytes,
            'role': role,
            'offset': aligned,
        }


@contextmanager
def raw_tensor_arena(table_dir: str, enabled: bool = True):
    if not enabled:
        yield None
        return
    alignment = config.packed_storage_config().storage_alignment
    with _RawTensorArenaWriter(table_dir, alignment=alignment) as metadata:
        yield metadata


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace('torch.', '')


def torch_dtype_from_name(name: str) -> torch.dtype:
    normalized = str(name).replace('torch.', '')
    dtype = getattr(torch, normalized, None)
    if dtype is None:
        raise ValueError(f'Unsupported torch dtype: {name}')
    return dtype


def numpy_dtype_from_torch(dtype: torch.dtype) -> np.dtype:
    return np.dtype(dtype_name(dtype))


def raw_tensor_meta(path: str, tensor: torch.Tensor, role: str | None = None,
                    logical_dtype: torch.dtype | str | None = None) -> dict:
    tensor = tensor.detach()
    rel_path = os.path.basename(path)
    storage_dtype = dtype_name(tensor.dtype)
    logical_dtype_name = dtype_name(logical_dtype) if isinstance(logical_dtype, torch.dtype) else logical_dtype
    if logical_dtype_name is None:
        logical_dtype_name = storage_dtype
    return {
        'format': 'raw_tensor',
        'resource': rel_path,
        'dtype': storage_dtype,
        'storage_dtype': storage_dtype,
        'logical_dtype': logical_dtype_name,
        'shape': [int(v) for v in tensor.shape],
        'numel': int(tensor.numel()),
        'nbytes': int(tensor.numel() * tensor.element_size()),
        'role': role,
    }


def _iter_source_array_chunks(source_array, chunk_bytes: int):
    flat = np.asarray(source_array).reshape(-1)
    chunk_elements = max(1, int(chunk_bytes) // max(1, int(flat.dtype.itemsize)))
    mapped = getattr(source_array, '_mmap', None)
    for start in range(0, int(flat.size), chunk_elements):
        yield flat[start:start + chunk_elements]
        if mapped is not None and hasattr(mapped, 'madvise'):
            try:
                mapped.madvise(mmap.MADV_DONTNEED)
            except (AttributeError, OSError, ValueError):
                pass


def _unsigned_bitpack_words(
    tensor: torch.Tensor,
    role: str | None = None,
):
    from src.storage.encoding.unsigned_bitpack import pack_unsigned_words

    array = tensor.numpy().reshape(-1)
    if (
        array.size == 0
        or array.size < config.packed_storage_config().unsigned_min_elements
        or array.dtype.kind not in {'i', 'u'}
    ):
        return None
    minimum = int(array.min())
    maximum = int(array.max())
    if minimum < 0 and role not in _BASED_BITPACK_ROLES:
        return None
    value_base = minimum if minimum < 0 else 0
    bit_width = max(1, (maximum - value_base).bit_length())
    if bit_width >= min(32, array.dtype.itemsize * 8):
        return None
    packed_values = (
        array.astype(np.int64, copy=False) - value_base
        if value_base
        else array
    )
    words = pack_unsigned_words(packed_values, bit_width)
    if words.nbytes >= array.nbytes:
        return None
    return words, bit_width, minimum, maximum, value_base


def write_raw_tensor(tensor: torch.Tensor, path: str, role: str | None = None,
                     pack_into_arena: bool = True, source_array=None) -> dict:
    if _ACTIVE_ARENA is None or not pack_into_arena:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with profile_span('write_raw_tensor', role=role, path=os.path.basename(path),
                      numel=int(tensor.numel())):
        tensor_to_write = tensor.detach().contiguous()
        logical_dtype = tensor_to_write.dtype
        pack_bool = (
            logical_dtype == torch.bool
            and _ACTIVE_ARENA is not None
            and pack_into_arena
            and _packed_bool_bits_enabled()
        )
        compact_offset = (
            logical_dtype == torch.int64
            and role in {'array_row_offsets', 'str_start', 'offsets'}
            and _ACTIVE_ARENA is not None
            and pack_into_arena
            and _packed_offset_int32_enabled()
        )
        delta_offset = (
            role == 'array_row_offsets'
            and logical_dtype in {
                torch.int8, torch.int16, torch.int32, torch.int64,
                torch.uint8,
            }
            and _ACTIVE_ARENA is not None
            and pack_into_arena
            and _packed_array_offset_delta_enabled()
        )
        block_delta_int64 = (
            logical_dtype == torch.int64
            and role == 'column_data'
            and _ACTIVE_ARENA is not None
            and pack_into_arena
            and _packed_int64_block_delta_enabled()
        )
        frame_bitpack_int64 = (
            logical_dtype == torch.int64
            and role == 'column_data'
            and _ACTIVE_ARENA is not None
            and pack_into_arena
            and _packed_int64_frame_bitpack_enabled()
        )
        unsigned_bitpack = (
            tensor_to_write.dtype != torch.bool
            and role in _UNSIGNED_BITPACK_ROLES
            and _ACTIVE_ARENA is not None
            and pack_into_arena
            and _packed_unsigned_bitpack_enabled()
        )
        if tensor_to_write.dtype == torch.bool and not pack_bool:
            tensor_to_write = tensor_to_write.to(torch.uint8)
        contiguous = tensor_to_write.cpu()
        if frame_bitpack_int64:
            metadata = _ACTIVE_ARENA.write_frame_bitpack_int64(
                contiguous, path, role=role
            )
            if metadata is None and block_delta_int64:
                metadata = _ACTIVE_ARENA.write_block_delta_int64(
                    contiguous, path, role=role
                )
            if metadata is None:
                metadata = _ACTIVE_ARENA.write(
                    contiguous, path, role=role
                )
        elif block_delta_int64:
            metadata = _ACTIVE_ARENA.write_block_delta_int64(
                contiguous, path, role=role
            )
            if metadata is None:
                metadata = (
                    _ACTIVE_ARENA.write_unsigned_bitpack(
                        contiguous, path, role=role
                    )
                    if unsigned_bitpack
                    else None
                )
                if metadata is None:
                    metadata = _ACTIVE_ARENA.write(
                        contiguous, path, role=role
                    )
        elif unsigned_bitpack:
            metadata = _ACTIVE_ARENA.write_unsigned_bitpack(
                contiguous, path, role=role
            )
            if metadata is None:
                metadata = _ACTIVE_ARENA.write(
                    contiguous, path, role=role
                )
        elif delta_offset:
            metadata = _ACTIVE_ARENA.write_delta_offsets(
                contiguous, path, role=role
            )
            if metadata is None:
                metadata = _ACTIVE_ARENA.write(contiguous, path, role=role)
        elif pack_bool:
            metadata = _ACTIVE_ARENA.write_packed_bool(contiguous, path, role=role)
        elif compact_offset:
            metadata = _ACTIVE_ARENA.write_compact_int64(contiguous, path, role=role)
        elif (
            _ACTIVE_ARENA is not None
            and pack_into_arena
            and source_array is not None
            and not tensor.is_cuda
            and np.asarray(source_array).dtype == contiguous.numpy().dtype
            and int(np.asarray(source_array).size) == int(contiguous.numel())
        ):
            chunk_bytes = config.packed_storage_config().source_write_chunk_bytes
            metadata = _ACTIVE_ARENA.write_array_chunks(
                _iter_source_array_chunks(source_array, chunk_bytes),
                path,
                role,
                contiguous.numpy().dtype,
                tuple(int(value) for value in contiguous.shape),
                dtype_name(logical_dtype),
            )
        elif _ACTIVE_ARENA is not None and pack_into_arena:
            metadata = _ACTIVE_ARENA.write(contiguous, path, role=role)
        else:
            packed = (
                _unsigned_bitpack_words(contiguous, role=role)
                if _packed_unsigned_bitpack_enabled()
                and contiguous.dtype != torch.bool
                and role in _UNSIGNED_BITPACK_ROLES
                else None
            )
            if packed is None:
                contiguous.numpy().tofile(path)
                metadata = raw_tensor_meta(
                    path, contiguous, role=role, logical_dtype=logical_dtype
                )
            else:
                words, bit_width, minimum, maximum, value_base = packed
                words.tofile(path)
                metadata = raw_tensor_meta(
                    path, contiguous, role=role, logical_dtype=logical_dtype
                )
                metadata.update({
                    'nbytes': int(words.nbytes),
                    'storage_dtype': 'int32',
                    'encoding': 'unsigned_bitpack_v1',
                    'bit_width': bit_width,
                    'word_count': int(words.size),
                    'value_min': minimum,
                    'value_max': maximum,
                    'value_base': value_base,
                })
    add_counter('raw_tensor_files_written', 0 if _ACTIVE_ARENA is not None and pack_into_arena else 1)
    add_counter('raw_tensor_bytes_written', int(metadata['nbytes']))
    if metadata.get('logical_dtype') != dtype_name(logical_dtype):
        metadata['logical_dtype'] = dtype_name(logical_dtype)
    return metadata


def write_raw_array_chunks(chunks, path: str, *, dtype, shape,
                           role: str | None = None,
                           logical_dtype: torch.dtype | str | None = None) -> dict:
    """Write a logical tensor from bounded NumPy-compatible chunks.

    The resulting metadata is identical to a ``write_raw_tensor`` resource and
    can be loaded through ``load_raw_tensor``. This avoids constructing a full
    CPU or GPU tensor before packed-v2 persistence.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    storage_dtype = np.dtype(dtype)
    normalized_shape = tuple(int(value) for value in shape)
    if logical_dtype is None:
        logical_dtype_name = storage_dtype.name
    elif isinstance(logical_dtype, torch.dtype):
        logical_dtype_name = dtype_name(logical_dtype)
    else:
        logical_dtype_name = str(logical_dtype).replace('torch.', '')
    expected_numel = int(np.prod(normalized_shape, dtype=np.int64))
    with profile_span('write_raw_array_chunks', role=role,
                      path=os.path.basename(path), numel=expected_numel):
        if _ACTIVE_ARENA is not None:
            metadata = _ACTIVE_ARENA.write_array_chunks(
                chunks, path, role, storage_dtype, normalized_shape,
                logical_dtype_name,
            )
        else:
            written_numel = 0
            with open(path, 'wb') as output:
                for chunk in chunks:
                    array = np.ascontiguousarray(chunk, dtype=storage_dtype).reshape(-1)
                    array.tofile(output)
                    written_numel += int(array.size)
            if written_numel != expected_numel:
                raise ValueError(
                    f'chunked tensor element count mismatch: expected {expected_numel}, '
                    f'wrote {written_numel}'
                )
            metadata = {
                'format': 'raw_tensor',
                'resource': os.path.basename(path),
                'dtype': storage_dtype.name,
                'storage_dtype': storage_dtype.name,
                'logical_dtype': logical_dtype_name,
                'shape': list(normalized_shape),
                'numel': written_numel,
                'nbytes': written_numel * int(storage_dtype.itemsize),
                'role': role,
            }
    add_counter('raw_tensor_files_written', 0 if _ACTIVE_ARENA is not None else 1)
    add_counter('raw_tensor_bytes_written', int(metadata['nbytes']))
    return metadata


def load_raw_tensor(base_dir: str, meta: dict, device: str = 'cpu',
                    target_dtype: torch.dtype | None = None) -> torch.Tensor:
    if not isinstance(meta, dict) or meta.get('format') not in ('raw_tensor', 'raw_tensor_arena'):
        raise ValueError('load_raw_tensor requires raw tensor metadata')

    resource = meta.get('resource')
    if not isinstance(resource, str) or not resource:
        raise ValueError('raw_tensor metadata missing resource')
    logical_dtype_name = meta.get('logical_dtype', meta.get('dtype'))
    storage_dtype_name = meta.get('storage_dtype', meta.get('dtype'))
    if logical_dtype_name == 'bool' and storage_dtype_name == 'bool':
        # Backward compatibility: old manifests wrote bool masks as one-byte
        # bool files. The byte layout is compatible with uint8, so use uint8
        # for I/O and restore bool after loading.
        storage_dtype_name = 'uint8'
    dtype = torch_dtype_from_name(storage_dtype_name)
    logical_dtype = torch_dtype_from_name(logical_dtype_name)
    result_dtype = target_dtype or logical_dtype
    shape = tuple(int(v) for v in meta.get('shape', [int(meta.get('numel', 0))]))

    path = os.path.join(base_dir, resource)

    if meta.get('format') == 'raw_tensor_arena':
        offset = int(meta.get('offset', 0))
        count = int(meta.get('numel', 0))
        nbytes = int(meta.get('nbytes', count * torch.empty(0, dtype=dtype).element_size()))
        encoding = meta.get('encoding')
        if count == 0:
            return torch.empty(shape, dtype=result_dtype, device=device)
        add_counter('arena_mmap_resources_loaded', 1)
        add_counter('arena_mmap_bytes_loaded', nbytes)
        with profile_span('raw_tensor_arena_map_view', nbytes=nbytes, role=meta.get('role')):
            mapped = _get_arena_mmap(path)
            if encoding == 'bitpack_little':
                packed = np.frombuffer(mapped, dtype=np.uint8, count=nbytes, offset=offset)
                if torch.device(device).type == 'cuda':
                    arr = packed
                else:
                    arr = np.unpackbits(packed, bitorder='little', count=count)
            elif encoding == 'delta_prefix_sum':
                encoded_numel = int(meta.get('encoded_numel', max(0, count - 1)))
                arr = np.frombuffer(
                    mapped,
                    dtype=numpy_dtype_from_torch(dtype),
                    count=encoded_numel,
                    offset=offset,
                )
            elif encoding == 'block_delta_unsigned':
                encoded_nbytes = int(
                    meta.get(
                        'encoded_nbytes',
                        count * np.dtype(np.uint32).itemsize,
                    )
                )
                arr = np.frombuffer(
                    mapped,
                    dtype=np.int32,
                    count=count,
                    offset=offset,
                )
                bases = np.frombuffer(
                    mapped,
                    dtype=np.int64,
                    count=int(meta.get('block_count', 0)),
                    offset=int(
                        meta.get(
                            'bases_offset',
                            offset + encoded_nbytes,
                        )
                    ),
                )
            elif encoding == 'unsigned_bitpack_v1':
                arr = np.frombuffer(
                    mapped,
                    dtype=np.int32,
                    count=int(meta['word_count']),
                    offset=offset,
                )
            elif encoding in {
                'frame_bitpack_int64_v1',
                'delta_frame_bitpack_int64_v1',
            }:
                arr = np.frombuffer(
                    mapped,
                    dtype=np.int32,
                    count=int(meta['word_count']),
                    offset=offset,
                )
                frame_bases = np.frombuffer(
                    mapped,
                    dtype=np.int64,
                    count=int(meta['frame_count']),
                    offset=int(meta['bases_offset']),
                )
                frame_widths = np.frombuffer(
                    mapped,
                    dtype=np.uint8,
                    count=int(meta['frame_count']),
                    offset=int(meta['widths_offset']),
                )
                frame_offsets = np.frombuffer(
                    mapped,
                    dtype=np.dtype(meta.get('offsets_dtype', 'int64')),
                    count=int(meta['frame_count']) + 1,
                    offset=int(meta['offsets_offset']),
                )
            else:
                arr = np.frombuffer(mapped, dtype=numpy_dtype_from_torch(dtype), count=count, offset=offset)
            if encoding not in {
                'bitpack_little',
                'delta_prefix_sum',
                'block_delta_unsigned',
                'unsigned_bitpack_v1',
                'frame_bitpack_int64_v1',
                'delta_frame_bitpack_int64_v1',
            } and shape:
                arr = arr.reshape(shape)
        with profile_span('raw_tensor_arena_to_device', nbytes=nbytes, role=meta.get('role'), device=device):
            if encoding == 'bitpack_little' and torch.device(device).type == 'cuda':
                from src.storage.encoding.unsigned_bitpack import unpack_unsigned_cuda

                word_size = np.dtype(np.int32).itemsize
                # The generic unpack kernel reads the adjacent word when a
                # value may cross a word boundary. Boolean storage is byte
                # packed without that guard, so append one zero word while
                # retaining the compressed transfer size.
                stored_words = (nbytes + word_size - 1) // word_size
                padded = np.zeros((stored_words + 1) * word_size, dtype=np.uint8)
                padded[:nbytes] = arr
                words_host = padded.view(np.int32)
                words = torch.from_numpy(words_host).to(device=device)
                tensor = unpack_unsigned_cuda(
                    words, count, 1, result_dtype
                )
                if shape:
                    tensor = tensor.reshape(shape)
            elif encoding == 'unsigned_bitpack_v1':
                from src.storage.encoding.unsigned_bitpack import (
                    unpack_unsigned_cpu,
                    unpack_unsigned_cuda,
                )
                target_device = torch.device(device)
                if target_device.type == 'cuda':
                    words = torch.from_numpy(arr).to(target_device)
                    tensor = unpack_unsigned_cuda(
                        words,
                        count,
                        int(meta['bit_width']),
                        result_dtype,
                    )
                else:
                    tensor = unpack_unsigned_cpu(
                        arr.view(np.uint32),
                        count,
                        int(meta['bit_width']),
                        numpy_dtype_from_torch(result_dtype),
                    )
                value_base = int(meta.get('value_base', 0))
                if value_base:
                    tensor.add_(value_base)
                if shape:
                    tensor = tensor.reshape(shape)
            elif encoding in {
                'frame_bitpack_int64_v1',
                'delta_frame_bitpack_int64_v1',
            }:
                target_device = torch.device(device)
                if (
                    encoding == 'delta_frame_bitpack_int64_v1'
                    and target_device.type == 'cuda'
                ):
                    from src.storage.encoding.delta_frame_bitpack import (
                        PackedInt64DeltaFrames,
                    )
                    physical = PackedInt64DeltaFrames(
                        torch.from_numpy(arr).to(target_device),
                        torch.from_numpy(frame_bases).to(target_device),
                        torch.from_numpy(frame_widths).to(target_device),
                        torch.from_numpy(frame_offsets).to(target_device),
                        count,
                        int(meta['frame_elements']),
                    )
                    tensor = physical.decode()
                elif target_device.type == 'cuda':
                    from src.storage.encoding.frame_bitpack import PackedInt64Frames
                    physical = PackedInt64Frames(
                        torch.from_numpy(arr).to(target_device),
                        torch.from_numpy(frame_bases).to(target_device),
                        torch.from_numpy(frame_widths).to(target_device),
                        torch.from_numpy(frame_offsets).to(target_device),
                        count,
                        int(meta['frame_elements']),
                    )
                    tensor = physical.decode()
                elif encoding == 'delta_frame_bitpack_int64_v1':
                    from src.storage.encoding.delta_frame_bitpack import (
                        unpack_int64_delta_frames_cpu,
                    )
                    tensor = torch.from_numpy(
                        unpack_int64_delta_frames_cpu(
                            arr.view(np.uint32),
                            frame_bases,
                            frame_widths,
                            frame_offsets,
                            count,
                            int(meta['frame_elements']),
                        )
                    )
                else:
                    values = np.empty(count, dtype=np.int64)
                    words = arr.view(np.uint32)
                    for frame_index in range(int(meta['frame_count'])):
                        start = frame_index * int(meta['frame_elements'])
                        end = min(count, start + int(meta['frame_elements']))
                        width = int(frame_widths[frame_index])
                        word_start = int(frame_offsets[frame_index])
                        word_end = int(frame_offsets[frame_index + 1])
                        from src.storage.encoding.unsigned_bitpack import unpack_unsigned_cpu
                        decoded = unpack_unsigned_cpu(
                            words[word_start:word_end],
                            end - start,
                            width,
                            np.dtype(np.int64),
                        ).numpy()
                        values[start:end] = (
                            decoded + int(frame_bases[frame_index])
                        )
                    tensor = torch.from_numpy(values)
            elif encoding == 'block_delta_unsigned':
                from src.storage.encoding.block_delta import (
                    decode_block_delta_cpu,
                    decode_block_delta_cuda,
                )
                block_elements = int(meta.get('block_elements', count))
                target_device = torch.device(device)
                if target_device.type == 'cuda':
                    encoded_tensor = torch.from_numpy(arr).to(target_device)
                    bases_tensor = torch.from_numpy(bases).to(target_device)
                    tensor = decode_block_delta_cuda(
                        encoded_tensor,
                        bases_tensor,
                        block_elements,
                    )
                else:
                    tensor = decode_block_delta_cpu(
                        arr,
                        bases,
                        block_elements,
                    )
                if result_dtype != torch.int64:
                    tensor = tensor.to(result_dtype)
                if shape:
                    tensor = tensor.reshape(shape)
            elif encoding == 'delta_prefix_sum':
                add_counter('arena_delta_offset_resources_loaded', 1)
                add_counter('arena_delta_offset_encoded_bytes', nbytes)
                add_counter(
                    'arena_delta_offset_logical_bytes',
                    count * torch.empty(0, dtype=result_dtype).element_size(),
                )
                base_value = int(meta.get('base_value', 0))
                source = torch.from_numpy(arr)
                target_device = torch.device(device)
                if target_device.type == 'cuda':
                    packed = source.to(device=target_device)
                    tensor = torch.empty(
                        count,
                        device=target_device,
                        dtype=result_dtype,
                    )
                    tensor[0] = base_value
                    torch.cumsum(
                        packed,
                        dim=0,
                        dtype=result_dtype,
                        out=tensor[1:],
                    )
                    if base_value:
                        tensor[1:] += base_value
                    add_counter('arena_delta_offset_gpu_scan_resources', 1)
                    add_counter('arena_delta_offset_gpu_scan_packed_bytes', nbytes)
                else:
                    tensor = torch.empty(count, dtype=result_dtype)
                    tensor[0] = base_value
                    torch.cumsum(
                        source,
                        dim=0,
                        dtype=result_dtype,
                        out=tensor[1:],
                    )
                    if base_value:
                        tensor[1:] += base_value
                if shape:
                    tensor = tensor.reshape(shape)
            else:
                target_device = torch.device(device)
                tensor = torch.from_numpy(arr).to(
                    device=target_device,
                    dtype=result_dtype,
                )
    else:
        encoding = meta.get('encoding')
        if encoding == 'unsigned_bitpack_v1':
            from src.storage.encoding.unsigned_bitpack import (
                unpack_unsigned_cpu,
                unpack_unsigned_cuda,
            )
            count = int(meta.get('numel', 0))
            word_count = int(meta['word_count'])
            target_device = torch.device(device)
            if target_device.type == 'cuda':
                words = np.fromfile(
                    path,
                    dtype=np.int32,
                    count=word_count,
                )
                packed_words = torch.from_numpy(words).to(target_device)
                tensor = unpack_unsigned_cuda(
                    packed_words,
                    count,
                    int(meta['bit_width']),
                    result_dtype,
                )
            else:
                words = np.fromfile(
                    path,
                    dtype=np.int32,
                    count=word_count,
                )
                tensor = unpack_unsigned_cpu(
                    words.view(np.uint32),
                    count,
                    int(meta['bit_width']),
                    numpy_dtype_from_torch(result_dtype),
                )
            value_base = int(meta.get('value_base', 0))
            if value_base:
                tensor.add_(value_base)
            if shape:
                tensor = tensor.reshape(shape)
        elif target_dtype is not None and target_dtype != logical_dtype:
            arr = np.fromfile(path, dtype=numpy_dtype_from_torch(dtype))
            if shape:
                arr = arr.reshape(shape)
            tensor = torch.from_numpy(arr).to(device=device, dtype=result_dtype)
        else:
            arr = np.fromfile(path, dtype=numpy_dtype_from_torch(dtype))
            if shape:
                arr = arr.reshape(shape)
            tensor = torch.from_numpy(arr).to(device)
    if tensor.dtype != result_dtype:
        tensor = tensor.to(result_dtype)
    return tensor


def load_delta_prefix_lengths(
    base_dir: str,
    meta: dict,
    device: str,
    *,
    allow_compat: bool = False,
):
    """Load delta-prefix storage as physical per-row lengths without scanning."""
    if meta.get('encoding') != 'delta_prefix_sum':
        raise ValueError('metadata is not delta-prefix storage')

    resource = meta.get('resource')
    if not isinstance(resource, str) or not resource:
        raise ValueError('raw tensor metadata missing resource')
    count = int(meta.get('numel', 0))
    encoded_numel = int(meta.get('encoded_numel', max(0, count - 1)))
    if encoded_numel != max(0, count - 1):
        raise ValueError('delta-prefix storage does not contain one delta per row')
    dtype = torch_dtype_from_name(meta.get('storage_dtype', meta.get('dtype')))
    path = resolve_resource_path(base_dir, resource)
    nbytes = int(
        meta.get(
            'nbytes',
            encoded_numel * torch.empty(0, dtype=dtype).element_size(),
        )
    )

    if (
        meta.get('format') == 'raw_tensor_arena'
        and torch.device(device).type == 'cuda'
    ):
        with profile_span(
            'raw_tensor_lengths_to_device',
            nbytes=nbytes,
            role=meta.get('role'),
            device=device,
        ):
            lengths = _load_packed_storage_range_cuda(
                base_dir,
                meta,
                dtype=dtype,
                count=encoded_numel,
                device=device,
                allow_compat=allow_compat,
            )
        add_counter('array_length_direct_resources_loaded', 1)
        add_counter('array_length_direct_encoded_bytes', nbytes)
        return lengths

    if meta.get('format') == 'raw_tensor_arena':
        add_counter('arena_mmap_resources_loaded', 1)
        add_counter('arena_mmap_bytes_loaded', nbytes)
        with profile_span(
            'raw_tensor_arena_map_lengths',
            nbytes=nbytes,
            role=meta.get('role'),
        ):
            mapped = _get_arena_mmap(path)
            array = np.frombuffer(
                mapped,
                dtype=numpy_dtype_from_torch(dtype),
                count=encoded_numel,
                offset=int(meta.get('offset', 0)),
            )
    else:
        with profile_span(
            'raw_tensor_file_read_lengths',
            nbytes=nbytes,
            role=meta.get('role'),
        ):
            array = np.fromfile(
                path,
                dtype=numpy_dtype_from_torch(dtype),
                count=encoded_numel,
            )

    with profile_span(
        'raw_tensor_lengths_to_device',
        nbytes=nbytes,
        role=meta.get('role'),
        device=device,
    ):
        lengths = torch.from_numpy(array).to(device=device)
    add_counter('array_length_direct_resources_loaded', 1)
    add_counter('array_length_direct_encoded_bytes', nbytes)
    return lengths


def _load_packed_storage_range_cuda(
    base_dir: str,
    meta: dict,
    *,
    dtype: torch.dtype,
    count: int,
    device: str,
    allow_compat: bool = False,
) -> torch.Tensor:
    """Load encoded storage words without decoding their logical values."""
    resource = meta.get('resource')
    if not isinstance(resource, str) or not resource:
        raise ValueError('packed tensor metadata missing resource')
    path = resolve_resource_path(base_dir, resource)
    element_size = torch.empty(0, dtype=dtype).element_size()
    nbytes = int(meta.get('nbytes', count * element_size))
    if nbytes != count * element_size:
        raise ValueError('packed tensor range size does not match storage shape')

    if meta.get('format') == 'raw_tensor_arena':
        offset = int(meta.get('offset', 0))
        try:
            from src.storage.io.gds_loader import (
                load_tensor_gds_range,
                should_use_gds_range,
            )
            if should_use_gds_range(
                path, nbytes, allow_compat=allow_compat
            ):
                with profile_span(
                    'packed_tensor_arena_gds_range',
                    nbytes=nbytes,
                    encoding=meta.get('encoding'),
                ):
                    tensor = load_tensor_gds_range(
                        path,
                        dtype=dtype,
                        nbytes=nbytes,
                        offset=offset,
                        shape=(count,),
                        device=device,
                    )
                add_counter('arena_gds_ranges_loaded', 1)
                add_counter('arena_gds_bytes_loaded', nbytes)
                return tensor
        except Exception as exc:
            from src.storage.io.fallback import record_physical_fallback
            record_physical_fallback('packed_tensor_arena.gds_range', exc)
        mapped = _get_arena_mmap(path)
        host = np.frombuffer(
            mapped,
            dtype=numpy_dtype_from_torch(dtype),
            count=count,
            offset=offset,
        )
        add_counter('arena_mmap_resources_loaded', 1)
        add_counter('arena_mmap_bytes_loaded', nbytes)
        return torch.from_numpy(host).to(device=device)

    host = np.fromfile(
        path,
        dtype=numpy_dtype_from_torch(dtype),
        count=count,
    )
    return torch.from_numpy(host).to(device=device)


def load_packed_unsigned_tensor(
    base_dir: str,
    meta: dict,
    device: str,
    *,
    allow_compat: bool = False,
    target_dtype: torch.dtype | None = None,
):
    """Load an unsigned bitpack without expanding its logical values."""
    if meta.get('encoding') != 'unsigned_bitpack_v1':
        raise ValueError('metadata is not an unsigned bitpack')
    if torch.device(device).type != 'cuda':
        raise ValueError('direct packed tensors require a CUDA device')
    from src.storage.encoding.unsigned_bitpack import PackedUnsignedTensor

    word_count = int(meta['word_count'])
    words = _load_packed_storage_range_cuda(
        base_dir,
        meta,
        dtype=torch.int32,
        count=word_count,
        device=device,
        allow_compat=allow_compat,
    )
    return PackedUnsignedTensor(
        words=words,
        count=int(meta.get('numel', 0)),
        bit_width=int(meta['bit_width']),
        dtype=target_dtype or torch_dtype_from_name(
            meta.get('logical_dtype', meta.get('dtype'))
        ),
        value_base=int(meta.get('value_base', 0)),
    )


def load_packed_block_delta_tensor(
    base_dir: str,
    meta: dict,
    device: str,
    *,
    allow_compat: bool = False,
):
    """Load block-delta storage without expanding its logical int64 values."""
    if meta.get('encoding') != 'block_delta_unsigned':
        raise ValueError('metadata is not unsigned block-delta storage')
    target_device = torch.device(device)
    if target_device.type != 'cuda':
        raise ValueError('direct block-delta tensors require a CUDA device')

    from src.storage.encoding.block_delta import PackedBlockDeltaTensor

    count = int(meta.get('numel', 0))
    encoded_nbytes = int(meta.get('encoded_nbytes', count * 4))
    block_count = int(meta.get('block_count', 0))
    nbytes = int(meta.get(
        'nbytes', encoded_nbytes + int(meta.get('bases_nbytes', block_count * 8))))
    device_blob = _load_packed_storage_range_cuda(
        base_dir,
        meta,
        dtype=torch.uint8,
        count=nbytes,
        device=device,
        allow_compat=allow_compat,
    )
    start = int(meta.get('offset', 0))
    bases_relative = int(
        meta.get('bases_offset', start + encoded_nbytes)
    ) - start
    encoded = device_blob[:encoded_nbytes].view(torch.int32)
    bases = device_blob[
        bases_relative:bases_relative + int(
            meta.get('bases_nbytes', block_count * 8)
        )
    ].view(torch.int64)
    return PackedBlockDeltaTensor(
        encoded=encoded,
        bases=bases,
        count=count,
        block_elements=int(meta.get('block_elements', count or 1)),
    )


def load_packed_int64_frames(
    base_dir: str,
    meta: dict,
    device: str,
    *,
    allow_compat: bool = False,
):
    """Load frame-bitpacked int64 storage without expanding logical values."""
    encoding = meta.get('encoding')
    if encoding not in {
        'frame_bitpack_int64_v1',
        'delta_frame_bitpack_int64_v1',
    }:
        raise ValueError('metadata is not int64 frame-bitpack storage')
    target_device = torch.device(device)
    if target_device.type != 'cuda':
        raise ValueError('direct frame-bitpack tensors require a CUDA device')

    start = int(meta.get('offset', 0))
    nbytes = int(meta['nbytes'])
    device_blob = _load_packed_storage_range_cuda(
        base_dir,
        meta,
        dtype=torch.uint8,
        count=nbytes,
        device=device,
        allow_compat=allow_compat,
    )

    def view_region(offset_key, nbytes_key, dtype):
        relative = int(meta[offset_key]) - start
        end = relative + int(meta[nbytes_key])
        return device_blob[relative:end].view(dtype)

    encoded_nbytes = int(meta['encoded_nbytes'])
    words = device_blob[:encoded_nbytes].view(torch.int32)
    bases = view_region('bases_offset', 'bases_nbytes', torch.int64)
    widths = view_region('widths_offset', 'widths_nbytes', torch.uint8)
    word_offsets = view_region(
        'offsets_offset',
        'offsets_nbytes',
        (
            torch.int32
            if meta.get('offsets_dtype') == 'int32'
            else torch.int64
        ),
    )
    physical_type = None
    if encoding == 'frame_bitpack_int64_v1':
        from src.storage.encoding.frame_bitpack import PackedInt64Frames
        physical_type = PackedInt64Frames
    else:
        from src.storage.encoding.delta_frame_bitpack import PackedInt64DeltaFrames
        physical_type = PackedInt64DeltaFrames
    return physical_type(
        words,
        bases,
        widths,
        word_offsets,
        int(meta.get('numel', 0)),
        int(meta['frame_elements']),
    )

def resolve_resource_path(base_dir: str, resource: str) -> str:
    path = resource if os.path.isabs(resource) else os.path.join(base_dir, resource)
    return os.path.normpath(path)
