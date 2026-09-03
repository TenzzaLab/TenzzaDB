"""Bounded-memory full JSON initialization."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np

from src.init.column_builder import (
    create_json_column_from_parsed_or_buffers,
    create_string_column,
)
from src.init.native import parse_jsonl_native
from src.utils.init_profiler import add_counter, profile_span


_ARRAY_KEYS = (
    'null_rows', 'bool_rows', 'bool_values', 'int_rows', 'int_values',
    'float_rows', 'float_values', 'string_rows', 'string_starts',
    'string_lengths', 'string_bytes', 'string_codes', 'object_rows',
)
_ROW_KEYS = {
    'null_rows', 'bool_rows', 'int_rows', 'float_rows', 'string_rows',
    'object_rows',
}

try:
    _MALLOC_TRIM = ctypes.CDLL(None).malloc_trim
    _MALLOC_TRIM.argtypes = [ctypes.c_size_t]
    _MALLOC_TRIM.restype = ctypes.c_int
except (AttributeError, OSError):
    _MALLOC_TRIM = None


def _trim_process_heap() -> None:
    """Return freed glibc heap pages after a large path is persisted."""
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


def _trim_cuda_allocator_cache() -> None:
    """Release inactive PyTorch blocks between persisted bounded paths."""
    if os.getenv('TCR_JSON_GPU_EMPTY_CACHE_PER_PATH', '0') != '1':
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _spool_name(path: str) -> str:
    return hashlib.sha1(path.encode('utf-8')).hexdigest() + '.pkl'


def _stream_spool_dir(table_dir: Path) -> Path:
    spool_root = os.getenv('TCR_JSON_STREAM_SPOOL_DIR', '').strip()
    if not spool_root:
        return table_dir.parent / f'.{table_dir.name}.json-init-spool'
    root = Path(spool_root).expanduser().resolve()
    table_key = hashlib.sha1(str(table_dir.resolve()).encode('utf-8')).hexdigest()[:16]
    return root / f'.{table_dir.name}-{table_key}.json-init-spool'


def _append_record(file_path: Path, record) -> None:
    with file_path.open('ab') as out:
        pickle.dump(record, out, protocol=pickle.HIGHEST_PROTOCOL)


def _rewrite_array_file(file_path: Path, old_dtype: np.dtype,
                        new_dtype: np.dtype) -> None:
    temp_path = file_path.with_suffix(file_path.suffix + '.rewrite')
    chunk_values = max(1, (64 * 1024 * 1024) // int(old_dtype.itemsize))
    with file_path.open('rb') as source, temp_path.open('wb') as target:
        while True:
            values = np.fromfile(source, dtype=old_dtype, count=chunk_values)
            if not values.size:
                break
            values.astype(new_dtype, copy=False).tofile(target)
    temp_path.replace(file_path)


def _compact_string_length_dtype(value: np.ndarray) -> np.dtype:
    max_value = int(value.max()) if value.size else 0
    if max_value < 0:
        raise ValueError('negative string length during streaming init')
    if max_value <= np.iinfo(np.uint8).max:
        return np.dtype(np.uint8)
    if max_value <= np.iinfo(np.int16).max:
        return np.dtype(np.int16)
    return np.dtype(np.int32)


def _iter_records(file_path: Path):
    with file_path.open('rb') as source:
        while True:
            try:
                yield pickle.load(source)
            except EOFError:
                return


def _append_scalar_arrays(spool_dir: Path, state: dict, meta: dict,
                          row_offset: int) -> dict:
    extra = {}
    byte_offset = int(state.get('string_bytes', 0))
    state['type_mask'] = int(state.get('type_mask', 0)) | int(meta.get('type_mask', 0))
    arrays = state.setdefault('arrays', {})
    for key, raw_value in meta.items():
        if key not in _ARRAY_KEYS:
            if key != 'type_mask':
                extra[key] = raw_value
            continue
        value = np.asarray(raw_value)
        if key in _ROW_KEYS:
            if value.size:
                value = value + row_offset
            if os.getenv(
                'TCR_JSON_STREAM_ROW_INDEX_INT32', '1'
            ).strip().lower() not in {'0', 'false', 'no', 'off'}:
                if value.size and (
                    int(value.min()) < 0
                    or int(value.max()) > np.iinfo(np.int32).max
                ):
                    raise OverflowError(
                        f'{key} exceeds int32 row-index range during streaming init'
                    )
                value = value.astype(np.int32, copy=False)
        elif key == 'string_starts' and value.size:
            value = value + byte_offset
        if (
            key == 'string_lengths'
            and os.getenv(
                'TCR_JSON_STREAM_COMPACT_LENGTHS', '1'
            ).strip().lower() not in {'0', 'false', 'no', 'off'}
        ):
            desired_dtype = _compact_string_length_dtype(value)
            existing_state = arrays.get(key)
            if existing_state is not None:
                current_dtype = np.dtype(existing_state['dtype'])
                if desired_dtype.itemsize > current_dtype.itemsize:
                    _rewrite_array_file(
                        spool_dir / existing_state['file'],
                        current_dtype,
                        desired_dtype,
                    )
                    existing_state['dtype'] = desired_dtype.str
                    current_dtype = desired_dtype
                desired_dtype = current_dtype
            value = value.astype(desired_dtype, copy=False)
        array_state = arrays.setdefault(key, {
            'dtype': value.dtype.str,
            'count': 0,
            'file': f"{state['prefix']}.{key}.bin",
        })
        if value.dtype.str != array_state['dtype']:
            raise TypeError(f"dtype changed for {key}: {value.dtype.str} != {array_state['dtype']}")
        if value.size:
            with (spool_dir / array_state['file']).open('ab') as out:
                value.tofile(out)
            array_state['count'] += int(value.size)
    state['string_bytes'] = byte_offset + int(np.asarray(
        meta.get('string_bytes', ())).size)
    return extra


def _load_scalar_state(spool_dir: Path, state: dict, records):
    merged = {'type_mask': int(state.get('type_mask', 0))}
    for key, array_state in state.get('arrays', {}).items():
        dtype = np.dtype(array_state['dtype'])
        count = int(array_state['count'])
        if count:
            merged[key] = np.memmap(
                spool_dir / array_state['file'], mode='r', dtype=dtype,
                shape=(count,))
        else:
            merged[key] = np.empty(0, dtype=dtype)
    string_values = []
    categories = []
    for _, _, _, _, extra in records:
        string_values.extend(extra.get('string_values', ()))
        categories.extend(extra.get('string_categories', ()))
    if string_values:
        merged['string_values'] = string_values
    if categories:
        merged['string_categories'] = categories
    return merged


def _build_path_column(path: str, total_rows: int, spool_dir: Path,
                       state: dict, device: str):
    records = list(_iter_records(spool_dir / state['record']))
    tags = 0
    entries = []
    for row_offset, _, chunk_tags, chunk_entries, _ in records:
        tags |= int(chunk_tags)
        entries.extend(
            (int(row_idx) + row_offset, value)
            for row_idx, value in chunk_entries
        )
    scalar_meta = _load_scalar_state(spool_dir, state, records)
    object_string_fastpath = (
        int(scalar_meta.get('type_mask', 0)) & ~1 == 16
        and len(scalar_meta.get('null_rows', ())) == 0
        and len(scalar_meta.get('object_rows', ())) > 0
    )
    mixed_object_path = bool(tags & 1) and bool(tags & (2 | 4))
    if (
        mixed_object_path
        and not object_string_fastpath
        and len(scalar_meta.get('object_rows', ()))
    ):
        entries.extend(
            (int(row_idx), ('OBJECT', {}))
            for row_idx in scalar_meta['object_rows']
        )
    scalar_buffers = {path: scalar_meta} if scalar_meta.get('type_mask', 0) else {}
    json_col = create_json_column_from_parsed_or_buffers(
        total_rows, {path}, {path: entries}, {path: tags},
        scalar_buffers=scalar_buffers, device=device)
    for _, sub_col in json_col.iter_path_columns():
        return sub_col
    return None


def _missing_scalar_column(row_count: int, declared_type: str, device: str):
    import torch

    from src.storage.columns.column import Column
    from src.storage.datatype import DataType

    declared_type = str(declared_type).upper()
    isnull = torch.ones(row_count, dtype=torch.bool, device=device)
    if declared_type.startswith('STRING') or declared_type == 'CHAR':
        # Keep only one dictionary payload and row-aligned compact codes. This
        # avoids constructing a billion-element Python object list for a wholly
        # missing string column.
        column = create_string_column([''], device=device, force_eager_encode=True)
        column.enum = True
        column.encode = torch.zeros(row_count, dtype=torch.uint8, device=device)
        column._display_values = ['']
        column._value_to_code = {'': 0}
        column.raw_min_max = [0, 0]
        column.isnull = isnull
        return column
    if declared_type in {'FLOAT', 'DOUBLE'}:
        return Column(
            torch.zeros(row_count, dtype=torch.float64, device=device),
            dtype=DataType.float, device=device, isnull=isnull,
            raw_min_max=[0.0, 0.0],
        )
    dtype = DataType.date if declared_type == 'DATE' else DataType.int
    return Column(
        torch.zeros(row_count, dtype=torch.int64, device=device),
        dtype=dtype, device=device, isnull=isnull, raw_min_max=[0, 0],
    )


def _normalize_scalar_column(column, declared_type: str, name: str):
    """Enforce the declared scalar schema after JSON-native construction."""
    import torch

    from src.storage.columns.column import CharColumn, Column
    from src.storage.datatype import DataType

    declared_type = str(declared_type).upper()
    family = 'STRING' if declared_type.startswith('STRING-') else declared_type
    if family in {'STRING', 'CHAR'}:
        if not isinstance(column, CharColumn):
            raise TypeError(
                f'column {name} is declared {declared_type} but contains non-string values')
        lengths = getattr(getattr(column, 'data', None), 'str_length', None)
        if (
            isinstance(lengths, torch.Tensor)
            and lengths.numel()
            and (family == 'CHAR' or declared_type.startswith('STRING-'))
        ):
            limit = 1 if family == 'CHAR' else int(declared_type.split('-', 1)[1])
            if int(lengths.max().item()) > limit:
                raise ValueError(
                    f'column {name} exceeds declared {declared_type} length {limit}')
        return column
    if not isinstance(column, Column) or isinstance(column, CharColumn):
        raise TypeError(
            f'column {name} is declared {declared_type} but contains non-numeric values')
    if family in {'FLOAT', 'DOUBLE'}:
        if column.dtype not in {DataType.int, DataType.float}:
            raise TypeError(
                f'column {name} is declared {declared_type} but is not numeric')
        if column.dtype == DataType.float and column.data.dtype == torch.float64:
            return column
        data = column.data.to(torch.float64)
        raw_min_max = None
        if column.raw_min_max is not None:
            raw_min_max = [float(value) for value in column.raw_min_max]
        return Column(
            data, dtype=DataType.float, device=column.device,
            isnull=column.isnull, raw_min_max=raw_min_max)
    if family in {'INTEGER', 'DATE'}:
        if column.dtype != DataType.int:
            raise TypeError(
                f'column {name} is declared {declared_type} but contains non-integer values')
        if family == 'INTEGER':
            return column
        return Column(
            column.data, dtype=DataType.date, device=column.device,
            isnull=column.isnull, raw_min_max=column.raw_min_max)
    raise ValueError(f'unsupported scalar type for streaming Init: {declared_type}')


def stream_table_to_storage(input_path: str, storage, table_name: str,
                            column_names, column_types,
                            device: str = 'cuda:0',
                            materialized_paths=None) -> int:
    """Stream a JSONL table with scalar and one or more JSON columns.

    A document-only schema (for example ``J JSON``) treats every input line as
    the value of that JSON column. For a mixed schema, each line is a JSON
    object: top-level fields matching scalar column names become scalar columns,
    while the field matching the JSON column contains that column's document.
    Both layouts share the same parser, bounded spool, builders, arena, and
    manifest commit.
    """
    column_names = [str(name).upper() for name in column_names]
    column_types = [str(dtype).upper() for dtype in column_types]
    if len(column_names) != len(column_types) or not column_names:
        raise ValueError('column_names and column_types must be non-empty and aligned')
    json_indexes = [
        index for index, dtype in enumerate(column_types)
        if dtype == 'JSON'
    ]
    if not json_indexes:
        raise ValueError('streaming Init requires at least one JSON column')
    json_names = [column_names[index] for index in json_indexes]
    scalar_schema = {
        name: dtype for name, dtype in zip(column_names, column_types)
        if dtype != 'JSON'
    }
    supported_scalar_types = {
        'INTEGER', 'FLOAT', 'DOUBLE', 'DATE', 'CHAR', 'STRING'
    }
    for name, declared_type in scalar_schema.items():
        family = 'STRING' if declared_type.startswith('STRING-') else declared_type
        if family not in supported_scalar_types:
            raise ValueError(
                f'unsupported scalar type for streaming Init: '
                f'{name} {declared_type}')
    document_only = len(column_names) == 1 and len(json_names) == 1

    input_path = os.path.abspath(input_path)
    requested_paths = {
        str(path).strip()
        for path in (materialized_paths or ())
        if str(path).strip()
    }
    materialized_by_json = {name: set() for name in json_names}
    for requested in requested_paths:
        for json_name in json_names:
            prefix = f'{json_name}.'
            if requested[:len(prefix)].casefold() == prefix.casefold():
                materialized_by_json[json_name].add(requested[len(prefix):])
                break
        else:
            if len(json_names) != 1:
                raise ValueError(
                    f'unqualified materialized path {requested!r} is ambiguous '
                    f'for JSON columns {json_names}')
            materialized_by_json[json_names[0]].add(requested)

    parser_paths = materialized_by_json[json_names[0]] if document_only else set()
    if not document_only and requested_paths:
        parser_paths = set(scalar_schema)
        for json_name, paths in materialized_by_json.items():
            parser_paths.update(f'{json_name}.{path}' for path in paths)
    file_size = os.path.getsize(input_path)
    chunk_bytes = max(64 * 1024 * 1024, int(os.getenv(
        'TCR_JSON_STREAM_CHUNK_BYTES', str(512 * 1024 * 1024))))
    num_threads = max(1, int(os.getenv('TCR_JSON_NATIVE_PARSE_THREADS', '8')))
    table_dir = Path(storage.base_path) / table_name
    spool_dir = _stream_spool_dir(table_dir)
    shutil.rmtree(spool_dir, ignore_errors=True)
    spool_dir.mkdir(parents=True)
    json_path_indexes = {name: {} for name in json_names}
    scalar_index = {}
    discovered_paths = set()
    total_rows = 0

    try:
        with profile_span('streaming_json_init:parse_spool', bytes=file_size):
            for byte_start in range(0, file_size, chunk_bytes):
                byte_end = min(file_size, byte_start + chunk_bytes)
                result = parse_jsonl_native(
                    input_path, emit_scalar_entries=False, emit_string_bytes=True,
                    emit_string_encode=False, emit_string_values=False,
                    num_threads=num_threads, byte_start=byte_start, byte_end=byte_end,
                    materialized_paths=parser_paths)
                row_count, keys, path_values, path_tags, scalar_buffers = result
                row_offset = total_rows
                total_rows += int(row_count)
                for path in keys:
                    path = str(path)
                    if document_only:
                        output_path = path
                        json_name = json_names[0]
                        target_index = json_path_indexes[json_name]
                        target_is_json = True
                        state_key = f'JSON:{json_name}:{output_path}'
                    else:
                        root, separator, child = path.partition('.')
                        scalar_name = next(
                            (name for name in scalar_schema
                             if name.casefold() == root.casefold()),
                            None,
                        )
                        matched_json_name = next(
                            (name for name in json_names
                             if name.casefold() == root.casefold()),
                            None,
                        )
                    if not document_only and scalar_name is not None and not separator:
                        output_path = scalar_name
                        target_index = scalar_index
                        target_is_json = False
                        state_key = f'SCALAR:{output_path}'
                    elif not document_only and matched_json_name is not None and separator:
                        json_name = matched_json_name
                        output_path = child
                        target_index = json_path_indexes[json_name]
                        target_is_json = True
                        state_key = f'JSON:{json_name}:{output_path}'
                    elif not document_only:
                        continue
                    if target_is_json:
                        discovered_paths.add(f'{json_name}.{output_path}')
                        selected_paths = materialized_by_json[json_name]
                        if selected_paths and not any(
                            requested == output_path
                            or requested.casefold() == output_path.casefold()
                            for requested in selected_paths
                        ):
                            continue
                    state = target_index.setdefault(output_path, {
                        'prefix': _spool_name(state_key).removesuffix('.pkl'),
                        'record': _spool_name(state_key),
                    })
                    scalar_meta = scalar_buffers.get(path) or {}
                    extra_meta = _append_scalar_arrays(
                        spool_dir, state, scalar_meta, row_offset)
                    entries = path_values.get(path, ())
                    if 'object_rows' in scalar_meta:
                        if len(entries) == len(scalar_meta['object_rows']):
                            entries = ()
                        else:
                            entries = [
                                entry for entry in entries
                                if not (
                                    isinstance(entry[1], tuple)
                                    and entry[1][0] == 'OBJECT'
                                )
                            ]
                    _append_record(
                        spool_dir / state['record'],
                        (row_offset, int(row_count), int(path_tags.get(path, 0)),
                         entries, extra_meta),
                    )
                del result, keys, path_values, path_tags, scalar_buffers
                gc.collect()

        (spool_dir / 'index.json').write_text(
            json.dumps({
                'rows': total_rows,
                'scalar_columns': scalar_index,
                'json_paths': json_path_indexes,
            }, indent=2),
            encoding='utf-8')
        add_counter(
            'json_stream_spool_bytes',
            sum(path.stat().st_size for path in spool_dir.rglob('*') if path.is_file()),
        )

        def release_state(state):
            for spool_file in spool_dir.glob(f"{state['prefix']}*"):
                spool_file.unlink(missing_ok=True)
            _trim_process_heap()
            _trim_cuda_allocator_cache()

        def scalar_columns():
            for index, (name, declared_type) in enumerate(scalar_schema.items(), 1):
                state = scalar_index.get(name)
                if state is None:
                    column = _missing_scalar_column(
                        total_rows, declared_type, device=device)
                else:
                    with profile_span('streaming_json_init:build_scalar', column=name,
                                      rows=total_rows):
                        column = _build_path_column(
                            name, total_rows, spool_dir, state, device=device)
                    if column is None:
                        column = _missing_scalar_column(
                            total_rows, declared_type, device=device)
                    else:
                        column = _normalize_scalar_column(
                            column, declared_type, name)
                yield name, column
                del column
                if state is not None:
                    release_state(state)
                if index % 32 == 0:
                    gc.collect()
                    _trim_process_heap()

        def path_columns(json_name):
            path_index_map = json_path_indexes[json_name]
            for path_index, path in enumerate(sorted(path_index_map), 1):
                state = path_index_map[path]
                with profile_span('streaming_json_init:build_path', path=path,
                                  rows=total_rows):
                    column = _build_path_column(
                        path, total_rows, spool_dir, state, device=device)
                if column is not None:
                    yield path, column
                del column
                release_state(state)
                if path_index % 32 == 0:
                    gc.collect()
                    _trim_process_heap()

        with profile_span('streaming_json_init:finalize', rows=total_rows,
                          paths=sum(len(index) for index in json_path_indexes.values()),
                          columns=len(column_names)):
            storage.save_streamed_table(
                table_name=table_name,
                column_names=column_names,
                column_types=dict(zip(column_names, column_types)),
                length=total_rows,
                scalar_columns=scalar_columns(),
                json_columns={
                    json_name: path_columns(json_name)
                    for json_name in json_names
                },
                device=device,
            )
        add_counter('json_stream_chunks', (file_size + chunk_bytes - 1) // chunk_bytes)
        add_counter('json_rows', total_rows)
        add_counter('json_paths_discovered', len(discovered_paths))
        add_counter(
            'json_paths_materialized',
            sum(len(index) for index in json_path_indexes.values()))
        return total_rows
    finally:
        shutil.rmtree(spool_dir, ignore_errors=True)


def stream_jsonl_to_storage(input_path: str, storage, table_name: str,
                            column_name: str, device: str = 'cuda:0',
                            materialized_paths=None) -> int:
    """Compatibility wrapper for the document-only JSONL layout."""
    return stream_table_to_storage(
        input_path=input_path,
        storage=storage,
        table_name=table_name,
        column_names=[column_name],
        column_types=['JSON'],
        device=device,
        materialized_paths=materialized_paths,
    )
