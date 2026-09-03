"""Core manifest, planning, validation, and scalar/array storage machinery."""

import os
import json
import hashlib
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from concurrent.futures import ThreadPoolExecutor, as_completed

import torch

import config
from src.utils.init_profiler import add_counter, profile_span

from src.storage import Table
from src.storage.columns.column import AbstractColumn, Column
from src.storage.columns.json_column import JsonColumn
from src.storage.columns.array_column import ArrayColumn

@dataclass
class JsonPathLoadPlan:
    path_str: str
    file_path: str
    preferred_entry: dict
    load_string_data: bool
    load_array_elements: bool = True
    variant_type_only: bool = False
    array_element_kind: Optional[str] = None
    allow_compat_packed_transport: bool = False
    load_value: bool = True

@dataclass
class ColumnLoadPlan:
    col_name: str
    col_type: str
    load_string_data: bool
    file_path: Optional[str] = None
    preferred_entry: Optional[dict] = None
    json_meta: Optional[dict] = None
    json_path_plans: Optional[List[JsonPathLoadPlan]] = None
    load_value: bool = True

class ColumnarStorageCore:
    """列式存储管理器"""

    MANIFEST_FORMAT = 'columnar_manifest_arena_v1'
    MANIFEST_SCHEMA_VERSION = 3
    ARENA_ENTRY_FORMATS = frozenset({
        'raw_column', 'char_column', 'variant_column', 'array_column',
        'flat_array_column', 'json_column', 'raw_tensor_arena',
    })

    def __init__(self, base_path: str):
        """
        Args:
            base_path: 数据库存储根目录（如 storage/JSON_TEST）
        """
        self.base_path = base_path

    @staticmethod
    def _resolve_requested_path(all_paths, requested: str) -> Optional[str]:
        if requested in all_paths:
            return requested
        folded = [path for path in all_paths
                  if path.casefold() == requested.casefold()]
        if len(folded) > 1:
            raise ValueError(
                f'case-ambiguous JSON path {requested!r}; use exact key spelling')
        return folded[0] if folded else None

    def save_streamed_json_table(self, table_name: str, column_name: str,
                                 length: int, path_columns, device: str = 'cuda:0'):
        """Persist the document-only JSONL layout through the unified writer."""
        return self.save_streamed_table(
            table_name=table_name,
            column_names=[column_name],
            column_types={column_name.upper(): 'JSON'},
            length=length,
            scalar_columns=(),
            json_columns={column_name.upper(): path_columns},
            device=device,
        )

    @staticmethod
    def _path_resource_name(path: str) -> str:
        digest = hashlib.sha256(path.encode('utf-8')).hexdigest()[:24]
        return f'path-{digest}'

    @staticmethod
    def _fsync_tree(root: str) -> None:
        for current, _, files in os.walk(root):
            for name in files:
                path = os.path.join(current, name)
                with open(path, 'rb') as handle:
                    os.fsync(handle.fileno())
            directory_fd = os.open(current, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)

    @staticmethod
    def _remove_generation(path: str) -> None:
        arena = os.path.join(path, '_tensors.arena')
        external_target = os.path.realpath(arena) if os.path.islink(arena) else None
        shutil.rmtree(path, ignore_errors=True)
        if external_target and os.path.isfile(external_target):
            try:
                os.unlink(external_target)
            except OSError:
                pass

    def save_streamed_table(self, table_name: str, column_names,
                            column_types, length: int, scalar_columns,
                            json_columns, device: str = 'cuda:0'):
        """Persist one complete generation and publish it atomically."""
        os.makedirs(self.base_path, exist_ok=True)
        table_dir = os.path.join(self.base_path, table_name)
        if os.path.exists(table_dir):
            raise FileExistsError(
                f'table storage already exists and will not be overwritten: {table_dir}')
        staging_dir = tempfile.mkdtemp(
            prefix=f'.{table_name}.staging-', dir=self.base_path)
        published = False
        try:
            self._save_streamed_table_generation(
                table_name, column_names, column_types, length,
                scalar_columns, json_columns, device=device,
                target_dir=staging_dir,
            )
            manifest_path = os.path.join(staging_dir, '_manifest.json')
            with open(manifest_path, encoding='utf-8') as handle:
                manifest = json.load(handle)
            self._validate_manifest(manifest, table_dir=staging_dir)
            self._fsync_tree(staging_dir)
            os.replace(staging_dir, table_dir)
            published = True
            parent_fd = os.open(self.base_path, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        except Exception:
            if not published:
                self._remove_generation(staging_dir)
            raise

    def _save_streamed_table_generation(self, table_name: str, column_names,
                                        column_types, length: int, scalar_columns,
                                        json_columns, device: str = 'cuda:0',
                                        target_dir: Optional[str] = None):
        """Persist scalar and JSON columns in one manifest-addressed arena.

        Both iterables are consumed lazily, preserving the bounded-memory Init
        contract. ``json_columns`` maps each JSON column name to an iterator of
        ``(relative_path, physical_column)`` pairs.
        """
        table_dir = target_dir or os.path.join(self.base_path, table_name)
        os.makedirs(table_dir, exist_ok=True)
        column_files = {}
        json_entries = {}
        from src.storage.io.raw_tensor import raw_tensor_arena

        # The manifest-addressed table arena is the only persisted tensor
        # layout. I/O backends may differ at load time, but serializers never
        # create backend-specific column files.
        with raw_tensor_arena(table_dir, enabled=True) as arena_meta:
            for col_name, column in scalar_columns:
                col_name = str(col_name).upper()
                with profile_span('columnar_save_column:streamed_scalar',
                                  column=col_name, kind=type(column).__name__):
                    column_files[col_name] = self._save_column(
                        column, os.path.join(table_dir, col_name))
                del column

            for json_name, path_columns in json_columns.items():
                json_name = str(json_name).upper()
                json_dir = os.path.join(table_dir, json_name)
                path_entries = {}
                for path_str, sub_col in path_columns:
                    col_file = os.path.join(
                        json_dir, self._path_resource_name(path_str))
                    with profile_span('columnar_save_json_column:one_path', path=path_str,
                                      kind=type(sub_col).__name__):
                        path_entries[path_str] = self._save_column(sub_col, col_file)
                    del sub_col
                json_entries[json_name] = {
                    'path_entries': path_entries,
                    'use_fst': True,
                    'length': int(length),
                }

        manifest = {
            'table_name': table_name,
            'length': int(length),
            'device': device,
            'column_names': list(column_names),
            'column_types': {
                str(name).upper(): str(dtype).upper()
                for name, dtype in column_types.items()
            },
            'json_columns': json_entries,
            'column_files': column_files,
            'format_version': self.MANIFEST_FORMAT,
            'manifest_schema_version': self.MANIFEST_SCHEMA_VERSION,
            'generation_id': os.path.basename(table_dir),
            'created_ns': time.time_ns(),
            'json_path_semantics': 'quoted_exact_unquoted_folded',
        }
        manifest['tensor_arena'] = arena_meta
        with open(os.path.join(table_dir, '_manifest.json'), 'w') as f:
            json.dump(manifest, f, separators=(',', ':'))
        add_counter(
            'columnar_json_paths_saved',
            sum(len(meta['path_entries']) for meta in json_entries.values()),
        )
        add_counter('columnar_scalar_columns_saved', len(column_files))

    def _save_column(self, column: AbstractColumn, file_path: str) -> dict:
        """
        保存单个列。

        Base serializers cover scalar and array columns. Specialized column
        kinds must be handled by the canonical subclass; unknown kinds fail
        instead of falling back to Python object serialization.
        """
        if isinstance(column, Column):
            return self._save_raw_column(column, file_path)
        elif isinstance(column, ArrayColumn):
            return self._save_array_column(column, file_path)
        else:
            raise TypeError(
                'unsupported physical column type for manifest storage: '
                f'{type(column).__module__}.{type(column).__name__}'
            )

    def _save_raw_column(self, column: Column, file_path: str) -> dict:
        base_path = f'{file_path}.data'
        from src.storage.io.raw_tensor import write_raw_tensor
        data_meta = write_raw_tensor(column.data, base_path, role='column_data')
        isnull_meta = None
        if column.isnull is not None:
            isnull_path = f'{file_path}.isnull'
            isnull_meta = write_raw_tensor(column.isnull, isnull_path, role='column_isnull')
        return {
            'format': 'raw_column',
            'resource': os.path.basename(base_path),
            'data': data_meta,
            'isnull': isnull_meta,
            'dtype': column.dtype,
            'raw_min_max': column.raw_min_max,
        }

    def _save_array_column(self, column: ArrayColumn, file_path: str) -> dict:
        array_dir = f'{file_path}.array'

        from src.storage.io.raw_tensor import write_raw_tensor
        if not isinstance(column.elements, ArrayColumn):
            offsets_meta = write_raw_tensor(
                column.row_offsets,
                os.path.join(array_dir, 'row_offsets.bin'),
                role='array_row_offsets'
            )
            isnull_meta = None
            if column.isnull is not None:
                isnull_meta = write_raw_tensor(
                    column.isnull,
                    os.path.join(array_dir, 'isnull.bin'),
                    role='array_isnull'
                )
            elements_entry = self._save_column(
                column.elements,
                os.path.join(array_dir, 'elements')
            )
            return {
                'format': 'array_column',
                'resource': os.path.basename(array_dir),
                'row_offsets': offsets_meta,
                'isnull': isnull_meta,
                'elements': elements_entry,
                'dtype': column.dtype,
                'raw_min_max': column.raw_min_max,
                'format_version': 'array_column_v1',
            }

        layers = []
        current = column
        while isinstance(current, ArrayColumn):
            layer_id = len(layers)
            offsets_meta = write_raw_tensor(
                current.row_offsets,
                os.path.join(array_dir, f'layer_{layer_id}_row_offsets.bin'),
                role='array_row_offsets'
            )
            isnull_meta = None
            if current.isnull is not None:
                isnull_meta = write_raw_tensor(
                    current.isnull,
                    os.path.join(array_dir, f'layer_{layer_id}_isnull.bin'),
                    role='array_isnull'
                )
            layers.append({
                'row_offsets': offsets_meta,
                'isnull': isnull_meta,
                'dtype': current.dtype,
                'raw_min_max': current.raw_min_max,
            })
            current = current.elements

        elements_entry = self._save_column(current, os.path.join(array_dir, 'elements'))
        return {
            'format': 'flat_array_column',
            'resource': os.path.basename(array_dir),
            'layers': layers,
            'elements': elements_entry,
            'dtype': column.dtype,
            'raw_min_max': column.raw_min_max,
            'format_version': 'flat_array_column_v1',
        }

    def load_table(self, table_name: str,
                   selected_columns: Optional[List[str]] = None,
                   json_paths: Optional[Dict[str, List[str]]] = None,
                   array_metadata_paths: Optional[Dict[str, List[str]]] = None,
                   variant_type_paths: Optional[Dict[str, List[str]]] = None,
                   array_element_kinds: Optional[Dict[str, Dict[str, str]]] = None,
                   string_literal_paths: Optional[Dict[str, List[str]]] = None,
                   validity_only_columns: Optional[List[str]] = None,
                   validity_only_paths: Optional[Dict[str, List[str]]] = None,
                   eager_string_columns: Optional[List[str]] = None,
                   eager_string_paths: Optional[Dict[str, List[str]]] = None,
                   device: str = 'cpu') -> Table:
        table_dir = os.path.join(self.base_path, table_name)

        # manifest 作为唯一 metadata 入口（按 re-init 后新格式运行）
        manifest_file = os.path.join(table_dir, '_manifest.json')
        if not os.path.exists(manifest_file):
            raise FileNotFoundError(
                f"Missing {manifest_file}. Please re-init to generate new columnar manifest."
            )

        with profile_span('columnar_load:manifest_read', table=table_name):
            with open(manifest_file, 'r') as f:
                metadata = json.load(f)

        self._validate_manifest(
            metadata, table_dir=table_dir, validate_all_resources=False)
        with profile_span('columnar_load:compile_plan', table=table_name):
            plan = self._compile_table_load_plan(
                table_dir=table_dir,
                metadata=metadata,
                selected_columns=selected_columns,
                json_paths=json_paths,
                array_metadata_paths=array_metadata_paths,
                variant_type_paths=variant_type_paths,
                array_element_kinds=array_element_kinds,
                string_literal_paths=string_literal_paths,
                validity_only_columns=validity_only_columns,
                validity_only_paths=validity_only_paths,
                eager_string_columns=eager_string_columns,
                eager_string_paths=eager_string_paths,
            )
        self._validate_load_plan_resources(
            metadata, table_dir=table_dir, plan=plan)
        with profile_span('columnar_load:execute_plan', table=table_name, columns=len(plan)):
            return self._load_table_from_plan(table_name, metadata, plan, device)

    def _load_table_from_plan(self, table_name: str, metadata: dict, plan: List[ColumnLoadPlan], device: str) -> Table:
        columns_to_load = [p.col_name for p in plan]

        if bool(getattr(config, 'columnar_verbose', False)):
            print(f"[COLUMNAR LOAD] {table_name}")
            print(f"  Device: {device}")
            print(f"  Columns: {len(columns_to_load)}/{len(metadata.get('column_names', columns_to_load))}")

        # 并行加载每一列（包括 JSON 列）
        loaded_columns = [None] * len(columns_to_load)
        loaded_names = [None] * len(columns_to_load)

        try:
            max_workers = max(
                1, int(getattr(config, 'columnar_num_workers', 1) or 1)
            )
        except Exception:
            max_workers = 1
        parallel = max_workers > 1

        def _load_one(idx: int, col_plan: ColumnLoadPlan):
            col_name_upper = col_plan.col_name.upper()
            if col_plan.col_type == 'JSON':
                column = self._load_json_column_from_plan(
                    col_name=col_name_upper,
                    json_meta=col_plan.json_meta or {},
                    path_plans=col_plan.json_path_plans or [],
                    device=device,
                )
                return idx, col_plan.col_name, column, f"    ✓ {col_name_upper} (JSON, {len(column.get_all_paths())} paths)"

            column = self._load_column(
                col_plan.file_path or '',
                device,
                load_string_data=col_plan.load_string_data,
                load_value=col_plan.load_value,
                preferred_entry=col_plan.preferred_entry,
            )
            return idx, col_plan.col_name, column, f"    ✓ {col_name_upper} ({col_plan.col_type})"

        # 小列数时避免线程开销
        if (not parallel) or len(columns_to_load) <= 1 or max_workers <= 1:
            for i, col_plan in enumerate(plan):
                idx, name, col, msg = _load_one(i, col_plan)
                loaded_columns[idx] = col
                loaded_names[idx] = name
                if bool(getattr(config, 'columnar_verbose', False)):
                    print(msg)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = [ex.submit(_load_one, i, col_plan) for i, col_plan in enumerate(plan)]
                for fut in as_completed(futures):
                    idx, name, col, msg = fut.result()
                    loaded_columns[idx] = col
                    loaded_names[idx] = name
                    if bool(getattr(config, 'columnar_verbose', False)):
                        print(msg)

        # 构建表
        table = Table(
            column_names=loaded_names,
            columns=loaded_columns,
            length=metadata['length'],
            device=device
        )

        return table

    @staticmethod
    def _resolve_manifest_resource(root: str, base_dir: str, resource: str) -> str:
        lexical = os.path.abspath(os.path.join(base_dir, resource))
        root_absolute = os.path.abspath(root)
        if os.path.commonpath((root_absolute, lexical)) != root_absolute:
            raise ValueError(f'manifest resource escapes table directory: {resource}')
        # The arena may intentionally be a symlink to a configured external
        # volume. Only the manifest's lexical path is allowed to cross through
        # that controlled link.
        return os.path.realpath(lexical)

    def _validate_entry_resources(self, entry: dict, base_dir: str,
                                  table_dir: str, label: str,
                                  arena_path: Optional[str] = None,
                                  arena_resource: Optional[str] = None) -> None:
        if not isinstance(entry, dict):
            raise ValueError(f'invalid manifest entry for {label}')
        resource = entry.get('resource')
        entry_format = entry.get('format')
        if entry_format is not None and entry_format not in self.ARENA_ENTRY_FORMATS:
            raise ValueError(
                f'unsupported Arena manifest entry format for {label}: '
                f'{entry_format!r}')
        resolved = None
        composite_format = entry_format in {
            'char_column', 'variant_column', 'array_column',
            'flat_array_column', 'json_column',
        }
        if resource is not None:
            if not isinstance(resource, str) or not resource:
                raise ValueError(f'invalid resource for {label}')
            if (
                entry_format == 'raw_tensor_arena'
                and arena_path is not None
                and arena_resource is not None
                and os.path.basename(resource) == os.path.basename(arena_resource)
            ):
                # Tensor resources are relative to their logical namespace;
                # canonicalize them to the table's one declared Arena.
                resolved = arena_path
            else:
                resolved = self._resolve_manifest_resource(
                    table_dir, base_dir, resource)
            # raw_column.resource is the standalone-layout name. In an arena
            # generation its child tensor entries carry the actual resource.
            if (
                not os.path.exists(resolved)
                and entry.get('format') != 'raw_column'
                and not composite_format
            ):
                raise FileNotFoundError(f'missing manifest resource for {label}: {resource}')
            if not os.path.exists(resolved) and not composite_format:
                resolved = None

        if entry_format == 'raw_tensor_arena':
            numel = int(entry.get('numel', -1))
            nbytes = int(entry.get('nbytes', -1))
            offset = int(entry.get('offset', 0))
            shape = entry.get('shape')
            if numel < 0 or nbytes < 0 or offset < 0:
                raise ValueError(f'negative tensor metadata for {label}')
            if isinstance(shape, list):
                shape_numel = 1
                for dim in shape:
                    dim = int(dim)
                    if dim < 0:
                        raise ValueError(f'negative tensor shape for {label}')
                    shape_numel *= dim
                if shape_numel != numel:
                    raise ValueError(
                        f'tensor shape/numel mismatch for {label}: {shape} vs {numel}')
            if resolved is None or not os.path.isfile(resolved):
                raise ValueError(f'tensor resource is not a file for {label}')
            if not entry.get('encoding'):
                item_sizes = {
                    'bool': 1, 'uint8': 1, 'int8': 1,
                    'uint16': 2, 'int16': 2, 'float16': 2,
                    'uint32': 4, 'int32': 4, 'float32': 4,
                    'uint64': 8, 'int64': 8, 'float64': 8,
                }
                storage_dtype = str(
                    entry.get('storage_dtype') or entry.get('dtype') or '')
                item_size = item_sizes.get(storage_dtype)
                if item_size is not None and nbytes != numel * item_size:
                    raise ValueError(
                        f'tensor dtype/numel/nbytes mismatch for {label}: '
                        f'{storage_dtype}*{numel}!={nbytes}')
            file_size = os.path.getsize(resolved)
            if offset + nbytes > file_size:
                raise ValueError(
                    f'tensor range exceeds resource for {label}: '
                    f'{offset}+{nbytes}>{file_size}')
            for key, value in entry.items():
                if key.endswith('_offset'):
                    value = int(value)
                    if value < 0 or value > file_size:
                        raise ValueError(f'{key} exceeds resource for {label}')

        # Composite resource names are virtual namespaces. They need not exist
        # on disk; nested arena descriptors are resolved relative to them.
        child_base = (
            resolved
            if resolved is not None and (composite_format or os.path.isdir(resolved))
            else base_dir
        )
        for key, value in entry.items():
            nested_base = child_base
            if key == 'sub_columns':
                nested_base = os.path.join(child_base, 'sub_columns')
            elif key in ('varchar_meta', 'varchar_meta_inline'):
                nested_base = os.path.join(child_base, 'varchar_string')
            if isinstance(value, dict):
                self._validate_entry_resources(
                    value, nested_base, table_dir, f'{label}.{key}',
                    arena_path=arena_path, arena_resource=arena_resource)
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    if isinstance(child, dict):
                        self._validate_entry_resources(
                            child, nested_base, table_dir,
                            f'{label}.{key}[{index}]', arena_path=arena_path,
                            arena_resource=arena_resource)

    def _collect_arena_ranges(self, entry: dict, label: str, output: list) -> None:
        """Collect physical ranges from one recursive manifest entry."""
        if not isinstance(entry, dict):
            return
        entry_format = entry.get('format')
        if entry_format is not None and entry_format not in self.ARENA_ENTRY_FORMATS:
            raise ValueError(
                f'unsupported Arena manifest entry format for {label}: '
                f'{entry_format!r}')
        if entry_format == 'raw_tensor_arena':
            output.append((
                int(entry.get('offset', 0)),
                int(entry.get('nbytes', -1)),
                label,
            ))
            return
        for key, value in entry.items():
            if isinstance(value, dict):
                self._collect_arena_ranges(value, f'{label}.{key}', output)
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    if isinstance(child, dict):
                        self._collect_arena_ranges(
                            child, f'{label}.{key}[{index}]', output)

    def _validate_complete_arena_index(self, metadata: dict) -> None:
        """Validate the manifest's complete one-Arena physical index."""
        arena = metadata['tensor_arena']
        ranges = []
        for json_name, json_meta in metadata['json_columns'].items():
            if not isinstance(json_meta, dict):
                raise ValueError(f'invalid JSON column metadata: {json_name}')
            path_entries = json_meta.get('path_entries')
            if not isinstance(path_entries, dict):
                raise ValueError(f'missing path_entries for JSON column {json_name}')
            for path, entry in path_entries.items():
                self._collect_arena_ranges(
                    entry, f'json_columns.{json_name}.{path}', ranges)
        if not isinstance(metadata['column_files'], dict):
            raise ValueError('manifest column_files must be an object')
        for name, entry in metadata['column_files'].items():
            self._collect_arena_ranges(
                entry, f'column_files.{name}', ranges)

        declared_count = int(arena.get('resource_count', -1))
        if declared_count != len(ranges):
            raise ValueError(
                f'Arena resource_count mismatch: {declared_count} != '
                f'{len(ranges)}')

        alignment = int(arena.get('alignment', 0))
        if alignment <= 0:
            raise ValueError('Arena alignment must be positive')
        for offset, nbytes, label in ranges:
            if nbytes < 0:
                raise ValueError(f'negative Arena range size for {label}')
            if offset % alignment != 0:
                raise ValueError(
                    f'unaligned Arena range for {label}: {offset} mod '
                    f'{alignment}')

        nonempty = sorted(
            (offset, offset + nbytes, label)
            for offset, nbytes, label in ranges if nbytes > 0
        )
        previous_end = 0
        previous_label = None
        for offset, end, label in nonempty:
            if offset < previous_end:
                raise ValueError(
                    f'overlapping Arena ranges: {previous_label} and {label}')
            previous_end = end
            previous_label = label

        indexed_end = max(
            (offset + nbytes for offset, nbytes, _ in ranges), default=0)
        declared_bytes = int(arena.get('nbytes', -1))
        if indexed_end != declared_bytes:
            raise ValueError(
                f'Arena indexed size mismatch: {indexed_end} != '
                f'{declared_bytes}')

    def _validate_manifest(self, metadata: dict, table_dir: Optional[str] = None,
                           validate_all_resources: bool = True):
        if not isinstance(metadata, dict):
            raise ValueError('manifest must be a JSON object')
        format_version = metadata.get('format_version')
        if format_version != self.MANIFEST_FORMAT:
            raise ValueError(
                f"Unsupported manifest format: {format_version}. Please re-init database with current storage format."
            )
        schema_version = metadata.get('manifest_schema_version')
        if schema_version != self.MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f'unsupported manifest schema version: {schema_version!r}')
        generation_id = metadata.get('generation_id')
        if not isinstance(generation_id, str) or not generation_id:
            raise ValueError('manifest generation_id is required for schema v3')
        required = ('table_name', 'length', 'column_names', 'column_types',
                    'json_columns', 'column_files')
        missing = [key for key in required if key not in metadata]
        if missing:
            raise ValueError(f'manifest is missing required fields: {missing}')
        if int(metadata['length']) < 0:
            raise ValueError('manifest length must be non-negative')
        names = metadata['column_names']
        if not isinstance(names, list) or len(names) != len(set(names)):
            raise ValueError('manifest column_names must be a unique list')
        if not isinstance(metadata['column_types'], dict):
            raise ValueError('manifest column_types must be an object')

        if table_dir is None:
            return
        table_dir = os.path.realpath(table_dir)
        arena = metadata.get('tensor_arena')
        if not isinstance(arena, dict):
            raise ValueError('tensor_arena must be an object')
        if arena.get('format') != 'raw_tensor_arena_v2':
            raise ValueError('tensor_arena must use raw_tensor_arena_v2')
        arena_resource = arena.get('resource')
        if not isinstance(arena_resource, str) or not arena_resource:
            raise ValueError('tensor_arena is missing its resource')
        arena_path = self._resolve_manifest_resource(
            table_dir, table_dir, arena_resource)
        expected = int(arena.get('nbytes', -1))
        if expected < 0 or not os.path.isfile(arena_path):
            raise ValueError('invalid tensor arena metadata')
        if os.path.getsize(arena_path) != expected:
            raise ValueError('tensor arena size does not match its manifest')

        # This pass is metadata-only and remains cheap for selective loads. It
        # guarantees that no unselected legacy entry or corrupt range can hide
        # elsewhere in the same manifest.
        self._validate_complete_arena_index(metadata)

        for json_name, json_meta in metadata['json_columns'].items():
            if not isinstance(json_meta, dict):
                raise ValueError(f'invalid JSON column metadata: {json_name}')
            entries = json_meta.get('path_entries')
            if not isinstance(entries, dict):
                raise ValueError(f'missing path_entries for JSON column {json_name}')
            if not validate_all_resources:
                continue
            resources = set()
            json_dir = os.path.join(table_dir, json_name)
            for path, entry in entries.items():
                resource = entry.get('resource') if isinstance(entry, dict) else None
                if not isinstance(resource, str) or not resource:
                    raise ValueError(
                        f'missing resource for JSON path {json_name}.{path}')
                if resource in resources:
                    raise ValueError(
                        f'JSON paths share a resource in {json_name}: {resource}')
                resources.add(resource)
                self._validate_entry_resources(
                    entry, json_dir, table_dir, f'{json_name}.{path}',
                    arena_path=arena_path, arena_resource=arena_resource)
        if validate_all_resources:
            for name, entry in metadata['column_files'].items():
                self._validate_entry_resources(
                    entry, table_dir, table_dir, f'column_files.{name}',
                    arena_path=arena_path, arena_resource=arena_resource)

    def _validate_load_plan_resources(self, metadata: dict, table_dir: str,
                                      plan: List[ColumnLoadPlan]) -> None:
        table_dir = os.path.realpath(table_dir)
        arena = metadata.get('tensor_arena') or {}
        arena_resource = arena.get('resource') if isinstance(arena, dict) else None
        arena_path = None
        if isinstance(arena_resource, str) and arena_resource:
            arena_path = self._resolve_manifest_resource(
                table_dir, table_dir, arena_resource)
        for column_plan in plan:
            if column_plan.col_type != 'JSON':
                self._validate_entry_resources(
                    column_plan.preferred_entry or {}, table_dir, table_dir,
                    f'column_files.{column_plan.col_name}',
                    arena_path=arena_path, arena_resource=arena_resource)
                continue
            json_dir = os.path.join(table_dir, column_plan.col_name.upper())
            for path_plan in column_plan.json_path_plans or ():
                validation_entry = self._entry_for_load_plan_validation(
                    path_plan.preferred_entry,
                    load_string_data=path_plan.load_string_data,
                    load_array_elements=path_plan.load_array_elements,
                    variant_type_only=path_plan.variant_type_only,
                    load_value=path_plan.load_value,
                )
                self._validate_entry_resources(
                    validation_entry, json_dir, table_dir,
                    f'{column_plan.col_name}.{path_plan.path_str}',
                    arena_path=arena_path, arena_resource=arena_resource)

    @staticmethod
    def _entry_for_load_plan_validation(
        entry: dict,
        *,
        load_string_data: bool,
        load_array_elements: bool,
        variant_type_only: bool,
        load_value: bool,
    ) -> dict:
        """Return a shallow manifest view containing only ranges the plan reads."""
        view = dict(entry)
        fmt = view.get('format')
        if fmt == 'raw_column' and not load_value:
            view.pop('data', None)
        if fmt in {'array_column', 'flat_array_column'} and not load_array_elements:
            view.pop('elements', None)
        if fmt == 'char_column' and not load_string_data:
            column_meta = dict(view.get('column_meta') or {})
            column_meta.pop('varchar_meta', None)
            column_meta.pop('varchar_meta_inline', None)
            column_meta.pop('string_accessor', None)
            view['column_meta'] = column_meta
        if fmt == 'variant_column' and variant_type_only:
            column_meta = dict(view.get('column_meta') or {})
            column_meta.pop('sub_columns', None)
            mapping_raw = dict(column_meta.get('mapping_raw') or {})
            mapping_raw.pop('offsets', None)
            column_meta['mapping_raw'] = mapping_raw
            view['column_meta'] = column_meta
        return view

    def _entry_requires_string_data(self, entry: Optional[dict]) -> bool:
        if not isinstance(entry, dict):
            return False
        if entry.get('format') == 'char_column':
            column_meta = entry.get('column_meta') if isinstance(entry.get('column_meta'), dict) else {}
            return bool(column_meta.get('has_data', False)) and not bool(column_meta.get('has_encode', False))
        if entry.get('format') == 'variant_column':
            column_meta = entry.get('column_meta') if isinstance(entry.get('column_meta'), dict) else {}
            for sub_entry in (column_meta.get('sub_columns') or {}).values():
                if self._entry_requires_string_data(sub_entry):
                    return True
        if entry.get('format') == 'json_column':
            for sub_entry in (entry.get('path_entries') or {}).values():
                if self._entry_requires_string_data(sub_entry):
                    return True
        if entry.get('format') == 'array_column':
            return self._entry_requires_string_data(entry.get('elements'))
        if entry.get('format') == 'flat_array_column':
            return self._entry_requires_string_data(entry.get('elements'))
        return False

    def _entry_requires_literal_string_payload(
        self,
        entry: Optional[dict],
        *,
        subtype_kind: Optional[str] = None,
    ) -> bool:
        """Whether literal equality needs the variable-width string ranges.

        Enum strings can map a runtime literal to their persisted codes using
        either an inline dictionary or the lazy arena accessor. Non-enum
        strings currently compare against their TensorString payload, so their
        payload remains part of the exact physical requirement.
        """
        if not isinstance(entry, dict):
            return False
        fmt = entry.get('format')
        if fmt == 'char_column':
            meta = entry.get('column_meta') or {}
            if not bool(meta.get('has_data', False)):
                return False
            if not bool(meta.get('enum', False)):
                return True
            has_codes = bool(meta.get('has_encode', False))
            has_inline_dictionary = bool(meta.get('enum_values_inline'))
            has_accessor = isinstance(meta.get('string_accessor'), dict)
            if not has_accessor:
                varchar_meta = meta.get('varchar_meta_inline') or {}
                raw_resources = varchar_meta.get('raw_resources') or {}
                has_accessor = all(
                    isinstance(raw_resources.get(name), dict)
                    for name in ('char_arr', 'str_start', 'str_length')
                )
            return not (
                has_codes and (has_inline_dictionary or has_accessor)
            )
        if fmt == 'variant_column':
            meta = entry.get('column_meta') or {}
            for sub_entry in (meta.get('sub_columns') or {}).values():
                sub_format = sub_entry.get('format')
                physical_kind = {
                    'char_column': 'string',
                    'variant_column': 'variant',
                    'array_column': 'array',
                    'flat_array_column': 'array',
                    'json_column': 'json',
                }.get(sub_format)
                if (
                    subtype_kind is not None
                    and physical_kind != subtype_kind
                ):
                    continue
                if self._entry_requires_literal_string_payload(sub_entry):
                    return True
            return False
        if fmt == 'json_column':
            return any(
                self._entry_requires_literal_string_payload(sub_entry)
                for sub_entry in (entry.get('path_entries') or {}).values()
            )
        if fmt in {'array_column', 'flat_array_column'}:
            return self._entry_requires_literal_string_payload(
                entry.get('elements'), subtype_kind=subtype_kind
            )
        return False

    def _compile_table_load_plan(self,
                                 table_dir: str,
                                 metadata: dict,
                                 selected_columns: Optional[List[str]],
                                 json_paths: Optional[Dict[str, List[str]]],
                                 array_metadata_paths: Optional[Dict[str, List[str]]],
                                 variant_type_paths: Optional[Dict[str, List[str]]],
                                 array_element_kinds: Optional[Dict[str, Dict[str, str]]],
                                 string_literal_paths: Optional[Dict[str, List[str]]],
                                 validity_only_columns: Optional[List[str]],
                                 validity_only_paths: Optional[Dict[str, List[str]]],
                                 eager_string_columns: Optional[List[str]],
                                 eager_string_paths: Optional[Dict[str, List[str]]]) -> List[ColumnLoadPlan]:
        all_columns = metadata['column_names']
        if selected_columns is None:
            columns_to_load = all_columns
        else:
            selected_upper = {c.upper() for c in selected_columns}
            columns_to_load = [c for c in all_columns if c.upper() in selected_upper]

        eager_string_columns_upper = None if eager_string_columns is None else {c.upper() for c in eager_string_columns}
        validity_only_columns_upper = {
            c.upper() for c in (validity_only_columns or ())
        }
        plan: List[ColumnLoadPlan] = []

        for col_name in columns_to_load:
            col_name_upper = col_name.upper()
            col_type = metadata['column_types'].get(col_name_upper)

            if col_type == 'JSON':
                json_meta = (metadata.get('json_columns', {}) or {}).get(col_name_upper)
                if not isinstance(json_meta, dict):
                    raise ValueError(f"Missing JSON metadata for column: {col_name_upper}")
                paths_filter = json_paths.get(col_name_upper) if json_paths else None
                eager_paths = eager_string_paths.get(col_name_upper) if eager_string_paths else None
                array_meta_paths = array_metadata_paths.get(col_name_upper) if array_metadata_paths else None
                variant_types = variant_type_paths.get(col_name_upper) if variant_type_paths else None
                element_kinds = array_element_kinds.get(col_name_upper) if array_element_kinds else None
                literal_paths = string_literal_paths.get(col_name_upper) if string_literal_paths else None
                validity_paths = validity_only_paths.get(col_name_upper) if validity_only_paths else None
                path_plans = self._compile_json_path_plans(
                    table_dir=table_dir,
                    col_name=col_name_upper,
                    json_meta=json_meta,
                    paths_filter=paths_filter,
                    eager_string_paths=eager_paths,
                    array_metadata_paths=array_meta_paths,
                    variant_type_paths=variant_types,
                    array_element_kinds=element_kinds,
                    string_literal_paths=literal_paths,
                    validity_only_paths=validity_paths,
                )
                plan.append(ColumnLoadPlan(
                    col_name=col_name,
                    col_type='JSON',
                    load_string_data=True,
                    json_meta=json_meta,
                    json_path_plans=path_plans,
                ))
                continue

            preferred_entry = (metadata.get('column_files', {}) or {}).get(col_name_upper)
            if not isinstance(preferred_entry, dict):
                raise ValueError(f"Missing column entry in manifest for: {col_name_upper}")
            resource = preferred_entry.get('resource')
            if not isinstance(resource, str) or not resource:
                raise ValueError(f"Missing column resource in manifest for: {col_name_upper}")
            col_file = os.path.join(table_dir, resource)
            load_string_data = (
                True if eager_string_columns_upper is None
                else col_name_upper in eager_string_columns_upper or self._entry_requires_string_data(preferred_entry)
            )
            plan.append(ColumnLoadPlan(
                col_name=col_name,
                col_type=str(col_type),
                load_string_data=load_string_data,
                file_path=col_file,
                preferred_entry=preferred_entry,
                load_value=col_name_upper not in validity_only_columns_upper,
            ))

        return plan

    def _compile_json_path_plans(self,
                                 table_dir: str,
                                 col_name: str,
                                 json_meta: dict,
                                 paths_filter: Optional[List[str]],
                                 eager_string_paths: Optional[List[str]],
                                 array_metadata_paths: Optional[List[str]],
                                 variant_type_paths: Optional[List[str]],
                                 array_element_kinds: Optional[Dict[str, str]],
                                 string_literal_paths: Optional[List[str]] = None,
                                 validity_only_paths: Optional[List[str]] = None) -> List[JsonPathLoadPlan]:
        path_entries = json_meta.get('path_entries', {}) or {}
        if not isinstance(path_entries, dict) or not path_entries:
            raise ValueError(f"Missing json path_entries in manifest for column: {col_name}")

        all_paths = list(path_entries.keys())
        if paths_filter is None:
            paths_to_load = all_paths
        else:
            paths_to_load = []
            for requested in paths_filter:
                resolved = self._resolve_requested_path(all_paths, requested)
                if resolved is not None and resolved not in paths_to_load:
                    paths_to_load.append(resolved)

        def resolved_set(values):
            output = set()
            for requested in values or ():
                resolved = self._resolve_requested_path(all_paths, requested)
                if resolved is not None:
                    output.add(resolved)
            return output

        eager_string_paths_resolved = (
            None if eager_string_paths is None else resolved_set(eager_string_paths))
        array_metadata_paths_resolved = resolved_set(array_metadata_paths)
        variant_type_paths_resolved = resolved_set(variant_type_paths)
        string_literal_paths_resolved = resolved_set(string_literal_paths)
        validity_only_paths_resolved = resolved_set(validity_only_paths)
        array_element_kinds_resolved = {}
        for requested, kind in (array_element_kinds or {}).items():
            resolved = self._resolve_requested_path(all_paths, requested)
            if resolved is not None:
                array_element_kinds_resolved[resolved] = kind
        path_plans: List[JsonPathLoadPlan] = []
        for path_str in paths_to_load:
            preferred_entry = path_entries.get(path_str)
            if not isinstance(preferred_entry, dict):
                raise ValueError(f"Missing path entry in manifest for {col_name}.{path_str}")
            resource = preferred_entry.get('resource')
            if not isinstance(resource, str) or not resource:
                raise ValueError(f"Missing resource in manifest for {col_name}.{path_str}")
            file_path = os.path.join(table_dir, col_name, resource)
            load_string_data = (
                True if eager_string_paths_resolved is None
                else (
                    path_str in eager_string_paths_resolved
                    or self._entry_requires_string_data(preferred_entry)
                    or (
                        path_str in string_literal_paths_resolved
                        and self._entry_requires_literal_string_payload(
                            preferred_entry,
                            subtype_kind=array_element_kinds_resolved.get(path_str),
                        )
                    )
                )
            )
            path_plans.append(JsonPathLoadPlan(
                path_str=path_str,
                file_path=file_path,
                preferred_entry=preferred_entry,
                load_string_data=load_string_data,
                load_array_elements=path_str not in array_metadata_paths_resolved,
                variant_type_only=path_str in variant_type_paths_resolved,
                array_element_kind=array_element_kinds_resolved.get(path_str),
                load_value=path_str not in validity_only_paths_resolved,
            ))

        packed_batch_bytes = 0
        for path_plan in path_plans:
            entry = path_plan.preferred_entry
            column_meta = (
                entry.get('column_meta') if isinstance(entry, dict) else None
            )
            packed_resources = []
            if entry.get('format') == 'char_column' and isinstance(column_meta, dict):
                packed_resources.append(column_meta.get('encode_raw'))
            elif entry.get('format') == 'raw_column' and path_plan.load_value:
                packed_resources.append(entry.get('data'))
            elif (
                entry.get('format') in {'array_column', 'flat_array_column'}
                and not path_plan.load_array_elements
            ):
                if entry.get('format') == 'array_column':
                    packed_resources.append(entry.get('row_offsets'))
                else:
                    layers = entry.get('layers') or ()
                    if layers and isinstance(layers[0], dict):
                        packed_resources.append(layers[0].get('row_offsets'))
            elif (
                entry.get('format') == 'variant_column'
                and isinstance(column_meta, dict)
            ):
                mapping_raw = column_meta.get('mapping_raw')
                if isinstance(mapping_raw, dict):
                    if bool(column_meta.get('has_which', True)):
                        packed_resources.append(mapping_raw.get('which'))
                    if not path_plan.variant_type_only:
                        packed_resources.append(mapping_raw.get('offsets'))
            for packed_meta in packed_resources:
                if not isinstance(packed_meta, dict):
                    continue
                if packed_meta.get('encoding') not in {
                    'unsigned_bitpack_v1',
                    'block_delta_unsigned',
                    'frame_bitpack_int64_v1',
                    'delta_frame_bitpack_int64_v1',
                    'delta_prefix_sum',
                }:
                    continue
                packed_batch_bytes += int(packed_meta.get('nbytes', 0))
        allow_compat_packed_transport = bool(
            packed_batch_bytes
            >= int(getattr(config, 'gds_compat_packed_batch_threshold', 0))
        )
        add_counter('compat_packed_batch_bytes_planned', packed_batch_bytes)
        if allow_compat_packed_transport:
            add_counter('compat_packed_batches_selected', 1)
            for path_plan in path_plans:
                path_plan.allow_compat_packed_transport = True
        return path_plans

    def _load_json_column_from_plan(self, col_name: str, json_meta: dict,
                                    path_plans: List[JsonPathLoadPlan],
                                    device: str) -> JsonColumn:
        path_columns = {}

        try:
            max_workers = max(
                1, int(getattr(config, 'columnar_num_workers', 1) or 1)
            )
        except Exception:
            max_workers = 1
        parallel = max_workers > 1

        def _load_path(path_plan: JsonPathLoadPlan):
            sub_col = self._load_column(
                path_plan.file_path,
                device,
                load_string_data=path_plan.load_string_data,
                load_array_elements=path_plan.load_array_elements,
                variant_type_only=path_plan.variant_type_only,
                array_element_kind=path_plan.array_element_kind,
                allow_compat_packed_transport=(
                    path_plan.allow_compat_packed_transport
                ),
                load_value=path_plan.load_value,
                preferred_entry=path_plan.preferred_entry,
            )
            return path_plan.path_str, sub_col

        if (not parallel) or len(path_plans) <= 1 or max_workers <= 1:
            for path_plan in path_plans:
                p, sub = _load_path(path_plan)
                path_columns[p] = sub
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                for p, sub in ex.map(_load_path, path_plans):
                    path_columns[p] = sub

        return JsonColumn(
            path_columns,
            device=device,
            use_fst=json_meta.get('use_fst', True)
        )

    def _load_column(self, file_path: str, device: str, load_string_data: bool = True,
                     load_array_elements: bool = True,
                     variant_type_only: bool = False,
                     array_element_kind: Optional[str] = None,
                     variant_subtype_kind: Optional[str] = None,
                     allow_compat_packed_transport: bool = False,
                     load_value: bool = True,
                     preferred_entry: Optional[dict] = None) -> AbstractColumn:
        if not isinstance(preferred_entry, dict):
            raise ValueError(f"Missing file entry in manifest for: {file_path}")

        fmt = preferred_entry.get('format')
        if fmt == 'raw_column':
            from src.storage.io.raw_tensor import (
                load_packed_block_delta_tensor,
                load_packed_int64_frames,
                load_raw_tensor,
            )
            base_dir = os.path.dirname(file_path)
            data_meta = preferred_entry.get('data')
            if not isinstance(data_meta, dict):
                data_meta = {
                    'format': 'raw_tensor',
                    'resource': preferred_entry.get('resource'),
                    'dtype': preferred_entry.get('tensor_dtype', 'int64'),
                    'shape': preferred_entry.get('shape', []),
                }
            execution_config = config.packed_execution_config()
            direct_block_delta = (
                load_value
                and
                execution_config.block_delta_direct
                and data_meta.get('encoding') == 'block_delta_unsigned'
                and torch.device(device).type == 'cuda'
            )
            direct_frame_bitpack = (
                load_value
                and
                execution_config.frame_bitpack_direct
                and data_meta.get('encoding') in {
                    'frame_bitpack_int64_v1',
                    'delta_frame_bitpack_int64_v1',
                }
                and torch.device(device).type == 'cuda'
            )
            if not load_value:
                data = None
            elif direct_frame_bitpack:
                data = load_packed_int64_frames(
                    base_dir,
                    data_meta,
                    device=device,
                    allow_compat=allow_compat_packed_transport,
                )
            elif direct_block_delta:
                data = load_packed_block_delta_tensor(
                    base_dir,
                    data_meta,
                    device=device,
                    allow_compat=allow_compat_packed_transport,
                )
            else:
                data = load_raw_tensor(base_dir, data_meta, device=device)
            isnull = None
            isnull_meta = preferred_entry.get('isnull')
            if isinstance(isnull_meta, dict):
                isnull = load_raw_tensor(base_dir, isnull_meta, device=device).to(torch.bool)
            dtype = preferred_entry.get('dtype')
            raw_min_max = preferred_entry.get('raw_min_max')
            logical_length = int(data_meta.get('numel', 0))
            return Column(
                data=data,
                dtype=dtype,
                device=device,
                isnull=isnull,
                raw_min_max=raw_min_max,
                logical_length=logical_length if not load_value else None,
            )

        if fmt == 'array_column':
            return self._load_array_column(file_path, device, load_string_data=load_string_data,
                                           load_array_elements=load_array_elements,
                                           array_element_kind=array_element_kind,
                                           allow_compat_packed_transport=allow_compat_packed_transport,
                                           preferred_entry=preferred_entry)

        if fmt == 'flat_array_column':
            return self._load_flat_array_column(file_path, device, load_string_data=load_string_data,
                                                load_array_elements=load_array_elements,
                                                preferred_entry=preferred_entry)

        if fmt == 'json_column':
            return self._load_nested_json_column(file_path, device, load_string_data=load_string_data,
                                                 preferred_entry=preferred_entry)

        raise ValueError(f"Unsupported file format in manifest: {fmt} ({file_path})")

    def _load_array_column(self, file_path: str, device: str, load_string_data: bool = True,
                           load_array_elements: bool = True,
                           array_element_kind: Optional[str] = None,
                           allow_compat_packed_transport: bool = False,
                           preferred_entry: Optional[dict] = None) -> ArrayColumn:
        if not isinstance(preferred_entry, dict):
            raise ValueError(f"Missing ArrayColumn entry in manifest for: {file_path}")

        from src.storage.io.raw_tensor import (
            load_delta_prefix_lengths,
            load_raw_tensor,
        )

        array_dir = file_path
        row_offsets_meta = preferred_entry.get('row_offsets')
        if not isinstance(row_offsets_meta, dict):
            raise ValueError(f"Missing row_offsets metadata for ArrayColumn: {array_dir}")
        direct_lengths = bool(
            not load_array_elements
            and torch.device(device).type == 'cuda'
            and row_offsets_meta.get('encoding') == 'delta_prefix_sum'
            and config.packed_execution_config().array_length_direct
        )
        row_lengths = None
        row_offsets_loader = None
        if direct_lengths:
            row_lengths = load_delta_prefix_lengths(
                array_dir,
                row_offsets_meta,
                device=device,
                allow_compat=allow_compat_packed_transport,
            )

            def row_offsets_loader():
                loaded = load_raw_tensor(
                    array_dir, row_offsets_meta, device=device
                )
                return loaded.to(torch.int64)

            row_offsets = None
        else:
            row_offsets = load_raw_tensor(
                array_dir, row_offsets_meta, device=device
            )
            if row_offsets.dtype != torch.int64:
                row_offsets = row_offsets.to(torch.int64)

        isnull = None
        isnull_meta = preferred_entry.get('isnull')
        if isinstance(isnull_meta, dict):
            isnull = load_raw_tensor(array_dir, isnull_meta, device=device).to(torch.bool)

        elements_entry = preferred_entry.get('elements')
        if not isinstance(elements_entry, dict):
            raise ValueError(f"Missing elements metadata for ArrayColumn: {array_dir}")
        resource = elements_entry.get('resource')
        if not isinstance(resource, str) or not resource:
            raise ValueError(f"Missing elements resource for ArrayColumn: {array_dir}")
        if load_array_elements:
            elements = self._load_column(
                os.path.join(array_dir, resource),
                device,
                load_string_data=load_string_data,
                variant_subtype_kind=array_element_kind,
                preferred_entry=elements_entry,
            )
        else:
            elements = Column(
                data=torch.empty(0, dtype=torch.int64, device=device),
                dtype=elements_entry.get('dtype'),
                device=device,
            )

        result = ArrayColumn(
            row_offsets,
            elements,
            dtype=preferred_entry.get('dtype'),
            device=device,
            isnull=isnull,
            raw_min_max=preferred_entry.get('raw_min_max'),
            row_lengths=row_lengths,
            row_offsets_loader=row_offsets_loader,
            row_count=int(row_offsets_meta.get('numel', 0)) - 1,
        )
        result.elements_loaded = bool(load_array_elements)
        return result

    def _load_flat_array_column(self, file_path: str, device: str,
                                load_string_data: bool = True,
                                load_array_elements: bool = True,
                                preferred_entry: Optional[dict] = None) -> ArrayColumn:
        if not isinstance(preferred_entry, dict):
            raise ValueError(f"Missing flat ArrayColumn entry in manifest for: {file_path}")

        layers = preferred_entry.get('layers')
        if not isinstance(layers, list) or not layers:
            raise ValueError(f"Missing flat ArrayColumn layers for: {file_path}")

        from src.storage.io.raw_tensor import load_raw_tensor

        def load_layer(layer: dict):
            offsets_meta = layer.get('row_offsets')
            if not isinstance(offsets_meta, dict):
                raise ValueError(f"Missing row offsets in flat ArrayColumn: {file_path}")
            offsets = load_raw_tensor(file_path, offsets_meta, device=device).to(torch.int64)
            isnull = None
            if isinstance(layer.get('isnull'), dict):
                isnull = load_raw_tensor(file_path, layer['isnull'], device=device).to(torch.bool)
            return offsets, isnull

        if not load_array_elements:
            offsets, isnull = load_layer(layers[0])
            elements = Column(
                data=torch.empty(0, dtype=torch.int64, device=device),
                dtype=None,
                device=device,
            )
            result = ArrayColumn(
                offsets,
                elements,
                dtype=layers[0].get('dtype'),
                device=device,
                isnull=isnull,
                raw_min_max=layers[0].get('raw_min_max'),
            )
            result.elements_loaded = False
            return result

        elements_entry = preferred_entry.get('elements')
        if not isinstance(elements_entry, dict):
            raise ValueError(f"Missing flat ArrayColumn elements for: {file_path}")
        resource = elements_entry.get('resource')
        if not isinstance(resource, str) or not resource:
            raise ValueError(f"Missing flat ArrayColumn element resource for: {file_path}")
        elements = self._load_column(
            os.path.join(file_path, resource),
            device,
            load_string_data=load_string_data,
            preferred_entry=elements_entry,
        )

        for layer in reversed(layers):
            offsets, isnull = load_layer(layer)
            elements = ArrayColumn(
                offsets,
                elements,
                dtype=layer.get('dtype'),
                device=device,
                isnull=isnull,
                raw_min_max=layer.get('raw_min_max'),
            )
        return elements

    def _load_nested_json_column(self, file_path: str, device: str, load_string_data: bool = True,
                                 preferred_entry: Optional[dict] = None) -> JsonColumn:
        if not isinstance(preferred_entry, dict):
            raise ValueError(f"Missing JsonColumn entry in manifest for: {file_path}")

        path_entries = preferred_entry.get('path_entries')
        if not isinstance(path_entries, dict):
            raise ValueError(f"Missing path_entries for JsonColumn: {file_path}")

        path_columns = {}
        for path_str, entry in path_entries.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid nested JsonColumn path entry: {path_str}")
            resource = entry.get('resource')
            if not isinstance(resource, str) or not resource:
                raise ValueError(f"Missing resource for nested JsonColumn path: {path_str}")
            path_columns[path_str] = self._load_column(
                os.path.join(file_path, resource),
                device,
                load_string_data=load_string_data,
                preferred_entry=entry,
            )

        return JsonColumn(
            path_columns,
            dtype=preferred_entry.get('dtype'),
            device=device,
            raw_min_max=preferred_entry.get('raw_min_max'),
            use_fst=preferred_entry.get('use_fst', True),
        )

if __name__ == '__main__':
    print("ColumnarStorage module")
