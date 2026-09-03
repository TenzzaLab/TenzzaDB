"""Manifest-addressed column storage backed by one table-level arena."""

import os
import torch
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import (
    AbstractColumn,
    CharColumn,
    Column,
    LazyVarcharStringAccessor,
)
from src.storage.columns.json_column import JsonColumn
from src.storage.io.columnar_storage_core import ColumnarStorageCore
from src.storage.datatype import DataType
from src.storage.io.raw_tensor import torch_dtype_from_name
from src.storage.io.fallback import record_physical_fallback
from src.utils.init_profiler import add_counter, profile_span
import config

class ColumnarStorage(ColumnarStorageCore):
    """
    Canonical storage implementation for scalar and semi-structured columns.

    Persisted resources are arena ranges. GDS may transport those ranges but
    never determines their physical format.
    """

    _VARIANT_METADATA_PARALLEL_MIN_BYTES = 32 << 20

    def __init__(self, base_path: str):
        super().__init__(base_path)

    def _downcast_nonnegative_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, torch.Tensor) or not tensor.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            return tensor
        if tensor.numel() == 0:
            return tensor.to(torch.uint8)
        try:
            min_v = int(tensor.min().item())
            max_v = int(tensor.max().item())
        except Exception:
            return tensor
        if min_v < 0:
            return self._downcast_signed_tensor(tensor)
        if max_v <= torch.iinfo(torch.uint8).max:
            return tensor.to(torch.uint8)
        if max_v <= torch.iinfo(torch.int16).max:
            return tensor.to(torch.int16)
        if max_v <= torch.iinfo(torch.int32).max:
            return tensor.to(torch.int32)
        return tensor

    def _downcast_signed_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, torch.Tensor) or not tensor.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            return tensor
        if tensor.numel() == 0:
            return tensor.to(torch.int16)
        try:
            min_v = int(tensor.min().item())
            max_v = int(tensor.max().item())
        except Exception:
            return tensor
        if min_v >= torch.iinfo(torch.int16).min and max_v <= torch.iinfo(torch.int16).max:
            return tensor.to(torch.int16)
        if min_v >= torch.iinfo(torch.int32).min and max_v <= torch.iinfo(torch.int32).max:
            return tensor.to(torch.int32)
        return tensor

    @staticmethod
    def _ensure_persisted_string_encode(char_col: CharColumn) -> torch.Tensor:
        """Make every persisted string column query-ready without its payload.

        Selective cold loads intentionally omit varchar payloads. Grouping and
        distinct operations must therefore have row-aligned codes available in
        storage; otherwise the loader has to restore the full payload merely to
        recover those codes. Build a missing code vector during initialization,
        where the payload is already resident, and persist it with the column.
        """
        if isinstance(char_col.encode, torch.Tensor):
            return char_col.encode
        if char_col.data is None:
            raise RuntimeError(
                "Cannot persist a string column without either encode or payload"
            )
        if char_col.enum:
            raise RuntimeError(
                "Enum CharColumn is missing its row-aligned encode vector"
            )

        with profile_span(
            'arena_save_char:build_missing_encode',
            rows=int(char_col.get_length()),
        ):
            encode = char_col.get_data()
        if not isinstance(encode, torch.Tensor):
            raise RuntimeError("String encode construction did not return a tensor")
        char_col.encode = encode
        return encode

    def _is_identity_offsets(self, offsets: torch.Tensor) -> bool:
        if not isinstance(offsets, torch.Tensor):
            return False
        if offsets.numel() == 0:
            return True
        expected = torch.arange(offsets.numel(), device=offsets.device, dtype=offsets.dtype)
        return bool(torch.equal(offsets, expected))

    def _is_dense_offsets_with_nulls(self, offsets: torch.Tensor, isnull: Optional[torch.Tensor]) -> bool:
        if not isinstance(offsets, torch.Tensor) or not isinstance(isnull, torch.Tensor):
            return False
        if offsets.numel() != isnull.numel():
            return False
        if offsets.numel() == 0:
            return True
        valid = ~isnull
        if not bool(valid.any().item()):
            return True
        expected = torch.cumsum(valid.to(torch.int64), dim=0) - 1
        return bool(torch.equal(offsets[valid].to(torch.int64), expected[valid]))

    def _has_any_null(self, isnull: Optional[torch.Tensor]) -> bool:
        if isnull is None:
            return False
        if isnull.numel() == 0:
            return False
        return bool(isnull.any().item())

    def _save_column(self, column: AbstractColumn, file_path: str) -> dict:
        """Serialize one physical column into recursive manifest entries."""
        from src.storage.columns.variant_column import VariantColumn
        from src.storage.io.raw_tensor import raw_tensor_arena_active

        if not raw_tensor_arena_active():
            raise RuntimeError('column persistence requires an active table Arena')

        if isinstance(column, VariantColumn):
            # Persist every subtype. Restricting this path to string variants
            # loses array/numeric sub-columns in the base raw serializer.
            column_dir = f'{file_path}.variant'
            with profile_span('arena_save_column:variant', sub_columns=len(column.sub_columns)):
                variant_meta = self._save_variant_column(column, column_dir)
            return {
                'format': 'variant_column',
                'resource': os.path.basename(column_dir),
                'column_meta': variant_meta,
            }

        if isinstance(column, CharColumn):
            column_dir = f'{file_path}.char'
            with profile_span('arena_save_column:char', enum=bool(getattr(column, 'enum', False))):
                char_meta = self._save_char_column(column, column_dir)
            return {
                'format': 'char_column',
                'resource': os.path.basename(column_dir),
                'column_meta': char_meta,
            }
        if isinstance(column, JsonColumn):
            column_dir = f'{file_path}.json'
            with profile_span(
                'arena_save_column:json',
                paths=sum(1 for _ in column.iter_path_columns()),
            ):
                return self._save_nested_json_column(column, column_dir)
        else:
            return super()._save_column(column, file_path)

    def _save_nested_json_column(self, json_col: JsonColumn, column_dir: str) -> dict:
        """Persist a nested object column as recursive manifest entries."""
        path_entries = {}
        for path, child in json_col.iter_path_columns():
            resource = self._path_resource_name(path)
            path_entries[path] = self._save_column(
                child,
                os.path.join(column_dir, resource),
            )
        return {
            'format': 'json_column',
            'resource': os.path.basename(column_dir),
            'path_entries': path_entries,
            'use_fst': bool(json_col.use_fst),
            'dtype': json_col.dtype,
            'raw_min_max': json_col.raw_min_max,
        }

    def _save_char_column(self, char_col: CharColumn, column_dir: str):
        """Persist string payload, offsets, lengths, and codes as arena ranges."""
        from src.storage.columns.tensor_string import save_varchar_string
        from src.storage.io.raw_tensor import raw_tensor_arena_active

        # Persist row-aligned codes before serializing the payload. This keeps
        # high-cardinality paths (for example DID) lazy-loadable for GROUP BY
        # and COUNT DISTINCT at every scale.
        self._ensure_persisted_string_encode(char_col)
        packed_arena = raw_tensor_arena_active()

        # 1. 保存 VarChar_String (GDS优化)
        varchar_meta = None
        if char_col.data is not None:
            varchar_dir = os.path.join(column_dir, 'varchar_string')
            with profile_span('arena_save_char:varchar_string', enum=bool(getattr(char_col, 'enum', False))):
                varchar_meta = save_varchar_string(char_col.data, varchar_dir)

        # 2. 保存 encode
        encode_raw = None
        encode_storage_dtype = None
        if char_col.encode is not None:
            encode_raw_path = os.path.join(column_dir, 'encode.bin')
            from src.storage.io.raw_tensor import write_raw_tensor
            encode_to_save = self._downcast_nonnegative_tensor(char_col.encode)
            encode_storage_dtype = str(encode_to_save.dtype)
            with profile_span('arena_save_char:encode_raw', numel=int(encode_to_save.numel())):
                encode_raw = write_raw_tensor(
                    encode_to_save,
                    encode_raw_path,
                    role='encode',
                )

        # 3. 保存 enum 字典（查询/显示期均走统一字典，不依赖 pandas）
        enum_values_inline = None
        if getattr(config, 'enum_sidecar_enabled', False) and bool(getattr(char_col, 'enum', False)):
            inline_limit = int(getattr(config, 'enum_sidecar_inline_max_values', 65536) or 0)
            if packed_arena:
                packed_inline_limit = (
                    config.packed_storage_config().enum_inline_max_values
                )
                inline_limit = packed_inline_limit if inline_limit <= 0 else min(
                    inline_limit, packed_inline_limit
                )
            dictionary_count = int(getattr(getattr(char_col, 'data', None), 'str_num', 0) or 0)
            should_inline = inline_limit <= 0 or dictionary_count <= inline_limit
            enum_values = getattr(char_col, '_display_values', None)
            if should_inline and enum_values is not None:
                enum_values = [str(v) for v in enum_values]
            elif not should_inline:
                enum_values = None

            # 回退：如果已有字典缓存，按 code 顺序重建。
            if should_inline and enum_values is None:
                v2c = getattr(char_col, '_value_to_code', None)
                if isinstance(v2c, dict) and len(v2c) > 0:
                    try:
                        max_code = max(int(c) for c in v2c.values())
                        arr = [''] * (max_code + 1)
                        for val, code in v2c.items():
                            arr[int(code)] = str(val)
                        enum_values = arr
                    except Exception as exc:
                        record_physical_fallback('char.enum_dictionary_cache', exc)
                        enum_values = None

            # 最后回退：从 enum 字符串 payload 生成小字典。该路径只用于 init/save，
            # 加载和查询不再依赖 pandas。
            if should_inline and enum_values is None and char_col.data is not None:
                try:
                    enum_values = [str(v) for v in char_col.data.get_pd_string().values.tolist()]
                except Exception as exc:
                    record_physical_fallback('char.enum_dictionary_payload', exc)
                    enum_values = None

            if enum_values is not None:
                should_inline = inline_limit <= 0 or len(enum_values) <= inline_limit
                if should_inline:
                    # 内联小字典到 column_meta，避免低基数字段额外打开 enum_values.json。
                    enum_values_inline = enum_values

        # 4. 保存元数据
        col_meta = {
            'dtype': str(char_col.dtype),
            'enum': char_col.enum,
            'raw_min_max': char_col.raw_min_max,
            'device': char_col.device,
            'has_data': char_col.data is not None,
            'varchar_meta_inline': varchar_meta,
            'has_encode': char_col.encode is not None,
            'encode_raw': encode_raw,
            'encode_storage_dtype': encode_storage_dtype,
            'enum_values_inline': enum_values_inline,
            'format_version': 'char_column_arena_v1'
        }
        from src.storage.columns.tensor_string import save_debug_enabled
        if save_debug_enabled():
            print(f'[ARENA] Saved CharColumn to {column_dir}')
        return col_meta

    def _save_variant_column(self, var_col, column_dir: str):
        """Persist variant maps and every subtype as recursive arena entries."""
        sub_dir = os.path.join(column_dir, 'sub_columns')

        single_subtype_id = None
        if len(var_col.sub_columns) == 1:
            candidate_type_id = int(next(iter(var_col.sub_columns.keys())))
            if hasattr(var_col, 'uses_single_subtype_fastpath') and var_col.uses_single_subtype_fastpath():
                single_subtype_id = candidate_type_id
            else:
                which_tensor = var_col.data
                valid_mask = ~var_col.isnull if var_col.isnull is not None else (which_tensor >= 0)
                if not bool(valid_mask.any()) or bool(torch.all(which_tensor[valid_mask] == candidate_type_id)):
                    single_subtype_id = candidate_type_id

        from src.storage.io.raw_tensor import write_raw_tensor

        # 1) 保存 mapping tensors
        mapping_raw = {'which': None, 'offsets': None, 'isnull': None}
        mapping_encoding = {'offsets': 'raw', 'isnull': 'raw'}
        if single_subtype_id is None:
            which_raw_path = os.path.join(column_dir, 'which.bin')
            which_to_save = self._downcast_signed_tensor(var_col.data)
            with profile_span('arena_save_variant:which_raw', numel=int(which_to_save.numel())):
                mapping_raw['which'] = write_raw_tensor(
                    which_to_save,
                    which_raw_path,
                    role='variant_which',
                )

        offsets_to_save = var_col.offsets
        row_count = int(offsets_to_save.numel())
        has_isnull = self._has_any_null(var_col.isnull)
        if self._is_identity_offsets(offsets_to_save):
            offsets_storage_dtype = 'identity'
            mapping_encoding['offsets'] = 'identity'
        elif single_subtype_id is not None and has_isnull and self._is_dense_offsets_with_nulls(offsets_to_save, var_col.isnull):
            offsets_storage_dtype = 'dense_null'
            mapping_encoding['offsets'] = 'dense_null'
        else:
            offsets_to_save = self._downcast_nonnegative_tensor(offsets_to_save)
            offsets_storage_dtype = str(offsets_to_save.dtype)
            offsets_raw_path = os.path.join(column_dir, 'offsets.bin')
            with profile_span('arena_save_variant:offsets_raw', numel=int(offsets_to_save.numel())):
                mapping_raw['offsets'] = write_raw_tensor(
                    offsets_to_save,
                    offsets_raw_path,
                    role='variant_offsets',
                )

        if has_isnull:
            isnull_raw_path = os.path.join(column_dir, 'isnull.bin')
            with profile_span('arena_save_variant:isnull_raw', numel=int(var_col.isnull.numel())):
                mapping_raw['isnull'] = write_raw_tensor(var_col.isnull, isnull_raw_path, role='isnull')

        # 2) 保存 sub columns
        saved = {}
        for type_id, sub_col in var_col.sub_columns.items():
            type_id_str = str(int(type_id))
            subtype_path = os.path.join(sub_dir, type_id_str)
            with profile_span('arena_save_variant:sub_column', type_id=type_id_str,
                              kind=type(sub_col).__name__):
                saved[type_id_str] = self._save_column(sub_col, subtype_path)

        # 3) 元数据
        meta = {
            'format_version': 'variant_column_arena_v1',
            'device': var_col.device,
            'dtype': str(var_col.dtype),
            'row_count': row_count,
            'sub_columns': saved,
            'single_subtype_id': single_subtype_id,
            'has_which': single_subtype_id is None,
            'has_isnull': has_isnull,
            'offsets_storage_dtype': offsets_storage_dtype,
            'mapping_encoding': mapping_encoding,
            'mapping_raw': mapping_raw,
        }
        add_counter('arena_variant_sub_columns_saved', len(saved))
        from src.storage.columns.tensor_string import save_debug_enabled
        if save_debug_enabled():
            print(f'[ARENA] Saved VariantColumn to {column_dir} (sub_columns={len(saved)})')
        return meta

    def _load_column(self, file_path: str, device: str, load_string_data: bool = True,
                     load_array_elements: bool = True,
                     variant_type_only: bool = False,
                     array_element_kind: Optional[str] = None,
                     variant_subtype_kind: Optional[str] = None,
                     allow_compat_packed_transport: bool = False,
                     load_value: bool = True,
                     preferred_entry: Optional[dict] = None) -> AbstractColumn:
        """加载列（支持 GDS 优化）"""
        if not isinstance(preferred_entry, dict):
            raise ValueError(f"Missing file entry in manifest for: {file_path}")

        fmt = preferred_entry.get('format')
        if fmt in {'char_column', 'variant_column'}:
            column_dir = file_path
            inline_meta = preferred_entry.get('column_meta') if isinstance(preferred_entry.get('column_meta'), dict) else None
            if fmt == 'variant_column':
                return self._load_variant_column(
                    column_dir,
                    device,
                    load_string_data=load_string_data,
                    inline_meta=inline_meta,
                    type_only=variant_type_only,
                    subtype_kind=variant_subtype_kind,
                    allow_compat_packed_transport=(
                        allow_compat_packed_transport
                    ),
                )
            return self._load_char_column(
                column_dir,
                device,
                load_string_data=load_string_data,
                inline_meta=inline_meta,
                allow_compat_packed_transport=allow_compat_packed_transport,
            )

        return super()._load_column(
            file_path,
            device,
            load_string_data=load_string_data,
            load_array_elements=load_array_elements,
            variant_type_only=variant_type_only,
            array_element_kind=array_element_kind,
            variant_subtype_kind=variant_subtype_kind,
            allow_compat_packed_transport=allow_compat_packed_transport,
            load_value=load_value,
            preferred_entry=preferred_entry,
        )

    def _load_char_column(
        self,
        column_dir: str,
        device: str,
        load_string_data: bool = True,
        inline_meta: Optional[dict] = None,
        allow_compat_packed_transport: bool = False,
    ) -> CharColumn:
        """Load a string column from its manifest-addressed arena ranges."""
        from src.storage.columns.tensor_string import load_varchar_string
        from src.storage.datatype import DataType

        if not isinstance(inline_meta, dict):
            raise ValueError(f'Missing inline char metadata for {column_dir}')
        col_meta = inline_meta

        # 2. 加载 VarChar_String (GDS优化)
        data = None
        if col_meta['has_data'] and load_string_data:
            varchar_dir = os.path.join(column_dir, 'varchar_string')
            data = load_varchar_string(varchar_dir, device, metadata=col_meta.get('varchar_meta_inline'))

        # 3. 加载 encode
        encode = None
        packed_encode = None
        if col_meta['has_encode']:
            from src.storage.io.raw_tensor import (
                load_packed_unsigned_tensor,
                load_raw_tensor,
            )
            encode_raw = col_meta.get('encode_raw') if isinstance(col_meta, dict) else None
            if not isinstance(encode_raw, dict):
                raise FileNotFoundError(f'Missing raw encode resource for {column_dir}')
            direct_packed = (
                config.packed_execution_config().packed_unsigned_direct
                and encode_raw.get('encoding') == 'unsigned_bitpack_v1'
                and torch.device(device).type == 'cuda'
            )
            if direct_packed:
                packed_encode = load_packed_unsigned_tensor(
                    column_dir,
                    encode_raw,
                    device=device,
                    allow_compat=allow_compat_packed_transport,
                )
            else:
                encode = load_raw_tensor(column_dir, encode_raw, device=device)

        # 4. 加载 enum 字典和非 enum 字符串随机访问器。
        value_to_code = None
        display_values = None
        if getattr(config, 'enum_sidecar_enabled', False) and bool(col_meta.get('enum', False)):
            inline_values = col_meta.get('enum_values_inline', None) if isinstance(col_meta, dict) else None
            if isinstance(inline_values, list) and len(inline_values) > 0:
                try:
                    value_to_code = {str(v): i for i, v in enumerate(inline_values)}
                    display_values = inline_values
                except Exception as exc:
                    record_physical_fallback('char.enum_dictionary_inline', exc)
                    value_to_code = None
                    display_values = None

            # 无 sidecar 回退：当前协议要求 enum_values_inline 为唯一快速路径

        string_accessor = None
        accessor_meta = col_meta.get('string_accessor', None) if isinstance(col_meta, dict) else None
        if not isinstance(accessor_meta, dict) and bool(col_meta.get('has_data', False)):
            varchar_meta = col_meta.get('varchar_meta_inline') or {}
            raw_resources = varchar_meta.get('raw_resources') or {}
            starts_raw = raw_resources.get('str_start')
            lengths_raw = raw_resources.get('str_length')
            accessor_meta = {
                'kind': 'varchar_arena_v1',
                'dir': 'varchar_string',
                'values': 'char_arr.bin',
                'starts': 'str_start.bin',
                'lengths': 'str_length.bin',
                'starts_dtype': (
                    starts_raw.get('logical_dtype', starts_raw.get('dtype', 'int64'))
                    if isinstance(starts_raw, dict) else 'int64'
                ),
                'lengths_dtype': (
                    lengths_raw.get('logical_dtype', lengths_raw.get('dtype', 'int64'))
                    if isinstance(lengths_raw, dict) else 'int64'
                ),
                'count': int(varchar_meta.get('str_num', 0)),
                'values_raw': raw_resources.get('char_arr'),
                'starts_raw': starts_raw,
                'lengths_raw': lengths_raw,
            }
        if isinstance(accessor_meta, dict) and accessor_meta.get('kind') == 'varchar_arena_v1':
            accessor_dir = os.path.join(column_dir, accessor_meta.get('dir', 'varchar_string'))
            raw_parts = (
                accessor_meta.get('values_raw'),
                accessor_meta.get('starts_raw'),
                accessor_meta.get('lengths_raw'),
            )
            packed_resources = all(
                isinstance(part, dict) and part.get('format') == 'raw_tensor_arena'
                for part in raw_parts
            )
            if packed_resources:
                string_accessor = LazyVarcharStringAccessor(accessor_dir, accessor_meta)

        # 5. 重建 CharColumn
        dtype_value = col_meta['dtype']
        if isinstance(dtype_value, str):
            if dtype_value.isdigit():
                dtype = int(dtype_value)
            else:
                dtype_name = dtype_value.split('.')[-1] if '.' in dtype_value else dtype_value
                dtype = getattr(DataType, dtype_name, None)
        else:
            dtype = dtype_value

        col = CharColumn(
            dtype=dtype,
            data=data,
            device=device,
            enum=col_meta['enum'],
            raw_min_max=col_meta['raw_min_max'],
            encode=encode,
            display_values=display_values,
            string_accessor=string_accessor,
            packed_encode=packed_encode,
        )
        if value_to_code is not None:
            col._value_to_code = value_to_code
        return col

    @staticmethod
    def _entry_physical_kind(entry: dict) -> str:
        fmt = entry.get('format')
        if fmt == 'char_column':
            return 'string'
        if fmt == 'variant_column':
            return 'variant'
        if fmt in {'array_column', 'flat_array_column'}:
            return 'array'
        if fmt == 'json_column':
            return 'object'
        if fmt == 'raw_column':
            dtype = entry.get('dtype')
            if dtype == DataType.object:
                return 'object'
            if dtype == DataType.int:
                return 'int'
            if dtype == DataType.float:
                return 'float'
        return 'other'

    def _metadata_only_column(self, entry: dict, device: str):
        kind = self._entry_physical_kind(entry)
        if kind == 'string':
            meta = entry.get('column_meta') or {}
            return CharColumn(
                dtype=meta.get('dtype', DataType.string),
                data=None,
                device=device,
                enum=bool(meta.get('enum', False)),
            )
        if kind == 'array':
            empty = Column(
                torch.empty(0, dtype=torch.int64, device=device),
                dtype=None,
                device=device,
            )
            return ArrayColumn(
                torch.zeros(1, dtype=torch.int64, device=device),
                empty,
                dtype=entry.get('dtype', DataType.array),
                device=device,
            )
        if kind == 'object':
            return Column(
                torch.empty(0, dtype=torch.int8, device=device),
                dtype=DataType.object,
                device=device,
            )
        return Column(
            torch.empty(0, dtype=torch.int64, device=device),
            dtype=entry.get('dtype'),
            device=device,
        )

    def _load_variant_column(
        self,
        column_dir: str,
        device: str,
        load_string_data: bool = True,
        inline_meta: Optional[dict] = None,
        type_only: bool = False,
        subtype_kind: Optional[str] = None,
        allow_compat_packed_transport: bool = False,
    ):
        """加载 VariantColumn 的分离格式。"""
        from src.storage.columns.variant_column import VariantColumn

        if not isinstance(inline_meta, dict):
            raise ValueError(f'Missing inline variant metadata for {column_dir}')
        meta = inline_meta

        sub_cols = {}
        sub_dir = os.path.join(column_dir, 'sub_columns')
        for type_id_str, entry in (meta.get('sub_columns') or {}).items():
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid sub-column entry in variant meta: {type_id_str}")
            resource = entry.get('resource')
            if not isinstance(resource, str) or not resource:
                raise ValueError(f"Missing sub-column resource in variant meta: {type_id_str}")
            type_id = int(type_id_str)
            if type_only:
                sub_cols[type_id] = self._metadata_only_column(entry, device)
                continue
            if (
                subtype_kind is not None
                and self._entry_physical_kind(entry) != subtype_kind
            ):
                continue
            sub_path = os.path.join(sub_dir, resource)
            sub_cols[type_id] = self._load_column(
                sub_path,
                device,
                load_string_data=load_string_data,
                allow_compat_packed_transport=(
                    allow_compat_packed_transport
                ),
                preferred_entry=entry,
            )

        mapping_raw = meta.get('mapping_raw', {}) if isinstance(meta, dict) else {}
        mapping_encoding = meta.get('mapping_encoding', {}) if isinstance(meta, dict) else {}
        compact_cuda = bool(
            getattr(config, 'compact_query_variant_metadata',
                    getattr(config, 'compact_query_metadata', False))
            and isinstance(device, str)
            and 'cuda' in device
        )
        from src.storage.columns.compact_metadata import compact_signed_dtype, offset_dtype
        offsets_storage_dtype = meta.get('offsets_storage_dtype', 'int64')
        if compact_cuda and offsets_storage_dtype not in {
            'identity',
            'dense_null',
        }:
            offsets_dtype = torch_dtype_from_name(offsets_storage_dtype)
        elif compact_cuda:
            offsets_dtype = offset_dtype(int(meta.get('row_count', 0)))
        else:
            offsets_dtype = torch.int64
        subtype_ids = [
            int(type_id)
            for type_id in (meta.get('sub_columns') or {})
        ]
        which_dtype = compact_signed_dtype(
            min([-1] + subtype_ids), max([-1] + subtype_ids)) \
            if compact_cuda else torch.int64

        single_subtype_id = meta.get('single_subtype_id')
        if single_subtype_id is None and len(sub_cols) == 1:
            single_subtype_id = next(iter(sub_cols.keys()))

        has_which = bool(meta.get('has_which', single_subtype_id is None))
        has_isnull = bool(meta.get('has_isnull', False))
        isnull_raw = (
            mapping_raw.get('isnull')
            if has_isnull and isinstance(mapping_raw, dict)
            else None
        )
        which_raw = (
            mapping_raw.get('which')
            if has_which and isinstance(mapping_raw, dict)
            else None
        )
        if has_isnull and not isinstance(isnull_raw, dict):
            raise FileNotFoundError(f'Missing raw isnull resource for {column_dir}')
        if has_which and not isinstance(which_raw, dict):
            raise FileNotFoundError(f'Missing raw which resource for {column_dir}')

        from src.storage.io.raw_tensor import (
            load_packed_unsigned_tensor,
            load_raw_tensor,
        )

        def load_mapping_tensor(resource, target_dtype=None):
            direct_packed = (
                resource.get('encoding') == 'unsigned_bitpack_v1'
                and torch.device(device).type == 'cuda'
            )
            if direct_packed:
                try:
                    return load_packed_unsigned_tensor(
                        column_dir,
                        resource,
                        device=device,
                        allow_compat=allow_compat_packed_transport,
                        target_dtype=target_dtype,
                    ).decode()
                except Exception as exc:
                    from src.storage.io.fallback import (
                        record_physical_fallback,
                    )
                    record_physical_fallback(
                        'variant_mapping.unsigned_bitpack_direct', exc
                    )
            return load_raw_tensor(
                column_dir,
                resource,
                device=device,
                target_dtype=target_dtype,
            )

        def load_isnull():
            if not has_isnull:
                return None
            return load_raw_tensor(column_dir, isnull_raw, device=device)

        def load_which():
            if not has_which:
                return None
            return load_mapping_tensor(
                which_raw,
                target_dtype=(which_dtype if compact_cuda else None),
            )

        mapping_nbytes = sum(
            int(resource.get('nbytes', 0))
            for resource in (isnull_raw, which_raw)
            if isinstance(resource, dict)
        )
        parallel_mapping_load = bool(
            has_isnull
            and has_which
            and int(getattr(config, 'columnar_num_workers', 1) or 1) > 1
            and torch.device(device).type == 'cuda'
            and mapping_nbytes >= self._VARIANT_METADATA_PARALLEL_MIN_BYTES
        )
        if parallel_mapping_load:
            with profile_span(
                'arena_load_variant_mapping_parallel',
                nbytes=mapping_nbytes,
            ):
                with ThreadPoolExecutor(max_workers=2) as executor:
                    isnull_future = executor.submit(load_isnull)
                    which_future = executor.submit(load_which)
                    isnull = isnull_future.result()
                    which = which_future.result()
            add_counter('variant_mapping_parallel_loads', 1)
            add_counter('variant_mapping_parallel_bytes', mapping_nbytes)
        else:
            isnull = load_isnull()
            which = load_which()
        if isinstance(isnull, torch.Tensor) and isnull.dtype != torch.bool:
            isnull = isnull.to(torch.bool)

        def load_offsets():
            offsets = None
            offsets_encoding = mapping_encoding.get('offsets') if isinstance(mapping_encoding, dict) else None
            if offsets_encoding == 'identity':
                row_count = int(meta.get('row_count', 0))
                offsets = torch.arange(row_count, dtype=offsets_dtype, device=device)
            elif offsets_encoding == 'dense_null':
                row_count = int(meta.get('row_count', 0))
                if not isinstance(isnull, torch.Tensor):
                    raise ValueError(f'dense_null offsets require isnull tensor: {column_dir}')
                valid = ~isnull
                offsets = torch.cumsum(valid.to(offsets_dtype), dim=0) - 1
                offsets = torch.where(
                    valid, offsets,
                    torch.full((row_count,), -1, dtype=offsets_dtype, device=device))
            if offsets is None:
                offsets_raw = mapping_raw.get('offsets') if isinstance(mapping_raw, dict) else None
                if not isinstance(offsets_raw, dict):
                    raise FileNotFoundError(f'Missing raw offsets resource for {column_dir}')
                offsets = load_mapping_tensor(
                    offsets_raw,
                    target_dtype=(offsets_dtype if compact_cuda else None),
                )
            if offsets.dtype != offsets_dtype:
                offsets = offsets.to(offsets_dtype)
            return offsets

        offsets = None if type_only else load_offsets()

        if not has_which:
            which = None

        result = VariantColumn(
            sub_cols,
            which,
            offsets,
            dtype=None,
            device=device,
            isnull=isnull,
            offset_loader=load_offsets if type_only else None,
            row_count=int(meta.get('row_count', 0)),
        )
        if result.uses_single_subtype_fastpath():
            result._which_dtype = which_dtype
        return result

# 便捷函数：统一返回 manifest 协议实现（唯一路径）
def get_storage(base_path: str) -> ColumnarStorage:
    """
    返回唯一列式存储实现（manifest 协议）。

    说明：
    - 当前项目不再维护多实现自动回退分支。
    - Arena packed ranges 的传输由 config.transport_mode 决定。
    """
    return ColumnarStorage(base_path)

if __name__ == '__main__':
    storage = get_storage('storage/JSON_TEST')
    print(f"storage engine: {type(storage).__name__}")
