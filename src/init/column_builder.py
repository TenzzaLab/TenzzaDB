"""
Chunked Table Reader - Columnar Data Loading with JSON Support

This module provides functionality to read large data files in chunks and convert them
into optimized columnar storage format. It supports:
- Basic types: INTEGER, FLOAT, DATE, STRING
- Complex types: JSON with nested objects, arrays, and mixed types
- Memory-efficient chunked processing for large files

Architecture:
- SECTION 1: Constants and Type Mappings
- SECTION 2: Basic Column Creators (numeric, string)
- SECTION 3: JSON Parsing and Main Entry Point
- SECTION 4: JSON Array Column Creators
- SECTION 5: JSON Scalar Column Creators
- SECTION 6: File I/O and Chunk Processing
"""

from src.storage import Column, CharColumn, ObjectMarkerColumn, DataType, init_TCR_String, compute_str_encode, Table, VarChar_String
from src.storage.columns.json_column import JsonColumn
from src.storage.columns.variant_column import VariantColumn
from src.storage.columns.array_column import ArrayColumn
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from src.utils.init_profiler import add_counter, profile_span
from src.storage.io.fallback import record_exact_fallback

try:
    import orjson
except Exception:
    orjson = None


# ============================================================================
# Constants and Type Mappings
# ============================================================================

ENUM_THRESHOLD = 10  # Threshold for string enum optimization
STRING_NULL_DIRECT_MIN_DENSITY = float(os.getenv('TCR_JSON_STRING_NULL_DIRECT_MIN_DENSITY', '0.5'))
USE_NATIVE_STRING_BYTES = os.getenv('TCR_JSON_NATIVE_STRING_BYTES', '0') not in (
    '0', '', 'false', 'False', 'no', 'NO'
)
USE_NATIVE_STRING_ENCODE = os.getenv('TCR_JSON_NATIVE_STRING_ENCODE', '0') not in (
    '0', '', 'false', 'False', 'no', 'NO'
)
_native_full_init_requested = os.getenv('TCR_JSON_NATIVE_FULL_INIT', '0') not in (
    '0', '', 'false', 'False', 'no', 'NO'
)
GPU_STRING_BUILD_REQUESTED = os.getenv(
    'TCR_JSON_GPU_STRING_BUILD', '1' if _native_full_init_requested else '0'
) not in (
    '0', '', 'false', 'False', 'no', 'NO'
)
USE_GPU_STRING_BUILD = GPU_STRING_BUILD_REQUESTED and torch.cuda.is_available()
GPU_STRING_BUILD_STRICT = os.getenv('TCR_JSON_GPU_STRING_BUILD_STRICT', '1') not in (
    '0', '', 'false', 'False', 'no', 'NO'
)
LAZY_STRING_ENCODE_INIT = os.getenv('TCR_JSON_LAZY_STRING_ENCODE_INIT', '0') not in (
    '0', '', 'false', 'False', 'no', 'NO'
)
try:
    NATIVE_PARSE_THREADS = max(1, int(os.getenv(
        'TCR_JSON_NATIVE_PARSE_THREADS', str(min(8, os.cpu_count() or 1))
    ) or 1))
except (TypeError, ValueError):
    NATIVE_PARSE_THREADS = 1
MATERIALIZED_JSON_PATHS = {
    p.strip().upper()
    for p in os.getenv('TCR_JSON_MATERIALIZED_PATHS', '').split(',')
    if p.strip()
}

datatype_converter = {
    'INTEGER': DataType.int,
    'FLOAT': DataType.float,
    'DATE': DataType.date,
    'DOUBLE': DataType.float,
    'CHAR': DataType.character,
    'STRING': DataType.string,
}

dtype_converter = {
    'INTEGER': torch.int64,  # ✅ 修复：使用 int64 支持大整数（如微秒时间戳）
    'FLOAT': torch.float64,
    'DATE': torch.int32,
    'DOUBLE': torch.int64,
    'CHAR': torch.uint8,
    'STRING': None,
}


def create_numeric_column(values, data_type, device='cpu'):
    """
    Create a numeric Column from numpy array.

    智能类型选择：
    - 对于 INTEGER 类型，自动检测数据范围
    - 如果在 int32 范围内（-2^31 到 2^31-1），使用 int32（更快）
    - 如果超出范围（如微秒时间戳），使用 int64
    - 对于 FLOAT/DATE 等其他类型，使用预定义类型

    Args:
        values: numpy array of numeric values
        data_type: type name ('INTEGER', 'FLOAT', 'DATE')
        device: target device

    Returns:
        Column with numeric data and min/max metadata
    """
    # 智能类型推断（仅对 INTEGER 类型）
    if data_type == 'INTEGER' and len(values) > 0:
        # 检查数据范围
        min_val = np.min(values)
        max_val = np.max(values)

        # int32 范围：-2,147,483,648 到 2,147,483,647
        INT32_MIN = -2147483648
        INT32_MAX = 2147483647

        if min_val >= INT32_MIN and max_val <= INT32_MAX:
            # 数据在 int32 范围内，使用 int32 以获得更好性能
            actual_dtype = torch.int32
        else:
            # 数据超出 int32 范围（如微秒时间戳），必须使用 int64
            actual_dtype = torch.int64
    else:
        # 其他类型使用预定义映射
        actual_dtype = dtype_converter[data_type]

    data = torch.tensor(values, device=device, dtype=actual_dtype)
    raw_min_max = torch.aminmax(data)
    raw_min_max = [raw_min_max[0].item(), raw_min_max[1].item()]
    return Column(dtype=datatype_converter[data_type], data=data, device=device, raw_min_max=raw_min_max)


def create_string_column(values, device='cpu', force_eager_encode=False):
    """
    Create a CharColumn with automatic enum optimization.

    Uses dictionary encoding and chooses between enum (for high cardinality)
    or full string storage based on ENUM_THRESHOLD.

    Args:
        values: array-like of string values
        device: target device

    Returns:
        CharColumn with optimal storage strategy
    """
    with profile_span('create_string_column:pandas_series', rows=len(values)):
        column = pd.Series(values)
    if LAZY_STRING_ENCODE_INIT and not force_eager_encode:
        with profile_span('create_string_column:init_tcr_full', rows=len(values)):
            tcr_string = init_TCR_String(column, device)
        return CharColumn(dtype=DataType.string, data=tcr_string, device=device,
                          enum=False, raw_min_max=None, encode=None)
    gpu_col = _try_create_string_column_gpu(column, device=device)
    if gpu_col is not None:
        return gpu_col

    with profile_span('create_string_column:encode', rows=len(values)):
        codes, categories = compute_str_encode(column)
    unique_value_num = categories.shape[0]
    add_counter('string_values', len(values))
    add_counter('string_unique_values', int(unique_value_num))
    with profile_span('create_string_column:codes_tensor', rows=len(values), unique_values=int(unique_value_num)):
        encode = torch.tensor(codes, device=device, dtype=torch.int32)

    if unique_value_num * ENUM_THRESHOLD < column.shape[0]:
        # High cardinality: use enum mode (store dictionary only)
        with profile_span('create_string_column:init_tcr_enum', rows=int(unique_value_num)):
            tcr_string = init_TCR_String(categories, device)
        if not isinstance(categories, pd.Series):
            categories = pd.Series(categories)
        display_values = [str(v) for v in categories.values.tolist()]
        res_column = CharColumn(dtype=DataType.enum, data=tcr_string, device=device,
                                enum=True, raw_min_max=[0, unique_value_num - 1], buffer=None,
                                raw_index=None, encode=encode, display_values=display_values)
        res_column._value_to_code = {v: i for i, v in enumerate(display_values)}
    else:
        # Low cardinality: store full strings
        with profile_span('create_string_column:init_tcr_full', rows=len(values)):
            tcr_string = init_TCR_String(column, device)
        res_column = CharColumn(dtype=DataType.string, data=tcr_string, device=device,
                                enum=False, raw_min_max=[0, unique_value_num - 1], encode=encode)
    return res_column


def _try_create_string_column_gpu(column, device='cpu'):
    if not USE_GPU_STRING_BUILD or not torch.cuda.is_available():
        return None
    try:
        from src.storage.columns.gpu_string_builder import char_column_from_cudf_series
        build_device = os.getenv('TCR_JSON_GPU_STRING_BUILD_DEVICE', 'cuda:0')
        with profile_span('create_string_column:gpu_builder', rows=len(column), build_device=build_device,
                          target_device=str(device)):
            col = char_column_from_cudf_series(column, device=build_device, enum_threshold=ENUM_THRESHOLD)
            if str(device) != str(build_device):
                with profile_span('create_string_column:gpu_builder_to_target', rows=len(column),
                                  build_device=build_device, target_device=str(device)):
                    col = col.to_device(device)
            return col
    except Exception as exc:
        record_exact_fallback(
            'init.gpu_string_builder',
            exc,
            strict=GPU_STRING_BUILD_STRICT,
            category='init_builder',
        )
        if os.getenv('TCR_JSON_GPU_STRING_BUILD_DEBUG', '0') not in ('0', '', 'false', 'False', 'no', 'NO'):
            print(f"[JSON INIT] GPU string builder fallback: {exc}")
        return None


def _try_create_string_column_gpu_from_native(meta, row_count, device='cpu'):
    if not USE_GPU_STRING_BUILD or not torch.cuda.is_available():
        return None
    try:
        from src.storage.columns.gpu_string_builder import char_column_from_native_buffers
        build_device = os.getenv('TCR_JSON_GPU_STRING_BUILD_DEVICE', 'cuda:0')
        with profile_span('create_string_column:gpu_native_builder', rows=row_count,
                          build_device=build_device, target_device=str(device)):
            col = char_column_from_native_buffers(
                meta, row_count, device=build_device, enum_threshold=ENUM_THRESHOLD)
            if str(device) != str(col.device):
                with profile_span('create_string_column:gpu_builder_to_target', rows=row_count,
                                  build_device=str(col.device), target_device=str(device)):
                    col = col.to_device(device)
            return col
    except Exception as exc:
        record_exact_fallback(
            'init.gpu_native_string_builder',
            exc,
            strict=GPU_STRING_BUILD_STRICT,
            category='init_builder',
        )
        if os.getenv('TCR_JSON_GPU_STRING_BUILD_DEBUG', '0') not in ('0', '', 'false', 'False', 'no', 'NO'):
            print(f"[JSON INIT] native GPU string builder fallback: {exc}")
        return None


def create_nullable_string_column_dense(scalar_items, row_count, device='cpu', force_eager_encode=False):
    values = np.empty(row_count, dtype=object)
    values[:] = ''
    isnull_np = np.ones(row_count, dtype=np.bool_)
    for row_idx, value in scalar_items:
        values[row_idx] = value
        isnull_np[row_idx] = False
    col = create_string_column(values, device=device, force_eager_encode=force_eager_encode)
    col.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
    return col


def create_nullable_string_column_from_buffers(row_ids, values, row_count, device='cpu', force_eager_encode=False):
    dense = np.empty(row_count, dtype=object)
    dense[:] = ''
    isnull_np = np.ones(row_count, dtype=np.bool_)
    row_ids_np = np.asarray(row_ids, dtype=np.int64)
    dense[row_ids_np] = np.asarray(values, dtype=object)
    isnull_np[row_ids_np] = False
    col = create_string_column(dense, device=device, force_eager_encode=force_eager_encode)
    col.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
    return col


def _build_varchar_from_native_bytes(meta, row_count, device='cpu'):
    rows = np.asarray(meta.get('string_rows', []), dtype=np.int64)
    starts_sparse = np.asarray(meta.get('string_starts', []), dtype=np.int64)
    lengths_sparse = np.asarray(meta.get('string_lengths', []), dtype=np.int32)
    bytes_np = np.asarray(meta.get('string_bytes', []), dtype=np.uint8)

    dense_starts = np.zeros(row_count, dtype=np.int64)
    dense_lengths = np.zeros(row_count, dtype=np.int32)
    if len(rows):
        dense_starts[rows] = starts_sparse
        dense_lengths[rows] = lengths_sparse

    with profile_span('create_string_column:native_tcr_tensors',
                      rows=row_count, bytes=int(bytes_np.size)):
        char_arr = torch.tensor(bytes_np, dtype=torch.uint8, device=device)
        str_start = torch.tensor(dense_starts, dtype=torch.int64, device=device)
        str_len = torch.tensor(dense_lengths, dtype=torch.int32, device=device)
        max_length = int(dense_lengths.max()) if row_count else 0
        if max_length < 256:
            str_len = str_len.to(torch.uint8)
        elif max_length < 32768:
            str_len = str_len.to(torch.int16)
    return VarChar_String(str_len, str_start, char_arr, device=device, str_num=row_count)


def create_string_column_from_native_buffer(meta, row_count, device='cpu', force_eager_encode=False):
    rows = np.asarray(meta.get('string_rows', []), dtype=np.int64)
    values = meta.get('string_values', [])
    null_rows = np.asarray(meta.get('null_rows', []), dtype=np.int64)
    has_missing = (len(rows) + len(null_rows)) < row_count
    has_null = has_missing or len(null_rows) > 0

    if LAZY_STRING_ENCODE_INIT and not force_eager_encode:
        tcr_string = _build_varchar_from_native_bytes(meta, row_count, device=device)
        res_column = CharColumn(dtype=DataType.string, data=tcr_string, device=device,
                                enum=False, raw_min_max=None, encode=None)
        if has_null:
            isnull_np = np.ones(row_count, dtype=np.bool_)
            if len(rows):
                isnull_np[rows] = False
            res_column.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
        return res_column

    if len(values) == row_count and not has_null:
        with profile_span('create_string_column:native_pandas_series', rows=row_count):
            column = pd.Series(values)
        isnull_np = None
    else:
        with profile_span('create_string_column:native_dense_series',
                          rows=row_count, entries=len(values)):
            dense = np.empty(row_count, dtype=object)
            dense[:] = ''
            if len(rows):
                dense[rows] = np.asarray(values, dtype=object)
            column = pd.Series(dense)
            isnull_np = np.ones(row_count, dtype=np.bool_)
            if len(rows):
                isnull_np[rows] = False

    gpu_col = _try_create_string_column_gpu(column, device=device)
    if gpu_col is not None:
        if isnull_np is not None:
            gpu_col.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
        return gpu_col

    with profile_span('create_string_column:encode', rows=row_count):
        codes, categories = compute_str_encode(column)
    unique_value_num = categories.shape[0]
    add_counter('string_values', row_count)
    add_counter('string_unique_values', int(unique_value_num))
    with profile_span('create_string_column:codes_tensor',
                      rows=row_count, unique_values=int(unique_value_num)):
        encode = torch.tensor(codes, device=device, dtype=torch.int32)

    if unique_value_num * ENUM_THRESHOLD < row_count:
        with profile_span('create_string_column:init_tcr_enum', rows=int(unique_value_num)):
            tcr_string = init_TCR_String(categories, device)
        if not isinstance(categories, pd.Series):
            categories = pd.Series(categories)
        display_values = [str(v) for v in categories.values.tolist()]
        res_column = CharColumn(dtype=DataType.enum, data=tcr_string, device=device,
                                enum=True, raw_min_max=[0, unique_value_num - 1], buffer=None,
                                raw_index=None, encode=encode, display_values=display_values)
        res_column._value_to_code = {v: i for i, v in enumerate(display_values)}
    else:
        tcr_string = _build_varchar_from_native_bytes(meta, row_count, device=device)
        res_column = CharColumn(dtype=DataType.string, data=tcr_string, device=device,
                                enum=False, raw_min_max=[0, unique_value_num - 1], encode=encode)

    if isnull_np is not None:
        res_column.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
    return res_column


def create_string_column_from_native_encoded(meta, row_count, device='cpu'):
    rows = np.asarray(meta.get('string_rows', []), dtype=np.int64)
    codes_sparse = np.asarray(meta.get('string_codes', []), dtype=np.int32)
    categories = [str(v) for v in meta.get('string_categories', [])]
    null_rows = np.asarray(meta.get('null_rows', []), dtype=np.int64)
    has_missing = (len(rows) + len(null_rows)) < row_count
    has_null = has_missing or len(null_rows) > 0

    if has_null:
        dense_codes = np.zeros(row_count, dtype=np.int32)
        if len(rows):
            dense_codes[rows] = codes_sparse
        encode_np = dense_codes
        isnull_np = np.ones(row_count, dtype=np.bool_)
        if len(rows):
            isnull_np[rows] = False
    else:
        encode_np = codes_sparse
        isnull_np = None

    unique_value_num = len(categories)
    add_counter('string_values', row_count)
    add_counter('string_unique_values', int(unique_value_num))
    with profile_span('create_string_column:native_codes_tensor',
                      rows=row_count, unique_values=int(unique_value_num)):
        encode = torch.tensor(encode_np, device=device, dtype=torch.int32)

    if unique_value_num * ENUM_THRESHOLD < row_count:
        with profile_span('create_string_column:init_tcr_enum', rows=int(unique_value_num)):
            tcr_string = init_TCR_String(pd.Series(categories), device)
        res_column = CharColumn(dtype=DataType.enum, data=tcr_string, device=device,
                                enum=True, raw_min_max=[0, unique_value_num - 1], buffer=None,
                                raw_index=None, encode=encode, display_values=categories)
        res_column._value_to_code = {v: i for i, v in enumerate(categories)}
    else:
        if 'string_bytes' in meta and 'string_starts' in meta and 'string_lengths' in meta:
            tcr_string = _build_varchar_from_native_bytes(meta, row_count, device=device)
        else:
            values = meta.get('string_values', [])
            if has_null:
                dense = np.empty(row_count, dtype=object)
                dense[:] = ''
                if len(rows):
                    dense[rows] = np.asarray(values, dtype=object)
                values = dense
            with profile_span('create_string_column:init_tcr_full', rows=row_count):
                tcr_string = init_TCR_String(pd.Series(values), device)
        res_column = CharColumn(dtype=DataType.string, data=tcr_string, device=device,
                                enum=False, raw_min_max=[0, unique_value_num - 1], encode=encode)

    if isnull_np is not None:
        res_column.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
    return res_column


# ============================================================================
# SECTION 3: JSON PARSING AND MAIN ENTRY POINT
# ============================================================================


def create_json_column_from_parsed(row_count, keys, path_values, path_tags, device='cpu'):
    """
    Build a JsonColumn from pre-parsed path buffers.

    This keeps the Python and native init frontends behind the same column
    construction boundary, so the storage/query layers remain unchanged.
    """

    def classify(v):
        """Classify scalar value type."""
        if isinstance(v, bool):
            return 'bool'
        if isinstance(v, int) and not isinstance(v, bool):
            return 'int'
        if isinstance(v, float):
            return 'float'
        if isinstance(v, str):
            return 'str'
        return 'other'

    def is_missing_value(v):
        if v is None:
            return True
        if isinstance(v, tuple):
            return False
        try:
            return bool(pd.isna(v))
        except (TypeError, ValueError):
            return False

    def unwrap_json_marker(v):
        if isinstance(v, tuple) and len(v) == 2 and v[0] in ('OBJECT', 'ARRAY', 'SCALAR'):
            return v[1]
        return None if is_missing_value(v) else v

    return create_json_column_from_parsed_or_buffers(
        row_count,
        keys,
        path_values,
        path_tags,
        scalar_buffers=None,
        device=device,
    )


def _create_scalar_column_from_native_buffer(meta, row_count, path=None, device='cpu'):
    type_mask = int(meta.get('type_mask', 0))
    null_rows = np.asarray(meta.get('null_rows', []), dtype=np.int64)
    non_null_types = type_mask & ~1
    if non_null_types == 0:
        data = torch.zeros(row_count, dtype=torch.int64, device=device)
        isnull = torch.ones(row_count, dtype=torch.bool, device=device)
        return Column(dtype=DataType.int, data=data, device=device, isnull=isnull, raw_min_max=[0, 0])

    def _make_isnull(rows):
        has_null = (len(rows) + len(null_rows)) < row_count or len(null_rows) > 0
        if not has_null:
            return None
        isnull_np = np.ones(row_count, dtype=np.bool_)
        isnull_np[np.asarray(rows, dtype=np.int64)] = False
        return torch.tensor(isnull_np, dtype=torch.bool, device=device)

    if non_null_types == 2:
        rows = np.asarray(meta.get('bool_rows', []), dtype=np.int64)
        vals = np.asarray(meta.get('bool_values', []), dtype=np.int32)
        if len(rows) == row_count and len(null_rows) == 0:
            col = create_numeric_column(vals, 'INTEGER', device=device)
        else:
            dense = np.zeros(row_count, dtype=np.int32)
            dense[rows] = vals
            col = create_numeric_column(dense, 'INTEGER', device=device)
            col.isnull = _make_isnull(rows)
        return col

    if non_null_types == 4:
        rows = np.asarray(meta.get('int_rows', []), dtype=np.int64)
        vals = np.asarray(meta.get('int_values', []), dtype=np.int64)
        if len(rows) == row_count and len(null_rows) == 0:
            col = create_numeric_column(vals, 'INTEGER', device=device)
        else:
            dense = np.zeros(row_count, dtype=np.int64)
            dense[rows] = vals
            col = create_numeric_column(dense, 'INTEGER', device=device)
            col.isnull = _make_isnull(rows)
        return col

    if non_null_types == 8:
        rows = np.asarray(meta.get('float_rows', []), dtype=np.int64)
        vals = np.asarray(meta.get('float_values', []), dtype=np.float64)
        if len(rows) == row_count and len(null_rows) == 0:
            col = create_numeric_column(vals, 'FLOAT', device=device)
        else:
            dense = np.zeros(row_count, dtype=np.float64)
            dense[rows] = vals
            col = create_numeric_column(dense, 'FLOAT', device=device)
            col.isnull = _make_isnull(rows)
        return col

    if non_null_types == 16:
        rows = meta.get('string_rows', [])
        vals = meta.get('string_values', [])
        density = len(rows) / row_count if row_count else 0.0
        if (
            USE_GPU_STRING_BUILD
            and 'string_bytes' in meta
            and 'string_lengths' in meta
        ):
            fast_col = _try_create_string_column_gpu_from_native(meta, row_count, device=device)
            if fast_col is not None:
                return fast_col
        if (
            USE_NATIVE_STRING_ENCODE
            and 'string_codes' in meta
            and 'string_categories' in meta
            and (
                len(vals) == row_count and len(null_rows) == 0
                or density >= STRING_NULL_DIRECT_MIN_DENSITY
            )
        ):
            return create_string_column_from_native_encoded(meta, row_count, device=device)
        if (
            USE_NATIVE_STRING_BYTES
            and 'string_bytes' in meta
            and 'string_starts' in meta
            and 'string_lengths' in meta
            and (len(vals) == row_count and len(null_rows) == 0 or density >= STRING_NULL_DIRECT_MIN_DENSITY)
        ):
            return create_string_column_from_native_buffer(
                meta, row_count, device=device)
        if len(vals) == row_count and len(null_rows) == 0:
            return create_string_column(vals, device=device)
        if (
            'string_bytes' in meta
            and 'string_starts' in meta
            and 'string_lengths' in meta
        ):
            # streaming init emits bytes/starts/lengths but no string_values.
            # Build a CharColumn directly from the native byte buffers.
            tcr_string = _build_varchar_from_native_bytes(meta, row_count, device=device)
            res_column = CharColumn(dtype=DataType.string, data=tcr_string, device=device,
                                    enum=False, raw_min_max=None, encode=None)
            if len(null_rows) > 0 or len(rows) < row_count:
                isnull_np = np.ones(row_count, dtype=np.bool_)
                if len(rows):
                    isnull_np[np.asarray(rows, dtype=np.int64)] = False
                res_column.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
            return res_column
        if density >= STRING_NULL_DIRECT_MIN_DENSITY:
            return create_nullable_string_column_from_buffers(
                rows, vals, row_count, device=device)

    return None


def _native_scalar_entries(meta):
    entries = []
    for row_idx in np.asarray(meta.get('null_rows', []), dtype=np.int64):
        entries.append((int(row_idx), ('SCALAR', None)))
    for row_idx, value in zip(np.asarray(meta.get('bool_rows', []), dtype=np.int64),
                              np.asarray(meta.get('bool_values', []), dtype=np.uint8)):
        entries.append((int(row_idx), ('SCALAR', bool(value))))
    for row_idx, value in zip(np.asarray(meta.get('int_rows', []), dtype=np.int64),
                              np.asarray(meta.get('int_values', []), dtype=np.int64)):
        entries.append((int(row_idx), ('SCALAR', int(value))))
    for row_idx, value in zip(np.asarray(meta.get('float_rows', []), dtype=np.int64),
                              np.asarray(meta.get('float_values', []), dtype=np.float64)):
        entries.append((int(row_idx), ('SCALAR', float(value))))
    for row_idx, value in zip(np.asarray(meta.get('string_rows', []), dtype=np.int64),
                              meta.get('string_values', [])):
        entries.append((int(row_idx), ('SCALAR', value)))
    return entries


def create_json_column_from_parsed_or_buffers(row_count, keys, path_values, path_tags,
                                              scalar_buffers=None, device='cpu',
                                              materialized_paths=None):
    path_map = {}

    def classify(v):
        """Classify scalar value type."""
        if isinstance(v, bool):
            return 'bool'
        if isinstance(v, int) and not isinstance(v, bool):
            return 'int'
        if isinstance(v, float):
            return 'float'
        if isinstance(v, str):
            return 'str'
        return 'other'

    scalar_buffers = scalar_buffers or {}

    # Build column for each discovered path
    with profile_span('create_json_column:build_paths', rows=row_count, paths=len(keys)):
        for k in sorted(keys):
            entries = path_values.pop(k, ())
            scalar_meta = scalar_buffers.pop(k, None)
            if materialized_paths and not any(
                requested == k or requested.casefold() == k.casefold()
                for requested in materialized_paths
            ):
                continue
            tags = path_tags.get(k, 0)
            # A full init can retain tens of gigabytes of native parse buffers.
            # Transfer one path's inputs out of the aggregate dictionaries so
            # they are reclaimed as soon as that path column is complete.
            has_object = bool(tags & 1)
            has_array = bool(tags & 2)
            has_scalar = bool(tags & 4)

            # Route to appropriate creator
            if has_object and not (has_array or has_scalar):
                # Pure object parents are represented by their child paths. Keeping all
                # parent objects would inflate the manifest without adding query power.
                continue
            with profile_span('create_json_column:build_one_path', path=k,
                              entries=len(entries)):
                if has_scalar and not (has_array or has_object) and scalar_meta is not None:
                    with profile_span('create_json_column:native_scalar_buffer_path', path=k):
                        fast_col = _create_scalar_column_from_native_buffer(
                            scalar_meta, row_count, path=k, device=device)
                    if fast_col is not None:
                        path_map[k] = fast_col
                        continue

                if has_object:
                    if has_scalar and scalar_meta is not None:
                        fast_col = create_object_string_column_from_native(
                            entries, scalar_meta, row_count, path=k,
                            device=device)
                        if fast_col is not None:
                            path_map[k] = fast_col
                            continue
                        entries = list(entries) + _native_scalar_entries(scalar_meta)
                    path_map[k] = create_field_column_sparse(
                        entries, row_count, classify, device=device)
                elif has_array and not has_scalar:
                    path_map[k] = create_array_column_sparse(entries, row_count, device)
                elif has_scalar and not has_array:
                    path_map[k] = create_scalar_column_sparse(entries, row_count, classify, device)
                elif has_array and has_scalar:
                    if (
                        scalar_meta is not None
                        and (int(scalar_meta.get('type_mask', 0)) & ~1) == 0
                    ):
                        # Explicit JSON nulls belong in the ArrayColumn null mask;
                        # they do not require a one-subtype VariantColumn wrapper.
                        path_map[k] = create_array_column_sparse(
                            entries, row_count, device)
                        continue
                    if scalar_meta is not None:
                        entries = list(entries) + _native_scalar_entries(scalar_meta)
                    path_map[k] = create_mixed_column_sparse(entries, row_count, classify, device)

    # Build FST only for materialized paths. Mixed object parents are retained;
    # pure object parents are skipped and should not appear as addressable paths.
    with profile_span('create_json_column:build_fst', paths=len(path_map)):
        try:
            from src.storage.columns.path_fst import PathFST
            use_fst = True
            path_fst = PathFST()
            for k in sorted(path_map.keys()):
                path_fst.add_path(k)
            path_fst.finalize()
        except ImportError:
            use_fst = False
            path_fst = None

    # Pass pre-built FST to JsonColumn (avoids rebuilding)
    return JsonColumn(path_map, dtype=DataType.json, device=device, isnull=None,
                     use_fst=use_fst, path_fst=path_fst)


# ============================================================================
# SECTION 4: JSON ARRAY COLUMN CREATORS
# ============================================================================

def _is_null_scalar_value(v):
    if v is None:
        return True
    if isinstance(v, bool):
        return False
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def create_scalar_column_sparse(entries, row_count, classify, device='cpu'):
    scalar_items = []
    has_null = False

    for row_idx, val in entries:
        if not (isinstance(val, tuple) and val[0] == 'SCALAR'):
            continue
        data = val[1]
        if _is_null_scalar_value(data):
            has_null = True
            continue
        scalar_items.append((row_idx, data))

    has_missing = len(entries) < row_count
    has_null = has_null or has_missing

    if not scalar_items:
        data = torch.zeros(row_count, dtype=torch.int64, device=device)
        isnull = torch.ones(row_count, dtype=torch.bool, device=device)
        return Column(dtype=DataType.int, data=data, device=device, isnull=isnull, raw_min_max=[0, 0])

    types_seen = set(classify(v) for _, v in scalar_items)
    if types_seen == {'str'} and has_null:
        density = len(scalar_items) / row_count if row_count else 0.0
        if density >= STRING_NULL_DIRECT_MIN_DENSITY:
            with profile_span('create_scalar_column_sparse:string_null_direct',
                              rows=row_count, entries=len(scalar_items), density=density):
                return create_nullable_string_column_dense(scalar_items, row_count, device=device)

    if len(types_seen) == 1 and not (
        next(iter(types_seen)) == 'str' and (has_null or len(scalar_items) != row_count)
    ):
        t = next(iter(types_seen))
        if has_null or len(scalar_items) != row_count:
            isnull_np = np.ones(row_count, dtype=np.bool_)
            if t == 'bool':
                arr = np.zeros(row_count, dtype=np.int32)
                for row_idx, value in scalar_items:
                    arr[row_idx] = 1 if value else 0
                    isnull_np[row_idx] = False
                col = create_numeric_column(arr, 'INTEGER', device=device)
                col.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
                return col
            if t == 'int':
                arr = np.zeros(row_count, dtype=np.int64)
                for row_idx, value in scalar_items:
                    arr[row_idx] = int(value)
                    isnull_np[row_idx] = False
                col = create_numeric_column(arr, 'INTEGER', device=device)
                col.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
                return col
            if t == 'float':
                arr = np.zeros(row_count, dtype=np.float64)
                for row_idx, value in scalar_items:
                    arr[row_idx] = float(value)
                    isnull_np[row_idx] = False
                col = create_numeric_column(arr, 'FLOAT', device=device)
                col.isnull = torch.tensor(isnull_np, dtype=torch.bool, device=device)
                return col

        vals = [v for _, v in scalar_items]
        if t == 'bool':
            arr = np.array([1 if x else 0 for x in vals], dtype=np.int32)
            return create_numeric_column(arr, 'INTEGER', device=device)
        if t == 'int':
            return create_numeric_column(np.array(vals, dtype=np.int64), 'INTEGER', device=device)
        if t == 'float':
            return create_numeric_column(np.array(vals, dtype=np.float64), 'FLOAT', device=device)
        return create_string_column(vals, device=device)

    type_map = {}
    pools = {}
    which = -1 * np.ones(row_count, dtype=np.int64)
    offsets = -1 * np.ones(row_count, dtype=np.int64)
    next_type_id = 0

    for row_idx, data in scalar_items:
        tag = classify(data)
        if tag not in type_map:
            type_map[tag] = next_type_id
            pools[next_type_id] = []
            next_type_id += 1
        tid = type_map[tag]
        offsets[row_idx] = len(pools[tid])
        pools[tid].append(data)
        which[row_idx] = tid

    sub_cols = {}
    for tag, tid in type_map.items():
        vals = pools[tid]
        if tag == 'bool' or tag == 'int':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.int64), 'INTEGER', device=device)
        elif tag == 'float':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.float64), 'FLOAT', device=device)
        else:
            sub_cols[tid] = create_string_column(vals, device=device)

    which_t = torch.tensor(which, dtype=torch.int64, device=device)
    offsets_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    isnull = which_t < 0
    return VariantColumn(sub_cols, which_t, offsets_t, dtype=DataType.variant, device=device, isnull=isnull)


def create_array_column_sparse(entries, row_count, device='cpu'):
    if row_count > np.iinfo(np.int32).max:
        raise OverflowError('array row offsets exceed int32 range')
    offsets_np = np.zeros(row_count + 1, dtype=np.int32)
    isnull = np.ones(row_count, dtype=np.bool_)
    all_elements = []

    for row_idx, val in entries:
        if not (isinstance(val, tuple) and val[0] == 'ARRAY'):
            continue
        arr = val[1]
        isnull[row_idx] = False
        arr_len = len(arr)
        offsets_np[row_idx + 1] = arr_len
        if arr_len:
            all_elements.extend(arr)

    np.cumsum(offsets_np, out=offsets_np)
    if int(offsets_np[-1]) != len(all_elements):
        raise OverflowError('array element offsets exceed int32 range')

    if len(all_elements) == 0:
        elements_col = VariantColumn({}, torch.tensor([], dtype=torch.int64, device=device),
                                     torch.tensor([], dtype=torch.int64, device=device),
                                     dtype=DataType.variant, device=device)
    else:
        elements_col = create_variant_elements(all_elements, device)

    offsets_t = torch.from_numpy(offsets_np)
    isnull_t = torch.from_numpy(isnull)
    if torch.device(device).type != 'cpu':
        offsets_t = offsets_t.to(device)
        isnull_t = isnull_t.to(device)
    return ArrayColumn(
        offsets_t,
        elements_col,
        dtype=DataType.array,
        device=device,
        isnull=isnull_t,
    )


def create_mixed_column_sparse(entries, row_count, classify, device='cpu'):
    type_map = {}
    pools = {}
    which = -1 * np.ones(row_count, dtype=np.int64)
    offsets = -1 * np.ones(row_count, dtype=np.int64)
    next_type_id = 0

    for row_idx, val in entries:
        if not isinstance(val, tuple):
            continue
        tag, data = val
        if tag == 'ARRAY':
            if 'array' not in type_map:
                type_map['array'] = DataType.array
                pools[DataType.array] = []
            tid = DataType.array
        elif tag == 'SCALAR':
            if _is_null_scalar_value(data):
                continue
            scalar_tag = classify(data)
            if scalar_tag not in type_map:
                type_map[scalar_tag] = next_type_id
                pools[next_type_id] = []
                next_type_id += 1
            tid = type_map[scalar_tag]
        else:
            continue

        offsets[row_idx] = len(pools[tid])
        pools[tid].append(data)
        which[row_idx] = tid

    sub_cols = {}
    for tag, tid in type_map.items():
        vals = pools[tid]
        if tag == 'array':
            sub_cols[tid] = create_array_from_lists(vals, device)
        elif tag == 'bool' or tag == 'int':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.int64), 'INTEGER', device=device)
        elif tag == 'float':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.float64), 'FLOAT', device=device)
        else:
            sub_cols[tid] = create_string_column(vals, device=device)

    which_t = torch.tensor(which, dtype=torch.int64, device=device)
    offsets_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    isnull = which_t < 0
    return VariantColumn(sub_cols, which_t, offsets_t, dtype=DataType.variant, device=device, isnull=isnull)


def create_field_column_sparse(entries, row_count, classify, device='cpu'):
    """Build a mixed object field without expanding it to Python row objects."""
    type_map = {}
    pools = {}
    which = -1 * np.ones(row_count, dtype=np.int64)
    offsets = -1 * np.ones(row_count, dtype=np.int64)

    # Native scalar buffers are appended after structural entries. Restore row
    # order so subtype ids and payload offsets match the dense builder exactly.
    for row_idx, val in sorted(entries, key=lambda item: item[0]):
        if not isinstance(val, tuple):
            continue
        marker, data = val
        if marker == 'OBJECT':
            tag = 'dict'
        elif marker == 'ARRAY':
            tag = 'array'
        elif marker == 'SCALAR':
            if _is_null_scalar_value(data):
                continue
            tag = classify(data)
        else:
            continue

        if tag not in type_map:
            tid = len(type_map)
            type_map[tag] = tid
            pools[tid] = []
        tid = type_map[tag]
        offsets[row_idx] = len(pools[tid])
        pools[tid].append(data)
        which[row_idx] = tid

    sub_cols = {}
    for tag, tid in type_map.items():
        vals = pools[tid]
        if tag in ('bool', 'int'):
            sub_cols[tid] = create_numeric_column(
                np.asarray(vals, dtype=np.int64), 'INTEGER', device=device)
        elif tag == 'float':
            sub_cols[tid] = create_numeric_column(
                np.asarray(vals, dtype=np.float64), 'FLOAT', device=device)
        elif tag == 'str':
            sub_cols[tid] = create_string_column(vals, device=device)
        elif tag == 'dict':
            sub_cols[tid] = ObjectMarkerColumn.full(len(vals), device=device)
        elif tag == 'array':
            sub_cols[tid] = create_array_column_from_values(vals, device=device)
        else:
            sub_cols[tid] = create_string_column([str(v) for v in vals], device=device)

    which_t = torch.tensor(which, dtype=torch.int64, device=device)
    offsets_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    isnull = which_t < 0
    return VariantColumn(
        sub_cols, which_t, offsets_t, dtype=DataType.variant,
        device=device, isnull=isnull)


def create_object_string_column_from_native(entries, meta, row_count, path=None,
                                            device='cpu'):
    """Build an object-or-string variant directly from native scalar buffers."""
    if int(meta.get('type_mask', 0)) & ~1 != 16:
        return None
    if len(meta.get('null_rows', ())) != 0:
        return None

    object_rows = np.asarray(meta.get('object_rows', ()))
    if object_rows.size == 0:
        object_rows = np.fromiter(
            (row_idx for row_idx, val in entries
             if isinstance(val, tuple) and val[0] == 'OBJECT'),
            dtype=np.int32,
        )
    string_rows = np.asarray(meta.get('string_rows', ()))
    if object_rows.size == 0 or string_rows.size == 0:
        return None

    first_object = int(object_rows[0])
    first_string = int(string_rows[0])
    object_tid, string_tid = ((0, 1) if first_object < first_string else (1, 0))

    if row_count > np.iinfo(np.int32).max:
        raise OverflowError('object/string variant offsets exceed int32 range')
    which = np.full(row_count, -1, dtype=np.int8)
    offsets = np.full(row_count, -1, dtype=np.int32)
    which[object_rows] = object_tid
    offsets[object_rows] = np.arange(object_rows.size, dtype=np.int32)
    which[string_rows] = string_tid
    offsets[string_rows] = np.arange(string_rows.size, dtype=np.int32)

    compact_meta = dict(meta)
    compact_meta['string_rows'] = np.arange(string_rows.size, dtype=np.int32)
    compact_meta['null_rows'] = np.empty(0, dtype=np.int32)
    string_col = _create_scalar_column_from_native_buffer(
        compact_meta, string_rows.size, path=path, device=device)
    if string_col is None:
        return None

    sub_cols = {
        object_tid: ObjectMarkerColumn.full(object_rows.size, device=device),
        string_tid: string_col,
    }
    which_t = torch.from_numpy(which)
    offsets_t = torch.from_numpy(offsets)
    if torch.device(device).type != 'cpu':
        which_t = which_t.to(device)
        offsets_t = offsets_t.to(device)
    return VariantColumn(
        sub_cols, which_t, offsets_t, dtype=DataType.variant,
        device=device, isnull=which_t < 0)

def parse_json(values):
    """
    Parse JSON strings and flatten nested structures.

    Converts JSON objects into flattened dictionaries:
    - Nested objects: flattened with dot notation (a.b.c)
    - Mixed object/scalar parent paths: tagged as ('OBJECT', data)
    - Arrays: tagged as ('ARRAY', data)
    - Scalars: tagged as ('SCALAR', value)

    Args:
        values: array of JSON strings

    Returns:
        (list of parsed objects, set of all discovered keys)
    """
    row_count = 0
    keys = set()
    path_values = defaultdict(list)
    path_tags = defaultdict(int)
    TAG_OBJECT = 1
    TAG_ARRAY = 2
    TAG_SCALAR = 4
    path_cache = {}

    def make_path(parent, key):
        cache_key = (parent, key)
        cached = path_cache.get(cache_key)
        if cached is not None:
            return cached
        path = f"{parent}.{key}" if parent else key
        path_cache[cache_key] = path
        return path

    def flatten(obj, row_idx, parent=''):
        """Recursively flatten nested JSON object."""
        for kk, vv in obj.items():
            path = make_path(parent, kk)
            if isinstance(vv, dict):
                path_tags[path] |= TAG_OBJECT
                flatten(vv, row_idx, path)
            elif isinstance(vv, list):
                path_tags[path] |= TAG_ARRAY
                keys.add(path)
                path_values[path].append((row_idx, ('ARRAY', vv)))
            else:
                path_tags[path] |= TAG_SCALAR
                keys.add(path)
                path_values[path].append((row_idx, ('SCALAR', vv)))

    with profile_span('parse_json:first_pass', rows=len(values)):
        for v in values:
            row_idx = row_count
            row_count += 1
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            try:
                o = v if isinstance(v, dict) else _json_loads(v)
            except Exception:
                continue
            if isinstance(o, dict):
                flatten(o, row_idx)

    mixed_object_paths = {
        path for path, tags in path_tags.items()
        if (tags & TAG_OBJECT) and (tags & (TAG_ARRAY | TAG_SCALAR))
    }

    if mixed_object_paths:
        def collect_mixed_objects(obj, row_idx, parent=''):
            for kk, vv in obj.items():
                path = make_path(parent, kk)
                if isinstance(vv, dict):
                    if path in mixed_object_paths:
                        path_values[path].append((row_idx, ('OBJECT', vv)))
                    collect_mixed_objects(vv, row_idx, path)

        with profile_span('parse_json:mixed_object_second_pass', rows=len(values),
                          mixed_paths=len(mixed_object_paths)):
            row_idx = 0
            for v in values:
                current_row = row_idx
                row_idx += 1
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                try:
                    o = v if isinstance(v, dict) else _json_loads(v)
                except Exception:
                    continue
                if isinstance(o, dict):
                    collect_mixed_objects(o, current_row)

        keys.update(mixed_object_paths)

    add_counter('json_rows', row_count)
    add_counter('json_paths_discovered', len(keys))
    add_counter('json_path_values', sum(len(v) for v in path_values.values()))
    return row_count, keys, path_values, path_tags


def create_array_column(col_vals, device='cpu'):
    """
    Create an ArrayColumn from pure array values (all rows are arrays).

    Args:
        col_vals: list of ('ARRAY', data) tuples or None
        device: target device

    Returns:
        ArrayColumn with row offsets and flattened elements
    """
    all_arrays = []
    offsets_list = [0]
    isnull_list = []

    for val in col_vals:
        if val is None or pd.isna(val):
            isnull_list.append(True)
            offsets_list.append(offsets_list[-1])
        elif isinstance(val, tuple) and val[0] == 'ARRAY':
            isnull_list.append(False)
            array_data = val[1]
            all_arrays.append(array_data)
            offsets_list.append(offsets_list[-1] + len(array_data))
        else:
            isnull_list.append(True)
            offsets_list.append(offsets_list[-1])

    # Flatten all array elements
    all_elements = []
    for arr in all_arrays:
        all_elements.extend(arr)

    # Build elements column (handles mixed types, nested structures)
    if len(all_elements) == 0:
        elements_col = VariantColumn({}, torch.tensor([], dtype=torch.int64, device=device),
                                     torch.tensor([], dtype=torch.int64, device=device),
                                     dtype=DataType.variant, device=device)
    else:
        elements_col = create_variant_elements(all_elements, device)

    offsets_tensor = torch.tensor(offsets_list, dtype=torch.int64, device=device)
    isnull_tensor = torch.tensor(isnull_list, dtype=torch.bool, device=device)

    return ArrayColumn(offsets_tensor, elements_col, dtype=DataType.array, device=device, isnull=isnull_tensor)


def create_variant_elements(elements, device='cpu'):
    """
    Create column for array elements (supports all types including dict/array).

    This is the core method that enables:
    - Mixed scalar types (int, float, string, bool)
    - Dict elements → JsonColumn (enables array[].field access)
    - Nested arrays → recursive ArrayColumn
    - Any combination of the above in VariantColumn

    Args:
        elements: flat list of array elements (any type)
        device: target device

    Returns:
        Column, VariantColumn, JsonColumn, or ArrayColumn
    """
    def classify(v):
        """Classify element type."""
        if isinstance(v, bool):
            return 'bool'
        if isinstance(v, int) and not isinstance(v, bool):
            return 'int'
        if isinstance(v, float):
            return 'float'
        if isinstance(v, str):
            return 'str'
        if isinstance(v, dict):
            return 'dict'
        if isinstance(v, list):
            return 'array'
        return 'other'

    def is_null(v):
        """Safe null check for all types."""
        if v is None:
            return True
        if isinstance(v, (dict, list)):
            return False
        try:
            return pd.isna(v)
        except (TypeError, ValueError):
            return False

    # Analyze types present
    types_seen = set(classify(x) for x in elements if not is_null(x))

    # Single type: use optimized column
    if len(types_seen) == 1:
        t = next(iter(types_seen))
        if t in ('bool', 'int'):
            arr = np.array([0 if is_null(x) else int(x) for x in elements], dtype=np.int64)
            return create_numeric_column(arr, 'INTEGER', device=device)
        elif t == 'float':
            arr = np.array([np.nan if is_null(x) else float(x) for x in elements], dtype=np.float64)
            return create_numeric_column(arr, 'FLOAT', device=device)
        elif t == 'str':
            return create_string_column(elements, device=device)
        elif t == 'dict':
            return create_json_from_dicts(elements, device=device)
        elif t == 'array':
            return create_array_column_from_values(elements, device=device)

    # Mixed types: use VariantColumn
    type_map = {}
    pools = {}
    which = -1 * np.ones(len(elements), dtype=np.int64)
    offsets = -1 * np.ones(len(elements), dtype=np.int64)
    next_type_id = 0

    for i, val in enumerate(elements):
        if is_null(val):
            continue
        tag = classify(val)
        if tag not in type_map:
            type_map[tag] = next_type_id
            pools[next_type_id] = []
            next_type_id += 1
        tid = type_map[tag]
        offsets[i] = len(pools[tid])
        pools[tid].append(val)
        which[i] = tid

    # Build typed sub-column for each type
    sub_cols = {}
    for tag, tid in type_map.items():
        vals = pools[tid]
        if tag in ('bool', 'int'):
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.int64), 'INTEGER', device=device)
        elif tag == 'float':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.float64), 'FLOAT', device=device)
        elif tag == 'str':
            sub_cols[tid] = create_string_column(vals, device=device)
        elif tag == 'dict':
            sub_cols[tid] = create_json_from_dicts(vals, device=device)
        elif tag == 'array':
            sub_cols[tid] = create_array_column_from_values(vals, device=device)
        else:
            sub_cols[tid] = create_string_column([str(v) for v in vals], device=device)

    which_t = torch.tensor(which, dtype=torch.int64, device=device)
    offsets_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    isnull = which_t < 0

    return VariantColumn(sub_cols, which_t, offsets_t, dtype=DataType.variant, device=device, isnull=isnull)


def create_json_from_dicts(elements, device='cpu'):
    """
    Create JsonColumn from array elements that are all dictionaries.

    Enables structured access to dict fields: array[].field_name

    Similar to outer JSON logic: if a key is missing in some dicts,
    the column should handle nulls appropriately.

    Args:
        elements: list of dict objects
        device: target device

    Returns:
        JsonColumn where each dict is a "row"
    """
    if len(elements) == 0:
        return VariantColumn({}, torch.tensor([], dtype=torch.int64, device=device),
                           torch.tensor([], dtype=torch.int64, device=device),
                           dtype=DataType.variant, device=device)

    # Collect all keys
    all_keys = set()
    for elem in elements:
        if isinstance(elem, dict):
            all_keys.update(elem.keys())

    # Pre-build FST with all keys
    try:
        from src.storage.columns.path_fst import PathFST
        use_fst = True
        path_fst = PathFST()
        for key in sorted(all_keys):
            path_fst.add_path(key)
        path_fst.finalize()
    except ImportError:
        use_fst = False
        path_fst = None

    # Build column for each key
    path_columns = {}
    for key in sorted(all_keys):
        key_values = []

        for i, elem in enumerate(elements):
            if isinstance(elem, dict) and key in elem:
                key_values.append(elem[key])
            else:
                key_values.append(None)

        # Use create_field_column which properly handles nulls in mixed scenarios
        path_columns[key] = create_field_column(key_values, device)

    return JsonColumn(path_columns, dtype=DataType.json, device=device, isnull=None,
                     use_fst=use_fst, path_fst=path_fst)


def create_field_column(values, device='cpu'):
    """
    Create column from values that can be scalars, arrays, dicts, or mixed.

    Universal field builder for JSON object fields.

    Args:
        values: list of any type values
        device: target device

    Returns:
        Appropriate column type
    """
    def classify(v):
        """Classify value type."""
        if v is None:
            return 'null'
        if isinstance(v, dict):
            return 'dict'
        if isinstance(v, list):
            return 'array'
        try:
            if pd.isna(v):
                return 'null'
        except (TypeError, ValueError):
            pass
        if isinstance(v, bool):
            return 'bool'
        if isinstance(v, int) and not isinstance(v, bool):
            return 'int'
        if isinstance(v, float):
            return 'float'
        if isinstance(v, str):
            return 'str'
        return 'other'

    types_seen = set(classify(v) for v in values) - {'null'}

    # Check if there are any nulls
    has_null = any(classify(v) == 'null' for v in values)

    # All nulls
    if len(types_seen) == 0:
        data = torch.zeros(len(values), dtype=torch.int64, device=device)
        isnull = torch.ones(len(values), dtype=torch.bool, device=device)
        return Column(dtype=DataType.int, data=data, device=device, isnull=isnull)

    # Single scalar type WITHOUT nulls - use typed column
    if len(types_seen) == 1 and not has_null and 'array' not in types_seen and 'dict' not in types_seen:
        t = next(iter(types_seen))
        if t in ('bool', 'int'):
            arr = np.array([int(v) for v in values], dtype=np.int64)
            return create_numeric_column(arr, 'INTEGER', device=device)
        elif t == 'float':
            arr = np.array([float(v) for v in values], dtype=np.float64)
            return create_numeric_column(arr, 'FLOAT', device=device)
        elif t == 'str':
            return create_string_column(values, device=device)

    # Single scalar type WITH nulls - need VariantColumn to handle nulls
    # OR multiple types - need VariantColumn
    # OR has arrays/dicts - need special handling

    # Pure arrays or dicts
    if types_seen == {'array'}:
        # All field values are arrays → build ArrayColumn
        return create_array_column_from_values(values, device=device)
    if types_seen == {'dict'}:
        # All field values are dicts → build JsonColumn
        return create_json_from_dicts(values, device=device)

    # Mixed types: VariantColumn
    type_map = {}
    pools = {}
    which = -1 * np.ones(len(values), dtype=np.int64)
    offsets = -1 * np.ones(len(values), dtype=np.int64)
    next_type_id = 0

    for i, val in enumerate(values):
        tag = classify(val)
        if tag == 'null':
            continue
        if tag not in type_map:
            type_map[tag] = next_type_id
            pools[next_type_id] = []
            next_type_id += 1
        tid = type_map[tag]
        offsets[i] = len(pools[tid])
        pools[tid].append(val)
        which[i] = tid

    sub_cols = {}
    for tag, tid in type_map.items():
        vals = pools[tid]
        if tag in ('bool', 'int'):
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.int64), 'INTEGER', device=device)
        elif tag == 'float':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.float64), 'FLOAT', device=device)
        elif tag == 'str':
            sub_cols[tid] = create_string_column(vals, device=device)
        elif tag == 'dict':
            sub_cols[tid] = ObjectMarkerColumn.full(len(vals), device=device)
        elif tag == 'array':
            sub_cols[tid] = create_array_column_from_values(vals, device=device)
        else:
            sub_cols[tid] = create_string_column([str(v) for v in vals], device=device)

    which_t = torch.tensor(which, dtype=torch.int64, device=device)
    offsets_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    isnull = which_t < 0

    return VariantColumn(sub_cols, which_t, offsets_t, dtype=DataType.variant, device=device, isnull=isnull)


def create_array_column_from_values(values, device='cpu'):
    """
    Create ArrayColumn from field values that are arrays.

    This is a general-purpose array column builder where:
    - Input: values = [array1, array2, array3, ...] (each row is an array)
    - Output: ArrayColumn with each array as a row
    - Elements can be any type (scalars, dicts, nested arrays, etc.)

    Example:
        values = [[1, 2], [3, 4, 5], None]
        → ArrayColumn with 3 rows, elements [1,2,3,4,5]

        values = [[{"x": 1}], [{"x": 2}, {"x": 3}]]
        → ArrayColumn with dict elements (enables array[].x access)

    Args:
        values: list where each element is a list (array) or None
        device: target device

    Returns:
        ArrayColumn with flattened elements column
    """
    # A JSON value may contain an arbitrarily deep chain of nested arrays. Building
    # each level through create_variant_elements recursively consumes two Python
    # frames per level and can fail on otherwise valid input. Unroll homogeneous
    # array levels here, then rebuild the same ArrayColumn tree from the leaf up.
    layers = []
    current_values = values

    while True:
        all_elements = []
        offsets = [0]
        isnull_list = []

        for val in current_values:
            if val is None:
                isnull_list.append(True)
                offsets.append(offsets[-1])
            elif isinstance(val, list):
                isnull_list.append(False)
                all_elements.extend(val)
                offsets.append(offsets[-1] + len(val))
            else:
                # Non-array values are invalid at this level and retain the
                # previous behavior of being represented as null rows.
                isnull_list.append(True)
                offsets.append(offsets[-1])

        layers.append((offsets, isnull_list))

        if not all_elements:
            elements_col = VariantColumn(
                {},
                torch.tensor([], dtype=torch.int64, device=device),
                torch.tensor([], dtype=torch.int64, device=device),
                dtype=DataType.variant,
                device=device,
            )
            break

        non_null_elements = []
        for element in all_elements:
            if element is None:
                continue
            if isinstance(element, (dict, list)):
                non_null_elements.append(element)
                continue
            try:
                if pd.isna(element):
                    continue
            except (TypeError, ValueError):
                pass
            non_null_elements.append(element)

        if non_null_elements and all(isinstance(element, list) for element in non_null_elements):
            current_values = all_elements
            continue

        elements_col = create_variant_elements(all_elements, device=device)
        break

    for offsets, isnull_list in reversed(layers):
        elements_col = ArrayColumn(
            torch.tensor(offsets, dtype=torch.int64, device=device),
            elements_col,
            dtype=DataType.array,
            device=device,
            isnull=torch.tensor(isnull_list, dtype=torch.bool, device=device),
        )

    return elements_col


# ============================================================================
# SECTION 5: JSON SCALAR COLUMN CREATORS
# ============================================================================

def create_scalar_column(col_vals, classify, device='cpu'):
    """
    Build a column for scalar-only values (existing logic).

    Args:
        col_vals: list of values, each is None or ('SCALAR', value)
        classify: function to classify value types
        device: target device

    Returns:
        Column or VariantColumn
    """
    # Extract scalar values
    scalar_vals = []
    for val in col_vals:
        if val is None or pd.isna(val):
            scalar_vals.append(None)
        elif isinstance(val, tuple) and val[0] == 'SCALAR':
            scalar_vals.append(val[1])
        else:
            scalar_vals.append(None)

    # Check if single-typed
    has_null = any(pd.isna(x) or x is None for x in scalar_vals)
    non_null = [x for x in scalar_vals if not (pd.isna(x) if not isinstance(x, bool) else False) and x is not None]

    if len(non_null) == 0:
        data = torch.zeros(len(scalar_vals), dtype=torch.int64, device=device)
        isnull = torch.ones(len(scalar_vals), dtype=torch.bool, device=device)
        return Column(dtype=DataType.int, data=data, device=device, isnull=isnull, raw_min_max=[0, 0])

    types_seen = set(classify(x) for x in non_null)

    # Single type and no nulls
    if len(types_seen) == 1 and not has_null:
        t = next(iter(types_seen))
        if t == 'bool':
            arr = np.array([1 if x else 0 for x in scalar_vals], dtype=np.int32)
            return create_numeric_column(arr, 'INTEGER', device=device)
        elif t == 'int':
            arr = np.array(scalar_vals, dtype=np.int64)
            return create_numeric_column(arr, 'INTEGER', device=device)
        elif t == 'float':
            arr = np.array(scalar_vals, dtype=np.float64)
            return create_numeric_column(arr, 'FLOAT', device=device)
        else:
            return create_string_column(scalar_vals, device=device)

    # Mixed types or has nulls -> VariantColumn
    type_map = {}
    pools = {}
    which = -1 * np.ones(len(scalar_vals), dtype=np.int64)
    offsets = -1 * np.ones(len(scalar_vals), dtype=np.int64)
    next_type_id = 0

    for i, val in enumerate(scalar_vals):
        if val is None or (not isinstance(val, bool) and pd.isna(val)):
            continue
        tag = classify(val)
        if tag not in type_map:
            type_map[tag] = next_type_id
            pools[next_type_id] = []
            next_type_id += 1
        tid = type_map[tag]
        offsets[i] = len(pools[tid])
        pools[tid].append(val)
        which[i] = tid

    # Build sub-columns
    sub_cols = {}
    for tag, tid in type_map.items():
        vals = pools[tid]
        if tag == 'bool' or tag == 'int':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.int64), 'INTEGER', device=device)
        elif tag == 'float':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.float64), 'FLOAT', device=device)
        else:
            sub_cols[tid] = create_string_column(vals, device=device)

    which_t = torch.tensor(which, dtype=torch.int64, device=device)
    offsets_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    isnull = which_t < 0

    return VariantColumn(sub_cols, which_t, offsets_t, dtype=DataType.variant, device=device, isnull=isnull)


def create_mixed_column(col_vals, classify, device='cpu'):
    """
    Build a VariantColumn when field has both arrays and scalars.

    Arrays get a special type_id (ARRAY_TYPE_ID), scalars get regular type IDs.

    Args:
        col_vals: list of values, each is None, ('ARRAY', list), or ('SCALAR', value)
        classify: function to classify scalar value types
        device: target device

    Returns:
        VariantColumn containing both scalar sub-columns and an ArrayColumn sub-column
    """

    type_map = {}
    pools = {}
    which = -1 * np.ones(len(col_vals), dtype=np.int64)
    offsets = -1 * np.ones(len(col_vals), dtype=np.int64)
    next_type_id = 0

    for i, val in enumerate(col_vals):
        if val is None or pd.isna(val):
            continue

        if isinstance(val, tuple):
            tag, data = val

            if tag == 'ARRAY':
                # Array type
                if 'array' not in type_map:
                    type_map['array'] = DataType.array
                    pools[DataType.array] = []

                tid = DataType.array
                offsets[i] = len(pools[tid])
                pools[tid].append(data)
                which[i] = tid

            elif tag == 'SCALAR':
                # Scalar type
                scalar_tag = classify(data)
                if scalar_tag not in type_map:
                    type_map[scalar_tag] = next_type_id
                    pools[next_type_id] = []
                    next_type_id += 1

                tid = type_map[scalar_tag]
                offsets[i] = len(pools[tid])
                pools[tid].append(data)
                which[i] = tid

    # Build sub-columns
    sub_cols = {}
    for tag, tid in type_map.items():
        vals = pools[tid]

        if tag == 'array':
            # Build ArrayColumn for array values
            sub_cols[tid] = create_array_from_lists(vals, device)
        elif tag == 'bool' or tag == 'int':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.int64), 'INTEGER', device=device)
        elif tag == 'float':
            sub_cols[tid] = create_numeric_column(np.array(vals, dtype=np.float64), 'FLOAT', device=device)
        else:
            sub_cols[tid] = create_string_column(vals, device=device)

    which_t = torch.tensor(which, dtype=torch.int64, device=device)
    offsets_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    isnull = which_t < 0

    return VariantColumn(sub_cols, which_t, offsets_t, dtype=DataType.variant, device=device, isnull=isnull)


def create_array_from_lists(list_of_arrays, device='cpu'):
    """
    Build an ArrayColumn from a list of array data (for mixed variant type).

    Args:
        list_of_arrays: list of lists (array data)
        device: target device

    Returns:
        ArrayColumn
    """
    offsets_list = [0]
    all_elements = []

    for arr in list_of_arrays:
        all_elements.extend(arr)
        offsets_list.append(offsets_list[-1] + len(arr))

    # Build elements column
    if len(all_elements) == 0:
        elements_col = VariantColumn({}, torch.tensor([], dtype=torch.int64, device=device),
                                     torch.tensor([], dtype=torch.int64, device=device),
                                     dtype=DataType.variant, device=device)
    else:
        elements_col = create_variant_elements(all_elements, device)

    offsets_tensor = torch.tensor(offsets_list, dtype=torch.int64, device=device)
    isnull_tensor = torch.zeros(len(list_of_arrays), dtype=torch.bool, device=device)

    return ArrayColumn(offsets_tensor, elements_col, dtype=DataType.array, device=device, isnull=isnull_tensor)


# ============================================================================
# SECTION 6: FILE I/O AND CHUNK PROCESSING
# ============================================================================
