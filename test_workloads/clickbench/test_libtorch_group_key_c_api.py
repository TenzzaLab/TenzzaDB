import ctypes
import os
import random
import statistics
import sys
import time
import unittest
from unittest import mock
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIBTORCH_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME
ERROR_CAPACITY = 256
DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1 = 2


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class BatchScalarType:
    INT32 = 1
    INT64 = 2
    FLOAT32 = 3
    FLOAT64 = 4
    STRING = 6


class FilterCompareKind:
    EQ = 1


class FilterClauseKind:
    COMPARE = 1


class GroupedAggregateKind:
    COUNT_STAR = 1
    SUM = 3
    MIN = 4
    AVG = 6


class ExpressionScalarType:
    TIMESTAMP = 7


class ExpressionOpcode:
    COLUMN = 1
    DATE_TRUNC_MINUTE = 19


class GroupKeyTopNSpec(ctypes.Structure):
    _fields_ = [
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class GroupKeyUniqueCountOrderSpec(ctypes.Structure):
    _fields_ = [
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
    ]


class ExpressionInstruction(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_int32),
        ("result_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("int64_value", ctypes.c_int64),
        ("double_value", ctypes.c_double),
    ]


class ExpressionOutputSpec(ctypes.Structure):
    _fields_ = [
        ("instruction_offset", ctypes.c_int64),
        ("instruction_count", ctypes.c_int64),
        ("result_type", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class GroupedAggregateSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
    ]


class GroupedAggregateResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("value_kind", ctypes.c_int32),
        ("spec_index", ctypes.c_int32),
        ("group_index", ctypes.c_int64),
        ("int64_value", ctypes.c_int64),
        ("double_value", ctypes.c_double),
        ("int128_lower", ctypes.c_uint64),
        ("int128_upper", ctypes.c_int64),
        ("error", ctypes.c_char * ERROR_CAPACITY),
    ]


class FilterClause(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("column_index", ctypes.c_int32),
        ("compare_kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("scalar_value", ctypes.c_void_p),
        ("in_values", ctypes.c_void_p),
        ("in_value_count", ctypes.c_int64),
        ("left_index", ctypes.c_int32),
        ("right_index", ctypes.c_int32),
    ]


class GroupKeyState(ctypes.Structure):
    pass


class GroupKeyUniqueCountResult(ctypes.Structure):
    pass


class FilterState(ctypes.Structure):
    pass


class _GroupKeyTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library_path = cls._resolve_library()
        cls.library = ctypes.CDLL(str(cls.library_path))

        cls.library.tqex_group_key_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_group_key_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_backend_available.restype = ctypes.c_int32
        cls.library.tqex_group_key_state_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(GroupKeyState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_state_create.restype = ctypes.c_int32
        cls.library.tqex_group_key_state_create_bounded.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(GroupKeyState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_state_create_bounded.restype = ctypes.c_int32
        cls.library.tqex_group_key_state_encode_batch.argtypes = [
            ctypes.POINTER(GroupKeyState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_state_encode_batch.restype = ctypes.c_int32
        cls.library.tqex_group_key_state_lookup_batch.argtypes = [
            ctypes.POINTER(GroupKeyState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_state_lookup_batch.restype = ctypes.c_int32
        cls.library.tqex_group_key_unique_count_create_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(GroupKeyUniqueCountResult)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_unique_count_create_batch.restype = ctypes.c_int32
        cls.library.tqex_group_key_unique_count_create_batch_proven_zero_based_domain.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(GroupKeyUniqueCountResult)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_unique_count_create_batch_proven_zero_based_domain.restype = ctypes.c_int32
        cls.library.tqex_group_key_unique_count_valid_group_count.argtypes = [
            ctypes.POINTER(GroupKeyUniqueCountResult)
        ]
        cls.library.tqex_group_key_unique_count_valid_group_count.restype = ctypes.c_int64
        cls.library.tqex_group_key_unique_count_has_null.argtypes = [
            ctypes.POINTER(GroupKeyUniqueCountResult)
        ]
        cls.library.tqex_group_key_unique_count_has_null.restype = ctypes.c_int32
        cls.library.tqex_group_key_unique_count_null_count.argtypes = [
            ctypes.POINTER(GroupKeyUniqueCountResult)
        ]
        cls.library.tqex_group_key_unique_count_null_count.restype = ctypes.c_int64
        cls.library.tqex_group_key_unique_count_export.argtypes = [
            ctypes.POINTER(GroupKeyUniqueCountResult),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_unique_count_export.restype = ctypes.c_int32
        cls.library.tqex_group_key_unique_count_export_ordered.argtypes = [
            ctypes.POINTER(GroupKeyUniqueCountResult),
            ctypes.POINTER(GroupKeyUniqueCountOrderSpec),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_unique_count_export_ordered.restype = ctypes.c_int32
        cls.library.tqex_group_key_unique_count_export_ordered_window.argtypes = [
            ctypes.POINTER(GroupKeyUniqueCountResult),
            ctypes.POINTER(GroupKeyUniqueCountOrderSpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_unique_count_export_ordered_window.restype = (
            ctypes.c_int32
        )
        cls.library.tqex_group_key_unique_count_destroy.argtypes = [
            ctypes.POINTER(GroupKeyUniqueCountResult)
        ]
        cls.library.tqex_group_key_active_group_count.argtypes = [ctypes.POINTER(GroupKeyState)]
        cls.library.tqex_group_key_active_group_count.restype = ctypes.c_int64
        cls.library.tqex_group_key_null_group_id.argtypes = [ctypes.POINTER(GroupKeyState)]
        cls.library.tqex_group_key_null_group_id.restype = ctypes.c_int64
        cls.library.tqex_group_key_state_current_payload_bytes.argtypes = [
            ctypes.POINTER(GroupKeyState)
        ]
        cls.library.tqex_group_key_state_current_payload_bytes.restype = ctypes.c_int64
        cls.library.tqex_group_key_state_peak_payload_bytes.argtypes = [
            ctypes.POINTER(GroupKeyState)
        ]
        cls.library.tqex_group_key_state_peak_payload_bytes.restype = ctypes.c_int64
        cls.library.tqex_group_key_state_select_topn_dense_ids.argtypes = [
            ctypes.POINTER(GroupKeyState),
            ctypes.POINTER(GroupKeyTopNSpec),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_state_select_topn_dense_ids.restype = ctypes.c_int32
        cls.library.tqex_group_key_state_export_dense_keys.argtypes = [
            ctypes.POINTER(GroupKeyState),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_state_export_dense_keys.restype = ctypes.c_int32
        cls.library.tqex_group_key_state_export_dense_strings.argtypes = [
            ctypes.POINTER(GroupKeyState),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_group_key_state_export_dense_strings.restype = ctypes.c_int32
        cls.library.tqex_group_key_state_destroy.argtypes = [ctypes.POINTER(GroupKeyState)]

        cls.library.tqex_filter_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_filter_state_create.argtypes = [
            ctypes.POINTER(FilterClause),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(FilterState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_state_create.restype = ctypes.c_int32
        cls.library.tqex_filter_state_evaluate_batch.argtypes = [
            ctypes.POINTER(FilterState),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_state_evaluate_batch.restype = ctypes.c_int32
        cls.library.tqex_filter_state_destroy.argtypes = [ctypes.POINTER(FilterState)]

        cls.library.tqex_grouped_aggregate_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_grouped_aggregate_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_backend_available.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_create.argtypes = [
            ctypes.POINTER(GroupedAggregateSpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_create.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_gather_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_gather_batch.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedAggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_destroy.argtypes = [ctypes.c_void_p]

        cls.library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_create.restype = ctypes.c_int32
        cls.library.tqex_batch_add_column.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_add_column.restype = ctypes.c_int32
        cls.library.tqex_batch_add_string_column.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_add_string_column.restype = ctypes.c_int32
        cls.library.tqex_batch_attach_dictionary_domain.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
        cls.library.tqex_batch_row_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_row_count.restype = ctypes.c_int64
        cls.library.tqex_batch_column_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_column_count.restype = ctypes.c_int32
        cls.library.tqex_batch_device_index.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_device_index.restype = ctypes.c_int32
        cls.library.tqex_batch_export_selection.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_export_selection.restype = ctypes.c_int32
        cls.library.tqex_batch_reset_selection.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_reset_selection.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

        cls.library.tqex_expression_program_create.argtypes = [
            ctypes.POINTER(ExpressionInstruction),
            ctypes.c_int64,
            ctypes.POINTER(ExpressionOutputSpec),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_expression_program_create.restype = ctypes.c_int32
        cls.library.tqex_expression_program_evaluate_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_expression_program_evaluate_batch.restype = ctypes.c_int32
        cls.library.tqex_expression_program_destroy.argtypes = [ctypes.c_void_p]

    @staticmethod
    def _resolve_library() -> Path:
        env_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        if env_library:
            path = Path(env_library).expanduser().resolve()
            if not path.is_file():
                raise AssertionError(f"LibTorch shared library not found: {path}")
            return path
        if DEFAULT_LIBRARY.is_file():
            return DEFAULT_LIBRARY.resolve()
        raise unittest.SkipTest("LibTorch shared library has not been built")

    def _error_text(self, error_buffer):
        return error_buffer.value.decode("utf-8", errors="replace")

    def _backend_available(self, function, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = function(device_index, error, len(error))
        return available == 1, self._error_text(error)

    def _batch_device_index(self, batch):
        return self.library.tqex_batch_device_index(batch)

    def create_batch(self, row_count, device_index=-1):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, self._error_text(error))
        return batch

    def create_state(self, scalar_type, device_index=-1):
        state = ctypes.POINTER(GroupKeyState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_create(
            scalar_type, device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, self._error_text(error))
        return state

    def create_bounded_state(
        self,
        scalar_type,
        *,
        max_groups,
        max_string_bytes,
        max_live_payload_bytes,
        device_index=-1,
    ):
        state = ctypes.POINTER(GroupKeyState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_create_bounded(
            scalar_type,
            device_index,
            max_groups,
            max_string_bytes,
            max_live_payload_bytes,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        return state

    def try_create_bounded_state(
        self,
        scalar_type,
        *,
        max_groups,
        max_string_bytes,
        max_live_payload_bytes,
        device_index=-1,
    ):
        state = ctypes.POINTER(GroupKeyState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_create_bounded(
            scalar_type,
            device_index,
            max_groups,
            max_string_bytes,
            max_live_payload_bytes,
            ctypes.byref(state),
            error,
            len(error),
        )
        return status, state, self._error_text(error)

    def try_encode(self, state, batch, key_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_encode_batch(
            state, batch, key_slot, ctypes.byref(output_slot), error, len(error)
        )
        return status, output_slot.value, self._error_text(error)

    def add_int64_column(self, batch, values, validity=None):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        value_array = (ctypes.c_int64 * len(values))(*values)
        validity_array = None
        if validity is not None:
            validity_array = (ctypes.c_uint8 * len(validity))(*validity)
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(value_array, ctypes.c_void_p),
            BatchScalarType.INT64,
            validity_array,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        return slot.value

    def add_int32_column(self, batch, values, validity=None):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        value_array = (ctypes.c_int32 * len(values))(*values)
        validity_array = None
        if validity is not None:
            validity_array = (ctypes.c_uint8 * len(validity))(*validity)
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(value_array, ctypes.c_void_p),
            BatchScalarType.INT32,
            validity_array,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        return slot.value

    def add_string_column(self, batch, values, validity=None):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        offset_buffer = [0]
        byte_buffer = bytearray()
        for value in values:
            encoded = value if isinstance(value, bytes) else value.encode("utf-8")
            byte_buffer.extend(encoded)
            offset_buffer.append(len(byte_buffer))
        offsets_array = (ctypes.c_int64 * len(offset_buffer))(*offset_buffer)
        bytes_array = (ctypes.c_uint8 * len(byte_buffer))(*byte_buffer) if byte_buffer else None
        validity_array = None
        if validity is not None:
            validity_array = (ctypes.c_uint8 * len(validity))(*validity)
        status = self.library.tqex_batch_add_string_column(
            batch,
            offsets_array,
            bytes_array,
            len(byte_buffer),
            validity_array,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        return slot.value

    def attach_dictionary_domain(self, batch, slot, codes, domain_id, cardinality):
        code_buffer = (ctypes.c_int32 * len(codes))(*codes)
        domain = DictionaryDomain(
            domain_id,
            cardinality,
            DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1,
        )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_attach_dictionary_domain(
            batch,
            slot,
            code_buffer,
            len(codes),
            ctypes.byref(domain),
            error,
            len(error),
        )
        return status, error.value.decode()

    def apply_selection_from_helper_column(self, batch, selector_slot):
        selector_value = ctypes.c_int32(1)
        clause = FilterClause(
            kind=FilterClauseKind.COMPARE,
            column_index=0,
            compare_kind=FilterCompareKind.EQ,
            scalar_type=BatchScalarType.INT32,
            scalar_value=ctypes.cast(ctypes.pointer(selector_value), ctypes.c_void_p),
            in_values=None,
            in_value_count=0,
            left_index=-1,
            right_index=-1,
        )
        state = ctypes.POINTER(FilterState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_filter_state_create(
            ctypes.byref(clause),
            1,
            0,
            self._batch_device_index(batch),
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        try:
            column_slots = (ctypes.c_int32 * 1)(selector_slot)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_filter_state_evaluate_batch(
                state, batch, column_slots, 1, error, len(error)
            )
            self.assertEqual(status, 0, self._error_text(error))
        finally:
            self.library.tqex_filter_state_destroy(state)

    def export_selection(self, batch):
        row_count = self.library.tqex_batch_row_count(batch)
        row_indices = (ctypes.c_int64 * row_count)()
        row_count_out = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_export_selection(
            batch, row_indices, row_count, ctypes.byref(row_count_out), error, len(error)
        )
        self.assertEqual(status, 0, self._error_text(error))
        return [row_indices[index] for index in range(row_count_out.value)]

    def reset_selection(self, batch):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_reset_selection(batch, error, len(error))
        self.assertEqual(status, 0, self._error_text(error))

    def encode(self, state, batch, key_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_encode_batch(
            state, batch, key_slot, ctypes.byref(output_slot), error, len(error)
        )
        self.assertEqual(status, 0, self._error_text(error))
        return output_slot.value

    def lookup(self, state, batch, key_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_lookup_batch(
            state, batch, key_slot, ctypes.byref(output_slot), error, len(error)
        )
        self.assertEqual(status, 0, self._error_text(error))
        return output_slot.value

    def try_lookup(self, state, batch, key_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_lookup_batch(
            state, batch, key_slot, ctypes.byref(output_slot), error, len(error)
        )
        return status, output_slot.value, self._error_text(error)

    def create_unique_count(self, batch, key_slot, proven_zero_based_maximum=None):
        result = ctypes.POINTER(GroupKeyUniqueCountResult)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        if proven_zero_based_maximum is None:
            status = self.library.tqex_group_key_unique_count_create_batch(
                batch, key_slot, ctypes.byref(result), error, len(error)
            )
        else:
            status = self.library.tqex_group_key_unique_count_create_batch_proven_zero_based_domain(
                batch,
                key_slot,
                proven_zero_based_maximum,
                ctypes.byref(result),
                error,
                len(error),
            )
        self.assertEqual(status, 0, self._error_text(error))
        return result

    def export_unique_count(self, result, start_index=0, capacity=None):
        group_count = self.library.tqex_group_key_unique_count_valid_group_count(
            result
        )
        if capacity is None:
            capacity = group_count - start_index
        keys = (ctypes.c_int64 * max(capacity, 0))()
        counts = (ctypes.c_int64 * max(capacity, 0))()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_unique_count_export(
            result,
            start_index,
            keys if capacity > 0 else None,
            counts if capacity > 0 else None,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        rows = [
            (keys[index], counts[index]) for index in range(max(written.value, 0))
        ]
        return status, rows, written.value, self._error_text(error)

    def export_unique_count_ordered(
        self, result, *, descending, nulls_first, capacity=None
    ):
        valid_group_count = (
            self.library.tqex_group_key_unique_count_valid_group_count(result)
        )
        if capacity is None:
            capacity = valid_group_count + 1
        keys = (ctypes.c_int64 * max(capacity, 0))()
        validity = (ctypes.c_uint8 * max(capacity, 0))()
        counts = (ctypes.c_int64 * max(capacity, 0))()
        written = ctypes.c_int64(-1)
        spec = GroupKeyUniqueCountOrderSpec(
            int(bool(descending)), int(bool(nulls_first))
        )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_unique_count_export_ordered(
            result,
            ctypes.byref(spec),
            keys if capacity > 0 else None,
            validity if capacity > 0 else None,
            counts if capacity > 0 else None,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        rows = [
            (keys[index] if validity[index] else None, counts[index])
            for index in range(max(written.value, 0))
        ]
        return status, rows, written.value, self._error_text(error)

    def export_unique_count_ordered_window(
        self,
        result,
        *,
        descending,
        nulls_first,
        limit,
        offset,
        capacity=None,
    ):
        if capacity is None:
            capacity = limit
        keys = (ctypes.c_int64 * max(capacity, 0))()
        validity = (ctypes.c_uint8 * max(capacity, 0))()
        counts = (ctypes.c_int64 * max(capacity, 0))()
        written = ctypes.c_int64(-1)
        spec = GroupKeyUniqueCountOrderSpec(
            int(bool(descending)), int(bool(nulls_first))
        )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_unique_count_export_ordered_window(
            result,
            ctypes.byref(spec),
            limit,
            offset,
            keys if capacity > 0 else None,
            validity if capacity > 0 else None,
            counts if capacity > 0 else None,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        rows = [
            (keys[index] if validity[index] else None, counts[index])
            for index in range(max(written.value, 0))
        ]
        return status, rows, written.value, self._error_text(error)

    def rows_equal(self, batch, slot, scalar_type, value):
        self.reset_selection(batch)
        scalar_ctype = {
            BatchScalarType.INT32: ctypes.c_int32,
            BatchScalarType.INT64: ctypes.c_int64,
            BatchScalarType.FLOAT32: ctypes.c_float,
            BatchScalarType.FLOAT64: ctypes.c_double,
        }[scalar_type]
        scalar_value = scalar_ctype(value)
        clause = FilterClause(
            kind=FilterClauseKind.COMPARE,
            column_index=0,
            compare_kind=FilterCompareKind.EQ,
            scalar_type=scalar_type,
            scalar_value=ctypes.cast(
                ctypes.pointer(scalar_value), ctypes.c_void_p
            ),
            in_values=None,
            in_value_count=0,
            left_index=-1,
            right_index=-1,
        )
        state = ctypes.POINTER(FilterState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_filter_state_create(
            ctypes.byref(clause),
            1,
            0,
            self._batch_device_index(batch),
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        try:
            slots = (ctypes.c_int32 * 1)(slot)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_filter_state_evaluate_batch(
                state, batch, slots, 1, error, len(error)
            )
            self.assertEqual(status, 0, self._error_text(error))
            return self.export_selection(batch)
        finally:
            self.library.tqex_filter_state_destroy(state)

    def append_date_trunc_minute(self, batch, input_slot):
        instructions = (ExpressionInstruction * 2)(
            ExpressionInstruction(
                ExpressionOpcode.COLUMN,
                ExpressionScalarType.TIMESTAMP,
                0,
                0,
                0,
                0.0,
            ),
            ExpressionInstruction(
                ExpressionOpcode.DATE_TRUNC_MINUTE,
                ExpressionScalarType.TIMESTAMP,
                0,
                0,
                0,
                0.0,
            ),
        )
        outputs = (ExpressionOutputSpec * 1)(
            ExpressionOutputSpec(0, 2, ExpressionScalarType.TIMESTAMP, 0)
        )
        program = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_program_create(
            instructions,
            len(instructions),
            outputs,
            len(outputs),
            ctypes.byref(program),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        try:
            input_slots = (ctypes.c_int32 * 1)(input_slot)
            output_slots = (ctypes.c_int32 * 1)(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_expression_program_evaluate_batch(
                program,
                batch,
                input_slots,
                len(input_slots),
                output_slots,
                len(output_slots),
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error_text(error))
            return int(output_slots[0])
        finally:
            self.library.tqex_expression_program_destroy(program)

    def select_topn_dense_ids(
        self,
        state,
        *,
        descending=False,
        nulls_first=False,
        limit=10,
        offset=0,
        capacity=None,
    ):
        group_count = self.library.tqex_group_key_active_group_count(state)
        expected_count = min(limit, max(group_count - offset, 0)) if limit >= 0 else 0
        if capacity is None:
            capacity = expected_count
        group_ids = (ctypes.c_int64 * max(capacity, 0))()
        written = ctypes.c_int64(-1)
        spec = GroupKeyTopNSpec(
            int(bool(descending)), int(bool(nulls_first)), limit, offset
        )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_select_topn_dense_ids(
            state,
            ctypes.byref(spec),
            group_ids if capacity > 0 else None,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        selected = [group_ids[index] for index in range(max(written.value, 0))]
        return status, selected, written.value, self._error_text(error)

    def export_dense_keys(self, state, start_index=0, capacity=None):
        count = self.library.tqex_group_key_active_group_count(state)
        if capacity is None:
            capacity = count
        if capacity == 0:
            return []
        keys = (ctypes.c_int64 * capacity)()
        keys_written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_export_dense_keys(
            state, start_index, keys, capacity, ctypes.byref(keys_written), error, len(error)
        )
        self.assertEqual(status, 0, self._error_text(error))
        return [keys[index] for index in range(keys_written.value)]

    def export_dense_strings_chunk(self, state, start_index=0, offsets_capacity=8, bytes_capacity=32):
        offsets = (ctypes.c_int64 * offsets_capacity)()
        bytes_buf = (ctypes.c_uint8 * bytes_capacity)()
        offsets_written = ctypes.c_int64(-1)
        bytes_written = ctypes.c_int64(-1)
        null_group_id = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_group_key_state_export_dense_strings(
            state,
            start_index,
            offsets,
            offsets_capacity,
            bytes_buf,
            bytes_capacity,
            ctypes.byref(offsets_written),
            ctypes.byref(bytes_written),
            ctypes.byref(null_group_id),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        payload = bytes(bytes_buf[: bytes_written.value])
        chunk_strings = []
        for index in range(max(offsets_written.value - 1, 0)):
            start = offsets[index]
            end = offsets[index + 1]
            chunk_strings.append(payload[start:end])
        return chunk_strings, null_group_id.value, offsets_written.value, bytes_written.value

    def export_dense_strings(self, state, offsets_capacity=8, bytes_capacity=32):
        count = self.library.tqex_group_key_active_group_count(state)
        start_index = 0
        strings = []
        null_group_id = self.library.tqex_group_key_null_group_id(state)
        current_bytes_capacity = bytes_capacity
        while start_index < count:
            chunk_strings, chunk_null_group_id, offsets_written, bytes_written = self.export_dense_strings_chunk(
                state,
                start_index=start_index,
                offsets_capacity=offsets_capacity,
                bytes_capacity=current_bytes_capacity,
            )
            self.assertEqual(chunk_null_group_id, null_group_id)
            self.assertGreater(offsets_written, 0)
            self.assertGreaterEqual(bytes_written, 0)
            if offsets_written <= 1:
                # The C ABI intentionally never splits a string. Grow the test
                # buffer and retry the same dense id when a long key does not fit.
                current_bytes_capacity = max(current_bytes_capacity * 2, 1)
                self.assertLessEqual(current_bytes_capacity, 1 << 30)
                continue
            strings.extend(chunk_strings)
            start_index += max(offsets_written - 1, 0)
            current_bytes_capacity = bytes_capacity
        return strings, null_group_id

    def run_authoritative_dictionary_group_case(self, device_index):
        state = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=16,
            max_string_bytes=256,
            max_live_payload_bytes=64 * 1024 * 1024,
            device_index=device_index,
        )
        batches = []
        try:
            first = self.create_batch(5, device_index=device_index)
            batches.append(first)
            first_slot = self.add_string_column(
                first,
                [b"z", b"a", b"z", b"", b"m"],
                [1, 1, 1, 0, 1],
            )
            status, error = self.attach_dictionary_domain(
                first, first_slot, [4, 0, 4, 0, 2], 91, 5
            )
            self.assertEqual(status, 0, error)
            first_dense = self.encode(state, first, first_slot)
            first_groups = [
                self.rows_equal(first, first_dense, BatchScalarType.INT64, group)
                for group in range(4)
            ]

            second = self.create_batch(4, device_index=device_index)
            batches.append(second)
            second_slot = self.add_string_column(
                second,
                [b"b", b"a", b"m", b""],
                [1, 1, 1, 0],
            )
            status, error = self.attach_dictionary_domain(
                second, second_slot, [1, 0, 2, 0], 91, 5
            )
            self.assertEqual(status, 0, error)
            second_dense = self.encode(state, second, second_slot)
            second_groups = [
                self.rows_equal(second, second_dense, BatchScalarType.INT64, group)
                for group in range(5)
            ]
            strings, null_group = self.export_dense_strings(
                state, offsets_capacity=8, bytes_capacity=64
            )
            return {
                "first_groups": first_groups,
                "second_groups": second_groups,
                "strings": strings,
                "null_group": null_group,
                "count": self.library.tqex_group_key_active_group_count(state),
            }
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def assert_authoritative_dictionary_large_representative_budget(self, device_index):
        values = [b"a" * (600 * 1024), b"b" * (600 * 1024)]

        def make_batch():
            batch = self.create_batch(2, device_index=device_index)
            slot = self.add_string_column(batch, values)
            status, error = self.attach_dictionary_domain(
                batch, slot, [0, 1], 700, 2
            )
            self.assertEqual(status, 0, error)
            return batch, slot

        probe = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=2,
            max_string_bytes=sum(map(len, values)),
            max_live_payload_bytes=1 << 40,
            device_index=device_index,
        )
        probe_batch, probe_slot = make_batch()
        try:
            self.encode(probe, probe_batch, probe_slot)
            required = self.library.tqex_group_key_state_peak_payload_bytes(
                probe
            )
        finally:
            self.library.tqex_batch_destroy(probe_batch)
            self.library.tqex_group_key_state_destroy(probe)

        exact = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=2,
            max_string_bytes=sum(map(len, values)),
            max_live_payload_bytes=required,
            device_index=device_index,
        )
        exact_batch, exact_slot = make_batch()
        try:
            self.encode(exact, exact_batch, exact_slot)
            self.assertEqual(
                self.library.tqex_group_key_state_peak_payload_bytes(exact),
                required,
            )
            self.assertEqual(
                self.export_dense_strings(
                    exact, offsets_capacity=4,
                    bytes_capacity=sum(map(len, values))
                )[0],
                values,
            )
        finally:
            self.library.tqex_batch_destroy(exact_batch)
            self.library.tqex_group_key_state_destroy(exact)

        tight = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=2,
            max_string_bytes=sum(map(len, values)),
            max_live_payload_bytes=required - 1,
            device_index=device_index,
        )
        tight_batch, tight_slot = make_batch()
        try:
            status, output_slot, error = self.try_encode(
                tight, tight_batch, tight_slot
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn(str(required), error)
            self.assertIn(str(required - 1), error)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(tight), 0
            )
        finally:
            self.library.tqex_batch_destroy(tight_batch)
            self.library.tqex_group_key_state_destroy(tight)

    def assert_authoritative_dictionary_cross_morsel_growth_budget(self, device_index):
        first_values = [f"k{index:02d}".encode() for index in range(15)]
        growth_values = [b"x" * (600 * 1024), b"y" * (600 * 1024)]
        all_bytes = sum(map(len, first_values + growth_values))

        def make_state(max_live):
            return self.create_bounded_state(
                BatchScalarType.STRING,
                max_groups=17,
                max_string_bytes=all_bytes,
                max_live_payload_bytes=max_live,
                device_index=device_index,
            )

        def make_batch(values, codes):
            batch = self.create_batch(len(values), device_index=device_index)
            slot = self.add_string_column(batch, values)
            status, error = self.attach_dictionary_domain(
                batch, slot, codes, 701, 17
            )
            self.assertEqual(status, 0, error)
            return batch, slot

        def encode_first(state):
            batch, slot = make_batch(first_values, list(range(15)))
            try:
                self.encode(state, batch, slot)
            finally:
                self.library.tqex_batch_destroy(batch)

        def encode_growth(state, expect_success):
            batch, slot = make_batch(growth_values, [15, 16])
            try:
                if expect_success:
                    self.encode(state, batch, slot)
                    return 0, ""
                status, output_slot, error = self.try_encode(state, batch, slot)
                self.assertEqual(output_slot, -1)
                return status, error
            finally:
                self.library.tqex_batch_destroy(batch)

        probe = make_state(1 << 40)
        try:
            encode_first(probe)
            encode_growth(probe, True)
            required = self.library.tqex_group_key_state_peak_payload_bytes(
                probe
            )
        finally:
            self.library.tqex_group_key_state_destroy(probe)

        exact = make_state(required)
        try:
            encode_first(exact)
            encode_growth(exact, True)
            self.assertEqual(
                self.library.tqex_group_key_state_peak_payload_bytes(exact),
                required,
            )
            self.assertEqual(
                self.export_dense_strings(
                    exact,
                    offsets_capacity=19,
                    bytes_capacity=all_bytes,
                )[0],
                first_values + growth_values,
            )
        finally:
            self.library.tqex_group_key_state_destroy(exact)

        tight = make_state(required - 1)
        try:
            encode_first(tight)
            before = self.export_dense_strings(
                tight, offsets_capacity=17, bytes_capacity=128
            )[0]
            status, error = encode_growth(tight, False)
            self.assertNotEqual(status, 0)
            self.assertIn(str(required), error)
            self.assertIn(str(required - 1), error)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(tight), 15
            )
            self.assertEqual(
                self.export_dense_strings(
                    tight, offsets_capacity=17, bytes_capacity=128
                )[0],
                before,
            )
        finally:
            self.library.tqex_group_key_state_destroy(tight)

    def create_count_state(self, group_count, device_index=-1):
        specs = (GroupedAggregateSpec * 1)(
            GroupedAggregateSpec(GroupedAggregateKind.COUNT_STAR, BatchScalarType.INT32, -1)
        )
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_create(
            specs,
            1,
            group_count,
            BatchScalarType.INT64,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        return state

    def update_count_state(self, state, batch, group_id_slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_update_batch(
            state, -1, batch, group_id_slot, -1, error, len(error)
        )
        self.assertEqual(status, 0, self._error_text(error))

    def finalize_count_state(self, state, group_count):
        results = (GroupedAggregateResult * group_count)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_finalize(
            state, results, group_count, error, len(error)
        )
        self.assertEqual(status, 0, self._error_text(error))
        counts = []
        for index in range(group_count):
            result = results[index]
            self.assertEqual(result.status, 0, result.error.decode("utf-8", errors="replace"))
            self.assertEqual(result.spec_index, 0)
            self.assertEqual(result.group_index, index)
            counts.append(result.int64_value)
        return counts

    def create_min_avg_state(self, group_count, device_index):
        specs = (GroupedAggregateSpec * 2)(
            GroupedAggregateSpec(
                GroupedAggregateKind.MIN, BatchScalarType.INT64, 0
            ),
            GroupedAggregateSpec(
                GroupedAggregateKind.AVG, BatchScalarType.INT64, 0
            ),
        )
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_create(
            specs,
            2,
            group_count,
            BatchScalarType.INT64,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        update = self.create_batch(6, device_index=device_index)
        try:
            group_slot = self.add_int64_column(update, [0, 0, 1, 1, 2, 2])
            data_slot = self.add_int64_column(
                update, [8, 4, 10, 20, 90, 100], [1, 1, 1, 1, 0, 0]
            )
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state,
                0,
                update,
                group_slot,
                data_slot,
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error_text(error))
        finally:
            self.library.tqex_batch_destroy(update)
        return state

    def gather(self, state, aggregate_index, batch, group_id_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_gather_batch(
            state,
            aggregate_index,
            batch,
            group_id_slot,
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error_text(error))
        return output_slot.value

    def run_case(self, device_index, scalar_type, morsels):
        batch_records = []
        state = None
        try:
            state = self.create_state(scalar_type, device_index=device_index)
            dense_key_history = []
            selection_history = []

            for values, validity, selector_values in morsels:
                batch = self.create_batch(len(values), device_index=device_index)
                key_slot = (
                    self.add_int32_column(batch, values, validity)
                    if scalar_type == BatchScalarType.INT32
                    else self.add_int64_column(batch, values, validity)
                )
                selector_slot = self.add_int32_column(batch, selector_values)
                self.apply_selection_from_helper_column(batch, selector_slot)
                selection_history.append(self.export_selection(batch))
                encoded_slot = self.encode(state, batch, key_slot)
                self.assertEqual(encoded_slot, 2)
                dense_key_history.append(self.export_dense_keys(state))
                batch_records.append((batch, encoded_slot))

            group_count = self.library.tqex_group_key_active_group_count(state)
            count_state = self.create_count_state(group_count, device_index=device_index)
            try:
                for batch, encoded_slot in batch_records:
                    self.update_count_state(count_state, batch, encoded_slot)
                counts = self.finalize_count_state(count_state, group_count)
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(count_state)

            return {
                "dense_key_history": dense_key_history,
                "selection_history": selection_history,
                "counts": counts,
                "group_count": group_count,
                "null_group_id": self.library.tqex_group_key_null_group_id(state),
            }
        finally:
            for batch, _ in batch_records:
                self.library.tqex_batch_destroy(batch)
            if state:
                self.library.tqex_group_key_state_destroy(state)

    def run_numeric_lookup_case(self, device_index, scalar_type):
        state = self.create_state(scalar_type, device_index=device_index)
        build = self.create_batch(4, device_index=device_index)
        probe = self.create_batch(5, device_index=device_index)
        try:
            build_slot = (
                self.add_int32_column(build, [10, 20, 30, 0], [1, 1, 1, 0])
                if scalar_type == BatchScalarType.INT32
                else self.add_int64_column(build, [10, 20, 30, 0], [1, 1, 1, 0])
            )
            self.encode(state, build, build_slot)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 4
            )
            probe_slot = (
                self.add_int32_column(
                    probe, [20, 99, 0, 10, 30], [1, 1, 0, 1, 1]
                )
                if scalar_type == BatchScalarType.INT32
                else self.add_int64_column(
                    probe, [20, 99, 0, 10, 30], [1, 1, 0, 1, 1]
                )
            )
            output_slot = self.lookup(state, probe, probe_slot)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 4
            )
            lookup = {
                dense_id: self.rows_equal(
                    probe, output_slot, BatchScalarType.INT64, dense_id
                )
                for dense_id in (0, 1, 2, 3)
            }
            grouped = self.create_min_avg_state(4, device_index)
            try:
                self.reset_selection(probe)
                min_slot = self.gather(grouped, 0, probe, output_slot)
                self.reset_selection(probe)
                avg_slot = self.gather(grouped, 1, probe, output_slot)
                gathered = {
                    "min_0": self.rows_equal(
                        probe, min_slot, BatchScalarType.INT64, 0
                    ),
                    "min_4": self.rows_equal(
                        probe, min_slot, BatchScalarType.INT64, 4
                    ),
                    "min_10": self.rows_equal(
                        probe, min_slot, BatchScalarType.INT64, 10
                    ),
                    "avg_6": self.rows_equal(
                        probe, avg_slot, BatchScalarType.FLOAT64, 6.0
                    ),
                    "avg_15": self.rows_equal(
                        probe, avg_slot, BatchScalarType.FLOAT64, 15.0
                    ),
                    "avg_0": self.rows_equal(
                        probe, avg_slot, BatchScalarType.FLOAT64, 0.0
                    ),
                }
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(grouped)
            return {"lookup": lookup, "gathered": gathered}
        finally:
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_group_key_state_destroy(state)

    def run_string_case(self, device_index, morsels):
        batch_records = []
        state = None
        try:
            state = self.create_state(BatchScalarType.STRING, device_index=device_index)
            dense_string_history = []
            selection_history = []

            for values, validity, selector_values in morsels:
                batch = self.create_batch(len(values), device_index=device_index)
                key_slot = self.add_string_column(batch, values, validity)
                selector_slot = self.add_int32_column(batch, selector_values)
                self.apply_selection_from_helper_column(batch, selector_slot)
                selection_history.append(self.export_selection(batch))
                encoded_slot = self.encode(state, batch, key_slot)
                self.assertEqual(encoded_slot, 2)
                dense_string_history.append(self.export_dense_strings(state, offsets_capacity=6, bytes_capacity=64)[0])
                batch_records.append((batch, encoded_slot))

            group_count = self.library.tqex_group_key_active_group_count(state)
            count_state = self.create_count_state(group_count, device_index=device_index)
            try:
                for batch, encoded_slot in batch_records:
                    self.update_count_state(count_state, batch, encoded_slot)
                counts = self.finalize_count_state(count_state, group_count)
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(count_state)

            return {
                "dense_string_history": dense_string_history,
                "selection_history": selection_history,
                "counts": counts,
                "group_count": group_count,
                "null_group_id": self.library.tqex_group_key_null_group_id(state),
                "exported_strings": self.export_dense_strings(state, offsets_capacity=6, bytes_capacity=64)[0],
            }
        finally:
            for batch, _ in batch_records:
                self.library.tqex_batch_destroy(batch)
            if state:
                self.library.tqex_group_key_state_destroy(state)

    @staticmethod
    def expected_from_morsels(morsels):
        # Matches EncodeNumericResident: each morsel assigns newly discovered
        # non-null keys in ascending value order, followed by the NULL group
        # (if first seen in this morsel).
        dense_keys = []
        dense_counts = []
        null_group_id = None
        value_to_group = {}
        selection_history = []

        for values, validity, selector_values in morsels:
            selected_rows = [index for index, selected in enumerate(selector_values) if selected]
            selection_history.append(selected_rows)
            new_valid_values = sorted(
                {
                    value
                    for value, valid, selected in zip(values, validity, selector_values)
                    if selected and valid and value not in value_to_group
                }
            )
            for value in new_valid_values:
                value_to_group[value] = len(dense_keys)
                dense_keys.append(value)
                dense_counts.append(0)
            has_selected_null = any(
                selected and not valid
                for valid, selected in zip(validity, selector_values)
            )
            if has_selected_null and null_group_id is None:
                null_group_id = len(dense_keys)
                dense_keys.append(0)
                dense_counts.append(0)
            for value, valid, selected in zip(values, validity, selector_values):
                if not selected:
                    continue
                if not valid:
                    dense_counts[null_group_id] += 1
                else:
                    dense_counts[value_to_group[value]] += 1

        return dense_keys, dense_counts, selection_history, -1 if null_group_id is None else null_group_id

    @staticmethod
    def expected_string_from_morsels(morsels):
        dense_strings = []
        dense_counts = []
        null_group_id = None
        value_to_group = {}
        selection_history = []

        for values, validity, selector_values in morsels:
            selected_rows = [index for index, selected in enumerate(selector_values) if selected]
            selection_history.append(selected_rows)
            for value, valid, selected in zip(values, validity, selector_values):
                if not selected:
                    continue
                if not valid:
                    if null_group_id is None:
                        null_group_id = len(dense_strings)
                        dense_strings.append(b"")
                        dense_counts.append(0)
                    dense_counts[null_group_id] += 1
                    continue
                key = value.encode("utf-8") if isinstance(value, str) else value
                if key not in value_to_group:
                    value_to_group[key] = len(dense_strings)
                    dense_strings.append(key)
                    dense_counts.append(0)
                dense_counts[value_to_group[key]] += 1

        return dense_strings, dense_counts, selection_history, -1 if null_group_id is None else null_group_id

    def test_backend_version_and_cpu_probe(self):
        self.assertEqual(self.library.tqex_group_key_c_api_version(), 10)
        self.assertEqual(self.library.tqex_filter_c_api_version(), 2)
        self.assertEqual(self.library.tqex_grouped_aggregate_c_api_version(), 13)
        self.assertEqual(self.library.tqex_group_key_null_group_id(None), -1)

        available, error = self._backend_available(self.library.tqex_group_key_backend_available, -1)
        self.assertTrue(available, error)
        available, error = self._backend_available(self.library.tqex_grouped_aggregate_backend_available, -1)
        self.assertTrue(available, error)

    def test_unique_count_cpu_keeps_sorted_valid_groups_and_separate_null_count(self):
        batch = self.create_batch(7)
        result = None
        try:
            key_slot = self.add_int64_column(
                batch,
                [7, 3, 7, 9, -2, 3, 100],
                [1, 1, 0, 1, 1, 1, 0],
            )
            selector_slot = self.add_int32_column(batch, [1, 1, 1, 0, 1, 1, 1])
            self.apply_selection_from_helper_column(batch, selector_slot)

            result = self.create_unique_count(batch, key_slot)
            self.assertEqual(
                self.library.tqex_group_key_unique_count_valid_group_count(result), 3
            )
            self.assertEqual(
                self.library.tqex_group_key_unique_count_has_null(result), 1
            )
            self.assertEqual(
                self.library.tqex_group_key_unique_count_null_count(result), 2
            )

            status, first, written, error = self.export_unique_count(
                result, start_index=0, capacity=2
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 2)
            self.assertEqual(first, [(-2, 1), (3, 2)])
            status, second, written, error = self.export_unique_count(
                result, start_index=2, capacity=2
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 1)
            self.assertEqual(second, [(7, 1)])
        finally:
            self.library.tqex_group_key_unique_count_destroy(result)
            self.library.tqex_batch_destroy(batch)

    def test_unique_count_cpu_int32_preserves_signed_extremes(self):
        batch = self.create_batch(7)
        result = None
        try:
            key_slot = self.add_int32_column(
                batch,
                [-(2**31), 5, 2**31 - 1, 5, -(2**31), 0, 99],
                [1, 1, 1, 1, 1, 1, 0],
            )
            result = self.create_unique_count(batch, key_slot)
            status, rows, written, error = self.export_unique_count(result)
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 4)
            self.assertEqual(
                rows,
                [(-(2**31), 2), (0, 1), (5, 2), (2**31 - 1, 1)],
            )
            self.assertEqual(
                self.library.tqex_group_key_unique_count_has_null(result), 1
            )
            self.assertEqual(
                self.library.tqex_group_key_unique_count_null_count(result), 1
            )
        finally:
            self.library.tqex_group_key_unique_count_destroy(result)
            self.library.tqex_batch_destroy(batch)

    def test_unique_count_cpu_proven_zero_based_domain_matches_generic_dense_path(self):
        batch = self.create_batch(5000)
        generic = None
        proven = None
        try:
            key_slot = self.add_int32_column(
                batch, [index % 5 for index in range(5000)]
            )
            generic = self.create_unique_count(batch, key_slot)
            proven = self.create_unique_count(
                batch, key_slot, proven_zero_based_maximum=255
            )
            expected = [(0, 1000), (1, 1000), (2, 1000), (3, 1000), (4, 1000)]
            for result in (generic, proven):
                status, rows, written, error = self.export_unique_count(result)
                self.assertEqual(status, 0, error)
                self.assertEqual(written, 5)
                self.assertEqual(rows, expected)
                self.assertEqual(
                    self.library.tqex_group_key_unique_count_has_null(result), 0
                )
        finally:
            self.library.tqex_group_key_unique_count_destroy(generic)
            self.library.tqex_group_key_unique_count_destroy(proven)
            self.library.tqex_batch_destroy(batch)

    def test_unique_count_ordered_cpu_supports_count_direction_ties_and_null(self):
        batch = self.create_batch(12)
        result = None
        try:
            key_slot = self.add_int32_column(
                batch,
                [5, 5, 5, 1, 1, 9, 9, 4, 0, 0, 77, 88],
                [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1],
            )
            selector_slot = self.add_int32_column(
                batch, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
            )
            self.apply_selection_from_helper_column(batch, selector_slot)
            result = self.create_unique_count(batch, key_slot)

            status, rows, written, error = self.export_unique_count_ordered(
                result, descending=True, nulls_first=False
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 5)
            self.assertEqual(rows, [(5, 3), (1, 2), (9, 2), (None, 2), (4, 1)])

            status, rows, written, error = self.export_unique_count_ordered(
                result, descending=False, nulls_first=True
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 5)
            self.assertEqual(rows, [(4, 1), (None, 2), (1, 2), (9, 2), (5, 3)])

            status, rows, written, error = self.export_unique_count_ordered(
                result, descending=True, nulls_first=False, capacity=4
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertEqual(rows, [])
            self.assertIn("capacity", error)
        finally:
            self.library.tqex_group_key_unique_count_destroy(result)
            self.library.tqex_batch_destroy(batch)

    def test_unique_count_ordered_window_cpu_applies_offset_before_host_export(self):
        batch = self.create_batch(12)
        result = None
        try:
            key_slot = self.add_int32_column(
                batch,
                [5, 5, 5, 1, 1, 9, 9, 4, 0, 0, 77, 88],
                [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1],
            )
            selector_slot = self.add_int32_column(
                batch, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
            )
            self.apply_selection_from_helper_column(batch, selector_slot)
            result = self.create_unique_count(batch, key_slot)

            status, rows, written, error = self.export_unique_count_ordered_window(
                result,
                descending=True,
                nulls_first=False,
                limit=2,
                offset=1,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 2)
            self.assertEqual(rows, [(1, 2), (9, 2)])

            status, rows, written, error = self.export_unique_count_ordered_window(
                result,
                descending=False,
                nulls_first=True,
                limit=3,
                offset=1,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 3)
            self.assertEqual(rows, [(None, 2), (1, 2), (9, 2)])

            status, rows, written, error = self.export_unique_count_ordered_window(
                result,
                descending=True,
                nulls_first=False,
                limit=2,
                offset=99,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 0)
            self.assertEqual(rows, [])

            status, rows, written, error = self.export_unique_count_ordered_window(
                result,
                descending=True,
                nulls_first=False,
                limit=2,
                offset=0,
                capacity=1,
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertEqual(rows, [])
            self.assertIn("capacity", error)
        finally:
            self.library.tqex_group_key_unique_count_destroy(result)
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(
        os.environ.get("TQEX_RUN_MICROBENCHMARKS") == "1",
        "set TQEX_RUN_MICROBENCHMARKS=1 to run the 1M resident microbenchmark",
    )
    def test_unique_count_ordered_1m_microbenchmark_beats_encoder_plus_count_pipeline(self):
        device_index = int(
            os.environ.get("TQEX_TEST_GROUP_KEY_UNIQUE_COUNT_DEVICE", "-1")
        )
        if device_index >= 0 and not torch.cuda.is_available():
            self.skipTest("CUDA is not available in this environment")
        row_count = 1_000_000
        batch = self.create_batch(row_count, device_index=device_index)
        try:
            key_slot = self.add_int32_column(
                batch, [index % 256 for index in range(row_count)]
            )
            ordered_keys = (ctypes.c_int64 * 256)()
            ordered_validity = (ctypes.c_uint8 * 256)()
            ordered_counts = (ctypes.c_int64 * 256)()
            ordered_written = ctypes.c_int64(-1)
            ordered_spec = GroupKeyUniqueCountOrderSpec(1, 0)

            def synchronize():
                if device_index >= 0:
                    torch.cuda.synchronize(device_index)

            def run_unique_count(proven_zero_based_maximum):
                synchronize()
                started = time.perf_counter()
                result = self.create_unique_count(
                    batch,
                    key_slot,
                    proven_zero_based_maximum=proven_zero_based_maximum,
                )
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_group_key_unique_count_export_ordered(
                    result,
                    ctypes.byref(ordered_spec),
                    ordered_keys,
                    ordered_validity,
                    ordered_counts,
                    len(ordered_keys),
                    ctypes.byref(ordered_written),
                    error,
                    len(error),
                )
                self.assertEqual(status, 0, self._error_text(error))
                self.assertEqual(ordered_written.value, 256)
                synchronize()
                elapsed = time.perf_counter() - started
                self.library.tqex_group_key_unique_count_destroy(result)
                return elapsed

            def run_legacy_pipeline():
                synchronize()
                started = time.perf_counter()
                state = self.create_state(
                    BatchScalarType.INT32, device_index=device_index
                )
                count_state = None
                try:
                    encoded_slot = self.encode(state, batch, key_slot)
                    group_count = self.library.tqex_group_key_active_group_count(state)
                    count_state = self.create_count_state(
                        group_count, device_index=device_index
                    )
                    self.update_count_state(count_state, batch, encoded_slot)
                    synchronize()
                    return time.perf_counter() - started
                finally:
                    if count_state:
                        self.library.tqex_grouped_aggregate_state_destroy(count_state)
                    self.library.tqex_group_key_state_destroy(state)

            run_unique_count(None)
            run_unique_count(255)
            run_legacy_pipeline()
            generic_seconds = []
            hinted_seconds = []
            legacy_seconds = []
            for iteration in range(5):
                if iteration % 2 == 0:
                    hinted_seconds.append(run_unique_count(255))
                    generic_seconds.append(run_unique_count(None))
                    legacy_seconds.append(run_legacy_pipeline())
                else:
                    legacy_seconds.append(run_legacy_pipeline())
                    generic_seconds.append(run_unique_count(None))
                    hinted_seconds.append(run_unique_count(255))
            generic_median = statistics.median(generic_seconds)
            hinted_median = statistics.median(hinted_seconds)
            legacy_median = statistics.median(legacy_seconds)
            print(
                "unique-count-1m "
                f"device={device_index} hinted_ms={hinted_median * 1000:.3f} "
                f"generic_ms={generic_median * 1000:.3f} "
                f"legacy_ms={legacy_median * 1000:.3f} "
                f"hint_vs_generic={generic_median / hinted_median:.3f}x "
                f"speedup={legacy_median / hinted_median:.3f}x"
            )
            self.assertLess(hinted_median, legacy_median)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_numeric_lookup_cpu_present_absent_and_null(self):
        for scalar_type in (BatchScalarType.INT32, BatchScalarType.INT64):
            with self.subTest(scalar_type=scalar_type):
                self.assertEqual(
                    self.run_numeric_lookup_case(-1, scalar_type),
                    {
                        "lookup": {0: [3], 1: [0], 2: [4], 3: []},
                        "gathered": {
                            "min_0": [],
                            "min_4": [3],
                            "min_10": [0],
                            "avg_6": [3],
                            "avg_15": [0],
                            "avg_0": [],
                        },
                    },
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_numeric_lookup_cuda_matches_cpu(self):
        cpu = self.run_numeric_lookup_case(-1, BatchScalarType.INT64)
        cuda = self.run_numeric_lookup_case(0, BatchScalarType.INT64)
        self.assertEqual(cuda, cpu)

    def _run_fixed_shape_lookup_selection_case(self, device_index):
        state = self.create_state(
            BatchScalarType.INT64, device_index=device_index
        )
        build = self.create_batch(2, device_index=device_index)
        probe = self.create_batch(4, device_index=device_index)
        try:
            build_slot = self.add_int64_column(build, [10, 20])
            self.encode(state, build, build_slot)

            probe_slot = self.add_int64_column(
                probe, [10, 20, 99, 10], [1, 1, 1, 0]
            )
            selector_slot = self.add_int32_column(probe, [1, 0, 1, 1])
            self.apply_selection_from_helper_column(probe, selector_slot)
            output_slot = self.lookup(state, probe, probe_slot)
            return {
                "dense_0": self.rows_equal(
                    probe, output_slot, BatchScalarType.INT64, 0
                ),
                "dense_1": self.rows_equal(
                    probe, output_slot, BatchScalarType.INT64, 1
                ),
                "groups": self.library.tqex_group_key_active_group_count(
                    state
                ),
            }
        finally:
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_group_key_state_destroy(state)

    def test_numeric_lookup_preserves_selection_validity_without_compaction_cpu(self):
        self.assertEqual(
            self._run_fixed_shape_lookup_selection_case(-1),
            {"dense_0": [0], "dense_1": [], "groups": 2},
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_numeric_lookup_fixed_shape_selection_cuda_matches_cpu(self):
        self.assertEqual(
            self._run_fixed_shape_lookup_selection_case(0),
            self._run_fixed_shape_lookup_selection_case(-1),
        )

    def test_numeric_lookup_source_keeps_full_batch_shape_on_device(self):
        source = (
            PROJECT_ROOT / "native" / "src" / "tqex_group_key_c_api.cpp"
        ).read_text(encoding="utf-8")
        lookup = source[
            source.index("std::pair<at::Tensor, at::Tensor> LookupNumericResident") :
            source.index("struct ResidentStringBuffer")
        ]
        self.assertNotIn("SelectRows(", lookup)
        self.assertNotIn(".nonzero(", lookup)
        self.assertNotIn(".item<", lookup)
        self.assertIn("at::where", lookup)

    def test_numeric_lookup_and_gather_reject_malformed_contracts(self):
        state = self.create_state(BatchScalarType.STRING, device_index=-1)
        batch = self.create_batch(1, device_index=-1)
        try:
            slot = self.add_string_column(batch, [b"x"], [1])
            before_columns = self.library.tqex_batch_column_count(batch)
            status, output_slot, error = self.try_lookup(state, batch, slot)
            self.assertEqual(status, 1)
            self.assertEqual(output_slot, -1)
            self.assertIn("INT32/INT64", error)
            self.assertEqual(
                self.library.tqex_batch_column_count(batch), before_columns
            )
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 0
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

        spec = (GroupedAggregateSpec * 1)(
            GroupedAggregateSpec(
                GroupedAggregateKind.SUM, BatchScalarType.INT64, 0
            )
        )
        grouped = ctypes.c_void_p()
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_create(
            spec,
            1,
            1,
            BatchScalarType.INT64,
            -1,
            ctypes.byref(grouped),
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, self._error_text(error_buffer))
        batch = self.create_batch(1, device_index=-1)
        try:
            group_slot = self.add_int64_column(batch, [0])
            before_columns = self.library.tqex_batch_column_count(batch)
            output_slot = ctypes.c_int32(-1)
            error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_gather_batch(
                grouped,
                0,
                batch,
                group_slot,
                ctypes.byref(output_slot),
                error_buffer,
                len(error_buffer),
            )
            self.assertEqual(status, 1)
            self.assertEqual(output_slot.value, -1)
            self.assertIn("MIN(INT64)", self._error_text(error_buffer))
            self.assertEqual(
                self.library.tqex_batch_column_count(batch), before_columns
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(grouped)

    def test_numeric_payload_accessors_record_successful_persistent_publication(self):
        state = self.create_state(BatchScalarType.INT64, device_index=-1)
        batch = self.create_batch(3, device_index=-1)
        try:
            self.assertEqual(
                self.library.tqex_group_key_state_current_payload_bytes(state), 0
            )
            self.assertEqual(
                self.library.tqex_group_key_state_peak_payload_bytes(state), 0
            )
            key_slot = self.add_int64_column(batch, [30, 10, 20], [1, 1, 1])
            self.encode(state, batch, key_slot)
            # Three resident INT64 tensors each own three values: discovery
            # arena, sorted lookup values, and sorted dense ids.
            self.assertEqual(
                self.library.tqex_group_key_state_current_payload_bytes(state), 72
            )
            self.assertEqual(
                self.library.tqex_group_key_state_peak_payload_bytes(state), 72
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_bounded_numeric_live_and_group_limits_fail_before_publication(self):
        rejected_live = self.create_bounded_state(
            BatchScalarType.INT64,
            max_groups=2,
            max_string_bytes=0,
            max_live_payload_bytes=2303,
        )
        rejected_batch = self.create_batch(2, device_index=-1)
        try:
            rejected_slot = self.add_int64_column(rejected_batch, [7, 8])
            status, output_slot, error = self.try_encode(
                rejected_live, rejected_batch, rejected_slot
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("numeric encode", error)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(rejected_live), 0
            )
        finally:
            self.library.tqex_batch_destroy(rejected_batch)
            self.library.tqex_group_key_state_destroy(rejected_live)

        state = self.create_bounded_state(
            BatchScalarType.INT64,
            max_groups=2,
            max_string_bytes=0,
            max_live_payload_bytes=2304,
        )
        batches = []
        try:
            initial = self.create_batch(2, device_index=-1)
            initial_slot = self.add_int64_column(initial, [7, 8])
            self.encode(state, initial, initial_slot)
            batches.append(initial)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 2
            )
            self.assertEqual(self.export_dense_keys(state), [7, 8])

            rejected = self.create_batch(1, device_index=-1)
            rejected_slot = self.add_int64_column(rejected, [9])
            status, output_slot, error = self.try_encode(
                state, rejected, rejected_slot
            )
            batches.append(rejected)
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("max_groups", error)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 2
            )
            self.assertEqual(self.export_dense_keys(state), [7, 8])

            reusable = self.create_batch(1, device_index=-1)
            reusable_slot = self.add_int64_column(reusable, [7])
            self.encode(state, reusable, reusable_slot)
            batches.append(reusable)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 2
            )
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_bounded_string_create_accounts_for_zero_row_arena_sentinel_and_old_create_works(self):
        old_state = self.create_state(BatchScalarType.STRING, device_index=-1)
        self.library.tqex_group_key_state_destroy(old_state)

        status, rejected, error = self.try_create_bounded_state(
            BatchScalarType.STRING,
            max_groups=0,
            max_string_bytes=0,
            max_live_payload_bytes=191,
        )
        self.assertNotEqual(status, 0)
        self.assertFalse(bool(rejected))
        self.assertIn("live payload", error)

        state = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=0,
            max_string_bytes=0,
            max_live_payload_bytes=192,
        )
        batch = self.create_batch(0, device_index=-1)
        try:
            key_slot = self.add_string_column(batch, [])
            self.encode(state, batch, key_slot)
            status, selected, written, error = self.select_topn_dense_ids(
                state, limit=0, offset=0, capacity=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([], 0))
            self.assertEqual(self.library.tqex_group_key_active_group_count(state), 0)
            self.assertEqual(
                self.library.tqex_group_key_state_current_payload_bytes(state), 192
            )
            self.assertEqual(
                self.library.tqex_group_key_state_peak_payload_bytes(state), 192
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_bounded_string_max_groups_rejects_before_mutation_and_state_is_reusable(self):
        state = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=2,
            max_string_bytes=1024,
            max_live_payload_bytes=1 << 40,
        )
        batches = []
        try:
            initial = self.create_batch(2, device_index=-1)
            initial_slot = self.add_string_column(initial, [b"alpha", b"beta"])
            self.encode(state, initial, initial_slot)
            batches.append(initial)
            self.assertEqual(self.library.tqex_group_key_active_group_count(state), 2)

            rejected = self.create_batch(1, device_index=-1)
            rejected_slot = self.add_string_column(rejected, [b"gamma"])
            status, output_slot, error = self.try_encode(state, rejected, rejected_slot)
            batches.append(rejected)
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("max_groups", error)
            self.assertEqual(self.library.tqex_group_key_active_group_count(state), 2)
            self.assertEqual(self.export_dense_strings(state)[0], [b"alpha", b"beta"])

            reusable = self.create_batch(1, device_index=-1)
            reusable_slot = self.add_string_column(reusable, [b"alpha"])
            self.encode(state, reusable, reusable_slot)
            batches.append(reusable)
            self.assertEqual(self.library.tqex_group_key_active_group_count(state), 2)
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_bounded_string_byte_equality_succeeds_and_next_byte_is_recoverable(self):
        left = b"l" * 257
        right = b"r" * 263
        byte_limit = len(left) + len(right)
        state = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=3,
            max_string_bytes=byte_limit,
            max_live_payload_bytes=1 << 42,
        )
        batches = []
        try:
            initial = self.create_batch(2, device_index=-1)
            initial_slot = self.add_string_column(initial, [left, right])
            self.encode(state, initial, initial_slot)
            batches.append(initial)
            self.assertEqual(self.export_dense_strings(state)[0], [left, right])

            rejected = self.create_batch(1, device_index=-1)
            rejected_slot = self.add_string_column(rejected, [b"x"])
            status, _, error = self.try_encode(state, rejected, rejected_slot)
            batches.append(rejected)
            self.assertNotEqual(status, 0)
            self.assertIn("max_string_bytes", error)
            self.assertEqual(self.library.tqex_group_key_active_group_count(state), 2)

            duplicate = self.create_batch(2, device_index=-1)
            duplicate_slot = self.add_string_column(duplicate, [right, left])
            self.encode(state, duplicate, duplicate_slot)
            batches.append(duplicate)
            self.assertEqual(self.export_dense_strings(state)[0], [left, right])
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_bounded_long_string_encode_and_topn_live_preflights_are_exactly_enforced(self):
        values = [b"shared-prefix-" + b"a" * 4096, b"shared-prefix-" + b"b" * 4096]
        probe = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=2,
            max_string_bytes=sum(map(len, values)),
            max_live_payload_bytes=1 << 50,
        )
        probe_batch = self.create_batch(2, device_index=-1)
        try:
            probe_slot = self.add_string_column(probe_batch, values)
            self.encode(probe, probe_batch, probe_slot)
            encode_peak = self.library.tqex_group_key_state_peak_payload_bytes(probe)
            self.assertGreater(
                encode_peak,
                self.library.tqex_group_key_state_current_payload_bytes(probe),
            )
            status, selected, written, error = self.select_topn_dense_ids(
                probe, limit=2, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([0, 1], 2))
            topn_peak = self.library.tqex_group_key_state_peak_payload_bytes(probe)
            self.assertGreater(topn_peak, encode_peak)
        finally:
            self.library.tqex_batch_destroy(probe_batch)
            self.library.tqex_group_key_state_destroy(probe)

        equality = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=2,
            max_string_bytes=sum(map(len, values)),
            max_live_payload_bytes=topn_peak,
        )
        equality_batch = self.create_batch(2, device_index=-1)
        try:
            equality_slot = self.add_string_column(equality_batch, values)
            self.encode(equality, equality_batch, equality_slot)
            status, selected, written, error = self.select_topn_dense_ids(
                equality, limit=2, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([0, 1], 2))
            self.assertEqual(
                self.library.tqex_group_key_state_peak_payload_bytes(equality),
                topn_peak,
            )
        finally:
            self.library.tqex_batch_destroy(equality_batch)
            self.library.tqex_group_key_state_destroy(equality)

        topn_tight = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=2,
            max_string_bytes=sum(map(len, values)),
            max_live_payload_bytes=topn_peak - 1,
        )
        topn_tight_batch = self.create_batch(2, device_index=-1)
        try:
            topn_tight_slot = self.add_string_column(topn_tight_batch, values)
            self.encode(topn_tight, topn_tight_batch, topn_tight_slot)
            payload_before_topn = (
                self.library.tqex_group_key_state_current_payload_bytes(topn_tight)
            )
            status, _, written, error = self.select_topn_dense_ids(
                topn_tight, limit=2, offset=0
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertIn(str(topn_peak), error)
            self.assertIn(str(topn_peak - 1), error)
            # A failed uncached preflight cannot publish the sorted rank.
            self.assertEqual(
                self.library.tqex_group_key_state_current_payload_bytes(topn_tight),
                payload_before_topn,
            )
            self.assertEqual(self.library.tqex_group_key_active_group_count(topn_tight), 2)

            # The same state remains usable. A one-row window has a 64-byte
            # smaller admitted output term, builds the exact rank, and then the
            # full window succeeds through the resident cache.
            status, selected, written, error = self.select_topn_dense_ids(
                topn_tight, limit=1, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([0], 1))
            status, selected, written, error = self.select_topn_dense_ids(
                topn_tight, limit=2, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([0, 1], 2))
        finally:
            self.library.tqex_batch_destroy(topn_tight_batch)
            self.library.tqex_group_key_state_destroy(topn_tight)

        rejected = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=2,
            max_string_bytes=sum(map(len, values)),
            max_live_payload_bytes=encode_peak - 1,
        )
        rejected_batch = self.create_batch(2, device_index=-1)
        empty_batch = self.create_batch(0, device_index=-1)
        try:
            rejected_slot = self.add_string_column(rejected_batch, values)
            status, output_slot, error = self.try_encode(
                rejected, rejected_batch, rejected_slot
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("live payload", error)
            self.assertEqual(self.library.tqex_group_key_active_group_count(rejected), 0)

            empty_slot = self.add_string_column(empty_batch, [])
            self.encode(rejected, empty_batch, empty_slot)
            self.assertEqual(self.library.tqex_group_key_active_group_count(rejected), 0)
        finally:
            self.library.tqex_batch_destroy(rejected_batch)
            self.library.tqex_batch_destroy(empty_batch)
            self.library.tqex_group_key_state_destroy(rejected)

    def test_bounded_string_source_preflights_before_large_work_and_publication(self):
        source = (PROJECT_ROOT / "native" / "src" / "tqex_group_key_c_api.cpp").read_text()
        encode_start = source.index("at::Tensor EncodeStringsResident")
        encode_end = source.index("std::unique_ptr<tqex_group_key_state>", encode_start)
        encode_source = source[encode_start:encode_end]
        self.assertLess(
            encode_source.index("ConservativeStringEncodePayload"),
            encode_source.index("auto output = at::zeros"),
        )
        self.assertLess(
            encode_source.index("EnforceStringPersistentLimits"),
            encode_source.index("state->null_group_id ="),
        )
        self.assertLess(
            encode_source.index("EnforceStringPersistentLimits"),
            encode_source.index("AppendDenseStrings"),
        )

        topn_start = source.index("at::Tensor SelectStringDenseIdWindow")
        topn_end = source.index("at::Tensor ApplyFingerprintMask", topn_start)
        topn_source = source[topn_start:topn_end]
        self.assertLess(
            topn_source.index("ConservativeStringTopNPayload"),
            topn_source.index("RefreshStringSortedDenseIds"),
        )
        estimator_start = source.index("int64_t StringArenaGrowthOverlapPayload")
        estimator_end = source.index("void EnsureStringArenaCapacity", estimator_start)
        estimator_source = source[estimator_start:estimator_end]
        self.assertIn("GeometricCapacity", estimator_source)
        self.assertIn("old arena", estimator_source)
        self.assertIn("SaturatingMultiply(row_count, old_groups)", estimator_source)
        self.assertIn("SaturatingMultiply(input_bytes, old_groups)", estimator_source)

    def test_int64_null_encode_tracks_selection_validity_dense_ids_and_null_group_id(self):
        morsels = [
            (
                [-(2**63), 11, 7, -(2**63), 7, 13],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1, 0],
            ),
            (
                [-(2**63), 99, 7, -(2**63), 11, 7],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1, 1],
            ),
        ]
        result = self.run_case(-1, BatchScalarType.INT64, morsels)
        expected_dense_keys, expected_counts, expected_selection, expected_null_id = self.expected_from_morsels(morsels)
        self.assertEqual(result["dense_key_history"], [expected_dense_keys[:4], expected_dense_keys])
        self.assertEqual(result["selection_history"], expected_selection)
        self.assertEqual(result["group_count"], len(expected_dense_keys))
        self.assertEqual(result["counts"], expected_counts)
        self.assertEqual(result["null_group_id"], expected_null_id)

    def test_int32_encode_is_supported_and_export_is_chunkable(self):
        morsels = [
            (
                [5, 2, 5, 8],
                [1, 1, 1, 1],
                [1, 1, 0, 1],
            ),
        ]
        result = self.run_case(-1, BatchScalarType.INT32, morsels)
        expected_dense_keys, expected_counts, expected_selection, expected_null_id = self.expected_from_morsels(morsels)
        self.assertEqual(result["dense_key_history"][0], expected_dense_keys)
        self.assertEqual(result["selection_history"], expected_selection)
        self.assertEqual(result["counts"], expected_counts)
        self.assertEqual(result["group_count"], len(expected_dense_keys))
        self.assertEqual(result["null_group_id"], expected_null_id)
        self.assertEqual(result["dense_key_history"][0][:2], [2, 5])

    def test_numeric_topn_dense_ids_preserve_value_and_null_ordering(self):
        state = self.create_state(BatchScalarType.INT64, device_index=-1)
        batches = []
        try:
            morsels = (
                ([30, 10, 999, 20], [1, 1, 0, 1]),
                ([40, 0, 10], [1, 1, 1]),
            )
            for values, validity in morsels:
                batch = self.create_batch(len(values), device_index=-1)
                key_slot = self.add_int64_column(batch, values, validity)
                self.encode(state, batch, key_slot)
                batches.append(batch)

            self.assertEqual(self.export_dense_keys(state), [10, 20, 30, 0, 0, 40])
            self.assertEqual(self.library.tqex_group_key_null_group_id(state), 3)
            cases = (
                (False, False, [4, 0, 1, 2, 5, 3]),
                (True, False, [5, 2, 1, 0, 4, 3]),
                (False, True, [3, 4, 0, 1, 2, 5]),
                (True, True, [3, 5, 2, 1, 0, 4]),
            )
            for descending, nulls_first, expected in cases:
                with self.subTest(
                    descending=descending, nulls_first=nulls_first
                ):
                    status, selected, written, error = self.select_topn_dense_ids(
                        state,
                        descending=descending,
                        nulls_first=nulls_first,
                        limit=6,
                        offset=0,
                    )
                    self.assertEqual(status, 0, error)
                    self.assertEqual(written, len(expected))
                    self.assertEqual(selected, expected)

            status, selected, written, error = self.select_topn_dense_ids(
                state, descending=True, nulls_first=False, limit=2, offset=2
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 2)
            self.assertEqual(selected, [1, 0])

            status, selected, written, error = self.select_topn_dense_ids(
                state, limit=0, offset=6
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([], 0))
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_numeric_topn_dense_ids_validate_bounds_capacity_and_key_kind(self):
        state = self.create_state(BatchScalarType.INT32, device_index=-1)
        batch = self.create_batch(3, device_index=-1)
        try:
            key_slot = self.add_int32_column(batch, [3, 1, 2], [1, 1, 1])
            self.encode(state, batch, key_slot)

            status, _, written, error = self.select_topn_dense_ids(
                state, limit=2, offset=0, capacity=1
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertIn("capacity", error)

            status, _, written, error = self.select_topn_dense_ids(
                state, limit=1, offset=4
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertIn("past", error)

            spec = GroupKeyTopNSpec(2, 0, 1, 0)
            output = (ctypes.c_int64 * 1)()
            written_out = ctypes.c_int64(-1)
            error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_group_key_state_select_topn_dense_ids(
                state,
                ctypes.byref(spec),
                output,
                1,
                ctypes.byref(written_out),
                error_buffer,
                len(error_buffer),
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written_out.value, 0)
            self.assertIn("boolean", self._error_text(error_buffer))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

        string_state = self.create_state(BatchScalarType.STRING, device_index=-1)
        try:
            status, selected, written, error = self.select_topn_dense_ids(
                string_state, limit=1, offset=0, capacity=1
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 0)
            self.assertEqual(selected, [])
        finally:
            self.library.tqex_group_key_state_destroy(string_state)

    def test_authoritative_dictionary_grouping_uses_query_dense_first_discovery(self):
        result = self.run_authoritative_dictionary_group_case(-1)
        self.assertEqual(result["first_groups"], [[0, 2], [1], [3], [4]])
        self.assertEqual(result["second_groups"], [[], [1], [3], [2], [0]])
        self.assertEqual(
            result["strings"], [b"z", b"a", b"", b"m", b"b"]
        )
        self.assertEqual(result["null_group"], 2)
        self.assertEqual(result["count"], 5)

    def test_authoritative_dictionary_warm_1m_uses_domain_lut_exactly(self):
        row_count = 1_000_000
        cardinality = 16
        state = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=cardinality,
            max_string_bytes=1024,
            max_live_payload_bytes=1 << 40,
        )
        batch = self.create_batch(row_count)
        try:
            values = [
                f"k{index % cardinality:02d}".encode()
                for index in range(row_count)
            ]
            codes = [index % cardinality for index in range(row_count)]
            slot = self.add_string_column(batch, values)
            status, error = self.attach_dictionary_domain(
                batch, slot, codes, 992, cardinality
            )
            self.assertEqual(status, 0, error)

            self.encode(state, batch, slot)
            encoded_slot = self.encode(state, batch, slot)
            count_state = self.create_count_state(cardinality)
            try:
                self.update_count_state(count_state, batch, encoded_slot)
                self.assertEqual(
                    self.finalize_count_state(count_state, cardinality),
                    [row_count // cardinality] * cardinality,
                )
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(count_state)
            self.assertEqual(
                self.export_dense_strings(
                    state, offsets_capacity=cardinality + 1, bytes_capacity=64
                )[0],
                [f"k{index:02d}".encode() for index in range(cardinality)],
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

        source = (
            PROJECT_ROOT / "native" / "src" / "tqex_group_key_c_api.cpp"
        ).read_text(encoding="utf-8")
        start = source.index("at::Tensor EncodeStringsResidentDictionary")
        end = source.index("at::Tensor EncodeStringsResident(", start)
        implementation = source[start:end]
        self.assertNotIn("at::_unique2", implementation)
        self.assertIn("observed_codes.index_fill_", implementation)
        self.assertIn("SelectRows(observed_codes)", implementation)
        self.assertIn("code_to_dense.index_select", implementation)

    def test_authoritative_dictionary_large_representatives_have_exact_live_budget(self):
        self.assert_authoritative_dictionary_large_representative_budget(-1)

    def test_authoritative_dictionary_cross_morsel_arena_growth_has_exact_live_budget(self):
        self.assert_authoritative_dictionary_cross_morsel_growth_budget(-1)

    def test_authoritative_dictionary_domain_mismatch_fails_before_state_mutation(self):
        state = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=8,
            max_string_bytes=64,
            max_live_payload_bytes=16 * 1024 * 1024,
        )
        batches = []
        try:
            first = self.create_batch(1)
            batches.append(first)
            first_slot = self.add_string_column(first, [b"x"])
            self.assertEqual(
                self.attach_dictionary_domain(first, first_slot, [1], 10, 3)[0],
                0,
            )
            self.encode(state, first, first_slot)

            mismatch = self.create_batch(1)
            batches.append(mismatch)
            mismatch_slot = self.add_string_column(mismatch, [b"y"])
            self.assertEqual(
                self.attach_dictionary_domain(
                    mismatch, mismatch_slot, [2], 11, 3
                )[0],
                0,
            )
            status, output_slot, error = self.try_encode(
                state, mismatch, mismatch_slot
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("dictionary domain", error)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 1
            )

            raw_hint = self.create_batch(1)
            batches.append(raw_hint)
            raw_slot = self.add_string_column(raw_hint, [b"z"])
            status, output_slot, error = self.try_encode(
                state, raw_hint, raw_slot
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("dictionary-bound", error)
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_invalid_authoritative_codes_fail_before_dictionary_mode_publish(self):
        for code in (-1, 3):
            with self.subTest(code=code):
                state = self.create_bounded_state(
                    BatchScalarType.STRING,
                    max_groups=4,
                    max_string_bytes=32,
                    max_live_payload_bytes=8 * 1024 * 1024,
                )
                batch = self.create_batch(1)
                try:
                    slot = self.add_string_column(batch, [b"x"])
                    status, error = self.attach_dictionary_domain(
                        batch, slot, [code], 44, 3
                    )
                    self.assertNotEqual(status, 0)
                    self.assertIn("range", error)
                    dense = self.encode(state, batch, slot)
                    self.assertEqual(
                        self.rows_equal(
                            batch, dense, BatchScalarType.INT64, 0
                        ),
                        [0],
                    )
                    self.assertEqual(
                        self.export_dense_strings(state)[0], [b"x"]
                    )
                finally:
                    self.library.tqex_batch_destroy(batch)
                    self.library.tqex_group_key_state_destroy(state)

        source = (
            PROJECT_ROOT / "native" / "src" / "tqex_group_key_c_api.cpp"
        ).read_text(encoding="utf-8")
        start = source.index("at::Tensor EncodeStringsResidentDictionary")
        end = source.index("at::Tensor EncodeStringsResident(", start)
        implementation = source[start:end]
        self.assertNotIn("valid_codes.lt(0)", implementation)
        self.assertNotIn(".any().item<bool>()", implementation)

        batch_source = (
            PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
        ).read_text(encoding="utf-8")
        attach_start = batch_source.index("void TqexAttachDictionaryDomain(")
        attach_end = batch_source.index(
            "void TqexAttachValidatedDictionaryDomain(", attach_start
        )
        checked_attach = batch_source[attach_start:attach_end]
        self.assertIn("dictionary_codes.lt(0)", checked_attach)
        self.assertIn("dictionary_codes.ge(domain.cardinality)", checked_attach)
        self.assertIn("valid_out_of_range.any().item<bool>()", checked_attach)
        self.assertIn("TqexAttachValidatedDictionaryDomain", checked_attach)

    def test_raw_first_morsel_keeps_existing_exact_path_when_codes_arrive_later(self):
        state = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=8,
            max_string_bytes=64,
            max_live_payload_bytes=16 * 1024 * 1024,
        )
        batches = []
        try:
            first = self.create_batch(1)
            batches.append(first)
            first_slot = self.add_string_column(first, [b"x"])
            self.encode(state, first, first_slot)

            second = self.create_batch(1)
            batches.append(second)
            second_slot = self.add_string_column(second, [b"y"])
            self.assertEqual(
                self.attach_dictionary_domain(
                    second, second_slot, [1], 55, 2
                )[0],
                0,
            )
            dense = self.encode(state, second, second_slot)
            self.assertEqual(
                self.rows_equal(second, dense, BatchScalarType.INT64, 1),
                [0],
            )
            self.assertEqual(self.export_dense_strings(state)[0], [b"x", b"y"])
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_string_topn_is_exact_byte_lexicographic_and_windowed(self):
        state = self.create_state(BatchScalarType.STRING, device_index=-1)
        batches = []
        try:
            first_values = [
                b"",
                b"prefix-aaaaaaa-Z",
                b"prefix-aaaaaaa-A",
                b"\x00",
                b"a\x00b",
                b"\xff",
                b"ignored-null-payload",
            ]
            first = self.create_batch(len(first_values), device_index=-1)
            first_slot = self.add_string_column(
                first, first_values, [1, 1, 1, 1, 1, 1, 0]
            )
            self.encode(state, first, first_slot)
            batches.append(first)

            status, selected, written, error = self.select_topn_dense_ids(
                state, limit=7, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 7)
            self.assertEqual(selected, [0, 3, 4, 2, 1, 5, 6])

            second_values = [
                "é".encode("utf-8"),
                b"e",
                b"prefix-aaaaaaa-M",
                b"\xff\x00",
                b"prefix-aaaaaaa-A",
                b"",
            ]
            second = self.create_batch(len(second_values), device_index=-1)
            second_slot = self.add_string_column(
                second, second_values, [1] * len(second_values)
            )
            self.encode(state, second, second_slot)
            batches.append(second)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 11
            )
            self.assertEqual(self.library.tqex_group_key_null_group_id(state), 6)

            cases = (
                (False, False, [0, 3, 4, 8, 2, 9, 1, 7, 5, 10, 6]),
                (True, False, [10, 5, 7, 1, 9, 2, 8, 4, 3, 0, 6]),
                (False, True, [6, 0, 3, 4, 8, 2, 9, 1, 7, 5, 10]),
                (True, True, [6, 10, 5, 7, 1, 9, 2, 8, 4, 3, 0]),
            )
            for descending, nulls_first, expected in cases:
                with self.subTest(
                    descending=descending, nulls_first=nulls_first
                ):
                    status, selected, written, error = self.select_topn_dense_ids(
                        state,
                        descending=descending,
                        nulls_first=nulls_first,
                        limit=11,
                        offset=0,
                    )
                    self.assertEqual(status, 0, error)
                    self.assertEqual(written, 11)
                    self.assertEqual(selected, expected)

            status, selected, written, error = self.select_topn_dense_ids(
                state, descending=False, nulls_first=False, limit=5, offset=3
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([8, 2, 9, 1, 7], 5))

            status, selected, written, error = self.select_topn_dense_ids(
                state, descending=True, nulls_first=True, limit=4, offset=2
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([5, 7, 1, 9], 4))

            status, selected, written, error = self.select_topn_dense_ids(
                state, limit=0, offset=11
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([], 0))

            status, _, written, error = self.select_topn_dense_ids(
                state, limit=2, offset=0, capacity=1
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertIn("capacity", error)

            status, _, written, error = self.select_topn_dense_ids(
                state, limit=1, offset=12
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertIn("past", error)
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_string_topn_cache_invalidates_when_only_null_is_new(self):
        state = self.create_state(BatchScalarType.STRING, device_index=-1)
        batches = []
        try:
            first = self.create_batch(2, device_index=-1)
            first_slot = self.add_string_column(first, [b"b", b"a"], [1, 1])
            self.encode(state, first, first_slot)
            batches.append(first)
            status, selected, _, error = self.select_topn_dense_ids(
                state, limit=2, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [1, 0])

            second = self.create_batch(1, device_index=-1)
            second_slot = self.add_string_column(
                second, [b"noncanonical-null-payload"], [0]
            )
            self.encode(state, second, second_slot)
            batches.append(second)
            self.assertEqual(self.library.tqex_group_key_null_group_id(state), 2)

            status, selected, _, error = self.select_topn_dense_ids(
                state, nulls_first=True, limit=3, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [2, 1, 0])
            status, selected, _, error = self.select_topn_dense_ids(
                state, nulls_first=False, limit=3, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [1, 0, 2])
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_string_discovery_keeps_null_between_new_valid_categories(self):
        state = self.create_state(BatchScalarType.STRING, device_index=-1)
        batches = []
        try:
            first = self.create_batch(1, device_index=-1)
            first_slot = self.add_string_column(first, [b"m"], [1])
            self.encode(state, first, first_slot)
            batches.append(first)
            self.select_topn_dense_ids(state, limit=1, offset=0)

            second = self.create_batch(3, device_index=-1)
            second_slot = self.add_string_column(
                second, [b"z", b"ignored", b"a"], [1, 0, 1]
            )
            self.encode(state, second, second_slot)
            batches.append(second)
            self.assertEqual(self.library.tqex_group_key_null_group_id(state), 2)
            exported, null_id = self.export_dense_strings(
                state, offsets_capacity=5, bytes_capacity=16
            )
            self.assertEqual(null_id, 2)
            self.assertEqual(exported, [b"m", b"z", b"", b"a"])

            status, selected, _, error = self.select_topn_dense_ids(
                state, limit=4, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [3, 0, 1, 2])
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_failed_string_encode_poison_gates_all_state_reuse(self):
        state = self.create_state(BatchScalarType.STRING, device_index=-1)
        batch = self.create_batch(2, device_index=-1)
        try:
            slot = self.add_string_column(batch, [b"alpha", b"beta"], [1, 1])
            output_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            with mock.patch.dict(
                os.environ,
                {"TQEX_TEST_GROUP_KEY_FAIL_AFTER_STRING_APPEND": "1"},
            ):
                status = self.library.tqex_group_key_state_encode_batch(
                    state,
                    batch,
                    slot,
                    ctypes.byref(output_slot),
                    error,
                    len(error),
                )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot.value, -1)
            self.assertIn("injected", self._error_text(error))
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), -1
            )
            self.assertEqual(self.library.tqex_group_key_null_group_id(state), -2)

            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_group_key_state_encode_batch(
                state,
                batch,
                slot,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("poisoned", self._error_text(error))

            spec = GroupKeyTopNSpec(0, 0, 1, 0)
            selected = (ctypes.c_int64 * 1)()
            written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_group_key_state_select_topn_dense_ids(
                state,
                ctypes.byref(spec),
                selected,
                1,
                ctypes.byref(written),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written.value, 0)
            self.assertIn("poisoned", self._error_text(error))

            offsets = (ctypes.c_int64 * 2)()
            payload = (ctypes.c_uint8 * 8)()
            offsets_written = ctypes.c_int64(-1)
            bytes_written = ctypes.c_int64(-1)
            null_id = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_group_key_state_export_dense_strings(
                state,
                0,
                offsets,
                2,
                payload,
                8,
                ctypes.byref(offsets_written),
                ctypes.byref(bytes_written),
                ctypes.byref(null_id),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(offsets_written.value, 0)
            self.assertEqual(bytes_written.value, 0)
            self.assertEqual(null_id.value, -1)
            self.assertIn("poisoned", self._error_text(error))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_string_input_type_error_does_not_poison_unchanged_state(self):
        state = self.create_state(BatchScalarType.STRING, device_index=-1)
        batch = self.create_batch(2, device_index=-1)
        try:
            wrong_slot = self.add_int32_column(batch, [1, 2], [1, 1])
            output_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_group_key_state_encode_batch(
                state,
                batch,
                wrong_slot,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("string", self._error_text(error).lower())
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 0
            )
            self.assertEqual(self.library.tqex_group_key_null_group_id(state), -1)

            correct_slot = self.add_string_column(
                batch, [b"b", b"a"], [1, 1]
            )
            self.encode(state, batch, correct_slot)
            status, selected, written, error = self.select_topn_dense_ids(
                state, limit=2, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([1, 0], 2))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_numeric_input_type_error_does_not_poison_unchanged_state(self):
        state = self.create_state(BatchScalarType.INT64, device_index=-1)
        batch = self.create_batch(2, device_index=-1)
        try:
            wrong_slot = self.add_string_column(batch, [b"1", b"2"], [1, 1])
            output_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_group_key_state_encode_batch(
                state,
                batch,
                wrong_slot,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("scalar type", self._error_text(error))
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), 0
            )
            self.assertEqual(self.library.tqex_group_key_null_group_id(state), -1)

            correct_slot = self.add_int64_column(batch, [20, 10], [1, 1])
            self.encode(state, batch, correct_slot)
            status, selected, written, error = self.select_topn_dense_ids(
                state, limit=2, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((selected, written), ([0, 1], 2))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_timestamp_expression_carrier_can_feed_numeric_group_key(self):
        batch = self.create_batch(4, device_index=-1)
        state = self.create_state(BatchScalarType.INT64, device_index=-1)
        try:
            timestamp_slot = self.add_int64_column(
                batch,
                [61_234_567, -1, 61_999_999, 123_456_789],
                [1, 1, 1, 0],
            )
            truncated_slot = self.append_date_trunc_minute(batch, timestamp_slot)
            self.encode(state, batch, truncated_slot)

            self.assertEqual(self.export_dense_keys(state), [-60_000_000, 60_000_000, 0])
            self.assertEqual(self.library.tqex_group_key_null_group_id(state), 2)
            status, selected, written, error = self.select_topn_dense_ids(
                state, limit=3, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 3)
            self.assertEqual(selected, [0, 1, 2])
        finally:
            self.library.tqex_group_key_state_destroy(state)
            self.library.tqex_batch_destroy(batch)

    def test_string_encode_tracks_selection_validity_and_chunked_export(self):
        morsels = [
            (
                ["", "alpha", "éclair", "prefix-one", "keep"],
                [1, 1, 1, 1, 1],
                [1, 0, 1, 1, 1],
            ),
            (
                ["keep", "beta", "", "prefix-one", "长字符串-" + "x" * 12],
                [1, 1, 0, 1, 1],
                [1, 1, 1, 0, 1],
            ),
            (
                ["prefix-one", "gamma", "éclair", "tail", "长字符串-" + "x" * 12],
                [1, 1, 1, 1, 1],
                [0, 1, 1, 1, 1],
            ),
            (
                ["delta", "", "keep", "zeta", "prefix-one"],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 0, 1],
            ),
        ]
        result = self.run_string_case(-1, morsels)
        expected_strings, expected_counts, expected_selection, expected_null_id = self.expected_string_from_morsels(
            morsels
        )
        exported_strings = result["exported_strings"]
        self.assertEqual(result["selection_history"], expected_selection)
        self.assertEqual(result["group_count"], len(expected_strings))
        self.assertEqual(result["null_group_id"], expected_null_id)
        self.assertEqual(result["dense_string_history"][-1], expected_strings)
        self.assertEqual(exported_strings, expected_strings)
        self.assertEqual(result["counts"], expected_counts)
        self.assertEqual(expected_counts[expected_null_id], 1)
        self.assertEqual(exported_strings[expected_null_id], b"")

    def test_string_encode_handles_embedded_nul_and_boundary_lengths(self):
        morsels = [
            (
                ["a\x00bcd", "1234567", "12345678", "12345678901234", "123456789012345"],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ),
            (
                ["a\x00bcd", "1234567", "x", "12345678901234", "123456789012345"],
                [1, 0, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ),
        ]
        result = self.run_string_case(-1, morsels)
        expected_strings, expected_counts, expected_selection, expected_null_id = self.expected_string_from_morsels(
            morsels
        )
        self.assertEqual(result["selection_history"], expected_selection)
        self.assertEqual(result["group_count"], len(expected_strings))
        self.assertEqual(result["null_group_id"], expected_null_id)
        self.assertEqual(result["dense_string_history"][-1], expected_strings)
        self.assertEqual(result["exported_strings"], expected_strings)
        self.assertEqual(result["counts"], expected_counts)
        self.assertEqual(expected_counts[expected_null_id], 1)

    def test_string_encode_keeps_null_empty_utf8_and_raw_bytes_distinct_in_discovery_order(self):
        morsels = [
            (
                [b"ignored-null-payload", b"", "🙂", b"\x00", b"\xff", "éclair"],
                [0, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
            ),
            (
                [b"", b"\xff", "🙂", b"ignored", b"\x00", "长字符串"],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1, 1],
            ),
        ]
        result = self.run_string_case(-1, morsels)
        expected_strings, expected_counts, expected_selection, expected_null_id = self.expected_string_from_morsels(morsels)
        self.assertEqual(result["selection_history"], expected_selection)
        self.assertEqual(result["exported_strings"], expected_strings)
        self.assertEqual(result["group_count"], len(expected_strings))
        self.assertEqual(result["null_group_id"], expected_null_id)
        self.assertEqual(result["counts"], expected_counts)
        # NULL owns id 0 and an empty placeholder; the valid empty string owns
        # the next independently addressable id.
        self.assertEqual(expected_null_id, 0)
        self.assertEqual(result["exported_strings"][:2], [b"", b""])

    def test_string_radix_exactness_survives_random_morsel_splits_and_boundary_lengths(self):
        boundary_values = [b"x" * length for length in (0, 1, 6, 7, 8, 13, 14, 15)]
        values = boundary_values + [
            b"\x00" * 7,
            b"\xff" * 7,
            b"\xff" * 6 + b"\x00",
            "🙂emoji".encode("utf-8"),
            "数据库".encode("utf-8"),
        ]
        values += [values[2], values[7], values[9], values[0], values[12]]
        payload_rng = random.Random(257)
        random_payloads = [
            bytes(payload_rng.randrange(256) for _ in range(payload_rng.randrange(0, 41)))
            for _ in range(48)
        ]
        values += random_payloads + random_payloads[::7]
        validity = [1] * len(values)
        selector = [1 if index % 5 != 3 else 0 for index in range(len(values))]

        rng = random.Random(20260831)
        morsels = []
        start = 0
        while start < len(values):
            width = min(rng.randint(1, 4), len(values) - start)
            morsels.append(
                (
                    values[start : start + width],
                    validity[start : start + width],
                    selector[start : start + width],
                )
            )
            start += width

        result = self.run_string_case(-1, morsels)
        single_morsel_result = self.run_string_case(-1, [(values, validity, selector)])
        expected_strings, _, expected_selection, expected_null_id = self.expected_string_from_morsels(morsels)
        self.assertEqual(result["selection_history"], expected_selection)
        self.assertEqual(result["exported_strings"], expected_strings)
        self.assertEqual(result["group_count"], len(expected_strings))
        self.assertEqual(result["null_group_id"], expected_null_id)
        self.assertEqual(single_morsel_result["exported_strings"], result["exported_strings"])
        self.assertEqual(single_morsel_result["group_count"], result["group_count"])
        self.assertEqual(single_morsel_result["null_group_id"], result["null_group_id"])

    def test_string_radix_handles_long_shared_prefixes_and_repeated_categories(self):
        prefix = b"shared-prefix-" + b"q" * 192
        morsels = [
            (
                [prefix + b"A", prefix + b"B", prefix + b"A", prefix, prefix + b"\xff"],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ),
            (
                [prefix + b"B", prefix + b"\x00", prefix, prefix + b"C", prefix + b"A"],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ),
            (
                [prefix + b"A"] * 8 + [prefix + b"C"] * 8,
                [1] * 16,
                [1] * 16,
            ),
        ]
        result = self.run_string_case(-1, morsels)
        expected_strings, _, _, expected_null_id = self.expected_string_from_morsels(morsels)
        self.assertEqual(result["exported_strings"], expected_strings)
        self.assertEqual(result["group_count"], len(expected_strings))
        self.assertEqual(result["null_group_id"], expected_null_id)

    def test_string_lsm_exactly_resolves_forced_fingerprint_collisions(self):
        morsels = [
            (
                [b"aaaa", b"bbbb", b"cccc", b"aaaa", b"\x00\x00\x00\x00"],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ),
            (
                [b"dddd", b"bbbb", b"\xff\xff\xff\xff", b"eeee", b"cccc"],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ),
            (
                [b"eeee", b"ffff", b"aaaa", b"dddd", b"gggg"],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ),
        ]
        with mock.patch.dict(os.environ, {"TQEX_TEST_STRING_FINGERPRINT_BITS": "0"}):
            result = self.run_string_case(-1, morsels)
        expected_strings, expected_counts, _, expected_null_id = self.expected_string_from_morsels(morsels)
        self.assertEqual(result["exported_strings"], expected_strings)
        self.assertEqual(result["counts"], expected_counts)
        self.assertEqual(result["group_count"], len(expected_strings))
        self.assertEqual(result["null_group_id"], expected_null_id)

    def test_string_geometric_arena_survives_multiple_offset_and_byte_expansions(self):
        values = [
            (f"arena-{index:04d}-" + "x" * (index % 97)).encode("utf-8")
            for index in range(640)
        ]
        morsels = [
            (values[start : start + 53], [1] * min(53, len(values) - start),
             [1] * min(53, len(values) - start))
            for start in range(0, len(values), 53)
        ]
        result = self.run_string_case(-1, morsels)
        expected_strings, expected_counts, _, _ = self.expected_string_from_morsels(morsels)
        self.assertEqual(result["exported_strings"], expected_strings)
        self.assertEqual(result["counts"], expected_counts)
        self.assertEqual(result["group_count"], len(values))

    def test_string_lsm_scales_to_200k_unique_keys_without_historical_resort(self):
        values = [f"k{index:09d}".encode("ascii") for index in range(200_000)]
        state = self.create_state(BatchScalarType.STRING, device_index=-1)
        batches = []
        started = time.perf_counter()
        try:
            for start in range(0, len(values), 50_000):
                morsel = values[start : start + 50_000]
                batch = self.create_batch(len(morsel), device_index=-1)
                key_slot = self.add_string_column(batch, morsel, [1] * len(morsel))
                self.assertEqual(self.encode(state, batch, key_slot), 1)
                batches.append(batch)
            self.assertEqual(
                self.library.tqex_group_key_active_group_count(state), len(values)
            )
            exported, null_group_id = self.export_dense_strings(
                state,
                offsets_capacity=len(values) + 1,
                bytes_capacity=len(values) * 10,
            )
            self.assertEqual(null_group_id, -1)
            self.assertEqual(exported, values)
            self.assertLess(time.perf_counter() - started, 120.0)
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    def test_group_key_encode_source_has_no_host_key_fallback(self):
        source = (PROJECT_ROOT / "native" / "src" / "tqex_group_key_c_api.cpp").read_text(
            encoding="utf-8"
        )
        export_boundary = source.index(
            'extern "C" int32_t tqex_group_key_unique_count_export'
        )
        resident_encode_source = source[:export_boundary]
        for forbidden in (
            "std::unordered_map",
            "TensorToVector1D",
            "TensorToBytes1D",
            "LookupOrInsert",
            ".to(at::kCPU)",
            "existing_categories",
            "string_lex_dense_ids",
        ):
            self.assertNotIn(forbidden, resident_encode_source)
        self.assertIn("constexpr int64_t kStringRadix = 257", resident_encode_source)
        self.assertIn("constexpr int64_t kStringRadixBytes = 7", resident_encode_source)
        self.assertIn("words = words * kStringRadix + digit", resident_encode_source)
        self.assertIn("BuildStringFingerprints", resident_encode_source)
        self.assertIn("ExactCandidateMatches", resident_encode_source)
        self.assertIn("InsertLookupRun", resident_encode_source)
        self.assertIn("TQEX_TEST_STRING_FINGERPRINT_BITS", resident_encode_source)
        self.assertIn("persistent_update_started", resident_encode_source)
        self.assertIn("state->poisoned = true", resident_encode_source)
        self.assertIn(
            "TQEX_TEST_GROUP_KEY_FAIL_AFTER_STRING_APPEND",
            resident_encode_source,
        )
        arena_source = resident_encode_source[
            resident_encode_source.index("void AppendDenseStrings") :
            resident_encode_source.index("at::Tensor EncodeStringsResident")
        ]
        self.assertNotIn("at::cat", arena_source)
        self.assertIn("EnsureStringArenaCapacity", arena_source)
        selector_start = source.index(
            'extern "C" int32_t tqex_group_key_state_select_topn_dense_ids'
        )
        selector_end = source.index(
            'extern "C" int32_t tqex_group_key_state_export_dense_strings',
            selector_start,
        )
        selector_source = source[selector_start:selector_end]
        self.assertEqual(selector_source.count(".to(at::kCPU)"), 1)
        self.assertIn("selected.to(at::kCPU)", selector_source)
        self.assertNotIn("numeric_dense_keys.to(at::kCPU)", selector_source)
        string_selector_start = source.index(
            "at::Tensor SelectStringDenseIdWindow"
        )
        string_selector_end = source.index(
            "at::Tensor ApplyFingerprintMask", string_selector_start
        )
        string_selector_source = source[
            string_selector_start:string_selector_end
        ]
        self.assertNotIn(".to(at::kCPU)", string_selector_source)
        self.assertNotIn("string_dense_offsets.to", string_selector_source)
        self.assertNotIn("string_dense_bytes.to", string_selector_source)
        self.assertIn("RefreshStringSortedDenseIds", string_selector_source)
        self.assertIn("ExactLexEncode", source[
            source.index("void RefreshStringSortedDenseIds"):
            string_selector_end
        ])

    def test_encoded_column_survives_selection_reset(self):
        batch = self.create_batch(4, device_index=-1)
        try:
            key_slot = self.add_int64_column(batch, [10, 11, 10, 12], [1, 1, 1, 1])
            selector_slot = self.add_int32_column(batch, [1, 1, 0, 1])
            self.apply_selection_from_helper_column(batch, selector_slot)
            state = self.create_state(BatchScalarType.INT64, device_index=-1)
            try:
                encoded_slot = self.encode(state, batch, key_slot)
                self.reset_selection(batch)
                count_state = self.create_count_state(3, device_index=-1)
                try:
                    self.update_count_state(count_state, batch, encoded_slot)
                    counts = self.finalize_count_state(count_state, 3)
                finally:
                    self.library.tqex_grouped_aggregate_state_destroy(count_state)
                self.assertEqual(counts, [1, 1, 1])
            finally:
                self.library.tqex_group_key_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_null_group_is_stable_across_multiple_batches(self):
        morsels = [
            (
                [-(2**63), 11, 7, -(2**63), 7, 13],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1, 0],
            ),
            (
                [-(2**63), 99, 7, -(2**63), 11, 7],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1, 1],
            ),
        ]
        result = self.run_case(-1, BatchScalarType.INT64, morsels)
        expected_dense_keys, expected_counts, expected_selection, expected_null_id = self.expected_from_morsels(
            morsels
        )
        self.assertEqual(result["null_group_id"], expected_null_id)
        self.assertEqual(result["dense_key_history"][-1], expected_dense_keys)
        self.assertEqual(self.library.tqex_group_key_null_group_id(None), -1)

    def test_cuda_probe_is_reported_when_device_zero_is_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available in this environment")
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(self.library.tqex_group_key_backend_available(0, error, len(error)), 1)
        self.assertEqual(self._error_text(error), "")
        available, error_text = self._backend_available(
            self.library.tqex_grouped_aggregate_backend_available, 0
        )
        self.assertTrue(available, error_text)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_bounded_string_state_enforces_the_same_resident_contract(self):
        state = self.create_bounded_state(
            BatchScalarType.STRING,
            max_groups=4,
            max_string_bytes=4096,
            max_live_payload_bytes=1 << 40,
            device_index=0,
        )
        batch = self.create_batch(4, device_index=0)
        try:
            key_slot = self.add_string_column(
                batch,
                [b"", b"prefix-aaaaaaa-Z", b"prefix-aaaaaaa-A", b"ignored"],
                [1, 1, 1, 0],
            )
            self.encode(state, batch, key_slot)
            status, selected, written, error = self.select_topn_dense_ids(
                state, nulls_first=True, limit=4, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 4)
            self.assertEqual(selected, [3, 0, 2, 1])
            self.assertGreater(
                self.library.tqex_group_key_state_peak_payload_bytes(state),
                self.library.tqex_group_key_state_current_payload_bytes(state),
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_group_key_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_unique_count_matches_cpu_sorted_keys_counts_and_null_group(self):
        def run(device_index, scalar_type):
            values = [9, 4, 9, 2, 7, 4, 2, 11, 99] * 600
            validity = [1, 1, 1, 0, 1, 1, 1, 0, 1] * 600
            selector = [1, 1, 1, 1, 0, 1, 1, 1, 0] * 600
            batch = self.create_batch(len(values), device_index=device_index)
            result = None
            try:
                add_column = (
                    self.add_int32_column
                    if scalar_type == BatchScalarType.INT32
                    else self.add_int64_column
                )
                key_slot = add_column(
                    batch, values, validity
                )
                selector_slot = self.add_int32_column(batch, selector)
                self.apply_selection_from_helper_column(batch, selector_slot)
                result = self.create_unique_count(
                    batch, key_slot, proven_zero_based_maximum=255
                )
                status, rows, written, error = self.export_unique_count(result)
                self.assertEqual(status, 0, error)
                status, ordered_desc, _, error = self.export_unique_count_ordered(
                    result, descending=True, nulls_first=False
                )
                self.assertEqual(status, 0, error)
                status, ordered_asc, _, error = self.export_unique_count_ordered(
                    result, descending=False, nulls_first=True
                )
                self.assertEqual(status, 0, error)
                status, ordered_window, _, error = (
                    self.export_unique_count_ordered_window(
                        result,
                        descending=True,
                        nulls_first=False,
                        limit=2,
                        offset=1,
                    )
                )
                self.assertEqual(status, 0, error)
                return {
                    "rows": rows,
                    "written": written,
                    "has_null": self.library.tqex_group_key_unique_count_has_null(
                        result
                    ),
                    "null_count": self.library.tqex_group_key_unique_count_null_count(
                        result
                    ),
                    "ordered_desc": ordered_desc,
                    "ordered_asc": ordered_asc,
                    "ordered_window": ordered_window,
                }
            finally:
                self.library.tqex_group_key_unique_count_destroy(result)
                self.library.tqex_batch_destroy(batch)

        expected = {
            "rows": [(2, 600), (4, 1200), (9, 1200)],
            "written": 3,
            "has_null": 1,
            "null_count": 1200,
            "ordered_desc": [(4, 1200), (9, 1200), (None, 1200), (2, 600)],
            "ordered_asc": [(2, 600), (None, 1200), (4, 1200), (9, 1200)],
            "ordered_window": [(9, 1200), (None, 1200)],
        }
        for scalar_type in (BatchScalarType.INT32, BatchScalarType.INT64):
            with self.subTest(scalar_type=scalar_type):
                self.assertEqual(run(-1, scalar_type), expected)
                self.assertEqual(run(0, scalar_type), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_null_two_morsel_encode_export_parity_matches_cpu_expectation(self):
        morsels = [
            (
                [-(2**63), 11, 7, -(2**63), 7, 13],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1, 0],
            ),
            (
                [-(2**63), 99, 7, -(2**63), 11, 7],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1, 1],
            ),
        ]
        cpu_result = self.run_case(-1, BatchScalarType.INT64, morsels)
        cuda_result = self.run_case(0, BatchScalarType.INT64, morsels)
        self.assertEqual(cuda_result["dense_key_history"], cpu_result["dense_key_history"])
        self.assertEqual(cuda_result["selection_history"], cpu_result["selection_history"])
        self.assertEqual(cuda_result["counts"], cpu_result["counts"])
        self.assertEqual(cuda_result["group_count"], cpu_result["group_count"])
        self.assertEqual(cuda_result["null_group_id"], cpu_result["null_group_id"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_numeric_encode_compact_and_wide_signed_ranges(self):
        low = -(2**63)
        high = 2**63 - 1
        for scalar_type, first, second, wide in (
            (BatchScalarType.INT64, low, low + 10, high),
            (BatchScalarType.INT32, -7, 5, 2**31 - 1),
        ):
            with self.subTest(scalar_type=scalar_type):
                validity = [1, 1, 1, 1, 1, 0] * 1300
                selection = [1, 1, 1, 1, 0, 1] * 1300
                morsels = [
                    ([first, second, first, second, wide, wide] * 1300,
                     validity, selection),
                    ([second, first, wide, first, wide, wide] * 1300,
                     validity, selection),
                ]
                self.assertEqual(self.run_case(0, scalar_type, morsels),
                                 self.run_case(-1, scalar_type, morsels))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_numeric_identity_then_partial_batches(self):
        n = 8192
        full = [1] * n
        partial = full.copy()
        partial[-1] = 0
        for dtype, low, high in ((BatchScalarType.INT32, -(2**31), 2**31 - 1),
                                 (BatchScalarType.INT64, -(2**63), 2**63 - 1)):
            with self.subTest(dtype=dtype):
                keys = [low, high, 3, -7] * (n // 4)
                morsels = [(keys, full, full), (keys, partial, full),
                           (keys, full, partial), (keys, full, full)]
                self.assertEqual(self.run_case(0, dtype, morsels),
                                 self.run_case(-1, dtype, morsels))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_numeric_topn_and_timestamp_carrier_match_cpu(self):
        def run(device_index):
            state = self.create_state(BatchScalarType.INT64, device_index=device_index)
            batch = self.create_batch(6, device_index=device_index)
            try:
                timestamp_slot = self.add_int64_column(
                    batch,
                    [61_234_567, -1, 180_000_001, 0, 300_000_000, 99],
                    [1, 1, 1, 0, 1, 0],
                )
                truncated_slot = self.append_date_trunc_minute(batch, timestamp_slot)
                self.encode(state, batch, truncated_slot)
                selections = []
                for descending, nulls_first, limit, offset in (
                    (False, False, 5, 0),
                    (True, False, 2, 1),
                    (False, True, 3, 1),
                ):
                    status, selected, _, error = self.select_topn_dense_ids(
                        state,
                        descending=descending,
                        nulls_first=nulls_first,
                        limit=limit,
                        offset=offset,
                    )
                    self.assertEqual(status, 0, error)
                    selections.append(selected)
                return self.export_dense_keys(state), selections
            finally:
                self.library.tqex_group_key_state_destroy(state)
                self.library.tqex_batch_destroy(batch)

        self.assertEqual(run(0), run(-1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_authoritative_dictionary_grouping_matches_cpu(self):
        self.assertEqual(
            self.run_authoritative_dictionary_group_case(0),
            self.run_authoritative_dictionary_group_case(-1),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_authoritative_dictionary_large_representative_budget_matches_cpu(self):
        self.assert_authoritative_dictionary_large_representative_budget(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_authoritative_dictionary_cross_morsel_growth_budget_matches_cpu(self):
        self.assert_authoritative_dictionary_cross_morsel_growth_budget(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_string_parity_matches_cpu_expectation(self):
        morsels = [
            (
                ["", "alpha", "éclair", "prefix-one", "keep"],
                [1, 1, 1, 1, 1],
                [1, 0, 1, 1, 1],
            ),
            (
                ["keep", "beta", "", "prefix-one", "长字符串-" + "x" * 12],
                [1, 1, 0, 1, 1],
                [1, 1, 1, 0, 1],
            ),
            (
                [b"\xff" * 7, b"\xff" * 6 + b"\x00", b"\x00", b"x" * 6,
                 b"x" * 7, b"x" * 8, b"x" * 13, b"x" * 14, b"x" * 15],
                [1] * 9,
                [1] * 9,
            ),
        ]
        cpu_result = self.run_string_case(-1, morsels)
        cuda_result = self.run_string_case(0, morsels)
        self.assertEqual(cuda_result["dense_string_history"], cpu_result["dense_string_history"])
        self.assertEqual(cuda_result["selection_history"], cpu_result["selection_history"])
        self.assertEqual(cuda_result["counts"], cpu_result["counts"])
        self.assertEqual(cuda_result["group_count"], cpu_result["group_count"])
        self.assertEqual(cuda_result["null_group_id"], cpu_result["null_group_id"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_string_topn_matches_cpu_exactly(self):
        morsels = (
            ([b"", b"prefix-1234567-z", b"prefix-1234567-a", b"\x00", b"\xff"],
             [1, 1, 1, 1, 0]),
            (["é".encode("utf-8"), b"a\x00b", b"\xff\x00", b"prefix-1234567-m"],
             [1, 1, 1, 1]),
        )

        def run(device_index):
            state = self.create_state(
                BatchScalarType.STRING, device_index=device_index
            )
            batches = []
            try:
                for values, validity in morsels:
                    batch = self.create_batch(
                        len(values), device_index=device_index
                    )
                    slot = self.add_string_column(batch, values, validity)
                    self.encode(state, batch, slot)
                    batches.append(batch)
                selections = []
                for descending, nulls_first, limit, offset in (
                    (False, False, 9, 0),
                    (True, True, 4, 1),
                    (False, True, 3, 2),
                ):
                    status, selected, _, error = self.select_topn_dense_ids(
                        state,
                        descending=descending,
                        nulls_first=nulls_first,
                        limit=limit,
                        offset=offset,
                    )
                    self.assertEqual(status, 0, error)
                    selections.append(selected)
                return selections
            finally:
                for batch in batches:
                    self.library.tqex_batch_destroy(batch)
                self.library.tqex_group_key_state_destroy(state)

        self.assertEqual(run(0), run(-1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_forced_fingerprint_collision_matches_cpu_exactly(self):
        morsels = [
            ([b"aaaa", b"bbbb", b"aaaa", b"cccc"], [1] * 4, [1] * 4),
            ([b"dddd", b"bbbb", b"\xff\xff\xff\xff", b"cccc"], [1] * 4, [1] * 4),
        ]
        with mock.patch.dict(os.environ, {"TQEX_TEST_STRING_FINGERPRINT_BITS": "0"}):
            cpu_result = self.run_string_case(-1, morsels)
            cuda_result = self.run_string_case(0, morsels)
        self.assertEqual(cuda_result["exported_strings"], cpu_result["exported_strings"])
        self.assertEqual(cuda_result["counts"], cpu_result["counts"])
        self.assertEqual(cuda_result["group_count"], cpu_result["group_count"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_string_merge_keeps_payloads_across_block_boundaries(self):
        keys = [i.to_bytes(2, 'little') + b'\xff' * (i % 5) for i in range(607)]
        morsels = []
        for subset in (keys[::2], keys[1:150:2], keys[151::2], list(reversed(keys))):
            morsels.append((subset, [1] * len(subset), [1] * len(subset)))
        for bits in ('2', '64'):
            with self.subTest(bits=bits), mock.patch.dict(os.environ, {'TQEX_TEST_STRING_FINGERPRINT_BITS': bits}):
                self.assertEqual(self.run_string_case(0, morsels), self.run_string_case(-1, morsels))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_lookup_checks_raw_bytes_across_multiple_sorted_runs(self):
        keys = [b"\x00key\xff" + bytes([i]) for i in range(20)]
        morsels = []
        for i in range(9):
            rows = [keys[i], keys[i + 9], keys[0], b"", b"null", keys[19]]
            morsels.append((rows, [1, 1, 1, 1, 0, 1], [1, 1, 1, 1, 1, 0]))
        rows = list(reversed(keys))
        morsels.append((rows, [1] * len(rows), [1] * len(rows)))
        for bits in ("0", "2", "64"):
            with self.subTest(bits=bits), mock.patch.dict(
                os.environ, {"TQEX_TEST_STRING_FINGERPRINT_BITS": bits}
            ):
                self.assertEqual(self.run_string_case(0, morsels), self.run_string_case(-1, morsels))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_string_slices_with_selection_holes_and_long_collision_keys(self):
        stem = b"https://example.org/" + b"x" * 4096 + b"\x00"
        a, b = stem + b"a", stem + b"\xff"
        morsels = [
            ([b, b"filtered-out", a, b, b"", b"invalid"],
             [1, 1, 1, 1, 1, 0], [1, 0, 1, 1, 1, 1]),
            ([b"", a, b"ignored", b, stem, a],
             [1, 1, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1]),
        ]
        for bits in ("64", "0"):
            with self.subTest(bits=bits), mock.patch.dict(
                os.environ, {"TQEX_TEST_STRING_FINGERPRINT_BITS": bits}
            ):
                cpu_result = self.run_string_case(-1, morsels)
                gpu_result = self.run_string_case(0, morsels)
                self.assertEqual(gpu_result, cpu_result)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_string_fingerprints_keep_unaligned_slices_exact(self):
        # Offset 8 falls between the original sampling windows for length 256.
        a = b"x" * 256
        b = a[:8] + b"\xff" + a[9:]
        boundaries = [b"x" * (length - 1) + b"\x00" for length in (7, 8, 9, 15, 16, 17)]
        first = [b"pad", a, b, *boundaries, a]
        second = [b"z", b, a, *reversed(boundaries), b]
        morsels = [
            (values, [1] * len(values), [0] + [1] * (len(values) - 1))
            for values in (first, second)
        ]
        self.assertEqual(self.run_string_case(0, morsels), self.run_string_case(-1, morsels))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_packed_representatives_cross_lane_and_block_boundaries(self):
        rows = [bytes([i]) + b"\xff\x00" * i for i in range(34)] + [b"", b"z" * 65537]
        morsels = [
            (values, [i != 2 for i in range(len(values))],
             [i != 5 for i in range(len(values))])
            for values in (rows, list(reversed(rows)))
        ]
        self.assertEqual(self.run_string_case(0, morsels), self.run_string_case(-1, morsels))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_string_contended_first_occurrence_across_blocks(self):
        hot = [b"z\xff", b"", b"\x00a", b"other"]
        rows = [hot[(i // 17 + i % 3) % len(hot)] for i in range(8193)]
        morsels = [(values, [i % 113 != 1 for i in range(len(values))],
                    [i % 7 != 0 for i in range(len(values))])
                   for values in (rows, [b"new"] + rows[::-1])]
        keys, counts, _, null_id = self.expected_string_from_morsels(morsels)
        for bits in ("0", "64"):
            with self.subTest(bits=bits), mock.patch.dict(os.environ, {"TQEX_TEST_STRING_FINGERPRINT_BITS": bits}):
                actual = self.run_string_case(0, morsels)
                self.assertEqual((actual["exported_strings"], actual["counts"], actual["null_group_id"]),
                                 (keys, counts, null_id))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_string_representatives_preserve_discovery_order(self):
        prefix = b"x" * 128
        z, a = prefix + b"z", prefix + b"a"
        morsels = [
            ([a, z, b"null", a, z, b"", a, b"null"],
             [1, 1, 0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1, 1]),
            ([b"b", a, b"c", b"null", b"b", z, b"d", b"c"],
             [1, 1, 1, 0, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1, 1, 0]),
            ([a, b"", z], [1, 1, 1], [1, 1, 1]),
        ]
        for bits in ("64", "0"):
            with self.subTest(bits=bits), mock.patch.dict(
                os.environ, {"TQEX_TEST_STRING_FINGERPRINT_BITS": bits}
            ):
                for device in (-1, 0):
                    with self.subTest(device=device):
                        result = self.run_string_case(device, morsels)
                        self.assertEqual(result["dense_string_history"], [
                            [z, b"", a, b""],
                            [z, b"", a, b"", b"b", b"d"],
                            [z, b"", a, b"", b"b", b"d"],
                        ])
                        self.assertEqual(result["null_group_id"], 1)
                        self.assertEqual(result["counts"], [4, 3, 4, 2, 2, 1])


if __name__ == "__main__":
    unittest.main()
