import ctypes
import os
import random
import re
import statistics
import sys
import time
import unittest
from pathlib import Path

import duckdb
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_transform_c_api.cpp"
HEADER = PROJECT_ROOT / "native" / "include" / "tqex_string_transform_c_api.h"
LIBTORCH_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME
ERROR_CAPACITY = 256


class TransformKind:
    UTF8_CODEPOINT_LENGTH = 1
    URL_HOST_EXTRACT = 2
    UTF8_SUBSTRING = 3
    BYTE_LENGTH = 4


class BatchScalarType:
    INT32 = 1
    INT64 = 2
    STRING = 6


class FilterClauseKind:
    COMPARE = 1


class FilterCompareKind:
    EQ = 1


class TransformSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("start", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("max_output_payload_bytes", ctypes.c_int64),
        ("max_temporary_payload_bytes", ctypes.c_int64),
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


class TransformState(ctypes.Structure):
    pass


class TransformDictionaryResult(ctypes.Structure):
    pass


class TransformDictionarySelectedExport(ctypes.Structure):
    pass


class TransformDictionarySelectedView(ctypes.Structure):
    _fields_ = [
        ("offsets", ctypes.POINTER(ctypes.c_int64)),
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
        ("row_count", ctypes.c_int64),
        ("byte_count", ctypes.c_int64),
    ]


class TransformDictionaryInfo(ctypes.Structure):
    _fields_ = [
        ("source_domain_id", ctypes.c_uint64),
        ("derived_domain_id", ctypes.c_uint64),
        ("source_cardinality", ctypes.c_int64),
        ("derived_cardinality", ctypes.c_int64),
        ("derived_string_bytes", ctypes.c_int64),
        ("resident_payload_bytes", ctypes.c_int64),
        ("source_semantics", ctypes.c_int32),
        ("derived_semantics", ctypes.c_int32),
        ("transform_kind", ctypes.c_int32),
        ("lineage_version", ctypes.c_uint32),
    ]


class DictionaryState(ctypes.Structure):
    pass


class GroupKeyState(ctypes.Structure):
    pass


class FilterState(ctypes.Structure):
    pass


class BatchColumnExport(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("row_count", ctypes.c_int64),
        ("values_bytes", ctypes.c_int64),
        ("validity_bytes", ctypes.c_int64),
        ("offsets_count", ctypes.c_int64),
        ("string_bytes", ctypes.c_int64),
    ]


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


def _raw(value):
    return value if isinstance(value, bytes) else value.encode("utf-8")


def _old_tqex_character_length(value):
    return len(value) - sum((byte & 0xC0) == 0x80 for byte in value)


_DOMAIN_PATTERN_TEXT = r"^https?://(?:www\.)?([^/]+)/.*$"
_DOMAIN_REPLACEMENT_TEXT = r"\1"
_DOMAIN_ORACLE = re.compile(rb"^https?://(?:www\.)?([^/]+)/[^\n]*\Z")


def _referer_domain_oracle(value):
    match = _DOMAIN_ORACLE.match(value)
    return match.group(1) if match else value


def _utf8_substring_oracle(value, start, length):
    return value.decode("utf-8")[start - 1 : start - 1 + length].encode("utf-8")


def _substring_output_payload(values, start, length):
    output_bytes = sum(
        len(_utf8_substring_oracle(_raw(value), start, length))
        for value in values
    )
    return (len(values) + 1) * 8 + output_bytes + len(values)


def _substring_temporary_payload(values):
    return (
        4096
        + 96 * sum(len(_raw(value)) for value in values)
        + 160 * len(values)
    )


def _discovery_categories(values, validity, selection):
    categories = []
    seen = set()
    for value, valid, selected in zip(values, validity, selection):
        if not selected:
            continue
        key = value if valid else None
        if key not in seen:
            seen.add(key)
            categories.append(key)
    return categories


class StringTransformCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_library_path = cls._resolve_base_library()
        # Loading the production library globally makes the resident batch and
        # group-key test boundaries available to an isolated transform build.
        cls.base = ctypes.CDLL(
            str(cls.base_library_path), mode=getattr(ctypes, "RTLD_GLOBAL", 0)
        )
        configured_transform = os.environ.get("TQEX_STRING_TRANSFORM_LIBRARY")
        cls.transform_library_path = (
            Path(configured_transform).expanduser().resolve()
            if configured_transform
            else cls.base_library_path
        )
        if not cls.transform_library_path.is_file():
            raise unittest.SkipTest("string transform shared library has not been built")
        cls.transform = ctypes.CDLL(str(cls.transform_library_path))
        if not hasattr(cls.transform, "tqex_string_transform_c_api_version"):
            raise AssertionError(
                "built LibTorch shared library is missing string transform ABI"
            )
        cls._configure_transform_api()
        cls._configure_base_api()

    @staticmethod
    def _resolve_base_library():
        configured = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        path = (
            Path(configured).expanduser().resolve()
            if configured
            else DEFAULT_LIBRARY.resolve()
        )
        if not path.is_file():
            raise unittest.SkipTest("LibTorch shared library has not been built")
        return path

    @classmethod
    def _configure_transform_api(cls):
        lib = cls.transform
        lib.tqex_string_transform_c_api_version.restype = ctypes.c_uint32
        lib.tqex_string_transform_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_backend_available.restype = ctypes.c_int32
        lib.tqex_string_transform_state_create.argtypes = [
            ctypes.POINTER(TransformSpec),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(TransformState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_state_create.restype = ctypes.c_int32
        lib.tqex_string_transform_state_evaluate_batch.argtypes = [
            ctypes.POINTER(TransformState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_state_evaluate_batch.restype = ctypes.c_int32
        lib.tqex_string_transform_state_evaluate_dictionary_batch.argtypes = [
            ctypes.POINTER(TransformState),
            ctypes.POINTER(DictionaryState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_state_evaluate_dictionary_batch.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_transform_state_prepare_dictionary_result.argtypes = [
            ctypes.POINTER(TransformState),
            ctypes.POINTER(DictionaryState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(TransformDictionaryResult)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_state_prepare_dictionary_result.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_transform_dictionary_result_apply_codes_batch.argtypes = [
            ctypes.POINTER(TransformDictionaryResult),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_dictionary_result_apply_codes_batch.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_transform_dictionary_result_apply_source_lengths_batch.argtypes = [
            ctypes.POINTER(TransformDictionaryResult),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_dictionary_result_apply_source_lengths_batch.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_transform_dictionary_result_info.argtypes = [
            ctypes.POINTER(TransformDictionaryResult),
            ctypes.POINTER(TransformDictionaryInfo),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_dictionary_result_info.restype = ctypes.c_int32
        lib.tqex_string_transform_dictionary_result_copy_categories.argtypes = [
            ctypes.POINTER(TransformDictionaryResult),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_dictionary_result_copy_categories.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_transform_dictionary_result_export_selected.argtypes = [
            ctypes.POINTER(TransformDictionaryResult),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(TransformDictionarySelectedExport)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_dictionary_result_export_selected.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_transform_dictionary_selected_export_view.argtypes = [
            ctypes.POINTER(TransformDictionarySelectedExport),
            ctypes.POINTER(TransformDictionarySelectedView),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_transform_dictionary_selected_export_view.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_transform_dictionary_selected_export_destroy.argtypes = [
            ctypes.POINTER(TransformDictionarySelectedExport)
        ]
        lib.tqex_string_transform_dictionary_result_destroy.argtypes = [
            ctypes.POINTER(TransformDictionaryResult)
        ]
        lib.tqex_string_transform_state_destroy.argtypes = [
            ctypes.POINTER(TransformState)
        ]

    @classmethod
    def _configure_base_api(cls):
        lib = cls.base
        lib.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_create.restype = ctypes.c_int32
        lib.tqex_batch_add_column.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_add_column.restype = ctypes.c_int32
        lib.tqex_batch_add_string_column.argtypes = [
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
        lib.tqex_batch_add_string_column.restype = ctypes.c_int32
        lib.tqex_batch_export_column_metadata.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(BatchColumnExport),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_export_column_metadata.restype = ctypes.c_int32
        lib.tqex_batch_gather_column.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_gather_column.restype = ctypes.c_int32
        lib.tqex_batch_attach_dictionary_domain.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
        lib.tqex_batch_truncate_columns.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_truncate_columns.restype = ctypes.c_int32
        lib.tqex_batch_export_selection.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_export_selection.restype = ctypes.c_int32
        lib.tqex_batch_reset_selection.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_reset_selection.restype = ctypes.c_int32
        lib.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

        lib.tqex_string_dictionary_state_create_bounded.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(DictionaryState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_dictionary_state_create_bounded.restype = ctypes.c_int32
        lib.tqex_string_dictionary_state_update_batch.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_dictionary_state_update_batch.restype = ctypes.c_int32
        lib.tqex_string_dictionary_state_finalize.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_dictionary_state_finalize.restype = ctypes.c_int32
        lib.tqex_string_dictionary_state_attach_batch.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_dictionary_state_attach_batch.restype = ctypes.c_int32
        lib.tqex_string_dictionary_state_domain_info.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_dictionary_state_domain_info.restype = ctypes.c_int32
        lib.tqex_string_dictionary_state_current_live_payload_bytes.argtypes = [
            ctypes.POINTER(DictionaryState)
        ]
        lib.tqex_string_dictionary_state_current_live_payload_bytes.restype = (
            ctypes.c_int64
        )
        lib.tqex_string_dictionary_state_destroy.argtypes = [
            ctypes.POINTER(DictionaryState)
        ]

        lib.tqex_filter_state_create.argtypes = [
            ctypes.POINTER(FilterClause),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(FilterState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_filter_state_create.restype = ctypes.c_int32
        lib.tqex_filter_state_evaluate_batch.argtypes = [
            ctypes.POINTER(FilterState),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_filter_state_evaluate_batch.restype = ctypes.c_int32
        lib.tqex_filter_state_destroy.argtypes = [ctypes.POINTER(FilterState)]

        lib.tqex_group_key_state_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(GroupKeyState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_group_key_state_create.restype = ctypes.c_int32
        lib.tqex_group_key_state_encode_batch.argtypes = [
            ctypes.POINTER(GroupKeyState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_group_key_state_encode_batch.restype = ctypes.c_int32
        lib.tqex_group_key_active_group_count.argtypes = [
            ctypes.POINTER(GroupKeyState)
        ]
        lib.tqex_group_key_active_group_count.restype = ctypes.c_int64
        lib.tqex_group_key_null_group_id.argtypes = [
            ctypes.POINTER(GroupKeyState)
        ]
        lib.tqex_group_key_null_group_id.restype = ctypes.c_int64
        lib.tqex_group_key_state_export_dense_keys.argtypes = [
            ctypes.POINTER(GroupKeyState),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_group_key_state_export_dense_keys.restype = ctypes.c_int32
        lib.tqex_group_key_state_export_dense_strings.argtypes = [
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
        lib.tqex_group_key_state_export_dense_strings.restype = ctypes.c_int32
        lib.tqex_group_key_state_destroy.argtypes = [
            ctypes.POINTER(GroupKeyState)
        ]

    @staticmethod
    def _error(error):
        return error.value.decode("utf-8", errors="replace")

    def _create_batch(self, values, validity, device_index):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_create(
            len(values), device_index, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))
        payload = bytearray()
        offsets = [0]
        for value in values:
            payload.extend(_raw(value))
            offsets.append(len(payload))
        offsets_buffer = (ctypes.c_int64 * len(offsets))(*offsets)
        bytes_buffer = (
            (ctypes.c_uint8 * len(payload))(*payload) if payload else None
        )
        validity_buffer = (ctypes.c_uint8 * len(validity))(*validity)
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_add_string_column(
            batch,
            offsets_buffer,
            bytes_buffer,
            len(payload),
            validity_buffer,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return batch, slot.value, len(payload)

    def _apply_selection(self, batch, selection, device_index):
        values = (ctypes.c_int32 * len(selection))(*selection)
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_add_column(
            batch,
            ctypes.cast(values, ctypes.c_void_p),
            BatchScalarType.INT32,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        selected_value = ctypes.c_int32(1)
        clause = FilterClause(
            FilterClauseKind.COMPARE,
            0,
            FilterCompareKind.EQ,
            BatchScalarType.INT32,
            ctypes.cast(ctypes.pointer(selected_value), ctypes.c_void_p),
            None,
            0,
            -1,
            -1,
        )
        state = ctypes.POINTER(FilterState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_filter_state_create(
            ctypes.byref(clause),
            1,
            0,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        try:
            slots = (ctypes.c_int32 * 1)(slot.value)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.base.tqex_filter_state_evaluate_batch(
                state, batch, slots, 1, error, len(error)
            )
            self.assertEqual(status, 0, self._error(error))
        finally:
            self.base.tqex_filter_state_destroy(state)

    def _selection(self, batch, capacity):
        rows = (ctypes.c_int64 * capacity)()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_export_selection(
            batch, rows, capacity, ctypes.byref(written), error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))
        return list(rows[: written.value])

    def _create_transform(
        self,
        kind,
        device_index,
        *,
        start=0,
        length=0,
        max_output_payload_bytes=0,
        max_temporary_payload_bytes=0,
    ):
        state = ctypes.POINTER(TransformState)()
        spec = TransformSpec(
            kind,
            0,
            start,
            length,
            max_output_payload_bytes,
            max_temporary_payload_bytes,
        )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.transform.tqex_string_transform_state_create(
            ctypes.byref(spec),
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return state

    def _create_transform_failure(
        self,
        kind,
        device_index,
        *,
        start=0,
        length=0,
        max_output_payload_bytes=0,
        max_temporary_payload_bytes=0,
    ):
        state = ctypes.POINTER(TransformState)()
        spec = TransformSpec(
            kind,
            0,
            start,
            length,
            max_output_payload_bytes,
            max_temporary_payload_bytes,
        )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.transform.tqex_string_transform_state_create(
            ctypes.byref(spec),
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 1)
        self.assertFalse(bool(state))
        message = self._error(error)
        self.assertTrue(message)
        return message

    def _assert_legacy_url_host_extract_rejected(self, device_index):
        message = self._create_transform_failure(
            TransformKind.URL_HOST_EXTRACT, device_index
        )
        self.assertIn("hardcoded URL transform removed", message)
        self.assertIn("TqexDelimitedCaptureSpec", message)
        return message

    def _evaluate(self, state, batch, input_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.transform.tqex_string_transform_state_evaluate_batch(
            state,
            batch,
            input_slot,
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return output_slot.value

    def _evaluate_failure(self, state, batch, input_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.transform.tqex_string_transform_state_evaluate_batch(
            state,
            batch,
            input_slot,
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 1)
        self.assertEqual(output_slot.value, -1)
        self.assertTrue(self._error(error))
        return self._error(error)

    def _create_dictionary(self, batch, row_slot, string_slot, values, device_index):
        dictionary = ctypes.POINTER(DictionaryState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_string_dictionary_state_create_bounded(
            len(values),
            len(values),
            sum(len(_raw(value)) for value in values),
            1 << 30,
            device_index,
            ctypes.byref(dictionary),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        status = self.base.tqex_string_dictionary_state_update_batch(
            dictionary,
            batch,
            row_slot,
            string_slot,
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        status = self.base.tqex_string_dictionary_state_finalize(
            dictionary, len(values), error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))
        return dictionary

    def _add_row_ids(self, batch, row_count, device_index):
        row_ids = (ctypes.c_int64 * row_count)(*range(row_count))
        row_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_add_column(
            batch,
            ctypes.cast(row_ids, ctypes.c_void_p),
            BatchScalarType.INT64,
            None,
            ctypes.byref(row_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return row_slot.value

    def _attach_dictionary(self, dictionary, batch, row_slot, string_slot):
        attached = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_string_dictionary_state_attach_batch(
            dictionary,
            batch,
            row_slot,
            string_slot,
            1 << 30,
            ctypes.byref(attached),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))

    def _evaluate_dictionary(self, transform, dictionary, batch, input_slot, budget):
        output_slot = ctypes.c_int32(-1)
        used_lut = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.transform.tqex_string_transform_state_evaluate_dictionary_batch(
            transform,
            dictionary,
            batch,
            input_slot,
            budget,
            ctypes.byref(output_slot),
            ctypes.byref(used_lut),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return output_slot.value, used_lut.value

    def _gather_int64(self, batch, output_slot, row_count):
        metadata = BatchColumnExport()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_export_column_metadata(
            batch,
            output_slot,
            1,
            None,
            0,
            ctypes.byref(metadata),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        values = (ctypes.c_int64 * row_count)()
        validity = (ctypes.c_uint8 * row_count)()
        status = self.base.tqex_batch_gather_column(
            batch,
            output_slot,
            1,
            None,
            0,
            ctypes.cast(values, ctypes.c_void_p),
            ctypes.sizeof(values),
            validity,
            ctypes.sizeof(validity),
            None,
            0,
            None,
            0,
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        self.assertEqual(metadata.scalar_type, BatchScalarType.INT64)
        return list(values), list(validity)

    def _gather_int32(self, batch, output_slot, row_count):
        metadata = BatchColumnExport()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_export_column_metadata(
            batch,
            output_slot,
            1,
            None,
            0,
            ctypes.byref(metadata),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        values = (ctypes.c_int32 * row_count)()
        validity = (ctypes.c_uint8 * row_count)()
        status = self.base.tqex_batch_gather_column(
            batch,
            output_slot,
            1,
            None,
            0,
            ctypes.cast(values, ctypes.c_void_p),
            ctypes.sizeof(values),
            validity,
            ctypes.sizeof(validity),
            None,
            0,
            None,
            0,
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        self.assertEqual(metadata.scalar_type, BatchScalarType.INT32)
        return list(values), list(validity)

    def _prepare_dictionary_result_failure(
        self, transform, dictionary, batch, source_slot, budget=1 << 30
    ):
        result = ctypes.POINTER(TransformDictionaryResult)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.transform.tqex_string_transform_state_prepare_dictionary_result(
            transform,
            dictionary,
            batch,
            source_slot,
            budget,
            ctypes.byref(result),
            error,
            len(error),
        )
        self.assertEqual(status, 1)
        self.assertFalse(bool(result))
        message = self._error(error)
        self.assertTrue(message)
        return message

    def _truncate_columns(self, batch, raw_column_count):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_truncate_columns(
            batch, raw_column_count, error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))

    def _output_categories(
        self, batch, output_slot, scalar_type, device_index, byte_capacity
    ):
        state = ctypes.POINTER(GroupKeyState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_group_key_state_create(
            scalar_type,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        try:
            encoded_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.base.tqex_group_key_state_encode_batch(
                state,
                batch,
                output_slot,
                ctypes.byref(encoded_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error(error))
            group_count = self.base.tqex_group_key_active_group_count(state)
            null_group = self.base.tqex_group_key_null_group_id(state)
            if group_count == 0:
                self.assertEqual(null_group, -1)
                return []
            if scalar_type == BatchScalarType.INT64:
                values = (ctypes.c_int64 * group_count)()
                written = ctypes.c_int64(-1)
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.base.tqex_group_key_state_export_dense_keys(
                    state,
                    0,
                    values if group_count else None,
                    group_count,
                    ctypes.byref(written),
                    error,
                    len(error),
                )
                self.assertEqual(status, 0, self._error(error))
                result = list(values[: written.value])
            else:
                offsets = (ctypes.c_int64 * (group_count + 1))()
                capacity = max(byte_capacity, 1)
                payload = (ctypes.c_uint8 * capacity)()
                offsets_written = ctypes.c_int64(-1)
                bytes_written = ctypes.c_int64(-1)
                exported_null = ctypes.c_int64(-1)
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.base.tqex_group_key_state_export_dense_strings(
                    state,
                    0,
                    offsets if group_count else None,
                    group_count + 1,
                    payload,
                    capacity,
                    ctypes.byref(offsets_written),
                    ctypes.byref(bytes_written),
                    ctypes.byref(exported_null),
                    error,
                    len(error),
                )
                self.assertEqual(status, 0, self._error(error))
                self.assertEqual(offsets_written.value, group_count + 1)
                self.assertEqual(exported_null.value, null_group)
                raw = bytes(payload[: bytes_written.value])
                result = [
                    raw[offsets[index] : offsets[index + 1]]
                    for index in range(group_count)
                ]
            if null_group >= 0:
                result[null_group] = None
            return result
        finally:
            self.base.tqex_group_key_state_destroy(state)

    def _run_case(
        self,
        kind,
        values,
        validity=None,
        selection=None,
        device_index=-1,
        reset_selection=False,
        start=0,
        length=0,
        max_output_payload_bytes=0,
        max_temporary_payload_bytes=0,
    ):
        values = [_raw(value) for value in values]
        validity = list(validity or [1] * len(values))
        selection = list(selection or [1] * len(values))
        batch, input_slot, byte_capacity = self._create_batch(
            values, validity, device_index
        )
        try:
            if not all(selection):
                self._apply_selection(batch, selection, device_index)
            selection_before = self._selection(batch, len(values))
            transform = self._create_transform(
                kind,
                device_index,
                start=start,
                length=length,
                max_output_payload_bytes=max_output_payload_bytes,
                max_temporary_payload_bytes=max_temporary_payload_bytes,
            )
            try:
                output_slot = self._evaluate(transform, batch, input_slot)
            finally:
                self.transform.tqex_string_transform_state_destroy(transform)
            selection_after = self._selection(batch, len(values))
            scalar_type = (
                BatchScalarType.INT64
                if kind in (TransformKind.UTF8_CODEPOINT_LENGTH, TransformKind.BYTE_LENGTH)
                else BatchScalarType.STRING
            )
            categories = self._output_categories(
                batch,
                output_slot,
                scalar_type,
                device_index,
                byte_capacity,
            )
            reset_categories = None
            if reset_selection:
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.base.tqex_batch_reset_selection(
                    batch, error, len(error)
                )
                self.assertEqual(status, 0, self._error(error))
                reset_categories = self._output_categories(
                    batch,
                    output_slot,
                    scalar_type,
                    device_index,
                    byte_capacity,
                )
            return {
                "categories": categories,
                "reset_categories": reset_categories,
                "selection_before": selection_before,
                "selection_after": selection_after,
            }
        finally:
            self.base.tqex_batch_destroy(batch)

    def test_version_backend_and_spec_are_strict(self):
        self.assertEqual(self.transform.tqex_string_transform_c_api_version(), 4)
        self.assertEqual(ctypes.sizeof(TransformSpec), 40)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.transform.tqex_string_transform_backend_available(
                -1, error, len(error)
            ),
            1,
            self._error(error),
        )
        invalid_specs = (
            TransformSpec(99, 0, 0, 0, 0, 0),
            TransformSpec(1, 1, 0, 0, 0, 0),
            TransformSpec(TransformKind.UTF8_SUBSTRING, 0, 0, 1, 64, 4096),
            TransformSpec(TransformKind.UTF8_SUBSTRING, 0, 1, -1, 64, 4096),
            TransformSpec(TransformKind.UTF8_SUBSTRING, 0, 1, 1, -1, 4096),
        )
        for spec in invalid_specs:
            state = ctypes.POINTER(TransformState)()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.transform.tqex_string_transform_state_create(
                ctypes.byref(spec), -1, ctypes.byref(state), error, len(error)
            )
            self.assertEqual(status, 1)
            self.assertFalse(bool(state))
            self.assertTrue(self._error(error))
        self._assert_legacy_url_host_extract_rejected(-1)

    def test_utf8_length_matches_old_tqex_continuation_byte_semantics(self):
        values = [
            b"",
            b"A",
            "é",
            "中",
            "😀",
            "e\u0301",
            b"a\x00b",
            b"\x80",
            b"\xc0\x80",
            b"\xff",
            b"null-value",
        ]
        validity = [1] * 10 + [0]
        expected_values = [
            _old_tqex_character_length(_raw(value)) for value in values
        ]
        expected = _discovery_categories(
            expected_values, validity, [1] * len(values)
        )
        result = self._run_case(
            TransformKind.UTF8_CODEPOINT_LENGTH, values, validity=validity
        )
        self.assertEqual(result["categories"], expected)

    def test_byte_length_counts_original_bytes_and_preserves_validity(self):
        values = [b"", "é", "中", "😀", "e\u0301", b"a\x00b", b"\xff", b"null"]
        validity = [1] * 7 + [0]
        selection = [1, 1, 0, 1, 1, 1, 1, 1]
        lengths = [len(_raw(value)) for value in values]
        for device in ([-1, 0] if torch.cuda.is_available() else [-1]):
            with self.subTest(device=device):
                result = self._run_case(
                    TransformKind.BYTE_LENGTH, values, validity=validity,
                    selection=selection, reset_selection=True, device_index=device,
                )
                self.assertCountEqual(
                    result["categories"], _discovery_categories(lengths, validity, selection)
                )
                self.assertCountEqual(
                    result["reset_categories"],
                    _discovery_categories(lengths, validity, [1] * len(values)),
                )
                self.assertEqual(result["selection_before"], result["selection_after"])

    def _run_utf8_length_dictionary_lut_case(self, device_index):
        categories = [b"", b"ascii", "é中😀", b"\x80\xc0\x80\xff"]
        row_count = 256
        values = [categories[index % len(categories)] for index in range(row_count)]
        validity = [0 if index % 257 == 0 else 1 for index in range(row_count)]
        batch, string_slot, _ = self._create_batch(
            values, validity, device_index
        )
        dictionary = transform = None
        try:
            row_slot = self._add_row_ids(batch, row_count, device_index)
            dictionary = self._create_dictionary(
                batch, row_slot, string_slot, values, device_index
            )
            self._attach_dictionary(dictionary, batch, row_slot, string_slot)
            transform = self._create_transform(
                TransformKind.UTF8_CODEPOINT_LENGTH, device_index
            )
            before = self.base.tqex_string_dictionary_state_current_live_payload_bytes(
                dictionary
            )
            first_slot, first_used = self._evaluate_dictionary(
                transform, dictionary, batch, string_slot, 1 << 20
            )
            after_first = self.base.tqex_string_dictionary_state_current_live_payload_bytes(
                dictionary
            )
            second_slot, second_used = self._evaluate_dictionary(
                transform, dictionary, batch, string_slot, 1 << 20
            )
            after_second = self.base.tqex_string_dictionary_state_current_live_payload_bytes(
                dictionary
            )
            self.assertEqual((first_used, second_used), (1, 1))
            self.assertGreater(after_first, before)
            self.assertEqual(after_second, after_first)

            expected_values = [
                _old_tqex_character_length(_raw(value)) for value in values
            ]
            for output_slot in (first_slot, second_slot):
                actual_values, actual_validity = self._gather_int64(
                    batch, output_slot, row_count
                )
                self.assertEqual(actual_values, expected_values)
                self.assertEqual(actual_validity, validity)
            return expected_values, validity
        finally:
            if transform:
                self.transform.tqex_string_transform_state_destroy(transform)
            if dictionary:
                self.base.tqex_string_dictionary_state_destroy(dictionary)
            self.base.tqex_batch_destroy(batch)

    def test_utf8_length_dictionary_lut_reuses_category_work_cpu(self):
        self._run_utf8_length_dictionary_lut_case(-1)

    def _run_code_only_length_replay(self, device_index):
        for values, validity in (
            ([b"abc", "é中😀", b"ignored-null", b""], [1, 1, 0, 1]),
            ([b"ignored-null", b"also-null"], [0, 0]),
        ):
            with self.subTest(validity=validity):
                batch, string_slot, _ = self._create_batch(
                    values, validity, device_index
                )
                dictionary = transform = None
                try:
                    row_slot = self._add_row_ids(batch, len(values), device_index)
                    dictionary = self._create_dictionary(
                        batch, row_slot, string_slot, values, device_index
                    )
                    # Appends slot 2 with immutable dictionary codes and no raw
                    # VARCHAR payload, including canonical zero NULL codes.
                    self._attach_dictionary(dictionary, batch, row_slot, -1)
                    transform = self._create_transform(
                        TransformKind.UTF8_CODEPOINT_LENGTH, device_index
                    )
                    for _ in range(3):
                        output_slot, used = self._evaluate_dictionary(
                            transform, dictionary, batch, 2, 1 << 20
                        )
                        self.assertEqual(used, 1)
                        actual, actual_validity = self._gather_int64(
                            batch, output_slot, len(values)
                        )
                        self.assertEqual(actual_validity, validity)
                        for index, valid in enumerate(validity):
                            if valid:
                                self.assertEqual(
                                    actual[index],
                                    _old_tqex_character_length(_raw(values[index])),
                                )
                        self._truncate_columns(batch, 3)
                    output_slot, _ = self._evaluate_dictionary(
                        transform, dictionary, batch, 2, 1 << 20
                    )
                    self.base.tqex_string_dictionary_state_destroy(dictionary)
                    dictionary = None
                    # Length output and its validity must retain their owners.
                    self.assertEqual(
                        self._gather_int64(batch, output_slot, len(values))[1],
                        validity,
                    )
                finally:
                    if transform:
                        self.transform.tqex_string_transform_state_destroy(transform)
                    if dictionary:
                        self.base.tqex_string_dictionary_state_destroy(dictionary)
                    self.base.tqex_batch_destroy(batch)

    def test_code_only_length_replay_preserves_nulls_and_lifetime_cpu(self):
        self._run_code_only_length_replay(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_code_only_length_replay_preserves_nulls_and_lifetime_cuda(self):
        self._run_code_only_length_replay(0)

    def _run_domain_slice_lut_case(self, device_index):
        self._assert_legacy_url_host_extract_rejected(device_index)
        values = [
            b"http://www.a.example/x",
            b"https://a.example/y",
            b"not-a-url",
            b"",
            b"http://line\nhost/x",
            b"http://nul\x00host/x",
            b"http://\xffhost/x",
            b"http://www.a.example/x",
            b"ignored-null",
        ]
        validity = [1] * 8 + [0]
        batch, slot, _ = self._create_batch(values, validity, device_index)
        dictionary = transform = None
        try:
            row_slot = self._add_row_ids(batch, len(values), device_index)
            dictionary = self._create_dictionary(
                batch, row_slot, slot, values, device_index
            )
            self._attach_dictionary(dictionary, batch, row_slot, slot)
            expected_lengths = _discovery_categories(
                [_old_tqex_character_length(value) for value in values],
                validity,
                [1] * len(values),
            )
            expected_length_rows = [
                _old_tqex_character_length(value) if valid else None
                for value, valid in zip(values, validity)
            ]
            live = None
            # New SQL preparations must share the dictionary-owned length LUT.
            for budget, used in ((0, 0), (1 << 20, 1), (1 << 20, 1)):
                transform = self._create_transform(
                    TransformKind.UTF8_CODEPOINT_LENGTH, device_index
                )
                output, actual_used = self._evaluate_dictionary(
                    transform, dictionary, batch, slot, budget
                )
                self.assertEqual(actual_used, used)
                actual_values, actual_validity = self._gather_int64(
                    batch, output, len(values)
                )
                self.assertEqual(actual_validity, validity)
                self.assertEqual(
                    [
                        val if valid else None
                        for val, valid in zip(actual_values, actual_validity)
                    ],
                    expected_length_rows,
                )
                self.assertCountEqual(
                    self._output_categories(
                        batch, output, BatchScalarType.INT64, device_index, 0
                    ),
                    expected_lengths,
                )
                self.assertEqual(
                    self._selection(batch, len(values)),
                    list(range(len(values))),
                )
                current = self.base.tqex_string_dictionary_state_current_live_payload_bytes(
                    dictionary
                )
                if live is not None:
                    self.assertEqual(current, live)
                if used:
                    live = current
                self.transform.tqex_string_transform_state_destroy(transform)
                transform = None
                self._truncate_columns(batch, 2)

            expected_bytes = _discovery_categories(
                [len(value) for value in values], validity, [1] * len(values)
            )
            expected_byte_rows = [
                len(value) if valid else None
                for value, valid in zip(values, validity)
            ]
            transform = self._create_transform(
                TransformKind.BYTE_LENGTH, device_index
            )
            output, actual_used = self._evaluate_dictionary(
                transform, dictionary, batch, slot, 1 << 20
            )
            self.assertEqual(actual_used, 0)
            actual_bytes, actual_byte_validity = self._gather_int64(
                batch, output, len(values)
            )
            self.assertEqual(actual_byte_validity, validity)
            self.assertEqual(
                [
                    val if valid else None
                    for val, valid in zip(actual_bytes, actual_byte_validity)
                ],
                expected_byte_rows,
            )
            self.assertCountEqual(
                self._output_categories(
                    batch, output, BatchScalarType.INT64, device_index, 0
                ),
                expected_bytes,
            )
            self.assertEqual(
                self._selection(batch, len(values)),
                list(range(len(values))),
            )
            self.transform.tqex_string_transform_state_destroy(transform)
            transform = None
            self._truncate_columns(batch, 2)
        finally:
            if transform:
                self.transform.tqex_string_transform_state_destroy(transform)
            if dictionary:
                self.base.tqex_string_dictionary_state_destroy(dictionary)
            self.base.tqex_batch_destroy(batch)

    def test_domain_slice_lut_reuses_sql_preparations_cpu(self):
        self._run_domain_slice_lut_case(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_domain_slice_lut_reuses_sql_preparations_cuda(self):
        self._run_domain_slice_lut_case(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_utf8_length_dictionary_lut_matches_cpu_on_cuda(self):
        self.assertEqual(
            self._run_utf8_length_dictionary_lut_case(0),
            self._run_utf8_length_dictionary_lut_case(-1),
        )

    @unittest.skipUnless(
        os.environ.get("TQEX_RUN_STRING_TRANSFORM_LUT_AB") == "1",
        "set TQEX_RUN_STRING_TRANSFORM_LUT_AB=1 for the focused A/B",
    )
    def test_utf8_length_dictionary_lut_microbenchmark(self):
        device_index = int(
            os.environ.get("TQEX_STRING_TRANSFORM_LUT_AB_DEVICE", "-1")
        )
        row_count = int(
            os.environ.get("TQEX_STRING_TRANSFORM_LUT_AB_ROWS", str(1 << 20))
        )
        category_count = 128
        categories = [
            f"category-{index:03d}-".encode() + "é中😀".encode() * 4
            for index in range(category_count)
        ]

        build, build_string_slot, _ = self._create_batch(
            categories, [1] * category_count, device_index
        )
        dictionary = transform = query = None
        try:
            build_row_slot = self._add_row_ids(
                build, category_count, device_index
            )
            dictionary = self._create_dictionary(
                build,
                build_row_slot,
                build_string_slot,
                categories,
                device_index,
            )
            domain = DictionaryDomain()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.base.tqex_string_dictionary_state_domain_info(
                dictionary, ctypes.byref(domain), error, len(error)
            )
            self.assertEqual(status, 0, self._error(error))

            values = [categories[index % category_count] for index in range(row_count)]
            query, string_slot, _ = self._create_batch(
                values, [1] * row_count, device_index
            )
            codes = (ctypes.c_int32 * row_count)(
                *(index % category_count for index in range(row_count))
            )
            status = self.base.tqex_batch_attach_dictionary_domain(
                query,
                string_slot,
                codes,
                row_count,
                ctypes.byref(domain),
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error(error))
            transform = self._create_transform(
                TransformKind.UTF8_CODEPOINT_LENGTH, device_index
            )

            def synchronize():
                if device_index >= 0:
                    torch.cuda.synchronize(device_index)

            def timed(evaluator):
                samples = []
                for _ in range(5):
                    self._truncate_columns(query, 1)
                    synchronize()
                    started = time.perf_counter()
                    evaluator()
                    synchronize()
                    samples.append((time.perf_counter() - started) * 1000.0)
                return statistics.median(samples)

            self._evaluate_dictionary(
                transform, dictionary, query, string_slot, 1 << 20
            )
            self._truncate_columns(query, 1)
            raw_ms = timed(lambda: self._evaluate(transform, query, string_slot))
            lut_ms = timed(
                lambda: self._evaluate_dictionary(
                    transform, dictionary, query, string_slot, 1 << 20
                )
            )
            self.assertLess(lut_ms, raw_ms)
            print(
                "utf8-length-category-lut "
                f"device={device_index} rows={row_count} categories={category_count} "
                f"raw_ms={raw_ms:.3f} lut_ms={lut_ms:.3f} "
                f"speedup={raw_ms / lut_ms:.3f}x"
            )
        finally:
            if transform:
                self.transform.tqex_string_transform_state_destroy(transform)
            if dictionary:
                self.base.tqex_string_dictionary_state_destroy(dictionary)
            if query:
                self.base.tqex_batch_destroy(query)
            self.base.tqex_batch_destroy(build)

    def test_utf8_substring_uses_one_based_strict_codepoint_semantics(self):
        values = [
            b"",
            b"A",
            "é中😀",
            "e\u0301x",
            b"a\x00b",
            "短",
            b"abcd",
            b"ignored-null",
        ]
        validity = [1] * (len(values) - 1) + [0]
        selection = [1, 1, 1, 1, 1, 0, 1, 1]
        start = 2
        length = 2
        transformed = [
            _utf8_substring_oracle(_raw(value), start, length)
            for value in values
        ]
        expected = _discovery_categories(transformed, validity, selection)
        expected_after_reset = _discovery_categories(
            transformed, validity, [1] * len(values)
        )
        result = self._run_case(
            TransformKind.UTF8_SUBSTRING,
            values,
            validity=validity,
            selection=selection,
            reset_selection=True,
            start=start,
            length=length,
            max_output_payload_bytes=_substring_output_payload(
                values, start, length
            ),
            max_temporary_payload_bytes=_substring_temporary_payload(values),
        )
        self.assertEqual(result["categories"], expected)
        self.assertEqual(result["reset_categories"], expected_after_reset)
        self.assertEqual(result["selection_before"], [0, 1, 2, 3, 4, 6, 7])
        self.assertEqual(result["selection_after"], result["selection_before"])
        self.assertIn("\u0301x".encode("utf-8"), result["categories"])
        self.assertIn(b"\x00b", result["categories"])

    def test_utf8_substring_malformed_and_budget_smoke(self):
        malformed = [b"\xed\xa0\x80"]
        malformed_batch, malformed_slot, _ = self._create_batch(
            malformed, [1], -1
        )
        malformed_transform = self._create_transform(
            TransformKind.UTF8_SUBSTRING,
            -1,
            start=1,
            length=1,
            max_output_payload_bytes=1 << 20,
            max_temporary_payload_bytes=_substring_temporary_payload(
                malformed
            ),
        )
        try:
            message = self._evaluate_failure(
                malformed_transform, malformed_batch, malformed_slot
            )
            self.assertIn("UTF-8", message)
        finally:
            self.transform.tqex_string_transform_state_destroy(
                malformed_transform
            )
            self.base.tqex_batch_destroy(malformed_batch)

        values = ["é中😀", b"abcd", b"a\x00b"]
        start = 2
        length = 2
        output_budget = _substring_output_payload(values, start, length)
        temporary_budget = _substring_temporary_payload(values)
        self._run_case(
            TransformKind.UTF8_SUBSTRING,
            values,
            start=start,
            length=length,
            max_output_payload_bytes=output_budget,
            max_temporary_payload_bytes=temporary_budget,
        )

        for output_limit, temporary_limit, expected_text in (
            (output_budget - 1, temporary_budget, "output payload budget"),
            (output_budget, temporary_budget - 1, "temporary payload budget"),
        ):
            with self.subTest(expected_text=expected_text):
                batch, input_slot, _ = self._create_batch(
                    values, [1] * len(values), -1
                )
                transform = self._create_transform(
                    TransformKind.UTF8_SUBSTRING,
                    -1,
                    start=start,
                    length=length,
                    max_output_payload_bytes=output_limit,
                    max_temporary_payload_bytes=temporary_limit,
                )
                try:
                    message = self._evaluate_failure(
                        transform, batch, input_slot
                    )
                    self.assertIn(expected_text, message)
                finally:
                    self.transform.tqex_string_transform_state_destroy(
                        transform
                    )
                    self.base.tqex_batch_destroy(batch)

    def test_domain_specialization_matches_old_master_edge_rules(self):
        devices = [-1] + ([0] if torch.cuda.is_available() else [])
        for device_index in devices:
            with self.subTest(device_index=device_index):
                self._assert_legacy_url_host_extract_rejected(device_index)

        values = [
            b"http://example.com/path",
            b"https://www.example.org/",
            b"http://www./x",
            b"http://wwwx.example/x",
            b"HTTP://example.com/x",
            b"http://example.com",
            b"ftp://example.com/x",
            b"http:///x",
            b"http://host/path\nrest",
            b"http://ho\nst/x",
            b"http://host/x\n",
            b"http://host/x\r",
            b"http://nul\x00host/x",
            b"http://\xffhost/x",
            b"",
            b"ignored-null",
        ]
        validity = [1] * (len(values) - 1) + [0]
        expected_lengths = _discovery_categories(
            [_old_tqex_character_length(value) for value in values],
            validity,
            [1] * len(values),
        )
        expected_bytes = _discovery_categories(
            [len(value) for value in values],
            validity,
            [1] * len(values),
        )
        for device_index in devices:
            with self.subTest(device_index=device_index, kind="lengths"):
                self.assertCountEqual(
                    self._run_case(
                        TransformKind.UTF8_CODEPOINT_LENGTH,
                        values,
                        validity=validity,
                        device_index=device_index,
                    )["categories"],
                    expected_lengths,
                )
                self.assertCountEqual(
                    self._run_case(
                        TransformKind.BYTE_LENGTH,
                        values,
                        validity=validity,
                        device_index=device_index,
                    )["categories"],
                    expected_bytes,
                )

        utf8_values = [value for value in values if b"\xff" not in value]
        utf8_validity = [1] * (len(utf8_values) - 1) + [0]
        start, sub_len = 1, 10
        expected_substrings = _discovery_categories(
            [
                _utf8_substring_oracle(value, start, sub_len)
                for value in utf8_values
            ],
            utf8_validity,
            [1] * len(utf8_values),
        )
        for device_index in devices:
            with self.subTest(device_index=device_index, kind="substring"):
                self.assertEqual(
                    self._run_case(
                        TransformKind.UTF8_SUBSTRING,
                        utf8_values,
                        validity=utf8_validity,
                        device_index=device_index,
                        start=start,
                        length=sub_len,
                        max_output_payload_bytes=_substring_output_payload(
                            utf8_values, start, sub_len
                        ),
                        max_temporary_payload_bytes=_substring_temporary_payload(
                            utf8_values
                        ),
                    )["categories"],
                    expected_substrings,
                )

    def test_domain_oracle_matches_duckdb_for_anchor_and_byte_edges(self):
        values = [
            "http://host/path",
            "http://ho\nst/x",
            "http://host/x\ny",
            "http://host/x\n",
            "http://host/\n",
            "http://host/x\r",
            "http://www./x",
            "http://www.x/y",
            "http://nul\x00host/x",
            "http://host",
        ]
        connection = duckdb.connect(config={"threads": 1})
        try:
            for value in values:
                with self.subTest(value=repr(value)):
                    actual = connection.execute(
                        "SELECT regexp_replace(?, ?, ?)",
                        [
                            value,
                            _DOMAIN_PATTERN_TEXT,
                            _DOMAIN_REPLACEMENT_TEXT,
                        ],
                    ).fetchone()[0]
                    expected = _referer_domain_oracle(value.encode("utf-8")).decode(
                        "utf-8"
                    )
                    self.assertEqual(actual, expected)
        finally:
            connection.close()

    def test_random_domain_oracle_is_exact_over_raw_bytes(self):
        self._assert_legacy_url_host_extract_rejected(-1)
        rng = random.Random(0x7A11CE)
        values = []
        for index in range(512):
            host = f"h{index:04d}-{rng.randrange(1 << 30):08x}.example".encode()
            kind = index % 8
            if kind == 0:
                value = b"http://" + host + b"/p/" + bytes([index % 251])
            elif kind == 1:
                value = b"https://www." + host + b"/"
            elif kind == 2:
                value = b"http://" + host
            elif kind == 3:
                value = b"HTTP://" + host + b"/x"
            elif kind == 4:
                value = b"http://" + host + b"/x\ny"
            elif kind == 5:
                value = b"http://www./" + host
            elif kind == 6:
                value = b"http://" + host + b"\x00/x"
            else:
                value = b"http://\xff" + host + b"/x"
            values.append(value)
        expected_lengths = _discovery_categories(
            [_old_tqex_character_length(value) for value in values],
            [1] * len(values),
            [1] * len(values),
        )
        expected_bytes = _discovery_categories(
            [len(value) for value in values],
            [1] * len(values),
            [1] * len(values),
        )
        self.assertCountEqual(
            self._run_case(TransformKind.UTF8_CODEPOINT_LENGTH, values)[
                "categories"
            ],
            expected_lengths,
        )
        self.assertCountEqual(
            self._run_case(TransformKind.BYTE_LENGTH, values)["categories"],
            expected_bytes,
        )
        utf8_values = [
            f"row-{index:04d}-é中😀-{rng.randrange(1 << 20):05x}".encode("utf-8")
            for index in range(128)
        ]
        start, sub_len = 5, 8
        expected_substrings = _discovery_categories(
            [
                _utf8_substring_oracle(value, start, sub_len)
                for value in utf8_values
            ],
            [1] * len(utf8_values),
            [1] * len(utf8_values),
        )
        self.assertEqual(
            self._run_case(
                TransformKind.UTF8_SUBSTRING,
                utf8_values,
                start=start,
                length=sub_len,
                max_output_payload_bytes=_substring_output_payload(
                    utf8_values, start, sub_len
                ),
                max_temporary_payload_bytes=_substring_temporary_payload(
                    utf8_values
                ),
            )["categories"],
            expected_substrings,
        )

    def _run_referer_dictionary_result_case(self, device_index):
        create_error = self._assert_legacy_url_host_extract_rejected(
            device_index
        )
        values = [
            b"http://www.alpha.example/x",
            b"http://alpha.example/y",
            "https://www.é.example/path",
            b"http://nul\x00host/x",
            b"http://\xffhost/x",
            b"http://www./x",
            b"not-a-url",
            b"",
            b"http://line\nhost/x",
            b"ignored-null",
        ]
        values = [_raw(value) for value in values]
        validity = [1] * (len(values) - 1) + [0]
        selection = [1] * len(values)
        batch, string_slot, _ = self._create_batch(
            values, validity, device_index
        )
        dictionary = length_transform = byte_transform = None
        try:
            row_slot = self._add_row_ids(batch, len(values), device_index)
            dictionary = self._create_dictionary(
                batch, row_slot, string_slot, values, device_index
            )
            self._attach_dictionary(
                dictionary, batch, row_slot, string_slot
            )
            self._apply_selection(batch, selection, device_index)
            selection_before = self._selection(batch, len(values))
            length_transform = self._create_transform(
                TransformKind.UTF8_CODEPOINT_LENGTH, device_index
            )
            byte_transform = self._create_transform(
                TransformKind.BYTE_LENGTH, device_index
            )

            prepare_error = self._prepare_dictionary_result_failure(
                length_transform, dictionary, batch, string_slot
            )
            self.assertIn("TqexDelimitedCaptureSpec", prepare_error)
            byte_prepare_error = self._prepare_dictionary_result_failure(
                byte_transform, dictionary, batch, string_slot
            )
            self.assertEqual(byte_prepare_error, prepare_error)

            first_slot, first_used = self._evaluate_dictionary(
                length_transform, dictionary, batch, string_slot, 1 << 20
            )
            second_slot, second_used = self._evaluate_dictionary(
                length_transform, dictionary, batch, string_slot, 1 << 20
            )
            self.assertEqual((first_used, second_used), (1, 1))
            lengths, length_validity = self._gather_int64(
                batch, first_slot, len(values)
            )
            reused_lengths, reused_validity = self._gather_int64(
                batch, second_slot, len(values)
            )
            self.assertEqual(length_validity, validity)
            self.assertEqual(reused_validity, validity)
            normalized_lengths = [
                value if valid else None
                for value, valid in zip(lengths, length_validity)
            ]
            self.assertEqual(
                [
                    value if valid else None
                    for value, valid in zip(reused_lengths, reused_validity)
                ],
                normalized_lengths,
            )
            self.assertEqual(
                normalized_lengths,
                [
                    _old_tqex_character_length(value) if valid else None
                    for value, valid in zip(values, validity)
                ],
            )

            bytes_slot, bytes_used = self._evaluate_dictionary(
                byte_transform, dictionary, batch, string_slot, 1 << 20
            )
            self.assertEqual(bytes_used, 0)
            byte_lengths, byte_validity = self._gather_int64(
                batch, bytes_slot, len(values)
            )
            self.assertEqual(byte_validity, validity)
            normalized_byte_lengths = [
                value if valid else None
                for value, valid in zip(byte_lengths, byte_validity)
            ]
            self.assertEqual(
                normalized_byte_lengths,
                [
                    len(value) if valid else None
                    for value, valid in zip(values, validity)
                ],
            )
            self.assertEqual(
                self._selection(batch, len(values)), selection_before
            )

            utf8_values = [value for value in values if b"\xff" not in value]
            utf8_validity = [1] * (len(utf8_values) - 1) + [0]
            start, sub_len = 2, 8
            substring = self._run_case(
                TransformKind.UTF8_SUBSTRING,
                utf8_values,
                validity=utf8_validity,
                device_index=device_index,
                start=start,
                length=sub_len,
                max_output_payload_bytes=_substring_output_payload(
                    utf8_values, start, sub_len
                ),
                max_temporary_payload_bytes=_substring_temporary_payload(
                    utf8_values
                ),
            )
            self.assertEqual(
                substring["categories"],
                _discovery_categories(
                    [
                        _utf8_substring_oracle(value, start, sub_len)
                        for value in utf8_values
                    ],
                    utf8_validity,
                    [1] * len(utf8_values),
                ),
            )
            return {
                "create_error": create_error,
                "prepare_error": prepare_error,
                "lengths": normalized_lengths,
                "byte_lengths": normalized_byte_lengths,
                "validity": length_validity,
                "substrings": substring["categories"],
            }
        finally:
            if byte_transform:
                self.transform.tqex_string_transform_state_destroy(
                    byte_transform
                )
            if length_transform:
                self.transform.tqex_string_transform_state_destroy(
                    length_transform
                )
            if dictionary:
                self.base.tqex_string_dictionary_state_destroy(dictionary)
            self.base.tqex_batch_destroy(batch)

    def test_referer_dictionary_result_is_exact_and_reusable_cpu(self):
        self._run_referer_dictionary_result_case(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_referer_dictionary_result_matches_cpu_on_cuda(self):
        cuda = self._run_referer_dictionary_result_case(0)
        cpu = self._run_referer_dictionary_result_case(-1)
        self.assertEqual(cuda, cpu)

    def test_referer_dictionary_result_rejects_budget_and_domain_mismatch(self):
        self._assert_legacy_url_host_extract_rejected(-1)
        values = [b"http://a.example/x", b"http://b.example/y"]
        batch, string_slot, _ = self._create_batch(values, [1, 1], -1)
        other_batch, other_slot, _ = self._create_batch(values, [1, 1], -1)
        dictionary = other_dictionary = length_transform = None
        try:
            row_slot = self._add_row_ids(batch, len(values), -1)
            dictionary = self._create_dictionary(
                batch, row_slot, string_slot, values, -1
            )
            self._attach_dictionary(
                dictionary, batch, row_slot, string_slot
            )
            other_row_slot = self._add_row_ids(
                other_batch, len(values), -1
            )
            other_dictionary = self._create_dictionary(
                other_batch,
                other_row_slot,
                other_slot,
                values,
                -1,
            )
            self._attach_dictionary(
                other_dictionary,
                other_batch,
                other_row_slot,
                other_slot,
            )
            length_transform = self._create_transform(
                TransformKind.UTF8_CODEPOINT_LENGTH, -1
            )

            neg_budget_error = self._prepare_dictionary_result_failure(
                length_transform, dictionary, batch, string_slot, -1
            )
            self.assertIn("budget", neg_budget_error)
            self.assertIn("non-negative", neg_budget_error)

            null_arg_error = self._prepare_dictionary_result_failure(
                None, dictionary, batch, string_slot, 1 << 20
            )
            self.assertIn("must not be null", null_arg_error)

            for budget in (0, 1 << 20):
                unavailable_error = self._prepare_dictionary_result_failure(
                    length_transform, dictionary, batch, string_slot, budget
                )
                self.assertIn("TqexDelimitedCaptureSpec", unavailable_error)

            output_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.transform.tqex_string_transform_dictionary_result_apply_codes_batch(
                None,
                other_batch,
                other_slot,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertEqual(output_slot.value, -1)
            self.assertIn("must not be null", self._error(error))

            output_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.transform.tqex_string_transform_dictionary_result_apply_source_lengths_batch(
                None,
                other_batch,
                other_slot,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertEqual(output_slot.value, -1)
            self.assertIn("must not be null", self._error(error))

            info = TransformDictionaryInfo()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.transform.tqex_string_transform_dictionary_result_info(
                None, ctypes.byref(info), error, len(error)
            )
            self.assertEqual(status, 1)
            self.assertIn("must not be null", self._error(error))

            code_buffer = (ctypes.c_int32 * 1)(0)
            rejected_selected = ctypes.POINTER(
                TransformDictionarySelectedExport
            )()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.transform.tqex_string_transform_dictionary_result_export_selected(
                None,
                code_buffer,
                None,
                1,
                1 << 20,
                ctypes.byref(rejected_selected),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertFalse(bool(rejected_selected))
            self.assertIn("must not be null", self._error(error))

            # Negative LUT cache budget fails closed on evaluate_dictionary_batch.
            output_slot = ctypes.c_int32(-1)
            used_lut = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.transform.tqex_string_transform_state_evaluate_dictionary_batch(
                length_transform,
                dictionary,
                batch,
                string_slot,
                -1,
                ctypes.byref(output_slot),
                ctypes.byref(used_lut),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertEqual(output_slot.value, -1)
            self.assertEqual(used_lut.value, 0)
            self.assertIn("non-negative", self._error(error))

            # Zero budget and domain mismatch reject LUT use and fall back on raw payload.
            zero_slot, zero_used = self._evaluate_dictionary(
                length_transform, dictionary, batch, string_slot, 0
            )
            self.assertEqual(zero_used, 0)
            self.assertEqual(
                self._gather_int64(batch, zero_slot, len(values))[0],
                [_old_tqex_character_length(value) for value in values],
            )
            mismatch_slot, mismatch_used = self._evaluate_dictionary(
                length_transform, dictionary, other_batch, other_slot, 1 << 20
            )
            self.assertEqual(mismatch_used, 0)
            self.assertEqual(
                self._gather_int64(other_batch, mismatch_slot, len(values))[0],
                [_old_tqex_character_length(value) for value in values],
            )

            # Code-only column with mismatched dictionary fails closed.
            self._truncate_columns(other_batch, 2)
            self._attach_dictionary(
                other_dictionary, other_batch, other_row_slot, -1
            )
            output_slot = ctypes.c_int32(-1)
            used_lut = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.transform.tqex_string_transform_state_evaluate_dictionary_batch(
                length_transform,
                dictionary,
                other_batch,
                2,
                1 << 20,
                ctypes.byref(output_slot),
                ctypes.byref(used_lut),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertEqual(output_slot.value, -1)
            self.assertEqual(used_lut.value, 0)
            self.assertIn("unavailable", self._error(error))
        finally:
            if length_transform:
                self.transform.tqex_string_transform_state_destroy(
                    length_transform
                )
            if other_dictionary:
                self.base.tqex_string_dictionary_state_destroy(
                    other_dictionary
                )
            if dictionary:
                self.base.tqex_string_dictionary_state_destroy(dictionary)
            self.base.tqex_batch_destroy(other_batch)
            self.base.tqex_batch_destroy(batch)

    def test_selection_is_unchanged_and_output_validity_survives_reset(self):
        self._assert_legacy_url_host_extract_rejected(-1)
        values = [
            b"http://a.example/x",
            b"http://b.example/x",
            b"not-a-url-c",
            b"https://www.d.example/x",
            b"http://e.example/x",
        ]
        validity = [1, 0, 1, 1, 1]
        selection = [1, 1, 0, 1, 0]
        selected_rows = [index for index, keep in enumerate(selection) if keep]
        start, sub_len = 2, 6
        cases = (
            (
                TransformKind.UTF8_CODEPOINT_LENGTH,
                [_old_tqex_character_length(value) for value in values],
                {},
            ),
            (
                TransformKind.BYTE_LENGTH,
                [len(value) for value in values],
                {},
            ),
            (
                TransformKind.UTF8_SUBSTRING,
                [
                    _utf8_substring_oracle(value, start, sub_len)
                    for value in values
                ],
                {
                    "start": start,
                    "length": sub_len,
                    "max_output_payload_bytes": _substring_output_payload(
                        values, start, sub_len
                    ),
                    "max_temporary_payload_bytes": _substring_temporary_payload(
                        values
                    ),
                },
            ),
        )
        for kind, transformed, kwargs in cases:
            with self.subTest(kind=kind):
                expected_selected = _discovery_categories(
                    transformed, validity, selection
                )
                expected_all = _discovery_categories(
                    transformed, validity, [1] * len(values)
                )
                result = self._run_case(
                    kind,
                    values,
                    validity=validity,
                    selection=selection,
                    reset_selection=True,
                    **kwargs,
                )
                self.assertEqual(result["selection_before"], selected_rows)
                self.assertEqual(result["selection_after"], selected_rows)
                if kind == TransformKind.UTF8_SUBSTRING:
                    self.assertEqual(result["categories"], expected_selected)
                    self.assertEqual(result["reset_categories"], expected_all)
                else:
                    self.assertCountEqual(
                        result["categories"], expected_selected
                    )
                    self.assertCountEqual(
                        result["reset_categories"], expected_all
                    )

    def test_byte_chunking_handles_eighteen_mib_payload(self):
        path = b"x" * (18 * 1024 * 1024)
        value = b"http://www.big.example/" + path
        substring_value = b"a" * (1024 * 1024 + 64)
        sub_start, sub_len = 1, 1024 * 1024 + 32
        devices = [-1] + ([0] if torch.cuda.is_available() else [])
        for device_index in devices:
            with self.subTest(device_index=device_index):
                self._assert_legacy_url_host_extract_rejected(device_index)
                if device_index == 0:
                    torch.cuda.synchronize(0)
                    length_baseline = torch.cuda.memory_allocated(0)
                    torch.cuda.reset_peak_memory_stats(0)
                length = self._run_case(
                    TransformKind.UTF8_CODEPOINT_LENGTH,
                    [value],
                    device_index=device_index,
                )
                self.assertEqual(length["categories"], [len(value)])
                if device_index == 0:
                    torch.cuda.synchronize(0)
                    length_peak = (
                        torch.cuda.max_memory_allocated(0) - length_baseline
                    )
                    self.assertLess(length_peak, 128 * 1024 * 1024)
                    byte_baseline = torch.cuda.memory_allocated(0)
                    torch.cuda.reset_peak_memory_stats(0)
                byte_length = self._run_case(
                    TransformKind.BYTE_LENGTH,
                    [value],
                    device_index=device_index,
                )
                self.assertEqual(byte_length["categories"], [len(value)])
                if device_index == 0:
                    torch.cuda.synchronize(0)
                    byte_peak = (
                        torch.cuda.max_memory_allocated(0) - byte_baseline
                    )
                    self.assertLess(byte_peak, 128 * 1024 * 1024)
                substring = self._run_case(
                    TransformKind.UTF8_SUBSTRING,
                    [substring_value],
                    device_index=device_index,
                    start=sub_start,
                    length=sub_len,
                    max_output_payload_bytes=_substring_output_payload(
                        [substring_value], sub_start, sub_len
                    ),
                    max_temporary_payload_bytes=_substring_temporary_payload(
                        [substring_value]
                    ),
                )
                self.assertEqual(
                    substring["categories"],
                    [_utf8_substring_oracle(substring_value, sub_start, sub_len)],
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_matches_cpu_for_length_and_domain(self):
        cpu_rejected = self._assert_legacy_url_host_extract_rejected(-1)
        cuda_rejected = self._assert_legacy_url_host_extract_rejected(0)
        self.assertEqual(cuda_rejected, cpu_rejected)

        values = [
            b"",
            "é中😀",
            b"\x80\xff\x00",
            b"http://one.example/path",
            b"https://www.two.example/x",
            b"http://www./x",
            b"http:///x",
            b"http://host",
            b"http://ho\nst/",
            b"http://three.example/x\ny",
            b"http://\xffhost/x",
            b"http://nul\x00host/x",
            "https://www.\u96ea.example/\U0001f642",
            b"null",
        ]
        validity = [1] * (len(values) - 1) + [0]
        selection = [1] * len(values)
        selection[2] = 0
        for kind in (
            TransformKind.UTF8_CODEPOINT_LENGTH,
            TransformKind.BYTE_LENGTH,
        ):
            with self.subTest(kind=kind):
                cpu = self._run_case(
                    kind,
                    values,
                    validity=validity,
                    selection=selection,
                    device_index=-1,
                    reset_selection=True,
                )
                cuda = self._run_case(
                    kind,
                    values,
                    validity=validity,
                    selection=selection,
                    device_index=0,
                    reset_selection=True,
                )
                self.assertEqual(cuda, cpu)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_matches_cpu_for_utf8_substring(self):
        values = [
            b"",
            "é中😀",
            "e\u0301x",
            b"a\x00b",
            "短",
            b"selection-off",
            b"null",
        ]
        validity = [1, 1, 1, 1, 1, 1, 0]
        selection = [1, 1, 1, 1, 1, 0, 1]
        start = 2
        length = 2
        arguments = {
            "validity": validity,
            "selection": selection,
            "reset_selection": True,
            "start": start,
            "length": length,
            "max_output_payload_bytes": _substring_output_payload(
                values, start, length
            ),
            "max_temporary_payload_bytes": _substring_temporary_payload(values),
        }
        cpu = self._run_case(
            TransformKind.UTF8_SUBSTRING,
            values,
            device_index=-1,
            **arguments,
        )
        cuda = self._run_case(
            TransformKind.UTF8_SUBSTRING,
            values,
            device_index=0,
            **arguments,
        )
        self.assertEqual(cuda, cpu)

    def test_source_has_no_host_regex_or_unbounded_byte_row_ids(self):
        source = SOURCE.read_text(encoding="utf-8")
        header = HEADER.read_text(encoding="utf-8")
        for forbidden in (
            "std::regex",
            "<regex>",
            ".to(at::kCPU)",
            "data_ptr<",
            "repeat_interleave",
            "http://",
            "https://",
            "www.",
            "ExtractHostSpan",
        ):
            self.assertNotIn(forbidden, source)
        for forbidden_header in (
            "^https?://(?:www\\.)?([^/]+)/.*$",
            "http://",
            "https://",
            "www.",
            "ExtractHostSpan",
        ):
            self.assertNotIn(forbidden_header, header)
        self.assertIn(
            "spec->kind == TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT", source
        )
        self.assertIn(
            "hardcoded URL transform removed; pass explicit TqexDelimitedCaptureSpec",
            source,
        )
        self.assertIn("constexpr int64_t kByteChunk = 1LL << 20", source)
        self.assertIn("byte_begin += kByteChunk", source)
        self.assertIn("at::searchsorted", source)
        self.assertIn("input.validity.clone()", source)
        self.assertNotIn("batch->selection =", source)
        self.assertIn("TQEX_STRING_TRANSFORM_C_API_VERSION 4u", header)
        self.assertIn(
            "tqex_string_transform_state_evaluate_dictionary_batch", header
        )
        self.assertIn("TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT = 2", header)
        self.assertIn("TQEX_STRING_TRANSFORM_UTF8_SUBSTRING = 3", header)
        self.assertIn("TQEX_STRING_TRANSFORM_BYTE_LENGTH = 4", header)
        self.assertIn("TqexDelimitedCaptureSpec", header)
        compact_start = source.index(
            "std::pair<at::Tensor, at::Tensor> CompactSlices"
        )
        compact_end = source.index("void AppendLengthColumn", compact_start)
        compact_source = source[compact_start:compact_end]
        self.assertIn("byte_begin < output_byte_count", compact_source)
        self.assertIn("byte_begin += kByteChunk", compact_source)
        self.assertIn("byte_begin + byte_count", compact_source)
        self.assertNotIn("at::arange(output_byte_count", compact_source)
        self.assertNotIn("at::arange(source_bytes.numel()", compact_source)
        self.assertEqual(compact_source.count(".item<int64_t>()"), 1)

        substring_start = source.index("at::Tensor StrictUtf8CodepointStarts")
        substring_end = source.index(
            "std::pair<at::Tensor, at::Tensor> CompactSlices", substring_start
        )
        substring_source = source[substring_start:substring_end]
        self.assertIn("at::searchsorted", substring_source)
        self.assertIn("codepoint_starts.nonzero()", substring_source)
        self.assertIn("padded_positions.index_select", substring_source)
        self.assertNotIn("std::wstring", substring_source)
        self.assertNotIn("std::u8string", substring_source)
        self.assertNotIn("for (int64_t row", substring_source)
        self.assertNotIn("for (auto row", substring_source)
        self.assertIn("SubstringTemporaryPayloadUpper", source)
        self.assertIn("SubstringOutputPayload", source)


if __name__ == "__main__":
    unittest.main()
