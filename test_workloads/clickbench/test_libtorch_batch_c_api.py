import ctypes
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
ERROR_CAPACITY = 256
DICTIONARY_NONE = 0
DICTIONARY_BATCH_LOCAL_HINT = 1
DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1 = 2
GATHER_SELECTION = 1
GATHER_ROW_INDICES = 2


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class AggregateSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
    ]


class AggregateResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("value_kind", ctypes.c_int32),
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


class BatchScalarValue(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("int64_value", ctypes.c_int64),
        ("double_value", ctypes.c_double),
    ]


class BatchColumnExport(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("row_count", ctypes.c_int64),
        ("values_bytes", ctypes.c_int64),
        ("validity_bytes", ctypes.c_int64),
        ("offsets_count", ctypes.c_int64),
        ("string_bytes", ctypes.c_int64),
    ]


class ResidentBatchCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY)).resolve()
        if not path.is_file():
            if os.environ.get("TQEX_TEST_LIBTORCH_REQUIRED") == "1":
                raise AssertionError(f"LibTorch shared library is missing: {path}")
            raise unittest.SkipTest("LibTorch shared library has not been built")
        cls.library = ctypes.CDLL(str(path))
        cls.library.tqex_batch_c_api_version.restype = ctypes.c_uint32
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
        cls.library.tqex_batch_query_dictionary_domain.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_query_dictionary_domain.restype = ctypes.c_int32
        cls.library.tqex_batch_clear_dictionary_domain.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_clear_dictionary_domain.restype = ctypes.c_int32
        cls.library.tqex_batch_capture_column_page.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_capture_column_page.restype = ctypes.c_int32
        cls.library.tqex_batch_attach_column_page.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_attach_column_page.restype = ctypes.c_int32
        cls.library.tqex_column_page_row_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_column_page_row_count.restype = ctypes.c_int64
        cls.library.tqex_column_page_device_index.argtypes = [ctypes.c_void_p]
        cls.library.tqex_column_page_device_index.restype = ctypes.c_int32
        cls.library.tqex_column_page_scalar_type.argtypes = [ctypes.c_void_p]
        cls.library.tqex_column_page_scalar_type.restype = ctypes.c_int32
        cls.library.tqex_column_page_resident_bytes.argtypes = [ctypes.c_void_p]
        cls.library.tqex_column_page_resident_bytes.restype = ctypes.c_int64
        cls.library.tqex_column_page_destroy.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_export_column_metadata.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(BatchColumnExport),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_export_column_metadata.restype = ctypes.c_int32
        cls.library.tqex_batch_gather_column.argtypes = [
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
        cls.library.tqex_batch_gather_column.restype = ctypes.c_int32
        cls.library.tqex_batch_append_scalar.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(BatchScalarValue),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_append_scalar.restype = ctypes.c_int32
        cls.library.tqex_batch_row_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_row_count.restype = ctypes.c_int64
        cls.library.tqex_batch_compact.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_compact.restype = ctypes.c_int32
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
        cls.library.tqex_batch_truncate_columns.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_truncate_columns.restype = ctypes.c_int32
        cls.library.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

        cls.library.tqex_filter_state_create.argtypes = [
            ctypes.POINTER(FilterClause),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_state_create.restype = ctypes.c_int32
        cls.library.tqex_filter_state_evaluate_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_state_evaluate_batch.restype = ctypes.c_int32
        cls.library.tqex_filter_state_destroy.argtypes = [ctypes.c_void_p]

        cls.library.tqex_aggregate_state_create.argtypes = [
            ctypes.POINTER(AggregateSpec),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_create.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(AggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_aggregate_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_aggregate_state_destroy.argtypes = [ctypes.c_void_p]

    def create_batch(self, row_count, device_index=-1):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count, device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return state

    def export_selection(self, batch):
        row_count = self.library.tqex_batch_row_count(batch)
        row_indices = (ctypes.c_int64 * row_count)()
        row_indices_count = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_export_selection(
            batch, row_indices, row_count, ctypes.byref(row_indices_count), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return [row_indices[index] for index in range(row_indices_count.value)]

    def add_column(self, batch, scalar_type, values, validity=None):
        ctype = {
            1: ctypes.c_int32,
            2: ctypes.c_int64,
            3: ctypes.c_float,
            4: ctypes.c_double,
            5: ctypes.c_uint8,
        }[scalar_type]
        value_buffer = None if not values else (ctype * len(values))(*values)
        validity_buffer = (
            None
            if validity is None
            else (ctypes.c_uint8 * len(validity))(*validity)
        )
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_column(
            batch,
            None
            if value_buffer is None
            else ctypes.cast(value_buffer, ctypes.c_void_p),
            scalar_type,
            validity_buffer,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return slot.value

    def add_string_column(
        self, batch, values, validity=None, dictionary_codes=None
    ):
        offsets = [0]
        payload = bytearray()
        for value in values:
            encoded = b"" if value is None else value
            payload.extend(encoded)
            offsets.append(len(payload))
        offset_buffer = (ctypes.c_int64 * len(offsets))(*offsets)
        byte_buffer = (
            (ctypes.c_uint8 * len(payload))(*payload) if payload else None
        )
        validity_values = (
            [0 if value is None else 1 for value in values]
            if validity is None
            else validity
        )
        validity_buffer = (ctypes.c_uint8 * len(values))(*validity_values)
        code_buffer = (
            None
            if dictionary_codes is None
            else (ctypes.c_int32 * len(dictionary_codes))(*dictionary_codes)
        )
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_string_column(
            batch,
            offset_buffer,
            byte_buffer,
            len(payload),
            validity_buffer,
            code_buffer,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return slot.value

    def query_dictionary_domain(self, batch, slot):
        domain = DictionaryDomain(999, -1, -1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_query_dictionary_domain(
            batch, slot, ctypes.byref(domain), error, len(error)
        )
        return status, domain, error.value.decode()

    def intersect_bool_selection(self, batch, slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_intersect_selection_bool_slot(
            batch, slot, error, len(error)
        )
        return status, error.value.decode()

    def append_scalar(
        self,
        batch,
        scalar_type,
        *,
        is_null=False,
        int64_value=0,
        double_value=0.0,
    ):
        value = BatchScalarValue(
            scalar_type, int(is_null), int64_value, double_value
        )
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_append_scalar(
            batch, ctypes.byref(value), ctypes.byref(slot), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return slot.value

    def capture_page(self, batch, slot):
        page = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_capture_column_page(
            batch, slot, ctypes.byref(page), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        self.assertTrue(page.value)
        return page

    def attach_page(self, batch, page):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_attach_column_page(
            batch, page, ctypes.byref(slot), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return slot.value

    def gather_column(self, batch, slot, *, row_indices=None):
        mode = GATHER_SELECTION if row_indices is None else GATHER_ROW_INDICES
        index_buffer = (
            None
            if row_indices is None or not row_indices
            else (ctypes.c_int64 * len(row_indices))(*row_indices)
        )
        index_count = 0 if row_indices is None else len(row_indices)
        metadata = BatchColumnExport()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_export_column_metadata(
            batch,
            slot,
            mode,
            index_buffer,
            index_count,
            ctypes.byref(metadata),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())

        value_buffer = (
            None
            if metadata.values_bytes == 0
            else (ctypes.c_uint8 * metadata.values_bytes)()
        )
        validity_buffer = (
            None
            if metadata.validity_bytes == 0
            else (ctypes.c_uint8 * metadata.validity_bytes)()
        )
        offset_buffer = (
            None
            if metadata.offsets_count == 0
            else (ctypes.c_int64 * metadata.offsets_count)()
        )
        byte_buffer = (
            None
            if metadata.string_bytes == 0
            else (ctypes.c_uint8 * metadata.string_bytes)()
        )
        status = self.library.tqex_batch_gather_column(
            batch,
            slot,
            mode,
            index_buffer,
            index_count,
            None
            if value_buffer is None
            else ctypes.cast(value_buffer, ctypes.c_void_p),
            metadata.values_bytes,
            validity_buffer,
            metadata.validity_bytes,
            offset_buffer,
            metadata.offsets_count,
            byte_buffer,
            metadata.string_bytes,
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        validity = (
            []
            if validity_buffer is None
            else list(validity_buffer[: metadata.row_count])
        )
        if metadata.scalar_type == 6:
            offsets = list(offset_buffer) if offset_buffer is not None else []
            payload = bytes(byte_buffer) if byte_buffer is not None else b""
            values = [
                None
                if not validity[row]
                else payload[offsets[row] : offsets[row + 1]]
                for row in range(metadata.row_count)
            ]
            return metadata, values, validity

        ctype = {
            1: ctypes.c_int32,
            2: ctypes.c_int64,
            3: ctypes.c_float,
            4: ctypes.c_double,
            5: ctypes.c_uint8,
        }[metadata.scalar_type]
        values = []
        if value_buffer is not None:
            typed = ctypes.cast(value_buffer, ctypes.POINTER(ctype))
            values = [typed[row] for row in range(metadata.row_count)]
        return metadata, values, validity

    def aggregate_one(self, batch, slot, kind, scalar_type, device_index):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        spec = (AggregateSpec * 1)(AggregateSpec(kind, scalar_type, 0))
        self.assertEqual(
            self.library.tqex_aggregate_state_create(
                spec, 1, device_index, ctypes.byref(state), error, len(error)
            ),
            0,
            error.value.decode(),
        )
        try:
            self.assertEqual(
                self.library.tqex_aggregate_state_update_batch(
                    state, 0, batch, slot, error, len(error)
                ),
                0,
                error.value.decode(),
            )
            result = AggregateResult()
            self.assertEqual(
                self.library.tqex_aggregate_state_finalize(
                    state, ctypes.byref(result), 1, error, len(error)
                ),
                0,
                error.value.decode(),
            )
            return result
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    def test_column_page_numeric_alias_lifetime_selection_and_metadata_cpu(self):
        source = self.create_batch(4)
        page = None
        first = None
        second = None
        try:
            source_slot = self.add_column(
                source, 2, [10, 20, 30, 40], [1, 0, 1, 1]
            )
            page = self.capture_page(source, source_slot)
            self.assertEqual(self.library.tqex_column_page_row_count(page), 4)
            self.assertEqual(self.library.tqex_column_page_device_index(page), -1)
            self.assertEqual(self.library.tqex_column_page_scalar_type(page), 2)
            self.assertEqual(
                self.library.tqex_column_page_resident_bytes(page),
                4 * ctypes.sizeof(ctypes.c_int64) + 4,
            )

            self.library.tqex_batch_destroy(source)
            source = None
            first = self.create_batch(4)
            second = self.create_batch(4)
            first_slot = self.attach_page(first, page)
            second_slot = self.attach_page(second, page)
            self.library.tqex_column_page_destroy(page)
            page = None

            selector = self.add_column(first, 5, [1, 1, 0, 1])
            status, error = self.intersect_bool_selection(first, selector)
            self.assertEqual(status, 0, error)
            metadata, values, validity = self.gather_column(first, first_slot)
            self.assertEqual(
                (
                    metadata.scalar_type,
                    metadata.row_count,
                    metadata.values_bytes,
                    metadata.validity_bytes,
                    metadata.offsets_count,
                    metadata.string_bytes,
                ),
                (2, 3, 24, 3, 0, 0),
            )
            self.assertEqual(values, [10, 20, 40])
            self.assertEqual(validity, [1, 0, 1])

            _, values, validity = self.gather_column(
                second, second_slot, row_indices=[3, 0, 2]
            )
            self.assertEqual(values, [40, 10, 30])
            self.assertEqual(validity, [1, 1, 1])
            self.assertEqual(self.export_selection(second), [0, 1, 2, 3])
        finally:
            if page:
                self.library.tqex_column_page_destroy(page)
            if source:
                self.library.tqex_batch_destroy(source)
            if first:
                self.library.tqex_batch_destroy(first)
            if second:
                self.library.tqex_batch_destroy(second)

    def test_column_page_varchar_alias_strips_dictionary_metadata_cpu(self):
        source = self.create_batch(4)
        page = None
        first = None
        second = None
        try:
            source_slot = self.add_string_column(
                source, [b"beta", b"", None, b"alpha"]
            )
            source_codes = (ctypes.c_int32 * 4)(2, 0, 0, 1)
            source_domain = DictionaryDomain(
                0x1234, 3, DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1
            )
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_attach_dictionary_domain(
                    source,
                    source_slot,
                    source_codes,
                    4,
                    ctypes.byref(source_domain),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            page = self.capture_page(source, source_slot)
            self.assertEqual(self.library.tqex_column_page_scalar_type(page), 6)
            self.assertEqual(
                self.library.tqex_column_page_resident_bytes(page),
                5 * ctypes.sizeof(ctypes.c_int64) + len(b"betaalpha") + 4,
            )

            self.library.tqex_batch_destroy(source)
            source = None
            first = self.create_batch(4)
            second = self.create_batch(4)
            first_slot = self.attach_page(first, page)
            second_slot = self.attach_page(second, page)

            self.assertEqual(
                self.query_dictionary_domain(first, first_slot)[1].semantics,
                DICTIONARY_NONE,
            )
            first_codes = (ctypes.c_int32 * 4)(1, 0, 0, 2)
            first_domain = DictionaryDomain(
                0x5678, 3, DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1
            )
            self.assertEqual(
                self.library.tqex_batch_attach_dictionary_domain(
                    first,
                    first_slot,
                    first_codes,
                    4,
                    ctypes.byref(first_domain),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(
                self.query_dictionary_domain(second, second_slot)[1].semantics,
                DICTIONARY_NONE,
            )

            self.library.tqex_column_page_destroy(page)
            page = None
            metadata, values, validity = self.gather_column(
                second, second_slot, row_indices=[3, 2, 0, 1]
            )
            self.assertEqual(
                (
                    metadata.row_count,
                    metadata.values_bytes,
                    metadata.validity_bytes,
                    metadata.offsets_count,
                    metadata.string_bytes,
                ),
                (4, 0, 4, 5, len(b"alphabeta")),
            )
            self.assertEqual(values, [b"alpha", None, b"beta", b""])
            self.assertEqual(validity, [1, 0, 1, 1])
        finally:
            if page:
                self.library.tqex_column_page_destroy(page)
            if source:
                self.library.tqex_batch_destroy(source)
            if first:
                self.library.tqex_batch_destroy(first)
            if second:
                self.library.tqex_batch_destroy(second)

    def test_column_page_rejects_invalid_capture_and_row_count_without_publish(self):
        source = self.create_batch(3)
        target = self.create_batch(2)
        page = None
        try:
            slot = self.add_column(source, 1, [1, 2, 3])
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            invalid_page = ctypes.c_void_p(99)
            self.assertNotEqual(
                self.library.tqex_batch_capture_column_page(
                    source, 99, ctypes.byref(invalid_page), error, len(error)
                ),
                0,
            )
            self.assertFalse(invalid_page.value)
            self.assertIn("slot", error.value.decode())

            page = self.capture_page(source, slot)
            attached_slot = ctypes.c_int32(99)
            self.assertNotEqual(
                self.library.tqex_batch_attach_column_page(
                    target,
                    page,
                    ctypes.byref(attached_slot),
                    error,
                    len(error),
                ),
                0,
            )
            self.assertEqual(attached_slot.value, -1)
            self.assertIn("row count", error.value.decode())
            self.assertEqual(self.library.tqex_batch_column_count(target), 0)
        finally:
            if page:
                self.library.tqex_column_page_destroy(page)
            self.library.tqex_batch_destroy(source)
            self.library.tqex_batch_destroy(target)

    def test_selected_export_rejects_bad_indices_modes_and_capacities_cpu(self):
        batch = self.create_batch(3)
        try:
            slot = self.add_column(batch, 2, [11, 22, 33])
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            metadata = BatchColumnExport()
            bad_indices = (ctypes.c_int64 * 1)(3)
            self.assertNotEqual(
                self.library.tqex_batch_export_column_metadata(
                    batch,
                    slot,
                    GATHER_ROW_INDICES,
                    bad_indices,
                    1,
                    ctypes.byref(metadata),
                    error,
                    len(error),
                ),
                0,
            )
            self.assertIn("range", error.value.decode())

            self.assertNotEqual(
                self.library.tqex_batch_export_column_metadata(
                    batch,
                    slot,
                    GATHER_SELECTION,
                    bad_indices,
                    1,
                    ctypes.byref(metadata),
                    error,
                    len(error),
                ),
                0,
            )
            self.assertIn("selection mode", error.value.decode())

            self.assertEqual(
                self.library.tqex_batch_export_column_metadata(
                    batch,
                    slot,
                    GATHER_SELECTION,
                    None,
                    0,
                    ctypes.byref(metadata),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            values = (ctypes.c_uint8 * metadata.values_bytes)(
                *([0xA5] * metadata.values_bytes)
            )
            validity = (ctypes.c_uint8 * metadata.validity_bytes)(
                *([0xA5] * metadata.validity_bytes)
            )
            self.assertNotEqual(
                self.library.tqex_batch_gather_column(
                    batch,
                    slot,
                    GATHER_SELECTION,
                    None,
                    0,
                    ctypes.cast(values, ctypes.c_void_p),
                    metadata.values_bytes - 1,
                    validity,
                    metadata.validity_bytes,
                    None,
                    0,
                    None,
                    0,
                    error,
                    len(error),
                ),
                0,
            )
            self.assertIn("capacity", error.value.decode())
            self.assertEqual(bytes(values), b"\xa5" * metadata.values_bytes)
            self.assertEqual(bytes(validity), b"\xa5" * metadata.validity_bytes)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_selected_export_all_fixed_width_carriers_cpu(self):
        cases = (
            (1, [1, -2, 3], [3, 1]),
            (2, [2**40, -7, 9], [9, 2**40]),
            (3, [1.5, -2.25, 3.75], [3.75, 1.5]),
            (4, [1.25, -9.5, 7.75], [7.75, 1.25]),
            (5, [1, 0, 1], [1, 1]),
        )
        for scalar_type, source_values, expected in cases:
            with self.subTest(scalar_type=scalar_type):
                batch = self.create_batch(3)
                try:
                    slot = self.add_column(
                        batch, scalar_type, source_values, [1, 0, 1]
                    )
                    metadata, values, validity = self.gather_column(
                        batch, slot, row_indices=[2, 0]
                    )
                    self.assertEqual(metadata.scalar_type, scalar_type)
                    self.assertEqual(values, expected)
                    self.assertEqual(validity, [1, 1])
                finally:
                    self.library.tqex_batch_destroy(batch)

    def test_column_page_capture_attach_and_gather_are_vectorized_aliases(self):
        source = BATCH_SOURCE.read_text(encoding="utf-8")
        capture_start = source.index(
            'extern "C" int32_t tqex_batch_capture_column_page'
        )
        capture_end = source.index(
            'extern "C" int32_t tqex_batch_attach_column_page', capture_start
        )
        capture = source[capture_start:capture_end]
        attach_end = source.index(
            'extern "C" int64_t tqex_column_page_row_count', capture_end
        )
        attach = source[capture_end:attach_end]
        for implementation in (capture, attach):
            self.assertNotIn(".clone()", implementation)
            self.assertNotIn(".to(", implementation)
            self.assertNotIn("copy_", implementation)

        gather_start = source.index(
            'extern "C" int32_t tqex_batch_gather_column'
        )
        gather_end = source.index(
            'extern "C" int64_t tqex_batch_row_count', gather_start
        )
        gather = source[gather_start:gather_end]
        self.assertNotIn("for (", gather)
        self.assertIn("index_select", source)
        self.assertIn("repeat_interleave", source)

    def compact(self, batch, *, row_indices=None):
        mode = GATHER_SELECTION if row_indices is None else GATHER_ROW_INDICES
        index_buffer = (
            None
            if row_indices is None or not row_indices
            else (ctypes.c_int64 * len(row_indices))(*row_indices)
        )
        count = 0 if row_indices is None else len(row_indices)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_compact(
            batch,
            mode,
            index_buffer,
            count,
            ctypes.byref(state),
            error,
            len(error),
        )
        return status, state, error.value.decode()

    def test_compact_selection_publishes_dense_batch_without_mutating_source(self):
        batch = self.create_batch(6)
        compacted = ctypes.c_void_p()
        try:
            values_slot = self.add_column(batch, 1, [10, 11, 12, 13, 14, 15])
            mask_slot = self.add_column(batch, 5, [0, 1, 0, 1, 1, 0])
            status, detail = self.intersect_bool_selection(batch, mask_slot)
            self.assertEqual(status, 0, detail)
            self.assertEqual(self.export_selection(batch), [1, 3, 4])

            status, compacted, detail = self.compact(batch)
            self.assertEqual(status, 0, detail)
            self.assertTrue(compacted.value)
            self.assertEqual(self.library.tqex_batch_row_count(compacted), 3)
            self.assertEqual(self.library.tqex_batch_column_count(compacted), 2)
            self.assertEqual(self.library.tqex_batch_device_index(compacted), -1)
            self.assertEqual(self.export_selection(compacted), [0, 1, 2])
            metadata, values, validity = self.gather_column(compacted, values_slot)
            self.assertEqual(metadata.row_count, 3)
            self.assertEqual(values, [11, 13, 14])
            self.assertEqual(validity, [1, 1, 1])

            # The source keeps its rows, its narrowed selection and its columns.
            self.assertEqual(self.library.tqex_batch_row_count(batch), 6)
            self.assertEqual(self.export_selection(batch), [1, 3, 4])
            metadata, values, validity = self.gather_column(
                batch, values_slot, row_indices=[0, 1, 2]
            )
            self.assertEqual(values, [10, 11, 12])
        finally:
            if compacted.value:
                self.library.tqex_batch_destroy(compacted)
            self.library.tqex_batch_destroy(batch)

    def test_compact_row_indices_keep_order_duplicates_and_null_validity(self):
        batch = self.create_batch(5)
        compacted = ctypes.c_void_p()
        try:
            values_slot = self.add_column(
                batch, 2, [10, 11, 12, 13, 14], [1, 0, 1, 1, 1]
            )
            status, compacted, detail = self.compact(
                batch, row_indices=[4, 4, 1, 0]
            )
            self.assertEqual(status, 0, detail)
            self.assertEqual(self.library.tqex_batch_row_count(compacted), 4)
            metadata, values, validity = self.gather_column(compacted, values_slot)
            self.assertEqual(values, [14, 14, 11, 10])
            self.assertEqual(validity, [1, 1, 0, 1])
        finally:
            if compacted.value:
                self.library.tqex_batch_destroy(compacted)
            self.library.tqex_batch_destroy(batch)

    def test_compact_empty_selection_yields_empty_batch(self):
        batch = self.create_batch(3)
        compacted = ctypes.c_void_p()
        try:
            self.add_column(batch, 1, [1, 2, 3])
            mask_slot = self.add_column(batch, 5, [0, 0, 0])
            status, detail = self.intersect_bool_selection(batch, mask_slot)
            self.assertEqual(status, 0, detail)
            self.assertEqual(self.export_selection(batch), [])
            status, compacted, detail = self.compact(batch)
            self.assertEqual(status, 0, detail)
            self.assertEqual(self.library.tqex_batch_row_count(compacted), 0)
            self.assertEqual(self.export_selection(compacted), [])
        finally:
            if compacted.value:
                self.library.tqex_batch_destroy(compacted)
            self.library.tqex_batch_destroy(batch)

    def test_compact_preserves_authoritative_dictionary_domain(self):
        batch = self.create_batch(4)
        compacted = ctypes.c_void_p()
        try:
            slot = self.add_string_column(
                batch,
                [b"alpha", b"beta", None, b"alpha"],
                [1, 1, 0, 1],
                dictionary_codes=[0, 1, 0, 0],
            )
            domain = DictionaryDomain(7, 2, DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1)
            codes = (ctypes.c_int32 * 4)(0, 1, 0, 0)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_batch_attach_dictionary_domain(
                batch, slot, codes, 4, ctypes.byref(domain), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())

            status, compacted, detail = self.compact(batch, row_indices=[3, 2, 1])
            self.assertEqual(status, 0, detail)
            self.assertEqual(self.library.tqex_batch_row_count(compacted), 3)
            query_status, observed, query_detail = self.query_dictionary_domain(
                compacted, slot
            )
            self.assertEqual(query_status, 0, query_detail)
            self.assertEqual(
                (observed.id, observed.cardinality, observed.semantics),
                (7, 2, DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1),
            )
            metadata, values, validity = self.gather_column(compacted, slot)
            self.assertEqual(values, [b"alpha", None, b"beta"])
            self.assertEqual(validity, [1, 0, 1])
        finally:
            if compacted.value:
                self.library.tqex_batch_destroy(compacted)
            self.library.tqex_batch_destroy(batch)

    def test_compact_rejects_malformed_arguments_without_publishing(self):
        batch = self.create_batch(3)
        empty = ctypes.c_void_p()
        try:
            self.add_column(batch, 1, [1, 2, 3])
            error = ctypes.create_string_buffer(ERROR_CAPACITY)

            # An explicit empty row-index list is a valid empty gather, not an
            # error; the result is a published batch with no rows.
            status = self.library.tqex_batch_compact(
                batch, GATHER_ROW_INDICES, None, 0, ctypes.byref(empty), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(self.library.tqex_batch_row_count(empty), 0)

            state = ctypes.c_void_p(1234)
            out_of_range = (ctypes.c_int64 * 2)(0, 3)
            status = self.library.tqex_batch_compact(
                batch, GATHER_ROW_INDICES, out_of_range, 2, ctypes.byref(state),
                error, len(error),
            )
            self.assertEqual(status, 1)
            self.assertIsNone(state.value)
            self.assertTrue(error.value.decode())

            state = ctypes.c_void_p(1234)
            status = self.library.tqex_batch_compact(
                batch, 99, None, 0, ctypes.byref(state), error, len(error)
            )
            self.assertEqual(status, 1)
            self.assertIsNone(state.value)

            state = ctypes.c_void_p(1234)
            status = self.library.tqex_batch_compact(
                None, GATHER_SELECTION, None, 0, ctypes.byref(state), error, len(error)
            )
            self.assertEqual(status, 1)
            self.assertIsNone(state.value)
        finally:
            if empty.value:
                self.library.tqex_batch_destroy(empty)
            self.library.tqex_batch_destroy(batch)

    def test_compact_implementation_stays_device_resident(self):
        source = BATCH_SOURCE.read_text(encoding="utf-8")
        start = source.index('extern "C" int32_t tqex_batch_compact')
        end = source.index('extern "C" int32_t tqex_batch_column_count', start)
        implementation = source[start:end]
        self.assertIn("PrepareColumnGatherWithRows", implementation)
        self.assertIn("TqexPropagateDictionaryDomain", implementation)
        self.assertIn("ValidateResidentColumnLayout", implementation)
        for forbidden in (".cpu()", "copy_", "from_blob", ".item<"):
            self.assertNotIn(forbidden, implementation)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_column_page_wrong_device_and_teardown_subprocess(self):
        source = self.create_batch(2)
        cuda_batch = self.create_batch(2, device_index=0)
        page = None
        try:
            slot = self.add_column(source, 3, [1.5, 2.5])
            page = self.capture_page(source, slot)
            attached_slot = ctypes.c_int32(99)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertNotEqual(
                self.library.tqex_batch_attach_column_page(
                    cuda_batch,
                    page,
                    ctypes.byref(attached_slot),
                    error,
                    len(error),
                ),
                0,
            )
            self.assertEqual(attached_slot.value, -1)
            self.assertIn("device", error.value.decode())
        finally:
            if page:
                self.library.tqex_column_page_destroy(page)
            self.library.tqex_batch_destroy(source)
            self.library.tqex_batch_destroy(cuda_batch)

        cuda_source = self.create_batch(3, device_index=0)
        cuda_page = None
        cuda_target = None
        try:
            cuda_slot = self.add_column(cuda_source, 3, [1.5, 2.5, 3.5])
            cuda_page = self.capture_page(cuda_source, cuda_slot)
            self.library.tqex_batch_destroy(cuda_source)
            cuda_source = None
            cuda_target = self.create_batch(3, device_index=0)
            target_slot = self.attach_page(cuda_target, cuda_page)
            self.library.tqex_column_page_destroy(cuda_page)
            cuda_page = None
            _, values, validity = self.gather_column(
                cuda_target, target_slot, row_indices=[2, 0]
            )
            self.assertEqual(values, [3.5, 1.5])
            self.assertEqual(validity, [1, 1])
        finally:
            if cuda_page:
                self.library.tqex_column_page_destroy(cuda_page)
            if cuda_source:
                self.library.tqex_batch_destroy(cuda_source)
            if cuda_target:
                self.library.tqex_batch_destroy(cuda_target)

        program = r"""
import ctypes
import sys
import torch

library = ctypes.CDLL(sys.argv[1])
library.tqex_batch_create.argtypes = [ctypes.c_int64, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
library.tqex_batch_create.restype = ctypes.c_int32
library.tqex_batch_add_column.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32), ctypes.c_char_p, ctypes.c_size_t]
library.tqex_batch_add_column.restype = ctypes.c_int32
library.tqex_batch_capture_column_page.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
library.tqex_batch_capture_column_page.restype = ctypes.c_int32
library.tqex_batch_attach_column_page.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_char_p, ctypes.c_size_t]
library.tqex_batch_attach_column_page.restype = ctypes.c_int32
library.tqex_column_page_destroy.argtypes = [ctypes.c_void_p]
library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
error = ctypes.create_string_buffer(256)
source = ctypes.c_void_p()
assert library.tqex_batch_create(3, 0, ctypes.byref(source), error, len(error)) == 0, error.value
values = (ctypes.c_float * 3)(1.0, 2.0, 3.0)
slot = ctypes.c_int32(-1)
assert library.tqex_batch_add_column(source, ctypes.cast(values, ctypes.c_void_p), 3, None, ctypes.byref(slot), error, len(error)) == 0, error.value
page = ctypes.c_void_p()
assert library.tqex_batch_capture_column_page(source, slot, ctypes.byref(page), error, len(error)) == 0, error.value
library.tqex_batch_destroy(source)
target = ctypes.c_void_p()
assert library.tqex_batch_create(3, 0, ctypes.byref(target), error, len(error)) == 0, error.value
attached = ctypes.c_int32(-1)
assert library.tqex_batch_attach_column_page(target, page, ctypes.byref(attached), error, len(error)) == 0, error.value
library.tqex_column_page_destroy(page)
torch.cuda.synchronize()
library.tqex_batch_destroy(target)
torch.cuda.synchronize()
"""
        completed = subprocess.run(
            [sys.executable, "-c", program, str(Path(self.library._name))],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_cpu_scalar_broadcast_float64_int64_null_and_selection(self):
        batch = self.create_batch(5)
        try:
            selector = self.add_column(batch, 5, [1, 0, 1, 0, 1])
            status, error = self.intersect_bool_selection(batch, selector)
            self.assertEqual(status, 0, error)
            before = self.export_selection(batch)

            float_slot = self.append_scalar(
                batch, 4, double_value=2.5
            )
            null_slot = self.append_scalar(batch, 4, is_null=True)
            int_slot = self.append_scalar(batch, 2, int64_value=7)
            self.assertEqual(self.export_selection(batch), before)
            self.assertEqual(self.library.tqex_batch_column_count(batch), 4)

            float_sum = self.aggregate_one(batch, float_slot, 3, 4, -1)
            self.assertEqual(float_sum.is_null, 0)
            self.assertAlmostEqual(float_sum.double_value, 7.5)
            null_sum = self.aggregate_one(batch, null_slot, 3, 4, -1)
            self.assertEqual(null_sum.is_null, 1)
            int_min = self.aggregate_one(batch, int_slot, 5, 2, -1)
            self.assertEqual(int_min.is_null, 0)
            self.assertEqual(int_min.int64_value, 7)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_scalar_broadcast_rejects_malformed_arguments_without_publish(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        slot = ctypes.c_int32(99)
        valid = BatchScalarValue(4, 0, 0, 1.0)
        self.assertNotEqual(
            self.library.tqex_batch_append_scalar(
                None, ctypes.byref(valid), ctypes.byref(slot), error, len(error)
            ),
            0,
        )
        self.assertEqual(slot.value, -1)

        batch = self.create_batch(3)
        try:
            for value, fragment in (
                (BatchScalarValue(6, 0, 0, 0.0), "FLOAT64 or INT64"),
                (BatchScalarValue(4, 2, 0, 0.0), "boolean"),
            ):
                slot = ctypes.c_int32(99)
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_batch_append_scalar(
                    batch,
                    ctypes.byref(value),
                    ctypes.byref(slot),
                    error,
                    len(error),
                )
                self.assertNotEqual(status, 0)
                self.assertEqual(slot.value, -1)
                self.assertIn(fragment, error.value.decode())
                self.assertEqual(self.library.tqex_batch_column_count(batch), 0)
                self.assertEqual(self.export_selection(batch), [0, 1, 2])
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_scalar_broadcast_float64_matches_cpu_semantics(self):
        batch = self.create_batch(3, device_index=0)
        try:
            slot = self.append_scalar(batch, 4, double_value=3.25)
            self.assertEqual(self.export_selection(batch), [0, 1, 2])
            result = self.aggregate_one(batch, slot, 3, 4, 0)
            self.assertEqual(result.is_null, 0)
            self.assertAlmostEqual(result.double_value, 9.75)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_native_batch_caps_libtorch_cpu_threads_at_eight(self):
        previous = os.environ.get("TQEX_MAX_CPU_THREADS")
        try:
            for configured in (4, 8):
                os.environ["TQEX_MAX_CPU_THREADS"] = str(configured)
                batch = ctypes.c_void_p()
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_batch_create(
                    0, -1, ctypes.byref(batch), error, len(error)
                )
                self.assertEqual(status, 0, error.value.decode())
                try:
                    self.assertEqual(torch.get_num_threads(), configured)
                finally:
                    self.library.tqex_batch_destroy(batch)
        finally:
            if previous is None:
                os.environ.pop("TQEX_MAX_CPU_THREADS", None)
            else:
                os.environ["TQEX_MAX_CPU_THREADS"] = previous

    def test_dictionary_domain_legacy_codes_are_batch_local_only(self):
        self.assertEqual(self.library.tqex_batch_c_api_version(), 8)
        batch = self.create_batch(4)
        try:
            slot = self.add_string_column(
                batch,
                [b"beta", b"", None, b"alpha"],
                dictionary_codes=[7, 8, 0, 9],
            )
            status, domain, error = self.query_dictionary_domain(batch, slot)
            self.assertEqual(status, 0, error)
            self.assertEqual(
                (domain.id, domain.cardinality, domain.semantics),
                (0, 0, DICTIONARY_BATCH_LOCAL_HINT),
            )
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_dictionary_domain_attach_query_clear_and_preflight_cpu(self):
        batch = self.create_batch(4)
        try:
            slot = self.add_string_column(
                batch, [b"beta", b"", None, b"alpha"]
            )
            codes = (ctypes.c_int32 * 4)(2, 0, 0, 1)
            domain = DictionaryDomain(
                0x1234,
                3,
                DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1,
            )
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_attach_dictionary_domain(
                    batch,
                    slot,
                    codes,
                    4,
                    ctypes.byref(domain),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            status, actual, message = self.query_dictionary_domain(batch, slot)
            self.assertEqual(status, 0, message)
            self.assertEqual(
                (actual.id, actual.cardinality, actual.semantics),
                (domain.id, domain.cardinality, domain.semantics),
            )

            bad_codes = (ctypes.c_int32 * 4)(3, 0, 0, 1)
            self.assertNotEqual(
                self.library.tqex_batch_attach_dictionary_domain(
                    batch,
                    slot,
                    bad_codes,
                    4,
                    ctypes.byref(domain),
                    error,
                    len(error),
                ),
                0,
            )
            self.assertIn("range", error.value.decode())
            self.assertEqual(
                self.query_dictionary_domain(batch, slot)[1].id,
                domain.id,
            )

            self.assertNotEqual(
                self.library.tqex_batch_attach_dictionary_domain(
                    batch,
                    slot,
                    codes,
                    3,
                    ctypes.byref(domain),
                    error,
                    len(error),
                ),
                0,
            )
            self.assertIn("row cardinality", error.value.decode())

            noncanonical_null = (ctypes.c_int32 * 4)(2, 0, 1, 1)
            self.assertNotEqual(
                self.library.tqex_batch_attach_dictionary_domain(
                    batch,
                    slot,
                    noncanonical_null,
                    4,
                    ctypes.byref(domain),
                    error,
                    len(error),
                ),
                0,
            )
            self.assertIn("canonical zero", error.value.decode())

            self.assertEqual(
                self.library.tqex_batch_clear_dictionary_domain(
                    batch, slot, error, len(error)
                ),
                0,
                error.value.decode(),
            )
            status, cleared, message = self.query_dictionary_domain(batch, slot)
            self.assertEqual(status, 0, message)
            self.assertEqual(
                (cleared.id, cleared.cardinality, cleared.semantics),
                (0, 0, DICTIONARY_NONE),
            )
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_dictionary_domain_internal_identity_and_clear_helpers_exist(self):
        source = (
            PROJECT_ROOT / "native" / "src" / "tqex_batch_internal.hpp"
        ).read_text(encoding="utf-8")
        for name in (
            "TqexAttachDictionaryDomain",
            "TqexAttachValidatedDictionaryDomain",
            "TqexPropagateDictionaryDomain",
            "TqexClearDictionaryDomain",
            "TqexQueryDictionaryDomain",
        ):
            self.assertIn(name, source)
        implementation = (
            PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
        ).read_text(encoding="utf-8")
        start = implementation.index(
            "void TqexAttachValidatedDictionaryDomain"
        )
        end = implementation.index(
            "void TqexPropagateDictionaryDomain", start
        )
        validated_attach = implementation[start:end]
        self.assertNotIn(".item<", validated_attach)
        self.assertNotIn(".to(at::kCPU)", validated_attach)

    def test_dictionary_domain_attach_caps_cpu_threads_at_eight(self):
        previous = os.environ.get("TQEX_MAX_CPU_THREADS")
        batch = self.create_batch(1)
        try:
            slot = self.add_string_column(batch, [b"x"])
            os.environ["TQEX_MAX_CPU_THREADS"] = "32"
            codes = (ctypes.c_int32 * 1)(0)
            domain = DictionaryDomain(
                77, 1, DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1
            )
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_attach_dictionary_domain(
                    batch,
                    slot,
                    codes,
                    1,
                    ctypes.byref(domain),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            self.assertLessEqual(torch.get_num_threads(), 8)
        finally:
            if previous is None:
                os.environ.pop("TQEX_MAX_CPU_THREADS", None)
            else:
                os.environ["TQEX_MAX_CPU_THREADS"] = previous
            self.library.tqex_batch_destroy(batch)

    def test_dictionary_domain_all_batch_column_producers_are_audited(self):
        native_sources = PROJECT_ROOT / "native" / "src"
        producers = {
            path.name
            for path in native_sources.glob("*.cpp")
            if re.search(r"\bTqexBatchColumn\s+[A-Za-z_]", path.read_text(encoding="utf-8"))
        }
        self.assertEqual(
            producers,
            {
                "tqex_batch_c_api.cpp",
                "tqex_composite_group_key_c_api.cpp",
                "tqex_expression_c_api.cpp",
                "tqex_filter_graph_c_api.cpp",
                "tqex_fused_expression_c_api.cpp",
                "tqex_group_key_c_api.cpp",
                "tqex_grouped_aggregate_c_api.cpp",
                "tqex_hash_join_c_api.cpp",
                "tqex_string_c_api.cpp",
                "tqex_string_case_c_api.cpp",
                "tqex_string_case_dictionary_c_api.cpp",
                "tqex_string_dictionary_c_api.cpp",
                "tqex_string_transform_c_api.cpp",
            },
        )
        internal = (
            native_sources / "tqex_batch_internal.hpp"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "int32_t semantics = TQEX_DICTIONARY_SEMANTICS_NONE", internal
        )

        # The filter graph creates a private numeric-only view, not a new
        # string/code producer. Its default dictionary metadata stays NONE.
        filter_graph = (native_sources / "tqex_filter_graph_c_api.cpp").read_text(
            encoding="utf-8"
        )
        admission = filter_graph.split("FILTER_GRAPH_INVALID_SOURCE_LAYOUT", 1)[1].split(
            "FILTER_GRAPH_UNSUPPORTED_SOURCE_TYPE", 1
        )[0]
        for scalar in ("INT32", "INT64", "FLOAT32", "FLOAT64"):
            self.assertIn("TQEX_BATCH_SCALAR_" + scalar, admission)
        self.assertNotIn("TQEX_BATCH_SCALAR_STRING", admission)
        private_view = filter_graph.split("TqexBatchColumn raw_column;", 1)[1].split(
            "state->view->columns.push_back", 1
        )[0]
        self.assertIn("raw_column.values = column.values", private_view)
        self.assertIn("raw_column.validity = column.validity", private_view)
        self.assertNotIn("dictionary", private_view)

        hash_source = (native_sources / "tqex_hash_join_c_api.cpp").read_text(
            encoding="utf-8"
        )
        identity_start = hash_source.index("TqexBatchColumn ProjectStringColumn")
        identity_end = hash_source.index("CreateResidentBatch", identity_start)
        self.assertGreaterEqual(
            hash_source[identity_start:identity_end].count(
                "TqexPropagateDictionaryDomain"
            ),
            2,
        )
        for filename in producers - {
            "tqex_batch_c_api.cpp",
            "tqex_hash_join_c_api.cpp",
        }:
            source = (native_sources / filename).read_text(encoding="utf-8")
            self.assertNotIn("TqexPropagateDictionaryDomain", source)

        code_assignment_files = {
            path.name
            for path in native_sources.glob("*.cpp")
            if re.search(r"dictionary_codes\s*=", path.read_text(encoding="utf-8"))
        }
        self.assertEqual(
            code_assignment_files,
            {
                "tqex_batch_c_api.cpp",
                "tqex_string_c_api.cpp",
            },
        )

    def test_cpu_batch_metadata_and_resident_aggregate(self):
        self.assertEqual(self.library.tqex_batch_c_api_version(), 8)
        batch = self.create_batch(4)
        aggregate = ctypes.c_void_p()
        filter_state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        try:
            values = (ctypes.c_int64 * 4)(2**63 - 1, 1, -5, 9)
            validity = (ctypes.c_uint8 * 4)(1, 1, 0, 1)
            slot = ctypes.c_int32(-1)
            self.assertEqual(
                self.library.tqex_batch_add_column(
                    batch,
                    ctypes.cast(values, ctypes.c_void_p),
                    2,
                    validity,
                    ctypes.byref(slot),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(slot.value, 0)
            self.assertEqual(self.library.tqex_batch_row_count(batch), 4)
            self.assertEqual(self.library.tqex_batch_column_count(batch), 1)
            self.assertEqual(self.library.tqex_batch_device_index(batch), -1)

            threshold = ctypes.c_int64(1)
            clauses = (FilterClause * 1)(
                FilterClause(
                    1,
                    0,
                    5,
                    2,
                    ctypes.cast(ctypes.pointer(threshold), ctypes.c_void_p),
                    None,
                    0,
                    -1,
                    -1,
                )
            )
            self.assertEqual(
                self.library.tqex_filter_state_create(
                    clauses, 1, 0, -1, ctypes.byref(filter_state), error, len(error)
                ),
                0,
                error.value.decode(),
            )
            column_slots = (ctypes.c_int32 * 1)(slot.value)
            self.assertEqual(
                self.library.tqex_filter_state_evaluate_batch(
                    filter_state, batch, column_slots, 1, error, len(error)
                ),
                0,
                error.value.decode(),
            )

            specs = (AggregateSpec * 4)(
                AggregateSpec(1, 1, -1),
                AggregateSpec(2, 2, 0),
                AggregateSpec(3, 2, 0),
                AggregateSpec(5, 2, 0),
            )
            self.assertEqual(
                self.library.tqex_aggregate_state_create(
                    specs, 4, -1, ctypes.byref(aggregate), error, len(error)
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(
                self.library.tqex_aggregate_state_update_batch(
                    aggregate, -1, batch, -1, error, len(error)
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(
                self.library.tqex_aggregate_state_update_batch(
                    aggregate, 0, batch, slot.value, error, len(error)
                ),
                0,
                error.value.decode(),
            )
            results = (AggregateResult * 4)()
            self.assertEqual(
                self.library.tqex_aggregate_state_finalize(
                    aggregate, results, 4, error, len(error)
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(results[0].int64_value, 2)
            self.assertEqual(results[1].int64_value, 2)
            self.assertEqual(results[2].value_kind, 3)
            self.assertEqual(results[2].int128_upper, 0)
            self.assertEqual(results[2].int128_lower, 2**63 + 8)
            self.assertEqual(results[3].int64_value, 2**63 - 1)
        finally:
            if filter_state:
                self.library.tqex_filter_state_destroy(filter_state)
            if aggregate:
                self.library.tqex_aggregate_state_destroy(aggregate)
            self.library.tqex_batch_destroy(batch)

    def test_selection_reset_restores_all_rows_after_filtering(self):
        batch = self.create_batch(4)
        filter_state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        try:
            values = (ctypes.c_int64 * 4)(1, 2, 3, 4)
            slot = ctypes.c_int32(-1)
            self.assertEqual(
                self.library.tqex_batch_add_column(
                    batch,
                    ctypes.cast(values, ctypes.c_void_p),
                    2,
                    None,
                    ctypes.byref(slot),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(self.export_selection(batch), [0, 1, 2, 3])

            threshold = ctypes.c_int64(2)
            clauses = (FilterClause * 1)(
                FilterClause(
                    1,
                    0,
                    5,
                    2,
                    ctypes.cast(ctypes.pointer(threshold), ctypes.c_void_p),
                    None,
                    0,
                    -1,
                    -1,
                )
            )
            self.assertEqual(
                self.library.tqex_filter_state_create(
                    clauses, 1, 0, -1, ctypes.byref(filter_state), error, len(error)
                ),
                0,
                error.value.decode(),
            )
            column_slots = (ctypes.c_int32 * 1)(slot.value)
            self.assertEqual(
                self.library.tqex_filter_state_evaluate_batch(
                    filter_state, batch, column_slots, 1, error, len(error)
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(self.export_selection(batch), [2, 3])

            self.assertEqual(
                self.library.tqex_batch_reset_selection(batch, error, len(error)),
                0,
                error.value.decode(),
            )
            self.assertEqual(self.export_selection(batch), [0, 1, 2, 3])
        finally:
            if filter_state:
                self.library.tqex_filter_state_destroy(filter_state)
            self.library.tqex_batch_destroy(batch)

    def test_bool_slot_intersection_uses_sql_true_semantics_and_is_repeated(self):
        batch = self.create_batch(6)
        try:
            first = self.add_column(
                batch,
                5,
                [1, 0, 1, 1, 1, 0],
                [1, 1, 0, 1, 1, 1],
            )
            second = self.add_column(
                batch,
                5,
                [0, 1, 1, 1, 0, 1],
                [1, 1, 1, 1, 1, 1],
            )
            all_false = self.add_column(batch, 5, [0, 0, 0, 0, 0, 0])

            status, error = self.intersect_bool_selection(batch, first)
            self.assertEqual(status, 0, error)
            self.assertEqual(self.export_selection(batch), [0, 3, 4])

            status, error = self.intersect_bool_selection(batch, second)
            self.assertEqual(status, 0, error)
            self.assertEqual(self.export_selection(batch), [3])

            status, error = self.intersect_bool_selection(batch, second)
            self.assertEqual(status, 0, error)
            self.assertEqual(self.export_selection(batch), [3])

            status, error = self.intersect_bool_selection(batch, all_false)
            self.assertEqual(status, 0, error)
            self.assertEqual(self.export_selection(batch), [])

            reset_error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_reset_selection(
                    batch, reset_error, len(reset_error)
                ),
                0,
                reset_error.value.decode(),
            )
            self.assertEqual(self.export_selection(batch), [0, 1, 2, 3, 4, 5])
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_empty_batch_bool_intersection_and_reset_are_noops(self):
        batch = self.create_batch(0)
        try:
            slot = self.add_column(batch, 5, [])
            for _ in range(2):
                status, error = self.intersect_bool_selection(batch, slot)
                self.assertEqual(status, 0, error)
                self.assertEqual(self.export_selection(batch), [])
            reset_error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_reset_selection(
                    batch, reset_error, len(reset_error)
                ),
                0,
                reset_error.value.decode(),
            )
            self.assertEqual(self.export_selection(batch), [])
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_bool_slot_intersection_rejects_null_state_slot_and_wrong_type(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertNotEqual(
            self.library.tqex_batch_intersect_selection_bool_slot(
                None, 0, error, len(error)
            ),
            0,
        )
        self.assertIn("state", error.value.decode())

        batch = self.create_batch(2)
        try:
            int_slot = self.add_column(batch, 2, [1, 0])
            for bad_slot, fragment in ((-1, "range"), (99, "range"), (int_slot, "BOOL")):
                with self.subTest(slot=bad_slot):
                    status, message = self.intersect_bool_selection(batch, bad_slot)
                    self.assertNotEqual(status, 0)
                    self.assertIn(fragment, message)
                    self.assertEqual(self.export_selection(batch), [0, 1])
        finally:
            self.library.tqex_batch_destroy(batch)

        invalid_state = ctypes.c_void_p()
        invalid_error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertNotEqual(
            self.library.tqex_batch_create(
                1,
                -2,
                ctypes.byref(invalid_state),
                invalid_error,
                len(invalid_error),
            ),
            0,
        )
        self.assertFalse(invalid_state.value)
        self.assertIn("device", invalid_error.value.decode())

    def test_bool_slot_intersection_has_no_host_materialization(self):
        source = BATCH_SOURCE.read_text(encoding="utf-8")
        start = source.index(
            'extern "C" int32_t tqex_batch_intersect_selection_bool_slot'
        )
        end = source.index('extern "C" void tqex_batch_destroy', start)
        implementation = source[start:end]
        self.assertNotIn("at::kCPU", implementation)
        self.assertNotIn(".to(", implementation)
        self.assertNotIn(".item<", implementation)
        self.assertIn("logical_and(column.validity)", implementation)
        self.assertIn("logical_and(column.values)", implementation)

    def test_empty_batch_accepts_null_column_pointer(self):
        batch = self.create_batch(0)
        try:
            slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_add_column(
                    batch, None, 1, None, ctypes.byref(slot), error, len(error)
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(slot.value, 0)
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_resident_batch_smoke(self):
        batch = self.create_batch(3, device_index=0)
        try:
            values = (ctypes.c_float * 3)(1.5, 2.5, 3.5)
            slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_add_column(
                    batch,
                    ctypes.cast(values, ctypes.c_void_p),
                    3,
                    None,
                    ctypes.byref(slot),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(self.library.tqex_batch_device_index(batch), 0)
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_dictionary_domain_attach_matches_cpu_contract(self):
        batch = self.create_batch(4, device_index=0)
        try:
            slot = self.add_string_column(
                batch, [b"beta", b"", None, b"alpha"]
            )
            codes = (ctypes.c_int32 * 4)(2, 0, 0, 1)
            domain = DictionaryDomain(
                0xCAFE,
                3,
                DICTIONARY_GLOBAL_EXACT_BINARY_LEX_V1,
            )
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_attach_dictionary_domain(
                    batch,
                    slot,
                    codes,
                    4,
                    ctypes.byref(domain),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            status, actual, message = self.query_dictionary_domain(batch, slot)
            self.assertEqual(status, 0, message)
            self.assertEqual(
                (actual.id, actual.cardinality, actual.semantics),
                (domain.id, domain.cardinality, domain.semantics),
            )
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_bool_slot_intersection_matches_cpu_semantics(self):
        batch = self.create_batch(5, device_index=0)
        try:
            first = self.add_column(
                batch, 5, [1, 0, 1, 1, 1], [1, 1, 0, 1, 1]
            )
            second = self.add_column(batch, 5, [0, 1, 1, 1, 0])
            status, error = self.intersect_bool_selection(batch, first)
            self.assertEqual(status, 0, error)
            status, error = self.intersect_bool_selection(batch, second)
            self.assertEqual(status, 0, error)
            self.assertEqual(self.export_selection(batch), [3])
        finally:
            self.library.tqex_batch_destroy(batch)

    def _reset_selection_checked(self, batch):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_reset_selection(batch, error, len(error))
        self.assertEqual(status, 0, error.value.decode())

    def _truncate_columns_checked(self, batch, count):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_truncate_columns(batch, count, error, len(error))
        self.assertEqual(status, 0, error.value.decode())

    @staticmethod
    def _profile_operator_names(profile):
        return {event.key for event in profile.key_averages()}

    def _assert_reset_truncate_pristine_reuse(self, device):
        for rows in (0, 17):
            with self.subTest(device=device, rows=rows):
                batch = self.create_batch(rows, device_index=device)
                try:
                    self.add_column(batch, 2, list(range(rows)))
                    predicate = [int(i % 3 != 0) for i in range(rows)]
                    validity = [int(i % 5 != 0) for i in range(rows)]
                    predicate_slot = self.add_column(batch, 5, predicate, validity)
                    self.add_column(batch, 1, [9] * rows)
                    # Reset remains an actual write, including repeated calls.
                    self._reset_selection_checked(batch)
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                        for _ in range(4):
                            self._reset_selection_checked(batch)
                            self._truncate_columns_checked(batch, 2)
                    self.assertIn("aten::fill_", self._profile_operator_names(profile))
                    self.assertEqual(self.library.tqex_batch_column_count(batch), 2)
                    self.assertEqual(self.export_selection(batch), list(range(rows)))
                    status, error = self.intersect_bool_selection(batch, predicate_slot)
                    self.assertEqual(status, 0, error)
                    self.assertEqual(self.export_selection(batch),
                                     [i for i in range(rows) if predicate[i] and validity[i]])
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                        self._reset_selection_checked(batch)
                        self._truncate_columns_checked(batch, 2)
                        self._reset_selection_checked(batch)
                    if rows:
                        self.assertIn("aten::fill_", self._profile_operator_names(profile))
                    self.assertEqual(self.export_selection(batch), list(range(rows)))
                    # Truncation must also restore a filtered selection while
                    # dropping the predicate column that originally produced it.
                    status, error = self.intersect_bool_selection(batch, predicate_slot)
                    self.assertEqual(status, 0, error)
                    self._truncate_columns_checked(batch, 1)
                    self.assertEqual(self.export_selection(batch), list(range(rows)))
                    self._truncate_columns_checked(batch, 0)
                    self._reset_selection_checked(batch)
                    self.assertEqual(self.library.tqex_batch_column_count(batch), 0)
                    self.assertEqual(self.export_selection(batch), list(range(rows)))
                finally:
                    self.library.tqex_batch_destroy(batch)

    def test_cpu_repeated_reset_truncate_restore_filter(self):
        self._assert_reset_truncate_pristine_reuse(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_same_stream_reset_truncate_restore_filter(self):
        self._assert_reset_truncate_pristine_reuse(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_cross_stream_reset_and_truncate_keep_fill(self):
        batch = self.create_batch(17, device_index=0)
        stream_a, stream_b = torch.cuda.Stream(device=0), torch.cuda.Stream(device=0)
        try:
            self.add_column(batch, 2, list(range(17)))
            torch.cuda.synchronize(0)  # Input readiness, not a timing assertion.
            with torch.cuda.stream(stream_a):
                self._reset_selection_checked(batch)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as same_profile:
                with torch.cuda.stream(stream_a):
                    self._reset_selection_checked(batch)
                    self._truncate_columns_checked(batch, 1)
            self.assertIn("aten::fill_", self._profile_operator_names(same_profile))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as cross_profile:
                with torch.cuda.stream(stream_b):
                    self._reset_selection_checked(batch)
            self.assertIn("aten::fill_", self._profile_operator_names(cross_profile))
            with torch.cuda.stream(stream_b):
                self.assertEqual(self.export_selection(batch), list(range(17)))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as repeat_profile:
                with torch.cuda.stream(stream_b):
                    self._truncate_columns_checked(batch, 1)
                    self._reset_selection_checked(batch)
            self.assertIn("aten::fill_", self._profile_operator_names(repeat_profile))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as return_profile:
                with torch.cuda.stream(stream_a):
                    self._truncate_columns_checked(batch, 1)
            self.assertIn("aten::fill_", self._profile_operator_names(return_profile))
            with torch.cuda.stream(stream_a):
                self.assertEqual(self.export_selection(batch), list(range(17)))
        finally:
            stream_a.synchronize()
            stream_b.synchronize()
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available() and hasattr(torch.cuda, "_sleep"), "CUDA sleep is unavailable")
    def test_cuda_pending_reset_on_other_stream_does_not_skip_local_fill(self):
        batch = self.create_batch(8192, device_index=0)
        stream_a, stream_b = torch.cuda.Stream(device=0), torch.cuda.Stream(device=0)
        try:
            predicate = self.add_column(batch, 5, [0] * 8192)
            self._reset_selection_checked(batch)
            status, error = self.intersect_bool_selection(batch, predicate)
            self.assertEqual(status, 0, error)
            self.assertEqual(self.export_selection(batch), [])
            torch.cuda.synchronize(0)
            with torch.cuda.stream(stream_a):
                torch.cuda._sleep(1000000)
                self._reset_selection_checked(batch)
            # Do not wait for A or assert that A is still pending. Whatever the
            # scheduling, B's reset must issue its own ordering-producing fill.
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                with torch.cuda.stream(stream_b):
                    self._reset_selection_checked(batch)
            self.assertIn("aten::fill_", self._profile_operator_names(profile))
            with torch.cuda.stream(stream_b):
                self.assertEqual(self.export_selection(batch), list(range(8192)))
        finally:
            stream_a.synchronize()
            stream_b.synchronize()
            self.library.tqex_batch_destroy(batch)

    def test_reset_truncate_errors_preserve_columns_and_filtered_selection(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertNotEqual(self.library.tqex_batch_reset_selection(None, error, len(error)), 0)
        self.assertNotEqual(self.library.tqex_batch_truncate_columns(None, 0, error, len(error)), 0)
        for device in (-1, 0):
            if device == 0 and not torch.cuda.is_available():
                continue
            batch = self.create_batch(4, device_index=device)
            try:
                slot = self.add_column(batch, 5, [1, 0, 1, 0])
                status, detail = self.intersect_bool_selection(batch, slot)
                self.assertEqual(status, 0, detail)
                for count in (-1, 2):
                    self.assertNotEqual(self.library.tqex_batch_truncate_columns(batch, count, error, len(error)), 0)
                    self.assertIn("raw_column_count", error.value.decode())
                    self.assertEqual(self.library.tqex_batch_column_count(batch), 1)
                    self.assertEqual(self.export_selection(batch), [0, 2])
                self._truncate_columns_checked(batch, 0)
                self.assertEqual(self.export_selection(batch), [0, 1, 2, 3])
            finally:
                self.library.tqex_batch_destroy(batch)

    def test_reset_source_contract_requires_layout_and_noncopyable_batch(self):
        source = BATCH_SOURCE.read_text(encoding="utf-8")
        reset = source.split("void ResetSelection(tqex_batch_state &state)", 1)[1].split('extern "C"', 1)[0]
        self.assertIn("state.selection.dim() == 1", reset)
        self.assertIn("state.selection.scalar_type() == at::kBool", reset)
        self.assertIn("state.selection.device() == state.device", reset)
        self.assertIn("state.selection.numel() == state.row_count", reset)
        self.assertNotIn("if (valid_layout && state.selection_pristine", reset)
        self.assertLess(reset.index("state.selection_pristine = false;"), reset.index("state.selection.fill_(true)"))
        internal = (PROJECT_ROOT / "native/src/tqex_batch_internal.hpp").read_text(encoding="utf-8")
        self.assertIn("tqex_batch_state(const tqex_batch_state &) = delete;", internal)
        self.assertIn("tqex_batch_state &operator=(const tqex_batch_state &) = delete;", internal)

    def _assert_deferred_count_star_keeps_selection_snapshot(self, device):
        for mutation in (None, "reset", "truncate"):
            with self.subTest(device=device, mutation=mutation):
                batch = self.create_batch(2, device_index=device)
                aggregate = ctypes.c_void_p()
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                try:
                    predicate = self.add_column(batch, 5, [1, 0])
                    status, detail = self.intersect_bool_selection(batch, predicate)
                    self.assertEqual(status, 0, detail)
                    self.assertEqual(self.export_selection(batch), [0])
                    specs = (AggregateSpec * 1)(AggregateSpec(1, 1, -1))
                    self.assertEqual(self.library.tqex_aggregate_state_create(
                        specs, 1, device, ctypes.byref(aggregate), error, len(error)), 0, error.value.decode())
                    self.assertEqual(self.library.tqex_aggregate_state_update_batch(
                        aggregate, -1, batch, -1, error, len(error)), 0, error.value.decode())
                    # No aggregate flush/finalize between update and mutation.
                    # Deferred COUNT(*) must own the update-time [true,false]
                    # mask, rather than observe an in-place reset of its alias.
                    if mutation == "reset":
                        self._reset_selection_checked(batch)
                    elif mutation == "truncate":
                        self._truncate_columns_checked(batch, 0)
                    result = AggregateResult()
                    self.assertEqual(self.library.tqex_aggregate_state_finalize(
                        aggregate, ctypes.byref(result), 1, error, len(error)), 0, error.value.decode())
                    self.assertEqual((result.status, result.is_null, result.value_kind, result.int64_value),
                                     (0, 0, 1, 1))
                finally:
                    if aggregate:
                        self.library.tqex_aggregate_state_destroy(aggregate)
                    self.library.tqex_batch_destroy(batch)

    def test_cpu_deferred_count_star_keeps_update_time_selection_after_reset_or_truncate(self):
        self._assert_deferred_count_star_keeps_selection_snapshot(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_deferred_count_star_keeps_update_time_selection_after_reset_or_truncate(self):
        self._assert_deferred_count_star_keeps_selection_snapshot(0)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
    def test_count_star_on_mixed_gpu_masks_across_flush(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        spec = AggregateSpec(1, 1, -1)
        state = ctypes.c_void_p()
        self.assertEqual(self.library.tqex_aggregate_state_create(
            ctypes.byref(spec), 1, 0, ctypes.byref(state), error, len(error)), 0, error.value.decode())
        expected = 0
        try:
            for rows, period in [(257, 0), (1 << 20, 7), (259, 2)]:
                batch = self.create_batch(rows, device_index=0)
                try:
                    flags = bytearray(rows)
                    if period:
                        flags[::period] = b'\x01' * ((rows + period - 1) // period)
                    slot = self.add_column(batch, 5, flags)
                    status, detail = self.intersect_bool_selection(batch, slot)
                    self.assertEqual(status, 0, detail)
                    self.assertEqual(self.library.tqex_aggregate_state_update_batch(
                        state, -1, batch, -1, error, len(error)), 0, error.value.decode())
                    expected += sum(flags)
                finally:
                    self.library.tqex_batch_destroy(batch)
            result = AggregateResult()
            self.assertEqual(self.library.tqex_aggregate_state_finalize(
                state, ctypes.byref(result), 1, error, len(error)), 0, error.value.decode())
            self.assertEqual((result.status, result.is_null, result.int64_value), (0, 0, expected))
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
    def test_small_gpu_selection_export_order_and_capacity(self):
        for rows in (0, 1, 31, 32, 33, 255, 256, 257):
            for period in (0, 1, 3):
                with self.subTest(rows=rows, period=period):
                    batch = self.create_batch(rows, device_index=0)
                    try:
                        expected = list(range(0, rows, period)) if period else []
                        flags = bytearray(rows)
                        for row in expected:
                            flags[row] = 1
                        slot = self.add_column(batch, 5, flags)
                        status, detail = self.intersect_bool_selection(batch, slot)
                        self.assertEqual(status, 0, detail)
                        self.assertEqual(self.export_selection(batch), expected)
                        count = ctypes.c_int64(-1)
                        error = ctypes.create_string_buffer(ERROR_CAPACITY)
                        out = (ctypes.c_int64 * rows)(*([-1] * rows))
                        rc = self.library.tqex_batch_export_selection(batch, out if expected else None,
                            max(0, len(expected)-1), ctypes.byref(count), error, len(error))
                        self.assertEqual(rc != 0, bool(expected))
                        self.assertEqual(count.value, 0)
                        self.assertEqual(list(out), [-1] * rows)
                    finally:
                        self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
    def test_small_gpu_numeric_upload_owns_host_data_on_current_stream(self):
        stream = torch.cuda.Stream(device=0)
        with torch.cuda.stream(stream):
            for rows in (1, 256, 257):
                batch = self.create_batch(rows, device_index=0)
                try:
                    self.assertEqual(self.export_selection(batch), list(range(rows)))
                    for typ, ct in enumerate((ctypes.c_int32, ctypes.c_int64, ctypes.c_float,
                                              ctypes.c_double, ctypes.c_uint8), 1):
                        expected = [i % 2 if typ == 5 else i - 13 for i in range(rows)]
                        data = (ct * rows)(*expected)
                        valid = (ctypes.c_uint8 * rows)(*([255, 2, 0] * rows)[:rows])
                        slot = ctypes.c_int32(-1)
                        err = ctypes.create_string_buffer(ERROR_CAPACITY)
                        rc = self.library.tqex_batch_add_column(batch, ctypes.cast(data, ctypes.c_void_p),
                            typ, valid, ctypes.byref(slot), err, len(err))
                        self.assertEqual(rc, 0, err.value.decode())
                        ctypes.memset(data, 0, ctypes.sizeof(data))
                        ctypes.memset(valid, 0, rows)
                        _, values, mask = self.gather_column(batch, slot.value)
                        self.assertEqual(mask, [int(i % 3 != 2) for i in range(rows)])
                        self.assertEqual([x for x, v in zip(values, mask) if v],
                                         [x for x, v in zip(expected, mask) if v])
                finally:
                    self.library.tqex_batch_destroy(batch)


if __name__ == "__main__":
    unittest.main()
