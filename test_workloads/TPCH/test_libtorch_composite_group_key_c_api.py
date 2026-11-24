import ctypes
import os
import random
import sys
import time
import unittest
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


class ScalarType:
    INT32 = 1
    INT64 = 2
    STRING = 6


class FilterCompareKind:
    EQ = 1


class FilterClauseKind:
    COMPARE = 1


class GroupedAggregateKind:
    COUNT_STAR = 1


class CompositeState(ctypes.Structure):
    pass


class PackedNumericRange(ctypes.Structure):
    _fields_ = [
        ("min_value", ctypes.c_int64),
        ("max_value", ctypes.c_int64),
        ("nullable", ctypes.c_int32),
    ]


class PackedComponentDomainKind:
    UNKNOWN = 0
    NUMERIC_RANGE = 1
    AUTHORITATIVE_DICTIONARY = 2


class PackedComponentDomain(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("nullable", ctypes.c_int32),
        ("min_value", ctypes.c_int64),
        ("max_value", ctypes.c_int64),
        ("dictionary_domain_id", ctypes.c_uint64),
        ("dictionary_cardinality", ctypes.c_int64),
    ]


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class FilterState(ctypes.Structure):
    pass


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


class CompositeGroupKeyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = ctypes.CDLL(str(cls._resolve_library()))
        lib = cls.library

        lib.tqex_composite_group_key_c_api_version.restype = ctypes.c_uint32
        lib.tqex_composite_group_key_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_backend_available.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_create.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(CompositeState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_create.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_create_packed_numeric.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(PackedNumericRange),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(CompositeState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_create_packed_numeric.restype = (
            ctypes.c_int32
        )
        lib.tqex_composite_group_key_state_create_packed_mixed.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(PackedComponentDomain),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(CompositeState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_create_packed_mixed.restype = (
            ctypes.c_int32
        )
        lib.tqex_composite_group_key_state_create_bounded.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(CompositeState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_create_bounded.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_encode_batch.argtypes = [
            ctypes.POINTER(CompositeState),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_encode_batch.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_lookup_batch.argtypes = [
            ctypes.POINTER(CompositeState),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_lookup_batch.restype = ctypes.c_int32
        lib.tqex_composite_group_key_active_group_count.argtypes = [
            ctypes.POINTER(CompositeState)
        ]
        lib.tqex_composite_group_key_active_group_count.restype = ctypes.c_int64
        lib.tqex_composite_group_key_current_string_bytes.argtypes = [
            ctypes.POINTER(CompositeState)
        ]
        lib.tqex_composite_group_key_current_string_bytes.restype = ctypes.c_int64
        lib.tqex_composite_group_key_current_live_payload_bytes.argtypes = [
            ctypes.POINTER(CompositeState)
        ]
        lib.tqex_composite_group_key_current_live_payload_bytes.restype = ctypes.c_int64
        lib.tqex_composite_group_key_peak_live_payload_bytes.argtypes = [
            ctypes.POINTER(CompositeState)
        ]
        lib.tqex_composite_group_key_peak_live_payload_bytes.restype = ctypes.c_int64
        lib.tqex_composite_group_key_state_export_dense_component.argtypes = [
            ctypes.POINTER(CompositeState),
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_export_dense_component.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_export_dense_string_component.argtypes = [
            ctypes.POINTER(CompositeState),
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_export_dense_string_component.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_export_selected_dense_component.argtypes = [
            ctypes.POINTER(CompositeState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_export_selected_dense_component.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_export_selected_dense_string_component.argtypes = [
            ctypes.POINTER(CompositeState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_export_selected_dense_string_component.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_export_selected_dense_dictionary_codes.argtypes = [
            ctypes.POINTER(CompositeState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_composite_group_key_state_export_selected_dense_dictionary_codes.restype = ctypes.c_int32
        lib.tqex_composite_group_key_state_destroy.argtypes = [
            ctypes.POINTER(CompositeState)
        ]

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
        lib.tqex_batch_device_index.argtypes = [ctypes.c_void_p]
        lib.tqex_batch_device_index.restype = ctypes.c_int32
        lib.tqex_batch_reset_selection.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_reset_selection.restype = ctypes.c_int32
        lib.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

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

        lib.tqex_grouped_aggregate_state_create.argtypes = [
            ctypes.POINTER(GroupedAggregateSpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_aggregate_state_create.restype = ctypes.c_int32
        lib.tqex_grouped_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_aggregate_state_update_batch.restype = ctypes.c_int32
        lib.tqex_grouped_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedAggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_aggregate_state_finalize.restype = ctypes.c_int32
        lib.tqex_grouped_aggregate_state_destroy.argtypes = [ctypes.c_void_p]

    @staticmethod
    def _resolve_library():
        configured = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        path = Path(configured).expanduser().resolve() if configured else DEFAULT_LIBRARY.resolve()
        if not path.is_file():
            raise unittest.SkipTest("LibTorch shared library has not been built")
        return path

    @staticmethod
    def _error(error):
        return error.value.decode("utf-8", errors="replace")

    def create_state(self, scalar_types, device_index=-1):
        types = (ctypes.c_int32 * len(scalar_types))(*scalar_types)
        state = ctypes.POINTER(CompositeState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_create(
            types,
            len(scalar_types),
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return state

    def create_packed_state(self, scalar_types, ranges, device_index=-1):
        types = (ctypes.c_int32 * len(scalar_types))(*scalar_types)
        range_specs = (PackedNumericRange * len(ranges))(*ranges)
        state = ctypes.POINTER(CompositeState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_create_packed_numeric(
            types,
            range_specs,
            len(scalar_types),
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return state

    def create_packed_mixed_state(self, scalar_types, domains, device_index=-1):
        types = (ctypes.c_int32 * len(scalar_types))(*scalar_types)
        domain_specs = (PackedComponentDomain * len(domains))(*domains)
        state = ctypes.POINTER(CompositeState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_create_packed_mixed(
            types,
            domain_specs,
            len(scalar_types),
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return state

    def create_bounded_state(
        self,
        scalar_types,
        max_groups,
        max_string_bytes,
        max_live_payload_bytes,
        device_index=-1,
    ):
        types = (ctypes.c_int32 * len(scalar_types))(*scalar_types)
        state = ctypes.POINTER(CompositeState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_create_bounded(
            types,
            len(scalar_types),
            device_index,
            max_groups,
            max_string_bytes,
            max_live_payload_bytes,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return state

    def create_batch(self, row_count, device_index=-1):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))
        return batch

    def add_column(self, batch, scalar_type, values, validity=None):
        if scalar_type == ScalarType.STRING:
            return self.add_string_column(batch, values, validity)
        c_type = ctypes.c_int32 if scalar_type == ScalarType.INT32 else ctypes.c_int64
        data = (c_type * len(values))(*values)
        valid = None
        if validity is not None:
            valid = (ctypes.c_uint8 * len(validity))(*validity)
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(data, ctypes.c_void_p),
            scalar_type,
            valid,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return slot.value

    def add_string_column(self, batch, values, validity=None):
        raw_values = [
            value.encode("utf-8") if isinstance(value, str) else bytes(value)
            for value in values
        ]
        offsets = [0]
        payload = bytearray()
        for value in raw_values:
            payload.extend(value)
            offsets.append(len(payload))
        c_offsets = (ctypes.c_int64 * len(offsets))(*offsets)
        c_bytes = (
            (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
            if payload
            else None
        )
        valid = None
        if validity is not None:
            valid = (ctypes.c_uint8 * len(validity))(*validity)
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_string_column(
            batch,
            c_offsets,
            c_bytes,
            len(payload),
            valid,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return slot.value

    def apply_selection(self, batch, selector_slot):
        selected_value = ctypes.c_int32(1)
        clause = FilterClause(
            kind=FilterClauseKind.COMPARE,
            column_index=0,
            compare_kind=FilterCompareKind.EQ,
            scalar_type=ScalarType.INT32,
            scalar_value=ctypes.cast(ctypes.pointer(selected_value), ctypes.c_void_p),
            in_values=None,
            in_value_count=0,
            left_index=-1,
            right_index=-1,
        )
        state = ctypes.POINTER(FilterState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        device_index = self.library.tqex_batch_device_index(batch)
        status = self.library.tqex_filter_state_create(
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
            slots = (ctypes.c_int32 * 1)(selector_slot)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_filter_state_evaluate_batch(
                state, batch, slots, 1, error, len(error)
            )
            self.assertEqual(status, 0, self._error(error))
        finally:
            self.library.tqex_filter_state_destroy(state)

    def attach_dictionary_domain(
        self, batch, string_slot, codes, domain_id, cardinality
    ):
        codes_array = (ctypes.c_int32 * len(codes))(*codes)
        domain = DictionaryDomain(domain_id, cardinality, 2)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_attach_dictionary_domain(
            batch,
            string_slot,
            codes_array,
            len(codes),
            ctypes.byref(domain),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return codes_array

    def encode(self, state, batch, key_slots):
        slots = (ctypes.c_int32 * len(key_slots))(*key_slots)
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_encode_batch(
            state,
            batch,
            slots,
            len(key_slots),
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return output_slot.value

    def encode_failure(self, state, batch, key_slots, expected_error):
        slots = (ctypes.c_int32 * len(key_slots))(*key_slots)
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_encode_batch(
            state,
            batch,
            slots,
            len(key_slots),
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 1)
        self.assertEqual(output_slot.value, -1)
        self.assertIn(expected_error, self._error(error))

    def lookup(self, state, batch, key_slots):
        slots = (ctypes.c_int32 * len(key_slots))(*key_slots)
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_lookup_batch(
            state,
            batch,
            slots,
            len(key_slots),
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return output_slot.value

    def run_numeric_lookup_case(self, device_index=-1, packed=False):
        state = (
            self.create_packed_state(
                [ScalarType.INT32, ScalarType.INT64],
                [PackedNumericRange(0, 9, 0), PackedNumericRange(0, 90, 0)],
                device_index,
            )
            if packed
            else self.create_state(
                [ScalarType.INT32, ScalarType.INT64], device_index
            )
        )
        build = self.create_batch(2, device_index)
        probe = self.create_batch(6, device_index)
        try:
            build_slots = [
                self.add_column(build, ScalarType.INT32, [1, 2]),
                self.add_column(build, ScalarType.INT64, [10, 20]),
            ]
            self.encode(state, build, build_slots)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 2
            )

            probe_slots = [
                self.add_column(
                    probe,
                    ScalarType.INT32,
                    [1, 9, 2, 1, 1, 2],
                    [1, 1, 1, 1, 0, 1],
                ),
                self.add_column(
                    probe,
                    ScalarType.INT64,
                    [10, 90, 20, 10, 10, 20],
                    [1, 1, 1, 1, 1, 1],
                ),
            ]
            selector = self.add_column(
                probe, ScalarType.INT32, [1, 1, 1, 1, 1, 0]
            )
            self.apply_selection(probe, selector)
            output_slot = self.lookup(state, probe, probe_slots)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 2
            )
            return self.count_groups([(probe, output_slot)], 2, device_index)
        finally:
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_composite_group_key_state_destroy(state)

    def export_component(self, state, component, start=0, capacity=None):
        group_count = self.library.tqex_composite_group_key_active_group_count(state)
        capacity = group_count - start if capacity is None else capacity
        if capacity == 0:
            return []
        values = (ctypes.c_int64 * capacity)()
        validity = (ctypes.c_uint8 * capacity)()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_export_dense_component(
            state,
            component,
            start,
            values,
            validity,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return [values[index] if validity[index] else None for index in range(written.value)]

    def export_string_component(
        self, state, component, start=0, capacity=None, bytes_capacity=None
    ):
        group_count = self.library.tqex_composite_group_key_active_group_count(state)
        capacity = group_count - start if capacity is None else capacity
        if capacity == 0:
            return []
        bytes_capacity = (
            max(1, capacity * 256)
            if bytes_capacity is None
            else bytes_capacity
        )
        offsets = (ctypes.c_int64 * (capacity + 1))()
        payload = (ctypes.c_uint8 * max(1, bytes_capacity))()
        validity = (ctypes.c_uint8 * capacity)()
        offsets_written = ctypes.c_int64(-1)
        bytes_written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_export_dense_string_component(
            state,
            component,
            start,
            offsets,
            capacity + 1,
            payload,
            bytes_capacity,
            validity,
            capacity,
            ctypes.byref(offsets_written),
            ctypes.byref(bytes_written),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        string_count = max(0, offsets_written.value - 1)
        raw = bytes(payload[: bytes_written.value])
        return [
            raw[offsets[index] : offsets[index + 1]]
            if validity[index]
            else None
            for index in range(string_count)
        ]

    def export_selected_component(self, state, component, dense_ids):
        count = len(dense_ids)
        ids = (ctypes.c_int64 * max(1, count))(*dense_ids)
        values = (ctypes.c_int64 * max(1, count))()
        validity = (ctypes.c_uint8 * max(1, count))()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_export_selected_dense_component(
            state,
            component,
            ids if count else None,
            count,
            values,
            validity,
            count,
            ctypes.byref(written),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        self.assertEqual(written.value, count)
        return [values[index] if validity[index] else None for index in range(count)]

    def export_selected_string_component(
        self, state, component, dense_ids, bytes_capacity=1024 * 1024
    ):
        count = len(dense_ids)
        ids = (ctypes.c_int64 * max(1, count))(*dense_ids)
        offsets = (ctypes.c_int64 * max(1, count + 1))()
        payload = (ctypes.c_uint8 * max(1, bytes_capacity))()
        validity = (ctypes.c_uint8 * max(1, count))()
        offsets_written = ctypes.c_int64(-1)
        bytes_written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_export_selected_dense_string_component(
            state,
            component,
            ids if count else None,
            count,
            offsets,
            count + 1,
            payload,
            bytes_capacity,
            validity,
            count,
            ctypes.byref(offsets_written),
            ctypes.byref(bytes_written),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        self.assertEqual(offsets_written.value, count + 1)
        raw = bytes(payload[: bytes_written.value])
        return [
            raw[offsets[index] : offsets[index + 1]]
            if validity[index]
            else None
            for index in range(count)
        ]

    def export_selected_dictionary_codes(self, state, component, dense_ids):
        count = len(dense_ids)
        ids = (ctypes.c_int64 * max(1, count))(*dense_ids)
        codes = (ctypes.c_int32 * max(1, count))()
        validity = (ctypes.c_uint8 * max(1, count))()
        domain_id = ctypes.c_uint64(0)
        cardinality = ctypes.c_int64(-1)
        semantics = ctypes.c_int32(0)
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_composite_group_key_state_export_selected_dense_dictionary_codes(
            state,
            component,
            ids if count else None,
            count,
            codes,
            validity,
            count,
            ctypes.byref(domain_id),
            ctypes.byref(cardinality),
            ctypes.byref(semantics),
            ctypes.byref(written),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        self.assertEqual(written.value, count)
        return (
            list(codes[:count]),
            list(validity[:count]),
            (domain_id.value, cardinality.value, semantics.value),
        )

    def run_selected_export_case(self, device_index):
        state = self.create_state(
            [ScalarType.STRING, ScalarType.INT64], device_index
        )
        batch = self.create_batch(5, device_index)
        try:
            slots = [
                self.add_string_column(
                    batch, [b"", b"a\x00b", b"null", b"\xff", b"tail"],
                    [1, 1, 0, 1, 1]
                ),
                self.add_column(
                    batch, ScalarType.INT64, [10, 20, 999, 40, 50],
                    [1, 1, 0, 1, 1]
                ),
            ]
            self.encode(state, batch, slots)
            dense_ids = [4, 1, 4, 2, 0, 3]
            return (
                self.export_selected_component(state, 1, dense_ids),
                self.export_selected_string_component(state, 0, dense_ids),
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def count_groups(self, batch_records, group_count, device_index):
        specs = (GroupedAggregateSpec * 1)(
            GroupedAggregateSpec(GroupedAggregateKind.COUNT_STAR, ScalarType.INT32, -1)
        )
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_create(
            specs,
            1,
            group_count,
            ScalarType.INT64,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        try:
            for batch, encoded_slot in batch_records:
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_grouped_aggregate_state_update_batch(
                    state, -1, batch, encoded_slot, -1, error, len(error)
                )
                self.assertEqual(status, 0, self._error(error))
            results = (GroupedAggregateResult * group_count)()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_finalize(
                state, results, group_count, error, len(error)
            )
            self.assertEqual(status, 0, self._error(error))
            return [results[index].int64_value for index in range(group_count)]
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    @staticmethod
    def expected(scalar_types, morsels):
        dense_keys = []
        counts = []
        key_to_dense = {}
        for columns, validities, selector in morsels:
            for row, selected in enumerate(selector):
                if not selected:
                    continue
                key = tuple(
                    (
                        columns[component][row].encode("utf-8")
                        if scalar_types[component] == ScalarType.STRING
                        and isinstance(columns[component][row], str)
                        else bytes(columns[component][row])
                        if scalar_types[component] == ScalarType.STRING
                        else columns[component][row]
                    )
                    if validities[component][row]
                    else None
                    for component in range(len(scalar_types))
                )
                if key not in key_to_dense:
                    key_to_dense[key] = len(dense_keys)
                    dense_keys.append(key)
                    counts.append(0)
                counts[key_to_dense[key]] += 1
        return dense_keys, counts

    def run_case(self, scalar_types, morsels, device_index=-1, bounds=None):
        state = (
            self.create_state(scalar_types, device_index)
            if bounds is None
            else self.create_bounded_state(
                scalar_types,
                max_groups=bounds[0],
                max_string_bytes=bounds[1],
                max_live_payload_bytes=bounds[2],
                device_index=device_index,
            )
        )
        batches = []
        try:
            for columns, validities, selector in morsels:
                batch = self.create_batch(len(selector), device_index)
                slots = [
                    self.add_column(batch, scalar_types[index], columns[index], validities[index])
                    for index in range(len(scalar_types))
                ]
                selector_slot = self.add_column(batch, ScalarType.INT32, selector)
                self.apply_selection(batch, selector_slot)
                encoded_slot = self.encode(state, batch, slots)
                batches.append((batch, encoded_slot))

            group_count = self.library.tqex_composite_group_key_active_group_count(state)
            dense_components = [
                self.export_string_component(state, component)
                if scalar_types[component] == ScalarType.STRING
                else self.export_component(state, component)
                for component in range(len(scalar_types))
            ]
            dense_keys = [
                tuple(dense_components[component][group]
                      for component in range(len(scalar_types)))
                for group in range(group_count)
            ]
            counts = self.count_groups(batches, group_count, device_index)
            return dense_keys, counts
        finally:
            for batch, _ in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def run_authoritative_composite_case(self, device_index=-1):
        state = self.create_bounded_state(
            [ScalarType.STRING, ScalarType.INT64],
            max_groups=16,
            max_string_bytes=1024,
            max_live_payload_bytes=64 * 1024 * 1024,
            device_index=device_index,
        )
        batches = []
        keepalive = []
        try:
            cases = (
                (
                    [b"\xff", b"", b"\x00", b"ignored-null"],
                    [1, 1, 1, 0],
                    [2, 0, 1, 0],
                ),
                ([b"", b"tail", b"\xff"], [1, 1, 1], [0, 3, 2]),
            )
            for strings, validity, codes in cases:
                batch = self.create_batch(len(strings), device_index)
                string_slot = self.add_string_column(batch, strings, validity)
                number_slot = self.add_column(
                    batch, ScalarType.INT64, [7] * len(strings)
                )
                keepalive.append(
                    self.attach_dictionary_domain(
                        batch, string_slot, codes, 31337, 4
                    )
                )
                encoded_slot = self.encode(
                    state, batch, [string_slot, number_slot]
                )
                batches.append((batch, encoded_slot))
            group_count = self.library.tqex_composite_group_key_active_group_count(
                state
            )
            strings = self.export_string_component(state, 0)
            numbers = self.export_component(state, 1)
            counts = self.count_groups(batches, group_count, device_index)
            return list(zip(strings, numbers)), counts
        finally:
            for batch, _ in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_version_and_cpu_backend_probe(self):
        self.assertEqual(self.library.tqex_composite_group_key_c_api_version(), 8)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_composite_group_key_backend_available(-1, error, len(error)),
            1,
            self._error(error),
        )
        self.assertEqual(self.library.tqex_composite_group_key_active_group_count(None), 0)
        self.assertEqual(self.library.tqex_composite_group_key_current_string_bytes(None), -1)
        self.assertEqual(
            self.library.tqex_composite_group_key_current_live_payload_bytes(None), -1
        )
        self.assertEqual(
            self.library.tqex_composite_group_key_peak_live_payload_bytes(None), -1
        )

    def _run_packed_numeric_encode_case(self, packed, device_index=-1):
        scalar_types = [ScalarType.INT32, ScalarType.INT64]
        state = (
            self.create_packed_state(
                scalar_types,
                [
                    PackedNumericRange(-2, 2, 1),
                    PackedNumericRange(-10, 10, 1),
                ],
                device_index,
            )
            if packed
            else self.create_state(scalar_types, device_index)
        )
        batches = []
        try:
            morsels = [
                (
                    [2, -2, 0, 1, 99],
                    [1, 1, 0, 1, 1],
                    [-10, 10, 0, -1, 99],
                    [1, 1, 0, 1, 1],
                    [1, 1, 1, 1, 0],
                ),
                (
                    [2, 0, -2, 1, 0],
                    [1, 0, 1, 1, 1],
                    [-10, 5, 0, -1, 0],
                    [1, 1, 0, 1, 1],
                    [1, 1, 1, 1, 1],
                ),
            ]
            for left, left_valid, right, right_valid, selection in morsels:
                batch = self.create_batch(len(left), device_index)
                slots = [
                    self.add_column(
                        batch, ScalarType.INT32, left, left_valid
                    ),
                    self.add_column(
                        batch, ScalarType.INT64, right, right_valid
                    ),
                ]
                selector = self.add_column(
                    batch, ScalarType.INT32, selection
                )
                self.apply_selection(batch, selector)
                batches.append((batch, self.encode(state, batch, slots)))

            group_count = (
                self.library.tqex_composite_group_key_active_group_count(state)
            )
            return (
                list(
                    zip(
                        self.export_component(state, 0),
                        self.export_component(state, 1),
                    )
                ),
                self.count_groups(batches, group_count, device_index),
            )
        finally:
            for batch, _ in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    @staticmethod
    def _packed_mixed_domains(mode="packed"):
        numeric = PackedComponentDomainKind.NUMERIC_RANGE
        dictionary = PackedComponentDomainKind.AUTHORITATIVE_DICTIONARY
        unknown = PackedComponentDomainKind.UNKNOWN
        if mode == "overflow":
            right = PackedComponentDomain(
                numeric, 0, 0, 1 << 62, 0, 0
            )
        elif mode == "unknown":
            right = PackedComponentDomain(unknown, 0, 0, 0, 0, 0)
        else:
            right = PackedComponentDomain(numeric, 0, 10, 11, 0, 0)
        return [
            PackedComponentDomain(numeric, 1, -1, 1, 0, 0),
            PackedComponentDomain(dictionary, 1, 0, 0, 777, 3),
            right,
        ]

    def _run_packed_mixed_encode_case(self, mode, device_index=-1):
        scalar_types = [ScalarType.INT32, ScalarType.STRING, ScalarType.INT64]
        state = (
            self.create_state(scalar_types, device_index)
            if mode == "generic"
            else self.create_packed_mixed_state(
                scalar_types, self._packed_mixed_domains(mode), device_index
            )
        )
        batches = []
        keepalive = []
        try:
            morsels = [
                (
                    [1, -1, 0, 0],
                    [1, 1, 0, 1],
                    [b"red", b"blue", b"ignored", b"green"],
                    [1, 1, 0, 1],
                    [2, 0, 0, 1],
                    [10, 11, 10, 10],
                ),
                (
                    [1, 0, -1, 0],
                    [1, 0, 1, 1],
                    [b"red", b"blue", b"ignored", b"green"],
                    [1, 1, 0, 1],
                    [2, 0, 0, 1],
                    [10, 11, 10, 10],
                ),
            ]
            for left, left_valid, strings, string_valid, codes, right in morsels:
                batch = self.create_batch(len(left), device_index)
                string_slot = self.add_string_column(batch, strings, string_valid)
                keepalive.append(
                    self.attach_dictionary_domain(
                        batch, string_slot, codes, 777, 3
                    )
                )
                slots = [
                    self.add_column(batch, ScalarType.INT32, left, left_valid),
                    string_slot,
                    self.add_column(batch, ScalarType.INT64, right),
                ]
                batches.append((batch, self.encode(state, batch, slots)))

            group_count = (
                self.library.tqex_composite_group_key_active_group_count(state)
            )
            dense = list(
                zip(
                    self.export_component(state, 0),
                    self.export_string_component(state, 1),
                    self.export_component(state, 2),
                )
            )
            return dense, self.count_groups(
                batches, group_count, device_index
            )
        finally:
            for batch, _ in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_packed_numeric_matches_generic_stable_dense_ids_and_nulls_cpu(self):
        packed = self._run_packed_numeric_encode_case(True)
        generic = self._run_packed_numeric_encode_case(False)
        self.assertEqual(packed, generic)
        self.assertEqual(
            packed,
            (
                [
                    (2, -10),
                    (-2, 10),
                    (None, None),
                    (1, -1),
                    (None, 5),
                    (-2, None),
                    (0, 0),
                ],
                [2, 1, 1, 2, 1, 1, 1],
            ),
        )

    def test_packed_mixed_matches_generic_stable_dense_ids_and_null_tags_cpu(self):
        packed = self._run_packed_mixed_encode_case("packed")
        self.assertEqual(
            packed, self._run_packed_mixed_encode_case("generic")
        )
        self.assertEqual(
            packed,
            (
                [
                    (1, b"red", 10),
                    (-1, b"blue", 11),
                    (None, None, 10),
                    (0, b"green", 10),
                    (None, b"blue", 11),
                    (-1, None, 10),
                ],
                [2, 1, 1, 2, 1, 1],
            ),
        )

    def test_packed_mixed_unknown_and_overflow_domains_fall_back_exactly(self):
        previous = os.environ.get("TQEX_TEST_COMPOSITE_FINGERPRINT_BITS")
        os.environ["TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"] = "0"
        try:
            generic = self._run_packed_mixed_encode_case("generic")
            self.assertEqual(
                self._run_packed_mixed_encode_case("unknown"), generic
            )
            self.assertEqual(
                self._run_packed_mixed_encode_case("overflow"), generic
            )
        finally:
            if previous is None:
                os.environ.pop("TQEX_TEST_COMPOSITE_FINGERPRINT_BITS", None)
            else:
                os.environ["TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"] = previous

    def test_packed_mixed_dictionary_domain_mismatch_fails_before_mutation(self):
        scalar_types = [ScalarType.INT32, ScalarType.STRING, ScalarType.INT64]
        state = self.create_packed_mixed_state(
            scalar_types, self._packed_mixed_domains()
        )
        mismatch = self.create_batch(1)
        retry = self.create_batch(1)
        keepalive = []
        try:
            def prepare(batch, domain_id):
                string_slot = self.add_string_column(batch, [b"red"])
                keepalive.append(
                    self.attach_dictionary_domain(
                        batch, string_slot, [2], domain_id, 3
                    )
                )
                return [
                    self.add_column(batch, ScalarType.INT32, [1]),
                    string_slot,
                    self.add_column(batch, ScalarType.INT64, [10]),
                ]

            self.encode_failure(
                state, mismatch, prepare(mismatch, 778), "domain mismatch"
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 0
            )
            self.encode(state, retry, prepare(retry, 777))
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 1
            )
        finally:
            self.library.tqex_batch_destroy(retry)
            self.library.tqex_batch_destroy(mismatch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_packed_mixed_widens_dictionary_codes_before_large_multiplier(self):
        numeric = PackedComponentDomainKind.NUMERIC_RANGE
        dictionary = PackedComponentDomainKind.AUTHORITATIVE_DICTIONARY
        state = self.create_packed_mixed_state(
            [ScalarType.INT64, ScalarType.STRING],
            [
                PackedComponentDomain(numeric, 0, 0, (1 << 31) - 1, 0, 0),
                PackedComponentDomain(dictionary, 0, 0, 0, 4242, 3),
            ],
        )
        batch = self.create_batch(2)
        keepalive = None
        try:
            number_slot = self.add_column(batch, ScalarType.INT64, [0, 0])
            string_slot = self.add_string_column(batch, [b"zero", b"two"])
            keepalive = self.attach_dictionary_domain(
                batch, string_slot, [0, 2], 4242, 3
            )
            self.encode(state, batch, [number_slot, string_slot])
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 2
            )
            self.assertEqual(
                self.export_string_component(state, 1), [b"zero", b"two"]
            )
        finally:
            self.assertIsNotNone(keepalive)
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_packed_numeric_matches_cpu_and_generic(self):
        self.assertEqual(
            self._run_packed_numeric_encode_case(True, 0),
            self._run_packed_numeric_encode_case(True, -1),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_packed_mixed_matches_cpu_and_generic(self):
        self.assertEqual(
            self._run_packed_mixed_encode_case("packed", 0),
            self._run_packed_mixed_encode_case("packed", -1),
        )

    @unittest.skipUnless(
        os.environ.get("TQEX_RUN_PERF_TESTS") == "1",
        "set TQEX_RUN_PERF_TESTS=1 for the packed-mixed microbenchmark",
    )
    def _assert_packed_mixed_micro_is_faster(self, device_index):
        row_count = 1 << 17
        categories = [b"Chrome", b"Firefox", b"Safari", b"Edge"]
        codes = [index & 3 for index in range(row_count)]
        strings = [categories[code] for code in codes]
        numbers = [index & 7 for index in range(row_count)]

        def measure(mode):
            samples = []
            for _ in range(3):
                scalar_types = [ScalarType.INT32, ScalarType.STRING]
                if mode == "packed":
                    domains = [
                        PackedComponentDomain(
                            PackedComponentDomainKind.NUMERIC_RANGE,
                            0,
                            0,
                            7,
                            0,
                            0,
                        ),
                        PackedComponentDomain(
                            PackedComponentDomainKind.AUTHORITATIVE_DICTIONARY,
                            0,
                            0,
                            0,
                            9001,
                            4,
                        ),
                    ]
                    state = self.create_packed_mixed_state(
                        scalar_types, domains, device_index
                    )
                else:
                    state = self.create_state(scalar_types, device_index)
                batch = self.create_batch(row_count, device_index)
                keepalive = None
                try:
                    number_slot = self.add_column(
                        batch, ScalarType.INT32, numbers
                    )
                    string_slot = self.add_string_column(batch, strings)
                    keepalive = self.attach_dictionary_domain(
                        batch, string_slot, codes, 9001, 4
                    )
                    if device_index >= 0:
                        torch.cuda.synchronize(device_index)
                    started = time.perf_counter()
                    self.encode(state, batch, [number_slot, string_slot])
                    if device_index >= 0:
                        torch.cuda.synchronize(device_index)
                    samples.append(time.perf_counter() - started)
                finally:
                    self.assertIsNotNone(keepalive)
                    self.library.tqex_batch_destroy(batch)
                    self.library.tqex_composite_group_key_state_destroy(state)
            return sorted(samples)[1]

        packed_seconds = measure("packed")
        generic_seconds = measure("generic")
        print(
            f"packed-mixed device={device_index} rows={row_count} "
            f"groups=32 packed_ms={packed_seconds * 1000:.3f} "
            f"generic_ms={generic_seconds * 1000:.3f} "
            f"speedup={generic_seconds / packed_seconds:.3f}x"
        )
        self.assertLess(
            packed_seconds,
            generic_seconds,
            f"packed={packed_seconds:.6f}s generic={generic_seconds:.6f}s",
        )

    def test_packed_mixed_micro_is_faster_than_generic_exact_path(self):
        self._assert_packed_mixed_micro_is_faster(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_packed_mixed_micro_is_faster_than_generic_exact_path(self):
        self._assert_packed_mixed_micro_is_faster(0)

    def test_packed_numeric_creation_preflights_ranges_and_product(self):
        def assert_fails(scalar_types, ranges, expected):
            types = (ctypes.c_int32 * len(scalar_types))(*scalar_types)
            range_specs = (PackedNumericRange * len(ranges))(*ranges)
            state = ctypes.POINTER(CompositeState)()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_create_packed_numeric(
                types,
                range_specs,
                len(scalar_types),
                -1,
                ctypes.byref(state),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertFalse(state)
            self.assertIn(expected, self._error(error))

        assert_fails(
            [ScalarType.STRING], [PackedNumericRange(0, 1, 0)], "INT32/INT64"
        )
        assert_fails(
            [ScalarType.INT32], [PackedNumericRange(2, 1, 0)], "min_value"
        )
        assert_fails(
            [ScalarType.INT32], [PackedNumericRange(0, 1, 2)], "nullable"
        )
        assert_fails(
            [ScalarType.INT32],
            [PackedNumericRange(-(1 << 31) - 1, 0, 0)],
            "physical INT32",
        )
        assert_fails(
            [ScalarType.INT64],
            [PackedNumericRange(0, (1 << 63) - 1, 0)],
            "product",
        )
        assert_fails(
            [ScalarType.INT64, ScalarType.INT64],
            [
                PackedNumericRange(0, 3_037_000_499, 0),
                PackedNumericRange(0, 3_037_000_499, 0),
            ],
            "product",
        )

        state = self.create_packed_state(
            [ScalarType.INT64],
            [PackedNumericRange(0, (1 << 63) - 2, 0)],
        )
        self.library.tqex_composite_group_key_state_destroy(state)

    def test_packed_numeric_runtime_violation_fails_before_mutation_and_retries(self):
        state = self.create_packed_state(
            [ScalarType.INT32, ScalarType.INT64],
            [PackedNumericRange(0, 5, 0), PackedNumericRange(-1, 1, 1)],
        )
        outside = self.create_batch(2)
        unexpected_null = self.create_batch(1)
        retry = self.create_batch(2)
        try:
            outside_slots = [
                self.add_column(outside, ScalarType.INT32, [1, 6]),
                self.add_column(outside, ScalarType.INT64, [0, 0]),
            ]
            self.encode_failure(state, outside, outside_slots, "declared range")
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 0
            )

            null_slots = [
                self.add_column(
                    unexpected_null, ScalarType.INT32, [0], [0]
                ),
                self.add_column(
                    unexpected_null, ScalarType.INT64, [0], [1]
                ),
            ]
            self.encode_failure(
                state, unexpected_null, null_slots, "nullability"
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 0
            )

            retry_slots = [
                self.add_column(retry, ScalarType.INT32, [1, 5]),
                self.add_column(
                    retry, ScalarType.INT64, [0, 0], [1, 0]
                ),
            ]
            self.encode(state, retry, retry_slots)
            self.assertEqual(
                list(
                    zip(
                        self.export_component(state, 0),
                        self.export_component(state, 1),
                    )
                ),
                [(1, 0), (5, None)],
            )
        finally:
            self.library.tqex_batch_destroy(retry)
            self.library.tqex_batch_destroy(unexpected_null)
            self.library.tqex_batch_destroy(outside)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_packed_numeric_identity_ignores_forced_fingerprint_collisions(self):
        previous = os.environ.get("TQEX_TEST_COMPOSITE_FINGERPRINT_BITS")
        os.environ["TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"] = "0"
        try:
            self.assertEqual(
                self._run_packed_numeric_encode_case(True),
                self._run_packed_numeric_encode_case(False),
            )
        finally:
            if previous is None:
                os.environ.pop("TQEX_TEST_COMPOSITE_FINGERPRINT_BITS", None)
            else:
                os.environ["TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"] = previous

    def test_numeric_lookup_is_read_only_and_invalidates_absent_null_and_unselected(self):
        self.assertEqual(self.run_numeric_lookup_case(), [2, 1])

    def test_packed_numeric_lookup_matches_generic_read_only_semantics(self):
        self.assertEqual(
            self.run_numeric_lookup_case(packed=True),
            self.run_numeric_lookup_case(packed=False),
        )

    def test_numeric_lookup_rejects_malformed_key_count(self):
        state = self.create_state([ScalarType.INT32, ScalarType.INT64])
        batch = self.create_batch(1)
        try:
            slot = self.add_column(batch, ScalarType.INT32, [1])
            slots = (ctypes.c_int32 * 1)(slot)
            output_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_lookup_batch(
                state,
                batch,
                slots,
                1,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertEqual(output_slot.value, -1)
            self.assertIn("key count differs", self._error(error))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_invalid_key_count_scalar_slot_and_device_fail_closed(self):
        def assert_create_fails(scalar_types, key_count, expected):
            types = (ctypes.c_int32 * len(scalar_types))(*scalar_types)
            state = ctypes.POINTER(CompositeState)()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_create(
                types,
                key_count,
                -1,
                ctypes.byref(state),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertFalse(state)
            self.assertIn(expected, self._error(error))

        assert_create_fails([ScalarType.INT32], 0, "between one and eight")
        assert_create_fails([ScalarType.INT32] * 9, 9, "between one and eight")
        assert_create_fails([ScalarType.INT32, 99], 2, "unsupported")

        types = (ctypes.c_int32 * 1)(ScalarType.INT32)
        for bounds, expected in (
            ((-1, 0, 1024), "non-negative"),
            ((1, -1, 1024), "non-negative"),
            ((1, 0, -1), "non-negative"),
            ((1, 0, 0), "initial resident arenas"),
        ):
            state = ctypes.POINTER(CompositeState)()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_create_bounded(
                types,
                1,
                -1,
                bounds[0],
                bounds[1],
                bounds[2],
                ctypes.byref(state),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertFalse(state)
            self.assertIn(expected, self._error(error))

        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_composite_group_key_backend_available(
                -2, error, len(error)
            ),
            0,
        )
        self.assertIn("device index", self._error(error))

    def test_authoritative_varchar_component_preserves_raw_representatives(self):
        self.assertEqual(
            self.run_authoritative_composite_case(),
            (
                [(b"\xff", 7), (b"", 7), (b"\x00", 7), (None, 7), (b"tail", 7)],
                [2, 2, 1, 1, 1],
            ),
        )

    def test_selected_authoritative_dictionary_codes_preserve_domain_and_null(self):
        state = self.create_state([ScalarType.STRING, ScalarType.INT64])
        batch = self.create_batch(5)
        keepalive = None
        try:
            string_slot = self.add_string_column(
                batch,
                [b"\xff", b"", b"\x00", b"ignored-null", b"tail"],
                [1, 1, 1, 0, 1],
            )
            number_slot = self.add_column(
                batch, ScalarType.INT64, [7, 7, 7, 7, 7]
            )
            keepalive = self.attach_dictionary_domain(
                batch, string_slot, [2, 0, 1, 0, 3], 31337, 4
            )
            self.encode(state, batch, [string_slot, number_slot])
            self.assertEqual(
                self.export_selected_dictionary_codes(
                    state, 0, [4, 0, 3, 1, 2]
                ),
                ([3, 2, 0, 0, 1], [1, 1, 0, 1, 1], (31337, 4, 2)),
            )
        finally:
            self.assertIsNotNone(keepalive)
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_authoritative_composite_domain_mismatch_fails_closed_and_retries(self):
        state = self.create_state([ScalarType.STRING, ScalarType.INT64])
        first = self.create_batch(1)
        mismatch = self.create_batch(1)
        retry = self.create_batch(1)
        keepalive = []
        try:
            def prepare(batch, value, domain_id):
                string_slot = self.add_string_column(batch, [value])
                number_slot = self.add_column(batch, ScalarType.INT64, [1])
                keepalive.append(
                    self.attach_dictionary_domain(
                        batch, string_slot, [0], domain_id, 1
                    )
                )
                return [string_slot, number_slot]

            self.encode(state, first, prepare(first, b"a", 500))
            mismatch_slots = prepare(mismatch, b"b", 501)
            self.encode_failure(state, mismatch, mismatch_slots, "domain mismatch")
            self.encode(state, retry, prepare(retry, b"a", 500))
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 1
            )
        finally:
            self.library.tqex_batch_destroy(retry)
            self.library.tqex_batch_destroy(mismatch)
            self.library.tqex_batch_destroy(first)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_raw_composite_mode_ignores_later_authoritative_sidecar(self):
        state = self.create_state([ScalarType.STRING, ScalarType.INT64])
        raw = self.create_batch(1)
        coded = self.create_batch(1)
        try:
            raw_slots = [
                self.add_string_column(raw, [b"same"]),
                self.add_column(raw, ScalarType.INT64, [4]),
            ]
            self.encode(state, raw, raw_slots)
            coded_string = self.add_string_column(coded, [b"same"])
            codes = self.attach_dictionary_domain(coded, coded_string, [0], 600, 1)
            self.assertIsNotNone(codes)
            coded_slots = [
                coded_string,
                self.add_column(coded, ScalarType.INT64, [4]),
            ]
            self.encode(state, coded, coded_slots)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 1
            )
        finally:
            self.library.tqex_batch_destroy(coded)
            self.library.tqex_batch_destroy(raw)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_authoritative_composite_max_cardinality_is_admitted(self):
        state = self.create_state([ScalarType.STRING, ScalarType.INT64])
        batch = self.create_batch(1)
        try:
            string_slot = self.add_string_column(batch, [b"value"])
            number_slot = self.add_column(batch, ScalarType.INT64, [1])
            codes = self.attach_dictionary_domain(
                batch,
                string_slot,
                [0],
                700,
                2**31 - 1,
            )
            self.assertIsNotNone(codes)
            self.encode(state, batch, [string_slot, number_slot])
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 1
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

        state = self.create_state([ScalarType.INT32, ScalarType.INT64])
        batch = self.create_batch(1)
        try:
            slots = (ctypes.c_int32 * 2)(0, 99)
            output_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_encode_batch(
                state,
                batch,
                slots,
                2,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertEqual(output_slot.value, -1)
            self.assertIn("slot is out of range", self._error(error))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_abi_v2_export_symbols_reject_the_wrong_component_kind(self):
        self.assertTrue(
            hasattr(
                self.library,
                "tqex_composite_group_key_state_export_dense_string_component",
            )
        )
        state = self.create_state([ScalarType.STRING, ScalarType.INT64])
        batch = self.create_batch(1)
        try:
            slots = [
                self.add_string_column(batch, [b"value"], [1]),
                self.add_column(batch, ScalarType.INT64, [7], [1]),
            ]
            self.encode(state, batch, slots)

            values = (ctypes.c_int64 * 1)()
            validity = (ctypes.c_uint8 * 1)()
            written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_export_dense_component(
                state,
                0,
                0,
                values,
                validity,
                1,
                ctypes.byref(written),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("does not accept VARCHAR", self._error(error))

            offsets = (ctypes.c_int64 * 2)()
            payload = (ctypes.c_uint8 * 8)()
            offsets_written = ctypes.c_int64(-1)
            bytes_written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_export_dense_string_component(
                state,
                1,
                0,
                offsets,
                2,
                payload,
                8,
                validity,
                1,
                ctypes.byref(offsets_written),
                ctypes.byref(bytes_written),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("requires a VARCHAR", self._error(error))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_string_component_export_respects_byte_boundaries_and_validity(self):
        state = self.create_state([ScalarType.STRING, ScalarType.INT32])
        batch = self.create_batch(4)
        try:
            slots = [
                self.add_string_column(
                    batch,
                    [b"a", b"long", b"", b"ignored-null"],
                    [1, 1, 1, 0],
                ),
                self.add_column(batch, ScalarType.INT32, [1, 2, 3, 4]),
            ]
            self.encode(state, batch, slots)
            self.assertEqual(
                self.export_string_component(
                    state, 0, 0, 4, bytes_capacity=1
                ),
                [b"a"],
            )
            self.assertEqual(
                self.export_string_component(
                    state, 0, 1, 3, bytes_capacity=4
                ),
                [b"long", b"", None],
            )
            self.assertEqual(
                self.export_component(state, 1), [1, 2, 3, 4]
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_selected_component_exports_preserve_order_duplicates_and_validity(self):
        state = self.create_state(
            [ScalarType.STRING, ScalarType.INT64, ScalarType.STRING]
        )
        batch = self.create_batch(6)
        try:
            slots = [
                self.add_string_column(
                    batch,
                    [b"", b"a\x00b", b"ignored-null", b"\xff", b"tail", b"unused"],
                    [1, 1, 0, 1, 1, 1],
                ),
                self.add_column(
                    batch,
                    ScalarType.INT64,
                    [10, 20, 999, 40, 50, 60],
                    [1, 1, 0, 1, 1, 1],
                ),
                self.add_string_column(
                    batch,
                    [b"zero", b"one", b"null", b"three", b"", b"unused"],
                    [1, 1, 0, 1, 1, 1],
                ),
            ]
            selector = self.add_column(
                batch, ScalarType.INT32, [1, 1, 1, 1, 1, 0]
            )
            self.apply_selection(batch, selector)
            self.encode(state, batch, slots)
            dense_ids = [4, 1, 4, 2, 0, 3]
            self.assertEqual(
                self.export_selected_component(state, 1, dense_ids),
                [50, 20, 50, None, 10, 40],
            )
            self.assertEqual(
                self.export_selected_string_component(state, 0, dense_ids),
                [b"tail", b"a\x00b", b"tail", None, b"", b"\xff"],
            )
            self.assertEqual(
                self.export_selected_string_component(state, 2, dense_ids),
                [b"", b"one", b"", None, b"zero", b"three"],
            )
            self.assertEqual(self.export_selected_component(state, 1, []), [])
            self.assertEqual(
                self.export_selected_string_component(state, 0, []), []
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_selected_string_export_preflights_capacity_and_keeps_state_reusable(self):
        state = self.create_bounded_state(
            [ScalarType.STRING],
            max_groups=8,
            max_string_bytes=1024,
            max_live_payload_bytes=8 * 1024 * 1024,
        )
        batch = self.create_batch(3)
        try:
            slot = self.add_string_column(batch, [b"alpha", b"beta", b"gamma"])
            self.encode(state, batch, [slot])
            ids = (ctypes.c_int64 * 3)(2, 0, 1)
            offsets = (ctypes.c_int64 * 4)()
            payload = (ctypes.c_uint8 * 4)()
            validity = (ctypes.c_uint8 * 3)()
            offsets_written = ctypes.c_int64(-1)
            bytes_written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_export_selected_dense_string_component(
                state,
                0,
                ids,
                3,
                offsets,
                4,
                payload,
                4,
                validity,
                3,
                ctypes.byref(offsets_written),
                ctypes.byref(bytes_written),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("byte capacity", self._error(error))
            self.assertEqual(offsets_written.value, 0)
            self.assertEqual(bytes_written.value, 0)
            self.assertEqual(
                self.export_selected_string_component(state, 0, [2, 0, 1]),
                [b"gamma", b"alpha", b"beta"],
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_selected_string_export_preflights_live_workspace(self):
        state = self.create_bounded_state(
            [ScalarType.STRING],
            max_groups=1,
            max_string_bytes=16,
            max_live_payload_bytes=1024 * 1024,
        )
        batch = self.create_batch(1)
        try:
            slot = self.add_string_column(batch, [b"resident"])
            self.encode(state, batch, [slot])
            count = 20_000
            ids = (ctypes.c_int64 * count)(*([0] * count))
            offsets = (ctypes.c_int64 * (count + 1))()
            payload = (ctypes.c_uint8 * (count * 8))()
            validity = (ctypes.c_uint8 * count)()
            offsets_written = ctypes.c_int64(-1)
            bytes_written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_export_selected_dense_string_component(
                state,
                0,
                ids,
                count,
                offsets,
                count + 1,
                payload,
                count * 8,
                validity,
                count,
                ctypes.byref(offsets_written),
                ctypes.byref(bytes_written),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("max_live_payload_bytes", self._error(error))
            self.assertEqual(offsets_written.value, 0)
            self.assertEqual(bytes_written.value, 0)
            self.assertEqual(
                self.export_selected_string_component(state, 0, [0]),
                [b"resident"],
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_two_components_preserve_extremes_null_combinations_and_chunked_export(self):
        scalar_types = [ScalarType.INT32, ScalarType.INT64]
        morsels = [
            (
                [[-(2**31), -(2**31), 7, 7, 7, 9, 0], [-(2**63), 4, -(2**63), 5, 5, 8, 0]],
                [[1, 1, 0, 1, 1, 1, 0], [1, 0, 1, 1, 1, 1, 0]],
                [1, 1, 1, 1, 1, 0, 1],
            ),
            (
                [[7, -(2**31), 7, 11], [5, -(2**63), 6, 12]],
                [[1, 1, 0, 1], [1, 1, 1, 0]],
                [1, 1, 1, 1],
            ),
        ]
        result = self.run_case(scalar_types, morsels)
        self.assertEqual(result, self.expected(scalar_types, morsels))

        state = self.create_state(scalar_types)
        batch = self.create_batch(4)
        try:
            slots = [
                self.add_column(batch, ScalarType.INT32, [1, 2, 3, 4], [1, 1, 1, 1]),
                self.add_column(batch, ScalarType.INT64, [10, 20, 30, 40], [1, 1, 1, 1]),
            ]
            self.encode(state, batch, slots)
            self.assertEqual(self.export_component(state, 0, start=1, capacity=2), [2, 3])
            self.assertEqual(self.export_component(state, 1, start=2, capacity=2), [30, 40])
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_mixed_numeric_varchar_preserves_raw_bytes_null_and_long_prefixes(self):
        scalar_types = [ScalarType.INT32, ScalarType.STRING]
        prefix = b"shared-prefix-" + b"x" * 96
        snow = "雪".encode("utf-8")
        morsels = [
            (
                [[1, 1, 1, 1, 2, 2, 2, 9, 9],
                 [b"", b"ignored-null-a", b"\x00", b"\xff", snow,
                  prefix + b"A", prefix + b"B", b"", b"ignored-null-b"]],
                [[1, 1, 1, 1, 1, 1, 1, 0, 0],
                 [1, 0, 1, 1, 1, 1, 1, 1, 0]],
                [1, 1, 1, 1, 1, 1, 1, 1, 1],
            ),
            (
                [[1, 1, 2, 2, 9, 3, 4],
                 [b"different-null-payload", b"\x00", snow,
                  prefix + b"B", b"", b"a\x00b\xff", "终".encode("utf-8")]],
                [[1, 1, 1, 1, 0, 1, 1],
                 [0, 1, 1, 1, 1, 1, 1]],
                [1, 1, 1, 1, 1, 1, 0],
            ),
        ]
        expected = self.expected(scalar_types, morsels)
        self.assertEqual(self.run_case(scalar_types, morsels), expected)
        if torch.cuda.is_available():
            self.assertEqual(self.run_case(scalar_types, morsels, 0), expected)

    def test_eight_mixed_components_are_exact_across_morsels(self):
        scalar_types = [
            ScalarType.STRING,
            ScalarType.INT32,
            ScalarType.STRING,
            ScalarType.INT64,
            ScalarType.STRING,
            ScalarType.INT32,
            ScalarType.STRING,
            ScalarType.INT64,
        ]
        morsels = [
            (
                [
                    [b"", b"\x00", b"alpha", b"alpha", b"raw-null"],
                    [1, 1, 2, 2, 7],
                    [b"\xff", b"\xff", "中".encode(), "中".encode(), b"n"],
                    [10, 10, 20, 20, 30],
                    [b"a", b"a", b"b", b"b", b"c"],
                    [3, 3, 4, 4, 5],
                    [b"tail", b"tail", b"x\x00y", b"x\x00y", b"z"],
                    [40, 40, 50, 50, 60],
                ],
                [
                    [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 0, 1],
                    [1, 1, 1, 1, 1],
                    [1, 0, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                ],
                [1, 1, 1, 1, 1],
            ),
            (
                [
                    [b"", b"alpha", b"different-null", b"new"],
                    [1, 2, 7, 9],
                    [b"\xff", "中".encode(), b"n", b"new2"],
                    [10, 20, 30, 90],
                    [b"different-null", b"b", b"c", b"new3"],
                    [3, 4, 5, 10],
                    [b"tail", b"x\x00y", b"z", b"new4"],
                    [40, 50, 60, 100],
                ],
                [
                    [1, 1, 0, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [0, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                ],
                [1, 1, 1, 1],
            ),
        ]
        expected = self.expected(scalar_types, morsels)
        self.assertEqual(self.run_case(scalar_types, morsels), expected)
        if torch.cuda.is_available():
            self.assertEqual(self.run_case(scalar_types, morsels, 0), expected)

    def test_four_components_are_exact_across_morsels(self):
        scalar_types = [ScalarType.INT32, ScalarType.INT64, ScalarType.INT32, ScalarType.INT64]
        morsels = [
            (
                [[1, 1, 2, 2, 1], [10, 10, 20, 20, 10], [3, 3, 4, 4, 3], [30, 30, 40, 41, 30]],
                [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 0, 1, 1, 1], [1, 1, 1, 1, 1]],
                [1, 1, 1, 1, 1],
            ),
            (
                [[2, 1, 5], [20, 10, 50], [4, 3, 6], [40, 30, 60]],
                [[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 1]],
                [1, 1, 1],
            ),
        ]
        self.assertEqual(self.run_case(scalar_types, morsels), self.expected(scalar_types, morsels))

    def test_random_partition_preserves_dense_ids_and_counts(self):
        scalar_types = [ScalarType.INT32, ScalarType.INT64, ScalarType.INT32, ScalarType.INT64]
        rng = random.Random(20260831)
        row_count = 96
        columns = [
            [rng.choice([-(2**31), -7, 0, 4, 19]) for _ in range(row_count)],
            [rng.choice([-(2**63), -1, 0, 2**40]) for _ in range(row_count)],
            [rng.randrange(-3, 4) for _ in range(row_count)],
            [rng.choice([-(2**63), 8, 9, 2**63 - 1]) for _ in range(row_count)],
        ]
        validities = [
            [0 if rng.randrange(7) == 0 else 1 for _ in range(row_count)]
            for _ in scalar_types
        ]
        selector = [0 if rng.randrange(9) == 0 else 1 for _ in range(row_count)]
        single = [(columns, validities, selector)]
        split = []
        start = 0
        while start < row_count:
            width = min(rng.randint(1, 11), row_count - start)
            split.append(
                (
                    [column[start : start + width] for column in columns],
                    [valid[start : start + width] for valid in validities],
                    selector[start : start + width],
                )
            )
            start += width
        self.assertEqual(self.run_case(scalar_types, split), self.run_case(scalar_types, single))
        self.assertEqual(self.run_case(scalar_types, split), self.expected(scalar_types, split))

    def test_eight_components_preserve_cross_morsel_null_patterns(self):
        scalar_types = [
            ScalarType.INT32,
            ScalarType.INT64,
            ScalarType.INT32,
            ScalarType.INT64,
            ScalarType.INT32,
            ScalarType.INT64,
            ScalarType.INT32,
            ScalarType.INT64,
        ]
        morsels = [
            (
                [
                    [1, 1, 9, 9, 1, -(2**31)],
                    [10, 10, 10, 10, 10, -(2**63)],
                    [2, 2, 2, 2, 2, 3],
                    [20, 20, 20, 20, 20, 30],
                    [3, 3, 3, 3, 3, 4],
                    [30, 30, 30, 30, 30, 40],
                    [4, 4, 4, 4, 4, 5],
                    [40, 40, 40, 40, 40, 50],
                ],
                [
                    [1, 0, 1, 0, 1, 1],
                    [1, 1, 0, 0, 1, 1],
                    [1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1],
                ],
                [1, 1, 1, 1, 1, 1],
            ),
            (
                [
                    [123, 1, 777, 9, 12],
                    [456, 10, 888, 10, 13],
                    [2, 2, 2, 2, 14],
                    [20, 20, 20, 20, 15],
                    [3, 3, 3, 3, 16],
                    [30, 30, 30, 30, 17],
                    [4, 4, 4, 4, 18],
                    [40, 40, 40, 40, 19],
                ],
                [
                    [0, 1, 0, 1, 1],
                    [1, 1, 0, 0, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                ],
                [1, 1, 1, 1, 1],
            ),
        ]
        expected = self.expected(scalar_types, morsels)
        self.assertEqual(self.run_case(scalar_types, morsels), expected)
        if torch.cuda.is_available():
            self.assertEqual(self.run_case(scalar_types, morsels, 0), expected)

    def test_forced_fingerprint_collisions_still_use_exact_tuple_identity(self):
        scalar_types = [
            ScalarType.INT32,
            ScalarType.INT64,
            ScalarType.INT32,
            ScalarType.INT64,
        ]
        morsels = [
            (
                [[1, 1, 2, 2, 3], [10, 10, 20, 20, 30], [7, 7, 8, 8, 9], [70, 70, 80, 81, 90]],
                [[1, 0, 1, 1, 1], [1, 1, 1, 0, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
                [1, 1, 1, 1, 1],
            ),
            (
                [[99, 1, 2, 4, 4], [10, 10, 20, 40, 40], [7, 7, 8, 10, 10], [70, 70, 80, 100, 101]],
                [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]],
                [1, 1, 1, 1, 1],
            ),
            (
                [[2, 4, 5], [20, 40, 50], [8, 77, 11], [81, 100, 110]],
                [[1, 1, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]],
                [1, 1, 1],
            ),
        ]
        variable = "TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"
        previous = os.environ.get(variable)
        os.environ[variable] = "0"
        try:
            expected = self.expected(scalar_types, morsels)
            self.assertEqual(self.run_case(scalar_types, morsels), expected)
            if torch.cuda.is_available():
                self.assertEqual(self.run_case(scalar_types, morsels, 0), expected)
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous

    def test_forced_mixed_collisions_use_exact_string_tuple_fallback(self):
        row_count = 768
        strings = [
            f"key-{value:04d}".encode("utf-8") + bytes([value % 256])
            for value in range(row_count)
        ]
        numbers = [value * 37 - 11 for value in range(row_count)]
        suffixes = [
            (b"prefix-" + b"x" * 72 + value.to_bytes(4, "little"))
            for value in range(row_count)
        ]
        validity = [1] * row_count
        selector = [1] * row_count
        morsels = [
            (
                [strings, numbers, suffixes],
                [validity, validity, validity],
                selector,
            ),
            (
                [
                    list(reversed(strings)),
                    list(reversed(numbers)),
                    list(reversed(suffixes)),
                ],
                [validity, validity, validity],
                selector,
            ),
        ]
        variable = "TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"
        previous = os.environ.get(variable)
        os.environ[variable] = "0"
        try:
            expected = self.expected(
                [ScalarType.STRING, ScalarType.INT64, ScalarType.STRING],
                morsels,
            )
            self.assertEqual(
                self.run_case(
                    [ScalarType.STRING, ScalarType.INT64, ScalarType.STRING],
                    morsels,
                ),
                expected,
            )
            if torch.cuda.is_available():
                self.assertEqual(
                    self.run_case(
                        [ScalarType.STRING, ScalarType.INT64, ScalarType.STRING],
                        morsels,
                        0,
                    ),
                    expected,
                )
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous

    def test_default_primary_collision_is_narrowed_by_secondary_before_expansion(self):
        row_count = 16_384
        primary_base = 1_315_423_911

        def signed_int64(value):
            return ((value + 2**63) % 2**64) - 2**63

        values32 = list(range(row_count))
        values64 = [signed_int64(-primary_base * value) for value in values32]
        selector = [1] * row_count
        validity = [1] * row_count
        morsels = [
            ([values32, values64], [validity, validity], selector),
            (
                [list(reversed(values32)), list(reversed(values64))],
                [validity, validity],
                selector,
            ),
        ]
        started = time.monotonic()
        dense_keys, counts = self.run_case(
            [ScalarType.INT32, ScalarType.INT64], morsels
        )
        self.assertEqual(dense_keys, list(zip(values32, values64)))
        self.assertEqual(counts, [2] * row_count)
        self.assertLess(time.monotonic() - started, 10.0)

    def test_forced_dual_collision_shared_range_uses_exact_fallback(self):
        row_count = 768
        values32 = list(range(row_count))
        values64 = [value * 17 - 9 for value in values32]
        validity = [1] * row_count
        selector = [1] * row_count
        morsels = [
            ([values32, values64], [validity, validity], selector),
            (
                [list(reversed(values32)), list(reversed(values64))],
                [validity, validity],
                selector,
            ),
        ]
        variable = "TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"
        previous = os.environ.get(variable)
        os.environ[variable] = "0"
        try:
            dense_keys, counts = self.run_case(
                [ScalarType.INT32, ScalarType.INT64], morsels
            )
            self.assertEqual(dense_keys, list(zip(values32, values64)))
            self.assertEqual(counts, [2] * row_count)
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous

    def test_forced_dual_collision_single_query_range_uses_exact_fallback(self):
        row_count = (1 << 18) + 1
        values32 = list(range(row_count))
        values64 = [value * 31 - 11 for value in values32]
        validity = [1] * row_count
        selector = [1] * row_count
        variable = "TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"
        previous = os.environ.get(variable)
        os.environ[variable] = "0"
        state = None
        try:
            state = self.create_state(
                [ScalarType.INT32, ScalarType.INT64]
            )
            first = self.create_batch(row_count)
            try:
                slots = [
                    self.add_column(first, ScalarType.INT32, values32, validity),
                    self.add_column(first, ScalarType.INT64, values64, validity),
                ]
                self.encode(state, first, slots)
            finally:
                self.library.tqex_batch_destroy(first)

            second = self.create_batch(1)
            try:
                slots = [
                    self.add_column(second, ScalarType.INT32, [values32[-1]], [1]),
                    self.add_column(second, ScalarType.INT64, [values64[-1]], [1]),
                ]
                self.encode(state, second, slots)
            finally:
                self.library.tqex_batch_destroy(second)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state),
                row_count,
            )
        finally:
            if state:
                self.library.tqex_composite_group_key_state_destroy(state)
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous

    def test_default_dual_collision_uses_non_quadratic_exact_fallback(self):
        row_count = 16_384
        delta2 = 2_502_281_676_591_815_173
        delta3 = 8_324_718_565_595_457_484

        def signed_int64(value):
            return ((value + 2**63) % 2**64) - 2**63

        first = list(range(row_count))
        second = [signed_int64(value * delta2) for value in first]
        third = [signed_int64(value * delta3) for value in first]
        next_first = list(reversed(first[: row_count // 2])) + list(
            range(row_count, row_count + row_count // 2)
        )
        next_second = [signed_int64(value * delta2) for value in next_first]
        next_third = [signed_int64(value * delta3) for value in next_first]
        validity = [1] * row_count
        selector = [1] * row_count
        morsels = [
            ([first, second, third], [validity, validity, validity], selector),
            (
                [next_first, next_second, next_third],
                [validity, validity, validity],
                selector,
            ),
        ]
        started = time.monotonic()
        dense_keys, counts = self.run_case(
            [ScalarType.INT64, ScalarType.INT64, ScalarType.INT64], morsels
        )
        expected = self.expected(
            [ScalarType.INT64, ScalarType.INT64, ScalarType.INT64], morsels
        )
        self.assertEqual((dense_keys, counts), expected)
        self.assertLess(time.monotonic() - started, 10.0)
        if torch.cuda.is_available():
            self.assertEqual(
                self.run_case(
                    [ScalarType.INT64, ScalarType.INT64, ScalarType.INT64],
                    morsels,
                    0,
                ),
                expected,
            )

    def test_200k_unique_categories_use_bounded_append_only_state(self):
        scalar_types = [ScalarType.INT32, ScalarType.INT64]
        state = self.create_state(scalar_types)
        unique_per_morsel = 25_000
        morsel_count = 8
        started = time.monotonic()
        try:
            for morsel in range(morsel_count):
                start = morsel * unique_per_morsel
                values32 = list(range(start, start + unique_per_morsel)) + [0]
                values64 = [value * 1_000_003 - 17 for value in values32]
                batch = self.create_batch(len(values32))
                try:
                    slots = [
                        self.add_column(batch, ScalarType.INT32, values32),
                        self.add_column(batch, ScalarType.INT64, values64),
                    ]
                    self.encode(state, batch, slots)
                    self.assertEqual(
                        self.library.tqex_composite_group_key_active_group_count(state),
                        (morsel + 1) * unique_per_morsel,
                    )
                finally:
                    self.library.tqex_batch_destroy(batch)

            self.assertEqual(self.export_component(state, 0, 0, 3), [0, 1, 2])
            self.assertEqual(
                self.export_component(state, 0, 199_997, 3),
                [199_997, 199_998, 199_999],
            )
            self.assertLess(time.monotonic() - started, 30.0)
        finally:
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_100k_unique_mixed_categories_grow_string_arenas_geometrically(self):
        scalar_types = [ScalarType.STRING, ScalarType.INT64]
        state = self.create_state(scalar_types)
        unique_per_morsel = 12_500
        morsel_count = 8
        started = time.monotonic()
        try:
            for morsel in range(morsel_count):
                start = morsel * unique_per_morsel
                values = [
                    f"key-{value:08d}".encode("ascii")
                    for value in range(start, start + unique_per_morsel)
                ] + [b"key-00000000"]
                numbers = list(range(start, start + unique_per_morsel)) + [0]
                batch = self.create_batch(len(values))
                try:
                    slots = [
                        self.add_string_column(batch, values),
                        self.add_column(batch, ScalarType.INT64, numbers),
                    ]
                    self.encode(state, batch, slots)
                    self.assertEqual(
                        self.library.tqex_composite_group_key_active_group_count(state),
                        (morsel + 1) * unique_per_morsel,
                    )
                finally:
                    self.library.tqex_batch_destroy(batch)

            self.assertEqual(
                self.export_string_component(state, 0, 0, 3),
                [b"key-00000000", b"key-00000001", b"key-00000002"],
            )
            self.assertEqual(
                self.export_string_component(state, 0, 99_997, 3),
                [b"key-00099997", b"key-00099998", b"key-00099999"],
            )
            self.assertEqual(
                self.export_component(state, 1, 49_999, 3),
                [49_999, 50_000, 50_001],
            )
            self.assertLess(time.monotonic() - started, 30.0)
        finally:
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_encoded_validity_survives_selection_reset(self):
        scalar_types = [ScalarType.INT32, ScalarType.INT64]
        state = self.create_state(scalar_types)
        batch = self.create_batch(4)
        try:
            slots = [
                self.add_column(batch, ScalarType.INT32, [1, 2, 1, 3], [1, 1, 1, 1]),
                self.add_column(batch, ScalarType.INT64, [10, 20, 10, 30], [1, 1, 1, 1]),
            ]
            selector_slot = self.add_column(batch, ScalarType.INT32, [1, 1, 0, 1])
            self.apply_selection(batch, selector_slot)
            encoded_slot = self.encode(state, batch, slots)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_batch_reset_selection(batch, error, len(error)),
                0,
                self._error(error),
            )
            self.assertEqual(self.count_groups([(batch, encoded_slot)], 3, -1), [1, 1, 1])
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_bounded_q3_shape_enforces_group_cap_before_mutation_and_retries(self):
        scalar_types = [ScalarType.INT64, ScalarType.INT64, ScalarType.INT32]
        max_groups = 262_144
        state = self.create_bounded_state(
            scalar_types,
            max_groups=max_groups,
            max_string_bytes=0,
            max_live_payload_bytes=6 * 1024 * 1024 * 1024,
        )
        first = self.create_batch(max_groups)
        overflow = self.create_batch(2)
        retry = self.create_batch(2)
        try:
            first_slots = [
                self.add_column(first, ScalarType.INT64, range(max_groups)),
                self.add_column(
                    first,
                    ScalarType.INT64,
                    [value * 1_000_003 for value in range(max_groups)],
                ),
                self.add_column(
                    first,
                    ScalarType.INT32,
                    [value % 17 for value in range(max_groups)],
                ),
            ]
            self.encode(state, first, first_slots)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state),
                max_groups,
            )

            overflow_slots = [
                self.add_column(overflow, ScalarType.INT64, [0, max_groups]),
                self.add_column(
                    overflow,
                    ScalarType.INT64,
                    [0, max_groups * 1_000_003],
                ),
                self.add_column(overflow, ScalarType.INT32, [0, max_groups % 17]),
            ]
            self.encode_failure(state, overflow, overflow_slots, "max_groups")
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state),
                max_groups,
            )

            retry_slots = [
                self.add_column(retry, ScalarType.INT64, [3, 7]),
                self.add_column(
                    retry,
                    ScalarType.INT64,
                    [3 * 1_000_003, 7 * 1_000_003],
                ),
                self.add_column(retry, ScalarType.INT32, [3 % 17, 7 % 17]),
            ]
            self.encode(state, retry, retry_slots)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state),
                max_groups,
            )
        finally:
            self.library.tqex_batch_destroy(retry)
            self.library.tqex_batch_destroy(overflow)
            self.library.tqex_batch_destroy(first)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_bounded_q10_shape_preserves_mixed_varchar_and_dense_ids(self):
        scalar_types = [
            ScalarType.INT64,
            ScalarType.STRING,
            ScalarType.STRING,
            ScalarType.INT32,
            ScalarType.STRING,
            ScalarType.INT64,
            ScalarType.STRING,
        ]
        prefix = b"same-prefix-" * 3
        morsels = [
            (
                [
                    [1, 2, 3, 4],
                    [b"", "雪", b"a\x00b", prefix + b"A"],
                    [b"x", b"x", b"", prefix + b"B"],
                    [7, 8, 9, 10],
                    [b"m", b"n", b"o", b"p"],
                    [100, 200, 300, 400],
                    [b"tail", b"tail", b"\xff", b"tail"],
                ],
                [
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 0, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                ],
                [1, 1, 1, 1],
            ),
            (
                [
                    [2, 5, 1],
                    ["雪", prefix + b"C", b""],
                    [b"x", b"z", b"x"],
                    [8, 11, 7],
                    [b"n", b"q", b"m"],
                    [200, 500, 100],
                    [b"tail", b"new", b"tail"],
                ],
                [
                    [1, 1, 1],
                    [1, 1, 1],
                    [1, 1, 1],
                    [1, 1, 1],
                    [1, 1, 1],
                    [1, 1, 1],
                    [1, 1, 1],
                ],
                [1, 1, 1],
            ),
        ]
        expected = self.expected(scalar_types, morsels)
        state = self.create_bounded_state(
            scalar_types,
            max_groups=2048,
            max_string_bytes=1024 * 1024,
            max_live_payload_bytes=128 * 1024 * 1024,
        )
        batches = []
        try:
            for columns, validities, selector in morsels:
                batch = self.create_batch(len(selector))
                slots = [
                    self.add_column(
                        batch, scalar_types[index], columns[index], validities[index]
                    )
                    for index in range(len(scalar_types))
                ]
                selector_slot = self.add_column(batch, ScalarType.INT32, selector)
                self.apply_selection(batch, selector_slot)
                batches.append((batch, self.encode(state, batch, slots)))
            group_count = self.library.tqex_composite_group_key_active_group_count(state)
            dense_components = [
                self.export_string_component(state, component)
                if scalar_types[component] == ScalarType.STRING
                else self.export_component(state, component)
                for component in range(len(scalar_types))
            ]
            dense_keys = [
                tuple(
                    dense_components[component][group]
                    for component in range(len(scalar_types))
                )
                for group in range(group_count)
            ]
            self.assertEqual((dense_keys, self.count_groups(batches, group_count, -1)), expected)
            string_components = [
                index
                for index, scalar_type in enumerate(scalar_types)
                if scalar_type == ScalarType.STRING
            ]
            expected_string_bytes = sum(
                len(key[component])
                for key in expected[0]
                for component in string_components
                if key[component] is not None
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_current_string_bytes(state),
                expected_string_bytes,
            )
        finally:
            for batch, _ in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_bounded_string_and_live_caps_accept_equality_reject_minus_one_and_retry(self):
        scalar_types = [ScalarType.STRING, ScalarType.INT64]
        values = [b"", b"a\x00b", "雪".encode("utf-8"), b"common-prefix-0123456789-A"]
        validity = [1, 1, 1, 1]

        def measure():
            state = self.create_state(scalar_types)
            batch = self.create_batch(len(values))
            try:
                slots = [
                    self.add_string_column(batch, values, validity),
                    self.add_column(batch, ScalarType.INT64, [1, 2, 3, 4]),
                ]
                self.encode(state, batch, slots)
                return (
                    self.library.tqex_composite_group_key_current_string_bytes(state),
                    self.library.tqex_composite_group_key_peak_live_payload_bytes(state),
                )
            finally:
                self.library.tqex_batch_destroy(batch)
                self.library.tqex_composite_group_key_state_destroy(state)

        string_bytes, peak_bytes = measure()
        self.assertEqual(string_bytes, sum(map(len, values)))
        self.assertGreater(peak_bytes, string_bytes)

        exact_state = self.create_bounded_state(
            scalar_types, len(values), string_bytes, peak_bytes
        )
        exact_batch = self.create_batch(len(values))
        try:
            exact_slots = [
                self.add_string_column(exact_batch, values, validity),
                self.add_column(exact_batch, ScalarType.INT64, [1, 2, 3, 4]),
            ]
            self.encode(exact_state, exact_batch, exact_slots)
            self.assertEqual(
                self.library.tqex_composite_group_key_peak_live_payload_bytes(exact_state),
                peak_bytes,
            )
        finally:
            self.library.tqex_batch_destroy(exact_batch)
            self.library.tqex_composite_group_key_state_destroy(exact_state)

        string_state = self.create_bounded_state(
            scalar_types, len(values), string_bytes - 1, peak_bytes * 2
        )
        string_batch = self.create_batch(len(values))
        string_retry = self.create_batch(1)
        try:
            slots = [
                self.add_string_column(string_batch, values, validity),
                self.add_column(string_batch, ScalarType.INT64, [1, 2, 3, 4]),
            ]
            self.encode_failure(string_state, string_batch, slots, "max_string_bytes")
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(string_state), 0
            )
            retry_slots = [
                self.add_string_column(string_retry, [b"ok"]),
                self.add_column(string_retry, ScalarType.INT64, [9]),
            ]
            self.encode(string_state, string_retry, retry_slots)
        finally:
            self.library.tqex_batch_destroy(string_retry)
            self.library.tqex_batch_destroy(string_batch)
            self.library.tqex_composite_group_key_state_destroy(string_state)

        live_state = self.create_bounded_state(
            scalar_types, len(values), string_bytes, peak_bytes - 1
        )
        live_batch = self.create_batch(len(values))
        live_retry = self.create_batch(1)
        try:
            slots = [
                self.add_string_column(live_batch, values, validity),
                self.add_column(live_batch, ScalarType.INT64, [1, 2, 3, 4]),
            ]
            self.encode_failure(live_state, live_batch, slots, "max_live_payload_bytes")
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(live_state), 0
            )
            retry_slots = [
                self.add_string_column(live_retry, [b"x"]),
                self.add_column(live_retry, ScalarType.INT64, [1]),
            ]
            self.encode(live_state, live_retry, retry_slots)
        finally:
            self.library.tqex_batch_destroy(live_retry)
            self.library.tqex_batch_destroy(live_batch)
            self.library.tqex_composite_group_key_state_destroy(live_state)

    def test_bounded_empty_state_metrics_and_zero_row_encode(self):
        state = self.create_bounded_state(
            [ScalarType.STRING],
            max_groups=0,
            max_string_bytes=0,
            max_live_payload_bytes=1024 * 1024,
        )
        batch = self.create_batch(0)
        try:
            slot = self.add_string_column(batch, [])
            self.encode(state, batch, [slot])
            self.assertEqual(self.library.tqex_composite_group_key_active_group_count(state), 0)
            self.assertEqual(self.library.tqex_composite_group_key_current_string_bytes(state), 0)
            current = self.library.tqex_composite_group_key_current_live_payload_bytes(state)
            peak = self.library.tqex_composite_group_key_peak_live_payload_bytes(state)
            self.assertGreater(current, 0)
            self.assertEqual(peak, current)
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_bounded_forced_collision_keeps_exact_raw_string_identity(self):
        row_count = 128
        prefix = b"collision-prefix-" + b"x" * 32
        strings = [
            prefix + value.to_bytes(2, "little") + b"\x00\xff"
            for value in range(row_count)
        ]
        numbers = [value * 97 - 11 for value in range(row_count)]
        valid = [1] * row_count
        selected = [1] * row_count
        morsels = [
            ([strings, numbers], [valid, valid], selected),
            (
                [list(reversed(strings)), list(reversed(numbers))],
                [valid, valid],
                selected,
            ),
        ]
        variable = "TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"
        previous = os.environ.get(variable)
        os.environ[variable] = "0"
        try:
            expected = self.expected(
                [ScalarType.STRING, ScalarType.INT64], morsels
            )
            self.assertEqual(
                self.run_case(
                    [ScalarType.STRING, ScalarType.INT64],
                    morsels,
                    bounds=(row_count, sum(map(len, strings)), 128 * 1024 * 1024),
                ),
                expected,
            )
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous

    def test_bounded_null_string_payload_does_not_consume_authoritative_bytes(self):
        state = self.create_bounded_state(
            [ScalarType.STRING],
            max_groups=1,
            max_string_bytes=0,
            max_live_payload_bytes=4 * 1024 * 1024,
        )
        batch = self.create_batch(1)
        try:
            slot = self.add_string_column(
                batch, [b"ignored-invalid-payload" * 256], [0]
            )
            self.encode(state, batch, [slot])
            self.assertEqual(
                self.library.tqex_composite_group_key_current_string_bytes(state), 0
            )
            self.assertEqual(self.export_string_component(state, 0), [None])
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_bounded_seven_key_262k_row_morsel_is_admitted_under_six_gib(self):
        row_count = 262_144
        distinct = 2048
        scalar_types = [
            ScalarType.INT64,
            ScalarType.STRING,
            ScalarType.STRING,
            ScalarType.INT32,
            ScalarType.STRING,
            ScalarType.INT64,
            ScalarType.STRING,
        ]
        ids = [row % distinct for row in range(row_count)]
        state = self.create_bounded_state(
            scalar_types,
            max_groups=262_144,
            max_string_bytes=64 * 1024 * 1024,
            max_live_payload_bytes=6 * 1024 * 1024 * 1024,
        )
        batch = self.create_batch(row_count)
        try:
            slots = [
                self.add_column(batch, ScalarType.INT64, ids),
                self.add_string_column(
                    batch, [f"name-{value % 97}".encode() for value in ids]
                ),
                self.add_string_column(
                    batch, [b"a\x00b" if value % 2 else b"" for value in ids]
                ),
                self.add_column(batch, ScalarType.INT32, [value % 31 for value in ids]),
                self.add_string_column(
                    batch, [(b"common-prefix-" + bytes([value % 251])) for value in ids]
                ),
                self.add_column(
                    batch, ScalarType.INT64, [value * 1_000_003 for value in ids]
                ),
                self.add_string_column(
                    batch, ["雪".encode() if value % 3 else b"tail" for value in ids]
                ),
            ]
            self.encode(state, batch, slots)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state),
                distinct,
            )
            self.assertLess(
                self.library.tqex_composite_group_key_peak_live_payload_bytes(state),
                6 * 1024 * 1024 * 1024,
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_reached_group_cap_accepts_large_existing_batch_and_rejects_new_early(self):
        state = self.create_bounded_state(
            [ScalarType.STRING, ScalarType.INT64],
            max_groups=1,
            max_string_bytes=4,
            max_live_payload_bytes=128 * 1024 * 1024,
        )
        seed = self.create_batch(1)
        duplicates = self.create_batch(65_536)
        new_value = self.create_batch(65_536)
        try:
            seed_slots = [
                self.add_string_column(seed, [b"same"]),
                self.add_column(seed, ScalarType.INT64, [7]),
            ]
            self.encode(state, seed, seed_slots)

            duplicate_slots = [
                self.add_string_column(duplicates, [b"same"] * 65_536),
                self.add_column(duplicates, ScalarType.INT64, [7] * 65_536),
            ]
            self.encode(state, duplicates, duplicate_slots)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 1
            )

            strings = [b"new"] + [b"same"] * 65_535
            numbers = [8] + [7] * 65_535
            new_slots = [
                self.add_string_column(new_value, strings),
                self.add_column(new_value, ScalarType.INT64, numbers),
            ]
            started = time.monotonic()
            self.encode_failure(state, new_value, new_slots, "max_groups")
            self.assertLess(time.monotonic() - started, 2.0)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 1
            )
        finally:
            self.library.tqex_batch_destroy(new_value)
            self.library.tqex_batch_destroy(duplicates)
            self.library.tqex_batch_destroy(seed)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_reached_string_cap_accepts_duplicates_and_rejects_new_payload(self):
        state = self.create_bounded_state(
            [ScalarType.STRING, ScalarType.INT64],
            max_groups=2,
            max_string_bytes=4,
            max_live_payload_bytes=128 * 1024 * 1024,
        )
        seed = self.create_batch(1)
        duplicates = self.create_batch(32_768)
        new_value = self.create_batch(32_768)
        try:
            seed_slots = [
                self.add_string_column(seed, [b"same"]),
                self.add_column(seed, ScalarType.INT64, [7]),
            ]
            self.encode(state, seed, seed_slots)
            duplicate_slots = [
                self.add_string_column(duplicates, [b"same"] * 32_768),
                self.add_column(duplicates, ScalarType.INT64, [7] * 32_768),
            ]
            self.encode(state, duplicates, duplicate_slots)

            new_slots = [
                self.add_string_column(
                    new_value, [b"new"] + [b"same"] * 32_767
                ),
                self.add_column(new_value, ScalarType.INT64, [7] * 32_768),
            ]
            self.encode_failure(
                state, new_value, new_slots, "max_string_bytes"
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 1
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_current_string_bytes(state), 4
            )
        finally:
            self.library.tqex_batch_destroy(new_value)
            self.library.tqex_batch_destroy(duplicates)
            self.library.tqex_batch_destroy(seed)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_zero_group_cap_rejects_large_new_batch_after_one_probe_chunk(self):
        state = self.create_bounded_state(
            [ScalarType.INT64],
            max_groups=0,
            max_string_bytes=0,
            max_live_payload_bytes=64 * 1024 * 1024,
        )
        batch = self.create_batch(65_536)
        try:
            slot = self.add_column(batch, ScalarType.INT64, range(65_536))
            started = time.monotonic()
            self.encode_failure(state, batch, [slot], "max_groups")
            self.assertLess(time.monotonic() - started, 2.0)
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), 0
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_fault_after_arena_append_poisons_getters_and_both_exports(self):
        state = self.create_bounded_state(
            [ScalarType.STRING, ScalarType.INT64],
            max_groups=8,
            max_string_bytes=1024,
            max_live_payload_bytes=8 * 1024 * 1024,
        )
        batch = self.create_batch(1)
        slots = [
            self.add_string_column(batch, [b"fault"]),
            self.add_column(batch, ScalarType.INT64, [11]),
        ]
        variable = "TQEX_TEST_COMPOSITE_FAULT_AFTER_ARENA_APPEND"
        previous = os.environ.get(variable)
        os.environ[variable] = "1"
        try:
            self.encode_failure(state, batch, slots, "injected composite fault")
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous

        try:
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), -1
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_current_string_bytes(state), -1
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_current_live_payload_bytes(state), -1
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_peak_live_payload_bytes(state), -1
            )
            self.encode_failure(state, batch, slots, "poisoned")

            values = (ctypes.c_int64 * 1)()
            validity = (ctypes.c_uint8 * 1)()
            written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_export_dense_component(
                state,
                1,
                0,
                values,
                validity,
                1,
                ctypes.byref(written),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("poisoned", self._error(error))

            offsets = (ctypes.c_int64 * 2)()
            raw = (ctypes.c_uint8 * 16)()
            offsets_written = ctypes.c_int64(-1)
            bytes_written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_export_dense_string_component(
                state,
                0,
                0,
                offsets,
                2,
                raw,
                16,
                validity,
                1,
                ctypes.byref(offsets_written),
                ctypes.byref(bytes_written),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("poisoned", self._error(error))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_later_chunk_budget_failure_poisons_partial_publication(self):
        state = self.create_bounded_state(
            [ScalarType.INT64],
            max_groups=66000,
            max_string_bytes=0,
            max_live_payload_bytes=128 * 1024 * 1024,
        )
        batch = self.create_batch(70000)
        slot = self.add_column(batch, ScalarType.INT64, range(70000))
        try:
            self.encode_failure(state, batch, [slot], "max_groups")
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state), -1
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_current_string_bytes(state), -1
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_current_live_payload_bytes(state), -1
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_peak_live_payload_bytes(state), -1
            )
            self.encode_failure(state, batch, [slot], "poisoned")

            values = (ctypes.c_int64 * 1)()
            validity = (ctypes.c_uint8 * 1)()
            written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_export_dense_component(
                state,
                0,
                0,
                values,
                validity,
                1,
                ctypes.byref(written),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("poisoned", self._error(error))

            offsets = (ctypes.c_int64 * 2)()
            raw = (ctypes.c_uint8 * 1)()
            offsets_written = ctypes.c_int64(-1)
            bytes_written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_composite_group_key_state_export_dense_string_component(
                state,
                0,
                0,
                offsets,
                2,
                raw,
                1,
                validity,
                1,
                ctypes.byref(offsets_written),
                ctypes.byref(bytes_written),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("poisoned", self._error(error))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_exact_collision_fallback_peak_is_recorded_for_existing_only_call(self):
        row_count = 768
        prefix = b"long-collision-key-" + b"x" * 1980
        strings = [
            prefix + value.to_bytes(4, "little") + b"\x00\xff"
            for value in range(row_count)
        ]
        raw_string_bytes = sum(map(len, strings))
        numbers = [value * 101 - 13 for value in range(row_count)]
        variable = "TQEX_TEST_COMPOSITE_FINGERPRINT_BITS"
        previous = os.environ.get(variable)
        os.environ[variable] = "0"
        state = self.create_bounded_state(
            [ScalarType.STRING, ScalarType.INT64],
            max_groups=4096,
            max_string_bytes=raw_string_bytes,
            max_live_payload_bytes=128 * 1024 * 1024,
        )
        first = self.create_batch(row_count)
        second = self.create_batch(row_count)
        try:
            first_slots = [
                self.add_string_column(first, strings),
                self.add_column(first, ScalarType.INT64, numbers),
            ]
            self.encode(state, first, first_slots)
            peak_before = self.library.tqex_composite_group_key_peak_live_payload_bytes(
                state
            )
            current_before = (
                self.library.tqex_composite_group_key_current_live_payload_bytes(state)
            )

            second_slots = [
                self.add_string_column(second, list(reversed(strings))),
                self.add_column(second, ScalarType.INT64, list(reversed(numbers))),
            ]
            self.encode(state, second, second_slots)
            peak_after = self.library.tqex_composite_group_key_peak_live_payload_bytes(
                state
            )
            fallback_rows = row_count * 2
            candidate_rows = row_count + fallback_rows
            fallback_requested = (
                current_before
                + row_count * 17
                + fallback_rows * (2 * 26 + 320 + 224)
                + (raw_string_bytes * 2) * 4
                + candidate_rows * 32
            )
            # The tensorized full-byte fingerprint workspace can already be
            # the high-water mark from the first call. The exact fallback is
            # still preflighted, while peak accounting remains monotonic max.
            self.assertGreaterEqual(peak_after, peak_before)
            self.assertGreaterEqual(peak_after, fallback_requested)
            self.assertGreaterEqual(
                peak_after,
                self.library.tqex_composite_group_key_current_live_payload_bytes(state),
            )
            self.assertEqual(
                self.library.tqex_composite_group_key_active_group_count(state),
                row_count,
            )
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
            self.library.tqex_batch_destroy(second)
            self.library.tqex_batch_destroy(first)
            self.library.tqex_composite_group_key_state_destroy(state)

    def test_source_contract_has_no_hash_packing_or_host_key_transfer(self):
        source = (
            PROJECT_ROOT / "native" / "src" / "tqex_composite_group_key_c_api.cpp"
        ).read_text(encoding="utf-8")
        export_boundary = source.index(
            'extern "C" int32_t tqex_composite_group_key_state_export_dense_component'
        )
        encode_source = source[:export_boundary]
        candidate_start = encode_source.find(
            "CandidatePairStats AnalyzeCandidatePairs"
        )
        candidate_end = encode_source.find(
            "void ResolveBoundedCandidatePairs", candidate_start
        )
        candidate_analysis = (
            encode_source[candidate_start:candidate_end]
            if candidate_start >= 0 and candidate_end >= 0
            else ""
        )
        packed_start = encode_source.find("at::Tensor PackExactMixedTuple")
        packed_end = encode_source.find(
            "// Fingerprints are indexing metadata", packed_start
        )
        packed_preflight = (
            encode_source[packed_start:packed_end]
            if packed_start >= 0 and packed_end >= 0
            else ""
        )
        device_only_encode_source = (
            encode_source.replace(candidate_analysis, "")
            .replace(packed_preflight, "")
        )
        for forbidden in (
            "unordered_map",
            "std::map",
            "hash<",
            "mixed_radix",
            "PersistentLexCategories",
            "ConcatenateTuples",
            "lex_dense_ids",
            ".to(at::kCPU)",
            "data_ptr<",
        ):
            self.assertNotIn(forbidden, device_only_encode_source)
        self.assertNotIn("at::cat({state->dense_values", encode_source)
        self.assertNotIn("at::cat({state->dense_validity", encode_source)
        self.assertIn("at::argsort", encode_source)
        self.assertIn("at::searchsorted", encode_source)
        self.assertIn("scatter_reduce_", encode_source)
        self.assertIn("ExactCandidateMatches", encode_source)
        self.assertIn("SecondaryBoundWithinPrimaryRange", encode_source)
        self.assertIn("kMaxCandidatePairs", encode_source)
        self.assertIn("kMaxAverageCandidatePairs", encode_source)
        self.assertIn("ExactLookupRunFallback", encode_source)
        self.assertIn("AnalyzeCandidatePairs", encode_source)
        self.assertIn("ResolveBoundedCandidatePairs", encode_source)
        lookup_start = encode_source.index("at::Tensor LookupExistingDenseIds")
        lookup_end = encode_source.index("int64_t GeometricCapacity", lookup_start)
        lookup_source = encode_source[lookup_start:lookup_end]
        self.assertIn("auto query_ids = at::arange", lookup_source)
        self.assertIn("auto counts = at::where", lookup_source)
        self.assertIn("active, pair_upper - pair_lower", lookup_source)
        self.assertNotIn(
            "SelectRows(matched_dense_ids.lt(0))", lookup_source
        )
        self.assertTrue(candidate_analysis)
        self.assertIn("at::stack", candidate_analysis)
        self.assertEqual(candidate_analysis.count(".to(at::kCPU)"), 1)
        self.assertNotIn("data_ptr<", candidate_analysis)
        self.assertTrue(packed_preflight)
        self.assertEqual(packed_preflight.count(".to(at::kCPU)"), 1)
        self.assertIn("outside_range.any()", packed_preflight)
        self.assertIn("unexpected_null.any()", packed_preflight)
        self.assertIn("range.multiplier", packed_preflight)
        self.assertNotIn("data_ptr<", packed_preflight)
        self.assertNotIn("at::zeros_like(*matched_dense_ids)", encode_source)
        self.assertIn("InsertLookupRun", encode_source)
        self.assertIn("lookup_levels", encode_source)
        self.assertIn("EnsureDenseCapacity", encode_source)
        self.assertIn("EnsureDenseStringCapacity", encode_source)
        self.assertIn(
            "composite string offset count exceeds signed 64-bit range",
            encode_source,
        )
        self.assertIn("GeometricCapacity", encode_source)
        self.assertIn("kStringRadix = 257", encode_source)
        self.assertIn("kStringRadixBytes = 7", encode_source)
        self.assertIn("ExactLexEncode", encode_source)
        self.assertIn("duplicate_checked", encode_source)
        self.assertIn("ExactStringCandidateMatches", encode_source)
        self.assertIn("FingerprintFirstExactMixedTupleEncode", encode_source)
        self.assertIn("ExactLocalTupleMatches", encode_source)
        self.assertIn("BindCompositeDictionaryDomains", encode_source)
        self.assertIn("UsesDictionaryCodes", encode_source)
        self.assertIn("kMaxCompositeDictionaryCardinality", encode_source)
        self.assertIn("authoritative composite dictionary domain mismatch", encode_source)
        self.assertIn("AppendDenseStringComponent", encode_source)
        local_string_match = encode_source[
            encode_source.index("at::Tensor ExactLocalStringMatches") :
            encode_source.index("at::Tensor ExactLocalTupleMatches")
        ]
        self.assertIn("at::repeat_interleave", local_string_match)
        self.assertIn("scatter_add_", local_string_match)
        self.assertNotIn("BuildRadixWords", local_string_match)
        self.assertNotIn(".item<", local_string_match)
        self.assertNotIn("for (", local_string_match)
        string_fingerprint = encode_source[
            encode_source.index("TupleFingerprints BuildStringFingerprints") :
            encode_source.index("at::Tensor PackExactMixedTuple")
        ]
        self.assertIn("at::bucketize", string_fingerprint)
        self.assertIn("scatter_add_", string_fingerprint)
        self.assertNotIn("BuildRadixWordsAtOffsets", string_fingerprint)
        self.assertNotIn("for (", string_fingerprint)
        encode_chunk = encode_source[
            encode_source.index("void EncodeResidentTupleChunk") :
            encode_source.index("at::Tensor EncodeResidentTuple")
        ]
        self.assertIn("FingerprintFirstExactMixedTupleEncode", encode_chunk)
        self.assertNotIn(
            "auto local_encoded = ExactMixedTupleEncode", encode_chunk
        )
        self.assertNotIn(
            "BuildTupleFingerprints(state, local_categories)", encode_chunk
        )
        self.assertIn("dense_strings", encode_source)
        self.assertIn("dense_capacity", encode_source)
        self.assertIn("dense_values.push_back(at::Tensor())", encode_source)
        self.assertIn("GatherStrings", encode_source)
        self.assertIn("TQEX_TEST_COMPOSITE_FINGERPRINT_BITS", encode_source)
        self.assertIn("batch->selection.clone()", encode_source)
        self.assertIn(
            "kBoundedEncodeChunkRows = 64LL * 1024LL", encode_source
        )
        self.assertIn("kBoundedChunkStringBytes = 8LL << 20", encode_source)
        plan_chunk = encode_source[
            encode_source.index("CompositeEncodeChunkPlan PlanEncodeChunk") :
            encode_source.index("void EncodeResidentTupleChunk")
        ]
        self.assertNotIn("remaining_groups", plan_chunk)
        self.assertIn("EnforceLogicalBudgetsBeforeMutation", encode_source)
        header = (
            PROJECT_ROOT
            / "native"
            / "include"
            / "tqex_composite_group_key_c_api.h"
        ).read_text(encoding="utf-8")
        self.assertIn("TQEX_COMPOSITE_GROUP_KEY_C_API_VERSION 8u", header)
        self.assertIn(
            "tqex_composite_group_key_state_create_packed_numeric", header
        )
        self.assertIn(
            "tqex_composite_group_key_state_create_packed_mixed", header
        )
        self.assertIn("tqex_composite_group_key_state_create_bounded", header)
        self.assertIn("tqex_composite_group_key_state_lookup_batch", header)
        self.assertIn(
            "tqex_composite_group_key_state_export_selected_dense_component",
            header,
        )
        self.assertIn(
            "tqex_composite_group_key_state_export_selected_dense_string_component",
            header,
        )
        self.assertIn(
            "tqex_composite_group_key_state_export_selected_dense_dictionary_codes",
            header,
        )
        self.assertIn("tqex_composite_group_key_current_live_payload_bytes", header)
        self.assertIn("TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING = 6", header)

        selected_export = source[
            source.index(
                'extern "C" int32_t\n'
                "tqex_composite_group_key_state_export_selected_dense_component"
            ) : source.index(
                'extern "C" void tqex_composite_group_key_state_destroy'
            )
        ]
        self.assertIn("index_select", selected_export)
        self.assertIn("at::bucketize", selected_export)
        self.assertNotIn("for (", selected_export)
        self.assertNotIn("while (", selected_export)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_numeric_lookup_matches_cpu(self):
        self.assertEqual(
            self.run_numeric_lookup_case(0),
            self.run_numeric_lookup_case(-1),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_exact_int32_pair_null_patterns_and_extrema_match_cpu(self):
        types = [ScalarType.INT32, ScalarType.INT32]
        minimum, maximum = -(2**31), 2**31 - 1
        first = (
            [[0, 0, 0, 0, minimum, maximum, minimum, maximum],
             [0, 0, 0, 0, maximum, minimum, minimum, maximum]],
            [[0, 0, 1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 1, 1, 1, 1]],
            [1] * 8,
        )
        second = (
            [values[::-1] for values in first[0]],
            [validity[::-1] for validity in first[1]],
            [1, 1, 1, 0, 1, 1, 1, 1],
        )
        expected = self.run_case(types, [first, second, first], -1)
        self.assertEqual(self.run_case(types, [first, second, first], 0), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_mixed_width_pair_run_lookup_matches_cpu(self):
        wide = [0, 0, 0, 0, -(1 << 63), (1 << 63) - 1] + [37] * 128
        narrow = [0, 0, 0, 0, -(1 << 31), (1 << 31) - 1] + list(range(-64, 64))
        vw, vn = [0, 0, 1, 1] + [1] * 130, [0, 1, 0, 1] + [1] * 130
        for reverse in (False, True):
            types = [ScalarType.INT32, ScalarType.INT64] if reverse else [ScalarType.INT64, ScalarType.INT32]
            keys, valid = ([narrow, wide], [vn, vw]) if reverse else ([wide, narrow], [vw, vn])
            parts = [([k[start:start+29] for k in keys], [v[start:start+29] for v in valid],
                      [1] * len(wide[start:start+29])) for start in range(0, len(wide), 29)]
            parts.append(([k[::-1] for k in keys], [v[::-1] for v in valid], [int(i % 11 != 0) for i in range(len(wide))]))
            self.assertEqual(self.run_case(types, parts, 0), self.run_case(types, parts, -1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_mixed_pair_tie_order_and_late_inversion(self):
        # Both batches repeat primary keys and complete pairs. Only the
        # second has a secondary inversion at the end of a primary run.
        primary = [2, 1, 2, 1, 2, 1]
        parts = [([primary, secondary], [[1] * 6, [1] * 6], [1] * 6)
                 for secondary in ([0, 2, 0, 3, 1, 4], [5, 2, 5, 3, -1, 4])]
        types = [ScalarType.INT64, ScalarType.INT32]
        self.assertEqual(self.run_case(types, parts, 0), self.run_case(types, parts, -1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_mixed_pair_sorted_merges_keep_discovery_order(self):
        rng = random.Random(71)
        parts = []
        for batch in range(9):
            rows = list(range(batch * 1800, (batch + 1) * 1800)) + list(range(0, batch * 1800, 11))
            rng.shuffle(rows)
            parts.append(([[r % 37 for r in rows], [r // 37 for r in rows]],
                          [[int(r % 101 != 0) for r in rows], [1] * len(rows)], [1] * len(rows)))
        types = [ScalarType.INT64, ScalarType.INT32]
        self.assertEqual(self.run_case(types, parts, 0), self.run_case(types, parts, -1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_four_component_parity_matches_cpu(self):
        scalar_types = [ScalarType.INT32, ScalarType.INT64, ScalarType.INT32, ScalarType.INT64]
        morsels = [
            (
                [[-(2**31), 1, 1, 2, 2], [-(2**63), 8, 8, 9, 9], [0, 3, 3, 4, 4], [5, 6, 6, 7, 7]],
                [[1, 1, 0, 1, 1], [1, 1, 1, 0, 1], [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]],
                [1, 1, 1, 1, 1],
            ),
            (
                [[1, 2, 4], [8, 9, 10], [3, 4, 5], [6, 7, 11]],
                [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 0]],
                [1, 1, 1],
            ),
        ]
        self.assertEqual(self.run_case(scalar_types, morsels, 0), self.run_case(scalar_types, morsels, -1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_bounded_mixed_varchar_parity_matches_cpu(self):
        scalar_types = [
            ScalarType.STRING,
            ScalarType.INT64,
            ScalarType.STRING,
            ScalarType.INT32,
        ]
        morsels = [
            (
                [
                    [b"", b"a\x00b", "雪".encode("utf-8"), b"prefix-123456789-A"],
                    [1, 2, 3, 4],
                    [b"z", b"y", b"\xff", b"prefix-123456789-B"],
                    [7, 8, 9, 10],
                ],
                [[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1]],
                [1, 1, 1, 1],
            ),
            (
                [
                    ["雪".encode("utf-8"), b"new"],
                    [3, 5],
                    [b"\xff", b"tail"],
                    [9, 11],
                ],
                [[1, 1], [1, 1], [1, 1], [1, 1]],
                [1, 1],
            ),
        ]
        bounds = (64, 1024 * 1024, 64 * 1024 * 1024)
        self.assertEqual(
            self.run_case(scalar_types, morsels, 0, bounds=bounds),
            self.run_case(scalar_types, morsels, -1, bounds=bounds),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_selected_component_exports_match_cpu(self):
        self.assertEqual(
            self.run_selected_export_case(0),
            self.run_selected_export_case(-1),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment")
    def test_cuda_authoritative_composite_matches_cpu(self):
        self.assertEqual(
            self.run_authoritative_composite_case(0),
            self.run_authoritative_composite_case(-1),
        )


if __name__ == "__main__":
    unittest.main()
