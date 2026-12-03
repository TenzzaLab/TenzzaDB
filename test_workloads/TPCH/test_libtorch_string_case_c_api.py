import ctypes
import os
import random
import sys
import unittest
from pathlib import Path

import duckdb
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_case_c_api.cpp"
HEADER = PROJECT_ROOT / "native" / "include" / "tqex_string_case_c_api.h"
LIBTORCH_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME
ERROR_CAPACITY = 256


class BatchScalarType:
    INT32 = 1
    INT64 = 2
    STRING = 6


class FilterClauseKind:
    COMPARE = 1


class FilterCompareKind:
    EQ = 1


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


class StringCaseState(ctypes.Structure):
    pass


class GroupKeyState(ctypes.Structure):
    pass


class FilterState(ctypes.Structure):
    pass


def _raw(value):
    return value if isinstance(value, bytes) else value.encode("utf-8")


def _case_oracle(search, search_valid, adv, adv_valid, referer, referer_valid):
    condition = bool(search_valid and adv_valid and search == 0 and adv == 0)
    if not condition:
        return b""
    return _raw(referer) if referer_valid else None


def _discovery_categories(values, selection):
    categories = []
    seen = set()
    for value, selected in zip(values, selection):
        if selected and value not in seen:
            seen.add(value)
            categories.append(value)
    return categories


class StringCaseCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_torch_threads = torch.get_num_threads()
        torch.set_num_threads(min(cls.previous_torch_threads, 8))
        cls.base_library_path = cls._resolve_base_library()
        cls.base = ctypes.CDLL(
            str(cls.base_library_path), mode=getattr(ctypes, "RTLD_GLOBAL", 0)
        )
        configured_case = os.environ.get("TQEX_STRING_CASE_LIBRARY")
        cls.case_library_path = (
            Path(configured_case).expanduser().resolve()
            if configured_case
            else cls.base_library_path
        )
        if not cls.case_library_path.is_file():
            raise unittest.SkipTest("string CASE shared library has not been built")
        cls.case = ctypes.CDLL(str(cls.case_library_path))
        if not hasattr(cls.case, "tqex_string_case_c_api_version"):
            raise unittest.SkipTest("built library does not contain string CASE ABI")
        cls._configure_case_api()
        cls._configure_base_api()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "previous_torch_threads"):
            torch.set_num_threads(cls.previous_torch_threads)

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
    def _configure_case_api(cls):
        lib = cls.case
        lib.tqex_string_case_c_api_version.restype = ctypes.c_uint32
        lib.tqex_string_case_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_backend_available.restype = ctypes.c_int32
        lib.tqex_string_case_state_create.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(StringCaseState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_state_create.restype = ctypes.c_int32
        lib.tqex_string_case_state_evaluate_batch.argtypes = [
            ctypes.POINTER(StringCaseState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_state_evaluate_batch.restype = ctypes.c_int32
        lib.tqex_string_case_state_destroy.argtypes = [
            ctypes.POINTER(StringCaseState)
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
        lib.tqex_batch_column_count.argtypes = [ctypes.c_void_p]
        lib.tqex_batch_column_count.restype = ctypes.c_int32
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

    def _add_numeric(self, batch, values, validity, scalar_type=BatchScalarType.INT32):
        c_type = ctypes.c_int32 if scalar_type == BatchScalarType.INT32 else ctypes.c_int64
        value_buffer = (c_type * len(values))(*values) if values else None
        validity_buffer = (
            (ctypes.c_uint8 * len(validity))(*validity) if validity else None
        )
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_add_column(
            batch,
            ctypes.cast(value_buffer, ctypes.c_void_p) if value_buffer else None,
            scalar_type,
            validity_buffer,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return slot.value

    def _add_string(self, batch, values, validity):
        payload = bytearray()
        offsets = [0]
        for value in values:
            payload.extend(_raw(value))
            offsets.append(len(payload))
        offsets_buffer = (ctypes.c_int64 * len(offsets))(*offsets)
        bytes_buffer = (
            (ctypes.c_uint8 * len(payload))(*payload) if payload else None
        )
        validity_buffer = (
            (ctypes.c_uint8 * len(validity))(*validity) if validity else None
        )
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
        return slot.value, len(payload)

    def _create_batch(
        self,
        search,
        search_validity,
        adv,
        adv_validity,
        referers,
        referer_validity,
        device_index,
    ):
        row_count = len(search)
        self.assertEqual(
            {row_count},
            {
                len(search_validity),
                len(adv),
                len(adv_validity),
                len(referers),
                len(referer_validity),
            },
        )
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))
        try:
            search_slot = self._add_numeric(batch, search, search_validity)
            adv_slot = self._add_numeric(batch, adv, adv_validity)
            referer_slot, byte_capacity = self._add_string(
                batch, referers, referer_validity
            )
            return batch, search_slot, adv_slot, referer_slot, byte_capacity
        except Exception:
            self.base.tqex_batch_destroy(batch)
            raise

    def _apply_selection(self, batch, selection, device_index):
        selector_slot = self._add_numeric(batch, selection, [1] * len(selection))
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
            slots = (ctypes.c_int32 * 1)(selector_slot)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.base.tqex_filter_state_evaluate_batch(
                state, batch, slots, 1, error, len(error)
            )
            self.assertEqual(status, 0, self._error(error))
        finally:
            self.base.tqex_filter_state_destroy(state)

    def _selection(self, batch, capacity):
        rows = (ctypes.c_int64 * max(capacity, 1))()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_batch_export_selection(
            batch, rows, capacity, ctypes.byref(written), error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))
        return list(rows[: written.value])

    def _create_state(self, device_index):
        state = ctypes.POINTER(StringCaseState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.case.tqex_string_case_state_create(
            device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))
        return state

    def _evaluate(self, state, batch, search_slot, adv_slot, referer_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.case.tqex_string_case_state_evaluate_batch(
            state,
            batch,
            search_slot,
            adv_slot,
            referer_slot,
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return output_slot.value

    def _output_categories(self, batch, output_slot, device_index, byte_capacity):
        state = ctypes.POINTER(GroupKeyState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.base.tqex_group_key_state_create(
            BatchScalarType.STRING,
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
            if group_count == 0:
                return []
            null_group = self.base.tqex_group_key_null_group_id(state)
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
                offsets,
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
        search,
        search_validity,
        adv,
        adv_validity,
        referers,
        referer_validity,
        selection=None,
        device_index=-1,
        reset_selection=False,
    ):
        selection = list(selection or [1] * len(search))
        batch, search_slot, adv_slot, referer_slot, byte_capacity = (
            self._create_batch(
                search,
                search_validity,
                adv,
                adv_validity,
                referers,
                referer_validity,
                device_index,
            )
        )
        try:
            if not all(selection):
                self._apply_selection(batch, selection, device_index)
            selection_before = self._selection(batch, len(search))
            state = self._create_state(device_index)
            try:
                output_slot = self._evaluate(
                    state, batch, search_slot, adv_slot, referer_slot
                )
            finally:
                self.case.tqex_string_case_state_destroy(state)
            selection_after = self._selection(batch, len(search))
            categories = self._output_categories(
                batch, output_slot, device_index, byte_capacity
            )
            reset_categories = None
            if reset_selection:
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.base.tqex_batch_reset_selection(
                    batch, error, len(error)
                )
                self.assertEqual(status, 0, self._error(error))
                reset_categories = self._output_categories(
                    batch, output_slot, device_index, byte_capacity
                )
            return {
                "categories": categories,
                "reset_categories": reset_categories,
                "selection_before": selection_before,
                "selection_after": selection_after,
                "output_slot": output_slot,
            }
        finally:
            self.base.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU is not available")
    def test_device_probe_checks_selected_gpu(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.case.tqex_string_case_backend_available
        self.assertEqual(available(0, error, len(error)), 1, self._error(error))
        self.assertEqual(available(torch.cuda.device_count(), error, len(error)), 0)
        self.assertTrue(self._error(error))

    def test_version_backend_and_abi_boundaries_are_strict(self):
        self.assertEqual(self.case.tqex_string_case_c_api_version(), 2)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.case.tqex_string_case_backend_available(-1, error, len(error)),
            1,
            self._error(error),
        )
        self.assertEqual(
            self.case.tqex_string_case_backend_available(-2, error, len(error)),
            0,
        )

        state = ctypes.POINTER(StringCaseState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.case.tqex_string_case_state_create(
            -2, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 1)
        self.assertFalse(bool(state))
        self.assertIn("device index", self._error(error))

        batch, search_slot, adv_slot, referer_slot, _ = self._create_batch(
            [0], [1], [0], [1], [b"value"], [1], -1
        )
        state = self._create_state(-1)
        try:
            int64_slot = self._add_numeric(
                batch, [0], [1], scalar_type=BatchScalarType.INT64
            )
            original_columns = self.base.tqex_batch_column_count(batch)
            for slots in (
                (referer_slot, adv_slot, referer_slot),
                (search_slot, referer_slot, referer_slot),
                (search_slot, adv_slot, 99),
            ):
                with self.subTest(slots=slots):
                    output_slot = ctypes.c_int32(77)
                    error = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.case.tqex_string_case_state_evaluate_batch(
                        state,
                        batch,
                        *slots,
                        ctypes.byref(output_slot),
                        error,
                        len(error),
                    )
                    self.assertEqual(status, 1)
                    self.assertEqual(output_slot.value, -1)
                    self.assertTrue(self._error(error))
                    self.assertEqual(
                        self.base.tqex_batch_column_count(batch), original_columns
                    )

            output_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.case.tqex_string_case_state_evaluate_batch(
                state,
                batch,
                int64_slot,
                adv_slot,
                referer_slot,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error(error))
            self.assertEqual(output_slot.value, original_columns)

            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.case.tqex_string_case_state_evaluate_batch(
                state,
                batch,
                search_slot,
                adv_slot,
                referer_slot,
                None,
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertIn("output slot", self._error(error))
        finally:
            self.case.tqex_string_case_state_destroy(state)
            self.base.tqex_batch_destroy(batch)

    def test_condition_nulls_referer_nulls_and_raw_bytes_are_exact(self):
        search = [0, 0, 7, 0, 0, 0, 0, 0, -1, 0]
        search_validity = [1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
        adv = [0, 4, 0, 0, 0, 0, 0, 0, 0, 0]
        adv_validity = [1, 1, 1, 1, 0, 1, 1, 1, 1, 1]
        referers = [
            b"",
            b"false-payload",
            b"also-false",
            b"null-condition-a",
            b"null-condition-b",
            b"ignored-null-payload",
            b"a\x00b",
            b"\xff\x00raw",
            "数据库🙂",
            "éclair",
        ]
        referer_validity = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1]
        expected_rows = [
            _case_oracle(*row)
            for row in zip(
                search,
                search_validity,
                adv,
                adv_validity,
                referers,
                referer_validity,
            )
        ]
        result = self._run_case(
            search,
            search_validity,
            adv,
            adv_validity,
            referers,
            referer_validity,
        )
        self.assertEqual(
            result["categories"],
            _discovery_categories(expected_rows, [1] * len(search)),
        )
        self.assertEqual(result["output_slot"], 3)

    def test_selection_is_unchanged_and_output_survives_reset(self):
        search = [0, 1, 0, 0, 0, 2, 0]
        search_validity = [1, 1, 1, 0, 1, 1, 1]
        adv = [0, 0, 0, 0, 1, 0, 0]
        adv_validity = [1, 1, 1, 1, 1, 1, 1]
        referers = [b"first", b"x", b"third", b"y", b"z", b"q", b"last"]
        referer_validity = [1, 1, 0, 1, 1, 1, 1]
        selection = [1, 0, 1, 0, 1, 0, 1]
        expected_rows = [
            _case_oracle(*row)
            for row in zip(
                search,
                search_validity,
                adv,
                adv_validity,
                referers,
                referer_validity,
            )
        ]
        result = self._run_case(
            search,
            search_validity,
            adv,
            adv_validity,
            referers,
            referer_validity,
            selection=selection,
            reset_selection=True,
        )
        selected_rows = [index for index, keep in enumerate(selection) if keep]
        self.assertEqual(result["selection_before"], selected_rows)
        self.assertEqual(result["selection_after"], selected_rows)
        self.assertEqual(
            result["categories"], _discovery_categories(expected_rows, selection)
        )
        self.assertEqual(
            result["reset_categories"],
            _discovery_categories(
                [value if keep else None for value, keep in zip(expected_rows, selection)],
                [1] * len(search),
            ),
        )

    def test_one_state_handles_multiple_morsels(self):
        morsels = [
            ([0, 1, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1], [b"a", b"b", b"c"], [1, 1, 1]),
            ([0, 0], [1, 1], [0, 3], [1, 1], [b"\x00", b"ignored"], [1, 1]),
            ([0, 0], [1, 0], [0, 0], [1, 1], ["长", b"ignored"], [0, 1]),
        ]
        state = self._create_state(-1)
        try:
            for morsel in morsels:
                batch, search_slot, adv_slot, referer_slot, byte_capacity = (
                    self._create_batch(*morsel, -1)
                )
                try:
                    output_slot = self._evaluate(
                        state, batch, search_slot, adv_slot, referer_slot
                    )
                    actual = self._output_categories(
                        batch, output_slot, -1, byte_capacity
                    )
                    expected_rows = [
                        _case_oracle(*row)
                        for row in zip(
                            morsel[0],
                            morsel[1],
                            morsel[2],
                            morsel[3],
                            morsel[4],
                            morsel[5],
                        )
                    ]
                    self.assertEqual(
                        actual,
                        _discovery_categories(
                            expected_rows, [1] * len(expected_rows)
                        ),
                    )
                finally:
                    self.base.tqex_batch_destroy(batch)
        finally:
            self.case.tqex_string_case_state_destroy(state)

    def test_random_rows_match_duckdb_case_oracle(self):
        rng = random.Random(0xCA5E40)
        rows = []
        for index in range(512):
            search = None if index % 17 == 0 else rng.choice([0, 0, 1, 7, -3])
            adv = None if index % 19 == 0 else rng.choice([0, 0, 2, 9, -1])
            referer = None if index % 23 == 0 else (
                f"ref-{index:04d}-{rng.randrange(1 << 30):08x}-é中🙂"
            )
            rows.append((index, search, adv, referer))

        connection = duckdb.connect(config={"threads": 1})
        try:
            connection.execute(
                "CREATE TABLE q40_input(i INTEGER, search_id INTEGER, "
                "adv_id INTEGER, referer VARCHAR)"
            )
            connection.executemany("INSERT INTO q40_input VALUES (?, ?, ?, ?)", rows)
            duckdb_rows = connection.execute(
                "SELECT CASE WHEN search_id = 0 AND adv_id = 0 "
                "THEN referer ELSE '' END FROM q40_input ORDER BY i"
            ).fetchall()
        finally:
            connection.close()

        search = [0 if row[1] is None else row[1] for row in rows]
        search_validity = [row[1] is not None for row in rows]
        adv = [0 if row[2] is None else row[2] for row in rows]
        adv_validity = [row[2] is not None for row in rows]
        referers = ["" if row[3] is None else row[3] for row in rows]
        referer_validity = [row[3] is not None for row in rows]
        expected_rows = [
            None if value[0] is None else value[0].encode("utf-8")
            for value in duckdb_rows
        ]
        result = self._run_case(
            search,
            search_validity,
            adv,
            adv_validity,
            referers,
            referer_validity,
        )
        self.assertEqual(
            result["categories"],
            _discovery_categories(expected_rows, [1] * len(expected_rows)),
        )

    def test_true_branch_compacts_eighteen_mib_in_bounded_chunks(self):
        huge = b"prefix-\x00\xff" + b"x" * (18 * 1024 * 1024)
        result = self._run_case(
            [0, 0, 1],
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            [huge, b"ignored-null", b"ignored-false"],
            [1, 0, 1],
        )
        self.assertEqual(result["categories"], [huge, None, b""])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_real_cuda_matches_cpu(self):
        rng = random.Random(4090)
        referers = [
            bytes(rng.randrange(256) for _ in range(rng.randrange(0, 97)))
            for _ in range(1024)
        ]
        search = [rng.choice([0, 0, 1, -1]) for _ in referers]
        adv = [rng.choice([0, 0, 2, -2]) for _ in referers]
        search_validity = [index % 29 != 0 for index in range(len(referers))]
        adv_validity = [index % 31 != 0 for index in range(len(referers))]
        referer_validity = [index % 37 != 0 for index in range(len(referers))]
        selection = [index % 7 != 3 for index in range(len(referers))]
        arguments = (
            search,
            search_validity,
            adv,
            adv_validity,
            referers,
            referer_validity,
        )
        cpu = self._run_case(
            *arguments,
            selection=selection,
            device_index=-1,
            reset_selection=True,
        )
        cuda = self._run_case(
            *arguments,
            selection=selection,
            device_index=0,
            reset_selection=True,
        )
        self.assertEqual(cuda, cpu)

        batch, search_slot, adv_slot, referer_slot, _ = self._create_batch(
            [0], [1], [0], [1], [b"resident"], [1], 0
        )
        cpu_state = self._create_state(-1)
        try:
            output_slot = ctypes.c_int32(77)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.case.tqex_string_case_state_evaluate_batch(
                cpu_state,
                batch,
                search_slot,
                adv_slot,
                referer_slot,
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 1)
            self.assertEqual(output_slot.value, -1)
            self.assertIn("devices differ", self._error(error))
        finally:
            self.case.tqex_string_case_state_destroy(cpu_state)
            self.base.tqex_batch_destroy(batch)

    def test_source_is_resident_chunked_aten_and_old_tqex_derived(self):
        source = SOURCE.read_text(encoding="utf-8")
        header = HEADER.read_text(encoding="utf-8")
        for forbidden in (
            "std::regex",
            "<regex>",
            ".to(at::kCPU)",
            ".cpu()",
            "data_ptr<",
            "repeat_interleave",
            "std::thread",
            "#pragma omp",
            "for (int64_t row",
        ):
            self.assertNotIn(forbidden, source)
        self.assertIn("constexpr int64_t kByteChunk = 1LL << 20", source)
        self.assertIn("byte_begin += kByteChunk", source)
        self.assertIn("at::searchsorted", source)
        self.assertIn("search_engine.validity.logical_and", source)
        self.assertIn("active_true.logical_and(referer.validity)", source)
        self.assertIn("true_condition.logical_not().logical_or", source)
        self.assertIn("Old TQEX keeps the constant branch as a tensor mask", source)
        self.assertNotIn("batch.selection =", source)
        self.assertIn("batch.selection.logical_and(true_condition)", source)
        self.assertEqual(source.count(".item<int64_t>()"), 1)
        compact_start = source.index(
            "std::pair<at::Tensor, at::Tensor> CompactTruePayload"
        )
        compact_end = source.index("void AppendCaseColumn", compact_start)
        compact_source = source[compact_start:compact_end]
        self.assertEqual(compact_source.count(".item<int64_t>()"), 1)
        self.assertNotIn("at::arange(output_byte_count", compact_source)
        self.assertNotIn("at::arange(referer.bytes.numel()", compact_source)
        self.assertIn("SPDX-License-Identifier: Apache-2.0", source)
        self.assertIn("SPDX-License-Identifier: Apache-2.0", header)
        self.assertIn("TQEX_STRING_CASE_C_API_VERSION 2u", header)
        self.assertIn("SearchEngineID = 0 AND AdvEngineID = 0", header)


if __name__ == "__main__":
    unittest.main()
