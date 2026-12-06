import ctypes
import os
import statistics
import sys
import time
import unittest
from collections import Counter
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    PROJECT_ROOT
    / "native"
    / "src"
    / "tqex_string_case_dictionary_c_api.cpp"
)
HEADER = PROJECT_ROOT / "native" / "include" / "tqex_string_case_c_api.h"
LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBRARY_NAME
ERROR_CAPACITY = 256


class BatchState(ctypes.Structure):
    pass


class DictionaryState(ctypes.Structure):
    pass


class StringCaseState(ctypes.Structure):
    pass


class StringCaseDictionaryResult(ctypes.Structure):
    pass


class StringCaseSelectedExport(ctypes.Structure):
    pass


class StringCaseLiteral(ctypes.Structure):
    _fields_ = [
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("byte_length", ctypes.c_int64),
    ]


class StringCaseDictionaryInfo(ctypes.Structure):
    _fields_ = [
        ("source_domain_id", ctypes.c_uint64),
        ("derived_domain_id", ctypes.c_uint64),
        ("source_cardinality", ctypes.c_int64),
        ("derived_cardinality", ctypes.c_int64),
        ("derived_string_bytes", ctypes.c_int64),
        ("resident_payload_bytes", ctypes.c_int64),
        ("source_semantics", ctypes.c_int32),
        ("derived_semantics", ctypes.c_int32),
        ("constant_dictionary_code", ctypes.c_int32),
        ("reused_source_domain", ctypes.c_int32),
        ("lineage_version", ctypes.c_uint32),
    ]


class StringCaseSelectedView(ctypes.Structure):
    _fields_ = [
        ("offsets", ctypes.POINTER(ctypes.c_int64)),
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
        ("row_count", ctypes.c_int64),
        ("byte_count", ctypes.c_int64),
    ]


def _array(c_type, values):
    return (c_type * len(values))(*values) if values else None


class StringCaseDictionaryCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        cls.library_path = (
            Path(configured).expanduser().resolve()
            if configured
            else DEFAULT_LIBRARY.resolve()
        )
        if not cls.library_path.is_file():
            raise unittest.SkipTest("LibTorch shared library has not been built")
        cls.library = ctypes.CDLL(str(cls.library_path))
        if not hasattr(
            cls.library,
            "tqex_string_case_state_prepare_dictionary_result",
        ):
            raise unittest.SkipTest(
                "built library has no dictionary string CASE ABI"
            )
        cls._configure_api()

    @classmethod
    def _configure_api(cls):
        lib = cls.library
        lib.tqex_string_case_c_api_version.restype = ctypes.c_uint32
        lib.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(BatchState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_create.restype = ctypes.c_int32
        lib.tqex_batch_add_column.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_add_column.restype = ctypes.c_int32
        lib.tqex_batch_add_string_column.argtypes = [
            ctypes.POINTER(BatchState),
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
        lib.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        lib.tqex_batch_export_selection.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_export_selection.restype = ctypes.c_int32
        lib.tqex_batch_gather_column.argtypes = [
            ctypes.POINTER(BatchState),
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
        lib.tqex_batch_column_count.argtypes = [ctypes.POINTER(BatchState)]
        lib.tqex_batch_column_count.restype = ctypes.c_int32
        lib.tqex_batch_truncate_columns.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_truncate_columns.restype = ctypes.c_int32
        lib.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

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
            ctypes.POINTER(BatchState),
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
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_dictionary_state_attach_batch.restype = ctypes.c_int32
        lib.tqex_string_dictionary_state_destroy.argtypes = [
            ctypes.POINTER(DictionaryState)
        ]

        lib.tqex_string_case_state_create.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(StringCaseState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_state_create.restype = ctypes.c_int32
        lib.tqex_string_case_state_evaluate_batch.argtypes = [
            ctypes.POINTER(StringCaseState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_state_evaluate_batch.restype = ctypes.c_int32
        lib.tqex_string_case_state_prepare_dictionary_result.argtypes = [
            ctypes.POINTER(StringCaseState),
            ctypes.POINTER(DictionaryState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(StringCaseLiteral),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(StringCaseDictionaryResult)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_state_prepare_dictionary_result.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_case_dictionary_result_apply_codes_batch.argtypes = [
            ctypes.POINTER(StringCaseDictionaryResult),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_dictionary_result_apply_codes_batch.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_case_dictionary_result_info.argtypes = [
            ctypes.POINTER(StringCaseDictionaryResult),
            ctypes.POINTER(StringCaseDictionaryInfo),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_dictionary_result_info.restype = ctypes.c_int32
        lib.tqex_string_case_dictionary_result_export_selected.argtypes = [
            ctypes.POINTER(StringCaseDictionaryResult),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(StringCaseSelectedExport)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_dictionary_result_export_selected.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_case_dictionary_selected_export_view.argtypes = [
            ctypes.POINTER(StringCaseSelectedExport),
            ctypes.POINTER(StringCaseSelectedView),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_string_case_dictionary_selected_export_view.restype = (
            ctypes.c_int32
        )
        lib.tqex_string_case_dictionary_selected_export_destroy.argtypes = [
            ctypes.POINTER(StringCaseSelectedExport)
        ]
        lib.tqex_string_case_dictionary_result_destroy.argtypes = [
            ctypes.POINTER(StringCaseDictionaryResult)
        ]
        lib.tqex_string_case_state_destroy.argtypes = [
            ctypes.POINTER(StringCaseState)
        ]

    @staticmethod
    def _error(error):
        return error.value.decode("utf-8", errors="replace")

    def _add_fixed(self, batch, values, scalar_type, validity=None):
        c_type = {
            1: ctypes.c_int32,
            2: ctypes.c_int64,
            5: ctypes.c_uint8,
        }[scalar_type]
        values_buffer = _array(c_type, values)
        validity_buffer = (
            _array(ctypes.c_uint8, validity)
            if validity is not None
            else None
        )
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(values_buffer, ctypes.c_void_p)
            if values_buffer is not None
            else None,
            scalar_type,
            validity_buffer,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return slot.value

    def _add_strings(self, batch, values, validity):
        offsets = [0]
        flat = bytearray()
        for value in values:
            flat.extend(value)
            offsets.append(len(flat))
        offsets_buffer = _array(ctypes.c_int64, offsets)
        bytes_buffer = _array(ctypes.c_uint8, flat)
        validity_buffer = _array(ctypes.c_uint8, validity)
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_string_column(
            batch,
            offsets_buffer,
            bytes_buffer,
            len(flat),
            validity_buffer,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return slot.value

    def _build(
        self,
        values,
        source_validity,
        condition,
        condition_validity,
        *,
        selection=None,
        device=-1,
        predicate_scalar=1,
    ):
        row_count = len(values)
        self.assertEqual(
            {row_count},
            {
                len(source_validity),
                len(condition),
                len(condition_validity),
            },
        )
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count,
            device,
            ctypes.byref(batch),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        dictionary = ctypes.POINTER(DictionaryState)()
        case_state = ctypes.POINTER(StringCaseState)()
        try:
            row_slot = self._add_fixed(batch, list(range(row_count)), 2)
            source_slot = self._add_strings(
                batch, values, source_validity
            )
            condition_slot = self._add_fixed(
                batch, condition, 5, condition_validity
            )
            search_slot = self._add_fixed(
                batch,
                [0 if value else 1 for value in condition],
                predicate_scalar,
                condition_validity,
            )
            adv_slot = self._add_fixed(
                batch, [0] * row_count, predicate_scalar, [1] * row_count
            )

            max_string_bytes = max(1, sum(len(value) for value in values))
            status = self.library.tqex_string_dictionary_state_create_bounded(
                row_count,
                max(1, row_count),
                max_string_bytes,
                1 << 30,
                device,
                ctypes.byref(dictionary),
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error(error))
            status = self.library.tqex_string_dictionary_state_update_batch(
                dictionary,
                batch,
                row_slot,
                source_slot,
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error(error))
            status = self.library.tqex_string_dictionary_state_finalize(
                dictionary, row_count, error, len(error)
            )
            self.assertEqual(status, 0, self._error(error))
            attached = ctypes.c_int64(-1)
            status = self.library.tqex_string_dictionary_state_attach_batch(
                dictionary,
                batch,
                row_slot,
                source_slot,
                1 << 30,
                ctypes.byref(attached),
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error(error))

            if selection is not None:
                selector_slot = self._add_fixed(
                    batch, selection, 5, [1] * row_count
                )
                status = self.library.tqex_batch_intersect_selection_bool_slot(
                    batch, selector_slot, error, len(error)
                )
                self.assertEqual(status, 0, self._error(error))
            raw_column_count = self.library.tqex_batch_column_count(batch)
            status = self.library.tqex_string_case_state_create(
                device,
                ctypes.byref(case_state),
                error,
                len(error),
            )
            self.assertEqual(status, 0, self._error(error))
            return {
                "batch": batch,
                "dictionary": dictionary,
                "case_state": case_state,
                "source_slot": source_slot,
                "condition_slot": condition_slot,
                "search_slot": search_slot,
                "adv_slot": adv_slot,
                "raw_column_count": raw_column_count,
                "row_count": row_count,
                "selection": selection or [1] * row_count,
            }
        except Exception:
            if case_state:
                self.library.tqex_string_case_state_destroy(case_state)
            if dictionary:
                self.library.tqex_string_dictionary_state_destroy(dictionary)
            self.library.tqex_batch_destroy(batch)
            raise

    def _destroy_built(self, built, result=None):
        if result:
            self.library.tqex_string_case_dictionary_result_destroy(result)
        self.library.tqex_string_case_state_destroy(built["case_state"])
        self.library.tqex_string_dictionary_state_destroy(built["dictionary"])
        self.library.tqex_batch_destroy(built["batch"])

    def _prepare(self, built, budget=1 << 30, literal=b""):
        literal_buffer = _array(ctypes.c_uint8, literal)
        constant = StringCaseLiteral(
            ctypes.cast(literal_buffer, ctypes.POINTER(ctypes.c_uint8))
            if literal_buffer is not None
            else None,
            len(literal),
        )
        result = ctypes.POINTER(StringCaseDictionaryResult)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_case_state_prepare_dictionary_result(
            built["case_state"],
            built["dictionary"],
            built["batch"],
            built["source_slot"],
            ctypes.byref(constant),
            budget,
            ctypes.byref(result),
            error,
            len(error),
        )
        return status, result, self._error(error)

    def _info(self, result):
        info = StringCaseDictionaryInfo()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_case_dictionary_result_info(
            result, ctypes.byref(info), error, len(error)
        )
        self.assertEqual(status, 0, self._error(error))
        return info

    def _selection(self, batch, row_count):
        rows = _array(ctypes.c_int64, [0] * max(1, row_count))
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_export_selection(
            batch,
            rows,
            row_count,
            ctypes.byref(written),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return list(rows[: written.value])

    def _apply(self, built, result):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = (
            self.library.tqex_string_case_dictionary_result_apply_codes_batch(
                result,
                built["batch"],
                built["condition_slot"],
                built["source_slot"],
                ctypes.byref(output_slot),
                error,
                len(error),
            )
        )
        self.assertEqual(status, 0, self._error(error))
        return output_slot.value

    def _gather_codes(self, built, output_slot):
        row_count = built["row_count"]
        row_ids = _array(ctypes.c_int64, list(range(row_count)))
        codes = _array(ctypes.c_int32, [0] * row_count)
        validity = _array(ctypes.c_uint8, [0] * row_count)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_gather_column(
            built["batch"],
            output_slot,
            2,
            row_ids,
            row_count,
            ctypes.cast(codes, ctypes.c_void_p),
            row_count * ctypes.sizeof(ctypes.c_int32),
            validity,
            row_count,
            None,
            0,
            None,
            0,
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        return list(codes), list(validity)

    def _export(self, result, codes, validity, max_bytes=1 << 20):
        code_buffer = _array(ctypes.c_int32, codes)
        validity_buffer = _array(ctypes.c_uint8, validity)
        selected = ctypes.POINTER(StringCaseSelectedExport)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_case_dictionary_result_export_selected(
            result,
            code_buffer,
            validity_buffer,
            len(codes),
            max_bytes,
            ctypes.byref(selected),
            error,
            len(error),
        )
        self.assertEqual(status, 0, self._error(error))
        try:
            view = StringCaseSelectedView()
            status = (
                self.library.tqex_string_case_dictionary_selected_export_view(
                    selected, ctypes.byref(view), error, len(error)
                )
            )
            self.assertEqual(status, 0, self._error(error))
            offsets = [
                view.offsets[index] for index in range(view.row_count + 1)
            ]
            raw = bytes(view.bytes[index] for index in range(view.byte_count))
            return [
                raw[offsets[index] : offsets[index + 1]]
                if view.validity[index]
                else None
                for index in range(view.row_count)
            ]
        finally:
            self.library.tqex_string_case_dictionary_selected_export_destroy(
                selected
            )

    def _run_exact(self, device):
        values = [
            b"z",
            b"a\x00b",
            "数据库🙂".encode("utf-8"),
            b"null-source",
            b"\xffraw",
            b"z",
            b"false-null-source",
            b"condition-null",
        ]
        source_validity = [1, 1, 1, 0, 1, 1, 0, 1]
        condition = [1, 0, 1, 1, 1, 0, 0, 1]
        condition_validity = [1, 1, 1, 1, 1, 1, 1, 0]
        selection = [1, 1, 1, 1, 0, 1, 1, 1]
        built = self._build(
            values,
            source_validity,
            condition,
            condition_validity,
            selection=selection,
            device=device,
        )
        result = None
        try:
            status, result, detail = self._prepare(built)
            self.assertEqual(status, 0, detail)
            before = self._selection(built["batch"], len(values))
            output_slot = self._apply(built, result)
            after = self._selection(built["batch"], len(values))
            self.assertEqual(after, before)
            codes, validity = self._gather_codes(built, output_slot)
            actual = self._export(result, codes, validity)
            expected = []
            for index in range(len(values)):
                if not selection[index]:
                    expected.append(None)
                elif condition_validity[index] and condition[index]:
                    expected.append(
                        values[index] if source_validity[index] else None
                    )
                else:
                    expected.append(b"")
            self.assertEqual(actual, expected)
            return actual, self._info(result)
        finally:
            self._destroy_built(built, result)

    def test_empty_missing_builds_exact_derived_domain_and_sql_nulls(self):
        actual, info = self._run_exact(-1)
        self.assertEqual(actual[0], b"z")
        self.assertEqual(actual[1], b"")
        self.assertEqual(actual[3], None)
        self.assertEqual(actual[6], b"")
        self.assertEqual(actual[7], b"")
        self.assertEqual(info.reused_source_domain, 0)
        self.assertNotEqual(info.derived_domain_id, info.source_domain_id)
        self.assertEqual(
            info.derived_cardinality, info.source_cardinality + 1
        )
        self.assertEqual(info.constant_dictionary_code, 0)
        self.assertEqual(info.lineage_version, 1)
        self.assertGreater(info.resident_payload_bytes, 0)

    def test_existing_empty_reuses_source_domain_without_payload(self):
        values = [b"", b"a", b"a\x00b", b"\xff", "雪".encode("utf-8")]
        built = self._build(
            values,
            [1] * len(values),
            [0, 1, 1, 0, 1],
            [1] * len(values),
        )
        result = None
        try:
            status, result, detail = self._prepare(built, budget=0)
            self.assertEqual(status, 0, detail)
            info = self._info(result)
            self.assertEqual(info.reused_source_domain, 1)
            self.assertEqual(info.derived_domain_id, info.source_domain_id)
            self.assertEqual(info.derived_cardinality, info.source_cardinality)
            self.assertEqual(info.resident_payload_bytes, 0)
            output_slot = self._apply(built, result)
            codes, validity = self._gather_codes(built, output_slot)
            self.assertEqual(
                self._export(result, codes, validity),
                [b"", b"a", b"a\x00b", b"", "雪".encode("utf-8")],
            )
        finally:
            self._destroy_built(built, result)

    def test_prepare_budget_literal_and_domain_mismatch_fail_closed(self):
        first = self._build([b"a", b"b"], [1, 1], [1, 0], [1, 1])
        second = self._build([b"a", b"b"], [1, 1], [1, 0], [1, 1])
        result = None
        try:
            status, rejected, detail = self._prepare(first, budget=0)
            self.assertNotEqual(status, 0)
            self.assertFalse(bool(rejected))
            self.assertIn("budget", detail)

            status, rejected, detail = self._prepare(first, literal=b"x")
            self.assertNotEqual(status, 0)
            self.assertFalse(bool(rejected))
            self.assertIn("empty-string", detail)

            status, result, detail = self._prepare(first)
            self.assertEqual(status, 0, detail)
            columns_before = self.library.tqex_batch_column_count(
                second["batch"]
            )
            output_slot = ctypes.c_int32(77)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_string_case_dictionary_result_apply_codes_batch(
                result,
                second["batch"],
                second["condition_slot"],
                second["source_slot"],
                ctypes.byref(output_slot),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot.value, -1)
            self.assertIn("lineage mismatch", self._error(error))
            self.assertEqual(
                self.library.tqex_batch_column_count(second["batch"]),
                columns_before,
            )
        finally:
            self._destroy_built(first, result)
            self._destroy_built(second)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_real_cuda_matches_cpu_exactly(self):
        cpu_values, cpu_info = self._run_exact(-1)
        cuda_values, cuda_info = self._run_exact(0)
        self.assertEqual(cuda_values, cpu_values)
        self.assertEqual(
            cuda_info.derived_cardinality,
            cpu_info.derived_cardinality,
        )
        self.assertEqual(
            cuda_info.resident_payload_bytes,
            cpu_info.resident_payload_bytes,
        )

    def test_q40_like_raw_vs_dictionary_ab(self):
        row_count = 1 << 15
        categories = [
            f"https://example-{index:03d}.test/path\x00{index}".encode()
            for index in range(256)
        ]
        values = [categories[index % len(categories)] for index in range(row_count)]
        condition = [1 if index % 8 == 0 else 0 for index in range(row_count)]
        for device in (-1, 0):
            if device == 0 and not torch.cuda.is_available():
                continue
            with self.subTest(device=device):
                built = self._build(
                    values,
                    [1] * row_count,
                    condition,
                    [1] * row_count,
                    device=device,
                )
                result = None
                try:
                    status, result, detail = self._prepare(built)
                    self.assertEqual(status, 0, detail)

                    def synchronize():
                        if device == 0:
                            torch.cuda.synchronize()

                    def truncate():
                        error = ctypes.create_string_buffer(ERROR_CAPACITY)
                        status = self.library.tqex_batch_truncate_columns(
                            built["batch"],
                            built["raw_column_count"],
                            error,
                            len(error),
                        )
                        self.assertEqual(status, 0, self._error(error))

                    def raw_once():
                        output = ctypes.c_int32(-1)
                        error = ctypes.create_string_buffer(ERROR_CAPACITY)
                        status = self.library.tqex_string_case_state_evaluate_batch(
                            built["case_state"],
                            built["batch"],
                            built["search_slot"],
                            built["adv_slot"],
                            built["source_slot"],
                            ctypes.byref(output),
                            error,
                            len(error),
                        )
                        self.assertEqual(status, 0, self._error(error))

                    def dictionary_once():
                        self._apply(built, result)

                    timings = {}
                    for label, operation in (
                        ("raw", raw_once),
                        ("dictionary", dictionary_once),
                    ):
                        samples = []
                        for index in range(7):
                            synchronize()
                            started = time.perf_counter_ns()
                            operation()
                            synchronize()
                            elapsed_ms = (
                                time.perf_counter_ns() - started
                            ) / 1_000_000
                            truncate()
                            if index >= 2:
                                samples.append(elapsed_ms)
                        timings[label] = statistics.median(samples)
                    self.assertGreater(timings["raw"], 0)
                    self.assertGreater(timings["dictionary"], 0)
                    print(
                        "Q40-like CASE A/B "
                        f"device={'cpu' if device == -1 else 'cuda:0'} "
                        f"rows={row_count} raw_ms={timings['raw']:.3f} "
                        f"dictionary_ms={timings['dictionary']:.3f} "
                        f"speedup={timings['raw'] / timings['dictionary']:.3f}x"
                    )
                finally:
                    self._destroy_built(built, result)

    def _run_exact_code_domain_consumer(self, device):
        from test_workloads.clickbench import test_libtorch_multi_key_count_once_c_api as multi
        lib = self.library
        apply_domain = lib.tqex_string_case_dictionary_result_apply_codes_batch_with_domain
        apply_domain.argtypes = [ctypes.POINTER(StringCaseDictionaryResult), ctypes.POINTER(BatchState),
                                 ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
                                 ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
        apply_domain.restype = ctypes.c_int32
        destroy_domain = lib.tqex_exact_code_domain_destroy
        destroy_domain.argtypes = [ctypes.c_void_p]
        destroy_domain.restype = None
        consumer = lib.tqex_multi_key_count_once_export_ordered_with_order_domains
        consumer.argtypes = [ctypes.c_void_p, ctypes.POINTER(multi.Spec),
                             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_int64,
                             ctypes.POINTER(multi.Row), ctypes.c_int64, ctypes.POINTER(multi.Domain),
                             ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t]
        consumer.restype = ctypes.c_int32
        ordinary = lib.tqex_multi_key_count_once_export_ordered
        ordinary.argtypes = [ctypes.c_void_p, ctypes.POINTER(multi.Spec), ctypes.POINTER(multi.Row),
                             ctypes.c_int64, ctypes.POINTER(multi.Domain), ctypes.c_int64,
                             ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t]
        ordinary.restype = ctypes.c_int32
        create_rank = lib.tqex_numeric_order_rank_create
        create_rank.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
                                ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
        create_rank.restype = ctypes.c_int32
        lib.tqex_numeric_order_rank_destroy.argtypes = [ctypes.c_void_p]
        lib.tqex_numeric_order_rank_destroy.restype = None
        selection = [1, 1, 1, 1, 0, 1, 1, 1]
        built = self._build([b"z", b"a", b"z", b"null", b"a", b"z", b"a", b"z"],
                            [1, 1, 1, 0, 1, 1, 1, 1], [1, 0, 1, 1, 1, 0, 1, 1],
                            [1] * 8, selection=selection, device=device)
        result = None
        authority = ctypes.c_void_p()
        rank = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        try:
            status, result, detail = self._prepare(built)
            self.assertEqual(status, 0, detail)
            before_columns = lib.tqex_batch_column_count(built["batch"])
            rejected_slot = ctypes.c_int32(123)
            rejected_domain = ctypes.c_void_p(1)
            self.assertNotEqual(apply_domain(result, built["batch"], 999,
                built["source_slot"], ctypes.byref(rejected_slot), ctypes.byref(rejected_domain),
                error, len(error)), 0)
            self.assertEqual(rejected_slot.value, -1)
            self.assertIsNone(rejected_domain.value)
            self.assertEqual(lib.tqex_batch_column_count(built["batch"]), before_columns)
            output = ctypes.c_int32(-1)
            self.assertEqual(apply_domain(result, built["batch"], built["condition_slot"],
                built["source_slot"], ctypes.byref(output), ctypes.byref(authority), error, len(error)),
                0, self._error(error))
            codes, validity = self._gather_codes(built, output.value)
            fresh_output = self._apply(built, result)
            clone_output = self._add_fixed(built["batch"], codes, 1, validity)
            numbers = [-(2**63), 2**63 - 1, -(2**63), 7, 0, 2**63 - 1, 0, -(2**63)]
            numeric_slot = self._add_fixed(built["batch"], numbers, 2)
            self.assertEqual(create_rank(built["batch"], numeric_slot, 32, 65536 + 128 * 8,
                ctypes.byref(rank), error, len(error)), 0, self._error(error))
            # The producer's immutable dictionary scope must survive this release.
            lib.tqex_string_case_dictionary_result_destroy(result)
            result = None
            code_domains = (ctypes.c_void_p * 2)(authority, None)
            ranks = (ctypes.c_void_p * 2)(None, rank)
            oracle = Counter((codes[i] if validity[i] else None, numbers[i])
                             for i in range(8) if selection[i])
            keys = (multi.Key * multi.MAX_KEYS)()
            keys[0], keys[1] = multi.Key(output.value, 1, 0), multi.Key(numeric_slot, 2, 0)

            def run(spec, rank_array=ranks, code_array=code_domains, count=2, old=False):
                rows, domains = (multi.Row * 16)(), (multi.Domain * multi.MAX_KEYS)()
                ctypes.memset(rows, 0x6B, ctypes.sizeof(rows))
                before = bytes(rows)
                written = ctypes.c_int64(-1)
                arguments = [built["batch"], ctypes.byref(spec)]
                if not old:
                    arguments.extend([rank_array, code_array, count])
                arguments.extend([rows, 16, domains, multi.MAX_KEYS, ctypes.byref(written), error, len(error)])
                status = (ordinary if old else consumer)(*arguments)
                if status:
                    self.assertEqual(written.value, 0)
                    self.assertEqual(bytes(rows), before)
                    return status, []
                actual = [(tuple(rows[i].key_values[k] if rows[i].key_validity[k] else None
                                 for k in range(2)), rows[i].count) for i in range(written.value)]
                self.assertEqual([(domains[k].id, domains[k].cardinality, domains[k].semantics)
                                  for k in range(2)], [(0, 0, 0)] * 2)
                self.assertTrue(all(rows[i].key_values[k] == 0 for i in range(written.value)
                                    for k in range(2) if not rows[i].key_validity[k]))
                return status, actual

            for descending in (0, 1):
                for nulls_first in (0, 1):
                    keys[0].nulls_first = nulls_first
                    for limit, offset in ((10, 0), (2, 1), (0, 0), (2, 99)):
                        spec = multi.Spec(2, keys, descending, limit, offset)
                        def ordering(item):
                            (code, number), count = item
                            return (-count if descending else count,
                                    ((0 if nulls_first else 1), 0) if code is None
                                    else ((1 if nulls_first else 0), code), number)
                        expected = sorted(oracle.items(), key=ordering)[offset:offset + limit]
                        for kwargs in ({}, {"old": True}, {"rank_array": None},
                                       {"code_array": None}):
                            status, actual = run(spec, **kwargs)
                            self.assertEqual(status, 0, self._error(error))
                            self.assertEqual(actual, expected)
            for wrong_slot in (fresh_output, clone_output):
                spec.keys[0].slot = wrong_slot
                self.assertNotEqual(run(spec)[0], 0)
                self.assertIn(b"EXACT_CODE_DOMAIN_SOURCE_MISMATCH", error.value)
            spec.keys[0].slot = output.value
            self.assertNotEqual(run(spec, rank_array=(ctypes.c_void_p * 2)(rank, None))[0], 0)
            self.assertIn(b"ORDER_DOMAIN_AUTHORITIES_CONFLICT", error.value)
            self.assertNotEqual(run(spec, count=1)[0], 0)
            self.assertIn(b"ORDER_DOMAIN_ARRAY_INVALID", error.value)
            self.assertNotEqual(run(spec, rank_array=None, code_array=None)[0], 0)
            self.assertIn(b"ORDER_DOMAIN_ARRAY_INVALID", error.value)
            # Handles retain their tensors after the batch and prepared scope go.
            self._destroy_built(built)
            built = None
        finally:
            destroy_domain(authority)
            destroy_domain(None)
            lib.tqex_numeric_order_rank_destroy(rank)
            if built is not None:
                self._destroy_built(built, result)

    def test_cpu_exact_code_domain_consumer_scope_and_mismatch(self):
        self._run_exact_code_domain_consumer(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_exact_code_domain_consumer_scope_and_mismatch(self):
        self._run_exact_code_domain_consumer(0)

    def test_source_is_tensorized_and_selected_only(self):
        source = SOURCE.read_text(encoding="utf-8")
        header = HEADER.read_text(encoding="utf-8")
        for forbidden in (
            ".cpu()",
            "data_ptr<",
            "std::thread",
            "#pragma omp",
            "for (int64_t row",
            "batch->selection =",
        ):
            self.assertNotIn(forbidden, source)
        for required in (
            "at::where",
            ".index_select(",
            "at::arange",
            "TqexStringDictionarySnapshotCategories",
            "GatherStrings",
            "true_condition.logical_not().logical_or(source.validity)",
        ):
            self.assertIn(required, source)
        self.assertIn("TQEX_STRING_CASE_C_API_VERSION 2u", header)
        self.assertIn("source dictionary must remain alive", header)
        self.assertIn("shallow aliases and are never copied", header)
        self.assertIn("SPDX-License-Identifier: Apache-2.0", source)


if __name__ == "__main__":
    unittest.main()
