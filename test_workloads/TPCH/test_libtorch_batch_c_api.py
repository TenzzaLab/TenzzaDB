import ctypes
import os
import re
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
        self.assertEqual(self.library.tqex_batch_c_api_version(), 6)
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
                "tqex_fused_expression_c_api.cpp",
                "tqex_group_key_c_api.cpp",
                "tqex_grouped_aggregate_c_api.cpp",
                "tqex_hash_join_c_api.cpp",
                "tqex_sort_c_api.cpp",
                "tqex_string_c_api.cpp",
                "tqex_string_case_c_api.cpp",
                "tqex_string_transform_c_api.cpp",
            },
        )
        internal = (
            native_sources / "tqex_batch_internal.hpp"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "int32_t semantics = TQEX_DICTIONARY_SEMANTICS_NONE", internal
        )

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
        self.assertEqual(self.library.tqex_batch_c_api_version(), 6)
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


if __name__ == "__main__":
    unittest.main()
