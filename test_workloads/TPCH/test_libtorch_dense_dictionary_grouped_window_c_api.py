import ctypes
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
WINDOW_SOURCE = (
    PROJECT_ROOT
    / "native"
    / "src"
    / "tqex_dense_dictionary_grouped_window_c_api.cpp"
)
WINDOW_HEADER = (
    PROJECT_ROOT
    / "native"
    / "include"
    / "tqex_dense_dictionary_grouped_window_c_api.h"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256
EXACT_LEX = 2


class BatchState(ctypes.Structure):
    pass


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class WindowSpec(ctypes.Structure):
    _fields_ = [
        ("max_input_rows", ctypes.c_int64),
        ("max_source_length", ctypes.c_int64),
        ("having_count_greater_than", ctypes.c_int64),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("selected_inputs_non_null", ctypes.c_int32),
    ]


class WindowRow(ctypes.Structure):
    _fields_ = [
        ("derived_code", ctypes.c_int32),
        ("derived_valid", ctypes.c_int32),
        ("source_min_code", ctypes.c_int32),
        ("source_min_valid", ctypes.c_int32),
        ("count", ctypes.c_int64),
        ("length_sum", ctypes.c_int64),
        ("length_count", ctypes.c_int64),
        ("avg_valid", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("avg_value", ctypes.c_double),
    ]


def _u8(values):
    return (ctypes.c_uint8 * len(values))(*values)


def _i32(values):
    return (ctypes.c_int32 * len(values))(*values)


def _i64(values):
    return (ctypes.c_int64 * len(values))(*values)


def _packed_strings(values):
    offsets = [0]
    payload = bytearray()
    for value in values:
        payload.extend(value.encode("utf-8"))
        offsets.append(len(payload))
    raw_bytes = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    return _i64(offsets), raw_bytes


def _build_library():
    build_dir = Path(tempfile.mkdtemp(prefix="tqex_dense_dictionary_window_"))
    output = build_dir / "libtqex_dense_dictionary_window_c_api.so"
    torch_lib = Path(library_paths()[0])
    libraries = ["-lc10", "-ltorch_cpu", "-ltorch"]
    if torch.version.cuda is not None:
        libraries.extend(["-ltorch_cuda", "-lc10_cuda"])
    command = [
        os.environ.get("CXX", "c++"),
        "-std=c++20",
        "-O2",
        "-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-I{WINDOW_HEADER.parent}",
        *(f"-I{path}" for path in include_paths()),
        str(BATCH_SOURCE),
        str(WINDOW_SOURCE),
        "-shared",
        "-o",
        str(output),
        f"-L{torch_lib}",
        "-Wl,-rpath," + str(torch_lib),
        *libraries,
    ]
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)
    return build_dir, output


class DenseDictionaryGroupedWindowCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_dir = None
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY))
        try:
            library = ctypes.CDLL(str(path))
            version = library.tqex_dense_dictionary_grouped_window_c_api_version
            version.restype = ctypes.c_uint32
            if version() != 1:
                raise AttributeError("dense dictionary window ABI mismatch")
        except (OSError, AttributeError):
            cls._build_dir, path = _build_library()
            library = ctypes.CDLL(str(path))
        cls.library = library
        cls._bind()

    @classmethod
    def _bind(cls):
        library = cls.library
        library.tqex_dense_dictionary_grouped_window_c_api_version.restype = (
            ctypes.c_uint32
        )
        library.tqex_dense_dictionary_grouped_window_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_dense_dictionary_grouped_window_backend_available.restype = (
            ctypes.c_int32
        )
        library.tqex_dense_dictionary_grouped_window_export_batch.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_int32,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_int32,
            ctypes.POINTER(WindowSpec),
            ctypes.POINTER(WindowRow),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_dense_dictionary_grouped_window_export_batch.restype = (
            ctypes.c_int32
        )
        library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(BatchState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_batch_create.restype = ctypes.c_int32
        library.tqex_batch_add_column.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_batch_add_column.restype = ctypes.c_int32
        library.tqex_batch_add_string_column.argtypes = [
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
        library.tqex_batch_add_string_column.restype = ctypes.c_int32
        library.tqex_batch_attach_dictionary_domain.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
        library.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_dense_dictionary_grouped_window_backend_available(
            device_index, error, len(error)
        )
        return status == 1, error.value.decode(errors="replace")

    def create_batch(
        self,
        derived_codes,
        source_codes,
        lengths,
        *,
        derived_cardinality,
        source_categories,
        derived_validity=None,
        source_validity=None,
        length_validity=None,
        selection=None,
        device_index=-1,
        source_domain_id=202,
    ):
        row_count = len(derived_codes)
        self.assertEqual(len(source_codes), row_count)
        self.assertEqual(len(lengths), row_count)
        derived_validity = derived_validity or [1] * row_count
        source_validity = source_validity or [1] * row_count
        length_validity = length_validity or [1] * row_count
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode(errors="replace"))
        keepalive = []
        try:
            raw_derived = _i32(derived_codes)
            raw_derived_validity = _u8(derived_validity)
            keepalive.extend([raw_derived, raw_derived_validity])
            derived_slot = ctypes.c_int32(-1)
            status = self.library.tqex_batch_add_column(
                batch,
                ctypes.cast(raw_derived, ctypes.c_void_p),
                1,
                raw_derived_validity,
                ctypes.byref(derived_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode(errors="replace"))

            source_values = [source_categories[code] for code in source_codes]
            raw_offsets, raw_bytes = _packed_strings(source_values)
            raw_source_validity = _u8(source_validity)
            raw_source_codes = _i32(source_codes)
            keepalive.extend(
                [raw_offsets, raw_bytes, raw_source_validity, raw_source_codes]
            )
            source_slot = ctypes.c_int32(-1)
            status = self.library.tqex_batch_add_string_column(
                batch,
                raw_offsets,
                raw_bytes if len(raw_bytes) else None,
                len(raw_bytes),
                raw_source_validity,
                None,
                ctypes.byref(source_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode(errors="replace"))
            source_domain = DictionaryDomain(
                source_domain_id, len(source_categories), EXACT_LEX
            )
            keepalive.append(source_domain)
            status = self.library.tqex_batch_attach_dictionary_domain(
                batch,
                source_slot.value,
                raw_source_codes,
                row_count,
                ctypes.byref(source_domain),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode(errors="replace"))

            raw_lengths = _i64(lengths)
            raw_length_validity = _u8(length_validity)
            keepalive.extend([raw_lengths, raw_length_validity])
            length_slot = ctypes.c_int32(-1)
            status = self.library.tqex_batch_add_column(
                batch,
                ctypes.cast(raw_lengths, ctypes.c_void_p),
                2,
                raw_length_validity,
                ctypes.byref(length_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode(errors="replace"))

            if selection is not None:
                raw_selection = _u8(selection)
                keepalive.append(raw_selection)
                selection_slot = ctypes.c_int32(-1)
                status = self.library.tqex_batch_add_column(
                    batch,
                    ctypes.cast(raw_selection, ctypes.c_void_p),
                    5,
                    None,
                    ctypes.byref(selection_slot),
                    error,
                    len(error),
                )
                self.assertEqual(status, 0, error.value.decode(errors="replace"))
                status = self.library.tqex_batch_intersect_selection_bool_slot(
                    batch, selection_slot.value, error, len(error)
                )
                self.assertEqual(status, 0, error.value.decode(errors="replace"))
            derived_domain = DictionaryDomain(
                101, derived_cardinality, EXACT_LEX
            )
            return (
                batch,
                (derived_slot.value, source_slot.value, length_slot.value),
                derived_domain,
                source_domain,
                keepalive,
            )
        except Exception:
            self.library.tqex_batch_destroy(batch)
            raise

    def export(
        self,
        batch,
        slots,
        derived_domain,
        source_domain,
        *,
        max_rows,
        max_length,
        threshold=0,
        limit=25,
        offset=0,
        descending=1,
        nulls_first=0,
        selected_inputs_non_null=0,
        capacity=25,
    ):
        rows = (WindowRow * max(1, capacity))()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        spec = WindowSpec(
            max_rows,
            max_length,
            threshold,
            limit,
            offset,
            descending,
            nulls_first,
            selected_inputs_non_null,
        )
        status = self.library.tqex_dense_dictionary_grouped_window_export_batch(
            batch,
            slots[0],
            ctypes.byref(derived_domain),
            slots[1],
            ctypes.byref(source_domain),
            slots[2],
            ctypes.byref(spec),
            rows if capacity else None,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        return status, list(rows[: max(0, written.value)]), error.value.decode(
            errors="replace"
        )

    def assert_semantics(self, device_index):
        available, reason = self.backend_available(device_index)
        if not available:
            self.skipTest(reason or "requested native backend is unavailable")
        source_categories = ["a", "b", "c", "d", "e", "f"]
        batch, slots, derived_domain, source_domain, _ = self.create_batch(
            [0, 0, 0, 1, 1, 2, 2, 4, 3, 0, 0],
            [4, 2, 0, 5, 1, 0, 0, 0, 2, 1, 0],
            [10, 20, 99, 1, 2, 7, 8, 30, 0, 1, 1],
            derived_cardinality=5,
            source_categories=source_categories,
            derived_validity=[1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1],
            source_validity=[1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1],
            length_validity=[1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1],
            selection=[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            device_index=device_index,
        )
        try:
            status, rows, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                max_rows=11,
                max_length=100,
                threshold=1,
                descending=1,
                nulls_first=0,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                [
                    (
                        row.derived_code,
                        row.derived_valid,
                        row.source_min_code,
                        row.source_min_valid,
                        row.count,
                        row.length_sum,
                        row.length_count,
                        row.avg_valid,
                    )
                    for row in rows
                ],
                [
                    (0, 1, 2, 1, 3, 30, 2, 1),
                    (0, 0, 0, 1, 2, 30, 2, 1),
                    (1, 1, 1, 1, 2, 3, 2, 1),
                    (2, 1, 0, 0, 2, 0, 0, 0),
                ],
            )
            self.assertEqual([row.avg_value for row in rows[:3]], [15.0, 15.0, 1.5])
            self.assertTrue(math.isnan(rows[3].avg_value))

            status, rows, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                max_rows=11,
                max_length=100,
                threshold=1,
                descending=0,
                nulls_first=1,
                limit=2,
                offset=1,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                [(row.derived_code, row.derived_valid) for row in rows],
                [(1, 1), (0, 1)],
            )
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_version_cpu_and_full_semantics(self):
        self.assertEqual(
            self.library.tqex_dense_dictionary_grouped_window_c_api_version(), 1
        )
        self.assert_semantics(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_matches_exact_semantics(self):
        self.assert_semantics(0)

    def test_empty_selection_and_strict_having_boundary(self):
        batch, slots, derived_domain, source_domain, _ = self.create_batch(
            [0, 0],
            [0, 1],
            [1, 2],
            derived_cardinality=2,
            source_categories=["a", "b"],
            selection=[0, 0],
        )
        try:
            status, rows, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                max_rows=2,
                max_length=2,
                threshold=2,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(rows, [])
        finally:
            self.library.tqex_batch_destroy(batch)

        batch, slots, derived_domain, source_domain, _ = self.create_batch(
            [0, 0],
            [0, 1],
            [1, 2],
            derived_cardinality=2,
            source_categories=["a", "b"],
        )
        try:
            status, rows, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                max_rows=2,
                max_length=2,
                threshold=2,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(rows, [])
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_equal_rational_average_uses_code_tie_order(self):
        # code 0: 1 / 3; code 1: 2 / 6. Exact equality must retain code order.
        batch, slots, derived_domain, source_domain, _ = self.create_batch(
            [0] * 3 + [1] * 6,
            [0] * 9,
            [1, 0, 0, 2, 0, 0, 0, 0, 0],
            derived_cardinality=2,
            source_categories=["a"],
        )
        try:
            status, rows, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                max_rows=9,
                max_length=2,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual([row.derived_code for row in rows], [0, 1])
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_trusted_non_null_fast_path_matches_full_path(self):
        batch, slots, derived_domain, source_domain, _ = self.create_batch(
            [0, 1, 0, 2, 1, 2],
            [3, 2, 1, 0, 1, 2],
            [9, 4, 7, 3, 5, 8],
            derived_cardinality=4,
            source_categories=["a", "b", "c", "d"],
            selection=[1, 0, 1, 1, 1, 0],
        )
        try:
            common = dict(
                max_rows=6,
                max_length=9,
                threshold=0,
                limit=4,
                descending=1,
            )
            status, full, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                selected_inputs_non_null=0,
                **common,
            )
            self.assertEqual(status, 0, error)
            status, fast, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                selected_inputs_non_null=1,
                **common,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                [bytes(row) for row in fast],
                [bytes(row) for row in full],
            )
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_float_candidate_misorder_fails_closed(self):
        # The two exact rationals differ by 1/(499*501), below one FLOAT64 ULP
        # around 9e12. Stable FLOAT64 order retains code 0 first, which is wrong
        # for DESC, so the exact adjacent cross-product verifier must reject it.
        base = 9_000_000_000_000
        lengths0 = [base] * 499
        lengths1 = [base] * 501
        lengths0[0] += 249
        lengths1[0] += 250
        batch, slots, derived_domain, source_domain, _ = self.create_batch(
            [0] * 499 + [1] * 501,
            [0] * 1000,
            lengths0 + lengths1,
            derived_cardinality=2,
            source_categories=["a"],
        )
        try:
            status, rows, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                max_rows=1000,
                max_length=base + 250,
            )
            self.assertEqual(status, 1)
            self.assertEqual(rows, [])
            self.assertIn("exact rational AVG order verification failed", error)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_invalid_domains_and_overflow_proof_fail(self):
        batch, slots, derived_domain, source_domain, _ = self.create_batch(
            [0, 1],
            [0, 1],
            [1, 2],
            derived_cardinality=2,
            source_categories=["a", "b"],
        )
        try:
            invalid_derived = DictionaryDomain(101, 2, 1)
            status, _, error = self.export(
                batch,
                slots,
                invalid_derived,
                source_domain,
                max_rows=2,
                max_length=2,
            )
            self.assertEqual(status, 1)
            self.assertIn("exact-lex", error)

            mismatch_source = DictionaryDomain(999, 2, EXACT_LEX)
            status, _, error = self.export(
                batch,
                slots,
                derived_domain,
                mismatch_source,
                max_rows=2,
                max_length=2,
            )
            self.assertEqual(status, 1)
            self.assertIn("source domain mismatch", error)

            status, _, error = self.export(
                batch,
                slots,
                derived_domain,
                source_domain,
                max_rows=2_097_152,
                max_length=2_097_152,
            )
            self.assertEqual(status, 1)
            self.assertIn("cross-product", error)
        finally:
            self.library.tqex_batch_destroy(batch)

if __name__ == "__main__":
    unittest.main()
