import ctypes
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STRING_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_c_api.cpp"
STRING_HEADER = PROJECT_ROOT / "native" / "include" / "tqex_string_c_api.h"
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
ERROR_CAPACITY = 256

TEST_HELPER_SOURCE = r"""
    #include "tqex_batch_internal.hpp"

    #include <ATen/ATen.h>

    #include <algorithm>
    #include <cstring>
    #include <exception>
    #include <stdexcept>
    #include <string>

    namespace {

    void CopyError(char *destination, size_t capacity, const std::string &message) {
        if (!destination || capacity == 0) {
            return;
        }
        const auto copy_size = std::min(capacity - 1, message.size());
        std::memcpy(destination, message.data(), copy_size);
        destination[copy_size] = '\0';
    }

    std::string ExceptionMessage(const std::exception &exception) {
        return exception.what() ? std::string(exception.what()) : std::string("unknown native exception");
    }

    } // namespace

    extern "C" int32_t tqex_test_export_bool_column(
        const tqex_batch_state *batch, int32_t slot, uint8_t *values_out, uint8_t *validity_out,
        int64_t row_count, char *error, size_t error_capacity) {
        CopyError(error, error_capacity, "");
        try {
            if (!batch) {
                throw std::invalid_argument("batch state must not be null");
            }
            if (row_count < 0) {
                throw std::invalid_argument("row count must be non-negative");
            }
            if (row_count == 0) {
                return 0;
            }
            if (!values_out || !validity_out) {
                throw std::invalid_argument("output buffers must not be null when row count is non-zero");
            }
            if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
                throw std::out_of_range("resident batch column slot is out of range");
            }
            const auto &column = batch->columns[static_cast<size_t>(slot)];
            if (column.scalar_type != TQEX_BATCH_SCALAR_BOOL) {
                throw std::invalid_argument("resident batch column is not a BOOL column");
            }
            if (column.values.numel() != row_count || column.validity.numel() != row_count) {
                throw std::invalid_argument("resident BOOL column length differs from row count");
            }

            auto values = column.values.to(at::kByte);
            if (!values.device().is_cpu()) {
                values = values.to(at::kCPU);
            }
            values = values.contiguous();
            std::memcpy(values_out, values.data_ptr<uint8_t>(), static_cast<size_t>(row_count));

            auto validity = column.validity.to(at::kByte);
            if (!validity.device().is_cpu()) {
                validity = validity.to(at::kCPU);
            }
            validity = validity.contiguous();
            std::memcpy(validity_out, validity.data_ptr<uint8_t>(), static_cast<size_t>(row_count));
            return 0;
        } catch (const std::exception &exception) {
            CopyError(error, error_capacity, ExceptionMessage(exception));
            return 1;
        } catch (...) {
            CopyError(error, error_capacity, "unknown native bool column export error");
            return 1;
        }
    }
"""


class BatchScalarType:
    INT32 = 1
    INT64 = 2
    FLOAT32 = 3
    FLOAT64 = 4
    BOOL = 5
    STRING = 6


class StringPredicateKind:
    EQ = 1
    NE = 2
    LIKE = 3


class StringLikeKind:
    EXACT = 1
    PREFIX = 2
    SUFFIX = 3
    CONTAINS = 4
    ORDERED_SEGMENTS = 5


class StringLiteral(ctypes.Structure):
    _fields_ = [
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("byte_length", ctypes.c_int64),
    ]


class StringPredicate(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("like_kind", ctypes.c_int32),
        ("dictionary_code_valid", ctypes.c_int32),
        ("negate", ctypes.c_int32),
        ("dictionary_code", ctypes.c_int32),
        ("reserved2", ctypes.c_int32),
        ("literal", StringLiteral),
    ]


class StringColumn(ctypes.Structure):
    _fields_ = [
        ("offsets", ctypes.POINTER(ctypes.c_int64)),
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("byte_length", ctypes.c_int64),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
        ("dictionary_codes", ctypes.POINTER(ctypes.c_int32)),
    ]


class BatchState(ctypes.Structure):
    pass


class StringState(ctypes.Structure):
    pass


def _u8_array(values):
    return (ctypes.c_uint8 * len(values))(*values)


def _i64_array(values):
    return (ctypes.c_int64 * len(values))(*values)


def _i32_array(values):
    return (ctypes.c_int32 * len(values))(*values)


class LibtorchStringCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_dir = tempfile.TemporaryDirectory()
        cls.library_path = cls._build_shared_library(Path(cls._build_dir.name))
        cls.library = ctypes.CDLL(str(cls.library_path))

        cls.library.tqex_string_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_string_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_backend_available.restype = ctypes.c_int32
        cls.library.tqex_string_state_create.argtypes = [
            ctypes.POINTER(StringPredicate),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(StringState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_create.restype = ctypes.c_int32
        cls.library.tqex_string_state_evaluate.argtypes = [
            ctypes.POINTER(StringState),
            ctypes.POINTER(StringColumn),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_evaluate.restype = ctypes.c_int32
        cls.library.tqex_string_state_evaluate_batch.argtypes = [
            ctypes.POINTER(StringState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_evaluate_batch.restype = ctypes.c_int32
        cls.library.tqex_string_state_evaluate_batch_append_bool_column.argtypes = [
            ctypes.POINTER(StringState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_evaluate_batch_append_bool_column.restype = ctypes.c_int32
        cls.library.tqex_string_state_destroy.argtypes = [ctypes.POINTER(StringState)]

        cls.library.tqex_batch_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(BatchState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_create.restype = ctypes.c_int32
        cls.library.tqex_batch_add_string_column.argtypes = [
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
        cls.library.tqex_batch_add_string_column.restype = ctypes.c_int32
        cls.library.tqex_batch_column_count.argtypes = [ctypes.POINTER(BatchState)]
        cls.library.tqex_batch_column_count.restype = ctypes.c_int32
        cls.library.tqex_batch_row_count.argtypes = [ctypes.POINTER(BatchState)]
        cls.library.tqex_batch_row_count.restype = ctypes.c_int64
        cls.library.tqex_batch_export_selection.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_export_selection.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

        cls.library.tqex_test_export_bool_column.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_test_export_bool_column.restype = ctypes.c_int32

    @classmethod
    def tearDownClass(cls):
        cls._build_dir.cleanup()

    @staticmethod
    def _build_shared_library(build_dir: Path) -> Path:
        helper_source = build_dir / "tqex_string_c_api_test_helper.cpp"
        helper_source.write_text(textwrap.dedent(TEST_HELPER_SOURCE), encoding="utf-8")

        output = build_dir / "libtqex_string_c_api.so"
        torch_include = include_paths()
        torch_lib = library_paths()[0]
        abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
        libraries = ["-lc10", "-ltorch_cpu", "-ltorch"]
        if torch.version.cuda is not None:
            libraries.extend(["-ltorch_cuda"])
        cmd = [
            os.environ.get("CXX", "c++"),
            "-std=c++20",
            "-O2",
            "-fPIC",
            abi_flag,
            f"-I{STRING_HEADER.parent}",
            f"-I{PROJECT_ROOT / 'native' / 'src'}",
            *(f"-I{path}" for path in torch_include),
            str(BATCH_SOURCE),
            str(STRING_SOURCE),
            str(helper_source),
            "-shared",
            "-o",
            str(output),
            f"-L{torch_lib}",
            "-Wl,-rpath," + torch_lib,
            *libraries,
        ]
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
        return output

    def _backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.library.tqex_string_backend_available(device_index, error, len(error))
        return available == 1, error.value.decode("utf-8", errors="replace")

    def _create_state(self, predicate, device_index=-1):
        state = ctypes.POINTER(StringState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_state_create(
            ctypes.byref(predicate),
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def _evaluate(self, state, offsets, bytes_buf, row_count, validity=None, dictionary_codes=None):
        column = StringColumn(
            offsets=ctypes.cast(offsets, ctypes.POINTER(ctypes.c_int64)) if offsets is not None else None,
            bytes=ctypes.cast(bytes_buf, ctypes.POINTER(ctypes.c_uint8)) if bytes_buf is not None else None,
            byte_length=0 if bytes_buf is None else len(bytes_buf),
            validity=ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None,
            dictionary_codes=(
                ctypes.cast(dictionary_codes, ctypes.POINTER(ctypes.c_int32))
                if dictionary_codes is not None
                else None
            ),
        )
        output = (ctypes.c_uint8 * row_count)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_state_evaluate(
            state,
            ctypes.byref(column),
            row_count,
            output,
            error,
            len(error),
        )
        return status, list(output), error.value.decode("utf-8", errors="replace")

    def _create_batch(self, row_count, device_index=-1):
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(row_count, device_index, ctypes.byref(batch), error, len(error))
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return batch

    def _destroy_batch(self, batch):
        if batch:
            self.library.tqex_batch_destroy(batch)

    def _add_string_column(self, batch, strings, validity=None, dictionary_codes=None):
        offsets = [0]
        flat = bytearray()
        for value in strings:
            flat.extend(value)
            offsets.append(len(flat))
        offsets_arr = _i64_array(offsets)
        bytes_arr = _u8_array(flat) if flat else None
        validity_arr = _u8_array(validity) if validity is not None else None
        dictionary_arr = _i32_array(dictionary_codes) if dictionary_codes is not None else None
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_string_column(
            batch,
            ctypes.cast(offsets_arr, ctypes.POINTER(ctypes.c_int64)),
            ctypes.cast(bytes_arr, ctypes.POINTER(ctypes.c_uint8)) if bytes_arr is not None else None,
            len(flat),
            ctypes.cast(validity_arr, ctypes.POINTER(ctypes.c_uint8)) if validity_arr is not None else None,
            ctypes.cast(dictionary_arr, ctypes.POINTER(ctypes.c_int32)) if dictionary_arr is not None else None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return slot.value

    def _export_selection(self, batch):
        row_count = self.library.tqex_batch_row_count(batch)
        row_indices = (ctypes.c_int64 * max(1, row_count))()
        row_indices_count = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_export_selection(
            batch,
            row_indices,
            len(row_indices),
            ctypes.byref(row_indices_count),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return list(row_indices[: row_indices_count.value])

    def _export_bool_column(self, batch, slot, row_count):
        values = (ctypes.c_uint8 * max(1, row_count))()
        validity = (ctypes.c_uint8 * max(1, row_count))()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_test_export_bool_column(
            batch,
            slot,
            values,
            validity,
            row_count,
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return list(values[:row_count]), list(validity[:row_count])

    def _make_predicate(
        self,
        kind,
        like_kind,
        literal: bytes,
        dictionary_code_valid=0,
        dictionary_code=0,
        negate=0,
    ):
        literal_buffer = _u8_array(literal) if literal else None
        predicate = StringPredicate(
            kind=kind,
            like_kind=like_kind,
            dictionary_code_valid=dictionary_code_valid,
            negate=negate,
            dictionary_code=dictionary_code,
            reserved2=0,
            literal=StringLiteral(
                bytes=ctypes.cast(literal_buffer, ctypes.POINTER(ctypes.c_uint8))
                if literal_buffer is not None
                else None,
                byte_length=len(literal),
            ),
        )
        return predicate, literal_buffer

    def _evaluate_strings(self, predicate, strings, validity=None, device_index=-1):
        offsets = [0]
        flat = bytearray()
        for value in strings:
            flat.extend(value)
            offsets.append(len(flat))
        offsets_arr = _i64_array(offsets)
        bytes_arr = _u8_array(flat) if flat else None
        validity_arr = _u8_array(validity) if validity is not None else None
        status, state, error = self._create_state(predicate, device_index=device_index)
        self.assertEqual(status, 0, error)
        try:
            status, output, error = self._evaluate(
                state,
                offsets_arr,
                bytes_arr,
                len(strings),
                validity=validity_arr,
            )
            self.assertEqual(status, 0, error)
            return output
        finally:
            self.library.tqex_string_state_destroy(state)

    def test_version_and_cpu_backend_health(self):
        self.assertEqual(self.library.tqex_string_c_api_version(), 5)
        self.assertEqual(self.library.tqex_batch_c_api_version(), 5)
        available, error = self._backend_available(-1)
        self.assertTrue(available, error)

    def test_ordered_like_segments_preserve_sql_percent_byte_semantics(self):
        strings = [
            b"Customer says Complaints",
            b"Complaints before Customer",
            b"CustomerComplaints",
            b"Customer only",
            b"Customer-xx-Customer-Complaints",
            b"Customer-Complaints-null",
            "Customer-\u96ea\u4eba-Complaints".encode("utf-8"),
            b"Customer\x00middle\x00Complaints",
            b"",
        ]
        validity = [1, 1, 1, 1, 1, 0, 1, 1, 1]
        predicate, predicate_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.ORDERED_SEGMENTS,
            b"%Customer%%Complaints%%%",
        )
        self.assertEqual(
            self._evaluate_strings(predicate, strings, validity=validity),
            [1, 0, 1, 0, 1, 0, 1, 1, 0],
        )
        _ = predicate_buffer

        nul_predicate, nul_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.ORDERED_SEGMENTS,
            b"%Customer\x00middle%Complaints%",
        )
        self.assertEqual(
            self._evaluate_strings(nul_predicate, strings, validity=validity),
            [0, 0, 0, 0, 0, 0, 0, 1, 0],
        )
        _ = nul_buffer

    def test_ordered_like_segments_handle_anchors_empty_all_percent_and_overlap(self):
        strings = [b"", b"a", b"aa", b"aaa", b"aaaa", b"baab", b"aabb"]
        cases = [
            (b"", [1, 0, 0, 0, 0, 0, 0]),
            (b"%%%", [1, 1, 1, 1, 1, 1, 1]),
            (b"a%", [0, 1, 1, 1, 1, 0, 1]),
            (b"%a", [0, 1, 1, 1, 1, 0, 0]),
            (b"a%a", [0, 0, 1, 1, 1, 0, 0]),
            (b"%aa%aa%", [0, 0, 0, 0, 1, 0, 0]),
            (b"%bb%aa%", [0, 0, 0, 0, 0, 0, 0]),
        ]
        for pattern, expected in cases:
            with self.subTest(pattern=pattern):
                predicate, predicate_buffer = self._make_predicate(
                    StringPredicateKind.LIKE,
                    StringLikeKind.ORDERED_SEGMENTS,
                    pattern,
                )
                self.assertEqual(self._evaluate_strings(predicate, strings), expected)
                _ = predicate_buffer

    def test_ordered_like_segments_cpu_and_cuda_parity(self):
        available, _ = self._backend_available(0)
        if not available or not torch.cuda.is_available():
            self.skipTest("CUDA backend is unavailable in this environment")
        strings = [
            b"Customer--Complaints",
            b"Complaints--Customer",
            "Customer-\u96ea\u4eba-Complaints".encode("utf-8"),
            b"Customer\x00Complaints",
            b"",
            b"Customer-null-Complaints",
        ]
        validity = [1, 1, 1, 1, 1, 0]
        predicate, predicate_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.ORDERED_SEGMENTS,
            b"%Customer%Complaints%",
            negate=1,
        )
        cpu = self._evaluate_strings(predicate, strings, validity=validity, device_index=-1)
        cuda = self._evaluate_strings(predicate, strings, validity=validity, device_index=0)
        self.assertEqual(cpu, [0, 1, 0, 0, 1, 0])
        self.assertEqual(cuda, cpu)
        _ = predicate_buffer

    def test_ordered_like_segments_long_payload_crosses_candidate_chunk(self):
        payload = b"x" * ((1 << 20) + 17) + b"Customer" + b"y" * 31 + b"Complaints"
        predicate, predicate_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.ORDERED_SEGMENTS,
            b"%Customer%Complaints%",
        )
        self.assertEqual(self._evaluate_strings(predicate, [payload, payload[:-10]]), [1, 0])
        _ = predicate_buffer

    def test_ordered_like_segments_intersect_selection_before_search(self):
        strings = [
            b"drop-" + b"x" * ((1 << 20) + 17),
            b"keep-Customer-Complaints",
            b"drop-Customer-Complaints",
            b"keep-Complaints-Customer",
            b"keep-Customer-null-Complaints",
        ]
        batch = self._create_batch(len(strings))
        try:
            slot = self._add_string_column(batch, strings, validity=[1, 1, 1, 1, 0])
            keep_predicate, keep_buffer = self._make_predicate(
                StringPredicateKind.LIKE,
                StringLikeKind.PREFIX,
                b"keep-",
            )
            ordered_predicate, ordered_buffer = self._make_predicate(
                StringPredicateKind.LIKE,
                StringLikeKind.ORDERED_SEGMENTS,
                b"%Customer%Complaints%",
            )
            status, keep_state, error = self._create_state(keep_predicate)
            self.assertEqual(status, 0, error)
            status, ordered_state, error = self._create_state(ordered_predicate)
            self.assertEqual(status, 0, error)
            try:
                error_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
                self.assertEqual(
                    self.library.tqex_string_state_evaluate_batch(
                        keep_state, batch, slot, error_buf, len(error_buf)
                    ),
                    0,
                    error_buf.value.decode("utf-8", errors="replace"),
                )
                self.assertEqual(self._export_selection(batch), [1, 3])
                self.assertEqual(
                    self.library.tqex_string_state_evaluate_batch(
                        ordered_state, batch, slot, error_buf, len(error_buf)
                    ),
                    0,
                    error_buf.value.decode("utf-8", errors="replace"),
                )
                self.assertEqual(self._export_selection(batch), [1])
            finally:
                self.library.tqex_string_state_destroy(ordered_state)
                self.library.tqex_string_state_destroy(keep_state)
                _ = keep_buffer, ordered_buffer
        finally:
            self._destroy_batch(batch)

    def test_ordered_like_segments_reject_unsupported_contracts(self):
        underscore, underscore_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.ORDERED_SEGMENTS,
            b"%Customer_Complaints%",
        )
        status, state, error = self._create_state(underscore)
        self.assertNotEqual(status, 0)
        self.assertFalse(bool(state))
        self.assertIn("'_' is unsupported", error)
        _ = underscore_buffer

        dictionary, dictionary_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.ORDERED_SEGMENTS,
            b"%Customer%Complaints%",
            dictionary_code_valid=1,
            dictionary_code=7,
        )
        status, state, error = self._create_state(dictionary)
        self.assertNotEqual(status, 0)
        self.assertFalse(bool(state))
        self.assertIn("does not support a dictionary-code fast path", error)
        _ = dictionary_buffer

        wrong_predicate, wrong_buffer = self._make_predicate(
            StringPredicateKind.EQ,
            StringLikeKind.ORDERED_SEGMENTS,
            b"Customer",
        )
        status, state, error = self._create_state(wrong_predicate)
        self.assertNotEqual(status, 0)
        self.assertFalse(bool(state))
        self.assertIn("like_kind must be zero for non-LIKE predicates", error)
        _ = wrong_buffer

    def test_resident_append_handles_empty_utf8_and_nulls(self):
        batch = self._create_batch(4)
        try:
            slot = self._add_string_column(
                batch,
                [b"", "éclair".encode("utf-8"), b"plain", "é".encode("utf-8")],
                validity=[1, 1, 0, 1],
            )
            predicate, predicate_buffer = self._make_predicate(StringPredicateKind.EQ, 0, b"")
            status, state, error = self._create_state(predicate)
            self.assertEqual(status, 0, error)
            try:
                output_slot = ctypes.c_int32(-1)
                error_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_string_state_evaluate_batch_append_bool_column(
                    state,
                    batch,
                    slot,
                    ctypes.byref(output_slot),
                    error_buf,
                    len(error_buf),
                )
                self.assertEqual(status, 0, error_buf.value.decode("utf-8", errors="replace"))
                self.assertEqual(output_slot.value, 1)
                self.assertEqual(self.library.tqex_batch_column_count(batch), 2)
                values, validity = self._export_bool_column(batch, output_slot.value, 4)
                self.assertEqual(validity, [1, 1, 0, 1])
                self.assertEqual(values, [1, 0, 0, 0])
            finally:
                self.library.tqex_string_state_destroy(state)
                _ = predicate_buffer
        finally:
            self._destroy_batch(batch)

    def test_resident_append_is_selection_independent(self):
        batch = self._create_batch(4)
        try:
            slot = self._add_string_column(
                batch,
                [b"alpha", b"", b"google", b"beta"],
                validity=[1, 1, 0, 1],
            )
            predicate, predicate_buffer = self._make_predicate(StringPredicateKind.EQ, 0, b"")
            status, state, error = self._create_state(predicate)
            self.assertEqual(status, 0, error)
            try:
                error_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_string_state_evaluate_batch(
                    state,
                    batch,
                    slot,
                    error_buf,
                    len(error_buf),
                )
                self.assertEqual(status, 0, error_buf.value.decode("utf-8", errors="replace"))
                selected_before = self._export_selection(batch)
                output_slot = ctypes.c_int32(-1)
                status = self.library.tqex_string_state_evaluate_batch_append_bool_column(
                    state,
                    batch,
                    slot,
                    ctypes.byref(output_slot),
                    error_buf,
                    len(error_buf),
                )
                self.assertEqual(status, 0, error_buf.value.decode("utf-8", errors="replace"))
                selected_after = self._export_selection(batch)
                self.assertEqual(selected_before, selected_after)
                values, validity = self._export_bool_column(batch, output_slot.value, 4)
                self.assertEqual(validity, [1, 1, 0, 1])
                self.assertEqual(values, [0, 1, 0, 0])
            finally:
                self.library.tqex_string_state_destroy(state)
                _ = predicate_buffer
        finally:
            self._destroy_batch(batch)

    def test_cpu_and_cuda_append_parity(self):
        available, _ = self._backend_available(0)
        if not available or not torch.cuda.is_available():
            self.skipTest("CUDA backend is unavailable in this environment")

        strings = [b"alpha", "éclair".encode("utf-8"), b"", b"the-google-domain"]
        validity = [1, 1, 1, 0]
        predicate, predicate_buffer = self._make_predicate(
            StringPredicateKind.LIKE, StringLikeKind.CONTAINS, "é".encode("utf-8")
        )

        def run(device_index):
            batch = self._create_batch(len(strings), device_index=device_index)
            try:
                slot = self._add_string_column(batch, strings, validity=validity)
                status, state, error = self._create_state(predicate, device_index=device_index)
                self.assertEqual(status, 0, error)
                try:
                    output_slot = ctypes.c_int32(-1)
                    error_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_string_state_evaluate_batch_append_bool_column(
                        state,
                        batch,
                        slot,
                        ctypes.byref(output_slot),
                        error_buf,
                        len(error_buf),
                    )
                    self.assertEqual(status, 0, error_buf.value.decode("utf-8", errors="replace"))
                    return output_slot.value, self._export_bool_column(batch, output_slot.value, len(strings))
                finally:
                    self.library.tqex_string_state_destroy(state)
                    _ = predicate_buffer
            finally:
                self._destroy_batch(batch)

        cpu_slot, cpu_result = run(-1)
        cuda_slot, cuda_result = run(0)
        self.assertEqual(cpu_slot, 1)
        self.assertEqual(cuda_slot, 1)
        self.assertEqual(cpu_result, cuda_result)

    def test_negated_contains_is_exact_for_empty_utf8_nul_and_null(self):
        strings = [
            b"",
            b"google",
            b"prefix-google-suffix",
            b"Google",
            b"left\x00google\x00right",
            "雪google人".encode("utf-8"),
            "雪人".encode("utf-8"),
            b"google-null",
        ]
        validity = [1, 1, 1, 1, 1, 1, 1, 0]

        def run(device_index):
            batch = self._create_batch(len(strings), device_index=device_index)
            try:
                slot = self._add_string_column(batch, strings, validity=validity)
                predicate, predicate_buffer = self._make_predicate(
                    StringPredicateKind.LIKE,
                    StringLikeKind.CONTAINS,
                    b"google",
                    negate=1,
                )
                status, state, error = self._create_state(
                    predicate, device_index=device_index
                )
                self.assertEqual(status, 0, error)
                try:
                    error_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_string_state_evaluate_batch(
                        state, batch, slot, error_buf, len(error_buf)
                    )
                    self.assertEqual(
                        status,
                        0,
                        error_buf.value.decode("utf-8", errors="replace"),
                    )
                    return self._export_selection(batch)
                finally:
                    self.library.tqex_string_state_destroy(state)
                    _ = predicate_buffer
            finally:
                self._destroy_batch(batch)

        self.assertEqual(run(-1), [0, 3, 6])
        available, _ = self._backend_available(0)
        if available and torch.cuda.is_available():
            self.assertEqual(run(0), [0, 3, 6])

    def test_contains_long_pattern_tiles_are_exact_and_cuda_matches_cpu(self):
        utf8_tail = "雪人".encode("utf-8") * 16
        pattern = b"A" * 64 + b"\x00" + utf8_tail
        near_miss = b"A" * 64 + b"\x01" + utf8_tail
        strings = [
            b"prefix-" + pattern + b"-suffix",
            b"prefix-" + near_miss + b"-suffix",
            pattern + pattern,
            b"ababa",
            b"null-" + pattern,
        ]
        validity = [1, 1, 1, 1, 0]
        predicate, predicate_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.CONTAINS,
            pattern,
        )
        cpu = self._evaluate_strings(
            predicate, strings, validity=validity, device_index=-1
        )
        self.assertEqual(cpu, [1, 0, 1, 0, 0])
        available, _ = self._backend_available(0)
        if available and torch.cuda.is_available():
            self.assertEqual(
                self._evaluate_strings(
                    predicate, strings, validity=validity, device_index=0
                ),
                cpu,
            )
        _ = predicate_buffer

    def test_contains_overlap_and_candidate_chunk_boundary(self):
        payload = b"x" * ((1 << 20) + 17) + b"ababa"
        predicate, predicate_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.CONTAINS,
            b"aba",
        )
        self.assertEqual(
            self._evaluate_strings(
                predicate,
                [payload, payload[:-1], b"aba", b"abba"],
            ),
            [1, 1, 1, 0],
        )
        _ = predicate_buffer

    def test_negated_empty_contains_rejects_every_valid_row(self):
        batch = self._create_batch(4)
        try:
            slot = self._add_string_column(
                batch,
                [b"", b"a", "雪".encode("utf-8"), b"null"],
                validity=[1, 1, 1, 0],
            )
            predicate, predicate_buffer = self._make_predicate(
                StringPredicateKind.LIKE,
                StringLikeKind.CONTAINS,
                b"",
                negate=1,
            )
            status, state, error = self._create_state(predicate)
            self.assertEqual(status, 0, error)
            try:
                error_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_string_state_evaluate_batch(
                    state, batch, slot, error_buf, len(error_buf)
                )
                self.assertEqual(
                    status,
                    0,
                    error_buf.value.decode("utf-8", errors="replace"),
                )
                self.assertEqual(self._export_selection(batch), [])
            finally:
                self.library.tqex_string_state_destroy(state)
                _ = predicate_buffer
        finally:
            self._destroy_batch(batch)

    def test_contains_intersects_existing_selection_before_candidate_generation(self):
        strings = [
            b"drop-" + b"x" * 8192,
            b"keep-google",
            b"drop-google-" + b"y" * 8192,
            b"keep-without-pattern",
        ]
        batch = self._create_batch(len(strings))
        try:
            slot = self._add_string_column(batch, strings)
            keep_predicate, keep_buffer = self._make_predicate(
                StringPredicateKind.LIKE,
                StringLikeKind.PREFIX,
                b"keep-",
            )
            status, keep_state, error = self._create_state(keep_predicate)
            self.assertEqual(status, 0, error)
            contains_predicate, contains_buffer = self._make_predicate(
                StringPredicateKind.LIKE,
                StringLikeKind.CONTAINS,
                b"google",
            )
            status, contains_state, error = self._create_state(contains_predicate)
            self.assertEqual(status, 0, error)
            try:
                error_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
                self.assertEqual(
                    self.library.tqex_string_state_evaluate_batch(
                        keep_state, batch, slot, error_buf, len(error_buf)
                    ),
                    0,
                    error_buf.value.decode("utf-8", errors="replace"),
                )
                self.assertEqual(self._export_selection(batch), [1, 3])
                self.assertEqual(
                    self.library.tqex_string_state_evaluate_batch(
                        contains_state, batch, slot, error_buf, len(error_buf)
                    ),
                    0,
                    error_buf.value.decode("utf-8", errors="replace"),
                )
                self.assertEqual(self._export_selection(batch), [1])
            finally:
                self.library.tqex_string_state_destroy(contains_state)
                self.library.tqex_string_state_destroy(keep_state)
                _ = keep_buffer, contains_buffer
        finally:
            self._destroy_batch(batch)

    def test_contains_source_uses_bounded_candidate_pattern_matrix(self):
        source = STRING_SOURCE.read_text(encoding="utf-8")
        contains_region = source.split("at::Tensor EvaluateContains", 1)[1].split(
            "at::Tensor CompareAtPositions", 1
        )[0]
        self.assertIn("kContainsCandidateChunk = 1LL << 20", contains_region)
        self.assertIn("kContainsMatrixElementCap = 8LL << 20", contains_region)
        self.assertIn("kContainsPatternByteChunk = 64", contains_region)
        self.assertIn("candidate_starts.unsqueeze(1)", contains_region)
        self.assertIn("pattern_offsets", contains_region)
        self.assertIn(".all(1)", contains_region)
        self.assertIn(
            "pattern_offset += kContainsPatternByteChunk", contains_region
        )
        self.assertNotIn("++pattern_offset", contains_region)
        header = STRING_HEADER.read_text(encoding="utf-8")
        self.assertIn("ESCAPE/ILIKE/collation", header)

    def test_invalid_inputs_are_rejected(self):
        bad_predicate, bad_buffer = self._make_predicate(99, 0, b"")
        status, state, error = self._create_state(bad_predicate)
        self.assertNotEqual(status, 0)
        self.assertIn("unsupported string predicate kind", error)
        self.assertFalse(bool(state))
        _ = bad_buffer

        missing_literal = StringPredicate(
            kind=StringPredicateKind.EQ,
            like_kind=0,
            dictionary_code_valid=0,
            negate=0,
            dictionary_code=0,
            reserved2=0,
            literal=StringLiteral(bytes=None, byte_length=1),
        )
        status, state, error = self._create_state(missing_literal)
        self.assertNotEqual(status, 0)
        self.assertIn("literal bytes must not be null", error)

        invalid_negate, invalid_negate_buffer = self._make_predicate(
            StringPredicateKind.LIKE,
            StringLikeKind.CONTAINS,
            b"x",
            negate=2,
        )
        status, state, error = self._create_state(invalid_negate)
        self.assertNotEqual(status, 0)
        self.assertIn("negate must be 0 or 1", error)
        self.assertFalse(bool(state))
        _ = invalid_negate_buffer

        batch = self._create_batch(2)
        try:
            _ = self._add_string_column(batch, [b"ab", b"cd"], validity=[1, 1])
            valid_predicate, valid_buffer = self._make_predicate(StringPredicateKind.EQ, 0, b"ab")
            status, state, error = self._create_state(valid_predicate)
            self.assertEqual(status, 0, error)
            try:
                error_buf = ctypes.create_string_buffer(ERROR_CAPACITY)
                output_slot = ctypes.c_int32(-1)
                status = self.library.tqex_string_state_evaluate_batch_append_bool_column(
                    state,
                    batch,
                    -1,
                    ctypes.byref(output_slot),
                    error_buf,
                    len(error_buf),
                )
                self.assertNotEqual(status, 0)
                self.assertIn(
                    "resident string column slot is out of range",
                    error_buf.value.decode("utf-8", errors="replace"),
                )
            finally:
                self.library.tqex_string_state_destroy(state)
                _ = valid_buffer
        finally:
            self._destroy_batch(batch)


if __name__ == "__main__":
    unittest.main()
