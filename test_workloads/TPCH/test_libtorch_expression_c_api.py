import ctypes
import math
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb

try:
    import torch
    from torch.utils.cpp_extension import include_paths, library_paths
except ImportError:  # pragma: no cover - test environment without torch
    torch = None
    include_paths = None
    library_paths = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = PROJECT_ROOT / "native" / "src" / "tqex_expression_c_api.cpp"
BATCH_SOURCE_FILE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
AGGREGATE_SOURCE_FILE = PROJECT_ROOT / "native" / "src" / "tqex_aggregate_c_api.cpp"
FILTER_SOURCE_FILE = PROJECT_ROOT / "native" / "src" / "tqex_filter_c_api.cpp"
HEADER_FILE = PROJECT_ROOT / "native" / "include" / "tqex_expression_c_api.h"
AGGREGATE_HEADER_FILE = PROJECT_ROOT / "native" / "include" / "tqex_aggregate_c_api.h"
FILTER_HEADER_FILE = PROJECT_ROOT / "native" / "include" / "tqex_filter_c_api.h"
BATCH_HEADER_FILE = PROJECT_ROOT / "native" / "include" / "tqex_batch_c_api.h"
ERROR_CAPACITY = 256

SCALAR_BOOL = 1
SCALAR_INT32 = 2
SCALAR_INT64 = 3
SCALAR_FLOAT32 = 4
SCALAR_FLOAT64 = 5
SCALAR_DATE = 6
SCALAR_TIMESTAMP = 7

BATCH_SCALAR_INT32 = 1
BATCH_SCALAR_INT64 = 2
BATCH_SCALAR_BOOL = 5
BATCH_SCALAR_STRING = 6

OP_COLUMN = 1
OP_CONSTANT = 2
OP_ADD = 3
OP_SUBTRACT = 4
OP_MULTIPLY = 5
OP_DIVIDE = 6
OP_EQUAL = 7
OP_NOT_EQUAL = 8
OP_LESS_THAN = 9
OP_LESS_THAN_OR_EQUAL = 10
OP_GREATER_THAN = 11
OP_GREATER_THAN_OR_EQUAL = 12
OP_AND = 13
OP_OR = 14
OP_NOT = 15
OP_CAST = 16
OP_CASE_WHEN = 17
OP_EXTRACT_YEAR = 18
OP_DATE_TRUNC_MINUTE = 19
OP_EXTRACT_MINUTE = 20
OP_DECIMAL_ADD = 21
OP_DECIMAL_SUBTRACT = 22
OP_DECIMAL_MULTIPLY = 23
OP_REFERENCE = 24

AGGREGATE_KIND_MIN = 4
AGGREGATE_KIND_COUNT_VALUE = 2
AGGREGATE_SCALAR_INT32 = 1
AGGREGATE_SCALAR_INT64 = 2
AGGREGATE_SCALAR_DATE = 5
AGGREGATE_SCALAR_TIMESTAMP = 6
AGGREGATE_VALUE_KIND_INT64 = 1

FILTER_CLAUSE_COMPARE = 1
FILTER_COMPARE_EQ = 1
FILTER_SCALAR_INT32 = 1

CTYPE_BY_SCALAR = {
    SCALAR_BOOL: ctypes.c_uint8,
    SCALAR_INT32: ctypes.c_int32,
    SCALAR_INT64: ctypes.c_int64,
    SCALAR_FLOAT32: ctypes.c_float,
    SCALAR_FLOAT64: ctypes.c_double,
    SCALAR_DATE: ctypes.c_int32,
    SCALAR_TIMESTAMP: ctypes.c_int64,
}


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


class ExpressionColumnView(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("values", ctypes.c_void_p),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
    ]


class ExpressionOutputView(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("values", ctypes.c_void_p),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
    ]


class AggregateSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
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


class BatchState(ctypes.Structure):
    pass


def _error_message(error_buffer):
    return error_buffer.value.decode("utf-8", errors="replace")


def _make_instruction(opcode, result_type, input_index=0, is_null=0, int64_value=0, double_value=0.0):
    return ExpressionInstruction(
        opcode=opcode,
        result_type=result_type,
        input_index=input_index,
        is_null=is_null,
        int64_value=int64_value,
        double_value=double_value,
    )


def _make_output_spec(offset, count, result_type):
    return ExpressionOutputSpec(offset, count, result_type, 0)


def _decimal_metadata(width, scale):
    return (width << 32) | scale


def _to_ctypes_values(scalar_type, values):
    ctype = CTYPE_BY_SCALAR[scalar_type]
    if scalar_type in (SCALAR_FLOAT32, SCALAR_FLOAT64):
        return (ctype * len(values))(*[float(value) for value in values])
    return (ctype * len(values))(*values)


def _to_ctypes_validity(values):
    return (ctypes.c_uint8 * len(values))(*[1 if value else 0 for value in values])


def _read_values(buffer, scalar_type):
    if scalar_type == SCALAR_FLOAT32:
        return [float(value) for value in buffer]
    if scalar_type == SCALAR_FLOAT64:
        return [float(value) for value in buffer]
    return [int(value) for value in buffer]


def _read_validity(buffer):
    return [int(value) for value in buffer]


def _days_since_epoch(value: date) -> int:
    return value.toordinal() - date(1970, 1, 1).toordinal()


def _micros_since_epoch(value: datetime) -> int:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    delta = value - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (
        delta.days * 24 * 60 * 60 * 1_000_000
        + delta.seconds * 1_000_000
        + delta.microseconds
    )


class ExpressionCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest("PyTorch is required to build and load the C ABI test library")
        cls.library_path = cls._build_library()
        cls.library = ctypes.CDLL(str(cls.library_path), mode=getattr(ctypes, "RTLD_GLOBAL", None) or 0)
        cls._configure_ctypes()

    @classmethod
    def _build_library(cls):
        build_dir = Path(tempfile.gettempdir()) / "tqex_expression_c_api_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
        library_path = build_dir / f"libtqex_expression_c_api{suffix}"

        source_mtime = max(
            SOURCE_FILE.stat().st_mtime_ns,
            BATCH_SOURCE_FILE.stat().st_mtime_ns,
            AGGREGATE_SOURCE_FILE.stat().st_mtime_ns,
            FILTER_SOURCE_FILE.stat().st_mtime_ns,
            HEADER_FILE.stat().st_mtime_ns,
            BATCH_HEADER_FILE.stat().st_mtime_ns,
            AGGREGATE_HEADER_FILE.stat().st_mtime_ns,
            FILTER_HEADER_FILE.stat().st_mtime_ns,
        )
        if library_path.exists() and library_path.stat().st_mtime_ns >= source_mtime:
            return library_path

        torch_include_dirs = include_paths()
        torch_library_dirs = library_paths()
        if not torch_include_dirs or not torch_library_dirs:
            raise unittest.SkipTest("Torch include/library paths are unavailable")

        compiler = os.environ.get("CXX", "c++")
        command = [
            compiler,
            "-shared",
            "-fPIC",
            "-O2",
            "-std=c++17",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            "-I",
            str(PROJECT_ROOT / "native" / "include"),
        ]
        for include_dir in torch_include_dirs:
            command.extend(["-I", include_dir])
        lib_dir = Path(torch_library_dirs[0])
        command.extend(
            [
                str(BATCH_SOURCE_FILE),
                str(AGGREGATE_SOURCE_FILE),
                str(FILTER_SOURCE_FILE),
                str(SOURCE_FILE),
                "-o",
                str(library_path),
                "-Wl,-rpath," + str(lib_dir),
                "-Wl,--no-as-needed",
            ]
        )
        for lib_name in ("torch", "torch_cpu", "c10", "torch_global_deps"):
            candidate = lib_dir / f"lib{lib_name}.so"
            if candidate.exists():
                command.extend(["-L", str(lib_dir), "-l", lib_name])
        if torch.cuda.is_available():
            for lib_name in ("torch_cuda", "c10_cuda", "torch_cuda_linalg", "torch_nvshmem"):
                candidate = lib_dir / f"lib{lib_name}.so"
                if candidate.exists():
                    command.extend(["-l", lib_name])

        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise AssertionError(
                "failed to build tqex_expression_c_api shared library\n"
                f"command: {' '.join(command)}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        return library_path

    @classmethod
    def _configure_ctypes(cls):
        cls.library.tqex_expression_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_expression_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_expression_backend_available.restype = ctypes.c_int32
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
        cls.library.tqex_expression_program_evaluate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ExpressionColumnView),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ExpressionOutputView),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_expression_program_evaluate.restype = ctypes.c_int32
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

        cls.library.tqex_batch_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_create.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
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
        cls.library.tqex_batch_column_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_column_count.restype = ctypes.c_int32
        cls.library.tqex_batch_row_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_row_count.restype = ctypes.c_int64

        cls.library.tqex_aggregate_c_api_version.restype = ctypes.c_uint32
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

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_backend_available(device_index, error, len(error))
        return status, _error_message(error)

    def create_program(self, instructions, outputs):
        instruction_array = (ExpressionInstruction * len(instructions))(*instructions)
        output_array = (ExpressionOutputSpec * len(outputs))(*outputs)
        program = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_program_create(
            instruction_array,
            len(instructions),
            output_array,
            len(outputs),
            ctypes.byref(program),
            error,
            len(error),
        )
        return status, program, _error_message(error)

    def evaluate_program(self, program, inputs, outputs, row_count, device_index=-1):
        input_array = None if not inputs else (ExpressionColumnView * len(inputs))(*inputs)
        output_array = (ExpressionOutputView * len(outputs))(*outputs)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_program_evaluate(
            program,
            input_array,
            len(inputs),
            row_count,
            device_index,
            output_array,
            len(outputs),
            error,
            len(error),
        )
        return status, _error_message(error)

    def destroy_program(self, program):
        if program:
            self.library.tqex_expression_program_destroy(program)

    def create_batch(self, row_count, device_index=-1):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(row_count, device_index, ctypes.byref(batch), error, len(error))
        return status, batch, _error_message(error)

    def destroy_batch(self, batch):
        if batch:
            self.library.tqex_batch_destroy(batch)

    def add_batch_column(self, batch, scalar_type, values, validity=None):
        ctype = {
            BATCH_SCALAR_INT32: ctypes.c_int32,
            BATCH_SCALAR_INT64: ctypes.c_int64,
            BATCH_SCALAR_BOOL: ctypes.c_uint8,
        }[scalar_type]
        value_buffer = (ctype * len(values))(*values)
        validity_buffer = None if validity is None else _to_ctypes_validity(validity)
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(value_buffer, ctypes.c_void_p),
            scalar_type,
            validity_buffer,
            ctypes.byref(slot),
            error,
            len(error),
        )
        return status, slot.value, _error_message(error)

    def add_batch_string_column(self, batch, values, validity=None):
        offsets = [0]
        payload = bytearray()
        for value in values:
            encoded = value if isinstance(value, bytes) else value.encode("utf-8")
            payload.extend(encoded)
            offsets.append(len(payload))
        offset_buffer = (ctypes.c_int64 * len(offsets))(*offsets)
        byte_buffer = (
            (ctypes.c_uint8 * len(payload))(*payload) if payload else None
        )
        validity_buffer = None if validity is None else _to_ctypes_validity(validity)
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_string_column(
            batch,
            offset_buffer,
            byte_buffer,
            len(payload),
            validity_buffer,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        return status, slot.value, _error_message(error)

    def apply_int32_selection(self, batch, selector_slot, device_index=-1):
        selected_value = ctypes.c_int32(1)
        clause = FilterClause(
            FILTER_CLAUSE_COMPARE,
            0,
            FILTER_COMPARE_EQ,
            FILTER_SCALAR_INT32,
            ctypes.cast(ctypes.pointer(selected_value), ctypes.c_void_p),
            None,
            0,
            -1,
            -1,
        )
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_filter_state_create(
            ctypes.byref(clause),
            1,
            0,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, _error_message(error))
        try:
            slots = (ctypes.c_int32 * 1)(selector_slot)
            status = self.library.tqex_filter_state_evaluate_batch(
                state, batch, slots, 1, error, len(error)
            )
            self.assertEqual(status, 0, _error_message(error))
        finally:
            self.library.tqex_filter_state_destroy(state)

    def create_aggregate(self, specs, device_index=-1):
        spec_array = (AggregateSpec * len(specs))(*specs)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_aggregate_state_create(
            spec_array, len(specs), device_index, ctypes.byref(state), error, len(error)
        )
        return status, state, _error_message(error)

    def destroy_aggregate(self, state):
        if state:
            self.library.tqex_aggregate_state_destroy(state)

    def update_aggregate_batch(self, state, input_index, batch, column_slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_aggregate_state_update_batch(
            state, input_index, batch, column_slot, error, len(error)
        )
        return status, _error_message(error)

    def finalize_aggregate(self, state, result_count):
        results = (AggregateResult * result_count)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_aggregate_state_finalize(
            state, results, result_count, error, len(error)
        )
        return status, results, _error_message(error)

    def make_input_view(self, scalar_type, values, validity=None):
        value_buffer = _to_ctypes_values(scalar_type, values)
        validity_buffer = None if validity is None else _to_ctypes_validity(validity)
        view = ExpressionColumnView(
            scalar_type=scalar_type,
            values=ctypes.cast(value_buffer, ctypes.c_void_p),
            validity=None if validity_buffer is None else ctypes.cast(validity_buffer, ctypes.POINTER(ctypes.c_uint8)),
        )
        return view, value_buffer, validity_buffer

    def make_output_view(self, scalar_type, row_count):
        value_buffer = (CTYPE_BY_SCALAR[scalar_type] * row_count)()
        validity_buffer = (ctypes.c_uint8 * row_count)()
        view = ExpressionOutputView(
            scalar_type=scalar_type,
            values=ctypes.cast(value_buffer, ctypes.c_void_p),
            validity=ctypes.cast(validity_buffer, ctypes.POINTER(ctypes.c_uint8)),
        )
        return view, value_buffer, validity_buffer

    def assert_program_error(self, instructions, outputs, expected_fragment):
        status, program, error = self.create_program(instructions, outputs)
        self.assertNotEqual(status, 0)
        self.assertFalse(program.value)
        self.assertIn(expected_fragment, error)

    def assert_resident_selection_masks_checked_overflow(self, device_index):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT32, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=3),
            _make_instruction(OP_SUBTRACT, SCALAR_INT32),
        ]
        status, program, error = self.create_program(
            instructions, [_make_output_spec(0, 3, SCALAR_INT32)]
        )
        self.assertEqual(status, 0, error)
        try:
            for select_overflow, should_succeed in ((0, True), (1, False)):
                status, batch, error = self.create_batch(2, device_index=device_index)
                self.assertEqual(status, 0, error)
                try:
                    status, input_slot, error = self.add_batch_column(
                        batch,
                        BATCH_SCALAR_INT32,
                        [10, -(2**31)],
                        [1, 1],
                    )
                    self.assertEqual(status, 0, error)
                    status, selector_slot, error = self.add_batch_column(
                        batch,
                        BATCH_SCALAR_INT32,
                        [1, select_overflow],
                        [1, 1],
                    )
                    self.assertEqual(status, 0, error)
                    self.apply_int32_selection(
                        batch, selector_slot, device_index=device_index
                    )
                    input_slots = (ctypes.c_int32 * 1)(input_slot)
                    output_slots = (ctypes.c_int32 * 1)(-1)
                    error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_expression_program_evaluate_batch(
                        program,
                        batch,
                        input_slots,
                        1,
                        output_slots,
                        1,
                        error_buffer,
                        len(error_buffer),
                    )
                    if should_succeed:
                        self.assertEqual(status, 0, _error_message(error_buffer))
                    else:
                        self.assertNotEqual(status, 0)
                        self.assertIn(
                            "INT32 arithmetic overflow",
                            _error_message(error_buffer),
                        )
                finally:
                    self.destroy_batch(batch)
        finally:
            self.destroy_program(program)

    def assert_integer_division_overflow_semantics(self, device_index):
        cases = (
            (SCALAR_INT32, BATCH_SCALAR_INT32, -(2**31)),
            (SCALAR_INT64, BATCH_SCALAR_INT64, -(2**63)),
        )
        for expression_type, batch_type, minimum in cases:
            with self.subTest(expression_type=expression_type, device=device_index):
                instructions = [
                    _make_instruction(OP_COLUMN, expression_type, input_index=0),
                    _make_instruction(OP_COLUMN, expression_type, input_index=1),
                    _make_instruction(OP_DIVIDE, expression_type),
                ]
                status, program, error = self.create_program(
                    instructions,
                    [_make_output_spec(0, 3, expression_type)],
                )
                self.assertEqual(status, 0, error)
                try:
                    numerator, _, _ = self.make_input_view(
                        expression_type, [minimum]
                    )
                    denominator, _, _ = self.make_input_view(
                        expression_type, [-1]
                    )
                    output = self.make_output_view(expression_type, 1)
                    status, error = self.evaluate_program(
                        program,
                        [numerator, denominator],
                        [output[0]],
                        1,
                        device_index=device_index,
                    )
                    self.assertNotEqual(status, 0)
                    self.assertIn("integer division overflow", error)

                    null_numerator, _, _ = self.make_input_view(
                        expression_type, [minimum], [0]
                    )
                    null_output = self.make_output_view(expression_type, 1)
                    status, error = self.evaluate_program(
                        program,
                        [null_numerator, denominator],
                        [null_output[0]],
                        1,
                        device_index=device_index,
                    )
                    self.assertEqual(status, 0, error)
                    self.assertEqual(_read_validity(null_output[2]), [0])

                    for select_overflow, should_succeed in ((0, True), (1, False)):
                        status, batch, error = self.create_batch(
                            2, device_index=device_index
                        )
                        self.assertEqual(status, 0, error)
                        try:
                            status, numerator_slot, error = self.add_batch_column(
                                batch, batch_type, [10, minimum], [1, 1]
                            )
                            self.assertEqual(status, 0, error)
                            status, denominator_slot, error = self.add_batch_column(
                                batch, batch_type, [2, -1], [1, 1]
                            )
                            self.assertEqual(status, 0, error)
                            status, selector_slot, error = self.add_batch_column(
                                batch,
                                BATCH_SCALAR_INT32,
                                [1, select_overflow],
                                [1, 1],
                            )
                            self.assertEqual(status, 0, error)
                            self.apply_int32_selection(
                                batch, selector_slot, device_index=device_index
                            )
                            input_slots = (ctypes.c_int32 * 2)(
                                numerator_slot, denominator_slot
                            )
                            output_slots = (ctypes.c_int32 * 1)(-1)
                            error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                            status = self.library.tqex_expression_program_evaluate_batch(
                                program,
                                batch,
                                input_slots,
                                2,
                                output_slots,
                                1,
                                error_buffer,
                                len(error_buffer),
                            )
                            if should_succeed:
                                self.assertEqual(
                                    status, 0, _error_message(error_buffer)
                                )
                            else:
                                self.assertNotEqual(status, 0)
                                self.assertIn(
                                    "integer division overflow",
                                    _error_message(error_buffer),
                                )
                        finally:
                            self.destroy_batch(batch)
                finally:
                    self.destroy_program(program)

    def assert_int64_binary_overflow_semantics(self, device_index):
        minimum = -(2**63)
        maximum = 2**63 - 1
        cases = (
            (OP_ADD, [(maximum, 1), (minimum, -1)], (5, 2)),
            (OP_SUBTRACT, [(minimum, 1), (maximum, -1)], (5, 2)),
            (OP_MULTIPLY, [(maximum, 2), (minimum, -1)], (5, 2)),
        )
        for opcode, overflow_pairs, safe_pair in cases:
            with self.subTest(opcode=opcode, device=device_index):
                instructions = [
                    _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
                    _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
                    _make_instruction(opcode, SCALAR_INT64),
                ]
                status, program, error = self.create_program(
                    instructions, [_make_output_spec(0, 3, SCALAR_INT64)]
                )
                self.assertEqual(status, 0, error)
                try:
                    left_values = [pair[0] for pair in overflow_pairs]
                    right_values = [pair[1] for pair in overflow_pairs]
                    left_view, left_buffer, left_validity = self.make_input_view(
                        SCALAR_INT64, left_values
                    )
                    right_view, right_buffer, right_validity = self.make_input_view(
                        SCALAR_INT64, right_values
                    )
                    output = self.make_output_view(SCALAR_INT64, len(overflow_pairs))
                    status, error = self.evaluate_program(
                        program,
                        [left_view, right_view],
                        [output[0]],
                        len(overflow_pairs),
                        device_index=device_index,
                    )
                    self.assertNotEqual(status, 0)
                    self.assertIn("INT64 arithmetic overflow", error)

                    null_left, null_left_buffer, null_left_validity = self.make_input_view(
                        SCALAR_INT64, left_values, [0] * len(left_values)
                    )
                    null_output = self.make_output_view(
                        SCALAR_INT64, len(overflow_pairs)
                    )
                    status, error = self.evaluate_program(
                        program,
                        [null_left, right_view],
                        [null_output[0]],
                        len(overflow_pairs),
                        device_index=device_index,
                    )
                    self.assertEqual(status, 0, error)
                    self.assertEqual(
                        _read_validity(null_output[2]), [0] * len(overflow_pairs)
                    )

                    for select_overflow, should_succeed in ((0, True), (1, False)):
                        status, batch, error = self.create_batch(
                            2, device_index=device_index
                        )
                        self.assertEqual(status, 0, error)
                        try:
                            status, left_slot, error = self.add_batch_column(
                                batch,
                                BATCH_SCALAR_INT64,
                                [safe_pair[0], overflow_pairs[0][0]],
                                [1, 1],
                            )
                            self.assertEqual(status, 0, error)
                            status, right_slot, error = self.add_batch_column(
                                batch,
                                BATCH_SCALAR_INT64,
                                [safe_pair[1], overflow_pairs[0][1]],
                                [1, 1],
                            )
                            self.assertEqual(status, 0, error)
                            status, selector_slot, error = self.add_batch_column(
                                batch,
                                BATCH_SCALAR_INT32,
                                [1, select_overflow],
                                [1, 1],
                            )
                            self.assertEqual(status, 0, error)
                            self.apply_int32_selection(
                                batch, selector_slot, device_index=device_index
                            )
                            input_slots = (ctypes.c_int32 * 2)(
                                left_slot, right_slot
                            )
                            output_slots = (ctypes.c_int32 * 1)(-1)
                            error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                            status = self.library.tqex_expression_program_evaluate_batch(
                                program,
                                batch,
                                input_slots,
                                2,
                                output_slots,
                                1,
                                error_buffer,
                                len(error_buffer),
                            )
                            if should_succeed:
                                self.assertEqual(
                                    status, 0, _error_message(error_buffer)
                                )
                            else:
                                self.assertNotEqual(status, 0)
                                self.assertIn(
                                    "INT64 arithmetic overflow",
                                    _error_message(error_buffer),
                                )
                        finally:
                            self.destroy_batch(batch)
                finally:
                    self.destroy_program(program)

    def assert_decimal_q1_chain(self, device_index):
        discounted = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=100),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(
                OP_DECIMAL_SUBTRACT,
                SCALAR_INT64,
                int64_value=_decimal_metadata(16, 2),
            ),
            _make_instruction(
                OP_DECIMAL_MULTIPLY,
                SCALAR_INT64,
                int64_value=_decimal_metadata(18, 4),
            ),
        ]
        charge = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=100),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(
                OP_DECIMAL_SUBTRACT,
                SCALAR_INT64,
                int64_value=_decimal_metadata(16, 2),
            ),
            _make_instruction(
                OP_DECIMAL_MULTIPLY,
                SCALAR_INT64,
                int64_value=_decimal_metadata(18, 4),
            ),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=100),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=2),
            _make_instruction(
                OP_DECIMAL_ADD,
                SCALAR_INT64,
                int64_value=_decimal_metadata(16, 2),
            ),
            _make_instruction(
                OP_DECIMAL_MULTIPLY,
                SCALAR_INT64,
                int64_value=_decimal_metadata(18, 6),
            ),
        ]
        instructions = discounted + charge
        outputs = [
            _make_output_spec(0, len(discounted), SCALAR_INT64),
            _make_output_spec(len(discounted), len(charge), SCALAR_INT64),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        try:
            price, price_values, price_validity = self.make_input_view(
                SCALAR_INT64, [10_000, 25_050, -10_000, 50_000]
            )
            discount, discount_values, discount_validity = self.make_input_view(
                SCALAR_INT64, [5, 7, 10, 5], [1, 1, 1, 0]
            )
            tax, tax_values, tax_validity = self.make_input_view(
                SCALAR_INT64, [8, 2, 5, 1]
            )
            discounted_output = self.make_output_view(SCALAR_INT64, 4)
            charge_output = self.make_output_view(SCALAR_INT64, 4)
            status, error = self.evaluate_program(
                program,
                [price, discount, tax],
                [discounted_output[0], charge_output[0]],
                4,
                device_index=device_index,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                _read_values(discounted_output[1], SCALAR_INT64),
                [950_000, 2_329_650, -900_000, 0],
            )
            self.assertEqual(
                _read_values(charge_output[1], SCALAR_INT64),
                [102_600_000, 237_624_300, -94_500_000, 0],
            )
            self.assertEqual(_read_validity(discounted_output[2]), [1, 1, 1, 0])
            self.assertEqual(_read_validity(charge_output[2]), [1, 1, 1, 0])
        finally:
            self.destroy_program(program)

    def assert_decimal_boundaries_and_selection(self, device_index):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(
                OP_DECIMAL_ADD,
                SCALAR_INT64,
                int64_value=_decimal_metadata(3, 0),
            ),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=2),
            _make_instruction(
                OP_DECIMAL_SUBTRACT,
                SCALAR_INT64,
                int64_value=_decimal_metadata(3, 0),
            ),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=3),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=4),
            _make_instruction(
                OP_DECIMAL_MULTIPLY,
                SCALAR_INT64,
                int64_value=_decimal_metadata(6, 0),
            ),
        ]
        outputs = [
            _make_output_spec(0, 3, SCALAR_INT64),
            _make_output_spec(3, 3, SCALAR_INT64),
            _make_output_spec(6, 3, SCALAR_INT64),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        try:
            input_owners = [
                self.make_input_view(SCALAR_INT64, [500, -500]),
                self.make_input_view(SCALAR_INT64, [499, -499]),
                self.make_input_view(SCALAR_INT64, [-499, 499]),
                self.make_input_view(SCALAR_INT64, [999, -999]),
                self.make_input_view(SCALAR_INT64, [999, 999]),
            ]
            inputs = [owner[0] for owner in input_owners]
            output_views = [self.make_output_view(SCALAR_INT64, 2) for _ in outputs]
            status, error = self.evaluate_program(
                program,
                inputs,
                [output[0] for output in output_views],
                2,
                device_index=device_index,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(_read_values(output_views[0][1], SCALAR_INT64), [999, -999])
            self.assertEqual(_read_values(output_views[1][1], SCALAR_INT64), [999, -999])
            self.assertEqual(
                _read_values(output_views[2][1], SCALAR_INT64),
                [998_001, -998_001],
            )
        finally:
            self.destroy_program(program)

        overflow_cases = (
            (OP_DECIMAL_ADD, 3, 0, 500, 500, "DECIMAL(3,0)"),
            (OP_DECIMAL_SUBTRACT, 3, 0, -500, 500, "DECIMAL(3,0)"),
            (OP_DECIMAL_MULTIPLY, 6, 0, 1_000, 1_000, "DECIMAL(6,0)"),
            (
                OP_DECIMAL_MULTIPLY,
                18,
                0,
                2**63 - 1,
                2,
                "INT64 arithmetic overflow",
            ),
        )
        for opcode, width, scale, lhs, rhs, expected_error in overflow_cases:
            with self.subTest(
                decimal_opcode=opcode, device=device_index, overflow=expected_error
            ):
                case_instructions = [
                    _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
                    _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
                    _make_instruction(
                        opcode,
                        SCALAR_INT64,
                        int64_value=_decimal_metadata(width, scale),
                    ),
                ]
                status, case_program, error = self.create_program(
                    case_instructions,
                    [_make_output_spec(0, 3, SCALAR_INT64)],
                )
                self.assertEqual(status, 0, error)
                try:
                    left, left_values, left_validity = self.make_input_view(
                        SCALAR_INT64, [lhs]
                    )
                    right, right_values, right_validity = self.make_input_view(
                        SCALAR_INT64, [rhs]
                    )
                    output = self.make_output_view(SCALAR_INT64, 1)
                    status, error = self.evaluate_program(
                        case_program,
                        [left, right],
                        [output[0]],
                        1,
                        device_index=device_index,
                    )
                    self.assertNotEqual(status, 0)
                    self.assertIn(expected_error, error)
                finally:
                    self.destroy_program(case_program)

        overflow_instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(
                OP_DECIMAL_ADD,
                SCALAR_INT64,
                int64_value=_decimal_metadata(3, 0),
            ),
        ]
        status, program, error = self.create_program(
            overflow_instructions,
            [_make_output_spec(0, 3, SCALAR_INT64)],
        )
        self.assertEqual(status, 0, error)
        try:
            left, left_values, left_validity = self.make_input_view(
                SCALAR_INT64, [500]
            )
            right, right_values, right_validity = self.make_input_view(
                SCALAR_INT64, [500]
            )
            output = self.make_output_view(SCALAR_INT64, 1)
            status, error = self.evaluate_program(
                program, [left, right], [output[0]], 1,
                device_index=device_index,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("DECIMAL(3,0) arithmetic overflow", error)

            null_left, null_left_values, null_left_validity = self.make_input_view(
                SCALAR_INT64, [500], [0]
            )
            null_output = self.make_output_view(SCALAR_INT64, 1)
            status, error = self.evaluate_program(
                program, [null_left, right], [null_output[0]], 1,
                device_index=device_index,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(_read_values(null_output[1], SCALAR_INT64), [0])
            self.assertEqual(_read_validity(null_output[2]), [0])

            for select_overflow, should_succeed in ((0, True), (1, False)):
                status, batch, error = self.create_batch(
                    2, device_index=device_index
                )
                self.assertEqual(status, 0, error)
                try:
                    status, left_slot, error = self.add_batch_column(
                        batch, BATCH_SCALAR_INT64, [400, 500], [1, 1]
                    )
                    self.assertEqual(status, 0, error)
                    status, right_slot, error = self.add_batch_column(
                        batch, BATCH_SCALAR_INT64, [500, 500], [1, 1]
                    )
                    self.assertEqual(status, 0, error)
                    status, selector_slot, error = self.add_batch_column(
                        batch,
                        BATCH_SCALAR_INT32,
                        [1, select_overflow],
                        [1, 1],
                    )
                    self.assertEqual(status, 0, error)
                    self.apply_int32_selection(
                        batch, selector_slot, device_index=device_index
                    )
                    input_slots = (ctypes.c_int32 * 2)(left_slot, right_slot)
                    output_slots = (ctypes.c_int32 * 1)(-1)
                    error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_expression_program_evaluate_batch(
                        program,
                        batch,
                        input_slots,
                        2,
                        output_slots,
                        1,
                        error_buffer,
                        len(error_buffer),
                    )
                    if should_succeed:
                        self.assertEqual(status, 0, _error_message(error_buffer))
                        aggregate_spec = [
                            AggregateSpec(
                                AGGREGATE_KIND_MIN,
                                AGGREGATE_SCALAR_INT64,
                                0,
                            )
                        ]
                        create_status, aggregate, aggregate_error = (
                            self.create_aggregate(
                                aggregate_spec, device_index=device_index
                            )
                        )
                        self.assertEqual(create_status, 0, aggregate_error)
                        try:
                            update_status, update_error = (
                                self.update_aggregate_batch(
                                    aggregate,
                                    0,
                                    batch,
                                    output_slots[0],
                                )
                            )
                            self.assertEqual(update_status, 0, update_error)
                            finalize_status, results, finalize_error = (
                                self.finalize_aggregate(aggregate, 1)
                            )
                            self.assertEqual(finalize_status, 0, finalize_error)
                            self.assertEqual(results[0].int64_value, 900)
                        finally:
                            self.destroy_aggregate(aggregate)
                    else:
                        self.assertNotEqual(status, 0)
                        self.assertIn(
                            "DECIMAL(3,0) arithmetic overflow",
                            _error_message(error_buffer),
                        )
                finally:
                    self.destroy_batch(batch)
        finally:
            self.destroy_program(program)

    def assert_resident_extract_minute_selection(self, device_index):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=0),
            _make_instruction(OP_EXTRACT_MINUTE, SCALAR_INT64),
        ]
        status, program, error = self.create_program(
            instructions, [_make_output_spec(0, 2, SCALAR_INT64)]
        )
        self.assertEqual(status, 0, error)
        status, batch, error = self.create_batch(4, device_index=device_index)
        self.assertEqual(status, 0, error)
        try:
            infinity = 2**63 - 1
            status, timestamp_slot, error = self.add_batch_column(
                batch,
                BATCH_SCALAR_INT64,
                [-1, 61_234_567, infinity, -60_000_000],
                [1, 1, 1, 0],
            )
            self.assertEqual(status, 0, error)
            status, selector_slot, error = self.add_batch_column(
                batch, BATCH_SCALAR_INT32, [0, 1, 1, 1], [1, 1, 1, 1]
            )
            self.assertEqual(status, 0, error)
            self.apply_int32_selection(
                batch, selector_slot, device_index=device_index
            )
            input_slots = (ctypes.c_int32 * 1)(timestamp_slot)
            output_slots = (ctypes.c_int32 * 1)(-1)
            error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_expression_program_evaluate_batch(
                program,
                batch,
                input_slots,
                1,
                output_slots,
                1,
                error_buffer,
                len(error_buffer),
            )
            self.assertEqual(status, 0, _error_message(error_buffer))
            specs = [
                AggregateSpec(
                    AGGREGATE_KIND_COUNT_VALUE,
                    AGGREGATE_SCALAR_INT64,
                    0,
                ),
                AggregateSpec(AGGREGATE_KIND_MIN, AGGREGATE_SCALAR_INT64, 0),
            ]
            status, aggregate_state, error = self.create_aggregate(
                specs, device_index=device_index
            )
            self.assertEqual(status, 0, error)
            try:
                status, error = self.update_aggregate_batch(
                    aggregate_state, 0, batch, output_slots[0]
                )
                self.assertEqual(status, 0, error)
                status, results, error = self.finalize_aggregate(
                    aggregate_state, len(specs)
                )
                self.assertEqual(status, 0, error)
                self.assertEqual(results[0].int64_value, 1)
                self.assertEqual(results[1].int64_value, 1)
            finally:
                self.destroy_aggregate(aggregate_state)
        finally:
            self.destroy_batch(batch)
            self.destroy_program(program)

    def test_version_and_cpu_backend(self):
        self.assertEqual(self.library.tqex_expression_c_api_version(), 6)
        status, error = self.backend_available(-1)
        self.assertEqual(status, 1, error)
        self.assertEqual(error, "")

    def test_cpu_exact_decimal_q1_projection_chain(self):
        self.assert_decimal_q1_chain(-1)

    def test_cpu_reference_reuses_exact_decimal_q1_intermediate(self):
        discounted = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=100),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(
                OP_DECIMAL_SUBTRACT,
                SCALAR_INT64,
                int64_value=_decimal_metadata(16, 2),
            ),
            _make_instruction(
                OP_DECIMAL_MULTIPLY,
                SCALAR_INT64,
                int64_value=_decimal_metadata(18, 4),
            ),
        ]
        charge = [
            _make_instruction(OP_REFERENCE, SCALAR_INT64, input_index=4),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=100),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=2),
            _make_instruction(
                OP_DECIMAL_ADD,
                SCALAR_INT64,
                int64_value=_decimal_metadata(16, 2),
            ),
            _make_instruction(
                OP_DECIMAL_MULTIPLY,
                SCALAR_INT64,
                int64_value=_decimal_metadata(18, 6),
            ),
        ]
        instructions = discounted + charge
        outputs = [
            _make_output_spec(0, len(discounted), SCALAR_INT64),
            _make_output_spec(len(discounted), len(charge), SCALAR_INT64),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        price, _, _ = self.make_input_view(
            SCALAR_INT64, [10_000, 25_050, -10_000, 50_000]
        )
        discount, _, _ = self.make_input_view(
            SCALAR_INT64, [5, 7, 10, 5], [1, 1, 1, 0]
        )
        tax, _, _ = self.make_input_view(SCALAR_INT64, [8, 2, 5, 1])
        discounted_output = self.make_output_view(SCALAR_INT64, 4)
        charge_output = self.make_output_view(SCALAR_INT64, 4)
        status, error = self.evaluate_program(
            program,
            [price, discount, tax],
            [discounted_output[0], charge_output[0]],
            4,
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(
            _read_values(discounted_output[1], SCALAR_INT64),
            [950_000, 2_329_650, -900_000, 0],
        )
        self.assertEqual(
            _read_values(charge_output[1], SCALAR_INT64),
            [102_600_000, 237_624_300, -94_500_000, 0],
        )
        self.assertEqual(_read_validity(discounted_output[2]), [1, 1, 1, 0])
        self.assertEqual(_read_validity(charge_output[2]), [1, 1, 1, 0])

    def test_cpu_reference_resident_batch_reuses_prior_tensor(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=10),
            _make_instruction(OP_ADD, SCALAR_INT64),
            _make_instruction(OP_REFERENCE, SCALAR_INT64, input_index=2),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=2),
            _make_instruction(OP_MULTIPLY, SCALAR_INT64),
        ]
        outputs = [
            _make_output_spec(0, 3, SCALAR_INT64),
            _make_output_spec(3, 3, SCALAR_INT64),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)
        status, batch, error = self.create_batch(3)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_batch, batch)
        status, input_slot, error = self.add_batch_column(
            batch, BATCH_SCALAR_INT64, [5, 8, 11], [1, 0, 1]
        )
        self.assertEqual(status, 0, error)
        input_slots = (ctypes.c_int32 * 1)(input_slot)
        output_slots = (ctypes.c_int32 * 2)(-1, -1)
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_program_evaluate_batch(
            program,
            batch,
            input_slots,
            1,
            output_slots,
            2,
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, _error_message(error_buffer))
        specs = [
            AggregateSpec(AGGREGATE_KIND_MIN, AGGREGATE_SCALAR_INT64, 0),
            AggregateSpec(AGGREGATE_KIND_MIN, AGGREGATE_SCALAR_INT64, 1),
        ]
        status, aggregate, error = self.create_aggregate(specs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_aggregate, aggregate)
        for index, slot in enumerate(output_slots):
            status, error = self.update_aggregate_batch(
                aggregate, index, batch, slot
            )
            self.assertEqual(status, 0, error)
        status, results, error = self.finalize_aggregate(aggregate, 2)
        self.assertEqual(status, 0, error)
        self.assertEqual(results[0].int64_value, 15)
        self.assertEqual(results[1].int64_value, 30)

    def test_reference_program_rejects_forward_and_mismatched_targets(self):
        self.assert_program_error(
            [
                _make_instruction(OP_REFERENCE, SCALAR_INT64, input_index=1),
                _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=1),
            ],
            [_make_output_spec(0, 1, SCALAR_INT64)],
            "precede",
        )
        self.assert_program_error(
            [
                _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=1),
                _make_instruction(OP_REFERENCE, SCALAR_INT64, input_index=0),
            ],
            [_make_output_spec(1, 1, SCALAR_INT64)],
            "type",
        )
        self.assert_program_error(
            [
                _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=1),
                _make_instruction(OP_REFERENCE, SCALAR_INT64, input_index=0),
            ],
            [_make_output_spec(1, 1, SCALAR_INT64)],
            "not available",
        )

    def test_cpu_decimal_boundaries_nulls_and_resident_selection(self):
        self.assert_decimal_boundaries_and_selection(-1)

    def test_decimal_program_rejects_malformed_metadata_and_carriers(self):
        for metadata, expected in (
            (_decimal_metadata(0, 0), "width"),
            (_decimal_metadata(19, 0), "width"),
            (_decimal_metadata(3, 4), "scale"),
            (-1, "width"),
        ):
            with self.subTest(metadata=metadata):
                self.assert_program_error(
                    [
                        _make_instruction(
                            OP_CONSTANT, SCALAR_INT64, int64_value=1
                        ),
                        _make_instruction(
                            OP_CONSTANT, SCALAR_INT64, int64_value=1
                        ),
                        _make_instruction(
                            OP_DECIMAL_ADD,
                            SCALAR_INT64,
                            int64_value=metadata,
                        ),
                    ],
                    [_make_output_spec(0, 3, SCALAR_INT64)],
                    expected,
                )

        self.assert_program_error(
            [
                _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=1),
                _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=1),
                _make_instruction(
                    OP_DECIMAL_ADD,
                    SCALAR_INT32,
                    int64_value=_decimal_metadata(3, 0),
                ),
            ],
            [_make_output_spec(0, 3, SCALAR_INT32)],
            "INT64 physical carrier",
        )
        self.assert_program_error(
            [
                _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=1),
                _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=1),
                _make_instruction(
                    OP_DECIMAL_MULTIPLY,
                    SCALAR_INT64,
                    int64_value=_decimal_metadata(6, 0),
                ),
            ],
            [_make_output_spec(0, 3, SCALAR_INT64)],
            "matching INT64 physical carriers",
        )
        self.assert_program_error(
            [
                _make_instruction(
                    OP_DECIMAL_SUBTRACT,
                    SCALAR_INT64,
                    int64_value=_decimal_metadata(3, 0),
                )
            ],
            [_make_output_spec(0, 1, SCALAR_INT64)],
            "underflow",
        )

    def test_cpu_arithmetic_and_null_propagation(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=10),
            _make_instruction(OP_ADD, SCALAR_INT64),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=2),
            _make_instruction(OP_SUBTRACT, SCALAR_INT64),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=2),
            _make_instruction(OP_MULTIPLY, SCALAR_INT64),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT64, int64_value=2),
            _make_instruction(OP_DIVIDE, SCALAR_INT64),
        ]
        outputs = [
            _make_output_spec(0, 3, SCALAR_INT64),
            _make_output_spec(3, 3, SCALAR_INT64),
            _make_output_spec(6, 3, SCALAR_INT64),
            _make_output_spec(9, 3, SCALAR_INT64),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        input_view, input_values, input_validity = self.make_input_view(
            SCALAR_INT64,
            [5, 8, 11],
            [1, 0, 1],
        )
        output_views = [self.make_output_view(SCALAR_INT64, 3) for _ in outputs]
        output_view_array = (ExpressionOutputView * len(output_views))(*[view for view, _, _ in output_views])
        input_array = (ExpressionColumnView * 1)(input_view)
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_program_evaluate(
            program,
            input_array,
            1,
            3,
            -1,
            output_view_array,
            len(output_views),
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, _error_message(error_buffer))
        expected_values = [
            [15, 0, 21],
            [3, 0, 9],
            [10, 0, 22],
            [2, 0, 5],
        ]
        for index, (view, values_buffer, validity_buffer) in enumerate(output_views):
            with self.subTest(output=index):
                self.assertEqual(_read_values(values_buffer, SCALAR_INT64), expected_values[index])
                self.assertEqual(_read_validity(validity_buffer), [1, 0, 1])

    def test_int32_subtract_is_checked_and_ignores_null_payload_overflow(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT32, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=1),
            _make_instruction(OP_SUBTRACT, SCALAR_INT32),
        ]
        outputs = [_make_output_spec(0, 3, SCALAR_INT32)]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        safe_input, _, _ = self.make_input_view(
            SCALAR_INT32, [-(2**31) + 1, 0, 2**31 - 1]
        )
        safe_output = self.make_output_view(SCALAR_INT32, 3)
        status, error = self.evaluate_program(
            program, [safe_input], [safe_output[0]], 3
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(
            _read_values(safe_output[1], SCALAR_INT32),
            [-(2**31), -1, 2**31 - 2],
        )
        self.assertEqual(_read_validity(safe_output[2]), [1, 1, 1])

        overflow_input, _, _ = self.make_input_view(SCALAR_INT32, [-(2**31)])
        overflow_output = self.make_output_view(SCALAR_INT32, 1)
        status, error = self.evaluate_program(
            program, [overflow_input], [overflow_output[0]], 1
        )
        self.assertNotEqual(status, 0)
        self.assertIn("INT32 arithmetic overflow", error)

        null_input, _, _ = self.make_input_view(
            SCALAR_INT32, [-(2**31)], [0]
        )
        null_output = self.make_output_view(SCALAR_INT32, 1)
        status, error = self.evaluate_program(
            program, [null_input], [null_output[0]], 1
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(null_output[1], SCALAR_INT32), [0])
        self.assertEqual(_read_validity(null_output[2]), [0])

    def test_resident_selection_masks_unselected_int32_overflow(self):
        self.assert_resident_selection_masks_checked_overflow(-1)

    def test_int64_add_subtract_multiply_are_checked(self):
        self.assert_int64_binary_overflow_semantics(-1)

    def test_cpu_comparisons_and_boolean_null_semantics(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(OP_EQUAL, SCALAR_BOOL),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(OP_NOT_EQUAL, SCALAR_BOOL),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(OP_LESS_THAN, SCALAR_BOOL),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(OP_GREATER_THAN_OR_EQUAL, SCALAR_BOOL),
            _make_instruction(OP_COLUMN, SCALAR_BOOL, input_index=2),
            _make_instruction(OP_COLUMN, SCALAR_BOOL, input_index=3),
            _make_instruction(OP_AND, SCALAR_BOOL),
            _make_instruction(OP_COLUMN, SCALAR_BOOL, input_index=2),
            _make_instruction(OP_COLUMN, SCALAR_BOOL, input_index=3),
            _make_instruction(OP_OR, SCALAR_BOOL),
            _make_instruction(OP_COLUMN, SCALAR_BOOL, input_index=2),
            _make_instruction(OP_NOT, SCALAR_BOOL),
        ]
        outputs = [
            _make_output_spec(0, 3, SCALAR_BOOL),
            _make_output_spec(3, 3, SCALAR_BOOL),
            _make_output_spec(6, 3, SCALAR_BOOL),
            _make_output_spec(9, 3, SCALAR_BOOL),
            _make_output_spec(12, 3, SCALAR_BOOL),
            _make_output_spec(15, 3, SCALAR_BOOL),
            _make_output_spec(18, 2, SCALAR_BOOL),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        col0_view, col0_values, col0_validity = self.make_input_view(SCALAR_INT64, [1, 2, 3], [1, 0, 1])
        col1_view, col1_values, col1_validity = self.make_input_view(SCALAR_INT64, [1, 4, 2], [1, 1, 1])
        bool_left_view, bool_left_values, bool_left_validity = self.make_input_view(
            SCALAR_BOOL,
            [1, 1, 0],
            [1, 1, 0],
        )
        bool_right_view, bool_right_values, bool_right_validity = self.make_input_view(
            SCALAR_BOOL,
            [1, 0, 1],
            [1, 0, 1],
        )
        input_views = [col0_view, col1_view, bool_left_view, bool_right_view]
        input_array = (ExpressionColumnView * len(input_views))(*input_views)
        output_views = [self.make_output_view(SCALAR_BOOL, 3) for _ in outputs]
        output_array = (ExpressionOutputView * len(output_views))(*[view for view, _, _ in output_views])
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_program_evaluate(
            program,
            input_array,
            len(input_views),
            3,
            -1,
            output_array,
            len(output_views),
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, _error_message(error_buffer))

        expected = [
            ([1, 0, 0], [1, 0, 1]),
            ([0, 0, 1], [1, 0, 1]),
            ([0, 0, 0], [1, 0, 1]),
            ([1, 0, 1], [1, 0, 1]),
            ([1, 0, 0], [1, 0, 0]),
            ([1, 1, 1], [1, 1, 1]),
            ([0, 0, 0], [1, 1, 0]),
        ]
        for index, (view, values_buffer, validity_buffer) in enumerate(output_views):
            with self.subTest(output=index):
                self.assertEqual(_read_values(values_buffer, SCALAR_BOOL), expected[index][0])
                self.assertEqual(_read_validity(validity_buffer), expected[index][1])

    def test_cpu_casts_case_when_and_null_constant(self):
        cast_instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT32, input_index=0),
            _make_instruction(OP_CAST, SCALAR_INT64),
            _make_instruction(OP_CAST, SCALAR_FLOAT64),
        ]
        cast_outputs = [_make_output_spec(0, 3, SCALAR_FLOAT64)]
        status, cast_program, error = self.create_program(cast_instructions, cast_outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, cast_program)

        case_instructions = [
            _make_instruction(OP_COLUMN, SCALAR_BOOL, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=10),
            _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=20),
            _make_instruction(OP_CASE_WHEN, SCALAR_INT32),
        ]
        case_outputs = [_make_output_spec(0, 4, SCALAR_INT32)]
        status, case_program, error = self.create_program(case_instructions, case_outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, case_program)

        null_constant_instructions = [_make_instruction(OP_CONSTANT, SCALAR_FLOAT64, is_null=1, double_value=99.0)]
        null_constant_outputs = [_make_output_spec(0, 1, SCALAR_FLOAT64)]
        status, null_program, error = self.create_program(null_constant_instructions, null_constant_outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, null_program)

        cast_input_view, _, _ = self.make_input_view(SCALAR_INT32, [1, -2, 7])
        cast_output = self.make_output_view(SCALAR_FLOAT64, 3)
        status, error = self.evaluate_program(cast_program, [cast_input_view], [cast_output[0]], 3)
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(cast_output[1], SCALAR_FLOAT64), [1.0, -2.0, 7.0])
        self.assertEqual(_read_validity(cast_output[2]), [1, 1, 1])

        case_input_view, _, _ = self.make_input_view(SCALAR_BOOL, [1, 0, 1, 0], [1, 1, 0, 0])
        case_output = self.make_output_view(SCALAR_INT32, 4)
        status, error = self.evaluate_program(case_program, [case_input_view], [case_output[0]], 4)
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(case_output[1], SCALAR_INT32), [10, 20, 20, 20])
        self.assertEqual(_read_validity(case_output[2]), [1, 1, 1, 1])

        null_output = self.make_output_view(SCALAR_FLOAT64, 3)
        status, error = self.evaluate_program(null_program, [], [null_output[0]], 3)
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(null_output[1], SCALAR_FLOAT64), [0.0, 0.0, 0.0])
        self.assertEqual(_read_validity(null_output[2]), [0, 0, 0])

    def test_integer_divide_by_zero_is_rejected_as_null(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            _make_instruction(OP_DIVIDE, SCALAR_INT64),
        ]
        outputs = [_make_output_spec(0, 3, SCALAR_INT64)]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        numerator_view, _, _ = self.make_input_view(SCALAR_INT64, [10, 11, 12])
        denominator_view, _, _ = self.make_input_view(SCALAR_INT64, [2, 0, -3])
        output = self.make_output_view(SCALAR_INT64, 3)
        status, error = self.evaluate_program(program, [numerator_view, denominator_view], [output[0]], 3)
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(output[1], SCALAR_INT64), [5, 0, -4])
        self.assertEqual(_read_validity(output[2]), [1, 0, 1])

    def test_integer_division_min_by_minus_one_is_checked(self):
        self.assert_integer_division_overflow_semantics(-1)

    def test_cpu_temporal_leafs_and_ops(self):
        leaf_instructions = [
            _make_instruction(OP_CONSTANT, SCALAR_DATE, int64_value=_days_since_epoch(date(1969, 12, 31))),
            _make_instruction(
                OP_CONSTANT,
                SCALAR_TIMESTAMP,
                int64_value=_micros_since_epoch(datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=timezone.utc)),
            ),
        ]
        leaf_outputs = [
            _make_output_spec(0, 1, SCALAR_DATE),
            _make_output_spec(1, 1, SCALAR_TIMESTAMP),
        ]
        status, program, error = self.create_program(leaf_instructions, leaf_outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        leaf_date_output = self.make_output_view(SCALAR_DATE, 3)
        leaf_timestamp_output = self.make_output_view(SCALAR_TIMESTAMP, 3)
        status, error = self.evaluate_program(program, [], [leaf_date_output[0], leaf_timestamp_output[0]], 3)
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(leaf_date_output[1], SCALAR_DATE), [-1, -1, -1])
        self.assertEqual(_read_validity(leaf_date_output[2]), [1, 1, 1])
        self.assertEqual(
            _read_values(leaf_timestamp_output[1], SCALAR_TIMESTAMP),
            [
                _micros_since_epoch(datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=timezone.utc)),
                _micros_since_epoch(datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=timezone.utc)),
                _micros_since_epoch(datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=timezone.utc)),
            ],
        )
        self.assertEqual(_read_validity(leaf_timestamp_output[2]), [1, 1, 1])

        op_instructions = [
            _make_instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
        ]
        op_outputs = [
            _make_output_spec(0, 2, SCALAR_INT32),
            _make_output_spec(2, 2, SCALAR_TIMESTAMP),
        ]
        status, op_program, error = self.create_program(op_instructions, op_outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, op_program)

        date_input_view, _, _ = self.make_input_view(
            SCALAR_DATE,
            [
                _days_since_epoch(date(1969, 12, 31)),
                _days_since_epoch(date(1970, 1, 1)),
                _days_since_epoch(date(2024, 2, 29)),
            ],
        )
        timestamp_input_view, _, _ = self.make_input_view(
            SCALAR_TIMESTAMP,
            [
                -1,
                61_234_567,
                _micros_since_epoch(datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=timezone.utc)),
            ],
        )
        op_year_output = self.make_output_view(SCALAR_INT32, 3)
        op_trunc_output = self.make_output_view(SCALAR_TIMESTAMP, 3)
        status, error = self.evaluate_program(
            op_program,
            [date_input_view, timestamp_input_view],
            [op_year_output[0], op_trunc_output[0]],
            3,
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(op_year_output[1], SCALAR_INT32), [1969, 1970, 2024])
        self.assertEqual(_read_validity(op_year_output[2]), [1, 1, 1])
        self.assertEqual(
            _read_values(op_trunc_output[1], SCALAR_TIMESTAMP),
            [
                -60_000_000,
                60_000_000,
                _micros_since_epoch(datetime(2024, 2, 29, 12, 34, 0, tzinfo=timezone.utc)),
            ],
        )
        self.assertEqual(_read_validity(op_trunc_output[2]), [1, 1, 1])

    def test_date_trunc_minute_preserves_infinities_and_nulls(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=0),
            _make_instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
        ]
        outputs = [_make_output_spec(0, 2, SCALAR_TIMESTAMP)]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        infinity = 2**63 - 1
        input_view, _, _ = self.make_input_view(
            SCALAR_TIMESTAMP,
            [-1, infinity, -infinity, 123_456_789],
            [1, 1, 1, 0],
        )
        output = self.make_output_view(SCALAR_TIMESTAMP, 4)
        status, error = self.evaluate_program(
            program, [input_view], [output[0]], 4
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(
            _read_values(output[1], SCALAR_TIMESTAMP),
            [-60_000_000, infinity, -infinity, 0],
        )
        self.assertEqual(_read_validity(output[2]), [1, 1, 1, 0])

    def test_extract_minute_matches_duckdb_for_negative_epoch_and_boundaries(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=0),
            _make_instruction(OP_EXTRACT_MINUTE, SCALAR_INT64),
        ]
        outputs = [_make_output_spec(0, 2, SCALAR_INT64)]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        finite_values = [
            -3_600_000_001,
            -3_600_000_000,
            -3_599_999_999,
            -60_000_001,
            -60_000_000,
            -1,
            0,
            59_999_999,
            60_000_000,
            59 * 60_000_000,
            60 * 60_000_000,
        ]
        oracle = duckdb.connect(config={"threads": 1})
        try:
            self.assertEqual(
                oracle.execute(
                    "SELECT typeof(extract(minute FROM TIMESTAMP '1970-01-01'))"
                ).fetchone()[0],
                "BIGINT",
            )
            expected_finite = [
                int(
                    oracle.execute(
                        "SELECT extract(minute FROM make_timestamp(?))", [value]
                    ).fetchone()[0]
                )
                for value in finite_values
            ]
        finally:
            oracle.close()
        infinity = 2**63 - 1
        values = [*finite_values, infinity, -infinity, 123_456_789]
        validity = [1] * (len(finite_values) + 2) + [0]
        input_view, input_buffer, input_validity = self.make_input_view(
            SCALAR_TIMESTAMP, values, validity
        )
        output = self.make_output_view(SCALAR_INT64, len(values))
        status, error = self.evaluate_program(
            program, [input_view], [output[0]], len(values)
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(
            _read_values(output[1], SCALAR_INT64),
            [*expected_finite, 0, 0, 0],
        )
        self.assertEqual(
            _read_validity(output[2]),
            [1] * len(finite_values) + [0, 0, 0],
        )

    def test_resident_extract_minute_respects_selection_and_physical_carrier(self):
        self.assert_resident_extract_minute_selection(-1)

    def test_extract_year_returns_null_for_temporal_infinities(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
        ]
        outputs = [
            _make_output_spec(0, 2, SCALAR_INT32),
            _make_output_spec(2, 2, SCALAR_INT32),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)
        date_infinity = 2**31 - 1
        timestamp_infinity = 2**63 - 1
        date_view, date_values, date_validity = self.make_input_view(
            SCALAR_DATE,
            [0, date_infinity, -date_infinity, 123],
            [1, 1, 1, 0],
        )
        timestamp_view, timestamp_values, timestamp_validity = self.make_input_view(
            SCALAR_TIMESTAMP,
            [0, timestamp_infinity, -timestamp_infinity, 123_456_789],
            [1, 1, 1, 0],
        )
        date_output = self.make_output_view(SCALAR_INT32, 4)
        timestamp_output = self.make_output_view(SCALAR_INT32, 4)
        status, error = self.evaluate_program(
            program,
            [date_view, timestamp_view],
            [date_output[0], timestamp_output[0]],
            4,
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(date_output[1], SCALAR_INT32), [1970, 0, 0, 0])
        self.assertEqual(_read_validity(date_output[2]), [1, 0, 0, 0])
        self.assertEqual(
            _read_values(timestamp_output[1], SCALAR_INT32), [1970, 0, 0, 0]
        )
        self.assertEqual(_read_validity(timestamp_output[2]), [1, 0, 0, 0])

    def test_resident_temporal_inputs_accept_physical_batch_carriers(self):
        row_count = 4
        status, batch, error = self.create_batch(row_count)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_batch, batch)

        date_values = [
            _days_since_epoch(date(1969, 12, 31)),
            _days_since_epoch(date(1970, 1, 1)),
            _days_since_epoch(date(2024, 2, 29)),
            0,
        ]
        status, date_slot, error = self.add_batch_column(
            batch, BATCH_SCALAR_INT32, date_values, [1, 1, 1, 0]
        )
        self.assertEqual(status, 0, error)
        timestamp_values = [
            -1,
            61_234_567,
            _micros_since_epoch(
                datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=timezone.utc)
            ),
            123_456_789,
        ]
        status, timestamp_slot, error = self.add_batch_column(
            batch, BATCH_SCALAR_INT64, timestamp_values, [1, 1, 1, 0]
        )
        self.assertEqual(status, 0, error)

        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_EXTRACT_MINUTE, SCALAR_INT64),
        ]
        outputs = [
            _make_output_spec(0, 2, SCALAR_INT32),
            _make_output_spec(2, 2, SCALAR_TIMESTAMP),
            _make_output_spec(4, 2, SCALAR_INT32),
            _make_output_spec(6, 2, SCALAR_INT64),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        input_slots = (ctypes.c_int32 * 2)(date_slot, timestamp_slot)
        output_slots = (ctypes.c_int32 * 4)()
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_program_evaluate_batch(
            program,
            batch,
            input_slots,
            len(input_slots),
            output_slots,
            len(output_slots),
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, _error_message(error_buffer))

        aggregate_specs = [
            AggregateSpec(
                kind=AGGREGATE_KIND_MIN,
                scalar_type=AGGREGATE_SCALAR_INT32,
                input_index=0,
            ),
            AggregateSpec(
                kind=AGGREGATE_KIND_MIN,
                scalar_type=AGGREGATE_SCALAR_TIMESTAMP,
                input_index=1,
            ),
            AggregateSpec(
                kind=AGGREGATE_KIND_MIN,
                scalar_type=AGGREGATE_SCALAR_INT64,
                input_index=2,
            ),
        ]
        status, aggregate_state, error = self.create_aggregate(aggregate_specs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_aggregate, aggregate_state)
        status, error = self.update_aggregate_batch(
            aggregate_state, 0, batch, output_slots[0]
        )
        self.assertEqual(status, 0, error)
        status, error = self.update_aggregate_batch(
            aggregate_state, 1, batch, output_slots[1]
        )
        self.assertEqual(status, 0, error)
        status, error = self.update_aggregate_batch(
            aggregate_state, 2, batch, output_slots[3]
        )
        self.assertEqual(status, 0, error)
        status, results, error = self.finalize_aggregate(aggregate_state, 3)
        self.assertEqual(status, 0, error)
        self.assertEqual(results[0].int64_value, 1969)
        self.assertEqual(results[1].int64_value, -60_000_000)
        self.assertEqual(results[2].int64_value, 1)

    def test_temporal_resident_consumers_reject_bool_and_string_tags(self):
        status, batch, error = self.create_batch(2)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_batch, batch)
        status, bool_slot, error = self.add_batch_column(
            batch, BATCH_SCALAR_BOOL, [0, 1], [1, 1]
        )
        self.assertEqual(status, 0, error)
        status, string_slot, error = self.add_batch_string_column(
            batch, ["1970-01-01", "infinity"], [1, 1]
        )
        self.assertEqual(status, 0, error)

        date_program_instructions = [
            _make_instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
        ]
        status, date_program, error = self.create_program(
            date_program_instructions,
            [_make_output_spec(0, 2, SCALAR_INT32)],
        )
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, date_program)
        timestamp_program_instructions = [
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=0),
            _make_instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
        ]
        status, timestamp_program, error = self.create_program(
            timestamp_program_instructions,
            [_make_output_spec(0, 2, SCALAR_TIMESTAMP)],
        )
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, timestamp_program)

        output_slots = (ctypes.c_int32 * 1)()
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        bool_slots = (ctypes.c_int32 * 1)(bool_slot)
        status = self.library.tqex_expression_program_evaluate_batch(
            date_program,
            batch,
            bool_slots,
            1,
            output_slots,
            1,
            error_buffer,
            len(error_buffer),
        )
        self.assertNotEqual(status, 0)
        self.assertIn("resident expression input", _error_message(error_buffer))

        string_slots = (ctypes.c_int32 * 1)(string_slot)
        status = self.library.tqex_expression_program_evaluate_batch(
            timestamp_program,
            batch,
            string_slots,
            1,
            output_slots,
            1,
            error_buffer,
            len(error_buffer),
        )
        self.assertNotEqual(status, 0)
        self.assertIn("resident expression input", _error_message(error_buffer))

        for scalar_type, column_slot in (
            (AGGREGATE_SCALAR_DATE, bool_slot),
            (AGGREGATE_SCALAR_TIMESTAMP, string_slot),
        ):
            aggregate_spec = AggregateSpec(
                AGGREGATE_KIND_MIN, scalar_type, 0
            )
            status, aggregate_state, error = self.create_aggregate([aggregate_spec])
            self.assertEqual(status, 0, error)
            try:
                status, error = self.update_aggregate_batch(
                    aggregate_state, 0, batch, column_slot
                )
                self.assertNotEqual(status, 0)
                self.assertIn("scalar type", error)
            finally:
                self.destroy_aggregate(aggregate_state)

    def test_resident_batch_temporal_roundtrip(self):
        row_count = 3
        status, batch, error = self.create_batch(row_count)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_batch, batch)

        leaf_instructions = [
            _make_instruction(OP_CONSTANT, SCALAR_DATE, int64_value=_days_since_epoch(date(1969, 12, 31))),
            _make_instruction(
                OP_CONSTANT,
                SCALAR_TIMESTAMP,
                int64_value=_micros_since_epoch(datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=timezone.utc)),
            ),
        ]
        leaf_outputs = [
            _make_output_spec(0, 1, SCALAR_DATE),
            _make_output_spec(1, 1, SCALAR_TIMESTAMP),
        ]
        status, leaf_program, error = self.create_program(leaf_instructions, leaf_outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, leaf_program)

        output_slots = (ctypes.c_int32 * 2)()
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_expression_program_evaluate_batch(
            leaf_program,
            batch,
            None,
            0,
            output_slots,
            len(output_slots),
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, _error_message(error_buffer))
        date_slot, timestamp_slot = int(output_slots[0]), int(output_slots[1])
        self.assertEqual((date_slot, timestamp_slot), (0, 1))

        op_instructions = [
            _make_instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
        ]
        op_outputs = [
            _make_output_spec(0, 2, SCALAR_INT32),
            _make_output_spec(2, 2, SCALAR_TIMESTAMP),
        ]
        status, op_program, error = self.create_program(op_instructions, op_outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, op_program)

        op_output_slots = (ctypes.c_int32 * 2)()
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        input_slots = (ctypes.c_int32 * 2)(date_slot, timestamp_slot)
        status = self.library.tqex_expression_program_evaluate_batch(
            op_program,
            batch,
            input_slots,
            len(input_slots),
            op_output_slots,
            len(op_output_slots),
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, _error_message(error_buffer))
        year_slot, truncated_slot = int(op_output_slots[0]), int(op_output_slots[1])
        self.assertEqual((year_slot, truncated_slot), (2, 3))

        aggregate_specs = [
            AggregateSpec(kind=AGGREGATE_KIND_MIN, scalar_type=AGGREGATE_SCALAR_INT32, input_index=0),
            AggregateSpec(kind=AGGREGATE_KIND_MIN, scalar_type=AGGREGATE_SCALAR_TIMESTAMP, input_index=1),
        ]
        status, aggregate_state, error = self.create_aggregate(aggregate_specs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_aggregate, aggregate_state)

        status, error = self.update_aggregate_batch(aggregate_state, 0, batch, year_slot)
        self.assertEqual(status, 0, error)
        status, error = self.update_aggregate_batch(aggregate_state, 1, batch, truncated_slot)
        self.assertEqual(status, 0, error)
        status, results, error = self.finalize_aggregate(aggregate_state, 2)
        self.assertEqual(status, 0, error)
        self.assertEqual(results[0].is_null, 0)
        self.assertEqual(results[0].value_kind, AGGREGATE_VALUE_KIND_INT64)
        self.assertEqual(results[0].int64_value, 1969)
        self.assertEqual(results[1].is_null, 0)
        self.assertEqual(results[1].value_kind, AGGREGATE_VALUE_KIND_INT64)
        self.assertEqual(
            results[1].int64_value,
            _micros_since_epoch(datetime(2024, 2, 29, 12, 34, 0, tzinfo=timezone.utc)),
        )

    def test_malformed_programs_fail_cleanly(self):
        self.assert_program_error(
            [_make_instruction(OP_ADD, SCALAR_INT64)],
            [_make_output_spec(0, 1, SCALAR_INT64)],
            "underflow",
        )
        self.assert_program_error(
            [
                _make_instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
                _make_instruction(OP_COLUMN, SCALAR_FLOAT64, input_index=0),
            ],
            [
                _make_output_spec(0, 1, SCALAR_INT64),
                _make_output_spec(1, 1, SCALAR_FLOAT64),
            ],
            "mismatch",
        )
        self.assert_program_error(
            [
                _make_instruction(OP_COLUMN, SCALAR_INT32, input_index=0),
                _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            ],
            [_make_output_spec(0, 2, SCALAR_INT32)],
            "DATE or TIMESTAMP",
        )
        self.assert_program_error(
            [
                _make_instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
                _make_instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
            ],
            [_make_output_spec(0, 2, SCALAR_TIMESTAMP)],
            "TIMESTAMP operand and result",
        )
        self.assert_program_error(
            [
                _make_instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
                _make_instruction(OP_EXTRACT_MINUTE, SCALAR_INT64),
            ],
            [_make_output_spec(0, 2, SCALAR_INT64)],
            "TIMESTAMP operand",
        )
        self.assert_program_error(
            [
                _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=0),
                _make_instruction(OP_EXTRACT_MINUTE, SCALAR_INT32),
            ],
            [_make_output_spec(0, 2, SCALAR_INT32)],
            "INT64 result",
        )
        self.assert_program_error(
            [_make_instruction(OP_EXTRACT_MINUTE, SCALAR_INT64)],
            [_make_output_spec(0, 1, SCALAR_INT64)],
            "underflow",
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_temporal_ops(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            _make_instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            _make_instruction(OP_EXTRACT_MINUTE, SCALAR_INT64),
        ]
        outputs = [
            _make_output_spec(0, 2, SCALAR_INT32),
            _make_output_spec(2, 2, SCALAR_TIMESTAMP),
            _make_output_spec(4, 2, SCALAR_INT32),
            _make_output_spec(6, 2, SCALAR_INT64),
        ]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        date_infinity = 2**31 - 1
        date_input_view, date_input_values, date_input_validity = self.make_input_view(
            SCALAR_DATE,
            [
                _days_since_epoch(date(1970, 1, 1)),
                _days_since_epoch(date(2024, 2, 29)),
                date_infinity,
                -date_infinity,
            ],
        )
        infinity = 2**63 - 1
        timestamp_input_view, timestamp_input_values, timestamp_input_validity = self.make_input_view(
            SCALAR_TIMESTAMP,
            [
                61_234_567,
                _micros_since_epoch(datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=timezone.utc)),
                infinity,
                -infinity,
            ],
        )
        year_output = self.make_output_view(SCALAR_INT32, 4)
        trunc_output = self.make_output_view(SCALAR_TIMESTAMP, 4)
        timestamp_year_output = self.make_output_view(SCALAR_INT32, 4)
        minute_output = self.make_output_view(SCALAR_INT64, 4)
        status, error = self.evaluate_program(
            program,
            [date_input_view, timestamp_input_view],
            [
                year_output[0],
                trunc_output[0],
                timestamp_year_output[0],
                minute_output[0],
            ],
            4,
            device_index=0,
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(
            _read_values(year_output[1], SCALAR_INT32), [1970, 2024, 0, 0]
        )
        self.assertEqual(_read_validity(year_output[2]), [1, 1, 0, 0])
        self.assertEqual(
            _read_values(trunc_output[1], SCALAR_TIMESTAMP),
            [
                60_000_000,
                _micros_since_epoch(datetime(2024, 2, 29, 12, 34, 0, tzinfo=timezone.utc)),
                infinity,
                -infinity,
            ],
        )
        self.assertEqual(
            _read_values(timestamp_year_output[1], SCALAR_INT32),
            [1970, 2024, 0, 0],
        )
        self.assertEqual(
            _read_validity(timestamp_year_output[2]), [1, 1, 0, 0]
        )
        self.assertEqual(
            _read_values(minute_output[1], SCALAR_INT64), [1, 34, 0, 0]
        )
        self.assertEqual(_read_validity(minute_output[2]), [1, 1, 0, 0])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_int32_subtract_checks_overflow(self):
        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_INT32, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_INT32, int64_value=3),
            _make_instruction(OP_SUBTRACT, SCALAR_INT32),
        ]
        outputs = [_make_output_spec(0, 3, SCALAR_INT32)]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        safe_input, _, _ = self.make_input_view(SCALAR_INT32, [7, -(2**31) + 3])
        safe_output = self.make_output_view(SCALAR_INT32, 2)
        status, error = self.evaluate_program(
            program,
            [safe_input],
            [safe_output[0]],
            2,
            device_index=0,
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(safe_output[1], SCALAR_INT32), [4, -(2**31)])

        overflow_input, _, _ = self.make_input_view(SCALAR_INT32, [-(2**31) + 2])
        overflow_output = self.make_output_view(SCALAR_INT32, 1)
        status, error = self.evaluate_program(
            program,
            [overflow_input],
            [overflow_output[0]],
            1,
            device_index=0,
        )
        self.assertNotEqual(status, 0)
        self.assertIn("INT32 arithmetic overflow", error)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_integer_division_min_by_minus_one_is_checked(self):
        self.assert_integer_division_overflow_semantics(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_int64_add_subtract_multiply_are_checked(self):
        self.assert_int64_binary_overflow_semantics(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_resident_selection_masks_unselected_int32_overflow(self):
        self.assert_resident_selection_masks_checked_overflow(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_resident_extract_minute_selection_matches_cpu(self):
        self.assert_resident_extract_minute_selection(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_exact_decimal_q1_projection_chain(self):
        self.assert_decimal_q1_chain(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_decimal_boundaries_nulls_and_resident_selection(self):
        self.assert_decimal_boundaries_and_selection(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_backend_and_execution(self):
        status, error = self.backend_available(0)
        self.assertEqual(status, 1, error)

        instructions = [
            _make_instruction(OP_COLUMN, SCALAR_FLOAT64, input_index=0),
            _make_instruction(OP_CONSTANT, SCALAR_FLOAT64, double_value=1.5),
            _make_instruction(OP_ADD, SCALAR_FLOAT64),
        ]
        outputs = [_make_output_spec(0, 3, SCALAR_FLOAT64)]
        status, program, error = self.create_program(instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.destroy_program, program)

        input_view, _, _ = self.make_input_view(SCALAR_FLOAT64, [1.0, 2.0, 3.0])
        output = self.make_output_view(SCALAR_FLOAT64, 3)
        status, error = self.evaluate_program(program, [input_view], [output[0]], 3, device_index=0)
        self.assertEqual(status, 0, error)
        self.assertEqual(_read_values(output[1], SCALAR_FLOAT64), [2.5, 3.5, 4.5])
        self.assertEqual(_read_validity(output[2]), [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
