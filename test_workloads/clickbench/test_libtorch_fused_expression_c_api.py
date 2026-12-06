import ctypes
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSED_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_fused_expression_c_api.cpp"
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
AGGREGATE_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_aggregate_c_api.cpp"
INCLUDE_DIR = PROJECT_ROOT / "native" / "include"
ERROR_CAPACITY = 1024

FILTER_COMPARE = 1
FILTER_IS_NOT_NULL = 3
FILTER_AND = 5
COMPARE_GREATER_THAN = 5
COMPARE_EQUAL = 1
FILTER_INT32 = 1
FILTER_INT64 = 2
FILTER_DATE = 5
FILTER_TIMESTAMP = 6

SCALAR_BOOL = 1
SCALAR_INT32 = 2
SCALAR_INT64 = 3
SCALAR_DATE = 6
SCALAR_TIMESTAMP = 7
OP_COLUMN = 1
OP_CONSTANT = 2
OP_ADD = 3
OP_SUBTRACT = 4
OP_MULTIPLY = 5
OP_DIVIDE = 6
OP_GREATER_THAN = 11
OP_CASE_WHEN = 17
OP_EXTRACT_YEAR = 18
OP_DATE_TRUNC_MINUTE = 19
OP_EXTRACT_MINUTE = 20

BATCH_INT64 = 2
BATCH_INT32 = 1
BATCH_BOOL = 5
BATCH_STRING = 6
AGGREGATE_COUNT_VALUE = 2
AGGREGATE_SUM = 3
AGGREGATE_MIN = 4
AGGREGATE_MAX = 5
AGGREGATE_SCALAR_INT32 = 1
AGGREGATE_SCALAR_INT64 = 2
AGGREGATE_SCALAR_DATE = 5
AGGREGATE_SCALAR_TIMESTAMP = 6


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
        ("error", ctypes.c_char * 256),
    ]


def instruction(opcode, result_type, input_index=0, int64_value=0):
    return ExpressionInstruction(opcode, result_type, input_index, 0, int64_value, 0.0)


class FusedExpressionCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library_path = cls._build_library()
        cls.library = ctypes.CDLL(
            str(cls.library_path), mode=getattr(ctypes, "RTLD_GLOBAL", None) or 0
        )
        cls._configure_ctypes()

    @classmethod
    def _build_library(cls):
        build_dir = Path(tempfile.gettempdir()) / "tqex_fused_expression_c_api_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
        library_path = build_dir / f"libtqex_fused_expression_c_api{suffix}"
        source_files = [FUSED_SOURCE, BATCH_SOURCE, AGGREGATE_SOURCE]
        source_mtime = max(
            path.stat().st_mtime_ns
            for path in [*source_files, INCLUDE_DIR / "tqex_fused_expression_c_api.h"]
        )
        if library_path.exists() and library_path.stat().st_mtime_ns >= source_mtime:
            return library_path

        torch_includes = include_paths()
        torch_libraries = library_paths()
        command = [
            os.environ.get("CXX", "c++"),
            "-shared",
            "-fPIC",
            "-O2",
            "-std=c++17",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            "-I",
            str(INCLUDE_DIR),
        ]
        for include_dir in torch_includes:
            command.extend(["-I", include_dir])
        command.extend(str(path) for path in source_files)
        lib_dir = Path(torch_libraries[0])
        command.extend(
            [
                "-o",
                str(library_path),
                "-Wl,-rpath," + str(lib_dir),
                "-Wl,--no-as-needed",
            ]
        )
        for name in ("torch", "torch_cpu", "c10", "torch_global_deps"):
            if (lib_dir / f"lib{name}.so").exists():
                command.extend(["-L", str(lib_dir), "-l", name])
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise AssertionError(
                "failed to build fused C API library\n"
                f"command: {' '.join(command)}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        return library_path

    @classmethod
    def _configure_ctypes(cls):
        lib = cls.library
        lib.tqex_fused_expression_c_api_version.restype = ctypes.c_uint32
        lib.tqex_fused_expression_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_fused_expression_backend_available.restype = ctypes.c_int32
        lib.tqex_fused_expression_program_create.argtypes = [
            ctypes.POINTER(FilterClause),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ExpressionInstruction),
            ctypes.c_int64,
            ctypes.POINTER(ExpressionOutputSpec),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_fused_expression_program_create.restype = ctypes.c_int32
        lib.tqex_fused_expression_program_evaluate_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_fused_expression_program_evaluate_batch.restype = ctypes.c_int32
        lib.tqex_fused_expression_program_destroy.argtypes = [ctypes.c_void_p]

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
        lib.tqex_batch_export_selection.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_export_selection.restype = ctypes.c_int32
        lib.tqex_batch_reset_selection.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tqex_batch_reset_selection.restype = ctypes.c_int32
        lib.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

        lib.tqex_aggregate_state_create.argtypes = [
            ctypes.POINTER(AggregateSpec),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_aggregate_state_create.restype = ctypes.c_int32
        lib.tqex_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_aggregate_state_update_batch.restype = ctypes.c_int32
        lib.tqex_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(AggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_aggregate_state_finalize.restype = ctypes.c_int32
        lib.tqex_aggregate_state_destroy.argtypes = [ctypes.c_void_p]

    def create_batch(self, columns):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_batch_create(
                len(columns[0][0]), -1, ctypes.byref(batch), error, len(error)
            ),
            0,
            error.value.decode(),
        )
        buffers = []
        slots = []
        for column in columns:
            if len(column) == 2:
                values, validity = column
                batch_type = BATCH_INT64
                value_ctype = ctypes.c_int64
            else:
                values, validity, batch_type, value_ctype = column
            value_buffer = (value_ctype * len(values))(*values)
            validity_buffer = None if validity is None else (ctypes.c_uint8 * len(values))(*validity)
            slot = ctypes.c_int32(-1)
            self.assertEqual(
                self.library.tqex_batch_add_column(
                    batch,
                    ctypes.cast(value_buffer, ctypes.c_void_p),
                    batch_type,
                    validity_buffer,
                    ctypes.byref(slot),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            buffers.append((value_buffer, validity_buffer))
            slots.append(slot.value)
        return batch, buffers, slots

    def add_string_column(self, batch, values, validity=None):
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
        validity_buffer = (
            None
            if validity is None
            else (ctypes.c_uint8 * len(validity))(*validity)
        )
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
        self.assertEqual(status, 0, error.value.decode())
        return slot.value, (offset_buffer, byte_buffer, validity_buffer)

    def create_program(self, clauses, root, instructions, outputs):
        clause_array = None if not clauses else (FilterClause * len(clauses))(*clauses)
        instruction_array = None if not instructions else (ExpressionInstruction * len(instructions))(*instructions)
        output_array = None if not outputs else (ExpressionOutputSpec * len(outputs))(*outputs)
        program = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_fused_expression_program_create(
            clause_array,
            len(clauses),
            root,
            instruction_array,
            len(instructions),
            output_array,
            len(outputs),
            ctypes.byref(program),
            error,
            len(error),
        )
        return status, program, error.value.decode()

    def selection(self, batch, row_count):
        rows = (ctypes.c_int64 * row_count)()
        count = ctypes.c_int64()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_batch_export_selection(
                batch, rows, row_count, ctypes.byref(count), error, len(error)
            ),
            0,
            error.value.decode(),
        )
        return list(rows[: count.value])

    def aggregate(self, batch, slot, kind, scalar_type=AGGREGATE_SCALAR_INT64):
        spec = AggregateSpec(kind, scalar_type, 0)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_aggregate_state_create(
                ctypes.pointer(spec), 1, -1, ctypes.byref(state), error, len(error)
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
                    state, ctypes.pointer(result), 1, error, len(error)
                ),
                0,
                error.value.decode(),
            )
            if result.value_kind == 3:
                return (result.int128_upper << 64) | result.int128_lower
            return result.int64_value
        finally:
            self.library.tqex_aggregate_state_destroy(state)

    def test_cpu_fuses_predicate_projection_nulls_and_existing_selection(self):
        self.assertEqual(self.library.tqex_fused_expression_c_api_version(), 1)
        threshold = ctypes.c_int64(10)
        clauses = [
            FilterClause(
                FILTER_COMPARE,
                0,
                COMPARE_GREATER_THAN,
                FILTER_INT64,
                ctypes.cast(ctypes.pointer(threshold), ctypes.c_void_p),
                None,
                0,
                -1,
                -1,
            ),
            FilterClause(FILTER_IS_NOT_NULL, 1, 0, FILTER_INT64, None, None, 0, -1, -1),
            FilterClause(FILTER_AND, -1, 0, 0, None, None, 0, 0, 1),
        ]
        instructions = [
            instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            instruction(OP_CONSTANT, SCALAR_INT64, int64_value=2),
            instruction(OP_MULTIPLY, SCALAR_INT64),
            instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            instruction(OP_CONSTANT, SCALAR_INT64, int64_value=0),
            instruction(OP_GREATER_THAN, SCALAR_BOOL),
            instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            instruction(OP_CONSTANT, SCALAR_INT64, int64_value=0),
            instruction(OP_CASE_WHEN, SCALAR_INT64),
        ]
        outputs = [
            ExpressionOutputSpec(0, 3, SCALAR_INT64, 0),
            ExpressionOutputSpec(3, 6, SCALAR_INT64, 0),
        ]
        status, program, error = self.create_program(clauses, 2, instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.library.tqex_fused_expression_program_destroy, program)

        batch, buffers, slots = self.create_batch(
            [([5, 11, 20, 30], None), ([1, 2, 0, 4], [1, 1, 0, 1])]
        )
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        filter_slots = (ctypes.c_int32 * 2)(*slots)
        expression_slots = (ctypes.c_int32 * 2)(*slots)
        output_slots = (ctypes.c_int32 * 2)(-1, -1)
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_fused_expression_program_evaluate_batch(
            program,
            batch,
            filter_slots,
            2,
            expression_slots,
            2,
            output_slots,
            2,
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, error_buffer.value.decode())
        self.assertEqual(self.selection(batch, 4), [1, 3])
        self.assertEqual(self.aggregate(batch, output_slots[0], AGGREGATE_SUM), 82)
        self.assertEqual(self.aggregate(batch, output_slots[1], AGGREGATE_SUM), 6)
        self.assertEqual(self.aggregate(batch, output_slots[1], AGGREGATE_COUNT_VALUE), 2)

        # A second fused predicate must intersect, not reset, existing selection.
        upper = ctypes.c_int64(20)
        second_clause = FilterClause(
            FILTER_COMPARE,
            0,
            3,  # LESS_THAN
            FILTER_INT64,
            ctypes.cast(ctypes.pointer(upper), ctypes.c_void_p),
            None,
            0,
            -1,
            -1,
        )
        status, second_program, error = self.create_program([second_clause], 0, [], [])
        self.assertEqual(status, 0, error)
        self.addCleanup(self.library.tqex_fused_expression_program_destroy, second_program)
        self.assertEqual(
            self.library.tqex_fused_expression_program_evaluate_batch(
                second_program,
                batch,
                filter_slots,
                2,
                None,
                0,
                None,
                0,
                error_buffer,
                len(error_buffer),
            ),
            0,
            error_buffer.value.decode(),
        )
        self.assertEqual(self.selection(batch, 4), [1])

    def test_only_cpu_fused_provider_is_registered(self):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_fused_expression_backend_available(-1, error, len(error)),
            1,
            error.value.decode(),
        )
        self.assertEqual(
            self.library.tqex_fused_expression_backend_available(0, error, len(error)),
            0,
        )
        self.assertIn("portable fused-expression provider", error.value.decode())

    def test_temporal_filters_accept_standard_batch_storage_types(self):
        day_threshold = ctypes.c_int32(0)
        timestamp_threshold = ctypes.c_int64(0)
        clauses = [
            FilterClause(
                FILTER_COMPARE,
                0,
                6,  # GREATER_THAN_OR_EQUAL
                FILTER_DATE,
                ctypes.cast(ctypes.pointer(day_threshold), ctypes.c_void_p),
                None,
                0,
                -1,
                -1,
            ),
            FilterClause(
                FILTER_COMPARE,
                1,
                6,
                FILTER_TIMESTAMP,
                ctypes.cast(ctypes.pointer(timestamp_threshold), ctypes.c_void_p),
                None,
                0,
                -1,
                -1,
            ),
            FilterClause(FILTER_AND, -1, 0, 0, None, None, 0, 0, 1),
        ]
        status, program, error = self.create_program(clauses, 2, [], [])
        self.assertEqual(status, 0, error)
        self.addCleanup(self.library.tqex_fused_expression_program_destroy, program)
        batch, buffers, slots = self.create_batch(
            [
                ([-1, 0, 1], None, BATCH_INT32, ctypes.c_int32),
                ([0, -1, 60_000_000], None, BATCH_INT64, ctypes.c_int64),
            ]
        )
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        filter_slots = (ctypes.c_int32 * 2)(*slots)
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_fused_expression_program_evaluate_batch(
                program,
                batch,
                filter_slots,
                2,
                None,
                0,
                None,
                0,
                error_buffer,
                len(error_buffer),
            ),
            0,
            error_buffer.value.decode(),
        )
        self.assertEqual(self.selection(batch, 3), [2])

    def test_temporal_expression_outputs_use_physical_carriers_and_infinity_semantics(self):
        instructions = [
            instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
            instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
            instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=1),
            instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
        ]
        outputs = [
            ExpressionOutputSpec(0, 1, SCALAR_DATE, 0),
            ExpressionOutputSpec(1, 2, SCALAR_TIMESTAMP, 0),
            ExpressionOutputSpec(3, 2, SCALAR_INT32, 0),
            ExpressionOutputSpec(5, 2, SCALAR_INT32, 0),
        ]
        status, program, error = self.create_program([], -1, instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.library.tqex_fused_expression_program_destroy, program)
        date_infinity = 2**31 - 1
        timestamp_infinity = 2**63 - 1
        batch, buffers, slots = self.create_batch(
            [
                (
                    [0, date_infinity, -date_infinity],
                    None,
                    BATCH_INT32,
                    ctypes.c_int32,
                ),
                (
                    [-1, timestamp_infinity, -timestamp_infinity],
                    None,
                    BATCH_INT64,
                    ctypes.c_int64,
                ),
            ]
        )
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        expression_slots = (ctypes.c_int32 * 2)(*slots)
        output_slots = (ctypes.c_int32 * 4)(-1, -1, -1, -1)
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_fused_expression_program_evaluate_batch(
            program,
            batch,
            None,
            0,
            expression_slots,
            2,
            output_slots,
            4,
            error_buffer,
            len(error_buffer),
        )
        self.assertEqual(status, 0, error_buffer.value.decode())
        self.assertEqual(
            self.aggregate(
                batch,
                output_slots[0],
                AGGREGATE_COUNT_VALUE,
                AGGREGATE_SCALAR_DATE,
            ),
            3,
        )
        self.assertEqual(
            self.aggregate(
                batch,
                output_slots[1],
                AGGREGATE_MIN,
                AGGREGATE_SCALAR_TIMESTAMP,
            ),
            -timestamp_infinity,
        )
        self.assertEqual(
            self.aggregate(
                batch,
                output_slots[1],
                AGGREGATE_MAX,
                AGGREGATE_SCALAR_TIMESTAMP,
            ),
            timestamp_infinity,
        )
        self.assertEqual(
            self.aggregate(
                batch,
                output_slots[1],
                AGGREGATE_SUM,
                AGGREGATE_SCALAR_TIMESTAMP,
            ),
            -60_000_000,
        )
        self.assertEqual(
            self.aggregate(
                batch,
                output_slots[2],
                AGGREGATE_COUNT_VALUE,
                AGGREGATE_SCALAR_INT32,
            ),
            1,
        )
        self.assertEqual(
            self.aggregate(
                batch,
                output_slots[3],
                AGGREGATE_COUNT_VALUE,
                AGGREGATE_SCALAR_INT32,
            ),
            1,
        )

    def test_fused_extract_minute_matches_boundaries_nulls_and_selection(self):
        selected_value = ctypes.c_int32(1)
        clause = FilterClause(
            FILTER_COMPARE,
            0,
            COMPARE_EQUAL,
            FILTER_INT32,
            ctypes.cast(ctypes.pointer(selected_value), ctypes.c_void_p),
            None,
            0,
            -1,
            -1,
        )
        instructions = [
            instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=0),
            instruction(OP_EXTRACT_MINUTE, SCALAR_INT64),
        ]
        status, program, error = self.create_program(
            [clause],
            0,
            instructions,
            [ExpressionOutputSpec(0, 2, SCALAR_INT64, 0)],
        )
        self.assertEqual(status, 0, error)
        self.addCleanup(self.library.tqex_fused_expression_program_destroy, program)
        infinity = 2**63 - 1
        cases = (
            (-60_000_001, 1, 1, 58),
            (-60_000_000, 1, 1, 59),
            (-1, 1, 1, 59),
            (0, 1, 1, 0),
            (61_234_567, 1, 1, 1),
            (-1, 1, 0, None),
            (infinity, 1, 1, None),
            (-infinity, 1, 1, None),
            (61_234_567, 0, 1, None),
        )
        for raw, valid, selected, expected in cases:
            with self.subTest(raw=raw, valid=valid, selected=selected):
                batch, buffers, slots = self.create_batch(
                    [
                        ([raw], [valid], BATCH_INT64, ctypes.c_int64),
                        ([selected], None, BATCH_INT32, ctypes.c_int32),
                    ]
                )
                try:
                    filter_slots = (ctypes.c_int32 * 1)(slots[1])
                    expression_slots = (ctypes.c_int32 * 1)(slots[0])
                    output_slots = (ctypes.c_int32 * 1)(-1)
                    error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_fused_expression_program_evaluate_batch(
                        program,
                        batch,
                        filter_slots,
                        1,
                        expression_slots,
                        1,
                        output_slots,
                        1,
                        error_buffer,
                        len(error_buffer),
                    )
                    self.assertEqual(status, 0, error_buffer.value.decode())
                    count = self.aggregate(
                        batch,
                        output_slots[0],
                        AGGREGATE_COUNT_VALUE,
                        AGGREGATE_SCALAR_INT64,
                    )
                    if expected is None:
                        self.assertEqual(count, 0)
                    else:
                        self.assertEqual(count, 1)
                        self.assertEqual(
                            self.aggregate(
                                batch,
                                output_slots[0],
                                AGGREGATE_MIN,
                                AGGREGATE_SCALAR_INT64,
                            ),
                            expected,
                        )
                finally:
                    self.library.tqex_batch_destroy(batch)

    def test_fused_extract_minute_malformed_programs_fail_creation(self):
        malformed = (
            (
                [instruction(OP_EXTRACT_MINUTE, SCALAR_INT64)],
                SCALAR_INT64,
                "missing",
            ),
            (
                [
                    instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
                    instruction(OP_EXTRACT_MINUTE, SCALAR_INT64),
                ],
                SCALAR_INT64,
                "TIMESTAMP",
            ),
            (
                [
                    instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=0),
                    instruction(OP_EXTRACT_MINUTE, SCALAR_INT32),
                ],
                SCALAR_INT32,
                "INT64",
            ),
        )
        for instructions, result_type, fragment in malformed:
            with self.subTest(fragment=fragment):
                status, program, error = self.create_program(
                    [],
                    -1,
                    instructions,
                    [ExpressionOutputSpec(0, len(instructions), result_type, 0)],
                )
                self.assertNotEqual(status, 0)
                self.assertFalse(program.value)
                self.assertIn(fragment, error)
    def test_temporal_expression_inputs_reject_bool_and_string_tags(self):
        batch, buffers, slots = self.create_batch(
            [([0, 1], None, BATCH_BOOL, ctypes.c_uint8)]
        )
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        string_slot, string_buffers = self.add_string_column(
            batch, ["1970-01-01", "infinity"]
        )
        date_instructions = [
            instruction(OP_COLUMN, SCALAR_DATE, input_index=0),
            instruction(OP_EXTRACT_YEAR, SCALAR_INT32),
        ]
        timestamp_instructions = [
            instruction(OP_COLUMN, SCALAR_TIMESTAMP, input_index=0),
            instruction(OP_DATE_TRUNC_MINUTE, SCALAR_TIMESTAMP),
        ]
        for instructions, output_type, slot in (
            (date_instructions, SCALAR_INT32, slots[0]),
            (timestamp_instructions, SCALAR_TIMESTAMP, string_slot),
        ):
            with self.subTest(output_type=output_type):
                status, program, error = self.create_program(
                    [],
                    -1,
                    instructions,
                    [ExpressionOutputSpec(0, 2, output_type, 0)],
                )
                self.assertEqual(status, 0, error)
                try:
                    expression_slots = (ctypes.c_int32 * 1)(slot)
                    output_slots = (ctypes.c_int32 * 1)(-1)
                    error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_fused_expression_program_evaluate_batch(
                        program,
                        batch,
                        None,
                        0,
                        expression_slots,
                        1,
                        output_slots,
                        1,
                        error_buffer,
                        len(error_buffer),
                    )
                    self.assertNotEqual(status, 0)
                    self.assertIn("input", error_buffer.value.decode())
                finally:
                    self.library.tqex_fused_expression_program_destroy(program)

    def test_fused_checked_int32_arithmetic_respects_selection(self):
        selected = ctypes.c_int32(1)
        clause = FilterClause(
            FILTER_COMPARE,
            0,
            COMPARE_EQUAL,
            FILTER_INT32,
            ctypes.cast(ctypes.pointer(selected), ctypes.c_void_p),
            None,
            0,
            -1,
            -1,
        )
        instructions = [
            instruction(OP_COLUMN, SCALAR_INT32, input_index=0),
            instruction(OP_CONSTANT, SCALAR_INT32, int64_value=3),
            instruction(OP_SUBTRACT, SCALAR_INT32),
        ]
        status, program, error = self.create_program(
            [clause],
            0,
            instructions,
            [ExpressionOutputSpec(0, 3, SCALAR_INT32, 0)],
        )
        self.assertEqual(status, 0, error)
        self.addCleanup(self.library.tqex_fused_expression_program_destroy, program)

        for select_overflow, should_succeed in ((0, True), (1, False)):
            batch, buffers, slots = self.create_batch(
                [
                    ([10, -(2**31)], None, BATCH_INT32, ctypes.c_int32),
                    ([1, select_overflow], None, BATCH_INT32, ctypes.c_int32),
                ]
            )
            try:
                filter_slots = (ctypes.c_int32 * 1)(slots[1])
                expression_slots = (ctypes.c_int32 * 1)(slots[0])
                output_slots = (ctypes.c_int32 * 1)(-1)
                error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_fused_expression_program_evaluate_batch(
                    program,
                    batch,
                    filter_slots,
                    1,
                    expression_slots,
                    1,
                    output_slots,
                    1,
                    error_buffer,
                    len(error_buffer),
                )
                if should_succeed:
                    self.assertEqual(status, 0, error_buffer.value.decode())
                    self.assertEqual(self.selection(batch, 2), [0])
                    self.assertEqual(
                        self.aggregate(
                            batch,
                            output_slots[0],
                            AGGREGATE_SUM,
                            AGGREGATE_SCALAR_INT32,
                        ),
                        7,
                    )
                else:
                    self.assertNotEqual(status, 0)
                    self.assertIn("INT32 arithmetic overflow", error_buffer.value.decode())
            finally:
                self.library.tqex_batch_destroy(batch)

    def test_fused_int64_add_subtract_multiply_are_checked(self):
        selected = ctypes.c_int32(1)
        clause = FilterClause(
            FILTER_COMPARE,
            0,
            COMPARE_EQUAL,
            FILTER_INT32,
            ctypes.cast(ctypes.pointer(selected), ctypes.c_void_p),
            None,
            0,
            -1,
            -1,
        )
        minimum = -(2**63)
        maximum = 2**63 - 1
        for opcode, overflow_pair in (
            (OP_ADD, (maximum, 1)),
            (OP_SUBTRACT, (minimum, 1)),
            (OP_MULTIPLY, (minimum, -1)),
        ):
            with self.subTest(opcode=opcode):
                instructions = [
                    instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
                    instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
                    instruction(opcode, SCALAR_INT64),
                ]
                status, program, error = self.create_program(
                    [clause],
                    0,
                    instructions,
                    [ExpressionOutputSpec(0, 3, SCALAR_INT64, 0)],
                )
                self.assertEqual(status, 0, error)
                try:
                    cases = (
                        ([1, 1], [1, 0], True),
                        ([1, 0], [1, 1], True),
                        ([1, 1], [1, 1], False),
                    )
                    for left_validity, selector, should_succeed in cases:
                        batch, buffers, slots = self.create_batch(
                            [
                                (
                                    [5, overflow_pair[0]],
                                    left_validity,
                                    BATCH_INT64,
                                    ctypes.c_int64,
                                ),
                                (
                                    [2, overflow_pair[1]],
                                    None,
                                    BATCH_INT64,
                                    ctypes.c_int64,
                                ),
                                (selector, None, BATCH_INT32, ctypes.c_int32),
                            ]
                        )
                        try:
                            filter_slots = (ctypes.c_int32 * 1)(slots[2])
                            expression_slots = (ctypes.c_int32 * 2)(
                                slots[0], slots[1]
                            )
                            output_slots = (ctypes.c_int32 * 1)(-1)
                            error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                            status = self.library.tqex_fused_expression_program_evaluate_batch(
                                program,
                                batch,
                                filter_slots,
                                1,
                                expression_slots,
                                2,
                                output_slots,
                                1,
                                error_buffer,
                                len(error_buffer),
                            )
                            if should_succeed:
                                self.assertEqual(
                                    status, 0, error_buffer.value.decode()
                                )
                            else:
                                self.assertNotEqual(status, 0)
                                self.assertIn(
                                    "INT64 arithmetic overflow",
                                    error_buffer.value.decode(),
                                )
                        finally:
                            self.library.tqex_batch_destroy(batch)
                finally:
                    self.library.tqex_fused_expression_program_destroy(program)

    def test_integer_divide_by_zero_produces_null_output(self):
        instructions = [
            instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
            instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
            instruction(OP_DIVIDE, SCALAR_INT64),
        ]
        outputs = [ExpressionOutputSpec(0, 3, SCALAR_INT64, 0)]
        status, program, error = self.create_program([], -1, instructions, outputs)
        self.assertEqual(status, 0, error)
        self.addCleanup(self.library.tqex_fused_expression_program_destroy, program)
        batch, buffers, slots = self.create_batch([([10, 11, 12], None), ([2, 0, -3], None)])
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        expression_slots = (ctypes.c_int32 * 2)(*slots)
        output_slots = (ctypes.c_int32 * 1)(-1)
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_fused_expression_program_evaluate_batch(
                program,
                batch,
                None,
                0,
                expression_slots,
                2,
                output_slots,
                1,
                error_buffer,
                len(error_buffer),
            ),
            0,
            error_buffer.value.decode(),
        )
        self.assertEqual(self.aggregate(batch, output_slots[0], AGGREGATE_COUNT_VALUE), 2)
        self.assertEqual(self.aggregate(batch, output_slots[0], AGGREGATE_SUM), 1)

    def test_fused_integer_division_overflow_respects_nulls_and_selection(self):
        selected = ctypes.c_int32(1)
        clause = FilterClause(
            FILTER_COMPARE,
            0,
            COMPARE_EQUAL,
            FILTER_INT32,
            ctypes.cast(ctypes.pointer(selected), ctypes.c_void_p),
            None,
            0,
            -1,
            -1,
        )
        for expression_type, batch_type, value_ctype, minimum in (
            (SCALAR_INT32, BATCH_INT32, ctypes.c_int32, -(2**31)),
            (SCALAR_INT64, BATCH_INT64, ctypes.c_int64, -(2**63)),
        ):
            with self.subTest(expression_type=expression_type):
                instructions = [
                    instruction(OP_COLUMN, expression_type, input_index=0),
                    instruction(OP_COLUMN, expression_type, input_index=1),
                    instruction(OP_DIVIDE, expression_type),
                ]
                status, program, error = self.create_program(
                    [clause],
                    0,
                    instructions,
                    [ExpressionOutputSpec(0, 3, expression_type, 0)],
                )
                self.assertEqual(status, 0, error)
                try:
                    cases = (
                        ([1, 1], [1, 0], True),
                        ([1, 0], [1, 1], True),
                        ([1, 1], [1, 1], False),
                    )
                    for numerator_validity, selector, should_succeed in cases:
                        batch, buffers, slots = self.create_batch(
                            [
                                (
                                    [10, minimum],
                                    numerator_validity,
                                    batch_type,
                                    value_ctype,
                                ),
                                ([2, -1], None, batch_type, value_ctype),
                                (selector, None, BATCH_INT32, ctypes.c_int32),
                            ]
                        )
                        try:
                            filter_slots = (ctypes.c_int32 * 1)(slots[2])
                            expression_slots = (ctypes.c_int32 * 2)(
                                slots[0], slots[1]
                            )
                            output_slots = (ctypes.c_int32 * 1)(-1)
                            error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
                            status = self.library.tqex_fused_expression_program_evaluate_batch(
                                program,
                                batch,
                                filter_slots,
                                1,
                                expression_slots,
                                2,
                                output_slots,
                                1,
                                error_buffer,
                                len(error_buffer),
                            )
                            if should_succeed:
                                self.assertEqual(
                                    status, 0, error_buffer.value.decode()
                                )
                            else:
                                self.assertNotEqual(status, 0)
                                self.assertIn(
                                    "integer division overflow",
                                    error_buffer.value.decode(),
                                )
                        finally:
                            self.library.tqex_batch_destroy(batch)
                finally:
                    self.library.tqex_fused_expression_program_destroy(program)

    def test_partial_filter_then_overflow_reset_restores_every_row(self):
        zero = ctypes.c_int32(0)
        clause = FilterClause(FILTER_COMPARE, 0, COMPARE_GREATER_THAN, FILTER_INT32,
                              ctypes.cast(ctypes.pointer(zero), ctypes.c_void_p), None, 0, -1, -1)
        status, program, error = self.create_program(
            [clause], 0,
            [instruction(OP_COLUMN, SCALAR_INT64, input_index=0),
             instruction(OP_COLUMN, SCALAR_INT64, input_index=1),
             instruction(OP_DIVIDE, SCALAR_INT64)],
            [ExpressionOutputSpec(0, 3, SCALAR_INT64, 0)],
        )
        self.assertEqual(status, 0, error)
        batch = None
        try:
            batch, buffers, slots = self.create_batch([
                ([10, -(1 << 63)], None, BATCH_INT64, ctypes.c_int64),
                ([2, -1], None, BATCH_INT64, ctypes.c_int64),
                ([0, 1], None, BATCH_INT32, ctypes.c_int32),
            ])
            self.assertEqual(self.selection(batch, 2), [0, 1])
            filter_slots = (ctypes.c_int32 * 1)(slots[2])
            expression_slots = (ctypes.c_int32 * 2)(slots[0], slots[1])
            output_slots = (ctypes.c_int32 * 1)(-1)
            message = ctypes.create_string_buffer(ERROR_CAPACITY)
            # Two rows are below parallel_for's grain size: row 0 is filtered
            # out before row 1 evaluates INT64_MIN / -1 and throws.
            status = self.library.tqex_fused_expression_program_evaluate_batch(
                program, batch, filter_slots, 1, expression_slots, 2,
                output_slots, 1, message, len(message),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("integer division overflow", message.value.decode())
            self.assertEqual(self.selection(batch, 2), [1])
            self.assertEqual(self.library.tqex_batch_reset_selection(batch, message, len(message)),
                             0, message.value.decode())
            self.assertEqual(self.selection(batch, 2), [0, 1])
        finally:
            if batch:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_fused_expression_program_destroy(program)

    def test_pristine_proof_is_invalidated_before_parallel_selection_writes(self):
        evaluation = FUSED_SOURCE.read_text().split(
            'extern "C" int32_t tqex_fused_expression_program_evaluate_batch(', 1)[1]
        invalidation = evaluation.index("batch->selection_pristine = false;")
        pointer = evaluation.index("auto *selection = batch->selection.data_ptr<bool>();")
        parallel = evaluation.index("at::parallel_for(")
        mutation = evaluation.index("selection[row] = selection[row] && predicate;")
        self.assertLess(invalidation, pointer)
        self.assertLess(pointer, parallel)
        self.assertLess(parallel, mutation)

    def test_invalid_filter_root_is_rejected(self):
        clause = FilterClause(FILTER_IS_NOT_NULL, 0, 0, FILTER_INT64, None, None, 0, -1, -1)
        status, program, error = self.create_program([clause], 3, [], [])
        self.assertNotEqual(status, 0)
        self.assertFalse(program.value)
        self.assertIn("root", error.lower())

if __name__ == "__main__":
    unittest.main()
