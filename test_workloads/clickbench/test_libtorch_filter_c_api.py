import ctypes
import gc
import operator
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILTER_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_filter_c_api.cpp"
FILTER_HEADER = PROJECT_ROOT / "native" / "include" / "tqex_filter_c_api.h"
ERROR_CAPACITY = 256


class FilterScalarType:
    INT32 = 1
    INT64 = 2
    FLOAT32 = 3
    FLOAT64 = 4
    DATE = 5
    TIMESTAMP = 6


class FilterCompareKind:
    EQ = 1
    NE = 2
    LT = 3
    LE = 4
    GT = 5
    GE = 6


class FilterClauseKind:
    COMPARE = 1
    IS_NULL = 2
    IS_NOT_NULL = 3
    IN = 4
    AND = 5
    OR = 6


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


class FilterColumn(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("data", ctypes.c_void_p),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
    ]


class FilterState(ctypes.Structure):
    pass


def _scalar_array(values, scalar_type):
    mapping = {
        FilterScalarType.INT32: ctypes.c_int32,
        FilterScalarType.INT64: ctypes.c_int64,
        FilterScalarType.FLOAT32: ctypes.c_float,
        FilterScalarType.FLOAT64: ctypes.c_double,
        FilterScalarType.DATE: ctypes.c_int32,
        FilterScalarType.TIMESTAMP: ctypes.c_int64,
    }
    return (mapping[scalar_type] * len(values))(*values)


def _pointer(value):
    return ctypes.cast(value, ctypes.c_void_p)


class LibtorchFilterCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_dir = tempfile.TemporaryDirectory()
        cls.library_path = cls._build_shared_library(Path(cls._build_dir.name))
        cls.library = ctypes.CDLL(str(cls.library_path))
        cls.library.tqex_filter_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_filter_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_backend_available.restype = ctypes.c_int32
        cls.library.tqex_filter_state_create.argtypes = [
            ctypes.POINTER(FilterClause),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(FilterState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_state_create.restype = ctypes.c_int32
        cls.library.tqex_filter_state_evaluate.argtypes = [
            ctypes.POINTER(FilterState),
            ctypes.POINTER(FilterColumn),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_state_evaluate.restype = ctypes.c_int32
        cls.library.tqex_filter_state_destroy.argtypes = [ctypes.POINTER(FilterState)]

    @classmethod
    def tearDownClass(cls):
        cls._build_dir.cleanup()

    @staticmethod
    def _build_shared_library(build_dir: Path) -> Path:
        output = build_dir / "libtqex_filter_c_api.so"
        torch_include = include_paths()
        torch_lib = library_paths()[0]
        abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
        libraries = ["-lc10", "-ltorch_cpu", "-ltorch"]
        if torch.version.cuda is not None:
            libraries.extend(["-ltorch_cuda"])
        cmd = [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O2",
            "-fPIC",
            abi_flag,
            f"-I{FILTER_HEADER.parent}",
            *(f"-I{path}" for path in torch_include),
            str(FILTER_SOURCE),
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
        available = self.library.tqex_filter_backend_available(device_index, error, len(error))
        return available == 1, error.value.decode("utf-8", errors="replace")

    def _create_state(self, clauses, root_index, device_index=-1):
        clause_array = (FilterClause * len(clauses))(*clauses)
        state = ctypes.POINTER(FilterState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_filter_state_create(
            clause_array,
            len(clauses),
            root_index,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def _evaluate(self, state, columns, row_count):
        column_array = (FilterColumn * len(columns))(*columns)
        output = (ctypes.c_uint8 * row_count)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_filter_state_evaluate(
            state,
            column_array,
            len(columns),
            row_count,
            output,
            error,
            len(error),
        )
        return status, list(output), error.value.decode("utf-8", errors="replace")

    def test_version_and_cpu_backend_health(self):
        self.assertEqual(self.library.tqex_filter_c_api_version(), 2)
        available, error = self._backend_available(-1)
        self.assertTrue(available, error)

    def test_compare_is_null_not_null_in_and_or_with_sql_null_semantics(self):
        values = _scalar_array([10, 20, 30, 40], FilterScalarType.INT64)
        validity = (ctypes.c_uint8 * 4)(1, 0, 1, 1)
        float_values = _scalar_array([1.0, 2.5, 3.5, 4.0], FilterScalarType.FLOAT64)
        float_validity = (ctypes.c_uint8 * 4)(1, 1, 1, 1)
        date_values = _scalar_array([20260830, 20260829, 20260830, 20260831], FilterScalarType.DATE)
        date_validity = (ctypes.c_uint8 * 4)(1, 1, 0, 1)
        gt_threshold = ctypes.c_int64(15)
        in_values = (ctypes.c_double * 2)(2.5, 4.0)

        clauses = [
            FilterClause(
                kind=FilterClauseKind.COMPARE,
                column_index=0,
                compare_kind=FilterCompareKind.GT,
                scalar_type=FilterScalarType.INT64,
                scalar_value=_pointer(ctypes.pointer(gt_threshold)),
                in_values=None,
                in_value_count=0,
                left_index=-1,
                right_index=-1,
            ),
            FilterClause(
                kind=FilterClauseKind.IN,
                column_index=1,
                compare_kind=0,
                scalar_type=FilterScalarType.FLOAT64,
                scalar_value=None,
                in_values=_pointer(in_values),
                in_value_count=2,
                left_index=-1,
                right_index=-1,
            ),
            FilterClause(
                kind=FilterClauseKind.IS_NULL,
                column_index=2,
                compare_kind=0,
                scalar_type=FilterScalarType.DATE,
                scalar_value=None,
                in_values=None,
                in_value_count=0,
                left_index=-1,
                right_index=-1,
            ),
            FilterClause(
                kind=FilterClauseKind.AND,
                column_index=-1,
                compare_kind=0,
                scalar_type=0,
                scalar_value=None,
                in_values=None,
                in_value_count=0,
                left_index=0,
                right_index=1,
            ),
            FilterClause(
                kind=FilterClauseKind.OR,
                column_index=-1,
                compare_kind=0,
                scalar_type=0,
                scalar_value=None,
                in_values=None,
                in_value_count=0,
                left_index=3,
                right_index=2,
            ),
        ]

        status, state, error = self._create_state(clauses, root_index=4)
        self.assertEqual(status, 0, error)
        try:
            columns = [
                FilterColumn(FilterScalarType.INT64, _pointer(values), validity),
                FilterColumn(FilterScalarType.FLOAT64, _pointer(float_values), float_validity),
                FilterColumn(FilterScalarType.DATE, _pointer(date_values), date_validity),
            ]
            status, output, error = self._evaluate(state, columns, 4)
            self.assertEqual(status, 0, error)
            self.assertEqual(output, [0, 0, 1, 1])
        finally:
            self.library.tqex_filter_state_destroy(state)

    def test_date_and_timestamp_predicates_work_on_device_types(self):
        date_values = _scalar_array([20260830, 20260829], FilterScalarType.DATE)
        ts_values = _scalar_array([202608301200, 202608291200], FilterScalarType.TIMESTAMP)
        date_target = ctypes.c_int32(20260830)
        ts_target = ctypes.c_int64(202608301000)

        clauses = [
            FilterClause(
                kind=FilterClauseKind.COMPARE,
                column_index=0,
                compare_kind=FilterCompareKind.EQ,
                scalar_type=FilterScalarType.DATE,
                scalar_value=_pointer(ctypes.pointer(date_target)),
                in_values=None,
                in_value_count=0,
                left_index=-1,
                right_index=-1,
            ),
            FilterClause(
                kind=FilterClauseKind.COMPARE,
                column_index=1,
                compare_kind=FilterCompareKind.GE,
                scalar_type=FilterScalarType.TIMESTAMP,
                scalar_value=_pointer(ctypes.pointer(ts_target)),
                in_values=None,
                in_value_count=0,
                left_index=-1,
                right_index=-1,
            ),
            FilterClause(
                kind=FilterClauseKind.AND,
                column_index=-1,
                compare_kind=0,
                scalar_type=0,
                scalar_value=None,
                in_values=None,
                in_value_count=0,
                left_index=0,
                right_index=1,
            ),
        ]

        status, state, error = self._create_state(clauses, root_index=2)
        self.assertEqual(status, 0, error)
        try:
            columns = [
                FilterColumn(FilterScalarType.DATE, _pointer(date_values), None),
                FilterColumn(FilterScalarType.TIMESTAMP, _pointer(ts_values), None),
            ]
            status, output, error = self._evaluate(state, columns, 2)
            self.assertEqual(status, 0, error)
            self.assertEqual(output, [1, 0])
        finally:
            self.library.tqex_filter_state_destroy(state)

    def test_invalid_inputs_are_reported(self):
        clause = FilterClause(
            kind=FilterClauseKind.IS_NOT_NULL,
            column_index=0,
            compare_kind=0,
            scalar_type=FilterScalarType.INT64,
            scalar_value=None,
            in_values=None,
            in_value_count=0,
            left_index=-1,
            right_index=-1,
        )
        status, state, error = self._create_state([clause], root_index=1)
        self.assertNotEqual(status, 0)
        self.assertFalse(bool(state))
        self.assertIn("root_index", error)

        status, state, error = self._create_state([clause], root_index=0)
        self.assertEqual(status, 0, error)
        try:
            bad_columns = [
                FilterColumn(FilterScalarType.INT64, None, None),
            ]
            status, _, error = self._evaluate(state, bad_columns, 1)
            self.assertNotEqual(status, 0)
            self.assertIn("data pointer", error)

            output_error = ctypes.create_string_buffer(ERROR_CAPACITY)
            probe_value = ctypes.c_int64(1)
            status = self.library.tqex_filter_state_evaluate(
                state,
                (FilterColumn * 1)(FilterColumn(FilterScalarType.INT64, _pointer(ctypes.pointer(probe_value)), None)),
                1,
                1,
                None,
                output_error,
                len(output_error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("output mask", output_error.value.decode("utf-8", errors="replace"))

            in_clause = FilterClause(
                kind=FilterClauseKind.IN,
                column_index=0,
                compare_kind=0,
                scalar_type=FilterScalarType.INT64,
                scalar_value=None,
                in_values=None,
                in_value_count=2,
                left_index=-1,
                right_index=-1,
            )
            status, _, error = self._create_state([in_clause], root_index=0)
            self.assertNotEqual(status, 0)
            self.assertIn("in clause", error)
        finally:
            self.library.tqex_filter_state_destroy(state)

    def _check_host_owned_comparison_literals(self, device):
        comparisons = [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]
        cases = [
            (FilterScalarType.INT32, [-(2**31), -1, 0, 1, 2**31-1], [-(2**31), 0, 2**31-1]),
            (FilterScalarType.INT64, [-(2**63), -1, 0, 2**53, 2**53+1, 2**63-1],
             [-(2**63), 2**53+1, 2**63-1]),
            (FilterScalarType.FLOAT32,
             [float("nan"), -float("inf"), -0.0, 0.0, 1.0, 1.0+2**-23, float("inf")],
             [float("nan"), -float("inf"), -0.0, 0.0, 1.0+2**-24, float("inf")]),
            (FilterScalarType.FLOAT64,
             [float("nan"), -float("inf"), -0.0, 0.0, 1.0, 1.0+2**-52, float("inf")],
             [float("nan"), -float("inf"), -0.0, 0.0, 1.0+2**-52, float("inf")]),
        ]
        for scalar_type, raw_values, literals in cases:
            values = _scalar_array(raw_values, scalar_type)
            valid = [1] * len(values)
            valid[-1] = 0  # A NULL value never passes, including a NE/NaN predicate.
            validity = (ctypes.c_uint8 * len(values))(*valid)
            columns = [FilterColumn(scalar_type, _pointer(values), validity)]
            for literal_value in literals:
                for kind, comparison in enumerate(comparisons, 1):
                    with self.subTest(device=device, scalar_type=scalar_type,
                                      literal=literal_value, comparison=kind):
                        literal = _scalar_array([literal_value], scalar_type)
                        declared_value = literal[0]
                        expected = [int(bool(valid[i]) and comparison(values[i], declared_value))
                                    for i in range(len(values))]
                        clause = FilterClause(kind=FilterClauseKind.COMPARE, column_index=0,
                            compare_kind=kind, scalar_type=scalar_type, scalar_value=_pointer(literal),
                            left_index=-1, right_index=-1)
                        status, state, error = self._create_state([clause], 0, device)
                        self.assertEqual(status, 0, error)
                        try:
                            # The compiled program must retain its own typed
                            # value after caller storage is mutated and freed.
                            literal[0] = 7
                            del clause, literal
                            status, output, error = self._evaluate(state, columns, len(values))
                            self.assertEqual(status, 0, error)
                            self.assertEqual(output, expected)
                        finally:
                            self.library.tqex_filter_state_destroy(state)
        gc.collect()

    def test_host_owned_comparison_literals_keep_declared_types_on_cpu(self):
        self._check_host_owned_comparison_literals(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_host_owned_comparison_literals_keep_declared_types_on_cuda(self):
        self._check_host_owned_comparison_literals(0)

    def test_cuda_graph_fast_path_is_fail_closed(self):
        source = FILTER_SOURCE.read_text(encoding="utf-8")
        self.assertIn("constexpr bool ENABLE_FILTER_CUDA_GRAPH = false", source)
        self.assertIn("!ENABLE_FILTER_CUDA_GRAPH || !state.graphable", source)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_backend_matches_cpu_exactly(self):
        available, error = self._backend_available(0)
        self.assertTrue(available, error)
        cuda_ne_target = ctypes.c_int32(2)

        clauses = [
            FilterClause(
                kind=FilterClauseKind.COMPARE,
                column_index=0,
                compare_kind=FilterCompareKind.NE,
                scalar_type=FilterScalarType.INT32,
                scalar_value=_pointer(ctypes.pointer(cuda_ne_target)),
                in_values=None,
                in_value_count=0,
                left_index=-1,
                right_index=-1,
            ),
            FilterClause(
                kind=FilterClauseKind.IS_NOT_NULL,
                column_index=1,
                compare_kind=0,
                scalar_type=FilterScalarType.FLOAT32,
                scalar_value=None,
                in_values=None,
                in_value_count=0,
                left_index=-1,
                right_index=-1,
            ),
            FilterClause(
                kind=FilterClauseKind.OR,
                column_index=-1,
                compare_kind=0,
                scalar_type=0,
                scalar_value=None,
                in_values=None,
                in_value_count=0,
                left_index=0,
                right_index=1,
            ),
        ]
        status, state, error = self._create_state(clauses, root_index=2, device_index=0)
        self.assertEqual(status, 0, error)
        try:
            int_values = _scalar_array([1, 2, 2, 4], FilterScalarType.INT32)
            float_values = _scalar_array([0.0, 1.5, 0.0, 2.5], FilterScalarType.FLOAT32)
            validity = (ctypes.c_uint8 * 4)(1, 1, 0, 1)
            columns = [
                FilterColumn(FilterScalarType.INT32, _pointer(int_values), validity),
                FilterColumn(FilterScalarType.FLOAT32, _pointer(float_values), validity),
            ]
            status, output, error = self._evaluate(state, columns, 4)
            self.assertEqual(status, 0, error)
            # Row 2 is NULL in both columns, so UNKNOWN OR FALSE is not kept by WHERE.
            self.assertEqual(output, [1, 1, 0, 1])
        finally:
            self.library.tqex_filter_state_destroy(state)


if __name__ == "__main__":
    unittest.main()
