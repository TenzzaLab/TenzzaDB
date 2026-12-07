import ctypes
import os
import subprocess
import tempfile
import time
import unittest
from decimal import Decimal
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DECIMAL_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_decimal_c_api.cpp"
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
FILTER_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_filter_c_api.cpp"
ERROR_CAPACITY = 256


class DecimalProductSumSpec(ctypes.Structure):
    _fields_ = [
        ("lhs_width", ctypes.c_int32),
        ("lhs_scale", ctypes.c_int32),
        ("rhs_width", ctypes.c_int32),
        ("rhs_scale", ctypes.c_int32),
        ("product_width", ctypes.c_int32),
        ("product_scale", ctypes.c_int32),
        ("aggregate_width", ctypes.c_int32),
        ("aggregate_scale", ctypes.c_int32),
    ]


class AffineProductSumSpec(ctypes.Structure):
    _fields_ = [
        ("lhs_width", ctypes.c_int32),
        ("lhs_scale", ctypes.c_int32),
        ("rhs_width", ctypes.c_int32),
        ("rhs_scale", ctypes.c_int32),
        ("rhs_multiplier", ctypes.c_int64),
        ("rhs_offset", ctypes.c_int64),
        ("product_width", ctypes.c_int32),
        ("product_scale", ctypes.c_int32),
        ("aggregate_width", ctypes.c_int32),
        ("aggregate_scale", ctypes.c_int32),
        ("predicate_bool_slot", ctypes.c_int32),
    ]


class DecimalProductSumResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("scale", ctypes.c_int32),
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


class DecimalProductSumCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library_path = cls._build_library()
        cls.library = ctypes.CDLL(str(cls.library_path))
        cls._configure_decimal_api()
        cls._configure_batch_api()
        cls._configure_filter_api()

    @staticmethod
    def _build_library() -> Path:
        build_dir = Path(tempfile.gettempdir()) / "tqex-decimal-abi-build"
        build_dir.mkdir(parents=True, exist_ok=True)
        library_path = build_dir / "libtqex_decimal_test.so"
        source_mtime = max(path.stat().st_mtime for path in (DECIMAL_SOURCE, BATCH_SOURCE, FILTER_SOURCE))
        if library_path.is_file() and library_path.stat().st_mtime >= source_mtime:
            return library_path

        abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
        include_dirs = [str(PROJECT_ROOT / "native" / "include"), str(PROJECT_ROOT / "native" / "src"), *include_paths()]
        library_dirs = library_paths()
        include_args = [f"-I{path}" for path in include_dirs]
        library_args = [f"-L{path}" for path in library_dirs]
        rpath_args = [f"-Wl,-rpath,{path}" for path in library_dirs]

        torch_lib_dir = library_dirs[0] if library_dirs else None
        if torch_lib_dir is None:
            raise AssertionError("torch library path could not be resolved")

        libs = ["-ltorch", "-ltorch_cpu", "-lc10"]
        torch_lib_path = Path(torch_lib_dir)
        for optional_lib in ("torch_cuda", "c10_cuda"):
            if (torch_lib_path / f"lib{optional_lib}.so").is_file():
                libs.append(f"-l{optional_lib}")

        command = [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            *include_args,
            str(DECIMAL_SOURCE),
            str(BATCH_SOURCE),
            str(FILTER_SOURCE),
            "-o",
            str(library_path),
            *library_args,
            *rpath_args,
            *libs,
        ]
        subprocess.run(command, check=True, cwd=PROJECT_ROOT)
        return library_path

    @classmethod
    def _configure_decimal_api(cls):
        cls.library.tqex_decimal_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_decimal_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_decimal_backend_available.restype = ctypes.c_int32
        cls.library.tqex_decimal_product_sum_state_create.argtypes = [
            ctypes.POINTER(DecimalProductSumSpec),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_decimal_product_sum_state_create.restype = ctypes.c_int32
        cls.library.tqex_decimal_product_sum_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_decimal_product_sum_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_decimal_product_sum_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(DecimalProductSumResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_decimal_product_sum_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_decimal_product_sum_state_destroy.argtypes = [ctypes.c_void_p]
        cls.library.tqex_decimal_affine_product_sum_state_create.argtypes = [
            ctypes.POINTER(AffineProductSumSpec),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_decimal_affine_product_sum_state_create.restype = ctypes.c_int32
        cls.library.tqex_decimal_affine_product_sum_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_decimal_affine_product_sum_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_decimal_affine_product_sum_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(DecimalProductSumResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_decimal_affine_product_sum_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_decimal_affine_product_sum_state_destroy.argtypes = [ctypes.c_void_p]

    @classmethod
    def _configure_batch_api(cls):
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
        cls.library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

    @classmethod
    def _configure_filter_api(cls):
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

    @staticmethod
    def _error_buffer():
        return ctypes.create_string_buffer(ERROR_CAPACITY)

    @staticmethod
    def _buffer_from_values(values, ctype):
        return (ctype * len(values))(*values)

    @staticmethod
    def _decode_int128(result: DecimalProductSumResult) -> int:
        raw = (int(result.int128_upper) & ((1 << 64) - 1)) << 64
        raw |= int(result.int128_lower) & ((1 << 64) - 1)
        if result.int128_upper < 0:
            raw -= 1 << 128
        return raw

    def _create_batch(self, row_count, device_index, lhs, rhs, keep, lhs_validity=None, rhs_validity=None, keep_validity=None):
        batch = ctypes.c_void_p()
        error = self._error_buffer()
        status = self.library.tqex_batch_create(row_count, device_index, ctypes.byref(batch), error, len(error))
        self.assertEqual(status, 0, error.value.decode())

        slot = ctypes.c_int32()
        lhs_values = self._buffer_from_values(lhs, ctypes.c_int64)
        rhs_values = self._buffer_from_values(rhs, ctypes.c_int64)
        keep_values = self._buffer_from_values(keep, ctypes.c_int64)
        lhs_validity_buf = self._buffer_from_values(lhs_validity, ctypes.c_uint8) if lhs_validity is not None else None
        rhs_validity_buf = self._buffer_from_values(rhs_validity, ctypes.c_uint8) if rhs_validity is not None else None
        keep_validity_buf = self._buffer_from_values(keep_validity, ctypes.c_uint8) if keep_validity is not None else None

        status = self.library.tqex_batch_add_column(
            batch,
            lhs_values,
            2,
            lhs_validity_buf,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        lhs_slot = slot.value

        status = self.library.tqex_batch_add_column(
            batch,
            rhs_values,
            2,
            rhs_validity_buf,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        rhs_slot = slot.value

        status = self.library.tqex_batch_add_column(
            batch,
            keep_values,
            2,
            keep_validity_buf,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        keep_slot = slot.value

        return batch, lhs_slot, rhs_slot, keep_slot

    def _create_affine_batch(
        self,
        row_count,
        device_index,
        lhs,
        rhs,
        predicate,
        lhs_validity=None,
        rhs_validity=None,
        predicate_validity=None,
    ):
        batch = ctypes.c_void_p()
        error = self._error_buffer()
        status = self.library.tqex_batch_create(row_count, device_index, ctypes.byref(batch), error, len(error))
        self.assertEqual(status, 0, error.value.decode())

        slot = ctypes.c_int32()
        lhs_values = self._buffer_from_values(lhs, ctypes.c_int64)
        rhs_values = self._buffer_from_values(rhs, ctypes.c_int64)
        predicate_values = self._buffer_from_values(predicate, ctypes.c_bool)
        lhs_validity_buf = self._buffer_from_values(lhs_validity, ctypes.c_uint8) if lhs_validity is not None else None
        rhs_validity_buf = self._buffer_from_values(rhs_validity, ctypes.c_uint8) if rhs_validity is not None else None
        predicate_validity_buf = (
            self._buffer_from_values(predicate_validity, ctypes.c_uint8)
            if predicate_validity is not None
            else None
        )

        status = self.library.tqex_batch_add_column(
            batch,
            lhs_values,
            2,
            lhs_validity_buf,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        lhs_slot = slot.value

        status = self.library.tqex_batch_add_column(
            batch,
            rhs_values,
            2,
            rhs_validity_buf,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        rhs_slot = slot.value

        status = self.library.tqex_batch_add_column(
            batch,
            predicate_values,
            5,
            predicate_validity_buf,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        predicate_slot = slot.value

        return batch, lhs_slot, rhs_slot, predicate_slot

    def _create_decimal_state(self, spec, device_index):
        state = ctypes.c_void_p()
        error = self._error_buffer()
        status = self.library.tqex_decimal_product_sum_state_create(
            ctypes.byref(spec), device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return state

    def _run_product_sum(self, batch, lhs_slot, rhs_slot, spec, device_index):
        state = self._create_decimal_state(spec, device_index)
        error = self._error_buffer()
        try:
            status = self.library.tqex_decimal_product_sum_state_update_batch(
                state, batch, lhs_slot, rhs_slot, error, len(error)
            )
            return state, status, error.value.decode()
        except Exception:
            self.library.tqex_decimal_product_sum_state_destroy(state)
            raise

    def _finalize(self, state):
        error = self._error_buffer()
        result = DecimalProductSumResult()
        status = self.library.tqex_decimal_product_sum_state_finalize(
            state, ctypes.byref(result), error, len(error)
        )
        return status, result, error.value.decode()

    def _create_affine_state(self, spec, device_index):
        state = ctypes.c_void_p()
        error = self._error_buffer()
        status = self.library.tqex_decimal_affine_product_sum_state_create(
            ctypes.byref(spec), device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return state

    def _run_affine_product_sum(self, batch, lhs_slot, rhs_slot, predicate_slot, spec, device_index):
        state = self._create_affine_state(spec, device_index)
        error = self._error_buffer()
        try:
            status = self.library.tqex_decimal_affine_product_sum_state_update_batch(
                state, batch, lhs_slot, rhs_slot, predicate_slot, error, len(error)
            )
            return state, status, error.value.decode()
        except Exception:
            self.library.tqex_decimal_affine_product_sum_state_destroy(state)
            raise

    def _apply_keep_filter(self, batch, keep_slot, device_index, keep_value=1):
        keep_scalar = ctypes.c_int64(keep_value)
        clause = FilterClause(
            kind=1,
            column_index=0,
            compare_kind=1,
            scalar_type=2,
            scalar_value=ctypes.cast(ctypes.byref(keep_scalar), ctypes.c_void_p),
            in_values=None,
            in_value_count=0,
            left_index=0,
            right_index=0,
        )
        filter_state = ctypes.c_void_p()
        error = self._error_buffer()
        status = self.library.tqex_filter_state_create(
            ctypes.byref(clause), 1, 0, device_index, ctypes.byref(filter_state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            slots = self._buffer_from_values([keep_slot], ctypes.c_int32)
            status = self.library.tqex_filter_state_evaluate_batch(
                filter_state, batch, slots, 1, error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
        finally:
            self.library.tqex_filter_state_destroy(filter_state)

    def test_cpu_selection_validity_and_sum(self):
        spec = DecimalProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
        )
        lhs = [10000, 20000, 30000, 40000, 50000, 60000]
        rhs = [5, 7, 9, 11, 13, 15]
        keep = [1, 0, 1, 1, 1, 1]
        lhs_validity = [1, 1, 0, 1, 1, 1]
        rhs_validity = [1, 1, 1, 0, 1, 1]
        batch, lhs_slot, rhs_slot, keep_slot = self._create_batch(
            len(lhs), -1, lhs, rhs, keep, lhs_validity, rhs_validity
        )
        try:
            self._apply_keep_filter(batch, keep_slot, -1)
            state, status, error = self._run_product_sum(batch, lhs_slot, rhs_slot, spec, -1)
            self.assertEqual(status, 0, error)
            try:
                status, result, error = self._finalize(state)
                self.assertEqual(status, 0, error)
                self.assertEqual(result.is_null, 0)
                self.assertEqual(result.width, 38)
                self.assertEqual(result.scale, 4)
                expected = lhs[0] * rhs[0] + lhs[4] * rhs[4] + lhs[5] * rhs[5]
                self.assertEqual(self._decode_int128(result), expected)
            finally:
                self.library.tqex_decimal_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_product_overflow_boundary(self):
        spec = DecimalProductSumSpec(
            lhs_width=10,
            lhs_scale=2,
            rhs_width=10,
            rhs_scale=2,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
        )
        lhs = [3_037_000_500, 3_037_000_500]
        rhs = [3_037_000_500, 3_037_000_500]
        keep = [1, 1]
        batch, lhs_slot, rhs_slot, keep_slot = self._create_batch(len(lhs), -1, lhs, rhs, keep)
        try:
            self._apply_keep_filter(batch, keep_slot, -1)
            state, status, error = self._run_product_sum(batch, lhs_slot, rhs_slot, spec, -1)
            self.assertNotEqual(status, 0)
            self.assertIn("decimal carrier or product exceeds", error)
            self.library.tqex_decimal_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_int64_min_operand_is_rejected(self):
        spec = DecimalProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
        )
        lhs = [-9223372036854775808]
        rhs = [1]
        keep = [1]
        batch, lhs_slot, rhs_slot, keep_slot = self._create_batch(len(lhs), -1, lhs, rhs, keep)
        try:
            self._apply_keep_filter(batch, keep_slot, -1)
            state, status, error = self._run_product_sum(batch, lhs_slot, rhs_slot, spec, -1)
            self.assertNotEqual(status, 0)
            self.assertIn("decimal carrier or product exceeds", error)
            self.library.tqex_decimal_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_aggregate_overflow_with_small_result_width(self):
        spec = DecimalProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            product_width=18,
            product_scale=4,
            aggregate_width=18,
            aggregate_scale=4,
        )
        lhs = [10**9] * 11
        rhs = [10**8] * 11
        keep = [1] * 11
        batch, lhs_slot, rhs_slot, keep_slot = self._create_batch(len(lhs), -1, lhs, rhs, keep)
        try:
            self._apply_keep_filter(batch, keep_slot, -1)
            state, status, error = self._run_product_sum(batch, lhs_slot, rhs_slot, spec, -1)
            self.assertEqual(status, 0, error)
            try:
                status, result, error = self._finalize(state)
                self.assertNotEqual(status, 0)
                self.assertIn("aggregate width", error)
            finally:
                self.library.tqex_decimal_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_parity(self):
        spec = DecimalProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
        )
        lhs = [10000, 20000, 30000, 40000]
        rhs = [5, 7, 9, 11]
        keep = [1, 1, 0, 1]
        batch, lhs_slot, rhs_slot, keep_slot = self._create_batch(len(lhs), -1, lhs, rhs, keep)
        try:
            self._apply_keep_filter(batch, keep_slot, -1)
            state, status, error = self._run_product_sum(batch, lhs_slot, rhs_slot, spec, -1)
            self.assertEqual(status, 0, error)
            try:
                status, result, error = self._finalize(state)
                self.assertEqual(status, 0, error)
                expected = lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[3] * rhs[3]
                self.assertEqual(self._decode_int128(result), expected)
            finally:
                self.library.tqex_decimal_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_large_batch_smoke_and_timing(self):
        spec = DecimalProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
        )
        row_count = 200_000
        lhs = [12_345_678] * row_count
        rhs = [2_500] * row_count
        keep = [1] * row_count
        batch, lhs_slot, rhs_slot, keep_slot = self._create_batch(row_count, -1, lhs, rhs, keep)
        try:
            self._apply_keep_filter(batch, keep_slot, -1)
            state = self._create_decimal_state(spec, -1)
            error = self._error_buffer()
            start = time.perf_counter()
            try:
                status = self.library.tqex_decimal_product_sum_state_update_batch(
                    state, batch, lhs_slot, rhs_slot, error, len(error)
                )
                self.assertEqual(status, 0, error.value.decode())
                status, result, error_text = self._finalize(state)
                self.assertEqual(status, 0, error_text)
                expected = row_count * lhs[0] * rhs[0]
                self.assertEqual(self._decode_int128(result), expected)
            finally:
                elapsed = time.perf_counter() - start
                self.library.tqex_decimal_product_sum_state_destroy(state)
            self.assertLess(elapsed, 30.0)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_affine_version_and_selection_validity_exactness(self):
        self.assertEqual(self.library.tqex_decimal_c_api_version(), 2)
        spec = AffineProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            rhs_multiplier=-1,
            rhs_offset=10000,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
            predicate_bool_slot=-1,
        )
        lhs = [10000, 20000, 30000, 40000, 50000]
        rhs = [5, 7, 9, 11, 13]
        predicate = [True, True, True, False, True]
        lhs_validity = [1, 1, 0, 1, 1]
        rhs_validity = [1, 1, 1, 0, 1]
        predicate_validity = [1, 1, 1, 1, 0]
        batch, lhs_slot, rhs_slot, predicate_slot = self._create_affine_batch(
            len(lhs),
            -1,
            lhs,
            rhs,
            predicate,
            lhs_validity,
            rhs_validity,
            predicate_validity,
        )
        try:
            state, status, error = self._run_affine_product_sum(
                batch, lhs_slot, rhs_slot, predicate_slot, spec, -1
            )
            self.assertEqual(status, 0, error)
            try:
                status, result, error = self._finalize(state)
                self.assertEqual(status, 0, error)
                self.assertEqual(result.is_null, 0)
                expected = lhs[0] * (10000 - rhs[0]) + lhs[1] * (10000 - rhs[1])
                self.assertEqual(self._decode_int128(result), expected)
            finally:
                self.library.tqex_decimal_affine_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_affine_empty_and_all_null_finalize_as_null(self):
        spec = AffineProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            rhs_multiplier=-1,
            rhs_offset=10000,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
            predicate_bool_slot=-1,
        )
        lhs = [10000, 20000]
        rhs = [5, 7]
        predicate = [False, False]
        batch, lhs_slot, rhs_slot, predicate_slot = self._create_affine_batch(
            len(lhs), -1, lhs, rhs, predicate
        )
        try:
            state, status, error = self._run_affine_product_sum(
                batch, lhs_slot, rhs_slot, predicate_slot, spec, -1
            )
            self.assertEqual(status, 0, error)
            try:
                status, result, error = self._finalize(state)
                self.assertEqual(status, 0, error)
                self.assertEqual(result.is_null, 1)
            finally:
                self.library.tqex_decimal_affine_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_affine_overflow_boundary_is_rejected(self):
        spec = AffineProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            rhs_multiplier=1,
            rhs_offset=10**18,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
            predicate_bool_slot=-1,
        )
        lhs = [1]
        rhs = [0]
        predicate = [True]
        batch, lhs_slot, rhs_slot, predicate_slot = self._create_affine_batch(
            len(lhs), -1, lhs, rhs, predicate
        )
        try:
            state, status, error = self._run_affine_product_sum(
                batch, lhs_slot, rhs_slot, predicate_slot, spec, -1
            )
            self.assertNotEqual(status, 0)
            self.assertIn("affine rhs", error)
            self.library.tqex_decimal_affine_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_affine_multi_morsel_streams_across_multiple_updates(self):
        spec = AffineProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            rhs_multiplier=-1,
            rhs_offset=10000,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
            predicate_bool_slot=-1,
        )
        first_batch, first_lhs, first_rhs, first_predicate = self._create_affine_batch(
            3,
            -1,
            [10000, 20000, 30000],
            [5, 7, 9],
            [True, True, False],
        )
        second_batch, second_lhs, second_rhs, second_predicate = self._create_affine_batch(
            4,
            -1,
            [40000, 50000, 60000, 70000],
            [11, 13, 15, 17],
            [True, False, True, True],
        )
        state = self._create_affine_state(spec, -1)
        error = self._error_buffer()
        try:
            status = self.library.tqex_decimal_affine_product_sum_state_update_batch(
                state, first_batch, first_lhs, first_rhs, first_predicate, error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            status = self.library.tqex_decimal_affine_product_sum_state_update_batch(
                state, second_batch, second_lhs, second_rhs, second_predicate, error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            status, result, error = self._finalize(state)
            self.assertEqual(status, 0, error)
            expected = (
                10000 * (10000 - 5)
                + 20000 * (10000 - 7)
                + 40000 * (10000 - 11)
                + 60000 * (10000 - 15)
                + 70000 * (10000 - 17)
            )
            self.assertEqual(self._decode_int128(result), expected)
        finally:
            self.library.tqex_decimal_affine_product_sum_state_destroy(state)
            self.library.tqex_batch_destroy(first_batch)
            self.library.tqex_batch_destroy(second_batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_affine_cuda_parity(self):
        spec = AffineProductSumSpec(
            lhs_width=18,
            lhs_scale=2,
            rhs_width=18,
            rhs_scale=2,
            rhs_multiplier=-1,
            rhs_offset=10000,
            product_width=18,
            product_scale=4,
            aggregate_width=38,
            aggregate_scale=4,
            predicate_bool_slot=-1,
        )
        lhs = [10000, 20000, 30000, 40000]
        rhs = [5, 7, 9, 11]
        predicate = [True, False, True, True]
        batch, lhs_slot, rhs_slot, predicate_slot = self._create_affine_batch(
            len(lhs), 0, lhs, rhs, predicate
        )
        try:
            state, status, error = self._run_affine_product_sum(
                batch, lhs_slot, rhs_slot, predicate_slot, spec, 0
            )
            self.assertEqual(status, 0, error)
            try:
                status, result, error = self._finalize(state)
                self.assertEqual(status, 0, error)
                expected = lhs[0] * (10000 - rhs[0]) + lhs[2] * (10000 - rhs[2]) + lhs[3] * (
                    10000 - rhs[3]
                )
                self.assertEqual(self._decode_int128(result), expected)
            finally:
                self.library.tqex_decimal_affine_product_sum_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)


if __name__ == "__main__":
    unittest.main()
