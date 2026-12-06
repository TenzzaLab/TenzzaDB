import ctypes
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = PROJECT_ROOT / "native" / "src" / "tqex_linear_aggregate_c_api.cpp"
SOURCE_DEPENDENCIES = (
    SOURCE_FILE,
    PROJECT_ROOT / "native" / "src" / "tqex_batch_internal.hpp",
    PROJECT_ROOT / "native" / "include" / "tqex_batch_c_api.h",
    PROJECT_ROOT / "native" / "include" / "tqex_linear_aggregate_c_api.h",
)
DEFAULT_LINEAR_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_linear_aggregate.so"
DEFAULT_NATIVE_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class LinearAggregateSpec(ctypes.Structure):
    _fields_ = [
        ("scale", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class LinearAggregateResult(ctypes.Structure):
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


class LinearAggregateCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.linear_library_path = cls._resolve_linear_library()
        cls.linear_library = ctypes.CDLL(str(cls.linear_library_path))
        cls.native_library_path = cls._resolve_native_library()
        cls.native_library = ctypes.CDLL(str(cls.native_library_path))

        cls.linear_library.tqex_linear_aggregate_c_api_version.restype = ctypes.c_uint32
        cls.linear_library.tqex_linear_aggregate_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.linear_library.tqex_linear_aggregate_backend_available.restype = ctypes.c_int32
        cls.linear_library.tqex_linear_aggregate_state_create.argtypes = [
            ctypes.POINTER(LinearAggregateSpec),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.linear_library.tqex_linear_aggregate_state_create.restype = ctypes.c_int32
        cls.linear_library.tqex_linear_aggregate_state_create_filtered.argtypes = [
            ctypes.POINTER(LinearAggregateSpec),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.linear_library.tqex_linear_aggregate_state_create_filtered.restype = ctypes.c_int32
        cls.linear_library.tqex_linear_aggregate_state_update.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.linear_library.tqex_linear_aggregate_state_update.restype = ctypes.c_int32
        cls.linear_library.tqex_linear_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.linear_library.tqex_linear_aggregate_state_update_batch.restype = ctypes.c_int32
        cls.linear_library.tqex_linear_aggregate_state_update_batch_filtered.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.linear_library.tqex_linear_aggregate_state_update_batch_filtered.restype = ctypes.c_int32
        cls.linear_library.tqex_linear_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(LinearAggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.linear_library.tqex_linear_aggregate_state_finalize.restype = ctypes.c_int32
        cls.linear_library.tqex_linear_aggregate_state_destroy.argtypes = [ctypes.c_void_p]

        cls.native_library.tqex_batch_c_api_version.restype = ctypes.c_uint32
        cls.native_library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.native_library.tqex_batch_create.restype = ctypes.c_int32
        cls.native_library.tqex_batch_add_column.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.native_library.tqex_batch_add_column.restype = ctypes.c_int32
        cls.native_library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
        cls.native_library.tqex_filter_state_create.argtypes = [
            ctypes.POINTER(FilterClause),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.native_library.tqex_filter_state_create.restype = ctypes.c_int32
        cls.native_library.tqex_filter_state_evaluate_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.native_library.tqex_filter_state_evaluate_batch.restype = ctypes.c_int32
        cls.native_library.tqex_filter_state_destroy.argtypes = [ctypes.c_void_p]

    @staticmethod
    def _resolve_linear_library() -> Path:
        env_library = os.environ.get("TQEX_LINEAR_AGGREGATE_LIBRARY")
        if env_library:
            path = Path(env_library).expanduser().resolve()
            if not path.is_file():
                raise AssertionError(f"linear aggregate library not found: {path}")
            return path

        if DEFAULT_LINEAR_LIBRARY.is_file():
            return DEFAULT_LINEAR_LIBRARY.resolve()

        build_dir = Path(tempfile.gettempdir()) / "tqex-linear-aggregate-build"
        build_dir.mkdir(parents=True, exist_ok=True)
        library_path = build_dir / "libtqex_linear_aggregate.so"
        newest_source_mtime = max(path.stat().st_mtime for path in SOURCE_DEPENDENCIES)
        if library_path.is_file() and library_path.stat().st_mtime >= newest_source_mtime:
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
            str(SOURCE_FILE),
            "-o",
            str(library_path),
            *library_args,
            *rpath_args,
            *libs,
        ]
        subprocess.run(command, check=True, cwd=PROJECT_ROOT)
        return library_path

    @staticmethod
    def _resolve_native_library() -> Path:
        env_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        if env_library:
            path = Path(env_library).expanduser().resolve()
            if not path.is_file():
                raise AssertionError(f"native library not found: {path}")
            return path
        if DEFAULT_NATIVE_LIBRARY.is_file():
            return DEFAULT_NATIVE_LIBRARY.resolve()
        raise unittest.SkipTest("LibTorch shared library has not been built")

    @staticmethod
    def _decode_int128(result: LinearAggregateResult) -> int:
        raw = (int(result.int128_upper) & ((1 << 64) - 1)) << 64
        raw |= int(result.int128_lower) & ((1 << 64) - 1)
        if result.int128_upper < 0:
            raw -= 1 << 128
        return raw

    @staticmethod
    def _buffer_from_values(values, ctype):
        return (ctype * len(values))(*values)

    @staticmethod
    def _error_buffer():
        return ctypes.create_string_buffer(ERROR_CAPACITY)

    def _backend_available(self, device_index):
        error = self._error_buffer()
        available = self.linear_library.tqex_linear_aggregate_backend_available(
            device_index, error, len(error)
        )
        return available == 1, error.value.decode("utf-8", errors="replace")

    def _create_state(self, specs, scalar_type, device_index=-1):
        state = ctypes.c_void_p()
        error = self._error_buffer()
        spec_array = (LinearAggregateSpec * len(specs))(*specs)
        status = self.linear_library.tqex_linear_aggregate_state_create(
            spec_array, len(specs), scalar_type, device_index, ctypes.byref(state), error, len(error)
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def _create_filtered_state(
        self, specs, scalar_type, compare_kind, int64_value=0, double_value=0.0,
        device_index=-1,
    ):
        state = ctypes.c_void_p()
        error = self._error_buffer()
        spec_array = (LinearAggregateSpec * len(specs))(*specs)
        status = self.linear_library.tqex_linear_aggregate_state_create_filtered(
            spec_array,
            len(specs),
            scalar_type,
            device_index,
            compare_kind,
            int64_value,
            double_value,
            ctypes.byref(state),
            error,
            len(error),
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def _update_state(self, state, values, count, validity=None):
        error = self._error_buffer()
        pointer = ctypes.cast(values, ctypes.c_void_p) if values is not None else None
        validity_ptr = ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
        status = self.linear_library.tqex_linear_aggregate_state_update(
            state, pointer, count, validity_ptr, error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def _finalize_state(self, state, spec_count):
        results = (LinearAggregateResult * spec_count)()
        error = self._error_buffer()
        status = self.linear_library.tqex_linear_aggregate_state_finalize(
            state, results, spec_count, error, len(error)
        )
        return status, list(results), error.value.decode("utf-8", errors="replace")

    def _create_batch(self, row_count, device_index=-1):
        batch = ctypes.c_void_p()
        error = self._error_buffer()
        status = self.native_library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        return status, batch, error.value.decode("utf-8", errors="replace")

    def _add_batch_column(self, batch, values, scalar_type, validity=None):
        slot = ctypes.c_int32(-1)
        error = self._error_buffer()
        status = self.native_library.tqex_batch_add_column(
            batch,
            ctypes.cast(values, ctypes.c_void_p) if values is not None else None,
            scalar_type,
            validity,
            ctypes.byref(slot),
            error,
            len(error),
        )
        return status, slot.value, error.value.decode("utf-8", errors="replace")

    def _create_filter_state(self, clauses, root_index=0, device_index=-1):
        filter_state = ctypes.c_void_p()
        error = self._error_buffer()
        clause_array = (FilterClause * len(clauses))(*clauses)
        status = self.native_library.tqex_filter_state_create(
            clause_array, len(clauses), root_index, device_index, ctypes.byref(filter_state), error, len(error)
        )
        return status, filter_state, error.value.decode("utf-8", errors="replace")

    def _evaluate_filter_batch(self, filter_state, batch, column_slots):
        slot_array = (ctypes.c_int32 * len(column_slots))(*column_slots)
        error = self._error_buffer()
        status = self.native_library.tqex_filter_state_evaluate_batch(
            filter_state, batch, slot_array, len(column_slots), error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def test_version_and_cpu_backend_health(self):
        self.assertEqual(self.linear_library.tqex_linear_aggregate_c_api_version(), 2)
        available, error = self._backend_available(-1)
        self.assertTrue(available, error)

    def test_cuda_backend_probe_is_safe_without_runtime(self):
        available, error = self._backend_available(0)
        if torch.cuda.is_available():
            self.assertTrue(available, error)
        else:
            self.assertFalse(available)
            self.assertIsInstance(error, str)

    def test_integer_affine_finalize_and_overflow_exactness(self):
        specs = [
            LinearAggregateSpec(1, 0),
            LinearAggregateSpec(2, -3),
            LinearAggregateSpec(0, 7),
        ]
        status, state, error = self._create_state(specs, scalar_type=2)
        self.assertEqual(status, 0, error)
        try:
            values = self._buffer_from_values([2**63 - 1, 1, 9, -5], ctypes.c_int64)
            validity = self._buffer_from_values([1, 1, 0, 1], ctypes.c_uint8)
            status, error = self._update_state(state, values, 4, validity=validity)
            self.assertEqual(status, 0, error)
            status, results, error = self._finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].value_kind, 3)
            self.assertEqual(self._decode_int128(results[0]), 2**63 - 5)
            self.assertEqual(self._decode_int128(results[1]), 2**64 - 19)
            self.assertEqual(self._decode_int128(results[2]), 21)
        finally:
            self.linear_library.tqex_linear_aggregate_state_destroy(state)

    def test_streaming_updates_and_null_semantics(self):
        specs = [
            LinearAggregateSpec(1, 0),
            LinearAggregateSpec(1, 2),
        ]
        status, state, error = self._create_state(specs, scalar_type=1)
        self.assertEqual(status, 0, error)
        try:
            first = self._buffer_from_values([1, 2, 3], ctypes.c_int32)
            first_validity = self._buffer_from_values([1, 0, 1], ctypes.c_uint8)
            self.assertEqual(self._update_state(state, first, 3, validity=first_validity)[0], 0)

            second = self._buffer_from_values([4, 5], ctypes.c_int32)
            self.assertEqual(self._update_state(state, second, 2)[0], 0)

            status, results, error = self._finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(self._decode_int128(results[0]), 13)
            self.assertEqual(self._decode_int128(results[1]), 21)
        finally:
            self.linear_library.tqex_linear_aggregate_state_destroy(state)

    def test_empty_state_finalizes_nulls(self):
        specs = [
            LinearAggregateSpec(1, 0),
            LinearAggregateSpec(3, 4),
        ]
        status, state, error = self._create_state(specs, scalar_type=4)
        self.assertEqual(status, 0, error)
        try:
            status, results, error = self._finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertTrue(results[0].is_null)
            self.assertEqual(results[0].value_kind, 2)
            self.assertTrue(results[1].is_null)
            self.assertEqual(results[1].value_kind, 2)
        finally:
            self.linear_library.tqex_linear_aggregate_state_destroy(state)

    def test_float_outputs_and_validity_mask(self):
        specs = [
            LinearAggregateSpec(2, -1),
            LinearAggregateSpec(0, 5),
        ]
        status, state, error = self._create_state(specs, scalar_type=4)
        self.assertEqual(status, 0, error)
        try:
            values = self._buffer_from_values([1.5, 2.5, 3.5, 4.5], ctypes.c_double)
            validity = self._buffer_from_values([1, 0, 1, 1], ctypes.c_uint8)
            self.assertEqual(self._update_state(state, values, 4, validity=validity)[0], 0)

            status, results, error = self._finalize_state(state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].value_kind, 2)
            self.assertAlmostEqual(results[0].double_value, 16.0)
            self.assertAlmostEqual(results[1].double_value, 15.0)
        finally:
            self.linear_library.tqex_linear_aggregate_state_destroy(state)

    def test_resident_batch_selection_and_validity(self):
        batch_status, batch, error = self._create_batch(4)
        self.assertEqual(batch_status, 0, error)
        filter_state = ctypes.c_void_p()
        linear_state = ctypes.c_void_p()
        try:
            values = self._buffer_from_values([10, 20, 30, 40], ctypes.c_int64)
            validity = self._buffer_from_values([1, 0, 1, 1], ctypes.c_uint8)
            add_status, slot, error = self._add_batch_column(batch, values, 2, validity=validity)
            self.assertEqual(add_status, 0, error)
            self.assertEqual(slot, 0)

            threshold = ctypes.c_int64(15)
            clauses = [
                FilterClause(
                    kind=1,
                    column_index=0,
                    compare_kind=5,
                    scalar_type=2,
                    scalar_value=ctypes.cast(ctypes.pointer(threshold), ctypes.c_void_p),
                    in_values=None,
                    in_value_count=0,
                    left_index=-1,
                    right_index=-1,
                )
            ]
            status, filter_state, error = self._create_filter_state(clauses)
            self.assertEqual(status, 0, error)
            self.assertEqual(self._evaluate_filter_batch(filter_state, batch, [slot])[0], 0)

            specs = [LinearAggregateSpec(1, 2), LinearAggregateSpec(2, 0)]
            status, linear_state, error = self._create_state(specs, scalar_type=2)
            self.assertEqual(status, 0, error)

            update_error = self._error_buffer()
            status = self.linear_library.tqex_linear_aggregate_state_update_batch(
                linear_state, batch, slot, update_error, len(update_error)
            )
            self.assertEqual(status, 0)

            status, results, error = self._finalize_state(linear_state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(self._decode_int128(results[0]), 74)
            self.assertEqual(self._decode_int128(results[1]), 140)
        finally:
            if filter_state:
                self.native_library.tqex_filter_state_destroy(filter_state)
            if linear_state:
                self.linear_library.tqex_linear_aggregate_state_destroy(linear_state)
            self.native_library.tqex_batch_destroy(batch)

    def test_filtered_affine_aggregate_fuses_compare_selection_sum_and_count(self):
        batch_status, batch, error = self._create_batch(5)
        self.assertEqual(batch_status, 0, error)
        linear_state = ctypes.c_void_p()
        try:
            values = self._buffer_from_values([10, 20, 30, 40, 50], ctypes.c_int64)
            validity = self._buffer_from_values([1, 0, 1, 1, 1], ctypes.c_uint8)
            add_status, slot, error = self._add_batch_column(batch, values, 2, validity=validity)
            self.assertEqual(add_status, 0, error)

            specs = [LinearAggregateSpec(1, 2), LinearAggregateSpec(2, 0)]
            status, linear_state, error = self._create_filtered_state(
                specs, scalar_type=2, compare_kind=5, int64_value=15
            )
            self.assertEqual(status, 0, error)

            update_error = self._error_buffer()
            status = self.linear_library.tqex_linear_aggregate_state_update_batch_filtered(
                linear_state, batch, slot, update_error, len(update_error)
            )
            self.assertEqual(status, 0, update_error.value.decode())

            status, results, error = self._finalize_state(linear_state, len(specs))
            self.assertEqual(status, 0, error)
            self.assertEqual(self._decode_int128(results[0]), 126)
            self.assertEqual(self._decode_int128(results[1]), 240)
        finally:
            if linear_state:
                self.linear_library.tqex_linear_aggregate_state_destroy(linear_state)
            self.native_library.tqex_batch_destroy(batch)

    def test_malformed_slot_and_device_mismatch(self):
        batch_status, batch, error = self._create_batch(3)
        self.assertEqual(batch_status, 0, error)
        linear_state = ctypes.c_void_p()
        try:
            values = self._buffer_from_values([1, 2, 3], ctypes.c_int64)
            self.assertEqual(self._add_batch_column(batch, values, 2)[0], 0)

            specs = [LinearAggregateSpec(1, 0)]
            status, linear_state, error = self._create_state(specs, scalar_type=2)
            self.assertEqual(status, 0, error)

            bad_slot_error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.linear_library.tqex_linear_aggregate_state_update_batch(
                linear_state, batch, 99, bad_slot_error, len(bad_slot_error)
            )
            self.assertNotEqual(status, 0)
            self.assertIn("out of range", bad_slot_error.value.decode("utf-8", errors="replace"))

            if torch.cuda.is_available():
                available, error = self._backend_available(0)
                self.assertTrue(available, error)
                gpu_batch_status, gpu_batch, error = self._create_batch(3, device_index=0)
                self.assertEqual(gpu_batch_status, 0, error)
                try:
                    gpu_values = self._buffer_from_values([1, 2, 3], ctypes.c_int64)
                    self.assertEqual(self._add_batch_column(gpu_batch, gpu_values, 2)[0], 0)
                    mismatch_error = ctypes.create_string_buffer(ERROR_CAPACITY)
                    mismatch_status = self.linear_library.tqex_linear_aggregate_state_update_batch(
                        linear_state, gpu_batch, 0, mismatch_error, len(mismatch_error)
                    )
                    self.assertNotEqual(mismatch_status, 0)
                    self.assertIn("device", mismatch_error.value.decode("utf-8", errors="replace"))
                finally:
                    self.native_library.tqex_batch_destroy(gpu_batch)
        finally:
            if linear_state:
                self.linear_library.tqex_linear_aggregate_state_destroy(linear_state)
            self.native_library.tqex_batch_destroy(batch)

    def test_q30_like_ninety_output_smoke(self):
        spec_count = 90
        specs = [LinearAggregateSpec(index - 45, 3 - (index % 7)) for index in range(spec_count)]
        status, state, error = self._create_state(specs, scalar_type=2)
        self.assertEqual(status, 0, error)
        try:
            row_count = 100_000
            values = self._buffer_from_values([(index % 17) - 8 for index in range(row_count)], ctypes.c_int64)
            status, error = self._update_state(state, values, row_count)
            self.assertEqual(status, 0, error)
            status, results, error = self._finalize_state(state, spec_count)
            self.assertEqual(status, 0, error)

            base_sum = sum((index % 17) - 8 for index in range(row_count))
            expected_count = row_count
            self.assertEqual(len(results), spec_count)
            self.assertEqual(self._decode_int128(results[0]), specs[0].scale * base_sum + specs[0].offset * expected_count)
            self.assertEqual(self._decode_int128(results[17]), specs[17].scale * base_sum + specs[17].offset * expected_count)
            self.assertEqual(self._decode_int128(results[89]), specs[89].scale * base_sum + specs[89].offset * expected_count)
        finally:
            self.linear_library.tqex_linear_aggregate_state_destroy(state)


if __name__ == "__main__":
    unittest.main()
