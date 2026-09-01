import ctypes
import hashlib
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HASH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_hash_join_c_api.cpp"
HASH_HEADER = PROJECT_ROOT / "native" / "include" / "tqex_hash_join_c_api.h"
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
FILTER_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_filter_c_api.cpp"
STRING_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_c_api.cpp"
LINEAR_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_linear_aggregate_c_api.cpp"
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


def _native_hash_join_build_inputs():
    sources = (
        HASH_SOURCE,
        BATCH_SOURCE,
        FILTER_SOURCE,
        STRING_SOURCE,
        LINEAR_SOURCE,
    )
    headers = tuple(sorted((PROJECT_ROOT / "native" / "include").glob("*.h")))
    internal_headers = tuple(sorted((PROJECT_ROOT / "native" / "src").glob("*.hpp")))
    return sources + headers + internal_headers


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
        ("reserved", ctypes.c_int32),
        ("dictionary_code", ctypes.c_int32),
        ("reserved2", ctypes.c_int32),
        ("literal", StringLiteral),
    ]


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


class HashJoinKeySpec(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("values", ctypes.c_void_p),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
    ]


class HashJoinResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("join_kind", ctypes.c_int32),
        ("output_count", ctypes.c_int64),
        ("matched_build_count", ctypes.c_int64),
        ("unmatched_build_count", ctypes.c_int64),
        ("marker_count", ctypes.c_int64),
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


def _build_temp_library() -> Path:
    digest = hashlib.sha256()
    digest.update(str(torch.__version__).encode("utf-8"))
    digest.update(str(torch._C._GLIBCXX_USE_CXX11_ABI).encode("ascii"))
    digest.update(os.environ.get("CXX", "c++").encode("utf-8"))
    for path in _native_hash_join_build_inputs():
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode("utf-8"))
        digest.update(path.read_bytes())
    build_dir = Path(
        tempfile.mkdtemp(prefix=f"tqex-hash-{digest.hexdigest()[:16]}-")
    )
    output = build_dir / "libtqex_hash_join_c_api.so"

    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    include_dirs = [PROJECT_ROOT / "native" / "include"] + [Path(path) for path in include_paths()]
    library_dirs = [Path(path) for path in library_paths()]
    if torch_lib not in library_dirs:
        library_dirs.append(torch_lib)

    cmd = [
        "c++",
        "-shared",
        "-fPIC",
        "-std=c++17",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        "-o",
        str(output),
        str(BATCH_SOURCE),
        str(FILTER_SOURCE),
        str(STRING_SOURCE),
        str(LINEAR_SOURCE),
        str(HASH_SOURCE),
    ]
    for include_dir in include_dirs:
        cmd.extend(["-I", str(include_dir)])
    for library_dir in library_dirs:
        cmd.extend(["-L", str(library_dir)])
    cmd.extend(
        [
            "-Wl,-rpath," + str(torch_lib),
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-lc10",
            "-lc10_cuda",
            "-ltorch_nvshmem",
        ]
    )
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            "failed to build temp hash-join library\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return output


class HashJoinCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        path = Path(configured_library or DEFAULT_LIBRARY).resolve()
        try:
            if not configured_library:
                newest_input = max(
                    input_path.stat().st_mtime_ns
                    for input_path in _native_hash_join_build_inputs()
                )
                if not path.is_file() or path.stat().st_mtime_ns < newest_input:
                    raise AttributeError("default hash join library is stale")
            library = ctypes.CDLL(str(path))
            library.tqex_hash_join_c_api_version.restype = ctypes.c_uint32
            if library.tqex_hash_join_c_api_version() != 5:
                raise AttributeError("hash join ABI version mismatch")
            getattr(library, "tqex_hash_join_execute_batch")
            getattr(library, "tqex_hash_join_execute_batch_project")
            getattr(library, "tqex_hash_join_state_create")
            getattr(library, "tqex_hash_join_state_build_update_batch")
            getattr(library, "tqex_hash_join_state_finalize_build")
            getattr(library, "tqex_hash_join_state_probe_batch_project")
            getattr(library, "tqex_string_c_api_version")
            getattr(library, "tqex_linear_aggregate_c_api_version")
        except (OSError, AttributeError):
            if os.environ.get("TQEX_TEST_LIBTORCH_REQUIRED") == "1" and not HASH_SOURCE.is_file():
                raise AssertionError(f"Hash-join source is missing: {HASH_SOURCE}")
            path = _build_temp_library()
            library = ctypes.CDLL(str(path))
        cls.library = library
        cls.library.tqex_hash_join_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_hash_join_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_backend_available.restype = ctypes.c_int32
        cls.library.tqex_hash_join_execute.argtypes = [
            ctypes.POINTER(HashJoinKeySpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(HashJoinKeySpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(HashJoinResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_execute.restype = ctypes.c_int32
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
        cls.library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_row_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_row_count.restype = ctypes.c_int64
        cls.library.tqex_batch_column_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_batch_column_count.restype = ctypes.c_int32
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
        cls.library.tqex_hash_join_execute_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(HashJoinResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_execute_batch.restype = ctypes.c_int32
        cls.library.tqex_hash_join_execute_batch_project.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(HashJoinResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_execute_batch_project.restype = ctypes.c_int32
        cls.library.tqex_hash_join_state_create.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_create.restype = ctypes.c_int32
        cls.library.tqex_hash_join_state_build_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_build_update_batch.restype = ctypes.c_int32
        cls.library.tqex_hash_join_state_finalize_build.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_finalize_build.restype = ctypes.c_int32
        cls.library.tqex_hash_join_state_probe_batch_project.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(HashJoinResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_probe_batch_project.restype = ctypes.c_int32
        cls.library.tqex_hash_join_state_build_row_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_hash_join_state_build_row_count.restype = ctypes.c_int64
        cls.library.tqex_hash_join_state_allocated_build_capacity.argtypes = [ctypes.c_void_p]
        cls.library.tqex_hash_join_state_allocated_build_capacity.restype = ctypes.c_int64
        cls.library.tqex_hash_join_state_index_run_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_hash_join_state_index_run_count.restype = ctypes.c_int64
        cls.library.tqex_hash_join_state_destroy.argtypes = [ctypes.c_void_p]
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
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_create.restype = ctypes.c_int32
        cls.library.tqex_string_state_evaluate_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_evaluate_batch.restype = ctypes.c_int32
        cls.library.tqex_string_state_destroy.argtypes = [ctypes.c_void_p]
        cls.library.tqex_linear_aggregate_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_linear_aggregate_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_linear_aggregate_backend_available.restype = ctypes.c_int32
        cls.library.tqex_linear_aggregate_state_create.argtypes = [
            ctypes.POINTER(LinearAggregateSpec),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_linear_aggregate_state_create.restype = ctypes.c_int32
        cls.library.tqex_linear_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_linear_aggregate_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_linear_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(LinearAggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_linear_aggregate_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_linear_aggregate_state_destroy.argtypes = [ctypes.c_void_p]

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.library.tqex_hash_join_backend_available(device_index, error, len(error))
        return available == 1, error.value.decode("utf-8", errors="replace")

    def make_key(self, scalar_type, values, validity=None):
        value_ptr = ctypes.cast(values, ctypes.c_void_p) if values is not None else None
        validity_ptr = (
            ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
        )
        return HashJoinKeySpec(scalar_type, value_ptr, validity_ptr)

    def create_batch(self, row_count, device_index=-1):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(row_count, device_index, ctypes.byref(batch), error, len(error))
        self.assertEqual(status, 0, error.value.decode())
        return batch

    def add_column(self, batch, values, scalar_type, validity=None):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        if isinstance(values, torch.Tensor):
            self.assertEqual(values.device.type, "cpu")
            self.assertTrue(values.is_contiguous())
            value_ptr = ctypes.c_void_p(values.data_ptr())
        else:
            value_ptr = ctypes.cast(values, ctypes.c_void_p) if values is not None else None
        if isinstance(validity, torch.Tensor):
            self.assertEqual(validity.device.type, "cpu")
            self.assertTrue(validity.is_contiguous())
            validity_ptr = ctypes.cast(validity.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
        else:
            validity_ptr = (
                ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
            )
        status = self.library.tqex_batch_add_column(
            batch,
            value_ptr,
            scalar_type,
            validity_ptr,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return slot.value

    def reset_selection(self, batch):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_reset_selection(batch, error, len(error))
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))

    def add_string_column(self, batch, strings, validity=None):
        offsets = [0]
        flat = bytearray()
        for value in strings:
            flat.extend(value)
            offsets.append(len(flat))
        offsets_arr = (ctypes.c_int64 * len(offsets))(*offsets)
        bytes_arr = (ctypes.c_uint8 * len(flat))(*flat) if flat else None
        validity_arr = (ctypes.c_uint8 * len(validity))(*validity) if validity is not None else None
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_string_column(
            batch,
            offsets_arr,
            bytes_arr,
            len(flat),
            validity_arr,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return slot.value

    def create_filter_state(self, clauses, root_index=0, device_index=-1):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        array = (FilterClause * len(clauses))(*clauses) if clauses else None
        status = self.library.tqex_filter_state_create(
            array,
            len(clauses),
            root_index,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return state

    def apply_filter(self, state, batch, column_slots):
        slot_array = (ctypes.c_int32 * len(column_slots))(*column_slots)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_filter_state_evaluate_batch(
            state, batch, slot_array, len(column_slots), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())

    def execute_resident_join(
        self,
        build_batch,
        build_key_slots,
        probe_batch,
        probe_key_slots,
        join_kind,
        output_capacity=None,
        marker_capacity=None,
    ):
        if output_capacity is None:
            output_capacity = 32
        if marker_capacity is None:
            marker_capacity = 16
        result = HashJoinResult()
        build_out = (ctypes.c_int64 * max(0, output_capacity))()
        probe_out = (ctypes.c_int64 * max(0, output_capacity))()
        markers = (ctypes.c_uint8 * max(0, marker_capacity))()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_execute_batch(
            build_batch,
            (ctypes.c_int32 * len(build_key_slots))(*build_key_slots),
            len(build_key_slots),
            probe_batch,
            (ctypes.c_int32 * len(probe_key_slots))(*probe_key_slots),
            len(probe_key_slots),
            join_kind,
            build_out,
            max(0, output_capacity),
            probe_out,
            max(0, output_capacity),
            markers,
            max(0, marker_capacity),
            ctypes.byref(result),
            error,
            len(error),
        )
        return {
            "status": status,
            "result": result,
            "build": list(build_out)[: result.output_count],
            "probe": list(probe_out)[: result.output_count],
            "markers": list(markers)[: result.marker_count],
            "error": error.value.decode("utf-8", errors="replace"),
        }

    def execute_resident_project(
        self,
        build_batch,
        build_key_slots,
        build_payload_slots,
        probe_batch,
        probe_key_slots,
        probe_payload_slots,
    ):
        result = HashJoinResult()
        output_batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        build_payload_array = (
            (ctypes.c_int32 * len(build_payload_slots))(*build_payload_slots)
            if build_payload_slots
            else None
        )
        probe_payload_array = (
            (ctypes.c_int32 * len(probe_payload_slots))(*probe_payload_slots)
            if probe_payload_slots
            else None
        )
        status = self.library.tqex_hash_join_execute_batch_project(
            build_batch,
            (ctypes.c_int32 * len(build_key_slots))(*build_key_slots),
            len(build_key_slots),
            build_payload_array,
            len(build_payload_slots),
            probe_batch,
            (ctypes.c_int32 * len(probe_key_slots))(*probe_key_slots),
            len(probe_key_slots),
            probe_payload_array,
            len(probe_payload_slots),
            ctypes.byref(output_batch),
            ctypes.byref(result),
            error,
            len(error),
        )
        return {
            "status": status,
            "result": result,
            "batch": output_batch,
            "error": error.value.decode("utf-8", errors="replace"),
        }

    def create_persistent_state(
        self,
        key_scalar_types,
        join_kind=1,
        probe_is_left=1,
        initial_build_capacity=0,
        max_build_rows=1_000_000,
        device_index=-1,
    ):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        scalar_types = (
            (ctypes.c_int32 * len(key_scalar_types))(*key_scalar_types)
            if key_scalar_types
            else None
        )
        status = self.library.tqex_hash_join_state_create(
            scalar_types,
            len(key_scalar_types),
            join_kind,
            probe_is_left,
            initial_build_capacity,
            max_build_rows,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        return state, status, error.value.decode("utf-8", errors="replace")

    def persistent_build_update(self, state, batch, key_slots, payload_slots=()):
        key_array = (
            (ctypes.c_int32 * len(key_slots))(*key_slots) if key_slots else None
        )
        payload_array = (
            (ctypes.c_int32 * len(payload_slots))(*payload_slots)
            if payload_slots
            else None
        )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_state_build_update_batch(
            state,
            batch,
            key_array,
            len(key_slots),
            payload_array,
            len(payload_slots),
            error,
            len(error),
        )
        return status, error.value.decode("utf-8", errors="replace")

    def persistent_finalize_build(self, state):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_state_finalize_build(
            state, error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def persistent_probe(
        self,
        state,
        batch,
        key_slots,
        payload_slots=(),
        include_row_ids=False,
        probe_row_id_slot=-1,
    ):
        key_array = (
            (ctypes.c_int32 * len(key_slots))(*key_slots) if key_slots else None
        )
        payload_array = (
            (ctypes.c_int32 * len(payload_slots))(*payload_slots)
            if payload_slots
            else None
        )
        output_batch = ctypes.c_void_p()
        result = HashJoinResult()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_state_probe_batch_project(
            state,
            batch,
            key_array,
            len(key_slots),
            payload_array,
            len(payload_slots),
            int(include_row_ids),
            probe_row_id_slot,
            ctypes.byref(output_batch),
            ctypes.byref(result),
            error,
            len(error),
        )
        return {
            "status": status,
            "result": result,
            "batch": output_batch,
            "error": error.value.decode("utf-8", errors="replace"),
        }

    def selected_positions_for_predicate(self, batch, clause, slot, device_index=-1):
        state = self.create_filter_state([clause], device_index=device_index)
        try:
            self.apply_filter(state, batch, [slot])
            _, positions = self.export_selection_count(batch)
            return positions
        finally:
            self.library.tqex_filter_state_destroy(state)
            self.reset_selection(batch)

    def selected_positions_equal_int64(self, batch, slot, value, device_index=-1):
        scalar = ctypes.c_int64(value)
        return self.selected_positions_for_predicate(
            batch,
            FilterClause(
                1,
                0,
                1,
                2,
                ctypes.cast(ctypes.pointer(scalar), ctypes.c_void_p),
                None,
                0,
                -1,
                -1,
            ),
            slot,
            device_index,
        )

    def selected_positions_is_null(self, batch, slot, device_index=-1):
        return self.selected_positions_for_predicate(
            batch,
            FilterClause(2, 0, 0, 2, None, None, 0, -1, -1),
            slot,
            device_index,
        )

    def export_selection_count(self, batch):
        row_count = self.library.tqex_batch_row_count(batch)
        indices = (ctypes.c_int64 * max(0, row_count))()
        count = ctypes.c_int64()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_export_selection(
            batch, indices, max(0, row_count), ctypes.byref(count), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return count.value, list(indices)[: count.value]

    @staticmethod
    def _decode_int128(result):
        raw = (int(result.int128_upper) & ((1 << 64) - 1)) << 64
        raw |= int(result.int128_lower) & ((1 << 64) - 1)
        if result.int128_upper < 0:
            raw -= 1 << 128
        return raw

    def create_string_state(self, literal, device_index=-1):
        predicate = StringPredicate()
        literal_buf = (ctypes.c_uint8 * len(literal))(*literal) if literal else None
        predicate.kind = 1
        predicate.like_kind = 1
        predicate.dictionary_code_valid = 0
        predicate.reserved = 0
        predicate.dictionary_code = 0
        predicate.reserved2 = 0
        predicate.literal = StringLiteral(literal_buf, len(literal))
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_state_create(
            ctypes.byref(predicate), device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return state, literal_buf

    def apply_string_filter(self, state, batch, slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_state_evaluate_batch(state, batch, slot, error, len(error))
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))

    def create_linear_state(self, scalar_type, device_index=-1):
        spec = (LinearAggregateSpec * 1)(LinearAggregateSpec(1, 0))
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_linear_aggregate_state_create(
            spec, 1, scalar_type, device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return state

    def aggregate_sum_batch(self, state, batch, slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_linear_aggregate_state_update_batch(state, batch, slot, error, len(error))
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        result = LinearAggregateResult()
        status = self.library.tqex_linear_aggregate_state_finalize(
            state, ctypes.byref(result), 1, error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return result

    def execute_join(
        self,
        build_specs,
        probe_specs,
        build_count,
        probe_count,
        join_kind,
        device_index=-1,
        output_capacity=None,
        marker_capacity=None,
    ):
        if output_capacity is None:
            output_capacity = max(0, build_count * max(probe_count, 1))
        if marker_capacity is None:
            marker_capacity = build_count

        build_array = (HashJoinKeySpec * len(build_specs))(*build_specs)
        probe_array = (HashJoinKeySpec * len(probe_specs))(*probe_specs)
        build_out = (ctypes.c_int64 * max(0, output_capacity))()
        probe_out = (ctypes.c_int64 * max(0, output_capacity))()
        markers = (ctypes.c_uint8 * max(0, marker_capacity))()
        result = HashJoinResult()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_execute(
            build_array,
            len(build_specs),
            build_count,
            probe_array,
            len(probe_specs),
            probe_count,
            join_kind,
            device_index,
            build_out,
            max(0, output_capacity),
            probe_out,
            max(0, output_capacity),
            markers,
            max(0, marker_capacity),
            ctypes.byref(result),
            error,
            len(error),
        )
        return {
            "status": status,
            "result": result,
            "build": list(build_out)[: result.output_count],
            "probe": list(probe_out)[: result.output_count],
            "markers": list(markers)[: result.marker_count],
            "error": error.value.decode("utf-8", errors="replace"),
        }

    def test_version_and_cpu_backend(self):
        self.assertEqual(self.library.tqex_hash_join_c_api_version(), 5)
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)

    def test_persistent_thread_cap_never_increases_a_lower_limit_and_rechecks_execution(self):
        previous_threads = torch.get_num_threads()
        previous_cap = os.environ.get("TQEX_MAX_CPU_THREADS")
        build_batch = self.create_batch(0)
        probe_batch = self.create_batch(0)
        state = None
        output_batch = None
        try:
            os.environ["TQEX_MAX_CPU_THREADS"] = "8"
            build_slot = self.add_column(build_batch, None, 2)
            probe_slot = self.add_column(probe_batch, None, 2)
            torch.set_num_threads(2)
            state, status, error = self.create_persistent_state(
                [2], join_kind=1, max_build_rows=8
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(torch.get_num_threads(), 2)

            torch.set_num_threads(16)
            update_status, update_error = self.persistent_build_update(
                state, build_batch, [build_slot]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(torch.get_num_threads(), 8)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            torch.set_num_threads(16)
            projected = self.persistent_probe(state, probe_batch, [probe_slot])
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(torch.get_num_threads(), 8)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            if state:
                self.library.tqex_hash_join_state_destroy(state)
            self.library.tqex_batch_destroy(build_batch)
            self.library.tqex_batch_destroy(probe_batch)
            torch.set_num_threads(previous_threads)
            if previous_cap is None:
                os.environ.pop("TQEX_MAX_CPU_THREADS", None)
            else:
                os.environ["TQEX_MAX_CPU_THREADS"] = previous_cap

    def test_inner_left_semi_anti_with_duplicates_and_nulls(self):
        build_a = (ctypes.c_int32 * 5)(1, 1, 2, 3, 4)
        build_b = (ctypes.c_int64 * 5)(10, 10, 20, 30, 40)
        build_valid_a = (ctypes.c_uint8 * 5)(1, 1, 1, 0, 1)
        build_valid_b = (ctypes.c_uint8 * 5)(1, 1, 1, 1, 1)

        probe_a = (ctypes.c_int32 * 5)(1, 1, 1, 4, 3)
        probe_b = (ctypes.c_int64 * 5)(10, 10, 10, 40, 30)
        probe_valid_a = (ctypes.c_uint8 * 5)(1, 1, 1, 1, 0)
        probe_valid_b = (ctypes.c_uint8 * 5)(1, 1, 1, 1, 1)

        build_specs = [
            self.make_key(1, build_a, build_valid_a),
            self.make_key(2, build_b, build_valid_b),
        ]
        probe_specs = [
            self.make_key(1, probe_a, probe_valid_a),
            self.make_key(2, probe_b, probe_valid_b),
        ]

        inner = self.execute_join(build_specs, probe_specs, 5, 5, 1)
        self.assertEqual(inner["status"], 0, inner["error"])
        self.assertEqual(inner["result"].output_count, 7)
        self.assertEqual(inner["build"], [0, 0, 0, 1, 1, 1, 4])
        self.assertEqual(inner["probe"], [0, 1, 2, 0, 1, 2, 3])
        self.assertEqual(inner["markers"], [1, 1, 0, 0, 1])
        self.assertEqual(inner["result"].matched_build_count, 3)
        self.assertEqual(inner["result"].unmatched_build_count, 2)

        left = self.execute_join(build_specs, probe_specs, 5, 5, 2)
        self.assertEqual(left["status"], 0, left["error"])
        self.assertEqual(left["result"].output_count, 9)
        self.assertEqual(left["build"], [0, 0, 0, 1, 1, 1, 2, 3, 4])
        self.assertEqual(left["probe"], [0, 1, 2, 0, 1, 2, -1, -1, 3])
        self.assertEqual(left["markers"], [1, 1, 0, 0, 1])

        semi = self.execute_join(build_specs, probe_specs, 5, 5, 3)
        self.assertEqual(semi["status"], 0, semi["error"])
        self.assertEqual(semi["result"].output_count, 3)
        self.assertEqual(semi["build"], [0, 1, 4])
        self.assertEqual(semi["markers"], [1, 1, 0, 0, 1])

        anti = self.execute_join(build_specs, probe_specs, 5, 5, 4)
        self.assertEqual(anti["status"], 0, anti["error"])
        self.assertEqual(anti["result"].output_count, 2)
        self.assertEqual(anti["build"], [2, 3])
        self.assertEqual(anti["markers"], [1, 1, 0, 0, 1])

    def test_empty_probe_and_invalid_arguments(self):
        build_a = (ctypes.c_int64 * 2)(7, 8)
        build_valid = (ctypes.c_uint8 * 2)(1, 1)
        build_specs = [self.make_key(2, build_a, build_valid)]
        empty_probe_specs = [self.make_key(2, None, None)]

        left = self.execute_join(build_specs, empty_probe_specs, 2, 0, 2, output_capacity=2)
        self.assertEqual(left["status"], 0, left["error"])
        self.assertEqual(left["result"].output_count, 2)
        self.assertEqual(left["build"], [0, 1])
        self.assertEqual(left["probe"], [-1, -1])
        self.assertEqual(left["markers"], [0, 0])

        inner = self.execute_join(build_specs, empty_probe_specs, 2, 0, 1, output_capacity=0, marker_capacity=2)
        self.assertEqual(inner["status"], 0, inner["error"])
        self.assertEqual(inner["result"].output_count, 0)
        self.assertEqual(inner["build"], [])
        self.assertEqual(inner["probe"], [])
        self.assertEqual(inner["markers"], [0, 0])

        bad_kind = self.execute_join(build_specs, empty_probe_specs, 2, 0, 99, output_capacity=2)
        self.assertNotEqual(bad_kind["status"], 0)
        self.assertIn("unsupported hash join kind", bad_kind["error"])

        mismatch_types = [self.make_key(1, build_a, build_valid)]
        mismatched = self.execute_join(mismatch_types, build_specs, 2, 2, 1, output_capacity=4)
        self.assertNotEqual(mismatched["status"], 0)
        self.assertIn("scalar types must match", mismatched["error"])

        too_small = self.execute_join(build_specs, empty_probe_specs, 2, 0, 2, output_capacity=1)
        self.assertNotEqual(too_small["status"], 0)
        self.assertIn("capacity", too_small["error"])

    def test_build_only_requires_null_rows_to_stay_unmatched(self):
        build_values = (ctypes.c_double * 3)(1.5, -0.0, 2.5)
        probe_values = (ctypes.c_double * 2)(1.5, 3.5)
        build_specs = [self.make_key(4, build_values)]
        probe_specs = [self.make_key(4, probe_values)]
        inner = self.execute_join(build_specs, probe_specs, 3, 2, 1)
        self.assertEqual(inner["status"], 0, inner["error"])
        self.assertEqual(inner["build"], [0])
        self.assertEqual(inner["probe"], [0])
        left = self.execute_join(build_specs, probe_specs, 3, 2, 2)
        self.assertEqual(left["status"], 0, left["error"])
        self.assertEqual(left["build"], [0, 1, 2])
        self.assertEqual(left["probe"], [0, -1, -1])

    def test_resident_batch_join_uses_selection_and_slots(self):
        build_batch = self.create_batch(5)
        probe_batch = self.create_batch(5)
        build_filter = None
        probe_filter = None
        try:
            build_key_a = (ctypes.c_int32 * 5)(1, 1, 2, 3, 4)
            build_key_b = (ctypes.c_int64 * 5)(10, 10, 20, 30, 40)
            build_flag = (ctypes.c_int64 * 5)(1, 0, 1, 1, 0)
            build_valid_a = (ctypes.c_uint8 * 5)(1, 1, 1, 0, 1)
            build_valid_b = (ctypes.c_uint8 * 5)(1, 1, 1, 1, 1)
            probe_key_a = (ctypes.c_int32 * 5)(1, 1, 1, 4, 3)
            probe_key_b = (ctypes.c_int64 * 5)(10, 10, 10, 40, 30)
            probe_flag = (ctypes.c_int64 * 5)(1, 1, 0, 1, 1)
            probe_valid_a = (ctypes.c_uint8 * 5)(1, 1, 1, 1, 0)
            probe_valid_b = (ctypes.c_uint8 * 5)(1, 1, 1, 1, 1)

            build_slot_a = self.add_column(build_batch, build_key_a, 1, build_valid_a)
            build_slot_b = self.add_column(build_batch, build_key_b, 2, build_valid_b)
            build_flag_slot = self.add_column(build_batch, build_flag, 2)
            probe_slot_a = self.add_column(probe_batch, probe_key_a, 1, probe_valid_a)
            probe_slot_b = self.add_column(probe_batch, probe_key_b, 2, probe_valid_b)
            probe_flag_slot = self.add_column(probe_batch, probe_flag, 2)

            threshold = ctypes.c_int64(0)
            build_filter = self.create_filter_state(
                [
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
                ]
            )
            probe_filter = self.create_filter_state(
                [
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
                ]
            )
            self.apply_filter(build_filter, build_batch, [build_flag_slot])
            self.apply_filter(probe_filter, probe_batch, [probe_flag_slot])

            inner = self.execute_resident_join(
                build_batch,
                [build_slot_a, build_slot_b],
                probe_batch,
                [probe_slot_a, probe_slot_b],
                1,
                output_capacity=8,
                marker_capacity=5,
            )
            self.assertEqual(inner["status"], 0, inner["error"])
            self.assertEqual(inner["result"].output_count, 2)
            self.assertEqual(inner["build"], [0, 0])
            self.assertEqual(inner["probe"], [0, 1])
            self.assertEqual(inner["markers"], [1, 0, 0, 0, 0])
            self.assertEqual(inner["result"].matched_build_count, 1)
            self.assertEqual(inner["result"].unmatched_build_count, 2)

            left = self.execute_resident_join(
                build_batch,
                [build_slot_a, build_slot_b],
                probe_batch,
                [probe_slot_a, probe_slot_b],
                2,
                output_capacity=8,
                marker_capacity=5,
            )
            self.assertEqual(left["status"], 0, left["error"])
            self.assertEqual(left["result"].output_count, 4)
            self.assertEqual(left["build"], [0, 0, 2, 3])
            self.assertEqual(left["probe"], [0, 1, -1, -1])

            semi = self.execute_resident_join(
                build_batch,
                [build_slot_a, build_slot_b],
                probe_batch,
                [probe_slot_a, probe_slot_b],
                3,
                output_capacity=8,
                marker_capacity=5,
            )
            self.assertEqual(semi["status"], 0, semi["error"])
            self.assertEqual(semi["result"].output_count, 1)
            self.assertEqual(semi["build"], [0])

            anti = self.execute_resident_join(
                build_batch,
                [build_slot_a, build_slot_b],
                probe_batch,
                [probe_slot_a, probe_slot_b],
                4,
                output_capacity=8,
                marker_capacity=5,
            )
            self.assertEqual(anti["status"], 0, anti["error"])
            self.assertEqual(anti["result"].output_count, 2)
            self.assertEqual(anti["build"], [2, 3])
        finally:
            if build_filter:
                self.library.tqex_filter_state_destroy(build_filter)
            if probe_filter:
                self.library.tqex_filter_state_destroy(probe_filter)
            self.library.tqex_batch_destroy(build_batch)
            self.library.tqex_batch_destroy(probe_batch)

    def test_resident_projection_projects_string_and_numeric_payloads(self):
        build_batch = self.create_batch(4)
        probe_batch = self.create_batch(5)
        build_filter = None
        probe_filter = None
        output_batch = None
        try:
            build_key1 = (ctypes.c_int64 * 4)(1, 1, 2, 3)
            build_key2 = (ctypes.c_int64 * 4)(10, 10, 20, 30)
            build_flag = (ctypes.c_int64 * 4)(1, 1, 0, 1)
            build_type = [b"PROMO", b"STANDARD", b"OTHER", b"OTHER"]
            probe_key1 = (ctypes.c_int64 * 5)(1, 1, 2, 3, 2)
            probe_key2 = (ctypes.c_int64 * 5)(10, 10, 30, 30, 20)
            probe_flag = (ctypes.c_int64 * 5)(1, 1, 0, 1, 1)
            probe_amount = (ctypes.c_int64 * 5)(5, 7, 11, 13, 17)

            build_slot_key1 = self.add_column(build_batch, build_key1, 2)
            build_slot_key2 = self.add_column(build_batch, build_key2, 2)
            build_slot_flag = self.add_column(build_batch, build_flag, 2)
            build_slot_type = self.add_string_column(build_batch, build_type)
            probe_slot_key1 = self.add_column(probe_batch, probe_key1, 2)
            probe_slot_key2 = self.add_column(probe_batch, probe_key2, 2)
            probe_slot_flag = self.add_column(probe_batch, probe_flag, 2)
            probe_slot_amount = self.add_column(probe_batch, probe_amount, 2)

            threshold = ctypes.c_int64(0)
            build_filter = self.create_filter_state(
                [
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
                ]
            )
            probe_filter = self.create_filter_state(
                [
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
                ]
            )
            self.apply_filter(build_filter, build_batch, [build_slot_flag])
            self.apply_filter(probe_filter, probe_batch, [probe_slot_flag])

            projected = self.execute_resident_project(
                build_batch,
                [build_slot_key1, build_slot_key2],
                [build_slot_type],
                probe_batch,
                [probe_slot_key1, probe_slot_key2],
                [probe_slot_amount],
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, 5)
            self.assertEqual(self.library.tqex_batch_row_count(output_batch), 5)
            self.assertEqual(self.library.tqex_batch_column_count(output_batch), 2)

            string_state, literal_buf = self.create_string_state(b"PROMO")
            try:
                self.apply_string_filter(string_state, output_batch, 0)
                selected_count, _ = self.export_selection_count(output_batch)
                self.assertEqual(selected_count, 2)
            finally:
                self.library.tqex_string_state_destroy(string_state)

            linear_state = self.create_linear_state(2)
            try:
                result = self.aggregate_sum_batch(linear_state, output_batch, 1)
                self.assertEqual(result.value_kind, 3)
                self.assertEqual(self._decode_int128(result), 12)
            finally:
                self.library.tqex_linear_aggregate_state_destroy(linear_state)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            if build_filter:
                self.library.tqex_filter_state_destroy(build_filter)
            if probe_filter:
                self.library.tqex_filter_state_destroy(probe_filter)
            self.library.tqex_batch_destroy(build_batch)
            self.library.tqex_batch_destroy(probe_batch)

    def test_resident_projection_handles_empty_and_null_keys(self):
        empty_build = self.create_batch(0)
        empty_probe = self.create_batch(0)
        null_build = self.create_batch(2)
        null_probe = self.create_batch(2)
        output_batch = None
        try:
            empty_key_build = self.add_column(empty_build, None, 2)
            empty_key_probe = self.add_column(empty_probe, None, 2)
            empty_projected = self.execute_resident_project(
                empty_build, [empty_key_build], [], empty_probe, [empty_key_probe], []
            )
            self.assertEqual(empty_projected["status"], 0, empty_projected["error"])
            output_batch = empty_projected["batch"]
            self.assertEqual(empty_projected["result"].output_count, 0)
            self.assertEqual(self.library.tqex_batch_row_count(output_batch), 0)
            self.assertEqual(self.library.tqex_batch_column_count(output_batch), 0)
            self.library.tqex_batch_destroy(output_batch)
            output_batch = None

            null_build_key = (ctypes.c_int64 * 2)(1, 2)
            null_probe_key = (ctypes.c_int64 * 2)(1, 2)
            null_build_valid = (ctypes.c_uint8 * 2)(1, 0)
            null_probe_valid = (ctypes.c_uint8 * 2)(1, 0)
            null_build_payload = [b"A", b"B"]
            null_probe_payload = (ctypes.c_int64 * 2)(5, 7)

            build_key_slot = self.add_column(null_build, null_build_key, 2, validity=null_build_valid)
            build_type_slot = self.add_string_column(null_build, null_build_payload, validity=[1, 0])
            probe_key_slot = self.add_column(null_probe, null_probe_key, 2, validity=null_probe_valid)
            probe_amount_slot = self.add_column(null_probe, null_probe_payload, 2)
            projected = self.execute_resident_project(
                null_build,
                [build_key_slot],
                [build_type_slot],
                null_probe,
                [probe_key_slot],
                [probe_amount_slot],
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, 1)
            self.assertEqual(self.library.tqex_batch_row_count(output_batch), 1)
            string_state, literal_buf = self.create_string_state(b"A")
            try:
                self.apply_string_filter(string_state, output_batch, 0)
                selected_count, _ = self.export_selection_count(output_batch)
                self.assertEqual(selected_count, 1)
            finally:
                self.library.tqex_string_state_destroy(string_state)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(empty_build)
            self.library.tqex_batch_destroy(empty_probe)
            self.library.tqex_batch_destroy(null_build)
            self.library.tqex_batch_destroy(null_probe)

    def test_resident_projection_multikey_duplicates(self):
        build_batch = self.create_batch(3)
        probe_batch = self.create_batch(4)
        output_batch = None
        try:
            build_key1 = (ctypes.c_int64 * 3)(1, 1, 2)
            build_key2 = (ctypes.c_int64 * 3)(10, 10, 20)
            probe_key1 = (ctypes.c_int64 * 4)(1, 1, 1, 2)
            probe_key2 = (ctypes.c_int64 * 4)(10, 10, 10, 20)
            build_type = [b"P1", b"P1", b"P2"]
            probe_amount = (ctypes.c_int64 * 4)(5, 6, 7, 8)

            build_slot_key1 = self.add_column(build_batch, build_key1, 2)
            build_slot_key2 = self.add_column(build_batch, build_key2, 2)
            build_slot_type = self.add_string_column(build_batch, build_type)
            probe_slot_key1 = self.add_column(probe_batch, probe_key1, 2)
            probe_slot_key2 = self.add_column(probe_batch, probe_key2, 2)
            probe_slot_amount = self.add_column(probe_batch, probe_amount, 2)

            projected = self.execute_resident_project(
                build_batch,
                [build_slot_key1, build_slot_key2],
                [build_slot_type],
                probe_batch,
                [probe_slot_key1, probe_slot_key2],
                [probe_slot_amount],
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, 7)
            self.assertEqual(self.library.tqex_batch_row_count(output_batch), 7)
            string_state, literal_buf = self.create_string_state(b"P1")
            try:
                self.apply_string_filter(string_state, output_batch, 0)
                selected_count, _ = self.export_selection_count(output_batch)
                self.assertEqual(selected_count, 6)
            finally:
                self.library.tqex_string_state_destroy(string_state)

            linear_state = self.create_linear_state(2)
            try:
                result = self.aggregate_sum_batch(linear_state, output_batch, 1)
                self.assertEqual(self._decode_int128(result), 36)
            finally:
                self.library.tqex_linear_aggregate_state_destroy(linear_state)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(build_batch)
            self.library.tqex_batch_destroy(probe_batch)

    def test_resident_join_slot_mismatch_is_rejected(self):
        batch = self.create_batch(2)
        try:
            values = (ctypes.c_int32 * 2)(1, 2)
            slot = self.add_column(batch, values, 1)
            bad = self.execute_resident_join(batch, [slot + 1], batch, [slot], 1, output_capacity=4)
            self.assertNotEqual(bad["status"], 0)
            self.assertIn("out of range", bad["error"])
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_inner_join_spans_block_boundaries(self):
        row_count = 1105
        build_values = (ctypes.c_int64 * row_count)(*range(row_count))
        probe_values = (ctypes.c_int64 * row_count)(*range(row_count))
        build_specs = [self.make_key(2, build_values)]
        probe_specs = [self.make_key(2, probe_values)]
        inner = self.execute_join(build_specs, probe_specs, row_count, row_count, 1, output_capacity=row_count)
        self.assertEqual(inner["status"], 0, inner["error"])
        self.assertEqual(inner["result"].output_count, row_count)
        self.assertEqual(inner["build"], list(range(row_count)))
        self.assertEqual(inner["probe"], list(range(row_count)))
        self.assertEqual(inner["markers"], [1] * row_count)

    def test_inner_join_skips_cartesian_non_overlap_groups(self):
        row_count = 4096
        build_data = list(range(row_count))
        probe_data = list(range(row_count, 2 * row_count))
        probe_data[1234] = build_data[2048]
        build_values = (ctypes.c_int64 * row_count)(*build_data)
        probe_values = (ctypes.c_int64 * row_count)(*probe_data)
        build_specs = [self.make_key(2, build_values)]
        probe_specs = [self.make_key(2, probe_values)]
        inner = self.execute_join(build_specs, probe_specs, row_count, row_count, 1, output_capacity=4)
        self.assertEqual(inner["status"], 0, inner["error"])
        self.assertEqual(inner["result"].output_count, 1)
        self.assertEqual(inner["build"], [2048])
        self.assertEqual(inner["probe"], [1234])
        self.assertEqual(inner["markers"][2048], 1)
        self.assertEqual(sum(inner["markers"]), 1)

    def test_persistent_multimorsel_inner_is_probe_major_and_projects_selected_columns(self):
        state, status, error = self.create_persistent_state(
            [1, 2], join_kind=1, initial_build_capacity=2, max_build_rows=32
        )
        self.assertEqual(status, 0, error)
        probe_batch = None
        output_batch = None
        payload_only_batch = None
        try:
            build_inputs = [
                (
                    (ctypes.c_int32 * 3)(1, 2, 1),
                    (ctypes.c_int64 * 3)(10, 20, 10),
                    (ctypes.c_int64 * 3)(100, 200, 300),
                    (ctypes.c_uint8 * 3)(1, 1, 1),
                ),
                (
                    (ctypes.c_int32 * 3)(1, 3, 9),
                    (ctypes.c_int64 * 3)(10, 30, 90),
                    (ctypes.c_int64 * 3)(400, 500, 600),
                    (ctypes.c_uint8 * 3)(1, 1, 0),
                ),
            ]
            for key_a, key_b, payload, validity in build_inputs:
                batch = self.create_batch(3)
                try:
                    slot_a = self.add_column(batch, key_a, 1, validity)
                    slot_b = self.add_column(batch, key_b, 2)
                    payload_slot = self.add_column(batch, payload, 2)
                    update_status, update_error = self.persistent_build_update(
                        state, batch, [slot_a, slot_b], [payload_slot]
                    )
                    self.assertEqual(update_status, 0, update_error)
                finally:
                    self.library.tqex_batch_destroy(batch)

            self.assertEqual(self.library.tqex_hash_join_state_build_row_count(state), 6)
            capacity = self.library.tqex_hash_join_state_allocated_build_capacity(state)
            self.assertGreaterEqual(capacity, 6)
            self.assertLessEqual(capacity, 32)
            self.assertEqual(self.library.tqex_hash_join_state_index_run_count(state), 1)
            finalize_status, finalize_error = self.persistent_finalize_build(state)
            self.assertEqual(finalize_status, 0, finalize_error)

            probe_batch = self.create_batch(5)
            probe_a = self.add_column(
                probe_batch,
                (ctypes.c_int32 * 5)(1, 4, 2, 1, 9),
                1,
                (ctypes.c_uint8 * 5)(1, 1, 1, 1, 0),
            )
            probe_b = self.add_column(
                probe_batch, (ctypes.c_int64 * 5)(10, 40, 20, 10, 90), 2
            )
            probe_ids = self.add_column(
                probe_batch, (ctypes.c_int64 * 5)(100, 101, 102, 103, 104), 2
            )
            probe_payload = self.add_column(
                probe_batch, (ctypes.c_int64 * 5)(10, 11, 12, 13, 14), 2
            )

            projected = self.persistent_probe(
                state,
                probe_batch,
                [probe_a, probe_b],
                [probe_payload],
                include_row_ids=True,
                probe_row_id_slot=probe_ids,
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, 7)
            self.assertEqual(self.library.tqex_batch_row_count(output_batch), 7)
            self.assertEqual(self.library.tqex_batch_column_count(output_batch), 4)

            self.assertEqual(
                self.selected_positions_equal_int64(output_batch, 0, 100), [0, 1, 2]
            )
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 0, 102), [3])
            self.assertEqual(
                self.selected_positions_equal_int64(output_batch, 0, 103), [4, 5, 6]
            )
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 1, 0), [0, 4])
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 1, 2), [1, 5])
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 1, 3), [2, 6])
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 1, 1), [3])

            left_sum = self.create_linear_state(2)
            right_sum = self.create_linear_state(2)
            try:
                self.assertEqual(
                    self._decode_int128(self.aggregate_sum_batch(left_sum, output_batch, 2)),
                    81,
                )
                self.assertEqual(
                    self._decode_int128(self.aggregate_sum_batch(right_sum, output_batch, 3)),
                    1800,
                )
            finally:
                self.library.tqex_linear_aggregate_state_destroy(left_sum)
                self.library.tqex_linear_aggregate_state_destroy(right_sum)

            payload_only = self.persistent_probe(
                state, probe_batch, [probe_a, probe_b], [probe_payload]
            )
            self.assertEqual(payload_only["status"], 0, payload_only["error"])
            payload_only_batch = payload_only["batch"]
            self.assertEqual(self.library.tqex_batch_row_count(payload_only_batch), 7)
            self.assertEqual(self.library.tqex_batch_column_count(payload_only_batch), 2)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            if payload_only_batch:
                self.library.tqex_batch_destroy(payload_only_batch)
            if probe_batch:
                self.library.tqex_batch_destroy(probe_batch)
            self.library.tqex_hash_join_state_destroy(state)

    def test_persistent_left_semi_anti_stream_probe_left_without_probe_history(self):
        for join_kind in (2, 3, 4):
            with self.subTest(join_kind=join_kind):
                state, status, error = self.create_persistent_state(
                    [2], join_kind=join_kind, initial_build_capacity=1, max_build_rows=16
                )
                self.assertEqual(status, 0, error)
                build_batch = self.create_batch(3)
                probe_batch = self.create_batch(4)
                second_probe = self.create_batch(1)
                output_batch = None
                second_output = None
                try:
                    build_key = self.add_column(
                        build_batch, (ctypes.c_int64 * 3)(1, 1, 2), 2
                    )
                    build_payload = self.add_column(
                        build_batch, (ctypes.c_int64 * 3)(10, 20, 30), 2
                    )
                    update_status, update_error = self.persistent_build_update(
                        state, build_batch, [build_key], [build_payload]
                    )
                    self.assertEqual(update_status, 0, update_error)
                    finalize_status, finalize_error = self.persistent_finalize_build(state)
                    self.assertEqual(finalize_status, 0, finalize_error)

                    probe_key = self.add_column(
                        probe_batch,
                        (ctypes.c_int64 * 4)(1, 3, 9, 2),
                        2,
                        (ctypes.c_uint8 * 4)(1, 1, 0, 1),
                    )
                    probe_ids = self.add_column(
                        probe_batch, (ctypes.c_int64 * 4)(100, 101, 102, 103), 2
                    )
                    probe_payload = self.add_column(
                        probe_batch, (ctypes.c_int64 * 4)(1000, 2000, 3000, 4000), 2
                    )
                    projected = self.persistent_probe(
                        state,
                        probe_batch,
                        [probe_key],
                        [probe_payload],
                        include_row_ids=True,
                        probe_row_id_slot=probe_ids,
                    )
                    self.assertEqual(projected["status"], 0, projected["error"])
                    output_batch = projected["batch"]
                    if join_kind == 2:
                        self.assertEqual(projected["result"].output_count, 5)
                        self.assertEqual(self.library.tqex_batch_column_count(output_batch), 4)
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 100), [0, 1]
                        )
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 101), [2]
                        )
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 102), [3]
                        )
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 103), [4]
                        )
                        self.assertEqual(self.selected_positions_is_null(output_batch, 1), [2, 3])
                        self.assertEqual(self.selected_positions_is_null(output_batch, 3), [2, 3])
                    elif join_kind == 3:
                        self.assertEqual(projected["result"].output_count, 2)
                        self.assertEqual(self.library.tqex_batch_column_count(output_batch), 3)
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 100), [0]
                        )
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 103), [1]
                        )
                        self.assertEqual(self.selected_positions_is_null(output_batch, 1), [0, 1])
                    else:
                        self.assertEqual(projected["result"].output_count, 2)
                        self.assertEqual(self.library.tqex_batch_column_count(output_batch), 3)
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 101), [0]
                        )
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 102), [1]
                        )
                        self.assertEqual(self.selected_positions_is_null(output_batch, 1), [0, 1])

                    second_key = self.add_column(
                        second_probe, (ctypes.c_int64 * 1)(3), 2
                    )
                    second_payload = self.add_column(
                        second_probe, (ctypes.c_int64 * 1)(7000), 2
                    )
                    second = self.persistent_probe(
                        state, second_probe, [second_key], [second_payload]
                    )
                    self.assertEqual(second["status"], 0, second["error"])
                    second_output = second["batch"]
                    expected = 1 if join_kind in (2, 4) else 0
                    self.assertEqual(second["result"].output_count, expected)
                    self.assertEqual(self.library.tqex_batch_row_count(second_output), expected)
                finally:
                    if output_batch:
                        self.library.tqex_batch_destroy(output_batch)
                    if second_output:
                        self.library.tqex_batch_destroy(second_output)
                    self.library.tqex_batch_destroy(build_batch)
                    self.library.tqex_batch_destroy(probe_batch)
                    self.library.tqex_batch_destroy(second_probe)
                    self.library.tqex_hash_join_state_destroy(state)

    def test_persistent_build_and_probe_selection_preserve_string_payload(self):
        state, status, error = self.create_persistent_state(
            [2], join_kind=1, initial_build_capacity=1, max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build_batch = self.create_batch(3)
        probe_batch = self.create_batch(3)
        build_filter = None
        probe_filter = None
        output_batch = None
        try:
            build_key = self.add_column(
                build_batch, (ctypes.c_int64 * 3)(1, 2, 3), 2
            )
            build_flag = self.add_column(
                build_batch, (ctypes.c_int64 * 3)(1, 0, 1), 2
            )
            build_string = self.add_string_column(
                build_batch, [b"A", b"B", b"C"]
            )
            threshold = ctypes.c_int64(0)
            build_filter = self.create_filter_state(
                [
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
                ]
            )
            self.apply_filter(build_filter, build_batch, [build_flag])
            update_status, update_error = self.persistent_build_update(
                state, build_batch, [build_key], [build_string]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.library.tqex_hash_join_state_build_row_count(state), 2)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_key = self.add_column(
                probe_batch, (ctypes.c_int64 * 3)(3, 2, 1), 2
            )
            probe_flag = self.add_column(
                probe_batch, (ctypes.c_int64 * 3)(1, 1, 0), 2
            )
            probe_payload = self.add_column(
                probe_batch, (ctypes.c_int64 * 3)(30, 20, 10), 2
            )
            probe_filter = self.create_filter_state(
                [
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
                ]
            )
            self.apply_filter(probe_filter, probe_batch, [probe_flag])
            projected = self.persistent_probe(
                state,
                probe_batch,
                [probe_key],
                [probe_payload],
                include_row_ids=True,
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, 1)
            self.assertEqual(self.library.tqex_batch_column_count(output_batch), 4)
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 0, 0), [0])
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 1, 1), [0])
            string_state, literal_buf = self.create_string_state(b"C")
            try:
                self.apply_string_filter(string_state, output_batch, 3)
                selected_count, positions = self.export_selection_count(output_batch)
                self.assertEqual(selected_count, 1)
                self.assertEqual(positions, [0])
            finally:
                self.library.tqex_string_state_destroy(string_state)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            if build_filter:
                self.library.tqex_filter_state_destroy(build_filter)
            if probe_filter:
                self.library.tqex_filter_state_destroy(probe_filter)
            self.library.tqex_batch_destroy(build_batch)
            self.library.tqex_batch_destroy(probe_batch)
            self.library.tqex_hash_join_state_destroy(state)

    def test_persistent_exact_multikey_collision_nulls_and_eight_key_boundary(self):
        multiplier = 1099511628211
        state, status, error = self.create_persistent_state(
            [2, 2], join_kind=1, max_build_rows=16
        )
        self.assertEqual(status, 0, error)
        build_batch = self.create_batch(4)
        probe_batch = self.create_batch(5)
        output_batch = None
        try:
            build_a = self.add_column(
                build_batch, (ctypes.c_int64 * 4)(0, 1, 7, 9), 2
            )
            build_b = self.add_column(
                build_batch,
                (ctypes.c_int64 * 4)(0, -multiplier, 9, 9),
                2,
                (ctypes.c_uint8 * 4)(1, 1, 1, 0),
            )
            update_status, update_error = self.persistent_build_update(
                state, build_batch, [build_a, build_b]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_a = self.add_column(
                probe_batch, (ctypes.c_int64 * 5)(0, 1, 2, 7, 9), 2
            )
            probe_b = self.add_column(
                probe_batch,
                (ctypes.c_int64 * 5)(0, -multiplier, -2 * multiplier, 8, 9),
                2,
            )
            projected = self.persistent_probe(
                state, probe_batch, [probe_a, probe_b], include_row_ids=True
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, 2)
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 0, 0), [0])
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 0, 1), [1])
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 1, 0), [0])
            self.assertEqual(self.selected_positions_equal_int64(output_batch, 1, 1), [1])
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(build_batch)
            self.library.tqex_batch_destroy(probe_batch)
            self.library.tqex_hash_join_state_destroy(state)

        eight_state, status, error = self.create_persistent_state(
            [2] * 8, join_kind=1, max_build_rows=4
        )
        self.assertEqual(status, 0, error)
        eight_build = self.create_batch(2)
        eight_probe = self.create_batch(2)
        eight_output = None
        try:
            build_slots = []
            probe_slots = []
            for component in range(8):
                validity = (ctypes.c_uint8 * 2)(1, 0) if component == 7 else None
                build_slots.append(
                    self.add_column(
                        eight_build,
                        (ctypes.c_int64 * 2)(component, component + 10),
                        2,
                        validity,
                    )
                )
                probe_slots.append(
                    self.add_column(
                        eight_probe,
                        (ctypes.c_int64 * 2)(component, component + 10),
                        2,
                    )
                )
            update_status, update_error = self.persistent_build_update(
                eight_state, eight_build, build_slots
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(eight_state)[0], 0)
            projected = self.persistent_probe(
                eight_state, eight_probe, probe_slots, include_row_ids=True
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            eight_output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 1)
            self.assertEqual(self.selected_positions_equal_int64(eight_output, 1, 0), [0])
        finally:
            if eight_output:
                self.library.tqex_batch_destroy(eight_output)
            self.library.tqex_batch_destroy(eight_build)
            self.library.tqex_batch_destroy(eight_probe)
            self.library.tqex_hash_join_state_destroy(eight_state)

    def test_persistent_semi_anti_duplicate_collision_path_is_linear_and_multilevel(self):
        multiplier = 1099511628211
        build_morsel_rows = 40_000
        probe_rows = 100_000
        started = time.monotonic()
        for join_kind in (3, 4):
            with self.subTest(join_kind=join_kind):
                state, status, error = self.create_persistent_state(
                    [2, 2],
                    join_kind=join_kind,
                    initial_build_capacity=1024,
                    max_build_rows=3 * build_morsel_rows,
                )
                self.assertEqual(status, 0, error)
                probe_batch = None
                output_batch = None
                try:
                    for _ in range(3):
                        build_batch = self.create_batch(build_morsel_rows)
                        try:
                            build_a_values = torch.cat(
                                (
                                    torch.zeros(build_morsel_rows // 2, dtype=torch.int64),
                                    torch.ones(build_morsel_rows // 2, dtype=torch.int64),
                                )
                            )
                            build_b_values = torch.cat(
                                (
                                    torch.zeros(build_morsel_rows // 2, dtype=torch.int64),
                                    torch.full(
                                        (build_morsel_rows // 2,),
                                        -multiplier,
                                        dtype=torch.int64,
                                    ),
                                )
                            )
                            build_a = self.add_column(build_batch, build_a_values, 2)
                            build_b = self.add_column(build_batch, build_b_values, 2)
                            update_status, update_error = self.persistent_build_update(
                                state, build_batch, [build_a, build_b]
                            )
                            self.assertEqual(update_status, 0, update_error)
                        finally:
                            self.library.tqex_batch_destroy(build_batch)

                    self.assertEqual(
                        self.library.tqex_hash_join_state_index_run_count(state), 2
                    )
                    self.assertEqual(self.persistent_finalize_build(state)[0], 0)

                    segment = probe_rows // 4
                    probe_a_values = torch.cat(
                        (
                            torch.zeros(segment, dtype=torch.int64),
                            torch.ones(segment, dtype=torch.int64),
                            torch.full((probe_rows - 2 * segment,), 2, dtype=torch.int64),
                        )
                    )
                    probe_b_values = torch.cat(
                        (
                            torch.zeros(segment, dtype=torch.int64),
                            torch.full((segment,), -multiplier, dtype=torch.int64),
                            torch.full(
                                (probe_rows - 2 * segment,),
                                -2 * multiplier,
                                dtype=torch.int64,
                            ),
                        )
                    )
                    probe_batch = self.create_batch(probe_rows)
                    probe_a = self.add_column(probe_batch, probe_a_values, 2)
                    probe_b = self.add_column(probe_batch, probe_b_values, 2)
                    projected = self.persistent_probe(
                        state,
                        probe_batch,
                        [probe_a, probe_b],
                        include_row_ids=True,
                    )
                    self.assertEqual(projected["status"], 0, projected["error"])
                    output_batch = projected["batch"]
                    self.assertEqual(projected["result"].output_count, probe_rows // 2)
                    self.assertEqual(projected["result"].matched_build_count, 120_000)
                    self.assertEqual(projected["result"].unmatched_build_count, 0)
                    self.assertEqual(self.library.tqex_batch_column_count(output_batch), 2)
                    if join_kind == 3:
                        self.assertEqual(
                            self.selected_positions_equal_int64(output_batch, 0, 0), [0]
                        )
                        self.assertEqual(
                            self.selected_positions_equal_int64(
                                output_batch, 0, probe_rows // 2 - 1
                            ),
                            [probe_rows // 2 - 1],
                        )
                    else:
                        self.assertEqual(
                            self.selected_positions_equal_int64(
                                output_batch, 0, probe_rows // 2
                            ),
                            [0],
                        )
                        self.assertEqual(
                            self.selected_positions_equal_int64(
                                output_batch, 0, probe_rows - 1
                            ),
                            [probe_rows // 2 - 1],
                        )
                    null_positions = self.selected_positions_is_null(output_batch, 1)
                    self.assertEqual(len(null_positions), probe_rows // 2)
                    self.assertEqual(null_positions[0], 0)
                    self.assertEqual(null_positions[-1], probe_rows // 2 - 1)
                finally:
                    if output_batch:
                        self.library.tqex_batch_destroy(output_batch)
                    if probe_batch:
                        self.library.tqex_batch_destroy(probe_batch)
                    self.library.tqex_hash_join_state_destroy(state)
        self.assertLess(time.monotonic() - started, 20.0)

    def test_persistent_semi_anti_large_collision_bucket_uses_bounded_exact_fallback(self):
        multiplier = 1099511628211
        build_rows = 128
        for join_kind in (3, 4):
            with self.subTest(join_kind=join_kind):
                state, status, error = self.create_persistent_state(
                    [2, 2], join_kind=join_kind, max_build_rows=build_rows
                )
                self.assertEqual(status, 0, error)
                build_batch = self.create_batch(build_rows)
                probe_batch = self.create_batch(2)
                output_batch = None
                try:
                    build_a_values = torch.arange(build_rows, dtype=torch.int64)
                    build_b_values = -build_a_values * multiplier
                    build_a = self.add_column(build_batch, build_a_values, 2)
                    build_b = self.add_column(build_batch, build_b_values, 2)
                    update_status, update_error = self.persistent_build_update(
                        state, build_batch, [build_a, build_b]
                    )
                    self.assertEqual(update_status, 0, update_error)
                    self.assertEqual(self.persistent_finalize_build(state)[0], 0)

                    probe_a = self.add_column(
                        probe_batch, (ctypes.c_int64 * 2)(127, 200), 2
                    )
                    probe_b = self.add_column(
                        probe_batch,
                        (ctypes.c_int64 * 2)(-127 * multiplier, -200 * multiplier),
                        2,
                    )
                    projected = self.persistent_probe(
                        state,
                        probe_batch,
                        [probe_a, probe_b],
                        include_row_ids=True,
                    )
                    self.assertEqual(projected["status"], 0, projected["error"])
                    output_batch = projected["batch"]
                    self.assertEqual(projected["result"].output_count, 1)
                    self.assertEqual(projected["result"].matched_build_count, 1)
                    self.assertEqual(
                        projected["result"].unmatched_build_count, build_rows - 1
                    )
                    expected_probe_id = 0 if join_kind == 3 else 1
                    self.assertEqual(
                        self.selected_positions_equal_int64(
                            output_batch, 0, expected_probe_id
                        ),
                        [0],
                    )
                finally:
                    if output_batch:
                        self.library.tqex_batch_destroy(output_batch)
                    self.library.tqex_batch_destroy(build_batch)
                    self.library.tqex_batch_destroy(probe_batch)
                    self.library.tqex_hash_join_state_destroy(state)

    def test_persistent_empty_build_requires_and_preserves_projection_schema(self):
        never_updated, status, error = self.create_persistent_state(
            [2], join_kind=2, max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        try:
            finalize_status, finalize_error = self.persistent_finalize_build(never_updated)
            self.assertNotEqual(finalize_status, 0)
            self.assertIn("build schema update", finalize_error)
        finally:
            self.library.tqex_hash_join_state_destroy(never_updated)

        state, status, error = self.create_persistent_state(
            [2], join_kind=2, max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        empty_build = self.create_batch(0)
        probe_batch = self.create_batch(2)
        output_batch = None
        try:
            empty_key = self.add_column(empty_build, None, 2)
            empty_payload = self.add_column(empty_build, None, 2)
            update_status, update_error = self.persistent_build_update(
                state, empty_build, [empty_key], [empty_payload]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.library.tqex_hash_join_state_build_row_count(state), 0)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_key = self.add_column(
                probe_batch, (ctypes.c_int64 * 2)(1, 2), 2
            )
            probe_payload = self.add_column(
                probe_batch, (ctypes.c_int64 * 2)(10, 20), 2
            )
            projected = self.persistent_probe(
                state, probe_batch, [probe_key], [probe_payload]
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, 2)
            self.assertEqual(self.library.tqex_batch_column_count(output_batch), 2)
            self.assertEqual(self.selected_positions_is_null(output_batch, 1), [0, 1])
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(empty_build)
            self.library.tqex_batch_destroy(probe_batch)
            self.library.tqex_hash_join_state_destroy(state)

    def test_persistent_payload_schema_mismatch_is_rejected_without_poisoning_state(self):
        state, status, error = self.create_persistent_state(
            [2], join_kind=1, max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        first = self.create_batch(1)
        mismatch = self.create_batch(1)
        probe = self.create_batch(1)
        output_batch = None
        try:
            first_key = self.add_column(first, (ctypes.c_int64 * 1)(7), 2)
            first_payload = self.add_column(first, (ctypes.c_int64 * 1)(70), 2)
            update_status, update_error = self.persistent_build_update(
                state, first, [first_key], [first_payload]
            )
            self.assertEqual(update_status, 0, update_error)

            mismatch_key = self.add_column(mismatch, (ctypes.c_int64 * 1)(8), 2)
            mismatch_payload = self.add_column(
                mismatch, (ctypes.c_int32 * 1)(80), 1
            )
            mismatch_status, mismatch_error = self.persistent_build_update(
                state, mismatch, [mismatch_key], [mismatch_payload]
            )
            self.assertNotEqual(mismatch_status, 0)
            self.assertIn("payload schema", mismatch_error)
            self.assertEqual(self.library.tqex_hash_join_state_build_row_count(state), 1)

            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(probe, (ctypes.c_int64 * 1)(7), 2)
            projected = self.persistent_probe(state, probe, [probe_key])
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, 1)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(first)
            self.library.tqex_batch_destroy(mismatch)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_persistent_partial_build_failure_poisoning_blocks_finalize_and_retry(self):
        previous = os.environ.get("TQEX_TEST_HASH_JOIN_FAIL_AFTER_APPEND")
        state, status, error = self.create_persistent_state(
            [2], join_kind=1, max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        batch = self.create_batch(1)
        try:
            slot = self.add_column(batch, (ctypes.c_int64 * 1)(7), 2)
            os.environ["TQEX_TEST_HASH_JOIN_FAIL_AFTER_APPEND"] = "1"
            update_status, update_error = self.persistent_build_update(
                state, batch, [slot]
            )
            self.assertNotEqual(update_status, 0)
            self.assertIn("injected", update_error)
            os.environ.pop("TQEX_TEST_HASH_JOIN_FAIL_AFTER_APPEND", None)

            finalize_status, finalize_error = self.persistent_finalize_build(state)
            self.assertNotEqual(finalize_status, 0)
            self.assertIn("poisoned", finalize_error)
            retry_status, retry_error = self.persistent_build_update(
                state, batch, [slot]
            )
            self.assertNotEqual(retry_status, 0)
            self.assertIn("poisoned", retry_error)
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_hash_join_state_destroy(state)
            if previous is None:
                os.environ.pop("TQEX_TEST_HASH_JOIN_FAIL_AFTER_APPEND", None)
            else:
                os.environ["TQEX_TEST_HASH_JOIN_FAIL_AFTER_APPEND"] = previous

    def test_persistent_state_rejects_unsupported_shapes_phases_and_capacity_overflow(self):
        invalid_cases = [
            ([], 1, 1, 0, 1, "between 1 and 8"),
            ([2] * 9, 1, 1, 0, 16, "between 1 and 8"),
            ([3], 1, 1, 0, 16, "INT32 or INT64"),
            ([2], 5, 1, 0, 16, "unsupported hash join kind"),
            ([2], 6, 1, 0, 16, "unsupported hash join kind"),
            ([2], 2, 0, 0, 16, "probe-left"),
            ([2], 1, 2, 0, 16, "boolean"),
            ([2], 1, 1, -1, 16, "initial build capacity"),
            ([2], 1, 1, 17, 16, "initial build capacity"),
            ([2], 1, 1, 0, 0, "maximum build row count"),
            ([2], 1, 1, 0, 2**63 - 1, "arena sentinels"),
        ]
        for scalar_types, kind, probe_is_left, initial, maximum, expected in invalid_cases:
            with self.subTest(
                scalar_types=scalar_types,
                kind=kind,
                probe_is_left=probe_is_left,
                initial=initial,
                maximum=maximum,
            ):
                state, status, error = self.create_persistent_state(
                    scalar_types,
                    join_kind=kind,
                    probe_is_left=probe_is_left,
                    initial_build_capacity=initial,
                    max_build_rows=maximum,
                )
                self.assertNotEqual(status, 0)
                self.assertIn(expected, error)
                self.assertFalse(state.value)

        self.assertEqual(self.library.tqex_hash_join_state_build_row_count(None), -1)
        self.assertEqual(
            self.library.tqex_hash_join_state_allocated_build_capacity(None), -1
        )
        self.assertEqual(self.library.tqex_hash_join_state_index_run_count(None), -1)

        state, status, error = self.create_persistent_state(
            [2], join_kind=1, initial_build_capacity=1, max_build_rows=2
        )
        self.assertEqual(status, 0, error)
        oversized = self.create_batch(3)
        valid = self.create_batch(2)
        probe = self.create_batch(1)
        output_batch = None
        try:
            oversized_slot = self.add_column(
                oversized, (ctypes.c_int64 * 3)(1, 2, 3), 2
            )
            update_status, update_error = self.persistent_build_update(
                state, oversized, [oversized_slot]
            )
            self.assertNotEqual(update_status, 0)
            self.assertIn("maximum build row count", update_error)
            self.assertEqual(self.library.tqex_hash_join_state_build_row_count(state), 0)

            probe_slot = self.add_column(probe, (ctypes.c_int64 * 1)(1), 2)
            before_finalize = self.persistent_probe(state, probe, [probe_slot])
            self.assertNotEqual(before_finalize["status"], 0)
            self.assertIn("finalized", before_finalize["error"])
            self.assertFalse(before_finalize["batch"].value)

            valid_slot = self.add_column(valid, (ctypes.c_int64 * 2)(1, 2), 2)
            update_status, update_error = self.persistent_build_update(
                state, valid, [valid_slot]
            )
            self.assertEqual(update_status, 0, update_error)
            finalize_status, finalize_error = self.persistent_finalize_build(state)
            self.assertEqual(finalize_status, 0, finalize_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            after_finalize_status, after_finalize_error = self.persistent_build_update(
                state, valid, [valid_slot]
            )
            self.assertNotEqual(after_finalize_status, 0)
            self.assertIn("finalized", after_finalize_error)

            wrong_probe = self.create_batch(1)
            try:
                wrong_slot = self.add_column(wrong_probe, (ctypes.c_int32 * 1)(1), 1)
                mismatch = self.persistent_probe(state, wrong_probe, [wrong_slot])
                self.assertNotEqual(mismatch["status"], 0)
                self.assertIn("scalar type", mismatch["error"])
                self.assertFalse(mismatch["batch"].value)
            finally:
                self.library.tqex_batch_destroy(wrong_probe)

            good = self.persistent_probe(state, probe, [probe_slot])
            self.assertEqual(good["status"], 0, good["error"])
            output_batch = good["batch"]

            key_slots = (ctypes.c_int32 * 1)(probe_slot)
            null_result_output = ctypes.c_void_p()
            null_result_error = ctypes.create_string_buffer(ERROR_CAPACITY)
            null_result_status = self.library.tqex_hash_join_state_probe_batch_project(
                state,
                probe,
                key_slots,
                1,
                None,
                0,
                0,
                -1,
                ctypes.byref(null_result_output),
                None,
                null_result_error,
                len(null_result_error),
            )
            self.assertNotEqual(null_result_status, 0)
            self.assertIn("result must not be null", null_result_error.value.decode())
            self.assertFalse(null_result_output.value)

            row_id_without_carriers = self.persistent_probe(
                state,
                probe,
                [probe_slot],
                include_row_ids=False,
                probe_row_id_slot=probe_slot,
            )
            self.assertNotEqual(row_id_without_carriers["status"], 0)
            self.assertIn("requires include_row_ids", row_id_without_carriers["error"])
            self.assertFalse(row_id_without_carriers["batch"].value)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(oversized)
            self.library.tqex_batch_destroy(valid)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_persistent_one_million_unique_rows_stays_bounded_and_does_not_rebuild_on_probe(self):
        row_count = 1_000_000
        morsel_count = 16
        morsel_rows = row_count // morsel_count
        state, status, error = self.create_persistent_state(
            [2],
            join_kind=1,
            initial_build_capacity=1024,
            max_build_rows=row_count,
        )
        self.assertEqual(status, 0, error)
        started = time.monotonic()
        probe_batch = None
        output_batch = None
        try:
            for morsel in range(morsel_count):
                start = morsel * morsel_rows
                values = torch.arange(start, start + morsel_rows, dtype=torch.int64)
                batch = self.create_batch(morsel_rows)
                try:
                    slot = self.add_column(batch, values, 2)
                    update_status, update_error = self.persistent_build_update(
                        state, batch, [slot]
                    )
                    self.assertEqual(update_status, 0, update_error)
                finally:
                    self.library.tqex_batch_destroy(batch)

            self.assertEqual(
                self.library.tqex_hash_join_state_build_row_count(state), row_count
            )
            capacity = self.library.tqex_hash_join_state_allocated_build_capacity(state)
            self.assertEqual(capacity, row_count)
            self.assertEqual(
                self.library.tqex_hash_join_state_index_run_count(state), 1
            )
            run_count_before_probe = (
                self.library.tqex_hash_join_state_index_run_count(state)
            )
            finalize_status, finalize_error = self.persistent_finalize_build(state)
            self.assertEqual(finalize_status, 0, finalize_error)

            probe_values = torch.arange(row_count - 1, -1, -1, dtype=torch.int64)
            probe_batch = self.create_batch(row_count)
            probe_slot = self.add_column(probe_batch, probe_values, 2)
            projected = self.persistent_probe(
                state, probe_batch, [probe_slot], include_row_ids=True
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output_batch = projected["batch"]
            self.assertEqual(projected["result"].output_count, row_count)
            self.assertEqual(self.library.tqex_batch_row_count(output_batch), row_count)
            self.assertEqual(self.library.tqex_batch_column_count(output_batch), 2)
            self.assertEqual(
                self.selected_positions_equal_int64(output_batch, 0, 0), [0]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(output_batch, 1, row_count - 1), [0]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(output_batch, 0, row_count - 1),
                [row_count - 1],
            )
            self.assertEqual(
                self.selected_positions_equal_int64(output_batch, 1, 0),
                [row_count - 1],
            )
            self.assertEqual(
                self.library.tqex_hash_join_state_index_run_count(state),
                run_count_before_probe,
            )
            self.assertLess(time.monotonic() - started, 60.0)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            if probe_batch:
                self.library.tqex_batch_destroy(probe_batch)
            self.library.tqex_hash_join_state_destroy(state)

    def test_persistent_source_guards_resident_lsm_and_no_key_metadata_d2h(self):
        source = HASH_SOURCE.read_text(encoding="utf-8")
        persistent = source.split("TQEX_PERSISTENT_HASH_JOIN_BEGIN", 1)[1].split(
            "TQEX_PERSISTENT_HASH_JOIN_END", 1
        )[0]
        self.assertIn("InsertPersistentIndexRun", persistent)
        self.assertIn("GeometricCapacity", persistent)
        self.assertIn("at::searchsorted", persistent)
        self.assertIn("index_levels", persistent)
        self.assertIn("kProbeChunkRows = 4096", persistent)
        self.assertIn("kSmallHashRange = 64", persistent)
        self.assertIn("kCollisionBuildBlockRows = 256", persistent)
        self.assertNotIn(".to(at::kCPU)", persistent)
        self.assertNotIn(".cpu()", persistent)
        self.assertNotIn("data_ptr<", persistent)
        self.assertNotIn("unordered_map", persistent)
        self.assertNotIn("at::_unique2", persistent)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_persistent_cpu_cuda_parity(self):
        observed_by_device = []
        multiplier = 1099511628211
        for device_index in (-1, 0):
            build_batch = self.create_batch(4, device_index=device_index)
            probe_batch = self.create_batch(4, device_index=device_index)
            try:
                build_a = self.add_column(
                    build_batch, (ctypes.c_int64 * 4)(0, 0, 1, 9), 2
                )
                build_b = self.add_column(
                    build_batch,
                    (ctypes.c_int64 * 4)(0, 0, -multiplier, 90),
                    2,
                    (ctypes.c_uint8 * 4)(1, 1, 1, 0),
                )
                probe_a = self.add_column(
                    probe_batch, (ctypes.c_int64 * 4)(0, 2, 1, 9), 2
                )
                probe_b = self.add_column(
                    probe_batch,
                    (ctypes.c_int64 * 4)(0, -2 * multiplier, -multiplier, 90),
                    2,
                    (ctypes.c_uint8 * 4)(1, 1, 1, 0),
                )
                observed_kinds = []
                for join_kind in (1, 2, 3, 4):
                    state, status, error = self.create_persistent_state(
                        [2, 2],
                        join_kind=join_kind,
                        initial_build_capacity=1,
                        max_build_rows=16,
                        device_index=device_index,
                    )
                    self.assertEqual(status, 0, error)
                    output_batch = None
                    try:
                        update_status, update_error = self.persistent_build_update(
                            state, build_batch, [build_a, build_b]
                        )
                        self.assertEqual(update_status, 0, update_error)
                        self.assertEqual(self.persistent_finalize_build(state)[0], 0)
                        projected = self.persistent_probe(
                            state,
                            probe_batch,
                            [probe_a, probe_b],
                            include_row_ids=True,
                        )
                        self.assertEqual(projected["status"], 0, projected["error"])
                        output_batch = projected["batch"]
                        observed_kinds.append(
                            (
                                projected["result"].output_count,
                                projected["result"].matched_build_count,
                                projected["result"].unmatched_build_count,
                                self.selected_positions_equal_int64(
                                    output_batch, 0, 0, device_index=device_index
                                ),
                                self.selected_positions_equal_int64(
                                    output_batch, 0, 1, device_index=device_index
                                ),
                                self.selected_positions_equal_int64(
                                    output_batch, 1, 2, device_index=device_index
                                ),
                                self.selected_positions_is_null(
                                    output_batch, 1, device_index=device_index
                                ),
                            )
                        )
                    finally:
                        if output_batch:
                            self.library.tqex_batch_destroy(output_batch)
                        self.library.tqex_hash_join_state_destroy(state)
                observed_by_device.append(observed_kinds)
            finally:
                self.library.tqex_batch_destroy(build_batch)
                self.library.tqex_batch_destroy(probe_batch)
        self.assertEqual(observed_by_device[0], observed_by_device[1])
        self.assertEqual(
            observed_by_device[0],
            [
                (3, 3, 1, [0, 1], [], [2], []),
                (5, 3, 1, [0, 1], [2], [3], [2, 4]),
                (2, 3, 1, [0], [], [], [0, 1]),
                (2, 3, 1, [], [0], [], [0, 1]),
            ],
        )

        cpu_state, status, error = self.create_persistent_state(
            [2], join_kind=1, max_build_rows=4, device_index=-1
        )
        self.assertEqual(status, 0, error)
        cpu_build = self.create_batch(1, device_index=-1)
        cuda_probe = self.create_batch(1, device_index=0)
        try:
            cpu_slot = self.add_column(cpu_build, (ctypes.c_int64 * 1)(7), 2)
            cuda_slot = self.add_column(cuda_probe, (ctypes.c_int64 * 1)(7), 2)
            update_status, update_error = self.persistent_build_update(
                cpu_state, cpu_build, [cpu_slot]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(cpu_state)[0], 0)
            mismatch = self.persistent_probe(cpu_state, cuda_probe, [cuda_slot])
            self.assertNotEqual(mismatch["status"], 0)
            self.assertIn("device differs", mismatch["error"])
            self.assertFalse(mismatch["batch"].value)
        finally:
            self.library.tqex_batch_destroy(cpu_build)
            self.library.tqex_batch_destroy(cuda_probe)
            self.library.tqex_hash_join_state_destroy(cpu_state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_resident_join_device_mismatch_and_cuda_smoke(self):
        cpu_batch = self.create_batch(2)
        cuda_batch = self.create_batch(2, device_index=0)
        probe_batch = None
        try:
            cpu_values = (ctypes.c_int32 * 2)(1, 2)
            cuda_values = (ctypes.c_int32 * 2)(1, 2)
            cpu_slot = self.add_column(cpu_batch, cpu_values, 1)
            cuda_slot = self.add_column(cuda_batch, cuda_values, 1)
            mismatch = self.execute_resident_join(
                cpu_batch,
                [cpu_slot],
                cuda_batch,
                [cuda_slot],
                1,
                output_capacity=4,
            )
            self.assertNotEqual(mismatch["status"], 0)
            self.assertIn("devices must match", mismatch["error"])

            probe_batch = self.create_batch(3, device_index=0)
            build_slot = self.add_column(cuda_batch, (ctypes.c_int32 * 2)(1, 2), 1)
            probe_slot = self.add_column(probe_batch, (ctypes.c_int32 * 3)(2, 1, 3), 1)
            inner = self.execute_resident_join(
                cuda_batch,
                [build_slot],
                probe_batch,
                [probe_slot],
                1,
                output_capacity=4,
            )
            self.assertEqual(inner["status"], 0, inner["error"])
            self.assertEqual(inner["build"], [0, 1])
            self.assertEqual(inner["probe"], [1, 0])
        finally:
            self.library.tqex_batch_destroy(cpu_batch)
            self.library.tqex_batch_destroy(cuda_batch)
            if probe_batch:
                self.library.tqex_batch_destroy(probe_batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_smoke(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        build_values = (ctypes.c_int32 * 3)(1, 2, 3)
        probe_values = (ctypes.c_int32 * 3)(3, 2, 4)
        build_specs = [self.make_key(1, build_values)]
        probe_specs = [self.make_key(1, probe_values)]
        inner = self.execute_join(build_specs, probe_specs, 3, 3, 1, device_index=0, output_capacity=3)
        self.assertEqual(inner["status"], 0, inner["error"])
        self.assertEqual(inner["build"], [1, 2])
        self.assertEqual(inner["probe"], [1, 0])


if __name__ == "__main__":
    unittest.main()
