import ctypes
import concurrent.futures
import hashlib
import os
import subprocess
import sys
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
            if library.tqex_hash_join_c_api_version() != 9:
                raise AttributeError("hash join ABI version mismatch")
            getattr(library, "tqex_hash_join_execute_batch")
            getattr(library, "tqex_hash_join_execute_batch_project")
            getattr(library, "tqex_hash_join_state_create")
            getattr(library, "tqex_hash_join_state_create_bounded")
            getattr(library, "tqex_hash_join_state_create_build_unique_bounded")
            getattr(library, "tqex_hash_join_state_build_update_batch")
            getattr(library, "tqex_hash_join_state_finalize_build")
            getattr(library, "tqex_hash_join_state_probe_batch_project")
            getattr(library, "tqex_hash_join_state_probe_batch_project_bounded")
            getattr(library, "tqex_hash_join_state_create_build_output_bounded")
            getattr(library, "tqex_hash_join_state_accumulate_build_matches")
            getattr(library, "tqex_hash_join_state_finalize_build_matches")
            getattr(library, "tqex_hash_join_state_project_matched_build_window")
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
        cls.library.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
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
        cls.library.tqex_hash_join_state_create_bounded.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_create_bounded.restype = ctypes.c_int32
        cls.library.tqex_hash_join_state_create_build_unique_bounded.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_create_build_unique_bounded.restype = (
            ctypes.c_int32
        )
        cls.library.tqex_hash_join_state_create_build_output_bounded.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_create_build_output_bounded.restype = (
            ctypes.c_int32
        )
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
        cls.library.tqex_hash_join_state_probe_batch_project_bounded.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(HashJoinResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_probe_batch_project_bounded.restype = ctypes.c_int32
        cls.library.tqex_hash_join_state_accumulate_build_matches.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(HashJoinResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_accumulate_build_matches.restype = (
            ctypes.c_int32
        )
        cls.library.tqex_hash_join_state_finalize_build_matches.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(HashJoinResult),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_finalize_build_matches.restype = (
            ctypes.c_int32
        )
        cls.library.tqex_hash_join_state_project_matched_build_window.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_hash_join_state_project_matched_build_window.restype = (
            ctypes.c_int32
        )
        cls.library.tqex_hash_join_state_build_row_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_hash_join_state_build_row_count.restype = ctypes.c_int64
        cls.library.tqex_hash_join_state_allocated_build_capacity.argtypes = [ctypes.c_void_p]
        cls.library.tqex_hash_join_state_allocated_build_capacity.restype = ctypes.c_int64
        cls.library.tqex_hash_join_state_index_run_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_hash_join_state_index_run_count.restype = ctypes.c_int64
        cls.library.tqex_hash_join_state_build_unique_index_kind.argtypes = [
            ctypes.c_void_p
        ]
        cls.library.tqex_hash_join_state_build_unique_index_kind.restype = (
            ctypes.c_int32
        )
        cls.library.tqex_hash_join_state_current_payload_bytes.argtypes = [ctypes.c_void_p]
        cls.library.tqex_hash_join_state_current_payload_bytes.restype = ctypes.c_int64
        cls.library.tqex_hash_join_state_peak_payload_bytes.argtypes = [ctypes.c_void_p]
        cls.library.tqex_hash_join_state_peak_payload_bytes.restype = ctypes.c_int64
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

    def create_bounded_persistent_state(
        self,
        key_scalar_types,
        max_resident_payload_bytes,
        initial_build_capacity=0,
        max_build_rows=1_000_000,
        device_index=-1,
        join_kind=1,
        probe_is_left=1,
    ):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        scalar_types = (ctypes.c_int32 * len(key_scalar_types))(
            *key_scalar_types
        )
        status = self.library.tqex_hash_join_state_create_bounded(
            scalar_types,
            len(key_scalar_types),
            join_kind,
            probe_is_left,
            initial_build_capacity,
            max_build_rows,
            max_resident_payload_bytes,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        return state, status, error.value.decode("utf-8", errors="replace")

    def create_build_output_persistent_state(
        self,
        key_scalar_types,
        max_resident_payload_bytes=256 * 1024 * 1024,
        initial_build_capacity=0,
        max_build_rows=1_000_000,
        device_index=-1,
        join_kind=3,
        probe_is_left=0,
    ):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        scalar_types = (
            (ctypes.c_int32 * len(key_scalar_types))(*key_scalar_types)
            if key_scalar_types
            else None
        )
        status = self.library.tqex_hash_join_state_create_build_output_bounded(
            scalar_types,
            len(key_scalar_types),
            join_kind,
            probe_is_left,
            initial_build_capacity,
            max_build_rows,
            max_resident_payload_bytes,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        return state, status, error.value.decode("utf-8", errors="replace")

    def create_build_unique_persistent_state(
        self,
        key_scalar_type=2,
        max_resident_payload_bytes=256 * 1024 * 1024,
        max_dense_key_range=1_000_000,
        initial_build_capacity=0,
        max_build_rows=1_000_000,
        device_index=-1,
        join_kind=1,
        probe_is_left=1,
    ):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_state_create_build_unique_bounded(
            key_scalar_type,
            join_kind,
            probe_is_left,
            initial_build_capacity,
            max_build_rows,
            max_resident_payload_bytes,
            max_dense_key_range,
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

    def persistent_probe_bounded(
        self,
        state,
        batch,
        key_slots,
        payload_slots=(),
        max_output_rows=1_000_000,
        max_output_payload_bytes=64 * 1024 * 1024,
        max_live_payload_bytes=256 * 1024 * 1024,
        include_row_ids=False,
        probe_row_id_slot=-1,
    ):
        key_array = (ctypes.c_int32 * len(key_slots))(*key_slots)
        payload_array = (
            (ctypes.c_int32 * len(payload_slots))(*payload_slots)
            if payload_slots
            else None
        )
        output_batch = ctypes.c_void_p()
        result = HashJoinResult()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_state_probe_batch_project_bounded(
            state,
            batch,
            key_array,
            len(key_slots),
            payload_array,
            len(payload_slots),
            int(include_row_ids),
            probe_row_id_slot,
            max_output_rows,
            max_output_payload_bytes,
            max_live_payload_bytes,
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

    @staticmethod
    def _requested_payload_bytes(error):
        return int(error.split("requested=", 1)[1].split(" ", 1)[0])

    def persistent_accumulate_build_matches(
        self,
        state,
        batch,
        key_slots,
        max_probe_rows=1_000_000,
        max_live_payload_bytes=256 * 1024 * 1024,
    ):
        key_array = (
            (ctypes.c_int32 * len(key_slots))(*key_slots) if key_slots else None
        )
        result = HashJoinResult()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_state_accumulate_build_matches(
            state,
            batch,
            key_array,
            len(key_slots),
            max_probe_rows,
            max_live_payload_bytes,
            ctypes.byref(result),
            error,
            len(error),
        )
        return {
            "status": status,
            "result": result,
            "error": error.value.decode("utf-8", errors="replace"),
        }

    def persistent_finalize_build_matches(self, state):
        result = HashJoinResult()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_state_finalize_build_matches(
            state, ctypes.byref(result), error, len(error)
        )
        return {
            "status": status,
            "result": result,
            "error": error.value.decode("utf-8", errors="replace"),
        }

    def persistent_project_matched_build_window(
        self,
        state,
        offset,
        max_output_rows,
        max_output_payload_bytes=64 * 1024 * 1024,
        max_live_payload_bytes=256 * 1024 * 1024,
    ):
        output_batch = ctypes.c_void_p()
        total = ctypes.c_int64()
        window = ctypes.c_int64()
        next_offset = ctypes.c_int64()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_hash_join_state_project_matched_build_window(
            state,
            offset,
            max_output_rows,
            max_output_payload_bytes,
            max_live_payload_bytes,
            ctypes.byref(output_batch),
            ctypes.byref(total),
            ctypes.byref(window),
            ctypes.byref(next_offset),
            error,
            len(error),
        )
        return {
            "status": status,
            "batch": output_batch,
            "total": total.value,
            "window": window.value,
            "next": next_offset.value,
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

    def selected_positions_equal_numeric(
        self, batch, slot, value, scalar_type, device_index=-1
    ):
        scalar_ctype = {
            1: ctypes.c_int32,
            2: ctypes.c_int64,
            3: ctypes.c_float,
            4: ctypes.c_double,
        }[scalar_type]
        scalar = scalar_ctype(value)
        return self.selected_positions_for_predicate(
            batch,
            FilterClause(
                1,
                0,
                1,
                scalar_type,
                ctypes.cast(ctypes.pointer(scalar), ctypes.c_void_p),
                None,
                0,
                -1,
                -1,
            ),
            slot,
            device_index,
        )

    def selected_positions_bool_true(self, batch, slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_intersect_selection_bool_slot(
            batch, slot, error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        try:
            _, positions = self.export_selection_count(batch)
            return positions
        finally:
            self.reset_selection(batch)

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

    def assert_string_column_values(self, batch, slot, expected, device_index=-1):
        self.assertEqual(self.library.tqex_batch_row_count(batch), len(expected))
        for position, literal in enumerate(expected):
            string_state, literal_buf = self.create_string_state(
                literal, device_index=device_index
            )
            try:
                self.apply_string_filter(string_state, batch, slot)
                selected_count, selected = self.export_selection_count(batch)
                self.assertEqual(selected_count, 1)
                self.assertEqual(selected, [position])
            finally:
                self.library.tqex_string_state_destroy(string_state)
                self.reset_selection(batch)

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
        self.assertEqual(self.library.tqex_hash_join_c_api_version(), 9)
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)

    def test_bounded_probe_null_batch_fails_closed_in_subprocess(self):
        script = r'''
import ctypes
import sys

CAP = 256

class Result(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("join_kind", ctypes.c_int32),
        ("output_count", ctypes.c_int64),
        ("matched_build_count", ctypes.c_int64),
        ("unmatched_build_count", ctypes.c_int64),
        ("marker_count", ctypes.c_int64),
        ("error", ctypes.c_char * CAP),
    ]

lib = ctypes.CDLL(sys.argv[1])
lib.tqex_hash_join_state_create_bounded.argtypes = [
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
    ctypes.c_size_t,
]
lib.tqex_hash_join_state_create_bounded.restype = ctypes.c_int32
lib.tqex_hash_join_state_probe_batch_project_bounded.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(Result),
    ctypes.c_char_p, ctypes.c_size_t,
]
lib.tqex_hash_join_state_probe_batch_project_bounded.restype = ctypes.c_int32
lib.tqex_hash_join_state_destroy.argtypes = [ctypes.c_void_p]

state = ctypes.c_void_p()
error = ctypes.create_string_buffer(CAP)
keys = (ctypes.c_int32 * 1)(2)
status = lib.tqex_hash_join_state_create_bounded(
    keys, 1, 1, 1, 0, 8, 1024 * 1024, -1,
    ctypes.byref(state), error, len(error)
)
if status != 0:
    raise SystemExit("create failed: " + error.value.decode())
try:
    output = ctypes.c_void_p()
    result = Result()
    probe_slots = (ctypes.c_int32 * 1)(0)
    error = ctypes.create_string_buffer(CAP)
    status = lib.tqex_hash_join_state_probe_batch_project_bounded(
        state, None, probe_slots, 1, None, 0, 0, -1,
        1, 1024, 1024 * 1024, ctypes.byref(output),
        ctypes.byref(result), error, len(error)
    )
    message = error.value.decode("utf-8", errors="replace")
    if status == 0 or output.value or "state, batch, outputs" not in message:
        raise SystemExit("unexpected null-batch result: " + message)
finally:
    lib.tqex_hash_join_state_destroy(state)
'''
        result = subprocess.run(
            [sys.executable, "-c", script, str(Path(self.library._name).resolve())],
            text=True,
            capture_output=True,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_bounded_probe_eight_key_collision_and_eight_by_eight_payload_boundary(self):
        multiplier = 1099511628211
        state, status, error = self.create_bounded_persistent_state(
            [2] * 8,
            max_resident_payload_bytes=256 * 1024 * 1024,
            max_build_rows=8,
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(1)
        collision_probe = self.create_batch(1)
        exact_probe = self.create_batch(1)
        outputs = []
        try:
            build_keys = [
                self.add_column(build, (ctypes.c_int64 * 1)(0), 2)
                for _ in range(8)
            ]
            build_payloads = [
                self.add_column(build, (ctypes.c_int32 * 1)(11), 1),
                self.add_column(build, (ctypes.c_int64 * 1)(22), 2),
                self.add_column(build, (ctypes.c_float * 1)(3.5), 3),
                self.add_column(build, (ctypes.c_double * 1)(4.5), 4),
                self.add_column(build, (ctypes.c_uint8 * 1)(1), 5),
                self.add_string_column(build, [b"build-six"]),
                self.add_column(build, (ctypes.c_int32 * 1)(77), 1),
                self.add_string_column(build, [b"build\x00eight"]),
            ]
            update_status, update_error = self.persistent_build_update(
                state, build, build_keys, build_payloads
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            collision_values = [1, -multiplier] + [0] * 6
            collision_keys = [
                self.add_column(
                    collision_probe, (ctypes.c_int64 * 1)(value), 2
                )
                for value in collision_values
            ]
            collision_payloads = [
                self.add_column(collision_probe, (ctypes.c_int32 * 1)(1), 1),
                self.add_column(collision_probe, (ctypes.c_int64 * 1)(2), 2),
                self.add_column(collision_probe, (ctypes.c_float * 1)(3.0), 3),
                self.add_column(collision_probe, (ctypes.c_double * 1)(4.0), 4),
                self.add_column(collision_probe, (ctypes.c_uint8 * 1)(1), 5),
                self.add_string_column(collision_probe, [b"collision-six"]),
                self.add_column(collision_probe, (ctypes.c_int32 * 1)(7), 1),
                self.add_string_column(collision_probe, [b"collision-eight"]),
            ]
            collision = self.persistent_probe_bounded(
                state,
                collision_probe,
                collision_keys,
                collision_payloads,
                max_output_rows=0,
            )
            self.assertEqual(collision["status"], 0, collision["error"])
            outputs.append(collision["batch"])
            self.assertEqual(collision["result"].output_count, 0)
            self.assertEqual(self.library.tqex_batch_column_count(collision["batch"]), 16)

            exact_keys = [
                self.add_column(exact_probe, (ctypes.c_int64 * 1)(0), 2)
                for _ in range(8)
            ]
            exact_payloads = [
                self.add_column(exact_probe, (ctypes.c_int32 * 1)(101), 1),
                self.add_column(exact_probe, (ctypes.c_int64 * 1)(202), 2),
                self.add_column(exact_probe, (ctypes.c_float * 1)(3.25), 3),
                self.add_column(exact_probe, (ctypes.c_double * 1)(4.25), 4),
                self.add_column(exact_probe, (ctypes.c_uint8 * 1)(1), 5),
                self.add_string_column(exact_probe, [b"probe-six"]),
                self.add_column(exact_probe, (ctypes.c_int32 * 1)(707), 1),
                self.add_string_column(exact_probe, [b"probe\x00eight"]),
            ]
            input_limited = self.persistent_probe_bounded(
                state,
                exact_probe,
                exact_keys,
                exact_payloads,
                max_output_rows=1,
                max_live_payload_bytes=1,
            )
            self.assertNotEqual(input_limited["status"], 0)
            self.assertIn("probe input", input_limited["error"])
            input_required = int(
                input_limited["error"].split("requested=", 1)[1].split(" ", 1)[0]
            )
            candidate_limited = self.persistent_probe_bounded(
                state,
                exact_probe,
                exact_keys,
                exact_payloads,
                max_output_rows=1,
                max_live_payload_bytes=input_required,
            )
            self.assertNotEqual(candidate_limited["status"], 0)
            self.assertIn("candidate expansion", candidate_limited["error"])

            exact = self.persistent_probe_bounded(
                state,
                exact_probe,
                exact_keys,
                exact_payloads,
                max_output_rows=1,
            )
            self.assertEqual(exact["status"], 0, exact["error"])
            outputs.append(exact["batch"])
            self.assertEqual(exact["result"].output_count, 1)
            self.assertEqual(self.library.tqex_batch_column_count(exact["batch"]), 16)
            self.assert_string_column_values(
                exact["batch"], 5, [b"probe-six"]
            )
            self.assert_string_column_values(
                exact["batch"], 7, [b"probe\x00eight"]
            )
            self.assert_string_column_values(
                exact["batch"], 13, [b"build-six"]
            )
            self.assert_string_column_values(
                exact["batch"], 15, [b"build\x00eight"]
            )
        finally:
            for output in outputs:
                if output:
                    self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(collision_probe)
            self.library.tqex_batch_destroy(exact_probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_concurrent_probe_peak_is_atomic_and_results_match(self):
        state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=128 * 1024 * 1024,
            max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(2)
        probe = self.create_batch(2)
        try:
            build_key = self.add_column(
                build, (ctypes.c_int64 * 2)(7, 8), 2
            )
            build_text = self.add_string_column(build, [b"seven", b"eight"])
            update_status, update_error = self.persistent_build_update(
                state, build, [build_key], [build_text]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 2)(8, 7), 2
            )
            probe_value = self.add_column(
                probe, (ctypes.c_int64 * 2)(80, 70), 2
            )

            def run_probe(_):
                projected = self.persistent_probe_bounded(
                    state, probe, [probe_key], [probe_value]
                )
                if projected["status"] != 0:
                    return projected["status"], projected["error"], -1, -1
                output = projected["batch"]
                try:
                    return (
                        0,
                        "",
                        projected["result"].output_count,
                        self.library.tqex_batch_column_count(output),
                    )
                finally:
                    self.library.tqex_batch_destroy(output)

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                observed = list(pool.map(run_probe, range(64)))
            self.assertEqual(observed, [(0, "", 2, 2)] * 64)
            current = self.library.tqex_hash_join_state_current_payload_bytes(state)
            peak = self.library.tqex_hash_join_state_peak_payload_bytes(state)
            self.assertGreaterEqual(peak, current)
        finally:
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_inner_zero_build_payload_projects_three_numeric_probe_payloads(self):
        state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=128 * 1024 * 1024,
            max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(3)
        probe = self.create_batch(2)
        output = None
        try:
            build_key = self.add_column(
                build,
                (ctypes.c_int64 * 3)(7, 7, 8),
                2,
                (ctypes.c_uint8 * 3)(1, 1, 0),
            )
            update_status, update_error = self.persistent_build_update(
                state, build, [build_key], []
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 2)(7, 9), 2
            )
            probe_i32 = self.add_column(
                probe, (ctypes.c_int32 * 2)(10, 90), 1
            )
            probe_i64 = self.add_column(
                probe, (ctypes.c_int64 * 2)(100, 900), 2
            )
            probe_f64 = self.add_column(
                probe, (ctypes.c_double * 2)(1.5, 9.5), 4
            )
            projected = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_i32, probe_i64, probe_f64],
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 2)
            self.assertEqual(projected["result"].matched_build_count, 2)
            self.assertEqual(self.library.tqex_batch_column_count(output), 3)
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 0, 10, 1), [0, 1]
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 1, 100, 2), [0, 1]
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 2, 1.5, 4), [0, 1]
            )
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_inner_two_numeric_build_and_multi_numeric_probe_payloads(self):
        state, status, error = self.create_bounded_persistent_state(
            [2, 1], max_resident_payload_bytes=128 * 1024 * 1024,
            max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(2)
        probe = self.create_batch(3)
        output = None
        try:
            build_key64 = self.add_column(
                build, (ctypes.c_int64 * 2)(10, 20), 2
            )
            build_key32 = self.add_column(
                build, (ctypes.c_int32 * 2)(1, 2), 1
            )
            build_date = self.add_column(
                build, (ctypes.c_int32 * 2)(19940101, 19940202), 1
            )
            build_integer = self.add_column(
                build,
                (ctypes.c_int32 * 2)(5, 6),
                1,
                (ctypes.c_uint8 * 2)(0, 1),
            )
            update_status, update_error = self.persistent_build_update(
                state,
                build,
                [build_key64, build_key32],
                [build_date, build_integer],
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_key64 = self.add_column(
                probe, (ctypes.c_int64 * 3)(20, 10, 10), 2
            )
            probe_key32 = self.add_column(
                probe,
                (ctypes.c_int32 * 3)(2, 1, 1),
                1,
                (ctypes.c_uint8 * 3)(1, 1, 0),
            )
            probe_i64 = self.add_column(
                probe, (ctypes.c_int64 * 3)(100, 200, 300), 2
            )
            probe_f32 = self.add_column(
                probe, (ctypes.c_float * 3)(2.5, 1.5, 3.5), 3
            )
            probe_bool = self.add_column(
                probe, (ctypes.c_uint8 * 3)(1, 0, 1), 5
            )
            projected = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key64, probe_key32],
                [probe_i64, probe_f32, probe_bool],
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 2)
            self.assertEqual(self.library.tqex_batch_column_count(output), 5)
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 0, 100, 2), [0]
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 0, 200, 2), [1]
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 1, 2.5, 3), [0]
            )
            self.assertEqual(self.selected_positions_bool_true(output, 2), [0])
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 3, 19940202, 1),
                [0],
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 3, 19940101, 1),
                [1],
            )
            self.assertEqual(self.selected_positions_is_null(output, 4), [1])
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_inner_mixed_multi_varchar_numeric_q10_shape(self):
        state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=256 * 1024 * 1024,
            max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(2)
        probe = self.create_batch(3)
        output = None
        try:
            build_key = self.add_column(
                build, (ctypes.c_int64 * 2)(1, 2), 2
            )
            build_id = self.add_column(
                build, (ctypes.c_int64 * 2)(101, 202), 2
            )
            build_name = self.add_string_column(
                build,
                ["客户甲".encode("utf-8"), b""],
                validity=[1, 0],
            )
            build_comment = self.add_string_column(
                build, [b"long-" + b"x" * 4096, b"nul\x00comment"]
            )
            update_status, update_error = self.persistent_build_update(
                state,
                build,
                [build_key],
                [build_id, build_name, build_comment],
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 3)(2, 1, 3), 2
            )
            probe_order = self.add_string_column(
                probe, [b"order\x00two", "订单一".encode("utf-8"), b"miss"]
            )
            probe_qty = self.add_column(
                probe, (ctypes.c_int32 * 3)(20, 10, 30), 1
            )
            probe_note = self.add_string_column(
                probe, [b"", b"note-" + b"y" * 2048, b"miss"]
            )
            projected = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_order, probe_qty, probe_note],
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 2)
            self.assertEqual(self.library.tqex_batch_column_count(output), 6)
            self.assert_string_column_values(
                output, 0, [b"order\x00two", "订单一".encode("utf-8")]
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 1, 20, 1), [0]
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 1, 10, 1), [1]
            )
            self.assert_string_column_values(
                output, 2, [b"", b"note-" + b"y" * 2048]
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 3, 202, 2), [0]
            )
            self.assertEqual(
                self.selected_positions_equal_numeric(output, 3, 101, 2), [1]
            )
            self.assertEqual(self.selected_positions_is_null(output, 4), [0])
            name_state, name_buffer = self.create_string_state(
                "客户甲".encode("utf-8")
            )
            try:
                self.apply_string_filter(name_state, output, 4)
                self.assertEqual(self.export_selection_count(output)[1], [1])
            finally:
                self.library.tqex_string_state_destroy(name_state)
                self.reset_selection(output)
            self.assert_string_column_values(
                output,
                5,
                [b"nul\x00comment", b"long-" + b"x" * 4096],
            )
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_inner_generic_budget_equality_and_minus_one(self):
        def requested_bytes(message):
            return int(message.split("requested=", 1)[1].split(" ", 1)[0])

        def attempt_build(resident_budget, keep=False):
            state, status, error = self.create_bounded_persistent_state(
                [2],
                max_resident_payload_bytes=resident_budget,
                max_build_rows=8,
            )
            if status != 0:
                return None, None, None, status, error
            build = self.create_batch(2)
            build_key = self.add_column(
                build, (ctypes.c_int64 * 2)(7, 7), 2
            )
            build_i32 = self.add_column(
                build, (ctypes.c_int32 * 2)(11, 22), 1
            )
            build_text = self.add_string_column(
                build, [b"left", b"right\x00payload"]
            )
            update_status, update_error = self.persistent_build_update(
                state, build, [build_key], [build_i32, build_text]
            )
            if update_status == 0 and keep:
                return state, build, build_key, update_status, update_error
            self.library.tqex_batch_destroy(build)
            self.library.tqex_hash_join_state_destroy(state)
            return None, None, None, update_status, update_error

        build_budget = 1
        for _ in range(8):
            _, _, _, status, error = attempt_build(build_budget)
            if status == 0:
                break
            self.assertIn("requested=", error)
            next_budget = requested_bytes(error)
            self.assertGreater(next_budget, build_budget)
            build_budget = next_budget
        else:
            self.fail("generic bounded build budget did not converge")

        _, _, _, status, error = attempt_build(build_budget - 1)
        self.assertNotEqual(status, 0)
        self.assertIn(f"requested={build_budget}", error)
        state, build, _, status, error = attempt_build(build_budget, keep=True)
        self.assertEqual(status, 0, error)
        probe = self.create_batch(1)
        outputs = []
        try:
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 1)(7), 2
            )
            probe_i64 = self.add_column(
                probe, (ctypes.c_int64 * 1)(99), 2
            )
            probe_text = self.add_string_column(probe, [b"probe"])

            row_limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_i64, probe_text],
                max_output_rows=1,
            )
            self.assertNotEqual(row_limited["status"], 0)
            self.assertFalse(row_limited["batch"].value)
            self.assertIn("output rows requested=2 budget=1", row_limited["error"])

            byte_limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_i64, probe_text],
                max_output_rows=2,
                max_output_payload_bytes=1,
            )
            self.assertNotEqual(byte_limited["status"], 0)
            self.assertIn("output payload requested=", byte_limited["error"])
            output_budget = requested_bytes(byte_limited["error"])
            byte_minus_one = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_i64, probe_text],
                max_output_rows=2,
                max_output_payload_bytes=output_budget - 1,
            )
            self.assertNotEqual(byte_minus_one["status"], 0)
            self.assertIn(f"requested={output_budget}", byte_minus_one["error"])

            live_budget = 1
            for _ in range(8):
                attempt = self.persistent_probe_bounded(
                    state,
                    probe,
                    [probe_key],
                    [probe_i64, probe_text],
                    max_output_rows=2,
                    max_output_payload_bytes=output_budget,
                    max_live_payload_bytes=live_budget,
                )
                if attempt["status"] == 0:
                    outputs.append(attempt["batch"])
                    break
                self.assertIn("requested=", attempt["error"])
                next_budget = requested_bytes(attempt["error"])
                self.assertGreater(next_budget, live_budget)
                live_budget = next_budget
            else:
                self.fail("generic bounded probe live budget did not converge")

            live_minus_one = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_i64, probe_text],
                max_output_rows=2,
                max_output_payload_bytes=output_budget,
                max_live_payload_bytes=live_budget - 1,
            )
            self.assertNotEqual(live_minus_one["status"], 0)
            self.assertFalse(live_minus_one["batch"].value)
            self.assertIn(f"requested={live_budget}", live_minus_one["error"])
            equality = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_i64, probe_text],
                max_output_rows=2,
                max_output_payload_bytes=output_budget,
                max_live_payload_bytes=live_budget,
            )
            self.assertEqual(equality["status"], 0, equality["error"])
            outputs.append(equality["batch"])
            self.assertEqual(equality["result"].output_count, 2)
            self.assertEqual(self.library.tqex_batch_column_count(equality["batch"]), 4)
        finally:
            for output in outputs:
                if output:
                    self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_inner_zero_schema_empty_then_multimorsel_build(self):
        state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=128 * 1024 * 1024,
            max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        empty_build = self.create_batch(0)
        first_build = self.create_batch(2)
        second_build = self.create_batch(2)
        probe = self.create_batch(3)
        output = None
        try:
            empty_key = self.add_column(empty_build, None, 2)
            update_status, update_error = self.persistent_build_update(
                state, empty_build, [empty_key], []
            )
            self.assertEqual(update_status, 0, update_error)
            first_key = self.add_column(
                first_build, (ctypes.c_int64 * 2)(1, 2), 2
            )
            second_key = self.add_column(
                second_build,
                (ctypes.c_int64 * 2)(1, 3),
                2,
                (ctypes.c_uint8 * 2)(1, 0),
            )
            self.assertEqual(
                self.persistent_build_update(
                    state, first_build, [first_key], []
                )[0],
                0,
            )
            self.assertEqual(
                self.persistent_build_update(
                    state, second_build, [second_key], []
                )[0],
                0,
            )
            self.assertEqual(self.library.tqex_hash_join_state_build_row_count(state), 4)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 3)(1, 2, 3), 2
            )
            projected = self.persistent_probe_bounded(
                state, probe, [probe_key], []
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 3)
            self.assertEqual(self.library.tqex_batch_column_count(output), 0)
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(empty_build)
            self.library.tqex_batch_destroy(first_build)
            self.library.tqex_batch_destroy(second_build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_build_output_semi_accumulates_exact_matches_and_pages_payload(self):
        multiplier = 1099511628211
        payloads = [
            b"",
            "优先级".encode("utf-8"),
            b"collision-only",
            b"nul\x00inside",
            b"x" * 4097,
            b"last",
            b"null-key",
        ]
        state, status, error = self.create_build_output_persistent_state(
            [2, 2], max_build_rows=16
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(len(payloads))
        probe_one = self.create_batch(5)
        probe_two = self.create_batch(4)
        pages = []
        try:
            build_a = self.add_column(
                build, (ctypes.c_int64 * 7)(0, 0, 1, 9, 9, 12, 50), 2
            )
            build_b = self.add_column(
                build,
                (ctypes.c_int64 * 7)(
                    0, 0, -multiplier, 9, 9, 12, 50
                ),
                2,
                (ctypes.c_uint8 * 7)(1, 1, 1, 1, 1, 1, 0),
            )
            build_payload = self.add_string_column(build, payloads)
            update_status, update_error = self.persistent_build_update(
                state, build, [build_a, build_b], [build_payload]
            )
            self.assertEqual(update_status, 0, update_error)
            before_bitmap = self.library.tqex_hash_join_state_current_payload_bytes(
                state
            )
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            after_bitmap = self.library.tqex_hash_join_state_current_payload_bytes(
                state
            )
            self.assertEqual(after_bitmap, before_bitmap + len(payloads))

            # (0, 0) and (1, -multiplier) have the same combined fingerprint;
            # the latter must remain unmatched after the exact-key guard.
            probe_one_a = self.add_column(
                probe_one, (ctypes.c_int64 * 5)(0, 0, 0, 50, 99), 2
            )
            probe_one_b = self.add_column(
                probe_one,
                (ctypes.c_int64 * 5)(0, 0, 0, 50, 99),
                2,
                (ctypes.c_uint8 * 5)(1, 1, 0, 0, 1),
            )
            first = self.persistent_accumulate_build_matches(
                state, probe_one, [probe_one_a, probe_one_b]
            )
            self.assertEqual(first["status"], 0, first["error"])

            probe_two_a = self.add_column(
                probe_two, (ctypes.c_int64 * 4)(9, 9, 12, 12), 2
            )
            probe_two_b = self.add_column(
                probe_two, (ctypes.c_int64 * 4)(9, 9, 12, 12), 2
            )
            second = self.persistent_accumulate_build_matches(
                state, probe_two, [probe_two_a, probe_two_b]
            )
            self.assertEqual(second["status"], 0, second["error"])
            repeated = self.persistent_accumulate_build_matches(
                state, probe_two, [probe_two_a, probe_two_b]
            )
            self.assertEqual(repeated["status"], 0, repeated["error"])

            frozen = self.persistent_finalize_build_matches(state)
            self.assertEqual(frozen["status"], 0, frozen["error"])
            self.assertEqual(frozen["result"].matched_build_count, 5)
            frozen_again = self.persistent_finalize_build_matches(state)
            self.assertEqual(frozen_again["status"], 0, frozen_again["error"])
            self.assertEqual(frozen_again["result"].matched_build_count, 5)

            expected_pages = [payloads[0:2], payloads[3:5], payloads[5:6], []]
            offset = 0
            for expected in expected_pages:
                page = self.persistent_project_matched_build_window(
                    state, offset, 2
                )
                self.assertEqual(page["status"], 0, page["error"])
                self.assertEqual(page["total"], 5)
                self.assertEqual(page["window"], len(expected))
                self.assertEqual(page["next"], offset + len(expected))
                pages.append(page["batch"])
                self.assertEqual(self.library.tqex_batch_column_count(page["batch"]), 1)
                self.assert_string_column_values(page["batch"], 0, expected)
                offset = page["next"]
            self.assertEqual(offset, 5)

            rejected = self.persistent_accumulate_build_matches(
                state, probe_two, [probe_two_a, probe_two_b]
            )
            self.assertNotEqual(rejected["status"], 0)
            self.assertIn("already been finalized", rejected["error"])
            current = self.library.tqex_hash_join_state_current_payload_bytes(
                state
            )
            peak = self.library.tqex_hash_join_state_peak_payload_bytes(state)
            self.assertGreaterEqual(current, after_bitmap + 5 * 8)
            self.assertGreaterEqual(peak, current)
        finally:
            for page in pages:
                if page:
                    self.library.tqex_batch_destroy(page)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe_one)
            self.library.tqex_batch_destroy(probe_two)
            self.library.tqex_hash_join_state_destroy(state)

    def test_build_output_semi_empty_build_probe_and_zero_match(self):
        state, status, error = self.create_build_output_persistent_state(
            [2], max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(0)
        probe = self.create_batch(0)
        output = None
        try:
            build_key = self.add_column(build, None, 2)
            build_payload = self.add_string_column(build, [])
            self.assertEqual(
                self.persistent_build_update(
                    state, build, [build_key], [build_payload]
                )[0],
                0,
            )
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(probe, None, 2)
            accumulated = self.persistent_accumulate_build_matches(
                state, probe, [probe_key], max_probe_rows=0
            )
            self.assertEqual(accumulated["status"], 0, accumulated["error"])
            frozen = self.persistent_finalize_build_matches(state)
            self.assertEqual(frozen["status"], 0, frozen["error"])
            window = self.persistent_project_matched_build_window(state, 0, 0)
            self.assertEqual(window["status"], 0, window["error"])
            output = window["batch"]
            self.assertEqual((window["total"], window["window"], window["next"]), (0, 0, 0))
            self.assertEqual(self.library.tqex_batch_row_count(output), 0)
            self.assertEqual(self.library.tqex_batch_column_count(output), 1)
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

        state, status, error = self.create_build_output_persistent_state(
            [2], max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(2)
        probe = self.create_batch(2)
        output = None
        try:
            build_key = self.add_column(
                build, (ctypes.c_int64 * 2)(1, 2), 2
            )
            build_payload = self.add_string_column(build, [b"a", b"b"])
            self.assertEqual(
                self.persistent_build_update(
                    state, build, [build_key], [build_payload]
                )[0],
                0,
            )
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 2)(3, 4), 2
            )
            no_match = self.persistent_accumulate_build_matches(
                state, probe, [probe_key]
            )
            self.assertEqual(no_match["status"], 0, no_match["error"])
            frozen = self.persistent_finalize_build_matches(state)
            self.assertEqual(frozen["status"], 0, frozen["error"])
            self.assertEqual(frozen["result"].matched_build_count, 0)
            window = self.persistent_project_matched_build_window(state, 0, 2)
            self.assertEqual(window["status"], 0, window["error"])
            output = window["batch"]
            self.assertEqual((window["total"], window["window"]), (0, 0))
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_build_output_semi_budget_failures_are_preallocation_and_retriable(self):
        for join_kind, probe_is_left in ((1, 0), (3, 1)):
            rejected, status, error = self.create_build_output_persistent_state(
                [2], join_kind=join_kind, probe_is_left=probe_is_left
            )
            self.assertNotEqual(status, 0)
            self.assertFalse(rejected.value)
            self.assertIn("requires SEMI", error)

        state, status, error = self.create_build_output_persistent_state(
            [2], max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(1)
        probe = self.create_batch(1)
        output = None
        try:
            build_key = self.add_column(build, (ctypes.c_int64 * 1)(7), 2)
            build_payload = self.add_string_column(build, [b"payload"])
            self.assertEqual(
                self.persistent_build_update(
                    state, build, [build_key], [build_payload]
                )[0],
                0,
            )
            probe_key = self.add_column(probe, (ctypes.c_int64 * 1)(7), 2)

            early = self.persistent_accumulate_build_matches(
                state, probe, [probe_key]
            )
            self.assertNotEqual(early["status"], 0)
            self.assertIn("finalized build", early["error"])
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            row_limited = self.persistent_accumulate_build_matches(
                state, probe, [probe_key], max_probe_rows=0
            )
            self.assertNotEqual(row_limited["status"], 0)
            self.assertIn("probe rows requested=1 budget=0", row_limited["error"])
            live_limited = self.persistent_accumulate_build_matches(
                state, probe, [probe_key], max_live_payload_bytes=1
            )
            self.assertNotEqual(live_limited["status"], 0)
            self.assertIn("probe accumulation", live_limited["error"])
            success = self.persistent_accumulate_build_matches(
                state, probe, [probe_key]
            )
            self.assertEqual(success["status"], 0, success["error"])
            self.assertEqual(
                self.persistent_finalize_build_matches(state)["status"], 0
            )

            byte_limited = self.persistent_project_matched_build_window(
                state, 0, 1, max_output_payload_bytes=1
            )
            self.assertNotEqual(byte_limited["status"], 0)
            self.assertFalse(byte_limited["batch"].value)
            self.assertIn("output payload requested=", byte_limited["error"])
            live_window_limited = self.persistent_project_matched_build_window(
                state, 0, 1, max_live_payload_bytes=1
            )
            self.assertNotEqual(live_window_limited["status"], 0)
            self.assertFalse(live_window_limited["batch"].value)
            self.assertIn("window metadata", live_window_limited["error"])
            recovered = self.persistent_project_matched_build_window(
                state, 0, 1
            )
            self.assertEqual(recovered["status"], 0, recovered["error"])
            output = recovered["batch"]
            self.assert_string_column_values(output, 0, [b"payload"])
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def _run_build_output_existence_tile_case(
        self, tile_rows, row_count=65_536, device_index=-1
    ):
        variable = "TQEX_TEST_HASH_JOIN_EXISTENCE_MAX_TILE_ROWS"
        previous = os.environ.get(variable)
        state = None
        build = None
        probe = None
        try:
            os.environ[variable] = str(tile_rows)
            state, status, error = self.create_build_output_persistent_state(
                [2],
                max_resident_payload_bytes=1024 * 1024 * 1024,
                max_build_rows=8,
                device_index=device_index,
            )
            self.assertEqual(status, 0, error)
            build = self.create_batch(1, device_index=device_index)
            build_key = self.add_column(
                build, (ctypes.c_int64 * 1)(7), 2
            )
            build_payload = self.add_string_column(build, [b"seven"])
            status, error = self.persistent_build_update(
                state, build, [build_key], [build_payload]
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe = self.create_batch(row_count, device_index=device_index)
            probe_values = (ctypes.c_int64 * row_count)(
                *([7] * (row_count - 1) + [8])
            )
            probe_key = self.add_column(probe, probe_values, 2)
            accumulated = self.persistent_accumulate_build_matches(
                state,
                probe,
                [probe_key],
                max_probe_rows=row_count,
                max_live_payload_bytes=1024 * 1024 * 1024,
            )
            self.assertEqual(accumulated["status"], 0, accumulated["error"])
            peak = self.library.tqex_hash_join_state_peak_payload_bytes(state)
            frozen = self.persistent_finalize_build_matches(state)
            self.assertEqual(frozen["status"], 0, frozen["error"])
            self.assertEqual(frozen["result"].matched_build_count, 1)
            return peak, frozen["result"].matched_build_count
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
            if probe:
                self.library.tqex_batch_destroy(probe)
            if build:
                self.library.tqex_batch_destroy(build)
            if state:
                self.library.tqex_hash_join_state_destroy(state)

    def test_build_output_existence_tile_scales_bounded_preflight_cpu(self):
        peak_4k, matched_4k = self._run_build_output_existence_tile_case(4096)
        peak_16k, matched_16k = self._run_build_output_existence_tile_case(16384)
        peak_64k, matched_64k = self._run_build_output_existence_tile_case(65536)
        self.assertEqual((matched_4k, matched_16k, matched_64k), (1, 1, 1))
        self.assertLess(peak_4k, peak_16k)
        self.assertLess(peak_16k, peak_64k)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_build_output_existence_16k_tile_cuda_matches_cpu(self):
        cuda = self._run_build_output_existence_tile_case(
            16384, row_count=20_000, device_index=0
        )
        cpu = self._run_build_output_existence_tile_case(
            16384, row_count=20_000, device_index=-1
        )
        self.assertEqual(cuda, cpu)

    def test_build_output_semi_fault_before_publish_is_unchanged_and_retriable(self):
        variable = "TQEX_TEST_HASH_JOIN_FAIL_BEFORE_BUILD_MATCH_PUBLISH"
        previous = os.environ.get(variable)

        def create_ready_state():
            state, status, error = self.create_build_output_persistent_state(
                [2], max_build_rows=8
            )
            self.assertEqual(status, 0, error)
            build = self.create_batch(1)
            probe = self.create_batch(1)
            build_key = self.add_column(
                build, (ctypes.c_int64 * 1)(7), 2
            )
            build_payload = self.add_string_column(build, [b"seven"])
            update_status, update_error = self.persistent_build_update(
                state, build, [build_key], [build_payload]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 1)(7), 2
            )
            return state, build, probe, probe_key

        states = []
        batches = []
        try:
            unchanged_state, build, probe, probe_key = create_ready_state()
            states.append(unchanged_state)
            batches.extend((build, probe))
            os.environ[variable] = "1"
            injected = self.persistent_accumulate_build_matches(
                unchanged_state, probe, [probe_key]
            )
            self.assertNotEqual(injected["status"], 0)
            self.assertIn("before build-match bitmap publish", injected["error"])
            os.environ.pop(variable, None)
            unchanged = self.persistent_finalize_build_matches(unchanged_state)
            self.assertEqual(unchanged["status"], 0, unchanged["error"])
            self.assertEqual(unchanged["result"].matched_build_count, 0)

            retry_state, build, probe, probe_key = create_ready_state()
            states.append(retry_state)
            batches.extend((build, probe))
            os.environ[variable] = "1"
            injected = self.persistent_accumulate_build_matches(
                retry_state, probe, [probe_key]
            )
            self.assertNotEqual(injected["status"], 0)
            os.environ.pop(variable, None)
            retried = self.persistent_accumulate_build_matches(
                retry_state, probe, [probe_key]
            )
            self.assertEqual(retried["status"], 0, retried["error"])
            frozen = self.persistent_finalize_build_matches(retry_state)
            self.assertEqual(frozen["status"], 0, frozen["error"])
            self.assertEqual(frozen["result"].matched_build_count, 1)
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            for state in states:
                self.library.tqex_hash_join_state_destroy(state)

    def test_build_output_semi_rechecks_thread_cap_at_every_phase(self):
        previous_threads = torch.get_num_threads()
        previous_cap = os.environ.get("TQEX_MAX_CPU_THREADS")
        state = None
        build = None
        probe = None
        output = None
        try:
            os.environ["TQEX_MAX_CPU_THREADS"] = "8"
            state, status, error = self.create_build_output_persistent_state(
                [2], max_build_rows=8
            )
            self.assertEqual(status, 0, error)
            build = self.create_batch(1)
            probe = self.create_batch(1)
            build_key = self.add_column(
                build, (ctypes.c_int64 * 1)(7), 2
            )
            build_payload = self.add_string_column(build, [b"seven"])
            update_status, update_error = self.persistent_build_update(
                state, build, [build_key], [build_payload]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 1)(7), 2
            )

            torch.set_num_threads(16)
            accumulated = self.persistent_accumulate_build_matches(
                state, probe, [probe_key]
            )
            self.assertEqual(accumulated["status"], 0, accumulated["error"])
            self.assertLessEqual(torch.get_num_threads(), 8)

            torch.set_num_threads(16)
            frozen = self.persistent_finalize_build_matches(state)
            self.assertEqual(frozen["status"], 0, frozen["error"])
            self.assertLessEqual(torch.get_num_threads(), 8)

            torch.set_num_threads(16)
            window = self.persistent_project_matched_build_window(state, 0, 1)
            self.assertEqual(window["status"], 0, window["error"])
            output = window["batch"]
            self.assertLessEqual(torch.get_num_threads(), 8)
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            if build:
                self.library.tqex_batch_destroy(build)
            if probe:
                self.library.tqex_batch_destroy(probe)
            if state:
                self.library.tqex_hash_join_state_destroy(state)
            torch.set_num_threads(previous_threads)
            if previous_cap is None:
                os.environ.pop("TQEX_MAX_CPU_THREADS", None)
            else:
                os.environ["TQEX_MAX_CPU_THREADS"] = previous_cap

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

    def test_build_unique_dense_exact_join_kinds_and_payload_projection(self):
        expected_probe_rows = {
            1: [0, 2, 3],
            2: [0, 1, 2, 3, 4, 5],
            3: [0, 2, 3],
            4: [1, 4, 5],
        }
        for join_kind in (1, 2, 3, 4):
            with self.subTest(join_kind=join_kind):
                state, status, error = self.create_build_unique_persistent_state(
                    join_kind=join_kind,
                    max_dense_key_range=32,
                    max_build_rows=16,
                )
                self.assertEqual(status, 0, error)
                build = self.create_batch(4)
                probe = self.create_batch(6)
                output = None
                try:
                    build_key = self.add_column(
                        build,
                        (ctypes.c_int64 * 4)(10, 12, 14, 14),
                        2,
                        (ctypes.c_uint8 * 4)(1, 0, 1, 0),
                    )
                    build_payload = self.add_column(
                        build, (ctypes.c_int64 * 4)(100, 120, 140, 141), 2
                    )
                    update = self.persistent_build_update(
                        state, build, [build_key], [build_payload]
                    )
                    self.assertEqual(update[0], 0, update[1])
                    self.assertEqual(
                        self.library.tqex_hash_join_state_index_run_count(state), 0
                    )
                    self.assertEqual(self.persistent_finalize_build(state)[0], 0)
                    self.assertEqual(
                        self.library.tqex_hash_join_state_build_unique_index_kind(
                            state
                        ),
                        1,
                    )

                    probe_key = self.add_column(
                        probe,
                        (ctypes.c_int64 * 6)(14, 13, 10, 10, 12, 99),
                        2,
                        (ctypes.c_uint8 * 6)(1, 1, 1, 1, 0, 1),
                    )
                    probe_payload = self.add_column(
                        probe,
                        (ctypes.c_int64 * 6)(1000, 1001, 1002, 1003, 1004, 1005),
                        2,
                    )
                    projected = self.persistent_probe_bounded(
                        state,
                        probe,
                        [probe_key],
                        [probe_payload],
                        include_row_ids=True,
                    )
                    self.assertEqual(projected["status"], 0, projected["error"])
                    output = projected["batch"]
                    expected = expected_probe_rows[join_kind]
                    self.assertEqual(projected["result"].output_count, len(expected))
                    self.assertEqual(projected["result"].matched_build_count, 2)
                    self.assertEqual(projected["result"].unmatched_build_count, 2)
                    for position, probe_row in enumerate(expected):
                        self.assertEqual(
                            self.selected_positions_equal_int64(
                                output, 0, probe_row
                            ),
                            [position],
                        )
                    if join_kind in (1, 2):
                        self.assertEqual(
                            self.library.tqex_batch_column_count(output), 4
                        )
                        if join_kind == 1:
                            self.assertEqual(
                                self.selected_positions_equal_int64(output, 1, 2),
                                [0],
                            )
                            self.assertEqual(
                                self.selected_positions_equal_int64(output, 1, 0),
                                [1, 2],
                            )
                            self.assertEqual(
                                self.selected_positions_equal_int64(output, 3, 140),
                                [0],
                            )
                            self.assertEqual(
                                self.selected_positions_equal_int64(output, 3, 100),
                                [1, 2],
                            )
                        else:
                            self.assertEqual(
                                self.selected_positions_is_null(output, 1), [1, 4, 5]
                            )
                            self.assertEqual(
                                self.selected_positions_is_null(output, 3), [1, 4, 5]
                            )
                    else:
                        self.assertEqual(
                            self.library.tqex_batch_column_count(output), 3
                        )
                        self.assertEqual(
                            self.selected_positions_is_null(output, 1),
                            list(range(len(expected))),
                        )
                finally:
                    if output:
                        self.library.tqex_batch_destroy(output)
                    self.library.tqex_batch_destroy(build)
                    self.library.tqex_batch_destroy(probe)
                    self.library.tqex_hash_join_state_destroy(state)

    def test_build_unique_sorted_extreme_keys_duplicate_rejection_and_generic_fallback(self):
        state, status, error = self.create_build_unique_persistent_state(
            max_dense_key_range=4, max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(3)
        probe = self.create_batch(4)
        output = None
        try:
            build_key = self.add_column(
                build,
                (ctypes.c_int64 * 3)(-(1 << 63), 0, (1 << 63) - 1),
                2,
            )
            build_payload = self.add_column(
                build, (ctypes.c_int64 * 3)(11, 22, 33), 2
            )
            self.assertEqual(
                self.persistent_build_update(
                    state, build, [build_key], [build_payload]
                )[0],
                0,
            )
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            self.assertEqual(
                self.library.tqex_hash_join_state_build_unique_index_kind(state), 2
            )
            probe_key = self.add_column(
                probe,
                (ctypes.c_int64 * 4)(
                    (1 << 63) - 1,
                    -(1 << 63),
                    1,
                    0,
                ),
                2,
            )
            projected = self.persistent_probe(
                state, probe, [probe_key], include_row_ids=True
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 3)
            self.assertEqual(
                self.selected_positions_equal_int64(output, 0, 0), [0]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(output, 1, 2), [0]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(output, 0, 1), [1]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(output, 1, 0), [1]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(output, 0, 3), [2]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(output, 1, 1), [2]
            )
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

        duplicate_state, status, error = self.create_build_unique_persistent_state(
            max_dense_key_range=32, max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        duplicate_builds = [self.create_batch(1), self.create_batch(1)]
        try:
            for duplicate_build in duplicate_builds:
                duplicate_key = self.add_column(
                    duplicate_build, (ctypes.c_int64 * 1)(7), 2
                )
                self.assertEqual(
                    self.persistent_build_update(
                        duplicate_state, duplicate_build, [duplicate_key]
                    )[0],
                    0,
                )
            finalize_status, finalize_error = self.persistent_finalize_build(
                duplicate_state
            )
            self.assertEqual(finalize_status, 1)
            self.assertIn("duplicate valid build keys", finalize_error)
            self.assertEqual(
                self.library.tqex_hash_join_state_build_unique_index_kind(
                    duplicate_state
                ),
                0,
            )
        finally:
            for duplicate_build in duplicate_builds:
                self.library.tqex_batch_destroy(duplicate_build)
            self.library.tqex_hash_join_state_destroy(duplicate_state)

        generic_state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=64 * 1024 * 1024, max_build_rows=8
        )
        self.assertEqual(status, 0, error)
        generic_build = self.create_batch(2)
        generic_probe = self.create_batch(1)
        generic_output = None
        try:
            build_key = self.add_column(
                generic_build, (ctypes.c_int64 * 2)(7, 7), 2
            )
            probe_key = self.add_column(
                generic_probe, (ctypes.c_int64 * 1)(7), 2
            )
            self.assertEqual(
                self.persistent_build_update(
                    generic_state, generic_build, [build_key]
                )[0],
                0,
            )
            self.assertEqual(self.persistent_finalize_build(generic_state)[0], 0)
            self.assertEqual(
                self.library.tqex_hash_join_state_build_unique_index_kind(
                    generic_state
                ),
                0,
            )
            projected = self.persistent_probe(
                generic_state, generic_probe, [probe_key], include_row_ids=True
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            generic_output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 2)
        finally:
            if generic_output:
                self.library.tqex_batch_destroy(generic_output)
            self.library.tqex_batch_destroy(generic_build)
            self.library.tqex_batch_destroy(generic_probe)
            self.library.tqex_hash_join_state_destroy(generic_state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_build_unique_dense_and_sorted_cuda_match_cpu(self):
        def run(device_index, max_dense_key_range):
            state, status, error = self.create_build_unique_persistent_state(
                max_dense_key_range=max_dense_key_range,
                max_build_rows=16,
                device_index=device_index,
                join_kind=2,
            )
            self.assertEqual(status, 0, error)
            build = self.create_batch(3, device_index=device_index)
            probe = self.create_batch(5, device_index=device_index)
            output = None
            try:
                build_key = self.add_column(
                    build, torch.tensor([-4, 2, 9], dtype=torch.int64), 2
                )
                build_payload = self.add_column(
                    build, torch.tensor([40, 20, 90], dtype=torch.int64), 2
                )
                self.assertEqual(
                    self.persistent_build_update(
                        state, build, [build_key], [build_payload]
                    )[0],
                    0,
                )
                self.assertEqual(self.persistent_finalize_build(state)[0], 0)
                probe_key = self.add_column(
                    probe, torch.tensor([9, 8, -4, 2, 99], dtype=torch.int64), 2
                )
                projected = self.persistent_probe_bounded(
                    state, probe, [probe_key], include_row_ids=True
                )
                self.assertEqual(projected["status"], 0, projected["error"])
                output = projected["batch"]
                return {
                    "kind": self.library.tqex_hash_join_state_build_unique_index_kind(
                        state
                    ),
                    "count": projected["result"].output_count,
                    "probe_rows": [
                        self.selected_positions_equal_int64(
                            output, 0, row, device_index=device_index
                        )
                        for row in range(5)
                    ],
                    "build_rows": [
                        self.selected_positions_equal_int64(
                            output, 1, row, device_index=device_index
                        )
                        for row in range(3)
                    ],
                    "null_build": self.selected_positions_is_null(
                        output, 1, device_index=device_index
                    ),
                }
            finally:
                if output:
                    self.library.tqex_batch_destroy(output)
                self.library.tqex_batch_destroy(build)
                self.library.tqex_batch_destroy(probe)
                self.library.tqex_hash_join_state_destroy(state)

        for max_dense_key_range in (32, 0):
            with self.subTest(max_dense_key_range=max_dense_key_range):
                self.assertEqual(
                    run(0, max_dense_key_range),
                    run(-1, max_dense_key_range),
                )

    def test_bounded_persistent_payload_caps_fail_before_mutation_and_are_reusable(self):
        state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=10_000, max_build_rows=1_000
        )
        self.assertEqual(status, 0, error)
        large_build = self.create_batch(100)
        small_build = self.create_batch(1)
        probe = self.create_batch(10)
        output_batch = None
        try:
            large_key = self.add_column(
                large_build, (ctypes.c_int64 * 100)(*([7] * 100)), 2
            )
            large_payload = self.add_string_column(
                large_build, [b"m"] * 100
            )
            failed_status, failed_error = self.persistent_build_update(
                state, large_build, [large_key], [large_payload]
            )
            self.assertNotEqual(failed_status, 0)
            self.assertIn("requested=", failed_error)
            self.assertIn("budget=10000", failed_error)
            self.assertEqual(
                self.library.tqex_hash_join_state_build_row_count(state), 0
            )

            small_key = self.add_column(
                small_build, (ctypes.c_int64 * 1)(7), 2
            )
            small_payload = self.add_string_column(small_build, [b"m"])
            ok_status, ok_error = self.persistent_build_update(
                state, small_build, [small_key], [small_payload]
            )
            self.assertEqual(ok_status, 0, ok_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            current = self.library.tqex_hash_join_state_current_payload_bytes(
                state
            )
            peak = self.library.tqex_hash_join_state_peak_payload_bytes(state)
            self.assertGreater(current, 0)
            self.assertGreaterEqual(peak, current)
            self.assertLessEqual(peak, 10_000)

            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 10)(*([7] * 10)), 2
            )
            probe_payload = self.add_string_column(
                probe, [b"priority"] * 10
            )
            null_payload_batch = ctypes.c_void_p()
            null_payload_result = HashJoinResult()
            null_payload_error = ctypes.create_string_buffer(ERROR_CAPACITY)
            null_payload_status = (
                self.library.tqex_hash_join_state_probe_batch_project_bounded(
                    state,
                    probe,
                    (ctypes.c_int32 * 1)(probe_key),
                    1,
                    None,
                    1,
                    0,
                    -1,
                    20,
                    10_000,
                    500_000,
                    ctypes.byref(null_payload_batch),
                    ctypes.byref(null_payload_result),
                    null_payload_error,
                    len(null_payload_error),
                )
            )
            self.assertNotEqual(null_payload_status, 0)
            self.assertFalse(null_payload_batch)
            self.assertIn(
                "0..8 payloads per side",
                null_payload_error.value.decode("utf-8", errors="replace"),
            )
            row_limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=5,
                max_output_payload_bytes=10_000,
                max_live_payload_bytes=10_000,
            )
            self.assertNotEqual(row_limited["status"], 0)
            self.assertFalse(row_limited["batch"])
            self.assertIn("output rows requested=10 budget=5", row_limited["error"])

            byte_limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=20,
                max_output_payload_bytes=100,
                max_live_payload_bytes=10_000,
            )
            self.assertNotEqual(byte_limited["status"], 0)
            self.assertFalse(byte_limited["batch"])
            self.assertIn("output payload", byte_limited["error"])

            live_limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=20,
                max_output_payload_bytes=10_000,
                max_live_payload_bytes=100,
            )
            self.assertNotEqual(live_limited["status"], 0)
            self.assertFalse(live_limited["batch"])
            self.assertIn("requested=", live_limited["error"])
            self.assertIn("budget=100", live_limited["error"])

            success = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=20,
                max_output_payload_bytes=10_000,
                max_live_payload_bytes=500_000,
            )
            self.assertEqual(success["status"], 0, success["error"])
            output_batch = success["batch"]
            self.assertEqual(success["result"].output_count, 10)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(large_build)
            self.library.tqex_batch_destroy(small_build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_persistent_left_is_exact_budgeted_and_reusable(self):
        state, status, error = self.create_bounded_persistent_state(
            [2],
            max_resident_payload_bytes=128 * 1024 * 1024,
            initial_build_capacity=1,
            max_build_rows=16,
            join_kind=2,
        )
        self.assertEqual(status, 0, error)
        build_batches = [self.create_batch(3), self.create_batch(2)]
        probe = self.create_batch(5)
        output_batches = []
        try:
            first_key = self.add_column(
                build_batches[0], (ctypes.c_int64 * 3)(1, 1, 2), 2
            )
            first_payload = self.add_column(
                build_batches[0], (ctypes.c_int64 * 3)(100, 101, 200), 2
            )
            second_key = self.add_column(
                build_batches[1],
                (ctypes.c_int64 * 2)(3, 9),
                2,
                (ctypes.c_uint8 * 2)(1, 0),
            )
            second_payload = self.add_column(
                build_batches[1], (ctypes.c_int64 * 2)(300, 900), 2
            )
            for batch, key, payload in (
                (build_batches[0], first_key, first_payload),
                (build_batches[1], second_key, second_payload),
            ):
                update_status, update_error = self.persistent_build_update(
                    state, batch, [key], [payload]
                )
                self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_key = self.add_column(
                probe,
                (ctypes.c_int64 * 5)(1, 2, 4, 9, 3),
                2,
                (ctypes.c_uint8 * 5)(1, 1, 1, 0, 1),
            )
            probe_payload = self.add_column(
                probe, (ctypes.c_int64 * 5)(10, 20, 40, 90, 30), 2
            )

            row_limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=5,
                max_output_payload_bytes=1 << 20,
                max_live_payload_bytes=1 << 24,
                include_row_ids=True,
            )
            self.assertNotEqual(row_limited["status"], 0)
            self.assertFalse(row_limited["batch"])
            self.assertIn("output rows requested=6 budget=5", row_limited["error"])

            payload_limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=6,
                max_output_payload_bytes=0,
                max_live_payload_bytes=1 << 24,
                include_row_ids=True,
            )
            self.assertNotEqual(payload_limited["status"], 0)
            self.assertFalse(payload_limited["batch"])
            output_payload = self._requested_payload_bytes(payload_limited["error"])
            self.assertGreater(output_payload, 0)
            payload_minus_one = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=6,
                max_output_payload_bytes=output_payload - 1,
                max_live_payload_bytes=1 << 24,
                include_row_ids=True,
            )
            self.assertNotEqual(payload_minus_one["status"], 0)
            self.assertFalse(payload_minus_one["batch"])

            live_budget = 1
            while True:
                attempt = self.persistent_probe_bounded(
                    state,
                    probe,
                    [probe_key],
                    [probe_payload],
                    max_output_rows=6,
                    max_output_payload_bytes=output_payload,
                    max_live_payload_bytes=live_budget,
                    include_row_ids=True,
                )
                if attempt["status"] == 0:
                    output_batches.append(attempt["batch"])
                    break
                self.assertFalse(attempt["batch"])
                requested = self._requested_payload_bytes(attempt["error"])
                self.assertGreater(requested, live_budget)
                live_budget = requested

            live_minus_one = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=6,
                max_output_payload_bytes=output_payload,
                max_live_payload_bytes=live_budget - 1,
                include_row_ids=True,
            )
            self.assertNotEqual(live_minus_one["status"], 0)
            self.assertFalse(live_minus_one["batch"])

            exact = output_batches[-1]
            self.assertEqual(self.library.tqex_batch_row_count(exact), 6)
            self.assertEqual(self.library.tqex_batch_column_count(exact), 4)
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 0, 0), [0, 1]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 0, 1), [2]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 0, 2), [3]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 0, 3), [4]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 0, 4), [5]
            )
            self.assertEqual(self.selected_positions_is_null(exact, 1), [3, 4])
            self.assertEqual(self.selected_positions_is_null(exact, 3), [3, 4])
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 3, 100), [0]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 3, 101), [1]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 3, 200), [2]
            )
            self.assertEqual(
                self.selected_positions_equal_int64(exact, 3, 300), [5]
            )
        finally:
            for output in output_batches:
                if output:
                    self.library.tqex_batch_destroy(output)
            for batch in build_batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_persistent_left_empty_build_emits_nullable_payload(self):
        state, status, error = self.create_bounded_persistent_state(
            [2],
            max_resident_payload_bytes=16 * 1024 * 1024,
            max_build_rows=8,
            join_kind=2,
        )
        self.assertEqual(status, 0, error)
        empty_build = self.create_batch(0)
        probe = self.create_batch(2)
        output = None
        try:
            build_key = self.add_column(empty_build, None, 2)
            build_payload = self.add_column(empty_build, None, 2)
            update_status, update_error = self.persistent_build_update(
                state, empty_build, [build_key], [build_payload]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)

            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 2)(7, 8), 2
            )
            projected = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                max_output_rows=2,
                max_output_payload_bytes=1024,
                max_live_payload_bytes=1 << 20,
                include_row_ids=True,
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 2)
            self.assertEqual(self.library.tqex_batch_column_count(output), 3)
            self.assertEqual(self.selected_positions_is_null(output, 1), [0, 1])
            self.assertEqual(self.selected_positions_is_null(output, 2), [0, 1])
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(empty_build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_bounded_persistent_left_cpu_cuda_parity(self):
        observed = []
        for device_index in (-1, 0):
            state, status, error = self.create_bounded_persistent_state(
                [2],
                max_resident_payload_bytes=32 * 1024 * 1024,
                initial_build_capacity=1,
                max_build_rows=8,
                device_index=device_index,
                join_kind=2,
            )
            self.assertEqual(status, 0, error)
            build = self.create_batch(3, device_index=device_index)
            probe = self.create_batch(4, device_index=device_index)
            output = None
            try:
                build_key = self.add_column(
                    build,
                    (ctypes.c_int64 * 3)(1, 1, 9),
                    2,
                    (ctypes.c_uint8 * 3)(1, 1, 0),
                )
                build_payload = self.add_column(
                    build, (ctypes.c_int64 * 3)(100, 101, 900), 2
                )
                update_status, update_error = self.persistent_build_update(
                    state, build, [build_key], [build_payload]
                )
                self.assertEqual(update_status, 0, update_error)
                self.assertEqual(self.persistent_finalize_build(state)[0], 0)

                probe_key = self.add_column(
                    probe,
                    (ctypes.c_int64 * 4)(1, 2, 9, 3),
                    2,
                    (ctypes.c_uint8 * 4)(1, 1, 0, 1),
                )
                projected = self.persistent_probe_bounded(
                    state,
                    probe,
                    [probe_key],
                    max_output_rows=5,
                    max_output_payload_bytes=4096,
                    max_live_payload_bytes=1 << 22,
                    include_row_ids=True,
                )
                self.assertEqual(projected["status"], 0, projected["error"])
                output = projected["batch"]
                observed.append(
                    (
                        projected["result"].output_count,
                        projected["result"].matched_build_count,
                        projected["result"].unmatched_build_count,
                        self.selected_positions_equal_int64(
                            output, 0, 0, device_index=device_index
                        ),
                        self.selected_positions_is_null(
                            output, 1, device_index=device_index
                        ),
                        self.selected_positions_is_null(
                            output, 2, device_index=device_index
                        ),
                    )
                )
            finally:
                if output:
                    self.library.tqex_batch_destroy(output)
                self.library.tqex_batch_destroy(build)
                self.library.tqex_batch_destroy(probe)
                self.library.tqex_hash_join_state_destroy(state)
        self.assertEqual(observed[0], observed[1])
        self.assertEqual(observed[0], (5, 2, 1, [0, 1], [2, 3, 4], [2, 3, 4]))

    def test_bounded_persistent_anti_cpu_empty_duplicate_null_and_selection(self):
        def run(build_count, build_values, build_validity):
            state, status, error = self.create_bounded_persistent_state(
                [2],
                max_resident_payload_bytes=32 * 1024 * 1024,
                initial_build_capacity=1 if build_count else 0,
                max_build_rows=8,
                join_kind=4,
            )
            self.assertEqual(status, 0, error)
            build = self.create_batch(build_count)
            probe = self.create_batch(5)
            output = None
            try:
                build_key = self.add_column(
                    build, build_values, 2, build_validity
                )
                build_payload = self.add_column(
                    build,
                    (ctypes.c_int64 * build_count)(
                        *range(100, 100 + build_count)
                    )
                    if build_count
                    else None,
                    2,
                )
                update_status, update_error = self.persistent_build_update(
                    state, build, [build_key], [build_payload]
                )
                self.assertEqual(update_status, 0, update_error)
                self.assertEqual(self.persistent_finalize_build(state)[0], 0)

                probe_key = self.add_column(
                    probe,
                    (ctypes.c_int64 * 5)(1, 2, 3, 9, 4),
                    2,
                    (ctypes.c_uint8 * 5)(1, 1, 1, 0, 1),
                )
                probe_payload = self.add_column(
                    probe, (ctypes.c_int64 * 5)(10, 20, 30, 40, 50), 2
                )
                selection_slot = self.add_column(
                    probe, (ctypes.c_uint8 * 5)(1, 0, 1, 1, 1), 5
                )
                selection_error = ctypes.create_string_buffer(ERROR_CAPACITY)
                self.assertEqual(
                    self.library.tqex_batch_intersect_selection_bool_slot(
                        probe,
                        selection_slot,
                        selection_error,
                        len(selection_error),
                    ),
                    0,
                    selection_error.value.decode("utf-8", errors="replace"),
                )
                projected = self.persistent_probe_bounded(
                    state,
                    probe,
                    [probe_key],
                    [probe_payload],
                    max_output_rows=5,
                    max_output_payload_bytes=4096,
                    max_live_payload_bytes=8 * 1024 * 1024,
                )
                self.assertEqual(projected["status"], 0, projected["error"])
                output = projected["batch"]
                self.assertEqual(
                    self.library.tqex_batch_column_count(output), 1
                )
                return (
                    projected["result"].output_count,
                    [
                        value
                        for value in (10, 20, 30, 40, 50)
                        if self.selected_positions_equal_int64(
                            output, 0, value
                        )
                    ],
                )
            finally:
                if output:
                    self.library.tqex_batch_destroy(output)
                self.library.tqex_batch_destroy(build)
                self.library.tqex_batch_destroy(probe)
                self.library.tqex_hash_join_state_destroy(state)

        duplicate_build = run(
            4,
            (ctypes.c_int64 * 4)(1, 1, 2, 9),
            (ctypes.c_uint8 * 4)(1, 1, 1, 0),
        )
        self.assertEqual(duplicate_build, (3, [30, 40, 50]))
        self.assertEqual(run(0, None, None), (4, [10, 30, 40, 50]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_bounded_persistent_anti_cpu_cuda_parity(self):
        observed = []
        for device_index in (-1, 0):
            state, status, error = self.create_bounded_persistent_state(
                [2],
                max_resident_payload_bytes=32 * 1024 * 1024,
                initial_build_capacity=1,
                max_build_rows=8,
                device_index=device_index,
                join_kind=4,
            )
            self.assertEqual(status, 0, error)
            build = self.create_batch(4, device_index=device_index)
            probe = self.create_batch(5, device_index=device_index)
            output = None
            try:
                build_key = self.add_column(
                    build,
                    (ctypes.c_int64 * 4)(1, 1, 2, 9),
                    2,
                    (ctypes.c_uint8 * 4)(1, 1, 1, 0),
                )
                build_payload = self.add_column(
                    build, (ctypes.c_int64 * 4)(100, 101, 200, 900), 2
                )
                update_status, update_error = self.persistent_build_update(
                    state, build, [build_key], [build_payload]
                )
                self.assertEqual(update_status, 0, update_error)
                self.assertEqual(self.persistent_finalize_build(state)[0], 0)

                probe_key = self.add_column(
                    probe,
                    (ctypes.c_int64 * 5)(1, 3, 9, 2, 4),
                    2,
                    (ctypes.c_uint8 * 5)(1, 1, 0, 1, 1),
                )
                probe_payload = self.add_column(
                    probe, (ctypes.c_int64 * 5)(10, 20, 30, 40, 50), 2
                )
                projected = self.persistent_probe_bounded(
                    state,
                    probe,
                    [probe_key],
                    [probe_payload],
                    max_output_rows=5,
                    max_output_payload_bytes=4096,
                    max_live_payload_bytes=8 * 1024 * 1024,
                )
                self.assertEqual(projected["status"], 0, projected["error"])
                output = projected["batch"]
                observed.append(
                    (
                        projected["result"].output_count,
                        projected["result"].matched_build_count,
                        projected["result"].unmatched_build_count,
                        self.library.tqex_batch_column_count(output),
                        tuple(
                            self.selected_positions_equal_int64(
                                output, 0, value, device_index=device_index
                            )
                            for value in (20, 30, 50)
                        ),
                    )
                )
            finally:
                if output:
                    self.library.tqex_batch_destroy(output)
                self.library.tqex_batch_destroy(build)
                self.library.tqex_batch_destroy(probe)
                self.library.tqex_hash_join_state_destroy(state)
        self.assertEqual(observed[0], observed[1])
        self.assertEqual(observed[0], (3, 3, 1, 1, ([0], [1], [2])))

    def test_bounded_persistent_anti_output_row_budget_is_retriable(self):
        state, status, error = self.create_bounded_persistent_state(
            [2],
            max_resident_payload_bytes=32 * 1024 * 1024,
            initial_build_capacity=1,
            max_build_rows=8,
            join_kind=4,
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(1)
        probe = self.create_batch(4)
        output = None
        try:
            build_key = self.add_column(
                build, (ctypes.c_int64 * 1)(1), 2
            )
            self.assertEqual(
                self.persistent_build_update(state, build, [build_key])[0], 0
            )
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 4)(1, 2, 3, 4), 2
            )

            limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                max_output_rows=2,
                max_output_payload_bytes=4096,
                max_live_payload_bytes=8 * 1024 * 1024,
            )
            self.assertNotEqual(limited["status"], 0)
            self.assertFalse(limited["batch"])
            self.assertIn(
                "output rows requested=3 budget=2", limited["error"]
            )

            success = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                max_output_rows=3,
                max_output_payload_bytes=4096,
                max_live_payload_bytes=8 * 1024 * 1024,
            )
            self.assertEqual(success["status"], 0, success["error"])
            output = success["batch"]
            self.assertEqual(success["result"].output_count, 3)
            self.assertLessEqual(
                self.library.tqex_hash_join_state_peak_payload_bytes(state),
                8 * 1024 * 1024,
            )
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_zero_row_varchar_sentinel_is_preflighted_and_retriable(self):
        rejected_state, status, error = self.create_bounded_persistent_state(
            [2],
            max_resident_payload_bytes=1,
            initial_build_capacity=1,
            max_build_rows=10,
        )
        self.assertNotEqual(status, 0)
        self.assertFalse(rejected_state)
        self.assertIn("requested=", error)
        self.assertIn("budget=1", error)

        state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=1, max_build_rows=10
        )
        self.assertEqual(status, 0, error)
        empty = self.create_batch(0)
        try:
            key_slot = self.add_column(empty, None, 2)
            payload_slot = self.add_string_column(empty, [])
            for _ in range(2):
                update_status, update_error = self.persistent_build_update(
                    state, empty, [key_slot], [payload_slot]
                )
                self.assertNotEqual(update_status, 0)
                self.assertIn("requested=4104", update_error)
                self.assertIn("budget=1", update_error)
                self.assertNotIn("poison", update_error.lower())
                self.assertEqual(
                    self.library.tqex_hash_join_state_build_row_count(state), 0
                )
            finalize_status, finalize_error = self.persistent_finalize_build(state)
            self.assertNotEqual(finalize_status, 0)
            self.assertIn("schema", finalize_error)
            self.assertNotIn("poison", finalize_error.lower())
        finally:
            self.library.tqex_batch_destroy(empty)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_probe_accounts_large_build_masks_before_empty_probe(self):
        state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=100 * 1024 * 1024,
            max_build_rows=2_000
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(1_000)
        probe = self.create_batch(0)
        output_batch = None
        try:
            build_key = self.add_column(
                build, (ctypes.c_int64 * 1_000)(*range(1_000)), 2
            )
            build_payload = self.add_string_column(build, [b"m"] * 1_000)
            update_status, update_error = self.persistent_build_update(
                state, build, [build_key], [build_payload]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            current = self.library.tqex_hash_join_state_current_payload_bytes(
                state
            )
            probe_key = self.add_column(probe, None, 2)
            probe_payload = self.add_string_column(probe, [])

            limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=1,
                max_output_payload_bytes=100,
                max_live_payload_bytes=current + 100,
            )
            self.assertNotEqual(limited["status"], 0)
            self.assertFalse(limited["batch"])
            self.assertIn("probe input", limited["error"])
            self.assertIn("requested=", limited["error"])

            success = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=1,
                max_output_payload_bytes=100,
                max_live_payload_bytes=current + 100_000,
            )
            self.assertEqual(success["status"], 0, success["error"])
            output_batch = success["batch"]
            self.assertEqual(success["result"].output_count, 0)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    def test_bounded_probe_long_varchar_gather_preflight_is_recoverable(self):
        state, status, error = self.create_bounded_persistent_state(
            [2], max_resident_payload_bytes=100 * 1024 * 1024,
            max_build_rows=10
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(1)
        probe = self.create_batch(2)
        output_batch = None
        try:
            build_key = self.add_column(build, (ctypes.c_int64 * 1)(7), 2)
            build_payload = self.add_string_column(build, [b""])
            update_status, update_error = self.persistent_build_update(
                state, build, [build_key], [build_payload]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            current = self.library.tqex_hash_join_state_current_payload_bytes(
                state
            )
            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 2)(7, 7), 2
            )
            probe_payload = self.add_string_column(
                probe, [b"y" * 8192, b"z" * 8192]
            )

            limited = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=10,
                max_output_payload_bytes=40_000,
                max_live_payload_bytes=current + 600_000,
            )
            self.assertNotEqual(limited["status"], 0)
            self.assertFalse(limited["batch"])
            self.assertIn("probe projection", limited["error"])
            requested = int(
                limited["error"].split("requested=", 1)[1].split(" ", 1)[0]
            )

            just_below = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=10,
                max_output_payload_bytes=40_000,
                max_live_payload_bytes=requested - 1,
            )
            self.assertNotEqual(just_below["status"], 0)
            self.assertFalse(just_below["batch"])
            self.assertIn(f"requested={requested}", just_below["error"])

            success = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key],
                [probe_payload],
                max_output_rows=10,
                max_output_payload_bytes=40_000,
                max_live_payload_bytes=requested,
            )
            self.assertEqual(success["status"], 0, success["error"])
            output_batch = success["batch"]
            self.assertEqual(success["result"].output_count, 2)
        finally:
            if output_batch:
                self.library.tqex_batch_destroy(output_batch)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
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
        self.assertIn("kPersistentExistenceProbeTiles", persistent)
        self.assertIn("SelectPersistentProbeExistenceTileRows", persistent)
        self.assertNotIn("constexpr int64_t kProbeChunkRows = 4096", persistent)
        self.assertIn("kPersistentExistenceSmallHashRange = 64", persistent)
        self.assertIn(
            "kPersistentExistenceCollisionBuildBlockRows = 256", persistent
        )
        self.assertIn("PreflightPersistentBuildUpdate", persistent)
        self.assertIn("probe candidate expansion", persistent)
        self.assertIn("PersistentProbeOutputPayloadBytes", persistent)
        self.assertNotIn(".to(at::kCPU)", persistent)
        self.assertNotIn(".cpu()", persistent)
        self.assertNotIn("data_ptr<", persistent)
        self.assertNotIn("unordered_map", persistent)
        self.assertNotIn("at::_unique2", persistent)
        self.assertIn("std::atomic<int64_t> peak_resident_payload_bytes", persistent)
        self.assertIn("compare_exchange_weak", persistent)
        build_unique_probe = persistent.split(
            "PersistentMatches MatchPersistentBuildUniqueProbe", 1
        )[1].split("PersistentMatches MatchPersistentProbePairs", 1)[0]
        self.assertIn("build_unique_dense_rows.index_select", build_unique_probe)
        self.assertIn("at::searchsorted", build_unique_probe)
        self.assertNotIn("for (", build_unique_probe)
        self.assertNotIn(".to(at::kCPU)", build_unique_probe)
        self.assertNotIn(".cpu()", build_unique_probe)
        self.assertNotIn("data_ptr<", build_unique_probe)
        accumulation = source.split(
            'extern "C" int32_t tqex_hash_join_state_accumulate_build_matches', 1
        )[1].split(
            'extern "C" int32_t tqex_hash_join_state_finalize_build_matches', 1
        )[0]
        self.assertIn("MatchPersistentProbeExistence", accumulation)
        self.assertIn(
            "accumulated_build_matches = std::move(accumulated)", accumulation
        )
        self.assertNotIn("accumulated_build_matches.copy_", accumulation)
        self.assertNotIn(".to(at::kCPU)", accumulation)
        self.assertNotIn(".cpu()", accumulation)
        self.assertNotIn("data_ptr<", accumulation)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_bounded_inner_generic_payload_cuda_smoke(self):
        state, status, error = self.create_bounded_persistent_state(
            [2, 1],
            max_resident_payload_bytes=128 * 1024 * 1024,
            max_build_rows=8,
            device_index=0,
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(2, device_index=0)
        probe = self.create_batch(2, device_index=0)
        output = None
        try:
            build_key64 = self.add_column(
                build, (ctypes.c_int64 * 2)(7, 8), 2
            )
            build_key32 = self.add_column(
                build, (ctypes.c_int32 * 2)(70, 80), 1
            )
            build_i32 = self.add_column(
                build, (ctypes.c_int32 * 2)(700, 800), 1
            )
            build_text = self.add_string_column(build, [b"gpu-7", b"gpu-8"])
            update_status, update_error = self.persistent_build_update(
                state,
                build,
                [build_key64, build_key32],
                [build_i32, build_text],
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key64 = self.add_column(
                probe, (ctypes.c_int64 * 2)(8, 9), 2
            )
            probe_key32 = self.add_column(
                probe, (ctypes.c_int32 * 2)(80, 90), 1
            )
            probe_i64 = self.add_column(
                probe, (ctypes.c_int64 * 2)(8_000, 9_000), 2
            )
            probe_bool = self.add_column(
                probe, (ctypes.c_uint8 * 2)(1, 0), 5
            )
            projected = self.persistent_probe_bounded(
                state,
                probe,
                [probe_key64, probe_key32],
                [probe_i64, probe_bool],
            )
            self.assertEqual(projected["status"], 0, projected["error"])
            output = projected["batch"]
            self.assertEqual(projected["result"].output_count, 1)
            self.assertEqual(self.library.tqex_batch_column_count(output), 4)
            self.assertEqual(
                self.selected_positions_equal_numeric(
                    output, 0, 8_000, 2, device_index=0
                ),
                [0],
            )
            self.assertEqual(self.selected_positions_bool_true(output, 1), [0])
            self.assert_string_column_values(
                output, 3, [b"gpu-8"], device_index=0
            )
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_build_output_semi_cuda_duplicate_and_window_smoke(self):
        state, status, error = self.create_build_output_persistent_state(
            [2], max_build_rows=8, device_index=0
        )
        self.assertEqual(status, 0, error)
        build = self.create_batch(3, device_index=0)
        probe = self.create_batch(2, device_index=0)
        output = None
        try:
            build_key = self.add_column(
                build, (ctypes.c_int64 * 3)(7, 7, 8), 2
            )
            build_payload = self.add_string_column(
                build, [b"gpu-a", b"gpu-b", b"other"]
            )
            update_status, update_error = self.persistent_build_update(
                state, build, [build_key], [build_payload]
            )
            self.assertEqual(update_status, 0, update_error)
            self.assertEqual(self.persistent_finalize_build(state)[0], 0)
            probe_key = self.add_column(
                probe, (ctypes.c_int64 * 2)(7, 7), 2
            )
            accumulated = self.persistent_accumulate_build_matches(
                state, probe, [probe_key]
            )
            self.assertEqual(accumulated["status"], 0, accumulated["error"])
            frozen = self.persistent_finalize_build_matches(state)
            self.assertEqual(frozen["status"], 0, frozen["error"])
            window = self.persistent_project_matched_build_window(state, 0, 8)
            self.assertEqual(window["status"], 0, window["error"])
            output = window["batch"]
            self.assertEqual((window["total"], window["window"]), (2, 2))
            self.assert_string_column_values(
                output, 0, [b"gpu-a", b"gpu-b"], device_index=0
            )
        finally:
            if output:
                self.library.tqex_batch_destroy(output)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_batch_destroy(probe)
            self.library.tqex_hash_join_state_destroy(state)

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
