import ctypes
import os
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = PROJECT_ROOT / "native" / "src" / "tqex_grouped_aggregate_c_api.cpp"
SOURCE_DEPENDENCIES = (
    SOURCE_FILE,
    PROJECT_ROOT / "native" / "src" / "tqex_batch_internal.hpp",
    PROJECT_ROOT / "native" / "src" / "tqex_selected_ids_internal.hpp",
    PROJECT_ROOT / "native" / "src" / "tqex_thread_config_internal.hpp",
    PROJECT_ROOT / "native" / "include" / "tqex_batch_c_api.h",
    PROJECT_ROOT / "native" / "include" / "tqex_grouped_aggregate_c_api.h",
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
DEFAULT_BATCH_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256

FILTER_COMPARE_EQ = 1



class GroupedAggregateSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
    ]


class GroupedAggregateBatchInput(ctypes.Structure):
    _fields_ = [
        ("input_index", ctypes.c_int32),
        ("data_slot", ctypes.c_int32),
    ]


class GroupedTopNSpec(ctypes.Structure):
    _fields_ = [
        ("aggregate_index", ctypes.c_int32),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("active_group_count", ctypes.c_int64),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class GroupedFilteredTopNSpec(ctypes.Structure):
    _fields_ = [
        ("having_count_aggregate_index", ctypes.c_int32),
        ("order_avg_aggregate_index", ctypes.c_int32),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("having_count_greater_than", ctypes.c_int64),
        ("active_group_count", ctypes.c_int64),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class GroupedOrderKeySpec(ctypes.Structure):
    _fields_ = [
        ("aggregate_index", ctypes.c_int32),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
    ]


class GroupedAggregateResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("value_kind", ctypes.c_int32),
        ("spec_index", ctypes.c_int32),
        ("group_index", ctypes.c_int64),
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


def decode_int128(result: GroupedAggregateResult) -> int:
    raw = (int(result.int128_upper) & ((1 << 64) - 1)) << 64
    raw |= int(result.int128_lower) & ((1 << 64) - 1)
    if result.int128_upper < 0:
        raw -= 1 << 128
    return raw


class GroupedAggregateCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library_path = cls._resolve_library()
        cls.library = ctypes.CDLL(str(cls.library_path))
        cls.batch_library_path = cls._resolve_batch_library()
        cls.batch_library = ctypes.CDLL(str(cls.batch_library_path))
        cls.library.tqex_grouped_aggregate_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_grouped_aggregate_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_backend_available.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_create.argtypes = [
            ctypes.POINTER(GroupedAggregateSpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_create.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_create_bounded.argtypes = [
            ctypes.POINTER(GroupedAggregateSpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_create_bounded.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_reserve.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_reserve.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_active_group_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_grouped_aggregate_state_active_group_count.restype = ctypes.c_int64
        cls.library.tqex_grouped_aggregate_state_allocated_group_capacity.argtypes = [ctypes.c_void_p]
        cls.library.tqex_grouped_aggregate_state_allocated_group_capacity.restype = ctypes.c_int64
        cls.library.tqex_grouped_aggregate_state_max_group_count.argtypes = [ctypes.c_void_p]
        cls.library.tqex_grouped_aggregate_state_max_group_count.restype = ctypes.c_int64
        cls.library.tqex_grouped_aggregate_state_update.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_update.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_update_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_update_many_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(GroupedAggregateBatchInput),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_update_many_batch.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_gather_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_gather_batch.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_gather_sum_greater_than_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_gather_sum_greater_than_batch.restype = (
            ctypes.c_int32
        )
        cls.library.tqex_grouped_aggregate_state_gather_probe_scaled_greater_than_sum_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_gather_probe_scaled_greater_than_sum_batch.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_finalize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedAggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_select_topn_group_ids.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedTopNSpec),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_select_topn_group_ids.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_select_filtered_topn_group_ids.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedFilteredTopNSpec),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_select_filtered_topn_group_ids.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_estimate_ordered_topn_workspace.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedOrderKeySpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_estimate_ordered_topn_workspace.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_select_ordered_topn_group_ids.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupedOrderKeySpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_select_ordered_topn_group_ids.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_finalize_selected.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(GroupedAggregateResult),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_aggregate_state_finalize_selected.restype = ctypes.c_int32
        cls.library.tqex_grouped_aggregate_state_destroy.argtypes = [ctypes.c_void_p]
        cls.batch_library.tqex_batch_c_api_version.restype = ctypes.c_uint32
        cls.batch_library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.batch_library.tqex_batch_create.restype = ctypes.c_int32
        cls.batch_library.tqex_batch_add_column.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.batch_library.tqex_batch_add_column.restype = ctypes.c_int32
        cls.batch_library.tqex_batch_row_count.argtypes = [ctypes.c_void_p]
        cls.batch_library.tqex_batch_row_count.restype = ctypes.c_int64
        cls.batch_library.tqex_batch_column_count.argtypes = [ctypes.c_void_p]
        cls.batch_library.tqex_batch_column_count.restype = ctypes.c_int32
        cls.batch_library.tqex_batch_device_index.argtypes = [ctypes.c_void_p]
        cls.batch_library.tqex_batch_device_index.restype = ctypes.c_int32
        cls.batch_library.tqex_batch_export_selection.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.batch_library.tqex_batch_export_selection.restype = ctypes.c_int32
        cls.batch_library.tqex_batch_reset_selection.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.batch_library.tqex_batch_reset_selection.restype = ctypes.c_int32
        cls.batch_library.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.batch_library.tqex_batch_intersect_selection_bool_slot.restype = (
            ctypes.c_int32
        )
        cls.batch_library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
        cls.batch_library.tqex_filter_state_create.argtypes = [
            ctypes.POINTER(FilterClause),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.batch_library.tqex_filter_state_create.restype = ctypes.c_int32
        cls.batch_library.tqex_filter_state_evaluate_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.batch_library.tqex_filter_state_evaluate_batch.restype = ctypes.c_int32
        cls.batch_library.tqex_filter_state_destroy.argtypes = [ctypes.c_void_p]
        cls.batch_library.tqex_filter_state_destroy.restype = None

    @staticmethod
    def _resolve_library() -> Path:
        env_library = os.environ.get("TQEX_GROUPED_AGGREGATE_LIBRARY")
        if env_library:
            path = Path(env_library).expanduser().resolve()
            if not path.is_file():
                raise AssertionError(f"grouped aggregate library not found: {path}")
            return path

        build_dir = Path(tempfile.gettempdir()) / "tqex-grouped-aggregate-build"
        build_dir.mkdir(parents=True, exist_ok=True)
        library_path = build_dir / "libtqex_grouped_aggregate.so"
        newest_source_mtime = max(path.stat().st_mtime for path in SOURCE_DEPENDENCIES)
        if library_path.is_file() and library_path.stat().st_mtime >= newest_source_mtime:
            return library_path

        abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
        extra_include = [str(PROJECT_ROOT / "native" / "include"), *include_paths()]
        extra_library = library_paths()
        include_args = [f"-I{path}" for path in extra_include]
        library_args = [f"-L{path}" for path in extra_library]
        rpath_args = [f"-Wl,-rpath,{path}" for path in extra_library]

        torch_lib_dir = extra_library[0] if extra_library else None
        if torch_lib_dir is None:
            raise AssertionError("torch library path could not be resolved")

        libs = ["-ltorch", "-ltorch_cpu", "-lc10"]
        for optional_lib in ("torch_cuda", "c10_cuda"):
            if (Path(torch_lib_dir) / f"lib{optional_lib}.so").is_file():
                libs.append(f"-l{optional_lib}")

        command = [
            "g++",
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
    def _resolve_batch_library() -> Path:
        env_library = os.environ.get("TQEX_BATCH_LIBRARY")
        if env_library:
            path = Path(env_library).expanduser().resolve()
            if not path.is_file():
                raise AssertionError(f"batch library not found: {path}")
            return path
        if DEFAULT_BATCH_LIBRARY.is_file():
            return DEFAULT_BATCH_LIBRARY.resolve()
        raise unittest.SkipTest("LibTorch batch library has not been built")

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.library.tqex_grouped_aggregate_backend_available(device_index, error, len(error))
        return available == 1, error.value.decode("utf-8", errors="replace")

    def create_state(self, specs, group_count, device_index=-1, group_id_scalar_type=2):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        spec_array = (GroupedAggregateSpec * len(specs))(*specs)
        status = self.library.tqex_grouped_aggregate_state_create(
            spec_array,
            len(specs),
            group_count,
            group_id_scalar_type,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def create_bounded_state(
        self,
        specs,
        initial_capacity,
        max_groups,
        device_index=-1,
        group_id_scalar_type=2,
    ):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        spec_array = (GroupedAggregateSpec * len(specs))(*specs)
        status = self.library.tqex_grouped_aggregate_state_create_bounded(
            spec_array,
            len(specs),
            initial_capacity,
            max_groups,
            group_id_scalar_type,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def reserve_state(self, state, active_groups):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_reserve(
            state, active_groups, error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def create_batch(self, row_count, device_index=-1):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.batch_library.tqex_batch_create(
            row_count, device_index, ctypes.byref(state), error, len(error)
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def add_batch_column(self, batch, values, scalar_type, validity=None):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        slot = ctypes.c_int32(-1)
        validity_ptr = ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
        status = self.batch_library.tqex_batch_add_column(
            batch,
            ctypes.cast(values, ctypes.c_void_p),
            scalar_type,
            validity_ptr,
            ctypes.byref(slot),
            error,
            len(error),
        )
        return status, slot.value, error.value.decode("utf-8", errors="replace")

    def create_filter_state(self, clauses, root_index=0, device_index=-1):
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        clause_array = (FilterClause * len(clauses))(*clauses)
        status = self.batch_library.tqex_filter_state_create(
            clause_array, len(clauses), root_index, device_index, ctypes.byref(state), error, len(error)
        )
        return status, state, error.value.decode("utf-8", errors="replace")

    def evaluate_batch_selection(self, filter_state, batch, column_slots):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        slots = (ctypes.c_int32 * len(column_slots))(*column_slots)
        status = self.batch_library.tqex_filter_state_evaluate_batch(
            filter_state, batch, slots, len(column_slots), error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def export_batch_selection(self, batch):
        row_count = self.batch_library.tqex_batch_row_count(batch)
        output = (ctypes.c_int64 * max(1, row_count))()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.batch_library.tqex_batch_export_selection(
            batch,
            output,
            len(output),
            ctypes.byref(written),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return list(output[: written.value])

    def reset_batch_selection(self, batch):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.batch_library.tqex_batch_reset_selection(
            batch, error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))

    def intersect_batch_bool(self, batch, slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.batch_library.tqex_batch_intersect_selection_bool_slot(
            batch, slot, error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))

    def gather_sum_greater_than(
        self, state, aggregate_index, constant, batch, group_id_slot
    ):
        raw = constant & ((1 << 128) - 1)
        lower = raw & ((1 << 64) - 1)
        upper_bits = raw >> 64
        upper = upper_bits - (1 << 64) if upper_bits >= (1 << 63) else upper_bits
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_gather_sum_greater_than_batch(
            state,
            aggregate_index,
            lower,
            upper,
            batch,
            group_id_slot,
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        return (
            status,
            output_slot.value,
            error.value.decode("utf-8", errors="replace"),
        )

    def gather_grouped(self, state, aggregate_index, batch, group_id_slot):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_gather_batch(
            state,
            aggregate_index,
            batch,
            group_id_slot,
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        return status, output_slot.value, error.value.decode(
            "utf-8", errors="replace"
        )

    def gather_probe_scaled_greater_than_sum(
        self,
        state,
        aggregate_index,
        probe_multiplier,
        sum_multiplier,
        batch,
        group_id_slot,
        probe_slot,
    ):
        output_slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_gather_probe_scaled_greater_than_sum_batch(
            state,
            aggregate_index,
            probe_multiplier,
            sum_multiplier,
            batch,
            group_id_slot,
            probe_slot,
            ctypes.byref(output_slot),
            error,
            len(error),
        )
        return status, output_slot.value, error.value.decode(
            "utf-8", errors="replace"
        )

    def update_state(self, state, input_index, group_ids, data, count, validity=None):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        validity_ptr = ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
        group_ids_ptr = ctypes.cast(group_ids, ctypes.c_void_p) if group_ids is not None else None
        data_ptr = ctypes.cast(data, ctypes.c_void_p) if data is not None else None
        status = self.library.tqex_grouped_aggregate_state_update(
            state,
            input_index,
            group_ids_ptr,
            data_ptr,
            count,
            validity_ptr,
            error,
            len(error),
        )
        return status, error.value.decode("utf-8", errors="replace")

    def update_many_batch(self, state, batch, group_id_slot, inputs):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        input_array = (
            (GroupedAggregateBatchInput * len(inputs))(*inputs)
            if inputs
            else None
        )
        status = self.library.tqex_grouped_aggregate_state_update_many_batch(
            state,
            batch,
            group_id_slot,
            input_array,
            len(inputs),
            error,
            len(error),
        )
        return status, error.value.decode("utf-8", errors="replace")

    def finalize_state(self, state, result_count):
        results = (GroupedAggregateResult * result_count)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_finalize(
            state, results, result_count, error, len(error)
        )
        return status, list(results), error.value.decode("utf-8", errors="replace")

    def select_topn(self, state, spec, capacity=None):
        if capacity is None:
            capacity = spec.limit
        output = (ctypes.c_int64 * capacity)() if capacity > 0 else None
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_select_topn_group_ids(
            state,
            ctypes.byref(spec),
            output,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        values = [] if output is None else [output[index] for index in range(max(written.value, 0))]
        return status, values, error.value.decode("utf-8", errors="replace")

    def select_filtered_topn(self, state, spec, capacity=None):
        if capacity is None:
            capacity = spec.limit
        output = (ctypes.c_int64 * capacity)() if capacity > 0 else None
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_select_filtered_topn_group_ids(
            state,
            ctypes.byref(spec),
            output,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        values = [] if output is None else [output[index] for index in range(max(written.value, 0))]
        return status, values, error.value.decode("utf-8", errors="replace")

    def estimate_ordered_topn_workspace(
        self, state, keys, active_group_count, limit, offset=0
    ):
        key_array = (
            (GroupedOrderKeySpec * len(keys))(*keys) if keys else None
        )
        required = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_estimate_ordered_topn_workspace(
            state,
            key_array,
            len(keys),
            active_group_count,
            limit,
            offset,
            ctypes.byref(required),
            error,
            len(error),
        )
        return (
            status,
            required.value,
            error.value.decode("utf-8", errors="replace"),
        )

    def select_ordered_topn(
        self,
        state,
        keys,
        active_group_count,
        limit,
        offset=0,
        workspace_budget=None,
        capacity=None,
    ):
        status, required, error = self.estimate_ordered_topn_workspace(
            state, keys, active_group_count, limit, offset
        )
        if status != 0:
            return status, [], required, error
        if workspace_budget is None:
            workspace_budget = required
        if capacity is None:
            capacity = min(limit, active_group_count - offset)
        key_array = (GroupedOrderKeySpec * len(keys))(*keys)
        output = (ctypes.c_int64 * capacity)() if capacity > 0 else None
        written = ctypes.c_int64(-1)
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_select_ordered_topn_group_ids(
            state,
            key_array,
            len(keys),
            active_group_count,
            limit,
            offset,
            workspace_budget,
            output,
            capacity,
            ctypes.byref(written),
            error_buffer,
            len(error_buffer),
        )
        values = (
            []
            if output is None
            else [output[index] for index in range(max(written.value, 0))]
        )
        return (
            status,
            values,
            required,
            error_buffer.value.decode("utf-8", errors="replace"),
        )

    def call_ordered_topn_raw(
        self,
        state,
        keys,
        active_group_count,
        limit,
        offset,
        workspace_budget,
        capacity,
    ):
        key_array = (
            (GroupedOrderKeySpec * len(keys))(*keys) if keys else None
        )
        output = (ctypes.c_int64 * capacity)() if capacity > 0 else None
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_select_ordered_topn_group_ids(
            state,
            key_array,
            len(keys),
            active_group_count,
            limit,
            offset,
            workspace_budget,
            output,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        values = (
            []
            if output is None
            else [output[index] for index in range(max(written.value, 0))]
        )
        return status, values, written.value, error.value.decode(
            "utf-8", errors="replace"
        )

    def finalize_selected(self, state, group_ids, spec_count):
        group_array = (
            (ctypes.c_int64 * len(group_ids))(*group_ids) if group_ids else None
        )
        result_count = spec_count * len(group_ids)
        results = (
            (GroupedAggregateResult * result_count)() if result_count > 0 else None
        )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_aggregate_state_finalize_selected(
            state,
            group_array,
            len(group_ids),
            results,
            result_count,
            error,
            len(error),
        )
        return (
            status,
            [] if results is None else list(results),
            error.value.decode("utf-8", errors="replace"),
        )

    def test_version_and_cpu_backend(self):
        self.assertEqual(self.library.tqex_grouped_aggregate_c_api_version(), 13)
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)

    def _run_min_max_gather(self, device_index):
        status, state, error = self.create_state(
            [GroupedAggregateSpec(4, 2, 0), GroupedAggregateSpec(5, 2, 0)],
            group_count=3,
            device_index=device_index,
        )
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        filter_states = []
        try:
            groups = (ctypes.c_int64 * 3)(0, 0, 1)
            values = (ctypes.c_int64 * 3)(10, 30, -5)
            status, error = self.update_state(state, 0, groups, values, 3)
            self.assertEqual(status, 0, error)

            status, batch, error = self.create_batch(5, device_index=device_index)
            self.assertEqual(status, 0, error)
            lookup = (ctypes.c_int64 * 5)(0, 1, 2, -1, 99)
            status, group_slot, error = self.add_batch_column(batch, lookup, 2)
            self.assertEqual(status, 0, error)
            status, min_slot, error = self.gather_grouped(
                state, 0, batch, group_slot
            )
            self.assertEqual(status, 0, error)
            status, max_slot, error = self.gather_grouped(
                state, 1, batch, group_slot
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((min_slot, max_slot), (1, 2))

            def selected_equal(slot, value):
                self.reset_batch_selection(batch)
                constant = ctypes.c_int64(value)
                clause = FilterClause(
                    1, 0, FILTER_COMPARE_EQ, 2,
                    ctypes.cast(ctypes.pointer(constant), ctypes.c_void_p),
                    None, 0, -1, -1,
                )
                status, filter_state, error = self.create_filter_state(
                    [clause], device_index=device_index
                )
                self.assertEqual(status, 0, error)
                filter_states.append(filter_state)
                status, error = self.evaluate_batch_selection(
                    filter_state, batch, [slot]
                )
                self.assertEqual(status, 0, error)
                return self.export_batch_selection(batch)

            def selected_null(slot):
                self.reset_batch_selection(batch)
                clause = FilterClause(2, 0, 0, 2, None, None, 0, -1, -1)
                status, filter_state, error = self.create_filter_state(
                    [clause], device_index=device_index
                )
                self.assertEqual(status, 0, error)
                filter_states.append(filter_state)
                status, error = self.evaluate_batch_selection(
                    filter_state, batch, [slot]
                )
                self.assertEqual(status, 0, error)
                return self.export_batch_selection(batch)

            return (
                selected_equal(min_slot, 10),
                selected_equal(max_slot, 30),
                selected_equal(min_slot, -5),
                selected_equal(max_slot, -5),
                selected_null(min_slot),
                selected_null(max_slot),
            )
        finally:
            for filter_state in filter_states:
                self.batch_library.tqex_filter_state_destroy(filter_state)
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_min_max_gather_values_and_absent_groups_cpu(self):
        self.assertEqual(
            self._run_min_max_gather(-1),
            ([0], [0], [1], [1], [2, 3, 4], [2, 3, 4]),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_min_max_gather_matches_cpu(self):
        self.assertEqual(
            self._run_min_max_gather(0),
            self._run_min_max_gather(-1),
        )

    def _run_all_unselected_min_gather(self, device_index):
        status, state, error = self.create_state(
            [GroupedAggregateSpec(4, 2, 0)],
            group_count=1,
            device_index=device_index,
        )
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        filter_state = ctypes.c_void_p()
        try:
            groups = (ctypes.c_int64 * 1)(0)
            values = (ctypes.c_int64 * 1)(42)
            status, error = self.update_state(state, 0, groups, values, 1)
            self.assertEqual(status, 0, error)

            status, batch, error = self.create_batch(
                3, device_index=device_index
            )
            self.assertEqual(status, 0, error)
            lookup = (ctypes.c_int64 * 3)(0, 99, -1)
            selection = (ctypes.c_uint8 * 3)(0, 0, 0)
            status, group_slot, error = self.add_batch_column(
                batch, lookup, 2
            )
            self.assertEqual(status, 0, error)
            status, selection_slot, error = self.add_batch_column(
                batch, selection, 5
            )
            self.assertEqual(status, 0, error)
            self.intersect_batch_bool(batch, selection_slot)
            self.assertEqual(self.export_batch_selection(batch), [])

            status, output_slot, error = self.gather_grouped(
                state, 0, batch, group_slot
            )
            self.assertEqual(status, 0, error)
            self.reset_batch_selection(batch)
            null_clause = FilterClause(
                2, 0, 0, 2, None, None, 0, -1, -1
            )
            status, filter_state, error = self.create_filter_state(
                [null_clause], device_index=device_index
            )
            self.assertEqual(status, 0, error)
            status, error = self.evaluate_batch_selection(
                filter_state, batch, [output_slot]
            )
            self.assertEqual(status, 0, error)
            return self.export_batch_selection(batch)
        finally:
            if filter_state:
                self.batch_library.tqex_filter_state_destroy(filter_state)
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_min_gather_all_unselected_rows_remain_null_cpu(self):
        self.assertEqual(self._run_all_unselected_min_gather(-1), [0, 1, 2])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_min_gather_all_unselected_matches_cpu(self):
        self.assertEqual(
            self._run_all_unselected_min_gather(0),
            self._run_all_unselected_min_gather(-1),
        )

    def test_resident_gather_guards_keep_empty_masks_on_device(self):
        source = SOURCE_FILE.read_text(encoding="utf-8")
        functions = (
            ("GatherInt64Aggregate", "GatherIntegerSumGreaterThan"),
            ("GatherIntegerSumGreaterThan", "MagnitudeBase16FromSignedLimbs32"),
            ("GatherProbeScaledGreaterThanSum", "FillResultsFromSpecSelection"),
        )
        for start, end in functions:
            with self.subTest(function=start):
                body = source[source.index(start) : source.index(end, source.index(start))]
                self.assertNotIn("!valid_group.any().item<bool>()", body)
                self.assertIn("group_ids.clamp", body)

    def test_max_gather_rejects_non_int64_state(self):
        status, state, error = self.create_state(
            [GroupedAggregateSpec(5, 1, 0)], group_count=1
        )
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(1)
            self.assertEqual(status, 0, error)
            group = (ctypes.c_int64 * 1)(0)
            status, group_slot, error = self.add_batch_column(batch, group, 2)
            self.assertEqual(status, 0, error)
            status, output_slot, error = self.gather_grouped(
                state, 0, batch, group_slot
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("INT64", error)
            self.assertEqual(
                self.batch_library.tqex_batch_column_count(batch), 1
            )
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def _run_probe_scaled_sum_compare(self, device_index):
        status, state, error = self.create_state(
            [GroupedAggregateSpec(3, 2, 0)],
            group_count=4,
            device_index=device_index,
        )
        self.assertEqual(status, 0, error)
        batches = []
        filter_states = []
        try:
            groups = (ctypes.c_int64 * 4)(0, 0, 1, 3)
            values = (ctypes.c_int64 * 4)(
                (1 << 63) - 1, (1 << 63) - 1, 100, -100
            )
            status, error = self.update_state(state, 0, groups, values, 4)
            self.assertEqual(status, 0, error)

            status, batch64, error = self.create_batch(8, device_index=device_index)
            self.assertEqual(status, 0, error)
            batches.append(batch64)
            lookup64 = (ctypes.c_int64 * 8)(0, 0, 1, 2, -1, 0, 3, 3)
            probes64 = (ctypes.c_int64 * 8)(
                92_233_720_368_547_758,
                92_233_720_368_547_759,
                1,
                1,
                1,
                1,
                0,
                -1,
            )
            probe_validity64 = (ctypes.c_uint8 * 8)(1, 1, 1, 1, 1, 0, 1, 1)
            status, group_slot64, error = self.add_batch_column(
                batch64, lookup64, 2
            )
            self.assertEqual(status, 0, error)
            status, probe_slot64, error = self.add_batch_column(
                batch64, probes64, 2, probe_validity64
            )
            self.assertEqual(status, 0, error)
            selection_before64 = self.export_batch_selection(batch64)
            status, output64, error = self.gather_probe_scaled_greater_than_sum(
                state, 0, 200, 1, batch64, group_slot64, probe_slot64
            )
            self.assertEqual(status, 0, error)
            selection_after64 = self.export_batch_selection(batch64)
            null_clause = FilterClause(2, 0, 0, 5, None, None, 0, -1, -1)
            status, null_filter64, error = self.create_filter_state(
                [null_clause], device_index=device_index
            )
            self.assertEqual(status, 0, error)
            filter_states.append(null_filter64)
            status, error = self.evaluate_batch_selection(
                null_filter64, batch64, [output64]
            )
            self.assertEqual(status, 0, error)
            null64 = self.export_batch_selection(batch64)
            self.reset_batch_selection(batch64)
            self.intersect_batch_bool(batch64, output64)
            selected64 = self.export_batch_selection(batch64)

            status, batch32, error = self.create_batch(4, device_index=device_index)
            self.assertEqual(status, 0, error)
            batches.append(batch32)
            lookup32 = (ctypes.c_int64 * 4)(1, 1, 2, 99)
            probes32 = (ctypes.c_int32 * 4)(1, 0, 1, 1)
            status, group_slot32, error = self.add_batch_column(
                batch32, lookup32, 2
            )
            self.assertEqual(status, 0, error)
            status, probe_slot32, error = self.add_batch_column(
                batch32, probes32, 1
            )
            self.assertEqual(status, 0, error)
            selection_before32 = self.export_batch_selection(batch32)
            status, output32, error = self.gather_probe_scaled_greater_than_sum(
                state, 0, 200, 1, batch32, group_slot32, probe_slot32
            )
            self.assertEqual(status, 0, error)
            selection_after32 = self.export_batch_selection(batch32)
            status, null_filter32, error = self.create_filter_state(
                [null_clause], device_index=device_index
            )
            self.assertEqual(status, 0, error)
            filter_states.append(null_filter32)
            status, error = self.evaluate_batch_selection(
                null_filter32, batch32, [output32]
            )
            self.assertEqual(status, 0, error)
            null32 = self.export_batch_selection(batch32)
            self.reset_batch_selection(batch32)
            self.intersect_batch_bool(batch32, output32)
            selected32 = self.export_batch_selection(batch32)
            return (
                selection_before64,
                selection_after64,
                null64,
                selected64,
                selection_before32,
                selection_after32,
                null32,
                selected32,
            )
        finally:
            for filter_state in filter_states:
                self.batch_library.tqex_filter_state_destroy(filter_state)
            for batch in batches:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_probe_scaled_sum_compare_exact_int128_cpu(self):
        self.assertEqual(
            self._run_probe_scaled_sum_compare(-1),
            (
                [0, 1, 2, 3, 4, 5, 6, 7],
                [0, 1, 2, 3, 4, 5, 6, 7],
                [3, 4, 5],
                [1, 2, 6],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
                [2, 3],
                [0],
            ),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_probe_scaled_sum_compare_matches_cpu(self):
        self.assertEqual(
            self._run_probe_scaled_sum_compare(0),
            self._run_probe_scaled_sum_compare(-1),
        )

    def test_probe_scaled_sum_compare_rejects_zero_multiplier(self):
        status, state, error = self.create_state(
            [GroupedAggregateSpec(3, 2, 0)], group_count=1
        )
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(1)
            self.assertEqual(status, 0, error)
            group = (ctypes.c_int64 * 1)(0)
            probe = (ctypes.c_int64 * 1)(1)
            status, group_slot, error = self.add_batch_column(batch, group, 2)
            self.assertEqual(status, 0, error)
            status, probe_slot, error = self.add_batch_column(batch, probe, 2)
            self.assertEqual(status, 0, error)
            status, output_slot, error = self.gather_probe_scaled_greater_than_sum(
                state, 0, 0, 1, batch, group_slot, probe_slot
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("positive", error)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def _run_sum_greater_than_gather(self, device_index):
        status, state, error = self.create_state(
            [GroupedAggregateSpec(3, 2, 0)],
            group_count=5,
            device_index=device_index,
        )
        self.assertEqual(status, 0, error)
        batches = []
        try:
            groups = (ctypes.c_int64 * 5)(0, 0, 1, 2, 3)
            values = (ctypes.c_int64 * 5)(
                (1 << 63) - 1, 2, 30_001, 30_000, -1
            )
            status, error = self.update_state(state, 0, groups, values, 5)
            self.assertEqual(status, 0, error)

            observed = []
            for constant in (30_000, 1 << 63):
                status, batch, error = self.create_batch(
                    8, device_index=device_index
                )
                self.assertEqual(status, 0, error)
                batches.append(batch)
                lookup_groups = (ctypes.c_int64 * 8)(0, 1, 2, 3, 4, -1, 99, 1)
                lookup_validity = (ctypes.c_uint8 * 8)(1, 1, 1, 1, 1, 1, 1, 0)
                status, group_slot, error = self.add_batch_column(
                    batch, lookup_groups, 2, validity=lookup_validity
                )
                self.assertEqual(status, 0, error)
                selection_values = (ctypes.c_uint8 * 8)(1, 1, 1, 1, 1, 1, 1, 0)
                status, selection_slot, error = self.add_batch_column(
                    batch, selection_values, 5
                )
                self.assertEqual(status, 0, error)
                self.intersect_batch_bool(batch, selection_slot)
                selection_before = self.export_batch_selection(batch)

                status, output_slot, error = self.gather_sum_greater_than(
                    state, 0, constant, batch, group_slot
                )
                self.assertEqual(status, 0, error)
                self.assertEqual(output_slot, 2)
                self.assertEqual(
                    self.batch_library.tqex_batch_column_count(batch), 3
                )
                selection_after = self.export_batch_selection(batch)
                self.assertEqual(selection_after, selection_before)

                null_filter = FilterClause(
                    2, 0, 0, 5, None, None, 0, -1, -1
                )
                status, filter_state, error = self.create_filter_state(
                    [null_filter], device_index=device_index
                )
                self.assertEqual(status, 0, error)
                try:
                    status, error = self.evaluate_batch_selection(
                        filter_state, batch, [output_slot]
                    )
                    self.assertEqual(status, 0, error)
                    null_rows = self.export_batch_selection(batch)
                finally:
                    self.batch_library.tqex_filter_state_destroy(filter_state)

                self.reset_batch_selection(batch)
                self.intersect_batch_bool(batch, selection_slot)
                self.intersect_batch_bool(batch, output_slot)
                observed.append(
                    (
                        constant,
                        selection_before,
                        null_rows,
                        self.export_batch_selection(batch),
                    )
                )
            return observed
        finally:
            for batch in batches:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_sum_greater_than_gather_exact_int128_nulls_and_selection_cpu(self):
        self.assertEqual(
            self._run_sum_greater_than_gather(-1),
            [
                (30_000, list(range(7)), [4, 5, 6], [0, 1]),
                (1 << 63, list(range(7)), [4, 5, 6], [0]),
            ],
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_sum_greater_than_gather_matches_cpu(self):
        self.assertEqual(
            self._run_sum_greater_than_gather(0),
            self._run_sum_greater_than_gather(-1),
        )

    def test_sum_greater_than_gather_rejects_non_sum_aggregate(self):
        status, state, error = self.create_state(
            [GroupedAggregateSpec(1, 2, -1)], group_count=1
        )
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(1)
            self.assertEqual(status, 0, error)
            group = (ctypes.c_int64 * 1)(0)
            status, group_slot, error = self.add_batch_column(batch, group, 2)
            self.assertEqual(status, 0, error)
            status, output_slot, error = self.gather_sum_greater_than(
                state, 0, 0, batch, group_slot
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output_slot, -1)
            self.assertIn("integer SUM", error)
            self.assertEqual(
                self.batch_library.tqex_batch_column_count(batch), 1
            )
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_legacy_create_remains_fully_allocated_and_active(self):
        specs = [GroupedAggregateSpec(1, 2, -1)]
        status, state, error = self.create_state(specs, group_count=17)
        self.assertEqual(status, 0, error)
        try:
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_active_group_count(state),
                17,
            )
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_allocated_group_capacity(state),
                17,
            )
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_max_group_count(state),
                17,
            )
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_bounded_state_reserve_and_updates_grow_geometrically_within_max(self):
        specs = [GroupedAggregateSpec(1, 2, -1)]
        status, state, error = self.create_bounded_state(
            specs, initial_capacity=0, max_groups=32
        )
        self.assertEqual(status, 0, error)
        try:
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_active_group_count(state), 0
            )
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_allocated_group_capacity(state), 0
            )
            status, error = self.reserve_state(state, 3)
            self.assertEqual(status, 0, error)
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_active_group_count(state), 3
            )
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_allocated_group_capacity(state), 4
            )

            groups = (ctypes.c_int64 * 2)(3, 15)
            status, error = self.update_state(state, -1, groups, None, 2)
            self.assertEqual(status, 0, error)
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_active_group_count(state), 16
            )
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_allocated_group_capacity(state), 16
            )
            group31 = (ctypes.c_int64 * 1)(31)
            status, error = self.update_state(state, -1, group31, None, 1)
            self.assertEqual(status, 0, error)
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_active_group_count(state), 32
            )
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_allocated_group_capacity(state), 32
            )

            group32 = (ctypes.c_int64 * 1)(32)
            status, error = self.update_state(state, -1, group32, None, 1)
            self.assertNotEqual(status, 0)
            self.assertIn("maximum", error)
            status, error = self.reserve_state(state, 33)
            self.assertNotEqual(status, 0)
            self.assertIn("maximum", error)
            status, error = self.reserve_state(state, 31)
            self.assertNotEqual(status, 0)
            self.assertIn("cannot shrink", error)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

        status, invalid_state, error = self.create_bounded_state(
            specs, initial_capacity=33, max_groups=32
        )
        self.assertNotEqual(status, 0)
        self.assertFalse(invalid_state.value)
        self.assertIn("maximum", error)

    def test_bounded_state_max_one_million_allocates_only_active_geometric_prefix(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(6, 2, 0),
        ]
        status, state, error = self.create_bounded_state(
            specs, initial_capacity=0, max_groups=1_000_000
        )
        self.assertEqual(status, 0, error)
        try:
            status, error = self.reserve_state(state, 10_000)
            self.assertEqual(status, 0, error)
            capacity = self.library.tqex_grouped_aggregate_state_allocated_group_capacity(
                state
            )
            self.assertGreaterEqual(capacity, 10_000)
            self.assertLessEqual(capacity, 16_384)
            self.assertLess(capacity, 1_000_000)
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_active_group_count(state),
                10_000,
            )
            group = (ctypes.c_int64 * 1)(9_999)
            value = (ctypes.c_int64 * 1)(17)
            status, error = self.update_state(state, -1, group, None, 1)
            self.assertEqual(status, 0, error)
            status, error = self.update_state(state, 0, group, value, 1)
            self.assertEqual(status, 0, error)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

        source = SOURCE_FILE.read_text(encoding="utf-8")
        bounded_create = source[
            source.index("tqex_grouped_aggregate_state_create_bounded") :
            source.index("tqex_grouped_aggregate_state_reserve")
        ]
        self.assertIn("initial_group_capacity", bounded_create)
        self.assertNotIn("MakeSpecState(specs[index], max_group_count", source)
        self.assertIn("GrowSpecState", source)
        filtered_export = source[
            source.index(
                "tqex_grouped_aggregate_state_select_filtered_topn_group_ids"
            ) :
            source.index(
                "tqex_grouped_aggregate_state_estimate_ordered_topn_workspace"
            )
        ]
        self.assertEqual(filtered_export.count(".to(at::kCPU)"), 1)
        self.assertIn("selected.to(at::kCPU)", filtered_export)

    def test_bounded_growth_preserves_all_aggregate_state_kinds(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(2, 2, 0),
            GroupedAggregateSpec(3, 2, 0),
            GroupedAggregateSpec(4, 2, 0),
            GroupedAggregateSpec(5, 2, 0),
            GroupedAggregateSpec(6, 2, 0),
            GroupedAggregateSpec(7, 2, 0),
        ]
        status, state, error = self.create_bounded_state(
            specs, initial_capacity=1, max_groups=16
        )
        self.assertEqual(status, 0, error)
        try:
            first_groups = (ctypes.c_int64 * 2)(0, 0)
            first_values = (ctypes.c_int64 * 2)(10, 10)
            self.assertEqual(
                self.update_state(state, -1, first_groups, None, 2)[0], 0
            )
            self.assertEqual(
                self.update_state(state, 0, first_groups, first_values, 2)[0], 0
            )
            status, error = self.reserve_state(state, 8)
            self.assertEqual(status, 0, error)
            second_groups = (ctypes.c_int64 * 2)(7, 7)
            second_values = (ctypes.c_int64 * 2)(20, 21)
            self.assertEqual(
                self.update_state(state, -1, second_groups, None, 2)[0], 0
            )
            self.assertEqual(
                self.update_state(state, 0, second_groups, second_values, 2)[0], 0
            )
            status, results, error = self.finalize_selected(
                state, [0, 7], len(specs)
            )
            self.assertEqual(status, 0, error)
            by_key = {
                (item.spec_index, item.group_index): item for item in results
            }
            self.assertEqual(by_key[(0, 0)].int64_value, 2)
            self.assertEqual(by_key[(0, 7)].int64_value, 2)
            self.assertEqual(by_key[(1, 0)].int64_value, 2)
            self.assertEqual(decode_int128(by_key[(2, 0)]), 20)
            self.assertEqual(decode_int128(by_key[(2, 7)]), 41)
            self.assertEqual(by_key[(3, 0)].int64_value, 10)
            self.assertEqual(by_key[(3, 7)].int64_value, 20)
            self.assertEqual(by_key[(4, 7)].int64_value, 21)
            self.assertAlmostEqual(by_key[(5, 0)].double_value, 10.0)
            self.assertAlmostEqual(by_key[(5, 7)].double_value, 20.5)
            self.assertEqual(by_key[(6, 0)].int64_value, 1)
            self.assertEqual(by_key[(6, 7)].int64_value, 2)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_distinct_count_cache_is_invalidated_after_reserve_growth(self):
        specs = [GroupedAggregateSpec(7, 2, 0)]
        status, state, error = self.create_bounded_state(
            specs, initial_capacity=2, max_groups=16
        )
        self.assertEqual(status, 0, error)
        try:
            first_groups = (ctypes.c_int64 * 2)(0, 0)
            first_values = (ctypes.c_int64 * 2)(1, 2)
            self.assertEqual(
                self.update_state(state, 0, first_groups, first_values, 2)[0], 0
            )
            status, selected, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, 1, 1, 0)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [0])

            status, error = self.reserve_state(state, 8)
            self.assertEqual(status, 0, error)
            second_groups = (ctypes.c_int64 * 3)(7, 7, 7)
            second_values = (ctypes.c_int64 * 3)(3, 4, 4)
            self.assertEqual(
                self.update_state(state, 0, second_groups, second_values, 3)[0], 0
            )
            status, selected, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, 8, 2, 0)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [0, 7])
            status, finalized, error = self.finalize_selected(state, selected, 1)
            self.assertEqual(status, 0, error)
            self.assertEqual(
                [item.int64_value for item in finalized], [2, 2]
            )
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_filtered_topn_having_count_boundary_100000_100001(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(6, 2, 0),
        ]
        status, state, error = self.create_bounded_state(
            specs, initial_capacity=0, max_groups=4
        )
        self.assertEqual(status, 0, error)
        try:
            counts = (100_000, 100_001)
            groups_list = [0] * counts[0] + [1] * counts[1]
            values_list = [10] * counts[0] + [20] * counts[1]
            groups = (ctypes.c_int64 * len(groups_list))(*groups_list)
            values = (ctypes.c_int64 * len(values_list))(*values_list)
            status, error = self.update_state(
                state, -1, groups, None, len(groups_list)
            )
            self.assertEqual(status, 0, error)
            status, error = self.update_state(
                state, 0, groups, values, len(groups_list)
            )
            self.assertEqual(status, 0, error)

            spec = GroupedFilteredTopNSpec(0, 1, 1, 0, 100_000, 2, 10, 0)
            status, selected, error = self.select_filtered_topn(state, spec)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [1])
            status, finalized, error = self.finalize_selected(
                state, selected, len(specs)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                [item.group_index for item in finalized], [1, 1]
            )

            spec.having_count_greater_than = 99_999
            spec.descending = 0
            status, selected, error = self.select_filtered_topn(state, spec)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [0, 1])
            spec.having_count_greater_than = 100_001
            status, selected, error = self.select_filtered_topn(state, spec)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [])
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_filtered_topn_avg_order_ties_nulls_offset_and_capacity(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(6, 2, 0),
        ]
        status, state, error = self.create_bounded_state(
            specs, initial_capacity=1, max_groups=8
        )
        self.assertEqual(status, 0, error)
        try:
            groups_list = [0, 0, 0, 1, 1, 2, 2, 3, 4, 5]
            values_list = [10, 20, 30, 15, 15, 10, 20, 999, 5, 20]
            validity_list = [1, 1, 1, 1, 1, 1, 1, 0, 1, 1]
            groups = (ctypes.c_int64 * len(groups_list))(*groups_list)
            values = (ctypes.c_int64 * len(values_list))(*values_list)
            validity = (ctypes.c_uint8 * len(validity_list))(*validity_list)
            status, error = self.update_state(
                state, -1, groups, None, len(groups_list)
            )
            self.assertEqual(status, 0, error)
            status, error = self.update_state(
                state, 0, groups, values, len(groups_list), validity
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                self.library.tqex_grouped_aggregate_state_active_group_count(state), 6
            )

            ascending = GroupedFilteredTopNSpec(0, 1, 0, 0, 0, 6, 6, 0)
            status, selected, error = self.select_filtered_topn(state, ascending)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [4, 1, 2, 0, 5, 3])
            descending_null_first = GroupedFilteredTopNSpec(
                0, 1, 1, 1, 0, 6, 6, 0
            )
            status, selected, error = self.select_filtered_topn(
                state, descending_null_first
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [3, 0, 5, 1, 2, 4])
            ascending.limit = 3
            ascending.offset = 2
            status, selected, error = self.select_filtered_topn(state, ascending)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [2, 0, 5])
            status, _, error = self.select_filtered_topn(
                state, ascending, capacity=2
            )
            self.assertNotEqual(status, 0)
            self.assertIn("capacity", error)

            ascending.having_count_greater_than = 3
            ascending.limit = 10
            ascending.offset = 0
            status, selected, error = self.select_filtered_topn(state, ascending)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [])
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_filtered_topn_avg_order_guards_negative_and_inexact_sums(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(6, 2, 0),
        ]

        status, negative_state, error = self.create_bounded_state(
            specs, initial_capacity=0, max_groups=2
        )
        self.assertEqual(status, 0, error)
        try:
            groups = (ctypes.c_int64 * 1)(0)
            values = (ctypes.c_int64 * 1)(-1)
            self.assertEqual(
                self.update_state(negative_state, -1, groups, None, 1)[0], 0
            )
            self.assertEqual(
                self.update_state(negative_state, 0, groups, values, 1)[0], 0
            )
            spec = GroupedFilteredTopNSpec(0, 1, 0, 0, 0, 1, 1, 0)
            status, _, error = self.select_filtered_topn(negative_state, spec)
            self.assertNotEqual(status, 0)
            self.assertIn("nonnegative", error)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(negative_state)

        status, exact_state, error = self.create_bounded_state(
            specs, initial_capacity=0, max_groups=2
        )
        self.assertEqual(status, 0, error)
        try:
            groups = (ctypes.c_int64 * 1)(0)
            exact_value = (ctypes.c_int64 * 1)(1 << 53)
            self.assertEqual(
                self.update_state(exact_state, -1, groups, None, 1)[0], 0
            )
            self.assertEqual(
                self.update_state(exact_state, 0, groups, exact_value, 1)[0], 0
            )
            spec = GroupedFilteredTopNSpec(0, 1, 0, 0, 0, 1, 1, 0)
            status, selected, error = self.select_filtered_topn(exact_state, spec)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [0])
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(exact_state)

        status, overflow_state, error = self.create_bounded_state(
            specs, initial_capacity=0, max_groups=2
        )
        self.assertEqual(status, 0, error)
        try:
            groups = (ctypes.c_int64 * 1)(0)
            inexact_value = (ctypes.c_int64 * 1)((1 << 53) + 1)
            self.assertEqual(
                self.update_state(overflow_state, -1, groups, None, 1)[0], 0
            )
            self.assertEqual(
                self.update_state(overflow_state, 0, groups, inexact_value, 1)[0], 0
            )
            spec = GroupedFilteredTopNSpec(0, 1, 0, 0, 0, 1, 1, 0)
            status, _, error = self.select_filtered_topn(overflow_state, spec)
            self.assertNotEqual(status, 0)
            self.assertIn("2^53", error)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(overflow_state)

    def test_filtered_topn_validates_shape_active_range_and_window(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(6, 2, 0),
        ]
        status, state, error = self.create_bounded_state(
            specs, initial_capacity=0, max_groups=4
        )
        self.assertEqual(status, 0, error)
        try:
            group = (ctypes.c_int64 * 1)(0)
            value = (ctypes.c_int64 * 1)(1)
            self.assertEqual(self.update_state(state, -1, group, None, 1)[0], 0)
            self.assertEqual(self.update_state(state, 0, group, value, 1)[0], 0)
            valid = GroupedFilteredTopNSpec(0, 1, 0, 0, 0, 1, 1, 0)
            malformed = (
                (GroupedFilteredTopNSpec(9, 1, 0, 0, 0, 1, 1, 0), "index"),
                (GroupedFilteredTopNSpec(1, 1, 0, 0, 0, 1, 1, 0), "COUNT_STAR"),
                (GroupedFilteredTopNSpec(0, 0, 0, 0, 0, 1, 1, 0), "AVG"),
                (GroupedFilteredTopNSpec(0, 1, 2, 0, 0, 1, 1, 0), "boolean"),
                (GroupedFilteredTopNSpec(0, 1, 0, 0, 0, 2, 1, 0), "active_group_count"),
                (GroupedFilteredTopNSpec(0, 1, 0, 0, 0, 1, -1, 0), "non-negative"),
                (
                    GroupedFilteredTopNSpec(
                        0, 1, 0, 0, 0, 1, (1 << 63) - 1, 1
                    ),
                    "limit plus offset",
                ),
            )
            for spec, fragment in malformed:
                with self.subTest(fragment=fragment):
                    status, _, error = self.select_filtered_topn(
                        state,
                        spec,
                        capacity=1 if fragment == "limit plus offset" else None,
                    )
                    self.assertNotEqual(status, 0)
                    self.assertIn(fragment, error)
            valid.offset = 100
            status, selected, error = self.select_filtered_topn(state, valid)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [])
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_resident_batch_selection_and_validity(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(2, 2, 0),
            GroupedAggregateSpec(3, 2, 0),
            GroupedAggregateSpec(6, 2, 0),
        ]
        status, state, error = self.create_state(specs, group_count=2)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        filter_state = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(5)
            self.assertEqual(status, 0, error)
            group_values = (ctypes.c_int64 * 5)(0, 0, 1, 1, 1)
            data_values = (ctypes.c_int64 * 5)(10, 20, 30, 40, 50)
            data_validity = (ctypes.c_uint8 * 5)(1, 1, 1, 1, 0)
            status, group_slot, error = self.add_batch_column(batch, group_values, 2)
            self.assertEqual(status, 0, error)
            status, data_slot, error = self.add_batch_column(batch, data_values, 2, validity=data_validity)
            self.assertEqual(status, 0, error)

            group_filter = ctypes.c_int64(1)
            clauses = [
                FilterClause(
                    1,
                    0,
                    FILTER_COMPARE_EQ,
                    2,
                    ctypes.cast(ctypes.pointer(group_filter), ctypes.c_void_p),
                    None,
                    0,
                    -1,
                    -1,
                )
            ]
            status, filter_state, error = self.create_filter_state(clauses)
            self.assertEqual(status, 0, error)
            status, error = self.evaluate_batch_selection(filter_state, batch, [group_slot])
            self.assertEqual(status, 0, error)

            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, -1, batch, group_slot, -1, err, len(err)
            )
            self.assertEqual(status, 0)
            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 0, batch, group_slot, data_slot, err, len(err)
            )
            self.assertEqual(status, 0)

            status, results, error = self.finalize_state(state, len(specs) * 2)
            self.assertEqual(status, 0, error)
            by_key = {(result.spec_index, result.group_index): result for result in results}
            self.assertEqual(by_key[(0, 0)].int64_value, 0)
            self.assertEqual(by_key[(0, 1)].int64_value, 3)
            self.assertEqual(by_key[(1, 0)].int64_value, 0)
            self.assertEqual(by_key[(1, 1)].int64_value, 2)
            self.assertEqual(decode_int128(by_key[(2, 1)]), 70)
            self.assertAlmostEqual(by_key[(3, 1)].double_value, 35.0)
        finally:
            if filter_state:
                self.batch_library.tqex_filter_state_destroy(filter_state)
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def _run_count_star_distinct_mask_separation(self, device_index):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(7, 2, 0),
            GroupedAggregateSpec(2, 2, 1),
            GroupedAggregateSpec(3, 2, 1),
            GroupedAggregateSpec(6, 2, 1),
        ]
        status, state, error = self.create_state(specs, 4, device_index)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(9, device_index)
            self.assertEqual(status, 0, error)
            groups = (ctypes.c_int64 * 9)(0, 0, 0, 0, 1, 1, 2, 2, 0)
            group_validity = (ctypes.c_uint8 * 9)(1, 1, 1, 1, 1, 1, 0, 1, 1)
            values = (ctypes.c_int64 * 9)(5, 5, 7, 9, 11, 12, 13, 17, 19)
            validity = (ctypes.c_uint8 * 9)(1, 1, 0, 1, 0, 0, 1, 1, 1)
            selection = (ctypes.c_uint8 * 9)(1, 1, 1, 0, 1, 1, 1, 1, 0)
            status, group_slot, error = self.add_batch_column(batch, groups, 2, group_validity)
            self.assertEqual(status, 0, error)
            status, data_slot, error = self.add_batch_column(batch, values, 2, validity)
            self.assertEqual(status, 0, error)
            status, selection_slot, error = self.add_batch_column(batch, selection, 5)
            self.assertEqual(status, 0, error)
            self.intersect_batch_bool(batch, selection_slot)
            for _ in range(2):
                for input_index, slot in [(-1, -1), (0, data_slot), (1, data_slot)]:
                    error = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_grouped_aggregate_state_update_batch(
                        state, input_index, batch, group_slot, slot, error, len(error)
                    )
                    self.assertEqual(status, 0, error.value.decode())
            status, results, error = self.finalize_state(state, len(specs) * 4)
            self.assertEqual(status, 0, error)
            by_key = {(item.spec_index, item.group_index): item for item in results}
            for group, star, distinct, count, total in [
                (0, 6, 1, 4, 20), (1, 4, 0, 0, 0),
                (2, 2, 1, 2, 34), (3, 0, 0, 0, 0),
            ]:
                self.assertEqual(by_key[(0, group)].int64_value, star)
                self.assertEqual(by_key[(1, group)].int64_value, star)
                self.assertEqual(by_key[(2, group)].int64_value, distinct)
                self.assertEqual(by_key[(3, group)].int64_value, count)
                self.assertEqual(by_key[(4, group)].is_null, int(count == 0))
                self.assertEqual(by_key[(5, group)].is_null, int(count == 0))
                if count:
                    self.assertEqual(decode_int128(by_key[(4, group)]), total)
                    self.assertEqual(by_key[(5, group)].double_value, total / count)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_count_star_distinct_mask_separation_cpu(self):
        self._run_count_star_distinct_mask_separation(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_count_star_distinct_mask_separation(self):
        self._run_count_star_distinct_mask_separation(0)

    def _run_update_many_batch_parity(self, device_index):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(2, 2, 0),
            GroupedAggregateSpec(3, 2, 0),
            GroupedAggregateSpec(6, 2, 0),
            GroupedAggregateSpec(2, 1, 1),
            GroupedAggregateSpec(3, 1, 1),
            GroupedAggregateSpec(6, 1, 1),
            GroupedAggregateSpec(2, 4, 2),
            GroupedAggregateSpec(3, 4, 2),
            GroupedAggregateSpec(6, 4, 2),
        ]
        group_count = 263
        status, repeated_state, error = self.create_state(
            specs, group_count=group_count, device_index=device_index
        )
        self.assertEqual(status, 0, error)
        status, many_state, error = self.create_state(
            specs, group_count=group_count, device_index=device_index
        )
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(10, device_index=device_index)
            self.assertEqual(status, 0, error)
            groups = (ctypes.c_int64 * 10)(0, 0, 1, 1, 2, 2, 3, 3, 0, 1)
            group_validity = (ctypes.c_uint8 * 10)(1, 1, 1, 1, 1, 1, 1, 0, 1, 1)
            values64 = (ctypes.c_int64 * 10)(
                (1 << 63) - 1,
                1,
                -(1 << 63),
                -1,
                -5,
                10,
                100,
                200,
                -((1 << 63) - 1),
                (1 << 63) - 1,
            )
            validity64 = (ctypes.c_uint8 * 10)(1, 0, 1, 1, 1, 1, 1, 1, 1, 1)
            values32 = (ctypes.c_int32 * 10)(
                (1 << 31) - 1,
                1,
                -(1 << 31),
                -1,
                5,
                -5,
                7,
                8,
                -((1 << 31) - 1),
                (1 << 31) - 1,
            )
            validity32 = (ctypes.c_uint8 * 10)(1, 1, 1, 0, 1, 1, 1, 1, 1, 1)
            values64f = (ctypes.c_double * 10)(1.5, 2.5, 3.0, 4.0, -1.0, 2.0, 8.0, 9.0, 0.5, 5.0)
            validity64f = (ctypes.c_uint8 * 10)(1, 1, 1, 1, 0, 1, 1, 1, 1, 1)
            selection = (ctypes.c_uint8 * 10)(1, 1, 1, 1, 1, 1, 0, 1, 1, 1)

            status, group_slot, error = self.add_batch_column(
                batch, groups, 2, validity=group_validity
            )
            self.assertEqual(status, 0, error)
            status, int64_slot, error = self.add_batch_column(
                batch, values64, 2, validity=validity64
            )
            self.assertEqual(status, 0, error)
            status, int32_slot, error = self.add_batch_column(
                batch, values32, 1, validity=validity32
            )
            self.assertEqual(status, 0, error)
            status, float64_slot, error = self.add_batch_column(
                batch, values64f, 4, validity=validity64f
            )
            self.assertEqual(status, 0, error)
            status, selection_slot, error = self.add_batch_column(batch, selection, 5)
            self.assertEqual(status, 0, error)
            self.intersect_batch_bool(batch, selection_slot)

            inputs = [
                GroupedAggregateBatchInput(-1, -1),
                GroupedAggregateBatchInput(0, int64_slot),
                GroupedAggregateBatchInput(1, int32_slot),
                GroupedAggregateBatchInput(2, float64_slot),
            ]
            for update in range(3):
                # The last pass uses single-input updates after the fused
                # path has shared output storage between SUM and AVG.
                states = (repeated_state, many_state) if update == 2 else (repeated_state,)
                for state in states:
                    for item in inputs:
                        err = ctypes.create_string_buffer(ERROR_CAPACITY)
                        status = self.library.tqex_grouped_aggregate_state_update_batch(
                            state,
                            item.input_index,
                            batch,
                            group_slot,
                            item.data_slot,
                            err,
                            len(err),
                        )
                        self.assertEqual(
                            status, 0, err.value.decode("utf-8", errors="replace")
                        )
                if update != 2:
                    status, error = self.update_many_batch(
                        many_state, batch, group_slot, inputs
                    )
                    self.assertEqual(status, 0, error)

            status, repeated, error = self.finalize_state(
                repeated_state, len(specs) * group_count
            )
            self.assertEqual(status, 0, error)
            status, many, error = self.finalize_state(many_state, len(specs) * group_count)
            self.assertEqual(status, 0, error)

            def packed(results):
                return [
                    (
                        item.spec_index,
                        item.group_index,
                        item.is_null,
                        item.value_kind,
                        item.int64_value,
                        item.double_value,
                        item.int128_lower,
                        item.int128_upper,
                    )
                    for item in results
                ]

            self.assertEqual(packed(many), packed(repeated))
            by_key = {(item.spec_index, item.group_index): item for item in many}
            self.assertEqual(decode_int128(by_key[(2, 0)]), 0)
            self.assertEqual(decode_int128(by_key[(2, 1)]), -6)
            self.assertEqual(decode_int128(by_key[(2, 2)]), 15)
            self.assertEqual(decode_int128(by_key[(5, 0)]), 3)
            self.assertEqual(decode_int128(by_key[(5, 1)]), -3)
            self.assertEqual(decode_int128(by_key[(5, 2)]), 0)
            self.assertEqual(by_key[(0, 3)].int64_value, 0)
            return packed(many)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(many_state)
            self.library.tqex_grouped_aggregate_state_destroy(repeated_state)

    def test_update_many_batch_matches_repeated_exact_int128_nulls_cpu(self):
        self._run_update_many_batch_parity(-1)

    def _run_int32_chunked_sum_avg(self, device_index):
        # Cross the native 2^20-row chunk boundary, then update the same state
        # twice. Both lanes cover INT32 extrema, cancellation and NULL-only
        # groups; masked extrema must not enter either counts or sums.
        row_count = (1 << 20) + 17
        group_pattern = [0, 1, 2, 2, 3, 0, 1, 2]
        group_valid_pattern = [1, 1, 1, 1, 1, 1, 0, 1]
        valid_pattern = [1, 1, 1, 1, 0, 0, 1, 1]
        value_patterns = [
            [(1 << 31) - 1, -(1 << 31), -(1 << 31),
             (1 << 31) - 1, -(1 << 31), (1 << 31) - 1, -(1 << 31), 7],
            [-(1 << 31), (1 << 31) - 1, (1 << 31) - 1,
             -(1 << 31), (1 << 31) - 1, -(1 << 31), (1 << 31) - 1, -11],
        ]

        def repeat(pattern, ctype):
            copies, remainder = divmod(row_count, len(pattern))
            return (ctype * row_count)(*(pattern * copies + pattern[:remainder]))

        specs = [
            GroupedAggregateSpec(kind, 1, lane)
            for lane in range(2) for kind in (2, 3, 6)
        ]
        states = []
        batch = ctypes.c_void_p()
        try:
            for _ in range(2):
                status, state, error = self.create_state(
                    specs, group_count=4, device_index=device_index
                )
                self.assertEqual(status, 0, error)
                states.append(state)
            status, batch, error = self.create_batch(row_count, device_index)
            self.assertEqual(status, 0, error)
            groups = repeat(group_pattern, ctypes.c_int64)
            group_validity = repeat(group_valid_pattern, ctypes.c_uint8)
            status, group_slot, error = self.add_batch_column(
                batch, groups, 2, group_validity
            )
            self.assertEqual(status, 0, error)
            validity = repeat(valid_pattern, ctypes.c_uint8)
            # Retain host buffers for the lifetime of the CPU batch.
            values = [repeat(pattern, ctypes.c_int32) for pattern in value_patterns]
            inputs = []
            for lane, buffer in enumerate(values):
                status, slot, error = self.add_batch_column(batch, buffer, 1, validity)
                self.assertEqual(status, 0, error)
                inputs.append(GroupedAggregateBatchInput(lane, slot))
            for _ in range(2):
                for item in inputs:
                    error = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_grouped_aggregate_state_update_batch(
                        states[0], item.input_index, batch, group_slot,
                        item.data_slot, error, len(error),
                    )
                    self.assertEqual(status, 0, error.value.decode())
                status, error = self.update_many_batch(states[1], batch, group_slot, inputs)
                self.assertEqual(status, 0, error)

            for state in states:
                status, results, error = self.finalize_state(state, len(specs) * 4)
                self.assertEqual(status, 0, error)
                by_key = {(item.spec_index, item.group_index): item for item in results}
                for lane, pattern in enumerate(value_patterns):
                    for group in range(4):
                        count = total = 0
                        for i, value in enumerate(pattern):
                            if (group_pattern[i] == group and
                                    group_valid_pattern[i] and valid_pattern[i]):
                                occurrences = 2 * ((row_count + 7 - i) // 8)
                                count += occurrences
                                total += occurrences * value
                        self.assertEqual(by_key[(lane * 3, group)].int64_value, count)
                        sum_result = by_key[(lane * 3 + 1, group)]
                        avg_result = by_key[(lane * 3 + 2, group)]
                        self.assertEqual(sum_result.is_null, int(count == 0))
                        self.assertEqual(avg_result.is_null, int(count == 0))
                        if count:
                            self.assertEqual(decode_int128(sum_result), total)
                            self.assertEqual(avg_result.double_value, total / count)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            for state in states:
                self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_int32_chunked_sum_avg_exact_cpu(self):
        self._run_int32_chunked_sum_avg(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_int32_chunked_sum_avg_exact(self):
        self._run_int32_chunked_sum_avg(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_update_many_batch_matches_repeated_and_cpu(self):
        self.assertEqual(
            self._run_update_many_batch_parity(0),
            self._run_update_many_batch_parity(-1),
        )

    def test_update_many_batch_validates_every_input_before_mutation(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(3, 2, 0),
        ]
        status, state, error = self.create_state(specs, group_count=2)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(2)
            self.assertEqual(status, 0, error)
            groups = (ctypes.c_int64 * 2)(0, 1)
            values = (ctypes.c_int64 * 2)(10, 20)
            status, group_slot, error = self.add_batch_column(batch, groups, 2)
            self.assertEqual(status, 0, error)
            status, data_slot, error = self.add_batch_column(batch, values, 2)
            self.assertEqual(status, 0, error)

            status, error = self.update_many_batch(
                state,
                batch,
                group_slot,
                [
                    GroupedAggregateBatchInput(-1, -1),
                    GroupedAggregateBatchInput(0, data_slot + 99),
                ],
            )
            self.assertNotEqual(status, 0)
            self.assertIn("data slot", error)
            status, results, error = self.finalize_state(state, len(specs) * 2)
            self.assertEqual(status, 0, error)
            by_key = {(item.spec_index, item.group_index): item for item in results}
            self.assertEqual(by_key[(0, 0)].int64_value, 0)
            self.assertEqual(by_key[(0, 1)].int64_value, 0)
            self.assertEqual(by_key[(1, 0)].is_null, 1)
            self.assertEqual(by_key[(1, 1)].is_null, 1)

            status, error = self.update_many_batch(
                state,
                batch,
                group_slot,
                [
                    GroupedAggregateBatchInput(0, data_slot),
                    GroupedAggregateBatchInput(0, data_slot),
                ],
            )
            self.assertNotEqual(status, 0)
            self.assertIn("duplicate input_index", error)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_update_many_batch_rejects_non_additive_aggregate_kinds(self):
        specs = [
            GroupedAggregateSpec(3, 2, 0),
            GroupedAggregateSpec(4, 2, 0),
        ]
        status, state, error = self.create_state(specs, group_count=1)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(1)
            self.assertEqual(status, 0, error)
            groups = (ctypes.c_int64 * 1)(0)
            values = (ctypes.c_int64 * 1)(10)
            status, group_slot, error = self.add_batch_column(batch, groups, 2)
            self.assertEqual(status, 0, error)
            status, data_slot, error = self.add_batch_column(batch, values, 2)
            self.assertEqual(status, 0, error)
            status, error = self.update_many_batch(
                state,
                batch,
                group_slot,
                [GroupedAggregateBatchInput(0, data_slot)],
            )
            self.assertNotEqual(status, 0)
            self.assertIn("COUNT/SUM/AVG", error)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_streaming_multiple_specs_and_empty_groups(self):
        specs = [
            GroupedAggregateSpec(1, 1, -1),  # COUNT_STAR
            GroupedAggregateSpec(2, 1, 0),   # COUNT_VALUE int32
            GroupedAggregateSpec(3, 1, 0),   # SUM int32 -> int128
            GroupedAggregateSpec(4, 1, 0),   # MIN int32
            GroupedAggregateSpec(5, 1, 0),   # MAX int32
            GroupedAggregateSpec(6, 1, 0),   # AVG int32
            GroupedAggregateSpec(3, 2, 1),   # SUM int64 -> int128
            GroupedAggregateSpec(6, 4, 2),   # AVG float64
        ]
        status, state, error = self.create_state(specs, group_count=4)
        self.assertEqual(status, 0, error)
        try:
            group_ids = (ctypes.c_int64 * 6)(0, 2, 0, 2, 0, 2)
            status, error = self.update_state(state, -1, group_ids, None, 6)
            self.assertEqual(status, 0, error)
            int_values = (ctypes.c_int32 * 6)(1, 2, 3, 4, -5, 6)
            int_validity = (ctypes.c_uint8 * 6)(1, 0, 1, 1, 1, 1)
            status, error = self.update_state(state, 0, group_ids, int_values, 6, int_validity)
            self.assertEqual(status, 0, error)

            int64_values = (ctypes.c_int64 * 4)(2**40, -(2**39), 7, 13)
            int64_validity = (ctypes.c_uint8 * 4)(1, 0, 1, 1)
            status, error = self.update_state(state, 1, group_ids, int64_values, 4, int64_validity)
            self.assertEqual(status, 0, error)

            float_values = (ctypes.c_double * 3)(1.5, 2.5, 4.5)
            float_groups = (ctypes.c_int64 * 3)(0, 2, 2)
            status, error = self.update_state(state, 2, float_groups, float_values, 3)
            self.assertEqual(status, 0, error)

            status, results, error = self.finalize_state(state, len(specs) * 4)
            self.assertEqual(status, 0, error)

            by_key = {(result.spec_index, result.group_index): result for result in results}
            self.assertEqual(by_key[(0, 0)].int64_value, 3)
            self.assertEqual(by_key[(0, 1)].int64_value, 0)
            self.assertEqual(by_key[(0, 2)].int64_value, 3)
            self.assertEqual(by_key[(0, 3)].int64_value, 0)

            self.assertEqual(by_key[(1, 0)].int64_value, 3)
            self.assertEqual(by_key[(1, 2)].int64_value, 2)

            self.assertEqual(by_key[(2, 0)].value_kind, 3)
            self.assertEqual(decode_int128(by_key[(2, 0)]), -1)
            self.assertEqual(by_key[(2, 2)].value_kind, 3)
            self.assertEqual(decode_int128(by_key[(2, 2)]), 10)
            self.assertEqual(by_key[(2, 1)].is_null, 1)
            self.assertEqual(by_key[(2, 3)].is_null, 1)

            self.assertEqual(by_key[(3, 0)].int64_value, -5)
            self.assertEqual(by_key[(3, 2)].int64_value, 4)
            self.assertEqual(by_key[(4, 0)].int64_value, 3)
            self.assertEqual(by_key[(4, 2)].int64_value, 6)
            self.assertAlmostEqual(by_key[(5, 0)].double_value, -1.0 / 3.0)
            self.assertAlmostEqual(by_key[(5, 2)].double_value, 5.0)

            self.assertEqual(by_key[(6, 0)].value_kind, 3)
            self.assertEqual(decode_int128(by_key[(6, 0)]), 2**40 + 7)
            self.assertEqual(decode_int128(by_key[(6, 2)]), 13)
            self.assertTrue(by_key[(6, 1)].is_null)
            self.assertTrue(by_key[(6, 3)].is_null)

            self.assertAlmostEqual(by_key[(7, 0)].double_value, 1.5)
            self.assertAlmostEqual(by_key[(7, 2)].double_value, 3.5)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_finalize_accepts_a_dense_active_group_prefix(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),  # COUNT_STAR
            GroupedAggregateSpec(3, 1, 0),   # SUM int32
        ]
        status, state, error = self.create_state(specs, group_count=4)
        self.assertEqual(status, 0, error)
        try:
            groups = (ctypes.c_int64 * 3)(0, 1, 1)
            status, error = self.update_state(state, -1, groups, None, 3)
            self.assertEqual(status, 0, error)
            values = (ctypes.c_int32 * 3)(5, 7, 11)
            status, error = self.update_state(state, 0, groups, values, 3)
            self.assertEqual(status, 0, error)

            status, results, error = self.finalize_state(state, len(specs) * 2)
            self.assertEqual(status, 0, error)
            self.assertEqual(len(results), 4)
            by_key = {(result.spec_index, result.group_index): result for result in results}
            self.assertEqual(by_key[(0, 0)].int64_value, 1)
            self.assertEqual(by_key[(0, 1)].int64_value, 2)
            self.assertEqual(decode_int128(by_key[(1, 0)]), 5)
            self.assertEqual(decode_int128(by_key[(1, 1)]), 18)
            self.assertNotIn((0, 2), by_key)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_count_distinct_exact_across_morsels_and_empty_groups(self):
        specs = [
            GroupedAggregateSpec(7, 2, 0),  # COUNT_DISTINCT int64
            GroupedAggregateSpec(7, 1, 1),  # COUNT_DISTINCT int32
        ]
        status, state, error = self.create_state(specs, group_count=4)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(6)
            self.assertEqual(status, 0, error)
            group_values = (ctypes.c_int64 * 6)(0, 0, 1, 1, 2, 2)
            int64_values = (ctypes.c_int64 * 6)(10, 10, 20, 21, 30, 30)
            int32_values = (ctypes.c_int32 * 6)(5, 5, 6, 7, 8, 9)
            status, group_slot, error = self.add_batch_column(batch, group_values, 2)
            self.assertEqual(status, 0, error)
            status, int64_slot, error = self.add_batch_column(batch, int64_values, 2)
            self.assertEqual(status, 0, error)
            status, int32_slot, error = self.add_batch_column(batch, int32_values, 1)
            self.assertEqual(status, 0, error)

            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 0, batch, group_slot, int64_slot, err, len(err)
            )
            self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))
            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 1, batch, group_slot, int32_slot, err, len(err)
            )
            self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))

            status, second_batch, error = self.create_batch(5)
            self.assertEqual(status, 0, error)
            try:
                second_groups = (ctypes.c_int64 * 5)(0, 1, 1, 2, 2)
                second_int64 = (ctypes.c_int64 * 5)(10, 22, 20, 30, 31)
                second_int32 = (ctypes.c_int32 * 5)(5, 6, 6, 8, 10)
                status, second_group_slot, error = self.add_batch_column(second_batch, second_groups, 2)
                self.assertEqual(status, 0, error)
                status, second_int64_slot, error = self.add_batch_column(second_batch, second_int64, 2)
                self.assertEqual(status, 0, error)
                status, second_int32_slot, error = self.add_batch_column(second_batch, second_int32, 1)
                self.assertEqual(status, 0, error)

                err = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_grouped_aggregate_state_update_batch(
                    state, 0, second_batch, second_group_slot, second_int64_slot, err, len(err)
                )
                self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))
                err = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_grouped_aggregate_state_update_batch(
                    state, 1, second_batch, second_group_slot, second_int32_slot, err, len(err)
                )
                self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))

                status, results, error = self.finalize_state(state, len(specs) * 4)
                self.assertEqual(status, 0, error)
                by_key = {(result.spec_index, result.group_index): result for result in results}
                self.assertEqual(by_key[(0, 0)].int64_value, 1)
                self.assertEqual(by_key[(0, 1)].int64_value, 3)
                self.assertEqual(by_key[(0, 2)].int64_value, 2)
                self.assertEqual(by_key[(0, 3)].int64_value, 0)
                self.assertEqual(by_key[(1, 0)].int64_value, 1)
                self.assertEqual(by_key[(1, 1)].int64_value, 2)
                self.assertEqual(by_key[(1, 2)].int64_value, 3)
                self.assertEqual(by_key[(1, 3)].int64_value, 0)
            finally:
                self.batch_library.tqex_batch_destroy(second_batch)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_count_distinct_lsm_many_morsels_extremes_and_repeated_pairs(self):
        specs = [
            GroupedAggregateSpec(7, 2, 0),
            GroupedAggregateSpec(7, 1, 1),
        ]
        status, state, error = self.create_state(specs, group_count=5)
        self.assertEqual(status, 0, error)
        expected_int64 = [set() for _ in range(5)]
        expected_int32 = [set() for _ in range(5)]
        try:
            for morsel in range(31):
                group_values = [0, 0, 0, 1, 1, 2, 2, 3]
                int64_values = [
                    -(1 << 63),
                    (1 << 63) - 1,
                    -(1 << 63),
                    morsel % 5,
                    -morsel,
                    42,
                    42,
                    (1 << 63) - 1 - morsel,
                ]
                int32_values = [
                    -(1 << 31),
                    (1 << 31) - 1,
                    -(1 << 31),
                    morsel % 3,
                    -morsel,
                    17,
                    17,
                    (1 << 31) - 1 - morsel,
                ]
                for group_id, value in zip(group_values, int64_values):
                    expected_int64[group_id].add(value)
                for group_id, value in zip(group_values, int32_values):
                    expected_int32[group_id].add(value)

                groups = (ctypes.c_int64 * len(group_values))(*group_values)
                values64 = (ctypes.c_int64 * len(int64_values))(*int64_values)
                values32 = (ctypes.c_int32 * len(int32_values))(*int32_values)
                self.assertEqual(
                    self.update_state(
                        state, 0, groups, values64, len(group_values)
                    )[0],
                    0,
                )
                self.assertEqual(
                    self.update_state(
                        state, 1, groups, values32, len(group_values)
                    )[0],
                    0,
                )

            status, results, error = self.finalize_state(state, len(specs) * 5)
            self.assertEqual(status, 0, error)
            by_key = {
                (item.spec_index, item.group_index): item.int64_value
                for item in results
            }
            for group_id in range(5):
                self.assertEqual(
                    by_key[(0, group_id)], len(expected_int64[group_id])
                )
                self.assertEqual(
                    by_key[(1, group_id)], len(expected_int32[group_id])
                )
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_count_distinct_lsm_cache_update_then_growth_is_exact(self):
        specs = [GroupedAggregateSpec(7, 2, 0)]
        status, state, error = self.create_bounded_state(
            specs, initial_capacity=2, max_groups=32
        )
        self.assertEqual(status, 0, error)
        try:
            first_groups = (ctypes.c_int64 * 3)(0, 0, 0)
            first_values = (ctypes.c_int64 * 3)(-(1 << 63), 7, 7)
            self.assertEqual(
                self.update_state(state, 0, first_groups, first_values, 3)[0], 0
            )

            # Build the lazy resident count cache before another update.
            status, selected, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, 1, 1, 0)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [0])

            second_groups = (ctypes.c_int64 * 4)(0, 0, 1, 1)
            second_values = (ctypes.c_int64 * 4)(7, 8, 11, 11)
            self.assertEqual(
                self.update_state(state, 0, second_groups, second_values, 4)[0],
                0,
            )
            status, error = self.reserve_state(state, 16)
            self.assertEqual(status, 0, error)
            grown_groups = (ctypes.c_int64 * 3)(15, 15, 15)
            grown_values = (ctypes.c_int64 * 3)(
                (1 << 63) - 1,
                (1 << 63) - 1,
                -1,
            )
            self.assertEqual(
                self.update_state(state, 0, grown_groups, grown_values, 3)[0],
                0,
            )

            status, results, error = self.finalize_selected(
                state, [0, 1, 15], len(specs)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                [item.int64_value for item in results], [3, 1, 2]
            )
            # A second materialization must reuse the exact resident cache.
            status, repeated, error = self.finalize_selected(
                state, [0, 1, 15], len(specs)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                [item.int64_value for item in repeated], [3, 1, 2]
            )
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_count_distinct_lsm_one_million_rows_100k_distinct(self):
        self._assert_large_count_distinct_lsm(device_index=-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_count_distinct_radix_pairs_multiple_groups(self):
        count, n = 257, 20000
        expected = [set() for _ in range(count)]
        status, state, error = self.create_state([GroupedAggregateSpec(7, 2, 0)], count, device_index=0)
        self.assertEqual(status, 0, error)
        try:
            for batch in range(3):
                keys = [(i * 19 + batch) % count for i in range(n)]
                values = [(-(1 << 63), (1 << 63) - 1, -7, i % 599)[i % 4] for i in range(n)]
                valid = [int((i + batch) % 13 != 0) for i in range(n)]
                for g, v, ok in zip(keys, values, valid):
                    if ok:
                        expected[g].add(v)
                status, error = self.update_state(state, 0, (ctypes.c_int64 * n)(*keys),
                    (ctypes.c_int64 * n)(*values), n, validity=(ctypes.c_uint8 * n)(*valid))
                self.assertEqual(status, 0, error)
            status, rows, error = self.finalize_state(state, count)
            self.assertEqual(status, 0, error)
            self.assertEqual({r.group_index: r.int64_value for r in rows},
                             {g: len(s) for g, s in enumerate(expected)})
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_count_distinct_lsm_one_million_rows_100k_distinct(self):
        self._assert_large_count_distinct_lsm(device_index=0)

    def _assert_large_count_distinct_lsm(self, device_index):
        specs = [GroupedAggregateSpec(7, 2, 0)]
        status, state, error = self.create_state(
            specs, group_count=1, device_index=device_index
        )
        self.assertEqual(status, 0, error)
        distinct_count = 100_000
        morsel_count = 10
        groups = (ctypes.c_int64 * distinct_count)()
        value_storage = array("q", range(-distinct_count // 2, distinct_count // 2))
        value_storage[0] = -(1 << 63)
        value_storage[-1] = (1 << 63) - 1
        self.assertEqual(value_storage.itemsize, ctypes.sizeof(ctypes.c_int64))
        values = (ctypes.c_int64 * distinct_count).from_buffer(value_storage)
        old_thread_count = torch.get_num_threads()
        torch.set_num_threads(min(old_thread_count, 8))
        try:
            for _ in range(morsel_count):
                status, error = self.update_state(
                    state, 0, groups, values, distinct_count
                )
                self.assertEqual(status, 0, error)
            status, results, error = self.finalize_state(state, 1)
            self.assertEqual(status, 0, error)
            self.assertEqual(results[0].int64_value, distinct_count)
        finally:
            torch.set_num_threads(old_thread_count)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_count_distinct_update_path_uses_binary_carry_lsm(self):
        source = SOURCE_FILE.read_text(encoding="utf-8")
        self.assertNotIn("MergeDistinctPairs(", source)
        self.assertNotIn("distinct_groups", source)
        self.assertNotIn("distinct_values", source)
        self.assertIn("std::vector<DistinctPairRun> distinct_levels", source)

        update_lsm = source[
            source.index("void AddDistinctPairRun") :
            source.index("at::Tensor CountDistinctByGroup")
        ]
        self.assertIn("auto next_levels = spec_state.distinct_levels", update_lsm)
        self.assertIn(
            "MergeDistinctPairRuns(next_levels[level], carry)", update_lsm
        )
        self.assertNotIn("at::cat(spec_state.distinct_levels", update_lsm)
        self.assertNotIn(".to(at::kCPU)", update_lsm)
        self.assertNotIn(".item<", update_lsm)

        materialize = source[
            source.index("at::Tensor CountDistinctByGroup") :
            source.index("void ValidateSpec")
        ]
        self.assertIn("at::cat(groups_by_level, 0)", materialize)
        self.assertIn("spec_state.distinct_counts =", materialize)
        self.assertNotIn(".to(at::kCPU)", materialize)
        self.assertNotIn(".item<", materialize)

    def test_count_distinct_respects_selection_and_nulls(self):
        specs = [
            GroupedAggregateSpec(7, 2, 0),
            GroupedAggregateSpec(7, 1, 1),
        ]
        status, state, error = self.create_state(specs, group_count=3)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        filter_state = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(4)
            self.assertEqual(status, 0, error)
            groups = (ctypes.c_int64 * 4)(0, 0, 1, 1)
            int64_values = (ctypes.c_int64 * 4)(10, 11, 12, 13)
            int64_validity = (ctypes.c_uint8 * 4)(1, 0, 1, 1)
            int32_values = (ctypes.c_int32 * 4)(5, 6, 7, 8)
            int32_validity = (ctypes.c_uint8 * 4)(1, 1, 1, 0)
            status, group_slot, error = self.add_batch_column(batch, groups, 2)
            self.assertEqual(status, 0, error)
            status, int64_slot, error = self.add_batch_column(batch, int64_values, 2, validity=int64_validity)
            self.assertEqual(status, 0, error)
            status, int32_slot, error = self.add_batch_column(batch, int32_values, 1, validity=int32_validity)
            self.assertEqual(status, 0, error)

            group_filter = ctypes.c_int64(0)
            clauses = [
                FilterClause(
                    1,
                    0,
                    FILTER_COMPARE_EQ,
                    2,
                    ctypes.cast(ctypes.pointer(group_filter), ctypes.c_void_p),
                    None,
                    0,
                    -1,
                    -1,
                )
            ]
            status, filter_state, error = self.create_filter_state(clauses)
            self.assertEqual(status, 0, error)
            status, error = self.evaluate_batch_selection(filter_state, batch, [group_slot])
            self.assertEqual(status, 0, error)

            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 0, batch, group_slot, int64_slot, err, len(err)
            )
            self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))
            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 1, batch, group_slot, int32_slot, err, len(err)
            )
            self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))

            status, results, error = self.finalize_state(state, len(specs) * 3)
            self.assertEqual(status, 0, error)
            by_key = {(result.spec_index, result.group_index): result for result in results}
            self.assertEqual(by_key[(0, 0)].int64_value, 1)
            self.assertEqual(by_key[(0, 1)].int64_value, 0)
            self.assertEqual(by_key[(0, 2)].int64_value, 0)
            self.assertEqual(by_key[(1, 0)].int64_value, 2)
            self.assertEqual(by_key[(1, 1)].int64_value, 0)
            self.assertEqual(by_key[(1, 2)].int64_value, 0)
        finally:
            if filter_state:
                self.batch_library.tqex_filter_state_destroy(filter_state)
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_resident_topn_and_selected_finalize_match_full_finalize_for_all_kinds(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(2, 2, 0),
            GroupedAggregateSpec(3, 2, 0),
            GroupedAggregateSpec(4, 2, 0),
            GroupedAggregateSpec(5, 2, 0),
            GroupedAggregateSpec(6, 2, 0),
            GroupedAggregateSpec(7, 2, 0),
        ]
        status, state, error = self.create_state(specs, group_count=6)
        self.assertEqual(status, 0, error)
        try:
            groups = (ctypes.c_int64 * 14)(0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 4)
            values = (ctypes.c_int64 * 14)(10, 10, 11, 12, 13, 20, 20, 21, 22, 30, 31, 31, 40, 50)
            validity = (ctypes.c_uint8 * 14)(1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0)
            status, error = self.update_state(state, -1, groups, None, 14)
            self.assertEqual(status, 0, error)
            status, error = self.update_state(state, 0, groups, values, 14, validity)
            self.assertEqual(status, 0, error)

            status, full, error = self.finalize_state(state, len(specs) * 6)
            self.assertEqual(status, 0, error)
            topn = GroupedTopNSpec(0, 1, 0, 6, 3, 1)
            status, selected_ids, error = self.select_topn(state, topn)
            self.assertEqual(status, 0, error)
            self.assertEqual(selected_ids, [1, 2, 3])
            status, selected, error = self.finalize_selected(
                state, selected_ids, len(specs)
            )
            self.assertEqual(status, 0, error)

            full_by_key = {(item.spec_index, item.group_index): item for item in full}
            self.assertEqual(len(selected), len(specs) * len(selected_ids))
            for spec_index in range(len(specs)):
                for output_index, group_id in enumerate(selected_ids):
                    actual = selected[spec_index * len(selected_ids) + output_index]
                    expected = full_by_key[(spec_index, group_id)]
                    self.assertEqual(actual.spec_index, spec_index)
                    self.assertEqual(actual.group_index, group_id)
                    self.assertEqual(actual.is_null, expected.is_null)
                    self.assertEqual(actual.value_kind, expected.value_kind)
                    self.assertEqual(actual.int64_value, expected.int64_value)
                    self.assertEqual(actual.int128_lower, expected.int128_lower)
                    self.assertEqual(actual.int128_upper, expected.int128_upper)
                    self.assertAlmostEqual(actual.double_value, expected.double_value)

            distinct_topn = GroupedTopNSpec(6, 1, 1, 6, 4, 0)
            status, distinct_ids, error = self.select_topn(state, distinct_topn)
            self.assertEqual(status, 0, error)
            self.assertEqual(distinct_ids, [0, 1, 2, 3])
            status, _, error = self.select_topn(
                state, GroupedTopNSpec(2, 1, 0, 6, 2, 0)
            )
            self.assertNotEqual(status, 0)
            self.assertIn("currently supports", error)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_resident_topn_offset_ties_validation_and_duplicate_rejection(self):
        specs = [GroupedAggregateSpec(1, 2, -1)]
        status, state, error = self.create_state(specs, group_count=6)
        self.assertEqual(status, 0, error)
        try:
            groups = (ctypes.c_int64 * 7)(0, 0, 1, 1, 2, 3, 4)
            status, error = self.update_state(state, -1, groups, None, 7)
            self.assertEqual(status, 0, error)
            for nulls_first in (0, 1):
                topn = GroupedTopNSpec(0, 0, nulls_first, 6, 3, 2)
                status, selected_ids, error = self.select_topn(state, topn)
                self.assertEqual(status, 0, error)
                self.assertEqual(selected_ids, [3, 4, 0])
            status, _, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, 6, 3, 0), capacity=2
            )
            self.assertNotEqual(status, 0)
            self.assertIn("capacity", error)

            status, _, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, 7, 1, 0)
            )
            self.assertNotEqual(status, 0)
            self.assertIn("active_group_count", error)
            status, _, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, 6, 1, 7)
            )
            self.assertNotEqual(status, 0)
            self.assertIn("offset", error)
            status, _, error = self.select_topn(
                state, GroupedTopNSpec(0, 2, 0, 6, 1, 0)
            )
            self.assertNotEqual(status, 0)
            self.assertIn("boolean", error)
            status, _, error = self.select_topn(
                state,
                GroupedTopNSpec(0, 1, 0, 6, (1 << 63) - 1, 1),
                capacity=1,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("limit plus offset", error)

            status, _, error = self.finalize_selected(state, [1, 1], len(specs))
            self.assertNotEqual(status, 0)
            self.assertIn("duplicates", error)
            status, _, error = self.finalize_selected(state, [6], len(specs))
            self.assertNotEqual(status, 0)
            self.assertIn("outside", error)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_selected_finalize_windows_keep_order_and_reject_invalid_ids(self):
        specs = [GroupedAggregateSpec(1, 2, -1)]
        for device in (-1, 0):
            if not self.backend_available(device)[0]:
                continue
            status, state, error = self.create_state(specs, group_count=67, device_index=device)
            self.assertEqual(status, 0, error)
            try:
                groups = (ctypes.c_int64 * 3)(0, 2, 2)
                self.assertEqual(self.update_state(state, -1, groups, None, 3)[0], 0)
                for count in (0, 1, 64, 65):
                    ids = list(reversed(range(count)))
                    status, selected, error = self.finalize_selected(state, ids, 1)
                    self.assertEqual(status, 0, error)
                    self.assertEqual([(row.group_index, row.int64_value) for row in selected],
                                     [(i, {0: 1, 2: 2}.get(i, 0)) for i in ids])
                    if count > 1:
                        for invalid, reason in ((ids[0], 'duplicates'), (-1, 'outside'), (67, 'outside')):
                            status, _, error = self.finalize_selected(state, ids[:-1] + [invalid], 1)
                            self.assertNotEqual(status, 0)
                            self.assertIn(reason, error)
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_cuda_count_topn_cross_block_ties_prefix_and_window(self):
        if not self.backend_available(0)[0]:
            self.skipTest("GPU unavailable")
        total = 8197
        specs = [GroupedAggregateSpec(1, 2, -1)]
        status, state, error = self.create_state(specs, group_count=total, device_index=0)
        self.assertEqual(status, 0, error)
        try:
            counts = [(i * 7 + i // 256) % 5 for i in range(total)]
            counts[-1] = 15  # Outside one tested active prefix.
            rows = [i for i, count in enumerate(counts) for _ in range(count)]
            groups = (ctypes.c_int64 * len(rows))(*rows)
            status, error = self.update_state(state, -1, groups, None, len(rows))
            self.assertEqual(status, 0, error)
            for active in (255, 256, 257, total - 1, total):
                for desc in (0, 1):
                    expected = sorted(range(active), key=lambda i: (-counts[i] if desc else counts[i], i))
                    for offset, limit in ((0, 1), (3, 14), (26, 6), (26, 7)):
                        status, ids, error = self.select_topn(state, GroupedTopNSpec(0, desc, 0, active, limit, offset))
                        self.assertEqual(status, 0, error)
                        self.assertEqual(ids, expected[offset:offset + limit])
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_resident_topn_high_active_prefix_returns_only_bounded_window(self):
        specs = [GroupedAggregateSpec(1, 2, -1)]
        active_groups = 1_000_000
        status, state, error = self.create_state(specs, group_count=active_groups)
        self.assertEqual(status, 0, error)
        try:
            groups = (ctypes.c_int64 * 20)(
                17, 17, 17, 17, 17, 23, 23, 23, 23, 99,
                99, 99, 500, 500, 700, 701, 702, 703, 704, 705,
            )
            status, error = self.update_state(state, -1, groups, None, 20)
            self.assertEqual(status, 0, error)
            status, selected_ids, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, active_groups, 10, 0)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(len(selected_ids), 10)
            self.assertEqual(selected_ids[:4], [17, 23, 99, 500])
            status, selected, error = self.finalize_selected(
                state, selected_ids, len(specs)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(len(selected), 10)
            self.assertEqual([item.group_index for item in selected], selected_ids)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

        source = SOURCE_FILE.read_text(encoding="utf-8")
        selected_finalize = source[
            source.index("tqex_grouped_aggregate_state_finalize_selected") :
            source.index("tqex_grouped_aggregate_state_destroy")
        ]
        self.assertIn("index_select(0, group_ids)", source)
        self.assertIn("selected.to(at::kCPU)", source)
        self.assertNotIn("state->group_count *", selected_finalize)

    def _create_exact_ordered_topn_state(self, device_index=-1):
        specs = [
            GroupedAggregateSpec(3, 2, 0),  # SUM(INT64), exact INT128
            GroupedAggregateSpec(4, 1, 1),  # MIN(INT32), hidden tie key
            GroupedAggregateSpec(5, 2, 0),  # MAX(INT64)
            GroupedAggregateSpec(1, 2, -1),  # COUNT_STAR
            GroupedAggregateSpec(2, 2, 0),  # COUNT_VALUE
            GroupedAggregateSpec(6, 2, 0),  # AVG(INT64), failclosed for order
            GroupedAggregateSpec(3, 4, 2),  # SUM(FLOAT64), failclosed
            GroupedAggregateSpec(7, 2, 0),  # COUNT_DISTINCT(INT64)
        ]
        status, state, error = self.create_state(
            specs, group_count=9, device_index=device_index
        )
        self.assertEqual(status, 0, error)
        morsels = [
            (
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 8],
                [
                    2**62,
                    2**63 - 1,
                    -(2**63),
                    -(2**63),
                    0,
                    999,
                    2**53 + 1,
                    2**53,
                    2**62,
                    2**62,
                ],
                [20, 10, 30, 40, 50, 5, 60, 70, 80, 81],
                [1, 1, 1, 1, 1, 0, 1, 1, 1, 1],
            ),
            (
                [0, 1, 2, 8, 8],
                [2**62, 1, -1, 2**62, 2**62],
                [25, 11, 31, 82, 83],
                [1, 1, 1, 1, 1],
            ),
        ]
        try:
            for group_values, revenue_values, date_values, valid_values in morsels:
                row_count = len(group_values)
                groups = (ctypes.c_int64 * row_count)(*group_values)
                revenue = (ctypes.c_int64 * row_count)(*revenue_values)
                dates = (ctypes.c_int32 * row_count)(*date_values)
                validity = (ctypes.c_uint8 * row_count)(*valid_values)
                status, error = self.update_state(
                    state, -1, groups, None, row_count
                )
                self.assertEqual(status, 0, error)
                status, error = self.update_state(
                    state, 0, groups, revenue, row_count, validity
                )
                self.assertEqual(status, 0, error)
                status, error = self.update_state(
                    state, 1, groups, dates, row_count, validity
                )
                self.assertEqual(status, 0, error)
            return state
        except Exception:
            self.library.tqex_grouped_aggregate_state_destroy(state)
            raise

    def _run_exact_ordered_topn_cases(self, device_index):
        state = self._create_exact_ordered_topn_state(device_index)
        try:
            cases = [
                (
                    [GroupedOrderKeySpec(0, 1, 0)],
                    [8, 0, 1, 6, 7, 4, 3, 2, 5],
                ),
                (
                    [
                        GroupedOrderKeySpec(0, 1, 0),
                        GroupedOrderKeySpec(1, 0, 0),
                    ],
                    [8, 1, 0, 6, 7, 4, 3, 2, 5],
                ),
                (
                    [GroupedOrderKeySpec(0, 0, 1)],
                    [5, 2, 3, 4, 7, 6, 0, 1, 8],
                ),
                (
                    [GroupedOrderKeySpec(0, 1, 1)],
                    [5, 8, 0, 1, 6, 7, 4, 3, 2],
                ),
                (
                    [GroupedOrderKeySpec(1, 1, 0)],
                    [8, 7, 6, 4, 3, 2, 0, 1, 5],
                ),
                (
                    [GroupedOrderKeySpec(2, 0, 0)],
                    [3, 2, 4, 7, 6, 0, 8, 1, 5],
                ),
                (
                    [GroupedOrderKeySpec(3, 1, 0)],
                    [8, 0, 1, 2, 3, 4, 5, 6, 7],
                ),
                (
                    [GroupedOrderKeySpec(4, 0, 0)],
                    [5, 3, 4, 6, 7, 0, 1, 2, 8],
                ),
            ]
            actual = []
            for keys, expected in cases:
                status, selected, required, error = self.select_ordered_topn(
                    state, keys, active_group_count=9, limit=9
                )
                self.assertEqual(status, 0, error)
                self.assertEqual(required, 9 * 64)
                self.assertEqual(selected, expected)
                actual.append(selected)

            keys = [
                GroupedOrderKeySpec(0, 1, 0),
                GroupedOrderKeySpec(1, 0, 0),
            ]
            status, selected, _, error = self.select_ordered_topn(
                state, keys, active_group_count=9, limit=5, offset=1
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [1, 0, 6, 7, 4])
            actual.append(selected)
            return actual
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_ordered_topn_exact_int128_multikey_nulls_and_stability_cpu(self):
        self._run_exact_ordered_topn_cases(-1)

        source = SOURCE_FILE.read_text(encoding="utf-8")
        resident = source[
            source.index("at::Tensor StableSortOrderedIdsByScalar") :
            source.index("at::Tensor ValidateSelectedGroupIds")
        ]
        self.assertIn("at::argsort(values, true", resident)
        self.assertIn("aggregate.int128_limbs", resident)
        self.assertNotIn("at::kCPU", resident)
        self.assertNotIn("to(at::kDouble)", resident)
        self.assertNotIn("Int128ToLongDouble", resident)
        exported = source[
            source.index(
                "tqex_grouped_aggregate_state_select_ordered_topn_group_ids"
            ) :
            source.index(
                "tqex_grouped_aggregate_state_finalize_selected"
            )
        ]
        self.assertEqual(exported.count("selected.to(at::kCPU)"), 1)

    def test_ordered_topn_workspace_budget_equality_minus_one_and_recovery(self):
        state = self._create_exact_ordered_topn_state()
        keys = [GroupedOrderKeySpec(0, 1, 0), GroupedOrderKeySpec(1, 0, 0)]
        try:
            status, required, error = self.estimate_ordered_topn_workspace(
                state, keys, active_group_count=9, limit=4, offset=1
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(required, 9 * 64)

            status, selected, written, error = self.call_ordered_topn_raw(
                state, keys, 9, 4, 1, required - 1, 4
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(selected, [])
            self.assertEqual(written, 0)
            self.assertIn(f"requested={required}", error)
            self.assertIn(f"budget={required - 1}", error)

            status, selected, written, error = self.call_ordered_topn_raw(
                state, keys, 9, 4, 1, required, 4
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 4)
            self.assertEqual(selected, [1, 0, 6, 7])

            status, _, written, error = self.call_ordered_topn_raw(
                state, keys, 9, 4, 1, -1, 4
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertIn("max_workspace_payload_bytes", error)

            status, required_empty, error = self.estimate_ordered_topn_workspace(
                state, keys, active_group_count=9, limit=0, offset=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(required_empty, 0)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_ordered_topn_rejects_malformed_keys_kinds_shapes_and_capacity(self):
        state = self._create_exact_ordered_topn_state()
        try:
            invalid_estimates = [
                ([], 9, 1, 0, "at least one"),
                ([GroupedOrderKeySpec(99, 0, 0)], 9, 1, 0, "aggregate_index"),
                ([GroupedOrderKeySpec(0, 2, 0)], 9, 1, 0, "boolean"),
                ([GroupedOrderKeySpec(0, 0, -1)], 9, 1, 0, "boolean"),
                ([GroupedOrderKeySpec(5, 0, 0)], 9, 1, 0, "exact rational"),
                ([GroupedOrderKeySpec(6, 0, 0)], 9, 1, 0, "supports COUNT"),
                ([GroupedOrderKeySpec(7, 0, 0)], 9, 1, 0, "COUNT_DISTINCT"),
                ([GroupedOrderKeySpec(0, 0, 0)], 10, 1, 0, "active_group_count"),
                ([GroupedOrderKeySpec(0, 0, 0)], 9, -1, 0, "non-negative"),
                ([GroupedOrderKeySpec(0, 0, 0)], 9, 1, 10, "offset"),
            ]
            for keys, active, limit, offset, expected_error in invalid_estimates:
                with self.subTest(expected_error=expected_error):
                    status, required, error = self.estimate_ordered_topn_workspace(
                        state, keys, active, limit, offset
                    )
                    self.assertNotEqual(status, 0)
                    self.assertEqual(required, 0)
                    self.assertIn(expected_error, error)

            valid_keys = [GroupedOrderKeySpec(0, 1, 0)]
            status, _, written, error = self.call_ordered_topn_raw(
                state, valid_keys, 9, 3, 0, 9 * 64, 2
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertIn("capacity", error)
            status, _, written, error = self.call_ordered_topn_raw(
                state, valid_keys, 9, (1 << 63) - 1, 1, 9 * 64, 9
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(written, 0)
            self.assertIn("limit plus offset", error)

            # The v5 single-key selector remains callable and behavior-compatible.
            status, selected, error = self.select_topn(
                state, GroupedTopNSpec(3, 1, 0, 9, 3, 0)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [8, 0, 1])
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_ordered_topn_count_distinct_fails_before_lazy_cache_materialization(self):
        specs = [GroupedAggregateSpec(7, 2, 0)]
        status, state, error = self.create_state(specs, group_count=1)
        self.assertEqual(status, 0, error)
        pair_count = 100_000
        groups = (ctypes.c_int64 * pair_count)()
        value_storage = array("q", range(pair_count))
        values = (ctypes.c_int64 * pair_count).from_buffer(value_storage)
        key = [GroupedOrderKeySpec(0, 1, 0)]
        try:
            status, error = self.update_state(
                state, 0, groups, values, pair_count
            )
            self.assertEqual(status, 0, error)

            status, required, error = self.estimate_ordered_topn_workspace(
                state, key, active_group_count=1, limit=1
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(required, 0)
            self.assertIn("COUNT_DISTINCT", error)
            self.assertIn("lazy cache", error)

            status, selected, written, error = self.call_ordered_topn_raw(
                state, key, 1, 1, 0, 64, 1
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(selected, [])
            self.assertEqual(written, 0)
            self.assertIn("COUNT_DISTINCT", error)

            # The legacy v5 single-key path retains its lazy exact behavior.
            status, selected, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, 1, 1, 0)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [0])
            status, selected_results, error = self.finalize_selected(
                state, selected, len(specs)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected_results[0].int64_value, pair_count)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

        source = SOURCE_FILE.read_text(encoding="utf-8")
        validation = source[
            source.index("void ValidateOrderedTopNKey") :
            source.index("int64_t ValidateAndEstimateOrderedTopNWorkspace")
        ]
        generic_sort = source[
            source.index("at::Tensor StableSortValidOrderedIds") :
            source.index("at::Tensor OrderedTopNValidity")
        ]
        self.assertIn("TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT", validation)
        self.assertNotIn("ResidentDistinctCounts", validation)
        self.assertNotIn("COUNT_DISTINCT", generic_sort)
        self.assertNotIn("ResidentDistinctCounts", generic_sort)

    def test_grouped_phases_recheck_configured_cpu_thread_cap(self):
        previous_env = os.environ.get("TQEX_MAX_CPU_THREADS")
        previous_threads = torch.get_num_threads()
        state = ctypes.c_void_p()
        try:
            os.environ["TQEX_MAX_CPU_THREADS"] = "4"
            torch.set_num_threads(16)
            status, state, error = self.create_state(
                [GroupedAggregateSpec(1, 2, -1)], group_count=2
            )
            self.assertEqual(status, 0, error)
            self.assertLessEqual(torch.get_num_threads(), 4)

            groups = (ctypes.c_int64 * 2)(0, 1)
            torch.set_num_threads(16)
            status, error = self.update_state(state, -1, groups, None, 2)
            self.assertEqual(status, 0, error)
            self.assertLessEqual(torch.get_num_threads(), 4)

            keys = [GroupedOrderKeySpec(0, 1, 0)]
            os.environ["TQEX_MAX_CPU_THREADS"] = "16"
            torch.set_num_threads(16)
            status, required, error = self.estimate_ordered_topn_workspace(
                state, keys, active_group_count=2, limit=2
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(required, 2 * 64)
            self.assertLessEqual(torch.get_num_threads(), 8)

            torch.set_num_threads(16)
            status, selected, written, error = self.call_ordered_topn_raw(
                state, keys, 2, 2, 0, required, 2
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 2)
            self.assertEqual(selected, [0, 1])
            self.assertLessEqual(torch.get_num_threads(), 8)

            torch.set_num_threads(16)
            status, selected, error = self.select_topn(
                state, GroupedTopNSpec(0, 1, 0, 2, 2, 0)
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(selected, [0, 1])
            self.assertLessEqual(torch.get_num_threads(), 8)

            torch.set_num_threads(16)
            status, results, error = self.finalize_state(state, 2)
            self.assertEqual(status, 0, error)
            self.assertEqual([item.int64_value for item in results], [1, 1])
            self.assertLessEqual(torch.get_num_threads(), 8)
        finally:
            if state:
                self.library.tqex_grouped_aggregate_state_destroy(state)
            if previous_env is None:
                os.environ.pop("TQEX_MAX_CPU_THREADS", None)
            else:
                os.environ["TQEX_MAX_CPU_THREADS"] = previous_env
            torch.set_num_threads(min(previous_threads, 8))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_ordered_topn_exact_multikey_matches_cpu(self):
        self.assertEqual(
            self._run_exact_ordered_topn_cases(0),
            self._run_exact_ordered_topn_cases(-1),
        )

    def test_resident_batch_big_int64_sum_exact_128(self):
        specs = [GroupedAggregateSpec(3, 2, 0)]
        status, state, error = self.create_state(specs, group_count=1)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(2)
            self.assertEqual(status, 0, error)
            group_values = (ctypes.c_int64 * 2)(0, 0)
            data_values = (ctypes.c_int64 * 2)(2**63 - 1, 1)
            status, group_slot, error = self.add_batch_column(batch, group_values, 2)
            self.assertEqual(status, 0, error)
            status, data_slot, error = self.add_batch_column(batch, data_values, 2)
            self.assertEqual(status, 0, error)
            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 0, batch, group_slot, data_slot, err, len(err)
            )
            self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))
            status, results, error = self.finalize_state(state, 1)
            self.assertEqual(status, 0, error)
            self.assertEqual(decode_int128(results[0]), 2**63)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def _run_signed_int128_sum_avg_cross_morsel(self, device_index):
        specs = [
            GroupedAggregateSpec(3, 2, 0),  # SUM int64
            GroupedAggregateSpec(6, 2, 0),  # AVG int64
            GroupedAggregateSpec(3, 1, 1),  # SUM int32
            GroupedAggregateSpec(6, 1, 1),  # AVG int32
        ]
        group_count = 521  # Exercise a partial final block as well as empty groups.
        status, state, error = self.create_state(
            specs, group_count=group_count, device_index=device_index
        )
        self.assertEqual(status, 0, error)
        try:
            morsels = [
                (
                    [-1, -2, -(1 << 63), -5, (1 << 63) - 1, -((1 << 63) - 1),
                     -(1 << 63), -(1 << 63)],
                    [-7, -8, -(1 << 31), -5, (1 << 31) - 1, -((1 << 31) - 1),
                     -(1 << 31), -(1 << 31)],
                ),
                (
                    [-3, 10, (1 << 63) - 1, 6, -(1 << 63), (1 << 63) - 1,
                     (1 << 63) - 1, (1 << 63) - 1],
                    [-9, 30, (1 << 31) - 1, 6, -(1 << 31), (1 << 31) - 1,
                     (1 << 31) - 1, (1 << 31) - 1],
                ),
            ]
            for morsel_index, (values64_list, values32_list) in enumerate(morsels):
                groups = (ctypes.c_int64 * 8)(0, 0, 1, 1, 2, 2, 3, 3)
                values64 = (ctypes.c_int64 * 8)(*values64_list)
                values32 = (ctypes.c_int32 * 8)(*values32_list)
                if morsel_index == 0:
                    status, error = self.update_state(
                        state, 0, groups, values64, 8
                    )
                    self.assertEqual(status, 0, error)
                    status, error = self.update_state(
                        state, 1, groups, values32, 8
                    )
                    self.assertEqual(status, 0, error)
                    continue

                batch = ctypes.c_void_p()
                try:
                    status, batch, error = self.create_batch(
                        8, device_index=device_index
                    )
                    self.assertEqual(status, 0, error)
                    status, group_slot, error = self.add_batch_column(
                        batch, groups, 2
                    )
                    self.assertEqual(status, 0, error)
                    status, values64_slot, error = self.add_batch_column(
                        batch, values64, 2
                    )
                    self.assertEqual(status, 0, error)
                    status, values32_slot, error = self.add_batch_column(
                        batch, values32, 1
                    )
                    self.assertEqual(status, 0, error)
                    for input_index, data_slot in (
                        (0, values64_slot),
                        (1, values32_slot),
                    ):
                        err = ctypes.create_string_buffer(ERROR_CAPACITY)
                        status = self.library.tqex_grouped_aggregate_state_update_batch(
                            state,
                            input_index,
                            batch,
                            group_slot,
                            data_slot,
                            err,
                            len(err),
                        )
                        self.assertEqual(
                            status,
                            0,
                            err.value.decode("utf-8", errors="replace"),
                        )
                finally:
                    if batch:
                        self.batch_library.tqex_batch_destroy(batch)

            status, full, error = self.finalize_state(state, len(specs) * group_count)
            self.assertEqual(status, 0, error)
            full_by_key = {
                (item.spec_index, item.group_index): item for item in full
            }
            expected64 = [4, 0, -1, -2]
            expected32 = [6, 0, -1, -2]
            expected_avg64 = [1.0, 0.0, -0.25, -0.5]
            expected_avg32 = [1.5, 0.0, -0.25, -0.5]
            for group_id in range(4):
                self.assertEqual(
                    decode_int128(full_by_key[(0, group_id)]),
                    expected64[group_id],
                )
                self.assertAlmostEqual(
                    full_by_key[(1, group_id)].double_value,
                    expected_avg64[group_id],
                )
                self.assertEqual(
                    decode_int128(full_by_key[(2, group_id)]),
                    expected32[group_id],
                )
                self.assertAlmostEqual(
                    full_by_key[(3, group_id)].double_value,
                    expected_avg32[group_id],
                )

            for spec_index in range(len(specs)):
                self.assertTrue(full_by_key[(spec_index, group_count - 1)].is_null)

            selected_ids = [3, 0, 2]
            status, selected, error = self.finalize_selected(
                state, selected_ids, len(specs)
            )
            self.assertEqual(status, 0, error)
            selected_by_key = {
                (item.spec_index, item.group_index): item for item in selected
            }
            for spec_index in range(len(specs)):
                for group_id in selected_ids:
                    actual = selected_by_key[(spec_index, group_id)]
                    expected = full_by_key[(spec_index, group_id)]
                    self.assertEqual(actual.is_null, expected.is_null)
                    self.assertEqual(actual.value_kind, expected.value_kind)
                    self.assertEqual(actual.int128_lower, expected.int128_lower)
                    self.assertEqual(actual.int128_upper, expected.int128_upper)
                    self.assertAlmostEqual(
                        actual.double_value, expected.double_value
                    )

            return [
                (
                    item.spec_index,
                    item.group_index,
                    item.value_kind,
                    item.int128_lower,
                    item.int128_upper,
                    item.double_value,
                )
                for item in full
            ]
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    def test_signed_int128_sum_avg_cross_morsel_cpu(self):
        self._run_signed_int128_sum_avg_cross_morsel(-1)

        source = SOURCE_FILE.read_text(encoding="utf-8")
        normalize = source[
            source.index("void NormalizeInt128Limbs") :
            source.index("void AddInt128Batch")
        ]
        self.assertIn("kInt128SignedTopMin", normalize)
        self.assertIn("kInt128SignedTopMax", normalize)
        self.assertNotIn("remainder(limbs[3]", normalize)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_signed_int128_sum_avg_cross_morsel_matches_cpu(self):
        self.assertEqual(
            self._run_signed_int128_sum_avg_cross_morsel(0),
            self._run_signed_int128_sum_avg_cross_morsel(-1),
        )

    def test_malformed_resident_slots_and_device_mismatch(self):
        specs = [GroupedAggregateSpec(3, 2, 0)]
        status, state, error = self.create_state(specs, group_count=1)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(1)
            self.assertEqual(status, 0, error)
            group_values = (ctypes.c_int64 * 1)(0)
            data_values = (ctypes.c_int64 * 1)(1)
            status, group_slot, error = self.add_batch_column(batch, group_values, 2)
            self.assertEqual(status, 0, error)
            status, data_slot, error = self.add_batch_column(batch, data_values, 2)
            self.assertEqual(status, 0, error)

            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 0, batch, 99, data_slot, err, len(err)
            )
            self.assertNotEqual(status, 0)
            self.assertIn("out of range", err.value.decode("utf-8", errors="replace"))

            if torch.cuda.is_available():
                cuda_status, cuda_state, cuda_error = self.create_state(specs, group_count=1, device_index=0)
                self.assertEqual(cuda_status, 0, cuda_error)
                try:
                    err2 = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_grouped_aggregate_state_update_batch(
                        cuda_state, 0, batch, group_slot, data_slot, err2, len(err2)
                    )
                    self.assertNotEqual(status, 0)
                    self.assertIn("device differs", err2.value.decode("utf-8", errors="replace"))
                finally:
                    self.library.tqex_grouped_aggregate_state_destroy(cuda_state)
        finally:
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_bounded_growth_and_filtered_topn_match_cpu(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(6, 2, 0),
        ]

        def run(device_index):
            status, state, error = self.create_bounded_state(
                specs, initial_capacity=0, max_groups=8, device_index=device_index
            )
            self.assertEqual(status, 0, error)
            try:
                groups_list = [0, 0, 1, 1, 2, 3]
                values_list = [10, 20, 5, 5, 99, 30]
                validity_list = [1, 1, 1, 1, 0, 1]
                groups = (ctypes.c_int64 * len(groups_list))(*groups_list)
                values = (ctypes.c_int64 * len(values_list))(*values_list)
                validity = (ctypes.c_uint8 * len(validity_list))(*validity_list)
                status, error = self.update_state(
                    state, -1, groups, None, len(groups_list)
                )
                self.assertEqual(status, 0, error)
                status, error = self.update_state(
                    state, 0, groups, values, len(groups_list), validity
                )
                self.assertEqual(status, 0, error)
                spec = GroupedFilteredTopNSpec(0, 1, 0, 1, 0, 4, 4, 0)
                status, selected, error = self.select_filtered_topn(state, spec)
                self.assertEqual(status, 0, error)
                status, finalized, error = self.finalize_selected(
                    state, selected, len(specs)
                )
                self.assertEqual(status, 0, error)
                return (
                    selected,
                    [
                        (
                            item.spec_index,
                            item.group_index,
                            item.is_null,
                            item.int64_value,
                            item.double_value,
                        )
                        for item in finalized
                    ],
                    self.library.tqex_grouped_aggregate_state_active_group_count(
                        state
                    ),
                    self.library.tqex_grouped_aggregate_state_allocated_group_capacity(
                        state
                    ),
                )
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(state)

        self.assertEqual(run(0), run(-1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_max_one_million_active_ten_thousand_stays_compact(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(6, 2, 0),
        ]

        def run(device_index):
            if device_index == 0:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(0)
            status, state, error = self.create_bounded_state(
                specs,
                initial_capacity=0,
                max_groups=1_000_000,
                device_index=device_index,
            )
            self.assertEqual(status, 0, error)
            try:
                status, error = self.reserve_state(state, 10_000)
                self.assertEqual(status, 0, error)
                group = (ctypes.c_int64 * 1)(9_999)
                value = (ctypes.c_int64 * 1)(17)
                self.assertEqual(
                    self.update_state(state, -1, group, None, 1)[0], 0
                )
                self.assertEqual(
                    self.update_state(state, 0, group, value, 1)[0], 0
                )
                spec = GroupedFilteredTopNSpec(
                    0, 1, 1, 0, 0, 10_000, 10, 0
                )
                status, selected, error = self.select_filtered_topn(state, spec)
                self.assertEqual(status, 0, error)
                result = (
                    selected,
                    self.library.tqex_grouped_aggregate_state_active_group_count(
                        state
                    ),
                    self.library.tqex_grouped_aggregate_state_allocated_group_capacity(
                        state
                    ),
                )
                if device_index == 0:
                    peak = torch.cuda.max_memory_allocated(0)
                    if peak > 0:
                        self.assertLess(peak, 64 * 1024 * 1024)
                        print(f"grouped_v5_cuda_peak_allocated_bytes={peak}")
                    else:
                        # The isolated ctypes library can use a separately linked
                        # LibTorch allocator whose counters are not visible to
                        # Python's torch.cuda memory_stats API.
                        print("grouped_v5_cuda_peak_allocated_bytes=unavailable")
                return result
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(state)

        self.assertEqual(run(0), run(-1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_resident_topn_and_selected_finalize_match_cpu(self):
        specs = [
            GroupedAggregateSpec(1, 2, -1),
            GroupedAggregateSpec(7, 2, 0),
            GroupedAggregateSpec(3, 2, 0),
        ]

        def run(device_index):
            status, state, error = self.create_state(
                specs, group_count=6, device_index=device_index
            )
            self.assertEqual(status, 0, error)
            try:
                groups = (ctypes.c_int64 * 12)(0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4)
                values = (ctypes.c_int64 * 12)(10, 10, 11, 12, 20, 20, 21, 30, 31, 40, 50, 50)
                status, error = self.update_state(state, -1, groups, None, 12)
                self.assertEqual(status, 0, error)
                status, error = self.update_state(state, 0, groups, values, 12)
                self.assertEqual(status, 0, error)
                status, selected_ids, error = self.select_topn(
                    state, GroupedTopNSpec(0, 1, 0, 6, 4, 1)
                )
                self.assertEqual(status, 0, error)
                status, selected, error = self.finalize_selected(
                    state, selected_ids, len(specs)
                )
                self.assertEqual(status, 0, error)
                packed = [
                    (
                        item.spec_index,
                        item.group_index,
                        item.is_null,
                        item.value_kind,
                        item.int64_value,
                        item.int128_lower,
                        item.int128_upper,
                    )
                    for item in selected
                ]
                return selected_ids, packed
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(state)

        self.assertEqual(run(0), run(-1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_backend_round_trip(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        specs = [
            GroupedAggregateSpec(1, 1, -1),
            GroupedAggregateSpec(3, 2, 0),
            GroupedAggregateSpec(4, 2, 0),
        ]
        status, state, error = self.create_state(specs, group_count=3, device_index=0)
        self.assertEqual(status, 0, error)
        try:
            group_ids = (ctypes.c_int64 * 4)(0, 1, 0, 2)
            values = (ctypes.c_int64 * 4)(1, 2, 3, 4)
            status, error = self.update_state(state, -1, group_ids, None, 4)
            self.assertEqual(status, 0, error)
            status, error = self.update_state(state, 0, group_ids, values, 4)
            self.assertEqual(status, 0, error)
            status, results, error = self.finalize_state(state, len(specs) * 3)
            self.assertEqual(status, 0, error)
            by_key = {(result.spec_index, result.group_index): result for result in results}
            self.assertEqual(by_key[(0, 0)].int64_value, 2)
            self.assertEqual(by_key[(0, 1)].int64_value, 1)
            self.assertEqual(by_key[(0, 2)].int64_value, 1)
            self.assertEqual(decode_int128(by_key[(1, 0)]), 4)
            self.assertEqual(decode_int128(by_key[(1, 1)]), 2)
            self.assertEqual(decode_int128(by_key[(1, 2)]), 4)
            self.assertEqual(by_key[(2, 0)].int64_value, 1)
            self.assertEqual(by_key[(2, 1)].is_null, 0)
        finally:
            self.library.tqex_grouped_aggregate_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_count_distinct_round_trip(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        specs = [
            GroupedAggregateSpec(7, 2, 0),
            GroupedAggregateSpec(7, 1, 1),
        ]
        status, state, error = self.create_state(specs, group_count=3, device_index=0)
        self.assertEqual(status, 0, error)
        batch = ctypes.c_void_p()
        filter_state = ctypes.c_void_p()
        try:
            status, batch, error = self.create_batch(4, device_index=0)
            self.assertEqual(status, 0, error)
            groups = (ctypes.c_int64 * 4)(0, 0, 1, 1)
            int64_values = (ctypes.c_int64 * 4)(10, 11, 12, 13)
            int64_validity = (ctypes.c_uint8 * 4)(1, 0, 1, 1)
            int32_values = (ctypes.c_int32 * 4)(5, 6, 7, 8)
            int32_validity = (ctypes.c_uint8 * 4)(1, 1, 1, 0)
            status, group_slot, error = self.add_batch_column(batch, groups, 2)
            self.assertEqual(status, 0, error)
            status, int64_slot, error = self.add_batch_column(batch, int64_values, 2, validity=int64_validity)
            self.assertEqual(status, 0, error)
            status, int32_slot, error = self.add_batch_column(batch, int32_values, 1, validity=int32_validity)
            self.assertEqual(status, 0, error)

            group_filter = ctypes.c_int64(0)
            clauses = [
                FilterClause(
                    1,
                    0,
                    FILTER_COMPARE_EQ,
                    2,
                    ctypes.cast(ctypes.pointer(group_filter), ctypes.c_void_p),
                    None,
                    0,
                    -1,
                    -1,
                )
            ]
            status, filter_state, error = self.create_filter_state(clauses, device_index=0)
            self.assertEqual(status, 0, error)
            status, error = self.evaluate_batch_selection(filter_state, batch, [group_slot])
            self.assertEqual(status, 0, error)

            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 0, batch, group_slot, int64_slot, err, len(err)
            )
            self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))
            err = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_aggregate_state_update_batch(
                state, 1, batch, group_slot, int32_slot, err, len(err)
            )
            self.assertEqual(status, 0, err.value.decode("utf-8", errors="replace"))

            status, results, error = self.finalize_state(state, len(specs) * 3)
            self.assertEqual(status, 0, error)
            by_key = {(result.spec_index, result.group_index): result for result in results}
            self.assertEqual(by_key[(0, 0)].int64_value, 1)
            self.assertEqual(by_key[(0, 1)].int64_value, 0)
            self.assertEqual(by_key[(0, 2)].int64_value, 0)
            self.assertEqual(by_key[(1, 0)].int64_value, 2)
            self.assertEqual(by_key[(1, 1)].int64_value, 0)
            self.assertEqual(by_key[(1, 2)].int64_value, 0)
        finally:
            if filter_state:
                self.batch_library.tqex_filter_state_destroy(filter_state)
            if batch:
                self.batch_library.tqex_batch_destroy(batch)
            self.library.tqex_grouped_aggregate_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_count_distinct_lsm_many_morsels_matches_cpu(self):
        def run(device_index):
            specs = [
                GroupedAggregateSpec(7, 2, 0),
                GroupedAggregateSpec(7, 1, 1),
            ]
            status, state, error = self.create_bounded_state(
                specs,
                initial_capacity=2,
                max_groups=16,
                device_index=device_index,
            )
            self.assertEqual(status, 0, error)
            try:
                for morsel in range(19):
                    groups = (ctypes.c_int64 * 8)(0, 0, 1, 1, 2, 2, 2, 0)
                    values64 = (ctypes.c_int64 * 8)(
                        -(1 << 63),
                        morsel,
                        (1 << 63) - 1,
                        morsel % 4,
                        -morsel,
                        -morsel,
                        99,
                        morsel,
                    )
                    values32 = (ctypes.c_int32 * 8)(
                        -(1 << 31),
                        morsel,
                        (1 << 31) - 1,
                        morsel % 3,
                        -morsel,
                        -morsel,
                        17,
                        morsel,
                    )
                    validity64 = (ctypes.c_uint8 * 8)(1, 1, 1, 1, 1, 0, 1, 1)
                    validity32 = (ctypes.c_uint8 * 8)(1, 1, 1, 0, 1, 1, 1, 1)
                    self.assertEqual(
                        self.update_state(
                            state,
                            0,
                            groups,
                            values64,
                            8,
                            validity=validity64,
                        )[0],
                        0,
                    )
                    self.assertEqual(
                        self.update_state(
                            state,
                            1,
                            groups,
                            values32,
                            8,
                            validity=validity32,
                        )[0],
                        0,
                    )
                    if morsel == 8:
                        status, cached, error = self.finalize_selected(
                            state, [0, 1, 2], len(specs)
                        )
                        self.assertEqual(status, 0, error)
                        self.assertTrue(cached)

                status, error = self.reserve_state(state, 8)
                self.assertEqual(status, 0, error)
                group7 = (ctypes.c_int64 * 3)(7, 7, 7)
                values64 = (ctypes.c_int64 * 3)(-7, -7, 7)
                values32 = (ctypes.c_int32 * 3)(-7, 7, 7)
                self.assertEqual(
                    self.update_state(state, 0, group7, values64, 3)[0], 0
                )
                self.assertEqual(
                    self.update_state(state, 1, group7, values32, 3)[0], 0
                )
                status, results, error = self.finalize_selected(
                    state, [0, 1, 2, 7], len(specs)
                )
                self.assertEqual(status, 0, error)
                return [
                    (item.spec_index, item.group_index, item.int64_value)
                    for item in results
                ]
            finally:
                self.library.tqex_grouped_aggregate_state_destroy(state)

        cpu_results = run(-1)
        cuda_results = run(0)
        self.assertEqual(cuda_results, cpu_results)
        self.assertEqual(
            cpu_results,
            [
                (0, 0, 20),
                (0, 1, 5),
                (0, 2, 20),
                (0, 7, 2),
                (1, 0, 20),
                (1, 1, 1),
                (1, 2, 20),
                (1, 7, 2),
            ],
        )
