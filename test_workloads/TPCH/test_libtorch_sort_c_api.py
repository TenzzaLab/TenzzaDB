import ctypes
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SORT_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_sort_c_api.cpp"
FILTER_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_filter_c_api.cpp"
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
STRING_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_c_api.cpp"
STRING_DICTIONARY_SOURCE = (
    PROJECT_ROOT / "native" / "src" / "tqex_string_dictionary_c_api.cpp"
)
STRING_TCR_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_tcr_internal.cpp"
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class SortKeySpec(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("values", ctypes.c_void_p),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
    ]


class ResidentSortKeySpec(ctypes.Structure):
    _fields_ = [
        ("slot", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
    ]


class RowTopNColumnSpec(ctypes.Structure):
    _fields_ = [("slot", ctypes.c_int32), ("scalar_type", ctypes.c_int32)]


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class RowTopNOutputColumn(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("values", ctypes.c_void_p),
        ("values_capacity", ctypes.c_int64),
        ("string_offsets", ctypes.POINTER(ctypes.c_int64)),
        ("string_offsets_capacity", ctypes.c_int64),
        ("string_bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("string_bytes_capacity", ctypes.c_int64),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
        ("validity_capacity", ctypes.c_int64),
        ("required_string_bytes", ctypes.c_int64),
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
    output = Path(tempfile.gettempdir()) / "libtqex_sort_c_api_v7.so"
    sources = [
        BATCH_SOURCE,
        FILTER_SOURCE,
        SORT_SOURCE,
        STRING_SOURCE,
        STRING_DICTIONARY_SOURCE,
        STRING_TCR_SOURCE,
    ]
    if output.is_file() and output.stat().st_mtime >= max(
        source.stat().st_mtime for source in sources
    ):
        return output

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
        *map(str, sources),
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
            "failed to build temp sort library\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return output


class SortCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY)).resolve()
        try:
            library = ctypes.CDLL(str(path))
            library.tqex_sort_c_api_version.restype = ctypes.c_uint32
            if library.tqex_sort_c_api_version() != 7:
                raise AttributeError("sort ABI version mismatch")
            getattr(library, "tqex_sort_row_indices_batch")
            getattr(library, "tqex_sort_bounded_row_indices_batch")
        except (OSError, AttributeError):
            if os.environ.get("TQEX_TEST_LIBTORCH_REQUIRED") == "1" and not SORT_SOURCE.is_file():
                raise AssertionError(f"Sort source is missing: {SORT_SOURCE}")
            path = _build_temp_library()
            library = ctypes.CDLL(str(path))
        cls.library = library
        cls.library.tqex_sort_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_sort_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_sort_backend_available.restype = ctypes.c_int32
        cls.library.tqex_sort_row_indices.argtypes = [
            ctypes.POINTER(SortKeySpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_sort_row_indices.restype = ctypes.c_int32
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
        cls.library.tqex_batch_attach_dictionary_domain.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
        cls.library.tqex_string_dictionary_state_create_bounded.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_create_bounded.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_update_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_finalize.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p, ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_attach_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_attach_batch.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_destroy.argtypes = [ctypes.c_void_p]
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
        cls.library.tqex_sort_row_indices_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ResidentSortKeySpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_sort_row_indices_batch.restype = ctypes.c_int32
        cls.library.tqex_sort_bounded_row_indices_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ResidentSortKeySpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_sort_bounded_row_indices_batch.restype = ctypes.c_int32
        cls.library.tqex_row_topn_state_create.argtypes = [
            ctypes.POINTER(ResidentSortKeySpec), ctypes.c_int64,
            ctypes.POINTER(RowTopNColumnSpec), ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_row_topn_state_create.restype = ctypes.c_int32
        cls.library.tqex_row_topn_state_bind_dictionary.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        cls.library.tqex_row_topn_state_bind_dictionary.restype = ctypes.c_int32
        cls.library.tqex_row_topn_state_update.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        ]
        cls.library.tqex_row_topn_state_update.restype = ctypes.c_int32
        cls.library.tqex_row_topn_state_finalize.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(RowTopNOutputColumn), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_size_t,
        ]
        cls.library.tqex_row_topn_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_row_topn_state_destroy.argtypes = [ctypes.c_void_p]

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.library.tqex_sort_backend_available(device_index, error, len(error))
        return available == 1, error.value.decode("utf-8", errors="replace")

    def sort_rows(
        self,
        specs,
        row_count,
        limit=-1,
        offset=0,
        device_index=-1,
        capacity=None,
    ):
        if capacity is None:
            capacity = row_count if limit < 0 else min(row_count, limit)
        key_array = (SortKeySpec * len(specs))(*specs) if specs else None
        row_indices = (ctypes.c_int64 * max(0, capacity))()
        row_indices_count = ctypes.c_int64()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_sort_row_indices(
            key_array,
            len(specs),
            row_count,
            limit,
            offset,
            device_index,
            row_indices,
            max(0, capacity),
            ctypes.byref(row_indices_count),
            error,
            len(error),
        )
        return status, list(row_indices)[: row_indices_count.value], row_indices_count.value, error.value.decode(
            "utf-8", errors="replace"
        )

    def make_key(self, scalar_type, values, descending=False, nulls_first=False, validity=None):
        value_ptr = ctypes.cast(values, ctypes.c_void_p) if values is not None else None
        validity_ptr = (
            ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
        )
        return SortKeySpec(
            scalar_type,
            int(descending),
            int(nulls_first),
            value_ptr,
            validity_ptr,
        )

    def make_resident_key(self, slot, scalar_type, descending=False, nulls_first=False):
        return ResidentSortKeySpec(slot, scalar_type, int(descending), int(nulls_first))

    def create_batch(self, row_count, device_index=-1):
        batch = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(row_count, device_index, ctypes.byref(batch), error, len(error))
        self.assertEqual(status, 0, error.value.decode())
        return batch

    def add_column(self, batch, values, scalar_type, validity=None):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        validity_ptr = (
            ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
        )
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(values, ctypes.c_void_p) if values is not None else None,
            scalar_type,
            validity_ptr,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return slot.value

    def add_string_column(self, batch, values, legacy_codes=None):
        offsets = [0]
        byte_values = []
        validity_values = []
        for value in values:
            if value is None:
                validity_values.append(0)
                offsets.append(offsets[-1])
                continue
            validity_values.append(1)
            encoded = value.encode("utf-8") if isinstance(value, str) else bytes(value)
            byte_values.extend(encoded)
            offsets.append(offsets[-1] + len(encoded))

        offsets_array = (ctypes.c_int64 * len(offsets))(*offsets)
        bytes_array = (
            (ctypes.c_uint8 * len(byte_values))(*byte_values) if byte_values else None
        )
        validity_array = (
            (ctypes.c_uint8 * len(validity_values))(*validity_values)
            if any(v == 0 for v in validity_values)
            else None
        )

        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_string_column(
            batch,
            offsets_array,
            bytes_array,
            len(byte_values),
            validity_array,
            (
                (ctypes.c_int32 * len(legacy_codes))(*legacy_codes)
                if legacy_codes is not None
                else None
            ),
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return slot.value

    def attach_dictionary_domain(
        self, batch, slot, codes, domain_id, cardinality, semantics=2
    ):
        status, error = self.try_attach_dictionary_domain(
            batch, slot, codes, domain_id, cardinality, semantics
        )
        self.assertEqual(status, 0, error)

    def try_attach_dictionary_domain(
        self, batch, slot, codes, domain_id, cardinality, semantics=2
    ):
        code_values = (ctypes.c_int32 * len(codes))(*codes)
        domain = DictionaryDomain(domain_id, cardinality, semantics)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_attach_dictionary_domain(
            batch,
            slot,
            code_values,
            len(codes),
            ctypes.byref(domain),
            error,
            len(error),
        )
        return status, error.value.decode("utf-8", errors="replace")

    def build_string_dictionary(self, values, device_index=-1):
        dictionary = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        byte_count = sum(
            len(value.encode("utf-8") if isinstance(value, str) else bytes(value))
            for value in values if value is not None
        )
        status = self.library.tqex_string_dictionary_state_create_bounded(
            len(values), len(values), max(1, byte_count),
            max(1 << 27, len(values) * 8192),
            device_index, ctypes.byref(dictionary), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        batch = self.create_batch(len(values), device_index)
        try:
            row_ids = (ctypes.c_int64 * len(values))(*range(len(values)))
            row_id_slot = self.add_column(batch, row_ids, 2)
            string_slot = self.add_string_column(batch, values)
            status = self.library.tqex_string_dictionary_state_update_batch(
                dictionary, batch, row_id_slot, string_slot, error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            status = self.library.tqex_string_dictionary_state_finalize(
                dictionary, len(values), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
        except Exception:
            self.library.tqex_string_dictionary_state_destroy(dictionary)
            raise
        finally:
            self.library.tqex_batch_destroy(batch)
        return dictionary

    def attach_string_dictionary(
        self, dictionary, batch, row_id_slot, string_slot
    ):
        attached_bytes = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_dictionary_state_attach_batch(
            dictionary, batch, row_id_slot, string_slot, 1 << 30,
            ctypes.byref(attached_bytes), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())

    def bind_row_topn_dictionary(self, state, slot, dictionary):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_bind_dictionary(
            state, slot, dictionary, error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())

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

    def sort_batch_rows(
        self,
        batch,
        resident_specs,
        limit=-1,
        offset=0,
        capacity=None,
    ):
        if capacity is None:
            capacity = 32
        key_array = (
            (ResidentSortKeySpec * len(resident_specs))(*resident_specs) if resident_specs else None
        )
        row_indices = (ctypes.c_int64 * max(0, capacity))()
        row_indices_count = ctypes.c_int64()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_sort_row_indices_batch(
            batch,
            key_array,
            len(resident_specs),
            limit,
            offset,
            row_indices,
            max(0, capacity),
            ctypes.byref(row_indices_count),
            error,
            len(error),
        )
        return status, list(row_indices)[: row_indices_count.value], row_indices_count.value, error.value.decode(
            "utf-8", errors="replace"
        )

    def bounded_sort_batch_rows(
        self,
        batch,
        resident_specs,
        limit,
        offset=0,
        capacity=None,
    ):
        if capacity is None:
            capacity = max(0, limit)
        key_array = (
            (ResidentSortKeySpec * len(resident_specs))(*resident_specs)
            if resident_specs
            else None
        )
        row_indices = (ctypes.c_int64 * max(0, capacity))()
        row_indices_count = ctypes.c_int64()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_sort_bounded_row_indices_batch(
            batch,
            key_array,
            len(resident_specs),
            limit,
            offset,
            row_indices,
            max(0, capacity),
            ctypes.byref(row_indices_count),
            error,
            len(error),
        )
        return status, list(row_indices)[: row_indices_count.value], row_indices_count.value, error.value.decode(
            "utf-8", errors="replace"
        )

    def exercise_persistent_row_topn(self, device_index):
        keys = (ResidentSortKeySpec * 2)(
            self.make_resident_key(0, 2, descending=True, nulls_first=False),
            self.make_resident_key(1, 5, descending=False, nulls_first=False),
        )
        payloads = (RowTopNColumnSpec * 2)(
            RowTopNColumnSpec(2, 2), RowTopNColumnSpec(3, 5)
        )
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            keys, 2, payloads, 2, 3, 1, 10, 1 << 20, device_index,
            ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            batches = [
                ([50, 70, 70], ["b", "c", "a"], [1, 2, 3], ["p1", "p2", "p3"], None),
                ([80, 70, 0], ["z", "b", "x"], [4, 5, 6], ["p4", "p5", "p6"], [1, 1, 0]),
            ]
            for numeric_key, string_key, ids, labels, validity in batches:
                batch = self.create_batch(len(ids), device_index)
                try:
                    key_values = (ctypes.c_int64 * len(ids))(*numeric_key)
                    key_validity = (
                        (ctypes.c_uint8 * len(ids))(*validity) if validity else None
                    )
                    id_values = (ctypes.c_int64 * len(ids))(*ids)
                    self.assertEqual(self.add_column(batch, key_values, 2, key_validity), 0)
                    self.assertEqual(self.add_string_column(batch, string_key), 1)
                    self.assertEqual(self.add_column(batch, id_values, 2), 2)
                    self.assertEqual(self.add_string_column(batch, labels), 3)
                    error.value = b""
                    status = self.library.tqex_row_topn_state_update(
                        state, batch, error, len(error)
                    )
                    self.assertEqual(status, 0, error.value.decode())
                finally:
                    self.library.tqex_batch_destroy(batch)

            sizing = (RowTopNOutputColumn * 2)(
                RowTopNOutputColumn(2, None, 0, None, 0, None, 0, None, 0, 0),
                RowTopNOutputColumn(5, None, 0, None, 0, None, 0, None, 0, 0),
            )
            row_count = ctypes.c_int64()
            status = self.library.tqex_row_topn_state_finalize(
                state, sizing, 2, ctypes.byref(row_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(row_count.value, 3)
            ids = (ctypes.c_int64 * 3)()
            id_validity = (ctypes.c_uint8 * 3)()
            offsets = (ctypes.c_int64 * 4)()
            string_bytes = (ctypes.c_uint8 * sizing[1].required_string_bytes)()
            string_validity = (ctypes.c_uint8 * 3)()
            outputs = (RowTopNOutputColumn * 2)(
                RowTopNOutputColumn(
                    2, ctypes.cast(ids, ctypes.c_void_p), 3, None, 0, None, 0,
                    id_validity, 3, 0
                ),
                RowTopNOutputColumn(
                    5, None, 0, offsets, 4, string_bytes,
                    len(string_bytes), string_validity, 3, 0
                ),
            )
            status = self.library.tqex_row_topn_state_finalize(
                state, outputs, 2, ctypes.byref(row_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(list(ids), [3, 5, 2])
            packed = bytes(string_bytes)
            labels = [
                packed[offsets[i] : offsets[i + 1]].decode("utf-8")
                for i in range(3)
            ]
            self.assertEqual(labels, ["p3", "p5", "p2"])
            self.assertEqual(list(id_validity), [1, 1, 1])
            self.assertEqual(list(string_validity), [1, 1, 1])
        finally:
            self.library.tqex_row_topn_state_destroy(state)

    def exercise_persistent_first_window(self, device_index):
        # Finalize before and after a second morsel to verify that the first
        # retained window owns its data and preserves the offset and stable ties.
        batches = [
            [(2, 3), (None, 1), (1, 2), (1, 2), (2, None), (0, 1)],
            [(1, 2), (None, 0), (0, 2), (2, None)],
        ]
        for descending in (False, True):
            for nulls_first in (False, True):
                with self.subTest(device=device_index, descending=descending,
                                  nulls_first=nulls_first):
                    keys = (ResidentSortKeySpec * 2)(
                        ResidentSortKeySpec(0, 2, descending, nulls_first),
                        ResidentSortKeySpec(1, 2, not descending, not nulls_first),
                    )
                    payload = RowTopNColumnSpec(2, 2)
                    state = ctypes.c_void_p()
                    error = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_row_topn_state_create(
                        keys, 2, ctypes.byref(payload), 1, 3, 1, 6, 4096,
                        device_index, ctypes.byref(state), error, len(error)
                    )
                    self.assertEqual(status, 0, error.value.decode())
                    seen = []

                    def rank(value, reverse, null_first):
                        return (int(not null_first), 0) if value is None else (
                            int(null_first), -value if reverse else value
                        )

                    try:
                        for entries in batches:
                            first_row = len(seen)
                            seen.extend(entries)
                            batch = self.create_batch(len(entries), device_index)
                            try:
                                for column in range(2):
                                    values = (ctypes.c_int64 * len(entries))(
                                        *[row[column] if row[column] is not None else
                                          (1 << 63) - 1 - first_row - index
                                          for index, row in enumerate(entries)]
                                    )
                                    valid = (ctypes.c_uint8 * len(entries))(
                                        *[row[column] is not None for row in entries]
                                    )
                                    self.assertEqual(
                                        self.add_column(batch, values, 2, valid), column
                                    )
                                ids = (ctypes.c_int64 * len(entries))(
                                    *range(first_row, len(seen))
                                )
                                self.assertEqual(self.add_column(batch, ids, 2), 2)
                                status = self.library.tqex_row_topn_state_update(
                                    state, batch, error, len(error)
                                )
                                self.assertEqual(status, 0, error.value.decode())
                            finally:
                                self.library.tqex_batch_destroy(batch)

                            rows = (ctypes.c_int64 * 3)()
                            valid = (ctypes.c_uint8 * 3)()
                            output = RowTopNOutputColumn(
                                2, ctypes.cast(rows, ctypes.c_void_p), 3,
                                None, 0, None, 0, valid, 3, 0
                            )
                            count = ctypes.c_int64(-1)
                            status = self.library.tqex_row_topn_state_finalize(
                                state, ctypes.byref(output), 1,
                                ctypes.byref(count), error, len(error)
                            )
                            self.assertEqual(status, 0, error.value.decode())
                            expected = sorted(
                                range(len(seen)),
                                key=lambda row: (
                                    rank(seen[row][0], descending, nulls_first),
                                    rank(seen[row][1], not descending, not nulls_first),
                                ),
                            )[1:4]
                            self.assertEqual(count.value, 3)
                            self.assertEqual(list(rows), expected)
                            self.assertEqual(list(valid), [1, 1, 1])
                    finally:
                        self.library.tqex_row_topn_state_destroy(state)

    def exercise_persistent_row_topn_full_window(self, device_index):
        row_count = 186
        key_values = [((row * 37) % 29) - 14 for row in range(row_count)]
        expected = sorted(range(row_count), key=lambda row: (key_values[row], row))
        key = ResidentSortKeySpec(0, 2, 0, 0)
        payload = RowTopNColumnSpec(1, 2)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            row_count, 0, 93, 1 << 22, device_index,
            ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            for start in (0, 93):
                batch = self.create_batch(93, device_index)
                try:
                    keys = (ctypes.c_int64 * 93)(*key_values[start : start + 93])
                    rows = (ctypes.c_int64 * 93)(*range(start, start + 93))
                    self.assertEqual(self.add_column(batch, keys, 2), 0)
                    self.assertEqual(self.add_column(batch, rows, 2), 1)
                    status = self.library.tqex_row_topn_state_update(
                        state, batch, error, len(error)
                    )
                    self.assertEqual(status, 0, error.value.decode())
                finally:
                    self.library.tqex_batch_destroy(batch)

            sizing = RowTopNOutputColumn(
                2, None, 0, None, 0, None, 0, None, 0, 0
            )
            result_count = ctypes.c_int64(-1)
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(sizing), 1,
                ctypes.byref(result_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(result_count.value, row_count)
            rows = (ctypes.c_int64 * row_count)()
            validity = (ctypes.c_uint8 * row_count)()
            output = RowTopNOutputColumn(
                2, ctypes.cast(rows, ctypes.c_void_p), row_count,
                None, 0, None, 0, validity, row_count, 0
            )
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(output), 1,
                ctypes.byref(result_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(list(validity), [1] * row_count)
            result = list(rows)
            self.assertEqual(result, expected)
            return result
        finally:
            self.library.tqex_row_topn_state_destroy(state)

    def exercise_persistent_string_topn_two_morsels(self, device_index):
        batches = [
            [b"z", b"shared-prefix-b", b"alpha", b"\xff", None],
            [b"beta", b"shared-prefix-a", b"a\x00b", b"a\x00a", b"alpha"],
        ]
        key = ResidentSortKeySpec(0, 5, 0, 0)
        payload = RowTopNColumnSpec(0, 5)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key),
            1,
            ctypes.byref(payload),
            1,
            4,
            1,
            5,
            1 << 20,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            for values in batches:
                batch = self.create_batch(len(values), device_index)
                try:
                    self.assertEqual(self.add_string_column(batch, values), 0)
                    status = self.library.tqex_row_topn_state_update(
                        state, batch, error, len(error)
                    )
                    self.assertEqual(status, 0, error.value.decode())
                finally:
                    self.library.tqex_batch_destroy(batch)

            sizing = RowTopNOutputColumn(
                5, None, 0, None, 0, None, 0, None, 0, 0
            )
            row_count = ctypes.c_int64(-1)
            status = self.library.tqex_row_topn_state_finalize(
                state,
                ctypes.byref(sizing),
                1,
                ctypes.byref(row_count),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(row_count.value, 4)
            offsets = (ctypes.c_int64 * 5)()
            packed = (ctypes.c_uint8 * sizing.required_string_bytes)()
            validity = (ctypes.c_uint8 * 4)()
            output = RowTopNOutputColumn(
                5,
                None,
                0,
                offsets,
                5,
                packed,
                len(packed),
                validity,
                4,
                0,
            )
            status = self.library.tqex_row_topn_state_finalize(
                state,
                ctypes.byref(output),
                1,
                ctypes.byref(row_count),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode())
            data = bytes(packed)
            values = [
                data[offsets[index] : offsets[index + 1]]
                for index in range(row_count.value)
            ]
            self.assertEqual(list(validity), [1, 1, 1, 1])
            self.assertEqual(values, [b"a\x00b", b"alpha", b"alpha", b"beta"])
            return values
        finally:
            self.library.tqex_row_topn_state_destroy(state)

    def exercise_persistent_dictionary_string_topn(
        self, device_index, descending, nulls_first, offset
    ):
        batches = [
            ([b"beta", b"alpha", None, b"alpha"], [2, 1, 0, 1], [0, 1, 2, 3]),
            ([b"gamma", b"a\x00b", None, b"alpha"], [3, 0, 0, 1], [4, 5, 6, 7]),
        ]
        key = ResidentSortKeySpec(0, 5, int(descending), int(nulls_first))
        payloads = (RowTopNColumnSpec * 2)(
            RowTopNColumnSpec(0, 5), RowTopNColumnSpec(1, 2)
        )
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, payloads, 2, 4, offset, 8,
            1 << 20, device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            for values, codes, row_ids in batches:
                batch = self.create_batch(len(values), device_index)
                try:
                    slot = self.add_string_column(batch, values)
                    self.assertEqual(slot, 0)
                    self.attach_dictionary_domain(batch, slot, codes, 701, 4)
                    id_values = (ctypes.c_int64 * len(row_ids))(*row_ids)
                    self.assertEqual(self.add_column(batch, id_values, 2), 1)
                    status = self.library.tqex_row_topn_state_update(
                        state, batch, error, len(error)
                    )
                    self.assertEqual(status, 0, error.value.decode())
                finally:
                    self.library.tqex_batch_destroy(batch)

            all_rows = [
                (b"beta", 2, 0, True),
                (b"alpha", 1, 1, True),
                (None, 0, 2, False),
                (b"alpha", 1, 3, True),
                (b"gamma", 3, 4, True),
                (b"a\x00b", 0, 5, True),
                (None, 0, 6, False),
                (b"alpha", 1, 7, True),
            ]
            expected = sorted(
                all_rows,
                key=lambda row: (
                    0 if (not row[3] and nulls_first) else
                    2 if (not row[3] and not nulls_first) else 1,
                    -row[1] if descending else row[1],
                    row[2],
                ),
            )[offset : offset + 4]

            sizing = (RowTopNOutputColumn * 2)(
                RowTopNOutputColumn(5, None, 0, None, 0, None, 0, None, 0, 0),
                RowTopNOutputColumn(2, None, 0, None, 0, None, 0, None, 0, 0),
            )
            row_count = ctypes.c_int64(-1)
            status = self.library.tqex_row_topn_state_finalize(
                state, sizing, 2, ctypes.byref(row_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            offsets = (ctypes.c_int64 * (row_count.value + 1))()
            packed = (ctypes.c_uint8 * sizing[0].required_string_bytes)()
            string_validity = (ctypes.c_uint8 * row_count.value)()
            row_ids = (ctypes.c_int64 * row_count.value)()
            id_validity = (ctypes.c_uint8 * row_count.value)()
            outputs = (RowTopNOutputColumn * 2)(
                RowTopNOutputColumn(
                    5, None, 0, offsets, row_count.value + 1, packed,
                    len(packed), string_validity, row_count.value, 0
                ),
                RowTopNOutputColumn(
                    2, ctypes.cast(row_ids, ctypes.c_void_p), row_count.value,
                    None, 0, None, 0, id_validity, row_count.value, 0
                ),
            )
            status = self.library.tqex_row_topn_state_finalize(
                state, outputs, 2, ctypes.byref(row_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            data = bytes(packed)
            actual_values = [
                None if not string_validity[index] else
                data[offsets[index] : offsets[index + 1]]
                for index in range(row_count.value)
            ]
            self.assertEqual(actual_values, [row[0] for row in expected])
            self.assertEqual(list(row_ids), [row[2] for row in expected])
            return actual_values, list(row_ids)
        finally:
            self.library.tqex_row_topn_state_destroy(state)

    def exercise_persistent_dictionary_raw_hint_fallback(self, device_index):
        key = ResidentSortKeySpec(0, 5, 0, 0)
        payload = RowTopNColumnSpec(1, 2)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            3, 0, 4, 1 << 20, device_index,
            ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            batches = [
                ([b"z", b"a"], [0, 3], [0, 1], False),
                ([b"m", b"b"], [0, 3], [2, 3], True),
            ]
            for values, codes, row_ids, authoritative in batches:
                batch = self.create_batch(2, device_index)
                try:
                    slot = self.add_string_column(
                        batch,
                        values,
                        legacy_codes=None if authoritative else codes,
                    )
                    self.assertEqual(slot, 0)
                    if authoritative:
                        self.attach_dictionary_domain(
                            batch, slot, codes, 911, 4
                        )
                    ids = (ctypes.c_int64 * 2)(*row_ids)
                    self.assertEqual(self.add_column(batch, ids, 2), 1)
                    status = self.library.tqex_row_topn_state_update(
                        state, batch, error, len(error)
                    )
                    self.assertEqual(status, 0, error.value.decode())
                finally:
                    self.library.tqex_batch_destroy(batch)
            sizing = RowTopNOutputColumn(
                2, None, 0, None, 0, None, 0, None, 0, 0
            )
            row_count = ctypes.c_int64()
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(sizing), 1,
                ctypes.byref(row_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            ids = (ctypes.c_int64 * row_count.value)()
            validity = (ctypes.c_uint8 * row_count.value)()
            output = RowTopNOutputColumn(
                2, ctypes.cast(ids, ctypes.c_void_p), row_count.value,
                None, 0, None, 0, validity, row_count.value, 0
            )
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(output), 1,
                ctypes.byref(row_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(list(ids), [1, 3, 2])
            return list(ids)
        finally:
            self.library.tqex_row_topn_state_destroy(state)

    def exercise_bound_dictionary_q26_q27_topn(
        self, device_index, q27, descending=False, nulls_first=False,
        apply_selection=True,
    ):
        phrases = [
            b"z", b"alpha", b"beta", None, b"alpha", b"",
            b"gamma", b"a\x00b", b"beta", b"delta", None, b"alpha",
        ]
        event_times = [4, 1, 1, 0, 2, 3, 1, 1, 1, 0, 0, 1]
        selected = (
            [
                index for index, phrase in enumerate(phrases)
                if phrase is not None and phrase != b""
            ]
            if apply_selection else list(range(len(phrases)))
        )
        def string_order(indices):
            valid = [index for index in indices if phrases[index] is not None]
            nulls = [index for index in indices if phrases[index] is None]
            valid.sort(
                key=lambda index: phrases[index], reverse=descending
            )
            return (nulls + valid) if nulls_first else (valid + nulls)
        if q27:
            ordered = []
            for event_time in sorted({event_times[index] for index in selected}):
                ordered.extend(string_order([
                    index for index in selected
                    if event_times[index] == event_time
                ]))
        else:
            ordered = string_order(selected)
        expected = [phrases[index] for index in ordered[1:4]]

        dictionary = self.build_string_dictionary(phrases, device_index)
        keys = (
            (ResidentSortKeySpec * 2)(
                self.make_resident_key(0, 2),
                self.make_resident_key(
                    1, 5, descending=descending, nulls_first=nulls_first
                ),
            )
            if q27
            else (ResidentSortKeySpec * 1)(
                self.make_resident_key(
                    1, 5, descending=descending, nulls_first=nulls_first
                )
            )
        )
        payload = RowTopNColumnSpec(1, 5)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            keys, len(keys), ctypes.byref(payload), 1,
            3, 1, 6, 128 if q27 else 64, device_index,
            ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        filter_state = None
        try:
            self.bind_row_topn_dictionary(state, 1, dictionary)
            threshold = ctypes.c_int64(0)
            filter_state = self.create_filter_state(
                [
                    FilterClause(
                        1, 0, 5, 2,
                        ctypes.cast(ctypes.pointer(threshold), ctypes.c_void_p),
                        None, 0, -1, -1,
                    )
                ],
                device_index=device_index,
            )
            for start in (0, 6):
                batch = self.create_batch(6, device_index)
                try:
                    times = (ctypes.c_int64 * 6)(
                        *event_times[start : start + 6]
                    )
                    row_ids = (ctypes.c_int64 * 6)(*range(start, start + 6))
                    flags = (ctypes.c_int64 * 6)(
                        *[
                            int(phrases[index] is not None and phrases[index] != b"")
                            for index in range(start, start + 6)
                        ]
                    )
                    self.assertEqual(self.add_column(batch, times, 2), 0)
                    self.assertEqual(
                        self.add_string_column(batch, phrases[start : start + 6]),
                        1,
                    )
                    self.assertEqual(self.add_column(batch, row_ids, 2), 2)
                    flag_slot = self.add_column(batch, flags, 2)
                    self.attach_string_dictionary(
                        dictionary, batch, 2, 1
                    )
                    if apply_selection:
                        self.apply_filter(filter_state, batch, [flag_slot])
                    status = self.library.tqex_row_topn_state_update(
                        state, batch, error, len(error)
                    )
                    self.assertEqual(status, 0, error.value.decode())
                finally:
                    self.library.tqex_batch_destroy(batch)

            sizing = RowTopNOutputColumn(
                5, None, 0, None, 0, None, 0, None, 0, 0
            )
            row_count = ctypes.c_int64(-1)
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(sizing), 1, ctypes.byref(row_count),
                error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(row_count.value, 3)
            offsets = (ctypes.c_int64 * 4)()
            packed = (ctypes.c_uint8 * sizing.required_string_bytes)()
            validity = (ctypes.c_uint8 * 3)()
            output = RowTopNOutputColumn(
                5, None, 0, offsets, 4, packed, len(packed), validity, 3, 0
            )
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(output), 1, ctypes.byref(row_count),
                error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            data = bytes(packed)
            actual = [
                data[offsets[index] : offsets[index + 1]]
                if validity[index] else None
                for index in range(row_count.value)
            ]
            self.assertEqual(actual, expected)
            return actual
        finally:
            if filter_state:
                self.library.tqex_filter_state_destroy(filter_state)
            self.library.tqex_row_topn_state_destroy(state)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

    def test_version_and_cpu_backend(self):
        self.assertEqual(self.library.tqex_sort_c_api_version(), 7)
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)

    def test_persistent_dictionary_binding_rejects_null_handle(self):
        key = ResidentSortKeySpec(0, 5, 0, 0)
        payload = RowTopNColumnSpec(0, 5)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            10, 0, 32, 1 << 20, -1, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            status = self.library.tqex_row_topn_state_bind_dictionary(
                state, 0, None, error, len(error)
            )
            self.assertNotEqual(status, 0)
            self.assertIn("dictionary", error.value.decode())
        finally:
            self.library.tqex_row_topn_state_destroy(state)

    def test_cpu_bound_dictionary_q26_alias_is_code_only_and_decodes_selected(self):
        self.exercise_bound_dictionary_q26_q27_topn(-1, q27=False)

    def test_cpu_bound_dictionary_q27_mixed_keys_are_exact(self):
        self.exercise_bound_dictionary_q26_q27_topn(-1, q27=True)

    def exercise_dictionary_finalize_lifecycle(self, device_index, budget):
        values = [b"zeta", b"alpha", None, b"beta", b"gamma", b"aardvark"]
        dictionary = self.build_string_dictionary(values, device_index)
        other_dictionary = self.build_string_dictionary(values, device_index)
        state = ctypes.c_void_p()
        key = ResidentSortKeySpec(0, 5, 0, 0)
        payload = RowTopNColumnSpec(0, 5)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            2, 1, 3, budget, device_index,
            ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())

        def update(indices, domain=None):
            batch = self.create_batch(len(indices), device_index)
            try:
                slot = self.add_string_column(batch, [values[index] for index in indices])
                row_ids = (ctypes.c_int64 * len(indices))(*indices)
                row_slot = self.add_column(batch, row_ids, 2)
                self.attach_string_dictionary(
                    dictionary if domain is None else domain, batch, row_slot, slot
                )
                result = self.library.tqex_row_topn_state_update(
                    state, batch, error, len(error)
                )
                return result, error.value.decode()
            finally:
                self.library.tqex_batch_destroy(batch)

        def sizing():
            output = RowTopNOutputColumn(5, None, 0, None, 0, None, 0, None, 0, 0)
            count = ctypes.c_int64(-1)
            result = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(output), 1, ctypes.byref(count), error, len(error)
            )
            self.assertEqual(result, 0, error.value.decode())
            return count.value, output.required_string_bytes

        def finalized():
            count, byte_count = sizing()
            offsets = (ctypes.c_int64 * (count + 1))()
            packed = (ctypes.c_uint8 * byte_count)()
            valid = (ctypes.c_uint8 * count)()
            output = RowTopNOutputColumn(
                5, None, 0, offsets, count + 1, packed, byte_count, valid, count, 0
            )
            for _ in range(2):
                actual_count = ctypes.c_int64(-1)
                result = self.library.tqex_row_topn_state_finalize(
                    state, ctypes.byref(output), 1,
                    ctypes.byref(actual_count), error, len(error)
                )
                self.assertEqual(result, 0, error.value.decode())
                self.assertEqual(actual_count.value, count)
            data = bytes(packed)
            return [data[offsets[row]:offsets[row + 1]] if valid[row] else None
                    for row in range(count)]

        try:
            self.bind_row_topn_dictionary(state, 0, dictionary)
            self.assertEqual(sizing(), (0, 0))
            self.assertEqual(update([0, 1, 2]), (0, ""))
            self.assertEqual(finalized(), [b"zeta", None])
            self.assertEqual(sizing(), (2, 4))
            # Successful update must invalidate the sized output. A single
            # incoming row fits even the tight 20-byte canonical payload cap.
            self.assertEqual(update([5]), (0, ""))
            self.assertEqual(finalized(), [b"alpha", b"zeta"])
            self.assertEqual(sizing(), (2, 9))
            # Domain failure happens after cache eviction; canonical values
            # must remain exportable after the input batch has been destroyed.
            result, message = update([3], other_dictionary)
            self.assertNotEqual(result, 0)
            self.assertIn("domain", message)
            self.assertEqual(finalized(), [b"alpha", b"zeta"])
            if budget == 20:
                result, message = update([3, 4, 0])
                self.assertNotEqual(result, 0)
                self.assertIn("payload budget", message)
                self.assertEqual(finalized(), [b"alpha", b"zeta"])
            self.assertEqual(update([]), (0, ""))
            self.assertEqual(finalized(), [b"alpha", b"zeta"])
        finally:
            self.library.tqex_row_topn_state_destroy(state)
            self.library.tqex_string_dictionary_state_destroy(other_dictionary)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

    def test_cpu_dictionary_finalize_cache_update_failure_and_tight_budget(self):
        for budget in (20, 4096):
            with self.subTest(budget=budget):
                self.exercise_dictionary_finalize_lifecycle(-1, budget)

    def test_cuda_dictionary_finalize_cache_update_failure_and_tight_budget(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        for budget in (20, 4096):
            with self.subTest(budget=budget):
                self.exercise_dictionary_finalize_lifecycle(0, budget)

    def test_cpu_bound_dictionary_null_descending_offset_is_exact(self):
        self.exercise_bound_dictionary_q26_q27_topn(
            -1, q27=False, descending=True, nulls_first=True,
            apply_selection=False,
        )

    def test_bound_dictionary_lineage_mismatch_and_late_bind_fail_closed(self):
        values = [b"a", b"b", b"c"]
        dictionary = self.build_string_dictionary(values)
        other_dictionary = self.build_string_dictionary(values)
        key = ResidentSortKeySpec(0, 5, 0, 0)
        payload = RowTopNColumnSpec(0, 5)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            2, 0, 3, 1 << 20, -1, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            self.bind_row_topn_dictionary(state, 0, dictionary)
            batch = self.create_batch(3)
            try:
                string_slot = self.add_string_column(batch, values)
                row_ids = (ctypes.c_int64 * 3)(0, 1, 2)
                row_id_slot = self.add_column(batch, row_ids, 2)
                self.attach_string_dictionary(
                    other_dictionary, batch, row_id_slot, string_slot
                )
                status = self.library.tqex_row_topn_state_update(
                    state, batch, error, len(error)
                )
                self.assertNotEqual(status, 0)
                self.assertIn("domain", error.value.decode())
            finally:
                self.library.tqex_batch_destroy(batch)

            status = self.library.tqex_row_topn_state_bind_dictionary(
                state, 0, dictionary, error, len(error)
            )
            self.assertNotEqual(status, 0)
            self.assertIn("before the first update", error.value.decode())
        finally:
            self.library.tqex_row_topn_state_destroy(state)
            self.library.tqex_string_dictionary_state_destroy(other_dictionary)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

    def test_bound_dictionary_decodes_full_10000_row_window_in_chunks(self):
        row_count = 10000
        values = [b"d", b"a", b"c", b"b"] * (row_count // 4)
        dictionary = self.build_string_dictionary(values)
        key = ResidentSortKeySpec(0, 5, 0, 0)
        payload = RowTopNColumnSpec(0, 5)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            row_count, 0, row_count, 1 << 20, -1,
            ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            self.bind_row_topn_dictionary(state, 0, dictionary)
            batch = self.create_batch(row_count)
            try:
                string_slot = self.add_string_column(batch, values)
                row_ids = (ctypes.c_int64 * row_count)(*range(row_count))
                row_id_slot = self.add_column(batch, row_ids, 2)
                self.attach_string_dictionary(
                    dictionary, batch, row_id_slot, string_slot
                )
                status = self.library.tqex_row_topn_state_update(
                    state, batch, error, len(error)
                )
                self.assertEqual(status, 0, error.value.decode())
            finally:
                self.library.tqex_batch_destroy(batch)
            sizing = RowTopNOutputColumn(
                5, None, 0, None, 0, None, 0, None, 0, 0
            )
            result_count = ctypes.c_int64(-1)
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(sizing), 1,
                ctypes.byref(result_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(result_count.value, row_count)
            self.assertEqual(sizing.required_string_bytes, row_count)
            offsets = (ctypes.c_int64 * (row_count + 1))()
            packed = (ctypes.c_uint8 * row_count)()
            validity = (ctypes.c_uint8 * row_count)()
            output = RowTopNOutputColumn(
                5, None, 0, offsets, row_count + 1, packed, row_count,
                validity, row_count, 0
            )
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(output), 1,
                ctypes.byref(result_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(bytes(packed[:2500]), b"a" * 2500)
            self.assertEqual(offsets[row_count], row_count)
            self.assertEqual(sum(validity), row_count)
        finally:
            self.library.tqex_row_topn_state_destroy(state)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

    def test_cpu_bounded_numeric_topn_matches_full_sort_null_policy(self):
        values = [5, 1, 5, 0, 3, 5, 2, 4, 1]
        validity = [1, 1, 0, 1, 1, 1, 1, 0, 1]
        values_array = (ctypes.c_int64 * len(values))(*values)
        validity_array = (ctypes.c_uint8 * len(validity))(*validity)
        batch = self.create_batch(len(values))
        try:
            slot = self.add_column(batch, values_array, 2, validity_array)
            for descending, nulls_first, limit, offset in (
                (False, False, 4, 1),
                (False, True, 4, 1),
                (True, False, 5, 0),
                (True, True, 5, 2),
            ):
                with self.subTest(
                    descending=descending,
                    nulls_first=nulls_first,
                    limit=limit,
                    offset=offset,
                ):
                    valid_rows = [
                        index for index, is_valid in enumerate(validity) if is_valid
                    ]
                    null_rows = [
                        index for index, is_valid in enumerate(validity) if not is_valid
                    ]
                    valid_rows.sort(
                        key=lambda index: values[index], reverse=descending
                    )
                    ordered = (
                        null_rows + valid_rows
                        if nulls_first
                        else valid_rows + null_rows
                    )
                    expected = ordered[offset : offset + limit]
                    key = self.make_resident_key(
                        slot,
                        2,
                        descending=descending,
                        nulls_first=nulls_first,
                    )
                    status, rows, count, error = self.bounded_sort_batch_rows(
                        batch, [key], limit, offset
                    )
                    self.assertEqual(status, 0, error)
                    self.assertEqual(count, len(expected))
                    self.assertEqual(rows, expected)

                    if not nulls_first:
                        status, full_rows, full_count, error = self.sort_batch_rows(
                            batch, [key], capacity=len(values)
                        )
                        self.assertEqual(status, 0, error)
                        self.assertEqual(full_count, len(values))
                        self.assertEqual(full_rows[offset : offset + limit], expected)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_cpu_bounded_numeric_topn_supports_10000_row_window(self):
        row_count = 12000
        values = [((index * 7919) % 1009) - 504 for index in range(row_count)]
        values_array = (ctypes.c_int64 * row_count)(*values)
        batch = self.create_batch(row_count)
        try:
            slot = self.add_column(batch, values_array, 2)
            key = self.make_resident_key(slot, 2)
            status, rows, count, error = self.bounded_sort_batch_rows(
                batch, [key], 10000, capacity=10000
            )
            self.assertEqual(status, 0, error)
            expected = sorted(range(row_count), key=lambda index: (values[index], index))[:10000]
            self.assertEqual(count, 10000)
            self.assertEqual(rows, expected)

            status, _, _, error = self.bounded_sort_batch_rows(
                batch, [key], 10000, offset=1, capacity=10000
            )
            self.assertNotEqual(status, 0)
            self.assertIn("10000", error)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_cpu_bounded_numeric_topn_float_nan_order_matches_torch(self):
        values = [float("nan"), 1.0, 2.0, float("nan"), 0.0]
        values_array = (ctypes.c_float * len(values))(*values)
        batch = self.create_batch(len(values))
        try:
            slot = self.add_column(batch, values_array, 3)
            for descending, expected in (
                (False, [4, 1, 2, 0, 3]),
                (True, [0, 3, 2, 1, 4]),
            ):
                with self.subTest(descending=descending):
                    key = self.make_resident_key(
                        slot, 3, descending=descending, nulls_first=False
                    )
                    status, rows, count, error = self.bounded_sort_batch_rows(
                        batch, [key], len(values)
                    )
                    self.assertEqual(status, 0, error)
                    self.assertEqual(count, len(values))
                    self.assertEqual(rows, expected)
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_bounded_numeric_topn_matches_cpu(self):
        # Span multiple ROCm blocks with ties, NULLs and signed extrema.
        values = [5, 1, 5, -(2**63), 3, 2**63 - 1, 2, 4, 1] * 97
        validity = [1, 1, 0, 1, 1, 1, 1, 0, 1] * 97
        cpu_values = (ctypes.c_int64 * len(values))(*values)
        cpu_validity = (ctypes.c_uint8 * len(validity))(*validity)
        cpu_batch = self.create_batch(len(values), -1)
        cuda_batch = self.create_batch(len(values), 0)
        try:
            cpu_slot = self.add_column(cpu_batch, cpu_values, 2, cpu_validity)
            cuda_slot = self.add_column(cuda_batch, cpu_values, 2, cpu_validity)
            for descending, nulls_first, limit, offset in (
                (False, False, 4, 1),
                (False, True, 4, 1),
                (True, False, 5, 0),
                (True, True, 5, 2),
            ):
                with self.subTest(
                    descending=descending,
                    nulls_first=nulls_first,
                    limit=limit,
                    offset=offset,
                ):
                    cpu_key = self.make_resident_key(
                        cpu_slot,
                        2,
                        descending=descending,
                        nulls_first=nulls_first,
                    )
                    cuda_key = self.make_resident_key(
                        cuda_slot,
                        2,
                        descending=descending,
                        nulls_first=nulls_first,
                    )
                    cpu_status, cpu_rows, cpu_count, error = self.bounded_sort_batch_rows(
                        cpu_batch, [cpu_key], limit, offset
                    )
                    self.assertEqual(cpu_status, 0, error)
                    cuda_status, cuda_rows, cuda_count, error = self.bounded_sort_batch_rows(
                        cuda_batch, [cuda_key], limit, offset
                    )
                    self.assertEqual(cuda_status, 0, error)
                    self.assertEqual(cuda_count, cpu_count)
                    self.assertEqual(cuda_rows, cpu_rows)
        finally:
            self.library.tqex_batch_destroy(cuda_batch)
            self.library.tqex_batch_destroy(cpu_batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_bounded_numeric_topn_small_integer_batch_matches_cpu(self):
        # torch 2.12 ROCm can return stale values and out-of-range indices from
        # topk for small INT64 tensors. The bounded Top-N result must not
        # depend on that backend primitive.
        row_count = 95
        values = [((index * 37) % row_count) * 1000003 for index in range(row_count)]
        values_array = (ctypes.c_int64 * row_count)(*values)
        cpu_batch = self.create_batch(row_count, -1)
        cuda_batch = self.create_batch(row_count, 0)
        try:
            cpu_slot = self.add_column(cpu_batch, values_array, 2)
            cuda_slot = self.add_column(cuda_batch, values_array, 2)
            for descending, limit, offset in (
                (False, 10, 0),
                (True, 10, 0),
                (False, 5, 3),
            ):
                with self.subTest(
                    descending=descending, limit=limit, offset=offset
                ):
                    cpu_key = self.make_resident_key(
                        cpu_slot, 2, descending=descending
                    )
                    cuda_key = self.make_resident_key(
                        cuda_slot, 2, descending=descending
                    )
                    cpu_status, cpu_rows, cpu_count, error = (
                        self.bounded_sort_batch_rows(
                            cpu_batch, [cpu_key], limit, offset
                        )
                    )
                    self.assertEqual(cpu_status, 0, error)
                    cuda_status, cuda_rows, cuda_count, error = (
                        self.bounded_sort_batch_rows(
                            cuda_batch, [cuda_key], limit, offset
                        )
                    )
                    self.assertEqual(cuda_status, 0, error)
                    self.assertEqual(cuda_count, cpu_count)
                    self.assertEqual(cuda_rows, cpu_rows)
        finally:
            self.library.tqex_batch_destroy(cuda_batch)
            self.library.tqex_batch_destroy(cpu_batch)

    def test_cpu_persistent_row_topn_two_morsels_mixed_keys_and_payloads(self):
        self.exercise_persistent_row_topn(-1)

    def test_cpu_persistent_first_window_preserves_nulls_offset_and_merge(self):
        self.exercise_persistent_first_window(-1)

    def test_cuda_persistent_first_window_preserves_nulls_offset_and_merge(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        self.exercise_persistent_first_window(0)

    def test_cpu_persistent_row_topn_retains_full_186_row_window_in_order(self):
        self.exercise_persistent_row_topn_full_window(-1)

    def test_cpu_persistent_string_topn_two_morsels_keeps_candidates_resident(self):
        self.exercise_persistent_string_topn_two_morsels(-1)

    def test_cpu_persistent_dictionary_string_topn_preserves_sql_ordering(self):
        for descending, nulls_first, offset in (
            (False, False, 1),
            (False, True, 0),
            (True, False, 2),
            (True, True, 1),
        ):
            with self.subTest(
                descending=descending,
                nulls_first=nulls_first,
                offset=offset,
            ):
                self.exercise_persistent_dictionary_string_topn(
                    -1, descending, nulls_first, offset
                )

    def test_cpu_persistent_dictionary_raw_hint_locks_raw_fallback(self):
        self.exercise_persistent_dictionary_raw_hint_fallback(-1)

    def test_persistent_dictionary_domain_mismatch_fails_closed(self):
        key = ResidentSortKeySpec(0, 5, 0, 0)
        payload = RowTopNColumnSpec(0, 5)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            2, 0, 4, 1 << 20, -1,
            ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            for domain_id, expect_success in ((41, True), (42, False)):
                batch = self.create_batch(2)
                try:
                    slot = self.add_string_column(batch, [b"a", b"b"])
                    self.attach_dictionary_domain(batch, slot, [0, 1], domain_id, 2)
                    error.value = b""
                    status = self.library.tqex_row_topn_state_update(
                        state, batch, error, len(error)
                    )
                    if expect_success:
                        self.assertEqual(status, 0, error.value.decode())
                    else:
                        self.assertNotEqual(status, 0)
                        self.assertIn("domain", error.value.decode().lower())
                finally:
                    self.library.tqex_batch_destroy(batch)
        finally:
            self.library.tqex_row_topn_state_destroy(state)

    def test_persistent_dictionary_rejects_negative_and_out_of_range_codes(self):
        for codes in ([-1, 0], [0, 2]):
            with self.subTest(codes=codes):
                batch = self.create_batch(2)
                try:
                    slot = self.add_string_column(batch, [b"a", b"b"])
                    status, error = self.try_attach_dictionary_domain(
                        batch, slot, codes, 51, 2
                    )
                    self.assertNotEqual(status, 0)
                    self.assertIn("outside", error)
                finally:
                    self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_persistent_row_topn_matches_cpu(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        self.exercise_persistent_row_topn(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_persistent_row_topn_full_window_matches_cpu(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        self.assertEqual(
            self.exercise_persistent_row_topn_full_window(0),
            self.exercise_persistent_row_topn_full_window(-1),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_persistent_string_topn_two_morsels_matches_cpu(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        self.assertEqual(
            self.exercise_persistent_string_topn_two_morsels(0),
            self.exercise_persistent_string_topn_two_morsels(-1),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_persistent_dictionary_string_topn_matches_cpu(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        self.assertEqual(
            self.exercise_persistent_dictionary_string_topn(
                0, True, True, 1
            ),
            self.exercise_persistent_dictionary_string_topn(
                -1, True, True, 1
            ),
        )
        self.assertEqual(
            self.exercise_persistent_dictionary_raw_hint_fallback(0),
            self.exercise_persistent_dictionary_raw_hint_fallback(-1),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_bound_dictionary_q26_matches_cpu(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        self.assertEqual(
            self.exercise_bound_dictionary_q26_q27_topn(0, q27=False),
            self.exercise_bound_dictionary_q26_q27_topn(-1, q27=False),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_bound_dictionary_q27_matches_cpu(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        self.assertEqual(
            self.exercise_bound_dictionary_q26_q27_topn(0, q27=True),
            self.exercise_bound_dictionary_q26_q27_topn(-1, q27=True),
        )

    def test_persistent_row_topn_rejects_malformed_and_budget_without_publish(self):
        key = ResidentSortKeySpec(0, 2, 0, 0)
        payload = RowTopNColumnSpec(1, 5)
        state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            10000, 1, 10, 64, -1, ctypes.byref(state), error, len(error)
        )
        self.assertNotEqual(status, 0)
        self.assertIn("limit+offset", error.value.decode())

        error.value = b""
        status = self.library.tqex_row_topn_state_create(
            ctypes.byref(key), 1, ctypes.byref(payload), 1,
            2, 0, 10, 64, -1, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            batch = self.create_batch(2)
            try:
                values = (ctypes.c_int64 * 2)(1, 2)
                self.assertEqual(self.add_column(batch, values, 2), 0)
                self.assertEqual(self.add_string_column(batch, ["x" * 80, "y" * 80]), 1)
                status = self.library.tqex_row_topn_state_update(
                    state, batch, error, len(error)
                )
                self.assertNotEqual(status, 0)
                self.assertIn("payload budget", error.value.decode())
            finally:
                self.library.tqex_batch_destroy(batch)
            sizing = RowTopNOutputColumn(5, None, 0, None, 0, None, 0, None, 0, 0)
            row_count = ctypes.c_int64(-1)
            status = self.library.tqex_row_topn_state_finalize(
                state, ctypes.byref(sizing), 1, ctypes.byref(row_count), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(row_count.value, 0)
        finally:
            self.library.tqex_row_topn_state_destroy(state)

    def exercise_null_carrier_secondary_order(self, device_index):
        # Different values underneath SQL NULLs must never reorder the
        # previously sorted secondary key, including equal secondary ties.
        primary = [90, -500, 7, 400, 0, -10]
        secondary = [1, 2, 3, 0, 4, 2]
        valid = [0, 0, 1, 0, 1, 0]
        values = (ctypes.c_int64 * 6)(*primary)
        seconds = (ctypes.c_int64 * 6)(*secondary)
        validity = (ctypes.c_uint8 * 6)(*valid)
        batch = self.create_batch(6, device_index)
        try:
            self.add_column(batch, values, 2, validity)
            self.add_column(batch, seconds, 2)
            for descending in (False, True):
                for nulls_first in (False, True):
                    expected = sorted(range(6), key=lambda row: (
                        0 if not valid[row] and nulls_first else
                        2 if not valid[row] else 1,
                        0 if not valid[row] else (-primary[row] if descending else primary[row]),
                        secondary[row], row,
                    ))[1:5]
                    host = [self.make_key(2, values, descending, nulls_first, validity),
                            self.make_key(2, seconds)]
                    resident = [self.make_resident_key(0, 2, descending, nulls_first),
                                self.make_resident_key(1, 2)]
                    for result in (self.sort_rows(host, 6, limit=4, offset=1, device_index=device_index),
                                   self.sort_batch_rows(batch, resident, limit=4, offset=1)):
                        status, rows, count, error = result
                        self.assertEqual(status, 0, error)
                        self.assertEqual(count, 4)
                        self.assertEqual(rows, expected)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_cpu_null_carriers_preserve_secondary_order(self):
        self.exercise_null_carrier_secondary_order(-1)

    def test_cuda_null_carriers_preserve_secondary_order(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        self.exercise_null_carrier_secondary_order(0)

    def test_stable_multi_key_sort_with_null_order_and_window(self):
        key_a_values = (ctypes.c_int64 * 6)(2, 0, 1, 2, 1, 0)
        key_a_validity = (ctypes.c_uint8 * 6)(1, 0, 1, 1, 1, 0)
        key_b_values = (ctypes.c_double * 6)(10.0, 9.0, 0.0, 8.0, 7.0, 0.0)
        key_b_validity = (ctypes.c_uint8 * 6)(1, 1, 0, 1, 1, 0)
        specs = [
            self.make_key(2, key_a_values, descending=False, nulls_first=False, validity=key_a_validity),
            self.make_key(4, key_b_values, descending=True, nulls_first=True, validity=key_b_validity),
        ]

        status, rows, count, error = self.sort_rows(specs, 6, limit=-1, offset=0)
        self.assertEqual(status, 0, error)
        self.assertEqual(count, 6)
        self.assertEqual(rows, [2, 4, 0, 3, 5, 1])

        status, rows, count, error = self.sort_rows(specs, 6, limit=3, offset=1)
        self.assertEqual(status, 0, error)
        self.assertEqual(count, 3)
        self.assertEqual(rows, [4, 0, 3])

    def test_ties_remain_in_input_order(self):
        values = (ctypes.c_int32 * 5)(7, 7, 7, 7, 7)
        validity = (ctypes.c_uint8 * 5)(1, 1, 1, 1, 1)
        specs = [self.make_key(1, values, descending=True, nulls_first=False, validity=validity)]
        status, rows, count, error = self.sort_rows(specs, 5)
        self.assertEqual(status, 0, error)
        self.assertEqual(count, 5)
        self.assertEqual(rows, [0, 1, 2, 3, 4])

    def test_invalid_arguments_are_rejected(self):
        values = (ctypes.c_int32 * 2)(1, 2)
        validity = (ctypes.c_uint8 * 2)(1, 1)

        bad_type = self.make_key(99, values, validity=validity)
        status, _, _, error = self.sort_rows([bad_type], 2)
        self.assertNotEqual(status, 0)
        self.assertIn("unsupported sort scalar type", error)

        bad_desc = self.make_key(1, values, descending=2, validity=validity)
        status, _, _, error = self.sort_rows([bad_desc], 2)
        self.assertNotEqual(status, 0)
        self.assertIn("descending", error)

        bad_nulls = self.make_key(1, values, nulls_first=2, validity=validity)
        status, _, _, error = self.sort_rows([bad_nulls], 2)
        self.assertNotEqual(status, 0)
        self.assertIn("nulls_first", error)

        key = self.make_key(1, values, validity=validity)
        status, _, _, error = self.sort_rows([key], 2, capacity=1)
        self.assertNotEqual(status, 0)
        self.assertIn("capacity", error)

        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        row_indices = (ctypes.c_int64 * 1)()
        row_indices_count = ctypes.c_int64()
        status = self.library.tqex_sort_row_indices(
            None,
            1,
            2,
            -1,
            0,
            -1,
            row_indices,
            1,
            ctypes.byref(row_indices_count),
            error,
            len(error),
        )
        self.assertNotEqual(status, 0)
        self.assertIn("must not be null", error.value.decode("utf-8", errors="replace"))

        key_array = (SortKeySpec * 1)(key)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_sort_row_indices(
            key_array,
            1,
            2,
            -2,
            0,
            -1,
            row_indices,
            1,
            ctypes.byref(row_indices_count),
            error,
            len(error),
        )
        self.assertNotEqual(status, 0)
        self.assertIn("limit", error.value.decode("utf-8", errors="replace"))

        batch = self.create_batch(2)
        try:
            slot = self.add_column(batch, values, 1, validity)
            row_indices = (ctypes.c_int64 * 2)()
            row_indices_count = ctypes.c_int64()

            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_sort_row_indices_batch(
                batch,
                (ResidentSortKeySpec * 1)(self.make_resident_key(slot + 1, 1, False, False)),
                1,
                -1,
                0,
                row_indices,
                2,
                ctypes.byref(row_indices_count),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("out of range", error.value.decode("utf-8", errors="replace"))

            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_sort_row_indices_batch(
                batch,
                (ResidentSortKeySpec * 1)(self.make_resident_key(slot, 1, descending=2, nulls_first=False)),
                1,
                -1,
                0,
                row_indices,
                2,
                ctypes.byref(row_indices_count),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("descending", error.value.decode("utf-8", errors="replace"))

            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_sort_row_indices_batch(
                batch,
                (ResidentSortKeySpec * 1)(self.make_resident_key(slot, 3, False, False)),
                1,
                -1,
                0,
                row_indices,
                2,
                ctypes.byref(row_indices_count),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("scalar type", error.value.decode("utf-8", errors="replace"))

            string_slot = self.add_string_column(batch, [b"a", b"b"])
            status, _, _, error = self.bounded_sort_batch_rows(
                batch, [self.make_resident_key(string_slot, 5)], 1
            )
            self.assertNotEqual(status, 0)
            self.assertIn("numeric", error)

            status, _, _, error = self.bounded_sort_batch_rows(
                batch,
                [self.make_resident_key(slot, 1), self.make_resident_key(slot, 1)],
                1,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("exactly one", error)

            status, _, _, error = self.bounded_sort_batch_rows(
                batch, [self.make_resident_key(slot, 1)], -1
            )
            self.assertNotEqual(status, 0)
            self.assertIn("non-negative", error)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_resident_batch_sort_matches_host_semantics_with_selection(self):
        batch = self.create_batch(6)
        filter_state = None
        try:
            key0_values = (ctypes.c_int64 * 6)(7, 3, 7, 1, 2, 7)
            key0_validity = (ctypes.c_uint8 * 6)(1, 1, 1, 1, 1, 0)
            key1_values = (ctypes.c_double * 6)(2.0, 9.0, 0.0, 1.0, 4.0, 5.0)
            key1_validity = (ctypes.c_uint8 * 6)(1, 1, 0, 1, 1, 1)
            flag_values = (ctypes.c_int64 * 6)(1, 0, 1, 1, 0, 1)
            flag_validity = (ctypes.c_uint8 * 6)(1, 1, 1, 1, 1, 1)
            key0_slot = self.add_column(batch, key0_values, 2, key0_validity)
            key1_slot = self.add_column(batch, key1_values, 4, key1_validity)
            flag_slot = self.add_column(batch, flag_values, 2, flag_validity)
            threshold = ctypes.c_int64(0)
            filter_state = self.create_filter_state(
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
            self.apply_filter(filter_state, batch, [flag_slot])

            resident_status, resident_rows, resident_count, error = self.sort_batch_rows(
                batch,
                [
                    self.make_resident_key(key0_slot, 2, descending=True, nulls_first=True),
                    self.make_resident_key(key1_slot, 4, descending=False, nulls_first=False),
                ],
                capacity=6,
            )
            self.assertEqual(resident_status, 0, error)
            self.assertEqual(resident_count, 4)
            self.assertEqual(resident_rows, [5, 0, 2, 3])

            selected_rows = [0, 2, 3, 5]
            subset_key0_values = (ctypes.c_int64 * len(selected_rows))(
                *[key0_values[index] for index in selected_rows]
            )
            subset_key0_validity = (ctypes.c_uint8 * len(selected_rows))(
                *[key0_validity[index] for index in selected_rows]
            )
            subset_key1_values = (ctypes.c_double * len(selected_rows))(
                *[key1_values[index] for index in selected_rows]
            )
            subset_key1_validity = (ctypes.c_uint8 * len(selected_rows))(
                *[key1_validity[index] for index in selected_rows]
            )
            host_status, host_rows, host_count, error = self.sort_rows(
                [
                    self.make_key(2, subset_key0_values, descending=True, nulls_first=True, validity=subset_key0_validity),
                    self.make_key(4, subset_key1_values, descending=False, nulls_first=False, validity=subset_key1_validity),
                ],
                len(selected_rows),
            )
            self.assertEqual(host_status, 0, error)
            self.assertEqual(host_count, len(selected_rows))
            self.assertEqual([selected_rows[index] for index in host_rows], resident_rows)
        finally:
            if filter_state:
                self.library.tqex_filter_state_destroy(filter_state)
            self.library.tqex_batch_destroy(batch)

    def test_resident_string_sort_uses_utf8_byte_order_and_null_policy(self):
        batch = self.create_batch(8)
        try:
            string_slot = self.add_string_column(
                batch,
                [None, "", "a", "é", "aa", "中", "a", None],
            )
            score_values = (ctypes.c_int64 * 8)(4, 0, 2, 9, 8, 1, 3, 7)
            score_slot = self.add_column(batch, score_values, 2)

            status, rows, count, error = self.sort_batch_rows(
                batch,
                [
                    self.make_resident_key(string_slot, 5, descending=False, nulls_first=False),
                    self.make_resident_key(score_slot, 2, descending=True, nulls_first=False),
                ],
                capacity=8,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 8)
            self.assertEqual(rows, [1, 6, 2, 4, 3, 5, 7, 0])

            status, rows, count, error = self.sort_batch_rows(
                batch,
                [self.make_resident_key(string_slot, 5, descending=True, nulls_first=True)],
                capacity=8,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 8)
            self.assertEqual(rows, [0, 7, 5, 3, 4, 2, 6, 1])
        finally:
            self.library.tqex_batch_destroy(batch)

    def exercise_prefix_pruned_string_window(self, device_index):
        prefix = b"shared-prefix-" * 3
        values = [
            None,
            b"",
            b"a\x00b",
            b"a\x00a",
            prefix + b"z",
            prefix + b"a",
            b"\xff",
            "é",
            "中",
            prefix + b"a",
            None,
            b"alpha",
            b"alphabet",
            b"alpha",
        ]

        def raw(value):
            if isinstance(value, str):
                return value.encode("utf-8")
            return value

        def expected(descending, nulls_first, limit, offset):
            valid = [index for index, value in enumerate(values) if value is not None]
            nulls = [index for index, value in enumerate(values) if value is None]
            valid.sort(key=lambda index: raw(values[index]), reverse=descending)
            ordered = (nulls + valid) if nulls_first else (valid + nulls)
            return ordered[offset : offset + limit]

        batch = self.create_batch(len(values), device_index=device_index)
        try:
            slot = self.add_string_column(batch, values)
            cases = [
                (False, False, 7, 2),
                (True, True, 6, 1),
                (False, True, 10, 0),
            ]
            results = []
            for descending, nulls_first, limit, offset in cases:
                status, rows, count, error = self.sort_batch_rows(
                    batch,
                    [
                        self.make_resident_key(
                            slot,
                            5,
                            descending=descending,
                            nulls_first=nulls_first,
                        )
                    ],
                    limit=limit,
                    offset=offset,
                    capacity=limit,
                )
                self.assertEqual(status, 0, error)
                self.assertEqual(count, limit)
                self.assertEqual(
                    rows,
                    expected(descending, nulls_first, limit, offset),
                )
                results.append(rows)
            return results
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_prefix_pruned_string_window_is_exact_for_raw_bytes_cpu(self):
        self.exercise_prefix_pruned_string_window(-1)

    def test_prefix_pruned_string_window_tie_heavy_fallback_is_stable(self):
        row_count = 5000
        values = [b"same-long-prefix-and-value"] * row_count
        batch = self.create_batch(row_count)
        try:
            slot = self.add_string_column(batch, values)
            status, rows, count, error = self.sort_batch_rows(
                batch,
                [self.make_resident_key(slot, 5)],
                limit=10,
                offset=3,
                capacity=10,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 10)
            self.assertEqual(rows, list(range(3, 13)))
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_resident_sort_matches_cpu_parity(self):
        batch = self.create_batch(6, device_index=0)
        filter_state = None
        try:
            key0_values = (ctypes.c_int64 * 6)(7, 3, 7, 1, 2, 7)
            key0_validity = (ctypes.c_uint8 * 6)(1, 1, 1, 1, 1, 0)
            key1_values = (ctypes.c_double * 6)(2.0, 9.0, 0.0, 1.0, 4.0, 5.0)
            key1_validity = (ctypes.c_uint8 * 6)(1, 1, 0, 1, 1, 1)
            flag_values = (ctypes.c_int64 * 6)(1, 0, 1, 1, 0, 1)
            flag_validity = (ctypes.c_uint8 * 6)(1, 1, 1, 1, 1, 1)
            key0_slot = self.add_column(batch, key0_values, 2, key0_validity)
            key1_slot = self.add_column(batch, key1_values, 4, key1_validity)
            flag_slot = self.add_column(batch, flag_values, 2, flag_validity)
            threshold = ctypes.c_int64(0)
            filter_state = self.create_filter_state(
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
                ],
                device_index=0,
            )
            self.apply_filter(filter_state, batch, [flag_slot])

            resident_status, resident_rows, resident_count, error = self.sort_batch_rows(
                batch,
                [
                    self.make_resident_key(key0_slot, 2, descending=True, nulls_first=True),
                    self.make_resident_key(key1_slot, 4, descending=False, nulls_first=False),
                ],
                capacity=6,
            )
            self.assertEqual(resident_status, 0, error)
            self.assertEqual(resident_count, 4)
            self.assertEqual(resident_rows, [5, 0, 2, 3])
        finally:
            if filter_state:
                self.library.tqex_filter_state_destroy(filter_state)
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_resident_string_sort_matches_cpu_parity(self):
        batch = self.create_batch(8, device_index=0)
        try:
            string_slot = self.add_string_column(
                batch,
                [None, "", "a", "é", "aa", "中", "a", None],
            )
            score_values = (ctypes.c_int64 * 8)(4, 0, 2, 9, 8, 1, 3, 7)
            score_slot = self.add_column(batch, score_values, 2)

            status, rows, count, error = self.sort_batch_rows(
                batch,
                [
                    self.make_resident_key(string_slot, 5, descending=False, nulls_first=False),
                    self.make_resident_key(score_slot, 2, descending=True, nulls_first=False),
                ],
                capacity=8,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 8)
            self.assertEqual(rows, [1, 6, 2, 4, 3, 5, 7, 0])
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_prefix_pruned_string_window_matches_cpu(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        self.assertEqual(
            self.exercise_prefix_pruned_string_window(0),
            self.exercise_prefix_pruned_string_window(-1),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_smoke(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        values = (ctypes.c_float * 4)(3.0, 1.0, 2.0, 1.0)
        validity = (ctypes.c_uint8 * 4)(1, 1, 0, 1)
        specs = [self.make_key(3, values, descending=False, nulls_first=True, validity=validity)]
        status, rows, count, error = self.sort_rows(specs, 4, device_index=0)
        self.assertEqual(status, 0, error)
        self.assertEqual(count, 4)
        self.assertEqual(rows, [2, 1, 3, 0])


if __name__ == "__main__":
    unittest.main()
