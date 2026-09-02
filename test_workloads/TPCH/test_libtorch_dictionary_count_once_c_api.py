import ctypes
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
COUNT_SOURCE = (
    PROJECT_ROOT / "native" / "src" / "tqex_dictionary_count_once_c_api.cpp"
)
COUNT_HEADER = (
    PROJECT_ROOT / "native" / "include" / "tqex_dictionary_count_once_c_api.h"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class BatchState(ctypes.Structure):
    pass


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class CountOrderSpec(ctypes.Structure):
    _fields_ = [
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
    ]


def _u8(values):
    return (ctypes.c_uint8 * len(values))(*values)


def _i32(values):
    return (ctypes.c_int32 * len(values))(*values)


def _i64(values):
    return (ctypes.c_int64 * len(values))(*values)


def _build_library():
    build_dir = Path(tempfile.mkdtemp(prefix="tqex_dictionary_count_once_"))
    output = build_dir / "libtqex_dictionary_count_once_c_api.so"
    torch_lib = Path(library_paths()[0])
    libraries = ["-lc10", "-ltorch_cpu", "-ltorch"]
    if torch.version.cuda is not None:
        libraries.extend(["-ltorch_cuda", "-lc10_cuda"])
    command = [
        os.environ.get("CXX", "c++"),
        "-std=c++20",
        "-O2",
        "-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-I{COUNT_HEADER.parent}",
        *(f"-I{path}" for path in include_paths()),
        str(BATCH_SOURCE),
        str(COUNT_SOURCE),
        "-shared",
        "-o",
        str(output),
        f"-L{torch_lib}",
        "-Wl,-rpath," + str(torch_lib),
        *libraries,
    ]
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)
    return build_dir, output


class LibtorchDictionaryCountOnceCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_dir = None
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY))
        try:
            library = ctypes.CDLL(str(path))
            library.tqex_dictionary_count_once_c_api_version.restype = ctypes.c_uint32
            if library.tqex_dictionary_count_once_c_api_version() != 1:
                raise AttributeError("dictionary COUNT ABI version mismatch")
        except (OSError, AttributeError):
            cls._build_dir, path = _build_library()
            library = ctypes.CDLL(str(path))
        cls.library = library
        cls.library.tqex_dictionary_count_once_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_dictionary_count_once_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_dictionary_count_once_backend_available.restype = ctypes.c_int32
        cls.library.tqex_dictionary_count_once_export_ordered_window.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(CountOrderSpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_dictionary_count_once_export_ordered_window.restype = (
            ctypes.c_int32
        )
        cls.library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(BatchState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_create.restype = ctypes.c_int32
        cls.library.tqex_batch_add_column.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_add_column.restype = ctypes.c_int32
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
        cls.library.tqex_batch_attach_dictionary_domain.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
        cls.library.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_dictionary_count_once_backend_available(
            device_index, error, len(error)
        )
        return status == 1, error.value.decode(errors="replace")

    def create_batch(
        self,
        codes,
        *,
        cardinality,
        validity=None,
        selection=None,
        device_index=-1,
        authoritative=True,
    ):
        row_count = len(codes)
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode(errors="replace"))
        keepalive = []
        try:
            offsets = _i64([0] * (row_count + 1))
            raw_validity = _u8(validity or [1] * row_count)
            keepalive.extend([offsets, raw_validity])
            string_slot = ctypes.c_int32(-1)
            status = self.library.tqex_batch_add_string_column(
                batch,
                offsets,
                None,
                0,
                raw_validity,
                None,
                ctypes.byref(string_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode(errors="replace"))
            if authoritative:
                resident_codes = _i32(codes)
                domain = DictionaryDomain(7001, cardinality, 2)
                keepalive.extend([resident_codes, domain])
                status = self.library.tqex_batch_attach_dictionary_domain(
                    batch,
                    string_slot.value,
                    resident_codes,
                    row_count,
                    ctypes.byref(domain),
                    error,
                    len(error),
                )
                self.assertEqual(status, 0, error.value.decode(errors="replace"))
            if selection is not None:
                selected = _u8(selection)
                keepalive.append(selected)
                selection_slot = ctypes.c_int32(-1)
                status = self.library.tqex_batch_add_column(
                    batch,
                    ctypes.cast(selected, ctypes.c_void_p),
                    5,
                    None,
                    ctypes.byref(selection_slot),
                    error,
                    len(error),
                )
                self.assertEqual(status, 0, error.value.decode(errors="replace"))
                status = self.library.tqex_batch_intersect_selection_bool_slot(
                    batch, selection_slot.value, error, len(error)
                )
                self.assertEqual(status, 0, error.value.decode(errors="replace"))
            return batch, string_slot.value, keepalive
        except Exception:
            self.library.tqex_batch_destroy(batch)
            raise

    def export(self, batch, slot, descending, nulls_first, limit, offset, capacity=16):
        codes = (ctypes.c_int32 * capacity)()
        validity = (ctypes.c_uint8 * capacity)()
        counts = (ctypes.c_int64 * capacity)()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        spec = CountOrderSpec(descending, nulls_first)
        status = self.library.tqex_dictionary_count_once_export_ordered_window(
            batch,
            slot,
            ctypes.byref(spec),
            limit,
            offset,
            codes if capacity else None,
            validity if capacity else None,
            counts if capacity else None,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        )
        rows = written.value
        return (
            status,
            list(codes[: max(0, rows)]),
            list(validity[: max(0, rows)]),
            list(counts[: max(0, rows)]),
            error.value.decode(errors="replace"),
        )

    def test_version_and_cpu_backend_health(self):
        self.assertEqual(self.library.tqex_dictionary_count_once_c_api_version(), 1)
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)

    def test_selection_domain_gaps_null_and_stable_descending_ties(self):
        batch, slot, _ = self.create_batch(
            [2, 5, 2, 9, 5, 0, 7],
            cardinality=12,
            validity=[1, 1, 1, 1, 1, 0, 1],
            selection=[1, 1, 1, 1, 1, 1, 0],
        )
        try:
            status, codes, validity, counts, error = self.export(
                batch, slot, 1, 0, 10, 0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(codes, [2, 5, 9, 0])
            self.assertEqual(validity, [1, 1, 1, 0])
            self.assertEqual(counts, [2, 2, 1, 1])

            status, codes, validity, counts, error = self.export(
                batch, slot, 1, 0, 2, 1
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((codes, validity, counts), ([5, 9], [1, 1], [2, 1]))
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_ascending_count_with_explicit_null_first_tie(self):
        batch, slot, _ = self.create_batch(
            [4, 1, 4, 0, 7],
            cardinality=9,
            validity=[1, 1, 1, 0, 1],
        )
        try:
            status, codes, validity, counts, error = self.export(
                batch, slot, 0, 1, 10, 0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(codes, [0, 1, 7, 4])
            self.assertEqual(validity, [0, 1, 1, 1])
            self.assertEqual(counts, [1, 1, 1, 2])
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_empty_selection_has_no_output(self):
        batch, slot, _ = self.create_batch(
            [1, 2, 0],
            cardinality=4,
            validity=[1, 1, 0],
            selection=[0, 0, 0],
        )
        try:
            status, codes, validity, counts, error = self.export(
                batch, slot, 1, 0, 10, 0, capacity=0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((codes, validity, counts), ([], [], []))
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_non_authoritative_column_and_window_bounds_fail_closed(self):
        batch, slot, _ = self.create_batch(
            [0, 0], cardinality=1, authoritative=False
        )
        try:
            status, _, _, _, error = self.export(batch, slot, 1, 0, 10, 0)
            self.assertNotEqual(status, 0)
            self.assertIn("authoritative", error)
        finally:
            self.library.tqex_batch_destroy(batch)

        batch, slot, _ = self.create_batch([0], cardinality=1)
        try:
            status, _, _, _, error = self.export(batch, slot, 1, 0, 10001, 0)
            self.assertNotEqual(status, 0)
            self.assertIn("bounded range", error)
            status, _, _, _, error = self.export(batch, slot, 1, 0, 1, 10001)
            self.assertNotEqual(status, 0)
            self.assertIn("bounded range", error)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_cuda_exact_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        available, error = self.backend_available(0)
        if not available:
            self.skipTest(error or "native CUDA backend is not available")
        batch, slot, _ = self.create_batch(
            [6, 2, 6, 3, 2, 0],
            cardinality=8,
            validity=[1, 1, 1, 1, 1, 0],
            device_index=0,
        )
        try:
            status, codes, validity, counts, error = self.export(
                batch, slot, 1, 0, 10, 0
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((codes, validity, counts), ([2, 6, 3, 0], [1, 1, 1, 0], [2, 2, 1, 1]))
        finally:
            self.library.tqex_batch_destroy(batch)


if __name__ == "__main__":
    unittest.main()
