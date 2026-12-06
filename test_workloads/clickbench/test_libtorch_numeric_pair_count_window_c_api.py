import ctypes
import os
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
WINDOW_SOURCE = (
    PROJECT_ROOT
    / "native"
    / "src"
    / "tqex_numeric_pair_count_window_c_api.cpp"
)
WINDOW_HEADER = (
    PROJECT_ROOT
    / "native"
    / "include"
    / "tqex_numeric_pair_count_window_c_api.h"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class BatchState(ctypes.Structure):
    pass


class WindowSpec(ctypes.Structure):
    _fields_ = [
        ("key_slots", ctypes.c_int32 * 2),
        ("key_scalar_types", ctypes.c_int32 * 2),
        ("key_min_values", ctypes.c_int64 * 2),
        ("key_max_values", ctypes.c_int64 * 2),
        ("key_nullable", ctypes.c_int32 * 2),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class WindowRow(ctypes.Structure):
    _fields_ = [
        ("key0", ctypes.c_int64),
        ("key1", ctypes.c_int64),
        ("count", ctypes.c_int64),
        ("key0_valid", ctypes.c_int64),
        ("key1_valid", ctypes.c_int64),
    ]


def _i32(values):
    return (ctypes.c_int32 * len(values))(*values)


def _i64(values):
    return (ctypes.c_int64 * len(values))(*values)


def _u8(values):
    return (ctypes.c_uint8 * len(values))(*values)


def _build_library():
    build_dir = Path(tempfile.mkdtemp(prefix="tqex_numeric_pair_count_window_"))
    output = build_dir / "libtqex_numeric_pair_count_window_c_api.so"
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
        f"-I{WINDOW_HEADER.parent}",
        f"-I{WINDOW_SOURCE.parent}",
        *(f"-I{path}" for path in include_paths()),
        str(BATCH_SOURCE),
        str(WINDOW_SOURCE),
        "-shared",
        "-o",
        str(output),
        f"-L{torch_lib}",
        "-Wl,-rpath," + str(torch_lib),
        *libraries,
    ]
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)
    return build_dir, output


class LibtorchNumericPairCountWindowCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_dir = None
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY))
        try:
            library = ctypes.CDLL(str(path))
            library.tqex_numeric_pair_count_window_c_api_version.restype = (
                ctypes.c_uint32
            )
            if library.tqex_numeric_pair_count_window_c_api_version() != 1:
                raise AttributeError("numeric pair COUNT window ABI mismatch")
        except (OSError, AttributeError):
            cls._build_dir, path = _build_library()
            library = ctypes.CDLL(str(path))
        cls.library = library
        cls._bind_functions()

    @classmethod
    def _bind_functions(cls):
        lib = cls.library
        lib.tqex_numeric_pair_count_window_c_api_version.restype = ctypes.c_uint32
        lib.tqex_numeric_pair_count_window_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_numeric_pair_count_window_backend_available.restype = ctypes.c_int32
        lib.tqex_numeric_pair_count_window_export_ordered.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.POINTER(WindowSpec),
            ctypes.POINTER(WindowRow),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_numeric_pair_count_window_export_ordered.restype = ctypes.c_int32
        lib.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(BatchState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_create.restype = ctypes.c_int32
        lib.tqex_batch_add_column.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_add_column.restype = ctypes.c_int32
        lib.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        lib.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

    def _call(self, function, *args):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = function(*args, error, len(error))
        return status, error.value.decode(errors="replace")

    def _backend_available(self, device_index):
        return self._call(
            self.library.tqex_numeric_pair_count_window_backend_available,
            device_index,
        )

    def _create_batch(
        self,
        key0,
        key1,
        *,
        scalar_types=(1, 2),
        validity0=None,
        validity1=None,
        selection=None,
        device_index=-1,
    ):
        self.assertEqual(len(key0), len(key1))
        row_count = len(key0)
        batch = ctypes.POINTER(BatchState)()
        status, error = self._call(
            self.library.tqex_batch_create,
            row_count,
            device_index,
            ctypes.byref(batch),
        )
        self.assertEqual(status, 0, error)
        buffers = [
            _i32(key0) if scalar_types[0] == 1 else _i64(key0),
            _i32(key1) if scalar_types[1] == 1 else _i64(key1),
        ]
        valid_buffers = [
            _u8(validity0 or [1] * row_count),
            _u8(validity1 or [1] * row_count),
        ]
        keepalive = [*buffers, *valid_buffers]
        slots = []
        try:
            for values, validity, scalar_type in zip(
                buffers, valid_buffers, scalar_types
            ):
                slot = ctypes.c_int32(-1)
                status, error = self._call(
                    self.library.tqex_batch_add_column,
                    batch,
                    ctypes.cast(values, ctypes.c_void_p),
                    scalar_type,
                    validity,
                    ctypes.byref(slot),
                )
                self.assertEqual(status, 0, error)
                slots.append(slot.value)
            if selection is not None:
                selected = _u8(selection)
                keepalive.append(selected)
                slot = ctypes.c_int32(-1)
                status, error = self._call(
                    self.library.tqex_batch_add_column,
                    batch,
                    ctypes.cast(selected, ctypes.c_void_p),
                    5,
                    None,
                    ctypes.byref(slot),
                )
                self.assertEqual(status, 0, error)
                status, error = self._call(
                    self.library.tqex_batch_intersect_selection_bool_slot,
                    batch,
                    slot.value,
                )
                self.assertEqual(status, 0, error)
            return batch, slots, keepalive
        except Exception:
            self.library.tqex_batch_destroy(batch)
            raise

    def _export(
        self,
        batch,
        slots,
        *,
        scalar_types,
        minima,
        maxima,
        nullable,
        descending,
        nulls_first,
        limit,
        offset,
        capacity=32,
    ):
        spec = WindowSpec(
            (ctypes.c_int32 * 2)(*slots),
            (ctypes.c_int32 * 2)(*scalar_types),
            (ctypes.c_int64 * 2)(*minima),
            (ctypes.c_int64 * 2)(*maxima),
            (ctypes.c_int32 * 2)(*nullable),
            descending,
            nulls_first,
            limit,
            offset,
        )
        rows = (WindowRow * capacity)()
        written = ctypes.c_int64(-1)
        status, error = self._call(
            self.library.tqex_numeric_pair_count_window_export_ordered,
            batch,
            ctypes.byref(spec),
            rows,
            capacity,
            ctypes.byref(written),
        )
        self.assertEqual(status, 0, error)
        for row in rows[:written.value]:
            if not row.key0_valid:
                self.assertEqual(row.key0, 0)
            if not row.key1_valid:
                self.assertEqual(row.key1, 0)
        return [
            (
                row.key0 if row.key0_valid else None,
                row.key1 if row.key1_valid else None,
                row.count,
            )
            for row in rows[: written.value]
        ]

    @staticmethod
    def _oracle(
        key0,
        key1,
        validity0,
        validity1,
        selection,
        *,
        descending,
        nulls_first,
        limit,
        offset,
    ):
        groups = Counter()
        for index, selected in enumerate(selection):
            if selected:
                groups[
                    (
                        key0[index] if validity0[index] else None,
                        key1[index] if validity1[index] else None,
                    )
                ] += 1

        def sql_key(value):
            if nulls_first:
                return (0, 0) if value is None else (1, value)
            return (1, 0) if value is None else (0, value)

        ordered = sorted(
            ((a, b, count) for (a, b), count in groups.items()),
            key=lambda row: (
                -row[2] if descending else row[2],
                sql_key(row[0]),
                sql_key(row[1]),
            ),
        )
        return ordered[offset : offset + limit]

    def _assert_exact_scenarios(self, device_index):
        key0 = [1, 1, 1, 0, 0, 0, 1, 1, 1, 2, 2, 5, -2]
        key1 = [10, 10, 10, 10, 10, 10, 20, 20, 20, 0, 0, 30, 30]
        validity0 = [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
        validity1 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1]
        selection = [1] * 12 + [0]
        batch, slots, keepalive = self._create_batch(
            key0,
            key1,
            validity0=validity0,
            validity1=validity1,
            selection=selection,
            device_index=device_index,
        )
        del keepalive
        try:
            for descending, nulls_first, limit, offset in [
                (1, 1, 4, 1),
                (1, 0, 10, 0),
                (0, 1, 10, 0),
                (0, 0, 3, 2),
                (1, 1, 10, 10),
            ]:
                actual = self._export(
                    batch,
                    slots,
                    scalar_types=(1, 2),
                    minima=(-2, 10),
                    maxima=(5, 30),
                    nullable=(1, 1),
                    descending=descending,
                    nulls_first=nulls_first,
                    limit=limit,
                    offset=offset,
                )
                expected = self._oracle(
                    key0,
                    key1,
                    validity0,
                    validity1,
                    selection,
                    descending=descending,
                    nulls_first=nulls_first,
                    limit=limit,
                    offset=offset,
                )
                self.assertEqual(actual, expected)
        finally:
            self.library.tqex_batch_destroy(batch)

    def _assert_overflow_fallback(self, device_index):
        minimum = -(2**63)
        maximum = 2**63 - 1
        key0 = [minimum, maximum, minimum, 0, maximum, 0, 7]
        key1 = [maximum, minimum, maximum, 0, minimum, 0, -9]
        validity0 = [1, 1, 1, 1, 1, 1, 0]
        validity1 = [1, 1, 1, 1, 1, 1, 1]
        selection = [1] * len(key0)
        batch, slots, keepalive = self._create_batch(
            key0,
            key1,
            scalar_types=(2, 2),
            validity0=validity0,
            validity1=validity1,
            selection=selection,
            device_index=device_index,
        )
        del keepalive
        try:
            actual = self._export(
                batch,
                slots,
                scalar_types=(2, 2),
                minima=(minimum, minimum),
                maxima=(maximum, maximum),
                nullable=(1, 0),
                descending=1,
                nulls_first=0,
                limit=10,
                offset=0,
            )
            expected = self._oracle(
                key0,
                key1,
                validity0,
                validity1,
                selection,
                descending=1,
                nulls_first=0,
                limit=10,
                offset=0,
            )
            self.assertEqual(actual, expected)
        finally:
            self.library.tqex_batch_destroy(batch)

    def _assert_packed_extreme_ranges_and_tied_windows(self, device_index):
        for base in (-(2**63), 2**63 - 3):
            null_payload = 2**63 - 1 if base < 0 else -(2**63)
            key0 = [base + 2, null_payload, base, base + 1] * 2
            key1 = [-(2**31) + 2, -(2**31), -(2**31) + 1, 2**31 - 1] * 2
            validity0 = [1, 0, 1, 1] * 2
            validity1 = [1, 1, 1, 0] * 2
            for selection in ([1] * 8, [1] * 7 + [0], [0] * 8):
                batch, slots, keepalive = self._create_batch(
                    key0, key1, scalar_types=(2, 1), validity0=validity0,
                    validity1=validity1, selection=selection, device_index=device_index)
                try:
                    for descending in (0, 1):
                        for nulls_first in (0, 1):
                            for limit, offset in ((4, 0), (2, 1), (1, 2), (0, 0), (3, 99)):
                                actual = self._export(batch, slots,
                                    scalar_types=(2, 1), minima=(base, -(2**31)),
                                    maxima=(base + 2, -(2**31) + 2), nullable=(1, 1),
                                    descending=descending, nulls_first=nulls_first,
                                    limit=limit, offset=offset)
                                expected = self._oracle(key0, key1, validity0, validity1, selection,
                                    descending=descending, nulls_first=nulls_first,
                                    limit=limit, offset=offset)
                                self.assertEqual(actual, expected)
                    self.assertTrue(keepalive)
                finally:
                    self.library.tqex_batch_destroy(batch)

    def test_cpu_packed_extreme_ranges_and_tied_windows(self):
        self._assert_packed_extreme_ranges_and_tied_windows(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_packed_extreme_ranges_and_tied_windows(self):
        self._assert_packed_extreme_ranges_and_tied_windows(0)

    def test_cpu_mixed_radix_and_exact_fallback(self):
        self.assertEqual(self.library.tqex_numeric_pair_count_window_c_api_version(), 1)
        available, error = self._backend_available(-1)
        self.assertEqual(available, 1, error)
        self._assert_exact_scenarios(-1)
        self._assert_overflow_fallback(-1)

    def test_empty_selection(self):
        batch, slots, keepalive = self._create_batch(
            [1, 2], [10, 20], selection=[0, 0]
        )
        del keepalive
        try:
            self.assertEqual(
                self._export(
                    batch,
                    slots,
                    scalar_types=(1, 2),
                    minima=(1, 10),
                    maxima=(2, 20),
                    nullable=(0, 0),
                    descending=1,
                    nulls_first=1,
                    limit=10,
                    offset=0,
                    capacity=0,
                ),
                [],
            )
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_mixed_radix_and_exact_fallback(self):
        available, error = self._backend_available(0)
        self.assertEqual(available, 1, error)
        self._assert_exact_scenarios(0)
        self._assert_overflow_fallback(0)


if __name__ == "__main__":
    unittest.main()
