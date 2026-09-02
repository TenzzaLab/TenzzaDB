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
    PROJECT_ROOT / "native" / "src" / "tqex_temporal_count_once_c_api.cpp"
)
COUNT_HEADER = (
    PROJECT_ROOT / "native" / "include" / "tqex_temporal_count_once_c_api.h"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256
TIMESTAMP_INFINITY = 2**63 - 1
MICROS_PER_MINUTE = 60_000_000


class BatchState(ctypes.Structure):
    pass


class TemporalCountOrderSpec(ctypes.Structure):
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
    build_dir = Path(tempfile.mkdtemp(prefix="tqex_temporal_count_once_"))
    output = build_dir / "libtqex_temporal_count_once_c_api.so"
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


class LibtorchTemporalCountOnceCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_dir = None
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY))
        try:
            library = ctypes.CDLL(str(path))
            library.tqex_temporal_count_once_c_api_version.restype = ctypes.c_uint32
            if library.tqex_temporal_count_once_c_api_version() != 1:
                raise AttributeError("temporal COUNT ABI version mismatch")
        except (OSError, AttributeError):
            cls._build_dir, path = _build_library()
            library = ctypes.CDLL(str(path))
        cls.library = library
        library.tqex_temporal_count_once_c_api_version.restype = ctypes.c_uint32
        library.tqex_temporal_count_once_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_temporal_count_once_backend_available.restype = ctypes.c_int32
        library.tqex_temporal_count_once_export_minute_ordered_window.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(TemporalCountOrderSpec),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_temporal_count_once_export_minute_ordered_window.restype = (
            ctypes.c_int32
        )
        library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(BatchState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_batch_create.restype = ctypes.c_int32
        library.tqex_batch_add_column.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_batch_add_column.restype = ctypes.c_int32
        library.tqex_batch_intersect_selection_bool_slot.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
        library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_temporal_count_once_backend_available(
            device_index, error, len(error)
        )
        return status == 1, error.value.decode(errors="replace")

    def create_batch(
        self,
        values,
        *,
        validity=None,
        selection=None,
        device_index=-1,
        scalar_type=2,
    ):
        row_count = len(values)
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode(errors="replace"))
        keepalive = []
        try:
            resident_values = _i64(values) if scalar_type == 2 else _i32(values)
            resident_validity = _u8(validity or [1] * row_count)
            keepalive.extend([resident_values, resident_validity])
            timestamp_slot = ctypes.c_int32(-1)
            status = self.library.tqex_batch_add_column(
                batch,
                ctypes.cast(resident_values, ctypes.c_void_p),
                scalar_type,
                resident_validity,
                ctypes.byref(timestamp_slot),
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
            return batch, timestamp_slot.value, keepalive
        except Exception:
            self.library.tqex_batch_destroy(batch)
            raise

    def export(
        self,
        batch,
        slot,
        *,
        descending,
        nulls_first,
        limit,
        offset,
        capacity=32,
    ):
        buckets = (ctypes.c_int64 * capacity)()
        validity = (ctypes.c_uint8 * capacity)()
        counts = (ctypes.c_int64 * capacity)()
        written = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        spec = TemporalCountOrderSpec(descending, nulls_first)
        status = (
            self.library.tqex_temporal_count_once_export_minute_ordered_window(
                batch,
                slot,
                ctypes.byref(spec),
                limit,
                offset,
                buckets if capacity else None,
                validity if capacity else None,
                counts if capacity else None,
                capacity,
                ctypes.byref(written),
                error,
                len(error),
            )
        )
        rows = [
            (buckets[index] if validity[index] else None, counts[index])
            for index in range(max(0, written.value))
        ]
        return status, rows, written.value, error.value.decode(errors="replace")

    def assert_temporal_boundaries(self, device_index):
        values = [
            TIMESTAMP_INFINITY,
            -TIMESTAMP_INFINITY,
            -120_000_001,
            -120_000_000,
            -1,
            -1,
            0,
            59_999_999,
            60_000_000,
            42,
            99,
        ]
        validity = [1] * 9 + [0, 0]
        selection = [1] * 10 + [0]
        batch, slot, _ = self.create_batch(
            values,
            validity=validity,
            selection=selection,
            device_index=device_index,
        )
        try:
            status, rows, written, error = self.export(
                batch,
                slot,
                descending=0,
                nulls_first=1,
                limit=10,
                offset=0,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 8)
            self.assertEqual(
                rows,
                [
                    (None, 1),
                    (-TIMESTAMP_INFINITY, 1),
                    (-3 * MICROS_PER_MINUTE, 1),
                    (-2 * MICROS_PER_MINUTE, 1),
                    (-MICROS_PER_MINUTE, 2),
                    (0, 2),
                    (MICROS_PER_MINUTE, 1),
                    (TIMESTAMP_INFINITY, 1),
                ],
            )

            status, rows, written, error = self.export(
                batch,
                slot,
                descending=1,
                nulls_first=0,
                limit=3,
                offset=2,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(written, 3)
            self.assertEqual(
                rows,
                [
                    (0, 2),
                    (-MICROS_PER_MINUTE, 2),
                    (-2 * MICROS_PER_MINUTE, 1),
                ],
            )
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_version_cpu_health_and_temporal_boundaries(self):
        self.assertEqual(
            self.library.tqex_temporal_count_once_c_api_version(), 1
        )
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)
        self.assert_temporal_boundaries(-1)

    def test_empty_selection_and_offset_beyond_groups(self):
        batch, slot, _ = self.create_batch(
            [-1, 0, TIMESTAMP_INFINITY], selection=[0, 0, 0]
        )
        try:
            status, rows, written, error = self.export(
                batch,
                slot,
                descending=0,
                nulls_first=0,
                limit=10,
                offset=0,
                capacity=0,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((rows, written), ([], 0))
        finally:
            self.library.tqex_batch_destroy(batch)

        batch, slot, _ = self.create_batch([-1, 0, 1])
        try:
            status, rows, written, error = self.export(
                batch,
                slot,
                descending=0,
                nulls_first=0,
                limit=10,
                offset=100,
                capacity=0,
            )
            self.assertEqual(status, 0, error)
            self.assertEqual((rows, written), ([], 0))
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_flags_bounds_capacity_and_scalar_type_fail_closed(self):
        batch, slot, _ = self.create_batch([0, 60_000_000])
        try:
            status, _, _, error = self.export(
                batch,
                slot,
                descending=2,
                nulls_first=0,
                limit=10,
                offset=0,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("boolean", error)
            status, _, _, error = self.export(
                batch,
                slot,
                descending=0,
                nulls_first=0,
                limit=10001,
                offset=0,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("bounded range", error)
            status, _, _, error = self.export(
                batch,
                slot,
                descending=0,
                nulls_first=0,
                limit=2,
                offset=0,
                capacity=1,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("capacity", error)
        finally:
            self.library.tqex_batch_destroy(batch)

        batch, slot, _ = self.create_batch([1, 2], scalar_type=1)
        try:
            status, _, _, error = self.export(
                batch,
                slot,
                descending=0,
                nulls_first=0,
                limit=2,
                offset=0,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("INT64 TIMESTAMP", error)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_cuda_exact_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        available, error = self.backend_available(0)
        if not available:
            self.skipTest(error or "native CUDA backend is not available")
        self.assert_temporal_boundaries(0)


if __name__ == "__main__":
    unittest.main()
