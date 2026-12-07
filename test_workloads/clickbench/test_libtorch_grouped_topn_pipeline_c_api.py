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
PIPELINE_SOURCE = (
    PROJECT_ROOT / "native" / "src" / "tqex_grouped_topn_pipeline_c_api.cpp"
)
PIPELINE_HEADER = (
    PROJECT_ROOT / "native" / "include" / "tqex_grouped_topn_pipeline_c_api.h"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class BatchState(ctypes.Structure):
    pass


class PipelineState(ctypes.Structure):
    pass


class PipelineSpec(ctypes.Structure):
    _fields_ = [
        ("key_slots", ctypes.c_int32 * 2),
        ("key_scalar_types", ctypes.c_int32 * 2),
        ("key_min_values", ctypes.c_int64 * 2),
        ("key_max_values", ctypes.c_int64 * 2),
        ("sum_slot", ctypes.c_int32),
        ("sum_scalar_type", ctypes.c_int32),
        ("sum_min_value", ctypes.c_int64),
        ("sum_max_value", ctypes.c_int64),
        ("avg_slot", ctypes.c_int32),
        ("avg_scalar_type", ctypes.c_int32),
        ("avg_min_value", ctypes.c_int64),
        ("avg_max_value", ctypes.c_int64),
        ("max_input_rows", ctypes.c_int64),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("order_descending", ctypes.c_int32),
    ]


class PipelineRow(ctypes.Structure):
    _fields_ = [
        ("key0", ctypes.c_int64),
        ("key1", ctypes.c_int64),
        ("count", ctypes.c_int64),
        ("sum", ctypes.c_int64),
        ("avg_sum", ctypes.c_int64),
        ("avg_count", ctypes.c_int64),
        ("avg_value", ctypes.c_double),
    ]


class PipelineMetrics(ctypes.Structure):
    _fields_ = [
        ("prepared", ctypes.c_int32),
        ("capture_attempted", ctypes.c_int32),
        ("captured", ctypes.c_int32),
        ("capture_fallback", ctypes.c_int32),
        ("last_replay_used_graph", ctypes.c_int32),
        ("row_count", ctypes.c_int64),
        ("selected_row_count", ctypes.c_int64),
        ("active_group_count", ctypes.c_int64),
        ("output_row_count", ctypes.c_int64),
        ("eager_replay_count", ctypes.c_int64),
        ("graph_replay_count", ctypes.c_int64),
        ("resident_payload_bytes", ctypes.c_int64),
        ("capture_key", ctypes.c_uint64),
    ]


def _i32(values):
    return (ctypes.c_int32 * len(values))(*values)


def _i64(values):
    return (ctypes.c_int64 * len(values))(*values)


def _u8(values):
    return (ctypes.c_uint8 * len(values))(*values)


def _build_library():
    build_dir = Path(tempfile.mkdtemp(prefix="tqex_grouped_topn_pipeline_"))
    output = build_dir / "libtqex_grouped_topn_pipeline_c_api.so"
    torch_lib = Path(library_paths()[0])
    libraries = ["-lc10", "-ltorch_cpu", "-ltorch"]
    definitions = []
    if torch.version.cuda is not None:
        libraries.extend(["-ltorch_cuda", "-lc10_cuda"])
        definitions.append("-DTQEX_HAS_CUDA_GRAPH=1")
    command = [
        os.environ.get("CXX", "c++"),
        "-std=c++20",
        "-O2",
        "-fPIC",
        *definitions,
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-I{PIPELINE_HEADER.parent}",
        f"-I{PIPELINE_SOURCE.parent}",
        *(f"-I{path}" for path in include_paths()),
        str(BATCH_SOURCE),
        str(PIPELINE_SOURCE),
        "-shared",
        "-o",
        str(output),
        f"-L{torch_lib}",
        "-Wl,-rpath," + str(torch_lib),
        *libraries,
    ]
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)
    return build_dir, output


class LibtorchGroupedTopNPipelineCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_dir = None
        path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", DEFAULT_LIBRARY))
        try:
            library = ctypes.CDLL(str(path))
            library.tqex_grouped_topn_pipeline_c_api_version.restype = (
                ctypes.c_uint32
            )
            if library.tqex_grouped_topn_pipeline_c_api_version() != 1:
                raise AttributeError("grouped Top-N pipeline ABI mismatch")
        except (OSError, AttributeError):
            cls._build_dir, path = _build_library()
            library = ctypes.CDLL(str(path))
        cls.library = library
        cls._bind_functions()

    @classmethod
    def _bind_functions(cls):
        lib = cls.library
        lib.tqex_grouped_topn_pipeline_c_api_version.restype = ctypes.c_uint32
        lib.tqex_grouped_topn_pipeline_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_topn_pipeline_backend_available.restype = ctypes.c_int32
        lib.tqex_grouped_topn_pipeline_state_create.argtypes = [
            ctypes.POINTER(PipelineSpec),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(PipelineState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_topn_pipeline_state_create.restype = ctypes.c_int32
        lib.tqex_grouped_topn_pipeline_state_prepare_batch.argtypes = [
            ctypes.POINTER(PipelineState),
            ctypes.POINTER(BatchState),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_topn_pipeline_state_prepare_batch.restype = ctypes.c_int32
        lib.tqex_grouped_topn_pipeline_state_capture.argtypes = [
            ctypes.POINTER(PipelineState),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_topn_pipeline_state_capture.restype = ctypes.c_int32
        lib.tqex_grouped_topn_pipeline_state_replay.argtypes = [
            ctypes.POINTER(PipelineState),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_topn_pipeline_state_replay.restype = ctypes.c_int32
        lib.tqex_grouped_topn_pipeline_state_export.argtypes = [
            ctypes.POINTER(PipelineState),
            ctypes.POINTER(PipelineRow),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_topn_pipeline_state_export.restype = ctypes.c_int32
        lib.tqex_grouped_topn_pipeline_state_metrics.argtypes = [
            ctypes.POINTER(PipelineState),
            ctypes.POINTER(PipelineMetrics),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tqex_grouped_topn_pipeline_state_metrics.restype = ctypes.c_int32
        lib.tqex_grouped_topn_pipeline_state_destroy.argtypes = [
            ctypes.POINTER(PipelineState)
        ]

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
            self.library.tqex_grouped_topn_pipeline_backend_available,
            device_index,
        )

    def _create_batch(self, device_index=-1, validity=None, row_count=8):
        key0_values = [1, 1, 1, 2, 2, 3, 3, 4]
        key1_values = [10, 10, 10, 20, 20, 30, 30, 40]
        sum_values = [1, 2, 3, 4, 5, 6, 7, 8]
        avg_values = [100, 200, 300, 400, 500, 600, 800, 900]
        selection = [1, 1, 1, 1, 1, 1, 0, 0]
        if row_count != 8:
            key0_values = [i % 65536 for i in range(row_count)]
            key1_values = [i % 32768 for i in range(row_count)]
            sum_values = [i % 9 for i in range(row_count)]
            avg_values = [i % 999 for i in range(row_count)]
            selection = [1] * row_count
        buffers = [
            _i32(key0_values),
            _i64(key1_values),
            _i32(sum_values),
            _i32(avg_values),
            _u8(selection),
        ]
        batch = ctypes.POINTER(BatchState)()
        status, error = self._call(
            self.library.tqex_batch_create,
            len(key0_values),
            device_index,
            ctypes.byref(batch),
        )
        self.assertEqual(status, 0, error)
        slots = []
        scalar_types = [1, 2, 1, 1, 5]
        valid_buffers = []
        try:
            for index, (buffer, scalar_type) in enumerate(
                zip(buffers, scalar_types)
            ):
                slot = ctypes.c_int32(-1)
                valid = None
                if validity is not None and index == 2:
                    valid_buffer = _u8(validity)
                    valid_buffers.append(valid_buffer)
                    valid = valid_buffer
                status, error = self._call(
                    self.library.tqex_batch_add_column,
                    batch,
                    ctypes.cast(buffer, ctypes.c_void_p),
                    scalar_type,
                    valid,
                    ctypes.byref(slot),
                )
                self.assertEqual(status, 0, error)
                slots.append(slot.value)
            status, error = self._call(
                self.library.tqex_batch_intersect_selection_bool_slot,
                batch,
                slots[4],
            )
            self.assertEqual(status, 0, error)
        except Exception:
            self.library.tqex_batch_destroy(batch)
            raise
        return batch, buffers, slots

    @staticmethod
    def _spec(slots, limit=3):
        spec = PipelineSpec()
        spec.key_slots[:] = slots[:2]
        spec.key_scalar_types[:] = [1, 2]
        spec.key_min_values[:] = [0, 0]
        spec.key_max_values[:] = [10, 100]
        spec.sum_slot = slots[2]
        spec.sum_scalar_type = 1
        spec.sum_min_value = 0
        spec.sum_max_value = 10
        spec.avg_slot = slots[3]
        spec.avg_scalar_type = 1
        spec.avg_min_value = 0
        spec.avg_max_value = 1000
        spec.max_input_rows = 64
        spec.limit = limit
        spec.offset = 0
        spec.order_descending = 1
        return spec

    def _create_state(self, spec, device_index):
        state = ctypes.POINTER(PipelineState)()
        status, error = self._call(
            self.library.tqex_grouped_topn_pipeline_state_create,
            ctypes.byref(spec),
            device_index,
            ctypes.byref(state),
        )
        self.assertEqual(status, 0, error)
        return state

    def _prepare(self, state, batch):
        status, error = self._call(
            self.library.tqex_grouped_topn_pipeline_state_prepare_batch,
            state,
            batch,
        )
        return status, error

    def _replay(self, state):
        return self._call(
            self.library.tqex_grouped_topn_pipeline_state_replay, state
        )

    def _capture(self, state):
        return self._call(
            self.library.tqex_grouped_topn_pipeline_state_capture, state
        )

    def _export(self, state, capacity=100):
        rows = (PipelineRow * capacity)()
        written = ctypes.c_int64(0)
        status, error = self._call(
            self.library.tqex_grouped_topn_pipeline_state_export,
            state,
            rows,
            capacity,
            ctypes.byref(written),
        )
        return status, list(rows[: written.value]), error

    def _metrics(self, state):
        metrics = PipelineMetrics()
        status, error = self._call(
            self.library.tqex_grouped_topn_pipeline_state_metrics,
            state,
            ctypes.byref(metrics),
        )
        self.assertEqual(status, 0, error)
        return metrics

    @staticmethod
    def _packed_rows(rows):
        return [
            (
                row.key0,
                row.key1,
                row.count,
                row.sum,
                row.avg_sum,
                row.avg_count,
                row.avg_value,
            )
            for row in rows
        ]

    def test_cpu_eager_exact_and_metrics(self):
        batch, buffers, slots = self._create_batch()
        state = self._create_state(self._spec(slots), -1)
        try:
            status, error = self._prepare(state, batch)
            self.assertEqual(status, 0, error)
            metrics = self._metrics(state)
            self.assertEqual(metrics.prepared, 1)
            self.assertEqual(metrics.row_count, 8)
            self.assertEqual(metrics.selected_row_count, 6)
            self.assertEqual(metrics.active_group_count, 3)
            self.assertEqual(metrics.output_row_count, 3)
            self.assertGreater(metrics.resident_payload_bytes, 0)
            # The resident program owns 528 tensor bytes and pins all eight
            # source rows (168 bytes), including rows omitted by selection.
            self.assertGreaterEqual(metrics.resident_payload_bytes, 528 + 168)
            self.assertNotEqual(metrics.capture_key, 0)

            status, error = self._replay(state)
            self.assertEqual(status, 0, error)
            status, rows, error = self._export(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(
                self._packed_rows(rows),
                [
                    (1, 10, 3, 6, 600, 3, 200.0),
                    (2, 20, 2, 9, 900, 2, 450.0),
                    (3, 30, 1, 6, 600, 1, 600.0),
                ],
            )
            metrics = self._metrics(state)
            self.assertEqual(metrics.eager_replay_count, 1)
            self.assertEqual(metrics.graph_replay_count, 0)
            self.assertEqual(metrics.last_replay_used_graph, 0)
        finally:
            self.library.tqex_grouped_topn_pipeline_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
            del buffers

    def test_cpu_capture_soft_falls_back_to_same_shape_eager(self):
        batch, buffers, slots = self._create_batch()
        state = self._create_state(self._spec(slots), -1)
        try:
            status, error = self._prepare(state, batch)
            self.assertEqual(status, 0, error)
            status, error = self._capture(state)
            self.assertEqual(status, 0, error)
            status, error = self._replay(state)
            self.assertEqual(status, 0, error)
            status, rows, error = self._export(state)
            self.assertEqual(status, 0, error)
            self.assertEqual([row.count for row in rows], [3, 2, 1])
            metrics = self._metrics(state)
            self.assertEqual(metrics.capture_attempted, 1)
            self.assertEqual(metrics.captured, 0)
            self.assertEqual(metrics.capture_fallback, 1)
            self.assertEqual(metrics.last_replay_used_graph, 0)
        finally:
            self.library.tqex_grouped_topn_pipeline_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
            del buffers

    def test_prepare_rejects_nullable_sum_input(self):
        batch, buffers, slots = self._create_batch(
            validity=[1, 1, 0, 1, 1, 1, 1, 1]
        )
        state = self._create_state(self._spec(slots), -1)
        try:
            status, error = self._prepare(state, batch)
            self.assertEqual(status, 1)
            self.assertIn("non-NULL", error)
        finally:
            self.library.tqex_grouped_topn_pipeline_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
            del buffers

    def test_cpu_exact_lexicographic_fallback_handles_q32_width_product(self):
        batch, buffers, slots = self._create_batch()
        spec = self._spec(slots)
        spec.key_min_values[:] = [-(1 << 63), -(1 << 63)]
        spec.key_max_values[:] = [(1 << 63) - 1, (1 << 63) - 1]
        spec.key_scalar_types[:] = [2, 2]
        # The fixture's first key is physically INT32, so widen it in a fresh
        # batch while preserving the exact Q31-like tuple/result shape.
        self.library.tqex_batch_destroy(batch)
        key0 = _i64([1, 1, 1, 2, 2, 3, 3, 4])
        key1 = _i64([10, 10, 10, 20, 20, 30, 30, 40])
        sums = _i32([1, 2, 3, 4, 5, 6, 7, 8])
        avgs = _i32([100, 200, 300, 400, 500, 600, 800, 900])
        selection = _u8([1, 1, 1, 1, 1, 1, 0, 0])
        buffers = [key0, key1, sums, avgs, selection]
        batch = ctypes.POINTER(BatchState)()
        status, error = self._call(
            self.library.tqex_batch_create, 8, -1, ctypes.byref(batch)
        )
        self.assertEqual(status, 0, error)
        slots = []
        for data, scalar_type in zip(buffers, [2, 2, 1, 1, 5]):
            slot = ctypes.c_int32(-1)
            status, error = self._call(
                self.library.tqex_batch_add_column,
                batch,
                ctypes.cast(data, ctypes.c_void_p),
                scalar_type,
                None,
                ctypes.byref(slot),
            )
            self.assertEqual(status, 0, error)
            slots.append(slot.value)
        status, error = self._call(
            self.library.tqex_batch_intersect_selection_bool_slot,
            batch,
            slots[4],
        )
        self.assertEqual(status, 0, error)
        spec.key_slots[:] = slots[:2]
        spec.sum_slot = slots[2]
        spec.avg_slot = slots[3]
        state = self._create_state(spec, -1)
        try:
            status, error = self._prepare(state, batch)
            self.assertEqual(status, 0, error)
            status, error = self._replay(state)
            self.assertEqual(status, 0, error)
            status, rows, error = self._export(state)
            self.assertEqual(status, 0, error)
            self.assertEqual([row.count for row in rows], [3, 2, 1])
            self.assertEqual(
                [(row.key0, row.key1) for row in rows],
                [(1, 10), (2, 20), (3, 30)],
            )
        finally:
            self.library.tqex_grouped_topn_pipeline_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
            del buffers

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_capture_replays_twice_and_tears_down(self):
        available, error = self._backend_available(0)
        self.assertEqual(available, 1, error)
        batch, buffers, slots = self._create_batch(device_index=0)
        state = self._create_state(self._spec(slots), 0)
        try:
            status, error = self._prepare(state, batch)
            self.assertEqual(status, 0, error)
            prepared_metrics = self._metrics(state)
            first_key = prepared_metrics.capture_key
            pools_before = {
                tuple(segment["segment_pool_id"])
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == 0
            }
            status, error = self._capture(state)
            self.assertEqual(status, 0, error)
            metrics = self._metrics(state)
            self.assertEqual(metrics.captured, 1)
            self.assertEqual(metrics.capture_fallback, 0)
            new_private_segments = [
                segment for segment in torch.cuda.memory_snapshot()
                if segment["device"] == 0
                and tuple(segment["segment_pool_id"]) != (0, 0)
                and tuple(segment["segment_pool_id"]) not in pools_before
            ]
            # Test runs with exclusive GPU access. The newly created pool is
            # this program's pool; include inactive blocks and allocator slack.
            # A fully preallocated out-kernel shape can legitimately allocate
            # no private segments; accounting must still cover prepare storage.
            private_bytes = sum(segment["total_size"] for segment in new_private_segments)
            self.assertGreaterEqual(
                metrics.resident_payload_bytes,
                prepared_metrics.resident_payload_bytes + private_bytes,
            )

            outputs = []
            for _ in range(2):
                status, error = self._replay(state)
                self.assertEqual(status, 0, error)
                status, rows, error = self._export(state)
                self.assertEqual(status, 0, error)
                outputs.append(self._packed_rows(rows))
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(
                [row[2] for row in outputs[0]], [3, 2, 1]
            )
            metrics = self._metrics(state)
            self.assertEqual(metrics.capture_key, first_key)
            self.assertEqual(metrics.graph_replay_count, 2)
            self.assertEqual(metrics.last_replay_used_graph, 1)
        finally:
            self.library.tqex_grouped_topn_pipeline_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
            del buffers
        torch.cuda.synchronize()

    def _run_cuda_capture_failure(self, injection):
        batch, buffers, slots = self._create_batch(device_index=0)
        state = self._create_state(self._spec(slots), 0)
        previous = os.environ.get(injection)
        try:
            status, error = self._prepare(state, batch)
            self.assertEqual(status, 0, error)
            pools_before = {
                tuple(segment["segment_pool_id"])
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == 0
            }
            os.environ[injection] = "1"
            status, error = self._capture(state)
            self.assertEqual(status, 0, error)
            status, error = self._replay(state)
            self.assertEqual(status, 0, error)
            status, rows, error = self._export(state)
            self.assertEqual(status, 0, error)
            self.assertEqual([row.count for row in rows], [3, 2, 1])
            metrics = self._metrics(state)
            self.assertEqual(metrics.captured, 0)
            self.assertEqual(metrics.capture_fallback, 1)
            self.assertEqual(metrics.last_replay_used_graph, 0)
            torch.cuda.synchronize()
            new_private_segments = [
                segment for segment in torch.cuda.memory_snapshot()
                if segment["device"] == 0
                and tuple(segment["segment_pool_id"]) != (0, 0)
                and tuple(segment["segment_pool_id"]) not in pools_before
            ]
            # Check before destroying the live eager state: no output/member
            # may keep a failed graph's private allocations alive.
            self.assertEqual(sum(segment["active_size"] for segment in new_private_segments), 0)
        finally:
            if previous is None:
                os.environ.pop(injection, None)
            else:
                os.environ[injection] = previous
            self.library.tqex_grouped_topn_pipeline_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
            del buffers
        torch.cuda.synchronize()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_capture_failure_falls_back_to_exact_eager(self):
        self._run_cuda_capture_failure("TQEX_TEST_GROUPED_TOPN_PIPELINE_CAPTURE_FAIL")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_large_group_capture_charges_observed_private_segments(self):
        batch, buffers, slots = self._create_batch(device_index=0, row_count=131071)
        spec = self._spec(slots)
        spec.max_input_rows = 131071
        spec.key_max_values[:] = [65536, 32768]
        state = self._create_state(spec, 0)
        try:
            status, error = self._prepare(state, batch)
            self.assertEqual(status, 0, error)
            before = self._metrics(state).resident_payload_bytes
            pools = {tuple(s["segment_pool_id"]) for s in torch.cuda.memory_snapshot() if s["device"] == 0}
            status, error = self._capture(state)
            self.assertEqual(status, 0, error)
            metrics = self._metrics(state)
            self.assertEqual(metrics.captured, 1)
            private_bytes = sum(s["total_size"] for s in torch.cuda.memory_snapshot()
                                if s["device"] == 0 and tuple(s["segment_pool_id"]) != (0, 0)
                                and tuple(s["segment_pool_id"]) not in pools)
            # Algorithm/backend versions may still use fully preallocated out
            # kernels; measure the actual pool, without requiring an allocation.
            self.assertGreaterEqual(metrics.resident_payload_bytes, before + private_bytes)
        finally:
            self.library.tqex_grouped_topn_pipeline_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
            del buffers

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_accounting_failure_releases_private_pool_before_eager(self):
        self._run_cuda_capture_failure("TQEX_TEST_GROUPED_TOPN_PIPELINE_ACCOUNTING_FAIL")

    def test_header_and_replay_body_keep_capture_contract_explicit(self):
        header = PIPELINE_HEADER.read_text(encoding="utf-8")
        source = PIPELINE_SOURCE.read_text(encoding="utf-8")
        self.assertIn("TQEX_GROUPED_TOPN_PIPELINE_C_API_VERSION 1u", header)
        self.assertIn("at::cuda::CUDAGraph", source)
        replay_body = source.split("void ReplayOperations", 1)[1].split(
            "void ReplayEager", 1
        )[0]
        for forbidden in (
            ".item<",
            "at::kCPU",
            ".nonzero(",
            ".masked_select(",
        ):
            self.assertNotIn(forbidden, replay_body)


if __name__ == "__main__":
    unittest.main()
