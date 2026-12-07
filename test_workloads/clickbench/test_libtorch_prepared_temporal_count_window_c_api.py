"""Prepared temporal histogram: immutable input, exact windows and admission."""

from collections import Counter
import ctypes as C
import unittest

import torch

from test_workloads.clickbench import test_libtorch_batch_c_api as batch_api


MINUTE = 60_000_000
DAY = 86_400_000_000
INF = (1 << 63) - 1


class Spec(C.Structure):
    _fields_ = [(name, C.c_int32) for name in (
        "timestamp_slot", "descending", "nulls_first", "reserved")] + [
        (name, C.c_int64) for name in (
            "limit", "offset", "max_input_rows", "max_finite_buckets", "max_workspace_bytes")]


class Row(C.Structure):
    _fields_ = [("minute_bucket", C.c_int64), ("count", C.c_int64),
                ("key_validity", C.c_int32), ("reserved", C.c_int32)]


class Metrics(C.Structure):
    _fields_ = [(name, C.c_int32) for name in (
        "prepared", "captured", "capture_fallback", "last_replay_used_graph")] + [
        (name, C.c_int64) for name in (
            "row_count", "finite_bucket_count", "replay_count", "resident_payload_bytes", "private_pool_bytes")]


def oracle(values, validity, selected, spec):
    counts = Counter()
    for value, valid, keep in zip(values, validity, selected):
        if keep:
            bucket = None if not valid else value if value in (-INF, INF) else (value // MINUTE) * MINUTE
            counts[bucket] += 1
    keys = sorted((key for key in counts if key is not None), reverse=bool(spec.descending))
    if None in counts:
        keys = [None] + keys if spec.nulls_first else keys + [None]
    return [(key, counts[key]) for key in keys[spec.offset:spec.offset + spec.limit]]


class PreparedTemporalCountWindowTests(unittest.TestCase):
    create_batch = batch_api.ResidentBatchCApiTests.create_batch
    add_column = batch_api.ResidentBatchCApiTests.add_column
    capture_page = batch_api.ResidentBatchCApiTests.capture_page
    attach_page = batch_api.ResidentBatchCApiTests.attach_page
    intersect_bool_selection = batch_api.ResidentBatchCApiTests.intersect_bool_selection

    @classmethod
    def setUpClass(cls):
        batch_api.ResidentBatchCApiTests.setUpClass()
        cls.library = batch_api.ResidentBatchCApiTests.library
        cls.library.tqex_prepared_temporal_count_window_c_api_version.restype = C.c_uint32
        suffix = [C.c_char_p, C.c_size_t]
        for name, arguments in {
            "create": [C.POINTER(Spec), C.c_int32, C.POINTER(C.c_void_p)],
            "prepare": [C.c_void_p, C.c_void_p, C.c_uint64],
            "capture": [C.c_void_p],
            "replay": [C.c_void_p, C.c_void_p, C.c_uint64],
            "export": [C.c_void_p, C.POINTER(Row), C.c_int64, C.POINTER(C.c_int64)],
            "get_metrics": [C.c_void_p, C.POINTER(Metrics)],
        }.items():
            fn = getattr(cls.library, "tqex_prepared_temporal_count_window_" + name)
            fn.argtypes, fn.restype = arguments + suffix, C.c_int32
        cls.library.tqex_prepared_temporal_count_window_destroy.argtypes = [C.c_void_p]
        cls.library.tqex_prepared_temporal_count_window_destroy.restype = None

    def call(self, name, *args, status=0, reason=None):
        error = C.create_string_buffer(256)
        actual = getattr(self.library, "tqex_prepared_temporal_count_window_" + name)(
            *args, error, len(error))
        self.assertEqual(actual, status, error.value.decode())
        if reason is not None:
            self.assertIn(reason, error.value.decode())

    def spec(self, rows, descending=0, nulls_first=0, limit=10, offset=0,
             finite_buckets=65536, budget=64 << 20):
        return Spec(0, descending, nulls_first, 0, limit, offset, rows, finite_buckets, budget)

    def create(self, spec, device):
        state = C.c_void_p()
        self.call("create", C.byref(spec), device, C.byref(state))
        return state

    def metrics(self, state):
        result = Metrics()
        self.call("get_metrics", state, C.byref(result))
        return result

    def select(self, batch, selected):
        error = C.create_string_buffer(256)
        status = self.library.tqex_batch_reset_selection(batch, error, len(error))
        self.assertEqual(status, 0, error.value.decode())
        slot = self.add_column(batch, 5, selected)
        status, reason = self.intersect_bool_selection(batch, slot)
        self.assertEqual(status, 0, reason)

    def result(self, state, limit=10000):
        rows, written = (Row * limit)(), C.c_int64(-1)
        self.call("export", state, rows, limit, C.byref(written))
        self.assertTrue(all(rows[i].reserved == 0 for i in range(written.value)))
        return [(rows[i].minute_bucket if rows[i].key_validity else None, rows[i].count)
                for i in range(written.value)]

    def _run_windows(self, device):
        values = [-INF, -120_000_001, -MINUTE, -1, 0, MINUTE - 1, MINUTE, INF, -(1 << 63)]
        validity = [1] * 8 + [0]
        masks = [[1] * len(values), [0] * len(values),
                 [int(i in (0, 1, 3, 5, 8)) for i in range(len(values))]]
        for descending in (0, 1):
            for nulls_first in (0, 1):
                for offset in (0, 2, 10000):
                    with self.subTest(device=device, descending=descending,
                                      nulls_first=nulls_first, offset=offset):
                        batch = self.create_batch(len(values), device)
                        self.add_column(batch, 2, values, validity)
                        spec = self.spec(len(values), descending, nulls_first, 3, offset)
                        state = self.create(spec, device)
                        try:
                            # Preparing under an empty selection must still
                            # index every immutable valid row and special key.
                            self.select(batch, [0] * len(values))
                            self.call("prepare", state, batch, 73)
                            self.assertEqual(self.metrics(state).finite_bucket_count, 5)
                            for capture in (False, True):
                                if capture:
                                    self.call("capture", state)
                                    self.assertEqual(self.metrics(state).captured, int(device >= 0 and offset < 8))
                                before = self.metrics(state).resident_payload_bytes
                                for mask in masks:
                                    self.select(batch, mask)
                                    self.call("replay", state, batch, 73)
                                    self.assertEqual(self.result(state), oracle(values, validity, mask, spec))
                                    self.assertEqual(self.metrics(state).resident_payload_bytes, before)
                            last = self.result(state)
                            self.call("replay", state, batch, 74, status=1, reason="SNAPSHOT")
                            self.assertEqual(self.result(state), last)
                        finally:
                            self.library.tqex_prepared_temporal_count_window_destroy(state)
                            self.library.tqex_batch_destroy(batch)

    def test_cpu_exact_windows_and_capture_fallback(self):
        self._run_windows(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_graph_exact_windows_and_changed_selections(self):
        self._run_windows(0)

    def test_finite_domain_extremes_and_admission_cpu(self):
        minimum = -(1 << 63)
        lowest_full_day = -((-minimum) // DAY) * DAY
        for values, validity, extent, reason in (
            ([minimum], [1], 65536, "UNSAFE_FINITE_DOMAIN"),
            ([minimum + MINUTE], [1], 65536, "UNSAFE_FINITE_DOMAIN"),
            ([lowest_full_day - 1], [1], 65536, "UNSAFE_FINITE_DOMAIN"),
            ([lowest_full_day], [1], 1, None),
            ([INF - 1], [1], 1, None),
            ([0, 65536 * MINUTE], [1, 1], 65536, "DOMAIN_TOO_WIDE"),
            ([0, 65535 * MINUTE], [1, 1], 65536, None),
            ([0], [1], 0, "DOMAIN_TOO_WIDE"),
            ([-INF, INF, minimum], [1, 1, 0], 0, None),
            ([], [], 0, None),
        ):
            with self.subTest(values=values, extent=extent):
                batch = self.create_batch(len(values))
                self.add_column(batch, 2, values, validity)
                spec = self.spec(len(values), finite_buckets=extent)
                state = self.create(spec, -1)
                try:
                    self.call("prepare", state, batch, 71, status=2 if reason else 0, reason=reason)
                    if reason:
                        self.assertFalse(self.metrics(state).prepared)
                        self.call("replay", state, batch, 71, status=1)
                    else:
                        self.call("replay", state, batch, 71)
                        self.assertEqual(self.result(state), oracle(values, validity, [1] * len(values), spec))
                    self.call("prepare", state, batch, 71, status=1, reason="TRANSITION")
                finally:
                    self.library.tqex_prepared_temporal_count_window_destroy(state)
                    self.library.tqex_batch_destroy(batch)

    def test_budget_row_limit_and_invalid_device_cpu(self):
        self.assertEqual(self.library.tqex_prepared_temporal_count_window_c_api_version(), 1)
        self.assertEqual(C.sizeof(Row), 24)
        batch = self.create_batch(3)
        self.add_column(batch, 2, [0, 1, -1])
        try:
            for spec, reason in ((self.spec(3, budget=1), "PREPARE_BUDGET"),
                                 (self.spec(2), "ROW_LIMIT")):
                state = self.create(spec, -1)
                try:
                    self.call("prepare", state, batch, 1, status=2, reason=reason)
                finally:
                    self.library.tqex_prepared_temporal_count_window_destroy(state)
            spec = self.spec(3)
            for device in (-2, 128, 255, 256):
                state = C.c_void_p(1234)
                self.call("create", C.byref(spec), device, C.byref(state), status=1)
                self.assertIsNone(state.value)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_source_alias_ownership_and_rejected_clone_cpu(self):
        source = self.create_batch(3)
        alias = self.create_batch(3)
        clone = self.create_batch(3)
        slot = self.add_column(source, 2, [-1, 0, MINUTE], [1, 0, 1])
        self.add_column(clone, 2, [-1, 0, MINUTE], [1, 0, 1])
        page = self.capture_page(source, slot)
        self.attach_page(alias, page)
        state = self.create(self.spec(3), -1)
        try:
            self.call("prepare", state, source, 1)
            self.library.tqex_batch_destroy(source)
            source = None
            self.library.tqex_column_page_destroy(page)
            page = None
            self.call("replay", state, alias, 1)
            expected = [(-MINUTE, 1), (MINUTE, 1), (None, 1)]
            self.assertEqual(self.result(state), expected)
            self.call("replay", state, clone, 1, status=1, reason="SOURCE_IDENTITY")
            self.assertEqual(self.result(state), expected)
            self.select(alias, [0, 1, 0])
            self.call("replay", state, alias, 1)
            self.assertEqual(self.result(state), [(None, 1)])
        finally:
            self.library.tqex_prepared_temporal_count_window_destroy(state)
            if source:
                self.library.tqex_batch_destroy(source)
            if page:
                self.library.tqex_column_page_destroy(page)
            self.library.tqex_batch_destroy(alias)
            self.library.tqex_batch_destroy(clone)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_graph_pool_accounting_and_budget_fallback_cuda(self):
        n = 1024
        batch = self.create_batch(n, 0)
        self.add_column(batch, 2, [i % 3 for i in range(n)])
        try:
            for budget in (64 << 20, 2 << 20):
                state = self.create(self.spec(n, budget=budget), 0)
                try:
                    self.call("prepare", state, batch, 11)
                    base = self.metrics(state).resident_payload_bytes
                    pools = {tuple(s["segment_pool_id"]) for s in torch.cuda.memory_snapshot() if s["device"] == 0}
                    self.call("capture", state)
                    metrics = self.metrics(state)
                    self.assertLessEqual(metrics.resident_payload_bytes, budget)
                    self.assertEqual(metrics.resident_payload_bytes, base + metrics.private_pool_bytes)
                    if budget == 2 << 20:
                        self.assertFalse(metrics.captured)
                        self.assertTrue(metrics.capture_fallback)
                    self.call("replay", state, batch, 11)
                    self.assertEqual(self.result(state), [(0, n)])
                    segments = [s for s in torch.cuda.memory_snapshot() if s["device"] == 0
                                and tuple(s["segment_pool_id"]) != (0, 0)
                                and tuple(s["segment_pool_id"]) not in pools]
                    if metrics.captured:
                        self.assertEqual(metrics.private_pool_bytes, sum(s["total_size"] for s in segments))
                    else:
                        self.assertEqual(metrics.private_pool_bytes, 0)
                        self.assertEqual(sum(s["active_size"] for s in segments), 0)
                finally:
                    self.library.tqex_prepared_temporal_count_window_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)


if __name__ == "__main__":
    unittest.main()
