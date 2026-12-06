"""Independent filter graph ownership, mask refresh and admission contracts."""

import ctypes
import unittest

import torch

from test_workloads.clickbench import test_libtorch_batch_c_api as batch_api

FilterClause = batch_api.FilterClause


class FilterGraphMetrics(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
        ("captured", ctypes.c_int32), ("last_replay_used_graph", ctypes.c_int32),
        ("row_count", ctypes.c_int64), ("clause_count", ctypes.c_int64),
        ("replay_count", ctypes.c_int64), ("fixed_mask_bytes", ctypes.c_int64),
        ("retained_source_bytes", ctypes.c_int64), ("private_pool_bytes", ctypes.c_int64),
        ("reserved_bytes", ctypes.c_int64), ("build_estimated_tensor_bytes", ctypes.c_int64),
    ]


class FilterGraphCApiTests(unittest.TestCase):
    create_batch = batch_api.ResidentBatchCApiTests.create_batch
    add_column = batch_api.ResidentBatchCApiTests.add_column
    export_selection = batch_api.ResidentBatchCApiTests.export_selection
    intersect_bool_selection = batch_api.ResidentBatchCApiTests.intersect_bool_selection
    capture_page = batch_api.ResidentBatchCApiTests.capture_page
    attach_page = batch_api.ResidentBatchCApiTests.attach_page

    @classmethod
    def setUpClass(cls):
        batch_api.ResidentBatchCApiTests.setUpClass()
        cls.library = batch_api.ResidentBatchCApiTests.library
        lib = cls.library
        if not hasattr(lib, "tqex_filter_graph_c_api_version"):
            raise AssertionError("built LibTorch library has no independent filter graph ABI")
        lib.tqex_filter_graph_c_api_version.restype = ctypes.c_uint32
        lib.tqex_filter_graph_estimate.argtypes = [ctypes.c_void_p, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p, ctypes.c_size_t]
        lib.tqex_filter_graph_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_uint64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
        lib.tqex_filter_graph_replay.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_uint64,
            ctypes.c_char_p, ctypes.c_size_t]
        lib.tqex_filter_graph_get_metrics.argtypes = [ctypes.c_void_p,
            ctypes.POINTER(FilterGraphMetrics), ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        lib.tqex_filter_graph_destroy.argtypes = [ctypes.c_void_p]
        lib.tqex_filter_graph_destroy.restype = None
        for name in ("estimate", "create", "replay", "get_metrics"):
            getattr(lib, "tqex_filter_graph_" + name).restype = ctypes.c_int32

    def _filter(self, clauses, device):
        raw = ctypes.c_void_p()
        error = ctypes.create_string_buffer(256)
        array = (FilterClause * len(clauses))(*clauses)
        status = self.library.tqex_filter_state_create(
            array, len(array), len(array) - 1, device, ctypes.byref(raw), error, len(error))
        self.assertEqual(status, 0, error.value.decode())
        self.addCleanup(self.library.tqex_filter_state_destroy, raw)
        return raw

    @staticmethod
    def _comparison(kind=1, value=2, column=0):
        literal = ctypes.c_int64(value)
        clause = FilterClause(kind=1, column_index=column, compare_kind=kind, scalar_type=2,
                              scalar_value=ctypes.cast(ctypes.pointer(literal), ctypes.c_void_p),
                              left_index=-1, right_index=-1)
        return clause, literal

    def _create(self, program, batch, slots=(0,), snapshot=7, budget=256 * 1024**2):
        raw = ctypes.c_void_p(123)
        error = ctypes.create_string_buffer(256)
        mapping = (ctypes.c_int32 * len(slots))(*slots)
        status = self.library.tqex_filter_graph_create(program, batch, mapping, len(slots),
            snapshot, budget, ctypes.byref(raw), error, len(error))
        if status == 0:
            self.addCleanup(self.library.tqex_filter_graph_destroy, raw)
        else:
            self.assertIsNone(raw.value, error.value.decode())
        return status, raw, error.value.decode()

    def _replay(self, graph, program, batch, slots=(0,), snapshot=7):
        error = ctypes.create_string_buffer(256)
        mapping = (ctypes.c_int32 * len(slots))(*slots)
        status = self.library.tqex_filter_graph_replay(
            graph, program, batch, mapping, len(slots), snapshot, error, len(error))
        return status, error.value.decode()

    def _reset(self, batch):
        error = ctypes.create_string_buffer(256)
        self.assertEqual(self.library.tqex_batch_reset_selection(batch, error, len(error)), 0)

    def _metrics(self, graph):
        result = FilterGraphMetrics()
        error = ctypes.create_string_buffer(256)
        status = self.library.tqex_filter_graph_get_metrics(
            graph, ctypes.byref(result), ctypes.sizeof(result), error, len(error))
        self.assertEqual(status, 0, error.value.decode())
        self.assertEqual(result.struct_size, 80)
        self.assertEqual(result.abi_version, 1)
        return result

    def test_estimate_cpu_miss_and_no_partial_publication(self):
        self.assertEqual(ctypes.sizeof(FilterGraphMetrics), 80)
        self.assertEqual(self.library.tqex_filter_graph_c_api_version(), 1)
        clause, literal = self._comparison()
        program = self._filter([clause], -1)
        masks, build = ctypes.c_int64(-1), ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(256)
        self.assertEqual(self.library.tqex_filter_graph_estimate(
            program, 8, ctypes.byref(masks), ctypes.byref(build), error, len(error)), 0)
        self.assertEqual(masks.value, 16)
        self.assertGreater(build.value, masks.value)
        self.assertEqual(self.library.tqex_filter_graph_estimate(
            program, 2097153, ctypes.byref(masks), ctypes.byref(build), error, len(error)), 2)
        self.assertEqual((masks.value, build.value), (0, 0))
        batch = self.create_batch(8)
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        self.add_column(batch, 2, list(range(8)))
        status, _, reason = self._create(program, batch)
        self.assertEqual(status, 2, reason)
        self.assertIn("CUDA_REQUIRED", reason)
        status, _, reason = self._create(program, batch, budget=0)
        self.assertEqual(status, 2, reason)
        self.assertIn("BUILD_BUDGET", reason)
        self.assertEqual(self.export_selection(batch), list(range(8)))
        self.assertEqual(self._create(program, batch, snapshot=0)[0], 1)
        self.library.tqex_filter_graph_destroy(None)

    def test_small_in_limit_and_not_node_fail_closed(self):
        values = (ctypes.c_int64 * 17)(*range(17))
        clause = FilterClause(kind=4, column_index=0, scalar_type=2,
            in_values=ctypes.cast(values, ctypes.c_void_p), in_value_count=17,
            left_index=-1, right_index=-1)
        program = self._filter([clause], -1)
        masks, build = ctypes.c_int64(-1), ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(256)
        self.assertEqual(self.library.tqex_filter_graph_estimate(
            program, 8, ctypes.byref(masks), ctypes.byref(build), error, len(error)), 2)
        self.assertIn("IN_LIMIT", error.value.decode())
        # The public predicate ABI has no generic NOT node. It must not be
        # accepted as a complement of a two-valued WHERE mask (incorrect 3VL).
        raw = ctypes.c_void_p(123)
        invalid = (FilterClause * 1)(FilterClause(kind=7))
        status = self.library.tqex_filter_state_create(
            invalid, 1, 0, -1, ctypes.byref(raw), error, len(error))
        self.assertEqual(status, 1)
        self.assertIsNone(raw.value)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_replay_refreshes_masks_and_rejects_literal_snapshot_and_source_changes(self):
        values = [-1, 2, 3, 6, 0, 2, 9, 6]
        valid = [1, 1, 1, 1, 0, 0, 1, 1]
        batch = self.create_batch(8, 0)
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        self.add_column(batch, 2, values, valid)
        mask_slot = self.add_column(batch, 5, [1, 0, 1, 0, 1, 1, 0, 1])
        clause, literal = self._comparison(kind=2)  # SQL <> excludes NULLs.
        program = self._filter([clause], 0)
        self.intersect_bool_selection(batch, mask_slot)
        before = self.export_selection(batch)
        status, graph, reason = self._create(program, batch)
        self.assertEqual(status, 0, reason)
        self.assertEqual(self.export_selection(batch), before)
        for selected in (before, list(range(8)), before):
            self._reset(batch)
            if selected == before:
                self.intersect_bool_selection(batch, mask_slot)
            status, reason = self._replay(graph, program, batch)
            self.assertEqual(status, 0, reason)
            self.assertEqual(self.export_selection(batch),
                             [i for i in selected if valid[i] and values[i] != 2])
        same = self._filter([clause], 0)
        self._reset(batch)
        self.assertEqual(self._replay(graph, same, batch)[0], 0)
        other_clause, other_literal = self._comparison(kind=2, value=3)
        other = self._filter([other_clause], 0)
        for current, snapshot in [(other, 7), (same, 8)]:
            self._reset(batch)
            self.assertEqual(self._replay(graph, current, batch, snapshot=snapshot)[0], 2)
            self.assertEqual(self.export_selection(batch), list(range(8)))
        cloned = self.create_batch(8, 0)
        self.addCleanup(self.library.tqex_batch_destroy, cloned)
        self.add_column(cloned, 2, values, valid)
        self.assertEqual(self._replay(graph, same, cloned)[0], 2)
        self.assertEqual(self.export_selection(cloned), list(range(8)))
        metrics = self._metrics(graph)
        self.assertEqual(metrics.replay_count, 4)
        self.assertEqual(metrics.captured, 1)
        self.assertEqual(metrics.last_replay_used_graph, 1)
        self.assertEqual(metrics.fixed_mask_bytes, 16)
        self.assertGreater(metrics.private_pool_bytes, 0)
        self.assertEqual(metrics.reserved_bytes, metrics.fixed_mask_bytes +
                         metrics.retained_source_bytes + metrics.private_pool_bytes)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_small_in_empty_in_and_nullable_boolean_combinations(self):
        values = [-1, 2, 3, 6, 0, 2, 9, 6]
        valid = [1, 1, 1, 1, 0, 0, 1, 1]
        batch = self.create_batch(8, 0)
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        self.add_column(batch, 2, values, valid)
        in_values = (ctypes.c_int64 * 2)(-1, 6)
        membership = FilterClause(kind=4, column_index=0, scalar_type=2,
            in_values=ctypes.cast(in_values, ctypes.c_void_p), in_value_count=2,
            left_index=-1, right_index=-1)
        is_null = FilterClause(kind=2, column_index=0, left_index=-1, right_index=-1)
        not_null = FilterClause(kind=3, column_index=0, left_index=-1, right_index=-1)
        empty_in = FilterClause(kind=4, column_index=0, scalar_type=2, in_value_count=0,
                                left_index=-1, right_index=-1)
        cases = [
            ([membership, is_null, FilterClause(kind=6, left_index=0, right_index=1)],
             [i for i in range(8) if not valid[i] or values[i] in (-1, 6)]),
            ([membership, not_null, FilterClause(kind=5, left_index=0, right_index=1)],
             [i for i in range(8) if valid[i] and values[i] in (-1, 6)]),
            ([empty_in], []),
        ]
        for clauses, expected in cases:
            with self.subTest(expected=expected):
                program = self._filter(clauses, 0)
                status, graph, reason = self._create(program, batch)
                self.assertEqual(status, 0, reason)
                for _ in range(2):
                    self._reset(batch)
                    self.assertEqual(self._replay(graph, program, batch)[0], 0)
                    self.assertEqual(self.export_selection(batch), expected)
                # The existing eager path remains the semantic baseline.
                self._reset(batch)
                mapping = (ctypes.c_int32 * 1)(0)
                error = ctypes.create_string_buffer(256)
                self.assertEqual(self.library.tqex_filter_state_evaluate_batch(
                    program, batch, mapping, 1, error, len(error)), 0, error.value.decode())
                self.assertEqual(self.export_selection(batch), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_pins_source_and_literal_owners_after_original_handles_die(self):
        batch = self.create_batch(8, 0)
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        self.add_column(batch, 2, list(range(8)))
        page = self.capture_page(batch, 0)
        self.addCleanup(self.library.tqex_column_page_destroy, page)
        clause, literal = self._comparison(kind=6, value=3)
        program = self._filter([clause], 0)
        same_program = self._filter([clause], 0)
        status, graph, reason = self._create(program, batch)
        self.assertEqual(status, 0, reason)
        alias = self.create_batch(8, 0)
        self.addCleanup(self.library.tqex_batch_destroy, alias)
        self.attach_page(alias, page)
        # Existing handles may disappear; the graph holds aliases and its own
        # compiled tensor owners, not dangling input/program pointers.
        self.library.tqex_batch_destroy(batch)
        batch.value = None
        self.library.tqex_filter_state_destroy(program)
        program.value = None
        self.library.tqex_column_page_destroy(page)
        page.value = None
        literal.value = 99
        self.assertEqual(self._replay(graph, same_program, alias)[0], 0)
        self.assertEqual(self.export_selection(alias), [3, 4, 5, 6, 7])
        self._reset(alias)
        self.assertEqual(self._replay(graph, same_program, alias)[0], 0)
        self.assertEqual(self.export_selection(alias), [3, 4, 5, 6, 7])
        self.library.tqex_filter_graph_destroy(graph)
        graph.value = None
        # Caller mask is an independent copy and survives program destruction.
        self.assertEqual(self.export_selection(alias), [3, 4, 5, 6, 7])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_post_capture_budget_failure_leaves_no_active_private_pool(self):
        batch = self.create_batch(8, 0)
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        self.add_column(batch, 2, list(range(8)))
        clause, literal = self._comparison(kind=6)
        program = self._filter([clause], 0)
        status, graph, reason = self._create(program, batch)
        self.assertEqual(status, 0, reason)
        metrics = self._metrics(graph)
        minimum = metrics.build_estimated_tensor_bytes + metrics.retained_source_bytes
        if minimum >= metrics.reserved_bytes:
            self.skipTest("allocator granularity does not expose a post-capture admission gap")
        pools = {tuple(segment["segment_pool_id"]) for segment in torch.cuda.memory_snapshot()
                 if segment["device"] == 0}
        for _ in range(2):
            status, failed, reason = self._create(program, batch, budget=minimum)
            self.assertEqual(status, 2, reason)
            self.assertIsNone(failed.value)
            self.assertIn("RESIDENT_BUDGET", reason)
            torch.cuda.synchronize()
            active = sum(segment["active_size"] for segment in torch.cuda.memory_snapshot()
                         if segment["device"] == 0 and
                         tuple(segment["segment_pool_id"]) != (0, 0) and
                         tuple(segment["segment_pool_id"]) not in pools)
            self.assertEqual(active, 0)
            self.assertEqual(self.export_selection(batch), list(range(8)))
