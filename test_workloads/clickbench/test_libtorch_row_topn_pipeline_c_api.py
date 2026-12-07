"""Prepared stable Top-N: changing selections, identity, budgets and capture."""
import ctypes as ct
import unittest
import pytest

import torch

from test_workloads.clickbench import test_libtorch_sort_c_api as sort_api


class Key(ct.Structure):
    _fields_ = [(name, ct.c_int32) for name in
                ("slot", "scalar_type", "descending", "nulls_first")]


class Spec(ct.Structure):
    _fields_ = [("key_count", ct.c_int32), ("keys", Key * 2),
                ("payload_slot", ct.c_int32), ("payload_scalar_type", ct.c_int32)] + [
        (name, ct.c_int64) for name in
        ("max_input_rows", "limit", "offset", "max_prepare_estimated_bytes", "max_retained_bytes")]


class Row(ct.Structure):
    _fields_ = [("row_index", ct.c_int64), ("payload_value", ct.c_int64),
                ("payload_valid", ct.c_int32), ("reserved", ct.c_int32)]


class Metrics(ct.Structure):
    _fields_ = [(name, ct.c_int32) for name in
                ("prepared", "capture_attempted", "captured", "capture_fallback",
                 "output_ready", "last_replay_used_graph")] + [
        (name, ct.c_int64) for name in
        ("row_count", "window_rows", "replay_count", "prepare_estimated_bytes",
         "base_retained_bytes", "private_pool_bytes", "retained_bytes")]


class RowTopNPipelineCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sort_api.SortCApiTests.setUpClass()
        cls.library = sort_api.SortCApiTests.library
        cls.support = sort_api.SortCApiTests()
        cls.support.library = cls.library
        lib = cls.library
        if not hasattr(lib, "tqex_row_topn_pipeline_create"):
            raise AssertionError("built library is missing row Top-N pipeline ABI")
        signatures = {
            "create": [ct.POINTER(Spec), ct.c_int32, ct.POINTER(ct.c_void_p)],
            "prepare": [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_uint64],
            "capture": [ct.c_void_p],
            "replay": [ct.c_void_p, ct.c_void_p, ct.c_uint64],
            "export": [ct.c_void_p, ct.POINTER(Row), ct.c_int64, ct.POINTER(ct.c_int64),
                       ct.POINTER(sort_api.DictionaryDomain)],
            "get_metrics": [ct.c_void_p, ct.POINTER(Metrics)],
        }
        for suffix, args in signatures.items():
            fn = getattr(lib, "tqex_row_topn_pipeline_" + suffix)
            fn.argtypes = args + [ct.c_char_p, ct.c_size_t]
            fn.restype = ct.c_int32
        lib.tqex_row_topn_pipeline_destroy.argtypes = [ct.c_void_p]
        lib.tqex_numeric_order_rank_create.argtypes = [
            ct.c_void_p, ct.c_int32, ct.c_int64, ct.c_int64,
            ct.POINTER(ct.c_void_p), ct.c_char_p, ct.c_size_t]
        lib.tqex_numeric_order_rank_destroy.argtypes = [ct.c_void_p]
        lib.tqex_batch_reset_selection.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t]

    def call(self, suffix, *args, reason=None):
        error = ct.create_string_buffer(512)
        status = getattr(self.library, "tqex_row_topn_pipeline_" + suffix)(*args, error, len(error))
        if reason is None:
            self.assertEqual(status, 0, error.value.decode())
        else:
            self.assertNotEqual(status, 0)
            self.assertIn(reason, error.value.decode())

    def metrics(self, state):
        metrics = Metrics()
        self.call("get_metrics", state, ct.byref(metrics))
        self.assertEqual(metrics.retained_bytes,
                         metrics.base_retained_bytes + metrics.private_pool_bytes)
        return metrics

    def export(self, state, reason=None):
        rows = (Row * 16)()
        count = ct.c_int64(-1)
        domain = sort_api.DictionaryDomain()
        self.call("export", state, rows, 16, ct.byref(count), ct.byref(domain), reason=reason)
        if reason:
            self.assertEqual(count.value, 0)
        result = [(row.row_index, row.payload_value, row.payload_valid, row.reserved)
                  for row in rows[:max(0, count.value)]]
        return result, domain

    def spec(self, keys, payload, n, limit=3, offset=1, prepare=1 << 28, retained=1 << 28):
        return Spec(len(keys), (Key * 2)(*keys), *payload, n, limit, offset, prepare, retained)

    def fixture(self, device, empty=False, domain_id=501, cardinality=3):
        numbers = [] if empty else [(1 << 63) - 1, -(1 << 63), -(1 << 63), 9, 0, 9]
        labels = [] if empty else [b"beta", b"alpha", b"alpha", None, b"", b"beta"]
        codes = [] if empty else [2, 1, 1, 0, 0, 2]
        batch = self.support.create_batch(len(numbers), device)
        self.addCleanup(self.library.tqex_batch_destroy, batch)
        num_values = (ct.c_int64 * len(numbers))(*numbers)
        num_valid = (ct.c_uint8 * len(numbers))(*([1, 1, 1, 0, 1, 1] if numbers else []))
        self.support.add_column(batch, num_values, 2, num_valid)
        self.support.add_string_column(batch, labels)
        self.support.attach_dictionary_domain(batch, 1, codes, domain_id, cardinality if numbers else 0)
        ids = (ct.c_int32 * len(numbers))(*range(len(numbers)))
        self.support.add_column(batch, ids, 1)
        return batch, numbers, labels, codes

    def rank(self, batch, slot):
        result = ct.c_void_p()
        error = ct.create_string_buffer(512)
        status = self.library.tqex_numeric_order_rank_create(
            batch, slot, 1 << 28, 1 << 28, ct.byref(result), error, len(error))
        self.assertEqual(status, 0, error.value.decode())
        return result

    def set_selection(self, batch, mask, device):
        error = ct.create_string_buffer(512)
        self.assertEqual(self.library.tqex_batch_reset_selection(batch, error, len(error)), 0)
        values = (ct.c_int64 * len(mask))(*mask)
        slot = self.support.add_column(batch, values, 2)
        threshold = ct.c_int64(0)
        filter_state = self.support.create_filter_state([
            sort_api.FilterClause(1, 0, 5, 2, ct.cast(ct.pointer(threshold), ct.c_void_p),
                                  None, 0, -1, -1)], device_index=device)
        try:
            self.support.apply_filter(filter_state, batch, [slot])
        finally:
            self.library.tqex_filter_state_destroy(filter_state)

    def run_selections(self, device, capture):
        batch, numbers, labels, codes = self.fixture(device)
        for descending in (0, 1):
            for null_first in (0, 1):
                for payload in ((0, 2), (1, 6), (2, 1)):
                    with self.subTest(device=device, descending=descending,
                                      null_first=null_first, payload=payload):
                        spec = self.spec([Key(0, 2, descending, null_first),
                                          Key(1, 6, 1 - descending, 1 - null_first)], payload, 6)
                        state = ct.c_void_p()
                        self.call("create", ct.byref(spec), device, ct.byref(state))
                        rank = self.rank(batch, 0)
                        try:
                            # Preparation must not freeze this empty selection.
                            self.set_selection(batch, [0] * 6, device)
                            self.call("prepare", state, batch, (ct.c_void_p * 2)(rank.value, None), 71)
                        finally:
                            self.library.tqex_numeric_order_rank_destroy(rank)
                        try:
                            self.export(state, reason="not ready")
                            if capture:
                                self.call("capture", state)
                                self.assertEqual(self.metrics(state).captured, int(device >= 0))
                            for mask in ([1] * 6, [0, 1, 1, 0, 0, 0], [0] * 6,
                                         [1, 0, 1, 1, 0, 1], [1] * 6):
                                self.set_selection(batch, mask, device)
                                self.call("replay", state, batch, 71)
                                def component(value, reverse, first):
                                    return (0 if first else 2, 0) if value is None else (
                                        1, -value if reverse else value)
                                numeric = [None if row == 3 else value for row, value in enumerate(numbers)]
                                expected_ids = sorted(
                                    [i for i, selected in enumerate(mask) if selected],
                                    key=lambda i: (component(numeric[i], descending, null_first),
                                                   component(None if labels[i] is None else codes[i],
                                                             1 - descending, 1 - null_first), i),
                                )[1:4]
                                values = numeric if payload[0] == 0 else (
                                    [None if labels[i] is None else codes[i] for i in range(6)]
                                    if payload[0] == 1 else list(range(6)))
                                expected = [(i, 0 if values[i] is None else values[i],
                                             int(values[i] is not None), 0) for i in expected_ids]
                                actual, domain = self.export(state)
                                self.assertEqual(actual, expected)
                                self.assertEqual(domain.id, 501 if payload[0] == 1 else 0)
                                self.assertEqual(self.export(state)[0], expected)
                            self.call("replay", state, batch, 72, reason="snapshot")
                            self.export(state, reason="not ready")
                            self.call("replay", state, batch, 71)
                            replacement, *_ = self.fixture(device)
                            self.call("replay", state, replacement, 71, reason="storage identity")
                            self.export(state, reason="not ready")
                        finally:
                            self.library.tqex_row_topn_pipeline_destroy(state)

    def test_cpu_eager_and_capture_fallback_selections(self):
        self.run_selections(-1, False)
        self.run_selections(-1, True)

    def test_cuda_graph_matches_stable_oracle(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.run_selections(0, True)

    def test_cuda_capture_budget_rejection_keeps_eager_program(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        batch, *_ = self.fixture(0)
        spec = self.spec([Key(1, 6, 0, 0)], (1, 6), 6)
        state = ct.c_void_p()
        self.call("create", ct.byref(spec), 0, ct.byref(state))
        try:
            self.call("prepare", state, batch, (ct.c_void_p * 2)(), 71)
            exact_base = self.metrics(state).base_retained_bytes
        finally:
            self.library.tqex_row_topn_pipeline_destroy(state)
        spec.max_retained_bytes = exact_base
        self.call("create", ct.byref(spec), 0, ct.byref(state))
        try:
            self.call("prepare", state, batch, (ct.c_void_p * 2)(), 71)
            self.call("capture", state)
            metrics = self.metrics(state)
            self.assertFalse(metrics.captured)
            self.assertTrue(metrics.capture_fallback)
            self.assertEqual(metrics.private_pool_bytes, 0)
            self.assertLessEqual(metrics.retained_bytes, exact_base)
            self.call("replay", state, batch, 71)
            self.assertEqual([row[0] for row in self.export(state)[0]], [1, 2, 0])
        finally:
            self.library.tqex_row_topn_pipeline_destroy(state)

    def test_empty_input_offset_and_prepare_budgets(self):
        spec = self.spec([Key(1, 6, 0, 0)], (1, 6), 6)
        for device in (-2, 128, 255, 256, (1 << 31) - 1):
            state = ct.c_void_p(1)
            self.call("create", ct.byref(spec), device, ct.byref(state), reason="invalid create")
            self.assertFalse(state.value)
        for empty, limit, offset in ((True, 3, 0), (False, 3, 9), (False, 0, 1)):
            batch, *_ = self.fixture(-1, empty=empty)
            spec = self.spec([Key(1, 6, 0, 0)], (1, 6), 6, limit, offset)
            state = ct.c_void_p()
            self.call("create", ct.byref(spec), -1, ct.byref(state))
            try:
                self.call("prepare", state, batch, (ct.c_void_p * 2)(), 71)
                self.call("capture", state)
                self.call("replay", state, batch, 71)
                self.assertEqual(self.export(state)[0], [])
            finally:
                self.library.tqex_row_topn_pipeline_destroy(state)
        batch, *_ = self.fixture(-1)
        for prepare, retained, reason in ((1, 1 << 28, "prepare estimate"),
                                          (1 << 28, 1, "retained input")):
            spec = self.spec([Key(1, 6, 0, 0)], (1, 6), 6, prepare=prepare, retained=retained)
            state = ct.c_void_p()
            self.call("create", ct.byref(spec), -1, ct.byref(state))
            try:
                self.call("prepare", state, batch, (ct.c_void_p * 2)(), 71, reason=reason)
                self.assertFalse(self.metrics(state).prepared)
                self.call("replay", state, batch, 71, reason="snapshot")
                self.export(state, reason="not ready")
            finally:
                self.library.tqex_row_topn_pipeline_destroy(state)

    def test_unrepresentable_stable_tuple_and_changed_dictionary_fail_closed(self):
        batch, _, _, codes = self.fixture(-1, cardinality=(1 << 31) - 1)
        spec = self.spec([Key(1, 6, 0, 0), Key(1, 6, 0, 0)], (1, 6), 6)
        state = ct.c_void_p()
        self.call("create", ct.byref(spec), -1, ct.byref(state))
        try:
            self.call("prepare", state, batch, (ct.c_void_p * 2)(), 71, reason="cannot be packed")
            self.export(state, reason="not ready")
        finally:
            self.library.tqex_row_topn_pipeline_destroy(state)
        spec = self.spec([Key(1, 6, 0, 0)], (1, 6), 6)
        self.call("create", ct.byref(spec), -1, ct.byref(state))
        try:
            self.call("prepare", state, batch, (ct.c_void_p * 2)(), 71)
            self.call("replay", state, batch, 71)
            self.support.attach_dictionary_domain(batch, 1, codes, 502, (1 << 31) - 1)
            self.call("replay", state, batch, 71, reason="domain mismatch")
            self.export(state, reason="not ready")
        finally:
            self.library.tqex_row_topn_pipeline_destroy(state)


@pytest.mark.parametrize("device", [-1, 0])
def test_optional_sorted_prefix_certifies_full_k_and_retries_once(monkeypatch, capfd, device):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    RowTopNPipelineCApiTests.setUpClass()
    case = RowTopNPipelineCApiTests("runTest")
    n, limit, offset = 8192, 3, 2
    batch = case.support.create_batch(n, device)
    rank = ct.c_void_p()
    states = []
    try:
        # The large equal-key run crosses the prefix boundary; payload row IDs
        # make stable ties observable. Both keys also have independent NULLs.
        numbers = (ct.c_int64 * n)(*[0 if i < n - 100 else (1 << 63) - 1 for i in range(n)])
        numeric_valid = [int(i < n - 100) for i in range(n)]
        strings_valid = [int(i < n - 50) for i in range(n)]
        case.support.add_column(batch, numbers, 2, (ct.c_uint8 * n)(*numeric_valid))
        case.support.add_string_column(batch, [b"a" if valid else None for valid in strings_valid])
        case.support.attach_dictionary_domain(batch, 1, [0] * n, 9031, 1)
        case.support.add_column(batch, (ct.c_int32 * n)(*range(n)), 1)
        rank = case.rank(batch, 0)
        spec = case.spec([Key(0, 2, 1, 1), Key(1, 6, 0, 0)], (2, 1), n, limit, offset)
        order = sorted(range(n), key=lambda i: (numeric_valid[i], 1 - strings_valid[i], i))
        # Every tested replay uses the same sources but a new selection.
        selections = [list(range(n)), order[:limit + offset],
                      order[:limit] + order[4096:4096 + offset],
                      order[4096:4101], [], order[4094:4099], list(range(n))]
        full_results = []
        baseline_metrics = None
        monkeypatch.setenv("TQEX_ROW_TOPN_PREFIX_TRACE", "1")
        for setting in ("0", "1", None, "unknown", ""):
            enabled = setting == "1" or (setting is None and device == 0)
            if setting is None:
                monkeypatch.delenv("TQEX_ROW_TOPN_PREFIX", raising=False)
            else:
                monkeypatch.setenv("TQEX_ROW_TOPN_PREFIX", setting)
            state = ct.c_void_p()
            case.call("create", ct.byref(spec), device, ct.byref(state))
            states.append(state)
            case.call("prepare", state, batch, (ct.c_void_p * 2)(rank.value, None), 119)
            case.call("capture", state)
            metrics = case.metrics(state)
            assert bool(metrics.captured) == (device == 0)
            if not enabled:
                baseline_metrics = metrics
            else:
                assert metrics.base_retained_bytes == baseline_metrics.base_retained_bytes + 25 * 4096
                assert metrics.retained_bytes <= spec.max_retained_bytes
            capfd.readouterr()
            for index, chosen in enumerate(selections):
                chosen = set(chosen)
                case.set_selection(batch, [int(i in chosen) for i in range(n)], device)
                before = case.metrics(state).replay_count
                case.call("replay", state, batch, 119)
                rows = case.export(state)[0]
                expected_ids = [i for i in order if i in chosen][offset:offset + limit]
                assert rows == [(i, i, 1, 0) for i in expected_ids]
                assert case.export(state)[0] == rows  # no repeated full retry
                assert case.metrics(state).replay_count == before + 1
                trace = capfd.readouterr().err
                if not enabled:
                    assert "TQEX_ROW_TOPN_PREFIX" not in trace
                    if setting == "0":
                        full_results.append(rows)
                    else:
                        assert rows == full_results[index]
                else:
                    assert rows == full_results[index]
                    records = [line for line in trace.splitlines() if line.startswith("TQEX_ROW_TOPN_PREFIX ")]
                    if index <= 2:
                        assert len(records) == 1
                        assert "k=5" in records[0]
                        assert ("retry=0" if index in (0, 1) else "retry=1") in records[0]
                        assert ("disabled=0" if index in (0, 1) else "disabled=1") in records[0]
                    else:
                        # First miss disables subsequent prefix attempts, even
                        # when a later all-selected mask would hit the prefix.
                        assert records == []
                    after = case.metrics(state)
                    assert after.base_retained_bytes == metrics.base_retained_bytes
                    assert after.private_pool_bytes == metrics.private_pool_bytes
                    assert after.retained_bytes == metrics.retained_bytes
            case.call("replay", state, batch, 120, reason="snapshot")
            case.export(state, reason="not ready")
        # A budget that admits the old complete program must still admit it
        # when the prefix's additional storage/private pool does not fit.
        monkeypatch.setenv("TQEX_ROW_TOPN_PREFIX", "1")
        budgets = [baseline_metrics.retained_bytes]
        if device == 0:
            budgets.append(baseline_metrics.retained_bytes + 25 * 4096)
        for budget in budgets:
            spec.max_retained_bytes = budget
            tight = ct.c_void_p()
            case.call("create", ct.byref(spec), device, ct.byref(tight))
            states.append(tight)
            case.call("prepare", tight, batch, (ct.c_void_p * 2)(rank.value, None), 119)
            case.call("capture", tight)
            metrics = case.metrics(tight)
            assert bool(metrics.captured) == (device == 0)
            assert metrics.base_retained_bytes == baseline_metrics.base_retained_bytes
            assert metrics.retained_bytes <= spec.max_retained_bytes
            capfd.readouterr()
            case.set_selection(batch, [1] * n, device)
            case.call("replay", tight, batch, 119)
            assert case.export(tight)[0] == full_results[0]
            assert "TQEX_ROW_TOPN_PREFIX" not in capfd.readouterr().err
    finally:
        for state in states:
            case.library.tqex_row_topn_pipeline_destroy(state)
        case.library.tqex_numeric_order_rank_destroy(rank)
        case.library.tqex_batch_destroy(batch)


@pytest.mark.parametrize("empty,limit,offset", [(True, 3, 0), (False, 0, 10), (False, 3, 5000), (False, 3, 0)])
def test_prefix_limit_zero_offset_and_whole_input_guard(monkeypatch, capfd, empty, limit, offset):
    RowTopNPipelineCApiTests.setUpClass()
    case = RowTopNPipelineCApiTests("runTest")
    monkeypatch.setenv("TQEX_ROW_TOPN_PREFIX", "1")
    monkeypatch.setenv("TQEX_ROW_TOPN_PREFIX_TRACE", "1")
    batch, numbers, labels, codes = case.fixture(-1, empty=empty)
    state = ct.c_void_p()
    try:
        spec = case.spec([Key(1, 6, 0, 0)], (2, 1), 6, limit, offset)
        case.call("create", ct.byref(spec), -1, ct.byref(state))
        case.call("prepare", state, batch, (ct.c_void_p * 2)(), 45)
        case.call("replay", state, batch, 45)
        order = sorted(range(len(codes)), key=lambda i: (labels[i] is None, codes[i], i))
        expected = order[offset:offset + limit]
        assert case.export(state)[0] == [(i, i, 1, 0) for i in expected]
        assert "TQEX_ROW_TOPN_PREFIX" not in capfd.readouterr().err
    finally:
        case.library.tqex_row_topn_pipeline_destroy(state)
        case.doCleanups()


if __name__ == "__main__":
    unittest.main()
