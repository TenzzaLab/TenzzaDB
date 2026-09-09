"""Independent oracles for the grouped Top-N v2 native foundation.

This module never builds a library; root serializes builds and CUDA tests.
"""
import ctypes as C
import os
from pathlib import Path

import pytest
import torch


class Spec(C.Structure):
    _fields_ = [("key_count", C.c_int32), ("key_slots", C.c_int32 * 2),
                ("key_scalar_types", C.c_int32 * 2)] + [
        (name, C.c_int32) for name in ("sum_slot", "sum_scalar_type", "avg_slot",
                                      "avg_scalar_type", "distinct_slot", "distinct_scalar_type")
    ] + [(name, C.c_int64) for name in ("sum_min", "sum_max", "avg_min", "avg_max",
                                       "max_input_rows", "limit", "max_workspace_bytes")]


class Row(C.Structure):
    _fields_ = [("keys", C.c_int64 * 2)] + [
        (name, C.c_int64) for name in ("count", "sum", "avg_sum", "avg_count", "distinct_count")
    ] + [("avg_value", C.c_double)]


class Metrics(C.Structure):
    _fields_ = [(name, C.c_int32) for name in ("prepared", "captured", "capture_fallback",
                                             "last_replay_used_graph")] + [
        (name, C.c_int64) for name in ("row_count", "group_count", "pair_count", "replay_count",
                                      "resident_payload_bytes", "private_pool_bytes")]


class Api:
    def __init__(self, library):
        self.lib = library
        tail = [C.c_char_p, C.c_size_t]
        declarations = {
            "create": [C.POINTER(Spec), C.c_int32, C.POINTER(C.c_void_p)],
            "prepare": [C.c_void_p, C.c_void_p, C.c_uint64],
            "capture": [C.c_void_p],
            "replay": [C.c_void_p, C.c_void_p, C.c_uint64],
            "export": [C.c_void_p, C.POINTER(Row), C.c_int64, C.POINTER(C.c_int64)],
            "get_metrics": [C.c_void_p, C.POINTER(Metrics)],
        }
        for name, args in declarations.items():
            function = getattr(library, "tqex_grouped_topn_v2_" + name)
            function.argtypes = args + tail
            function.restype = C.c_int32
        batch_functions = {
            "create": [C.c_int64, C.c_int32, C.POINTER(C.c_void_p)],
            "add_column": [C.c_void_p, C.c_void_p, C.c_int32, C.POINTER(C.c_uint8), C.POINTER(C.c_int32)],
            "reset_selection": [C.c_void_p],
            "intersect_selection_bool_slot": [C.c_void_p, C.c_int32],
            "capture_column_page": [C.c_void_p, C.c_int32, C.POINTER(C.c_void_p)],
            "attach_column_page": [C.c_void_p, C.c_void_p, C.POINTER(C.c_int32)],
        }
        for name, args in batch_functions.items():
            function = getattr(library, "tqex_batch_" + name)
            function.argtypes = args + tail
            function.restype = C.c_int32
        for name in ("tqex_grouped_topn_v2_destroy", "tqex_batch_destroy", "tqex_column_page_destroy"):
            getattr(library, name).argtypes = [C.c_void_p]
            getattr(library, name).restype = None

    def call(self, name, *args, failure=None):
        error = C.create_string_buffer(512)
        status = getattr(self.lib, name)(*args, error, len(error))
        if failure is None:
            assert status == 0, error.value.decode()
        else:
            assert status != 0
            assert failure in error.value.decode()

    def op(self, name, *args, **kwargs):
        self.call("tqex_grouped_topn_v2_" + name, *args, **kwargs)

    def metrics(self, state):
        out = Metrics()
        self.op("get_metrics", state, C.byref(out))
        return out

    def result(self, state):
        out, written = (Row * 100)(), C.c_int64()
        self.op("export", state, out, 100, C.byref(written))
        return [(tuple(row.keys), row.count, row.sum, row.avg_sum, row.avg_count,
                 row.distinct_count, row.avg_value) for row in out[:written.value]]


@pytest.fixture(scope="module")
def api():
    path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", Path(__file__).resolve().parents[2] /
                               "native/build/libtqex_libtorch.so"))
    if not path.is_file():
        pytest.skip("native library has not been built")
    library = C.CDLL(str(path))
    assert hasattr(library, "tqex_grouped_topn_v2_create"), "build must include grouped Top-N v2 source"
    return Api(library)


class Batch:
    def __init__(self, api, data, device, validity=None):
        self.api, self.data, self.device = api, data, device
        self.handle, self.buffers = C.c_void_p(), []
        self.n = len(data[0])
        api.call("tqex_batch_create", self.n, device, C.byref(self.handle))
        try:
            for i, values in enumerate(data):
                self.add(values, 2 if i in (0, 1, 4) else 1,
                         validity.get(i) if validity else None)
        except Exception:
            self.close()
            raise

    def add(self, values, scalar, validity=None):
        ctype = {1: C.c_int32, 2: C.c_int64, 5: C.c_uint8}[scalar]
        buffer = (ctype * len(values))(*values)
        valid = (C.c_uint8 * len(values))(*validity) if validity is not None else None
        self.buffers.extend([buffer, valid])
        slot = C.c_int32()
        self.api.call("tqex_batch_add_column", self.handle, C.cast(buffer, C.c_void_p), scalar,
                      valid, C.byref(slot))
        return slot.value

    def select(self, mask):
        slot = self.add(mask, 5)
        self.api.call("tqex_batch_reset_selection", self.handle)
        self.api.call("tqex_batch_intersect_selection_bool_slot", self.handle, slot)

    def close(self):
        if self.handle:
            self.api.lib.tqex_batch_destroy(self.handle)
            self.handle = C.c_void_p()


def specification(n, keys=1, distinct=True, budget=64 << 20):
    spec = Spec()
    spec.key_count, spec.key_slots[:], spec.key_scalar_types[:] = keys, [0, 1], [2, 2]
    spec.sum_slot, spec.sum_scalar_type, spec.avg_slot, spec.avg_scalar_type = 2, 1, 3, 1
    spec.distinct_slot, spec.distinct_scalar_type = (4 if distinct else -1), 2
    spec.sum_min, spec.sum_max, spec.avg_min, spec.avg_max = -100, 100, -100, 100
    spec.max_input_rows, spec.limit, spec.max_workspace_bytes = n, 10, budget
    return spec


def oracle(data, mask, validity, keys, distinct):
    groups = {}
    for i, selected in enumerate(mask):
        if not selected:
            continue
        key = (data[0][i], data[1][i] if keys == 2 else 0)
        entry = groups.setdefault(key, [0, 0, 0, set()])
        entry[0] += 1
        entry[1] += data[2][i]
        entry[2] += data[3][i]
        if distinct and validity[i]:
            entry[3].add(data[4][i])
    ordered = sorted(groups.items(), key=lambda item: (-item[1][0], item[0]))[:10]
    return [(key, count, total, avg_sum, count, len(values), avg_sum / count)
            for key, (count, total, avg_sum, values) in ordered]


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("keys,distinct", [(1, True), (2, True), (1, False)])
@pytest.mark.parametrize("empty", [False, True])
def test_selection_replay_and_exact_ties(api, device, keys, distinct, empty):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    data = [[-(1 << 63), -(1 << 63), 7, 7, 7, (1 << 63) - 1, 7, 0],
            [9, 9, 2, 3, 2, 1, 3, 4], [-9, 8, 1, 2, 3, 4, -5, 8],
            [7, -5, 3, 1, 2, -4, 9, 1], [-(1 << 63), -(1 << 63), 4, 4, 5, 8, 9, 0]]
    valid = [1, 1, 1, 0, 1, 0, 1, 0]
    if empty:
        data, valid = [[] for _ in range(5)], []
    batch = Batch(api, data, device, {4: valid})
    state = C.c_void_p()
    try:
        spec = specification(batch.n, keys, distinct)
        api.op("create", C.byref(spec), device, C.byref(state))
        # Prepare with an empty mask: indexes must still cover every source row.
        batch.select([0] * batch.n)
        api.op("prepare", state, batch.handle, 41)
        masks = [[1] * batch.n, [int(i % 2 == 0) for i in range(batch.n)],
                 [0] * batch.n, [int(i >= 3) for i in range(batch.n)]]
        for capture in (False, True):
            if capture:
                api.op("capture", state)
                metrics = api.metrics(state)
                assert bool(metrics.captured) == (device == 0 and not empty)
            for mask in masks:
                batch.select(mask)
                api.op("replay", state, batch.handle, 41)
                assert api.result(state) == oracle(data, mask, valid, keys, distinct)
        api.op("replay", state, batch.handle, 42, failure="snapshot identity")
        other = Batch(api, data, device, {4: valid})
        try:
            api.op("replay", state, other.handle, 41, failure="storage identity")
        finally:
            other.close()
        api.op("prepare", state, batch.handle, 41, failure="prepare state")
    finally:
        api.lib.tqex_grouped_topn_v2_destroy(state)
        batch.close()


def test_range_null_and_budget_rejections(api):
    data = [[1, 2], [3, 4], [1, 2], [3, 4], [5, 6]]
    for kind in ("range", "null", "budget", "overflow"):
        batch = Batch(api, data, -1, {2: [1, 0]} if kind == "null" else None)
        state = C.c_void_p()
        try:
            spec = specification(2)
            if kind == "overflow":
                spec.sum_scalar_type, spec.sum_max = 2, (1 << 63) - 1
                api.op("create", C.byref(spec), -1, C.byref(state), failure="unsafe INT64")
                continue
            if kind == "range":
                spec.sum_max = 0
            if kind == "budget":
                spec.max_workspace_bytes = 1
            api.op("create", C.byref(spec), -1, C.byref(state))
            api.op("prepare", state, batch.handle, 1,
                   failure={"range": "declared range", "null": "nullable", "budget": "budget"}[kind])
        finally:
            api.lib.tqex_grouped_topn_v2_destroy(state)
            batch.close()


def test_prepare_pins_sources_for_new_alias_batch(api):
    data = [[3, 3, 1], [7, 7, 9], [(1 << 31) - 1, -(1 << 31), 6],
            [2, -2, 7], [8, 8, 9]]
    source = Batch(api, data, -1)
    alias = C.c_void_p()
    state = C.c_void_p()
    pages = []
    try:
        spec = specification(3)
        spec.sum_min, spec.sum_max = -(1 << 31), (1 << 31) - 1
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, source.handle, 19)
        api.call("tqex_batch_create", 3, -1, C.byref(alias))
        for i in range(5):
            page, slot = C.c_void_p(), C.c_int32()
            api.call("tqex_batch_capture_column_page", source.handle, i, C.byref(page))
            pages.append(page)
            api.call("tqex_batch_attach_column_page", alias, page, C.byref(slot))
            assert slot.value == i
        source.close()
        for page in pages:
            api.lib.tqex_column_page_destroy(page)
        pages.clear()
        api.op("replay", state, alias, 19)
        assert api.result(state) == oracle(data, [1] * 3, [1] * 3, 1, True)
    finally:
        for page in pages:
            api.lib.tqex_column_page_destroy(page)
        api.lib.tqex_grouped_topn_v2_destroy(state)
        api.lib.tqex_batch_destroy(alias)
        source.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_retained_pool_matches_allocator_snapshot(api):
    n = 8193
    data = [[i % 131 for i in range(n)], [i % 7 for i in range(n)],
            [i % 11 - 5 for i in range(n)], [i % 13 - 6 for i in range(n)],
            [i % 419 for i in range(n)]]
    batch = Batch(api, data, 0)
    state = C.c_void_p()
    try:
        spec = specification(n, keys=2)
        api.op("create", C.byref(spec), 0, C.byref(state))
        api.op("prepare", state, batch.handle, 3)
        before = api.metrics(state).resident_payload_bytes
        pools = {tuple(s["segment_pool_id"]) for s in torch.cuda.memory_snapshot() if s["device"] == 0}
        api.op("capture", state)
        metrics = api.metrics(state)
        assert metrics.captured
        private_bytes = sum(s["total_size"] for s in torch.cuda.memory_snapshot()
                            if s["device"] == 0 and tuple(s["segment_pool_id"]) != (0, 0)
                            and tuple(s["segment_pool_id"]) not in pools)
        assert metrics.private_pool_bytes == private_bytes
        assert metrics.resident_payload_bytes >= before + private_bytes
        mask = [int(i % 3 != 0) for i in range(n)]
        batch.select(mask)
        api.op("replay", state, batch.handle, 3)
        assert api.result(state) == oracle(data, mask, [1] * n, 2, True)
    finally:
        api.lib.tqex_grouped_topn_v2_destroy(state)
        batch.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_capture_budget_fallback_leaves_no_active_private_allocations(api):
    # The 1 MiB prepare estimate fits; captured stable-sort scratch commonly
    # needs a larger private segment. Zero-allocation algorithms are legitimate
    # too, so assess either captured admission or clean eager fallback.
    n = 32
    data = [[i % 4 for i in range(n)], [0] * n, [1] * n, [2] * n, list(range(n))]
    batch = Batch(api, data, 0)
    state = C.c_void_p()
    try:
        spec = specification(n, budget=(1 << 20) + n * 256)
        api.op("create", C.byref(spec), 0, C.byref(state))
        api.op("prepare", state, batch.handle, 91)
        pools = {tuple(s["segment_pool_id"]) for s in torch.cuda.memory_snapshot() if s["device"] == 0}
        api.op("capture", state)
        metrics = api.metrics(state)
        assert metrics.resident_payload_bytes <= spec.max_workspace_bytes
        api.op("replay", state, batch.handle, 91)
        assert api.result(state) == oracle(data, [1] * n, [1] * n, 1, True)
        if not metrics.captured:
            assert metrics.capture_fallback and metrics.private_pool_bytes == 0
            torch.cuda.synchronize()
            assert sum(s["active_size"] for s in torch.cuda.memory_snapshot()
                       if s["device"] == 0 and tuple(s["segment_pool_id"]) != (0, 0)
                       and tuple(s["segment_pool_id"]) not in pools) == 0
    finally:
        api.lib.tqex_grouped_topn_v2_destroy(state)
        batch.close()
