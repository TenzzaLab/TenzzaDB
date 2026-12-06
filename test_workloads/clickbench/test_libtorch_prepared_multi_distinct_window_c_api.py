"""Prepared mixed-key DISTINCT: activity is independent of distinct validity."""
import ctypes as C
import os
from pathlib import Path

import pytest
import torch

from test_workloads.clickbench import test_libtorch_prepared_count_window_c_api as single
from test_workloads.clickbench import test_libtorch_prepared_multi_count_window_c_api as multi
from test_workloads.clickbench.test_libtorch_multi_key_count_once_c_api import Key, Spec as Window, Row, Domain


class Spec(C.Structure):
    _fields_ = [("window", Window), ("distinct_slot", C.c_int32), ("distinct_scalar_type", C.c_int32),
                ("max_input_rows", C.c_int64), ("max_workspace_bytes", C.c_int64)]


class Metrics(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("abi_version", C.c_uint32)] + [
        (name, C.c_int32) for name in ("prepared", "capture_attempted", "captured", "capture_fallback",
                                     "output_ready", "last_replay_used_graph")
    ] + [(name, C.c_int64) for name in (
        "row_count", "group_count", "pair_count", "group_stripe_count", "pair_stripe_count",
        "distinct_stripe_count", "output_capacity", "replay_count", "prepare_estimated_bytes",
        "base_retained_bytes", "private_pool_bytes", "retained_bytes")]


class Api(single.Api):
    def __init__(self, lib):
        super().__init__(lib)
        functions = {
            "create": [C.POINTER(Spec), C.c_int32, C.POINTER(C.c_void_p)],
            "prepare": [C.c_void_p, C.c_void_p, C.c_uint64], "capture": [C.c_void_p],
            "replay": [C.c_void_p, C.c_void_p, C.c_uint64],
            "export": [C.c_void_p, C.POINTER(Row), C.c_int64, C.POINTER(C.c_int64), C.c_int64,
                       C.POINTER(Domain), C.c_int64, C.POINTER(C.c_int64)],
            "get_metrics": [C.c_void_p, C.POINTER(Metrics), C.c_size_t],
        }
        for name, args in functions.items():
            fn = getattr(lib, "tqex_prepared_multi_distinct_window_" + name)
            fn.argtypes, fn.restype = args + [C.c_char_p, C.c_size_t], C.c_int32
        lib.tqex_prepared_multi_distinct_window_c_api_version.restype = C.c_uint32
        lib.tqex_prepared_multi_distinct_window_destroy.argtypes = [C.c_void_p]
        lib.tqex_prepared_multi_distinct_window_destroy.restype = None

    def op(self, name, *args, **kwargs):
        self.call("tqex_prepared_multi_distinct_window_" + name, *args, **kwargs)

    def result(self, state, key_count, failure=None):
        out, activity, domains, written = (Row * 10000)(), (C.c_int64 * 10000)(), (Domain * 8)(), C.c_int64(-1)
        self.op("export", state, out, 10000, activity, 10000, domains, 8, C.byref(written), failure=failure)
        if failure:
            assert written.value == 0
            return [], domains
        rows = []
        for index, row in enumerate(out[:written.value]):
            assert list(row.key_values[key_count:]) == [0] * (8-key_count)
            assert list(row.key_validity[key_count:]) == [0] * (8-key_count)
            assert all(v in (0, 1) for v in row.key_validity)
            assert all(valid or value == 0 for value, valid in zip(row.key_values, row.key_validity))
            assert 0 <= row.count <= activity[index] and activity[index] > 0
            rows.append((tuple(row.key_values[i] if row.key_validity[i] else None
                               for i in range(key_count)), row.count, activity[index]))
        return rows, domains

    def metrics(self, state):
        result = Metrics()
        self.op("get_metrics", state, C.byref(result), C.sizeof(result))
        assert result.struct_size == 128 and result.abi_version == 1
        assert result.retained_bytes == result.base_retained_bytes + result.private_pool_bytes
        return result


@pytest.fixture(scope="module")
def api():
    path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", Path(__file__).resolve().parents[2] /
                               "native/build/libtqex_libtorch.so"))
    if not path.is_file():
        pytest.skip("native library is not built")
    lib = C.CDLL(str(path))
    assert hasattr(lib, "tqex_prepared_multi_distinct_window_create")
    result = Api(lib)
    assert lib.tqex_prepared_multi_distinct_window_c_api_version() == 1
    assert C.sizeof(Metrics) == 128
    return result


def make_spec(n, key_count=2, key_type=6, value_type=2, descending=1, limit=10, offset=0, budget=128 << 20):
    window = multi.make_spec(n, key_count, key_type, descending, offset, limit).window
    return Spec(window, key_count, value_type, n, budget)


def fixture(api, device, n=257, key_count=2, key_type=6, value_type=2):
    batch, raw = multi.fixture(api, device, n=n, key_count=key_count, key_type=key_type)
    values = [(-(1 << 63) if i%3 == 0 else (1 << 63)-1 if i%3 == 1 else 0)
              if value_type == 2 else i%5-2 for i in range(n)]
    valid = [int(i%4 != 0) for i in range(n)]
    assert batch.add(values, value_type, valid) == key_count
    return batch, raw, [value if keep else None for value, keep in zip(values, valid)]


def oracle(raw, values, mask, spec):
    grouped = {}
    for key, value, keep in zip(raw, values, mask):
        if keep:
            entry = grouped.setdefault(key, [0, set()])
            entry[0] += 1
            if value is not None:
                entry[1].add(value)
    rows = [(key, len(values), activity) for key, (activity, values) in grouped.items()]
    def rank(row):
        key, distinct, _ = row
        return (-distinct if spec.window.descending else distinct, *[
            ((0 if spec.window.keys[i].nulls_first else 1), 0) if value is None else
            ((1 if spec.window.keys[i].nulls_first else 0), value) for i, value in enumerate(key)])
    return sorted(rows, key=rank)[spec.window.offset:spec.window.offset+spec.window.limit]


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("key_count,key_type", [(2, 6), (3, 2), (8, 6)])
@pytest.mark.parametrize("value_type", [1, 2])
@pytest.mark.parametrize("descending", [0, 1])
def test_mixed_keys_nullable_distinct_and_changed_selection(api, device, key_count, key_type, value_type, descending):
    if device == 0 and not torch.cuda.is_available(): pytest.skip("CUDA required")
    batch, raw, values = fixture(api, device, key_count=key_count, key_type=key_type, value_type=value_type)
    state = C.c_void_p()
    try:
        spec = make_spec(batch.n, key_count, key_type, value_type, descending, offset=1)
        api.op("create", C.byref(spec), device, C.byref(state))
        batch.select([0] * batch.n)
        api.op("prepare", state, batch.handle, 7)
        api.result(state, key_count, failure="output not ready")
        for capture in (False, True):
            if capture:
                api.op("capture", state)
                assert bool(api.metrics(state).captured) == (device == 0)
            for mask in ([1]*batch.n, [int(i%4 == 0) for i in range(batch.n)],
                         [0]*batch.n, [int(i%3 == 0) for i in range(batch.n)], [1]*batch.n):
                batch.select(mask)
                api.op("replay", state, batch.handle, 7)
                rows, domains = api.result(state, key_count)
                assert rows == oracle(raw, values, mask, spec)
                assert domains[0].id == (71 if key_type == 6 else 0)
                assert all(d.id == 0 and d.cardinality == 0 and d.semantics == 0 for d in domains[1:key_count])
        api.op("replay", state, batch.handle, 8, failure="snapshot mismatch")
        api.result(state, key_count, failure="output not ready")
        clone, _, _ = fixture(api, device, key_count=key_count, key_type=key_type, value_type=value_type)
        try:
            api.op("replay", state, clone.handle, 7, failure="source storage mismatch")
            api.result(state, key_count, failure="output not ready")
        finally:
            clone.close()
        if key_type == 6:
            batch.domain(71, 1 << 24)
            api.op("replay", state, batch.handle, 7, failure="source storage mismatch")
            api.result(state, key_count, failure="output not ready")
            batch.domain(72, 1 << 24)
            api.op("replay", state, batch.handle, 7, failure="domain mismatch")
    finally:
        api.lib.tqex_prepared_multi_distinct_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("all_null", [False, True])
@pytest.mark.parametrize("descending", [0, 1])
def test_duplicate_pairs_and_zero_distinct_activity_survive_offset(api, device, all_null, descending):
    if device == 0 and not torch.cuda.is_available(): pytest.skip("CUDA required")
    keys = [i//3 for i in range(12)]
    raw = [(key, 0) for key in keys]
    values = [99,99,None,88,None,88,None,None,None,(1<<63)-1,(1<<63)-1,-(1<<63)]
    if all_null: values = [None]*12
    batch = single.Batch(api, keys, [0]*12, [1]*12, [1]*12, device, 6, 1)
    batch.add([v if v is not None else 0 for v in values], 2, [int(v is not None) for v in values])
    state = C.c_void_p()
    try:
        spec = make_spec(12, descending=descending, offset=1)
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 19)
        if all_null: assert api.metrics(state).pair_count == 0
        api.op("capture", state)
        for mask in ([1]*12, [int(i%3 != 1) for i in range(12)], [int(i%3 == 1) for i in range(12)], [0]*12):
            batch.select(mask)
            api.op("replay", state, batch.handle, 19)
            assert api.result(state, 2)[0] == oracle(raw, values, mask, spec)
    finally:
        api.lib.tqex_prepared_multi_distinct_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("n,limit,offset", [(0,10,0), (7,0,0), (7,10,10000), (7,10000,10000)])
def test_empty_and_bounded_windows(api, device, n, limit, offset):
    if device == 0 and not torch.cuda.is_available(): pytest.skip("CUDA required")
    batch, raw, values = fixture(api, device, n=n)
    state = C.c_void_p()
    try:
        spec = make_spec(n, limit=limit, offset=offset)
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 1)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 1)
        assert api.result(state, 2)[0] == oracle(raw, values, [1]*n, spec)
    finally:
        api.lib.tqex_prepared_multi_distinct_window_destroy(state)
        batch.close()


def test_failed_prepare_is_terminal_and_releases_retained_sources(api):
    batch, _, _ = fixture(api, -1)
    state = C.c_void_p()
    try:
        spec = make_spec(batch.n, budget=1)
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, 1, failure="prepare budget")
        assert api.metrics(state).retained_bytes == 0
        api.op("prepare", state, batch.handle, 1, failure="prepare transition")
        api.result(state, 2, failure="output not ready")
        out = Metrics()
        api.op("get_metrics", state, C.byref(out), 127, failure="metrics output")
        assert out.struct_size == 0
    finally:
        api.lib.tqex_prepared_multi_distinct_window_destroy(state)
        batch.close()


def test_alias_ownership_and_distinct_only_source_replacement(api):
    batch, _, values = fixture(api, -1, key_type=2)
    state, alias, replaced = C.c_void_p(), C.c_void_p(), C.c_void_p()
    pages = []
    try:
        spec = make_spec(batch.n, key_type=2)
        spec.window.keys[1] = Key(0, 2, 1)  # Repeated key-source aliases remain legal.
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, 91)
        api.op("replay", state, batch.handle, 91)
        expected = api.result(state, 2)[0]
        for handle in (alias, replaced):
            api.call("tqex_batch_create", batch.n, -1, C.byref(handle))
        for source in range(3):
            page, slot = C.c_void_p(), C.c_int32()
            api.call("tqex_batch_capture_column_page", batch.handle, source, C.byref(page))
            pages.append(page)
            api.call("tqex_batch_attach_column_page", alias, page, C.byref(slot))
            if source < 2:
                api.call("tqex_batch_attach_column_page", replaced, page, C.byref(slot))
        data = (C.c_int64 * batch.n)(*[0 if v is None else v for v in values])
        valid = (C.c_uint8 * batch.n)(*[int(v is not None) for v in values])
        slot = C.c_int32()
        api.call("tqex_batch_add_column", replaced, C.cast(data, C.c_void_p), 2, valid, C.byref(slot))
        batch.close()
        for page in pages: api.lib.tqex_column_page_destroy(page)
        pages.clear()
        api.op("replay", state, alias, 91)
        assert api.result(state, 2)[0] == expected
        api.op("replay", state, replaced, 91, failure="value storage mismatch")
        api.result(state, 2, failure="output not ready")
        api.op("replay", state, alias, 91)
        assert api.result(state, 2)[0] == expected
        rows, activity, domains, written = (Row*10)(), (C.c_int64*10)(), (Domain*8)(), C.c_int64(-1)
        api.op("export", state, rows, 10, activity, 0, domains, 8, C.byref(written), failure="invalid buffer")
        assert written.value == 0
        assert list(activity) == [0]*10
    finally:
        for page in pages: api.lib.tqex_column_page_destroy(page)
        api.lib.tqex_prepared_multi_distinct_window_destroy(state)
        api.lib.tqex_batch_destroy(alias)
        api.lib.tqex_batch_destroy(replaced)
        batch.close()


def test_invalid_distinct_type_is_not_published(api):
    spec = make_spec(8, value_type=6)
    state = C.c_void_p(123)
    api.op("create", C.byref(spec), -1, C.byref(state), failure="invalid multi DISTINCT value")
    assert not state.value
    api.lib.tqex_prepared_multi_distinct_window_destroy(None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_capture_budget_failure_retains_eager_and_frees_private_pool(api):
    batch, raw, values = fixture(api, 0)
    state = C.c_void_p()
    try:
        spec = make_spec(batch.n)
        api.op("create", C.byref(spec), 0, C.byref(state))
        api.op("prepare", state, batch.handle, 5)
        before = api.metrics(state)
        api.lib.tqex_prepared_multi_distinct_window_destroy(state)
        state = C.c_void_p()
        spec.max_workspace_bytes = max(before.prepare_estimated_bytes, before.base_retained_bytes)
        api.op("create", C.byref(spec), 0, C.byref(state))
        api.op("prepare", state, batch.handle, 5)
        pools = {tuple(s["segment_pool_id"]) for s in torch.cuda.memory_snapshot() if s["device"] == 0}
        api.op("capture", state)
        metrics = api.metrics(state)
        assert not metrics.captured and metrics.capture_fallback and metrics.private_pool_bytes == 0
        assert sum(s["active_size"] for s in torch.cuda.memory_snapshot() if s["device"] == 0
                   and tuple(s["segment_pool_id"]) != (0,0) and tuple(s["segment_pool_id"]) not in pools) == 0
        api.op("replay", state, batch.handle, 5)
        assert api.result(state, 2)[0] == oracle(raw, values, [1]*batch.n, spec)
    finally:
        api.lib.tqex_prepared_multi_distinct_window_destroy(state)
        batch.close()
