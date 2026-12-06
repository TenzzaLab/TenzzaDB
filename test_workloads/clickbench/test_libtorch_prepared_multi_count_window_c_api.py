"""Raw multi-key prepared COUNT: exact keys, changing masks and admission."""
import ctypes as C
from collections import Counter
import os
from pathlib import Path

import pytest
import torch

from test_workloads.clickbench import test_libtorch_prepared_count_window_c_api as single
from test_workloads.clickbench.test_libtorch_multi_key_count_once_c_api import Key, Spec as Window, Row, Domain


class Spec(C.Structure):
    _fields_ = [("window", Window), ("max_input_rows", C.c_int64), ("max_workspace_bytes", C.c_int64)]


class Metrics(C.Structure):
    _fields_ = [(name, C.c_int32) for name in (
        "prepared", "capture_attempted", "captured", "capture_fallback", "output_ready",
        "last_replay_used_graph")] + [(name, C.c_int64) for name in (
        "row_count", "group_count", "stripe_count", "output_capacity", "replay_count",
        "prepare_estimated_bytes", "base_retained_bytes", "private_pool_bytes", "retained_bytes")]


class TransformMetrics(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("abi_version", C.c_uint32)] + [
        (name, C.c_int64) for name in (
            "transformed_key_count", "feature_payload_bytes", "producer_prepare_estimated_bytes")]


class CaseSpec(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("abi_version", C.c_uint32)] + [
        (name, C.c_int32) for name in ("key_index", "left_slot", "right_slot", "source_slot",
                                     "predicate_kind", "reserved")] + [
        ("left_constant", C.c_int64), ("right_constant", C.c_int64)]


class CaseMetrics(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("abi_version", C.c_uint32)] + [
        (name, C.c_int64) for name in ("producer_prepare_estimated_bytes",
                                     "predicate_retained_bytes", "feature_retained_bytes")]


class Api(single.Api):
    def __init__(self, lib):
        super().__init__(lib)
        functions = {
            "create": [C.POINTER(Spec), C.c_int32, C.POINTER(C.c_void_p)],
            "create_with_case_key": [C.POINTER(Spec), C.POINTER(CaseSpec), C.c_int32, C.POINTER(C.c_void_p)],
            "prepare_with_case_dictionary": [C.c_void_p, C.c_void_p, C.c_uint64, C.c_void_p],
            "get_case_metrics": [C.c_void_p, C.POINTER(CaseMetrics), C.c_size_t],
            "create_with_key_transforms": [C.POINTER(Spec), C.POINTER(C.c_int32), C.c_int64,
                                           C.c_int32, C.POINTER(C.c_void_p)],
            "prepare": [C.c_void_p, C.c_void_p, C.c_uint64],
            "capture": [C.c_void_p], "replay": [C.c_void_p, C.c_void_p, C.c_uint64],
            "export": [C.c_void_p, C.POINTER(Row), C.c_int64, C.POINTER(Domain), C.c_int64, C.POINTER(C.c_int64)],
            "get_metrics": [C.c_void_p, C.POINTER(Metrics)],
            "get_key_transform_metrics": [C.c_void_p, C.POINTER(TransformMetrics), C.c_size_t],
        }
        for name, args in functions.items():
            fn = getattr(lib, "tqex_prepared_multi_count_window_" + name)
            fn.argtypes, fn.restype = args + [C.c_char_p, C.c_size_t], C.c_int32
        lib.tqex_prepared_multi_count_window_destroy.argtypes = [C.c_void_p]
        lib.tqex_prepared_multi_count_window_destroy.restype = None

    def op(self, name, *args, **kwargs):
        self.call("tqex_prepared_multi_count_window_" + name, *args, **kwargs)

    def result(self, state, key_count, failure=None):
        out, domains, written = (Row * 10000)(), (Domain * 8)(), C.c_int64(-1)
        self.op("export", state, out, 10000, domains, 8, C.byref(written), failure=failure)
        if failure:
            assert written.value == 0
            return [], domains
        rows = []
        for row in out[:written.value]:
            assert list(row.key_values[key_count:]) == [0] * (8 - key_count)
            assert list(row.key_validity[key_count:]) == [0] * (8 - key_count)
            assert all(valid in (0, 1) for valid in row.key_validity)
            assert all(valid or value == 0 for value, valid in zip(row.key_values, row.key_validity))
            rows.append((tuple(row.key_values[i] if row.key_validity[i] else None
                               for i in range(key_count)), row.count))
        return rows, domains

    def metrics(self, state):
        metrics = Metrics()
        self.op("get_metrics", state, C.byref(metrics))
        assert metrics.retained_bytes == metrics.base_retained_bytes + metrics.private_pool_bytes
        return metrics

    def transform_metrics(self, state):
        metrics = TransformMetrics()
        self.op("get_key_transform_metrics", state, C.byref(metrics), C.sizeof(metrics))
        assert (metrics.struct_size, metrics.abi_version) == (32, 1)
        return metrics


@pytest.fixture(scope="module")
def api():
    path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", Path(__file__).resolve().parents[2] /
                               "native/build/libtqex_libtorch.so"))
    if not path.is_file():
        pytest.skip("native library is not built")
    lib = C.CDLL(str(path))
    assert hasattr(lib, "tqex_prepared_multi_count_window_create")
    return Api(lib)


def make_spec(n, key_count, key_type=6, descending=1, offset=1, limit=10, budget=64 << 20):
    keys = (Key * 8)()
    for i in range(key_count):
        keys[i] = Key(i, key_type if i == 0 else (1 if i % 2 else 2), i % 2)
    return Spec(Window(key_count, keys, descending, limit, offset), n, budget)


def fixture(api, device, n=257, key_count=2, key_type=6):
    first = [i % 5 if key_type == 6 else (-(1 << 63) if i % 3 == 0 else (1 << 63) - 1)
             for i in range(n)]
    second = [i % 7 - 3 for i in range(n)]
    first_valid = [int(i % 11 != 0) for i in range(n)]
    second_valid = [int(i % 13 != 0) for i in range(n)]
    batch = single.Batch(api, first, second, first_valid, second_valid, device, key_type, 1)
    columns = [first, second]
    validity = [first_valid, second_valid]
    for key in range(2, key_count):
        column = [(-(1 << 63) if i % 2 == 0 else (1 << 63) - 1)
                  if key % 2 == 0 else (i % (key + 3)) for i in range(n)]
        valid = [int(i % (key + 5) != 0) for i in range(n)]
        batch.add(column, 1 if key % 2 else 2, valid)
        columns.append(column); validity.append(valid)
    raw = [tuple(columns[key][i] if validity[key][i] else None for key in range(key_count))
           for i in range(n)]
    return batch, raw


def oracle(raw, mask, spec):
    counts = Counter(row for row, keep in zip(raw, mask) if keep)
    def rank(item):
        row, count = item
        return (-count if spec.window.descending else count, *[
            ((0 if spec.window.keys[i].nulls_first else 1), 0) if value is None else
            ((1 if spec.window.keys[i].nulls_first else 0), value) for i, value in enumerate(row)])
    return sorted(counts.items(), key=rank)[spec.window.offset:spec.window.offset + spec.window.limit]


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("predicate_kind,predicate_scalar,constant,offset", [
    (1, 1, 0, 0), (1, 1, 1, 2), (2, 2, 0, 0), (2, 2, 1, 2)])
def test_case_producer_full_input_nullable_changing_selection(
        api, device, predicate_kind, predicate_scalar, constant, offset):
    from test_workloads.clickbench import test_libtorch_string_case_dictionary_c_api as case
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    case.StringCaseDictionaryCApiTests.setUpClass()
    helper = case.StringCaseDictionaryCApiTests()
    n = 129
    # Exercise both source-domain reuse and insertion of missing empty category.
    values = [b"alpha", b"zeta", b"" if constant else b"beta", "猫".encode()] * 33
    values = values[:n]
    valid = [int(i % 7 != 0) for i in range(n)]
    condition = [int(i % 3 == 0) for i in range(n)]
    condition_valid = [int(i % 11 != 0) for i in range(n)]
    built = helper._build(values, valid, condition, condition_valid,
                          selection=[0] * n, device=device,
                          predicate_scalar=predicate_scalar)
    metadata, state = None, C.c_void_p()
    try:
        status, metadata, error = helper._prepare(built)
        assert status == 0, error
        spec = make_spec(n, 2, offset=offset, limit=20)
        spec.window.keys[0] = Key(built["source_slot"], 6, 0)
        spec.window.keys[1] = Key(built["adv_slot"], predicate_scalar, 1)
        descriptor = CaseSpec(48, 1, 0, built["search_slot"], built["adv_slot"],
                              built["source_slot"], predicate_kind, 0, constant, 0)
        api.op("create_with_case_key", C.byref(spec), C.byref(descriptor), device, C.byref(state))
        descriptor.left_constant = 999  # Native descriptor must be owned, not borrowed.
        api.op("prepare", state, built["batch"], 71, failure="transition")
        api.op("prepare_with_case_dictionary", state, built["batch"], 71, metadata)
        assert helper._selection(built["batch"], n) == []
        assert helper.library.tqex_batch_column_count(built["batch"]) == built["raw_column_count"]
        metrics = CaseMetrics()
        api.op("get_case_metrics", state, C.byref(metrics), C.sizeof(metrics))
        assert (metrics.struct_size, metrics.abi_version, metrics.feature_retained_bytes) == (32, 1, 0)
        assert metrics.predicate_retained_bytes >= n * 10
        assert metrics.producer_prepare_estimated_bytes == n * 192 + 65536
        assert api.transform_metrics(state).feature_payload_bytes == 0
        before = bytes(metrics)
        api.op("get_case_metrics", state, C.byref(metrics), 31, failure="capacity")
        assert bytes(metrics) == before
        api.op("capture", state)
        if device == 0:
            assert api.metrics(state).captured == 1
        derived = helper._info(metadata)
        raw = [((values[i] if valid[i] else None) if
                condition_valid[i] and (0 if condition[i] else 1) == constant else b"", 0)
               for i in range(n)]
        for mask in ([1] * n, [int(i % 2 == 0) for i in range(n)], [0] * n):
            api.call("tqex_batch_reset_selection", built["batch"])
            slot = helper._add_fixed(built["batch"], mask, 5, [1] * n)
            api.call("tqex_batch_intersect_selection_bool_slot", built["batch"], slot)
            api.op("replay", state, built["batch"], 71)
            rows, domains = api.result(state, 2)
            decoded = helper._export(metadata, [row[0][0] or 0 for row in rows],
                                     [int(row[0][0] is not None) for row in rows])
            actual = [((value, row[0][1]), row[1]) for value, row in zip(decoded, rows)]
            assert actual == oracle(raw, mask, spec)
            assert domains[0].id == derived.derived_domain_id
        api.op("replay", state, built["batch"], 72, failure="snapshot")
        api.result(state, 2, failure="not ready")
        # Column pages intentionally retain only raw columns (RawColumnAlias),
        # not dictionary codes/authority. This alias therefore tests rejection
        # of a missing authoritative source, NOT isolated predicate identity.
        alias = C.c_void_p()
        api.call("tqex_batch_create", n, device, C.byref(alias))
        try:
            for index in range(built["raw_column_count"]):
                if index == built["search_slot"]:
                    helper._add_fixed(C.cast(alias, C.POINTER(case.BatchState)),
                                      [0 if x else 1 for x in condition], 1, condition_valid)
                else:
                    page, slot = C.c_void_p(), C.c_int32(-1)
                    api.call("tqex_batch_capture_column_page", built["batch"], index, C.byref(page))
                    try:
                        api.call("tqex_batch_attach_column_page", alias, page, C.byref(slot))
                        assert slot.value == index
                    finally:
                        api.lib.tqex_column_page_destroy(page)
            query_domain = api.lib.tqex_batch_query_dictionary_domain
            query_domain.argtypes = [C.c_void_p, C.c_int32, C.POINTER(single.Dictionary),
                                     C.c_char_p, C.c_size_t]
            query_domain.restype = C.c_int32
            missing_domain = single.Dictionary()
            api.call("tqex_batch_query_dictionary_domain", alias, built["source_slot"],
                     C.byref(missing_domain))
            assert (missing_domain.id, missing_domain.cardinality, missing_domain.semantics) == (0, 0, 0)
            api.op("replay", state, alias, 71, failure="invalid multi COUNT tensor layout")
            api.result(state, 2, failure="not ready")
        finally:
            api.lib.tqex_batch_destroy(alias)
        rejected = C.c_void_p()
        try:
            descriptor.left_constant = constant
            spec.max_workspace_bytes = 1
            api.op("create_with_case_key", C.byref(spec), C.byref(descriptor), device, C.byref(rejected))
            api.op("prepare_with_case_dictionary", rejected, built["batch"], 71, metadata, failure="budget")
            assert not api.metrics(rejected).prepared
        finally:
            api.lib.tqex_prepared_multi_count_window_destroy(rejected)
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        helper._destroy_built(built, metadata)


@pytest.mark.parametrize("field,value", [("struct_size", 47), ("abi_version", 2), ("reserved", 1),
    ("predicate_kind", 3), ("left_constant", 1 << 31), ("right_constant", -(1 << 31) - 1),
    ("source_slot", 1), ("key_index", 8)])
def test_case_descriptor_rejects_without_publication(api, field, value):
    spec = make_spec(10, 2)
    descriptor = CaseSpec(48, 1, 0, 2, 3, 0, 1, 0, 0, 0)
    setattr(descriptor, field, value)
    state = C.c_void_p(123)
    api.op("create_with_case_key", C.byref(spec), C.byref(descriptor), -1, C.byref(state), failure="CASE")
    assert not state.value


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("key_count,key_type", [(2, 6), (3, 2), (8, 6)])
@pytest.mark.parametrize("descending", [0, 1])
def test_nullable_keys_original_extremes_and_selection(api, device, key_count, key_type, descending):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    batch, raw = fixture(api, device, key_count=key_count, key_type=key_type)
    state = C.c_void_p()
    try:
        spec = make_spec(batch.n, key_count, key_type, descending)
        api.op("create", C.byref(spec), device, C.byref(state))
        batch.select([0] * batch.n)
        api.op("prepare", state, batch.handle, 183)
        api.result(state, key_count, failure="output not ready")
        for capture in (False, True):
            if capture:
                api.op("capture", state)
                assert bool(api.metrics(state).captured) == (device == 0)
            for mask in ([1] * batch.n, [int(i % 3 != 0) for i in range(batch.n)],
                         [0] * batch.n, [int(i % 11 == 0) for i in range(batch.n)], [1] * batch.n):
                batch.select(mask)
                api.op("replay", state, batch.handle, 183)
                rows, domains = api.result(state, key_count)
                assert rows == oracle(raw, mask, spec)
                assert domains[0].id == (71 if key_type == 6 else 0)
                assert all(domain.id == 0 and domain.semantics == 0 for domain in domains[1:key_count])
                assert api.result(state, key_count)[0] == rows
        api.op("replay", state, batch.handle, 184, failure="snapshot mismatch")
        api.result(state, key_count, failure="output not ready")
        api.op("replay", state, batch.handle, 183)
        clone, _ = fixture(api, device, key_count=key_count, key_type=key_type)
        try:
            api.op("replay", state, clone.handle, 183, failure="storage mismatch")
            api.result(state, key_count, failure="output not ready")
        finally:
            clone.close()
        if key_type == 6:
            batch.domain(72, 1 << 24)
            api.op("replay", state, batch.handle, 183, failure="domain mismatch")
            api.result(state, key_count, failure="output not ready")
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("n,limit,offset", [(0, 10, 0), (7, 0, 0), (7, 10, 10000), (7, 10000, 10000)])
def test_empty_and_independently_bounded_windows(api, device, n, limit, offset):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    batch, raw = fixture(api, device, n=n)
    state = C.c_void_p()
    try:
        spec = make_spec(n, 2, limit=limit, offset=offset)
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 1)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 1)
        assert api.result(state, 2)[0] == oracle(raw, [1] * n, spec)
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_empty_window_is_captured_not_merely_fallen_back(api):
    # OFFSET at or past the group count leaves nothing to replay. The dense
    # replay input is only admitted behind a captured graph, so a window with
    # no rows must still report a real (empty) graph rather than the capture
    # failure that captured=0 means everywhere else.
    n = 7
    batch, raw = fixture(api, 0, n=n)
    state = C.c_void_p()
    try:
        spec = make_spec(n, 2, limit=10, offset=10000)
        api.op("create", C.byref(spec), 0, C.byref(state))
        api.op("prepare", state, batch.handle, 1)
        api.op("capture", state)
        captured = api.metrics(state)
        assert captured.output_capacity == 0
        assert captured.captured == 1
        assert captured.capture_fallback == 0
        api.op("replay", state, batch.handle, 1)
        assert api.metrics(state).last_replay_used_graph == 1
        assert api.result(state, 2)[0] == oracle(raw, [1] * n, spec) == []
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


def test_source_alias_ownership_and_duplicate_slot_charging(api):
    batch, _ = fixture(api, -1, key_type=2)
    state, alias = C.c_void_p(), C.c_void_p()
    pages = []
    try:
        spec = make_spec(batch.n, 2, key_type=2, offset=0)
        # Repeated references are legal and may conservatively count storage twice.
        spec.window.keys[1] = Key(0, 2, 1)
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, 5)
        api.op("replay", state, batch.handle, 5)
        expected = api.result(state, 2)[0]
        api.call("tqex_batch_create", batch.n, -1, C.byref(alias))
        page, slot = C.c_void_p(), C.c_int32()
        api.call("tqex_batch_capture_column_page", batch.handle, 0, C.byref(page))
        pages.append(page)
        api.call("tqex_batch_attach_column_page", alias, page, C.byref(slot))
        batch.close()
        for page in pages:
            api.lib.tqex_column_page_destroy(page)
        pages.clear()
        api.op("replay", state, alias, 5)
        assert api.result(state, 2)[0] == expected
    finally:
        for page in pages:
            api.lib.tqex_column_page_destroy(page)
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        api.lib.tqex_batch_destroy(alias)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
def test_budget_rejection_and_partial_state_cannot_export(api, device):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    batch, _ = fixture(api, device)
    state = C.c_void_p()
    try:
        spec = make_spec(batch.n, 2, budget=1)
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 5, failure="prepare budget")
        api.op("prepare", state, batch.handle, 5, failure="prepare transition")
        api.op("replay", state, batch.handle, 5, failure="snapshot mismatch")
        api.result(state, 2, failure="output not ready")
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
def test_skewed_complete_tuple_stripes_and_mask_changes(api, device):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n, hot = 65536, 60000
    keys = [0 if i < hot else i - hot + 1 for i in range(n)]
    batch = single.Batch(api, keys, [1] * n, [1] * n, [1] * n, device, 6, 1)
    raw = [(key, 1) for key in keys]
    state = C.c_void_p()
    try:
        spec = make_spec(n, 2, offset=0)
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 42)
        m = api.metrics(state)
        assert m.stripe_count <= m.group_count + n // 128
        assert m.stripe_count > m.group_count if device == 0 else m.stripe_count == m.group_count
        api.op("capture", state)
        for mask in ([int(i >= hot) for i in range(n)], [0] * n, [1] * n):
            batch.select(mask)
            api.op("replay", state, batch.handle, 42)
            assert api.result(state, 2)[0] == oracle(raw, mask, spec)
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_private_pool_budget_rejection_keeps_eager_replay(api):
    batch, raw = fixture(api, 0)
    state = C.c_void_p()
    try:
        spec = make_spec(batch.n, 2)
        api.op("create", C.byref(spec), 0, C.byref(state))
        api.op("prepare", state, batch.handle, 51)
        before = api.metrics(state)
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        state = C.c_void_p()
        spec.max_workspace_bytes = max(before.prepare_estimated_bytes, before.base_retained_bytes)
        api.op("create", C.byref(spec), 0, C.byref(state))
        api.op("prepare", state, batch.handle, 51)
        api.op("capture", state)
        metrics = api.metrics(state)
        assert not metrics.captured and metrics.capture_fallback
        assert metrics.private_pool_bytes == 0
        assert metrics.retained_bytes <= spec.max_workspace_bytes
        api.op("replay", state, batch.handle, 51)
        assert api.result(state, 2)[0] == oracle(raw, [1] * batch.n, spec)
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


def minute_fixture(api, device, n=257):
    inf = (1 << 63) - 1
    stamp_cases = [-inf, inf, -(1 << 63), -(1 << 63) + 2, -120000001,
                   -60000000, -1, 0, 59999999, 60000000, 3600000000, inf - 1]
    timestamps = [stamp_cases[i % len(stamp_cases)] for i in range(n)]
    timestamp_validity = [int(i % 17 != 0) for i in range(n)]
    labels = [i % 5 for i in range(n)]
    label_validity = [int(i % 19 != 0) for i in range(n)]
    users = [-(1 << 63) if i % 2 else (1 << 63) - 1 for i in range(n)]
    user_validity = [int(i % 23 != 0) for i in range(n)]
    batch = single.Batch(api, labels, timestamps, label_validity, timestamp_validity, device, 6, 2)
    batch.add(users, 2, user_validity)
    effective = [
        (users[i] if user_validity[i] else None,
         ((timestamps[i] // 60000000) % 60) if timestamp_validity[i] and timestamps[i] not in (-inf, inf) else None,
         labels[i] if label_validity[i] else None)
        for i in range(n)]
    return batch, effective


def minute_spec(n, descending=1, nulls_first=0, limit=10, offset=1, budget=64 << 20):
    keys = (Key * 8)()
    keys[0], keys[1], keys[2] = Key(2, 2, 0), Key(1, 2, nulls_first), Key(0, 6, 1)
    return Spec(Window(3, keys, descending, limit, offset), n, budget)


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("descending,nulls_first", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_fixed_minute_producer_mixed_keys_full_input_and_graph(api, device, descending, nulls_first):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    batch, effective = minute_fixture(api, device)
    state = C.c_void_p()
    try:
        spec = minute_spec(batch.n, descending, nulls_first)
        kinds = (C.c_int32 * 3)(0, 1, 0)
        api.op("create_with_key_transforms", C.byref(spec), kinds, 3, device, C.byref(state))
        kinds[1] = 0  # Descriptor input must have been copied by creation.
        batch.select([0] * batch.n)
        api.op("prepare", state, batch.handle, 901)
        tm = api.transform_metrics(state)
        assert tm.transformed_key_count == 1
        assert tm.feature_payload_bytes == batch.n * 9
        assert tm.producer_prepare_estimated_bytes == batch.n * 64 + 65536
        assert api.metrics(state).prepare_estimated_bytes >= tm.producer_prepare_estimated_bytes
        before_bytes = api.metrics(state).base_retained_bytes
        for capture in (False, True):
            if capture:
                api.op("capture", state)
                assert bool(api.metrics(state).captured) == (device == 0)
            for mask in ([1] * batch.n, [0] * batch.n,
                         [int(i % 7 == 0) for i in range(batch.n)], [1] * batch.n):
                batch.select(mask)
                api.op("replay", state, batch.handle, 901)
                actual, domains = api.result(state, 3)
                assert actual == oracle(effective, mask, spec)
                assert all(d.id == 0 and d.cardinality == 0 and d.semantics == 0 for d in domains[:2])
                assert domains[2].id == 71
                assert api.metrics(state).base_retained_bytes == before_bytes
                assert api.transform_metrics(state).feature_payload_bytes == batch.n * 9
        clone, _ = minute_fixture(api, device)
        try:
            api.op("replay", state, clone.handle, 901, failure="storage mismatch")
            api.result(state, 3, failure="output not ready")
        finally:
            clone.close()
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
def test_minute_infinities_merge_with_null_not_valid_zero(api, device):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    inf = (1 << 63) - 1
    batch = single.Batch(api, [1] * 4, [-inf, inf, 42, 0], [1] * 4, [1, 1, 1, 0], device, 2, 2)
    state = C.c_void_p()
    try:
        spec = make_spec(4, 2, key_type=2, offset=0)
        spec.window.keys[1] = Key(1, 2, 0)
        api.op("create_with_key_transforms", C.byref(spec), (C.c_int32 * 2)(0, 1), 2, device, C.byref(state))
        api.op("prepare", state, batch.handle, 902)
        api.op("replay", state, batch.handle, 902)
        assert api.result(state, 2)[0] == [((1, None), 3), ((1, 0), 1)]
    finally:
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


def test_raw_transform_kinds_preserve_v1_payload_accounting(api):
    batch, raw = fixture(api, -1, key_type=2)
    states = [C.c_void_p(), C.c_void_p()]
    try:
        spec = make_spec(batch.n, 2, key_type=2)
        api.op("create", C.byref(spec), -1, C.byref(states[0]))
        api.op("create_with_key_transforms", C.byref(spec), (C.c_int32 * 2)(0, 0), 2, -1, C.byref(states[1]))
        for state in states:
            api.op("prepare", state, batch.handle, 903)
            api.op("replay", state, batch.handle, 903)
            assert api.result(state, 2)[0] == oracle(raw, [1] * batch.n, spec)
            tm = api.transform_metrics(state)
            assert (tm.transformed_key_count, tm.feature_payload_bytes, tm.producer_prepare_estimated_bytes) == (0, 0, 0)
        assert api.metrics(states[0]).base_retained_bytes == api.metrics(states[1]).base_retained_bytes
        assert api.metrics(states[0]).prepare_estimated_bytes == api.metrics(states[1]).prepare_estimated_bytes
    finally:
        for state in states:
            api.lib.tqex_prepared_multi_count_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
def test_minute_producer_budget_preflight_and_empty_input(api, device):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    for n in (0, 17):
        batch, effective = minute_fixture(api, device, n)
        state = C.c_void_p()
        try:
            complete_estimate = n * (64 + 48 * 3) + 1048576 + n * 64 + 65536
            spec = minute_spec(n, offset=0, budget=complete_estimate - 1)
            api.op("create_with_key_transforms", C.byref(spec), (C.c_int32 * 3)(0, 1, 0), 3, device, C.byref(state))
            api.op("prepare", state, batch.handle, 904, failure="prepare budget")
            assert api.transform_metrics(state).feature_payload_bytes == 0
            api.lib.tqex_prepared_multi_count_window_destroy(state)
            state = C.c_void_p()
            spec.max_workspace_bytes = 64 << 20
            api.op("create_with_key_transforms", C.byref(spec), (C.c_int32 * 3)(0, 1, 0), 3, device, C.byref(state))
            api.op("prepare", state, batch.handle, 904)
            api.op("replay", state, batch.handle, 904)
            assert api.result(state, 3)[0] == oracle(effective, [1] * n, spec)
            metadata = TransformMetrics()
            metadata.struct_size = 1234
            api.op("get_key_transform_metrics", state, C.byref(metadata), 31, failure="metrics output")
            assert metadata.struct_size == 1234
        finally:
            api.lib.tqex_prepared_multi_count_window_destroy(state)
            batch.close()


def test_invalid_key_transforms_fail_before_creation(api):
    spec = minute_spec(3)
    for kinds, count, reason in (((0, 1), 2, "arity"), ((0, 99, 0), 3, "unsupported"),
                                  ((0, 0, 1), 3, "INT64 TIMESTAMP")):
        state = C.c_void_p(1234)
        api.op("create_with_key_transforms", C.byref(spec), (C.c_int32 * len(kinds))(*kinds),
               count, -1, C.byref(state), failure=reason)
        assert state.value is None


def test_minute_feature_pins_raw_source_and_rejects_equal_feature_replacement(api):
    inf = (1 << 63) - 1
    batch = single.Batch(api, [1, 1, 2], [-1, 0, inf], [1] * 3, [1] * 3, -1, 2, 2)
    state, alias, replacement = C.c_void_p(), C.c_void_p(), C.c_void_p()
    pages = []
    try:
        spec = make_spec(3, 2, key_type=2, offset=0)
        spec.window.keys[1] = Key(1, 2, 1)
        api.op("create_with_key_transforms", C.byref(spec), (C.c_int32 * 2)(0, 1), 2, -1, C.byref(state))
        api.op("prepare", state, batch.handle, 905)
        api.call("tqex_batch_create", 3, -1, C.byref(alias))
        api.call("tqex_batch_create", 3, -1, C.byref(replacement))
        for index in (0, 1):
            page, slot = C.c_void_p(), C.c_int32(-1)
            api.call("tqex_batch_capture_column_page", batch.handle, index, C.byref(page))
            pages.append(page)
            api.call("tqex_batch_attach_column_page", alias, page, C.byref(slot))
            if index == 0:
                # Keep raw user-key identity identical. Only the timestamp
                # source below changes, despite producing the same minutes.
                api.call("tqex_batch_attach_column_page", replacement, page, C.byref(slot))
        changed = (C.c_int64 * 3)(3599999999, 3600000000, inf)
        slot = C.c_int32(-1)
        api.call("tqex_batch_add_column", replacement, C.cast(changed, C.c_void_p), 2,
                 None, C.byref(slot))
        assert slot.value == 1
        batch.close()
        for page in pages:
            api.lib.tqex_column_page_destroy(page)
        pages.clear()
        api.op("replay", state, alias, 905)
        expected = oracle([(1, 59), (1, 0), (2, None)], [1] * 3, spec)
        assert api.result(state, 2)[0] == expected
        api.op("replay", state, replacement, 905, failure="storage mismatch")
        api.result(state, 2, failure="output not ready")
        api.op("replay", state, alias, 905)
        assert api.result(state, 2)[0] == expected
    finally:
        for page in pages:
            api.lib.tqex_column_page_destroy(page)
        api.lib.tqex_prepared_multi_count_window_destroy(state)
        api.lib.tqex_batch_destroy(alias)
        api.lib.tqex_batch_destroy(replacement)
        batch.close()
