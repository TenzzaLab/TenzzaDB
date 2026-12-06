"""Prepared count-window input identity, nullable ordering and replay oracles."""
import ctypes as C
import os
from pathlib import Path

import pytest
import torch


def test_execution_failure_invalidates_output_after_identity_validation():
    # The ABI has no safe execution-failure injection hook. This placement
    # contract complements dynamic identity-rejection tests that retain the
    # prior rows; it does not claim to inject an allocator OOM dynamically.
    source = (Path(__file__).resolve().parents[2] / "native" / "src" /
              "tqex_prepared_count_window_c_api.cpp").read_text()
    replay = source.split('extern "C" int32_t tqex_prepared_count_window_replay', 1)[1].split(
        'extern "C" int32_t tqex_prepared_count_window_export', 1)[0]
    validation, execution = replay.split("s->ready = false;", 1)
    for contract in ("snapshot == s->snapshot", "Batch(*s, batch)",
                     "prepared count key storage identity mismatch",
                     "prepared count DISTINCT storage identity mismatch"):
        assert contract in validation
    assert "s->selection.copy_" not in validation
    assert "ReplayBody(*s)" not in validation
    assert "s->used_graph = false;" not in validation
    execution, success = execution.split(
        "s->used_graph = s->captured && !pristine_counts;", 1
    )
    assert execution.index("s->used_graph = false;") < execution.index("s->selection.copy_")
    assert execution.count("s->selection.copy_(batch->selection);") == 2
    assert "s->ready = true;" not in execution
    assert "s->ready = true;" in success
    assert "++s->replays;" in success


class Spec(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ("key_slot", "key_scalar_type", "distinct_slot",
        "distinct_scalar_type", "order_kind", "descending", "nulls_first")] + [
        (n, C.c_int64) for n in ("limit", "offset", "max_input_rows", "max_workspace_bytes")]


class Row(C.Structure):
    _fields_ = [(n, C.c_int64) for n in ("key_value", "count", "distinct_count")] + [
        ("key_validity", C.c_int32), ("reserved", C.c_int32)]


class Dictionary(C.Structure):
    _fields_ = [("id", C.c_uint64), ("cardinality", C.c_int64), ("semantics", C.c_int32)]


class Domain(C.Structure):
    _fields_ = [("key_scalar_type", C.c_int32), ("dictionary", Dictionary)]


class Metrics(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ("prepared", "captured", "capture_fallback",
        "last_replay_used_graph")] + [(n, C.c_int64) for n in ("row_count", "group_count",
        "pair_count", "replay_count", "resident_payload_bytes", "private_pool_bytes")]


class Api:
    def __init__(self, lib):
        self.lib = lib
        suffix = [C.c_char_p, C.c_size_t]
        functions = {
            "create": [C.POINTER(Spec), C.c_int32, C.POINTER(C.c_void_p)],
            "prepare": [C.c_void_p, C.c_void_p, C.c_uint64],
            "capture": [C.c_void_p], "replay": [C.c_void_p, C.c_void_p, C.c_uint64],
            "export": [C.c_void_p, C.POINTER(Row), C.c_int64, C.POINTER(C.c_int64)],
            "get_domain": [C.c_void_p, C.POINTER(Domain)],
            "get_metrics": [C.c_void_p, C.POINTER(Metrics)],
        }
        for name, args in functions.items():
            fn = getattr(lib, "tqex_prepared_count_window_" + name)
            fn.argtypes, fn.restype = args + suffix, C.c_int32
        batches = {
            "create": [C.c_int64, C.c_int32, C.POINTER(C.c_void_p)],
            "add_column": [C.c_void_p, C.c_void_p, C.c_int32, C.POINTER(C.c_uint8), C.POINTER(C.c_int32)],
            "add_string_column": [C.c_void_p, C.POINTER(C.c_int64), C.POINTER(C.c_uint8), C.c_int64,
                                  C.POINTER(C.c_uint8), C.POINTER(C.c_int32), C.POINTER(C.c_int32)],
            "attach_dictionary_domain": [C.c_void_p, C.c_int32, C.POINTER(C.c_int32), C.c_int64, C.POINTER(Dictionary)],
            "reset_selection": [C.c_void_p], "intersect_selection_bool_slot": [C.c_void_p, C.c_int32],
            "capture_column_page": [C.c_void_p, C.c_int32, C.POINTER(C.c_void_p)],
            "attach_column_page": [C.c_void_p, C.c_void_p, C.POINTER(C.c_int32)],
        }
        for name, args in batches.items():
            fn = getattr(lib, "tqex_batch_" + name)
            fn.argtypes, fn.restype = args + suffix, C.c_int32
        for name in ("tqex_prepared_count_window_destroy", "tqex_batch_destroy", "tqex_column_page_destroy"):
            getattr(lib, name).argtypes, getattr(lib, name).restype = [C.c_void_p], None

    def call(self, name, *args, failure=None):
        error = C.create_string_buffer(512)
        status = getattr(self.lib, name)(*args, error, len(error))
        if failure is None:
            assert status == 0, error.value.decode()
        else:
            assert status != 0
            assert failure in error.value.decode()

    def op(self, name, *args, **kwargs):
        self.call("tqex_prepared_count_window_" + name, *args, **kwargs)

    def result(self, state):
        out, written = (Row * 10000)(), C.c_int64()
        self.op("export", state, out, 10000, C.byref(written))
        assert all(r.reserved == 0 for r in out[:written.value])
        return [(r.key_value if r.key_validity else None, r.count, r.distinct_count) for r in out[:written.value]]

    def metrics(self, state):
        out = Metrics()
        self.op("get_metrics", state, C.byref(out))
        return out


@pytest.fixture(scope="module")
def api():
    path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", Path(__file__).resolve().parents[2] /
                               "native/build/libtqex_libtorch.so"))
    if not path.is_file():
        pytest.skip("native library is not built")
    lib = C.CDLL(str(path))
    assert hasattr(lib, "tqex_prepared_count_window_create"), "build must include prepared count window"
    return Api(lib)


class Batch:
    def __init__(self, api, keys, values, key_valid, value_valid, device, key_type=2, value_type=2):
        self.api, self.n, self.buffers, self.handle = api, len(keys), [], C.c_void_p()
        self.keys, self.values, self.key_valid, self.value_valid = keys, values, key_valid, value_valid
        api.call("tqex_batch_create", self.n, device, C.byref(self.handle))
        try:
            if key_type == 6:
                offsets, raw = [0], bytearray()
                for code, valid in zip(keys, key_valid):
                    raw.extend((f"key-{code:08d}" if valid else "").encode())
                    offsets.append(len(raw))
                off, data, valid = (C.c_int64 * len(offsets))(*offsets), (C.c_uint8 * len(raw))(*raw), self.u8(key_valid)
                self.buffers.extend([off, data])
                slot = C.c_int32()
                api.call("tqex_batch_add_string_column", self.handle, off, data, len(raw), valid, None, C.byref(slot))
                assert slot.value == 0
                self.domain(71, 1 << 24)
            else:
                self.add(keys, key_type, key_valid)
            self.add(values, value_type, value_valid)
        except Exception:
            self.close()
            raise

    def u8(self, values):
        out = (C.c_uint8 * len(values))(*values)
        self.buffers.append(out)
        return out

    def add(self, values, kind, validity=None):
        ctype = {1: C.c_int32, 2: C.c_int64, 5: C.c_uint8}[kind]
        buffer = (ctype * len(values))(*values)
        self.buffers.append(buffer)
        slot = C.c_int32()
        self.api.call("tqex_batch_add_column", self.handle, C.cast(buffer, C.c_void_p), kind,
                      self.u8(validity) if validity is not None else None, C.byref(slot))
        return slot.value

    def domain(self, identity, cardinality, semantics=2):
        codes = (C.c_int32 * self.n)(*[k if v else 0 for k, v in zip(self.keys, self.key_valid)])
        self.buffers.append(codes)
        domain = Dictionary(identity, cardinality, semantics)
        self.api.call("tqex_batch_attach_dictionary_domain", self.handle, 0, codes, self.n, C.byref(domain))

    def select(self, mask):
        slot = self.add(mask, 5)
        self.api.call("tqex_batch_reset_selection", self.handle)
        self.api.call("tqex_batch_intersect_selection_bool_slot", self.handle, slot)

    def close(self):
        if self.handle:
            self.api.lib.tqex_batch_destroy(self.handle)
            self.handle = C.c_void_p()


def spec_for(n, key_type, order, descending, nulls_first, offset=0, distinct=True, value_type=2):
    return Spec(0, key_type, 1 if distinct else -1, value_type, order, descending,
                nulls_first, 10, offset, n, 64 << 20)


def oracle(batch, mask, spec):
    groups = {}
    for i, selected in enumerate(mask):
        if not selected:
            continue
        key = batch.keys[i] if batch.key_valid[i] else None
        count, values = groups.setdefault(key, [0, set()])
        groups[key][0] = count + 1
        if spec.distinct_slot >= 0 and batch.value_valid[i]:
            values.add(batch.values[i])
    def rank(item):
        key, (count, values) = item
        metric = count if spec.order_kind == 1 else len(values)
        null_rank = (0 if spec.nulls_first else 1) if key is None else (1 if spec.nulls_first else 0)
        return (-metric if spec.descending else metric, null_rank, key or 0)
    rows = [(key, count, len(values)) for key, (count, values) in sorted(groups.items(), key=rank)]
    return rows[spec.offset:spec.offset + spec.limit]


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("key_type", [1, 2, 6])
@pytest.mark.parametrize("order,descending,nulls_first,offset", [(1, 1, 0, 0), (1, 0, 1, 2), (2, 1, 0, 1), (2, 0, 1, 0)])
def test_arbitrary_selection_nullable_keys_zero_distinct_and_offset(api, device, key_type, order, descending, nulls_first, offset):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    keys = [0, 0, 17, 19, 19, 99999, 99999, 0, 0, 7]
    if key_type == 2:
        keys[0] = keys[1] = -(1 << 63)
        keys[5] = keys[6] = (1 << 63) - 1
    values = [-(1 << 63), -(1 << 63), 2, 3, 4, 5, 5, 6, (1 << 63) - 1, 8]
    batch = Batch(api, keys, values, [1, 1, 1, 1, 1, 1, 1, 0, 0, 1], [1, 0, 0, 1, 1, 0, 0, 1, 1, 0], device, key_type)
    state = C.c_void_p()
    try:
        spec = spec_for(batch.n, key_type, order, descending, nulls_first, offset, distinct=(order == 2))
        api.op("create", C.byref(spec), device, C.byref(state))
        batch.select([0] * batch.n)
        api.op("prepare", state, batch.handle, 31)
        domain = Domain()
        api.op("get_domain", state, C.byref(domain))
        assert domain.key_scalar_type == key_type
        assert domain.dictionary.id == (71 if key_type == 6 else 0)
        # Sparse dictionary cardinality is 2^24; actual index remains tiny.
        assert api.metrics(state).resident_payload_bytes < 1 << 20
        masks = [[1] * batch.n, [int(i % 2) for i in range(batch.n)], [0] * batch.n,
                 [int(i in (2, 5, 6, 9)) for i in range(batch.n)]]
        for capture in [False, True]:
            if capture:
                api.op("capture", state)
                assert bool(api.metrics(state).captured) == (device == 0)
            for mask in masks:
                batch.select(mask)
                api.op("replay", state, batch.handle, 31)
                assert api.result(state) == oracle(batch, mask, spec)
        last = api.result(state)
        api.op("replay", state, batch.handle, 32, failure="snapshot mismatch")
        assert api.result(state) == last
        if key_type == 6:
            batch.domain(72, 1 << 24)
            api.op("replay", state, batch.handle, 31, failure="domain mismatch")
            batch.domain(71, (1 << 24) - 1)
            api.op("replay", state, batch.handle, 31, failure="domain mismatch")
            batch.domain(71, 1 << 24)
            api.op("replay", state, batch.handle, 31, failure="storage identity")
        else:
            other = Batch(api, keys, values, batch.key_valid, batch.value_valid, device, key_type)
            try:
                api.op("replay", state, other.handle, 31, failure="storage identity")
            finally:
                other.close()
        assert api.result(state) == last
    finally:
        api.lib.tqex_prepared_count_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("empty,limit,offset", [(True, 10, 0), (False, 0, 0), (False, 10, 10000), (False, 10, 0)])
def test_empty_inputs_and_window_boundaries(api, device, empty, limit, offset):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    values = [] if empty else [1, 2, 3]
    batch = Batch(api, values, values, [0] * len(values), [0] * len(values), device, value_type=1)
    state = C.c_void_p()
    try:
        spec = spec_for(len(values), 2, 2, 0, 1, offset, value_type=1)
        spec.limit = limit
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 1)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 1)
        assert api.result(state) == oracle(batch, [1] * len(values), spec)
    finally:
        api.lib.tqex_prepared_count_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
def test_pristine_selection_uses_prepared_full_input_counts_then_tracks_selection(api, device):
    # The pristine fast path freezes full-input counts at prepare. It must not
    # leak into a later selective replay once the batch's pristine proof is
    # invalidated, including after a CUDA Graph was captured.
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    keys = [3, 3, 3, 7, 7, 11, 11, 11, 11]
    values = [1, 1, 2, 4, 5, 6, 6, 6, 7]
    batch = Batch(api, keys, values, [1] * len(keys), [1] * len(values), device)
    state = C.c_void_p()
    try:
        spec = spec_for(batch.n, 2, 2, 1, 0)
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 77)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 77)
        assert api.result(state) == oracle(batch, [1] * batch.n, spec)

        mask = [1, 0, 1, 0, 1, 1, 0, 1, 0]
        batch.select(mask)
        api.op("replay", state, batch.handle, 77)
        assert api.result(state) == oracle(batch, mask, spec)
    finally:
        api.lib.tqex_prepared_count_window_destroy(state)
        batch.close()


def test_numeric_alias_ownership_and_create_validation(api):
    assert C.sizeof(Row) == 32
    for field, value in [("offset", -1), ("limit", 10001), ("descending", 2),
                         ("max_input_rows", 2097153), ("distinct_slot", -1)]:
        spec = spec_for(3, 2, 2, 0, 1)
        setattr(spec, field, value)
        state = C.c_void_p()
        api.op("create", C.byref(spec), -1, C.byref(state), failure="specification")
        assert not state
    batch = Batch(api, [1, 1, 0], [7, 8, 9], [1, 1, 0], [1, 0, 1], -1)
    state, alias = C.c_void_p(), C.c_void_p()
    pages = []
    try:
        spec = spec_for(3, 2, 2, 0, 1)
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, 0, failure="snapshot")
        api.op("prepare", state, batch.handle, 11)
        api.call("tqex_batch_create", 3, -1, C.byref(alias))
        for index in [0, 1]:
            page, slot = C.c_void_p(), C.c_int32()
            api.call("tqex_batch_capture_column_page", batch.handle, index, C.byref(page))
            pages.append(page)
            api.call("tqex_batch_attach_column_page", alias, page, C.byref(slot))
            assert slot.value == index
        batch.close()
        for page in pages:
            api.lib.tqex_column_page_destroy(page)
        pages.clear()
        api.op("replay", state, alias, 11)
        assert api.result(state) == [(None, 1, 1), (1, 2, 1)]
    finally:
        for page in pages:
            api.lib.tqex_column_page_destroy(page)
        api.lib.tqex_prepared_count_window_destroy(state)
        api.lib.tqex_batch_destroy(alias)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
def test_repeated_pair_presence_and_small_group_partitions(api, device):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n = 131073
    batch = Batch(api, [1] * n, [9] * n, [1] * n, [1] * n, device, value_type=1)
    state = C.c_void_p()
    try:
        spec = spec_for(n, 2, 2, 1, 0, value_type=1)
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 4)
        api.op("capture", state)
        for mask in [[int(i % 7 == 0) for i in range(n)], [0] * n, [1] * n]:
            batch.select(mask)
            api.op("replay", state, batch.handle, 4)
            assert api.result(state) == ([(1, sum(mask), 1)] if any(mask) else [])
    finally:
        api.lib.tqex_prepared_count_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("distinct", [False, True])
def test_skewed_groups_and_pairs_recompute_arbitrary_selection(api, device, distinct):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n, hot = 65536, 60000
    # High cardinality keeps the global N/G ratio low, while one individual
    # group is extremely hot. Its pairs mix one repeated value and many unique
    # values, exercising both row-to-pair and pair-to-group reduction skew.
    keys = [0 if i < hot else i - hot + 1 for i in range(n)]
    values = [7 if i % 2 == 0 else i for i in range(n)]
    key_valid = [int(i < n - 64) for i in range(n)]
    value_valid = [int(i % 23 != 0 and i < n - 256) for i in range(n)]
    batch = Batch(api, keys, values, key_valid, value_valid, device, key_type=6)
    state = C.c_void_p()
    try:
        spec = spec_for(n, 6, 2 if distinct else 1, 1, 1, distinct=distinct)
        api.op("create", C.byref(spec), device, C.byref(state))
        batch.select([0] * n)
        api.op("prepare", state, batch.handle, 991)
        before = api.metrics(state)
        # This bound excludes graph-private allocations, but includes every
        # retained source/index/partial tensor. G*256 lanes would exceed it.
        assert before.resident_payload_bytes < n * 128 + before.group_count * 128
        masks = [
            [int(i >= hot) for i in range(n)],
            [int(i < hot) for i in range(n)],
            [int(i % 256 == 0) for i in range(n)],
            [int(i >= n - 256) for i in range(n)],  # zero-DISTINCT groups survive
            [0] * n,
            [1] * n,
        ]
        for capture in (False, True):
            if capture:
                api.op("capture", state)
                assert bool(api.metrics(state).captured) == (device == 0)
            for mask in masks:
                batch.select(mask)
                api.op("replay", state, batch.handle, 991)
                assert api.result(state) == oracle(batch, mask, spec)
    finally:
        api.lib.tqex_prepared_count_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("frequency", [128, 129])
@pytest.mark.parametrize("unique_values", [False, True])
def test_identity_stripe_merge_frequency_boundaries(api, device, frequency, unique_values):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n = frequency * 2
    keys = [0] * frequency + [99] * frequency
    key_valid = [1] * frequency + [0] * frequency
    values = [i % frequency if unique_values else 7 for i in range(n)]
    batch = Batch(api, keys, values, key_valid, [1] * n, device)
    state = C.c_void_p()
    try:
        spec = spec_for(n, 2, 2, 1, 1)
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, 1921)
        # At 128 all three lane maps are identity. At 129, group merging
        # stripes; unique values retain identity row-to-pair merging, while
        # repeated values retain identity pair-to-group merging. The second
        # group is SQL NULL, with an unrelated nonzero physical carrier.
        masks = [[1] * n, [int(i < frequency) for i in range(n)],
                 [int(i >= frequency) for i in range(n)],
                 [int(i % 2) for i in range(n)], [0] * n, [1] * n]
        for capture in (False, True):
            if capture:
                api.op("capture", state)
                assert bool(api.metrics(state).captured) == (device == 0)
            for mask in masks:
                batch.select(mask)
                api.op("replay", state, batch.handle, 1921)
                assert api.result(state) == oracle(batch, mask, spec)
    finally:
        api.lib.tqex_prepared_count_window_destroy(state)
        batch.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_actual_pool_accounting_and_budget_cleanup(api):
    n = 8193
    keys, values = [i % 131 for i in range(n)], [i % 379 for i in range(n)]
    batch = Batch(api, keys, values, [1] * n, [1] * n, 0)
    try:
        for budget in [64 << 20, (1 << 20) + n * 192]:
            state = C.c_void_p()
            try:
                spec = spec_for(n, 2, 2, 1, 0, 100)
                spec.max_workspace_bytes = budget
                api.op("create", C.byref(spec), 0, C.byref(state))
                api.op("prepare", state, batch.handle, 8)
                before = api.metrics(state).resident_payload_bytes
                pools = {tuple(s["segment_pool_id"]) for s in torch.cuda.memory_snapshot() if s["device"] == 0}
                api.op("capture", state)
                metrics = api.metrics(state)
                assert metrics.resident_payload_bytes <= budget
                mask = [int(i % 3 != 0) for i in range(n)]
                batch.select(mask)
                api.op("replay", state, batch.handle, 8)
                assert api.result(state) == oracle(batch, mask, spec)
                segments = [s for s in torch.cuda.memory_snapshot() if s["device"] == 0
                            and tuple(s["segment_pool_id"]) != (0, 0) and tuple(s["segment_pool_id"]) not in pools]
                if metrics.captured:
                    assert metrics.private_pool_bytes == sum(s["total_size"] for s in segments)
                    assert metrics.resident_payload_bytes >= before + metrics.private_pool_bytes
                else:
                    assert metrics.capture_fallback and metrics.private_pool_bytes == 0
                    assert sum(s["active_size"] for s in segments) == 0
            finally:
                api.lib.tqex_prepared_count_window_destroy(state)
    finally:
        batch.close()
