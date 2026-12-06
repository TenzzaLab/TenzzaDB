"""Independent raw/producer-backed AVG+COUNT HAVING replay contracts."""
import ctypes as C
import os
from pathlib import Path

import pytest
import torch
import duckdb

from test_workloads.clickbench.test_libtorch_prepared_count_window_c_api import Batch, Dictionary


class Spec(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ("key_slot", "key_scalar_type", "value_slot", "value_scalar_type",
        "value_kind", "descending", "nulls_first")] + [(n, C.c_int64) for n in
        ("max_input_rows", "min_activity_count", "max_candidates", "limit", "offset",
         "max_workspace_bytes", "max_transform_lut_cache_bytes")]


class Row(C.Structure):
    _fields_ = [(n, C.c_int64) for n in ("key_value", "activity_count", "value_count", "sum_value")] + [
        ("avg_value", C.c_double), ("key_validity", C.c_int32), ("avg_validity", C.c_int32)]


class Metrics(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("abi_version", C.c_uint32)] + [
        (n, C.c_int32) for n in ("prepared", "captured", "capture_fallback", "last_replay_used_graph")
    ] + [(n, C.c_int64) for n in ("row_count", "group_count", "candidate_capacity", "observed_min",
         "observed_max", "max_abs_value", "replay_count", "producer_lut_bytes", "prepare_workspace_bytes",
         "resident_payload_bytes", "private_pool_bytes")]


class TransformSpec(C.Structure):
    _fields_ = [("kind", C.c_int32), ("reserved", C.c_int32)] + [
        (n, C.c_int64) for n in ("start", "length", "max_output_payload_bytes", "max_temporary_payload_bytes")]


class Api:
    def __init__(self, lib):
        self.lib = lib
        tail = [C.c_char_p, C.c_size_t]
        functions = {
            "create": [C.POINTER(Spec), C.c_int32, C.POINTER(C.c_void_p)],
            "prepare": [C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint64],
            "capture": [C.c_void_p], "replay": [C.c_void_p, C.c_void_p, C.c_uint64],
            "export": [C.c_void_p, C.POINTER(Row), C.c_int64, C.POINTER(C.c_int64)],
            "get_value_domain": [C.c_void_p, C.POINTER(Dictionary)],
            "get_metrics": [C.c_void_p, C.POINTER(Metrics), C.c_size_t],
        }
        for name, args in functions.items():
            fn = getattr(lib, "tqex_prepared_avg_window_" + name)
            fn.argtypes, fn.restype = args + tail, C.c_int32
        functions = {
            "tqex_batch_create": [C.c_int64, C.c_int32, C.POINTER(C.c_void_p)],
            "tqex_batch_add_column": [C.c_void_p, C.c_void_p, C.c_int32, C.POINTER(C.c_uint8), C.POINTER(C.c_int32)],
            "tqex_batch_add_string_column": [C.c_void_p, C.POINTER(C.c_int64), C.POINTER(C.c_uint8), C.c_int64,
                                             C.POINTER(C.c_uint8), C.POINTER(C.c_int32), C.POINTER(C.c_int32)],
            "tqex_batch_reset_selection": [C.c_void_p],
            "tqex_batch_intersect_selection_bool_slot": [C.c_void_p, C.c_int32],
            "tqex_string_dictionary_state_create_bounded": [C.c_int64, C.c_int64, C.c_int64, C.c_int64, C.c_int32, C.POINTER(C.c_void_p)],
            "tqex_string_dictionary_state_update_batch": [C.c_void_p, C.c_void_p, C.c_int32, C.c_int32],
            "tqex_string_dictionary_state_finalize": [C.c_void_p, C.c_int64],
            "tqex_string_dictionary_state_attach_batch": [C.c_void_p, C.c_void_p, C.c_int32, C.c_int32, C.c_int64, C.POINTER(C.c_int64)],
            "tqex_string_transform_state_create": [C.POINTER(TransformSpec), C.c_int32, C.POINTER(C.c_void_p)],
            "tqex_string_transform_state_evaluate_dictionary_batch": [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int32,
                C.c_int64, C.POINTER(C.c_int32), C.POINTER(C.c_int32)],
        }
        for name, args in functions.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args + tail, C.c_int32
        for name in ("tqex_batch_destroy", "tqex_prepared_avg_window_destroy", "tqex_string_dictionary_state_destroy",
                     "tqex_string_transform_state_destroy"):
            getattr(lib, name).argtypes, getattr(lib, name).restype = [C.c_void_p], None
        lib.tqex_string_dictionary_state_current_live_payload_bytes.argtypes = [C.c_void_p]
        lib.tqex_string_dictionary_state_current_live_payload_bytes.restype = C.c_int64

    def call(self, name, *args, failure=None):
        error = C.create_string_buffer(512)
        status = getattr(self.lib, name)(*args, error, len(error))
        if failure is None:
            assert status == 0, error.value.decode()
        else:
            assert status != 0
            assert failure in error.value.decode()

    def op(self, name, *args, **kwargs):
        self.call("tqex_prepared_avg_window_" + name, *args, **kwargs)

    def metrics(self, state):
        result = Metrics()
        self.op("get_metrics", state, C.byref(result), C.sizeof(result))
        assert result.struct_size == 112 and result.abi_version == 2
        return result

    def result(self, state):
        rows, written = (Row * 10000)(), C.c_int64()
        self.op("export", state, rows, len(rows), C.byref(written))
        return [(r.key_value if r.key_validity else None, r.activity_count, r.value_count,
                 r.sum_value, r.avg_value if r.avg_validity else None) for r in rows[:written.value]]


@pytest.fixture(scope="module")
def api():
    path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", Path(__file__).resolve().parents[2] / "native/build/libtqex_libtorch.so"))
    if not path.is_file():
        pytest.skip("native library is not built")
    lib = C.CDLL(str(path))
    assert hasattr(lib, "tqex_prepared_avg_window_create"), "build must include prepared AVG window"
    return Api(lib)


def make_spec(n, kind=1, descending=1, nulls_first=0, offset=0):
    return Spec(0, 2, 1 if kind == 1 else 2, 2 if kind == 1 else 6, kind,
                descending, nulls_first, n, 2, 128, 10, offset, 128 << 20, 16 << 20 if kind == 2 else 0)


def oracle(batch, values, mask, spec):
    groups = {}
    for i, selected in enumerate(mask):
        if not selected:
            continue
        key = batch.keys[i] if batch.key_valid[i] else None
        entry = groups.setdefault(key, [0, 0, 0])
        entry[0] += 1
        if values[i] is not None:
            entry[1] += 1
            entry[2] += values[i]
    rows = [(key, activity, count, total, total / count if count else None)
            for key, (activity, count, total) in groups.items() if activity >= spec.min_activity_count]
    def rank(row):
        key, _, _, _, avg = row
        null_rank = (0 if spec.nulls_first else 1) if avg is None else (1 if spec.nulls_first else 0)
        return (null_rank, 0 if avg is None else (-avg if spec.descending else avg), key is None, key or 0)
    return sorted(rows, key=rank)[spec.offset:spec.offset + spec.limit]


def attach_dictionary(api, batch, texts, device, warm_lut=True):
    raw, offsets = bytearray(), [0]
    for text in texts:
        raw.extend((text or "").encode())
        offsets.append(len(raw))
    off, data = (C.c_int64 * len(offsets))(*offsets), (C.c_uint8 * len(raw))(*raw)
    valid = batch.u8([int(v is not None) for v in texts])
    batch.buffers.extend([off, data])
    slot = C.c_int32()
    api.call("tqex_batch_add_string_column", batch.handle, off, data, len(raw), valid, None, C.byref(slot))
    assert slot.value == 2
    rowids = batch.add(list(range(batch.n)), 2)
    dictionary = C.c_void_p()
    api.call("tqex_string_dictionary_state_create_bounded", batch.n, batch.n, max(1, len(raw) + batch.n),
             128 << 20, device, C.byref(dictionary))
    try:
        api.call("tqex_string_dictionary_state_update_batch", dictionary, batch.handle, rowids, slot.value)
        api.call("tqex_string_dictionary_state_finalize", dictionary, batch.n)
        attached = C.c_int64()
        api.call("tqex_string_dictionary_state_attach_batch", dictionary, batch.handle, rowids, slot.value,
                 128 << 20, C.byref(attached))
        if warm_lut:
            transform = C.c_void_p()
            transform_spec = TransformSpec()
            transform_spec.kind = 1
            try:
                api.call("tqex_string_transform_state_create", C.byref(transform_spec), device, C.byref(transform))
                output_slot, used_lut = C.c_int32(), C.c_int32()
                api.call("tqex_string_transform_state_evaluate_dictionary_batch", transform, dictionary, batch.handle,
                         slot.value, 16 << 20, C.byref(output_slot), C.byref(used_lut))
                assert used_lut.value == 1
            finally:
                api.lib.tqex_string_transform_state_destroy(transform)
        return dictionary
    except Exception:
        api.lib.tqex_string_dictionary_state_destroy(dictionary)
        raise


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("kind", [1, 2])
@pytest.mark.parametrize("descending,nulls_first,offset", [(1, 0, 0), (0, 1, 1)])
def test_having_complete_candidates_null_average_and_changed_selection(api, device, kind, descending, nulls_first, offset):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    keys = [2, 2, 2, 1, 1, 0, 0, 0, 3, 3, 0, 0]
    values = [-1, 3, 5, 10, -10, 4, 4, None, None, None, 3, 5]
    batch = Batch(api, keys, [v or 0 for v in values], [1] * 10 + [0, 0], [int(v is not None) for v in values], device)
    dictionary, state = C.c_void_p(), C.c_void_p()
    try:
        if kind == 2:
            texts = ["", "雪", "é", "x💡", "中文abc", "four", "e\u0301", None, None, None, "xyz", "a💡b💡c"]
            values = [len(t) if t is not None else None for t in texts]
            dictionary = attach_dictionary(api, batch, texts, device)
        spec = make_spec(batch.n, kind, descending, nulls_first, offset)
        api.op("create", C.byref(spec), device, C.byref(state))
        sentinel = C.create_string_buffer(b"\xa5" * 128)
        api.op("get_metrics", state, C.cast(sentinel, C.POINTER(Metrics)), 111, failure="metadata capacity")
        assert sentinel.raw == b"\xa5" * 128 + b"\x00"
        batch.select([0] * batch.n)
        api.op("prepare", state, batch.handle, dictionary, 55)
        metrics = api.metrics(state)
        assert metrics.candidate_capacity == min(metrics.group_count, batch.n // spec.min_activity_count)
        assert metrics.max_abs_value * batch.n <= 1 << 53
        assert metrics.prepare_workspace_bytes <= spec.max_workspace_bytes
        domain = Dictionary()
        api.op("get_value_domain", state, C.byref(domain))
        if kind == 2:
            assert domain.id and metrics.producer_lut_bytes > 0
            # The feature and actual producer LUT remain owned after dictionary
            # destruction; replay must not dereference its old opaque handle.
            api.lib.tqex_string_dictionary_state_destroy(dictionary)
            dictionary = C.c_void_p()
        else:
            assert domain.id == 0 and metrics.producer_lut_bytes == 0
        masks = [[1] * batch.n, [int(i % 2 == 0) for i in range(batch.n)], [0] * batch.n,
                 [int(i < 4) for i in range(batch.n)]]
        for capture in [False, True]:
            if capture:
                api.op("capture", state)
                assert bool(api.metrics(state).captured) == (device == 0)
            for mask in masks:
                batch.select(mask)
                api.op("replay", state, batch.handle, 55)
                assert api.result(state) == oracle(batch, values, mask, spec)
        previous = api.result(state)
        api.op("replay", state, batch.handle, 56, failure="snapshot mismatch")
        assert api.result(state) == previous
    finally:
        api.lib.tqex_prepared_avg_window_destroy(state)
        api.lib.tqex_string_dictionary_state_destroy(dictionary)
        batch.close()


@pytest.mark.parametrize("case", ["unsafe", "int64_min", "candidate", "budget", "zero_min"])
def test_rejects_unsafe_actual_values_incomplete_candidates_and_invalid_budget(api, case):
    values = [1, 2, 3] if case not in ("unsafe", "int64_min") else [1 << 53, 0, 0]
    if case == "int64_min":
        values[0] = -(1 << 63)
    batch = Batch(api, [0, 1, 2], values, [1] * 3, [1] * 3, -1)
    state = C.c_void_p()
    try:
        spec = make_spec(3)
        if case == "candidate":
            spec.min_activity_count, spec.max_candidates = 1, 2
        if case == "budget":
            spec.max_workspace_bytes = 1
        if case == "zero_min":
            spec.min_activity_count = 0
            api.op("create", C.byref(spec), -1, C.byref(state), failure="specification")
            return
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, None, 1,
               failure="2^53" if case in ("unsafe", "int64_min") else "candidate bound" if case == "candidate" else "budget")
    finally:
        api.lib.tqex_prepared_avg_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("n,min_count", [(0, 1), (3, 4)])
def test_empty_input_and_impossible_having(api, n, min_count):
    batch = Batch(api, [1] * n, [0] * n, [0] * n, [0] * n, -1)
    state = C.c_void_p()
    try:
        spec = make_spec(n)
        spec.min_activity_count = min_count
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, None, 7)
        assert api.metrics(state).candidate_capacity == 0
        api.op("replay", state, batch.handle, 7)
        assert api.result(state) == []
    finally:
        api.lib.tqex_prepared_avg_window_destroy(state)
        batch.close()


@pytest.mark.parametrize("value", [-(1 << 53), 1 << 53])
def test_exact_signed_boundary_and_storage_identity(api, value):
    batch = Batch(api, [1], [value], [1], [1], -1)
    other = Batch(api, [1], [value], [1], [1], -1)
    state = C.c_void_p()
    try:
        spec = make_spec(1)
        spec.min_activity_count = 1
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, None, 9)
        api.op("replay", state, batch.handle, 9)
        expected = [(1, 1, 1, value, float(value))]
        assert api.result(state) == expected
        assert api.metrics(state).max_abs_value == 1 << 53
        api.op("replay", state, other.handle, 9, failure="storage identity")
        assert api.result(state) == expected
    finally:
        api.lib.tqex_prepared_avg_window_destroy(state)
        batch.close()
        other.close()


@pytest.mark.parametrize("case", ["domain", "lut_budget", "producer_workspace"])
def test_length_producer_rejects_wrong_dictionary_and_preflights_budget(api, case):
    batch = Batch(api, [1, 1, 2], [0] * 3, [1] * 3, [1] * 3, -1)
    other = Batch(api, [1, 1, 2], [0] * 3, [1] * 3, [1] * 3, -1)
    dictionary = attach_dictionary(api, batch, ["雪", "two", "é"], -1)
    wrong = attach_dictionary(api, other, ["雪", "two", "é"], -1)
    state = C.c_void_p()
    try:
        spec = make_spec(3, kind=2)
        if case == "lut_budget":
            spec.max_transform_lut_cache_bytes = 0
        if case == "producer_workspace":
            spec.max_workspace_bytes = (1 << 20) + 3 * 256 + 100
            spec.max_transform_lut_cache_bytes = 1024
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, wrong if case == "domain" else dictionary, 3,
               failure={"domain": "source/domain mismatch", "lut_budget": "LUT budget",
                        "producer_workspace": "producer workspace budget"}[case])
        assert not api.metrics(state).prepared
    finally:
        api.lib.tqex_prepared_avg_window_destroy(state)
        api.lib.tqex_string_dictionary_state_destroy(dictionary)
        api.lib.tqex_string_dictionary_state_destroy(wrong)
        batch.close()
        other.close()


def test_length_lut_miss_rejects_without_growing_dictionary(api):
    batch = Batch(api, [1, 1, 2], [0] * 3, [1] * 3, [1] * 3, -1)
    dictionary = attach_dictionary(api, batch, ["雪", "two", "é"], -1, warm_lut=False)
    state = C.c_void_p()
    try:
        before = api.lib.tqex_string_dictionary_state_current_live_payload_bytes(dictionary)
        spec = make_spec(3, kind=2)
        api.op("create", C.byref(spec), -1, C.byref(state))
        api.op("prepare", state, batch.handle, dictionary, 3, failure="prewarmed UTF8 length LUT")
        assert api.lib.tqex_string_dictionary_state_current_live_payload_bytes(dictionary) == before
        assert not api.metrics(state).prepared
    finally:
        api.lib.tqex_prepared_avg_window_destroy(state)
        api.lib.tqex_string_dictionary_state_destroy(dictionary)
        batch.close()


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("scalar_type", [1, 2])
def test_avg_rounding_and_limit_boundary_match_duckdb_input_type(api, device, scalar_type):
    if device == 0 and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    count = 8191
    # INT64 group sums are near 2^52 (combined near 2^53). Their rounded
    # long-double quotients tie, while direct double division orders key 1
    # first. Collecting all candidates is essential before applying LIMIT 1.
    base, remainders = (2147483646, [8183, 8182]) if scalar_type == 1 else (549822930944, [4095, 4096])
    values = []
    for remainder in remainders:
        values.extend([base + 1] * remainder + [base] * (count - remainder))
    batch = Batch(api, [0] * count + [1] * count, values, [1] * (2 * count), [1] * (2 * count),
                  device, value_type=scalar_type)
    state = C.c_void_p()
    connection = duckdb.connect(config={"threads": 1})
    try:
        sql_type = "INTEGER" if scalar_type == 1 else "BIGINT"
        parts = [f"SELECT {key} AS k, CAST(CASE WHEN i < {r} THEN {base + 1} ELSE {base} END AS {sql_type}) AS v "
                 f"FROM range({count}) t(i)" for key, r in enumerate(remainders)]
        expected = connection.execute("SELECT k,COUNT(*),COUNT(v),SUM(v),AVG(v) FROM (" +
            " UNION ALL ".join(parts) + ") t GROUP BY k ORDER BY AVG(v) DESC,k LIMIT 1").fetchall()
        spec = make_spec(2 * count)
        spec.value_scalar_type, spec.min_activity_count, spec.limit = scalar_type, count, 1
        api.op("create", C.byref(spec), device, C.byref(state))
        api.op("prepare", state, batch.handle, None, 81)
        assert api.metrics(state).candidate_capacity == 2
        for capture in [False, True]:
            if capture:
                api.op("capture", state)
            api.op("replay", state, batch.handle, 81)
            assert api.result(state) == expected
    finally:
        connection.close()
        api.lib.tqex_prepared_avg_window_destroy(state)
        batch.close()


def test_execution_failure_invalidates_output_after_identity_checks():
    # Placement contract, not an injected OOM. Dynamic identity rejection
    # elsewhere verifies that failures before this boundary preserve old rows.
    source = (Path(__file__).resolve().parents[2] / "native/src/tqex_prepared_avg_window_c_api.cpp").read_text()
    replay = source.split('extern "C" int32_t tqex_prepared_avg_window_replay', 1)[1].split(
        'extern "C" int32_t tqex_prepared_avg_window_export', 1)[0]
    validation, execution = replay.split("s->ready = false;", 1)
    for marker in ("snapshot == s->snapshot", "Batch(*s, batch)", "dictionary domain mismatch", "source storage identity mismatch"):
        assert marker in validation
    assert "s->selection.copy_" not in validation
    assert execution.index("s->metrics.last_replay_used_graph = 0;") < execution.index("s->selection.copy_")
    assert execution.index("s->ready = true;") > execution.index("ReplayBody(*s)")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_actual_graph_pool_charge(api):
    n = 4096
    batch = Batch(api, [i % 16 for i in range(n)], [i % 31 - 15 for i in range(n)], [1] * n, [1] * n, 0)
    state = C.c_void_p()
    try:
        spec = make_spec(n)
        spec.min_activity_count = 256
        api.op("create", C.byref(spec), 0, C.byref(state))
        api.op("prepare", state, batch.handle, None, 6)
        before = api.metrics(state).resident_payload_bytes
        pools = {tuple(s["segment_pool_id"]) for s in torch.cuda.memory_snapshot() if s["device"] == 0}
        api.op("capture", state)
        metrics = api.metrics(state)
        assert metrics.captured
        segments = [s for s in torch.cuda.memory_snapshot() if s["device"] == 0 and
                    tuple(s["segment_pool_id"]) != (0, 0) and tuple(s["segment_pool_id"]) not in pools]
        assert metrics.private_pool_bytes == sum(s["total_size"] for s in segments)
        assert metrics.resident_payload_bytes >= before + metrics.private_pool_bytes
        for mask in [[1] * n, [int(i % 2 == 0) for i in range(n)]]:
            batch.select(mask)
            api.op("replay", state, batch.handle, 6)
            assert api.result(state) == oracle(batch, batch.values, mask, spec)
    finally:
        api.lib.tqex_prepared_avg_window_destroy(state)
        batch.close()
