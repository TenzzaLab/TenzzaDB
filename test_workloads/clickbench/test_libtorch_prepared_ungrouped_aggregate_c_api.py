"""Bounded ungrouped MIN/MAX/COUNT preparation, identity and replay contracts."""
import ctypes as C
import os
import struct
from pathlib import Path

import pytest
import torch

from test_workloads.clickbench.test_libtorch_prepared_count_window_c_api import Api as BatchApi, Batch

PREFIX = "tqex_prepared_ungrouped_aggregate_"


class Spec(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ("kind", "scalar_type", "input_slot", "reserved")]


class Result(C.Structure):
    _fields_ = [
        ("status", C.c_int32), ("is_null", C.c_int32), ("value_kind", C.c_int32),
        ("int64_value", C.c_int64), ("double_value", C.c_double),
        ("int128_lower", C.c_uint64), ("int128_upper", C.c_int64), ("error", C.c_char * 256),
    ]


class SpecV2(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ("kind", "scalar_type", "input_slot", "logical_input_type",
                                        "avg_finalize", "reserved")]


class SumMetrics(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("abi_version", C.c_uint32)] + [
        (n, C.c_int64) for n in ("sum_source_count", "int32_fast_source_count", "int64_fast_source_count",
                                 "wide_source_count", "avg_spec_count", "sum_workspace_bytes",
                                 "packed_export_bytes")]


class Metrics(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("abi_version", C.c_uint32)] + [
        (n, C.c_int32) for n in ("prepared", "capture_attempted", "captured", "capture_fallback",
                                 "last_replay_used_graph", "selection_mode")] + [
        (n, C.c_int64) for n in ("row_count", "source_count", "aggregate_count", "all_valid_source_count",
                                 "aminmax_source_count", "replay_count", "prepare_estimated_bytes",
                                 "base_retained_bytes", "private_pool_bytes", "retained_bytes")]


class Api(BatchApi):
    def __init__(self, lib):
        super().__init__(lib)
        functions = {
            "create": [C.POINTER(Spec), C.c_int64, C.c_int32, C.c_int64, C.c_int64,
                       C.c_int32, C.POINTER(C.c_void_p)],
            "create_v2": [C.POINTER(SpecV2), C.c_int64, C.c_int32, C.c_int64, C.c_int64,
                          C.c_int32, C.POINTER(C.c_void_p)],
            "prepare": [C.c_void_p, C.c_void_p, C.c_uint64],
            "capture": [C.c_void_p],
            "replay": [C.c_void_p, C.c_void_p, C.c_uint64],
            "export": [C.c_void_p, C.POINTER(Result), C.c_int64],
            "get_metrics": [C.c_void_p, C.POINTER(Metrics), C.c_size_t],
            "get_sum_metrics": [C.c_void_p, C.POINTER(SumMetrics), C.c_size_t],
        }
        for name, args in functions.items():
            fn = getattr(lib, PREFIX + name)
            fn.argtypes, fn.restype = args + [C.c_char_p, C.c_size_t], C.c_int32
        lib.tqex_prepared_ungrouped_aggregate_destroy.argtypes = [C.c_void_p]
        lib.tqex_prepared_ungrouped_aggregate_destroy.restype = None
        lib.tqex_prepared_ungrouped_aggregate_c_api_version.argtypes = []
        lib.tqex_prepared_ungrouped_aggregate_c_api_version.restype = C.c_uint32
        lib.tqex_prepared_ungrouped_aggregate_v2_c_api_version.argtypes = []
        lib.tqex_prepared_ungrouped_aggregate_v2_c_api_version.restype = C.c_uint32

    def op(self, name, *args, failure=None, status=None):
        error = C.create_string_buffer(512)
        result = getattr(self.lib, PREFIX + name)(*args, error, len(error))
        if failure is None:
            assert result == 0, error.value.decode()
        else:
            assert result == (1 if status is None else status), error.value.decode()
            assert failure in error.value.decode()
        return error.value.decode()

    def create(self, specs, device, n, mode=0, budget=64 << 20):
        handle = C.c_void_p()
        self.op("create", (Spec * len(specs))(*specs), len(specs), device, n, budget, mode, C.byref(handle))
        return handle

    def metrics(self, state):
        out = Metrics()
        self.op("get_metrics", state, C.byref(out), C.sizeof(out))
        assert out.struct_size == 112 and out.abi_version == 1
        assert out.retained_bytes == out.base_retained_bytes + out.private_pool_bytes
        return out

    def create_v2(self, specs, device, n, mode=0, budget=64 << 20):
        handle = C.c_void_p()
        self.op("create_v2", (SpecV2 * len(specs))(*specs), len(specs), device, n, budget, mode,
                C.byref(handle))
        return handle

    def sum_metrics(self, state):
        out = SumMetrics()
        self.op("get_sum_metrics", state, C.byref(out), C.sizeof(out))
        assert out.struct_size == 64 and out.abi_version == 2
        assert out.sum_source_count == out.int32_fast_source_count + out.int64_fast_source_count + out.wide_source_count
        assert out.packed_export_bytes <= 384
        return out

    def result_v2(self, state, specs):
        rows = (Result * len(specs))()
        self.op("export", state, rows, len(specs))
        decoded = []
        for spec, row in zip(specs, rows):
            assert row.status == 0 and not row.error and row.is_null in (0, 1)
            assert row.value_kind == (3 if spec.kind == 3 else 2 if spec.kind == 6 else 1)
            if row.is_null:
                assert row.int64_value == row.double_value == row.int128_lower == row.int128_upper == 0
                decoded.append(None)
            elif spec.kind == 3:
                assert row.int64_value == row.double_value == 0
                decoded.append(row.int128_upper * (1 << 64) + row.int128_lower)
            elif spec.kind == 6:
                assert row.int64_value == row.int128_lower == row.int128_upper == 0
                decoded.append(row.double_value)
            else:
                assert row.double_value == row.int128_lower == row.int128_upper == 0
                decoded.append(row.int64_value)
        return decoded

    def result(self, state, count):
        rows = (Result * count)()
        self.op("export", state, rows, count)
        for row in rows:
            assert row.status == 0 and row.value_kind == 1 and row.is_null in (0, 1)
            assert not row.error and row.double_value == 0
            assert row.int128_lower == 0 and row.int128_upper == 0
            if row.is_null:
                assert row.int64_value == 0
        return [None if row.is_null else row.int64_value for row in rows]

    def destroy(self, state):
        self.lib.tqex_prepared_ungrouped_aggregate_destroy(state)


@pytest.fixture(scope="module")
def api():
    path = Path(os.environ.get("TQEX_LIBTORCH_LIBRARY", Path(__file__).resolve().parents[2] /
                               "native/build/libtqex_libtorch.so"))
    if not path.is_file():
        pytest.skip("native library is not built")
    lib = C.CDLL(str(path))
    assert hasattr(lib, PREFIX + "create"), "build must include prepared ungrouped aggregate"
    return Api(lib)


@pytest.fixture(params=[-1, 0])
def device(request):
    if request.param >= 0 and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def specs_for(kind):
    return [Spec(4, kind, 0, 0), Spec(5, kind, 0, 0), Spec(2, kind, 0, 0),
            Spec(1, 0, -1, 0), Spec(4, kind, 0, 0)]


def expected(values, validity, selected):
    active = [v for v, valid, pick in zip(values, validity, selected) if valid and pick]
    return [min(active) if active else None, max(active) if active else None,
            len(active), sum(selected), min(active) if active else None]


@pytest.mark.parametrize("kind", [1, 2])
@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize("mode", [0, 1])
def test_fresh_reductions_and_extreme_null_payloads(api, device, kind, nullable, mode):
    lo, hi = -(1 << (31 if kind == 1 else 63)), (1 << (31 if kind == 1 else 63)) - 1
    values = [hi, lo, 9, -4, lo, hi, 0]
    valid = [1, 1, 1, 1, 0, 0, 1] if nullable else [1] * len(values)
    batch = Batch(api, values, values, valid, valid, device, kind, kind)
    specs = specs_for(kind)
    state = api.create(specs, device, len(values), mode)
    try:
        api.op("prepare", state, batch.handle, 61)
        before = api.metrics(state)
        assert before.source_count == 1 and before.aggregate_count == 5
        assert before.all_valid_source_count == int(not nullable)
        assert before.aminmax_source_count == int(mode == 1 and not nullable)
        api.op("capture", state)
        captured = api.metrics(state)
        assert captured.capture_attempted == 1
        assert captured.captured == int(device >= 0)
        assert captured.capture_fallback == int(device < 0)
        masks = [[1] * 7] * 3 if mode else [[1] * 7, [0, 0, 1, 1, 0, 0, 0],
                                          [0] * 7, [0, 0, 0, 0, 1, 1, 0], [1] * 7]
        for iteration, mask in enumerate(masks):
            if not mode:
                batch.select(mask)
            api.op("replay", state, batch.handle, 61)
            assert api.result(state, len(specs)) == expected(values, valid, mask)
            metrics = api.metrics(state)
            assert metrics.replay_count == iteration + 1
            assert metrics.last_replay_used_graph == captured.captured
            assert metrics.retained_bytes <= 64 << 20
        # Same data, a different host snapshot authority, must not expose old output.
        api.op("replay", state, batch.handle, 62, failure="snapshot", status=1)
        api.op("export", state, (Result * 5)(), 5, failure="export")
        assert api.metrics(state).last_replay_used_graph == 0
    finally:
        api.destroy(state)
        batch.close()


@pytest.mark.parametrize("kind", [1, 2])
@pytest.mark.parametrize("nullable", [False, True])
def test_count_distinct_freezes_pristine_reduction(api, device, kind, nullable):
    """COUNT(DISTINCT) is a prepare-time reduction over immutable input."""
    lo, hi = -(1 << (31 if kind == 1 else 63)), (1 << (31 if kind == 1 else 63)) - 1
    values = [hi, lo, 9, -4, lo, hi, 0, 9]
    valid = [1, 1, 1, 1, 0, 0, 1, 1] if nullable else [1] * len(values)
    batch = Batch(api, values, values, valid, valid, device, kind, kind)
    specs = [Spec(7, kind, 0, 0), Spec(1, 0, -1, 0), Spec(7, kind, 1, 0)]
    active = {value for value, ok in zip(values, valid) if ok}
    wanted = [len(active), len(values), len(active)]
    # A frozen reduce is only exact while the source is guaranteed immutable.
    handle, error = C.c_void_p(), C.create_string_buffer(512)
    result = api.lib.tqex_prepared_ungrouped_aggregate_create(
        (Spec * len(specs))(*specs), len(specs), device, len(values), 64 << 20, 0,
        C.byref(handle), error, len(error))
    assert result == 1 and "pristine" in error.value.decode(), error.value.decode()
    state = api.create(specs, device, len(values), mode=1)
    try:
        api.op("prepare", state, batch.handle, 17)
        api.op("capture", state)
        captured = api.metrics(state)
        assert captured.captured == int(device >= 0)
        # The distinct factor is data dependent, so the recorded replay body can
        # only copy the frozen scalar; every replay returns the same count.
        for iteration in range(3):
            api.op("replay", state, batch.handle, 17)
            assert api.result(state, len(specs)) == wanted
            assert api.metrics(state).replay_count == iteration + 1
            assert api.metrics(state).last_replay_used_graph == captured.captured
        # A mutable selection is not an immutable source, so the frozen count
        # can no longer be proven: replay must decline instead of publishing it.
        batch.select([0, 0, 1, 1, 1, 1, 1, 1])
        api.op("replay", state, batch.handle, 17, failure="NOT_PRISTINE", status=2)
        assert api.metrics(state).replay_count == 3
        assert api.metrics(state).last_replay_used_graph == 0
        api.op("replay", state, batch.handle, 18, failure="snapshot", status=1)
    finally:
        api.destroy(state)
        batch.close()


@pytest.fixture
def duckdb_oracle():
    import duckdb
    connection = duckdb.connect(config={"threads": "2"})
    try:
        yield connection
    finally:
        connection.close()


def additive_specs(bits, slot=0):
    physical = 2 if bits == 64 else 1
    convention = 1 if bits == 16 else 2
    return [SpecV2(3, physical, slot, bits, 0, 0),
            SpecV2(6, physical, slot, bits, convention, 0),
            SpecV2(2, physical, slot, bits, 0, 0),
            SpecV2(1, 0, -1, 0, 0, 0),
            SpecV2(4, physical, slot, bits, 0, 0),
            SpecV2(5, physical, slot, bits, 0, 0),
            SpecV2(3, physical, slot, bits, 0, 0)]


def assert_exact_average(actual, wanted):
    if wanted is None:
        assert actual is None
    else:
        assert struct.pack("=d", actual) == struct.pack("=d", wanted), (actual, wanted)


@pytest.mark.parametrize("bits,values,valid,wide", [
    (16, [-32768, 32767, 9, -4, 0], [1, 1, 1, 1, 1], False),
    (32, [2147483647, -2147483648, 9, -4, 0], [1, 1, 1, 1, 1], False),
    (32, [2147483647, 2147483646, 2147483644], [1, 1, 1], False),
    (64, [(1 << 63) - 1, -(1 << 63), 9, -4, 0], [1, 1, 1, 1, 1], True),
    (64, [(1 << 63) - 1] * 5, [1] * 5, True),
    (64, [-(1 << 63)] * 5, [1] * 5, True),
    (64, [-(1 << 63), -(1 << 63), -5, 3], [1] * 4, True),
    (64, [(1 << 63) - 1, -(1 << 63), 4, 7], [0, 0, 1, 1], False),
    (64, [-(1 << 53) - 1, (1 << 53), -3, 1], [1] * 4, False),
    (64, [-7, 2, 4], [1, 1, 1], False),
    (16, [2147483647, -2147483648, -32768, 32767], [0, 0, 1, 1], False),
])
@pytest.mark.parametrize("mode", [0, 1])
def test_v2_typed_sum_avg_matches_duckdb(api, device, duckdb_oracle, bits, values, valid, wide, mode):
    physical = 2 if bits == 64 else 1
    batch = Batch(api, values, values, valid, valid, device, physical, physical)
    specs = additive_specs(bits)
    state = api.create_v2(specs, device, len(values), mode)
    sql_type = {16: "SMALLINT", 32: "INTEGER", 64: "BIGINT"}[bits]
    duckdb_oracle.execute(f"CREATE TABLE oracle_data (id INTEGER, v {sql_type})")
    duckdb_oracle.executemany("INSERT INTO oracle_data VALUES (?, ?)",
                             [(i, v if ok else None) for i, (v, ok) in enumerate(zip(values, valid))])
    try:
        api.op("prepare", state, batch.handle, 831)
        api.op("capture", state)
        metrics = api.sum_metrics(state)
        assert metrics.sum_source_count == 1 and metrics.avg_spec_count == 1
        assert metrics.wide_source_count == int(wide)
        assert metrics.int32_fast_source_count == int(bits != 64)
        assert metrics.int64_fast_source_count == int(bits == 64 and not wide)
        assert metrics.packed_export_bytes == 24 * len(specs)
        assert metrics.sum_workspace_bytes <= api.metrics(state).base_retained_bytes
        assert api.metrics(state).captured == int(device >= 0)
        masks = [[1] * len(values)] * 2 if mode else [
            [1] * len(values), [i % 2 for i in range(len(values))], [0] * len(values),
            [1] * len(values)]
        for mask in masks:
            if not mode:
                batch.select(mask)
            api.op("replay", state, batch.handle, 831)
            actual = api.result_v2(state, specs)
            selected_ids = ",".join(str(i) for i, pick in enumerate(mask) if pick)
            condition = f"id IN ({selected_ids})" if selected_ids else "FALSE"
            wanted = duckdb_oracle.execute(
                f"SELECT SUM(v), AVG(v), COUNT(v), COUNT(*), MIN(v), MAX(v), SUM(v) "
                f"FROM oracle_data WHERE {condition}").fetchone()
            assert actual[:1] + actual[2:] == list(wanted[:1] + wanted[2:])
            assert_exact_average(actual[1], wanted[1])
            assert api.metrics(state).last_replay_used_graph == int(device >= 0)
        api.op("replay", state, batch.handle, 832, failure="snapshot")
        api.op("export", state, (Result * len(specs))(), len(specs), failure="export")
    finally:
        api.destroy(state)
        batch.close()


@pytest.mark.parametrize("bits", [16, 32, 64])
@pytest.mark.parametrize("empty", [False, True])
def test_v2_empty_and_null_additive_outputs(api, device, bits, empty):
    values, valid = ([], []) if empty else ([7, 8], [0, 0])
    physical = 2 if bits == 64 else 1
    batch = Batch(api, values, values, valid, valid, device, physical, physical)
    specs = additive_specs(bits)
    state = api.create_v2(specs, device, len(values), mode=1)
    try:
        api.op("prepare", state, batch.handle, 8)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 8)
        assert api.result_v2(state, specs) == [None, None, 0, len(values), None, None, None]
    finally:
        api.destroy(state)
        batch.close()


@pytest.mark.parametrize("delta,wide", [(0, False), (1, True)])
def test_v2_int64_proven_fast_boundary(api, device, delta, wide):
    value = ((1 << 63) - 1) // 3 + delta
    batch = Batch(api, [value, 0, 0], [0, 0, 0], [1] * 3, [1] * 3, device)
    specs = additive_specs(64)
    state = api.create_v2(specs, device, 3, mode=1)
    try:
        api.op("prepare", state, batch.handle, 2)
        api.op("capture", state)
        assert api.sum_metrics(state).wide_source_count == int(wide)
        api.op("replay", state, batch.handle, 2)
        actual = api.result_v2(state, specs)
        assert actual[0] == value and actual[2] == 3
    finally:
        api.destroy(state)
        batch.close()


def test_v2_mixed_source_replay_and_actual_bound_tiny_avg(api, device, duckdb_oracle):
    # TINYINT's AVG is bound through SMALLINT; that bound argument type is
    # explicit here, while SUM retains the raw signed8 logical declaration.
    batch = Batch(api, [-128, 127, 6], [-(1 << 63), (1 << 63) - 1, 8],
                  [1, 1, 0], [1, 0, 1], device, 1, 2)
    specs = [SpecV2(3, 1, 0, 8, 0, 0), SpecV2(6, 1, 0, 16, 1, 0),
             SpecV2(3, 2, 1, 64, 0, 0), SpecV2(6, 2, 1, 64, 2, 0),
             SpecV2(1, 0, -1, 0, 0, 0)]
    state = api.create_v2(specs, device, 3)
    try:
        api.op("prepare", state, batch.handle, 12)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 12)
        result = api.result_v2(state, specs)
        oracle = duckdb_oracle.execute(
            "SELECT SUM(a), AVG(a), SUM(b), AVG(b), COUNT(*) FROM "
            "(VALUES ('-128'::TINYINT, '-9223372036854775808'::BIGINT), "
            "(127::TINYINT, NULL::BIGINT), (NULL::TINYINT, 8::BIGINT)) t(a,b)").fetchone()
        assert result[0] == oracle[0] and result[2] == oracle[2] and result[4] == oracle[4]
        assert_exact_average(result[1], oracle[1])
        assert_exact_average(result[3], oracle[3])
        assert api.sum_metrics(state).sum_source_count == 2
        batch.select([0, 1, 0])
        api.op("replay", state, batch.handle, 12)
        assert api.result_v2(state, specs) == [127, 127.0, None, None, 1]
    finally:
        api.destroy(state)
        batch.close()


@pytest.mark.parametrize("spec", [
    SpecV2(6, 1, 0, 8, 1, 0),   # Unbound AVG(TINYINT) is not guessed.
    SpecV2(6, 1, 0, 16, 2, 0),  # SMALLINT cannot use HUGEINT division.
    SpecV2(6, 1, 0, 32, 1, 0),  # INTEGER cannot use double division.
    SpecV2(6, 2, 0, 64, 1, 0), SpecV2(6, 2, 0, 64, 0, 0),
    SpecV2(3, 1, 0, 32, 2, 0), SpecV2(3, 2, 0, 32, 0, 0),
    SpecV2(3, 1, 0, 64, 0, 0), SpecV2(3, 3, 0, 32, 0, 0),
    SpecV2(3, 1, 0, 0, 0, 0), SpecV2(3, 1, 0, 32, 0, 1),
    SpecV2(7, 1, 0, 32, 0, 0), SpecV2(1, 0, -1, 32, 0, 0),
])
def test_v2_invalid_type_or_convention_is_rejected(api, spec):
    state, error = C.c_void_p(123), C.create_string_buffer(512)
    status = api.lib.tqex_prepared_ungrouped_aggregate_create_v2(
        C.byref(spec), 1, -1, 2, 64 << 20, 0, C.byref(state), error, len(error))
    assert status == 1 and not state.value and error.value


@pytest.mark.parametrize("bits,value", [(8, 128), (8, -129), (16, 32768), (16, -32769)])
def test_v2_logical_bounds_are_measured_on_valid_values(api, device, bits, value):
    batch = Batch(api, [value], [0], [1], [1], device, 1, 1)
    specs = [SpecV2(3, 1, 0, bits, 0, 0)]
    state = api.create_v2(specs, device, 1)
    try:
        api.op("prepare", state, batch.handle, 1, failure="logical input range")
        assert api.metrics(state).retained_bytes == 0
        assert api.sum_metrics(state).sum_workspace_bytes == 0
    finally:
        api.destroy(state)
        batch.close()


def test_v2_sum_metadata_capacity_and_v1_compatibility(api):
    assert C.sizeof(SpecV2) == 24 and C.sizeof(SumMetrics) == 64
    assert api.lib.tqex_prepared_ungrouped_aggregate_c_api_version() == 1
    assert api.lib.tqex_prepared_ungrouped_aggregate_v2_c_api_version() == 2
    batch = Batch(api, [4], [2], [1], [1], -1)
    old = api.create(specs_for(2), -1, 1)
    new = api.create_v2(additive_specs(64), -1, 1)
    try:
        for handle in (old, new):
            api.op("prepare", handle, batch.handle, 5)
            api.op("replay", handle, batch.handle, 5)
        assert api.result(old, 5) == [4, 4, 1, 1, 4]
        assert api.result_v2(new, additive_specs(64)) == [4, 4.0, 1, 1, 4, 4, 4]
        raw = (C.c_uint8 * 72)(*([0xAB] * 72))
        api.op("get_sum_metrics", new, C.cast(raw, C.POINTER(SumMetrics)), 63, failure="capacity")
        assert bytes(raw) == bytes([0xAB] * 72)
        api.op("get_sum_metrics", old, C.cast(raw, C.POINTER(SumMetrics)), 72, failure="state")
        assert bytes(raw) == bytes([0xAB] * 72)
        api.op("get_sum_metrics", new, C.cast(raw, C.POINTER(SumMetrics)), 72)
        assert bytes(raw)[64:] == bytes([0xAB] * 8)
    finally:
        api.destroy(old)
        api.destroy(new)
        batch.close()


def test_v2_wide_reconstruction_has_no_negative_signed_shift():
    source = (Path(__file__).resolve().parents[2] / "native/src/" /
              "tqex_prepared_ungrouped_aggregate_c_api.cpp").read_text()
    assert "static_cast<__int128>(high) * (static_cast<__int128>(1) << 32) + low" in source
    assert "if (upper == -1)" in source
    assert "static_assert(sizeof(tqex_prepared_ungrouped_aggregate_spec_v2) == 24" in source
    assert "static_assert(sizeof(tqex_prepared_ungrouped_aggregate_sum_metrics) == 64" in source


def test_v2_pristine_miss_and_failed_budget_never_export_old_sum(api, device):
    batch = Batch(api, [-(1 << 63), 7], [0, 0], [1, 1], [1, 1], device)
    specs = additive_specs(64)
    state = api.create_v2(specs, device, 2, mode=1)
    denied = api.create_v2(specs, device, 2, budget=1)
    try:
        api.op("prepare", denied, batch.handle, 6, failure="budget")
        assert api.metrics(denied).retained_bytes == 0
        assert api.sum_metrics(denied).sum_source_count == 0
        assert api.sum_metrics(denied).sum_workspace_bytes == 0
        api.op("export", denied, (Result * len(specs))(), len(specs), failure="export")
        api.op("prepare", state, batch.handle, 6)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 6)
        assert api.result_v2(state, specs)[0] == -(1 << 63) + 7
        batch.select([1, 1])
        api.op("replay", state, batch.handle, 6, failure="NOT_PRISTINE", status=2)
        api.op("export", state, (Result * len(specs))(), len(specs), failure="export")
        assert api.metrics(state).last_replay_used_graph == 0
        api.call("tqex_batch_reset_selection", batch.handle)
        api.op("replay", state, batch.handle, 6)
        assert api.result_v2(state, specs)[0] == -(1 << 63) + 7
    finally:
        api.destroy(state)
        api.destroy(denied)
        batch.close()



@pytest.mark.parametrize("values,valid", [([], []), ([8, -2, 7], [0, 0, 0])])
@pytest.mark.parametrize("mode", [0, 1])
def test_empty_and_all_null(api, device, values, valid, mode):
    batch = Batch(api, values, values, valid, valid, device)
    state = api.create(specs_for(2), device, len(values), mode)
    try:
        api.op("prepare", state, batch.handle, 5)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 5)
        assert api.result(state, 5) == [None, None, 0, len(values), None]
    finally:
        api.destroy(state)
        batch.close()


def test_pristine_is_native_proof_and_miss_invalidates_output(api, device):
    batch = Batch(api, [2, 6], [2, 6], [1, 1], [1, 1], device)
    state = api.create(specs_for(2), device, 2, mode=1)
    try:
        api.op("prepare", state, batch.handle, 71)
        api.op("capture", state)
        api.op("replay", state, batch.handle, 71)
        assert api.result(state, 5) == [2, 6, 2, 2, 2]
        batch.select([1, 1])  # Contents are all true, but proof was invalidated.
        api.op("replay", state, batch.handle, 71, failure="NOT_PRISTINE", status=2)
        api.op("export", state, (Result * 5)(), 5, failure="export")
        assert api.metrics(state).replay_count == 1
        api.call("tqex_batch_reset_selection", batch.handle)
        api.op("replay", state, batch.handle, 71)
        assert api.result(state, 5) == [2, 6, 2, 2, 2]
    finally:
        api.destroy(state)
        batch.close()


def test_source_pinning_alias_owner_and_clone_rejection(api, device):
    batch = Batch(api, [8, -7, 4], [1, 2, 3], [1, 1, 1], [1, 1, 1], device)
    clone = Batch(api, [8, -7, 4], [1, 2, 3], [1, 1, 1], [1, 1, 1], device)
    state = api.create(specs_for(2), device, 3, mode=1)
    page, alias, slot = C.c_void_p(), C.c_void_p(), C.c_int32()
    try:
        api.op("prepare", state, batch.handle, 11)
        api.op("capture", state)
        api.call("tqex_batch_capture_column_page", batch.handle, 0, C.byref(page))
        api.call("tqex_batch_create", 3, device, C.byref(alias))
        api.call("tqex_batch_attach_column_page", alias, page, C.byref(slot))
        assert slot.value == 0
        batch.close()
        api.lib.tqex_column_page_destroy(page)
        page = C.c_void_p()
        api.op("replay", state, alias, 11)
        assert api.result(state, 5) == [-7, 8, 3, 3, -7]
        api.op("replay", state, clone.handle, 11, failure="storage identity")
        api.op("export", state, (Result * 5)(), 5, failure="export")
        api.op("replay", state, alias, 11)
        assert api.result(state, 5) == [-7, 8, 3, 3, -7]
    finally:
        api.destroy(state)
        batch.close()
        clone.close()
        if page:
            api.lib.tqex_column_page_destroy(page)
        if alias:
            api.lib.tqex_batch_destroy(alias)


def test_two_sources_independent_validity_and_count_star_only(api, device):
    batch = Batch(api, [3, 1, 7], [-9, 4, 8], [1, 0, 1], [0, 1, 1], device, 1, 2)
    specs = [Spec(4, 1, 0, 0), Spec(5, 2, 1, 0), Spec(2, 2, 1, 0), Spec(1, 0, -1, 0)]
    state = api.create(specs, device, 3)
    count = api.create([Spec(1, 0, -1, 0)], device, 3)
    try:
        for handle in [state, count]:
            api.op("prepare", handle, batch.handle, 41)
            api.op("capture", handle)
        batch.select([1, 1, 0])
        api.op("replay", state, batch.handle, 41)
        api.op("replay", count, batch.handle, 41)
        assert api.result(state, 4) == [3, 4, 1, 2]
        assert api.result(count, 1) == [2]
        assert api.metrics(state).source_count == 2
        assert api.metrics(count).source_count == 0
    finally:
        api.destroy(state)
        api.destroy(count)
        batch.close()


def test_metadata_capacity_and_output_bounds_are_nonpublishing(api):
    assert C.sizeof(Spec) == 16 and C.sizeof(Metrics) == 112
    assert api.lib.tqex_prepared_ungrouped_aggregate_c_api_version() == 1
    batch = Batch(api, [2], [3], [1], [1], -1)
    state = api.create([Spec(1, 0, -1, 0)], -1, 1)
    try:
        api.op("prepare", state, batch.handle, 1)
        api.op("replay", state, batch.handle, 1)
        raw = (C.c_uint8 * 120)(*([0xA5] * 120))
        api.op("get_metrics", state, C.cast(raw, C.POINTER(Metrics)), 111, failure="capacity")
        assert bytes(raw) == bytes([0xA5] * 120)
        api.op("get_metrics", state, C.cast(raw, C.POINTER(Metrics)), 120)
        assert bytes(raw)[112:] == bytes([0xA5] * 8)
        rows = (Result * 1)()
        C.memset(rows, 0x5A, C.sizeof(rows))
        before = bytes(rows)
        api.op("export", state, rows, 0, failure="export")
        assert bytes(rows) == before
        assert api.result(state, 1) == [1]
    finally:
        api.destroy(state)
        batch.close()


@pytest.mark.parametrize("spec", [Spec(3, 2, 0, 0), Spec(6, 2, 0, 0), Spec(7, 3, 0, 0),
                                  Spec(7, 0, 0, 0), Spec(4, 3, 0, 0), Spec(4, 5, 0, 0),
                                  Spec(4, 6, 0, 0), Spec(1, 0, 0, 0), Spec(4, 2, 0, 1)])
def test_unsupported_spec_fails_closed(api, spec):
    state = C.c_void_p(123)
    api.op("create", C.byref(spec), 1, -1, 2, 1 << 20, 0, C.byref(state), failure="specification")
    assert not state.value


@pytest.mark.parametrize("count,n,budget,mode", [(0, 2, 1 << 20, 0), (17, 2, 1 << 20, 0),
                                              (1, 2097153, 1 << 20, 0), (1, 2, 0, 0),
                                              (1, 2, 1 << 20, 2)])
def test_create_bounds(api, count, n, budget, mode):
    state = C.c_void_p(123)
    specs = (Spec * 17)(*[Spec(1, 0, -1, 0) for _ in range(17)])
    api.op("create", specs, count, -1, n, budget, mode, C.byref(state), failure="create")
    assert not state.value


def test_failed_prepare_releases_owners_and_is_terminal(api, device):
    batch = Batch(api, [1, 2], [3, 4], [1, 1], [1, 1], device)
    state = api.create(specs_for(2), device, 2, budget=1)
    try:
        api.op("prepare", state, batch.handle, 7, failure="budget")
        metrics = api.metrics(state)
        assert not metrics.prepared and metrics.base_retained_bytes == 0 and metrics.source_count == 0
        api.op("prepare", state, batch.handle, 7, failure="transition")
        api.op("capture", state, failure="transition")
        api.op("export", state, (Result * 5)(), 5, failure="export")
    finally:
        api.destroy(state)
        batch.close()


def test_replay_invalidation_precedes_every_validation_source_contract():
    # Execution failure injection is intentionally absent from the production ABI.
    source = (Path(__file__).resolve().parents[2] / "native/src/" /
              "tqex_prepared_ungrouped_aggregate_c_api.cpp").read_text()
    replay = source.split('extern "C" int32_t tqex_prepared_ungrouped_aggregate_replay', 1)[1].split(
        'extern "C" int32_t tqex_prepared_ungrouped_aggregate_export', 1)[0]
    assert replay.index("s->ready = false") < replay.index("snapshot == s->snapshot")
    assert replay.index("s->ready = false") < replay.index("NOT_PRISTINE")
    assert replay.index("ReplayBody(*s)") < replay.index("s->ready = true")
    assert "at::aminmax_out" in source and "c.validity.all().item<bool>()" in source
    assert "static_assert(sizeof(tqex_prepared_ungrouped_aggregate_metrics) == 112" in source


def test_capture_accounting_fallback_does_not_publish_or_retain_pool(api, device):
    batch = Batch(api, [2, 4], [2, 4], [1, 1], [1, 1], device)
    state = api.create(specs_for(2), device, 2, mode=1)
    bounded = C.c_void_p()
    try:
        api.op("prepare", state, batch.handle, 9)
        api.op("capture", state)
        high = api.metrics(state)
        budget = max(high.prepare_estimated_bytes, high.base_retained_bytes)
        bounded = api.create(specs_for(2), device, 2, mode=1, budget=budget)
        api.op("prepare", bounded, batch.handle, 9)
        api.op("capture", bounded)
        low = api.metrics(bounded)
        assert low.retained_bytes <= budget
        if device < 0 or high.retained_bytes > budget:
            assert low.capture_fallback == 1 and low.captured == 0
            assert low.private_pool_bytes == 0
            assert low.retained_bytes == low.base_retained_bytes
        api.op("export", bounded, (Result * 5)(), 5, failure="export")
        api.op("replay", bounded, batch.handle, 9)
        assert api.result(bounded, 5) == [2, 4, 2, 2, 2]
        api.op("capture", bounded, failure="transition")
    finally:
        api.destroy(state)
        if bounded:
            api.destroy(bounded)
        batch.close()


@pytest.mark.parametrize("bad_snapshot,bad_type,bad_rows", [(True, False, False),
                                                           (False, True, False),
                                                           (False, False, True)])
def test_prepare_rejects_invalid_authority_layout(api, bad_snapshot, bad_type, bad_rows):
    batch = Batch(api, [1, 2], [3, 4], [1, 1], [1, 1], -1, 1, 2)
    state = api.create(specs_for(2 if bad_type else 1), -1, 1 if bad_rows else 2)
    try:
        reason = "snapshot" if bad_snapshot else "type" if bad_type else "batch"
        api.op("prepare", state, batch.handle, 0 if bad_snapshot else 1, failure=reason)
        assert api.metrics(state).retained_bytes == 0
    finally:
        api.destroy(state)
        batch.close()
