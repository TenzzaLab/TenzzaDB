"""Direct GPU long-tail C ABI tests and DuckDB differential entry points."""

from __future__ import annotations

import ctypes as ct
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "python"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from tenzza._probe import find_engine_library
from tests.c_abi.engine_mem import EngineGpuMemory
from tests.c_abi.test_m4_tier1_general_c_api import (
    TenzzaColumnView as Column,
    _pack_valid_bits,
    _unpack_valid_bits,
    _upload_scalar_col,
    _upload_varchar_col,
)
from verification.differential import m6_longtail

I64, F32, BOOL, VARCHAR, FIXED_VECTOR = 3, 8, 10, 11, 16
DICT_TRANSIENT, VECTOR_STORAGE = 4, 8
INVALID, UNSUPPORTED = -1, -2
L2, L2_SQ, COS_SIM, COS_DIST, INNER = range(5)


class JsonSpec(ct.Structure):
    _fields_ = [("op_kind", ct.c_int32), ("path_len", ct.c_uint32),
                ("h_path_utf8", ct.c_char_p), ("flags", ct.c_uint32), ("_pad", ct.c_uint32)]


class ZoneSpec(ct.Structure):
    _fields_ = [("op_kind", ct.c_int32), ("date_part", ct.c_int32),
                ("h_tz_name", ct.c_char_p), ("tz_name_len", ct.c_uint32),
                ("fmt_len", ct.c_uint32), ("h_fmt_utf8", ct.c_char_p)]


class SearchSpec(ct.Structure):
    _fields_ = [("metric_kind", ct.c_int32), ("vector_dim", ct.c_uint32),
                ("top_k", ct.c_uint32), ("descending", ct.c_uint8), ("_pad", ct.c_uint8 * 3),
                ("h_query_vec", ct.POINTER(ct.c_float)), ("d_filter_bits_or_null", ct.c_void_p)]


class IvfParams(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        "vector_dim", "num_lists", "pq_m", "pq_ksub", "nprobe", "kmeans_iters"
    )]


def test_frozen_layouts():
    assert list(map(ct.sizeof, (Column, JsonSpec, ZoneSpec, SearchSpec, IvfParams))) == [
        160, 24, 32, 32, 24
    ]
    assert SearchSpec.h_query_vec.offset == 16
    assert SearchSpec.d_filter_bits_or_null.offset == ZoneSpec.h_fmt_utf8.offset == 24


def bind(lib):
    column = ct.POINTER(Column)
    device = ct.c_int32
    search = ct.POINTER(SearchSpec)
    outputs = [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_uint64), device]
    signatures = {
        "tenzza_expr_eval_json": [column, ct.POINTER(JsonSpec), column, device],
        "tenzza_expr_eval_tzdb_zone": [column, ct.POINTER(ZoneSpec), column, device],
        "tenzza_vector_distance_eval": [column, column, search, column, device],
        "tenzza_vector_topk_eval": [column, search, *outputs],
        "tenzza_vector_ivfpq_build": [column, ct.POINTER(IvfParams), ct.POINTER(ct.c_void_p), device],
        "tenzza_vector_ivfpq_search": [ct.c_void_p, search, ct.c_uint32, *outputs],
        "tenzza_vector_ivfpq_destroy": [ct.c_void_p],
    }
    for name, args in signatures.items():
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = None if name.endswith("destroy") else ct.c_int32


@pytest.fixture
def gpu():
    path = find_engine_library()
    if path is None:
        pytest.skip("libtenzza_engine not installed")
    memory = EngineGpuMemory(ct.CDLL(str(path)))
    if not memory.device_count():
        pytest.skip("GPU unavailable")
    bind(memory.engine)
    try:
        yield Longtail(memory)
    finally:
        memory.free_all()


class Longtail:
    def __init__(self, memory):
        self.mem = memory
        self.lib = memory.engine

    def validity(self, ptr, size):
        if not ptr:
            return [True] * size
        words = self.mem.download(ptr, (size + 63) // 64, np.uint64)
        return _unpack_valid_bits(words, size)

    def read(self, view, dtype, size):
        assert (view.dtype, view.row_count) == (dtype, size)
        assert not view.has_nulls or view.d_valid_bits or view.d_dict_valid_bits
        valid = self.validity(view.d_valid_bits, size)
        dictionary = view.storage_kind == DICT_TRANSIENT
        assert dictionary or view.storage_kind == 0
        entries = view.dict_cardinality if dictionary else size
        if dtype == VARCHAR:
            offsets = self.mem.download(view.d_offs, entries + 1, np.uint32).tolist()
            assert offsets[0] == 0 and offsets == sorted(offsets)
            assert offsets[-1] == view.byte_count
            raw = self.mem.download(view.d_data, view.byte_count, np.uint8).tobytes()
            values = [raw[start:stop].decode() for start, stop in zip(offsets, offsets[1:])]
        else:
            storage = {I64: np.int64, F32: np.float32, BOOL: np.uint8}[dtype]
            values = self.mem.download(view.d_data, entries, storage).tolist()
        if dictionary:
            codes = self.mem.download(view.d_dict_codes, size, np.uint32).tolist()
            entry_valid = self.validity(view.d_dict_valid_bits, entries)
            return [values[code] if alive and entry_valid[code] else None
                    for alive, code in zip(valid, codes)]
        return [value if alive else None for alive, value in zip(valid, values)]

    def evaluate(self, function, source, *args, dtype, status=0):
        output = Column()
        fields = ("d_data", "d_offs", "d_lens", "d_valid_bits", "d_dict_valid_bits", "d_dict_codes")
        borrowed = {getattr(arg, field) for arg in (source, *args)
                    if isinstance(arg, Column) for field in fields}
        try:
            result = function(source, *args, output, self.mem.device_id)
            assert result == status, (function.__name__, result, status)
            if status == 0:
                self.mem.sync()
                return self.read(output, dtype, source.row_count)
        finally:
            for ptr in {getattr(output, field) for field in fields} - borrowed:
                if ptr:
                    self.mem.free(ptr)

    def json(self, rows, op, path, status=0, codes=None):
        source = _upload_varchar_col(self.mem, rows)
        if codes is not None:
            source.storage_kind = DICT_TRANSIENT
            source.dict_cardinality = len(rows)
            source.d_dict_codes = self.mem.upload(np.asarray(codes, np.uint32))
            source.row_count = len(codes)
            source.d_dict_valid_bits = source.d_valid_bits
            source.d_valid_bits = None
            source.has_nulls = 0
        encoded = path.encode()
        spec = JsonSpec(op, len(encoded), encoded)
        return self.evaluate(self.lib.tenzza_expr_eval_json, source, spec,
                             dtype=(VARCHAR, VARCHAR, VARCHAR, I64, BOOL)[op], status=status)

    def zone(self, rows, op, zone, part=0, fmt="", status=0):
        data = np.array([value or 0 for value in rows], np.int64)
        valid = [value is not None for value in rows]
        source = _upload_scalar_col(self.mem, data, I64, valid if not all(valid) else None)
        name, pattern = zone.encode(), fmt.encode()
        spec = ZoneSpec(op, part, name, len(name), len(pattern), pattern or None)
        size = len(rows)
        dtype = VARCHAR if op == 4 else I64
        output = Column(dtype=dtype, row_count=size)
        output.d_valid_bits = self.mem.alloc(((size + 63) // 64) * 8, 0)
        if dtype == VARCHAR:
            output.d_offs = self.mem.alloc((size + 1) * 4, 0)
            output.d_lens = self.mem.alloc(size * 4, 0)
            output.byte_count = size * 64
            output.d_data = self.mem.alloc(output.byte_count, 0)
        else:
            output.d_data = self.mem.alloc(size * 8, 0)
        result = self.lib.tenzza_expr_eval_tzdb_zone(source, spec, output, self.mem.device_id)
        assert result == status, (zone, op, part, result)
        if status == 0:
            self.mem.sync()
            return self.read(output, dtype, size)

    def vectors(self, rows, valid=None):
        data = np.ascontiguousarray(rows, dtype=np.float32)
        source = _upload_scalar_col(self.mem, data, FIXED_VECTOR, valid)
        source.storage_kind = VECTOR_STORAGE
        source.fixed_vec_dim = data.shape[1]
        source.fixed_vec_elem_dtype = F32
        return source

    def spec(self, source, metric, query, limit=0, mask=None):
        spec = SearchSpec(metric, source.fixed_vec_dim, limit, metric in (COS_SIM, INNER))
        if query is not None:
            assert len(query) == source.fixed_vec_dim
            spec.h_query_vec = (ct.c_float * len(query))(*query)
        if mask is not None:
            assert len(mask) == source.row_count
            spec.d_filter_bits_or_null = self.mem.upload(_pack_valid_bits(mask))
        return spec

    def distance(self, source, metric, query=None, other=None, status=0):
        spec = self.spec(source, metric, query)
        return self.evaluate(self.lib.tenzza_vector_distance_eval, source, other, spec,
                             dtype=F32, status=status)

    def topk(self, source, metric, query, limit, mask=None, handle=None, probes=1):
        spec = self.spec(source, metric, query, limit, mask)
        ids = self.mem.alloc(limit * 4, 255)
        scores = self.mem.alloc(limit * 4, 255)
        count = ct.c_uint64(limit + 1)
        outputs = (ids, scores, ct.byref(count), self.mem.device_id)
        if handle is None:
            result = self.lib.tenzza_vector_topk_eval(source, spec, *outputs)
        else:
            result = self.lib.tenzza_vector_ivfpq_search(handle, spec, probes, *outputs)
        assert result == 0
        self.mem.sync()
        assert count.value <= limit
        return list(zip(self.mem.download(ids, count.value, np.uint32).tolist(),
                        self.mem.download(scores, count.value, np.float32).tolist()))

    @contextmanager
    def index(self, source, lists=4, subspaces=8):
        params = IvfParams(source.fixed_vec_dim, lists, subspaces, 256, 1, 10)
        handle = ct.c_void_p()
        result = self.lib.tenzza_vector_ivfpq_build(source, params, ct.byref(handle), 0)
        try:
            assert result == 0 and handle.value, result
            yield handle
        finally:
            if handle.value:
                self.lib.tenzza_vector_ivfpq_destroy(handle)


def test_json_structural_strings_and_dictionary(gpu):
    rows = [r'{"skip":[{"x":"\"}]"}],"a.b":["\uD83D\uDE00\n\t\\\/"]}',
            '{"a.b":[null]}', '{}', '{"a.b":[""]}']
    codes = [3, 0, 1, 2, 0, 3] * 12
    expected = ["\U0001f600\n\t\\/", None, None, ""]
    assert gpu.json(rows, 1, "$['a.b'][0]", codes=codes) == [expected[idx] for idx in codes]
    assert gpu.json(rows, 3, "a.b", codes=codes) == [1, 1, 1, None, 1, 1] * 12
    assert gpu.json(['{"a":1}', '{}', None], 3, "$.a") == [None, None, None]


@pytest.mark.parametrize("path", ["$..*", "$[*]"])
def test_json_rejects_unsupported_paths(gpu, path):
    gpu.json(["[1,2]"], 0, path, status=UNSUPPORTED)


@pytest.mark.parametrize("bad", ['{"a":1,"tail":[}', r'{"a":"\q"}', '{"a":1} trailing'])
def test_json_rejects_malformed_batch(gpu, bad):
    gpu.json(['{"a":1}'] * 64 + [bad], 1, "$.a", status=INVALID)


def test_json_rejects_pointer_and_noncanonical_float_at_c_abi(gpu):
    gpu.json(['{"a":{"b":1}}'], 0, "/a/b", status=UNSUPPORTED)
    gpu.json(['{"a":{"b":1}}'], 0, "", status=UNSUPPORTED)
    gpu.json(['{"a": 1.00}'], 0, "$.a", status=UNSUPPORTED)
    gpu.json(['{"a": 1e2}'], 1, "$.a", status=UNSUPPORTED)


def test_fixed_offsets_and_unknown_zone(gpu):
    # IANA fixed-offset zones (POSIX sign inversion: Etc/GMT+5 = UTC-5, Etc/GMT-5 = UTC+5).
    for name, minutes in [("UTC", 0), ("Etc/GMT+5", -300), ("Etc/GMT-5", 300)]:
        delta = minutes * 60_000_000
        local = gpu.zone([-1, None, 1], 0, name)
        assert local == [delta - 1, None, delta + 1]
        assert gpu.zone(local, 1, name) == [-1, None, 1]
    # DuckDB 1.3.0 rejects raw numeric fixed-offset strings and unknown IANA zones.
    for bad in ("+05:45", "-03:30", "Unknown/Nowhere"):
        gpu.zone([0], 0, bad, status=UNSUPPORTED)


def test_distance_nulls_zero_norm_and_invalid_dimension(gpu):
    source = gpu.vectors([[0, 0], [3, 4], [1, 2]], [True, True, False])
    assert gpu.distance(source, L2, [0, 0]) == [0, 5, None]
    scores = gpu.distance(source, COS_SIM, [1, 0])
    assert scores[0] == pytest.approx(-1.0) and scores[1] == pytest.approx(0.6) and scores[2] is None
    # Descending Top-K must rank zero-norm (-1.0) and NaN scores AFTER valid matches.
    hits = gpu.topk(source, COS_SIM, [1, 0], 2)
    assert [row for row, _ in hits] == [1, 0]
    nan_src = gpu.vectors([[float("nan"), 0.0], [3.0, 4.0]])
    nan_hits = gpu.topk(nan_src, INNER, [1.0, 0.0], 2)
    assert nan_hits[0][0] == 1 and np.isnan(nan_hits[1][1])
    gpu.distance(source, L2, other=gpu.vectors([[1, 2, 3]] * 3), status=INVALID)


def test_exact_ties_short_count_and_empty_mask(gpu):
    rows = [[0, 0]] * 131
    for row in (63, 64, 130):
        rows[row] = [3, 4]
    source = gpu.vectors(rows, [row != 65 for row in range(len(rows))])
    mask = [row in (63, 64, 65, 130) for row in range(len(rows))]
    assert gpu.topk(source, L2, [0, 0], 5, mask) == [(63, 5), (64, 5), (130, 5)]
    assert gpu.topk(source, INNER, [1, 0], 2, mask) == [(63, 3), (64, 3)]
    assert gpu.topk(source, L2, [0, 0], 5, [False] * len(rows)) == []


def test_ivfpq_reused_handle_filtered_l2(gpu):
    rows = np.zeros((512, 64), np.float32)
    rows[256:, 0] = 5
    source = gpu.vectors(rows)
    query = [2] + [0] * 63
    with gpu.index(source, lists=1) as handle:
        for selected, distance in [({257, 319, 511}, 3), ({64, 129}, 2), (set(), 0)]:
            mask = [row in selected for row in range(len(rows))]
            hits = gpu.topk(source, L2, query, 4, mask, handle)
            assert [row for row, score in hits] == sorted(selected)
            np.testing.assert_allclose([score for row, score in hits], [distance] * len(hits),
                                       atol=1e-5)


@pytest.mark.parametrize("suite", m6_longtail.SUITES, ids=lambda suite: suite.__name__)
def test_duckdb_differential(gpu, suite):
    m6_longtail.run(gpu, suite)
