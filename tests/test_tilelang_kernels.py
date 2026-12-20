# SPDX-License-Identifier: Apache-2.0
"""End-to-end C ABI, SQL, and static contract smoke tests for the 5 active TileLang kernels:
  1. tl_expr_cond_affine_f64     (tenzza_expr_eval_aot + SQL CASE WHEN affine SUM)
  2. tl_expr_date_trunc_min_i64  (tenzza_expr_eval_aot + SQL date_trunc('minute', ts))
  3. tl_expr_decimal_revenue_i64 (tenzza_expr_eval_aot + SQL DECIMAL revenue SUM)
  4. tl_res_dense_count_i8       (tenzza_agg_res_fixed_count_topn + SQL INT8 GROUP BY)
  5. tl_string_hash_batch        (TenzzaColumnStoreAPI global dict builder + SQL VARCHAR GROUP BY)
"""

from __future__ import annotations

import ast
import ctypes
import math
import re
import struct
from pathlib import Path

import duckdb
import numpy as np
import pytest

import tenzza
from tenzza._probe import detect_gpu_device, find_engine_library


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TILELANG_DIR = PROJECT_ROOT / "engine" / "tilelang"

ACTIVE_TILELANG_KERNELS: dict[str, int] = {
    "tl_expr_cond_affine_f64": 4096,
    "tl_expr_date_trunc_min_i64": 0,
    "tl_expr_decimal_revenue_i64": 6144,
    "tl_res_dense_count_i8": 1024,
    "tl_string_hash_batch": 0,
}

TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_F64 = 9
TENZZA_DTYPE_BOOL = 10

TENZZA_STORAGE_FLAT = 0

TENZZA_AOT_CONDITIONAL_AFFINE_SUM = 0
TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN = 2
TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE = 3

TENZZA_EXPR_OK = 0


class TenzzaColumnView(ctypes.Structure):
    _fields_ = [
        ("d_data", ctypes.c_void_p),
        ("d_offs", ctypes.c_void_p),
        ("d_lens", ctypes.c_void_p),
        ("d_valid_bits", ctypes.c_void_p),
        ("row_count", ctypes.c_uint64),
        ("byte_count", ctypes.c_uint64),
        ("dtype", ctypes.c_int32),
        ("storage_kind", ctypes.c_int32),
        ("has_nulls", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("store_table_hash", ctypes.c_uint64),
        ("store_table_rows", ctypes.c_uint64),
        ("store_col_idx", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint32),
        ("d_indexed_row_ids", ctypes.c_void_p),
        ("indexed_allow_null_sentinel", ctypes.c_uint8),
        ("_pad3", ctypes.c_uint8 * 7),
        ("d_dict_codes", ctypes.c_void_p),
        ("dict_cardinality", ctypes.c_uint32),
        ("dict_is_canonical", ctypes.c_uint8),
        ("dict_is_sorted_lex", ctypes.c_uint8),
        ("nested_num_children", ctypes.c_uint16),
        ("nested_children", ctypes.c_void_p),
        ("d_dict_valid_bits", ctypes.c_void_p),
        ("fixed_vec_dim", ctypes.c_uint32),
        ("fixed_vec_elem_dtype", ctypes.c_int32),
        ("nested_schema_hash", ctypes.c_uint64),
        ("_reserved_m2", ctypes.c_uint64),
    ]


class TenzzaColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class TenzzaFixedCountRow(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_int64),
        ("count", ctypes.c_uint64),
        ("is_null", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


assert ctypes.sizeof(TenzzaColumnView) == 160
assert ctypes.sizeof(TenzzaColKey) == 24
assert ctypes.sizeof(TenzzaFixedCountRow) == 24


def _pack_validity(mask: np.ndarray) -> np.ndarray:
    b = np.asarray(mask, dtype=np.bool_)
    nwords = (b.size + 63) // 64
    padded = np.zeros(nwords * 64, dtype=np.uint8)
    padded[: b.size] = b.astype(np.uint8)
    return np.packbits(padded, bitorder="little").view(np.uint64).copy()


def _double_to_i64_bits(val: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(val)))[0]


@pytest.fixture(scope="module")
def engine_lib() -> ctypes.CDLL:
    gpu_dev = detect_gpu_device()
    lib_path = find_engine_library()
    if gpu_dev is None or lib_path is None or not lib_path.is_file():
        pytest.skip("GPU device or libtenzza_engine.so unavailable")
    lib = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_LOCAL)
    lib.tenzza_device_alloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32]
    lib.tenzza_device_alloc.restype = ctypes.c_int32
    lib.tenzza_device_free.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.tenzza_device_free.restype = ctypes.c_int32
    lib.tenzza_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    lib.tenzza_memcpy_h2d.restype = ctypes.c_int32
    lib.tenzza_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    lib.tenzza_memcpy_d2h.restype = ctypes.c_int32
    lib.tenzza_expr_eval_aot.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_uint32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.tenzza_expr_eval_aot.restype = ctypes.c_int32
    lib.tenzza_agg_res_fixed_count_topn.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_uint32,
        ctypes.POINTER(TenzzaFixedCountRow),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.tenzza_agg_res_fixed_count_topn.restype = ctypes.c_int32
    lib.tenzza_storage_column_store_api.argtypes = []
    lib.tenzza_storage_column_store_api.restype = ctypes.c_void_p
    return lib


class _DevPool:
    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        self._ptrs: list[ctypes.c_void_p] = []

    def alloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p(0)
        assert self.lib.tenzza_device_alloc(max(1, int(nbytes)), ctypes.byref(ptr), 0) == 0
        self._ptrs.append(ptr)
        return ptr

    def upload(self, arr: np.ndarray) -> ctypes.c_void_p:
        c_arr = np.ascontiguousarray(arr)
        ptr = self.alloc(c_arr.nbytes)
        if c_arr.nbytes:
            assert self.lib.tenzza_memcpy_h2d(ptr, ctypes.c_void_p(c_arr.ctypes.data), c_arr.nbytes, 0) == 0
        return ptr

    def download(self, ptr: ctypes.c_void_p, count: int, dtype) -> np.ndarray:
        out = np.empty(count, dtype=dtype)
        if out.nbytes:
            assert self.lib.tenzza_memcpy_d2h(ctypes.c_void_p(out.ctypes.data), ptr, out.nbytes, 0) == 0
        return out

    def __enter__(self) -> _DevPool:
        return self

    def __exit__(self, *args) -> None:
        for ptr in reversed(self._ptrs):
            self.lib.tenzza_device_free(ptr, 0)
        self._ptrs.clear()


def test_tilelang_fused_ops_and_generated_sources_match_5_active_kernels():
    fused_ops_path = TILELANG_DIR / "fused_ops.py"
    hpp_path = TILELANG_DIR / "generated_kernels.hpp"
    cu_path = TILELANG_DIR / "generated_kernels.cu"
    hip_path = TILELANG_DIR / "generated_kernels.hip"

    for p in (fused_ops_path, hpp_path, cu_path, hip_path):
        assert p.is_file(), f"Missing TileLang artifact: {p}"

    tree = ast.parse(fused_ops_path.read_text(encoding="utf-8"), filename=str(fused_ops_path))
    all_kernels: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ALL_KERNELS":
                    assert isinstance(node.value, (ast.List, ast.Tuple))
                    for elt in node.value.elts:
                        assert isinstance(elt, ast.Tuple) and len(elt.elts) == 3
                        name_node, _, smem_node = elt.elts
                        assert isinstance(name_node, ast.Constant) and isinstance(name_node.value, str)
                        assert isinstance(smem_node, ast.Constant) and isinstance(smem_node.value, int)
                        all_kernels[name_node.value] = smem_node.value

    assert all_kernels == ACTIVE_TILELANG_KERNELS

    hpp_text = hpp_path.read_text(encoding="utf-8")
    cu_text = cu_path.read_text(encoding="utf-8")
    hip_text = hip_path.read_text(encoding="utf-8")
    assert "#ifdef TENZZA_GPU_BACKEND_ROCM" in hpp_text
    for kname, smem in ACTIVE_TILELANG_KERNELS.items():
        assert f"kSmem_{kname} = {smem}" in hpp_text
        ksym = f"{kname}_kernel"
        assert ksym in hpp_text
        assert re.search(rf"\b{re.escape(ksym)}\s*\(", cu_text)
        assert re.search(rf"\b{re.escape(ksym)}\s*\(", hip_text)


def test_c_abi_tl_expr_cond_affine_f64(engine_lib: ctypes.CDLL):
    n = 4096
    rng = np.random.default_rng(202601)
    cond = (rng.integers(0, 3, size=n) == 0).astype(np.uint8)
    x = rng.uniform(-50.0, 50.0, size=n).astype(np.float64)
    cond_valid = (np.arange(n) % 13) != 0
    x_valid = (np.arange(n) % 17) != 0
    coeff_a, coeff_b = 2.5, -1.25

    expected = float(np.sum(np.where(cond_valid & x_valid & (cond != 0), coeff_a * x + coeff_b, 0.0)))

    with _DevPool(engine_lib) as pool:
        d_cond = pool.upload(cond)
        d_cond_vb = pool.upload(_pack_validity(cond_valid))
        d_x = pool.upload(x)
        d_x_vb = pool.upload(_pack_validity(x_valid))
        inputs = (TenzzaColumnView * 2)(
            TenzzaColumnView(
                d_data=d_cond,
                d_valid_bits=d_cond_vb,
                row_count=n,
                dtype=TENZZA_DTYPE_BOOL,
                storage_kind=TENZZA_STORAGE_FLAT,
                has_nulls=1,
            ),
            TenzzaColumnView(
                d_data=d_x,
                d_valid_bits=d_x_vb,
                row_count=n,
                dtype=TENZZA_DTYPE_F64,
                storage_kind=TENZZA_STORAGE_FLAT,
                has_nulls=1,
            ),
        )
        out_sum = ctypes.c_double(0.0)
        rc = engine_lib.tenzza_expr_eval_aot(
            TENZZA_AOT_CONDITIONAL_AFFINE_SUM,
            inputs,
            2,
            _double_to_i64_bits(coeff_a),
            _double_to_i64_bits(coeff_b),
            None,
            ctypes.byref(out_sum),
            0,
        )
        assert rc == TENZZA_EXPR_OK
        assert math.isclose(out_sum.value, expected, rel_tol=1e-9, abs_tol=1e-6)


def test_c_abi_tl_expr_date_trunc_min_i64(engine_lib: ctypes.CDLL):
    minute_us = 60_000_000
    ts = np.array(
        [0, 59_999_999, 60_000_000, -1, -60_000_000, -60_000_001, 1_700_000_123_456_789],
        dtype=np.int64,
    )
    valid = np.array([True, True, False, True, True, True, True], dtype=np.bool_)
    expected = (ts // minute_us) * minute_us

    with _DevPool(engine_lib) as pool:
        d_ts = pool.upload(ts)
        d_vb = pool.upload(_pack_validity(valid))
        d_out = pool.alloc(ts.nbytes)
        d_out_vb = pool.alloc(((len(ts) + 63) // 64) * 8)

        inp = TenzzaColumnView(
            d_data=d_ts,
            d_valid_bits=d_vb,
            row_count=len(ts),
            dtype=TENZZA_DTYPE_I64,
            storage_kind=TENZZA_STORAGE_FLAT,
            has_nulls=1,
        )
        dst = TenzzaColumnView(
            d_data=d_out,
            d_valid_bits=d_out_vb,
            row_count=len(ts),
            dtype=TENZZA_DTYPE_I64,
            storage_kind=TENZZA_STORAGE_FLAT,
        )
        rc = engine_lib.tenzza_expr_eval_aot(
            TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN,
            ctypes.byref(inp),
            1,
            0,
            0,
            ctypes.byref(dst),
            None,
            0,
        )
        assert rc == TENZZA_EXPR_OK
        actual = pool.download(d_out, len(ts), np.int64)
        for i, ok in enumerate(valid):
            if ok:
                assert actual[i] == expected[i], f"row {i}: got {actual[i]}, want {expected[i]}"


def test_c_abi_tl_expr_decimal_revenue_i64(engine_lib: ctypes.CDLL):
    n = 2048
    scale = 100
    rng = np.random.default_rng(202603)
    price = rng.integers(100, 50_000, size=n, dtype=np.int64)
    discount = rng.integers(0, 20, size=n, dtype=np.int64)
    p_valid = (np.arange(n) % 19) != 0
    d_valid = (np.arange(n) % 23) != 0
    expected = int(np.sum(np.where(p_valid & d_valid, price * (scale - discount), 0)))

    with _DevPool(engine_lib) as pool:
        d_p = pool.upload(price)
        d_p_vb = pool.upload(_pack_validity(p_valid))
        d_d = pool.upload(discount)
        d_d_vb = pool.upload(_pack_validity(d_valid))
        inputs = (TenzzaColumnView * 2)(
            TenzzaColumnView(
                d_data=d_p,
                d_valid_bits=d_p_vb,
                row_count=n,
                dtype=TENZZA_DTYPE_I64,
                storage_kind=TENZZA_STORAGE_FLAT,
                has_nulls=1,
            ),
            TenzzaColumnView(
                d_data=d_d,
                d_valid_bits=d_d_vb,
                row_count=n,
                dtype=TENZZA_DTYPE_I64,
                storage_kind=TENZZA_STORAGE_FLAT,
                has_nulls=1,
            ),
        )
        out_sum = ctypes.c_double(0.0)
        rc = engine_lib.tenzza_expr_eval_aot(
            TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE,
            inputs,
            2,
            scale,
            0,
            None,
            ctypes.byref(out_sum),
            0,
        )
        assert rc == TENZZA_EXPR_OK
        assert int(round(out_sum.value)) == expected


def test_c_abi_tl_res_dense_count_i8_and_tl_string_hash_batch(engine_lib: ctypes.CDLL):
    api_ptr = engine_lib.tenzza_storage_column_store_api()
    assert api_ptr
    fn_ptrs = (ctypes.c_void_p * 27).from_address(api_ptr)

    upload_fixed = ctypes.CFUNCTYPE(
        ctypes.c_int,
        TenzzaColKey,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
    )(fn_ptrs[1])
    clear_all = ctypes.CFUNCTYPE(None)(fn_ptrs[4])
    dict_create = ctypes.CFUNCTYPE(ctypes.c_void_p, TenzzaColKey, ctypes.c_uint64)(fn_ptrs[6])
    dict_push_flat = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )(fn_ptrs[9])
    dict_mark_nulls = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
    )(fn_ptrs[10])
    dict_finish = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(fn_ptrs[11])
    dict_destroy = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(fn_ptrs[12])

    clear_all()
    try:
        n_i8 = 4096
        vals = np.array([(i % 7) - 3 for i in range(n_i8)], dtype=np.int8)
        key_i8 = TenzzaColKey(table_hash=0x71A10001, row_count=n_i8, col_idx=0, _pad=0)
        assert upload_fixed(key_i8, vals.ctypes.data, 1, None, n_i8, 0) == 0

        out_rows = (TenzzaFixedCountRow * 16)()
        written = ctypes.c_uint32(0)
        rc = engine_lib.tenzza_agg_res_fixed_count_topn(
            0x71A10001, n_i8, 0, 1, 0, 16, out_rows, ctypes.byref(written)
        )
        assert rc == 0
        got = {out_rows[i].key: out_rows[i].count for i in range(written.value)}
        expected_i8 = {int(k): int(np.sum(vals == k)) for k in range(-3, 4) if k != 0}
        assert got == expected_i8

        rows = [f"bucket_{i % 11}" if (i % 9) else None for i in range(512)]
        key_str = TenzzaColKey(table_hash=0x71A10002, row_count=len(rows), col_idx=0, _pad=0)
        builder = dict_create(key_str, len(rows))
        assert builder
        try:
            chunks: list[bytes] = []
            ends = [0]
            ne_rids: list[int] = []
            null_rids: list[int] = []
            cur = 0
            for i, s in enumerate(rows):
                if s is None:
                    null_rids.append(i)
                else:
                    b = s.encode("utf-8")
                    chunks.append(b)
                    cur += len(b)
                    ends.append(cur)
                    ne_rids.append(i)
            buf = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
            ends_arr = np.array(ends, dtype=np.uint32)
            rids_arr = np.array(ne_rids, dtype=np.uint32)
            null_arr = np.array(null_rids, dtype=np.uint32)
            assert dict_push_flat(
                builder, buf.ctypes.data, len(buf), ends_arr.ctypes.data, rids_arr.ctypes.data, len(ne_rids)
            ) == 0
            assert dict_mark_nulls(builder, null_arr.ctypes.data, len(null_arr), 0) == 0
            assert dict_finish(builder) == 0
        finally:
            dict_destroy(builder)
    finally:
        clear_all()


def test_sql_e2e_all_5_tilelang_kernel_shapes(tmp_path: Path):
    gpu_dev = detect_gpu_device()
    lib_path = find_engine_library()
    if gpu_dev is None or lib_path is None or not lib_path.is_file():
        pytest.skip("GPU device or libtenzza_engine.so unavailable")

    db_path = tmp_path / "tilelang_e2e.duckdb"
    setup = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        setup.execute(
            """
            CREATE TABLE tl_smoke AS
            SELECT
                CAST((i % 7) - 3 AS TINYINT) AS tiny_k,
                (i % 3 = 0) AS cond_flag,
                CAST((i % 100) * 0.5 AS DOUBLE) AS x_val,
                TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i * 17) SECOND AS ts_val,
                CAST(((i % 500) + 10) / 100.0 AS DECIMAL(12, 2)) AS price_dec,
                CAST((i % 15) / 100.0 AS DECIMAL(12, 2)) AS disc_dec,
                CASE WHEN i % 11 = 0 THEN NULL ELSE 'tok_' || CAST(i % 25 AS VARCHAR) END AS str_k
            FROM range(4096) t(i);
            CHECKPOINT;
            """
        )
        queries = [
            "SELECT SUM(CASE WHEN cond_flag THEN 2.5 * x_val - 1.25 ELSE 0.0 END) FROM tl_smoke",
            "SELECT date_trunc('minute', ts_val) AS m, COUNT(*) FROM tl_smoke GROUP BY m ORDER BY m LIMIT 10",
            "SELECT SUM(price_dec * (1.00 - disc_dec)) FROM tl_smoke",
            "SELECT tiny_k, COUNT(*) AS c FROM tl_smoke WHERE tiny_k <> 0 GROUP BY tiny_k ORDER BY c DESC, tiny_k",
            "SELECT str_k, COUNT(*) AS c FROM tl_smoke GROUP BY str_k ORDER BY c DESC, str_k NULLS LAST LIMIT 10",
        ]
        oracles = [setup.execute(q).fetchall() for q in queries]
    finally:
        setup.close()

    with tenzza.connect(str(db_path), mode="gpu", device=gpu_dev, read_only=True, cpu_threads=4) as conn:
        for sql, expected in zip(queries, oracles):
            actual = conn.execute(sql).fetchall()
            st = tenzza.status(conn)
            assert st["selected_engine"] == "tenzza", f"Expected GPU execution for {sql}: {st}"
            assert len(actual) == len(expected)
            for row_a, row_e in zip(actual, expected):
                for cell_a, cell_e in zip(row_a, row_e):
                    if isinstance(cell_a, float) or isinstance(cell_e, float):
                        assert math.isclose(float(cell_a), float(cell_e), rel_tol=1e-7, abs_tol=1e-6)
                    else:
                        assert cell_a == cell_e
