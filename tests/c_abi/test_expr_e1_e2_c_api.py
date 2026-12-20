# SPDX-License-Identifier: Apache-2.0
"""Zero-LibTorch ctypes tests for GPU Expr Engine E1 (Lift) and E2 (TileLang AOT)."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import struct
import subprocess
import sys

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine.so"

# Status codes from engine/include/tenzza_expr_api.h
TENZZA_EXPR_OK = 0
TENZZA_EXPR_ERR_INVALID_ARG = -1
TENZZA_EXPR_ERR_UNSUPPORTED = -2
TENZZA_EXPR_ERR_DEVICE_ALLOC = -3
TENZZA_EXPR_ERR_KERNEL_LAUNCH = -4
TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE = -5
TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE = -6
TENZZA_EXPR_ERR_NON_BINARY_COLLATION = -7

# DType enum from engine/include/tenzza_primitives_api.h
TENZZA_DTYPE_I8 = 0
TENZZA_DTYPE_I16 = 1
TENZZA_DTYPE_I32 = 2
TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_U8 = 4
TENZZA_DTYPE_U16 = 5
TENZZA_DTYPE_U32 = 6
TENZZA_DTYPE_U64 = 7
TENZZA_DTYPE_F32 = 8
TENZZA_DTYPE_F64 = 9
TENZZA_DTYPE_BOOL = 10
TENZZA_DTYPE_VARCHAR = 11
TENZZA_DTYPE_I128 = 12

TENZZA_STORAGE_FLAT = 0
TENZZA_STORAGE_FIXED_COMP_REF = 1

# E1 Lift kinds
TENZZA_LIFT_LINEAR_SUM = 0
TENZZA_LIFT_RLE_EVAL = 1
TENZZA_LIFT_DICT_DOMAIN = 2

# E2 TileLang AOT templates
TENZZA_AOT_CONDITIONAL_AFFINE_SUM = 0
TENZZA_AOT_TEMPORAL_EXTRACT_YEAR = 1
TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN = 2
TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE = 3

# Expr opcodes
TENZZA_EOP_COLUMN = 1
TENZZA_EOP_CONSTANT = 2
TENZZA_EOP_ADD = 3
TENZZA_EOP_SUBTRACT = 4
TENZZA_EOP_MULTIPLY = 5
TENZZA_EOP_DIVIDE = 6
TENZZA_EOP_EQUAL = 7
TENZZA_EOP_NOT_EQUAL = 8
TENZZA_EOP_LESS_THAN = 9
TENZZA_EOP_LESS_THAN_OR_EQUAL = 10
TENZZA_EOP_GREATER_THAN = 11
TENZZA_EOP_GREATER_THAN_OR_EQUAL = 12
TENZZA_EOP_AND = 13
TENZZA_EOP_OR = 14
TENZZA_EOP_NOT = 15
TENZZA_EOP_CAST = 16
TENZZA_EOP_CASE_WHEN = 17
TENZZA_EOP_EXTRACT_YEAR = 18
TENZZA_EOP_DATE_TRUNC_MINUTE = 19
TENZZA_EOP_EXTRACT_MINUTE = 20
TENZZA_EOP_DECIMAL_ADD = 21
TENZZA_EOP_DECIMAL_SUBTRACT = 22
TENZZA_EOP_DECIMAL_MULTIPLY = 23
TENZZA_EOP_REFERENCE = 24
TENZZA_EOP_COALESCE = 25
TENZZA_EOP_NULLIF = 26
TENZZA_EOP_INT_DIV = 27
TENZZA_EOP_MOD = 28
TENZZA_EOP_IS_NULL = 35
TENZZA_EOP_IS_NOT_NULL = 36
TENZZA_EOP_NEG = 37
TENZZA_EOP_ABS = 38

FLAG_CONST_NULL = 1
FLAG_CHECKED_OVF = 2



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


class TenzzaI128(ctypes.Structure):
    _fields_ = [
        ("lo", ctypes.c_uint64),
        ("hi", ctypes.c_int64),
    ]


class TenzzaExprInstr(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_uint8),
        ("dst_reg", ctypes.c_uint8),
        ("src0_reg", ctypes.c_uint8),
        ("src1_reg", ctypes.c_uint8),
        ("src2_reg", ctypes.c_uint8),
        ("result_type", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("aux_u8", ctypes.c_uint8),
        ("imm_i64", ctypes.c_int64),
        ("imm_u64", ctypes.c_uint64),
    ]


class TenzzaExprStringLit(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
    ]


class TenzzaExprProgramDesc(ctypes.Structure):
    _fields_ = [
        ("num_instructions", ctypes.c_uint16),
        ("output_reg", ctypes.c_uint8),
        ("output_dtype", ctypes.c_uint8),
        ("num_inputs", ctypes.c_uint8),
        ("max_live_regs", ctypes.c_uint8),
        ("num_string_lits", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("string_pool_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("string_lits", TenzzaExprStringLit * 16),
        ("string_pool", ctypes.c_uint8 * 256),
        ("instructions", TenzzaExprInstr * 64),
    ]


class TenzzaExprLiftSpec(ctypes.Structure):
    _fields_ = [
        ("lift_kind", ctypes.c_int32),
        ("seg_has_null", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("coeff_a", ctypes.c_double),
        ("coeff_b", ctypes.c_double),
        ("coeff_c", ctypes.c_double),
        ("d_rle_run_lengths", ctypes.c_void_p),
        ("num_runs", ctypes.c_uint64),
    ]


assert ctypes.sizeof(TenzzaColumnView) == 160
assert ctypes.sizeof(TenzzaExprInstr) == 24
assert ctypes.sizeof(TenzzaExprProgramDesc) <= 2048
assert ctypes.sizeof(TenzzaExprLiftSpec) == 48


def _f64_to_i64_bits(val: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(val)))[0]


from tests.c_abi.engine_mem import EngineGpuMemory as GpuRuntime

def _pack_valid_bits(valid_bools: np.ndarray) -> np.ndarray:
    n = len(valid_bools)
    num_words = (n + 63) // 64
    if num_words == 0:
        return np.zeros(0, dtype=np.uint64)
    padded = np.zeros(num_words * 64, dtype=np.uint8)
    padded[:n] = valid_bools.astype(np.uint8)
    bits = np.packbits(padded, bitorder="little")
    return bits.view(np.uint64)


def _unpack_valid_bits(words: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    return bits[:n].astype(np.bool_)


def _make_col_view(
    *,
    dtype: int,
    row_count: int,
    data: int | None = None,
    valid_bits: int | None = None,
    has_nulls: int = 0,
    storage_kind: int = TENZZA_STORAGE_FLAT,
) -> TenzzaColumnView:
    v = TenzzaColumnView()
    v.d_data = data
    v.d_valid_bits = valid_bits
    v.row_count = row_count
    v.dtype = dtype
    v.storage_kind = storage_kind
    v.has_nulls = has_nulls
    return v


def _build_program(
    instrs: list[TenzzaExprInstr],
    *,
    output_reg: int,
    output_dtype: int,
    num_inputs: int,
    collation_is_non_binary: int = 0,
    flags: int = 0,
) -> TenzzaExprProgramDesc:
    prog = TenzzaExprProgramDesc()
    prog.num_instructions = len(instrs)
    prog.output_reg = output_reg
    prog.output_dtype = output_dtype
    prog.num_inputs = num_inputs
    prog.max_live_regs = 16
    prog.collation_is_non_binary = collation_is_non_binary
    prog.flags = flags
    for idx, ins in enumerate(instrs):
        prog.instructions[idx] = ins
    return prog


@pytest.fixture(scope="module")
def expr_lib():
    if not ENGINE_LIB.is_file():
        pytest.skip(f"libtenzza_engine.so not built at {ENGINE_LIB}")
    lib = ctypes.CDLL(str(ENGINE_LIB))

    lib.tenzza_expr_abi_version.argtypes = []
    lib.tenzza_expr_abi_version.restype = ctypes.c_uint32

    lib.tenzza_expr_eval_lift.argtypes = [
        ctypes.POINTER(TenzzaExprProgramDesc),
        ctypes.POINTER(TenzzaExprLiftSpec),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_uint32,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.tenzza_expr_eval_lift.restype = ctypes.c_int32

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

    return lib


@pytest.fixture()
def gpu(expr_lib):
    rt = GpuRuntime(expr_lib)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


# ===========================================================================
# 0. ABI & Zero-LibTorch Subprocess Isolation
# ===========================================================================


def test_abi_version_and_zero_libtorch_isolation(expr_lib):
    assert expr_lib.tenzza_expr_abi_version() == 1
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(ENGINE_LIB)!r}); "
        "lib.tenzza_expr_abi_version.restype = ctypes.c_uint32; "
        "assert lib.tenzza_expr_abi_version() == 1; "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtorch_cpu.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtenzza_engine.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


# ===========================================================================
# 1. E1 Lift: TENZZA_LIFT_LINEAR_SUM
# ===========================================================================


@pytest.mark.parametrize(
    "col_dtype,np_dtype",
    [
        (TENZZA_DTYPE_F64, np.float64),
        (TENZZA_DTYPE_F32, np.float32),
        (TENZZA_DTYPE_I64, np.int64),
        (TENZZA_DTYPE_I32, np.int32),
        (TENZZA_DTYPE_I16, np.int16),
        (TENZZA_DTYPE_I8, np.int8),
    ],
)
def test_e1_linear_sum_single_col(expr_lib, gpu, col_dtype, np_dtype):
    rng = np.random.default_rng(100 + col_dtype)
    for n in (0, 1, 63, 64, 65, 100_003):
        if np.issubdtype(np_dtype, np.floating):
            x = rng.uniform(-50.0, 50.0, size=n).astype(np_dtype)
        else:
            x = rng.integers(-60, 60, size=n, dtype=np_dtype)
        valid = rng.random(n) > 0.15
        d_x = gpu.upload(x)
        d_vx = gpu.upload(_pack_valid_bits(valid)) if n > 0 else 0

        col = _make_col_view(
            dtype=col_dtype, row_count=n, data=d_x if n > 0 else None,
            valid_bits=d_vx if n > 0 else None, has_nulls=1 if n > 0 else 0,
        )
        spec = TenzzaExprLiftSpec(lift_kind=TENZZA_LIFT_LINEAR_SUM, coeff_a=2.5, coeff_b=0.0, coeff_c=-7.25)
        out_sum = ctypes.c_double(-1.0)
        rc = expr_lib.tenzza_expr_eval_lift(
            None, ctypes.byref(spec), ctypes.byref(col), 1, None, ctypes.byref(out_sum), 0
        )
        assert rc == TENZZA_EXPR_OK
        expected = float(np.sum(2.5 * x[valid].astype(np.float64) - 7.25)) if n > 0 else 0.0
        assert math.isclose(out_sum.value, expected, rel_tol=1e-9, abs_tol=1e-7), (
            f"n={n} dtype={col_dtype}: got {out_sum.value}, want {expected}"
        )


def test_e1_linear_sum_two_col_validity_intersection(expr_lib, gpu):
    rng = np.random.default_rng(2026)
    n = 120_007
    x = rng.uniform(-100.0, 100.0, size=n).astype(np.float64)
    y = rng.integers(-500, 500, size=n, dtype=np.int32)
    vx = rng.random(n) > 0.2
    vy = rng.random(n) > 0.25
    # Ensure all 4 validity combinations appear
    vx[:4] = [True, True, False, False]
    vy[:4] = [True, False, True, False]

    d_x = gpu.upload(x)
    d_y = gpu.upload(y)
    d_vx = gpu.upload(_pack_valid_bits(vx))
    d_vy = gpu.upload(_pack_valid_bits(vy))

    cols = (TenzzaColumnView * 2)(
        _make_col_view(dtype=TENZZA_DTYPE_F64, row_count=n, data=d_x, valid_bits=d_vx, has_nulls=1),
        _make_col_view(dtype=TENZZA_DTYPE_I32, row_count=n, data=d_y, valid_bits=d_vy, has_nulls=1),
    )

    # Case 1: non-zero a, b, c
    spec = TenzzaExprLiftSpec(lift_kind=TENZZA_LIFT_LINEAR_SUM, coeff_a=1.75, coeff_b=-0.5, coeff_c=3.25)
    out_sum = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_lift(
        None, ctypes.byref(spec), cols, 2, None, ctypes.byref(out_sum), 0
    )
    assert rc == TENZZA_EXPR_OK
    both = vx & vy
    expected = float(np.sum(1.75 * x[both] - 0.5 * y[both].astype(np.float64) + 3.25))
    assert math.isclose(out_sum.value, expected, rel_tol=1e-10, abs_tol=1e-7)

    # Case 2: b == 0.0 must STILL intersect y's validity mask per SQL NULL propagation!
    spec_b0 = TenzzaExprLiftSpec(lift_kind=TENZZA_LIFT_LINEAR_SUM, coeff_a=1.0, coeff_b=0.0, coeff_c=10.0)
    out_b0 = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_lift(
        None, ctypes.byref(spec_b0), cols, 2, None, ctypes.byref(out_b0), 0
    )
    assert rc == TENZZA_EXPR_OK
    expected_b0 = float(np.sum(x[both] + 10.0))
    assert math.isclose(out_b0.value, expected_b0, rel_tol=1e-10, abs_tol=1e-7)


# ===========================================================================
# 2. E1 Lift: TENZZA_LIFT_RLE_EVAL (!seg_has_null gated!)
# ===========================================================================


def test_e1_rle_eval_non_null_and_rejects_seg_has_null(expr_lib, gpu):
    rng = np.random.default_rng(777)
    num_runs = 1_537
    run_vals = rng.integers(-50, 50, size=num_runs, dtype=np.int64)
    run_lens = rng.integers(1, 200, size=num_runs, dtype=np.uint32)

    d_vals = gpu.upload(run_vals)
    d_lens = gpu.upload(run_lens)
    d_out = gpu.alloc(num_runs * 8)

    in_col = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=num_runs, data=d_vals)
    out_col = _make_col_view(dtype=TENZZA_DTYPE_F64, row_count=num_runs, data=d_out)

    # 1. Affine RLE lift with seg_has_null = 0
    spec_ok = TenzzaExprLiftSpec(
        lift_kind=TENZZA_LIFT_RLE_EVAL,
        seg_has_null=0,
        coeff_a=3.5,
        coeff_b=0.0,
        coeff_c=1.25,
        d_rle_run_lengths=d_lens,
        num_runs=num_runs,
    )
    scalar_sum = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_lift(
        None, ctypes.byref(spec_ok), ctypes.byref(in_col), 1,
        ctypes.byref(out_col), ctypes.byref(scalar_sum), 0,
    )
    assert rc == TENZZA_EXPR_OK
    assert out_col.row_count == num_runs and out_col.has_nulls == 0
    expanded = np.repeat(run_vals.astype(np.float64), run_lens)
    expected_sum = float(np.sum(3.5 * expanded + 1.25))
    assert math.isclose(scalar_sum.value, expected_sum, rel_tol=1e-11, abs_tol=1e-7)
    got_runs = gpu.download(d_out, num_runs, np.float64)
    np.testing.assert_allclose(got_runs, (3.5 * run_vals + 1.25) * run_lens, rtol=1e-12, atol=1e-9)

    # 2. Bytecode program RLE lift: CASE WHEN x > 0 THEN x * 2 + 5 ELSE x - 3 END
    prog = _build_program(
        [
            TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=0, result_type=TENZZA_DTYPE_I64),
            TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=1, result_type=TENZZA_DTYPE_I64, imm_i64=0),
            TenzzaExprInstr(opcode=TENZZA_EOP_GREATER_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TENZZA_DTYPE_BOOL),
            TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=3, result_type=TENZZA_DTYPE_I64, imm_i64=2),
            TenzzaExprInstr(opcode=TENZZA_EOP_MULTIPLY, dst_reg=4, src0_reg=0, src1_reg=3, result_type=TENZZA_DTYPE_I64, flags=FLAG_CHECKED_OVF),
            TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=5, result_type=TENZZA_DTYPE_I64, imm_i64=5),
            TenzzaExprInstr(opcode=TENZZA_EOP_ADD, dst_reg=6, src0_reg=4, src1_reg=5, result_type=TENZZA_DTYPE_I64, flags=FLAG_CHECKED_OVF),
            TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=7, result_type=TENZZA_DTYPE_I64, imm_i64=3),
            TenzzaExprInstr(opcode=TENZZA_EOP_SUBTRACT, dst_reg=8, src0_reg=0, src1_reg=7, result_type=TENZZA_DTYPE_I64, flags=FLAG_CHECKED_OVF),
            TenzzaExprInstr(opcode=TENZZA_EOP_CASE_WHEN, dst_reg=9, src0_reg=2, src1_reg=6, src2_reg=8, result_type=TENZZA_DTYPE_I64),
        ],
        output_reg=9,
        output_dtype=TENZZA_DTYPE_I64,
        num_inputs=1,
    )
    prog_sum = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_lift(
        ctypes.byref(prog), ctypes.byref(spec_ok), ctypes.byref(in_col), 1,
        None, ctypes.byref(prog_sum), 0,
    )
    assert rc == TENZZA_EXPR_OK
    exp_rows = np.where(expanded > 0, expanded * 2 + 5, expanded - 3)
    assert math.isclose(prog_sum.value, float(np.sum(exp_rows)), rel_tol=1e-11, abs_tol=1e-7)

    # 3. NEGATIVE SAFETY GATE: seg_has_null = 1 MUST reject unsafe RLE shortcut!
    spec_nullable = TenzzaExprLiftSpec(
        lift_kind=TENZZA_LIFT_RLE_EVAL,
        seg_has_null=1,
        coeff_a=3.5,
        coeff_b=0.0,
        coeff_c=1.25,
        d_rle_run_lengths=d_lens,
        num_runs=num_runs,
    )
    sentinel_sum = ctypes.c_double(-999.0)
    rc_affine = expr_lib.tenzza_expr_eval_lift(
        None, ctypes.byref(spec_nullable), ctypes.byref(in_col), 1,
        None, ctypes.byref(sentinel_sum), 0,
    )
    assert rc_affine == TENZZA_EXPR_ERR_UNSUPPORTED
    assert sentinel_sum.value == -999.0

    rc_prog = expr_lib.tenzza_expr_eval_lift(
        ctypes.byref(prog), ctypes.byref(spec_nullable), ctypes.byref(in_col), 1,
        ctypes.byref(out_col), ctypes.byref(sentinel_sum), 0,
    )
    assert rc_prog == TENZZA_EXPR_ERR_UNSUPPORTED


# ===========================================================================
# 3. E1 Lift: TENZZA_LIFT_DICT_DOMAIN
# ===========================================================================


def test_e1_dict_domain_program_and_null_propagation(expr_lib, gpu):
    rng = np.random.default_rng(4242)
    u = 259  # unique dictionary entries (non-multiple of 64)
    n = 100_005

    dict_vals = rng.integers(-20, 20, size=u, dtype=np.int64)
    dict_vals[0] = 0   # triggers INT_DIV by 0 -> SQL NULL!
    dict_vals[1] = 10
    dict_valid = np.ones(u, dtype=np.bool_)
    dict_valid[2] = False  # NULL dictionary entry!

    codes = rng.integers(0, u, size=n, dtype=np.uint32)
    code_valid = rng.random(n) > 0.1
    # Inject U32 NULL sentinel 0xFFFFFFFF on rows 5 and 100
    codes[5] = 0xFFFFFFFF
    codes[100] = 0xFFFFFFFF
    code_valid[5] = True
    code_valid[100] = True
    # Force hits on dict entries 0 (div0->NULL), 1 (valid), 2 (dict NULL)
    codes[0:3] = [0, 1, 2]
    code_valid[0:3] = [True, True, True]

    # Program: (1000 // x) + 7  (using INT_DIV so x == 0 -> NULL per DuckDB 1.3.0!)
    prog = _build_program(
        [
            TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=0, result_type=TENZZA_DTYPE_I64),
            TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=1, result_type=TENZZA_DTYPE_I64, imm_i64=1000),
            TenzzaExprInstr(opcode=TENZZA_EOP_INT_DIV, dst_reg=2, src0_reg=1, src1_reg=0, result_type=TENZZA_DTYPE_I64),
            TenzzaExprInstr(opcode=TENZZA_EOP_CONSTANT, dst_reg=3, result_type=TENZZA_DTYPE_I64, imm_i64=7),
            TenzzaExprInstr(opcode=TENZZA_EOP_ADD, dst_reg=4, src0_reg=2, src1_reg=3, result_type=TENZZA_DTYPE_I64, flags=FLAG_CHECKED_OVF),
        ],
        output_reg=4,
        output_dtype=TENZZA_DTYPE_I64,
        num_inputs=1,
    )

    d_dict = gpu.upload(dict_vals)
    d_dv = gpu.upload(_pack_valid_bits(dict_valid))
    d_codes = gpu.upload(codes)
    d_cv = gpu.upload(_pack_valid_bits(code_valid))
    d_out = gpu.alloc(n * 8)
    num_words = (n + 63) // 64
    d_ov = gpu.alloc(num_words * 8)

    inputs = (TenzzaColumnView * 2)(
        _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=u, data=d_dict, valid_bits=d_dv, has_nulls=1),
        _make_col_view(dtype=TENZZA_DTYPE_U32, row_count=n, data=d_codes, valid_bits=d_cv, has_nulls=1),
    )
    dst = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_out, valid_bits=d_ov)
    spec = TenzzaExprLiftSpec(lift_kind=TENZZA_LIFT_DICT_DOMAIN)
    got_sum = ctypes.c_double(0.0)

    rc = expr_lib.tenzza_expr_eval_lift(
        ctypes.byref(prog), ctypes.byref(spec), inputs, 2,
        ctypes.byref(dst), ctypes.byref(got_sum), 0,
    )
    assert rc == TENZZA_EXPR_OK
    assert dst.row_count == n and dst.has_nulls == 1

    got_vals = gpu.download(d_out, n, np.int64)
    got_valid = _unpack_valid_bits(gpu.download(d_ov, num_words, np.uint64), n)

    # Compute exact reference in Python (C truncation division toward zero matching DuckDB)
    ref_dict_valid = dict_valid & (dict_vals != 0)
    ref_dict_out = np.zeros(u, dtype=np.int64)
    for idx in range(u):
        if ref_dict_valid[idx]:
            ref_dict_out[idx] = int(math.trunc(1000 / int(dict_vals[idx]))) + 7

    safe_codes = np.where(codes == 0xFFFFFFFF, 0, codes)
    ref_valid = code_valid & (codes != 0xFFFFFFFF) & ref_dict_valid[safe_codes]
    ref_vals = np.where(ref_valid, ref_dict_out[safe_codes], 0)

    np.testing.assert_array_equal(got_valid, ref_valid)
    np.testing.assert_array_equal(got_vals[ref_valid], ref_vals[ref_valid])
    assert math.isclose(got_sum.value, float(np.sum(ref_vals[ref_valid], dtype=np.int64)), rel_tol=1e-11, abs_tol=1e-6)

    # Non-binary collation must fail closed
    prog_nb = _build_program(
        [TenzzaExprInstr(opcode=TENZZA_EOP_COLUMN, dst_reg=0, src0_reg=0, result_type=TENZZA_DTYPE_I64)],
        output_reg=0, output_dtype=TENZZA_DTYPE_I64, num_inputs=1, collation_is_non_binary=1,
    )
    assert expr_lib.tenzza_expr_eval_lift(
        ctypes.byref(prog_nb), ctypes.byref(spec), inputs, 2, ctypes.byref(dst), None, 0
    ) == TENZZA_EXPR_ERR_NON_BINARY_COLLATION

    # Out-of-bounds code must fail closed with INVALID_ARG
    bad_codes = np.array([0, u + 5], dtype=np.uint32)
    d_bad = gpu.upload(bad_codes)
    bad_in = (TenzzaColumnView * 2)(
        _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=u, data=d_dict),
        _make_col_view(dtype=TENZZA_DTYPE_U32, row_count=2, data=d_bad),
    )
    bad_dst = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=2, data=gpu.alloc(16))
    assert expr_lib.tenzza_expr_eval_lift(
        ctypes.byref(prog), ctypes.byref(spec), bad_in, 2, ctypes.byref(bad_dst), None, 0
    ) == TENZZA_EXPR_ERR_INVALID_ARG


# ===========================================================================
# 4. E2 TileLang AOT: TENZZA_AOT_CONDITIONAL_AFFINE_SUM
# ===========================================================================


def test_e2_aot_conditional_affine_sum(expr_lib, gpu):
    rng = np.random.default_rng(31415)
    n = 110_011
    cond = (rng.random(n) > 0.45).astype(np.uint8)
    x = rng.uniform(-250.0, 250.0, size=n).astype(np.float64)
    c_valid = rng.random(n) > 0.1
    x_valid = rng.random(n) > 0.15
    # Explicitly test all 4 NULL / truth combinations at front:
    # row 0: cond=TRUE, x=valid -> a*x+b (valid)
    # row 1: cond=TRUE, x=NULL  -> NULL!
    # row 2: cond=FALSE, x=NULL -> 0.0 (valid!)
    # row 3: cond=NULL, x=NULL  -> 0.0 (valid!)
    cond[:4] = [1, 1, 0, 1]
    c_valid[:4] = [True, True, True, False]
    x_valid[:4] = [True, False, False, False]

    a, b = 1.85, -12.5
    d_cond = gpu.upload(cond)
    d_x = gpu.upload(x)
    d_cv = gpu.upload(_pack_valid_bits(c_valid))
    d_xv = gpu.upload(_pack_valid_bits(x_valid))
    d_out = gpu.alloc(n * 8)
    nw = (n + 63) // 64
    d_ov = gpu.alloc(nw * 8)

    inputs = (TenzzaColumnView * 2)(
        _make_col_view(dtype=TENZZA_DTYPE_BOOL, row_count=n, data=d_cond, valid_bits=d_cv, has_nulls=1),
        _make_col_view(dtype=TENZZA_DTYPE_F64, row_count=n, data=d_x, valid_bits=d_xv, has_nulls=1),
    )

    # 1. Pure fused reduction (dst_out = None, zero materialized intermediate)
    sum_only = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_CONDITIONAL_AFFINE_SUM, inputs, 2,
        _f64_to_i64_bits(a), _f64_to_i64_bits(b),
        None, ctypes.byref(sum_only), 0,
    )
    assert rc == TENZZA_EXPR_OK

    cond_true = c_valid & (cond != 0)
    ref_valid = (~cond_true) | x_valid
    ref_vals = np.where(cond_true & x_valid, a * x + b, 0.0)
    ref_sum = float(np.sum(ref_vals[ref_valid]))
    assert math.isclose(sum_only.value, ref_sum, rel_tol=1e-10, abs_tol=1e-6)

    # 2. Fused eval + reduction with dst_out and per-row validity bitmask
    dst = _make_col_view(dtype=TENZZA_DTYPE_F64, row_count=n, data=d_out, valid_bits=d_ov)
    sum_mat = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_CONDITIONAL_AFFINE_SUM, inputs, 2,
        _f64_to_i64_bits(a), _f64_to_i64_bits(b),
        ctypes.byref(dst), ctypes.byref(sum_mat), 0,
    )
    assert rc == TENZZA_EXPR_OK
    assert dst.row_count == n and dst.has_nulls == 1
    assert math.isclose(sum_mat.value, ref_sum, rel_tol=1e-10, abs_tol=1e-6)

    got_vals = gpu.download(d_out, n, np.float64)
    got_valid = _unpack_valid_bits(gpu.download(d_ov, nw, np.uint64), n)
    np.testing.assert_array_equal(got_valid, ref_valid)
    np.testing.assert_allclose(got_vals[ref_valid], ref_vals[ref_valid], rtol=1e-12, atol=1e-12)
    assert bool(got_valid[0]) and not bool(got_valid[1]) and bool(got_valid[2]) and bool(got_valid[3])


# ===========================================================================
# 5. E2 TileLang AOT: TENZZA_AOT_TEMPORAL_EXTRACT_YEAR (DuckDB 1.3.0 parity)
# ===========================================================================


def test_e2_aot_temporal_extract_year_duckdb_parity(expr_lib, gpu):
    con = duckdb.connect(":memory:", config={"threads": "4"})
    # Edge timestamps: pre-1970, leap years, non-leap centuries, epoch boundaries, far future
    ts_literals = [
        "1600-02-29 23:59:59.999999",
        "1900-02-28 23:59:59.999999",
        "1900-03-01 00:00:00.000000",
        "1968-02-29 12:34:56.789012",
        "1969-01-01 00:00:00.000000",
        "1969-12-31 00:00:00.000000",
        "1969-12-31 23:59:59.999999",
        "1970-01-01 00:00:00.000000",
        "1970-01-01 00:00:00.000001",
        "1996-02-29 00:00:00.000000",
        "2000-02-29 23:59:59.999999",
        "2000-03-01 00:00:00.000000",
        "2024-02-29 15:30:45.123456",
        "2024-12-31 23:59:59.999999",
        "2100-03-01 00:00:00.000000",
        "2400-02-29 06:00:00.000000",
    ]
    rows = con.execute(
        "SELECT epoch_us(ts::TIMESTAMP), extract(year FROM ts::TIMESTAMP)::BIGINT, "
        "datediff('day', DATE '1970-01-01', ts::DATE)::INTEGER "
        f"FROM (VALUES {', '.join(f'({s!r})' for s in ts_literals)}) t(ts)"
    ).fetchall()
    edge_ts = np.array([r[0] for r in rows], dtype=np.int64)
    edge_yr = np.array([r[1] for r in rows], dtype=np.int64)
    edge_days = np.array([r[2] for r in rows], dtype=np.int32)

    # Append 20,000 random timestamps spanning 1900..2200
    rng = np.random.default_rng(1970)
    rand_ts = rng.integers(-2_208_988_800_000_000, 7_258_118_400_000_000, size=20_000, dtype=np.int64)
    all_ts = np.concatenate([edge_ts, rand_ts])
    n = len(all_ts)
    con.register("ts_tbl", {"us": all_ts})
    ref_yr = con.execute(
        "SELECT extract(year FROM make_timestamp(us))::BIGINT AS yr FROM ts_tbl"
    ).fetchnumpy()["yr"]
    np.testing.assert_array_equal(ref_yr[: len(edge_yr)], edge_yr)

    valid = rng.random(n) > 0.08
    valid[: len(edge_ts)] = True
    nw = (n + 63) // 64
    d_ts = gpu.upload(all_ts)
    d_vb = gpu.upload(_pack_valid_bits(valid))
    d_out = gpu.alloc(n * 8)
    d_ov = gpu.alloc(nw * 8)

    in_ts = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_ts, valid_bits=d_vb, has_nulls=1)
    dst_ts = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_out, valid_bits=d_ov)
    yr_sum = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_TEMPORAL_EXTRACT_YEAR, ctypes.byref(in_ts), 1, 0, 0,
        ctypes.byref(dst_ts), ctypes.byref(yr_sum), 0,
    )
    assert rc == TENZZA_EXPR_OK
    assert dst_ts.row_count == n and dst_ts.has_nulls == 1
    got_yr = gpu.download(d_out, n, np.int64)
    got_v = _unpack_valid_bits(gpu.download(d_ov, nw, np.uint64), n)
    np.testing.assert_array_equal(got_v, valid)
    np.testing.assert_array_equal(got_yr[valid], ref_yr[valid])
    assert math.isclose(yr_sum.value, float(np.sum(ref_yr[valid])), rel_tol=1e-12)

    # Also test DATE (int32 days since 1970-01-01) -> INT32 output
    d_days = gpu.upload(edge_days)
    d_day_out = gpu.alloc(len(edge_days) * 4)
    in_d = _make_col_view(dtype=TENZZA_DTYPE_I32, row_count=len(edge_days), data=d_days)
    dst_d = _make_col_view(dtype=TENZZA_DTYPE_I32, row_count=len(edge_days), data=d_day_out)
    rc = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_TEMPORAL_EXTRACT_YEAR, ctypes.byref(in_d), 1, 0, 0,
        ctypes.byref(dst_d), None, 0,
    )
    assert rc == TENZZA_EXPR_OK
    np.testing.assert_array_equal(gpu.download(d_day_out, len(edge_days), np.int32), edge_yr.astype(np.int32))


# ===========================================================================
# 6. E2 TileLang AOT: TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN (incl. negative TS!)
# ===========================================================================


def test_e2_aot_temporal_date_trunc_min_duckdb_parity(expr_lib, gpu):
    con = duckdb.connect(":memory:", config={"threads": "4"})
    edge_ts = np.array(
        [
            -2_208_988_799_999_999,  # 1900-01-01 00:00:00.000001
            -315_619_140_000_001,    # negative non-boundary
            -120_000_001,
            -120_000_000,
            -60_000_001,
            -60_000_000,
            -59_999_999,
            -1,
            0,
            1,
            59_999_999,
            60_000_000,
            60_000_001,
            1_709_221_845_123_456,   # 2024-02-29 15:50:45.123456
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(60_000_000)
    rand_ts = rng.integers(-2_208_988_800_000_000, 4_102_444_800_000_000, size=65_537, dtype=np.int64)
    all_ts = np.concatenate([edge_ts, rand_ts])
    n = len(all_ts)

    con.register("dt_tbl", {"us": all_ts})
    ref_trunc = con.execute(
        "SELECT epoch_us(date_trunc('minute', make_timestamp(us))) AS tr FROM dt_tbl"
    ).fetchnumpy()["tr"]

    valid = rng.random(n) > 0.1
    valid[: len(edge_ts)] = True
    nw = (n + 63) // 64
    d_ts = gpu.upload(all_ts)
    d_vb = gpu.upload(_pack_valid_bits(valid))
    d_out = gpu.alloc(n * 8)
    d_ov = gpu.alloc(nw * 8)

    in_col = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_ts, valid_bits=d_vb, has_nulls=1)
    dst_col = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_out, valid_bits=d_ov)
    rc = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN, ctypes.byref(in_col), 1, 0, 0,
        ctypes.byref(dst_col), None, 0,
    )
    assert rc == TENZZA_EXPR_OK
    assert dst_col.row_count == n and dst_col.has_nulls == 1

    got_trunc = gpu.download(d_out, n, np.int64)
    got_v = _unpack_valid_bits(gpu.download(d_ov, nw, np.uint64), n)
    np.testing.assert_array_equal(got_v, valid)
    np.testing.assert_array_equal(got_trunc[valid], ref_trunc[valid])
    # Explicitly confirm negative boundary -1 -> -60_000_000 and -60_000_001 -> -120_000_000
    assert int(got_trunc[7]) == -60_000_000
    assert int(got_trunc[5]) == -60_000_000
    assert int(got_trunc[4]) == -120_000_000


# ===========================================================================
# 7. E2 TileLang AOT: TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE (incl. overflow!)
# ===========================================================================


def test_e2_aot_decimal_discount_revenue_and_overflow(expr_lib, gpu):
    rng = np.random.default_rng(98765)
    n = 80_003
    scale = 100  # DECIMAL(..., 2): 1.00 = 100
    price = rng.integers(-500_000, 1_500_000, size=n, dtype=np.int64)
    discount = rng.integers(0, 25, size=n, dtype=np.int64)
    pv = rng.random(n) > 0.1
    dv = rng.random(n) > 0.12

    d_p = gpu.upload(price)
    d_d = gpu.upload(discount)
    d_pv = gpu.upload(_pack_valid_bits(pv))
    d_dv = gpu.upload(_pack_valid_bits(dv))
    d_out_rows = gpu.alloc(n * 8)
    nw = (n + 63) // 64
    d_ov = gpu.alloc(nw * 8)
    d_out128 = gpu.alloc(16)

    inputs = (TenzzaColumnView * 2)(
        _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_p, valid_bits=d_pv, has_nulls=1),
        _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_d, valid_bits=d_dv, has_nulls=1),
    )

    both = pv & dv
    ref_prods = price * (scale - discount)
    ref_sum_int = sum(int(v) for v in ref_prods[both])

    # 1. Per-row I64 output + scalar sum
    dst_rows = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_out_rows, valid_bits=d_ov)
    got_sum = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE, inputs, 2, scale, 0,
        ctypes.byref(dst_rows), ctypes.byref(got_sum), 0,
    )
    assert rc == TENZZA_EXPR_OK
    assert dst_rows.row_count == n and dst_rows.has_nulls == 1
    np.testing.assert_array_equal(_unpack_valid_bits(gpu.download(d_ov, nw, np.uint64), n), both)
    np.testing.assert_array_equal(gpu.download(d_out_rows, n, np.int64)[both], ref_prods[both])
    assert math.isclose(got_sum.value, float(ref_sum_int), rel_tol=1e-12)

    # 2. Exact 128-bit sum exceeding INT64_MAX (zero overflow because each prod fits I64, sum fits I128!)
    n_big = 2_000
    big_p = np.full(n_big, 10**15, dtype=np.int64)
    big_d = np.zeros(n_big, dtype=np.int64)
    big_scale = 1_000  # prod = 10^18 < INT64_MAX, total sum = 2 * 10^21 > INT64_MAX!
    in_big = (TenzzaColumnView * 2)(
        _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n_big, data=gpu.upload(big_p)),
        _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n_big, data=gpu.upload(big_d)),
    )
    dst_128 = _make_col_view(dtype=TENZZA_DTYPE_I128, row_count=1, data=d_out128)
    big_sum_f64 = ctypes.c_double(0.0)
    rc = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE, in_big, 2, big_scale, 38,
        ctypes.byref(dst_128), ctypes.byref(big_sum_f64), 0,
    )
    assert rc == TENZZA_EXPR_OK
    i128_res = gpu.download_struct(d_out128, TenzzaI128)
    got_exact = (int(i128_res.hi) << 64) + int(i128_res.lo)
    assert got_exact == n_big * (10**18)
    assert math.isclose(big_sum_f64.value, float(got_exact), rel_tol=1e-12)

    # 3. Overflow check: declared DECIMAL width exceeded -> TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE
    rc_width = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE, in_big, 2, big_scale, 21,  # 2*10^21 >= 10^21!
        None, ctypes.byref(big_sum_f64), 0,
    )
    assert rc_width == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE

    # 4. Overflow check: multiplication overflow price * (scale - discount) > INT64_MAX
    i64_max = (1 << 63) - 1
    i64_min = -(1 << 63)
    for p_arr, d_arr, sc in [
        (np.array([i64_max // 2], dtype=np.int64), np.array([0], dtype=np.int64), 100),  # mul ovf
        (np.array([i64_min], dtype=np.int64), np.array([1], dtype=np.int64), 0),         # INT64_MIN * -1
        (np.array([1], dtype=np.int64), np.array([-1], dtype=np.int64), i64_max),        # sub ovf: MAX - (-1)
        (np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), i64_min),         # sub ovf: MIN - 1
    ]:
        in_ovf = (TenzzaColumnView * 2)(
            _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=1, data=gpu.upload(p_arr)),
            _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=1, data=gpu.upload(d_arr)),
        )
        out_s = ctypes.c_double(0.0)
        rc_ovf = expr_lib.tenzza_expr_eval_aot(
            TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE, in_ovf, 2, sc, 0,
            None, ctypes.byref(out_s), 0,
        )
        assert rc_ovf == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE, f"Expected overflow for p={p_arr}, d={d_arr}, sc={sc}"

    # 5. NULL row containing overflowing raw values MUST NOT trigger overflow!
    p_null_ovf = np.array([i64_max, 500], dtype=np.int64)
    d_null_ovf = np.array([0, 10], dtype=np.int64)
    v_null_ovf = np.array([False, True], dtype=np.bool_)
    in_masked = (TenzzaColumnView * 2)(
        _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=2, data=gpu.upload(p_null_ovf), valid_bits=gpu.upload(_pack_valid_bits(v_null_ovf)), has_nulls=1),
        _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=2, data=gpu.upload(d_null_ovf)),
    )
    masked_sum = ctypes.c_double(0.0)
    rc_masked = expr_lib.tenzza_expr_eval_aot(
        TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE, in_masked, 2, 100, 0,
        None, ctypes.byref(masked_sum), 0,
    )
    assert rc_masked == TENZZA_EXPR_OK
    assert masked_sum.value == float(500 * 90)


# ===========================================================================
# 8. Invalid Arguments / Fail-Closed Checks
# ===========================================================================


def test_e1_e2_fail_closed_invalid_args(expr_lib, gpu):
    d_buf = gpu.alloc(64)
    v_i64 = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=2, data=d_buf)
    v_nonflat = _make_col_view(
        dtype=TENZZA_DTYPE_I64, row_count=2, data=d_buf, storage_kind=TENZZA_STORAGE_FIXED_COMP_REF
    )
    spec_lin = TenzzaExprLiftSpec(lift_kind=TENZZA_LIFT_LINEAR_SUM, coeff_a=1.0)
    spec_bad = TenzzaExprLiftSpec(lift_kind=99)
    out_s = ctypes.c_double(0.0)

    assert expr_lib.tenzza_expr_eval_lift(None, None, ctypes.byref(v_i64), 1, None, ctypes.byref(out_s), 0) == TENZZA_EXPR_ERR_INVALID_ARG
    assert expr_lib.tenzza_expr_eval_lift(None, ctypes.byref(spec_bad), ctypes.byref(v_i64), 1, None, ctypes.byref(out_s), 0) == TENZZA_EXPR_ERR_UNSUPPORTED
    assert expr_lib.tenzza_expr_eval_lift(None, ctypes.byref(spec_lin), ctypes.byref(v_nonflat), 1, None, ctypes.byref(out_s), 0) == TENZZA_EXPR_ERR_UNSUPPORTED
    assert expr_lib.tenzza_expr_eval_lift(None, ctypes.byref(spec_lin), ctypes.byref(v_i64), 1, None, ctypes.byref(out_s), -1) == TENZZA_EXPR_ERR_INVALID_ARG
    assert expr_lib.tenzza_expr_eval_lift(None, ctypes.byref(spec_lin), ctypes.byref(v_i64), 1, None, ctypes.byref(out_s), 999) == TENZZA_EXPR_ERR_INVALID_ARG

    assert expr_lib.tenzza_expr_eval_aot(99, ctypes.byref(v_i64), 1, 0, 0, None, ctypes.byref(out_s), 0) == TENZZA_EXPR_ERR_UNSUPPORTED
    assert expr_lib.tenzza_expr_eval_aot(TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN, ctypes.byref(v_i64), 1, 0, 0, None, ctypes.byref(out_s), 0) == TENZZA_EXPR_ERR_INVALID_ARG
    assert expr_lib.tenzza_expr_eval_aot(TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE, ctypes.byref(v_i64), 1, 100, 0, None, ctypes.byref(out_s), 0) == TENZZA_EXPR_ERR_INVALID_ARG
    assert expr_lib.tenzza_expr_eval_aot(TENZZA_AOT_CONDITIONAL_AFFINE_SUM, ctypes.byref(v_i64), 1, 0, 0, None, ctypes.byref(out_s), -1) == TENZZA_EXPR_ERR_INVALID_ARG
