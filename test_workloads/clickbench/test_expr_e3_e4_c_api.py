# SPDX-License-Identifier: Apache-2.0
"""Pure-ctypes zero-LibTorch tests for GPU Expr Engine E3 (Bytecode VM) & E4 (Micro-Tile)."""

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
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# TqexExprStatus
TQEX_EXPR_OK = 0
TQEX_EXPR_ERR_INVALID_ARG = -1
TQEX_EXPR_ERR_UNSUPPORTED = -2
TQEX_EXPR_ERR_DEVICE_ALLOC = -3
TQEX_EXPR_ERR_KERNEL_LAUNCH = -4
TQEX_EXPR_OVERFLOW_OUT_OF_RANGE = -5
TQEX_EXPR_ERR_PROGRAM_TOO_LARGE = -6
TQEX_EXPR_ERR_NON_BINARY_COLLATION = -7

# TqexTcrDType
TQEX_TCR_I8 = 0
TQEX_TCR_I16 = 1
TQEX_TCR_I32 = 2
TQEX_TCR_I64 = 3
TQEX_TCR_U8 = 4
TQEX_TCR_U16 = 5
TQEX_TCR_U32 = 6
TQEX_TCR_U64 = 7
TQEX_TCR_F32 = 8
TQEX_TCR_F64 = 9
TQEX_TCR_BOOL = 10
TQEX_TCR_VARCHAR = 11
TQEX_TCR_I128 = 12

TQEX_TCR_STORAGE_FLAT = 0

# TqexExprOp
TQEX_EOP_COLUMN = 1
TQEX_EOP_CONSTANT = 2
TQEX_EOP_ADD = 3
TQEX_EOP_SUBTRACT = 4
TQEX_EOP_MULTIPLY = 5
TQEX_EOP_DIVIDE = 6
TQEX_EOP_EQUAL = 7
TQEX_EOP_NOT_EQUAL = 8
TQEX_EOP_LESS_THAN = 9
TQEX_EOP_LESS_THAN_OR_EQUAL = 10
TQEX_EOP_GREATER_THAN = 11
TQEX_EOP_GREATER_THAN_OR_EQUAL = 12
TQEX_EOP_AND = 13
TQEX_EOP_OR = 14
TQEX_EOP_NOT = 15
TQEX_EOP_CAST = 16
TQEX_EOP_CASE_WHEN = 17
TQEX_EOP_EXTRACT_YEAR = 18
TQEX_EOP_DATE_TRUNC_MINUTE = 19
TQEX_EOP_EXTRACT_MINUTE = 20
TQEX_EOP_DECIMAL_ADD = 21
TQEX_EOP_DECIMAL_SUBTRACT = 22
TQEX_EOP_DECIMAL_MULTIPLY = 23
TQEX_EOP_REFERENCE = 24
TQEX_EOP_COALESCE = 25
TQEX_EOP_NULLIF = 26
TQEX_EOP_INT_DIV = 27
TQEX_EOP_MOD = 28
TQEX_EOP_DECIMAL128_ADD = 29
TQEX_EOP_DECIMAL128_SUB = 30
TQEX_EOP_DECIMAL128_MUL = 31
TQEX_EOP_STRING_SLICE_LIT = 32
TQEX_EOP_STRING_PRED_REF = 33
TQEX_EOP_STRING_SUBSTR = 34
TQEX_EOP_IS_NULL = 35
TQEX_EOP_IS_NOT_NULL = 36
TQEX_EOP_NEG = 37
TQEX_EOP_ABS = 38

FLAG_CONST_NULL = 1
FLAG_CHECKED = 2
FLAG_UTF8 = 4

PROG_FLAG_INT128 = 1
PROG_FLAG_VARCHAR = 2

MEMCPY_H2D = 1
MEMCPY_D2H = 2


class TqexTcrColumnView(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("lengths", ctypes.c_void_p),
        ("valid_bits", ctypes.c_void_p),
        ("row_count", ctypes.c_uint64),
        ("byte_count", ctypes.c_uint64),
        ("dtype", ctypes.c_int32),
        ("storage_kind", ctypes.c_int32),
        ("has_nulls", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("ref_table_hash", ctypes.c_uint64),
        ("ref_table_rows", ctypes.c_uint64),
        ("ref_col_idx", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint32),
    ]


class TqexExprInstr(ctypes.Structure):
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


class TqexExprStringLit(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
    ]


class TqexExprProgramDesc(ctypes.Structure):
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
        ("string_lits", TqexExprStringLit * 16),
        ("string_pool", ctypes.c_uint8 * 256),
        ("instructions", TqexExprInstr * 64),
    ]


assert ctypes.sizeof(TqexTcrColumnView) == 88
assert ctypes.sizeof(TqexExprInstr) == 24
assert ctypes.sizeof(TqexExprStringLit) == 4
assert ctypes.sizeof(TqexExprProgramDesc) == 1872


def _find_loaded_gpu_runtime() -> tuple[ctypes.CDLL, str]:
    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    for line in maps_text.splitlines():
        cols = line.split(maxsplit=5)
        if len(cols) < 6:
            continue
        mapped_path = cols[5].strip()
        if "libcudart.so" in mapped_path and Path(mapped_path).is_file():
            return ctypes.CDLL(mapped_path), "cuda"
        if "libamdhip64.so" in mapped_path and Path(mapped_path).is_file():
            return ctypes.CDLL(mapped_path), "hip"
    for cand in (
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
        "/usr/local/cuda/lib64/libcudart.so",
    ):
        try:
            return ctypes.CDLL(cand), "cuda"
        except OSError:
            continue
    for cand in ("libamdhip64.so",):
        try:
            return ctypes.CDLL(cand), "hip"
        except OSError:
            continue
    raise RuntimeError("Could not locate GPU runtime library (libcudart or libamdhip64)")


class GpuRuntime:
    """Minimal zero-LibTorch GPU memory helper backed by libcudart / libamdhip64."""

    def __init__(self, rt_lib: ctypes.CDLL, backend: str) -> None:
        self.lib = rt_lib
        self.backend = backend
        prefix = "hip" if backend == "hip" else "cuda"

        self._malloc = getattr(rt_lib, f"{prefix}Malloc")
        self._malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self._malloc.restype = ctypes.c_int

        self._free = getattr(rt_lib, f"{prefix}Free")
        self._free.argtypes = [ctypes.c_void_p]
        self._free.restype = ctypes.c_int

        self._memcpy = getattr(rt_lib, f"{prefix}Memcpy")
        self._memcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self._memcpy.restype = ctypes.c_int

        self._memset = getattr(rt_lib, f"{prefix}Memset")
        self._memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self._memset.restype = ctypes.c_int

        self._get_device_count = getattr(rt_lib, f"{prefix}GetDeviceCount")
        self._get_device_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self._get_device_count.restype = ctypes.c_int

        self._sync = getattr(rt_lib, f"{prefix}DeviceSynchronize")
        self._sync.argtypes = []
        self._sync.restype = ctypes.c_int

        self._ptrs: list[int] = []

    def device_count(self) -> int:
        cnt = ctypes.c_int(0)
        rc = self._get_device_count(ctypes.byref(cnt))
        return cnt.value if rc == 0 else 0

    def alloc(self, nbytes: int, fill_byte: int | None = None) -> int:
        alloc_size = max(1, int(nbytes))
        ptr = ctypes.c_void_p(0)
        rc = self._malloc(ctypes.byref(ptr), alloc_size)
        assert rc == 0, f"GPU malloc({alloc_size}) failed with rc={rc}"
        addr = int(ptr.value)
        self._ptrs.append(addr)
        if fill_byte is not None:
            rc = self._memset(ctypes.c_void_p(addr), int(fill_byte), alloc_size)
            assert rc == 0, f"GPU memset failed with rc={rc}"
        return addr

    def upload(self, arr: np.ndarray) -> int:
        contig = np.ascontiguousarray(arr)
        nbytes = int(contig.nbytes)
        addr = self.alloc(max(1, nbytes))
        if nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(addr),
                ctypes.c_void_p(int(contig.ctypes.data)),
                nbytes,
                MEMCPY_H2D,
            )
            assert rc == 0, f"GPU H2D memcpy({nbytes}) failed with rc={rc}"
        return addr

    def download(self, addr: int, shape: tuple[int, ...] | int, dtype: np.dtype) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        nbytes = int(out.nbytes)
        if nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_void_p(addr),
                nbytes,
                MEMCPY_D2H,
            )
            assert rc == 0, f"GPU D2H memcpy({nbytes}) failed with rc={rc}"
        return out

    def free_all(self) -> None:
        self._sync()
        while self._ptrs:
            addr = self._ptrs.pop()
            self._free(ctypes.c_void_p(addr))


def _pack_valid_bits(valid_bools: np.ndarray) -> np.ndarray:
    arr = np.asarray(valid_bools, dtype=np.bool_)
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    padded = ((n + 63) // 64) * 64
    bits = np.zeros(padded, dtype=np.uint8)
    bits[:n] = arr.astype(np.uint8)
    packed_bytes = np.packbits(bits, bitorder="little")
    return packed_bytes.view(np.uint64).copy()


def _unpack_valid_bits(words: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    return bits[:n].astype(np.bool_)


def _f64_to_i64(val: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(val)))[0]


def _f32_to_i64(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _i128_to_pair(val: int) -> tuple[int, int]:
    """Convert Python int to (lo: uint64, hi: int64) matching TqexTcrI128."""
    u = val & ((1 << 128) - 1)
    lo = u & ((1 << 64) - 1)
    hi_u = (u >> 64) & ((1 << 64) - 1)
    hi = hi_u - (1 << 64) if hi_u >= (1 << 63) else hi_u
    return lo, hi


def _pair_to_i128(lo: int, hi: int) -> int:
    return (int(hi) << 64) + int(lo)


def _i128_dtype() -> np.dtype:
    return np.dtype([("lo", "<u8"), ("hi", "<i8")])


def _pack_i128_array(values: list[int]) -> np.ndarray:
    arr = np.empty(len(values), dtype=_i128_dtype())
    for i, v in enumerate(values):
        lo, hi = _i128_to_pair(v)
        arr["lo"][i] = lo
        arr["hi"][i] = hi
    return arr


def _make_col_view(
    *,
    dtype: int,
    row_count: int,
    data: int | None = None,
    offsets: int | None = None,
    lengths: int | None = None,
    valid_bits: int | None = None,
    byte_count: int = 0,
    has_nulls: int = 0,
) -> TqexTcrColumnView:
    v = TqexTcrColumnView()
    v.data = ctypes.c_void_p(data) if data else None
    v.offsets = ctypes.c_void_p(offsets) if offsets else None
    v.lengths = ctypes.c_void_p(lengths) if lengths else None
    v.valid_bits = ctypes.c_void_p(valid_bits) if valid_bits else None
    v.row_count = int(row_count)
    v.byte_count = int(byte_count)
    v.dtype = int(dtype)
    v.storage_kind = TQEX_TCR_STORAGE_FLAT
    v.has_nulls = int(has_nulls)
    return v


def _upload_fixed_col(
    gpu: GpuRuntime,
    arr: np.ndarray,
    dtype: int,
    valid: np.ndarray | None = None,
) -> TqexTcrColumnView:
    d_data = gpu.upload(arr)
    d_valid = gpu.upload(_pack_valid_bits(valid)) if valid is not None else None
    has_nulls = 0 if valid is None else (1 if not bool(np.all(valid)) else 0)
    return _make_col_view(
        dtype=dtype,
        row_count=len(arr),
        data=d_data,
        valid_bits=d_valid,
        has_nulls=has_nulls,
    )


def _upload_varchar_col(
    gpu: GpuRuntime,
    strings: list[str | None],
) -> TqexTcrColumnView:
    n = len(strings)
    offsets = np.zeros(n + 1, dtype=np.uint32)
    valid = np.ones(n, dtype=np.bool_)
    chunks: list[bytes] = []
    cur = 0
    for i, s in enumerate(strings):
        offsets[i] = cur
        if s is None:
            valid[i] = False
        else:
            b = s.encode("utf-8")
            chunks.append(b)
            cur += len(b)
    offsets[n] = cur
    payload = b"".join(chunks)
    d_chars = gpu.upload(np.frombuffer(payload, dtype=np.uint8)) if cur > 0 else gpu.alloc(1)
    d_offsets = gpu.upload(offsets)
    d_valid = gpu.upload(_pack_valid_bits(valid))
    return _make_col_view(
        dtype=TQEX_TCR_VARCHAR,
        row_count=n,
        data=d_chars,
        offsets=d_offsets,
        valid_bits=d_valid,
        byte_count=cur,
        has_nulls=0 if bool(np.all(valid)) else 1,
    )


def _alloc_fixed_dst(
    gpu: GpuRuntime,
    n: int,
    dtype: int,
    elem_bytes: int,
    with_valid: bool = True,
) -> tuple[TqexTcrColumnView, int, int | None]:
    d_data = gpu.alloc(max(1, n * elem_bytes), fill_byte=0xCC)
    num_words = (n + 63) // 64
    d_valid = gpu.alloc(max(1, num_words * 8), fill_byte=0xFF) if with_valid else None
    view = _make_col_view(dtype=dtype, row_count=n, data=d_data, valid_bits=d_valid)
    return view, d_data, d_valid


def _alloc_varchar_dst(
    gpu: GpuRuntime,
    n: int,
    max_bytes: int,
) -> tuple[TqexTcrColumnView, int, int, int, int]:
    d_data = gpu.alloc(max(1, max_bytes), fill_byte=0xAA)
    d_offsets = gpu.alloc((n + 1) * 4, fill_byte=0xEE)
    d_lengths = gpu.alloc(max(1, n * 4), fill_byte=0xDD)
    num_words = (n + 63) // 64
    d_valid = gpu.alloc(max(1, num_words * 8), fill_byte=0xFF)
    view = _make_col_view(
        dtype=TQEX_TCR_VARCHAR,
        row_count=n,
        data=d_data,
        offsets=d_offsets,
        lengths=d_lengths,
        valid_bits=d_valid,
    )
    return view, d_data, d_offsets, d_lengths, d_valid


def _decode_varchar_dst(
    gpu: GpuRuntime,
    dst_view: TqexTcrColumnView,
    d_data: int,
    d_offsets: int,
    d_valid: int,
) -> list[str | None]:
    n = int(dst_view.row_count)
    offsets = gpu.download(d_offsets, n + 1, np.uint32)
    total_bytes = int(dst_view.byte_count)
    assert int(offsets[0]) == 0
    assert int(offsets[n]) == total_bytes
    raw = gpu.download(d_data, total_bytes, np.uint8).tobytes() if total_bytes > 0 else b""
    num_words = (n + 63) // 64
    words = gpu.download(d_valid, num_words, np.uint64) if n > 0 else np.zeros(0, dtype=np.uint64)
    valid = _unpack_valid_bits(words, n)
    if n > 0 and (n & 63) != 0:
        assert (int(words[-1]) >> (n & 63)) == 0
    out: list[str | None] = []
    for i in range(n):
        if not valid[i]:
            out.append(None)
        else:
            out.append(raw[int(offsets[i]) : int(offsets[i + 1])].decode("utf-8"))
    return out


def _build_program(
    instructions: list[TqexExprInstr],
    *,
    output_reg: int,
    output_dtype: int,
    num_inputs: int,
    max_live_regs: int | None = None,
    string_lits: list[bytes] | None = None,
    collation_is_non_binary: int = 0,
    flags: int = 0,
) -> TqexExprProgramDesc:
    prog = TqexExprProgramDesc()
    prog.num_instructions = len(instructions)
    prog.output_reg = output_reg
    prog.output_dtype = output_dtype
    prog.num_inputs = num_inputs
    if max_live_regs is None:
        max_r = max((int(ins.dst_reg) for ins in instructions), default=0) + 1
        prog.max_live_regs = max_r
    else:
        prog.max_live_regs = max_live_regs
    prog.collation_is_non_binary = collation_is_non_binary
    prog.flags = flags

    if string_lits:
        prog.num_string_lits = len(string_lits)
        pos = 0
        for idx, raw in enumerate(string_lits):
            prog.string_lits[idx].offset = pos
            prog.string_lits[idx].length = len(raw)
            for j, byte in enumerate(raw):
                prog.string_pool[pos + j] = byte
            pos += len(raw)
        prog.string_pool_bytes = pos

    for i, ins in enumerate(instructions):
        prog.instructions[i] = ins
    return prog


def _instr(
    opcode: int,
    dst: int,
    result_type: int,
    src0: int = 0,
    src1: int = 0,
    src2: int = 0,
    flags: int = 0,
    aux_u8: int = 0,
    imm_i64: int = 0,
    imm_u64: int = 0,
) -> TqexExprInstr:
    return TqexExprInstr(
        opcode=opcode,
        dst_reg=dst,
        src0_reg=src0,
        src1_reg=src1,
        src2_reg=src2,
        result_type=result_type,
        flags=flags,
        aux_u8=aux_u8,
        imm_i64=imm_i64,
        imm_u64=imm_u64,
    )


def _eval_engine(
    expr_lib: ctypes.CDLL,
    engine: str,
    prog: TqexExprProgramDesc,
    inputs: list[TqexTcrColumnView],
    dst: TqexTcrColumnView,
    *,
    d_string_preds: int | None = None,
    num_string_preds: int = 0,
    device_id: int = 0,
) -> int:
    fn = expr_lib.tqex_expr_eval_vm_v1 if engine == "E3" else expr_lib.tqex_expr_eval_microtile_v1
    in_arr = (TqexTcrColumnView * len(inputs))(*inputs) if inputs else None
    return int(
        fn(
            ctypes.byref(prog),
            in_arr,
            len(inputs),
            ctypes.c_void_p(d_string_preds) if d_string_preds else None,
            num_string_preds,
            ctypes.byref(dst),
            device_id,
        )
    )


@pytest.fixture(scope="module")
def expr_lib() -> ctypes.CDLL:
    assert "torch" not in sys.modules, "test module must never import torch"
    if not FAST_GPU_LIB.is_file():
        pytest.skip(f"Missing {FAST_GPU_LIB}; build native library first")
    lib = ctypes.CDLL(str(FAST_GPU_LIB))
    sig = [
        ctypes.POINTER(TqexExprProgramDesc),
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
    ]
    lib.tqex_expr_eval_vm_v1.argtypes = sig
    lib.tqex_expr_eval_vm_v1.restype = ctypes.c_int32
    lib.tqex_expr_eval_microtile_v1.argtypes = sig
    lib.tqex_expr_eval_microtile_v1.restype = ctypes.c_int32
    return lib


@pytest.fixture
def gpu(expr_lib: ctypes.CDLL):
    rt_lib, backend = _find_loaded_gpu_runtime()
    rt = GpuRuntime(rt_lib, backend)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


def test_zero_libtorch_isolation_subprocess() -> None:
    if not FAST_GPU_LIB.is_file():
        pytest.skip(f"Missing {FAST_GPU_LIB}")
    script = (
        "import ctypes, pathlib, sys; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "assert 'torch' not in sys.modules; "
        "maps = pathlib.Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtorch' not in maps, 'libtorch must not be mapped'; "
        "assert hasattr(lib, 'tqex_expr_eval_vm_v1'); "
        "assert hasattr(lib, 'tqex_expr_eval_microtile_v1'); "
        "print('ZERO_LIBTORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "ZERO_LIBTORCH_OK" in proc.stdout


@pytest.mark.parametrize("engine", ["E3", "E4"])
def test_collation_and_validation_guards(expr_lib: ctypes.CDLL, gpu: GpuRuntime, engine: str) -> None:
    arr = np.array([1, 2, 3, 4], dtype=np.int64)
    in0 = _upload_fixed_col(gpu, arr, TQEX_TCR_I64)
    dst, _, _ = _alloc_fixed_dst(gpu, len(arr), TQEX_TCR_I64, 8)

    # Mandatory fail-closed non-binary collation guard
    prog_bad_coll = _build_program(
        [_instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0)],
        output_reg=0,
        output_dtype=TQEX_TCR_I64,
        num_inputs=1,
        collation_is_non_binary=1,
    )
    assert (
        _eval_engine(expr_lib, engine, prog_bad_coll, [in0], dst)
        == TQEX_EXPR_ERR_NON_BINARY_COLLATION
    )

    # Program too large (> 64 instructions)
    prog_too_many = TqexExprProgramDesc()
    prog_too_many.num_instructions = 65
    prog_too_many.output_reg = 0
    prog_too_many.output_dtype = TQEX_TCR_I64
    prog_too_many.num_inputs = 1
    prog_too_many.max_live_regs = 1
    assert (
        _eval_engine(expr_lib, engine, prog_too_many, [in0], dst)
        == TQEX_EXPR_ERR_PROGRAM_TOO_LARGE
    )

    # Empty row_count == 0 succeeds cleanly (fixed and VARCHAR)
    empty_in = _make_col_view(dtype=TQEX_TCR_I64, row_count=0)
    empty_dst = _make_col_view(dtype=TQEX_TCR_I64, row_count=0)
    prog_ok = _build_program(
        [_instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0)],
        output_reg=0,
        output_dtype=TQEX_TCR_I64,
        num_inputs=1,
    )
    assert _eval_engine(expr_lib, engine, prog_ok, [empty_in], empty_dst) == TQEX_EXPR_OK
    assert empty_dst.row_count == 0
    assert empty_dst.has_nulls == 0

    empty_s_in = _make_col_view(dtype=TQEX_TCR_VARCHAR, row_count=0)
    d_off0 = gpu.alloc(4, fill_byte=0xFF)
    empty_s_dst = _make_col_view(dtype=TQEX_TCR_VARCHAR, row_count=0, offsets=d_off0)
    prog_s = _build_program(
        [_instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_VARCHAR, src0=0)],
        output_reg=0,
        output_dtype=TQEX_TCR_VARCHAR,
        num_inputs=1,
        flags=PROG_FLAG_VARCHAR,
    )
    assert _eval_engine(expr_lib, engine, prog_s, [empty_s_in], empty_s_dst) == TQEX_EXPR_OK
    assert empty_s_dst.byte_count == 0
    assert int(gpu.download(d_off0, 1, np.uint32)[0]) == 0


def test_e3_rejects_wide_regs_and_int128(expr_lib: ctypes.CDLL, gpu: GpuRuntime) -> None:
    arr = np.array([1, 2], dtype=np.int64)
    in0 = _upload_fixed_col(gpu, arr, TQEX_TCR_I64)
    dst, _, _ = _alloc_fixed_dst(gpu, 2, TQEX_TCR_I64, 8)

    prog_wide = _build_program(
        [_instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0)],
        output_reg=0,
        output_dtype=TQEX_TCR_I64,
        num_inputs=1,
        max_live_regs=17,
    )
    assert _eval_engine(expr_lib, "E3", prog_wide, [in0], dst) == TQEX_EXPR_ERR_PROGRAM_TOO_LARGE

    dst_128, _, _ = _alloc_fixed_dst(gpu, 2, TQEX_TCR_I128, 16)
    prog_128 = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
            _instr(TQEX_EOP_CAST, 1, TQEX_TCR_I128, src0=0),
        ],
        output_reg=1,
        output_dtype=TQEX_TCR_I128,
        num_inputs=1,
        flags=PROG_FLAG_INT128,
    )
    assert _eval_engine(expr_lib, "E3", prog_128, [in0], dst_128) == TQEX_EXPR_ERR_UNSUPPORTED


@pytest.mark.parametrize("engine", ["E3", "E4"])
@pytest.mark.parametrize("is_f32", [False, True])
def test_duckdb_float_total_order_comparisons(
    expr_lib: ctypes.CDLL, gpu: GpuRuntime, engine: str, is_f32: bool
) -> None:
    np_dt = np.float32 if is_f32 else np.float64
    tcr_dt = TQEX_TCR_F32 if is_f32 else TQEX_TCR_F64

    vals_a = np.array(
        [math.nan, math.nan, -0.0, 0.0, math.nan, math.inf, -math.inf, 1.5, 2.0, math.nan],
        dtype=np_dt,
    )
    vals_b = np.array(
        [math.nan, math.inf, 0.0, -0.0, -math.inf, math.nan, -math.inf, 2.5, 2.0, 1.0],
        dtype=np_dt,
    )
    valid_a = np.array([True, True, True, True, True, True, True, True, False, True], dtype=np.bool_)
    valid_b = np.array([True, True, True, True, True, True, True, True, True, False], dtype=np.bool_)

    in_a = _upload_fixed_col(gpu, vals_a, tcr_dt, valid_a)
    in_b = _upload_fixed_col(gpu, vals_b, tcr_dt, valid_b)

    # Exact DuckDB 1.3.0 total order: -Inf < finite < +Inf < NaN; -0.0 == +0.0; NaN == NaN.
    expected_eq = [True, False, True, True, False, False, True, False, None, None]
    expected_lt = [False, False, False, False, False, True, False, True, None, None]
    expected_gt = [False, True, False, False, True, False, False, False, None, None]

    op_expectations = [
        (TQEX_EOP_EQUAL, expected_eq),
        (TQEX_EOP_NOT_EQUAL, [None if x is None else (not x) for x in expected_eq]),
        (TQEX_EOP_LESS_THAN, expected_lt),
        (
            TQEX_EOP_LESS_THAN_OR_EQUAL,
            [None if e is None else (e or lt) for e, lt in zip(expected_eq, expected_lt)],
        ),
        (TQEX_EOP_GREATER_THAN, expected_gt),
        (
            TQEX_EOP_GREATER_THAN_OR_EQUAL,
            [None if e is None else (e or gt) for e, gt in zip(expected_eq, expected_gt)],
        ),
    ]

    for op, exp in op_expectations:
        dst, d_data, d_valid = _alloc_fixed_dst(gpu, len(vals_a), TQEX_TCR_BOOL, 1)
        prog = _build_program(
            [
                _instr(TQEX_EOP_COLUMN, 0, tcr_dt, src0=0),
                _instr(TQEX_EOP_COLUMN, 1, tcr_dt, src0=1),
                _instr(op, 2, TQEX_TCR_BOOL, src0=0, src1=1),
            ],
            output_reg=2,
            output_dtype=TQEX_TCR_BOOL,
            num_inputs=2,
        )
        assert _eval_engine(expr_lib, engine, prog, [in_a, in_b], dst) == TQEX_EXPR_OK
        got_vals = gpu.download(d_data, len(vals_a), np.uint8)
        got_valid = _unpack_valid_bits(gpu.download(d_valid, 1, np.uint64), len(vals_a))
        for i, e in enumerate(exp):
            if e is None:
                assert not got_valid[i], f"op={op} row={i} expected NULL"
            else:
                assert got_valid[i], f"op={op} row={i} expected valid"
                assert bool(got_vals[i]) == e, f"op={op} row={i}"


@pytest.mark.parametrize("engine", ["E3", "E4"])
def test_division_and_modulo_semantics(
    expr_lib: ctypes.CDLL, gpu: GpuRuntime, engine: str
) -> None:
    # Float '/' by zero -> +inf / -inf / NaN (valid!)
    fa = np.array([1.0, -1.0, 0.0, 9.0, 5.0], dtype=np.float64)
    fb = np.array([0.0, 0.0, 0.0, 2.0, 0.0], dtype=np.float64)
    va = np.array([True, True, True, True, False], dtype=np.bool_)
    in_fa = _upload_fixed_col(gpu, fa, TQEX_TCR_F64, va)
    in_fb = _upload_fixed_col(gpu, fb, TQEX_TCR_F64)
    dst_f, d_f, d_fv = _alloc_fixed_dst(gpu, 5, TQEX_TCR_F64, 8)
    prog_fdiv = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_F64, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_F64, src0=1),
            _instr(TQEX_EOP_DIVIDE, 2, TQEX_TCR_F64, src0=0, src1=1),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_F64,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_fdiv, [in_fa, in_fb], dst_f) == TQEX_EXPR_OK
    got_f = gpu.download(d_f, 5, np.float64)
    got_fv = _unpack_valid_bits(gpu.download(d_fv, 1, np.uint64), 5)
    assert list(got_fv) == [True, True, True, True, False]
    assert math.isinf(got_f[0]) and got_f[0] > 0
    assert math.isinf(got_f[1]) and got_f[1] < 0
    assert math.isnan(got_f[2])
    assert got_f[3] == 4.5

    # Integer '//' and '%' by zero -> SQL NULL!
    ia = np.array([10, -10, 42, -9223372036854775808, 7], dtype=np.int64)
    ib = np.array([3, 3, 0, -1, 0], dtype=np.int64)
    # Test INT_DIV without MIN//-1 first
    ia_safe = np.array([10, -10, 42, 100, 7], dtype=np.int64)
    ib_safe = np.array([3, 3, 0, -4, 0], dtype=np.int64)
    in_ia = _upload_fixed_col(gpu, ia_safe, TQEX_TCR_I64)
    in_ib = _upload_fixed_col(gpu, ib_safe, TQEX_TCR_I64)
    dst_q, d_q, d_qv = _alloc_fixed_dst(gpu, 5, TQEX_TCR_I64, 8)
    prog_idiv = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I64, src0=1),
            _instr(TQEX_EOP_INT_DIV, 2, TQEX_TCR_I64, src0=0, src1=1),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_I64,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_idiv, [in_ia, in_ib], dst_q) == TQEX_EXPR_OK
    assert dst_q.has_nulls == 1
    got_q = gpu.download(d_q, 5, np.int64)
    got_qv = _unpack_valid_bits(gpu.download(d_qv, 1, np.uint64), 5)
    assert list(got_qv) == [True, True, False, True, False]
    assert (int(got_q[0]), int(got_q[1]), int(got_q[3])) == (3, -3, -25)

    # Integer '%' by zero -> SQL NULL, and INT64_MIN % -1 -> 0 (valid!)
    in_ma = _upload_fixed_col(gpu, ia, TQEX_TCR_I64)
    in_mb = _upload_fixed_col(gpu, ib, TQEX_TCR_I64)
    dst_r, d_r, d_rv = _alloc_fixed_dst(gpu, 5, TQEX_TCR_I64, 8)
    prog_mod = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I64, src0=1),
            _instr(TQEX_EOP_MOD, 2, TQEX_TCR_I64, src0=0, src1=1),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_I64,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_mod, [in_ma, in_mb], dst_r) == TQEX_EXPR_OK
    got_r = gpu.download(d_r, 5, np.int64)
    got_rv = _unpack_valid_bits(gpu.download(d_rv, 1, np.uint64), 5)
    assert list(got_rv) == [True, True, False, True, False]
    assert (int(got_r[0]), int(got_r[1]), int(got_r[3])) == (1, -1, 0)

    # INT64_MIN // -1 -> TQEX_EXPR_OVERFLOW_OUT_OF_RANGE
    assert (
        _eval_engine(expr_lib, engine, prog_idiv, [in_ma, in_mb], dst_q)
        == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE
    )


@pytest.mark.parametrize("engine", ["E3", "E4"])
def test_checked_overflow_i32_i64_decimal_unary_cast(
    expr_lib: ctypes.CDLL, gpu: GpuRuntime, engine: str
) -> None:
    # INT32 overflow on ADD, SUB, MUL, NEG, ABS
    i32_cases = [
        (TQEX_EOP_ADD, [2147483647, 1], [1, 2]),
        (TQEX_EOP_SUBTRACT, [-2147483648, 5], [1, 2]),
        (TQEX_EOP_MULTIPLY, [100000, 3], [100000, 4]),
    ]
    for op, a_list, b_list in i32_cases:
        in_a = _upload_fixed_col(gpu, np.array(a_list, dtype=np.int32), TQEX_TCR_I32)
        in_b = _upload_fixed_col(gpu, np.array(b_list, dtype=np.int32), TQEX_TCR_I32)
        dst, _, _ = _alloc_fixed_dst(gpu, 2, TQEX_TCR_I32, 4)
        prog = _build_program(
            [
                _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I32, src0=0),
                _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I32, src0=1),
                _instr(op, 2, TQEX_TCR_I32, src0=0, src1=1, flags=FLAG_CHECKED),
            ],
            output_reg=2,
            output_dtype=TQEX_TCR_I32,
            num_inputs=2,
        )
        assert _eval_engine(expr_lib, engine, prog, [in_a, in_b], dst) == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE

    # NULL row with INT64_MAX + 1 must NOT overflow!
    a64 = np.array([9223372036854775807, 10], dtype=np.int64)
    b64 = np.array([1, 20], dtype=np.int64)
    v64_null = np.array([False, True], dtype=np.bool_)
    in_a64_null = _upload_fixed_col(gpu, a64, TQEX_TCR_I64, v64_null)
    in_a64_val = _upload_fixed_col(gpu, a64, TQEX_TCR_I64)
    in_b64 = _upload_fixed_col(gpu, b64, TQEX_TCR_I64)
    dst64, d64, d64v = _alloc_fixed_dst(gpu, 2, TQEX_TCR_I64, 8)
    prog_add64 = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I64, src0=1),
            _instr(TQEX_EOP_ADD, 2, TQEX_TCR_I64, src0=0, src1=1, flags=FLAG_CHECKED),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_I64,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_add64, [in_a64_null, in_b64], dst64) == TQEX_EXPR_OK
    assert int(gpu.download(d64, 2, np.int64)[1]) == 30
    assert list(_unpack_valid_bits(gpu.download(d64v, 1, np.uint64), 2)) == [False, True]
    assert (
        _eval_engine(expr_lib, engine, prog_add64, [in_a64_val, in_b64], dst64)
        == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE
    )

    # NEG / ABS overflow on INT64_MIN
    in_min = _upload_fixed_col(gpu, np.array([-9223372036854775808, -7], dtype=np.int64), TQEX_TCR_I64)
    for unary_op in (TQEX_EOP_NEG, TQEX_EOP_ABS):
        prog_u = _build_program(
            [
                _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
                _instr(unary_op, 1, TQEX_TCR_I64, src0=0, flags=FLAG_CHECKED),
            ],
            output_reg=1,
            output_dtype=TQEX_TCR_I64,
            num_inputs=1,
        )
        assert _eval_engine(expr_lib, engine, prog_u, [in_min], dst64) == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE

    # DECIMAL(5, 2) width check (|v| < 10^5 = 100000)
    dec_a = _upload_fixed_col(gpu, np.array([99999, -50000], dtype=np.int64), TQEX_TCR_I64)
    dec_b_ok = _upload_fixed_col(gpu, np.array([0, -49999], dtype=np.int64), TQEX_TCR_I64)
    dec_b_ov = _upload_fixed_col(gpu, np.array([1, 0], dtype=np.int64), TQEX_TCR_I64)
    prog_dec = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I64, src0=1),
            _instr(TQEX_EOP_DECIMAL_ADD, 2, TQEX_TCR_I64, src0=0, src1=1, flags=FLAG_CHECKED, aux_u8=5),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_I64,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_dec, [dec_a, dec_b_ok], dst64) == TQEX_EXPR_OK
    np.testing.assert_array_equal(gpu.download(d64, 2, np.int64), np.array([99999, -99999]))
    assert (
        _eval_engine(expr_lib, engine, prog_dec, [dec_a, dec_b_ov], dst64)
        == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE
    )

    # CAST(NaN AS I64) -> overflow
    in_nan = _upload_fixed_col(gpu, np.array([math.nan, 1.0], dtype=np.float64), TQEX_TCR_F64)
    prog_cast_ov = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_F64, src0=0),
            _instr(TQEX_EOP_CAST, 1, TQEX_TCR_I64, src0=0),
        ],
        output_reg=1,
        output_dtype=TQEX_TCR_I64,
        num_inputs=1,
    )
    assert _eval_engine(expr_lib, engine, prog_cast_ov, [in_nan], dst64) == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE


@pytest.mark.parametrize("engine", ["E3", "E4"])
def test_three_valued_logic_coalesce_nullif_case_cast_temporal(
    expr_lib: ctypes.CDLL, gpu: GpuRuntime, engine: str
) -> None:
    # 3x3 truth table for AND / OR / NOT / IS_NULL / IS_NOT_NULL
    a_vals = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0], dtype=np.uint8)
    a_valids = np.array([True, True, True, True, True, True, False, False, False], dtype=np.bool_)
    b_vals = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=np.uint8)
    b_valids = np.array([True, True, False, True, True, False, True, True, False], dtype=np.bool_)

    in_a = _upload_fixed_col(gpu, a_vals, TQEX_TCR_BOOL, a_valids)
    in_b = _upload_fixed_col(gpu, b_vals, TQEX_TCR_BOOL, b_valids)
    dst, d_out, d_v = _alloc_fixed_dst(gpu, 9, TQEX_TCR_BOOL, 1)

    # AND: FALSE AND NULL -> FALSE (valid), TRUE AND NULL -> NULL
    exp_and = [False, False, False, False, True, None, False, None, None]
    prog_and = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_BOOL, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_BOOL, src0=1),
            _instr(TQEX_EOP_AND, 2, TQEX_TCR_BOOL, src0=0, src1=1),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_BOOL,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_and, [in_a, in_b], dst) == TQEX_EXPR_OK
    gv = _unpack_valid_bits(gpu.download(d_v, 1, np.uint64), 9)
    gd = gpu.download(d_out, 9, np.uint8)
    for i, e in enumerate(exp_and):
        assert (None if not gv[i] else bool(gd[i])) == e

    # OR: TRUE OR NULL -> TRUE (valid), FALSE OR NULL -> NULL
    exp_or = [False, True, None, True, True, True, None, True, None]
    prog_or = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_BOOL, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_BOOL, src0=1),
            _instr(TQEX_EOP_OR, 2, TQEX_TCR_BOOL, src0=0, src1=1),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_BOOL,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_or, [in_a, in_b], dst) == TQEX_EXPR_OK
    gv = _unpack_valid_bits(gpu.download(d_v, 1, np.uint64), 9)
    gd = gpu.download(d_out, 9, np.uint8)
    for i, e in enumerate(exp_or):
        assert (None if not gv[i] else bool(gd[i])) == e

    # NOT + IS_NULL + IS_NOT_NULL
    for op, exp in [
        (TQEX_EOP_NOT, [True, True, True, False, False, False, None, None, None]),
        (TQEX_EOP_IS_NULL, [False, False, False, False, False, False, True, True, True]),
        (TQEX_EOP_IS_NOT_NULL, [True, True, True, True, True, True, False, False, False]),
    ]:
        prog_u = _build_program(
            [
                _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_BOOL, src0=0),
                _instr(op, 1, TQEX_TCR_BOOL, src0=0),
            ],
            output_reg=1,
            output_dtype=TQEX_TCR_BOOL,
            num_inputs=1,
        )
        assert _eval_engine(expr_lib, engine, prog_u, [in_a], dst) == TQEX_EXPR_OK
        gv = _unpack_valid_bits(gpu.download(d_v, 1, np.uint64), 9)
        gd = gpu.download(d_out, 9, np.uint8)
        for i, e in enumerate(exp):
            assert (None if not gv[i] else bool(gd[i])) == e

    # COALESCE + NULLIF (with NaN == NaN and -0.0 == +0.0) + REFERENCE
    fa = np.array([math.nan, -0.0, 3.5, 9.0, 0.0], dtype=np.float64)
    fb = np.array([math.nan, 0.0, 4.5, 9.0, 7.0], dtype=np.float64)
    va = np.array([True, True, True, True, False], dtype=np.bool_)
    vb = np.array([True, True, True, False, True], dtype=np.bool_)
    in_fa = _upload_fixed_col(gpu, fa, TQEX_TCR_F64, va)
    in_fb = _upload_fixed_col(gpu, fb, TQEX_TCR_F64, vb)
    dst_f, d_f, d_fv = _alloc_fixed_dst(gpu, 5, TQEX_TCR_F64, 8)
    # COALESCE(NULLIF(a, b), -1.0)
    prog_cn = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_F64, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_F64, src0=1),
            _instr(TQEX_EOP_REFERENCE, 2, TQEX_TCR_F64, src0=0),
            _instr(TQEX_EOP_NULLIF, 3, TQEX_TCR_F64, src0=2, src1=1),
            _instr(TQEX_EOP_CONSTANT, 4, TQEX_TCR_F64, imm_i64=_f64_to_i64(-1.0)),
            _instr(TQEX_EOP_COALESCE, 5, TQEX_TCR_F64, src0=3, src1=4),
        ],
        output_reg=5,
        output_dtype=TQEX_TCR_F64,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_cn, [in_fa, in_fb], dst_f) == TQEX_EXPR_OK
    np.testing.assert_array_equal(gpu.download(d_f, 5, np.float64), np.array([-1.0, -1.0, 3.5, 9.0, -1.0]))
    assert bool(np.all(_unpack_valid_bits(gpu.download(d_fv, 1, np.uint64), 5)))

    # CAST rounding half away from zero (matching DuckDB 1.3.0)
    cf = np.array([2.5, 3.5, -2.5, -3.5, 1.4, -1.6], dtype=np.float64)
    in_cf = _upload_fixed_col(gpu, cf, TQEX_TCR_F64)
    dst_ci, d_ci, _ = _alloc_fixed_dst(gpu, 6, TQEX_TCR_I32, 4)
    prog_cast = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_F64, src0=0),
            _instr(TQEX_EOP_CAST, 1, TQEX_TCR_I32, src0=0),
        ],
        output_reg=1,
        output_dtype=TQEX_TCR_I32,
        num_inputs=1,
    )
    assert _eval_engine(expr_lib, engine, prog_cast, [in_cf], dst_ci) == TQEX_EXPR_OK
    np.testing.assert_array_equal(gpu.download(d_ci, 6, np.int32), np.array([3, 4, -3, -4, 1, -2]))

    # Temporal ops verified directly against DuckDB 1.3.0
    con = duckdb.connect(":memory:", config={"threads": "4"})
    date_days = np.array([-719162, -1, 0, 10957, 19782, 20454], dtype=np.int32)
    in_dates = _upload_fixed_col(gpu, date_days, TQEX_TCR_I32)
    dst_yr, d_yr, _ = _alloc_fixed_dst(gpu, len(date_days), TQEX_TCR_I64, 8)
    prog_yr = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I32, src0=0),
            _instr(TQEX_EOP_EXTRACT_YEAR, 1, TQEX_TCR_I64, src0=0),
        ],
        output_reg=1,
        output_dtype=TQEX_TCR_I64,
        num_inputs=1,
    )
    assert _eval_engine(expr_lib, engine, prog_yr, [in_dates], dst_yr) == TQEX_EXPR_OK
    exp_years = [
        con.execute(f"SELECT extract(year FROM DATE '1970-01-01' + ({int(d)})::INT)").fetchone()[0]
        for d in date_days
    ]
    np.testing.assert_array_equal(gpu.download(d_yr, len(date_days), np.int64), np.array(exp_years))

    ts_micros = np.array(
        [-90_000_000, -1, 0, 1_700_000_123_456_789, 1_709_251_199_999_999], dtype=np.int64
    )
    in_ts = _upload_fixed_col(gpu, ts_micros, TQEX_TCR_I64)
    dst_ts, d_ts, _ = _alloc_fixed_dst(gpu, len(ts_micros), TQEX_TCR_I64, 8)
    for op, sql_fn in [
        (TQEX_EOP_DATE_TRUNC_MINUTE, lambda u: f"epoch_us(date_trunc('minute', make_timestamp({u}::BIGINT)))"),
        (TQEX_EOP_EXTRACT_MINUTE, lambda u: f"extract(minute FROM make_timestamp({u}::BIGINT))"),
        (TQEX_EOP_EXTRACT_YEAR, lambda u: f"extract(year FROM make_timestamp({u}::BIGINT))"),
    ]:
        prog_t = _build_program(
            [
                _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
                _instr(op, 1, TQEX_TCR_I64, src0=0),
            ],
            output_reg=1,
            output_dtype=TQEX_TCR_I64,
            num_inputs=1,
        )
        assert _eval_engine(expr_lib, engine, prog_t, [in_ts], dst_ts) == TQEX_EXPR_OK
        exp_t = [con.execute(f"SELECT {sql_fn(int(u))}").fetchone()[0] for u in ts_micros]
        np.testing.assert_array_equal(gpu.download(d_ts, len(ts_micros), np.int64), np.array(exp_t))


@pytest.mark.parametrize("engine", ["E3", "E4"])
def test_string_pred_ref_slice_lit_and_utf8_substr(
    expr_lib: ctypes.CDLL, gpu: GpuRuntime, engine: str
) -> None:
    strings = ["caf\u00e9\U0001f680z", "hello world", "\u4f60\u597d\u4e16\u754cabc", "", None, "ab"]
    n = len(strings)
    in_str = _upload_varchar_col(gpu, strings)

    # 2 precomputed nullable string predicate planes (0=false, 1=true, 2/255=NULL)
    pred0 = np.array([1, 0, 1, 2, 0, 1], dtype=np.uint8)
    pred1 = np.array([0, 1, 255, 1, 1, 0], dtype=np.uint8)
    d_preds = gpu.upload(np.concatenate([pred0, pred1]))

    # CASE WHEN pred0 THEN SUBSTRING(s, 2, 4) WHEN pred1 THEN 'lit_beta' ELSE 'lit_else' END
    prog = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_VARCHAR, src0=0),
            _instr(TQEX_EOP_STRING_PRED_REF, 1, TQEX_TCR_BOOL, src0=0),
            _instr(TQEX_EOP_STRING_PRED_REF, 2, TQEX_TCR_BOOL, src0=1),
            _instr(
                TQEX_EOP_STRING_SUBSTR,
                3,
                TQEX_TCR_VARCHAR,
                src0=0,
                flags=FLAG_UTF8,
                imm_i64=2,
                imm_u64=4,
            ),
            _instr(TQEX_EOP_STRING_SLICE_LIT, 4, TQEX_TCR_VARCHAR, src0=0),
            _instr(TQEX_EOP_STRING_SLICE_LIT, 5, TQEX_TCR_VARCHAR, src0=1),
            _instr(TQEX_EOP_CASE_WHEN, 6, TQEX_TCR_VARCHAR, src0=2, src1=4, src2=5),
            _instr(TQEX_EOP_CASE_WHEN, 7, TQEX_TCR_VARCHAR, src0=1, src1=3, src2=6),
        ],
        output_reg=7,
        output_dtype=TQEX_TCR_VARCHAR,
        num_inputs=1,
        string_lits=[b"lit_beta", b"lit_else"],
        flags=PROG_FLAG_VARCHAR,
    )
    dst, d_data, d_off, _, d_val = _alloc_varchar_dst(gpu, n, 256)
    rc = _eval_engine(
        expr_lib,
        engine,
        prog,
        [in_str],
        dst,
        d_string_preds=d_preds,
        num_string_preds=2,
    )
    assert rc == TQEX_EXPR_OK
    got = _decode_varchar_dst(gpu, dst, d_data, d_off, d_val)
    expected = [
        "af\u00e9\U0001f680",  # pred0=1 -> SUBSTRING('café🚀z', 2, 4)
        "lit_beta",              # pred0=0, pred1=1 -> 'lit_beta'
        "\u597d\u4e16\u754ca",   # pred0=1 -> SUBSTRING('你好世界abc', 2, 4)
        "lit_beta",              # pred0=NULL (false for CASE), pred1=1 -> 'lit_beta'
        "lit_beta",              # pred0=0, pred1=1 -> 'lit_beta'
        "b",                     # pred0=1 -> SUBSTRING('ab', 2, 4) = 'b'
    ]
    assert got == expected

    # Negative start & dynamic register start/len SUBSTRING verified against DuckDB 1.3.0
    starts = np.array([-2, 0, 2, 1, 2, -10], dtype=np.int64)
    lens = np.array([2, 3, 3, 5, 2, 3], dtype=np.int64)
    in_st = _upload_fixed_col(gpu, starts, TQEX_TCR_I64)
    in_ln = _upload_fixed_col(gpu, lens, TQEX_TCR_I64)
    prog_dyn = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_VARCHAR, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I64, src0=1),
            _instr(TQEX_EOP_COLUMN, 2, TQEX_TCR_I64, src0=2),
            _instr(
                TQEX_EOP_STRING_SUBSTR,
                3,
                TQEX_TCR_VARCHAR,
                src0=0,
                src1=1,
                src2=2,
                flags=FLAG_UTF8,
            ),
        ],
        output_reg=3,
        output_dtype=TQEX_TCR_VARCHAR,
        num_inputs=3,
        flags=PROG_FLAG_VARCHAR,
    )
    dst2, d_data2, d_off2, _, d_val2 = _alloc_varchar_dst(gpu, n, 256)
    assert _eval_engine(expr_lib, engine, prog_dyn, [in_str, in_st, in_ln], dst2) == TQEX_EXPR_OK
    got2 = _decode_varchar_dst(gpu, dst2, d_data2, d_off2, d_val2)
    con = duckdb.connect(":memory:", config={"threads": "4"})
    exp2 = [
        None
        if s is None
        else con.execute("SELECT substring(?, ?, ?)", [s, int(st), int(ln)]).fetchone()[0]
        for s, st, ln in zip(strings, starts, lens)
    ]
    assert got2 == exp2


def test_e4_microtile_200k_int128_decimal38(expr_lib: ctypes.CDLL, gpu: GpuRuntime) -> None:
    n = 200_005  # > 3 full 64K micro-tiles + non-64-aligned tail
    rng = np.random.default_rng(12345)

    # Large values exceeding 2^63 (~10^25) and negative values
    base_hi = 10**25
    a_py = [
        (base_hi + int(v) * 10**12) if (i % 2 == 0) else -(base_hi + int(v) * 10**11)
        for i, v in enumerate(rng.integers(1, 50_000, size=n))
    ]
    b_py = [
        (5 * 10**24 + int(v) * 10**10) for v in rng.integers(-20_000, 20_000, size=n)
    ]
    c_i64 = rng.integers(-1000, 1000, size=n, dtype=np.int64)
    valid_a = rng.random(n) > 0.05
    valid_a[0] = True
    valid_a[-1] = True

    in_a = _upload_fixed_col(gpu, _pack_i128_array(a_py), TQEX_TCR_I128, valid_a)
    in_b = _upload_fixed_col(gpu, _pack_i128_array(b_py), TQEX_TCR_I128)
    in_c = _upload_fixed_col(gpu, c_i64, TQEX_TCR_I64)
    dst, d_out, d_val = _alloc_fixed_dst(gpu, n, TQEX_TCR_I128, 16)

    # ((a + b) - a_ref) * CAST(c AS I128) + a using DECIMAL128(38, 4)
    # Wait: simplify to (a + b) * CAST(c AS I128) - b -> fits easily in DECIMAL(38, 4) (~10^28 < 10^38)
    prog = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I128, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I128, src0=1),
            _instr(TQEX_EOP_COLUMN, 2, TQEX_TCR_I64, src0=2),
            _instr(TQEX_EOP_CAST, 3, TQEX_TCR_I128, src0=2),
            _instr(
                TQEX_EOP_DECIMAL128_ADD, 4, TQEX_TCR_I128, src0=0, src1=1, flags=FLAG_CHECKED, aux_u8=38
            ),
            _instr(
                TQEX_EOP_DECIMAL128_MUL, 5, TQEX_TCR_I128, src0=4, src1=3, flags=FLAG_CHECKED, aux_u8=38
            ),
            _instr(
                TQEX_EOP_DECIMAL128_SUB, 6, TQEX_TCR_I128, src0=5, src1=1, flags=FLAG_CHECKED, aux_u8=38
            ),
        ],
        output_reg=6,
        output_dtype=TQEX_TCR_I128,
        num_inputs=3,
        flags=PROG_FLAG_INT128,
    )
    assert _eval_engine(expr_lib, "E4", prog, [in_a, in_b, in_c], dst) == TQEX_EXPR_OK
    assert dst.row_count == n
    assert dst.has_nulls == 1

    got_arr = gpu.download(d_out, n, _i128_dtype())
    num_words = (n + 63) // 64
    got_words = gpu.download(d_val, num_words, np.uint64)
    got_valid = _unpack_valid_bits(got_words, n)
    assert (int(got_words[-1]) >> (n & 63)) == 0
    np.testing.assert_array_equal(got_valid, valid_a)

    # Check sample + boundary rows across all 4 tiles (0, 65535, 65536, 131071, 131072, 196607, 196608, n-1)
    check_rows = sorted(
        set(list(range(0, 64)) + [65535, 65536, 65537, 131071, 131072, 196607, 196608, n - 2, n - 1])
        | set(range(0, n, 997))
    )
    for r in check_rows:
        if not valid_a[r]:
            assert int(got_arr["lo"][r]) == 0 and int(got_arr["hi"][r]) == 0
        else:
            exp = (a_py[r] + b_py[r]) * int(c_i64[r]) - b_py[r]
            got = _pair_to_i128(int(got_arr["lo"][r]), int(got_arr["hi"][r]))
            assert got == exp, f"row={r}: got={got}, exp={exp}"

    # DECIMAL(38, 4) width overflow in final tile (row n - 1): 10^37 * 10 = 10^38 >= 10^38!
    ov_a = [1] * n
    ov_a[-1] = 10**37
    lo10, hi10 = _i128_to_pair(10)
    in_ov_a = _upload_fixed_col(gpu, _pack_i128_array(ov_a), TQEX_TCR_I128)
    prog_ov = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I128, src0=0),
            _instr(TQEX_EOP_CONSTANT, 1, TQEX_TCR_I128, imm_i64=lo10, imm_u64=hi10 & ((1 << 64) - 1)),
            _instr(
                TQEX_EOP_DECIMAL128_MUL, 2, TQEX_TCR_I128, src0=0, src1=1, flags=FLAG_CHECKED, aux_u8=38
            ),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_I128,
        num_inputs=1,
        flags=PROG_FLAG_INT128,
    )
    assert (
        _eval_engine(expr_lib, "E4", prog_ov, [in_ov_a], dst)
        == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE
    )

    # CAST(I128 -> I64) overflow check
    dst64, _, _ = _alloc_fixed_dst(gpu, n, TQEX_TCR_I64, 8)
    prog_narrow_ov = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I128, src0=0),
            _instr(TQEX_EOP_CAST, 1, TQEX_TCR_I64, src0=0),
        ],
        output_reg=1,
        output_dtype=TQEX_TCR_I64,
        num_inputs=1,
        flags=PROG_FLAG_INT128,
    )
    assert (
        _eval_engine(expr_lib, "E4", prog_narrow_ov, [in_ov_a], dst64)
        == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE
    )


def test_e4_microtile_200k_wide_24_live_regs_dag(expr_lib: ctypes.CDLL, gpu: GpuRuntime) -> None:
    n = 200_000
    rng = np.random.default_rng(2026)
    x = rng.integers(-500, 500, size=n, dtype=np.int64)
    y = rng.integers(-500, 500, size=n, dtype=np.int64)
    in_x = _upload_fixed_col(gpu, x, TQEX_TCR_I64)
    in_y = _upload_fixed_col(gpu, y, TQEX_TCR_I64)

    # Build a genuinely wide DAG with 24 simultaneously live virtual registers (r0..r23):
    # r0 = x, r1 = y, r2..r23 = distinct affine combinations of (r0, r1),
    # then fold all 24 live registers into r24!
    ins: list[TqexExprInstr] = [
        _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
        _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I64, src0=1),
    ]
    # Produce r2..r23 simultaneously live before ANY reduction consumes them.
    for r in range(2, 24):
        if r % 3 == 0:
            ins.append(_instr(TQEX_EOP_ADD, r, TQEX_TCR_I64, src0=r - 1, src1=0))
        elif r % 3 == 1:
            ins.append(_instr(TQEX_EOP_SUBTRACT, r, TQEX_TCR_I64, src0=r - 1, src1=1))
        else:
            ins.append(_instr(TQEX_EOP_ADD, r, TQEX_TCR_I64, src0=0, src1=1))
    # Now consume ALL 24 live registers r0..r23 (total instructions: 2 + 22 + 23 = 47 <= 64).
    ins.append(_instr(TQEX_EOP_ADD, 24, TQEX_TCR_I64, src0=0, src1=1))
    for r in range(2, 24):
        ins.append(_instr(TQEX_EOP_ADD, 24, TQEX_TCR_I64, src0=24, src1=r))

    prog = _build_program(
        ins,
        output_reg=24,
        output_dtype=TQEX_TCR_I64,
        num_inputs=2,
        max_live_regs=25,
    )
    dst, d_out, d_val = _alloc_fixed_dst(gpu, n, TQEX_TCR_I64, 8)

    # E3 must reject (>16 regs); E4 must evaluate all 200,000 rows bit-exact in < 4 MiB tiles!
    assert _eval_engine(expr_lib, "E3", prog, [in_x, in_y], dst) == TQEX_EXPR_ERR_PROGRAM_TOO_LARGE
    assert _eval_engine(expr_lib, "E4", prog, [in_x, in_y], dst) == TQEX_EXPR_OK

    regs = [x.copy(), y.copy()]
    for r in range(2, 24):
        if r % 3 == 0:
            regs.append(regs[r - 1] + regs[0])
        elif r % 3 == 1:
            regs.append(regs[r - 1] - regs[1])
        else:
            regs.append(regs[0] + regs[1])
    expected = sum(regs)
    got = gpu.download(d_out, n, np.int64)
    np.testing.assert_array_equal(got, expected)
    assert dst.has_nulls == 0
    assert bool(np.all(_unpack_valid_bits(gpu.download(d_val, (n + 63) // 64, np.uint64), n)))


def test_e4_microtile_200k_multistage_varchar(expr_lib: ctypes.CDLL, gpu: GpuRuntime) -> None:
    n = 200_003  # > 3 full 64K micro-tiles + tail
    templates: list[str | None] = [
        "alpha\u00e9beta",
        "rocket\U0001f680fast",
        "hi",
        None,
        "xyz1234567",
        "\u4f60\u597d\u4e16\u754c99",
    ]
    strings = [templates[i % len(templates)] for i in range(n)]
    scores = np.arange(n, dtype=np.int64) % 100
    pred0 = np.array([1 if (i % 3 == 0) else (2 if i % 7 == 0 else 0) for i in range(n)], dtype=np.uint8)

    in_str = _upload_varchar_col(gpu, strings)
    in_sc = _upload_fixed_col(gpu, scores, TQEX_TCR_I64)
    d_pred = gpu.upload(pred0)

    # Multi-stage VARCHAR expression:
    # cond = pred0 AND (score >= 40)
    # branch_a = SUBSTRING(s, 2, 4) (UTF-8)
    # branch_b = COALESCE(SUBSTRING(s, -3, 3), 'fallback')
    # out = CASE WHEN cond THEN branch_a ELSE branch_b END
    prog = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_VARCHAR, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I64, src0=1),
            _instr(TQEX_EOP_CONSTANT, 2, TQEX_TCR_I64, imm_i64=40),
            _instr(TQEX_EOP_GREATER_THAN_OR_EQUAL, 3, TQEX_TCR_BOOL, src0=1, src1=2),
            _instr(TQEX_EOP_STRING_PRED_REF, 4, TQEX_TCR_BOOL, src0=0),
            _instr(TQEX_EOP_AND, 5, TQEX_TCR_BOOL, src0=4, src1=3),
            _instr(
                TQEX_EOP_STRING_SUBSTR, 6, TQEX_TCR_VARCHAR, src0=0, flags=FLAG_UTF8, imm_i64=2, imm_u64=4
            ),
            _instr(
                TQEX_EOP_STRING_SUBSTR,
                7,
                TQEX_TCR_VARCHAR,
                src0=0,
                flags=FLAG_UTF8,
                imm_i64=-3,
                imm_u64=3,
            ),
            _instr(TQEX_EOP_STRING_SLICE_LIT, 8, TQEX_TCR_VARCHAR, src0=0),
            _instr(TQEX_EOP_COALESCE, 9, TQEX_TCR_VARCHAR, src0=7, src1=8),
            _instr(TQEX_EOP_CASE_WHEN, 10, TQEX_TCR_VARCHAR, src0=5, src1=6, src2=9),
        ],
        output_reg=10,
        output_dtype=TQEX_TCR_VARCHAR,
        num_inputs=2,
        string_lits=[b"fallback"],
        flags=PROG_FLAG_VARCHAR,
    )
    dst, d_data, d_off, d_len, d_val = _alloc_varchar_dst(gpu, n, n * 16)
    rc = _eval_engine(
        expr_lib,
        "E4",
        prog,
        [in_str, in_sc],
        dst,
        d_string_preds=d_pred,
        num_string_preds=1,
    )
    assert rc == TQEX_EXPR_OK
    assert dst.row_count == n

    offsets = gpu.download(d_off, n + 1, np.uint32)
    lengths = gpu.download(d_len, n, np.uint32)
    total_bytes = int(dst.byte_count)
    assert int(offsets[0]) == 0
    assert int(offsets[n]) == total_bytes
    raw = gpu.download(d_data, total_bytes, np.uint8).tobytes()
    num_words = (n + 63) // 64
    words = gpu.download(d_val, num_words, np.uint64)
    valid = _unpack_valid_bits(words, n)
    assert (int(words[-1]) >> (n & 63)) == 0

    def _py_substr_utf8(s: str | None, start_1idx: int, length: int) -> str | None:
        if s is None:
            return None
        nc = len(s)
        b = (nc + start_1idx) if start_1idx < 0 else (start_1idx - 1)
        e = b + length
        b = max(0, min(nc, b))
        e = max(b, min(nc, e))
        return s[b:e]

    check_rows = sorted(
        set(list(range(0, 64)) + [65535, 65536, 65537, 131071, 131072, 196607, 196608, n - 2, n - 1])
        | set(range(0, n, 389))
    )
    for r in check_rows:
        s = strings[r]
        cond = (pred0[r] == 1) and (scores[r] >= 40)
        exp = _py_substr_utf8(s, 2, 4) if cond else (_py_substr_utf8(s, -3, 3) or ("fallback" if s is None else ""))
        if not cond and s is not None:
            exp = _py_substr_utf8(s, -3, 3)
        if exp is None:
            assert not valid[r], f"row={r} expected NULL"
            assert int(lengths[r]) == 0
        else:
            assert valid[r], f"row={r} expected valid"
            got_s = raw[int(offsets[r]) : int(offsets[r + 1])].decode("utf-8")
            assert got_s == exp, f"row={r}: got={got_s!r} exp={exp!r}"
            assert int(lengths[r]) == len(exp.encode("utf-8"))


@pytest.mark.parametrize("engine", ["E3", "E4"])
def test_varchar_comparisons_nullif_and_byte_substr_to_end(
    expr_lib: ctypes.CDLL, gpu: GpuRuntime, engine: str
) -> None:
    sa = ["abc", "abd", "abc", "", None, "caf\u00e9"]
    sb = ["abc", "abc", "abd", "", "x", "caf\u00e9"]
    n = len(sa)
    in_a = _upload_varchar_col(gpu, sa)
    in_b = _upload_varchar_col(gpu, sb)

    # Binary lexicographical LESS_THAN on VARCHAR
    dst_lt, d_lt, d_ltv = _alloc_fixed_dst(gpu, n, TQEX_TCR_BOOL, 1)
    prog_lt = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_VARCHAR, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_VARCHAR, src0=1),
            _instr(TQEX_EOP_LESS_THAN, 2, TQEX_TCR_BOOL, src0=0, src1=1),
        ],
        output_reg=2,
        output_dtype=TQEX_TCR_BOOL,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, engine, prog_lt, [in_a, in_b], dst_lt) == TQEX_EXPR_OK
    gv = _unpack_valid_bits(gpu.download(d_ltv, 1, np.uint64), n)
    gd = gpu.download(d_lt, n, np.uint8)
    assert [None if not gv[i] else bool(gd[i]) for i in range(n)] == [
        False,
        False,
        True,
        False,
        None,
        False,
    ]

    # NULLIF on VARCHAR + byte-mode SUBSTRING to end (imm_u64 = UINT64_MAX)
    dst_s, d_sd, d_so, _, d_sv = _alloc_varchar_dst(gpu, n, 256)
    prog_nv = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_VARCHAR, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_VARCHAR, src0=1),
            _instr(TQEX_EOP_NULLIF, 2, TQEX_TCR_VARCHAR, src0=0, src1=1),
            _instr(
                TQEX_EOP_STRING_SUBSTR,
                3,
                TQEX_TCR_VARCHAR,
                src0=2,
                src1=0xFF,
                src2=0xFF,
                flags=0,
                imm_i64=2,
                imm_u64=(1 << 64) - 1,
            ),
        ],
        output_reg=3,
        output_dtype=TQEX_TCR_VARCHAR,
        num_inputs=2,
        flags=PROG_FLAG_VARCHAR,
    )
    assert _eval_engine(expr_lib, engine, prog_nv, [in_a, in_b], dst_s) == TQEX_EXPR_OK
    assert _decode_varchar_dst(gpu, dst_s, d_sd, d_so, d_sv) == [
        None,
        "bd",
        "bc",
        None,
        None,
        None,
    ]


def test_e4_int128_comparisons_case_coalesce_nullif_unary_and_casts(
    expr_lib: ctypes.CDLL, gpu: GpuRuntime
) -> None:
    a_py = [-(10**25), 0, 10**25, 42, 999]
    b_py = [10**25, 0, -(10**25), 42, -10]
    va = np.array([True, True, True, True, False], dtype=np.bool_)
    in_a = _upload_fixed_col(gpu, _pack_i128_array(a_py), TQEX_TCR_I128, va)
    in_b = _upload_fixed_col(gpu, _pack_i128_array(b_py), TQEX_TCR_I128)
    n = len(a_py)

    # CASE WHEN a < b THEN ABS(a) ELSE COALESCE(NULLIF(a, b), b) END -> CAST to F64
    dst_f, d_f, d_fv = _alloc_fixed_dst(gpu, n, TQEX_TCR_F64, 8)
    prog = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I128, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I128, src0=1),
            _instr(TQEX_EOP_LESS_THAN, 2, TQEX_TCR_BOOL, src0=0, src1=1),
            _instr(TQEX_EOP_ABS, 3, TQEX_TCR_I128, src0=0),
            _instr(TQEX_EOP_NULLIF, 4, TQEX_TCR_I128, src0=0, src1=1),
            _instr(TQEX_EOP_COALESCE, 5, TQEX_TCR_I128, src0=4, src1=1),
            _instr(TQEX_EOP_CASE_WHEN, 6, TQEX_TCR_I128, src0=2, src1=3, src2=5),
            _instr(TQEX_EOP_CAST, 7, TQEX_TCR_F64, src0=6),
        ],
        output_reg=7,
        output_dtype=TQEX_TCR_F64,
        num_inputs=2,
        flags=PROG_FLAG_INT128,
    )
    assert _eval_engine(expr_lib, "E4", prog, [in_a, in_b], dst_f) == TQEX_EXPR_OK
    got_f = gpu.download(d_f, n, np.float64)
    got_v = _unpack_valid_bits(gpu.download(d_fv, 1, np.uint64), n)
    assert bool(np.all(got_v))
    # row0: -1e25 < 1e25 -> ABS(-1e25) = 1e25
    # row1: 0 < 0 false -> NULLIF(0, 0)=NULL -> COALESCE(NULL, 0)=0
    # row2: 1e25 < -1e25 false -> NULLIF(1e25, -1e25)=1e25
    # row3: 42 < 42 false -> NULLIF(42, 42)=NULL -> COALESCE(NULL, 42)=42
    # row4: NULL < -10 = NULL (false) -> NULLIF(NULL, -10)=NULL -> COALESCE(NULL, -10)=-10
    np.testing.assert_allclose(got_f, np.array([1e25, 0.0, 1e25, 42.0, -10.0]), rtol=1e-12)

    # INT128_MIN NEG / ABS overflow -> TQEX_EXPR_OVERFLOW_OUT_OF_RANGE
    int128_min = -(1 << 127)
    in_min = _upload_fixed_col(gpu, _pack_i128_array([int128_min, 1]), TQEX_TCR_I128)
    dst_128, _, _ = _alloc_fixed_dst(gpu, 2, TQEX_TCR_I128, 16)
    for op in (TQEX_EOP_NEG, TQEX_EOP_ABS):
        prog_ov = _build_program(
            [
                _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I128, src0=0),
                _instr(op, 1, TQEX_TCR_I128, src0=0),
            ],
            output_reg=1,
            output_dtype=TQEX_TCR_I128,
            num_inputs=1,
            flags=PROG_FLAG_INT128,
        )
        assert _eval_engine(expr_lib, "E4", prog_ov, [in_min], dst_128) == TQEX_EXPR_OVERFLOW_OUT_OF_RANGE

    # CAST(F64 -> I128) round-half-away-from-zero and large magnitude (~1e25)
    fvals = np.array([2.5, -2.5, 1e25, -1e25, 0.0], dtype=np.float64)
    in_fv = _upload_fixed_col(gpu, fvals, TQEX_TCR_F64)
    dst_c128, d_c128, _ = _alloc_fixed_dst(gpu, 5, TQEX_TCR_I128, 16)
    prog_f2i = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_F64, src0=0),
            _instr(TQEX_EOP_CAST, 1, TQEX_TCR_I128, src0=0),
        ],
        output_reg=1,
        output_dtype=TQEX_TCR_I128,
        num_inputs=1,
        flags=PROG_FLAG_INT128,
    )
    assert _eval_engine(expr_lib, "E4", prog_f2i, [in_fv], dst_c128) == TQEX_EXPR_OK
    got_c = gpu.download(d_c128, 5, _i128_dtype())
    assert _pair_to_i128(int(got_c["lo"][0]), int(got_c["hi"][0])) == 3
    assert _pair_to_i128(int(got_c["lo"][1]), int(got_c["hi"][1])) == -3
    assert abs(_pair_to_i128(int(got_c["lo"][2]), int(got_c["hi"][2])) - int(1e25)) < 10**10
    assert abs(_pair_to_i128(int(got_c["lo"][3]), int(got_c["hi"][3])) + int(1e25)) < 10**10
    assert _pair_to_i128(int(got_c["lo"][4]), int(got_c["hi"][4])) == 0


def test_e3_large_batch_100k_tail_mask_and_validity(expr_lib: ctypes.CDLL, gpu: GpuRuntime) -> None:
    n = 100_005
    rng = np.random.default_rng(777)
    a = rng.integers(-10_000, 10_000, size=n, dtype=np.int64)
    b = rng.integers(-10_000, 10_000, size=n, dtype=np.int64)
    va = rng.random(n) > 0.15
    in_a = _upload_fixed_col(gpu, a, TQEX_TCR_I64, va)
    in_b = _upload_fixed_col(gpu, b, TQEX_TCR_I64)
    dst, d_out, d_val = _alloc_fixed_dst(gpu, n, TQEX_TCR_I64, 8)
    prog = _build_program(
        [
            _instr(TQEX_EOP_COLUMN, 0, TQEX_TCR_I64, src0=0),
            _instr(TQEX_EOP_COLUMN, 1, TQEX_TCR_I64, src0=1),
            _instr(TQEX_EOP_MULTIPLY, 2, TQEX_TCR_I64, src0=0, src1=1, flags=FLAG_CHECKED),
            _instr(TQEX_EOP_ADD, 3, TQEX_TCR_I64, src0=2, src1=1, flags=FLAG_CHECKED),
        ],
        output_reg=3,
        output_dtype=TQEX_TCR_I64,
        num_inputs=2,
    )
    assert _eval_engine(expr_lib, "E3", prog, [in_a, in_b], dst) == TQEX_EXPR_OK
    got = gpu.download(d_out, n, np.int64)
    words = gpu.download(d_val, (n + 63) // 64, np.uint64)
    assert (int(words[-1]) >> (n & 63)) == 0
    gv = _unpack_valid_bits(words, n)
    np.testing.assert_array_equal(gv, va)
    expected = np.where(va, a * b + b, 0)
    np.testing.assert_array_equal(got, expected)

