# SPDX-License-Identifier: Apache-2.0
"""Pure-ctypes C ABI tests for OP1 scan/filter/expr general polish:
  1. CTA-SMEM cooperative FOR_BP (INT8/INT16 unaligned + INT32/INT64 + bw>32 + NULLs)
     & aligned UNCOMPRESSED decoding across E3 VM, TinyAlu, and E5 Mode F0.
  2. Bytecode pattern-fused integer IN / NOT IN / NOT(IN) with exact 3VL NULLs,
     signed/unsigned boundaries, negative bases, wide-span fallback, and literal-free
     JIT cache reuse (DS=0 & DS=1).
  3. Compressed-direct FIXED_COMP_REF `tenzza_expr_eval_in_list` with SMEM small-list
     staging (<=256 keys), large-list (>256 keys), and warp-ballot validity packing.
"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np
import pytest

from tests.c_abi import test_expr_e3_e4_c_api as vm

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_LIB = Path(
    os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    or str(REPO_ROOT / "engine" / "build" / "libtenzza_engine.so")
)

TENZZA_STORAGE_FIXED_COMP_REF = 1
TENZZA_STORAGE_VARCHAR_NATIVE_REF = 2
TENZZA_VALID_ALL_VALID = 0
TENZZA_VALID_ALL_NULL = 1
TENZZA_VALID_BITMASK = 2

TENZZA_VNATIVE_SEG_LOCAL_DICT = 0

TENZZA_FIXED_SEG_CONST_VAL = 0
TENZZA_FIXED_SEG_CONST_ALL_NULL = 1
TENZZA_FIXED_SEG_RLE = 2
TENZZA_FIXED_SEG_BITPACKING = 3
TENZZA_FIXED_SEG_UNCOMPRESSED = 4

TENZZA_BP_CONSTANT = 2
TENZZA_BP_CONSTANT_DELTA = 3
TENZZA_BP_DELTA_FOR = 4
TENZZA_BP_FOR = 5

FLAG_DISABLE_SPECIALIZATIONS = 1 << 2


class TenzzaColKey(ct.Structure):
    _fields_ = [
        ("table_hash", ct.c_uint64),
        ("row_count", ct.c_uint64),
        ("col_idx", ct.c_uint32),
        ("flags", ct.c_uint32),
    ]


class TenzzaFixedCompSegInput(ct.Structure):
    _fields_ = [
        ("row_start", ct.c_uint64),
        ("row_count", ct.c_uint32),
        ("encoding", ct.c_int32),
        ("src_width", ct.c_uint8),
        ("is_signed", ct.c_uint8),
        ("seg_has_null", ct.c_uint8),
        ("valid_kind", ct.c_uint8),
        ("const_val", ct.c_int64),
        ("min_val", ct.c_int64),
        ("max_val", ct.c_int64),
        ("has_minmax", ct.c_int32),
        ("entry_count", ct.c_uint32),
        ("aux_off", ct.c_uint32),
        ("payload_bytes", ct.c_uint32),
        ("payload_ptr", ct.c_void_p),
        ("valid_bytes", ct.c_uint32),
        ("_pad", ct.c_uint32),
        ("valid_bits_ptr", ct.c_void_p),
    ]


class TenzzaColumnStoreAPI(ct.Structure):
    _fields_ = [
        ("has_col", ct.c_void_p),
        ("upload_fixed", ct.c_void_p),
        ("upload_varchar_flat", ct.c_void_p),
        ("upload_varchar_comp", ct.c_void_p),
        ("clear_all", ct.c_void_p),
        ("resident_bytes", ct.c_void_p),
        ("dict_builder_create", ct.c_void_p),
        ("dict_builder_push_dict_seg", ct.c_void_p),
        ("dict_builder_push_fsst_seg", ct.c_void_p),
        ("dict_builder_push_flat_rows", ct.c_void_p),
        ("dict_builder_mark_nulls", ct.c_void_p),
        ("dict_builder_finish", ct.c_void_p),
        ("dict_builder_destroy", ct.c_void_p),
        ("upload_fixed_comp", ct.c_void_p),
        ("upload_varchar_native_comp", ct.c_void_p),
        ("get_storage_stats", ct.c_void_p),
        ("gpu_decompress_batch", ct.c_void_p),
        ("arena_pool_stats", ct.c_void_p),
        ("invalidate_table", ct.c_void_p),
        ("evict_to_free", ct.c_void_p),
        ("set_table_pinned", ct.c_void_p),
        ("pinned_bytes", ct.c_void_p),
        ("warmup_runtime", ct.c_void_p),
        ("upload_tzdb_fixed_col", ct.c_void_p),
        ("upload_tzdb_varchar_col", ct.c_void_p),
        ("upload_tzdb_fixed_stream", ct.c_void_p),
        ("upload_tzdb_varchar_stream", ct.c_void_p),
    ]


class TenzzaVarcharNativeSegInput(ct.Structure):
    _fields_ = [
        ("row_start", ct.c_uint64),
        ("row_count", ct.c_uint32),
        ("encoding", ct.c_int32),
        ("bit_width", ct.c_uint8),
        ("has_symtable", ct.c_uint8),
        ("seg_has_null", ct.c_uint8),
        ("valid_kind", ct.c_uint8),
        ("num_entries", ct.c_uint32),
        ("empty_code", ct.c_uint32),
        ("packed_bytes", ct.c_uint32),
        ("packed_ptr", ct.c_void_p),
        ("idx_count", ct.c_uint32),
        ("bytes_len", ct.c_uint32),
        ("idx_ptr", ct.c_void_p),
        ("bytes_ptr", ct.c_void_p),
        ("fsst_sym_table", ct.c_void_p),
        ("fsst_sym_len", ct.c_void_p),
        ("fsst_sym_utf8_len", ct.c_void_p),
        ("fsst_sym_has_nl", ct.c_void_p),
        ("valid_bytes", ct.c_uint32),
        ("_pad", ct.c_uint32),
        ("valid_bits_ptr", ct.c_void_p),
    ]


UPLOAD_FIXED_COMP_FN = ct.CFUNCTYPE(
    ct.c_int,
    TenzzaColKey,
    ct.POINTER(TenzzaFixedCompSegInput),
    ct.c_uint32,
    ct.c_uint64,
    ct.c_int32,
    ct.c_int32,
    ct.c_int32,
)
UPLOAD_VNATIVE_FN = ct.CFUNCTYPE(
    ct.c_int,
    TenzzaColKey,
    ct.POINTER(TenzzaVarcharNativeSegInput),
    ct.c_uint32,
    ct.c_uint64,
    ct.c_int32,
)
INVALIDATE_TABLE_FN = ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.POINTER(ct.c_uint64))


@pytest.fixture(scope="module")
def expr_lib() -> ct.CDLL:
    assert "torch" not in sys.modules, "test module must never import torch"
    if not ENGINE_LIB.is_file():
        pytest.skip(f"Missing {ENGINE_LIB}; build native library first")
    lib = ct.CDLL(str(ENGINE_LIB))
    vm_sig = [
        ct.POINTER(vm.TenzzaExprProgramDesc),
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_uint32,
        ct.c_void_p,
        ct.c_uint32,
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_int32,
    ]
    lib.tenzza_expr_eval_vm.argtypes = vm_sig
    lib.tenzza_expr_eval_vm.restype = ct.c_int32
    lib.tenzza_expr_eval_tiny_alu.argtypes = [
        ct.POINTER(vm.TenzzaExprProgramDesc),
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_uint32,
        ct.c_void_p,
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_int32,
    ]
    lib.tenzza_expr_eval_tiny_alu.restype = ct.c_int32
    lib.tenzza_expr_eval_bitmask_sip.argtypes = [
        ct.POINTER(vm.TenzzaExprProgramDesc),
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_uint32,
        ct.c_uint64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_uint32,
        ct.c_void_p,
        ct.POINTER(ct.c_uint64),
        ct.c_int32,
    ]
    lib.tenzza_expr_eval_bitmask_sip.restype = ct.c_int32
    lib.tenzza_expr_eval_in_list.argtypes = [
        ct.POINTER(vm.TenzzaColumnView),
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_uint8,
        ct.c_uint8,
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_int32,
    ]
    lib.tenzza_expr_eval_in_list.restype = ct.c_int32
    lib.tenzza_storage_column_store_api.argtypes = []
    lib.tenzza_storage_column_store_api.restype = ct.POINTER(TenzzaColumnStoreAPI)
    return lib


@pytest.fixture
def gpu(expr_lib: ct.CDLL):
    rt = vm.GpuRuntime(expr_lib)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


def _make_instr(
    opcode: int,
    result_type: int,
    dst: int,
    src0: int = 0,
    src1: int = 0,
    src2: int = 0,
    flags: int = 0,
    aux_u8: int = 0,
    imm_i64: int = 0,
    imm_u64: int = 0,
) -> vm.TenzzaExprInstr:
    return vm.TenzzaExprInstr(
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


def _make_program(
    instrs: list[vm.TenzzaExprInstr],
    output_reg: int,
    output_dtype: int,
    num_inputs: int,
    max_live_regs: int,
    flags: int = 0,
) -> vm.TenzzaExprProgramDesc:
    prog = vm.TenzzaExprProgramDesc()
    prog.num_instructions = len(instrs)
    prog.output_reg = output_reg
    prog.output_dtype = output_dtype
    prog.num_inputs = num_inputs
    prog.max_live_regs = max_live_regs
    prog.flags = flags
    for i, ins in enumerate(instrs):
        prog.instructions[i] = ins
    return prog


def _make_col_view(
    dtype: int,
    row_count: int,
    data: int | None = None,
    valid: int | None = None,
    has_nulls: int = 0,
) -> vm.TenzzaColumnView:
    return vm._make_col_view(
        dtype=dtype,
        row_count=row_count,
        data=data,
        valid_bits=valid,
        has_nulls=has_nulls,
    )


def _pack_valid_bits(valid: np.ndarray) -> np.ndarray:
    return vm._pack_valid_bits(valid)


def _unpack_bits(words: np.ndarray, n: int) -> np.ndarray:
    return vm._unpack_valid_bits(words, n)


def _pack_raw_le(val: int, width: int) -> bytes:
    mask = (1 << (width * 8)) - 1
    u = val & mask
    return u.to_bytes(width, "little", signed=False)


def _encode_bp_segment(
    values: np.ndarray,
    width: int,
    is_signed: bool,
    group_modes: list[int] | None = None,
    force_unaligned_pad: int = 0,
) -> tuple[bytes, int, int]:
    """Builds a valid TENZZA_FIXED_SEG_BITPACKING payload with optional unaligned offset."""
    n = len(values)
    group_size = 2048
    num_groups = (n + group_size - 1) // group_size
    buf = bytearray(b"\x00" * force_unaligned_pad)
    metas: list[int] = []
    mask = (1 << (width * 8)) - 1
    for g in range(num_groups):
        lo = g * group_size
        hi = min(n, lo + group_size)
        gvals = [int(v) for v in values[lo:hi]]
        mode = (
            group_modes[g % len(group_modes)]
            if group_modes is not None
            else TENZZA_BP_FOR
        )
        off = len(buf)
        assert off < (1 << 24)
        metas.append(((mode & 0xFF) << 24) | off)
        if mode == TENZZA_BP_CONSTANT:
            buf.extend(_pack_raw_le(gvals[0], width))
        elif mode == TENZZA_BP_CONSTANT_DELTA:
            delta = (gvals[1] - gvals[0]) if len(gvals) > 1 else 0
            buf.extend(_pack_raw_le(gvals[0], width))
            buf.extend(_pack_raw_le(delta, width))
        elif mode == TENZZA_BP_FOR:
            frame = min(gvals)
            deltas = [(v - frame) & mask for v in gvals]
            max_d = max(deltas) if deltas else 0
            bw = max_d.bit_length()
            if bw > width * 8:
                bw = width * 8
            buf.extend(_pack_raw_le(frame, width))
            buf.extend(_pack_raw_le(bw, width))
            if bw > 0:
                nsubs = (len(gvals) + 31) // 32
                for sb in range(nsubs):
                    words = [0] * bw
                    for lane in range(32):
                        gi = sb * 32 + lane
                        dv = deltas[gi] if gi < len(deltas) else 0
                        bp = lane * bw
                        wi = bp >> 5
                        sh = bp & 31
                        words[wi] |= (dv << sh) & 0xFFFFFFFF
                        if sh + bw > 32:
                            words[wi + 1] |= (dv >> (32 - sh)) & 0xFFFFFFFF
                        if sh + bw > 64:
                            words[wi + 2] |= (dv >> (64 - sh)) & 0xFFFFFFFF
                    for wv in words:
                        buf.extend(struct.pack("<I", wv))
        elif mode == TENZZA_BP_DELTA_FOR:
            init_d = gvals[0]
            steps = [(gvals[i] - gvals[i - 1]) if i > 0 else 0 for i in range(len(gvals))]
            frame = min(steps)
            ud = [(s - frame) & mask for s in steps]
            max_d = max(ud) if ud else 0
            bw = max(1, max_d.bit_length())
            if bw > width * 8:
                bw = width * 8
            buf.extend(_pack_raw_le(frame, width))
            buf.extend(_pack_raw_le(bw, width))
            buf.extend(_pack_raw_le(init_d, width))
            nsubs = (len(gvals) + 31) // 32
            for sb in range(nsubs):
                words = [0] * bw
                for lane in range(32):
                    gi = sb * 32 + lane
                    dv = ud[gi] if gi < len(ud) else 0
                    bp = lane * bw
                    wi = bp >> 5
                    sh = bp & 31
                    words[wi] |= (dv << sh) & 0xFFFFFFFF
                    if sh + bw > 32:
                        words[wi + 1] |= (dv >> (32 - sh)) & 0xFFFFFFFF
                    if sh + bw > 64:
                        words[wi + 2] |= (dv >> (64 - sh)) & 0xFFFFFFFF
                for wv in words:
                    buf.extend(struct.pack("<I", wv))
        else:
            raise ValueError(f"Unsupported mode {mode}")

    # Group metadata directory stored in reverse order right before aux_off.
    while (len(buf) & 3) != 0:
        buf.append(0)
    for m in reversed(metas):
        buf.extend(struct.pack("<I", m))
    aux_off = len(buf)
    return bytes(buf), aux_off, num_groups


def _upload_fixed_comp_col(
    lib: ct.CDLL,
    table_hash: int,
    col_idx: int,
    dtype: int,
    width: int,
    is_signed: bool,
    seg_specs: list[tuple[int, bytes, int, int, int, np.ndarray | None, int]],
) -> tuple[vm.TenzzaColumnView, list[object]]:
    """Uploads multi-segment FIXED_COMP_REF col; seg_spec = (encoding, payload, aux_off, entry_cnt, row_cnt, valid_arr, const_val)."""
    api = lib.tenzza_storage_column_store_api().contents
    upload_fn = UPLOAD_FIXED_COMP_FN(api.upload_fixed_comp)
    keepalive: list[object] = []
    segs = (TenzzaFixedCompSegInput * len(seg_specs))()
    row_start = 0
    any_null = 0
    for i, (enc, payload, aux_off, entry_cnt, rcnt, valid_arr, cval) in enumerate(seg_specs):
        p_arr = np.frombuffer(payload, dtype=np.uint8).copy() if payload else np.zeros(1, dtype=np.uint8)
        keepalive.append(p_arr)
        vkind = TENZZA_VALID_ALL_VALID
        vbytes = 0
        vptr = 0
        shn = 0
        if valid_arr is not None:
            if not np.any(valid_arr):
                vkind = TENZZA_VALID_ALL_NULL
                shn = 1
                any_null = 1
            elif not np.all(valid_arr):
                vkind = TENZZA_VALID_BITMASK
                vbits = _pack_valid_bits(valid_arr)
                keepalive.append(vbits)
                vbytes = vbits.nbytes
                vptr = vbits.ctypes.data
                shn = 1
                any_null = 1
        if enc == TENZZA_FIXED_SEG_CONST_ALL_NULL:
            vkind = TENZZA_VALID_ALL_NULL
            shn = 1
            any_null = 1
        segs[i] = TenzzaFixedCompSegInput(
            row_start=row_start,
            row_count=rcnt,
            encoding=enc,
            src_width=width,
            is_signed=1 if is_signed else 0,
            seg_has_null=shn,
            valid_kind=vkind,
            const_val=cval,
            min_val=0,
            max_val=0,
            has_minmax=0,
            entry_count=entry_cnt,
            aux_off=aux_off,
            payload_bytes=len(payload),
            payload_ptr=p_arr.ctypes.data if payload else 0,
            valid_bytes=vbytes,
            valid_bits_ptr=vptr,
        )
        row_start += rcnt

    key = TenzzaColKey(table_hash=table_hash, row_count=row_start, col_idx=col_idx, flags=0)
    rc = upload_fn(key, segs, len(seg_specs), row_start, width, 1 if is_signed else 0, any_null)
    assert rc == 0, f"upload_fixed_comp failed with rc={rc}"

    view = vm.TenzzaColumnView()
    view.row_count = row_start
    view.dtype = dtype
    view.storage_kind = TENZZA_STORAGE_FIXED_COMP_REF
    view.has_nulls = any_null
    view.store_table_hash = table_hash
    view.store_table_rows = row_start
    view.store_col_idx = col_idx
    return view, keepalive


def _invalidate_table(lib: ct.CDLL, table_hash: int) -> None:
    api = lib.tenzza_storage_column_store_api().contents
    inv_fn = INVALIDATE_TABLE_FN(api.invalidate_table)
    freed = ct.c_uint64(0)
    inv_fn(table_hash, ct.byref(freed))


def _build_in_prog(
    dtype: int,
    consts: list[int | None],
    is_not_in: bool = False,
    wrap_not: bool = False,
    flags: int = 0,
) -> vm.TenzzaExprProgramDesc:
    """Builds standard bytecode DAG for col IN/NOT IN (consts) with 1 column load."""
    ins: list[vm.TenzzaExprInstr] = [
        _make_instr(vm.TENZZA_EOP_COLUMN, dtype, 0, src0=0),
    ]
    cmp_op = vm.TENZZA_EOP_NOT_EQUAL if is_not_in else vm.TENZZA_EOP_EQUAL
    fold_op = vm.TENZZA_EOP_AND if is_not_in else vm.TENZZA_EOP_OR
    acc_reg = -1
    for i, c in enumerate(consts):
        c_reg = 1
        if c is None:
            ins.append(
                _make_instr(
                    vm.TENZZA_EOP_CONSTANT, dtype, c_reg, flags=vm.FLAG_CONST_NULL
                )
            )
        else:
            if dtype in (
                vm.TENZZA_DTYPE_U8,
                vm.TENZZA_DTYPE_U16,
                vm.TENZZA_DTYPE_U32,
                vm.TENZZA_DTYPE_U64,
            ):
                uval = int(c) & ((1 << 64) - 1)
                ival = struct.unpack("<q", struct.pack("<Q", uval))[0]
                ins.append(
                    _make_instr(
                        vm.TENZZA_EOP_CONSTANT, dtype, c_reg, imm_i64=ival, imm_u64=uval
                    )
                )
            else:
                ins.append(
                    _make_instr(vm.TENZZA_EOP_CONSTANT, dtype, c_reg, imm_i64=int(c))
                )
        cmp_reg = 2 if acc_reg != 2 else 3
        ins.append(_make_instr(cmp_op, vm.TENZZA_DTYPE_BOOL, cmp_reg, src0=0, src1=c_reg))
        if i == 0:
            acc_reg = cmp_reg
        else:
            nxt = 2 if cmp_reg == 3 else 3
            ins.append(
                _make_instr(fold_op, vm.TENZZA_DTYPE_BOOL, nxt, src0=acc_reg, src1=cmp_reg)
            )
            acc_reg = nxt
    if wrap_not:
        nxt = 2 if acc_reg == 3 else 3
        ins.append(_make_instr(vm.TENZZA_EOP_NOT, vm.TENZZA_DTYPE_BOOL, nxt, src0=acc_reg))
        acc_reg = nxt
    return _make_program(
        ins,
        output_reg=acc_reg,
        output_dtype=vm.TENZZA_DTYPE_BOOL,
        num_inputs=1,
        max_live_regs=4,
        flags=flags,
    )


def _eval_all_engines_bitmask(
    lib: ct.CDLL,
    gpu: vm.GpuRuntime,
    prog_ds0: vm.TenzzaExprProgramDesc,
    prog_ds1: vm.TenzzaExprProgramDesc,
    views: list[vm.TenzzaColumnView],
    n: int,
    expected_mask: np.ndarray,
    tag: str,
) -> None:
    arr_views = (vm.TenzzaColumnView * len(views))(*views)
    nwords = (n + 63) // 64
    d_bits = gpu.alloc(nwords * 8)

    # 1. E3 VM (DS=1 direct bitmask)
    dst = vm.TenzzaColumnView()
    dst.dtype = vm.TENZZA_DTYPE_BOOL
    dst.storage_kind = vm.TENZZA_STORAGE_FLAT
    dst.row_count = n
    dst.d_valid_bits = d_bits
    rc = lib.tenzza_expr_eval_vm(ct.byref(prog_ds1), arr_views, len(views), None, 0, ct.byref(dst), 0)
    assert rc == vm.TENZZA_EXPR_OK, f"{tag} E3 DS=1 failed rc={rc}"
    got = _unpack_bits(gpu.download(d_bits, (nwords,), np.uint64), n)
    np.testing.assert_array_equal(got, expected_mask, err_msg=f"{tag} E3 DS=1 mismatch")

    # 2. TinyAlu (direct bitmask)
    d_bits_t = gpu.alloc(nwords * 8)
    dst_t = vm.TenzzaColumnView()
    dst_t.dtype = vm.TENZZA_DTYPE_BOOL
    dst_t.storage_kind = vm.TENZZA_STORAGE_FLAT
    dst_t.row_count = n
    dst_t.d_valid_bits = d_bits_t
    rc_t = lib.tenzza_expr_eval_tiny_alu(ct.byref(prog_ds0), arr_views, len(views), None, ct.byref(dst_t), 0)
    if rc_t == vm.TENZZA_EXPR_OK:
        got_t = _unpack_bits(gpu.download(d_bits_t, (nwords,), np.uint64), n)
        np.testing.assert_array_equal(got_t, expected_mask, err_msg=f"{tag} TinyAlu mismatch")

    # 3. E5 Mode F0 (bitmask + fused popcount; wait for async NVRTC compile so F0 executes!)
    d_bits_f0 = gpu.alloc(nwords * 8)
    pop = ct.c_uint64(0)
    rc_f0 = vm.TENZZA_EXPR_ERR_UNSUPPORTED
    for _ in range(100):
        rc_f0 = lib.tenzza_expr_eval_bitmask_sip(
            ct.byref(prog_ds0), arr_views, len(views), n, None, None, 0, d_bits_f0, ct.byref(pop), 0
        )
        if rc_f0 == vm.TENZZA_EXPR_OK:
            break
        time.sleep(0.02)
    assert rc_f0 == vm.TENZZA_EXPR_OK, f"{tag} E5 Mode F0 did not execute (rc={rc_f0})"
    got_f0 = _unpack_bits(gpu.download(d_bits_f0, (nwords,), np.uint64), n)
    np.testing.assert_array_equal(got_f0, expected_mask, err_msg=f"{tag} E5 F0 mismatch")
    assert pop.value == int(np.sum(expected_mask)), f"{tag} E5 F0 popcount mismatch"


def test_for_bp_smem_and_uncompressed_widths_alignment_and_nulls(
    expr_lib: ct.CDLL, gpu: vm.GpuRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers INT8/INT16 unaligned FOR_BP offsets, INT32/INT64 (bw<=32 & bw>32),
    BP_CONSTANT, BP_CONSTANT_DELTA, DELTA_FOR, UNCOMPRESSED, CONST_VAL, NULL bitmasks,
    and tail tiles across E3 DS=1, TinyAlu, and E5 Mode F0."""
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "1024")
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    rng = np.random.default_rng(42)
    # 131,203 rows > Mode F0 threshold and non-multiple of 64 / 256 / 1024 / 2048.
    n_seg0 = 65_536
    n_seg1 = 65_667
    n = n_seg0 + n_seg1
    tbl_hash = 0x0B10_0001

    try:
        # Col 0: INT8 FOR_BP with force_unaligned_pad=1 + mixed BP_CONSTANT & BP_CONSTANT_DELTA + NULLs
        v_i8_0 = rng.integers(-20, 40, size=n_seg0, dtype=np.int8)
        for g in range(0, n_seg0, 2048):
            if (g // 2048) % 4 == 1:
                v_i8_0[g : g + 2048] = 17
            elif (g // 2048) % 4 == 2:
                v_i8_0[g : g + 2048] = np.int8(5)
        p_i8_0, aux0, ng0 = _encode_bp_segment(
            v_i8_0,
            1,
            True,
            [TENZZA_BP_FOR, TENZZA_BP_CONSTANT, TENZZA_BP_CONSTANT_DELTA, TENZZA_BP_FOR],
            force_unaligned_pad=1,
        )
        v_i8_1 = rng.integers(-10, 20, size=n_seg1, dtype=np.int8)
        val_i8_1 = (np.arange(n_seg1) % 7) != 0
        p_i8_1 = v_i8_1.tobytes()
        col_i8, _k0 = _upload_fixed_comp_col(
            expr_lib,
            tbl_hash,
            0,
            vm.TENZZA_DTYPE_I8,
            1,
            True,
            [
                (TENZZA_FIXED_SEG_BITPACKING, p_i8_0, aux0, ng0, n_seg0, None, 0),
                (TENZZA_FIXED_SEG_UNCOMPRESSED, p_i8_1, 0, 0, n_seg1, val_i8_1, 0),
            ],
        )
        full_i8 = np.concatenate([v_i8_0, v_i8_1])
        valid_i8 = np.concatenate([np.ones(n_seg0, dtype=np.bool_), val_i8_1])

        # Col 1: INT16 FOR_BP with force_unaligned_pad=2 + NULL bitmask + CONST_VAL tail segment
        v_i16_0 = rng.integers(-5, 30, size=n_seg0, dtype=np.int16)
        val_i16_0 = (np.arange(n_seg0) % 11) != 0
        p_i16_0, aux1, ng1 = _encode_bp_segment(v_i16_0, 2, True, [TENZZA_BP_FOR], force_unaligned_pad=2)
        col_i16, _k1 = _upload_fixed_comp_col(
            expr_lib,
            tbl_hash,
            1,
            vm.TENZZA_DTYPE_I16,
            2,
            True,
            [
                (TENZZA_FIXED_SEG_BITPACKING, p_i16_0, aux1, ng1, n_seg0, val_i16_0, 0),
                (TENZZA_FIXED_SEG_CONST_VAL, b"", 0, 0, n_seg1, None, 2),
            ],
        )
        full_i16 = np.concatenate([v_i16_0, np.full(n_seg1, 2, dtype=np.int16)])
        valid_i16 = np.concatenate([val_i16_0, np.ones(n_seg1, dtype=np.bool_)])

        # Col 2: INT64 FOR_BP with bw > 32 (triggers bp_mode=6 meta-only fallback on 1024-row tile)
        v_i64 = rng.integers(0, 1 << 40, size=n, dtype=np.int64)
        p_i64, aux2, ng2 = _encode_bp_segment(v_i64, 8, True, [TENZZA_BP_FOR])
        col_i64, _k2 = _upload_fixed_comp_col(
            expr_lib,
            tbl_hash,
            2,
            vm.TENZZA_DTYPE_I64,
            8,
            True,
            [(TENZZA_FIXED_SEG_BITPACKING, p_i64, aux2, ng2, n, None, 0)],
        )

        # Col 3: INT32 DELTA_FOR (exercises has_delta_for=1 path alongside FOR_BP)
        v_dfor = np.cumsum(rng.integers(0, 8, size=n, dtype=np.int32), dtype=np.int32)
        p_dfor, aux3, ng3 = _encode_bp_segment(v_dfor, 4, True, [TENZZA_BP_DELTA_FOR])
        col_dfor, _k3 = _upload_fixed_comp_col(
            expr_lib,
            tbl_hash,
            3,
            vm.TENZZA_DTYPE_I32,
            4,
            True,
            [(TENZZA_FIXED_SEG_BITPACKING, p_dfor, aux3, ng3, n, None, 0)],
        )

        # Filter 1: INT8 col > 0
        p0_ds0 = _make_program(
            [
                _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I8, 0, src0=0),
                _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I8, 1, imm_i64=0),
                _make_instr(vm.TENZZA_EOP_GREATER_THAN, vm.TENZZA_DTYPE_BOOL, 2, src0=0, src1=1),
            ],
            output_reg=2,
            output_dtype=vm.TENZZA_DTYPE_BOOL,
            num_inputs=1,
            max_live_regs=3,
        )
        p0_ds1 = _make_program(
            list(p0_ds0.instructions[: p0_ds0.num_instructions]),
            output_reg=2,
            output_dtype=vm.TENZZA_DTYPE_BOOL,
            num_inputs=1,
            max_live_regs=3,
            flags=FLAG_DISABLE_SPECIALIZATIONS,
        )
        _eval_all_engines_bitmask(expr_lib, gpu, p0_ds0, p0_ds1, [col_i8], n, valid_i8 & (full_i8 > 0), "i8_gt_0")

        # Filter 2: INT16 IN (-1, 0, 1, 2, 3, 6)
        in_vals = [-1, 0, 1, 2, 3, 6]
        p1_ds0 = _build_in_prog(vm.TENZZA_DTYPE_I16, in_vals, is_not_in=False, flags=0)
        p1_ds1 = _build_in_prog(
            vm.TENZZA_DTYPE_I16, in_vals, is_not_in=False, flags=FLAG_DISABLE_SPECIALIZATIONS
        )
        exp_i16 = valid_i16 & np.isin(full_i16, np.array(in_vals, dtype=np.int16))
        _eval_all_engines_bitmask(expr_lib, gpu, p1_ds0, p1_ds1, [col_i16], n, exp_i16, "i16_in")

        # Filter 3: INT64 bw>32 > (1 << 39)
        thresh = 1 << 39
        p2_ds0 = _make_program(
            [
                _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I64, 0, src0=0),
                _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 1, imm_i64=thresh),
                _make_instr(vm.TENZZA_EOP_GREATER_THAN, vm.TENZZA_DTYPE_BOOL, 2, src0=0, src1=1),
            ],
            output_reg=2,
            output_dtype=vm.TENZZA_DTYPE_BOOL,
            num_inputs=1,
            max_live_regs=3,
        )
        p2_ds1 = _make_program(
            list(p2_ds0.instructions[: p2_ds0.num_instructions]),
            output_reg=2,
            output_dtype=vm.TENZZA_DTYPE_BOOL,
            num_inputs=1,
            max_live_regs=3,
            flags=FLAG_DISABLE_SPECIALIZATIONS,
        )
        _eval_all_engines_bitmask(expr_lib, gpu, p2_ds0, p2_ds1, [col_i64], n, v_i64 > thresh, "i64_bw40")

        # Filter 4: DELTA_FOR INT32 > 100000
        p3_ds0 = _make_program(
            [
                _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I32, 0, src0=0),
                _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I32, 1, imm_i64=100000),
                _make_instr(vm.TENZZA_EOP_GREATER_THAN, vm.TENZZA_DTYPE_BOOL, 2, src0=0, src1=1),
            ],
            output_reg=2,
            output_dtype=vm.TENZZA_DTYPE_BOOL,
            num_inputs=1,
            max_live_regs=3,
        )
        p3_ds1 = _make_program(
            list(p3_ds0.instructions[: p3_ds0.num_instructions]),
            output_reg=2,
            output_dtype=vm.TENZZA_DTYPE_BOOL,
            num_inputs=1,
            max_live_regs=3,
            flags=FLAG_DISABLE_SPECIALIZATIONS,
        )
        _eval_all_engines_bitmask(expr_lib, gpu, p3_ds0, p3_ds1, [col_dfor], n, v_dfor > 100000, "i32_dfor")
    finally:
        _invalidate_table(expr_lib, tbl_hash)


def test_fused_in_not_in_3vl_boundaries_and_jit_cache_reuse(
    expr_lib: ct.CDLL, gpu: vm.GpuRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests pattern-fused IN/NOT IN/NOT(IN), 3VL NULLs, INT64_MIN/UINT64_MAX wraparound safety,
    wide-span fallback, and literal-free JIT cache reuse across E3 DS=1, TinyAlu, and E5 Mode F0."""
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "1024")
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    n = 131_107
    rng = np.random.default_rng(123)

    # 1. Signed I64: INT64_MIN cluster, negative base, wide span, NULLs
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    vals_s = rng.integers(-10, 20, size=n, dtype=np.int64)
    vals_s[0] = i64_min
    vals_s[1] = i64_min + 3
    vals_s[2] = i64_min + 63
    vals_s[3] = i64_min + 64
    vals_s[4] = i64_max
    vals_s[5] = 50000
    valid_s = (np.arange(n) % 13) != 0
    d_vals_s = gpu.upload(vals_s)
    d_valid_s = gpu.upload(_pack_valid_bits(valid_s))
    v_s = _make_col_view(vm.TENZZA_DTYPE_I64, n, data=d_vals_s, valid=d_valid_s, has_nulls=1)

    cases_s = [
        ("neg_in", [-1, 0, 1, 2, 3, 6], False, False),
        ("not_in", [0, 1, 2], True, False),
        ("not_wrap_in", [0, 1, 2], False, True),
        ("i64_min_cluster", [i64_min, i64_min + 3, i64_min + 63], False, False),
        ("wide_span", [-10, 0, 50000], False, False),
        ("in_with_null", [0, 1, None], False, False),
        ("not_in_with_null", [0, 1, None], True, False),
    ]
    for name, cvals, is_not, wrap_not in cases_s:
        p0 = _build_in_prog(vm.TENZZA_DTYPE_I64, cvals, is_not_in=is_not, wrap_not=wrap_not, flags=0)
        p1 = _build_in_prog(
            vm.TENZZA_DTYPE_I64,
            cvals,
            is_not_in=is_not,
            wrap_not=wrap_not,
            flags=FLAG_DISABLE_SPECIALIZATIONS,
        )
        non_null_c = [c for c in cvals if c is not None]
        has_null_c = any(c is None for c in cvals)
        in_non_null = np.isin(vals_s, np.array(non_null_c, dtype=np.int64))
        if wrap_not:
            assert not has_null_c
            exp = valid_s & (~in_non_null)
        elif not is_not:
            # TRUE iff valid and in non-null list (NULL in list never makes FALSE->TRUE)
            exp = valid_s & in_non_null
        else:
            # NOT IN: if list has NULL, result is FALSE or NULL (never TRUE!)
            exp = np.zeros(n, dtype=np.bool_) if has_null_c else (valid_s & (~in_non_null))
        _eval_all_engines_bitmask(expr_lib, gpu, p0, p1, [v_s], n, exp, f"i64_{name}")

    # 2. Unsigned U64 wraparound safety: {UINT64_MAX-2, UINT64_MAX} must NOT match 0, 1, 2
    u64_max = (1 << 64) - 1
    vals_u = rng.integers(0, 10, size=n, dtype=np.uint64)
    vals_u[0] = np.uint64(u64_max - 2)
    vals_u[1] = np.uint64(u64_max)
    vals_u[2] = np.uint64(0)
    vals_u[3] = np.uint64(1)
    vals_u[4] = np.uint64(u64_max - 3)
    d_vals_u = gpu.upload(vals_u)
    v_u = _make_col_view(vm.TENZZA_DTYPE_U64, n, data=d_vals_u)
    u_set = [u64_max - 2, u64_max]
    pu0 = _build_in_prog(vm.TENZZA_DTYPE_U64, u_set, is_not_in=False, flags=0)
    pu1 = _build_in_prog(
        vm.TENZZA_DTYPE_U64, u_set, is_not_in=False, flags=FLAG_DISABLE_SPECIALIZATIONS
    )
    exp_u = np.isin(vals_u, np.array(u_set, dtype=np.uint64))
    _eval_all_engines_bitmask(expr_lib, gpu, pu0, pu1, [v_u], n, exp_u, "u64_max_wrap")


def test_eval_in_list_compressed_smem_and_ballot(
    expr_lib: ct.CDLL, gpu: vm.GpuRuntime
) -> None:
    """Tests compressed-direct FIXED_COMP_REF `tenzza_expr_eval_in_list` with small (<=256 SMEM)
    and large (>256 global) sorted lists, NULLs, NOT IN, and warp-ballot validity packing."""
    rng = np.random.default_rng(77)
    n = 10_307  # non-multiple of 64 / 256 / 2048
    tbl_hash = 0x0B10_0002
    vals = rng.integers(-500, 1500, size=n, dtype=np.int32)
    valid = (np.arange(n) % 19) != 0
    payload, aux_off, ng = _encode_bp_segment(vals, 4, True, [TENZZA_BP_FOR])

    try:
        col_v, _keep = _upload_fixed_comp_col(
            expr_lib,
            tbl_hash,
            0,
            vm.TENZZA_DTYPE_I32,
            4,
            True,
            [(TENZZA_FIXED_SEG_BITPACKING, payload, aux_off, ng, n, valid, 0)],
        )
        nwords = (n + 63) // 64
        d_out_data = gpu.alloc(n)
        d_out_valid = gpu.alloc(nwords * 8)

        for list_size, is_not, list_has_null in [
            (24, 0, 0),    # SMEM path, IN
            (256, 1, 0),   # SMEM exact boundary, NOT IN
            (320, 0, 1),   # Global path (>256), IN + list NULL
            (320, 1, 1),   # Global path (>256), NOT IN + list NULL
        ]:
            list_arr = rng.integers(-400, 1400, size=list_size, dtype=np.int32)
            d_list = gpu.upload(list_arr)
            list_v = _make_col_view(vm.TENZZA_DTYPE_I32, list_size, data=d_list)
            dst_v = _make_col_view(
                vm.TENZZA_DTYPE_BOOL, n, data=d_out_data, valid=d_out_valid
            )
            rc = expr_lib.tenzza_expr_eval_in_list(
                ct.byref(col_v), ct.byref(list_v), list_has_null, is_not, ct.byref(dst_v), 0
            )
            assert rc == vm.TENZZA_EXPR_OK, f"in_list failed rc={rc}"
            got_b = gpu.download(d_out_data, (n,), np.uint8)
            got_v = _unpack_bits(gpu.download(d_out_valid, (nwords,), np.uint64), n)

            found = np.isin(vals, list_arr)
            exp_v = valid & (found if list_has_null else np.ones(n, dtype=np.bool_))
            exp_b = np.where(exp_v, (~found if is_not else found), False).astype(np.uint8)
            np.testing.assert_array_equal(got_v, exp_v, err_msg=f"valid mismatch K={list_size}")
            np.testing.assert_array_equal(
                got_b[exp_v], exp_b[exp_v], err_msg=f"bool mismatch K={list_size}"
            )
    finally:
        _invalidate_table(expr_lib, tbl_hash)


def _eval_bool_value_and_valid(
    lib: ct.CDLL,
    gpu: vm.GpuRuntime,
    prog_ds0: vm.TenzzaExprProgramDesc,
    prog_ds1: vm.TenzzaExprProgramDesc,
    views: list[vm.TenzzaColumnView],
    n: int,
    exp_val: np.ndarray,
    exp_valid: np.ndarray,
    tag: str,
    require_tiny: bool = True,
) -> None:
    """Evaluates BitmaskOut=false (BOOL data + valid bitmask) on E3 DS=1 & TinyAlu."""
    arr_views = (vm.TenzzaColumnView * len(views))(*views)
    nwords = (n + 63) // 64
    d_data = gpu.alloc(n)
    d_valid = gpu.alloc(nwords * 8)

    # 1. E3 VM (DS=1, BitmaskOut=false -> EvalVmFastSharedKernel with FastBitsetPlan)
    dst = _make_col_view(vm.TENZZA_DTYPE_BOOL, n, data=d_data, valid=d_valid)
    rc = lib.tenzza_expr_eval_vm(ct.byref(prog_ds1), arr_views, len(views), None, 0, ct.byref(dst), 0)
    assert rc == vm.TENZZA_EXPR_OK, f"{tag} E3 DS=1 val+valid failed rc={rc}"
    got_b = gpu.download(d_data, (n,), np.uint8)
    got_v = _unpack_bits(gpu.download(d_valid, (nwords,), np.uint64), n)
    np.testing.assert_array_equal(got_v, exp_valid, err_msg=f"{tag} E3 DS=1 valid mismatch")
    np.testing.assert_array_equal(
        got_b[exp_valid], exp_val[exp_valid].astype(np.uint8), err_msg=f"{tag} E3 DS=1 data mismatch"
    )

    # 2. TinyAlu (DS=0, kBitmaskOut=false -> EvalTinyAluV2Kernel with TINY2_IN_BITSET64)
    d_data_t = gpu.alloc(n)
    d_valid_t = gpu.alloc(nwords * 8)
    dst_t = _make_col_view(vm.TENZZA_DTYPE_BOOL, n, data=d_data_t, valid=d_valid_t)
    rc_t = lib.tenzza_expr_eval_tiny_alu(
        ct.byref(prog_ds0), arr_views, len(views), None, ct.byref(dst_t), 0
    )
    if require_tiny:
        assert rc_t == vm.TENZZA_EXPR_OK, f"{tag} TinyAlu val+valid expected OK got rc={rc_t}"
    if rc_t == vm.TENZZA_EXPR_OK:
        got_bt = gpu.download(d_data_t, (n,), np.uint8)
        got_vt = _unpack_bits(gpu.download(d_valid_t, (nwords,), np.uint64), n)
        np.testing.assert_array_equal(got_vt, exp_valid, err_msg=f"{tag} TinyAlu valid mismatch")
        np.testing.assert_array_equal(
            got_bt[exp_valid],
            exp_val[exp_valid].astype(np.uint8),
            err_msg=f"{tag} TinyAlu data mismatch",
        )


def test_bool_value_and_valid_3vl_null_vs_false(
    expr_lib: ct.CDLL, gpu: vm.GpuRuntime
) -> None:
    """Verifies BitmaskOut=false (both d_data and d_valid_bits) distinguishes SQL 3VL NULL vs FALSE
    on E3 FastBitsetPlan (DS=1) and TinyAlu TINY2_IN_BITSET64 (DS=0)."""
    rng = np.random.default_rng(123)
    n = 4_129  # non-multiple of 64/256
    vals = rng.integers(-4, 10, size=n, dtype=np.int64)
    vals[0] = -1
    vals[1] = 0
    vals[2] = 6
    vals[3] = 7
    valid = (np.arange(n) % 9) != 0
    valid[0] = True
    valid[1] = True
    valid[2] = True
    valid[3] = True
    valid[4] = False  # explicit NULL row with matching underlying value
    vals[4] = 0
    valid[5] = False  # explicit NULL row with non-matching underlying value
    vals[5] = 99

    d_vals = gpu.upload(vals)
    d_val_bits = gpu.upload(_pack_valid_bits(valid))
    col_v = _make_col_view(vm.TENZZA_DTYPE_I64, n, data=d_vals, valid=d_val_bits, has_nulls=1)

    cases: list[tuple[str, list[int | None], bool, bool, bool]] = [
        ("in_clean", [-1, 0, 1, 2, 6], False, False, True),
        ("not_in_clean", [0, 1, 2], True, False, True),
        ("not_wrapped_in_clean", [0, 1, 2], False, True, True),
        ("in_with_null", [0, 1, None], False, False, False),
        ("not_in_with_null", [0, 1, None], True, False, False),
    ]
    for name, cvals, is_not, wrap_not, req_tiny in cases:
        p0 = _build_in_prog(
            vm.TENZZA_DTYPE_I64, cvals, is_not_in=is_not, wrap_not=wrap_not, flags=0
        )
        p1 = _build_in_prog(
            vm.TENZZA_DTYPE_I64,
            cvals,
            is_not_in=is_not,
            wrap_not=wrap_not,
            flags=FLAG_DISABLE_SPECIALIZATIONS,
        )
        non_null_c = [c for c in cvals if c is not None]
        has_null_c = any(c is None for c in cvals)
        in_set = np.isin(vals, np.array(non_null_c, dtype=np.int64))
        if wrap_not:
            exp_valid = valid.copy()
            exp_val = ~in_set
        elif not is_not:
            if has_null_c:
                # x IN (0, 1, NULL): match -> TRUE (valid=1), non-match -> NULL (valid=0)
                exp_valid = valid & in_set
                exp_val = np.ones(n, dtype=np.bool_)
            else:
                exp_valid = valid.copy()
                exp_val = in_set
        else:
            if has_null_c:
                # x NOT IN (0, 1, NULL): match -> FALSE (valid=1), non-match -> NULL (valid=0)
                exp_valid = valid & in_set
                exp_val = np.zeros(n, dtype=np.bool_)
            else:
                exp_valid = valid.copy()
                exp_val = ~in_set
        _eval_bool_value_and_valid(
            expr_lib, gpu, p0, p1, [col_v], n, exp_val, exp_valid, f"3vl_{name}", require_tiny=req_tiny
        )


def test_multi_consumer_fanout_dag_dce_safety(
    expr_lib: ct.CDLL, gpu: vm.GpuRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that an intermediate SSA register with fan-out > 1 inside a fused
    EQ+OR / NOT(IN) / NEQ+AND DAG is NEVER elided by DCE in E3, TinyAlu, or E5 Mode F0."""
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "1024")
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    rng = np.random.default_rng(314)
    n = 4_211
    x = rng.integers(0, 7, size=n, dtype=np.int64)
    y = rng.integers(-5, 6, size=n, dtype=np.int64)
    vx = (np.arange(n) % 13) != 0
    vy = (np.arange(n) % 17) != 0

    d_x = gpu.upload(x)
    d_vx = gpu.upload(_pack_valid_bits(vx))
    d_y = gpu.upload(y)
    d_vy = gpu.upload(_pack_valid_bits(vy))
    col_x = _make_col_view(vm.TENZZA_DTYPE_I64, n, data=d_x, valid=d_vx, has_nulls=1)
    col_y = _make_col_view(vm.TENZZA_DTYPE_I64, n, data=d_y, valid=d_vy, has_nulls=1)

    def _sql_and(a_val, a_v, b_val, b_v):
        # FALSE dominates NULL
        a_f = a_v & (~a_val)
        b_f = b_v & (~b_val)
        out_f = a_f | b_f
        out_t = (a_v & a_val) & (b_v & b_val)
        return out_t, (out_t | out_f)

    def _sql_or(a_val, a_v, b_val, b_v):
        # TRUE dominates NULL
        a_t = a_v & a_val
        b_t = b_v & b_val
        out_t = a_t | b_t
        out_f = (a_v & (~a_val)) & (b_v & (~b_val))
        return out_t, (out_t | out_f)

    # DAG 1 (EQ+OR fan-out > 1): ((x IN (1, 2, 4)) AND (y > 0)) OR (x == 1)
    # r2 = (x == 1) feeds BOTH r5 = (r2 OR (x == 2)) AND final OR!
    def _build_dag1(flags: int):
        ins = [
            _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I64, 0, src0=0),
            _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I64, 1, src0=1),
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=1),
            _make_instr(vm.TENZZA_EOP_EQUAL, vm.TENZZA_DTYPE_BOOL, 2, src0=0, src1=6),  # r2: x == 1 (fan-out 2!)
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=2),
            _make_instr(vm.TENZZA_EOP_EQUAL, vm.TENZZA_DTYPE_BOOL, 3, src0=0, src1=6),
            _make_instr(vm.TENZZA_EOP_OR, vm.TENZZA_DTYPE_BOOL, 4, src0=2, src1=3),     # r4: x IN (1, 2)
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=4),
            _make_instr(vm.TENZZA_EOP_EQUAL, vm.TENZZA_DTYPE_BOOL, 3, src0=0, src1=6),
            _make_instr(vm.TENZZA_EOP_OR, vm.TENZZA_DTYPE_BOOL, 5, src0=4, src1=3),     # r5: x IN (1, 2, 4)
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=0),
            _make_instr(vm.TENZZA_EOP_GREATER_THAN, vm.TENZZA_DTYPE_BOOL, 3, src0=1, src1=6),  # r3: y > 0
            _make_instr(vm.TENZZA_EOP_AND, vm.TENZZA_DTYPE_BOOL, 4, src0=5, src1=3),
            _make_instr(vm.TENZZA_EOP_OR, vm.TENZZA_DTYPE_BOOL, 7, src0=4, src1=2),     # consumes r2 again!
        ]
        return _make_program(ins, 7, vm.TENZZA_DTYPE_BOOL, 2, 8, flags=flags)

    a_val, a_v = _sql_and(np.isin(x, [1, 2, 4]), vx, y > 0, vy)
    e1_val, e1_v = _sql_or(a_val, a_v, x == 1, vx)
    _eval_all_engines_bitmask(
        expr_lib, gpu, _build_dag1(0), _build_dag1(FLAG_DISABLE_SPECIALIZATIONS),
        [col_x, col_y], n, e1_v & e1_val, "fanout_eq_or"
    )
    _eval_bool_value_and_valid(
        expr_lib, gpu, _build_dag1(0), _build_dag1(FLAG_DISABLE_SPECIALIZATIONS),
        [col_x, col_y], n, e1_val, e1_v, "fanout_eq_or_3vl", require_tiny=True
    )

    # DAG 2 (NOT(IN) fan-out > 1): (NOT(x IN (1, 2, 4)) AND (y > 0)) OR ((x IN (1, 2)) AND (y < 0))
    # r4 = (x IN (1, 2)) has fan-out 2: feeds r5 = (r4 OR (x==4)) -> NOT(r5) AND also feeds (r4 AND (y < 0))!
    def _build_dag2(flags: int):
        ins = [
            _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I64, 0, src0=0),
            _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I64, 1, src0=1),
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=1),
            _make_instr(vm.TENZZA_EOP_EQUAL, vm.TENZZA_DTYPE_BOOL, 2, src0=0, src1=6),
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=2),
            _make_instr(vm.TENZZA_EOP_EQUAL, vm.TENZZA_DTYPE_BOOL, 3, src0=0, src1=6),
            _make_instr(vm.TENZZA_EOP_OR, vm.TENZZA_DTYPE_BOOL, 4, src0=2, src1=3),     # r4: x IN (1, 2) (fan-out 2!)
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=4),
            _make_instr(vm.TENZZA_EOP_EQUAL, vm.TENZZA_DTYPE_BOOL, 3, src0=0, src1=6),
            _make_instr(vm.TENZZA_EOP_OR, vm.TENZZA_DTYPE_BOOL, 5, src0=4, src1=3),     # r5: x IN (1, 2, 4)
            _make_instr(vm.TENZZA_EOP_NOT, vm.TENZZA_DTYPE_BOOL, 2, src0=5),            # r2: NOT(x IN (1, 2, 4))
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=0),
            _make_instr(vm.TENZZA_EOP_GREATER_THAN, vm.TENZZA_DTYPE_BOOL, 3, src0=1, src1=6),
            _make_instr(vm.TENZZA_EOP_AND, vm.TENZZA_DTYPE_BOOL, 5, src0=2, src1=3),
            _make_instr(vm.TENZZA_EOP_LESS_THAN, vm.TENZZA_DTYPE_BOOL, 3, src0=1, src1=6),
            _make_instr(vm.TENZZA_EOP_AND, vm.TENZZA_DTYPE_BOOL, 2, src0=4, src1=3),    # consumes r4 again!
            _make_instr(vm.TENZZA_EOP_OR, vm.TENZZA_DTYPE_BOOL, 7, src0=5, src1=2),
        ]
        return _make_program(ins, 7, vm.TENZZA_DTYPE_BOOL, 2, 8, flags=flags)

    l_val, l_v = _sql_and(~np.isin(x, [1, 2, 4]), vx, y > 0, vy)
    r_val, r_v = _sql_and(np.isin(x, [1, 2]), vx, y < 0, vy)
    e2_val, e2_v = _sql_or(l_val, l_v, r_val, r_v)
    _eval_all_engines_bitmask(
        expr_lib, gpu, _build_dag2(0), _build_dag2(FLAG_DISABLE_SPECIALIZATIONS),
        [col_x, col_y], n, e2_v & e2_val, "fanout_not_in"
    )
    _eval_bool_value_and_valid(
        expr_lib, gpu, _build_dag2(0), _build_dag2(FLAG_DISABLE_SPECIALIZATIONS),
        [col_x, col_y], n, e2_val, e2_v, "fanout_not_in_3vl", require_tiny=True
    )

    # DAG 3 (NEQ+AND fan-out > 1): ((x NOT IN (1, 2, 4)) AND (y > 0)) OR ((x != 1) AND (y < 0))
    # r2 = (x != 1) feeds BOTH r4 = (r2 AND (x != 2)) AND (r2 AND (y < 0))!
    def _build_dag3(flags: int):
        ins = [
            _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I64, 0, src0=0),
            _make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I64, 1, src0=1),
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=1),
            _make_instr(vm.TENZZA_EOP_NOT_EQUAL, vm.TENZZA_DTYPE_BOOL, 2, src0=0, src1=6),  # r2: x != 1 (fan-out 2!)
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=2),
            _make_instr(vm.TENZZA_EOP_NOT_EQUAL, vm.TENZZA_DTYPE_BOOL, 3, src0=0, src1=6),
            _make_instr(vm.TENZZA_EOP_AND, vm.TENZZA_DTYPE_BOOL, 4, src0=2, src1=3),
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=4),
            _make_instr(vm.TENZZA_EOP_NOT_EQUAL, vm.TENZZA_DTYPE_BOOL, 3, src0=0, src1=6),
            _make_instr(vm.TENZZA_EOP_AND, vm.TENZZA_DTYPE_BOOL, 5, src0=4, src1=3),        # r5: x NOT IN (1, 2, 4)
            _make_instr(vm.TENZZA_EOP_CONSTANT, vm.TENZZA_DTYPE_I64, 6, imm_i64=0),
            _make_instr(vm.TENZZA_EOP_GREATER_THAN, vm.TENZZA_DTYPE_BOOL, 3, src0=1, src1=6),
            _make_instr(vm.TENZZA_EOP_AND, vm.TENZZA_DTYPE_BOOL, 4, src0=5, src1=3),
            _make_instr(vm.TENZZA_EOP_LESS_THAN, vm.TENZZA_DTYPE_BOOL, 3, src0=1, src1=6),
            _make_instr(vm.TENZZA_EOP_AND, vm.TENZZA_DTYPE_BOOL, 5, src0=2, src1=3),        # consumes r2 again!
            _make_instr(vm.TENZZA_EOP_OR, vm.TENZZA_DTYPE_BOOL, 7, src0=4, src1=5),
        ]
        return _make_program(ins, 7, vm.TENZZA_DTYPE_BOOL, 2, 8, flags=flags)

    l3_val, l3_v = _sql_and(~np.isin(x, [1, 2, 4]), vx, y > 0, vy)
    r3_val, r3_v = _sql_and(x != 1, vx, y < 0, vy)
    e3_val, e3_v = _sql_or(l3_val, l3_v, r3_val, r3_v)
    _eval_all_engines_bitmask(
        expr_lib, gpu, _build_dag3(0), _build_dag3(FLAG_DISABLE_SPECIALIZATIONS),
        [col_x, col_y], n, e3_v & e3_val, "fanout_neq_and"
    )
    _eval_bool_value_and_valid(
        expr_lib, gpu, _build_dag3(0), _build_dag3(FLAG_DISABLE_SPECIALIZATIONS),
        [col_x, col_y], n, e3_val, e3_v, "fanout_neq_and_3vl", require_tiny=True
    )


def test_for_bp_edge_bitwidths_dfor_mix_and_int64_boundaries(
    expr_lib: ct.CDLL, gpu: vm.GpuRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers FOR_BP edge bit widths bw={0,1,7,16,32,33,63,64}, mixed DELTA_FOR->FOR_BP
    segment caching, and INT64_MIN / INT64_MAX bitset boundary & wide-span fallback."""
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "1024")
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    rng = np.random.default_rng(2026)
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1

    # 11 groups: bw=0, 1, 7, 16, 32, 33, 63, 64, DELTA_FOR, FOR_BP(bw=7), tail(37 rows, bw=33)
    gsize = 2048
    n = 10 * gsize + 37
    vals = np.zeros(n, dtype=np.int64)

    # Group 0: FOR_BP bw=0 (all equal frame)
    vals[0:gsize] = -1234567890123
    # Group 1: bw=1 (deltas in {0, 1})
    vals[1 * gsize : 2 * gsize] = 1000 + rng.integers(0, 2, size=gsize, dtype=np.int64)
    vals[1 * gsize] = 1000
    vals[1 * gsize + 1] = 1001
    # Group 2: bw=7
    vals[2 * gsize : 3 * gsize] = -50 + rng.integers(0, 128, size=gsize, dtype=np.int64)
    vals[2 * gsize] = -50
    vals[2 * gsize + 1] = 77
    # Group 3: bw=16
    vals[3 * gsize : 4 * gsize] = -10000 + rng.integers(0, 65536, size=gsize, dtype=np.int64)
    vals[3 * gsize] = -10000
    vals[3 * gsize + 1] = -10000 + 65535
    # Group 4: bw=32
    vals[4 * gsize : 5 * gsize] = -100 + rng.integers(0, 1 << 32, size=gsize, dtype=np.int64)
    vals[4 * gsize] = -100
    vals[4 * gsize + 1] = -100 + ((1 << 32) - 1)
    # Group 5: bw=33
    vals[5 * gsize : 6 * gsize] = rng.integers(0, 1 << 33, size=gsize, dtype=np.int64)
    vals[5 * gsize] = 0
    vals[5 * gsize + 1] = (1 << 33) - 1
    # Group 6: bw=63 (exercises 3-word extraction shift+bw > 64)
    vals[6 * gsize : 7 * gsize] = rng.integers(0, i64_max, size=gsize, dtype=np.int64)
    vals[6 * gsize] = 0
    vals[6 * gsize + 1] = i64_max
    vals[6 * gsize + 2] = i64_max - 2
    # Group 7: bw=64 (full 64-bit unsigned delta spanning INT64_MIN .. INT64_MAX)
    vals[7 * gsize : 8 * gsize] = rng.integers(i64_min, i64_max, size=gsize, dtype=np.int64)
    vals[7 * gsize] = i64_min
    vals[7 * gsize + 1] = i64_max
    vals[7 * gsize + 2] = i64_max - 2
    vals[7 * gsize + 3] = i64_min + 1
    vals[7 * gsize + 4] = 0
    # Group 8: DELTA_FOR (monotonic small steps)
    vals[8 * gsize : 9 * gsize] = np.cumsum(rng.integers(1, 9, size=gsize, dtype=np.int64)) + 50000
    # Group 9: FOR_BP bw=7 immediately after DELTA_FOR (verifies P2-a bp_end invalidation!)
    vals[9 * gsize : 10 * gsize] = 400 + rng.integers(0, 128, size=gsize, dtype=np.int64)
    vals[9 * gsize] = 400
    vals[9 * gsize + 1] = 527
    # Group 10: tail 37 rows, bw=33
    vals[10 * gsize : n] = rng.integers(0, 1 << 33, size=37, dtype=np.int64)
    vals[10 * gsize] = 0
    vals[10 * gsize + 1] = (1 << 33) - 1

    valid = (np.arange(n) % 23) != 0
    for idx in (0, 1 * gsize, 1 * gsize + 1, 6 * gsize + 1, 7 * gsize, 7 * gsize + 1, 7 * gsize + 2, 9 * gsize, 10 * gsize + 1):
        valid[idx] = True

    modes = [
        TENZZA_BP_FOR,       # g0: bw=0
        TENZZA_BP_FOR,       # g1: bw=1
        TENZZA_BP_FOR,       # g2: bw=7
        TENZZA_BP_FOR,       # g3: bw=16
        TENZZA_BP_FOR,       # g4: bw=32
        TENZZA_BP_FOR,       # g5: bw=33
        TENZZA_BP_FOR,       # g6: bw=63
        TENZZA_BP_FOR,       # g7: bw=64
        TENZZA_BP_DELTA_FOR, # g8: DELTA_FOR
        TENZZA_BP_FOR,       # g9: FOR_BP after DELTA_FOR
        TENZZA_BP_FOR,       # g10: tail bw=33
    ]
    payload, aux_off, ng = _encode_bp_segment(vals, 8, True, modes)
    tbl_hash = 0x0B10_0003

    try:
        col_v, _keep = _upload_fixed_comp_col(
            expr_lib,
            tbl_hash,
            0,
            vm.TENZZA_DTYPE_I64,
            8,
            True,
            [(TENZZA_FIXED_SEG_BITPACKING, payload, aux_off, ng, n, valid, 0)],
        )

        # 1. Exact bit-for-bit decode check on every row via E3 (DS=1) and TinyAlu pass-through!
        arr_views = (vm.TenzzaColumnView * 1)(col_v)
        nwords = (n + 63) // 64
        for tag, use_tiny, flg in [
            ("e3_ds1_decode", False, FLAG_DISABLE_SPECIALIZATIONS),
            ("tiny_decode", True, 0),
        ]:
            ins = [_make_instr(vm.TENZZA_EOP_COLUMN, vm.TENZZA_DTYPE_I64, 0, src0=0)]
            prog = _make_program(ins, 0, vm.TENZZA_DTYPE_I64, 1, 1, flags=flg)
            d_out = gpu.alloc(n * 8)
            d_vout = gpu.alloc(nwords * 8)
            dst = _make_col_view(vm.TENZZA_DTYPE_I64, n, data=d_out, valid=d_vout)
            if use_tiny:
                rc = expr_lib.tenzza_expr_eval_tiny_alu(
                    ct.byref(prog), arr_views, 1, None, ct.byref(dst), 0
                )
            else:
                rc = expr_lib.tenzza_expr_eval_vm(
                    ct.byref(prog), arr_views, 1, None, 0, ct.byref(dst), 0
                )
            assert rc == vm.TENZZA_EXPR_OK, f"{tag} failed rc={rc}"
            got_v = _unpack_bits(gpu.download(d_vout, (nwords,), np.uint64), n)
            got_d = gpu.download(d_out, (n,), np.int64)
            np.testing.assert_array_equal(got_v, valid, err_msg=f"{tag} valid mismatch")
            np.testing.assert_array_equal(got_d[valid], vals[valid], err_msg=f"{tag} value mismatch")

        # 2. E5 Mode F0 + E3 DS=1 + TinyAlu exact filter checks across bw=0..64 & INT64 boundaries
        #    (a) [INT64_MAX - 2, INT64_MAX] with INT64_MIN present in input (group 7)
        #    (b) [INT64_MIN, INT64_MIN + 3] with INT64_MAX present in input
        #    (c) [INT64_MIN, INT64_MAX] wide-span fallback (span >= 64)
        #    (d) Values inside bw=0, bw=1, and post-DELTA_FOR bw=7 groups
        boundary_sets: list[tuple[str, list[int], bool]] = [
            ("i64_max_boundary_in", [i64_max - 2, i64_max], False),
            ("i64_max_boundary_not_in", [i64_max - 2, i64_max], True),
            ("i64_min_boundary_in", [i64_min, i64_min + 1, i64_min + 3], False),
            ("i64_wide_span_min_max", [i64_min, i64_max], False),
            ("bw0_const_for_bp", [-1234567890123, -1234567890120], False),
            ("post_dfor_bw7", [400, 405, 450, 463], False),
        ]
        for bname, cvals, is_not in boundary_sets:
            p0 = _build_in_prog(vm.TENZZA_DTYPE_I64, cvals, is_not_in=is_not, flags=0)
            p1 = _build_in_prog(
                vm.TENZZA_DTYPE_I64, cvals, is_not_in=is_not, flags=FLAG_DISABLE_SPECIALIZATIONS
            )
            in_set = np.isin(vals, np.array(cvals, dtype=np.int64))
            exp = valid & (~in_set if is_not else in_set)
            _eval_all_engines_bitmask(expr_lib, gpu, p0, p1, [col_v], n, exp, bname)
    finally:
        _invalidate_table(expr_lib, tbl_hash)


def _make_local_dict_seg_fast(
    row_start: int,
    row_count: int,
    uniq_strs: list[str],
    packed_u8: np.ndarray,
    bit_width: int,
    valid_words: np.ndarray | None,
) -> tuple[TenzzaVarcharNativeSegInput, tuple]:
    """Builds a TENZZA_VNATIVE_SEG_LOCAL_DICT segment from pre-packed uint8 codes."""
    num_entries = len(uniq_strs) + 1
    idx = np.zeros(num_entries, dtype=np.uint32)
    cur = 0
    encoded = [s.encode("utf-8") for s in uniq_strs]
    empty_code = 0xFFFFFFFF
    for ci, b in enumerate(encoded, start=1):
        cur += len(b)
        idx[ci] = cur
        if len(b) == 0:
            empty_code = ci
    pool = np.zeros(cur, dtype=np.uint8)
    for ci, b in enumerate(encoded, start=1):
        end_off = int(idx[ci])
        if len(b) > 0:
            pool[cur - end_off : cur - end_off + len(b)] = np.frombuffer(b, dtype=np.uint8)

    seg = TenzzaVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = row_count
    seg.encoding = TENZZA_VNATIVE_SEG_LOCAL_DICT
    seg.bit_width = bit_width
    seg.has_symtable = 0
    seg.seg_has_null = 1 if valid_words is not None else 0
    seg.valid_kind = TENZZA_VALID_BITMASK if valid_words is not None else TENZZA_VALID_ALL_VALID
    seg.num_entries = num_entries
    seg.empty_code = empty_code
    seg.packed_bytes = int(packed_u8.nbytes)
    seg.packed_ptr = int(packed_u8.ctypes.data)
    seg.idx_count = num_entries
    seg.bytes_len = cur
    seg.idx_ptr = int(idx.ctypes.data)
    seg.bytes_ptr = int(pool.ctypes.data) if cur > 0 else None
    seg.valid_bytes = int(valid_words.nbytes) if valid_words is not None else 0
    seg.valid_bits_ptr = int(valid_words.ctypes.data) if valid_words is not None else None
    return seg, (packed_u8, idx, pool, valid_words)


def test_eval_in_list_edge_cases_and_multitile_broadcast_dict(
    expr_lib: ct.CDLL, gpu: vm.GpuRuntime
) -> None:
    """Tests tenzza_expr_eval_in_list edge cases:
      1. list_count == 0 (NULL list_col and 0-row list_col, with & without dst_valid)
      2. F64 total-order semantics (-0.0 == +0.0, NaN == NaN, -inf/+inf, NULL)
      3. Multi-tile BroadcastDictInListKernel (dict_kind == 0u, row_count > 65535*256)
         with BOTH dst_valid == nullptr and dst_valid != nullptr (P0 WAR barrier regression)."""
    # --- 1. list_count == 0 ---
    n_empty = 323
    vals_e = np.arange(n_empty, dtype=np.int32)
    valid_e = (np.arange(n_empty) % 5) != 0
    col_e = _make_col_view(
        vm.TENZZA_DTYPE_I32,
        n_empty,
        data=gpu.upload(vals_e),
        valid=gpu.upload(_pack_valid_bits(valid_e)),
        has_nulls=1,
    )
    empty_list_v = _make_col_view(vm.TENZZA_DTYPE_I32, 0, data=0)
    nw_e = (n_empty + 63) // 64
    d_out_b = gpu.alloc(n_empty)
    d_out_v = gpu.alloc(nw_e * 8)

    for pass_null_ptr in (True, False):
        for list_has_null in (0, 1):
            for is_not in (0, 1):
                for use_dst_valid in (True, False):
                    dst_v = _make_col_view(
                        vm.TENZZA_DTYPE_BOOL,
                        n_empty,
                        data=d_out_b,
                        valid=d_out_v if use_dst_valid else 0,
                    )
                    rc = expr_lib.tenzza_expr_eval_in_list(
                        ct.byref(col_e),
                        None if pass_null_ptr else ct.byref(empty_list_v),
                        list_has_null,
                        is_not,
                        ct.byref(dst_v),
                        0,
                    )
                    assert rc == vm.TENZZA_EXPR_OK, f"empty list failed rc={rc}"
                    got_b = gpu.download(d_out_b, (n_empty,), np.uint8)
                    exp_val = 0 if list_has_null else (1 if is_not else 0)
                    np.testing.assert_array_equal(got_b, np.full(n_empty, exp_val, dtype=np.uint8))
                    if use_dst_valid:
                        got_v = _unpack_bits(gpu.download(d_out_v, (nw_e,), np.uint64), n_empty)
                        exp_v = np.full(n_empty, not bool(list_has_null), dtype=np.bool_)
                        np.testing.assert_array_equal(got_v, exp_v)

    # --- 2. F64 (-0.0, +0.0, NaN bit patterns, -inf, +inf, NULL) ---
    qnan1 = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000000))[0]
    qnan2 = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    f64_base = np.array(
        [-0.0, +0.0, qnan1, qnan2, float("-inf"), float("+inf"), 1.5, -2.25, 0.0],
        dtype=np.float64,
    )
    f64_vals = np.tile(f64_base, 64)  # 576 rows (> 2 tiles of 256)
    n_f64 = len(f64_vals)
    f64_valid = np.ones(n_f64, dtype=np.bool_)
    f64_valid[8::9] = False  # last element of each 9-tuple is NULL
    col_f64 = _make_col_view(
        vm.TENZZA_DTYPE_F64,
        n_f64,
        data=gpu.upload(f64_vals),
        valid=gpu.upload(_pack_valid_bits(f64_valid)),
        has_nulls=1,
    )
    nw_f64 = (n_f64 + 63) // 64
    d_fb = gpu.alloc(n_f64)
    d_fv = gpu.alloc(nw_f64 * 8)

    # List containing +0.0, qnan1, -inf: must match -0.0, +0.0, qnan1, qnan2, -inf (DuckDB total order)
    f64_list = np.array([+0.0, qnan1, float("-inf")], dtype=np.float64)
    list_f64_v = _make_col_view(vm.TENZZA_DTYPE_F64, len(f64_list), data=gpu.upload(f64_list))
    pattern_match = np.array([True, True, True, True, True, False, False, False, False], dtype=np.bool_)
    exp_match = np.tile(pattern_match, 64)

    for is_not, list_has_null in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        dst_f64 = _make_col_view(vm.TENZZA_DTYPE_BOOL, n_f64, data=d_fb, valid=d_fv)
        rc = expr_lib.tenzza_expr_eval_in_list(
            ct.byref(col_f64), ct.byref(list_f64_v), list_has_null, is_not, ct.byref(dst_f64), 0
        )
        assert rc == vm.TENZZA_EXPR_OK, f"f64 in_list failed rc={rc}"
        got_b = gpu.download(d_fb, (n_f64,), np.uint8)
        got_v = _unpack_bits(gpu.download(d_fv, (nw_f64,), np.uint64), n_f64)
        exp_v = f64_valid & (exp_match if list_has_null else np.ones(n_f64, dtype=np.bool_))
        exp_b = np.where(exp_v, (~exp_match if is_not else exp_match), False).astype(np.uint8)
        np.testing.assert_array_equal(got_v, exp_v, err_msg=f"f64 valid mismatch not={is_not} null={list_has_null}")
        np.testing.assert_array_equal(
            got_b[exp_v], exp_b[exp_v], err_msg=f"f64 data mismatch not={is_not} null={list_has_null}"
        )

    # --- 3. Multi-tile BroadcastDictInListKernel (dict_kind == 0u, row_count > 65535*256) ---
    # Seg 0: [0, 16_776_960) dict={1:"alpha", 2:"beta", 3:"gamma"}, repeating codes [1,2,3,1] (0x79)
    # Seg 1: [16_776_960, 16_777_472) dict={1:"delta", 2:"alpha", 3:"eps"}, repeating [0(NULL),1,2,3] (0xE4)
    # Block 0 & Block 1 process tile 0/1 in Seg 0, then loop to tile 65535/65536 in Seg 1!
    n_seg0 = 65535 * 256  # 16,776,960 (exact GridBlocksFor cap * 256)
    n_seg1 = 512          # 2 extra tiles -> blocks 0 and 1 run 2 iterations each!
    n_tot = n_seg0 + n_seg1
    tbl_hash = 0x0B10_0004

    api_ptr = expr_lib.tenzza_storage_column_store_api()
    assert api_ptr
    upload_vnative = UPLOAD_VNATIVE_FN(api_ptr.contents.upload_varchar_native_comp)

    seg0_packed = np.full(n_seg0 // 4, 0x79, dtype=np.uint8)
    seg1_packed = np.full(n_seg1 // 4, 0xE4, dtype=np.uint8)
    seg1_valid = np.full(n_seg1 // 64, 0xEEEEEEEEEEEEEEEE, dtype=np.uint64)
    s0, _k0 = _make_local_dict_seg_fast(0, n_seg0, ["alpha", "beta", "gamma"], seg0_packed, 2, None)
    s1, _k1 = _make_local_dict_seg_fast(n_seg0, n_seg1, ["delta", "alpha", "eps"], seg1_packed, 2, seg1_valid)
    seg_arr = (TenzzaVarcharNativeSegInput * 2)(s0, s1)
    key = TenzzaColKey(table_hash=tbl_hash, row_count=n_tot, col_idx=0, flags=0)

    try:
        rc_up = upload_vnative(key, seg_arr, 2, n_tot, 0)
        assert rc_up == 0, f"upload_varchar_native_comp failed rc={rc_up}"

        col_vn = vm.TenzzaColumnView()
        col_vn.dtype = vm.TENZZA_DTYPE_VARCHAR
        col_vn.storage_kind = TENZZA_STORAGE_VARCHAR_NATIVE_REF
        col_vn.row_count = n_tot
        col_vn.has_nulls = 1
        col_vn.store_table_hash = tbl_hash
        col_vn.store_table_rows = n_tot
        col_vn.store_col_idx = 0

        # List: ["alpha", "delta"] -> Seg 0 matches codes {1} -> [1,0,0,1]; Seg 1 matches {1,2} -> [NULL,1,1,0]
        raw_str = b"alphadelta"
        offs = np.array([0, 5, 10], dtype=np.uint32)
        lens = np.array([5, 5], dtype=np.uint32)
        list_str_v = vm.TenzzaColumnView()
        list_str_v.dtype = vm.TENZZA_DTYPE_VARCHAR
        list_str_v.storage_kind = vm.TENZZA_STORAGE_FLAT
        list_str_v.row_count = 2
        list_str_v.byte_count = len(raw_str)
        list_str_v.d_data = gpu.upload(np.frombuffer(raw_str, dtype=np.uint8))
        list_str_v.d_offs = gpu.upload(offs)
        list_str_v.d_lens = gpu.upload(lens)

        d_vn_b = gpu.alloc(n_tot)
        nw_tot = (n_tot + 63) // 64
        d_vn_v = gpu.alloc(nw_tot * 8)

        exp_seg0 = np.tile(np.array([1, 0, 0, 1], dtype=np.uint8), 512 // 4)
        exp_seg1_b = np.tile(np.array([0, 1, 1, 0], dtype=np.uint8), n_seg1 // 4)
        exp_seg1_v = np.tile(np.array([False, True, True, True], dtype=np.bool_), n_seg1 // 4)

        # (a) dst_valid == nullptr: directly targets P0 BroadcastDictInListKernel WAR barrier!
        dst_vn_nov = _make_col_view(vm.TENZZA_DTYPE_BOOL, n_tot, data=d_vn_b, valid=0)
        rc_a = expr_lib.tenzza_expr_eval_in_list(
            ct.byref(col_vn), ct.byref(list_str_v), 0, 0, ct.byref(dst_vn_nov), 0
        )
        assert rc_a == vm.TENZZA_EXPR_OK, f"multitile BroadcastDict (dst_valid=NULL) failed rc={rc_a}"
        got_head = gpu.download(d_vn_b, (512,), np.uint8)
        got_tail = gpu.download(d_vn_b + n_seg0, (n_seg1,), np.uint8)
        np.testing.assert_array_equal(got_head, exp_seg0, err_msg="BroadcastDict nov seg0 head mismatch")
        np.testing.assert_array_equal(got_tail, exp_seg1_b, err_msg="BroadcastDict nov seg1 wrapped tiles mismatch")

        # (b) dst_valid != nullptr: verify both data and validity bitmask on head + wrapped seg1 tiles!
        dst_vn_val = _make_col_view(vm.TENZZA_DTYPE_BOOL, n_tot, data=d_vn_b, valid=d_vn_v)
        rc_b = expr_lib.tenzza_expr_eval_in_list(
            ct.byref(col_vn), ct.byref(list_str_v), 0, 0, ct.byref(dst_vn_val), 0
        )
        assert rc_b == vm.TENZZA_EXPR_OK, f"multitile BroadcastDict (dst_valid!=NULL) failed rc={rc_b}"
        got_tail_b = gpu.download(d_vn_b + n_seg0, (n_seg1,), np.uint8)
        got_tail_vw = gpu.download(d_vn_v + (n_seg0 // 64) * 8, (n_seg1 // 64,), np.uint64)
        got_tail_v = _unpack_bits(got_tail_vw, n_seg1)
        np.testing.assert_array_equal(got_tail_b, exp_seg1_b, err_msg="BroadcastDict val seg1 data mismatch")
        np.testing.assert_array_equal(got_tail_v, exp_seg1_v, err_msg="BroadcastDict val seg1 valid mismatch")
    finally:
        _invalidate_table(expr_lib, tbl_hash)
