# SPDX-License-Identifier: Apache-2.0
"""Static and host-verified parity suite for Phase 4 Slice P4-8 (AC-8.3):
Apple Metal UMA Zero-Copy (`tenzza_device_wrap_host_uma`) &
`StageIR MetalDialect` Async `MTLCommandBuffer` Wave Scheduler.

Verification status: Linux static/host-verified; pending macOS live gate.
"""

from __future__ import annotations

import ctypes
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

HARDWARE_STATUS_TAG = "Linux static/host-verified; pending macOS live gate"

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
METAL_DIR = REPO_ROOT / "engine" / "metal"
SHADER_DIR = METAL_DIR / "shaders"
EMBED_SCRIPT = METAL_DIR / "embed_shaders.py"

METAL_MEMORY_MM = METAL_DIR / "metal_memory.mm"
METAL_CONTEXT_HPP = METAL_DIR / "metal_context.hpp"
METAL_CONTEXT_MM = METAL_DIR / "metal_context.mm"
METAL_SCHEDULER_MM = METAL_DIR / "metal_gpu_scheduler.mm"
TZDB_DECODE_METAL = SHADER_DIR / "tzdb_decode.metal"
UPLOAD_BRIDGE_CPP = REPO_ROOT / "extension" / "src" / "abi" / "column_bridge_upload.cpp"

LEGACY_METAL_SCHEDULER_LOC = 2479

EXPECTED_SCHEDULER_EXPORTS = [
    "tenzza_gpu_scheduler_probe",
    "tenzza_gpu_scheduler_create",
    "tenzza_gpu_scheduler_destroy",
    "tenzza_gpu_scheduler_stats",
    "tenzza_gpu_scheduler_exec_scan_agg",
    "tenzza_gpu_scheduler_exec_sip_probe",
    "tenzza_gpu_scheduler_exec_spill_agg",
    "tenzza_gpu_scheduler_exec_stage",
]

EXPECTED_SCHEDULER_KERNELS = [
    "metal_sched_eval_preds",
    "metal_sched_sip_probe",
    "metal_sched_wave_agg_grouped",
    "metal_sched_radix_partition",
    "metal_sched_radix_prefix",
]

EXPECTED_SCHEDULER_STRUCTS = [
    ("MetalSchedColGpu", 24),
    ("MetalSchedPredGpu", 56),
    ("MetalSchedPredCfg", 24),
    ("MetalSchedSipCfg", 64),
    ("MetalSchedAggSpecGpu", 16),
    ("MetalSchedAggCfg", 48),
    ("MetalSchedRadixCfg", 32),
]


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def _strip_comments_and_strings(src: str) -> str:
    code = _strip_comments(src)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', code)


def _extract_function_body(src: str, fn_name: str) -> str:
    code = _strip_comments(src)
    m = re.search(rf"\b{re.escape(fn_name)}\s*\(", code)
    assert m is not None, f"Function {fn_name} not found"
    pos = m.end()
    pdepth = 1
    while pos < len(code) and pdepth > 0:
        if code[pos] == "(":
            pdepth += 1
        elif code[pos] == ")":
            pdepth -= 1
        pos += 1
    bstart = code.find("{", pos)
    assert bstart != -1, f"Body for {fn_name} not found"
    pos = bstart + 1
    depth = 1
    while pos < len(code) and depth > 0:
        if code[pos] == "{":
            depth += 1
        elif code[pos] == "}":
            depth -= 1
        pos += 1
    return code[m.start() : pos]


def _parse_struct_fields(src: str, name: str) -> list[tuple[str, str]]:
    code = _strip_comments(src)
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", code)
    assert m is not None, f"struct {name} not found"
    pos = m.end()
    depth = 1
    while pos < len(code) and depth > 0:
        if code[pos] == "{":
            depth += 1
        elif code[pos] == "}":
            depth -= 1
        pos += 1
    body = code[m.end() : pos - 1]
    type_map = {
        "uint64_t": "u64",
        "ulong": "u64",
        "int64_t": "i64",
        "long": "i64",
        "uint32_t": "u32",
        "uint": "u32",
        "int32_t": "i32",
        "int": "i32",
        "uint16_t": "u16",
        "ushort": "u16",
        "uint8_t": "u8",
        "uchar": "u8",
    }
    fields: list[tuple[str, str]] = []
    for raw_stmt in body.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        parts = stmt.split(None, 1)
        assert len(parts) == 2, f"Unparseable struct field in {name}: {stmt!r}"
        ty_raw, names_raw = parts[0].strip(), parts[1].strip()
        canon_ty = type_map.get(ty_raw, ty_raw)
        # Split on top-level commas (skipping initializer braces like {0u, 0u, 0u, 0u})
        decls: list[str] = []
        cur = []
        bdepth = 0
        for ch in names_raw:
            if ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
            if ch == "," and bdepth == 0:
                decls.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        if cur:
            decls.append("".join(cur))
        for decl in decls:
            fname = decl.strip().split("=")[0].strip()
            assert fname, f"Empty field name in {name}: {stmt!r}"
            fields.append((canon_ty, fname))
    return fields


def _layout_sizeof(fields: list[tuple[str, str]]) -> int:
    prim = {"u64": (8, 8), "i64": (8, 8), "u32": (4, 4), "i32": (4, 4), "u16": (2, 2), "u8": (1, 1)}
    offset = 0
    max_align = 1
    for ty, fname in fields:
        arr_m = re.match(r"^[A-Za-z_]\w*\[(\d+)\]$", fname)
        count = int(arr_m.group(1)) if arr_m else 1
        sz, al = prim[ty]
        rem = offset % al
        if rem:
            offset += al - rem
        offset += sz * count
        max_align = max(max_align, al)
    rem = offset % max_align
    if rem:
        offset += max_align - rem
    return offset


def _translate_objc_to_cpp20(src: str) -> str:
    """Deterministic ObjC++ -> C++20 translator preserving all C++ expressions, types,
    static_asserts, and StageIR/MetalDialect calls for strict `g++ -std=c++20 -Wall -Wextra -Werror`.
    """
    out = re.sub(r"^\s*#import\s+", "#include ", src, flags=re.M)
    out = re.sub(r"@available\s*\([^)]*\)", "true", out)
    out = out.replace("@autoreleasepool", "")
    # Rewrite ObjC block literals `^(args) {` -> `[&](args) {`
    out = re.sub(r"\^\s*\(", "[&](", out)
    # Rewrite `id<Protocol>` -> `Id<Protocol>`
    out = re.sub(r"\bid\s*<\s*([A-Za-z_]\w*)\s*>", r"Id<\1>", out)
    # Rewrite `NSError *` -> `Id<NSError>` and `NSString *` -> `Id<NSString>`
    out = re.sub(r"\bNSError\s*\*", "Id<NSError> ", out)
    out = re.sub(r"\bNSString\s*\*", "Id<NSString> ", out)
    # Rewrite ObjC message sends `[recv sel1:arg1 sel2:arg2]` inside-out via balanced bracket scan.
    return _rewrite_objc_messages(out)


def _find_matching_bracket(s: str, open_idx: int) -> int:
    depth = 0
    in_str = False
    in_chr = False
    in_line_comment = False
    in_block_comment = False
    i = open_idx
    n = len(s)
    while i < n:
        ch = s[i]
        nxt = s[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "'":
            in_chr = True
            i += 1
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_objc_receiver_and_rest(inner: str) -> tuple[str, str] | None:
    """Split `[receiver selector...]` at the first top-level whitespace after receiver."""
    s = inner.strip()
    if not s:
        return None
    # Reject C++ lambda captures `[&]`, `[=]`, `[&, a, b]`, `[this]`, `[slot]`
    if s[0] in "&=" or "," in s.split()[0]:
        return None
    # Reject C++ attributes `[[...]]`
    if s[0] == "[":
        pass
    pdepth = 0
    bdepth = 0
    cdepth = 0
    in_str = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth -= 1
        elif ch == "[":
            bdepth += 1
        elif ch == "]":
            bdepth -= 1
        elif ch == "{":
            cdepth += 1
        elif ch == "}":
            cdepth -= 1
        elif ch.isspace() and pdepth == 0 and bdepth == 0 and cdepth == 0:
            recv = s[:i].strip()
            rest = s[i:].strip()
            if not recv or not rest:
                return None
            # Reject arithmetic/bitwise expressions inside array index like `a + b`, `a - b`
            if rest[0] in "+-*/%&|^<>=!?:;":
                return None
            if recv[-1] in "+-*/%&|^<>=!?,;:":
                return None
            # Reject C++ keywords / casts inside array index
            if recv in {"return", "const", "static_cast", "reinterpret_cast", "sizeof"}:
                return None
            return recv, rest
        i += 1
    return None


def _parse_objc_selector_and_args(rest: str) -> tuple[str, list[str]] | None:
    """Parse `sel` or `sel1:arg1 sel2:arg2` at top-level nesting."""
    s = rest.strip()
    if re.fullmatch(r"[A-Za-z_]\w*", s):
        return s, []
    # Find top-level `ident:` tokens
    pdepth = 0
    bdepth = 0
    cdepth = 0
    in_str = False
    sel_spans: list[tuple[int, int, str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth -= 1
        elif ch == "[":
            bdepth += 1
        elif ch == "]":
            bdepth -= 1
        elif ch == "{":
            cdepth += 1
        elif ch == "}":
            cdepth -= 1
        elif pdepth == 0 and bdepth == 0 and cdepth == 0 and (ch.isalpha() or ch == "_"):
            # Must be start of token (start or preceded by whitespace)
            if i == 0 or s[i - 1].isspace():
                j = i
                while j < n and (s[j].isalnum() or s[j] == "_"):
                    j += 1
                # Check single `:` (not `::`)
                if j < n and s[j] == ":" and (j + 1 >= n or s[j + 1] != ":"):
                    sel_spans.append((i, j + 1, s[i:j]))
                    i = j + 1
                    continue
        i += 1
    if not sel_spans:
        return None
    sels: list[str] = []
    args: list[str] = []
    for k, (start, end, name) in enumerate(sel_spans):
        sels.append(name)
        arg_end = sel_spans[k + 1][0] if k + 1 < len(sel_spans) else n
        args.append(s[end:arg_end].strip())
    return "_".join(sels), args


def _rewrite_objc_messages(src: str) -> str:
    # Iterate until fixed point so nested `[a foo:[b bar:c]]` resolve cleanly inside-out.
    class_receivers = {"NSString", "MTLResidencySetDescriptor"}
    cur = src
    for _ in range(16):
        changed = False
        out: list[str] = []
        i = 0
        n = len(cur)
        in_str = False
        in_chr = False
        in_lc = False
        in_bc = False
        while i < n:
            ch = cur[i]
            nxt = cur[i + 1] if i + 1 < n else ""
            if in_lc:
                out.append(ch)
                if ch == "\n":
                    in_lc = False
                i += 1
                continue
            if in_bc:
                out.append(ch)
                if ch == "*" and nxt == "/":
                    out.append(nxt)
                    in_bc = False
                    i += 2
                    continue
                i += 1
                continue
            if in_str:
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(nxt)
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if in_chr:
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(nxt)
                    i += 2
                    continue
                if ch == "'":
                    in_chr = False
                i += 1
                continue
            if ch == "/" and nxt == "/":
                in_lc = True
                out.append("//")
                i += 2
                continue
            if ch == "/" and nxt == "*":
                in_bc = True
                out.append("/*")
                i += 2
                continue
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
                continue
            if ch == "'":
                in_chr = True
                out.append(ch)
                i += 1
                continue
            if ch == "[":
                # Skip C++ subscript `ident[...]` or `][...]` (note: `if (cond) [obj msg]` has `)` before `[`)
                prev_non_ws = ""
                for back in range(i - 1, -1, -1):
                    if not cur[back].isspace():
                        prev_non_ws = cur[back]
                        break
                if prev_non_ws and (prev_non_ws.isalnum() or prev_non_ws in "_]"):
                    out.append(ch)
                    i += 1
                    continue
                end = _find_matching_bracket(cur, i)
                if end != -1:
                    inner = cur[i + 1 : end]
                    # Only rewrite innermost bracket spans first (no unrewritten ObjC `[` inside)
                    split = _split_objc_receiver_and_rest(inner)
                    if split is not None:
                        recv, rest = split
                        parsed = _parse_objc_selector_and_args(rest)
                        if parsed is not None:
                            sel, args = parsed
                            # Rewrite any nested expressions recursively before emitting
                            recv_rw = _rewrite_objc_messages(recv)
                            args_rw = [_rewrite_objc_messages(a) for a in args]
                            if recv_rw in class_receivers:
                                repl = f"{recv_rw}_{sel}({', '.join(args_rw)})"
                            else:
                                repl = f"({recv_rw}).{sel}({', '.join(args_rw)})"
                            out.append(repl)
                            i = end + 1
                            changed = True
                            continue
            out.append(ch)
            i += 1
        cur = "".join(out)
        if not changed:
            break
    return cur


# ============================================================================
# 1. Hardware Tag & File Hygiene Gates
# ============================================================================


def test_hardware_status_tag_recorded() -> None:
    assert HARDWARE_STATUS_TAG == "Linux static/host-verified; pending macOS live gate"


def test_modified_files_loc_cap_and_pure_lf() -> None:
    files = [
        METAL_MEMORY_MM,
        METAL_CONTEXT_HPP,
        METAL_CONTEXT_MM,
        METAL_SCHEDULER_MM,
        TZDB_DECODE_METAL,
        UPLOAD_BRIDGE_CPP,
        pathlib.Path(__file__),
    ]
    for path in files:
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path.name}; must be pure LF"
        loc = len(raw.decode("utf-8").splitlines())
        assert loc <= 2500, f"{path.name} has {loc} LOC (> 2,500 LOC cap)"

    sched_loc = len(METAL_SCHEDULER_MM.read_text(encoding="utf-8").splitlines())
    assert sched_loc < 2200, (
        f"metal_gpu_scheduler.mm must drop cleanly below 2,200 LOC (legacy={LEGACY_METAL_SCHEDULER_LOC}, got={sched_loc})"
    )


# ============================================================================
# 2. Apple Silicon UMA Zero-Copy (`tenzza_device_wrap_host_uma`) Verification
# ============================================================================


def test_metal_memory_real_uma_zero_copy_implementation() -> None:
    src = METAL_MEMORY_MM.read_text(encoding="utf-8")
    wrap_body = _extract_function_body(src, "tenzza_device_wrap_host_uma")
    free_body = _extract_function_body(src, "tenzza_mem_free_for_query")

    # Real Metal UMA zero-copy wrapping
    assert "newBufferWithBytesNoCopy:" in wrap_body
    assert "MTLResourceStorageModeShared" in wrap_body
    assert "deallocator:nil" in wrap_body
    assert "hasUnifiedMemory" in wrap_body
    assert "metalUmaPageSize" in wrap_body
    assert "TENZZA_PRIM_ERR_INVALID_ARG" in wrap_body
    assert "TENZZA_PRIM_ERR_UNSUPPORTED" in wrap_body
    # Fail-closed page alignment gate (prevents unmapped trailing page SIGBUS)
    assert "subOff != 0u || alignedLen != bytes" in wrap_body
    # Overlap guard against active MetalBufferRegistry entries
    assert "hasOverlapLocked" in wrap_body
    # Zero VRAM double-counting on wrap, Metal 4 residency registration
    assert "memory.live +=" not in wrap_body
    assert "memory.committed +=" not in wrap_body
    assert "residencyAddLocked(wrapped)" in wrap_body

    # tenzza_mem_free_for_query safely releases external UMA wrap without freeing host_ptr
    assert "block.isExternalUmaWrap" in free_body
    assert "m8::flush()" in free_body
    assert "residencyRemoveLocked(block.buffer)" in free_body
    assert "std::free" not in free_body

    # Zero-copy self-memcpy guard on UMA unified address space
    h2d_body = _extract_function_body(src, "tenzza_memcpy_h2d")
    d2h_body = _extract_function_body(src, "tenzza_memcpy_d2h")
    assert "if (dst != src)" in h2d_body
    assert "if (dst != src)" in d2h_body


def test_live_linux_cuda_wrap_host_uma_abi_contract() -> None:
    lib_path = REPO_ROOT / "engine" / "build" / "libtenzza_engine.so"
    if not lib_path.exists():
        pytest.skip(f"{lib_path} not built yet")
    lib = ctypes.CDLL(str(lib_path))
    wrap_fn = lib.tenzza_device_wrap_host_uma
    wrap_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p)]
    wrap_fn.restype = ctypes.c_int32

    out_ptr = ctypes.c_void_p(0x1234)
    # Null host_ptr -> TENZZA_PRIM_ERR_INVALID_ARG (-1)
    assert wrap_fn(None, 4096, 0, ctypes.byref(out_ptr)) == -1
    assert out_ptr.value in (None, 0)

    # Zero bytes -> TENZZA_PRIM_ERR_INVALID_ARG (-1)
    buf = (ctypes.c_uint8 * 4096)()
    out_ptr = ctypes.c_void_p(0x5678)
    assert wrap_fn(ctypes.cast(buf, ctypes.c_void_p), 0, 0, ctypes.byref(out_ptr)) == -1
    assert out_ptr.value in (None, 0)

    # Null d_ptr_out -> TENZZA_PRIM_ERR_INVALID_ARG (-1)
    assert wrap_fn(ctypes.cast(buf, ctypes.c_void_p), 4096, 0, None) == -1

    # Discrete Linux CUDA GPU -> TENZZA_PRIM_ERR_UNSUPPORTED (-9)
    out_ptr = ctypes.c_void_p(0x9ABC)
    assert wrap_fn(ctypes.cast(buf, ctypes.c_void_p), 4096, 0, ctypes.byref(out_ptr)) == -9
    assert out_ptr.value in (None, 0)


def test_column_bridge_upload_uma_zero_copy_guard_and_lifetime_safety() -> None:
    src = UPLOAD_BRIDGE_CPP.read_text(encoding="utf-8")
    assert "HasDeviceWrapHostUmaApi()" in src
    assert "QueryDeviceInfo(device_id, info)" in src
    assert "info.unified_memory != 0" in src
    assert "api.device_wrap_host_uma(" in src
    assert "UmaWrappedHostLease" in src
    # Lease destructor MUST call device_free (flushing Metal GPU work) BEFORE releasing host_owner
    lease_m = re.search(r"struct\s+UmaWrappedHostLease\s*\{(.*?)\};", src, flags=re.S)
    assert lease_m is not None
    lease_body = lease_m.group(1)
    pos_free = lease_body.find("device_free")
    pos_reset = lease_body.find("host_owner.reset()")
    assert pos_free != -1 and pos_reset != -1 and pos_free < pos_reset, (
        "UmaWrappedHostLease must call device_free before releasing host_owner"
    )
    # Fail-closed fallback to Allocate + CopyFromHost on discrete GPUs or wrap rejection
    helper_body = _extract_function_body(src, "BuildFixedColumnFromAlignedUmaOrCopy")
    assert "TryWrapAlignedHostBufferUma" in helper_body
    assert ".Allocate(" in helper_body
    assert ".CopyFromHost(" in helper_body


# ============================================================================
# 3. StageIR MetalDialect Async MTLCommandBuffer Wave Scheduler Verification
# ============================================================================


def test_metal_scheduler_stage_ir_dialect_and_async_wave_ring() -> None:
    src = METAL_SCHEDULER_MM.read_text(encoding="utf-8")
    code = _strip_comments(src)

    # Real StageIR + MetalDialect + StageEmitter runtime JIT compilation & caching
    assert '#include "expr/jit_codegen/metal_dialect.hpp"' in src
    assert '#include "expr/jit_codegen/stage_emitter.hpp"' in src
    assert '#include "expr/jit_codegen/stage_ir.hpp"' in src
    assert "MetalDialect" in code
    assert "StageEmitter" in code
    assert "CanonicalizeStageIR" in code
    assert "ValidateMetalStageSupport" in code
    assert "newLibraryWithSource:" in code
    assert "MetalStageKernelCache" in code

    # 2-slot double-buffered async MTLCommandBuffer wave ring + Metal 3 indirect resource tracking
    assert "kMetalWaveRingSlots = 2u" in code
    assert "slotIdx & 1u" in code
    assert "dispatch_semaphore_t" in code
    assert "addCompletedHandler:" in code
    assert "commit]" in code
    assert "waitUntilCompleted]" in code
    assert "m8::flush()" in code
    assert "useResource:" in code
    assert "MTLResourceStorageModeShared" in code

    # All 4 TenzzaGpuSchedMorselKind paths + fd_stripped_group_indices + 8 exact C ABI exports
    for kind in [
        "TENZZA_MORSEL_COLD_WHOLE_RG",
        "TENZZA_MORSEL_WARM_STORE_REF",
        "TENZZA_MORSEL_SPILL_SLAB",
    ]:
        assert kind in code, f"Missing morsel kind handling for {kind}"
    assert "fd_stripped_group_indices" in code
    for sym in EXPECTED_SCHEDULER_EXPORTS:
        assert re.search(rf"\b{re.escape(sym)}\s*\(", code), f"Missing C ABI export {sym}"

    # Zero CUDA/HIP/Linux headers in engine/metal/metal_gpu_scheduler.mm (check stripped code / includes)
    forbidden_includes = [
        "cuda_runtime",
        "cuda.h",
        "hip_runtime",
        "liburing",
        "cufile",
        "gpu_compat",
        "sys/syscall",
    ]
    for bad in forbidden_includes:
        assert bad not in code, f"Forbidden non-Apple token/include {bad!r} in metal_gpu_scheduler.mm"


def test_r2_hardening_invariants_p0_p1_p2() -> None:
    """Verify all R2 review fixes across Metal scheduler, shaders, memory, context, and upload bridge."""
    sched_src = METAL_SCHEDULER_MM.read_text(encoding="utf-8")
    sched_code = _strip_comments(sched_src)
    msl_code = _strip_comments(TZDB_DECODE_METAL.read_text(encoding="utf-8"))
    mem_code = _strip_comments(METAL_MEMORY_MM.read_text(encoding="utf-8"))
    ctx_hpp = _strip_comments(METAL_CONTEXT_HPP.read_text(encoding="utf-8"))
    ctx_mm = _strip_comments(METAL_CONTEXT_MM.read_text(encoding="utf-8"))
    upload_code = _strip_comments(UPLOAD_BRIDGE_CPP.read_text(encoding="utf-8"))

    # [P0-1] MetalWaveRing drainAll(false) + ScopedRingCancelGuard prevents early-exit on_drain UAF
    assert "drainAll(bool invoke_callbacks = true)" in sched_code
    assert "~MetalWaveRing() { (void)drainAll(false); }" in sched_code
    assert "struct ScopedRingCancelGuard" in sched_code
    stage_ir_body = _extract_function_body(sched_src, "ExecuteScanAggStageIRWaves")
    assert "ScopedRingCancelGuard" in stage_ir_body
    spill_body = _extract_function_body(sched_src, "ExecuteSpillAggMetalWaves")
    pos_store = spill_body.find("UmaSpillStore store(")
    pos_io_fail = spill_body.find("bool io_fail = false;")
    pos_ring = spill_body.find("MetalWaveRing ring(")
    pos_guard = spill_body.find("ScopedRingCancelGuard cancel_guard(ring);")
    assert pos_store != -1 and pos_io_fail != -1 and pos_ring != -1 and pos_guard != -1
    assert pos_store < pos_io_fail < pos_ring < pos_guard
    # Unconditional RAII teardown in ~UmaSpillStore() and NO drainAll inside finish_err
    # (prevents self-deadlock when finish_err runs while a loop-local ScopedWaveSlot is live).
    assert "~UmaSpillStore() { closeAll(); }" in sched_code
    for fn_name in ("ExecuteScanAggMetalWaves", "ExecuteSipProbeMetalWaves", "ExecuteSpillAggMetalWaves"):
        fn_body = _extract_function_body(sched_src, fn_name)
        ferr_m = re.search(r"auto\s+finish_err\s*=\s*\[&\]\s*\([^)]*\)\s*\{([^}]*)\}", fn_body, flags=re.S)
        assert ferr_m is not None, f"finish_err lambda not found in {fn_name}"
        assert "drainAll" not in ferr_m.group(1), (
            f"{fn_name}::finish_err must not call drainAll while ScopedWaveSlot may be live"
        )

    # [P0-2] Canonical column mapping via orig_col_idx in ExecuteScanAggStageIRWaves
    assert "plan.canon_ir.col_loads.entries[c].orig_col_idx" in stage_ir_body
    assert "plan.col_from_filter[orig]" in stage_ir_body
    assert "plan.col_src_idx[orig]" in stage_ir_body

    # [P0-3] RAII ScopedWaveSlot + nil commandBuffer/encoder guards
    assert "struct ScopedWaveSlot" in sched_code
    assert "if (cmdBuf == nil)" in _extract_function_body(sched_src, "submitSlotAsync")
    assert "if (!cmd || !enc)" in stage_ir_body
    assert "if (!fc || !fe)" in _extract_function_body(sched_src, "ExecuteScanAggMetalWaves")
    assert "if (!ac || !ae)" in _extract_function_body(sched_src, "ExecuteScanAggMetalWaves")
    assert "if (!pc_cmd || !pe)" in _extract_function_body(sched_src, "ExecuteSipProbeMetalWaves")
    assert "if (!pcmd || !penc)" in spill_body

    # [P0-4] Lowered SSA register raw_ir.sink.project_regs[0] in ExecuteWarmStoreStageIRWaves
    warm_body = _extract_function_body(sched_src, "ExecuteWarmStoreStageIRWaves")
    assert "raw_ir.sink.project_regs[0]" in warm_body
    assert "prog->output_reg" not in warm_body

    # [P0-5] Canonical F32/F64 GROUP BY keys in staging & MSL agg kernel
    res_stage_body = _extract_function_body(sched_src, "StageResidentSliceForGpu")
    assert "CanonicalizeF32" in res_stage_body
    assert "CanonicalizeF64" in res_stage_body
    assert "FloatToBits" in res_stage_body
    agg_msl_body = _extract_function_body(TZDB_DECODE_METAL.read_text(encoding="utf-8"), "metal_sched_wave_agg_grouped")
    assert "kc.pfx8_gpu_addr != 0ul" in agg_msl_body

    # [P0-6] Narrow predicate constant range check & U64 SUM_I128 guard in TryBuildScanAggMetalStagePlan
    plan_body = _extract_function_body(sched_src, "TryBuildScanAggMetalStagePlan")
    assert "FitsInMetalDType" in plan_body
    assert "vdt == TENZZA_DTYPE_U64" in plan_body

    # [P1-1] ExecuteWarmStoreStageIRWaves hardening: fl[1] fallback, ov->d_valid_bits, string/probe reject, byte bounds
    assert "if (fl[0] != 0u)" in warm_body
    assert "if (fl[1] != 0u)" in warm_body
    assert "canon_ir.num_string_preds > 0u" in warm_body
    assert "!canon_ir.inline_str_preds.empty()" in warm_body
    assert "!canon_ir.probes.empty()" in warm_body
    assert "m8::resolveAlloc(ov->d_valid_bits, ov_ra, std::max<size_t>(mask_bytes, 1u))" in warm_body

    # [P1-2] num_sps > 0u guards in tzdb_decode.metal & SIP agg-mode retry on pair overflow
    eval_msl_body = _extract_function_body(TZDB_DECODE_METAL.read_text(encoding="utf-8"), "metal_sched_eval_preds")
    sip_msl_body = _extract_function_body(TZDB_DECODE_METAL.read_text(encoding="utf-8"), "metal_sched_sip_probe")
    assert "cfg.num_sps > 0u" in eval_msl_body
    assert "cfg.num_sps > 0u" in sip_msl_body
    sip_host_body = _extract_function_body(sched_src, "ExecuteSipProbeMetalWaves")
    assert "run_sip(npairs, 0u, false)" in sip_host_body

    # [P1-3] Shared m8::getPipeline (no duplicate metal_source.hpp, no permanent initialized failure latch)
    assert '#include "metal_source.hpp"' not in sched_src
    assert "m8::getPipeline(" in _extract_function_body(sched_src, "GetMetalWavePipelines")
    assert "initialized" not in _extract_function_body(sched_src, "GetMetalWavePipelines")
    assert "getPipeline(const char *name)" in ctx_hpp
    assert "Pipeline getPipeline(const char *name)" in ctx_mm

    # [P2-1] metal_memory.mm wraparound guard in hasOverlapLocked
    assert "UINTPTR_MAX - startAddr" in _extract_function_body(mem_code, "tenzza_device_wrap_host_uma")

    # [P2-2] column_bridge_upload.cpp defers host_valid allocation until after UMA fast path
    up_vec_body = _extract_function_body(upload_code, "UploadVectorToDeviceColumn")
    pos_uma = up_vec_body.find("IsDeviceUnifiedMemoryCached(device_id)")
    pos_hv_after = up_vec_body.find("std::vector<uint64_t> host_valid", pos_uma)
    assert pos_uma != -1 and pos_hv_after != -1 and pos_hv_after > pos_uma


def test_metal_199_symbol_exact_parity_zero_duplicates() -> None:
    hdr_syms: set[str] = set()
    for hdr in sorted((REPO_ROOT / "engine" / "include").glob("tenzza_*.h")):
        text = _strip_comments(hdr.read_text(encoding="utf-8"))
        for m in re.finditer(
            r"(?:^|\n)\s*(?!typedef|static)[A-Za-z_][A-Za-z0-9_\s\*]*?\b(tenzza_[a-z0-9_]+)\s*\(",
            text,
        ):
            hdr_syms.add(m.group(1))
    assert len(hdr_syms) == 199, f"Expected locked 199 C ABI header symbols, got {len(hdr_syms)}"

    metal_defs: dict[str, list[str]] = {}
    # Match engine/cmake/backend_metal.cmake SSOT: all engine/metal/*.mm + shared CPU ref codec TU.
    metal_tus = sorted(METAL_DIR.glob("*.mm")) + [
        REPO_ROOT / "engine" / "storage" / "tzdb_decode_cpu_ref.hip"
    ]
    for tu in metal_tus:
        text = _strip_comments(tu.read_text(encoding="utf-8"))
        for m in re.finditer(
            r"(?:^|\n)\s*(?:extern\s+\"C\"\s+)?(?!typedef|static|return)[A-Za-z_][A-Za-z0-9_\s\*]*?\b"
            r"(tenzza_[a-z0-9_]+)\s*\([^{;]*\)\s*(?:try\s*)?\{",
            text,
        ):
            metal_defs.setdefault(m.group(1), []).append(tu.name)

    dups = {k: v for k, v in metal_defs.items() if len(v) > 1}
    assert not dups, f"Duplicate Metal C ABI definitions: {dups}"
    missing = sorted(hdr_syms - set(metal_defs.keys()))
    extra = sorted(set(metal_defs.keys()) - hdr_syms)
    assert not missing, f"Missing Metal C ABI definitions: {missing}"
    assert not extra, f"Unexpected extra Metal C ABI definitions: {extra}"
    assert len(metal_defs) == 199


# ============================================================================
# 4. Embedded MSL Shader & Struct Layout Parity Verification
# ============================================================================


def test_embed_shaders_and_scheduler_msl_struct_parity(tmp_path: pathlib.Path) -> None:
    shaders = sorted(SHADER_DIR.glob("*.metal"))
    out_hpp = tmp_path / "p4_8_metal_source.hpp"
    proc = subprocess.run(
        [sys.executable, str(EMBED_SCRIPT), str(out_hpp)] + [str(s) for s in shaders],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"embed_shaders.py failed:\n{proc.stderr}"
    embedded = out_hpp.read_text(encoding="utf-8")

    kernels: dict[str, list[str]] = {}
    structs: dict[str, list[str]] = {}
    for shader in shaders:
        code = _strip_comments(shader.read_text(encoding="utf-8"))
        for m in re.finditer(r"\bkernel\s+void\s+([A-Za-z_]\w*)\s*\(", code):
            kernels.setdefault(m.group(1), []).append(shader.name)
        for m in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{", code):
            structs.setdefault(m.group(1), []).append(shader.name)

    assert not {k: v for k, v in kernels.items() if len(v) > 1}
    assert not {k: v for k, v in structs.items() if len(v) > 1}

    for kname in EXPECTED_SCHEDULER_KERNELS:
        assert kernels.get(kname) == ["tzdb_decode.metal"], f"Kernel {kname} missing or mislocated"
        assert f"kernel void {kname}(" in embedded

    host_src = METAL_SCHEDULER_MM.read_text(encoding="utf-8")
    msl_src = TZDB_DECODE_METAL.read_text(encoding="utf-8")
    for sname, expected_sz in EXPECTED_SCHEDULER_STRUCTS:
        hf = _parse_struct_fields(host_src, sname)
        mf = _parse_struct_fields(msl_src, sname)
        assert hf == mf, f"Struct field mismatch for {sname}: host={hf} vs msl={mf}"
        assert _layout_sizeof(hf) == _layout_sizeof(mf) == expected_sz
        assert re.search(rf"sizeof\({re.escape(sname)}\)\s*==\s*{expected_sz}u", host_src)


def test_tzdb_decode_msl_cpp20_syntax_and_typecheck(tmp_path: pathlib.Path) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not installed")

    shim = r"""
#include <climits>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
namespace metal {
using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = unsigned long;
struct uint2 { uint x, y; uint2() = default; constexpr uint2(uint a, uint b) : x(a), y(b) {} };
struct ulong2 { ulong x, y; ulong2() = default; constexpr ulong2(ulong a, ulong b) : x(a), y(b) {} };
struct atomic_uint { uint v; };
struct atomic_ulong { ulong v; };
enum memory_order { memory_order_relaxed };
enum thread_scope { thread_scope_threadgroup, thread_scope_device };
namespace mem_flags { constexpr int mem_none = 0; constexpr int mem_device = 1; constexpr int mem_threadgroup = 2; }
inline void threadgroup_barrier(int) {}
inline void atomic_thread_fence(int, memory_order, thread_scope) {}
inline uint atomic_load_explicit(const atomic_uint *p, memory_order) { return p->v; }
inline void atomic_store_explicit(atomic_uint *p, uint v, memory_order) { p->v = v; }
inline uint atomic_fetch_add_explicit(atomic_uint *p, uint v, memory_order) { return p->v + v; }
inline uint atomic_fetch_or_explicit(atomic_uint *p, uint v, memory_order) { return p->v | v; }
inline uint atomic_exchange_explicit(atomic_uint *p, uint v, memory_order) { return p->v = v; }
inline bool atomic_compare_exchange_weak_explicit(atomic_uint *p, uint *e, uint d, memory_order, memory_order) {
    if (p->v == *e) { p->v = d; return true; } *e = p->v; return false;
}
inline void atomic_max_explicit(atomic_ulong *p, ulong v, memory_order) { if (v > p->v) p->v = v; }
inline void atomic_min_explicit(atomic_ulong *p, ulong v, memory_order) { if (v < p->v) p->v = v; }
template <typename To, typename From> inline To as_type(From f) { To t{}; std::memcpy(&t, &f, sizeof(To)); return t; }
inline uint clz(uint x) { return x ? uint(__builtin_clz(x)) : 32u; }
inline ulong clz(ulong x) { return x ? ulong(__builtin_clzll(x)) : 64ul; }
inline uint ctz(uint x) { return x ? uint(__builtin_ctz(x)) : 32u; }
inline ulong ctz(ulong x) { return x ? ulong(__builtin_ctzll(x)) : 64ul; }
inline uint popcount(uint x) { return uint(__builtin_popcount(x)); }
inline ulong popcount(ulong x) { return ulong(__builtin_popcountll(x)); }
inline ulong mulhi(ulong a, ulong b) { return ulong(((__uint128_t)a * (__uint128_t)b) >> 64); }
inline long mulhi(long a, long b) { return long(((__int128)a * (__int128)b) >> 64); }
inline uint simd_shuffle_up(uint v, uint) { return v; }
inline uint simd_broadcast(uint v, uint) { return v; }
inline uint simd_prefix_exclusive_sum(uint v) { return v; }
inline uint simd_or(uint v) { return v; }
template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }
}
using namespace metal;
#define kernel
#define device
#define constant const
#define thread
#define threadgroup
"""

    def to_cpp(path: pathlib.Path) -> str:
        t = path.read_text(encoding="utf-8")
        t = re.sub(r"#include\s+<metal_stdlib>", "", t)
        t = re.sub(r"using\s+namespace\s+metal\s*;", "", t)
        return re.sub(r"\[\[[^\]]+\]\]", "", t)

    tu = tmp_path / "tzdb_decode_msl.cpp"
    tu.write_text(
        shim
        + "\n"
        + to_cpp(SHADER_DIR / "soft_f64.metal")
        + "\n"
        + to_cpp(SHADER_DIR / "soft_i128.metal")
        + "\n"
        + to_cpp(TZDB_DECODE_METAL),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            gxx,
            "-std=c++20",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Wno-unused-variable",
            "-Wno-sign-compare",
            str(tu),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"tzdb_decode.metal C++20 syntax/typecheck failed:\n{proc.stderr}"


# ============================================================================
# 5. Real `g++ -x c++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only` Check
#    on metal_memory.mm & metal_gpu_scheduler.mm
# ============================================================================


def _write_apple_metal_cpp20_stubs(stubs_dir: pathlib.Path) -> None:
    (stubs_dir / "Foundation").mkdir(parents=True, exist_ok=True)
    (stubs_dir / "Metal").mkdir(parents=True, exist_ok=True)
    (stubs_dir / "dispatch").mkdir(parents=True, exist_ok=True)

    (stubs_dir / "dispatch" / "dispatch.h").write_text(
        """#pragma once
#include <cstdint>
using dispatch_semaphore_t = void*;
using dispatch_time_t = uint64_t;
constexpr dispatch_time_t DISPATCH_TIME_FOREVER = ~0ULL;
inline dispatch_semaphore_t dispatch_semaphore_create(long) { return nullptr; }
inline long dispatch_semaphore_wait(dispatch_semaphore_t, dispatch_time_t) { return 0; }
inline long dispatch_semaphore_signal(dispatch_semaphore_t) { return 0; }
""",
        encoding="utf-8",
    )

    (stubs_dir / "Foundation" / "Foundation.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
#define API_AVAILABLE(...)
constexpr std::nullptr_t nil = nullptr;
using NSUInteger = size_t;
using NSInteger = ptrdiff_t;

template <typename T>
struct Id {
    T *ptr = nullptr;
    Id() = default;
    Id(std::nullptr_t) : ptr(nullptr) {}
    explicit Id(T *p) : ptr(p) {}
    Id &operator=(std::nullptr_t) { ptr = nullptr; return *this; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
    bool operator==(std::nullptr_t) const noexcept { return ptr == nullptr; }
    bool operator!=(std::nullptr_t) const noexcept { return ptr != nullptr; }
    bool operator==(const Id &o) const noexcept { return ptr == o.ptr; }
    bool operator!=(const Id &o) const noexcept { return ptr != o.ptr; }
    bool operator<(const Id &o) const noexcept { return ptr < o.ptr; }
    T *operator->() const noexcept { return ptr; }
    // Forwarded properties & ObjC selectors via CRTP-like traits below
    void *contents = nullptr;
    uint64_t gpuAddress = 0ULL;
    size_t length = 0u;
    size_t maxBufferLength = 0u;
    uint32_t status = 4u;
    size_t initialCapacity = 0u;
    const char *UTF8String = "";
    struct LocDesc { const char *UTF8String = ""; } localizedDescription;

    size_t length_fn() const noexcept { return length; }
    // Method forwarders
    bool hasUnifiedMemory() const noexcept { return true; }
    bool supportsFamily(int) const noexcept { return true; }
    uint64_t recommendedMaxWorkingSetSize() const noexcept { return 0ULL; }
    uint64_t currentAllocatedSize() const noexcept { return 0ULL; }
    size_t length_sel() const noexcept { return length; }
    template <typename... A> Id<T> newBufferWithLength_options(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> newBufferWithBytes_length_options(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> newBufferWithBytesNoCopy_length_options_deallocator(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> newLibraryWithSource_options_error(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> newFunctionWithName(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> newComputePipelineStateWithFunction_error(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> newResidencySetWithDescriptor_error(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> newCommandQueue(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> commandBuffer(A...) const noexcept { return nullptr; }
    template <typename... A> Id<T> computeCommandEncoder(A...) const noexcept { return nullptr; }
    template <typename... A> void useResource_usage(A...) const noexcept {}
    template <typename... A> void setComputePipelineState(A...) const noexcept {}
    template <typename... A> void setBuffer_offset_atIndex(A...) const noexcept {}
    template <typename... A> void setBytes_length_atIndex(A...) const noexcept {}
    template <typename... A> void dispatchThreadgroups_threadsPerThreadgroup(A...) const noexcept {}
    void endEncoding() const noexcept {}
    template <typename F> void addCompletedHandler(F &&) const noexcept {}
    void commit() const noexcept {}
    void waitUntilCompleted() const noexcept {}
    void requestResidency() const noexcept {}
    template <typename A> void addAllocation(A) const noexcept {}
    template <typename A> void removeAllocation(A) const noexcept {}
    template <typename U> operator Id<U>() const noexcept { return Id<U>{}; }
};

struct NSString {};
struct NSError {};
inline Id<NSString> NSString_stringWithUTF8String(const char *) { return Id<NSString>{}; }
""",
        encoding="utf-8",
    )

    (stubs_dir / "Metal" / "Metal.h").write_text(
        """#pragma once
#include <Foundation/Foundation.h>
struct MTLDevice {};
struct MTLBuffer {};
struct MTLCommandQueue {};
struct MTLCommandBuffer {};
struct MTLComputeCommandEncoder {};
struct MTLComputePipelineState {};
struct MTLLibrary {};
struct MTLFunction {};
struct MTLResidencySet {};
struct MTLResidencySetDescriptor {};
constexpr uint32_t MTLResourceStorageModeShared = 0u;
constexpr uint32_t MTLResourceUsageRead = 1u;
constexpr uint32_t MTLResourceUsageWrite = 2u;
constexpr uint32_t MTLCommandBufferStatusCompleted = 4u;
constexpr int MTLGPUFamilyMetal4 = 1009;
struct MTLSize { size_t width, height, depth; };
inline MTLSize MTLSizeMake(size_t w, size_t h, size_t d) { return {w, h, d}; }
inline Id<MTLResidencySetDescriptor> MTLResidencySetDescriptor_new() { return Id<MTLResidencySetDescriptor>{}; }
""",
        encoding="utf-8",
    )


def test_metal_memory_and_scheduler_cpp20_werror_syntax_check(tmp_path: pathlib.Path) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not installed")

    stubs = tmp_path / "metal_stubs"
    _write_apple_metal_cpp20_stubs(stubs)

    # Translate metal_memory.hpp and metal_context.hpp into stubs so `#import` & `id<...>` compile cleanly
    for hdr_name in ("metal_memory.hpp", "metal_context.hpp"):
        hdr_src = (METAL_DIR / hdr_name).read_text(encoding="utf-8")
        (stubs / hdr_name).write_text(_translate_objc_to_cpp20(hdr_src), encoding="utf-8")

    # Note: `[iter->second length]` uses `.length` member property vs method name clash in C++20;
    # rewrite `.length()` method calls in translated C++ to `.length_sel()`.
    for mm_path in (METAL_MEMORY_MM, METAL_SCHEDULER_MM):
        translated = _translate_objc_to_cpp20(mm_path.read_text(encoding="utf-8"))
        translated = re.sub(r"\.length\(\)", ".length_sel()", translated)
        out_cpp = stubs / f"{mm_path.stem}.cpp"
        out_cpp.write_text(translated, encoding="utf-8")
        proc = subprocess.run(
            [
                gxx,
                "-x",
                "c++",
                "-std=c++20",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{stubs}",
                f"-I{REPO_ROOT / 'engine'}",
                f"-I{REPO_ROOT / 'engine' / 'include'}",
                f"-I{METAL_DIR}",
                str(out_cpp),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"g++ -std=c++20 -Wall -Wextra -Werror failed on {mm_path.name}:\n{proc.stderr}"
        )
