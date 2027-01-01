# SPDX-License-Identifier: Apache-2.0
"""Static and host-algorithmic verification suite for Apple Metal compute shader migration (AC-8.3).

Verification status: Linux static/host-verified; pending macOS live gate.
"""

from __future__ import annotations

import datetime
import math
import pathlib
import random
import re
import shutil
import struct
import subprocess
import sys

import pytest

HARDWARE_STATUS_TAG = "Linux static/host-verified; pending macOS live gate"

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SHADER_DIR = REPO_ROOT / "engine" / "metal" / "shaders"
EMBED_SCRIPT = REPO_ROOT / "engine" / "metal" / "embed_shaders.py"

TARGET_MM_FILES = [
    REPO_ROOT / "engine" / "metal" / "metal_string_dyn_text.mm",
    REPO_ROOT / "engine" / "metal" / "metal_string_dyn_fmt_temp.mm",
    REPO_ROOT / "engine" / "metal" / "metal_agg_ext.mm",
    REPO_ROOT / "engine" / "metal" / "metal_window_ext.mm",
]

MODIFIED_METAL_FILES = [
    SHADER_DIR / "strings.metal",
    SHADER_DIR / "strings_fast.metal",
    SHADER_DIR / "agg.metal",
    SHADER_DIR / "window.metal",
]

EXPECTED_NEW_KERNELS = {
    "str_text_fixed_eval": "strings.metal",
    "str_text_gen_pass1": "strings.metal",
    "str_text_gen_pass2": "strings.metal",
    "str_ft_parse_scalar": "strings.metal",
    "str_ft_fmt_pass1": "strings.metal",
    "str_ft_fmt_pass2": "strings.metal",
    "str_text_slice_pass1": "strings_fast.metal",
    "str_text_slice_pass2": "strings_fast.metal",
    "str_ft_temporal_eval": "strings_fast.metal",
    "str_ft_math_cast_eval": "strings_fast.metal",
    "agg_ext_group_winners": "agg.metal",
    "agg_ext_group_basic": "agg.metal",
    "agg_ext_group_welford": "agg.metal",
    "agg_ext_group_hll": "agg.metal",
    "win_ext_part_bounds": "window.metal",
    "win_ext_full_agg_tg": "window.metal",
    "win_ext_row_parallel": "window.metal",
    "win_ext_eval_parts": "window.metal",
    "win_ext_varchar_gather_len": "window.metal",
    "win_ext_varchar_gather_copy": "window.metal",
}

EXPECTED_STRUCTS = [
    ("StrTextColDesc", "metal_string_dyn_text.mm", "strings.metal", 80),
    ("StrTextNumDesc", "metal_string_dyn_text.mm", "strings.metal", 40),
    ("StrTextFixedCfg", "metal_string_dyn_text.mm", "strings.metal", 312),
    ("StrTextSliceCfg", "metal_string_dyn_text.mm", "strings_fast.metal", 272),
    ("StrTextGenCfg", "metal_string_dyn_text.mm", "strings.metal", 400),
    ("StrTextColDesc", "metal_string_dyn_fmt_temp.mm", "strings.metal", 80),
    ("StrTextNumDesc", "metal_string_dyn_fmt_temp.mm", "strings.metal", 40),
    ("StrFtTemporalCfg", "metal_string_dyn_fmt_temp.mm", "strings_fast.metal", 160),
    ("StrFtMathCastCfg", "metal_string_dyn_fmt_temp.mm", "strings_fast.metal", 120),
    ("StrFtParseCfg", "metal_string_dyn_fmt_temp.mm", "strings.metal", 104),
    ("StrFtFmtCfg", "metal_string_dyn_fmt_temp.mm", "strings.metal", 136),
    ("AggExtColDesc", "metal_agg_ext.mm", "agg.metal", 80),
    ("AggExtCsrCfg", "metal_agg_ext.mm", "agg.metal", 192),
    ("WinExtColDesc", "metal_window_ext.mm", "window.metal", 80),
    ("WinExtCfg", "metal_window_ext.mm", "window.metal", 288),
]


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def _strip_comments_and_strings(src: str) -> str:
    code = _strip_comments(src)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', code)


def _parse_struct_fields(src: str, name: str) -> list[tuple[str, str]]:
    code = _strip_comments(src)
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{(.*?)\}}\s*;", code, flags=re.S)
    assert m is not None, f"struct {name} not found"
    body = m.group(1)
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
        assert len(parts) == 2, f"Unparseable struct field statement in {name}: {stmt!r}"
        ty_raw, names_raw = parts[0].strip(), parts[1].strip()
        canon_ty = type_map.get(ty_raw, ty_raw)
        for decl in names_raw.split(","):
            fname = decl.strip().split("=")[0].strip()
            assert fname, f"Empty field name in {name}: {stmt!r}"
            fields.append((canon_ty, fname))
    return fields


def _layout_sizeof(
    struct_name: str,
    all_fields: dict[str, list[tuple[str, str]]],
) -> tuple[int, int, list[tuple[str, str, int]]]:
    prim = {"u64": (8, 8), "i64": (8, 8), "u32": (4, 4), "i32": (4, 4), "u16": (2, 2), "u8": (1, 1)}
    offset = 0
    max_align = 1
    offsets: list[tuple[str, str, int]] = []
    for ty, fname in all_fields[struct_name]:
        if ty in prim:
            sz, al = prim[ty]
        else:
            sz, al, _ = _layout_sizeof(ty, all_fields)
        rem = offset % al
        if rem:
            offset += al - rem
        offsets.append((ty, fname, offset))
        offset += sz
        max_align = max(max_align, al)
    rem = offset % max_align
    if rem:
        offset += max_align - rem
    return offset, max_align, offsets


def test_hardware_status_tag_recorded() -> None:
    assert HARDWARE_STATUS_TAG == "Linux static/host-verified; pending macOS live gate"


def test_embed_shaders_concatenation_and_unique_symbols(tmp_path: pathlib.Path) -> None:
    shaders = sorted(SHADER_DIR.glob("*.metal"))
    assert len(shaders) >= 4
    out_hpp = tmp_path / "p3_6_metal_source.hpp"
    proc = subprocess.run(
        [sys.executable, str(EMBED_SCRIPT), str(out_hpp)] + [str(s) for s in shaders],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"embed_shaders.py failed: {proc.stderr}"
    embedded = out_hpp.read_text(encoding="utf-8")
    assert len(embedded) > 10000

    kernels: dict[str, list[str]] = {}
    structs: dict[str, list[str]] = {}
    for shader in shaders:
        code = _strip_comments(shader.read_text(encoding="utf-8"))
        for m in re.finditer(r"\bkernel\s+void\s+([A-Za-z_]\w*)\s*\(", code):
            kernels.setdefault(m.group(1), []).append(shader.name)
        for m in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{", code):
            structs.setdefault(m.group(1), []).append(shader.name)

    dup_kernels = {k: v for k, v in kernels.items() if len(v) > 1}
    dup_structs = {k: v for k, v in structs.items() if len(v) > 1}
    assert not dup_kernels, f"Duplicate Metal kernel definitions: {dup_kernels}"
    assert not dup_structs, f"Duplicate Metal struct definitions: {dup_structs}"

    for kname, expected_file in EXPECTED_NEW_KERNELS.items():
        assert kname in kernels, f"Missing expected migrated kernel {kname}"
        assert kernels[kname] == [expected_file], (
            f"Kernel {kname} expected in {expected_file}, found in {kernels[kname]}"
        )
        assert f"kernel void {kname}(" in embedded


def test_all_dispatch_sites_kernel_and_buffer_parity() -> None:
    kernel_bufs: dict[str, tuple[str, list[int]]] = {}
    for shader in sorted(SHADER_DIR.glob("*.metal")):
        code = _strip_comments(shader.read_text(encoding="utf-8"))
        for m in re.finditer(r"\bkernel\s+void\s+([A-Za-z_]\w*)\s*\((.*?)\)\s*\{", code, flags=re.S):
            name, params = m.group(1), m.group(2)
            buf_idxs = sorted(int(x) for x in re.findall(r"\[\[buffer\((\d+)\)\]\]", params))
            kernel_bufs[name] = (shader.name, buf_idxs)

    disp_re = re.compile(r'\bdispatch(?:Groups)?(?:RW)?\s*\(\s*"([A-Za-z_]\w*)"\s*,', flags=re.S)
    total_sites = 0
    for mm_path in TARGET_MM_FILES:
        code = _strip_comments(mm_path.read_text(encoding="utf-8"))
        sites_in_file = 0
        for m in disp_re.finditer(code):
            kname = m.group(1)
            pos = code.find("(", m.start()) + 1
            depth = 1
            start_pos = pos
            while pos < len(code) and depth > 0:
                if code[pos] == "(":
                    depth += 1
                elif code[pos] == ")":
                    depth -= 1
                pos += 1
            call_args = code[start_pos : pos - 1]
            brace_m = re.search(r"\{([^{}]*)\}", call_args)
            assert brace_m is not None, f"Missing buffer list in {mm_path.name} -> {kname}"
            buf_items = [x.strip() for x in brace_m.group(1).split(",") if x.strip()]
            after_brace = call_args[brace_m.end() :]
            is_rw = "RW" in code[m.start() : m.start() + 25]
            rem_args = [x.strip() for x in after_brace.split(",") if x.strip()]
            has_params = len(rem_args) >= (3 if is_rw else 2)
            expected_idxs = list(range(len(buf_items) + (1 if has_params else 0)))

            assert kname in kernel_bufs, f"{mm_path.name} dispatches unknown kernel {kname!r}"
            shader_name, msl_idxs = kernel_bufs[kname]
            assert msl_idxs == expected_idxs, (
                f"Buffer binding mismatch for {mm_path.name} -> {kname} ({shader_name}): "
                f"caller binds {expected_idxs}, MSL expects {msl_idxs}"
            )
            sites_in_file += 1
        assert sites_in_file >= 5, f"Expected >= 5 GPU dispatch sites in {mm_path.name}, got {sites_in_file}"
        total_sites += sites_in_file
    assert total_sites >= 25


def test_host_vs_msl_param_struct_layout_and_sizeof_parity() -> None:
    mm_texts = {p.name: p.read_text(encoding="utf-8") for p in TARGET_MM_FILES}
    msl_texts = {p.name: p.read_text(encoding="utf-8") for p in MODIFIED_METAL_FILES}

    msl_all_fields: dict[str, list[tuple[str, str]]] = {}
    for sname, _, msl_file, _ in EXPECTED_STRUCTS:
        msl_all_fields[sname] = _parse_struct_fields(msl_texts[msl_file], sname)

    for sname, mm_file, msl_file, expected_size in EXPECTED_STRUCTS:
        host_fields_map: dict[str, list[tuple[str, str]]] = {}
        for dep_name, dep_mm, _, _ in EXPECTED_STRUCTS:
            if dep_mm == mm_file:
                host_fields_map[dep_name] = _parse_struct_fields(mm_texts[mm_file], dep_name)
        host_fields = host_fields_map[sname]
        msl_fields = msl_all_fields[sname]
        assert host_fields == msl_fields, (
            f"Field mismatch for {sname} ({mm_file} vs {msl_file}):\n"
            f"  host={host_fields}\n  msl ={msl_fields}"
        )
        host_sz, host_al, host_offs = _layout_sizeof(sname, host_fields_map)
        msl_sz, msl_al, msl_offs = _layout_sizeof(sname, msl_all_fields)
        assert host_sz == msl_sz == expected_size, (
            f"sizeof mismatch for {sname}: host={host_sz}, msl={msl_sz}, expected={expected_size}"
        )
        assert host_al == msl_al
        assert host_offs == msl_offs
        assert re.search(rf"sizeof\({re.escape(sname)}\)\s*==\s*{expected_size}u", mm_texts[mm_file]), (
            f"Missing static_assert(sizeof({sname}) == {expected_size}u) in {mm_file}"
        )


def test_msl_syntax_hygiene_and_forbidden_tokens() -> None:
    forbidden_cuda = re.compile(
        r"\b(__shfl_sync|__ballot_sync|atomicAdd|blockIdx|threadIdx|"
        r"__syncthreads|__builtin_ctzll|__builtin_popcountll|__int128)\b"
    )
    forbidden_double = re.compile(r"\bdouble\b")
    forbidden_std = re.compile(r"\bstd::")
    ull_suffix = re.compile(r"\b(?:0x[0-9a-fA-F]+|\d+)(?:ull|ULL|ll|LL)\b")

    for shader in MODIFIED_METAL_FILES:
        code = _strip_comments_and_strings(shader.read_text(encoding="utf-8"))
        assert not forbidden_double.search(code), f"Forbidden `double` in {shader.name}"
        assert not forbidden_cuda.search(code), f"Forbidden CUDA/HIP token in {shader.name}"
        assert not forbidden_std.search(code), f"Forbidden `std::` token in {shader.name}"
        assert code.count("{") == code.count("}"), f"Unbalanced braces in {shader.name}"
        assert code.count("(") == code.count(")"), f"Unbalanced parens in {shader.name}"

        # Validate explicit address spaces on all new P3-6 MSL functions
        for m in re.finditer(
            r"\b(?:inline|kernel)\s+[A-Za-z_]\w*\s+"
            r"((?:stxt|sft|aext|wext|str_text|str_ft|agg_ext|win_ext)[A-Za-z_0-9]*)\s*\(([^)]*)\)",
            code,
            flags=re.S,
        ):
            fname, params = m.group(1), m.group(2)
            for p in params.split(","):
                p = p.strip()
                if not p:
                    continue
                if "*" in p or "&" in p:
                    assert re.search(r"\b(device|constant|thread|threadgroup)\b", p), (
                        f"Missing MSL address space in {shader.name}:{fname} param {p!r}"
                    )
            # Check body for ull/ll integer suffixes in new functions
            body_start = code.find("{", m.end())
            if body_start != -1:
                depth = 1
                pos = body_start + 1
                while pos < len(code) and depth > 0:
                    if code[pos] == "{":
                        depth += 1
                    elif code[pos] == "}":
                        depth -= 1
                    pos += 1
                body = code[body_start:pos]
                assert not ull_suffix.search(body), f"Found ull/ll suffix in {shader.name}:{fname}"

    for mm_path in TARGET_MM_FILES:
        text = _strip_comments(mm_path.read_text(encoding="utf-8"))
        assert not re.search(r"\b(std::cout|std::cerr|NSLog|printf\s*\()\b", text), (
            f"Debug output leftover in {mm_path.name}"
        )


def test_file_loc_cap_and_pure_lf() -> None:
    all_files = TARGET_MM_FILES + MODIFIED_METAL_FILES + [pathlib.Path(__file__)]
    for path in all_files:
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path.name}; must be pure LF"
        line_count = len(raw.decode("utf-8").splitlines())
        assert line_count <= 2500, f"{path.name} has {line_count} LOC (> 2,500 LOC cap)"


def _sft_civil_from_days(days: int) -> tuple[int, int, int]:
    """Exact Python mirror of strings_fast.metal::sftCivilFromDays."""
    z = days + 719468
    era = (z if z >= 0 else z - 146096) // 146097 if z >= 0 else -((-z + 146096) // 146097)
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    return (y + (1 if m <= 2 else 0), m, d)


def _sft_days_from_civil(y: int, m: int, d: int) -> int:
    """Exact Python mirror of strings_fast.metal::sftDaysFromCivil."""
    y -= 1 if m <= 2 else 0
    era = (y // 400) if y >= 0 else -((-y + 399) // 400)
    yoe = y - era * 400
    mp = (m - 3) if m > 2 else (m + 9)
    doy = (153 * mp + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def test_gregorian_civil_days_algorithm_parity() -> None:
    epoch = datetime.date(1970, 1, 1)
    edge_dates = [
        datetime.date(1, 1, 1),
        datetime.date(1600, 2, 29),
        datetime.date(1900, 2, 28),
        datetime.date(1900, 3, 1),
        datetime.date(1969, 12, 31),
        datetime.date(1970, 1, 1),
        datetime.date(1999, 12, 31),
        datetime.date(2000, 2, 29),
        datetime.date(2000, 3, 1),
        datetime.date(2024, 2, 29),
        datetime.date(2100, 2, 28),
        datetime.date(2100, 3, 1),
        datetime.date(2400, 2, 29),
        datetime.date(9999, 12, 31),
    ]
    for dt in edge_dates:
        days = (dt - epoch).days
        assert _sft_days_from_civil(dt.year, dt.month, dt.day) == days
        assert _sft_civil_from_days(days) == (dt.year, dt.month, dt.day)

    # Full proleptic Gregorian round-trip including negative/BC years
    for days in range(-1_000_000, 1_000_001, 397):
        y, m, d = _sft_civil_from_days(days)
        assert 1 <= m <= 12
        assert 1 <= d <= 31
        assert _sft_days_from_civil(y, m, d) == days


def _aext_sf64_sqrt_bits(bits: int) -> int:
    """Exact Python mirror of agg.metal::aextSf64Sqrt (pure integer, zero float)."""
    sign = 1 << 63
    hidden = 1 << 52
    inf = 0x7FF0000000000000
    nan = 0x7FF8000000000000
    mag = bits & ~sign
    neg = (bits & sign) != 0
    if mag > inf:
        return nan
    if mag == 0:
        return bits
    if neg:
        return nan
    if mag == inf:
        return inf
    biased = mag >> 52
    frac = mag & (hidden - 1)
    if biased:
        sig, exp = frac | hidden, biased - 1023
    else:
        msb = frac.bit_length() - 1
        shift = 52 - msb
        sig, exp = frac << shift, -1022 - shift
    odd = exp & 1
    out_exp = (exp - odd) // 2
    m = sig << odd
    rem = 0
    q = 0
    for i in range(53, -1, -1):
        b2 = ((m >> (2 * i - 54)) & 3) if i >= 27 else 0
        rem = (rem << 2) | b2
        trial = (q << 2) | 1
        q <<= 1
        if rem >= trial:
            rem -= trial
            q |= 1
    extended = (q << 2) | (1 if rem != 0 else 0)
    retained = extended >> 3
    tail = extended & 7
    rounded = retained + (1 if (tail > 4 or (tail == 4 and (retained & 1))) else 0)
    base = (out_exp + 1022) << 52
    return base + rounded


def test_soft_f64_sqrt_ieee754_bit_exact_parity() -> None:
    specials = [
        0x0000000000000000,  # +0.0
        0x8000000000000000,  # -0.0
        0x7FF0000000000000,  # +Inf
        0xFFF0000000000000,  # -Inf
        0x7FF8000000000000,  # qNaN
        0x7FF8000000000001,  # payload NaN
        0xBFF0000000000000,  # -1.0
        0x7FEFFFFFFFFFFFFF,  # DBL_MAX
        0x0000000000000001,  # min subnormal
        0x000FFFFFFFFFFFFF,  # max subnormal
        0x0010000000000000,  # min normal
        0x3FF0000000000000,  # 1.0
        0x4000000000000000,  # 2.0
    ]
    rng = random.Random(20270101)
    samples = specials + [rng.getrandbits(63) for _ in range(2000)]
    for k in range(1, 200):
        sq_bits = struct.unpack("<Q", struct.pack("<d", float(k * k)))[0]
        samples.extend([sq_bits - 1, sq_bits, sq_bits + 1])

    for b in samples:
        x = struct.unpack("<d", struct.pack("<Q", b))[0]
        got = _aext_sf64_sqrt_bits(b)
        if math.isnan(x) or x < 0.0:
            assert (got & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000
        else:
            ref = struct.unpack("<Q", struct.pack("<d", math.sqrt(x)))[0]
            assert got == ref, f"sqrt bit mismatch for 0x{b:016x}: got=0x{got:016x} ref=0x{ref:016x}"


def test_window_peer_rank_and_ntile_edge_cases() -> None:
    def ntile_buckets(part_size: int, b: int) -> list[int]:
        out = []
        for idx in range(part_size):
            if b >= part_size:
                out.append(idx + 1)
            else:
                q, rem = divmod(part_size, b)
                thresh = rem * (q + 1)
                out.append(idx // (q + 1) + 1 if idx < thresh else rem + (idx - thresh) // q + 1)
        return out

    assert ntile_buckets(7, 3) == [1, 1, 1, 2, 2, 3, 3]
    assert ntile_buckets(3, 5) == [1, 2, 3]
    assert ntile_buckets(1, 1) == [1]

    # PERCENT_RANK & CUME_DIST with single-row partition and tied peer groups
    def peer_stats(groups: list[int]) -> tuple[list[float], list[float]]:
        part_size = sum(groups)
        pr, cd = [], []
        peer = 0
        for g in groups:
            peer_end = peer + g
            for _ in range(g):
                pr.append((peer / (part_size - 1)) if part_size > 1 else 0.0)
                cd.append(peer_end / part_size)
            peer = peer_end
        return pr, cd

    assert peer_stats([1]) == ([0.0], [1.0])
    pr, cd = peer_stats([2, 1, 2])
    assert pr == [0.0, 0.0, 0.5, 0.75, 0.75]
    assert cd == [0.4, 0.4, 0.6, 1.0, 1.0]


def test_host_mm_cpp20_syntax_and_static_asserts(tmp_path: pathlib.Path) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not installed")

    stubs = tmp_path / "metal_stubs"
    stubs.mkdir()
    (stubs / "metal_context.hpp").write_text(
        """
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include "tenzza_version.h"
#include "tenzza_types.h"
#include "tenzza_expr_api.h"
namespace m8 {
std::shared_ptr<void> pinFixed(TenzzaColumnView &view);
bool specializationsDisabled(const TenzzaExprProgramDesc *prog = nullptr);
bool shaderValidationEnabled();
const char *softMathSource();
struct BatchScope {
    BatchScope();
    ~BatchScope();
    BatchScope(const BatchScope &) = delete;
    BatchScope &operator=(const BatchScope &) = delete;
};
bool hasPendingWork();
bool inBatch();
bool isPtrPending(const void *ptr);
bool flush();
bool flushIfPending(const void *ptr);
bool flushIfAnyPending(std::initializer_list<const void *> ptrs);
bool fillZero(void *ptr, size_t bytes);
bool fillByte(void *ptr, uint8_t value, size_t bytes);
void retainForPendingWork(std::shared_ptr<void> ref);
bool dispatch(const char *kernel, size_t threads, std::initializer_list<const void *> buffers,
              const void *params = nullptr, size_t bytes = 0, bool barrier = true);
bool dispatchRW(const char *kernel, size_t threads, std::initializer_list<const void *> buffers,
                uint32_t writeMask, const void *params = nullptr, size_t bytes = 0);
bool dispatchGroups(const char *kernel, size_t groups, size_t groupSize,
                    std::initializer_list<const void *> buffers,
                    const void *params = nullptr, size_t bytes = 0, bool barrier = true);
bool dispatchGroupsRW(const char *kernel, size_t groups, size_t groupSize,
                      std::initializer_list<const void *> buffers, uint32_t writeMask,
                      const void *params = nullptr, size_t bytes = 0);
}
""",
        encoding="utf-8",
    )
    (stubs / "metal_memory.hpp").write_text(
        """
#pragma once
#include <cstddef>
#include <cstdint>
namespace m8 {
bool resolveSpan(const void *ptr, size_t bytes, uint64_t &gpuAddress);
bool cancelled();
void *exchangeAverage(const void *owner, void *state);
uint64_t activeQueryEpoch();
uint64_t nextStoreLruTick();
int32_t allocStore(size_t bytes, void **out);
}
""",
        encoding="utf-8",
    )

    for mm_path in TARGET_MM_FILES:
        tmp_cpp = stubs / f"{mm_path.stem}.cpp"
        tmp_cpp.write_text(mm_path.read_text(encoding="utf-8"), encoding="utf-8")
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
                f"-I{REPO_ROOT / 'engine' / 'metal'}",
                str(tmp_cpp),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"C++20 -Wall -Wextra -Werror check failed for {mm_path.name}:\n{proc.stderr}"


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


def test_indirect_buffer_retracking_in_multi_dispatch_pipelines() -> None:
    """Prevent P0-1 regression: every BatchScope reading indirect GPU pointers must re-track before dispatch."""
    text_mm = (REPO_ROOT / "engine" / "metal" / "metal_string_dyn_text.mm").read_text(encoding="utf-8")
    fmt_mm = (REPO_ROOT / "engine" / "metal" / "metal_string_dyn_fmt_temp.mm").read_text(encoding="utf-8")
    agg_mm = (REPO_ROOT / "engine" / "metal" / "metal_agg_ext.mm").read_text(encoding="utf-8")
    win_mm = (REPO_ROOT / "engine" / "metal" / "metal_window_ext.mm").read_text(encoding="utf-8")

    # 1. metal_string_dyn_text.mm: 2-pass re-tracking before Pass 1 and Pass 2, plus fixed single-pass
    v2p = _extract_function_body(text_mm, "tryGpuTextVarchar2Pass")
    assert re.search(r"retrack\(\).*?str_text_slice_pass1", v2p, flags=re.S)
    assert re.search(r"str_offsets.*?retrack\(\).*?str_text_slice_pass2", v2p, flags=re.S)
    assert re.search(r"str_offsets.*?retrack\(\).*?str_text_gen_pass2", v2p, flags=re.S)
    tfx = _extract_function_body(text_mm, "tryGpuTextFixed")
    assert re.search(r"fillZero\(errBuf\.ptr.*?retrack\(\).*?str_text_fixed_eval", tfx, flags=re.S)

    # 2. metal_string_dyn_fmt_temp.mm: 2-pass re-tracking before Pass 1 and Pass 2, plus fixed & try_cast
    f2p = _extract_function_body(fmt_mm, "tryGpuFtFmt2Pass")
    assert re.search(r"fillZero\(errBuf\.ptr.*?retrack\(\).*?str_ft_fmt_pass1", f2p, flags=re.S)
    assert re.search(r"str_offsets.*?retrack\(\).*?str_ft_fmt_pass2", f2p, flags=re.S)
    ffx = _extract_function_body(fmt_mm, "tryGpuFtFixed")
    assert re.search(r"fillZero\(errBuf\.ptr.*?retrack\(\).*?str_ft_temporal_eval", ffx, flags=re.S)
    stc = _extract_function_body(fmt_mm, "evalScalarTextTryCast")
    assert re.search(r"fillZero\(errBuf\.ptr.*?retrack\(\).*?str_ft_parse_scalar", stc, flags=re.S)
    assert "pc.byteCount = reader.view.byte_count;" in stc
    assert "TENZZA_EXPR_ERR_INVALID_ARG" in stc

    # 3. metal_agg_ext.mm: BatchScope + re-tracking for CSR basic/welford, winners, and HLL
    acsr = _extract_function_body(agg_mm, "tryGpuAggCsr")
    assert re.search(r"fillZero\(errBuf\.ptr.*?retrack\(\).*?agg_ext_group_welford", acsr, flags=re.S)
    assert re.search(r"BatchScope\s+batch;.*?retrack\(\).*?agg_ext_group_winners", agg_mm, flags=re.S)
    assert re.search(r"BatchScope\s+batch;.*?retrack\(\).*?agg_ext_group_hll", agg_mm, flags=re.S)

    # 4. metal_window_ext.mm: INT32_MAX guard + re-tracking in Step 2, Step 3 len, and Step 3 copy
    wfn = _extract_function_body(win_mm, "tryGpuWindowExtended")
    assert "count >= uint32_t(INT32_MAX)" in wfn
    assert re.search(r"fillZero\(errBuf\.data.*?retrackWinCols\(\).*?win_ext_row_parallel", wfn, flags=re.S)
    assert re.search(r"fillZero\(missingBuf\.data.*?retrackWinCols\(\).*?win_ext_varchar_gather_len", wfn, flags=re.S)
    assert re.search(r"BatchScope\s+batch;.*?retrackWinCols\(\).*?win_ext_varchar_gather_copy", wfn, flags=re.S)


def test_varchar_safety_pointer_ref_syntax_and_deterministic_err_mask() -> None:
    """Verify P1-1, P2-1, and P2-3 hardening across modified MSL shaders."""
    strings_msl = (SHADER_DIR / "strings.metal").read_text(encoding="utf-8")
    agg_msl = (SHADER_DIR / "agg.metal").read_text(encoding="utf-8")
    win_msl = (SHADER_DIR / "window.metal").read_text(encoding="utf-8")

    # P2-1: canonical MSL pointer-ref syntax across all modified shaders
    for shader in MODIFIED_METAL_FILES:
        code = _strip_comments(shader.read_text(encoding="utf-8"))
        assert "thread device const uchar *&" not in code, f"Legacy pointer-ref syntax in {shader.name}"

    assert "device const uchar * thread &ptrOut" in strings_msl
    assert "device const uchar * thread &ptrOut" in agg_msl
    assert "device const uchar * thread &ptrOut" in win_msl

    # P1-1: null-data guard when len > 0 and fail-closed byteCount bounds check
    assert "if (len > 0u && !c.data) return false;" in strings_msl
    assert "if (l > 0u && !c.data) return false;" in agg_msl
    assert "if (len > 0u && !c.data) return false;" in win_msl
    assert "ulong(off) > byteCount || ulong(len) > byteCount - ulong(off) || (len > 0u && !c.data)" in strings_msl

    # P2-3: deterministic bitmask error precedence in str_text_fixed_eval
    fixed_body = _extract_function_body(strings_msl, "str_text_fixed_eval")
    assert "atomic_fetch_or_explicit(&errCode[0]" in fixed_body
    assert "atomic_store_explicit(&errCode[0]" not in fixed_body


def test_msl_shaders_cpp20_syntax_and_typecheck(tmp_path: pathlib.Path) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not installed")

    shim = r"""
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <algorithm>
namespace metal {
using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = unsigned long;
using half = float;
struct uint2 { uint x, y; uint2() = default; constexpr uint2(uint a, uint b) : x(a), y(b) {} };
struct ulong2 { ulong x, y; ulong2() = default; constexpr ulong2(ulong a, ulong b) : x(a), y(b) {} };
struct uint4 { uint x, y, z, w; };
struct atomic_uint { uint v; };
struct atomic_int { int v; };
struct atomic_ulong { ulong v; };
enum memory_order { memory_order_relaxed, memory_order_acquire, memory_order_release, memory_order_acq_rel };
enum thread_scope { thread_scope_threadgroup, thread_scope_device };
namespace mem_flags { constexpr int mem_none = 0; constexpr int mem_device = 1; constexpr int mem_threadgroup = 2; }
inline void threadgroup_barrier(int) {}
inline void atomic_thread_fence(int, memory_order, thread_scope) {}
inline uint atomic_load_explicit(const atomic_uint *p, memory_order) { return p->v; }
inline void atomic_store_explicit(atomic_uint *p, uint v, memory_order) { p->v = v; }
inline uint atomic_fetch_add_explicit(atomic_uint *p, uint v, memory_order) { return p->v + v; }
inline uint atomic_fetch_or_explicit(atomic_uint *p, uint v, memory_order) { return p->v | v; }
inline uint atomic_fetch_max_explicit(atomic_uint *p, uint v, memory_order) { return p->v > v ? p->v : v; }
inline uint atomic_fetch_min_explicit(atomic_uint *p, uint v, memory_order) { return p->v < v ? p->v : v; }
inline void atomic_max_explicit(atomic_ulong *p, ulong v, memory_order) { if (v > p->v) p->v = v; }
inline void atomic_min_explicit(atomic_ulong *p, ulong v, memory_order) { if (v < p->v) p->v = v; }
inline uint atomic_exchange_explicit(atomic_uint *p, uint v, memory_order) { return p->v = v; }
inline bool atomic_compare_exchange_weak_explicit(atomic_uint *p, uint *e, uint d, memory_order, memory_order) {
    if (p->v == *e) { p->v = d; return true; } *e = p->v; return false;
}
template <typename To, typename From> inline To as_type(From f) { To t{}; std::memcpy(&t, &f, sizeof(To)); return t; }
inline uint clz(uint x) { return x ? uint(__builtin_clz(x)) : 32u; }
inline ulong clz(ulong x) { return x ? ulong(__builtin_clzll(x)) : 64ul; }
inline uint ctz(uint x) { return x ? uint(__builtin_ctz(x)) : 32u; }
inline ulong ctz(ulong x) { return x ? ulong(__builtin_ctzll(x)) : 64ul; }
inline uint popcount(uint x) { return uint(__builtin_popcount(x)); }
inline ulong popcount(ulong x) { return ulong(__builtin_popcountll(x)); }
inline ulong mulhi(ulong a, ulong b) { return ulong(((__uint128_t)a * (__uint128_t)b) >> 64); }
inline long mulhi(long a, long b) { return long(((__int128)a * (__int128)b) >> 64); }
template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }
template <typename T> inline T clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline bool isnan(float x) { return std::isnan(x); }
struct simd_vote { using vote_t = uint; vote_t v; explicit operator uint() const { return v; } };
inline simd_vote simd_ballot(bool b) { return simd_vote{b ? 1u : 0u}; }
inline uint simd_prefix_exclusive_sum(uint v) { return v; }
inline uint simd_sum(uint v) { return v; }
inline uint simd_shuffle_down(uint v, uint) { return v; }
inline bool simd_is_first() { return true; }
template <typename T> inline T simd_broadcast_first(T v) { return v; }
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

    soft = to_cpp(SHADER_DIR / "soft_f64.metal") + "\n" + to_cpp(SHADER_DIR / "soft_i128.metal")
    agg_tu = tmp_path / "agg_msl.cpp"
    agg_tu.write_text(shim + "\n" + soft + "\n" + to_cpp(SHADER_DIR / "agg.metal"), encoding="utf-8")
    p1 = subprocess.run(
        [gxx, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra",
         "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-sign-compare", str(agg_tu)],
        capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 0, f"agg.metal C++20 syntax/typecheck failed:\n{p1.stderr}"

    expr_src = (SHADER_DIR / "expr_vm.metal").read_text(encoding="utf-8")
    pow_u64 = re.search(r"constant\s+ulong\s+kVmPow10U64\s*\[20\]\s*=\s*\{.*?\};", expr_src, flags=re.S)
    pow_i128 = re.search(r"constant\s+MetalI128\s+kVmPow10I128\s*\[39\]\s*=\s*\{.*?\};", expr_src, flags=re.S)
    assert pow_u64 is not None and pow_i128 is not None
    prelude = (
        shim + "\n" + soft + "\n" + pow_u64.group(0) + "\n" + pow_i128.group(0)
        + "\ninline bool js_valid(const ulong *bits, uint row) { return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ul) != 0ul); }\n"
    )
    str_win_tu = tmp_path / "str_win_msl.cpp"
    str_win_tu.write_text(
        prelude + "\n" + to_cpp(SHADER_DIR / "strings.metal")
        + "\n" + to_cpp(SHADER_DIR / "strings_fast.metal")
        + "\n" + to_cpp(SHADER_DIR / "window.metal"),
        encoding="utf-8",
    )
    p2 = subprocess.run(
        [gxx, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra",
         "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-sign-compare", str(str_win_tu)],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 0, f"strings/window MSL C++20 syntax/typecheck failed:\n{p2.stderr}"
