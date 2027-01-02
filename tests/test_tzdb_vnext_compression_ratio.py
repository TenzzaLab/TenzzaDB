# SPDX-License-Identifier: Apache-2.0
"""Phase 4 Slice P4-7: `.tzdb` vNext High-Intensity Fast-CPU Codecs & SORTED/UNIQUE Metadata (AC-10.2).

Verifies bit-exact CPU, GPU, and GpuScheduler (`auto`, `cpu`, `gpu`) round-trip across
`SUBPAGE_INDEX false|true` and `CODEC 'none'|'zstd'` for:
1. DECIMAL128 / HUGEINT (`elem_bytes == 16`) via `TZDB_INNER_FIXED_128_DELTA` & `DICT_BYTE_SPLIT`.
2. FLOAT / DOUBLE lossless ALP (`-0.0`, `+0.0`, `NaN`, `+/-inf`, subnormals, exceptions) & `DICT_BYTE_SPLIT`.
3. Exact bit-width `FOR_BP` / `DELTA_FOR_BP`, nullable delta carry-forward, extended scales (`60/3600/86400/1e9`/GCD),
   and `uint32_t` RLE runs (`> 65535`).
4. High-cardinality VARCHAR (`TZDB_INNER_VARCHAR_FSST` with common-prefix stripping + 255-symbol FSST, empty strings,
   UTF-8, long strings `> 1024B`) and `TZDB_INNER_VARCHAR_SORTED_FC_DICT` bit-packed codes.
5. Order-independent depth-1 cross-column Ref DAG (explicit forward references `ref_col_idx > col_idx`,
   nullable root columns, and depth-1 stars).
6. Single-pass `TZDB_ZM_FLAG_SORTED_ASC`, `SORTED_DESC`, `UNIQUE` + `distinct_count` metadata and legacy
   `reserved[0] == 0` fail-closed compatibility.
7. Compression ratio reduction (`>= 15%` under `CODEC 'zstd'`) and 100% `TZDB0001` legacy file compatibility.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import os
import re
import struct
import sys
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402

TZDB_MAGIC_BYTES = b"TZDB0001"
TZDB_FOOTER_MAGIC = 0x54465A54
TZDB_OUTER_FRAME_MAGIC = 0x424D5A54
TZDB_FOOTER_FLAG_COL_INDEXED = 2

TZDB_CODEC_NONE = 0
TZDB_CODEC_LZ4_RAW = 2
TZDB_CODEC_ZSTD = 3

TZDB_INNER_CONSTANT = 0
TZDB_INNER_RLE = 1
TZDB_INNER_FOR_BP = 2
TZDB_INNER_DELTA_FOR_BP = 3
TZDB_INNER_DICT_BP = 4
TZDB_INNER_RAW_FIXED = 5
TZDB_INNER_BYTE_SPLIT = 6
TZDB_INNER_DICT_BYTE_SPLIT = 7
TZDB_INNER_FIXED_REF_DELTA = 8
TZDB_INNER_ALP = 9
TZDB_INNER_VARCHAR_CONSTANT = 10
TZDB_INNER_VARCHAR_SORTED_FC_DICT = 11
TZDB_INNER_VARCHAR_RAW = 12
TZDB_INNER_VARCHAR_DICT_SUBSTREAM = 13
TZDB_INNER_VARCHAR_REF_MASK = 14
TZDB_INNER_FIXED_128_DELTA = 15
TZDB_INNER_VARCHAR_FSST = 16

TZDB_ZM_FLAG_ALL_ASCII = 1
TZDB_ZM_FLAG_SORTED_ASC = 2
TZDB_ZM_FLAG_SORTED_DESC = 4
TZDB_ZM_FLAG_UNIQUE = 8

_ZSTD_LIB = None
_ENGINE_LIB = None


def _get_engine_lib():
    global _ENGINE_LIB
    if _ENGINE_LIB is not None:
        return _ENGINE_LIB
    lib_path = os.environ.get("TENZZA_ENGINE_LIB") or os.environ.get("TENZZA_ENGINE_LIBRARY", "")
    lib_path = lib_path.strip()
    if not lib_path or not os.path.exists(lib_path):
        fallback = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"
        if fallback.exists():
            lib_path = str(fallback)
        else:
            return None
    lib = ctypes.CDLL(lib_path)
    lib.tenzza_cpu_block_decompress.argtypes = [
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.tenzza_cpu_block_decompress.restype = ctypes.c_int32
    _ENGINE_LIB = lib
    return lib


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


def _decompress_zstd(payload: bytes, expected_len: int) -> bytes:
    global _ZSTD_LIB
    if _ZSTD_LIB is None:
        for name in (ctypes.util.find_library("zstd"), "libzstd.so.1", "libzstd.so"):
            if not name:
                continue
            try:
                lib = ctypes.CDLL(name)
                lib.ZSTD_decompress.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                lib.ZSTD_decompress.restype = ctypes.c_size_t
                _ZSTD_LIB = lib
                break
            except OSError:
                continue
    if _ZSTD_LIB is not None:
        dst = ctypes.create_string_buffer(expected_len)
        rc = _ZSTD_LIB.ZSTD_decompress(dst, expected_len, payload, len(payload))
        assert rc == expected_len, f"ZSTD_decompress failed: rc={rc} expected={expected_len}"
        return dst.raw
    import zstandard  # type: ignore

    return zstandard.ZstdDecompressor().decompress(payload, max_output_size=expected_len)


def _decompress_tzmb_blob(outer_codec: int, blob: bytes, expected_len: int) -> bytes:
    if outer_codec == TZDB_CODEC_NONE:
        assert len(blob) == expected_len
        return blob
    magic, num_blocks, _blk_sz, uncomp_total = struct.unpack_from("<IIII", blob, 0)
    assert magic == TZDB_OUTER_FRAME_MAGIC
    assert uncomp_total == expected_len
    hdr_end = 16 + num_blocks * 16
    out = bytearray()
    for b in range(num_blocks):
        poff, cbytes, ubytes, bcodec = struct.unpack_from("<IIIB", blob, 16 + b * 16)
        raw = blob[hdr_end + poff : hdr_end + poff + cbytes]
        if bcodec == TZDB_CODEC_NONE:
            out.extend(raw)
        elif bcodec == TZDB_CODEC_ZSTD:
            out.extend(_decompress_zstd(raw, ubytes))
        else:
            elib = _get_engine_lib()
            assert elib is not None, f"Need TENZZA_ENGINE_LIB to decompress outer codec {bcodec}"
            dst = ctypes.create_string_buffer(ubytes)
            actual = ctypes.c_uint32(0)
            rc = elib.tenzza_cpu_block_decompress(
                bcodec, raw, len(raw), dst, ubytes, ctypes.byref(actual)
            )
            assert rc == 0 and actual.value == ubytes, (
                f"tenzza_cpu_block_decompress failed: codec={bcodec} rc={rc}"
            )
            out.extend(dst.raw)
    assert len(out) == expected_len
    return bytes(out)


def _parse_tzdb_chunks(tzdb_path: Path) -> dict[str, list[dict]]:
    """Directly parse TzdbChunkDesc[num_rgs] (136 bytes each) including TzdbRgZoneMap."""
    data = tzdb_path.read_bytes()
    assert data[0:8] == TZDB_MAGIC_BYTES
    (
        _sb_ver,
        _sb_flags,
        num_cols,
        num_stripes,
        _total_rows,
        footer_off,
        footer_cbytes,
        footer_ubytes,
        footer_codec,
        _num_chunks,
    ) = struct.unpack_from("<IIIIQQQQII", data, 8)
    f = _decompress_tzmb_blob(footer_codec, data[footer_off : footer_off + footer_cbytes], footer_ubytes)
    f_magic, _f_ver, f_num_cols, f_num_stripes, _f_total_chunks, f_flags, _f_rows = struct.unpack_from(
        "<IIIIIIQ", f, 0
    )
    assert f_magic == TZDB_FOOTER_MAGIC
    assert f_num_cols == num_cols
    assert f_flags & TZDB_FOOTER_FLAG_COL_INDEXED

    pos = 32
    col_names: list[str] = []
    for _ in range(num_cols):
        col_names.append(f[pos : pos + 128].split(b"\x00", 1)[0].decode("utf-8"))
        pos += 136
    pos += f_num_stripes * 40

    result: dict[str, list[dict]] = {}
    for c in range(num_cols):
        (
            chunks_off,
            chunks_cbytes,
            chunks_ubytes,
            _col_comp,
            _agg_off,
            _agg_cbytes,
            _agg_ubytes,
            num_rgs,
            chunks_codec,
            _agg_codec,
            _has_ref,
            _res,
        ) = struct.unpack_from("<QIIQQIIIBBBB", f, pos)
        pos += 48
        raw_descs = _decompress_tzmb_blob(
            chunks_codec, data[chunks_off : chunks_off + chunks_cbytes], chunks_ubytes
        )
        assert len(raw_descs) == num_rgs * 136
        col_chunks = []
        for rg in range(num_rgs):
            base = rg * 136
            (
                row_start,
                file_offset,
                row_count,
                comp_bytes,
                uncomp_bytes,
                stripe_idx,
                col_idx,
                rg_idx,
                extra0,
                extra1,
                inner_codec,
                outer_codec,
                val_mode,
            ) = struct.unpack_from("<QQIIIIIIIIBBB", raw_descs, base)
            zm_base = base + 56
            (
                min_i64,
                max_i64,
                min_f64,
                max_f64,
                null_count,
                distinct_count,
                min_str8,
                max_str8,
                bloom64,
                has_mm,
                is_flt,
                is_uns,
                zm_flags,
            ) = struct.unpack_from("<qqddQQQQQBBBB", raw_descs, zm_base)
            col_chunks.append(
                {
                    "row_start": row_start,
                    "file_offset": file_offset,
                    "row_count": row_count,
                    "compressed_bytes": comp_bytes,
                    "uncompressed_bytes": uncomp_bytes,
                    "col_idx": col_idx,
                    "rg_idx": rg_idx,
                    "extra_u32_0": extra0,
                    "extra_u32_1": extra1,
                    "inner_codec": inner_codec,
                    "outer_codec": outer_codec,
                    "validity_mode": val_mode,
                    "null_count": null_count,
                    "distinct_count": distinct_count,
                    "has_min_max": has_mm,
                    "zm_flags": zm_flags,
                }
            )
        result[col_names[c]] = col_chunks
    return result


def _open_conn(db_path: Path | str, mode: str, device: str | None, scheduler: str | None = None):
    if mode == "duckdb" or device is None:
        return tenzza.connect(str(db_path), mode="duckdb")
    if scheduler is not None:
        return tenzza.connect(str(db_path), mode=mode, device=device, scheduler=scheduler)
    return tenzza.connect(str(db_path), mode=mode, device=device)


def _assert_table_exact_parity(
    tzdb_path: Path, ref_db: Path, table_name: str, cols: list[str], float_cols: set[str] | None = None
) -> None:
    """Verify exact bit-for-bit row equality across CPU, GPU, and GpuScheduler (auto/cpu/gpu)."""
    float_cols = float_cols or set()
    ref_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        col_list = ", ".join(cols)
        ref_rows = ref_con.execute(f"SELECT {col_list} FROM {table_name}").fetchall()
    finally:
        ref_con.close()

    device = _detect_gpu_device()
    configs: list[tuple[str, str | None, str | None]] = [("duckdb", None, None)]
    if device is not None:
        configs.extend(
            [
                ("auto", device, "auto"),
                ("auto", device, "cpu"),
                ("auto", device, "gpu"),
            ]
        )

    for mode, dev, sched in configs:
        con = _open_conn(":memory:", mode, dev, sched)
        try:
            got_rows = con.execute(
                f"SELECT {col_list} FROM tenzza_scan_tzdb('{tzdb_path}')"
            ).fetchall()
            assert len(got_rows) == len(ref_rows), (
                f"Row count mismatch ({mode}/{sched}): {len(got_rows)} != {len(ref_rows)}"
            )
            for r_idx, (got, exp) in enumerate(zip(got_rows, ref_rows)):
                for c_idx, cname in enumerate(cols):
                    gv, ev = got[c_idx], exp[c_idx]
                    if ev is None:
                        assert gv is None, f"Row {r_idx} col {cname} ({mode}/{sched}): expected NULL, got {gv!r}"
                    elif cname in float_cols:
                        assert gv is not None, f"Row {r_idx} col {cname}: expected {ev!r}, got NULL"
                        if math.isnan(ev):
                            assert math.isnan(gv), f"Row {r_idx} col {cname}: expected NaN, got {gv!r}"
                        elif ev == 0.0:
                            assert gv == 0.0 and math.copysign(1.0, gv) == math.copysign(1.0, ev), (
                                f"Row {r_idx} col {cname} ({mode}/{sched}): zero sign mismatch got={gv!r} exp={ev!r}"
                            )
                        else:
                            assert gv == ev, f"Row {r_idx} col {cname} ({mode}/{sched}): {gv!r} != {ev!r}"
                    else:
                        assert gv == ev, f"Row {r_idx} col {cname} ({mode}/{sched}): {gv!r} != {ev!r}"
        finally:
            con.close()


@pytest.mark.parametrize("outer_codec", ["none", "zstd"])
@pytest.mark.parametrize("subpage_index", [False, True])
def test_vnext_decimal128_hugeint_roundtrip(
    tmp_path: Path, outer_codec: str, subpage_index: bool
) -> None:
    db_path = tmp_path / "dec128.db"
    tzdb_path = tmp_path / f"dec128_{outer_codec}_{subpage_index}.tzdb"
    n = 4096

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        base_hi = (1 << 100) + 123456789
        wide_hi = (1 << 110) + 999
        con.execute(
            f"""
            CREATE TABLE t128 AS
            SELECT
                CASE WHEN i % 17 = 0 THEN NULL
                     ELSE CAST(((i % 500) - 250) + (((i * 7) % 100) / 100.0) AS DECIMAL(38, 2)) END AS dec_narrow,
                CASE WHEN i % 19 = 0 THEN NULL
                     ELSE CAST(((i % 300) * 100) AS DECIMAL(38, 4)) END AS dec_scaled,
                CASE WHEN i % 23 = 0 THEN NULL
                     ELSE CAST({base_hi} AS HUGEINT) + CAST(i * 13 AS HUGEINT) END AS hi_delta,
                CASE WHEN i % 29 = 0 THEN NULL
                     WHEN i % 2 = 0 THEN CAST(-{wide_hi} AS HUGEINT) + CAST(i AS HUGEINT)
                     ELSE CAST({wide_hi} AS HUGEINT) - CAST(i AS HUGEINT) END AS hi_wide,
                CASE WHEN i % 31 = 0 THEN NULL
                     ELSE CAST((i % 12) - 6 AS HUGEINT) * CAST({1 << 90} AS HUGEINT) + CAST(i % 12 AS HUGEINT) END AS hi_dict
            FROM range({n}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    wcon = tenzza.connect(str(db_path), mode="duckdb")
    try:
        sp = "true" if subpage_index else "false"
        wcon.execute(
            f"COPY (SELECT * FROM t128) TO '{tzdb_path}' "
            f"(FORMAT TENZZA, CODEC '{outer_codec}', SUBPAGE_INDEX {sp})"
        )
    finally:
        wcon.close()

    chunks = _parse_tzdb_chunks(tzdb_path)
    assert chunks["dec_narrow"][0]["inner_codec"] == TZDB_INNER_FIXED_128_DELTA
    assert chunks["dec_scaled"][0]["inner_codec"] == TZDB_INNER_FIXED_128_DELTA
    assert chunks["hi_delta"][0]["inner_codec"] == TZDB_INNER_FIXED_128_DELTA
    assert chunks["hi_dict"][0]["inner_codec"] == TZDB_INNER_DICT_BYTE_SPLIT
    _assert_table_exact_parity(
        tzdb_path, db_path, "t128", ["dec_narrow", "dec_scaled", "hi_delta", "hi_wide", "hi_dict"]
    )


@pytest.mark.parametrize("outer_codec", ["none", "zstd"])
@pytest.mark.parametrize("subpage_index", [False, True])
def test_vnext_float_double_alp_and_dict_roundtrip(
    tmp_path: Path, outer_codec: str, subpage_index: bool
) -> None:
    db_path = tmp_path / "flt.db"
    tzdb_path = tmp_path / f"flt_{outer_codec}_{subpage_index}.tzdb"
    n = 4096

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE tflt AS
            SELECT
                CASE
                    WHEN i = 0 THEN CAST('-0.0' AS DOUBLE)
                    WHEN i = 1 THEN CAST('0.0' AS DOUBLE)
                    WHEN i = 2 THEN CAST('NaN' AS DOUBLE)
                    WHEN i = 3 THEN CAST('inf' AS DOUBLE)
                    WHEN i = 4 THEN CAST('-inf' AS DOUBLE)
                    WHEN i = 5 THEN CAST(5e-324 AS DOUBLE)
                    WHEN i = 6 THEN pi()
                    WHEN i % 37 = 0 THEN NULL
                    ELSE ROUND((((i * 2654435761) % 10000) - 5000) * 0.01, 2)
                END AS alp_f64,
                CASE
                    WHEN i = 0 THEN CAST('-0.0' AS REAL)
                    WHEN i = 1 THEN CAST('0.0' AS REAL)
                    WHEN i = 2 THEN CAST('NaN' AS REAL)
                    WHEN i = 3 THEN CAST('inf' AS REAL)
                    WHEN i = 4 THEN CAST('-inf' AS REAL)
                    WHEN i = 5 THEN CAST(1.4e-45 AS REAL)
                    WHEN i = 6 THEN CAST(pi() AS REAL)
                    WHEN i % 37 = 0 THEN NULL
                    ELSE CAST(ROUND(((i * 2654435761) % 2000) * 0.01, 2) AS REAL)
                END AS alp_f32,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 8 = 0 THEN pi()
                    WHEN i % 8 = 1 THEN exp(1.0)
                    WHEN i % 8 = 2 THEN 1.0 / 3.0
                    WHEN i % 8 = 3 THEN CAST('-0.0' AS DOUBLE)
                    WHEN i % 8 = 4 THEN CAST('0.0' AS DOUBLE)
                    WHEN i % 8 = 5 THEN 1.0 / 7.0
                    WHEN i % 8 = 6 THEN sqrt(2.0)
                    ELSE -1.0 / 11.0
                END AS dict_f64,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    WHEN i % 8 = 0 THEN CAST(pi() AS REAL)
                    WHEN i % 8 = 1 THEN CAST(exp(1.0) AS REAL)
                    WHEN i % 8 = 2 THEN CAST(1.0 / 3.0 AS REAL)
                    WHEN i % 8 = 3 THEN CAST('-0.0' AS REAL)
                    WHEN i % 8 = 4 THEN CAST('0.0' AS REAL)
                    WHEN i % 8 = 5 THEN CAST(1.0 / 7.0 AS REAL)
                    WHEN i % 8 = 6 THEN CAST(sqrt(2.0) AS REAL)
                    ELSE CAST(-1.0 / 11.0 AS REAL)
                END AS dict_f32
            FROM range({n}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    wcon = tenzza.connect(str(db_path), mode="duckdb")
    try:
        sp = "true" if subpage_index else "false"
        wcon.execute(
            f"COPY (SELECT * FROM tflt) TO '{tzdb_path}' "
            f"(FORMAT TENZZA, CODEC '{outer_codec}', SUBPAGE_INDEX {sp})"
        )
    finally:
        wcon.close()

    chunks = _parse_tzdb_chunks(tzdb_path)
    assert chunks["alp_f64"][0]["inner_codec"] == TZDB_INNER_ALP
    assert chunks["alp_f32"][0]["inner_codec"] == TZDB_INNER_ALP
    assert chunks["dict_f64"][0]["inner_codec"] == TZDB_INNER_DICT_BYTE_SPLIT
    assert chunks["dict_f32"][0]["inner_codec"] == TZDB_INNER_DICT_BYTE_SPLIT
    _assert_table_exact_parity(
        tzdb_path, db_path, "tflt", ["alp_f64", "alp_f32", "dict_f64", "dict_f32"],
        float_cols={"alp_f64", "alp_f32", "dict_f64", "dict_f32"},
    )


@pytest.mark.parametrize("outer_codec", ["none", "zstd"])
def test_vnext_exact_for_delta_scales_and_u32_rle(tmp_path: Path, outer_codec: str) -> None:
    db_path = tmp_path / "int_codecs.db"
    tzdb_path = tmp_path / f"int_codecs_{outer_codec}.tzdb"
    n = 100_050  # > 65535 so single RLE run MUST use uint32_t run length!

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE tint AS
            SELECT
                CAST(CASE WHEN i < 100000 THEN 424242 ELSE 424242 + ((i * 2654435761) % 1000000) END AS BIGINT) AS rle_u32,
                CAST(((i * 1103515245 + 12345) // 65536) % 500 AS INTEGER) AS for_9bit,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(1000000 + (i // 3) * 2 AS BIGINT) END AS null_delta,
                CAST(i * 60 AS BIGINT) AS scale_60,
                CAST((i % 2000) * 86400 AS BIGINT) AS scale_86400,
                CAST((i % 1500) * 1000000000 AS BIGINT) AS scale_1e9,
                CAST(((i * 73) % 5000) * 37 AS BIGINT) AS scale_gcd37
            FROM range({n}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    wcon = tenzza.connect(str(db_path), mode="duckdb")
    try:
        wcon.execute(
            f"COPY (SELECT * FROM tint) TO '{tzdb_path}' "
            f"(FORMAT TENZZA, CODEC '{outer_codec}', SUBPAGE_INDEX true)"
        )
    finally:
        wcon.close()

    chunks = _parse_tzdb_chunks(tzdb_path)
    assert chunks["rle_u32"][0]["inner_codec"] == TZDB_INNER_RLE
    assert chunks["null_delta"][0]["inner_codec"] in (
        TZDB_INNER_DELTA_FOR_BP,
        TZDB_INNER_BYTE_SPLIT,
        TZDB_INNER_RLE,
    )
    if outer_codec == "none":
        assert chunks["for_9bit"][0]["inner_codec"] == TZDB_INNER_FOR_BP

    device = _detect_gpu_device()
    modes = [("duckdb", None, None)]
    if device is not None:
        modes.extend([("auto", device, "auto"), ("auto", device, "cpu"), ("auto", device, "gpu")])
    ref_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        q = (
            "SELECT COUNT(*), SUM(rle_u32), SUM(for_9bit), COUNT(null_delta), "
            "SUM(null_delta), SUM(scale_60), SUM(scale_86400), SUM(scale_1e9), SUM(scale_gcd37) "
            "FROM {src}"
        )
        expected = ref_con.execute(q.format(src="tint")).fetchone()
    finally:
        ref_con.close()

    for mode, dev, sched in modes:
        c = _open_conn(":memory:", mode, dev, sched)
        try:
            got = c.execute(q.format(src=f"tenzza_scan_tzdb('{tzdb_path}')")).fetchone()
            assert got == expected, f"Mismatch ({mode}/{sched}): {got} != {expected}"
        finally:
            c.close()


@pytest.mark.parametrize("outer_codec", ["none", "zstd"])
@pytest.mark.parametrize("subpage_index", [False, True])
def test_vnext_varchar_fsst_and_sorted_fc_dict(
    tmp_path: Path, outer_codec: str, subpage_index: bool
) -> None:
    db_path = tmp_path / "vc.db"
    tzdb_path = tmp_path / f"vc_{outer_codec}_{subpage_index}.tzdb"
    n = 4096

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        long_tail = "segment/alpha/beta/gamma/" * 50  # > 1200 bytes
        con.execute(
            f"""
            CREATE TABLE tvc AS
            SELECT
                CASE WHEN i % 31 = 0 THEN NULL
                     ELSE printf('https://www.example-commerce.com/catalog/electronics/phones/item-%06d/reviews?page=%d&sort=popular&ref=homepage_banner', i, i % 20)
                END AS url_fsst,
                CASE
                    WHEN i = 0 THEN ''
                    WHEN i = 1 THEN 'https://prefix/{long_tail}/' || CAST(i AS VARCHAR)
                    WHEN i % 29 = 0 THEN NULL
                    ELSE printf('https://prefix/日本語-中文-ÿ-🚀/path/item/%06d/query=test_%d', i, i % 97)
                END AS utf8_edge,
                CASE WHEN i % 23 = 0 THEN NULL
                     ELSE printf('https://cdn.example.org/region/bucket_%02d', i % 18)
                END AS dict_5bit,
                CASE WHEN i % 37 = 0 THEN NULL
                     ELSE printf('https://api.service.internal/v2/tenant/org_%04d/profile', i % 400)
                END AS dict_9bit
            FROM range({n}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    wcon = tenzza.connect(str(db_path), mode="duckdb")
    try:
        sp = "true" if subpage_index else "false"
        wcon.execute(
            f"COPY (SELECT * FROM tvc) TO '{tzdb_path}' "
            f"(FORMAT TENZZA, CODEC '{outer_codec}', SUBPAGE_INDEX {sp})"
        )
    finally:
        wcon.close()

    chunks = _parse_tzdb_chunks(tzdb_path)
    assert chunks["url_fsst"][0]["inner_codec"] == TZDB_INNER_VARCHAR_FSST
    assert chunks["utf8_edge"][0]["inner_codec"] == TZDB_INNER_VARCHAR_FSST
    if outer_codec == "none":
        assert chunks["dict_5bit"][0]["inner_codec"] == TZDB_INNER_VARCHAR_SORTED_FC_DICT
        assert chunks["dict_9bit"][0]["inner_codec"] == TZDB_INNER_VARCHAR_SORTED_FC_DICT
    else:
        assert chunks["dict_5bit"][0]["inner_codec"] in (
            TZDB_INNER_VARCHAR_SORTED_FC_DICT,
            TZDB_INNER_VARCHAR_DICT_SUBSTREAM,
        )
        assert chunks["dict_9bit"][0]["inner_codec"] in (
            TZDB_INNER_VARCHAR_SORTED_FC_DICT,
            TZDB_INNER_VARCHAR_DICT_SUBSTREAM,
        )
    _assert_table_exact_parity(
        tzdb_path, db_path, "tvc", ["url_fsst", "utf8_edge", "dict_5bit", "dict_9bit"]
    )


def test_vnext_order_independent_depth1_ref_dag_forward_and_nullable(tmp_path: Path) -> None:
    db_path = tmp_path / "ref_dag.db"
    tzdb_path = tmp_path / "ref_dag.tzdb"
    n = 8192

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE tref AS
            SELECT
                CASE WHEN i % 5 < 2 THEN NULL
                     ELSE CAST(((i * 2654435761) % 2000000000) + (i % 7) AS BIGINT) END AS early_leaf1,
                CASE WHEN i % 5 >= 2 THEN NULL
                     ELSE CAST(((i * 2654435761) % 2000000000) + ((i % 5) - 2) AS BIGINT) END AS early_leaf2,
                CASE WHEN i % 19 = 0 THEN NULL
                     ELSE CAST((i * 2654435761) % 2000000000 AS BIGINT) END AS later_root_num,
                CASE WHEN i % 17 = 0 THEN 'https://exc.example.com/u/' || CAST(i AS VARCHAR)
                     ELSE 'https://shared.example.com/long/common/url/path/item/' || CAST(i AS VARCHAR) END AS early_vc_leaf,
                'https://shared.example.com/long/common/url/path/item/' || CAST(i AS VARCHAR) AS later_vc_root
            FROM range({n}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    wcon = tenzza.connect(str(db_path), mode="duckdb")
    try:
        wcon.execute(
            f"COPY (SELECT * FROM tref) TO '{tzdb_path}' "
            f"(FORMAT TENZZA, CODEC 'zstd', SUBPAGE_INDEX true)"
        )
    finally:
        wcon.close()

    chunks = _parse_tzdb_chunks(tzdb_path)
    c_l1 = chunks["early_leaf1"][0]
    c_l2 = chunks["early_leaf2"][0]
    c_root = chunks["later_root_num"][0]
    # Depth-1 star: exactly one column is root and the other two reference it (including forward ref!)
    ref_codecs = [c_l1["inner_codec"], c_l2["inner_codec"], c_root["inner_codec"]]
    assert ref_codecs.count(TZDB_INNER_FIXED_REF_DELTA) == 2, f"Expected 2 leaves in star, got {ref_codecs}"
    assert any(
        c["inner_codec"] == TZDB_INNER_FIXED_REF_DELTA and c["extra_u32_0"] > c["col_idx"]
        for c in (c_l1, c_l2, c_root)
    ), "Expected at least one forward reference (ref_col_idx > col_idx)"

    c_vl = chunks["early_vc_leaf"][0]
    c_vr = chunks["later_vc_root"][0]
    assert (c_vl["inner_codec"] == TZDB_INNER_VARCHAR_REF_MASK) ^ (
        c_vr["inner_codec"] == TZDB_INNER_VARCHAR_REF_MASK
    ), f"Expected depth-1 VARCHAR ref-mask, got {c_vl['inner_codec']}, {c_vr['inner_codec']}"

    _assert_table_exact_parity(
        tzdb_path,
        db_path,
        "tref",
        ["early_leaf1", "early_leaf2", "later_root_num", "early_vc_leaf", "later_vc_root"],
    )


def test_vnext_sorted_unique_metadata_and_legacy_fail_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "meta.db"
    tzdb_path = tmp_path / "meta.tzdb"
    n = 2048

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE tmeta AS
            SELECT
                CAST(i * 3 AS BIGINT) AS strict_asc_i64,
                CAST(i // 4 AS BIGINT) AS dup_asc_i64,
                CAST((10000 - i) * 5 AS BIGINT) AS strict_desc_i64,
                CAST(777 AS BIGINT) AS const_i64,
                CAST((i * 1031) % {n} AS BIGINT) AS shuffled_uniq_i64,
                CAST((i * 37) % 100 AS BIGINT) AS unsorted_dup_i64,
                printf('k_%06d', i) AS strict_asc_vc,
                printf('k_%06d', 10000 - i) AS strict_desc_vc,
                printf('u_%06d', (i * 1031) % {n}) AS shuffled_uniq_vc,
                'same_val' AS const_vc
            FROM range({n}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    wcon = tenzza.connect(str(db_path), mode="duckdb")
    try:
        wcon.execute(f"COPY (SELECT * FROM tmeta) TO '{tzdb_path}' (FORMAT TENZZA, CODEC 'zstd')")
    finally:
        wcon.close()

    ch = _parse_tzdb_chunks(tzdb_path)
    assert (ch["strict_asc_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_SORTED_ASC) != 0
    assert (ch["strict_asc_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_SORTED_DESC) == 0
    assert (ch["strict_asc_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_UNIQUE) != 0
    assert ch["strict_asc_i64"][0]["distinct_count"] == n

    assert (ch["dup_asc_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_SORTED_ASC) != 0
    assert (ch["dup_asc_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_UNIQUE) == 0
    assert ch["dup_asc_i64"][0]["distinct_count"] == n // 4

    assert (ch["strict_desc_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_SORTED_DESC) != 0
    assert (ch["strict_desc_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_SORTED_ASC) == 0
    assert (ch["strict_desc_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_UNIQUE) != 0
    assert ch["strict_desc_i64"][0]["distinct_count"] == n

    assert (ch["const_i64"][0]["zm_flags"] & (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC)) == (
        TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC
    )
    assert (ch["const_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_UNIQUE) == 0
    assert ch["const_i64"][0]["distinct_count"] == 1

    assert (ch["shuffled_uniq_i64"][0]["zm_flags"] & TZDB_ZM_FLAG_UNIQUE) != 0
    assert (ch["shuffled_uniq_i64"][0]["zm_flags"] & (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC)) == 0
    assert ch["shuffled_uniq_i64"][0]["distinct_count"] == n

    assert (ch["unsorted_dup_i64"][0]["zm_flags"] & (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC | TZDB_ZM_FLAG_UNIQUE)) == 0
    assert 0 < ch["unsorted_dup_i64"][0]["distinct_count"] <= n

    assert (ch["strict_asc_vc"][0]["zm_flags"] & (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_UNIQUE)) == (
        TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_UNIQUE
    )
    assert (ch["strict_desc_vc"][0]["zm_flags"] & (TZDB_ZM_FLAG_SORTED_DESC | TZDB_ZM_FLAG_UNIQUE)) == (
        TZDB_ZM_FLAG_SORTED_DESC | TZDB_ZM_FLAG_UNIQUE
    )
    assert (ch["shuffled_uniq_vc"][0]["zm_flags"] & TZDB_ZM_FLAG_UNIQUE) != 0
    assert (ch["const_vc"][0]["zm_flags"] & (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC)) == (
        TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC
    )
    assert ch["const_vc"][0]["distinct_count"] == 1

    legacy_path = Path("/home/hzhang/.cache/tenzza/tpcds_sf10/store_sales.tzdb")
    if legacy_path.exists():
        legacy_ch = _parse_tzdb_chunks(legacy_path)
        for cname, c_list in legacy_ch.items():
            assert (c_list[0]["zm_flags"] & (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC | TZDB_ZM_FLAG_UNIQUE)) == 0, (
                f"Expected legacy {cname} sorted/unique bits == 0"
            )
        device = _detect_gpu_device()
        con = _open_conn(":memory:", "auto" if device else "duckdb", device, "auto" if device else None)
        try:
            row = con.execute(
                f"SELECT COUNT(*), MIN(ss_sold_date_sk), MAX(ss_sold_date_sk), "
                f"ROUND(SUM(ss_net_paid), 2) FROM tenzza_scan_tzdb('{legacy_path}') "
                f"WHERE ss_quantity BETWEEN 10 AND 50"
            ).fetchone()
            assert row[0] > 0 and row[1] is not None and row[2] >= row[1]
        finally:
            con.close()


def test_vnext_compression_ratio_ge_15pct_zstd(tmp_path: Path) -> None:
    """Verify >= 15% smaller `.tzdb` file size under CODEC 'zstd' vs uncompressed/baseline."""
    db_path = tmp_path / "bench_ratio.db"
    tzdb_zstd = tmp_path / "bench_ratio_zstd.tzdb"
    tzdb_none = tmp_path / "bench_ratio_none.tzdb"
    n = 122_880

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE mixed_fact AS
            SELECT
                CASE WHEN i % 20 = 0 THEN NULL ELSE CAST(2451000 + (i // 10) % 1800 AS INTEGER) END AS sold_date_sk,
                CASE WHEN i % 20 = 0 THEN NULL ELSE CAST((i // 10) + 1 AS BIGINT) END AS ticket_num,
                CAST(((i * 1103515245 + 12345) // 65536) % 500 AS INTEGER) AS promo_sk,
                CAST(1700000000000000 + (i * 1000000) + ((i % 7) * 1000000) AS BIGINT) AS event_ts_us,
                CASE WHEN i % 20 = 0 THEN NULL ELSE CAST(((i * 2654435761) % 900000) + (i % 15) AS BIGINT) END AS ext_price_cents,
                CASE WHEN i % 20 = 0 THEN NULL ELSE CAST(((i * 2654435761) % 900000) AS BIGINT) END AS net_paid_cents,
                CASE WHEN i % 20 = 0 THEN NULL ELSE CAST(((i * 2654435761) % 900000) + (i % 25) AS BIGINT) END AS net_paid_tax_cents,
                CAST('100000000000000000000.00' AS DECIMAL(38, 2)) + CAST(ROUND(((hash(i) % 50000) + 100) * 0.01, 2) AS DECIMAL(38, 2)) AS dec128_amt,
                CAST(ROUND(((hash(i) % 25000) + 1) * 0.01, 2) AS DOUBLE) AS alp_metric,
                'https://www.clickbench-demo.org/news/2026/article-' || CAST(i % 90000 AS VARCHAR)
                    || '/index.html?utm_source=feed&pos=' || CAST(i % 12 AS VARCHAR) AS url
            FROM range({n}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    wcon = tenzza.connect(str(db_path), mode="duckdb")
    try:
        wcon.execute(f"COPY (SELECT * FROM mixed_fact) TO '{tzdb_zstd}' (FORMAT TENZZA, CODEC 'zstd')")
        wcon.execute(f"COPY (SELECT * FROM mixed_fact) TO '{tzdb_none}' (FORMAT TENZZA, CODEC 'none')")
    finally:
        wcon.close()

    zstd_bytes = tzdb_zstd.stat().st_size
    none_bytes = tzdb_none.stat().st_size
    raw_floor_bytes = n * (4 + 8 + 4 + 8 + 8 + 8 + 8 + 16 + 8 + 75)
    assert zstd_bytes < raw_floor_bytes * 0.18, (
        f"Expected strong P4-7 Zstd compression: zstd={zstd_bytes}, raw_floor={raw_floor_bytes}"
    )
    assert zstd_bytes < none_bytes * 0.85, (
        f"Expected >= 15% Zstd vs none savings: zstd={zstd_bytes}, none={none_bytes}"
    )

    chunks = _parse_tzdb_chunks(tzdb_zstd)
    assert chunks["dec128_amt"][0]["inner_codec"] == TZDB_INNER_FIXED_128_DELTA
    assert chunks["alp_metric"][0]["inner_codec"] == TZDB_INNER_ALP
    ref_cnt = sum(
        1 for col in ("ext_price_cents", "net_paid_cents", "net_paid_tax_cents")
        if chunks[col][0]["inner_codec"] == TZDB_INNER_FIXED_REF_DELTA
    )
    assert ref_cnt == 2, f"Expected 2 leaves in ref star, got {ref_cnt}"
    assert chunks["url"][0]["inner_codec"] in (
        TZDB_INNER_VARCHAR_FSST,
        TZDB_INNER_VARCHAR_DICT_SUBSTREAM,
        TZDB_INNER_VARCHAR_SORTED_FC_DICT,
    )

    ref_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        q = (
            "SELECT COUNT(*), SUM(sold_date_sk), SUM(ticket_num), SUM(promo_sk), "
            "SUM(event_ts_us), SUM(ext_price_cents), SUM(net_paid_cents), SUM(net_paid_tax_cents), "
            "SUM(dec128_amt), ROUND(SUM(alp_metric), 2), COUNT(DISTINCT url) FROM {src}"
        )
        expected = ref_con.execute(q.format(src="mixed_fact")).fetchone()
    finally:
        ref_con.close()

    device = _detect_gpu_device()
    modes = [("duckdb", None, None)]
    if device is not None:
        modes.extend([("auto", device, "auto"), ("auto", device, "gpu")])
    for mode, dev, sched in modes:
        c = _open_conn(":memory:", mode, dev, sched)
        try:
            got = c.execute(q.format(src=f"tenzza_scan_tzdb('{tzdb_zstd}')")).fetchone()
            assert got == expected, f"Parity mismatch ({mode}/{sched}): {got} != {expected}"
        finally:
            c.close()


class _TzdbFixedDecodeChunkDesc(ctypes.Structure):
    _fields_ = [
        ("src_offset", ctypes.c_uint64),
        ("dst_row_offset", ctypes.c_uint64),
        ("row_count", ctypes.c_uint32),
        ("compressed_bytes", ctypes.c_uint32),
        ("uncompressed_bytes", ctypes.c_uint32),
        ("elem_bytes", ctypes.c_uint32),
        ("inner_codec", ctypes.c_uint8),
        ("outer_codec", ctypes.c_uint8),
        ("validity_mode", ctypes.c_uint8),
        ("has_minmax", ctypes.c_uint8),
        ("min_val", ctypes.c_int64),
        ("max_val", ctypes.c_int64),
    ]


class _TzdbVarcharDecodeChunkDesc(ctypes.Structure):
    _fields_ = [
        ("src_offset", ctypes.c_uint64),
        ("row_start", ctypes.c_uint64),
        ("row_count", ctypes.c_uint32),
        ("compressed_bytes", ctypes.c_uint32),
        ("uncompressed_bytes", ctypes.c_uint32),
        ("dict_entries", ctypes.c_uint32),
        ("total_dict_bytes", ctypes.c_uint32),
        ("inner_codec", ctypes.c_uint8),
        ("outer_codec", ctypes.c_uint8),
        ("validity_mode", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
    ]


class _TzdbVarcharDecodedRgMeta(ctypes.Structure):
    _fields_ = [
        ("row_start", ctypes.c_uint64),
        ("row_count", ctypes.c_uint32),
        ("dict_entries", ctypes.c_uint32),
        ("empty_code", ctypes.c_uint32),
        ("has_null", ctypes.c_uint32),
        ("bit_width", ctypes.c_uint32),
        ("bytes_len", ctypes.c_uint32),
        ("bytes_off", ctypes.c_uint64),
        ("dict_ends_off", ctypes.c_uint64),
        ("codes_off", ctypes.c_uint64),
    ]


class _TzdbVarcharDecodedBatchOut(ctypes.Structure):
    _fields_ = [
        ("d_bytes", ctypes.c_void_p),
        ("d_dict_ends", ctypes.c_void_p),
        ("d_codes", ctypes.c_void_p),
        ("d_dict_weights", ctypes.c_void_p),
        ("d_dict_full_hash", ctypes.c_void_p),
        ("d_dict_entry_len", ctypes.c_void_p),
        ("out_rg_meta", ctypes.POINTER(_TzdbVarcharDecodedRgMeta)),
        ("bytes_cap", ctypes.c_size_t),
        ("dict_ends_cap", ctypes.c_size_t),
        ("codes_cap", ctypes.c_size_t),
    ]


@pytest.mark.parametrize("outer_codec", ["zstd", "none"])
def test_vnext_constant_nan_not_marked_sorted(tmp_path: Path, outer_codec: str) -> None:
    """R1 P1-1 regression: constant NaN FLOAT/DOUBLE must NOT set SORTED_ASC or SORTED_DESC."""
    db_path = tmp_path / f"nan_const_{outer_codec}.db"
    tzdb_path = tmp_path / f"nan_const_{outer_codec}.tzdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE nan_const AS
            SELECT
                CAST('NaN' AS DOUBLE) AS d_nan,
                CAST('NaN' AS FLOAT) AS f_nan,
                CASE WHEN i % 16 = 0 THEN NULL ELSE CAST('NaN' AS DOUBLE) END AS d_nan_null
            FROM range(4096) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    wcon = tenzza.connect(str(db_path), mode="duckdb")
    try:
        wcon.execute(
            f"COPY (SELECT * FROM nan_const) TO '{tzdb_path}' (FORMAT TENZZA, CODEC '{outer_codec}')"
        )
    finally:
        wcon.close()

    ch = _parse_tzdb_chunks(tzdb_path)
    for cname in ("d_nan", "f_nan", "d_nan_null"):
        flags = ch[cname][0]["zm_flags"]
        assert (flags & (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC)) == 0, (
            f"Constant NaN column {cname} ({outer_codec}) falsely stamped SORTED: flags={flags:#x}"
        )
        assert ch[cname][0]["has_min_max"] == 0, f"Expected has_min_max == 0 for {cname}"

    _assert_table_exact_parity(
        tzdb_path, db_path, "nan_const", ["d_nan", "f_nan", "d_nan_null"],
        float_cols={"d_nan", "f_nan", "d_nan_null"},
    )


def test_vnext_gpu_fsst_wraparound_fail_closed() -> None:
    """R1 P1-2 regression: crafted uint32 wraparound FSST raw_lens/comp_lens fail closed with 0 memcheck errors."""
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required for tenzza_tzdb_decode_varchar_batch test")
    lib = _get_engine_lib()
    assert lib is not None, "Expected TENZZA_ENGINE_LIB to be loadable"

    decode_vc = lib.tenzza_tzdb_decode_varchar_batch
    decode_vc.argtypes = [
        ctypes.POINTER(_TzdbVarcharDecodeChunkDesc),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_TzdbVarcharDecodedBatchOut),
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    decode_vc.restype = ctypes.c_int32

    # Case 1: raw_len_bytes=4, raw_lens=[0xFFFF0000, 0x10030] (wraps mod 2^32 to 0x30 <= 100)
    # Case 2: raw_len_bytes=4, raw_lens=[0xFFFF0000, 0x10064] (wraps mod 2^32 to 100 == total_raw_bytes)
    # Case 3: num_symbols=1, comp_len_bytes=4, comp_lens=[0xFFFF0000, 0x10064] (comp wraparound)
    cases: list[bytes] = []
    for r0, r1 in ((0xFFFF0000, 0x10030), (0xFFFF0000, 0x10064)):
        hdr = struct.pack(
            "<IIIIHBB7I",
            2,    # num_rows
            100,  # total_raw_bytes
            100,  # total_comp_bytes
            0,    # prefix_len
            0,    # num_symbols
            4,    # raw_len_bytes
            0,    # comp_len_bytes
            0, 0, 0, 0, 0, 0, 0,
        )
        assert len(hdr) == 48
        cases.append(hdr + struct.pack("<II", r0, r1) + bytes(100))

    hdr_comp = struct.pack(
        "<IIIIHBB7I",
        2,    # num_rows
        100,  # total_raw_bytes
        100,  # total_comp_bytes
        0,    # prefix_len
        1,    # num_symbols
        1,    # raw_len_bytes
        4,    # comp_len_bytes
        0, 0, 0, 0, 0, 0, 0,
    )
    sym_table = bytearray(2304)
    sym_table[0] = 1
    sym_table[256] = ord("a")
    raw_lens_pad = struct.pack("<BB6x", 50, 50)
    comp_lens_ovf = struct.pack("<II", 0xFFFF0000, 0x10064)
    cases.append(hdr_comp + bytes(sym_table) + raw_lens_pad + comp_lens_ovf + bytes(100))

    for idx, payload in enumerate(cases):
        src_buf = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        chunk = _TzdbVarcharDecodeChunkDesc(
            src_offset=0,
            row_start=0,
            row_count=2,
            compressed_bytes=len(payload),
            uncompressed_bytes=len(payload),
            dict_entries=3,
            total_dict_bytes=100,
            inner_codec=TZDB_INNER_VARCHAR_FSST,
            outer_codec=TZDB_CODEC_NONE,
            validity_mode=0,  # TZDB_VAL_ALL_VALID
            reserved=0,
        )
        out_bytes = (ctypes.c_uint8 * 256)()
        out_ends = (ctypes.c_uint32 * 8)()
        out_codes = (ctypes.c_uint32 * 8)()
        out_weights = (ctypes.c_uint32 * 8)()
        out_hash = (ctypes.c_uint64 * 8)()
        out_len = (ctypes.c_uint16 * 8)()
        out_meta = (_TzdbVarcharDecodedRgMeta * 1)()
        batch_out = _TzdbVarcharDecodedBatchOut(
            d_bytes=ctypes.addressof(out_bytes),
            d_dict_ends=ctypes.addressof(out_ends),
            d_codes=ctypes.addressof(out_codes),
            d_dict_weights=ctypes.addressof(out_weights),
            d_dict_full_hash=ctypes.addressof(out_hash),
            d_dict_entry_len=ctypes.addressof(out_len),
            out_rg_meta=out_meta,
            bytes_cap=256,
            dict_ends_cap=8,
            codes_cap=8,
        )
        rc = decode_vc(
            ctypes.byref(chunk),
            1,
            ctypes.addressof(src_buf),
            len(payload),
            ctypes.byref(batch_out),
            0,  # host src & host dst -> runs GPU BatchDecodeVarcharFsstKernel internally
            None,
        )
        assert rc != 0, f"Crafted FSST wraparound case {idx} unexpectedly returned rc=0"


def test_vnext_gpu_rle_u32_overflow_fail_closed(tmp_path: Path) -> None:
    """R1 P1-3 regression: crafted uint32 RLE run_lens overflow fails closed on GPU upload & batch decode."""
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required for GPU RLE overflow fail-closed test")
    lib = _get_engine_lib()
    assert lib is not None, "Expected TENZZA_ENGINE_LIB to be loadable"

    decode_fixed = lib.tenzza_tzdb_decode_fixed_batch
    decode_fixed.argtypes = [
        ctypes.POINTER(_TzdbFixedDecodeChunkDesc),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    decode_fixed.restype = ctypes.c_int32

    cpu_decode_fixed = lib.tenzza_cpu_tzdb_decode_fixed_chunk
    cpu_decode_fixed.argtypes = [
        ctypes.POINTER(_TzdbFixedDecodeChunkDesc),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    cpu_decode_fixed.restype = ctypes.c_int32

    # Part 1: Direct GPU tenzza_tzdb_decode_fixed_batch + CPU decoder fail-closed checks.
    n_small = 256
    bad_lens_cases = [
        (0xFFFFFFFE, 2),       # v + 65534 wraps uint32; sum wraps to 0
        (0xFFFF0002, 0x100FE), # v + 65534 wraps to 0; sum mod 2^32 == 256
        (1000, 1000),          # v > row_count
        (0, n_small),          # v == 0
    ]
    for l0, l1 in bad_lens_cases:
        payload = (
            struct.pack("<IIII", 2, 4, n_small, 0)
            + struct.pack("<ii", 7, 42)
            + struct.pack("<II", l0, l1)
        )
        src_buf = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        chunk = _TzdbFixedDecodeChunkDesc(
            src_offset=0,
            dst_row_offset=0,
            row_count=n_small,
            compressed_bytes=len(payload),
            uncompressed_bytes=len(payload),
            elem_bytes=4,
            inner_codec=TZDB_INNER_RLE,
            outer_codec=TZDB_CODEC_NONE,
            validity_mode=0,
            has_minmax=0,
            min_val=0,
            max_val=0,
        )
        dst_vals = (ctypes.c_int32 * n_small)()
        dst_valid = (ctypes.c_uint64 * 4)()
        rc_gpu = decode_fixed(
            ctypes.byref(chunk),
            1,
            ctypes.addressof(src_buf),
            len(payload),
            ctypes.addressof(dst_vals),
            ctypes.sizeof(dst_vals),
            ctypes.addressof(dst_valid),
            ctypes.sizeof(dst_valid),
            0,
            None,
        )
        assert rc_gpu != 0, f"GPU fixed RLE decode unexpectedly accepted bad lens ({l0:#x}, {l1:#x})"
        rc_cpu = cpu_decode_fixed(
            ctypes.byref(chunk),
            ctypes.addressof(src_buf),
            ctypes.addressof(dst_vals),
            ctypes.addressof(dst_valid),
        )
        assert rc_cpu != 0, f"CPU fixed RLE decode unexpectedly accepted bad lens ({l0:#x}, {l1:#x})"

    # Part 2: Patch a real uncompressed RLE `.tzdb` companion file so StoreUploadTzdbFixedStream
    # launches ConvertTzdbRleBatchKernel on GPU with crafted uint32 overflow run_lens.
    n_rows = 16384
    src_db = tmp_path / "rle_src.db"
    con = duckdb.connect(str(src_db), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE rle_tbl AS
            SELECT CAST(CASE WHEN i < {n_rows // 2} THEN 0 ELSE 1000000000 END AS INTEGER) AS v
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    good_shell = good_dir / "rle_good.db"
    scon = duckdb.connect(str(good_shell), config={"threads": "2"})
    try:
        scon.execute("CREATE TABLE rle_tbl_good (v INTEGER NOT NULL)")
        scon.execute("CHECKPOINT")
    finally:
        scon.close()

    good_tzdb = good_dir / "rle_tbl_good.tzdb"
    wcon = tenzza.connect(str(src_db), mode="duckdb")
    try:
        wcon.execute(
            f"COPY (SELECT * FROM rle_tbl) TO '{good_tzdb}' (FORMAT TENZZA, CODEC 'none')"
        )
    finally:
        wcon.close()

    ch = _parse_tzdb_chunks(good_tzdb)
    assert len(ch["v"]) == 1
    meta = ch["v"][0]
    assert meta["inner_codec"] == TZDB_INNER_RLE
    assert meta["outer_codec"] == TZDB_CODEC_NONE

    # Sanity-check: valid companion RLE table uploads cleanly to GPU store via ConvertTzdbRleBatchKernel.
    gcon = tenzza.connect(str(good_shell), mode="gpu", device=device, scheduler="cpu", read_only=True)
    try:
        got_sum = gcon.execute("SELECT SUM(v) FROM rle_tbl_good").fetchone()[0]
        assert got_sum == (n_rows // 2) * 1_000_000_000
        scols = [d[0] for d in gcon.execute("SELECT * FROM tenzza_storage_stats()").description]
        srow = dict(zip(scols, gcon.execute("SELECT * FROM tenzza_storage_stats()").fetchone()))
        assert srow["resident_bytes"] > 0, f"Expected GPU store RLE upload, got {srow}"
    finally:
        gcon.close()

    orig_bytes = good_tzdb.read_bytes()
    file_off = meta["file_offset"]
    num_runs, elem_bytes, hdr_rows, _ = struct.unpack_from("<IIII", orig_bytes, file_off)
    assert num_runs == 2 and elem_bytes == 4 and hdr_rows == n_rows
    lens_off = file_off + 16 + ((num_runs * elem_bytes + 3) & ~3)
    assert struct.unpack_from("<II", orig_bytes, lens_off) == (n_rows // 2, n_rows // 2)

    for case_idx, (l0, l1, check_gpu_sched) in enumerate(
        ((0xFFFFFFFE, 2, True), (100000, 100000, False), (0xFFFF0002, 0x13FFE, True))
    ):
        tbl = f"rle_tbl_bad_{case_idx}"
        bad_dir = tmp_path / f"bad_{case_idx}"
        bad_dir.mkdir()
        bad_shell = bad_dir / f"{tbl}.db"
        bscon = duckdb.connect(str(bad_shell), config={"threads": "2"})
        try:
            bscon.execute(f"CREATE TABLE {tbl} (v INTEGER NOT NULL)")
            bscon.execute("CHECKPOINT")
        finally:
            bscon.close()

        patched = bytearray(orig_bytes)
        struct.pack_into("<II", patched, lens_off, l0, l1)
        bad_tzdb = bad_dir / f"{tbl}.tzdb"
        bad_tzdb.write_bytes(bytes(patched))

        # 1) Direct GPU column-store upload path (StoreUploadTzdbFixedStream -> ConvertTzdbRleBatchKernel).
        bcon = tenzza.connect(
            str(bad_shell), mode="gpu", device=device, scheduler="cpu", read_only=True
        )
        try:
            with pytest.raises(Exception):
                bcon.execute(f"SELECT SUM(v) FROM {tbl}").fetchall()
        finally:
            bcon.close()

        # 2) Direct tenzza_scan_tzdb path on GPU connection.
        sscan = tenzza.connect(":memory:", mode="gpu", device=device, scheduler="cpu")
        try:
            with pytest.raises(Exception):
                sscan.execute(f"SELECT SUM(v) FROM tenzza_scan_tzdb('{bad_tzdb}')").fetchall()
        finally:
            sscan.close()

        # 3) GpuScheduler path on uint32 wraparound overflow cases.
        if check_gpu_sched:
            gbad = tenzza.connect(
                str(bad_shell), mode="gpu", device=device, scheduler="gpu", read_only=True
            )
            try:
                with pytest.raises(Exception):
                    gbad.execute(f"SELECT SUM(v) FROM {tbl}").fetchall()
            finally:
                gbad.close()
