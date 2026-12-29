# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification of `.tzdb` vNext Sub-Page Format (AC-2 / UJ-3):
- Round-trip bit-exact parity across all 14 inner codecs under NONE, LZ4_RAW, RANS_32,
  LZ4_RANS, and ZSTD (with NULLs, empty strings, Unicode, non-122880 tail RGs)
- Binary `.tzdb` footer & Sub-Page directory inspection positively asserting ALL 6
  TzdbSubPageLayoutKind values (0..5), `num_subpages == 16` under both NONE and compressed
  outer codecs, and `VARCHAR_RAW_SPLIT` non-overlapping `offsets[]` endpoint reconstruction
- `COPY ... (FORMAT TENZZA, SUBPAGE_INDEX true|false)` and `TENZZA_TZDB_EMIT_SUBPAGE_INDEX=0|1`
- `tenzza_tzdb_info()` column 8 `has_subpage_index` (BOOLEAN)
- `tenzza_append_tzdb` + `tenzza_delete_tzdb` + `PinDeltaView` legacy flag preservation +
  `tenzza_compact_tzdb` upgrade + `SKIP_INDEX true` coexistence + `tenzza_tzdb_substream_stats`
- `superblock.flags == 0`, `has_agg_stats == False` by default, and `.tzdb` vNext file size
  overhead <= +2% vs `SUBPAGE_INDEX false` across outer codecs.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402

DUCKDB_BUILD_THREADS = 4

# Wire constants matching engine/include/tenzza_tzdb_format.h & tenzza_storage_api.h
TZDB_MAGIC_BYTES = b"TZDB0001"
TZDB_FOOTER_MAGIC = 0x54465A54
TZDB_OUTER_FRAME_MAGIC = 0x424D5A54

TZDB_FOOTER_FLAG_RG_AGG_STATS = 1
TZDB_FOOTER_FLAG_COL_INDEXED = 2
TZDB_FOOTER_FLAG_DELTA_MODE = 4
TZDB_FOOTER_FLAG_SKIP_INDEX = 8
TZDB_FOOTER_FLAG_SUBPAGE_INDEX = 16

TZDB_CODEC_NONE = 0
TZDB_CODEC_SNAPPY = 1
TZDB_CODEC_LZ4_RAW = 2
TZDB_CODEC_ZSTD = 3
TZDB_CODEC_GZIP = 4
TZDB_CODEC_RANS_32 = 5
TZDB_CODEC_LZ4_RANS = 6

TZDB_SP_LAYOUT_WHOLE_RG = 0
TZDB_SP_LAYOUT_CONTIGUOUS_INNER = 1
TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS = 2
TZDB_SP_LAYOUT_PLANAR_INNER = 3
TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR = 4
TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT = 5

_ENGINE_LIB_CACHE = None
_ZSTD_LIB_CACHE = None


def _get_zstd_lib():
    global _ZSTD_LIB_CACHE
    if _ZSTD_LIB_CACHE is not None:
        return _ZSTD_LIB_CACHE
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
            _ZSTD_LIB_CACHE = lib
            return lib
        except OSError:
            continue
    return None


def _get_engine_lib():
    global _ENGINE_LIB_CACHE
    if _ENGINE_LIB_CACHE is not None:
        return _ENGINE_LIB_CACHE
    lib_path = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if not lib_path or not os.path.exists(lib_path):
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
    _ENGINE_LIB_CACHE = lib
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


def _decompress_tzmb_block(codec: int, payload: bytes, uncomp_len: int) -> bytes:
    if codec == TZDB_CODEC_NONE:
        assert len(payload) == uncomp_len
        return payload
    if codec == TZDB_CODEC_ZSTD:
        zlib = _get_zstd_lib()
        if zlib is not None:
            dst = ctypes.create_string_buffer(uncomp_len)
            rc = zlib.ZSTD_decompress(dst, uncomp_len, payload, len(payload))
            assert rc == uncomp_len, f"ZSTD_decompress failed: rc={rc} expected={uncomp_len}"
            return dst.raw
        try:
            import zstandard  # type: ignore

            return zstandard.ZstdDecompressor().decompress(payload, max_output_size=uncomp_len)
        except ImportError:
            pass
    lib = _get_engine_lib()
    if lib is not None:
        dst = ctypes.create_string_buffer(uncomp_len)
        actual = ctypes.c_uint32(0)
        rc = lib.tenzza_cpu_block_decompress(
            codec, payload, len(payload), dst, uncomp_len, ctypes.byref(actual)
        )
        assert rc == 0 and actual.value == uncomp_len, (
            f"tenzza_cpu_block_decompress failed: codec={codec} rc={rc} actual={actual.value}/{uncomp_len}"
        )
        return dst.raw
    if codec == TZDB_CODEC_LZ4_RAW:
        import lz4.block  # type: ignore

        return lz4.block.decompress(payload, uncompressed_size=uncomp_len)
    raise RuntimeError(f"Unsupported Python outer block decompressor for codec {codec}")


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
        out.extend(_decompress_tzmb_block(bcodec, raw, ubytes))
    assert len(out) == expected_len
    return bytes(out)


def _parse_tzdb_binary_metadata(tzdb_path: Path) -> dict:
    """Directly parses `.tzdb` superblock, column-indexed footer tail #7, chunk descriptors,
    and per-column TzdbRgSubPageEntry arrays."""
    data = tzdb_path.read_bytes()
    assert data[0:8] == TZDB_MAGIC_BYTES, f"bad magic {data[0:8]!r}"
    (
        _sb_ver,
        sb_flags,
        num_cols,
        num_stripes,
        total_rows,
        footer_off,
        footer_cbytes,
        footer_ubytes,
        footer_codec,
        _num_chunks,
    ) = struct.unpack_from("<IIIIQQQQII", data, 8)
    assert footer_off + footer_cbytes <= len(data)

    f_raw = data[footer_off : footer_off + footer_cbytes]
    f = _decompress_tzmb_blob(footer_codec, f_raw, footer_ubytes)

    # TzdbFooterHeader (32 bytes exact)
    (
        f_magic,
        _f_ver,
        f_num_cols,
        f_num_stripes,
        _f_total_chunks,
        f_flags,
        _f_total_rows,
    ) = struct.unpack_from("<IIIIIIQ", f, 0)
    assert f_magic == TZDB_FOOTER_MAGIC
    assert f_num_cols == num_cols
    assert f_num_stripes == num_stripes

    pos = 32
    # 1. TzdbColSchema[num_cols] (136 bytes each: char name[128] + 8B metadata)
    col_names: list[str] = []
    for _ in range(num_cols):
        raw_name = f[pos : pos + 128].split(b"\x00", 1)[0].decode("utf-8")
        col_names.append(raw_name)
        pos += 136
    # 2. TzdbStripeDesc[num_stripes] (40 bytes each)
    total_rgs = 0
    for _ in range(num_stripes):
        _rstart, _soff, _sbytes, _rcnt, _fchk, rg_cnt, _res = struct.unpack_from(
            "<QQQIIII", f, pos
        )
        total_rgs += rg_cnt
        pos += 40

    is_col_indexed = bool(f_flags & TZDB_FOOTER_FLAG_COL_INDEXED)
    has_agg = bool(f_flags & TZDB_FOOTER_FLAG_RG_AGG_STATS)
    has_skip = bool(f_flags & TZDB_FOOTER_FLAG_SKIP_INDEX)
    has_subpage = bool(f_flags & TZDB_FOOTER_FLAG_SUBPAGE_INDEX)
    assert is_col_indexed

    # 3. TzdbColFooterEntry[num_cols] (48 bytes each)
    col_footer_entries = []
    for _ in range(num_cols):
        entry = struct.unpack_from("<QIIQQIIIBBBB", f, pos)
        col_footer_entries.append(
            {
                "chunks_off": entry[0],
                "chunks_cbytes": entry[1],
                "chunks_ubytes": entry[2],
                "col_comp_bytes": entry[3],
                "agg_off": entry[4],
                "agg_cbytes": entry[5],
                "agg_ubytes": entry[6],
                "num_rgs": entry[7],
                "chunks_outer_codec": entry[8],
                "agg_outer_codec": entry[9],
                "has_ref": entry[10],
            }
        )
        pos += 48
    # 4. uint32_t rg_row_counts[total_rgs] (4 bytes each)
    rg_row_counts = list(struct.unpack_from(f"<{total_rgs}I", f, pos))
    pos += total_rgs * 4
    # 5. Optional TzdbColSkipIndexEntry[num_cols] (40 bytes each)
    if has_skip:
        pos += num_cols * 40
    # 6. Optional TzdbSubPageColDirEntry[num_cols] (32 bytes each)
    subpage_dirs = []
    subpage_entries: dict[str, list[dict]] = {}
    if has_subpage:
        for c in range(num_cols):
            sp_off, sp_cbytes, sp_ubytes, sp_nrgs, sp_codec, sp_flags = struct.unpack_from(
                "<QIIIBB", f, pos
            )
            reserved = f[pos + 22 : pos + 32]
            assert reserved == b"\x00" * 10, f"non-zero reserved bytes in dir col {c}"
            pos += 32
            subpage_dirs.append(
                {
                    "offset": sp_off,
                    "cbytes": sp_cbytes,
                    "ubytes": sp_ubytes,
                    "num_rgs": sp_nrgs,
                    "outer_codec": sp_codec,
                    "flags": sp_flags,
                }
            )
            blob = data[sp_off : sp_off + sp_cbytes]
            raw = _decompress_tzmb_blob(sp_codec, blob, sp_ubytes)
            assert len(raw) == sp_nrgs * 96
            entries = []
            for rg in range(sp_nrgs):
                base = rg * 96
                sp_offs = list(struct.unpack_from("<17I", raw, base))
                hdr_b, val_off, val_b, rps, nsp, lkind, flags, aux_u32, res = struct.unpack_from(
                    "<IIIHBBIII", raw, base + 68
                )
                assert res == 0
                entries.append(
                    {
                        "sp_offsets": sp_offs,
                        "header_bytes": hdr_b,
                        "valid_offset": val_off,
                        "valid_bytes": val_b,
                        "rows_per_sp": rps,
                        "num_subpages": nsp,
                        "layout_kind": lkind,
                        "flags": flags,
                        "aux_u32": aux_u32,
                    }
                )
            subpage_entries[col_names[c]] = entries
    assert pos == len(f), f"footer trailing bytes mismatch: pos={pos}, len={len(f)}"

    # Parse TzdbChunkDesc[num_rgs] (136 bytes each) for every column.
    chunks_by_col: dict[str, list[dict]] = {}
    for c in range(num_cols):
        cfe = col_footer_entries[c]
        cblob = data[cfe["chunks_off"] : cfe["chunks_off"] + cfe["chunks_cbytes"]]
        craw = _decompress_tzmb_blob(cfe["chunks_outer_codec"], cblob, cfe["chunks_ubytes"])
        assert len(craw) == cfe["num_rgs"] * 136
        cdescs = []
        for rg in range(cfe["num_rgs"]):
            base = rg * 136
            (
                rstart,
                foff,
                rcnt,
                cbytes,
                ubytes,
                _sidx,
                _cidx,
                _rgidx,
                _ex0,
                _ex1,
                inner_c,
                outer_c,
                val_m,
            ) = struct.unpack_from("<QQIIIIIIIIBBB", craw, base)
            cdescs.append(
                {
                    "file_offset": foff,
                    "compressed_bytes": cbytes,
                    "uncompressed_bytes": ubytes,
                    "row_start": rstart,
                    "row_count": rcnt,
                    "inner_codec": inner_c,
                    "outer_codec": outer_c,
                    "validity_mode": val_m,
                }
            )
        chunks_by_col[col_names[c]] = cdescs

    return {
        "sb_flags": sb_flags,
        "footer_flags": f_flags,
        "has_agg_stats": has_agg,
        "has_skip_index": has_skip,
        "has_subpage_index": has_subpage,
        "total_rows": total_rows,
        "total_rgs": total_rgs,
        "rg_row_counts": rg_row_counts,
        "col_names": col_names,
        "subpage_dirs": subpage_dirs,
        "subpage_entries": subpage_entries,
        "chunks_by_col": chunks_by_col,
        "raw_bytes": data,
    }


def _build_all_codecs_source_db(db_path: Path, n_rows: int = 260_000) -> None:
    """Creates a multi-RG table (2 full 122,880-row RGs + 14,240-row tail RG) engineered to
    exercise ALL 14 inner codecs and ALL 6 TzdbSubPageLayoutKind values (0..5)."""
    con = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE sp_all (
                c_const INTEGER NOT NULL,
                c_rle INTEGER NOT NULL,
                c_mono BIGINT NOT NULL,
                c_ref_mono BIGINT NOT NULL,
                c_for60 BIGINT,
                c_raw64 UBIGINT,
                c_bs_planar INTEGER NOT NULL,
                c_dict_bs BIGINT NOT NULL,
                c_vconst VARCHAR NOT NULL,
                c_vdict1 VARCHAR NOT NULL,
                c_vdict2 VARCHAR NOT NULL,
                c_vdict2_ref VARCHAR NOT NULL,
                c_vraw VARCHAR
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO sp_all
            SELECT
                42::INTEGER AS c_const,
                CAST(i // 4000 AS INTEGER) AS c_rle,
                CAST(1000000 + i * 3 AS BIGINT) AS c_mono,
                CAST(1000000 + i * 3 + (i % 7) AS BIGINT) AS c_ref_mono,
                CASE WHEN i % 17 = 0 THEN NULL
                     ELSE CAST(((hash(i) & 1152921504606846975::UBIGINT)) AS BIGINT) END AS c_for60,
                CASE WHEN i % 13 = 0 THEN NULL
                     ELSE CAST((((i % 2)::UBIGINT) << 63)
                               | (CASE WHEN (i % 7680) < 3072
                                       THEN ((i % 16)::UBIGINT * 257::UBIGINT)
                                       ELSE (hash(i) & 4294967295::UBIGINT) END) AS UBIGINT)
                     END AS c_raw64,
                CAST((((i % 16) << 16)
                      | (CASE WHEN (i % 7680) < 3072
                              THEN (i % 32)
                              ELSE CAST(hash(i) & 32767::UBIGINT AS INTEGER) END)) AS INTEGER) AS c_bs_planar,
                CAST((((i // 4) + (i % 13)) % 600) * 1000000007::BIGINT AS BIGINT) AS c_dict_bs,
                'constant-vnext-label' AS c_vconst,
                'cat-' || CAST(((i // 4) + (i % 11)) % 80 AS VARCHAR) AS c_vdict1,
                'https://svc-' || md5(CAST(((i // 4) + (i % 13)) % 1800 AS VARCHAR))
                    || '-' || md5(CAST((((i // 4) + (i % 13)) % 1800) * 31 + 7 AS VARCHAR))
                    || '-' || md5(CAST((((i // 4) + (i % 13)) % 1800) * 97 + 13 AS VARCHAR))
                    || '-' || md5(CAST((((i // 4) + (i % 13)) % 1800) * 193 + 29 AS VARCHAR))
                    AS c_vdict2,
                CASE WHEN i % 20 = 0 THEN ''
                     ELSE 'https://svc-' || md5(CAST(((i // 4) + (i % 13)) % 1800 AS VARCHAR))
                          || '-' || md5(CAST((((i // 4) + (i % 13)) % 1800) * 31 + 7 AS VARCHAR))
                          || '-' || md5(CAST((((i // 4) + (i % 13)) % 1800) * 97 + 13 AS VARCHAR))
                          || '-' || md5(CAST((((i // 4) + (i % 13)) % 1800) * 193 + 29 AS VARCHAR))
                     END AS c_vdict2_ref,
                CASE
                    WHEN i % 11 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN ''
                    ELSE 'utf8-测试-' || CAST(i AS VARCHAR) || '-blk-'
                         || CAST(i % 250 AS VARCHAR) || '-tail-payload'
                END AS c_vraw
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _create_shell_db(shell_db: Path, ref_db: Path, table_name: str = "sp_all") -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)
    sh = duckdb.connect(str(shell_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        sh.execute(f"CREATE TABLE {table_name} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


AGG_ORACLE_SQL = """
    SELECT
        COUNT(*),
        SUM(c_const), SUM(c_rle), SUM(c_mono), SUM(c_ref_mono),
        COUNT(c_for60), SUM(c_for60::HUGEINT), MIN(c_for60), MAX(c_for60),
        COUNT(c_raw64), SUM(c_raw64::HUGEINT), MIN(c_raw64), MAX(c_raw64),
        SUM(c_bs_planar), SUM(c_dict_bs::HUGEINT),
        COUNT(DISTINCT c_vconst), COUNT(DISTINCT c_vdict1),
        COUNT(DISTINCT c_vdict2), COUNT(DISTINCT c_vdict2_ref),
        COUNT(c_vraw), SUM(STRLEN(c_vraw)),
        SUM(CASE WHEN c_vraw = '' THEN 1 ELSE 0 END)
    FROM {src}
"""

SAMPLE_ORACLE_SQL = """
    SELECT * FROM {src}
    WHERE c_mono IN (
        1000000, 1000000 + 7679 * 3, 1000000 + 7680 * 3,
        1000000 + 122879 * 3, 1000000 + 122880 * 3,
        1000000 + 245760 * 3, 1000000 + 259999 * 3
    )
    ORDER BY c_mono
"""


def _compute_reference_oracle(ref_db: Path) -> tuple[tuple, list[tuple]]:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp_agg = ref.execute(AGG_ORACLE_SQL.format(src="sp_all")).fetchone()
        exp_rows = ref.execute(SAMPLE_ORACLE_SQL.format(src="sp_all")).fetchall()
        return exp_agg, exp_rows
    finally:
        ref.close()


def _verify_bit_exact_roundtrip(
    exp_agg: tuple, exp_rows: list[tuple], tzdb_path: Path, con
) -> None:
    """Compares full column-by-column aggregates and row-sampled values bit-exactly."""
    got_agg = con.execute(AGG_ORACLE_SQL.format(src=f"tenzza_scan_tzdb('{tzdb_path}')")).fetchone()
    assert got_agg == exp_agg, f"Aggregate mismatch:\n got={got_agg}\n exp={exp_agg}"

    got_rows = con.execute(
        SAMPLE_ORACLE_SQL.format(src=f"tenzza_scan_tzdb('{tzdb_path}')")
    ).fetchall()
    assert got_rows == exp_rows, "Boundary row mismatch across sub-page / RG edges"


def test_tzdb_subpage_all_codecs_all_layouts_and_size_overhead(tmp_path: Path) -> None:
    """Comprehensive verification of all 14 inner codecs, all 6 TzdbSubPageLayoutKind values
    (0..5), num_subpages == 16, VARCHAR_RAW_SPLIT non-overlapping offset reconstruction,
    superblock.flags == 0, has_agg_stats == False, and <= +2% size overhead across outer codecs."""
    device = _detect_gpu_device()
    run_device = device if device else "cpu"
    run_mode = "auto"

    ref_db = tmp_path / "sp_all_ref.db"
    _build_all_codecs_source_db(ref_db, n_rows=260_000)
    exp_agg, exp_rows = _compute_reference_oracle(ref_db)

    seen_inner_codecs: set[str] = set()
    layout_counts: dict[int, int] = {k: 0 for k in range(6)}
    seen_16sp_none = False
    seen_16sp_compressed = False
    size_report: list[str] = []

    codecs_to_test = ["none", "lz4", "zstd"]
    if device:
        codecs_to_test.extend(["rans", "lz4_rans"])

    con = tenzza.connect(str(ref_db), mode=run_mode, device=run_device)
    try:
        for codec in codecs_to_test:
            vnext_path = tmp_path / f"sp_vnext_{codec}.tzdb"
            legacy_path = tmp_path / f"sp_legacy_{codec}.tzdb"

            con.execute(
                f"COPY (SELECT * FROM sp_all) TO '{vnext_path}' "
                f"(FORMAT TENZZA, CODEC '{codec}', SUBPAGE_INDEX true)"
            )
            con.execute(
                f"COPY (SELECT * FROM sp_all) TO '{legacy_path}' "
                f"(FORMAT TENZZA, CODEC '{codec}', SUBPAGE_INDEX false)"
            )

            # 1. Verify bit-exact round-trip parity on BOTH vNext and legacy files.
            _verify_bit_exact_roundtrip(exp_agg, exp_rows, vnext_path, con)
            _verify_bit_exact_roundtrip(exp_agg, exp_rows, legacy_path, con)

            # 2. Verify tenzza_tzdb_info() exposes 8 columns with col 8 == has_subpage_index.
            cur_v = con.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(vnext_path)])
            cols_v = [d[0] for d in cur_v.description]
            rows_v = cur_v.fetchall()
            assert len(cols_v) == 8 and cols_v[7] == "has_subpage_index", (
                f"Expected col 8 has_subpage_index, got {cols_v}"
            )
            assert all(r[7] is True for r in rows_v), f"[{codec}] expected has_subpage_index=True"

            rows_l = con.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(legacy_path)]).fetchall()
            assert all(r[7] is False for r in rows_l), f"[{codec}] expected has_subpage_index=False"

            for r in rows_v:
                for tok in str(r[5]).split(","):
                    t = tok.strip().split("(")[0].strip()
                    if t:
                        seen_inner_codecs.add(t)

            # 3. Verify total file size overhead <= +2% vs SUBPAGE_INDEX false!
            sz_v = vnext_path.stat().st_size
            sz_l = legacy_path.stat().st_size
            delta_pct = (sz_v - sz_l) * 100.0 / sz_l
            size_report.append(
                f"{codec}: legacy={sz_l}B vnext={sz_v}B delta={delta_pct:+.3f}%"
            )
            assert sz_v * 100 <= sz_l * 102, (
                f"[{codec}] vNext size overhead exceeded +2%: legacy={sz_l}, vnext={sz_v} "
                f"({delta_pct:+.3f}%)"
            )

            # 4. Binary-inspect superblock, footer, and Sub-Page entries!
            meta_v = _parse_tzdb_binary_metadata(vnext_path)
            meta_l = _parse_tzdb_binary_metadata(legacy_path)
            assert meta_v["sb_flags"] == 0, f"[{codec}] superblock.flags must be 0"
            assert meta_v["has_agg_stats"] is False, f"[{codec}] has_agg_stats must default False"
            assert meta_v["has_subpage_index"] is True
            assert meta_l["has_subpage_index"] is False
            assert sorted(meta_v["rg_row_counts"]) == [14240, 122880, 122880]

            for cname, entries in meta_v["subpage_entries"].items():
                chunks = meta_v["chunks_by_col"][cname]
                assert len(entries) == 3
                for rg_idx, (sp, ch) in enumerate(zip(entries, chunks)):
                    layout_counts[sp["layout_kind"]] = layout_counts.get(sp["layout_kind"], 0) + 1
                    if sp["num_subpages"] == 16:
                        if ch["outer_codec"] == TZDB_CODEC_NONE:
                            seen_16sp_none = True
                        else:
                            seen_16sp_compressed = True

                    # Verify VARCHAR_RAW_SPLIT non-overlapping offsets[] and reconstructed end offset!
                    if (
                        sp["layout_kind"] == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT
                        and ch["outer_codec"] in (TZDB_CODEC_LZ4_RAW, TZDB_CODEC_ZSTD)
                    ):
                        chunk_bytes = meta_v["raw_bytes"][
                            ch["file_offset"] : ch["file_offset"] + ch["compressed_bytes"]
                        ]
                        magic, nblks, _bsz, _ub = struct.unpack_from("<IIII", chunk_bytes, 0)
                        assert magic == TZDB_OUTER_FRAME_MAGIC
                        fblk = sp["aux_u32"]
                        nsp = sp["num_subpages"]
                        rps = sp["rows_per_sp"]
                        rcnt = ch["row_count"]
                        tot_off_entries = 0
                        prev_end = 0
                        hdr_end = 16 + nblks * 16
                        for s in range(nsp):
                            r0 = s * rps
                            r1 = min(rcnt, r0 + rps)
                            sp_rows = r1 - r0
                            exp_ent = (sp_rows + 1) if (s + 1 == nsp) else sp_rows
                            poff_o, cb_o, ub_o, bc_o = struct.unpack_from(
                                "<IIIB", chunk_bytes, 16 + (fblk + s) * 16
                            )
                            _poff_b, _cb_b, ub_b, _bc_b = struct.unpack_from(
                                "<IIIB", chunk_bytes, 16 + (fblk + nsp + s) * 16
                            )
                            assert ub_o == exp_ent * 4, (
                                f"[{codec}] non-overlapping offset block length mismatch on s={s}"
                            )
                            tot_off_entries += exp_ent
                            # Decompress offset block and check offsets[r0] == prev_end and
                            # reconstructed offsets[r1] == offsets[r0] + bd_bytes.uncompressed_bytes
                            ob = _decompress_tzmb_block(
                                bc_o, chunk_bytes[hdr_end + poff_o : hdr_end + poff_o + cb_o], ub_o
                            )
                            o_first = struct.unpack_from("<I", ob, 0)[0]
                            assert o_first == prev_end, (
                                f"[{codec}] sub-page {s} base offset {o_first} != prev_end {prev_end}"
                            )
                            prev_end = o_first + ub_b
                            if s + 1 == nsp:
                                o_last = struct.unpack_from("<I", ob, sp_rows * 4)[0]
                                assert o_last == prev_end
                        assert tot_off_entries == rcnt + 1

            # 5. Verify tenzza_tzdb_substream_stats still skips dict_payload (< 0.65 * compressed)!
            if codec in ("none", "lz4", "zstd"):
                cur_st = con.execute(
                    "SELECT * FROM tenzza_tzdb_substream_stats(?, 'c_vdict2')", [str(vnext_path)]
                )
                st_map = dict(zip([d[0] for d in cur_st.description], cur_st.fetchone()))
                assert st_map["used_len_only"] is True
                assert st_map["used_dict_only"] is True
                assert st_map["len_bytes_read"] < st_map["compressed_bytes"] * 0.65, (
                    f"[{codec}] VARCHAR_DICT_SUBSTREAM substream skip regressed: {st_map}"
                )
    finally:
        con.close()

    seen_layouts = {k for k, v in layout_counts.items() if v > 0}
    print("\n[S2 SIZE REPORT] " + " | ".join(size_report))
    print(f"[S2 LAYOUT COUNTS] {layout_counts}")
    print(f"[S2 INNER CODECS SEEN] {sorted(seen_inner_codecs)}")

    # Anti-false-positive assertions: ALL 6 layout kinds (0..5) and 16-subpage chunks MUST appear!
    assert seen_layouts == {0, 1, 2, 3, 4, 5}, f"Expected all 6 layouts 0..5, got {layout_counts}"
    assert seen_16sp_none, "Expected num_subpages == 16 under outer_codec == NONE"
    assert seen_16sp_compressed, "Expected num_subpages == 16 under compressed outer codec"

    # Verify all 10 fast-CPU inner codecs + all 4 GPU-encoder inner codecs (all 14 total on GPU).
    expected_cpu_inner = {
        "CONSTANT",
        "RLE",
        "FOR_BP",
        "BYTE_SPLIT",
        "DICT_BYTE_SPLIT",
        "FIXED_REF_DELTA",
        "VARCHAR_CONSTANT",
        "VARCHAR_RAW",
        "VARCHAR_DICT_SUBSTREAM",
        "VARCHAR_REF_MASK",
    }
    missing_cpu = expected_cpu_inner - seen_inner_codecs
    assert not missing_cpu, f"Missing expected inner codecs: {missing_cpu} (seen={seen_inner_codecs})"
    if device:
        # Under RANS_32 / LZ4_RANS GPU encoder, also verify GPU-specific inner codecs appeared.
        gpu_inner = {"DELTA_FOR_BP", "DICT_BP", "RAW_FIXED", "VARCHAR_SORTED_FC_DICT"}
        missing_gpu = gpu_inner - seen_inner_codecs
        assert not missing_gpu, f"Missing GPU inner codecs: {missing_gpu} (seen={seen_inner_codecs})"


def test_tzdb_subpage_env_toggle_append_delta_and_skip_index_coexistence(tmp_path: Path) -> None:
    """Tests:
    - TENZZA_TZDB_EMIT_SUBPAGE_INDEX=0 vs 1 vs unset default (True) in fresh subprocesses
    - SKIP_INDEX true + SUBPAGE_INDEX true footer tail coexistence
    - tenzza_append_tzdb + tenzza_delete_tzdb + PinDeltaView preserving legacy flag
    - tenzza_compact_tzdb upgrading legacy file to vNext when default emit is enabled."""
    ref_db = tmp_path / "env_ref.db"
    con_init = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con_init.execute(
            """
            CREATE TABLE items (
                id BIGINT NOT NULL,
                tag VARCHAR NOT NULL,
                payload VARCHAR NOT NULL
            )
            """
        )
        con_init.execute(
            """
            INSERT INTO items
            SELECT
                i::BIGINT AS id,
                'tag-' || CAST(i % 200 AS VARCHAR) AS tag,
                'payload-utf8-测试-' || CAST(i AS VARCHAR) AS payload
            FROM range(25000) t(i)
            """
        )
        con_init.execute("CHECKPOINT")
    finally:
        con_init.close()

    # 1. Verify env toggle (unset -> True, 0 -> False, 1 -> True) via fresh subprocesses.
    probe_code = """
import json, sys, tenzza
db_path, out_tzdb = sys.argv[1], sys.argv[2]
con = tenzza.connect(db_path, mode="auto", device="cpu")
try:
    con.execute(f"COPY (SELECT * FROM items) TO '{out_tzdb}' (FORMAT TENZZA, CODEC 'lz4')")
    rows = con.execute("SELECT * FROM tenzza_tzdb_info(?)", [out_tzdb]).fetchall()
    print(json.dumps([bool(r[7]) for r in rows]))
finally:
    con.close()
"""
    import json

    for label, env_val, expected_flag in [
        ("unset", None, True),
        ("zero", "0", False),
        ("one", "1", True),
    ]:
        out_tz = tmp_path / f"env_{label}.tzdb"
        env = os.environ.copy()
        if env_val is None:
            env.pop("TENZZA_TZDB_EMIT_SUBPAGE_INDEX", None)
        else:
            env["TENZZA_TZDB_EMIT_SUBPAGE_INDEX"] = env_val
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, str(ref_db), str(out_tz)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        flags = json.loads(proc.stdout.strip().splitlines()[-1])
        assert flags == [expected_flag, expected_flag, expected_flag], (
            f"env={env_val}: expected {expected_flag}, got {flags}"
        )

    # 2. Verify SKIP_INDEX true + SUBPAGE_INDEX true coexistence, plus append/delete/compact.
    con = tenzza.connect(str(ref_db), mode="auto", device="cpu")
    try:
        coex_tz = tmp_path / "coex_skip_sp.tzdb"
        con.execute(
            f"COPY (SELECT * FROM items) TO '{coex_tz}' "
            f"(FORMAT TENZZA, CODEC 'lz4', SKIP_INDEX true, SUBPAGE_INDEX true)"
        )
        meta_coex = _parse_tzdb_binary_metadata(coex_tz)
        assert meta_coex["has_skip_index"] is True
        assert meta_coex["has_subpage_index"] is True
        assert meta_coex["has_agg_stats"] is False
        assert meta_coex["sb_flags"] == 0
        assert con.execute(
            f"SELECT COUNT(*) FROM tenzza_scan_tzdb('{coex_tz}') WHERE id = 12345"
        ).fetchone() == (1,)

        # Legacy file: append + delete must preserve has_subpage_index == False across PinDeltaView!
        leg_tz = tmp_path / "legacy_delta.tzdb"
        con.execute(
            f"COPY (SELECT * FROM items WHERE id < 20000) TO '{leg_tz}' "
            f"(FORMAT TENZZA, CODEC 'lz4', SUBPAGE_INDEX false)"
        )
        info0 = con.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(leg_tz)]).fetchall()
        assert all(r[7] is False for r in info0)

        con.execute(
            "SELECT * FROM tenzza_append_tzdb(?, 'SELECT * FROM items WHERE id >= 20000', 'lz4')",
            [str(leg_tz)],
        ).fetchall()
        info1 = con.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(leg_tz)]).fetchall()
        assert all(r[7] is False for r in info1), "tenzza_append_tzdb must preserve legacy False"
        assert con.execute(f"SELECT COUNT(*) FROM tenzza_scan_tzdb('{leg_tz}')").fetchone() == (25000,)

        con.execute("SELECT * FROM tenzza_delete_tzdb(?, 'id < 1000')", [str(leg_tz)]).fetchall()
        info2 = con.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(leg_tz)]).fetchall()
        assert all(r[7] is False for r in info2), "PinDeltaView after delete must preserve legacy False"
        assert con.execute(f"SELECT COUNT(*) FROM tenzza_scan_tzdb('{leg_tz}')").fetchone() == (24000,)

        # Explicit compact upgrades legacy file to vNext when TzdbDefaultEmitSubPageIndex() is True.
        con.execute("SELECT * FROM tenzza_compact_tzdb(?)", [str(leg_tz)]).fetchall()
        info3 = con.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(leg_tz)]).fetchall()
        assert all(r[7] is True for r in info3), "tenzza_compact_tzdb should upgrade to vNext True"
        assert con.execute(f"SELECT COUNT(*) FROM tenzza_scan_tzdb('{leg_tz}')").fetchone() == (24000,)

        # vNext file: append + delete preserves has_subpage_index == True!
        vn_tz = tmp_path / "vnext_delta.tzdb"
        con.execute(
            f"COPY (SELECT * FROM items WHERE id < 20000) TO '{vn_tz}' "
            f"(FORMAT TENZZA, CODEC 'lz4', SUBPAGE_INDEX true)"
        )
        con.execute(
            "SELECT * FROM tenzza_append_tzdb(?, 'SELECT * FROM items WHERE id >= 20000', 'lz4')",
            [str(vn_tz)],
        ).fetchall()
        con.execute("SELECT * FROM tenzza_delete_tzdb(?, 'id < 500')", [str(vn_tz)]).fetchall()
        info_vn = con.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(vn_tz)]).fetchall()
        assert all(r[7] is True for r in info_vn), "vNext delta view must preserve True"
        assert con.execute(f"SELECT COUNT(*) FROM tenzza_scan_tzdb('{vn_tz}')").fetchone() == (24500,)
    finally:
        con.close()
