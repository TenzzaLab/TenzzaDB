# SPDX-License-Identifier: Apache-2.0
"""End-to-end zero-bounce GPU-resident direct storage scan test suite.

Covers:
  - All 4 Parquet outer codecs (UNCOMPRESSED, SNAPPY, LZ4_RAW, ZSTD)
  - All 5 Parquet inner encodings (PLAIN fixed/bool/FLBA-decimal/VARCHAR,
    DEF_LEVELS_RLE V1/V2 with NULLs, RLE_DICTIONARY VARCHAR staying
    VARCHAR_DICT_TRANSIENT through GROUP BY/ORDER BY/WHERE,
    DELTA_BINARY_PACKED, BYTE_STREAM_SPLIT)
  - Filter-First two-phase RG skipping (0-survivor RGs skip Stage-2 wide VARCHAR reads)
  - Local multi-file + hive_partitioning=true + union_by_name=true
  - Delete-free local Iceberg v2 zero-bounce scan + partition pruning
  - 100% row-for-row parity vs DuckDB CPU (`config={"threads": "2"}`)
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


def _literal(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _find_extension() -> Path | None:
    return next((ROOT / "extension" / "build").rglob("tenzza.duckdb_extension"), None)


def _storage_stats(con) -> dict[str, object]:
    res = con.execute("SELECT * FROM tenzza_storage_stats()")
    names = [col[0] for col in res.description]
    (row,) = res.fetchall()
    return dict(zip(names, row))


def _assert_parity(con, cpu_con, sql: str) -> list[tuple]:
    expected = cpu_con.execute(sql).fetchall()
    actual = con.execute(sql).fetchall()
    assert len(actual) == len(expected)
    for exp_row, act_row in zip(expected, actual):
        assert len(exp_row) == len(act_row)
        for ev, av in zip(exp_row, act_row):
            if isinstance(ev, float) and isinstance(av, float):
                if math.isnan(ev):
                    assert math.isnan(av)
                else:
                    assert math.isclose(ev, av, rel_tol=1e-6, abs_tol=1e-6)
            else:
                assert av == ev
    return actual


# ---------------------------------------------------------------------------
# Minimal pure-Python Parquet writer for BYTE_STREAM_SPLIT & DELTA_BINARY_PACKED
# ---------------------------------------------------------------------------
class _ThriftCompactWriter:
    T_BOOL_TRUE = 1
    T_BOOL_FALSE = 2
    T_I32 = 5
    T_I64 = 6
    T_BINARY = 8
    T_LIST = 9
    T_STRUCT = 12

    def __init__(self) -> None:
        self.buf = bytearray()
        self.last_field = [0]

    @staticmethod
    def _varint(u: int) -> bytes:
        out = bytearray()
        while u >= 0x80:
            out.append((u & 0x7F) | 0x80)
            u >>= 7
        out.append(u)
        return bytes(out)

    @staticmethod
    def _zigzag(n: int) -> int:
        return (n << 1) ^ (n >> 63)

    def _field_header(self, field_id: int, type_id: int) -> None:
        delta = field_id - self.last_field[-1]
        if 0 < delta <= 15:
            self.buf.append((delta << 4) | type_id)
        else:
            self.buf.append(type_id)
            self.buf.extend(self._varint(self._zigzag(field_id)))
        self.last_field[-1] = field_id

    def write_i32(self, field_id: int, val: int) -> None:
        self._field_header(field_id, self.T_I32)
        self.buf.extend(self._varint(self._zigzag(val)))

    def write_i64(self, field_id: int, val: int) -> None:
        self._field_header(field_id, self.T_I64)
        self.buf.extend(self._varint(self._zigzag(val)))

    def write_binary(self, field_id: int, data: bytes) -> None:
        self._field_header(field_id, self.T_BINARY)
        self.buf.extend(self._varint(len(data)))
        self.buf.extend(data)

    def write_string(self, field_id: int, text: str) -> None:
        self.write_binary(field_id, text.encode("utf-8"))

    def begin_struct_field(self, field_id: int) -> None:
        self._field_header(field_id, self.T_STRUCT)
        self.last_field.append(0)

    def end_struct(self) -> None:
        self.buf.append(0)
        self.last_field.pop()

    def begin_list_field(self, field_id: int, elem_type: int, count: int) -> None:
        self._field_header(field_id, self.T_LIST)
        if count < 15:
            self.buf.append((count << 4) | elem_type)
        else:
            self.buf.append(0xF0 | elem_type)
            self.buf.extend(self._varint(count))

    def begin_list_struct_elem(self) -> None:
        self.last_field.append(0)

    def write_list_i32_elem(self, val: int) -> None:
        self.buf.extend(self._varint(self._zigzag(val)))

    def write_list_string_elem(self, text: str) -> None:
        b = text.encode("utf-8")
        self.buf.extend(self._varint(len(b)))
        self.buf.extend(b)

    def finish(self) -> bytes:
        self.buf.append(0)
        return bytes(self.buf)


def _encode_byte_stream_split(raw: bytes, width: int) -> bytes:
    n = len(raw) // width
    out = bytearray(len(raw))
    for i in range(n):
        base = i * width
        for b in range(width):
            out[b * n + i] = raw[base + b]
    return bytes(out)


def _encode_delta_binary_packed_i64(values: list[int]) -> bytes:
    """Encodes values using Parquet DELTA_BINARY_PACKED (block=128, miniblocks=4)."""
    out = bytearray()

    def _put_uvarint(u: int) -> None:
        while u >= 0x80:
            out.append((u & 0x7F) | 0x80)
            u >>= 7
        out.append(u)

    def _put_svarint(s: int) -> None:
        u = ((s << 1) ^ (s >> 63)) & ((1 << 64) - 1)
        _put_uvarint(u)

    block_size = 128
    miniblocks = 4
    vals_per_mb = block_size // miniblocks
    _put_uvarint(block_size)
    _put_uvarint(miniblocks)
    _put_uvarint(len(values))
    _put_svarint(values[0] if values else 0)

    deltas = [values[i] - values[i - 1] for i in range(1, len(values))]
    pos = 0
    while pos < len(deltas):
        chunk = deltas[pos : pos + block_size]
        pos += block_size
        min_d = min(chunk)
        _put_svarint(min_d)
        rel = [d - min_d for d in chunk]
        while len(rel) < block_size:
            rel.append(0)
        widths = []
        for mb in range(miniblocks):
            sub = rel[mb * vals_per_mb : (mb + 1) * vals_per_mb]
            mx = max(sub) if sub else 0
            widths.append(mx.bit_length())
        out.extend(bytes(widths))
        for mb in range(miniblocks):
            bw = widths[mb]
            if bw == 0:
                continue
            sub = rel[mb * vals_per_mb : (mb + 1) * vals_per_mb]
            acc = 0
            acc_bits = 0
            for v in sub:
                acc |= v << acc_bits
                acc_bits += bw
                while acc_bits >= 8:
                    out.append(acc & 0xFF)
                    acc >>= 8
                    acc_bits -= 8
            if acc_bits > 0:
                out.append(acc & 0xFF)
    return bytes(out)


def _write_single_rg_parquet(path: Path, columns_spec: list[dict]) -> None:
    out = bytearray(b"PAR1")
    num_rows = columns_spec[0]["num_values"]
    col_records = []

    for col in columns_spec:
        col_start = len(out)
        payload = col["payload"]
        ph = _ThriftCompactWriter()
        ph.write_i32(1, 0)  # DATA_PAGE
        ph.write_i32(2, len(payload))
        ph.write_i32(3, len(payload))
        ph.begin_struct_field(5)
        ph.write_i32(1, num_rows)
        ph.write_i32(2, int(col["encoding"]))
        ph.write_i32(3, 3)  # RLE
        ph.write_i32(4, 3)  # RLE
        ph.end_struct()
        out.extend(ph.finish())
        out.extend(payload)
        col_records.append((col, col_start, len(out) - col_start))

    fw = _ThriftCompactWriter()
    fw.write_i32(1, 1)
    fw.begin_list_field(2, _ThriftCompactWriter.T_STRUCT, 1 + len(columns_spec))
    fw.begin_list_struct_elem()
    fw.write_string(4, "schema")
    fw.write_i32(5, len(columns_spec))
    fw.end_struct()
    for col in columns_spec:
        fw.begin_list_struct_elem()
        fw.write_i32(1, int(col["type"]))
        fw.write_i32(3, 0)  # REQUIRED
        fw.write_string(4, str(col["name"]))
        fw.end_struct()

    fw.write_i64(3, num_rows)
    fw.begin_list_field(4, _ThriftCompactWriter.T_STRUCT, 1)
    fw.begin_list_struct_elem()
    fw.begin_list_field(1, _ThriftCompactWriter.T_STRUCT, len(col_records))
    total_rg_bytes = sum(sz for _, _, sz in col_records)
    for col, col_start, col_len in col_records:
        fw.begin_list_struct_elem()
        fw.write_i64(2, col_start)
        fw.begin_struct_field(3)
        fw.write_i32(1, int(col["type"]))
        fw.begin_list_field(2, _ThriftCompactWriter.T_I32, 1)
        fw.write_list_i32_elem(int(col["encoding"]))
        fw.begin_list_field(3, _ThriftCompactWriter.T_BINARY, 1)
        fw.write_list_string_elem(str(col["name"]))
        fw.write_i32(4, 0)  # UNCOMPRESSED
        fw.write_i64(5, num_rows)
        fw.write_i64(6, col_len)
        fw.write_i64(7, col_len)
        fw.write_i64(9, col_start)
        fw.begin_struct_field(12)
        fw.write_i64(3, 0)
        fw.write_binary(5, col["rg_max"])
        fw.write_binary(6, col["rg_min"])
        fw.end_struct()
        fw.end_struct()
        fw.end_struct()
    fw.write_i64(2, total_rg_bytes)
    fw.write_i64(3, num_rows)
    fw.end_struct()

    footer = fw.finish()
    out.extend(footer)
    out.extend(struct.pack("<I", len(footer)))
    out.extend(b"PAR1")
    path.write_bytes(bytes(out))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def con():
    extension = _find_extension()
    if extension is None:
        pytest.skip("Build the loadable tenzza.duckdb_extension first")
    connection = tenzza.connect(
        ":memory:",
        mode="auto",
        cpu_threads=2,
        extension_path=extension,
    )
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def cpu_con():
    connection = duckdb.connect(config={"threads": "2"})
    try:
        yield connection
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# 1. All 4 Outer Codecs (UNCOMPRESSED, SNAPPY, LZ4_RAW, ZSTD) x V1/V2 x Types
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("codec", ["UNCOMPRESSED", "SNAPPY", "LZ4_RAW", "ZSTD"])
@pytest.mark.parametrize("pq_ver", ["V1", "V2"])
def test_zero_bounce_parquet_all_codecs_and_v1_v2_nulls(
    con, cpu_con, tmp_path: Path, codec: str, pq_ver: str
):
    pq_path = tmp_path / f"zb_{codec}_{pq_ver}.parquet"
    # DuckDB 1.3.0's own Parquet V2 writer has an upstream segfault on FLOAT/DOUBLE
    # BYTE_STREAM_SPLIT (templated_column_writer.hpp:406); FLOAT/DOUBLE BSS is covered
    # separately via the pure-Python Thrift writer test below.
    f32_expr = (
        "CASE WHEN i % 5 = 0 THEN NULL ELSE (i * 0.25)::FLOAT END AS f32_v"
        if pq_ver == "V1"
        else "CASE WHEN i % 5 = 0 THEN NULL ELSE CAST(i * 25 AS INTEGER) END AS f32_v"
    )
    f64_expr = (
        "CASE WHEN i % 7 = 0 THEN NULL ELSE (i * 0.125 - 100.0)::DOUBLE END AS f64_v"
        if pq_ver == "V1"
        else "CASE WHEN i % 7 = 0 THEN NULL ELSE CAST(i * 125 - 100000 AS BIGINT) END AS f64_v"
    )
    cpu_con.execute(
        f"""
        COPY (
            SELECT
                i::INTEGER AS id,
                (i * 1000003)::BIGINT AS big_v,
                (i % 2 = 0) AS flag_b,
                {f32_expr},
                {f64_expr},
                CASE WHEN i % 6 = 0 THEN NULL ELSE CAST(i - 2500 AS DECIMAL(18, 2)) END AS dec64_v,
                CASE WHEN i % 9 = 0 THEN NULL ELSE CAST((i - 2500) * 1000 AS DECIMAL(24, 3)) END AS dec128_v,
                DATE '2024-01-01' + CAST(i % 365 AS INTEGER) AS dt_v,
                TIMESTAMP '2024-01-01 00:00:00' + to_seconds(i) AS ts_v,
                CASE WHEN i % 4 = 0 THEN NULL ELSE 'cat_' || (i % 13)::VARCHAR END AS dict_str,
                CASE WHEN i % 11 = 0 THEN NULL ELSE 'plain_' || i::VARCHAR || '_tail' END AS plain_str
            FROM range(0, 6144) t(i)
        ) TO {_literal(pq_path)} (
            FORMAT PARQUET,
            COMPRESSION {codec},
            PARQUET_VERSION {pq_ver},
            ROW_GROUP_SIZE 2048
        )
        """
    )

    # Full scan aggregation across fixed, bool, FLBA/I64/I128 decimal, date, timestamp, dict/plain VARCHAR
    _assert_parity(
        con,
        cpu_con,
        f"""
        SELECT
            COUNT(*),
            COUNT(f32_v),
            COUNT(dec128_v),
            SUM(id),
            SUM(big_v),
            SUM(CASE WHEN flag_b THEN 1 ELSE 0 END),
            ROUND(SUM(f64_v), 4),
            SUM(dec64_v),
            SUM(dec128_v),
            MIN(dt_v),
            MAX(ts_v),
            COUNT(dict_str),
            COUNT(plain_str)
        FROM read_parquet({_literal(pq_path)})
        """,
    )

    # Selective filter + GROUP BY / ORDER BY over RLE_DICTIONARY VARCHAR (dict propagation!)
    _assert_parity(
        con,
        cpu_con,
        f"""
        SELECT dict_str, COUNT(*) AS cnt, SUM(id) AS sid, MIN(plain_str) AS min_p
        FROM read_parquet({_literal(pq_path)})
        WHERE id >= 2048 AND id < 4096 AND dict_str IS NOT NULL
        GROUP BY dict_str
        ORDER BY dict_str
        """,
    )
    st = _storage_stats(con)
    assert st["storage_backend"] == "parquet"
    assert st["rg_pruned"] >= 2


# ---------------------------------------------------------------------------
# 2. DELTA_BINARY_PACKED & BYTE_STREAM_SPLIT GPU Inner Decode Parity
# ---------------------------------------------------------------------------
def test_zero_bounce_delta_binary_packed_and_byte_stream_split_parity(
    con, cpu_con, tmp_path: Path
):
    n = 1024
    delta_vals = [100000 + i * 7 + (i % 5) for i in range(n)]
    f32_vals = [float(i) * 0.5 - 128.0 for i in range(n)]
    f64_vals = [float(i) * 1.25 + 42.0 for i in range(n)]

    pq_path = tmp_path / "delta_and_bss.parquet"
    _write_single_rg_parquet(
        pq_path,
        [
            {
                "name": "k_delta",
                "type": 2,  # INT64
                "encoding": 5,  # DELTA_BINARY_PACKED
                "num_values": n,
                "payload": _encode_delta_binary_packed_i64(delta_vals),
                "rg_min": struct.pack("<q", min(delta_vals)),
                "rg_max": struct.pack("<q", max(delta_vals)),
            },
            {
                "name": "v_f32",
                "type": 4,  # FLOAT
                "encoding": 9,  # BYTE_STREAM_SPLIT
                "num_values": n,
                "payload": _encode_byte_stream_split(struct.pack(f"<{n}f", *f32_vals), 4),
                "rg_min": struct.pack("<f", min(f32_vals)),
                "rg_max": struct.pack("<f", max(f32_vals)),
            },
            {
                "name": "v_f64",
                "type": 5,  # DOUBLE
                "encoding": 9,  # BYTE_STREAM_SPLIT
                "num_values": n,
                "payload": _encode_byte_stream_split(struct.pack(f"<{n}d", *f64_vals), 8),
                "rg_min": struct.pack("<d", min(f64_vals)),
                "rg_max": struct.pack("<d", max(f64_vals)),
            },
        ],
    )

    _assert_parity(
        con,
        cpu_con,
        f"""
        SELECT COUNT(*), MIN(k_delta), MAX(k_delta), SUM(k_delta),
               MIN(v_f32), MAX(v_f32), SUM(v_f64)
        FROM read_parquet({_literal(pq_path)})
        WHERE k_delta >= 101000 AND v_f32 > 0.0
        """,
    )


# ---------------------------------------------------------------------------
# 3. Filter-First Two-Phase RG Skipping (Skips Stage-2 Wide VARCHAR Reads!)
# ---------------------------------------------------------------------------
def test_zero_bounce_filter_first_skips_wide_payload_on_empty_rgs(
    con, cpu_con, tmp_path: Path
):
    pq_path = tmp_path / "filter_first_wide.parquet"
    # 4 RowGroups of 2048 rows; `k` spans [0, 2047] in EVERY RG so ZoneMap cannot prune on `k`,
    # while `flag` is 1 ONLY in RG 2 (rows 4096..6143). Stage-1 filter (`k = 42 AND flag = 1`)
    # must eliminate RGs 0, 1, 3 BEFORE reading wide_col1/wide_col2/wide_col3!
    cpu_con.execute(
        f"""
        COPY (
            SELECT
                (i % 2048)::INTEGER AS k,
                CASE WHEN i >= 4096 AND i < 6144 THEN 1 ELSE 0 END::INTEGER AS flag,
                'w1_' || repeat('a', 64) || '_' || i::VARCHAR AS wide_col1,
                'w2_' || repeat('b', 64) || '_' || i::VARCHAR AS wide_col2,
                'w3_' || repeat('c', 64) || '_' || i::VARCHAR AS wide_col3
            FROM range(0, 8192) t(i)
        ) TO {_literal(pq_path)} (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 2048)
        """
    )

    # Full scan loads all 5 columns across all 4 RGs
    _assert_parity(
        con,
        cpu_con,
        f"SELECT COUNT(*), MIN(wide_col1), MAX(wide_col3) FROM read_parquet({_literal(pq_path)})",
    )
    full_segs = _storage_stats(con)["compressed_segs_loaded"]

    # Selective filter matching ONLY 1 row in RG 2 skips Stage-2 wide columns on RGs 0, 1, 3!
    rows = _assert_parity(
        con,
        cpu_con,
        f"""
        SELECT k, wide_col1, wide_col2, wide_col3
        FROM read_parquet({_literal(pq_path)})
        WHERE k = 42 AND flag = 1
        """,
    )
    assert len(rows) == 1
    sel_stats = _storage_stats(con)
    assert sel_stats["storage_backend"] == "parquet"
    assert sel_stats["compressed_segs_loaded"] < full_segs


# ---------------------------------------------------------------------------
# 4. Local Multi-File + hive_partitioning + union_by_name Zero-Bounce Parity
# ---------------------------------------------------------------------------
def test_zero_bounce_multi_file_hive_and_union_by_name(con, cpu_con, tmp_path: Path):
    root = tmp_path / "lake"
    p1 = root / "region=us" / "yr=2024" / "f1.parquet"
    p2 = root / "region=eu" / "yr=2025" / "f2.parquet"
    p3 = root / "region=__HIVE_DEFAULT_PARTITION__" / "yr=2025" / "f3.parquet"
    for p in (p1, p2, p3):
        p.parent.mkdir(parents=True, exist_ok=True)

    cpu_con.execute(
        f"COPY (SELECT i::BIGINT AS id, (i * 1.5)::DOUBLE AS amt, 'u_' || (i % 4)::VARCHAR AS tag "
        f"FROM range(0, 1024) t(i)) TO {_literal(p1)} (FORMAT PARQUET, COMPRESSION SNAPPY)"
    )
    cpu_con.execute(
        f"COPY (SELECT (1024 + i)::BIGINT AS id, (i * 2.5)::DOUBLE AS amt, (i % 10)::INTEGER AS bonus "
        f"FROM range(0, 1024) t(i)) TO {_literal(p2)} (FORMAT PARQUET, COMPRESSION LZ4_RAW)"
    )
    cpu_con.execute(
        f"COPY (SELECT (2048 + i)::BIGINT AS id, 'd_' || (i % 3)::VARCHAR AS tag "
        f"FROM range(0, 512) t(i)) TO {_literal(p3)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )

    _assert_parity(
        con,
        cpu_con,
        f"""
        SELECT region, yr, COUNT(*) AS cnt, SUM(id) AS sid,
               ROUND(COALESCE(SUM(amt), 0.0), 3) AS samt,
               COALESCE(SUM(bonus), 0) AS sbonus,
               COUNT(tag) AS ctag
        FROM read_parquet({_literal(root / '*' / '*' / '*.parquet')},
                          hive_partitioning=true, union_by_name=true)
        GROUP BY region, yr
        ORDER BY region NULLS LAST, yr
        """,
    )


# ---------------------------------------------------------------------------
# 5. Delete-Free Local Iceberg v2 Zero-Bounce GPU Scan Parity
# ---------------------------------------------------------------------------
def test_zero_bounce_local_iceberg_v2_scan_and_pruning(con, cpu_con, tmp_path: Path):
    root = tmp_path / "iceberg_zb"
    mdir = root / "metadata"
    mdir.mkdir(parents=True)

    f1 = root / "part_r1.parquet"
    f2 = root / "part_r2.parquet"
    cpu_con.execute(
        f"COPY (SELECT i::BIGINT AS k, 1::INTEGER AS part_id, 'alpha_' || (i % 5)::VARCHAR AS lbl "
        f"FROM range(0, 1024) t(i)) TO {_literal(f1)} (FORMAT PARQUET, COMPRESSION SNAPPY)"
    )
    cpu_con.execute(
        f"COPY (SELECT (1024 + i)::BIGINT AS k, 2::INTEGER AS part_id, 'beta_' || (i % 5)::VARCHAR AS lbl "
        f"FROM range(0, 1024) t(i)) TO {_literal(f2)} (FORMAT PARQUET, COMPRESSION LZ4_RAW)"
    )

    m1 = mdir / "m1.json"
    m1.write_text(
        json.dumps([
            {
                "status": 1,
                "snapshot_id": 100,
                "sequence_number": 1,
                "data_file": {
                    "content": 0,
                    "file_path": str(f1),
                    "file_format": "PARQUET",
                    "record_count": 1024,
                    "partition": {"part_id": 1},
                },
            },
            {
                "status": 1,
                "snapshot_id": 100,
                "sequence_number": 1,
                "data_file": {
                    "content": 0,
                    "file_path": str(f2),
                    "file_format": "PARQUET",
                    "record_count": 1024,
                    "partition": {"part_id": 2},
                },
            },
        ]),
        encoding="utf-8",
    )
    mlist = mdir / "manifest-list.json"
    mlist.write_text(
        json.dumps([
            {
                "manifest_path": str(m1),
                "sequence_number": 1,
                "min_sequence_number": 1,
                "partition_spec_id": 0,
                "content": 0,
            }
        ]),
        encoding="utf-8",
    )
    (mdir / "version-hint.text").write_text("1\n", encoding="ascii")
    (mdir / "v1.metadata.json").write_text(
        json.dumps({
            "format-version": 2,
            "location": str(root),
            "last-sequence-number": 1,
            "current-schema-id": 0,
            "schemas": [{
                "schema-id": 0,
                "type": "struct",
                "fields": [
                    {"id": 1, "name": "k", "type": "long", "required": False},
                    {"id": 2, "name": "part_id", "type": "int", "required": False},
                    {"id": 3, "name": "lbl", "type": "string", "required": False},
                ],
            }],
            "default-spec-id": 0,
            "partition-specs": [{
                "spec-id": 0,
                "fields": [{"source-id": 2, "field-id": 1000, "transform": "identity", "name": "part_id"}],
            }],
            "current-snapshot-id": 100,
            "snapshots": [{
                "snapshot-id": 100,
                "sequence-number": 1,
                "schema-id": 0,
                "manifest-list": str(mlist),
            }],
        }),
        encoding="utf-8",
    )

    actual_all = con.execute(
        f"SELECT lbl, COUNT(*), SUM(k) FROM read_iceberg({_literal(root)}) GROUP BY lbl ORDER BY lbl"
    ).fetchall()
    expected_all = cpu_con.execute(
        f"SELECT lbl, COUNT(*), SUM(k) FROM read_parquet([{_literal(f1)}, {_literal(f2)}]) "
        f"GROUP BY lbl ORDER BY lbl"
    ).fetchall()
    assert actual_all == expected_all
    assert _storage_stats(con)["storage_backend"] == "iceberg"

    actual_pruned = con.execute(
        f"SELECT COUNT(*), MIN(k), MAX(k) FROM read_iceberg({_literal(root)}) WHERE part_id = 2"
    ).fetchall()
    assert actual_pruned == [(1024, 1024, 2047)]
    st = _storage_stats(con)
    assert st["storage_backend"] == "iceberg"
    assert st["rg_pruned"] >= 1
