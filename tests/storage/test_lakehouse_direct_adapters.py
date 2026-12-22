# SPDX-License-Identifier: Apache-2.0
"""Integration and parity tests for local lakehouse direct storage adapters.

Covers:
  - Local multi-file Parquet (list and glob) parity vs DuckDB CPU
  - Local hive_partitioning=true (including __HIVE_DEFAULT_PARTITION__) parity
  - Local union_by_name=true (missing columns synthesized as NULL) parity
  - BYTE_STREAM_SPLIT Parquet (FLOAT/DOUBLE) parity vs DuckDB CPU
  - Parquet Page Index (ColumnIndex/OffsetIndex) & Split-Block Bloom Filter parity
  - LocalFileMetadataCache hits via tenzza_meta_cache_stats() & automatic rewrite invalidation
  - Vortex AsyncIoTransport matrix (pread/io_uring/auto), ZoneMap pruning, and metadata caching
  - Local Iceberg v2 zero-bounce scan parity vs DuckDB CPU (clean + position/equality deletes)
  - Fail-closed guards (remote URI, encrypted PARE Parquet, corrupted Vortex)
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import struct
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


VORTEX_FIXTURE = ROOT / "tests" / "fixtures" / "sample_fastlanes_fsst.vortex"
TRANSPORTS = ("pread", "io_uring", "gds")
META_CACHE_STATS_COLUMNS = (
    "hits",
    "misses",
    "evictions",
    "entries",
    "estimated_bytes",
)


def _literal(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _find_extension() -> Path | None:
    return next((ROOT / "extension" / "build").rglob("tenzza.duckdb_extension"), None)


def _allowed_transports(mode: str) -> set[str]:
    if mode == "pread":
        return {"pread"}
    rel = platform.release().lower()
    if mode == "io_uring" or "microsoft" in rel or "wsl" in rel:
        return {"pread", "io_uring"}
    return set(TRANSPORTS)


def _storage_stats(con) -> dict[str, object]:
    res = con.execute("SELECT * FROM tenzza_storage_stats()")
    names = [col[0] for col in res.description]
    (row,) = res.fetchall()
    return dict(zip(names, row))


def _meta_cache_stats(con) -> dict[str, int]:
    res = con.execute("SELECT * FROM tenzza_meta_cache_stats()")
    names = tuple(col[0] for col in res.description)
    assert names == META_CACHE_STATS_COLUMNS
    (row,) = res.fetchall()
    return dict(zip(names, row))


def _load_vortex_oracle():
    fixture_py = ROOT / "tests" / "fixtures" / "generate_vortex_fixture.py"
    spec = importlib.util.spec_from_file_location("vortex_fixture_oracle_direct", fixture_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Minimal Pure-Python Parquet Writer (Thrift Compact + XXH64 Split-Block Bloom
# + ColumnIndex / OffsetIndex + BYTE_STREAM_SPLIT) — zero external deps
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

    def begin_list_field(self, field_id: int, elem_type: int, size: int) -> None:
        self._field_header(field_id, self.T_LIST)
        if size < 15:
            self.buf.append((size << 4) | elem_type)
        else:
            self.buf.append(0xF0 | elem_type)
            self.buf.extend(self._varint(size))

    def write_list_i32_elem(self, val: int) -> None:
        self.buf.extend(self._varint(self._zigzag(val)))

    def write_list_i64_elem(self, val: int) -> None:
        self.buf.extend(self._varint(self._zigzag(val)))

    def write_list_bool_elem(self, val: bool) -> None:
        self.buf.append(1 if val else 0)

    def write_list_binary_elem(self, data: bytes) -> None:
        self.buf.extend(self._varint(len(data)))
        self.buf.extend(data)

    def write_list_string_elem(self, text: str) -> None:
        self.write_list_binary_elem(text.encode("utf-8"))

    def begin_list_struct_elem(self) -> None:
        self.last_field.append(0)

    def finish(self) -> bytes:
        self.buf.append(0)
        return bytes(self.buf)


_P1 = 11400714785074694791
_P2 = 14029467366897019727
_P3 = 1609587929392839161
_P4 = 9650029242287828579
_P5 = 2870177450012600261
_M64 = (1 << 64) - 1
_M32 = (1 << 32) - 1
_BLOOM_SALT = (
    0x47B6137B, 0x44974D91, 0x8824AD5B, 0xA2B7289D,
    0x705495C7, 0x2DF1424B, 0x9EFC4947, 0x5C6BFB31,
)


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _M64


def _xxh64(data: bytes, seed: int = 0) -> int:
    n = len(data)
    p = 0
    if n >= 32:
        v1 = (seed + _P1 + _P2) & _M64
        v2 = (seed + _P2) & _M64
        v3 = seed & _M64
        v4 = (seed - _P1) & _M64
        while p + 32 <= n:
            k1, k2, k3, k4 = struct.unpack_from("<4Q", data, p)
            v1 = (_rotl64((v1 + k1 * _P2) & _M64, 31) * _P1) & _M64
            v2 = (_rotl64((v2 + k2 * _P2) & _M64, 31) * _P1) & _M64
            v3 = (_rotl64((v3 + k3 * _P2) & _M64, 31) * _P1) & _M64
            v4 = (_rotl64((v4 + k4 * _P2) & _M64, 31) * _P1) & _M64
            p += 32
        h = (_rotl64(v1, 1) + _rotl64(v2, 7) + _rotl64(v3, 12) + _rotl64(v4, 18)) & _M64
        for v in (v1, v2, v3, v4):
            v = (_rotl64((v * _P2) & _M64, 31) * _P1) & _M64
            h = ((h ^ v) * _P1 + _P4) & _M64
    else:
        h = (seed + _P5) & _M64
    h = (h + n) & _M64
    while p + 8 <= n:
        k1 = struct.unpack_from("<Q", data, p)[0]
        k1 = (_rotl64((k1 * _P2) & _M64, 31) * _P1) & _M64
        h = (_rotl64(h ^ k1, 27) * _P1 + _P4) & _M64
        p += 8
    while p + 4 <= n:
        k1 = struct.unpack_from("<I", data, p)[0]
        h = (_rotl64(h ^ ((k1 * _P1) & _M64), 23) * _P2 + _P3) & _M64
        p += 4
    while p < n:
        h = (_rotl64(h ^ ((data[p] * _P5) & _M64), 11) * _P1) & _M64
        p += 1
    h = ((h ^ (h >> 33)) * _P2) & _M64
    h = ((h ^ (h >> 29)) * _P3) & _M64
    return (h ^ (h >> 32)) & _M64


def _make_split_block_bloom(hashes: list[int], num_blocks: int = 32) -> bytes:
    blocks = [[0] * 8 for _ in range(num_blocks)]
    for h in hashes:
        block_idx = ((h >> 32) * num_blocks) >> 32
        key = h & _M32
        blk = blocks[block_idx]
        for i in range(8):
            bit = ((key * _BLOOM_SALT[i]) & _M32) >> 27
            blk[i] |= 1 << bit
    bitset = bytearray()
    for blk in blocks:
        bitset.extend(struct.pack("<8I", *blk))
    w = _ThriftCompactWriter()
    w.write_i32(1, len(bitset))
    w.begin_struct_field(2)
    w.begin_struct_field(1)
    w.end_struct()
    w.end_struct()
    w.begin_struct_field(3)
    w.begin_struct_field(1)
    w.end_struct()
    w.end_struct()
    w.begin_struct_field(4)
    w.begin_struct_field(1)
    w.end_struct()
    w.end_struct()
    return w.finish() + bytes(bitset)


def _encode_byte_stream_split(raw: bytes, elem_size: int) -> bytes:
    n = len(raw) // elem_size
    out = bytearray(len(raw))
    for k in range(elem_size):
        for i in range(n):
            out[k * n + i] = raw[i * elem_size + k]
    return bytes(out)


def _encode_data_page_v1(num_values: int, payload: bytes, encoding: int) -> bytes:
    w = _ThriftCompactWriter()
    w.write_i32(1, 0)  # DATA_PAGE
    w.write_i32(2, len(payload))
    w.write_i32(3, len(payload))
    w.begin_struct_field(5)
    w.write_i32(1, num_values)
    w.write_i32(2, encoding)
    w.write_i32(3, 3)  # RLE
    w.write_i32(4, 3)  # RLE
    w.end_struct()
    return w.finish() + payload


def _write_synthetic_parquet(path: Path, columns_spec: list[dict[str, object]]) -> None:
    out = bytearray(b"PAR1")
    num_rows = sum(int(p["num_values"]) for p in columns_spec[0]["pages"])  # type: ignore[index]
    col_records = []
    for col in columns_spec:
        col_start = len(out)
        page_locs = []
        first_row = 0
        pages = col["pages"]  # type: ignore[assignment]
        for pg in pages:
            pg_off = len(out)
            blob = _encode_data_page_v1(
                int(pg["num_values"]), pg["payload"], int(col["encoding"])
            )
            out.extend(blob)
            page_locs.append((pg_off, len(blob), first_row))
            first_row += int(pg["num_values"])
        col_len = len(out) - col_start

        bloom_off = None
        bloom_len = None
        if col.get("bloom_hashes") is not None:
            bloom_off = len(out)
            bf = _make_split_block_bloom(col["bloom_hashes"], num_blocks=32)  # type: ignore[arg-type]
            out.extend(bf)
            bloom_len = len(bf)

        col_idx_off = None
        col_idx_len = None
        off_idx_off = None
        off_idx_len = None
        if col.get("write_page_index", False):
            cw = _ThriftCompactWriter()
            cw.begin_list_field(1, _ThriftCompactWriter.T_BOOL_FALSE, len(pages))
            for _ in pages:
                cw.write_list_bool_elem(False)
            cw.begin_list_field(2, _ThriftCompactWriter.T_BINARY, len(pages))
            for pg in pages:
                cw.write_list_binary_elem(pg["min_bytes"])
            cw.begin_list_field(3, _ThriftCompactWriter.T_BINARY, len(pages))
            for pg in pages:
                cw.write_list_binary_elem(pg["max_bytes"])
            cw.write_i32(4, int(col.get("boundary_order", 1)))
            cw.begin_list_field(5, _ThriftCompactWriter.T_I64, len(pages))
            for _ in pages:
                cw.write_list_i64_elem(0)
            ci_bytes = cw.finish()
            col_idx_off = len(out)
            out.extend(ci_bytes)
            col_idx_len = len(ci_bytes)

            ow = _ThriftCompactWriter()
            ow.begin_list_field(1, _ThriftCompactWriter.T_STRUCT, len(page_locs))
            for pg_off, pg_sz, frow in page_locs:
                ow.begin_list_struct_elem()
                ow.write_i64(1, pg_off)
                ow.write_i32(2, pg_sz)
                ow.write_i64(3, frow)
                ow.end_struct()
            oi_bytes = ow.finish()
            off_idx_off = len(out)
            out.extend(oi_bytes)
            off_idx_len = len(oi_bytes)

        col_records.append({
            "col": col,
            "data_page_offset": col_start,
            "total_size": col_len,
            "bloom_off": bloom_off,
            "bloom_len": bloom_len,
            "col_idx_off": col_idx_off,
            "col_idx_len": col_idx_len,
            "off_idx_off": off_idx_off,
            "off_idx_len": off_idx_len,
        })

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
        fw.write_i32(3, 0)
        fw.write_string(4, str(col["name"]))
        if col.get("converted_type") is not None:
            fw.write_i32(6, int(col["converted_type"]))
        fw.end_struct()

    fw.write_i64(3, num_rows)
    fw.begin_list_field(4, _ThriftCompactWriter.T_STRUCT, 1)
    fw.begin_list_struct_elem()
    fw.begin_list_field(1, _ThriftCompactWriter.T_STRUCT, len(col_records))
    total_rg_bytes = sum(int(r["total_size"]) for r in col_records)
    for rec in col_records:
        col = rec["col"]
        fw.begin_list_struct_elem()
        fw.write_i64(2, int(rec["data_page_offset"]))
        fw.begin_struct_field(3)
        fw.write_i32(1, int(col["type"]))
        fw.begin_list_field(2, _ThriftCompactWriter.T_I32, 1)
        fw.write_list_i32_elem(int(col["encoding"]))
        fw.begin_list_field(3, _ThriftCompactWriter.T_BINARY, 1)
        fw.write_list_string_elem(str(col["name"]))
        fw.write_i32(4, 0)  # UNCOMPRESSED
        fw.write_i64(5, num_rows)
        fw.write_i64(6, int(rec["total_size"]))
        fw.write_i64(7, int(rec["total_size"]))
        fw.write_i64(9, int(rec["data_page_offset"]))
        if col.get("rg_min") is not None and col.get("rg_max") is not None:
            fw.begin_struct_field(12)
            fw.write_i64(3, 0)
            fw.write_binary(5, col["rg_max"])
            fw.write_binary(6, col["rg_min"])
            fw.end_struct()
        if rec["bloom_off"] is not None:
            fw.write_i64(14, int(rec["bloom_off"]))
            fw.write_i32(15, int(rec["bloom_len"]))
        fw.end_struct()
        if rec["off_idx_off"] is not None:
            fw.write_i64(4, int(rec["off_idx_off"]))
            fw.write_i32(5, int(rec["off_idx_len"]))
        if rec["col_idx_off"] is not None:
            fw.write_i64(6, int(rec["col_idx_off"]))
            fw.write_i32(7, int(rec["col_idx_len"]))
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


def _assert_parity(con, cpu_con, sql: str) -> list[tuple]:
    expected = cpu_con.execute(sql).fetchall()
    actual = con.execute(sql).fetchall()
    assert len(actual) == len(expected)
    for exp_row, act_row in zip(expected, actual):
        assert len(exp_row) == len(act_row)
        for ev, av in zip(exp_row, act_row):
            if isinstance(ev, float) and isinstance(av, float):
                assert math.isclose(ev, av, rel_tol=1e-6, abs_tol=1e-6)
            else:
                assert av == ev
    return actual


# ---------------------------------------------------------------------------
# 1. Local Multi-File Parquet, Hive Partitioning, and Union-by-Name
# ---------------------------------------------------------------------------
def test_local_multi_file_parquet_list_and_glob_parity(con, cpu_con, tmp_path: Path):
    f1 = tmp_path / "shard_0.parquet"
    f2 = tmp_path / "shard_1.parquet"
    f3 = tmp_path / "shard_2.parquet"
    cpu_con.execute(
        f"COPY (SELECT i::BIGINT AS id, (i * 2)::BIGINT AS metric, 'a_' || (i % 7)::VARCHAR AS grp "
        f"FROM range(0, 2000) t(i)) TO {_literal(f1)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )
    cpu_con.execute(
        f"COPY (SELECT (2000 + i)::BIGINT AS id, (i * 3)::BIGINT AS metric, 'b_' || (i % 5)::VARCHAR AS grp "
        f"FROM range(0, 1500) t(i)) TO {_literal(f2)} (FORMAT PARQUET, COMPRESSION SNAPPY)"
    )
    cpu_con.execute(
        f"COPY (SELECT (3500 + i)::BIGINT AS id, (i * 5)::BIGINT AS metric, 'c_' || (i % 3)::VARCHAR AS grp "
        f"FROM range(0, 1000) t(i)) TO {_literal(f3)} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    list_sql = (
        f"SELECT grp, COUNT(*) AS cnt, SUM(id) AS sid, SUM(metric) AS sm "
        f"FROM read_parquet([{_literal(f1)}, {_literal(f2)}, {_literal(f3)}]) "
        f"WHERE id >= 500 AND id < 4200 GROUP BY grp ORDER BY grp"
    )
    _assert_parity(con, cpu_con, list_sql)

    glob_sql = (
        f"SELECT COUNT(*), MIN(id), MAX(id), SUM(metric) "
        f"FROM read_parquet({_literal(tmp_path / 'shard_*.parquet')}) "
        f"WHERE metric > 1000"
    )
    _assert_parity(con, cpu_con, glob_sql)


def test_local_hive_partitioning_parity_and_default_partition(con, cpu_con, tmp_path: Path):
    base = tmp_path / "hive_ds"
    p_us_24 = base / "region=us" / "year=2024" / "data.parquet"
    p_eu_25 = base / "region=eu" / "year=2025" / "data.parquet"
    p_def_25 = base / "region=__HIVE_DEFAULT_PARTITION__" / "year=2025" / "data.parquet"
    p_null_25 = base / "region=null" / "year=2025" / "data.parquet"
    for p in (p_us_24, p_eu_25, p_def_25, p_null_25):
        p.parent.mkdir(parents=True, exist_ok=True)

    cpu_con.execute(
        f"COPY (SELECT i::BIGINT AS id, (i * 1.5)::DOUBLE AS amt FROM range(0, 400) t(i)) "
        f"TO {_literal(p_us_24)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )
    cpu_con.execute(
        f"COPY (SELECT (400 + i)::BIGINT AS id, (i * 2.5)::DOUBLE AS amt FROM range(0, 300) t(i)) "
        f"TO {_literal(p_eu_25)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )
    cpu_con.execute(
        f"COPY (SELECT (700 + i)::BIGINT AS id, (i * 0.5)::DOUBLE AS amt FROM range(0, 100) t(i)) "
        f"TO {_literal(p_def_25)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )
    cpu_con.execute(
        f"COPY (SELECT (800 + i)::BIGINT AS id, (i * 0.75)::DOUBLE AS amt FROM range(0, 50) t(i)) "
        f"TO {_literal(p_null_25)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )

    glob_pat = _literal(base / "*" / "*" / "*.parquet")
    full_sql = (
        f"SELECT region, year, COUNT(*) AS cnt, SUM(id) AS sid, SUM(amt) AS samt "
        f"FROM read_parquet({glob_pat}, hive_partitioning=true) "
        f"GROUP BY region, year ORDER BY region NULLS LAST, year"
    )
    rows = _assert_parity(con, cpu_con, full_sql)
    assert any(r[0] == "__HIVE_DEFAULT_PARTITION__" and r[1] == 2025 and r[2] == 100 for r in rows)
    assert any(r[0] is None and r[1] == 2025 and r[2] == 50 for r in rows)

    filtered_sql = (
        f"SELECT COUNT(*), SUM(id) "
        f"FROM read_parquet({glob_pat}, hive_partitioning=true) "
        f"WHERE region = 'eu' AND year = 2025 AND id >= 500"
    )
    _assert_parity(con, cpu_con, filtered_sql)


def test_local_union_by_name_parity_with_missing_columns(con, cpu_con, tmp_path: Path):
    d = tmp_path / "union_ds"
    d.mkdir()
    fa = d / "a.parquet"
    fb = d / "b.parquet"
    fc = d / "c.parquet"
    cpu_con.execute(
        f"COPY (SELECT i::BIGINT AS id, (i * 10)::BIGINT AS score FROM range(0, 300) t(i)) "
        f"TO {_literal(fa)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )
    cpu_con.execute(
        f"COPY (SELECT (300 + i)::BIGINT AS id, 'tag_' || (i % 4)::VARCHAR AS label FROM range(0, 200) t(i)) "
        f"TO {_literal(fb)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )
    cpu_con.execute(
        f"COPY (SELECT (500 + i)::BIGINT AS id, (i * 5)::BIGINT AS score, 'tag_' || (i % 2)::VARCHAR AS label "
        f"FROM range(0, 100) t(i)) TO {_literal(fc)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )

    glob_pat = _literal(d / "*.parquet")
    sql = (
        f"SELECT COUNT(*) AS cnt, COUNT(score) AS non_null_score, COUNT(label) AS non_null_label, "
        f"SUM(score) AS sum_score, MIN(id) AS min_id, MAX(id) AS max_id "
        f"FROM read_parquet({glob_pat}, union_by_name=true)"
    )
    rows = _assert_parity(con, cpu_con, sql)
    assert rows == [(600, 400, 300, 473250, 0, 599)]


# ---------------------------------------------------------------------------
# 2. BYTE_STREAM_SPLIT Parquet Parity
# ---------------------------------------------------------------------------
def test_parquet_byte_stream_split_parity(con, cpu_con, tmp_path: Path):
    n = 600
    f32_vals = [float(i) * 0.5 - 25.25 for i in range(n)]
    f64_vals = [float(i) * 0.125 + 1000.0 for i in range(n)]
    i64_vals = [i * 7 - 100 for i in range(n)]
    bss_path = tmp_path / "byte_stream_split.parquet"

    _write_synthetic_parquet(bss_path, [
        {
            "name": "f32", "type": 4, "encoding": 9,
            "pages": [{
                "num_values": n,
                "payload": _encode_byte_stream_split(struct.pack(f"<{n}f", *f32_vals), 4),
                "min_bytes": struct.pack("<f", min(f32_vals)),
                "max_bytes": struct.pack("<f", max(f32_vals)),
            }],
            "rg_min": struct.pack("<f", min(f32_vals)),
            "rg_max": struct.pack("<f", max(f32_vals)),
        },
        {
            "name": "f64", "type": 5, "encoding": 9,
            "pages": [{
                "num_values": n,
                "payload": _encode_byte_stream_split(struct.pack(f"<{n}d", *f64_vals), 8),
                "min_bytes": struct.pack("<d", min(f64_vals)),
                "max_bytes": struct.pack("<d", max(f64_vals)),
            }],
            "rg_min": struct.pack("<d", min(f64_vals)),
            "rg_max": struct.pack("<d", max(f64_vals)),
        },
        {
            "name": "id", "type": 2, "encoding": 0,
            "pages": [{
                "num_values": n,
                "payload": struct.pack(f"<{n}q", *i64_vals),
                "min_bytes": struct.pack("<q", min(i64_vals)),
                "max_bytes": struct.pack("<q", max(i64_vals)),
            }],
            "rg_min": struct.pack("<q", min(i64_vals)),
            "rg_max": struct.pack("<q", max(i64_vals)),
        },
    ])

    encs = cpu_con.execute(
        f"SELECT path_in_schema, encodings FROM parquet_metadata({_literal(bss_path)})"
    ).fetchall()
    assert ("f32", "BYTE_STREAM_SPLIT") in encs
    assert ("f64", "BYTE_STREAM_SPLIT") in encs

    _assert_parity(
        con,
        cpu_con,
        f"SELECT COUNT(*), MIN(f32), MAX(f32), SUM(f64), SUM(id) "
        f"FROM read_parquet({_literal(bss_path)}) WHERE f32 > 0.0 AND f64 < 1050.0",
    )


# ---------------------------------------------------------------------------
# 3. Parquet Page Index (ColumnIndex/OffsetIndex) & Split-Block Bloom Pruning
# ---------------------------------------------------------------------------
def test_parquet_page_index_and_split_block_bloom_parity(con, cpu_con, tmp_path: Path):
    # 3a. Multi-page ColumnIndex + OffsetIndex + Split-Block Bloom synthetic file
    id_pages = []
    tag_pages = []
    val_pages = []
    id_hashes: list[int] = []
    tag_hashes: list[int] = []
    for p in range(10):
        ids = list(range(p * 100, (p + 1) * 100))
        for v in ids:
            id_hashes.append(_xxh64(struct.pack("<q", v)))
        id_pages.append({
            "num_values": len(ids),
            "payload": struct.pack(f"<{len(ids)}q", *ids),
            "min_bytes": struct.pack("<q", ids[0]),
            "max_bytes": struct.pack("<q", ids[-1]),
        })
        tbuf = bytearray()
        tags = [f"k_{v:04d}".encode("ascii") for v in ids]
        for tb in tags:
            tbuf.extend(struct.pack("<I", len(tb)))
            tbuf.extend(tb)
            tag_hashes.append(_xxh64(tb))
        tag_pages.append({
            "num_values": len(tags),
            "payload": bytes(tbuf),
            "min_bytes": tags[0],
            "max_bytes": tags[-1],
        })
        vals = [float(v) * 2.0 for v in ids]
        val_pages.append({
            "num_values": len(vals),
            "payload": struct.pack(f"<{len(vals)}d", *vals),
            "min_bytes": struct.pack("<d", vals[0]),
            "max_bytes": struct.pack("<d", vals[-1]),
        })

    skip_pq = tmp_path / "page_index_bloom.parquet"
    _write_synthetic_parquet(skip_pq, [
        {
            "name": "id", "type": 2, "encoding": 0,
            "pages": id_pages, "bloom_hashes": id_hashes,
            "write_page_index": True, "boundary_order": 1,
            "rg_min": struct.pack("<q", 0), "rg_max": struct.pack("<q", 999),
        },
        {
            "name": "tag", "type": 6, "converted_type": 0, "encoding": 0,
            "pages": tag_pages, "bloom_hashes": tag_hashes,
            "write_page_index": True, "boundary_order": 1,
            "rg_min": b"k_0000", "rg_max": b"k_0999",
        },
        {
            "name": "val", "type": 5, "encoding": 0,
            "pages": val_pages,
            "write_page_index": True, "boundary_order": 1,
            "rg_min": struct.pack("<d", 0.0), "rg_max": struct.pack("<d", 1998.0),
        },
    ])

    # Selective page range (1 of 10 pages = 10%)
    _assert_parity(
        con, cpu_con,
        f"SELECT id, tag, val FROM read_parquet({_literal(skip_pq)}) "
        f"WHERE id BETWEEN 420 AND 440 ORDER BY id",
    )
    # Equality bloom hit & bloom miss
    _assert_parity(
        con, cpu_con,
        f"SELECT id, val FROM read_parquet({_literal(skip_pq)}) WHERE tag = 'k_0735'",
    )
    assert _assert_parity(
        con, cpu_con,
        f"SELECT id FROM read_parquet({_literal(skip_pq)}) WHERE id = 999999",
    ) == []

    # 3b. Native DuckDB multi-RG RLE_DICTIONARY Split-Block Bloom Filter
    duck_bloom = tmp_path / "duck_native_bloom.parquet"
    cpu_con.execute(
        f"""
        COPY (
            SELECT
                CASE WHEN i < 4096 THEN (i % 50)::BIGINT ELSE (10000 + (i % 50))::BIGINT END AS k,
                CASE WHEN i < 4096 THEN 'rg0_' || (i % 20)::VARCHAR ELSE 'rg1_' || (i % 20)::VARCHAR END AS s
            FROM range(0, 8192) t(i)
        ) TO {_literal(duck_bloom)} (FORMAT PARQUET, ROW_GROUP_SIZE 4096, BLOOM_FILTER_FALSE_POSITIVE_RATIO 0.01)
        """
    )
    bm = cpu_con.execute(
        f"SELECT bloom_filter_offset FROM parquet_metadata({_literal(duck_bloom)})"
    ).fetchall()
    assert all(row[0] is not None and row[0] > 0 for row in bm)

    _assert_parity(
        con, cpu_con,
        f"SELECT COUNT(*), MIN(s) FROM read_parquet({_literal(duck_bloom)}) WHERE k = 10017",
    )
    _assert_parity(
        con, cpu_con,
        f"SELECT COUNT(*) FROM read_parquet({_literal(duck_bloom)}) WHERE s = 'rg0_11'",
    )


# ---------------------------------------------------------------------------
# 4. LocalFileMetadataCache Hits & Automatic Rewrite Invalidation
# ---------------------------------------------------------------------------
def test_local_file_metadata_cache_hit_and_rewrite_invalidation(con, tmp_path: Path):
    if not VORTEX_FIXTURE.is_file():
        pytest.skip("Golden Vortex fixture missing")

    vcopy = tmp_path / "cached_target.vortex"
    raw = VORTEX_FIXTURE.read_bytes()
    vcopy.write_bytes(raw)

    before = _meta_cache_stats(con)
    cnt1 = con.execute(f"SELECT COUNT(*) FROM read_vortex({_literal(vcopy)})").fetchone()[0]
    assert cnt1 == 4096
    after_first = _meta_cache_stats(con)
    assert after_first["misses"] >= before["misses"] + 1
    assert after_first["entries"] >= 1
    assert after_first["estimated_bytes"] > 0

    # Second open of unchanged file MUST hit LocalFileMetadataCache (zero footer re-parse).
    cnt2 = con.execute(f"SELECT COUNT(*) FROM read_vortex({_literal(vcopy)})").fetchone()[0]
    assert cnt2 == 4096
    after_second = _meta_cache_stats(con)
    assert after_second["hits"] >= after_first["hits"] + 1

    # Touch mtime (+10s) -> strict (dev, ino, size, mtime) key MUST auto-invalidate!
    st = vcopy.stat()
    os.utime(vcopy, (st.st_atime, st.st_mtime + 10.0))
    cnt3 = con.execute(f"SELECT COUNT(*) FROM read_vortex({_literal(vcopy)})").fetchone()[0]
    assert cnt3 == 4096
    after_touch = _meta_cache_stats(con)
    assert after_touch["misses"] >= after_second["misses"] + 1


# ---------------------------------------------------------------------------
# 5. Vortex AsyncIoTransport Matrix & ZoneMap Pruning
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("transport_mode", ["pread", "io_uring", "auto"])
def test_vortex_async_io_transport_and_zonemap_pruning(
    con, monkeypatch: pytest.MonkeyPatch, transport_mode: str
):
    if not VORTEX_FIXTURE.is_file():
        pytest.skip("Golden Vortex fixture missing")

    oracle = _load_vortex_oracle()
    expected_summary = oracle.expected_oracle_summary(oracle.ROW_COUNT)
    monkeypatch.setenv("TENZZA_IO_TRANSPORT", transport_mode)

    sql_path = _literal(VORTEX_FIXTURE)
    agg = con.execute(
        f"SELECT COUNT(*), SUM(row_id), SUM(const_code), SUM(bucket_id) "
        f"FROM read_vortex({sql_path})"
    ).fetchone()
    assert agg == (
        oracle.ROW_COUNT,
        expected_summary["sum_row_id"],
        expected_summary["sum_const_code"],
        expected_summary["sum_bucket_id"],
    )
    st_full = _storage_stats(con)
    assert st_full["storage_backend"] == "vortex"
    assert st_full["io_transport"] in _allowed_transports(transport_mode)
    assert st_full["rg_loaded"] >= 1

    # Out-of-range predicate MUST prune via parsed vortex.zoned / vortex.stats ZoneMap!
    pruned_cnt = con.execute(
        f"SELECT COUNT(*) FROM read_vortex({sql_path}) WHERE row_id > 999999"
    ).fetchone()[0]
    assert pruned_cnt == 0
    st_pruned = _storage_stats(con)
    assert st_pruned["storage_backend"] == "vortex"
    assert st_pruned["rg_pruned"] >= 1
    assert st_pruned["rg_loaded"] == 0


# ---------------------------------------------------------------------------
# 6. Local Iceberg Zero-Bounce Scan Parity (Clean & Delete-Bearing v2 Tables)
# ---------------------------------------------------------------------------
def _build_local_iceberg_table(cpu_con, root: Path, with_deletes: bool) -> Path:
    mdir = root / "metadata"
    mdir.mkdir(parents=True, exist_ok=True)
    f1 = root / "data_r1.parquet"
    f2 = root / "data_r2.parquet"

    cpu_con.execute(
        f"COPY (SELECT * FROM (VALUES "
        f"(1::BIGINT, 1::INTEGER, 'alpha'), "
        f"(2::BIGINT, 1::INTEGER, 'beta'), "
        f"(NULL::BIGINT, 1::INTEGER, 'null_row'), "
        f"(3::BIGINT, 1::INTEGER, 'gamma')) t(key_id, region, label)) "
        f"TO {_literal(f1)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
    )
    comp = "SNAPPY" if with_deletes else "UNCOMPRESSED"
    cpu_con.execute(
        f"COPY (SELECT * FROM (VALUES "
        f"(100::BIGINT, 2::INTEGER, 'delta'), "
        f"(101::BIGINT, 2::INTEGER, 'epsilon')) t(key_id, region, label)) "
        f"TO {_literal(f2)} (FORMAT PARQUET, COMPRESSION {comp})"
    )

    entries = [
        {
            "status": 1, "snapshot_id": 2001, "sequence_number": 1, "file_sequence_number": 1,
            "data_file": {
                "content": 0, "file_path": str(f1), "file_format": "PARQUET",
                "file_size_in_bytes": f1.stat().st_size, "record_count": 4,
                "partition": {"region": 1},
                "lower_bounds": {"11": 1}, "upper_bounds": {"11": 3},
            },
        },
        {
            "status": 1, "snapshot_id": 2001, "sequence_number": 1, "file_sequence_number": 1,
            "data_file": {
                "content": 0, "file_path": str(f2), "file_format": "PARQUET",
                "file_size_in_bytes": f2.stat().st_size, "record_count": 2,
                "partition": {"region": 2},
                "lower_bounds": {"11": 100}, "upper_bounds": {"11": 101},
            },
        },
    ]
    m1 = mdir / "manifest-data.json"
    m1.write_text(json.dumps(entries), encoding="utf-8")
    manifests = [{
        "manifest_path": str(m1),
        "sequence_number": 1, "min_sequence_number": 1, "partition_spec_id": 0, "content": 0,
    }]

    snap_id = 2001
    seq_no = 1
    if with_deletes:
        snap_id = 2002
        seq_no = 2
        pos_f = root / "pos_del.parquet"
        eq1_f = root / "eq_del_r1.parquet"
        eq2_f = root / "eq_del_r2.parquet"
        cpu_con.execute(
            f"COPY (SELECT {_literal(f1)} AS file_path, 1::BIGINT AS pos) "
            f"TO {_literal(pos_f)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
        )
        cpu_con.execute(
            f"COPY (SELECT NULL::BIGINT AS key_id) "
            f"TO {_literal(eq1_f)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
        )
        cpu_con.execute(
            f"COPY (SELECT 100::BIGINT AS key_id) "
            f"TO {_literal(eq2_f)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)"
        )
        del_entries = [
            {
                "status": 1, "snapshot_id": 2002, "sequence_number": 2, "file_sequence_number": 2,
                "data_file": {
                    "content": 1, "file_path": str(pos_f), "file_format": "PARQUET",
                    "file_size_in_bytes": pos_f.stat().st_size, "record_count": 1,
                    "partition": {"region": 1},
                },
            },
            {
                "status": 1, "snapshot_id": 2002, "sequence_number": 2, "file_sequence_number": 2,
                "data_file": {
                    "content": 2, "file_path": str(eq1_f), "file_format": "PARQUET",
                    "file_size_in_bytes": eq1_f.stat().st_size, "record_count": 1,
                    "partition": {"region": 1}, "equality_ids": [11],
                },
            },
            {
                "status": 1, "snapshot_id": 2002, "sequence_number": 2, "file_sequence_number": 2,
                "data_file": {
                    "content": 2, "file_path": str(eq2_f), "file_format": "PARQUET",
                    "file_size_in_bytes": eq2_f.stat().st_size, "record_count": 1,
                    "partition": {"region": 2}, "equality_ids": [11],
                },
            },
        ]
        m2 = mdir / "manifest-deletes.json"
        m2.write_text(json.dumps(del_entries), encoding="utf-8")
        manifests.append({
            "manifest_path": str(m2),
            "sequence_number": 2, "min_sequence_number": 2, "partition_spec_id": 0, "content": 1,
        })

    mlist = mdir / "manifest-list.json"
    mlist.write_text(json.dumps(manifests), encoding="utf-8")
    doc = {
        "format-version": 2,
        "location": str(root),
        "last-sequence-number": seq_no,
        "current-schema-id": 0,
        "schemas": [{
            "schema-id": 0,
            "type": "struct",
            "fields": [
                {"id": 11, "name": "key_id", "type": "long", "required": False},
                {"id": 12, "name": "region", "type": "int", "required": False},
                {"id": 13, "name": "label", "type": "string", "required": False},
            ],
        }],
        "default-spec-id": 0,
        "partition-specs": [{
            "spec-id": 0,
            "fields": [{"source-id": 12, "field-id": 1000, "transform": "identity", "name": "region"}],
        }],
        "current-snapshot-id": snap_id,
        "snapshots": [{
            "snapshot-id": snap_id,
            "sequence-number": seq_no,
            "schema-id": 0,
            "manifest-list": str(mlist),
        }],
    }
    (mdir / "version-hint.text").write_text("1\n", encoding="ascii")
    meta_path = mdir / "v1.metadata.json"
    meta_path.write_text(json.dumps(doc), encoding="utf-8")
    return root


@pytest.mark.parametrize("transport_mode", ["pread", "io_uring", "auto"])
def test_local_iceberg_zero_bounce_parity(
    con, cpu_con, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport_mode: str
):
    monkeypatch.setenv("TENZZA_IO_TRANSPORT", transport_mode)

    # Clean Iceberg v2 table (no deletes -> direct native Parquet path)
    clean_root = _build_local_iceberg_table(cpu_con, tmp_path / "iceberg_clean", with_deletes=False)
    clean_actual = con.execute(
        f"SELECT key_id, region, label FROM read_iceberg({_literal(clean_root)}) ORDER BY label"
    ).fetchall()
    clean_expected = cpu_con.execute(
        f"SELECT key_id, region, label FROM read_parquet("
        f"[{_literal(clean_root / 'data_r1.parquet')}, {_literal(clean_root / 'data_r2.parquet')}]) "
        f"ORDER BY label"
    ).fetchall()
    assert clean_actual == clean_expected
    st_clean = _storage_stats(con)
    assert st_clean["storage_backend"] == "iceberg"
    assert st_clean["io_transport"] in _allowed_transports(transport_mode)

    # Partition pruning verification
    pruned_actual = con.execute(
        f"SELECT key_id, label FROM read_iceberg({_literal(clean_root)}) "
        f"WHERE region = 2 ORDER BY key_id"
    ).fetchall()
    assert pruned_actual == [(100, "delta"), (101, "epsilon")]
    assert _storage_stats(con)["rg_pruned"] >= 1

    # Delete-bearing Iceberg v2 table (pos delete drops 'beta', eq delete drops key_id=100 & NULL)
    del_root = _build_local_iceberg_table(cpu_con, tmp_path / "iceberg_del", with_deletes=True)
    del_actual = con.execute(
        f"SELECT key_id, region, label FROM read_iceberg({_literal(del_root)}) ORDER BY label"
    ).fetchall()
    assert del_actual == [(1, 1, "alpha"), (101, 2, "epsilon"), (3, 1, "gamma")]
    st_del = _storage_stats(con)
    assert st_del["storage_backend"] == "iceberg"
    assert st_del["io_transport"] in _allowed_transports(transport_mode)


# ---------------------------------------------------------------------------
# 7. Fail-Closed Guards
# ---------------------------------------------------------------------------
def test_fail_closed_guards_encrypted_parquet_and_corrupt_vortex(con, tmp_path: Path):
    enc = tmp_path / "encrypted.parquet"
    enc.write_bytes(b"PARE" + b"\x00" * 64 + b"PARE")
    with pytest.raises(duckdb.Error):
        con.execute(f"SELECT * FROM read_parquet({_literal(enc)})").fetchall()

    bad_vortex = tmp_path / "corrupt.vortex"
    bad_vortex.write_bytes(b"VTXF" + b"\xff" * 48 + b"VTXF")
    with pytest.raises(duckdb.Error, match="UNSUPPORTED_VORTEX_LAYOUT"):
        con.execute(f"SELECT * FROM read_vortex({_literal(bad_vortex)})").fetchall()


def test_p1_1_parquet_float_nan_not_dropped_by_zonemap_or_page_index(
    con, cpu_con, tmp_path: Path
):
    """P1-1 regression: Parquet float/double min/max stats omit NaN; under DuckDB
    total-order float semantics (NaN > finite, NaN >= finite, NaN != finite are TRUE),
    ZoneMap and PageIndex pruning must never drop RowGroups/pages containing NaN.
    """
    pq_path = tmp_path / "float_nan_zonemap.parquet"
    # Multi-RG Parquet file:
    #   RG 0 (0..2047):    all 1.0 except several NaN rows -> finite min == max == 1.0!
    #   RG 1 (2048..4095): values in [1.0, 5.0] + several NaN rows -> finite max == 5.0 < 10.0!
    #   RG 2 (4096..6143): finite values in [1.0, 5.0] with no NaN
    #   RG 3 (6144..8191): mixed finite, -inf, +inf, NULL, and NaN rows
    cpu_con.execute(
        f"""
        COPY (
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i < 2048 THEN CASE WHEN i % 500 = 7 THEN 'nan'::FLOAT ELSE 1.0::FLOAT END
                    WHEN i < 4096 THEN CASE WHEN i % 500 = 13 THEN 'nan'::FLOAT ELSE (1.0 + (i % 5))::FLOAT END
                    WHEN i < 6144 THEN (1.0 + (i % 5))::FLOAT
                    ELSE CASE
                        WHEN i % 400 = 0 THEN 'nan'::FLOAT
                        WHEN i % 400 = 1 THEN 'inf'::FLOAT
                        WHEN i % 400 = 2 THEN '-inf'::FLOAT
                        WHEN i % 400 = 3 THEN NULL::FLOAT
                        ELSE (2.0 + (i % 4))::FLOAT
                    END
                END AS f32,
                CASE
                    WHEN i < 2048 THEN CASE WHEN i % 500 = 7 THEN 'nan'::DOUBLE ELSE 1.0::DOUBLE END
                    WHEN i < 4096 THEN CASE WHEN i % 500 = 13 THEN 'nan'::DOUBLE ELSE (1.0 + (i % 5))::DOUBLE END
                    WHEN i < 6144 THEN (1.0 + (i % 5))::DOUBLE
                    ELSE CASE
                        WHEN i % 400 = 0 THEN 'nan'::DOUBLE
                        WHEN i % 400 = 1 THEN 'inf'::DOUBLE
                        WHEN i % 400 = 2 THEN '-inf'::DOUBLE
                        WHEN i % 400 = 3 THEN NULL::DOUBLE
                        ELSE (2.0 + (i % 4))::DOUBLE
                    END
                END AS f64
            FROM range(0, 8192) t(i)
        ) TO {_literal(pq_path)} (FORMAT parquet, ROW_GROUP_SIZE 2048)
        """
    )

    lit = _literal(pq_path)
    for col in ("f32", "f64"):
        for pred in (
            f"{col} > 10.0",
            f"{col} >= 10.0",
            f"{col} != 1.0",
            f"{col} < 0.0",
            f"{col} = 10.0",
            f"{col} > 10.0 AND {col} < 20.0",
        ):
            sql = (
                f"SELECT COUNT(*), COALESCE(SUM(id), 0), "
                f"SUM(CASE WHEN isnan({col}) THEN 1 ELSE 0 END) "
                f"FROM read_parquet({lit}) WHERE {pred}"
            )
            actual = con.execute(sql).fetchall()
            expected = cpu_con.execute(sql).fetchall()
            assert actual == expected, f"Parquet NaN mismatch on {col} / {pred}: {actual!r} != {expected!r}"
            if pred in (f"{col} > 10.0", f"{col} >= 10.0", f"{col} != 1.0"):
                assert actual[0][2] > 0, f"Expected NaN rows to survive for {col} / {pred}: {actual!r}"
