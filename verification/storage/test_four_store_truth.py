# SPDX-License-Identifier: Apache-2.0
"""Four-Store Cross-Storage & Transactional Consistency Oracle.

Materializes ONE canonical adversarial typed dataset across all four storage
backends supported by TenzzaDB:
  1. DuckDB native table
  2. `.tzdb` (COPY ... FORMAT TENZZA: companion GPU + direct tenzza_scan_tzdb)
  3. Local Parquet (multi-RG SNAPPY+Bloom, UNCOMPRESSED, multi-file Hive,
     and BYTE_STREAM_SPLIT + multi-page ColumnIndex/OffsetIndex + Bloom)
  4. Vortex (`read_vortex` on official golden fixture, plus dynamic canonical
     dataset write when `vortex` + `pyarrow` are installed in `.venv`)

Also verifies the full transactional DML + companion `.tzdb` visibility
lifecycle (uncommitted UPDATE, uncommitted balanced DELETE+INSERT, ROLLBACK,
and COMMIT + CHECKPOINT + reopen) across scan, aggregation, and rowid semi-join.
"""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import read_status, read_storage_stats, sql_quote_path  # noqa: E402

CANONICAL_ROWS = 8192
CANONICAL_RG_SIZE = 2048

# ---------------------------------------------------------------------------
# Canonical Adversarial Typed Dataset SQL
# ---------------------------------------------------------------------------
# Multi-RG (4 x 2048 rows) covering:
#   - Explicit monotonic rid (0..8191)
#   - FLOAT & DOUBLE with NaN in FIRST/MIDDLE/FINAL RGs + -0.0/+0.0/+-inf/NULL
#   - VARCHAR with "", "   ", padded strings, NULL, and multi-byte UTF-8
#   - BIGINT with INT64_MIN, INT64_MAX, 0, -1, 1, NULL
#   - DECIMAL(15, 2) and DECIMAL(38, 6)
#   - Pre-1970 negative timestamps (incl. 1960-02-29) + leap days (2000/2024)
#   - Partition key `part` ('p0'..'p3') aligned with the 4 row groups
CANONICAL_DATASET_SQL = f"""
SELECT
    i::BIGINT AS rid,
    CAST(i % 23 AS INTEGER) AS grp,
    CASE
        WHEN i IN (0, 7, 2050, 4100, 6200, 8191) THEN CAST('NaN' AS FLOAT)
        WHEN i IN (1, 2049, 6145) THEN CAST('-0.0' AS FLOAT)
        WHEN i IN (2, 2051, 6146) THEN CAST('0.0' AS FLOAT)
        WHEN i IN (3, 4097) THEN CAST('-inf' AS FLOAT)
        WHEN i IN (4, 4098) THEN CAST('+inf' AS FLOAT)
        WHEN i IN (10, 2060, 4110, 6160) THEN CAST(1.0 AS FLOAT)
        WHEN i IN (12, 2062, 4112, 6162) THEN CAST(10.0 AS FLOAT)
        WHEN i % 29 = 0 THEN NULL
        ELSE CAST(((i % 101) - 50) * 0.5 AS FLOAT)
    END AS f32,
    CASE
        WHEN i IN (5, 11, 2055, 4105, 6205, 8190) THEN CAST('NaN' AS DOUBLE)
        WHEN i IN (6, 2056, 6150) THEN CAST('-0.0' AS DOUBLE)
        WHEN i IN (8, 2058, 6152) THEN CAST('0.0' AS DOUBLE)
        WHEN i IN (9, 4099) THEN CAST('-inf' AS DOUBLE)
        WHEN i IN (13, 4101) THEN CAST('+inf' AS DOUBLE)
        WHEN i IN (14, 2064, 4114, 6164) THEN CAST(1.0 AS DOUBLE)
        WHEN i IN (15, 2065, 4115, 6165) THEN CAST(10.0 AS DOUBLE)
        WHEN i % 31 = 0 THEN NULL
        ELSE CAST(((i % 121) - 60) * 0.5 AS DOUBLE)
    END AS f64,
    CASE
        WHEN i % 17 = 0 THEN NULL
        WHEN i % 13 = 0 THEN ''
        WHEN i % 19 = 0 THEN '   '
        WHEN i % 23 = 0 THEN '  pad_' || CAST(i % 7 AS VARCHAR) || '  '
        WHEN i % 11 = 0 THEN 'café_' || CAST(i % 9 AS VARCHAR)
        WHEN i % 29 = 0 THEN '日本語_' || CAST(i % 5 AS VARCHAR)
        WHEN i % 37 = 0 THEN 'αβγ-测试-' || CAST(i % 4 AS VARCHAR)
        WHEN i % 41 = 0 THEN '🚀_rocket_payload_' || CAST(i % 3 AS VARCHAR)
        ELSE 'tok_' || CAST(i % 19 AS VARCHAR)
    END AS s,
    CASE
        WHEN i = 0 THEN CAST('-9223372036854775808' AS BIGINT)
        WHEN i = 1 THEN CAST('9223372036854775807' AS BIGINT)
        WHEN i = 2 THEN 0::BIGINT
        WHEN i = 3 THEN -1::BIGINT
        WHEN i = 4 THEN 1::BIGINT
        WHEN i % 37 = 0 THEN NULL
        ELSE CAST((i - 4096) * 1000003 AS BIGINT)
    END AS i64,
    CASE
        WHEN i % 43 = 0 THEN NULL
        WHEN i = 5 THEN CAST('0.00' AS DECIMAL(15, 2))
        ELSE CAST((i - 4096) * 1.25 AS DECIMAL(15, 2))
    END AS d15,
    CASE
        WHEN i % 47 = 0 THEN NULL
        WHEN i = 6 THEN CAST('0.000000' AS DECIMAL(38, 6))
        ELSE CAST((i - 4096) * 123456789012.345678 AS DECIMAL(38, 6))
    END AS d38,
    CASE
        WHEN i = 0 THEN TIMESTAMP '1900-01-01 00:00:00'
        WHEN i = 1 THEN TIMESTAMP '1960-02-29 12:34:56'
        WHEN i = 2 THEN TIMESTAMP '1969-12-31 23:59:59'
        WHEN i = 3 THEN TIMESTAMP '1970-01-01 00:00:00'
        WHEN i = 4 THEN TIMESTAMP '2000-02-29 06:00:00'
        WHEN i = 5 THEN TIMESTAMP '2024-02-29 23:59:59'
        WHEN i % 53 = 0 THEN NULL
        ELSE TIMESTAMP '1968-01-01 00:00:00' + INTERVAL (i * 7200) SECOND
    END AS ts,
    ('p' || CAST(i // {CANONICAL_RG_SIZE} AS VARCHAR)) AS part
FROM range(0, {CANONICAL_ROWS}) t(i)
"""

CANONICAL_QUERIES: tuple[tuple[str, str], ...] = (
    (
        "f64_gt_10",
        "SELECT rid, f64 FROM {src} WHERE f64 > 10.0 ORDER BY rid",
    ),
    (
        "f64_ge_10",
        "SELECT rid, f64 FROM {src} WHERE f64 >= 10.0 ORDER BY rid",
    ),
    (
        "f64_ne_1",
        "SELECT rid, f64 FROM {src} WHERE f64 != 1.0 ORDER BY rid LIMIT 120",
    ),
    (
        "f64_lt_0",
        "SELECT rid, f64 FROM {src} WHERE f64 < 0.0 ORDER BY rid",
    ),
    (
        "f32_gt_10",
        "SELECT rid, f32 FROM {src} WHERE f32 > 10.0 ORDER BY rid",
    ),
    (
        "f32_ge_10",
        "SELECT rid, f32 FROM {src} WHERE f32 >= 10.0 ORDER BY rid",
    ),
    (
        "f32_ne_1",
        "SELECT rid, f32 FROM {src} WHERE f32 != 1.0 ORDER BY rid LIMIT 120",
    ),
    (
        "f32_lt_0",
        "SELECT rid, f32 FROM {src} WHERE f32 < 0.0 ORDER BY rid",
    ),
    (
        "s_is_null",
        "SELECT rid, s FROM {src} WHERE s IS NULL ORDER BY rid",
    ),
    (
        "s_eq_empty",
        "SELECT rid, s FROM {src} WHERE s = '' ORDER BY rid",
    ),
    (
        "s_trim_empty",
        "SELECT rid, s FROM {src} WHERE TRIM(s) = '' ORDER BY rid",
    ),
    (
        "group_by_grp_typed_aggs",
        """
        SELECT
            grp,
            COUNT(*) AS cnt,
            COUNT(s) AS cnt_s,
            SUM(d15) AS sum_d15,
            SUM(d38) AS sum_d38,
            MIN(i64) AS min_i64,
            MAX(i64) AS max_i64,
            MIN(ts) AS min_ts,
            MAX(ts) AS max_ts
        FROM {src}
        GROUP BY grp
        ORDER BY grp
        """,
    ),
    (
        "group_by_string_empty_vs_null",
        """
        SELECT
            s,
            COUNT(*) AS cnt,
            MIN(rid) AS min_rid,
            MAX(rid) AS max_rid
        FROM {src}
        GROUP BY s
        ORDER BY s NULLS FIRST
        """,
    ),
    (
        "order_by_f64_desc_limit",
        "SELECT rid, f64, f32 FROM {src} ORDER BY f64 DESC NULLS LAST, rid ASC LIMIT 50",
    ),
    (
        "order_by_ts_asc_limit",
        "SELECT rid, ts, i64, d38 FROM {src} ORDER BY ts ASC NULLS LAST, rid ASC LIMIT 50",
    ),
    (
        "count_distinct_multi_type",
        """
        SELECT
            COUNT(DISTINCT s) AS cd_s,
            COUNT(DISTINCT grp) AS cd_grp,
            COUNT(DISTINCT f64) AS cd_f64,
            COUNT(DISTINCT i64) AS cd_i64,
            COUNT(DISTINCT ts) AS cd_ts
        FROM {src}
        """,
    ),
)


# ---------------------------------------------------------------------------
# Bit-Exact Row Comparator & Telemetry Gate
# ---------------------------------------------------------------------------
def _assert_bit_identical_rows(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    context: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{context}: row count mismatch actual={len(actual)} != expected={len(expected)}"
    )
    for row_idx, (act_row, exp_row) in enumerate(zip(actual, expected)):
        assert len(act_row) == len(exp_row), (
            f"{context}: row {row_idx} column count {len(act_row)} != {len(exp_row)}"
        )
        for col_idx, (av, ev) in enumerate(zip(act_row, exp_row)):
            if ev is None or av is None:
                assert av is None and ev is None, (
                    f"{context}: row {row_idx} col {col_idx} NULL mismatch actual={av!r} expected={ev!r}"
                )
            elif isinstance(ev, float) and isinstance(av, float):
                if math.isnan(ev) or math.isnan(av):
                    assert math.isnan(av) and math.isnan(ev), (
                        f"{context}: row {row_idx} col {col_idx} NaN mismatch actual={av!r} expected={ev!r}"
                    )
                elif math.isinf(ev) or math.isinf(av):
                    assert av == ev, (
                        f"{context}: row {row_idx} col {col_idx} Inf mismatch actual={av!r} expected={ev!r}"
                    )
                else:
                    assert av == ev, (
                        f"{context}: row {row_idx} col {col_idx} float mismatch actual={av!r} expected={ev!r}"
                    )
            elif isinstance(ev, Decimal) or isinstance(av, Decimal):
                assert isinstance(av, Decimal) and isinstance(ev, Decimal) and av == ev, (
                    f"{context}: row {row_idx} col {col_idx} Decimal mismatch actual={av!r} expected={ev!r}"
                )
            else:
                assert type(av) is type(ev) and av == ev, (
                    f"{context}: row {row_idx} col {col_idx} value mismatch actual={av!r} ({type(av).__name__}) "
                    f"expected={ev!r} ({type(ev).__name__})"
                )


def _execute_and_assert_gpu(
    gpu_con: Any,
    sql: str,
    expected: list[tuple[Any, ...]],
    context: str,
) -> list[tuple[Any, ...]]:
    before = read_status(gpu_con)
    actual = gpu_con.execute(sql).fetchall()
    after = read_status(gpu_con)

    native_delta = int(after["native_query_executions"]) - int(before["native_query_executions"])
    fallback_delta = int(after["cpu_fallback_executions"]) - int(before["cpu_fallback_executions"])
    assert fallback_delta == 0, (
        f"{context}: unexpected CPU fallback (delta={fallback_delta}, "
        f"support_code={after.get('support_code')!r}, msg={after.get('support_message')!r})"
    )
    assert native_delta > 0, (
        f"{context}: expected native_query_executions > 0, got delta={native_delta} "
        f"(selected_engine={after.get('selected_engine')!r}, support_code={after.get('support_code')!r})"
    )
    _assert_bit_identical_rows(actual, expected, context)
    return actual


def _require_gpu_device() -> str:
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU device required for four-store truth suite")
    return device


# ---------------------------------------------------------------------------
# Pure-Python Parquet Writer: BYTE_STREAM_SPLIT + PageIndex + Split-Block Bloom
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
    0x47B6137B,
    0x44974D91,
    0x8824AD5B,
    0xA2B7289D,
    0x705495C7,
    0x2DF1424B,
    0x9EFC4947,
    0x5C6BFB31,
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


def _encode_byte_stream_split(raw: bytes, width: int) -> bytes:
    n = len(raw) // width
    out = bytearray(len(raw))
    for k in range(width):
        for i in range(n):
            out[k * n + i] = raw[i * width + k]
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


def _write_bss_pageindex_bloom_parquet(path: Path) -> None:
    """Write a multi-page Parquet file with BYTE_STREAM_SPLIT FLOAT/DOUBLE,
    ColumnIndex/OffsetIndex PageIndex (NaN in first, middle, AND final pages
    plus -0.0, +0.0, +-inf), and XXH64 Split-Block Bloom filter on `rid`.
    """
    num_pages = 4
    page_rows = 512
    total_rows = num_pages * page_rows

    rid_vals = list(range(total_rows))
    f32_vals: list[float] = []
    f64_vals: list[float] = []
    for i in range(total_rows):
        if i in (0, 600, 1100, total_rows - 1):
            f32_vals.append(float("nan"))
            f64_vals.append(float("nan"))
        elif i in (1, 513, 1537):
            f32_vals.append(-0.0)
            f64_vals.append(-0.0)
        elif i in (2, 514, 1538):
            f32_vals.append(0.0)
            f64_vals.append(0.0)
        elif i in (3, 1025):
            f32_vals.append(float("-inf"))
            f64_vals.append(float("-inf"))
        elif i in (4, 1026):
            f32_vals.append(float("inf"))
            f64_vals.append(float("inf"))
        elif i in (10, 520, 1030, 1540):
            f32_vals.append(1.0)
            f64_vals.append(1.0)
        elif i in (12, 522, 1032, 1542):
            f32_vals.append(10.0)
            f64_vals.append(10.0)
        else:
            # Keep pages 0 and 1 strictly <= 5.0 so PageIndex max < 10.0 tests NaN fail-open!
            pg = i // page_rows
            if pg == 0:
                val = -20.0 + (i % 40) * 0.5  # [-20.0, -0.5]
            elif pg == 1:
                val = -5.0 + (i % 20) * 0.5  # [-5.0, +4.5]
            elif pg == 2:
                val = 5.0 + (i % 30) * 0.5  # [5.0, 19.5]
            else:
                val = -10.0 + (i % 45) * 0.5  # [-10.0, 12.0]
            f32_vals.append(float(val))
            f64_vals.append(float(val))

    def _finite_bounds(vals: list[float], fmt: str) -> tuple[bytes, bytes]:
        non_nan = [v for v in vals if not math.isnan(v)]
        lo = min(non_nan)
        hi = max(non_nan)
        return struct.pack(fmt, lo), struct.pack(fmt, hi)

    rid_pages = []
    f32_pages = []
    f64_pages = []
    for p in range(num_pages):
        lo_i = p * page_rows
        hi_i = lo_i + page_rows
        r_slice = rid_vals[lo_i:hi_i]
        rid_pages.append(
            {
                "num_values": page_rows,
                "payload": struct.pack(f"<{page_rows}q", *r_slice),
                "min_bytes": struct.pack("<q", min(r_slice)),
                "max_bytes": struct.pack("<q", max(r_slice)),
            }
        )
        f32_slice = f32_vals[lo_i:hi_i]
        f32_min, f32_max = _finite_bounds(f32_slice, "<f")
        f32_pages.append(
            {
                "num_values": page_rows,
                "payload": _encode_byte_stream_split(
                    struct.pack(f"<{page_rows}f", *f32_slice), 4
                ),
                "min_bytes": f32_min,
                "max_bytes": f32_max,
            }
        )
        f64_slice = f64_vals[lo_i:hi_i]
        f64_min, f64_max = _finite_bounds(f64_slice, "<d")
        f64_pages.append(
            {
                "num_values": page_rows,
                "payload": _encode_byte_stream_split(
                    struct.pack(f"<{page_rows}d", *f64_slice), 8
                ),
                "min_bytes": f64_min,
                "max_bytes": f64_max,
            }
        )

    rid_hashes = [_xxh64(struct.pack("<q", v)) for v in rid_vals]
    columns_spec = [
        {
            "name": "rid",
            "type": 2,  # INT64
            "encoding": 0,  # PLAIN
            "pages": rid_pages,
            "rg_min": struct.pack("<q", rid_vals[0]),
            "rg_max": struct.pack("<q", rid_vals[-1]),
            "bloom_hashes": rid_hashes,
            "write_page_index": True,
            "boundary_order": 1,  # ASCENDING
        },
        {
            "name": "f32",
            "type": 4,  # FLOAT
            "encoding": 9,  # BYTE_STREAM_SPLIT
            "pages": f32_pages,
            "rg_min": _finite_bounds(f32_vals, "<f")[0],
            "rg_max": _finite_bounds(f32_vals, "<f")[1],
            "bloom_hashes": None,
            "write_page_index": True,
            "boundary_order": 0,  # UNORDERED
        },
        {
            "name": "f64",
            "type": 5,  # DOUBLE
            "encoding": 9,  # BYTE_STREAM_SPLIT
            "pages": f64_pages,
            "rg_min": _finite_bounds(f64_vals, "<d")[0],
            "rg_max": _finite_bounds(f64_vals, "<d")[1],
            "bloom_hashes": None,
            "write_page_index": True,
            "boundary_order": 0,  # UNORDERED
        },
    ]

    out = bytearray(b"PAR1")
    col_records = []
    for col in columns_spec:
        col_start = len(out)
        page_locs = []
        first_row = 0
        pages = col["pages"]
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
            bf = _make_split_block_bloom(col["bloom_hashes"], num_blocks=32)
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
            cw.write_i32(4, int(col.get("boundary_order", 0)))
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

        col_records.append(
            {
                "col": col,
                "data_page_offset": col_start,
                "total_size": col_len,
                "bloom_off": bloom_off,
                "bloom_len": bloom_len,
                "col_idx_off": col_idx_off,
                "col_idx_len": col_idx_len,
                "off_idx_off": off_idx_off,
                "off_idx_len": off_idx_len,
            }
        )

    fw = _ThriftCompactWriter()
    fw.write_i32(1, 1)  # version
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

    fw.write_i64(3, total_rows)
    fw.begin_list_field(4, _ThriftCompactWriter.T_STRUCT, 1)
    fw.begin_list_struct_elem()
    fw.begin_list_field(1, _ThriftCompactWriter.T_STRUCT, len(col_records))
    total_rg_bytes = sum(int(r["total_size"]) for r in col_records)
    for rec in col_records:
        col = rec["col"]
        fw.begin_list_struct_elem()
        fw.write_i64(2, int(rec["data_page_offset"]))
        fw.begin_struct_field(3)  # ColumnMetaData
        fw.write_i32(1, int(col["type"]))
        fw.begin_list_field(2, _ThriftCompactWriter.T_I32, 1)
        fw.write_list_i32_elem(int(col["encoding"]))
        fw.begin_list_field(3, _ThriftCompactWriter.T_BINARY, 1)
        fw.write_list_string_elem(str(col["name"]))
        fw.write_i32(4, 0)  # UNCOMPRESSED
        fw.write_i64(5, total_rows)
        fw.write_i64(6, int(rec["total_size"]))
        fw.write_i64(7, int(rec["total_size"]))
        fw.write_i64(9, int(rec["data_page_offset"]))
        fw.begin_struct_field(12)  # Statistics
        fw.write_i64(3, 0)  # null_count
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
    fw.write_i64(3, total_rows)
    fw.end_struct()

    footer = fw.finish()
    out.extend(footer)
    out.extend(struct.pack("<I", len(footer)))
    out.extend(b"PAR1")
    path.write_bytes(bytes(out))


# ---------------------------------------------------------------------------
# Shared Canonical Materialization Fixture (Built Once per Module)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def canonical_stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = _require_gpu_device()
    base = tmp_path_factory.mktemp("four_store_truth")

    native_db = base / "native.duckdb"
    tzdb_shell_db = base / "companion.db"
    tzdb_path = base / "companion.tzdb"
    pq_snappy = base / "adv_snappy_bloom.parquet"
    pq_uncomp = base / "adv_uncompressed.parquet"
    pq_hive_root = base / "adv_hive"
    pq_bss = base / "adv_bss_pageindex_bloom.parquet"

    # 1. Materialize DuckDB native table + DuckDB CPU reference oracle results.
    cpu_con = duckdb.connect(str(native_db), config={"threads": "2"})
    try:
        cpu_con.execute(f"CREATE TABLE adv_tbl AS {CANONICAL_DATASET_SQL}")
        cpu_con.execute("CHECKPOINT")
        cols = cpu_con.execute("DESCRIBE adv_tbl").fetchall()
        expected = {
            name: cpu_con.execute(sql.format(src="adv_tbl")).fetchall()
            for name, sql in CANONICAL_QUERIES
        }

        # Sanity-check adversarial rows are genuinely present in oracle answers.
        for key in ("f64_gt_10", "f64_ge_10"):
            rids = {r[0] for r in expected[key]}
            assert {5, 11, 2055, 4105, 6205, 8190}.issubset(rids), (
                f"Expected NaN rows in DuckDB CPU oracle for {key}"
            )
        for key in ("f32_gt_10", "f32_ge_10"):
            rids = {r[0] for r in expected[key]}
            assert {0, 7, 2050, 4100, 6200, 8191}.issubset(rids), (
                f"Expected NaN rows in DuckDB CPU oracle for {key}"
            )
        assert len(expected["s_is_null"]) > 0
        assert len(expected["s_eq_empty"]) > 0
        assert len(expected["s_trim_empty"]) > len(expected["s_eq_empty"])

        # 3a. Local Parquet: multi-RG SNAPPY + Bloom filter.
        cpu_con.execute(
            f"COPY adv_tbl TO '{sql_quote_path(pq_snappy)}' "
            f"(FORMAT PARQUET, COMPRESSION 'SNAPPY', ROW_GROUP_SIZE {CANONICAL_RG_SIZE}, "
            "BLOOM_FILTER_FALSE_POSITIVE_RATIO 0.01)"
        )
        # 3b. Local Parquet: multi-RG UNCOMPRESSED.
        cpu_con.execute(
            f"COPY adv_tbl TO '{sql_quote_path(pq_uncomp)}' "
            f"(FORMAT PARQUET, COMPRESSION 'UNCOMPRESSED', ROW_GROUP_SIZE {CANONICAL_RG_SIZE})"
        )
        # 3c. Local Parquet: multi-file + Hive partitioning.
        pq_hive_root.mkdir(parents=True, exist_ok=True)
        for p_idx in range(4):
            p_val = f"p{p_idx}"
            part_dir = pq_hive_root / f"part={p_val}"
            part_dir.mkdir(parents=True, exist_ok=True)
            part_file = part_dir / f"shard_{p_idx}.parquet"
            codec = "SNAPPY" if p_idx % 2 == 0 else "UNCOMPRESSED"
            cpu_con.execute(
                f"COPY (SELECT rid, grp, f32, f64, s, i64, d15, d38, ts FROM adv_tbl WHERE part = '{p_val}') "
                f"TO '{sql_quote_path(part_file)}' (FORMAT PARQUET, COMPRESSION '{codec}', ROW_GROUP_SIZE 1024)"
            )
    finally:
        cpu_con.close()

    # 3d. Pure-Python Thrift Parquet: BYTE_STREAM_SPLIT + PageIndex + Bloom.
    _write_bss_pageindex_bloom_parquet(pq_bss)

    # 2. Build 0-row DuckDB schema shell + companion .tzdb.
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if str(c[2]).upper() == "NO" else "")
        for c in cols
    )
    sh_con = duckdb.connect(str(tzdb_shell_db), config={"threads": "2"})
    try:
        sh_con.execute(f"CREATE TABLE adv_tbl ({col_defs})")
        sh_con.execute("CHECKPOINT")
    finally:
        sh_con.close()

    writer = tenzza.connect(str(native_db), mode="auto", device=device, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM adv_tbl) TO '{sql_quote_path(tzdb_path)}' "
            f"(FORMAT TENZZA, CODEC 'auto', RG_SIZE {CANONICAL_RG_SIZE}, AGG_STATS false, TABLE_NAME 'adv_tbl')"
        )
    finally:
        writer.close()

    return {
        "device": device,
        "base": base,
        "native_db": native_db,
        "tzdb_shell_db": tzdb_shell_db,
        "tzdb_path": tzdb_path,
        "pq_snappy": pq_snappy,
        "pq_uncomp": pq_uncomp,
        "pq_hive_root": pq_hive_root,
        "pq_bss": pq_bss,
        "expected": expected,
    }


# ---------------------------------------------------------------------------
# Backend 1: DuckDB Native Table (GPU vs DuckDB CPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", ["native", "tzdb", "parquet", "vortex"])
def test_wide_varchar_truth(tmp_path: Path, backend: str) -> None:
    """Compare each store to CPU truth, witnessing FSST on both native inputs."""
    from verification.storage.wide_cases import PROBES, wide_source

    device = _require_gpu_device()
    native = tmp_path / "source.db"
    target = tmp_path / f"wide.{backend}"
    source = "wide"
    database = ":memory:"
    with duckdb.connect(str(native), config={"threads": "2"}) as cpu:
        cpu.execute("SET force_compression='fsst'")
        cpu.execute(f"CREATE TABLE wide AS {wide_source()}")
        cpu.execute("CHECKPOINT")
        encoded = cpu.execute("SELECT DISTINCT column_name FROM pragma_storage_info('wide') "
                              "WHERE compression = 'FSST'").fetchall()
        assert {("label",), ("payload",)} <= set(encoded)
        truth = {key: cpu.execute(sql.format(src=source)).fetchall() for key, sql in PROBES.items()}
        if backend == "native":
            database = str(native)
        elif backend == "parquet":
            cpu.execute(f"COPY wide TO '{sql_quote_path(target)}' (FORMAT PARQUET, ROW_GROUP_SIZE 8192)")
            source = f"read_parquet('{sql_quote_path(target)}')"
        elif backend == "vortex":
            vortex = pytest.importorskip("vortex")
            pytest.importorskip("pyarrow")
            table = cpu.execute("SELECT * FROM wide").fetch_arrow_table()
            vortex.io.VortexWriteOptions.default().with_edition("core2025.10.0").write(table, str(target))
            source = f"read_vortex('{sql_quote_path(target)}')"
    if backend == "tzdb":
        database = str(target.with_suffix(".db"))
        with duckdb.connect(database, config={"threads": "2"}) as shell:
            shell.execute(f"CREATE TABLE wide AS {wide_source()} LIMIT 0")
            shell.execute("CHECKPOINT")
        writer = tenzza.connect(str(native), mode="auto", device=device, cpu_threads=2)
        try:
            writer.execute(f"COPY (SELECT * FROM wide) TO '{sql_quote_path(target)}' "
                           "(FORMAT TENZZA, CODEC 'auto', RG_SIZE 8192, AGG_STATS false, TABLE_NAME 'wide')")
        finally:
            writer.close()
    gpu = tenzza.connect(database, mode="gpu", read_only=database != ":memory:", device=device, cpu_threads=2)
    try:
        for key, sql in PROBES.items():
            _execute_and_assert_gpu(gpu, sql.format(src=source), truth[key], f"{backend}/{key}")
            if backend == "tzdb":
                assert read_storage_stats(gpu)["storage_backend"] == "tzdb"
    finally:
        gpu.close()


def test_store_1_duckdb_native_parity_and_gpu(canonical_stores: dict[str, Any]) -> None:
    device = canonical_stores["device"]
    expected = canonical_stores["expected"]
    gpu_con = tenzza.connect(
        str(canonical_stores["native_db"]),
        mode="gpu",
        device=device,
        read_only=True,
        cpu_threads=2,
    )
    try:
        for name, sql in CANONICAL_QUERIES:
            _execute_and_assert_gpu(
                gpu_con,
                sql.format(src="adv_tbl"),
                expected[name],
                f"duckdb_native/{name}",
            )
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# Backend 2: .tzdb Companion GPU & Direct tenzza_scan_tzdb
# ---------------------------------------------------------------------------
def test_store_2_tzdb_companion_and_direct_scan_parity(canonical_stores: dict[str, Any]) -> None:
    device = canonical_stores["device"]
    expected = canonical_stores["expected"]
    tzdb_path = canonical_stores["tzdb_path"]

    # 2a. Companion .tzdb over 0-row shell DB on GPU (0 fallbacks, native_query_executions > 0).
    gpu_con = tenzza.connect(
        str(canonical_stores["tzdb_shell_db"]),
        mode="gpu",
        device=device,
        read_only=True,
        cpu_threads=2,
    )
    try:
        for name, sql in CANONICAL_QUERIES:
            _execute_and_assert_gpu(
                gpu_con,
                sql.format(src="adv_tbl"),
                expected[name],
                f"tzdb_companion/{name}",
            )
        st = read_storage_stats(gpu_con)
        assert st["storage_backend"] == "tzdb", f"Expected storage_backend='tzdb', got {st}"
    finally:
        gpu_con.close()

    # 2b. Direct tenzza_scan_tzdb(...) path (ZoneMap/Bloom pruning parity).
    scan_con = tenzza.connect(":memory:", mode="auto", device=device, cpu_threads=2)
    try:
        src = f"tenzza_scan_tzdb('{sql_quote_path(tzdb_path)}')"
        for name, sql in CANONICAL_QUERIES:
            got = scan_con.execute(sql.format(src=src)).fetchall()
            _assert_bit_identical_rows(got, expected[name], f"tenzza_scan_tzdb/{name}")
    finally:
        scan_con.close()


# ---------------------------------------------------------------------------
# Backend 3: Local Parquet (SNAPPY+Bloom, UNCOMPRESSED, Multi-File Hive,
#            and BYTE_STREAM_SPLIT + PageIndex + Bloom)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["snappy_bloom", "uncompressed", "hive_multifile"])
def test_store_3_parquet_variants_parity_and_gpu(
    canonical_stores: dict[str, Any], variant: str
) -> None:
    device = canonical_stores["device"]
    expected = canonical_stores["expected"]
    if variant == "snappy_bloom":
        src = f"read_parquet('{sql_quote_path(canonical_stores['pq_snappy'])}')"
    elif variant == "uncompressed":
        src = f"read_parquet('{sql_quote_path(canonical_stores['pq_uncomp'])}')"
    else:
        glob_path = canonical_stores["pq_hive_root"] / "part=*" / "*.parquet"
        src = f"read_parquet('{sql_quote_path(glob_path)}', hive_partitioning=true)"

    gpu_con = tenzza.connect(":memory:", mode="gpu", device=device, cpu_threads=2)
    try:
        for name, sql in CANONICAL_QUERIES:
            _execute_and_assert_gpu(
                gpu_con,
                sql.format(src=src),
                expected[name],
                f"parquet_{variant}/{name}",
            )
        if variant == "hive_multifile":
            cpu_con = duckdb.connect(
                str(canonical_stores["native_db"]), read_only=True, config={"threads": "2"}
            )
            try:
                hive_sql_ref = (
                    "SELECT part, COUNT(*), SUM(d15), MIN(ts) FROM adv_tbl "
                    "WHERE part IN ('p1', 'p3') GROUP BY part ORDER BY part"
                )
                hive_sql_pq = (
                    f"SELECT part, COUNT(*), SUM(d15), MIN(ts) FROM {src} "
                    "WHERE part IN ('p1', 'p3') GROUP BY part ORDER BY part"
                )
                exp_hive = cpu_con.execute(hive_sql_ref).fetchall()
            finally:
                cpu_con.close()
            _execute_and_assert_gpu(gpu_con, hive_sql_pq, exp_hive, "parquet_hive/partition_filter")
    finally:
        gpu_con.close()


def test_store_3d_parquet_bss_pageindex_bloom_nan_parity_and_gpu(
    canonical_stores: dict[str, Any],
) -> None:
    device = canonical_stores["device"]
    pq_bss = canonical_stores["pq_bss"]
    pq_src = f"read_parquet('{sql_quote_path(pq_bss)}')"

    cpu_con = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        meta = cpu_con.execute(
            f"SELECT path_in_schema, encodings, bloom_filter_offset FROM parquet_metadata('{sql_quote_path(pq_bss)}')"
        ).fetchall()
        enc_map = {row[0]: row[1] for row in meta}
        bloom_map = {row[0]: row[2] for row in meta}
        assert "BYTE_STREAM_SPLIT" in str(enc_map.get("f32", "")), f"Expected BSS for f32: {meta}"
        assert "BYTE_STREAM_SPLIT" in str(enc_map.get("f64", "")), f"Expected BSS for f64: {meta}"
        assert bloom_map.get("rid") is not None, f"Expected Bloom filter for rid: {meta}"

        bss_queries = (
            ("f64_gt_10", f"SELECT rid, f64 FROM {pq_src} WHERE f64 > 10.0 ORDER BY rid"),
            ("f64_ge_10", f"SELECT rid, f64 FROM {pq_src} WHERE f64 >= 10.0 ORDER BY rid"),
            ("f64_ne_1", f"SELECT rid, f64 FROM {pq_src} WHERE f64 != 1.0 ORDER BY rid LIMIT 100"),
            ("f64_lt_0", f"SELECT rid, f64 FROM {pq_src} WHERE f64 < 0.0 ORDER BY rid"),
            ("f32_gt_10", f"SELECT rid, f32 FROM {pq_src} WHERE f32 > 10.0 ORDER BY rid"),
            ("f32_ge_10", f"SELECT rid, f32 FROM {pq_src} WHERE f32 >= 10.0 ORDER BY rid"),
            ("f32_ne_1", f"SELECT rid, f32 FROM {pq_src} WHERE f32 != 1.0 ORDER BY rid LIMIT 100"),
            ("f32_lt_0", f"SELECT rid, f32 FROM {pq_src} WHERE f32 < 0.0 ORDER BY rid"),
            ("rid_bloom_hit", f"SELECT rid, f64 FROM {pq_src} WHERE rid = 1540 ORDER BY rid"),
            ("rid_bloom_miss", f"SELECT rid, f64 FROM {pq_src} WHERE rid = 999999 ORDER BY rid"),
            (
                "order_limit",
                f"SELECT rid, f64, f32 FROM {pq_src} ORDER BY f64 DESC, rid ASC LIMIT 30",
            ),
            (
                "count_distinct",
                f"SELECT COUNT(*), COUNT(DISTINCT f64), COUNT(DISTINCT f32) FROM {pq_src}",
            ),
        )
        expected = {name: cpu_con.execute(sql).fetchall() for name, sql in bss_queries}
        # Confirm NaN rows across first/middle/final pages survive >, >=, != in CPU oracle.
        for key in ("f64_gt_10", "f64_ge_10", "f32_gt_10", "f32_ge_10"):
            rids = {r[0] for r in expected[key]}
            assert {0, 600, 1100, 2047}.issubset(rids), f"Missing NaN page rows in {key}"
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(":memory:", mode="gpu", device=device, cpu_threads=2)
    try:
        for name, sql in bss_queries:
            _execute_and_assert_gpu(gpu_con, sql, expected[name], f"parquet_bss_pageindex/{name}")
    finally:
        gpu_con.close()


def test_store_3e_parquet_virtual_column_filter_auto_fallback(
    canonical_stores: dict[str, Any],
) -> None:
    """Pushed virtual-column table filter (file_row_number) must cleanly fall back in mode='auto'."""
    device = canonical_stores["device"]
    pq_src = f"read_parquet('{sql_quote_path(canonical_stores['pq_snappy'])}')"
    sql = f"SELECT rid, f64 FROM {pq_src} WHERE file_row_number > 10 ORDER BY rid LIMIT 20"

    cpu_con = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        expected = cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()
    assert len(expected) == 20

    auto_con = tenzza.connect(":memory:", mode="auto", device=device, cpu_threads=2)
    try:
        got = auto_con.execute(sql).fetchall()
    finally:
        auto_con.close()
    _assert_bit_identical_rows(got, expected, "parquet_virtual_filter_auto/file_row_number_gt_10")


# ---------------------------------------------------------------------------
# Backend 4: Vortex (`read_vortex` Golden Fixture + Dynamic Writer When Installed)
# ---------------------------------------------------------------------------
def _load_vortex_fixture_module():
    fixture_py = PROJECT_ROOT / "tests" / "fixtures" / "generate_vortex_fixture.py"
    spec = importlib.util.spec_from_file_location("four_store_vortex_fixture", fixture_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_store_4a_vortex_golden_fixture_parity_and_gpu(canonical_stores: dict[str, Any]) -> None:
    device = canonical_stores["device"]
    mod = _load_vortex_fixture_module()
    fixture_path = mod.FIXTURE_PATH
    assert fixture_path.is_file(), f"Missing checked-in Vortex fixture: {fixture_path}"

    # Materialize the exact official Vortex rows into a DuckDB CPU oracle table via
    # fast batched VALUES (avoids slow row-by-row DuckDB Python executemany).
    cpu_con = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        col_defs = ", ".join(f"{name} {dtype}" for name, dtype in mod.COLUMN_SPEC)
        cpu_con.execute(f"CREATE TABLE vtx_oracle ({col_defs})")
        expected_rows = mod.build_expected_rows(mod.ROW_COUNT)

        def _sql_lit(v: Any) -> str:
            if v is None:
                return "NULL"
            if isinstance(v, bool):
                return "TRUE" if v else "FALSE"
            if isinstance(v, (int, float)):
                return repr(v)
            return "'" + str(v).replace("'", "''") + "'"

        batch_size = 512
        for start in range(0, len(expected_rows), batch_size):
            chunk = expected_rows[start : start + batch_size]
            values_sql = ", ".join(
                "(" + ", ".join(_sql_lit(cell) for cell in row) + ")" for row in chunk
            )
            cpu_con.execute(f"INSERT INTO vtx_oracle VALUES {values_sql}")
        vtx_queries = (
            ("metric_gt_10", "SELECT row_id, metric FROM {src} WHERE metric > 10.0 ORDER BY row_id NULLS LAST, metric LIMIT 120"),
            ("metric_ge_10", "SELECT row_id, metric FROM {src} WHERE metric >= 10.0 ORDER BY row_id NULLS LAST, metric LIMIT 120"),
            ("metric_ne_1", "SELECT COUNT(*), COUNT(metric) FROM {src} WHERE metric != 1.0"),
            ("metric_lt_0", "SELECT row_id, metric FROM {src} WHERE metric < 0.0 ORDER BY row_id NULLS LAST, metric LIMIT 120"),
            ("url_is_null", "SELECT COUNT(*), MIN(bucket_id), MAX(bucket_id) FROM {src} WHERE url IS NULL"),
            ("url_eq_empty", "SELECT COUNT(*), MIN(bucket_id), MAX(bucket_id) FROM {src} WHERE url = ''"),
            ("url_trim_empty", "SELECT COUNT(*) FROM {src} WHERE TRIM(url) = ''"),
            (
                "group_by_bucket",
                "SELECT bucket_id, COUNT(*) AS c, SUM(const_code) AS sc, MIN(row_id) AS mr FROM {src} GROUP BY bucket_id ORDER BY bucket_id LIMIT 30",
            ),
            (
                "group_by_tag_empty_null",
                "SELECT tag, COUNT(*) AS c FROM {src} GROUP BY tag ORDER BY tag NULLS FIRST",
            ),
            (
                "count_distinct",
                "SELECT COUNT(DISTINCT tag), COUNT(DISTINCT bucket_id), COUNT(DISTINCT row_id) FROM {src}",
            ),
        )
        expected = {
            name: cpu_con.execute(sql.format(src="vtx_oracle")).fetchall()
            for name, sql in vtx_queries
        }
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(":memory:", mode="gpu", device=device, cpu_threads=2)
    try:
        v_src = f"read_vortex('{sql_quote_path(fixture_path)}')"
        for name, sql in vtx_queries:
            _execute_and_assert_gpu(
                gpu_con,
                sql.format(src=v_src),
                expected[name],
                f"vortex_golden/{name}",
            )
        st = read_storage_stats(gpu_con)
        assert st["storage_backend"] == "vortex", f"Expected storage_backend='vortex', got {st}"
    finally:
        gpu_con.close()


def test_store_4b_vortex_dynamic_canonical_dataset_when_available(
    canonical_stores: dict[str, Any], tmp_path: Path
) -> None:
    """When `vortex` + `pyarrow` are installed in `.venv`, write the canonical
    adversarial dataset dynamically to `.vortex` (failing explicitly on any
    writer error) and assert GPU parity across all Vortex-supported columns.
    """
    if importlib.util.find_spec("vortex") is None:
        pytest.skip("Optional `vortex` Python package not installed in `.venv`")

    import pyarrow as pa
    import vortex

    device = canonical_stores["device"]
    cpu_con = duckdb.connect(
        str(canonical_stores["native_db"]), read_only=True, config={"threads": "2"}
    )
    try:
        rows = cpu_con.execute(
            "SELECT rid, grp, f32, f64, s, i64 FROM adv_tbl ORDER BY rid"
        ).fetchall()
    finally:
        cpu_con.close()

    table = pa.table(
        {
            "rid": pa.array([r[0] for r in rows], type=pa.int64()),
            "grp": pa.array([r[1] for r in rows], type=pa.int32()),
            "f32": pa.array([r[2] for r in rows], type=pa.float32()),
            "f64": pa.array([r[3] for r in rows], type=pa.float64()),
            "s": pa.array([r[4] for r in rows], type=pa.string()),
            "i64": pa.array([r[5] for r in rows], type=pa.int64()),
        }
    )
    vortex_path = tmp_path / "canonical_adv.vortex"
    opts = vortex.io.VortexWriteOptions.default().with_edition("core2025.10.0")
    opts.write(table, str(vortex_path))
    assert vortex_path.is_file() and vortex_path.stat().st_size > 16

    dyn_queries = (
        ("f64_gt_10", "SELECT rid, f64 FROM {src} WHERE f64 > 10.0 ORDER BY rid"),
        ("f64_ge_10", "SELECT rid, f64 FROM {src} WHERE f64 >= 10.0 ORDER BY rid"),
        ("f64_ne_1", "SELECT rid, f64 FROM {src} WHERE f64 != 1.0 ORDER BY rid LIMIT 120"),
        ("f64_lt_0", "SELECT rid, f64 FROM {src} WHERE f64 < 0.0 ORDER BY rid"),
        ("s_is_null", "SELECT rid, s FROM {src} WHERE s IS NULL ORDER BY rid"),
        ("s_eq_empty", "SELECT rid, s FROM {src} WHERE s = '' ORDER BY rid"),
        ("s_trim_empty", "SELECT rid, s FROM {src} WHERE TRIM(s) = '' ORDER BY rid"),
        ("group_by_grp", "SELECT grp, COUNT(*), MIN(i64), MAX(i64) FROM {src} GROUP BY grp ORDER BY grp"),
        ("order_limit", "SELECT rid, f64 FROM {src} ORDER BY f64 DESC NULLS LAST, rid ASC LIMIT 50"),
        ("count_distinct", "SELECT COUNT(DISTINCT s), COUNT(DISTINCT grp), COUNT(DISTINCT f64) FROM {src}"),
    )
    cpu_con = duckdb.connect(
        str(canonical_stores["native_db"]), read_only=True, config={"threads": "2"}
    )
    try:
        expected = {name: cpu_con.execute(sql.format(src="adv_tbl")).fetchall() for name, sql in dyn_queries}
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(":memory:", mode="gpu", device=device, cpu_threads=2)
    try:
        v_src = f"read_vortex('{sql_quote_path(vortex_path)}')"
        for name, sql in dyn_queries:
            _execute_and_assert_gpu(gpu_con, sql.format(src=v_src), expected[name], f"vortex_dyn/{name}")
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# Transactional DML & Companion Visibility Lifecycle Test
# ---------------------------------------------------------------------------
def test_transactional_dml_and_companion_visibility_lifecycle(tmp_path: Path) -> None:
    """Verify DuckDB + `.tzdb` companion visibility across the full DML lifecycle:
      S0 (warm GPU cache)
      -> Uncommitted same-row-count UPDATE (scan, agg, rowid semi-join)
      -> Uncommitted balanced DELETE + INSERT preserving exact row count
      -> ROLLBACK (restores S0)
      -> COMMIT + CHECKPOINT + reopen (persists committed mutations)
    """
    device = _require_gpu_device()
    gpu_db = tmp_path / "tx_lifecycle_gpu.db"
    cpu_db = tmp_path / "tx_lifecycle_cpu.db"
    tzdb_path = tmp_path / "tx_lifecycle_gpu.tzdb"

    init_sql = """
        CREATE TABLE fact AS
        SELECT
            i::BIGINT AS rid,
            CAST(i % 256 AS BIGINT) AS k,
            CAST((i % 100) + 1 AS BIGINT) AS val,
            ('s0_payload_' || CAST(i AS VARCHAR)) AS payload
        FROM range(0, 8192) t(i);

        CREATE TABLE dim_keys AS
        SELECT CAST(i * 8 AS BIGINT) AS k
        FROM range(0, 32) t(i);
    """
    for db_file in (gpu_db, cpu_db):
        init_con = duckdb.connect(str(db_file), config={"threads": "2"})
        try:
            init_con.execute(init_sql)
            init_con.execute("CHECKPOINT")
        finally:
            init_con.close()

    # Build companion .tzdb matching S0 committed state.
    w = tenzza.connect(str(gpu_db), mode="auto", device=device, cpu_threads=2)
    try:
        w.execute(
            f"COPY (SELECT * FROM fact) TO '{sql_quote_path(tzdb_path)}' "
            "(FORMAT TENZZA, CODEC 'auto', RG_SIZE 2048, AGG_STATS false, TABLE_NAME 'fact')"
        )
    finally:
        w.close()

    probe_queries = (
        (
            "scan",
            "SELECT rid, k, val, payload FROM fact WHERE rid IN (0, 8, 16, 24, 32, 2048, 4096, 6144, 90001, 90002, 90003) ORDER BY rid",
        ),
        (
            "agg",
            "SELECT CAST(k % 8 AS BIGINT) AS bkt, COUNT(*) AS cnt, SUM(val) AS sval, MIN(payload) AS min_p, MAX(payload) AS max_p FROM fact GROUP BY 1 ORDER BY 1",
        ),
        (
            "rowid_semi_join",
            "SELECT rid, k, val, payload FROM fact WHERE k IN (SELECT k FROM dim_keys) ORDER BY rid",
        ),
    )

    def _assert_all_probes(gcon: Any, ccon: Any, phase: str) -> dict[str, list[tuple[Any, ...]]]:
        results: dict[str, list[tuple[Any, ...]]] = {}
        for pname, psql in probe_queries:
            exp = ccon.execute(psql).fetchall()
            got = gcon.execute(psql).fetchall()
            _assert_bit_identical_rows(got, exp, f"tx_lifecycle/{phase}/{pname}")
            results[pname] = got
        return results

    gpu_con = tenzza.connect(str(gpu_db), mode="gpu", device=device, cpu_threads=2)
    cpu_con = duckdb.connect(str(cpu_db), config={"threads": "2"})
    try:
        # 0. Baseline S0: warm GPU cache over companion .tzdb and prove GPU execution.
        before_st = read_status(gpu_con)
        s0_res = _assert_all_probes(gpu_con, cpu_con, "s0_baseline")
        after_st = read_status(gpu_con)
        assert int(after_st["native_query_executions"]) > int(before_st["native_query_executions"])
        assert int(after_st["cpu_fallback_executions"]) == int(before_st["cpu_fallback_executions"])

        # 1. Uncommitted UPDATE (same exact row count, mutated payload + val).
        gpu_con.execute("BEGIN TRANSACTION")
        cpu_con.execute("BEGIN TRANSACTION")
        upd_sql = (
            "UPDATE fact SET payload = 'uncommitted_upd_' || CAST(rid AS VARCHAR), val = val + 500 "
            "WHERE rid IN (0, 8, 16, 2048, 4096, 6144)"
        )
        gpu_con.execute(upd_sql)
        cpu_con.execute(upd_sql)
        upd_res = _assert_all_probes(gpu_con, cpu_con, "uncommitted_update")
        assert upd_res["scan"][0][3] == "uncommitted_upd_0"
        assert upd_res["rowid_semi_join"][0][3] == "uncommitted_upd_0"

        # 2. Uncommitted balanced DELETE + INSERT (preserves exact row count = 8192!).
        dml_steps = (
            "DELETE FROM fact WHERE rid IN (24, 32, 40)",
            "INSERT INTO fact VALUES "
            "(90001, 24, 9001, 'uncommitted_ins_24'), "
            "(90002, 32, 9002, 'uncommitted_ins_32'), "
            "(90003, 40, 9003, 'uncommitted_ins_40')",
        )
        for stmt in dml_steps:
            gpu_con.execute(stmt)
            cpu_con.execute(stmt)
        assert gpu_con.execute("SELECT COUNT(*) FROM fact").fetchone() == (8192,)
        di_res = _assert_all_probes(gpu_con, cpu_con, "uncommitted_delete_insert")
        semi_rids = {r[0] for r in di_res["rowid_semi_join"]}
        assert {90001, 90002, 90003}.issubset(semi_rids)
        assert {24, 32, 40}.isdisjoint(semi_rids)

        # 3. ROLLBACK restores exact S0 baseline across scan, agg, and rowid semi-join.
        gpu_con.execute("ROLLBACK")
        cpu_con.execute("ROLLBACK")
        rb_res = _assert_all_probes(gpu_con, cpu_con, "post_rollback")
        for pname in ("scan", "agg", "rowid_semi_join"):
            _assert_bit_identical_rows(rb_res[pname], s0_res[pname], f"rollback_eq_s0/{pname}")

        # 4. COMMIT + CHECKPOINT + close & reopen must expose committed state.
        gpu_con.execute("BEGIN TRANSACTION")
        cpu_con.execute("BEGIN TRANSACTION")
        commit_stmts = (
            "UPDATE fact SET payload = 'committed_upd_' || CAST(rid AS VARCHAR), val = val + 999 "
            "WHERE rid IN (0, 8, 2048)",
            "DELETE FROM fact WHERE rid IN (16, 24)",
            "INSERT INTO fact VALUES "
            "(90001, 16, 8001, 'committed_ins_16'), "
            "(90002, 24, 8002, 'committed_ins_24')",
            "COMMIT",
            "CHECKPOINT",
        )
        for stmt in commit_stmts:
            gpu_con.execute(stmt)
            cpu_con.execute(stmt)
    finally:
        gpu_con.close()
        cpu_con.close()

    # Reopen fresh connections and verify committed state is visible (not stale .tzdb).
    gpu_reopen = tenzza.connect(str(gpu_db), mode="gpu", device=device, cpu_threads=2)
    cpu_reopen = duckdb.connect(str(cpu_db), config={"threads": "2"})
    try:
        reopen_res = _assert_all_probes(gpu_reopen, cpu_reopen, "post_commit_checkpoint_reopen")
        assert reopen_res["scan"][0][3] == "committed_upd_0"
        reopen_semi_rids = {r[0] for r in reopen_res["rowid_semi_join"]}
        assert {90001, 90002}.issubset(reopen_semi_rids)
        assert {16, 24}.isdisjoint(reopen_semi_rids)
    finally:
        gpu_reopen.close()
        cpu_reopen.close()
