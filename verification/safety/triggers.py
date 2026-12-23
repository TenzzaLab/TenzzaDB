# SPDX-License-Identifier: Apache-2.0
"""Targeted GPU hazard trigger fixtures and isolated worker runner.

Each trigger builds deterministic fixtures outside Compute Sanitizer (CPU DuckDB
with inline ``config={"threads": "2"}``), computes exact DuckDB CPU oracle
answers, and executes the target SQL queries in ``mode="gpu", required=True``
inside the instrumented subprocess so Compute Sanitizer verifies the exact
production GPU kernels with positive native execution witnesses and zero silent
CPU fallback.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import sys
import time
from typing import Any

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.safety import wave  # noqa: E402
from verification.core.compare import compare  # noqa: E402
from verification.core.gpu_probe import is_gpu_device, resolve_device  # noqa: E402
from verification.core.oracle import (  # noqa: E402
    answer,
    read_status,
    scoped_env,
    sql_quote_path,
)

REQUIRED_MANIFEST_PATH = Path(__file__).resolve().parent / "required.json"


@dataclass(frozen=True)
class TriggerSpec:
    """Declarative metadata for one GPU hazard sentinel trigger."""

    id: str
    category: str
    description: str
    min_native_executions: int
    must_execute_on_gpu: bool = True
    required_variants_any: tuple[str, ...] = ()


def load_required_manifest(path: Path | None = None) -> dict[str, Any]:
    """Load and validate verification/safety/required.json."""
    target = Path(path) if path is not None else REQUIRED_MANIFEST_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    if int(data.get("schema_version", 0)) < 1:
        raise ValueError(f"Invalid required.json schema_version in {target}")
    triggers = data.get("triggers")
    if not isinstance(triggers, list) or not triggers:
        raise ValueError(f"required.json must declare at least one trigger: {target}")
    return data


def _build_trigger_specs() -> dict[str, TriggerSpec]:
    manifest = load_required_manifest()
    specs: dict[str, TriggerSpec] = {}
    for entry in manifest["triggers"]:
        spec = TriggerSpec(
            id=str(entry["id"]),
            category=str(entry.get("category", "")),
            description=str(entry.get("description", "")),
            min_native_executions=int(entry.get("min_native_executions", 1)),
            must_execute_on_gpu=bool(entry.get("must_execute_on_gpu", True)),
            required_variants_any=tuple(entry.get("required_variants_any", ())),
        )
        specs[spec.id] = spec
    return specs


TRIGGER_SPECS: dict[str, TriggerSpec] = _build_trigger_specs()


class _ThriftCompactWriter:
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
        raw = text.encode("utf-8")
        self.buf.extend(self._varint(len(raw)))
        self.buf.extend(raw)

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


def _write_bss_parquet(path: Path, n_rows: int = 2048) -> None:
    """Write a valid single-row-group Parquet file with FLOAT/DOUBLE BYTE_STREAM_SPLIT."""
    k_vals = [i for i in range(n_rows)]
    f32_vals = [float((i % 251) * 0.25 - 20.0) for i in range(n_rows)]
    f64_vals = [float((i % 509) * 0.125 - 30.0) for i in range(n_rows)]
    columns_spec = [
        {
            "name": "k", "type": 2, "encoding": 0, "num_values": n_rows,
            "payload": struct.pack(f"<{n_rows}q", *k_vals),
            "rg_min": struct.pack("<q", min(k_vals)), "rg_max": struct.pack("<q", max(k_vals)),
        },
        {
            "name": "f32_v", "type": 4, "encoding": 9, "num_values": n_rows,
            "payload": _encode_byte_stream_split(struct.pack(f"<{n_rows}f", *f32_vals), 4),
            "rg_min": struct.pack("<f", min(f32_vals)), "rg_max": struct.pack("<f", max(f32_vals)),
        },
        {
            "name": "f64_v", "type": 5, "encoding": 9, "num_values": n_rows,
            "payload": _encode_byte_stream_split(struct.pack(f"<{n_rows}d", *f64_vals), 8),
            "rg_min": struct.pack("<d", min(f64_vals)), "rg_max": struct.pack("<d", max(f64_vals)),
        },
    ]
    out = bytearray(b"PAR1")
    col_records = []
    for col in columns_spec:
        col_start = len(out)
        payload = col["payload"]
        ph = _ThriftCompactWriter()
        ph.write_i32(1, 0)
        ph.write_i32(2, len(payload))
        ph.write_i32(3, len(payload))
        ph.begin_struct_field(5)
        ph.write_i32(1, n_rows)
        ph.write_i32(2, int(col["encoding"]))
        ph.write_i32(3, 3)
        ph.write_i32(4, 3)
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
        fw.write_i32(3, 0)
        fw.write_string(4, str(col["name"]))
        fw.end_struct()
    fw.write_i64(3, n_rows)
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
        fw.write_i32(4, 0)
        fw.write_i64(5, n_rows)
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
    fw.write_i64(3, n_rows)
    fw.end_struct()
    footer = fw.finish()
    out.extend(footer)
    out.extend(struct.pack("<I", len(footer)))
    out.extend(b"PAR1")
    path.write_bytes(bytes(out))


def _q(
    name: str,
    sql: str,
    *,
    ordered: bool = False,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {"name": name, "sql": sql, "ordered": bool(ordered), "env": dict(env or {})}


def _prep_fast_pairs_join_race(tdir: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    db_path = tdir / "fast_pairs.db"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE dim_1to1 AS
            SELECT i::BIGINT AS id, i::BIGINT AS k, (i * 7 + 3)::BIGINT AS bval
            FROM range(1024) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE dim_1ton AS
            SELECT i::BIGINT AS id, ((i // 2) * 2)::BIGINT AS k, (i * 11 - 5)::BIGINT AS bval
            FROM range(2048) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE dim_skew AS
            SELECT i::BIGINT AS id,
                   CASE
                       WHEN i < 16 THEN 0::BIGINT
                       WHEN i < 140 THEN ((i - 16) // 4 + 1)::BIGINT
                       ELSE (i - 100)::BIGINT
                   END AS k,
                   (i * 5 + 1)::BIGINT AS bval
            FROM range(2048) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE probe_t AS
            SELECT i::BIGINT AS id,
                   (i % 1024)::BIGINT AS k1,
                   (i % 2048)::BIGINT AS k2,
                   CASE
                       WHEN i % 16 = 0 THEN 0::BIGINT
                       WHEN i % 4 = 0 THEN ((i % 31) + 1)::BIGINT
                       ELSE ((i % 1500) + 100)::BIGINT
                   END AS k3,
                   ((i % 257) - 128)::BIGINT AS pval
            FROM range(4096) t(i)
            """
        )
        wave.join_tables(con)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        _q(
            "fast_pairs_1to1_bt_eq_st",
            "SELECT a.id, b.id, a.pval + b.bval FROM probe_t a INNER JOIN dim_1to1 b ON a.k1 = b.k",
        ),
        _q(
            "fast_pairs_1ton_bt_eq_st",
            "SELECT a.id, b.id, a.pval + b.bval FROM probe_t a INNER JOIN dim_1ton b ON a.k2 = b.k",
        ),
        _q(
            "fast_pairs_left_1ton_skew",
            "SELECT a.id, b.id, a.pval, b.bval FROM probe_t a LEFT JOIN dim_skew b ON a.k3 = b.k",
        ),
    ]
    return db_path, db_path, queries


def _prep_tzdb_varchar_decode_race(tdir: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    ref_db = tdir / "events_ref.db"
    shell_db = tdir / "events.db"
    tzdb_path = tdir / "events.tzdb"
    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE events (
                id BIGINT NOT NULL,
                grp INTEGER NOT NULL,
                metric BIGINT NOT NULL,
                cat_dict VARCHAR NOT NULL,
                url_bytesplit VARCHAR NOT NULL,
                note VARCHAR,
                compact_key VARCHAR NOT NULL,
                token VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO events
            SELECT
                i::BIGINT AS id,
                CAST(i % 64 AS INTEGER) AS grp,
                CAST((i % 997) - 400 AS BIGINT) AS metric,
                CASE WHEN i % 7 = 0 THEN '' ELSE 'cat-' || CAST(i % 48 AS VARCHAR) END AS cat_dict,
                'https://svc' || CAST(i % 25 AS VARCHAR) || '.example.org/p/'
                    || CAST(i % 3500 AS VARCHAR)
                    || CASE WHEN i % 17 = 0 THEN '?tag=alpha' ELSE '?tag=beta' END AS url_bytesplit,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 11 = 0 THEN ''
                    ELSE 'utf8-note-' || CAST(i % 180 AS VARCHAR)
                END AS note,
                {wave.COMPACT_VALUE} AS compact_key,
                {wave.FSST_VALUE} AS token
            FROM range({wave.COMPACT_ROWS}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE events").fetchall()
    finally:
        con.close()

    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
    )
    shell = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        shell.execute(f"CREATE TABLE events ({col_defs})")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()

    writer = tenzza.connect(str(ref_db), mode="auto", device="cpu", cpu_threads=2)
    try:
        row = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'events', 'SELECT * FROM events', 'auto')",
            [str(tzdb_path)],
        ).fetchone()
        if not row or int(row[0]) != wave.COMPACT_ROWS:
            raise RuntimeError(f"tenzza_write_tzdb returned unexpected row count: {row}")
    finally:
        writer.close()

    queries = [
        _q(
            "tzdb_fc_dict_grouped",
            "SELECT cat_dict, COUNT(*), SUM(metric) FROM events GROUP BY cat_dict",
        ),
        _q(
            "tzdb_bytesplit_topn",
            "SELECT url_bytesplit, COUNT(*) AS c, MIN(metric), MAX(metric) "
            "FROM events WHERE note IS NOT NULL GROUP BY url_bytesplit "
            "ORDER BY c DESC, url_bytesplit ASC LIMIT 32",
            ordered=True,
        ),
        _q(
            "tzdb_nullable_varchar_filter",
            "SELECT COUNT(*), COUNT(note), SUM(LENGTH(url_bytesplit)) "
            "FROM events WHERE cat_dict <> '' AND url_bytesplit LIKE '%alpha%'",
        ),
    ]
    return ref_db, shell_db, queries


def _prep_preagg_inline128_race(tdir: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    db_path = tdir / "inline128.db"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE k128_t AS
            SELECT
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE (((i % 24) * 1000000000003) + ((i // 24) % 4))::BIGINT
                END AS k0,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    ELSE (((i % 16) * 2000000000033) + ((i // 16) % 3))::BIGINT
                END AS k1,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    ELSE ((i % 1009) - 500)::BIGINT
                END AS v,
                CAST((i % 331) * 0.125 AS DOUBLE) AS f
            FROM range(65536) t(i)
            """
        )
        wave.agg_tables(con)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        _q(
            "a4_smem_preagg_inline128",
            "SELECT k0, k1, COUNT(*), COUNT(v), SUM(v), MIN(v), MAX(v) "
            "FROM k128_t GROUP BY k0, k1",
            env={"TENZZA_FORCE_VARIANT": "agg.a4_global_hash"},
        ),
        _q(
            "e5_lookup_smem128",
            "SELECT k0, k1, COUNT(*), SUM(v), SUM(f), MIN(v), MAX(v) "
            "FROM k128_t WHERE v IS NOT NULL GROUP BY k0, k1",
            env={"TENZZA_E5_FUSED_AGG_MIN_ROWS": "1024"},
        ),
    ]
    return db_path, db_path, queries


def _prep_e5_dogqc_refill_and_dec128(tdir: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    db_path = tdir / "e5_dec128.db"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE dec128_t AS
            SELECT
                i::BIGINT AS id,
                CAST(i % 16 AS INTEGER) AS grp,
                CAST(i AS INTEGER) AS sel_rank,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    ELSE CAST(((i % 10000) - 5000) * 1.1234 AS DECIMAL(18, 4))
                END AS a,
                CAST(((i % 2000) - 1000) * 0.75 AS DECIMAL(18, 2)) AS b
            FROM range(16384) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    e5_env = {"TENZZA_E5_FUSED_AGG_MIN_ROWS": "1024"}
    queries: list[dict[str, Any]] = []
    for tag, cutoff in (
        ("surv_0", 0),
        ("surv_low", 19),
        ("surv_191", 191),
        ("surv_192", 192),
        ("surv_193", 193),
        ("surv_high", 14000),
    ):
        queries.append(
            _q(
                f"e5_dogqc_grouped_{tag}",
                f"SELECT grp, COUNT(*), SUM(a * b), MIN(a * b), MAX(a * b) "
                f"FROM dec128_t WHERE sel_rank < {cutoff} GROUP BY grp",
                env=e5_env,
            )
        )
    queries.append(
        _q(
            "e5_dogqc_ungrouped_193",
            "SELECT COUNT(*), SUM(a * b), MIN(a * b), MAX(a * b) "
            "FROM dec128_t WHERE sel_rank < 193",
            env=e5_env,
        )
    )
    return db_path, db_path, queries


def _prep_e5_mode_f0_and_sip_bloom(tdir: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    db_path = tdir / "f0_sip_star.db"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE fact_star AS
            SELECT
                i::BIGINT AS id,
                (i % 1024)::BIGINT AS d1_key,
                CASE WHEN i % 8 = 0 THEN 0::BIGINT ELSE ((i % 64) + 1)::BIGINT END AS d2_key,
                CAST(i % 12 AS INTEGER) AS flag,
                CAST(i % 50 AS INTEGER) AS code,
                CAST((i % 997) - 200 AS BIGINT) AS amount
            FROM range(32768) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE dim_sel AS
            SELECT
                i::BIGINT AS k,
                CAST(i % 8 AS INTEGER) AS cat,
                CASE WHEN i < 64 THEN 1 ELSE 0 END AS keep_flag
            FROM range(1024) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE dim_skew_m AS
            SELECT
                CASE
                    WHEN i < 8 THEN 0::BIGINT
                    ELSE (((i - 8) % 64) + 1)::BIGINT
                END AS k,
                CAST(i % 6 AS INTEGER) AS bucket,
                CAST((i % 9) + 1 AS BIGINT) AS weight
            FROM range(256) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    e5_env = {"TENZZA_E5_FUSED_AGG_MIN_ROWS": "1024"}
    queries = [
        _q(
            "e5_mode_f0_in_bits_filter",
            "SELECT id, amount FROM fact_star "
            "WHERE code IN (1, 3, 7, 11, 19, 23, 31, 41) "
            "AND (flag = 2 OR flag = 5 OR amount > 500) "
            "AND d1_key BETWEEN 10 AND 600",
            env=e5_env,
        ),
        _q(
            "sip_bloom_starjoin_zeromat_grouped_1ton",
            "SELECT d1.cat, d2.bucket, COUNT(*), SUM(f.amount * d2.weight) "
            "FROM fact_star f "
            "INNER JOIN dim_sel d1 ON f.d1_key = d1.k "
            "INNER JOIN dim_skew_m d2 ON f.d2_key = d2.k "
            "WHERE d1.keep_flag = 1 AND f.flag IN (0, 2, 4, 6, 8) "
            "GROUP BY d1.cat, d2.bucket",
            env=e5_env,
        ),
        _q(
            "sip_bloom_starjoin_zeromat_ungrouped_1ton",
            "SELECT COUNT(*), SUM(f.amount + d2.weight), MIN(f.amount), MAX(f.amount) "
            "FROM fact_star f "
            "INNER JOIN dim_sel d1 ON f.d1_key = d1.k "
            "INNER JOIN dim_skew_m d2 ON f.d2_key = d2.k "
            "WHERE d1.keep_flag = 1",
            env=e5_env,
        ),
    ]
    return db_path, db_path, queries


def _prep_sort_window_topn_setop_parquet(tdir: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    db_path = tdir / "general_ops.db"
    pq_v1 = tdir / "pq_v1.parquet"
    pq_v2 = tdir / "pq_v2.parquet"
    pq_bss = tdir / "pq_bss.parquet"

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE str_left AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 9 = 0 THEN ''
                    ELSE 'sh_' || CAST(i % 64 AS VARCHAR)
                END AS s_short,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 11 = 0 THEN ''
                    ELSE 'shared_prefix_long_val_' || CAST(i % 128 AS VARCHAR)
                END AS s_long
            FROM range(4096) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE str_right AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i % 13 = 0 THEN ''
                    ELSE 'shared_prefix_long_val_' || CAST((i * 3) % 128 AS VARCHAR)
                END AS s_long
            FROM range(512) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE win_t AS
            SELECT
                i::BIGINT AS id,
                CAST(i % 32 AS INTEGER) AS grp,
                CAST(((i * 37) % 1009) - 250 AS BIGINT) AS val
            FROM range(4096) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE set_a AS
            SELECT
                (i % 1500)::BIGINT AS k,
                CASE WHEN i % 7 = 0 THEN '' ELSE 'st_' || CAST(i % 90 AS VARCHAR) END AS s_short
            FROM range(2048) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE set_b AS
            SELECT
                ((i * 2) % 1500)::BIGINT AS k,
                CASE WHEN i % 7 = 0 THEN '' ELSE 'st_' || CAST((i * 2) % 90 AS VARCHAR) END AS s_short
            FROM range(2048) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE point_t AS
            SELECT
                i::BIGINT AS id,
                CAST(i % 64 AS INTEGER) AS grp,
                CAST(i * 13 - 7 AS BIGINT) AS val,
                'payload_row_' || CAST(i AS VARCHAR) || '_suffix' AS payload
            FROM range(16384) t(i)
            """
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    i::INTEGER AS id,
                    (i * 1000003)::BIGINT AS big_v,
                    CASE WHEN i % 5 = 0 THEN NULL ELSE (i * 0.25)::FLOAT END AS f32_v,
                    CASE WHEN i % 7 = 0 THEN NULL ELSE (i * 0.125 - 100.0)::DOUBLE END AS f64_v,
                    CASE WHEN i % 6 = 0 THEN NULL ELSE CAST(i - 2000 AS DECIMAL(18, 2)) END AS dec64_v,
                    CASE WHEN i % 4 = 0 THEN NULL ELSE 'cat_' || (i % 19)::VARCHAR END AS dict_str
                FROM range(4096) t(i)
            ) TO '{sql_quote_path(pq_v1)}' (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                PARQUET_VERSION V1,
                ROW_GROUP_SIZE 2048
            )
            """
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    i::INTEGER AS id,
                    (i * 1000003)::BIGINT AS big_v,
                    CASE WHEN i % 6 = 0 THEN NULL ELSE CAST(i - 2000 AS DECIMAL(18, 2)) END AS dec64_v,
                    DATE '2024-01-01' + CAST(i % 365 AS INTEGER) AS dt_v,
                    CASE WHEN i % 4 = 0 THEN NULL ELSE 'cat_' || (i % 19)::VARCHAR END AS dict_str
                FROM range(4096) t(i)
            ) TO '{sql_quote_path(pq_v2)}' (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                PARQUET_VERSION V2,
                ROW_GROUP_SIZE 2048
            )
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    _write_bss_parquet(pq_bss, n_rows=2048)

    queries = [
        _q(
            "german_strings_sort",
            "SELECT id, s_short, s_long FROM str_left "
            "ORDER BY s_short ASC NULLS LAST, s_long DESC NULLS FIRST, id ASC LIMIT 64",
            ordered=True,
        ),
        _q(
            "german_strings_join",
            "SELECT a.id, b.id, a.s_long FROM str_left a "
            "INNER JOIN str_right b ON a.s_long = b.s_long",
        ),
        _q(
            "window_qualify_topk",
            "SELECT id, grp, val FROM win_t "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY val DESC, id ASC) <= 3",
        ),
        _q(
            "window_sibling_qualify",
            "SELECT id, grp, val, "
            "SUM(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS rsum "
            "FROM win_t "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY val DESC, id ASC) <= 2",
        ),
        _q(
            "agg_having_topn",
            "SELECT grp, COUNT(*) AS c, SUM(val) AS s FROM win_t "
            "GROUP BY grp HAVING SUM(val) > 0 ORDER BY s DESC, grp ASC LIMIT 20",
            ordered=True,
        ),
        _q(
            "hash_intersect",
            "SELECT k, s_short FROM set_a INTERSECT SELECT k, s_short FROM set_b",
        ),
        _q(
            "hash_except",
            "SELECT k, s_short FROM set_a EXCEPT SELECT k, s_short FROM set_b",
        ),
        _q(
            "parquet_v1_gpu_decode",
            f"SELECT COUNT(*), SUM(big_v), MIN(f32_v), MAX(f64_v), SUM(dec64_v), COUNT(dict_str) "
            f"FROM read_parquet('{sql_quote_path(pq_v1)}')",
        ),
        _q(
            "parquet_v2_gpu_decode",
            f"SELECT COUNT(*), SUM(big_v), MIN(dt_v), MAX(dt_v), SUM(dec64_v), COUNT(dict_str) "
            f"FROM read_parquet('{sql_quote_path(pq_v2)}')",
        ),
        _q(
            "parquet_bss_gpu_decode",
            f"SELECT COUNT(*), MIN(f32_v), MAX(f32_v), MIN(f64_v), MAX(f64_v), SUM(k) "
            f"FROM read_parquet('{sql_quote_path(pq_bss)}')",
        ),
        _q(
            "duckdb_datatable_fetch_rowid",
            "SELECT id, grp, val, payload FROM point_t "
            "WHERE id IN (0, 5, 17, 255, 256, 257, 1023, 1024, 4095, 16383) "
            "ORDER BY id ASC",
            ordered=True,
        ),
    ]
    return db_path, db_path, queries


_PREP_BUILDERS = {
    "fast_pairs_join_race": _prep_fast_pairs_join_race,
    "tzdb_varchar_decode_race": _prep_tzdb_varchar_decode_race,
    "preagg_inline128_race": _prep_preagg_inline128_race,
    "e5_dogqc_refill_and_dec128": _prep_e5_dogqc_refill_and_dec128,
    "e5_mode_f0_and_sip_bloom": _prep_e5_mode_f0_and_sip_bloom,
    "sort_window_topn_setop_parquet": _prep_sort_window_topn_setop_parquet,
}


def prepare_trigger_fixture(trigger_id: str, workdir: Path) -> Path:
    """Create DB/Parquet/.tzdb fixtures + CPU oracle answers outside sanitizer."""
    if trigger_id not in _PREP_BUILDERS:
        raise ValueError(f"Unknown safety trigger {trigger_id!r}")
    tdir = Path(workdir) / trigger_id
    tdir.mkdir(parents=True, exist_ok=True)
    manifest_path = tdir / "fixture_manifest.json"
    if manifest_path.is_file():
        return manifest_path

    oracle_db, gpu_db, queries = _PREP_BUILDERS[trigger_id](tdir)
    queries.extend(_q(name, sql) for name, sql in wave.CASES.get(trigger_id, {}).items())

    oracle_con = duckdb.connect(str(oracle_db), read_only=True, config={"threads": "2"})
    try:
        oracle_con.execute("SET TimeZone='UTC'")
        enriched: list[dict[str, Any]] = []
        for item in queries:
            expected = answer(oracle_con, item["sql"])
            if expected.get("error"):
                raise RuntimeError(
                    f"CPU oracle failed preparing {trigger_id}/{item['name']}: {expected}"
                )
            enriched.append({**item, "expected": expected})
    finally:
        oracle_con.close()

    payload = {
        "schema_version": 1,
        "trigger_id": trigger_id,
        "oracle_db": str(oracle_db.resolve()),
        "gpu_db": str(gpu_db.resolve()),
        "queries": enriched,
    }
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest_path


def run_trigger_workload(
    trigger_id: str,
    workdir: Path,
    device: str,
    *,
    result_json: Path | None = None,
) -> dict[str, Any]:
    """Execute one prepared trigger on GPU and verify exact parity + native counters."""
    t0 = time.monotonic()
    resolved = resolve_device(device)
    if not is_gpu_device(resolved):
        raise RuntimeError(
            f"GPU safety trigger {trigger_id!r} requires a GPU device; got {device!r} ({resolved!r})"
        )

    manifest_path = Path(workdir) / trigger_id / "fixture_manifest.json"
    if not manifest_path.is_file():
        manifest_path = prepare_trigger_fixture(trigger_id, workdir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    gpu_db = manifest["gpu_db"]
    queries = manifest["queries"]
    required = wave.CASES.get(trigger_id, {})
    for name, sql in required.items():
        if [item['sql'] for item in queries if item['name'] == name] != [sql]:
            raise ValueError(f"Stale or duplicate fixture {trigger_id}/{name}; rebuild fixtures")

    total_native = 0
    total_fallback = 0
    observed_variants: list[str] = []
    query_records: list[dict[str, Any]] = []
    failures: list[str] = []

    con = tenzza.connect(
        str(gpu_db),
        mode="gpu",
        device=resolved,
        required=True,
        read_only=True,
        cpu_threads=2,
    )
    try:
        con.execute("SET TimeZone='UTC'")
        for item in queries:
            qname = item["name"]
            sql = item["sql"]
            ordered = bool(item.get("ordered", False))
            env_overrides = dict(item.get("env") or {})
            expected = item["expected"]

            before = read_status(con)
            q_errors: list[str] = []
            kernels = None
            with scoped_env(env_overrides):
                if qname in required:
                    directory = Path(result_json).parent if result_json else manifest_path.parent
                    directory.mkdir(parents=True, exist_ok=True)
                    profile = directory / f"{qname}.json"
                    with wave.profiling(con, profile):
                        observed = answer(con, sql)
                    try:
                        kernels = wave.launch_count(profile, sql)
                    except (OSError, ValueError, TypeError, AttributeError) as exc:
                        q_errors.append(f"GPU launch evidence: {exc}")
                else:
                    observed = answer(con, sql)
            after = read_status(con)

            native_delta = int(after.get("native_query_executions", 0)) - int(
                before.get("native_query_executions", 0)
            )
            fallback_delta = int(after.get("cpu_fallback_executions", 0)) - int(
                before.get("cpu_fallback_executions", 0)
            )
            last_error = str(after.get("last_error") or "")
            variant = str(after.get("physical_variant") or "").strip()

            total_native += max(0, native_delta)
            total_fallback += max(0, fallback_delta)
            if variant and variant not in observed_variants:
                observed_variants.append(variant)

            if qname == 'dynamic_mask' and wave.host_rows(after):
                q_errors.append('dynamic string execution used host scalar rows')
            if observed.get("error"):
                q_errors.append(
                    f"GPU SQL error: {observed.get('error')}: {observed.get('message', '')}"
                )
            else:
                diff = compare(expected, observed, ordered=ordered)
                if diff:
                    q_errors.append(f"Oracle parity mismatch: {diff}")
            if last_error:
                q_errors.append(f"tenzza_status.last_error={last_error!r}")
            if native_delta <= 0:
                q_errors.append(f"native_query_executions delta={native_delta} <= 0")
            if fallback_delta != 0:
                q_errors.append(f"cpu_fallback_executions delta={fallback_delta} != 0")

            if q_errors:
                failures.append(f"{qname}: {'; '.join(q_errors)}")

            query_records.append(
                {
                    "name": qname,
                    "gpu_kernels": kernels,
                    "passed": not q_errors,
                    "native_delta": native_delta,
                    "fallback_delta": fallback_delta,
                    "physical_variant": variant,
                    "kernel_tier": str(after.get("kernel_tier") or ""),
                    "last_error": last_error,
                    "errors": q_errors,
                }
            )
    finally:
        con.close()

    duration_s = round(time.monotonic() - t0, 3)
    passed = not failures and total_native > 0 and total_fallback == 0
    result: dict[str, Any] = {
        "schema_version": 1,
        "trigger_id": trigger_id,
        "device": resolved,
        "passed": passed,
        "semantic_verdict": "PASS" if passed else "FAIL",
        "route": "native_plan" if total_fallback == 0 else "AUTO_FALLBACK",
        "native_executions": total_native,
        "cpu_fallback_executions": total_fallback,
        "observed_variants": observed_variants,
        "duration_s": duration_s,
        "reason": "" if passed else " | ".join(failures),
        "queries": query_records,
    }
    if result_json is not None:
        dst = Path(result_json)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Execute a single isolated GPU hazard sentinel trigger workload."
    )
    ap.add_argument("--trigger", required=True, choices=sorted(TRIGGER_SPECS))
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--device", default="gpu:0")
    ap.add_argument("--result-json", type=Path, default=None)
    ap.add_argument("--prepare-only", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.prepare_only:
        prepare_trigger_fixture(args.trigger, args.workdir)
        return 0
    res = run_trigger_workload(
        args.trigger,
        args.workdir,
        args.device,
        result_json=args.result_json,
    )
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
