# SPDX-License-Identifier: Apache-2.0
"""GPU parity and performance verification for P0-6 `.tzdb` metadata fast paths:
  1. Default `.tzdb` (AGG_STATS OFF): O(num_rgs) zero-chunk-read ZoneMap COUNT(*)/COUNT(col)/MIN/MAX
     on unfiltered and RG-ALL_MATCH queries, NULL/empty/unsigned/float-NaN fail-closed parity.
  2. Opt-in `AGG_STATS true` `.tzdb`: zero-chunk-read SUM/AVG on unfiltered and RG-ALL_MATCH queries.
  3. Tri-state `ALL_MATCH` RG skip on interior range filters (unprojected & projected filter cols,
     cold LIMIT early-stop, nullable & float-NaN fail-closed, 0 evictions, query_live_bytes == 0).
  4. Verified `.tzdb` [min, max] metadata into A1 DirectArrayAgg & TenzzaBitmaskDistinctHint.
  5. OP5 Radix Sort `end_bit` tightening from `FIXED_COMP_REF` segment metadata: edge-case parity
     (signed/unsigned/negative/NULL/const/multi-key/float-NaN) + 10M narrow-domain speedup >= 1.8x.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.clickbench.verify_oracle import compare_query_results  # noqa: E402
from tenzza._probe import find_engine_library  # noqa: E402
from tests.c_abi.engine_mem import EngineGpuMemory  # noqa: E402
import tenzza  # noqa: E402

DUCKDB_BUILD_THREADS = 4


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


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="P0-6 .tzdb metadata fast-path suite requires a CUDA or ROCm/HIP GPU",
)


def _cell_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        if a == 0.0 and b == 0.0:
            return True
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), f"{ctx}: len {len(actual)} != {len(expected)}"
    for r_i, (ra, rb) in enumerate(zip(actual, expected)):
        assert len(ra) == len(rb), f"{ctx}: row {r_i} arity {len(ra)} != {len(rb)}"
        for c_i, (va, vb) in enumerate(zip(ra, rb)):
            assert _cell_equal(va, vb), (
                f"{ctx}: mismatch at ({r_i}, {c_i}): actual={va!r} expected={vb!r}"
            )


def _storage_stats(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    cur = con.execute("SELECT * FROM tenzza_storage_stats()")
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchone()))


def _memory_stats(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchone()))


def _substream_row(con: duckdb.DuckDBPyConnection, path: Path, col: str) -> dict[str, Any]:
    cur = con.execute("SELECT * FROM tenzza_tzdb_substream_stats(?, ?)", [str(path), col])
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchone()))


def _make_shell(tmp_path: Path, stem: str, ref_db: Path, table_name: str) -> tuple[Path, Path]:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols)
    sdb = tmp_path / f"{stem}.db"
    tpath = tmp_path / f"{stem}.tzdb"
    sh = duckdb.connect(str(sdb), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        sh.execute(f"CREATE TABLE {table_name} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()
    return sdb, tpath


@pytest.fixture(scope="module")
def meta_tzdb_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("p06_meta_tzdb")
    ref_db = root / "ref.db"
    n_rows = 8 * 16_384  # 8 clean RGs of 16,384 rows each = 131,072 rows
    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE metrics (
                rg_key INTEGER NOT NULL,
                d_date DATE NOT NULL,
                signed_i64 BIGINT,
                unsigned_u64 UBIGINT,
                all_null_col INTEGER,
                float_nan DOUBLE,
                dec_col DECIMAL(10, 2),
                nullable_key INTEGER,
                txt VARCHAR
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO metrics
            SELECT
                CAST(i // 16384 AS INTEGER) AS rg_key,
                DATE '2020-01-01' + CAST((i // 16384) * 100 + (i % 90) AS INTEGER) AS d_date,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i % 4001) - 2000) * 17 AS BIGINT) END AS signed_i64,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(9223372036854775808::UBIGINT + (i % 50000)::UBIGINT AS UBIGINT) END AS unsigned_u64,
                CAST(NULL AS INTEGER) AS all_null_col,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 500 = 3 THEN CAST('NaN' AS DOUBLE)
                    WHEN i % 500 = 7 THEN CAST('-Infinity' AS DOUBLE)
                    WHEN i % 500 = 11 THEN CAST('Infinity' AS DOUBLE)
                    ELSE CAST((i % 200) - 100 AS DOUBLE) * 0.5
                END AS float_nan,
                CASE WHEN i % 23 = 0 THEN NULL ELSE CAST(((i % 1000) - 500) AS DECIMAL(10, 2)) / 100 END AS dec_col,
                CASE WHEN (i // 16384) = 3 AND (i % 100 = 0) THEN NULL ELSE CAST(i // 16384 AS INTEGER) END AS nullable_key,
                CASE WHEN i % 11 = 0 THEN NULL WHEN i % 7 = 0 THEN '' ELSE 'lbl-' || CAST(i % 250 AS VARCHAR) END AS txt
            FROM range({n_rows}) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE empty_metrics (
                rg_key INTEGER NOT NULL,
                signed_i64 BIGINT
            )
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    def_shell, def_tzdb = _make_shell(root, "metrics_def", ref_db, "metrics")
    opt_shell, opt_tzdb = _make_shell(root, "metrics_opt", ref_db, "metrics")
    emp_shell, emp_tzdb = _make_shell(root, "metrics_empty", ref_db, "empty_metrics")

    old_agg_env = os.environ.pop("TENZZA_TZDB_EMIT_AGG_STATS", None)
    try:
        writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE)
        try:
            writer.execute(
                f"COPY (SELECT * FROM metrics) TO '{def_tzdb}' "
                "(FORMAT TENZZA, CODEC 'zstd', RG_SIZE 16384)"
            )
            assert _substream_row(writer, def_tzdb, "signed_i64")["has_agg_stats"] is False

            writer.execute(
                f"COPY (SELECT * FROM metrics) TO '{opt_tzdb}' "
                "(FORMAT TENZZA, CODEC 'zstd', RG_SIZE 16384, AGG_STATS true)"
            )
            assert _substream_row(writer, opt_tzdb, "signed_i64")["has_agg_stats"] is True

            writer.execute(
                f"COPY (SELECT * FROM empty_metrics) TO '{emp_tzdb}' "
                "(FORMAT TENZZA, CODEC 'zstd', RG_SIZE 16384)"
            )
        finally:
            writer.close()
    finally:
        if old_agg_env is not None:
            os.environ["TENZZA_TZDB_EMIT_AGG_STATS"] = old_agg_env

    return {
        "ref_db": ref_db,
        "def_shell": def_shell,
        "opt_shell": opt_shell,
        "emp_shell": emp_shell,
    }


@pytest.mark.parametrize("ds", [0, 1])
def test_default_tzdb_zonemap_metadata_zero_chunk_reads(
    meta_tzdb_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch, ds: int
) -> None:
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(ds))
    monkeypatch.delenv("TENZZA_TZDB_EMIT_AGG_STATS", raising=False)

    zero_read_queries = [
        "SELECT COUNT(*) FROM metrics",
        "SELECT COUNT(*), COUNT(signed_i64), MIN(signed_i64), MAX(signed_i64) FROM metrics",
        "SELECT COUNT(unsigned_u64), MIN(unsigned_u64), MAX(unsigned_u64) FROM metrics",
        "SELECT COUNT(all_null_col), MIN(all_null_col), MAX(all_null_col) FROM metrics",
        "SELECT COUNT(float_nan), COUNT(txt) FROM metrics",
        "SELECT MIN(d_date), MAX(d_date) FROM metrics",
        "SELECT COUNT(*), COUNT(signed_i64), MIN(signed_i64), MAX(signed_i64) FROM metrics WHERE rg_key BETWEEN 2 AND 5",
        "SELECT MIN(d_date), MAX(d_date), COUNT(*) FROM metrics WHERE rg_key >= 3 AND rg_key <= 6",
        "SELECT COUNT(*), COUNT(signed_i64), MIN(signed_i64), MAX(signed_i64) FROM metrics WHERE rg_key > 100",
    ]
    scan_required_queries = [
        "SELECT SUM(signed_i64), AVG(signed_i64) FROM metrics",
        "SELECT COUNT(float_nan), MIN(float_nan), MAX(float_nan) FROM metrics",
        "SELECT COUNT(*), MIN(signed_i64), MAX(signed_i64) FROM metrics WHERE d_date BETWEEN DATE '2020-04-20' AND DATE '2021-06-20'",
    ]
    empty_queries = [
        "SELECT COUNT(*), COUNT(signed_i64), MIN(signed_i64), MAX(signed_i64) FROM empty_metrics",
    ]

    ref = duckdb.connect(str(meta_tzdb_env["ref_db"]), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp = {q: ref.execute(q).fetchall() for q in zero_read_queries + scan_required_queries + empty_queries}
    finally:
        ref.close()

    gpu = tenzza.connect(str(meta_tzdb_env["def_shell"]), mode="gpu", device=_GPU_DEVICE, read_only=True)
    try:
        gpu.execute("SELECT tenzza_warmup()").fetchall()
        res_before = int(_storage_stats(gpu)["resident_bytes"])
        for q in zero_read_queries:
            got = gpu.execute(q).fetchall()
            _assert_rows_equal(got, exp[q], f"ds={ds} {q}")
            if ds == 0:
                s = _storage_stats(gpu)
                assert s["rg_loaded"] == 0, f"Expected 0 RG loaded on default ZoneMap `{q}`, got {s}"
                assert int(s["resident_bytes"]) == res_before, (
                    f"Expected 0 new resident bytes on default ZoneMap `{q}`, before={res_before}, got {s}"
                )
                st = tenzza.status(gpu)
                assert st["selected_engine"] == "tenzza"
                assert st["cpu_fallback_executions"] == 0

        for q in scan_required_queries:
            got = gpu.execute(q).fetchall()
            _assert_rows_equal(got, exp[q], f"ds={ds} {q}")
            if ds == 0 and "SUM(signed_i64)" in q:
                s = _storage_stats(gpu)
                assert s["rg_loaded"] > 0 or s["compressed_segs_loaded"] > 0, (
                    f"Default .tzdb (AGG_STATS OFF) must scan data for SUM/AVG, got {s}"
                )
    finally:
        gpu.close()

    gpu_emp = tenzza.connect(str(meta_tzdb_env["emp_shell"]), mode="gpu", device=_GPU_DEVICE, read_only=True)
    try:
        for q in empty_queries:
            got = gpu_emp.execute(q).fetchall()
            _assert_rows_equal(got, exp[q], f"ds={ds} empty {q}")
    finally:
        gpu_emp.close()


@pytest.mark.parametrize("ds", [0, 1])
def test_optin_agg_stats_sum_avg_zero_chunk_reads(
    meta_tzdb_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch, ds: int
) -> None:
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(ds))
    queries = [
        "SELECT SUM(signed_i64), AVG(signed_i64), COUNT(signed_i64), COUNT(*) FROM metrics",
        "SELECT SUM(all_null_col), AVG(all_null_col), COUNT(all_null_col) FROM metrics",
        "SELECT SUM(dec_col), AVG(dec_col) FROM metrics",
        "SELECT SUM(signed_i64), AVG(signed_i64), COUNT(*) FROM metrics WHERE rg_key BETWEEN 2 AND 5",
        "SELECT SUM(signed_i64), AVG(signed_i64), COUNT(*) FROM metrics WHERE rg_key > 100",
    ]
    ref = duckdb.connect(str(meta_tzdb_env["ref_db"]), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp = {q: ref.execute(q).fetchall() for q in queries}
    finally:
        ref.close()

    gpu = tenzza.connect(str(meta_tzdb_env["opt_shell"]), mode="gpu", device=_GPU_DEVICE, read_only=True)
    try:
        gpu.execute("SELECT tenzza_warmup()").fetchall()
        for q in queries:
            got = gpu.execute(q).fetchall()
            ok, reason = compare_query_results(got, exp[q], q, db_path=str(meta_tzdb_env["ref_db"]))
            assert ok, f"ds={ds} AGG_STATS mismatch on `{q}`: {reason}"
            if ds == 0:
                s = _storage_stats(gpu)
                st = tenzza.status(gpu)
                assert s["rg_loaded"] == 0, f"Expected 0 RG loaded on opt-in AGG_STATS `{q}`, got {s}"
                assert s["storage_backend"] == "tzdb", f"Expected tzdb backend, got {s}"
                assert st["selected_engine"] == "tenzza"
                assert st["cpu_fallback_executions"] == 0
    finally:
        gpu.close()


@pytest.mark.parametrize("ds", [0, 1])
def test_tristate_all_match_rg_skip_and_vram_hygiene(
    meta_tzdb_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch, ds: int
) -> None:
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(ds))
    queries = [
        # Pure PRUNED + ALL_MATCH (0 PARTIAL), unprojected filter col
        "SELECT SUM(signed_i64), COUNT(*), MIN(d_date), MAX(d_date) FROM metrics WHERE rg_key BETWEEN 2 AND 5",
        # Mixed PRUNED + PARTIAL + ALL_MATCH, unprojected filter col
        "SELECT SUM(signed_i64), COUNT(*) FROM metrics WHERE d_date BETWEEN DATE '2020-04-15' AND DATE '2021-07-15'",
        # Mixed PRUNED + PARTIAL + ALL_MATCH, projected filter col + string payload
        "SELECT d_date, COUNT(*), SUM(signed_i64) FROM metrics WHERE d_date BETWEEN DATE '2020-04-15' AND DATE '2021-07-15' GROUP BY d_date ORDER BY d_date LIMIT 20",
        # Nullable filter column: RG 3 has NULLs -> MUST NOT falsely skip filter on RG 3!
        "SELECT COUNT(*), SUM(signed_i64) FROM metrics WHERE nullable_key BETWEEN 2 AND 5",
        # Float NaN fail-closed: NaN must NEVER pass >= -1000.0
        "SELECT COUNT(*) FROM metrics WHERE float_nan >= -1000.0",
        # Cold LIMIT early-stop & Top-N with interior ALL_MATCH RGs
        "SELECT signed_i64, txt FROM metrics WHERE rg_key BETWEEN 2 AND 5 ORDER BY rg_key, signed_i64 NULLS LAST, txt NULLS LAST LIMIT 50",
        "SELECT COUNT(*) FROM (SELECT signed_i64, txt FROM metrics WHERE rg_key BETWEEN 2 AND 5 LIMIT 50)",
    ]
    ref = duckdb.connect(str(meta_tzdb_env["ref_db"]), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp = {q: ref.execute(q).fetchall() for q in queries}
    finally:
        ref.close()

    gpu = tenzza.connect(str(meta_tzdb_env["def_shell"]), mode="gpu", device=_GPU_DEVICE, read_only=True)
    try:
        gpu.execute("SELECT tenzza_warmup()").fetchall()
        ev_before = int(_storage_stats(gpu)["eviction_count"])
        for q in queries:
            got = gpu.execute(q).fetchall()
            _assert_rows_equal(got, exp[q], f"ds={ds} tristate {q}")
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza"
            assert st["cpu_fallback_executions"] == 0
        mem = _memory_stats(gpu)
        s = _storage_stats(gpu)
        assert mem["query_live_bytes"] == 0, f"Expected query_live_bytes == 0, got {mem}"
        assert int(s["eviction_count"]) - ev_before == 0, (
            f"Expected 0 new evictions, before={ev_before}, got {s}"
        )
    finally:
        gpu.close()


def test_tzdb_cpu_ungrouped_metadata_and_tristate_parity(
    meta_tzdb_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `.tzdb` ungrouped CPU fast path (mode='auto', cold CPU) wires ZoneMap/AGG_STATS
    and tri-state ALL_MATCH RG skip with bit-exact DuckDB parity."""
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "0")
    queries = [
        "SELECT COUNT(*), COUNT(signed_i64), MIN(signed_i64), MAX(signed_i64) FROM metrics",
        "SELECT COUNT(*), COUNT(signed_i64), MIN(signed_i64), MAX(signed_i64) FROM metrics WHERE rg_key BETWEEN 2 AND 5",
        "SELECT SUM(signed_i64), AVG(signed_i64), COUNT(*) FROM metrics WHERE rg_key BETWEEN 2 AND 5",
        "SELECT SUM(signed_i64), COUNT(*), MIN(signed_i64), MAX(signed_i64) FROM metrics WHERE d_date BETWEEN DATE '2020-04-15' AND DATE '2021-07-15'",
    ]
    ref = duckdb.connect(str(meta_tzdb_env["ref_db"]), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp = {q: ref.execute(q).fetchall() for q in queries}
    finally:
        ref.close()

    for key in ("def_shell", "opt_shell"):
        con = tenzza.connect(str(meta_tzdb_env[key]), mode="auto", device="cpu", read_only=True)
        try:
            for q in queries:
                got = con.execute(q).fetchall()
                ok, reason = compare_query_results(got, exp[q], q, db_path=str(meta_tzdb_env["ref_db"]))
                assert ok, f"cpu {key} mismatch on `{q}`: {reason}"
        finally:
            con.close()


@pytest.mark.parametrize("ds", [0, 1])
def test_a1_direct_array_and_bitmask_distinct_verified_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ds: int
) -> None:
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(ds))
    ref_db = tmp_path / f"a1_ref_{ds}.db"
    n_rows = 240_000
    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE a1_t (
                neg_key SMALLINT NOT NULL,
                pos_u32 UINTEGER NOT NULL,
                nullable_key INTEGER,
                empty_key INTEGER,
                dist_neg INTEGER,
                dist_u16 USMALLINT,
                val_i64 BIGINT NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO a1_t
            SELECT
                CAST((i % 25) - 12 AS SMALLINT) AS neg_key,
                CAST(1000 + (i % 20) AS UINTEGER) AS pos_u32,
                CASE WHEN i % 15 = 0 THEN NULL ELSE CAST((i % 11) - 5 AS INTEGER) END AS nullable_key,
                CAST(NULL AS INTEGER) AS empty_key,
                CASE WHEN i % 17 = 0 THEN NULL ELSE CAST((i % 50) - 25 AS INTEGER) END AS dist_neg,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(500 + (i % 180) AS USMALLINT) END AS dist_u16,
                CAST((i % 997) - 400 AS BIGINT) AS val_i64
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    shell_db, tzdb_path = _make_shell(tmp_path, f"a1_tzdb_{ds}", ref_db, "a1_t")
    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE)
    try:
        writer.execute(
            f"COPY (SELECT * FROM a1_t) TO '{tzdb_path}' (FORMAT TENZZA, CODEC 'zstd', RG_SIZE 32768)"
        )
    finally:
        writer.close()

    queries = [
        "SELECT neg_key, COUNT(*), SUM(val_i64), MIN(val_i64), MAX(val_i64) FROM a1_t GROUP BY neg_key ORDER BY neg_key",
        "SELECT pos_u32, COUNT(*), SUM(val_i64) FROM a1_t GROUP BY pos_u32 ORDER BY pos_u32",
        "SELECT nullable_key, COUNT(*), SUM(val_i64) FROM a1_t GROUP BY nullable_key ORDER BY nullable_key NULLS LAST",
        "SELECT empty_key, COUNT(*), SUM(val_i64) FROM a1_t GROUP BY empty_key",
        "SELECT pos_u32, COUNT(DISTINCT dist_neg), COUNT(DISTINCT dist_u16), COUNT(*) FROM a1_t GROUP BY pos_u32 ORDER BY pos_u32",
        "SELECT neg_key, COUNT(DISTINCT dist_neg), SUM(val_i64) FROM a1_t GROUP BY neg_key ORDER BY neg_key",
    ]
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp = {q: ref.execute(q).fetchall() for q in queries}
    finally:
        ref.close()

    gpu = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True)
    try:
        gpu.execute("SELECT tenzza_warmup()").fetchall()
        for q in queries:
            got = gpu.execute(q).fetchall()
            _assert_rows_equal(got, exp[q], f"ds={ds} a1/bm {q}")
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza"
            assert st["cpu_fallback_executions"] == 0
    finally:
        gpu.close()


# ---------------------------------------------------------------------------
# Pillar 4: OP5 Sort `end_bit` Tightening from FIXED_COMP_REF Segment Metadata
# ---------------------------------------------------------------------------

TENZZA_DTYPE_I32 = 2
TENZZA_DTYPE_I64 = 3
TENZZA_STORAGE_FLAT = 0
TENZZA_STORAGE_FIXED_COMP_REF = 1
TENZZA_ORDER_ASC = 0
TENZZA_ORDER_DESC = 1
TENZZA_FIXED_SEG_FLAT = 4
TENZZA_VALID_ALL_VALID = 0
TENZZA_SORT_OK = 0


class _ColView(ctypes.Structure):
    _fields_ = [
        ("d_data", ctypes.c_void_p),
        ("d_offs", ctypes.c_void_p),
        ("d_lens", ctypes.c_void_p),
        ("d_valid_bits", ctypes.c_void_p),
        ("row_count", ctypes.c_uint64),
        ("byte_count", ctypes.c_uint64),
        ("dtype", ctypes.c_int32),
        ("storage_kind", ctypes.c_int32),
        ("has_nulls", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("store_table_hash", ctypes.c_uint64),
        ("store_table_rows", ctypes.c_uint64),
        ("store_col_idx", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint32),
        ("d_indexed_row_ids", ctypes.c_void_p),
        ("indexed_allow_null_sentinel", ctypes.c_uint8),
        ("_pad3", ctypes.c_uint8 * 7),
        ("d_dict_codes", ctypes.c_void_p),
        ("dict_cardinality", ctypes.c_uint32),
        ("dict_is_canonical", ctypes.c_uint8),
        ("dict_is_sorted_lex", ctypes.c_uint8),
        ("nested_num_children", ctypes.c_uint16),
        ("nested_children", ctypes.c_void_p),
        ("d_dict_valid_bits", ctypes.c_void_p),
        ("fixed_vec_dim", ctypes.c_uint32),
        ("fixed_vec_elem_dtype", ctypes.c_int32),
        ("nested_schema_hash", ctypes.c_uint64),
        ("_reserved_m2", ctypes.c_uint64),
    ]


class _TableDesc(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("row_count", ctypes.c_uint64),
        ("cols", ctypes.POINTER(_ColView)),
    ]


class _SortKeySpec(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("order_flags", ctypes.c_uint32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("use_exact_lex_dict", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class _SortPlanDesc(ctypes.Structure):
    _fields_ = [
        ("num_keys", ctypes.c_uint32),
        ("stable_tiebreak", ctypes.c_uint8),
        ("has_limit", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("limit_k", ctypes.c_uint64),
        ("offset_m", ctypes.c_uint64),
        ("keys", ctypes.POINTER(_SortKeySpec)),
    ]


class _ColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _FixedCompSegInput(ctypes.Structure):
    _fields_ = [
        ("row_start", ctypes.c_uint64),
        ("row_count", ctypes.c_uint32),
        ("encoding", ctypes.c_int32),
        ("src_width", ctypes.c_uint8),
        ("is_signed", ctypes.c_uint8),
        ("seg_has_null", ctypes.c_uint8),
        ("valid_kind", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8 * 4),
        ("const_val", ctypes.c_int64),
        ("min_val", ctypes.c_int64),
        ("max_val", ctypes.c_int64),
        ("has_minmax", ctypes.c_int32),
        ("entry_count", ctypes.c_uint32),
        ("aux_off", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("payload_ptr", ctypes.c_void_p),
        ("valid_bytes", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("valid_bits_ptr", ctypes.c_void_p),
    ]


@pytest.mark.parametrize("ds", [0, 1])
def test_op5_fixed_comp_ref_sort_edge_cases_sql_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ds: int
) -> None:
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(ds))
    ref_db = tmp_path / f"sort_edge_ref_{ds}.db"
    n_rows = 80_000
    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE sort_edges (
                id INTEGER NOT NULL,
                narrow_i64 BIGINT NOT NULL,
                narrow_date DATE NOT NULL,
                narrow_u32 UINTEGER NOT NULL,
                const_i64 BIGINT NOT NULL,
                nullable_i64 BIGINT,
                wide_u64 UBIGINT NOT NULL,
                f64_nan DOUBLE NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO sort_edges
            SELECT
                CAST(i AS INTEGER) AS id,
                CAST(((i * 7919) % 1001) - 500 AS BIGINT) AS narrow_i64,
                DATE '2020-01-01' + CAST((i * 104729) % 3650 AS INTEGER) AS narrow_date,
                CAST(50000 + ((i * 2654435761) % 2000) AS UINTEGER) AS narrow_u32,
                CAST(42 AS BIGINT) AS const_i64,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i * 31) % 500) - 250 AS BIGINT) END AS nullable_i64,
                CASE WHEN i % 2 = 0 THEN CAST(9223372036854775808::UBIGINT + (i % 1000)::UBIGINT AS UBIGINT)
                     ELSE CAST(i % 1000 AS UBIGINT) END AS wide_u64,
                CASE WHEN i % 500 = 1 THEN CAST('NaN' AS DOUBLE)
                     WHEN i % 500 = 2 THEN CAST('-Infinity' AS DOUBLE)
                     WHEN i % 500 = 3 THEN CAST('Infinity' AS DOUBLE)
                     ELSE CAST(((i * 17) % 100) - 50 AS DOUBLE) END AS f64_nan
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    shell_db, tzdb_path = _make_shell(tmp_path, f"sort_edge_tz_{ds}", ref_db, "sort_edges")
    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE)
    try:
        writer.execute(
            f"COPY (SELECT * FROM sort_edges) TO '{tzdb_path}' (FORMAT TENZZA, CODEC 'zstd', RG_SIZE 16384)"
        )
    finally:
        writer.close()

    queries = [
        "SELECT id, narrow_i64 FROM sort_edges ORDER BY narrow_i64 ASC, id ASC LIMIT 200 OFFSET 35000",
        "SELECT id, narrow_i64 FROM sort_edges ORDER BY narrow_i64 DESC, id ASC LIMIT 200 OFFSET 10000",
        "SELECT id, narrow_date, narrow_u32 FROM sort_edges ORDER BY narrow_date ASC, narrow_u32 DESC, id ASC LIMIT 200 OFFSET 25000",
        "SELECT id, const_i64, narrow_i64 FROM sort_edges ORDER BY const_i64 ASC, narrow_i64 DESC, id ASC LIMIT 100 OFFSET 5000",
        "SELECT id, nullable_i64 FROM sort_edges ORDER BY nullable_i64 ASC NULLS FIRST, id ASC LIMIT 200 OFFSET 5000",
        "SELECT id, nullable_i64 FROM sort_edges ORDER BY nullable_i64 DESC NULLS LAST, id ASC LIMIT 200 OFFSET 5000",
        "SELECT id, wide_u64 FROM sort_edges ORDER BY wide_u64 ASC, id ASC LIMIT 100 OFFSET 39950",
        "SELECT id, f64_nan FROM sort_edges ORDER BY f64_nan DESC, id ASC LIMIT 100",
    ]
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp = {q: ref.execute(q).fetchall() for q in queries}
    finally:
        ref.close()

    gpu = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True)
    try:
        gpu.execute("SELECT tenzza_warmup()").fetchall()
        for q in queries:
            got = gpu.execute(q).fetchall()
            _assert_rows_equal(got, exp[q], f"ds={ds} sort_edge {q}")
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza"
            assert st["cpu_fallback_executions"] == 0
    finally:
        gpu.close()


def test_op5_10m_narrow_domain_sort_end_bit_speedup() -> None:
    """Benchmark 10M-row narrow-domain INT64 & DATE sort over FIXED_COMP_REF vs flat full-bit sort.

    Verifies 100% bit-exact permutation parity across all 10M rows (ASC & DESC) AND >= 1.8x speedup
    on 10M narrow-domain INT64 (and significant speedup on 10M narrow-domain DATE).
    """
    lib_path = find_engine_library()
    assert lib_path is not None
    lib = ctypes.CDLL(str(lib_path))
    mem = EngineGpuMemory(lib, device_id=0)

    get_store_api = lib.tenzza_storage_column_store_api
    get_store_api.argtypes = []
    get_store_api.restype = ctypes.POINTER(ctypes.c_void_p)
    vtable = get_store_api()
    assert bool(vtable)

    UploadFixedCompFn = ctypes.CFUNCTYPE(
        ctypes.c_int,
        _ColKey,
        ctypes.POINTER(_FixedCompSegInput),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    )
    InvalidateTableFn = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    )
    upload_fc = UploadFixedCompFn(vtable[13])
    invalidate_tbl = InvalidateTableFn(vtable[18])

    sort_fn = lib.tenzza_sort_multi_key_filtered
    sort_fn.argtypes = [
        ctypes.POINTER(_TableDesc),
        ctypes.POINTER(_SortPlanDesc),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
    ]
    sort_fn.restype = ctypes.c_int32

    n = 10_000_000
    rng = np.random.default_rng(42)
    h_i64 = rng.integers(-2000, 2001, size=n, dtype=np.int64)  # span 4000 -> 12 bits (uint16_t)
    h_date = rng.integers(18000, 21650, size=n, dtype=np.int32)  # 10y DATE -> 12 bits (uint16_t)

    tbl_hash = 0x503036534F525401
    seg_rows = 100_000
    num_segs = n // seg_rows

    def _upload_fixed_comp(col_idx: int, arr: np.ndarray, elem_w: int) -> None:
        c_arr = np.ascontiguousarray(arr)
        base_ptr = c_arr.ctypes.data
        segs = (_FixedCompSegInput * num_segs)()
        for s in range(num_segs):
            lo = s * seg_rows
            hi = lo + seg_rows
            chunk = c_arr[lo:hi]
            segs[s].row_start = lo
            segs[s].row_count = seg_rows
            segs[s].encoding = TENZZA_FIXED_SEG_FLAT
            segs[s].src_width = elem_w
            segs[s].is_signed = 1
            segs[s].seg_has_null = 0
            segs[s].valid_kind = TENZZA_VALID_ALL_VALID
            segs[s].min_val = int(chunk.min())
            segs[s].max_val = int(chunk.max())
            segs[s].has_minmax = 1
            segs[s].payload_bytes = seg_rows * elem_w
            segs[s].payload_ptr = base_ptr + lo * elem_w
        rc = upload_fc(_ColKey(tbl_hash, n, col_idx, 0), segs, num_segs, n, elem_w, 1, 0)
        assert rc == 0, f"upload_fixed_comp failed: {rc}"

    def _bench_pair(
        arr: np.ndarray, dtype_code: int, col_idx: int, elem_w: int, order_flags: int
    ) -> tuple[float, float, float]:
        d_flat = mem.upload(arr)
        d_out_flat = mem.alloc(n * 4)
        d_out_fc = mem.alloc(n * 4)
        try:
            v_flat = _ColView()
            v_flat.d_data = d_flat
            v_flat.row_count = n
            v_flat.dtype = dtype_code
            v_flat.storage_kind = TENZZA_STORAGE_FLAT
            td_flat = _TableDesc(1, 0, n, ctypes.pointer(v_flat))

            v_fc = _ColView()
            v_fc.row_count = n
            v_fc.dtype = dtype_code
            v_fc.storage_kind = TENZZA_STORAGE_FIXED_COMP_REF
            v_fc.store_table_hash = tbl_hash
            v_fc.store_table_rows = n
            v_fc.store_col_idx = col_idx
            td_fc = _TableDesc(1, 0, n, ctypes.pointer(v_fc))

            ks = _SortKeySpec(0, order_flags, 0, 0)
            plan = _SortPlanDesc(1, 1, 0, (ctypes.c_uint8 * 2)(0, 0), 0, 0, ctypes.pointer(ks))
            out_cnt = ctypes.c_uint64(0)

            def _run(td: _TableDesc, d_out: int) -> float:
                t0 = time.perf_counter()
                rc = sort_fn(
                    ctypes.byref(td), ctypes.byref(plan), None, d_out, ctypes.byref(out_cnt), 0
                )
                t1 = time.perf_counter()
                assert rc == TENZZA_SORT_OK, f"sort failed: {rc}"
                assert out_cnt.value == n
                return (t1 - t0) * 1000.0

            # Warmup (populates lazy_flat cache if any & CUDA allocator)
            for _ in range(2):
                _run(td_flat, d_out_flat)
                _run(td_fc, d_out_fc)

            # Bit-exact 10M permutation parity
            h_flat_ids = mem.download(d_out_flat, n, np.uint32)
            h_fc_ids = mem.download(d_out_fc, n, np.uint32)
            assert np.array_equal(h_flat_ids, h_fc_ids), (
                f"10M permutation mismatch (dtype={dtype_code}, flags={order_flags})"
            )

            flat_ms = sorted(_run(td_flat, d_out_flat) for _ in range(5))[2]
            fc_ms = sorted(_run(td_fc, d_out_fc) for _ in range(5))[2]
            return flat_ms, fc_ms, flat_ms / max(fc_ms, 1e-6)
        finally:
            mem.free(d_flat)
            mem.free(d_out_flat)
            mem.free(d_out_fc)

    _upload_fixed_comp(0, h_i64, 8)
    _upload_fixed_comp(1, h_date, 4)
    try:
        i64_flat_ms, i64_fc_ms, i64_speedup = _bench_pair(
            h_i64, TENZZA_DTYPE_I64, 0, 8, TENZZA_ORDER_ASC
        )
        i64_desc_flat_ms, i64_desc_fc_ms, i64_desc_speedup = _bench_pair(
            h_i64, TENZZA_DTYPE_I64, 0, 8, TENZZA_ORDER_DESC
        )
        date_flat_ms, date_fc_ms, date_speedup = _bench_pair(
            h_date, TENZZA_DTYPE_I32, 1, 4, TENZZA_ORDER_ASC
        )
        print(
            f"\n[P0-6 10M Sort Benchmark] "
            f"INT64 ASC: flat={i64_flat_ms:.2f}ms fixed_comp={i64_fc_ms:.2f}ms ({i64_speedup:.2f}x) | "
            f"INT64 DESC: flat={i64_desc_flat_ms:.2f}ms fixed_comp={i64_desc_fc_ms:.2f}ms ({i64_desc_speedup:.2f}x) | "
            f"DATE ASC: flat={date_flat_ms:.2f}ms fixed_comp={date_fc_ms:.2f}ms ({date_speedup:.2f}x)"
        )
        assert i64_speedup >= 1.8, (
            f"Expected >= 1.8x speedup on 10M narrow INT64 ASC sort, got {i64_speedup:.2f}x "
            f"(flat={i64_flat_ms:.2f}ms vs fixed_comp={i64_fc_ms:.2f}ms)"
        )
        assert i64_desc_speedup >= 1.8, (
            f"Expected >= 1.8x speedup on 10M narrow INT64 DESC sort, got {i64_desc_speedup:.2f}x"
        )
        assert date_speedup >= 1.3, (
            f"Expected >= 1.3x speedup on 10M narrow DATE ASC sort, got {date_speedup:.2f}x "
            f"(flat={date_flat_ms:.2f}ms vs fixed_comp={date_fc_ms:.2f}ms)"
        )
    finally:
        freed = ctypes.c_uint64(0)
        invalidate_tbl(tbl_hash, ctypes.byref(freed))


# ---------------------------------------------------------------------------
# Review Regression Tests (P0-1, P1-1, MVCC dirty table, DS=1 token isolation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ds", [0, 1])
def test_tristate_negative_throw_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ds: int
) -> None:
    """P0-1 regression: tri-state skip must NEVER suppress runtime exceptions
    (div-by-zero cast, INT32_MIN - 1 overflow, invalid LIKE ESCAPE constant or
    dynamic ESCAPE column) under either AND(PRUNED, throwing) or OR(ALL_MATCH, throwing).
    """
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(ds))
    ref_db = tmp_path / f"throw_ref_{ds}.db"
    n_rows = 8 * 16_384
    con = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE throw_t (
                rg_key INTEGER NOT NULL,
                min_i32 INTEGER NOT NULL,
                txt VARCHAR NOT NULL
            )
            """
        )
        # rg_key spans {0,1,2,4,5,6,7,8} (gap at 3); min_i32 has INT32_MIN and txt has len > 1.
        con.execute(
            f"""
            INSERT INTO throw_t
            SELECT
                CAST(CASE WHEN (i // 16384) >= 3 THEN (i // 16384) + 1 ELSE (i // 16384) END AS INTEGER) AS rg_key,
                CAST(-2147483648 AS INTEGER) AS min_i32,
                CASE WHEN i % 2 = 0 THEN 'ab' ELSE 'a_long' END AS txt
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    shell_db, tzdb_path = _make_shell(tmp_path, f"throw_tz_{ds}", ref_db, "throw_t")
    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE)
    try:
        writer.execute(
            f"COPY (SELECT * FROM throw_t) TO '{tzdb_path}' (FORMAT TENZZA, CODEC 'zstd', RG_SIZE 16384)"
        )
    finally:
        writer.close()

    throw_queries = [
        # 1/0 (DOUBLE inf -> INT32 ConversionException) under AND(PRUNED, throwing) & OR(ALL_MATCH, throwing)
        "SELECT COUNT(*) FROM throw_t WHERE (CAST(1 / 0 AS INTEGER) = 1) AND (rg_key = 3 OR rg_key = 9)",
        "SELECT COUNT(*) FROM throw_t WHERE (CAST(1 / 0 AS INTEGER) = 1) OR (rg_key BETWEEN 4 AND 6)",
        "SELECT COUNT(*) FROM throw_t WHERE (CAST(1.0 / (rg_key - rg_key) AS INTEGER) = 1) AND (rg_key = 5 OR rg_key = 6)",
        "SELECT COUNT(*) FROM throw_t WHERE (rg_key BETWEEN 4 AND 6) OR (CAST(1.0 / (rg_key - rg_key) AS INTEGER) = 1)",
        "SELECT COUNT(*) FROM throw_t WHERE (CAST(1.0 / (rg_key - rg_key) AS INTEGER) = 1) OR (rg_key BETWEEN 4 AND 6)",
        # INT32_MIN - 1 overflow (OutOfRangeException) under AND(PRUNED, throwing) & OR(ALL_MATCH, throwing)
        "SELECT COUNT(*) FROM throw_t WHERE ((min_i32 - 1) = rg_key) AND (rg_key = 5 OR rg_key = 6)",
        "SELECT COUNT(*) FROM throw_t WHERE (rg_key BETWEEN 4 AND 6) OR ((min_i32 - 1) = rg_key)",
        "SELECT COUNT(*) FROM throw_t WHERE ((min_i32 - 1) = rg_key) OR (rg_key BETWEEN 4 AND 6)",
        # Invalid constant LIKE ESCAPE 'ab' (SyntaxException) under AND(PRUNED, throwing) & OR(ALL_MATCH, throwing)
        "SELECT COUNT(*) FROM throw_t WHERE (txt LIKE 'a%' ESCAPE 'ab') AND (rg_key = 5 OR rg_key = 6)",
        "SELECT COUNT(*) FROM throw_t WHERE (txt LIKE 'a%' ESCAPE 'ab') AND (rg_key = 3 OR rg_key = 9)",
        "SELECT COUNT(*) FROM throw_t WHERE (rg_key BETWEEN 4 AND 6) OR (txt LIKE 'a%' ESCAPE 'ab')",
        "SELECT COUNT(*) FROM throw_t WHERE (txt LIKE 'a%' ESCAPE 'ab') OR (rg_key BETWEEN 4 AND 6)",
        # Dynamic LIKE ESCAPE txt (SyntaxException) under AND(PRUNED, throwing) & OR(ALL_MATCH, throwing)
        "SELECT COUNT(*) FROM throw_t WHERE (txt LIKE 'a%' ESCAPE txt) AND (rg_key = 5 OR rg_key = 6)",
        "SELECT COUNT(*) FROM throw_t WHERE (txt LIKE 'a%' ESCAPE txt) AND (rg_key = 3 OR rg_key = 9)",
        "SELECT COUNT(*) FROM throw_t WHERE (rg_key BETWEEN 4 AND 6) OR (txt LIKE 'a%' ESCAPE txt)",
        "SELECT COUNT(*) FROM throw_t WHERE (txt LIKE 'a%' ESCAPE txt) OR (rg_key BETWEEN 4 AND 6)",
    ]

    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    gpu = tenzza.connect(str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True)
    try:
        gpu.execute("SELECT tenzza_warmup()").fetchall()
        for q in throw_queries:
            exp_exc: type[BaseException] | None = None
            try:
                ref.execute(q).fetchall()
            except Exception as e:
                exp_exc = type(e)
            assert exp_exc is not None, f"DuckDB oracle unexpectedly succeeded on `{q}`"

            got_exc: type[BaseException] | None = None
            try:
                gpu.execute(q).fetchall()
            except Exception as e:
                got_exc = type(e)
            assert got_exc is exp_exc, (
                f"ds={ds} throw-parity mismatch on `{q}`: "
                f"expected {exp_exc.__name__}, got {got_exc.__name__ if got_exc else 'NO EXCEPTION'}"
            )
    finally:
        gpu.close()
        ref.close()


def test_tristate_warm_resident_mixed_all_match_and_partial(
    meta_tzdb_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1 regression: warm partial-RG tri-state skip must pass real live arbitrator headroom
    to SliceResidentTzdbRgsToDeviceCols so mixed PRUNED + PARTIAL + ALL_MATCH queries succeed
    on warm resident tables without falling back to full-column upload of unprojected cold filter cols.
    """
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "0")
    warm_q = (
        "SELECT COUNT(*), SUM(signed_i64) FROM metrics "
        "WHERE d_date >= DATE '2019-01-01' AND rg_key >= -1"
    )
    mixed_queries = [
        # d_date & rg_key are warm resident; txt is COLD and only needed on the 2 PARTIAL RGs (1, 5)
        # while RGs 2..4 are ALL_MATCH and RGs 0,6,7 are PRUNED!
        (
            "SELECT signed_i64 FROM metrics "
            "WHERE d_date BETWEEN DATE '2020-04-15' AND DATE '2021-07-15' "
            "AND (rg_key BETWEEN 2 AND 4 OR txt IS NOT NULL) "
            "ORDER BY signed_i64 NULLS LAST LIMIT 50"
        ),
        (
            "SELECT d_date, COUNT(*), SUM(signed_i64) FROM metrics "
            "WHERE d_date BETWEEN DATE '2020-04-15' AND DATE '2021-07-15' "
            "GROUP BY d_date ORDER BY d_date LIMIT 30"
        ),
        (
            "SELECT COUNT(*), SUM(signed_i64) FROM metrics "
            "WHERE d_date BETWEEN DATE '2020-04-15' AND DATE '2021-07-15' "
            "AND (rg_key BETWEEN 2 AND 4 OR txt IS NOT NULL)"
        ),
    ]

    ref = duckdb.connect(str(meta_tzdb_env["ref_db"]), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp = {q: ref.execute(q).fetchall() for q in mixed_queries}
    finally:
        ref.close()

    gpu = tenzza.connect(str(meta_tzdb_env["def_shell"]), mode="gpu", device=_GPU_DEVICE, read_only=True)
    try:
        gpu.execute("SELECT tenzza_warmup()").fetchall()
        # Warm d_date, rg_key, signed_i64 into GpuColumnStore while leaving txt cold.
        gpu.execute(warm_q).fetchall()
        s_warm = _storage_stats(gpu)
        assert s_warm["resident_bytes"] > 0, f"Expected resident columns after warmup query, got {s_warm}"
        warm_res_bytes = s_warm["resident_bytes"]

        for idx, q in enumerate(mixed_queries):
            got = gpu.execute(q).fetchall()
            _assert_rows_equal(got, exp[q], f"warm_mixed[{idx}] {q}")
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza"
            assert st["cpu_fallback_executions"] == 0
            s_after = _storage_stats(gpu)
            assert s_after["rg_pruned"] >= 3, (
                f"Expected >= 3 pruned RGs on warm mixed tri-state query `{q}`, got {s_after}"
            )
            if idx == 0:
                # If LoadTzdbPartialFilterRgsStorage had failed on warm d_date/rg_key, fallback
                # would have uploaded full cold `txt` into GpuColumnStore, inflating resident_bytes.
                assert s_after["resident_bytes"] == warm_res_bytes, (
                    f"Warm partial-RG tri-state skip should NOT upload full cold `txt` into store "
                    f"(before={warm_res_bytes}, after={s_after['resident_bytes']}, stats={s_after})"
                )
        mem = _memory_stats(gpu)
        assert mem["query_live_bytes"] == 0, f"Expected query_live_bytes == 0, got {mem}"
    finally:
        gpu.close()


def test_mvcc_uncommitted_insert_no_stale_metadata_or_a1_minmax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MVCC dirty-table regression: uncommitted INSERT into a companion DuckDB table
    MUST NOT serve stale `.tzdb` metadata (COUNT/MIN/MAX/SUM/AVG) or stale A1/bitmask-distinct MinMax.
    """
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "0")
    gpu_db = tmp_path / "mvcc_meta_gpu.db"
    ref_db = tmp_path / "mvcc_meta_ref.db"
    tzdb_path = tmp_path / "mvcc_meta_gpu.tzdb"

    init_sql = """
        CREATE TABLE mvcc_t (
            k INTEGER NOT NULL,
            d INTEGER NOT NULL,
            v BIGINT NOT NULL
        );
        INSERT INTO mvcc_t
        SELECT
            CAST(i % 10 AS INTEGER) AS k,
            CAST(i % 8 AS INTEGER) AS d,
            CAST((i % 100) + 1 AS BIGINT) AS v
        FROM range(65536) t(i);
        CHECKPOINT;
    """
    for p in (gpu_db, ref_db):
        c = duckdb.connect(str(p), config={"threads": str(DUCKDB_BUILD_THREADS)})
        try:
            c.execute(init_sql)
        finally:
            c.close()

    writer = tenzza.connect(str(gpu_db), mode="auto", device=_GPU_DEVICE)
    try:
        writer.execute(
            f"COPY (SELECT * FROM mvcc_t) TO '{tzdb_path}' "
            "(FORMAT TENZZA, CODEC 'zstd', RG_SIZE 16384, AGG_STATS true)"
        )
    finally:
        writer.close()

    queries = [
        "SELECT COUNT(*), COUNT(v), MIN(v), MAX(v), SUM(v), AVG(v) FROM mvcc_t",
        "SELECT COUNT(*), MIN(k), MAX(k), SUM(v) FROM mvcc_t WHERE k BETWEEN 0 AND 9",
        "SELECT k, COUNT(*), SUM(v) FROM mvcc_t GROUP BY k ORDER BY k",
        "SELECT k, COUNT(DISTINCT d), COUNT(*) FROM mvcc_t GROUP BY k ORDER BY k",
    ]

    gpu = tenzza.connect(str(gpu_db), mode="gpu", device=_GPU_DEVICE)
    ref = duckdb.connect(str(ref_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        gpu.execute("SELECT tenzza_warmup()").fetchall()
        # 1. Baseline committed state serves `.tzdb` zero-chunk-read metadata with exact parity.
        for idx, q in enumerate(queries):
            got = gpu.execute(q).fetchall()
            exp = ref.execute(q).fetchall()
            ok, reason = compare_query_results(got, exp, q, db_path=str(ref_db))
            assert ok, f"MVCC baseline mismatch on `{q}`: {reason}"
            if idx == 0:
                s = _storage_stats(gpu)
                assert s["storage_backend"] == "tzdb", f"Expected tzdb baseline, got {s}"
                assert s["rg_loaded"] == 0, f"Expected 0 RG loaded on baseline metadata, got {s}"

        # 2. Uncommitted INSERT with out-of-range keys & extreme values MUST invalidate `.tzdb` metadata & A1 bounds.
        gpu.execute("BEGIN TRANSACTION")
        ref.execute("BEGIN TRANSACTION")
        ins_sql = "INSERT INTO mvcc_t VALUES (-9999, 50000, -999999999), (50000, -50000, 999999999)"
        gpu.execute(ins_sql)
        ref.execute(ins_sql)

        for q in queries:
            got = gpu.execute(q).fetchall()
            exp = ref.execute(q).fetchall()
            ok, reason = compare_query_results(got, exp, q, db_path=str(ref_db))
            assert ok, f"MVCC uncommitted INSERT stale metadata/A1 mismatch on `{q}`: {reason}"

        # Direct non-vacuous check that new out-of-range groups and aggregates are visible.
        meta_row = gpu.execute(queries[0]).fetchone()
        assert meta_row[0] == 65538 and meta_row[2] == -999999999 and meta_row[3] == 999999999, meta_row
        grp_keys = [r[0] for r in gpu.execute(queries[2]).fetchall()]
        assert grp_keys[0] == -9999 and grp_keys[-1] == 50000, grp_keys

        # 3. ROLLBACK restores committed baseline cleanly.
        gpu.execute("ROLLBACK")
        ref.execute("ROLLBACK")
        for q in queries:
            got = gpu.execute(q).fetchall()
            exp = ref.execute(q).fetchall()
            ok, reason = compare_query_results(got, exp, q, db_path=str(ref_db))
            assert ok, f"MVCC post-rollback mismatch on `{q}`: {reason}"
    finally:
        gpu.close()
        ref.close()


def test_disable_specializations_no_variant_token_leak(
    meta_tzdb_env: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DS=1 variant-token audit: confirm none of agg.a0_tree_rle, agg.a1_smem_direct, or
    agg.l2_radix_bitmask_distinct leak under TENZZA_DISABLE_SPECIALIZATIONS=1 across
    ungrouped ZoneMap/AGG_STATS, narrow-domain grouped A1, and COUNT(DISTINCT) queries.
    """
    forbidden_tokens = (
        "agg.a0_tree_rle",
        "agg.a1_smem_direct",
        "agg.l2_radix_bitmask_distinct",
    )

    # Build a small narrow-domain .tzdb for A1 & bitmask-distinct queries.
    a1_ref = tmp_path / "ds1_a1_ref.db"
    c = duckdb.connect(str(a1_ref), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        c.execute(
            """
            CREATE TABLE ds1_a1 AS
            SELECT
                CAST((i % 20) - 10 AS SMALLINT) AS neg_key,
                CAST(1000 + (i % 16) AS UINTEGER) AS pos_u32,
                CAST((i % 40) - 20 AS INTEGER) AS dist_neg,
                CAST((i % 997) - 400 AS BIGINT) AS val_i64
            FROM range(120000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        c.close()

    a1_shell, a1_tzdb = _make_shell(tmp_path, "ds1_a1_tz", a1_ref, "ds1_a1")
    w = tenzza.connect(str(a1_ref), mode="auto", device=_GPU_DEVICE)
    try:
        w.execute(
            f"COPY (SELECT * FROM ds1_a1) TO '{a1_tzdb}' (FORMAT TENZZA, CODEC 'zstd', RG_SIZE 32768)"
        )
    finally:
        w.close()

    opt_queries = [
        "SELECT COUNT(*) FROM metrics",
        "SELECT COUNT(*), COUNT(signed_i64), MIN(signed_i64), MAX(signed_i64) FROM metrics",
        "SELECT SUM(signed_i64), AVG(signed_i64), COUNT(*) FROM metrics",
        "SELECT SUM(signed_i64), AVG(signed_i64), COUNT(*) FROM metrics WHERE rg_key BETWEEN 2 AND 5",
    ]
    a1_queries = [
        "SELECT neg_key, COUNT(*), SUM(val_i64) FROM ds1_a1 GROUP BY neg_key ORDER BY neg_key",
        "SELECT pos_u32, COUNT(DISTINCT dist_neg), COUNT(*) FROM ds1_a1 GROUP BY pos_u32 ORDER BY pos_u32",
    ]

    ref_m = duckdb.connect(str(meta_tzdb_env["ref_db"]), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    ref_a = duckdb.connect(str(a1_ref), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        exp_m = {q: ref_m.execute(q).fetchall() for q in opt_queries}
        exp_a = {q: ref_a.execute(q).fetchall() for q in a1_queries}
    finally:
        ref_m.close()
        ref_a.close()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    for shell_path, queries, exp_map, ref_path in (
        (meta_tzdb_env["opt_shell"], opt_queries, exp_m, meta_tzdb_env["ref_db"]),
        (a1_shell, a1_queries, exp_a, a1_ref),
    ):
        gpu = tenzza.connect(str(shell_path), mode="gpu", device=_GPU_DEVICE, read_only=True)
        try:
            gpu.execute("SET tenzza_profile = true")
            gpu.execute("SELECT tenzza_warmup()").fetchall()
            for q in queries:
                got = gpu.execute(q).fetchall()
                ok, reason = compare_query_results(got, exp_map[q], q, db_path=str(ref_path))
                assert ok, f"DS=1 parity mismatch on `{q}`: {reason}"
                st = tenzza.status(gpu)
                assert st["selected_engine"] == "tenzza"
                assert st["cpu_fallback_executions"] == 0
                pvar = str(st.get("physical_variant", ""))
                raw_prof = gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0] or ""
                prof_nodes = json.loads(raw_prof).get("nodes", []) if raw_prof else []
                node_vars = [str(n.get("chosen_variant", "")) for n in prof_nodes]
                for tok in forbidden_tokens:
                    assert tok not in pvar, f"DS=1 leaked {tok!r} in physical_variant={pvar!r} on `{q}`"
                    assert tok not in raw_prof, f"DS=1 leaked {tok!r} in profile JSON on `{q}`: {raw_prof}"
                    assert all(tok not in nv for nv in node_vars), (
                        f"DS=1 leaked {tok!r} in node variants={node_vars!r} on `{q}`"
                    )
        finally:
            gpu.close()
