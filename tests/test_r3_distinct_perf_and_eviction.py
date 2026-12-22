# SPDX-License-Identifier: Apache-2.0
"""Differential DuckDB CPU parity regression suite for R3 distinct optimizations:
  1. High-NDV and low-NDV Fixed64 COUNT(DISTINCT) (ungrouped and G=10/500/50000),
     including >= 2M rows exercising NDV-sampled direct L2-partitioned jump vs
     direct L2-resident HT path, NULLs, and INT64_MAX sentinel values.
  2. High-NDV FSST-like VARCHAR COUNT(DISTINCT) with long strings, same-segment
     and cross-segment duplicates, NULLs, empty strings '', skewed partitions,
     G=100 (extended skip_direct_varchar_scan range), and low-NDV dict strings.
  3. L2-partitioned SUM(DISTINCT) and AVG(DISTINCT) across BIGINT, INTEGER,
     DOUBLE (including -0.0 vs +0.0 and NULLs), and DECIMAL (ungrouped & grouped).
  4. High-cardinality GROUP BY + COUNT(DISTINCT) (>= 1.2M rows, 70K groups)
     exercising batched TryRunL2RadixDistinctGroupBy.
  5. Verified under both default GPU mode and TENZZA_DISABLE_SPECIALIZATIONS=1,
     on both resident DuckDB tables and compressed .tzdb companion tables.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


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
    reason="R3 distinct parity suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]}\nexpected={expected[:10]}"
    )
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for ci, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(ev):
                    assert math.isnan(av), f"{ctx}: row {idx} col {ci}: {av!r} != NaN"
                else:
                    assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                        f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                    )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _create_shell_db(shell_db: Path, ref_db: Path, table_name: str) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
    )
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute(f"CREATE TABLE {table_name} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _export_companion_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = 8192
) -> Path:
    _create_shell_db(shell_db, ref_db, table_name)
    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=device)
    try:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    finally:
        writer.close()
    return tzdb_path


def _run_parity_matrix(
    queries: list[tuple[str, str]],
    ref_db: Path,
    tzdb_shell: Path | None,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    backends: list[tuple[str, Path]] = [("duckdb", ref_db)]
    if tzdb_shell is not None:
        backends.append(("tzdb", tzdb_shell))

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        for backend_label, db_path in backends:
            con = tenzza.connect(str(db_path), mode="gpu", device=device, read_only=True)
            try:
                for name, sql in queries:
                    actual = con.execute(sql).fetchall()
                    _assert_rows_equal(
                        actual,
                        expected[name],
                        f"[{backend_label} disable_spec={disable_spec}] {name}",
                    )
            finally:
                con.close()


def _build_fixed64_and_highcard_db(db_path: Path, n_rows: int = 2_100_000) -> None:
    """Create a 2.1M-row table exercising:
      - NDV-sampled direct jump to L2-partitioned Fixed64 distinct (high-NDV BIGINT),
      - low-NDV Fixed64 distinct staying on direct L2-resident HT path,
      - grouped COUNT(DISTINCT) with G=10, G=500, G=50000, and G=70000 (batched L2-Radix),
      - INT64_MAX sentinel, negative BIGINTs, and NULLs.
    """
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE dist_f64 (
                id BIGINT NOT NULL,
                g10 INTEGER NOT NULL,
                g500 INTEGER NOT NULL,
                g50k INTEGER NOT NULL,
                g70k INTEGER NOT NULL,
                hi_i64 BIGINT,
                lo_i64 BIGINT,
                med_i64 BIGINT,
                metric INTEGER NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO dist_f64
            SELECT
                i::BIGINT AS id,
                (i % 10)::INTEGER AS g10,
                (i % 500)::INTEGER AS g500,
                (i % 50000)::INTEGER AS g50k,
                (i % 70000)::INTEGER AS g70k,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    WHEN i % 999983 = 0 THEN 9223372036854775807::BIGINT
                    WHEN i % 999979 = 0 THEN CAST('-9223372036854775808' AS BIGINT)
                    ELSE ((i * 6364136223846793005::UHUGEINT) % 1500000::UHUGEINT)::BIGINT
                         - 750000::BIGINT
                END AS hi_i64,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    ELSE (100000000000::BIGINT + (i % 48))::BIGINT
                END AS lo_i64,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    ELSE (5000000000::BIGINT + (i % 4096))::BIGINT
                END AS med_i64,
                (i % 100)::INTEGER AS metric
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _build_varchar_fsst_db(db_path: Path, n_rows: int = 80_000) -> None:
    """Create a multi-RG VARCHAR table with long FSST-compressible high-NDV strings,
    same-segment and cross-segment duplicates, NULLs, empty strings '', heavily skewed
    repeated strings, and a low-cardinality dict string column.
    """
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE dist_str (
                id INTEGER NOT NULL,
                g16 INTEGER NOT NULL,
                g100 INTEGER NOT NULL,
                long_fsst VARCHAR,
                skew_fsst VARCHAR,
                low_dict VARCHAR
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO dist_str
            SELECT
                i::INTEGER AS id,
                (i % 16)::INTEGER AS g16,
                (i % 100)::INTEGER AS g100,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    WHEN i % 31 = 0 THEN ''
                    WHEN i % 5 = 0 THEN
                        'https://cdn.example-analytics.internal/assets/v2/region/'
                        || CAST((i // 17) % 12000 AS VARCHAR)
                        || '/segment/index.html?token=abcdef0123456789'
                    ELSE
                        'https://service.example-analytics.internal/api/v3/items/'
                        || CAST((i * 1315423911) % 35000 AS VARCHAR)
                        || '/payload/resource_path_long_suffix_xyz'
                END AS long_fsst,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 53 = 0 THEN ''
                    WHEN i % 2 = 0 THEN
                        'https://hot.repeated-skew-target.example.org/static/common/path/v1/resource.js'
                    ELSE
                        'https://tail.example.org/unique/doc/'
                        || CAST((i % 18000) AS VARCHAR)
                        || '/section/detail/page.html'
                END AS skew_fsst,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i % 47 = 0 THEN ''
                    ELSE 'cat_' || CAST(i % 32 AS VARCHAR)
                END AS low_dict
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _build_sum_avg_distinct_db(db_path: Path, n_rows: int = 48_000) -> None:
    """Create a 48K-row table (>= 16384 threshold) exercising L2-partitioned
    SUM(DISTINCT) and AVG(DISTINCT) across BIGINT, INTEGER, DOUBLE (with -0.0
    and +0.0), and DECIMAL(12, 2), both ungrouped and grouped.
    """
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE dist_sumavg (
                id INTEGER NOT NULL,
                g12 INTEGER NOT NULL,
                g500 INTEGER NOT NULL,
                v_i64 BIGINT,
                v_i32 INTEGER,
                v_f64 DOUBLE,
                v_dec DECIMAL(12, 2)
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO dist_sumavg
            SELECT
                i::INTEGER AS id,
                (i % 12)::INTEGER AS g12,
                (i % 500)::INTEGER AS g500,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 10007 = 0 THEN 900000000000::BIGINT
                    WHEN i % 10009 = 0 THEN -900000000000::BIGINT
                    ELSE ((i % 7919) - 3959)::BIGINT * 1000000::BIGINT
                END AS v_i64,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    ELSE ((i % 3571) - 1785)::INTEGER
                END AS v_i32,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    WHEN i % 11 = 0 THEN -0.0::DOUBLE
                    WHEN i % 13 = 0 THEN 0.0::DOUBLE
                    ELSE (((i % 2048) - 1024)::DOUBLE) * 0.25::DOUBLE
                END AS v_f64,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    ELSE CAST(((i % 2503) - 1251) * 0.05 AS DECIMAL(12, 2))
                END AS v_dec
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def test_r3_fixed64_ndv_sample_and_high_card_l2_radix_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _GPU_DEVICE is not None
    ref_db = tmp_path / "dist_f64.duckdb"
    shell_db = tmp_path / "dist_f64_tzdb.duckdb"
    _build_fixed64_and_highcard_db(ref_db, n_rows=2_100_000)
    _export_companion_tzdb(ref_db, shell_db, "dist_f64", _GPU_DEVICE, rg_size=65536)

    queries = [
        ("f64_hi_ungrouped", "SELECT COUNT(DISTINCT hi_i64) FROM dist_f64"),
        ("f64_lo_ungrouped", "SELECT COUNT(DISTINCT lo_i64) FROM dist_f64"),
        ("f64_med_ungrouped", "SELECT COUNT(DISTINCT med_i64) FROM dist_f64"),
        (
            "f64_hi_g10",
            "SELECT g10, COUNT(DISTINCT hi_i64) AS dc FROM dist_f64 GROUP BY g10 ORDER BY g10",
        ),
        (
            "f64_hi_g500_top20",
            "SELECT g500, COUNT(DISTINCT hi_i64) AS dc, COUNT(*) AS c "
            "FROM dist_f64 GROUP BY g500 ORDER BY dc DESC, g500 ASC LIMIT 20",
        ),
        (
            "f64_hi_g50k_top20",
            "SELECT g50k, COUNT(DISTINCT hi_i64) AS dc "
            "FROM dist_f64 GROUP BY g50k ORDER BY dc DESC, g50k ASC LIMIT 20",
        ),
        (
            "f64_lo_g500_top20",
            "SELECT g500, COUNT(DISTINCT lo_i64) AS dc, COUNT(DISTINCT med_i64) AS dm "
            "FROM dist_f64 GROUP BY g500 ORDER BY g500 ASC LIMIT 20",
        ),
        (
            "f64_highcard_g70k_batched_l2_radix",
            "SELECT g70k, COUNT(DISTINCT hi_i64) AS dc, COUNT(*) AS c, SUM(metric) AS s "
            "FROM dist_f64 GROUP BY g70k ORDER BY dc DESC, g70k ASC LIMIT 25",
        ),
        (
            "f64_filtered_empty",
            "SELECT COUNT(DISTINCT hi_i64) FROM dist_f64 WHERE id < 0",
        ),
    ]
    _run_parity_matrix(queries, ref_db, shell_db, _GPU_DEVICE, monkeypatch)


def test_r3_varchar_fsst_mode3_distinct_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _GPU_DEVICE is not None
    ref_db = tmp_path / "dist_str.duckdb"
    shell_db = tmp_path / "dist_str_tzdb.duckdb"
    _build_varchar_fsst_db(ref_db, n_rows=80_000)
    _export_companion_tzdb(ref_db, shell_db, "dist_str", _GPU_DEVICE, rg_size=4096)

    queries = [
        ("str_long_fsst_ungrouped", "SELECT COUNT(DISTINCT long_fsst) FROM dist_str"),
        ("str_skew_fsst_ungrouped", "SELECT COUNT(DISTINCT skew_fsst) FROM dist_str"),
        ("str_low_dict_ungrouped", "SELECT COUNT(DISTINCT low_dict) FROM dist_str"),
        (
            "str_long_fsst_g16",
            "SELECT g16, COUNT(DISTINCT long_fsst) AS dc FROM dist_str GROUP BY g16 ORDER BY g16",
        ),
        (
            "str_long_fsst_g100",
            "SELECT g100, COUNT(DISTINCT long_fsst) AS dc, COUNT(*) AS c "
            "FROM dist_str GROUP BY g100 ORDER BY dc DESC, g100 ASC LIMIT 25",
        ),
        (
            "str_skew_fsst_g100",
            "SELECT g100, COUNT(DISTINCT skew_fsst) AS dc "
            "FROM dist_str GROUP BY g100 ORDER BY dc DESC, g100 ASC LIMIT 25",
        ),
        (
            "str_low_dict_g100",
            "SELECT g100, COUNT(DISTINCT low_dict) AS dc "
            "FROM dist_str GROUP BY g100 ORDER BY g100 ASC LIMIT 25",
        ),
        (
            "str_filtered_fsst",
            "SELECT COUNT(DISTINCT long_fsst), COUNT(DISTINCT skew_fsst) "
            "FROM dist_str WHERE id % 3 = 0",
        ),
    ]
    _run_parity_matrix(queries, ref_db, shell_db, _GPU_DEVICE, monkeypatch)


def test_r3_sum_avg_distinct_l2_partitioned_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _GPU_DEVICE is not None
    ref_db = tmp_path / "dist_sumavg.duckdb"
    shell_db = tmp_path / "dist_sumavg_tzdb.duckdb"
    _build_sum_avg_distinct_db(ref_db, n_rows=48_000)
    _export_companion_tzdb(ref_db, shell_db, "dist_sumavg", _GPU_DEVICE, rg_size=4096)

    queries = [
        (
            "sumavg_ungrouped_all_types",
            "SELECT SUM(DISTINCT v_i64), AVG(DISTINCT v_i64), "
            "SUM(DISTINCT v_i32), AVG(DISTINCT v_i32), "
            "SUM(DISTINCT v_f64), AVG(DISTINCT v_f64), "
            "SUM(DISTINCT v_dec), AVG(DISTINCT v_dec) "
            "FROM dist_sumavg",
        ),
        (
            "sumavg_g12",
            "SELECT g12, SUM(DISTINCT v_i64), AVG(DISTINCT v_i64), "
            "SUM(DISTINCT v_i32), AVG(DISTINCT v_i32), "
            "SUM(DISTINCT v_f64), AVG(DISTINCT v_f64), "
            "SUM(DISTINCT v_dec), AVG(DISTINCT v_dec) "
            "FROM dist_sumavg GROUP BY g12 ORDER BY g12",
        ),
        (
            "sumavg_g500_top25",
            "SELECT g500, SUM(DISTINCT v_i64) AS s64, AVG(DISTINCT v_i32) AS a32, "
            "SUM(DISTINCT v_f64) AS sf, AVG(DISTINCT v_dec) AS ad "
            "FROM dist_sumavg GROUP BY g500 ORDER BY g500 ASC LIMIT 25",
        ),
        (
            "sumavg_zero_canonical_f64",
            "SELECT SUM(DISTINCT v_f64), AVG(DISTINCT v_f64), COUNT(DISTINCT v_f64) "
            "FROM dist_sumavg WHERE v_f64 = 0.0",
        ),
        (
            "sumavg_filtered_empty",
            "SELECT SUM(DISTINCT v_i64), AVG(DISTINCT v_f64), SUM(DISTINCT v_dec) "
            "FROM dist_sumavg WHERE id < 0",
        ),
    ]
    _run_parity_matrix(queries, ref_db, shell_db, _GPU_DEVICE, monkeypatch)
