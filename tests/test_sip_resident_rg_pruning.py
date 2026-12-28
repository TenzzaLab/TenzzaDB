# SPDX-License-Identifier: Apache-2.0
"""End-to-end regression tests for universal resident-VRAM RG span slicing,
removal of the hardcoded 4M-row join-bound pruning cliff, and parallel cold RG
decoding in join SIP probe pruning (`ops_join_sip.cpp` + `tzdb_gpu_rg_loader.cpp`).
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402

DUCKDB_BUILD_THREADS = 4
RG_SIZE = 65_536
NUM_RGS = 16
TAIL_RG_ROWS = 10_013  # non-64-aligned partial tail RG (10_013 % 64 == 29)
TOTAL_ROWS = (NUM_RGS - 1) * RG_SIZE + TAIL_RG_ROWS  # 993,053 rows across 16 RGs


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


def _status_dict(con: Any) -> dict[str, Any]:
    cur = con.execute("SELECT * FROM tenzza_status()")
    return dict(zip([d[0] for d in cur.description], cur.fetchone()))


def _storage_stats_dict(con: Any) -> dict[str, Any]:
    cur = con.execute("SELECT * FROM tenzza_storage_stats()")
    return dict(zip([d[0] for d in cur.description], cur.fetchone()))


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), f"{ctx}: row count {len(actual)} != {len(expected)}"
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for col_i, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                    f"{ctx}: row {idx} col {col_i} {av!r} != {ev!r}"
                )
            else:
                assert av == ev, f"{ctx}: row {idx} col {col_i} {av!r} != {ev!r}"


def _create_build_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Populate build tables covering 0%, ~10%, 25% (4 RGs), ~50%, ~90%, and NULL-key shapes."""
    con.execute("CREATE TABLE build_empty (k BIGINT, grp INTEGER NOT NULL)")
    con.execute(
        """
        INSERT INTO build_empty
        SELECT 2000000 + i AS k, CAST(i % 4 AS INTEGER) AS grp
        FROM range(128) t(i)
        UNION ALL
        SELECT 1::BIGINT AS k, -1::INTEGER AS grp
        """
    )

    # ~10% selectivity: spans 2 of 16 RGs (RG 2 and RG 3).
    con.execute("CREATE TABLE build_selective (k BIGINT, grp INTEGER NOT NULL)")
    con.execute(
        f"""
        INSERT INTO build_selective
        SELECT {2 * RG_SIZE} + i * 17 AS k, CAST(i % 8 AS INTEGER) AS grp
        FROM range(6000) t(i)
        """
    )

    # 25% selectivity: spans exactly 4 of 16 RGs (RG 4..7), exercising parallel cold RG decode (>= 4 RGs).
    con.execute("CREATE TABLE build_cold_4rg (k BIGINT, grp INTEGER NOT NULL)")
    con.execute(
        f"""
        INSERT INTO build_cold_4rg
        SELECT {4 * RG_SIZE} + i * 29 AS k, CAST(i % 8 AS INTEGER) AS grp
        FROM range(9000) t(i)
        """
    )

    # ~50% selectivity: spans 8 of 16 RGs (RG 4..11), exercising warm <75% resident RG slicing.
    con.execute("CREATE TABLE build_moderate (k BIGINT, grp INTEGER NOT NULL)")
    con.execute(
        f"""
        INSERT INTO build_moderate
        SELECT {4 * RG_SIZE} + i * 31 AS k, CAST(i % 8 AS INTEGER) AS grp
        FROM range(16900) t(i)
        """
    )

    # ~90% selectivity: spans 15 of 16 RGs (RG 0..14), above 75% threshold (bypasses pruning).
    con.execute("CREATE TABLE build_high (k BIGINT, grp INTEGER NOT NULL)")
    con.execute(
        """
        INSERT INTO build_high
        SELECT i * 53 AS k, CAST(i % 8 AS INTEGER) AS grp
        FROM range(18500) t(i)
        """
    )

    # Multi-span selective (~21%): band_key in [100_000, 199_999] matches 4 non-contiguous RGs
    # {1, 5, 11, 15}, including the partial non-64-aligned tail RG 15 (exercises fill_spans_u32).
    con.execute("CREATE TABLE build_multispan_selective (k BIGINT, grp INTEGER NOT NULL)")
    con.execute(
        """
        INSERT INTO build_multispan_selective
        SELECT 100000 + i * 23 AS k, CAST(i % 8 AS INTEGER) AS grp
        FROM range(4000) t(i)
        """
    )

    # Multi-span moderate (~47%): band_key in [100_000, 299_999] matches 8 non-contiguous RGs
    # {1, 3, 5, 7, 9, 11, 13, 15}, including the partial tail RG 15 (exercises Regime B multi-span
    # bwords + device_memset + tail-word mask).
    con.execute("CREATE TABLE build_multispan_moderate (k BIGINT, grp INTEGER NOT NULL)")
    con.execute(
        """
        INSERT INTO build_multispan_moderate
        SELECT 100000 + i * 37 AS k, CAST(i % 8 AS INTEGER) AS grp
        FROM range(5400) t(i)
        """
    )

    # Selective non-null keys in RG 2 plus explicit NULL keys for INNER / LEFT / IS NOT DISTINCT FROM checks.
    con.execute("CREATE TABLE build_with_nulls (k BIGINT, grp INTEGER NOT NULL)")
    con.execute(
        f"""
        INSERT INTO build_with_nulls
        SELECT
            CASE WHEN i % 25 = 0 THEN NULL ELSE {2 * RG_SIZE} + i * 19 END AS k,
            CAST(i % 4 AS INTEGER) AS grp
        FROM range(500) t(i)
        """
    )


def _build_reference_db(db_path: Path, total_rows: int = TOTAL_ROWS) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "1"})
    try:
        con.execute(
            """
            CREATE TABLE probe_events (
                join_key BIGINT,
                band_key BIGINT,
                bucket_id INTEGER NOT NULL,
                payload_val BIGINT,
                payload_tag VARCHAR
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO probe_events
            SELECT
                CASE WHEN i % 97 = 0 THEN NULL ELSE CAST(i AS BIGINT) END AS join_key,
                CASE
                    WHEN i % 101 = 0 THEN NULL
                    WHEN (i // {RG_SIZE}) IN (1, 5, 11, 15) THEN CAST(100000 + (i % {RG_SIZE}) AS BIGINT)
                    WHEN (i // {RG_SIZE}) IN (3, 7, 9, 13) THEN CAST(200000 + (i % {RG_SIZE}) AS BIGINT)
                    ELSE CAST(500000 + (i % {RG_SIZE}) AS BIGINT)
                END AS band_key,
                CAST((i // 4096) % 32 AS INTEGER) AS bucket_id,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST((i % 10000) * 3 AS BIGINT) END AS payload_val,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 23 = 0 THEN ''
                    ELSE 'tag-' || CAST(i // 16384 AS VARCHAR) || '-k' || CAST(i % 256 AS VARCHAR)
                END AS payload_tag
            FROM range({total_rows}) t(i)
            ORDER BY i
            """
        )
        _create_build_tables(con)
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _build_companion_shell_db(shell_db: Path) -> None:
    """Create 0-row shell for `probe_events` alongside populated build tables."""
    con = duckdb.connect(str(shell_db), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        con.execute(
            """
            CREATE TABLE probe_events (
                join_key BIGINT,
                band_key BIGINT,
                bucket_id INTEGER NOT NULL,
                payload_val BIGINT,
                payload_tag VARCHAR
            )
            """
        )
        _create_build_tables(con)
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _query_suite() -> list[tuple[str, str, bool]]:
    """Return (label, sql, expect_warm_rg_prune) test queries."""
    return [
        (
            "empty_0pct_inner",
            """
            SELECT COUNT(*), SUM(p.payload_val), MIN(p.payload_tag)
            FROM probe_events p
            JOIN build_empty b ON p.join_key = b.k
            WHERE b.grp >= 0
            """,
            True,
        ),
        (
            "selective_10pct_inner_agg",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval,
                   COUNT(p.payload_tag) AS ntag, MIN(p.payload_tag) AS mintag
            FROM probe_events p
            JOIN build_selective b ON p.join_key = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "selective_10pct_filtered_probe",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval, MAX(p.payload_tag) AS maxtag
            FROM probe_events p
            JOIN build_selective b ON p.join_key = b.k
            WHERE p.bucket_id % 2 = 0 AND p.payload_val IS NOT NULL
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "selective_10pct_semi",
            """
            SELECT COUNT(*) AS cnt, SUM(p.payload_val) AS sval, COUNT(p.payload_tag) AS ntag
            FROM probe_events p
            WHERE EXISTS (SELECT 1 FROM build_selective b WHERE b.k = p.join_key)
            """,
            True,
        ),
        (
            "selective_10pct_materialized_top",
            """
            SELECT p.join_key, p.payload_val, p.payload_tag, b.grp
            FROM probe_events p
            JOIN build_selective b ON p.join_key = b.k
            ORDER BY p.join_key
            LIMIT 25
            """,
            True,
        ),
        (
            "cold_4rg_25pct_inner_agg",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval,
                   COUNT(p.payload_tag) AS ntag, MAX(p.payload_tag) AS maxtag
            FROM probe_events p
            JOIN build_cold_4rg b ON p.join_key = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "moderate_50pct_inner_agg",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval,
                   COUNT(p.payload_tag) AS ntag, MIN(p.payload_tag) AS mintag
            FROM probe_events p
            JOIN build_moderate b ON p.join_key = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "moderate_50pct_filtered_probe",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval
            FROM probe_events p
            JOIN build_moderate b ON p.join_key = b.k
            WHERE p.bucket_id < 16 AND p.payload_tag IS NOT NULL
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "moderate_50pct_materialized_top",
            """
            SELECT p.join_key, p.payload_val, p.payload_tag, b.grp
            FROM probe_events p
            JOIN build_moderate b ON p.join_key = b.k
            ORDER BY p.join_key
            LIMIT 25
            """,
            True,
        ),
        (
            "moderate_50pct_semi",
            """
            SELECT COUNT(*) AS cnt, SUM(p.payload_val) AS sval, COUNT(p.payload_tag) AS ntag
            FROM probe_events p
            WHERE EXISTS (SELECT 1 FROM build_moderate b WHERE b.k = p.join_key)
            """,
            True,
        ),
        (
            "moderate_50pct_right_join",
            """
            SELECT COUNT(*) AS cnt, COUNT(p.join_key) AS matched, SUM(p.payload_val) AS sval
            FROM probe_events p
            RIGHT JOIN build_moderate b ON p.join_key = b.k
            """,
            # Optimizer IsSipEligibleJoinType currently disables SIP on outer joins (LEFT/RIGHT/OUTER).
            False,
        ),
        (
            "moderate_50pct_swapped_order",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval,
                   COUNT(p.payload_tag) AS ntag, MIN(p.payload_tag) AS mintag
            FROM build_moderate b
            JOIN probe_events p ON b.k = p.join_key
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "multispan_selective_4rg_tail_agg",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval,
                   COUNT(p.payload_tag) AS ntag, MAX(p.payload_tag) AS maxtag
            FROM probe_events p
            JOIN build_multispan_selective b ON p.band_key = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "multispan_moderate_8rg_tail_agg",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval,
                   COUNT(p.payload_tag) AS ntag, MIN(p.payload_tag) AS mintag
            FROM probe_events p
            JOIN build_multispan_moderate b ON p.band_key = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "multispan_moderate_8rg_tail_top",
            """
            SELECT p.join_key, p.band_key, p.payload_val, p.payload_tag, b.grp
            FROM probe_events p
            JOIN build_multispan_moderate b ON p.band_key = b.k
            ORDER BY p.join_key DESC
            LIMIT 25
            """,
            True,
        ),
        (
            "multispan_moderate_8rg_tail_semi",
            """
            SELECT COUNT(*) AS cnt, SUM(p.payload_val) AS sval, COUNT(p.payload_tag) AS ntag
            FROM probe_events p
            WHERE EXISTS (SELECT 1 FROM build_multispan_moderate b WHERE b.k = p.band_key)
            """,
            True,
        ),
        (
            "multispan_moderate_8rg_tail_right_join",
            """
            SELECT COUNT(*) AS cnt, COUNT(p.band_key) AS matched, SUM(p.payload_val) AS sval
            FROM probe_events p
            RIGHT JOIN build_multispan_moderate b ON p.band_key = b.k
            """,
            # Optimizer IsSipEligibleJoinType currently disables SIP on outer joins (LEFT/RIGHT/OUTER).
            False,
        ),
        (
            "multispan_moderate_8rg_tail_swapped",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval, MAX(p.payload_tag) AS maxtag
            FROM build_multispan_moderate b
            JOIN probe_events p ON b.k = p.band_key
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            True,
        ),
        (
            "high_90pct_inner_agg",
            """
            SELECT b.grp, COUNT(*) AS cnt, SUM(p.payload_val) AS sval, COUNT(p.payload_tag) AS ntag
            FROM probe_events p
            JOIN build_high b ON p.join_key = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
            False,
        ),
        (
            "null_keys_inner",
            """
            SELECT COUNT(*) AS cnt, SUM(p.payload_val) AS sval, COUNT(p.payload_tag) AS ntag
            FROM probe_events p
            JOIN build_with_nulls b ON p.join_key = b.k
            """,
            True,
        ),
        (
            "null_keys_left_preserve_probe",
            """
            SELECT COUNT(*) AS cnt, COUNT(b.grp) AS matched, SUM(p.payload_val) AS sval
            FROM probe_events p
            LEFT JOIN build_with_nulls b ON p.join_key = b.k
            """,
            False,
        ),
        (
            "null_keys_not_distinct_from",
            """
            SELECT COUNT(*) AS cnt, SUM(p.payload_val) AS sval
            FROM probe_events p
            JOIN build_with_nulls b ON p.join_key IS NOT DISTINCT FROM b.k
            WHERE p.bucket_id = 0
            """,
            False,
        ),
    ]


def test_sip_resident_rg_pruning_sql_oracle_cpu_dry_run(tmp_path: Path) -> None:
    """Pure CPU DuckDB 1.3.0 dry-run validating dataset construction and all SQL queries."""
    ref_db = tmp_path / "sip_cpu_dryrun.db"
    _build_reference_db(ref_db, total_rows=TOTAL_ROWS)
    con = duckdb.connect(str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        assert con.execute("SELECT COUNT(*) FROM probe_events").fetchone() == (TOTAL_ROWS,)
        results: dict[str, list[tuple[Any, ...]]] = {}
        for label, sql, _ in _query_suite():
            rows = con.execute(sql).fetchall()
            assert len(rows) > 0, f"{label}: unexpected empty result set"
            results[label] = rows
        assert results["empty_0pct_inner"] == [(0, None, None)]
        assert results["null_keys_left_preserve_probe"][0][0] == TOTAL_ROWS
        assert results["null_keys_not_distinct_from"][0][0] > results["null_keys_inner"][0][0]
        assert sum(r[1] for r in results["selective_10pct_inner_agg"]) > 0
        assert sum(r[1] for r in results["moderate_50pct_inner_agg"]) > sum(
            r[1] for r in results["selective_10pct_inner_agg"]
        )
        assert sum(r[1] for r in results["high_90pct_inner_agg"]) > sum(
            r[1] for r in results["moderate_50pct_inner_agg"]
        )
        assert results["moderate_50pct_right_join"][0][0] > results["moderate_50pct_right_join"][0][1]
        assert results["moderate_50pct_swapped_order"] == results["moderate_50pct_inner_agg"]
        assert results["multispan_moderate_8rg_tail_top"][0][0] >= (NUM_RGS - 1) * RG_SIZE
        assert sum(r[1] for r in results["multispan_moderate_8rg_tail_agg"]) > sum(
            r[1] for r in results["multispan_selective_4rg_tail_agg"]
        )
    finally:
        con.close()


def test_sip_resident_rg_pruning_cold_warm_and_ds_parity(tmp_path: Path) -> None:
    """Verify cold parallel RG load, warm zero-I/O resident-VRAM RG slicing (0%, 10%, 25%, 50%, 90%),
    probe filter + NULL-key safety, DS=0 and DS=1 parity, and zero evictions against DuckDB 1.3.0.
    """
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    ref_db = tmp_path / "sip_ref.db"
    shell_db = tmp_path / "sip_probe.db"
    tzdb_path = tmp_path / "sip_probe.probe_events.tzdb"

    _build_reference_db(ref_db, total_rows=TOTAL_ROWS)
    _build_companion_shell_db(shell_db)

    writer = tenzza.connect(str(ref_db), mode="gpu", device=device, cpu_threads=1)
    try:
        writer.execute(
            f"COPY (SELECT * FROM probe_events ORDER BY rowid) TO '{tzdb_path}' "
            f"(FORMAT tenzza, CODEC 'zstd', RG_SIZE {RG_SIZE})"
        )
        info_rows = writer.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(tzdb_path)]).fetchall()
        assert len(info_rows) == 5
    finally:
        writer.close()

    ref_con = duckdb.connect(
        str(ref_db), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)}
    )
    try:
        suite = _query_suite()
        expected = {label: ref_con.execute(sql).fetchall() for label, sql, _ in suite}
    finally:
        ref_con.close()

    sql_by_label = {label: sql for label, sql, _ in suite}

    # Phase 1: Truly cold 1st queries hitting parallel cold RG decode (>= 4 surviving RGs out of 16),
    # covering both 4 contiguous RGs and 4 non-contiguous RGs including the partial tail RG 15.
    cold_con = tenzza.connect(
        str(shell_db), mode="gpu", device=device, read_only=True, require_native=True
    )
    try:
        ev_cold_base = int(_storage_stats_dict(cold_con)["eviction_count"])
        for cold_label in ("cold_4rg_25pct_inner_agg", "multispan_selective_4rg_tail_agg"):
            actual_cold = cold_con.execute(sql_by_label[cold_label]).fetchall()
            _assert_rows_equal(actual_cold, expected[cold_label], f"cold:{cold_label}")
            hs = _status_dict(cold_con)
            st1 = _storage_stats_dict(cold_con)
            assert hs["selected_engine"] == "tenzza", (cold_label, hs)
            assert int(hs["cpu_fallback_executions"]) == 0, (cold_label, hs)
            assert st1["storage_backend"] == "tzdb", (cold_label, st1)
            assert int(st1["eviction_count"]) - ev_cold_base == 0, (cold_label, st1, ev_cold_base)
            assert int(st1["rg_pruned"]) >= 12, (cold_label, st1)
            assert 4 <= int(st1["rg_loaded"]) < NUM_RGS, (cold_label, st1)
    finally:
        cold_con.close()

    # Phase 2: Warm resident-VRAM RG slicing (2nd+ queries) under DS=0 and DS=1.
    warm_con = tenzza.connect(
        str(shell_db), mode="gpu", device=device, read_only=True, require_native=True
    )
    try:
        ev_warm_base = int(_storage_stats_dict(warm_con)["eviction_count"])
        # Warm all 5 probe_events columns into GpuColumnStore (non-metadata grouped scan).
        warm_rows = warm_con.execute(
            """
            SELECT bucket_id, COUNT(*), SUM(join_key), SUM(band_key), SUM(payload_val),
                   COUNT(DISTINCT payload_tag)
            FROM probe_events
            GROUP BY bucket_id
            ORDER BY bucket_id
            """
        ).fetchall()
        assert sum(r[1] for r in warm_rows) == TOTAL_ROWS
        st_warm = _storage_stats_dict(warm_con)
        assert int(st_warm["resident_bytes"]) > 0, st_warm
        assert int(st_warm["eviction_count"]) - ev_warm_base == 0, (st_warm, ev_warm_base)

        for disable_spec in (False, True):
            warm_con.execute(f"SET tenzza_disable_specializations = {str(disable_spec).lower()}")
            mode_tag = f"warm_ds{int(disable_spec)}"
            for label, sql, expect_warm_prune in suite:
                actual = warm_con.execute(sql).fetchall()
                _assert_rows_equal(actual, expected[label], f"{mode_tag}:{label}")
                hs = _status_dict(warm_con)
                after = _storage_stats_dict(warm_con)
                assert hs["selected_engine"] == "tenzza", (mode_tag, label, hs)
                assert int(hs["cpu_fallback_executions"]) == 0, (mode_tag, label, hs)
                assert after["storage_backend"] == "tzdb", (mode_tag, label, after)
                assert int(after["eviction_count"]) - ev_warm_base == 0, (mode_tag, label, after, ev_warm_base)
                if not disable_spec and expect_warm_prune:
                    assert int(after["rg_pruned"]) > 0, (mode_tag, label, after)
                    assert int(after["rg_loaded"]) == 0, (
                        f"{mode_tag}:{label}: expected zero disk RG loads on resident VRAM table, "
                        f"got rg_loaded={after['rg_loaded']} (stats={after})"
                    )
    finally:
        warm_con.close()
