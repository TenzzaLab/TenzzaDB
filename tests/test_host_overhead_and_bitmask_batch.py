# SPDX-License-Identifier: Apache-2.0
"""Slice P0-5 GPU E2E verification (DS=0 & DS=1):
1. Single physical post-opt invocation per query (`post_opt_invocations == 1`) and
   clean `PREPARE`/`EXECUTE` invalidation across dynamic policy changes.
2. Host-assembled 1-H2D `BuildCompactSpanBitmaskOnGpu` bit-exact parity across
   multi-RG `.tzdb` tables with scattered, unaligned, single-row, cross-word,
   all-pruned, and all-kept surviving spans (0 evictions, query_live_bytes == 0).
3. Non-poisoning ZoneMap-pruned RG upload in `gpu_column_store_loader_fixed.cpp`
   preserving NOT-NULL semantics across INT32/INT64/UINT64/FLOAT/DOUBLE while
   retaining exact `IS NULL` / nullable `.tzdb` parity.
4. Fail-closed non-null VM allocation in `expr_eval_vm.cpp` with exact DuckDB
   1.3.0 parity across both non-nullable and NULL-producing expressions.
"""

from __future__ import annotations

import json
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
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip|metal):(\d+)", raw)
        if m:
            if raw.startswith("cuda:"):
                return f"cuda:{m.group(1)}"
            if raw.startswith("metal:"):
                return f"metal:{m.group(1)}"
            return f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="P0-5 host overhead and bitmask batch suite requires a GPU",
)


def _mem_stats(con: Any) -> dict[str, Any]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchone()))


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
            if av is None or ev is None:
                assert av is None and ev is None, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
            elif isinstance(av, float) and isinstance(ev, float):
                if math.isnan(ev):
                    assert math.isnan(av), f"{ctx}: row {idx} col {ci}: {av!r} != NaN"
                else:
                    assert av == pytest.approx(ev, rel=1e-5, abs=1e-5), (
                        f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                    )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _build_multi_rg_tzdb_fixture(tmp_path: Path, device: str) -> tuple[Path, Path]:
    """Build a reference DuckDB and a companion `.tzdb` table containing 20 base RGs
    (16,384 rows each = 327,680 rows) plus 5 appended unaligned small RGs
    (1, 3, 63, 65, 129 rows -> 327,941 rows total) covering NOT-NULL and nullable
    fixed-width types across all bitmask boundary shapes."""
    ref_db = tmp_path / "p05_ref.db"
    shell_db = tmp_path / "p05_tzdb.db"
    tzdb_path = tmp_path / "p05_tzdb.tzdb"

    ddl = """
        CREATE TABLE metrics (
            rg_id INTEGER NOT NULL,
            row_seq BIGINT NOT NULL,
            nn_i32 INTEGER NOT NULL,
            nn_i64 BIGINT NOT NULL,
            nn_u64 UBIGINT NOT NULL,
            nn_f32 FLOAT NOT NULL,
            nn_f64 DOUBLE NOT NULL,
            nullable_i32 INTEGER,
            nullable_f64 DOUBLE,
            grp_key SMALLINT NOT NULL
        )
    """

    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        con.execute(ddl)
        # 20 RGs of 16,384 rows each (rg_id 0..19)
        con.execute(
            """
            INSERT INTO metrics
            SELECT
                CAST(i // 16384 AS INTEGER) AS rg_id,
                CAST(i AS BIGINT) AS row_seq,
                CAST(1000 + (i // 16384) * 100 + (i % 97) AS INTEGER) AS nn_i32,
                CAST(50000 + (i % 1009) AS BIGINT) AS nn_i64,
                CAST(1000000 + (i % 4093) AS UBIGINT) AS nn_u64,
                CAST((i % 251) * 0.5 + 1.25 AS FLOAT) AS nn_f32,
                CAST((i % 509) * 0.125 + 10.0 AS DOUBLE) AS nn_f64,
                CASE
                    WHEN (i // 16384) = 3 THEN NULL
                    WHEN (i // 16384) % 2 = 0 AND i % 7 = 0 THEN NULL
                    ELSE CAST((i % 313) - 100 AS INTEGER)
                END AS nullable_i32,
                CASE
                    WHEN (i // 16384) = 3 THEN NULL
                    WHEN i % 11 = 0 THEN NULL
                    ELSE CAST((i % 127) * 0.25 AS DOUBLE)
                END AS nullable_f64,
                CAST(i % 16 AS SMALLINT) AS grp_key
            FROM range(327680) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    # Export initial 20 RGs at RG_SIZE=16384
    writer = tenzza.connect(str(ref_db), mode="auto", device=device, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM metrics) TO '{tzdb_path}' "
            "(FORMAT tenzza, RG_SIZE 16384)"
        )
        # Append 5 unaligned small RGs: 1, 3, 63, 65, 129 rows (rg_id 20..24)
        extra_rgs = [(20, 1), (21, 3), (22, 63), (23, 65), (24, 129)]
        base_seq = 327680
        for rg_num, cnt in extra_rgs:
            sel_sql = f"""
                SELECT
                    CAST({rg_num} AS INTEGER) AS rg_id,
                    CAST({base_seq} + i AS BIGINT) AS row_seq,
                    CAST(1000 + {rg_num} * 100 + (i % 97) AS INTEGER) AS nn_i32,
                    CAST(50000 + (({base_seq} + i) % 1009) AS BIGINT) AS nn_i64,
                    CAST(1000000 + (({base_seq} + i) % 4093) AS UBIGINT) AS nn_u64,
                    CAST((i % 251) * 0.5 + 1.25 AS FLOAT) AS nn_f32,
                    CAST((i % 509) * 0.125 + 10.0 AS DOUBLE) AS nn_f64,
                    CASE WHEN i % 5 = 0 THEN NULL ELSE CAST((i % 31) + 7 AS INTEGER) END AS nullable_i32,
                    CASE WHEN i % 3 = 0 THEN NULL ELSE CAST(i * 0.5 AS DOUBLE) END AS nullable_f64,
                    CAST(i % 16 AS SMALLINT) AS grp_key
                FROM range({cnt}) t(i)
            """
            writer.execute(
                "SELECT * FROM tenzza_append_tzdb(?, ?, 'auto')",
                [str(tzdb_path), sel_sql],
            )
            # Mirror exact rows into reference DuckDB
            writer.execute(f"INSERT INTO metrics {sel_sql}")
            base_seq += cnt
        writer.execute("CHECKPOINT")
    finally:
        writer.close()

    # Create empty catalog shell DB paired with p05_tzdb.tzdb
    shell = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        shell.execute(ddl)
        shell.execute("CHECKPOINT")
    finally:
        shell.close()

    return ref_db, shell_db


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_single_post_opt_invocation_and_prepare_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    device = _GPU_DEVICE
    assert device is not None
    ref_db, shell_db = _build_multi_rg_tzdb_fixture(tmp_path, device)

    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    con = tenzza.connect(
        str(shell_db),
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    )
    try:
        ev_before = int(tenzza.storage_stats(con).get("eviction_count", 0))
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        con.execute("SET tenzza_profile = true")

        # 1. Ordinary queries through optimizer hook run post-opt strictly once.
        queries = [
            "SELECT COUNT(*), SUM(nn_i64) FROM metrics WHERE rg_id IN (1, 4, 7)",
            "SELECT grp_key, COUNT(*), SUM(nn_i32) FROM metrics WHERE rg_id BETWEEN 2 AND 5 GROUP BY grp_key ORDER BY grp_key",
            "SELECT rg_id, MAX(nn_i64) AS mx FROM metrics WHERE nn_i32 > 1500 GROUP BY rg_id ORDER BY mx DESC, rg_id ASC LIMIT 5",
        ]
        for sql in queries:
            got = con.execute(sql).fetchall()
            exp = ref.execute(sql).fetchall()
            _assert_rows_equal(got, exp, f"single_post_opt[{sql[:40]}]")
            prof = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            assert prof.get("post_opt_invocations") == 1, (
                f"Expected post_opt_invocations == 1, got {prof}"
            )

        # 2. PREPARE / EXECUTE: repeated execution under unchanged settings keeps
        #    post_opt_invocations == 1; changing tier / scheduler / disabled rule
        #    cleanly invalidates the signature and maintains exact DuckDB parity.
        prep_sql = (
            "SELECT grp_key, COUNT(*), SUM(nn_i32) FROM metrics "
            "WHERE rg_id >= 2 AND rg_id <= 6 GROUP BY grp_key ORDER BY grp_key"
        )
        con.execute(f"PREPARE p05_q AS {prep_sql}")
        exp_prep = ref.execute(prep_sql).fetchall()

        got1 = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got1, exp_prep, "prepare_run1")
        prof1 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert prof1.get("post_opt_invocations") == 1, prof1

        got2 = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got2, exp_prep, "prepare_run2_unchanged")
        prof2 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert prof2.get("post_opt_invocations") == 1, prof2

        # Toggle tenzza_disable_specializations
        flipped_spec = not disable_spec
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if flipped_spec else 'false'}"
        )
        got3 = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got3, exp_prep, "prepare_flipped_spec")
        prof3 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        expected_tier = "Tier1Base" if flipped_spec else "Tier2Spec"
        assert prof3.get("execution_tier") == expected_tier, prof3
        assert prof3.get("post_opt_invocations", 0) >= 1, prof3

        # Restore tier and toggle tenzza_scheduler (must invalidate post_opt_signature on cached ExecNode)
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        got_base = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got_base, exp_prep, "prepare_restored_tier")
        prof_base = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        base_inv = int(prof_base.get("post_opt_invocations", 0))
        assert base_inv == 1, prof_base

        con.execute("SET tenzza_scheduler = 'gpu'")
        got4 = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got4, exp_prep, "prepare_scheduler_gpu_first")
        prof4 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert int(prof4.get("post_opt_invocations", 0)) >= 1, prof4
        assert any(
            t.get("from_strategy") == "GpuScheduler" for t in prof4.get("aqe_triggers", [])
        ), f"Expected SET tenzza_scheduler='gpu' to invalidate cached plan policy: {prof4}"
        # Re-executing with the same scheduler setting stays single-pass / no duplicate re-opt
        got4b = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got4b, exp_prep, "prepare_scheduler_gpu_repeat")
        prof4b = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert int(prof4b.get("post_opt_invocations", 0)) == int(
            prof4.get("post_opt_invocations", 0)
        ), prof4b
        con.execute("SET tenzza_scheduler = 'auto'")

        # Toggle tenzza_disable_rule, then reset to '' and verify zero stale telemetry leakage
        # across both signature-miss and fast signature-hit prepared reuse paths.
        con.execute("SET tenzza_disable_rule = 'FilterProvenance'")
        got5 = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got5, exp_prep, "prepare_disable_rule")
        prof5 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert "FilterProvenance" in prof5.get("disabled_rules", []), prof5

        con.execute("SET tenzza_disable_rule = ''")
        got6 = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got6, exp_prep, "prepare_disable_rule_reset1")
        prof6 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert prof6.get("disabled_rules") == [], prof6
        inv_after_reset1 = int(prof6.get("post_opt_invocations", 0))

        # Re-toggle rule and reset again: stored ExecNode now already has sig(auto, ''),
        # so the reset EXECUTE hits the fast post-opt skip branch and must still emit [].
        con.execute("SET tenzza_disable_rule = 'InlineLogicalCse'")
        got7 = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got7, exp_prep, "prepare_disable_rule_second")
        prof7 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert "InlineLogicalCse" in prof7.get("disabled_rules", []), prof7

        con.execute("SET tenzza_disable_rule = ''")
        got8 = con.execute("EXECUTE p05_q").fetchall()
        _assert_rows_equal(got8, exp_prep, "prepare_disable_rule_reset2_fast_hit")
        prof8 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert prof8.get("disabled_rules") == [], prof8
        assert int(prof8.get("post_opt_invocations", 0)) == inv_after_reset1, prof8

        mstats = _mem_stats(con)
        sstats = tenzza.storage_stats(con)
        assert int(mstats["query_live_bytes"]) == 0, mstats
        assert int(sstats.get("eviction_count", 0)) - ev_before == 0, (
            f"Expected 0 new evictions, before={ev_before}, got {sstats}"
        )
    finally:
        con.close()
        ref.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_compact_span_bitmask_batch_parity_multi_rg_tzdb(
    tmp_path: Path, disable_spec: bool
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    ref_db, shell_db = _build_multi_rg_tzdb_fixture(tmp_path, device)

    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    con = tenzza.connect(
        str(shell_db),
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    )
    try:
        ev_before = int(tenzza.storage_stats(con).get("eviction_count", 0))
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        con.execute("SET tenzza_profile = true")

        cases = [
            # Scattered multi-RG surviving spans (>25% pruned -> BuildCompactSpanBitmaskOnGpu)
            (
                "scattered_rgs_sum",
                "SELECT COUNT(*), SUM(nn_i64), MIN(row_seq), MAX(row_seq) FROM metrics "
                "WHERE rg_id IN (0, 2, 5, 9, 14, 18, 22)",
            ),
            # Compact 2-span & 3-span >25% pruned (hits scan_source comp_ok bitmask path)
            (
                "compact_3spans",
                "SELECT COUNT(*), SUM(nn_i32) FROM metrics "
                "WHERE (rg_id BETWEEN 1 AND 3) OR (rg_id BETWEEN 8 AND 10) OR (rg_id BETWEEN 15 AND 17)",
            ),
            # Single-row unaligned RG (rg_id=20 has 1 row at offset 327,680)
            (
                "single_row_rg",
                "SELECT COUNT(*), SUM(nn_i64), MIN(row_seq), MAX(row_seq) FROM metrics "
                "WHERE rg_id = 20",
            ),
            # Cross-word unaligned small RGs (1, 3, 63, 65, 129 rows straddling 64-bit word boundaries)
            (
                "unaligned_cross_word_rgs",
                "SELECT rg_id, COUNT(*), SUM(nn_i32), MIN(row_seq), MAX(row_seq) FROM metrics "
                "WHERE rg_id IN (20, 21, 22, 23, 24) GROUP BY rg_id ORDER BY rg_id",
            ),
            # Mix of large base RGs + single-row + cross-word tail RGs
            (
                "mixed_large_and_tail_rgs",
                "SELECT grp_key, COUNT(*), SUM(nn_i64) FROM metrics "
                "WHERE rg_id IN (0, 7, 19, 20, 22, 24) GROUP BY grp_key ORDER BY grp_key",
            ),
            # All-pruned (0 surviving rows)
            (
                "all_pruned",
                "SELECT COUNT(*), SUM(nn_i64), MIN(nn_i32), MAX(nn_i32) FROM metrics "
                "WHERE rg_id = 999999",
            ),
            # All-kept (verifies tail padding bits past 327,941 are strictly zero)
            (
                "all_kept",
                "SELECT COUNT(*), SUM(nn_i64), MIN(row_seq), MAX(row_seq) FROM metrics "
                "WHERE rg_id >= 0",
            ),
        ]

        for name, sql in cases:
            got = con.execute(sql).fetchall()
            exp = ref.execute(sql).fetchall()
            _assert_rows_equal(got, exp, f"bitmask[{name}]")

        mstats = _mem_stats(con)
        sstats = tenzza.storage_stats(con)
        assert int(mstats["query_live_bytes"]) == 0, mstats
        assert int(sstats.get("eviction_count", 0)) - ev_before == 0, (
            f"Expected 0 new evictions, before={ev_before}, got {sstats}"
        )
    finally:
        con.close()
        ref.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_tzdb_pruned_rg_preserves_not_null_and_nullable_parity(
    tmp_path: Path, disable_spec: bool
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    ref_db, shell_db = _build_multi_rg_tzdb_fixture(tmp_path, device)

    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    con = tenzza.connect(
        str(shell_db),
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    )
    try:
        ev_before = int(tenzza.storage_stats(con).get("eviction_count", 0))
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )

        # ZoneMap-pruned queries over NOT-NULL fixed columns (INT32, INT64, UINT64, FLOAT, DOUBLE)
        # must preserve exact non-null semantics and unpolluted MIN/MAX bounds.
        not_null_queries = [
            (
                "nn_int_stats",
                "SELECT COUNT(*), COUNT(nn_i32), COUNT(nn_i64), "
                "SUM(CASE WHEN nn_i32 IS NULL THEN 1 ELSE 0 END), "
                "MIN(nn_i32), MAX(nn_i32), SUM(nn_i32 + 1), SUM(nn_i64) "
                "FROM metrics WHERE rg_id IN (1, 5, 11, 17)",
            ),
            (
                "nn_u64_float_double",
                "SELECT COUNT(nn_u64), COUNT(nn_f32), COUNT(nn_f64), "
                "MIN(nn_u64), MAX(nn_u64), SUM(nn_u64), "
                "MIN(nn_f32), MAX(nn_f32), SUM(nn_f32), "
                "MIN(nn_f64), MAX(nn_f64), SUM(nn_f64) "
                "FROM metrics WHERE rg_id IN (2, 6, 12, 24)",
            ),
            # Nullable columns under ZoneMap pruning (rg_id=3 is ALL_NULL, rg_id=2 has mixed NULLs,
            # rg_id=1 has zero NULLs)
            (
                "nullable_mixed_and_all_null_rg",
                "SELECT rg_id, COUNT(*), COUNT(nullable_i32), "
                "SUM(CASE WHEN nullable_i32 IS NULL THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN nullable_i32 IS NOT NULL THEN 1 ELSE 0 END), "
                "SUM(nullable_i32), SUM(COALESCE(nullable_i32, -999)), "
                "COUNT(nullable_f64), SUM(nullable_f64) "
                "FROM metrics WHERE rg_id IN (1, 2, 3, 22) GROUP BY rg_id ORDER BY rg_id",
            ),
            (
                "nullable_is_null_filter",
                "SELECT COUNT(*), SUM(nn_i64) FROM metrics "
                "WHERE rg_id IN (1, 2, 3, 4) AND nullable_i32 IS NULL",
            ),
            (
                "nullable_is_not_null_filter",
                "SELECT COUNT(*), SUM(nullable_i32) FROM metrics "
                "WHERE rg_id IN (1, 2, 3, 4) AND nullable_i32 IS NOT NULL",
            ),
        ]
        for name, sql in not_null_queries:
            got = con.execute(sql).fetchall()
            exp = ref.execute(sql).fetchall()
            _assert_rows_equal(got, exp, f"tzdb_null_semantics[{name}]")

        # Specifically assert 0 spurious NULLs on NOT-NULL columns
        nn_row = con.execute(
            "SELECT COUNT(*), COUNT(nn_i32), SUM(CASE WHEN nn_i32 IS NULL THEN 1 ELSE 0 END) "
            "FROM metrics WHERE rg_id IN (1, 5, 11, 17)"
        ).fetchone()
        assert nn_row is not None
        assert nn_row[0] == nn_row[1] and nn_row[0] > 0 and nn_row[2] == 0, nn_row

        mstats = _mem_stats(con)
        sstats = tenzza.storage_stats(con)
        assert int(mstats["query_live_bytes"]) == 0, mstats
        assert int(sstats.get("eviction_count", 0)) - ev_before == 0, (
            f"Expected 0 new evictions, before={ev_before}, got {sstats}"
        )
    finally:
        con.close()
        ref.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_expr_vm_non_null_alloc_and_fail_closed_null_ops(
    tmp_path: Path, disable_spec: bool
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / "p05_vm.db"
    n_rows = 80_000

    setup = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        setup.execute(
            f"""
            CREATE TABLE vm_t AS
            SELECT
                CAST(i AS INTEGER) AS id,
                CAST((i % 29) - 10 AS INTEGER) AS a,
                CAST((i % 7) AS INTEGER) AS b,
                CAST((i % 101) + 1 AS BIGINT) AS c,
                CASE WHEN i % 9 = 0 THEN NULL ELSE CAST((i % 41) - 20 AS INTEGER) END AS nullable_a,
                CASE WHEN i % 5 = 0 THEN 'bad' ELSE CAST((i % 50) AS VARCHAR) END AS txt
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        setup.close()

    queries = [
        # Proven non-null VM paths (alloc_valid_bits = false)
        (
            "non_null_arith_cmp_bit",
            "SELECT SUM((a + b * 2) - CAST(c AS INTEGER)), "
            "SUM(CASE WHEN a > b AND c <= 60 THEN 1 ELSE 0 END), "
            "SUM((a & 15) | xor(b, 7)), "
            "SUM(GREATEST(a, b) + LEAST(a, b)), "
            "SUM(CASE WHEN (a IS DISTINCT FROM b) IS TRUE THEN 1 ELSE 0 END) "
            "FROM vm_t",
        ),
        (
            "non_null_cast_and_case_else",
            "SELECT SUM(CAST(a AS BIGINT) * c), "
            "SUM(CASE WHEN a > 0 THEN a + 10 ELSE a - 10 END) "
            "FROM vm_t",
        ),
        # Fail-closed NULL-producing VM paths (MUST allocate valid_bits and preserve SQL NULLs)
        (
            "div_and_mod_by_zero_null",
            "SELECT COUNT(*), COUNT(a // b), SUM(a // b), "
            "COUNT(a % b), SUM(a % b) FROM vm_t",
        ),
        (
            "nullif_and_case_no_else",
            "SELECT COUNT(*), COUNT(NULLIF(a, 5)), SUM(NULLIF(a, 5)), "
            "COUNT(CASE WHEN a > 5 THEN a END), SUM(CASE WHEN a > 5 THEN a END) "
            "FROM vm_t",
        ),
        (
            "null_literal_and_try_cast",
            "SELECT COUNT(*), COUNT(a + CAST(NULL AS INTEGER)), "
            "COUNT(TRY_CAST(txt AS INTEGER)), SUM(TRY_CAST(txt AS INTEGER)) "
            "FROM vm_t",
        ),
        (
            "nullable_input_exprs",
            "SELECT COUNT(*), COUNT(nullable_a + 1), SUM(nullable_a + 1), "
            "SUM(CASE WHEN nullable_a > 0 THEN 1 ELSE 0 END), "
            "SUM(COALESCE(nullable_a, -17)) FROM vm_t",
        ),
    ]

    expected_by_name: dict[str, list[tuple[Any, ...]]] = {}
    ref = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        for name, sql in queries:
            expected_by_name[name] = ref.execute(sql).fetchall()
    finally:
        ref.close()

    con = tenzza.connect(
        str(db_path),
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
        cpu_threads=2,
    )
    try:
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )

        for name, sql in queries:
            got = con.execute(sql).fetchall()
            _assert_rows_equal(got, expected_by_name[name], f"expr_vm[{name}]")

        mstats = _mem_stats(con)
        assert int(mstats["query_live_bytes"]) == 0, mstats
    finally:
        con.close()
