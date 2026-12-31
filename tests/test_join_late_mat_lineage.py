# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Slice P2-1 (AC-4.1, AC-4.3):
TableLineage, active JoinLateMatContext, and FIXED_COMP_REF / VARCHAR_DICT_REF /
VARCHAR_NATIVE_REF shared-d_row_ids IndexedStoreRef late-materialization suite.

Verifies in BOTH DS=0 (Tier2Spec) and DS=1 (Tier1Base), on BOTH DuckDB flat tables
and compressed .tzdb GpuColumnStore tables:
  1. >= 1M-row JOIN -> FILTER -> PROJ -> ORDER BY ... LIMIT 50 carrying
     10x VARCHAR + 20x fixed payload columns:
     - Bit-exact parity vs DuckDB CPU
     - Payload columns gathered strictly for 50 rows (NOT M join matches)
     - >= 3x speedup AND >= 3x lower peak query_peak_bytes vs eager gather
     - 0 CPU fallbacks, 0 evictions, query_live_bytes == 0
  2. INNER, LEFT, RIGHT, FULL, SEMI, ANTI joins + multi-join chains
     (Scan -> Filter -> Join1 -> Filter -> Join2 -> TopN LIMIT 50).
  3. Edge-case stress matrix: 0-row, 1-row, LEFT/FULL outer -1 NULL sentinels
     with downstream IS NULL / COALESCE on FIXED_COMP_REF, VARCHAR_DICT_REF,
     VARCHAR_NATIVE_REF, and flat DeferredLineage columns, UNION ALL, GROUP BY,
     WINDOW, ORDER BY without LIMIT, and DirectResultEmitCursor streaming.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from tenzza._probe import detect_gpu_device  # noqa: E402

_TIER2_LEAK_TOKENS = (
    "join.j1_broadcast",
    "join.j1_smem_broadcast",
    "join.j4_semi_bloom",
    "join.j7_sort_merge_range",
    "join.partitioned_zeromat",
    "sort.tiny_alu_topn",
    "expr.e4_microtile",
)


def _create_companion_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    schemas: list[tuple[str, str]] = []
    try:
        for tbl in tables:
            cols = ref.execute(f"DESCRIBE {tbl}").fetchall()
            col_defs = ", ".join(
                f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
            )
            schemas.append((tbl, col_defs))
    finally:
        ref.close()
    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        for tbl, col_defs in schemas:
            shell.execute(f"CREATE TABLE {tbl} ({col_defs})")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()


def _export_companion_tzdb(
    device: int, src_db: Path, tzdb_dir: Path, tables: list[str]
) -> Path:
    tzdb_dir.mkdir(parents=True, exist_ok=True)
    shell_db = tzdb_dir / f"{tables[0]}.db"
    _create_companion_shell_db(shell_db, src_db, tables)
    con = tenzza.connect(str(src_db), mode="gpu", device=device)
    try:
        for tbl in tables:
            out_path = tzdb_dir / f"{tbl}.tzdb"
            con.execute(
                f"SELECT * FROM tenzza_write_tzdb(?, '{tbl}', 'SELECT * FROM {tbl}', 'auto')",
                [str(out_path)],
            ).fetchall()
    finally:
        con.close()
    return shell_db


def _memory_stats(con) -> dict[str, int]:
    row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in con.description]
    return {cols[i]: int(row[i]) for i in range(len(cols))}


def _assert_clean_gpu_query(con, evictions_before: int, disable_spec: bool) -> dict[str, Any]:
    st = tenzza.status(con)
    assert int(st["cpu_fallback_executions"]) == 0, f"Unexpected CPU fallback: {st}"
    storage = tenzza.storage_stats(con)
    assert int(storage["eviction_count"]) == evictions_before, (
        f"Unexpected eviction: before={evictions_before}, after={storage}"
    )
    mem = _memory_stats(con)
    assert mem["query_live_bytes"] == 0, f"VRAM leak: query_live_bytes={mem['query_live_bytes']}"
    raw_prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    prof = json.loads(raw_prof) if raw_prof else {}
    if disable_spec and raw_prof:
        for tok in _TIER2_LEAK_TOKENS:
            assert tok not in raw_prof, f"Tier-2 token {tok!r} leaked under DS=1: {raw_prof}"
    return prof


def _build_1m_wide_join_fixture(base_dir: Path, device: int) -> tuple[Path, Path]:
    """Build >= 1M-match wide join fixture carrying 10x VARCHAR + 20x fixed payloads."""
    n_fact = 1_500_000
    n_dim = 200_000
    db_path = base_dir / "wide_join_1m.db"

    fact_fixed = [
        f"CAST((i * {3 + c * 2}) % {5000 + c * 37} AS BIGINT) AS f_fix{c}"
        for c in range(12)
    ]
    fact_varchar = [
        # Mix low-card (VARCHAR_DICT_REF in .tzdb) and high-card wide strings (VARCHAR_NATIVE_REF)
        (
            f"'fdict_{c}_' || CAST(i % {64 + c * 17} AS VARCHAR) || "
            f"'_category_segment_descriptor_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'"
            if c < 3
            else (
                f"CASE WHEN i % 29 = {c} THEN NULL "
                f"ELSE 'https://example.tenzza.local/events/v2/stream_{c}/row=' || CAST((i * 13 + {c}) % 600000 AS VARCHAR) || "
                f"'?payload=alpha_beta_gamma_delta_epsilon_zeta_eta_theta_0123456789abcdef0123456789abcdef' END"
            )
        )
        + f" AS f_str{c}"
        for c in range(6)
    ]
    dim_fixed = [
        f"CAST((i * {5 + c * 3}) % {4000 + c * 53} AS BIGINT) AS d_fix{c}"
        for c in range(8)
    ]
    dim_varchar = [
        (
            f"'ddict_{c}_' || CAST(i % {48 + c * 13} AS VARCHAR) || "
            f"'_dimension_region_label_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'"
            if c < 2
            else (
                f"CASE WHEN i % 19 = {c} THEN NULL "
                f"ELSE 'dim_profile_{c}_entity_' || CAST((i * 7 + {c}) % 180000 AS VARCHAR) || "
                f"'_metadata_iota_kappa_lambda_mu_nu_xi_omicron_0123456789abcdef0123456789abcdef' END"
            )
        )
        + f" AS d_str{c}"
        for c in range(4)
    ]

    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE fact_1m AS
            SELECT
                CAST(i AS BIGINT) AS f_id,
                CAST(i % {n_dim} AS INTEGER) AS fk,
                CAST(i % 100 AS INTEGER) AS f_filt,
                CAST((i * 17) % 1000000 AS BIGINT) AS f_rank,
                {", ".join(fact_fixed)},
                {", ".join(fact_varchar)}
            FROM range({n_fact}) t(i)
            """
        )
        con.execute(
            f"""
            CREATE TABLE dim_1m AS
            SELECT
                CAST(i AS INTEGER) AS dk,
                CAST(i % 100 AS INTEGER) AS d_filt,
                CAST((i * 23) % 500000 AS BIGINT) AS d_bonus,
                {", ".join(dim_fixed)},
                {", ".join(dim_varchar)}
            FROM range({n_dim}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    shell_db = _export_companion_tzdb(device, db_path, base_dir / "tzdb_1m", ["fact_1m", "dim_1m"])
    return db_path, shell_db


_WIDE_1M_SQL = """
    SELECT
        f.f_id,
        d.dk,
        f.f_rank + d.d_bonus AS rank_score,
        f.f_fix0, f.f_fix1, f.f_fix2, f.f_fix3, f.f_fix4, f.f_fix5,
        f.f_fix6, f.f_fix7, f.f_fix8, f.f_fix9, f.f_fix10, f.f_fix11,
        d.d_fix0, d.d_fix1, d.d_fix2, d.d_fix3, d.d_fix4, d.d_fix5, d.d_fix6, d.d_fix7,
        f.f_str0, f.f_str1, f.f_str2, f.f_str3, f.f_str4, f.f_str5,
        d.d_str0, d.d_str1, d.d_str2, d.d_str3
    FROM fact_1m f
    INNER JOIN dim_1m d ON f.fk = d.dk
    WHERE f.f_filt >= 5 AND d.d_filt < 95
    ORDER BY rank_score DESC, f.f_id ASC
    LIMIT 50
"""


@pytest.fixture(scope="module")
def wide_1m_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")
    base_dir = tmp_path_factory.mktemp("p2_1_wide_1m")
    duck_db, tzdb_shell = _build_1m_wide_join_fixture(base_dir, device)
    ref = duckdb.connect(str(duck_db), read_only=True, config={"threads": "4"})
    try:
        expected = ref.execute(_WIDE_1M_SQL).fetchall()
    finally:
        ref.close()
    assert len(expected) == 50
    return {
        "device": device,
        "duck_db": duck_db,
        "tzdb_shell": tzdb_shell,
        "expected": expected,
    }


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("backend", ["duckdb_flat", "tzdb_compressed"])
def test_join_late_mat_1m_wide_payload_parity_and_telemetry(
    wide_1m_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    backend: str,
) -> None:
    """AC-4.1 & AC-4.3: >= 1M-row JOIN->FILTER->PROJ->TopN(50) carrying 10 VARCHAR + 20 fixed cols."""
    device = wide_1m_fixture["device"]
    db_path = (
        wide_1m_fixture["duck_db"]
        if backend == "duckdb_flat"
        else wide_1m_fixture["tzdb_shell"]
    )
    expected = wide_1m_fixture["expected"]

    monkeypatch.delenv("TENZZA_LATE_MAT_LINEAGE", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    con = tenzza.connect(str(db_path), read_only=True, mode="gpu", device=device)
    try:
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        con.execute("SET tenzza_profile = true")
        # Warm resident store on .tzdb path so storage load doesn't skew eviction/store stats.
        if backend == "tzdb_compressed":
            con.execute("SELECT COUNT(*) FROM fact_1m").fetchall()
            con.execute("SELECT COUNT(*) FROM dim_1m").fetchall()
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])

        got = con.execute(_WIDE_1M_SQL).fetchall()
        assert got == expected, f"Parity mismatch ({backend}, DS={int(disable_spec)})"

        prof = _assert_clean_gpu_query(con, ev_before, disable_spec)
        deferred_cols = int(prof.get("late_mat_deferred_cols", 0))
        row_id_shares = int(prof.get("late_mat_row_id_shares", 0))
        row_id_composes = int(prof.get("late_mat_row_id_composes", 0))
        gather_cols = int(prof.get("late_mat_payload_gather_cols", 0))
        gather_rows = int(prof.get("late_mat_payload_gather_rows", 0))
        single_mats = int(prof.get("late_mat_single_col_materializes", 0))

        assert deferred_cols >= 30, f"Expected >= 30 deferred payload cols, got prof={prof}"
        assert row_id_shares >= 20, f"Expected shared d_row_ids across sibling cols, got prof={prof}"
        assert row_id_composes <= 8, (
            f"Expected deduplicated compose_row_ids (<= 8, NOT per-column 30+), got prof={prof}"
        )
        assert gather_cols >= 30, f"Expected >= 30 payload cols gathered at TopN(50), got prof={prof}"
        assert gather_rows == gather_cols * 50, (
            f"Expected payload gather strictly for 50 rows/col "
            f"(gather_rows={gather_rows}, gather_cols={gather_cols}), prof={prof}"
        )
        assert single_mats <= 8, (
            f"Payload columns must NOT be materialized eagerly one-by-one: single_mats={single_mats}, prof={prof}"
        )
    finally:
        con.close()


def _run_ab_subprocess(
    db_path: Path, device: int, disable_spec: bool, late_mat: bool, backend: str
) -> dict[str, Any]:
    """Run identical 1M-row wide query in a clean process for exact query_peak_bytes & timing."""
    code = """
import json, os, statistics, sys, time
sys.path.insert(0, os.environ["TENZZA_PROJECT_ROOT"])
sys.path.insert(0, os.path.join(os.environ["TENZZA_PROJECT_ROOT"], "python"))
import tenzza

db_path, dev_s, ds_s, backend, sql = sys.argv[1:6]
con = tenzza.connect(db_path, read_only=True, mode="gpu", device=dev_s)
try:
    con.execute("SET tenzza_disable_specializations = " + ("true" if ds_s == "1" else "false"))
    con.execute("SET tenzza_profile = true")
    # Warm base tables once (scan only) before timing the join query.
    con.execute("SELECT COUNT(*) FROM fact_1m").fetchall()
    con.execute("SELECT COUNT(*) FROM dim_1m").fetchall()
    times = []
    rows_out = 0
    for _ in range(3):
        t0 = time.perf_counter()
        res = con.execute(sql).fetchall()
        times.append((time.perf_counter() - t0) * 1000.0)
        rows_out = len(res)
    st = tenzza.status(con)
    mem_row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    mem_cols = [d[0] for d in con.description]
    mem = {mem_cols[i]: int(mem_row[i]) for i in range(len(mem_cols))}
    prof = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
    print(json.dumps({
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "rows_out": rows_out,
        "cpu_fallbacks": int(st["cpu_fallback_executions"]),
        "query_peak_bytes": mem["query_peak_bytes"],
        "query_live_bytes": mem["query_live_bytes"],
        "late_mat_deferred_cols": int(prof.get("late_mat_deferred_cols", 0)),
        "late_mat_payload_gather_cols": int(prof.get("late_mat_payload_gather_cols", 0)),
        "late_mat_payload_gather_rows": int(prof.get("late_mat_payload_gather_rows", 0)),
    }))
finally:
    con.close()
"""
    env = os.environ.copy()
    env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["TENZZA_LATE_MAT_LINEAGE"] = "1" if late_mat else "0"
    if disable_spec:
        env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    else:
        env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    out = subprocess.check_output(
        [sys.executable, "-c", code, str(db_path), str(device), str(int(disable_spec)), backend, _WIDE_1M_SQL],
        env=env,
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("backend", ["duckdb_flat", "tzdb_compressed"])
def test_join_late_mat_1m_speedup_and_vram_vs_eager(
    wide_1m_fixture: dict[str, Any],
    disable_spec: bool,
    backend: str,
) -> None:
    """AC-4.1: >= 3x speedup AND >= 3x lower query_peak_bytes vs eager gather (DS=0 & DS=1)."""
    device = wide_1m_fixture["device"]
    db_path = (
        wide_1m_fixture["duck_db"]
        if backend == "duckdb_flat"
        else wide_1m_fixture["tzdb_shell"]
    )
    eager = _run_ab_subprocess(db_path, device, disable_spec, late_mat=False, backend=backend)
    late = _run_ab_subprocess(db_path, device, disable_spec, late_mat=True, backend=backend)

    assert eager["rows_out"] == 50 and late["rows_out"] == 50
    assert eager["cpu_fallbacks"] == 0 and late["cpu_fallbacks"] == 0
    assert eager["query_live_bytes"] == 0 and late["query_live_bytes"] == 0

    speedup = eager["median_ms"] / max(late["median_ms"], 1e-6)
    vram_ratio = eager["query_peak_bytes"] / max(late["query_peak_bytes"], 1)
    print(
        f"\n[AC-4.1 {backend} DS={int(disable_spec)}] "
        f"eager={eager['median_ms']:.2f}ms late={late['median_ms']:.2f}ms speedup={speedup:.2f}x | "
        f"eager_peak={eager['query_peak_bytes'] / (1 << 20):.1f}MiB "
        f"late_peak={late['query_peak_bytes'] / (1 << 20):.1f}MiB vram_ratio={vram_ratio:.2f}x | "
        f"late_gather={late['late_mat_payload_gather_rows']}/{late['late_mat_payload_gather_cols']}cols "
        f"eager_gather={eager['late_mat_payload_gather_rows']}/{eager['late_mat_payload_gather_cols']}cols"
    )

    assert late["late_mat_deferred_cols"] >= 30, late
    assert eager["late_mat_deferred_cols"] == 0, eager
    assert late["late_mat_payload_gather_rows"] == late["late_mat_payload_gather_cols"] * 50, late
    assert eager["late_mat_payload_gather_rows"] >= 30 * 1_000_000, eager

    under_sanitizer = bool(
        os.environ.get("NV_SANITIZER_INJECTION_PORT_BASE")
        or "sanitizer" in os.environ.get("NVTX_INJECTION64_PATH", "").lower()
        or "sanitizer" in os.environ.get("LD_PRELOAD", "").lower()
    )
    if not under_sanitizer:
        assert speedup >= 3.0, (
            f"Expected >= 3.0x speedup ({backend}, DS={int(disable_spec)}), "
            f"got {speedup:.2f}x (eager={eager['median_ms']:.2f}ms, late={late['median_ms']:.2f}ms)"
        )
    else:
        assert speedup > 1.0, (
            f"Expected > 1.0x speedup under sanitizer ({backend}, DS={int(disable_spec)}), "
            f"got {speedup:.2f}x"
        )
    assert vram_ratio >= 3.0, (
        f"Expected >= 3.0x lower peak VRAM ({backend}, DS={int(disable_spec)}), "
        f"got {vram_ratio:.2f}x (eager={eager['query_peak_bytes']}, late={late['query_peak_bytes']})"
    )


def _build_edge_matrix_fixture(base_dir: Path, device: int) -> tuple[Path, Path]:
    """Build multi-table join/edge fixture with NULLs, unmatched keys, dict+native strings, and fixed cols."""
    db_path = base_dir / "edge_matrix.db"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE t_fact AS
            SELECT
                CAST(i AS BIGINT) AS fid,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST(i % 2500 AS INTEGER) END AS k1,
                CAST((i * 3) % 1500 AS INTEGER) AS k2,
                CAST(i % 50 AS INTEGER) AS f_filt,
                CAST(i * 10 AS BIGINT) AS f_val,
                CASE WHEN i % 7 = 0 THEN NULL ELSE CAST(i % 1000 AS INTEGER) END AS f_null_i,
                CAST((i % 300) * 0.5 AS DOUBLE) AS f_dbl,
                'f_dict_' || CAST(i % 37 AS VARCHAR) AS f_sdict,
                CASE WHEN i % 9 = 0 THEN NULL ELSE 'f_nat_' || CAST(i AS VARCHAR) || '_long_tail' END AS f_snat
            FROM range(20000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE t_dim1 AS
            SELECT
                CAST(i * 2 AS INTEGER) AS d1k,
                CAST(i % 40 AS INTEGER) AS d1_filt,
                CAST(i * 100 AS BIGINT) AS d1_val,
                CASE WHEN i % 5 = 0 THEN NULL ELSE CAST(i % 700 AS SMALLINT) END AS d1_sm,
                'd1_dict_' || CAST(i % 29 AS VARCHAR) AS d1_sdict,
                CASE WHEN i % 6 = 0 THEN NULL ELSE 'd1_nat_' || CAST(i AS VARCHAR) || '_ext_payload' END AS d1_snat
            FROM range(1600) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE t_dim2 AS
            SELECT
                CAST(i * 3 AS INTEGER) AS d2k,
                CAST(i * 7 AS BIGINT) AS d2_val,
                'd2_dict_' || CAST(i % 19 AS VARCHAR) AS d2_sdict,
                CASE WHEN i % 8 = 0 THEN NULL ELSE 'd2_nat_' || CAST(i AS VARCHAR) || '_chain' END AS d2_snat
            FROM range(700) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    shell_db = _export_companion_tzdb(
        device, db_path, base_dir / "tzdb_edge", ["t_fact", "t_dim1", "t_dim2"]
    )
    return db_path, shell_db


@pytest.fixture(scope="module")
def edge_matrix_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")
    base_dir = tmp_path_factory.mktemp("p2_1_edge")
    duck_db, tzdb_shell = _build_edge_matrix_fixture(base_dir, device)
    return {"device": device, "duck_db": duck_db, "tzdb_shell": tzdb_shell}


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("backend", ["duckdb_flat", "tzdb_compressed"])
def test_join_late_mat_all_join_kinds_and_edge_matrix(
    edge_matrix_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    backend: str,
) -> None:
    """Comprehensive parity + VRAM-leak stress matrix across all join kinds & downstream ops."""
    device = edge_matrix_fixture["device"]
    duck_db = edge_matrix_fixture["duck_db"]
    db_path = duck_db if backend == "duckdb_flat" else edge_matrix_fixture["tzdb_shell"]

    monkeypatch.delenv("TENZZA_LATE_MAT_LINEAGE", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    queries: list[tuple[str, str, bool]] = [
        # (name, sql, sort_result)
        (
            "inner_topn",
            """
            SELECT f.fid, f.f_val + d.d1_val AS tot, f.f_null_i, f.f_dbl, f.f_sdict, f.f_snat,
                   d.d1_sm, d.d1_sdict, d.d1_snat
            FROM t_fact f INNER JOIN t_dim1 d ON f.k1 = d.d1k
            WHERE f.f_filt >= 10
            ORDER BY tot DESC, f.fid ASC
            LIMIT 50
            """,
            False,
        ),
        (
            "left_sentinel_isnull_coalesce",
            """
            SELECT f.fid, f.f_null_i, f.f_sdict, f.f_snat,
                   d.d1k, d.d1_val, d.d1_sm, d.d1_sdict, d.d1_snat,
                   (d.d1_sm IS NULL) AS sm_is_null,
                   (d.d1_sdict IS NULL) AS sdict_is_null,
                   (d.d1_snat IS NULL) AS snat_is_null,
                   COALESCE(d.d1_val, -999) AS coal_val,
                   COALESCE(d.d1_sdict, 'MISSING_DICT') AS coal_sdict,
                   COALESCE(d.d1_snat, 'MISSING_NAT') AS coal_snat
            FROM t_fact f LEFT JOIN t_dim1 d ON f.k1 = d.d1k
            WHERE f.fid < 4000
            ORDER BY f.fid ASC
            LIMIT 80
            """,
            False,
        ),
        (
            "right_outer_topn",
            """
            SELECT f.fid, f.f_val, f.f_sdict, f.f_snat, d.d1k, d.d1_val, d.d1_sdict, d.d1_snat,
                   COALESCE(f.f_val, -1) AS coal_fval,
                   COALESCE(f.f_sdict, 'NO_FACT') AS coal_fsdict
            FROM t_fact f RIGHT JOIN t_dim1 d ON f.k1 = d.d1k
            WHERE d.d1k >= 2000
            ORDER BY d.d1k ASC, f.fid ASC NULLS LAST
            LIMIT 80
            """,
            False,
        ),
        (
            "full_outer_sentinel_coalesce",
            """
            SELECT COALESCE(f.fid, -1) AS fid_c, COALESCE(d.d1k, -1) AS d1k_c,
                   f.f_null_i, f.f_sdict, f.f_snat,
                   d.d1_sm, d.d1_sdict, d.d1_snat,
                   (f.f_sdict IS NULL) AS fl_null,
                   (d.d1_sdict IS NULL) AS dr_null
            FROM (SELECT * FROM t_fact WHERE fid < 2000) f
            FULL OUTER JOIN (SELECT * FROM t_dim1 WHERE d1k < 3200) d
              ON f.k1 = d.d1k
            ORDER BY fid_c ASC, d1k_c ASC
            LIMIT 100
            """,
            False,
        ),
        (
            "semi_join_topn",
            """
            SELECT f.fid, f.f_val, f.f_null_i, f.f_dbl, f.f_sdict, f.f_snat
            FROM t_fact f
            WHERE EXISTS (SELECT 1 FROM t_dim1 d WHERE d.d1k = f.k1 AND d.d1_filt < 20)
            ORDER BY f.fid DESC
            LIMIT 50
            """,
            False,
        ),
        (
            "anti_join_topn",
            """
            SELECT f.fid, f.f_val, f.f_null_i, f.f_dbl, f.f_sdict, f.f_snat
            FROM t_fact f
            WHERE NOT EXISTS (SELECT 1 FROM t_dim1 d WHERE d.d1k = f.k1 AND d.d1_filt < 20)
            ORDER BY f.fid ASC
            LIMIT 50
            """,
            False,
        ),
        (
            "four_level_chained_gather_topn",
            """
            SELECT f.fid, f.f_val + d1.d1_val + d2.d2_val AS s,
                   f.f_null_i, f.f_dbl, f.f_sdict, f.f_snat,
                   d1.d1_sm, d1.d1_sdict, d1.d1_snat,
                   d2.d2_val, d2.d2_sdict, d2.d2_snat
            FROM (SELECT * FROM t_fact WHERE f_filt >= 5) f
            INNER JOIN (SELECT * FROM t_dim1 WHERE d1_filt < 35) d1 ON f.k1 = d1.d1k
            INNER JOIN t_dim2 d2 ON f.k2 = d2.d2k
            WHERE (f.f_val + d1.d1_val) > 1000
            ORDER BY s DESC, f.fid ASC
            LIMIT 50
            """,
            False,
        ),
        (
            "zero_row_join_output",
            """
            SELECT f.fid, f.f_sdict, f.f_snat, d.d1_val, d.d1_sdict, d.d1_snat
            FROM t_fact f INNER JOIN t_dim1 d ON f.k1 = d.d1k
            WHERE f.f_filt > 999
            ORDER BY f.fid ASC
            LIMIT 50
            """,
            False,
        ),
        (
            "one_row_join_output",
            """
            SELECT f.fid, f.f_val, f.f_sdict, f.f_snat, d.d1_val, d.d1_sdict, d.d1_snat
            FROM t_fact f INNER JOIN t_dim1 d ON f.k1 = d.d1k
            WHERE f.fid = 2
            ORDER BY f.fid ASC
            LIMIT 50
            """,
            False,
        ),
        (
            "union_all_deferred_joins",
            """
            SELECT fid, f_sdict, d1_sdict, d1_val FROM (
                SELECT f.fid, f.f_sdict, d.d1_sdict, d.d1_val
                FROM t_fact f INNER JOIN t_dim1 d ON f.k1 = d.d1k
                WHERE f.fid < 1000
                UNION ALL
                SELECT f.fid, f.f_sdict, d.d1_sdict, d.d1_val
                FROM t_fact f LEFT JOIN t_dim1 d ON f.k1 = d.d1k
                WHERE f.fid >= 1000 AND f.fid < 1500
            ) u
            ORDER BY fid ASC, d1_val ASC NULLS LAST
            LIMIT 100
            """,
            False,
        ),
        (
            "group_by_over_deferred_join",
            """
            SELECT d.d1_sdict, COUNT(*) AS cnt, SUM(f.f_val) AS sum_f, MIN(f.f_snat) AS min_s
            FROM t_fact f LEFT JOIN t_dim1 d ON f.k1 = d.d1k
            WHERE f.f_filt < 30
            GROUP BY d.d1_sdict
            ORDER BY cnt DESC, d.d1_sdict ASC NULLS LAST
            LIMIT 40
            """,
            False,
        ),
        (
            "window_over_deferred_join",
            """
            SELECT fid, d1_sdict, f_val, rn, running_sum FROM (
                SELECT f.fid, d.d1_sdict, f.f_val,
                       ROW_NUMBER() OVER (PARTITION BY d.d1_sdict ORDER BY f.fid ASC) AS rn,
                       SUM(f.f_val) OVER (PARTITION BY d.d1_sdict ORDER BY f.fid ASC) AS running_sum
                FROM t_fact f INNER JOIN t_dim1 d ON f.k1 = d.d1k
                WHERE f.fid < 3000
            ) w
            WHERE rn <= 3
            ORDER BY d1_sdict ASC, rn ASC
            """,
            False,
        ),
        (
            "order_by_without_limit",
            """
            SELECT f.fid, f.f_val, f.f_sdict, d.d1_val, d.d1_sdict, d.d1_snat
            FROM t_fact f INNER JOIN t_dim1 d ON f.k1 = d.d1k
            WHERE f.fid < 6000
            ORDER BY f.fid ASC
            """,
            False,
        ),
        (
            "direct_emit_large_unfiltered_join",
            """
            SELECT f.fid, f.f_val, f.f_null_i, f.f_sdict, f.f_snat,
                   d.d1_val, d.d1_sm, d.d1_sdict, d.d1_snat
            FROM t_fact f LEFT JOIN t_dim1 d ON f.k1 = d.d1k
            WHERE f.fid < 12000
            """,
            True,
        ),
    ]

    ref = duckdb.connect(str(duck_db), read_only=True, config={"threads": "4"})
    expected_map: dict[str, list[tuple[Any, ...]]] = {}
    try:
        for name, sql, sort_res in queries:
            rows = ref.execute(sql).fetchall()
            expected_map[name] = sorted(rows, key=lambda r: r[0]) if sort_res else rows
    finally:
        ref.close()

    con = tenzza.connect(str(db_path), read_only=True, mode="gpu", device=device)
    try:
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        con.execute("SET tenzza_profile = true")
        if backend == "tzdb_compressed":
            for t in ("t_fact", "t_dim1", "t_dim2"):
                con.execute(f"SELECT COUNT(*) FROM {t}").fetchall()
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])

        for name, sql, sort_res in queries:
            got = con.execute(sql).fetchall()
            if sort_res:
                got = sorted(got, key=lambda r: r[0])
            assert got == expected_map[name], (
                f"Parity mismatch in {name} ({backend}, DS={int(disable_spec)})"
            )
            if name == "left_sentinel_isnull_coalesce":
                assert any(r[9] is True and r[10] is True and r[11] is True for r in got), (
                    "Expected unmatched LEFT JOIN NULL sentinels on fixed/dict/native cols"
                )
                assert any(r[12] == -999 and r[13] == "MISSING_DICT" and r[14] == "MISSING_NAT" for r in got)
            elif name == "zero_row_join_output":
                assert len(got) == 0
            elif name == "one_row_join_output":
                assert len(got) == 1
            elif name == "direct_emit_large_unfiltered_join":
                assert len(got) == 12000
            _assert_clean_gpu_query(con, ev_before, disable_spec)
    finally:
        con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_in_memory_flat_table_lineage_parity_and_telemetry(
    monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    """Verify Class B TableLineage deferral directly on pure :memory: DuckDB flat tables."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    monkeypatch.delenv("TENZZA_LATE_MAT_LINEAGE", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    f_cols = ", ".join(f"CAST((i * {c + 3}) % 10000 AS BIGINT) AS ff{c}" for c in range(12))
    f_strs = ", ".join(
        f"'mem_f_{c}_' || CAST(i % 500 AS VARCHAR) || '_payload_0123456789abcdef' AS fs{c}"
        for c in range(6)
    )
    d_cols = ", ".join(f"CAST((i * {c + 5}) % 8000 AS BIGINT) AS df{c}" for c in range(8))
    d_strs = ", ".join(
        f"'mem_d_{c}_' || CAST(i % 300 AS VARCHAR) || '_dim_payload_0123456789' AS ds{c}"
        for c in range(4)
    )
    sql = (
        "SELECT f.fid, d.dk, f.f_rank + d.d_bonus AS sc, "
        + ", ".join(f"f.ff{c}" for c in range(12))
        + ", "
        + ", ".join(f"d.df{c}" for c in range(8))
        + ", "
        + ", ".join(f"f.fs{c}" for c in range(6))
        + ", "
        + ", ".join(f"d.ds{c}" for c in range(4))
        + " FROM mem_fact f INNER JOIN mem_dim d ON f.fk = d.dk "
        "WHERE f.f_filt >= 5 ORDER BY sc DESC, f.fid ASC LIMIT 50"
    )

    con = tenzza.connect(":memory:", mode="gpu", device=device)
    ref = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        for c_conn in (con, ref):
            c_conn.execute(
                f"CREATE TABLE mem_fact AS SELECT CAST(i AS BIGINT) AS fid, "
                f"CAST(i % 10000 AS INTEGER) AS fk, CAST(i % 100 AS INTEGER) AS f_filt, "
                f"CAST((i * 19) % 50000 AS BIGINT) AS f_rank, {f_cols}, {f_strs} "
                f"FROM range(80000) t(i)"
            )
            c_conn.execute(
                f"CREATE TABLE mem_dim AS SELECT CAST(i AS INTEGER) AS dk, "
                f"CAST((i * 7) % 25000 AS BIGINT) AS d_bonus, {d_cols}, {d_strs} "
                f"FROM range(10000) t(i)"
            )
        expected = ref.execute(sql).fetchall()
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        con.execute("SET tenzza_profile = true")
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])

        got = con.execute(sql).fetchall()
        assert got == expected
        prof = _assert_clean_gpu_query(con, ev_before, disable_spec)
        assert int(prof.get("late_mat_deferred_cols", 0)) >= 30, prof
        assert int(prof.get("late_mat_row_id_shares", 0)) >= 20, prof
        assert int(prof.get("late_mat_row_id_composes", 0)) <= 6, prof
        gcols = int(prof.get("late_mat_payload_gather_cols", 0))
        grows = int(prof.get("late_mat_payload_gather_rows", 0))
        assert gcols >= 30 and grows == gcols * 50, prof
    finally:
        con.close()
        ref.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_tzdb_sip_probe_masked_overflow_and_cast_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    """P1-1: .tzdb SIP probe must never throw on masked-out overflowing arithmetic or casts."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    monkeypatch.delenv("TENZZA_LATE_MAT_LINEAGE", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    src_db = tmp_path / f"p1_1_sip_src_ds{int(disable_spec)}.db"
    tzdb_dir = tmp_path / f"p1_1_sip_tzdb_ds{int(disable_spec)}"
    con_mk = duckdb.connect(str(src_db), config={"threads": "4"})
    try:
        # 300K rows spans multiple .tzdb row groups so SIP RG pruning + LoadPrunedTzdbProbeTable fires.
        # Dead rows (flag = 0) intentionally hold INT32_MAX (overflows x * 1000) and non-numeric strings.
        con_mk.execute(
            """
            CREATE TABLE sip_probe AS
            SELECT
                CAST(i AS BIGINT) AS pid,
                CAST(i % 60000 AS INTEGER) AS pk,
                CAST(CASE WHEN i % 4 = 0 THEN 1 ELSE 0 END AS INTEGER) AS flag,
                CAST(CASE WHEN i % 4 = 0 THEN (i % 500) + 1 ELSE 2147483647 END AS INTEGER) AS x_i32,
                CASE WHEN i % 4 = 0 THEN CAST((i % 200) + 1 AS VARCHAR) ELSE 'NOT_AN_INT' END AS s_num,
                'probe_dict_' || CAST(i % 41 AS VARCHAR) AS p_dict,
                'probe_nat_' || CAST(i AS VARCHAR) || '_tail' AS p_nat
            FROM range(300000) t(i)
            """
        )
        con_mk.execute(
            """
            CREATE TABLE sip_build AS
            SELECT
                CAST(i AS INTEGER) AS bk,
                CAST(i * 10 AS BIGINT) AS bval,
                'build_label_' || CAST(i % 33 AS VARCHAR) AS b_str
            FROM range(5000) t(i)
            """
        )
        con_mk.execute("CHECKPOINT")
    finally:
        con_mk.close()

    shell_db = _export_companion_tzdb(device, src_db, tzdb_dir, ["sip_probe", "sip_build"])
    queries = [
        """
        SELECT p.pid, p.x_i32 * 1000 AS scaled, p.p_dict, p.p_nat, b.bval, b.b_str
        FROM sip_probe p
        INNER JOIN sip_build b ON p.pk = b.bk
        WHERE p.flag = 1 AND (p.x_i32 * 1000) > 50000
        ORDER BY p.pid ASC
        LIMIT 50
        """,
        """
        SELECT p.pid, CAST(p.s_num AS INTEGER) AS parsed, p.p_dict, b.bval
        FROM sip_probe p
        INNER JOIN sip_build b ON p.pk = b.bk
        WHERE p.flag = 1 AND CAST(p.s_num AS INTEGER) > 100
        ORDER BY p.pid ASC
        LIMIT 50
        """,
    ]

    ref = duckdb.connect(str(src_db), read_only=True, config={"threads": "4"})
    try:
        expected = [ref.execute(q).fetchall() for q in queries]
    finally:
        ref.close()

    con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        con.execute("SET tenzza_profile = true")
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])
        for q, exp in zip(queries, expected):
            got = con.execute(q).fetchall()
            assert got == exp
            _assert_clean_gpu_query(con, ev_before, disable_spec)
    finally:
        con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_deferred_lineage_tzdb_temporal_ops_zero_fallback(
    monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    """P1-3: TZDB date_trunc / timezone / extract / strftime on DeferredLineage TIMESTAMPTZ columns."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    monkeypatch.delenv("TENZZA_LATE_MAT_LINEAGE", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    queries = [
        """
        SELECT
            f.fid,
            date_trunc('hour', f.ts) AS hr,
            timezone('America/New_York', f.ts) AS ny_ts,
            extract('hour' FROM f.ts) AS hr_num,
            strftime(f.ts, '%Y-%m-%d %H') AS fmt_ts,
            d.dlabel
        FROM tz_fact f
        INNER JOIN tz_dim d ON f.fk = d.dk
        WHERE f.fid < 12000
        ORDER BY f.fid ASC
        LIMIT 50
        """,
        """
        SELECT
            f.fid,
            date_trunc('day', d.d_ts) AS d_day,
            strftime(d.d_ts, '%Y-%m-%d') AS d_fmt,
            f.flabel
        FROM tz_fact f
        LEFT JOIN tz_dim d ON f.fk = d.dk
        WHERE f.fid < 8000
        ORDER BY f.fid ASC
        LIMIT 60
        """,
    ]

    con = tenzza.connect(":memory:", mode="gpu", device=device)
    ref = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        for c_conn in (con, ref):
            c_conn.execute("SET TimeZone = 'UTC'")
            c_conn.execute(
                """
                CREATE TABLE tz_fact AS
                SELECT
                    CAST(i AS BIGINT) AS fid,
                    CAST(i % 4000 AS INTEGER) AS fk,
                    CASE WHEN i % 13 = 0 THEN NULL
                         ELSE TIMESTAMPTZ '2024-01-01 00:00:00+00' + to_minutes(CAST((i * 17) % 500000 AS BIGINT))
                    END AS ts,
                    'flab_' || CAST(i % 50 AS VARCHAR) AS flabel
                FROM range(20000) t(i)
                """
            )
            c_conn.execute(
                """
                CREATE TABLE tz_dim AS
                SELECT
                    CAST(i * 2 AS INTEGER) AS dk,
                    TIMESTAMPTZ '2024-06-01 00:00:00+00' + to_hours(CAST(i % 1000 AS BIGINT)) AS d_ts,
                    'dlab_' || CAST(i % 30 AS VARCHAR) AS dlabel
                FROM range(2000) t(i)
                """
            )
        expected = [ref.execute(q).fetchall() for q in queries]
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        con.execute("SET tenzza_profile = true")
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])
        for q, exp in zip(queries, expected):
            got = con.execute(q).fetchall()
            assert got == exp
            _assert_clean_gpu_query(con, ev_before, disable_spec)
    finally:
        con.close()
        ref.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_mixed_storeref_and_deferred_lineage_tiny_slice_gather(
    edge_matrix_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    """P1-4: Mixed .tzdb StoreRef + flat DeferredLineage tiny selective filter & LIMIT 10."""
    device = edge_matrix_fixture["device"]
    duck_db = edge_matrix_fixture["duck_db"]
    shell_db = edge_matrix_fixture["tzdb_shell"]

    monkeypatch.delenv("TENZZA_LATE_MAT_LINEAGE", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    # CTE produces flat columns (DeferredLineage after join), joined against .tzdb StoreRef t_fact;
    # non-pushable post-join filter referencing BOTH sides narrows 20K -> ~40 rows
    # (directly exercising tiny_flat_cutoff inside the mixed StoreRef + DeferredLineage path).
    sql = """
        WITH flat_dim AS (
            SELECT
                d1k,
                d1_val + 7 AS d1_calc_i64,
                d1_val * 2 AS d1_calc2_i64,
                d1_sdict || '_flat' AS d1_calc_str
            FROM t_dim1
        ),
        joined AS (
            SELECT
                f.fid, f.f_val, f.f_null_i, f.f_sdict, f.f_snat,
                fd.d1_calc_i64, fd.d1_calc2_i64, fd.d1_calc_str
            FROM t_fact f
            LEFT JOIN flat_dim fd ON f.k1 = fd.d1k
        )
        SELECT *
        FROM joined
        WHERE (fid + COALESCE(d1_calc_i64, 0)) % 500 = 17
        ORDER BY fid ASC
        LIMIT 10
    """

    ref = duckdb.connect(str(duck_db), read_only=True, config={"threads": "4"})
    try:
        expected = ref.execute(sql).fetchall()
    finally:
        ref.close()
    assert len(expected) == 10

    con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        con.execute("SET tenzza_profile = true")
        for t in ("t_fact", "t_dim1"):
            con.execute(f"SELECT COUNT(*) FROM {t}").fetchall()
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])
        got = con.execute(sql).fetchall()
        assert got == expected
        prof = _assert_clean_gpu_query(con, ev_before, disable_spec)
        assert int(prof.get("late_mat_row_id_composes", 0)) <= 6, prof
    finally:
        con.close()
