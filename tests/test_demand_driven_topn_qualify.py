# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Slice P2-2 (AC-4.2):
Universal DS=0/1 Demand-Driven TOP_N / QUALIFY Late Materialization
& Direct GPU RowIdPointLookup verification suite.

Verifies in BOTH DS=0 (Tier2Spec) and DS=1 (Tier1Base):
  1. Removal of the >= 6 GiB VRAM headroom bypass for QUALIFY late materialization.
  2. Universal DS=0/1 demand-driven TOP_N (cold .tzdb, warm .tzdb, DuckDB flat):
     - Cold .tzdb payload columns are NOT loaded into GpuColumnStore (both default
       optimizer and disabled_optimizers='late_materialization')
     - Full-sort (!use_topn_mode / TENZZA_FORCE_VARIANT=sort.v2_multi_key_gpu)
       slices d_out_ids BEFORE GatherTableProjected / peeled projection
     - Non-order projection expressions evaluate strictly on K winning rows while
       preserving exact DuckDB SQL error semantics (throwing cast / error())
  3. Universal DS=0/1 QUALIFY ROW_NUMBER()/RANK()/DENSE_RANK() late materialization:
     - Active regardless of VRAM headroom (> 6 GiB free VRAM)
     - Partitioned & unpartitioned, cold .tzdb, warm .tzdb, and DuckDB flat
     - Handles ties, NULL partition/order keys, empty groups, 0 survivors, empty table
  4. Direct GPU RowIdPointLookup join over GPU-resident .tzdb & DuckDB tables:
     - Direct GPU GatherTableProjected over StoreRef (0 CPU fallbacks, 0 D2H/H2D
       round-trip for GPU-resident tables, clean fallback when cold)
     - Matches, duplicates, negative/OOB, NULL, all-NULL/all-OOB/empty 0-row lookups
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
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
from tenzza._probe import detect_gpu_device  # noqa: E402

_TIER2_LEAK_TOKENS = (
    "agg.a0_tree_rle",
    "agg.a1_smem_direct",
    "agg.a2_smem_spill",
    "agg.a3_compressed_preagg",
    "agg.a7_bloom_topk",
    "agg.a8_unordered_limit",
    "agg.u1_storage_minmax",
    "res_fixed",
    "local_dict",
    "join.j1_broadcast",
    "join.j1_smem_broadcast",
    "join.j4_semi_bloom",
    "join.j7_sort_merge_range",
    "join.partitioned_zeromat",
    "zeromat",
    "str.s1_compressed",
    "str.s4_lex_dict_lut",
    "str.s5_bloom_topk",
    "str.fused_chain",
    "str.fused_regexp_replace",
    "str.short_key128",
    "expr.e0",
    "expr.e1_lift",
    "expr.e2_tilelang_aot",
    "expr.e4_microtile",
    "expr.e5_jit",
    "expr.tiny_alu",
    "sort.tiny_alu_topn",
    "sort.radix_topn",
)

_N_ROWS = 100_000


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
    device: int,
    src_db: Path,
    tzdb_dir: Path,
    shell_tables: list[str],
    tzdb_tables: list[str],
) -> Path:
    tzdb_dir.mkdir(parents=True, exist_ok=True)
    shell_db = tzdb_dir / "p2_2_shell.db"
    _create_companion_shell_db(shell_db, src_db, shell_tables)
    con = tenzza.connect(str(src_db), mode="gpu", device=device)
    try:
        for tbl in tzdb_tables:
            out_path = tzdb_dir / f"{tbl}.tzdb"
            con.execute(
                f"SELECT * FROM tenzza_write_tzdb(?, '{tbl}', 'SELECT * FROM {tbl}', 'auto')",
                [str(out_path)],
            ).fetchall()
    finally:
        con.close()
    return shell_db


def _clone_cold_tzdb_dir(
    src_tzdb_dir: Path, dst_dir: Path, tzdb_tables: list[str]
) -> Path:
    """Copy shell .db + .tzdb files to a unique directory -> fresh table_hash (100% cold)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_shell = dst_dir / "p2_2_shell.db"
    shutil.copy2(src_tzdb_dir / "p2_2_shell.db", dst_shell)
    for tbl in tzdb_tables:
        shutil.copy2(src_tzdb_dir / f"{tbl}.tzdb", dst_dir / f"{tbl}.tzdb")
    return dst_shell


def _memory_stats(con) -> dict[str, int]:
    row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in con.description]
    return {cols[i]: int(row[i]) for i in range(len(cols))}


def _configure_ds(
    con,
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    force_variant: str = "",
) -> None:
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    if force_variant:
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", force_variant)
    else:
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    con.execute(
        f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
    )
    con.execute("SET tenzza_profile = true")


def _assert_clean_gpu_query(
    con, evictions_before: int, disable_spec: bool
) -> dict[str, Any]:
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


def _force_load_all_payload_cols(con, table: str = "wide_t") -> None:
    con.execute(
        f"""
        SELECT
            SUM(p_fix0 + p_fix1 + p_fix2 + p_fix3),
            SUM(p_fix4 + p_fix5),
            SUM(
                LENGTH(COALESCE(p_str0, '')) + LENGTH(COALESCE(p_str1, '')) +
                LENGTH(COALESCE(p_str2, '')) + LENGTH(COALESCE(p_str3, '')) +
                LENGTH(COALESCE(p_str4, '')) + LENGTH(COALESCE(p_str5, ''))
            )
        FROM {table}
        """
    ).fetchall()


def _duckdb_oracle_batch(duck_db: Path, queries: dict[str, str]) -> dict[str, list[tuple]]:
    ref = duckdb.connect(str(duck_db), read_only=True, config={"threads": "4"})
    try:
        return {k: ref.execute(sql).fetchall() for k, sql in queries.items()}
    finally:
        ref.close()


_TOPN_WIDE_SQL = """
    SELECT
        id, score,
        p_fix0, p_fix1, p_fix2, p_fix3, p_fix4, p_fix5,
        p_str0, p_str1, p_str2, p_str3, p_str4, p_str5,
        UPPER(p_str0) || '_tag' AS expr_u0,
        SUBSTRING(p_str2, 1, 18) AS expr_s2,
        p_fix4 * 7.0 + p_fix5 AS expr_f45
    FROM wide_t
    ORDER BY score DESC, id ASC
    LIMIT 50
"""

_TOPN_OFFSET_SQL = """
    SELECT
        id, score,
        p_fix0, p_fix1, p_fix2, p_fix3, p_fix4, p_fix5,
        p_str0, p_str1, p_str2, p_str3, p_str4, p_str5,
        UPPER(p_str1) AS expr_u1,
        p_fix4 - p_fix5 AS expr_f45
    FROM wide_t
    WHERE filt_col >= 10
    ORDER BY score DESC, id ASC
    LIMIT 50 OFFSET 10
"""

_TOPN_VARCHAR_KEY_SQL = """
    SELECT id, str_key, p_str0, p_str3, UPPER(p_str1) || ':' || CAST(p_fix0 AS VARCHAR)
    FROM wide_t
    ORDER BY str_key DESC, id ASC
    LIMIT 50 OFFSET 5
"""

_TOPN_DEC128_KEY_SQL = """
    SELECT id, dec_key, p_fix0, p_str0, LOWER(p_str2)
    FROM wide_t
    ORDER BY dec_key DESC, id ASC
    LIMIT 50
"""

_QUALIFY_RN_SQL = """
    SELECT
        id, grp, score,
        p_fix0, p_fix1, p_fix2, p_fix3, p_fix4, p_fix5,
        p_str0, p_str1, p_str2, p_str3, p_str4, p_str5,
        UPPER(p_str0) AS u_s0,
        p_fix4 + p_fix5 AS sum_f45
    FROM wide_t
    QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score DESC, id ASC) <= 2
    ORDER BY grp NULLS LAST, score DESC, id ASC
"""

_QUALIFY_RANK_SQL = """
    SELECT
        id, grp, tie_score,
        p_fix0, p_fix1, p_fix2, p_fix3, p_fix4, p_fix5,
        p_str0, p_str1, p_str2, p_str3, p_str4, p_str5
    FROM wide_t
    WHERE filt_col < 5
    QUALIFY RANK() OVER (PARTITION BY grp ORDER BY tie_score DESC NULLS LAST, id ASC) <= 2
    ORDER BY grp NULLS LAST, tie_score DESC NULLS LAST, id ASC
"""

_QUALIFY_DENSE_RANK_SQL = """
    SELECT
        id, grp, tie_score,
        p_fix0, p_fix1, p_fix2, p_fix3, p_fix4, p_fix5,
        p_str0, p_str1, p_str2, p_str3, p_str4, p_str5
    FROM wide_t
    WHERE filt_col < 2
    QUALIFY DENSE_RANK() OVER (PARTITION BY grp ORDER BY tie_score DESC NULLS LAST) = 1
    ORDER BY grp NULLS LAST, id ASC
"""

_QUALIFY_UNPART_SQL = """
    SELECT
        id, score,
        p_fix0, p_fix1, p_fix2, p_fix3, p_fix4, p_fix5,
        p_str0, p_str1, p_str2, p_str3, p_str4, p_str5,
        SUBSTRING(p_str2, 1, 16) AS sub_s2
    FROM wide_t
    QUALIFY ROW_NUMBER() OVER (ORDER BY score DESC, id ASC) <= 25
    ORDER BY score DESC, id ASC
"""

_QUALIFY_EQ1_NULLS_SQL = """
    SELECT id, grp, tie_score, p_fix0, p_fix1, p_str0, p_str1, p_str2, p_str3
    FROM wide_t
    QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY tie_score ASC NULLS FIRST, id DESC) = 1
    ORDER BY grp NULLS FIRST, id ASC
"""

_QUALIFY_LT3_SQL = """
    SELECT id, grp, score, p_fix0, p_str0, p_str2, UPPER(p_str1)
    FROM wide_t
    QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score ASC, id ASC) < 3
    ORDER BY grp NULLS LAST, score ASC, id ASC
"""

_ROWID_INNER_SQL = """
    SELECT k.target_rid, k.weight, w.id, w.score, w.p_fix0, w.p_fix4, w.p_str0, w.p_str2
    FROM wide_t w
    INNER JOIN lookup_keys k ON w.rowid = k.target_rid
    ORDER BY k.target_rid, k.weight
"""

_ROWID_PROJ_RESID_SQL = """
    SELECT w.rowid AS rid, k.weight, UPPER(w.p_str0) AS u0, w.p_fix0 + k.weight AS adj
    FROM wide_t w
    INNER JOIN lookup_keys k ON w.rowid = k.target_rid
    WHERE w.p_fix0 >= 0 AND (w.p_fix0 + k.weight) > 25
    ORDER BY rid, k.weight
"""

_ROWID_SEMI_SQL = """
    SELECT w.id, w.p_fix0, w.p_str0, w.p_str2
    FROM wide_t w
    WHERE w.rowid IN (SELECT target_rid FROM lookup_keys)
    ORDER BY w.id
"""

_ROWID_COLD_SQL = """
    SELECT k.target_rid, k.weight, w.id, w.p_fix0, w.p_str0, w.p_str2
    FROM wide_t w
    INNER JOIN lookup_keys k ON w.rowid = k.target_rid
    ORDER BY k.target_rid, k.weight
"""


@pytest.fixture(scope="module")
def p2_2_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    base_dir = tmp_path_factory.mktemp("p2_2_demand_driven")
    duck_db = base_dir / "wide_p2_2.db"

    fix_cols = [
        f"CAST((i * {7 + c * 3}) % {10000 + c * 97} AS BIGINT) AS p_fix{c}"
        for c in range(4)
    ] + [
        f"CAST(((i * {11 + c * 5}) % 50000) / 100.0 AS DOUBLE) AS p_fix{c}"
        for c in range(4, 6)
    ]
    str_cols = [
        (
            f"'dict_grp_{c}_' || CAST(i % {32 + c * 11} AS VARCHAR) || "
            f"'_wide_payload_segment_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'"
            if c < 2
            else (
                f"CASE WHEN i % 23 = {c} THEN NULL "
                f"ELSE 'https://tenzza.local/p2_2/col_{c}/row=' || CAST((i * 19 + {c}) AS VARCHAR) || "
                f"'?blob=alpha_beta_gamma_delta_epsilon_zeta_eta_theta_iota_kappa_lambda_mu_0123456789abcdef' END"
            )
        )
        + f" AS p_str{c}"
        for c in range(6)
    ]

    con = duckdb.connect(str(duck_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE wide_t AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CASE WHEN i % 37 = 0 THEN NULL ELSE CAST(i % 25 AS INTEGER) END AS grp,
                CAST((i * 131 + 17) % 1000000 AS BIGINT) AS score,
                CASE WHEN i % 41 = 0 THEN NULL ELSE CAST((i * 13) % 40 AS INTEGER) END AS tie_score,
                CAST(i % 100 AS INTEGER) AS filt_col,
                CAST(((i * 29) % 500000) / 100.0 AS DECIMAL(24, 2)) AS dec_key,
                'key_' || LPAD(CAST((i * 17) % 50000 AS VARCHAR), 6, '0') AS str_key,
                CASE WHEN i = 12345 THEN 'not_an_int' ELSE CAST(i % 1000 AS VARCHAR) END AS maybe_bad_int,
                {", ".join(fix_cols)},
                {", ".join(str_cols)}
            FROM range({_N_ROWS}) t(i)
            """
        )
        con.execute(
            "CREATE TABLE empty_t AS SELECT id, grp, score, p_fix0, p_str0 FROM wide_t WHERE 1 = 0"
        )
        con.execute(
            f"""
            CREATE TABLE lookup_keys AS
            SELECT * FROM (VALUES
                (0::BIGINT, 10::INTEGER),
                (7::BIGINT, 20::INTEGER),
                (7::BIGINT, 21::INTEGER),
                (500::BIGINT, 30::INTEGER),
                (65535::BIGINT, 40::INTEGER),
                (65536::BIGINT, 50::INTEGER),
                ({_N_ROWS - 1}::BIGINT, 60::INTEGER),
                (-1::BIGINT, 70::INTEGER),
                (-999999::BIGINT, 71::INTEGER),
                ({_N_ROWS}::BIGINT, 80::INTEGER),
                ({_N_ROWS + 5000}::BIGINT, 81::INTEGER),
                (1125899906842624::BIGINT, 82::INTEGER),
                (NULL::BIGINT, 90::INTEGER)
            ) AS v(target_rid, weight)
            """
        )
        con.execute(
            f"""
            CREATE TABLE lookup_keys_oob_null AS
            SELECT * FROM (VALUES
                (-5::BIGINT, 1::INTEGER),
                ({_N_ROWS + 10}::BIGINT, 2::INTEGER),
                (NULL::BIGINT, 3::INTEGER)
            ) AS v(target_rid, weight)
            """
        )
        con.execute(
            "CREATE TABLE lookup_keys_empty AS SELECT target_rid, weight, 0::INTEGER AS extra_col FROM lookup_keys WHERE 1 = 0"
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    oracle = _duckdb_oracle_batch(
        duck_db,
        {
            "topn_wide": _TOPN_WIDE_SQL,
            "topn_offset": _TOPN_OFFSET_SQL,
            "topn_varchar_key": _TOPN_VARCHAR_KEY_SQL,
            "topn_dec128_key": _TOPN_DEC128_KEY_SQL,
            "qualify_rn": _QUALIFY_RN_SQL,
            "qualify_rank": _QUALIFY_RANK_SQL,
            "qualify_dense_rank": _QUALIFY_DENSE_RANK_SQL,
            "qualify_unpart": _QUALIFY_UNPART_SQL,
            "qualify_eq1_nulls": _QUALIFY_EQ1_NULLS_SQL,
            "qualify_lt3": _QUALIFY_LT3_SQL,
            "rowid_inner": _ROWID_INNER_SQL,
            "rowid_proj_resid": _ROWID_PROJ_RESID_SQL,
            "rowid_semi": _ROWID_SEMI_SQL,
            "rowid_cold": _ROWID_COLD_SQL,
        },
    )

    tzdb_dir = base_dir / "tzdb_master"
    tzdb_shell = _export_companion_tzdb(
        device,
        duck_db,
        tzdb_dir,
        shell_tables=["wide_t", "empty_t", "lookup_keys", "lookup_keys_oob_null", "lookup_keys_empty"],
        tzdb_tables=["wide_t", "lookup_keys", "lookup_keys_oob_null"],
    )

    return {
        "device": device,
        "base_dir": base_dir,
        "duck_db": duck_db,
        "tzdb_dir": tzdb_dir,
        "tzdb_shell": tzdb_shell,
        "oracle": oracle,
    }


# ---------------------------------------------------------------------------
# 1. Cold .tzdb Demand-Driven TOP_N (LIMIT, OFFSET, Full-Sort !use_topn_mode)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize(
    "case_name,oracle_key,sql,force_variant,disable_duck_lm",
    [
        ("topn_limit50", "topn_wide", _TOPN_WIDE_SQL, "", False),
        ("topn_limit50_nolm", "topn_wide", _TOPN_WIDE_SQL, "", True),
        ("topn_filter_offset", "topn_offset", _TOPN_OFFSET_SQL, "", True),
        ("topn_fullsort_non_topn_mode", "topn_offset", _TOPN_OFFSET_SQL, "sort.v2_multi_key_gpu", True),
    ],
)
def test_cold_tzdb_topn_defers_payload_columns_and_non_order_exprs(
    p2_2_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    case_name: str,
    oracle_key: str,
    sql: str,
    force_variant: str,
    disable_duck_lm: bool,
) -> None:
    """AC-4.2: Cold .tzdb TOP_N never loads cold payload columns in full (DS=0 & DS=1)."""
    device = p2_2_fixture["device"]
    expected = p2_2_fixture["oracle"][oracle_key]
    assert len(expected) == 50

    cold_dir = p2_2_fixture["base_dir"] / f"cold_{case_name}_ds{int(disable_spec)}"
    shell_db = _clone_cold_tzdb_dir(p2_2_fixture["tzdb_dir"], cold_dir, ["wide_t"])

    con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        _configure_ds(con, monkeypatch, disable_spec, force_variant=force_variant)
        if disable_duck_lm:
            con.execute("SET disabled_optimizers = 'late_materialization'")
        st_before = tenzza.storage_stats(con)
        res_before = int(st_before["resident_bytes"])
        ev_before = int(st_before["eviction_count"])

        got = con.execute(sql).fetchall()
        assert got == expected, f"Cold .tzdb TOP_N parity mismatch ({case_name}, DS={int(disable_spec)})"
        _assert_clean_gpu_query(con, ev_before, disable_spec)

        res_after_topn = int(tenzza.storage_stats(con)["resident_bytes"])
        cold_delta = max(0, res_after_topn - res_before)

        # Force-load all 12 wide payload columns to measure their full resident footprint.
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        _force_load_all_payload_cols(con, "wide_t")
        res_after_full = int(tenzza.storage_stats(con)["resident_bytes"])
        total_delta = res_after_full - res_before
        payload_delta = res_after_full - res_after_topn

        assert total_delta > 0, "Expected non-zero resident_bytes after full table load"
        assert cold_delta < total_delta * 0.25, (
            f"Cold .tzdb TOP_N eagerly loaded payload columns! "
            f"cold_delta={cold_delta}, total_delta={total_delta}, payload_delta={payload_delta}"
        )
        assert payload_delta > 3 * max(cold_delta, 1), (
            f"Expected payload cols to remain cold during TOP_N: "
            f"cold_delta={cold_delta}, payload_delta={payload_delta}"
        )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 2. Warm .tzdb & DuckDB Flat TOP_N: Non-Order Projection Deferral & Full-Sort
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("backend", ["duckdb_flat", "tzdb_warm"])
def test_warm_and_flat_topn_fullsort_slice_and_expr_deferral(
    p2_2_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    backend: str,
) -> None:
    """AC-4.2: TOP_N (both topn and !use_topn_mode full sort) slices d_out_ids BEFORE
    GatherTableProjected & peeled projection in both DS=0 and DS=1."""
    device = p2_2_fixture["device"]
    oracle = p2_2_fixture["oracle"]
    db_path = (
        p2_2_fixture["duck_db"] if backend == "duckdb_flat" else p2_2_fixture["tzdb_shell"]
    )

    con = tenzza.connect(str(db_path), read_only=True, mode="gpu", device=device)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        if backend == "tzdb_warm":
            _force_load_all_payload_cols(con, "wide_t")
            con.execute(
                "SELECT COUNT(id), COUNT(score), COUNT(filt_col), COUNT(str_key), COUNT(dec_key) FROM wide_t"
            ).fetchall()

        # Disable DuckDB's late_materialization rule on the full-sort / expr-deferral cases
        # so ExecuteFusedExprSortCore & ExecuteSortOrTopNOnTable directly handle TOP_N -> PROJECTION.
        cases = [
            ("default_topn", "topn_wide", _TOPN_WIDE_SQL, "", False),
            ("nolm_topn", "topn_wide", _TOPN_WIDE_SQL, "", True),
            ("offset_filter_topn", "topn_offset", _TOPN_OFFSET_SQL, "", True),
            ("forced_full_sort", "topn_offset", _TOPN_OFFSET_SQL, "sort.v2_multi_key_gpu", True),
            ("varchar_order_key_expr_payload", "topn_varchar_key", _TOPN_VARCHAR_KEY_SQL, "", True),
            ("decimal128_order_key_expr_payload", "topn_dec128_key", _TOPN_DEC128_KEY_SQL, "", True),
        ]
        for label, okey, sql, fv, disable_duck_lm in cases:
            expected = oracle[okey]
            _configure_ds(con, monkeypatch, disable_spec, force_variant=fv)
            con.execute(
                "SET disabled_optimizers = 'late_materialization'"
                if disable_duck_lm
                else "SET disabled_optimizers = ''"
            )
            ev_before = int(tenzza.storage_stats(con)["eviction_count"])
            got = con.execute(sql).fetchall()
            assert got == expected, f"Parity mismatch ({label}, {backend}, DS={int(disable_spec)})"
            prof = _assert_clean_gpu_query(con, ev_before, disable_spec)

            gather_cols = int(prof.get("late_mat_payload_gather_cols", 0))
            gather_rows = int(prof.get("late_mat_payload_gather_rows", 0))
            assert gather_cols > 0, f"Expected late-mat payload gather on {label}: prof={prof}"
            assert gather_rows == gather_cols * 50, (
                f"Expected payload gather strictly == 50 rows/col on {label} "
                f"(gather_rows={gather_rows}, gather_cols={gather_cols}), prof={prof}"
            )

        # Edge cases: LIMIT 0, OFFSET >= N, empty table
        _configure_ds(con, monkeypatch, disable_spec, force_variant="")
        con.execute("SET disabled_optimizers = ''")
        for edge_sql in (
            "SELECT id, UPPER(p_str0) FROM wide_t ORDER BY score DESC LIMIT 0",
            f"SELECT id, UPPER(p_str0) FROM wide_t ORDER BY score DESC LIMIT 50 OFFSET {_N_ROWS + 100}",
            "SELECT id, UPPER(p_str0) FROM empty_t ORDER BY score DESC LIMIT 50",
        ):
            ev_before = int(tenzza.storage_stats(con)["eviction_count"])
            assert con.execute(edge_sql).fetchall() == []
            _assert_clean_gpu_query(con, ev_before, disable_spec)
    finally:
        con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_topn_non_order_throwing_projection_preserves_sql_error_semantics(
    p2_2_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    """AC-4.2: Throwing non-order projections (error() / bad CAST when PROJECTION is below TOP_N)
    MUST still throw, preserving exact DuckDB SQL error semantics."""
    device = p2_2_fixture["device"]
    con = tenzza.connect(
        str(p2_2_fixture["duck_db"]), read_only=True, mode="gpu", device=device
    )
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        # 1. Explicit error() in non-order projection must throw even with default optimizer.
        with pytest.raises(duckdb.Error):
            con.execute(
                """
                SELECT id, CASE WHEN id = 12345 THEN error('p2_2_boom') ELSE p_fix0 END
                FROM wide_t ORDER BY id DESC LIMIT 5
                """
            ).fetchall()

        # 2. When DuckDB keeps PROJECTION below TOP_N (disabled_optimizers='late_materialization'),
        #    DuckDB itself throws ConversionException / OutOfRangeException on non-winning row id=12345;
        #    Tenzza's IsNonThrowingExpr guard must NOT defer throwing CAST or checked BIGINT overflow!
        con.execute("SET disabled_optimizers = 'late_materialization'")
        with pytest.raises(duckdb.Error):
            con.execute(
                "SELECT id, CAST(maybe_bad_int AS INTEGER) FROM wide_t ORDER BY id DESC LIMIT 5"
            ).fetchall()
        with pytest.raises(duckdb.Error):
            con.execute(
                """
                SELECT id, CASE WHEN id = 12345 THEN 9223372036854775807::BIGINT + 1::BIGINT ELSE p_fix0 END
                FROM wide_t ORDER BY id DESC LIMIT 5
                """
            ).fetchall()
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 3. Universal QUALIFY Late Materialization (No >= 6 GiB Headroom Bypass!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize(
    "case_name,oracle_key,sql",
    [
        ("qualify_rn_part", "qualify_rn", _QUALIFY_RN_SQL),
        ("qualify_unpart", "qualify_unpart", _QUALIFY_UNPART_SQL),
    ],
)
def test_cold_tzdb_qualify_defers_payload_columns_regardless_of_headroom(
    p2_2_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    case_name: str,
    oracle_key: str,
    sql: str,
) -> None:
    """AC-4.2: Cold .tzdb QUALIFY fires late materialization even under > 6 GiB free VRAM
    and never loads cold payload columns into GpuColumnStore (DS=0 & DS=1)."""
    device = p2_2_fixture["device"]
    expected = p2_2_fixture["oracle"][oracle_key]
    assert 0 < len(expected) <= 100

    cold_dir = p2_2_fixture["base_dir"] / f"cold_{case_name}_ds{int(disable_spec)}"
    shell_db = _clone_cold_tzdb_dir(p2_2_fixture["tzdb_dir"], cold_dir, ["wide_t"])

    con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        st_before = tenzza.storage_stats(con)
        res_before = int(st_before["resident_bytes"])
        ev_before = int(st_before["eviction_count"])

        got = con.execute(sql).fetchall()
        assert got == expected, f"Cold .tzdb QUALIFY parity mismatch ({case_name}, DS={int(disable_spec)})"
        _assert_clean_gpu_query(con, ev_before, disable_spec)

        res_after_q = int(tenzza.storage_stats(con)["resident_bytes"])
        cold_delta = max(0, res_after_q - res_before)

        _force_load_all_payload_cols(con, "wide_t")
        res_after_full = int(tenzza.storage_stats(con)["resident_bytes"])
        total_delta = res_after_full - res_before
        payload_delta = res_after_full - res_after_q

        assert total_delta > 0
        assert cold_delta < total_delta * 0.25, (
            f"Cold .tzdb QUALIFY eagerly loaded payload cols! "
            f"cold_delta={cold_delta}, total_delta={total_delta}"
        )
        assert payload_delta > 3 * max(cold_delta, 1), (
            f"Expected payload cols to stay cold during QUALIFY: "
            f"cold_delta={cold_delta}, payload_delta={payload_delta}"
        )
    finally:
        con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("backend", ["duckdb_flat", "tzdb_warm"])
def test_warm_and_flat_qualify_late_mat_parity_and_edge_cases(
    p2_2_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    backend: str,
) -> None:
    """AC-4.2: QUALIFY ROW_NUMBER()/RANK()/DENSE_RANK() late-materializes payload columns
    strictly for surviving rows under normal (> 6 GiB) free VRAM in DS=0 and DS=1."""
    device = p2_2_fixture["device"]
    oracle = p2_2_fixture["oracle"]
    db_path = (
        p2_2_fixture["duck_db"] if backend == "duckdb_flat" else p2_2_fixture["tzdb_shell"]
    )

    con = tenzza.connect(str(db_path), read_only=True, mode="gpu", device=device)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        if backend == "tzdb_warm":
            _force_load_all_payload_cols(con, "wide_t")
            con.execute(
                "SELECT COUNT(id), COUNT(grp), COUNT(score), COUNT(tie_score), COUNT(filt_col) FROM wide_t"
            ).fetchall()

        for label, okey, sql in [
            ("rn_le2", "qualify_rn", _QUALIFY_RN_SQL),
            ("rank_le2", "qualify_rank", _QUALIFY_RANK_SQL),
            ("dense_rank_eq1", "qualify_dense_rank", _QUALIFY_DENSE_RANK_SQL),
            ("unpart_rn_le25", "qualify_unpart", _QUALIFY_UNPART_SQL),
            ("rn_eq1_nulls", "qualify_eq1_nulls", _QUALIFY_EQ1_NULLS_SQL),
            ("rn_lt_k", "qualify_lt3", _QUALIFY_LT3_SQL),
        ]:
            expected = oracle[okey]
            ev_before = int(tenzza.storage_stats(con)["eviction_count"])
            got = con.execute(sql).fetchall()
            assert got == expected, f"QUALIFY parity mismatch ({label}, {backend}, DS={int(disable_spec)})"
            prof = _assert_clean_gpu_query(con, ev_before, disable_spec)

            surviving = len(expected)
            assert surviving > 0
            gather_cols = int(prof.get("late_mat_payload_gather_cols", 0))
            gather_rows = int(prof.get("late_mat_payload_gather_rows", 0))
            assert gather_cols > 0, f"Expected late-mat payload gather on QUALIFY {label}: prof={prof}"
            assert gather_rows <= gather_cols * surviving, (
                f"QUALIFY {label} gathered > surviving rows/col! "
                f"gather_rows={gather_rows}, gather_cols={gather_cols}, surviving={surviving}, prof={prof}"
            )

        # Unordered QUALIFY (NO outer ORDER BY): proves late-mat gather comes directly from QUALIFY.
        unord_qual_sql = """
            SELECT id, grp, score, p_fix0, p_fix1, p_fix2, p_fix3, p_fix4, p_fix5,
                   p_str0, p_str1, p_str2, p_str3, p_str4, p_str5, UPPER(p_str0) AS u_s0,
                   p_fix4 + p_fix5 AS sum_f45
            FROM wide_t
            QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score DESC, id ASC) <= 2
        """
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])
        got_uq = con.execute(unord_qual_sql).fetchall()
        assert sorted(got_uq, key=lambda r: (r[1] is None, r[1] if r[1] is not None else 0, -r[2], r[0])) == oracle["qualify_rn"]
        prof_uq = _assert_clean_gpu_query(con, ev_before, disable_spec)
        uq_cols = int(prof_uq.get("late_mat_payload_gather_cols", 0))
        uq_rows = int(prof_uq.get("late_mat_payload_gather_rows", 0))
        min_expected_cols = 15 if backend == "tzdb_warm" else 3
        assert uq_cols >= min_expected_cols and uq_rows == uq_cols * len(got_uq), (
            f"Unordered QUALIFY must late-materialize strictly surviving rows: "
            f"cols={uq_cols}, rows={uq_rows}, surviving={len(got_uq)}, prof={prof_uq}"
        )
        proj_nodes = [n for n in prof_uq.get("nodes", []) if n.get("op_name") == "PROJECTION"]
        assert proj_nodes and int(proj_nodes[0]["rows_in"]) == len(got_uq), (
            f"Expected QUALIFY downstream PROJECTION to run strictly on surviving rows: prof={prof_uq}"
        )

        # Edge cases: 0 surviving rows (rn <= 0), empty groups via WHERE, empty table.
        for edge_sql in (
            """
            SELECT id, grp, p_str0, p_fix0
            FROM wide_t
            QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score DESC) <= 0
            """,
            """
            SELECT id, grp, p_str0, p_fix0
            FROM wide_t
            WHERE filt_col > 999
            QUALIFY RANK() OVER (PARTITION BY grp ORDER BY score DESC) <= 2
            """,
            """
            SELECT id, grp, p_str0, p_fix0
            FROM empty_t
            QUALIFY DENSE_RANK() OVER (PARTITION BY grp ORDER BY score DESC) <= 2
            """,
        ):
            ev_before = int(tenzza.storage_stats(con)["eviction_count"])
            assert con.execute(edge_sql).fetchall() == []
            _assert_clean_gpu_query(con, ev_before, disable_spec)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 4. Direct GPU RowIdPointLookup Join (Resident .tzdb, Resident DuckDB, Cold)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("backend", ["tzdb_resident", "duckdb_resident"])
def test_gpu_resident_rowid_point_lookup_join(
    p2_2_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    backend: str,
) -> None:
    """AC-4.2: RowIdPointLookup over GPU-resident tables executes directly on GPU via
    GatherTableProjected over StoreRef (0 CPU fallbacks, 0 D2H/H2D round-trip)."""
    device = p2_2_fixture["device"]
    oracle = p2_2_fixture["oracle"]
    db_path = (
        p2_2_fixture["tzdb_shell"]
        if backend == "tzdb_resident"
        else p2_2_fixture["duck_db"]
    )

    con = tenzza.connect(str(db_path), read_only=True, mode="gpu", device=device)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        # Warm target probe table columns into GpuColumnStore so they are GPU-resident.
        con.execute(
            """
            SELECT SUM(id + score + p_fix0), SUM(p_fix4),
                   SUM(LENGTH(COALESCE(p_str0, '')) + LENGTH(COALESCE(p_str2, '')))
            FROM wide_t
            """
        ).fetchall()

        queries = [
            ("inner_matches_dups_oob_null", "rowid_inner", _ROWID_INNER_SQL, 6),
            ("inner_with_proj_and_residual", "rowid_proj_resid", _ROWID_PROJ_RESID_SQL, 6),
            ("semi_rowid_in", "rowid_semi", _ROWID_SEMI_SQL, 6),
        ]

        for label, okey, sql, unique_valid_rids in queries:
            expected = oracle[okey]
            assert len(expected) > 0
            ev_before = int(tenzza.storage_stats(con)["eviction_count"])
            got = con.execute(sql).fetchall()
            assert got == expected, f"RowIdPointLookup parity mismatch ({label}, {backend}, DS={int(disable_spec)})"
            prof = _assert_clean_gpu_query(con, ev_before, disable_spec)

            gather_cols = int(prof.get("late_mat_payload_gather_cols", 0))
            gather_rows = int(prof.get("late_mat_payload_gather_rows", 0))
            assert gather_cols > 0, (
                f"Expected direct GPU StoreRef gather on GPU-resident {label} ({backend}): prof={prof}"
            )
            assert gather_rows <= gather_cols * (unique_valid_rids + 2), (
                f"Unexpectedly large gather_rows on RowIdPointLookup {label}: "
                f"gather_rows={gather_rows}, gather_cols={gather_cols}, prof={prof}"
            )

        # Unordered SEMI RowIdPointLookup (NO outer ORDER BY): proves direct GPU StoreRef gather
        # (old CPU shortcut emitted MakeHostBackedTable with gather_cols == 0).
        unord_semi_sql = """
            SELECT w.id, w.p_fix0, w.p_str0, w.p_str2
            FROM wide_t w
            WHERE w.rowid IN (SELECT target_rid FROM lookup_keys)
        """
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])
        got_us = con.execute(unord_semi_sql).fetchall()
        assert sorted(got_us, key=lambda r: r[0]) == oracle["rowid_semi"]
        prof_us = _assert_clean_gpu_query(con, ev_before, disable_spec)
        us_cols = int(prof_us.get("late_mat_payload_gather_cols", 0))
        us_rows = int(prof_us.get("late_mat_payload_gather_rows", 0))
        assert us_cols == 4 and us_rows == 4 * 6, (
            f"Unordered GPU-resident SEMI RowIdPointLookup must gather 4 cols x 6 rows on GPU: "
            f"cols={us_cols}, rows={us_rows}, prof={prof_us}"
        )

        # 0-row lookups: all OOB/NULL build keys & empty build table.
        for empty_sql in (
            """
            SELECT k.target_rid, w.id, w.p_str0
            FROM wide_t w
            INNER JOIN lookup_keys_oob_null k ON w.rowid = k.target_rid
            """,
            """
            SELECT k.target_rid, w.id, w.p_str0
            FROM wide_t w
            INNER JOIN lookup_keys_empty k ON w.rowid = k.target_rid
            """,
            """
            SELECT w.id, w.p_str0
            FROM wide_t w
            WHERE w.rowid IN (SELECT target_rid FROM lookup_keys_oob_null)
            """,
        ):
            ev_before = int(tenzza.storage_stats(con)["eviction_count"])
            assert con.execute(empty_sql).fetchall() == []
            _assert_clean_gpu_query(con, ev_before, disable_spec)
    finally:
        con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_cold_tzdb_rowid_point_lookup_clean_fallback_parity(
    p2_2_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    """AC-4.2: When target table is cold (NOT GPU-resident), RowIdPointLookup falls back
    cleanly without loading the full cold table and matches DuckDB CPU bit-exactly."""
    device = p2_2_fixture["device"]
    expected = p2_2_fixture["oracle"]["rowid_cold"]
    assert len(expected) == 7

    cold_dir = p2_2_fixture["base_dir"] / f"cold_rowid_lookup_ds{int(disable_spec)}"
    shell_db = _clone_cold_tzdb_dir(
        p2_2_fixture["tzdb_dir"], cold_dir, ["wide_t", "lookup_keys"]
    )
    con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        st_before = tenzza.storage_stats(con)
        res_before = int(st_before["resident_bytes"])
        ev_before = int(st_before["eviction_count"])

        got = con.execute(_ROWID_COLD_SQL).fetchall()
        assert got == expected
        _assert_clean_gpu_query(con, ev_before, disable_spec)

        # Cold fallback reads only the 6 point rows, never uploading wide_t into GpuColumnStore.
        res_after = int(tenzza.storage_stats(con)["resident_bytes"])
        assert (res_after - res_before) < (1 << 20), (
            f"Cold RowIdPointLookup unexpectedly uploaded full table: delta={res_after - res_before}"
        )
    finally:
        con.close()


@pytest.fixture(scope="module")
def p2_2_tight_vram_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = detect_gpu_device()
    if device is None:
        pytest.skip("AC-4.2 tight-VRAM cold-store regression test requires a GPU")
    base = tmp_path_factory.mktemp("p2_2_tight_vram")
    duck_db = base / "big300k.db"
    con = duckdb.connect(str(duck_db), config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE t300k AS
            SELECT
                i::BIGINT AS id,
                (i % 20)::INT AS grp,
                ((i * 131) % 1000000)::BIGINT AS score,
                (i * 3)::BIGINT AS p0,
                (i * 5)::BIGINT AS p1,
                (i * 7)::BIGINT AS p2,
                (i * 11)::BIGINT AS p3,
                'wide_payload_a_' || CAST(i % 100000 AS VARCHAR)
                    || '_0123456789abcdef0123456789abcdef' AS s0,
                'wide_payload_b_' || CAST(i % 100000 AS VARCHAR)
                    || '_0123456789abcdef0123456789abcdef' AS s1
            FROM range(300000) r(i)
            """
        )
        con.execute("CHECKPOINT")
        topn_ref = con.execute(
            "SELECT id, score, p0, p1, p2, p3, s0, s1 "
            "FROM t300k ORDER BY score DESC, id ASC LIMIT 200000"
        ).fetchall()
        qual_ref = con.execute(
            "SELECT id, grp, score, p0, p1, p2, p3, s0, s1 FROM t300k "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score DESC, id ASC) <= 15000 "
            "ORDER BY id ASC"
        ).fetchall()
    finally:
        con.close()

    tzdb_dir = base / "tz300k"
    shell_db = _export_companion_tzdb(device, duck_db, tzdb_dir, ["t300k"], ["t300k"])

    def _sig(rows: list[tuple]) -> tuple[int, Any, Any, Any, int]:
        n = len(rows)
        return (n, rows[0], rows[n // 2], rows[-1], sum(int(r[0]) for r in rows))

    return {
        "device": device,
        "duck_db": duck_db,
        "shell_db": shell_db,
        "topn_sig": _sig(topn_ref),
        "qual_sig": _sig(qual_ref),
    }


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_tight_vram_cold_store_topn_and_qualify_no_eviction_crash(
    p2_2_tight_vram_fixture: dict[str, Any],
    disable_spec: bool,
) -> None:
    """P0-1 regression: 300K-row cold .tzdb & DuckDB TOP_N LIMIT 200000 and QUALIFY <= 15000
    under TENZZA_VRAM_BUDGET_MB=16 & 24 must NEVER hit unpinned IndexedStoreRef self-eviction
    (status -6) or DB invalidation; must succeed with exact parity & query_live_bytes == 0
    whenever within budget, or raise clean recoverable OutOfMemoryException otherwise."""
    dev = p2_2_tight_vram_fixture["device"]
    topn_sql = (
        "SELECT id, score, p0, p1, p2, p3, s0, s1 "
        "FROM t300k ORDER BY score DESC, id ASC LIMIT 200000"
    )
    qual_sql = (
        "SELECT id, grp, score, p0, p1, p2, p3, s0, s1 FROM t300k "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score DESC, id ASC) <= 15000"
    )
    cases = [
        ("24", "tzdb_topn_200k", p2_2_tight_vram_fixture["shell_db"], topn_sql, p2_2_tight_vram_fixture["topn_sig"], False, True),
        ("24", "duck_topn_200k", p2_2_tight_vram_fixture["duck_db"], topn_sql, p2_2_tight_vram_fixture["topn_sig"], False, True),
        ("24", "tzdb_qual_15k", p2_2_tight_vram_fixture["shell_db"], qual_sql, p2_2_tight_vram_fixture["qual_sig"], True, True),
        ("24", "duck_qual_15k", p2_2_tight_vram_fixture["duck_db"], qual_sql, p2_2_tight_vram_fixture["qual_sig"], True, True),
        ("16", "tzdb_qual_15k", p2_2_tight_vram_fixture["shell_db"], qual_sql, p2_2_tight_vram_fixture["qual_sig"], True, True),
        ("16", "duck_qual_15k", p2_2_tight_vram_fixture["duck_db"], qual_sql, p2_2_tight_vram_fixture["qual_sig"], True, True),
        ("16", "tzdb_topn_200k", p2_2_tight_vram_fixture["shell_db"], topn_sql, p2_2_tight_vram_fixture["topn_sig"], False, False),
    ]
    worker = f"""
import json, sys
sys.path.insert(0, {str(PROJECT_ROOT)!r})
sys.path.insert(0, {str(PROJECT_ROOT / "python")!r})
import tenzza
dbp, sql, dev_s, ds_s, sort_id_s = sys.argv[1:6]
ds = (ds_s == "1")
sort_id = (sort_id_s == "1")
con = tenzza.connect(dbp, read_only=True, mode="gpu", device=dev_s)
con.execute("SET disabled_optimizers = 'late_materialization'")
con.execute("SET tenzza_disable_specializations = " + ("true" if ds else "false"))
con.execute("SET tenzza_profile = true")
try:
    rows = con.execute(sql).fetchall()
    if sort_id:
        rows.sort(key=lambda r: r[0])
    st = tenzza.status(con)
    live = int(con.execute("SELECT query_live_bytes FROM tenzza_memory_stats()").fetchone()[0])
    raw_prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0] or ""
    n = len(rows)
    sig = [n, list(rows[0]), list(rows[n // 2]), list(rows[-1]), sum(int(r[0]) for r in rows)]
    print(json.dumps({{"ok": True, "sig": sig, "fb": int(st["cpu_fallback_executions"]), "live": live, "prof": raw_prof}}))
except Exception as exc:
    chk = con.execute("SELECT 1").fetchall()
    print(json.dumps({{"ok": False, "etype": type(exc).__name__, "msg": str(exc), "chk": chk}}))
finally:
    con.close()
"""
    for bud, label, dbp, sql, exp_sig, sort_id, must_succeed in cases:
        env = os.environ.copy()
        env["TENZZA_VRAM_BUDGET_MB"] = bud
        if disable_spec:
            env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
        else:
            env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(dbp), sql, str(dev), str(int(disable_spec)), str(int(sort_id))],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"[{label} BUD={bud}MB DS={int(disable_spec)}] crashed:\n{proc.stdout}\n{proc.stderr}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        if payload["ok"]:
            got_sig = (payload["sig"][0], tuple(payload["sig"][1]), tuple(payload["sig"][2]), tuple(payload["sig"][3]), payload["sig"][4])
            assert got_sig == exp_sig, f"[{label} BUD={bud}MB DS={int(disable_spec)}] parity mismatch"
            assert payload["fb"] == 0, f"[{label} BUD={bud}MB] unexpected CPU fallback: {payload}"
            assert payload["live"] == 0, f"[{label} BUD={bud}MB] VRAM leak: {payload['live']}"
            if disable_spec:
                for tok in _TIER2_LEAK_TOKENS:
                    assert tok not in payload["prof"], f"[{label} BUD={bud}MB] Tier-2 leak {tok!r}"
        else:
            assert not must_succeed, f"[{label} BUD={bud}MB DS={int(disable_spec)}] unexpected error: {payload}"
            assert payload["etype"] == "OutOfMemoryException", f"[{label} BUD={bud}MB] non-OOM error: {payload}"
            assert "status -6" not in payload["msg"] and "invalidated" not in payload["msg"].lower(), payload
            assert payload["chk"] == [[1]], f"[{label} BUD={bud}MB] DB invalidated after OOM: {payload}"


@pytest.fixture(scope="module")
def p2_2_err_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = detect_gpu_device()
    if device is None:
        pytest.skip("AC-4.2 throwing ORDER BY semantics test requires a GPU")
    base = tmp_path_factory.mktemp("p2_2_err_sem")
    duck_db = base / "err12k.db"
    con = duckdb.connect(str(duck_db), config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE t_err AS
            SELECT
                i::BIGINT AS id,
                CASE WHEN i = 500 THEN 9223372036854775807::BIGINT ELSE i::BIGINT END AS ov_col,
                CASE WHEN i = 500 THEN 'not_an_int' ELSE CAST(i AS VARCHAR) END AS bad_str,
                (i * 7)::BIGINT AS p0,
                'payload_' || CAST(i AS VARCHAR) || '_abcdef0123456789' AS p1
            FROM range(12000) r(i)
            """
        )
        con.execute("CHECKPOINT")
        filtered_ok = con.execute(
            "SELECT id, ov_col, p0, p1 FROM t_err WHERE id < 10 ORDER BY id ASC, ov_col + 1 LIMIT 5"
        ).fetchall()
    finally:
        con.close()
    tzdb_dir = base / "tzerr"
    _export_companion_tzdb(device, duck_db, tzdb_dir, ["t_err"], ["t_err"])
    return {
        "device": device,
        "base_dir": base,
        "duck_db": duck_db,
        "tzdb_dir": tzdb_dir,
        "filtered_ok": filtered_ok,
    }


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("backend", ["duckdb", "tzdb_cold"])
def test_throwing_order_expr_offset_and_multikey_semantics(
    p2_2_err_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    backend: str,
) -> None:
    """P0-2 & P1-1 regression:
    - P0-2: Throwing ORDER BY expressions must NOT be swallowed when OFFSET >= row_count
      (must throw matching OutOfRangeException / ConversionException on flat & cold .tzdb).
    - P1-1: Multi-key ORDER BY plain_k0, throwing_expr_k1 LIMIT K on 12K rows (use_topn_mode=true)
      must evaluate throwing secondary order keys instead of pruning them away."""
    dev = p2_2_err_fixture["device"]
    if backend == "tzdb_cold":
        cdir = p2_2_err_fixture["base_dir"] / f"cold_err_{int(disable_spec)}"
        db_path = _clone_cold_tzdb_dir(p2_2_err_fixture["tzdb_dir"], cdir, ["t_err"])
    else:
        db_path = p2_2_err_fixture["duck_db"]

    throwing_cases = [
        ("p0_2_alias_off", "SELECT id, ov_col + 1 AS k, p0, p1 FROM t_err ORDER BY k LIMIT 5 OFFSET 20000", duckdb.OutOfRangeException),
        ("p0_2_direct_off", "SELECT id, p0, p1 FROM t_err ORDER BY ov_col + 1 LIMIT 5 OFFSET 20000", duckdb.OutOfRangeException),
        ("p0_2_cast_off", "SELECT id, p0, p1 FROM t_err ORDER BY CAST(bad_str AS INT) LIMIT 5 OFFSET 20000", duckdb.ConversionException),
        ("p0_2_filt_surv_off", "SELECT id, p0, p1 FROM t_err WHERE id <= 600 ORDER BY ov_col + 1 LIMIT 5 OFFSET 20000", duckdb.OutOfRangeException),
        ("p1_1_sec_asc", "SELECT id, ov_col, p0, p1 FROM t_err ORDER BY id ASC, ov_col + 1 LIMIT 5", duckdb.OutOfRangeException),
        ("p1_1_sec_desc", "SELECT id, ov_col, p0, p1 FROM t_err ORDER BY id DESC, ov_col + 1 LIMIT 5", duckdb.OutOfRangeException),
        ("p1_1_sec_cast", "SELECT id, p0, p1 FROM t_err ORDER BY id ASC, CAST(bad_str AS INT) LIMIT 5", duckdb.ConversionException),
    ]
    con = tenzza.connect(str(db_path), read_only=True, mode="gpu", device=dev)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        for opt_off in (False, True):
            con.execute(
                "SET disabled_optimizers = 'late_materialization'"
                if opt_off
                else "RESET disabled_optimizers"
            )
            for label, sql, exc_cls in throwing_cases:
                with pytest.raises(exc_cls):
                    con.execute(sql).fetchall()
            # Filtered-out overflow (id=500 excluded by WHERE id < 10) must NOT false-throw
            ev_before = int(tenzza.storage_stats(con)["eviction_count"])
            assert (
                con.execute(
                    "SELECT id, p0, p1 FROM t_err WHERE id < 10 ORDER BY ov_col + 1 LIMIT 5 OFFSET 20000"
                ).fetchall()
                == []
            )
            _assert_clean_gpu_query(con, ev_before, disable_spec)

            ev_before = int(tenzza.storage_stats(con)["eviction_count"])
            got = con.execute(
                "SELECT id, ov_col, p0, p1 FROM t_err WHERE id < 10 ORDER BY id ASC, ov_col + 1 LIMIT 5"
            ).fetchall()
            assert got == p2_2_err_fixture["filtered_ok"]
            _assert_clean_gpu_query(con, ev_before, disable_spec)
    finally:
        con.close()

