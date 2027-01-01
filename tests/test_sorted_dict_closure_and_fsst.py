# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Slice P2-6 (AC-5.2 SQL wiring + AC-5.3):
  1. is_sorted_lex end-to-end (VARCHAR_SORTED_FC_DICT range predicates & code-level Top-K)
  2. Shared 2-level per-RG LocalDict SQL routing (zero N*4B global code array)
  3. Closure-preserving operators (PrepareStringOpSource, unary dict-in->dict-out,
     CASE/COALESCE, COUNT(col) validity-only, UNION ALL, WINDOW PARTITION BY)
  4. FSST compressed-domain matrix (=, LIKE 'prefix%', per-segment IN, intra-segment hash,
     CTA SMEM FSST symbol-table gather)

Parameterized across BOTH DS=0 (Tier2Spec) and DS=1 (Tier1Base), asserting exact
DuckDB parity, 0 CPU fallbacks, 0 evictions, 0 VRAM leaks, and 0 Tier-2 token leaks
under DS=1.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device

FORBIDDEN_TIER2_TOKENS: tuple[str, ...] = (
    "agg.a0_tree_rle",
    "agg.a1_smem_direct",
    "agg.a2_smem_spill",
    "agg.a3_compressed_preagg",
    "agg.a7_bloom_topk",
    "agg.a8_unordered_limit",
    "agg.u1_storage_minmax",
    "res_fixed",
    "local_dict",
    "join.j1_smem_broadcast",
    "join.j4_semi_bloom",
    "zeromat",
    "str.s1_compressed",
    "str.s4_lex_dict_lut",
    "str.s5_bloom_topk",
    "str.fused_chain",
    "str.fused_regexp_replace",
    "expr.e0",
    "expr.e1_lift",
    "expr.e2_tilelang_aot",
    "expr.e5_jit",
    "expr.tiny_alu",
    "agg.l2_radix",
    "agg.l2_radix_bitmask_distinct",
    "join.partitioned_zeromat",
    "sort.tiny_alu_topn",
    "str.short_key128",
)


def _gpu_device() -> str:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        pytest.skip("GPU disabled via TENZZA_TEST_DEVICE=cpu")
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("GPU required")
    return str(dev)


def _mem_stats(con: Any) -> dict[str, int]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    row = cur.fetchone()
    assert row is not None
    return {cols[i]: int(row[i]) for i in range(len(cols)) if isinstance(row[i], (int, float))}


def _open_gpu(db_path: Path, device: str, disable_spec: bool) -> Any:
    con = tenzza.connect(str(db_path), mode="gpu", device=device)
    con.execute("SET tenzza_profile = true")
    con.execute(
        f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
    )
    return con


def _assert_gpu_clean(
    con: Any, ev_before: int, disable_spec: bool, ctx: str
) -> tuple[dict[str, Any], dict[str, int]]:
    st = tenzza.status(con)
    assert st["selected_engine"] == "tenzza", (ctx, st)
    assert int(st["cpu_fallback_executions"]) == 0, f"{ctx}: CPU fallback: {st}"
    sstats = tenzza.storage_stats(con)
    assert int(sstats.get("eviction_count", 0)) == ev_before, f"{ctx}: eviction: {sstats}"
    mstats = _mem_stats(con)
    assert int(mstats.get("query_live_bytes", 0)) == 0, f"{ctx}: VRAM leak: {mstats}"
    assert int(mstats.get("store_pinned_bytes", 0)) == 0, f"{ctx}: pinned leak: {mstats}"
    raw_prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0] or ""
    prof = json.loads(raw_prof) if raw_prof else {}
    if disable_spec:
        haystack = " ".join(
            [str(st.get("chosen_variant", "")), str(st.get("physical_variant", "")), raw_prof]
        )
        for tok in FORBIDDEN_TIER2_TOKENS:
            assert tok not in haystack, f"{ctx}: Tier-2 leak {tok!r} under DS=1: {st}"
    return prof, mstats


def _norm_cell(v: Any) -> Any:
    if isinstance(v, float):
        if math.isnan(v):
            return ("nan",)
        return round(v, 6)
    return v


def _assert_rows_equal(gpu_rows: list[tuple], cpu_rows: list[tuple], ctx: str) -> None:
    assert len(gpu_rows) == len(cpu_rows), (
        f"{ctx}: row count mismatch gpu={len(gpu_rows)} cpu={len(cpu_rows)}"
    )
    g = [tuple(_norm_cell(x) for x in r) for r in gpu_rows]
    c = [tuple(_norm_cell(x) for x in r) for r in cpu_rows]
    assert g == c, f"{ctx}: mismatch\n  gpu[:5]={g[:5]}\n  cpu[:5]={c[:5]}"


def _run_parity(
    gpu_con: Any,
    cpu_con: duckdb.DuckDBPyConnection,
    sql: str,
    disable_spec: bool,
    ctx: str,
    sort_result: bool = False,
) -> tuple[dict[str, Any], list[tuple]]:
    ev_before = int(tenzza.storage_stats(gpu_con).get("eviction_count", 0))
    gpu_rows = gpu_con.execute(sql).fetchall()
    prof, _ = _assert_gpu_clean(gpu_con, ev_before, disable_spec, ctx)
    cpu_rows = cpu_con.execute(sql).fetchall()
    if sort_result:
        key_fn = lambda r: tuple((0 if x is None else 1, "" if x is None else str(x)) for x in r)
        gpu_rows = sorted(gpu_rows, key=key_fn)
        cpu_rows = sorted(cpu_rows, key=key_fn)
    _assert_rows_equal(gpu_rows, cpu_rows, ctx)
    return prof, gpu_rows


def _create_shell_db(shell_db: Path, src_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(src_db), read_only=True, config={"threads": "4"})
    schemas: list[tuple[str, str]] = []
    try:
        for tbl in tables:
            cols = ref.execute(f"DESCRIBE {tbl}").fetchall()
            defs = ", ".join(
                f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
            )
            schemas.append((tbl, defs))
    finally:
        ref.close()
    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        for tbl, defs in schemas:
            shell.execute(f"CREATE TABLE {tbl} ({defs})")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()


@pytest.fixture(scope="module")
def p26_datasets(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    device = _gpu_device()
    base = tmp_path_factory.mktemp("p26_closure_fsst")
    src_db = base / "src.db"
    tzdb_dir = base / "tzdb_pkg"
    tzdb_dir.mkdir(parents=True, exist_ok=True)

    # 300,000 rows -> 3 TZDB row groups (122,880 + 122,880 + 54,240).
    # Distinct local-dict strings per RG ensure multi-RG safety is strictly tested.
    # High-card repetitive structured strings trigger FSST segments on GPU upload.
    con = duckdb.connect(str(src_db), config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE events AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 53 = 0 THEN ''
                    WHEN i % 67 = 0 THEN 'αβγ_' || lpad((i % 7)::VARCHAR, 2, '0')
                    WHEN i % 71 = 0 THEN '日本語_' || lpad((i % 5)::VARCHAR, 2, '0')
                    WHEN i < 122880 THEN 'alpha_' || lpad((i % 80)::VARCHAR, 3, '0')
                    WHEN i < 245760 THEN 'middle_' || lpad((i % 90)::VARCHAR, 3, '0')
                    ELSE 'zebra_' || lpad((i % 70)::VARCHAR, 3, '0')
                END AS sorted_str,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    WHEN i < 122880 THEN
                        CASE WHEN i % 10 < 4 THEN 'shared_' || lpad((i % 20)::VARCHAR, 2, '0')
                             ELSE 'rg0_only_' || lpad((i % 35)::VARCHAR, 2, '0') END
                    WHEN i < 245760 THEN
                        CASE WHEN i % 10 < 4 THEN 'shared_' || lpad((i % 20)::VARCHAR, 2, '0')
                             ELSE 'rg1_only_' || lpad((i % 35)::VARCHAR, 2, '0') END
                    ELSE
                        CASE WHEN i % 10 < 4 THEN 'shared_' || lpad((i % 20)::VARCHAR, 2, '0')
                             ELSE 'rg2_only_' || lpad((i % 35)::VARCHAR, 2, '0') END
                END AS local_dict_str,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    WHEN i % 97 = 0 THEN ''
                    WHEN i % 131 = 0 THEN 'https://üñîçødé.example.org/items/' || lpad((i % 500)::VARCHAR, 4, '0') || '/leaf'
                    WHEN i % 157 = 0 THEN 'https://tenant-esc.example.org/100%_path_' || lpad((i % 200)::VARCHAR, 3, '0')
                    ELSE 'https://tenant-' || lpad((i % 25)::VARCHAR, 4, '0')
                         || '.example.org/api/v2/resources/' || lpad(i::VARCHAR, 7, '0')
                         || '/payload?format=json&region=us-west-' || (i % 4)::VARCHAR
                END AS fsst_str,
                CASE WHEN i % 19 = 0 THEN NULL ELSE ((i % 2001) - 1000)::BIGINT END AS amt_i64,
                ((i % 500) + 1)::BIGINT AS nn_i64,
                ((i % 100) * 0.25)::DOUBLE AS amt_f64,
                (i % 17)::INTEGER AS grp_i32,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 3)::INTEGER END AS flag_col
            FROM range(300000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE non_null_events (
                id BIGINT NOT NULL,
                tag VARCHAR NOT NULL,
                val BIGINT NOT NULL
            )
            """
        )
        con.execute(
            """
            INSERT INTO non_null_events
            SELECT
                i::BIGINT,
                'cat_' || lpad((i % 40)::VARCHAR, 2, '0'),
                (i % 1000)::BIGINT
            FROM range(260000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE overflow_tbl AS
            SELECT
                'k_' || lpad((i % 8)::VARCHAR, 2, '0') AS kstr,
                CASE WHEN i % 8 = 0 THEN 9000000000000000000::BIGINT ELSE 1000::BIGINT END AS big_v
            FROM range(150000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE unsorted_events AS
            SELECT
                i::BIGINT AS id,
                CASE WHEN i % 17 = 0 THEN NULL ELSE 'u_' || ((i * 7919) % 5000)::VARCHAR END AS u_str
            FROM range(40000) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    tables = ["events", "non_null_events", "overflow_tbl"]
    shell_db = tzdb_dir / "events.db"
    _create_shell_db(shell_db, src_db, tables)
    sh_con = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        sh_con.execute(
            """
            CREATE TABLE unsorted_events AS
            SELECT
                i::BIGINT AS id,
                CASE WHEN i % 17 = 0 THEN NULL ELSE 'u_' || ((i * 7919) % 5000)::VARCHAR END AS u_str
            FROM range(40000) t(i)
            """
        )
        sh_con.execute("CHECKPOINT")
    finally:
        sh_con.close()
    export_con = tenzza.connect(str(src_db), mode="gpu", device=device)
    try:
        for tbl in tables:
            out_path = tzdb_dir / f"{tbl}.tzdb"
            export_con.execute(
                f"SELECT * FROM tenzza_write_tzdb(?, '{tbl}', 'SELECT * FROM {tbl}', 'auto')",
                [str(out_path)],
            ).fetchall()
    finally:
        export_con.close()

    return {"src_db": src_db, "tzdb_db": shell_db}


@pytest.fixture(scope="module")
def gpu_con(p26_datasets: dict[str, Path]) -> Any:
    con = tenzza.connect(str(p26_datasets["tzdb_db"]), mode="gpu", device=_gpu_device())
    con.execute("SET tenzza_profile = true")
    try:
        yield con
    finally:
        con.close()


def _configure_ds(con: Any, disable_spec: bool) -> Any:
    con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
    return con


# ===========================================================================
# 1. is_sorted_lex End-to-End (Range Predicates & Code-Level Top-K)
# ===========================================================================


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_sorted_lex_range_and_like_prefix(
    p26_datasets: dict[str, Path], gpu_con: Any, disable_spec: bool
) -> None:
    gpu = _configure_ds(gpu_con, disable_spec)
    cpu = duckdb.connect(str(p26_datasets["src_db"]), read_only=True, config={"threads": "2"})
    try:
        queries = [
            "SELECT COUNT(*), SUM(nn_i64) FROM events WHERE sorted_str BETWEEN 'alpha_010' AND 'middle_020'",
            "SELECT COUNT(*) FROM events WHERE sorted_str >= 'middle_050'",
            "SELECT COUNT(*) FROM events WHERE sorted_str > 'middle_050'",
            "SELECT COUNT(*) FROM events WHERE sorted_str <= 'alpha_015'",
            "SELECT COUNT(*) FROM events WHERE sorted_str < 'alpha_015'",
            "SELECT COUNT(*) FROM events WHERE sorted_str = 'zebra_012'",
            "SELECT COUNT(*) FROM events WHERE sorted_str != 'zebra_012'",
            "SELECT COUNT(*) FROM events WHERE sorted_str = ''",
            "SELECT COUNT(*) FROM events WHERE sorted_str LIKE 'alpha_02%'",
            "SELECT COUNT(*) FROM events WHERE sorted_str NOT LIKE 'alpha_%'",
            "SELECT COUNT(*) FROM events WHERE sorted_str LIKE 'middle_%' AND grp_i32 < 8",
            "SELECT COUNT(*) FROM events WHERE sorted_str >= 'αβγ_02'",
            "SELECT COUNT(*) FROM events WHERE sorted_str IS NULL",
            "SELECT COUNT(*) FROM events WHERE sorted_str IS NOT NULL AND sorted_str < 'b'",
        ]
        for idx, sql in enumerate(queries):
            _run_parity(gpu, cpu, sql, disable_spec, f"sorted_lex_pred_{idx}")
    finally:
        if cpu is not None:
            cpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_sorted_lex_code_topk_and_negative_cases(
    p26_datasets: dict[str, Path], gpu_con: Any, disable_spec: bool
) -> None:
    gpu = _configure_ds(gpu_con, disable_spec)
    cpu = duckdb.connect(str(p26_datasets["src_db"]), read_only=True, config={"threads": "2"})
    try:
        # Multi-RG code-level Top-K (ASC/DESC, NULLS FIRST/LAST, OFFSET, ties, filtered)
        topk_queries = [
            "SELECT sorted_str, id FROM events ORDER BY sorted_str ASC NULLS LAST, id ASC LIMIT 25",
            "SELECT sorted_str, id FROM events ORDER BY sorted_str ASC NULLS FIRST, id ASC LIMIT 25",
            "SELECT sorted_str, id FROM events ORDER BY sorted_str DESC NULLS LAST, id ASC LIMIT 25",
            "SELECT sorted_str, id FROM events ORDER BY sorted_str DESC NULLS FIRST, id ASC LIMIT 25",
            "SELECT sorted_str, id FROM events ORDER BY sorted_str ASC NULLS LAST, id ASC LIMIT 20 OFFSET 15",
            "SELECT sorted_str, id FROM events WHERE grp_i32 IN (1, 3, 5) ORDER BY sorted_str DESC NULLS LAST, id ASC LIMIT 30",
            "SELECT sorted_str, id FROM events WHERE sorted_str IS NOT NULL ORDER BY sorted_str ASC, id ASC LIMIT 10",
            # Single-key Top-K without secondary key (verify multiset of top K sorted_str values)
            "SELECT sorted_str FROM events ORDER BY sorted_str ASC NULLS LAST LIMIT 40",
            "SELECT sorted_str FROM events ORDER BY sorted_str DESC NULLS LAST LIMIT 40",
            "SELECT sorted_str FROM events ORDER BY sorted_str DESC NULLS FIRST LIMIT 40",
            "SELECT sorted_str FROM events WHERE flag_col = 1 ORDER BY sorted_str ASC NULLS LAST LIMIT 35 OFFSET 5",
        ]
        for idx, sql in enumerate(topk_queries):
            _run_parity(gpu, cpu, sql, disable_spec, f"sorted_lex_topk_{idx}")

        # Non-binary collation must be cleanly rejected (never silently use binary code order).
        nc_sql = "SELECT sorted_str FROM events ORDER BY sorted_str COLLATE NOCASE LIMIT 10"
        with pytest.raises(duckdb.NotImplementedException, match="NON_BINARY_COLLATION"):
            gpu.execute(nc_sql).fetchall()

        # Non-sorted negative test: unsorted DuckDB-backed VARCHAR (no .tzdb file -> is_sorted_lex=0)
        for idx, sql in enumerate(
            [
                "SELECT COUNT(*) FROM unsorted_events WHERE u_str BETWEEN 'u_100' AND 'u_2500'",
                "SELECT u_str, id FROM unsorted_events ORDER BY u_str ASC NULLS LAST, id ASC LIMIT 20",
                "SELECT u_str, id FROM unsorted_events ORDER BY u_str DESC NULLS FIRST, id ASC LIMIT 20",
            ]
        ):
            _run_parity(gpu, cpu, sql, disable_spec, f"nonsorted_neg_{idx}")
    finally:
        if cpu is not None:
            cpu.close()


# ===========================================================================
# 2. Shared 2-Level Per-RG LocalDict SQL Routing
# ===========================================================================


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_local_dict_two_level_sql_routing(
    p26_datasets: dict[str, Path], gpu_con: Any, disable_spec: bool
) -> None:
    gpu = _configure_ds(gpu_con, disable_spec)
    cpu = duckdb.connect(str(p26_datasets["src_db"]), read_only=True, config={"threads": "2"})
    try:
        queries = [
            (
                "multi_agg_basic",
                "SELECT local_dict_str, COUNT(*), COUNT(amt_i64), SUM(amt_i64), "
                "AVG(amt_i64), MIN(amt_i64), MAX(amt_i64) "
                "FROM events GROUP BY local_dict_str",
            ),
            (
                "filter_where_clause",
                "SELECT local_dict_str, COUNT(*) FILTER (WHERE flag_col = 1), "
                "SUM(amt_i64) FILTER (WHERE amt_i64 > 0), "
                "SUM(nn_i64) FILTER (WHERE grp_i32 < 5) "
                "FROM events GROUP BY local_dict_str",
            ),
            (
                "global_where_plus_sum",
                "SELECT local_dict_str, COUNT(*), SUM(amt_i64), AVG(amt_f64) "
                "FROM events WHERE grp_i32 >= 5 GROUP BY local_dict_str",
            ),
            (
                "grouped_topk_limit",
                "SELECT local_dict_str, COUNT(*) AS c, SUM(nn_i64) AS s "
                "FROM events GROUP BY local_dict_str ORDER BY s DESC, local_dict_str ASC LIMIT 12",
            ),
            (
                "wide_i128_sum_no_overflow",
                "SELECT kstr, COUNT(*), SUM(big_v) FROM overflow_tbl GROUP BY kstr",
            ),
        ]
        for label, sql in queries:
            _mb = _mem_stats(gpu)
            peak_before = max(int(_mb.get("query_peak_bytes", 0)), int(_mb.get("scratch_live_bytes", 0)))
            prof, _ = _run_parity(
                gpu, cpu, sql, disable_spec, f"local_dict_2lvl_{label}", sort_result=("ORDER BY" not in sql)
            )
            if label == "multi_agg_basic":
                # Peak scratch must stay well below 64 MiB (or never raise a prior shared-session watermark).
                peak = int(prof.get("peak_scratch_bytes", 0))
                assert peak < max(64 * 1024 * 1024, peak_before + 1), (
                    f"Unexpectedly high peak scratch: {peak} (peak_before={peak_before})"
                )
    finally:
        if cpu is not None:
            cpu.close()


# ===========================================================================
# 3. Closure-Preserving Operators
# ===========================================================================


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_closure_preserving_string_case_coalesce_count_union_window(
    p26_datasets: dict[str, Path], gpu_con: Any, disable_spec: bool
) -> None:
    gpu = _configure_ds(gpu_con, disable_spec)
    cpu = duckdb.connect(str(p26_datasets["src_db"]), read_only=True, config={"threads": "2"})
    try:
        queries = [
            # Unary dict-in -> dict-out + PrepareStringOpSource closure
            (
                "unary_dict_chain",
                "SELECT UPPER(SUBSTRING(local_dict_str, 1, 6)) AS k, COUNT(*), SUM(nn_i64) "
                "FROM events GROUP BY 1",
                True,
            ),
            (
                "unary_lower_len_filter",
                "SELECT COUNT(*), SUM(LENGTH(sorted_str)), SUM(STRLEN(local_dict_str)) "
                "FROM events WHERE LOWER(sorted_str) LIKE 'alpha_01%'",
                False,
            ),
            # CASE / COALESCE closure on encoded/dict VARCHAR
            (
                "case_dict_lit",
                "SELECT CASE WHEN flag_col = 1 THEN local_dict_str ELSE 'fallback_val' END AS c, "
                "COUNT(*) FROM events GROUP BY 1",
                True,
            ),
            (
                "case_dict_null",
                "SELECT CASE WHEN flag_col = 1 THEN local_dict_str ELSE NULL END AS c, "
                "COUNT(*), COUNT(amt_i64) FROM events GROUP BY 1",
                True,
            ),
            (
                "coalesce_dict_lit",
                "SELECT COALESCE(local_dict_str, 'missing_tag') AS c, COUNT(*) "
                "FROM events GROUP BY 1",
                True,
            ),
            (
                "case_same_dict_arms",
                "SELECT CASE WHEN grp_i32 < 8 THEN sorted_str ELSE sorted_str END AS s, COUNT(*) "
                "FROM events WHERE id < 50000 GROUP BY 1",
                True,
            ),
            # COUNT(col) validity-only path (nullable & non-null encoded cols)
            (
                "count_validity_nullable",
                "SELECT grp_i32, COUNT(*), COUNT(local_dict_str), COUNT(sorted_str), "
                "COUNT(fsst_str), COUNT(amt_i64) FROM events GROUP BY grp_i32",
                True,
            ),
            (
                "count_validity_non_null",
                "SELECT COUNT(*), COUNT(tag), COUNT(val) FROM non_null_events",
                False,
            ),
            (
                "count_validity_filtered",
                "SELECT grp_i32, COUNT(local_dict_str) FILTER (WHERE flag_col = 2), "
                "COUNT(nn_i64) FILTER (WHERE flag_col = 1) FROM events GROUP BY grp_i32",
                True,
            ),
            # UNION ALL preserving encoded store refs & transient dicts (2-way & 3-way)
            (
                "union_all_store_refs_2way",
                "SELECT k, COUNT(*), SUM(v) FROM ("
                "  SELECT local_dict_str AS k, nn_i64 AS v FROM events WHERE grp_i32 = 1 "
                "  UNION ALL "
                "  SELECT local_dict_str AS k, nn_i64 AS v FROM events WHERE grp_i32 = 2"
                ") u GROUP BY k",
                True,
            ),
            (
                "union_all_store_refs_3way",
                "SELECT tag, COUNT(*), SUM(val) FROM ("
                "  SELECT tag, val FROM non_null_events WHERE id < 30000 "
                "  UNION ALL "
                "  SELECT tag, val FROM non_null_events WHERE id BETWEEN 100000 AND 129999 "
                "  UNION ALL "
                "  SELECT tag, val FROM non_null_events WHERE id >= 230000"
                ") u GROUP BY tag",
                True,
            ),
            # WINDOW PARTITION BY across multi-RG distinct local dicts (must NEVER conflate RG0 vs RG2!)
            (
                "window_partition_multi_rg_dict",
                "SELECT local_dict_str, SUM(w_cnt), MAX(rn) FROM ("
                "  SELECT local_dict_str, "
                "         COUNT(*) OVER (PARTITION BY local_dict_str) AS w_cnt, "
                "         ROW_NUMBER() OVER (PARTITION BY local_dict_str ORDER BY id) AS rn "
                "  FROM events WHERE id % 10 = 0"
                ") w GROUP BY local_dict_str",
                True,
            ),
            (
                "window_partition_fixed_comp",
                "SELECT grp_i32, SUM(run_sum) FROM ("
                "  SELECT grp_i32, SUM(nn_i64) OVER (PARTITION BY grp_i32 ORDER BY id) AS run_sum "
                "  FROM events WHERE id < 20000"
                ") w GROUP BY grp_i32",
                True,
            ),
        ]
        for label, sql, do_sort in queries:
            _run_parity(gpu, cpu, sql, disable_spec, f"closure_{label}", sort_result=do_sort)
    finally:
        if cpu is not None:
            cpu.close()


# ===========================================================================
# 4. FSST Compressed-Domain Matrix (=, LIKE 'prefix%', IN, Hash, SMEM Gather)
# ===========================================================================


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_fsst_compressed_domain_matrix(
    p26_datasets: dict[str, Path], gpu_con: Any, disable_spec: bool
) -> None:
    gpu = _configure_ds(gpu_con, disable_spec)
    cpu = duckdb.connect(str(p26_datasets["src_db"]), read_only=True, config={"threads": "2"})
    try:
        big_in_lits = ", ".join(
            f"'https://tenant-{i % 25:04d}.example.org/api/v2/resources/{i:07d}/payload?format=json&region=us-west-{i % 4}'"
            for i in range(1, 50)
        )
        queries = [
            # FSST = and != (match, miss, empty, UTF-8 unencodable, long literal)
            (
                "fsst_eq_hit",
                "SELECT id, fsst_str FROM events "
                "WHERE fsst_str = 'https://tenant-0005.example.org/api/v2/resources/0000005/payload?format=json&region=us-west-1' "
                "ORDER BY id",
            ),
            (
                "fsst_eq_miss",
                "SELECT COUNT(*) FROM events "
                "WHERE fsst_str = 'https://nonexistent.example.org/never/matches/12345'",
            ),
            (
                "fsst_eq_empty",
                "SELECT COUNT(*) FROM events WHERE fsst_str = ''",
            ),
            (
                "fsst_eq_utf8",
                "SELECT COUNT(*) FROM events "
                "WHERE fsst_str = 'https://üñîçødé.example.org/items/0131/leaf'",
            ),
            (
                "fsst_neq",
                "SELECT COUNT(*) FROM events "
                "WHERE fsst_str != 'https://tenant-0005.example.org/api/v2/resources/0000005/payload?format=json&region=us-west-1'",
            ),
            # FSST LIKE 'prefix%' / NOT LIKE 'prefix%' / escape / wildcards / UTF-8
            (
                "fsst_like_prefix",
                "SELECT COUNT(*), SUM(nn_i64) FROM events "
                "WHERE fsst_str LIKE 'https://tenant-0007.example.org/api/v2/%'",
            ),
            (
                "fsst_not_like_prefix",
                "SELECT COUNT(*) FROM events "
                "WHERE fsst_str NOT LIKE 'https://tenant-000%'",
            ),
            (
                "fsst_like_utf8_prefix",
                "SELECT COUNT(*) FROM events "
                "WHERE fsst_str LIKE 'https://üñîçødé.example.org/%'",
            ),
            (
                "fsst_like_escape_wildcard",
                "SELECT COUNT(*) FROM events "
                "WHERE fsst_str LIKE 'https://tenant-esc.example.org/100\\%\\_path\\_%' ESCAPE '\\'",
            ),
            (
                "fsst_like_multi_seg",
                "SELECT COUNT(*) FROM events "
                "WHERE fsst_str LIKE 'https://tenant-001_.example.org/%region=us-west-2'",
            ),
            # Per-segment IN / NOT IN (small <= 32 encoded fast path, > 32 fallback, NULL 3VL, empty, UTF-8)
            (
                "fsst_in_small",
                "SELECT COUNT(*), SUM(nn_i64) FROM events WHERE fsst_str IN ("
                "'https://tenant-0001.example.org/api/v2/resources/0000001/payload?format=json&region=us-west-1', "
                "'https://tenant-0010.example.org/api/v2/resources/0000010/payload?format=json&region=us-west-2', "
                "'https://tenant-0020.example.org/api/v2/resources/0000020/payload?format=json&region=us-west-0', "
                "'', 'https://üñîçødé.example.org/items/0131/leaf')",
            ),
            (
                "fsst_not_in_small",
                "SELECT COUNT(*) FROM events WHERE fsst_str NOT IN ("
                "'https://tenant-0001.example.org/api/v2/resources/0000001/payload?format=json&region=us-west-1', '')",
            ),
            (
                "fsst_in_with_null_3vl",
                "SELECT COUNT(*) FROM events WHERE fsst_str IN ("
                "'https://tenant-0001.example.org/api/v2/resources/0000001/payload?format=json&region=us-west-1', NULL)",
            ),
            (
                "fsst_not_in_with_null_3vl",
                "SELECT COUNT(*) FROM events WHERE fsst_str NOT IN ("
                "'https://tenant-0001.example.org/api/v2/resources/0000001/payload?format=json&region=us-west-1', NULL)",
            ),
            (
                "fsst_in_large",
                f"SELECT COUNT(*) FROM events WHERE fsst_str IN ({big_in_lits})",
            ),
            # SMEM FSST gather across multi-RG segments
            (
                "fsst_smem_gather_ordered",
                "SELECT id, fsst_str FROM events "
                "WHERE grp_i32 = 3 AND fsst_str LIKE 'https://tenant-0003.example.org/%' "
                "ORDER BY id LIMIT 40",
            ),
            (
                "fsst_smem_gather_utf8_and_nulls",
                "SELECT id, fsst_str FROM events "
                "WHERE id % 1000 = 0 ORDER BY id LIMIT 60",
            ),
        ]
        for label, sql in queries:
            _run_parity(gpu, cpu, sql, disable_spec, f"fsst_{label}")
    finally:
        if cpu is not None:
            cpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_r2_review_regressions_count_sentinel_nulls_and_fsst_race(
    p26_datasets: dict[str, Path], gpu_con: Any, disable_spec: bool
) -> None:
    """Direct regression coverage for Round 1 review blockers (P0-1..P0-4, P1-1, P2-2):
    - P0-1: CSE-shared GROUP BY key + COUNT(key) on IndexedStoreRef / TransientDict.
    - P0-2: COUNT(col) on nullable TransientDict preserving 0xFFFFFFFFu sentinel NULLs.
    - P0-3: 2-way & 3-way UNION ALL, COALESCE, CASE, and nested CASE on nullable TransientDict.
    - P0-4: COUNT(nullable_expr) on NOT NULL table not rewritten to COUNT_STAR.
    - P1-1: Multi-iteration multi-segment FSST gather (verified under racecheck/synccheck/memcheck).
    - P2-2: INTERSECT ALL / EXCEPT ALL on dict columns.
    """
    gpu = _configure_ds(gpu_con, disable_spec)
    cpu = duckdb.connect(str(p26_datasets["src_db"]), read_only=True, config={"threads": "2"})
    try:
        queries = [
            # P0-1: CSE-shared GROUP BY key + COUNT(key) on IndexedStoreRef
            (
                "p0_1_cse_group_key_and_count_filter",
                "WITH s AS MATERIALIZED ("
                "  SELECT id, CASE WHEN id < 0 THEN NULL ELSE grp_i32 END AS grp, nn_i64 AS val"
                "  FROM events"
                ") "
                "SELECT a.grp, COUNT(a.grp) FILTER (WHERE b.val > 100) "
                "FROM s a INNER JOIN s b ON a.id = b.id "
                "WHERE a.id < 40000 "
                "GROUP BY a.grp ORDER BY a.grp",
            ),
            (
                "p0_1_cse_group_key_and_count_join_nonnull",
                "SELECT a.grp_i32, COUNT(a.grp_i32), SUM(b.nn_i64) "
                "FROM events a INNER JOIN events b ON a.id = b.id "
                "WHERE a.id < 30000 "
                "GROUP BY a.grp_i32 ORDER BY a.grp_i32",
            ),
            # P0-2: COUNT(col) on nullable TransientDict (0xFFFFFFFFu sentinel NULLs)
            (
                "p0_2_ungrouped_count_nullable_tdict",
                "SELECT COUNT(*), COUNT(UPPER(local_dict_str)), COUNT(LOWER(sorted_str)) "
                "FROM events",
            ),
            (
                "p0_2_grouped_count_nullable_tdict",
                "SELECT grp_i32, COUNT(*), COUNT(UPPER(local_dict_str)), "
                "       COUNT(SUBSTRING(local_dict_str, 1, 6)) "
                "FROM events GROUP BY grp_i32 ORDER BY grp_i32",
            ),
            (
                "p0_2_materialized_tdict_group_key_and_count",
                "WITH s AS MATERIALIZED ("
                "  SELECT grp_i32, nn_i64, UPPER(local_dict_str) AS k "
                "  FROM events WHERE id < 30000"
                ") "
                "SELECT k, grp_i32, COUNT(k), COUNT(*) "
                "FROM s GROUP BY k, grp_i32 ORDER BY k NULLS FIRST, grp_i32",
            ),
            # P0-3: 2-way & 3-way UNION ALL on nullable TransientDict
            (
                "p0_3_union_all_2way_nullable_tdict",
                "WITH u AS ("
                "  SELECT UPPER(local_dict_str) AS k FROM events WHERE id < 50000 "
                "  UNION ALL "
                "  SELECT UPPER(local_dict_str) AS k FROM events WHERE id BETWEEN 50000 AND 99999"
                ") "
                "SELECT COUNT(*), COUNT(k) FROM u",
            ),
            (
                "p0_3_union_all_3way_nullable_tdict",
                "WITH u AS ("
                "  SELECT UPPER(local_dict_str) AS k FROM events WHERE id < 30000 "
                "  UNION ALL "
                "  SELECT UPPER(local_dict_str) AS k FROM events WHERE id BETWEEN 30000 AND 59999 "
                "  UNION ALL "
                "  SELECT UPPER(local_dict_str) AS k FROM events WHERE id BETWEEN 60000 AND 89999"
                ") "
                "SELECT COUNT(*), COUNT(k) FROM u",
            ),
            # P0-3: COALESCE on nullable TransientDict (sentinel NULLs + valid_bits)
            (
                "p0_3_coalesce_tdict_literal",
                "SELECT COUNT(*), COUNT(COALESCE(UPPER(local_dict_str), 'fallback')), "
                "       SUM(CASE WHEN COALESCE(UPPER(local_dict_str), 'fallback') = 'fallback' THEN 1 ELSE 0 END) "
                "FROM events",
            ),
            (
                "p0_3_coalesce_tdict_two_exprs",
                "SELECT COUNT(*), COUNT(COALESCE(UPPER(local_dict_str), LOWER(local_dict_str))), "
                "       COUNT(COALESCE(UPPER(local_dict_str), UPPER(sorted_str))) "
                "FROM events",
            ),
            (
                "p0_3_coalesce_same_owned_tdict_mixed_nulls",
                "WITH s AS MATERIALIZED ("
                "  SELECT id, flag_col, UPPER(local_dict_str) AS u FROM events WHERE id < 40000"
                ") "
                "SELECT COUNT(*), COUNT(COALESCE(CASE WHEN flag_col = 1 THEN u ELSE NULL END, u)), "
                "       SUM(CASE WHEN COALESCE(CASE WHEN flag_col = 1 THEN u ELSE NULL END, u) IS NULL THEN 1 ELSE 0 END) "
                "FROM s",
            ),
            # P0-3: CASE on nullable TransientDict + chained COALESCE
            (
                "p0_3_case_tdict_vs_tdict_nullable",
                "SELECT grp_i32, COUNT(*), "
                "       COUNT(CASE WHEN grp_i32 % 2 = 0 THEN UPPER(local_dict_str) ELSE LOWER(local_dict_str) END) "
                "FROM events GROUP BY grp_i32 ORDER BY grp_i32",
            ),
            (
                "p0_3_case_tdict_vs_lit_nullable",
                "SELECT grp_i32, COUNT(*), "
                "       COUNT(CASE WHEN grp_i32 % 2 = 0 THEN UPPER(local_dict_str) ELSE 'lit' END), "
                "       COUNT(COALESCE(CASE WHEN grp_i32 % 2 = 0 THEN UPPER(local_dict_str) ELSE 'lit' END, 'fb')), "
                "       SUM(CASE WHEN COALESCE(CASE WHEN grp_i32 % 2 = 0 THEN UPPER(local_dict_str) ELSE 'lit' END, 'fb') = 'fb' THEN 1 ELSE 0 END) "
                "FROM events GROUP BY grp_i32 ORDER BY grp_i32",
            ),
            (
                "p0_3_case_tdict_nested_mixed_nulls",
                "WITH s AS MATERIALIZED ("
                "  SELECT grp_i32, flag_col, UPPER(local_dict_str) AS u FROM events WHERE id < 40000"
                ") "
                "SELECT grp_i32, COUNT(*), "
                "       COUNT(CASE WHEN flag_col = 2 THEN (CASE WHEN grp_i32 % 2 = 0 THEN u ELSE NULL END) ELSE 'alt' END) "
                "FROM s GROUP BY grp_i32 ORDER BY grp_i32",
            ),
            # P0-4: COUNT(nullable_expr) on NOT NULL table (col 0 & val are NOT NULL)
            (
                "p0_4_count_nullable_expr_on_not_null_table_ungrouped",
                "SELECT COUNT(*), COUNT(CASE WHEN val % 3 = 0 THEN val ELSE NULL END), "
                "       COUNT(NULLIF(val, 1)) "
                "FROM non_null_events",
            ),
            (
                "p0_4_count_nullable_expr_on_not_null_table_grouped",
                "SELECT tag, COUNT(*), COUNT(CASE WHEN val % 3 = 0 THEN val ELSE NULL END), "
                "       COUNT(NULLIF(val, 1)), "
                "       COUNT(CASE WHEN val % 2 = 0 THEN id ELSE NULL END) FILTER (WHERE val > 200) "
                "FROM non_null_events GROUP BY tag ORDER BY tag",
            ),
            # P1-1: Multi-iteration multi-segment FSST gather (exercises GatherStoreVarcharMetaKernel & CopyStoreVarcharKernel loops)
            (
                "p1_1_multi_iter_fsst_gather",
                "WITH g AS ("
                "  SELECT fsst_str FROM events WHERE grp_i32 IN (0, 1, 2, 3) "
                "  UNION ALL "
                "  SELECT fsst_str FROM events WHERE grp_i32 IN (4, 5)"
                ") "
                "SELECT COUNT(*), COUNT(fsst_str), SUM(LENGTH(fsst_str)) FROM g",
            ),
            # P2-2: INTERSECT ALL / EXCEPT ALL on dict columns
            (
                "p2_2_intersect_all_dict",
                "WITH t AS ("
                "  SELECT local_dict_str FROM events WHERE id < 20000 "
                "  INTERSECT ALL "
                "  SELECT local_dict_str FROM events WHERE id BETWEEN 10000 AND 29999"
                ") "
                "SELECT COUNT(*), COUNT(local_dict_str) FROM t",
            ),
            (
                "p2_2_except_all_dict",
                "WITH t AS ("
                "  SELECT local_dict_str FROM events WHERE id < 20000 "
                "  EXCEPT ALL "
                "  SELECT local_dict_str FROM events WHERE id < 10000"
                ") "
                "SELECT COUNT(*), COUNT(local_dict_str) FROM t",
            ),
        ]
        for label, sql in queries:
            _run_parity(gpu, cpu, sql, disable_spec, f"r2_{label}")
    finally:
        cpu.close()
