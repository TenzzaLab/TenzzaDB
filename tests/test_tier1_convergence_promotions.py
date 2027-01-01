# SPDX-License-Identifier: Apache-2.0
"""Phase 3 Slice P3-4 (AC-7.1..7.3): Tier1Base (DS=1) Convergence Promotions.

Verifies that all 5 JIT-free, distribution-agnostic mechanisms execute natively
under Tier1Base (both ``TENZZA_DISABLE_SPECIALIZATIONS=1`` and
``SET tenzza_disable_specializations = true``) with:
  1. ``agg.u4_ungrouped`` general ungrouped GPU reduction (A0/U1 bypassed).
  2. ``join.j7_sort_merge_range`` range join + ``DisjunctiveEqui`` OR-join.
  3. Runtime-measured SIP (.tzdb ZoneMap RG pruning & filtered-build Probe
     Bloom Bitmask pushdown) without emitting ``join.j4_semi_bloom`` or ``zeromat``.
  4. ``HashFastWindow`` unordered full-partition windows & ``QualifyTopK``.
  5. Format-native dictionary propagation (``DictCodePropagated`` / dict masks)
     without Tier-2 tags (``local_dict``, ``res_fixed``, ``str.s1_compressed``,
     ``str.s4_lex_dict_lut``, ``agg.a3_compressed_preagg``, ``expr.e1_lift``).
  6. Zero leakage across all 26 protected Tier-2 tokens + ``expr.e5_jit``,
     exact DuckDB 1.3.0 CPU parity, 0 CPU fallbacks, 0 evictions, and
     ``query_live_bytes == 0`` / ``store_pinned_bytes == 0``.
  7. AC-7.3 unseen randomized >= 1M-row multi-table workload achieving
     ``DS=1 >= 5.0x`` vs DuckDB 1.3.0 8T CPU and ``DS=1 <= 1.25x DS=0``.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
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

# All 26 protected Tier-2 tokens (20 red-line + 6 M5 fusion) plus JIT bypass tokens.
FORBIDDEN_DS1_TOKENS: tuple[str, ...] = (
    # 20 Tier-1 General Red-Line tokens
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
    # 6 M5 Fusion tokens
    "expr.tiny_alu",
    "agg.l2_radix",
    "agg.l2_radix_bitmask_distinct",
    "join.partitioned_zeromat",
    "sort.tiny_alu_topn",
    "str.short_key128",
    # JIT bypass tokens
    "expr.e5_jit",
    "tenzza_expr_jit_",
)


def _require_gpu() -> str:
    info = detect_gpu_device()
    if not info:
        pytest.skip("No GPU device detected for Tier1Base convergence tests")
    return info if isinstance(info, str) else "gpu"


def _norm_cell(v: Any) -> Any:
    if v is None:
        return (0, "")
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, (int, float)):
        fv = float(v)
        if math.isnan(fv):
            return (2, "nan")
        if math.isinf(fv):
            return (2, "inf" if fv > 0 else "-inf")
        return (1, round(fv, 4))
    try:
        fv = float(v)
        return (1, round(fv, 4))
    except Exception:
        return (3, str(v))


def _cell_eq(a: Any, b: Any, tol: float = 1e-4) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))
    except Exception:
        return str(a) == str(b)


def _assert_rows_equal(
    got: list[tuple], expected: list[tuple], ordered: bool = False, tol: float = 1e-4
) -> None:
    assert len(got) == len(expected), f"row count mismatch: {len(got)} != {len(expected)}"
    if not ordered:
        got = sorted(got, key=lambda r: tuple(_norm_cell(x) for x in r))
        expected = sorted(expected, key=lambda r: tuple(_norm_cell(x) for x in r))
    for idx, (rg, re) in enumerate(zip(got, expected)):
        assert len(rg) == len(re), f"col count mismatch at row {idx}"
        for col_i, (x, y) in enumerate(zip(rg, re)):
            assert _cell_eq(x, y, tol), f"mismatch at row {idx} col {col_i}: {x!r} != {y!r}"


def _walk_plan_nodes(obj: Any) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if "phys_plan" in obj or "execution_tier" in obj or "selected_variant" in obj:
            nodes.append(obj)
        for v in obj.values():
            nodes.extend(_walk_plan_nodes(v))
    elif isinstance(obj, list):
        for item in obj:
            nodes.extend(_walk_plan_nodes(item))
    return nodes


def _collect_profile_variants(profile: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for k in ("primary_variant",):
        v = profile.get(k)
        if isinstance(v, str) and v:
            found.append(v)
    for v in profile.get("executed_variants", []) or []:
        if isinstance(v, str) and v:
            found.append(v)
    for n in profile.get("nodes", []) or []:
        if not isinstance(n, dict):
            continue
        for fld in ("chosen_variant", "physical_variant", "selected_variant", "variant"):
            v = n.get(fld)
            if isinstance(v, str) and v:
                found.append(v)
    return found


def _assert_ds1_clean(con, sql: str) -> tuple[dict[str, Any], dict[str, Any]]:
    prof_raw = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    plan_raw = tenzza.status(con).get("last_plan_json")
    profile = json.loads(prof_raw) if prof_raw else {}
    plan = json.loads(plan_raw) if plan_raw else {}

    assert profile.get("execution_tier") == "Tier1Base", (
        f"expected Tier1Base in profile for SQL: {sql}, got {profile.get('execution_tier')!r}"
    )

    # Check profile variants against all 28 forbidden tokens.
    variants = _collect_profile_variants(profile)
    for v in variants:
        for tok in FORBIDDEN_DS1_TOKENS:
            assert tok not in v, f"DS=1 leak token {tok!r} in profile variant {v!r} for SQL: {sql}"

    # Check serialized profile & plan JSON text for forbidden Tier-2 tokens.
    for node in _walk_plan_nodes(plan):
        pp = node.get("phys_plan", node) if isinstance(node.get("phys_plan"), dict) else node
        if "execution_tier" in pp:
            assert pp["execution_tier"] == "Tier1Base", f"non-Tier1Base node: {pp}"
        if "expr_tier" in pp:
            assert pp["expr_tier"] == "E3BytecodeVM", f"non-E3 expr_tier in DS=1: {pp}"
        if "aot_template" in pp:
            assert pp["aot_template"] in ("None", "", None), f"AOT leak in DS=1: {pp}"
        if "use_sip_bloom" in pp:
            assert pp["use_sip_bloom"] is False, f"static use_sip_bloom leak in DS=1: {pp}"
        if "fusion_kind" in pp:
            assert pp["fusion_kind"] in ("None", "", None), f"fusion_kind leak in DS=1: {pp}"
        for fld in ("selected_variant", "shape_encoding_policy", "distribution_policy"):
            val = pp.get(fld)
            if isinstance(val, str):
                for tok in FORBIDDEN_DS1_TOKENS:
                    assert tok not in val, (
                        f"DS=1 plan leak token {tok!r} in {fld}={val!r} for SQL: {sql}"
                    )

    mem = con.execute(
        "SELECT query_live_bytes, store_pinned_bytes FROM tenzza_memory_stats()"
    ).fetchone()
    assert int(mem[0]) == 0, f"query_live_bytes leaked: {mem[0]}"
    assert int(mem[1]) == 0, f"store_pinned_bytes leaked: {mem[1]}"
    return profile, plan


def _exec_checked_ds1(
    gpu_con, cpu_con, sql: str, ordered: bool = False, tol: float = 1e-4
) -> tuple[list[tuple], dict[str, Any], dict[str, Any]]:
    st0 = tenzza.status(gpu_con)
    ss0 = tenzza.storage_stats(gpu_con)
    fb0 = int(st0.get("cpu_fallback_executions", 0))
    ev0 = int(ss0.get("eviction_count", 0))
    got = gpu_con.execute(sql).fetchall()
    st1 = tenzza.status(gpu_con)
    ss1 = tenzza.storage_stats(gpu_con)
    assert int(st1.get("cpu_fallback_executions", 0)) - fb0 == 0, f"CPU fallback on: {sql}"
    assert int(ss1.get("eviction_count", 0)) - ev0 == 0, f"GPU eviction on: {sql}"
    profile, plan = _assert_ds1_clean(gpu_con, sql)
    exp = cpu_con.execute(sql).fetchall()
    _assert_rows_equal(got, exp, ordered=ordered, tol=tol)
    return got, profile, plan


def _create_companion_tzdb(
    device: str, src_db: Path, tzdb_dir: Path, tables: list[str]
) -> Path:
    tzdb_dir.mkdir(parents=True, exist_ok=True)
    shell_db = tzdb_dir / "shell.db"
    ref = duckdb.connect(str(src_db), read_only=True, config={"threads": "4"})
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


def _open_ds1_conn(
    db_path: str, device: str, ds_mode: str, monkeypatch: pytest.MonkeyPatch, read_only: bool = True
):
    if ds_mode == "env":
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        con = tenzza.connect(db_path, mode="gpu", device=device, read_only=read_only)
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(db_path, mode="gpu", device=device, read_only=read_only)
        con.execute("SET tenzza_disable_specializations = true")
    con.execute("SET tenzza_profile = true")
    return con


@pytest.fixture(scope="module")
def promo_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    dev = _require_gpu()
    root = tmp_path_factory.mktemp("p3_4_promo")
    src_db = root / "promo_src.db"
    con = duckdb.connect(str(src_db), config={"threads": "4"})
    try:
        # Multi-RG sorted day_key fact table with dict-encoded string columns
        con.execute(
            """
            CREATE TABLE ledger_fact AS
            SELECT
                i::BIGINT AS row_id,
                (i // 2000)::INTEGER AS day_key,
                (i % 256)::INTEGER AS bucket_id,
                (i % 50000)::INTEGER AS acct_key,
                (i % 100000)::INTEGER AS event_ts,
                ((i * 37) % 10000)::BIGINT AS metric_a,
                (((i * 13) % 5000) / 10.0)::DOUBLE AS metric_b,
                'cat_' || lpad((i % 64)::VARCHAR, 2, '0') AS cat_lbl,
                'reg_' || lpad((i % 16)::VARCHAR, 2, '0') AS reg_lbl,
                'payload_' || (i % 1024)::VARCHAR || '_extra_wide_text' AS wide_note
            FROM range(400000) t(i)
            """
        )
        # Filtered dimension for SIP (both .tzdb ZoneMap RG pruning & Bloom bitmask)
        con.execute(
            """
            CREATE TABLE acct_dim AS
            SELECT
                i::INTEGER AS acct_key,
                (i % 200)::INTEGER AS day_key,
                (i % 10)::INTEGER AS tier_flag,
                ((i * 19) % 500)::BIGINT AS weight_val,
                'cat_' || lpad((i % 64)::VARCHAR, 2, '0') AS cat_lbl
            FROM range(50000) t(i)
            """
        )
        # Range intervals table for J7 sort-merge range join
        con.execute(
            """
            CREATE TABLE window_ranges AS
            SELECT
                i::INTEGER AS range_id,
                (i * 40)::INTEGER AS lo_ts,
                (i * 40 + 15)::INTEGER AS hi_ts,
                ((i % 7) + 1)::BIGINT AS factor_val
            FROM range(1500) t(i)
            """
        )
        # Disjunctive OR-join tables
        con.execute(
            """
            CREATE TABLE or_left AS
            SELECT
                i::INTEGER AS lid,
                (i % 8000)::INTEGER AS k1,
                ((i * 3 + 7) % 8000)::INTEGER AS k2,
                ((i * 11) % 500)::BIGINT AS lval
            FROM range(60000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE or_right AS
            SELECT
                i::INTEGER AS rid,
                (i * 17 % 8000)::INTEGER AS k1,
                (i * 29 % 8000)::INTEGER AS k2,
                ((i * 5) % 300)::BIGINT AS rval
            FROM range(1200) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    tzdb_shell = _create_companion_tzdb(
        dev,
        src_db,
        root / "tzdb_companion",
        ["ledger_fact", "acct_dim", "window_ranges", "or_left", "or_right"],
    )
    return {"src_db": src_db, "tzdb_shell": tzdb_shell}


@pytest.mark.parametrize("ds_mode", ["env", "sql"])
def test_p1_ungrouped_u4_in_tier1_base(
    promo_dbs: dict[str, Path], ds_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _require_gpu()
    cpu_con = duckdb.connect(str(promo_dbs["src_db"]), read_only=True, config={"threads": "4"})
    gpu_con = _open_ds1_conn(str(promo_dbs["tzdb_shell"]), dev, ds_mode, monkeypatch)
    try:
        queries = [
            "SELECT COUNT(*), COUNT(metric_a), SUM(metric_a), AVG(metric_b), MIN(event_ts), MAX(event_ts) FROM ledger_fact",
            "SELECT COUNT(*), SUM(metric_a) FILTER (WHERE bucket_id % 3 = 0), AVG(metric_b) FILTER (WHERE day_key < 100) FROM ledger_fact WHERE metric_a > 100",
            "SELECT COUNT(*), SUM(metric_a), MIN(metric_a), MAX(metric_a) FROM ledger_fact WHERE (metric_a % 7) = 9",
        ]
        for sql in queries:
            _, prof, _ = _exec_checked_ds1(gpu_con, cpu_con, sql)
            variants = _collect_profile_variants(prof)
            assert "agg.u4_ungrouped" in variants, f"expected agg.u4_ungrouped in profile: {variants}"

        # Also verify ZoneMap-pruned all-empty ungrouped agg parity & cleanliness.
        _exec_checked_ds1(
            gpu_con,
            cpu_con,
            "SELECT COUNT(*), SUM(metric_a), MIN(metric_a), MAX(metric_a) FROM ledger_fact WHERE metric_a < -1",
        )

        # Forced Tier-1 agg.a4_global_hash succeeds on grouped agg; Tier-2 tokens fail closed.
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a4_global_hash")
        _, prof_a4, _ = _exec_checked_ds1(
            gpu_con,
            cpu_con,
            "SELECT bucket_id, COUNT(*), SUM(metric_a) FROM ledger_fact WHERE bucket_id < 50 GROUP BY bucket_id",
        )
        assert "agg.a4_global_hash" in _collect_profile_variants(prof_a4)

        for forbidden_force in ("agg.a0_tree_rle", "expr.tiny_alu"):
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", forbidden_force)
            with pytest.raises(Exception, match="INELIGIBLE_FORCED_VARIANT"):
                gpu_con.execute("SELECT SUM(metric_a + 1) FROM ledger_fact WHERE bucket_id < 10").fetchall()
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("ds_mode", ["env", "sql"])
def test_p2_range_sort_merge_and_disjunctive_or_join_in_tier1_base(
    promo_dbs: dict[str, Path], ds_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _require_gpu()
    cpu_con = duckdb.connect(str(promo_dbs["src_db"]), read_only=True, config={"threads": "4"})
    gpu_con = _open_ds1_conn(str(promo_dbs["tzdb_shell"]), dev, ds_mode, monkeypatch)
    try:
        # 1. Range sort-merge join (join.j7_sort_merge_range)
        range_sql = """
            SELECT COUNT(*), SUM(f.metric_a * r.factor_val)
            FROM ledger_fact f
            JOIN window_ranges r
              ON f.event_ts >= r.lo_ts AND f.event_ts <= r.hi_ts
            WHERE f.day_key < 40
        """
        _, prof_r, plan_r = _exec_checked_ds1(gpu_con, cpu_con, range_sql)
        r_variants = _collect_profile_variants(prof_r)
        assert "join.j7_sort_merge_range" in r_variants, f"expected J7 in profile: {r_variants}"
        assert "RangeSortMerge" in json.dumps(plan_r), f"expected RangeSortMerge in plan: {plan_r}"

        # 2. Disjunctive OR-join (DisjunctiveEqui -> decomposed hash joins, NOT NLJ)
        or_sql = """
            SELECT COUNT(*), SUM(l.lval + r.rval)
            FROM or_left l
            JOIN or_right r
              ON l.k1 = r.k1 OR l.k2 = r.k2
            WHERE r.rid < 400
        """
        _, prof_o, plan_o = _exec_checked_ds1(gpu_con, cpu_con, or_sql)
        o_variants = _collect_profile_variants(prof_o)
        assert "DisjunctiveEqui" in json.dumps(plan_o), f"expected DisjunctiveEqui in plan: {plan_o}"
        assert any(v.startswith("join.j2") or v.startswith("join.j3") for v in o_variants), (
            f"expected hash join variants for DisjunctiveEqui: {o_variants}"
        )
        assert "join.j5_range_nlj" not in o_variants, f"unexpected NLJ fallback: {o_variants}"
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("ds_mode", ["env", "sql"])
def test_p3_runtime_measured_sip_without_j4_in_tier1_base(
    promo_dbs: dict[str, Path], ds_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _require_gpu()
    zm_sql = """
        SELECT d.tier_flag, COUNT(*) AS cnt, SUM(f.metric_a + d.weight_val) AS tot
        FROM ledger_fact f
        JOIN acct_dim d ON f.day_key = d.day_key
        WHERE d.day_key BETWEEN 10 AND 12 AND d.acct_key < 400
        GROUP BY d.tier_flag
    """
    bloom_sql = """
        SELECT d.tier_flag, COUNT(*) AS cnt, SUM(f.metric_a + d.weight_val) AS tot, AVG(f.metric_b) AS avg_b
        FROM ledger_fact f
        JOIN acct_dim d ON f.acct_key = d.acct_key
        WHERE d.tier_flag = 0
        GROUP BY d.tier_flag
    """
    cpu_con = duckdb.connect(str(promo_dbs["src_db"]), read_only=True, config={"threads": "4"})
    try:
        exp_zm = cpu_con.execute(zm_sql).fetchall()
        exp_bloom = cpu_con.execute(bloom_sql).fetchall()
    finally:
        cpu_con.close()

    # A. Multi-RG .tzdb ZoneMap RG pruning SIP
    tz_con = _open_ds1_conn(str(promo_dbs["tzdb_shell"]), dev, ds_mode, monkeypatch)
    try:
        fb0 = int(tenzza.status(tz_con).get("cpu_fallback_executions", 0))
        ev0 = int(tenzza.storage_stats(tz_con).get("eviction_count", 0))
        got_zm = tz_con.execute(zm_sql).fetchall()
        assert int(tenzza.status(tz_con).get("cpu_fallback_executions", 0)) - fb0 == 0
        assert int(tenzza.storage_stats(tz_con).get("eviction_count", 0)) - ev0 == 0
        prof_zm, _ = _assert_ds1_clean(tz_con, zm_sql)
        _assert_rows_equal(got_zm, exp_zm)
        triggers_zm = prof_zm.get("aqe_triggers", []) or []
        zm_reasons = [str(t.get("reason", "")) for t in triggers_zm if isinstance(t, dict)]
        assert any(
            t.get("trigger_kind") == "runtime_sip_activate" for t in triggers_zm if isinstance(t, dict)
        ), f"expected runtime_sip_activate on multi-RG .tzdb SIP, got triggers={triggers_zm}"
        assert any("zonemap" in r for r in zm_reasons), f"expected zonemap SIP reason: {zm_reasons}"
        zm_vars = _collect_profile_variants(prof_zm)
        assert any(v.startswith("join.j2") or v.startswith("join.j3") for v in zm_vars), zm_vars
    finally:
        tz_con.close()

    # B. DuckDB flat table filtered-build (> 4096 rows) Probe Bloom Bitmask SIP
    flat_con = _open_ds1_conn(str(promo_dbs["src_db"]), dev, ds_mode, monkeypatch)
    try:
        fb0 = int(tenzza.status(flat_con).get("cpu_fallback_executions", 0))
        ev0 = int(tenzza.storage_stats(flat_con).get("eviction_count", 0))
        got_bl = flat_con.execute(bloom_sql).fetchall()
        assert int(tenzza.status(flat_con).get("cpu_fallback_executions", 0)) - fb0 == 0
        assert int(tenzza.storage_stats(flat_con).get("eviction_count", 0)) - ev0 == 0
        prof_bl, _ = _assert_ds1_clean(flat_con, bloom_sql)
        _assert_rows_equal(got_bl, exp_bloom)
        triggers_bl = prof_bl.get("aqe_triggers", []) or []
        bl_reasons = [str(t.get("reason", "")) for t in triggers_bl if isinstance(t, dict)]
        assert any(
            t.get("trigger_kind") == "runtime_sip_activate" for t in triggers_bl if isinstance(t, dict)
        ), f"expected runtime_sip_activate on filtered-build Bloom SIP, got triggers={triggers_bl}"
        assert any("bloom_bitmask" in r for r in bl_reasons), f"expected bloom_bitmask reason: {bl_reasons}"
        bl_vars = _collect_profile_variants(prof_bl)
        assert any(v.startswith("join.j2") or v.startswith("join.j3") for v in bl_vars), bl_vars
    finally:
        flat_con.close()


@pytest.mark.parametrize("ds_mode", ["env", "sql"])
def test_p4_hash_fast_window_and_qualify_in_tier1_base(
    promo_dbs: dict[str, Path], ds_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _require_gpu()
    cpu_con = duckdb.connect(str(promo_dbs["src_db"]), read_only=True, config={"threads": "4"})
    gpu_con = _open_ds1_conn(str(promo_dbs["tzdb_shell"]), dev, ds_mode, monkeypatch)
    try:
        # 1. HashFastWindow unordered full-partition window aggs
        hfw_sql = """
            SELECT COUNT(*), SUM(part_sum), AVG(part_avg), SUM(part_cnt)
            FROM (
                SELECT
                    row_id,
                    SUM(metric_a) OVER (PARTITION BY bucket_id) AS part_sum,
                    AVG(metric_b) OVER (PARTITION BY bucket_id) AS part_avg,
                    COUNT(*) OVER (PARTITION BY bucket_id) AS part_cnt
                FROM ledger_fact
                WHERE day_key < 60
            ) t
        """
        _, prof_w, plan_w = _exec_checked_ds1(gpu_con, cpu_con, hfw_sql)
        assert "HashFastWindow" in json.dumps(plan_w), f"expected HashFastWindow in plan: {plan_w}"
        w_prof_variants = _collect_profile_variants(prof_w)
        assert any("window.native" in v for v in w_prof_variants), f"expected window.native in profile: {w_prof_variants}"
        assert "agg.u4_ungrouped" in w_prof_variants, f"expected agg.u4_ungrouped on outer agg: {w_prof_variants}"

        # 2. Partitioned ranking + QUALIFY Top-1 & Top-2 (exact parity, 0 fallbacks, 0 Tier-2 leaks)
        qual_top1_sql = """
            SELECT row_id, bucket_id, metric_a
            FROM ledger_fact
            WHERE day_key < 50
            QUALIFY ROW_NUMBER() OVER (PARTITION BY bucket_id ORDER BY metric_a DESC, row_id ASC) = 1
            ORDER BY bucket_id
        """
        _exec_checked_ds1(gpu_con, cpu_con, qual_top1_sql, ordered=True)

        qual_top2_sql = """
            SELECT row_id, bucket_id, metric_a
            FROM ledger_fact
            WHERE day_key < 50
            QUALIFY DENSE_RANK() OVER (PARTITION BY bucket_id ORDER BY metric_a DESC) <= 2
            ORDER BY bucket_id, metric_a DESC, row_id ASC
        """
        _exec_checked_ds1(gpu_con, cpu_con, qual_top2_sql, ordered=True)
    finally:
        gpu_con.close()
        cpu_con.close()


@pytest.mark.parametrize("ds_mode", ["env", "sql"])
def test_p5_format_native_dict_propagation_without_tier2_tags_in_tier1_base(
    promo_dbs: dict[str, Path], ds_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _require_gpu()
    cpu_con = duckdb.connect(str(promo_dbs["src_db"]), read_only=True, config={"threads": "4"})
    gpu_con = _open_ds1_conn(str(promo_dbs["tzdb_shell"]), dev, ds_mode, monkeypatch)
    try:
        # 1. Scan -> Filter -> Grouped Agg on dict-encoded VARCHAR column
        agg_sql = """
            SELECT cat_lbl, COUNT(*) AS cnt, SUM(metric_a) AS s_amt
            FROM ledger_fact
            WHERE cat_lbl <> 'cat_00'
            GROUP BY cat_lbl
            ORDER BY cat_lbl
        """
        _, prof_a, _ = _exec_checked_ds1(gpu_con, cpu_con, agg_sql, ordered=True)
        assert "DictPropagation" in (prof_a.get("fired_rules") or []), (
            f"expected DictPropagation fired in DS=1: {prof_a.get('fired_rules')}"
        )

        # 2. Equi-join on dict-encoded VARCHAR key + partitioned window
        join_win_sql = """
            SELECT cat_lbl, COUNT(*) AS cnt, SUM(part_sum) AS tot
            FROM (
                SELECT
                    f.cat_lbl,
                    SUM(f.metric_a + d.weight_val) OVER (PARTITION BY f.cat_lbl) AS part_sum
                FROM ledger_fact f
                JOIN (
                    SELECT DISTINCT cat_lbl, MAX(weight_val) AS weight_val
                    FROM acct_dim
                    WHERE tier_flag < 3
                    GROUP BY cat_lbl
                ) d ON f.cat_lbl = d.cat_lbl
                WHERE f.day_key < 80
            ) s
            GROUP BY cat_lbl
            ORDER BY cat_lbl
        """
        _, prof_jw, _ = _exec_checked_ds1(gpu_con, cpu_con, join_win_sql, ordered=True)
        assert "DictPropagation" in (prof_jw.get("fired_rules") or []), (
            f"expected DictPropagation fired on dict join+window in DS=1: {prof_jw.get('fired_rules')}"
        )
    finally:
        gpu_con.close()
        cpu_con.close()


def test_ac73_unseen_randomized_workload_ds1_speedup_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-7.3: Unseen randomized >= 1M-row schema exercising all 5 promoted mechanisms
    must achieve DS=1 >= 5.0x speedup vs DuckDB 1.3.0 8T CPU and DS=1 <= 1.25x DS=0.
    """
    dev = _require_gpu()
    rng = random.Random(20270101)
    pfx = f"u{rng.randrange(16**6):06x}"
    t_events = f"{pfx}_events"
    t_entities = f"{pfx}_entities"
    t_bands = f"{pfx}_bands"
    c_id = f"{pfx}_id"
    c_day = f"{pfx}_day"
    c_ent = f"{pfx}_ent"
    c_grp = f"{pfx}_grp"
    c_ts = f"{pfx}_ts"
    c_amt = f"{pfx}_amt"
    c_wt = f"{pfx}_wt"
    c_tag = f"{pfx}_tag"
    c_lo = f"{pfx}_lo"
    c_hi = f"{pfx}_hi"
    c_flag = f"{pfx}_flag"

    n_events = 8_000_000
    n_entities = 200_000
    n_bands = 32

    src_db = tmp_path / f"{pfx}_src.db"
    setup_con = duckdb.connect(str(src_db), config={"threads": "8"})
    try:
        setup_con.execute(
            f"""
            CREATE TABLE {t_events} AS
            SELECT
                i::BIGINT AS {c_id},
                (i // 20000)::INTEGER AS {c_day},
                (i % {n_entities})::INTEGER AS {c_ent},
                (i % 4096)::INTEGER AS {c_grp},
                (i % 200000)::INTEGER AS {c_ts},
                ((i * 41 + 17) % 50000)::BIGINT AS {c_amt},
                (((i * 19) % 10000) / 100.0)::DOUBLE AS {c_wt},
                '{pfx}_k_' || lpad((i % 128)::VARCHAR, 3, '0') AS {c_tag}
            FROM range({n_events}) t(i)
            """
        )
        setup_con.execute(
            f"""
            CREATE TABLE {t_entities} AS
            SELECT
                i::INTEGER AS {c_day},
                (i // 10)::INTEGER AS {c_flag},
                ((i * 23) % 1000)::BIGINT AS {c_wt},
                '{pfx}_k_' || lpad((i % 128)::VARCHAR, 3, '0') AS {c_tag}
            FROM range(400) t(i)
            """
        )
        setup_con.execute(
            f"""
            CREATE TABLE {t_bands} AS
            SELECT
                i::INTEGER AS {c_id},
                (i * 6000)::INTEGER AS {c_lo},
                (i * 6000 + 300)::INTEGER AS {c_hi},
                ((i % 9) + 1)::BIGINT AS {c_wt}
            FROM range({n_bands}) t(i)
            """
        )
        setup_con.execute("CHECKPOINT")
    finally:
        setup_con.close()

    tzdb_shell = _create_companion_tzdb(
        dev, src_db, tmp_path / f"{pfx}_tzdb", [t_events, t_entities, t_bands]
    )

    workload: list[tuple[str, str, bool]] = [
        (
            "ungrouped_u4",
            f"""
            SELECT COUNT(*), SUM({c_amt}), AVG({c_wt}), MIN({c_ts}), MAX({c_ts}),
                   SUM({c_amt}) FILTER (WHERE {c_grp} % 5 = 0),
                   AVG({c_wt}) FILTER (WHERE {c_grp} % 7 = 0)
            FROM {t_events}
            WHERE {c_amt} > 500
            """,
            False,
        ),
        (
            "range_j7",
            f"""
            SELECT COUNT(*), SUM(e.{c_amt} * b.{c_wt})
            FROM {t_events} e
            JOIN {t_bands} b
              ON e.{c_ts} >= b.{c_lo} AND e.{c_ts} <= b.{c_hi}
            WHERE e.{c_day} < 15
            """,
            False,
        ),
        (
            "sip_join",
            f"""
            SELECT d.{c_day}, COUNT(*) AS cnt, SUM(e.{c_amt} + d.{c_wt}) AS tot
            FROM {t_events} e
            JOIN {t_entities} d ON e.{c_day} = d.{c_day}
            WHERE d.{c_flag} = 12
            GROUP BY d.{c_day}
            ORDER BY d.{c_day}
            """,
            True,
        ),
        (
            "hash_fast_window",
            f"""
            SELECT COUNT(*), SUM(p_sum), AVG(p_avg), SUM(p_cnt)
            FROM (
                SELECT
                    {c_id},
                    SUM({c_amt}) OVER (PARTITION BY {c_grp}) AS p_sum,
                    AVG({c_wt}) OVER (PARTITION BY {c_grp}) AS p_avg,
                    COUNT(*) OVER (PARTITION BY {c_grp}) AS p_cnt
                FROM {t_events}
            ) w
            """,
            False,
        ),
        (
            "dict_prop_agg",
            f"""
            SELECT {c_tag}, {c_grp} % 16 AS sub_g, COUNT(*) AS cnt,
                   SUM({c_amt}) AS s_amt, AVG({c_wt}) AS a_wt
            FROM {t_events}
            WHERE {c_tag} <> '{pfx}_k_000'
            GROUP BY {c_tag}, {c_grp} % 16
            ORDER BY {c_tag}, sub_g
            """,
            True,
        ),
    ]

    # 1. DuckDB 1.3.0 8T CPU baseline (best of 3 after warmup)
    cpu_con = duckdb.connect(str(src_db), read_only=True, config={"threads": "8"})
    cpu_rows: dict[str, list[tuple]] = {}
    cpu_ms: dict[str, float] = {}
    try:
        cpu_con.execute(f"SELECT COUNT(*) FROM {t_events}").fetchall()
        for name, sql, _ in workload:
            cpu_con.execute(sql).fetchall()
            best = float("inf")
            rows: list[tuple] = []
            for _ in range(3):
                t0 = time.perf_counter()
                rows = cpu_con.execute(sql).fetchall()
                best = min(best, (time.perf_counter() - t0) * 1000.0)
            cpu_rows[name] = rows
            cpu_ms[name] = best
    finally:
        cpu_con.close()

    # 2. GPU DS=0 and DS=1 timings + strict parity & DS=1 cleanliness checks
    gpu_ms: dict[str, dict[str, float]] = {"0": {}, "1": {}}
    for ds in ("0", "1"):
        if ds == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(tzdb_shell), mode="gpu", device=dev, read_only=True, cpu_threads=8
        )
        try:
            # Warmup all queries so .tzdb columns are GPU-resident
            for _, sql, _ in workload:
                con.execute(sql).fetchall()
            ev0 = int(tenzza.storage_stats(con).get("eviction_count", 0))
            for name, sql, ordered in workload:
                fb0 = int(tenzza.status(con).get("cpu_fallback_executions", 0))
                best = float("inf")
                got: list[tuple] = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    got = con.execute(sql).fetchall()
                    best = min(best, (time.perf_counter() - t0) * 1000.0)
                st = tenzza.status(con)
                ss = tenzza.storage_stats(con)
                assert int(st.get("cpu_fallback_executions", 0)) - fb0 == 0, f"DS={ds} fallback on {name}"
                assert int(ss.get("eviction_count", 0)) - ev0 == 0, f"DS={ds} eviction on {name}"
                _assert_rows_equal(got, cpu_rows[name], ordered=ordered, tol=1e-3)
                gpu_ms[ds][name] = best
            if ds == "1":
                # Verify all 5 promoted mechanisms fired cleanly with zero Tier-2 leaks (profiled pass).
                con.execute("SET tenzza_profile = true")
                for name, sql, _ in workload:
                    con.execute(sql).fetchall()
                    prof, plan = _assert_ds1_clean(con, sql)
                    if name == "ungrouped_u4":
                        assert "agg.u4_ungrouped" in _collect_profile_variants(prof), prof
                    elif name == "range_j7":
                        assert "join.j7_sort_merge_range" in _collect_profile_variants(prof), prof
                    elif name == "sip_join":
                        trigs = prof.get("aqe_triggers", []) or []
                        assert any(
                            t.get("trigger_kind") == "runtime_sip_activate"
                            for t in trigs
                            if isinstance(t, dict)
                        ), trigs
                    elif name == "hash_fast_window":
                        assert "HashFastWindow" in json.dumps(plan), plan
                    elif name == "dict_prop_agg":
                        assert "DictPropagation" in (prof.get("fired_rules") or []), prof
            mem = con.execute(
                "SELECT query_live_bytes, store_pinned_bytes FROM tenzza_memory_stats()"
            ).fetchone()
            assert int(mem[0]) == 0 and int(mem[1]) == 0
        finally:
            con.close()

    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    tot_cpu = sum(cpu_ms.values())
    tot_ds0 = sum(gpu_ms["0"].values())
    tot_ds1 = sum(gpu_ms["1"].values())
    ds1_speedup = tot_cpu / tot_ds1
    ds1_over_ds0 = tot_ds1 / tot_ds0

    print(
        f"\n[AC-7.3 UNSEEN {n_events:,} ROWS] CPU_8T={tot_cpu:.1f}ms | DS0={tot_ds0:.1f}ms ({tot_cpu/tot_ds0:.2f}x) | "
        f"DS1={tot_ds1:.1f}ms ({ds1_speedup:.2f}x) | DS1/DS0={ds1_over_ds0:.3f}x"
    )
    for name, _, _ in workload:
        print(
            f"  {name:<18}: CPU={cpu_ms[name]:7.2f}ms | DS0={gpu_ms['0'][name]:6.2f}ms | "
            f"DS1={gpu_ms['1'][name]:6.2f}ms ({cpu_ms[name]/gpu_ms['1'][name]:5.2f}x)"
        )

    assert ds1_speedup >= 5.0, (
        f"AC-7.3 failed: DS=1 speedup {ds1_speedup:.2f}x < 5.0x "
        f"(CPU={tot_cpu:.1f}ms, DS1={tot_ds1:.1f}ms)"
    )
    assert ds1_over_ds0 <= 1.25, (
        f"AC-7.3 failed: DS=1/DS=0 ratio {ds1_over_ds0:.3f}x > 1.25x "
        f"(DS1={tot_ds1:.1f}ms, DS0={tot_ds0:.1f}ms)"
    )
