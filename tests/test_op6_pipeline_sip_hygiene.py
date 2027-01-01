# SPDX-License-Identifier: Apache-2.0
"""OP6 Pipeline / Execution / SIP & DS=0 vs DS=1 Hygiene regression suite.

Verifies:
  1. Static cross-slice API compatibility & layer invariants (SC-12, defaulted params).
  2. P1-3 Fallback Child Exactness & Zero Double Multi-Way Join Execution:
     - AGG -> FILTER -> PROJ -> JOIN (grouped/ungrouped, VARCHAR/fixed keys, 0-row filter, HAVING)
     - AGG -> PROJ -> FILTER -> JOIN (non-E3 string filter + 0-row filter)
     - Multi-way JOIN -> VARCHAR GROUP BY executes each join node exactly once.
  3. DictLiftedAgg direct routing parity under DS=0 and DS=1.
  4. Exact Two-Case SIP Gating & DELIM_JOIN Bloom hygiene:
     - <= 4096-row J1 build, unfiltered L2-resident build, filtered > 4096-row build,
       and L2-resident correlated DELIM_JOIN (INNER/LEFT/SEMI/ANTI).
  5. Aligned L2/2 J3 hash-join authorization across INNER/LEFT/SEMI/ANTI in DS=1 & DS=0.
  6. Multi-key VARCHAR ROLLUP A4-when-fits-VRAM hygiene under DS=0 & DS=1.
  7. DS=1 SEMI dedup key/policy eligibility, 3-key ANTI (no inline anti-Bloom / AUTO leak),
     and MARK join dual-mode parity (0 fallbacks, 0 evictions).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import read_status, read_storage_stats  # noqa: E402


def _require_gpu() -> str:
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("OP6 pipeline/SIP hygiene GPU tests require an available GPU")
    return dev


def _norm_cell(v: Any) -> tuple[int, Any]:
    if v is None:
        return (0, None)
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, (int, float)):
        f = float(v)
        if math.isnan(f):
            return (2, "NaN")
        return (3, round(f, 5))
    return (4, str(v))


def _assert_multiset_parity(
    got: list[tuple[Any, ...]],
    ref: list[tuple[Any, ...]],
    *,
    label: str,
) -> None:
    assert len(got) == len(ref), f"[{label}] row count mismatch: got={len(got)} ref={len(ref)}"
    sg = sorted(got, key=lambda r: tuple(_norm_cell(x) for x in r))
    sr = sorted(ref, key=lambda r: tuple(_norm_cell(x) for x in r))
    for idx, (ra, rb) in enumerate(zip(sg, sr)):
        assert len(ra) == len(rb), f"[{label}] col width mismatch at row {idx}"
        for va, vb in zip(ra, rb):
            if va is None or vb is None:
                assert va is None and vb is None, (
                    f"[{label}] NULL mismatch at row {idx}: {ra} vs {rb}"
                )
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                assert math.isclose(float(va), float(vb), rel_tol=1e-6, abs_tol=1e-6), (
                    f"[{label}] numeric mismatch at row {idx}: {ra} vs {rb}"
                )
            else:
                assert va == vb, f"[{label}] value mismatch at row {idx}: {ra} vs {rb}"


def _compute_cpu_refs(
    db_path: Path, queries: dict[str, str], threads: int = 2
) -> dict[str, list[tuple[Any, ...]]]:
    if threads >= 4:
        cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": 4})
    else:
        cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": 2})
    try:
        return {k: cpu_con.execute(sql).fetchall() for k, sql in queries.items()}
    finally:
        cpu_con.close()


def _collect_variants(prof: dict[str, Any], status: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for n in prof.get("nodes", []):
        cv = str(n.get("chosen_variant", "")).strip()
        if cv:
            out.add(cv)
    pv = str(status.get("physical_variant", "") or "").strip()
    if pv:
        for tok in pv.replace("+", ",").split(","):
            t = tok.strip()
            if t:
                out.add(t)
    return out


def _run_dual_mode_checked(
    gpu_con: Any,
    ref: list[tuple[Any, ...]],
    sql: str,
    *,
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run SQL on GPU in DS=0 & DS=1 against CPU oracle ref; return (prof_ds0, prof_ds1)."""
    profiles: dict[str, dict[str, Any]] = {}
    for mode_name, disable_spec in (("ds0", False), ("ds1", True)):
        gpu_con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        gpu_con.execute("SET tenzza_profile = true")
        before = read_status(gpu_con)
        st_before = read_storage_stats(gpu_con)
        got = gpu_con.execute(sql).fetchall()
        after = read_status(gpu_con)
        st_after = read_storage_stats(gpu_con)
        native_delta = int(after["native_query_executions"]) - int(before["native_query_executions"])
        fb_delta = int(after["cpu_fallback_executions"]) - int(before["cpu_fallback_executions"])
        evict_delta = int(st_after.get("eviction_count", 0)) - int(st_before.get("eviction_count", 0))
        assert fb_delta == 0, (
            f"[{label}/{mode_name}] unexpected CPU fallback delta={fb_delta} "
            f"(code={after.get('support_code')!r}, msg={after.get('support_message')!r})"
        )
        assert evict_delta == 0, f"[{label}/{mode_name}] unexpected VRAM eviction delta={evict_delta}"
        assert native_delta > 0, f"[{label}/{mode_name}] expected native GPU execution"
        _assert_multiset_parity(got, ref, label=f"{label}/{mode_name}")
        raw_prof = gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
        prof = json.loads(raw_prof) if raw_prof else {}
        prof["_observed_variants"] = sorted(_collect_variants(prof, after))
        profiles[mode_name] = prof
    return profiles["ds0"], profiles["ds1"]


# ---------------------------------------------------------------------------
# 1. Pure-CPU Source & Cross-Slice API Contract Checks
# ---------------------------------------------------------------------------
def test_op6_source_and_api_contracts() -> None:
    """Verify OP6 cross-slice defaulted APIs, L2/2 threshold alignment, and SC-12 hygiene."""
    agg_sink_hpp = (
        PROJECT_ROOT / "extension/src/executor/operators/agg_sink.hpp"
    ).read_text(encoding="utf-8")
    assert "DeviceTable *fallback_child_table_out = nullptr" in agg_sink_hpp

    cost_hpp = (PROJECT_ROOT / "extension/src/planner/gpu_cost_model.hpp").read_text(
        encoding="utf-8"
    )
    assert "bool build_is_filtered = true" in cost_hpp

    join_aqe_cpp = (PROJECT_ROOT / "extension/src/executor/join_runtime_aqe.cpp").read_text(
        encoding="utf-8"
    )
    assert "EstimateBuildHashTableBytes(build_rows, num_keys) > (l2 / 2ULL)" in join_aqe_cpp

    exec_files = (
        "extension/src/executor/ops_agg_fused_e3.cpp",
        "extension/src/executor/operators/agg_sink.hpp",
        "extension/src/executor/operators/agg_sink.cpp",
        "extension/src/executor/ops_join_sip.cpp",
        "extension/src/executor/operators/join_sink_probe.cpp",
        "extension/src/executor/join_runtime_aqe.cpp",
        "extension/src/executor/ops_agg_ext.cpp",
    )
    for rel in exec_files:
        text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "\r" not in text, f"{rel} contains CR bytes"
        assert not re.search(r'#\s*include\s*[<"]optimizer/', text), (
            f"SC-12 violation: {rel} includes optimizer/"
        )


# ---------------------------------------------------------------------------
# 2. P1-3 Fallback Child Exactness & Zero Double Join Subtree Execution
# ---------------------------------------------------------------------------
def test_agg_filter_proj_join_fallback_parity_and_single_exec(tmp_path: Path) -> None:
    """Verify AGG -> FILTER/PROJ -> JOIN fallback preserves exact rows/bindings & runs joins once."""
    dev = _require_gpu()
    db_path = tmp_path / "op6_fallback_join.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 2})
    init_con.execute(
        """
        CREATE TABLE op6_fact AS
        SELECT
            i::BIGINT AS fid,
            (i % 2000)::INT AS d1_k,
            (i % 500)::INT AS d2_k,
            ((i % 41) - 10)::BIGINT AS qty,
            CAST(((i % 97) + 1) * 1.25 AS DOUBLE) AS price
        FROM range(0, 60000) t(i);

        CREATE TABLE op6_d1 AS
        SELECT
            i::INT AS d1_k,
            'cat_' || CAST(i % 35 AS VARCHAR) AS d1_cat,
            'lbl_' || CAST(i AS VARCHAR) AS d1_lbl,
            (i % 13)::INT AS d1_grp
        FROM range(0, 2000) t(i);

        CREATE TABLE op6_d2 AS
        SELECT
            i::INT AS d2_k,
            'reg_' || CAST(i % 17 AS VARCHAR) AS d2_reg,
            (i % 7)::INT AS d2_flag
        FROM range(0, 500) t(i);
        """
    )
    init_con.close()

    queries = {
        "multi_join_varchar": """
            SELECT d1.d1_cat, d2.d2_reg, COUNT(*) AS cnt, SUM(f.qty * f.price) AS rev
            FROM op6_fact f
            JOIN op6_d1 d1 ON f.d1_k = d1.d1_k
            JOIN op6_d2 d2 ON f.d2_k = d2.d2_k
            GROUP BY d1.d1_cat, d2.d2_reg
        """,
        "agg_flt_proj_join_having": """
            SELECT d1_cat, d1_grp, SUM(net_amt) AS total_net, COUNT(*) AS n
            FROM (
                SELECT
                    d1.d1_cat,
                    d1.d1_grp,
                    (f.qty * f.price) + d2.d2_flag AS net_amt,
                    f.qty AS q,
                    d2.d2_reg
                FROM op6_fact f
                JOIN op6_d1 d1 ON f.d1_k = d1.d1_k
                JOIN op6_d2 d2 ON f.d2_k = d2.d2_k
            ) sub
            WHERE q > 5 AND net_amt > 100.0 AND d2_reg LIKE 'reg_1%'
            GROUP BY d1_cat, d1_grp
            HAVING SUM(net_amt) > 5000.0
        """,
        "agg_proj_flt_join": """
            SELECT grp_code, SUM(scaled) AS s, COUNT(*) AS c
            FROM (
                SELECT (d1.d1_grp + d2.d2_flag) AS grp_code, (f.qty * 3) AS scaled
                FROM op6_fact f
                JOIN op6_d1 d1 ON f.d1_k = d1.d1_k
                JOIN op6_d2 d2 ON f.d2_k = d2.d2_k
                WHERE d1.d1_lbl LIKE '%7%' AND f.qty > 0
            ) t
            GROUP BY grp_code
        """,
        "empty_flt_grouped": """
            SELECT d1_cat, SUM(net_amt) AS s, COUNT(*) AS c
            FROM (
                SELECT d1.d1_cat, (f.qty * f.price) AS net_amt, f.qty
                FROM op6_fact f
                JOIN op6_d1 d1 ON f.d1_k = d1.d1_k
            ) s
            WHERE qty > 999999
            GROUP BY d1_cat
        """,
        "empty_flt_ungrouped": """
            SELECT COUNT(*) AS c, SUM(net_amt) AS s
            FROM (
                SELECT (f.qty * f.price) AS net_amt, f.qty
                FROM op6_fact f
                JOIN op6_d1 d1 ON f.d1_k = d1.d1_k
            ) s
            WHERE qty > 999999
        """,
        "distinct_flt_proj_join": """
            SELECT k_mod, COUNT(DISTINCT d1_cat) AS ndv_cat, SUM(v_expr) AS s
            FROM (
                SELECT (d1.d1_grp % 5) AS k_mod, d1.d1_cat, (f.qty + d2.d2_flag) AS v_expr, f.qty
                FROM op6_fact f
                JOIN op6_d1 d1 ON f.d1_k = d1.d1_k
                JOIN op6_d2 d2 ON f.d2_k = d2.d2_k
            ) s
            WHERE qty >= 0 AND v_expr > 4
            GROUP BY k_mod
        """,
    }
    refs = _compute_cpu_refs(db_path, queries)

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        # 2a. Multi-way JOIN -> VARCHAR GROUP BY (must execute each join ONCE, zero double exec).
        p0, p1 = _run_dual_mode_checked(
            gpu_con, refs["multi_join_varchar"], queries["multi_join_varchar"], label="multi_join_varchar"
        )
        for tag, prof in (("ds0", p0), ("ds1", p1)):
            joins = [n for n in prof.get("nodes", []) if n.get("op_name") == "COMPARISON_JOIN"]
            assert len(joins) == 2, (
                f"[multi_join_varchar/{tag}] expected exactly 2 COMPARISON_JOIN executions "
                f"(no double subtree execution), got {len(joins)}: {joins}"
            )

        # 2b. AGG -> FILTER -> PROJ -> JOIN with non-trivial projection + filter + HAVING.
        p0_fp, p1_fp = _run_dual_mode_checked(
            gpu_con,
            refs["agg_flt_proj_join_having"],
            queries["agg_flt_proj_join_having"],
            label="agg_flt_proj_join_having",
        )
        for tag, prof in (("ds0", p0_fp), ("ds1", p1_fp)):
            joins = [n for n in prof.get("nodes", []) if n.get("op_name") == "COMPARISON_JOIN"]
            assert len(joins) == 2, (
                f"[agg_flt_proj_join_having/{tag}] expected 2 join executions, got {len(joins)}"
            )

        # 2c..2e. PROJ->FILTER->JOIN, empty-filter grouped/ungrouped, COUNT(DISTINCT) over filter+proj+join.
        for lbl in (
            "agg_proj_flt_join",
            "empty_flt_grouped",
            "empty_flt_ungrouped",
            "distinct_flt_proj_join",
        ):
            _run_dual_mode_checked(gpu_con, refs[lbl], queries[lbl], label=lbl)
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# 3. DictLiftedAgg Direct Routing Parity
# ---------------------------------------------------------------------------
def test_dict_lifted_agg_direct_routing_parity(tmp_path: Path) -> None:
    """Verify DictLiftedAgg routes cleanly via ExecuteStandardAggDirect under DS=0 & DS=1."""
    dev = _require_gpu()
    db_path = tmp_path / "op6_dict_lift.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 2})
    init_con.execute(
        """
        CREATE TABLE op6_dict_src AS
        SELECT
            i::BIGINT AS id,
            'token_' || CAST(i % 48 AS VARCHAR) AS low_card_s,
            '  Mix_' || CAST(i % 32 AS VARCHAR) || '  ' AS pad_s,
            (i % 100)::BIGINT AS metric
        FROM range(0, 120000) t(i);
        """
    )
    init_con.close()

    queries = {
        "dict_lift_bare": (
            "SELECT low_card_s, COUNT(*) AS c, SUM(metric) AS s "
            "FROM op6_dict_src GROUP BY low_card_s"
        ),
        "dict_lift_computed": (
            "SELECT UPPER(TRIM(pad_s)) AS norm_s, COUNT(*) AS c, SUM(metric) AS s "
            "FROM op6_dict_src GROUP BY 1"
        ),
    }
    refs = _compute_cpu_refs(db_path, queries)

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        for lbl, sql in queries.items():
            _run_dual_mode_checked(gpu_con, refs[lbl], sql, label=lbl)
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# 4. Exact Two-Case SIP Gating & DELIM_JOIN Bloom Hygiene
# ---------------------------------------------------------------------------
def test_two_case_sip_gating_and_delim_join_hygiene(tmp_path: Path) -> None:
    """Verify Two-Case SIP gating on <=4096 J1, unfiltered L2, filtered >4096, and DELIM_JOIN."""
    dev = _require_gpu()
    db_path = tmp_path / "op6_sip_delim.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 2})
    init_con.execute(
        """
        CREATE TABLE op6_probe AS
        SELECT
            i::BIGINT AS pid,
            (i % 500)::INT AS small_k,
            (i % 20000)::INT AS dim_k,
            (i % 40000)::INT AS filt_k,
            (i % 100)::BIGINT AS val
        FROM range(0, 150000) t(i);

        CREATE TABLE op6_small_build AS
        SELECT i::INT AS small_k, (i % 17)::INT AS sb_grp
        FROM range(0, 500) t(i);

        CREATE TABLE op6_unfiltered_dim AS
        SELECT i::INT AS dim_k, (i % 23)::INT AS dim_grp
        FROM range(0, 20000) t(i);

        CREATE TABLE op6_filtered_dim AS
        SELECT i::INT AS filt_k, (i % 4)::INT AS keep_flag, (i % 19)::INT AS f_grp
        FROM range(0, 40000) t(i);

        CREATE TABLE op6_delim_outer AS
        SELECT i::INT AS ok, (i % 6000)::INT AS grp, (i % 100)::DOUBLE AS amt
        FROM range(0, 60000) t(i);
        """
    )
    init_con.close()

    queries = {
        "sip_j1_500_build": (
            "SELECT b.sb_grp, COUNT(*) AS c, SUM(p.val) AS s "
            "FROM op6_probe p JOIN op6_small_build b ON p.small_k = b.small_k "
            "GROUP BY b.sb_grp"
        ),
        "sip_unfiltered_inner": (
            "SELECT d.dim_grp, COUNT(*) AS c, SUM(p.val) AS s "
            "FROM op6_probe p JOIN op6_unfiltered_dim d ON p.dim_k = d.dim_k "
            "GROUP BY d.dim_grp"
        ),
        "sip_unfiltered_semi": (
            "SELECT COUNT(*) AS c, SUM(p.val) AS s FROM op6_probe p "
            "WHERE EXISTS (SELECT 1 FROM op6_unfiltered_dim d WHERE d.dim_k = p.dim_k)"
        ),
        "sip_unfiltered_anti": (
            "SELECT COUNT(*) AS c, SUM(p.val) AS s FROM op6_probe p "
            "WHERE NOT EXISTS (SELECT 1 FROM op6_unfiltered_dim d WHERE d.dim_k = p.dim_k)"
        ),
        "sip_filtered_10k_build": (
            "SELECT d.f_grp, COUNT(*) AS c, SUM(p.val) AS s "
            "FROM op6_probe p JOIN op6_filtered_dim d ON p.filt_k = d.filt_k "
            "WHERE d.keep_flag = 1 GROUP BY d.f_grp"
        ),
        "delim_l2_build": """
            SELECT COUNT(*) AS c, SUM(o.amt) AS s
            FROM op6_delim_outer o
            WHERE o.amt > (
                SELECT AVG(i.amt) FROM op6_delim_outer i WHERE i.grp = o.grp
            )
        """,
    }
    refs = _compute_cpu_refs(db_path, queries)

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        # 4a. <= 4096-row J1 build: exact parity, no negative-ROI runtime SIP Bloom activation.
        p0_j1, _ = _run_dual_mode_checked(
            gpu_con, refs["sip_j1_500_build"], queries["sip_j1_500_build"], label="sip_j1_500_build"
        )
        j1_trigs = [
            t for t in p0_j1.get("aqe_triggers", []) if "sip" in str(t.get("trigger_kind", "")).lower()
        ]
        assert not j1_trigs, f"<=4096-row J1 build must not activate runtime SIP Bloom: {j1_trigs}"

        # 4b. Unfiltered L2-resident build (INNER, SEMI, ANTI): no negative-ROI SIP Bloom.
        for lbl in ("sip_unfiltered_inner", "sip_unfiltered_semi", "sip_unfiltered_anti"):
            p0_u, _ = _run_dual_mode_checked(gpu_con, refs[lbl], queries[lbl], label=lbl)
            sip_trigs = [
                t
                for t in p0_u.get("aqe_triggers", [])
                if "sip" in str(t.get("trigger_kind", "")).lower()
                and "zonemap" not in str(t.get("reason", "")).lower()
            ]
            assert not sip_trigs, f"[{lbl}] unfiltered L2 build must not trigger SIP Bloom: {sip_trigs}"

        # 4c. Filtered > 4096-row build (10K surviving rows out of 40K): exact parity in DS=0 & DS=1.
        _run_dual_mode_checked(
            gpu_con,
            refs["sip_filtered_10k_build"],
            queries["sip_filtered_10k_build"],
            label="sip_filtered_10k_build",
        )

        # 4d. Correlated DELIM_JOIN with L2-resident consumer (6000 groups): exact parity,
        #     zero negative-ROI delim SIP Bloom activation.
        p0_del, _ = _run_dual_mode_checked(
            gpu_con, refs["delim_l2_build"], queries["delim_l2_build"], label="delim_l2_build"
        )
        delim_sip_trigs = [
            t
            for t in p0_del.get("aqe_triggers", [])
            if "delim_sip_bloom" in str(t.get("reason", "")).lower()
        ]
        assert not delim_sip_trigs, (
            f"L2-resident DELIM_JOIN must not build delim SIP Bloom: {delim_sip_trigs}"
        )
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# 5. Aligned L2/2 J3 Authorization (INNER / LEFT / SEMI / ANTI, DS=1 & DS=0)
# ---------------------------------------------------------------------------
def test_large_join_j3_selection_semi_anti_inner_ds1_and_ds0(tmp_path: Path) -> None:
    """Verify builds > L2/2 authorize general J3 across INNER/LEFT/SEMI/ANTI in DS=1 & DS=0."""
    dev = _require_gpu()
    db_path = tmp_path / "op6_j3_large.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 4})
    # 1.15M build rows -> NextPow2(2.3M) = 4,194,304 * 16B + 4.6MB = ~71.7 MiB > L2/2 (36 MiB on sm_89).
    init_con.execute(
        """
        CREATE TABLE op6_j3_build AS
        SELECT (i * 2)::INT AS k, (i % 19)::INT AS bv
        FROM range(0, 1150000) t(i);

        CREATE TABLE op6_j3_probe AS
        SELECT (i % 2400000)::INT AS k, (i % 13)::BIGINT AS pv
        FROM range(0, 1200000) t(i);
        """
    )
    init_con.close()

    queries = {
        "j3_inner": (
            "SELECT COUNT(*) AS c, SUM(p.pv + b.bv) AS s "
            "FROM op6_j3_probe p JOIN op6_j3_build b ON p.k = b.k"
        ),
        "j3_left": (
            "SELECT COUNT(*) AS c, SUM(COALESCE(b.bv, -1)) AS s "
            "FROM op6_j3_probe p LEFT JOIN op6_j3_build b ON p.k = b.k"
        ),
        "j3_semi": (
            "SELECT COUNT(*) AS c, SUM(p.pv) AS s FROM op6_j3_probe p "
            "WHERE EXISTS (SELECT 1 FROM op6_j3_build b WHERE b.k = p.k)"
        ),
        "j3_anti": (
            "SELECT COUNT(*) AS c, SUM(p.pv) AS s FROM op6_j3_probe p "
            "WHERE NOT EXISTS (SELECT 1 FROM op6_j3_build b WHERE b.k = p.k)"
        ),
    }
    refs = _compute_cpu_refs(db_path, queries, threads=4)

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        tier2_only_joins = {"join.j1_broadcast", "join.j1_smem_broadcast", "join.j4_semi_bloom"}
        for lbl, sql in queries.items():
            p0, p1 = _run_dual_mode_checked(gpu_con, refs[lbl], sql, label=lbl)
            ds1_variants = set(p1.get("_observed_variants", []))
            ds0_variants = set(p0.get("_observed_variants", []))
            assert not (ds1_variants & tier2_only_joins), (
                f"[{lbl}/ds1] Tier-2 join variant leaked into DS=1: {ds1_variants}"
            )
            assert "join.j3_radix_partitioned" in ds1_variants, (
                f"[{lbl}/ds1] expected join.j3_radix_partitioned for >L2/2 build, got {ds1_variants}"
            )
            assert "join.j3_radix_partitioned" in ds0_variants, (
                f"[{lbl}/ds0] expected join.j3_radix_partitioned for >L2/2 build, got {ds0_variants}"
            )
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# 6. Multi-Key VARCHAR ROLLUP A4 vs A5 Hygiene (DS=0 & DS=1)
# ---------------------------------------------------------------------------
def test_rollup_multi_varchar_a4_vs_a5_hygiene(tmp_path: Path) -> None:
    """Verify multi-key VARCHAR ROLLUP stays on A4 when fitting live VRAM headroom in DS=0 & DS=1."""
    dev = _require_gpu()
    db_path = tmp_path / "op6_rollup.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 2})
    init_con.execute(
        """
        CREATE TABLE op6_rollup_src AS
        SELECT
            'cat_' || CAST(i % 10 AS VARCHAR) AS k_cat,
            'cls_' || CAST(i % 40 AS VARCHAR) AS k_cls,
            'brd_' || CAST(i % 200 AS VARCHAR) AS k_brd,
            'prd_' || CAST(i % 2000 AS VARCHAR) AS k_prd,
            (2020 + (i % 3))::INT AS yr,
            (1 + (i % 12))::INT AS mo,
            CAST((i % 50) + 1 AS DOUBLE) AS sales
        FROM range(0, 120000) t(i);
        """
    )
    init_con.close()

    queries = {
        "rollup_multi_varchar": """
            SELECT
                k_cat, k_cls, k_brd, k_prd, yr, mo,
                GROUPING(k_cat, k_cls, k_brd, k_prd, yr, mo) AS gmask,
                SUM(sales) AS sumsales,
                COUNT(*) AS cnt
            FROM op6_rollup_src
            GROUP BY ROLLUP(k_cat, k_cls, k_brd, k_prd, yr, mo)
        """
    }
    refs = _compute_cpu_refs(db_path, queries)

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        p0, p1 = _run_dual_mode_checked(
            gpu_con,
            refs["rollup_multi_varchar"],
            queries["rollup_multi_varchar"],
            label="rollup_multi_varchar",
        )
        a5_trigs = [
            t
            for t in p0.get("aqe_triggers", [])
            if "radix_partition" in str(t.get("reason", "")).lower()
        ]
        assert not a5_trigs, (
            f"[rollup_multi_varchar/ds0] ROLLUP fitting VRAM headroom must not over-partition "
            f"into A5: {a5_trigs}"
        )
        assert "agg.a4_global_hash" in set(p0.get("_observed_variants", [])), (
            f"[rollup_multi_varchar/ds0] expected agg.a4_global_hash, got {p0.get('_observed_variants')}"
        )
        assert "agg.a4_global_hash" in set(p1.get("_observed_variants", [])), (
            f"[rollup_multi_varchar/ds1] expected agg.a4_global_hash, got {p1.get('_observed_variants')}"
        )
    finally:
        gpu_con.close()


# ---------------------------------------------------------------------------
# 7. DS=1 SEMI Dedup Eligibility, 3-Key ANTI (No Inline Bloom Leak), & MARK
# ---------------------------------------------------------------------------
def test_ds1_semi_dedup_3key_anti_and_mark_hygiene(tmp_path: Path) -> None:
    """Verify DS=1 SEMI (build>4096, probe<65536), 3-key ANTI (10k x 50k), and MARK parity."""
    dev = _require_gpu()
    db_path = tmp_path / "op6_ds1_semi_anti_mark.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": 2})
    init_con.execute(
        """
        CREATE TABLE op6_sa_build AS
        SELECT
            CASE WHEN i % 1009 = 0 THEN NULL ELSE (i * 2)::INT END AS k1,
            (i % 7)::INT AS k2,
            (i % 11)::INT AS k3,
            'sk_' || CAST(i % 4000 AS VARCHAR) AS sk
        FROM range(0, 20000) t(i);

        CREATE TABLE op6_sa_probe_small AS
        SELECT
            i::INT AS k1,
            (i % 7)::INT AS k2,
            (i % 11)::INT AS k3,
            'sk_' || CAST(i % 5000 AS VARCHAR) AS sk,
            (i % 17)::BIGINT AS pv
        FROM range(0, 12000) t(i);

        CREATE TABLE op6_anti3_build AS
        SELECT
            (i % 5000)::INT AS k1,
            (i % 23)::INT AS k2,
            (i % 29)::INT AS k3
        FROM range(0, 10000) t(i);

        CREATE TABLE op6_anti3_probe AS
        SELECT
            (i % 6000)::INT AS k1,
            (i % 23)::INT AS k2,
            (i % 29)::INT AS k3,
            (i % 19)::BIGINT AS pv
        FROM range(0, 50000) t(i);

        CREATE TABLE op6_mark_build AS
        SELECT
            CASE WHEN i % 997 = 0 THEN NULL ELSE (i * 3)::INT END AS k
        FROM range(0, 10000) t(i);

        CREATE TABLE op6_mark_probe AS
        SELECT
            i::INT AS k,
            (i % 13)::BIGINT AS pv
        FROM range(0, 20000) t(i);
        """
    )
    init_con.close()

    queries = {
        "semi_1key_small_probe": (
            "SELECT COUNT(*) AS c, SUM(p.pv) AS s FROM op6_sa_probe_small p "
            "WHERE EXISTS (SELECT 1 FROM op6_sa_build b WHERE b.k1 = p.k1)"
        ),
        "semi_2key_small_probe": (
            "SELECT COUNT(*) AS c, SUM(p.pv) AS s FROM op6_sa_probe_small p "
            "WHERE EXISTS (SELECT 1 FROM op6_sa_build b WHERE b.k1 = p.k1 AND b.k2 = p.k2)"
        ),
        "semi_1key_varchar_small_probe": (
            "SELECT COUNT(*) AS c, SUM(p.pv) AS s FROM op6_sa_probe_small p "
            "WHERE EXISTS (SELECT 1 FROM op6_sa_build b WHERE b.sk = p.sk)"
        ),
        "semi_3key_small_probe": (
            "SELECT COUNT(*) AS c, SUM(p.pv) AS s FROM op6_sa_probe_small p "
            "WHERE EXISTS ("
            "  SELECT 1 FROM op6_sa_build b "
            "  WHERE b.k1 = p.k1 AND b.k2 = p.k2 AND b.k3 = p.k3"
            ")"
        ),
        "anti_3key_10k_50k": (
            "SELECT COUNT(*) AS c, SUM(p.pv) AS s FROM op6_anti3_probe p "
            "WHERE NOT EXISTS ("
            "  SELECT 1 FROM op6_anti3_build b "
            "  WHERE b.k1 = p.k1 AND b.k2 = p.k2 AND b.k3 = p.k3"
            ")"
        ),
        "mark_nullable_and_nonnull": (
            "SELECT "
            "  SUM(CASE WHEN p.k IN (SELECT b.k FROM op6_mark_build b) THEN 1 ELSE 0 END) AS m_in, "
            "  SUM(CASE WHEN p.k NOT IN (SELECT b.k FROM op6_mark_build b WHERE b.k IS NOT NULL) "
            "      THEN 1 ELSE 0 END) AS m_not_in, "
            "  COUNT(*) AS c "
            "FROM op6_mark_probe p"
        ),
    }
    refs = _compute_cpu_refs(db_path, queries)

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        tier2_only_joins = {"join.j1_broadcast", "join.j1_smem_broadcast", "join.j4_semi_bloom"}
        for lbl, sql in queries.items():
            _, p1 = _run_dual_mode_checked(gpu_con, refs[lbl], sql, label=lbl)
            ds1_variants = set(p1.get("_observed_variants", []))
            assert not (ds1_variants & tier2_only_joins), (
                f"[{lbl}/ds1] Tier-2 join variant leaked into DS=1: {ds1_variants}"
            )
            if lbl in ("anti_3key_10k_50k", "semi_3key_small_probe"):
                assert "join.j2_chained_probe" in ds1_variants, (
                    f"[{lbl}/ds1] expected join.j2_chained_probe for 3-key L2 build, got {ds1_variants}"
                )
                assert "join.j3_radix_partitioned" not in ds1_variants, (
                    f"[{lbl}/ds1] unexpected J3 for 10k-20k L2 build: {ds1_variants}"
                )
            if lbl == "mark_nullable_and_nonnull":
                assert "join.j3_radix_partitioned" not in ds1_variants, (
                    f"[{lbl}/ds1] MARK join must not dispatch J3: {ds1_variants}"
                )
    finally:
        gpu_con.close()
# ---------------------------------------------------------------------------
# 8. Bounded Top-N & Unordered LIMIT over Compressed VARCHAR (P0-GATE Reg Fix)
# ---------------------------------------------------------------------------
def test_bounded_topn_and_limit_over_varchar_dict_lifted_agg(tmp_path: Path) -> None:
    """Verify bounded ORDER BY COUNT(*) DESC LIMIT K over VARCHAR routes to agg.a7_bloom_topk
    (not full-group agg.a5_radix_partitioned via DictLiftedAgg / M1b weighted-domain hijack),
    unordered GROUP BY <int, varchar> LIMIT K executes boundedly without A5, and HAVING+REGEXP_REPLACE
    (Q28 shape) preserves exact DS=0/DS=1 parity with 0 fallbacks and 0 evictions.
    """
    dev = _require_gpu()
    ref_db = tmp_path / "op6_topn_varchar_ref.db"
    shell_db = tmp_path / "op6_topn_varchar.db"
    tzdb_path = tmp_path / "op6_topn_varchar.tzdb"

    init_con = duckdb.connect(str(ref_db), config={"threads": 2})
    try:
        # 327,680 rows (10 RGs x 32,768) > 262,144 so LocalDict A7 Top-K is eligible,
        # with 12 strictly distinct heavy hitters (zero ties at rank 10) + high-card tail.
        init_con.execute(
            """
            CREATE TABLE vhits (
                uid INTEGER NOT NULL,
                url_s VARCHAR NOT NULL,
                phrase_s VARCHAR NOT NULL,
                ref_s VARCHAR NOT NULL
            );
            INSERT INTO vhits
            SELECT
                CAST((i * 17) % 100000 AS INTEGER) AS uid,
                CASE
                    WHEN (i % 100) < 12 THEN 'https://heavy.example.org/p/' || CAST(i % 12 AS VARCHAR)
                    WHEN (i % 100) < 23 THEN 'https://heavy.example.org/p/' || CAST(i % 11 AS VARCHAR)
                    WHEN (i % 100) < 33 THEN 'https://heavy.example.org/p/' || CAST(i % 10 AS VARCHAR)
                    WHEN (i % 100) < 42 THEN 'https://heavy.example.org/p/' || CAST(i % 9 AS VARCHAR)
                    WHEN (i % 100) < 50 THEN 'https://heavy.example.org/p/' || CAST(i % 8 AS VARCHAR)
                    WHEN (i % 100) < 57 THEN 'https://heavy.example.org/p/' || CAST(i % 7 AS VARCHAR)
                    WHEN (i % 100) < 63 THEN 'https://heavy.example.org/p/' || CAST(i % 6 AS VARCHAR)
                    WHEN (i % 100) < 68 THEN 'https://heavy.example.org/p/' || CAST(i % 5 AS VARCHAR)
                    WHEN (i % 100) < 72 THEN 'https://heavy.example.org/p/' || CAST(i % 4 AS VARCHAR)
                    WHEN (i % 100) < 75 THEN 'https://heavy.example.org/p/' || CAST(i % 3 AS VARCHAR)
                    WHEN (i % 100) < 77 THEN 'https://heavy.example.org/p/' || CAST(i % 2 AS VARCHAR)
                    WHEN (i % 100) = 77 THEN 'https://heavy.example.org/p/0'
                    ELSE 'https://tail.example.org/item/' || CAST(i % 75000 AS VARCHAR)
                END AS url_s,
                CASE
                    WHEN (i % 5) != 0 THEN ''
                    WHEN ((i // 5) % 100) < 12 THEN 'top_phrase_' || CAST((i // 5) % 12 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 23 THEN 'top_phrase_' || CAST((i // 5) % 11 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 33 THEN 'top_phrase_' || CAST((i // 5) % 10 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 42 THEN 'top_phrase_' || CAST((i // 5) % 9 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 50 THEN 'top_phrase_' || CAST((i // 5) % 8 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 57 THEN 'top_phrase_' || CAST((i // 5) % 7 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 63 THEN 'top_phrase_' || CAST((i // 5) % 6 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 68 THEN 'top_phrase_' || CAST((i // 5) % 5 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 72 THEN 'top_phrase_' || CAST((i // 5) % 4 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 75 THEN 'top_phrase_' || CAST((i // 5) % 3 AS VARCHAR)
                    WHEN ((i // 5) % 100) < 77 THEN 'top_phrase_' || CAST((i // 5) % 2 AS VARCHAR)
                    WHEN ((i // 5) % 100) = 77 THEN 'top_phrase_0'
                    ELSE 'tail_phrase_' || CAST(i % 25000 AS VARCHAR)
                END AS phrase_s,
                CASE
                    WHEN (i % 4) = 0 THEN ''
                    ELSE 'https://www.host' || CAST(i % 14 AS VARCHAR) || '.example.org/path/' || REPEAT('a', (i % 25) + 1)
                END AS ref_s
            FROM range(0, 327680) t(i);
            CHECKPOINT;
            """
        )
    finally:
        init_con.close()

    sh = duckdb.connect(str(shell_db), config={"threads": 2})
    try:
        sh.execute(
            """
            CREATE TABLE vhits (
                uid INTEGER NOT NULL,
                url_s VARCHAR NOT NULL,
                phrase_s VARCHAR NOT NULL,
                ref_s VARCHAR NOT NULL
            );
            CHECKPOINT;
            """
        )
    finally:
        sh.close()

    writer = tenzza.connect(str(ref_db), mode="auto", device=dev)
    try:
        writer.execute(
            f"COPY (SELECT * FROM vhits) TO '{tzdb_path}' "
            "(FORMAT TENZZA, CODEC 'zstd', RG_SIZE 32768)"
        )
    finally:
        writer.close()

    ordered_queries = {
        "q33_url_top10": (
            "SELECT url_s, COUNT(*) AS c FROM vhits "
            "GROUP BY url_s ORDER BY c DESC LIMIT 10"
        ),
        "q34_const_url_top10": (
            "SELECT 1 AS k0, url_s, COUNT(*) AS c FROM vhits "
            "GROUP BY 1, url_s ORDER BY c DESC LIMIT 10"
        ),
        "q12_phrase_nonempty_top10": (
            "SELECT phrase_s, COUNT(*) AS c FROM vhits "
            "WHERE phrase_s <> '' GROUP BY phrase_s ORDER BY c DESC LIMIT 10"
        ),
        "q28_having_regexp_avg_strlen": (
            "SELECT REGEXP_REPLACE(ref_s, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS k, "
            "AVG(STRLEN(ref_s)) AS l, COUNT(*) AS c, MIN(ref_s) AS m "
            "FROM vhits WHERE ref_s <> '' "
            "GROUP BY k HAVING COUNT(*) > 5000 ORDER BY l DESC, k ASC LIMIT 10"
        ),
    }
    unordered_sql = (
        "SELECT uid, phrase_s, COUNT(*) AS c FROM vhits "
        "GROUP BY uid, phrase_s LIMIT 10"
    )
    unordered_oracle_sql = (
        "SELECT uid, phrase_s, COUNT(*) AS c FROM vhits GROUP BY uid, phrase_s"
    )

    refs = _compute_cpu_refs(ref_db, ordered_queries)
    cpu_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": 2})
    try:
        unordered_oracle = {
            (r[0], r[1]): r[2] for r in cpu_con.execute(unordered_oracle_sql).fetchall()
        }
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(
        str(shell_db), mode="gpu", device=dev, require_native=True, read_only=True
    )
    try:
        for lbl, sql in ordered_queries.items():
            p0, _ = _run_dual_mode_checked(gpu_con, refs[lbl], sql, label=lbl)
            ds0_variants = set(p0.get("_observed_variants", []))
            if lbl in ("q33_url_top10", "q34_const_url_top10", "q12_phrase_nonempty_top10"):
                assert "agg.a7_bloom_topk" in ds0_variants, (
                    f"[{lbl}/ds0] expected agg.a7_bloom_topk on bounded VARCHAR Top-N, got {ds0_variants}"
                )
                assert "agg.a5_radix_partitioned" not in ds0_variants, (
                    f"[{lbl}/ds0] must not regress to full-group agg.a5_radix_partitioned: {ds0_variants}"
                )

        # Unordered GROUP BY <int, varchar> LIMIT 10: verify exact group-count validity
        # under DS=0 and DS=1, zero fallbacks/evictions, and no full-table A5 under DS=0.
        for mode_name, disable_spec in (("ds0", False), ("ds1", True)):
            gpu_con.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            gpu_con.execute("SET tenzza_profile = true")
            before = read_status(gpu_con)
            st_before = read_storage_stats(gpu_con)
            got = gpu_con.execute(unordered_sql).fetchall()
            after = read_status(gpu_con)
            st_after = read_storage_stats(gpu_con)
            assert int(after["cpu_fallback_executions"]) - int(before["cpu_fallback_executions"]) == 0
            assert int(st_after.get("eviction_count", 0)) - int(st_before.get("eviction_count", 0)) == 0
            assert int(after["native_query_executions"]) - int(before["native_query_executions"]) > 0
            assert len(got) == 10, f"[q17_unordered/{mode_name}] expected 10 rows, got {len(got)}"
            seen_keys: set[tuple[Any, Any]] = set()
            for uid_v, phr_v, cnt_v in got:
                key = (uid_v, phr_v)
                assert key not in seen_keys, f"[q17_unordered/{mode_name}] duplicate key {key}"
                seen_keys.add(key)
                assert key in unordered_oracle, f"[q17_unordered/{mode_name}] unknown key {key}"
                assert cnt_v == unordered_oracle[key], (
                    f"[q17_unordered/{mode_name}] count mismatch for {key}: {cnt_v} != {unordered_oracle[key]}"
                )
            if not disable_spec:
                raw_prof = gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
                prof = json.loads(raw_prof) if raw_prof else {}
                ds0_v = _collect_variants(prof, after)
                assert "agg.a5_radix_partitioned" not in ds0_v, (
                    f"[q17_unordered/ds0] unordered LIMIT must not run full A5: {ds0_v}"
                )

        mem = dict(
            zip(
                [d[0] for d in gpu_con.execute("SELECT * FROM tenzza_memory_stats()").description],
                gpu_con.execute("SELECT * FROM tenzza_memory_stats()").fetchone(),
            )
        )
        assert int(mem.get("query_live_bytes", 0)) == 0, f"Expected query_live_bytes == 0, got {mem}"
    finally:
        gpu_con.close()
