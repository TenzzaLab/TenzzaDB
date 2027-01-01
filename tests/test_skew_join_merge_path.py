# SPDX-License-Identifier: Apache-2.0
"""Phase 3 Slice P3-2 (AC-6.2):
Budget-Bounded Load-Balanced Merge-Path 1:N Join Expansion verification suite.

Covers in BOTH DS=0 (Tier2Spec) and DS=1 (Tier1Base):
  1. Bounded 1:50K skewed join (<= 20M total output pairs):
     - INNER, LEFT, RIGHT, FULL, NULL keys, multi-key, filtered probe,
       residual/non-equi predicate, J2, J3, and J6.
     - Bit-exact DuckDB 1.3.0 CPU parity, 0 fallbacks, 0 evictions,
       query_live_bytes == 0, store_pinned_bytes == 0, 0 DS=1 Tier-2 leaks.
  2. Direct GPU speedup benchmark: >= 5x speedup of Load-Balanced Merge-Path
     over naive 1-thread-per-probe baseline on 1:50K skewed join.
  3. Uniform 1:1 join (1M x 100K, max_chain == 1, no skew triggered):
     - < 10% overhead vs bypassed skew-check baseline + E2E SQL parity.
  4. Oversized 1:100K fanout VRAM-budget guard (TENZZA_VRAM_BUDGET_MB=512):
     - C ABI returns TENZZA_JOIN_ERR_BUFFER_TOO_SMALL under explicit 512 MiB budget.
     - E2E SQL (DS=0 and DS=1) completes cleanly with 0 OOM crash, 0 evictions,
       query_live_bytes == 0, store_pinned_bytes == 0, [OWNER:AQE_RUNTIME] guard
       attribution, and subsequent SELECT 1 succeeds.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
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

import tenzza  # noqa: E402
from tenzza._probe import detect_gpu_device  # noqa: E402
from tests.c_abi.join_c_api_helpers import (  # noqa: E402
    AllocPool,
    TENZZA_DTYPE_I32,
    TENZZA_DTYPE_I64,
    TENZZA_JOIN_CMP_EQ,
    TENZZA_JOIN_ERR_BUFFER_TOO_SMALL,
    TENZZA_JOIN_FULL,
    TENZZA_JOIN_INNER,
    TENZZA_JOIN_LEFT,
    TENZZA_JOIN_OK,
    TENZZA_JOIN_RIGHT,
    TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
    TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    TenzzaJoinKeySpec,
    TenzzaJoinPlanDesc,
    TenzzaJoinResultDesc,
    TenzzaTableDesc,
    make_fixed_col,
    make_gpu_runtime,
    make_table,
)

TENZZA_JOIN_VARIANT_J6_SKEW_COOP = 6

_TIER2_FORBIDDEN_TOKENS = (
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
)


def _require_gpu() -> tuple[str, int]:
    info = detect_gpu_device()
    if not info:
        pytest.skip("No GPU device detected")
    dev_str = str(info)
    dev_id = int(dev_str.split(":")[-1]) if ":" in dev_str and dev_str.split(":")[-1].isdigit() else 0
    return dev_str, dev_id


def _memory_stats(con) -> dict[str, int]:
    row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in con.description]
    return {cols[i]: int(row[i]) for i in range(len(cols))}


def _assert_clean_gpu_query(
    con, evictions_before: int, disable_spec: bool, *, expect_zero_fallback: bool = True
) -> dict[str, Any]:
    st = tenzza.status(con)
    if expect_zero_fallback:
        assert int(st["cpu_fallback_executions"]) == 0, f"Unexpected CPU fallback: {st}"
    storage = tenzza.storage_stats(con)
    assert int(storage["eviction_count"]) == evictions_before, (
        f"Unexpected eviction: before={evictions_before}, after={storage}"
    )
    mem = _memory_stats(con)
    assert mem["query_live_bytes"] == 0, f"VRAM leak: query_live_bytes={mem['query_live_bytes']}"
    assert mem["store_pinned_bytes"] == 0, (
        f"Pinned store leak: store_pinned_bytes={mem['store_pinned_bytes']}"
    )
    raw_prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    prof = json.loads(raw_prof) if raw_prof else {}
    if disable_spec and raw_prof:
        for tok in _TIER2_FORBIDDEN_TOKENS:
            assert tok not in raw_prof, f"Tier-2 token {tok!r} leaked under DS=1: {raw_prof}"
    return prof


def _run_sql_parity(
    gpu_con, cpu_con, sql: str, evict_before: int, disable_spec: bool
) -> dict[str, Any]:
    cpu_rows = cpu_con.execute(sql).fetchall()
    gpu_rows = gpu_con.execute(sql).fetchall()
    assert gpu_rows == cpu_rows, f"Parity mismatch for SQL:\n{sql}\nGPU={gpu_rows}\nCPU={cpu_rows}"
    return _assert_clean_gpu_query(gpu_con, evict_before, disable_spec)


def _setup_skew_50k_db(con) -> None:
    # Build table: 50,000 duplicate rows on key 0 + 4,000 uniform keys (1..4000) + 200 NULL keys
    con.execute(
        """
        CREATE TABLE b_skew AS
        SELECT
            CASE
                WHEN i < 50000 THEN 0::BIGINT
                WHEN i < 54000 THEN (i - 49999)::BIGINT
                ELSE NULL::BIGINT
            END AS k,
            CASE
                WHEN i < 50000 THEN 7::INT
                WHEN i < 54000 THEN ((i - 49999) % 13)::INT
                ELSE NULL::INT
            END AS k2,
            (i % 97)::BIGINT AS bval,
            i::INT AS bid
        FROM range(54200) t(i)
        """
    )
    # Probe table: 200 rows hitting heavy key 0 (= 10,000,000 pairs <= 20M) +
    # 2,000 uniform matching keys + 500 non-matching keys + 100 NULL keys
    con.execute(
        """
        CREATE TABLE p_skew AS
        SELECT
            CASE
                WHEN i < 200 THEN 0::BIGINT
                WHEN i < 2200 THEN ((i - 199) * 2)::BIGINT
                WHEN i < 2700 THEN (10000 + i)::BIGINT
                ELSE NULL::BIGINT
            END AS k,
            CASE
                WHEN i < 200 THEN 7::INT
                WHEN i < 2200 THEN (((i - 199) * 2) % 13)::INT
                WHEN i < 2700 THEN 3::INT
                ELSE NULL::INT
            END AS k2,
            (i % 53)::BIGINT AS pval,
            (i % 2)::INT AS flag,
            i::INT AS pid
        FROM range(2800) t(i)
        """
    )


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_skew_join_1_to_50k_parity_matrix(disable_spec: bool) -> None:
    """Verify bit-exact DuckDB parity for bounded 1:50K skewed joins (<= 20M pairs) across
    INNER, LEFT, RIGHT, FULL, NULL keys, multi-key, filtered probe, residual, J2, J3, J6."""
    dev_str, _dev_id = _require_gpu()
    cpu_con = duckdb.connect(":memory:", config={"threads": "4"})
    gpu_con = tenzza.connect(":memory:", mode="gpu", device=dev_str)
    try:
        gpu_con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        gpu_con.execute("SET tenzza_profile = true")
        _setup_skew_50k_db(cpu_con)
        _setup_skew_50k_db(gpu_con)
        ev0 = int(tenzza.storage_stats(gpu_con)["eviction_count"])

        queries = [
            # 1. INNER single-key 1:50K (10,002,000 output pairs)
            (
                None,
                "SELECT COUNT(*), SUM(p.pval + b.bval), MIN(p.pid), MAX(b.bid) "
                "FROM p_skew p INNER JOIN b_skew b ON p.k = b.k",
            ),
            # 2. LEFT OUTER with NULL keys + unmatched probe rows
            (
                None,
                "SELECT COUNT(*), COUNT(b.bid), SUM(COALESCE(b.bval, -1)) "
                "FROM p_skew p LEFT JOIN b_skew b ON p.k = b.k",
            ),
            # 3. RIGHT OUTER with unmatched build rows + NULL build keys
            (
                None,
                "SELECT COUNT(*), COUNT(p.pid), SUM(COALESCE(p.pval, -1)) "
                "FROM p_skew p RIGHT JOIN b_skew b ON p.k = b.k",
            ),
            # 4. FULL OUTER (unmatched on both sides + 1:50K skew)
            (
                None,
                "SELECT COUNT(*), COUNT(p.pid), COUNT(b.bid), "
                "SUM(COALESCE(p.pval, 0) + COALESCE(b.bval, 0)) "
                "FROM p_skew p FULL OUTER JOIN b_skew b ON p.k = b.k",
            ),
            # 5. Multi-key (k, k2) 1:50K skew
            (
                None,
                "SELECT COUNT(*), SUM(p.pval * 3 + b.bval) "
                "FROM p_skew p INNER JOIN b_skew b ON p.k = b.k AND p.k2 = b.k2",
            ),
            # 6. Filtered probe (probe_fmask) + LEFT join under 1:50K skew
            (
                None,
                "SELECT COUNT(*), COUNT(b.bid), SUM(COALESCE(b.bval, 0)) "
                "FROM (SELECT * FROM p_skew WHERE flag = 1) p "
                "LEFT JOIN b_skew b ON p.k = b.k",
            ),
            # 7. Forced J2 chained probe (Merge-Path triggered by live max_chain=50,000)
            (
                "join.j2_chained_probe",
                "SELECT COUNT(*), SUM(p.pval + b.bval) "
                "FROM p_skew p LEFT JOIN b_skew b ON p.k = b.k",
            ),
            # 8. Forced J3 radix partitioned (per-partition Merge-Path triggered by live skew)
            (
                "join.j3_radix_partitioned",
                "SELECT COUNT(*), SUM(p.pval + b.bval) "
                "FROM p_skew p FULL OUTER JOIN b_skew b ON p.k = b.k",
            ),
            # 9. Forced J6 skew coop (Merge-Path over J6 CSR)
            (
                "join.j6_skew_coop",
                "SELECT COUNT(*), SUM(p.pval + b.bval) "
                "FROM p_skew p INNER JOIN b_skew b ON p.k = b.k",
            ),
            # 10. Non-equi residual predicate over 1:50K skew (Candidate Merge-Path)
            (
                None,
                "SELECT COUNT(*), SUM(p.pval + b.bval) "
                "FROM (SELECT * FROM p_skew WHERE pid < 30 OR pid >= 200) p "
                "LEFT JOIN b_skew b ON p.k = b.k AND p.pval < b.bval",
            ),
        ]

        prev_fv = os.environ.get("TENZZA_FORCE_VARIANT")
        try:
            for forced_var, sql in queries:
                if forced_var is not None:
                    os.environ["TENZZA_FORCE_VARIANT"] = forced_var
                else:
                    os.environ.pop("TENZZA_FORCE_VARIANT", None)
                _run_sql_parity(gpu_con, cpu_con, sql, ev0, disable_spec)
        finally:
            if prev_fv is None:
                os.environ.pop("TENZZA_FORCE_VARIANT", None)
            else:
                os.environ["TENZZA_FORCE_VARIANT"] = prev_fv
    finally:
        gpu_con.close()
        cpu_con.close()


def _bind_join_spec_eval(gpu) -> None:
    gpu.engine.tenzza_join_spec_eval.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaJoinPlanDesc),
        ctypes.POINTER(TenzzaJoinResultDesc),
        ctypes.c_int32,
    ]
    gpu.engine.tenzza_join_spec_eval.restype = ctypes.c_int32


def test_skew_join_1_to_50k_merge_path_speedup_and_c_abi_parity() -> None:
    """Direct GPU benchmark + C ABI parity for J2, J3, J6 on bounded 1:50K skew (<= 20M pairs):
    verifies >= 5x speedup over naive 1-thread-per-probe baseline and exact pair parity."""
    _dev_str, dev = _require_gpu()
    gpu = make_gpu_runtime()
    _bind_join_spec_eval(gpu)

    n_heavy_build = 50_000
    n_unif_build = 5_000
    n_build = n_heavy_build + n_unif_build
    n_heavy_probe = 300  # 300 * 50,000 = 15,000,000 pairs (<= 20M)
    n_unif_probe = 5_000
    n_probe = n_heavy_probe + n_unif_probe

    b_keys = np.empty(n_build, dtype=np.int64)
    b_keys[:n_heavy_build] = 0
    b_keys[n_heavy_build:] = np.arange(1, n_unif_build + 1, dtype=np.int64)

    p_keys = np.empty(n_probe, dtype=np.int64)
    p_keys[:n_heavy_probe] = 0
    p_keys[n_heavy_probe:] = np.arange(1, n_unif_probe + 1, dtype=np.int64)

    expected_pairs = n_heavy_probe * n_heavy_build + n_unif_probe
    expected_p_sum = (
        int(n_heavy_probe * (n_heavy_probe - 1) // 2) * n_heavy_build
        + int(np.sum(np.arange(n_heavy_probe, n_probe, dtype=np.int64)))
    )
    expected_b_sum = (
        int(n_heavy_build * (n_heavy_build - 1) // 2) * n_heavy_probe
        + int(np.sum(np.arange(n_heavy_build, n_build, dtype=np.int64)))
    )

    with AllocPool(gpu) as pool:
        b_col = make_fixed_col(pool, b_keys, TENZZA_DTYPE_I64)
        p_col = make_fixed_col(pool, p_keys, TENZZA_DTYPE_I64)
        b_tbl, _b_keep = make_table([b_col], n_build)
        p_tbl, _p_keep = make_table([p_col], n_probe)
        ks = (TenzzaJoinKeySpec * 1)()
        ks[0].build_col_idx = 0
        ks[0].probe_col_idx = 0
        ks[0].cmp_op = TENZZA_JOIN_CMP_EQ

        d_out_p = pool.alloc(expected_pairs * 4)
        d_out_b = pool.alloc(expected_pairs * 4)

        def run_core(variant_hint: int, skew_th: int, join_kind: int = TENZZA_JOIN_INNER) -> tuple[float, TenzzaJoinResultDesc]:
            plan = TenzzaJoinPlanDesc()
            plan.join_kind = join_kind
            plan.variant_hint = variant_hint
            plan.num_keys = 1
            plan.skew_chain_threshold = skew_th
            plan.keys = ks
            res = TenzzaJoinResultDesc()
            res.capacity_pairs = expected_pairs
            res.d_probe_row_ids_out = d_out_p
            res.d_build_row_ids_out = d_out_b
            t0 = time.perf_counter()
            rc = gpu.engine.tenzza_join_core_eval(
                ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), dev
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert rc == TENZZA_JOIN_OK, f"core_eval failed rc={rc}"
            return dt_ms, res

        # Warmup + exact parity check on J2 Merge-Path (skew_th=64)
        _, res_mp = run_core(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE, 64)
        assert res_mp.out_match_count == expected_pairs
        assert res_mp.max_chain_len_observed == n_heavy_build
        got_p = gpu.download(d_out_p, expected_pairs, np.int32)
        got_b = gpu.download(d_out_b, expected_pairs, np.int32)
        assert int(np.sum(got_p, dtype=np.int64)) == expected_p_sum
        assert int(np.sum(got_b, dtype=np.int64)) == expected_b_sum

        # Benchmark Merge-Path (skew_th=64) vs naive 1-thread-per-probe baseline (skew_th=1_000_000)
        under_san = bool(os.environ.get("CUDA_INJECTION64_PATH"))
        mp_iters = 1 if under_san else 3
        base_iters = 1 if under_san else 2
        mp_times = [run_core(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE, 64)[0] for _ in range(mp_iters)]
        base_times = [
            run_core(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE, 1_000_000)[0] for _ in range(base_iters)
        ]
        mp_med = statistics.median(mp_times)
        base_med = statistics.median(base_times)
        speedup = base_med / max(mp_med, 1e-6)
        print(
            f"\n[P3-2 1:50K J2 benchmark] pairs={expected_pairs:,} "
            f"merge_path={mp_med:.2f}ms baseline={base_med:.2f}ms speedup={speedup:.2f}x"
        )
        if not under_san:
            assert speedup >= 5.0, (
                f"Expected >= 5x speedup on 1:50K skew join, got {speedup:.2f}x "
                f"(merge_path={mp_med:.2f}ms vs baseline={base_med:.2f}ms)"
            )

        # Verify J3 Merge-Path parity on same 1:50K workload
        _, res_j3 = run_core(TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED, 64)
        assert res_j3.out_match_count == expected_pairs
        assert res_j3.max_chain_len_observed == n_heavy_build
        got_p3 = gpu.download(d_out_p, expected_pairs, np.int32)
        got_b3 = gpu.download(d_out_b, expected_pairs, np.int32)
        assert int(np.sum(got_p3, dtype=np.int64)) == expected_p_sum
        assert int(np.sum(got_b3, dtype=np.int64)) == expected_b_sum

        # Verify J6 Merge-Path parity on same 1:50K workload
        plan6 = TenzzaJoinPlanDesc()
        plan6.join_kind = TENZZA_JOIN_INNER
        plan6.variant_hint = TENZZA_JOIN_VARIANT_J6_SKEW_COOP
        plan6.num_keys = 1
        plan6.skew_chain_threshold = 64
        plan6.keys = ks
        res6 = TenzzaJoinResultDesc()
        res6.capacity_pairs = expected_pairs
        res6.d_probe_row_ids_out = d_out_p
        res6.d_build_row_ids_out = d_out_b
        rc6 = gpu.engine.tenzza_join_spec_eval(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan6), ctypes.byref(res6), dev
        )
        assert rc6 == TENZZA_JOIN_OK
        assert res6.out_match_count == expected_pairs
        assert res6.max_chain_len_observed == n_heavy_build
        got_p6 = gpu.download(d_out_p, expected_pairs, np.int32)
        got_b6 = gpu.download(d_out_b, expected_pairs, np.int32)
        assert int(np.sum(got_p6, dtype=np.int64)) == expected_p_sum
        assert int(np.sum(got_b6, dtype=np.int64)) == expected_b_sum


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_uniform_1_to_1_join_overhead_and_parity(disable_spec: bool) -> None:
    """Verify < 10% overhead on uniform 1:1 join (1M x 100K, max_chain=1, no skew triggered)
    plus E2E SQL parity under DS=0 and DS=1."""
    dev_str, dev = _require_gpu()

    # 1. Direct C ABI overhead check on 1M x 100K uniform 1:1 join (only run once on DS0)
    if not disable_spec:
        gpu = make_gpu_runtime()
        n_build = 100_000
        n_probe = 1_000_000
        b_keys = np.arange(n_build, dtype=np.int32)
        p_keys = np.arange(n_probe, dtype=np.int32) % n_build
        with AllocPool(gpu) as pool:
            b_col = make_fixed_col(pool, b_keys, TENZZA_DTYPE_I32)
            p_col = make_fixed_col(pool, p_keys, TENZZA_DTYPE_I32)
            b_tbl, _bk = make_table([b_col], n_build)
            p_tbl, _pk = make_table([p_col], n_probe)
            ks = (TenzzaJoinKeySpec * 1)()
            ks[0].build_col_idx = 0
            ks[0].probe_col_idx = 0
            ks[0].cmp_op = TENZZA_JOIN_CMP_EQ
            d_out_p = pool.alloc(n_probe * 4)
            d_out_b = pool.alloc(n_probe * 4)

            def run_once(skew_th: int) -> float:
                plan = TenzzaJoinPlanDesc()
                plan.join_kind = TENZZA_JOIN_INNER
                plan.variant_hint = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                plan.num_keys = 1
                plan.skew_chain_threshold = skew_th
                plan.keys = ks
                res = TenzzaJoinResultDesc()
                res.capacity_pairs = n_probe
                res.d_probe_row_ids_out = d_out_p
                res.d_build_row_ids_out = d_out_b
                t0 = time.perf_counter()
                rc = gpu.engine.tenzza_join_core_eval(
                    ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), dev
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert rc == TENZZA_JOIN_OK
                assert res.out_match_count == n_probe
                assert res.max_chain_len_observed == 1
                return dt_ms

            # Warmup both paths
            run_once(64)
            run_once(1_000_000)
            # Interleaved measurement to cancel clock drift
            t_check: list[float] = []
            t_nocheck: list[float] = []
            under_san = bool(os.environ.get("CUDA_INJECTION64_PATH"))
            ovh_iters = 2 if under_san else 7
            for _ in range(ovh_iters):
                t_nocheck.append(run_once(1_000_000))
                t_check.append(run_once(64))
            med_check = statistics.median(t_check)
            med_nocheck = statistics.median(t_nocheck)
            overhead_pct = ((med_check - med_nocheck) / max(med_nocheck, 1e-6)) * 100.0
            print(
                f"\n[P3-2 Uniform 1M x 100K] with_skew_check={med_check:.3f}ms "
                f"no_check={med_nocheck:.3f}ms overhead={overhead_pct:+.2f}%"
            )
            if not under_san:
                assert overhead_pct < 10.0, (
                    f"Uniform 1:1 join overhead too high: {overhead_pct:.2f}% "
                    f"(check={med_check:.3f}ms vs no_check={med_nocheck:.3f}ms)"
                )

    # 2. E2E SQL parity & zero-leak check under DS=0 and DS=1
    cpu_con = duckdb.connect(":memory:", config={"threads": "4"})
    gpu_con = tenzza.connect(":memory:", mode="gpu", device=dev_str)
    try:
        gpu_con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        gpu_con.execute("SET tenzza_profile = true")
        for con in (cpu_con, gpu_con):
            con.execute(
                "CREATE TABLE u_build AS SELECT i::INT AS k, (i * 3)::BIGINT AS bv "
                "FROM range(100000) t(i)"
            )
            con.execute(
                "CREATE TABLE u_probe AS SELECT (i % 100000)::INT AS k, (i % 17)::BIGINT AS pv "
                "FROM range(1000000) t(i)"
            )
        ev0 = int(tenzza.storage_stats(gpu_con)["eviction_count"])
        _run_sql_parity(
            gpu_con,
            cpu_con,
            "SELECT COUNT(*), SUM(p.pv + b.bv) FROM u_probe p INNER JOIN u_build b ON p.k = b.k",
            ev0,
            disable_spec,
        )
    finally:
        gpu_con.close()
        cpu_con.close()


_BUDGET_GUARD_SUBPROC = r"""
import ctypes, json, os, sys
from pathlib import Path
import duckdb
import numpy as np

root = Path(os.environ["TENZZA_PROJECT_ROOT"])
for p in (str(root), str(root / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza
from tests.c_abi.join_c_api_helpers import (
    AllocPool,
    TENZZA_DTYPE_I64,
    TENZZA_JOIN_CMP_EQ,
    TENZZA_JOIN_ERR_BUFFER_TOO_SMALL,
    TENZZA_JOIN_INNER,
    TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
    TenzzaJoinKeySpec,
    TenzzaJoinPlanDesc,
    TenzzaJoinResultDesc,
    TenzzaTableDesc,
    make_fixed_col,
    make_gpu_runtime,
    make_table,
)

disable_spec = os.environ.get("TENZZA_DISABLE_SPECIALIZATIONS", "0") == "1"
dev_str = os.environ.get("TEST_GPU_DEV_STR", "cuda:0")
dev = int(os.environ.get("TEST_GPU_DEV", "0"))

# Part A: Direct C ABI oversized 1:100K fanout (100M pairs = 800 MiB > 512 MiB budget)
gpu = make_gpu_runtime()
gpu.engine.tenzza_join_spec_eval.argtypes = [
    ctypes.POINTER(TenzzaTableDesc),
    ctypes.POINTER(TenzzaTableDesc),
    ctypes.POINTER(TenzzaJoinPlanDesc),
    ctypes.POINTER(TenzzaJoinResultDesc),
    ctypes.c_int32,
]
gpu.engine.tenzza_join_spec_eval.restype = ctypes.c_int32

n_b = 100_000
n_p = 1_000
b_keys = np.zeros(n_b, dtype=np.int64)
p_keys = np.zeros(n_p, dtype=np.int64)
budget_bytes = 512 * 1024 * 1024

with AllocPool(gpu) as pool:
    b_col = make_fixed_col(pool, b_keys, TENZZA_DTYPE_I64)
    p_col = make_fixed_col(pool, p_keys, TENZZA_DTYPE_I64)
    b_tbl, _bk = make_table([b_col], n_b)
    p_tbl, _pk = make_table([p_col], n_p)
    ks = (TenzzaJoinKeySpec * 1)()
    ks[0].build_col_idx = 0
    ks[0].probe_col_idx = 0
    ks[0].cmp_op = TENZZA_JOIN_CMP_EQ
    small_cap = 1024
    d_op = pool.alloc(small_cap * 4)
    d_ob = pool.alloc(small_cap * 4)

    plan_j2 = TenzzaJoinPlanDesc()
    plan_j2.join_kind = TENZZA_JOIN_INNER
    plan_j2.variant_hint = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
    plan_j2.num_keys = 1
    plan_j2.skew_chain_threshold = 64
    plan_j2.vram_budget_bytes = budget_bytes
    plan_j2.keys = ks
    res_j2 = TenzzaJoinResultDesc()
    res_j2.capacity_pairs = small_cap
    res_j2.d_probe_row_ids_out = d_op
    res_j2.d_build_row_ids_out = d_ob
    rc_j2 = gpu.engine.tenzza_join_core_eval(
        ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan_j2), ctypes.byref(res_j2), dev
    )

    plan_j6 = TenzzaJoinPlanDesc()
    plan_j6.join_kind = TENZZA_JOIN_INNER
    plan_j6.variant_hint = 6
    plan_j6.num_keys = 1
    plan_j6.skew_chain_threshold = 64
    plan_j6.vram_budget_bytes = budget_bytes
    plan_j6.keys = ks
    res_j6 = TenzzaJoinResultDesc()
    res_j6.capacity_pairs = small_cap
    res_j6.d_probe_row_ids_out = d_op
    res_j6.d_build_row_ids_out = d_ob
    rc_j6 = gpu.engine.tenzza_join_spec_eval(
        ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan_j6), ctypes.byref(res_j6), dev
    )

# Part B: E2E SQL under TENZZA_VRAM_BUDGET_MB=512 (realistic 1:100K skew: 100K on hot key 0 + 2K uniform
# keys vs 1K on key 0 + 4K uniform keys -> 100,002,000 pairs = ~800 MiB > 512 MiB live VRAM budget).
con = tenzza.connect(":memory:", mode="auto", device=dev_str)
try:
    con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
    con.execute(
        "CREATE TABLE big_b AS "
        "SELECT 0::BIGINT AS k, (i % 7)::BIGINT AS bv FROM range(100000) t(i) "
        "UNION ALL SELECT (i + 1)::BIGINT AS k, (i % 7)::BIGINT AS bv FROM range(2000) t(i)"
    )
    con.execute(
        "CREATE TABLE big_p AS "
        "SELECT 0::BIGINT AS k, (i % 5)::BIGINT AS pv FROM range(1000) t(i) "
        "UNION ALL SELECT (i + 1)::BIGINT AS k, (i % 5)::BIGINT AS pv FROM range(4000) t(i)"
    )
    ev_before = int(tenzza.storage_stats(con)["eviction_count"])
    cnt = con.execute("SELECT COUNT(*) FROM big_p p JOIN big_b b ON p.k = b.k").fetchone()[0]
    st_after = tenzza.status(con)
    ev_after = int(tenzza.storage_stats(con)["eviction_count"])
    raw_prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    mem_row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    mem_cols = [d[0] for d in con.description]
    mstats = {mem_cols[i]: int(mem_row[i]) for i in range(len(mem_cols))}
    # Verify subsequent SELECT 1 succeeds cleanly
    sel1 = con.execute("SELECT 1").fetchone()[0]
    mem_row2 = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    mstats2 = {mem_cols[i]: int(mem_row2[i]) for i in range(len(mem_cols))}
finally:
    con.close()

# Part C: Strict mode="gpu" must fail closed cleanly with OutOfMemoryException and 0 leaks
gpu_oom_msg = ""
con_g = tenzza.connect(":memory:", mode="gpu", device=dev_str)
try:
    con_g.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
    con_g.execute(
        "CREATE TABLE big_b AS "
        "SELECT 0::BIGINT AS k, (i % 7)::BIGINT AS bv FROM range(100000) t(i) "
        "UNION ALL SELECT (i + 1)::BIGINT AS k, (i % 7)::BIGINT AS bv FROM range(2000) t(i)"
    )
    con_g.execute(
        "CREATE TABLE big_p AS "
        "SELECT 0::BIGINT AS k, (i % 5)::BIGINT AS pv FROM range(1000) t(i) "
        "UNION ALL SELECT (i + 1)::BIGINT AS k, (i % 5)::BIGINT AS pv FROM range(4000) t(i)"
    )
    try:
        con_g.execute("SELECT COUNT(*) FROM big_p p JOIN big_b b ON p.k = b.k").fetchall()
    except Exception as exc:
        gpu_oom_msg = str(exc)
    sel1_gpu = con_g.execute("SELECT 1").fetchone()[0]
    mrow_g = con_g.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    mcols_g = [d[0] for d in con_g.description]
    mstats_g = {mcols_g[i]: int(mrow_g[i]) for i in range(len(mcols_g))}
finally:
    con_g.close()

print(json.dumps({
    "rc_j2": int(rc_j2),
    "j2_max_chain": int(res_j2.max_chain_len_observed),
    "j2_out_cnt": int(res_j2.out_match_count),
    "rc_j6": int(rc_j6),
    "j6_max_chain": int(res_j6.max_chain_len_observed),
    "j6_out_cnt": int(res_j6.out_match_count),
    "sql_cnt": int(cnt),
    "sel1": int(sel1),
    "sel1_gpu": int(sel1_gpu),
    "gpu_oom_msg": gpu_oom_msg,
    "ev_before": ev_before,
    "ev_after": ev_after,
    "mstats": mstats,
    "mstats2": mstats2,
    "mstats_gpu": mstats_g,
    "status": {k: str(v) for k, v in st_after.items()},
    "raw_prof": str(raw_prof or ""),
}))
"""


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_oversized_1_to_100k_vram_budget_guard_512mb(disable_spec: bool) -> None:
    """Verify 1:100K oversized fanout (100M pairs = 800 MiB > 512 MiB budget) fails closed
    cleanly without OOM crash, with 0 evictions, query_live_bytes == 0, store_pinned_bytes == 0,
    and subsequent SELECT 1 succeeds."""
    dev_str, dev = _require_gpu()
    env = os.environ.copy()
    env["TENZZA_VRAM_BUDGET_MB"] = "512"
    env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1" if disable_spec else "0"
    env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["TEST_GPU_DEV_STR"] = dev_str
    env["TEST_GPU_DEV"] = str(dev)
    proc = subprocess.run(
        [sys.executable, "-c", _BUDGET_GUARD_SUBPROC],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    # C ABI VRAM budget guard must fail closed with TENZZA_JOIN_ERR_BUFFER_TOO_SMALL
    assert payload["rc_j2"] == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL, payload
    assert payload["j2_max_chain"] == 100_000, payload
    assert payload["j2_out_cnt"] == 0, payload
    assert payload["rc_j6"] == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL, payload
    assert payload["j6_max_chain"] == 100_000, payload
    assert payload["j6_out_cnt"] == 0, payload

    # E2E SQL exact parity, 0 evictions, 0 leaks, subsequent SELECT 1 succeeds
    assert payload["sql_cnt"] == 100_002_000, payload
    assert payload["sel1"] == 1, payload
    assert payload["sel1_gpu"] == 1, payload
    assert "GPU VRAM budget exceeded" in payload["gpu_oom_msg"], payload
    assert payload["ev_after"] == payload["ev_before"], payload
    assert payload["mstats"]["query_live_bytes"] == 0, payload["mstats"]
    assert payload["mstats"]["store_pinned_bytes"] == 0, payload["mstats"]
    assert payload["mstats2"]["query_live_bytes"] == 0, payload["mstats2"]
    assert payload["mstats2"]["store_pinned_bytes"] == 0, payload["mstats2"]
    assert payload["mstats_gpu"]["query_live_bytes"] == 0, payload["mstats_gpu"]
    assert payload["mstats_gpu"]["store_pinned_bytes"] == 0, payload["mstats_gpu"]
    assert payload["mstats"]["effective_budget_bytes"] <= 512 * 1024 * 1024, payload["mstats"]
    if not disable_spec:
        # DS=0 join+agg path goes through ops_join_exec -> [OWNER:AQE_RUNTIME]
        combined_reason = (
            json.dumps(payload["status"]) + " " + payload["raw_prof"] + " " + payload["gpu_oom_msg"]
        )
        assert "[OWNER:AQE_RUNTIME]" in combined_reason, payload
    if disable_spec and payload["raw_prof"]:
        for tok in _TIER2_FORBIDDEN_TOKENS:
            assert tok not in payload["raw_prof"], f"Tier-2 leak under DS=1: {tok}"
