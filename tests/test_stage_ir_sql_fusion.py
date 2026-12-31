# SPDX-License-Identifier: Apache-2.0
"""Slice P1-5a End-to-End SQL & C-ABI StageIR Fusion Suite vs DuckDB 1.3.0 (DS=0 & DS=1).

Verifies all P1-5a deliverables & review-hardened invariants:
1. Star/chain join-agg -> StageIR ProbeBrick (`join.partitioned_zeromat`):
   1-dim INNER / LEFT+COALESCE / SEMI / ANTI, 1:N duplicate build keys, NULL join keys,
   3-dim INNER / LEFT / LEFT->INNER chains, 6-dim star, empty build & empty probe
   (grouped + ungrouped), and shared-dict TZDB VARCHAR join keys.
2. `FUSION_SCAN_EXPR_TOPN` -> `BlockTopKSink` (`sort.tiny_alu_topn`) with 1 cached PTX
   reused across distinct `LIMIT`/`OFFSET` values + fail-closed rejection of string preds.
3. High-NDV A5 grouped agg & J3 partitioned join exercising internal `RadixScatterSink`
   in a subprocess with `TENZZA_LOCK_ORDER_STRICT=1` across multi-key, NULLs, negative
   ints, BOOL, and F32/F64 (`-0.0`, `+0.0`, `NaN`).
4. Real `TENZZA_EOP_STRING_PRED_REF` StageIR execution via C ABI (`tenzza_expr_jit_eval`
   3VL `0/1/2` parity + JIT stats increment + negative fail-closed checks for null
   `d_string_preds`, OOB `src0_reg`, `tenzza_expr_eval_bitmask_sip`, and
   `tenzza_sort_tiny_alu_topn`) plus SQL string+numeric filter+agg parity on flat & TZDB.
5. Split 4K cache-hit floor vs 64K cold async-compile floor verified in an isolated process
   across ALL 4 runners (`AGG_GROUPED`, `BlockTopK`, `ExprProject`, and `ProbeAgg`).
6. Full `DS=1` (`tenzza_disable_specializations = true`) exact parity with 0 Tier-2/JIT tokens.
"""

from __future__ import annotations

import ctypes as ct
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from tests.c_abi import test_expr_e3_e4_c_api as vm  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    try:
        from tenzza._probe import detect_gpu_device, find_engine_library

        return detect_gpu_device() if find_engine_library() is not None else None
    except Exception:
        return None


_GPU_DEVICE = _detect_gpu_device()
_DEV_ID = int(_GPU_DEVICE.split(":")[1]) if _GPU_DEVICE and ":" in _GPU_DEVICE else 0
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="P1-5a SQL StageIR fusion suite requires a built native engine and GPU device",
)

_BANNED_DS1_SUBSTRINGS = (
    "expr.e5_jit",
    "sort.tiny_alu_topn",
    "join.partitioned_zeromat",
    "zeromat",
)


class _MemArbStats(ct.Structure):
    _fields_ = [("u", ct.c_uint64 * 17), ("unified_memory", ct.c_uint8), ("_pad", ct.c_uint8 * 7)]


class _ExprJitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]


class _TenzzaTableDesc(ct.Structure):
    _fields_ = [
        ("num_cols", ct.c_uint32),
        ("_pad", ct.c_uint32),
        ("row_count", ct.c_uint64),
        ("cols", ct.POINTER(vm.TenzzaColumnView)),
    ]


class _TenzzaJoinKeySpec(ct.Structure):
    _fields_ = [
        ("build_col_idx", ct.c_uint32),
        ("probe_col_idx", ct.c_uint32),
        ("is_not_distinct_from", ct.c_uint8),
        ("collation_is_non_binary", ct.c_uint8),
        ("cmp_op", ct.c_uint8),
        ("has_expr_key", ct.c_uint8),
        ("build_expr_or_null", ct.c_void_p),
        ("probe_expr_or_null", ct.c_void_p),
    ]


class _TenzzaJoinPlanDesc(ct.Structure):
    _fields_ = [
        ("join_kind", ct.c_int32),
        ("variant_hint", ct.c_int32),
        ("num_keys", ct.c_uint32),
        ("is_not_distinct_from_mask", ct.c_uint32),
        ("skew_chain_threshold", ct.c_uint32),
        ("partition_bits", ct.c_uint32),
        ("vram_budget_bytes", ct.c_uint64),
        ("max_output_pairs", ct.c_uint64),
        ("keys", ct.POINTER(_TenzzaJoinKeySpec)),
        ("residual_expr_or_null", ct.c_void_p),
        ("bloom_pushdown_or_null", ct.c_void_p),
        ("enable_zero_mat_agg_sink", ct.c_uint8),
        ("plan_flags", ct.c_uint8),
        ("_pad", ct.c_uint8 * 6),
        ("chained_agg_plan_or_null", ct.c_void_p),
    ]


class _TenzzaJoinResultDesc(ct.Structure):
    _fields_ = [
        ("out_match_count", ct.c_uint64),
        ("capacity_pairs", ct.c_uint64),
        ("executed_variant", ct.c_int32),
        ("max_chain_len_observed", ct.c_uint32),
        ("bloom_pruned_rows", ct.c_uint64),
        ("d_probe_row_ids_out", ct.c_void_p),
        ("d_build_row_ids_out", ct.c_void_p),
        ("d_mark_values_out", ct.c_void_p),
        ("d_mark_valid_bits_out", ct.c_void_p),
        ("chained_agg_result_or_null", ct.c_void_p),
    ]


class _TenzzaAggKeySpec(ct.Structure):
    _fields_ = [
        ("col_idx", ct.c_uint32),
        ("is_expr", ct.c_uint8),
        ("collation_is_non_binary", ct.c_uint8),
        ("seg_has_null", ct.c_uint8),
        ("_pad", ct.c_uint8),
        ("expr_program_or_null", ct.c_void_p),
        ("d_rle_run_lengths_or_null", ct.c_void_p),
        ("rle_num_runs", ct.c_uint64),
    ]


class _TenzzaAggSpec(ct.Structure):
    _fields_ = [
        ("agg_op", ct.c_int32),
        ("value_col_idx", ct.c_uint32),
        ("distinct_tier_hint", ct.c_int32),
        ("collation_is_non_binary", ct.c_uint8),
        ("has_filter_mask", ct.c_uint8),
        ("has_expr_input", ct.c_uint8),
        ("val_transform", ct.c_uint8),
        ("d_filter_bitmask_or_null", ct.c_void_p),
        ("expr_input_or_null", ct.c_void_p),
    ]


class _TenzzaAggPlanDesc(ct.Structure):
    _fields_ = [
        ("variant_hint", ct.c_int32),
        ("num_keys", ct.c_uint32),
        ("num_aggs", ct.c_uint32),
        ("order_by_agg_idx", ct.c_uint32),
        ("order_desc", ct.c_uint8),
        ("has_limit", ct.c_uint8),
        ("_pad", ct.c_uint8 * 2),
        ("limit_k", ct.c_uint64),
        ("offset_m", ct.c_uint64),
        ("ndv_hint", ct.c_uint64),
        ("vram_budget_bytes", ct.c_uint64),
        ("partition_bits", ct.c_uint32),
        ("tile_rows", ct.c_uint32),
        ("keys", ct.POINTER(_TenzzaAggKeySpec)),
        ("aggs", ct.POINTER(_TenzzaAggSpec)),
        ("d_global_filter_bitmask_or_null", ct.c_void_p),
    ]


class _TenzzaAggResultDesc(ct.Structure):
    _fields_ = [
        ("out_num_groups", ct.c_uint64),
        ("capacity_groups", ct.c_uint64),
        ("executed_variant", ct.c_int32),
        ("spill_triggered", ct.c_uint32),
        ("partitions_processed", ct.c_uint32),
        ("_pad", ct.c_uint32),
        ("peak_scratch_bytes", ct.c_uint64),
        ("d_rep_row_ids_out", ct.c_void_p),
        ("out_key_cols", ct.POINTER(vm.TenzzaColumnView)),
        ("out_agg_cols", ct.POINTER(vm.TenzzaColumnView)),
    ]


class _TenzzaSortKeySpec(ct.Structure):
    _fields_ = [
        ("col_idx", ct.c_uint32),
        ("order_flags", ct.c_uint32),
        ("collation_is_non_binary", ct.c_uint8),
        ("use_exact_lex_dict", ct.c_uint8),
        ("_pad", ct.c_uint8 * 2),
    ]


class _TenzzaSortPlanDesc(ct.Structure):
    _fields_ = [
        ("num_keys", ct.c_uint32),
        ("stable_tiebreak", ct.c_uint8),
        ("has_limit", ct.c_uint8),
        ("_pad", ct.c_uint8 * 2),
        ("limit_k", ct.c_uint64),
        ("offset_m", ct.c_uint64),
        ("keys", ct.POINTER(_TenzzaSortKeySpec)),
    ]


def _engine_lib_path() -> Path:
    env_lib = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if env_lib:
        return Path(env_lib).expanduser().resolve()
    name = "libtenzza_engine.dylib" if sys.platform == "darwin" else "libtenzza_engine.so"
    return PROJECT_ROOT / "engine" / "build" / name


def _load_engine_lib() -> ct.CDLL:
    lib = ct.CDLL(str(_engine_lib_path()))
    lib.tenzza_mem_arbitrator_stats.argtypes = [ct.c_int32, ct.POINTER(_MemArbStats)]
    lib.tenzza_mem_arbitrator_stats.restype = ct.c_int32
    lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_ExprJitStats)]
    lib.tenzza_expr_jit_stats.restype = ct.c_int32
    lib.tenzza_expr_jit_clear_cache.argtypes = []
    lib.tenzza_expr_jit_clear_cache.restype = None
    lib.tenzza_expr_jit_eval.argtypes = [
        ct.POINTER(vm.TenzzaExprProgramDesc),
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_uint32,
        ct.c_void_p,
        ct.c_uint32,
        ct.c_uint8,
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_int32,
    ]
    lib.tenzza_expr_jit_eval.restype = ct.c_int32
    lib.tenzza_expr_eval_bitmask_sip.argtypes = [
        ct.POINTER(vm.TenzzaExprProgramDesc),
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_uint32,
        ct.c_uint64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_uint32,
        ct.c_void_p,
        ct.POINTER(ct.c_uint64),
        ct.c_int32,
    ]
    lib.tenzza_expr_eval_bitmask_sip.restype = ct.c_int32
    lib.tenzza_sort_tiny_alu_topn.argtypes = [
        ct.POINTER(_TenzzaTableDesc),
        ct.POINTER(_TenzzaSortPlanDesc),
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(ct.c_uint64),
        ct.c_int32,
    ]
    lib.tenzza_sort_tiny_alu_topn.restype = ct.c_int32
    lib.tenzza_join_core_eval.argtypes = [
        ct.POINTER(_TenzzaTableDesc),
        ct.POINTER(_TenzzaTableDesc),
        ct.POINTER(_TenzzaJoinPlanDesc),
        ct.POINTER(_TenzzaJoinResultDesc),
        ct.c_int32,
    ]
    lib.tenzza_join_core_eval.restype = ct.c_int32
    lib.tenzza_join_partitioned_zeromat_eval.argtypes = [
        ct.POINTER(_TenzzaTableDesc),
        ct.POINTER(_TenzzaTableDesc),
        ct.POINTER(_TenzzaJoinPlanDesc),
        ct.POINTER(_TenzzaAggPlanDesc),
        ct.POINTER(_TenzzaAggResultDesc),
        ct.c_int32,
    ]
    lib.tenzza_join_partitioned_zeromat_eval.restype = ct.c_int32
    return lib


def _query_live_bytes(lib: ct.CDLL | None = None, device_id: int = _DEV_ID) -> int:
    eng = lib or _load_engine_lib()
    st = _MemArbStats()
    assert eng.tenzza_mem_arbitrator_stats(device_id, ct.byref(st)) == 0
    return int(st.u[4])


def _jit_stats(lib: ct.CDLL | None = None) -> _ExprJitStats:
    eng = lib or _load_engine_lib()
    st = _ExprJitStats()
    assert eng.tenzza_expr_jit_stats(ct.byref(st)) == 0
    return st


def _val_eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) and math.isinf(b):
            return (a > 0) == (b > 0)
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return a == b if not isinstance(a, Decimal) else (isinstance(b, Decimal) and a == b)


def _norm_sort_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(
        (0, 0, "")
        if v is None
        else (
            (2, 0, "nan")
            if isinstance(v, float) and math.isnan(v)
            else ((1, 0.0 if v == 0.0 else v, "") if isinstance(v, float) else (1, v, ""))
        )
        for v in row
    )


def _assert_rows_eq(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: len {len(actual)} != {len(expected)}"
    for i, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {i} width {len(ar)} != {len(er)}"
        for c, (av, ev) in enumerate(zip(ar, er)):
            assert _val_eq(av, ev), f"{ctx}: row {i} col {c}: actual={av!r} != expected={ev!r}"


def _open_gpu(db_path: Path, disable_spec: bool):
    con = tenzza.connect(
        str(db_path), mode="gpu", device=_GPU_DEVICE, require_native=True, read_only=True, cpu_threads=2
    )
    con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
    return con


def _variant_tokens(st: dict[str, Any]) -> list[str]:
    toks: list[str] = []
    for k in ("physical_variant", "operator_family", "primary_variant"):
        v = st.get(k)
        if isinstance(v, str) and v:
            toks.extend(s.strip() for s in v.split(",") if s.strip())
    ev = st.get("executed_variants")
    if isinstance(ev, (list, tuple)):
        toks.extend(str(x) for x in ev if x)
    elif isinstance(ev, str) and ev:
        toks.extend(s.strip() for s in ev.split(",") if s.strip())
    return toks


def _assert_ds1_clean(st: dict[str, Any], ctx: str) -> None:
    toks = _variant_tokens(st)
    for tok in toks:
        low = tok.lower()
        for bad in _BANNED_DS1_SUBSTRINGS:
            assert bad not in low, f"{ctx}: DS=1 leaked banned token {tok!r} (all={toks})"


@pytest.fixture(scope="module")
def fusion_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("p1_5a_sql_fusion")
    main_db = base / "p1_5a_main.duckdb"
    tz_view_db = base / "p1_5a_tz_view.duckdb"
    tz_dim_db = base / "p1_5a_tz_join.duckdb"
    con = duckdb.connect(str(main_db), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE fact AS SELECT
                i::BIGINT AS id,
                (i % 64)::INTEGER AS k1,
                (i % 128)::INTEGER AS k1_sparse,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 96)::INTEGER END AS k1_null,
                ((i * 3) % 48)::INTEGER AS k2,
                ((i * 5) % 40)::INTEGER AS k3,
                ((i * 7) % 32)::INTEGER AS k4,
                ((i * 11) % 24)::INTEGER AS k5,
                ((i * 13) % 16)::INTEGER AS k6,
                (i % 12)::INTEGER AS g_small,
                CASE WHEN i % 19 = 0 THEN NULL ELSE ((i % 120) - 30)::INTEGER END AS a,
                CASE WHEN i % 23 = 0 THEN NULL ELSE ((i * 7) % 100)::INTEGER END AS b,
                CASE WHEN i % 17 = 0 THEN NULL ELSE (((i * 11) % 1000) - 400)::BIGINT END AS v,
                CASE WHEN i % 29 = 0 THEN NULL ELSE 'alpha_' || LPAD((i % 12)::VARCHAR, 2, '0') END AS s_short,
                CASE WHEN i % 31 = 0 THEN NULL
                     WHEN i % 4 = 0 THEN 'alpha_' || (i % 10)::VARCHAR
                     WHEN i % 4 = 1 THEN 'beta_' || (i % 10)::VARCHAR
                     WHEN i % 4 = 2 THEN 'gamma_' || (i % 10)::VARCHAR
                     ELSE 'delta_' || (i % 10)::VARCHAR END AS s_cat
            FROM range(40960) t(i);

            CREATE TABLE d1 AS SELECT
                i::INTEGER AS k1, (i % 8)::INTEGER AS g,
                ((i * 3) % 48)::INTEGER AS k2, (i * 5 + 7)::BIGINT AS w
            FROM range(64) t(i);
            CREATE TABLE d1_null AS SELECT
                CASE WHEN i % 11 = 0 THEN NULL ELSE i::INTEGER END AS k1,
                (i % 8)::INTEGER AS g, (i * 5 + 7)::BIGINT AS w
            FROM range(64) t(i);
            CREATE TABLE d1_dup AS SELECT
                (i % 32)::INTEGER AS k1, (i % 7)::INTEGER AS g, (i * 3 + 1)::BIGINT AS w
            FROM range(128) t(i);
            CREATE TABLE d_str AS SELECT
                CASE WHEN i % 4 = 0 THEN 'alpha_' || (i % 10)::VARCHAR
                     WHEN i % 4 = 1 THEN 'beta_' || (i % 10)::VARCHAR
                     WHEN i % 4 = 2 THEN 'gamma_' || (i % 10)::VARCHAR
                     ELSE 'delta_' || (i % 10)::VARCHAR END AS s_cat,
                (i % 5)::INTEGER AS g, (i * 9 + 2)::BIGINT AS w
            FROM range(40) t(i);
            CREATE TABLE d_empty (k1 INTEGER, g INTEGER, w BIGINT);
            CREATE TABLE fact_empty AS SELECT * FROM fact WHERE 1 = 0;

            CREATE TABLE d2 AS SELECT
                i::INTEGER AS k2, (i % 6)::INTEGER AS g,
                ((i * 5) % 40)::INTEGER AS k3, (i * 7 + 3)::BIGINT AS w
            FROM range(48) t(i);
            CREATE TABLE d3 AS SELECT
                i::INTEGER AS k3, (i % 5)::INTEGER AS g, (i * 11 + 1)::BIGINT AS w
            FROM range(40) t(i);
            CREATE TABLE d4 AS SELECT
                i::INTEGER AS k4, (i % 4)::INTEGER AS g, (i * 13 + 2)::BIGINT AS w
            FROM range(32) t(i);
            CREATE TABLE d5 AS SELECT
                i::INTEGER AS k5, (i % 4)::INTEGER AS g, (i * 17 + 4)::BIGINT AS w
            FROM range(24) t(i);
            CREATE TABLE d6 AS SELECT
                i::INTEGER AS k6, (i % 4)::INTEGER AS g, (i * 19 + 5)::BIGINT AS w
            FROM range(16) t(i);

            CREATE TABLE hi_ndv AS SELECT
                i::BIGINT AS id,
                ((i * 2654435761) % 32768)::INTEGER AS hi_k,
                CASE WHEN i % 17 = 0 THEN NULL ELSE ((i % 200) - 100)::INTEGER END AS neg_k,
                (i % 2 = 0)::BOOLEAN AS b_k,
                (i % 11)::INTEGER AS g,
                CASE WHEN i % 19 = 0 THEN NULL ELSE ((i % 90) - 20)::INTEGER END AS a,
                ((i * 5) % 100)::INTEGER AS b,
                (((i * 13) % 500) - 200)::BIGINT AS v,
                CASE WHEN i % 300 = 0 THEN CAST('-0.0' AS REAL)
                     WHEN i % 300 = 1 THEN CAST('0.0' AS REAL)
                     WHEN i % 300 = 2 THEN CAST('NaN' AS REAL)
                     WHEN i % 300 = 3 THEN NULL
                     ELSE CAST(((i % 1024) - 512) * 0.25 AS REAL) END AS fk32,
                CASE WHEN i % 300 = 0 THEN CAST('-0.0' AS DOUBLE)
                     WHEN i % 300 = 1 THEN CAST('0.0' AS DOUBLE)
                     WHEN i % 300 = 2 THEN CAST('NaN' AS DOUBLE)
                     WHEN i % 300 = 3 THEN NULL
                     ELSE CAST(((i % 2048) - 1024) * 0.125 AS DOUBLE) END AS fk64
            FROM range(70000) t(i);

            CREATE TABLE j3_build AS SELECT
                (i * 2 - 70000)::BIGINT AS k,
                (i % 257)::INTEGER AS k2,
                (i % 1000)::BIGINT AS w
            FROM range(70000) t(i);
            CREATE TABLE j3_probe AS SELECT
                (((i * 3) % 140000) - 70000)::BIGINT AS k,
                ((i * 5) % 257)::INTEGER AS k2,
                (i % 500)::BIGINT AS v
            FROM range(70000) t(i);

            CREATE TABLE t_70k AS SELECT
                (i % 16)::INTEGER AS g, ((i % 100) - 20)::INTEGER AS a, ((i * 7) % 120)::INTEGER AS b
            FROM range(70000) t(i);
            CREATE TABLE t_8k AS SELECT
                (i % 16)::INTEGER AS g, ((i % 100) - 20)::INTEGER AS a, ((i * 7) % 120)::INTEGER AS b
            FROM range(8192) t(i);
            CREATE TABLE t_1k AS SELECT
                (i % 16)::INTEGER AS g, ((i % 100) - 20)::INTEGER AS a, ((i * 7) % 120)::INTEGER AS b
            FROM range(1000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    # TZDB single-table view for dict-encoded string predicate tests
    sh = duckdb.connect(str(tz_view_db), config={"threads": "2"})
    try:
        sh.execute(
            "CREATE TABLE fact (id BIGINT, g_small INTEGER, a INTEGER, b INTEGER, v BIGINT, s_cat VARCHAR); CHECKPOINT;"
        )
    finally:
        sh.close()
    exp_con = tenzza.connect(str(main_db), mode="auto", device=_GPU_DEVICE, read_only=True, cpu_threads=2)
    try:
        exp_con.execute(
            f"COPY (SELECT id, g_small, a, b, v, s_cat FROM fact) TO '{tz_view_db.with_suffix('.tzdb')}' "
            "(FORMAT tenzza, RG_SIZE 16384)"
        )
    finally:
        exp_con.close()

    return {"main": main_db, "tz_view": tz_view_db}


def _exec_and_verify(
    gpu_db: Path,
    queries: list[tuple[str, str, bool]],
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    oracle_db: Path | None = None,
    force_variant: str | None = None,
    sync_compile: bool = True,
) -> tuple[dict[str, dict[str, Any]], _ExprJitStats, _ExprJitStats]:
    if sync_compile:
        monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    else:
        monkeypatch.delenv("TENZZA_JIT_SYNC_COMPILE", raising=False)
    if force_variant:
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", force_variant)
    else:
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    oracle = duckdb.connect(str(oracle_db or gpu_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
    finally:
        oracle.close()

    lib = _load_engine_lib()
    st_before = _jit_stats(lib)
    statuses: dict[str, dict[str, Any]] = {}
    con = _open_gpu(gpu_db, disable_spec)
    try:
        ev0 = int(tenzza.storage_stats(con).get("eviction_count", 0))
        for name, sql, ordered in queries:
            got = con.execute(sql).fetchall()
            st = tenzza.status(con)
            statuses[name] = st
            assert st.get("selected_engine") == "tenzza", f"[DS={int(disable_spec)}] {name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
            ev1 = int(tenzza.storage_stats(con).get("eviction_count", 0))
            assert ev1 == ev0, f"[DS={int(disable_spec)}] {name}: eviction {ev0} -> {ev1}"
            if disable_spec:
                _assert_ds1_clean(st, f"[DS=1] {name}")
            act = got if ordered else sorted(got, key=_norm_sort_key)
            exp = expected[name] if ordered else sorted(expected[name], key=_norm_sort_key)
            _assert_rows_eq(act, exp, f"[DS={int(disable_spec)}] {name}")
    finally:
        con.close()
    st_after = _jit_stats(lib)
    assert _query_live_bytes(lib) == 0, f"[DS={int(disable_spec)}] query_live_bytes != 0 after close"
    return statuses, st_before, st_after


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_p1_5_star_chain_join_probe_brick(
    fusion_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliverable 5: 1-dim INNER/LEFT/SEMI/ANTI, 1:N dups, NULL keys, LEFT->INNER, empty build/probe,
    6-dim star, and shared-dict VARCHAR keys routed to StageIR ProbeBrick (`join.partitioned_zeromat`)."""
    queries = [
        (
            "join_1dim_inner",
            "SELECT d1.g, COUNT(*), SUM(f.v + d1.w) FROM fact f JOIN d1 ON f.k1 = d1.k1 GROUP BY d1.g",
            False,
        ),
        (
            "join_1dim_left_coalesce",
            "SELECT f.g_small, COUNT(*), SUM(COALESCE(f.v, 0) + COALESCE(d1.w, 0)) "
            "FROM fact f LEFT JOIN d1 ON f.k1_sparse = d1.k1 GROUP BY f.g_small",
            False,
        ),
        (
            "join_1dim_semi",
            "SELECT f.g_small, COUNT(*), SUM(f.v) FROM fact f "
            "WHERE EXISTS (SELECT 1 FROM d1 WHERE d1.k1 = f.k1_sparse) GROUP BY f.g_small",
            False,
        ),
        (
            "join_1dim_anti",
            "SELECT f.g_small, COUNT(*), SUM(f.v) FROM fact f "
            "WHERE NOT EXISTS (SELECT 1 FROM d1 WHERE d1.k1 = f.k1_sparse) GROUP BY f.g_small",
            False,
        ),
        (
            "join_1n_dup_inner",
            "SELECT d.g, COUNT(*), SUM(f.v + d.w) FROM fact f JOIN d1_dup d ON f.k1 = d.k1 GROUP BY d.g",
            False,
        ),
        (
            "join_1n_dup_left",
            "SELECT f.g_small, COUNT(*), SUM(COALESCE(f.v, 0) + COALESCE(d.w, 0)) "
            "FROM fact f LEFT JOIN d1_dup d ON f.k1 = d.k1 GROUP BY f.g_small",
            False,
        ),
        (
            "join_null_keys_inner",
            "SELECT d.g, COUNT(*), SUM(f.v + d.w) FROM fact f JOIN d1_null d ON f.k1_null = d.k1 GROUP BY d.g",
            False,
        ),
        (
            "join_null_keys_left",
            "SELECT f.g_small, COUNT(*), SUM(COALESCE(d.w, 0)) "
            "FROM fact f LEFT JOIN d1_null d ON f.k1_null = d.k1 GROUP BY f.g_small",
            False,
        ),
        (
            "join_null_keys_semi",
            "SELECT f.g_small, COUNT(*), SUM(f.v) FROM fact f "
            "WHERE EXISTS (SELECT 1 FROM d1_null d WHERE d.k1 = f.k1_null) GROUP BY f.g_small",
            False,
        ),
        (
            "join_null_keys_anti",
            "SELECT f.g_small, COUNT(*), SUM(f.v) FROM fact f "
            "WHERE NOT EXISTS (SELECT 1 FROM d1_null d WHERE d.k1 = f.k1_null) GROUP BY f.g_small",
            False,
        ),
        (
            "join_3dim_chain",
            "SELECT d3.g, COUNT(*), SUM(f.v + d1.w + d2.w + d3.w) "
            "FROM fact f JOIN d1 ON f.k1 = d1.k1 JOIN d2 ON d1.k2 = d2.k2 JOIN d3 ON d2.k3 = d3.k3 "
            "GROUP BY d3.g",
            False,
        ),
        (
            "join_3dim_left_chain",
            "SELECT d3.g, COUNT(*), SUM(COALESCE(f.v, 0) + COALESCE(d1.w, 0) + COALESCE(d2.w, 0) + COALESCE(d3.w, 0)) "
            "FROM fact f LEFT JOIN d1 ON f.k1 = d1.k1 LEFT JOIN d2 ON d1.k2 = d2.k2 LEFT JOIN d3 ON d2.k3 = d3.k3 "
            "GROUP BY d3.g",
            False,
        ),
        (
            "join_left_then_inner_chain",
            "SELECT d2.g, COUNT(*), SUM(COALESCE(f.v, 0) + COALESCE(d1.w, 0) + d2.w) "
            "FROM fact f LEFT JOIN d1 ON f.k1_sparse = d1.k1 JOIN d2 ON f.k2 = d2.k2 GROUP BY d2.g",
            False,
        ),
        (
            "join_6dim_star",
            "SELECT d1.g, d6.g, COUNT(*), SUM(f.v + d1.w + d2.w + d3.w + d4.w + d5.w + d6.w) "
            "FROM fact f JOIN d1 ON f.k1 = d1.k1 JOIN d2 ON f.k2 = d2.k2 JOIN d3 ON f.k3 = d3.k3 "
            "JOIN d4 ON f.k4 = d4.k4 JOIN d5 ON f.k5 = d5.k5 JOIN d6 ON f.k6 = d6.k6 "
            "GROUP BY d1.g, d6.g",
            False,
        ),
        (
            "join_empty_build_grouped_rt",
            "SELECT d.g, COUNT(*), SUM(f.v + d.w) FROM fact f "
            "JOIN (SELECT * FROM d1 WHERE w < -999) d ON f.k1 = d.k1 GROUP BY d.g",
            False,
        ),
        (
            "join_empty_build_ungrouped_rt",
            "SELECT COUNT(*), COUNT(f.v), SUM(f.v), AVG(f.v), MIN(f.v), MAX(f.v) "
            "FROM fact f JOIN (SELECT * FROM d1 WHERE w < -999) d ON f.k1 = d.k1",
            False,
        ),
        (
            "join_empty_probe_grouped_rt",
            "SELECT d1.g, COUNT(*), SUM(f.v + d1.w) FROM (SELECT * FROM fact WHERE v < -9999) f "
            "JOIN d1 ON f.k1 = d1.k1 GROUP BY d1.g",
            False,
        ),
        (
            "join_empty_probe_ungrouped_rt",
            "SELECT COUNT(*), COUNT(f.v), SUM(f.v), AVG(f.v), MIN(f.v), MAX(f.v) "
            "FROM (SELECT * FROM fact WHERE v < -9999) f JOIN d1 ON f.k1 = d1.k1",
            False,
        ),
        (
            "join_empty_build_static",
            "SELECT COUNT(*), SUM(f.v) FROM fact f JOIN d_empty d ON f.k1 = d.k1",
            False,
        ),
        (
            "join_empty_probe_static",
            "SELECT COUNT(*), SUM(f.v) FROM fact_empty f JOIN d1 ON f.k1 = d1.k1",
            False,
        ),
        (
            "join_varchar_key_flat",
            "SELECT d.g, COUNT(*), SUM(f.v + d.w) FROM fact f JOIN d_str d ON f.s_cat = d.s_cat GROUP BY d.g",
            False,
        ),
        (
            "join_ndf_zero_null_build",
            "SELECT d1.g, COUNT(*), SUM(f.v + d1.w) FROM fact f "
            "JOIN d1 ON f.k1_null IS NOT DISTINCT FROM d1.k1 GROUP BY d1.g",
            False,
        ),
        (
            "join_ndf_nullable_build",
            "SELECT d.g, COUNT(*), SUM(COALESCE(f.v, 0) + COALESCE(d.w, 0)) FROM fact f "
            "JOIN d1_null d ON f.k1_null IS NOT DISTINCT FROM d.k1 GROUP BY d.g",
            False,
        ),
        (
            "join_ndf_mark_null_probe_false",
            "SELECT EXISTS (SELECT 1 FROM d1 WHERE d1.k1 IS NOT DISTINCT FROM f.k1_null) AS m, COUNT(*) "
            "FROM fact f GROUP BY 1",
            False,
        ),
    ]
    statuses, before, after = _exec_and_verify(fusion_dbs["main"], queries, disable_spec, monkeypatch)
    tz_statuses, tz_b, tz_a = _exec_and_verify(
        fusion_dbs["tz_view"],
        [
            (
                "join_varchar_shared_dict_tzdb",
                "SELECT d.g_small, COUNT(*), SUM(f.v + d.v) FROM fact f "
                "JOIN (SELECT s_cat, g_small, v FROM fact WHERE id < 40) d ON f.s_cat = d.s_cat "
                "GROUP BY d.g_small",
                False,
            )
        ],
        disable_spec,
        monkeypatch,
        oracle_db=fusion_dbs["main"],
    )
    if not disable_spec:
        for name in (
            "join_1dim_inner",
            "join_1dim_left_coalesce",
            "join_1dim_semi",
            "join_1dim_anti",
            "join_1n_dup_inner",
            "join_1n_dup_left",
            "join_null_keys_inner",
            "join_null_keys_left",
            "join_null_keys_semi",
            "join_null_keys_anti",
            "join_3dim_chain",
            "join_3dim_left_chain",
            "join_left_then_inner_chain",
            "join_6dim_star",
            "join_empty_build_grouped_rt",
            "join_empty_build_ungrouped_rt",
            "join_empty_probe_grouped_rt",
            "join_empty_probe_ungrouped_rt",
            "join_ndf_zero_null_build",
        ):
            toks = _variant_tokens(statuses[name])
            assert any("join.partitioned_zeromat" in t for t in toks), f"{name} missed ProbeBrick: {toks}"
        assert any(
            "join.partitioned_zeromat" in t for t in _variant_tokens(tz_statuses["join_varchar_shared_dict_tzdb"])
        ), tz_statuses["join_varchar_shared_dict_tzdb"]
        assert (after.cache_hits + after.compile_succeeded + tz_a.cache_hits + tz_a.compile_succeeded) > (
            before.cache_hits + before.compile_succeeded + tz_b.cache_hits + tz_b.compile_succeeded
        )
    else:
        assert after.cache_hits == before.cache_hits and after.async_enqueued == before.async_enqueued
        assert tz_a.cache_hits == tz_b.cache_hits and tz_a.async_enqueued == tz_b.async_enqueued


def test_p1_5_mark_ndf_null_probe_returns_false_not_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round-2 P0-1 regression: TENZZA_JOIN_MARK + is_not_distinct_from=1 with NULL probe keys
    and zero-NULL build MUST emit FALSE (valid=True, val=0), NEVER NULL; ZeroMat ProbeBrick
    must decline MARK+NDF so 3VL '=' MARK never misclassifies NULL probe rows as NULL."""
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    lib = _load_engine_lib()
    gpu = vm.GpuRuntime(lib, _DEV_ID)
    try:
        nb, np_rows = 64, 4096
        b_keys = np.arange(nb, dtype=np.int32)
        p_keys = (np.arange(np_rows, dtype=np.int32) % 96).astype(np.int32)
        p_valid = (np.arange(np_rows) % 7) != 0  # ~586 NULL probe rows!

        b_col = vm._upload_fixed_col(gpu, b_keys, vm.TENZZA_DTYPE_I32, None)
        p_col = vm._upload_fixed_col(gpu, p_keys, vm.TENZZA_DTYPE_I32, p_valid)
        b_tbl = _TenzzaTableDesc(num_cols=1, _pad=0, row_count=nb, cols=ct.pointer(b_col))
        p_tbl = _TenzzaTableDesc(num_cols=1, _pad=0, row_count=np_rows, cols=ct.pointer(p_col))

        ks = _TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, is_not_distinct_from=1, cmp_op=0)
        jp = _TenzzaJoinPlanDesc(
            join_kind=6,  # TENZZA_JOIN_MARK
            variant_hint=0,
            num_keys=1,
            is_not_distinct_from_mask=1,
            keys=ct.pointer(ks),
        )

        # 1) Core C ABI MARK + NDF with NULL probe & zero-NULL build -> ALL valid, NULL probe => FALSE (0)
        d_mv = gpu.alloc(np_rows)
        n_words = (np_rows + 63) // 64
        d_mvb = gpu.alloc(n_words * 8)
        jres = _TenzzaJoinResultDesc(d_mark_values_out=d_mv, d_mark_valid_bits_out=d_mvb)
        assert lib.tenzza_join_core_eval(ct.byref(b_tbl), ct.byref(p_tbl), ct.byref(jp), ct.byref(jres), _DEV_ID) == 0
        got_mv = gpu.download(d_mv, np_rows, np.uint8)
        got_mvb = vm._unpack_valid_bits(gpu.download(d_mvb, n_words, np.uint64), np_rows)
        exp_mv = np.where(p_valid & (p_keys < nb), 1, 0).astype(np.uint8)
        assert np.all(got_mvb), "MARK + IS NOT DISTINCT FROM with zero-NULL build must NEVER emit NULL"
        np.testing.assert_array_equal(got_mv, exp_mv)
        assert np.all(got_mv[~p_valid] == 0), "NULL probe rows must evaluate to FALSE (0)"

        # 2) ZeroMat ProbeBrick MUST decline MARK + NDF (not misclassify NULL probe as NULL via StageIR)
        ak = _TenzzaAggKeySpec(col_idx=2)  # combined MARK slot = total_cols (1 build + 1 probe)
        aspec = _TenzzaAggSpec(agg_op=0, value_col_idx=0)  # COUNT(*)
        ap = _TenzzaAggPlanDesc(variant_hint=0, num_keys=1, num_aggs=1, keys=ct.pointer(ak), aggs=ct.pointer(aspec))
        ok_v, ok_d, ok_m = vm._alloc_fixed_dst(gpu, 8, vm.TENZZA_DTYPE_BOOL, 1)
        oa_v, oa_d, _ = vm._alloc_fixed_dst(gpu, 8, vm.TENZZA_DTYPE_I64, 8)
        ares = _TenzzaAggResultDesc(capacity_groups=8, out_key_cols=ct.pointer(ok_v), out_agg_cols=ct.pointer(oa_v))
        rc_zm = lib.tenzza_join_partitioned_zeromat_eval(
            ct.byref(b_tbl), ct.byref(p_tbl), ct.byref(jp), ct.byref(ap), ct.byref(ares), _DEV_ID
        )
        if rc_zm == 0:
            ng = int(ares.out_num_groups)
            kvals = gpu.download(ok_d, ng, np.uint8)
            kvalids = vm._unpack_valid_bits(gpu.download(ok_m, 1, np.uint64), ng)
            cnts = gpu.download(oa_d, ng, np.int64)
            assert np.all(kvalids), f"ZeroMat MARK+NDF emitted NULL group: vals={kvals} valids={kvalids} cnts={cnts}"
            got_map = {int(k): int(c) for k, c in zip(kvals, cnts)}
            assert got_map == {0: int(np.sum(exp_mv == 0)), 1: int(np.sum(exp_mv == 1))}
        else:
            assert rc_zm == -2, f"Expected clean TENZZA_JOIN_ERR_UNSUPPORTED (-2), got {rc_zm}"
    finally:
        gpu.free_all()
    assert _query_live_bytes(lib) == 0


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_p1_5_fusion_scan_expr_topn_ptx_reuse(
    fusion_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliverable 4: FUSION_SCAN_EXPR_TOPN -> BlockTopKSink + 1 cached PTX reused across LIMIT/OFFSET."""
    sql_a = (
        "SELECT id, v, a FROM fact WHERE a > -10 "
        "ORDER BY (v * 3 - a) DESC NULLS LAST, a ASC NULLS FIRST, id ASC LIMIT 10"
    )
    sql_b = (
        "SELECT id, v, a FROM fact WHERE a > -10 "
        "ORDER BY (v * 3 - a) DESC NULLS LAST, a ASC NULLS FIRST, id ASC LIMIT 25 OFFSET 5"
    )
    lib = _load_engine_lib()
    statuses_a, before_a, after_a = _exec_and_verify(
        fusion_dbs["main"], [("topn_lim10", sql_a, True)], disable_spec, monkeypatch
    )
    statuses_b, before_b, after_b = _exec_and_verify(
        fusion_dbs["main"], [("topn_lim25_off5", sql_b, True)], disable_spec, monkeypatch
    )
    if not disable_spec:
        assert any("sort.tiny_alu_topn" in t for t in _variant_tokens(statuses_a["topn_lim10"]))
        assert any("sort.tiny_alu_topn" in t for t in _variant_tokens(statuses_b["topn_lim25_off5"]))
        assert (after_a.cache_hits + after_a.compile_succeeded) > (before_a.cache_hits + before_a.compile_succeeded)
        assert after_b.compile_succeeded == before_b.compile_succeeded
        assert after_b.cache_hits > before_b.cache_hits
    else:
        assert after_a.cache_hits == before_a.cache_hits
        assert after_b.cache_hits == before_b.cache_hits
    assert _query_live_bytes(lib) == 0


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_p1_5_radix_scatter_sink_a5_and_j3_lock_order_strict(
    fusion_dbs: dict[str, Path], disable_spec: bool
) -> None:
    """Deliverable 3 + P0-1/P1-1/P1-4/P2-2: Internal StageIR RadixScatterSink in A5 & J3
    under TENZZA_LOCK_ORDER_STRICT=1 (multi-key, NULLs, negative ints, BOOL, F32/F64 -0/+0/NaN)."""
    script = f"""
import ctypes as ct, json, math, os, sys
from decimal import Decimal
sys.path.insert(0, {str(PROJECT_ROOT / "python")!r})
import duckdb, tenzza

class S(ct.Structure):
    _fields_ = [("cache_hits", ct.c_uint64), ("cache_misses", ct.c_uint64), ("async_enqueued", ct.c_uint64),
                ("compile_succeeded", ct.c_uint64), ("compile_failed", ct.c_uint64), ("evictions", ct.c_uint64),
                ("resident_modules", ct.c_uint32), ("rtc_available", ct.c_uint32), ("total_compile_us", ct.c_uint64)]

class M(ct.Structure):
    _fields_ = [("u", ct.c_uint64 * 17), ("unified_memory", ct.c_uint8), ("_pad", ct.c_uint8 * 7)]

lib = ct.CDLL({str(_engine_lib_path())!r})
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(S)]; lib.tenzza_expr_jit_stats.restype = ct.c_int32
lib.tenzza_mem_arbitrator_stats.argtypes = [ct.c_int32, ct.POINTER(M)]; lib.tenzza_mem_arbitrator_stats.restype = ct.c_int32

def jst():
    s = S(); assert lib.tenzza_expr_jit_stats(ct.byref(s)) == 0
    return dict(hits=int(s.cache_hits), ok=int(s.compile_succeeded), enq=int(s.async_enqueued))

def nkey(row):
    return tuple((0, 0, "") if v is None else ((2, 0, "nan") if isinstance(v, float) and math.isnan(v) else ((1, 0.0 if v == 0.0 else v, "") if isinstance(v, float) else (1, v, ""))) for v in row)

def eq(a, b):
    if a is None or b is None: return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b): return True
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return a == b

db = {str(fusion_dbs["main"])!r}
ds1 = {disable_spec!r}
a5_qs = [
    ("a5_single_hi", "SELECT hi_k, COUNT(*), COUNT(DISTINCT a), SUM(v) FROM hi_ndv GROUP BY hi_k"),
    ("a5_multi_null_neg_bool", "SELECT hi_k, neg_k, b_k, COUNT(*), SUM(v) FROM hi_ndv GROUP BY hi_k, neg_k, b_k"),
    ("a5_f32_special", "SELECT fk32, COUNT(*), SUM(v) FROM hi_ndv GROUP BY fk32"),
    ("a5_f64_special", "SELECT fk64, COUNT(*), SUM(v) FROM hi_ndv GROUP BY fk64"),
]
j3_qs = [
    ("j3_single_i64", "SELECT COUNT(*), SUM(a.v + b.w) FROM j3_probe a JOIN j3_build b ON a.k = b.k"),
    ("j3_multi_key", "SELECT COUNT(*), SUM(a.v + b.w) FROM j3_probe a JOIN j3_build b ON a.k = b.k AND a.k2 = b.k2"),
]

oracle = duckdb.connect(db, read_only=True, config={{"threads": "2"}})
exp = {{name: sorted(oracle.execute(sql).fetchall(), key=nkey) for name, sql in a5_qs + j3_qs}}
oracle.close()

def run_batch(qs, fv):
    if fv: os.environ["TENZZA_FORCE_VARIANT"] = fv
    else: os.environ.pop("TENZZA_FORCE_VARIANT", None)
    b = jst()
    con = tenzza.connect(db, mode="gpu", device={_GPU_DEVICE!r}, require_native=True, read_only=True, cpu_threads=2)
    con.execute(f"SET tenzza_disable_specializations = {{'true' if ds1 else 'false'}}")
    try:
        for name, sql in qs:
            for _rep in range(2):
                got = sorted(con.execute(sql).fetchall(), key=nkey)
                st = tenzza.status(con)
                assert st.get("selected_engine") == "tenzza" and int(st.get("cpu_fallback_executions", 0)) == 0, (name, st)
                e = exp[name]
                assert len(got) == len(e), (name, len(got), len(e))
                for r0, r1 in zip(got, e):
                    assert all(eq(x, y) for x, y in zip(r0, r1)), (name, r0, r1)
    finally:
        con.close()
    a = jst()
    return b, a

a5_b, a5_a = run_batch(a5_qs, None if ds1 else "agg.a5_radix_partitioned")
j3_b, j3_a = run_batch(j3_qs, None if ds1 else "join.j3_radix_partitioned")
ms = M(); assert lib.tenzza_mem_arbitrator_stats({_DEV_ID}, ct.byref(ms)) == 0
print("RESULT_JSON:" + json.dumps(dict(a5_b=a5_b, a5_a=a5_a, j3_b=j3_b, j3_a=j3_a, live=int(ms.u[4]))))
"""
    env = os.environ.copy()
    env["TENZZA_LOCK_ORDER_STRICT"] = "1"
    env["TENZZA_JIT_SYNC_COMPILE"] = "1"
    if disable_spec:
        env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    else:
        env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    env.pop("TENZZA_FORCE_VARIANT", None)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180.0,
    )
    assert proc.returncode == 0, (
        f"TENZZA_LOCK_ORDER_STRICT=1 A5/J3 RadixScatter failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    payload = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            payload = json.loads(line[len("RESULT_JSON:") :])
            break
    assert payload is not None, proc.stdout
    assert payload["live"] == 0, payload
    if not disable_spec:
        assert (payload["a5_a"]["hits"] + payload["a5_a"]["ok"]) > (
            payload["a5_b"]["hits"] + payload["a5_b"]["ok"]
        ), payload
        assert payload["a5_a"]["hits"] > payload["a5_b"]["hits"], payload
        assert (payload["j3_a"]["hits"] + payload["j3_a"]["ok"]) > (
            payload["j3_b"]["hits"] + payload["j3_b"]["ok"]
        ), payload
        assert payload["j3_a"]["hits"] > payload["j3_b"]["hits"], payload
    else:
        assert payload["a5_a"]["hits"] == payload["a5_b"]["hits"] and payload["a5_a"]["enq"] == payload["a5_b"]["enq"]
        assert payload["j3_a"]["hits"] == payload["j3_b"]["hits"] and payload["j3_a"]["enq"] == payload["j3_b"]["enq"]


def test_p1_5_string_pred_ref_stage_ir_c_abi_3vl_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliverable 1 + P0-2 + P1-6: REAL TENZZA_EOP_STRING_PRED_REF StageIR execution via C ABI:
    - Positive 3VL (0=FALSE, 1=TRUE, 2=NULL) parity on tenzza_expr_jit_eval with non-null d_string_preds,
      verifying StageIR compile_succeeded + cache_hits increments vs E3 VM & NumPy oracle.
    - Negative fail-closed tests: null d_string_preds, OOB src0_reg, tenzza_expr_eval_bitmask_sip,
      and tenzza_sort_tiny_alu_topn (P0-2 guard: never dereferences null d_string_preds!)."""
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    lib = _load_engine_lib()
    lib.tenzza_expr_jit_clear_cache()

    gpu = vm.GpuRuntime(lib)
    try:
        n = 4096
        a_vals = ((np.arange(n, dtype=np.int64) * 13) % 100) - 40
        a_valid = (np.arange(n) % 19) != 0
        sp0 = (np.arange(n, dtype=np.uint8) % 3)  # 0=FALSE, 1=TRUE, 2=NULL
        sp1 = ((np.arange(n, dtype=np.uint8) // 3) % 3)  # covers all 9 3VL combinations!
        sp_buf = np.concatenate([sp0, sp1]).astype(np.uint8)  # [num_spreds * n]

        a_col = vm._upload_fixed_col(gpu, a_vals, vm.TENZZA_DTYPE_I64, a_valid)
        d_sp = gpu.upload(sp_buf)

        # Program: CASE WHEN (sp0 AND (a > 0)) OR sp1 THEN a * 3 + 7 ELSE a - 5 END
        prog = vm._build_program(
            [
                vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
                vm._instr(vm.TENZZA_EOP_STRING_PRED_REF, 1, vm.TENZZA_DTYPE_BOOL, src0=0),
                vm._instr(vm.TENZZA_EOP_STRING_PRED_REF, 2, vm.TENZZA_DTYPE_BOOL, src0=1),
                vm._instr(vm.TENZZA_EOP_CONSTANT, 3, vm.TENZZA_DTYPE_I64, imm_i64=0),
                vm._instr(vm.TENZZA_EOP_GREATER_THAN, 4, vm.TENZZA_DTYPE_BOOL, src0=0, src1=3),
                vm._instr(vm.TENZZA_EOP_AND, 5, vm.TENZZA_DTYPE_BOOL, src0=1, src1=4),
                vm._instr(vm.TENZZA_EOP_OR, 6, vm.TENZZA_DTYPE_BOOL, src0=5, src1=2),
                vm._instr(vm.TENZZA_EOP_CONSTANT, 7, vm.TENZZA_DTYPE_I64, imm_i64=3),
                vm._instr(vm.TENZZA_EOP_MULTIPLY, 8, vm.TENZZA_DTYPE_I64, src0=0, src1=7),
                vm._instr(vm.TENZZA_EOP_CONSTANT, 9, vm.TENZZA_DTYPE_I64, imm_i64=7),
                vm._instr(vm.TENZZA_EOP_ADD, 10, vm.TENZZA_DTYPE_I64, src0=8, src1=9),
                vm._instr(vm.TENZZA_EOP_CONSTANT, 11, vm.TENZZA_DTYPE_I64, imm_i64=5),
                vm._instr(vm.TENZZA_EOP_SUBTRACT, 12, vm.TENZZA_DTYPE_I64, src0=0, src1=11),
                vm._instr(vm.TENZZA_EOP_CASE_WHEN, 13, vm.TENZZA_DTYPE_I64, src0=6, src1=10, src2=12),
            ],
            output_reg=13,
            output_dtype=vm.TENZZA_DTYPE_I64,
            num_inputs=1,
        )

        # Compute exact SQL 3VL oracle in NumPy
        # SQL 3VL: 0=FALSE, 1=TRUE, 2=NULL
        a_gt0 = np.where(~a_valid, 2, np.where(a_vals > 0, 1, 0))
        and_3vl = np.where((sp0 == 0) | (a_gt0 == 0), 0, np.where((sp0 == 1) & (a_gt0 == 1), 1, 2))
        cond_3vl = np.where((and_3vl == 1) | (sp1 == 1), 1, np.where((and_3vl == 0) & (sp1 == 0), 0, 2))
        exp_vals = np.where(cond_3vl == 1, a_vals * 3 + 7, a_vals - 5)
        exp_valid = a_valid  # both branches depend only on a_vals

        st0 = _jit_stats(lib)
        dst1, d1, m1 = vm._alloc_fixed_dst(gpu, n, vm.TENZZA_DTYPE_I64, 8)
        rc1 = lib.tenzza_expr_jit_eval(
            ct.byref(prog), ct.byref(a_col), 1, d_sp, 2, 1, ct.byref(dst1), _DEV_ID
        )
        assert rc1 == 0, f"Expected HIT_EXECUTED (0), got {rc1}"
        st1 = _jit_stats(lib)
        assert st1.compile_succeeded > st0.compile_succeeded, (st0.compile_succeeded, st1.compile_succeeded)

        got1 = gpu.download(d1, n, np.int64)
        got1_m = vm._unpack_valid_bits(gpu.download(m1, (n + 63) // 64, np.uint64), n)
        np.testing.assert_array_equal(got1_m, exp_valid)
        np.testing.assert_array_equal(got1[exp_valid], exp_vals[exp_valid])

        # Second call MUST hit cached StageIR module without recompiling
        dst2, d2, m2 = vm._alloc_fixed_dst(gpu, n, vm.TENZZA_DTYPE_I64, 8)
        rc2 = lib.tenzza_expr_jit_eval(
            ct.byref(prog), ct.byref(a_col), 1, d_sp, 2, 1, ct.byref(dst2), _DEV_ID
        )
        assert rc2 == 0
        st2 = _jit_stats(lib)
        assert st2.cache_hits == st1.cache_hits + 1
        assert st2.compile_succeeded == st1.compile_succeeded
        np.testing.assert_array_equal(gpu.download(d2, n, np.int64)[exp_valid], exp_vals[exp_valid])

        # Negative fail-closed #1: null d_string_preds with TENZZA_EOP_STRING_PRED_REF
        st_neg0 = _jit_stats(lib)
        rc_null = lib.tenzza_expr_jit_eval(
            ct.byref(prog), ct.byref(a_col), 1, None, 0, 1, ct.byref(dst2), _DEV_ID
        )
        assert rc_null != 0, f"Null d_string_preds MUST fail closed, got {rc_null}"

        # Negative fail-closed #2: OOB src0_reg (2 >= num_string_preds=2)
        prog_oob = vm._build_program(
            [
                vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
                vm._instr(vm.TENZZA_EOP_STRING_PRED_REF, 1, vm.TENZZA_DTYPE_BOOL, src0=2),
            ],
            output_reg=1,
            output_dtype=vm.TENZZA_DTYPE_BOOL,
            num_inputs=1,
        )
        dst_b, _, _ = vm._alloc_fixed_dst(gpu, n, vm.TENZZA_DTYPE_BOOL, 1)
        rc_oob = lib.tenzza_expr_jit_eval(
            ct.byref(prog_oob), ct.byref(a_col), 1, d_sp, 2, 1, ct.byref(dst_b), _DEV_ID
        )
        assert rc_oob != 0, f"OOB src0_reg MUST fail closed, got {rc_oob}"

        # Negative fail-closed #3: tenzza_expr_eval_bitmask_sip rejects TENZZA_EOP_STRING_PRED_REF (null d_sp)
        prog_bool = vm._build_program(
            [
                vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
                vm._instr(vm.TENZZA_EOP_STRING_PRED_REF, 1, vm.TENZZA_DTYPE_BOOL, src0=0),
            ],
            output_reg=1,
            output_dtype=vm.TENZZA_DTYPE_BOOL,
            num_inputs=1,
        )
        d_bits = gpu.alloc(((n + 63) // 64) * 8)
        pop = ct.c_uint64(0)
        rc_bsip = lib.tenzza_expr_eval_bitmask_sip(
            ct.byref(prog_bool), ct.byref(a_col), 1, n, None, None, 0, d_bits, ct.byref(pop), _DEV_ID
        )
        assert rc_bsip != 0, f"bitmask_sip with STRING_PRED_REF and null d_sp MUST fail closed, got {rc_bsip}"

        # Negative fail-closed #4 (P0-2): tenzza_sort_tiny_alu_topn MUST reject STRING_PRED_REF key expr!
        tbl_topn = _TenzzaTableDesc(num_cols=1, _pad=0, row_count=n, cols=ct.pointer(a_col))
        sk = _TenzzaSortKeySpec(col_idx=0, order_flags=1 | 2)
        sp_plan = _TenzzaSortPlanDesc(num_keys=1, stable_tiebreak=1, has_limit=1, limit_k=10, offset_m=0, keys=ct.pointer(sk))
        prog_arr = (ct.POINTER(vm.TenzzaExprProgramDesc) * 1)(ct.pointer(prog))
        d_rids = gpu.alloc(10 * 4)
        ocnt = ct.c_uint64(0)
        rc_topn = lib.tenzza_sort_tiny_alu_topn(
            ct.byref(tbl_topn), ct.byref(sp_plan), prog_arr, None, d_rids, ct.byref(ocnt), _DEV_ID
        )
        assert rc_topn != 0, f"BlockTopKSink with STRING_PRED_REF MUST fail closed (P0-2), got {rc_topn}"

        st_neg1 = _jit_stats(lib)
        assert st_neg1.compile_succeeded == st_neg0.compile_succeeded
        assert st_neg1.compile_failed == st_neg0.compile_failed
    finally:
        gpu.free_all()
    assert _query_live_bytes(lib) == 0


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_p1_5_string_pred_plus_numeric_sql_parity(
    fusion_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQL string + numeric filter + agg parity on flat short VARCHAR and TZDB dict columns."""
    flat_queries = [
        (
            "flat_like_prefix_num_agg",
            "SELECT g_small, COUNT(*), SUM(v), SUM(a * 2 + b) FROM fact "
            "WHERE s_cat LIKE 'alpha%' AND a > -15 AND b < 80 GROUP BY g_small",
            False,
        ),
        (
            "flat_eq_short_num_agg",
            "SELECT g_small, COUNT(*), SUM(v) FROM fact "
            "WHERE s_short = 'alpha_03' AND a > -20 AND b < 90 GROUP BY g_small",
            False,
        ),
        (
            "flat_in_str_num_agg",
            "SELECT s_cat, COUNT(*), SUM(v) FROM fact "
            "WHERE s_cat IN ('alpha_1', 'beta_2', 'gamma_3') AND a > -10 GROUP BY s_cat",
            False,
        ),
    ]
    dict_queries = [
        (
            "tzdb_dict_like_num_agg",
            "SELECT g_small, COUNT(*), SUM(v), SUM(a * 2 + b) FROM fact "
            "WHERE s_cat LIKE 'beta%' AND a > -15 AND b < 85 GROUP BY g_small",
            False,
        ),
        (
            "tzdb_dict_eq_num_agg",
            "SELECT s_cat, COUNT(*), SUM(v) FROM fact "
            "WHERE (s_cat = 'alpha_0' OR s_cat = 'gamma_1') AND a > -20 GROUP BY s_cat",
            False,
        ),
    ]
    _, fb, fa = _exec_and_verify(fusion_dbs["main"], flat_queries, disable_spec, monkeypatch)
    _, db_b, db_a = _exec_and_verify(
        fusion_dbs["tz_view"], dict_queries, disable_spec, monkeypatch, oracle_db=fusion_dbs["main"]
    )
    if not disable_spec:
        assert (fa.cache_hits + fa.compile_succeeded + db_a.cache_hits + db_a.compile_succeeded) > (
            fb.cache_hits + fb.compile_succeeded + db_b.cache_hits + db_b.compile_succeeded
        )
    else:
        assert fa.cache_hits == fb.cache_hits and db_a.cache_hits == db_b.cache_hits


def test_p1_5_4k_cache_hit_floor_vs_64k_cold_compile_floor_all_4_runners(
    fusion_dbs: dict[str, Path], tmp_path: Path
) -> None:
    """Deliverable 2 + P1-2 + P2-1: Split 4K cache-hit floor vs 64K cold async-compile floor
    verified in an isolated process across ALL 4 runners: AGG_GROUPED, BlockTopK, ExprProject
    (via tenzza_expr_eval_tiny_alu), and ProbeAgg."""
    empty_cache = tmp_path / "isolated_jit_cache"
    empty_cache.mkdir(parents=True, exist_ok=True)
    script = f"""
import ctypes as ct, json, os, sys
from pathlib import Path
for p in ({str(PROJECT_ROOT / "python")!r}, {str(PROJECT_ROOT)!r}):
    if p not in sys.path:
        sys.path.insert(0, p)
import duckdb, numpy as np, tenzza
from tests.c_abi import test_expr_e3_e4_c_api as vm

class S(ct.Structure):
    _fields_ = [("cache_hits", ct.c_uint64), ("cache_misses", ct.c_uint64), ("async_enqueued", ct.c_uint64),
                ("compile_succeeded", ct.c_uint64), ("compile_failed", ct.c_uint64), ("evictions", ct.c_uint64),
                ("resident_modules", ct.c_uint32), ("rtc_available", ct.c_uint32), ("total_compile_us", ct.c_uint64)]

class M(ct.Structure):
    _fields_ = [("u", ct.c_uint64 * 17), ("unified_memory", ct.c_uint8), ("_pad", ct.c_uint8 * 7)]

lib = ct.CDLL({str(_engine_lib_path())!r})
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(S)]; lib.tenzza_expr_jit_stats.restype = ct.c_int32
lib.tenzza_expr_jit_clear_cache.argtypes = []
lib.tenzza_mem_arbitrator_stats.argtypes = [ct.c_int32, ct.POINTER(M)]; lib.tenzza_mem_arbitrator_stats.restype = ct.c_int32
lib.tenzza_expr_eval_tiny_alu.argtypes = [
    ct.POINTER(vm.TenzzaExprProgramDesc), ct.POINTER(vm.TenzzaColumnView), ct.c_uint32,
    ct.c_void_p, ct.POINTER(vm.TenzzaColumnView), ct.c_int32,
]
lib.tenzza_expr_eval_tiny_alu.restype = ct.c_int32

def jst():
    s = S(); assert lib.tenzza_expr_jit_stats(ct.byref(s)) == 0
    return dict(hits=int(s.cache_hits), enq=int(s.async_enqueued), ok=int(s.compile_succeeded))

db = {str(fusion_dbs["main"])!r}
runners = {{
    "agg_grouped": (
        "SELECT g, COUNT(*), SUM(a * 5 + b * 3 - 7) FROM {{tbl}} WHERE a > -5 AND b < 95 GROUP BY g ORDER BY g"
    ),
    "block_topk": (
        "SELECT g, a, b FROM {{tbl}} ORDER BY (a * 7 - b * 3) DESC NULLS LAST, g ASC, b ASC LIMIT 10"
    ),
    "probe_agg": (
        "SELECT d1.g, COUNT(*), SUM(t.a * 2 + d1.w) FROM {{tbl}} t JOIN d1 ON t.g = d1.k1 GROUP BY d1.g ORDER BY d1.g"
    ),
}}

oracle = duckdb.connect(db, read_only=True, config={{"threads": "2"}})
exp = {{
    rname: {{sz: oracle.execute(tpl.format(tbl=f"t_{{sz}}")).fetchall() for sz in ("8k", "70k", "1k")}}
    for rname, tpl in runners.items()
}}
oracle.close()

results = {{}}
con = tenzza.connect(db, mode="gpu", device={_GPU_DEVICE!r}, require_native=True, read_only=True, cpu_threads=2)
con.execute("SET tenzza_disable_specializations = false")
try:
    for rname, tpl in runners.items():
        lib.tenzza_expr_jit_clear_cache()
        os.environ.pop("TENZZA_JIT_SYNC_COMPILE", None)
        s0 = jst()
        g_cold = con.execute(tpl.format(tbl="t_8k")).fetchall()
        s1 = jst()
        assert g_cold == exp[rname]["8k"], (rname, "cold_8k")

        os.environ["TENZZA_JIT_SYNC_COMPILE"] = "1"
        g_70k = con.execute(tpl.format(tbl="t_70k")).fetchall()
        s2 = jst()
        assert g_70k == exp[rname]["70k"], (rname, "warm_70k")

        os.environ.pop("TENZZA_JIT_SYNC_COMPILE", None)
        g_warm = con.execute(tpl.format(tbl="t_8k")).fetchall()
        s3 = jst()
        assert g_warm == exp[rname]["8k"], (rname, "warm_8k")

        g_1k = con.execute(tpl.format(tbl="t_1k")).fetchall()
        s4 = jst()
        assert g_1k == exp[rname]["1k"], (rname, "small_1k")
        results[rname] = dict(s0=s0, s1=s1, s2=s2, s3=s3, s4=s4)
finally:
    con.close()

# Runner #4: ExprProject via tenzza_expr_eval_tiny_alu (TryRunStageExprProject enforce_row_floors=true)
lib.tenzza_expr_jit_clear_cache()
os.environ.pop("TENZZA_JIT_SYNC_COMPILE", None)
gpu = vm.GpuRuntime(lib)
try:
    prog_e = vm._build_program([
        vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 1, vm.TENZZA_DTYPE_I64, imm_i64=13),
        vm._instr(vm.TENZZA_EOP_MULTIPLY, 2, vm.TENZZA_DTYPE_I64, src0=0, src1=1),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 3, vm.TENZZA_DTYPE_I64, imm_i64=9),
        vm._instr(vm.TENZZA_EOP_ADD, 4, vm.TENZZA_DTYPE_I64, src0=2, src1=3),
    ], output_reg=4, output_dtype=vm.TENZZA_DTYPE_I64, num_inputs=1)

    def run_expr_n(n):
        arr = np.arange(n, dtype=np.int64) - 500
        sc = vm._upload_fixed_col(gpu, arr, vm.TENZZA_DTYPE_I64, None)
        dv, dd, _ = vm._alloc_fixed_dst(gpu, n, vm.TENZZA_DTYPE_I64, 8)
        assert lib.tenzza_expr_eval_tiny_alu(ct.byref(prog_e), ct.byref(sc), 1, None, ct.byref(dv), {_DEV_ID}) == 0
        np.testing.assert_array_equal(gpu.download(dd, n, np.int64), arr * 13 + 9)

    s0 = jst(); run_expr_n(8192); s1 = jst()
    os.environ["TENZZA_JIT_SYNC_COMPILE"] = "1"; run_expr_n(70000); s2 = jst()
    os.environ.pop("TENZZA_JIT_SYNC_COMPILE", None); run_expr_n(8192); s3 = jst()
    run_expr_n(1000); s4 = jst()
    results["expr_project"] = dict(s0=s0, s1=s1, s2=s2, s3=s3, s4=s4)
finally:
    gpu.free_all()

ms = M(); assert lib.tenzza_mem_arbitrator_stats({_DEV_ID}, ct.byref(ms)) == 0
print("RESULT_JSON:" + json.dumps(dict(results=results, live=int(ms.u[4]))))
"""
    env = os.environ.copy()
    env["TENZZA_JIT_DISK_CACHE_DIR"] = str(empty_cache)
    env["TENZZA_JIT_SEED_CACHE"] = "0"
    env.pop("TENZZA_JIT_SYNC_COMPILE", None)
    env.pop("TENZZA_E5_FUSED_AGG_MIN_ROWS", None)
    env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    env.pop("TENZZA_FORCE_VARIANT", None)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180.0,
    )
    assert proc.returncode == 0, f"Isolated 4K floor test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            payload = json.loads(line[len("RESULT_JSON:") :])
            break
    assert payload is not None, f"Missing RESULT_JSON:\n{proc.stdout}\n{proc.stderr}"
    assert payload["live"] == 0, f"query_live_bytes != 0: {payload}"
    for rname in ("agg_grouped", "block_topk", "probe_agg", "expr_project"):
        r = payload["results"][rname]
        # 1) Cold 8K (< 64K cold floor) MUST NOT enqueue NVRTC compile
        assert r["s1"]["enq"] == r["s0"]["enq"], f"[{rname}] Cold 8K unexpectedly enqueued: {r}"
        # 2) Warm 70K compiled the StageIR module
        assert (r["s2"]["ok"] + r["s2"]["hits"]) > (r["s1"]["ok"] + r["s1"]["hits"]), f"[{rname}] 70K did not compile: {r}"
        # 3) Warm 8K (>= 4K hit floor) HIT the cached StageIR module
        assert r["s3"]["hits"] > r["s2"]["hits"], f"[{rname}] Warm 8K missed 4K cache-hit floor: {r}"
        # 4) Tiny 1K (< 4K hit floor) MUST NOT hit StageIR
        assert r["s4"]["hits"] == r["s3"]["hits"], f"[{rname}] 1K table unexpectedly hit StageIR: {r}"


def test_p1_gate_perf_1024_tile_agg_and_distinct_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 1 regression: StageIR 1024ULL tile loop parity across 0, 255, 256, 513, 1024, 2050,
    and 8192 rows including COUNT(DISTINCT), 3-agg LaneRefill, and TZDB FIXED_COMP_REF + DELTA_FOR."""
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "0")
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

    db_path = tmp_path / "tile1024.duckdb"
    tz_db = tmp_path / "tile1024_tz.duckdb"
    sizes = (0, 255, 256, 513, 1024, 2050, 8192)
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        for n in sizes:
            con.execute(
                f"""
                CREATE TABLE t_{n} AS SELECT
                    i::BIGINT AS id,
                    (i * 7)::BIGINT AS mono,
                    (i % 17)::INTEGER AS g,
                    CASE WHEN i % 11 = 0 THEN NULL ELSE ((i * 5) % 97)::INTEGER END AS a,
                    CASE WHEN i % 13 = 0 THEN NULL ELSE ((i * 3) % 41)::INTEGER END AS d,
                    CASE WHEN i % 19 = 0 THEN NULL ELSE CAST((i % 250) AS DOUBLE) * 0.5 END AS f
                FROM range({n}) t(i)
                """
            )
    finally:
        con.close()

    # Build TZDB companion copy of t_2050 (monotonic DELTA_FOR `mono` + BP/RLE columns).
    sh = duckdb.connect(str(tz_db), config={"threads": "2"})
    try:
        sh.execute(
            "CREATE TABLE t_2050 (id BIGINT, mono BIGINT, g INTEGER, a INTEGER, d INTEGER, f DOUBLE); CHECKPOINT;"
        )
    finally:
        sh.close()
    exp_con = tenzza.connect(str(db_path), mode="auto", device=_GPU_DEVICE, read_only=True, cpu_threads=2)
    try:
        exp_con.execute(
            f"COPY (SELECT id, mono, g, a, d, f FROM t_2050) TO '{tz_db.with_suffix('.tzdb')}' "
            "(FORMAT tenzza, RG_SIZE 16384)"
        )
    finally:
        exp_con.close()

    queries = []
    for n in sizes:
        queries.append(
            (
                f"ung_3agg_refill_{n}",
                f"SELECT COUNT(*), COALESCE(SUM(CAST(a AS BIGINT)), 0), AVG(f) FROM t_{n} WHERE a > 10 AND d <> 5",
                False,
            )
        )
        queries.append(
            (
                f"ung_distinct_{n}",
                f"SELECT COUNT(*), COUNT(DISTINCT d), SUM(CAST(a AS BIGINT)) FROM t_{n} WHERE g IN (1, 3, 5, 7, 9)",
                False,
            )
        )
        queries.append(
            (
                f"grp_distinct_{n}",
                f"SELECT g, COUNT(*), COUNT(DISTINCT d), SUM(CAST(a AS BIGINT)) FROM t_{n} WHERE a > 5 GROUP BY g",
                False,
            )
        )
    _exec_and_verify(db_path, queries, False, monkeypatch)

    tz_queries = [
        (
            "tz_comp_1024_bp",
            "SELECT COUNT(*), SUM(CAST(a AS BIGINT)), AVG(f) FROM t_2050 WHERE g IN (1, 2, 3, 4) AND a > 5",
            False,
        ),
        (
            "tz_comp_dfor_256",
            "SELECT COUNT(*), SUM(mono), MIN(mono), MAX(mono) FROM t_2050 WHERE mono >= 700 AND a > 0",
            False,
        ),
        (
            "tz_comp_grouped_distinct",
            "SELECT g, COUNT(*), COUNT(DISTINCT d), SUM(mono) FROM t_2050 WHERE g < 12 GROUP BY g",
            False,
        ),
    ]
    _exec_and_verify(tz_db, tz_queries, False, monkeypatch, oracle_db=db_path)
    assert _query_live_bytes() == 0


def test_p1_gate_perf_block_topk_threshold_pruning_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 3 regression: BlockTopKSink CTA worst-threshold pruning parity across >100K rows,
    ASC/DESC, NULLS FIRST/LAST, ties, multi-key, k=1..512, and OFFSET > 0."""
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

    db_path = tmp_path / "topk_120k.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE tk AS SELECT
                i::BIGINT AS id,
                CASE WHEN i % 251 = 0 THEN NULL ELSE ((i * 2654435761) % 50000)::BIGINT END AS k1,
                CASE WHEN i % 197 = 0 THEN NULL ELSE ((i * 17) % 100)::INTEGER END AS k2,
                ((i * 31) % 1000)::INTEGER AS tie_v
            FROM range(120000) t(i)
            """
        )
    finally:
        con.close()

    queries = [
        ("topk_k1_asc_nf", "SELECT id, k1, k2 FROM tk ORDER BY (k1 + 1) ASC NULLS FIRST, id ASC LIMIT 1", True),
        ("topk_k10_desc_nl", "SELECT id, k1, k2 FROM tk ORDER BY (k1 * 2 - k2) DESC NULLS LAST, id ASC LIMIT 10", True),
        ("topk_k128_off13_ties", "SELECT id, k1, k2, tie_v FROM tk ORDER BY (k2 + 0) ASC NULLS LAST, tie_v DESC NULLS FIRST, id ASC LIMIT 128 OFFSET 13", True),
        ("topk_k512_max", "SELECT id, k1, tie_v FROM tk ORDER BY (k1 + tie_v) DESC NULLS FIRST, id ASC LIMIT 512", True),
        ("topk_k64_off448", "SELECT id, k1, tie_v FROM tk ORDER BY (k1 - tie_v) ASC NULLS LAST, id ASC LIMIT 64 OFFSET 448", True),
    ]
    statuses, _, _ = _exec_and_verify(db_path, queries, False, monkeypatch)
    for name, _, _ in queries:
        toks = _variant_tokens(statuses[name])
        assert any("sort.tiny_alu_topn" in t for t in toks), f"{name} missed BlockTopKSink: {toks}"
    assert _query_live_bytes() == 0


def test_p1_gate_perf_stage_module_cache_capacity_ge_1024(tmp_path: Path) -> None:
    """Fix 2 regression: global StageModuleCache holds >128 distinct modules with 0 evictions."""
    script = f"""
import ctypes as ct, json, os, sys
for p in ({str(PROJECT_ROOT / "python")!r}, {str(PROJECT_ROOT)!r}):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
from tests.c_abi import test_expr_e3_e4_c_api as vm

class S(ct.Structure):
    _fields_ = [("cache_hits", ct.c_uint64), ("cache_misses", ct.c_uint64), ("async_enqueued", ct.c_uint64),
                ("compile_succeeded", ct.c_uint64), ("compile_failed", ct.c_uint64), ("evictions", ct.c_uint64),
                ("resident_modules", ct.c_uint32), ("rtc_available", ct.c_uint32), ("total_compile_us", ct.c_uint64)]

lib = ct.CDLL({str(_engine_lib_path())!r})
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(S)]; lib.tenzza_expr_jit_stats.restype = ct.c_int32
lib.tenzza_expr_jit_clear_cache.argtypes = []
lib.tenzza_expr_jit_eval.argtypes = [
    ct.POINTER(vm.TenzzaExprProgramDesc), ct.POINTER(vm.TenzzaColumnView), ct.c_uint32,
    ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.POINTER(vm.TenzzaColumnView), ct.c_int32,
]
lib.tenzza_expr_jit_eval.restype = ct.c_int32

lib.tenzza_expr_jit_clear_cache()
gpu = vm.GpuRuntime(lib, {_DEV_ID})
try:
    n = 16
    dtypes = [(vm.TENZZA_DTYPE_I32, np.int32, 4), (vm.TENZZA_DTYPE_I64, np.int64, 8),
              (vm.TENZZA_DTYPE_U32, np.uint32, 4), (vm.TENZZA_DTYPE_U64, np.uint64, 8)]
    ops = [vm.TENZZA_EOP_ADD, vm.TENZZA_EOP_SUBTRACT, vm.TENZZA_EOP_MULTIPLY]
    count = 0
    for dt, ndt, w in dtypes:
        arr = np.arange(1000, 1000 + n, dtype=ndt)
        for has_null in (False, True):
            valid = (np.arange(n) % 3 != 0) if has_null else None
            sc = vm._upload_fixed_col(gpu, arr, dt, valid)
            dv, _, _ = vm._alloc_fixed_dst(gpu, n, dt, w)
            for op1 in ops:
                for op2 in ops:
                    for op3 in ops:
                        if count >= 136:
                            break
                        prog = vm._build_program([
                            vm._instr(vm.TENZZA_EOP_COLUMN, 0, dt, src0=0),
                            vm._instr(vm.TENZZA_EOP_CONSTANT, 1, dt, imm_i64=3, imm_u64=3),
                            vm._instr(op1, 2, dt, src0=0, src1=1),
                            vm._instr(vm.TENZZA_EOP_CONSTANT, 3, dt, imm_i64=5, imm_u64=5),
                            vm._instr(op2, 4, dt, src0=2, src1=3),
                            vm._instr(vm.TENZZA_EOP_CONSTANT, 5, dt, imm_i64=7, imm_u64=7),
                            vm._instr(op3, 6, dt, src0=4, src1=5),
                        ], output_reg=6, output_dtype=dt, num_inputs=1)
                        rc = lib.tenzza_expr_jit_eval(ct.byref(prog), ct.byref(sc), 1, None, 0, 1, ct.byref(dv), {_DEV_ID})
                        assert rc == 0, f"eval failed rc={{rc}} at count={{count}}"
                        count += 1
    st = S()
    assert lib.tenzza_expr_jit_stats(ct.byref(st)) == 0
    print("CACHE_JSON:" + json.dumps(dict(resident=int(st.resident_modules), evictions=int(st.evictions), count=count)))
finally:
    gpu.free_all()
"""
    env = os.environ.copy()
    env["TENZZA_JIT_SYNC_COMPILE"] = "1"
    env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=240.0)
    assert proc.returncode == 0, f"Cache capacity test failed:\n{proc.stdout}\n{proc.stderr}"
    payload = None
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("CACHE_JSON:"):
            payload = json.loads(ln[len("CACHE_JSON:") :])
            break
    assert payload is not None, proc.stdout
    assert payload["resident"] >= 136, f"Expected >=136 resident modules (cap>=1024), got {payload}"
    assert payload["evictions"] == 0, f"Unexpected LRU eviction under 136 modules: {payload}"


def test_p1_gate_perf_small_probe_star_join_no_double_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 5 regression: Q91-style small-probe star join (<4096 probe rows after sub-joins)
    reuses already-evaluated probe/build tables with 0 duplicate join executions and exact parity."""
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

    db_path = tmp_path / "q91_style.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE f AS SELECT i::INTEGER AS sk, (i % 500)::INTEGER AS d1k,
                (i % 200)::INTEGER AS d2k, (i % 100)::INTEGER AS d3k, (i % 50)::INTEGER AS d4k,
                (i % 1000)::BIGINT AS amt FROM range(50000) t(i);
            CREATE TABLE dim1 AS SELECT i::INTEGER AS d1k, (i % 10)::INTEGER AS grp1 FROM range(500) t(i) WHERE i < 8;
            CREATE TABLE dim2 AS SELECT i::INTEGER AS d2k, (i % 7)::INTEGER AS grp2 FROM range(200) t(i);
            CREATE TABLE dim3 AS SELECT i::INTEGER AS d3k, (i % 5)::INTEGER AS grp3 FROM range(100) t(i);
            CREATE TABLE dim4 AS SELECT i::INTEGER AS d4k, (i % 4)::INTEGER AS grp4 FROM range(50) t(i);
            """
        )
    finally:
        con.close()

    sql = (
        "SELECT dim3.grp3, dim4.grp4, SUM(f.amt) AS s, COUNT(*) AS c "
        "FROM f JOIN dim1 ON f.d1k = dim1.d1k JOIN dim2 ON f.d2k = dim2.d2k "
        "JOIN dim3 ON f.d3k = dim3.d3k JOIN dim4 ON f.d4k = dim4.d4k "
        "GROUP BY dim3.grp3, dim4.grp4 ORDER BY s DESC, dim3.grp3 ASC"
    )
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    expected = oracle.execute(sql).fetchall()
    oracle.close()

    counts = {}
    for ds1 in (False, True):
        gcon = _open_gpu(db_path, ds1)
        try:
            gcon.execute("SET tenzza_profile = true")
            got = gcon.execute(sql).fetchall()
            prof = json.loads(gcon.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            gcon.execute("SET tenzza_profile = false")
            _assert_rows_eq(got, expected, f"q91_style_ds{int(ds1)}")
            counts[ds1] = sum(1 for n in prof.get("nodes", []) if "JOIN" in n.get("op_name", ""))
        finally:
            gcon.close()
    assert counts[False] <= counts[True], f"Duplicate join execution detected: DS0={counts[False]} > DS1={counts[True]}"
    assert _query_live_bytes() == 0
