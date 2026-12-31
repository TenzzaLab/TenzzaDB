# SPDX-License-Identifier: Apache-2.0
"""Slice P1-5 End-to-End SQL StageIR Fusion Suite vs DuckDB 1.3.0 (DS=0 & DS=1).

Verifies all 5 P1-5 deliverables end-to-end from SQL:
1. Star/chain join-agg (1-dim INNER/LEFT+COALESCE/SEMI/ANTI, 3-dim chain, 6-dim star)
   routed to StageIR ProbeBrick (`join.partitioned_zeromat`).
2. `FUSION_SCAN_EXPR_TOPN` -> `BlockTopKSink` (`sort.tiny_alu_topn`) with 1 cached PTX
   reused across distinct `LIMIT`/`OFFSET` values.
3. High-NDV A5 grouped agg & J3 partitioned join exercising internal `RadixScatterSink`.
4. String + numeric filter + agg (`LIKE 'prefix%'`, `=`, `IN`) on flat short strings and
   dict-encoded TZDB columns exercising `allow_string_preds = true`.
5. Split 4K cache-hit execution floor (`8,192` rows hits warm StageIR module without cold
   enqueueing, `1,000` rows stays below 4K floor with exact parity).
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
import time
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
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
    try:
        from tenzza._probe import detect_gpu_device, find_engine_library

        return detect_gpu_device() if find_engine_library() is not None else None
    except Exception:
        return None


_GPU_DEVICE = _detect_gpu_device()
_DEV_ID = int(_GPU_DEVICE.split(":")[1]) if _GPU_DEVICE and ":" in _GPU_DEVICE else 0
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="P1-5 SQL StageIR fusion suite requires a built native engine and GPU device",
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
        return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)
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
    base = tmp_path_factory.mktemp("p1_5_sql_fusion")
    main_db = base / "p1_5_main.duckdb"
    tz_view_db = base / "p1_5_tz_view.duckdb"
    tz_file = tz_view_db.with_suffix(".tzdb")
    con = duckdb.connect(str(main_db), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE fact AS SELECT
                i::BIGINT AS id,
                (i % 64)::INTEGER AS k1,
                (i % 128)::INTEGER AS k1_sparse,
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
                (i % 11)::INTEGER AS g,
                ((i % 90) - 20)::INTEGER AS a,
                ((i * 5) % 100)::INTEGER AS b,
                (((i * 13) % 500) - 200)::BIGINT AS v
            FROM range(70000) t(i);

            CREATE TABLE j3_build AS SELECT
                (i * 2)::BIGINT AS k, (i % 1000)::BIGINT AS w
            FROM range(70000) t(i);
            CREATE TABLE j3_probe AS SELECT
                ((i * 3) % 140000)::BIGINT AS k, (i % 500)::BIGINT AS v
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
            f"COPY (SELECT id, g_small, a, b, v, s_cat FROM fact) TO '{tz_file}' (FORMAT tenzza, RG_SIZE 16384)"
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
    """Deliverable 5: 1-dim INNER/LEFT+COALESCE/SEMI/ANTI + 3-dim chain + 6-dim star -> StageIR ProbeBrick."""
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
            "join_6dim_star",
            "SELECT d1.g, d6.g, COUNT(*), SUM(f.v + d1.w + d2.w + d3.w + d4.w + d5.w + d6.w) "
            "FROM fact f JOIN d1 ON f.k1 = d1.k1 JOIN d2 ON f.k2 = d2.k2 JOIN d3 ON f.k3 = d3.k3 "
            "JOIN d4 ON f.k4 = d4.k4 JOIN d5 ON f.k5 = d5.k5 JOIN d6 ON f.k6 = d6.k6 "
            "GROUP BY d1.g, d6.g",
            False,
        ),
    ]
    statuses, before, after = _exec_and_verify(fusion_dbs["main"], queries, disable_spec, monkeypatch)
    if not disable_spec:
        for name in ("join_1dim_inner", "join_1dim_left_coalesce", "join_3dim_chain", "join_3dim_left_chain", "join_6dim_star"):
            toks = _variant_tokens(statuses[name])
            assert any("join.partitioned_zeromat" in t for t in toks), f"{name} missed ProbeBrick: {toks}"
        assert (after.cache_hits + after.compile_succeeded) > (before.cache_hits + before.compile_succeeded)
    else:
        assert after.cache_hits == before.cache_hits and after.async_enqueued == before.async_enqueued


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
        # Distinct LIMIT/OFFSET MUST reuse the exact same compiled BlockTopKSink PTX without recompiling!
        assert after_b.compile_succeeded == before_b.compile_succeeded
        assert after_b.cache_hits > before_b.cache_hits
    else:
        assert after_a.cache_hits == before_a.cache_hits
        assert after_b.cache_hits == before_b.cache_hits
    assert _query_live_bytes(lib) == 0


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_p1_5_radix_scatter_sink_a5_and_j3(
    fusion_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliverable 3: Internal StageIR RadixScatterSink in A5 high-NDV agg & J3 partitioned join."""
    a5_sql = "SELECT hi_k, COUNT(*), COUNT(DISTINCT a), SUM(v) FROM hi_ndv GROUP BY hi_k"
    j3_sql = "SELECT COUNT(*), SUM(a.v + b.w) FROM j3_probe a JOIN j3_build b ON a.k = b.k"
    _, a5_b, a5_a = _exec_and_verify(
        fusion_dbs["main"],
        [("a5_hi_ndv_1", a5_sql, False), ("a5_hi_ndv_2", a5_sql, False)],
        disable_spec,
        monkeypatch,
        force_variant=None if disable_spec else "agg.a5_radix_partitioned",
    )
    _, j3_b, j3_a = _exec_and_verify(
        fusion_dbs["main"],
        [("j3_part_1", j3_sql, False), ("j3_part_2", j3_sql, False)],
        disable_spec,
        monkeypatch,
        force_variant=None if disable_spec else "join.j3_radix_partitioned",
    )
    if not disable_spec:
        assert (a5_a.cache_hits + a5_a.compile_succeeded) > (a5_b.cache_hits + a5_b.compile_succeeded)
        assert (j3_a.cache_hits + j3_a.compile_succeeded) > (j3_b.cache_hits + j3_b.compile_succeeded)
        assert j3_a.cache_hits > j3_b.cache_hits
    else:
        assert a5_a.cache_hits == a5_b.cache_hits and j3_a.cache_hits == j3_b.cache_hits


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_p1_5_string_pred_plus_numeric_stage_fusion(
    fusion_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliverable 1: allow_string_preds=true for flat short VARCHAR & dict TZDB string + numeric agg."""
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


def test_p1_5_4k_cache_hit_floor_vs_64k_cold_compile_floor(
    fusion_dbs: dict[str, Path], tmp_path: Path
) -> None:
    """Deliverable 2: Split 4K cache-hit floor from 64K cold async-compile floor in an isolated process."""
    empty_cache = tmp_path / "isolated_jit_cache"
    empty_cache.mkdir(parents=True, exist_ok=True)
    script = f"""
import ctypes as ct, json, os, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_ROOT / "python")!r})
import duckdb, tenzza

class S(ct.Structure):
    _fields_ = [("cache_hits", ct.c_uint64), ("cache_misses", ct.c_uint64), ("async_enqueued", ct.c_uint64),
                ("compile_succeeded", ct.c_uint64), ("compile_failed", ct.c_uint64), ("evictions", ct.c_uint64),
                ("resident_modules", ct.c_uint32), ("rtc_available", ct.c_uint32), ("total_compile_us", ct.c_uint64)]

class M(ct.Structure):
    _fields_ = [("u", ct.c_uint64 * 17), ("unified_memory", ct.c_uint8), ("_pad", ct.c_uint8 * 7)]

lib = ct.CDLL({str(_engine_lib_path())!r})
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(S)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
lib.tenzza_expr_jit_clear_cache.argtypes = []
lib.tenzza_mem_arbitrator_stats.argtypes = [ct.c_int32, ct.POINTER(M)]
lib.tenzza_mem_arbitrator_stats.restype = ct.c_int32

def jst():
    s = S(); assert lib.tenzza_expr_jit_stats(ct.byref(s)) == 0
    return dict(hits=int(s.cache_hits), enq=int(s.async_enqueued), ok=int(s.compile_succeeded))

db = {str(fusion_dbs["main"])!r}
q_tpl = "SELECT g, COUNT(*), SUM(a * 5 + b * 3 - 7) FROM {{tbl}} WHERE a > -5 AND b < 95 GROUP BY g ORDER BY g"
oracle = duckdb.connect(db, read_only=True, config={{"threads": "2"}})
exp_8k = oracle.execute(q_tpl.format(tbl="t_8k")).fetchall()
exp_70k = oracle.execute(q_tpl.format(tbl="t_70k")).fetchall()
exp_1k = oracle.execute(q_tpl.format(tbl="t_1k")).fetchall()
oracle.close()

lib.tenzza_expr_jit_clear_cache()
con = tenzza.connect(db, mode="gpu", device={_GPU_DEVICE!r}, require_native=True, read_only=True, cpu_threads=2)
con.execute("SET tenzza_disable_specializations = false")

# 1) Cold 8,192-row query (< 65,536 cold floor) must NOT enqueue async NVRTC compile, yet return exact rows.
s0 = jst()
got_8k_cold = con.execute(q_tpl.format(tbl="t_8k")).fetchall()
s1 = jst()
assert got_8k_cold == exp_8k, f"cold 8k mismatch"

# 2) Warm up exact same StageIR kernel on 70,000-row table (>= 65,536) synchronously.
os.environ["TENZZA_JIT_SYNC_COMPILE"] = "1"
got_70k = con.execute(q_tpl.format(tbl="t_70k")).fetchall()
s2 = jst()
assert got_70k == exp_70k, f"warm 70k mismatch"

# 3) Re-run 8,192-row query (>= 4,096 cache-hit floor) with sync compile OFF -> MUST hit cached StageIR!
os.environ.pop("TENZZA_JIT_SYNC_COMPILE", None)
got_8k_warm = con.execute(q_tpl.format(tbl="t_8k")).fetchall()
s3 = jst()
assert got_8k_warm == exp_8k, f"warm 8k mismatch"

# 4) Run 1,000-row query (< 4,096 cache-hit floor) -> exact parity, MUST NOT hit StageIR!
got_1k = con.execute(q_tpl.format(tbl="t_1k")).fetchall()
s4 = jst()
assert got_1k == exp_1k, f"small 1k mismatch"

con.close()
ms = M(); assert lib.tenzza_mem_arbitrator_stats({_DEV_ID}, ct.byref(ms)) == 0
print("RESULT_JSON:" + json.dumps(dict(s0=s0, s1=s1, s2=s2, s3=s3, s4=s4, live=int(ms.u[4]))))
"""
    env = os.environ.copy()
    env["TENZZA_JIT_CACHE_DIR"] = str(empty_cache)
    env["TENZZA_JIT_DISABLE_SEED_CACHE"] = "1"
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
        timeout=120.0,
    )
    assert proc.returncode == 0, f"Isolated 4K floor test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            payload = json.loads(line[len("RESULT_JSON:") :])
            break
    assert payload is not None, f"Missing RESULT_JSON:\n{proc.stdout}\n{proc.stderr}"
    assert payload["live"] == 0, f"query_live_bytes != 0: {payload}"
    # Cold 8K did not enqueue compile:
    assert payload["s1"]["enq"] == payload["s0"]["enq"], f"Cold 8K unexpectedly enqueued: {payload}"
    # 70K warmup compiled the StageIR module:
    assert (payload["s2"]["ok"] + payload["s2"]["hits"]) > (payload["s1"]["ok"] + payload["s1"]["hits"]), payload
    # Warm 8K (>= 4K floor) HIT cached StageIR module!
    assert payload["s3"]["hits"] > payload["s2"]["hits"], f"Warm 8K missed 4K cache-hit floor: {payload}"
    # Tiny 1K (< 4K floor) stayed below 4K floor!
    assert payload["s4"]["hits"] == payload["s3"]["hits"], f"1K table unexpectedly hit StageIR: {payload}"
