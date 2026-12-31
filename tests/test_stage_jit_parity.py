# SPDX-License-Identifier: Apache-2.0
"""Phase 1-3 StageIR GPU Parity Suite vs DuckDB 1.3.0 (DS=0 & DS=1).

Covers: EXPR_PROJECT (CSE, NULLs, DECIMAL/I128, ROUND, checked overflow),
FILTER_BITMASK + IN/NOT IN (>8 literals, negatives, NULLs) + SIP Bloom,
A0 ungrouped multi-agg (>8 batching, empty, all-NULL, SUM/AVG/MIN/MAX/COUNT/STDDEV),
Grouped DirectArray/SMEM/Global (1..8 keys, per-agg FILTER, DictCodeU32, -0.0/+0.0, d_overflow_flag),
BlockTopK (K+M<=512, <=4 keys, ASC/DESC, NULLS FIRST/LAST, NaN>+Inf, -0.0==+0.0 tiebreak),
and cold seed 0-ms hit + async non-blocking fallback + rapid exit (0 evictions, query_live_bytes==0).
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

N_ROWS = 40_960  # Exceeds kLiveSipMinRows (32,768) & E5 min-rows threshold.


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
    reason="StageIR GPU parity suite requires a built native engine and GPU device",
)


class _MemArbStats(ct.Structure):
    _fields_ = [("u", ct.c_uint64 * 17), ("unified_memory", ct.c_uint8), ("_pad", ct.c_uint8 * 7)]


def _engine_lib_path() -> Path:
    env_lib = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if env_lib:
        return Path(env_lib).expanduser().resolve()
    name = "libtenzza_engine.dylib" if sys.platform == "darwin" else "libtenzza_engine.so"
    return PROJECT_ROOT / "engine" / "build" / name


def _query_live_bytes(device_id: int = _DEV_ID) -> int:
    lib = ct.CDLL(str(_engine_lib_path()))
    fn = lib.tenzza_mem_arbitrator_stats
    fn.argtypes = [ct.c_int32, ct.POINTER(_MemArbStats)]
    fn.restype = ct.c_int32
    st = _MemArbStats()
    assert fn(device_id, ct.byref(st)) == 0
    return int(st.u[4])  # query_live_bytes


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


def _assert_rows_eq(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: len {len(actual)} != {len(expected)}"
    for i, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {i} width {len(ar)} != {len(er)}"
        for c, (av, ev) in enumerate(zip(ar, er)):
            assert _val_eq(av, ev), f"{ctx}: row {i} col {c}: actual={av!r} != expected={ev!r}"


def _norm_sort_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(
        (0, 0, "") if v is None
        else ((2, 0, "nan") if isinstance(v, float) and math.isnan(v)
              else ((1, 0.0 if v == 0.0 else v, "") if isinstance(v, float) else (1, v, "")))
        for v in row
    )


@pytest.fixture(scope="module")
def parity_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("stage_jit_parity")
    main_db, tz_view_db = base / "stage_parity.duckdb", base / "stage_tz_view.duckdb"
    tz_file = tz_view_db.with_suffix(".tzdb")
    con = duckdb.connect(str(main_db), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE stage_t AS SELECT
                i::BIGINT AS id, (i % 16)::TINYINT AS tiny_k,
                (i % 7)::INTEGER AS k1, (i % 5)::INTEGER AS k2, (i % 3)::INTEGER AS k3,
                (i % 2)::INTEGER AS k4, ((i // 3) % 3)::INTEGER AS k5, ((i // 5) % 2)::INTEGER AS k6,
                ((i // 7) % 2)::INTEGER AS k7, ((i // 11) % 2)::INTEGER AS k8,
                (i % 1200)::INTEGER AS g_hi, (i % 5000)::BIGINT AS join_k,
                CASE WHEN i % 23 = 0 THEN NULL ELSE ((i % 100) - 45)::INTEGER END AS neg_k,
                CASE WHEN i % 19 = 0 THEN NULL ELSE ((i % 120) - 30)::INTEGER END AS a,
                CASE WHEN i % 29 = 0 THEN NULL ELSE ((i * 7) % 100)::INTEGER END AS b,
                CASE WHEN i % 31 = 0 THEN NULL ELSE ((i * 13) % 60)::INTEGER END AS c,
                CASE WHEN i % 17 = 0 THEN NULL ELSE (((i * 11) % 1000) - 400)::BIGINT END AS val,
                CASE WHEN i % 23 = 0 THEN NULL ELSE (((i % 200) - 100) * 0.375)::DOUBLE END AS fval,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i % 500) - 250) * 1.25 AS DECIMAL(18, 2)) END AS dec18,
                CASE WHEN i % 17 = 0 THEN NULL ELSE CAST(((i % 400) - 200) * 123456.7891 AS DECIMAL(28, 4)) END AS dec28,
                CASE WHEN i % 400 = 0 THEN CAST('NaN' AS DOUBLE) WHEN i % 400 = 1 THEN CAST('+inf' AS DOUBLE)
                     WHEN i % 400 = 2 THEN CAST('-inf' AS DOUBLE) WHEN i % 400 = 3 THEN CAST('-0.0' AS DOUBLE)
                     WHEN i % 400 = 4 THEN CAST('0.0' AS DOUBLE) WHEN i % 400 = 5 THEN NULL
                     ELSE CAST(((i % 25) - 12) * 0.5 AS DOUBLE) END AS fkey_special,
                CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END AS sz_f64,
                CASE WHEN i % 41 = 0 THEN NULL ELSE 'cat_' || (i % 24)::VARCHAR END AS dict_cat,
                CAST(NULL AS BIGINT) AS all_null_i64, CAST(NULL AS DOUBLE) AS all_null_f64
            FROM range({N_ROWS}) t(i);
            CREATE TABLE dim_t AS SELECT i::BIGINT AS k, (i % 10 = 0)::INTEGER AS flag, (i * 3)::BIGINT AS w FROM range(5000) t(i);
            CREATE TABLE empty_t AS SELECT * FROM stage_t WHERE 1 = 0;
            CREATE TABLE ovf_expr_t AS
                SELECT i::BIGINT AS id, CASE WHEN i = 10 THEN 9223372036854775807::BIGINT ELSE i::BIGINT END AS big_i64
                FROM range(2048) t(i);
            CREATE TABLE ovf_agg_t AS
                SELECT (i % 4)::INTEGER AS g, CAST('90000000000000000000000000000000000000' AS DECIMAL(38, 0)) AS big_d38
                FROM range(2048) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    sh = duckdb.connect(str(tz_view_db), config={"threads": "2"})
    try:
        sh.execute("CREATE TABLE stage_t (id BIGINT, tiny_k TINYINT, dict_cat VARCHAR, a INTEGER, val BIGINT); CHECKPOINT;")
    finally:
        sh.close()
    exp_con = tenzza.connect(str(main_db), mode="auto", device=_GPU_DEVICE, read_only=True, cpu_threads=2)
    try:
        exp_con.execute(
            f"COPY (SELECT id, tiny_k, dict_cat, a, val FROM stage_t) TO '{tz_file}' (FORMAT tenzza, RG_SIZE 16384)"
        )
    finally:
        exp_con.close()
    return {"main": main_db, "tz_view": tz_view_db}


def _open_gpu(db_path: Path, disable_spec: bool):
    con = tenzza.connect(
        str(db_path), mode="gpu", device=_GPU_DEVICE, require_native=True, read_only=True, cpu_threads=2
    )
    con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
    return con


def _run_parity_batch(
    gpu_db_path: Path,
    queries: list[tuple[str, str, bool]],
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
    oracle_db_path: Path | None = None,
) -> None:
    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "500")
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    oracle = duckdb.connect(str(oracle_db_path or gpu_db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
    finally:
        oracle.close()

    con = _open_gpu(gpu_db_path, disable_spec)
    try:
        ev0 = int(tenzza.storage_stats(con).get("eviction_count", 0))
        for name, sql, ordered in queries:
            got = con.execute(sql).fetchall()
            st = tenzza.status(con)
            assert st.get("selected_engine") == "tenzza", f"[DS={int(disable_spec)}] {name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
            ev1 = int(tenzza.storage_stats(con).get("eviction_count", 0))
            assert ev1 == ev0, f"[DS={int(disable_spec)}] {name}: eviction {ev0} -> {ev1}"
            act = got if ordered else sorted(got, key=_norm_sort_key)
            exp = expected[name] if ordered else sorted(expected[name], key=_norm_sort_key)
            _assert_rows_eq(act, exp, f"[DS={int(disable_spec)}] {name}")
    finally:
        con.close()
    assert _query_live_bytes() == 0, f"[DS={int(disable_spec)}] query_live_bytes != 0 after close"


def _assert_overflow_parity(db_path: Path, sql: str, disable_spec: bool) -> None:
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        with pytest.raises(duckdb.OutOfRangeException):
            oracle.execute(sql).fetchall()
    finally:
        oracle.close()
    con = _open_gpu(db_path, disable_spec)
    try:
        with pytest.raises(duckdb.OutOfRangeException):
            con.execute(sql).fetchall()
    finally:
        con.close()
    assert _query_live_bytes() == 0


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_stage_expr_project_and_checked_overflow_parity(
    parity_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1. EXPR_PROJECT: CSE, NULL propagation, DECIMAL/I128, ROUND, and checked overflow."""
    queries = [
        ("expr_cse_null_round_dec",
         "SELECT id, "
         "((a * 3 + b) * (a * 3 + b)) + CASE WHEN c > 15 THEN (a * 3 + b) ELSE COALESCE(a, -7) END, "
         "NULLIF(a, 0) + COALESCE(b, 11), (a IS DISTINCT FROM b), (dec18 * 2 + dec18), "
         "(dec28 + dec28 - CAST(10.5000 AS DECIMAL(28, 4))), ROUND(dec18, 1), ROUND(fval, 2), ROUND(fval, -1) "
         "FROM stage_t WHERE id < 1024 ORDER BY id", True),
    ]
    _run_parity_batch(parity_dbs["main"], queries, disable_spec, monkeypatch)
    _assert_overflow_parity(parity_dbs["main"], "SELECT id, big_i64 + 1 FROM ovf_expr_t", disable_spec)


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_stage_filter_in_bitset_and_sip_bloom_parity(
    parity_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2. FILTER_BITMASK + IN/NOT IN (>8 literals, negatives, NULLs) + SIP Bloom."""
    queries = [
        ("filter_multi_clause",
         "SELECT id, a, b FROM stage_t WHERE a > 10 AND b < 80 AND (c >= 12 OR a >= 50) AND k1 = 3 ORDER BY id", True),
        ("filter_in_gt8_neg_nulls",
         "SELECT id, neg_k FROM stage_t WHERE neg_k IN (-40, -25, -13, -7, -2, 0, 3, 9, 17, 29, 41) AND k2 = 1 ORDER BY id", True),
        ("filter_not_in_gt8_neg_nulls",
         "SELECT COUNT(*), SUM(val) FROM stage_t WHERE neg_k NOT IN (-40, -25, -13, -7, -2, 0, 3, 9, 17, 29, 41)", False),
        ("filter_in_with_null",
         "SELECT COUNT(*), SUM(val) FROM stage_t WHERE neg_k IN (-40, -13, -2, 0, 3, 9, 17, 29, 41, NULL)", False),
        ("filter_not_in_with_null_empty",
         "SELECT COUNT(*) FROM stage_t WHERE neg_k NOT IN (-40, -13, -2, 0, 3, 9, 17, 29, 41, NULL)", False),
        ("sip_bloom_join_filter_agg",
         "SELECT COUNT(*), SUM(f.val), SUM(f.a * 2 + f.b) FROM stage_t f JOIN dim_t d ON f.join_k = d.k "
         "WHERE d.flag = 1 AND f.a > -10 AND f.b < 75", False),
    ]
    _run_parity_batch(parity_dbs["main"], queries, disable_spec, monkeypatch)


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_stage_a0_ungrouped_multi_agg_parity(
    parity_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3. A0 ungrouped multi-agg (>8 batching, empty table, all-NULL, SUM/AVG/MIN/MAX/COUNT/STDDEV)."""
    agg12 = (
        "COUNT(*), COUNT(a), SUM(a), SUM(val), AVG(a), AVG(fval), "
        "MIN(a), MAX(a), MIN(fval), MAX(fval), STDDEV_SAMP(fval), STDDEV_POP(a)"
    )
    queries = [
        ("a0_12aggs_filtered", f"SELECT {agg12} FROM stage_t WHERE a > -20 AND b < 85", False),
        ("a0_empty_table", f"SELECT {agg12} FROM empty_t", False),
        ("a0_filtered_empty", f"SELECT {agg12} FROM stage_t WHERE id < 0", False),
        ("a0_all_null_cols",
         "SELECT COUNT(*), COUNT(all_null_i64), SUM(all_null_i64), AVG(all_null_i64), "
         "MIN(all_null_i64), MAX(all_null_i64), STDDEV_SAMP(all_null_f64), STDDEV_POP(all_null_f64) FROM stage_t", False),
    ]
    _run_parity_batch(parity_dbs["main"], queries, disable_spec, monkeypatch)


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_stage_grouped_agg_modes_and_overflow_parity(
    parity_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4. Grouped DirectArray/SMEM/Global (1..8 keys), per-agg FILTER, DictCodeU32, -0.0/+0.0, d_overflow_flag."""
    queries = [
        ("grp_direct_tinyint",
         "SELECT tiny_k, COUNT(*), SUM(val), AVG(fval), MIN(a), MAX(b) FROM stage_t WHERE a > -25 GROUP BY tiny_k", False),
        ("grp_smem_2key",
         "SELECT k1, k2, COUNT(*), SUM(a * 2 + b), AVG(val), MIN(val), MAX(val) FROM stage_t WHERE b < 80 GROUP BY k1, k2", False),
        ("grp_smem_8key",
         "SELECT k1, k2, k3, k4, k5, k6, k7, k8, COUNT(*), SUM(val), MIN(a), MAX(b) "
         "FROM stage_t WHERE a IS NOT NULL GROUP BY 1, 2, 3, 4, 5, 6, 7, 8", False),
        ("grp_global_per_agg_filter_and_batch",
         "SELECT g_hi, COUNT(*), COUNT(*) FILTER (WHERE a > 0), SUM(val) FILTER (WHERE b < 45), "
         "AVG(fval) FILTER (WHERE c >= 10), MIN(a) FILTER (WHERE c < 30), MAX(b) FILTER (WHERE a > -10), "
         "SUM(a), SUM(b), MIN(val), MAX(val) FROM stage_t GROUP BY g_hi", False),
        ("grp_float_neg0_nan_null_norm",
         "SELECT fkey_special, COUNT(*), SUM(val), MIN(id) FROM stage_t GROUP BY fkey_special", False),
    ]
    _run_parity_batch(parity_dbs["main"], queries, disable_spec, monkeypatch)
    tz_queries = [
        ("grp_dict_code_u32_tzdb",
         "SELECT dict_cat, COUNT(*), SUM(val), MIN(a), MAX(a) FROM stage_t WHERE a > -20 GROUP BY dict_cat", False),
    ]
    _run_parity_batch(parity_dbs["tz_view"], tz_queries, disable_spec, monkeypatch, oracle_db_path=parity_dbs["main"])
    _assert_overflow_parity(parity_dbs["main"], "SELECT g, SUM(big_d38) FROM ovf_agg_t GROUP BY g", disable_spec)


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_stage_block_topk_total_order_parity(
    parity_dbs: dict[str, Path], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5. BlockTopK: K+M<=512, <=4 fixed keys, ASC/DESC, NULLS FIRST/LAST, NaN>+Inf, -0.0==+0.0 tiebreak."""
    queries = [
        ("topk_4key_asc_nulls_first",
         "SELECT id, fkey_special, k1, k2 FROM stage_t "
         "ORDER BY fkey_special ASC NULLS FIRST, k1 DESC NULLS LAST, k2 ASC NULLS LAST, id ASC LIMIT 32 OFFSET 16", True),
        ("topk_nan_gt_inf_desc_nulls_last",
         "SELECT id, fkey_special, k1 FROM stage_t "
         "ORDER BY fkey_special DESC NULLS LAST, k1 ASC NULLS FIRST, id ASC LIMIT 48 OFFSET 8", True),
        ("topk_bound_km_512",
         "SELECT id, val, a FROM stage_t ORDER BY val DESC NULLS LAST, id ASC LIMIT 128 OFFSET 384", True),
        ("topk_neg0_eq_pos0_tiebreak_asc",
         "SELECT id, sz_f64 FROM stage_t WHERE id < 2048 ORDER BY sz_f64 ASC, id ASC LIMIT 30", True),
        ("topk_neg0_eq_pos0_tiebreak_desc",
         "SELECT id, sz_f64 FROM stage_t WHERE id < 2048 ORDER BY sz_f64 DESC, id ASC LIMIT 30", True),
    ]
    _run_parity_batch(parity_dbs["main"], queries, disable_spec, monkeypatch)


def test_stage_seed_0ms_async_fallback_and_rapid_exit_stability(
    parity_dbs: dict[str, Path], tmp_path: Path
) -> None:
    """6. Cold seed 0-ms compile hit + async non-blocking miss fallback + rapid exit (0 evictions, 0 live)."""
    prewarm_bin = PROJECT_ROOT / "engine" / "build" / "tenzza_jit_prewarm"
    if not prewarm_bin.is_file():
        pytest.skip(f"Missing {prewarm_bin}")

    seed_dir, user_seed_dir, user_async_dir = tmp_path / "seed", tmp_path / "user_seed", tmp_path / "user_async"
    user_seed_dir.mkdir()
    user_async_dir.mkdir()
    pw = subprocess.run(
        [str(prewarm_bin), "--arch", "auto", "--out-dir", str(seed_dir), "--jobs", "4"],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert pw.returncode == 0, f"prewarm failed: {pw.stderr}\n{pw.stdout}"

    db_path = parity_dbs["main"]
    seed_sqls = [
        "SELECT id FROM stage_t WHERE g_hi >= 10 AND g_hi < 50 ORDER BY id",
        "SELECT COUNT(*) FROM stage_t WHERE g_hi > 20",
    ]
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        seed_expected = [oracle.execute(q).fetchall() for q in seed_sqls]
    finally:
        oracle.close()

    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = f"{PROJECT_ROOT / 'python'}:{PROJECT_ROOT}"
    base_env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
    base_env["TENZZA_ENGINE_LIBRARY"] = str(_engine_lib_path())
    for k in ("TENZZA_DISABLE_SPECIALIZATIONS", "TENZZA_JIT_SYNC_COMPILE", "TENZZA_E5_SYNC_COMPILE",
              "TENZZA_JIT_SYNC", "TENZZA_FORCE_VARIANT", "TENZZA_JIT_SEED_DIR", "TENZZA_JIT_DISK_CACHE_DIR"):
        base_env.pop(k, None)

    seed_code = r"""
import ctypes as ct, json, os, sys, tenzza
class JitSt(ct.Structure):
    _fields_ = [("h", ct.c_uint64), ("m", ct.c_uint64), ("e", ct.c_uint64), ("ok", ct.c_uint64),
                ("fl", ct.c_uint64), ("ev", ct.c_uint64), ("r", ct.c_uint32), ("a", ct.c_uint32), ("us", ct.c_uint64)]
class ArbSt(ct.Structure):
    _fields_ = [("u", ct.c_uint64 * 17), ("um", ct.c_uint8), ("p", ct.c_uint8 * 7)]
lib = ct.CDLL(os.environ["TENZZA_ENGINE_LIBRARY"])
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(JitSt)]
lib.tenzza_mem_arbitrator_stats.argtypes = [ct.c_int32, ct.POINTER(ArbSt)]
con = tenzza.connect(sys.argv[1], mode="gpu", device=sys.argv[2], read_only=True, require_native=True, cpu_threads=2)
res = [con.execute(q).fetchall() for q in json.loads(sys.argv[3])]
st, ev = tenzza.status(con), int(tenzza.storage_stats(con).get("eviction_count", 0))
con.close()
js, arb = JitSt(), ArbSt()
assert lib.tenzza_expr_jit_stats(ct.byref(js)) == 0
assert lib.tenzza_mem_arbitrator_stats(int(sys.argv[2].split(":")[1]), ct.byref(arb)) == 0
print("JSON:" + json.dumps({"res": res, "fb": int(st["cpu_fallback_executions"]), "ev": ev,
    "hits": js.h, "ok": js.ok, "us": js.us, "live": arb.u[4]}))
"""
    env_seed = {**base_env, "TENZZA_JIT_DISK_CACHE": "1", "TENZZA_JIT_SEED_CACHE": "1",
                "TENZZA_JIT_DISK_CACHE_DIR": str(user_seed_dir), "TENZZA_JIT_SEED_DIR": str(seed_dir),
                "TENZZA_E5_FUSED_AGG_MIN_ROWS": "500"}
    p_seed = subprocess.run(
        [sys.executable, "-c", seed_code, str(db_path), _GPU_DEVICE, json.dumps(seed_sqls)],
        env=env_seed, capture_output=True, text=True, timeout=60, check=False,
    )
    assert p_seed.returncode == 0, f"seed subproc failed: {p_seed.stderr}\n{p_seed.stdout}"
    data = json.loads(next(ln[5:] for ln in reversed(p_seed.stdout.splitlines()) if ln.startswith("JSON:")))
    assert data["fb"] == 0 and data["ev"] == 0 and data["live"] == 0, data
    assert data["hits"] >= 2 and data["ok"] == 0 and data["us"] == 0, data
    for got, exp in zip(data["res"], seed_expected):
        assert [tuple(r) for r in got] == exp

    rapid_code = r"""
import sys, tenzza
con = tenzza.connect(sys.argv[1], mode="gpu", device=sys.argv[2], read_only=True, require_native=True, cpu_threads=2)
t = int(sys.argv[3])
for sql in (
    f"SELECT id, a FROM stage_t WHERE a > {t - 10} AND b < 70 AND k1 = {t % 7} ORDER BY id",
    "SELECT COUNT(*), SUM(a * 3 + b * 2 - c) FROM stage_t WHERE a > -15",
    "SELECT k1, k2, COUNT(*), SUM(val), AVG(fval) FROM stage_t WHERE b < 80 GROUP BY k1, k2",
):
    _ = con.execute(sql).fetchall()
assert int(tenzza.status(con)["cpu_fallback_executions"]) == 0
assert int(tenzza.storage_stats(con).get("eviction_count", 0)) == 0
con.close()
sys.exit(0)
"""
    env_async = {**base_env, "TENZZA_JIT_DISK_CACHE": "0", "TENZZA_JIT_SEED_CACHE": "0",
                 "TENZZA_JIT_DISK_CACHE_DIR": str(user_async_dir), "TENZZA_E5_FUSED_AGG_MIN_ROWS": "500"}
    for trial in range(6):
        t0 = time.perf_counter()
        pr = subprocess.run(
            [sys.executable, "-c", rapid_code, str(db_path), _GPU_DEVICE, str(trial)],
            env=env_async, capture_output=True, text=True, timeout=30, check=False,
        )
        elapsed_s = time.perf_counter() - t0
        assert pr.returncode == 0, f"rapid-exit trial {trial} rc={pr.returncode}\n{pr.stderr}\n{pr.stdout}"
        assert elapsed_s < 5.0, (
            f"rapid-exit trial {trial} stalled during exit: {elapsed_s:.3f}s >= 5.0s"
        )
