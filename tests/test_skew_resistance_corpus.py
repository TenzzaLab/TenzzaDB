# SPDX-License-Identifier: Apache-2.0
"""Unified Cross-Operator Skew Stress Corpus (AC-6.1, AC-6.2, AC-6.3) across BOTH DS=0 and DS=1.

Covers all 6 GPU operator families at 1M-10M scale with GPU boost warmup prior to timing
(and GPU benchmark timing executed BEFORE CPU DuckDB oracle queries to prevent P8 idle-clock
drift), asserting bit-exact DuckDB 1.3.0 parity, zero CPU fallback on full-GPU queries, zero
VRAM evictions, query_live_bytes == 0, store_pinned_bytes == 0, and zero Tier-2 leaks under DS=1:
  1. Agg (A4 / A5 / StageIR, DS=0 & DS=1): Uniform vs Zipf s=1.5 vs 90% single heavy-hitter
     (low-NDV & high-NDV 50K groups, plain & StageIR fused, multi-key, periodic filter, NULLs).
  2. Join (J2 / J3 / J6 / StageIR, DS=0 & DS=1): Bounded 1:50K skewed join (10M pairs <= 20M),
     uniform 1:1 (1M x 100K, < 10% overhead), and oversized 1:100K under TENZZA_VRAM_BUDGET_MB=512.
  3. String/Gather (DS=0 & DS=1): 1M rows with 64 KB outlier strings vs pure 16B strings (< 2x).
  4. Sort (DS=0 & DS=1): 1M rows with 100% shared 33B URL prefix >12B VARCHAR sort.
  5. Window (DS=0 & DS=1): Single giant 1M-row partition parallel full-GPU frames.
  6. SetOp (DS=0 & DS=1): 1M + 1M Hash UNION Distinct and wide/VARCHAR INTERSECT / EXCEPT.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import random
import shutil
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
    TENZZA_JOIN_INNER,
    TENZZA_JOIN_OK,
    TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE,
    TenzzaJoinKeySpec,
    TenzzaJoinPlanDesc,
    TenzzaJoinResultDesc,
    make_fixed_col,
    make_gpu_runtime,
    make_table,
)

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
)


def _get_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip()
    if raw.lower() == "cpu":
        return None
    return raw or detect_gpu_device()


def _detect_under_sanitizer() -> bool:
    for k, v in os.environ.items():
        if "sanitizer" in k.lower() or "sanitizer" in v.lower() or "CUDA_INJECTION64_PATH" in k:
            return True
    try:
        maps = Path("/proc/self/maps").read_text(errors="ignore").lower()
        if "sanitizer" in maps or "libcuda-injection" in maps:
            return True
    except OSError:
        pass
    return False


_GPU_DEVICE = _get_gpu_device()
_UNDER_SANITIZER = _detect_under_sanitizer()

pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Unified cross-operator skew corpus requires a CUDA or ROCm/HIP GPU",
)


def _dev_ordinal() -> int:
    assert _GPU_DEVICE is not None
    if ":" in _GPU_DEVICE and _GPU_DEVICE.split(":")[-1].isdigit():
        return int(_GPU_DEVICE.split(":")[-1])
    return 0


def _mem_stats(con: Any) -> dict[str, int]:
    row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in con.description]
    return {cols[i]: int(row[i]) for i in range(len(cols)) if isinstance(row[i], (int, float))}


def _open_gpu(db_path: Path, disabled: bool) -> Any:
    con = tenzza.connect(str(db_path), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=4)
    con.execute("SET tenzza_profile = true")
    con.execute(f"SET tenzza_disable_specializations = {'true' if disabled else 'false'}")
    return con


def _assert_gpu_clean(con: Any, ev_before: int, disabled: bool, label: str) -> dict[str, Any]:
    st = tenzza.status(con)
    assert st.get("selected_engine") == "tenzza", f"{label}: non-GPU engine: {st}"
    assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{label}: CPU fallback: {st}"
    sstats = tenzza.storage_stats(con)
    assert int(sstats.get("eviction_count", 0)) == ev_before, (
        f"{label}: eviction before={ev_before} after={sstats}"
    )
    mem = _mem_stats(con)
    assert mem["query_live_bytes"] == 0, f"{label}: query VRAM leak: {mem}"
    if "store_pinned_bytes" in mem:
        assert mem["store_pinned_bytes"] == 0, f"{label}: pinned store leak: {mem}"
    if disabled:
        raw_prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0] or ""
        hay = " ".join([str(st.get("physical_variant", "")), str(st.get("support_message", "")), raw_prof])
        for tok in FORBIDDEN_TIER2_TOKENS:
            assert tok not in hay, f"{label}: Tier-2 token {tok!r} leaked under DS=1"
    return st


def _cell_eq(a: Any, b: Any, rtol: float = 1e-8) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) or math.isinf(b):
            return a == b
        return math.isclose(a, b, rel_tol=rtol, abs_tol=1e-8)
    return a == b


def _assert_rows_eq(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], label: str, rtol: float = 1e-8) -> None:
    assert len(actual) == len(expected), f"{label}: row count {len(actual)} != {len(expected)}"
    for ri, (ra, rb) in enumerate(zip(actual, expected)):
        assert len(ra) == len(rb), f"{label}[{ri}]: width {len(ra)} != {len(rb)}"
        for ci, (va, vb) in enumerate(zip(ra, rb)):
            assert _cell_eq(va, vb, rtol=rtol), f"{label}[{ri},{ci}]: {va!r} != {vb!r}"


def _warm_gpu_boost(con: Any, sql: str, *, min_iters: int = 8, min_ms: float = 400.0, max_ms: float = 1000.0) -> None:
    if _UNDER_SANITIZER:
        con.execute(sql).fetchall()
        return
    t_start = time.perf_counter()
    recent: list[float] = []
    iters = 0
    while iters < 200:
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        recent.append((time.perf_counter() - t0) * 1000.0)
        if len(recent) > 4:
            recent.pop(0)
        iters += 1
        elapsed = (time.perf_counter() - t_start) * 1000.0
        if elapsed >= max_ms:
            break
        if iters >= min_iters and elapsed >= min_ms and len(recent) >= 3:
            if max(recent[-3:]) <= min(recent[-3:]) * 1.25:
                break


def _bench_median_ms(con: Any, sql: str, *, warmup: int = 4, iters: int = 5) -> float:
    if _UNDER_SANITIZER:
        con.execute(sql).fetchall()
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        return (time.perf_counter() - t0) * 1000.0
    for _ in range(warmup):
        con.execute(sql).fetchall()
    ts: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def _run_verify(gpu: Any, oracle: duckdb.DuckDBPyConnection, sql: str, disabled: bool, label: str, rtol: float = 1e-8) -> None:
    ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
    actual = gpu.execute(sql).fetchall()
    _assert_gpu_clean(gpu, ev0, disabled, label)
    expected = oracle.execute(sql).fetchall()
    _assert_rows_eq(actual, expected, f"{label}[DS={int(disabled)}]", rtol=rtol)


@pytest.fixture(scope="module")
def corpus_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Path, Path]]:
    """Build dedicated compact 1M-2.5M skew corpus databases (GPU copy + clean DuckDB oracle copy)."""
    tmp = tmp_path_factory.mktemp("p35_skew_corpus")
    out: dict[str, tuple[Path, Path]] = {}

    # 1. Agg corpus (2.5M rows: Uniform, 90% single heavy-hitter, Zipf s=1.5; low-NDV 16/512 & high-NDV 50K)
    agg_db = tmp / "agg_corpus.db"
    agg_oracle = tmp / "agg_corpus_oracle.db"
    with duckdb.connect(str(agg_db), config={"threads": 4}) as c:
        c.execute(
            """
            CREATE TABLE agg_2m AS
            SELECT
                i::BIGINT AS id,
                CAST(((i * 2654435761) >> 4) % 16 AS INTEGER) AS k_u16,
                CASE WHEN (hash(i) % 10) < 9 THEN 3
                     ELSE CAST(((i * 2654435761) >> 4) % 16 AS INTEGER) END AS k_h16,
                CAST((((i * 2654435761) >> 4) % 512) * 100 AS INTEGER) AS k_u512,
                CASE WHEN (hash(i) % 10) < 9 THEN 700
                     ELSE CAST((((i * 2654435761) >> 4) % 512) * 100 AS INTEGER) END AS k_h512,
                CAST((((i * 2654435761) >> 2) % 50000) * 100 AS INTEGER) AS k_u50k,
                CASE WHEN (hash(i) % 10) < 9 THEN 700
                     ELSE CAST((((i * 2654435761) >> 2) % 50000) * 100 AS INTEGER) END AS k_h50k,
                CAST(LEAST(49999, FLOOR(POWER((((((i * 1103515245 + 12345) & 1048575) + 1.0) / 1048576.0)), -1.0 / 1.5))) * 100 AS INTEGER) AS k_z50k,
                CAST(((i * 2654435761) >> 2) % 200000 AS INTEGER) AS k_u200k,
                CASE WHEN (hash(i) % 10) < 9 THEN 7
                     ELSE CAST(((i * 2654435761) >> 2) % 200000 AS INTEGER) END AS k_h200k,
                CAST(LEAST(199999, FLOOR(POWER((((((i * 1103515245 + 12345) & 1048575) + 1.0) / 1048576.0)), -1.0 / 1.5))) AS INTEGER) AS k_z200k,
                CASE WHEN i % 1009 = 0 THEN NULL
                     WHEN (hash(i) % 10) < 9 THEN 1000000007::BIGINT
                     ELSE CAST(((i * 2654435761) >> 2) % 50000 AS BIGINT) * 1000000007 END AS k_m1,
                CASE WHEN i % 1511 = 0 THEN NULL
                     WHEN (hash(i) % 10) < 9 THEN 42::BIGINT
                     ELSE CAST(((i * 1664525) >> 4) % 16 AS BIGINT) END AS k_m2,
                CAST((i % 100000) AS BIGINT) * 100000000000 AS v_big,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST((i % 1000) AS DOUBLE) * 0.125 END AS v_f64,
                CAST(i % 10 AS INTEGER) AS flt
            FROM range(2500000) t(i)
            """
        )
        c.execute("CHECKPOINT")
    shutil.copy2(agg_db, agg_oracle)
    out["agg"] = (agg_db, agg_oracle)

    # 2. Join + String + Sort + Window + SetOp 1M-row corpus
    ops_db = tmp / "ops_corpus.db"
    ops_oracle = tmp / "ops_corpus_oracle.db"
    rng = random.Random(20270505)
    alpha = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-+=#@"
    big_64k = "".join(rng.choice(alpha) for _ in range(65536))
    big_64k_hit = big_64k[:32760] + "NEEDLE_CORPUS" + big_64k[32773:]
    with duckdb.connect(str(ops_db), config={"threads": 4}) as c:
        # Bounded 1:50K skewed join (200 probe * 50,000 build = 10,000,000 pairs <= 20M)
        c.execute(
            """
            CREATE TABLE j_build_50k AS
            SELECT
                CASE WHEN i < 50000 THEN 0::BIGINT
                     WHEN i < 54000 THEN (i - 49999)::BIGINT
                     ELSE NULL::BIGINT END AS k,
                (i % 97)::BIGINT AS bval,
                i::INT AS bid
            FROM range(54200) t(i);
            CREATE TABLE j_probe_50k AS
            SELECT
                CASE WHEN i < 200 THEN 0::BIGINT
                     WHEN i < 2200 THEN ((i - 199) * 2)::BIGINT
                     WHEN i < 2700 THEN (10000 + i)::BIGINT
                     ELSE NULL::BIGINT END AS k,
                (i % 53)::BIGINT AS pval,
                i::INT AS pid
            FROM range(2800) t(i);
            CREATE TABLE j_unif_b AS SELECT i::INT AS k, (i * 3)::BIGINT AS bv FROM range(100000) t(i);
            CREATE TABLE j_unif_p AS SELECT (i % 100000)::INT AS k, (i % 17)::BIGINT AS pv FROM range(1000000) t(i);
            """
        )
        # String/Gather: 1M pure 16B vs 1M with 64 KB outlier
        c.execute(
            "CREATE TABLE str_pure AS SELECT i::BIGINT AS id, printf('item_%011d', i) AS s FROM range(1000000) t(i);"
        )
        c.execute(
            """
            CREATE TABLE str_outlier AS
            SELECT i::BIGINT AS id,
                   CASE WHEN i = 500000 THEN ? ELSE printf('item_%011d', i) END AS s
            FROM range(1000000) t(i);
            """,
            [big_64k_hit],
        )
        # Sort: 1M rows sharing identical 33B URL prefix
        c.execute(
            """
            CREATE TABLE urls_1m AS
            SELECT i::BIGINT AS id,
                   'https://subdomain.example.org/v1/page_'
                       || printf('%08d', ((i * 2654435761) % 10000000)::BIGINT)
                       || '_end' AS url
            FROM range(1000000) t(i);
            """
        )
        # Window: 1M rows in ONE giant partition
        c.execute(
            """
            CREATE TABLE win_1m AS
            SELECT 1::INTEGER AS p,
                   i::BIGINT AS id,
                   (((i * 1103515245 + 12345) % 2001) - 1000)::BIGINT AS vi,
                   ((((i * 2654435761) % 10000) - 5000)::DOUBLE / 128.0) AS vf
            FROM range(1000000) t(i);
            """
        )
        # SetOp: 1M + 1M wide & VARCHAR tables
        c.execute(
            """
            CREATE TABLE set_l AS
            SELECT i::BIGINT AS k1, ((i * 7) % 500000)::BIGINT AS k2,
                   ((i * 13) % 250000)::BIGINT AS k3, printf('val_%07d', i) AS s
            FROM range(1000000) t(i);
            CREATE TABLE set_r AS
            SELECT (i + 500000)::BIGINT AS k1, (((i + 500000) * 7) % 500000)::BIGINT AS k2,
                   (((i + 500000) * 13) % 250000)::BIGINT AS k3, printf('val_%07d', i + 500000) AS s
            FROM range(1000000) t(i);
            """
        )
        c.execute("CHECKPOINT")
    shutil.copy2(ops_db, ops_oracle)
    out["ops"] = (ops_db, ops_oracle)
    return out


# ===========================================================================
# 1. Agg Corpus (A4 / A5 / StageIR, DS=0 & DS=1)
# ===========================================================================


def _run_corpus_1_agg_skew_worker(gpu_db_str: str, oracle_db_str: str, disabled: bool) -> None:
    gpu_db = Path(gpu_db_str)
    oracle_db = Path(oracle_db_str)
    os.environ["TENZZA_DISABLE_SPECIALIZATIONS"] = str(int(disabled))
    os.environ["TENZZA_STAGE_FORCE_SYNC"] = "1"
    os.environ.pop("TENZZA_FORCE_VARIANT", None)
    os.environ.pop("TENZZA_VRAM_BUDGET_MB", None)

    oracle = duckdb.connect(str(oracle_db), read_only=True, config={"threads": 4})
    gpu = _open_gpu(gpu_db, disabled)
    try:
        # Warm residency for all columns
        gpu.execute(
            "SELECT MIN(k_u16), MIN(k_h16), MIN(k_u512), MIN(k_h512), MIN(k_u50k), MIN(k_h50k), "
            "MIN(k_z50k), MIN(k_u200k), MIN(k_h200k), MIN(k_z200k), MIN(k_m1), MIN(k_m2), "
            "SUM(v_big), SUM(v_f64), SUM(flt) FROM agg_2m"
        ).fetchall()

        # Run GPU skew-ratio benchmarks BEFORE CPU oracle queries to avoid P8 idle-clock drift
        if not _UNDER_SANITIZER:
            gpu.execute("SET tenzza_profile = false")
            try:
                _warm_gpu_boost(
                    gpu,
                    "SELECT k_u50k, COUNT(*), SUM(v_big + 1), AVG(v_f64 * 2.0), MIN(v_big), MAX(v_big) "
                    "FROM agg_2m WHERE flt >= 0 GROUP BY 1 HAVING COUNT(*) > 99999999",
                )

                # A. Unforced AUTO fused StageIR (DS=0) / Tier1Base (DS=1): low-NDV 16, mid-NDV 512, high-NDV 50K HH & Zipf
                fused_tmpl = (
                    "SELECT {col}, COUNT(*), SUM(v_big + 1), AVG(v_f64 * 2.0), MIN(v_big), MAX(v_big) "
                    "FROM agg_2m WHERE flt >= 0 GROUP BY 1 HAVING COUNT(*) > 99999999"
                )
                for label, cu, cs in (
                    ("auto_fused_16_hh", "k_u16", "k_h16"),
                    ("auto_fused_512_hh", "k_u512", "k_h512"),
                    ("auto_fused_50k_hh", "k_u50k", "k_h50k"),
                    ("auto_fused_50k_zipf", "k_u50k", "k_z50k"),
                ):
                    ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
                    tu = _bench_median_ms(gpu, fused_tmpl.format(col=cu))
                    _assert_gpu_clean(gpu, ev0, disabled, f"{label}_unif")
                    ts = _bench_median_ms(gpu, fused_tmpl.format(col=cs))
                    _assert_gpu_clean(gpu, ev0, disabled, f"{label}_skew")
                    ratio = ts / max(tu, 1e-6)
                    assert ratio <= 1.5, (
                        f"[DS={int(disabled)}] {label}: skew={ts:.2f}ms vs unif={tu:.2f}ms (ratio={ratio:.2f}x > 1.5x)"
                    )

                # B. Plain A4 & A5 explicit variant skew ratios (both DS=0 & DS=1)
                plain_tmpl = (
                    "SELECT {col}, COUNT(*), SUM(v_big), AVG(v_f64), MIN(v_big), MAX(v_big) "
                    "FROM agg_2m GROUP BY 1 HAVING COUNT(*) > 99999999"
                )
                for variant, label, cu, cs in (
                    ("agg.a4_global_hash", "a4_512_hh", "k_u512", "k_h512"),
                    ("agg.a5_radix_partitioned", "a5_200k_hh", "k_u200k", "k_h200k"),
                    ("agg.a5_radix_partitioned", "a5_200k_zipf", "k_u200k", "k_z200k"),
                ):
                    os.environ["TENZZA_FORCE_VARIANT"] = variant
                    ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
                    tu = _bench_median_ms(gpu, plain_tmpl.format(col=cu))
                    _assert_gpu_clean(gpu, ev0, disabled, f"{label}_unif")
                    ts = _bench_median_ms(gpu, plain_tmpl.format(col=cs))
                    _assert_gpu_clean(gpu, ev0, disabled, f"{label}_skew")
                    ratio = ts / max(tu, 1e-6)
                    assert ratio <= 1.5, (
                        f"[DS={int(disabled)}] {label}: skew={ts:.2f}ms vs unif={tu:.2f}ms (ratio={ratio:.2f}x > 1.5x)"
                    )
                os.environ.pop("TENZZA_FORCE_VARIANT", None)
            finally:
                gpu.execute("SET tenzza_profile = true")

        # Exact DuckDB parity checks across ALL groups (no LIMIT so StageIR runs directly in DS=0!)
        parity_sqls = [
            ("agg_fused_h16", "SELECT k_h16, COUNT(*), SUM(v_big + 1), AVG(v_f64 * 2.0), MIN(v_big), MAX(v_big) FROM agg_2m WHERE flt >= 0 GROUP BY 1 ORDER BY 1"),
            ("agg_fused_h512", "SELECT k_h512, COUNT(*), SUM(v_big + 1), AVG(v_f64 * 2.0), MIN(v_big), MAX(v_big) FROM agg_2m WHERE flt >= 0 GROUP BY 1 ORDER BY 1"),
            ("agg_fused_h50k", "SELECT k_h50k, COUNT(*), SUM(v_big + 1), AVG(v_f64 * 2.0), MIN(v_big), MAX(v_big) FROM agg_2m WHERE flt >= 0 GROUP BY 1 ORDER BY 1"),
            ("agg_fused_z50k", "SELECT k_z50k, COUNT(*), SUM(v_big + 1), AVG(v_f64 * 2.0), MIN(v_big), MAX(v_big) FROM agg_2m WHERE flt >= 0 GROUP BY 1 ORDER BY 1"),
            ("agg_fused_periodic_filt", "SELECT k_h50k, COUNT(*), SUM(v_big + 1), AVG(v_f64) FROM agg_2m WHERE (id & 1) = 1 GROUP BY 1 ORDER BY 1"),
            ("agg_fused_multikey_nulls", "SELECT k_m1, k_m2, COUNT(*), COUNT(v_f64), SUM(v_big + 1), MIN(v_f64), MAX(v_f64) FROM agg_2m WHERE flt >= 0 GROUP BY 1, 2 ORDER BY 1 NULLS LAST, 2 NULLS LAST"),
        ]
        for label, sql in parity_sqls:
            _run_verify(gpu, oracle, sql, disabled, label, rtol=1e-6)
    finally:
        gpu.close()
        oracle.close()


@pytest.mark.parametrize("disabled", [False, True], ids=["DS0", "DS1"])
def test_corpus_1_agg_skew_a4_a5_stageir(
    corpus_dbs: dict[str, tuple[Path, Path]],
    monkeypatch: pytest.MonkeyPatch,
    disabled: bool,
) -> None:
    """AC-6.1: Uniform vs Zipf s=1.5 vs 90% single heavy-hitter (low-NDV 16/512 & high-NDV 50K)
    across StageIR (DS=0), A4, and A5 with heavy-hitter <= 1.5x Uniform and bit-exact parity."""
    gpu_db, oracle_db = corpus_dbs["agg"]
    _ = monkeypatch
    sub_env = os.environ.copy()
    sub_env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    sub_env["TENZZA_DISABLE_SPECIALIZATIONS"] = str(int(disabled))
    sub_env["TENZZA_STAGE_FORCE_SYNC"] = "1"
    sub_env.pop("TENZZA_FORCE_VARIANT", None)
    sub_env.pop("TENZZA_VRAM_BUDGET_MB", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from tests.test_skew_resistance_corpus import _run_corpus_1_agg_skew_worker; "
                "_run_corpus_1_agg_skew_worker(sys.argv[1], sys.argv[2], sys.argv[3] == '1')"
            ),
            str(gpu_db),
            str(oracle_db),
            str(int(disabled)),
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"test_corpus_1_agg_skew_a4_a5_stageir[DS={int(disabled)}] subprocess failed "
        f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


# ===========================================================================
# 2. Join Corpus (J2 / J3 / J6 / StageIR, DS=0 & DS=1)
# ===========================================================================


_OVERSIZED_JOIN_SUBPROC = r"""
import ctypes, json, os, sys
from pathlib import Path
import numpy as np

root = Path(os.environ["TENZZA_PROJECT_ROOT"])
for p in (str(root), str(root / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza
from tests.c_abi.join_c_api_helpers import (
    AllocPool, TENZZA_DTYPE_I64, TENZZA_JOIN_CMP_EQ, TENZZA_JOIN_ERR_BUFFER_TOO_SMALL,
    TENZZA_JOIN_INNER, TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE, TenzzaJoinKeySpec,
    TenzzaJoinPlanDesc, TenzzaJoinResultDesc, make_fixed_col, make_gpu_runtime, make_table,
)

disable_spec = os.environ.get("TENZZA_DISABLE_SPECIALIZATIONS", "0") == "1"
dev_str = os.environ["TEST_GPU_DEV_STR"]
dev = int(os.environ["TEST_GPU_DEV"])

gpu = make_gpu_runtime()
b_keys = np.zeros(100_000, dtype=np.int64)
p_keys = np.zeros(1_000, dtype=np.int64)
with AllocPool(gpu) as pool:
    b_col = make_fixed_col(pool, b_keys, TENZZA_DTYPE_I64)
    p_col = make_fixed_col(pool, p_keys, TENZZA_DTYPE_I64)
    b_tbl, _bk = make_table([b_col], 100_000)
    p_tbl, _pk = make_table([p_col], 1_000)
    ks = (TenzzaJoinKeySpec * 1)()
    ks[0].build_col_idx = 0; ks[0].probe_col_idx = 0; ks[0].cmp_op = TENZZA_JOIN_CMP_EQ
    d_op = pool.alloc(1024 * 4); d_ob = pool.alloc(1024 * 4)
    plan = TenzzaJoinPlanDesc()
    plan.join_kind = TENZZA_JOIN_INNER; plan.variant_hint = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
    plan.num_keys = 1; plan.skew_chain_threshold = 64; plan.vram_budget_bytes = 512 * 1024 * 1024
    plan.keys = ks
    res = TenzzaJoinResultDesc()
    res.capacity_pairs = 1024; res.d_probe_row_ids_out = d_op; res.d_build_row_ids_out = d_ob
    rc_cabi = gpu.engine.tenzza_join_core_eval(
        ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), dev
    )

con = tenzza.connect(":memory:", mode="auto", device=dev_str)
try:
    con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
    con.execute("CREATE TABLE big_b AS SELECT 0::BIGINT AS k, (i % 7)::BIGINT AS bv FROM range(100000) t(i) UNION ALL SELECT (i + 1)::BIGINT, (i % 7)::BIGINT FROM range(2000) t(i)")
    con.execute("CREATE TABLE big_p AS SELECT 0::BIGINT AS k, (i % 5)::BIGINT AS pv FROM range(1000) t(i) UNION ALL SELECT (i + 1)::BIGINT, (i % 5)::BIGINT FROM range(4000) t(i)")
    ev0 = int(tenzza.storage_stats(con)["eviction_count"])
    cnt = con.execute("SELECT COUNT(*) FROM big_p p JOIN big_b b ON p.k = b.k").fetchone()[0]
    ev1 = int(tenzza.storage_stats(con)["eviction_count"])
    row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in con.description]
    mstats = {cols[i]: int(row[i]) for i in range(len(cols))}
    sel1 = con.execute("SELECT 1").fetchone()[0]
finally:
    con.close()

print(json.dumps({"rc_cabi": int(rc_cabi), "cnt": int(cnt), "sel1": int(sel1), "ev0": ev0, "ev1": ev1, "mstats": mstats}))
"""


@pytest.mark.parametrize("disabled", [False, True], ids=["DS0", "DS1"])
def test_corpus_2_join_skew_and_budget_guard(
    corpus_dbs: dict[str, tuple[Path, Path]],
    monkeypatch: pytest.MonkeyPatch,
    disabled: bool,
) -> None:
    """AC-6.2: Bounded 1:50K skewed join (J2/J3/J6/AUTO), uniform 1:1 (< 10% overhead),
    and oversized 1:100K under TENZZA_VRAM_BUDGET_MB=512 clean fail-closed with 0 leaks."""
    gpu_db, oracle_db = corpus_dbs["ops"]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    # A. Uniform 1:1 C ABI overhead check (< 10%) once in DS0
    if not disabled and not _UNDER_SANITIZER:
        gpu_rt = make_gpu_runtime()
        dev = _dev_ordinal()
        n_b, n_p = 100_000, 1_000_000
        b_keys = np.arange(n_b, dtype=np.int32)
        p_keys = np.arange(n_p, dtype=np.int32) % n_b
        with AllocPool(gpu_rt) as pool:
            b_col = make_fixed_col(pool, b_keys, TENZZA_DTYPE_I32)
            p_col = make_fixed_col(pool, p_keys, TENZZA_DTYPE_I32)
            b_tbl, _bk = make_table([b_col], n_b)
            p_tbl, _pk = make_table([p_col], n_p)
            ks = (TenzzaJoinKeySpec * 1)()
            ks[0].build_col_idx = 0; ks[0].probe_col_idx = 0; ks[0].cmp_op = TENZZA_JOIN_CMP_EQ
            d_op = pool.alloc(n_p * 4); d_ob = pool.alloc(n_p * 4)

            def run_u(skew_th: int) -> float:
                plan = TenzzaJoinPlanDesc()
                plan.join_kind = TENZZA_JOIN_INNER; plan.variant_hint = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                plan.num_keys = 1; plan.skew_chain_threshold = skew_th; plan.keys = ks
                res = TenzzaJoinResultDesc()
                res.capacity_pairs = n_p; res.d_probe_row_ids_out = d_op; res.d_build_row_ids_out = d_ob
                t0 = time.perf_counter()
                rc = gpu_rt.engine.tenzza_join_core_eval(ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), dev)
                dt = (time.perf_counter() - t0) * 1000.0
                assert rc == TENZZA_JOIN_OK and res.out_match_count == n_p
                return dt

            run_u(64); run_u(1_000_000)
            t_chk, t_no = [], []
            for _ in range(7):
                t_no.append(run_u(1_000_000))
                t_chk.append(run_u(64))
            ovh_pct = ((statistics.median(t_chk) - statistics.median(t_no)) / max(statistics.median(t_no), 1e-6)) * 100.0
            assert ovh_pct < 10.0, f"Uniform 1:1 join overhead {ovh_pct:.2f}% >= 10%"

    # B. E2E SQL parity for 1:50K skewed join (AUTO, J2, J3, J6, LEFT) and 1M x 100K uniform join
    oracle = duckdb.connect(str(oracle_db), read_only=True, config={"threads": 4})
    gpu = _open_gpu(gpu_db, disabled)
    try:
        join_queries = [
            (None, "join_50k_inner_auto", "SELECT COUNT(*), SUM(p.pval + b.bval) FROM j_probe_50k p INNER JOIN j_build_50k b ON p.k = b.k"),
            (None, "join_50k_left_auto", "SELECT COUNT(*), COUNT(b.bid), SUM(COALESCE(b.bval, -1)) FROM j_probe_50k p LEFT JOIN j_build_50k b ON p.k = b.k"),
            ("join.j2_chained_probe", "join_50k_j2", "SELECT COUNT(*), SUM(p.pval + b.bval) FROM j_probe_50k p INNER JOIN j_build_50k b ON p.k = b.k"),
            ("join.j3_radix_partitioned", "join_50k_j3", "SELECT COUNT(*), SUM(p.pval + b.bval) FROM j_probe_50k p FULL OUTER JOIN j_build_50k b ON p.k = b.k"),
            ("join.j6_skew_coop", "join_50k_j6", "SELECT COUNT(*), SUM(p.pval + b.bval) FROM j_probe_50k p INNER JOIN j_build_50k b ON p.k = b.k"),
            (None, "join_unif_1m", "SELECT COUNT(*), SUM(p.pv + b.bv) FROM j_unif_p p INNER JOIN j_unif_b b ON p.k = b.k"),
        ]
        for fv, label, sql in join_queries:
            if fv:
                monkeypatch.setenv("TENZZA_FORCE_VARIANT", fv)
            else:
                monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
            _run_verify(gpu, oracle, sql, disabled, label)
    finally:
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        gpu.close()
        oracle.close()

    # C. Oversized 1:100K under TENZZA_VRAM_BUDGET_MB=512 (clean fail-closed, 0 OOM, 0 evictions, 0 leaks)
    env = os.environ.copy()
    env["TENZZA_VRAM_BUDGET_MB"] = "512"
    env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1" if disabled else "0"
    env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["TEST_GPU_DEV_STR"] = str(_GPU_DEVICE)
    env["TEST_GPU_DEV"] = str(_dev_ordinal())
    proc = subprocess.run([sys.executable, "-c", _OVERSIZED_JOIN_SUBPROC], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Oversized join subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["rc_cabi"] == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL, payload
    assert payload["cnt"] == 100_002_000 and payload["sel1"] == 1, payload
    assert payload["ev1"] == payload["ev0"], payload
    assert payload["mstats"]["query_live_bytes"] == 0, payload["mstats"]
    assert payload["mstats"]["store_pinned_bytes"] == 0, payload["mstats"]


# ===========================================================================
# 3..6. String/Gather, Sort, Window, SetOp Corpus (DS=0 & DS=1)
# ===========================================================================


@pytest.mark.parametrize("disabled", [False, True], ids=["DS0", "DS1"])
def test_corpus_3_to_6_string_sort_window_setop(
    corpus_dbs: dict[str, tuple[Path, Path]],
    monkeypatch: pytest.MonkeyPatch,
    disabled: bool,
) -> None:
    """AC-6.3: Unified 1M-row skew corpus across String/Gather (<2x 64KB outlier penalty),
    Shared-Prefix >12B VARCHAR Sort, Single Giant 1M-Row Partition Window, and Hash SetOps."""
    gpu_db, oracle_db = corpus_dbs["ops"]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    oracle = duckdb.connect(str(oracle_db), read_only=True, config={"threads": 4})
    gpu = _open_gpu(gpu_db, disabled)
    try:
        # Warm residency across all tables
        gpu.execute("SELECT COUNT(id), SUM(STRLEN(s)) FROM str_pure").fetchall()
        gpu.execute("SELECT COUNT(id), SUM(STRLEN(s)) FROM str_outlier").fetchall()
        gpu.execute("SELECT COUNT(id), SUM(STRLEN(url)) FROM urls_1m").fetchall()
        gpu.execute("SELECT SUM(p), SUM(id), SUM(vi), SUM(vf) FROM win_1m").fetchall()
        gpu.execute("SELECT COUNT(*), SUM(k1), SUM(STRLEN(s)) FROM set_l").fetchall()
        gpu.execute("SELECT COUNT(*), SUM(k1), SUM(STRLEN(s)) FROM set_r").fetchall()

        str_checks = [
            ("str_store_gather", "SELECT COUNT(s), SUM(STRLEN(s)) FROM (SELECT s FROM {T} WHERE (id & 1) = 0)"),
            ("str_substr_slice", "SELECT SUM(STRLEN(SUBSTRING(s, 1, 100000))) FROM {T}"),
            ("str_like_wc", "SELECT COUNT(*) FROM {T} WHERE SUBSTRING(s, 1, 100000) LIKE '%NEEDLE_CORPUS%'"),
            ("str_contains", "SELECT COUNT(*) FROM {T} WHERE CONTAINS(SUBSTRING(s, 1, 100000), 'NEEDLE_CORPUS')"),
        ]
        sort_sql_asc = "SELECT SUM(id) FROM (SELECT id FROM urls_1m ORDER BY url ASC, id ASC OFFSET 100000 LIMIT 900000)"
        sort_sql_desc = "SELECT SUM(id) FROM (SELECT id FROM urls_1m ORDER BY url DESC, id ASC OFFSET 100000 LIMIT 900000)"
        win_sql_unb = (
            "SELECT SUM(s), SUM(c) FROM ("
            "  SELECT SUM(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS s,"
            "         COUNT(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS c"
            "  FROM win_1m)"
        )
        win_sql_bnd = (
            "SELECT SUM(mn + mx) FROM ("
            "  SELECT MIN(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS mn,"
            "         MAX(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS mx"
            "  FROM win_1m)"
        )
        setop_sqls = [
            ("setop_union_distinct", "SELECT COUNT(*), SUM(k1) FROM (SELECT k1, k2, k3, s FROM set_l UNION SELECT k1, k2, k3, s FROM set_r)"),
            ("setop_intersect_distinct", "SELECT COUNT(*), SUM(k1) FROM (SELECT k1, k2, k3, s FROM set_l INTERSECT SELECT k1, k2, k3, s FROM set_r)"),
            ("setop_except_distinct", "SELECT COUNT(*), SUM(k1) FROM (SELECT k1, k2, k3, s FROM set_l EXCEPT SELECT k1, k2, k3, s FROM set_r)"),
            ("setop_except_all", "SELECT COUNT(*), SUM(k1) FROM (SELECT k1, k2, k3, s FROM set_l EXCEPT ALL SELECT k1, k2, k3, s FROM set_r)"),
        ]

        # Run ALL GPU latency checks BEFORE heavy CPU DuckDB oracle queries (avoids P8 idle-clock drift!)
        if not _UNDER_SANITIZER:
            gpu.execute("SET tenzza_profile = false")
            try:
                _warm_gpu_boost(gpu, "SELECT SUM(STRLEN(SUBSTRING(s, 1, 100000))) FROM str_outlier")
                for name, tmpl in str_checks:
                    tp = _bench_median_ms(gpu, tmpl.format(T="str_pure"), warmup=3, iters=5)
                    ts = _bench_median_ms(gpu, tmpl.format(T="str_outlier"), warmup=3, iters=5)
                    ratio = ts / max(tp, 1e-6)
                    assert ratio < 2.0, (
                        f"[DS={int(disabled)}] {name}: 64KB outlier ratio={ratio:.2f}x >= 2.0x (pure={tp:.2f}ms, outlier={ts:.2f}ms)"
                    )
                t_sort = _bench_median_ms(gpu, sort_sql_asc, warmup=3, iters=5)
                assert t_sort < 15.0, f"[DS={int(disabled)}] shared-prefix URL sort too slow: {t_sort:.2f}ms"
                t_win = _bench_median_ms(gpu, win_sql_unb, warmup=3, iters=5)
                assert t_win < 15.0, f"[DS={int(disabled)}] 1M single-partition window too slow: {t_win:.2f}ms"
            finally:
                gpu.execute("SET tenzza_profile = true")

        # Full bit-exact DuckDB parity + 0 fallbacks + 0 evictions + 0 VRAM leaks
        for name, tmpl in str_checks:
            _run_verify(gpu, oracle, tmpl.format(T="str_pure"), disabled, f"{name}_pure")
            _run_verify(gpu, oracle, tmpl.format(T="str_outlier"), disabled, f"{name}_outlier")
        _run_verify(gpu, oracle, sort_sql_asc, disabled, "sort_url_asc")
        _run_verify(gpu, oracle, sort_sql_desc, disabled, "sort_url_desc")
        _run_verify(gpu, oracle, win_sql_unb, disabled, "win_1m_unb")
        _run_verify(gpu, oracle, win_sql_bnd, disabled, "win_1m_bnd")
        for label, sql in setop_sqls:
            _run_verify(gpu, oracle, sql, disabled, label)
    finally:
        gpu.close()
        oracle.close()
