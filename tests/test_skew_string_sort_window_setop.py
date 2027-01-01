# SPDX-License-Identifier: Apache-2.0
"""Focused end-to-end verification suite for AC-6.3 skew-resistant GPU operators.

Verifies BOTH DS=0 (default Tier2Spec) and DS=1 (Tier1Base / tenzza_disable_specializations=true)
with bit-exact DuckDB 1.3.0 CPU parity, zero CPU fallback executions, zero VRAM evictions,
zero VRAM leaks (query_live_bytes == 0 and store_pinned_bytes == 0), and zero Tier-2 token leaks
under DS=1 across all four subsystems:
  1. Byte-Tiled CTA Merge-Path String Copy, Transform & Scan (64 KB outliers in 1M 16B strings).
  2. Batched Segmented Radix Sort for >12B Shared-Prefix VARCHAR (1M 33B-prefix URLs & multi-seg).
  3. 2-Pass Block-Prefix Parallel Window Frames (1M-row single partition, unbounded & bounded).
  4. Hash-Based UNION Distinct and Wide/VARCHAR INTERSECT / EXCEPT (DISTINCT & ALL).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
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
        if "sanitizer" in k.lower() or "sanitizer" in v.lower():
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
    reason="AC-6.3 skew-resistant GPU suite requires a CUDA or ROCm/HIP GPU",
)


def _memory_stats(con: Any) -> dict[str, int]:
    row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in con.description]
    return {cols[i]: int(row[i]) for i in range(len(cols))}


def _open_gpu_conn(db_path: Path, disabled: bool) -> Any:
    con = tenzza.connect(str(db_path), mode="gpu", device=_GPU_DEVICE, read_only=True)
    con.execute("SET tenzza_profile = true")
    con.execute(f"SET tenzza_disable_specializations = {'true' if disabled else 'false'}")
    return con


def _cell_equal(a: Any, b: Any, float_rtol: float = 0.0, float_atol: float = 0.0) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        if a == 0.0 and b == 0.0:
            return True
        if math.isinf(a) or math.isinf(b):
            return a == b
        if float_rtol > 0.0 or float_atol > 0.0:
            return math.isclose(a, b, rel_tol=float_rtol, abs_tol=float_atol)
        return a == b
    return a == b


def _sort_key_cell(v: Any) -> tuple[int, Any]:
    if v is None:
        return (0, 0)
    if isinstance(v, float):
        if math.isnan(v):
            return (2, 0.0)
        if v == 0.0:
            return (1, 0.0)
        return (1, v)
    return (1, v)


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
    *,
    unordered: bool = False,
    float_rtol: float = 0.0,
    float_atol: float = 0.0,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch actual={len(actual)} expected={len(expected)}"
    )
    if unordered:
        actual = sorted(actual, key=lambda r: tuple(_sort_key_cell(c) for c in r))
        expected = sorted(expected, key=lambda r: tuple(_sort_key_cell(c) for c in r))
    for idx, (ra, rb) in enumerate(zip(actual, expected)):
        assert len(ra) == len(rb), f"{ctx}: col count mismatch at row {idx}"
        for c, (va, vb) in enumerate(zip(ra, rb)):
            assert _cell_equal(va, vb, float_rtol=float_rtol, float_atol=float_atol), (
                f"{ctx}: mismatch at row {idx} col {c}: actual={va!r} expected={vb!r}\n"
                f"  actual row  : {ra!r}\n"
                f"  expected row: {rb!r}"
            )


def _run_and_verify(
    gpu_con: Any,
    oracle: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    disabled: bool,
    label: str = "",
    unordered: bool = False,
    float_rtol: float = 0.0,
    float_atol: float = 0.0,
) -> tuple[list[tuple[Any, ...]], dict[str, Any]]:
    storage_before = tenzza.storage_stats(gpu_con)
    evict_before = int(storage_before["eviction_count"])

    actual = gpu_con.execute(sql).fetchall()

    st = tenzza.status(gpu_con)
    assert st.get("selected_engine") == "tenzza", f"{label}: non-GPU engine: {st}"
    assert st.get("support_code") == "SUPPORTED", f"{label}: support_code={st}"
    assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{label}: CPU fallback: {st}"
    assert int(st.get("native_physical_children", 0)) == 0, f"{label}: non-childless plan: {st}"

    storage_after = tenzza.storage_stats(gpu_con)
    assert int(storage_after["eviction_count"]) == evict_before, (
        f"{label}: unexpected eviction before={evict_before} after={storage_after}"
    )

    mem = _memory_stats(gpu_con)
    assert mem["query_live_bytes"] == 0, f"{label}: query VRAM leak: {mem}"
    assert mem["store_pinned_bytes"] == 0, f"{label}: store_pinned_bytes leak: {mem}"

    if disabled:
        raw_prof = gpu_con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
        if raw_prof:
            for tok in FORBIDDEN_TIER2_TOKENS:
                assert tok not in raw_prof, (
                    f"{label}: Tier-2 token {tok!r} leaked under DS=1: {raw_prof}"
                )
        variants_str = " ".join(
            str(st.get(k, "")) for k in ("physical_variant", "support_message")
        )
        for tok in FORBIDDEN_TIER2_TOKENS:
            assert tok not in variants_str, (
                f"{label}: Tier-2 token {tok!r} in status under DS=1: {st}"
            )

    expected = oracle.execute(sql).fetchall()
    _assert_rows_equal(
        actual,
        expected,
        f"{label} (DS={int(disabled)})",
        unordered=unordered,
        float_rtol=float_rtol,
        float_atol=float_atol,
    )
    return actual, st


def _warm_gpu_boost(
    gpu_con: Any,
    sql: str,
    *,
    min_iters: int = 8,
    min_ms: float = 450.0,
    max_ms: float = 1200.0,
    max_iters: int = 256,
) -> None:
    """Burst-warm the GPU out of idle/P8 clocks until WSL2/WDDM stabilizes at P0/P2 boost."""
    if _UNDER_SANITIZER:
        gpu_con.execute(sql).fetchall()
        return
    t_start = time.perf_counter()
    recent: list[float] = []
    iters = 0
    while iters < max_iters:
        t0 = time.perf_counter()
        gpu_con.execute(sql).fetchall()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        iters += 1
        recent.append(dt_ms)
        if len(recent) > 4:
            recent.pop(0)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        if elapsed_ms >= max_ms:
            break
        if iters >= min_iters and elapsed_ms >= min_ms and len(recent) >= 3:
            if max(recent[-3:]) <= min(recent[-3:]) * 1.25 and recent[-1] <= recent[0] * 1.15:
                break


def _bench_median_ms(
    gpu_con: Any,
    sql: str,
    *,
    warmup: int = 8,
    iters: int = 5,
    min_warmup_ms: float = 450.0,
    toggle_profile: bool = True,
) -> float:
    if _UNDER_SANITIZER:
        gpu_con.execute(sql).fetchall()
        t0 = time.perf_counter()
        gpu_con.execute(sql).fetchall()
        return (time.perf_counter() - t0) * 1000.0
    if toggle_profile:
        gpu_con.execute("SET tenzza_profile = false")
    try:
        if min_warmup_ms > 0.0:
            _warm_gpu_boost(gpu_con, sql, min_iters=warmup, min_ms=min_warmup_ms)
        else:
            for _ in range(warmup):
                gpu_con.execute(sql).fetchall()
        ts: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            gpu_con.execute(sql).fetchall()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)
    finally:
        if toggle_profile:
            gpu_con.execute("SET tenzza_profile = true")


@pytest.fixture(scope="module")
def skew_db_paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("p33_skew_ops")
    db_path = tmp / "p33_skew.duckdb"
    oracle_path = tmp / "p33_skew_oracle.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        # 1. String/Gather 1M pure 16B vs 1M + 10x 64KB incompressible outliers
        rng = random.Random(20270101)
        alphabet = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-+=#@"
        big_64k = "".join(rng.choice(alphabet) for _ in range(65536))
        big_64k_hit = big_64k[:32760] + "NEEDLE_99" + big_64k[32769:]

        con.execute(
            """
            CREATE TABLE str_pure_1m AS
            SELECT
                i::BIGINT AS id,
                printf('item_%011d', i) AS s
            FROM range(1000000) t(i);
            """
        )
        con.execute(
            """
            CREATE TABLE str_skew_1m AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i = 550000 THEN ?
                    WHEN i >= 50000 AND (i - 50000) % 100000 = 0 THEN ?
                    ELSE printf('item_%011d', i)
                END AS s
            FROM range(1000000) t(i);
            """,
            [big_64k_hit, big_64k],
        )

        # Edge-case string table: sparse NULLs (>2600 consecutive NULLs), empty strings,
        # multi-byte UTF-8, length-changing Unicode case fold (U+0130, U+023E, U+00DF),
        # and 16KB UTF-8 outlier.
        utf8_outlier = (
            ("AbC_café_日本語_Привет_🚀_" * 400)
            + "İ_ß_Ⱦ_NEEDLE_99_"
            + ("xYz_Αθήνα_🎉_" * 400)
        )
        ascii_outlier = big_64k[:16384]
        con.execute(
            """
            CREATE TABLE str_edge AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i >= 100 AND i < 2800 THEN NULL
                    WHEN i = 0 OR i = 4096 THEN ''
                    WHEN i = 50 THEN ?
                    WHEN i = 2850 THEN ?
                    WHEN i = 2851 THEN 'İ_ß_Ⱦ_ı_abc_XYZ'
                    WHEN i = 2852 THEN 'a中b_utf8_🚀_NEEDLE_99_end'
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 13 = 0 THEN ''
                    WHEN i % 11 = 0 THEN 'Привет_Мир_café_' || i::VARCHAR
                    WHEN i % 7 = 0 THEN 'αβγ_日本語_🎉_' || i::VARCHAR
                    ELSE 'row_' || printf('%06d', i) || '_AbCd'
                END AS s
            FROM range(8192) t(i);
            """,
            [utf8_outlier, ascii_outlier],
        )
        con.execute("CREATE TABLE str_empty (id BIGINT, s VARCHAR);")

        # 2. >12B Shared-Prefix URL Sort (1M rows sharing 33B prefix + multi-segment edge table)
        con.execute(
            """
            CREATE TABLE urls_1m AS
            SELECT
                i::BIGINT AS id,
                'https://subdomain.example.org/v1/page_'
                    || printf('%08d', ((i * 2654435761) % 10000000)::BIGINT)
                    || '_end' AS url
            FROM range(1000000) t(i);
            """
        )
        pfx350 = "https://deep-shared-prefix.example.org/" + ("segment_0123456789/" * 17)
        pfx4200 = "https://ultra-long-prefix.example.org/" + ("chunk_abcdefghij/" * 245)
        con.execute(
            """
            CREATE TABLE sort_edge AS
            SELECT
                i::BIGINT AS id,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    WHEN i % 29 = 0 THEN ''
                    WHEN i < 12000 THEN
                        'https://cluster-' || printf('%02d', i % 8)
                        || '.example.org/api/v2/item_'
                        || printf('%06d', ((i * 1103515245 + 12345) % 5000)::BIGINT)
                    WHEN i < 13000 THEN 'same12prefix' || CASE WHEN i % 3 = 0 THEN '' ELSE '_tail_' || printf('%04d', i % 77) END
                    WHEN i < 14000 THEN ? || printf('%05d', (i * 97) % 1000)
                    WHEN i < 14500 THEN ? || printf('%05d', (i * 53) % 500)
                    WHEN i < 15000 THEN 'short_' || (i % 9)::VARCHAR
                    ELSE 'same12prefix'
                END AS u1,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    ELSE 'https://secondary.example.net/v9/k_' || printf('%06d', (i * 313) % 2000)
                END AS u2
            FROM range(16384) t(i);
            """,
            [pfx350, pfx4200],
        )

        # 3. 1M Single-Partition Window + multi-boundary/type edge table
        con.execute(
            """
            CREATE TABLE win_1m AS
            SELECT
                1::INTEGER AS p,
                i::BIGINT AS id,
                (((i * 1103515245 + 12345) % 2001) - 1000)::BIGINT AS vi,
                ((((i * 2654435761) % 10000) - 5000)::DOUBLE / 128.0) AS vf
            FROM range(1000000) t(i);
            """
        )
        # Partition sizes crossing CTA tile boundaries: 1, 2, 3, 255, 256, 257, 1023, 1024, 1025, 4097
        con.execute(
            """
            CREATE TABLE win_edge AS
            WITH raw AS (
                SELECT i::BIGINT AS seq FROM range(6893) t(i)
            ),
            parts AS (
                SELECT
                    seq,
                    CASE
                        WHEN seq < 1 THEN 1
                        WHEN seq < 3 THEN 2
                        WHEN seq < 6 THEN 3
                        WHEN seq < 261 THEN 4
                        WHEN seq < 517 THEN 5
                        WHEN seq < 774 THEN 6
                        WHEN seq < 1797 THEN 7
                        WHEN seq < 2821 THEN 8
                        WHEN seq < 3846 THEN 9
                        ELSE 10
                    END::INTEGER AS p
                FROM raw
            )
            SELECT
                p,
                seq AS id,
                (seq // 3)::BIGINT AS peer_key,
                CASE WHEN seq % 11 = 0 THEN NULL ELSE (((seq * 37) % 500) - 250)::BIGINT END AS vi,
                CASE
                    WHEN seq % 13 = 0 THEN NULL
                    WHEN seq % 997 = 1 THEN CAST(-0.0 AS DOUBLE)
                    WHEN seq % 997 = 2 THEN CAST(0.0 AS DOUBLE)
                    WHEN seq % 997 = 3 THEN CAST('-Infinity' AS DOUBLE)
                    WHEN seq % 997 = 4 THEN CAST('Infinity' AS DOUBLE)
                    ELSE (((seq * 41) % 1024) - 512)::DOUBLE / 16.0
                END AS vf,
                CASE
                    WHEN seq % 17 = 0 THEN NULL
                    ELSE CAST(((((seq * 19) % 10000) - 5000)::DOUBLE / 100.0) AS DECIMAL(38, 4))
                END AS vd
            FROM parts;
            """
        )
        con.execute("CREATE TABLE win_empty (p INTEGER, id BIGINT, vi BIGINT, vf DOUBLE);")

        # 4. 1M + 1M Wide & VARCHAR SetOps + Edge SetOps (NULL, -0.0/NaN, I128, multiplicities, empty)
        con.execute(
            """
            CREATE TABLE set_l_1m AS
            SELECT
                i::BIGINT AS k1,
                ((i * 7) % 500000)::BIGINT AS k2,
                ((i * 13) % 250000)::BIGINT AS k3,
                printf('val_%07d', i) AS s
            FROM range(1000000) t(i);
            """
        )
        con.execute(
            """
            CREATE TABLE set_r_1m AS
            SELECT
                (i + 500000)::BIGINT AS k1,
                (((i + 500000) * 7) % 500000)::BIGINT AS k2,
                (((i + 500000) * 13) % 250000)::BIGINT AS k3,
                printf('val_%07d', i + 500000) AS s
            FROM range(1000000) t(i);
            """
        )
        long_set_str = "setop_long_payload_" + ("0123456789abcdef" * 256)
        con.execute(
            """
            CREATE TABLE set_edge_l AS
            SELECT
                CASE WHEN i % 17 = 0 THEN NULL ELSE (i % 1200)::BIGINT END AS k1,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 23 = 0 THEN CAST(-0.0 AS DOUBLE)
                    WHEN i % 29 = 0 THEN CAST('NaN' AS DOUBLE)
                    WHEN i % 31 = 0 THEN CAST('Infinity' AS DOUBLE)
                    ELSE ((i % 400) - 200)::DOUBLE / 4.0
                END AS f1,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST((i % 900) - 450 AS DECIMAL(38, 4)) END AS d1,
                CASE
                    WHEN i % 11 = 0 THEN NULL
                    WHEN i % 37 = 0 THEN ''
                    WHEN i % 503 = 0 THEN ? || (i % 5)::VARCHAR
                    ELSE 'str_key_' || printf('%04d', i % 1200)
                END AS s1,
                ((i % 600) * 3)::INTEGER AS k4,
                ((i % 2) = 0) AS b1
            FROM range(8192) t(i);
            """,
            [long_set_str],
        )
        con.execute(
            """
            CREATE TABLE set_edge_r AS
            SELECT
                CASE WHEN i % 17 = 0 THEN NULL ELSE ((i + 400) % 1400)::BIGINT END AS k1,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 23 = 0 THEN CAST(0.0 AS DOUBLE)
                    WHEN i % 29 = 0 THEN CAST('NaN' AS DOUBLE)
                    WHEN i % 31 = 0 THEN CAST('Infinity' AS DOUBLE)
                    ELSE (((i + 400) % 400) - 200)::DOUBLE / 4.0
                END AS f1,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i + 400) % 900) - 450 AS DECIMAL(38, 4)) END AS d1,
                CASE
                    WHEN i % 11 = 0 THEN NULL
                    WHEN i % 37 = 0 THEN ''
                    WHEN i % 503 = 0 THEN ? || (i % 5)::VARCHAR
                    ELSE 'str_key_' || printf('%04d', (i + 400) % 1400)
                END AS s1,
                (((i + 400) % 600) * 3)::INTEGER AS k4,
                (((i + 400) % 2) = 0) AS b1
            FROM range(6144) t(i);
            """,
            [long_set_str],
        )
        con.execute(
            "CREATE TABLE set_empty (k1 BIGINT, f1 DOUBLE, d1 DECIMAL(38, 4), s1 VARCHAR, k4 INTEGER, b1 BOOLEAN);"
        )
        con.execute("CHECKPOINT;")
    finally:
        con.close()
    shutil.copy2(db_path, oracle_path)
    return db_path, oracle_path


# ===========================================================================
# 1. Byte-Tiled CTA Merge-Path String/Gather (64 KB Outlier Skew & Edge Cases)
# ===========================================================================


@pytest.mark.parametrize("disabled", [False, True])
def test_skew_resistant_string_gather_and_preds(skew_db_paths: tuple[Path, Path], monkeypatch, disabled: bool):
    gpu_db, oracle_db = skew_db_paths
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    oracle = duckdb.connect(str(oracle_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(gpu_db, disabled)
    try:
        # Warm GPU residency
        gpu.execute("SELECT COUNT(id), SUM(STRLEN(s)) FROM str_pure_1m").fetchall()
        gpu.execute("SELECT COUNT(id), SUM(STRLEN(s)) FROM str_skew_1m").fetchall()

        # Parity + < 2x outlier skew penalty on 1M 16B vs 1M 16B + 10x 64KB incompressible outliers
        long_pat = "AbCdEfGhIjKlMnOp" * 32  # 512B scalar pattern
        skew_checks: list[tuple[str, str, bool]] = [
            ("store_gather_filter", "SELECT COUNT(s), SUM(STRLEN(s)) FROM (SELECT s FROM {T} WHERE (id & 1) = 0)", True),
            ("flat_substr_slice", "SELECT SUM(STRLEN(SUBSTRING(s, 1, 100000))) FROM {T}", True),
            ("flat_gather", "SELECT SUM(STRLEN(x)) FROM (SELECT SUBSTRING(s, 1, 100000) AS x, id FROM {T}) WHERE (id & 1) = 0", True),
            ("flat_length_utf8", "SELECT SUM(LENGTH(SUBSTRING(s, 1, 100000))) FROM {T}", True),
            ("flat_like_wc", "SELECT COUNT(*) FROM {T} WHERE SUBSTRING(s, 1, 100000) LIKE '%NEEDLE_99%'", True),
            ("flat_like_multi", "SELECT COUNT(*) FROM {T} WHERE SUBSTRING(s, 1, 100000) LIKE '%NEEDLE%99%'", True),
            ("flat_contains", "SELECT COUNT(*) FROM {T} WHERE CONTAINS(SUBSTRING(s, 1, 100000), 'NEEDLE_99')", True),
            ("flat_eq_short", "SELECT COUNT(*) FROM {T} WHERE SUBSTRING(s, 1, 100000) = 'item_00000500000'", True),
            ("flat_eq_512", f"SELECT COUNT(*) FROM {{T}} WHERE SUBSTRING(s, 1, 100000) = '{long_pat}'", True),
            ("flat_strpos", "SELECT SUM(STRPOS(SUBSTRING(s, 1, 100000), 'NEEDLE_99')) FROM {T}", True),
            # Note: under DS=0 flat UPPER/LOWER hits Byte-Tiled string_flat_transforms.hip (< 2x);
            # under DS=1 Tier1Base routes UPPER/LOWER to unicode_case.hip (still verified for bit-exact parity + 0 leaks).
            ("flat_upper", "SELECT SUM(STRLEN(UPPER(SUBSTRING(s, 1, 100000)))) FROM {T}", not disabled),
            ("flat_lower", "SELECT SUM(STRLEN(LOWER(SUBSTRING(s, 1, 100000)))) FROM {T}", not disabled),
        ]

        # Run GPU skew-ratio timing BEFORE heavy CPU oracle queries so GPU stays at boost clocks.
        if not _UNDER_SANITIZER:
            gpu.execute("SET tenzza_profile = false")
            try:
                _warm_gpu_boost(gpu, "SELECT SUM(STRLEN(SUBSTRING(s, 1, 100000))) FROM str_skew_1m")
                for name, tmpl, check_ratio in skew_checks:
                    if not check_ratio:
                        continue
                    q_pure = tmpl.format(T="str_pure_1m")
                    q_skew = tmpl.format(T="str_skew_1m")
                    t_pure = _bench_median_ms(
                        gpu, q_pure, warmup=3, iters=5, min_warmup_ms=0.0, toggle_profile=False
                    )
                    t_skew = _bench_median_ms(
                        gpu, q_skew, warmup=3, iters=5, min_warmup_ms=0.0, toggle_profile=False
                    )
                    ratio = t_skew / max(t_pure, 1e-6)
                    assert ratio < 2.0, (
                        f"{name} (DS={int(disabled)}): 64KB outlier skew penalty {ratio:.2f}x >= 2.0x "
                        f"(pure={t_pure:.2f}ms, skew={t_skew:.2f}ms)"
                    )
            finally:
                gpu.execute("SET tenzza_profile = true")

        for name, tmpl, _ in skew_checks:
            q_pure = tmpl.format(T="str_pure_1m")
            q_skew = tmpl.format(T="str_skew_1m")
            _run_and_verify(gpu, oracle, q_pure, disabled=disabled, label=f"{name}_pure")
            _run_and_verify(gpu, oracle, q_skew, disabled=disabled, label=f"{name}_skew")

        # Edge cases: sparse NULLs (>2600 consecutive NULLs), UTF-8 multi-byte, length-changing case fold,
        # empty strings, wildcard '_' over multi-byte UTF-8, and empty table.
        edge_queries = [
            "SELECT COUNT(s), SUM(LENGTH(s)), SUM(STRLEN(s)) FROM str_edge",
            "SELECT id, UPPER(SUBSTRING(s, 1, 100000)) FROM str_edge WHERE id IN (0, 50, 150, 2850, 2851, 2852, 4096) ORDER BY id",
            "SELECT id, LOWER(SUBSTRING(s, 1, 100000)) FROM str_edge WHERE id IN (0, 50, 150, 2850, 2851, 2852, 4096) ORDER BY id",
            "SELECT SUM(STRLEN(UPPER(SUBSTRING(s, 1, 100000)))), SUM(STRLEN(LOWER(SUBSTRING(s, 1, 100000)))) FROM str_edge",
            "SELECT COUNT(*) FROM str_edge WHERE SUBSTRING(s, 1, 100000) LIKE '%NEEDLE_99%'",
            "SELECT COUNT(*) FROM str_edge WHERE SUBSTRING(s, 1, 100000) LIKE 'a_b_utf8_%'",
            "SELECT COUNT(*) FROM str_edge WHERE SUBSTRING(s, 1, 100000) ILIKE '%needle_99%'",
            "SELECT COUNT(*) FROM str_edge WHERE SUBSTRING(s, 1, 100000) NOT LIKE '%café%'",
            "SELECT SUM(STRPOS(SUBSTRING(s, 1, 100000), 'NEEDLE_99')) FROM str_edge",
            "SELECT id, LEFT(s, 12), RIGHT(s, 12) FROM str_edge WHERE id IN (0, 50, 150, 2851, 2852) ORDER BY id",
            "SELECT COUNT(*), SUM(LENGTH(s)), SUM(STRLEN(UPPER(s))) FROM str_empty",
        ]
        for idx, sql in enumerate(edge_queries):
            _run_and_verify(gpu, oracle, sql, disabled=disabled, label=f"str_edge_{idx}")
    finally:
        gpu.close()
        oracle.close()


# ===========================================================================
# 2. Batched Segmented Radix Sort for >12B Shared-Prefix VARCHAR
# ===========================================================================


@pytest.mark.parametrize("disabled", [False, True])
def test_batched_segmented_radix_long_varchar_sort(skew_db_paths: tuple[Path, Path], monkeypatch, disabled: bool):
    gpu_db, oracle_db = skew_db_paths
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    oracle = duckdb.connect(str(oracle_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(gpu_db, disabled)
    try:
        gpu.execute("SELECT COUNT(id), SUM(STRLEN(url)) FROM urls_1m").fetchall()

        # 1M rows, 100% identical 33-byte URL prefix — full ORDER BY (non-TopN via large OFFSET/LIMIT)
        url_queries = [
            ("url_1m_asc", "SELECT SUM(id) FROM (SELECT id FROM urls_1m ORDER BY url ASC, id ASC OFFSET 100000 LIMIT 900000)"),
            ("url_1m_desc", "SELECT SUM(id) FROM (SELECT id FROM urls_1m ORDER BY url DESC, id ASC OFFSET 100000 LIMIT 900000)"),
            ("url_1m_sample", "SELECT id, url FROM urls_1m ORDER BY url ASC, id ASC OFFSET 500000 LIMIT 16"),
            ("url_1m_desc_sample", "SELECT id, url FROM urls_1m ORDER BY url DESC, id DESC OFFSET 500000 LIMIT 16"),
        ]
        # Measure GPU segmented radix latency BEFORE heavy CPU oracle queries (prevents P8 clock-down).
        if not _UNDER_SANITIZER:
            t_sort = _bench_median_ms(gpu, url_queries[0][1])
            # Batched Segmented Radix runs 1M shared-33B-prefix URLs in ~2.5-4ms vs >15ms MergeSortPairs
            assert t_sort < 15.0, (
                f"url_1m_asc (DS={int(disabled)}): segmented radix sort too slow ({t_sort:.2f}ms >= 15ms)"
            )

        for name, sql in url_queries:
            _run_and_verify(gpu, oracle, sql, disabled=disabled, label=name)

        # Edge cases: multi-segment giant runs (8 distinct 36B prefixes -> Pass 2 seg_id sort),
        # NULLS FIRST/LAST, mixed <=12B/>12B/''/NULL, 350B shared prefix, 4200B residual fallback,
        # and multi-key (VARCHAR, VARCHAR, BIGINT) stability.
        sort_edge_queries = [
            "SELECT id, u1 FROM sort_edge ORDER BY u1 ASC NULLS FIRST, id ASC LIMIT 64",
            "SELECT id, u1 FROM sort_edge ORDER BY u1 ASC NULLS LAST, id ASC OFFSET 6000 LIMIT 64",
            "SELECT id, u1 FROM sort_edge ORDER BY u1 DESC NULLS FIRST, id ASC OFFSET 2000 LIMIT 64",
            "SELECT id, u1 FROM sort_edge ORDER BY u1 DESC NULLS LAST, id DESC OFFSET 12000 LIMIT 64",
            "SELECT id, u1, u2 FROM sort_edge ORDER BY u1 ASC NULLS LAST, u2 DESC NULLS FIRST, id ASC OFFSET 4000 LIMIT 64",
            "SELECT SUM(id) FROM (SELECT id FROM sort_edge ORDER BY u1 ASC, u2 ASC, id ASC OFFSET 1000 LIMIT 14000)",
            "SELECT id, s FROM str_empty ORDER BY s ASC, id ASC",
        ]
        for idx, sql in enumerate(sort_edge_queries):
            _run_and_verify(gpu, oracle, sql, disabled=disabled, label=f"sort_edge_{idx}")
    finally:
        gpu.close()
        oracle.close()


# ===========================================================================
# 3. 2-Pass Block-Prefix Parallel Window Frames (1M Single Partition & Edges)
# ===========================================================================


@pytest.mark.parametrize("disabled", [False, True])
def test_two_pass_block_prefix_parallel_window(skew_db_paths: tuple[Path, Path], monkeypatch, disabled: bool):
    gpu_db, oracle_db = skew_db_paths
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    oracle = duckdb.connect(str(oracle_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(gpu_db, disabled)
    try:
        gpu.execute("SELECT SUM(p), SUM(id), SUM(vi), SUM(vf) FROM win_1m").fetchall()

        # 1M rows in ONE single partition: unbounded prefix & halo-tiled bounded sliding frames
        win_1m_queries = [
            (
                "win_1m_unb_sum_cnt_i64",
                "SELECT SUM(s), SUM(c) FROM ("
                "  SELECT SUM(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS s,"
                "         COUNT(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS c"
                "  FROM win_1m)",
                0.0,
            ),
            (
                "win_1m_unb_avg_f64",
                "SELECT SUM(a) FROM ("
                "  SELECT AVG(vf) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS a"
                "  FROM win_1m)",
                1e-7,
            ),
            (
                "win_1m_unb_minmax",
                "SELECT SUM(mn + mx) FROM ("
                "  SELECT MIN(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS mn,"
                "         MAX(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS mx"
                "  FROM win_1m)",
                0.0,
            ),
            (
                "win_1m_bnd_10_10_sum_avg",
                "SELECT SUM(s), SUM(a) FROM ("
                "  SELECT SUM(vf) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS s,"
                "         AVG(vf) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS a"
                "  FROM win_1m)",
                1e-7,
            ),
            (
                "win_1m_bnd_10_10_minmax",
                "SELECT SUM(mn + mx) FROM ("
                "  SELECT MIN(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS mn,"
                "         MAX(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS mx"
                "  FROM win_1m)",
                0.0,
            ),
            (
                "win_1m_bnd_50_50_sum",
                "SELECT SUM(s) FROM ("
                "  SELECT SUM(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 50 PRECEDING AND 50 FOLLOWING) AS s"
                "  FROM win_1m)",
                0.0,
            ),
            (
                "win_1m_empty_tail_frame",
                "SELECT COUNT(s), SUM(s) FROM ("
                "  SELECT SUM(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 5 FOLLOWING AND 10 FOLLOWING) AS s"
                "  FROM win_1m)",
                0.0,
            ),
        ]
        # Measure GPU 2-pass window latency BEFORE heavy CPU oracle queries (prevents P8 clock-down).
        if not _UNDER_SANITIZER:
            t_win = _bench_median_ms(gpu, win_1m_queries[0][1])
            assert t_win < 15.0, (
                f"win_1m_unb_sum_cnt_i64 (DS={int(disabled)}): too slow ({t_win:.2f}ms >= 15ms)"
            )

        for name, sql, rtol in win_1m_queries:
            _run_and_verify(
                gpu, oracle, sql, disabled=disabled, label=name,
                float_rtol=rtol, float_atol=1e-6 if rtol > 0 else 0.0,
            )

        # Edge cases: tile-boundary partition sizes (1..4097), NULLs, DECIMAL(38,4)/I128,
        # special floats (-0.0, +0.0, +/-Inf), RANGE peers, and empty table.
        win_edge_queries = [
            (
                "win_edge_unb_multi_part",
                "SELECT p, id,"
                "  SUM(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),"
                "  COUNT(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),"
                "  MIN(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),"
                "  MAX(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
                " FROM win_edge ORDER BY p, id",
                0.0,
            ),
            (
                "win_edge_dec128_unb_and_bnd",
                "SELECT p, id,"
                "  SUM(vd) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),"
                "  MIN(vd) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 8 PRECEDING AND 8 FOLLOWING),"
                "  MAX(vd) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 8 PRECEDING AND 8 FOLLOWING)"
                " FROM win_edge ORDER BY p, id",
                0.0,
            ),
            (
                "win_edge_f64_specials",
                "SELECT p, id,"
                "  MIN(vf) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING),"
                "  MAX(vf) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING)"
                " FROM win_edge ORDER BY p, id",
                0.0,
            ),
            (
                "win_edge_range_peers",
                "SELECT p, id,"
                "  SUM(vi) OVER (PARTITION BY p ORDER BY peer_key RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),"
                "  COUNT(vi) OVER (PARTITION BY p ORDER BY peer_key RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
                " FROM win_edge ORDER BY p, id",
                0.0,
            ),
            (
                "win_edge_empty",
                "SELECT SUM(vi) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM win_empty",
                0.0,
            ),
        ]
        for name, sql, rtol in win_edge_queries:
            _run_and_verify(gpu, oracle, sql, disabled=disabled, label=name, float_rtol=rtol)
    finally:
        gpu.close()
        oracle.close()


# ===========================================================================
# 4. Hash-Based UNION Distinct & Wide/VARCHAR INTERSECT / EXCEPT
# ===========================================================================


@pytest.mark.parametrize("disabled", [False, True])
def test_hash_union_intersect_except_wide_and_edges(skew_db_paths: tuple[Path, Path], monkeypatch, disabled: bool):
    gpu_db, oracle_db = skew_db_paths
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    oracle = duckdb.connect(str(oracle_db), read_only=True, config={"threads": "4"})
    gpu = _open_gpu_conn(gpu_db, disabled)
    try:
        gpu.execute("SELECT SUM(k1), SUM(k2), SUM(k3), SUM(STRLEN(s)) FROM set_l_1m").fetchall()
        gpu.execute("SELECT SUM(k1), SUM(k2), SUM(k3), SUM(STRLEN(s)) FROM set_r_1m").fetchall()

        # 1M + 1M wide & VARCHAR SetOps
        set_1m_queries = [
            ("set_1m_union_i64", "SELECT COUNT(*), SUM(k1) FROM (SELECT k1 FROM set_l_1m UNION SELECT k1 FROM set_r_1m)"),
            ("set_1m_union_wide", "SELECT COUNT(*), SUM(k1), SUM(STRLEN(s)) FROM (SELECT k1, k2, k3, s FROM set_l_1m UNION SELECT k1, k2, k3, s FROM set_r_1m)"),
            ("set_1m_intersect_wide", "SELECT COUNT(*), SUM(k1), SUM(STRLEN(s)) FROM (SELECT k1, k2, k3, s FROM set_l_1m INTERSECT SELECT k1, k2, k3, s FROM set_r_1m)"),
            ("set_1m_except_wide", "SELECT COUNT(*), SUM(k1), SUM(STRLEN(s)) FROM (SELECT k1, k2, k3, s FROM set_l_1m EXCEPT SELECT k1, k2, k3, s FROM set_r_1m)"),
            ("set_1m_intersect_all", "SELECT COUNT(*), SUM(k1), SUM(STRLEN(s)) FROM (SELECT k1, k2, k3, s FROM set_l_1m INTERSECT ALL SELECT k1, k2, k3, s FROM set_r_1m)"),
            ("set_1m_except_all", "SELECT COUNT(*), SUM(k1), SUM(STRLEN(s)) FROM (SELECT k1, k2, k3, s FROM set_l_1m EXCEPT ALL SELECT k1, k2, k3, s FROM set_r_1m)"),
        ]
        # Measure GPU hash SetOp latency BEFORE 6 heavy 2M-row CPU oracle calls (prevents P8 clock-down).
        if not _UNDER_SANITIZER:
            t_union = _bench_median_ms(gpu, set_1m_queries[1][1])
            t_inter = _bench_median_ms(gpu, set_1m_queries[2][1])
            assert t_union < 15.0, f"set_1m_union_wide (DS={int(disabled)}): {t_union:.2f}ms >= 15ms"
            assert t_inter < 15.0, f"set_1m_intersect_wide (DS={int(disabled)}): {t_inter:.2f}ms >= 15ms"

        for name, sql in set_1m_queries:
            _run_and_verify(gpu, oracle, sql, disabled=disabled, label=name)

        # Edge cases: SQL IS NOT DISTINCT FROM (NULL==NULL, -0.0==+0.0, NaN==NaN), DECIMAL/I128,
        # 6-col wide keys, 4KB VARCHAR payloads, asymmetric multiplicities, empty LHS / empty RHS.
        cols = "k1, f1, d1, s1, k4, b1"
        set_edge_queries = [
            ("edge_union_6c", f"SELECT {cols} FROM set_edge_l UNION SELECT {cols} FROM set_edge_r"),
            ("edge_intersect_6c", f"SELECT {cols} FROM set_edge_l INTERSECT SELECT {cols} FROM set_edge_r"),
            ("edge_except_6c", f"SELECT {cols} FROM set_edge_l EXCEPT SELECT {cols} FROM set_edge_r"),
            ("edge_intersect_all_6c", f"SELECT {cols} FROM set_edge_l INTERSECT ALL SELECT {cols} FROM set_edge_r"),
            ("edge_except_all_6c", f"SELECT {cols} FROM set_edge_l EXCEPT ALL SELECT {cols} FROM set_edge_r"),
            ("edge_union_null_str", "SELECT s1 FROM set_edge_l UNION SELECT s1 FROM set_edge_r"),
            ("edge_intersect_f64_canon", "SELECT f1 FROM set_edge_l INTERSECT SELECT f1 FROM set_edge_r"),
            ("edge_except_all_empty_rhs", f"SELECT {cols} FROM set_edge_l EXCEPT ALL SELECT {cols} FROM set_empty"),
            ("edge_except_empty_rhs", f"SELECT {cols} FROM set_edge_l EXCEPT SELECT {cols} FROM set_empty"),
            ("edge_union_empty_lhs", f"SELECT {cols} FROM set_empty UNION SELECT {cols} FROM set_edge_r"),
            ("edge_intersect_empty_rhs", f"SELECT {cols} FROM set_edge_l INTERSECT SELECT {cols} FROM set_empty"),
            ("edge_union_both_empty", f"SELECT {cols} FROM set_empty UNION SELECT {cols} FROM set_empty"),
            ("edge_except_all_self", f"SELECT {cols} FROM set_edge_l EXCEPT ALL SELECT {cols} FROM set_edge_l"),
        ]
        for name, sql in set_edge_queries:
            _run_and_verify(gpu, oracle, sql, disabled=disabled, label=name, unordered=True)
    finally:
        gpu.close()
        oracle.close()
