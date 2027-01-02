# SPDX-License-Identifier: Apache-2.0
"""AC-6.1 verification suite: Skew-resistant aggregation (A4, A5, A1/A2) and
single-pass GPU A5StreamGatherVarchar across DS=0 and DS=1.

Verifies:
  1. Exact DuckDB 1.3.0 CPU parity on Uniform, 90% single heavy-hitter, and Zipf (s=1.5)
     distributions across A4 (int, multi-key 128-bit, VARCHAR, nullable keys/values,
     COUNT(*)/COUNT(col)/SUM(I128 overflow-safe)/AVG/MIN/MAX/ANY_VALUE/BIT_AND/OR/XOR,
     FILTER (WHERE ...), VARCHAR MIN/MAX), A1/A2 (DS=0), and A5 (high-NDV + heavy-hitter
     partition + VARCHAR keys + COUNT(DISTINCT)).
  2. Skew resilience (AC-6.1): Heavy-hitter (90% single key) latency <= 1.5x Uniform latency
     in BOTH DS=0 and DS=1 for A4 and A5 (and A1/A2 in DS=0), with 0 CPU fallbacks,
     0 evictions, query_live_bytes == 0, store_pinned_bytes == 0, and 0 Tier-2 leaks under DS=1.
  3. Single-pass GPU A5StreamGatherVarchar (<= 2 GPU syncs total, GPU ExclusiveSum + vectorized
     gather, zero 16K per-chunk host sync storm) — structural + live GPU verification.
  4. Tight-VRAM (TENZZA_VRAM_BUDGET_MB) graceful execution on both heavy-hitter and uniform
     high-NDV workloads with 0 OOM crash and 0 memory leaks.
"""

from __future__ import annotations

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
import tenzza
from tenzza._probe import detect_gpu_device

REPO_ROOT = Path(__file__).resolve().parents[1]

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
    "expr.e0",
    "expr.e1_lift",
    "expr.e2_tilelang_aot",
)


def _require_gpu() -> str:
    raw = os.getenv("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        pytest.skip("GPU required (TENZZA_TEST_DEVICE=cpu)")
    dev = raw or detect_gpu_device()
    if not dev or dev == "cpu":
        pytest.skip("GPU required")
    return dev


def _read_mem_stats(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    assert len(rows) == 1
    return {k: int(v) for k, v in zip(cols, rows[0]) if isinstance(v, (int, float))}


def _assert_gpu_clean(
    con: duckdb.DuckDBPyConnection,
    ev_before: int,
    disabled: int,
    expected_variant: str | None,
    ctx: str,
    *,
    check_zero_evictions: bool = True,
) -> dict[str, Any]:
    st = tenzza.status(con)
    assert st["selected_engine"] == "tenzza", (ctx, st)
    assert int(st["cpu_fallback_executions"]) == 0, (ctx, st)
    if expected_variant is not None:
        assert st.get("physical_variant") == expected_variant, (ctx, st)
    sstats = tenzza.storage_stats(con)
    if check_zero_evictions:
        assert int(sstats.get("eviction_count", 0)) == ev_before, (ctx, sstats)
    mstats = _read_mem_stats(con)
    assert int(mstats["query_live_bytes"]) == 0, (ctx, mstats)
    if "store_pinned_bytes" in mstats:
        assert int(mstats["store_pinned_bytes"]) == 0, (ctx, mstats)
    if disabled == 1:
        prof = ""
        try:
            prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0] or ""
        except Exception:
            prof = ""
        haystack = " ".join(
            [str(st.get("chosen_variant", "")), str(st.get("physical_variant", "")), prof]
        )
        for tok in FORBIDDEN_TIER2_TOKENS:
            assert tok not in haystack, f"{ctx}: Tier-2 leak {tok!r} under DS=1: {st}"
    return sstats


def _assert_cell_equal(actual: Any, expected: Any, ctx: str, float_rtol: float = 1e-9) -> None:
    if expected is None:
        assert actual is None, f"{ctx}: expected None, got {actual!r}"
        return
    if isinstance(expected, float):
        assert isinstance(actual, float), f"{ctx}: expected float, got {actual!r}"
        if math.isnan(expected):
            assert math.isnan(actual), f"{ctx}: expected NaN, got {actual!r}"
            return
        assert math.isclose(actual, expected, rel_tol=float_rtol, abs_tol=1e-9), (
            f"{ctx}: {actual!r} != {expected!r}"
        )
        return
    assert actual == expected, f"{ctx}: {actual!r} != {expected!r}"


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
    float_rtol: float = 1e-9,
) -> None:
    assert len(actual) == len(expected), f"{ctx}: len {len(actual)} != {len(expected)}"
    for ri, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}[row {ri}]: width {len(ar)} != {len(er)}"
        for ci, (a, e) in enumerate(zip(ar, er)):
            _assert_cell_equal(a, e, f"{ctx}[row {ri}, col {ci}]", float_rtol=float_rtol)


def _build_tzdb(
    tmp_path: Path,
    device: str,
    name: str,
    create_sql: str,
    insert_sql: str,
    rg_size: int = 65536,
) -> tuple[Path, Path]:
    src = tmp_path / f"{name}_src.db"
    shell = tmp_path / f"{name}.db"
    with duckdb.connect(str(src), config={"threads": 4}) as cpu:
        cpu.execute(create_sql)
        cpu.execute(insert_sql)
        cpu.execute("CHECKPOINT")
    with duckdb.connect(str(shell), config={"threads": 2}) as db:
        db.execute(create_sql)
        db.execute("CHECKPOINT")
    with tenzza.connect(str(src), mode="auto", device=device, cpu_threads=4) as writer:
        writer.execute(f"COPY {name} TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza, RG_SIZE {rg_size})")
    return src, shell


def _median_ms(con: duckdb.DuckDBPyConnection, sql: str, reps: int = 5) -> float:
    con.execute(sql).fetchall()  # warmup
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


@pytest.fixture(scope="module")
def parity_dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, Path, Path]:
    """200K-row rich dataset covering Uniform, 90% heavy-hitter, Zipf s=1.5, NULLs, I128, VARCHAR."""
    dev = _require_gpu()
    td = tmp_path_factory.mktemp("skew_parity")
    create_sql = """
        CREATE TABLE skew_p (
            id BIGINT NOT NULL,
            k_unif_16 INTEGER,
            k_heavy_16 INTEGER,
            k_zipf INTEGER,
            k_unif_60k INTEGER NOT NULL,
            k_heavy_60k INTEGER NOT NULL,
            k_m1 BIGINT,
            k_m2 BIGINT,
            k_unif_str VARCHAR,
            k_heavy_str VARCHAR,
            v_i64 BIGINT,
            v_big BIGINT,
            v_f64 DOUBLE,
            v_bits INTEGER,
            v_str VARCHAR,
            flt INTEGER NOT NULL,
            dist_v INTEGER
        )
    """
    # Exact Zipf s=1.5 via inverse CDF power-law mapping u = ((hash) % 1000000 + 1)/1000000 -> floor(u^(-1/1.5))
    insert_sql = """
        INSERT INTO skew_p
        SELECT
            i AS id,
            CASE WHEN i % 1009 = 0 THEN NULL ELSE CAST(((i * 2654435761) >> 4) % 16 AS INTEGER) END AS k_unif_16,
            CASE WHEN i % 1009 = 0 THEN NULL
                 WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 3
                 ELSE CAST(((i * 2654435761) >> 4) % 16 AS INTEGER) END AS k_heavy_16,
            CASE WHEN i % 2003 = 0 THEN NULL
                 ELSE CAST(LEAST(4095, FLOOR(POWER((((((i * 1103515245 + 12345) & 1048575) + 1.0) / 1048576.0)), -1.0 / 1.5))) AS INTEGER) END AS k_zipf,
            CAST(((i * 2654435761) >> 2) % 60000 AS INTEGER) AS k_unif_60k,
            CASE WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 7
                 ELSE CAST(((i * 2654435761) >> 2) % 60000 AS INTEGER) END AS k_heavy_60k,
            CASE WHEN i % 1511 = 0 THEN NULL
                 WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 1000000007
                 ELSE CAST(((i * 2654435761) >> 2) % 12000 AS BIGINT) * 1000000007 END AS k_m1,
            CASE WHEN i % 1777 = 0 THEN NULL
                 WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 2000000011
                 ELSE CAST(((i * 1664525) >> 4) % 32 AS BIGINT) * 2000000011 END AS k_m2,
            CASE WHEN i % 2503 = 0 THEN NULL
                 ELSE 'ku_' || CAST(((i * 2654435761) >> 2) % 50000 AS VARCHAR) || '_payload_0123456789' END AS k_unif_str,
            CASE WHEN i % 2503 = 0 THEN NULL
                 WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 'heavy_hot_key_0000_payload_0123456789'
                 ELSE 'kh_' || CAST(((i * 2654435761) >> 2) % 50000 AS VARCHAR) || '_payload_0123456789' END AS k_heavy_str,
            CASE WHEN i % 17 = 0 THEN NULL ELSE CAST((i % 1000) - 500 AS BIGINT) END AS v_i64,
            CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(500000000000000 AS BIGINT) + CAST(i % 10000 AS BIGINT) END AS v_big,
            CASE WHEN i % 23 = 0 THEN NULL ELSE CAST((i % 1000) - 250 AS DOUBLE) * 0.125 END AS v_f64,
            CASE WHEN i % 29 = 0 THEN NULL ELSE CAST((i % 255) + 1 AS INTEGER) END AS v_bits,
            CASE WHEN i % 31 = 0 THEN NULL ELSE 'val_' || CAST(((i * 1664525) >> 4) % 500 AS VARCHAR) END AS v_str,
            CAST(i % 5 AS INTEGER) AS flt,
            CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(i % 16 AS INTEGER) END AS dist_v
        FROM range(200000) t(i)
    """
    src, shell = _build_tzdb(td, dev, "skew_p", create_sql, insert_sql)
    return dev, src, shell


@pytest.fixture(scope="module")
def perf_dataset(tmp_path_factory: pytest.TempPathFactory):
    """2.5M-row benchmark dataset for AC-6.1 heavy-hitter (90% single key) <= 1.5x Uniform latency."""
    dev = _require_gpu()
    td = tmp_path_factory.mktemp("skew_perf")
    create_sql = """
        CREATE TABLE skew_b (
            k_unif_16 INTEGER NOT NULL,
            k_heavy_16 INTEGER NOT NULL,
            k_unif_512 INTEGER NOT NULL,
            k_heavy_512 INTEGER NOT NULL,
            k_unif_200k INTEGER NOT NULL,
            k_heavy_200k INTEGER NOT NULL,
            k_zipf_200k INTEGER NOT NULL,
            k_unif_str VARCHAR NOT NULL,
            k_heavy_str VARCHAR NOT NULL,
            v_big BIGINT NOT NULL,
            v_f64 DOUBLE NOT NULL
        )
    """
    insert_sql = """
        INSERT INTO skew_b
        SELECT
            CAST(((i * 2654435761) >> 4) % 16 AS INTEGER) AS k_unif_16,
            CASE WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 3
                 ELSE CAST(((i * 2654435761) >> 4) % 16 AS INTEGER) END AS k_heavy_16,
            CAST(((i * 2654435761) >> 4) % 512 AS INTEGER) AS k_unif_512,
            CASE WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 7
                 ELSE CAST(((i * 2654435761) >> 4) % 512 AS INTEGER) END AS k_heavy_512,
            CAST(((i * 2654435761) >> 2) % 200000 AS INTEGER) AS k_unif_200k,
            CASE WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 7
                 ELSE CAST(((i * 2654435761) >> 2) % 200000 AS INTEGER) END AS k_heavy_200k,
            CAST(LEAST(199999, FLOOR(POWER((((((i * 1103515245 + 12345) & 1048575) + 1.0) / 1048576.0)), -1.0 / 1.5))) AS INTEGER) AS k_zipf_200k,
            'ku_' || CAST(((i * 2654435761) >> 2) % 100000 AS VARCHAR) || '_long_payload_abcdef0123456789' AS k_unif_str,
            CASE WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 'heavy_key_0000_long_payload_abcdef0123456789'
                 ELSE 'ku_' || CAST(((i * 2654435761) >> 2) % 100000 AS VARCHAR) || '_long_payload_abcdef0123456789' END AS k_heavy_str,
            CAST((i % 100000) AS BIGINT) * 100000000000 AS v_big,
            CAST((i % 1000) AS DOUBLE) * 0.125 AS v_f64
        FROM range(2500000) t(i)
    """
    src, shell = _build_tzdb(td, dev, "skew_b", create_sql, insert_sql)
    yield dev, src, shell
    # Evict large 2.5M-row benchmark columns from the process-global resident store on teardown
    # so subsequent tight-VRAM tests in the same pytest process start with clean VRAM headroom.
    prev_budget = os.environ.get("TENZZA_VRAM_BUDGET_MB")
    prev_fv = os.environ.get("TENZZA_FORCE_VARIANT")
    try:
        os.environ["TENZZA_VRAM_BUDGET_MB"] = "8"
        os.environ.pop("TENZZA_FORCE_VARIANT", None)
        tiny_src = td / "evict_src.db"
        tiny_shell = td / "evict.db"
        _build_tzdb(
            td,
            dev,
            "evict_tbl",
            "CREATE TABLE evict_tbl (x INTEGER NOT NULL)",
            "INSERT INTO evict_tbl VALUES (1), (2), (3), (4)",
        )
        with tenzza.connect(str(td / "evict_tbl.db"), device=dev, mode="gpu", read_only=True, cpu_threads=2) as con:
            con.execute("SELECT COUNT(*), SUM(x) FROM evict_tbl").fetchall()
    except Exception:
        pass
    finally:
        if prev_budget is None:
            os.environ.pop("TENZZA_VRAM_BUDGET_MB", None)
        else:
            os.environ["TENZZA_VRAM_BUDGET_MB"] = prev_budget
        if prev_fv is None:
            os.environ.pop("TENZZA_FORCE_VARIANT", None)
        else:
            os.environ["TENZZA_FORCE_VARIANT"] = prev_fv


def test_a5_stream_gather_varchar_single_pass_structure() -> None:
    """Structural contract: A5StreamGatherVarchar uses GPU ExclusiveSum + vectorized copy in <= 2 syncs."""
    src_path = REPO_ROOT / "engine/ops/agg/agg_radix_partition_a5.hip"
    src = src_path.read_text(encoding="utf-8")
    m = re.search(
        r"int32_t A5StreamGatherVarchar\(.*?\n\}\n",
        src,
        flags=re.DOTALL,
    )
    assert m is not None, "A5StreamGatherVarchar not found in agg_radix_partition_a5.hip"
    body = m.group(0)
    assert "tenzza::runtime::prim::ExclusiveSum" in body, "Must use GPU ExclusiveSum"
    assert "A5VarcharMetaAndValidKernel" in body, "Must compute lengths/validity on GPU"
    assert "A5VarcharCopyVecKernel" in body, "Must copy VARCHAR bytes via vectorized GPU kernel"
    assert "16384ULL" not in body, "Legacy 16K per-chunk host sync storm must be removed"
    sync_calls = len(re.findall(r"hipStreamSynchronize\s*\(", body))
    assert sync_calls <= 2, f"Expected <= 2 hipStreamSynchronize sites in A5StreamGatherVarchar, got {sync_calls}"


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_skew_parity_a4_and_a5(
    parity_dataset: tuple[str, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Exact DuckDB 1.3.0 CPU parity on heavy-hitter (90% single key), Zipf s=1.5, NULLs,
    FILTER (WHERE ...), I128 wide SUM, AVG, MIN/MAX, BIT_AND/OR/XOR, ANY_VALUE, VARCHAR keys/aggs,
    and COUNT(DISTINCT) across A4 and A5 in BOTH DS=0 and DS=1.
    """
    dev, src, shell = parity_dataset
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    queries: list[tuple[str, str, str]] = [
        # A4: heavy-hitter 16 groups + NULL keys/vals + I128 wide sum + FILTER + BIT_*
        (
            "a4_heavy16_full",
            "agg.a4_global_hash",
            """
            SELECT k_heavy_16,
                   COUNT(*) AS c_star,
                   COUNT(v_i64) AS c_col,
                   SUM(v_big) AS s_i128,
                   AVG(v_f64) AS a_f64,
                   MIN(v_big) AS mn_big,
                   MAX(v_big) AS mx_big,
                   BIT_AND(v_bits) AS b_and,
                   BIT_OR(v_bits) AS b_or,
                   BIT_XOR(v_bits) AS b_xor,
                   SUM(v_i64) FILTER (WHERE flt >= 2) AS s_filt,
                   COUNT(v_f64) FILTER (WHERE flt = 0) AS c_filt
            FROM skew_p
            GROUP BY 1
            ORDER BY 1 NULLS LAST
            """,
        ),
        # A4: Zipf s=1.5 + VARCHAR MIN/MAX + ANY_VALUE (check ANY_VALUE non-null domain via deterministic wrap)
        (
            "a4_zipf_vmm",
            "agg.a4_global_hash",
            """
            SELECT k_zipf, COUNT(*) AS c, SUM(v_big) AS sb, MIN(v_str) AS mn_s, MAX(v_str) AS mx_s
            FROM skew_p
            GROUP BY 1
            ORDER BY 1 NULLS LAST
            LIMIT 256
            """,
        ),
        # A4: Multi-key 128-bit heavy-hitter with NULLs
        (
            "a4_multi128_heavy",
            "agg.a4_global_hash",
            """
            SELECT k_m1, k_m2, COUNT(*) AS c, SUM(v_big) AS sb, AVG(v_f64) AS af,
                   MIN(v_i64) AS mn, MAX(v_i64) AS mx
            FROM skew_p
            GROUP BY 1, 2
            ORDER BY 1 NULLS LAST, 2 NULLS LAST
            LIMIT 256
            """,
        ),
        # A4: VARCHAR key heavy-hitter with NULLs + FILTER
        (
            "a4_varchar_heavy",
            "agg.a4_global_hash",
            """
            SELECT k_heavy_str, COUNT(*) AS c, SUM(v_big) AS sb,
                   SUM(v_i64) FILTER (WHERE flt < 3) AS sf,
                   MIN(v_str) AS mn_s, MAX(v_str) AS mx_s
            FROM skew_p
            GROUP BY 1
            ORDER BY 3 DESC NULLS LAST, 1 NULLS LAST
            LIMIT 200
            """,
        ),
        # A4: ANY_VALUE determinism on constant-per-group heavy key
        (
            "a4_any_value_heavy",
            "agg.a4_global_hash",
            """
            SELECT k_heavy_16, COUNT(*) AS c, ANY_VALUE(k_heavy_16) AS av
            FROM skew_p
            GROUP BY 1
            ORDER BY 1 NULLS LAST
            """,
        ),
        # A5: High-NDV 90% heavy-hitter partition + wide I128 SUM + AVG + MIN/MAX
        (
            "a5_heavy60k_multi",
            "agg.a5_radix_partitioned",
            """
            SELECT k_heavy_60k, COUNT(*) AS c, SUM(v_big) AS sb, AVG(v_f64) AS af,
                   MIN(v_big) AS mn, MAX(v_big) AS mx
            FROM skew_p
            GROUP BY 1
            ORDER BY 2 DESC, 1 ASC
            LIMIT 256
            """,
        ),
        # A5: High-NDV Zipf s=1.5 + COUNT(DISTINCT) + FILTER
        (
            "a5_zipf_dist_filter",
            "agg.a5_radix_partitioned",
            """
            SELECT k_zipf, COUNT(*) AS c, COUNT(DISTINCT dist_v) AS cd,
                   SUM(v_big) FILTER (WHERE flt != 0) AS sf
            FROM skew_p
            GROUP BY 1
            ORDER BY 2 DESC, 1 NULLS LAST
            LIMIT 256
            """,
        ),
        # A5: High-NDV VARCHAR heavy-hitter + VARCHAR MIN/MAX (exercises GPU VARCHAR gather)
        (
            "a5_varchar_heavy_vmm",
            "agg.a5_radix_partitioned",
            """
            SELECT k_heavy_str, COUNT(*) AS c, SUM(v_big) AS sb, MIN(v_str) AS mn_s, MAX(v_str) AS mx_s
            FROM skew_p
            GROUP BY 1
            ORDER BY 2 DESC, 1 NULLS LAST
            LIMIT 256
            """,
        ),
    ]

    with duckdb.connect(str(src), read_only=True, config={"threads": 4}) as cpu:
        for name, variant, sql in queries:
            expected = cpu.execute(sql).fetchall()
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", variant)
            with tenzza.connect(str(shell), device=dev, mode="gpu", require_native=True, read_only=True, cpu_threads=4) as gpu:
                ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
                actual = gpu.execute(sql).fetchall()
                _assert_gpu_clean(gpu, ev0, disabled, variant, f"{name}[DS={disabled}]")
                _assert_rows_equal(actual, expected, f"{name}[DS={disabled}]")


def _run_a5_tight_vram_worker(dev: str, src_str: str, shell_str: str, disabled: int) -> None:
    sql_heavy_int = """
        SELECT COUNT(*) AS ng, SUM(c) AS total_rows, SUM(sb) AS total_sum
        FROM (
            SELECT k_heavy_60k, COUNT(*) AS c, SUM(v_big) AS sb, AVG(v_f64) AS af
            FROM skew_p GROUP BY 1
        ) sub
    """
    sql_varchar_gather = """
        SELECT COUNT(*) AS ng, SUM(c) AS total_rows, SUM(STRLEN(k_unif_str)) AS total_klen,
               SUM(STRLEN(mn_s)) AS total_mn_len
        FROM (
            SELECT k_unif_str, COUNT(*) AS c, MIN(v_str) AS mn_s
            FROM skew_p GROUP BY 1
        ) sub
    """
    sql_varchar_heavy = """
        SELECT COUNT(*) AS ng, SUM(c) AS total_rows, SUM(STRLEN(k_heavy_str)) AS total_klen
        FROM (
            SELECT k_heavy_str, COUNT(*) AS c, SUM(v_big) AS sb
            FROM skew_p GROUP BY 1
        ) sub
    """

    with duckdb.connect(src_str, read_only=True, config={"threads": 4}) as cpu:
        exp_hi = cpu.execute(sql_heavy_int).fetchall()
        exp_vg = cpu.execute(sql_varchar_gather).fetchall()
        exp_vh = cpu.execute(sql_varchar_heavy).fetchall()

    with tenzza.connect(shell_str, device=dev, mode="gpu", require_native=True, read_only=True, cpu_threads=4) as gpu:
        for name, sql, expected in (
            ("tight_a5_heavy_int", sql_heavy_int, exp_hi),
            ("tight_a5_varchar_gather", sql_varchar_gather, exp_vg),
            ("tight_a5_varchar_heavy", sql_varchar_heavy, exp_vh),
        ):
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            actual = gpu.execute(sql).fetchall()
            # Outer query is a small ungrouped agg over inner A5 grouped agg; verify 0 CPU fallback & 0 leaks.
            _assert_gpu_clean(gpu, ev0, disabled, None, f"{name}[DS={disabled}]")
            _assert_rows_equal(actual, expected, f"{name}[DS={disabled}]")


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_a5_tight_vram_and_varchar_gather_graceful(
    parity_dataset: tuple[str, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Verify A5 handles tight TENZZA_VRAM_BUDGET_MB on both 90% single-key heavy skew and
    high-NDV VARCHAR gather (A5StreamGatherVarchar) with 0 OOM crash, 0 leaks, and exact parity.
    """
    dev, src, shell = parity_dataset
    _ = monkeypatch
    sub_env = os.environ.copy()
    sub_env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "python")])
    sub_env["TENZZA_DISABLE_SPECIALIZATIONS"] = str(disabled)
    sub_env["TENZZA_FORCE_VARIANT"] = "agg.a5_radix_partitioned"
    sub_env["TENZZA_VRAM_BUDGET_MB"] = "64"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from tests.test_skew_agg_a4_a5 import _run_a5_tight_vram_worker; "
                "_run_a5_tight_vram_worker(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))"
            ),
            dev,
            str(src),
            str(shell),
            str(disabled),
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"test_a5_tight_vram_and_varchar_gather_graceful[DS={disabled}] subprocess failed "
        f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_varchar_minmax_filtered_and_long_its_stress(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Regression test for Volta+/Ada ITS warp reconvergence in AccumulateVarcharMmWithCursor:
    repeatedly runs 100% and 90% heavy-hitter filtered MIN/MAX VARCHAR (disjoint per-agg FILTER
    predicates) and unfiltered long-string (>16B shared prefix) MIN/MAX across A4 and A5 for 10
    consecutive iterations in both DS=0 and DS=1, asserting exact DuckDB CPU parity every time.
    """
    dev = _require_gpu()
    td = tmp_path_factory.mktemp(f"vmm_its_ds{disabled}")
    create_sql = """
        CREATE TABLE vmm_s (
            g_const INTEGER NOT NULL,
            g_heavy INTEGER NOT NULL,
            flt INTEGER NOT NULL,
            s_col VARCHAR,
            long_s VARCHAR
        )
    """
    insert_sql = """
        INSERT INTO vmm_s
        SELECT
            1 AS g_const,
            CASE WHEN (((i * 2246822519) >> 5) % 10) < 9 THEN 7
                 ELSE CAST(((i * 2654435761) >> 2) % 4096 AS INTEGER) END AS g_heavy,
            CAST(i % 2 AS INTEGER) AS flt,
            CASE WHEN i % 101 = 0 THEN NULL
                 ELSE 'tok_' || LPAD(CAST(((i * 1103515245 + 12345) & 65535) AS VARCHAR), 5, '0') END AS s_col,
            CASE WHEN i % 131 = 0 THEN NULL
                 ELSE 'shared_16b_pfx__' || LPAD(CAST(((i * 1664525 + 1013904223) & 65535) AS VARCHAR), 6, '0') || '_tail' END AS long_s
        FROM range(120000) t(i)
    """
    src, shell = _build_tzdb(td, dev, "vmm_s", create_sql, insert_sql)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    queries = [
        (
            "const_filtered_vmm",
            """
            SELECT g_const, COUNT(*) AS c,
                   MIN(s_col) FILTER (WHERE flt = 0) AS mn_s,
                   MAX(s_col) FILTER (WHERE flt = 1) AS mx_s
            FROM vmm_s GROUP BY 1 ORDER BY 1
            """,
        ),
        (
            "heavy_filtered_vmm",
            """
            SELECT g_heavy, COUNT(*) AS c,
                   MIN(s_col) FILTER (WHERE flt = 0) AS mn_s,
                   MAX(s_col) FILTER (WHERE flt = 1) AS mx_s
            FROM vmm_s GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 128
            """,
        ),
        (
            "const_long_unfiltered_vmm",
            """
            SELECT g_const, COUNT(*) AS c, MIN(long_s) AS mn_l, MAX(long_s) AS mx_l
            FROM vmm_s GROUP BY 1 ORDER BY 1
            """,
        ),
        (
            "heavy_long_unfiltered_vmm",
            """
            SELECT g_heavy, COUNT(*) AS c, MIN(long_s) AS mn_l, MAX(long_s) AS mx_l
            FROM vmm_s GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 128
            """,
        ),
    ]

    with duckdb.connect(str(src), read_only=True, config={"threads": 4}) as cpu:
        expected_map = {name: cpu.execute(sql).fetchall() for name, sql in queries}

    for variant in ("agg.a4_global_hash", "agg.a5_radix_partitioned"):
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", variant)
        with tenzza.connect(str(shell), device=dev, mode="gpu", require_native=True, read_only=True, cpu_threads=4) as gpu:
            for name, sql in queries:
                ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
                for it in range(10):
                    actual = gpu.execute(sql).fetchall()
                    _assert_gpu_clean(gpu, ev0, disabled, variant, f"{name}[{variant},DS={disabled},it={it}]")
                    _assert_rows_equal(actual, expected_map[name], f"{name}[{variant},DS={disabled},it={it}]")



def test_skew_parity_and_latency_a1_a2_ds0(
    parity_dataset: tuple[str, Path, Path],
    perf_dataset: tuple[str, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify A1 (SMEM direct) and A2 (SMEM spill) parity and skew resilience in DS=0."""
    dev, p_src, p_shell = parity_dataset
    _, b_src, b_shell = perf_dataset
    _ = b_src
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "0")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    parity_sql = """
        SELECT k_heavy_16, COUNT(*) AS c, SUM(v_big) AS sb, AVG(v_f64) AS af,
               MIN(v_i64) AS mn, MAX(v_i64) AS mx
        FROM skew_p
        GROUP BY 1
        ORDER BY 1 NULLS LAST
    """
    with duckdb.connect(str(p_src), read_only=True, config={"threads": 4}) as cpu:
        expected = cpu.execute(parity_sql).fetchall()

    for variant in ("agg.a1_smem_direct", "agg.a2_smem_spill"):
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", variant)
        with tenzza.connect(str(p_shell), device=dev, mode="gpu", require_native=True, read_only=True, cpu_threads=4) as gpu:
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            actual = gpu.execute(parity_sql).fetchall()
            _assert_gpu_clean(gpu, ev0, 0, variant, f"{variant}_parity")
            _assert_rows_equal(actual, expected, f"{variant}_parity")

        with tenzza.connect(str(b_shell), device=dev, mode="gpu", require_native=True, read_only=True, cpu_threads=4) as gpu:
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            q_u = (
                "SELECT k_unif_16, COUNT(*), SUM(v_big), AVG(v_f64), MIN(v_big), MAX(v_big) "
                "FROM skew_b GROUP BY 1 "
                "HAVING COUNT(*) > 99999999 AND SUM(v_big) IS NOT NULL AND AVG(v_f64) > -1 "
                "AND MIN(v_big) < 1e18 AND MAX(v_big) > -1e18"
            )
            q_h = q_u.replace("k_unif_16", "k_heavy_16")
            t_u = _median_ms(gpu, q_u, reps=5)
            _assert_gpu_clean(gpu, ev0, 0, variant, f"{variant}_unif")
            t_h = _median_ms(gpu, q_h, reps=5)
            _assert_gpu_clean(gpu, ev0, 0, variant, f"{variant}_heavy")
            ratio = t_h / max(t_u, 1e-6)
            assert ratio <= 1.5, (
                f"{variant} skew cliff: heavy={t_h:.2f}ms vs unif={t_u:.2f}ms (ratio={ratio:.2f}x > 1.5x)"
            )


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_skew_latency_ratio_a4_and_a5(
    perf_dataset: tuple[str, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """AC-6.1 core latency contract: Heavy-hitter (90% single key) <= 1.5x Uniform latency
    in BOTH DS=0 and DS=1 across A4 (low/mid/high NDV & VARCHAR) and A5 (high NDV int & VARCHAR).
    """
    dev, _, shell = perf_dataset
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    def q_multi(col: str) -> str:
        return (
            f"SELECT {col}, COUNT(*), SUM(v_big), AVG(v_f64), MIN(v_big), MAX(v_big) "
            f"FROM skew_b GROUP BY 1 "
            f"HAVING COUNT(*) > 99999999 AND SUM(v_big) IS NOT NULL AND AVG(v_f64) > -1 "
            f"AND MIN(v_big) < 1e18 AND MAX(v_big) > -1e18"
        )

    cases = [
        ("A4_16_multi", "agg.a4_global_hash", q_multi("k_unif_16"), q_multi("k_heavy_16")),
        ("A4_512_multi", "agg.a4_global_hash", q_multi("k_unif_512"), q_multi("k_heavy_512")),
        ("A4_200k_multi", "agg.a4_global_hash", q_multi("k_unif_200k"), q_multi("k_heavy_200k")),
        ("A4_str_multi", "agg.a4_global_hash", q_multi("k_unif_str"), q_multi("k_heavy_str")),
        ("A5_200k_multi", "agg.a5_radix_partitioned", q_multi("k_unif_200k"), q_multi("k_heavy_200k")),
        ("A5_str_multi", "agg.a5_radix_partitioned", q_multi("k_unif_str"), q_multi("k_heavy_str")),
        ("A5_200k_zipf", "agg.a5_radix_partitioned", q_multi("k_unif_200k"), q_multi("k_zipf_200k")),
    ]

    for label, variant, q_unif, q_skew in cases:
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", variant)
        with tenzza.connect(str(shell), device=dev, mode="gpu", require_native=True, read_only=True, cpu_threads=4) as gpu:
            ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            t_u = _median_ms(gpu, q_unif, reps=5)
            _assert_gpu_clean(gpu, ev0, disabled, variant, f"{label}_unif[DS={disabled}]")
            t_s = _median_ms(gpu, q_skew, reps=5)
            _assert_gpu_clean(gpu, ev0, disabled, variant, f"{label}_skew[DS={disabled}]")
            ratio = t_s / max(t_u, 1e-6)
            assert ratio <= 1.5, (
                f"[DS={disabled}] {label} skew cliff: skew={t_s:.2f}ms vs unif={t_u:.2f}ms "
                f"(ratio={ratio:.2f}x > 1.5x)"
            )


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_a4_high_ndv_multi_vmm_its_and_i128_minmax_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """P0 regression sentinels for A4AggregateRowsHighNdvKernel & AccumulateVarcharMmWithCursor:
    1. Multi-agg shared-16B-prefix VARCHAR MIN/MAX SM 8.9 ITS stress (262,208 rows, NDV=4097,
       warp peers sharing gid=(i//32)%4097, both int and varchar keys, both agg orderings,
       plus WHERE-filtered multi-VMM) -> 0 diffs vs DuckDB.
    2. NDV > 4096 I128 (HUGEINT & DECIMAL(38,2)) MIN/MAX + COUNT(*) + multi-agg including
       16-agg SMEM upper-bound test -> 0 crashes, 0 OOB/null-deref, exact DuckDB parity.
    """
    dev = _require_gpu()
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    create_sql = """
        CREATE TABLE p0_reg (
            k_int INTEGER NOT NULL,
            k_str VARCHAR NOT NULL,
            s_a VARCHAR,
            s_z VARCHAR,
            v_huge HUGEINT,
            v_dec DECIMAL(38, 2),
            v_i64 BIGINT,
            flt INTEGER NOT NULL
        )
    """
    insert_sql = """
        INSERT INTO p0_reg
        SELECT
            CAST((i // 32) % 4097 AS INTEGER) AS k_int,
            'grp_' || lpad(CAST((i // 32) % 4097 AS VARCHAR), 5, '0') || '_key_payload' AS k_str,
            CASE WHEN i % 97 = 0 THEN NULL
                 ELSE 'aaaaaaaaaaaaaaaa_' || lpad(CAST(((i * 2654435761) >> 4) % 999999 AS VARCHAR), 6, '0') END AS s_a,
            CASE WHEN i % 89 = 0 THEN NULL
                 ELSE 'zzzzzzzzzzzzzzzz_' || lpad(CAST(((i * 2246822519) >> 4) % 999999 AS VARCHAR), 6, '0') END AS s_z,
            CASE WHEN i % 41 = 0 THEN NULL
                 ELSE CAST(170141183460469231731687303715884105 AS HUGEINT)
                      * (CASE WHEN i % 2 = 0 THEN 1 ELSE -1 END)
                      + CAST((i * 1664525) % 1000000 AS HUGEINT) END AS v_huge,
            CASE WHEN i % 43 = 0 THEN NULL
                 ELSE CAST(999999999999999999999999999.00 AS DECIMAL(38, 2))
                      * (CASE WHEN i % 3 = 0 THEN -1 ELSE 1 END)
                      + CAST((i % 100000) AS DECIMAL(38, 2)) / 100 END AS v_dec,
            CAST((i % 2000) - 1000 AS BIGINT) AS v_i64,
            CAST(i % 7 AS INTEGER) AS flt
        FROM range(262208) t(i)
    """
    src, shell = _build_tzdb(tmp_path, dev, "p0_reg", create_sql, insert_sql, rg_size=65536)

    queries: list[tuple[str, str]] = [
        # P0-1a: int key, MAX(s_a), MAX(s_z), MIN(s_a), MIN(s_z), COUNT(*)
        (
            "its_int_order1",
            """
            SELECT k_int, MAX(s_a), MAX(s_z), MIN(s_a), MIN(s_z), COUNT(*)
            FROM p0_reg
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        # P0-1b: int key, reversed agg ordering
        (
            "its_int_order2",
            """
            SELECT k_int, MIN(s_z), MIN(s_a), MAX(s_z), MAX(s_a), COUNT(*)
            FROM p0_reg
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        # P0-1c: varchar key (forces A4AggregateRowsHighNdvKernel), both orderings
        (
            "its_str_order1",
            """
            SELECT k_str, MAX(s_a), MAX(s_z), MIN(s_a), MIN(s_z), COUNT(*)
            FROM p0_reg
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        (
            "its_str_order2",
            """
            SELECT k_str, MIN(s_z), MAX(s_a), MIN(s_a), MAX(s_z), COUNT(*)
            FROM p0_reg
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        # P0-1d: WHERE-filtered multi-VMM (divergent sl == kEmptyRowId lanes)
        (
            "its_str_filtered",
            """
            SELECT k_str, MAX(s_a), MAX(s_z), MIN(s_a), MIN(s_z), COUNT(*)
            FROM p0_reg
            WHERE flt != 0
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        # P0-2a: NDV > 4096 HUGEINT & DECIMAL(38,2) MIN/MAX + COUNT(*) + COUNT(s_a)
        (
            "i128_minmax_basic",
            """
            SELECT k_str, COUNT(*), COUNT(s_a), MIN(v_huge), MAX(v_huge), MIN(v_dec), MAX(v_dec)
            FROM p0_reg
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        # P0-2b: 16-agg SMEM upper-bound (14 COUNT(*)/fixed + bypassed HUGEINT/DECIMAL MIN/MAX)
        (
            "i128_minmax_16agg",
            """
            SELECT k_str,
                   COUNT(*), COUNT(*), COUNT(*), COUNT(*),
                   COUNT(*), COUNT(*), COUNT(*), COUNT(*),
                   COUNT(*), COUNT(*), COUNT(v_i64), SUM(v_i64),
                   MIN(v_huge), MAX(v_huge), MIN(v_dec), MAX(v_dec)
            FROM p0_reg
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        # P0-2c: 16-agg exceeding kHighNdvPoolWords=1024 (comb_on=false fallback + bypassed I128)
        (
            "i128_minmax_16agg_overflow_smem",
            """
            SELECT k_str,
                   SUM(v_i64), SUM(v_i64), SUM(v_i64), SUM(v_i64),
                   AVG(v_i64), AVG(v_i64), MIN(v_i64), MAX(v_i64),
                   COUNT(*), COUNT(v_i64), COUNT(s_a), COUNT(s_z),
                   MIN(v_huge), MAX(v_huge), MIN(v_dec), MAX(v_dec)
            FROM p0_reg
            GROUP BY 1
            ORDER BY 1
            """,
        ),
    ]

    expected_map: dict[str, list[tuple[Any, ...]]] = {}
    with duckdb.connect(str(src), read_only=True, config={"threads": 4}) as cpu:
        for name, sql in queries:
            expected_map[name] = cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a4_global_hash")
    with tenzza.connect(
        str(shell), device=dev, mode="gpu", require_native=True, read_only=True, cpu_threads=4
    ) as gpu:
        ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        for name, sql in queries:
            actual = gpu.execute(sql).fetchall()
            _assert_gpu_clean(gpu, ev0, disabled, "agg.a4_global_hash", f"{name}[DS={disabled}]")
            _assert_rows_equal(actual, expected_map[name], f"{name}[DS={disabled}]")

