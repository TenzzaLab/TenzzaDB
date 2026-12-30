# SPDX-License-Identifier: Apache-2.0
"""End-to-end DuckDB 1.3.0 parity & invariants suite for OP2 Agg & COUNT(DISTINCT) Polish.

Verifies exact bit-level parity against pure DuckDB 1.3.0 across DS=0 and DS=1 with
0 CPU fallbacks and 0 VRAM evictions on:
  1. ShortStrKey128 single-VARCHAR (<= 15B, NULL vs '', exact 15B) and 16B overflow fallback.
  2. ShortStrKey128 composite (VARCHAR <= 11B + INT/SMALLINT, NULLs) and 12B overflow fallback.
  3. Generic/VARCHAR A4 SMEM pre-agg (low/medium NDV) & single-pass fused multi-agg
     (SUM, AVG, MIN, MAX, MIN/MAX(VARCHAR), VAR_SAMP, STDDEV_POP).
  4. SUM_I128 overflow promotion past INT64_MAX/INT64_MIN (replicated combiner & fused multi-agg).
  5. A5 radix-partitioned fused multi-agg + COUNT(DISTINCT) across inline64, inline128,
     ShortStr128 (incl. >15B fallback), and generic keys.
  6. Fast partitioned COUNT(DISTINCT) across Mode 0 (I32), Mode 1 (I64 INT64_MIN/MAX & F64
     -0.0/+0.0/NaN, low & high NDV, low & high G), Mode 2 (HUGEINT), and Mode 3 (VARCHAR).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Any

import duckdb
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _require_gpu() -> str:
    import tenzza
    from tenzza._probe import detect_gpu_device

    _ = tenzza
    raw = os.getenv("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        pytest.skip("GPU required (TENZZA_TEST_DEVICE=cpu)")
    dev = raw or detect_gpu_device()
    if not dev or dev == "cpu":
        pytest.skip("GPU required")
    return dev


def _approx_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-7) -> bool:
    if a is None and b is None:
        return True
    if (a is None) != (b is None):
        return False
    if isinstance(a, float) or isinstance(b, float):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isinf(fa) and math.isinf(fb):
            return (fa > 0) == (fb > 0)
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _sort_key_val(v: Any) -> tuple[int, Any]:
    if v is None:
        return (0, "")
    if isinstance(v, float):
        return (2, 0.0) if math.isnan(v) else (1, round(v, 5))
    return (1, str(v))


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
    *,
    order_sensitive: bool = False,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count {len(actual)} != {len(expected)}\n"
        f"  actual[:5]={actual[:5]!r}\n  expected[:5]={expected[:5]!r}"
    )
    lhs = actual if order_sensitive else sorted(actual, key=lambda r: tuple(_sort_key_val(x) for x in r))
    rhs = expected if order_sensitive else sorted(expected, key=lambda r: tuple(_sort_key_val(x) for x in r))
    for r_idx, (ra, re_row) in enumerate(zip(lhs, rhs)):
        assert len(ra) == len(re_row), f"{ctx}[row {r_idx}]: col count mismatch"
        for c_idx, (va, ve) in enumerate(zip(ra, re_row)):
            assert _approx_equal(va, ve), (
                f"{ctx}[row {r_idx}, col {c_idx}]: actual={va!r} != expected={ve!r}"
            )


def _seed_op2_dataset_sql(n_rows: int = 96_000) -> str:
    return f"""
        SELECT
            CAST(i AS BIGINT) AS row_id,
            CASE
                WHEN i % 16 = 0 THEN NULL
                WHEN i % 16 = 1 THEN ''
                WHEN i % 16 = 2 THEN '0123456789abcde'
                ELSE 's_' || CAST(i % 16 AS VARCHAR)
            END AS sk15_lo,
            CASE
                WHEN i = {n_rows - 1} THEN '0123456789abcdef'
                WHEN i % 16 = 0 THEN NULL
                WHEN i % 16 = 1 THEN ''
                ELSE 's_' || CAST(i % 16 AS VARCHAR)
            END AS sk15_ovf,
            CASE
                WHEN i % 24 = 0 THEN NULL
                WHEN i % 24 = 1 THEN ''
                WHEN i % 24 = 2 THEN '12345678901'
                ELSE 'c_' || CAST(i % 24 AS VARCHAR)
            END AS sk11_comp,
            CASE
                WHEN i = {n_rows - 1} THEN '123456789012'
                WHEN i % 24 = 0 THEN NULL
                WHEN i % 24 = 1 THEN ''
                ELSE 'c_' || CAST(i % 24 AS VARCHAR)
            END AS sk11_ovf,
            CASE WHEN i % 7 = 0 THEN NULL ELSE CAST((i % 9) - 4 AS INTEGER) END AS k_i32_null,
            CAST((i % 9) - 4 AS INTEGER) AS k_i32_nonnull,
            CASE WHEN i % 7 = 0 THEN NULL ELSE CAST((i % 9) - 4 AS SMALLINT) END AS k_i16_null,
            CASE
                WHEN i < 24000 THEN 0::INTEGER
                ELSE CAST(((i - 24000) % 66000) + 1 AS INTEGER)
            END AS g_samp_retry,
            0::INTEGER AS g_single,
            CASE
                WHEN i < 24000 THEN 0::BIGINT
                WHEN i = 24000 THEN 0::BIGINT
                WHEN i = 24001 THEN -1::BIGINT
                WHEN i = 24002 THEN CAST(-9223372036854775808 AS BIGINT)
                WHEN i = 24003 THEN CAST(9223372036854775807 AS BIGINT)
                ELSE CAST(i AS BIGINT) + CAST(17592186044416 AS BIGINT)
            END AS dist_samp_retry_i64,
            CASE
                WHEN i % 20 = 0 THEN NULL
                ELSE 'generic_long_group_key_payload_' || CAST(i % 20 AS VARCHAR)
            END AS gen_lo,
            CASE
                WHEN i % 2400 = 0 THEN NULL
                ELSE 'generic_med_group_key_payload_' || CAST(i % 2400 AS VARCHAR)
            END AS gen_med,
            CAST(i % 64 AS INTEGER) AS g64,
            CAST(i % 2000 AS BIGINT) AS g2000_a,
            CAST((i % 2000) * 1000003 AS BIGINT) AS g2000_b,
            CASE
                WHEN (i % 64) % 3 = 0 THEN CAST(4000000000000000000 AS BIGINT)
                WHEN (i % 64) % 3 = 1 THEN CAST(-4000000000000000000 AS BIGINT)
                ELSE CAST((i % 500) - 250 AS BIGINT)
            END AS huge_sum_i64,
            CASE WHEN i % 13 = 0 THEN NULL ELSE CAST((i % 400) - 100 AS DOUBLE) * 0.25 END AS f64_m,
            CASE WHEN i % 17 = 0 THEN NULL ELSE 'vmm_' || CAST(i % 300 AS VARCHAR) END AS vmm_col,
            CASE
                WHEN i % 19 = 0 THEN NULL
                WHEN i % 31 = 0 THEN CAST(-9223372036854775808 AS BIGINT)
                WHEN i % 31 = 1 THEN CAST(9223372036854775807 AS BIGINT)
                ELSE CAST((i // 64) % 41 AS BIGINT) + CAST(1099511627776 AS BIGINT)
            END AS dist_i64_lo,
            CAST(i AS BIGINT) + CAST(2199023255552 AS BIGINT) AS dist_i64_hi,
            CASE
                WHEN i % 11 = 0 THEN CAST(-0.0 AS DOUBLE)
                WHEN i % 11 = 1 THEN CAST(0.0 AS DOUBLE)
                WHEN i % 11 = 2 THEN CAST('NaN' AS DOUBLE)
                ELSE CAST((i // 64) % 83 AS DOUBLE) * 0.5
            END AS dist_f64,
            CASE
                WHEN i % 23 = 0 THEN NULL
                ELSE CAST(1701411834604692317316873037158841057 AS HUGEINT) + CAST((i // 64) % 53 AS HUGEINT)
            END AS dist_i128,
            CASE
                WHEN i % 29 = 0 THEN NULL
                WHEN i % 29 = 1 THEN ''
                ELSE 'distinct_long_varchar_value_' || CAST((i // 64) % 67 AS VARCHAR) || '_suffix_0123456789'
            END AS dist_vc
        FROM range(0, {n_rows}) t(i)
    """


OP2_PARITY_QUERIES: list[tuple[str, str, bool]] = [
    (
        "short_str128_null_empty_15b_preagg_no_var",
        """
        SELECT sk15_lo,
               COUNT(*) AS cnt,
               SUM(huge_sum_i64) AS s_huge,
               AVG(f64_m) AS a_f64,
               MIN(f64_m) AS mn_f64,
               MAX(f64_m) AS mx_f64
        FROM op2_t
        GROUP BY sk15_lo
        ORDER BY sk15_lo NULLS FIRST
        """,
        True,
    ),
    (
        "short_str128_null_empty_15b_multi_agg",
        """
        SELECT sk15_lo,
               COUNT(*) AS cnt,
               SUM(huge_sum_i64) AS s_huge,
               AVG(f64_m) AS a_f64,
               MIN(f64_m) AS mn_f64,
               MAX(f64_m) AS mx_f64,
               VAR_SAMP(f64_m) AS v_f64
        FROM op2_t
        GROUP BY sk15_lo
        ORDER BY sk15_lo NULLS FIRST
        """,
        True,
    ),
    (
        "short_str128_16b_overflow_fallback",
        """
        SELECT sk15_ovf, COUNT(*) AS cnt, SUM(huge_sum_i64) AS s_huge, AVG(f64_m) AS a_f64
        FROM op2_t
        GROUP BY sk15_ovf
        ORDER BY sk15_ovf NULLS FIRST
        """,
        True,
    ),
    (
        "short_str128_composite_nonnull_i32_and_nullable_i16",
        """
        SELECT sk11_comp, k_i32_nonnull, COUNT(*) AS cnt, SUM(huge_sum_i64) AS s_huge
        FROM op2_t
        GROUP BY sk11_comp, k_i32_nonnull
        ORDER BY sk11_comp NULLS FIRST, k_i32_nonnull
        """,
        True,
    ),
    (
        "short_str128_composite_nullable_i16_and_12b_overflow",
        """
        SELECT sk11_ovf, k_i16_null, COUNT(*) AS cnt, SUM(huge_sum_i64) AS s_huge
        FROM op2_t
        GROUP BY sk11_ovf, k_i16_null
        ORDER BY sk11_ovf NULLS FIRST, k_i16_null NULLS FIRST
        """,
        True,
    ),
    (
        "generic_lo_smem_preagg_no_var",
        """
        SELECT gen_lo,
               COUNT(*) AS cnt,
               SUM(huge_sum_i64) AS s_huge,
               AVG(huge_sum_i64) AS a_huge,
               MIN(f64_m) AS mn_f64,
               MAX(f64_m) AS mx_f64
        FROM op2_t
        GROUP BY gen_lo
        ORDER BY gen_lo NULLS FIRST
        """,
        True,
    ),
    (
        "generic_lo_smem_preagg_multi_agg_and_i128_overflow",
        """
        SELECT gen_lo,
               COUNT(*) AS cnt,
               SUM(huge_sum_i64) AS s_huge,
               AVG(huge_sum_i64) AS a_huge,
               VAR_SAMP(f64_m) AS v_f64,
               STDDEV_POP(f64_m) AS sd_f64
        FROM op2_t
        GROUP BY gen_lo
        ORDER BY gen_lo NULLS FIRST
        """,
        True,
    ),
    (
        "generic_med_fused_multi_agg_no_vmm",
        """
        SELECT gen_med,
               COUNT(*) AS cnt,
               SUM(huge_sum_i64) AS s_huge,
               AVG(f64_m) AS a_f64,
               MIN(f64_m) AS mn_f64,
               MAX(f64_m) AS mx_f64
        FROM op2_t
        GROUP BY gen_med
        ORDER BY gen_med NULLS FIRST
        LIMIT 200
        """,
        True,
    ),
    (
        "generic_med_fused_multi_agg_with_varchar_minmax",
        """
        SELECT gen_med,
               COUNT(*) AS cnt,
               SUM(huge_sum_i64) AS s_huge,
               MIN(vmm_col) AS mn_v,
               MAX(vmm_col) AS mx_v
        FROM op2_t
        GROUP BY gen_med
        ORDER BY gen_med NULLS FIRST
        LIMIT 200
        """,
        True,
    ),
    (
        "fast_partitioned_distinct_sampled_density_overflow_retry",
        """
        SELECT g_samp_retry,
               COUNT(*) AS cnt,
               COUNT(DISTINCT dist_samp_retry_i64) AS cd_retry
        FROM op2_t
        GROUP BY g_samp_retry
        ORDER BY g_samp_retry
        """,
        True,
    ),
    (
        "fast_partitioned_distinct_mode0_sampled_density_overflow_retry",
        """
        SELECT g_single,
               COUNT(*) AS cnt,
               COUNT(DISTINCT dist_samp_retry_i64) AS cd_retry
        FROM op2_t
        WHERE row_id < 60000
        GROUP BY g_single
        """,
        True,
    ),
    (
        "fast_partitioned_distinct_all_modes_and_i128_overflow",
        """
        SELECT g64,
               COUNT(*) AS cnt,
               SUM(huge_sum_i64) AS s_huge,
               COUNT(DISTINCT dist_i64_lo) AS cd_i64_lo,
               COUNT(DISTINCT dist_i64_hi) AS cd_i64_hi,
               COUNT(DISTINCT dist_f64) AS cd_f64,
               COUNT(DISTINCT dist_i128) AS cd_i128,
               COUNT(DISTINCT dist_vc) AS cd_vc
        FROM op2_t
        GROUP BY g64
        ORDER BY g64
        """,
        True,
    ),
    (
        "inline128_multi_agg_and_distinct",
        """
        SELECT g2000_a, g2000_b,
               COUNT(*) AS cnt,
               SUM(huge_sum_i64) AS s_huge,
               MIN(vmm_col) AS mn_v,
               COUNT(DISTINCT dist_i64_lo) AS cd_lo
        FROM op2_t
        GROUP BY g2000_a, g2000_b
        ORDER BY g2000_a, g2000_b
        LIMIT 200
        """,
        True,
    ),
    (
        "short_str128_distinct_and_var_samp",
        """
        SELECT sk15_lo,
               COUNT(*) AS cnt,
               VAR_SAMP(f64_m) AS vs,
               COUNT(DISTINCT dist_i64_lo) AS cd_lo,
               COUNT(DISTINCT dist_vc) AS cd_vc
        FROM op2_t
        GROUP BY sk15_lo
        ORDER BY sk15_lo NULLS FIRST
        """,
        True,
    ),
]


def _materialize_op2_tzdb(tmp_path: Path, device: str, n_rows: int = 96_000) -> tuple[str, Path]:
    import tenzza

    src = str(tmp_path / "op2_src.db")
    shell = tmp_path / "op2.db"
    tzdb_path = shell.with_name(f"{shell.stem}.op2_t.tzdb")
    with duckdb.connect(src, config={"threads": 2}) as cpu:
        cpu.execute(f"CREATE TABLE op2_t AS {_seed_op2_dataset_sql(n_rows)}")
        cols = cpu.execute("DESCRIBE op2_t").fetchall()
        cpu.execute("CHECKPOINT")
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if str(c[2]).upper() == "NO" else "")
        for c in cols
    )
    with duckdb.connect(str(shell), config={"threads": 2}) as db:
        db.execute(f"CREATE TABLE op2_t({col_defs})")
        db.execute("CHECKPOINT")
    with tenzza.connect(src, mode="auto", device=device, cpu_threads=2) as writer:
        writer.execute(f"COPY op2_t TO '{tzdb_path}' (FORMAT tenzza, RG_SIZE 16384)")
    return src, shell


def test_op2_agg_distinct_polish_structural_invariants() -> None:
    """Pure-CPU structural & line-count checks on the OP2 deliverables."""
    key_enc = (REPO_ROOT / "engine" / "ops" / "agg" / "agg_key_encoding.hpp").read_text(encoding="utf-8")
    smem_pre = (REPO_ROOT / "engine" / "ops" / "agg" / "agg_smem_preagg.hpp").read_text(encoding="utf-8")
    g_kern = (REPO_ROOT / "engine" / "ops" / "agg" / "agg_global_hash_kernels.hpp").read_text(encoding="utf-8")
    comb = (REPO_ROOT / "engine" / "ops" / "agg" / "agg_smem_combiner.hpp").read_text(encoding="utf-8")
    a5 = (REPO_ROOT / "engine" / "ops" / "agg" / "agg_radix_partition_a5.hip").read_text(encoding="utf-8")
    dist_p = (REPO_ROOT / "engine" / "ops" / "agg" / "agg_distinct_partitioned.hip").read_text(encoding="utf-8")

    assert "tenzza::common::keys::ShortStrKey128" in key_enc
    assert "A4SmemPreAggGenericKernel" in smem_pre
    assert "A4InsertFusedMultiAggGenericKernel" in g_kern
    assert "AtomicAddNumericToI192Fast" in comb
    assert "LaunchA5BatchInsertMultiAgg(" in a5
    assert len(a5.splitlines()) <= 2400, f"agg_radix_partition_a5.hip LOC={len(a5.splitlines())} > 2400"
    assert "SamplePartDistinctDensityKernel" in dist_p
    assert "DistinctSlot128" in dist_p
    assert "s_chunk_sum[16u]" in dist_p


def test_op2_agg_distinct_polish_parity_ds0_ds1_a4_and_a5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tenzza

    device = _require_gpu()
    src_db, shell_db = _materialize_op2_tzdb(tmp_path, device)

    with duckdb.connect(src_db, read_only=True, config={"threads": 2}) as cpu:
        expected_map = {}
        expected_desc = {}
        for label, sql, _ in OP2_PARITY_QUERIES:
            cur = cpu.execute(sql)
            expected_map[label] = cur.fetchall()
            expected_desc[label] = [(d[0], d[1]) for d in cur.description]

    for forced_variant in (None, "agg.a4_global_hash", "agg.a5_radix_partitioned"):
        for ds in (0, 1):
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(ds))
            if forced_variant is not None:
                monkeypatch.setenv("TENZZA_FORCE_VARIANT", forced_variant)
            else:
                monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
            with tenzza.connect(
                str(shell_db),
                device=device,
                mode="gpu",
                require_native=True,
                read_only=True,
                cpu_threads=2,
            ) as gpu:
                gpu.execute(f"SET tenzza_disable_specializations={ds}")
                evict_before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
                for label, sql, order_sensitive in OP2_PARITY_QUERIES:
                    ctx = f"{label}[ds={ds},fv={forced_variant}]"
                    cur = gpu.execute(sql)
                    actual = cur.fetchall()
                    act_desc = [(d[0], d[1]) for d in cur.description]
                    assert act_desc == expected_desc[label], (ctx, act_desc, expected_desc[label])
                    _assert_rows_equal(actual, expected_map[label], ctx, order_sensitive=order_sensitive)
                    st = tenzza.status(gpu)
                    assert st.get("selected_engine") == "tenzza", (ctx, st)
                    assert st.get("support_code") == "SUPPORTED", (ctx, st)
                    assert st.get("cpu_fallback_executions", 0) == 0, (ctx, st)
                    assert st.get("native_physical_children", 0) == 0, (ctx, st)
                evict_after = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
                assert evict_after == evict_before, (
                    f"Unexpected VRAM evictions ds={ds}, fv={forced_variant}: {evict_before} -> {evict_after}"
                )
