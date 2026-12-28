# SPDX-License-Identifier: Apache-2.0
"""Regression & oracle-parity suite for universal high-NDV aggregation acceleration:
  1. Batched non-blocking A5 radix partitioning (generic/VARCHAR, inline64 incl. sentinel,
     inline128, pure COUNT(*), multi-agg SUM/AVG/MIN/MAX/VAR_SAMP/COUNT(DISTINCT), float keys).
  2. Deferred HAVING key materialization (0 surviving, tiny surviving fraction, 100% surviving,
     AVG/DECIMAL/SMALLINT/SUM/MIN/MAX numeric & VARCHAR, compound AND/OR + NULLs, passthrough
     projection & pruned output columns).
  3. Smart all-or-nothing VARCHAR group-key dictionary lifting (all low-card vs mixed low-card +
     high-card flat VARCHAR, bare keys + computed expressions, NULL preservation).

Verifies exact parity against pure DuckDB 1.3.0 across DS=0 and DS=1 with 0 CPU fallbacks and
0 VRAM evictions. Includes a pure-CPU oracle + structural invariant test runnable without a GPU.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import time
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


def _seed_high_ndv_dataset_sql(n_rows: int = 160_000) -> str:
    """Deterministic multi-pattern dataset (~105K groups with ~200 heavy groups having count > 4)."""
    return f"""
        SELECT
            CAST(i AS BIGINT) AS row_id,
            CASE
                WHEN i < 1600 THEN 'heavy_desc_payload_' || CAST(i % 200 AS VARCHAR) || '_wide_suffix_0123456789'
                WHEN i % 4000 = 0 THEN NULL
                ELSE 'uniq_item_desc_' || CAST(i % 105000 AS VARCHAR) || '_padding_abcdef0123456789'
            END AS item_desc,
            CASE
                WHEN i < 1600 THEN CAST(i % 200 AS INTEGER)
                ELSE CAST(i % 105000 AS INTEGER)
            END AS item_sk,
            CASE
                WHEN i < 1600 THEN DATE '2020-01-01' + CAST(((i % 200) % 10) AS INTEGER)
                ELSE DATE '2020-01-01' + CAST((i % 30) AS INTEGER)
            END AS d_date,
            CASE
                WHEN i % 97 = 0 THEN CAST(9223372036854775807 AS BIGINT)
                WHEN i % 97 = 1 THEN CAST(-1 AS BIGINT)
                ELSE CAST((i % 50000) AS BIGINT)
            END AS k64_nonnull,
            CASE
                WHEN i % 45000 < 50 THEN NULL
                ELSE CAST((i % 45000) AS BIGINT)
            END AS k64_nullable,
            CAST((i % 22500) AS BIGINT) * 1000003 AS k128_b,
            CASE
                WHEN i % 1000 = 0 THEN CAST(-0.0 AS DOUBLE)
                WHEN i % 1000 = 1 THEN CAST(0.0 AS DOUBLE)
                WHEN i % 5000 = 2 THEN CAST('NaN' AS DOUBLE)
                ELSE CAST((i % 5000) AS DOUBLE) * 0.25
            END AS kf64,
            CASE WHEN i % 17 = 0 THEN NULL ELSE CAST((i % 200) - 50 AS SMALLINT) END AS sm_val,
            CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(((i % 5000) - 1000) / 100.0 AS DECIMAL(12, 2)) END AS dec_val,
            CASE WHEN i % 23 = 0 THEN NULL ELSE CAST((i % 1000) AS DOUBLE) * 1.125 END AS dbl_val,
            CASE WHEN i % 29 = 0 THEN NULL ELSE 'val_' || CAST(i % 400 AS VARCHAR) END AS v_val,
            CAST(i % 13 AS INTEGER) AS dist_v,
            CASE WHEN i % 37 = 0 THEN NULL ELSE 'lo_region_' || CAST(i % 31 AS VARCHAR) END AS lo_a,
            'lo_cat_' || CAST(i % 47 AS VARCHAR) AS lo_b,
            'lo_tier_' || CAST(i % 13 AS VARCHAR) AS lo_c,
            CASE WHEN i % 41 = 0 THEN NULL ELSE 'hi_cust_' || CAST(i % 110000 AS VARCHAR) || '_acct' END AS hi_id
        FROM range(0, {n_rows}) t(i)
    """


HAVING_QUERIES: list[tuple[str, str, bool]] = [
    # (label, sql, order_sensitive)
    (
        "tiny_survivor_count_star",
        """
        SELECT item_desc, item_sk, d_date, COUNT(*) AS cnt
        FROM high_ndv_t
        GROUP BY item_desc, item_sk, d_date
        HAVING COUNT(*) > 4
        ORDER BY item_sk, d_date, item_desc
        """,
        True,
    ),
    (
        "zero_survivors_typed_schema",
        """
        SELECT item_desc, item_sk, COUNT(*) AS cnt, SUM(dec_val) AS sdec, AVG(sm_val) AS asm
        FROM high_ndv_t
        GROUP BY item_desc, item_sk
        HAVING COUNT(*) > 999999
        """,
        True,
    ),
    (
        "all_survivors_count_ge_1",
        """
        SELECT lo_a, lo_b, COUNT(*) AS cnt, SUM(sm_val) AS s_sm
        FROM high_ndv_t
        GROUP BY lo_a, lo_b
        HAVING COUNT(*) >= 1
        ORDER BY lo_a NULLS FIRST, lo_b
        """,
        True,
    ),
    (
        "having_pruned_agg_col_projection_map",
        """
        SELECT item_desc, item_sk
        FROM high_ndv_t
        GROUP BY item_desc, item_sk
        HAVING COUNT(*) > 5
        ORDER BY item_sk, item_desc
        """,
        True,
    ),
    (
        "having_avg_decimal_smallint_sum_minmax_compound",
        """
        SELECT item_desc, item_sk,
               COUNT(*) AS cnt,
               SUM(dec_val) AS sum_dec,
               AVG(dec_val) AS avg_dec,
               AVG(sm_val) AS avg_sm,
               MIN(dbl_val) AS min_d,
               MAX(v_val) AS max_v
        FROM high_ndv_t
        GROUP BY item_desc, item_sk
        HAVING (COUNT(*) > 4 AND AVG(dec_val) IS NOT NULL AND AVG(sm_val) > -100.0)
            OR (MAX(v_val) >= 'val_99' AND SUM(dec_val) > 50.0 AND COUNT(*) >= 4)
        ORDER BY item_sk, item_desc
        """,
        True,
    ),
    (
        "having_mid_passthrough_projection_and_join_child",
        """
        WITH joined AS (
            SELECT h.item_desc, h.item_sk, h.d_date, h.dec_val
            FROM high_ndv_t h
            JOIN (SELECT DISTINCT d_date FROM high_ndv_t WHERE d_date <= DATE '2020-01-20') d
              ON h.d_date = d.d_date
        )
        SELECT item_sk, item_desc, cnt
        FROM (
            SELECT item_desc, item_sk, d_date, COUNT(*) AS cnt, SUM(dec_val) AS sdec
            FROM joined
            GROUP BY item_desc, item_sk, d_date
            HAVING COUNT(*) > 3 AND SUM(dec_val) IS NOT NULL
        ) q
        ORDER BY item_sk, item_desc
        """,
        True,
    ),
    (
        "having_referencing_group_key_fallback",
        """
        SELECT item_desc, item_sk, COUNT(*) AS cnt
        FROM high_ndv_t
        GROUP BY item_desc, item_sk
        HAVING COUNT(*) > 4 AND item_sk < 150
        ORDER BY item_sk, item_desc
        """,
        True,
    ),
    (
        "fixed_two_int_keys_where_having_e5_preserved",
        """
        SELECT dist_v, sm_val, COUNT(*) AS cnt, SUM(dec_val) AS s_dec
        FROM high_ndv_t
        WHERE row_id < 120000 AND sm_val IS NOT NULL
        GROUP BY dist_v, sm_val
        HAVING COUNT(*) > 40
        ORDER BY dist_v, sm_val
        """,
        True,
    ),
]

A5_FORCED_QUERIES: list[tuple[str, str, bool]] = [
    (
        "a5_varchar_pure_count_star",
        """
        SELECT item_desc, item_sk, COUNT(*) AS cnt
        FROM high_ndv_t
        GROUP BY item_desc, item_sk
        HAVING COUNT(*) > 4
        ORDER BY item_sk, item_desc
        """,
        True,
    ),
    (
        "a5_varchar_multi_agg_var_distinct",
        """
        SELECT item_desc, item_sk,
               COUNT(*) AS cnt,
               SUM(dec_val) AS sum_dec,
               AVG(dbl_val) AS avg_d,
               MIN(v_val) AS min_v,
               MAX(v_val) AS max_v,
               VAR_SAMP(dbl_val) AS var_d,
               COUNT(DISTINCT dist_v) AS cd_v
        FROM high_ndv_t
        GROUP BY item_desc, item_sk
        HAVING COUNT(*) > 4
        ORDER BY item_sk, item_desc
        """,
        True,
    ),
    (
        "a5_inline64_sentinel_pure_count",
        """
        SELECT k64_nonnull, COUNT(*) AS cnt
        FROM high_ndv_t
        GROUP BY k64_nonnull
        HAVING COUNT(*) > 5
        ORDER BY k64_nonnull
        """,
        True,
    ),
    (
        "a5_inline64_sentinel_multi_agg",
        """
        SELECT k64_nonnull, COUNT(*) AS cnt, SUM(sm_val) AS s_sm, MIN(dbl_val) AS mn, MAX(dbl_val) AS mx
        FROM high_ndv_t
        GROUP BY k64_nonnull
        HAVING COUNT(*) > 5
        ORDER BY k64_nonnull
        """,
        True,
    ),
    (
        "a5_inline128_nullable_pure_count",
        """
        SELECT k64_nullable, k128_b, COUNT(*) AS cnt
        FROM high_ndv_t
        GROUP BY k64_nullable, k128_b
        HAVING COUNT(*) >= 3
        ORDER BY k64_nullable NULLS FIRST, k128_b
        """,
        True,
    ),
    (
        "a5_inline128_nullable_multi_agg",
        """
        SELECT k64_nullable, k128_b, COUNT(*) AS cnt, SUM(dec_val) AS sdec, COUNT(DISTINCT dist_v) AS cd
        FROM high_ndv_t
        GROUP BY k64_nullable, k128_b
        HAVING COUNT(*) >= 3
        ORDER BY k64_nullable NULLS FIRST, k128_b
        """,
        True,
    ),
    (
        "a5_float_negzero_nan_keys",
        """
        SELECT kf64, COUNT(*) AS cnt, SUM(sm_val) AS s_sm
        FROM high_ndv_t
        GROUP BY kf64
        HAVING COUNT(*) > 30
        ORDER BY kf64
        """,
        True,
    ),
]

DICT_LIFT_QUERIES: list[tuple[str, str, bool]] = [
    (
        "all_liftable_low_card_varchar_keys",
        """
        SELECT lo_a, lo_b, lo_c, COUNT(*) AS cnt, SUM(dec_val) AS sdec
        FROM high_ndv_t
        GROUP BY lo_a, lo_b, lo_c
        ORDER BY lo_a NULLS FIRST, lo_b, lo_c
        LIMIT 200
        """,
        True,
    ),
    (
        "partial_lift_mixed_low_and_high_card_varchar",
        """
        SELECT lo_a, lo_b, hi_id, COUNT(*) AS cnt, SUM(sm_val) AS s_sm
        FROM high_ndv_t
        GROUP BY lo_a, lo_b, hi_id
        HAVING COUNT(*) >= 2
        ORDER BY hi_id NULLS FIRST, lo_a NULLS FIRST, lo_b
        LIMIT 200
        """,
        True,
    ),
    (
        "mixed_computed_and_bare_varchar_with_high_card",
        """
        SELECT SUBSTR(lo_a, 1, 11) AS pref_a, lo_b, hi_id, COUNT(*) AS cnt
        FROM high_ndv_t
        GROUP BY SUBSTR(lo_a, 1, 11), lo_b, hi_id
        HAVING COUNT(*) >= 2
        ORDER BY hi_id NULLS FIRST, pref_a NULLS FIRST, lo_b
        LIMIT 200
        """,
        True,
    ),
]


def _materialize_tzdb(tmp_path: Path, device: str, n_rows: int = 160_000) -> tuple[str, Path]:
    import tenzza

    src = str(tmp_path / "high_ndv_src.db")
    shell = tmp_path / "high_ndv.db"
    tzdb_path = shell.with_name(f"{shell.stem}.high_ndv_t.tzdb")
    with duckdb.connect(src, config={"threads": 2}) as cpu:
        cpu.execute(f"CREATE TABLE high_ndv_t AS {_seed_high_ndv_dataset_sql(n_rows)}")
        cols = cpu.execute("DESCRIBE high_ndv_t").fetchall()
        cpu.execute("CHECKPOINT")
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if str(c[2]).upper() == "NO" else "")
        for c in cols
    )
    with duckdb.connect(str(shell), config={"threads": 2}) as db:
        db.execute(f"CREATE TABLE high_ndv_t({col_defs})")
        db.execute("CHECKPOINT")
    with tenzza.connect(src, mode="auto", device=device, cpu_threads=2) as writer:
        writer.execute(
            f"COPY high_ndv_t TO '{tzdb_path}' (FORMAT tenzza, RG_SIZE 16384)"
        )
    return src, shell


def _run_matrix_on_gpu(
    src_db: str,
    shell_db: Path,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    queries: list[tuple[str, str, bool]],
    *,
    forced_variant: str | None = None,
) -> None:
    import tenzza

    with duckdb.connect(src_db, read_only=True, config={"threads": 2}) as cpu:
        expected_map = {}
        expected_desc = {}
        for label, sql, _ in queries:
            cur = cpu.execute(sql)
            expected_map[label] = cur.fetchall()
            expected_desc[label] = [(d[0], d[1]) for d in cur.description]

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
            for label, sql, order_sensitive in queries:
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
                if forced_variant is not None:
                    assert st.get("physical_variant") == forced_variant, (ctx, st)
            evict_after = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            assert evict_after == evict_before, (
                f"Unexpected VRAM evictions ds={ds}, fv={forced_variant}: {evict_before} -> {evict_after}"
            )


def test_high_ndv_agg_having_and_a5_cpu_oracle_and_invariants() -> None:
    """Pure-CPU structural invariants + live DuckDB 1.3.0 oracle dry-run of all test SQLs."""
    a5_src = (REPO_ROOT / "engine" / "ops" / "agg" / "agg_radix_partition_a5.hip").read_text(encoding="utf-8")
    agg_sink = (REPO_ROOT / "extension" / "src" / "executor" / "operators" / "agg_sink.cpp").read_text(encoding="utf-8")
    dict_lift = (REPO_ROOT / "extension" / "src" / "executor" / "ops_agg_dict_lift.cpp").read_text(encoding="utf-8")
    pipe_exec = (REPO_ROOT / "extension" / "src" / "executor" / "pipeline_executor.cpp").read_text(encoding="utf-8")

    # Structural invariants for batched A5, deferred HAVING key mat, and all-or-nothing dict lift.
    assert "ReducePartitionBatchDevice(" in a5_src
    assert "A5BatchInsertKernel" in a5_src and "A5BatchCompactKernel" in a5_src
    assert "pd.ht_cap << 1u" in a5_src
    assert "ExecuteHavingDeferredKeyMatFilter(" in agg_sink
    assert "ExecuteHavingDeferredKeyMatFilter(" in pipe_exec
    assert "AreAllVarcharGroupKeysDictLiftable(" in dict_lift
    assert "AreAllVarcharGroupKeysDictLiftable(" in agg_sink

    # Pure-CPU DuckDB 1.3.0 dry-run validating every query, schema, and expected selectivity shape.
    with duckdb.connect(":memory:", config={"threads": 2}) as cpu:
        cpu.execute(f"CREATE TABLE high_ndv_t AS {_seed_high_ndv_dataset_sql(160_000)}")
        (total_groups,) = cpu.execute(
            "SELECT COUNT(*) FROM (SELECT item_desc, item_sk, d_date FROM high_ndv_t GROUP BY 1, 2, 3)"
        ).fetchone()
        assert total_groups >= 100_000, f"Expected >= 100K groups, got {total_groups}"

        results: dict[str, list[tuple[Any, ...]]] = {}
        for group in (HAVING_QUERIES, A5_FORCED_QUERIES, DICT_LIFT_QUERIES):
            for label, sql, _ in group:
                cur = cpu.execute(sql)
                rows = cur.fetchall()
                assert cur.description is not None and len(cur.description) > 0, label
                results[label] = rows

        # Verify key selectivity witnesses: tiny fraction, exact 0-row typed schema, 100% surviving.
        (lo_ab_groups,) = cpu.execute(
            "SELECT COUNT(*) FROM (SELECT lo_a, lo_b FROM high_ndv_t GROUP BY 1, 2)"
        ).fetchone()
        assert len(results["tiny_survivor_count_star"]) == 200
        assert len(results["zero_survivors_typed_schema"]) == 0
        assert len(results["all_survivors_count_ge_1"]) == lo_ab_groups and lo_ab_groups == 32 * 47
        assert len(results["having_pruned_agg_col_projection_map"]) == 200
        assert len(results["having_avg_decimal_smallint_sum_minmax_compound"]) >= 200
        assert len(results["having_mid_passthrough_projection_and_join_child"]) > 0
        assert len(results["having_referencing_group_key_fallback"]) == 150
        assert len(results["fixed_two_int_keys_where_having_e5_preserved"]) > 0
        assert len(results["a5_varchar_pure_count_star"]) == 200
        assert len(results["a5_varchar_multi_agg_var_distinct"]) == 200
        assert len(results["a5_inline64_sentinel_pure_count"]) >= 2
        assert any(r[0] == 9223372036854775807 for r in results["a5_inline64_sentinel_pure_count"])
        assert len(results["a5_inline128_nullable_pure_count"]) >= 1
        assert len(results["a5_float_negzero_nan_keys"]) >= 1
        assert len(results["all_liftable_low_card_varchar_keys"]) == 200
        assert len(results["partial_lift_mixed_low_and_high_card_varchar"]) == 200
        assert len(results["mixed_computed_and_bare_varchar_with_high_card"]) == 200


def test_deferred_having_key_materialization_parity_ds0_ds1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _require_gpu()
    src_db, shell_db = _materialize_tzdb(tmp_path, device)
    _run_matrix_on_gpu(src_db, shell_db, device, monkeypatch, HAVING_QUERIES)


def test_batched_a5_radix_partitioned_parity_ds0_ds1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _require_gpu()
    src_db, shell_db = _materialize_tzdb(tmp_path, device)
    _run_matrix_on_gpu(
        src_db,
        shell_db,
        device,
        monkeypatch,
        A5_FORCED_QUERIES,
        forced_variant="agg.a5_radix_partitioned",
    )


def test_all_or_nothing_varchar_dict_lift_parity_ds0_ds1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _require_gpu()
    src_db, shell_db = _materialize_tzdb(tmp_path, device)
    _run_matrix_on_gpu(src_db, shell_db, device, monkeypatch, DICT_LIFT_QUERIES)


def test_a5_storeref_varchar_minmax_distinct_and_buffer_growth_retry_ds0_ds1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: forced A5 MIN/MAX(StoreRef VARCHAR) + COUNT(DISTINCT) must not clamp
    StoreRef byte_count to 4096 B, double cap_groups unboundedly, stall, or OOM VRAM.
    Covers both k=600 (> 4096 B) and genuine > 1 MiB long-string buffer-growth retry.
    """
    import tenzza

    device = _require_gpu()
    k600_dir = tmp_path / "k600"
    k600_dir.mkdir(parents=True, exist_ok=True)
    src_db, shell_db = _materialize_tzdb(k600_dir, device)

    # Also build a compact .tzdb table with 2048 groups x 600 B strings (~1.23 MiB > 1 MiB
    # initial VARCHAR output buffer) so A5 genuinely hits BUFFER_TOO_SMALL and retries cleanly.
    long_dir = tmp_path / "long_str"
    long_dir.mkdir(parents=True, exist_ok=True)
    long_src = str(long_dir / "long_src.db")
    long_shell = long_dir / "long_a5.db"
    long_tzdb = long_shell.with_name(f"{long_shell.stem}.long_str_a5_t.tzdb")
    with duckdb.connect(long_src, config={"threads": 1}) as cpu:
        cpu.execute(
            """
            CREATE TABLE long_str_a5_t AS
            SELECT
                CAST(i % 2048 AS INTEGER) AS k,
                CASE
                    WHEN i % 101 = 0 THEN NULL
                    ELSE 'grp_' || lpad(CAST(i % 2048 AS VARCHAR), 5, '0')
                         || '_' || CASE WHEN (i // 2048) % 2 = 0 THEN 'a' ELSE 'z' END
                         || '_' || repeat('x', 588)
                END AS long_v,
                CAST(i % 7 AS INTEGER) AS dist_v
            FROM range(0, 4096) t(i)
            ORDER BY i
            """
        )
        cols = cpu.execute("DESCRIBE long_str_a5_t").fetchall()
        cpu.execute("CHECKPOINT")
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if str(c[2]).upper() == "NO" else "")
        for c in cols
    )
    with duckdb.connect(str(long_shell), config={"threads": 1}) as db:
        db.execute(f"CREATE TABLE long_str_a5_t({col_defs})")
        db.execute("CHECKPOINT")
    with tenzza.connect(long_src, mode="auto", device=device, cpu_threads=1) as writer:
        writer.execute(
            f"COPY (SELECT * FROM long_str_a5_t) TO '{long_tzdb}' (FORMAT tenzza, RG_SIZE 1024)"
        )

    cases = [
        (
            "a5_k600_storeref_gt4096",
            src_db,
            shell_db,
            """
            SELECT item_sk % 600 AS k,
                   COUNT(*) AS cnt,
                   MIN(v_val) AS min_v,
                   MAX(v_val) AS max_v,
                   COUNT(DISTINCT dist_v) AS cd_v
            FROM high_ndv_t
            GROUP BY 1
            ORDER BY 1
            """,
        ),
        (
            "a5_long_str_gt1mib_retry",
            long_src,
            long_shell,
            """
            SELECT k,
                   COUNT(*) AS cnt,
                   MIN(long_v) AS min_v,
                   MAX(long_v) AS max_v,
                   COUNT(DISTINCT dist_v) AS cd_v
            FROM long_str_a5_t
            GROUP BY k
            ORDER BY k
            """,
        ),
    ]

    expected_map: dict[str, list[tuple[Any, ...]]] = {}
    for label, sdb, _, sql in cases:
        with duckdb.connect(sdb, read_only=True, config={"threads": 2}) as cpu:
            expected_map[label] = cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a5_radix_partitioned")
    for ds in (0, 1):
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(ds))
        for label, _, shdb, sql in cases:
            with tenzza.connect(
                str(shdb),
                device=device,
                mode="gpu",
                require_native=True,
                read_only=True,
                cpu_threads=2,
            ) as gpu:
                gpu.execute(f"SET tenzza_disable_specializations={ds}")
                ev0 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
                t0 = time.monotonic()
                actual = gpu.execute(sql).fetchall()
                elapsed = time.monotonic() - t0
                ctx = f"{label}[ds={ds}]"
                assert elapsed < 2.0, f"{ctx} stalled: elapsed={elapsed:.3f}s"
                _assert_rows_equal(actual, expected_map[label], ctx, order_sensitive=True)
                st = tenzza.status(gpu)
                assert st.get("selected_engine") == "tenzza", (ctx, st)
                assert st.get("support_code") == "SUPPORTED", (ctx, st)
                assert st.get("cpu_fallback_executions", 0) == 0, (ctx, st)
                assert st.get("native_physical_children", 0) == 0, (ctx, st)
                assert st.get("physical_variant") == "agg.a5_radix_partitioned", (ctx, st)
                ev1 = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
                assert ev1 == ev0, (ctx, ev0, ev1)
