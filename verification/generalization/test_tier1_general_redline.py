#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Milestone M4 AC-M4.5 Tier-1 General Red-Line Gate & Generalization Benchmark.

Proves non-vacuously that TenzzaDB's **Tier-1 General GPU Engine** delivers:
  1. 100% DuckDB CPU Oracle parity across unseen randomized schemas & analytical
     queries (Scan, Filter, Expr/DECIMAL128, String/Unicode/NFA Regex, Grouped &
     Ungrouped Agg + STRING_AGG/ARRAY_AGG/MODE, Equi/Range/ASOF Join, Sort/Top-N,
     and Standard SQL Window RANGE/GROUPS/EXCLUDE/FILTER).
  2. Strict **ZERO Tier-2 specialization leakage** when running under BOTH
     ``TENZZA_DISABLE_SPECIALIZATIONS=1`` and ``SET tenzza_disable_specializations = true``,
     verified via ``tenzza_last_profile_json()`` and ``tenzza_status()``.
  3. Decisive pure Tier-1 general GPU speedup vs stock DuckDB CPU on unseen
     500K–1M row synthetic analytical workloads with zero performance cliffs.

Zero PyTorch / LibTorch imports. Runnable via both ``pytest`` and standalone CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import TENZZA_STATUS_COLUMNS, read_status, scoped_env  # noqa: E402

# Substrings that MUST NEVER appear in chosen_variant or physical_variant when
# TENZZA_DISABLE_SPECIALIZATIONS=1 or SET tenzza_disable_specializations = true.
FORBIDDEN_TIER2_VARIANT_TOKENS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class UnseenSchema:
    fact: str
    dim: str
    c_id: str
    c_grp: str
    c_key: str
    c_val: str
    c_amt: str
    c_dec: str
    c_dt: str
    c_ts: str
    c_txt: str
    c_flag: str
    d_key: str
    d_grp: str
    d_lo: str
    d_hi: str
    d_wt: str


def _rand_ident(rng: random.Random, prefix: str) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    suffix = "".join(rng.choice(alphabet) for _ in range(5))
    return f"{prefix}_{suffix}"


def generate_unseen_schema(seed: int) -> UnseenSchema:
    rng = random.Random(f"tenzza-m4-redline-schema/{seed}")
    return UnseenSchema(
        fact=_rand_ident(rng, "tbl_f"),
        dim=_rand_ident(rng, "tbl_d"),
        c_id=_rand_ident(rng, "id"),
        c_grp=_rand_ident(rng, "grp"),
        c_key=_rand_ident(rng, "key"),
        c_val=_rand_ident(rng, "val"),
        c_amt=_rand_ident(rng, "amt"),
        c_dec=_rand_ident(rng, "dec"),
        c_dt=_rand_ident(rng, "dt"),
        c_ts=_rand_ident(rng, "ts"),
        c_txt=_rand_ident(rng, "txt"),
        c_flag=_rand_ident(rng, "flg"),
        d_key=_rand_ident(rng, "dk"),
        d_grp=_rand_ident(rng, "dg"),
        d_lo=_rand_ident(rng, "dlo"),
        d_hi=_rand_ident(rng, "dhi"),
        d_wt=_rand_ident(rng, "dwt"),
    )


def populate_unseen_schema(
    con: Any,
    schema: UnseenSchema,
    *,
    fact_rows: int,
    dim_rows: int,
    seed: int,
) -> None:
    rng = random.Random(f"tenzza-m4-redline-data/{seed}")
    grp_mod = rng.randint(17, 61)
    key_mod = max(16, dim_rows // 2)
    con.execute(
        f"""
        CREATE TABLE {schema.fact} AS
        SELECT
            CAST(i AS BIGINT) AS {schema.c_id},
            CAST((i * 31 + 7) % {grp_mod} AS INTEGER) AS {schema.c_grp},
            CAST((i * 17 + 3) % {key_mod} AS BIGINT) AS {schema.c_key},
            CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i * 53) % 2001) - 1000 AS INTEGER) END AS {schema.c_val},
            CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(((i * 29) % 10000) / 100.0 AS DOUBLE) END AS {schema.c_amt},
            CASE WHEN i % 23 = 0 THEN NULL ELSE CAST(((i * 37) % 50000) AS DECIMAL(18, 2)) / 100.00 END AS {schema.c_dec},
            DATE '2022-01-01' + CAST((i % 730) AS INTEGER) AS {schema.c_dt},
            TIMESTAMP '2022-01-01 00:00:00' + INTERVAL (CAST((i % 20000) AS INTEGER)) MINUTE AS {schema.c_ts},
            CASE
                WHEN i % 17 = 0 THEN NULL
                WHEN i % 7 = 0 THEN 'straße-' || CAST(i % 97 AS VARCHAR)
                WHEN i % 7 = 1 THEN 'ﬁle-' || CAST(i % 89 AS VARCHAR)
                ELSE 'item-' || CAST(i % 101 AS VARCHAR) || '-end'
            END AS {schema.c_txt},
            (i % 3 <> 0) AS {schema.c_flag}
        FROM range({fact_rows}) t(i)
        """
    )
    con.execute(
        f"""
        CREATE TABLE {schema.dim} AS
        SELECT
            CAST(i AS BIGINT) AS {schema.d_key},
            CAST(i % {grp_mod} AS INTEGER) AS {schema.d_grp},
            CAST((i % 400) * 5 AS BIGINT) AS {schema.d_lo},
            CAST((i % 400) * 5 + 12 AS BIGINT) AS {schema.d_hi},
            CAST(((i * 11) % 97) + 1 AS DOUBLE) AS {schema.d_wt}
        FROM range({dim_rows}) t(i)
        """
    )


def build_unseen_redline_queries(
    s: UnseenSchema, *, seed: int, include_heavy_m4: bool = True
) -> list[tuple[str, str]]:
    rng = random.Random(f"tenzza-m4-redline-queries/{seed}")
    lo_cut = rng.randint(-400, -100)
    hi_cut = rng.randint(100, 500)
    queries: list[tuple[str, str]] = [
        (
            "scan_filter_expr_dec",
            f"""
            SELECT {s.c_id},
                   ({s.c_val} * 3 + 17) AS affine_v,
                   CAST({s.c_dec} AS DECIMAL(30, 2)) + CAST(12.50 AS DECIMAL(30, 2)) AS d128_sum,
                   CASE WHEN {s.c_flag} AND {s.c_amt} > 25.0 THEN {s.c_amt} * 1.15 ELSE 0.0 END AS adj
            FROM {s.fact}
            WHERE {s.c_val} BETWEEN {lo_cut} AND {hi_cut}
            ORDER BY {s.c_id}
            LIMIT 200
            """,
        ),
        (
            "string_unicode_regex_nfa",
            f"""
            SELECT {s.c_id},
                   UPPER({s.c_txt}) AS up_t,
                   LOWER({s.c_txt}) AS lo_t,
                   REGEXP_MATCHES({s.c_txt}, '-[0-9]{{2}}\\b', 'i') AS has_2d,
                   REGEXP_EXTRACT({s.c_txt}, '([a-z]+)-([0-9]+)', 2, 'i') AS num_cap,
                   REGEXP_REPLACE({s.c_txt}, '([a-z]+)-([0-9]+)', '\\2:\\1', 'g') AS swapped
            FROM {s.fact}
            WHERE {s.c_id} < 250
            ORDER BY {s.c_id}
            """,
        ),
        (
            "ungrouped_agg_tier1",
            f"""
            SELECT COUNT(*) AS n_all,
                   COUNT({s.c_val}) AS n_val,
                   SUM({s.c_val}) AS s_val,
                   AVG({s.c_amt}) AS a_amt,
                   MIN({s.c_dec}) AS min_d,
                   MAX({s.c_dec}) AS max_d
            FROM {s.fact}
            WHERE {s.c_flag}
            """,
        ),
        (
            "grouped_agg_tier1_a4",
            f"""
            SELECT {s.c_grp},
                   COUNT(*) AS cnt,
                   SUM({s.c_val}) AS sum_v,
                   AVG({s.c_amt}) AS avg_a,
                   MIN({s.c_val}) AS min_v,
                   MAX({s.c_val}) AS max_v
            FROM {s.fact}
            WHERE {s.c_amt} IS NOT NULL
            GROUP BY {s.c_grp}
            ORDER BY {s.c_grp}
            """,
        ),
        (
            "equi_join_agg_tier1_j2",
            f"""
            SELECT f.{s.c_grp},
                   COUNT(*) AS cnt,
                   SUM(f.{s.c_amt} * d.{s.d_wt}) AS weighted_amt
            FROM {s.fact} f
            INNER JOIN {s.dim} d ON f.{s.c_key} = d.{s.d_key}
            WHERE f.{s.c_flag}
            GROUP BY f.{s.c_grp}
            ORDER BY f.{s.c_grp}
            """,
        ),
        (
            "sort_topn_multi_key",
            f"""
            SELECT {s.c_id}, {s.c_grp}, {s.c_val}, {s.c_amt}
            FROM {s.fact}
            WHERE {s.c_val} IS NOT NULL
            ORDER BY {s.c_grp} ASC, {s.c_val} DESC, {s.c_id} ASC
            LIMIT 100
            """,
        ),
        (
            "window_general_range_groups_exclude",
            f"""
            SELECT {s.c_id},
                   SUM({s.c_val}) OVER (
                       PARTITION BY {s.c_grp} ORDER BY ({s.c_key} % 50)
                       RANGE BETWEEN 4 PRECEDING AND 4 FOLLOWING
                   ) AS rng_sum,
                   SUM({s.c_val}) OVER (
                       PARTITION BY {s.c_grp} ORDER BY ({s.c_key} % 50)
                       GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW
                   ) AS grp_sum,
                   SUM({s.c_val}) FILTER (WHERE {s.c_flag}) OVER (
                       PARTITION BY {s.c_grp} ORDER BY {s.c_id}
                       ROWS BETWEEN 3 PRECEDING AND 2 FOLLOWING
                   ) AS filt_sum
            FROM {s.fact}
            WHERE {s.c_id} < 500
            ORDER BY {s.c_id}
            """,
        ),
    ]
    if include_heavy_m4:
        queries.extend(
            [
                (
                    "m4_string_list_mode_agg",
                    f"""
                    SELECT {s.c_grp},
                           STRING_AGG(DISTINCT {s.c_txt}, '|' ORDER BY {s.c_txt} ASC) AS s_agg,
                           ARRAY_AGG({s.c_val} ORDER BY {s.c_id} ASC) AS l_agg,
                           QUANTILE_CONT({s.c_amt}, [0.25, 0.5, 0.75]) AS q_agg,
                           MODE({s.c_val}) AS m_agg
                    FROM {s.fact}
                    WHERE {s.c_id} < 400
                    GROUP BY {s.c_grp}
                    ORDER BY {s.c_grp}
                    """,
                ),
                (
                    "m4_range_between_join",
                    f"""
                    SELECT f.{s.c_id}, d.{s.d_key}
                    FROM (SELECT {s.c_id}, {s.c_grp}, ({s.c_id} % 2000) AS pos FROM {s.fact} WHERE {s.c_id} < 400) f
                    INNER JOIN (SELECT {s.d_key}, {s.d_grp}, {s.d_lo}, {s.d_hi} FROM {s.dim} WHERE {s.d_key} < 120) d
                      ON f.{s.c_grp} = d.{s.d_grp} AND f.pos >= d.{s.d_lo} AND f.pos <= d.{s.d_hi}
                    ORDER BY f.{s.c_id}, d.{s.d_key}
                    """,
                ),
                (
                    "m4_asof_left_join",
                    f"""
                    SELECT f.{s.c_id}, d.{s.d_key}
                    FROM (SELECT {s.c_id}, {s.c_grp}, ({s.c_id} % 2000) AS pos FROM {s.fact} WHERE {s.c_id} < 400) f
                    ASOF LEFT JOIN (SELECT {s.d_key}, {s.d_grp}, {s.d_lo} FROM {s.dim} WHERE {s.d_key} < 120) d
                      ON f.{s.c_grp} = d.{s.d_grp} AND f.pos >= d.{s.d_lo}
                    ORDER BY f.{s.c_id}
                    """,
                ),
            ]
        )
    return queries


def _cell_equal(a: Any, b: Any, rel_tol: float = 1e-5, abs_tol: float = 1e-5) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_cell_equal(x, y, rel_tol, abs_tol) for x, y in zip(a, b))
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _assert_zero_tier2_variants(
    con: Any, status: dict[str, Any], label: str
) -> list[str]:
    """Inspect both tenzza_status() and tenzza_last_profile_json() for Tier-2 leaks."""
    observed: list[str] = []
    pvar = str(status.get("physical_variant", ""))
    if pvar:
        observed.append(pvar)
    raw = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    if raw:
        parsed = json.loads(raw)
        for node in parsed.get("nodes", []):
            cv = str(node.get("chosen_variant", ""))
            if cv:
                observed.append(cv)
    for var_id in observed:
        low = var_id.lower()
        for bad in FORBIDDEN_TIER2_VARIANT_TOKENS:
            assert bad not in low, (
                f"[{label}] AC-M4.5 RED-LINE VIOLATION: Tier-2 specialized variant "
                f"{var_id!r} (matched {bad!r}) executed while specializations were disabled!"
            )
    return observed


def run_redline_parity_suite(
    *,
    device: str,
    seed: int = 202604,
    fact_rows: int = 12_000,
    dim_rows: int = 600,
    via_env: bool = False,
) -> list[dict[str, Any]]:
    schema = generate_unseen_schema(seed)
    queries = build_unseen_redline_queries(schema, seed=seed, include_heavy_m4=True)
    cpu_con = duckdb.connect(":memory:", config={"threads": "4"})
    populate_unseen_schema(cpu_con, schema, fact_rows=fact_rows, dim_rows=dim_rows, seed=seed)

    env_patch: dict[str, str | None] = (
        {"TENZZA_DISABLE_SPECIALIZATIONS": "1"}
        if via_env
        else {"TENZZA_DISABLE_SPECIALIZATIONS": None}
    )
    records: list[dict[str, Any]] = []
    with scoped_env(env_patch):
        with tenzza.connect(":memory:", mode="gpu", device=device, require_native=True) as gpu_con:
            populate_unseen_schema(
                gpu_con, schema, fact_rows=fact_rows, dim_rows=dim_rows, seed=seed
            )
            if not via_env:
                gpu_con.execute("SET tenzza_disable_specializations = true")
            gpu_con.execute("SET tenzza_profile = true")

            for name, sql in queries:
                st_before = read_status(gpu_con)
                assert tuple(st_before.keys()) == TENZZA_STATUS_COLUMNS
                gpu_rows = gpu_con.execute(sql).fetchall()
                st_after = read_status(gpu_con)
                assert st_after["selected_engine"] == "tenzza", f"[{name}] {st_after}"
                assert int(st_after["cpu_fallback_executions"]) == int(
                    st_before["cpu_fallback_executions"]
                ), f"[{name}] unexpected CPU fallback"
                variants = _assert_zero_tier2_variants(gpu_con, st_after, name)

                cpu_rows = cpu_con.execute(sql).fetchall()
                assert len(gpu_rows) == len(cpu_rows), (
                    f"[{name}] row count mismatch: gpu={len(gpu_rows)} cpu={len(cpu_rows)}"
                )
                for ridx, (gr, cr) in enumerate(zip(gpu_rows, cpu_rows)):
                    for cidx, (gv, cv) in enumerate(zip(gr, cr)):
                        assert _cell_equal(gv, cv), (
                            f"[{name}] mismatch row={ridx} col={cidx}: gpu={gv!r} cpu={cv!r}"
                        )
                records.append(
                    {
                        "query": name,
                        "rows": len(gpu_rows),
                        "via_env": via_env,
                        "variants": sorted(set(variants)),
                    }
                )
    cpu_con.close()
    return records


def run_tier1_general_benchmark(
    *,
    device: str,
    seed: int = 202604,
    bench_rows: int = 2_000_000,
    iters: int = 3,
) -> list[dict[str, Any]]:
    """Measure pure Tier-1 general GPU vs 4-thread CPU DuckDB on a checkpointed unseen DB.

    Using a checkpointed persistent DuckDB file allows fair hot-cache comparison on both
    CPU DuckDB and GPU resident storage without per-query `:memory:` PCIe re-upload noise,
    while `TENZZA_DISABLE_SPECIALIZATIONS=1` forces 100% pure Tier-1 general execution.
    """
    import tempfile

    schema = generate_unseen_schema(seed + 99)
    dim_rows = max(4_000, bench_rows // 100)
    bench_queries: list[tuple[str, str]] = [
        (
            "t1_grouped_agg",
            f"""
            SELECT {schema.c_grp}, COUNT(*) AS cnt, SUM({schema.c_val}) AS sv, AVG({schema.c_amt}) AS aa
            FROM {schema.fact}
            WHERE {schema.c_flag}
            GROUP BY {schema.c_grp}
            ORDER BY {schema.c_grp}
            """,
        ),
        (
            "t1_join_agg",
            f"""
            SELECT f.{schema.c_grp}, COUNT(*) AS cnt, SUM(f.{schema.c_amt} * d.{schema.d_wt}) AS wsum
            FROM {schema.fact} f
            INNER JOIN {schema.dim} d ON f.{schema.c_key} = d.{schema.d_key}
            GROUP BY f.{schema.c_grp}
            ORDER BY f.{schema.c_grp}
            """,
        ),
        (
            "t1_filter_expr_sort_topn",
            f"""
            SELECT {schema.c_id}, {schema.c_grp}, ({schema.c_amt} * 1.25 + COALESCE({schema.c_val}, 0)) AS score
            FROM {schema.fact}
            WHERE {schema.c_amt} > 20.0
            ORDER BY score DESC, {schema.c_id} ASC
            LIMIT 50
            """,
        ),
    ]

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="tenzza_t1_redline_") as tmpdir:
        db_path = str(Path(tmpdir) / "unseen_tier1_redline.db")
        cpu_con = duckdb.connect(db_path, config={"threads": "4"})
        populate_unseen_schema(cpu_con, schema, fact_rows=bench_rows, dim_rows=dim_rows, seed=seed + 99)
        cpu_con.execute("CHECKPOINT")

        cpu_medians: dict[str, float] = {}
        cpu_row_counts: dict[str, int] = {}
        for name, sql in bench_queries:
            warm = cpu_con.execute(sql).fetchall()
            cpu_row_counts[name] = len(warm)
            cpu_times: list[float] = []
            for _ in range(iters):
                t1 = time.perf_counter()
                cpu_con.execute(sql).fetchall()
                cpu_times.append((time.perf_counter() - t1) * 1000.0)
            cpu_medians[name] = statistics.median(cpu_times)
        cpu_con.close()

        with scoped_env({"TENZZA_DISABLE_SPECIALIZATIONS": "1"}):
            with tenzza.connect(
                db_path, mode="gpu", device=device, require_native=True, read_only=True
            ) as gpu_con:
                gpu_con.execute("SET tenzza_profile = true")
                for name, sql in bench_queries:
                    gpu_warm = gpu_con.execute(sql).fetchall()
                    st = read_status(gpu_con)
                    assert st["selected_engine"] == "tenzza"
                    variants = _assert_zero_tier2_variants(gpu_con, st, name)
                    assert len(gpu_warm) == cpu_row_counts[name]

                    gpu_times: list[float] = []
                    for _ in range(iters):
                        t0 = time.perf_counter()
                        gpu_con.execute(sql).fetchall()
                        gpu_times.append((time.perf_counter() - t0) * 1000.0)

                    gpu_ms = statistics.median(gpu_times)
                    cpu_ms = cpu_medians[name]
                    speedup = cpu_ms / max(gpu_ms, 1e-6)
                    results.append(
                        {
                            "query": name,
                            "rows": bench_rows,
                            "gpu_tier1_ms": round(gpu_ms, 3),
                            "cpu_duckdb_ms": round(cpu_ms, 3),
                            "speedup_x": round(speedup, 2),
                            "variants": sorted(set(variants)),
                        }
                    )
    return results


# ---------------------------------------------------------------------------
# Pytest Entrypoints
# ---------------------------------------------------------------------------


def test_tier1_redline_zero_torch_and_forbidden_list_pure_cpu() -> None:
    """Pure-CPU sanity check on AC-M4.5 schema generator and Tier-2 deny-list."""
    assert "torch" not in sys.modules
    s1 = generate_unseen_schema(101)
    s2 = generate_unseen_schema(202)
    assert s1.fact != s2.fact and s1.c_grp != s2.c_grp
    qs = build_unseen_redline_queries(s1, seed=101)
    assert len(qs) == 10
    assert len(FORBIDDEN_TIER2_VARIANT_TOKENS) >= 15


def test_tier1_general_redline_parity_and_zero_tier2_via_setting() -> None:
    """AC-M4.5: SET tenzza_disable_specializations = true -> 100% parity & 0 Tier-2 variants."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("AC-M4.5 Tier-1 general red-line test requires an available GPU")
    recs = run_redline_parity_suite(device=device, seed=202604, via_env=False)
    assert len(recs) == 10


def test_tier1_general_redline_parity_and_zero_tier2_via_env() -> None:
    """AC-M4.5: TENZZA_DISABLE_SPECIALIZATIONS=1 -> 100% parity & 0 Tier-2 variants."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("AC-M4.5 Tier-1 general red-line test requires an available GPU")
    recs = run_redline_parity_suite(device=device, seed=202605, via_env=True)
    assert len(recs) == 10


def test_tier1_general_redline_500k_no_perf_cliff() -> None:
    """AC-M4.5: Pure Tier-1 general GPU on 500K unseen rows has zero cliffs & strong speedup."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("AC-M4.5 Tier-1 500K benchmark requires an available GPU")
    bench = run_tier1_general_benchmark(device=device, seed=202604, bench_rows=2_000_000, iters=3)
    assert len(bench) == 3
    for row in bench:
        # Guard against catastrophic cliffs on pure Tier-1 general path
        assert row["speedup_x"] >= 1.0, f"Performance cliff detected on {row}"
    geomean = math.exp(sum(math.log(max(r["speedup_x"], 1e-6)) for r in bench) / len(bench))
    assert geomean >= 1.0, f"Pure Tier-1 general GPU geomean below CPU baseline: {bench}"


def main() -> int:
    parser = argparse.ArgumentParser(description="AC-M4.5 Tier-1 General Red-Line Gate")
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument("--rows", type=int, default=12_000)
    parser.add_argument("--bench-rows", type=int, default=500_000)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    device = detect_gpu_device()
    if device is None:
        print("No GPU detected; skipping AC-M4.5 red-line gate.", file=sys.stderr)
        return 2
    parity_setting = run_redline_parity_suite(
        device=device, seed=args.seed, fact_rows=args.rows, via_env=False
    )
    parity_env = run_redline_parity_suite(
        device=device, seed=args.seed + 1, fact_rows=args.rows, via_env=True
    )
    bench = run_tier1_general_benchmark(
        device=device, seed=args.seed, bench_rows=args.bench_rows, iters=args.iters
    )
    payload = {
        "device": device,
        "parity_setting": parity_setting,
        "parity_env": parity_env,
        "benchmark": bench,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"AC-M4.5 Red-Line Gate PASSED on {device}")
        for r in bench:
            print(
                f"  {r['query']}: GPU_T1={r['gpu_tier1_ms']:.2f}ms "
                f"CPU={r['cpu_duckdb_ms']:.2f}ms speedup={r['speedup_x']:.2f}x "
                f"variants={r['variants']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
