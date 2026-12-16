#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anti-Overfitting ClickBench Generalization & Perturbation Test / Benchmark Suite.

Dual-mode harness usable both:
  1. Via ``pytest`` (fast correctness & generalization suite on synthetic companion
     ``.tzdb`` and ``clickbench-small-1000000.duckdb``, skipping 1M gracefully if absent), and
  2. As a standalone CLI benchmark on 100M rows (``--tenzza-db ... --ref-db ... --runs 3``).

Four anti-overfitting layers:
  - Layer 1 (``pr4148``): All 10 exact queries from Alexey Milovidov's ClickBench PR #4148
    (Q28/Q29/Q33/Q34 1-based lines in ``benchmarks/clickbench/queries.sql``).
  - Layer 2 (``fixed_perturbation``): 29 deterministic perturbations spanning 11 ClickBench
    operator families (arithmetic ungrouped aggs, grouped int + COUNT(DISTINCT), grouped
    strings, LIKE/ILIKE/NOT LIKE, ordered Top-N + OFFSET, STRLEN variants, REGEXP_REPLACE
    variants, Q30 linear aggs with GROUP BY, multi-key aggs reordered/swapped/tie-broken,
    Q40 CASE WHEN with altered predicates, DATE_TRUNC hour/day).
  - Layer 3 (``random_perturbation``): Seeded random composable mutation generator
    (``generate_random_perturbations(seed, count)``) applying 1-3 mutations over all 43
    ClickBench queries.
  - Layer 4 (``random_generated``): Grammar-based analytical SQL generator from scratch
    (``generate_random_analytical_queries(seed, count)``) over the ``hits`` schema.

Every query is verified with ``benchmarks/clickbench/verify_oracle.py``
(``compare_query_results``, 3-stage tie-aware DuckDB 1.3.0 oracle), records
``tqex_hook_status()`` telemetry (``selected_engine``, ``kernel_tier``,
``operator_family``, ``support_code``), measures Run 1/2/3 latencies against stock
DuckDB 1.3.0, and flags both performance cliffs (``tenzza_hot_ms / duckdb_hot_ms``) and
anomalous ``run2_ms / run3_ms`` derived-cache speedups.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import pathlib
import random
import re
import sys
import time
from typing import Any, Sequence

import duckdb
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CLICKBENCH_DIR = PROJECT_ROOT / "benchmarks" / "clickbench"
CLICKBENCH_QUERIES_SQL = CLICKBENCH_DIR / "queries.sql"
CLICKBENCH_1M_DB = (
    PROJECT_ROOT / "test_workloads" / "clickbench" / "generate_data" / "clickbench-small-1000000.duckdb"
)
CLICKBENCH_100M_REF_DB = (
    PROJECT_ROOT / "test_workloads" / "clickbench" / "generate_data" / "clickbench-official-99997497.duckdb"
)
DEFAULT_100M_TZDB_SHELL = pathlib.Path("/home/hzhang/.cache/tqex_scripts/local_100m_tzdb/hits.db")


def _load_verify_oracle():
    mod_name = "tqex_clickbench_verify_oracle_perturb"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, CLICKBENCH_DIR / "verify_oracle.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


verify_oracle = _load_verify_oracle()
compare_query_results = verify_oracle.compare_query_results
parse_sql_structure = verify_oracle.parse_sql_structure


# ---------------------------------------------------------------------------
# Data models & helpers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PerturbationQuery:
    layer: str
    family: str
    variant_name: str
    sql: str
    base_qid: int | None = None
    mutations: tuple[str, ...] = ()

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.family, self.variant_name, self.sql)


@dataclasses.dataclass
class QueryBenchmarkResult:
    layer: str
    family: str
    variant_name: str
    sql: str
    base_qid: int | None
    mutations: list[str]
    oracle_ok: bool
    oracle_reason: str
    row_count: int
    tenzza_runs_ms: list[float]
    tenzza_hot_ms: float | None
    duckdb_runs_ms: list[float]
    duckdb_hot_ms: float | None
    run2_over_run3: float | None
    tenzza_over_duckdb: float | None
    selected_engine: str
    kernel_tier: str
    operator_family: str
    physical_variant: str
    support_code: str
    support_message: str
    cpu_fallback_delta: int
    physical_handoff_delta: int
    native_exec_delta: int
    derived_cache_flag: bool
    perf_cliff_flag: bool
    gpu_fallback_flag: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def compute_having_threshold(row_count: int) -> int:
    """Auto-scale ClickBench Q28/Q29 HAVING COUNT(*) > 100000 threshold by dataset size."""
    if row_count >= 50_000_000:
        return 100_000
    if row_count >= 5_000_000:
        return 10_000
    if row_count >= 500_000:
        return 1_000
    return max(1, row_count // 1_000)


def load_official_clickbench_queries(path: pathlib.Path = CLICKBENCH_QUERIES_SQL) -> list[str]:
    """Load the 43 official ClickBench SQL queries (1-based line 1..43)."""
    queries = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(queries) != 43:
        raise RuntimeError(f"Expected 43 queries in {path}, found {len(queries)}")
    return queries


def detect_gpu_device() -> str | None:
    """Detect whether a CUDA or ROCm HIP GPU device is available."""
    raw = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}"
    for dev in ("/dev/nvidiactl", "/dev/kfd"):
        if os.path.exists(dev):
            return "cuda:0"
    try:
        import ctypes

        for lib_name in ("libcuda.so.1", "libcuda.so"):
            try:
                lib = ctypes.CDLL(lib_name)
                if lib.cuInit(0) == 0:
                    cnt = ctypes.c_int(0)
                    if lib.cuDeviceGetCount(ctypes.byref(cnt)) == 0 and cnt.value > 0:
                        return "cuda:0"
            except Exception:
                continue
    except Exception:
        pass
    return None


def _ensure_semicolon(sql: str) -> str:
    s = sql.strip()
    return s if s.endswith(";") else s + ";"


# ---------------------------------------------------------------------------
# Layer 1: All 10 exact Alexey Milovidov queries from ClickBench PR #4148
# ---------------------------------------------------------------------------


def get_pr4148_queries(row_count: int = 99_997_497) -> list[PerturbationQuery]:
    """Return all 10 exact queries tested by Alexey Milovidov in ClickBench PR #4148.

    Matches 1-based lines 28, 29, 33, 34 of ``benchmarks/clickbench/queries.sql``:
      - Q28 (3 queries): orig ``AVG(STRLEN(URL))``, ``AVG(STRLEN(URL) + 1)``, ``MAX(STRLEN(URL))``
      - Q29 (2 queries): orig ``(?:www\\.)?``, mobile ``(?:m\\.)?``
      - Q33 (3 queries): orig ``AVG(ResolutionWidth)``, ``MAX(ResolutionWidth)``,
        tie-broken ``ORDER BY c DESC, WatchID, ClientIP``
      - Q34 (2 queries): orig ``URL, COUNT(*)``, extended ``URL, COUNT(*), MIN(EventTime)``
    """
    h = compute_having_threshold(row_count)
    return [
        # --- Q28 (1-based line 28 = ClickBench Q27) ---
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q28",
            variant_name="Q28_orig",
            sql=(
                f"SELECT CounterID, AVG(STRLEN(URL)) AS l, COUNT(*) AS c "
                f"FROM hits WHERE URL <> '' GROUP BY CounterID "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=28,
            mutations=("orig",),
        ),
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q28",
            variant_name="Q28_plus1",
            sql=(
                f"SELECT CounterID, AVG(STRLEN(URL) + 1) AS l, COUNT(*) AS c "
                f"FROM hits WHERE URL <> '' GROUP BY CounterID "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=28,
            mutations=("strlen_plus_1",),
        ),
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q28",
            variant_name="Q28_max",
            sql=(
                f"SELECT CounterID, MAX(STRLEN(URL)) AS l, COUNT(*) AS c "
                f"FROM hits WHERE URL <> '' GROUP BY CounterID "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=28,
            mutations=("avg_to_max",),
        ),
        # --- Q29 (1-based line 29 = ClickBench Q28) ---
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q29",
            variant_name="Q29_orig",
            sql=(
                r"SELECT REGEXP_REPLACE(Referer, '^https?://(?:www\.)?([^/]+)/.*$', '\1') AS k, "
                f"AVG(STRLEN(Referer)) AS l, COUNT(*) AS c, MIN(Referer) "
                f"FROM hits WHERE Referer <> '' GROUP BY k "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=29,
            mutations=("orig",),
        ),
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q29",
            variant_name="Q29_mobile",
            sql=(
                r"SELECT REGEXP_REPLACE(Referer, '^https?://(?:m\.)?([^/]+)/.*$', '\1') AS k, "
                f"AVG(STRLEN(Referer)) AS l, COUNT(*) AS c, MIN(Referer) "
                f"FROM hits WHERE Referer <> '' GROUP BY k "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=29,
            mutations=("regexp_www_to_m",),
        ),
        # --- Q33 (1-based line 33 = ClickBench Q32) ---
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q33",
            variant_name="Q33_orig",
            sql=(
                "SELECT WatchID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) "
                "FROM hits GROUP BY WatchID, ClientIP ORDER BY c DESC LIMIT 10;"
            ),
            base_qid=33,
            mutations=("orig",),
        ),
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q33",
            variant_name="Q33_max_rw",
            sql=(
                "SELECT WatchID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), MAX(ResolutionWidth) "
                "FROM hits GROUP BY WatchID, ClientIP ORDER BY c DESC LIMIT 10;"
            ),
            base_qid=33,
            mutations=("avg_to_max",),
        ),
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q33",
            variant_name="Q33_order_tiebreak",
            sql=(
                "SELECT WatchID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) "
                "FROM hits GROUP BY WatchID, ClientIP ORDER BY c DESC, WatchID, ClientIP LIMIT 10;"
            ),
            base_qid=33,
            mutations=("order_tiebreak",),
        ),
        # --- Q34 (1-based line 34 = ClickBench Q33) ---
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q34",
            variant_name="Q34_orig",
            sql="SELECT URL, COUNT(*) AS c FROM hits GROUP BY URL ORDER BY c DESC LIMIT 10;",
            base_qid=34,
            mutations=("orig",),
        ),
        PerturbationQuery(
            layer="pr4148",
            family="pr4148_q34",
            variant_name="Q34_min_et",
            sql=(
                "SELECT URL, COUNT(*) AS c, MIN(EventTime) "
                "FROM hits GROUP BY URL ORDER BY c DESC LIMIT 10;"
            ),
            base_qid=34,
            mutations=("add_min_eventtime",),
        ),
    ]


# ---------------------------------------------------------------------------
# Layer 2: 29 deterministic general perturbations across 11 ClickBench families
# ---------------------------------------------------------------------------


def get_fixed_perturbation_queries(row_count: int = 99_997_497) -> list[PerturbationQuery]:
    """Return 29 hand-crafted general perturbations spanning 11 ClickBench families."""
    h = compute_having_threshold(row_count)
    return [
        # 1. Ungrouped aggs with arithmetic, extra MIN/MAX, filtered COUNT(DISTINCT)
        PerturbationQuery(
            layer="fixed_perturbation",
            family="ungrouped_agg",
            variant_name="ungrouped_arith_sum_avg_minmax",
            sql=(
                "SELECT SUM(AdvEngineID + 1), COUNT(*), AVG(ResolutionWidth * 2), "
                "MIN(ResolutionWidth), MAX(ResolutionWidth) FROM hits;"
            ),
            base_qid=3,
            mutations=("arith_plus1_mul2", "add_minmax"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="ungrouped_agg",
            variant_name="ungrouped_filtered_count_distinct_uid",
            sql=(
                "SELECT COUNT(DISTINCT UserID), COUNT(*), MIN(EventTime), MAX(EventTime) "
                "FROM hits WHERE AdvEngineID <> 0;"
            ),
            base_qid=5,
            mutations=("add_where", "add_count_minmax"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="ungrouped_agg",
            variant_name="ungrouped_multi_col_arith_filtered",
            sql=(
                "SELECT SUM(ResolutionWidth + 3), AVG(ResolutionHeight * 2), "
                "MIN(ClientIP), MAX(ClientIP), COUNT(*) FROM hits WHERE IsRefresh = 0;"
            ),
            base_qid=3,
            mutations=("multi_col_arith", "add_where"),
        ),
        # 2. Grouped integer + COUNT(DISTINCT) with extra MAX + 2nd ORDER BY tie-breaker
        PerturbationQuery(
            layer="fixed_perturbation",
            family="grouped_int_distinct",
            variant_name="q09_extra_max_tiebreak",
            sql=(
                "SELECT RegionID, COUNT(DISTINCT UserID) AS u, MAX(ResolutionWidth) AS max_rw "
                "FROM hits GROUP BY RegionID ORDER BY u DESC, RegionID ASC LIMIT 10;"
            ),
            base_qid=9,
            mutations=("add_max_rw", "order_tiebreak"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="grouped_int_distinct",
            variant_name="q10_extra_minmax_tiebreak",
            sql=(
                "SELECT RegionID, SUM(AdvEngineID), COUNT(*) AS c, AVG(ResolutionWidth), "
                "MAX(ResolutionWidth), COUNT(DISTINCT UserID) AS u "
                "FROM hits GROUP BY RegionID ORDER BY c DESC, RegionID ASC LIMIT 10;"
            ),
            base_qid=10,
            mutations=("add_max_rw", "order_tiebreak"),
        ),
        # 3. Grouped string key with extra AVG(ResolutionWidth), MIN/MAX(EventTime), 2-key ORDER BY
        PerturbationQuery(
            layer="fixed_perturbation",
            family="grouped_str",
            variant_name="q13_extra_avg_minmax_2key_order",
            sql=(
                "SELECT SearchPhrase, COUNT(*) AS c, AVG(ResolutionWidth) AS avg_rw, "
                "MIN(EventTime) AS min_et, MAX(EventTime) AS max_et "
                "FROM hits WHERE SearchPhrase <> '' GROUP BY SearchPhrase "
                "ORDER BY c DESC, SearchPhrase ASC LIMIT 10;"
            ),
            base_qid=13,
            mutations=("add_avg_minmax", "order_tiebreak"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="grouped_str",
            variant_name="q34_extra_avg_max_2key_order",
            sql=(
                "SELECT URL, COUNT(*) AS c, AVG(ResolutionWidth) AS avg_rw, "
                "MIN(EventTime) AS min_et, MAX(EventTime) AS max_et "
                "FROM hits WHERE URL <> '' GROUP BY URL ORDER BY c DESC, URL ASC LIMIT 10;"
            ),
            base_qid=34,
            mutations=("add_where", "add_avg_minmax", "order_tiebreak"),
        ),
        # 4. LIKE / ILIKE / NOT LIKE with different literals + extra agg + WHERE filter
        PerturbationQuery(
            layer="fixed_perturbation",
            family="string_like",
            variant_name="like_yandex_extra_agg_filter",
            sql=(
                "SELECT SearchPhrase, MIN(URL), MAX(ResolutionWidth), COUNT(*) AS c "
                "FROM hits WHERE URL LIKE '%yandex%' AND SearchPhrase <> '' AND IsRefresh = 0 "
                "GROUP BY SearchPhrase ORDER BY c DESC LIMIT 10;"
            ),
            base_qid=22,
            mutations=("like_literal_yandex", "add_max_rw", "add_where"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="string_like",
            variant_name="ilike_news_not_like_extra_agg",
            sql=(
                "SELECT SearchPhrase, MIN(URL), AVG(ResolutionWidth), COUNT(*) AS c "
                "FROM hits WHERE Title ILIKE '%news%' AND URL NOT LIKE '%.yandex.%' "
                "AND SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY c DESC LIMIT 10;"
            ),
            base_qid=23,
            mutations=("like_to_ilike", "not_like_yandex", "add_avg_rw"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="string_like",
            variant_name="like_http_not_like_google_agg",
            sql=(
                "SELECT COUNT(*), AVG(ResolutionWidth), MIN(EventTime) "
                "FROM hits WHERE URL LIKE '%http%' AND URL NOT LIKE '%google%' AND AdvEngineID = 0;"
            ),
            base_qid=21,
            mutations=("like_and_not_like", "add_avg_min", "add_where"),
        ),
        # 5. Ordered Top-N (EventTime, SearchPhrase, 2-key) with extra WHERE + LIMIT 25 OFFSET 5
        PerturbationQuery(
            layer="fixed_perturbation",
            family="ordered_topn",
            variant_name="topn_eventtime_where_limit25_offset5",
            sql=(
                "SELECT SearchPhrase, EventTime, ResolutionWidth "
                "FROM hits WHERE SearchPhrase <> '' AND ResolutionWidth > 800 "
                "ORDER BY EventTime ASC LIMIT 25 OFFSET 5;"
            ),
            base_qid=25,
            mutations=("add_where", "limit25_offset5"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="ordered_topn",
            variant_name="topn_searchphrase_where_limit25_offset5",
            sql=(
                "SELECT SearchPhrase, CounterID "
                "FROM hits WHERE SearchPhrase <> '' AND IsRefresh = 0 "
                "ORDER BY SearchPhrase ASC LIMIT 25 OFFSET 5;"
            ),
            base_qid=26,
            mutations=("add_where", "limit25_offset5"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="ordered_topn",
            variant_name="topn_2key_eventtime_searchphrase_offset5",
            sql=(
                "SELECT SearchPhrase, EventTime, WatchID "
                "FROM hits WHERE SearchPhrase <> '' AND AdvEngineID = 0 "
                "ORDER BY EventTime DESC, SearchPhrase ASC LIMIT 25 OFFSET 5;"
            ),
            base_qid=27,
            mutations=("add_where", "desc_asc", "limit25_offset5"),
        ),
        # 6. Q28-style STRLEN variants (MIN, SUM, HAVING without AVG(STRLEN))
        PerturbationQuery(
            layer="fixed_perturbation",
            family="strlen_agg",
            variant_name="q28_min_strlen",
            sql=(
                f"SELECT CounterID, MIN(STRLEN(URL)) AS l, COUNT(*) AS c "
                f"FROM hits WHERE URL <> '' GROUP BY CounterID "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC, CounterID ASC LIMIT 25;"
            ),
            base_qid=28,
            mutations=("avg_to_min_strlen", "order_tiebreak"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="strlen_agg",
            variant_name="q28_sum_strlen",
            sql=(
                f"SELECT CounterID, SUM(STRLEN(URL)) AS l, COUNT(*) AS c "
                f"FROM hits WHERE URL <> '' GROUP BY CounterID "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=28,
            mutations=("avg_to_sum_strlen",),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="strlen_agg",
            variant_name="q28_having_without_avg_strlen",
            sql=(
                f"SELECT CounterID, COUNT(*) AS c, MAX(ResolutionWidth) AS max_rw "
                f"FROM hits WHERE URL <> '' GROUP BY CounterID "
                f"HAVING COUNT(*) > {h} ORDER BY c DESC LIMIT 25;"
            ),
            base_qid=28,
            mutations=("drop_avg_strlen", "add_max_rw"),
        ),
        # 7. Q29-style REGEXP_REPLACE variants ((?:sub\.)?, no optional group, diff delimiter)
        PerturbationQuery(
            layer="fixed_perturbation",
            family="regexp_replace",
            variant_name="q29_sub_prefix",
            sql=(
                r"SELECT REGEXP_REPLACE(Referer, '^https?://(?:sub\.)?([^/]+)/.*$', '\1') AS k, "
                f"AVG(STRLEN(Referer)) AS l, COUNT(*) AS c, MIN(Referer) "
                f"FROM hits WHERE Referer <> '' GROUP BY k "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=29,
            mutations=("regexp_www_to_sub",),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="regexp_replace",
            variant_name="q29_no_optional_group",
            sql=(
                r"SELECT REGEXP_REPLACE(Referer, '^https?://([^/]+)/.*$', '\1') AS k, "
                f"AVG(STRLEN(Referer)) AS l, COUNT(*) AS c, MIN(Referer) "
                f"FROM hits WHERE Referer <> '' GROUP BY k "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=29,
            mutations=("regexp_drop_optional_group",),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="regexp_replace",
            variant_name="q29_diff_delim_host_strip",
            sql=(
                r"SELECT REGEXP_REPLACE(Referer, '^https?://([^/?#]+).*$', '\1') AS k, "
                f"MAX(STRLEN(Referer)) AS l, COUNT(*) AS c "
                f"FROM hits WHERE Referer <> '' GROUP BY k "
                f"HAVING COUNT(*) > {h} ORDER BY l DESC LIMIT 25;"
            ),
            base_qid=29,
            mutations=("regexp_diff_delimiter", "avg_to_max"),
        ),
        # 8. Q30-style linear aggs WITH GROUP BY AdvEngineID
        PerturbationQuery(
            layer="fixed_perturbation",
            family="linear_aggs_grouped",
            variant_name="q30_linear_grouped_advengine",
            sql=(
                "SELECT AdvEngineID, "
                "SUM(ResolutionWidth), SUM(ResolutionWidth + 1), SUM(ResolutionWidth + 2), "
                "SUM(ResolutionWidth + 3), SUM(ResolutionWidth + 4), SUM(ResolutionWidth + 5), "
                "SUM(ResolutionWidth + 6), SUM(ResolutionWidth + 7), SUM(ResolutionWidth + 8), "
                "SUM(ResolutionWidth + 9) "
                "FROM hits GROUP BY AdvEngineID ORDER BY AdvEngineID ASC LIMIT 25;"
            ),
            base_qid=30,
            mutations=("add_group_by_advengine",),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="linear_aggs_grouped",
            variant_name="q30_linear_scaled_offset_grouped",
            sql=(
                "SELECT AdvEngineID, SUM(ResolutionWidth * 2 + 1), AVG(ResolutionWidth + 5), "
                "COUNT(*) AS c FROM hits WHERE ResolutionWidth > 0 "
                "GROUP BY AdvEngineID ORDER BY c DESC LIMIT 25;"
            ),
            base_qid=30,
            mutations=("add_group_by_advengine", "scaled_affine", "add_where"),
        ),
        # 9. Q31/Q32/Q33-style multi-key grouped aggs (MAX/MIN swapped, reordered, extra, tie-break)
        PerturbationQuery(
            layer="fixed_perturbation",
            family="multikey_grouped",
            variant_name="q31_max_min_swapped",
            sql=(
                "SELECT SearchEngineID, ClientIP, COUNT(*) AS c, MAX(IsRefresh), MIN(ResolutionWidth) "
                "FROM hits WHERE SearchPhrase <> '' GROUP BY SearchEngineID, ClientIP "
                "ORDER BY c DESC, SearchEngineID ASC, ClientIP ASC LIMIT 10;"
            ),
            base_qid=31,
            mutations=("swap_sum_avg_to_max_min", "order_tiebreak"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="multikey_grouped",
            variant_name="q32_reordered_aggs",
            sql=(
                "SELECT WatchID, ClientIP, AVG(ResolutionWidth) AS avg_rw, COUNT(*) AS c, "
                "SUM(IsRefresh) AS s FROM hits WHERE SearchPhrase <> '' "
                "GROUP BY WatchID, ClientIP ORDER BY c DESC, WatchID ASC, ClientIP ASC LIMIT 10;"
            ),
            base_qid=32,
            mutations=("reorder_aggs", "order_tiebreak"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="multikey_grouped",
            variant_name="q33_extra_max_rw",
            sql=(
                "SELECT WatchID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), "
                "AVG(ResolutionWidth), MAX(ResolutionWidth) "
                "FROM hits GROUP BY WatchID, ClientIP ORDER BY c DESC, WatchID, ClientIP LIMIT 10;"
            ),
            base_qid=33,
            mutations=("add_max_rw", "order_tiebreak"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="multikey_grouped",
            variant_name="q33_reordered_aggs_min_max",
            sql=(
                "SELECT WatchID, ClientIP, AVG(ResolutionWidth), COUNT(*) AS c, "
                "MIN(IsRefresh), MAX(ResolutionWidth) "
                "FROM hits GROUP BY WatchID, ClientIP ORDER BY c DESC, WatchID, ClientIP LIMIT 10;"
            ),
            base_qid=33,
            mutations=("reorder_aggs", "add_minmax", "order_tiebreak"),
        ),
        # 10. Q40-style CASE WHEN with different predicate & ELSE literal
        PerturbationQuery(
            layer="fixed_perturbation",
            family="case_when_grouped",
            variant_name="q40_case_eventtime_reswidth",
            sql=(
                "SELECT TraficSourceID, SearchEngineID, AdvEngineID, "
                "CASE WHEN EventTime > TIMESTAMP '2013-07-15 00:00:00' AND ResolutionWidth > 1000 "
                "THEN Referer ELSE 'other' END AS Src, URL AS Dst, COUNT(*) AS PageViews "
                "FROM hits WHERE CounterID = 62 AND EventDate >= DATE '2013-07-01' "
                "AND EventDate <= DATE '2013-07-31' AND IsRefresh = 0 "
                "GROUP BY TraficSourceID, SearchEngineID, AdvEngineID, Src, Dst "
                "ORDER BY PageViews DESC LIMIT 10 OFFSET 5;"
            ),
            base_qid=40,
            mutations=("case_eventtime_reswidth", "else_other", "offset5"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="case_when_grouped",
            variant_name="q40_case_global_reswidth_extra_agg",
            sql=(
                "SELECT AdvEngineID, "
                "CASE WHEN EventTime > TIMESTAMP '2013-07-15 00:00:00' AND ResolutionWidth > 1000 "
                "THEN Referer ELSE 'other' END AS Src, COUNT(*) AS c, AVG(ResolutionWidth) AS avg_rw "
                "FROM hits WHERE Referer <> '' GROUP BY AdvEngineID, Src "
                "ORDER BY c DESC LIMIT 15;"
            ),
            base_qid=40,
            mutations=("case_eventtime_reswidth", "global_scope", "add_avg_rw"),
        ),
        # 11. DATE_TRUNC('hour'/'day', EventTime) grouped counts with extra MIN/MAX(ResolutionWidth)
        PerturbationQuery(
            layer="fixed_perturbation",
            family="date_trunc_grouped",
            variant_name="q43_date_trunc_hour_min_rw",
            sql=(
                "SELECT DATE_TRUNC('hour', EventTime) AS H, COUNT(*) AS PageViews, "
                "MIN(ResolutionWidth) AS min_rw "
                "FROM hits WHERE EventDate >= DATE '2013-07-01' AND EventDate <= DATE '2013-07-31' "
                "AND IsRefresh = 0 AND DontCountHits = 0 "
                "GROUP BY DATE_TRUNC('hour', EventTime) ORDER BY H ASC LIMIT 25;"
            ),
            base_qid=43,
            mutations=("date_trunc_hour", "add_min_rw"),
        ),
        PerturbationQuery(
            layer="fixed_perturbation",
            family="date_trunc_grouped",
            variant_name="q43_date_trunc_day_min_max_rw",
            sql=(
                "SELECT DATE_TRUNC('day', EventTime) AS D, COUNT(*) AS PageViews, "
                "MIN(ResolutionWidth) AS min_rw, MAX(ResolutionWidth) AS max_rw "
                "FROM hits WHERE EventDate >= DATE '2013-07-01' AND EventDate <= DATE '2013-07-31' "
                "AND IsRefresh = 0 GROUP BY DATE_TRUNC('day', EventTime) ORDER BY D ASC LIMIT 31;"
            ),
            base_qid=43,
            mutations=("date_trunc_day", "add_minmax_rw"),
        ),
    ]


def get_all_fixed_queries(row_count: int = 99_997_497) -> list[PerturbationQuery]:
    """Return Layer 1 (10 PR #4148) + Layer 2 (29 fixed perturbations) = 39 queries."""
    return get_pr4148_queries(row_count=row_count) + get_fixed_perturbation_queries(row_count=row_count)


def get_fixed_query_tuples(row_count: int = 99_997_497) -> list[tuple[str, str, str]]:
    """Return ``(family, variant_name, sql)`` tuples for all 39 fixed queries."""
    return [q.as_tuple() for q in get_all_fixed_queries(row_count=row_count)]


# ---------------------------------------------------------------------------
# Layer 3: Seeded Random Query Perturbation Generator over all 43 ClickBench queries
# ---------------------------------------------------------------------------

_SAFE_ARITH_COLS = (
    "ResolutionWidth",
    "ResolutionHeight",
    "AdvEngineID",
    "IsRefresh",
    "WindowClientWidth",
    "WindowClientHeight",
    "MobilePhone",
    "SearchEngineID",
)

_EXTRA_WHERE_PREDS = (
    "ResolutionWidth > 800",
    "ResolutionWidth >= 1024",
    "IsRefresh = 0",
    "AdvEngineID <> 0",
    "DontCountHits = 0",
    "IsMobile = 0",
    "EventDate >= DATE '2013-07-01'",
    "ResolutionHeight > 400",
)

_EXTRA_AGG_SPECS = (
    ("MAX(ResolutionWidth)", "p_max_rw"),
    ("MIN(ResolutionWidth)", "p_min_rw"),
    ("AVG(ResolutionWidth)", "p_avg_rw"),
    ("MIN(EventTime)", "p_min_et"),
    ("MAX(EventTime)", "p_max_et"),
    ("SUM(IsRefresh)", "p_sum_ref"),
    ("COUNT(DISTINCT RegionID)", "p_du_reg"),
)

_REGEXP_ALT_PATTERNS = (
    r"^https?://(?:m\.)?([^/]+)/.*$",
    r"^https?://(?:cdn\.)?([^/]+)/.*$",
    r"^https?://(?:shop\.)?([^/]+)/.*$",
    r"^https?://(?:sub\.)?([^/]+)/.*$",
    r"^https?://([^/]+)/.*$",
)

_LIKE_ALT_LITERALS = ("%yandex%", "%http%", "%mail%", "%news%", "%org%", "%ru%")
_CASE_ALT_PREDS = (
    "ResolutionWidth > 1000 AND IsRefresh = 0",
    "EventTime > TIMESTAMP '2013-07-15 00:00:00' AND ResolutionWidth > 800",
    "AdvEngineID <> 0 OR SearchEngineID <> 0",
)
_CASE_ALT_ELSES = ("'other'", "'direct'", "'none'")
_ADD_GROUP_KEYS = ("AdvEngineID", "IsMobile", "TraficSourceID", "SearchEngineID")


def _rebuild_sql(st: dict[str, Any]) -> str:
    parts = [f"SELECT {st['select_clause']} FROM {st['from_clause']}"]
    if st["where_clause"]:
        parts.append(f"WHERE {st['where_clause']}")
    if st["group_clause"]:
        parts.append(f"GROUP BY {st['group_clause']}")
    if st["having_clause"]:
        parts.append(f"HAVING {st['having_clause']}")
    if st["order_clause"]:
        parts.append(f"ORDER BY {st['order_clause']}")
    if st["limit"] is not None:
        parts.append(f"LIMIT {st['limit']}")
    if st["offset"]:
        parts.append(f"OFFSET {st['offset']}")
    return " ".join(parts) + ";"


def _scale_existing_having(having_clause: str, row_count: int) -> str:
    if not having_clause:
        return having_clause
    h = compute_having_threshold(row_count)
    return re.sub(
        r"(COUNT\s*\(\s*\*\s*\)\s*>\s*)100000\b",
        rf"\g<1>{h}",
        having_clause,
        flags=re.IGNORECASE,
    )


def _format_select_items(items: list[dict[str, Any]]) -> str:
    rendered = []
    for it in items:
        if it["alias"]:
            rendered.append(f"{it['expr']} AS {it['alias']}")
        else:
            rendered.append(it["expr"])
    return ", ".join(rendered)


def _apply_random_mutation(
    st: dict[str, Any],
    base_qid: int,
    rng: random.Random,
    row_count: int,
    applied: set[str],
) -> str | None:
    """Apply one valid composable mutation in-place to parsed query state ``st``."""
    items: list[dict[str, Any]] = st["select_items"]
    is_star: bool = st["is_star"]
    has_group: bool = bool(st["group_clause"])
    has_agg: bool = any(it["is_agg"] for it in items)
    has_regexp = "REGEXP_REPLACE" in st["select_clause"].upper()
    has_like = bool(re.search(r"\bLIKE\b", st["where_clause"], flags=re.IGNORECASE))
    has_case = "CASE WHEN" in st["select_clause"].upper()

    # Build candidate mutator names valid for the current query shape.
    candidates: list[str] = []

    if not is_star and has_agg:
        # 1. swap_agg: find swappable AVG/MIN/MAX/SUM not directly referenced by expr in ORDER BY
        order_lower = st["order_clause"].lower()
        swappable = [
            i
            for i, it in enumerate(items)
            if it["is_agg"]
            and re.match(r"^(AVG|SUM|MIN|MAX)\s*\(", it["expr"], flags=re.IGNORECASE)
            and (it["alias"] or it["expr"].lower() not in order_lower)
        ]
        if swappable and "swap_agg" not in applied:
            candidates.append("swap_agg")

        # 2. add_agg
        if len(items) < 25 and "add_agg" not in applied:
            candidates.append("add_agg")

        # 3. reorder_aggs (keep non-agg keys intact at front)
        agg_indices = [i for i, it in enumerate(items) if it["is_agg"]]
        if len(agg_indices) >= 2 and len(items) <= 20 and "reorder_aggs" not in applied:
            candidates.append("reorder_aggs")

        # 4. inject_arith (safe numeric col or STRLEN inside agg)
        arith_targets = [
            i
            for i, it in enumerate(items)
            if it["is_agg"]
            and (
                re.search(r"\bSTRLEN\s*\(\s*\w+\s*\)", it["expr"], flags=re.IGNORECASE)
                or any(
                    re.search(rf"\(\s*{col}\s*\)", it["expr"], flags=re.IGNORECASE)
                    for col in _SAFE_ARITH_COLS
                )
            )
            and (it["alias"] or it["expr"].lower() not in order_lower)
        ]
        if arith_targets and "inject_arith" not in applied:
            candidates.append("inject_arith")

    if has_regexp and "mutate_regexp" not in applied:
        candidates.append("mutate_regexp")

    if has_like and "mutate_like" not in applied:
        candidates.append("mutate_like")

    if has_case and "mutate_case_when" not in applied:
        candidates.append("mutate_case_when")

    if "add_where" not in applied:
        candidates.append("add_where")

    if has_group and "mutate_having" not in applied:
        candidates.append("mutate_having")

    if (st["order_clause"] or has_group) and "tiebreak_order_limit" not in applied:
        candidates.append("tiebreak_order_limit")

    if not is_star and not has_group and has_agg and "add_group_by" not in applied:
        candidates.append("add_group_by")

    if not candidates:
        return None

    choice = rng.choice(candidates)

    if choice == "swap_agg":
        order_lower = st["order_clause"].lower()
        swappable = [
            i
            for i, it in enumerate(items)
            if it["is_agg"]
            and re.match(r"^(AVG|SUM|MIN|MAX)\s*\(", it["expr"], flags=re.IGNORECASE)
            and (it["alias"] or it["expr"].lower() not in order_lower)
        ]
        idx = rng.choice(swappable)
        expr = items[idx]["expr"]
        m = re.match(r"^(AVG|SUM|MIN|MAX)(\s*\(.*\))$", expr, flags=re.IGNORECASE)
        assert m is not None
        fn = m.group(1).upper()
        rest = m.group(2)
        # Only swap to AVG/SUM if inner arg is numeric/STRLEN; MIN/MAX always valid on any type.
        inner = rest.strip()[1:-1].strip()
        is_numeric_inner = bool(
            re.match(r"^STRLEN\s*\(", inner, flags=re.IGNORECASE)
            or any(re.search(rf"\b{c}\b", inner, flags=re.IGNORECASE) for c in _SAFE_ARITH_COLS)
            or re.match(r"^(UserID|WatchID|ClientIP|CounterID|RegionID)$", inner, flags=re.IGNORECASE)
        )
        pool = ["MIN", "MAX"] + (["AVG", "SUM"] if is_numeric_inner else [])
        pool = [p for p in pool if p != fn]
        new_fn = rng.choice(pool)
        items[idx] = dict(items[idx], expr=f"{new_fn}{rest}")
        st["select_clause"] = _format_select_items(items)
        return f"swap_agg({fn}->{new_fn})"

    if choice == "add_agg":
        existing_exprs = {it["expr"].upper() for it in items}
        existing_aliases = {(it["alias"] or "").lower() for it in items}
        avail = [
            (e, a)
            for (e, a) in _EXTRA_AGG_SPECS
            if e.upper() not in existing_exprs and a.lower() not in existing_aliases
        ]
        if not avail:
            return None
        expr, alias = rng.choice(avail)
        items.append({"raw": f"{expr} AS {alias}", "expr": expr, "alias": alias, "is_agg": True})
        st["select_clause"] = _format_select_items(items)
        return f"add_agg({alias})"

    if choice == "reorder_aggs":
        agg_indices = [i for i, it in enumerate(items) if it["is_agg"]]
        aggs = [items[i] for i in agg_indices]
        orig = list(aggs)
        for _ in range(5):
            rng.shuffle(aggs)
            if aggs != orig:
                break
        else:
            aggs = list(reversed(aggs))
        for pos, new_it in zip(agg_indices, aggs):
            items[pos] = new_it
        st["select_clause"] = _format_select_items(items)
        return "reorder_aggs"

    if choice == "inject_arith":
        order_lower = st["order_clause"].lower()
        arith_targets = [
            i
            for i, it in enumerate(items)
            if it["is_agg"]
            and (
                re.search(r"\bSTRLEN\s*\(\s*\w+\s*\)", it["expr"], flags=re.IGNORECASE)
                or any(
                    re.search(rf"\(\s*{col}\s*\)", it["expr"], flags=re.IGNORECASE)
                    for col in _SAFE_ARITH_COLS
                )
            )
            and (it["alias"] or it["expr"].lower() not in order_lower)
        ]
        idx = rng.choice(arith_targets)
        expr = items[idx]["expr"]
        k = rng.choice([1, 2, 3, 5])
        if re.search(r"\bSTRLEN\s*\(\s*\w+\s*\)", expr, flags=re.IGNORECASE):
            new_expr = re.sub(
                r"(\bSTRLEN\s*\(\s*\w+\s*\))",
                rf"\1 + {k}",
                expr,
                count=1,
                flags=re.IGNORECASE,
            )
            tag = f"arith_strlen_plus_{k}"
        else:
            op = rng.choice([f"+ {k}", "* 2"])
            new_expr = re.sub(
                r"\(\s*(" + "|".join(_SAFE_ARITH_COLS) + r")\s*\)",
                rf"(\1 {op})",
                expr,
                count=1,
                flags=re.IGNORECASE,
            )
            tag = f"arith_col_{op.replace(' ', '')}"
        if new_expr == expr:
            return None
        items[idx] = dict(items[idx], expr=new_expr)
        st["select_clause"] = _format_select_items(items)
        return tag

    if choice == "mutate_regexp":
        pat = rng.choice(_REGEXP_ALT_PATTERNS)
        new_sel = re.sub(
            r"(REGEXP_REPLACE\s*\(\s*\w+\s*,\s*')[^']+(')",
            lambda m: m.group(1) + pat + m.group(2),
            st["select_clause"],
            count=1,
            flags=re.IGNORECASE,
        )
        if new_sel == st["select_clause"]:
            return None
        st["select_clause"] = new_sel
        for it in items:
            if "REGEXP_REPLACE" in it["expr"].upper():
                it["expr"] = re.sub(
                    r"(REGEXP_REPLACE\s*\(\s*\w+\s*,\s*')[^']+(')",
                    lambda m: m.group(1) + pat + m.group(2),
                    it["expr"],
                    count=1,
                    flags=re.IGNORECASE,
                )
        return "mutate_regexp"

    if choice == "mutate_like":
        w = st["where_clause"]
        mode = rng.choice(["literal", "ilike", "not_like"])
        if mode == "literal":
            lit = rng.choice(_LIKE_ALT_LITERALS)
            new_w = re.sub(
                r"(\b(?:NOT\s+)?I?LIKE\s+)'[^']+'",
                lambda m: f"{m.group(1)}'{lit}'",
                w,
                count=1,
                flags=re.IGNORECASE,
            )
            tag = f"like_lit({lit})"
        elif mode == "ilike":
            new_w = re.sub(r"\bLIKE\b", "ILIKE", w, count=1, flags=re.IGNORECASE)
            tag = "like_to_ilike"
        else:
            if re.search(r"\bNOT\s+LIKE\b", w, flags=re.IGNORECASE):
                new_w = re.sub(r"\bNOT\s+LIKE\b", "LIKE", w, count=1, flags=re.IGNORECASE)
                tag = "not_like_to_like"
            else:
                new_w = re.sub(r"\bLIKE\b", "NOT LIKE", w, count=1, flags=re.IGNORECASE)
                tag = "like_to_not_like"
        if new_w == w:
            return None
        st["where_clause"] = new_w
        return tag

    if choice == "mutate_case_when":
        pred = rng.choice(_CASE_ALT_PREDS)
        els = rng.choice(_CASE_ALT_ELSES)
        pat_re = re.compile(
            r"(CASE\s+WHEN\s+)(.+?)(\s+THEN\s+.+?\s+ELSE\s+)('[^']*')(\s+END)",
            flags=re.IGNORECASE,
        )
        if not pat_re.search(st["select_clause"]):
            return None
        st["select_clause"] = pat_re.sub(
            lambda m: f"{m.group(1)}({pred}){m.group(3)}{els}{m.group(5)}",
            st["select_clause"],
            count=1,
        )
        for it in items:
            if "CASE WHEN" in it["expr"].upper():
                it["expr"] = pat_re.sub(
                    lambda m: f"{m.group(1)}({pred}){m.group(3)}{els}{m.group(5)}",
                    it["expr"],
                    count=1,
                )
        return "mutate_case_when"

    if choice == "add_where":
        # Avoid contradicting existing predicates (e.g. don't add AdvEngineID <> 0 if AdvEngineID = 0)
        w_up = st["where_clause"].upper()
        avail_preds = [
            p
            for p in _EXTRA_WHERE_PREDS
            if p.upper() not in w_up
            and not ("ADVENGINEID = 0" in w_up and "ADVENGINEID <> 0" in p.upper())
            and not ("ISREFRESH <> 0" in w_up and "ISREFRESH = 0" in p.upper())
        ]
        if not avail_preds:
            return None
        pred = rng.choice(avail_preds)
        if st["where_clause"]:
            st["where_clause"] = f"({st['where_clause']}) AND {pred}"
        else:
            st["where_clause"] = pred
        return f"add_where({pred.split()[0]})"

    if choice == "mutate_having":
        base_h = compute_having_threshold(row_count)
        if st["having_clause"]:
            scaled = max(1, int(base_h * rng.choice([0.5, 0.75, 1.25, 1.5])))
            st["having_clause"] = f"COUNT(*) > {scaled}"
            return f"mutate_having({scaled})"
        mode = rng.choice(["count", "max_rw"])
        if mode == "count":
            k = rng.choice([1, 2, max(2, base_h // 20)])
            st["having_clause"] = f"COUNT(*) > {k}"
            return f"add_having_cnt({k})"
        st["having_clause"] = "MAX(ResolutionWidth) > 500"
        return "add_having_max_rw"

    if choice == "tiebreak_order_limit":
        # Choose a safe projected tie-breaker column/alias.
        if is_star:
            tb = "WatchID ASC"
        else:
            non_agg_items = [it for it in items if not it["is_agg"]]
            if base_qid in (32, 33) and any(it["expr"].lower() == "watchid" for it in non_agg_items):
                tb = "WatchID ASC, ClientIP DESC"
            elif non_agg_items:
                # Pick first non-constant key expression or alias.
                key_it = next(
                    (it for it in non_agg_items if not it["expr"].strip().isdigit()),
                    non_agg_items[0],
                )
                key_ref = key_it["alias"] if key_it["alias"] else key_it["expr"]
                tb = f"{key_ref} ASC"
            else:
                tb = None

        if st["order_clause"] and tb and tb.split()[0].lower() not in st["order_clause"].lower():
            st["order_clause"] = f"{st['order_clause']}, {tb}"
        elif not st["order_clause"] and tb:
            st["order_clause"] = tb

        # Vary LIMIT / OFFSET safely (keep OFFSET small so 1M / synthetic still returns rows).
        st["limit"] = rng.choice([10, 15, 20, 25])
        if st["offset"] and row_count < 50_000_000:
            st["offset"] = rng.choice([0, 2, 5])
        elif not st["offset"] and rng.random() < 0.4:
            st["offset"] = rng.choice([2, 5])
        return "tiebreak_order_limit"

    if choice == "add_group_by":
        gcol = rng.choice(_ADD_GROUP_KEYS)
        items.insert(0, {"raw": gcol, "expr": gcol, "alias": None, "is_agg": False})
        st["select_clause"] = _format_select_items(items)
        st["group_clause"] = gcol
        st["order_clause"] = f"{gcol} ASC"
        st["limit"] = 25
        st["offset"] = 0
        return f"add_group_by({gcol})"

    return None


def generate_random_perturbations(
    seed: int,
    count: int,
    *,
    row_count: int = 99_997_497,
    base_queries: Sequence[str] | None = None,
) -> list[PerturbationQuery]:
    """Layer 3: Deterministically generate ``count`` randomly perturbed ClickBench queries.

    Draws base queries across all 43 ClickBench queries (shuffled round-robin coverage) and
    applies 1-3 composable SQL mutations to each.
    """
    if count <= 0:
        return []
    queries = list(base_queries) if base_queries is not None else load_official_clickbench_queries()
    rng = random.Random(seed)
    results: list[PerturbationQuery] = []
    seen_sql: set[str] = set()

    # Round-robin shuffled order across all 43 ClickBench queries so small counts get wide coverage.
    qid_pool: list[int] = []
    attempts = 0
    max_attempts = max(200, count * 20)

    while len(results) < count and attempts < max_attempts:
        attempts += 1
        if not qid_pool:
            qid_pool = list(range(1, len(queries) + 1))
            rng.shuffle(qid_pool)
        base_qid = qid_pool.pop()
        base_sql = queries[base_qid - 1]
        parsed = parse_sql_structure(base_sql)

        # Deep-copy mutable state for this query.
        st: dict[str, Any] = {
            "select_clause": parsed["select_clause"],
            "from_clause": parsed["from_clause"],
            "where_clause": parsed["where_clause"],
            "group_clause": parsed["group_clause"],
            "having_clause": _scale_existing_having(parsed["having_clause"], row_count),
            "order_clause": parsed["order_clause"],
            "limit": parsed["limit"],
            "offset": parsed["offset"],
            "is_star": parsed["is_star"],
            "select_items": [dict(it) for it in parsed["select_items"]],
        }
        # Scale large offsets (e.g. Q39..Q43 OFFSET 1000/10000) down on non-100M datasets so
        # perturbed queries return non-empty rows during 1M/synthetic testing.
        if row_count < 50_000_000 and st["offset"] > 20:
            st["offset"] = 5

        n_muts = rng.randint(1, 3)
        applied_tags: list[str] = []
        applied_kinds: set[str] = set()
        for _ in range(n_muts):
            tag = _apply_random_mutation(st, base_qid, rng, row_count, applied_kinds)
            if tag is not None:
                applied_tags.append(tag)
                applied_kinds.add(tag.split("(", 1)[0])

        if not applied_tags:
            continue

        sql = _rebuild_sql(st)
        if sql in seen_sql:
            continue
        seen_sql.add(sql)
        idx = len(results) + 1
        results.append(
            PerturbationQuery(
                layer="random_perturbation",
                family=f"rand_perturb_q{base_qid:02d}",
                variant_name=f"rp{idx:03d}_q{base_qid:02d}_{'_'.join(t.split('(')[0] for t in applied_tags[:2])}",
                sql=sql,
                base_qid=base_qid,
                mutations=tuple(applied_tags),
            )
        )

    return results


# ---------------------------------------------------------------------------
# Layer 4: Grammar-Based Random Analytical SQL Generator (from scratch over hits schema)
# ---------------------------------------------------------------------------

_GEN_GROUP_KEYS: tuple[tuple[str, str], ...] = (
    ("AdvEngineID", "int"),
    ("IsRefresh", "int"),
    ("IsMobile", "int"),
    ("TraficSourceID", "int"),
    ("SearchEngineID", "int"),
    ("MobilePhone", "int"),
    ("OS", "int"),
    ("UserAgent", "int"),
    ("CounterID", "int"),
    ("RegionID", "int"),
    ("DontCountHits", "int"),
    ("ClientIP", "int"),
    ("SearchPhrase", "str"),
    ("MobilePhoneModel", "str"),
    ("BrowserLanguage", "str"),
    ("BrowserCountry", "str"),
    ("URL", "str"),
    ("Referer", "str"),
    ("EventDate", "temporal"),
    ("DATE_TRUNC('hour', EventTime)", "temporal"),
    ("DATE_TRUNC('day', EventTime)", "temporal"),
    ("extract(hour FROM EventTime)", "temporal"),
)

_GEN_NUMERIC_MEASURES: tuple[str, ...] = (
    "ResolutionWidth",
    "ResolutionHeight",
    "AdvEngineID",
    "IsRefresh",
    "WindowClientWidth",
    "WindowClientHeight",
    "MobilePhone",
    "SearchEngineID",
    "OS",
    "UserAgent",
)

_GEN_MINMAX_COLS: tuple[str, ...] = (
    "ResolutionWidth",
    "ResolutionHeight",
    "EventTime",
    "EventDate",
    "CounterID",
    "RegionID",
    "ClientIP",
    "URL",
    "Referer",
)

_GEN_DISTINCT_COLS: tuple[str, ...] = (
    "UserID",
    "RegionID",
    "CounterID",
    "SearchPhrase",
    "MobilePhoneModel",
    "AdvEngineID",
    "OS",
)

_GEN_STR_LEN_COLS: tuple[str, ...] = ("URL", "Referer", "SearchPhrase", "Title")

_GEN_WHERE_ATOMS: tuple[str, ...] = (
    "IsRefresh = 0",
    "AdvEngineID <> 0",
    "AdvEngineID = 0",
    "DontCountHits = 0",
    "IsMobile = 0",
    "CounterID = 62",
    "ResolutionWidth > 800",
    "ResolutionWidth >= 1024",
    "ResolutionHeight > 480",
    "WindowClientWidth > 500",
    "EventTime BETWEEN TIMESTAMP '2013-07-15 00:00:00' AND TIMESTAMP '2013-07-15 12:00:00'",
    "ResolutionWidth BETWEEN 640 AND 1920",
    "RegionID BETWEEN 1 AND 50000",
    "TraficSourceID IN (-1, 0, 1, 2, 6)",
    "AdvEngineID IN (0, 1, 2, 3)",
    "SearchEngineID IN (0, 2, 3, 22)",
    "URL LIKE '%http%'",
    "URL NOT LIKE '%google%'",
    "Title ILIKE '%news%'",
    "SearchPhrase <> ''",
    "Referer <> ''",
    "URL <> ''",
    "MobilePhoneModel <> ''",
)


def _gen_random_agg_expr(rng: random.Random, used_exprs: set[str]) -> str:
    for _ in range(20):
        kind = rng.choice(["count_star", "sum", "avg", "min", "max", "count_distinct", "strlen_agg"])
        if kind == "count_star":
            expr = "COUNT(*)"
        elif kind in ("sum", "avg"):
            col = rng.choice(_GEN_NUMERIC_MEASURES)
            fn = kind.upper()
            r = rng.random()
            if r < 0.30:
                k = rng.choice([1, 2, 3, 5, 7])
                expr = f"{fn}({col} + {k})"
            elif r < 0.45:
                expr = f"{fn}({col} * 2)"
            else:
                expr = f"{fn}({col})"
        elif kind in ("min", "max"):
            col = rng.choice(_GEN_MINMAX_COLS)
            expr = f"{kind.upper()}({col})"
        elif kind == "count_distinct":
            col = rng.choice(_GEN_DISTINCT_COLS)
            expr = f"COUNT(DISTINCT {col})"
        else:
            scol = rng.choice(_GEN_STR_LEN_COLS)
            fn = rng.choice(["AVG", "MAX", "MIN", "SUM"])
            if rng.random() < 0.45:
                k = rng.choice([1, 2, 4])
                expr = f"{fn}(STRLEN({scol}) + {k})"
            else:
                expr = f"{fn}(STRLEN({scol}))"
        if expr not in used_exprs:
            used_exprs.add(expr)
            return expr
    return "COUNT(*)"


def _gen_random_where(rng: random.Random) -> str:
    n_preds = rng.choices([0, 1, 2, 3], weights=[20, 35, 30, 15], k=1)[0]
    if n_preds == 0:
        return ""
    chosen: list[str] = []
    used_cols: set[str] = set()
    pool = list(_GEN_WHERE_ATOMS)
    rng.shuffle(pool)
    for atom in pool:
        col_head = atom.split()[0].lower()
        # Keep predicates on distinct columns to avoid tautologies/contradictions.
        if col_head in used_cols:
            continue
        chosen.append(atom)
        used_cols.add(col_head)
        if len(chosen) == n_preds:
            break
    if len(chosen) == 1:
        return chosen[0]
    if len(chosen) == 2 and rng.random() < 0.25:
        return f"({chosen[0]} OR {chosen[1]})"
    if len(chosen) == 3 and rng.random() < 0.25:
        return f"{chosen[0]} AND ({chosen[1]} OR {chosen[2]})"
    return " AND ".join(chosen)


def generate_random_analytical_queries(
    seed: int,
    count: int,
    *,
    row_count: int = 99_997_497,
) -> list[PerturbationQuery]:
    """Layer 4: Grammar-based random analytical SQL generator from scratch over ``hits``.

    Independent of ``benchmarks/clickbench/queries.sql``: randomly synthesizes 0-3 GROUP BY
    keys (fixed, string, temporal), 1-5 aggregates (with occasional arithmetic / STRLEN),
    0-3 WHERE predicates (AND/OR), optional HAVING, and optional 1-3 key ORDER BY + LIMIT/OFFSET.
    """
    if count <= 0:
        return []
    rng = random.Random(seed)
    results: list[PerturbationQuery] = []
    seen_sql: set[str] = set()
    h_base = compute_having_threshold(row_count)

    attempts = 0
    max_attempts = max(200, count * 15)
    while len(results) < count and attempts < max_attempts:
        attempts += 1
        n_groups = rng.choices([0, 1, 2, 3], weights=[20, 35, 30, 15], k=1)[0]
        n_aggs = rng.randint(1, 5)

        group_specs: list[tuple[str, str]] = []
        if n_groups > 0:
            # Prefer at most 1 very high-cardinality key (ClientIP/URL/Referer) so 100M runs stay bounded.
            high_card = {"ClientIP", "URL", "Referer"}
            pool = list(_GEN_GROUP_KEYS)
            rng.shuffle(pool)
            has_hc = False
            for expr, kind in pool:
                if expr in high_card and has_hc:
                    continue
                if expr in high_card:
                    has_hc = True
                group_specs.append((expr, kind))
                if len(group_specs) == n_groups:
                    break

        select_parts: list[str] = []
        group_exprs: list[str] = []
        group_aliases: list[str] = []
        for gi, (gexpr, _gkind) in enumerate(group_specs):
            galias = f"g{gi}"
            select_parts.append(f"{gexpr} AS {galias}")
            group_exprs.append(gexpr)
            group_aliases.append(galias)

        used_aggs: set[str] = set()
        agg_aliases: list[str] = []
        for ai in range(n_aggs):
            aexpr = _gen_random_agg_expr(rng, used_aggs)
            aalias = f"a{ai}"
            select_parts.append(f"{aexpr} AS {aalias}")
            agg_aliases.append(aalias)

        where_clause = _gen_random_where(rng)

        having_clause = ""
        if n_groups > 0 and rng.random() < 0.35:
            if rng.random() < 0.7:
                k = rng.choice([1, 2, 5, max(2, h_base // 50)])
                having_clause = f"COUNT(*) > {k}"
            else:
                having_clause = "MAX(ResolutionWidth) > 500"

        order_clause = ""
        limit_val: int | None = None
        offset_val = 0
        if n_groups > 0:
            if rng.random() < 0.85:
                n_ord = rng.randint(1, min(3, len(agg_aliases) + len(group_aliases)))
                ord_pool = list(agg_aliases[:1]) + list(group_aliases) + list(agg_aliases[1:])
                # Deduplicate preserving priority (first agg + group keys).
                ord_unique = list(dict.fromkeys(ord_pool))
                chosen_ord = ord_unique[:n_ord]
                ord_terms = []
                for idx_o, col_alias in enumerate(chosen_ord):
                    direction = "DESC" if (idx_o == 0 and col_alias.startswith("a")) else rng.choice(["ASC", "DESC"])
                    ord_terms.append(f"{col_alias} {direction}")
                order_clause = ", ".join(ord_terms)
            limit_val = rng.choice([10, 15, 20, 25])
            if rng.random() < 0.30:
                offset_val = rng.choice([2, 5])

        parts = [f"SELECT {', '.join(select_parts)} FROM hits"]
        if where_clause:
            parts.append(f"WHERE {where_clause}")
        if group_exprs:
            parts.append(f"GROUP BY {', '.join(group_exprs)}")
        if having_clause:
            parts.append(f"HAVING {having_clause}")
        if order_clause:
            parts.append(f"ORDER BY {order_clause}")
        if limit_val is not None:
            parts.append(f"LIMIT {limit_val}")
        if offset_val:
            parts.append(f"OFFSET {offset_val}")
        sql = " ".join(parts) + ";"

        if sql in seen_sql:
            continue
        seen_sql.add(sql)
        idx = len(results) + 1
        shape = "ungrouped" if n_groups == 0 else f"grp{n_groups}"
        results.append(
            PerturbationQuery(
                layer="random_generated",
                family=f"rand_gen_{shape}",
                variant_name=f"rg{idx:03d}_{shape}_agg{n_aggs}",
                sql=sql,
                base_qid=None,
                mutations=(f"groups={n_groups}", f"aggs={n_aggs}", f"where={'yes' if where_clause else 'no'}"),
            )
        )

    return results


# ---------------------------------------------------------------------------
# Telemetry, Oracle Verification, and Benchmark Execution Engine
# ---------------------------------------------------------------------------


def _read_hook_status(con: Any) -> dict[str, Any]:
    """Read ``tqex_hook_status()`` (73 columns) safely outside query timing."""
    try:
        cur = con.execute("SELECT * FROM tqex_hook_status()")
        row = cur.fetchone()
        cols = [str(d[0]) for d in (cur.description or ())]
        if row is None:
            return {}
        return dict(zip(cols, row))
    except Exception:
        return {}


def _hot_ms(runs_ms: Sequence[float]) -> float | None:
    if not runs_ms:
        return None
    if len(runs_ms) >= 2:
        return float(min(runs_ms[1:]))
    return float(runs_ms[0])


def _run_tenzza_query_in_subprocess(
    *,
    tenzza_path: pathlib.Path,
    sql: str,
    runs: int,
    mode: str,
    device: str,
    cpu_threads: int,
) -> tuple[list[float], list[list[Any]], str | None, dict[str, Any], dict[str, Any]]:
    """Run one query for ``runs`` tries inside an isolated fresh Python subprocess."""
    import subprocess

    worker = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
import tqex
from benchmarks.clickbench.server import serialize_json_cell

tenzza_db, sql, runs_s, mode, device, threads_s = sys.argv[2:8]
runs = int(runs_s)
threads = int(threads_s)
os.environ["TQEX_CLICKBENCH_TRACE_STATUS"] = "1"

def read_status(con):
    try:
        cur = con.execute("SELECT * FROM tqex_hook_status()")
        row = cur.fetchone()
        cols = [str(d[0]) for d in (cur.description or ())]
        if row is None:
            return {}
        return {k: serialize_json_cell(v) for k, v in zip(cols, row)}
    except Exception:
        return {}

con = tqex.connect(tenzza_db, mode=mode, device=device, read_only=True, cpu_threads=threads)
runs_ms = []
rows_per_run = []
err = None
before_st = {}
last_st = {}
try:
    con.execute("SELECT 1").fetchall()
    before_st = read_status(con)
    last_st = before_st
    for _ in range(runs):
        t0 = time.perf_counter()
        try:
            rows = con.execute(sql).fetchall()
            runs_ms.append((time.perf_counter() - t0) * 1000.0)
            rows_per_run.append([[serialize_json_cell(c) for c in r] for r in rows])
        except Exception as exc:
            err = f"tenzza_error: {exc}"
            last_st = read_status(con)
            break
        last_st = read_status(con)
finally:
    con.close()

print("TQEX_SUBPROC_JSON:" + json.dumps({
    "runs_ms": runs_ms,
    "rows_per_run": rows_per_run,
    "err": err,
    "before_st": before_st,
    "last_st": last_st,
}))
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            worker,
            str(PROJECT_ROOT),
            os.fspath(tenzza_path),
            sql,
            str(max(1, runs)),
            mode,
            device,
            str(min(8, max(1, cpu_threads))),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    marker = "TQEX_SUBPROC_JSON:"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            data = json.loads(line[len(marker):])
            return (
                [float(x) for x in data["runs_ms"]],
                data["rows_per_run"],
                data["err"],
                data["before_st"],
                data["last_st"],
            )
    err_detail = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
    return [], [], f"tenzza_subproc_crash: {err_detail[-400:]}", {}, {}


def _validated_cpu_threads(cpu_threads: int) -> str:
    if (
        isinstance(cpu_threads, bool)
        or not isinstance(cpu_threads, int)
        or not 1 <= cpu_threads <= 8
    ):
        raise ValueError(f"cpu_threads must be between 1 and 8; got {cpu_threads!r}")
    return str(cpu_threads)


def run_perturbation_suite(
    *,
    queries: Sequence[PerturbationQuery],
    tenzza_db: str | os.PathLike[str],
    ref_db: str | os.PathLike[str],
    runs: int = 3,
    mode: str = "auto",
    device: str | None = None,
    duckdb_threads: int = 8,
    cliff_ratio: float = 2.0,
    cliff_min_ms: float = 20.0,
    max_run2_run3_ratio: float = 3.0,
    fresh_process: bool = False,
    verbose: bool = False,
) -> list[QueryBenchmarkResult]:
    """Execute queries on TenzzaDB and stock DuckDB 1.3.0 with 3-stage Oracle verification."""
    import tqex

    os.environ["TQEX_CLICKBENCH_TRACE_STATUS"] = "1"
    chosen_device = device if device else (detect_gpu_device() or "cpu")
    expect_gpu = chosen_device != "cpu" and mode != "duckdb"
    tenzza_path = pathlib.Path(os.fspath(tenzza_db)).resolve()
    ref_path = pathlib.Path(os.fspath(ref_db)).resolve()
    same_db_file = tenzza_path == ref_path

    # Phase 1: Run stock DuckDB 1.3.0 baseline first, then close ref_con cleanly so
    # opening tenzza_db never hits DuckDB's same-file differing-config error and
    # neither engine shares buffer-pool state during timing.
    duck_records: list[tuple[list[float], list[tuple[Any, ...]] | None, str | None]] = []
    ref_con = duckdb.connect(
        os.fspath(ref_path),
        read_only=True,
        config={"threads": _validated_cpu_threads(duckdb_threads)},
    )
    try:
        ref_con.execute("SELECT 1").fetchall()
        for qi, q in enumerate(queries, start=1):
            duck_runs_ms: list[float] = []
            ref_rows: list[tuple[Any, ...]] | None = None
            duck_err: str | None = None
            for _ in range(max(1, runs)):
                t0 = time.perf_counter()
                try:
                    rows = ref_con.execute(q.sql).fetchall()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    duck_runs_ms.append(dt_ms)
                    ref_rows = rows
                except Exception as exc:
                    duck_err = f"duckdb_error: {exc}"
                    break
            duck_records.append((duck_runs_ms, ref_rows, duck_err))
            if verbose:
                hot_dk = _hot_ms(duck_runs_ms)
                dk_s = f"{hot_dk:.1f}ms" if hot_dk is not None else "ERR"
                print(f"  [duckdb {qi:2d}/{len(queries)}] {q.variant_name:38s} hot={dk_s}", flush=True)
    finally:
        ref_con.close()

    # Phase 2: Run TenzzaDB queries & capture per-query tqex_hook_status() outside timing.
    tz_records: list[
        tuple[
            list[float],
            list[list[Any]],
            str | None,
            dict[str, Any],
            dict[str, Any],
        ]
    ] = []
    if fresh_process:
        for qi, (q, (_dk_runs, ref_rows, duck_err)) in enumerate(
            zip(queries, duck_records), start=1
        ):
            if duck_err is not None or ref_rows is None:
                tz_records.append(([], [], duck_err, {}, {}))
                continue
            tz_runs_ms, tz_rows_per_run, tz_err, before_st, last_st = (
                _run_tenzza_query_in_subprocess(
                    tenzza_path=tenzza_path,
                    sql=q.sql,
                    runs=runs,
                    mode=mode,
                    device=chosen_device,
                    cpu_threads=duckdb_threads,
                )
            )
            tz_records.append((tz_runs_ms, tz_rows_per_run, tz_err, before_st, last_st))
            if verbose:
                hot_tz = _hot_ms(tz_runs_ms)
                tz_s = f"{hot_tz:.1f}ms" if hot_tz is not None else "ERR"
                print(
                    f"  [tenzza-fresh {qi:2d}/{len(queries)}] {q.variant_name:38s} hot={tz_s} "
                    f"engine={last_st.get('selected_engine', '')}/{last_st.get('kernel_tier', '')}",
                    flush=True,
                )
    else:
        tz_con = tqex.connect(
            os.fspath(tenzza_path),
            mode=mode,
            device=chosen_device,
            read_only=True,
            cpu_threads=min(8, max(1, duckdb_threads)),
        )
        try:
            tz_con.execute("SELECT 1").fetchall()
            for qi, (q, (_dk_runs, ref_rows, duck_err)) in enumerate(
                zip(queries, duck_records), start=1
            ):
                if duck_err is not None or ref_rows is None:
                    tz_records.append(([], [], duck_err, {}, {}))
                    continue
                tz_runs_ms = []
                tz_rows_per_run = []
                tz_err = None
                before_st = _read_hook_status(tz_con)
                last_st = before_st
                for _ in range(max(1, runs)):
                    t0 = time.perf_counter()
                    try:
                        cand_rows = tz_con.execute(q.sql).fetchall()
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        tz_runs_ms.append(dt_ms)
                        tz_rows_per_run.append(cand_rows)
                    except Exception as exc:
                        tz_err = f"tenzza_error: {exc}"
                        last_st = _read_hook_status(tz_con)
                        break
                    last_st = _read_hook_status(tz_con)
                tz_records.append((tz_runs_ms, tz_rows_per_run, tz_err, before_st, last_st))
                if verbose:
                    hot_tz = _hot_ms(tz_runs_ms)
                    tz_s = f"{hot_tz:.1f}ms" if hot_tz is not None else "ERR"
                    print(
                        f"  [tenzza {qi:2d}/{len(queries)}] {q.variant_name:38s} hot={tz_s} "
                        f"engine={last_st.get('selected_engine', '')}/{last_st.get('kernel_tier', '')}",
                        flush=True,
                    )
        finally:
            tz_con.close()

    # Phase 3: 3-stage DuckDB 1.3.0 Oracle verification (safe even when tenzza_db == ref_db
    # since tz_con is closed before compare_query_results opens ref_db for Stage 3 tie checks).
    results: list[QueryBenchmarkResult] = []
    for q, (duck_runs_ms, ref_rows, duck_err), (
        tz_runs_ms,
        tz_rows_per_run,
        tz_err,
        before_st,
        last_st,
    ) in zip(queries, duck_records, tz_records):
        if duck_err is not None or ref_rows is None:
            res = QueryBenchmarkResult(
                layer=q.layer,
                family=q.family,
                variant_name=q.variant_name,
                sql=q.sql,
                base_qid=q.base_qid,
                mutations=list(q.mutations),
                oracle_ok=False,
                oracle_reason=duck_err or "duckdb_missing_rows",
                row_count=0,
                tenzza_runs_ms=[],
                tenzza_hot_ms=None,
                duckdb_runs_ms=[round(x, 3) for x in duck_runs_ms],
                duckdb_hot_ms=round(_hot_ms(duck_runs_ms), 3) if duck_runs_ms else None,
                run2_over_run3=None,
                tenzza_over_duckdb=None,
                selected_engine="",
                kernel_tier="",
                operator_family="",
                physical_variant="",
                support_code="",
                support_message="",
                cpu_fallback_delta=0,
                physical_handoff_delta=0,
                native_exec_delta=0,
                derived_cache_flag=False,
                perf_cliff_flag=False,
                gpu_fallback_flag=False,
                error=duck_err,
            )
            results.append(res)
            if verbose:
                _print_result_line(res)
            continue

        oracle_ok = tz_err is None and len(tz_rows_per_run) == max(1, runs)
        oracle_reason = tz_err or "ok"
        if oracle_ok:
            for run_idx, cand_rows in enumerate(tz_rows_per_run, start=1):
                ok, reason = compare_query_results(cand_rows, ref_rows, q.sql, db_path=ref_path)
                if not ok:
                    oracle_ok = False
                    oracle_reason = f"run{run_idx}: {reason}"
                    break
                oracle_reason = reason

        tz_hot = _hot_ms(tz_runs_ms)
        dk_hot = _hot_ms(duck_runs_ms)
        r2_r3: float | None = None
        if len(tz_runs_ms) >= 3 and tz_runs_ms[2] > 0.0:
            r2_r3 = tz_runs_ms[1] / tz_runs_ms[2]
        tz_dk: float | None = None
        if tz_hot is not None and dk_hot is not None and dk_hot > 0.0:
            tz_dk = tz_hot / dk_hot

        fb_delta = int(last_st.get("cpu_fallback_executions", 0) or 0) - int(
            before_st.get("cpu_fallback_executions", 0) or 0
        )
        ho_delta = int(last_st.get("physical_handoffs", 0) or 0) - int(
            before_st.get("physical_handoffs", 0) or 0
        )
        ne_delta = int(last_st.get("native_query_executions", 0) or 0) - int(
            before_st.get("native_query_executions", 0) or 0
        )

        selected_engine = str(last_st.get("selected_engine") or "")
        kernel_tier = str(last_st.get("kernel_tier") or "")
        operator_family = str(last_st.get("operator_family") or "")
        physical_variant = str(last_st.get("physical_variant") or "")
        support_code = str(last_st.get("support_code") or "")
        support_message = str(last_st.get("support_message") or "")

        derived_cache_flag = bool(
            r2_r3 is not None
            and len(tz_runs_ms) >= 3
            and tz_runs_ms[1] >= 5.0
            and r2_r3 >= max_run2_run3_ratio
        )
        perf_cliff_flag = bool(
            tz_dk is not None
            and tz_hot is not None
            and tz_hot >= cliff_min_ms
            and tz_dk >= cliff_ratio
        )
        gpu_fallback_flag = bool(
            expect_gpu
            and (
                fb_delta > 0
                or selected_engine.lower() in ("duckdb", "cpu_fallback", "")
                or kernel_tier.lower() == "duckdb_fallback"
                or support_code.upper() not in ("SUPPORTED", "")
            )
        )

        res = QueryBenchmarkResult(
            layer=q.layer,
            family=q.family,
            variant_name=q.variant_name,
            sql=q.sql,
            base_qid=q.base_qid,
            mutations=list(q.mutations),
            oracle_ok=oracle_ok,
            oracle_reason=oracle_reason,
            row_count=len(ref_rows),
            tenzza_runs_ms=[round(x, 3) for x in tz_runs_ms],
            tenzza_hot_ms=round(tz_hot, 3) if tz_hot is not None else None,
            duckdb_runs_ms=[round(x, 3) for x in duck_runs_ms],
            duckdb_hot_ms=round(dk_hot, 3) if dk_hot is not None else None,
            run2_over_run3=round(r2_r3, 3) if r2_r3 is not None else None,
            tenzza_over_duckdb=round(tz_dk, 3) if tz_dk is not None else None,
            selected_engine=selected_engine,
            kernel_tier=kernel_tier,
            operator_family=operator_family,
            physical_variant=physical_variant,
            support_code=support_code,
            support_message=support_message,
            cpu_fallback_delta=fb_delta,
            physical_handoff_delta=ho_delta,
            native_exec_delta=ne_delta,
            derived_cache_flag=derived_cache_flag,
            perf_cliff_flag=perf_cliff_flag,
            gpu_fallback_flag=gpu_fallback_flag,
            error=tz_err,
        )
        results.append(res)
        if verbose:
            _print_result_line(res)

    _ = same_db_file
    return results


def _print_result_line(r: QueryBenchmarkResult) -> None:
    runs_str = "/".join(f"{x:6.1f}" for x in r.tenzza_runs_ms) if r.tenzza_runs_ms else "ERR"
    tz_s = f"{r.tenzza_hot_ms:7.2f}" if r.tenzza_hot_ms is not None else "    ERR"
    dk_s = f"{r.duckdb_hot_ms:7.2f}" if r.duckdb_hot_ms is not None else "    ERR"
    ratio_s = f"{r.tenzza_over_duckdb:6.2f}x" if r.tenzza_over_duckdb is not None else "   N/A "
    r23_s = f"{r.run2_over_run3:5.2f}x" if r.run2_over_run3 is not None else "  N/A "
    flags = []
    if not r.oracle_ok:
        flags.append("ORACLE_FAIL")
    if r.gpu_fallback_flag:
        flags.append("FALLBACK")
    if r.perf_cliff_flag:
        flags.append("CLIFF")
    if r.derived_cache_flag:
        flags.append("R2/R3_ANOM")
    flag_s = ",".join(flags) if flags else "OK"
    print(
        f"[{r.layer:19s}] {r.variant_name:38s} | {'PASS' if r.oracle_ok else 'FAIL':4s} | "
        f"r1/2/3={runs_str:20s} ms | hot={tz_s} vs dk={dk_s} ({ratio_s}) | "
        f"r2/r3={r23_s} | {r.selected_engine or '-':6s}/{r.kernel_tier or '-':8s}/"
        f"{r.operator_family or '-':18s}/{r.support_code or '-':12s} | {flag_s}",
        flush=True,
    )


def summarize_results(results: Sequence[QueryBenchmarkResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.oracle_ok)
    fallbacks = sum(1 for r in results if r.gpu_fallback_flag)
    cliffs = sum(1 for r in results if r.perf_cliff_flag)
    r23_anoms = sum(1 for r in results if r.derived_cache_flag)

    ratios = [
        r.tenzza_over_duckdb
        for r in results
        if r.oracle_ok and r.tenzza_over_duckdb is not None and r.tenzza_over_duckdb > 0
    ]
    geomean_tz_over_dk = (
        math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else None
    )

    by_layer: dict[str, dict[str, Any]] = {}
    for layer_name in ("pr4148", "fixed_perturbation", "random_perturbation", "random_generated"):
        sub = [r for r in results if r.layer == layer_name]
        if not sub:
            continue
        sub_ratios = [
            r.tenzza_over_duckdb
            for r in sub
            if r.oracle_ok and r.tenzza_over_duckdb is not None and r.tenzza_over_duckdb > 0
        ]
        by_layer[layer_name] = {
            "total": len(sub),
            "oracle_passed": sum(1 for r in sub if r.oracle_ok),
            "gpu_fallbacks": sum(1 for r in sub if r.gpu_fallback_flag),
            "perf_cliffs": sum(1 for r in sub if r.perf_cliff_flag),
            "run2_run3_anomalies": sum(1 for r in sub if r.derived_cache_flag),
            "geomean_tenzza_over_duckdb": (
                round(math.exp(sum(math.log(x) for x in sub_ratios) / len(sub_ratios)), 4)
                if sub_ratios
                else None
            ),
        }

    return {
        "total": total,
        "oracle_passed": passed,
        "oracle_failed": total - passed,
        "gpu_fallbacks": fallbacks,
        "perf_cliffs": cliffs,
        "run2_run3_anomalies": r23_anoms,
        "geomean_tenzza_over_duckdb": (
            round(geomean_tz_over_dk, 4) if geomean_tz_over_dk is not None else None
        ),
        "by_layer": by_layer,
    }


def _assert_strict_gpu(results: Sequence[QueryBenchmarkResult]) -> None:
    failures: list[str] = []
    for r in results:
        if not r.oracle_ok:
            failures.append(f"{r.variant_name}: oracle failed ({r.oracle_reason})")
        if r.gpu_fallback_flag:
            failures.append(
                f"{r.variant_name}: GPU fallback (engine={r.selected_engine!r}, "
                f"support={r.support_code!r}, fb_delta={r.cpu_fallback_delta})"
            )
        if r.perf_cliff_flag:
            failures.append(
                f"{r.variant_name}: perf cliff vs DuckDB "
                f"({r.tenzza_hot_ms}ms vs {r.duckdb_hot_ms}ms, {r.tenzza_over_duckdb}x)"
            )
        if r.derived_cache_flag:
            failures.append(
                f"{r.variant_name}: anomalous run2/run3 ratio ({r.run2_over_run3}x, runs={r.tenzza_runs_ms})"
            )
    assert not failures, "Strict GPU generalization check failed:\n  " + "\n  ".join(failures)


# ---------------------------------------------------------------------------
# Synthetic ClickBench-Schema Fallback Generator (for CI / no-1M environments)
# ---------------------------------------------------------------------------


def build_synthetic_clickbench_hits_db(
    ref_db: pathlib.Path,
    shell_db: pathlib.Path | None = None,
    tzdb_path: pathlib.Path | None = None,
    n_rows: int = 24_000,
) -> None:
    """Create a realistic ClickBench-schema ``hits`` table (and optional companion ``.tzdb``).

    Populates all columns referenced across all 43 ClickBench queries and all 4 perturbation
    layers so every query returns meaningful non-empty results on synthetic CI runs.
    """
    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE hits (
                WatchID BIGINT NOT NULL,
                JavaEnable SMALLINT NOT NULL,
                Title VARCHAR,
                GoodEvent SMALLINT NOT NULL,
                EventTime TIMESTAMP NOT NULL,
                EventDate DATE NOT NULL,
                CounterID INTEGER NOT NULL,
                ClientIP INTEGER NOT NULL,
                RegionID INTEGER NOT NULL,
                UserID BIGINT NOT NULL,
                CounterClass SMALLINT NOT NULL,
                OS SMALLINT NOT NULL,
                UserAgent SMALLINT NOT NULL,
                URL VARCHAR,
                Referer VARCHAR,
                IsRefresh SMALLINT NOT NULL,
                RefererCategoryID SMALLINT NOT NULL,
                RefererRegionID INTEGER NOT NULL,
                URLCategoryID SMALLINT NOT NULL,
                URLRegionID INTEGER NOT NULL,
                ResolutionWidth SMALLINT NOT NULL,
                ResolutionHeight SMALLINT NOT NULL,
                ResolutionDepth SMALLINT NOT NULL,
                FlashMajor SMALLINT NOT NULL,
                FlashMinor SMALLINT NOT NULL,
                FlashMinor2 VARCHAR,
                NetMajor SMALLINT NOT NULL,
                NetMinor SMALLINT NOT NULL,
                UserAgentMajor SMALLINT NOT NULL,
                UserAgentMinor VARCHAR NOT NULL,
                CookieEnable SMALLINT NOT NULL,
                JavascriptEnable SMALLINT NOT NULL,
                IsMobile SMALLINT NOT NULL,
                MobilePhone SMALLINT NOT NULL,
                MobilePhoneModel VARCHAR,
                Params VARCHAR,
                IPNetworkID INTEGER NOT NULL,
                TraficSourceID SMALLINT NOT NULL,
                SearchEngineID SMALLINT NOT NULL,
                SearchPhrase VARCHAR,
                AdvEngineID SMALLINT NOT NULL,
                IsArtifical SMALLINT NOT NULL,
                WindowClientWidth SMALLINT NOT NULL,
                WindowClientHeight SMALLINT NOT NULL,
                ClientTimeZone SMALLINT NOT NULL,
                ClientEventTime TIMESTAMP NOT NULL,
                SilverlightVersion1 SMALLINT NOT NULL,
                SilverlightVersion2 SMALLINT NOT NULL,
                SilverlightVersion3 INTEGER NOT NULL,
                SilverlightVersion4 SMALLINT NOT NULL,
                PageCharset VARCHAR,
                CodeVersion INTEGER NOT NULL,
                IsLink SMALLINT NOT NULL,
                IsDownload SMALLINT NOT NULL,
                IsNotBounce SMALLINT NOT NULL,
                FUniqID BIGINT NOT NULL,
                OriginalURL VARCHAR,
                HID INTEGER NOT NULL,
                IsOldCounter SMALLINT NOT NULL,
                IsEvent SMALLINT NOT NULL,
                IsParameter SMALLINT NOT NULL,
                DontCountHits SMALLINT NOT NULL,
                WithHash SMALLINT NOT NULL,
                HitColor VARCHAR NOT NULL,
                LocalEventTime TIMESTAMP NOT NULL,
                Age SMALLINT NOT NULL,
                Sex SMALLINT NOT NULL,
                Income SMALLINT NOT NULL,
                Interests SMALLINT NOT NULL,
                Robotness SMALLINT NOT NULL,
                RemoteIP INTEGER NOT NULL,
                WindowName INTEGER NOT NULL,
                OpenerName INTEGER NOT NULL,
                HistoryLength SMALLINT NOT NULL,
                BrowserLanguage VARCHAR,
                BrowserCountry VARCHAR,
                SocialNetwork VARCHAR,
                SocialAction VARCHAR,
                HTTPError SMALLINT NOT NULL,
                SendTiming INTEGER NOT NULL,
                DNSTiming INTEGER NOT NULL,
                ConnectTiming INTEGER NOT NULL,
                ResponseStartTiming INTEGER NOT NULL,
                ResponseEndTiming INTEGER NOT NULL,
                FetchTiming INTEGER NOT NULL,
                SocialSourceNetworkID SMALLINT NOT NULL,
                SocialSourcePage VARCHAR,
                ParamPrice BIGINT NOT NULL,
                ParamOrderID VARCHAR,
                ParamCurrency VARCHAR,
                ParamCurrencyID SMALLINT NOT NULL,
                OpenstatServiceName VARCHAR,
                OpenstatCampaignID VARCHAR,
                OpenstatAdID VARCHAR,
                OpenstatSourceID VARCHAR,
                UTMSource VARCHAR,
                UTMMedium VARCHAR,
                UTMCampaign VARCHAR,
                UTMContent VARCHAR,
                UTMTerm VARCHAR,
                FromTag VARCHAR,
                HasGCLID SMALLINT NOT NULL,
                RefererHash BIGINT NOT NULL,
                URLHash BIGINT NOT NULL,
                CLID INTEGER NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO hits
            SELECT
                CASE WHEN i % 40 = 0 THEN CAST((i // 40) % 200 AS BIGINT) ELSE CAST(100000 + i AS BIGINT) END AS WatchID,
                CAST(i % 2 AS SMALLINT) AS JavaEnable,
                CASE
                    WHEN i % 7 = 0 THEN 'Google Daily News ' || CAST(i % 40 AS VARCHAR)
                    WHEN i % 5 = 0 THEN 'Breaking NEWS Update ' || CAST(i % 35 AS VARCHAR)
                    WHEN i % 11 = 0 THEN ''
                    ELSE 'Portal Page ' || CAST(i % 80 AS VARCHAR)
                END AS Title,
                CAST(1 AS SMALLINT) AS GoodEvent,
                TIMESTAMP '2013-07-01 00:00:00' + INTERVAL ((i * 113) % 2592000) SECOND AS EventTime,
                CAST(DATE '2013-07-01' + CAST((i % 30) AS INTEGER) AS DATE) AS EventDate,
                CAST(CASE WHEN i % 3 = 0 THEN 62 ELSE 10 + (i % 45) END AS INTEGER) AS CounterID,
                CAST((i * 131) % 4000 AS INTEGER) AS ClientIP,
                CAST(1 + (i % 120) AS INTEGER) AS RegionID,
                CASE WHEN i = 42 THEN 435090932899640449::BIGINT ELSE CAST(1000000 + (i % 2500) AS BIGINT) END AS UserID,
                CAST(i % 4 AS SMALLINT) AS CounterClass,
                CAST(i % 24 AS SMALLINT) AS OS,
                CAST(i % 20 AS SMALLINT) AS UserAgent,
                CASE
                    WHEN i % 13 = 0 THEN ''
                    WHEN i % 6 = 0 THEN 'https://www.google.com/search?q=item_' || CAST(i % 120 AS VARCHAR)
                    WHEN i % 6 = 1 THEN 'https://yandex.ru/yandsearch?text=q_' || CAST(i % 120 AS VARCHAR)
                    WHEN i % 6 = 2 THEN 'https://m.example.org/news/article_' || CAST(i % 150 AS VARCHAR)
                    WHEN i % 6 = 3 THEN 'https://sub.mail.ru/inbox/msg_' || CAST(i % 100 AS VARCHAR)
                    ELSE 'http://site' || CAST(i % 30 AS VARCHAR) || '.example.net/p/' || CAST(i % 200 AS VARCHAR)
                END AS URL,
                CASE
                    WHEN i % 9 = 0 THEN ''
                    WHEN i % 5 = 0 THEN 'https://www.ref' || CAST(i % 15 AS VARCHAR) || '.com/path/' || CAST(i % 90 AS VARCHAR)
                    WHEN i % 5 = 1 THEN 'https://m.ref' || CAST(i % 15 AS VARCHAR) || '.org/mobile/' || CAST(i % 90 AS VARCHAR)
                    WHEN i % 5 = 2 THEN 'https://sub.ref' || CAST(i % 15 AS VARCHAR) || '.net/s/' || CAST(i % 90 AS VARCHAR)
                    WHEN i % 5 = 3 THEN 'https://cdn.ref' || CAST(i % 15 AS VARCHAR) || '.io/c/' || CAST(i % 90 AS VARCHAR)
                    ELSE 'http://shop.ref' || CAST(i % 15 AS VARCHAR) || '.ru/item?id=' || CAST(i % 90 AS VARCHAR)
                END AS Referer,
                CAST(CASE WHEN i % 8 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS IsRefresh,
                CAST(i % 10 AS SMALLINT) AS RefererCategoryID,
                CAST(i % 50 AS INTEGER) AS RefererRegionID,
                CAST(i % 10 AS SMALLINT) AS URLCategoryID,
                CAST(i % 50 AS INTEGER) AS URLRegionID,
                CAST(640 + (i % 16) * 100 AS SMALLINT) AS ResolutionWidth,
                CAST(480 + (i % 12) * 80 AS SMALLINT) AS ResolutionHeight,
                CAST(24 AS SMALLINT) AS ResolutionDepth,
                CAST(11 AS SMALLINT) AS FlashMajor,
                CAST(i % 9 AS SMALLINT) AS FlashMinor,
                '' AS FlashMinor2,
                CAST(0 AS SMALLINT) AS NetMajor,
                CAST(0 AS SMALLINT) AS NetMinor,
                CAST(10 AS SMALLINT) AS UserAgentMajor,
                '00' AS UserAgentMinor,
                CAST(1 AS SMALLINT) AS CookieEnable,
                CAST(1 AS SMALLINT) AS JavascriptEnable,
                CAST(CASE WHEN i % 5 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS IsMobile,
                CAST(i % 15 AS SMALLINT) AS MobilePhone,
                CASE WHEN i % 4 = 0 THEN '' ELSE 'Model_' || CAST(i % 35 AS VARCHAR) END AS MobilePhoneModel,
                '' AS Params,
                CAST(i % 100 AS INTEGER) AS IPNetworkID,
                CAST(CASE WHEN i % 4 = 0 THEN -1 WHEN i % 4 = 1 THEN 6 ELSE (i % 5) END AS SMALLINT) AS TraficSourceID,
                CAST(CASE WHEN i % 3 = 0 THEN 0 ELSE (i % 25) END AS SMALLINT) AS SearchEngineID,
                CASE WHEN i % 3 = 0 THEN '' ELSE 'phrase_' || CAST(i % 180 AS VARCHAR) END AS SearchPhrase,
                CAST(CASE WHEN i % 4 = 0 THEN 0 ELSE (1 + (i % 12)) END AS SMALLINT) AS AdvEngineID,
                CAST(0 AS SMALLINT) AS IsArtifical,
                CAST(600 + (i % 14) * 100 AS SMALLINT) AS WindowClientWidth,
                CAST(400 + (i % 10) * 80 AS SMALLINT) AS WindowClientHeight,
                CAST(180 AS SMALLINT) AS ClientTimeZone,
                TIMESTAMP '2013-07-01 00:00:00' + INTERVAL ((i * 113) % 2592000) SECOND AS ClientEventTime,
                CAST(0 AS SMALLINT) AS SilverlightVersion1,
                CAST(0 AS SMALLINT) AS SilverlightVersion2,
                CAST(0 AS INTEGER) AS SilverlightVersion3,
                CAST(0 AS SMALLINT) AS SilverlightVersion4,
                'utf-8' AS PageCharset,
                CAST(100 AS INTEGER) AS CodeVersion,
                CAST(CASE WHEN i % 3 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS IsLink,
                CAST(CASE WHEN i % 9 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS IsDownload,
                CAST(1 AS SMALLINT) AS IsNotBounce,
                CAST(i AS BIGINT) AS FUniqID,
                '' AS OriginalURL,
                CAST(i % 1000 AS INTEGER) AS HID,
                CAST(0 AS SMALLINT) AS IsOldCounter,
                CAST(0 AS SMALLINT) AS IsEvent,
                CAST(0 AS SMALLINT) AS IsParameter,
                CAST(CASE WHEN i % 10 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS DontCountHits,
                CAST(0 AS SMALLINT) AS WithHash,
                '0' AS HitColor,
                TIMESTAMP '2013-07-01 00:00:00' + INTERVAL ((i * 113) % 2592000) SECOND AS LocalEventTime,
                CAST(20 + (i % 40) AS SMALLINT) AS Age,
                CAST(i % 2 AS SMALLINT) AS Sex,
                CAST(i % 5 AS SMALLINT) AS Income,
                CAST(i % 16 AS SMALLINT) AS Interests,
                CAST(0 AS SMALLINT) AS Robotness,
                CAST(i % 500 AS INTEGER) AS RemoteIP,
                CAST(0 AS INTEGER) AS WindowName,
                CAST(0 AS INTEGER) AS OpenerName,
                CAST(i % 20 AS SMALLINT) AS HistoryLength,
                CASE WHEN i % 3 = 0 THEN 'en' WHEN i % 3 = 1 THEN 'ru' ELSE 'de' END AS BrowserLanguage,
                CASE WHEN i % 3 = 0 THEN 'US' WHEN i % 3 = 1 THEN 'RU' ELSE 'DE' END AS BrowserCountry,
                '' AS SocialNetwork,
                '' AS SocialAction,
                CAST(200 AS SMALLINT) AS HTTPError,
                CAST(10 AS INTEGER) AS SendTiming,
                CAST(5 AS INTEGER) AS DNSTiming,
                CAST(15 AS INTEGER) AS ConnectTiming,
                CAST(20 AS INTEGER) AS ResponseStartTiming,
                CAST(30 AS INTEGER) AS ResponseEndTiming,
                CAST(40 AS INTEGER) AS FetchTiming,
                CAST(0 AS SMALLINT) AS SocialSourceNetworkID,
                '' AS SocialSourcePage,
                CAST(0 AS BIGINT) AS ParamPrice,
                '' AS ParamOrderID,
                '' AS ParamCurrency,
                CAST(0 AS SMALLINT) AS ParamCurrencyID,
                '' AS OpenstatServiceName,
                '' AS OpenstatCampaignID,
                '' AS OpenstatAdID,
                '' AS OpenstatSourceID,
                '' AS UTMSource,
                '' AS UTMMedium,
                '' AS UTMCampaign,
                '' AS UTMContent,
                '' AS UTMTerm,
                '' AS FromTag,
                CAST(0 AS SMALLINT) AS HasGCLID,
                CASE WHEN i % 20 = 0 THEN 3594120000172545465::BIGINT ELSE CAST(i % 500 AS BIGINT) END AS RefererHash,
                CASE WHEN i % 20 = 0 THEN 2868770270353813622::BIGINT ELSE CAST(i % 500 AS BIGINT) END AS URLHash,
                CAST(i % 100 AS INTEGER) AS CLID
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE hits").fetchall()
    finally:
        con.close()

    if shell_db is not None and tzdb_path is not None:
        import tqex

        col_defs = ", ".join(
            f'"{c[0]}" {c[1]}' + (" NOT NULL" if str(c[2]).upper() == "NO" else "") for c in cols
        )
        sh = duckdb.connect(str(shell_db), config={"threads": "2"})
        try:
            sh.execute(f"CREATE TABLE hits ({col_defs})")
            sh.execute("CHECKPOINT")
        finally:
            sh.close()

        os.environ.pop("TQEX_TZDB_EMIT_AGG_STATS", None)
        dev = detect_gpu_device() or "cpu"
        wcon = tqex.connect(str(ref_db), mode="auto", device=dev)
        try:
            tz_sql = str(tzdb_path).replace("'", "''")
            wcon.execute(
                f"COPY (SELECT * FROM hits) TO '{tz_sql}' "
                "(FORMAT TENZZA, CODEC 'auto', AGG_STATS false, TABLE_NAME 'hits')"
            )
        finally:
            wcon.close()


# ---------------------------------------------------------------------------
# Pytest Test Suite
# ---------------------------------------------------------------------------


def test_perturbation_suite_definition_and_pr4148_exact_coverage() -> None:
    """Verify all 10 PR #4148 queries, 29 fixed perturbations, and deterministic random layers."""
    official = load_official_clickbench_queries()
    pr4148 = get_pr4148_queries(row_count=99_997_497)
    assert len(pr4148) == 10

    # Exact textual match of the 4 original ClickBench queries (1-based lines 28, 29, 33, 34).
    by_name = {q.variant_name: q.sql for q in pr4148}
    assert by_name["Q28_orig"] == official[27]
    assert by_name["Q29_orig"] == official[28]
    assert by_name["Q33_orig"] == official[32]
    assert by_name["Q34_orig"] == official[33]
    assert "STRLEN(URL) + 1" in by_name["Q28_plus1"]
    assert "MAX(STRLEN(URL))" in by_name["Q28_max"]
    assert r"(?:m\.)?" in by_name["Q29_mobile"]
    assert "MAX(ResolutionWidth)" in by_name["Q33_max_rw"]
    assert "ORDER BY c DESC, WatchID, ClientIP LIMIT 10" in by_name["Q33_order_tiebreak"]
    assert "MIN(EventTime)" in by_name["Q34_min_et"]

    # Layer 2 covers >= 20 perturbations and all unique names/SQLs.
    fixed_extra = get_fixed_perturbation_queries(row_count=99_997_497)
    assert len(fixed_extra) >= 20
    all_fixed = get_all_fixed_queries(row_count=99_997_497)
    assert len(all_fixed) == len(pr4148) + len(fixed_extra)
    assert len({q.variant_name for q in all_fixed}) == len(all_fixed)
    assert len({q.sql for q in all_fixed}) == len(all_fixed)

    # HAVING threshold auto-scaling for 100M vs 1M vs synthetic.
    assert compute_having_threshold(99_997_497) == 100_000
    assert compute_having_threshold(1_000_000) == 1_000
    assert compute_having_threshold(24_000) == 24

    # Layer 3 & Layer 4 determinism & diversity across seeds.
    rp_a = generate_random_perturbations(seed=42, count=15, row_count=1_000_000)
    rp_b = generate_random_perturbations(seed=42, count=15, row_count=1_000_000)
    rp_c = generate_random_perturbations(seed=99, count=15, row_count=1_000_000)
    assert [q.sql for q in rp_a] == [q.sql for q in rp_b]
    assert [q.sql for q in rp_a] != [q.sql for q in rp_c]
    assert len(rp_a) == 15

    rg_a = generate_random_analytical_queries(seed=42, count=15, row_count=1_000_000)
    rg_b = generate_random_analytical_queries(seed=42, count=15, row_count=1_000_000)
    rg_c = generate_random_analytical_queries(seed=99, count=15, row_count=1_000_000)
    assert [q.sql for q in rg_a] == [q.sql for q in rg_b]
    assert [q.sql for q in rg_a] != [q.sql for q in rg_c]
    assert len(rg_a) == 15


def test_random_generators_multi_seed_sql_validity(tmp_path: pathlib.Path) -> None:
    """Verify Layer 3 & Layer 4 generate 100% valid executable SQL across multiple seeds."""
    ref_db = tmp_path / "hits_schema_check.duckdb"
    build_synthetic_clickbench_hits_db(ref_db, n_rows=2_000)
    con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        for seed in (7, 42, 2026):
            for q in generate_random_perturbations(seed=seed, count=20, row_count=2_000):
                rows = con.execute(q.sql).fetchall()
                assert isinstance(rows, list), f"Failed {q.variant_name}: {q.sql}"
            for q in generate_random_analytical_queries(seed=seed, count=20, row_count=2_000):
                rows = con.execute(q.sql).fetchall()
                assert isinstance(rows, list), f"Failed {q.variant_name}: {q.sql}"
    finally:
        con.close()


def test_all_four_layers_synthetic_fallback_tzdb_oracle(tmp_path: pathlib.Path) -> None:
    """Always-run CI fallback: verify all 4 layers (59 queries) on synthetic companion .tzdb."""
    ref_db = tmp_path / "hits_ref.duckdb"
    shell_db = tmp_path / "hits.db"
    tzdb_path = tmp_path / "hits.tzdb"
    n_rows = 24_000
    build_synthetic_clickbench_hits_db(ref_db, shell_db=shell_db, tzdb_path=tzdb_path, n_rows=n_rows)

    queries = (
        get_all_fixed_queries(row_count=n_rows)
        + generate_random_perturbations(seed=42, count=10, row_count=n_rows)
        + generate_random_analytical_queries(seed=42, count=10, row_count=n_rows)
    )
    assert len(queries) == 59

    results = run_perturbation_suite(
        queries=queries,
        tenzza_db=shell_db,
        ref_db=ref_db,
        runs=2,
        mode="auto",
        device=detect_gpu_device() or "cpu",
        duckdb_threads=4,
    )
    failures = [f"{r.variant_name}: {r.oracle_reason} | SQL={r.sql}" for r in results if not r.oracle_ok]
    assert not failures, "Synthetic .tzdb oracle mismatches:\n  " + "\n  ".join(failures)


def test_all_four_layers_clickbench_1m_oracle() -> None:
    """Fast 1M ClickBench verification of all 4 layers (59 queries) against DuckDB 1.3.0."""
    if not CLICKBENCH_1M_DB.is_file():
        pytest.skip(f"1M ClickBench dataset not found: {CLICKBENCH_1M_DB}")

    row_count = 1_000_000
    queries = (
        get_all_fixed_queries(row_count=row_count)
        + generate_random_perturbations(seed=42, count=10, row_count=row_count)
        + generate_random_analytical_queries(seed=42, count=10, row_count=row_count)
    )
    assert len(queries) == 59

    strict_gpu = os.environ.get("TQEX_PERTURBATIONS_STRICT_GPU", "0").strip() == "1"
    device = detect_gpu_device() or "cpu"
    results = run_perturbation_suite(
        queries=queries,
        tenzza_db=CLICKBENCH_1M_DB,
        ref_db=CLICKBENCH_1M_DB,
        runs=3,
        mode="tqex-gpu" if strict_gpu else "auto",
        device=device,
        duckdb_threads=4,
    )
    failures = [f"{r.variant_name}: {r.oracle_reason} | SQL={r.sql}" for r in results if not r.oracle_ok]
    assert not failures, "ClickBench 1M oracle mismatches:\n  " + "\n  ".join(failures)
    if strict_gpu:
        _assert_strict_gpu(results)


# ---------------------------------------------------------------------------
# Standalone CLI Benchmark Entry Point
# ---------------------------------------------------------------------------


def _detect_table_row_count(ref_db: pathlib.Path) -> int:
    con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        return int(con.execute("SELECT COUNT(*) FROM hits").fetchone()[0])
    finally:
        con.close()


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ClickBench Anti-Overfitting Perturbation & Randomized Generalization Benchmark"
    )
    parser.add_argument(
        "--tenzza-db",
        type=pathlib.Path,
        default=DEFAULT_100M_TZDB_SHELL if DEFAULT_100M_TZDB_SHELL.is_file() else CLICKBENCH_1M_DB,
        help="Path to TenzzaDB database or companion .tzdb schema shell (e.g. hits.db).",
    )
    parser.add_argument(
        "--ref-db",
        type=pathlib.Path,
        default=None,
        help="Path to stock DuckDB 1.3.0 reference database (defaults to --tenzza-db or 100M ref).",
    )
    parser.add_argument("--runs", type=int, default=3, help="Number of consecutive runs per query (default: 3).")
    parser.add_argument("--mode", default="auto", choices=("auto", "tqex-gpu", "duckdb"), help="TQEX execution mode.")
    parser.add_argument("--device", default=None, help="Device override (e.g. cuda:0, cpu). Defaults to auto GPU.")
    parser.add_argument(
        "--duckdb-threads",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="CPU thread count for stock DuckDB 1.3.0 baseline.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for Layers 3 & 4 (default: 42).")
    parser.add_argument(
        "--num-random-perturbations",
        type=int,
        default=20,
        help="Number of Layer 3 randomly perturbed ClickBench queries (default: 20).",
    )
    parser.add_argument(
        "--num-random-generated",
        type=int,
        default=20,
        help="Number of Layer 4 grammar-generated random analytical queries (default: 20).",
    )
    parser.add_argument(
        "--layers",
        default="all",
        help="Comma-separated layers to run: all, pr4148, fixed, random-perturb, random-gen.",
    )
    parser.add_argument("--filter", default="", help="Optional regex filter on family/variant_name.")
    parser.add_argument(
        "--fresh-process",
        action="store_true",
        help="Run each TenzzaDB query in an isolated fresh subprocess (ClickBench restart protocol).",
    )
    parser.add_argument(
        "--strict-gpu",
        action="store_true",
        help="Fail non-zero on any oracle error, GPU->CPU fallback, perf cliff, or run2/run3 anomaly.",
    )
    parser.add_argument("--cliff-ratio", type=float, default=2.0, help="Flag tenzza/duckdb >= this ratio (default: 2.0).")
    parser.add_argument("--cliff-min-ms", type=float, default=20.0, help="Min tenzza_hot_ms to flag a cliff (default: 20.0).")
    parser.add_argument(
        "--max-run2-run3-ratio",
        type=float,
        default=3.0,
        help="Flag run2_ms/run3_ms >= this ratio when run2_ms >= 5ms (default: 3.0).",
    )
    parser.add_argument("--json-out", type=pathlib.Path, default=None, help="Optional path to write JSON benchmark report.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    tenzza_db: pathlib.Path = args.tenzza_db.expanduser().resolve()
    if args.ref_db is not None:
        ref_db: pathlib.Path = args.ref_db.expanduser().resolve()
    elif tenzza_db == DEFAULT_100M_TZDB_SHELL.resolve() and CLICKBENCH_100M_REF_DB.is_file():
        ref_db = CLICKBENCH_100M_REF_DB.resolve()
    else:
        ref_db = tenzza_db

    if not tenzza_db.is_file():
        print(f"ERROR: --tenzza-db not found: {tenzza_db}", file=sys.stderr)
        return 2
    if not ref_db.is_file():
        print(f"ERROR: --ref-db not found: {ref_db}", file=sys.stderr)
        return 2

    row_count = _detect_table_row_count(ref_db)
    layer_tokens = {tok.strip().lower() for tok in args.layers.split(",") if tok.strip()}
    run_all = "all" in layer_tokens

    queries: list[PerturbationQuery] = []
    if run_all or "pr4148" in layer_tokens:
        queries.extend(get_pr4148_queries(row_count=row_count))
    if run_all or "fixed" in layer_tokens:
        queries.extend(get_fixed_perturbation_queries(row_count=row_count))
    if run_all or "random-perturb" in layer_tokens or "random_perturbation" in layer_tokens:
        queries.extend(
            generate_random_perturbations(
                seed=args.seed, count=args.num_random_perturbations, row_count=row_count
            )
        )
    if run_all or "random-gen" in layer_tokens or "random_generated" in layer_tokens:
        queries.extend(
            generate_random_analytical_queries(
                seed=args.seed, count=args.num_random_generated, row_count=row_count
            )
        )

    if args.filter:
        pat = re.compile(args.filter, flags=re.IGNORECASE)
        queries = [q for q in queries if pat.search(q.family) or pat.search(q.variant_name)]

    chosen_device = args.device if args.device else (detect_gpu_device() or "cpu")
    print(
        f"=== ClickBench Generalization & Perturbation Suite ===\n"
        f"tenzza_db={tenzza_db}\n"
        f"ref_db={ref_db} (rows={row_count:,}, having_threshold={compute_having_threshold(row_count)})\n"
        f"queries={len(queries)} runs={args.runs} mode={args.mode} device={chosen_device} "
        f"duckdb_threads={args.duckdb_threads} seed={args.seed} strict_gpu={args.strict_gpu}",
        flush=True,
    )

    results = run_perturbation_suite(
        queries=queries,
        tenzza_db=tenzza_db,
        ref_db=ref_db,
        runs=args.runs,
        mode=args.mode,
        device=chosen_device,
        duckdb_threads=args.duckdb_threads,
        cliff_ratio=args.cliff_ratio,
        cliff_min_ms=args.cliff_min_ms,
        max_run2_run3_ratio=args.max_run2_run3_ratio,
        fresh_process=args.fresh_process,
        verbose=True,
    )
    summary = summarize_results(results)
    print("\n=== Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.json_out is not None:
        out_path = args.json_out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "tenzza_db": str(tenzza_db),
                "ref_db": str(ref_db),
                "row_count": row_count,
                "runs": args.runs,
                "mode": args.mode,
                "device": chosen_device,
                "duckdb_threads": args.duckdb_threads,
                "seed": args.seed,
                "num_random_perturbations": args.num_random_perturbations,
                "num_random_generated": args.num_random_generated,
                "strict_gpu": args.strict_gpu,
            },
            "summary": summary,
            "results": [r.to_dict() for r in results],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {out_path}", flush=True)

    if summary["oracle_failed"] > 0:
        return 1
    if args.strict_gpu and (
        summary["gpu_fallbacks"] > 0
        or summary["perf_cliffs"] > 0
        or summary["run2_run3_anomalies"] > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
