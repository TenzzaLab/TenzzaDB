# SPDX-License-Identifier: Apache-2.0
"""Anti-overfitting ClickBench perturbation and randomized analytical SQL query generators.

Covers all 4 generalization layers:
  - Layer 1 (``pr4148``): All 10 exact queries from ClickBench PR #4148.
  - Layer 2 (``fixed_perturbation``): 29 deterministic perturbations spanning 11 operator families.
  - Layer 3 (``random_perturbation``): Seeded composable mutation generator over all 43 queries.
  - Layer 4 (``random_generated``): Grammar-based analytical SQL generator over the ``hits`` schema.
"""

from __future__ import annotations

import dataclasses
import pathlib

from verification.core.compare import parse_sql_structure
import random
import re
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
CLICKBENCH_DIR = PROJECT_ROOT / "benchmarks" / "clickbench"
CLICKBENCH_QUERIES_SQL = CLICKBENCH_DIR / "queries.sql"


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


def compute_having_threshold(row_count: int) -> int:
    """Auto-scale ClickBench Q28/Q29 HAVING COUNT(*) > 100000 threshold by dataset size."""
    if row_count >= 50_000_000:
        return 100_000
    if row_count >= 500_000:
        return max(100, row_count // 1_000)
    return max(5, row_count // 1_000)


def load_official_clickbench_queries(path: pathlib.Path = CLICKBENCH_QUERIES_SQL) -> list[str]:
    """Load the 43 official ClickBench SQL queries (1-based Q1..Q43)."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("--")
    ]


def _ensure_semicolon(sql: str) -> str:
    s = sql.strip()
    return s if s.endswith(";") else s + ";"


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
