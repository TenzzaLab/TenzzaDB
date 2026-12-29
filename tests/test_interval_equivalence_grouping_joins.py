# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs DuckDB 1.3.0 parity tests for INTERVAL equivalence across
grouping, extended aggregates, grouping sets, fused E3/AQE, joins, subqueries
(IN / NOT IN / = ANY / correlated EXISTS DELIM_JOIN), DISTINCT, and ORDER BY.

Key DuckDB 1.3.0 semantic invariants verified in both
TENZZA_DISABLE_SPECIALIZATIONS=0 and TENZZA_DISABLE_SPECIALIZATIONS=1:
  - Equivalent INTERVALs collapse in grouping/DISTINCT and match in joins/subqueries:
      1 day == 24 hours, 1 month == 30 days, -1 day == -24 hours,
      (1 month - 30 days) == 0 days.
  - Non-equivalent mixed-sign INTERVALs stay distinct (no cross-sign borrowing):
      (1 month - 1 day) != 29 days, (1 day - 1 hour) != 23 hours.
  - Original representative INTERVAL fields are preserved (e.g. '24:00:00', '30 days'
    are not silently overwritten with normalized bytes when gathered as group/join output).
  - TIME_TZ equality remains exact-bit ('12:00:00+00'::TIMETZ != '13:00:00+01'::TIMETZ)
    while ordering/range comparisons follow DuckDB's timetz sort key.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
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
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="INTERVAL equivalence differential parity suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_zero_fallbacks(status: dict[str, Any], ctx: str) -> None:
    assert status.get("selected_engine") == "tenzza", (
        f"{ctx}: expected selected_engine='tenzza', got status={status!r}"
    )
    assert status.get("support_code") == "SUPPORTED", (
        f"{ctx}: expected support_code='SUPPORTED', got status={status!r}"
    )
    assert status.get("cpu_fallback_executions", 0) == 0, (
        f"{ctx}: unexpected CPU fallback, status={status!r}"
    )


def _values_equal(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime, datetime.time, datetime.timedelta)):
        return type(av) is type(ev) and av == ev
    return av == ev


def _sort_key_val(v: Any) -> tuple[int, Any]:
    if v is None:
        return (1, "")
    if isinstance(v, float) and math.isnan(v):
        return (2, "")
    if isinstance(v, datetime.time):
        off = v.utcoffset()
        return (0, (v.hour, v.minute, v.second, v.microsecond, -1 if off is None else off.total_seconds()))
    if isinstance(v, datetime.timedelta):
        return (0, (v.days, v.seconds, v.microseconds))
    return (0, v)


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
    ordered: bool = True,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:12]!r}\nexpected={expected[:12]!r}"
    )
    lhs = actual if ordered else sorted(actual, key=lambda r: tuple(_sort_key_val(x) for x in r))
    rhs = expected if ordered else sorted(expected, key=lambda r: tuple(_sort_key_val(x) for x in r))
    for i, (ar, er) in enumerate(zip(lhs, rhs)):
        assert len(ar) == len(er), f"{ctx}: row {i} arity mismatch {len(ar)} != {len(er)}"
        for c, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev), (
                f"{ctx}: mismatch at row {i} col {c}: actual={av!r} expected={ev!r}\n"
                f"actual_row={ar!r}\nexpected_row={er!r}"
            )


def _build_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE iv_equiv AS
        SELECT * FROM (VALUES
            (1,  INTERVAL '1 day',                         INTERVAL '24 hours',  10, 1, 'a', 100),
            (2,  INTERVAL '24 hours',                      INTERVAL '1 day',     20, 1, 'a', 100),
            (3,  INTERVAL '1 month',                       INTERVAL '30 days',   30, 1, 'a', 200),
            (4,  INTERVAL '30 days',                       INTERVAL '1 month',   40, 1, 'b', 200),
            (5,  INTERVAL '-1 day',                        INTERVAL '-24 hours', 50, 1, 'b', 300),
            (6,  INTERVAL '-24 hours',                     INTERVAL '-1 day',    60, 0, 'b', 300),
            (7,  INTERVAL '1 month' - INTERVAL '30 days',  INTERVAL '0 days',    70, 1, 'a', 400),
            (8,  INTERVAL '0 days',                        INTERVAL '0 hours',   80, 1, 'b', 400),
            (9,  INTERVAL '1 month' - INTERVAL '1 day',    INTERVAL '29 days',   90, 1, 'a', 500),
            (10, INTERVAL '29 days',                       INTERVAL '29 days',  100, 1, 'a', 600),
            (11, INTERVAL '1 day' - INTERVAL '1 hour',     INTERVAL '23 hours', 110, 1, 'b', 700),
            (12, INTERVAL '23 hours',                      INTERVAL '23 hours', 120, 0, 'b', 800),
            (13, NULL::INTERVAL,                           NULL::INTERVAL,      130, 1, 'a', 900),
            (14, NULL::INTERVAL,                           INTERVAL '1 day',    140, 1, 'b', 900)
        ) t(id, iv, iv2, v, flag, grp, mval)
        """
    )
    con.execute(
        """
        CREATE TABLE iv_unnorm AS
        SELECT * FROM (VALUES
            (1, INTERVAL '24 hours', 10),
            (2, INTERVAL '24 hours', 20),
            (3, INTERVAL '30 days',  30),
            (4, INTERVAL '30 days',  40),
            (5, INTERVAL '48 hours', 50),
            (6, INTERVAL '60 days',  60)
        ) t(id, iv, v)
        """
    )
    con.execute(
        """
        CREATE TABLE iv_rhs AS
        SELECT * FROM (VALUES
            (101, INTERVAL '24 hours', 1),
            (102, INTERVAL '30 days',  1),
            (103, INTERVAL '-24 hours', 0),
            (104, INTERVAL '0 days',   1),
            (105, INTERVAL '29 days',  1),
            (106, INTERVAL '23 hours', 1),
            (107, INTERVAL '99 days',  1),
            (108, NULL::INTERVAL,      1)
        ) t(rid, iv, tag)
        """
    )
    con.execute(
        """
        CREATE TABLE iv_big_lhs AS
        SELECT
            i AS id,
            CASE (i % 10)
                WHEN 0 THEN INTERVAL '1 day'
                WHEN 1 THEN INTERVAL '24 hours'
                WHEN 2 THEN INTERVAL '1 month'
                WHEN 3 THEN INTERVAL '30 days'
                WHEN 4 THEN INTERVAL '-1 day'
                WHEN 5 THEN INTERVAL '-24 hours'
                WHEN 6 THEN INTERVAL '1 month' - INTERVAL '30 days'
                WHEN 7 THEN INTERVAL '0 days'
                WHEN 8 THEN INTERVAL '1 month' - INTERVAL '1 day'
                ELSE INTERVAL '29 days'
            END AS iv,
            CAST((i % 100) + 1 AS BIGINT) AS v,
            CASE WHEN (i % 20) < 10 THEN 1 ELSE 0 END AS flag,
            CAST(i % 4 AS INTEGER) AS grp
        FROM range(10000) r(i)
        """
    )
    # 5000 rows (> 4096) so SIP Bloom and DelimJoin Bloom activate with selective matches.
    con.execute(
        """
        CREATE TABLE iv_big_rhs AS
        SELECT
            i AS rid,
            CASE i
                WHEN 0 THEN INTERVAL '24 hours'
                WHEN 1 THEN INTERVAL '30 days'
                WHEN 2 THEN INTERVAL '-24 hours'
                WHEN 3 THEN INTERVAL '0 days'
                WHEN 4 THEN INTERVAL '29 days'
                ELSE INTERVAL '100 days' + (i * INTERVAL '1 day')
            END AS iv,
            CASE WHEN i < 5 THEN 0 ELSE CAST((i % 3) + 1 AS INTEGER) END AS tag
        FROM range(5000) r(i)
        """
    )
    # 40,000 rows (>= 32,768) to exercise live SIP pushdown guard on INTERVAL probe tables.
    con.execute(
        """
        CREATE TABLE iv_huge_lhs AS
        SELECT
            i AS id,
            CASE (i % 10)
                WHEN 0 THEN INTERVAL '1 day'
                WHEN 1 THEN INTERVAL '24 hours'
                WHEN 2 THEN INTERVAL '1 month'
                WHEN 3 THEN INTERVAL '30 days'
                WHEN 4 THEN INTERVAL '-1 day'
                WHEN 5 THEN INTERVAL '-24 hours'
                WHEN 6 THEN INTERVAL '1 month' - INTERVAL '30 days'
                WHEN 7 THEN INTERVAL '0 days'
                WHEN 8 THEN INTERVAL '1 month' - INTERVAL '1 day'
                ELSE INTERVAL '29 days'
            END AS iv,
            CAST((i % 100) + 1 AS BIGINT) AS v,
            CASE WHEN (i % 20) < 10 THEN 1 ELSE 0 END AS flag
        FROM range(40000) r(i)
        """
    )
    con.execute(
        """
        CREATE TABLE tz_tbl AS
        SELECT * FROM (VALUES
            (1, '12:00:00+00'::TIMETZ, INTERVAL '1 day',    10, TIME '12:00:00', 1),
            (2, '13:00:00+01'::TIMETZ, INTERVAL '24 hours', 20, TIME '11:00:00', 0),
            (3, '12:00:00+00'::TIMETZ, INTERVAL '24 hours', 30, TIME '14:00:00', 1),
            (4, '09:30:00-02'::TIMETZ, INTERVAL '30 days',  40, TIME '09:30:00', 1),
            (5, NULL::TIMETZ,          INTERVAL '1 month',  50, TIME '15:00:00', 0),
            (6, '10:00:00-03'::TIMETZ, INTERVAL '0 days',   60, TIME '10:00:00', 1)
        ) t(id, tz, iv, v, tm, flag)
        """
    )
    con.execute(
        """
        CREATE TABLE tz_big AS
        SELECT
            i AS id,
            CASE (i % 4)
                WHEN 0 THEN '12:00:00+00'::TIMETZ
                WHEN 1 THEN '13:00:00+01'::TIMETZ
                WHEN 2 THEN '09:30:00-02'::TIMETZ
                ELSE '10:00:00-03'::TIMETZ
            END AS tz,
            CAST(i % 2 AS INTEGER) AS flag
        FROM range(5000) r(i)
        """
    )
    con.execute(
        """
        CREATE TABLE tz_rhs AS
        SELECT * FROM (VALUES
            (1, '12:00:00+00'::TIMETZ),
            (2, '14:00:00+02'::TIMETZ),
            (3, '09:30:00-02'::TIMETZ)
        ) t(rid, tz)
        """
    )


# (name, sql, ordered)
PARITY_QUERIES: list[tuple[str, str, bool]] = [
    # 1. Standard GROUP BY ALL (agg_sink.cpp): equivalent collapse & mixed-sign separation
    (
        "group_by_all_std_aggs",
        """
        SELECT iv, COUNT(*) AS cnt, SUM(v) AS sv, AVG(v) AS av
        FROM iv_equiv
        GROUP BY ALL
        """,
        False,
    ),
    (
        "group_by_all_group_count",
        """
        SELECT COUNT(*) AS n_groups FROM (
            SELECT iv FROM iv_equiv GROUP BY ALL
        )
        """,
        True,
    ),
    (
        "group_by_all_unnorm_repr_preserved",
        """
        SELECT CAST(iv AS VARCHAR) AS s, COUNT(*) AS cnt, SUM(v) AS sv
        FROM iv_unnorm
        GROUP BY iv
        ORDER BY s
        """,
        True,
    ),
    (
        "group_by_all_topn_sec_tiebreak",
        """
        SELECT iv, COUNT(*) AS cnt, SUM(v) AS sv
        FROM iv_equiv
        GROUP BY ALL
        ORDER BY cnt DESC, iv ASC NULLS LAST
        LIMIT 5
        """,
        True,
    ),
    (
        "group_by_mixed_interval_and_timetz",
        """
        SELECT iv, tz, COUNT(*) AS cnt, SUM(v) AS sv
        FROM tz_tbl
        GROUP BY ALL
        """,
        False,
    ),
    (
        "group_by_multi_batch_over_16_aggs",
        """
        SELECT iv,
            COUNT(*) c0, SUM(v) s1, SUM(v + 1) s2, SUM(v + 2) s3, SUM(v + 3) s4,
            SUM(v + 4) s5, SUM(v + 5) s6, SUM(v + 6) s7, SUM(v + 7) s8,
            SUM(v + 8) s9, SUM(v + 9) s10, SUM(v + 10) s11, SUM(v + 11) s12,
            SUM(v + 12) s13, SUM(v + 13) s14, SUM(v + 14) s15, SUM(v + 15) s16,
            AVG(v) a17
        FROM iv_equiv
        GROUP BY ALL
        """,
        False,
    ),
    # 2. Extended aggregates & GROUPING SETS / ROLLUP (ops_agg_ext.cpp & ops_m4_agg.cpp)
    (
        "group_by_all_ext_aggs",
        """
        SELECT iv,
            COUNT(*) AS cnt,
            MIN(iv2) AS mn_iv,
            MAX(iv2) AS mx_iv,
            COUNT(DISTINCT iv2) AS cd_iv2,
            SUM(DISTINCT v) AS sd_v,
            APPROX_COUNT_DISTINCT(iv2) AS acd_iv2,
            QUANTILE_DISC(v, 0.5) AS q50
        FROM iv_equiv
        GROUP BY ALL
        """,
        False,
    ),
    (
        "group_by_all_mode_tie_free",
        """
        SELECT iv, MODE(mval) AS m_val, COUNT(*) AS cnt
        FROM iv_equiv
        GROUP BY ALL
        """,
        False,
    ),
    (
        "group_by_grouping_sets_rollup",
        """
        SELECT iv, grp, COUNT(*) AS cnt, SUM(v) AS sv, GROUPING(iv, grp) AS gmask
        FROM iv_equiv
        GROUP BY ROLLUP (iv, grp)
        """,
        False,
    ),
    (
        "group_by_grouping_sets_explicit",
        """
        SELECT iv, grp, COUNT(*) AS cnt, SUM(v) AS sv
        FROM iv_equiv
        GROUP BY GROUPING SETS ((iv, grp), (iv), (grp), ())
        """,
        False,
    ),
    # 3. Filtered GROUP BY ALL (fused E3 / AQE paths: ops_agg_fused_e3.cpp & agg_sink.cpp)
    (
        "filtered_group_by_all_big",
        """
        SELECT iv, COUNT(*) AS cnt, SUM(v) AS sv, AVG(v) AS av
        FROM iv_big_lhs
        WHERE flag = 1 AND v > 10
        GROUP BY ALL
        """,
        False,
    ),
    (
        "filtered_group_by_all_big_group_count",
        """
        SELECT COUNT(*) AS n_groups FROM (
            SELECT iv FROM iv_big_lhs WHERE flag = 1 GROUP BY ALL
        )
        """,
        True,
    ),
    (
        "filtered_group_by_all_big_topn",
        """
        SELECT iv, COUNT(*) AS cnt, SUM(v) AS sv
        FROM iv_big_lhs
        WHERE v >= 5
        GROUP BY ALL
        ORDER BY cnt DESC, iv ASC
        LIMIT 6
        """,
        True,
    ),
    # 4. Subqueries: IN, NOT IN, = ANY, correlated EXISTS / NOT EXISTS (DELIM_JOIN)
    (
        "subquery_in_select",
        """
        SELECT id, CAST(iv AS VARCHAR) AS s
        FROM iv_equiv
        WHERE iv IN (SELECT iv FROM iv_rhs)
        ORDER BY id
        """,
        True,
    ),
    (
        "subquery_not_in_non_null",
        """
        SELECT id, CAST(iv AS VARCHAR) AS s
        FROM iv_equiv
        WHERE iv NOT IN (SELECT iv FROM iv_rhs WHERE iv IS NOT NULL)
        ORDER BY id
        """,
        True,
    ),
    (
        "subquery_not_in_with_null",
        """
        SELECT id
        FROM iv_equiv
        WHERE iv NOT IN (SELECT iv FROM iv_rhs)
        ORDER BY id
        """,
        True,
    ),
    (
        "subquery_eq_any",
        """
        SELECT id, CAST(iv AS VARCHAR) AS s
        FROM iv_equiv
        WHERE iv = ANY(SELECT iv FROM iv_rhs)
        ORDER BY id
        """,
        True,
    ),
    (
        "correlated_exists_delim_join",
        """
        SELECT l.id, CAST(l.iv AS VARCHAR) AS s
        FROM iv_equiv l
        WHERE EXISTS (
            SELECT 1 FROM iv_rhs r
            WHERE r.iv = l.iv AND r.tag >= l.flag
        )
        ORDER BY l.id
        """,
        True,
    ),
    (
        "correlated_not_exists_delim_join",
        """
        SELECT l.id, CAST(l.iv AS VARCHAR) AS s
        FROM iv_equiv l
        WHERE NOT EXISTS (
            SELECT 1 FROM iv_rhs r
            WHERE r.iv = l.iv AND r.tag >= l.flag
        )
        ORDER BY l.id
        """,
        True,
    ),
    # 5. Joins: INNER, LEFT, SEMI, ANTI, IS NOT DISTINCT FROM, SIP (>4096 rows), Star-Join Agg
    (
        "join_inner_preserves_payload_repr",
        """
        SELECT l.id, r.rid, CAST(l.iv AS VARCHAR) AS ls, CAST(r.iv AS VARCHAR) AS rs
        FROM iv_equiv l
        INNER JOIN iv_rhs r ON l.iv = r.iv
        ORDER BY l.id, r.rid
        """,
        True,
    ),
    (
        "join_left_preserves_payload_repr",
        """
        SELECT l.id, r.rid, CAST(l.iv AS VARCHAR) AS ls, CAST(r.iv AS VARCHAR) AS rs
        FROM iv_equiv l
        LEFT JOIN iv_rhs r ON l.iv = r.iv
        ORDER BY l.id, r.rid NULLS LAST
        """,
        True,
    ),
    (
        "join_is_not_distinct_from",
        """
        SELECT l.id, r.rid
        FROM iv_equiv l
        INNER JOIN iv_rhs r ON l.iv IS NOT DISTINCT FROM r.iv
        ORDER BY l.id, r.rid
        """,
        True,
    ),
    (
        "join_big_sip_count_star_agg",
        """
        SELECT COUNT(*) AS cnt, SUM(l.v) AS sv
        FROM iv_big_lhs l
        INNER JOIN iv_big_rhs r ON l.iv = r.iv
        """,
        True,
    ),
    (
        "join_big_sip_grouped_by_iv",
        """
        SELECT l.iv, COUNT(*) AS cnt, SUM(l.v) AS sv
        FROM iv_big_lhs l
        INNER JOIN iv_big_rhs r ON l.iv = r.iv
        GROUP BY l.iv
        """,
        False,
    ),
    (
        "join_big_sip_semi_in",
        """
        SELECT COUNT(*) AS cnt, SUM(l.v) AS sv
        FROM iv_big_lhs l
        WHERE l.iv IN (SELECT r.iv FROM iv_big_rhs r)
        """,
        True,
    ),
    (
        "join_big_sip_anti_not_exists",
        """
        SELECT COUNT(*) AS cnt, SUM(l.v) AS sv
        FROM iv_big_lhs l
        WHERE NOT EXISTS (SELECT 1 FROM iv_big_rhs r WHERE r.iv = l.iv AND r.tag <= l.flag)
        """,
        True,
    ),
    (
        "join_range_interval_lt",
        """
        SELECT l.id, r.rid
        FROM iv_equiv l
        INNER JOIN iv_rhs r ON l.iv < r.iv
        WHERE l.id <= 12 AND r.rid <= 106
        ORDER BY l.id, r.rid
        """,
        True,
    ),
    # 6. SELECT DISTINCT & ORDER BY / TOP-N (window_sort_setop_sink.cpp)
    (
        "select_distinct_count",
        """
        SELECT COUNT(*) AS n_distinct FROM (SELECT DISTINCT iv FROM iv_equiv)
        """,
        True,
    ),
    (
        "select_distinct_unnorm_repr_preserved",
        """
        SELECT CAST(iv AS VARCHAR) AS s
        FROM (SELECT DISTINCT iv FROM iv_unnorm)
        ORDER BY s
        """,
        True,
    ),
    (
        "select_distinct_on_interval",
        """
        SELECT DISTINCT ON (iv) iv, id
        FROM iv_equiv
        ORDER BY iv ASC NULLS LAST, id ASC
        """,
        True,
    ),
    (
        "order_by_interval_with_tiebreak",
        """
        SELECT id, iv, CAST(iv AS VARCHAR) AS s
        FROM iv_equiv
        ORDER BY iv ASC NULLS LAST, id ASC
        """,
        True,
    ),
    (
        "topn_big_interval_desc",
        """
        SELECT id, iv
        FROM iv_big_lhs
        ORDER BY iv DESC NULLS FIRST, id ASC
        LIMIT 25
        """,
        True,
    ),
    # 7. TIME_TZ exact-bit equality vs timetz_byte_comparable ordering
    (
        "timetz_group_by_all_stays_distinct",
        """
        SELECT tz, COUNT(*) AS cnt, SUM(v) AS sv
        FROM tz_tbl
        GROUP BY ALL
        ORDER BY tz ASC NULLS LAST
        """,
        True,
    ),
    (
        "timetz_distinct_stays_distinct",
        """
        SELECT DISTINCT tz
        FROM tz_tbl
        ORDER BY tz ASC NULLS LAST
        """,
        True,
    ),
    (
        "timetz_join_exact_bit_eq",
        """
        SELECT l.id, r.rid
        FROM tz_tbl l
        INNER JOIN tz_rhs r ON l.tz = r.tz
        ORDER BY l.id, r.rid
        """,
        True,
    ),
    (
        "timetz_join_range_lt",
        """
        SELECT l.id, r.rid
        FROM tz_tbl l
        INNER JOIN tz_rhs r ON l.tz < r.tz
        ORDER BY l.id, r.rid
        """,
        True,
    ),
    # 8. Review P1-2(a): Multi-batch (>16 aggs) on iv_unnorm preserving original CAST(iv AS VARCHAR)
    (
        "multi_batch_over_16_aggs_unnorm_repr_preserved",
        """
        SELECT CAST(iv AS VARCHAR) AS s,
            COUNT(*) c0, SUM(v) s1, SUM(v + 1) s2, SUM(v + 2) s3, SUM(v + 3) s4,
            SUM(v + 4) s5, SUM(v + 5) s6, SUM(v + 6) s7, SUM(v + 7) s8,
            SUM(v + 8) s9, SUM(v + 9) s10, SUM(v + 10) s11, SUM(v + 11) s12,
            SUM(v + 12) s13, SUM(v + 13) s14, SUM(v + 14) s15, SUM(v + 15) s16,
            AVG(v) a17
        FROM iv_unnorm
        GROUP BY iv
        ORDER BY s
        """,
        True,
    ),
    # 9. Review P1-2(b): >= 32,768-row (40,000-row) INTERVAL probe table in SIP join (live SIP guard)
    (
        "join_huge_40k_sip_inner_agg",
        """
        SELECT COUNT(*) AS cnt, SUM(l.v) AS sv
        FROM iv_huge_lhs l
        INNER JOIN iv_big_rhs r ON l.iv = r.iv
        """,
        True,
    ),
    (
        "join_huge_40k_sip_semi_in",
        """
        SELECT COUNT(*) AS cnt, SUM(l.v) AS sv
        FROM iv_huge_lhs l
        WHERE l.iv IN (SELECT r.iv FROM iv_big_rhs r)
        """,
        True,
    ),
    (
        "join_huge_40k_sip_anti_not_exists",
        """
        SELECT COUNT(*) AS cnt, SUM(l.v) AS sv
        FROM iv_huge_lhs l
        WHERE NOT EXISTS (SELECT 1 FROM iv_big_rhs r WHERE r.iv = l.iv AND r.tag <= l.flag)
        """,
        True,
    ),
    # 10. Review P1-2(c): Early-stop DISTINCT ... LIMIT K and GROUP BY ... LIMIT K
    (
        "early_stop_distinct_limit_equiv",
        """
        SELECT DISTINCT iv FROM iv_equiv LIMIT 10
        """,
        False,
    ),
    (
        "early_stop_distinct_limit_unnorm_repr",
        """
        SELECT CAST(iv AS VARCHAR) AS s FROM (
            SELECT DISTINCT iv FROM iv_unnorm LIMIT 10
        ) ORDER BY s
        """,
        True,
    ),
    (
        "early_stop_distinct_limit_big",
        """
        SELECT DISTINCT iv FROM iv_big_lhs LIMIT 10
        """,
        False,
    ),
    (
        "early_stop_group_by_limit_equiv",
        """
        SELECT iv FROM iv_equiv GROUP BY iv LIMIT 10
        """,
        False,
    ),
    (
        "early_stop_group_by_limit_big",
        """
        SELECT iv FROM iv_big_lhs GROUP BY iv LIMIT 10
        """,
        False,
    ),
    # 11. Review P1-2(d): Filtered Top-N, Top-N over Join, Top-N over HAVING, TIMETZ tiebreak & expr Top-N
    (
        "filtered_topn_interval_big",
        """
        SELECT id, iv
        FROM iv_big_lhs
        WHERE flag = 1
        ORDER BY iv ASC, id ASC
        LIMIT 20
        """,
        True,
    ),
    (
        "filtered_topn_timetz_big",
        """
        SELECT id, tz
        FROM tz_big
        WHERE flag = 1
        ORDER BY tz ASC, id ASC
        LIMIT 10
        """,
        True,
    ),
    (
        "topn_over_join_interval",
        """
        SELECT l.id, r.rid, l.iv
        FROM iv_equiv l
        INNER JOIN iv_rhs r ON l.iv = r.iv
        ORDER BY l.iv DESC, l.id ASC, r.rid ASC
        LIMIT 5
        """,
        True,
    ),
    (
        "topn_over_join_timetz",
        """
        SELECT l.id, r.rid, l.tz
        FROM tz_tbl l
        INNER JOIN tz_rhs r ON l.tz = r.tz
        ORDER BY l.tz ASC, l.id ASC, r.rid ASC
        LIMIT 5
        """,
        True,
    ),
    (
        "topn_over_group_by_having_interval",
        """
        SELECT iv, COUNT(*) AS cnt, SUM(v) AS sv
        FROM iv_equiv
        GROUP BY iv
        HAVING SUM(v) >= 30
        ORDER BY iv ASC NULLS LAST
        LIMIT 5
        """,
        True,
    ),
    (
        "topn_over_group_by_having_timetz",
        """
        SELECT tz, COUNT(*) AS cnt, SUM(v) AS sv
        FROM tz_tbl
        GROUP BY tz
        HAVING SUM(v) >= 20
        ORDER BY tz ASC NULLS LAST
        LIMIT 5
        """,
        True,
    ),
    (
        "topn_group_by_timetz_sec_tiebreak",
        """
        SELECT tz, COUNT(*) AS cnt
        FROM tz_tbl
        GROUP BY tz
        ORDER BY cnt DESC, tz ASC NULLS LAST
        LIMIT 5
        """,
        True,
    ),
    (
        "topn_order_by_cast_time_as_timetz",
        """
        SELECT id, CAST(tm AS TIMETZ) AS tz_c
        FROM tz_tbl
        ORDER BY CAST(tm AS TIMETZ) ASC, id ASC
        LIMIT 5
        """,
        True,
    ),
    (
        "topn_order_by_case_expr_timetz",
        """
        SELECT id, tz
        FROM tz_tbl
        WHERE tz IS NOT NULL
        ORDER BY CASE WHEN flag = 1 THEN tz ELSE '13:00:00+01'::TIMETZ END ASC, id ASC
        LIMIT 5
        """,
        True,
    ),
    # 12. Review P1-2(e): Multi-batch >16 ext aggs on iv_unnorm, <>/<=/>= INTERVAL joins, S>1 star-join agg
    (
        "multi_batch_over_16_ext_aggs_unnorm_repr_preserved",
        """
        SELECT CAST(iv AS VARCHAR) AS s,
            COUNT(DISTINCT v) cd0, SUM(v) s1, SUM(v + 1) s2, SUM(v + 2) s3, SUM(v + 3) s4,
            SUM(v + 4) s5, SUM(v + 5) s6, SUM(v + 6) s7, SUM(v + 7) s8,
            SUM(v + 8) s9, SUM(v + 9) s10, SUM(v + 10) s11, SUM(v + 11) s12,
            SUM(v + 12) s13, SUM(v + 13) s14, SUM(v + 14) s15, SUM(v + 15) s16,
            QUANTILE_DISC(v, 0.5) q17
        FROM iv_unnorm
        GROUP BY iv
        ORDER BY s
        """,
        True,
    ),
    (
        "join_interval_neq",
        """
        SELECT l.id, r.rid
        FROM iv_equiv l
        INNER JOIN iv_rhs r ON l.iv <> r.iv
        WHERE l.id <= 12 AND r.rid <= 106
        ORDER BY l.id, r.rid
        """,
        True,
    ),
    (
        "join_interval_le",
        """
        SELECT l.id, r.rid
        FROM iv_equiv l
        INNER JOIN iv_rhs r ON l.iv <= r.iv
        WHERE l.id <= 12 AND r.rid <= 106
        ORDER BY l.id, r.rid
        """,
        True,
    ),
    (
        "join_interval_ge",
        """
        SELECT l.id, r.rid
        FROM iv_equiv l
        INNER JOIN iv_rhs r ON l.iv >= r.iv
        WHERE l.id <= 12 AND r.rid <= 106
        ORDER BY l.id, r.rid
        """,
        True,
    ),
    (
        "star_join_multi_stage_interval_agg",
        """
        SELECT a.grp, COUNT(*) AS cnt, SUM(a.v) AS sv
        FROM iv_big_lhs a
        INNER JOIN iv_rhs b ON a.iv = b.iv
        INNER JOIN iv_unnorm c ON a.iv = c.iv
        GROUP BY a.grp
        ORDER BY a.grp
        """,
        True,
    ),
]


def _assert_semantic_invariants(con: duckdb.DuckDBPyConnection, label: str) -> None:
    """Verify exact group-collapse and non-collapse counts independent of Python timedelta aliasing."""
    # iv_equiv has 14 rows:
    #   4 equivalent pairs (1d/24h, 1m/30d, -1d/-24h, 1m-30d/0d) -> 4 groups of size 2
    #   2 NULL rows -> 1 group of size 2
    #   4 non-equivalent mixed-sign rows (1m-1d, 29d, 1d-1h, 23h) -> 4 groups of size 1
    # Total = 9 distinct groups!
    n_groups = con.execute("SELECT COUNT(*) FROM (SELECT iv FROM iv_equiv GROUP BY ALL)").fetchone()[0]
    assert n_groups == 9, f"{label}: expected 9 distinct INTERVAL groups, got {n_groups}"

    # Verify mixed-sign pair (1 month - 1 day) != 29 days stayed in 2 separate groups of size 1
    mixed_29 = con.execute(
        """
        SELECT COUNT(*) AS n_groups, SUM(cnt) AS total_rows
        FROM (
            SELECT iv, COUNT(*) AS cnt
            FROM iv_equiv
            WHERE id IN (9, 10)
            GROUP BY ALL
        )
        """
    ).fetchone()
    assert mixed_29 == (2, 2), f"{label}: (1 month - 1 day) vs 29 days must stay distinct, got {mixed_29}"

    # Verify mixed-sign pair (1 day - 1 hour) != 23 hours stayed in 2 separate groups of size 1
    mixed_23 = con.execute(
        """
        SELECT COUNT(*) AS n_groups, SUM(cnt) AS total_rows
        FROM (
            SELECT iv, COUNT(*) AS cnt
            FROM iv_equiv
            WHERE id IN (11, 12)
            GROUP BY ALL
        )
        """
    ).fetchone()
    assert mixed_23 == (2, 2), f"{label}: (1 day - 1 hour) vs 23 hours must stay distinct, got {mixed_23}"

    # Verify iv_big_lhs WHERE flag = 1 keeps both sides of all 4 equiv pairs + 2 mixed-sign = 6 groups
    n_big_filt = con.execute(
        "SELECT COUNT(*) FROM (SELECT iv FROM iv_big_lhs WHERE flag = 1 GROUP BY ALL)"
    ).fetchone()[0]
    assert n_big_filt == 6, f"{label}: expected 6 distinct INTERVAL groups in filtered iv_big_lhs, got {n_big_filt}"

    # Verify TIME_TZ '12:00:00+00' != '13:00:00+01' stays 2 distinct groups (5 total incl. 09:30-02, 10:00-03 & NULL)
    n_tz = con.execute("SELECT COUNT(*) FROM (SELECT tz FROM tz_tbl GROUP BY ALL)").fetchone()[0]
    assert n_tz == 5, f"{label}: expected 5 distinct TIMETZ groups, got {n_tz}"

    # Verify mixed GROUP BY (iv, tz): (1d, 12:00+00) and (24h, 12:00+00) collapse, while (24h, 13:00+01) stays separate!
    n_iv_tz = con.execute("SELECT COUNT(*) FROM (SELECT iv, tz FROM tz_tbl GROUP BY ALL)").fetchone()[0]
    assert n_iv_tz == 5, f"{label}: expected 5 distinct (INTERVAL, TIMETZ) groups, got {n_iv_tz}"

    # Verify homogeneous unnormalized representations are preserved verbatim
    unnorm = con.execute(
        "SELECT CAST(iv AS VARCHAR), COUNT(*) FROM iv_unnorm GROUP BY iv ORDER BY 1"
    ).fetchall()
    assert unnorm == [("24:00:00", 2), ("30 days", 2), ("48:00:00", 1), ("60 days", 1)], (
        f"{label}: expected preserved original unnormalized INTERVAL strings, got {unnorm}"
    )


@pytest.mark.parametrize("disabled", [0, 1])
def test_interval_equivalence_grouping_joins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: int) -> None:
    db_path = str(tmp_path / "interval_equiv.db")
    cpu_results: dict[str, list[tuple[Any, ...]]] = {}
    with duckdb.connect(db_path, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone='UTC'")
        _build_schema(cpu)
        _assert_semantic_invariants(cpu, "cpu")
        for name, sql, _ordered in PARITY_QUERIES:
            cpu_results[name] = cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(
        db_path,
        mode="gpu",
        device=_GPU_DEVICE,
        require_native=True,
        cpu_threads=2,
        read_only=True,
    ) as gpu:
        gpu.execute("SET TimeZone='UTC'")
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        _assert_semantic_invariants(gpu, f"gpu(disabled={disabled})")
        _assert_zero_fallbacks(tenzza.status(gpu), f"invariants(disabled={disabled})")
        for name, sql, ordered in PARITY_QUERIES:
            actual = gpu.execute(sql).fetchall()
            _assert_zero_fallbacks(tenzza.status(gpu), f"{name}(disabled={disabled})")
            _assert_rows_equal(actual, cpu_results[name], f"{name}(disabled={disabled})", ordered=ordered)
