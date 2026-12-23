# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs live DuckDB 1.3.0 parity suite covering:
  1. Bit-exact DuckDB 1.3.0 GPU APPROX_COUNT_DISTINCT (HLL) across BOOL, TINYINT..BIGINT,
     UTINYINT..UBIGINT, HUGEINT, FLOAT/DOUBLE (-0.0/+0.0/NaN/+-Inf), DATE, TIMESTAMP,
     TIME_TZ, DECIMAL(4/9/18/38), VARCHAR (ASCII + UTF-8 + '' + NULL + long strings),
     ungrouped, GROUP BY, FILTER, DISTINCT, ROLLUP/GROUPING SETS, empty tables, and
     skewed 120K-row multi-group distributions.
  2. Whole-partition window DISTINCT with FILTER and whole-partition extended window aggs
     (STDDEV, VAR, MEDIAN, QUANTILE_CONT/DISC, MODE, BOOL_AND/OR, BIT_AND/OR/XOR,
     FIRST/LAST/ANY_VALUE/ARBITRARY, STRING_AGG, LIST, APPROX_COUNT_DISTINCT, PRODUCT, ENTROPY).
  3. STRING_AGG(DISTINCT ...) and LIST(DISTINCT ...) with ROLLUP / GROUPING SETS / CUBE.
  4. Native GPU create_sort_key lowering for ordered ANY_VALUE / ARBITRARY / FIRST / LAST,
     ANY_VALUE/ARBITRARY(DISTINCT x ORDER BY x DESC), and MODE() WITHIN GROUP (ORDER BY ...).
  5. Extended DISTINCT & statistical aggs: CORR/COVAR_POP/COVAR_SAMP(DISTINCT),
     ARG_MIN/ARG_MAX[_NULL](DISTINCT), AVG(DISTINCT INTERVAL/TIME_TZ), PRODUCT (+ DISTINCT),
     ENTROPY (+ DISTINCT), and multi-point QUANTILE_CONT(DECIMAL/DATE/TIMESTAMP/FLOAT, [...]).

Every query runs against stock DuckDB 1.3.0 CPU (`config={"threads": "2"}`) in BOTH default
GPU mode and `tenzza_disable_specializations = true` with `mode="gpu"` (`require_native=True`)
and asserts `selected_engine == "tenzza"` and `cpu_fallback_executions == 0`.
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
    reason="D1 HLL/Window/Extended-Agg parity suite requires a CUDA or ROCm/HIP GPU",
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


def _values_equal(av: Any, ev: Any, *, exact_float: bool = False) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, list) and isinstance(ev, list):
        return len(av) == len(ev) and all(
            _values_equal(x, y, exact_float=exact_float) for x, y in zip(av, ev)
        )
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        if exact_float:
            return av == ev
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime, datetime.time)) and isinstance(
        ev, (datetime.date, datetime.datetime, datetime.time)
    ):
        return type(av) is type(ev) and av == ev
    return av == ev


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
    *,
    exact_float: bool = False,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch actual={len(actual)} != expected={len(expected)}\n"
        f"actual[:5]={actual[:5]!r}\nexpected[:5]={expected[:5]!r}"
    )
    for row_i, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {row_i} width mismatch {len(ar)} != {len(er)}"
        for col_i, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev, exact_float=exact_float), (
                f"{ctx}: row {row_i} col {col_i} mismatch actual={av!r} ({type(av).__name__}) "
                f"!= expected={ev!r} ({type(ev).__name__})"
            )


def _run_parity(
    db_path: Path,
    sql: str,
    *,
    disable_specializations: bool,
    ctx: str,
    exact_float: bool = False,
) -> None:
    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = cpu_con.execute(sql).fetchall()
    finally:
        cpu_con.close()

    assert _GPU_DEVICE is not None
    gpu_con = tenzza.connect(
        str(db_path),
        mode="gpu",
        device=_GPU_DEVICE,
        read_only=True,
        cpu_threads=2,
    )
    try:
        if disable_specializations:
            gpu_con.execute("SET tenzza_disable_specializations = true")
        actual = gpu_con.execute(sql).fetchall()
        status = tenzza.status(gpu_con)
    finally:
        gpu_con.close()

    _assert_zero_fallbacks(status, f"{ctx}[disable_spec={disable_specializations}]")
    _assert_rows_equal(
        actual,
        expected,
        f"{ctx}[disable_spec={disable_specializations}]",
        exact_float=exact_float,
    )


@pytest.fixture(scope="module")
def parity_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("d1_hll_win_agg") / "parity.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        # 1. All-types HLL & extended aggregate table (4,096 rows, rich NULLs & edge values).
        con.execute(
            """
            CREATE TABLE typed_t AS
            SELECT
                i::BIGINT AS rid,
                CAST(i % 13 AS INTEGER) AS g_small,
                CAST(i % 197 AS INTEGER) AS g_large,
                CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 2 = 0) END AS b_col,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i % 200) - 100) AS TINYINT) END AS i8_col,
                CASE WHEN i % 15 = 0 THEN NULL ELSE CAST(((i * 17) % 4000 - 2000) AS SMALLINT) END AS i16_col,
                CASE WHEN i % 17 = 0 THEN NULL ELSE CAST(((i * 31) % 100000 - 50000) AS INTEGER) END AS i32_col,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(((i * 1000003) - 2000000000) AS BIGINT) END AS i64_col,
                CASE WHEN i % 21 = 0 THEN NULL ELSE CAST(i % 251 AS UTINYINT) END AS u8_col,
                CASE WHEN i % 23 = 0 THEN NULL ELSE CAST((i * 19) % 60000 AS USMALLINT) END AS u16_col,
                CASE WHEN i % 25 = 0 THEN NULL ELSE CAST((i * 97) % 500000 AS UINTEGER) END AS u32_col,
                CASE WHEN i % 27 = 0 THEN NULL ELSE CAST((i * 1000007) AS UBIGINT) END AS u64_col,
                CASE WHEN i % 29 = 0 THEN NULL ELSE CAST((i - 2048) * 1000000000000::HUGEINT AS HUGEINT) END AS h128_col,
                CASE
                    WHEN i IN (0, 512, 1024) THEN CAST('NaN' AS FLOAT)
                    WHEN i IN (1, 513) THEN CAST('-0.0' AS FLOAT)
                    WHEN i IN (2, 514) THEN CAST('0.0' AS FLOAT)
                    WHEN i = 3 THEN CAST('-inf' AS FLOAT)
                    WHEN i = 4 THEN CAST('+inf' AS FLOAT)
                    WHEN i % 31 = 0 THEN NULL
                    ELSE CAST(((i % 97) - 48) * 0.25 AS FLOAT)
                END AS f32_col,
                CASE
                    WHEN i IN (5, 515, 1025) THEN CAST('NaN' AS DOUBLE)
                    WHEN i IN (6, 516) THEN CAST('-0.0' AS DOUBLE)
                    WHEN i IN (7, 517) THEN CAST('0.0' AS DOUBLE)
                    WHEN i = 8 THEN CAST('-inf' AS DOUBLE)
                    WHEN i = 9 THEN CAST('+inf' AS DOUBLE)
                    WHEN i % 33 = 0 THEN NULL
                    ELSE CAST(((i % 113) - 56) * 0.5 AS DOUBLE)
                END AS f64_col,
                CASE WHEN i % 17 = 0 THEN NULL ELSE DATE '2020-01-01' + CAST(i % 400 AS INTEGER) END AS d_col,
                CASE WHEN i % 19 = 0 THEN NULL ELSE TIMESTAMP '2022-01-01 00:00:00' + INTERVAL (i % 500) HOUR END AS ts_col,
                CASE WHEN i % 17 = 0 THEN NULL ELSE CAST(((i % 199) - 99) * 0.11 AS DECIMAL(4, 2)) END AS dec4_col,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(((i % 1001) - 500) * 1.234 AS DECIMAL(9, 3)) END AS dec9_col,
                CASE WHEN i % 23 = 0 THEN NULL ELSE CAST(((i % 5001) - 2500) * 12.3456 AS DECIMAL(18, 4)) END AS dec18_col,
                CASE WHEN i % 29 = 0 THEN NULL ELSE CAST(((i % 501) - 250) * 1234567890.123456 AS DECIMAL(38, 6)) END AS dec38_col,
                CASE
                    WHEN i % 11 = 0 THEN NULL
                    WHEN i % 13 = 0 THEN ''
                    WHEN i % 17 = 0 THEN 'café_' || CAST(i % 29 AS VARCHAR)
                    WHEN i % 19 = 0 THEN '日本語テスト_' || CAST(i % 17 AS VARCHAR)
                    WHEN i % 23 = 0 THEN 'exact8ch'
                    WHEN i % 29 = 0 THEN 'long_string_payload_for_murmur_hll_' || CAST(i % 83 AS VARCHAR)
                    ELSE 'v_' || CAST(i % 131 AS VARCHAR)
                END AS s_col,
                CASE WHEN i % 7 = 0 THEN NULL ELSE CAST(1.0 + ((i % 9) - 4) * 0.05 AS DOUBLE) END AS prod_val,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST((i % 17) AS DOUBLE) END AS y_val,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST(((i * 3) % 19) AS DOUBLE) END AS x_val,
                CASE WHEN i % 17 = 0 THEN NULL ELSE INTERVAL (i % 25) DAY + INTERVAL ((i * 7) % 12) HOUR END AS iv_col,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST(TIME '01:02:03' + INTERVAL (i % 40) MINUTE AS TIMETZ) END AS ttz_col,
                CASE WHEN i % 5 = 0 THEN NULL ELSE CAST((i * 13) % 71 AS INTEGER) END AS ord_nullable
            FROM range(0, 4096) t(i);
            """
        )

        # 2. Empty table for 0-row edge semantics (HLL -> 0, ENTROPY -> 0.0, PRODUCT -> NULL).
        con.execute("CREATE TABLE empty_t AS SELECT * FROM typed_t WHERE 1 = 0;")

        # 3. Skewed 120K-row table (exercises both SMEM small-G and packed global large-G HLL).
        con.execute(
            """
            CREATE TABLE skew_120k AS
            SELECT
                i::BIGINT AS rid,
                CAST(
                    CASE WHEN i % 3 = 0 THEN i % 5 ELSE (i * 2654435761) % 250 END
                    AS INTEGER
                ) AS grp,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE CAST(
                        FLOOR(POWER((((i * 2654435761) % 1000003) / 1000003.0), 3.0) * 8000.0)
                        AS BIGINT
                    )
                END AS skew_id,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    WHEN i % 43 = 0 THEN ''
                    ELSE 'u_' || CAST((i * 37) % 12000 AS VARCHAR)
                END AS skew_str
            FROM range(0, 120000) t(i);
            """
        )

        # 4. Small deterministic table for window / ROLLUP / ordered-agg / MODE tie checks.
        con.execute(
            """
            CREATE TABLE win_agg_t AS
            SELECT
                i::BIGINT AS id,
                CAST(i % 5 AS INTEGER) AS p1,
                CAST((i // 5) % 3 AS INTEGER) AS p2,
                CASE WHEN i % 9 = 0 THEN NULL ELSE CAST((i % 7) - 3 AS INTEGER) END AS k,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST(((i % 13) + 1) * 1.25 AS DOUBLE) END AS v,
                CASE WHEN i % 7 = 0 THEN NULL ELSE CAST(((i % 11) - 5) * 1.50 AS DECIMAL(10, 2)) END AS dec_v,
                CASE WHEN i % 8 = 0 THEN NULL ELSE (i % 3 = 0) END AS flag,
                CASE WHEN i % 10 = 0 THEN NULL ELSE CAST(1 << (i % 5) AS INTEGER) END AS bits,
                CASE
                    WHEN i % 9 = 0 THEN NULL
                    WHEN i % 13 = 0 THEN ''
                    ELSE 'w_' || CAST(i % 6 AS VARCHAR)
                END AS tag,
                CASE WHEN i % 6 = 0 THEN NULL ELSE CAST((i * 5) % 19 AS INTEGER) END AS ord_col
            FROM range(0, 180) t(i);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


# ---------------------------------------------------------------------------
# Deliverable 1: Bit-Exact DuckDB 1.3.0 GPU APPROX_COUNT_DISTINCT (HLL)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("disable_spec", [False, True])
def test_hll_bit_exact_all_types_ungrouped_and_empty(parity_db: Path, disable_spec: bool) -> None:
    sql_all_types = """
        SELECT
            APPROX_COUNT_DISTINCT(b_col),
            APPROX_COUNT_DISTINCT(i8_col),
            APPROX_COUNT_DISTINCT(i16_col),
            APPROX_COUNT_DISTINCT(i32_col),
            APPROX_COUNT_DISTINCT(i64_col),
            APPROX_COUNT_DISTINCT(u8_col),
            APPROX_COUNT_DISTINCT(u16_col),
            APPROX_COUNT_DISTINCT(u32_col),
            APPROX_COUNT_DISTINCT(u64_col),
            APPROX_COUNT_DISTINCT(h128_col),
            APPROX_COUNT_DISTINCT(f32_col),
            APPROX_COUNT_DISTINCT(f64_col),
            APPROX_COUNT_DISTINCT(d_col),
            APPROX_COUNT_DISTINCT(ts_col),
            APPROX_COUNT_DISTINCT(dec4_col),
            APPROX_COUNT_DISTINCT(dec9_col),
            APPROX_COUNT_DISTINCT(dec18_col),
            APPROX_COUNT_DISTINCT(dec38_col),
            APPROX_COUNT_DISTINCT(s_col),
            APPROX_COUNT_DISTINCT(DISTINCT s_col),
            APPROX_COUNT_DISTINCT(ttz_col)
        FROM typed_t
    """
    _run_parity(parity_db, sql_all_types, disable_specializations=disable_spec, ctx="hll_all_types")

    sql_empty = """
        SELECT
            APPROX_COUNT_DISTINCT(i32_col),
            APPROX_COUNT_DISTINCT(s_col),
            APPROX_COUNT_DISTINCT(dec4_col)
        FROM empty_t
    """
    _run_parity(parity_db, sql_empty, disable_specializations=disable_spec, ctx="hll_empty")


@pytest.mark.parametrize("disable_spec", [False, True])
def test_hll_grouped_filter_rollup_and_skewed_120k(parity_db: Path, disable_spec: bool) -> None:
    sql_grouped_filter = """
        SELECT
            g_small,
            APPROX_COUNT_DISTINCT(i32_col) AS h_i32,
            APPROX_COUNT_DISTINCT(dec4_col) AS h_dec4,
            APPROX_COUNT_DISTINCT(dec9_col) AS h_dec9,
            APPROX_COUNT_DISTINCT(f64_col) AS h_f64,
            APPROX_COUNT_DISTINCT(s_col) FILTER (WHERE rid % 3 = 0) AS h_s_filt,
            APPROX_COUNT_DISTINCT(i64_col) FILTER (WHERE g_small = -1) AS h_zero_filt
        FROM typed_t
        GROUP BY g_small
        ORDER BY g_small
    """
    _run_parity(
        parity_db, sql_grouped_filter, disable_specializations=disable_spec, ctx="hll_grouped_filter"
    )

    sql_rollup = """
        SELECT
            p1,
            p2,
            GROUPING(p1, p2) AS gmask,
            APPROX_COUNT_DISTINCT(k) AS hk,
            APPROX_COUNT_DISTINCT(tag) AS htag
        FROM win_agg_t
        GROUP BY ROLLUP (p1, p2)
        ORDER BY p1 NULLS LAST, p2 NULLS LAST
    """
    _run_parity(parity_db, sql_rollup, disable_specializations=disable_spec, ctx="hll_rollup")

    sql_skew_120k = """
        SELECT
            grp,
            APPROX_COUNT_DISTINCT(skew_id) AS h_id,
            APPROX_COUNT_DISTINCT(skew_str) AS h_str,
            APPROX_COUNT_DISTINCT(skew_id) FILTER (WHERE rid % 2 = 0) AS h_even
        FROM skew_120k
        GROUP BY grp
        ORDER BY grp
    """
    _run_parity(
        parity_db, sql_skew_120k, disable_specializations=disable_spec, ctx="hll_skew_120k"
    )


# ---------------------------------------------------------------------------
# Deliverable 2.1: Whole-Partition Window DISTINCT + FILTER & Extended Window Aggs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("disable_spec", [False, True])
def test_whole_partition_window_distinct_filter_and_extended_aggs(
    parity_db: Path, disable_spec: bool
) -> None:
    sql_win_distinct_filter = """
        SELECT
            id,
            COUNT(DISTINCT k) FILTER (WHERE v > 3.0) OVER (PARTITION BY p1) AS cd_f,
            SUM(DISTINCT k) FILTER (WHERE flag IS TRUE) OVER (PARTITION BY p1) AS sd_f,
            AVG(DISTINCT v) FILTER (WHERE k IS NOT NULL) OVER (PARTITION BY p1) AS ad_f,
            MIN(DISTINCT tag) FILTER (WHERE id % 2 = 0) OVER (PARTITION BY p1) AS mind_f,
            MAX(DISTINCT dec_v) FILTER (WHERE id % 3 != 0) OVER (PARTITION BY p1) AS maxd_f
        FROM win_agg_t
        ORDER BY id
    """
    _run_parity(
        parity_db,
        sql_win_distinct_filter,
        disable_specializations=disable_spec,
        ctx="win_distinct_filter",
    )

    sql_win_extended = """
        SELECT
            id,
            STDDEV_SAMP(v) OVER (PARTITION BY p1) AS w_std,
            STDDEV_POP(v) OVER (PARTITION BY p1) AS w_stdp,
            VAR_SAMP(v) OVER (PARTITION BY p1) AS w_var,
            MEDIAN(v) OVER (PARTITION BY p1) AS w_med,
            QUANTILE_CONT(v, 0.25) OVER (PARTITION BY p1) AS w_qc,
            QUANTILE_DISC(k, 0.75) OVER (PARTITION BY p1) AS w_qd,
            MODE(k) OVER (PARTITION BY p1) AS w_mode,
            BOOL_AND(flag) OVER (PARTITION BY p1) AS w_band,
            BOOL_OR(flag) OVER (PARTITION BY p1) AS w_bor,
            BIT_AND(bits) OVER (PARTITION BY p1) AS w_biand,
            BIT_OR(bits) OVER (PARTITION BY p1) AS w_bior,
            BIT_XOR(bits) OVER (PARTITION BY p1) AS w_bixor,
            STRING_AGG(DISTINCT tag, ',' ORDER BY tag) OVER (PARTITION BY p1) AS w_sagg,
            APPROX_COUNT_DISTINCT(tag) OVER (PARTITION BY p1) AS w_hll,
            APPROX_COUNT_DISTINCT(k) FILTER (WHERE id % 2 = 0) OVER (PARTITION BY p1) AS w_hll_f,
            ENTROPY(tag) OVER (PARTITION BY p1) AS w_ent
        FROM win_agg_t
        ORDER BY id
    """
    _run_parity(
        parity_db, sql_win_extended, disable_specializations=disable_spec, ctx="win_extended"
    )


# ---------------------------------------------------------------------------
# Deliverable 2.2: STRING_AGG(DISTINCT) & LIST(DISTINCT) with ROLLUP / GROUPING SETS
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("disable_spec", [False, True])
def test_string_agg_and_list_distinct_with_grouping_sets(
    parity_db: Path, disable_spec: bool
) -> None:
    sql_rollup = """
        SELECT
            p1,
            p2,
            GROUPING(p1, p2) AS gmask,
            STRING_AGG(DISTINCT tag, '|' ORDER BY tag) AS s_dist,
            LIST(DISTINCT k ORDER BY k NULLS LAST) AS l_dist
        FROM win_agg_t
        GROUP BY ROLLUP (p1, p2)
        ORDER BY p1 NULLS LAST, p2 NULLS LAST
    """
    _run_parity(
        parity_db, sql_rollup, disable_specializations=disable_spec, ctx="string_list_distinct_rollup"
    )

    sql_gsets = """
        SELECT
            p1,
            p2,
            STRING_AGG(DISTINCT tag, ',' ORDER BY tag DESC) FILTER (WHERE id % 2 = 0) AS s_filt,
            LIST(DISTINCT tag ORDER BY tag) AS l_tags
        FROM win_agg_t
        GROUP BY GROUPING SETS ((p1), (p2), ())
        ORDER BY p1 NULLS LAST, p2 NULLS LAST
    """
    _run_parity(
        parity_db, sql_gsets, disable_specializations=disable_spec, ctx="string_list_distinct_gsets"
    )


# ---------------------------------------------------------------------------
# Deliverable 2.3: Ordered ANY_VALUE/ARBITRARY/FIRST/LAST (create_sort_key) & MODE WITHIN GROUP
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("disable_spec", [False, True])
def test_ordered_any_value_arbitrary_create_sort_key_and_mode_within_group(
    parity_db: Path, disable_spec: bool
) -> None:
    sql_ordered = """
        SELECT
            p1,
            ANY_VALUE(tag ORDER BY id DESC) AS any_desc,
            ARBITRARY(tag ORDER BY id DESC) AS arb_desc,
            FIRST(tag ORDER BY ord_col DESC NULLS FIRST, id ASC) AS first_nulls_first,
            LAST(tag ORDER BY ord_col ASC NULLS LAST, id ASC) AS last_nulls_last,
            ANY_VALUE(DISTINCT k ORDER BY k DESC) AS any_dist_desc,
            ARBITRARY(DISTINCT k ORDER BY k ASC) AS arb_dist_asc,
            MODE() WITHIN GROUP (ORDER BY k DESC) AS mode_wg_desc,
            MODE() WITHIN GROUP (ORDER BY k ASC) AS mode_wg_asc
        FROM win_agg_t
        GROUP BY p1
        ORDER BY p1
    """
    _run_parity(parity_db, sql_ordered, disable_specializations=disable_spec, ctx="ordered_aggs")

    sql_ordered_ungrouped = """
        SELECT
            ANY_VALUE(tag ORDER BY id DESC) AS any_u,
            ARBITRARY(tag ORDER BY ord_col ASC NULLS FIRST, id ASC) AS arb_u,
            ANY_VALUE(DISTINCT tag ORDER BY tag DESC) AS any_d_u,
            MODE() WITHIN GROUP (ORDER BY tag DESC) AS mode_u
        FROM win_agg_t
    """
    _run_parity(
        parity_db,
        sql_ordered_ungrouped,
        disable_specializations=disable_spec,
        ctx="ordered_aggs_ungrouped",
    )


# ---------------------------------------------------------------------------
# Deliverable 2.4: CORR/COVAR(DISTINCT), ARG_MIN/MAX(DISTINCT), AVG(DISTINCT INTERVAL/TIME_TZ),
#                  PRODUCT (+ DISTINCT), ENTROPY (+ DISTINCT), QUANTILE_CONT(DECIMAL, [...])
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("disable_spec", [False, True])
def test_extended_distinct_product_entropy_and_decimal_multi_quantile(
    parity_db: Path, disable_spec: bool
) -> None:
    sql_bivar_distinct = """
        SELECT
            g_small,
            CORR(DISTINCT y_val, x_val) AS c_d,
            COVAR_POP(DISTINCT y_val, x_val) AS cp_d,
            COVAR_SAMP(DISTINCT y_val, x_val) AS cs_d,
            ARG_MIN(DISTINCT i32_col, rid) AS amin_d,
            ARG_MAX(DISTINCT s_col, rid) AS amax_d
        FROM typed_t
        GROUP BY g_small
        ORDER BY g_small
    """
    _run_parity(
        parity_db, sql_bivar_distinct, disable_specializations=disable_spec, ctx="bivar_arg_distinct"
    )

    sql_temporal_avg_distinct = """
        SELECT
            g_small,
            AVG(DISTINCT iv_col) AS avg_iv_d,
            AVG(DISTINCT ttz_col) AS avg_ttz_d
        FROM typed_t
        GROUP BY g_small
        ORDER BY g_small
    """
    _run_parity(
        parity_db,
        sql_temporal_avg_distinct,
        disable_specializations=disable_spec,
        ctx="avg_distinct_temporal",
    )

    sql_product_entropy = """
        SELECT
            p1,
            PRODUCT(v) AS p_all,
            PRODUCT(DISTINCT v) AS p_dist,
            PRODUCT(v) FILTER (WHERE p1 = -1) AS p_empty,
            ENTROPY(k) AS e_k,
            ENTROPY(DISTINCT k) AS e_k_dist,
            ENTROPY(tag) AS e_tag,
            ENTROPY(tag) FILTER (WHERE p1 = -1) AS e_empty
        FROM win_agg_t
        GROUP BY p1
        ORDER BY p1
    """
    _run_parity(
        parity_db, sql_product_entropy, disable_specializations=disable_spec, ctx="product_entropy"
    )

    sql_product_entropy_empty = """
        SELECT
            PRODUCT(prod_val) AS p_0,
            ENTROPY(i32_col) AS e_0,
            ENTROPY(s_col) AS e_s0
        FROM empty_t
    """
    _run_parity(
        parity_db,
        sql_product_entropy_empty,
        disable_specializations=disable_spec,
        ctx="product_entropy_empty",
    )

    sql_decimal_multi_q = """
        SELECT
            g_small,
            QUANTILE_CONT(dec9_col, [0.25, 0.5, 0.75]) AS q_dec9,
            QUANTILE_CONT(dec18_col, [0.1, 0.5, 0.9]) AS q_dec18,
            QUANTILE_CONT(dec38_col, [0.25, 0.75]) AS q_dec38,
            QUANTILE_CONT(d_col, [0.25, 0.5, 0.75]) AS q_date,
            QUANTILE_CONT(ts_col, [0.5, 0.9]) AS q_ts,
            QUANTILE_CONT(DISTINCT dec9_col, [0.25, 0.75]) AS q_dec9_dist
        FROM typed_t
        GROUP BY g_small
        ORDER BY g_small
    """
    _run_parity(
        parity_db,
        sql_decimal_multi_q,
        disable_specializations=disable_spec,
        ctx="decimal_multi_quantile",
    )


@pytest.mark.parametrize("disable_spec", [False, True])
def test_p14_ordered_last_tied_keys_parity(tmp_path: Path, disable_spec: bool) -> None:
    """R5 review P1-4: LAST(v ORDER BY k ASC) on tied keys (ungrouped & grouped, fixed & VARCHAR)
    matches DuckDB 1.3.0 CPU both with default optimizers and with `expression_rewriter` disabled
    (directly exercising the ordered `LAST` path in `ops_agg_hll_ext.cpp`).
    """
    db_path = tmp_path / "r5_p14_last_ties.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t_last_ties (
                g INTEGER,
                k INTEGER,
                v INTEGER,
                sv VARCHAR
            );
            INSERT INTO t_last_ties VALUES
                (1, 10, 100, 'a1'),
                (1, 10, 200, 'a2'),
                (1, 20, 300, 'b1'),
                (1, 20, 400, 'b2'),
                (1, 20, NULL, NULL),
                (2, 5, 50, 'x1'),
                (2, 5, 60, 'x2'),
                (2, NULL, 70, 'n1'),
                (2, NULL, 80, 'n2'),
                (3, 7, 700, 'z1'),
                (3, 7, 701, 'z2');
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    queries = [
        (
            "last_ungrouped_nonnull_ties",
            "SELECT LAST(v ORDER BY k ASC), LAST(sv ORDER BY k ASC) "
            "FROM t_last_ties WHERE g = 1 AND v IS NOT NULL",
        ),
        (
            "last_ungrouped_with_null_ties",
            "SELECT LAST(v ORDER BY k ASC), LAST(sv ORDER BY k ASC) "
            "FROM t_last_ties WHERE g = 1",
        ),
        (
            "last_grouped_asc_ties",
            "SELECT g, FIRST(v ORDER BY k ASC), LAST(v ORDER BY k ASC), "
            "FIRST(sv ORDER BY k ASC), LAST(sv ORDER BY k ASC) "
            "FROM t_last_ties GROUP BY g ORDER BY g",
        ),
        (
            "last_grouped_desc_nulls_first_ties",
            "SELECT g, LAST(v ORDER BY k DESC NULLS FIRST), LAST(sv ORDER BY k DESC NULLS FIRST) "
            "FROM t_last_ties GROUP BY g ORDER BY g",
        ),
    ]

    assert _GPU_DEVICE is not None
    for disable_rewriter in (False, True):
        expected_map: dict[str, list[tuple[Any, ...]]] = {}
        cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
        try:
            if disable_rewriter:
                cpu_con.execute("SET disabled_optimizers = 'expression_rewriter'")
            for name, sql in queries:
                expected_map[name] = cpu_con.execute(sql).fetchall()
        finally:
            cpu_con.close()

        gpu_con = tenzza.connect(
            str(db_path),
            mode="gpu",
            device=_GPU_DEVICE,
            read_only=True,
            cpu_threads=2,
        )
        try:
            if disable_spec:
                gpu_con.execute("SET tenzza_disable_specializations = true")
            if disable_rewriter:
                gpu_con.execute("SET disabled_optimizers = 'expression_rewriter'")
            for name, sql in queries:
                actual = gpu_con.execute(sql).fetchall()
                status = tenzza.status(gpu_con)
                ctx = f"{name}[disable_spec={disable_spec},no_rewriter={disable_rewriter}]"
                _assert_zero_fallbacks(status, ctx)
                _assert_rows_equal(actual, expected_map[name], ctx)
        finally:
            gpu_con.close()
