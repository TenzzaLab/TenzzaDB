# SPDX-License-Identifier: Apache-2.0
"""Bit-exact signed-zero (-0.0 vs +0.0) and D4 temporal extremes parity suite.

Verifies GPU vs live DuckDB 1.3.0 CPU (`threads=2`) in both default GPU mode and
`TENZZA_DISABLE_SPECIALIZATIONS=1`:
  1. Bit-exact `math.copysign(1.0, v)` signed-zero parity across:
     - Scalar arithmetic (`+`, `-`, `*`, `/`, constant-divisor `/`, unary `-`, `ABS`),
       rounding (`CEIL`, `FLOOR`, `TRUNC`, `ROUND`), modulo (`%`, `mod`, `fmod`),
       casts (`FLOAT <-> DOUBLE`), conditionals (`COALESCE`, `CASE`, `LEAST`, `GREATEST`).
     - `GROUP BY`, `DISTINCT`, `ROLLUP`, `UNION`, `INTERSECT` (`-0.0 == +0.0` merging +
       sign preservation on all-`-0.0` groups).
     - Aggregates (`SUM`, `AVG`, `MIN`, `MAX`, `FIRST`, `LAST`, `ANY_VALUE`, `ARG_MIN`,
       `ARG_MAX`, `MEDIAN`, `QUANTILE_DISC`, `QUANTILE_CONT`, `PRODUCT`) on both
       `DOUBLE` and `FLOAT`, ungrouped and grouped.
     - Window functions (`SUM`, `AVG`, `MIN`, `MAX` OVER `PARTITION BY`, running `ORDER BY`,
       and bounded `ROWS` frames).
  2. D4 temporal runtime error & value parity across:
     - `DATE` / `TIMESTAMP +/-infinity +/- INTERVAL` (days, hours, months+days, reversed
       `INTERVAL + temporal`, and inside `MAX(ts + INTERVAL '1 day') FILTER (WHERE ok)`).
     - Out-of-TIMESTAMP-range extreme finite `DATE`s in `DATE +/- INTERVAL`,
       `DATE_TRUNC` (sub-day vs day+), `DATE_DIFF('millisecond'/'microsecond'/'week')`,
       and `DATE_SUB` (sub-month and month+ units).
     - `DATE_TRUNC('decade'/'century'/'millennium', TIMESTAMPTZ)` across multiple session
       time zones.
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
    reason="Signed-zero and temporal extremes parity suite requires a CUDA or ROCm/HIP GPU",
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


def _fmt_val(v: Any) -> str:
    if isinstance(v, float) and v == 0.0:
        return "-0.0" if math.copysign(1.0, v) < 0.0 else "+0.0"
    return repr(v)


def _values_equal_bit_exact_zero(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, list) and isinstance(ev, list):
        return len(av) == len(ev) and all(
            _values_equal_bit_exact_zero(x, y) for x, y in zip(av, ev)
        )
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        if av == 0.0 and ev == 0.0:
            return math.copysign(1.0, av) == math.copysign(1.0, ev)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime)) and isinstance(
        ev, (datetime.date, datetime.datetime)
    ):
        return type(av) is type(ev) and av == ev
    return av == ev


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]!r}\nexpected={expected[:10]!r}"
    )
    for r_idx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {r_idx} arity mismatch {len(ar)} != {len(er)}"
        for c_idx, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal_bit_exact_zero(av, ev), (
                f"{ctx}: mismatch at row {r_idx} col {c_idx}: "
                f"actual={_fmt_val(av)} ({type(av).__name__}) vs "
                f"expected={_fmt_val(ev)} ({type(ev).__name__})"
            )


def _run_parity_matrix(
    db_path: Path,
    queries: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    require_native: bool = True,
    setup_sql: list[str] | None = None,
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        for stmt in setup_sql or ():
            oracle.execute(stmt)
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(db_path),
            mode="gpu" if require_native else "auto",
            device=device,
            require_native=require_native,
            read_only=True,
        )
        try:
            for stmt in setup_sql or ():
                con.execute(stmt)
            for name, sql in queries:
                actual = con.execute(sql).fetchall()
                ctx = f"disable_spec={disable_spec}/{name}"
                if require_native:
                    _assert_zero_fallbacks(tenzza.status(con), ctx)
                _assert_rows_equal(actual, expected[name], ctx)
        finally:
            con.close()


def _run_error_parity_matrix(
    db_path: Path,
    error_queries: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        for name, sql in error_queries:
            with pytest.raises(duckdb.Error):
                oracle.execute(sql).fetchall()
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            require_native=True,
            read_only=True,
        )
        try:
            for name, sql in error_queries:
                with pytest.raises(duckdb.Error) as exc_info:
                    con.execute(sql).fetchall()
                assert "NATIVE_PLAN_UNAVAILABLE" not in str(exc_info.value), (
                    f"disable_spec={disable_spec}/{name}: unexpected plan rejection: "
                    f"{exc_info.value}"
                )
        finally:
            con.close()


# =============================================================================
# 1. Signed-Zero (-0.0 vs +0.0) Bit-Exact Parity Fixtures & Suites
# =============================================================================


def _build_signed_zero_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE sz_scalar (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                d_neg0 DOUBLE NOT NULL,
                d_pos0 DOUBLE NOT NULL,
                d_half DOUBLE NOT NULL,
                d_small DOUBLE NOT NULL,
                d_one DOUBLE NOT NULL,
                d_mone DOUBLE NOT NULL,
                d_null DOUBLE,
                f_neg0 FLOAT NOT NULL,
                f_pos0 FLOAT NOT NULL,
                f_half FLOAT NOT NULL,
                f_one FLOAT NOT NULL,
                f_mone FLOAT NOT NULL,
                flag BOOLEAN NOT NULL
            );
            INSERT INTO sz_scalar
            SELECT
                i::INTEGER AS id,
                (i % 4)::INTEGER AS grp,
                (-0.0)::DOUBLE AS d_neg0,
                (0.0)::DOUBLE AS d_pos0,
                (-0.5)::DOUBLE AS d_half,
                (-0.2)::DOUBLE AS d_small,
                (1.0)::DOUBLE AS d_one,
                (-1.0)::DOUBLE AS d_mone,
                CASE WHEN i % 2 = 0 THEN NULL::DOUBLE ELSE (-0.0)::DOUBLE END AS d_null,
                (-0.0)::FLOAT AS f_neg0,
                (0.0)::FLOAT AS f_pos0,
                (-0.5)::FLOAT AS f_half,
                (1.0)::FLOAT AS f_one,
                (-1.0)::FLOAT AS f_mone,
                (i % 2 = 0) AS flag
            FROM range(0, 64) t(i);

            CREATE TABLE sz_all_neg0 (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                d DOUBLE NOT NULL,
                f FLOAT NOT NULL
            );
            INSERT INTO sz_all_neg0
            SELECT
                i::INTEGER AS id,
                (i % 3)::INTEGER AS grp,
                (-0.0)::DOUBLE AS d,
                (-0.0)::FLOAT AS f
            FROM range(0, 48) t(i);

            CREATE TABLE sz_all_pos0 (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                d DOUBLE NOT NULL,
                f FLOAT NOT NULL
            );
            INSERT INTO sz_all_pos0
            SELECT
                i::INTEGER AS id,
                (i % 3)::INTEGER AS grp,
                (0.0)::DOUBLE AS d,
                (0.0)::FLOAT AS f
            FROM range(0, 48) t(i);

            CREATE TABLE sz_mixed_zero (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                d DOUBLE NOT NULL,
                f FLOAT NOT NULL
            );
            INSERT INTO sz_mixed_zero
            SELECT
                i::INTEGER AS id,
                (i % 2)::INTEGER AS grp,
                CASE WHEN i % 2 = 0 THEN (-0.0)::DOUBLE ELSE (0.0)::DOUBLE END AS d,
                CASE WHEN i % 2 = 0 THEN (-0.0)::FLOAT ELSE (0.0)::FLOAT END AS f
            FROM range(0, 40) t(i);

            CREATE TABLE sz_agg_mix (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                d_lo DOUBLE NOT NULL,
                d_hi DOUBLE NOT NULL,
                d_prod_neg DOUBLE NOT NULL,
                d_prod_pos DOUBLE NOT NULL,
                f_lo FLOAT NOT NULL,
                f_hi FLOAT NOT NULL
            );
            INSERT INTO sz_agg_mix VALUES
                (1, 0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0),
                (2, 0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0),
                (3, 1, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0),
                (4, 1,  2.0, -2.0,  1.0, -1.0,  2.0, -2.0),
                (5, 2, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0);

            CREATE TABLE sz_quant_shapes (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                d DOUBLE NOT NULL,
                f FLOAT NOT NULL
            );
            INSERT INTO sz_quant_shapes VALUES
                (1, 0, -0.0, -0.0),
                (2, 1, -0.0, -0.0),
                (3, 1, -0.0, -0.0),
                (4, 2, -0.0, -0.0),
                (5, 2, -0.0, -0.0),
                (6, 2, -0.0, -0.0),
                (7, 3, -0.0, -0.0),
                (8, 3,  0.0,  0.0);

            CREATE TABLE sz_join_build AS
            SELECT
                i::INTEGER AS k,
                (i % 4)::INTEGER AS grp,
                CASE WHEN i % 4 = 0 THEN -(0.0::DOUBLE)
                     WHEN i % 4 = 1 THEN -(0.0::DOUBLE)
                     WHEN i % 4 = 2 THEN (-1.0)::DOUBLE
                     ELSE 1.0::DOUBLE END AS bd,
                CASE WHEN i % 4 = 0 THEN -(0.0::FLOAT)
                     WHEN i % 4 = 1 THEN -(0.0::FLOAT)
                     WHEN i % 4 = 2 THEN (-1.0)::FLOAT
                     ELSE 1.0::FLOAT END AS bf
            FROM range(0, 64) t(i);

            CREATE TABLE sz_join_probe AS
            SELECT
                (i % 64)::INTEGER AS k,
                (i % 4)::INTEGER AS grp,
                CASE WHEN (i % 4) IN (0, 1) THEN -(0.0::DOUBLE)
                     WHEN (i % 4) = 2 THEN CASE WHEN i % 8 = 2 THEN -(0.0::DOUBLE) ELSE (-2.0)::DOUBLE END
                     ELSE CASE WHEN i % 8 = 3 THEN -(0.0::DOUBLE) ELSE 2.0::DOUBLE END END AS pd,
                CASE WHEN (i % 4) IN (0, 1) THEN -(0.0::FLOAT)
                     WHEN (i % 4) = 2 THEN CASE WHEN i % 8 = 2 THEN -(0.0::FLOAT) ELSE (-2.0)::FLOAT END
                     ELSE CASE WHEN i % 8 = 3 THEN -(0.0::FLOAT) ELSE 2.0::FLOAT END END AS pf
            FROM range(0, 512) t(i);

            -- 100 groups x (599 or 600) rows = 59,950 rows (>= out_groups * 512) to exercise
            -- TryEvalGroupedQuantilesDirect64Sort (65..65535 groups) bit-exact -0.0 parity
            -- on both odd-count (groups 0..49) and even-count (groups 50..99) partitions!
            CREATE TABLE sz_quant_100g AS
            SELECT
                (i % 100)::INTEGER AS grp,
                CASE WHEN (i % 100) < 60 THEN -(0.0::DOUBLE)
                     WHEN (i % 100) < 80 THEN CASE WHEN (i / 100) < 300 THEN -(0.0::DOUBLE) ELSE 1.0::DOUBLE END
                     ELSE CASE WHEN (i / 100) < 300 THEN (-1.0)::DOUBLE ELSE -(0.0::DOUBLE) END END AS d,
                CASE WHEN (i % 100) < 60 THEN -(0.0::FLOAT)
                     WHEN (i % 100) < 80 THEN CASE WHEN (i / 100) < 300 THEN -(0.0::FLOAT) ELSE 1.0::FLOAT END
                     ELSE CASE WHEN (i / 100) < 300 THEN (-1.0)::FLOAT ELSE -(0.0::FLOAT) END END AS f
            FROM range(50, 60000) t(i);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def test_signed_zero_scalar_ops_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "sz_scalar.duckdb"
    _build_signed_zero_db(db_path)

    queries = [
        (
            "d64_arith_sub_add_mul_div",
            """
            SELECT id,
                   d_neg0 - d_pos0,
                   d_neg0 + d_neg0,
                   d_neg0 + d_pos0,
                   d_neg0 * d_one,
                   d_pos0 * d_mone,
                   d_neg0 * d_mone,
                   d_neg0 / d_one,
                   d_pos0 / d_mone,
                   d_neg0 / d_mone,
                   d_neg0 / 2.0,
                   d_pos0 / (-2.0)
            FROM sz_scalar ORDER BY id
            """,
        ),
        (
            "f32_arith_div_neg_abs",
            """
            SELECT id,
                   f_neg0 - f_pos0,
                   f_neg0 * f_one,
                   f_pos0 * f_mone,
                   f_neg0 / f_one,
                   f_pos0 / f_mone,
                   f_neg0 / f_mone,
                   -f_pos0,
                   ABS(f_neg0),
                   CAST(f_neg0 AS DOUBLE),
                   CAST(d_neg0 AS FLOAT)
            FROM sz_scalar ORDER BY id
            """,
        ),
        (
            "rounding_unary_and_modulo",
            """
            SELECT id,
                   -d_pos0,
                   ABS(d_neg0),
                   CEIL(d_half),
                   FLOOR(d_neg0),
                   TRUNC(d_half),
                   ROUND(d_small),
                   CEIL(f_half),
                   FLOOR(f_neg0),
                   TRUNC(f_half),
                   fmod(d_neg0, d_one),
                   fmod(f_neg0, f_one),
                   d_neg0 % d_one,
                   mod(d_neg0, d_one),
                   f_neg0 % f_one
            FROM sz_scalar ORDER BY id
            """,
        ),
        (
            "conditionals_least_greatest_coalesce_case",
            """
            SELECT id,
                   COALESCE(d_null, d_neg0),
                   CASE WHEN flag THEN d_neg0 ELSE d_one END,
                   CASE WHEN flag THEN f_neg0 ELSE f_one END,
                   LEAST(d_neg0, d_pos0),
                   LEAST(d_pos0, d_neg0),
                   GREATEST(d_neg0, d_pos0),
                   GREATEST(d_pos0, d_neg0),
                   LEAST(d_neg0, d_one),
                   GREATEST(d_mone, d_neg0),
                   LEAST(f_neg0, f_pos0),
                   LEAST(f_pos0, f_neg0),
                   GREATEST(f_neg0, f_pos0),
                   GREATEST(f_pos0, f_neg0)
            FROM sz_scalar ORDER BY id
            """,
        ),
    ]
    _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)


def test_signed_zero_groupby_distinct_rollup_setops_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "sz_groups.duckdb"
    _build_signed_zero_db(db_path)

    queries = [
        ("groupby_all_neg0_f64", "SELECT d, COUNT(*) FROM sz_all_neg0 GROUP BY d"),
        ("groupby_all_neg0_f32", "SELECT f, COUNT(*) FROM sz_all_neg0 GROUP BY f"),
        (
            "groupby_all_neg0_two_keys",
            "SELECT grp, d, f, COUNT(*) FROM sz_all_neg0 GROUP BY grp, d, f ORDER BY grp",
        ),
        (
            "groupby_mixed_zero_merges_f64",
            "SELECT COUNT(*) FROM (SELECT d, COUNT(*) AS c FROM sz_mixed_zero GROUP BY d)",
        ),
        (
            "groupby_mixed_zero_merges_f32",
            "SELECT COUNT(*) FROM (SELECT f, COUNT(*) AS c FROM sz_mixed_zero GROUP BY f)",
        ),
        ("distinct_all_neg0_f64", "SELECT DISTINCT d FROM sz_all_neg0"),
        ("distinct_all_neg0_f32", "SELECT DISTINCT f FROM sz_all_neg0"),
        (
            "distinct_mixed_zero_merges",
            "SELECT COUNT(*) FROM (SELECT DISTINCT d FROM sz_mixed_zero)",
        ),
        (
            "rollup_all_neg0_f64",
            """
            SELECT grp, d, COUNT(*)
            FROM sz_all_neg0
            GROUP BY ROLLUP(grp, d)
            ORDER BY grp NULLS LAST, d NULLS LAST
            """,
        ),
        (
            "union_all_neg0_f64",
            "SELECT d FROM sz_all_neg0 UNION SELECT d FROM sz_all_neg0",
        ),
        (
            "union_all_neg0_f32",
            "SELECT f FROM sz_all_neg0 UNION SELECT f FROM sz_all_neg0",
        ),
        (
            "intersect_all_neg0_f64",
            "SELECT d FROM sz_all_neg0 INTERSECT SELECT d FROM sz_all_neg0",
        ),
        (
            "intersect_all_neg0_f32",
            "SELECT f FROM sz_all_neg0 INTERSECT SELECT f FROM sz_all_neg0",
        ),
        (
            "union_neg0_pos0_merges",
            "SELECT COUNT(*) FROM (SELECT d FROM sz_all_neg0 UNION SELECT d FROM sz_all_pos0)",
        ),
        (
            "intersect_neg0_pos0_merges",
            "SELECT COUNT(*) FROM (SELECT d FROM sz_all_neg0 INTERSECT SELECT d FROM sz_all_pos0)",
        ),
    ]
    _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)


def test_signed_zero_aggregates_and_quantiles_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "sz_aggs.duckdb"
    _build_signed_zero_db(db_path)

    queries = [
        (
            "ungrouped_sum_avg_min_max_f64_f32",
            """
            SELECT SUM(d), AVG(d), MIN(d), MAX(d),
                   SUM(f), AVG(f), MIN(f), MAX(f)
            FROM sz_all_neg0
            """,
        ),
        (
            "grouped_sum_avg_min_max_f64_f32",
            """
            SELECT grp,
                   SUM(d), AVG(d), MIN(d), MAX(d),
                   SUM(f), AVG(f), MIN(f), MAX(f)
            FROM sz_all_neg0
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "grouped_minmax_with_nonzero",
            """
            SELECT grp,
                   MIN(d_lo), MAX(d_hi),
                   MIN(f_lo), MAX(f_hi),
                   PRODUCT(d_prod_neg), PRODUCT(d_prod_pos)
            FROM sz_agg_mix
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "first_last_any_argmin_argmax_ungrouped",
            """
            SELECT FIRST(d), LAST(d), ANY_VALUE(d),
                   ARG_MIN(d, id), ARG_MAX(d, id),
                   FIRST(f), LAST(f), ANY_VALUE(f),
                   ARG_MIN(f, id), ARG_MAX(f, id)
            FROM sz_all_neg0
            """,
        ),
        (
            "first_last_any_argmin_argmax_grouped",
            """
            SELECT grp,
                   FIRST(d), LAST(d), ANY_VALUE(d),
                   ARG_MIN(d, id), ARG_MAX(d, id),
                   FIRST(f), LAST(f), ANY_VALUE(f),
                   ARG_MIN(f, id), ARG_MAX(f, id)
            FROM sz_all_neg0
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "ungrouped_median_quantiles_f64_f32",
            """
            SELECT MEDIAN(d), QUANTILE_DISC(d, 0.5), QUANTILE_CONT(d, 0.5),
                   MEDIAN(f), QUANTILE_DISC(f, 0.5), QUANTILE_CONT(f, 0.5)
            FROM sz_all_neg0
            """,
        ),
        (
            "grouped_median_quantiles_shapes",
            """
            SELECT grp,
                   MEDIAN(d), QUANTILE_DISC(d, 0.5), QUANTILE_CONT(d, 0.5),
                   QUANTILE_CONT(d, 0.25),
                   MEDIAN(f), QUANTILE_DISC(f, 0.5), QUANTILE_CONT(f, 0.5),
                   QUANTILE_CONT(f, 0.0), QUANTILE_CONT(f, 1.0)
            FROM sz_quant_shapes
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "ungrouped_product_neg0",
            """
            SELECT PRODUCT(d_prod_neg), PRODUCT(d_prod_pos)
            FROM sz_agg_mix
            WHERE grp = 0
            """,
        ),
        (
            "fused_join_agg_minmax_neg0_ungrouped_and_grouped",
            """
            SELECT b.grp,
                   MIN(p.pd), MAX(p.pd), MIN(b.bd), MAX(b.bd),
                   MIN(p.pf), MAX(p.pf), MIN(b.bf), MAX(b.bf)
            FROM sz_join_probe p
            JOIN sz_join_build b ON p.k = b.k
            GROUP BY b.grp
            ORDER BY b.grp
            """,
        ),
        (
            "fused_join_agg_minmax_neg0_ungrouped_only_neg0",
            """
            SELECT MIN(p.pd), MAX(p.pd), MIN(b.bd), MAX(b.bd),
                   MIN(p.pf), MAX(p.pf), MIN(b.bf), MAX(b.bf)
            FROM sz_join_probe p
            JOIN sz_join_build b ON p.k = b.k
            WHERE b.grp = 0
            """,
        ),
        (
            "grouped_100g_direct64_median_quantile_neg0",
            """
            SELECT grp,
                   MEDIAN(d), QUANTILE_DISC(d, 0.5), QUANTILE_CONT(d, 0.5),
                   QUANTILE_DISC(d, 0.25), QUANTILE_CONT(d, 0.25),
                   MEDIAN(f), QUANTILE_DISC(f, 0.5), QUANTILE_CONT(f, 0.5)
            FROM sz_quant_100g
            GROUP BY grp
            ORDER BY grp
            """,
        ),
    ]
    _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)


def test_signed_zero_window_functions_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "sz_win.duckdb"
    _build_signed_zero_db(db_path)

    queries = [
        (
            "win_partition_unordered_sum_avg_min_max",
            """
            SELECT id,
                   SUM(d) OVER (PARTITION BY grp),
                   AVG(d) OVER (PARTITION BY grp),
                   MIN(d) OVER (PARTITION BY grp),
                   MAX(d) OVER (PARTITION BY grp),
                   SUM(f) OVER (PARTITION BY grp),
                   AVG(f) OVER (PARTITION BY grp),
                   MIN(f) OVER (PARTITION BY grp),
                   MAX(f) OVER (PARTITION BY grp)
            FROM sz_all_neg0
            ORDER BY id
            """,
        ),
        (
            "win_running_order_by_sum_avg_min_max",
            """
            SELECT id,
                   SUM(d) OVER (PARTITION BY grp ORDER BY id),
                   AVG(d) OVER (PARTITION BY grp ORDER BY id),
                   MIN(d) OVER (PARTITION BY grp ORDER BY id),
                   MAX(d) OVER (PARTITION BY grp ORDER BY id),
                   SUM(f) OVER (PARTITION BY grp ORDER BY id),
                   AVG(f) OVER (PARTITION BY grp ORDER BY id),
                   MIN(f) OVER (PARTITION BY grp ORDER BY id),
                   MAX(f) OVER (PARTITION BY grp ORDER BY id)
            FROM sz_all_neg0
            ORDER BY id
            """,
        ),
        (
            "win_bounded_rows_sum_avg_min_max",
            """
            SELECT id,
                   SUM(d) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW),
                   AVG(d) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW),
                   MIN(d) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW),
                   MAX(d) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW),
                   SUM(f) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING),
                   AVG(f) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING),
                   MIN(f) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING),
                   MAX(f) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING)
            FROM sz_all_neg0
            ORDER BY id
            """,
        ),
        (
            "win_partition_by_mixed_zero_merges",
            """
            SELECT id,
                   COUNT(*) OVER (PARTITION BY d),
                   SUM(d) OVER (PARTITION BY d),
                   AVG(d) OVER (PARTITION BY d)
            FROM sz_mixed_zero
            ORDER BY id
            """,
        ),
    ]
    _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)


# =============================================================================
# 2. D4 Temporal Extremes & Runtime Error Parity Fixtures & Suites
# =============================================================================


def _build_temporal_extremes_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t_inf (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                ok BOOLEAN NOT NULL,
                d DATE,
                ts TIMESTAMP
            );
            INSERT INTO t_inf VALUES
                (1, 0, true,  DATE '2024-03-15', TIMESTAMP '2024-03-15 12:34:56'),
                (2, 0, false, DATE 'infinity',   TIMESTAMP 'infinity'),
                (3, 0, false, DATE '-infinity',  TIMESTAMP '-infinity'),
                (4, 1, true,  DATE 'infinity',   TIMESTAMP 'infinity'),
                (5, 1, true,  DATE '-infinity',  TIMESTAMP '-infinity'),
                (6, 1, true,  NULL,              NULL),
                (7, 2, true,  DATE '2020-02-29', TIMESTAMP '2020-02-29 23:59:59.500000');

            CREATE TABLE t_extreme_dates (
                id INTEGER NOT NULL,
                d1 DATE,
                d2 DATE
            );
            INSERT INTO t_extreme_dates VALUES
                (1, DATE '5877641-06-25 (BC)', DATE '5881580-07-10'),
                (2, DATE '5881580-07-10',      DATE '5877641-06-25 (BC)'),
                (3, DATE '294247-01-11',       DATE '294247-01-12'),
                (4, DATE '290309-12-21 (BC)', DATE '290309-12-22 (BC)');

            CREATE TABLE t_boundary_dates (
                id INTEGER NOT NULL,
                d1 DATE,
                d2 DATE
            );
            INSERT INTO t_boundary_dates VALUES
                (1, DATE '290309-12-22 (BC)', DATE '294247-01-10'),
                (2, DATE '294247-01-10',       DATE '290309-12-22 (BC)'),
                (3, DATE 'infinity',           DATE '294247-01-11'),
                (4, DATE '-infinity',          DATE '5881580-07-10'),
                (5, DATE '2024-01-15',         DATE '2025-07-20'),
                (6, NULL,                      DATE '2024-01-15');

            CREATE TABLE t_tstz_inrange (
                id INTEGER NOT NULL,
                tz TIMESTAMPTZ
            );
            INSERT INTO t_tstz_inrange VALUES
                (1, TIMESTAMPTZ '1999-12-31 23:30:00+00'),
                (2, TIMESTAMPTZ '2000-01-01 00:00:00+00'),
                (3, TIMESTAMPTZ '2020-01-01 00:00:00+00'),
                (4, TIMESTAMPTZ '2024-03-15 12:34:56.789000+00'),
                (5, TIMESTAMPTZ '2035-07-04 04:15:00+00'),
                (6, NULL);

            CREATE TABLE t_tstz_with_inf (
                id INTEGER NOT NULL,
                tz TIMESTAMPTZ
            );
            INSERT INTO t_tstz_with_inf VALUES
                (1, TIMESTAMPTZ '1999-12-31 23:30:00+00'),
                (2, TIMESTAMPTZ '2024-03-15 12:34:56+00'),
                (3, TIMESTAMPTZ 'infinity'),
                (4, TIMESTAMPTZ '-infinity'),
                (5, NULL);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def test_temporal_infinity_intervals_and_filter_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "t_inf.duckdb"
    _build_temporal_extremes_db(db_path)

    queries = [
        (
            "date_inf_plus_minus_intervals",
            """
            SELECT id,
                   d + INTERVAL '1 day',
                   d - INTERVAL '1 day',
                   d + INTERVAL '3 hours',
                   d - INTERVAL '3 hours',
                   d + INTERVAL '1 month 2 days',
                   d - INTERVAL '1 month 2 days',
                   INTERVAL '2 days' + d
            FROM t_inf ORDER BY id
            """,
        ),
        (
            "ts_inf_plus_minus_intervals",
            """
            SELECT id,
                   ts + INTERVAL '1 day',
                   ts - INTERVAL '1 day',
                   ts + INTERVAL '5 hours',
                   ts - INTERVAL '5 hours',
                   ts + INTERVAL '1 month 2 days 3 hours',
                   ts - INTERVAL '1 month 2 days 3 hours',
                   INTERVAL '1 day' + ts
            FROM t_inf ORDER BY id
            """,
        ),
        (
            "agg_filter_over_ts_plus_interval_with_inf",
            """
            SELECT grp,
                   MAX(ts + INTERVAL '1 day') FILTER (WHERE ok),
                   MIN(d + INTERVAL '1 day') FILTER (WHERE ok),
                   COUNT(*) FILTER (WHERE ok)
            FROM t_inf
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "agg_tiny_alu_aux_u8_temporal_inf_and_date_diff_microsecond",
            """
            SELECT grp,
                   MIN(ts + INTERVAL '1 day'),
                   MAX(ts - INTERVAL '1 day'),
                   MIN(d + INTERVAL '1 day'),
                   MAX(d - INTERVAL '1 day')
            FROM t_inf
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "agg_tiny_alu_date_diff_microsecond_grouped",
            """
            SELECT (id % 2) AS k,
                   MIN(DATE_DIFF('microsecond', d1, d2)),
                   MAX(DATE_DIFF('microsecond', d1, d2)),
                   SUM(DATE_DIFF('microsecond', d1, d2))
            FROM t_boundary_dates
            WHERE isfinite(d1) AND isfinite(d2)
            GROUP BY (id % 2)
            ORDER BY k
            """,
        ),
        (
            "date_trunc_inf_subday_and_extreme_day_plus",
            """
            SELECT id,
                   DATE_TRUNC('hour', d),
                   DATE_TRUNC('minute', d),
                   DATE_TRUNC('second', d),
                   DATE_TRUNC('millisecond', d),
                   DATE_TRUNC('microsecond', d)
            FROM t_inf ORDER BY id
            """,
        ),
        (
            "date_trunc_day_year_decade_on_extreme_dates",
            """
            SELECT id,
                   DATE_TRUNC('day', d1),
                   DATE_TRUNC('year', d1),
                   DATE_TRUNC('decade', d1)
            FROM t_extreme_dates ORDER BY id
            """,
        ),
        (
            "date_diff_week_extreme_dates",
            """
            SELECT id,
                   DATE_DIFF('week', d1, d2),
                   DATE_DIFF('day', d1, d2)
            FROM t_extreme_dates ORDER BY id
            """,
        ),
        (
            "boundary_dates_in_range_and_inf",
            """
            SELECT id,
                   d1 + INTERVAL '0 days',
                   DATE_DIFF('millisecond', d1, d2),
                   DATE_DIFF('microsecond', d1, d2),
                   DATE_SUB('month', d1, d2),
                   DATE_SUB('quarter', d1, d2),
                   DATE_SUB('year', d1, d2),
                   DATE_SUB('decade', d1, d2),
                   DATE_SUB('century', d1, d2),
                   DATE_SUB('millennium', d1, d2)
            FROM t_boundary_dates ORDER BY id
            """,
        ),
    ]
    _run_parity_matrix(db_path, queries, monkeypatch, require_native=True)


def test_temporal_extreme_date_runtime_error_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "t_err.duckdb"
    _build_temporal_extremes_db(db_path)

    error_queries = [
        (
            "extreme_date_plus_1_day",
            "SELECT d1 + INTERVAL '1 day' FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "extreme_date_plus_1_hour",
            "SELECT d1 + INTERVAL '1 hour' FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "extreme_date_minus_1_month_1_hour",
            "SELECT d1 - INTERVAL '1 month 1 hour' FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "extreme_date_plus_0_days",
            "SELECT d1 + INTERVAL '0 days' FROM t_extreme_dates WHERE id = 1",
        ),
        (
            "extreme_neg_date_plus_0_days",
            "SELECT d1 + INTERVAL '0 days' FROM t_extreme_dates WHERE id = 4",
        ),
        (
            "date_trunc_hour_extreme_date",
            "SELECT DATE_TRUNC('hour', d1) FROM t_extreme_dates WHERE id = 1",
        ),
        (
            "date_trunc_minute_extreme_date",
            "SELECT DATE_TRUNC('minute', d1) FROM t_extreme_dates WHERE id = 1",
        ),
        (
            "date_trunc_second_extreme_date",
            "SELECT DATE_TRUNC('second', d1) FROM t_extreme_dates WHERE id = 1",
        ),
        (
            "date_trunc_millisecond_extreme_date",
            "SELECT DATE_TRUNC('millisecond', d1) FROM t_extreme_dates WHERE id = 1",
        ),
        (
            "date_trunc_microsecond_extreme_date",
            "SELECT DATE_TRUNC('microsecond', d1) FROM t_extreme_dates WHERE id = 1",
        ),
        (
            "date_diff_millisecond_extreme_date",
            "SELECT DATE_DIFF('millisecond', d1, d2) FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "date_diff_microsecond_extreme_date",
            "SELECT DATE_DIFF('microsecond', d1, d2) FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "date_sub_year_extreme_date",
            "SELECT DATE_SUB('year', d1, d2) FROM t_extreme_dates WHERE id = 1",
        ),
        (
            "date_sub_quarter_extreme_date",
            "SELECT DATE_SUB('quarter', d1, d2) FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "date_sub_month_extreme_date",
            "SELECT DATE_SUB('month', d1, d2) FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "date_sub_decade_extreme_date",
            "SELECT DATE_SUB('decade', d1, d2) FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "date_sub_century_extreme_date",
            "SELECT DATE_SUB('century', d1, d2) FROM t_extreme_dates WHERE id = 3",
        ),
        (
            "date_sub_millennium_extreme_date",
            "SELECT DATE_SUB('millennium', d1, d2) FROM t_extreme_dates WHERE id = 3",
        ),
    ]
    _run_error_parity_matrix(db_path, error_queries, monkeypatch)


@pytest.mark.parametrize(
    "tz_name",
    ["UTC", "America/New_York", "Asia/Shanghai", "Pacific/Kiritimati"],
)
def test_date_trunc_multi_year_timestamptz_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tz_name: str
) -> None:
    db_path = tmp_path / f"t_tstz_{tz_name.replace('/', '_')}.duckdb"
    _build_temporal_extremes_db(db_path)

    inrange_queries = [
        (
            f"decade_century_millennium_inrange_{tz_name}",
            """
            SELECT id,
                   DATE_TRUNC('decade', tz),
                   DATE_TRUNC('century', tz),
                   DATE_TRUNC('millennium', tz)
            FROM t_tstz_inrange
            WHERE id >= 2
            ORDER BY id
            """,
        ),
    ]
    _run_parity_matrix(
        db_path,
        inrange_queries,
        monkeypatch,
        require_native=True,
        setup_sql=[f"SET TimeZone = '{tz_name}'"],
    )

    edge_queries = [
        (
            f"decade_century_millennium_edges_{tz_name}",
            """
            SELECT id,
                   DATE_TRUNC('decade', tz),
                   DATE_TRUNC('century', tz),
                   DATE_TRUNC('millennium', tz)
            FROM t_tstz_with_inf
            ORDER BY id
            """,
        ),
    ]
    _run_parity_matrix(
        db_path,
        edge_queries,
        monkeypatch,
        require_native=False,
        setup_sql=[f"SET TimeZone = '{tz_name}'"],
    )
