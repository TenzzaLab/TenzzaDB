# SPDX-License-Identifier: Apache-2.0
"""GPU parity, decline, throw-safety, and low-NDV/skew tests for universal GroupCap LIMIT."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import Any

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


def _detect_gpu() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    return detect_gpu_device()


def _vals_equal(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    return av == ev


def _assert_row_equal(ar: tuple[Any, ...], er: tuple[Any, ...], ctx: str) -> None:
    assert len(ar) == len(er), f"{ctx}: arity {len(ar)} != {len(er)}"
    for col, (av, ev) in enumerate(zip(ar, er)):
        assert _vals_equal(av, ev), f"{ctx}: col {col}: got {av!r}, expected {ev!r}"


def _assert_native_clean(
    con: duckdb.DuckDBPyConnection, ctx: str, forbid_join_variant: bool = False
) -> None:
    st = tenzza.status(con)
    assert st.get("selected_engine") == "tenzza", (ctx, st)
    assert st.get("support_code") == "SUPPORTED", (ctx, st)
    assert int(st.get("cpu_fallback_executions", 0)) == 0, (ctx, st)
    msg = str(st.get("support_message") or "")
    assert not re.search(r"host_scalar_rows=[1-9]", msg), (ctx, st)
    if forbid_join_variant:
        pv = str(st.get("physical_variant") or "")
        of = str(st.get("operator_family") or "")
        assert not pv.startswith("join."), (ctx, st)
        assert "join" not in of.lower(), (ctx, st)


def _canon_key(vals: tuple[Any, ...]) -> tuple[Any, ...]:
    out: list[Any] = []
    for v in vals:
        if isinstance(v, float):
            if math.isnan(v):
                out.append(("__NAN__",))
            elif v == 0.0:
                out.append(0.0)
            else:
                out.append(v)
        else:
            out.append(v)
    return tuple(out)


def _query_mem_stats(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    rows = con.execute("SELECT * FROM tenzza_memory_stats()").fetchall()
    cols = [d[0] for d in con.description]
    assert rows, "tenzza_memory_stats() returned no rows"
    return {c: int(v) for c, v in zip(cols, rows[0]) if isinstance(v, (int, float))}


def _assert_zero_leaks_and_evictions(
    con: duckdb.DuckDBPyConnection, baseline_evictions: int, ctx: str
) -> None:
    ms = _query_mem_stats(con)
    assert ms.get("query_live_bytes", 0) == 0, (ctx, ms)
    evict_key = "evictions" if "evictions" in ms else "store_evictions"
    if evict_key in ms:
        assert ms[evict_key] == baseline_evictions, (ctx, ms)


def _assert_unordered_group_subset(
    got: list[tuple[Any, ...]],
    oracle_rows: list[tuple[Any, ...]],
    key_cols: int,
    limit: int,
    offset: int,
    ctx: str,
) -> None:
    expected_len = min(limit, max(0, len(oracle_rows) - offset))
    assert len(got) == expected_len, f"{ctx}: got {len(got)} rows, expected {expected_len}"
    oracle_map = {_canon_key(row[:key_cols]): row for row in oracle_rows}
    seen: set[tuple[Any, ...]] = set()
    for row in got:
        k = _canon_key(row[:key_cols])
        assert k in oracle_map, f"{ctx}: unexpected group key {k!r}"
        assert k not in seen, f"{ctx}: duplicate group key {k!r}"
        seen.add(k)
        _assert_row_equal(row, oracle_map[k], f"{ctx}/key={k!r}")


_MAIN_SETUP_SQL = """
CREATE TABLE gc_big AS
SELECT
    i::INTEGER AS id,
    CASE WHEN i % 1000 = 0 THEN NULL ELSE (i % 5000)::INTEGER END AS k_int,
    CASE WHEN i % 1000 = 1 THEN NULL ELSE 'tag_' || ((i % 2500)::VARCHAR) END AS k_str,
    CASE WHEN i % 700 = 0 THEN NULL ELSE (i % 50)::INTEGER END AS k_small,
    (i % 17)::INTEGER AS v_i32,
    ((i % 101) - 50)::BIGINT AS v_i64,
    (i % 31)::INTEGER AS d_val,
    (i % 3 <> 0) AS keep_flag,
    CASE WHEN i = 449999 THEN 'not_an_int' ELSE ((i % 97)::VARCHAR) END AS bad_txt,
    CASE WHEN i = 449999 THEN (-2147483648)::INTEGER ELSE ((i % 97)::INTEGER) END AS min_i32,
    CASE WHEN i = 449999 THEN (-2147483648)::INTEGER ELSE (i % 5000)::INTEGER END AS k_ovf,
    CASE WHEN i >= 449997 THEN 999999 ELSE (i % 100)::INTEGER END AS k_late,
    CASE WHEN i >= 449998 THEN 170141183460469231731687303715884105727::HUGEINT ELSE 1::HUGEINT END AS h_ovf,
    CASE
        WHEN i = 449997 THEN 1e308::DOUBLE
        WHEN i = 449998 THEN -1e308::DOUBLE
        WHEN i = 449999 THEN 1e308::DOUBLE
        ELSE (i % 17)::DOUBLE
    END AS d_skew
FROM range(450000) AS t(i);

CREATE TABLE gc_low_ndv AS
SELECT
    i::INTEGER AS id,
    (i % 5)::INTEGER AS g5,
    'g_' || ((i % 5)::VARCHAR) AS gs5,
    (i % 19)::BIGINT AS v
FROM range(300000) AS t(i);

CREATE TABLE gc_float AS
SELECT
    CASE
        WHEN i % 500 = 0 THEN NULL::DOUBLE
        WHEN i % 500 = 1 THEN 'NaN'::DOUBLE
        WHEN i % 500 = 2 THEN (-0.0)::DOUBLE
        WHEN i % 500 = 3 THEN (0.0)::DOUBLE
        ELSE ((i % 4000)::DOUBLE * 0.25)
    END AS f_key,
    CASE
        WHEN i % 600 = 0 THEN NULL
        ELSE 'fv_' || ((i % 1200)::VARCHAR)
    END AS f_str,
    CASE
        WHEN i % 500 = 0 THEN NULL::FLOAT
        WHEN i % 500 = 1 THEN 'NaN'::FLOAT
        WHEN i % 500 = 2 THEN (-0.0)::FLOAT
        WHEN i % 500 = 3 THEN (0.0)::FLOAT
        ELSE ((i % 4000)::FLOAT * 0.25)
    END AS f32_key,
    ((i % 37) - 18)::BIGINT AS f_val
FROM range(300000) AS t(i);
"""


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize("morsel_rows", [0, 65536])
def test_group_cap_distinct_and_agg_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    morsel_rows: int,
) -> None:
    """Verify Zero-Agg DISTINCT and With-Agg GroupCap parity across DS=0/1 and WholeResident/Streaming."""
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "group_cap_main.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_MAIN_SETUP_SQL)

    # (name, lim_sql, full_oracle_sql, key_cols, limit, offset)
    unordered_cases = [
        # Zero-aggregate DISTINCT & key-only GROUP BY
        (
            "distinct_single_null_limit",
            "SELECT DISTINCT k_int FROM gc_big LIMIT 15",
            "SELECT DISTINCT k_int FROM gc_big",
            1, 15, 0,
        ),
        (
            "distinct_multi_null_offset",
            "SELECT DISTINCT k_int, k_str FROM gc_big LIMIT 12 OFFSET 5",
            "SELECT DISTINCT k_int, k_str FROM gc_big",
            2, 12, 5,
        ),
        (
            "distinct_offset_ge_ndv",
            "SELECT DISTINCT g5 FROM gc_low_ndv LIMIT 10 OFFSET 5",
            "SELECT DISTINCT g5 FROM gc_low_ndv",
            1, 10, 5,
        ),
        (
            "distinct_ndv_lt_cap",
            "SELECT DISTINCT g5, gs5 FROM gc_low_ndv LIMIT 10 OFFSET 2",
            "SELECT DISTINCT g5, gs5 FROM gc_low_ndv",
            2, 10, 2,
        ),
        (
            "distinct_proj_above",
            "SELECT COALESCE(k_str, 'N/A') AS s, CAST(COALESCE(k_int, -1) AS BIGINT) AS k "
            "FROM (SELECT DISTINCT k_int, k_str FROM gc_big) sub LIMIT 10 OFFSET 3",
            "SELECT COALESCE(k_str, 'N/A') AS s, CAST(COALESCE(k_int, -1) AS BIGINT) AS k "
            "FROM (SELECT DISTINCT k_int, k_str FROM gc_big) sub",
            2, 10, 3,
        ),
        (
            "distinct_filtered_where",
            "SELECT DISTINCT k_int, k_str FROM gc_big WHERE keep_flag LIMIT 10 OFFSET 2",
            "SELECT DISTINCT k_int, k_str FROM gc_big WHERE keep_flag",
            2, 10, 2,
        ),
        (
            "groupby_zero_agg_limit",
            "SELECT k_int, k_str FROM gc_big GROUP BY k_int, k_str LIMIT 12 OFFSET 4",
            "SELECT k_int, k_str FROM gc_big GROUP BY k_int, k_str",
            2, 12, 4,
        ),
        # With-aggregate GroupCap: COUNT(*), SUM, AVG, MIN, MAX, COUNT(DISTINCT), FILTER, NULL keys
        (
            "agg_multi_key_varchar_int_all_ops",
            "SELECT k_int, k_str, COUNT(*) AS c, SUM(v_i64) AS s, AVG(v_i32) AS a, "
            "MIN(v_i64) AS mn, MAX(v_i64) AS mx "
            "FROM gc_big GROUP BY k_int, k_str LIMIT 10",
            "SELECT k_int, k_str, COUNT(*) AS c, SUM(v_i64) AS s, AVG(v_i32) AS a, "
            "MIN(v_i64) AS mn, MAX(v_i64) AS mx "
            "FROM gc_big GROUP BY k_int, k_str",
            2, 10, 0,
        ),
        (
            "agg_offset_and_filter_where",
            "SELECT k_int, COUNT(*) AS c, SUM(v_i64) FILTER (WHERE keep_flag) AS sf, "
            "COUNT(DISTINCT d_val) AS cd "
            "FROM gc_big GROUP BY k_int LIMIT 8 OFFSET 5",
            "SELECT k_int, COUNT(*) AS c, SUM(v_i64) FILTER (WHERE keep_flag) AS sf, "
            "COUNT(DISTINCT d_val) AS cd "
            "FROM gc_big GROUP BY k_int",
            1, 8, 5,
        ),
        (
            "agg_filtered_input_bitmask",
            "SELECT k_int, k_str, COUNT(*) AS c, SUM(v_i64) AS s "
            "FROM gc_big WHERE keep_flag GROUP BY k_int, k_str LIMIT 10 OFFSET 2",
            "SELECT k_int, k_str, COUNT(*) AS c, SUM(v_i64) AS s "
            "FROM gc_big WHERE keep_flag GROUP BY k_int, k_str",
            2, 10, 2,
        ),
        (
            "agg_proj_above",
            "SELECT COALESCE(k_str, 'NULL_STR') AS lbl, c, COALESCE(s, 0) AS s2 "
            "FROM (SELECT k_str, COUNT(*) AS c, SUM(v_i64) AS s FROM gc_big GROUP BY k_str) sub "
            "LIMIT 10 OFFSET 2",
            "SELECT COALESCE(k_str, 'NULL_STR') AS lbl, c, COALESCE(s, 0) AS s2 "
            "FROM (SELECT k_str, COUNT(*) AS c, SUM(v_i64) AS s FROM gc_big GROUP BY k_str) sub",
            1, 10, 2,
        ),
        (
            "agg_ndv_lt_cap",
            "SELECT g5, COUNT(*) AS c, SUM(v) AS s FROM gc_low_ndv GROUP BY g5 LIMIT 10 OFFSET 2",
            "SELECT g5, COUNT(*) AS c, SUM(v) AS s FROM gc_low_ndv GROUP BY g5",
            1, 10, 2,
        ),
        (
            "agg_offset_ge_ndv",
            "SELECT g5, COUNT(*) AS c FROM gc_low_ndv GROUP BY g5 LIMIT 10 OFFSET 6",
            "SELECT g5, COUNT(*) AS c FROM gc_low_ndv GROUP BY g5",
            1, 10, 6,
        ),
        (
            "agg_null_group_present",
            "SELECT k_small, COUNT(*) AS c, SUM(v_i64) AS s "
            "FROM gc_big GROUP BY k_small LIMIT 20",
            "SELECT k_small, COUNT(*) AS c, SUM(v_i64) AS s "
            "FROM gc_big GROUP BY k_small",
            1, 20, 0,
        ),
        # P2-4: FLOAT/DOUBLE -0.0/+0.0 & NaN keys (including mixed DOUBLE + VARCHAR)
        (
            "agg_double_neg0_nan_null",
            "SELECT f_key, COUNT(*) AS c, SUM(f_val) AS s FROM gc_float GROUP BY f_key LIMIT 15",
            "SELECT f_key, COUNT(*) AS c, SUM(f_val) AS s FROM gc_float GROUP BY f_key",
            1, 15, 0,
        ),
        (
            "agg_float32_neg0_nan_null",
            "SELECT f32_key, COUNT(*) AS c, SUM(f_val) AS s FROM gc_float GROUP BY f32_key LIMIT 15",
            "SELECT f32_key, COUNT(*) AS c, SUM(f_val) AS s FROM gc_float GROUP BY f32_key",
            1, 15, 0,
        ),
        (
            "agg_mixed_double_varchar_neg0_nan",
            "SELECT f_key, f_str, COUNT(*) AS c, SUM(f_val) AS s FROM gc_float GROUP BY f_key, f_str LIMIT 15",
            "SELECT f_key, f_str, COUNT(*) AS c, SUM(f_val) AS s FROM gc_float GROUP BY f_key, f_str",
            2, 15, 0,
        ),
        (
            "distinct_mixed_double_varchar_neg0_nan",
            "SELECT DISTINCT f_key, f_str FROM gc_float LIMIT 15 OFFSET 2",
            "SELECT DISTINCT f_key, f_str FROM gc_float",
            2, 15, 2,
        ),
    ]

    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        oracles = {name: cpu.execute(fsql).fetchall() for name, _, fsql, _, _, _ in unordered_cases}

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        if morsel_rows > 0:
            con.execute(f"SET tenzza_morsel_rows = {morsel_rows}")
        base_ms = _query_mem_stats(con)
        base_ev = base_ms.get("evictions", base_ms.get("store_evictions", 0))

        for name, lsql, _, kcols, lim, off in unordered_cases:
            ctx = f"ds={int(disable_spec)}/morsel={morsel_rows}/{name}"
            got = con.execute(lsql).fetchall()
            _assert_native_clean(con, ctx, forbid_join_variant=True)
            _assert_unordered_group_subset(got, oracles[name], kcols, lim, off, ctx)
            _assert_zero_leaks_and_evictions(con, base_ev, ctx)


@pytest.mark.parametrize("disable_spec", [False, True])
def test_group_cap_declines_and_throw_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    """Verify HAVING, ORDER BY, GROUPING SETS, LIMIT PERCENT, throwing exprs, and retired forced variant."""
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "group_cap_declines.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_MAIN_SETUP_SQL)

    ordered_decline_cases = [
        (
            "having_decline",
            "SELECT k_small, COUNT(*) AS c FROM gc_big GROUP BY k_small HAVING COUNT(*) > 8500 ORDER BY k_small NULLS LAST LIMIT 5",
        ),
        (
            "order_by_decline",
            "SELECT k_small, COUNT(*) AS c, SUM(v_i64) AS s FROM gc_big GROUP BY k_small ORDER BY c DESC, k_small ASC NULLS LAST LIMIT 5",
        ),
        (
            "grouping_sets_decline",
            "SELECT g5, gs5, COUNT(*) AS c FROM gc_low_ndv GROUP BY GROUPING SETS ((g5), (gs5)) ORDER BY g5 NULLS LAST, gs5 NULLS LAST LIMIT 5",
        ),
    ]
    limit_pct_sql = "SELECT g5, COUNT(*) AS c FROM gc_low_ndv GROUP BY g5 LIMIT 40 PERCENT"
    limit_pct_oracle = "SELECT g5, COUNT(*) AS c FROM gc_low_ndv GROUP BY g5"

    throw_cases = [
        (
            "throwing_agg_cast_on_non_seed",
            "SELECT k_int, SUM(CAST(bad_txt AS INTEGER)) FROM gc_big GROUP BY k_int LIMIT 5",
            duckdb.ConversionException,
            0,
        ),
        (
            "throwing_agg_overflow_on_non_seed",
            "SELECT k_int, SUM(min_i32 - 1) FROM gc_big GROUP BY k_int LIMIT 5",
            duckdb.OutOfRangeException,
            0,
        ),
        (
            "throwing_group_key_overflow_on_non_seed",
            "SELECT k_ovf, k_ovf - 1, COUNT(*) FROM gc_big GROUP BY k_ovf, k_ovf - 1 LIMIT 5",
            duckdb.OutOfRangeException,
            0,
        ),
        (
            "throwing_proj_above_agg_all_bad",
            "SELECT g_ovf, g_ovf - 1, c FROM ("
            "SELECT CASE WHEN g5 >= 0 THEN (-2147483648)::INTEGER ELSE g5 END AS g_ovf, "
            "COUNT(*) AS c FROM gc_low_ndv GROUP BY 1) sub LIMIT 2",
            duckdb.OutOfRangeException,
            0,
        ),
        (
            "throwing_proj_below_distinct_streaming",
            "SELECT DISTINCT CAST(bad_txt AS INTEGER) FROM gc_big LIMIT 5",
            duckdb.ConversionException,
            65536,
        ),
        # P0-1: pushed TableFilter / ExpressionFilter on SEQ_SCAN under StreamingRowGroup
        (
            "throwing_table_filter_distinct_streaming",
            "SELECT DISTINCT k_int FROM gc_big WHERE CAST(bad_txt AS INTEGER) >= 0 LIMIT 5",
            duckdb.ConversionException,
            65536,
        ),
        (
            "throwing_table_filter_groupby_zero_agg_streaming",
            "SELECT k_int FROM gc_big WHERE CAST(bad_txt AS INTEGER) >= 0 GROUP BY k_int LIMIT 5",
            duckdb.ConversionException,
            65536,
        ),
        # P0-2: non-seed throwing aggregate functions declined fail-closed
        (
            "throwing_sum_hugeint_non_seed_whole",
            "SELECT k_late, SUM(h_ovf) FROM gc_big GROUP BY k_late LIMIT 5",
            duckdb.OutOfRangeException,
            0,
        ),
        (
            "throwing_sum_hugeint_non_seed_streaming",
            "SELECT k_late, SUM(h_ovf) FROM gc_big GROUP BY k_late LIMIT 5",
            duckdb.OutOfRangeException,
            65536,
        ),
        (
            "throwing_var_samp_non_seed_whole",
            "SELECT k_late, VAR_SAMP(d_skew) FROM gc_big GROUP BY k_late LIMIT 5",
            duckdb.OutOfRangeException,
            0,
        ),
        (
            "throwing_skewness_non_seed_whole",
            "SELECT k_late, SKEWNESS(d_skew) FROM gc_big GROUP BY k_late LIMIT 5",
            duckdb.OutOfRangeException,
            0,
        ),
    ]

    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        ord_expected = {name: cpu.execute(sql).fetchall() for name, sql in ordered_decline_cases}
        pct_oracle = cpu.execute(limit_pct_oracle).fetchall()
        for _, sql, exc_cls, _ in throw_cases:
            with pytest.raises(exc_cls):
                cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        base_ms = _query_mem_stats(con)
        base_ev = base_ms.get("evictions", base_ms.get("store_evictions", 0))

        for name, sql in ordered_decline_cases:
            ctx = f"ds={int(disable_spec)}/{name}"
            got = con.execute(sql).fetchall()
            _assert_native_clean(con, ctx)
            assert len(got) == len(ord_expected[name]), ctx
            for ar, er in zip(got, ord_expected[name]):
                _assert_row_equal(ar, er, ctx)
            _assert_zero_leaks_and_evictions(con, base_ev, ctx)

        # Unordered HAVING LIMIT without ORDER BY must still honor HAVING predicate
        having_unord_sql = "SELECT k_small, COUNT(*) AS c FROM gc_big GROUP BY k_small HAVING COUNT(*) > 8500 LIMIT 5"
        got_hu = con.execute(having_unord_sql).fetchall()
        _assert_native_clean(con, f"ds={int(disable_spec)}/having_unordered")
        assert len(got_hu) == 5
        for _, cnt in got_hu:
            assert cnt > 8500

        got_pct = con.execute(limit_pct_sql).fetchall()
        _assert_native_clean(con, f"ds={int(disable_spec)}/limit_percent")
        _assert_unordered_group_subset(got_pct, pct_oracle, 1, 2, 0, f"ds={int(disable_spec)}/limit_percent")

        for name, sql, exc_cls, mrows in throw_cases:
            con.execute(f"SET tenzza_morsel_rows = {mrows}")
            with pytest.raises(exc_cls):
                con.execute(sql).fetchall()
            _assert_zero_leaks_and_evictions(con, base_ev, f"ds={int(disable_spec)}/{name}")
        con.execute("SET tenzza_morsel_rows = 0")

    # Retired forced variant agg.a8_unordered_limit MUST throw INELIGIBLE_FORCED_VARIANT
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a8_unordered_limit")
    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        with pytest.raises(duckdb.Error, match=r"INELIGIBLE_FORCED_VARIANT"):
            con.execute("SELECT k_int, COUNT(*) FROM gc_big GROUP BY k_int LIMIT 10").fetchall()


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize("morsel_rows", [0, 262144])
def test_group_cap_low_ndv_skew_safeguard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    morsel_rows: int,
) -> None:
    """Low-NDV skew (>= 50% match ratio on multi-million rows) in WholeResident & StreamingRowGroup."""
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "group_cap_skew.duckdb")
    with duckdb.connect(db, config={"threads": 4}) as writer:
        writer.execute(
            """
            CREATE TABLE gc_skew AS
            SELECT
                (i % 12)::INTEGER AS low_k,
                ((i % 97) - 48)::BIGINT AS val,
                (i % 41)::INTEGER AS dcol
            FROM range(5500000) AS t(i);
            """
        )

    cases = [
        (
            "skew_decomposable_aggs",
            "SELECT low_k, COUNT(*) AS c, SUM(val) AS s, AVG(val) AS a, MIN(val) AS mn, MAX(val) AS mx "
            "FROM gc_skew GROUP BY low_k LIMIT 10",
            "SELECT low_k, COUNT(*) AS c, SUM(val) AS s, AVG(val) AS a, MIN(val) AS mn, MAX(val) AS mx "
            "FROM gc_skew GROUP BY low_k",
        ),
        (
            "skew_non_decomposable_count_distinct",
            "SELECT low_k, COUNT(*) AS c, COUNT(DISTINCT dcol) AS cd "
            "FROM gc_skew GROUP BY low_k LIMIT 10",
            "SELECT low_k, COUNT(*) AS c, COUNT(DISTINCT dcol) AS cd "
            "FROM gc_skew GROUP BY low_k",
        ),
    ]

    with duckdb.connect(db, read_only=True, config={"threads": 4}) as cpu:
        oracles = {name: cpu.execute(fsql).fetchall() for name, _, fsql in cases}

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=4) as con:
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        if morsel_rows > 0:
            con.execute(f"SET tenzza_morsel_rows = {morsel_rows}")
        base_ms = _query_mem_stats(con)
        base_ev = base_ms.get("evictions", base_ms.get("store_evictions", 0))

        for name, lsql, _ in cases:
            ctx = f"ds={int(disable_spec)}/morsel={morsel_rows}/{name}"
            got = con.execute(lsql).fetchall()
            _assert_native_clean(con, ctx, forbid_join_variant=True)
            _assert_unordered_group_subset(got, oracles[name], 1, 10, 0, ctx)
            _assert_zero_leaks_and_evictions(con, base_ev, ctx)
