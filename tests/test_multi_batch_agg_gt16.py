# SPDX-License-Identifier: Apache-2.0
"""Regression suite for universal multi-batch (>16 aggregates) single-hash dense group-ID reuse.

Covers both `RunMultiBatchAggSplit` (standard grouped/ungrouped >16 agg path) and
`ExecuteSingleGroupingSetAgg` (extended / wide-DECIMAL / filtered >16 agg path):
  - 24-agg and 36-agg grouped & ungrouped queries
  - Conditional `SUM(CASE WHEN ...)` pivots (both ELSE 0 and ELSE NULL)
  - Mixed `COUNT` / `SUM` / `AVG` / `MIN` / `MAX` / `VAR_POP` / `STDDEV_SAMP` /
    `BIT_OR` / `BOOL_AND` / `ARG_MAX` / `QUANTILE_DISC` + `FILTER (WHERE ...)`
  - Multi-key `VARCHAR` + `INT` + nullable `GROUP BY` keys (including `NULL` keys)
  - Join-fed `IsIndexedStoreRef` columns & lazy filter bitmasks (`PROBE_FILTER_MASK`)
  - 0-row input, all-filtered-out input, 1-group, and >=5,000-group cardinalities
  - Group keys also referenced by tail-batch (>16) aggregates (`MIN(key)`, `MAX(key)`)
  - Unnormalized `INTERVAL` group keys and signed-zero `DOUBLE` group keys
  - Both `DS=0` (Tier-2) and `DS=1` (Tier-1 base) with 0 CPU fallbacks and 0 evictions
"""

from __future__ import annotations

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


def _build_fixture_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE fact_metrics AS
            SELECT
                i::INTEGER AS row_id,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 11 = 0 THEN ''
                    ELSE 'region_' || (i % 7)::VARCHAR
                END AS region,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    ELSE 'city_long_name_' || (i % 13)::VARCHAR
                END AS city,
                CASE WHEN i % 23 = 0 THEN NULL ELSE (i % 9)::INTEGER END AS dept_id,
                CASE WHEN i % 5001 = 0 THEN NULL ELSE (i % 5000)::INTEGER END AS bucket_id,
                'SINGLE_GROUP'::VARCHAR AS single_tag,
                ((i % 12) + 1)::INTEGER AS month_no,
                CASE WHEN i % 13 = 0 THEN NULL ELSE ((i * 7) % 1000 - 250)::BIGINT END AS val_i,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE CAST(((i * 31) % 50000) / 100.0 AS DECIMAL(12, 2))
                END AS val_dec,
                CASE
                    WHEN i % 31 = 0 THEN NULL
                    ELSE CAST(((i * 37) % 900000) / 100.0 AS DECIMAL(22, 2))
                END AS val_wide,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    WHEN i % 37 = 1 THEN 'nan'::DOUBLE
                    WHEN i % 5 = 0 THEN -0.0::DOUBLE
                    WHEN i % 5 = 1 THEN 0.0::DOUBLE
                    ELSE ((i % 97) - 48) * 0.25::DOUBLE
                END AS val_f,
                CASE WHEN i % 41 = 0 THEN NULL ELSE (i % 2 = 0) END AS flag,
                CASE WHEN i % 43 = 0 THEN NULL ELSE 'lbl_' || (i % 25)::VARCHAR END AS label,
                CASE
                    WHEN i % 47 = 0 THEN NULL
                    WHEN i % 4 = 0 THEN INTERVAL 1 DAY
                    WHEN i % 4 = 1 THEN INTERVAL 24 HOUR
                    WHEN i % 4 = 2 THEN INTERVAL 2 DAY
                    ELSE INTERVAL 48 HOUR
                END AS iv
            FROM range(25000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE dim_region AS
            SELECT 'region_' || r::VARCHAR AS region, (r + 1)::INTEGER AS weight
            FROM range(7) t(r)
            UNION ALL
            SELECT ''::VARCHAR AS region, 10::INTEGER AS weight
            """
        )
        con.execute("CREATE TABLE empty_metrics AS SELECT * FROM fact_metrics WHERE 1 = 0")
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _pivot_24_case_aggs() -> str:
    parts = [
        f"SUM(CASE WHEN month_no = {m} THEN val_i ELSE 0 END) AS si_{m}" for m in range(1, 13)
    ] + [
        f"SUM(CASE WHEN month_no = {m} THEN val_dec ELSE 0 END) AS sd_{m}" for m in range(1, 13)
    ]
    return ", ".join(parts)


def _pivot_36_ext_aggs(prefix: str = "") -> str:
    p = f"{prefix}." if prefix else ""
    parts = (
        [
            f"SUM(CASE WHEN {p}month_no = {m} THEN {p}val_wide ELSE 0 END) AS sw_{m}"
            for m in range(1, 13)
        ]
        + [
            f"SUM(CASE WHEN {p}month_no = {m} THEN {p}val_i ELSE NULL END) AS sn_{m}"
            for m in range(1, 13)
        ]
        + [
            f"AVG(CASE WHEN {p}month_no = {m} THEN {p}val_f ELSE NULL END) AS af_{m}"
            for m in range(1, 13)
        ]
    )
    return ", ".join(parts)


def _mixed_24_standard_aggs(include_key_aggs: bool = False) -> str:
    cols = [
        "COUNT(*) AS c_star",
        "COUNT(val_i) AS c_i",
        "COUNT(val_dec) AS c_d",
        "COUNT(label) AS c_l",
        "SUM(val_i) AS s_i",
        "SUM(val_i + 1) AS s_i1",
        "SUM(val_i - 2) AS s_i2",
        "SUM(val_dec) AS s_dec",
        "SUM(val_f) AS s_f",
        "AVG(val_i) AS a_i",
        "AVG(val_dec) AS a_dec",
        "AVG(val_f) AS a_f",
        "MIN(val_i) AS mn_i",
        "MAX(val_i) AS mx_i",
        "MIN(val_dec) AS mn_dec",
        "MAX(val_dec) AS mx_dec",
        "MIN(val_f) AS mn_f",
        "MAX(val_f) AS mx_f",
        "MIN(label) AS mn_lbl",
        "MAX(label) AS mx_lbl",
        "SUM(CASE WHEN month_no <= 6 THEN val_i ELSE 0 END) AS s_h1",
        "SUM(CASE WHEN month_no > 6 THEN val_i ELSE 0 END) AS s_h2",
    ]
    if include_key_aggs:
        cols.extend(["MIN(region) AS mn_key_reg", "MAX(dept_id) AS mx_key_dept"])
    else:
        cols.extend(["COUNT(val_f) AS c_f", "COUNT(flag) AS c_fl"])
    assert len(cols) == 24
    return ", ".join(cols)


def _build_queries() -> list[tuple[str, str]]:
    p24 = _pivot_24_case_aggs()
    p36 = _pivot_36_ext_aggs()
    p36_f = _pivot_36_ext_aggs("f")
    m24 = _mixed_24_standard_aggs(include_key_aggs=False)
    m24_k = _mixed_24_standard_aggs(include_key_aggs=True)
    return [
        (
            "grouped_24_case_pivot_multi_varchar_int_null_keys",
            f"SELECT region, city, dept_id, {p24} FROM fact_metrics "
            "GROUP BY region, city, dept_id "
            "ORDER BY region NULLS FIRST, city NULLS FIRST, dept_id NULLS FIRST",
        ),
        (
            "grouped_36_ext_pivot_join_indexed_refs_null_keys",
            f"SELECT f.region, f.city, f.dept_id, d.weight, {p36_f} "
            "FROM fact_metrics f INNER JOIN dim_region d ON f.region = d.region "
            "GROUP BY f.region, f.city, f.dept_id, d.weight "
            "ORDER BY f.region, f.city NULLS FIRST, f.dept_id NULLS FIRST, d.weight",
        ),
        (
            "ungrouped_24_pivot",
            f"SELECT {p24} FROM fact_metrics",
        ),
        (
            "ungrouped_36_ext_pivot",
            f"SELECT {p36} FROM fact_metrics",
        ),
        (
            "grouped_24_mixed_std_with_tail_key_aggs_and_filter",
            f"SELECT region, dept_id, {m24_k} FROM fact_metrics "
            "WHERE row_id % 3 <> 0 "
            "GROUP BY region, dept_id "
            "ORDER BY region NULLS FIRST, dept_id NULLS FIRST",
        ),
        (
            "grouped_25_ext_mixed_with_agg_filters_and_where",
            "SELECT region, dept_id, "
            "COUNT(*) AS c0, COUNT(val_i) FILTER (WHERE month_no <= 6) AS c1, "
            "SUM(val_i) AS s2, SUM(val_i) FILTER (WHERE flag) AS s3, "
            "SUM(val_wide) AS s4, SUM(val_dec) AS s5, SUM(val_f) AS s6, "
            "AVG(val_i) AS a7, AVG(val_f) AS a8, AVG(val_dec) AS a9, "
            "MIN(val_i) AS mn10, MAX(val_i) AS mx11, MIN(label) AS mn12, MAX(label) AS mx13, "
            "VAR_POP(val_i) AS vp14, STDDEV_SAMP(val_i) AS sd15, "
            "BIT_OR(dept_id) AS bo16, BOOL_AND(flag) AS ba17, BOOL_OR(flag) AS bo18, "
            "ARG_MAX(label, row_id) AS am19, QUANTILE_DISC(val_i, 0.5) AS q20, "
            "COUNT(DISTINCT dept_id) AS cd21, "
            "SUM(val_i) FILTER (WHERE month_no > 6) AS s_flt22, "
            "COUNT(label) FILTER (WHERE flag IS TRUE) AS c_flt23, "
            "SUM(val_i) FILTER (WHERE val_dec > 100) AS s_flt24 "
            "FROM fact_metrics WHERE row_id % 5 <> 0 "
            "GROUP BY region, dept_id "
            "ORDER BY region NULLS FIRST, dept_id NULLS FIRST",
        ),
        (
            "empty_input_grouped_24",
            f"SELECT region, dept_id, {m24} FROM empty_metrics "
            "GROUP BY region, dept_id ORDER BY region NULLS FIRST, dept_id NULLS FIRST",
        ),
        (
            "empty_input_ungrouped_24",
            f"SELECT {m24} FROM empty_metrics",
        ),
        (
            "all_filtered_out_grouped_24_std",
            f"SELECT region, dept_id, {m24} FROM fact_metrics "
            "WHERE dept_id = -999999 "
            "GROUP BY region, dept_id ORDER BY region NULLS FIRST, dept_id NULLS FIRST",
        ),
        (
            "all_filtered_out_grouped_36_ext",
            f"SELECT region, dept_id, {p36} FROM fact_metrics "
            "WHERE dept_id = -999999 "
            "GROUP BY region, dept_id ORDER BY region NULLS FIRST, dept_id NULLS FIRST",
        ),
        (
            "single_group_const_varchar_24_std",
            f"SELECT single_tag, {m24} FROM fact_metrics GROUP BY single_tag",
        ),
        (
            "single_group_const_varchar_36_ext",
            f"SELECT single_tag, {p36} FROM fact_metrics GROUP BY single_tag",
        ),
        (
            "single_group_all_null_key_24",
            f"SELECT region, {p24} FROM fact_metrics WHERE region IS NULL GROUP BY region",
        ),
        (
            "high_card_5000_groups_24_std",
            f"SELECT bucket_id, {m24} FROM fact_metrics "
            "GROUP BY bucket_id ORDER BY bucket_id NULLS FIRST",
        ),
        (
            "high_card_5000_groups_36_ext",
            f"SELECT bucket_id, {p36} FROM fact_metrics "
            "GROUP BY bucket_id ORDER BY bucket_id NULLS FIRST",
        ),
        (
            "signed_zero_nan_double_key_24",
            f"SELECT val_f, {m24} FROM fact_metrics "
            "GROUP BY val_f ORDER BY val_f NULLS FIRST",
        ),
        (
            "interval_equiv_unnorm_key_24_std",
            f"SELECT EXTRACT(EPOCH FROM iv) AS iv_epoch, {m24} FROM fact_metrics "
            "GROUP BY iv ORDER BY iv_epoch NULLS FIRST",
        ),
        (
            "interval_equiv_unnorm_key_36_ext",
            f"SELECT EXTRACT(EPOCH FROM iv) AS iv_epoch, {p36} FROM fact_metrics "
            "GROUP BY iv ORDER BY iv_epoch NULLS FIRST",
        ),
    ]


def _values_equal(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if (a is None) != (b is None):
        return False
    if isinstance(a, Decimal) and isinstance(b, Decimal):
        return a == b
    if isinstance(a, float) or isinstance(b, float):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isinf(fa) and math.isinf(fb):
            return (fa > 0) == (fb > 0)
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _assert_rows_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], tag: str) -> None:
    assert len(actual) == len(expected), (
        f"{tag}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual[:5]={actual[:5]}\nexpected[:5]={expected[:5]}"
    )
    for ridx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{tag}: row {ridx} width mismatch {len(ar)} != {len(er)}"
        for cidx, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev), (
                f"{tag}: row {ridx} col {cidx} mismatch: actual={av!r} expected={ev!r}"
            )


def test_multi_batch_agg_gt16_cpu_oracle_smoke(tmp_path: Path) -> None:
    """Pure-CPU DuckDB 1.3.0 validation of fixture data, SQL queries, and expected cardinalities."""
    db_path = tmp_path / "multi_batch_gt16_cpu.duckdb"
    _build_fixture_db(db_path)
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        results = {name: oracle.execute(sql).fetchall() for name, sql in _build_queries()}
    finally:
        oracle.close()

    assert len(results["grouped_24_case_pivot_multi_varchar_int_null_keys"]) > 50
    assert len(results["grouped_24_case_pivot_multi_varchar_int_null_keys"][0]) == 27
    assert any(r[0] is None for r in results["grouped_24_case_pivot_multi_varchar_int_null_keys"])
    assert len(results["grouped_36_ext_pivot_join_indexed_refs_null_keys"]) > 50
    assert len(results["grouped_36_ext_pivot_join_indexed_refs_null_keys"][0]) == 40
    assert len(results["ungrouped_24_pivot"]) == 1
    assert len(results["ungrouped_24_pivot"][0]) == 24
    assert len(results["ungrouped_36_ext_pivot"]) == 1
    assert len(results["ungrouped_36_ext_pivot"][0]) == 36
    assert len(results["empty_input_grouped_24"]) == 0
    assert len(results["empty_input_ungrouped_24"]) == 1
    assert results["empty_input_ungrouped_24"][0][0] == 0
    assert results["empty_input_ungrouped_24"][0][4] is None
    assert len(results["all_filtered_out_grouped_24_std"]) == 0
    assert len(results["all_filtered_out_grouped_36_ext"]) == 0
    assert len(results["single_group_const_varchar_24_std"]) == 1
    assert len(results["single_group_const_varchar_36_ext"]) == 1
    assert len(results["single_group_all_null_key_24"]) == 1
    assert results["single_group_all_null_key_24"][0][0] is None
    assert len(results["high_card_5000_groups_24_std"]) == 5001
    assert results["high_card_5000_groups_24_std"][0][0] is None
    assert len(results["high_card_5000_groups_36_ext"]) == 5001
    assert len(results["grouped_25_ext_mixed_with_agg_filters_and_where"][0]) == 27
    assert any(
        isinstance(r[0], float) and math.isnan(r[0]) for r in results["signed_zero_nan_double_key_24"]
    )
    assert sum(
        1 for r in results["signed_zero_nan_double_key_24"] if isinstance(r[0], float) and r[0] == 0.0
    ) == 1
    assert len(results["interval_equiv_unnorm_key_24_std"]) == 3
    assert len(results["interval_equiv_unnorm_key_36_ext"]) == 3
    assert [r[0] for r in results["interval_equiv_unnorm_key_24_std"]] == [None, 86400.0, 172800.0]
    assert [r[0] for r in results["interval_equiv_unnorm_key_36_ext"]] == [None, 86400.0, 172800.0]


@pytest.mark.parametrize("disable_spec", [0, 1])
def test_multi_batch_agg_gt16_gpu_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: int
) -> None:
    """Verify exact GPU vs DuckDB 1.3.0 parity across >16-agg paths for DS=0 and DS=1."""
    device = _detect_gpu_device()
    if device is None:
        pytest.skip("GPU required for multi-batch >16 agg native GPU parity test")

    db_path = tmp_path / f"multi_batch_gt16_ds{disable_spec}.duckdb"
    _build_fixture_db(db_path)
    queries = _build_queries()

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disable_spec))
    gpu = tenzza.connect(
        str(db_path),
        device=device,
        mode="gpu",
        require_native=True,
        read_only=True,
        cpu_threads=2,
    )
    try:
        gpu.execute(f"SET tenzza_disable_specializations = {disable_spec}")
        ev_before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        for name, sql in queries:
            tag = f"[ds={disable_spec}] {name}"
            actual = gpu.execute(sql).fetchall()
            st = tenzza.status(gpu)
            assert st.get("selected_engine") == "tenzza", f"{tag}: status={st!r}"
            assert st.get("support_code") == "SUPPORTED", f"{tag}: status={st!r}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{tag}: status={st!r}"
            assert int(st.get("native_physical_children", 0)) == 0, f"{tag}: status={st!r}"
            if name.startswith("single_group_"):
                variants = st.get("executed_variants", [])
                assert "agg.a0_tree_rle" not in variants, f"{tag}: leaked a0_tree_rle: {variants}"
            _assert_rows_equal(actual, expected[name], tag)
        ev_after = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        assert ev_after == ev_before, f"[ds={disable_spec}] evictions {ev_before} -> {ev_after}"
    finally:
        gpu.close()
