# SPDX-License-Identifier: Apache-2.0
"""Regression tests for bitmask-space compound AND/OR + VARCHAR [NOT] IN dict filters
and 0-row ungrouped aggregate single-pass execution across DS=0 and DS=1 on both
.tzdb (LOCAL_DICT / DICT_FSST) and DuckDB tables.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

_HOST_ROWS_RE = re.compile(r"host_(?:scalar|projection|sort)_rows=[1-9]")

_C1_TAGS = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "omicron",
)


def _gpu_device() -> str:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


def build_create_table_sql(n_rows: int) -> str:
    c1_cases = " ".join(
        f"WHEN (i % 18) = {idx} THEN '{tag}'" for idx, tag in enumerate(_C1_TAGS)
    )
    c1_nn_cases = " ".join(
        f"WHEN (i % 16) = {idx} THEN '{tag}'" for idx, tag in enumerate(_C1_TAGS)
    )
    return (
        "CREATE TABLE t_events AS SELECT "
        "i::INTEGER AS id, "
        "CASE WHEN (i % 20) = 0 THEN NULL WHEN (i % 5) = 0 THEN 1::TINYINT ELSE 0::TINYINT END AS f1, "
        "CASE WHEN (i % 25) = 0 THEN NULL WHEN (i % 6) = 0 THEN 0::TINYINT ELSE 1::TINYINT END AS f2, "
        f"CASE WHEN (i % 18) = 15 THEN NULL WHEN (i % 18) = 16 THEN '' {c1_cases} ELSE 'pi' END AS c1, "
        f"CASE {c1_nn_cases} ELSE '' END AS c1_nn, "
        "CASE "
        "  WHEN (i % 11) = 0 THEN NULL "
        "  WHEN (i % 11) = 1 THEN '' "
        "  ELSE 'prefix_segment_' || ((i % 4)::VARCHAR) || '_fsst_payload_' || lpad(((i % 7)::VARCHAR), 6, '0') "
        "END AS c2, "
        "CASE WHEN (i % 13) = 0 THEN NULL ELSE (i * 7 - 500)::BIGINT END AS v_i64, "
        "CASE WHEN (i % 17) = 0 THEN NULL ELSE ((i % 1000) * 0.25)::DOUBLE END AS v_f64, "
        "CASE WHEN (i % 19) = 0 THEN NULL ELSE (i * 11)::HUGEINT END AS v_h128 "
        f"FROM range({int(n_rows)}) t(i) ORDER BY i"
    )


FILTER_REGRESSION_QUERIES: tuple[tuple[str, str, bool], ...] = (
    (
        "varchar_in_zero_match_ungrouped_all_aggs",
        "SELECT COUNT(*), COUNT(v_i64), SUM(v_i64), AVG(v_f64), MIN(c2), MAX(c1), SUM(v_h128) "
        "FROM t_events "
        "WHERE c1 IN ('no_such_1', 'no_such_2', 'no_such_3', 'no_such_4')",
        False,
    ),
    (
        "varchar_in_zero_match_dict_fsst",
        "SELECT COUNT(*), SUM(v_i64), AVG(v_i64) "
        "FROM t_events "
        "WHERE c2 IN ('missing_fsst_payload_001', 'missing_fsst_payload_002', 'missing_fsst_payload_003')",
        False,
    ),
    (
        "varchar_in_partial_and_empty",
        "SELECT COUNT(*), SUM(v_i64), MIN(v_i64), MAX(v_i64) "
        "FROM t_events "
        "WHERE c1 IN ('alpha', 'gamma', '')",
        False,
    ),
    (
        "varchar_in_gt8_literals_grouped",
        "SELECT c1, COUNT(*), SUM(v_i64) "
        "FROM t_events "
        "WHERE c1 IN ('alpha','beta','gamma','delta','epsilon','zeta','eta','theta','iota','kappa','no_1','no_2') "
        "GROUP BY c1 ORDER BY c1",
        False,
    ),
    (
        "varchar_in_with_null_literal_mixed",
        "SELECT COUNT(*), SUM(v_i64) "
        "FROM t_events "
        "WHERE c1 IN ('alpha', NULL, 'delta')",
        False,
    ),
    (
        "varchar_in_only_null_literal",
        "SELECT COUNT(*), SUM(v_i64), MIN(c1) "
        "FROM t_events "
        "WHERE c1 IN (NULL)",
        False,
    ),
    (
        "varchar_in_excludes_null_rows",
        "SELECT COUNT(*) "
        "FROM t_events "
        "WHERE c1 IN ('alpha', 'beta') AND c1 IS NULL",
        False,
    ),
    (
        "varchar_in_nonnull_col_zero_match",
        "SELECT COUNT(*), SUM(v_i64) "
        "FROM t_events "
        "WHERE c1_nn IN ('zzz_1', 'zzz_2', 'zzz_3')",
        False,
    ),
    (
        "varchar_not_in_with_null_rows",
        "SELECT COUNT(*), SUM(v_i64) "
        "FROM t_events "
        "WHERE c1 NOT IN ('alpha', 'beta', 'gamma')",
        False,
    ),
    (
        "varchar_not_in_gt8_literals_null_rows",
        "SELECT COUNT(*), SUM(v_i64) "
        "FROM t_events "
        "WHERE c1 NOT IN ('alpha','beta','gamma','delta','epsilon','zeta','eta','theta','iota','kappa')",
        False,
    ),
    (
        "varchar_not_in_with_null_literal",
        "SELECT COUNT(*), SUM(v_i64), AVG(v_f64) "
        "FROM t_events "
        "WHERE c1 NOT IN ('alpha', NULL, 'beta')",
        False,
    ),
    (
        "varchar_not_in_nonnull_col_zero_match",
        "SELECT COUNT(*), SUM(v_i64) "
        "FROM t_events "
        "WHERE c1_nn NOT IN ('zzz_1', 'zzz_2')",
        False,
    ),
    (
        "varchar_in_not_in_3vl_null_projection",
        "SELECT "
        "  SUM(CASE WHEN (c1 NOT IN ('zzz_1', 'zzz_2')) IS NULL THEN 1 ELSE 0 END), "
        "  SUM(CASE WHEN (c1 IN ('zzz_1', 'zzz_2')) IS NULL THEN 1 ELSE 0 END), "
        "  SUM(CASE WHEN (c1_nn IN ('zzz_1', NULL)) IS NULL THEN 1 ELSE 0 END), "
        "  SUM(CASE WHEN (c1_nn NOT IN ('zzz_1', 'zzz_2')) IS TRUE THEN 1 ELSE 0 END) "
        "FROM t_events",
        False,
    ),
    (
        "compound_in_or_zero_match_ungrouped",
        "SELECT COUNT(*), COUNT(v_i64), SUM(v_i64), AVG(v_f64), MIN(v_i64), MAX(v_i64) "
        "FROM t_events "
        "WHERE ((c1 IN ('missing_a', 'missing_b', 'missing_c', 'missing_d') "
        "        AND c2 = 'missing_x_payload_000') "
        "       OR (c1 = 'missing_y' AND c2 = 'missing_z_payload_000')) "
        "  AND f1 = 0 AND f2 = 1",
        False,
    ),
    (
        "compound_in_or_zero_match_inline_and_checked_i128",
        "SELECT COUNT(*), SUM(v_i64 + 1), SUM(v_h128), AVG(v_h128) "
        "FROM t_events "
        "WHERE ((c1 IN ('missing_a', 'missing_b') AND c2 = 'prefix_segment_1_fsst_payload_000002') "
        "       OR (c1 = 'alpha' AND c2 = 'missing_z_payload_000')) "
        "  AND f1 = 0 AND f2 = 1",
        False,
    ),
    (
        "compound_in_or_nonzero_ungrouped_with_nulls",
        "SELECT COUNT(*), COUNT(v_i64), SUM(v_i64), AVG(v_f64), MIN(c1), MAX(c2) "
        "FROM t_events "
        "WHERE ((c1 IN ('alpha', 'beta', 'gamma', 'delta') "
        "        AND c2 = 'prefix_segment_1_fsst_payload_000002') "
        "       OR (c1 = 'epsilon' AND c2 = 'prefix_segment_0_fsst_payload_000003')) "
        "  AND f1 = 0 AND f2 = 1",
        False,
    ),
    (
        "compound_in_or_nonzero_grouped_with_nulls",
        "SELECT c1, f1, COUNT(*), SUM(v_i64), AVG(v_f64) "
        "FROM t_events "
        "WHERE ((c1 IN ('alpha', 'beta', 'gamma', 'delta', NULL) "
        "        AND c2 = 'prefix_segment_1_fsst_payload_000002') "
        "       OR (c1 = 'epsilon' AND c2 = 'prefix_segment_0_fsst_payload_000003')) "
        "  AND f1 = 0 AND f2 = 1 "
        "GROUP BY c1, f1 ORDER BY c1, f1",
        False,
    ),
    (
        "compound_or_mixed_like_not_in_fixed",
        "SELECT COUNT(*), SUM(v_i64) "
        "FROM t_events "
        "WHERE ((c1 IN ('alpha', 'beta', 'gamma') AND c2 LIKE 'prefix_segment_0%') "
        "       OR (c1 NOT IN ('alpha', 'beta', 'gamma', 'delta') AND f1 = 1)) "
        "  AND f2 = 1",
        False,
    ),
    (
        "zonemap_zero_match_ungrouped_all_aggs",
        "SELECT COUNT(*), COUNT(v_i64), SUM(v_i64), AVG(v_f64), MIN(v_i64), MAX(v_i64), SUM(v_h128) "
        "FROM t_events "
        "WHERE f1 = 99",
        False,
    ),
    (
        "standalone_compound_or_single_unit",
        "SELECT COUNT(*), SUM(v_i64) "
        "FROM t_events "
        "WHERE (c1 IN ('alpha', 'beta', 'gamma', 'delta') "
        "       AND c2 = 'prefix_segment_1_fsst_payload_000002') "
        "   OR (c1 = 'epsilon' AND c2 = 'prefix_segment_0_fsst_payload_000003')",
        False,
    ),
    (
        "varchar_in_zero_match_ungrouped_distinct_and_stats",
        "SELECT COUNT(*), COUNT(DISTINCT c1), COUNT(DISTINCT v_i64), STDDEV_SAMP(v_f64), VAR_SAMP(v_f64) "
        "FROM t_events "
        "WHERE c1 IN ('no_such_1', 'no_such_2', 'no_such_3')",
        False,
    ),
    (
        "indexed_store_ref_subquery_varchar_in",
        "SELECT COUNT(*), MIN(c1), MAX(c2) "
        "FROM (SELECT c1, c2, f1, f2 FROM t_events LIMIT 140000) sub "
        "WHERE c1 IN ('alpha', 'beta', 'gamma', 'delta') AND f1 = 0 AND f2 = 1",
        False,
    ),
    (
        "indexed_store_ref_subquery_compound_or",
        "SELECT COUNT(*), MIN(c1), MAX(c2) "
        "FROM (SELECT c1, c2, f1, f2 FROM t_events LIMIT 140000) sub "
        "WHERE ((c1 IN ('alpha', 'beta', 'gamma', 'delta') "
        "        AND c2 = 'prefix_segment_1_fsst_payload_000002') "
        "       OR (c1 = 'epsilon' AND c2 = 'prefix_segment_0_fsst_payload_000003')) "
        "  AND f1 = 0 AND f2 = 1",
        False,
    ),
)


def _assert_rows_exact(actual: list[tuple], expected: list[tuple], ctx: str) -> None:
    assert len(actual) == len(expected), (ctx, len(actual), len(expected), actual[:5], expected[:5])
    for r_idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), (ctx, r_idx, a_row, e_row)
        for c_idx, (av, ev) in enumerate(zip(a_row, e_row)):
            if ev is None:
                assert av is None, (ctx, r_idx, c_idx, av, ev)
            elif isinstance(ev, float):
                assert isinstance(av, float), (ctx, r_idx, c_idx, type(av), av, ev)
                if math.isnan(ev):
                    assert math.isnan(av), (ctx, r_idx, c_idx, av, ev)
                else:
                    assert math.isclose(av, ev, rel_tol=1e-12, abs_tol=1e-12), (
                        ctx,
                        r_idx,
                        c_idx,
                        av,
                        ev,
                    )
            else:
                assert av == ev and type(av) is type(ev), (
                    ctx,
                    r_idx,
                    c_idx,
                    type(av),
                    av,
                    type(ev),
                    ev,
                )


@pytest.fixture(scope="module")
def dataset_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("dict_in_or_bitmask"), {}


def _get_sources(cache_pair, n_rows: int, device: str) -> tuple[Path, Path]:
    root, cache = cache_pair
    if n_rows not in cache:
        src_dir = root / f"n_{n_rows}"
        src_dir.mkdir(parents=True, exist_ok=True)
        duck_db = src_dir / "ref.db"
        tzdb_archive = src_dir / "source.tzdb"
        with duckdb.connect(str(duck_db), config={"threads": 1}) as cpu:
            cpu.execute(build_create_table_sql(n_rows))
            cpu.execute("CHECKPOINT")
        quoted = str(tzdb_archive).replace("'", "''")
        with tenzza.connect(str(duck_db), mode="auto", device=device, read_only=True, cpu_threads=1) as w:
            w.execute(f"COPY (SELECT * FROM t_events ORDER BY id) TO '{quoted}' (FORMAT tenzza, RG_SIZE 32768)")
        cache[n_rows] = (duck_db, tzdb_archive)
    return cache[n_rows]


def _make_consumer_db(ref_db: Path, tzdb_archive: Path | None, case_dir: Path) -> Path:
    case_dir.mkdir(parents=True, exist_ok=True)
    db = case_dir / "events.db"
    shutil.copyfile(ref_db, db)
    if tzdb_archive is not None:
        tzdb = case_dir / "events.tzdb"
        shutil.copyfile(tzdb_archive, tzdb)
        db_st, tz_st = os.stat(db), os.stat(tzdb)
        if tz_st.st_mtime_ns < db_st.st_mtime_ns:
            os.utime(tzdb, ns=(db_st.st_atime_ns, db_st.st_mtime_ns + 1000))
    return db


@pytest.mark.parametrize("n_rows", [4_096, 150_000])
@pytest.mark.parametrize("storage_kind", ["tzdb", "duckdb"])
@pytest.mark.parametrize("disabled", [False, True])
def test_dict_in_or_bitmask_filter_parity_and_zero_evictions(
    tmp_path, monkeypatch, dataset_cache, n_rows, storage_kind, disabled
):
    device = _gpu_device()
    ref_db, tzdb_archive = _get_sources(dataset_cache, n_rows, device)

    expected_map: dict[str, list[tuple]] = {}
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        for name, sql, unordered in FILTER_REGRESSION_QUERIES:
            rows = [tuple(r) for r in cpu.execute(sql).fetchall()]
            expected_map[name] = sorted(rows) if unordered else rows

    db = _make_consumer_db(
        ref_db,
        tzdb_archive if storage_kind == "tzdb" else None,
        tmp_path / f"{storage_kind}_n{n_rows}_ds{int(disabled)}",
    )
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(
        str(db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])
        for name, sql, unordered in FILTER_REGRESSION_QUERIES:
            ctx = f"{name} storage={storage_kind} n={n_rows} ds={int(disabled)}"
            prev_native = int(tenzza.status(gpu)["native_query_executions"])
            actual = [tuple(r) for r in gpu.execute(sql).fetchall()]
            if unordered:
                actual = sorted(actual)
            st = tenzza.status(gpu)
            ss = tenzza.storage_stats(gpu)
            assert st["selected_engine"] == "tenzza", (ctx, st)
            assert int(st["native_query_executions"]) > prev_native, (ctx, prev_native, st)
            assert int(st["cpu_fallback_executions"]) == 0, (ctx, st)
            assert not _HOST_ROWS_RE.search(st["support_message"] or ""), (ctx, st)
            assert int(ss["eviction_count"]) == ev0, (ctx, ev0, ss)
            if storage_kind == "tzdb":
                assert ss["storage_backend"] == "tzdb", (ctx, ss)
            _assert_rows_exact(actual, expected_map[name], ctx)
