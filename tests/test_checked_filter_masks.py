# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Regressions for IS NOT NULL cast-pruning safety and checked filter masks on TZDB."""

import os
from pathlib import Path
import re
import shutil

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

_WARM_SQL = "SELECT sum(hash(i)), sum(hash(a)) FROM z"
_HOST_ROWS_RE = re.compile(r"host_(?:scalar|projection|sort)_rows=[1-9]")


def _gpu_device() -> str:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


@pytest.fixture(scope="module")
def source_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("checked_filter_masks"), {}


def _build_tzdb_source(root: Path, tag: str, create_sql: str, device: str) -> tuple[Path, Path]:
    src_dir = root / tag
    src_dir.mkdir(parents=True, exist_ok=True)
    ref_db, archive = src_dir / "ref.db", src_dir / "source.tzdb"
    with duckdb.connect(str(ref_db), config={"threads": 2}) as cpu:
        cpu.execute(create_sql)
        cpu.execute("CHECKPOINT")
    quoted = str(archive).replace("'", "''")
    with tenzza.connect(str(ref_db), mode="auto", device=device, read_only=True, cpu_threads=2) as w:
        w.execute(f"COPY z TO '{quoted}' (FORMAT tenzza)")
    return ref_db, archive


def _get_is_not_null_source(cache_pair, device: str) -> tuple[Path, Path]:
    root, cache = cache_pair
    key = ("is_not_null_257",)
    if key not in cache:
        sql = (
            "CREATE TABLE z AS SELECT "
            "i::INTEGER AS i, "
            "(i % 5)::INTEGER AS g, "
            "CASE WHEN i < 75 THEN '1 day' ELSE 'invalid' END AS s_iv, "
            "CASE WHEN i % 3 = 0 THEN '42' ELSE 'bad' END AS s_int, "
            "CASE WHEN i % 4 = 0 THEN '2024-01-02 03:04:05' ELSE 'not-a-ts' END AS s_ts, "
            "CASE WHEN i < 30 THEN '1 day' WHEN i < 90 THEN '42' "
            "WHEN i < 150 THEN '2024-01-02' ELSE 'invalid' END AS s_multi, "
            "CASE WHEN i % 5 = 0 THEN NULL WHEN i < 100 THEN '1 day' ELSE 'invalid' END AS s_null "
            "FROM range(257) t(i)"
        )
        cache[key] = _build_tzdb_source(root, "is_not_null_257", sql, device)
    return cache[key]


def _get_interval_source(cache_pair, n: int, device: str) -> tuple[Path, Path]:
    root, cache = cache_pair
    key = ("interval_mask", n)
    if key not in cache:
        sql = (
            "CREATE TABLE z AS SELECT i, i % 100 AS a, "
            "CASE WHEN i % 100 < 25 THEN '1 day' ELSE '2147483648 days' END AS s "
            f"FROM range({n}) t(i)"
        )
        cache[key] = _build_tzdb_source(root, f"interval_{n}", sql, device)
    return cache[key]


def _make_consumer(ref_db: Path, archive: Path, case_dir: Path) -> Path:
    case_dir.mkdir(parents=True, exist_ok=True)
    db, tzdb = case_dir / "z.db", case_dir / "z.tzdb"
    shutil.copyfile(ref_db, db)
    shutil.copyfile(archive, tzdb)
    db_st, tz_st = os.stat(db), os.stat(tzdb)
    if tz_st.st_mtime_ns < db_st.st_mtime_ns:
        os.utime(tzdb, ns=(db_st.st_atime_ns, db_st.st_mtime_ns + 1000))
    return db


def _sorted_rows(rows) -> list[tuple[object, ...]]:
    return sorted(tuple(row) for row in rows)


def _run_checked(
    gpu, sql: str, expected, ev0: int, ctx: str, *, unordered: bool = False
) -> dict[str, object]:
    prev_native = int(tenzza.status(gpu)["native_query_executions"])
    actual = gpu.execute(sql).fetchall()
    st, ss = tenzza.status(gpu), tenzza.storage_stats(gpu)
    assert st["selected_engine"] == "tenzza", (ctx, st)
    assert int(st["native_query_executions"]) > prev_native, (ctx, prev_native, st)
    assert int(st["cpu_fallback_executions"]) == 0, (ctx, st)
    assert not _HOST_ROWS_RE.search(st["support_message"] or ""), (ctx, st)
    assert ss["storage_backend"] == "tzdb" and int(ss["eviction_count"]) == ev0, (ctx, ev0, ss)
    if expected is not None:
        if unordered:
            actual_cmp = _sorted_rows(actual)
            expected_cmp = _sorted_rows(expected)
            assert actual_cmp == expected_cmp, (
                ctx,
                len(actual_cmp),
                len(expected_cmp),
                actual_cmp[:5],
                expected_cmp[:5],
            )
            assert [tuple(type(v) for v in row) for row in actual_cmp] == [
                tuple(type(v) for v in row) for row in expected_cmp
            ], (ctx, actual_cmp[:5], expected_cmp[:5])
        else:
            assert actual == expected, (ctx, len(actual), len(expected), actual[:5], expected[:5])
    return ss


@pytest.mark.parametrize("disabled", [False, True])
def test_try_cast_is_not_null_not_unsafely_pruned(tmp_path, monkeypatch, source_cache, disabled):
    device = _gpu_device()
    ref_db, archive = _get_is_not_null_source(source_cache, device)
    queries = [
        ("iv_rows", "SELECT i FROM z WHERE TRY_CAST(s_iv AS INTERVAL) IS NOT NULL", 75),
        ("iv_grp", "SELECT g, count(*) FROM z WHERE TRY_CAST(s_iv AS INTERVAL) IS NOT NULL GROUP BY g", None),
        ("int_rows", "SELECT i FROM z WHERE TRY_CAST(s_int AS INTEGER) IS NOT NULL", None),
        ("int_grp", "SELECT g, count(*) FROM z WHERE TRY_CAST(s_int AS INTEGER) IS NOT NULL GROUP BY g", None),
        ("ts_rows", "SELECT i FROM z WHERE TRY_CAST(s_ts AS TIMESTAMP) IS NOT NULL", None),
        ("ts_grp", "SELECT g, count(*) FROM z WHERE TRY_CAST(s_ts AS TIMESTAMP) IS NOT NULL GROUP BY g", None),
        ("multi_same_col", "SELECT i FROM z WHERE TRY_CAST(s_multi AS INTEGER) IS NOT NULL AND TRY_CAST(s_multi AS INTERVAL) IS NOT NULL", 0),
        ("bare_then_cast", "SELECT i FROM z WHERE s_iv IS NOT NULL AND TRY_CAST(s_iv AS INTERVAL) IS NOT NULL", 75),
        ("cast_then_bare", "SELECT i FROM z WHERE TRY_CAST(s_iv AS INTERVAL) IS NOT NULL AND s_iv IS NOT NULL", 75),
        ("strict_eq_then_cast", "SELECT i FROM z WHERE s_iv = 'invalid' AND TRY_CAST(s_iv AS INTERVAL) IS NOT NULL", 0),
        ("nullable_and_cast", "SELECT i FROM z WHERE s_null IS NOT NULL AND TRY_CAST(s_null AS INTERVAL) IS NOT NULL", None),
        ("bare_and_widen", "SELECT i FROM z WHERE i IS NOT NULL AND CAST(i AS BIGINT) IS NOT NULL AND s_iv IS NOT NULL", 257),
    ]
    strict_int_sql = "SELECT count(*) FROM z WHERE CAST(s_int AS INTEGER) IS NOT NULL"
    strict_iv_sql = "SELECT count(*) FROM z WHERE CAST(s_iv AS INTERVAL) IS NOT NULL"

    expected_map = {}
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        for name, sql, exp_len in queries:
            rows = _sorted_rows(cpu.execute(sql).fetchall())
            if exp_len is not None:
                assert len(rows) == exp_len, (name, len(rows))
            expected_map[name] = rows
        with pytest.raises(duckdb.ConversionException):
            cpu.execute(strict_int_sql).fetchall()
        with pytest.raises(duckdb.ConversionException):
            cpu.execute(strict_iv_sql).fetchall()

    db = _make_consumer(ref_db, archive, tmp_path / f"ds{int(disabled)}")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(str(db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        ev0 = int(tenzza.storage_stats(gpu)["eviction_count"])
        for name, sql, _ in queries:
            _run_checked(
                gpu, sql, expected_map[name], ev0, f"{name} ds={int(disabled)}", unordered=True
            )
        with pytest.raises(duckdb.ConversionException):
            gpu.execute(strict_int_sql).fetchall()
        with pytest.raises(
            duckdb.NotImplementedException,
            match=r"UNSUPPORTED_GPU_CAST: VARCHAR -> INTERVAL",
        ):
            gpu.execute(strict_iv_sql).fetchall()

    with tenzza.connect(str(db), mode="auto", device=device, read_only=True, cpu_threads=2) as auto_con:
        auto_con.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        with pytest.raises(duckdb.ConversionException):
            auto_con.execute(strict_iv_sql).fetchall()


@pytest.mark.parametrize("n", [120_000, 160_000, 1_200_000])
@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize(
    "pred_kind,pred_sql",
    [
        ("gt", "TRY_CAST(s AS INTERVAL) > INTERVAL '0 days'"),
        ("is_not_null", "TRY_CAST(s AS INTERVAL) IS NOT NULL"),
    ],
)
def test_checked_interval_filter_masks_hot_cold_tzdb(
    tmp_path, monkeypatch, source_cache, n, disabled, pred_kind, pred_sql
):
    device = _gpu_device()
    ref_db, archive = _get_interval_source(source_cache, n, device)
    pass_sql = f"SELECT i FROM z WHERE a < 25 AND {pred_sql} ORDER BY i"
    fail_sql = f"SELECT i FROM z WHERE a < 26 AND {pred_sql} ORDER BY i"

    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        expected = cpu.execute(pass_sql).fetchall()
        assert len(expected) == n // 4, (n, pred_kind, len(expected))
        with pytest.raises(duckdb.InvalidInputException):
            cpu.execute(fail_sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")

    pass_db = _make_consumer(ref_db, archive, tmp_path / f"pass_{n}_{pred_kind}_ds{int(disabled)}")
    with tenzza.connect(str(pass_db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        pre = tenzza.storage_stats(gpu)
        ev0, res0 = int(pre["eviction_count"]), int(pre["resident_bytes"])
        warm_ss = _run_checked(gpu, _WARM_SQL, None, ev0, f"warm n={n} {pred_kind} ds={int(disabled)}")
        assert int(warm_ss["resident_bytes"]) > res0, (warm_ss, res0)
        _run_checked(gpu, pass_sql, expected, ev0, f"cold n={n} {pred_kind} ds={int(disabled)}")
        _run_checked(gpu, pass_sql, expected, ev0, f"warm_repeat n={n} {pred_kind} ds={int(disabled)}")
        with pytest.raises(duckdb.InvalidInputException):
            gpu.execute(fail_sql).fetchall()

    fail_db = _make_consumer(ref_db, archive, tmp_path / f"fail_{n}_{pred_kind}_ds{int(disabled)}")
    with tenzza.connect(str(fail_db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        pre = tenzza.storage_stats(gpu)
        ev0, res0 = int(pre["eviction_count"]), int(pre["resident_bytes"])
        warm_ss = _run_checked(gpu, _WARM_SQL, None, ev0, f"warm_fail n={n} {pred_kind} ds={int(disabled)}")
        assert int(warm_ss["resident_bytes"]) > res0, (warm_ss, res0)
        with pytest.raises(duckdb.InvalidInputException):
            gpu.execute(fail_sql).fetchall()
