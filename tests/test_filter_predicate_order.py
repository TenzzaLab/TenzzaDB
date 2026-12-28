# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Hot/cold checked filter predicate ordering regressions on non-streaming TZDB scans."""

import os
from pathlib import Path
import re
import shutil

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

_HOST_ROWS_RE = re.compile(r"host_(?:scalar|projection|sort)_rows=[1-9]")

_PRED_ORDERS = (
    ("flag_first", "flag = 'keep' AND CAST(v AS INTEGER) > 0"),
    ("cast_first", "CAST(v AS INTEGER) > 0 AND flag = 'keep'"),
)

_QUERY_FORMS = (
    ("grouped", "SELECT i % 4, count(*) FROM z WHERE {pred} GROUP BY 1 ORDER BY 1"),
    ("count", "SELECT count(*) FROM z WHERE {pred}"),
)


def _gpu_device() -> str:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


@pytest.fixture(scope="module")
def source_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("tzdb_filter_pred_order"), {}


def _get_source(cache_pair, n: int, invalid_live: bool, device: str) -> tuple[Path, Path]:
    root, cache = cache_pair
    key = (n, invalid_live)
    if key not in cache:
        src_dir = root / f"n{n}_bad{int(invalid_live)}"
        src_dir.mkdir(parents=True, exist_ok=True)
        ref_db, archive = src_dir / "ref.db", src_dir / "source.tzdb"
        live_bad = "WHEN i = 0 THEN 'bad' " if invalid_live else ""
        with duckdb.connect(str(ref_db), config={"threads": 2}) as cpu:
            cpu.execute(
                f"CREATE TABLE z AS SELECT i, "
                f"CASE WHEN i % 2 = 0 THEN 'keep' ELSE 'drop' END AS flag, "
                f"CASE {live_bad}WHEN i % 2 = 0 THEN '7' ELSE 'bad' END AS v "
                f"FROM range({n}) t(i)"
            )
            cpu.execute("CHECKPOINT")
        quoted = str(archive).replace("'", "''")
        with tenzza.connect(str(ref_db), mode="auto", device=device, read_only=True, cpu_threads=2) as w:
            w.execute(f"COPY z TO '{quoted}' (FORMAT tenzza)")
        cache[key] = (ref_db, archive)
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


def _run_checked(gpu, sql: str, expected, ev0: int, ctx: str) -> dict[str, object]:
    prev_native = int(tenzza.status(gpu)["native_query_executions"])
    actual = gpu.execute(sql).fetchall()
    st, ss = tenzza.status(gpu), tenzza.storage_stats(gpu)
    assert st["selected_engine"] == "tenzza", (ctx, st)
    assert int(st["native_query_executions"]) > prev_native, (ctx, prev_native, st)
    assert int(st["cpu_fallback_executions"]) == 0, (ctx, st)
    assert not _HOST_ROWS_RE.search(st["support_message"] or ""), (ctx, st)
    assert ss["storage_backend"] == "tzdb" and int(ss["eviction_count"]) == ev0, (ctx, ev0, ss)
    if expected is not None:
        assert actual == expected, (ctx, actual, expected)
    return ss


def _exercise_valid_case(
    tmp_path: Path,
    monkeypatch,
    source_cache,
    n: int,
    warm_col: str,
    disabled: bool,
    extra_queries: tuple[tuple[str, str], ...] = (),
) -> None:
    device = _gpu_device()
    ref_db, archive = _get_source(source_cache, n, False, device)
    queries: list[tuple[str, str]] = [
        (f"{qname}_{pname}", tmpl.format(pred=pred))
        for qname, tmpl in _QUERY_FORMS
        for pname, pred in _PRED_ORDERS
    ]
    queries.extend(extra_queries)

    expected_map = {}
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        for tag, sql in queries:
            rows = cpu.execute(sql).fetchall()
            if n == 131_073 and tag.startswith("grouped_"):
                assert rows == [(0, 32769), (2, 32768)], (tag, rows)
            elif n == 131_073 and tag.startswith("count_"):
                assert rows == [(65537,)], (tag, rows)
            elif n == 131_073 and tag == "multi_unit_mask":
                assert rows == [(45000,)], (tag, rows)
            expected_map[tag] = rows

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    warm_sql = f"SELECT sum(hash({warm_col})), sum(hash(i)) FROM z"

    for tag, sql in queries:
        db = _make_consumer(ref_db, archive, tmp_path / f"{warm_col}_{tag}")
        with tenzza.connect(str(db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
            gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
            pre = tenzza.storage_stats(gpu)
            ev0, res0 = int(pre["eviction_count"]), int(pre["resident_bytes"])
            warm_ss = _run_checked(gpu, warm_sql, None, ev0, f"warm {warm_col} n={n} ds={int(disabled)} {tag}")
            assert int(warm_ss["resident_bytes"]) > res0, (warm_ss, res0)
            _run_checked(gpu, sql, expected_map[tag], ev0, f"cold {warm_col} n={n} ds={int(disabled)} {tag}")
            _run_checked(gpu, sql, expected_map[tag], ev0, f"repeat {warm_col} n={n} ds={int(disabled)} {tag}")


@pytest.mark.parametrize("n", [100_000, 120_000, 131_073, 300_000])
@pytest.mark.parametrize("disabled", [False, True])
def test_cold_protective_predicate_blocks_checked_reorder(tmp_path, monkeypatch, source_cache, n, disabled):
    extra = (
        (
            ("like_prefix_count", "SELECT count(*) FROM z WHERE flag LIKE 'k%' AND CAST(v AS INTEGER) > 0"),
            (
                "multi_unit_mask",
                "SELECT count(*) FROM z WHERE i < 90000 AND substr(flag, 2, 1) = 'e' AND CAST(v AS INTEGER) > 0",
            ),
        )
        if n == 131_073
        else ()
    )
    _exercise_valid_case(tmp_path, monkeypatch, source_cache, n, "v", disabled, extra_queries=extra)


@pytest.mark.parametrize("n", [100_000, 131_073])
@pytest.mark.parametrize("disabled", [False, True])
def test_hot_protective_cold_checked_two_stage(tmp_path, monkeypatch, source_cache, n, disabled):
    _exercise_valid_case(tmp_path, monkeypatch, source_cache, n, "flag", disabled)


@pytest.mark.parametrize("n", [120_000, 131_073])
@pytest.mark.parametrize("warm_col", ["v", "flag"])
@pytest.mark.parametrize("disabled", [False, True])
def test_invalid_live_row_preserves_conversion_error(tmp_path, monkeypatch, source_cache, n, warm_col, disabled):
    device = _gpu_device()
    ref_db, archive = _get_source(source_cache, n, True, device)
    queries = [
        (f"{qname}_{pname}", tmpl.format(pred=pred))
        for qname, tmpl in _QUERY_FORMS
        for pname, pred in _PRED_ORDERS
    ]
    if n == 131_073:
        queries.append(
            (
                "multi_unit_mask",
                "SELECT count(*) FROM z WHERE i < 90000 AND substr(flag, 2, 1) = 'e' AND CAST(v AS INTEGER) > 0",
            )
        )
    masked_narrow_sql = (
        "SELECT count(*) FROM z WHERE i >= 2 AND substr(flag, 2, 1) = 'e' AND CAST(v AS INTEGER) > 0"
        if n == 131_073
        else None
    )
    masked_narrow_expected = None

    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        for _, sql in queries:
            with pytest.raises(duckdb.ConversionException):
                cpu.execute(sql).fetchall()
        if masked_narrow_sql is not None:
            masked_narrow_expected = cpu.execute(masked_narrow_sql).fetchall()
            assert masked_narrow_expected == [(65536,)], masked_narrow_expected

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    warm_sql = f"SELECT sum(hash({warm_col})), sum(hash(i)) FROM z"

    for tag, sql in queries:
        db = _make_consumer(ref_db, archive, tmp_path / f"err_{warm_col}_{tag}")
        with tenzza.connect(str(db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
            gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
            pre = tenzza.storage_stats(gpu)
            ev0, res0 = int(pre["eviction_count"]), int(pre["resident_bytes"])
            warm_ss = _run_checked(gpu, warm_sql, None, ev0, f"warm_err {warm_col} n={n} ds={int(disabled)} {tag}")
            assert int(warm_ss["resident_bytes"]) > res0, (warm_ss, res0)
            with pytest.raises(duckdb.ConversionException):
                gpu.execute(sql).fetchall()
            st = tenzza.status(gpu)
            assert int(st["cpu_fallback_executions"]) == 0, (tag, st)

    if masked_narrow_sql is not None:
        db = _make_consumer(ref_db, archive, tmp_path / f"masked_{warm_col}_multi_unit")
        with tenzza.connect(str(db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
            gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
            pre = tenzza.storage_stats(gpu)
            ev0, res0 = int(pre["eviction_count"]), int(pre["resident_bytes"])
            warm_ss = _run_checked(gpu, warm_sql, None, ev0, f"warm_masked {warm_col} n={n} ds={int(disabled)}")
            assert int(warm_ss["resident_bytes"]) > res0, (warm_ss, res0)
            _run_checked(gpu, masked_narrow_sql, masked_narrow_expected, ev0, f"cold_masked {warm_col} n={n} ds={int(disabled)}")
            _run_checked(gpu, masked_narrow_sql, masked_narrow_expected, ev0, f"repeat_masked {warm_col} n={n} ds={int(disabled)}")
