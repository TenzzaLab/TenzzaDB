# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Hot+cold predicate intersection regressions on non-streaming TZDB scans."""

import os
from pathlib import Path
import re
import shutil

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

_WARM_SQL = "SELECT sum(hash(a)), sum(hash(i)) FROM z"
_HOST_ROWS_RE = re.compile(r"host_(?:scalar|projection|sort)_rows=[1-9]")

# Pairwise matrix across 100k/131072 boundaries, 4/5/25/50% selectivity,
# nullable/empty/LIKE/IS NULL cold string predicates, and both DS=0 and DS=1.
_MATRIX = [
    (99_999, 4, "s = 'x'", False), (99_999, 25, "s = ''", True),
    (99_999, 50, "s LIKE '%ng%'", False), (100_000, 4, "s IS NULL", True),
    (100_000, 5, "s = 'x'", False), (100_000, 25, "s LIKE '%ng%'", True),
    (100_000, 50, "s = ''", False), (120_000, 4, "s = ''", True),
    (120_000, 5, "s LIKE '%ng%'", False), (120_000, 50, "s = 'x'", True),
    (131_071, 5, "s = ''", False), (131_071, 25, "s = 'x'", True),
    (131_071, 50, "s IS NULL", True), (131_072, 4, "s LIKE '%ng%'", False),
    (131_072, 5, "s IS NULL", True), (131_072, 25, "s IS NULL", False),
]


def _gpu_device() -> str:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


@pytest.fixture(scope="module")
def source_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("tzdb_pred_intersect"), {}


def _get_source(cache_pair, n: int, with_empty: bool, device: str) -> tuple[Path, Path]:
    root, cache = cache_pair
    key = (n, with_empty)
    if key not in cache:
        src_dir = root / f"n{n}_{int(with_empty)}"
        src_dir.mkdir(parents=True, exist_ok=True)
        ref_db, archive = src_dir / "ref.db", src_dir / "source.tzdb"
        extra = "WHEN i % 11 = 0 THEN '' " if with_empty else ""
        with duckdb.connect(str(ref_db), config={"threads": 2}) as cpu:
            cpu.execute(
                f"CREATE TABLE z AS SELECT i, i % 100 AS a, CASE WHEN i % 3 = 0 THEN 'x' "
                f"WHEN i % 7 = 0 THEN NULL {extra}ELSE 'longer' END AS s FROM range({n}) t(i)"
            )
            cpu.execute("CHECKPOINT")
        quoted = str(archive).replace("'", "''")
        with tenzza.connect(str(ref_db), mode="auto", device=device, read_only=True, cpu_threads=2) as w:
            w.execute(f"COPY z TO '{quoted}' (FORMAT tenzza)")
        cache[key] = (ref_db, archive)
    return cache[key]


def _make_consumer(ref_db: Path, archive: Path, case_dir: Path) -> Path:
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
        assert actual == expected, (ctx, len(actual), len(expected), actual[:5], expected[:5])
    return ss


def _exercise_hot_cold(tmp_path: Path, monkeypatch, source_cache, n: int, with_empty: bool, sql: str, disabled: bool) -> None:
    device = _gpu_device()
    ref_db, archive = _get_source(source_cache, n, with_empty, device)
    with duckdb.connect(str(ref_db), read_only=True, config={"threads": 2}) as cpu:
        expected = cpu.execute(sql).fetchall()
    assert expected and (len(expected) > 1 or expected[0][0] > 0), (sql, expected)
    db = _make_consumer(ref_db, archive, tmp_path)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(str(db), mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        pre = tenzza.storage_stats(gpu)
        ev0, res0 = int(pre["eviction_count"]), int(pre["resident_bytes"])
        warm_ss = _run_checked(gpu, _WARM_SQL, None, ev0, f"warm n={n} ds={int(disabled)}")
        assert int(warm_ss["resident_bytes"]) > res0, (warm_ss, res0)
        _run_checked(gpu, sql, expected, ev0, f"cold n={n} ds={int(disabled)} sql={sql}")
        _run_checked(gpu, sql, expected, ev0, f"repeat n={n} ds={int(disabled)} sql={sql}")


@pytest.mark.parametrize("disabled", [False, True])
def test_hot_cold_exact_ordered_rows(tmp_path, monkeypatch, source_cache, disabled):
    sql = "SELECT i FROM z WHERE a < 25 AND s = 'x' ORDER BY i"
    _exercise_hot_cold(tmp_path, monkeypatch, source_cache, 120_000, False, sql, disabled)


@pytest.mark.parametrize("n,sel,pred,disabled", _MATRIX)
def test_hot_cold_intersection_matrix(tmp_path, monkeypatch, source_cache, n, sel, pred, disabled):
    sql = f"SELECT count(*), sum(i), sum(hash(i)) FROM z WHERE a < {sel} AND {pred}"
    _exercise_hot_cold(tmp_path, monkeypatch, source_cache, n, True, sql, disabled)
