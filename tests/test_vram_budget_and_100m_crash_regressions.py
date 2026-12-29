# SPDX-License-Identifier: Apache-2.0
"""Regression tests for VRAM residency/compaction and 100M crash fixes (R5-Fix-C).

Covers:
  1. Multi-column grouped COUNT(DISTINCT s1), COUNT(DISTINCT s2) over .tzdb
     VARCHAR columns with small-domain integer group keys (RunDenseDirectSlotPath
     h_meta clobber SEGFAULT regression), in both default and
     TENZZA_DISABLE_SPECIALIZATIONS=1 modes.
  2. High-group-count GROUP BY s, ARG_MAX(v, o) / ARG_MIN(v, o) exceeding initial
     group & VARCHAR output buffers (ops_agg_ext.cpp retry & fail-closed regression).
  3. Wide VARCHAR FIRST_VALUE(s) / MIN(s) / MAX(s) window queries exercising
     window VARCHAR buffer growth + exact DuckDB CPU parity.
  4. High-cardinality SELECT DISTINCT s LIMIT 10 and SELECT s, COUNT(*) GROUP BY s
     across AUTO / l2_radix / a5_radix_partitioned (L2 radix VARCHAR shortage
     out_num_groups==0 INVALID_ARG regression).
  5. Cross-RG LocalDict compaction parity (NULL, '', LIKE SWAR, GROUP BY,
     COUNT(DISTINCT)) + VRAM budget eviction truthfulness (tiny budget truthfully
     increments eviction_count > 0; sufficient budget keeps eviction_count == 0).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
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
    reason="VRAM budget and 100M crash regression suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]}\nexpected={expected[:10]}"
    )
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for ci, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(ev):
                    assert math.isnan(av), f"{ctx}: row {idx} col {ci}: {av!r} != NaN"
                else:
                    assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                        f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                    )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _create_shell_db(shell_db: Path, ref_db: Path, table_name: str) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
    )
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute(f"CREATE TABLE {table_name} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _export_companion_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = 16384
) -> Path:
    _create_shell_db(shell_db, ref_db, table_name)
    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=device, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    finally:
        writer.close()
    return tzdb_path


def _build_crash_regression_db(db_path: Path, n_rows: int = 320_000) -> None:
    """Build a multi-RG table exercising all 4 crash regression shapes."""
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE hits_mini AS
            SELECT
                (i * 1000003 + 17)::BIGINT AS WatchID,
                (15900 + (i % 17))::INTEGER AS EventDate,
                (1373600000 + ((i * 2654435761) % {n_rows}))::BIGINT AS EventTime,
                (i % 9)::SMALLINT AS AdvEngineID,
                CASE
                    WHEN i % 97 = 0 THEN NULL
                    WHEN i % 43 = 0 THEN ''
                    ELSE 'https://example.org/p/' || ((i * 7919) % 75000)::VARCHAR || '/' ||
                         repeat('u', 48 + (i % 32))
                END AS URL,
                CASE
                    WHEN i % 89 = 0 THEN NULL
                    WHEN i % 53 = 0 THEN ''
                    ELSE 'Article Title #' || ((i * 6271) % 60000)::VARCHAR || ' - ' ||
                         repeat('t', 32 + (i % 24))
                END AS Title,
                CASE
                    WHEN i % 71 = 0 THEN NULL
                    WHEN i % 3 = 0 THEN ''
                    ELSE 'query_phrase_' || ((i * 4999) % 55000)::VARCHAR || '_' ||
                         repeat('q', 28 + (i % 20))
                END AS SearchPhrase
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def _build_compaction_and_eviction_db(db_path: Path, n_rows: int = 600_000) -> None:
    """Build a multi-RG table whose VARCHAR columns exceed 32 MiB local-dict bytes
    with heavy cross-RG duplication to trigger GPU cross-RG LocalDict compaction
    and test budget eviction truthfulness."""
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE compact_tbl AS
            SELECT
                i::BIGINT AS id,
                (i % 32)::INTEGER AS grp,
                (hash(i) & 281474976710655)::BIGINT AS metric_a,
                (hash(i + 1000000) & 281474976710655)::BIGINT AS metric_b,
                (hash(i + 2000000) & 281474976710655)::BIGINT AS metric_c,
                CASE
                    WHEN i % 101 = 0 THEN NULL
                    WHEN i % 59 = 0 THEN ''
                    WHEN i % 17 = 0 THEN 'https://needle.example.com/item/' ||
                         (i % 18000)::VARCHAR || '/' || repeat('x', 110)
                    ELSE 'https://shared.example.com/page/' ||
                         (i % 24000)::VARCHAR || '/' || repeat('a', 120)
                END AS big_url,
                CASE
                    WHEN i % 83 = 0 THEN NULL
                    WHEN i % 47 = 0 THEN ''
                    ELSE 'Shared Banner Title ' || (i % 20000)::VARCHAR || ' ' ||
                         repeat('b', 110)
                END AS big_title
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


@pytest.fixture(scope="module")
def crash_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("r5c_crashes")
    ref_db = base / "hits_mini_ref.db"
    shell_db = base / "hits_mini_tzdb.db"
    _build_crash_regression_db(ref_db)
    _export_companion_tzdb(ref_db, shell_db, "hits_mini", _GPU_DEVICE, rg_size=16384)
    return ref_db, shell_db


def test_crash1_multi_varchar_count_distinct_grouped_dense_slots(
    crash_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for Crash #1: multi-column grouped COUNT(DISTINCT URL),
    COUNT(DISTINCT Title) over small-domain integer group key (RunDenseDirectSlotPath
    sc.h_meta()+256 clobber SEGFAULT)."""
    ref_db, shell_db = crash_fixture
    queries = [
        (
            "single_cd_url",
            "SELECT EventDate, COUNT(DISTINCT URL) "
            "FROM hits_mini GROUP BY EventDate ORDER BY EventDate",
        ),
        (
            "multi_cd_url_title",
            "SELECT EventDate, COUNT(DISTINCT URL), COUNT(DISTINCT Title) "
            "FROM hits_mini GROUP BY EventDate ORDER BY EventDate",
        ),
        (
            "multi_cd_three_cols",
            "SELECT EventDate, COUNT(DISTINCT URL), COUNT(DISTINCT Title), "
            "COUNT(DISTINCT SearchPhrase), COUNT(*) "
            "FROM hits_mini GROUP BY EventDate ORDER BY EventDate",
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        for label, db_path in (("tzdb", shell_db), ("duckdb", ref_db)):
            con = tenzza.connect(
                str(db_path), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=2
            )
            try:
                gpu_runs = 0
                for name, sql in queries:
                    st0 = tenzza.status(con)
                    got = con.execute(sql).fetchall()
                    st1 = tenzza.status(con)
                    if int(st1["native_query_executions"]) > int(st0["native_query_executions"]):
                        gpu_runs += 1
                    _assert_rows_equal(
                        got, expected[name], f"[{label} ds={disable_spec}] {name}"
                    )
                assert gpu_runs == len(queries), (
                    f"Expected native GPU execution for all queries ({label} ds={disable_spec}), "
                    f"got {gpu_runs}/{len(queries)}"
                )
            finally:
                con.close()


def test_crash2_high_group_varchar_arg_max_and_arg_min(
    crash_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for Crash #2: GROUP BY SearchPhrase, ARG_MAX(WatchID, EventTime)
    exceeding initial group & VARCHAR buffers (ops_agg_ext.cpp retry logic)."""
    ref_db, shell_db = crash_fixture
    queries = [
        (
            "argmax_ordered_limit",
            "SELECT SearchPhrase, ARG_MAX(WatchID, EventTime) AS w "
            "FROM hits_mini GROUP BY SearchPhrase ORDER BY SearchPhrase NULLS LAST LIMIT 25",
        ),
        (
            "argmin_argmax_multi",
            "SELECT SearchPhrase, ARG_MIN(WatchID, EventTime), ARG_MAX(WatchID, EventTime), COUNT(*) "
            "FROM hits_mini GROUP BY SearchPhrase ORDER BY SearchPhrase NULLS LAST LIMIT 25",
        ),
        (
            "argmax_url_high_card",
            "SELECT URL, ARG_MAX(WatchID, EventTime) "
            "FROM hits_mini GROUP BY URL ORDER BY URL NULLS LAST LIMIT 20",
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=2
        )
        try:
            for name, sql in queries:
                got = con.execute(sql).fetchall()
                _assert_rows_equal(got, expected[name], f"[tzdb ds={disable_spec}] {name}")
            # Verify connection is healthy (no fatal DB invalidation) after all queries.
            assert con.execute("SELECT COUNT(*) FROM hits_mini").fetchone()[0] == 320_000
        finally:
            con.close()


def test_crash3_wide_varchar_window_first_value_and_min(
    crash_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for Crash #3: wide VARCHAR FIRST_VALUE/MIN/MAX window queries
    requiring output VARCHAR buffer growth without fatal InternalException."""
    ref_db, shell_db = crash_fixture
    queries = [
        (
            "first_value_url_window",
            "SELECT WatchID, FIRST_VALUE(URL) OVER "
            "(PARTITION BY AdvEngineID ORDER BY EventTime, WatchID) AS fv "
            "FROM hits_mini ORDER BY WatchID LIMIT 50",
        ),
        (
            "min_max_url_window",
            "SELECT WatchID, "
            "MIN(URL) OVER (PARTITION BY AdvEngineID ORDER BY EventTime, WatchID) AS mn, "
            "MAX(Title) OVER (PARTITION BY AdvEngineID ORDER BY EventTime, WatchID) AS mx "
            "FROM hits_mini ORDER BY WatchID LIMIT 50",
        ),
        (
            "first_value_url_full_agg",
            "SELECT COUNT(fv), MIN(fv), MAX(fv) FROM ("
            "  SELECT FIRST_VALUE(URL) OVER (PARTITION BY AdvEngineID ORDER BY EventTime, WatchID) AS fv "
            "  FROM hits_mini"
            ") sub",
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con = tenzza.connect(
            str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=2
        )
        try:
            for name, sql in queries:
                got = con.execute(sql).fetchall()
                _assert_rows_equal(got, expected[name], f"[tzdb ds={disable_spec}] {name}")
            assert con.execute("SELECT COUNT(*) FROM hits_mini").fetchone()[0] == 320_000
        finally:
            con.close()


def test_crash4_high_card_varchar_distinct_and_groupby_l2_radix(
    crash_fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for Crash #4: SELECT DISTINCT URL LIMIT 10 and
    SELECT URL, COUNT(*) GROUP BY URL across AUTO, l2_radix, and
    a5_radix_partitioned without INVALID_ARG."""
    ref_db, shell_db = crash_fixture
    queries = [
        (
            "distinct_url_count",
            "SELECT COUNT(*) FROM (SELECT DISTINCT URL FROM hits_mini) sub",
        ),
        (
            "groupby_url_count_top",
            "SELECT URL, COUNT(*) AS c FROM hits_mini "
            "GROUP BY URL ORDER BY c DESC, URL NULLS LAST LIMIT 25",
        ),
        (
            "groupby_url_full_check",
            "SELECT COUNT(*), SUM(c) FROM ("
            "  SELECT URL, COUNT(*) AS c FROM hits_mini GROUP BY URL"
            ") sub",
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for variant in ("", "agg.l2_radix", "agg.a5_radix_partitioned"):
        if variant:
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", variant)
        else:
            monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        con = tenzza.connect(
            str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True, cpu_threads=2
        )
        try:
            # LIMIT 10 without ORDER BY must succeed and return 10 distinct valid values.
            lim10 = con.execute("SELECT DISTINCT URL FROM hits_mini LIMIT 10").fetchall()
            assert len(lim10) == 10
            assert len(set(lim10)) == 10
            for name, sql in queries:
                got = con.execute(sql).fetchall()
                _assert_rows_equal(got, expected[name], f"[variant={variant or 'auto'}] {name}")
        finally:
            con.close()


def test_cross_rg_localdict_compaction_parity_and_eviction_truthfulness(
    tmp_path: Path,
) -> None:
    """Verify:
      1. Cross-RG LocalDict compaction preserves 100% DuckDB CPU parity across
         NULL, empty string '', SWAR LIKE, GROUP BY, and COUNT(DISTINCT).
      2. Under a tight artificial TENZZA_VRAM_BUDGET_MB, real base-column evictions
         still truthfully increment storage_stats['eviction_count'] > 0, while
         under a sufficient budget eviction_count == 0.
    """
    ref_db = tmp_path / "compact_ref.db"
    shell_db = tmp_path / "compact_tzdb.db"
    _build_compaction_and_eviction_db(ref_db)
    _export_companion_tzdb(ref_db, shell_db, "compact_tbl", _GPU_DEVICE, rg_size=16384)

    queries = [
        ("cd_big_url", "SELECT COUNT(DISTINCT big_url) FROM compact_tbl"),
        ("cd_big_title", "SELECT COUNT(DISTINCT big_title) FROM compact_tbl"),
        ("null_empty_url", "SELECT COUNT(*) FILTER (WHERE big_url IS NULL), "
                           "COUNT(*) FILTER (WHERE big_url = '') FROM compact_tbl"),
        ("like_needle", "SELECT COUNT(*) FROM compact_tbl WHERE big_url LIKE '%needle.example.com%'"),
        ("groupby_top", "SELECT big_url, COUNT(*) AS c FROM compact_tbl "
                        "GROUP BY big_url ORDER BY c DESC, big_url NULLS LAST LIMIT 15"),
        ("grp_cd_multi", "SELECT grp, COUNT(DISTINCT big_url), COUNT(DISTINCT big_title) "
                         "FROM compact_tbl GROUP BY grp ORDER BY grp"),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    worker = """
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
db_path = sys.argv[2]
device = sys.argv[3]
queries = json.loads(sys.argv[4])
sys.path.insert(0, str(root / "python"))
sys.path.insert(0, str(root))
import tenzza

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True, cpu_threads=2)
try:
    results = {}
    for name, sql in queries:
        results[name] = [list(r) for r in con.execute(sql).fetchall()]
    # Touch fixed columns too so resident footprint exceeds 16 MiB and stresses tiny budgets truthfully.
    sums = con.execute(
        "SELECT SUM(metric_a), SUM(metric_b), SUM(metric_c) FROM compact_tbl"
    ).fetchone()
    results["fixed_sums"] = [int(x) for x in sums]
    sstats = tenzza.storage_stats(con)
    print(json.dumps({"results": results, "storage_stats": sstats}))
finally:
    con.close()
"""

    def _run_subproc(budget_mb: int) -> dict[str, Any]:
        env = dict(os.environ)
        env["TENZZA_VRAM_BUDGET_MB"] = str(budget_mb)
        env.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)
        env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)])
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                worker,
                str(PROJECT_ROOT),
                str(shell_db),
                _GPU_DEVICE,
                json.dumps(queries),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Subprocess failed under TENZZA_VRAM_BUDGET_MB={budget_mb} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # 1. Generous budget: compacted working set (~15 MiB) fits easily with 0 evictions.
    generous = _run_subproc(1024)
    for name, _sql in queries:
        got = [tuple(r) for r in generous["results"][name]]
        _assert_rows_equal(got, expected[name], f"[budget=1024MB] {name}")
    gen_stats = generous["storage_stats"]
    assert int(gen_stats["eviction_count"]) == 0, f"Expected 0 evictions under 1024MB: {gen_stats}"
    assert int(gen_stats["resident_bytes"]) > 0, f"Expected resident GPU columns: {gen_stats}"
    # Uncompacted 37 RGs x ~3.5 MiB/RG would exceed ~80 MiB; compacted total must stay compact.
    assert int(gen_stats["resident_bytes"]) < 64 * 1024 * 1024, (
        f"Expected cross-RG compaction to keep resident_bytes < 64 MiB, got {gen_stats}"
    )

    # 2. Tiny budget (16 MiB -> store budget 16 MiB): must still truthfully evict base columns!
    tiny = _run_subproc(16)
    for name, _sql in queries:
        got = [tuple(r) for r in tiny["results"][name]]
        _assert_rows_equal(got, expected[name], f"[budget=16MB] {name}")
    tiny_stats = tiny["storage_stats"]
    assert int(tiny_stats["eviction_count"]) > 0, (
        f"Anti-faking check: expected truthful eviction_count > 0 under tiny 16MB budget, "
        f"got {tiny_stats}"
    )


def test_multithread_scratch_growth_dynamic_budget_drop_trim(tmp_path: Path) -> None:
    """Regression: multi-thread ScratchArenaPool growth followed by dynamic
    tenzza_mem_set_budget(256 MiB) must promptly trim idle scratch slots so
    scratch_live_bytes drops well below budget/4 and subsequent GPU joins succeed
    with exact DuckDB parity and zero leaks."""
    ref_db = tmp_path / "scratch_trim_ref.db"
    shell_db = tmp_path / "scratch_trim_tzdb.db"

    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE trim_fact AS
            SELECT
                i::BIGINT AS id,
                (i % 10000)::INTEGER AS dim_id,
                ((i * 2654435761) % 65536)::BIGINT AS high_ndv_k,
                CAST(((i % 2003) - 1000) * 0.25 AS DOUBLE) AS metric,
                ((i * 31) % 1000000)::BIGINT AS payload_i64
            FROM range(180000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    _export_companion_tzdb(ref_db, shell_db, "trim_fact", _GPU_DEVICE, rg_size=32768)
    dim_sql = """
        CREATE TABLE trim_dim AS
        SELECT
            i::INTEGER AS dim_id,
            (i % 32)::SMALLINT AS region_id,
            'region_' || (i % 32)::VARCHAR AS region_name,
            CAST((i % 97) * 1.5 AS DOUBLE) AS weight
        FROM range(10000) t(i);
        CHECKPOINT;
    """
    for db_path in (ref_db, shell_db):
        c = duckdb.connect(str(db_path), config={"threads": "2"})
        try:
            c.execute(dim_sql)
        finally:
            c.close()

    join_sql = (
        "SELECT d.region_id, COUNT(*) AS c, AVG(f.metric) AS a "
        "FROM trim_fact f JOIN trim_dim d ON f.dim_id = d.dim_id "
        "GROUP BY d.region_id ORDER BY d.region_id ASC"
    )
    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected_join = oracle.execute(join_sql).fetchall()
    finally:
        oracle.close()

    worker = """
import ctypes, json, sys, threading
from pathlib import Path

root = Path(sys.argv[1])
db_path = sys.argv[2]
device = sys.argv[3]
join_sql = sys.argv[4]
sys.path.insert(0, str(root / "python"))
sys.path.insert(0, str(root))
import tenzza

def _set_budget(budget_bytes: int) -> None:
    lib_path = root / "engine" / "build" / "libtenzza_engine.so"
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.tenzza_mem_set_budget
    fn.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    fn.restype = ctypes.c_int32
    rc = int(fn(0, int(budget_bytes)))
    assert rc == 0, f"tenzza_mem_set_budget failed: rc={rc}"

def _mem_stats(con) -> dict:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchone()))

# 1. Warm multiple ScratchArenaPool FAST + HEAVY slots concurrently across 10 threads.
errors = []
barrier = threading.Barrier(10)
def _thread_work(tid: int) -> None:
    try:
        with tenzza.connect(db_path, mode="gpu", device=device, read_only=True, cpu_threads=2) as tc:
            barrier.wait(timeout=30)
            for _ in range(3):
                tc.execute(
                    "SELECT high_ndv_k, COUNT(*) AS c, SUM(payload_i64) AS s "
                    "FROM trim_fact GROUP BY high_ndv_k ORDER BY s DESC LIMIT 10"
                ).fetchall()
                tc.execute(
                    "SELECT COUNT(*), AVG(metric) FROM trim_fact WHERE payload_i64 >= 50000"
                ).fetchall()
    except Exception as exc:
        errors.append(f"tid={tid}: {exc!r}")

threads = [threading.Thread(target=_thread_work, args=(t,)) for t in range(10)]
for t in threads:
    t.start()
for t in threads:
    t.join(timeout=120)
assert not errors, f"Concurrent warmup failed: {errors}"

budget_256m = 256 * 1024 * 1024
try:
    with tenzza.connect(db_path, mode="gpu", device=device, read_only=True, cpu_threads=2) as con:
        before_stats = _mem_stats(con)
        _set_budget(budget_256m)
        after_drop_stats = _mem_stats(con)

        st0 = tenzza.status(con)
        got = con.execute(join_sql).fetchall()
        st1 = tenzza.status(con)
        after_join_stats = _mem_stats(con)
        print(json.dumps({
            "before_stats": before_stats,
            "after_drop_stats": after_drop_stats,
            "after_join_stats": after_join_stats,
            "native_delta": int(st1["native_query_executions"]) - int(st0["native_query_executions"]),
            "rows": [list(r) for r in got],
        }))
finally:
    _set_budget(0)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)])
    proc = subprocess.run(
        [sys.executable, "-B", "-c", worker, str(PROJECT_ROOT), str(shell_db), _GPU_DEVICE, join_sql],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Scratch trim regression subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    budget_256m = 256 * 1024 * 1024
    before_scratch = int(payload["before_stats"]["scratch_live_bytes"])
    after_drop_scratch = int(payload["after_drop_stats"]["scratch_live_bytes"])
    after_join_stats = payload["after_join_stats"]

    assert before_scratch > 0, f"Expected warmed scratch before budget drop: {payload['before_stats']}"
    assert after_drop_scratch <= budget_256m // 4, (
        f"Expected scratch_live_bytes <= 64 MiB immediately after 256 MiB budget drop, "
        f"got before={before_scratch}, after={after_drop_scratch}"
    )
    assert int(payload["native_delta"]) > 0, f"Expected native GPU execution: {payload}"
    _assert_rows_equal([tuple(r) for r in payload["rows"]], expected_join, "scratch_trim_join")
    assert int(after_join_stats["query_live_bytes"]) == 0, after_join_stats
    assert int(after_join_stats.get("host_spill_live_bytes", 0)) == 0, after_join_stats
    assert int(after_join_stats["store_pinned_bytes"]) == 0, after_join_stats
    assert int(after_join_stats["effective_budget_bytes"]) <= budget_256m, after_join_stats


def test_tight_vram_join_child0_store_ref_pinned_across_child1_eviction(tmp_path: Path) -> None:
    """Regression: under a tight VRAM budget where Child 1 genuinely triggers
    Tier-2 GpuColumnStore eviction mid-query, Child 0's resident StoreRef columns
    must stay pinned across both build-first SIP join, materialized join
    (TENZZA_DISABLE_SPECIALIZATIONS=1), and SET_OP without TENZZA_JOIN_ERR_INVALID_ARG
    or pin leaks."""
    ref_db = tmp_path / "pin_evict_ref.db"
    shell_db = tmp_path / "pin_evict_tzdb.db"

    wide_exprs = ",\n            ".join(
        f"md5((i + {k * 1_000_000})::VARCHAR) || md5((i + {k * 1_000_000 + 1})::VARCHAR) "
        f"|| md5((i + {k * 1_000_000 + 2})::VARCHAR) AS w{k}"
        for k in range(6)
    )
    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE pin_fact AS
            SELECT
                i::BIGINT AS id,
                (i % 10000)::INTEGER AS dim_id,
                CAST(((i % 2003) - 1000) * 0.25 AS DOUBLE) AS metric,
                {wide_exprs}
            FROM range(260000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    _export_companion_tzdb(ref_db, shell_db, "pin_fact", _GPU_DEVICE, rg_size=32768)
    dim_sql = """
        CREATE TABLE pin_dim AS
        SELECT
            i::INTEGER AS dim_id,
            (i % 32)::SMALLINT AS region_id,
            'region_' || (i % 32)::VARCHAR AS region_name,
            CAST((i % 97) * 1.5 AS DOUBLE) AS weight
        FROM range(10000) t(i);
        CHECKPOINT;
    """
    for db_path in (ref_db, shell_db):
        c = duckdb.connect(str(db_path), config={"threads": "2"})
        try:
            c.execute(dim_sql)
        finally:
            c.close()

    queries = [
        (
            "sip_join_under_eviction",
            "SELECT d.region_id, d.region_name, COUNT(*) AS c, SUM(f.metric * d.weight) AS s "
            "FROM pin_fact f JOIN pin_dim d ON f.dim_id = d.dim_id "
            "WHERE f.w0 LIKE '%a%' OR f.w1 LIKE '%b%' OR f.w2 LIKE '%c%' "
            "GROUP BY d.region_id, d.region_name ORDER BY d.region_id ASC",
        ),
        (
            "mat_join_under_eviction",
            "SELECT d.region_id, COUNT(*) AS c, AVG(f.metric) AS a "
            "FROM pin_fact f JOIN pin_dim d ON f.dim_id = d.dim_id "
            "WHERE f.w3 LIKE '%1%' OR f.w4 LIKE '%2%' OR f.w5 LIKE '%3%' "
            "GROUP BY d.region_id ORDER BY d.region_id ASC",
        ),
        (
            "setop_union_under_eviction",
            "SELECT COUNT(*) FROM ("
            "  SELECT dim_id FROM pin_dim "
            "  UNION "
            "  SELECT dim_id FROM pin_fact WHERE w0 LIKE '%f%' OR w5 LIKE '%e%'"
            ") u",
        ),
    ]
    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    worker = """
import json, os, sys
from pathlib import Path

root = Path(sys.argv[1])
db_path = sys.argv[2]
device = sys.argv[3]
queries = json.loads(sys.argv[4])
sys.path.insert(0, str(root / "python"))
sys.path.insert(0, str(root))
import tenzza

with tenzza.connect(db_path, mode="gpu", device=device, read_only=True, cpu_threads=2) as con:
    # Fill resident store close to the 96 MiB budget before joining so Child 1's cold column
    # loads are guaranteed to trigger Tier-2 store eviction while Child 0 holds StoreRefs.
    con.execute(
        "SELECT COUNT(*) FROM pin_fact "
        "WHERE w0 LIKE '%0%' OR w1 LIKE '%1%' OR w2 LIKE '%2%' OR w3 LIKE '%3%'"
    ).fetchall()
    evict_before = int(tenzza.storage_stats(con)["eviction_count"])
    results = {}
    gpu_runs = 0
    for name, sql in queries:
        if name == "mat_join_under_eviction":
            os.environ["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
        else:
            os.environ.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
        st0 = tenzza.status(con)
        rows = con.execute(sql).fetchall()
        st1 = tenzza.status(con)
        if int(st1["native_query_executions"]) > int(st0["native_query_executions"]):
            gpu_runs += 1
        results[name] = [list(r) for r in rows]
    os.environ.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    evict_after = int(tenzza.storage_stats(con)["eviction_count"])
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    mstats = dict(zip([d[0] for d in cur.description], cur.fetchone()))
    print(json.dumps({
        "results": results,
        "gpu_runs": gpu_runs,
        "evict_before": evict_before,
        "evict_after": evict_after,
        "mstats": mstats,
    }))
"""
    env = dict(os.environ)
    # 96 MiB budget (~72 MiB store budget) forces genuine Tier-2 store eviction mid-join
    # even with zero idle ScratchArenaPool bloat.
    env["TENZZA_VRAM_BUDGET_MB"] = "96"
    env["TENZZA_GPU_STORE_BUDGET_BYTES"] = str(72 * 1024 * 1024)
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)])
    proc = subprocess.run(
        [sys.executable, "-B", "-c", worker, str(PROJECT_ROOT), str(shell_db), _GPU_DEVICE, json.dumps(queries)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Tight-VRAM join StoreRef pin regression failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert int(payload["gpu_runs"]) == len(queries), f"Expected GPU execution for all queries: {payload}"
    assert int(payload["evict_after"]) > int(payload["evict_before"]), (
        f"Expected Tier-2 store eviction to fire mid-join/setop, got "
        f"before={payload['evict_before']}, after={payload['evict_after']}"
    )
    for name, _sql in queries:
        _assert_rows_equal([tuple(r) for r in payload["results"][name]], expected[name], name)
    mstats = payload["mstats"]
    assert int(mstats["query_live_bytes"]) == 0, mstats
    assert int(mstats.get("host_spill_live_bytes", 0)) == 0, mstats
    assert int(mstats["store_pinned_bytes"]) == 0, mstats
