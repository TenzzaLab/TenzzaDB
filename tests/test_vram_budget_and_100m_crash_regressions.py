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
import shutil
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

    fixed_sums_sql = "SELECT SUM(id), SUM(metric_a), SUM(metric_b), SUM(metric_c) FROM compact_tbl"
    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
        expected_fixed_sums = [int(x) for x in oracle.execute(fixed_sums_sql).fetchone()]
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
    # Touch fixed columns across two queries so resident footprint + next cold load exceeds 16 MiB
    # and truthfully triggers base-column eviction under tight budgets while staying 0 under 1024 MiB.
    con.execute(
        "SELECT SUM(metric_a), SUM(metric_b), SUM(metric_c) FROM compact_tbl"
    ).fetchone()
    sums = con.execute(
        "SELECT SUM(id), SUM(metric_a), SUM(metric_b), SUM(metric_c) FROM compact_tbl"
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
    assert generous["results"]["fixed_sums"] == expected_fixed_sums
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
    assert tiny["results"]["fixed_sums"] == expected_fixed_sums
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
            tc.execute("SET tenzza_scheduler = 'cpu'")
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
        con.execute("SET tenzza_scheduler = 'cpu'")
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


def test_col_fixed_128_store_does_not_leak_query_live_bytes(tmp_path: Path) -> None:
    """Regression (Fix 1): COL_FIXED_128 (INTERVAL / DECIMAL(38,6) / HUGEINT) cached in
    GpuColumnStore must bill only store_live_bytes, leaving query_live_bytes == 0 while
    resident and retiring cleanly on database close across DS=0 and DS=1."""
    db_path = tmp_path / "wide128_ref.db"
    n_rows = 160_000
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE wide128_tbl AS
            SELECT
                i::BIGINT AS id,
                (i % 16)::INTEGER AS grp,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    ELSE INTERVAL ((i % 13) - 6) MONTH
                         + INTERVAL ((i % 29) - 14) DAY
                         + INTERVAL ((i % 997) * 1000) MICROSECOND
                END AS iv,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    ELSE CAST(
                        ((i % 20001) - 10000)::VARCHAR || '.' ||
                        lpad((i % 1000000)::VARCHAR, 6, '0')
                        AS DECIMAL(38,6)
                    )
                END AS dec38,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    ELSE (((i % 10007) - 5003)::HUGEINT * 1000000000000000::HUGEINT) + i::HUGEINT
                END AS h128
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    queries = [
        (
            "grouped_interval_dec38_h128",
            "SELECT grp, COUNT(iv), MIN(iv), MAX(iv), SUM(dec38), AVG(dec38), SUM(h128) "
            "FROM wide128_tbl GROUP BY grp ORDER BY grp",
        ),
        (
            "filtered_interval_dec38",
            "SELECT COUNT(*), COUNT(dec38), SUM(dec38), COUNT(h128), SUM(h128) "
            "FROM wide128_tbl "
            "WHERE iv IS NOT NULL AND dec38 > CAST(0 AS DECIMAL(38,6))",
        ),
    ]
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {
            name: [[[type(v).__name__, str(v)] for v in r] for r in oracle.execute(sql).fetchall()]
            for name, sql in queries
        }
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

def _mem_stats(c):
    cur = c.execute("SELECT * FROM tenzza_memory_stats()")
    return dict(zip([d[0] for d in cur.description], cur.fetchone()))

out = {"runs": {}}
with tenzza.connect(db_path, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as con:
    for ds in ("0", "1"):
        con.execute(f"SET tenzza_disable_specializations = {'true' if ds == '1' else 'false'}")
        run_res = {}
        for name, sql in queries:
            st0 = tenzza.status(con)
            rows = con.execute(sql).fetchall()
            st1 = tenzza.status(con)
            assert int(st1["cpu_fallback_executions"]) == int(st0["cpu_fallback_executions"]), st1
            assert int(st1["native_query_executions"]) > int(st0["native_query_executions"]), st1
            run_res[name] = [[[type(v).__name__, str(v)] for v in r] for r in rows]
        out["runs"][ds] = {
            "results": run_res,
            "mstats": _mem_stats(con),
            "sstats": tenzza.storage_stats(con),
        }

# Opening a fresh read-only connection after closing the prior DB verifies tenzza_base128_retire
# cleanly releases store_live_bytes without leaking query_live_bytes.
with tenzza.connect(":memory:", mode="gpu", device=device, cpu_threads=2) as mem_con:
    out["after_close_mstats"] = _mem_stats(mem_con)

print(json.dumps(out))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)])
    proc = subprocess.run(
        [sys.executable, "-B", "-c", worker, str(PROJECT_ROOT), str(db_path), _GPU_DEVICE, json.dumps(queries)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    for ds in ("0", "1"):
        r = payload["runs"][ds]
        for name, _sql in queries:
            assert r["results"][name] == expected[name], f"[ds={ds}] {name}"
        ms = r["mstats"]
        assert int(ms["query_live_bytes"]) == 0, f"[ds={ds}] leaked query_live_bytes: {ms}"
        assert int(ms["store_live_bytes"]) > 0, f"[ds={ds}] expected resident COL_FIXED_128: {ms}"
        assert int(ms["store_pinned_bytes"]) == 0, ms

    # Verify tenzza_base128_retire released the 3 COL_FIXED_128 columns (>= 3 * n_rows * 16 B)
    # on database close while keeping query_live_bytes == 0.
    open_store_bytes = int(payload["runs"]["0"]["mstats"]["store_live_bytes"])
    after_ms = payload["after_close_mstats"]
    assert int(after_ms["query_live_bytes"]) == 0, after_ms
    assert int(after_ms["store_live_bytes"]) <= open_store_bytes - (3 * n_rows * 16), (
        f"Expected tenzza_base128_retire to free >= {3 * n_rows * 16} bytes of COL_FIXED_128: "
        f"open={open_store_bytes}, after_close={after_ms}"
    )


def test_bitmask_filter_tree_mixed_or_with_regex_and_throwing_guard(tmp_path: Path) -> None:
    """Regression (Fix 2):
      (a) Mixed OR combining masked LIKE/string leaves with non-throwing regexp_matches /
          regexp_full_match / STRLEN preserves exact 3VL parity (NULLs, empty strings)
          with 0 fallbacks on both DS=0 and DS=1.
      (b) Mixed OR/AND with a guarded potentially-throwing CAST never throws on inactive
          dead rows while active invalid rows still raise ConversionException."""
    ref_db = tmp_path / "mixed_or_ref.db"
    shell_db = tmp_path / "mixed_or_tzdb.db"
    n_rows = 160_000
    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE mixed_or_tbl AS
            SELECT
                i::BIGINT AS id,
                (15900 + (i % 20))::INTEGER AS EventDate,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    WHEN i % 29 = 0 THEN ''
                    WHEN i % 5 = 0 THEN 'https://example.org/p/' || ((i * 13) % 4000)::VARCHAR
                    ELSE 'http://plain.net/item/' || ((i * 17) % 4000)::VARCHAR
                END AS URL,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 31 = 0 THEN ''
                    WHEN i % 7 = 0 THEN 'http://ref.example/page_' || ((i * 19) % 3000)::VARCHAR || '.html'
                    ELSE 'http://ref.example/api/' || ((i * 23) % 3000)::VARCHAR || '/' || repeat('r', i % 25)
                END AS Referer,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    WHEN i % 3 = 0 THEN ''
                    WHEN i % 11 = 0 THEN 'AlphaBeta' || ((i % 97) + 1)::VARCHAR
                    WHEN i % 13 = 0 THEN 'onlyletters_' || repeat('a', 5)
                    ELSE '987654'
                END AS SearchPhrase,
                CASE
                    WHEN i % 7 = 0 THEN 'not_an_int'
                    WHEN i % 11 = 0 THEN NULL
                    WHEN i % 5 = 0 THEN '-10'
                    ELSE ((i % 100) + 1)::VARCHAR
                END AS raw_num,
                CASE
                    WHEN i = 12 THEN 'bad_active_int'
                    WHEN i % 7 = 0 THEN 'not_an_int'
                    WHEN i % 11 = 0 THEN NULL
                    ELSE ((i % 100) + 1)::VARCHAR
                END AS raw_num_active_bad
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    _export_companion_tzdb(ref_db, shell_db, "mixed_or_tbl", _GPU_DEVICE, rg_size=16384)

    safe_queries = [
        (
            "mixed_or_with_outer_fixed_and_regex",
            "SELECT COUNT(*), SUM(id), MIN(EventDate), MAX(EventDate) "
            "FROM mixed_or_tbl "
            "WHERE EventDate >= 15910 "
            "  AND (URL LIKE 'https://%' OR Referer LIKE '%.html' "
            "       OR regexp_matches(SearchPhrase, '[A-Za-z]+[0-9]+'))",
            False,
        ),
        (
            "mixed_or_regex_first_s1_profile",
            "SELECT COUNT(*), SUM(id) "
            "FROM mixed_or_tbl "
            "WHERE EventDate >= 15910 "
            "  AND (regexp_matches(SearchPhrase, '[A-Za-z]+[0-9]+') "
            "       OR URL LIKE 'https://%' OR Referer LIKE '%.html')",
            True,
        ),
        (
            "mixed_or_regexp_full_match_s1_profile",
            "SELECT COUNT(*), SUM(id) "
            "FROM mixed_or_tbl "
            "WHERE EventDate >= 15910 "
            "  AND (regexp_full_match(SearchPhrase, '[A-Za-z]+[0-9]+') "
            "       OR URL LIKE 'https://%' OR Referer LIKE '%.html')",
            True,
        ),
        (
            "standalone_mixed_or_regex",
            "SELECT COUNT(*), SUM(id) FROM mixed_or_tbl "
            "WHERE URL LIKE 'https://%' OR Referer LIKE '%.html' "
            "   OR regexp_matches(SearchPhrase, '[A-Za-z]+[0-9]+')",
            False,
        ),
        (
            "mixed_or_regex_ci_and_strlen",
            "SELECT COUNT(*), SUM(id) FROM mixed_or_tbl "
            "WHERE EventDate >= 15905 "
            "  AND (URL LIKE 'https://%' "
            "       OR regexp_matches(SearchPhrase, '^[a-z]+[0-9]+$', 'i') "
            "       OR STRLEN(Referer) > 35)",
            False,
        ),
        (
            "mixed_and_or_not_regex_3vl",
            "SELECT COUNT(*), SUM(id) FROM mixed_or_tbl "
            "WHERE (URL LIKE 'https://%' AND NOT regexp_matches(SearchPhrase, '[A-Za-z]+[0-9]+')) "
            "   OR (Referer LIKE '%.html' AND SearchPhrase <> '')",
            False,
        ),
        (
            "guarded_case_cast_in_mixed_or_dead_rows_safe",
            "SELECT COUNT(*), SUM(id) FROM mixed_or_tbl "
            "WHERE EventDate >= 15910 "
            "  AND (URL LIKE 'https://%' "
            "       OR CASE WHEN raw_num = 'not_an_int' THEN FALSE "
            "               ELSE CAST(raw_num AS INTEGER) > 0 END)",
            False,
        ),
        (
            "guarded_case_cast_inside_regexp_matches_dead_rows_safe",
            "SELECT COUNT(*), SUM(id) FROM mixed_or_tbl "
            "WHERE EventDate >= 15910 "
            "  AND (URL LIKE 'https://%' "
            "       OR CASE WHEN raw_num = 'not_an_int' THEN FALSE "
            "               ELSE regexp_matches(CAST(raw_num AS INTEGER)::VARCHAR, '^[0-9]+$') END)",
            False,
        ),
        (
            "outer_guard_kills_bad_rows_before_cast_in_mixed_and",
            "SELECT COUNT(*), SUM(id) FROM mixed_or_tbl "
            "WHERE raw_num <> 'not_an_int' "
            "  AND (URL LIKE 'https://%' OR Referer LIKE '%.html') "
            "  AND CAST(raw_num AS INTEGER) > 10",
            False,
        ),
    ]
    throwing_queries = [
        (
            "throwing_case_cast_active_row",
            "SELECT COUNT(*) FROM mixed_or_tbl "
            "WHERE EventDate >= 15910 "
            "  AND (URL LIKE 'https://%' "
            "       OR CASE WHEN raw_num_active_bad = 'not_an_int' THEN FALSE "
            "               ELSE CAST(raw_num_active_bad AS INTEGER) > 0 END)",
        ),
        (
            "throwing_case_cast_inside_regexp_matches_active_row",
            "SELECT COUNT(*) FROM mixed_or_tbl "
            "WHERE EventDate >= 15910 "
            "  AND (URL LIKE 'https://%' "
            "       OR CASE WHEN raw_num_active_bad = 'not_an_int' THEN FALSE "
            "               ELSE regexp_matches(CAST(raw_num_active_bad AS INTEGER)::VARCHAR, '^[0-9]+$') END)",
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql, _ in safe_queries}
        for _tname, tsql in throwing_queries:
            with pytest.raises(duckdb.ConversionException):
                oracle.execute(tsql).fetchall()
    finally:
        oracle.close()

    with tenzza.connect(
        str(shell_db), mode="gpu", device=_GPU_DEVICE, read_only=True, require_native=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SET tenzza_profile = true")
        for ds in (False, True):
            gpu.execute(f"SET tenzza_disable_specializations = {'true' if ds else 'false'}")
            for name, sql, expect_s1 in safe_queries:
                st0 = tenzza.status(gpu)
                got = gpu.execute(sql).fetchall()
                st1 = tenzza.status(gpu)
                assert int(st1["cpu_fallback_executions"]) == int(st0["cpu_fallback_executions"]), (
                    f"[ds={ds}] unexpected CPU fallback on {name}: {st1}"
                )
                assert int(st1["native_query_executions"]) > int(st0["native_query_executions"]), st1
                _assert_rows_equal(got, expected[name], f"[ds={ds}] {name}")
                if not ds and expect_s1:
                    prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
                    s1_nodes = [
                        n
                        for n in prof.get("nodes", [])
                        if n.get("chosen_variant") == "str.s1_compressed"
                    ]
                    assert s1_nodes, (
                        f"[ds=0] expected BitmaskFilterTree str.s1_compressed activation on {name}, "
                        f"got nodes={prof.get('nodes')}"
                    )
            for _tname, tsql in throwing_queries:
                with pytest.raises(duckdb.ConversionException):
                    gpu.execute(tsql).fetchall()


def test_semi_anti_complementary_nullable_range_residual_exact_parity(tmp_path: Path) -> None:
    """Regression: SEMI + ANTI complementary partitions with nullable b.lo and duplicate
    RHS keys must match exact Python ground truth and form exact complements across
    DS=0 and DS=1 with 0 CPU fallbacks."""
    db_path = tmp_path / "semi_anti_nullable_range.db"
    lhs_rows: list[tuple[int, int | None, int | None, int]] = []
    n_lhs = 6000
    for i in range(n_lhs):
        k = None if (i % 19 == 0) else (i % 250)
        x = None if (i % 17 == 0) else ((i * 37) % 120 - 10)
        payload = (i * 13) - 500
        lhs_rows.append((i, k, x, payload))

    rhs_rows: list[tuple[int | None, int | None, int | None]] = [
        (None, 0, 50),
        (None, None, None),
    ]
    for k in range(200):
        # Deliberate duplicate keys with mixed NULL / non-NULL lo & hi bounds:
        if k % 5 == 0:
            # Key has ONLY lo IS NULL rows -> never satisfies a.x >= b.lo in 3VL.
            rhs_rows.append((k, None, 100))
            rhs_rows.append((k, None, 200))
        elif k % 5 == 1:
            # Duplicate key where first row has lo IS NULL and second row has valid range!
            rhs_rows.append((k, None, 90))
            rhs_rows.append((k, 20, 45))
            rhs_rows.append((k, 70, 95))
        elif k % 5 == 2:
            # Duplicate overlapping ranges + one hi IS NULL row.
            rhs_rows.append((k, 10, None))
            rhs_rows.append((k, 30, 60))
            rhs_rows.append((k, 50, 85))
        elif k % 5 == 3:
            # Single narrow range + duplicate identical row.
            rhs_rows.append((k, 0, 15))
            rhs_rows.append((k, 0, 15))
        else:
            # Negative lo bound and wider range.
            rhs_rows.append((k, -5, 10))
            rhs_rows.append((k, None, None))

    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("CREATE TABLE lhs_range (id BIGINT, k INTEGER, x INTEGER, payload BIGINT)")
        con.execute("CREATE TABLE rhs_range (k INTEGER, lo INTEGER, hi INTEGER)")
        con.executemany("INSERT INTO lhs_range VALUES (?, ?, ?, ?)", lhs_rows)
        con.executemany("INSERT INTO rhs_range VALUES (?, ?, ?)", rhs_rows)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    rhs_by_k: dict[int, list[tuple[int | None, int | None]]] = {}
    for rk, rlo, rhi in rhs_rows:
        if rk is not None:
            rhs_by_k.setdefault(rk, []).append((rlo, rhi))

    def _matches_band(row: tuple[int, int | None, int | None, int]) -> bool:
        _, k, x, _ = row
        if k is None or x is None:
            return False
        for lo, hi in rhs_by_k.get(k, ()):
            if lo is not None and hi is not None and lo <= x <= hi:
                return True
        return False

    def _matches_lo_only(row: tuple[int, int | None, int | None, int]) -> bool:
        _, k, x, _ = row
        if k is None or x is None:
            return False
        for lo, _hi in rhs_by_k.get(k, ()):
            if lo is not None and x >= lo:
                return True
        return False

    exp_semi_band = [r for r in lhs_rows if _matches_band(r)]
    exp_anti_band = [r for r in lhs_rows if not _matches_band(r)]
    exp_semi_lo = [r for r in lhs_rows if _matches_lo_only(r)]
    exp_anti_lo = [r for r in lhs_rows if not _matches_lo_only(r)]
    assert len(exp_semi_band) > 0 and len(exp_anti_band) > 0
    assert len(exp_semi_lo) > 0 and len(exp_anti_lo) > 0

    sql_pairs = (
        (
            "band",
            "SELECT a.id, a.k, a.x, a.payload FROM lhs_range a "
            "WHERE EXISTS (SELECT 1 FROM rhs_range b "
            "              WHERE b.k = a.k AND a.x >= b.lo AND a.x <= b.hi) "
            "ORDER BY a.id",
            "SELECT a.id, a.k, a.x, a.payload FROM lhs_range a "
            "WHERE NOT EXISTS (SELECT 1 FROM rhs_range b "
            "                  WHERE b.k = a.k AND a.x >= b.lo AND a.x <= b.hi) "
            "ORDER BY a.id",
            exp_semi_band,
            exp_anti_band,
        ),
        (
            "lo_only",
            "SELECT a.id, a.k, a.x, a.payload FROM lhs_range a "
            "WHERE EXISTS (SELECT 1 FROM rhs_range b "
            "              WHERE b.k = a.k AND a.x >= b.lo) "
            "ORDER BY a.id",
            "SELECT a.id, a.k, a.x, a.payload FROM lhs_range a "
            "WHERE NOT EXISTS (SELECT 1 FROM rhs_range b "
            "                  WHERE b.k = a.k AND a.x >= b.lo) "
            "ORDER BY a.id",
            exp_semi_lo,
            exp_anti_lo,
        ),
    )

    all_ids = {r[0] for r in lhs_rows}
    with tenzza.connect(
        str(db_path), mode="gpu", device=_GPU_DEVICE, read_only=True, require_native=True, cpu_threads=2
    ) as gpu:
        for ds in (False, True):
            gpu.execute(f"SET tenzza_disable_specializations = {'true' if ds else 'false'}")
            for label, semi_sql, anti_sql, exp_semi, exp_anti in sql_pairs:
                st0 = tenzza.status(gpu)
                got_semi = gpu.execute(semi_sql).fetchall()
                got_anti = gpu.execute(anti_sql).fetchall()
                st1 = tenzza.status(gpu)
                assert int(st1["cpu_fallback_executions"]) == int(st0["cpu_fallback_executions"]), st1
                assert int(st1["native_query_executions"]) >= int(st0["native_query_executions"]) + 2, st1
                _assert_rows_equal(got_semi, exp_semi, f"[ds={ds} {label}] SEMI")
                _assert_rows_equal(got_anti, exp_anti, f"[ds={ds} {label}] ANTI")
                semi_ids = {r[0] for r in got_semi}
                anti_ids = {r[0] for r in got_anti}
                assert semi_ids.isdisjoint(anti_ids), f"[ds={ds} {label}] SEMI/ANTI overlap"
                assert (semi_ids | anti_ids) == all_ids, f"[ds={ds} {label}] SEMI/ANTI union mismatch"


def test_whole_filtered_compressed_scan_fuses_stacked_filter_and_rowid_predicate_safe(
    tmp_path: Path,
) -> None:
    """Regression (Fix 3):
      1. Wide table with SEQ_SCAN(table_filters) -> FILTER(mixed string OR + drop string cols)
         -> PROJECTION -> TOP_N (both RowIdPointLookup SELECT * and projected drop-strings)
         genuinely triggers MORSEL_SPILL -> WholeFilteredCompressedScan and fuses the stacked
         FILTER cleanly (DS=0 & DS=1 exact parity, 0 fallbacks, 0 LiveScanDecline,
         query_live_bytes == 0).
      2. Direct rowid predicate in stacked FILTER above filtered SEQ_SCAN
         (WHERE id >= 1 AND rowid % 3 = 0) genuinely triggers WholeFilteredCompressedScan and
         cleanly declines stacked_filter_opt to leaf-only WholeFilteredCompressedScan + rem
         without StaticPlanViolation or LiveScanDecline."""
    ref_db = tmp_path / "wf_fused_ref.db"
    stream_db = tmp_path / "wf_fused_stream.db"
    n_rows = 800_000
    con = duckdb.connect(str(ref_db), config={"threads": "1"})
    try:
        con.execute(
            f"""
            CREATE TABLE wide_hits_like AS
            SELECT
                i::BIGINT AS id,
                (15900 + (i % 20))::INTEGER AS event_date,
                (1373600000 + ((i * 2654435761) % 1000000))::BIGINT AS event_time,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 31 = 0 THEN ''
                    WHEN i % 7 = 0 THEN 'https://example.org/doc/' || ((i * 13) % 5000)::VARCHAR
                    ELSE 'http://plain.net/path/' || ((i * 17) % 5000)::VARCHAR
                END AS url,
                CASE
                    WHEN i % 37 = 0 THEN NULL
                    WHEN i % 29 = 0 THEN ''
                    WHEN i % 9 = 0 THEN 'http://ref.example/p_' || ((i * 19) % 4000)::VARCHAR || '.html'
                    ELSE 'http://ref.example/raw/' || ((i * 23) % 4000)::VARCHAR
                END AS referer,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    WHEN i % 3 = 0 THEN ''
                    WHEN i % 13 = 0 THEN 'TopicKey' || ((i % 89) + 1)::VARCHAR
                    ELSE 'plainword'
                END AS search_phrase,
                (i * 3)::BIGINT AS p0,
                (i * 5)::BIGINT AS p1,
                (i % 1000)::INTEGER AS p2,
                (i % 500)::INTEGER AS p3,
                ((i % 200) * 0.5)::DOUBLE AS p4,
                ((i % 300) * 0.25)::DOUBLE AS p5,
                'tag_' || (i % 64)::VARCHAR AS p6,
                'cat_' || (i % 32)::VARCHAR AS p7,
                (i % 17)::SMALLINT AS p8,
                (i % 11)::TINYINT AS p9,
                'seg_' || (i % 48)::VARCHAR AS p10,
                'grp_' || (i % 40)::VARCHAR AS p11,
                'dom_' || (i % 36)::VARCHAR AS p12,
                'cls_' || (i % 28)::VARCHAR AS p13,
                'reg_' || (i % 24)::VARCHAR AS p14,
                'zon_' || (i % 20)::VARCHAR AS p15
            FROM range({n_rows}) t(i)
            ORDER BY i;
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    # Copy populated DB + companion .tzdb (non-zero-row DB so IsZeroRowTzdbCompanionShell is false
    # and SelectScanMorselMode genuinely evaluates WholeFilteredCompressedScan), exported in single-
    # threaded ORDER BY id so physical rowid == id matches ref_db.
    shutil.copyfile(ref_db, stream_db)
    tzdb_path = stream_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE, cpu_threads=1)
    try:
        writer.execute(
            f"COPY (SELECT * FROM wide_hits_like ORDER BY id) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE 32768)"
        )
    finally:
        writer.close()
    db_st, tz_st = os.stat(stream_db), os.stat(tzdb_path)
    if tz_st.st_mtime_ns < db_st.st_mtime_ns:
        os.utime(tzdb_path, ns=(db_st.st_atime_ns, db_st.st_mtime_ns + 1000))

    # Each entry: (name, sql, expect_fused_stacked_filter).
    # All 4 queries have pushed `id >= 1` table filter, estimated_vram_bytes > 210 MiB (forcing
    # MORSEL_SPILL under 210 MiB live headroom), and 2 * eval_bytes <= 210 MiB (authorizing
    # WholeFilteredCompressedScan). Fused mixed-OR queries include 3 VARCHAR filter cols
    # (eval_bytes >= 80 MB), while rowid % 3 = 0 queries cleanly decline stacked_filter_opt
    # to leaf-only WholeFilteredCompressedScan (eval_bytes < 30 MB).
    queries = [
        (
            "topn_select_star_rowid_lookup_mixed_or",
            "SELECT * FROM wide_hits_like "
            "WHERE id >= 1 "
            "  AND (url LIKE 'https://%' OR referer LIKE '%.html' "
            "       OR regexp_matches(search_phrase, '[A-Za-z]+[0-9]+')) "
            "ORDER BY event_time ASC, id ASC, p6, p7, p10, p11, p12, p13, p14, p15 LIMIT 15",
            True,
        ),
        (
            "topn_drop_string_cols_mixed_or",
            "SELECT id, event_time, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, "
            "       p10, p11, p12, p13, p14, p15 "
            "FROM wide_hits_like "
            "WHERE id >= 1 "
            "  AND (url LIKE 'https://%' OR referer LIKE '%.html' "
            "       OR regexp_matches(search_phrase, '[A-Za-z]+[0-9]+')) "
            "ORDER BY event_time ASC, id ASC, p6, p7, p10, p11, p12, p13, p14, p15 LIMIT 25",
            True,
        ),
        (
            "stacked_filter_rowid_predicate_projected",
            "SELECT id, event_time, p0, p1, p6, p7, p10, p11, p12, p13, p14, p15 "
            "FROM wide_hits_like "
            "WHERE id >= 1 AND rowid % 3 = 0 "
            "ORDER BY event_time ASC, id ASC LIMIT 20",
            False,
        ),
        (
            "stacked_filter_rowid_predicate_select_star",
            "SELECT * FROM wide_hits_like "
            "WHERE id >= 1 AND rowid % 3 = 0 "
            "ORDER BY event_time ASC, id ASC, p6, p7, p10, p11, p12, p13, p14, p15 LIMIT 15",
            False,
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
    finally:
        oracle.close()

    worker = """
import ctypes, json, os, sys
from pathlib import Path

root = Path(sys.argv[1])
stream_db = sys.argv[2]
device = sys.argv[3]
queries = json.loads(sys.argv[4])
sys.path.insert(0, str(root / "python"))
sys.path.insert(0, str(root))
import tenzza

def _find_loaded_engine_lib():
    with open("/proc/self/maps", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(None, 5)
            if len(parts) >= 6 and parts[-1].endswith("libtenzza_engine.so"):
                return parts[-1]
    raise RuntimeError("libtenzza_engine.so not found")

def _mem_stats(c):
    cur = c.execute("SELECT * FROM tenzza_memory_stats()")
    return dict(zip([d[0] for d in cur.description], cur.fetchone()))

out = {"runs": {}}
with tenzza.connect(
    stream_db, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2
) as gpu:
    gpu.execute("SET tenzza_profile = true")
    # Warm all base columns and steady-state scratch pools under unbounded budget first.
    gpu.execute(
        "SELECT COUNT(id), COUNT(event_date), COUNT(event_time), "
        "COUNT(url), COUNT(referer), COUNT(search_phrase), "
        "COUNT(p0), COUNT(p1), COUNT(p2), COUNT(p3), COUNT(p4), COUNT(p5), "
        "COUNT(p6), COUNT(p7), COUNT(p8), COUNT(p9), "
        "COUNT(p10), COUNT(p11), COUNT(p12), COUNT(p13), COUNT(p14), COUNT(p15) "
        "FROM wide_hits_like"
    ).fetchall()
    gpu.execute(queries[0][1]).fetchall()

    lib = ctypes.CDLL(_find_loaded_engine_lib(), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    lib.tenzza_mem_set_budget.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    lib.tenzza_mem_set_budget.restype = ctypes.c_int32

    try:
        for ds in ("0", "1"):
            gpu.execute(f"SET tenzza_disable_specializations = {'true' if ds == '1' else 'false'}")
            run_out = {}
            for name, sql, _expect_fused in queries:
                # Re-anchor live headroom to 195 MiB above current resident store + idle scratch
                # so every query hits MORSEL_SPILL while keeping 2*eval_bytes <= live_headroom.
                ms_pre = _mem_stats(gpu)
                api_budget = (
                    int(ms_pre["store_live_bytes"])
                    + int(ms_pre["scratch_live_bytes"])
                    + (195 << 20)
                )
                assert lib.tenzza_mem_set_budget(0, api_budget) == 0
                st0 = tenzza.status(gpu)
                rows = gpu.execute(sql).fetchall()
                st1 = tenzza.status(gpu)
                prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
                assert int(st1["cpu_fallback_executions"]) == int(st0["cpu_fallback_executions"]), (
                    f"[ds={ds}] fallback on {name}: {st1}"
                )
                assert int(st1["native_query_executions"]) > int(st0["native_query_executions"]), st1
                run_out[name] = {
                    "rows": [list(r) for r in rows],
                    "triggers": prof.get("aqe_triggers", []),
                }
            out["runs"][ds] = {
                "queries": run_out,
                "mstats": _mem_stats(gpu),
            }
    finally:
        assert lib.tenzza_mem_set_budget(0, 0) == 0

print(json.dumps(out))
"""
    env = dict(os.environ)
    env.pop("TENZZA_VRAM_BUDGET_MB", None)
    env.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)])
    proc = subprocess.run(
        [sys.executable, "-B", "-c", worker, str(PROJECT_ROOT), str(stream_db), _GPU_DEVICE, json.dumps(queries)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    eval_bytes_re = re.compile(r"eval_bytes=(\d+)")
    for ds in ("0", "1"):
        run_data = payload["runs"][ds]
        for name, _sql, expect_fused in queries:
            got = [tuple(r) for r in run_data["queries"][name]["rows"]]
            _assert_rows_equal(got, expected[name], f"[ds={ds}] {name}")
            triggers = run_data["queries"][name]["triggers"]
            wf_triggers = [
                t
                for t in triggers
                if t.get("from_strategy") == "StreamingRowGroup"
                and t.get("to_strategy") == "WholeFilteredCompressedScan"
                and "filtered_compressed_store_scan" in t.get("reason", "")
                and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
            ]
            assert wf_triggers, (
                f"[ds={ds}] expected WholeFilteredCompressedScan trigger on {name}, "
                f"got triggers={triggers}"
            )
            declines = [t for t in triggers if t.get("trigger_kind") == "LiveScanDecline"]
            assert not declines, f"[ds={ds}] unexpected LiveScanDecline on {name}: {declines}"
            m = eval_bytes_re.search(wf_triggers[0].get("reason", ""))
            assert m is not None, f"[ds={ds}] missing eval_bytes in trigger on {name}: {wf_triggers}"
            eval_b = int(m.group(1))
            if expect_fused:
                # Stacked FILTER with 3 VARCHAR filter cols contributes 3 * 32 * n_rows = 76.8 MB.
                assert eval_b >= 80_000_000, (
                    f"[ds={ds}] expected fused stacked-filter eval_bytes >= 80 MB on {name}, "
                    f"got {eval_b} ({wf_triggers[0]})"
                )
            else:
                # rowid % 3 = 0 must decline stacked_filter_opt cleanly to leaf-only scan (0 VARCHAR filter cols).
                assert eval_b < 30_000_000, (
                    f"[ds={ds}] expected leaf-only declined eval_bytes < 30 MB on {name}, "
                    f"got {eval_b} ({wf_triggers[0]})"
                )
        ms = run_data["mstats"]
        assert int(ms["query_live_bytes"]) == 0, f"[ds={ds}] query_live_bytes leak: {ms}"
        assert int(ms["store_pinned_bytes"]) == 0, ms
def test_tzdb_wide_varchar_join_agg_stays_deferred_no_overflow_or_budget_overrun(
    tmp_path: Path,
) -> None:
    """Regression (P2-FIX-B R2): joining a .tzdb VARCHAR_NATIVE_REF (~2.2 KB strings) with a
    fanout dimension into GROUP BY / COUNT(long_s) (~4.5 GiB unpacked > 4 GiB flat offset limit,
    and under TENZZA_VRAM_BUDGET_MB=128) must NOT eagerly unpack StoreRef VARCHARs during join
    assembly, preserving exact DuckDB parity with zero FlatVarcharOverflow crashes and zero leaks
    in both DS=0 and DS=1.
    """
    ref_db = tmp_path / "wide_join_agg_ref.db"
    shell_db = tmp_path / "wide_join_agg_tzdb.db"

    con = duckdb.connect(str(ref_db), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE wide_fact AS
            SELECT
                (i % 1000)::INTEGER AS k,
                (i % 97)::BIGINT AS v,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    ELSE 'wide_payload_' || printf('%04d', i % 1500) || '_' || repeat('w', 2180)
                END AS long_s
            FROM range(64000) t(i);

            CREATE TABLE fanout_dim AS
            SELECT
                (i % 1000)::INTEGER AS dk,
                (i % 19)::BIGINT AS dv
            FROM range(32000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    _export_companion_tzdb(ref_db, shell_db, "wide_fact", _GPU_DEVICE, rg_size=16384)
    # Also copy fanout_dim into the shell DB so the join runs natively over .tzdb wide_fact + dim.
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute(f"ATTACH '{ref_db}' AS ref_src (READ_ONLY)")
        sh.execute("CREATE TABLE fanout_dim AS SELECT * FROM ref_src.fanout_dim")
        sh.execute("DETACH ref_src")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    queries = [
        (
            "count_long_s",
            "SELECT COUNT(f.long_s), COUNT(*), SUM(f.v + d.dv) "
            "FROM wide_fact f INNER JOIN fanout_dim d ON f.k = d.dk",
        ),
        (
            "groupby_long_s",
            "SELECT f.long_s, COUNT(*) AS cnt, SUM(f.v + d.dv) AS s "
            "FROM wide_fact f INNER JOIN fanout_dim d ON f.k = d.dk "
            "GROUP BY f.long_s ORDER BY cnt DESC, f.long_s ASC NULLS LAST LIMIT 20",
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

out = {}
for ds in ("0", "1"):
    if ds == "1":
        os.environ["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    else:
        os.environ.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2)
    try:
        con.execute("SET tenzza_disable_specializations = " + ("true" if ds == "1" else "false"))
        res = {}
        for name, sql in queries:
            rows = con.execute(sql).fetchall()
            res[name] = [list(r) for r in rows]
        st = tenzza.status(con)
        mcols = [d[0] for d in con.execute("SELECT * FROM tenzza_memory_stats()").description]
        mrow = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
        mstats = {mcols[i]: int(mrow[i]) for i in range(len(mcols))}
        out[ds] = {"results": res, "status": st, "mstats": mstats}
    finally:
        con.close()
print(json.dumps(out))
"""
    env = dict(os.environ)
    env["TENZZA_VRAM_BUDGET_MB"] = "128"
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
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    for ds in ("0", "1"):
        run = payload[ds]
        for name, _sql in queries:
            got = [tuple(r) for r in run["results"][name]]
            _assert_rows_equal(got, expected[name], f"[ds={ds}] {name}")
        assert int(run["status"]["cpu_fallback_executions"]) == 0, run["status"]
        assert int(run["status"]["native_query_executions"]) >= len(queries), run["status"]
        assert int(run["mstats"]["query_live_bytes"]) == 0, run["mstats"]
        assert int(run["mstats"]["store_pinned_bytes"]) == 0, run["mstats"]
