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
