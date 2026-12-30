# SPDX-License-Identifier: Apache-2.0
"""End-to-end GPU parity, EXPLAIN telemetry, and throw-safety tests for
Logical Rule `FunctionalDependencyStrip` + executor throwing-projection guards.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _gpu_device() -> str:
    dev = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not dev or dev == "cpu":
        pytest.skip("GPU required")
    return dev


def _read_memory_stats(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    cols = [d[0] for d in cur.description]
    row = cur.fetchone()
    assert row is not None
    return dict(zip(cols, row))


def _explain_logical_opt_extra(con: duckdb.DuckDBPyConnection, sql: str) -> tuple[str, dict[str, str]]:
    con.execute("SET explain_output = 'all'")
    rows = con.execute(f"EXPLAIN (FORMAT JSON) {sql}").fetchall()
    logical_rows = [str(val) for key, val in rows if key == "logical_opt"]
    assert logical_rows, f"Expected logical_opt in EXPLAIN output: {rows}"
    raw_text = "\n".join(logical_rows)
    extra_merged: dict[str, str] = {}
    for entry in logical_rows:
        try:
            parsed = json.loads(entry)
        except json.JSONDecodeError:
            continue
        nodes = parsed if isinstance(parsed, list) else [parsed]
        stack = list(nodes)
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                ei = node.get("extra_info")
                if isinstance(ei, dict):
                    for k, v in ei.items():
                        extra_merged[str(k)] = str(v)
                children = node.get("children")
                if isinstance(children, list):
                    stack.extend(children)
    return raw_text, extra_merged


def _create_test_db(db_path: Path) -> None:
    with duckdb.connect(str(db_path), config={"threads": 2}) as con:
        con.execute(
            """
            CREATE TABLE fd_main AS
            SELECT
                CASE WHEN i % 19 = 0 THEN NULL ELSE ((i % 97) - 48)::INTEGER END AS k,
                (i % 13)::INTEGER AS k2,
                (i * 3)::BIGINT AS v,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i % 2 = 0 THEN 'Alpha_' || CAST(i % 31 AS VARCHAR)
                    ELSE 'beta_' || CAST(i % 31 AS VARCHAR)
                END AS s
            FROM range(20000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE fd_throw AS
            SELECT 42::INTEGER AS k FROM range(500)
            UNION ALL
            SELECT 7::INTEGER AS k FROM range(200)
            UNION ALL
            SELECT (-2147483648)::INTEGER AS k
            """
        )
        con.execute(
            """
            CREATE TABLE fd_edge_types(
                d DOUBLE,
                f FLOAT,
                ttz TIMETZ,
                iv INTERVAL
            )
            """
        )
        con.execute(
            """
            INSERT INTO fd_edge_types VALUES
                (0.0::DOUBLE, 0.0::FLOAT, TIMETZ '10:00:00+02', INTERVAL '1 day'),
                (-0.0::DOUBLE, -0.0::FLOAT, TIMETZ '08:00:00+00', INTERVAL '24 hours'),
                (0.0::DOUBLE, 0.0::FLOAT, TIMETZ '10:00:00+02', INTERVAL '1 day'),
                (1.5::DOUBLE, 1.5::FLOAT, TIMETZ '12:30:00+00', INTERVAL '2 days'),
                (NULL, NULL, NULL, NULL)
            """
        )
        con.execute("CHECKPOINT")


def _sort_rows(rows: list[tuple]) -> list[tuple]:
    def _key(row: tuple) -> tuple:
        return tuple((val is None, str(val)) for val in row)

    return sorted(rows, key=_key)


@pytest.mark.parametrize("disabled", [0, 1])
def test_logical_fd_strip_parity_telemetry_and_throw_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    device = _gpu_device()
    db_path = tmp_path / "fd_strip.db"
    _create_test_db(db_path)

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_VERIFY_PLAN_INVARIANTS", "1")

    ordered_queries = [
        # Derived arithmetic keys (child projection + dead-slot pruning path)
        (
            "SELECT k, k - 1, k - 2, k - 3, COUNT(*) AS c "
            "FROM fd_main GROUP BY 1, 2, 3, 4 ORDER BY c DESC, k ASC LIMIT 10"
        ),
        # Dependent key before base key + duplicate bare key + aggregates
        (
            "SELECT k + 10, k, k, SUM(v) AS sv, COUNT(*) AS c "
            "FROM fd_main GROUP BY 1, 2, 3 ORDER BY k NULLS LAST"
        ),
        # Mixed independent + derived keys
        (
            "SELECT k, k * 2, k2, SUM(v) AS sv "
            "FROM fd_main GROUP BY 1, 2, 3 ORDER BY k NULLS LAST, k2"
        ),
        # NULL-safe expressions + binary VARCHAR derived group keys
        (
            "SELECT s, LOWER(s), COALESCE(s, 'missing'), LENGTH(s), COUNT(*) AS c "
            "FROM fd_main GROUP BY 1, 2, 3, 4 ORDER BY s NULLS LAST"
        ),
        # HAVING on derived GROUP BY (non-throwing range)
        (
            "SELECT k, k - 1, COUNT(*) AS c "
            "FROM fd_main GROUP BY 1, 2 HAVING COUNT(*) > 150 ORDER BY c DESC, k ASC LIMIT 5"
        ),
        # GROUPING SETS decline -> exact DuckDB parity
        (
            "SELECT k, k - 1, COUNT(*) AS c "
            "FROM fd_main GROUP BY GROUPING SETS ((k, k - 1), (k)) "
            "ORDER BY k NULLS LAST, 2 NULLS LAST"
        ),
    ]

    throw_queries = [
        "SELECT k, k - 1, COUNT(*) AS c FROM fd_throw GROUP BY 1, 2 ORDER BY c DESC LIMIT 1",
        "SELECT k, k - 1, COUNT(*) AS c FROM fd_throw GROUP BY 1, 2 HAVING COUNT(*) > 100 ORDER BY c DESC LIMIT 1",
        "SELECT k, k - 1, COUNT(*) AS c FROM fd_throw GROUP BY 1, 2 HAVING COUNT(*) > 100",
        "SELECT k, k - 1, COUNT(*) AS c FROM fd_throw GROUP BY 1, 2 LIMIT 1",
    ]

    # Reference results & expected exceptions from DuckDB 1.3.0 CPU
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 2}) as cpu:
        expected_ordered = [cpu.execute(sql).fetchall() for sql in ordered_queries]
        for sql in throw_queries:
            with pytest.raises(duckdb.OutOfRangeException):
                cpu.execute(sql).fetchall()
        expected_double = _sort_rows(
            cpu.execute(
                "SELECT d, d + 1.0, COUNT(*) FROM fd_edge_types GROUP BY 1, 2"
            ).fetchall()
        )
        expected_float = _sort_rows(
            cpu.execute(
                "SELECT f, f + 1.0::FLOAT, COUNT(*) FROM fd_edge_types GROUP BY 1, 2"
            ).fetchall()
        )
        expected_timetz = _sort_rows(
            cpu.execute(
                "SELECT ttz, EXTRACT(hour FROM ttz), COUNT(*) FROM fd_edge_types GROUP BY 1, 2"
            ).fetchall()
        )
        expected_interval = _sort_rows(
            cpu.execute(
                "SELECT iv, CAST(iv AS VARCHAR), COUNT(*) FROM fd_edge_types GROUP BY 1, 2"
            ).fetchall()
        )

    with tenzza.connect(
        str(db_path),
        mode="gpu",
        device=device,
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        evict_before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))

        # 1. EXPLAIN (FORMAT JSON): FunctionalDependencyStrip fires in logical_opt
        #    and is cleanly skipped under SET tenzza_disable_rule = 'FunctionalDependencyStrip'.
        fd_sql = ordered_queries[0]
        explain_enabled, extra_enabled = _explain_logical_opt_extra(gpu, fd_sql)
        assert "fired_rules" in extra_enabled, explain_enabled
        assert "FunctionalDependencyStrip" in extra_enabled["fired_rules"], explain_enabled

        gpu.execute("SET tenzza_disable_rule = 'FunctionalDependencyStrip'")
        explain_disabled, extra_disabled = _explain_logical_opt_extra(gpu, fd_sql)
        assert "disabled_rules" in extra_disabled, explain_disabled
        assert "FunctionalDependencyStrip" in extra_disabled["disabled_rules"], explain_disabled
        assert "FunctionalDependencyStrip" not in extra_disabled.get("fired_rules", ""), explain_disabled
        assert gpu.execute(fd_sql).fetchall() == expected_ordered[0]

        gpu.execute("SET tenzza_disable_rule = ''")

        # 2. Exact DuckDB parity on all GPU-native ordered queries (0 CPU fallbacks)
        for sql, expected in zip(ordered_queries, expected_ordered):
            got = gpu.execute(sql).fetchall()
            assert got == expected, f"[DS={disabled}] mismatch for: {sql}"
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza", (sql, st)
            assert st["cpu_fallback_executions"] == 0, (sql, st)

        # 3. GROUPING SETS, DOUBLE, FLOAT, TIME_TZ, INTERVAL MUST decline FunctionalDependencyStrip
        for decline_sql in (
            ordered_queries[-1],
            "SELECT d, d + 1.0, COUNT(*) FROM fd_edge_types GROUP BY 1, 2",
            "SELECT f, f + 1.0::FLOAT, COUNT(*) FROM fd_edge_types GROUP BY 1, 2",
            "SELECT ttz, EXTRACT(hour FROM ttz), COUNT(*) FROM fd_edge_types GROUP BY 1, 2",
            "SELECT iv, CAST(iv AS VARCHAR), COUNT(*) FROM fd_edge_types GROUP BY 1, 2",
        ):
            ex_txt, ex_extra = _explain_logical_opt_extra(gpu, decline_sql)
            assert "FunctionalDependencyStrip" not in ex_extra.get("fired_rules", ""), (
                decline_sql,
                ex_txt,
            )

        assert (
            _sort_rows(
                gpu.execute(
                    "SELECT d, d + 1.0, COUNT(*) FROM fd_edge_types GROUP BY 1, 2"
                ).fetchall()
            )
            == expected_double
        )
        assert (
            _sort_rows(
                gpu.execute(
                    "SELECT f, f + 1.0::FLOAT, COUNT(*) FROM fd_edge_types GROUP BY 1, 2"
                ).fetchall()
            )
            == expected_float
        )

        # 4. Mandatory throw-safety checks: INT32_MIN - 1 outside Top-1 and under HAVING > 100
        #    MUST still throw OutOfRangeException identically to DuckDB!
        for sql in throw_queries:
            with pytest.raises(duckdb.OutOfRangeException):
                gpu.execute(sql).fetchall()

        # 5. Zero evictions & zero GPU query memory leaks
        evict_after = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        assert evict_after == evict_before, (evict_before, evict_after)
        mstats = _read_memory_stats(gpu)
        assert int(mstats["query_live_bytes"]) == 0, mstats

    # Verify TIME_TZ & INTERVAL parity under mode="auto" (since TIME_TZ may fall back to CPU).
    with tenzza.connect(
        str(db_path),
        mode="auto",
        device=device,
        read_only=True,
        cpu_threads=2,
    ) as auto_con:
        assert (
            _sort_rows(
                auto_con.execute(
                    "SELECT ttz, EXTRACT(hour FROM ttz), COUNT(*) FROM fd_edge_types GROUP BY 1, 2"
                ).fetchall()
            )
            == expected_timetz
        )
        assert (
            _sort_rows(
                auto_con.execute(
                    "SELECT iv, CAST(iv AS VARCHAR), COUNT(*) FROM fd_edge_types GROUP BY 1, 2"
                ).fetchall()
            )
            == expected_interval
        )


@pytest.mark.parametrize("disabled", [0, 1])
def test_logical_fd_strip_short_circuit_limit_throw_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """P0-1 regression: short-circuiting LIMIT 1 over GROUP BY k, k - 1 MUST NOT
    swallow OutOfRangeException on either CPU-fallback streaming LIMIT or tight-VRAM
    GPU partitioned COUNT(DISTINCT lower(s)).
    """
    device = _gpu_device()
    db_path = tmp_path / "fd_limit_throw.db"
    with duckdb.connect(str(db_path), config={"threads": 2}) as con:
        # Multi-chunk distinct groups with INT32_MIN at the tail so streaming LIMIT 1
        # would stop at chunk 0 if `k - 1` were hoisted above LogicalAggregate.
        con.execute(
            """
            CREATE TABLE fd_big_throw AS
            SELECT (i + 1)::INTEGER AS k, 'grp_' || CAST(i % 64 AS VARCHAR) AS s
            FROM range(25000) t(i)
            UNION ALL
            SELECT (-2147483648)::INTEGER AS k, 'tail_overflow' AS s
            """
        )
        # Larger VARCHAR + INT table exercising partitioned COUNT(DISTINCT lower(s))
        # under tight VRAM budget (128 MB) with INT32_MIN present.
        con.execute(
            """
            CREATE TABLE fd_dist_big AS
            SELECT
                (i % 15000)::INTEGER AS k,
                'StrPayload_' || CAST(i AS VARCHAR) || '_' || REPEAT('x', 32) AS s
            FROM range(60000) t(i)
            UNION ALL
            SELECT (-2147483648)::INTEGER AS k, 'TailDistinctPayload' AS s
            """
        )
        con.execute("CHECKPOINT")

    cpu_fallback_queries = [
        "SELECT k, k - 1, histogram(s) FROM fd_big_throw GROUP BY 1, 2 LIMIT 1",
        "SELECT k, histogram(s) FROM fd_big_throw GROUP BY k, k - 1 LIMIT 1",
    ]
    gpu_distinct_limit_sql = (
        "SELECT k, k - 1, COUNT(DISTINCT lower(s)) FROM fd_dist_big GROUP BY 1, 2 LIMIT 1"
    )

    # Confirm DuckDB 1.3.0 CPU oracle throws OutOfRangeException on all three queries.
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 2}) as cpu:
        for sql in cpu_fallback_queries + [gpu_distinct_limit_sql]:
            with pytest.raises(duckdb.OutOfRangeException):
                cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_VERIFY_PLAN_INVARIANTS", "1")

    # 1. CPU-fallback streaming LIMIT (`mode="auto"`, `histogram(s)` forces CPU fallback).
    with tenzza.connect(
        str(db_path),
        mode="auto",
        device=device,
        read_only=True,
        cpu_threads=2,
    ) as auto_con:
        auto_con.execute(f"SET tenzza_disable_specializations = {disabled}")
        for sql in cpu_fallback_queries:
            with pytest.raises(duckdb.OutOfRangeException):
                auto_con.execute(sql).fetchall()

    # 2. Tight-VRAM GPU partitioned COUNT(DISTINCT lower(s)) LIMIT 1 on DS=0 and DS=1.
    monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", "128")
    with tenzza.connect(
        str(db_path),
        mode="gpu",
        device=device,
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        ex_txt, ex_extra = _explain_logical_opt_extra(gpu, gpu_distinct_limit_sql)
        assert "FunctionalDependencyStrip" not in ex_extra.get("fired_rules", ""), ex_txt
        with pytest.raises(duckdb.OutOfRangeException):
            gpu.execute(gpu_distinct_limit_sql).fetchall()
        mstats = _read_memory_stats(gpu)
        assert int(mstats["query_live_bytes"]) == 0, mstats


def _create_tzdb_fd_dbs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Creates multi-RG safe and overflowing .tzdb companion DBs + DuckDB reference DBs."""
    safe_ref = tmp_path / "fd_tzdb_safe_ref.duckdb"
    safe_shell = tmp_path / "fd_tzdb_safe.duckdb"
    safe_tzdb = tmp_path / "fd_tzdb_safe.tzdb"
    throw_ref = tmp_path / "fd_tzdb_throw_ref.duckdb"
    throw_shell = tmp_path / "fd_tzdb_throw.duckdb"
    throw_tzdb = tmp_path / "fd_tzdb_throw.tzdb"

    # Safe multi-RG table (>2 RGs = 260,000 rows) with k in [-1000, 1000] and
    # strictly distinct top-10 frequencies so ORDER BY c DESC LIMIT 5 is deterministic.
    with duckdb.connect(str(safe_ref), config={"threads": 2}) as con:
        con.execute(
            """
            CREATE TABLE tzdb_tbl AS
            SELECT
                CASE
                    WHEN i < 12000 THEN 100::INTEGER
                    WHEN i < 23000 THEN 200::INTEGER
                    WHEN i < 33000 THEN 300::INTEGER
                    WHEN i < 42000 THEN 400::INTEGER
                    WHEN i < 50000 THEN 500::INTEGER
                    WHEN i < 57000 THEN 600::INTEGER
                    WHEN i % 41 = 0 THEN NULL
                    ELSE (((i % 1999) - 999))::INTEGER
                END AS k,
                (i % 17)::BIGINT AS v
            FROM range(260000) t(i);
            CHECKPOINT;
            """
        )
    with duckdb.connect(str(safe_shell), config={"threads": 2}) as con:
        con.execute("CREATE TABLE tzdb_tbl (k INTEGER, v BIGINT); CHECKPOINT;")
    with tenzza.connect(safe_ref, mode="auto", device="cpu", cpu_threads=2) as w:
        row = w.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'tzdb_tbl', 'SELECT * FROM tzdb_tbl', 'zstd')",
            [str(safe_tzdb)],
        ).fetchone()
        assert row is not None and row[0] == 260000

    # Overflowing multi-RG table: INT32_MIN appears once in the tail RG (outside Top-1).
    with duckdb.connect(str(throw_ref), config={"threads": 2}) as con:
        con.execute(
            """
            CREATE TABLE tzdb_throw AS
            SELECT CASE WHEN i % 3 = 0 THEN 7::INTEGER ELSE 42::INTEGER END AS k
            FROM range(259999) t(i)
            UNION ALL
            SELECT (-2147483648)::INTEGER AS k;
            CHECKPOINT;
            """
        )
    with duckdb.connect(str(throw_shell), config={"threads": 2}) as con:
        con.execute("CREATE TABLE tzdb_throw (k INTEGER); CHECKPOINT;")
    with tenzza.connect(throw_ref, mode="auto", device="cpu", cpu_threads=2) as w:
        row = w.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'tzdb_throw', 'SELECT * FROM tzdb_throw', 'zstd')",
            [str(throw_tzdb)],
        ).fetchone()
        assert row is not None and row[0] == 260000

    return safe_ref, safe_shell, throw_ref, throw_shell


@pytest.mark.parametrize("disabled", [0, 1])
def test_logical_fd_strip_tzdb_zonemap_overflow_proof_and_gpu_scheduler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """Verifies exact .tzdb ZoneMap interval-arithmetic overflow-freedom proof:
    - Safe .tzdb table unlocks agg.a7_bloom_topk (DS=0) with exact parity & 0 fallbacks.
    - Unsafe .tzdb table (INT32_MIN outside Top-1) fails closed and throws OutOfRangeException
      on BOTH CpuScheduler (DS=0/DS=1) and GpuScheduler.
    - Cold .tzdb GpuScheduler inherits FD-stripped grouped + Top-N queries cleanly.
    """
    device = _gpu_device()
    safe_ref, safe_shell, throw_ref, throw_shell = _create_tzdb_fd_dbs(tmp_path)

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_VERIFY_PLAN_INVARIANTS", "1")

    safe_topn_sql = (
        "SELECT k, k - 1, k - 2, COUNT(*) AS c "
        "FROM tzdb_tbl GROUP BY 1, 2, 3 ORDER BY c DESC LIMIT 5"
    )
    safe_topn4_sql = (
        "SELECT k, k - 1, k - 2, k - 3, COUNT(*) AS c "
        "FROM tzdb_tbl GROUP BY 1, 2, 3, 4 ORDER BY c DESC LIMIT 5"
    )
    safe_having_sql = (
        "SELECT k, k - 1, COUNT(*) AS c "
        "FROM tzdb_tbl GROUP BY 1, 2 HAVING COUNT(*) > 5000 ORDER BY c DESC LIMIT 5"
    )
    safe_full_agg_sql = (
        "SELECT k, k - 1, k - 2, COUNT(*) AS c FROM tzdb_tbl GROUP BY 1, 2, 3"
    )
    throw_topn_sql = (
        "SELECT k, k - 1, COUNT(*) AS c FROM tzdb_throw GROUP BY 1, 2 ORDER BY c DESC LIMIT 1"
    )
    throw_having_sql = (
        "SELECT k, k - 1, COUNT(*) AS c FROM tzdb_throw GROUP BY 1, 2 "
        "HAVING COUNT(*) > 100 ORDER BY c DESC LIMIT 1"
    )

    with duckdb.connect(str(safe_ref), read_only=True, config={"threads": 2}) as cpu:
        exp_topn = cpu.execute(safe_topn_sql).fetchall()
        exp_topn4 = cpu.execute(safe_topn4_sql).fetchall()
        exp_having = cpu.execute(safe_having_sql).fetchall()
        exp_full = _sort_rows(cpu.execute(safe_full_agg_sql).fetchall())
    with duckdb.connect(str(throw_ref), read_only=True, config={"threads": 2}) as cpu:
        for sql in (throw_topn_sql, throw_having_sql):
            with pytest.raises(duckdb.OutOfRangeException):
                cpu.execute(sql).fetchall()

    # 1. Positive .tzdb table under CpuScheduler (mode="gpu", DS=0 & DS=1).
    with tenzza.connect(
        str(safe_shell),
        mode="gpu",
        device=device,
        scheduler="cpu",
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        evict_before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))

        got_topn = gpu.execute(safe_topn_sql).fetchall()
        assert got_topn == exp_topn
        st = tenzza.status(gpu)
        assert st["selected_engine"] == "tenzza", st
        assert st["cpu_fallback_executions"] == 0, st
        if disabled == 0:
            assert st["physical_variant"] == "agg.a7_bloom_topk", st

        got_topn4 = gpu.execute(safe_topn4_sql).fetchall()
        assert got_topn4 == exp_topn4
        st4 = tenzza.status(gpu)
        assert st4["selected_engine"] == "tenzza" and st4["cpu_fallback_executions"] == 0, st4
        if disabled == 0:
            assert st4["physical_variant"] == "agg.a7_bloom_topk", st4

        got_having = gpu.execute(safe_having_sql).fetchall()
        assert got_having == exp_having
        sth = tenzza.status(gpu)
        assert sth["selected_engine"] == "tenzza" and sth["cpu_fallback_executions"] == 0, sth

        evict_after = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        assert evict_after == evict_before, (evict_before, evict_after)
        assert int(_read_memory_stats(gpu)["query_live_bytes"]) == 0

    # 2. Negative .tzdb table (INT32_MIN outside Top-1) MUST throw OutOfRangeException (DS=0 & DS=1).
    with tenzza.connect(
        str(throw_shell),
        mode="gpu",
        device=device,
        scheduler="cpu",
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        for sql in (throw_topn_sql, throw_having_sql):
            with pytest.raises(duckdb.OutOfRangeException):
                gpu.execute(sql).fetchall()
        assert int(_read_memory_stats(gpu)["query_live_bytes"]) == 0

    # 3. Cold .tzdb GpuScheduler (`SET tenzza_scheduler = 'gpu'`):
    #    - Safe FD-stripped grouped + Top-N queries execute on active_scheduler == 'gpu' with exact parity.
    #    - Unsafe .tzdb Top-N fails closed and still throws OutOfRangeException!
    with tenzza.connect(
        str(safe_shell),
        mode="auto",
        device=device,
        scheduler="gpu",
        read_only=True,
        cpu_threads=2,
    ) as gsched:
        gsched.execute(f"SET tenzza_disable_specializations = {disabled}")
        assert gsched.execute(safe_topn_sql).fetchall() == exp_topn
        sst1 = tenzza.scheduler_stats(gsched)
        assert sst1.active_scheduler == "gpu", sst1
        assert sst1.gpu_fallback_to_cpu_count == 0, sst1

        assert _sort_rows(gsched.execute(safe_full_agg_sql).fetchall()) == exp_full
        sst2 = tenzza.scheduler_stats(gsched)
        assert sst2.active_scheduler == "gpu", sst2
        assert sst2.gpu_fallback_to_cpu_count == 0, sst2
        assert int(_read_memory_stats(gsched)["query_live_bytes"]) == 0

    with tenzza.connect(
        str(throw_shell),
        mode="auto",
        device=device,
        scheduler="gpu",
        read_only=True,
        cpu_threads=2,
    ) as gsched_throw:
        gsched_throw.execute(f"SET tenzza_disable_specializations = {disabled}")
        with pytest.raises(duckdb.OutOfRangeException):
            gsched_throw.execute(throw_topn_sql).fetchall()
        assert int(_read_memory_stats(gsched_throw)["query_live_bytes"]) == 0


@pytest.mark.parametrize("disabled", [0, 1])
def test_partitioned_distinct_limit_throwing_agg_throw_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disabled: int,
) -> None:
    """P0-1 regression: tight-VRAM partitioned COUNT(DISTINCT ...) + LIMIT 1 with a
    potentially throwing aggregate (`SUM(HUGEINT)`) MUST NOT break early on partition 0
    and swallow `OutOfRangeException` in a trailing partition (DS=0 & DS=1).
    """
    device = _gpu_device()
    db_path = tmp_path / "fd_part_dist_agg_throw.db"
    huge_max = "170141183460469231731687303715884105727"
    with duckdb.connect(str(db_path), config={"threads": 2}) as con:
        # 60,000 normal rows across 15,000 VARCHAR groups + 2 tail rows whose
        # HUGEINT sum overflows HUGEINT_MAX in a single group.
        con.execute(
            f"""
            CREATE TABLE part_dist_agg_throw AS
            SELECT
                'GrpKey_' || CAST(i % 15000 AS VARCHAR) AS k,
                'ValStr_' || CAST(i AS VARCHAR) || '_' || REPEAT('p', 32) AS s,
                1::HUGEINT AS h
            FROM range(60000) t(i)
            UNION ALL
            SELECT 'OverflowTailKey' AS k, 'OverflowVal_1' AS s, {huge_max}::HUGEINT AS h
            UNION ALL
            SELECT 'OverflowTailKey' AS k, 'OverflowVal_2' AS s, {huge_max}::HUGEINT AS h;
            CHECKPOINT;
            """
        )

    sql = (
        "SELECT lower(k), COUNT(DISTINCT lower(s)), SUM(h) "
        "FROM part_dist_agg_throw GROUP BY 1 LIMIT 1"
    )

    with duckdb.connect(str(db_path), read_only=True, config={"threads": 2}) as cpu:
        with pytest.raises(duckdb.OutOfRangeException):
            cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_VERIFY_PLAN_INVARIANTS", "1")
    monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", "128")

    with tenzza.connect(
        str(db_path),
        mode="gpu",
        device=device,
        require_native=True,
        read_only=True,
        cpu_threads=2,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {disabled}")
        with pytest.raises(duckdb.OutOfRangeException):
            gpu.execute(sql).fetchall()
        assert int(_read_memory_stats(gpu)["query_live_bytes"]) == 0

