# SPDX-License-Identifier: Apache-2.0
# The regression harness changes are licensed under LicenseRef-MITNAR-1.0.
"""Exercise GPU hash-window declines with a live budget below the radix/frame peak."""

import json
import os
import sys

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP window admission")
def test_partitioned_window_sort_retry(tmp_path, monkeypatch):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("requires a GPU")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    rows = 4 << 20
    shell = tmp_path / "window_pressure.db"
    with duckdb.connect(str(shell), config={"threads": 2}) as empty:
        empty.execute("CREATE TABLE w (k BIGINT, v BIGINT)")
    # Nonmonotone wide keys, eight rows per group and deterministic extrema.
    # A compressed resident table makes eviction of the inputs observable.
    with tenzza.connect(":memory:", device=device, cpu_threads=2) as writer:
        writer.execute(f"""
            CREATE TABLE w AS
            SELECT ((i * 65537) % {rows // 8}) * 2147483659 AS k, i AS v
            FROM range({rows}) AS t(i)
        """)
        writer.execute(f"COPY w TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza)")
    cases = [
        (22, "PartitionedQualify", """
            SELECT count(*), sum(v) FROM (
                SELECT v FROM w QUALIFY row_number() OVER (PARTITION BY k ORDER BY v DESC) = 1
            ) t
        """),
        (56, "ScratchPartitioned", """
            SELECT count(*), sum(hi) FROM (SELECT max(v) OVER (PARTITION BY k) AS hi FROM w) t
        """),
    ]
    groups = rows // 8
    winners = groups * (2 * rows - groups - 1) // 2
    with tenzza.connect(str(shell), mode="gpu", require_native=True,
                        read_only=True, device=device, cpu_threads=2) as con:
        con.execute("SET tenzza_profile = true")
        # MIN/MAX can use metadata only. Force both source columns into the store.
        con.execute("SELECT sum(hash(k)), sum(hash(v)) FROM w").fetchall()
        for disabled in (False, True):
            con.execute(f"SET tenzza_disable_specializations = {disabled}")
            for bytes_per_row, strategy, sql in cases:
                store, scratch = con.execute(
                    "SELECT store_live_bytes, scratch_live_bytes FROM tenzza_memory_stats()"
                ).fetchone()
                assert store > 0
                # Leave room for hash admission but less than the complete sort
                # workspace in the first case and the range maximum in the second.
                budget_mb = (store + scratch + bytes_per_row * rows + (1 << 20) - 1) >> 20
                monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(budget_mb))
                before = tenzza.storage_stats(con)["eviction_count"]
                result = con.execute(sql).fetchone()
                status = tenzza.status(con)
                profile = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
                assert result == ((groups, winners) if strategy == "PartitionedQualify"
                                  else (rows, winners * 8))
                assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
                assert tenzza.storage_stats(con)["eviction_count"] == before
                assert any(t["to_strategy"] == strategy for t in profile["aqe_triggers"]), profile


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP mapped window staging")
def test_qualify_high_survival_nullable_payload(tmp_path, monkeypatch):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("requires a GPU")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    rows = 4 << 20
    shell = tmp_path / "survivors.db"
    with duckdb.connect(str(shell), config={"threads": 2}) as empty:
        empty.execute("CREATE TABLE events (payload BIGINT, seq BIGINT, grp BIGINT)")
    with tenzza.connect(":memory:", device=device, cpu_threads=2) as writer:
        writer.execute(f"""
            CREATE TABLE events AS
            SELECT CASE WHEN i % 7 <> 0 THEN i % 31 END AS payload,
                   i AS seq, (i % {rows - 17}) * 2147483659 AS grp
            FROM range({rows}) AS t(i)
        """)
        writer.execute(f"COPY events TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza)")
    # Exactly the final 17 rows lose their group. Compare repeated values and
    # NULL multiplicity as well as ordering-key sums across partition boundaries.
    query = """
        SELECT payload, count(*), count(payload), sum(seq)
        FROM (
            SELECT payload, seq FROM events
            QUALIFY row_number() OVER (PARTITION BY grp ORDER BY seq) = 1
        ) t
        GROUP BY payload ORDER BY payload NULLS FIRST
    """
    with duckdb.connect(config={"threads": 2}) as cpu:
        expected = cpu.execute(f"""
            SELECT payload, count(*), count(payload), sum(i) FROM (
                SELECT i, CASE WHEN i % 7 <> 0 THEN i % 31 END AS payload
                FROM range({rows - 17}) AS t(i)
            ) t GROUP BY 1 ORDER BY 1 NULLS FIRST
        """).fetchall()
    with tenzza.connect(str(shell), mode="gpu", require_native=True, read_only=True,
                        device=device, cpu_threads=2) as con:
        con.execute("SET tenzza_profile = true")
        con.execute("SELECT sum(hash(payload)), sum(hash(seq)), sum(hash(grp)) FROM events").fetchall()
        for disabled in (False, True):
            con.execute(f"SET tenzza_disable_specializations = {disabled}")
            store, scratch = con.execute(
                "SELECT store_live_bytes, scratch_live_bytes FROM tenzza_memory_stats()"
            ).fetchone()
            assert store > 0
            budget_mb = (store + scratch + rows * 26 + (1 << 20) - 1) >> 20
            monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(budget_mb))
            before = tenzza.storage_stats(con)["eviction_count"]
            assert con.execute(query).fetchall() == expected
            status = tenzza.status(con)
            profile = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert tenzza.storage_stats(con)["eviction_count"] == before
            assert any(t["to_strategy"] == "PartitionedQualify" for t in profile["aqe_triggers"])
