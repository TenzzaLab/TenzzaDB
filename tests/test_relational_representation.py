# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
# Copyright 2026 TenzzaLab
"""Relational optimizations must preserve row occurrences and the left representative."""

import math
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


def _device():
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


def _native(connection, sql):
    result = connection.execute(sql).fetchall()
    status = tenzza.status(connection)
    assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
    host = re.search(r"host_scalar_rows=(\d+)", status.get("support_message") or "")
    return result, int(host[1]) if host else 0


@pytest.mark.parametrize("disabled", [False, True])
def test_volatile_row_id_key_is_evaluated_once(tmp_path, monkeypatch, disabled):
    device = _device()
    db = str(tmp_path / "lookup.db")
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("CREATE TABLE points AS SELECT i id FROM range(100000) t(i)")
        cpu.execute("CREATE TABLE offsets AS SELECT i id FROM range(2048) t(i)")

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as gpu:
        # Each offset plus a single random displacement has exactly one valid row ID.
        # Comparing two independent RNG streams would not test this invariant.
        join = "points p JOIN offsets o ON p.rowid = o.id + CAST(floor(random()*50000) AS BIGINT)"
        count, host = _native(gpu, f"SELECT count(*) FROM {join}")
        assert count == [(2048,)] and host <= 2048
        rows, host = _native(gpu, f"SELECT o.id, p.id FROM {join} ORDER BY o.id")
        assert host <= 2048
        assert [i for i, _ in rows] == list(range(2048))
        assert all(i <= j < i + 50000 for i, j in rows)

        # The eligible lookup still has to preserve repeated match IDs.
        rows, host = _native(gpu, "SELECT p.id, count(*) FROM points p JOIN offsets o "
                                  "ON p.rowid=o.id%16 GROUP BY p.id ORDER BY p.id")
        assert rows == [(i, 128) for i in range(16)] and host == 0


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("companion", [False, True])
def test_intersect_preserves_left_zero_sign(tmp_path, monkeypatch, disabled, companion):
    device = _device()
    db = tmp_path / "samples.db"
    create = """
        CREATE TABLE samples AS
        SELECT i AS id, 's'||(i%5)::VARCHAR AS s,
               CASE WHEN i<25000 THEN -0.0::DOUBLE ELSE 0.0::DOUBLE END AS x
        FROM range(100000) r(i)
    """
    queries = (
        "SELECT s,x FROM samples WHERE id<25000 INTERSECT SELECT s,x FROM samples WHERE id>=25000",
        "SELECT s,-0.0::DOUBLE x FROM samples WHERE id%7=2 INTERSECT SELECT s,0.0::DOUBLE x FROM samples",
        "SELECT s,0.0::FLOAT x FROM samples WHERE id%7=2 INTERSECT SELECT s,-0.0::FLOAT x FROM samples",
    )

    def signs(rows):
        return sorted((s, x, math.copysign(1, x)) for s, x in rows)

    with duckdb.connect(":memory:" if companion else str(db), config={"threads": 2}) as cpu:
        cpu.execute(create)
        expected = [signs(cpu.execute(q).fetchall()) for q in queries]
    if companion:
        with tenzza.connect(":memory:", device=device, cpu_threads=2) as writer:
            writer.execute(create)
            writer.execute(f"COPY samples TO '{db.with_suffix('.tzdb')}' (FORMAT tenzza)")
        with duckdb.connect(str(db), config={"threads": 2}) as shell:
            shell.execute("CREATE TABLE samples(id BIGINT, s VARCHAR, x DOUBLE)")

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(str(db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as gpu:
        for sql, oracle in zip(queries, expected):
            rows, host = _native(gpu, sql)
            assert len(oracle) == 5 and signs(rows) == oracle and host == 0, sql
