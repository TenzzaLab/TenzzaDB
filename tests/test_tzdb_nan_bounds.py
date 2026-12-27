# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""A finite TZDB zone map can coexist with NaNs in the same row group."""

import os

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SOURCE = """
    CREATE TABLE readings AS
    SELECT i,
           CASE WHEN i = 7 THEN 'NaN'::FLOAT ELSE 1::FLOAT END AS single_value,
           CASE WHEN i = 7 THEN 'NaN'::DOUBLE WHEN i = 8 THEN NULL
                WHEN i < 1024 THEN (i % 3)::DOUBLE ELSE 1::DOUBLE END AS mixed_value,
           CASE WHEN i = 7 THEN 'NaN'::DOUBLE ELSE 1::DOUBLE END AS double_value,
           CASE WHEN i < 1024 THEN 1::DOUBLE ELSE 2::DOUBLE END AS constant_per_group
    FROM range(4096) t(i)
"""
_QUERIES = [
    "SELECT i, single_value > 10, double_value < 10, mixed_value <= 10, "
    "mixed_value >= 10, mixed_value IS NULL FROM {source} WHERE i IN (7,8) ORDER BY i",
    "SELECT count(*) FROM {source} WHERE single_value > 10",
    "SELECT count(*) FROM {source} WHERE double_value >= 10",
    "SELECT count(*) FROM {source} WHERE mixed_value > 10",
    "SELECT count(*) FROM {source} WHERE mixed_value <= 10",
    "SELECT count(*) FROM {source} WHERE double_value = 'NaN'::DOUBLE",
    "SELECT count(*) FROM {source} WHERE constant_per_group > 1",
]


def _check(con, source, expected):
    for query, rows in zip(_QUERIES, expected):
        sql = query.format(source=source)
        assert con.execute(sql).fetchall() == rows, sql


@pytest.mark.parametrize("emit_stats", ["0", "1"])
def test_tzdb_mixed_nan_bounds(tmp_path, monkeypatch, emit_stats):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required for companion scan")

    monkeypatch.setenv("BENCH_TENZZA_TZDB_ENCODER", "cpu")
    monkeypatch.setenv("TENZZA_TZDB_EMIT_AGG_STATS", emit_stats)
    shell = tmp_path / "readings.db"
    archive = shell.with_suffix(".tzdb")
    with duckdb.connect(str(shell), config={"threads": 2}) as cpu:
        cpu.execute(_SOURCE)
        expected = [cpu.execute(q.format(source="readings")).fetchall() for q in _QUERIES]
        assert expected[0] == [(7, True, False, False, True, False), (8, False, True, None, None, True)]
        assert expected[1:4] == [[(1,)]] * 3
        cpu.execute("CREATE OR REPLACE TABLE readings AS SELECT * FROM readings LIMIT 0")

    with tenzza.connect(":memory:", device=device, cpu_threads=2) as writer:
        writer.execute(_SOURCE)
        writer.execute(f"COPY readings TO '{archive}' (FORMAT tenzza, RG_SIZE 1024)")

    with tenzza.connect(":memory:", mode="duckdb", device="cpu", cpu_threads=2) as scan:
        _check(scan, f"tenzza_scan_tzdb('{archive}')", expected)
    for disabled in ("0", "1"):
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", disabled)
        with tenzza.connect(str(shell), mode="gpu", device=device, require_native=True,
                            cpu_threads=2, read_only=True) as gpu:
            gpu.execute(f"SET tenzza_disable_specializations = {str(disabled == '1').lower()}")
            _check(gpu, "readings", expected)
            assert tenzza.status(gpu)["cpu_fallback_executions"] == 0
