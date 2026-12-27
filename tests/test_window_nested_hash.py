# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Moving window quantiles use DuckDB's radix count for nested partition keys."""
import os

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _setup(cpu):
    cpu.execute("""CREATE TABLE large_parts AS SELECT i,i::DOUBLE AS x,
        [i%3] AS l, [i%3]::BIGINT[1] AS a, map(['a'],[i%3]) AS m,
        [i%3,i%2] AS pair, [i%3,i%2]::BIGINT[2] AS fixed_pair
        FROM range(90)t(i)""")
    cpu.execute("""CREATE TABLE short_parts AS SELECT g,i,i::DOUBLE AS x,
        [g, (g%5)::BIGINT, NULL] AS l, [g,g%3]::BIGINT[2] AS a,
        [g,CASE WHEN g%4=0 THEN NULL ELSE g%3 END]::DOUBLE[2] AS vec,
        map(['a','b'],[g,CASE WHEN g%4=0 THEN NULL ELSE g%3 END]) AS m,
        [struct_pack(k:=g, val:=g%5)] AS entries, [[g],[g%5,NULL]] AS nested,
        CASE WHEN g%4=0 THEN NULL WHEN g%4=1 THEN [] ELSE [g%3,g] END AS sparse,
        []::BIGINT[] AS empty_items
        FROM range(32)t(g),range(8)r(i) WHERE i < 2+(g%7)""")
    cpu.execute("CHECKPOINT")


def _queries():
    for key in ["l", "a", "m", "pair", "fixed_pair"]:
        yield (f"SELECT i, median(x) OVER w, quantile_disc(x,-0.25) OVER w FROM large_parts "
               f"WINDOW w AS (PARTITION BY {key} ORDER BY i ROWS BETWEEN 6 PRECEDING "
               "AND CURRENT ROW) ORDER BY i")
    for key in ["l", "a", "vec", "m", "entries", "nested", "g%3,l", "g%3,a", "g%3,m",
                "sparse,g", "g,sparse", "empty_items,g", "g,empty_items"]:
        yield (f"SELECT g,i,quantile_disc(x,-0.25) OVER (PARTITION BY {key} ORDER BY i "
               "ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) FROM short_parts ORDER BY g,i")


@pytest.mark.parametrize("disabled", [0, 1])
def test_nested_partition_hash(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "nested_partitions.db")
    queries = list(_queries())
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        _setup(cpu)
        expected = [cpu.execute(sql).fetchall() for sql in queries]
        # Equal-sized SQL partitions can select different rank directions
        # because additional partitions share their radix bucket.
        assert {v for g, i, v in expected[5] if i == 1 and 2 + g % 7 <= 6} == {0.0, 1.0}
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(db, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, rows in zip(queries, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
