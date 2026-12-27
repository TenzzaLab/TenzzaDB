# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Compare ASOF probe eligibility to DuckDB's physical partition semantics."""
import os

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.parametrize("disabled", [0, 1])
def test_asof_partition_validity(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    path = str(tmp_path / "asof.db")
    predicates = [
        "a.k IS NOT DISTINCT FROM b.k", "a.k=b.k", "a.k=b.k AND a.j=b.j",
        "a.j=b.j AND a.k IS NOT DISTINCT FROM b.k",
    ]
    sqls = [
        f"SELECT a.i, b.i FROM a ASOF {join} JOIN b ON {pred} AND a.i{op}b.i ORDER BY a.i"
        for join in ("", "LEFT") for pred in predicates for op in ("<", "<=", ">", ">=")
    ]
    sqls.append("SELECT a.i, count(*) FROM a JOIN b ON a.k IS NOT DISTINCT FROM b.k GROUP BY 1 ORDER BY 1")
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        for table, n in [("a", 1537), ("b", 881)]:
            cpu.execute(f"""CREATE TABLE {table} AS SELECT i,
                CASE WHEN i%13<>0 THEN i%7 END AS k, CASE WHEN i%9<>0 THEN i%5 END AS j
                FROM range({n}) t(i)""")
        cpu.execute("CHECKPOINT")
        expected = [cpu.execute(q).fetchall() for q in sqls]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(path, device=device, mode="gpu", read_only=True, cpu_threads=2, require_native=True) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for q, rows in zip(sqls, expected):
            assert gpu.execute(q).fetchall() == rows, q
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
