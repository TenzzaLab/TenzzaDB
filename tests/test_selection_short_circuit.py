# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DuckDB Select masks skipped operands, while Execute produces strict SQL booleans."""

import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
CREATE TABLE operands AS
SELECT i, CASE i%3 WHEN 0 THEN 'bad' WHEN 1 THEN '1' ELSE '2' END AS s,
       CASE i%3 WHEN 0 THEN TRUE WHEN 1 THEN FALSE ELSE NULL END AS b,
       CASE WHEN i%3=0 THEN 2147483647 ELSE 1 END AS x
FROM range(10000) t(i)
"""

_SELECTIONS = [
    "SELECT count(*) FROM operands WHERE s='bad' OR s::INTEGER>1",
    "SELECT count(*) FROM operands WHERE i%3=0 OR s::INTEGER>1",
    "SELECT count(*) FROM operands WHERE b OR s::INTEGER>1",
    "SELECT count(*) FROM operands WHERE b OR x+1>1",
    "SELECT count(*) FROM operands WHERE i%3<>0 AND x+1>1",
    "SELECT count(*) FROM operands WHERE (b OR s::INTEGER>1) AND i>0",
    # A column RHS prevents constant-bound simplification of the checked sum.
    "SELECT i, CASE WHEN b OR x+1>i::INT THEN x ELSE 0 END FROM operands ORDER BY i",
    "SELECT sum(CASE WHEN i%3<>0 AND x+1>i::INT THEN 1 ELSE 0 END) FROM operands",
    "SELECT sum(CASE WHEN (b OR x+1>i::INT) AND i%2=0 THEN 1 ELSE 0 END) FROM operands",
    "SELECT i, CASE WHEN b OR x+1>1 THEN x ELSE 0 END FROM operands ORDER BY i",
    "SELECT i, CASE WHEN i%3<>0 AND x+1>1 THEN x ELSE -1 END FROM operands ORDER BY i",
    "SELECT i, CASE WHEN (b OR x+1>1) AND i%2=0 THEN x ELSE -1 END FROM operands ORDER BY i",
    "SELECT i, CASE WHEN b OR s::INTEGER>1 THEN 1 ELSE 0 END FROM operands ORDER BY i",
    "SELECT i, CASE WHEN i%7=0 THEN '-' WHEN b OR s::INTEGER>1 THEN 'y' ELSE 'n' END "
    "FROM operands ORDER BY i",
    "SELECT i, b OR try_cast(s AS INTEGER)>1, b AND try_cast(s AS INTEGER)>1 "
    "FROM operands ORDER BY i",
]

_OVERFLOW = [
    "SELECT sum(CASE WHEN i%3=1 OR x+1>i::INT THEN 1 ELSE 0 END) FROM operands",
    "SELECT sum(CASE WHEN (b OR x+1>i::INT) IS TRUE THEN 1 ELSE 0 END) FROM operands",
]

_STRICT = [
    "SELECT count(b OR s::INTEGER>1) FROM operands",
    "SELECT count(*) FROM operands WHERE (b OR s::INTEGER>1) IS TRUE",
    "SELECT count(*) FROM operands WHERE NOT (NOT b AND s::INTEGER<=1)",
    "SELECT count(*) FILTER(WHERE b OR s::INTEGER>1) FROM operands",
    "SELECT count(*) FROM operands WHERE i%3=1 OR s::INTEGER>1",
]


@pytest.mark.parametrize("disabled", [False, True])
def test_selected_and_eager_conjunctions(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "conditions.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(_SETUP)
        cpu.execute("CHECKPOINT")
        expected = [cpu.execute(q).fetchall() for q in _SELECTIONS]
        assert expected[2] == [(6667,)]
        for sql in _STRICT:
            with pytest.raises(duckdb.ConversionException):
                cpu.execute(sql).fetchall()
        for sql in _OVERFLOW:
            with pytest.raises(duckdb.OutOfRangeException):
                cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, mode="gpu", read_only=True, require_native=True,
                        device=device, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(_SELECTIONS, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
            assert not re.search(r"host_scalar_rows=[1-9]", st["support_message"] or ""), st
        for sql in _STRICT:
            with pytest.raises(duckdb.ConversionException):
                gpu.execute(sql).fetchall()
        for sql in _OVERFLOW:
            with pytest.raises(duckdb.OutOfRangeException):
                gpu.execute(sql).fetchall()


@pytest.mark.parametrize("disabled", [False, True])
def test_large_predicate_order(tmp_path, monkeypatch, disabled):
    """Exercise the prefilter ranker, including OR after a flattened AND."""
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "ranked.duckdb")
    queries = [
        "SELECT count(*) FROM ranked WHERE (b OR s::INTEGER>1) AND i%11<>4",
        "SELECT count(*) FROM ranked WHERE b IS NOT TRUE AND s::INTEGER>1",
        "SELECT count(*) FROM ranked WHERE i%11<>4 AND i%3=0 AND b",
    ]
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("""CREATE TABLE ranked AS
            SELECT i, CASE i%3 WHEN 0 THEN 'bad' WHEN 1 THEN '1' ELSE '2' END s,
                   CASE i%3 WHEN 0 THEN TRUE WHEN 1 THEN FALSE ELSE NULL END b
            FROM range(300000) t(i)""")
        cpu.execute("CHECKPOINT")
        expected = [cpu.execute(query).fetchall() for query in queries]
        assert expected[0] == [(181818,)]
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, mode="gpu", read_only=True, require_native=True,
                        device=device, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(queries, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
            assert not re.search(r"host_scalar_rows=[1-9]", st["support_message"] or ""), st
