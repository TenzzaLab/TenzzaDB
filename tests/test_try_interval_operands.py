# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Checked interval children must keep row-local errors through a SQL TRY."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
    CREATE TABLE periods AS SELECT i,
        CASE i%8 WHEN 0 THEN 2147483648 WHEN 1 THEN 2 WHEN 2 THEN 1
             WHEN 3 THEN NULL WHEN 4 THEN 2 WHEN 5 THEN 2147483648
             WHEN 6 THEN 2147483648 ELSE 3 END::BIGINT AS n,
        CASE i%8 WHEN 1 THEN INTERVAL '2147483647 days' WHEN 2 THEN NULL
             WHEN 6 THEN NULL WHEN 7 THEN INTERVAL '2 hours' ELSE INTERVAL '1 day' END AS iv,
        CASE WHEN i%8 IN (4,5) THEN NULL ELSE DATE '2000-01-01' END AS d,
        CASE WHEN i%8=7 THEN DATE 'infinity' ELSE DATE '2000-01-01' END AS d_inf
    FROM range(2051) r(i)
"""

_EXPRESSIONS = (
    "d+n*iv", "n*iv+d", "d-n*iv", "epoch_us(d+n*iv)", "year(d+n*iv)",
    "(n*iv)::VARCHAR", "n*iv+iv", "(d+n*iv) IS NULL", "(d+n*iv) IS NOT NULL",
    "coalesce(n*iv, INTERVAL '12 hours')", "coalesce(d+n*iv, TIMESTAMP '2001-01-01')",
    "d+iv*n", "iv+n*iv", "n*iv-iv", "year(n*iv+d)",
    "(n*iv) IS NULL", "(n*iv) IS NOT NULL", "(n*iv+iv) IS NULL", "(n*iv+iv) IS NOT NULL",
    "coalesce(iv+n*iv, INTERVAL '1 month')", "coalesce((n*iv)::VARCHAR, 'nil')",
    "year(d+n*iv) IS NULL", "coalesce(year(d+n*iv),0)", "coalesce(epoch_us(d+n*iv),0)",
    "coalesce(year(d_inf+n*iv),0)", "year(d_inf+n*iv) IS NULL",
    "coalesce(try_cast(d_inf+n*iv AS TIME), TIME '12:00')",
    "try_cast(d_inf+n*iv AS TIME) IS NULL",
    "try_cast(DATE '2500-01-01'+n*iv AS TIMESTAMP_NS) IS NULL",
    "coalesce(try_cast(DATE '2500-01-01'+n*iv AS TIMESTAMP_NS), TIMESTAMP_NS '2000-01-01')",
    "d+n*iv>d", "d+n*iv IS DISTINCT FROM d", "d+n*iv IS NOT DISTINCT FROM d",
    "CASE WHEN i%8<>1 THEN d+n*iv ELSE d END", "(d+n*iv>d) AND i%8<>0",
    "(d+n*iv>d) OR i%8=0", "day(n*iv)=1", "epoch_us(n*iv)>0",
    "coalesce(n*iv,iv) IS NULL",
    "(d+coalesce(iv,to_years(n))) IS NULL",
    "coalesce(d+coalesce(iv,to_years(n)),TIMESTAMP '2001-01-01')",
    "d+to_years(n)", "d+to_months(n)", "d+to_seconds(n*1e15)",
)


def _oracle(cpu, expr):
    # DuckDB 1.3.0 may replay CASE/COALESCE at the original row index into
    # a one-row buffer. Evaluate each distinct input individually.
    return [cpu.execute(f"SELECT TRY({expr}) FROM periods WHERE i={i}").fetchone()[0] for i in range(8)]


def _assert_native(gpu):
    status = tenzza.status(gpu)
    assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
    assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""), status


@pytest.mark.parametrize("disabled", [0, 1])
def test_nested_try_intervals(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "nested_intervals.db")
    strict = (
        ("SELECT d+n*iv FROM periods WHERE i%8=0", duckdb.InvalidInputException),
        ("SELECT n*iv+d FROM periods WHERE i%8=1", duckdb.OutOfRangeException),
        ("SELECT coalesce(n*iv,iv) FROM periods WHERE i%8=0", duckdb.InvalidInputException),
    )
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(_SETUP)
        expected = {expr: _oracle(cpu, expr) for expr in _EXPRESSIONS}
        assert expected["(d+n*iv) IS NULL"] == [None, None, True, True, True, None, True, False]
        assert expected["coalesce(year(d_inf+n*iv),0)"][7] == 0
        assert expected["year(d_inf+n*iv) IS NULL"][7] is True
        for sql, error in strict:
            with pytest.raises(error):
                cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, device=device, mode="gpu", require_native=True,
                        read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for expr, pattern in expected.items():
            rows = gpu.execute(f"SELECT i, TRY({expr}) FROM periods ORDER BY i").fetchall()
            assert rows == [(i, pattern[i % 8]) for i in range(2051)], expr
            _assert_native(gpu)
        for expr in ("d+n*iv", "d-n*iv", "n*iv+d"):
            rows = gpu.execute(f"SELECT TRY({expr}) FROM periods WHERE i%8=0").fetchall()
            assert rows == [(None,)] * 257
            _assert_native(gpu)
        for sql, error in strict:
            with pytest.raises(error):
                gpu.execute(sql).fetchall()
