# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Calendar division uses a nonzero reciprocal and preserves SQL error boundaries."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
    CREATE TABLE ratios AS
    SELECT i, CASE i%13 WHEN 0 THEN INTERVAL '1 month -2 days 1 microsecond'
                       WHEN 1 THEN INTERVAL '3 microseconds'
                       WHEN 2 THEN INTERVAL '-2 days 3 hours'
                       WHEN 3 THEN INTERVAL '1 year 3 months 5 days'
                       WHEN 10 THEN NULL
                       ELSE INTERVAL '1 day' END AS iv,
              CASE i%13 WHEN 0 THEN 3 WHEN 1 THEN 2 WHEN 2 THEN -2.5
                        WHEN 3 THEN 0.875 WHEN 4 THEN 0 WHEN 5 THEN '-0'::DOUBLE
                        WHEN 6 THEN 'Infinity'::DOUBLE WHEN 7 THEN '-Infinity'::DOUBLE
                        WHEN 8 THEN NULL WHEN 9 THEN 'NaN'::DOUBLE
                        WHEN 10 THEN 'NaN'::DOUBLE WHEN 11 THEN 1e-310
                        ELSE 1e-10 END AS f
    FROM range(1043) r(i)
"""

_QUERIES = (
    "SELECT i, (iv/f)::VARCHAR FROM ratios WHERE i%13 < 9 ORDER BY i",
    "SELECT i, day(iv/3), hour(iv/3), minute(iv/3), microsecond(iv/3) FROM ratios ORDER BY i",
    "SELECT i, TRY(iv/f)::VARCHAR FROM ratios ORDER BY i",
    "SELECT i, TRY(DATE '2024-02-29'+iv/f) FROM ratios ORDER BY i",
    "SELECT i, (CASE WHEN i%13<9 THEN iv/f END)::VARCHAR FROM ratios ORDER BY i",
)


@pytest.mark.parametrize("disabled", [0, 1])
def test_interval_divide(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "ratios.db")
    fail = [f"SELECT iv/f FROM ratios WHERE i%13={j}" for j in (9, 11, 12)]
    consumer = "TRY(coalesce(iv/f,INTERVAL '3 days'))::VARCHAR"
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(_SETUP)
        expected = [cpu.execute(sql).fetchall() for sql in _QUERIES]
        # Check genuine NULL results separately from arithmetic failure.
        pattern = [cpu.execute(f"SELECT {consumer} FROM ratios WHERE i={i}").fetchone()[0]
                   for i in range(13)]
        assert pattern[4:6] == ["3 days", "3 days"]
        assert pattern[9:] == [None, "3 days", None, None]
        for sql in fail:
            with pytest.raises(duckdb.OutOfRangeException):
                cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, device=device, mode="gpu", require_native=True,
                        read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        queries = _QUERIES + (f"SELECT i, {consumer} FROM ratios ORDER BY i",)
        expected.append([(i, pattern[i%13]) for i in range(1043)])
        for sql, rows in zip(queries, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""), status
        for sql in fail:
            with pytest.raises(duckdb.OutOfRangeException):
                gpu.execute(sql).fetchall()
