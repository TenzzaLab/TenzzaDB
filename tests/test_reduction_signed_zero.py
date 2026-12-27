# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Distinguish exact cancellation from a floating average rounding down to negative zero."""

import os
import struct

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

_SETUP = """
CREATE TABLE measurements AS
SELECT i, i % 5 AS g, IF(i % 2 = 0, -5e-324::DOUBLE, 0.0::DOUBLE) AS x,
       CASE WHEN i % 3 = 0 THEN NULL WHEN i % 3 = 1 THEN -5e-324::DOUBLE ELSE 0::DOUBLE END AS y
FROM range(8190) r(i)
"""

_QUERIES = [
    "SELECT avg(x), avg(-x), avg(y), avg(x) FILTER (WHERE i < 2), "
    "avg(x) FILTER (WHERE i < 0), avg(x-x), sum(x) FROM measurements",
    "SELECT g, avg(x), avg(y) FROM measurements GROUP BY g ORDER BY g",
    "SELECT g, avg(DISTINCT x) FROM measurements GROUP BY g ORDER BY g",
    "SELECT i, avg(x) OVER (PARTITION BY g) FROM measurements ORDER BY i",
    "SELECT i, avg(x) OVER (ORDER BY i ROWS BETWEEN CURRENT ROW AND 1 FOLLOWING) "
    "FROM measurements ORDER BY i",
    "SELECT i, avg(x) OVER (ORDER BY i ROWS BETWEEN 2 PRECEDING AND CURRENT ROW "
    "EXCLUDE CURRENT ROW) FROM measurements ORDER BY i",
    "SELECT i, avg(x) OVER (ORDER BY i ROWS UNBOUNDED PRECEDING) "
    "FROM measurements ORDER BY i",
    "SELECT i, avg(-0.0::DOUBLE) OVER (ORDER BY i ROWS UNBOUNDED PRECEDING) "
    "FROM measurements ORDER BY i",
]


def _bits(rows):
    return [tuple(struct.pack(">d", v) if isinstance(v, float) else v for v in row) for row in rows]


@pytest.mark.parametrize("disabled", [False, True])
def test_reduction_signed_zero(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native device required")
    path = str(tmp_path / "means.db")
    with duckdb.connect(path, config={"threads": 2}) as setup:
        setup.execute(_SETUP)
    with duckdb.connect(path, read_only=True, config={"threads": 2}) as ref:
        expected = [_bits(ref.execute(query).fetchall()) for query in _QUERIES]
    neg, pos = struct.pack(">d", -0.0), struct.pack(">d", 0.0)
    assert expected[0][0][:6] == (neg, pos, neg, neg, None, pos)
    assert expected[-1][0][1] == pos
    assert expected[-2][1][1] == neg
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(path, mode="gpu", device=device, require_native=True,
                        read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for query, rows in zip(_QUERIES, expected):
            assert _bits(gpu.execute(query).fetchall()) == rows, query
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert "host_scalar_rows=" not in (status["support_message"] or ""), status
