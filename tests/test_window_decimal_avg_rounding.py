# SPDX-License-Identifier: Apache-2.0
"""Exact typed window AVG, including scale, cancellation, and empty frames."""

import os
import re
from contextlib import closing

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_CREATE = """
CREATE TABLE samples AS
SELECT i, (i // 3)::INTEGER AS g,
       (CASE WHEN i % 3 = 2 THEN 0.01 ELSE 0 END)::DECIMAL(15,2) AS x,
       (CASE WHEN i % 3 = 2 THEN -0.01 ELSE 0 END)::DECIMAL(4,2) AS y,
       (CASE WHEN i % 3 = 0 THEN 9007199254740993
             WHEN i % 3 = 1 THEN -9007199254740992 END)::BIGINT AS z,
       (CASE WHEN i % 3 = 0 THEN 1234.00000000000000000000000001
             WHEN i % 3 = 1 THEN -1234.00000000000000000000000000 END)::DECIMAL(38,26) AS wide
FROM range(12288) AS r(i);
CREATE TABLE movements AS SELECT * FROM (VALUES
    (DATE '2024-01-01', 100000000000.00::DECIMAL(15,2)),
    (DATE '2024-03-01', 0.01::DECIMAL(15,2)),
    (DATE '2024-03-02', NULL::DECIMAL(15,2)),
    (DATE '2024-03-03', -0.04::DECIMAL(15,2)),
    (DATE '2024-05-01', NULL::DECIMAL(15,2))
) v(d,x)
"""

_QUERIES = (
    "SELECT i, avg(x) OVER w, avg(y) OVER w, sum(x) OVER w FROM samples "
    "WINDOW w AS (ORDER BY i ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) ORDER BY i",
    "SELECT i, avg(x) OVER w, avg(z) OVER w FROM samples WINDOW w AS (PARTITION BY g) ORDER BY i",
    "SELECT i, avg(x + 0.00) OVER w, avg(z + 1) OVER w FROM samples "
    "WINDOW w AS (PARTITION BY g ORDER BY i ROWS UNBOUNDED PRECEDING) ORDER BY i",
    "SELECT i, avg(x) FILTER (WHERE i > 2) OVER w, avg(wide) OVER w FROM samples "
    "WINDOW w AS (ORDER BY i ROWS BETWEEN 3 PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW) ORDER BY i",
    "SELECT i, avg(wide) OVER (PARTITION BY g ORDER BY i), "
    "avg(DISTINCT x) OVER (PARTITION BY g ORDER BY i ROWS UNBOUNDED PRECEDING) FROM samples ORDER BY i",
    "SELECT i, avg(x) OVER w, avg(z) OVER w FROM samples "
    "WINDOW w AS (ORDER BY i::HUGEINT RANGE BETWEEN 2 PRECEDING AND CURRENT ROW) ORDER BY i",
    "SELECT d, avg(x) OVER w, avg(x) FILTER (WHERE x < 0) OVER w, sum(x) OVER w FROM movements "
    "WINDOW w AS (ORDER BY d RANGE BETWEEN INTERVAL 1 MONTH PRECEDING AND CURRENT ROW) ORDER BY d",
)


@pytest.mark.parametrize("disabled", [False, True])
def test_window_decimal_avg_rounding(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("requires GPU")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    path = str(tmp_path / "samples.duckdb")
    with closing(duckdb.connect(path, config={"threads": "2"})) as oracle:
        oracle.execute(_CREATE)
        expected = [oracle.execute(query).fetchall() for query in _QUERIES]
    # Rounding the mean first loses one ULP even on these three ordinary inputs.
    assert expected[0][2][1] == 1 / 300 != (1 / 3) / 100
    assert expected[-1][1][1] == 0.01 != (1e11 + 0.01) - 1e11

    with closing(tenzza.connect(path, mode="gpu", device=device, require_native=True,
                                read_only=True, cpu_threads=2)) as con:
        if disabled:
            con.execute("SET tenzza_disable_specializations = true")
        for query, rows in zip(_QUERIES, expected):
            actual = con.execute(query).fetchall()
            status = tenzza.status(con)
            assert status["selected_engine"] == "tenzza", status
            assert status["cpu_fallback_executions"] == 0, status
            assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""), status
            assert actual == rows, query
