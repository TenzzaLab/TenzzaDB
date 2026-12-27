# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DATE quantiles convert only the selected order statistics to TIMESTAMP."""
import datetime
import os
from pathlib import Path
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
CREATE TABLE days AS
SELECT g::INTEGER AS g, i::INTEGER AS i,
       CASE WHEN i=3 THEN DATE '500000-01-01'
            WHEN i<3 THEN DATE '2000-01-01'+(g*4+i)::INTEGER END AS d
FROM range(129) a(g) CROSS JOIN range(5) b(i);
CREATE TABLE edges AS
SELECT g, i, DATE '1970-01-01'+offset_days::INTEGER AS d
FROM (VALUES (0,0,-106751992), (0,1,-106751991), (0,2,106751991), (0,3,106751992),
             (1,0,NULL), (1,1,NULL)) a(g,i,offset_days);
CREATE TABLE special_days AS
SELECT g, s::DATE AS d
FROM (VALUES (0,'-infinity'),(0,'infinity'),(1,'1970-01-01'),(1,'infinity'),
             (2,'-infinity'),(2,'1970-01-01'),(3,'infinity'),(3,'infinity')) a(g,s)
"""

_VALID = [
    "SELECT quantile_cont(d,0.25), median(d), quantile_cont(d,0.75) FILTER(WHERE i<3) FROM days WHERE g=0",
    "SELECT quantile_cont(d,[0,0.25,0.5]), quantile_cont(d,[-0.5,-1.0]) FROM days WHERE g=0",
    "SELECT g, median(d), quantile_cont(d,0.5), quantile_cont(d,0.25), quantile_cont(d,-0.75) "
    "FROM days WHERE g<3 GROUP BY g ORDER BY g",
    "SELECT g, median(d), quantile_cont(d,0.25), quantile_cont(d,0.75) FILTER(WHERE i<3) "
    "FROM days GROUP BY g ORDER BY g",
    "SELECT g, quantile_cont(d,[0,0.25,0.5]), quantile_cont(d,[-0.5,-1.0]), "
    "quantile_cont(d,[0,0.75,1]) FILTER(WHERE i<3) FROM days GROUP BY g ORDER BY g",
    "SELECT g, epoch_us(quantile_cont(d,0) FILTER(WHERE i IN (1,2))), "
    "epoch_us(quantile_cont(d,1) FILTER(WHERE i IN (1,2))), median(d) FROM edges GROUP BY g ORDER BY g",
    "SELECT g, quantile_cont(d,[0,1]), epoch_us(median(d)) FROM special_days GROUP BY g ORDER BY g",
    "SELECT g, quantile_cont(d,0.75) FILTER(WHERE i=4) FROM days GROUP BY g ORDER BY g",
    "SELECT median(d) FILTER(WHERE i=4) FROM days",
    "SELECT date_part('day',mad(d)), date_part('hour',mad(d)) FROM days WHERE g=0 AND i<3",
    "SELECT g, mad(d) FILTER(WHERE i<3) FROM days GROUP BY g ORDER BY g",
    "SELECT i,median(d) OVER(ORDER BY i ROWS UNBOUNDED PRECEDING) FROM days WHERE g=0 ORDER BY i",
    "SELECT i,quantile_cont(d,0.25) FILTER(WHERE i<3) OVER(ORDER BY i ROWS BETWEEN CURRENT ROW AND "
    "1 FOLLOWING) FROM days WHERE g=0 ORDER BY i",
]

_INVALID = [
    "SELECT mad(d) FROM days WHERE g=0",
    "SELECT quantile_cont(d,0.75) FROM days WHERE g=0",
    "SELECT median(d) FROM days WHERE i=3",
    "SELECT quantile_cont(d,[0.5,1.0]) FROM days WHERE g=0",
    "SELECT quantile_cont(d,[-0.5,-0.25]) FROM days WHERE g=0",
    "SELECT g, quantile_cont(d,0.75) FROM days WHERE g<3 GROUP BY g",
    "SELECT g, quantile_cont(d,1) FROM days GROUP BY g",
    "SELECT g, quantile_cont(d,[0.25,1]) FROM days GROUP BY g",
    "SELECT g, quantile_cont(d,0) FROM edges GROUP BY g",
]


@pytest.mark.parametrize("disabled", [False, True])
def test_date_quantile_endpoints(tmp_path: Path, monkeypatch, disabled: bool):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native device required")
    db = str(tmp_path / "dates.db")
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(_SETUP)
        expected = [cpu.execute(q).fetchall() for q in _VALID]
        assert expected[0] == [(datetime.datetime(2000, 1, 1, 18),
                                datetime.datetime(2000, 1, 2, 12),
                                datetime.datetime(2000, 1, 2, 12))]
        for sql in _INVALID:
            with pytest.raises(duckdb.InvalidInputException):
                cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, mode="gpu", device=device, read_only=True,
                        require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(_VALID, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert not re.search(r"host_scalar_rows=[1-9]", status["support_message"] or ""), status
        for sql in _INVALID:
            with pytest.raises(duckdb.InvalidInputException):
                gpu.execute(sql).fetchall()
        assert gpu.execute(_VALID[0]).fetchall() == expected[0]
