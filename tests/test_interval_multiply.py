# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DuckDB 1.3.0 binds different interval products for the two operand orders."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
    CREATE TABLE periods AS SELECT * FROM (VALUES
        (0, 0::BIGINT, INTERVAL '1 month 1 day 1 microsecond', 0.99::DOUBLE),
        (1, 1, INTERVAL '1 microsecond', 0.5),
        (2, -2, INTERVAL '3 microseconds', -0.5),
        (3, 17, INTERVAL '-14 months 2 days -21 hours', 1.275),
        (4, -13, INTERVAL '11 months -3 days 1 hour', -2.1),
        (5, NULL, INTERVAL '2 weeks', NULL),
        (6, 2147483648, NULL, 'inf'::DOUBLE)
    ) t(i, n, iv, f);
    CREATE TABLE days AS
        SELECT i, DATE '2000-01-01' + i::INT AS d FROM range(3) t(i);
    CREATE TABLE extremes AS SELECT * FROM (VALUES
        (0, 2147483648::BIGINT, INTERVAL '0 days', 2::DOUBLE),
        (1, 2147483647, INTERVAL '2 months', 2147483647),
        (2, 2147483647, INTERVAL '2 days', 2147483647),
        (3, 2, INTERVAL '9223372036854775807 microseconds', 2),
        (4, 1, INTERVAL '1 microsecond', 'NaN'::DOUBLE),
        (5, -1, INTERVAL '1 day', '-inf'::DOUBLE),
        (6, -2147483648, INTERVAL '1 microsecond', -2147483648),
        (7, 1, INTERVAL '1 month 1431655764 days', 1.5)
    ) t(i, n, iv, f);
    CREATE TABLE mixed AS SELECT i,
        CASE i%3 WHEN 0 THEN 2 WHEN 1 THEN 2147483648 ELSE 1 END AS n,
        CASE i%3 WHEN 0 THEN INTERVAL '2147483647 days'
                 WHEN 1 THEN INTERVAL '0 seconds' ELSE INTERVAL '1 second' END AS iv
        FROM range(1029) t(i)
"""


_QUERIES = [
    # Check components independently. Python timedelta merges months into days.
    """SELECT i, year(n*iv), month(n*iv), day(n*iv), hour(n*iv), microsecond(n*iv),
              year(iv*f), month(iv*f), day(iv*f), hour(iv*f), minute(iv*f), microsecond(iv*f)
       FROM periods ORDER BY i""",
    """SELECT i, multiply(iv, n), multiply(n, iv), DATE '2024-01-31' + iv*f,
              iv*f + DATE '2024-01-31', TIMESTAMP '2024-02-29 03:04:05' - n*iv
       FROM periods ORDER BY i""",
    """SELECT date_part('day', mad(d+i*INTERVAL '4 hours')),
              date_part('hour', mad(d+i*INTERVAL '4 hours')) FROM days""",
    """SELECT epoch_us(i*INTERVAL '9007199254740993 microseconds'),
              epoch_us(INTERVAL '9007199254740993 microseconds'*i) FROM days WHERE i=1""",
    """SELECT i, try(n*iv), try(iv*f) FROM extremes WHERE i<7 ORDER BY i""",
    """SELECT i, n*iv FROM extremes WHERE i BETWEEN 4 AND 6 ORDER BY i""",
    """SELECT i, CASE WHEN i BETWEEN 4 AND 6 THEN n*iv END,
              CASE WHEN i=7 THEN day(iv*f) END FROM extremes ORDER BY i""",
    """SELECT i, INTERVAL '1 microsecond'*n FROM extremes ORDER BY i""",
    """SELECT day(iv*f) FROM extremes WHERE i=7""",
    """SELECT i, try(n*iv) FROM mixed ORDER BY i""",
    """SELECT i, (i::SMALLINT * INTERVAL '3 hours') + to_days(i::INT) FROM days ORDER BY i""",
]


@pytest.mark.parametrize("disabled", [0, 1])
def test_interval_multiply(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "interval.db")
    failures = [
        (f"SELECT {expr} FROM extremes WHERE i={i}", error)
        for expr, indexes, error in [
            ("n*iv", (0,), duckdb.InvalidInputException),
            ("n*iv", (1, 2, 3), duckdb.OutOfRangeException),
            ("iv*f", (1, 2, 3, 4, 5), duckdb.OutOfRangeException),
        ]
        for i in indexes
    ] + [
        # Distinct errors in one batch must report the first active row.
        ("SELECT n*iv FROM mixed", duckdb.OutOfRangeException),
        ("SELECT n*iv FROM mixed WHERE i>0", duckdb.InvalidInputException),
    ]
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(_SETUP)
        expected = [cpu.execute(sql).fetchall() for sql in _QUERIES]
        assert expected[2] == [(1, 4)]
        assert expected[3] == [(9007199254740993, 9007199254740992)]
        for sql, error in failures:
            with pytest.raises(error):
                cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, device=device, mode="gpu", require_native=True,
                        read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, rows in zip(_QUERIES, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or "")
        for sql, error in failures:
            with pytest.raises(error):
                gpu.execute(sql).fetchall()
