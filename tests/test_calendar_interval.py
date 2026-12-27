# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DATE-domain month clamping, day displacement and timestamp construction."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
    CREATE TABLE calendar_rows AS SELECT * FROM (VALUES
        (0, TIMESTAMP '294247-01-01', INTERVAL '1 month -40 days'),
        (1, TIMESTAMP '294247-01-01', INTERVAL '1 month'),
        (2, TIMESTAMP '2000-01-31 23:59:59.999999', INTERVAL '1 month -40 days 1 microsecond'),
        (3, TIMESTAMP '1970-01-01', INTERVAL '294000 years -950000 days'),
        (4, TIMESTAMP '1970-01-01', INTERVAL '-294000 years 950000 days'),
        (5, TIMESTAMP '1970-01-01', INTERVAL '106751992 days -24 hours'),
        (6, TIMESTAMP '1970-01-01', INTERVAL '-106751991 days -1 microsecond'),
        (7, TIMESTAMP '1970-01-01', INTERVAL '2147483647 days'),
        (8, TIMESTAMP '294247-01-10 04:00:54.775806', INTERVAL '1 microsecond'),
        (9, TIMESTAMP 'infinity', INTERVAL '2147483647 days'),
        (10, TIMESTAMP '-infinity', INTERVAL '-294000 years'),
        (11, NULL, INTERVAL '1 month'),
        (12, TIMESTAMP '2001-01-31', NULL)
    ) t(i, ts, iv);
    CREATE TABLE shift_rows AS SELECT * FROM (VALUES
        (0, DATE '294247-01-01', 1, 1::BIGINT),
        (1, DATE '5000000-01-01', 0, 0),
        (2, DATE '200000-01-01', -120000000, -1),
        (3, DATE '1970-01-03', 0, -9223372036854775808),
        (4, DATE '1970-01-01', 2147483647, 0),
        (5, DATE '2024-01-31', 1, 86399999999),
        (6, DATE 'infinity', 2147483647, NULL),
        (7, NULL, 1, NULL)
    ) t(i, d, n, us);
    CREATE TABLE counts AS SELECT * FROM (VALUES
        (0, DATE '294247-01-01', 1::BIGINT),
        (1, DATE '1970-01-01', 2147483647),
        (2, DATE '1970-01-01', 2147483648),
        (3, DATE '1970-01-01', -2147483649),
        (4, DATE '1970-01-01', 9223372036854775807),
        (5, DATE '2023-02-28', 2)
    ) t(i,d,n)
"""


_SUCCESS = [
    """SELECT epoch_us(ts+iv) FROM calendar_rows WHERE i=0""",
    """SELECT i, epoch_us(try(ts+iv)) FROM calendar_rows ORDER BY i""",
    """SELECT i, epoch_us(try(iv+ts)) FROM calendar_rows ORDER BY i""",
    """SELECT i, epoch_us(try(ts-iv)) FROM calendar_rows ORDER BY i""",
    """SELECT i, epoch_us(ts + INTERVAL '1 month -40 days'),
              epoch_us(INTERVAL '1 month -40 days' + ts),
              epoch_us(ts - INTERVAL '-1 month 40 days')
       FROM calendar_rows ORDER BY i""",
    """SELECT i, epoch_us(try(ts + INTERVAL '1 month')) FROM calendar_rows ORDER BY i""",
    """SELECT i, epoch_us(try(ts - INTERVAL '1 microsecond')) FROM calendar_rows ORDER BY i""",
    """SELECT i, epoch_us(ts + iv), isinf(ts+iv)
       FROM calendar_rows WHERE i NOT IN (1,6,7,8) ORDER BY i""",
    """SELECT i, epoch_us(try(d + INTERVAL '1 month -40 days')) FROM shift_rows ORDER BY i""",
    """SELECT i, epoch_us(try(d + to_days(n))) FROM shift_rows ORDER BY i""",
    """SELECT i, epoch_us(try(to_months(n)+d)) FROM shift_rows ORDER BY i""",
    """SELECT i, epoch_us(try(d-to_microseconds(us))) FROM shift_rows ORDER BY i""",
    """SELECT i, epoch_us(d+to_days(n)), epoch_us(d-to_microseconds(us))
       FROM shift_rows WHERE i BETWEEN 2 AND 3 ORDER BY i""",
    """SELECT i, epoch_us(try(d+to_years(n))) FROM shift_rows ORDER BY i""",
    """SELECT i, epoch_us(try(d+to_seconds(us::DOUBLE))) FROM shift_rows ORDER BY i""",
] + [
    f"SELECT i, epoch_us(try(d+to_{unit}(n))) FROM counts ORDER BY i"
    for unit in ("years", "quarters", "months", "weeks", "days", "decades", "centuries", "millennia")
]


@pytest.mark.parametrize("disabled", [0, 1])
def test_calendar_interval_order(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "calendar.db")
    failures = [
        ("SELECT ts+iv FROM calendar_rows WHERE i IN (1,7)", duckdb.ConversionException),
        ("SELECT ts+iv FROM calendar_rows WHERE i=6", duckdb.ConversionException),
        ("SELECT ts+iv FROM calendar_rows WHERE i=7", duckdb.OutOfRangeException),
        ("SELECT ts+iv FROM calendar_rows WHERE i=8", duckdb.ConversionException),
        ("SELECT ts+INTERVAL '1 month' FROM calendar_rows WHERE i=1", duckdb.ConversionException),
        ("SELECT d+to_months(n) FROM shift_rows WHERE i=0", duckdb.ConversionException),
        ("SELECT d+to_days(n) FROM shift_rows WHERE i=1", duckdb.ConversionException),
        ("SELECT d+to_days(n) FROM shift_rows WHERE i=4", duckdb.OutOfRangeException),
        ("SELECT d+to_years(n) FROM shift_rows WHERE i=6", duckdb.OutOfRangeException),
        # Constructor errors take precedence over a parent timestamp failure in an earlier row.
        ("SELECT d+to_years(n) FROM counts WHERE i<2", duckdb.OutOfRangeException),
    ] + [
        (f"SELECT d+to_{unit}(n) FROM counts WHERE i=2", duckdb.InvalidInputException)
        for unit in ("years", "quarters", "months", "weeks", "days", "decades", "centuries", "millennia")
    ] + [
        (f"SELECT to_{unit}(n) FROM counts WHERE i=1", duckdb.OutOfRangeException)
        for unit in ("years", "quarters", "weeks", "decades", "centuries", "millennia")
    ]
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(_SETUP)
        expected = [cpu.execute(sql).fetchall() for sql in _SUCCESS]
        assert expected[0] == [(9223370467200000000,)]
        for sql, error in failures:
            with pytest.raises(error):
                cpu.execute(sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, device=device, mode="gpu", require_native=True,
                        read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, rows in zip(_SUCCESS, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or "")
        for sql, error in failures:
            with pytest.raises(error):
                gpu.execute(sql).fetchall()
