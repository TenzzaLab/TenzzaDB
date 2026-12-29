# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DuckDB interval grammar and checked text casts inside SQL TRY."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_TEXT = (
    None, "", " ", "NULL", "invalid", "1 day", "2 hours 30 minutes", "-1.5 weeks",
    "1 year 2 months -3 days 4:05:06.123456789", "123456:7:8.9", "-01:02:03",
    "1 minute -00:00:02", "@ 2 years 3 months AGO", "1 week 3 days aGo", "1.25 years",
    "1.25 quarters", "1.75 months", "1.5 centuries", "-3.25 DECS", "1.1 millennia",
    "2 mon 5 d", "4 dayofmonth", "1 weekofyear", "1.5 m", "-0.375 HRS", "01:00:",
    "2.", "12", "1.23456789", "1:00:00 suffix", "1 day 12", "1 day 2.5",
    "1.4 milliseconds", "-1.5 microseconds", "1.75 usecs", "2.75 msecond",
    "0:60:00", "1:02:60", "1000000000:0:00", "1e3 seconds", "P1Y", "+1 day",
    "2 quarters 3 fortnights", "2 days ago extra", "2 days\t3 h\n1 sec",
    "1 DAY" + " " * 1024 + "2 seconds",
    "-2147483648 days ago", "-2147483648 months ago",
    "9223372036854775807 microseconds 00:00:00.000001",
    "9223372036854775807.5 microseconds", "-9223372036854775807 microseconds -1 microsecond ago",
    "2147483648 days", "999999999999999999999999 seconds", "9223372036854775807 microseconds 1 second",
)

_WRAPPERS = (
    "TRY(day(s::INTERVAL))", "TRY((s::INTERVAL)::VARCHAR)",
    "TRY(d+s::INTERVAL)", "TRY(s::INTERVAL+d)", "TRY(d-s::INTERVAL)",
    "TRY((s::INTERVAL) IS NULL)", "TRY((s::INTERVAL) IS NOT NULL)",
    "TRY(coalesce(s::INTERVAL, INTERVAL '3 days'))::VARCHAR",
    "TRY(coalesce(day(s::INTERVAL),0))", "TRY((d+s::INTERVAL) IS NULL)",
    "TRY(coalesce(d+s::INTERVAL, TIMESTAMP '2021-02-03'))",
    "TRY(CASE WHEN i%2=0 THEN s::INTERVAL ELSE INTERVAL '1 month' END)::VARCHAR",
)


def _native(gpu, sql):
    rows = gpu.execute(sql).fetchall()
    status = tenzza.status(gpu)
    assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
    assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""), status
    return rows


@pytest.mark.parametrize("disabled", [0, 1])
def test_native_interval_parser_in_try(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "text.db")
    grammar = "SELECT i, TRY(s::INTERVAL)::VARCHAR FROM words ORDER BY i"
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("CREATE TABLE words(i INTEGER, s VARCHAR)")
        cpu.executemany("INSERT INTO words VALUES (?, ?)", list(enumerate(_TEXT)))
        exact = cpu.execute(grammar).fetchall()
        cpu.execute("""CREATE TABLE dates AS SELECT i,
            CASE i%8 WHEN 0 THEN '1 day' WHEN 1 THEN '1:02:03' WHEN 2 THEN NULL
                     WHEN 3 THEN '1 month' WHEN 4 THEN '2 hours ago' ELSE 'invalid' END AS s,
            CASE WHEN i%8 IN (4,5) THEN NULL ELSE DATE '2020-01-31' END AS d
            FROM range(2051)t(i)""")
        # Each original input is evaluated alone to avoid the DuckDB 1.3
        # TRY replay issue with CASE/COALESCE and a nonzero selection.
        expected = {expr: [
            cpu.execute(f"SELECT {expr} FROM dates WHERE i={i}").fetchone()[0] for i in range(8)
        ] for expr in _WRAPPERS}
        assert expected["TRY((d+s::INTERVAL) IS NULL)"][4:6] == [True, None]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, device=device, mode="gpu", require_native=True,
                        read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        assert _native(gpu, grammar) == exact
        for expr, pattern in expected.items():
            rows = _native(gpu, f"SELECT i, {expr} FROM dates WHERE i%3<>1 ORDER BY i")
            assert rows == [(i, pattern[i%8]) for i in range(2051) if i%3 != 1], expr


_CHECKED = """
    CREATE TABLE intervals AS SELECT i, CASE i%10
        WHEN 0 THEN 'invalid'
        WHEN 1 THEN '2147483648 days'
        WHEN 2 THEN '2147483647 days 1 day'
        WHEN 3 THEN '9223372036854775807 hours'
        WHEN 4 THEN NULL
        WHEN 5 THEN '1 day 1:02:03'
        WHEN 6 THEN '999999999999999999999999 seconds'
        WHEN 7 THEN '9223372036854775807 microseconds 1 microsecond'
        WHEN 8 THEN ''
        ELSE '1.5 months' END AS s
    FROM range(2049) t(i)
"""
_NULLABLE = (
    "TRY(TRY_CAST(s AS INTERVAL))::VARCHAR",
    "TRY(TRY_CAST(s AS INTERVAL) IS NULL)",
    "TRY(TRY_CAST(s AS INTERVAL) IS NOT NULL)",
    "TRY(coalesce(TRY_CAST(s AS INTERVAL), INTERVAL '3 days'))::VARCHAR",
    "TRY(coalesce(s::INTERVAL, INTERVAL '3 days'))::VARCHAR",
    "TRY(coalesce(day(TRY_CAST(s AS INTERVAL)), -1))",
    "TRY(CASE WHEN i%2=0 THEN TRY_CAST(s AS INTERVAL) ELSE INTERVAL '3 hours' END)::VARCHAR",
)


@pytest.mark.parametrize("disabled", [0, 1])
def test_interval_try_cast_errors(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "checked.db")
    failures = [
        ("i < 10", duckdb.InvalidInputException),
        ("i BETWEEN 2 AND 9", duckdb.OutOfRangeException),
        ("i%10=3", duckdb.OutOfRangeException),
        ("i%10=6", duckdb.InvalidInputException),
        ("i%10=7", duckdb.OutOfRangeException),
    ]
    checked = "SELECT TRY_CAST(s AS INTERVAL) FROM intervals WHERE "
    filtered = "SELECT i, TRY_CAST(s AS INTERVAL)::VARCHAR FROM intervals WHERE i%10 IN (0,4,5,8,9) ORDER BY i"
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(_CHECKED)
        expected = {expr: [
            cpu.execute(f"SELECT {expr} FROM intervals WHERE i={i}").fetchone()[0] for i in range(10)
        ] for expr in _NULLABLE}
        assert expected[_NULLABLE[3]][:5] == ["3 days", None, None, None, "3 days"]
        assert expected[_NULLABLE[4]][:5] == [None, None, None, None, "3 days"]
        filtered_rows = cpu.execute(filtered).fetchall()
        for pred, error in failures:
            with pytest.raises(error):
                cpu.execute(checked + pred).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, device=device, mode="gpu", require_native=True,
                        read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for pred, error in failures:
            with pytest.raises(error):
                gpu.execute(checked + pred).fetchall()
        assert _native(gpu, filtered) == filtered_rows
        for expr, pattern in expected.items():
            rows = _native(gpu, f"SELECT i, {expr} FROM intervals ORDER BY i")
            assert rows == [(i, pattern[i%10]) for i in range(2049)], expr


@pytest.mark.parametrize("disabled", [0, 1])
def test_implicit_seconds_checked_before_trailing_syntax(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "seconds.db")
    sql = "SELECT TRY_CAST(s AS INTERVAL) FROM tails WHERE i=?"
    wrapped = "SELECT TRY(TRY_CAST(s AS INTERVAL) IS NULL) FROM tails"
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("""CREATE TABLE tails AS SELECT * FROM (VALUES
            (0, '9999999999999-02'), (1, '12345678901234 23'),
            (2, '9223372036854775807!'), (3, '1.5!'), (4, '1.5 '),
            (5, '1!'), (6, '12345678901234 unknown')) t(i,s)""")
        for i in range(3):
            with pytest.raises(duckdb.OutOfRangeException):
                cpu.execute(sql, [i]).fetchall()
        expected = [cpu.execute(wrapped + " WHERE i=?", [i]).fetchone() for i in range(7)]
        assert expected == [(None,), (None,), (None,), (True,), (False,), (True,), (True,)]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(db, device=device, mode="gpu", require_native=True,
                        read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for i in range(3):
            with pytest.raises(duckdb.OutOfRangeException):
                gpu.execute(sql, [i]).fetchall()
        assert _native(gpu, wrapped + " ORDER BY i") == expected
