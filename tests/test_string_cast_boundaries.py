# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Date prefixes and exponent casts retain DuckDB 1.3 semantics under compression."""
import os
import re
from decimal import Decimal

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


def _prepare(cpu):
    cpu.execute("PRAGMA force_compression='fsst'")
    cpu.execute("""CREATE TABLE dates AS
        SELECT i, CASE i % 12
          WHEN 0 THEN '2020/1/2suffix' || repeat('abcdef', 60) || i::VARCHAR
          WHEN 1 THEN '0001-02-03 (BC)' || repeat('猫', 140)
          WHEN 2 THEN '0001-02-03 (BC)1' || repeat('abc', 150)
          WHEN 3 THEN repeat('0', 280) || '2024-2-29'
          WHEN 4 THEN repeat(' ', 280) || '2024 2 29'
          WHEN 5 THEN '2023-2-29miss' || repeat('x', 300)
          WHEN 6 THEN '2024-01-029' || repeat('x', 300)
          WHEN 7 THEN 'epoch' || repeat(' ', 280)
          WHEN 8 THEN 'epoch' || repeat(' ', 280) || 'x'
          WHEN 9 THEN '-0001-03-02T01:02:03' || repeat('x', 300)
          WHEN 10 THEN '2024-12-31' || chr(0) || repeat('x', 300)
          ELSE NULL END AS s FROM range(8192) t(i)""")
    cpu.execute("CHECKPOINT")
    cpu.execute("PRAGMA force_compression='dictionary'")
    cpu.execute("""CREATE TABLE numbers AS
        SELECT i * 34 + id AS i, s FROM range(512) t(i) CROSS JOIN
        (VALUES (0,'1.234e2'),(1,'1.234e7'),(2,'1.0123456e10'),(3,'-123.0123456e10'),
                (4,'1.234567890123456789e18'),(5,'1.234e8'),(6,'1.234e20'),
                (7,'-1.234567890123456789e18'),(8,'9999999999.1234'),(9,'1.25e-2'),
                (10,'123456789.0e3'),(11,'1.234e-1'),(12,'0e300'),(13,NULL),
                (14,'1e2.'),(15,'5e-5. '),(16,'1e2.3'),(17,'1e.'),(18,'1e+2.'),
                (19,'1.12345678901234567890e0'),(20,'1.9000000000000000000e0'),
                (21,'-1.9000000000000000000e0'),(22,'1.9000000000000000000'),
                (23,'0xFF_FF'),(24,'3.276e2'),(25,'3.277e2'),(26,'-3.276e2'),(27,'-3.277e2'),
                (28,'2.1474836e7'),(29,'2.1474837e7'),(30,'-2.1474836e7'),(31,'-2.1474837e7'),
                (32,'1.23456e2'),(33,'1.23456789123e7')) q(id,s)""")
    cpu.execute("CHECKPOINT")


@pytest.mark.parametrize("disabled", [False, True], ids=["DS0", "DS1"])
def test_string_cast_boundaries(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    path = str(tmp_path / "cast_boundaries.db")
    queries = [
        "SELECT i, try_cast(s AS DATE) FROM dates ORDER BY i",
        """SELECT i, try_cast(s AS DECIMAL(4,2)), try_cast(s AS DECIMAL(9,2)),
                   try_cast(s AS DECIMAL(12,4)), try_cast(s AS DECIMAL(18,6))
           FROM numbers ORDER BY i""",
        """SELECT i, try_cast(s AS INTEGER), try_cast(s AS BIGINT), try_cast(s AS UBIGINT)
           FROM numbers WHERE i % 34 BETWEEN 14 AND 23 ORDER BY i""",
    ]
    # The Metal string-cast ABI accepts decimal widths through 18.
    if not device.startswith("metal"):
        queries.append("SELECT i, try_cast(s AS DECIMAL(29,12)) FROM numbers ORDER BY i")
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        _prepare(cpu)
    with duckdb.connect(path, read_only=True, config={"threads": 2}) as cpu:
        for table, encoding in (("dates", "FSST"), ("numbers", "Dictionary")):
            assert cpu.execute(f"""SELECT count(*) FROM pragma_storage_info('{table}')
                       WHERE column_name='s' AND compression='{encoding}'""").fetchone()[0]
        expected = [cpu.execute(sql).fetchall() for sql in queries]
    assert str(expected[0][0][1]) == "2020-01-02"
    assert expected[0][2][1] is None and expected[0][8][1] is None
    assert expected[1][0][1] == Decimal("123.40")
    assert expected[1][1][2] == Decimal("12340000.00")
    assert expected[1][2][1:4] == (None, None, Decimal("10123456000.0000"))
    assert expected[1][3][4] == Decimal("-1230123456000.000000")
    assert expected[1][5][2] is None
    assert expected[1][14][3] == Decimal("100.0000")
    assert expected[1][15][3] == Decimal("0.0001")
    assert expected[1][16][3] is None and expected[1][17][3] is None
    # A widened result buffer must preserve both the narrower bounds
    # and the number of fractional digits retained before exponent shifts.
    assert [r[1] for r in expected[1][24:28]] == [Decimal("327.60"), None, Decimal("-327.60"), None]
    assert [r[2] for r in expected[1][28:32]] == [Decimal("21474836"), None, Decimal("-21474836"), None]
    assert expected[1][32][1:3] == (Decimal("123.40"), Decimal("123.46"))
    assert expected[1][33][2] == Decimal("12345678.90")
    assert [row[1] for row in expected[2][:5]] == [100, 1, None, None, 100]
    # DuckDB 1.3 uses a machine-width divisor for explicit exponents.
    # Omitting the exponent follows a different integer rounding path.
    assert expected[2][5][1:] == (1, 1, 2)
    assert expected[2][6][1:] == (0, 0, 2)
    assert expected[2][7][1:] == (0, 0, None)
    assert expected[2][8][1:] == (2, 2, 2)
    assert expected[2][9][1:] == (65535, 65535, 65535)
    if len(expected) == 4:
        assert expected[3][4][1] == Decimal("1234567890123456789.000000000000")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(path, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(queries, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and status["support_code"] == "SUPPORTED", status
            assert status["cpu_fallback_executions"] == 0, status
            assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""), status
