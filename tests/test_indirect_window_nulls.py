# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Dynamic window offsets and payload NULLs refer to independent columns."""

import os

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
CREATE TABLE sample AS
SELECT i AS id, i % 6 AS grp,
       CASE WHEN i % 6 <> 5 AND i % 7 <> 0 THEN i * 3 END AS v,
       CASE WHEN i % 11 <> 0 THEN CASE i % 5 WHEN 0 THEN '' WHEN 1 THEN '猫' ELSE i::VARCHAR END END AS s,
       CASE WHEN i % 13 <> 0 THEN (i % 9) - 4 END AS k
FROM range(4099) r(i);
CREATE TABLE edges AS SELECT * FROM (VALUES
    (0,10,1),(1,NULL,0),(2,30,1),(3,40,NULL),(4,NULL,-1),(5,60,1)
) t(id, v, k)
"""

_QUERIES = (
    """SELECT id, lag(v,k,99 IGNORE NULLS) OVER w, lead(v,k,99 IGNORE NULLS) OVER w,
              lag(v,k,99) OVER w, lead(v,k,99) OVER w, nth_value(v,2 IGNORE NULLS) OVER w
       FROM edges WINDOW w AS (ORDER BY id) ORDER BY id""",
    """SELECT id, lag(v,k,-1) OVER w, lead(v,k,-2) OVER w
       FROM sample WINDOW w AS (PARTITION BY grp ORDER BY id DESC) ORDER BY id""",
    """SELECT id, lag(v,k,-1 IGNORE NULLS) OVER w, lead(v,k,-2 IGNORE NULLS) OVER w
       FROM sample WINDOW w AS (PARTITION BY grp ORDER BY id DESC) ORDER BY id""",
    """SELECT id, lag(s,k,'missing' IGNORE NULLS) OVER w,
              lead(s,k,'missing' IGNORE NULLS) OVER w
       FROM sample WHERE id % 5 <> 2
       WINDOW w AS (PARTITION BY grp ORDER BY id) ORDER BY id""",
    """SELECT id, nth_value(v,k IGNORE NULLS) OVER w, nth_value(v,k) OVER w
       FROM sample WINDOW w AS (PARTITION BY grp ORDER BY id ROWS BETWEEN
           4 PRECEDING AND 3 FOLLOWING EXCLUDE CURRENT ROW) ORDER BY id""",
)


@pytest.mark.parametrize("disabled", [False, True])
def test_indirect_window_nulls(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Requires a native device")
    db = str(tmp_path / "windows.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as oracle:
        oracle.execute(_SETUP)
        expected = [oracle.execute(sql).fetchall() for sql in _QUERIES]
    assert expected[0] == [
        (0, 99, 30, 99, None, None),
        (1, None, None, None, None, None),
        (2, 10, 40, None, 40, 30),
        (3, None, None, None, None, 30),
        (4, 60, 40, 60, 40, 30),
        (5, 40, 99, None, 99, 30),
    ]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, mode="gpu", read_only=True, require_native=True, device=device, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(_QUERIES, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert "host_scalar_rows=" not in (status["support_message"] or ""), status
