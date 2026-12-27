# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Struct constructors preserve parent validity, child values and tuple identity."""

import os
import re
import struct

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
CREATE TABLE samples AS
SELECT i AS id, (i % 7)::INTEGER AS grp,
       CASE WHEN i % 3 <> 0 THEN (i % 5)::INTEGER END AS k,
       CASE WHEN i % 4 <> 0 THEN (i % 11)::INTEGER END AS v,
       CASE i % 4 WHEN 0 THEN NULL WHEN 1 THEN '' WHEN 2 THEN 'A' ELSE 'é' END AS label,
       CASE WHEN i % 2 = 0 THEN -0.0::DOUBLE ELSE 0.0::DOUBLE END AS x,
       TIMESTAMP '2024-03-01 01:02:03' + i * INTERVAL '1 second' AS ts
FROM range(4099) t(i)
"""

_QUERIES = (
    """SELECT id, row(k, v), struct_pack(
           number := k, text := label, stored := x,
           value := CASE WHEN id % 2 = 0 THEN -0.0::DOUBLE ELSE 0.0::DOUBLE END)
       FROM samples ORDER BY id""",
    """SELECT id, struct_pack(pair := row(k, label), elapsed := ts - TIMESTAMP '2024-03-01')
       FROM samples WHERE id % 3 <> 1 ORDER BY id""",
    """SELECT grp, count(DISTINCT (k, v)) FROM samples GROUP BY grp ORDER BY grp""",
    """SELECT id, count(DISTINCT (k, v)) OVER (PARTITION BY grp) FROM samples ORDER BY id""",
)


def _exact(value):
    if isinstance(value, float):
        return struct.pack(">d", value)
    if isinstance(value, (tuple, list)):
        return tuple(_exact(item) for item in value)
    if isinstance(value, dict):
        return {key: _exact(item) for key, item in value.items()}
    return value


@pytest.mark.parametrize("disable", [False, True])
def test_native_struct_construction(tmp_path, monkeypatch, disable):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "fields.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_SETUP)
    # DuckDB 1.3 can encode a column of signed zeros as one constant on
    # checkpoint. Both paths must read the same snapshot. Compute a second
    # field at query time so both IEEE zero signs reach the constructor.
    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        expected = [cpu.execute(sql).fetchall() for sql in _QUERIES]
    # NULL fields do not turn the enclosing tuple into a null value.
    assert expected[0][0][1] == (None, None)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disable)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, mode="gpu", read_only=True, device=device, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disable).lower()}")
        for sql, rows in zip(_QUERIES, expected):
            got = gpu.execute(sql).fetchall()
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza", (sql, status)
            assert not status["cpu_fallback_executions"], (sql, status)
            assert not re.search(r"host_scalar_rows=[1-9]", status["support_message"] or ""), status
            assert _exact(got) == _exact(rows), sql
            if sql == _QUERIES[0]:
                assert [_exact(row[2]["value"]) for row in got[:2]] == [_exact(-0.0), _exact(0.0)]
