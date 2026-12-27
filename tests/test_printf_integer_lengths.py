# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DuckDB's printf narrows integral arguments before rendering the conversion."""

import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
CREATE TABLE numbers AS
SELECT row_number() OVER () AS id, n::BIGINT AS n,
       CASE WHEN n IS NOT NULL THEN ((n::HUGEINT + 9223372036854775808)::UBIGINT) END AS u,
       CASE WHEN n % 2 = 0 THEN n END AS optional
FROM (VALUES (NULL), (-9223372036854775808), (-65537), (-32769), (-32768),
             (-257), (-129), (-128), (-1), (0), (1), (127), (128), (255), (256),
             (32767), (32768), (65535), (65536), (9223372036854775807)) v(n)
CROSS JOIN range(207)
"""

_QUERIES = (
    """SELECT id, printf('%hd/%hi/%hu/%ho/%hx/%hX',n,n,n,n,n,n),
                  printf('%hhd/%hhi/%hhu/%hho/%hhx/%hhX',n,n,n,n,n,n)
       FROM numbers ORDER BY id""",
    """SELECT id, printf('%hhd/%hhu/%hd/%hu/%d/%u',u,u,u,u,u,u),
                  printf('%% %+#08hhx %#hhB %#.4ho %-.5hd',u,u,u,u)
       FROM numbers WHERE id % 3 <> 1 ORDER BY id""",
    """SELECT id, printf('%#hhx|%#.4hX|%#hho|%.hu|%0-7hhd',n,n,n,n,n),
                  printf('%jd|%ld|%lld|%zu|%tx',n,n,n,n,n)
       FROM numbers ORDER BY id""",
    """SELECT id, printf('%0.3hd',n), printf('%02.3hhd',n), printf('%.3hd',n),
                  printf('%+03.5hd|%-03.5hd|%3.5hd|%09.5hd',n,n,n,n),
                  printf('%#02.6hhx|%#0.2hho|%#0.0hho|%0.5hu',n,n,n,n)
       FROM numbers ORDER BY id""",
    """SELECT id, printf('literal %% %hhu',n,optional), format('{{{0:04d}}} {0:x}',n)
       FROM numbers ORDER BY id""",
)


@pytest.mark.parametrize("disabled", [False, True])
def test_printf_integer_lengths(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    path = str(tmp_path / "format.duckdb")
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        cpu.execute(_SETUP)
        expected = [cpu.execute(q).fetchall() for q in _QUERIES]

    with tenzza.connect(path, mode="gpu", read_only=True, device=device, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for query, rows in zip(_QUERIES, expected):
            assert gpu.execute(query).fetchall() == rows, query
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza"
            assert not status["cpu_fallback_executions"]
            assert not re.search(r"host_scalar_rows=[1-9]", str(status["support_message"])), status
