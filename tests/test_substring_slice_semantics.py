# SPDX-License-Identifier: Apache-2.0
"""Constant slices, including backward lengths, preserve the bound DuckDB semantics."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.parametrize("disabled", [False, True])
def test_substring_slice_semantics(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native device required")
    db = str(tmp_path / "slices.db")
    sql = []
    with duckdb.connect(db, config={"threads": "2"}) as cpu:
        for name, sample in [("ascii_text", "abcde"), ("mixed_text", "a猫çde")]:
            cpu.execute(f"""
                CREATE TABLE {name} AS SELECT i,
                   CASE i%5 WHEN 0 THEN NULL WHEN 1 THEN '' WHEN 2 THEN 'abcde'
                   WHEN 3 THEN 'ab' ELSE ? END AS s,
                   (i%17-8)::BIGINT AS pos, (i%7-3)::BIGINT AS n
                FROM range(8193) t(i)
            """, [sample])
            sql.extend([
                f"SELECT i, substr(s,4,-2), substr(s,4,-1), substr(s,4), substr(s,0,-1), "
                f"substr(s,-2,-2), substr(s,9,-2), substr(s,-8,4), substr(s,pos,n), substr(s,-4294967296) "
                f"FROM {name} ORDER BY i",
                f"SELECT count(*) FROM {name} WHERE substr(s,4,-2)='bc'",
                f"SELECT substr(s,4,-2), count(*) FROM {name} GROUP BY 1 ORDER BY 1",
                f"SELECT sum(length(substr(s,-2,-2))), count(DISTINCT substr(s,4,-1)) FROM {name}",
            ])
        cpu.execute("CHECKPOINT")
        expected = [cpu.execute(q).fetchall() for q in sql]

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for q, rows in zip(sql, expected):
            actual = gpu.execute(q).fetchall()
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert not re.search(r"host_scalar_rows=[1-9]", str(status["support_message"])), status
            assert actual == rows, q
