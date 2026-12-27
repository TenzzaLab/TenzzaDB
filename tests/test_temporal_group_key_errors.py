# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""An aggregate must evaluate fallible grouping keys even on discarded groups."""
import os

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.parametrize("disabled", [0, 1])
def test_temporal_group_key_errors(tmp_path, monkeypatch, disabled):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    path = str(tmp_path / "ranges.db")
    pairs = [
        ("d", "d::TIMESTAMP", duckdb.ConversionException),
        ("t", "try_cast(t AS TIME)", duckdb.InvalidInputException),
        ("u", "try_cast(u AS TIMESTAMP_NS)", duckdb.ConversionException),
    ]
    tails = ["ORDER BY n DESC LIMIT 1", "HAVING count(*)>1"]
    queries = [(f"SELECT {key}, {derived}, count(*) n FROM periods GROUP BY 1,2 {tail}", error)
               for key, derived, error in pairs for tail in tails]
    control = "SELECT d,try_cast(d AS TIMESTAMP),count(*) n FROM periods GROUP BY 1,2 ORDER BY n DESC LIMIT 1"
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        cpu.execute("""CREATE TABLE periods AS
            SELECT if(i=0, DATE '500000-01-01', DATE '2000-01-01') d,
                   if(i=0, TIMESTAMP 'infinity', TIMESTAMP '2000-01-01') t,
                   if(i=0, TIMESTAMP '2500-01-01', TIMESTAMP '2000-01-01') u
            FROM range(5000) r(i)""")
        for sql, error in queries:
            with pytest.raises(error):
                cpu.execute(sql).fetchall()
        expected = cpu.execute(control).fetchall()
        assert expected[0][2] == 4999
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(path, mode="gpu", device=device, require_native=True,
                        cpu_threads=2, read_only=True) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, error in queries:
            with pytest.raises(error):
                gpu.execute(sql).fetchall()
        assert gpu.execute(control).fetchall() == expected
        assert tenzza.status(gpu)["selected_engine"] == "tenzza"
