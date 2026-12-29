# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Do not stop a DISTINCT scan before a checked interval conversion."""
import os
import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.parametrize("disabled", [0, 1])
def test_interval_cast_pruning(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    path = str(tmp_path / "pruning.db")
    value = "try_cast(s AS INTERVAL)"
    checked = f"SELECT DISTINCT {value} FROM texts LIMIT 1"
    early = f"SELECT {value} FROM texts LIMIT 1"
    filtered = f"SELECT DISTINCT {value} FROM texts WHERE i<450000 LIMIT 1"
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        cpu.execute("""CREATE TABLE texts AS SELECT i,
                    if(i>475000,'2147483648 days','1 day') s FROM range(500000) t(i)""")
        with pytest.raises(duckdb.InvalidInputException):
            cpu.execute(checked).fetchall()
        examples = [(q, cpu.execute(q).fetchall()) for q in (early, filtered)]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(path, mode="gpu", read_only=True, device=device, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        with pytest.raises(duckdb.InvalidInputException):
            gpu.execute(checked).fetchall()
        for q, rows in examples:
            assert gpu.execute(q).fetchall() == rows, q
            assert tenzza.status(gpu)["selected_engine"] == "tenzza"
