# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Project a common unsigned value alongside both halves and a separate consumer."""
import os
import pytest
import duckdb
import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.parametrize("disabled", [False, True])
def test_projected_value_and_bit_consumers(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "values.db")
    queries = [
        "SELECT id, md5_number(s), md5_number_lower(s), md5_number_upper(s) FROM data ORDER BY id",
        "SELECT id, n, n IS NULL, lo, hi FROM (SELECT id, md5_number(s) n, "
        "md5_number_lower(s) lo, md5_number_upper(s) hi FROM data) t WHERE id%3=0 ORDER BY id LIMIT 100",
    ]
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("""CREATE TABLE data AS
            SELECT i id, CASE i%7 WHEN 0 THEN NULL WHEN 1 THEN '' ELSE '字' || i::VARCHAR END s
            FROM range(8193) r(i)""")
        expected = [cpu.execute(q).fetchall() for q in queries]
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, mode="gpu", device=device, cpu_threads=2, read_only=True, require_native=True) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for q, rows in zip(queries, expected):
            assert gpu.execute(q).fetchall() == rows
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert "host_scalar_rows=" not in status["support_message"]
