# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""NTILE bucket errors must retain DuckDB's exception category in every window path."""
import os

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.parametrize("disabled", [False, True])
def test_ntile_bucket_status(tmp_path, monkeypatch, disabled):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "ntile.db")
    bad = [
        "SELECT ntile(0) OVER (ORDER BY i) FROM samples",
        "SELECT ntile(-1) OVER (ORDER BY i) FROM samples",
        "SELECT ntile(buckets) OVER (PARTITION BY grp ORDER BY i) FROM samples",
        "SELECT row_number() OVER w, ntile(buckets) OVER w FROM samples WINDOW w AS (ORDER BY i)",
        "SELECT ntile(buckets) OVER (ORDER BY i ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) FROM samples",
    ]
    filtered = (
        "SELECT i, ntile(buckets) OVER (PARTITION BY grp ORDER BY i) "
        "FROM samples WHERE buckets > 0 OR buckets IS NULL ORDER BY i"
    )
    message = "Argument for ntile must be greater than zero"
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("""
            CREATE TABLE samples AS
            SELECT i, i%3 AS grp,
                   CASE WHEN i%7 = 6 THEN NULL WHEN i%5 = 2 THEN 0 ELSE 2 END AS buckets
            FROM range(4099) t(i)
        """)
        for query in bad:
            with pytest.raises(duckdb.InvalidInputException, match=message):
                cpu.execute(query).fetchall()
        expected = cpu.execute(filtered).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, device=device, mode="gpu", read_only=True,
                        require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for query in bad:
            with pytest.raises(duckdb.InvalidInputException, match=message):
                gpu.execute(query).fetchall()
        # The connection still executes, and rejected rows do not raise.
        assert gpu.execute(filtered).fetchall() == expected
        status = tenzza.status(gpu)
        assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
