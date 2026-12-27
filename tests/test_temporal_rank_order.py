# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Temporal aggregate ranking is type-specific and separate from SQL ORDER BY."""
import os
import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.parametrize("disabled", [0, 1])
def test_temporal_rank_and_order(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "rank.db")
    sqls = [
        "SELECT quantile_disc(z,[0.2,0.5,0.7,1]), quantile_disc(z,[-0.2,-0.5,-0.7,-1]) FROM moments",
        "SELECT arg_min(i,z,3), arg_max(i,d,3), arg_min(i,z ORDER BY i), arg_max(i,d ORDER BY i) FROM moments",
        "SELECT min(z,3), max(d,3), min(d,3), max(z,3) FROM moments",
        "SELECT arg_min(i,z), arg_max(i,d), min(z), max(d) FROM moments",
        "SELECT quantile_disc(z,0.2), quantile_disc(d,0.7), quantile_disc(d,[0.2,0.5,0.7,1]) FROM moments",
        "SELECT arg_min(i,0 ORDER BY z,i), arg_min(i,0 ORDER BY d DESC,i) FROM moments",
        "SELECT median(z), quantile_cont(z,0.5), quantile_cont(z,[0,0.5,1]) FROM moments",
        "SELECT quantile_cont(z,[-0.5,-1]) FILTER(WHERE i<4) FROM moments",
        "SELECT quantile_cont(z,0.33), quantile_cont(z,[0.33,0.7]) FROM moments WHERE i<=2",
        "SELECT day(mad(z)), hour(mad(z)), epoch_us(mad(z)) FROM moments",
        "SELECT i FROM moments ORDER BY z, d, i",
    ]
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("""CREATE TABLE moments AS SELECT * FROM (VALUES
            (1, TIMETZ '08:00:00-05', INTERVAL '29 days'),
            (2, TIMETZ '12:00:00+05', INTERVAL '1 month'),
            (3, TIMETZ '13:00:00+03', INTERVAL '2 hours'),
            (4, TIMETZ '21:00:00+06', INTERVAL '31 days'),
            (5, NULL, NULL)) t(i,z,d)""")
        expected = [cpu.execute(sql).fetchall() for sql in sqls]
        assert expected[1] == [([1, 2, 3], [2, 4, 1], 1, 2)]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(db, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, rows in zip(sqls, expected):
            # Python time equality otherwise compares equal instants at different offsets.
            assert repr(gpu.execute(sql).fetchall()) == repr(rows), sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
