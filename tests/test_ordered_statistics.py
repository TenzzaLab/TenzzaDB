# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""The order of updates affects Welford moments and paired regressions."""
import os

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _setup(cpu):
    cpu.execute("""CREATE TABLE big AS SELECT i,j,x::DOUBLE x FROM (VALUES
        (0,0,10000000000000000.), (1,2,10000000000000002.), (2,1,10000000000000004.)
    ) t(i,j,x)""")
    cpu.execute("""CREATE TABLE pairs AS SELECT g,i,j,y::DOUBLE y,x::DOUBLE x FROM (VALUES
        (0,0,0,0,10000000000000000.), (0,1,2,1,10000000000000002.),
        (0,2,1,2,10000000000000004.), (0,3,NULL,NULL,0), (0,4,NULL,0,NULL),
        (1,0,0,2,3), (1,1,1,4,3), (2,0,0,2,3), (2,1,1,2,4),
        (3,0,0,2,3), (4,0,0,NULL,1), (4,1,1,2,NULL),
        (5,0,0,1e30,1e30), (5,1,2,-1e30,-1e30), (5,2,1,1,1),
        (6,0,0,3,4), (6,1,2,3,4), (6,2,1,2,1)
    ) t(g,i,j,y,x)""")
    cpu.execute("""CREATE TABLE series AS SELECT i, i%7 AS g,
        (i%19 + 1e16)::DOUBLE x, (i%13)::DOUBLE y FROM range(4200) t(i)""")
    cpu.execute("""CREATE TABLE nonfinite AS SELECT * FROM (VALUES
        (0,1.0::DOUBLE,2.0::DOUBLE), (1,2.0,'Infinity'::DOUBLE)) t(i,y,x)""")
    cpu.execute("""CREATE TABLE bad_order AS SELECT * FROM (VALUES
        (1,2,'bad',false), (2,3,'7',true)) t(y,x,s,keep)""")
    cpu.execute("PRAGMA force_compression='uncompressed'")
    cpu.execute("""CREATE TABLE signs AS SELECT * FROM (VALUES
        (6.,'-0'::DOUBLE), (6.,'0'::DOUBLE), (7.,6.0), (7.,6.0)) t(y,x)""")
    cpu.execute("CHECKPOINT")


def _queries():
    return [
        "SELECT var_samp(x ORDER BY i), var_samp(x ORDER BY j), var_pop(x ORDER BY i), "
        "var_pop(x ORDER BY j) FROM big",
        "SELECT covar_pop(i,x ORDER BY i), covar_pop(i,x ORDER BY j), regr_sxx(i,x ORDER BY i), "
        "regr_sxx(i,x ORDER BY j) FROM big",
        "SELECT g, variance(x ORDER BY j NULLS FIRST,i), stddev(x ORDER BY i DESC), "
        "stddev_pop(x ORDER BY j DESC NULLS LAST,i), var_pop(y ORDER BY i) FILTER (WHERE i<1) "
        "FROM pairs GROUP BY g ORDER BY g",
        "SELECT g, covar_samp(y,x ORDER BY i), corr(y,x ORDER BY j,i), "
        "regr_sxy(y,x ORDER BY j,i), regr_syy(y,x ORDER BY i), regr_sxx(y,x ORDER BY j,i), "
        "regr_avgx(y,x ORDER BY i), regr_avgy(y,x ORDER BY j,i) FROM pairs GROUP BY g ORDER BY g",
        "SELECT g, regr_slope(y,x ORDER BY i), regr_intercept(y,x ORDER BY i), "
        "regr_r2(y,x ORDER BY i), regr_r2(y,x ORDER BY j,i), regr_count(y,x) "
        "FROM pairs GROUP BY g ORDER BY g",
        "SELECT g, var_pop(DISTINCT x ORDER BY x DESC), covar_pop(DISTINCT y,x ORDER BY y,x), "
        "regr_sxy(DISTINCT y,x ORDER BY x,y) FROM pairs GROUP BY g ORDER BY g",
        "SELECT g, var_samp(x ORDER BY i DESC), covar_pop(y,x ORDER BY i), "
        "regr_intercept(y,x ORDER BY i) FILTER (WHERE i%5<>0), corr(y,x ORDER BY i DESC) "
        "FROM series GROUP BY g ORDER BY g",
        "SELECT covar_pop(y,x ORDER BY i), regr_syy(y,x ORDER BY i), "
        "stddev_pop(x ORDER BY i) FILTER (WHERE i=1) FROM nonfinite",
        "SELECT regr_count(DISTINCT y,x ORDER BY signbit(x)), regr_count(DISTINCT y,x) FROM signs",
    ]


def _errors():
    return [
        (duckdb.OutOfRangeException, "SELECT var_pop(x ORDER BY i) FROM nonfinite"),
        (duckdb.OutOfRangeException, "SELECT corr(y,x ORDER BY i) FROM nonfinite"),
        (duckdb.OutOfRangeException, "SELECT regr_sxx(y,x ORDER BY i) FROM nonfinite"),
        (duckdb.ConversionException, "SELECT regr_count(y,x ORDER BY CAST(s AS INTEGER)) FROM bad_order"),
        (duckdb.ConversionException,
         "SELECT regr_count(y,x ORDER BY CAST(s AS INTEGER)) FILTER (WHERE keep) FROM bad_order"),
    ]


@pytest.mark.parametrize("disabled", [0, 1])
def test_ordered_statistics(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "ordered_stats.db")
    queries = _queries()
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        _setup(cpu)
        expected = [cpu.execute(sql).fetchall() for sql in queries]
        assert expected[0] == [(6.0, 4.0, 4.0, 8 / 3)]
        assert expected[1] == [(5 / 3, 4 / 3, 12.0, 8.0)]
        assert expected[-1] == [(3, 2)]
        for error, sql in _errors():
            with pytest.raises(error):
                cpu.execute(sql).fetchall()
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(db, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, rows in zip(queries, expected):
            # Preserve NULL versus NaN and the sign of any zero result.
            assert repr(gpu.execute(sql).fetchall()) == repr(rows), sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
        for error, sql in _errors():
            with pytest.raises(error):
                gpu.execute(sql).fetchall()
