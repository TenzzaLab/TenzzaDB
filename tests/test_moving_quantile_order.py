# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Frame overlap controls the DuckDB 1.3 moving quantile selector."""
import os
import random

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _setup(cpu):
    cpu.execute("PRAGMA force_compression='uncompressed'")
    cpu.execute("""CREATE TABLE moving AS SELECT i, i::DOUBLE AS x,
        CASE WHEN i=80 THEN 1.0 WHEN i%2=0 THEN '-0'::DOUBLE ELSE 0.0 END AS z
        FROM range(81) t(i)""")
    cpu.execute("CREATE TABLE samples(i INTEGER, g INTEGER, v DOUBLE)")
    rng = random.Random(246)
    cpu.executemany("INSERT INTO samples VALUES (?,?,?)", [
        (i, i % 4, rng.choice([0., -0., -0., None, 2., -1., 3.])) for i in range(103)
    ])
    cpu.execute("""CREATE TABLE trials AS SELECT g,i,i::DOUBLE AS x
        FROM range(32)a(g),range(8)b(i) WHERE i<2+(g%7)""")
    cpu.execute("""CREATE TABLE nans AS SELECT i,
        CASE WHEN i=3 THEN 'NaN'::DOUBLE ELSE i::DOUBLE END AS x FROM range(7)t(i)""")
    cpu.execute("""CREATE TABLE tail AS SELECT i,
        CASE WHEN i=11 THEN 'NaN'::DOUBLE ELSE i::DOUBLE END AS x FROM range(12)t(i)""")
    cpu.execute("""CREATE TABLE dates AS SELECT g,i,
        IF(g=0 AND i=1,DATE '500000-01-01',DATE '2000-01-01') d
        FROM range(2)a(g),range(9)b(i) WHERE g=1 OR i<2""")
    cpu.execute("CHECKPOINT")


def _queries():
    yield ("SELECT i," + ",".join(
        f"quantile_disc(x,-0.25) OVER (ORDER BY i ROWS BETWEEN {k} PRECEDING AND CURRENT ROW)"
        for k in [4, 5, 6]) + " FROM moving ORDER BY i")
    for frame in ["4 PRECEDING AND CURRENT ROW", "5 PRECEDING AND CURRENT ROW",
                  "6 PRECEDING AND CURRENT ROW", "8 PRECEDING AND 1 PRECEDING"]:
        for table, value, order in [("moving", "z", "ORDER BY i"),
                                    ("samples", "v", "PARTITION BY g ORDER BY i DESC")]:
            yield (f"SELECT i, median({value}) OVER w, quantile_disc({value},-0.25) OVER w, "
                   f"quantile_disc({value},[0.25,0.5,0.75]) OVER w, "
                   f"quantile_cont({value},[-0.5,-0.25,-0.1]) FILTER (WHERE i%3>0) OVER w "
                   f"FROM {table} WINDOW w AS ({order} ROWS BETWEEN {frame}) ORDER BY i")
    yield ("SELECT i,quantile_disc(i,[-0.25,-0.5]) OVER w, quantile_cont(x,-0.25) OVER w "
           "FROM moving WINDOW w AS (ORDER BY i ROWS BETWEEN 9 PRECEDING AND 1 PRECEDING) ORDER BY i")
    yield ("SELECT i, quantile_disc(x,-0.25) OVER w, quantile_cont(z::FLOAT,0.75) OVER w "
           "FROM moving WINDOW w AS (PARTITION BY i//19 ORDER BY i ROWS BETWEEN 6 PRECEDING "
           "AND CURRENT ROW) ORDER BY i")

    wide = "struct_pack(" + ",".join(f"k{j}:=g+{j}" for j in range(33)) + ")"
    for key in ["g", "g::INTEGER", "g::VARCHAR", "g%3,g", "struct_pack(g:=g)",
                "g::INTEGER,struct_pack(inner_key:=struct_pack(x:=g%3),k:=g)", wide]:
        yield (f"SELECT g,i,quantile_disc(x,-0.25) OVER (PARTITION BY {key} ORDER BY i "
               "ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) FROM trials ORDER BY g,i")
    # The small partition selects its earliest date. The larger one
    # uses ascending selection for the same negative probability.
    yield ("SELECT g,i,quantile_cont(d,-1) OVER w, quantile_cont(d,[-1.0]) OVER w, "
           "quantile_cont(i,-1) OVER w FROM dates WINDOW w AS "
           "(PARTITION BY g ORDER BY i ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) ORDER BY g,i")
    for width in [1, 2, 3]:
        for end in ["CURRENT ROW", "1 PRECEDING"]:
            for exclude in ["GROUP", "TIES"]:
                yield (f"SELECT i,quantile_disc(z,[0.25,0.5,0.75,1]) OVER (ORDER BY i//{width} "
                       f"ROWS BETWEEN 9 PRECEDING AND {end} EXCLUDE {exclude}) FROM moving ORDER BY i")
    # The last frame in each peer group is empty. TIES retains the last
    # nonempty frame when it releases earlier peers at the next boundary.
    yield ("SELECT i,quantile_disc(z,[0,0.25,0.5,0.75,1]) FILTER (WHERE i%11<>10) "
           "OVER (ORDER BY i//11 ROWS BETWEEN 6 PRECEDING AND CURRENT ROW EXCLUDE TIES) "
           "FROM moving ORDER BY i")
    yield ("SELECT i,quantile_disc(z,[0.25,0.5,0.75]) OVER (ORDER BY i ROWS BETWEEN 9 PRECEDING "
           "AND 1 PRECEDING), median(z) OVER (ORDER BY i ROWS BETWEEN 6 PRECEDING AND CURRENT ROW "
           "EXCLUDE CURRENT ROW) FROM moving ORDER BY i")
    yield ("SELECT i,median(x) FILTER (WHERE i<3) OVER (ORDER BY i ROWS BETWEEN 6 PRECEDING "
           "AND CURRENT ROW) FROM nans ORDER BY i")
    yield ("SELECT i,median(x) OVER (ORDER BY i ROWS BETWEEN 9 PRECEDING AND 1 PRECEDING) "
           "FROM tail ORDER BY i")


_ACTIVE_NAN = ("SELECT median(x) OVER (ORDER BY i ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) "
               "FROM nans")


@pytest.mark.parametrize("disabled", [0, 1])
def test_moving_quantile_order(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "moving.db")
    queries = list(_queries())
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        _setup(cpu)
        expected = [cpu.execute(q).fetchall() for q in queries]
        assert expected[0][15] == (15, 14.0, 11.0, 10.0)
        assert repr(expected[-3][10][1]) == "[-0.0, -0.0, -0.0]"
        invalid_date = ("SELECT quantile_cont(d,1) OVER (PARTITION BY g ORDER BY i "
                        "ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) FROM dates")
        with pytest.raises(duckdb.InvalidInputException):
            cpu.execute(invalid_date).fetchall()
        with pytest.raises(duckdb.Error):
            cpu.execute(_ACTIVE_NAN).fetchall()
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(db, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for q, ref in zip(queries, expected):
            # Python numeric equality compares +0 and -0 equal even inside lists.
            assert repr(gpu.execute(q).fetchall()) == repr(ref), q
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
        with pytest.raises(duckdb.InvalidInputException):
            gpu.execute(invalid_date).fetchall()
        with pytest.raises(duckdb.Error, match="NaN"):
            gpu.execute(_ACTIVE_NAN).fetchall()
