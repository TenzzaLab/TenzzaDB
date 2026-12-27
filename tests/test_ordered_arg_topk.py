# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DuckDB consumes explicit ORDER BY before inserting rows into its arg top-k heap."""
import os

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _cases():
    wide = ", ".join([f"i % {d} DESC" for d in range(2, 19)] + ["i"])
    return [
        "SELECT min(x,3 ORDER BY i), max(x,3 ORDER BY i), min(x::FLOAT,5 ORDER BY i DESC) FROM signs",
        "SELECT i%2, min(x,3 ORDER BY i), max(x,4 ORDER BY i DESC) FROM signs GROUP BY i%2 ORDER BY i%2",
        "SELECT arg_min(i,0,3 ORDER BY i), arg_max(i,0,5 ORDER BY i DESC) FROM items",
        "SELECT arg_min(i,score,6 ORDER BY i), arg_max(i,score,6 ORDER BY i) FROM items",
        "SELECT g, arg_min(v,s,3 ORDER BY t NULLS FIRST,i), "
        "arg_max(v,s,2 ORDER BY t DESC NULLS LAST,i DESC) FROM samples GROUP BY g ORDER BY g",
        "SELECT g, arg_min(i,s,11 ORDER BY i DESC) FILTER (WHERE i<>5), "
        "arg_max(i,s,1 ORDER BY t NULLS LAST,i) FROM samples GROUP BY g ORDER BY g",
        "SELECT arg_min(i,0,3 ORDER BY z,i), arg_min(i,0,3 ORDER BY d DESC,i) FROM moments",
        "SELECT g, arg_min(i,score,4 ORDER BY i DESC), arg_max(i,i,4 ORDER BY score,i) "
        "FROM items GROUP BY g ORDER BY g",
        f"SELECT arg_max(i,score,9 ORDER BY {wide}) FROM items",
        "SELECT min(i,0) FILTER (WHERE i<0), arg_max(i,s,0 ORDER BY i) FILTER (WHERE i<0), "
        "max(s,NULL::BIGINT) FILTER (WHERE g=1), arg_min(v,s,1000000) FILTER (WHERE i=7) FROM samples",
        "SELECT g, arg_max(i,s,NULL::BIGINT ORDER BY i) FILTER (WHERE s IS NULL), "
        "min(s,-1) FILTER (WHERE i<0) FROM samples GROUP BY g ORDER BY g",
    ]


def _invalid_lengths():
    return [
        ("SELECT min(i,0) FROM samples", "MIN/MAX: n value must be > 0"),
        ("SELECT arg_max(i,s,1000000 ORDER BY i) FROM samples", "arg_min/arg_max: n value must be < 1000000"),
        ("SELECT arg_min(v,s,NULL::BIGINT) FROM samples", "arg_min/arg_max: n value cannot be NULL"),
    ]


def _setup(cpu):
    cpu.execute("PRAGMA force_compression=uncompressed")
    cpu.execute("CREATE TABLE signs(i INTEGER, x DOUBLE)")
    cpu.executemany("INSERT INTO signs VALUES (?, ?)", [(i, 0.0 if i % 3 else -0.0) for i in range(10)] + [(10, 1.0)])
    cpu.execute("CHECKPOINT")
    cpu.execute("RESET force_compression")
    assert cpu.execute("SELECT count(*) FILTER(WHERE signbit(x)) FROM signs").fetchone() == (4,)
    cpu.execute("""CREATE TABLE items AS
        SELECT i, i % 401 AS g, (i*5)%9 AS score FROM range(10000) r(i)""")
    cpu.execute("""CREATE TABLE samples AS SELECT * FROM (VALUES
        (0,1,'a',-0.0::DOUBLE,7), (0,2,'b',0.0,7), (0,3,'c','NaN'::DOUBLE,NULL),
        (0,4,'d',0.0,NULL), (0,5,'e','NaN'::DOUBLE,4), (0,6,'f',NULL,0),
        (0,7,NULL,-1.0,1), (1,8,'g',NULL,1), (2,9,'h',0.0,8),
        (2,10,'i',5.0,2), (3,11,'j',5.0,0), (3,12,'k',5.0,1),
        (3,13,'l',4.0,2), (3,14,'m',3.0,3)) t(g,i,v,s,t)""")
    cpu.execute("""CREATE TABLE moments AS SELECT * FROM (VALUES
        (1, TIMETZ '08:00:00-05', INTERVAL '29 days'),
        (2, TIMETZ '12:00:00+05', INTERVAL '1 month'),
        (3, TIMETZ '13:00:00+03', INTERVAL '2 hours'),
        (4, TIMETZ '21:00:00+06', INTERVAL '31 days'),
        (5, NULL, NULL)) t(i,z,d)""")


@pytest.mark.parametrize("disabled", [0, 1])
def test_ordered_arg_topk(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "ordered_topk.db")
    queries = _cases()
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        _setup(cpu)
        expected = [cpu.execute(sql).fetchall() for sql in queries]
        for sql, message in _invalid_lengths():
            with pytest.raises(duckdb.InvalidInputException, match=message):
                cpu.execute(sql).fetchall()
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(db, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, rows in zip(queries, expected):
            assert repr(gpu.execute(sql).fetchall()) == repr(rows), sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
        for sql, message in _invalid_lengths():
            with pytest.raises(duckdb.InvalidInputException, match=message):
                gpu.execute(sql).fetchall()
