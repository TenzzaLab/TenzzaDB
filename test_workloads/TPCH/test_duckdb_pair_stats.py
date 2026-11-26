import ctypes
import os

import duckdb
import duckdb.duckdb
import pytest
import tqex


@pytest.mark.parametrize("key_type", ["SMALLINT", "BIGINT"])
def test_pair_stats_whole_query_nullable_keys_and_payloads(tmp_path, capfd, monkeypatch, key_type):
    if os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE") != "cuda:0":
        pytest.skip("ROCm required")
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    database = tmp_path / "pair.duckdb"
    with duckdb.connect(str(database), config={"threads": 8}) as setup:
        setup.execute(
            f"""CREATE TABLE input AS SELECT
            CASE WHEN i % 40 < 10 THEN NULL ELSE (i % 3)::{key_type} END AS a,
            CASE WHEN i % 40 < 7 THEN NULL ELSE (i % 4)::INTEGER END AS b,
            CASE WHEN i % 40 < 12 THEN NULL ELSE (i % 29 - 15)::SMALLINT END AS s,
            CASE WHEN i % 40 < 15 THEN NULL ELSE (i % 11 - 5)::SMALLINT END AS v,
            CASE WHEN i % 109 = 0 THEN NULL
                 WHEN i % 53 = 0 THEN 'x' ELSE '' END AS label
            FROM range(10000000) r(i)"""
        )
        query = """SELECT a,b,count(*) c,sum(s),avg(v)
                   FROM input WHERE label <> '' GROUP BY a,b ORDER BY c DESC LIMIT 32"""
        expected = setup.execute(query).fetchall()
    monkeypatch.setenv("TQEX_PAIR_STATS_TRACE", "1")
    with tqex.connect(database, read_only=True, mode="tqex-gpu", device="cuda:0",
                      require_native=True) as target:
        target.execute("SET threads=4")
        rows = target.execute(query).fetchall()
        assert sorted(rows, key=repr) == sorted(expected, key=repr)
        assert [r[2] for r in rows] == sorted((r[2] for r in rows), reverse=True)
        status = target.status()
        assert status["selected_engine"] == "tqex"
        assert status["native_physical_children"] == status["cpu_fallback_executions"] == 0
        assert "pair stats rows out=" in capfd.readouterr().err
