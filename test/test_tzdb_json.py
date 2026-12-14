# SPDX-License-Identifier: Apache-2.0
"""Correctness, lossless reconstruction, and GPU execution tests for .tzdb JSON storage."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import duckdb
import pytest

import tqex


def _write_gz_lines(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line + "\n")


def _compare_json_docs(got: str | None, expected: str | None) -> None:
    if expected is None:
        assert got is None
        return
    assert got is not None
    assert json.loads(got) == json.loads(expected)


def test_tzdb_json_lossless_roundtrip_and_heterogeneous_types(tmp_path: Path) -> None:
    """Verify 100% lossless JSON reconstruction (retains_structure=yes) and heterogeneous safety."""
    docs = [
        '{"kind":"alpha","n":42,"d":1.5,"flag":true,"nested":{"tag":"t1","sub":10},"arr":[1,2,{"k":"v"}]}',
        '{"kind":"alpha","n":99,"d":2.25,"flag":false,"nested":{"tag":"t2"},"empty_obj":{}}',
        '{"kind":"beta","n":null,"flag":true,"nested":{"tag":null},"a.b":"dot_key","a":{"b":"nested_key"}}',
        '{"kind":"gamma","n":"string_override","d":"not_a_float","nested":{"tag":12345},"extra":"tail"}',
        '{"kind":"alpha","n":-7,"nested":{},"unicode":"caf\\u00e9"}',
        "{}",
        '[1, "two", {"three": 3}]',
        '"top_level_scalar"',
        "12345",
        None,
    ]

    src_db = tmp_path / "src.duckdb"
    tzdb_path = tmp_path / "tbl.tzdb"
    shell_db = tmp_path / "tbl.duckdb"

    with tqex.connect(src_db, mode="duckdb", device="cpu", cpu_threads=2) as con:
        con.execute("CREATE TABLE items (id INTEGER, j JSON)")
        for idx, doc in enumerate(docs):
            con.execute("INSERT INTO items VALUES (?, ?)", [idx, doc])
        con.execute(
            "SELECT * FROM tqex_write_tzdb(?, 'items', 'SELECT id, j FROM items ORDER BY id')",
            [str(tzdb_path)],
        )
        oracle_rows = con.execute("SELECT id, j FROM items ORDER BY id").fetchall()
        oracle_extract = con.execute(
            "SELECT id, j->>'$.kind', j->>'$.n', j->>'$.nested.tag', j->>'$.a.b', "
            "j->>'$.extra', j->'$.n' FROM items ORDER BY id"
        ).fetchall()

    # Companion shell table (0 rows in DuckDB, backed by tbl.tzdb).
    with duckdb.connect(str(shell_db), config={"threads": "2"}) as con:
        con.execute("CREATE TABLE items (id INTEGER, j JSON)")
        con.execute("CHECKPOINT")

    with tqex.connect(shell_db, mode="auto", device="cpu", read_only=True, cpu_threads=2) as con:
        reconstructed = con.execute("SELECT id, j FROM items ORDER BY id").fetchall()
        assert len(reconstructed) == len(oracle_rows)
        for (gid, gj), (eid, ej) in zip(reconstructed, oracle_rows):
            assert gid == eid
            _compare_json_docs(gj, ej)

        # Direct scan via tqex_scan_tzdb must also reconstruct losslessly.
        direct_scan = con.execute(
            "SELECT id, j FROM tqex_scan_tzdb(?) ORDER BY id", [str(tzdb_path)]
        ).fetchall()
        assert len(direct_scan) == len(oracle_rows)
        for (gid, gj), (eid, ej) in zip(direct_scan, oracle_rows):
            assert gid == eid
            _compare_json_docs(gj, ej)

        # Verify heterogeneous paths (`$.n`, `$.nested.tag`) and dot-keys match DuckDB 100%.
        got_extract = con.execute(
            "SELECT id, j->>'$.kind', j->>'$.n', j->>'$.nested.tag', j->>'$.a.b', "
            "j->>'$.extra', j->'$.n' FROM items ORDER BY id"
        ).fetchall()
        assert got_extract == oracle_extract


def test_tzdb_json_mixed_vs_fixed_digit_int_minmax_soundness(tmp_path: Path) -> None:
    """Mixed-digit MIN(j->>'$.v') must keep lexicographical order ('10' < '9'), while fixed-digit matches."""
    mixed_db = tmp_path / "mixed.duckdb"
    mixed_tzdb = tmp_path / "mixed.tzdb"
    mixed_shell = tmp_path / "mixed_shell.duckdb"
    mixed_shell_tzdb = tmp_path / "mixed_shell.tzdb"

    with tqex.connect(mixed_db, mode="duckdb", device="cpu", cpu_threads=2) as con:
        con.execute("CREATE TABLE t (j JSON)")
        con.execute(
            """
            INSERT INTO t VALUES
              ('{"g":"k1","v":9,"ts":1700000000000009}'),
              ('{"g":"k1","v":10,"ts":1700000000000010}'),
              ('{"g":"k1","v":100,"ts":1700000000000100}'),
              ('{"g":"k2","v":2,"ts":1700000000000002}'),
              ('{"g":"k2","v":19,"ts":1700000000000019}')
            """
        )
        con.execute(
            "SELECT * FROM tqex_write_tzdb(?, 't', 'SELECT j FROM t')",
            [str(mixed_shell_tzdb)],
        )
        q_mixed = (
            "SELECT j->>'$.g' AS g, CAST(MIN(j->>'$.v') AS BIGINT) AS mv "
            "FROM t GROUP BY g ORDER BY g"
        )
        q_fixed = (
            "SELECT j->>'$.g' AS g, CAST(MIN(j->>'$.ts') AS BIGINT) AS mts, "
            "CAST(MAX(j->>'$.ts') AS BIGINT) AS xts FROM t GROUP BY g ORDER BY g"
        )
        exp_mixed = con.execute(q_mixed).fetchall()
        exp_fixed = con.execute(q_fixed).fetchall()

    # Verify DuckDB lexicographical behavior on mixed digits: MIN('9','10','100') == '10' -> 10.
    assert exp_mixed == [("k1", 10), ("k2", 19)]

    with duckdb.connect(str(mixed_shell), config={"threads": "2"}) as con:
        con.execute("CREATE TABLE t (j JSON)")
        con.execute("CHECKPOINT")

    with tqex.connect(mixed_shell, mode="auto", device="cpu", read_only=True, cpu_threads=2) as con:
        assert con.execute(q_mixed).fetchall() == exp_mixed
        assert con.execute(q_fixed).fetchall() == exp_fixed


def test_tzdb_json_ndjson_gz_parallel_loader_and_gpu_queries(tmp_path: Path) -> None:
    """Exercise parallel .json.gz direct writer, malformed-line skip, and 5 analytical JSON queries."""
    gz1 = tmp_path / "part_01.json.gz"
    gz2 = tmp_path / "part_02.json.gz"

    cats = ["cat.a", "cat.b", "cat.c", "cat.d"]
    lines1 = []
    lines2 = []
    base_ts = 1730000000000000
    for i in range(6000):
        kind = "ev" if (i % 5 != 0) else "hb"
        op = "add" if (i % 3 != 0) else "del"
        cat = cats[i % len(cats)]
        actor = f"actor:{i % 250:04d}"
        ts = base_ts + (i * 37000000)
        doc = json.dumps(
            {
                "kind": kind,
                "actor": actor,
                "ts_us": ts,
                "payload": {"cat": cat, "op": op, "tail_id": i},
            }
        )
        if i < 3000:
            lines1.append(doc)
        else:
            lines2.append(doc)
    # Inject a corrupted truncated line in each shard to verify ignore_errors=true parity.
    lines1.insert(500, '{"kind":"broken_truncated_line')
    lines2.insert(700, "not valid json at all")
    _write_gz_lines(gz1, lines1)
    _write_gz_lines(gz2, lines2)

    oracle_db = tmp_path / "oracle.duckdb"
    tzdb_db = tmp_path / "events.duckdb"
    tzdb_file = tmp_path / "events.tzdb"

    with duckdb.connect(str(oracle_db), config={"threads": "2"}) as con:
        con.execute("CREATE TABLE events (j JSON)")
        for p in (gz1, gz2):
            con.execute(
                f"INSERT INTO events SELECT json FROM read_ndjson_objects('{p}', ignore_errors=true) "
                "WHERE json IS NOT NULL"
            )
        con.execute("CHECKPOINT")

    with tqex.connect(tzdb_db, mode="duckdb", device="cpu", cpu_threads=2) as con:
        con.execute("CREATE TABLE events (j JSON)")
        res = con.execute(
            "SELECT * FROM tqex_write_tzdb_ndjson(?, 'events', ?)",
            [str(tzdb_file), str(tmp_path / "part_*.json.gz")],
        ).fetchone()
        assert res is not None and res[0] == 6000
        con.execute("CHECKPOINT")

    queries = [
        "SELECT j->>'$.payload.cat' AS c, COUNT(*) AS cnt FROM events GROUP BY c ORDER BY cnt DESC, c",
        (
            "SELECT j->>'$.payload.cat' AS c, COUNT(*) AS cnt, COUNT(DISTINCT j->>'$.actor') AS actors "
            "FROM events WHERE (j->>'$.kind' = 'ev') AND (j->>'$.payload.op' = 'add') "
            "GROUP BY c ORDER BY cnt DESC, c"
        ),
        (
            "SELECT j->>'$.payload.cat' AS c, "
            "hour(TO_TIMESTAMP(CAST(j->>'$.ts_us' AS BIGINT) / 1000000)) AS hr, COUNT(*) AS cnt "
            "FROM events WHERE (j->>'$.kind' = 'ev') AND (j->>'$.payload.op' = 'add') "
            "AND (j->>'$.payload.cat' IN ['cat.a', 'cat.b', 'cat.c']) "
            "GROUP BY c, hr ORDER BY hr, c"
        ),
        (
            "SELECT j->>'$.actor'::String AS aid, "
            "TO_TIMESTAMP(CAST(MIN(j->>'$.ts_us') AS BIGINT) / 1000000) AS first_ts "
            "FROM events WHERE (j->>'$.kind' = 'ev') AND (j->>'$.payload.op' = 'add') "
            "AND (j->>'$.payload.cat' = 'cat.a') "
            "GROUP BY aid ORDER BY first_ts ASC, aid LIMIT 3"
        ),
        (
            "SELECT j->>'$.actor'::String AS aid, "
            "date_diff('milliseconds', TO_TIMESTAMP(CAST(MIN(j->>'$.ts_us') AS BIGINT) / 1000000), "
            "TO_TIMESTAMP(CAST(MAX(j->>'$.ts_us') AS BIGINT) / 1000000)) AS span_ms "
            "FROM events WHERE (j->>'$.kind' = 'ev') AND (j->>'$.payload.op' = 'add') "
            "AND (j->>'$.payload.cat' = 'cat.a') "
            "GROUP BY aid ORDER BY span_ms DESC, aid LIMIT 3"
        ),
        # Unrewritable raw JSON predicate must fail closed to lossless logical reconstruction.
        "SELECT COUNT(*) FROM events WHERE length(j::VARCHAR) > 20",
    ]

    device = "cuda:0" if os.environ.get("TQEX_TEST_GPU_DEVICE", "") != "cpu" else "cpu"
    with duckdb.connect(str(oracle_db), read_only=True, config={"threads": "2"}) as ocon, tqex.connect(
        tzdb_db, mode="auto", device=device, read_only=True, cpu_threads=2
    ) as tcon:
        for idx, sql in enumerate(queries):
            expected = ocon.execute(sql).fetchall()
            got = tcon.execute(sql).fetchall()
            assert got == expected, f"Query {idx + 1} mismatch: got={got} expected={expected}"
