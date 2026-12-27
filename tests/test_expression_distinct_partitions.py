# SPDX-License-Identifier: Apache-2.0
"""High-cardinality transformed keys with duplicates spanning input chunks."""

import os
from pathlib import Path

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


def test_distinct_expression_partitions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")

    # Generate wide keys at query time. The unique strings alone exceed the
    # single-pass byte limit. Both halves contain the same keys in different
    # input chunks, and independent row filters drop different occurrences.
    db = str(tmp_path / "keys.duckdb")
    key = "CASE WHEN k = 0 THEN '' ELSE k::VARCHAR || repeat('x', 96) END"
    queries = [
        f"SELECT count(DISTINCT {key}) FROM items",
        f"SELECT count(DISTINCT {key}) FILTER (WHERE wanted), count(*) "
        "FROM items WHERE kept",
    ]
    with duckdb.connect(db, config={"threads": "2"}) as ref:
        ref.execute("""
            CREATE TABLE items AS
            SELECT i::INTEGER AS seq,
                   CASE WHEN i % 97 = 0 THEN NULL ELSE (i % 4600003)::INTEGER END AS k,
                   i % 17 <> 0 AS kept,
                   CASE WHEN i % 29 = 0 THEN NULL ELSE i % 13 <> 0 END AS wanted
            FROM range(9200006) AS t(i)
        """)
        expected = [ref.execute(sql).fetchall() for sql in queries]
        # The odd repeat period flips the prefix case for each copy. LOWER
        # merges these pairs, preserving the distinction between NULL and ''.
        queries.append(
            "SELECT count(DISTINCT lower(CASE WHEN k = 0 THEN '' ELSE "
            "(CASE WHEN seq % 2 = 0 THEN 'A' ELSE 'a' END) || k::VARCHAR || repeat('z', 96) END)) "
            "FROM items"
        )
        expected.append(ref.execute("SELECT count(DISTINCT k) FROM items").fetchall())
        # Late wide keys exceed the fanout predicted by the short prefix.
        # Appending a non-digit suffix is injective, so a narrow CPU oracle
        # avoids constructing a multi-GiB reference hash table.
        queries.append(
            "SELECT count(DISTINCT seq::VARCHAR || CASE WHEN seq < 4200000 "
            "THEN repeat('a', 104) ELSE repeat('b', 480) END) FROM items"
        )
        expected.append(ref.execute("SELECT count(DISTINCT seq) FROM items").fetchall())
        # Each prefix is unique. Replaying the volatile suffix independently
        # per bucket can cause a given prefix to be counted zero or multiple times.
        queries.append(
            "SELECT count(DISTINCT seq::VARCHAR || ':' || uuid()::VARCHAR || repeat('x',64)) FROM items"
        )
        expected.append(expected[-1])

    for disabled in ("0", "1"):
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", disabled)
        con = tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True)
        try:
            for sql, rows in zip(queries, expected):
                assert con.execute(sql).fetchall() == rows, (sql, disabled)
        finally:
            con.close()
