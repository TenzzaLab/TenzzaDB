# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Companion archives belong to a single table and never freeze a DML snapshot."""
import os

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_ROWS = 4096
_TOTAL = _ROWS * (_ROWS + 1) // 2
_SOURCE = f"SELECT i AS id, i+1 AS v FROM range({_ROWS}) r(i)"


def _write_archive(path):
    with tenzza.connect(":memory:", mode="duckdb", device="cpu", cpu_threads=2) as writer:
        writer.execute(f"COPY ({_SOURCE}) TO '{path}' (FORMAT tenzza)")


def _reader(path, mode, read_only=True):
    device = "cpu"
    if mode == "gpu":
        device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
        if not device or device == "cpu":
            pytest.skip("GPU required")
    return tenzza.connect(str(path), mode=mode, device=device, cpu_threads=2,
                          require_native=mode == "gpu", read_only=read_only)


@pytest.mark.parametrize("mode", ["duckdb", "gpu"])
@pytest.mark.parametrize("stem,sibling,filename", [
    ("bundle", "b", "bundle.tzdb"),
    ("bundle", '"bundle.a"', "bundle.a.tzdb"),
    ("multi.part", '"MULTI.part.A"', "multi.part.a.tzdb"),
    ("bundle", "db", "bundle.db.tzdb"),
    ("bundle", '"bundle.db"', "bundle.db.tzdb"),
    ("b", "b", "b.tzdb"),
    ("bundle", "archive.a", "bundle.a.tzdb"),
])
def test_companion_cannot_redirect_a_matching_sibling(tmp_path, monkeypatch, mode, stem, sibling, filename):
    monkeypatch.setenv("BENCH_TENZZA_TZDB_ENCODER", "cpu")
    db = tmp_path / (stem + ".db")
    with duckdb.connect(str(db), config={"threads": 2}) as c:
        c.execute("CREATE SCHEMA archive")
        c.execute("CREATE TABLE a AS " + _SOURCE)
        c.execute(f"CREATE TABLE {sibling} AS SELECT id, v+10000 AS v FROM a")
        c.execute("CHECKPOINT")
    _write_archive(tmp_path / filename)
    with _reader(db, mode) as c:
        # Neither catalog traversal order nor the first query chooses the owner.
        for table, expected in [(sibling, _TOTAL + 10000 * _ROWS), ("a", _TOTAL),
                                (sibling, _TOTAL + 10000 * _ROWS)]:
            assert c.execute(f"SELECT count(*), sum(v) FROM {table}").fetchone() == (_ROWS, expected)
            if mode == "gpu":
                assert tenzza.status(c)["cpu_fallback_executions"] == 0


@pytest.mark.parametrize("mode", ["duckdb", "gpu"])
@pytest.mark.parametrize("named", [False, True])
def test_unambiguous_companion_shell(tmp_path, monkeypatch, mode, named):
    monkeypatch.setenv("BENCH_TENZZA_TZDB_ENCODER", "cpu")
    db = tmp_path / "snapshot.db"
    _write_archive(tmp_path / ("snapshot.events.tzdb" if named else "snapshot.tzdb"))
    with duckdb.connect(str(db), config={"threads": 2}) as c:
        c.execute("CREATE TABLE events(id BIGINT, v BIGINT)")
        if named:
            c.execute("CREATE TABLE other(id BIGINT, v BIGINT)")
    with _reader(db, mode) as c:
        assert c.execute("SELECT count(*), sum(v) FROM events").fetchone() == (_ROWS, _TOTAL)
        if named:
            assert c.execute("SELECT count(*) FROM other").fetchone() == (0,)


@pytest.mark.parametrize("mode", ["duckdb", "gpu"])
def test_unique_dotted_companion(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("BENCH_TENZZA_TZDB_ENCODER", "cpu")
    db = tmp_path / "bundle.db"
    _write_archive(tmp_path / "bundle.raw.events.tzdb")
    with duckdb.connect(str(db), config={"threads": 2}) as c:
        c.execute('CREATE TABLE "raw.events"(id BIGINT, v BIGINT)')
        c.execute("CREATE TABLE events(id BIGINT, v BIGINT)")
    with _reader(db, mode) as c:
        assert c.execute('SELECT sum(v) FROM "raw.events"').fetchone() == (_TOTAL,)
        assert c.execute("SELECT count(*) FROM events").fetchone() == (0,)


@pytest.mark.parametrize("mode", ["duckdb", "gpu"])
def test_single_companion_symlink(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("BENCH_TENZZA_TZDB_ENCODER", "cpu")
    db = tmp_path / "bundle.db"
    _write_archive(tmp_path / "snapshot.tzdb")
    (tmp_path / "bundle.events.tzdb").symlink_to("snapshot.tzdb")
    with duckdb.connect(str(db), config={"threads": 2}) as c:
        c.execute("CREATE TABLE events(id BIGINT, v BIGINT)")
    for _ in range(2):
        with _reader(db, mode) as c:
            assert c.execute("SELECT count(*), sum(v) FROM events").fetchone() == (_ROWS, _TOTAL)


@pytest.mark.parametrize("mode,disabled", [("duckdb", "0"), ("gpu", "0"), ("gpu", "1")])
def test_prepared_companion_follows_transaction_visibility(tmp_path, monkeypatch, mode, disabled):
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", disabled)
    monkeypatch.setenv("BENCH_TENZZA_TZDB_ENCODER", "cpu")
    db = tmp_path / "ledger.db"
    with duckdb.connect(str(db), config={"threads": 2}) as c:
        c.execute("CREATE TABLE ledger AS " + _SOURCE)
        c.execute("CHECKPOINT")
    _write_archive(db.with_suffix(".tzdb"))
    q = "SELECT sum(v) FROM ledger"
    with _reader(db, mode, read_only=False) as c:
        c.execute("PREPARE p AS " + q)
        c.execute("PREPARE bounds AS SELECT min(v), max(v) FROM ledger")
        assert c.execute("EXECUTE bounds").fetchone() == (1, _ROWS)
        assert c.execute("EXECUTE p").fetchone() == (_TOTAL,)
        c.execute("BEGIN")
        c.execute("UPDATE ledger SET v = v + 7")
        assert c.execute("EXECUTE p").fetchone() == (_TOTAL + 7 * _ROWS,)
        assert c.execute(q).fetchone() == (_TOTAL + 7 * _ROWS,)
        assert c.execute("EXECUTE bounds").fetchone() == (8, _ROWS + 7)
        c.execute("ROLLBACK")
        assert c.execute("EXECUTE p").fetchone() == (_TOTAL,)
        c.execute("INSERT INTO ledger VALUES (6144, 57)")
        assert c.execute("EXECUTE p").fetchone() == (_TOTAL + 57,)
        c.execute("DELETE FROM ledger WHERE id = 0")
        assert c.execute("EXECUTE p").fetchone() == (_TOTAL + 56,)
        assert c.execute("EXECUTE bounds").fetchone() == (2, _ROWS)
