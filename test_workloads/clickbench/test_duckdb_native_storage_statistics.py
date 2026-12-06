"""Storage-metadata fast paths must agree with the DuckDB oracle.

Appended row counts and column min/max describe every row a table ever
received, not the rows a delete removed: a row group that carries version
information keeps the counts and bounds of the deleted rows until they are
vacuumed. The ungrouped MIN/MAX answer may therefore only come from statistics
when DuckDB proves every row group is exact, which is the same proof its own
COUNT(*) rewrite requires.
"""

import contextlib
import os
from pathlib import Path

import duckdb
import pytest
import tqex


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTENSION_PATH = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)
LIBTORCH_PATH = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"

ROW_COUNT = 1000
DELETED_ROWS = 10


def _device():
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA native execution")
    return device


def _build_database(path, deleted_rows):
    connection = duckdb.connect(str(path), config={"threads": 8})
    try:
        connection.execute(
            "CREATE TABLE hits AS SELECT r::BIGINT AS i, (r % 97)::INTEGER AS r, "
            f"DATE '2013-07-01' + CAST(r % 30 AS INTEGER) AS d "
            f"FROM range({ROW_COUNT}) input(r)"
        )
        if deleted_rows:
            connection.execute(f"DELETE FROM hits WHERE i < {deleted_rows}")
    finally:
        connection.close()


@pytest.fixture(scope="module")
def databases(tmp_path_factory):
    root = tmp_path_factory.mktemp("native-storage-statistics")
    paths = {"deleted": root / "deleted.duckdb", "clean": root / "clean.duckdb"}
    _build_database(paths["deleted"], DELETED_ROWS)
    _build_database(paths["clean"], 0)
    return paths


def _oracle(path, sql):
    connection = duckdb.connect(str(path), read_only=True, config={"threads": 8})
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


@contextlib.contextmanager
def _native_connection(path):
    if not EXTENSION_PATH.is_file():
        pytest.skip("DuckDB extension has not been built")
    if not LIBTORCH_PATH.is_file():
        pytest.skip("LibTorch backend has not been built")
    previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
    connection = tqex.connect(
        path, mode="tqex-gpu", device=_device(), require_native=True, read_only=True
    )
    try:
        yield connection
    finally:
        connection.close()
        if previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = previous_library


def _rows(connection, sql):
    connection.execute(sql).fetchall()
    return connection.execute(sql).fetchall()


def _status(connection):
    status = connection.status()
    assert status["selected_engine"] == "tqex"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    return status


def test_deleted_rows_min_max_matches_oracle(databases):
    path = databases["deleted"]
    sql = "SELECT MIN(i), MAX(i) FROM hits"
    with _native_connection(path) as connection:
        rows = _rows(connection, sql)
        _status(connection)
    assert _oracle(path, sql) == [(DELETED_ROWS, ROW_COUNT - 1)]
    assert rows == [(DELETED_ROWS, ROW_COUNT - 1)]


def test_deleted_rows_count_matches_oracle(databases):
    path = databases["deleted"]
    sql = "SELECT COUNT(*) FROM hits"
    with _native_connection(path) as connection:
        rows = _rows(connection, sql)
        _status(connection)
    assert _oracle(path, sql) == [(ROW_COUNT - DELETED_ROWS,)]
    assert rows == [(ROW_COUNT - DELETED_ROWS,)]


def test_clean_table_min_max_answers_without_device_work(databases):
    path = databases["clean"]
    sql = "SELECT MIN(i), MAX(i) FROM hits"
    with _native_connection(path) as connection:
        rows = _rows(connection, sql)
        status = _status(connection)
    assert _oracle(path, sql) == [(0, ROW_COUNT - 1)]
    assert rows == [(0, ROW_COUNT - 1)]
    # An exact table is answered from statistics, so no batch reaches the device.
    assert status["native_scan_time_ns"] == 0
    assert status["native_compute_time_ns"] == 0


def test_clean_table_temporal_min_max_matches_oracle(databases):
    path = databases["clean"]
    sql = "SELECT MIN(d), MAX(d) FROM hits"
    with _native_connection(path) as connection:
        rows = _rows(connection, sql)
        _status(connection)
    assert rows == _oracle(path, sql)


def test_filtered_scan_matches_oracle_for_matching_predicate(databases):
    path = databases["deleted"]
    sql = "SELECT i FROM hits WHERE i = 500"
    with _native_connection(path) as connection:
        rows = _rows(connection, sql)
        _status(connection)
    assert _oracle(path, sql) == [(500,)]
    assert rows == [(500,)]


def test_filtered_scan_matches_oracle_for_impossible_predicate(databases):
    path = databases["clean"]
    sql = "SELECT i FROM hits WHERE i = 100000"
    with _native_connection(path) as connection:
        rows = connection.execute(sql).fetchall()
        _status(connection)
    assert _oracle(path, sql) == []
    assert rows == []
