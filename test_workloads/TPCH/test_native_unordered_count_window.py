"""Unordered COUNT windows return complete group counts, including on misses."""

import os

import duckdb
import pytest

import tqex


@pytest.fixture
def unordered_database(tmp_path):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA resident multikey execution")
    database = tmp_path / "unordered.duckdb"
    with duckdb.connect(str(database), config={"threads": 8}) as setup:
        setup.execute(
            "CREATE TABLE events AS SELECT "
            "CASE WHEN i%13=0 THEN NULL "
            "WHEN i%7=0 THEN '-9223372036854775808'::BIGINT "
            "WHEN i%11=0 THEN 9223372036854775807::BIGINT "
            "ELSE -9000000000000000000::BIGINT + (i%97)*90000000000000000::BIGINT END AS k, "
            "CASE WHEN i%17=0 THEN NULL ELSE (i%5)::INTEGER END AS bucket, "
            "CASE WHEN i%3=0 THEN 'skip' ELSE 'keep' END AS label "
            "FROM range(32771) t(i)"
        )
        setup.execute(
            "CREATE TABLE late_groups AS SELECT "
            "CASE WHEN i<8192 THEN 0 ELSE (i%37)::INTEGER END AS a, "
            "CASE WHEN i<8192 THEN 0 WHEN i%11=0 THEN NULL "
            "ELSE (i%7)::INTEGER END AS b FROM range(16387) t(i)"
        )
    return database, device


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("case", [
    "pristine", "filtered", "filtered_scalar", "filtered_residual", "prefix_miss", "window_miss"
])
def test_unordered_windows_keep_full_counts_on_admission_and_native_retry(
    unordered_database, mode, case
):
    database, device = unordered_database
    if case == "prefix_miss":
        # Every candidate in the first 4096 rows has the same key. The full
        # relation has many groups, so a short candidate prefix must retry.
        base = "SELECT a,b,COUNT(*) AS n FROM late_groups GROUP BY a,b"
        limit, offset = 9, 3
    elif case == "filtered":
        # Applying a dictionary predicate makes selection non-pristine.
        base = ("SELECT k,label,COUNT(*) AS n FROM events WHERE label <> 'skip' "
                "GROUP BY k,label")
        limit, offset = 7, 2
    elif case in ("filtered_scalar", "filtered_residual"):
        # bucket is a predicate-only scan column. The OR stays as a residual
        # filter rather than independent pushed column predicates.
        predicate = "bucket >= 2" if case == "filtered_scalar" else (
            "bucket = 1 OR k = 9223372036854775807::BIGINT"
        )
        base = (f"SELECT k,label,COUNT(*) AS n FROM events WHERE {predicate} "
                "GROUP BY k,label")
        limit, offset = 7, 2
    else:
        base = "SELECT k,bucket,COUNT(*) AS n FROM events GROUP BY k,bucket"
        limit, offset = (65, 2) if case == "window_miss" else (9, 3)
    with duckdb.connect(str(database), read_only=True, config={"threads": 8}) as oracle:
        full_rows = oracle.execute(base).fetchall()
    reference = {tuple(row[:-1]): row[-1] for row in full_rows}
    assert len(reference) > limit + offset
    if case == "pristine":
        assert any(None in key for key in reference)
        assert any(key[0] == -(2**63) for key in reference)
        assert any(key[0] == 2**63 - 1 for key in reference)

    with tqex.connect(database, read_only=True, mode=mode, device=device,
                      require_native=True) as connection:
        for _ in range(3):
            actual = connection.execute(f"{base} LIMIT {limit} OFFSET {offset}").fetchall()
            # LIMIT without ORDER BY can choose different complete groups from
            # DuckDB. Compare against the full oracle, never its arbitrary slice.
            assert len(actual) == min(limit, max(len(reference) - offset, 0))
            keys = [tuple(row[:-1]) for row in actual]
            assert len(set(keys)) == len(keys)
            assert all(key in reference and row[-1] == reference[key]
                       for key, row in zip(keys, actual))
            status = connection.status()
            assert status["selected_engine"] == "tqex"
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
        assert status["aggregate_batch_cache_hit"]
