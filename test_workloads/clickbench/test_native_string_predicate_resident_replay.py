"""SQL regression for dictionary-backed ungrouped resident batches."""
import os

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_ordered_late_fetch_replays_inputs_with_changed_predicate_and_order(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA resident dictionary admission")
    database = tmp_path / "ordered.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute("CREATE TABLE hits AS SELECT i, TIMESTAMP '2020-01-01' + "
                  "i * INTERVAL '1 second' AS stamp, "
                  "CASE WHEN i%3=0 THEN 'google' ELSE 'other' END AS url, "
                  "repeat(CAST(i AS VARCHAR), 3) AS payload "
                  "FROM range(131073) t(i)")
    queries = ["SELECT * FROM hits WHERE url LIKE '%google%' ORDER BY stamp LIMIT 10 OFFSET 3",
               "SELECT * FROM hits WHERE url LIKE '%other%' ORDER BY stamp DESC LIMIT 10 OFFSET 3",
               "SELECT * FROM hits WHERE url LIKE '%missing%' ORDER BY stamp LIMIT 10 OFFSET 3",
               "SELECT * FROM hits WHERE i < 1000 ORDER BY stamp DESC LIMIT 10 OFFSET 3"]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        for index in [0, 1, 2, 3, 0]:
            for _ in range(3):
                assert target.execute(queries[index]).fetchall() == expected[index]
            status = target.status()
            assert status['aggregate_batch_cache_hit']
            assert status['native_physical_children'] == 0
            assert status['cpu_fallback_executions'] == 0
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_string_count_replays_complete_dictionary_view(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA resident dictionary admission")
    database = tmp_path / "strings.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute("CREATE TABLE hits AS SELECT CASE WHEN i%7=0 THEN NULL "
                  "WHEN i%3=0 THEN 'https://google.example/a' "
                  "ELSE 'https://other.example/b' END AS url "
                  "FROM range(131073) t(i)")
    queries = ["SELECT COUNT(*) FROM hits WHERE url LIKE '%google%'",
               "SELECT COUNT(*) FROM hits WHERE url LIKE '%other%'",
               "SELECT COUNT(*) FROM hits WHERE url LIKE '%missing%'"]
    expected = [setup.execute(sql).fetchall() for sql in queries]
    setup.close()
    connection = tqex.connect(database, mode=mode, device=device,
                              read_only=True, require_native=True)
    try:
        # Vary predicates to catch stale selections and cache-key mistakes.
        for index in [0, 1, 2, 0]:
            for _ in range(3):
                assert connection.execute(queries[index]).fetchall() == expected[index]
            status = connection.status()
            assert status["native_scan_time_ns"] == 0
            assert status["native_append_time_ns"] == 0
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
    finally:
        connection.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_grouped_string_min_replays_partial_dictionary_ranges(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA resident dictionary admission")
    database = tmp_path / "grouped-strings.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    # More than 64 MiB forces multiple raw-string morsels, with partial views
    # of the authoritative dictionary and independent MIN winners per morsel.
    setup.execute("CREATE TABLE hits AS SELECT CAST(i%17 AS VARCHAR) AS phrase, "
                  "CASE WHEN i%7=0 THEN NULL ELSE 'https://host/' || "
                  "repeat('x', 520) || CAST(i%101 AS VARCHAR) END AS url, "
                  "i%997 AS uid FROM range(170003) t(i)")
    queries = ["SELECT phrase, MIN(url), COUNT(*), COUNT(DISTINCT uid) "
               "FROM hits WHERE phrase <> '' AND url LIKE '%host%' "
               "GROUP BY phrase ORDER BY COUNT(*) DESC LIMIT 20",
               "SELECT phrase, MIN(url), COUNT(*), COUNT(DISTINCT uid) "
               "FROM hits WHERE phrase <> '2' AND url LIKE '%host%' "
               "GROUP BY phrase ORDER BY COUNT(*) DESC LIMIT 20",
               "SELECT url, COUNT(*) FROM hits GROUP BY url "
               "ORDER BY COUNT(*) DESC LIMIT 200"]
    expected = [sorted(setup.execute(sql).fetchall(), key=repr) for sql in queries]
    setup.close()
    connection = tqex.connect(database, mode=mode, device=device,
                              read_only=True, require_native=True)
    try:
        for index in [0, 1, 2, 0]:
            for _ in range(3):
                assert sorted(connection.execute(queries[index]).fetchall(), key=repr) == expected[index]
            status = connection.status()
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
            assert status["aggregate_batch_cache_hit"]
    finally:
        connection.close()
