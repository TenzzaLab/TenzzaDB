"""Semantic coverage for generic multi-key COUNT, independent of workload names."""
import os

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_multi_key_count_handles_dictionary_filters_unordered_and_numeric_keys(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA")
    database = tmp_path / "renamed-groups.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute("CREATE TABLE events AS SELECT "
                  "CASE WHEN i%37=0 THEN NULL ELSE (i%23)::INTEGER END AS tenant, "
                  "CASE WHEN i%7=0 THEN NULL WHEN i%11=0 THEN '' "
                  "ELSE '雪-' || CAST(i%11 AS VARCHAR) END AS label, "
                  "i%3 AS bucket, CASE WHEN i%13=0 THEN NULL ELSE i%5 END AS kind, "
                  "CASE WHEN i%23=1 THEN NULL ELSE i%5 END AS nullable_value, "
                  "CASE WHEN i%19=0 THEN NULL ELSE TIMESTAMP '2020-01-01' + "
                  "i * INTERVAL '1 second' END AS stamp FROM range(200003) t(i)")
    cases = [
        ("SELECT tenant,label,COUNT(*) AS n FROM events WHERE label <> '' "
         "GROUP BY tenant,label", " ORDER BY n DESC LIMIT 13 OFFSET 4", 13, 4, True),
        ("SELECT tenant,label,COUNT(*) AS n FROM events GROUP BY tenant,label",
         " LIMIT 13 OFFSET 4", 13, 4, None),
        ("SELECT tenant,bucket,kind,COUNT(*) AS n FROM events GROUP BY tenant,bucket,kind",
         " ORDER BY n ASC LIMIT 9", 9, 0, False),
        ("SELECT tenant-1,bucket,label,COUNT(*) AS n FROM events WHERE label <> '' "
         "GROUP BY tenant-1,bucket,label", " ORDER BY n DESC LIMIT 7", 7, 0, True),
        ("SELECT tenant,minute(stamp),label,COUNT(*) AS n FROM events WHERE label <> '' "
         "GROUP BY tenant,minute(stamp),label", " ORDER BY n DESC LIMIT 7", 7, 0, True),
        ("SELECT tenant,bucket,kind,COUNT(*) AS n FROM events GROUP BY tenant,bucket,kind",
         " LIMIT 9 OFFSET 2", 9, 2, None),
        ("SELECT tenant,label,COUNT(DISTINCT nullable_value) AS n FROM events WHERE label <> '' "
         "GROUP BY tenant,label", " ORDER BY n ASC LIMIT 13 OFFSET 4", 13, 4, False),
    ]
    references = [setup.execute(base).fetchall() for base, *_ in cases]
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True)
    try:
        for index in [0, 1, 2, 3, 4, 5, 6, 0, 2]:
            base, suffix, limit, offset, descending = cases[index]
            reference = {tuple(row[:-1]): row[-1] for row in references[index]}
            for _ in range(3):
                actual = target.execute(base + suffix).fetchall()
                assert len(actual) == min(limit, max(len(reference) - offset, 0))
                assert len({tuple(row[:-1]) for row in actual}) == len(actual)
                assert all(tuple(row[:-1]) in reference and
                           reference[tuple(row[:-1])] == row[-1] for row in actual)
                if descending is not None:
                    ordered_counts = sorted(reference.values(), reverse=descending)
                    assert [row[-1] for row in actual] == ordered_counts[offset:offset + limit]
            status = target.status()
            assert status["aggregate_batch_cache_hit"]
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
        # An explicitly requested grouped-update implementation retains its
        # existing path rather than being silently replaced by count-once.
        target.execute("SET tqex_grouped_update_many='required'")
        actual = target.execute(cases[2][0] + cases[2][1]).fetchall()
        reference = {tuple(row[:-1]): row[-1] for row in references[2]}
        assert all(tuple(row[:-1]) in reference and
                   reference[tuple(row[:-1])] == row[-1] for row in actual)
        assert [row[-1] for row in actual] == sorted(reference.values())[:9]
        assert target.status()["cpu_fallback_executions"] == 0
        assert target.status()["aggregate_batch_cache_hit"]
    finally:
        target.close()
