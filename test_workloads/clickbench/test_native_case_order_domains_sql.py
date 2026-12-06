"""Query-local CASE code authority composed with immutable numeric ranks."""
import os
from pathlib import Path

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_case_order_domains_repeat_with_different_sources_and_nulls(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA")
    database = tmp_path / "case-domains.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute("CREATE TABLE events AS SELECT "
                  "CASE WHEN i%19=0 THEN NULL ELSE (i%7-2)::INTEGER END AS tenant, "
                  "CASE WHEN i%23=0 THEN NULL ELSE (i%3)::INTEGER END AS first_key, "
                  "CASE WHEN i%29=0 THEN NULL ELSE (i%5)::INTEGER END AS second_key, "
                  "CASE WHEN i%31=0 THEN NULL ELSE '雪-' || CAST(i%13 AS VARCHAR) END AS label, "
                  "CASE WHEN i%37=0 THEN NULL WHEN i%11=0 THEN '' "
                  "ELSE 'alternate-' || CAST(i%17 AS VARCHAR) END AS alternate, "
                  "CASE WHEN i%41=0 THEN NULL ELSE 'dst-' || CAST(i%19 AS VARCHAR) END AS destination "
                  "FROM range(20003) t(i)")
    cases = []
    for source, predicate, descending, offset in (
        ("label", "tenant >= -1", True, 7),
        ("alternate", "tenant <= 3", False, 3),
        ("label", "tenant <= 1", True, 1),
    ):
        base = ("SELECT tenant, first_key, second_key, "
                f"CASE WHEN first_key=0 AND second_key=0 THEN {source} ELSE '' END AS src, "
                "destination AS dst, COUNT(*) AS n FROM events "
                f"WHERE {predicate} GROUP BY tenant, first_key, second_key, src, dst")
        full = setup.execute(base).fetchall()
        cases.append((base, {tuple(row[:-1]): row[-1] for row in full}, descending, offset))
    setup.close()
    # New source/CASE payloads and connections must never reuse an old output
    # authority. Every execution computes CASE and the grouping again.
    for _ in range(2):
        target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True)
        try:
            for index in (0, 1, 2, 0, 1):
                base, reference, descending, offset = cases[index]
                sql = base + f" ORDER BY n {'DESC' if descending else 'ASC'} LIMIT 11 OFFSET {offset}"
                for _ in range(3):
                    actual = target.execute(sql).fetchall()
                    assert len(actual) == min(11, max(0, len(reference) - offset))
                    assert len({tuple(row[:-1]) for row in actual}) == len(actual)
                    assert all(reference[tuple(row[:-1])] == row[-1] for row in actual)
                    counts = sorted(reference.values(), reverse=descending)
                    assert [row[-1] for row in actual] == counts[offset:offset + 11]
                status = target.status()
                assert status["aggregate_batch_cache_hit"]
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
        finally:
            target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_case_category_cache_owned_bytes_and_dictionary_policy_invalidation(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA category cache")
    database = tmp_path / "case-category-accounting.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    for table, has_empty in (("inserted", False), ("reused", True)):
        source = ("CASE WHEN i % 17 = 0 THEN '' ELSE 'src-' || CAST(i % 17 AS VARCHAR) END"
                  if has_empty else "'src-' || CAST(i % 17 AS VARCHAR)")
        setup.execute(
            f"CREATE TABLE {table} AS SELECT (i % 7)::INTEGER AS tenant, "
            f"(i % 3)::INTEGER AS first_key, (i % 5)::INTEGER AS second_key, {source} AS label, "
            "'dst-' || CAST(i % 11 AS VARCHAR) AS destination FROM range(4096) t(i)")
    queries, references = {}, {}
    for table in ("inserted", "reused"):
        base = ("SELECT tenant, first_key, second_key, "
                "CASE WHEN first_key=0 AND second_key=0 THEN label ELSE '' END AS src, "
                f"destination AS dst, COUNT(*) AS n FROM {table} "
                "GROUP BY tenant, first_key, second_key, src, dst")
        full = setup.execute(base).fetchall()
        references[table] = {tuple(row[:-1]): row[-1] for row in full}
        queries[table] = base + " ORDER BY n DESC LIMIT 11"
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True)
    try:
        byte_counts = {}
        for table in ("inserted", "reused", "inserted"):
            warm_bytes = []
            for run in range(6):
                rows = target.execute(queries[table]).fetchall()
                reference = references[table]
                assert len(rows) == 11 and len({tuple(row[:-1]) for row in rows}) == 11
                assert all(reference[tuple(row[:-1])] == row[-1] for row in rows)
                assert [row[-1] for row in rows] == sorted(reference.values(), reverse=True)[:11]
                status = target.status()
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
                if run >= 3:
                    assert status["aggregate_batch_cache_hit"]
                    warm_bytes.append(status["aggregate_batch_cache_bytes"])
            # Repeated metadata hits cannot grow the input/payload reservation.
            assert len(set(warm_bytes)) == 1
            if table in byte_counts:
                assert byte_counts[table] == warm_bytes[-1]
            byte_counts[table] = warm_bytes[-1]
        # Both tables have identical numeric inputs and 17 source categories.
        # Only the inserted-empty payload owns K+2 INT64 offsets + K INT32 remap.
        assert byte_counts["inserted"] - byte_counts["reused"] == 8 * (17 + 2) + 4 * 17
        target.execute("SET tqex_string_dictionary_cache='off'")
        rows = target.execute(queries["inserted"]).fetchall()
        assert all(references["inserted"][tuple(row[:-1])] == row[-1] for row in rows)
        assert target.status()["native_physical_children"] == 0
        assert target.status()["cpu_fallback_executions"] == 0
        target.execute("SET tqex_string_dictionary_cache='auto'")
        for _ in range(5):
            rows = target.execute(queries["inserted"]).fetchall()
            assert all(references["inserted"][tuple(row[:-1])] == row[-1] for row in rows)
        assert target.status()["aggregate_batch_cache_hit"]
        assert target.status()["aggregate_batch_cache_bytes"] == byte_counts["inserted"]
    finally:
        target.close()


def test_case_category_sql_cache_is_warm_only_and_retains_row_recomputation():
    root = Path(__file__).resolve().parents[2]
    source = (root / "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    apply = source.split("void ApplyPreparedStringCase(", 1)[1].split("NativeMultiKeyCountOnceView ExecuteMultiKeyCountWindow", 1)[0]
    assert "cached && state.resident_cache_hit && state.resident_cache_entry" in apply
    assert "state.resident_cache_entry->complete" in apply
    assert "state.resident_cache_entry->pinned_dictionaries" in apply
    assert "TryGetCachedStringCaseCategoryPayload(" in apply
    assert apply.index("TryGetCachedStringCaseCategoryPayload(") < apply.index("PrepareStringCaseDictionaryResult(")
    assert apply.index("PrepareStringCaseDictionaryResult(") < apply.index("ApplyStringCaseDictionaryCodes(")
    assert "RecordCudaGraph(" not in apply
    assert "catch (" not in apply
    assert "resident_batch.Get(), resident_slots, &case_order_domain);" in source
    assert "cached.resident_slots, &case_order_domain, &cached);" in source
    assert source.count("case_order_domain.reset();") >= 2
    assert "byte_size + numeric_bytes + category_bytes" in source
