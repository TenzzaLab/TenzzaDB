"""Raw multi-key COUNT Graph SQL contracts, without query-name admission."""
import os
import json
from pathlib import Path

import duckdb
import pytest
import tqex


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_case_keys_pin_dictionary_owners_and_replay_changed_predicates(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "case-owner.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE events AS SELECT g::INTEGER AS tenant, "
        "CASE WHEN g=5 THEN NULL ELSE (g%3)::INTEGER END AS flag_a, "
        "CASE WHEN g=7 THEN NULL ELSE (g%2)::INTEGER END AS flag_b, "
        "CASE WHEN g=6 THEN NULL WHEN g=12 THEN '' ELSE '雪-' || g::VARCHAR END AS label_a, "
        "CASE WHEN g=12 THEN NULL ELSE 'other-' || g::VARCHAR END AS label_b, "
        "CASE WHEN g=9 THEN NULL ELSE 'dst-' || (g%4)::VARCHAR END AS destination "
        "FROM range(1,25) groups(g), LATERAL range(g+10) copies(i)"
    )
    queries = [
        "SELECT tenant,flag_a,flag_b,"
        f"CASE WHEN flag_a=0 AND flag_b=0 THEN {source} ELSE '' END AS category,"
        "destination,COUNT(*) AS n FROM events "
        f"WHERE tenant>={minimum} GROUP BY tenant,flag_a,flag_b,category,destination "
        f"ORDER BY n {direction} LIMIT 7 OFFSET {offset}"
        for source, minimum, direction, offset in [
            ("label_a", 1, "DESC", 2),
            ("label_b", 5, "ASC", 1),
            ("label_a", 8, "ASC", 0),
        ]
    ]
    expected = [setup.execute(sql).fetchall() for sql in queries]
    setup.close()
    with tqex.connect(database, mode=mode, device=device, read_only=True,
                      require_native=True, cpu_threads=4) as target:
        for graph in ("auto", "off", "auto"):
            target.execute(f"SET tqex_cuda_graph='{graph}'")
            for index in (0, 1, 2, 0):
                for _ in range(4):
                    assert target.execute(queries[index]).fetchall() == expected[index]
                status = target.status()
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
                assert status["aggregate_batch_cache_hit"]
                if graph == "auto":
                    assert status["cuda_graph_hit"]
                    assert status["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        # Replacing the dictionary owner must also replace the derived CASE
        # domain and decoder, even when the SQL returns to an earlier shape.
        for policy in ("off", "auto"):
            target.execute(f"SET tqex_string_dictionary_cache='{policy}'")
            for _ in range(4):
                assert target.execute(queries[0]).fetchall() == expected[0]
        assert target.status()["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("keys", ["bucket, label", "wide, day", "bucket, other"])
def test_raw_keys_dates_nulls_projection_and_changing_selection(tmp_path, mode, keys):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "raw-groups.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE events AS SELECT CAST(g AS INTEGER) bucket, CAST(100-g AS INTEGER) other, "
        "CAST(g * -100000000000000000 AS BIGINT) wide, "
        "CASE WHEN g = 7 THEN NULL ELSE DATE '2020-01-01' + CAST(g AS INTEGER) END AS day, "
        "CASE WHEN g = 5 THEN NULL ELSE '词组' || CAST(g AS VARCHAR) END AS label, "
        "g AS pick, TIMESTAMP '2020-01-01' + g * INTERVAL '1 minute' AS stamp "
        "FROM range(1,18) grp(g), LATERAL range(g + 10) input(i)"
    )
    # Group sizes are all different. Filtering whole groups preserves that
    # uniqueness, so the full SQL-to-tuples oracle is exact without tie allowances.
    queries = [
        f"SELECT {keys}, COUNT(*) c FROM events WHERE pick >= 1 GROUP BY {keys} ORDER BY c DESC LIMIT 5 OFFSET 2",
        f"SELECT {keys}, COUNT(*) c FROM events WHERE pick >= 8 GROUP BY {keys} ORDER BY c DESC LIMIT 5 OFFSET 2",
        f"SELECT COUNT(*) c, {keys} FROM events WHERE pick >= 1 GROUP BY {keys} ORDER BY c ASC LIMIT 6 OFFSET 1",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    derived = ("SELECT bucket, extract(minute FROM stamp) m, COUNT(*) c FROM events "
               "GROUP BY bucket, m ORDER BY c DESC LIMIT 5")
    expected_derived = setup.execute(derived).fetchall()
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                          cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index in (0, 1, 0, 2):
            for iteration in range(3):
                actual = target.execute(queries[index]).fetchall()
                assert actual == expected[index], json.dumps({"keys": keys, "index": index, "iteration": iteration,
                    "query": queries[index], "actual": actual, "expected": expected[index],
                    "status": target.status()}, default=str, ensure_ascii=False)
            status = target.status()
            detail = json.dumps({"keys": keys, "index": index, "iteration": iteration, "query": queries[index],
                                 "status": status}, default=str, ensure_ascii=False)
            assert status["cuda_graph_hit"], detail
            assert status["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY", detail
            assert status["aggregate_batch_cache_hit"]
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0
        target.execute("SET tqex_cuda_graph='off'")
        assert target.execute(queries[2]).fetchall() == expected[2]
        assert not target.status()["cuda_graph_hit"]
        target.execute("SET tqex_cuda_graph='auto'")
        assert target.execute(queries[2]).fetchall() == expected[2]
        assert target.status()["cuda_graph_hit"]
        # A derived key remains the existing native operator's responsibility.
        assert target.execute(derived).fetchall() == expected_derived
        assert target.status()["cuda_graph_reason"] != "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        assert target.status()["cpu_fallback_executions"] == 0
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_offset_10000_empty_selection_still_replays_full_input_groups(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "large-offset.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute("CREATE TABLE events AS SELECT i % 149 AS a, i // 149 AS b, "
                  "i % 2 AS f, i % 2 AS h FROM range(20001) input(i)")
    query = ("SELECT a,b,COUNT(*) c FROM events WHERE f=0 AND h=1 "
             "GROUP BY a,b ORDER BY c DESC LIMIT 10 OFFSET 10000")
    assert setup.execute(query).fetchall() == []
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                          cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for _ in range(3):
            assert target.execute(query).fetchall() == []
        assert target.status()["cuda_graph_hit"]
        assert target.status()["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        assert target.status()["native_physical_children"] == 0
        assert target.status()["cpu_fallback_executions"] == 0
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_two_existing_warmups_prepare_before_first_replay(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("real CUDA Graph capture required")
    database = tmp_path / "prewarm.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute("CREATE TABLE events AS SELECT CAST(g AS INTEGER) bucket, "
                  "'label' || CAST(g AS VARCHAR) AS label FROM range(1,8) grp(g), LATERAL range(g+3) t(i)")
    query = ("SELECT bucket,label,COUNT(*) c FROM events WHERE label <> '' "
             "GROUP BY bucket,label ORDER BY c DESC LIMIT 4")
    expected = setup.execute(query).fetchall()
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True,
                          cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        target.execute("SET tqex_string_dictionary_cache='required'")
        # Exactly the two existing benchmark warmups: dictionary publication,
        # then complete input admission plus index/capture. No extra execution.
        for _ in range(2):
            assert target.execute(query).fetchall() == expected
        warm = target.status()
        assert warm["cuda_graph_captured"], json.dumps(warm, default=str)
        assert not warm["cuda_graph_hit"]
        assert warm["cuda_graph_replay_count"] == 0
        assert warm["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_PREWARM"
        assert target.execute(query).fetchall() == expected
        replay = target.status()
        assert replay["aggregate_batch_cache_hit"]
        assert replay["cuda_graph_hit"] and replay["cuda_graph_captured"]
        assert replay["cuda_graph_replay_count"] == 1
        assert replay["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        assert replay["native_physical_children"] == 0
        assert replay["cpu_fallback_executions"] == 0
    finally:
        target.close()


def test_cold_prewarm_publishes_only_successful_temporary_cache():
    source = (Path(__file__).resolve().parents[2] /
              "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    method = source.split("void MaybePrewarmPreparedMultiCountWindow(", 1)[1].split(
        "void MaybePrepareGroupedTopNPipeline(", 1)[0]
    assert "shared_ptr<NativePreparedMultiCountWindowCache> prepared;" in method
    assert "*varchar_dictionary_ledger, prepared, reason" in method
    assert method.index("if (admitted)") < method.index("cached.prepared_multi_count_window = std::move(prepared)")
    assert "prepared_multi_count_window_enabled =" not in method


def test_filtered_resident_input_swap_defaults_on_and_fails_closed():
    root = Path(__file__).resolve().parents[2]
    source = (root / "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    header = (root / "duckdb_extension/src/include/tqex/execution/resident_batch.hpp").read_text()
    policy = source.split("bool FilteredResidentInputRequested()", 1)[1].split(
        "class TqexExecutionSourceState", 1)[0]
    # On unless a run opts out: an unset variable still requests the swap and
    # only the explicit disable spellings turn it off.
    assert "TQEX_FILTERED_RESIDENT_INPUT" in policy
    assert policy.index("if (!value || !*value) {") < \
        policy.index('std::strcmp(value, "0") == 0')
    assert 'std::strcmp(value, "off") == 0' in policy
    assert 'std::strcmp(value, "false") == 0' in policy
    assert "return true;\n}" in policy.split("return false;", 1)[1]
    # Only this plan's literal predicates over raw scan columns may be
    # materialized; every query-local producer is named and rejected.
    for rejection in ('"NOT_GROUPED_AGGREGATE"', '"CASE_KEY_PRODUCER"',
                      '"KEY_TRANSFORM_PRODUCER"', '"FUSED_EXPRESSION_PROGRAM"',
                      '"ROW_EXPRESSIONS"', '"STRING_PREDICATE"',
                      '"STRING_TRANSFORM"', '"NO_LITERAL_PREDICATE"'):
        assert rejection in policy
    assert "return nullptr;" in policy
    # The verdict is hoisted so an env-gated trace can name the first failing
    # term; the swap still fails closed on it and on the request/resident gates.
    admission = source.split("const char *dense_replay_rejection =", 1)[1].split(
        "filtered_resident_input_swap =", 1)[0]
    # The single COUNT window admits resident string predicates; the multi
    # family admits its fixed CASE/string producers through the same dense
    # predicate replay while still rejecting arbitrary row expressions.
    assert "FilteredResidentInputRejection(plan, true, false, false, false)" in admission
    assert "prepared_multi_count_window_shape.has_case_key" in admission
    assert "prepared_multi_count_window_shape.has_key_transforms" in admission
    assert "prepared_multi_count_window_shape.has_case_key)" in admission
    swap = source.split(
        "filtered_resident_input_swap = dense_family_enabled", 1)[1].split(
        ";", 1)[0]
    assert "FilteredResidentInputRequested()" in swap
    assert "dense_replay_rejection == nullptr" in swap
    assert "resident_cache_entry && resident_cache_entry->batches.size() == 1" in swap
    assert policy.index("bool allow_string_predicates") < \
        policy.index("if (!allow_string_predicates &&")
    # The resident entry is shared by every query that scans the same columns,
    # so the dense copy is keyed on the predicate and released when it differs.
    assert "string filtered_input_signature;" in header
    assert "bool filtered_input_closed = false;" in header
    signature = source.split("string FilteredResidentInputSignature(", 1)[1].split(
        "\n    }", 1)[0]
    assert "cached.resident_slots[source] < 0" in signature
    assert "NativeFilterPredicateSignature(plan, filter_slots)" in signature
    assert 'signature = "string-only";' in signature
    assert "filter.input_index >= cached.resident_slots.size()" in signature
    # The numeric signature misses resident string predicates, so the dense key
    # has to mix them in or two plans could share the wrong selection.
    assert "for (const auto &filter : plan.string_filters)" in signature
    clear = source.split("struct ResidentUngroupedCacheEntry {", 1)[1].split("string key;", 1)[0]
    assert "ReleaseFilteredResidentInput(item, backend.get());" in clear
    build = source.split("bool TryBuildFilteredResidentInput(", 1)[1].split(
        "void MaybePrewarmPreparedMultiDistinctWindow(", 1)[0]
    # Built at most once per predicate, and only the admitted program publishes
    # the dense batch. Anything else closes the swap for that predicate and
    # leaves the ordinary whole-morsel replay in place.
    assert build.index("const auto signature = FilteredResidentInputSignature(plan, cached);") < \
        build.index("if (cached.filtered_input_signature == signature) {")
    assert build.index("if (cached.filtered_input_signature == signature) {") < \
        build.index("ReleaseFilteredResidentInput(cached, plan.aggregate_backend.get());")
    assert "TryPreparePreparedMultiCountWindow(" in build
    assert "&resident_cache_entry->pinned_dictionaries," in build
    assert "&cached.string_case_category_cache, true)" in build
    # The single COUNT window can own the dense copy too, and only a family
    # whose program was admitted may publish it.
    assert "TryPreparePreparedCountWindow(" in build
    assert "prepared_count_window_shape, dense" in build
    assert "prepared, admission_reason, true)" in build
    assert "input->prepared_count_window = std::move(prepared);" in build
    assert build.index("if (!admitted)") < build.index("cached.filtered_input = std::move(input);")
    assert build.index("cached.filtered_input = std::move(input);") < build.index("published = true;")
    # Both families report a family-specific ready verdict after the signature
    # is stored, so a later replay reuses it instead of rebuilding.
    assert build.index("cached.filtered_input_signature = signature;") < \
        build.index('"PREPARED_MULTI_COUNT_FILTERED_INPUT_READY"')
    assert '"PREPARED_COUNT_FILTERED_INPUT_READY"' in build
    assert "cached.filtered_input_closed = true;" in build
    assert 'reused ? "MATERIALIZED" : "PREVIOUSLY_REJECTED"' in build
    assert "DestroyBatch(dense)" in build
    replay = source.split(
        "const auto dense_input = state.filtered_resident_input_swap &&", 1)[1].split(
        "if (state.prepared_avg_window_enabled) {", 1)[0]
    assert "state.TryBuildFilteredResidentInput(*native_plan, cached)" in replay
    assert "if (!dense_input) {" in replay
    assert "state.ReplayPreparedPredicates(*native_plan, cached);" in replay
    # The dense input reports as growth, never as a saving: the whole-morsel
    # program it replaces stays resident.
    resident = source.split("// Charge every byte this resident entry still holds", 1)[1].split(
        "state.hook_state_ref->RecordAggregateBatchCache(", 1)[0]
    assert "cache.reservation.Bytes()" in resident
    assert "if (cached.prepared_multi_count_window)" in resident
    assert "cached.prepared_multi_count_window->reservation.Bytes()" in resident
    assert "cached.filtered_input->reservation.Bytes()" in resident
    # The single COUNT window consumes the dense batch on the same terms.
    count_replay = source.split(
        "// The dense predicate selection replaces the whole-morsel", 1)[1].split(
        "state.grouped_window_executed = true;", 1)[0]
    assert "cached.filtered_input->prepared_count_window" in count_replay
    assert "cached.filtered_input->batch" in count_replay
    assert "cached.prepared_count_window->reservation.Bytes() +" in count_replay
