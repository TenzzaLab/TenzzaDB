import os
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLAN_HEADER = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "include"
    / "tqex"
    / "native_plan.hpp"
)
PLAN_SOURCE = PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
PHYSICAL_SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "physical_tqex_execution.cpp"
)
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
CLICKBENCH_1M_PATH = (
    PROJECT_ROOT
    / "test_workloads"
    / "clickbench"
    / "generate_data"
    / "clickbench-small-1000000.duckdb"
)


def test_dictionary_distinct_once_admission_is_shape_based_and_bounded():
    header = PLAN_HEADER.read_text(encoding="utf-8")
    source = PLAN_SOURCE.read_text(encoding="utf-8")

    assert "bool grouped_dictionary_distinct_once_eligible = false;" in header
    helper = source.split(
        "bool CanUseGroupedDictionaryDistinctOncePlan(", 1
    )[1].split("void ConfigureVarcharDictionaryRawRequirements", 1)[0]
    assert "query_id" not in helper
    assert "NativePlanKind::GROUPED_AGGREGATE_SCAN" in helper
    assert "TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT" in helper
    assert "TQEX_GROUPED_AGGREGATE_SCALAR_INT32" in helper
    assert "TQEX_GROUPED_AGGREGATE_SCALAR_INT64" in helper
    assert "LogicalTypeId::VARCHAR" in helper
    assert "grouped_order_sources[0] != aggregate_source" in helper
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS" in helper
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT" in helper
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET" in helper

    configure = source.split(
        "void ConfigureVarcharDictionaryRawRequirements", 1
    )[1].split("bool TryMapLinearAggregateScalarType", 1)[0]
    assert "grouped_dictionary_count_once_eligible" in configure
    assert "grouped_dictionary_distinct_once_eligible" in configure
    assert "request.selected_decode_only" in configure
    assert "request.requires_raw_varchar = !request.selected_decode_only" in configure

    requirements = source.split("BackendRequirementsForPlan", 1)[1].split(
        "TqexSupportDecision PrepareTqexPlan", 1
    )[0]
    assert "requirements.grouped_dictionary_distinct_once" in requirements
    assert "plan.grouped_dictionary_distinct_once_eligible" in requirements
    # A cold dictionary still executes the complete generic exact pipeline.
    for surface in (
        "requirements.grouped_aggregate",
        "requirements.group_key",
        "requirements.string_group_key",
        "requirements.sort",
        "requirements.string_dictionary",
    ):
        assert surface in requirements


def test_dictionary_distinct_once_physical_path_is_warm_only_and_replayable():
    source = PHYSICAL_SOURCE.read_text(encoding="utf-8")

    for token in (
        "grouped_dictionary_distinct_once_enabled",
        "grouped_dictionary_distinct_once_result",
        "grouped_dictionary_distinct_once_rows",
        "grouped_dictionary_distinct_once_keys",
        "grouped_dictionary_distinct_once_output_end",
    ):
        assert token in source

    constructor = source.split(
        "const auto *warm_dictionary_count_request", 1
    )[1].split("grouped_filter_program = plan.filter_program", 1)[0]
    assert "WarmVarcharDictionaryRequest" in constructor
    assert "grouped_dictionary_distinct_once_eligible" in constructor
    assert "selected_decode_only" in constructor
    assert "requires_raw_varchar" in constructor

    fast_path = source.split(
        "if (state.grouped_dictionary_distinct_once_enabled)", 1
    )[1].split("if (state.grouped_distinct_once_enabled)", 1)[0]
    assert "CreateGroupedDictionaryDistinctOnce" in fast_path
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS" in fast_path
    assert "dictionary_full_range_cache_backed" in fast_path
    assert "!dictionary_live_reservations.empty()" in fast_path
    assert "AdoptResidentBatch" in fast_path
    assert "EncodeGroupKeyBatch" not in fast_path
    assert "UpdateGrouped" not in fast_path

    cache_gate = source.split(
        "bool CanUseResidentCacheForCurrentDictionaries", 1
    )[1].split("vector<ResidentVarcharDictionaryHandle>", 1)[0]
    assert "plan.grouped_dictionary_distinct_once_eligible" in cache_gate
    assert "!varchar_dictionary_hit_mode" in cache_gate
    assert "runtime->handle.Valid()" in cache_gate
    assert "runtime->request.selected_decode_only" in cache_gate
    assert "runtime->request.requires_raw_varchar" in cache_gate

    replay = source.split(
        "native grouped resident replay shape is invalid", 1
    )[1].split("auto &local_state", 1)[0]
    truncate = replay.index("TruncateBatchColumns")
    reset = replay.index("ResetBatchSelection")
    attach = replay.index("PrepareVarcharDictionaryBatch")
    create = replay.index("CreateGroupedDictionaryDistinctOnce")
    assert truncate < reset < attach < create

    finalize = source.split(
        "state.grouped_dictionary_distinct_once_rows =", 1
    )[1].split("state.grouped_prepared = true", 1)[0]
    assert "ExportGroupedDictionaryDistinctOnce" in finalize
    assert "ExportSelectedStringDictionary" in finalize
    assert "dictionary_codes" in finalize
    assert "key_validity" in finalize


@pytest.mark.skipif(
    not os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").startswith("cuda:"),
    reason="set TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:N for CUDA replay coverage",
)
def test_clickbench_q14_cuda_cold_build_warm_cache_and_third_replay():
    if not EXTENSION_PATH.is_file() or not LIBTORCH_PATH.is_file():
        pytest.skip("native extension artifacts are unavailable")
    if not CLICKBENCH_1M_PATH.is_file():
        pytest.skip("ClickBench 1M database is unavailable")
    program = r'''
import os
import sys
import duckdb
import tqex
from test_workloads.clickbench.info.sqls import sqls
from test_workloads.clickbench.verify_clickbench import validate_nondeterministic_result

database, extension, temp_directory = sys.argv[1:4]
qid = 14
oracle = duckdb.connect(database, read_only=True, config={
    "threads": "8", "memory_limit": "6GB", "temp_directory": temp_directory,
})
expected = oracle.execute(sqls[qid - 1]).fetchall()
oracle.close()
for mode in ("tqex-gpu", "tqex-hybrid"):
    connection = tqex.connect(
        database, mode=mode,
        device=os.environ["TQEX_TEST_DUCKDB_NATIVE_DEVICE"],
        require_native=True, cpu_threads=8, read_only=True,
        memory_limit="6GB", temp_directory=temp_directory,
        extension_path=extension,
    )
    connection.execute("SET tqex_string_dictionary_cache='auto'")
    connection.execute("PREPARE replay_query AS " + sqls[qid - 1])
    results = []
    statuses = []
    for _ in range(3):
        results.append(connection.execute("EXECUTE replay_query").fetchall())
        statuses.append(connection.status())
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    for result in results:
        valid, detail = validate_nondeterministic_result(
            qid, result, connection._connection, oracle_rows=expected
        )
        assert valid, (mode, detail)
    assert statuses[0]["lex_dictionary_cache_reason"] == "BUILT", statuses
    assert statuses[1]["lex_dictionary_cache_hit"], statuses
    assert statuses[1]["aggregate_batch_cache_bytes"] > 0, statuses
    assert not statuses[1]["aggregate_batch_cache_hit"], statuses
    assert statuses[2]["lex_dictionary_cache_hit"], statuses
    assert statuses[2]["aggregate_batch_cache_hit"], statuses
    assert statuses[2]["aggregate_batch_cache_bytes"] == statuses[1]["aggregate_batch_cache_bytes"], statuses
    for status in statuses:
        assert status["selected_engine"] == "tqex", status
        assert status["support_code"] == "SUPPORTED", status
        assert status["native_physical_children"] == 0, status
        assert status["cpu_fallback_executions"] == 0, status
    connection.close()
'''
    environment = os.environ.copy()
    environment["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            str(CLICKBENCH_1M_PATH),
            str(EXTENSION_PATH),
            str(PROJECT_ROOT / ".duckdb-tmp"),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
