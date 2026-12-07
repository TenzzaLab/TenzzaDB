import os
import sys
from pathlib import Path

import duckdb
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
PLAN_SOURCE = (
    PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
)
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
LIBTORCH_PATH = (
    PROJECT_ROOT
    / "native"
    / "build"
    / (
        "tqex_libtorch.dll"
        if sys.platform == "win32"
        else "libtqex_libtorch.dylib"
        if sys.platform == "darwin"
        else "libtqex_libtorch.so"
    )
)
CLICKBENCH_1M_PATH = (
    PROJECT_ROOT
    / "test_workloads"
    / "clickbench"
    / "generate_data"
    / "clickbench-small-1000000.duckdb"
)
Q13 = (
    "SELECT SearchPhrase, COUNT(*) AS c FROM hits "
    "WHERE SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY c DESC LIMIT 10"
)


def test_dictionary_count_once_admission_is_shape_based_and_bounded():
    header = PLAN_HEADER.read_text(encoding="utf-8")
    source = PLAN_SOURCE.read_text(encoding="utf-8")

    assert "bool selected_decode_only = false;" in header
    assert "bool grouped_dictionary_count_once_eligible = false;" in header
    helper = source.split("bool CanUseGroupedDictionaryCountOncePlan(", 1)[1].split(
        "void ConfigureVarcharDictionaryRawRequirements", 1
    )[0]
    assert "query_id" not in helper
    assert "NativePlanKind::GROUPED_AGGREGATE_SCAN" in helper
    assert "TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR" in helper
    assert "LogicalTypeId::VARCHAR" in helper
    assert "grouped_order_sources[0] != aggregate_source" in helper
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS" in helper
    assert "GetTotalRows()" in helper
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT" in helper
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET" in helper

    configure = source.split(
        "void ConfigureVarcharDictionaryRawRequirements", 1
    )[1].split("bool TryMapLinearAggregateScalarType", 1)[0]
    assert "grouped_dictionary_count_once_eligible" in configure
    assert "selected_decode_only" in configure
    assert "request.requires_raw_varchar = !request.selected_decode_only" in configure

    requirements = source.split("BackendRequirementsForPlan", 1)[1].split(
        "TqexSupportDecision PrepareTqexPlan", 1
    )[0]
    assert "requirements.dictionary_count_once" in requirements
    assert "plan.grouped_dictionary_count_once_eligible" in requirements
    # Cold dictionary construction keeps the pre-existing grouped surfaces.
    assert "requirements.grouped_aggregate" in requirements
    assert "requirements.group_key" in requirements
    assert "requirements.sort" in requirements


def test_dictionary_count_once_physical_path_is_warm_only_and_single_morsel():
    source = PHYSICAL_SOURCE.read_text(encoding="utf-8")

    assert "grouped_dictionary_count_once_enabled" in source
    assert "grouped_dictionary_count_once_consumed" in source
    assert "WarmVarcharDictionaryRequest" in source
    fast_path = source.split(
        "if (state.grouped_dictionary_count_once_enabled)", 1
    )[1].split("if (state.grouped_distinct_once_enabled)", 1)[0]
    assert "grouped_dictionary_count_once_consumed" in fast_path
    assert "ExportDictionaryCountOnceOrderedWindow" in fast_path
    assert "native grouped dictionary count-once scan exceeded one resident morsel" in fast_path
    assert "EncodeGroupKeyBatch" not in fast_path
    assert "UpdateGrouped" not in fast_path
    assert "dictionary_full_range_cache_backed" in fast_path
    assert "!dictionary_live_reservations.empty()" in fast_path
    assert "AdoptResidentBatch" in fast_path

    cache_gate = source.split(
        "bool CanUseResidentCacheForCurrentDictionaries", 1
    )[1].split("vector<ResidentVarcharDictionaryHandle>", 1)[0]
    assert "plan.grouped_dictionary_count_once_eligible" in cache_gate
    assert "!varchar_dictionary_hit_mode" in cache_gate
    assert "runtime->request.selected_decode_only" in cache_gate
    assert "runtime->request.requires_raw_varchar" in cache_gate

    replay = source.split(
        "native grouped resident replay shape is invalid", 1
    )[1].split("auto &local_state", 1)[0]
    assert "!native_plan->varchar_dictionary_requests.empty()" in replay
    assert "TruncateBatchColumns" in replay
    assert "ResetBatchSelection" in replay
    assert "PrepareVarcharDictionaryBatch" in replay
    assert "ExportDictionaryCountOnceOrderedWindow" in replay

    finalize = source.split(
        "state.grouped_dictionary_count_once_keys =", 1
    )[1].split("state.grouped_prepared = true", 1)[0]
    assert "ExportSelectedStringDictionary" in finalize
    assert "dictionary_codes" in finalize
    assert "key_validity" in finalize


@pytest.mark.skipif(
    not EXTENSION_PATH.is_file()
    or not LIBTORCH_PATH.is_file()
    or not CLICKBENCH_1M_PATH.is_file(),
    reason="ClickBench 1M native artifacts are unavailable",
)
def test_clickbench_q13_cold_then_warm_is_exact_childless_and_zero_fallback():
    previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
    target = duckdb.connect(
        str(CLICKBENCH_1M_PATH),
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "6GB",
            "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
        },
    )
    oracle = duckdb.connect(
        str(CLICKBENCH_1M_PATH),
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "6GB",
            "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
        },
    )
    try:
        extension = str(EXTENSION_PATH).replace("'", "''")
        target.execute(f"LOAD '{extension}'")
        target.execute("SET tqex_execution_mode='tqex-hybrid'")
        target.execute("SET tqex_device='cpu'")
        target.execute("SET tqex_required=true")
        target.execute("SET tqex_string_dictionary_cache='auto'")
        expected = oracle.execute(Q13).fetchall()
        for _ in range(2):
            before_row = target.execute("SELECT * FROM tqex_hook_status()").fetchone()
            before = dict(zip([item[0] for item in target.description], before_row))
            actual = target.execute(Q13).fetchall()
            status_row = target.execute("SELECT * FROM tqex_hook_status()").fetchone()
            status = dict(zip([item[0] for item in target.description], status_row))
            assert actual == expected
            assert status["selected_engine"] == "tqex"
            assert status["support_code"] == "SUPPORTED"
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == before[
                "cpu_fallback_executions"
            ]
    finally:
        oracle.close()
        target.close()
        if previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = previous_library
