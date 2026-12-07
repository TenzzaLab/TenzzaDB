from pathlib import Path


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


def test_temporal_minute_count_admission_is_query_agnostic_and_optional():
    header = PLAN_HEADER.read_text(encoding="utf-8")
    source = PLAN_SOURCE.read_text(encoding="utf-8")

    assert "struct NativeTemporalMinuteCountShape" in header
    assert "bool temporal_minute_count_capable = false;" in header
    helper = source.split(
        "bool TryGetNativeTemporalMinuteCountShape", 1
    )[1].split("NativeAggregateBackendRequirements BackendRequirementsForPlan", 1)[0]
    for contract in (
        "plan.grouped_keys.size() != 1",
        "TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE",
        "TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR",
        "TQEX_TEMPORAL_COUNT_ONCE_MAX_LIMIT",
        "TQEX_TEMPORAL_COUNT_ONCE_MAX_OFFSET",
        "TQEX_TEMPORAL_COUNT_ONCE_MAX_INPUT_ROWS",
        "GROUP_KEY_NOT_DIRECT_TIMESTAMP_TRUNC",
    ):
        assert contract in helper
    for forbidden in ('"Q43"', '"EventTime"', '"PageViews"', '"CounterID"'):
        assert forbidden not in helper

    prepare = source.split("const auto backend_requirements =", 1)[1].split(
        "if (!plan.aggregate_backend)", 1
    )[0]
    assert "device_requirements.temporal_count_once" in prepare
    assert "temporal_minute_candidate && device_index >= 0" in prepare
    assert "device_requirements.temporal_count_once = false" in prepare
    assert "plan.temporal_minute_count_capable = temporal_minute_capable" in prepare


def test_temporal_minute_count_uses_strict_snapshot_safe_warm_replay():
    source = PHYSICAL_SOURCE.read_text(encoding="utf-8")
    qualification = source.split(
        "TemporalMinuteCountQualification QualifyTemporalMinuteCount", 1
    )[1].split("string UngroupedResidentCacheKey", 1)[0]
    assert "context.transaction.IsAutoCommit()" in qualification
    assert "GetAttached().IsReadOnly()" in qualification
    assert "GetCatalogVersion(context).IsValid()" in qualification
    assert "GetStorage().IsRoot()" in qualification
    assert "TQEX_TEMPORAL_COUNT_ONCE_MAX_INPUT_ROWS" in qualification

    cache_gate = source.split("bool CanUseGroupedResidentCache", 1)[1].split(
        "bool PlanRequiresStringColumns", 1
    )[0]
    assert "plan.temporal_minute_count_capable" in cache_gate
    assert "TryGetNativeTemporalMinuteCountShape" in cache_gate
    assert "!plan.expression_instructions.empty() && !temporal_minute_cache" in cache_gate

    replay = source.split(
        "} else if (\n                        state.grouped_temporal_minute_count_enabled)",
        1,
    )[1].split("} else {", 1)[0]
    assert "resident_cache_entry->batches.size() != 1" in replay
    assert "TruncateBatchColumns" in replay
    assert "ResetBatchSelection" in replay
    assert "ApplyPreparedFiltersOnly" in replay
    assert "ExportTemporalCountOnceMinuteOrderedWindow" in replay
    assert "cached.resident_slots[timestamp_source]" in replay

    output = source.split(
        "Value GroupedTemporalMinuteCountOutputValue", 1
    )[1].split("Value GroupedUniqueCountOutputValue", 1)[0]
    assert "Value::TIMESTAMP" in output
    assert "Value(LogicalType::TIMESTAMP)" in output
    assert "Value::BIGINT" in output
