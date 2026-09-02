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


def test_numeric_pair_window_admission_is_query_agnostic_and_optional():
    header = PLAN_HEADER.read_text(encoding="utf-8")
    source = PLAN_SOURCE.read_text(encoding="utf-8")

    assert "struct NativeNumericPairCountWindowShape" in header
    assert "bool numeric_pair_count_window_capable = false;" in header
    helper = source.split(
        "bool TryGetNativeNumericPairCountWindowShape", 1
    )[1].split("NativeAggregateBackendRequirements BackendRequirementsForPlan", 1)[0]
    for contract in (
        "plan.grouped_keys.size() != 2",
        "TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR",
        "TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_LIMIT",
        "TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_OFFSET",
        "TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_ROWS",
        "GROUP_KEY_NOT_DIRECT_SCAN_COLUMN",
    ):
        assert contract in helper
    for forbidden in ('"Q41"', '"Q42"', '"URLHash"', '"WindowClientWidth"'):
        assert forbidden not in helper

    prepare = source.split("const auto backend_requirements =", 1)[1].split(
        "if (!plan.aggregate_backend)", 1
    )[0]
    assert "device_requirements.numeric_pair_count_window" in prepare
    assert "device_index >= 0" in prepare
    assert "device_requirements.numeric_pair_count_window = false" in prepare
    assert "plan.numeric_pair_count_window_capable = numeric_pair_capable" in prepare


def test_numeric_pair_window_uses_snapshot_stats_and_warm_resident_batch():
    source = PHYSICAL_SOURCE.read_text(encoding="utf-8")
    qualification = source.split(
        "NumericPairCountWindowQualification QualifyNumericPairCountWindow", 1
    )[1].split("string UngroupedResidentCacheKey", 1)[0]
    assert "context.transaction.IsAutoCommit()" in qualification
    assert "GetCatalogVersion(context).IsValid()" in qualification
    assert "GetTotalRows()" in qualification
    assert "ExactIntegralColumnDomain(" in qualification
    assert "result.spec.key_nullable[key]" in qualification

    replay = source.split(
        "if (state.grouped_numeric_pair_count_window_enabled)", 1
    )[1].split("} else {", 1)[0]
    assert "resident_cache_entry->batches.size() != 1" in replay
    assert "ResetBatchSelection" in replay
    assert "ApplyPreparedScalarPrograms" in replay
    assert "ExportNumericPairCountWindow" in replay
    assert "cached.resident_slots[source]" in replay

    output = source.split(
        "Value GroupedNumericPairCountWindowOutputValue", 1
    )[1].split("Value GroupedUniqueCountOutputValue", 1)[0]
    assert "GroupedKeyValue" in output
    assert "Value(type)" in output
    assert "Value::BIGINT" in output
