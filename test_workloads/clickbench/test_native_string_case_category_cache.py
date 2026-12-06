"""Structural contracts complement the standalone CPU/CUDA category-cache test."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_case_category_cache_pins_registry_and_returns_aliasing_owner():
    header = (ROOT / "duckdb_extension/src/include/tqex/execution/string_case_category_cache.hpp").read_text()
    source = (ROOT / "duckdb_extension/src/tqex/execution/string_case_category_cache.cpp").read_text()
    assert header.index("ResidentVarcharDictionaryHandle source_handle;") < header.index("ResidentCacheReservation reservation;")
    assert header.index("ResidentCacheReservation reservation;") < header.index("shared_ptr<NativeStringCaseDictionaryResult> prepared;")
    assert "shared_ptr<NativeStringCaseDictionaryResult>(cache, cache->prepared.get())" in source
    assert "a.Key() == b.Key()" in source
    assert "a.Program().get() == b.Program().get()" in source
    assert "reinterpret_cast<uintptr_t>(backend.get())" in source
    assert "CASE_CATEGORY_SOURCE_NOT_PINNED" in source
    assert "ApplyStringCaseDictionaryCodes" not in source
    assert "NativeExactCodeDomain" not in header


def test_case_category_prepare_peak_and_retained_payload_are_separate():
    source = (ROOT / "duckdb_extension/src/tqex/execution/string_case_category_cache.cpp").read_text()
    assert "const auto retained_limit =" in source
    assert "const auto temporary_bytes =" in source
    assert "static_cast<__int128>(retained_limit) + temporary_bytes" in source
    assert 'batch, source_slot, "", retained_limit)' in source
    assert source.index("ledger.TryReserve(") < source.index("backend->PrepareStringCaseDictionaryResult(")
    assert "if (owned == 0)" in source
    assert "lease.Reset();" in source
    assert "lease.Shrink(NumericCast<idx_t>(owned))" in source
    assert "lease.Commit()" in source
    assert "catch (" not in source


def test_case_program_device_is_validated_before_hit_or_miss():
    source = (ROOT / "duckdb_extension/src/tqex/execution/string_case_category_cache.cpp").read_text()
    header = (ROOT / "duckdb_extension/src/include/tqex/native_aggregate_backend.hpp").read_text()
    case_program = header.split("class NativeStringCaseProgram {", 1)[1].split("class NativeStringDistinctProgram", 1)[0]
    assert "int32_t DeviceIndex() const { return device_index; }" in case_program
    check = source.index("case_program.DeviceIndex() != backend->DeviceIndex()")
    assert check < source.index("if (cache && cache->signature == signature")
    assert check < source.index("ledger.TryReserve(")
    assert "CASE_CATEGORY_PROGRAM_DEVICE_MISMATCH" in source
