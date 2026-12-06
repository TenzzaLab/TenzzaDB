import ctypes
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_HEADER = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "include"
    / "tqex"
    / "native_aggregate_backend.hpp"
)
BACKEND_SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "native_aggregate_backend.cpp"
)
NATIVE_LIBRARY = (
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


def test_native_dictionary_oneshot_symbols_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    library.tqex_dictionary_count_once_c_api_version.restype = ctypes.c_uint32
    library.tqex_grouped_aggregate_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_dictionary_count_once_c_api_version() == 1
    assert library.tqex_grouped_aggregate_c_api_version() == 13
    for symbol in (
        "tqex_dictionary_count_once_backend_available",
        "tqex_dictionary_count_once_export_ordered_window",
        "tqex_grouped_dictionary_distinct_once_create_batch",
        "tqex_grouped_dictionary_distinct_once_row_count",
        "tqex_grouped_dictionary_distinct_once_export_count",
        "tqex_grouped_dictionary_distinct_once_destroy",
    ):
        assert hasattr(library, symbol)


def test_backend_loads_dictionary_oneshot_surfaces_only_when_required():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "bool dictionary_count_once = false;" in header
    assert "bool grouped_dictionary_distinct_once = false;" in header
    assert "struct NativeDictionaryGroupedCountView" in header
    assert "class NativeGroupedDictionaryDistinctOnceResult" in header
    for method in (
        "ExportDictionaryCountOnceOrderedWindow",
        "CreateGroupedDictionaryDistinctOnce",
        "GroupedDictionaryDistinctOnceRowCount",
        "ExportGroupedDictionaryDistinctOnce",
    ):
        assert method in header
        assert f"NativeAggregateBackend::{method}" in source

    standalone_loader = source.split(
        "auto dictionary_count_once_version =", 1
    )[1].split("auto string_dictionary_version =", 1)[0]
    assert standalone_loader.count("requirements.dictionary_count_once") == 3
    for symbol in (
        "tqex_dictionary_count_once_c_api_version",
        "tqex_dictionary_count_once_backend_available",
        "tqex_dictionary_count_once_export_ordered_window",
    ):
        assert f'"{symbol}"' in standalone_loader

    grouped_loader = source.split(
        "auto grouped_dictionary_distinct_once_create_batch =", 1
    )[1].split("auto grouped_destroy =", 1)[0]
    assert grouped_loader.count(
        "requirements.grouped_dictionary_distinct_once"
    ) == 4
    for symbol in (
        "tqex_grouped_dictionary_distinct_once_create_batch",
        "tqex_grouped_dictionary_distinct_once_row_count",
        "tqex_grouped_dictionary_distinct_once_export_count",
        "tqex_grouped_dictionary_distinct_once_destroy",
    ):
        assert f'"{symbol}"' in grouped_loader

    assert "requirements.grouped_aggregate ||" in source
    assert "requirements.grouped_dictionary_distinct_once" in source
    assert 'missing_required("dictionary count-once")' in source
    assert 'missing_required("grouped dictionary distinct-once")' in source


def test_backend_dictionary_oneshot_views_are_capacity_exact_and_fail_closed():
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    count_wrapper = source.split(
        "NativeAggregateBackend::ExportDictionaryCountOnceOrderedWindow", 1
    )[1].split(
        "NativeAggregateBackend::CreateGroupedDictionaryDistinctOnce", 1
    )[0]
    assert "NumericCast<idx_t>(limit)" in count_wrapper
    assert "NumericCast<idx_t>(rows_written)" in count_wrapper
    assert "TQEX dictionary count-once export failed: " in count_wrapper

    create_wrapper = source.split(
        "NativeAggregateBackend::CreateGroupedDictionaryDistinctOnce", 1
    )[1].split(
        "NativeAggregateBackend::GroupedDictionaryDistinctOnceRowCount", 1
    )[0]
    assert "TQEX grouped dictionary distinct-once creation failed: " in create_wrapper
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT" in create_wrapper
    assert "TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET" in create_wrapper

    export_wrapper = source.split(
        "NativeAggregateBackend::ExportGroupedDictionaryDistinctOnce", 1
    )[1].split("shared_ptr<NativeGroupKeyUniqueCountProgram>", 1)[0]
    assert "GroupedDictionaryDistinctOnceRowCount(result)" in export_wrapper
    assert "view.dictionary_codes.resize" in export_wrapper
    assert "rows_written != row_count" in export_wrapper
    assert "TQEX grouped dictionary distinct-once export failed: " in export_wrapper
