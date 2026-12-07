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
BACKEND_SMOKE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "test"
    / "native_aggregate_backend_count_window_test.cpp"
)
EXTENSION_CMAKE = PROJECT_ROOT / "duckdb_extension" / "CMakeLists.txt"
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


def test_native_count_window_abi_v1_symbols_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    library.tqex_numeric_pair_count_window_c_api_version.restype = ctypes.c_uint32
    library.tqex_temporal_count_once_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_numeric_pair_count_window_c_api_version() == 1
    assert library.tqex_temporal_count_once_c_api_version() == 1
    for symbol in (
        "tqex_numeric_pair_count_window_backend_available",
        "tqex_numeric_pair_count_window_export_ordered",
        "tqex_temporal_count_once_backend_available",
        "tqex_temporal_count_once_export_minute_ordered_window",
    ):
        assert hasattr(library, symbol)
    library.tqex_multi_key_count_once_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_multi_key_count_once_c_api_version() == 1
    for symbol in (
        "tqex_multi_key_count_once_backend_available",
        "tqex_multi_key_count_once_export_ordered",
    ):
        assert hasattr(library, symbol)


def test_backend_loads_count_windows_as_independent_optional_capabilities():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "bool numeric_pair_count_window = false;" in header
    assert "bool multi_key_count_once = false;" in header
    assert "bool temporal_count_once = false;" in header
    assert "struct NativeNumericPairCountWindowView" in header
    assert "struct NativeTemporalCountOnceView" in header
    assert "struct NativeMultiKeyCountOnceView" in header
    for method in (
        "ExportNumericPairCountWindow",
        "ExportTemporalCountOnceMinuteOrderedWindow",
        "ExportMultiKeyCountOnce",
    ):
        assert method in header
        assert f"NativeAggregateBackend::{method}" in source

    pair_loader = source.split(
        "auto numeric_pair_count_window_version =", 1
    )[1].split("auto temporal_count_once_version =", 1)[0]
    assert pair_loader.count("requirements.numeric_pair_count_window") == 3
    for symbol in (
        "tqex_numeric_pair_count_window_c_api_version",
        "tqex_numeric_pair_count_window_backend_available",
        "tqex_numeric_pair_count_window_export_ordered",
    ):
        assert f'"{symbol}"' in pair_loader

    temporal_loader = source.split("auto temporal_count_once_version =", 1)[1].split(
        "auto string_dictionary_version =", 1
    )[0]
    assert temporal_loader.count("requirements.temporal_count_once") == 3
    for symbol in (
        "tqex_temporal_count_once_c_api_version",
        "tqex_temporal_count_once_backend_available",
        "tqex_temporal_count_once_export_minute_ordered_window",
    ):
        assert f'"{symbol}"' in temporal_loader

    assert 'missing_required("numeric pair count window")' in source
    assert 'missing_required("temporal count-once")' in source


def test_count_window_wrappers_are_capacity_exact_and_fail_closed():
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    pair_wrapper = source.split(
        "NativeAggregateBackend::ExportNumericPairCountWindow", 1
    )[1].split(
        "NativeAggregateBackend::ExportTemporalCountOnceMinuteOrderedWindow", 1
    )[0]
    assert "NumericCast<idx_t>(spec.limit)" in pair_wrapper
    assert "rows_written < 0 || rows_written > spec.limit" in pair_wrapper
    assert "view.key0_validity.resize" in pair_wrapper
    assert "view.key1_validity.resize" in pair_wrapper
    assert "TQEX numeric pair count window export failed: " in pair_wrapper

    temporal_wrapper = source.split(
        "NativeAggregateBackend::ExportTemporalCountOnceMinuteOrderedWindow", 1
    )[1].split("shared_ptr<NativeGroupedDictionaryDistinctOnceResult>", 1)[0]
    assert "NumericCast<idx_t>(limit)" in temporal_wrapper
    assert "rows_written < 0 || rows_written > limit" in temporal_wrapper
    assert "view.minute_buckets.resize" in temporal_wrapper
    assert "view.key_validity.resize" in temporal_wrapper
    assert "TQEX temporal count-once export failed: " in temporal_wrapper


def test_combined_count_window_cpp_smoke_is_wired_for_cpu_and_cuda():
    smoke = BACKEND_SMOKE.read_text(encoding="utf-8")
    cmake = EXTENSION_CMAKE.read_text(encoding="utf-8")

    assert "requirements.numeric_pair_count_window = true" in smoke
    assert "requirements.multi_key_count_once = true" in smoke
    assert "requirements.temporal_count_once = true" in smoke
    assert "std::numeric_limits<int64_t>::min()" in smoke
    assert "TIMESTAMP_INFINITY" in smoke
    assert "ExportNumericPairCountWindow" in smoke
    assert "ExportMultiKeyCountOnce" in smoke
    assert "ExportTemporalCountOnceMinuteOrderedWindow" in smoke
    assert "tqex_native_count_window_backend_test EXCLUDE_FROM_ALL" in cmake
