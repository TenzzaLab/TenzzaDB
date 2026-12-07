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


def test_native_group_key_abi_v10_exports_bounded_unique_count_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    library.tqex_group_key_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_group_key_c_api_version() == 10
    for symbol in (
        "tqex_group_key_unique_count_create_batch",
        "tqex_group_key_unique_count_create_batch_proven_zero_based_domain",
        "tqex_group_key_unique_count_valid_group_count",
        "tqex_group_key_unique_count_has_null",
        "tqex_group_key_unique_count_null_count",
        "tqex_group_key_unique_count_export",
        "tqex_group_key_unique_count_export_ordered",
        "tqex_group_key_unique_count_export_ordered_window",
        "tqex_group_key_unique_count_destroy",
    ):
        assert hasattr(library, symbol)


def test_backend_requires_and_wraps_complete_unique_count_surface():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "class NativeGroupKeyUniqueCountProgram" in header
    assert "struct NativeGroupKeyUniqueCountView" in header
    for method in (
        "CreateGroupKeyUniqueCount",
        "CreateGroupKeyUniqueCountProvenZeroBasedDomain",
        "GroupKeyUniqueCountValidGroupCount",
        "GroupKeyUniqueCountHasNull",
        "GroupKeyUniqueCountNullCount",
        "ExportGroupKeyUniqueCount",
        "ExportOrderedGroupKeyUniqueCount",
    ):
        assert method in header
        assert f"NativeAggregateBackend::{method}" in source

    required_symbols = (
        "tqex_group_key_unique_count_create_batch",
        "tqex_group_key_unique_count_create_batch_proven_zero_based_domain",
        "tqex_group_key_unique_count_valid_group_count",
        "tqex_group_key_unique_count_has_null",
        "tqex_group_key_unique_count_null_count",
        "tqex_group_key_unique_count_export",
        "tqex_group_key_unique_count_export_ordered",
        "tqex_group_key_unique_count_export_ordered_window",
        "tqex_group_key_unique_count_destroy",
    )
    for symbol in required_symbols:
        assert f'"{symbol}"' in source

    assert "NativeGroupKeyUniqueCountProgram::~NativeGroupKeyUniqueCountProgram" in source
    loader = source.split(
        "auto group_key_unique_count_create_batch =", 1
    )[1].split("auto group_key_create =", 1)[0]
    assert loader.count("requirements.group_key") == len(required_symbols)
    for symbol in required_symbols:
        loaded_name = symbol.removeprefix("tqex_")
        assert f"!{loaded_name}" in source
    assert "group_key_unique_count_destroy_p" in source
    assert "TQEX native group key unique-count export failed: " in source
    assert "TQEX native ordered group key unique-count export failed: " in source
    assert (
        "TQEX native bounded ordered group key unique-count export failed: "
        in source
    )


def test_backend_ordered_unique_count_accepts_limit_and_offset():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    declaration = header.split(
        "NativeGroupKeyUniqueCountView ExportOrderedGroupKeyUniqueCount(", 1
    )[1].split(";", 1)[0]
    assert "int64_t limit" in declaration
    assert "int64_t offset" in declaration
    implementation = source.split(
        "NativeAggregateBackend::ExportOrderedGroupKeyUniqueCount(", 1
    )[1].split("shared_ptr<NativeGroupKeyProgram>", 1)[0]
    assert "group_key_unique_count_export_ordered_window" in implementation
    assert "view.keys.resize" in implementation
    assert "NumericCast<size_t>(limit)" in implementation
    assert "view.keys.resize(NumericCast<size_t>(rows_written))" in implementation
