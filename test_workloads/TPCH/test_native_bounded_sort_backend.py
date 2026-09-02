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
    / "native_aggregate_backend_row_topn_test.cpp"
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


def test_native_sort_abi_v7_exports_bounded_batch_sort_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    library.tqex_sort_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_sort_c_api_version() == 7
    assert hasattr(library, "tqex_sort_bounded_row_indices_batch")
    assert hasattr(library, "tqex_row_topn_state_bind_dictionary")


def test_backend_requires_and_wraps_bounded_batch_sort():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "BoundedSortRowIndicesBatchFunction" in header
    assert "BoundedSortRowIndicesBatch" in header
    assert "BoundedSortRowIndicesBatchFunction bounded_sort_row_indices_batch" in header
    assert '"tqex_sort_bounded_row_indices_batch"' in source
    assert "!bounded_sort_row_indices_batch" in source
    assert "bounded_sort_row_indices_batch_p" in source
    assert "NativeAggregateBackend::BoundedSortRowIndicesBatch" in source
    assert "TQEX native bounded resident sort failed: " in source
    assert "TQEX_SORT_C_API_VERSION" in source


def test_backend_wraps_optional_row_topn_dictionary_binding_with_raii():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "NativeRowTopNDictionaryBinding" in header
    assert "vector<NativeRowTopNDictionaryBinding> dictionary_bindings" in header
    assert "RowTopNBindDictionaryFunction" in header
    assert "SupportsRowTopNDictionaryBinding" in header
    assert "BindRowTopNDictionary" in header
    assert '"tqex_row_topn_state_bind_dictionary"' in source
    assert "NativeAggregateBackend::SupportsRowTopNDictionaryBinding" in source
    assert "NativeAggregateBackend::BindRowTopNDictionary" in source
    assert "row Top-N dictionary binding" in source
    assert "dictionary_bindings.push_back" in source
    assert "dictionary_bindings.pop_back" in source

    loader = source.split("auto sort_version =", 1)[1].split(
        "bool candidate_ok", 1
    )[0]
    assert "row_topn_bind_dictionary" in loader
    required = source.split(
        "if (candidate_ok && requirements.sort &&", 1
    )[1].split("if (candidate_ok && requirements.sort &&", 1)[0]
    assert "row_topn_bind_dictionary" not in required

    destructor = source.split(
        "NativeRowTopNProgram::~NativeRowTopNProgram", 1
    )[1].split("int32_t NativePersistentHashJoinProgram::JoinKind", 1)[0]
    assert "destroy(state)" in destructor
    assert "dictionary_bindings" not in destructor

    smoke = BACKEND_SMOKE.read_text(encoding="utf-8")
    cmake = EXTENSION_CMAKE.read_text(encoding="utf-8")
    assert "tqex_native_row_topn_backend_test EXCLUDE_FROM_ALL" in cmake
    assert "NativeAggregateBackend::Open" in smoke
    assert "SupportsRowTopNDictionaryBinding" in smoke
    assert "BindRowTopNDictionary" in smoke
    assert "FinalizeRowTopN" in smoke
    assert "retained.expired()" in smoke
