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


def test_native_sort_abi_v7_exports_bounded_batch_sort_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    library.tqex_sort_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_sort_c_api_version() == 7
    assert hasattr(library, "tqex_sort_bounded_row_indices_batch")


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
