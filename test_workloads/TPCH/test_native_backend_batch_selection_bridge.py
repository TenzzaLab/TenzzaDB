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
LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
NATIVE_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBRARY_NAME


def test_batch_v4_provider_exports_bool_selection_intersection():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    assert hasattr(library, "tqex_batch_intersect_selection_bool_slot")
    library.tqex_batch_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_batch_c_api_version() == 4


def test_backend_bridge_requires_and_wraps_batch_v4_intersection():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "BatchIntersectSelectionBoolSlotFunction" in header
    assert "IntersectBatchSelectionBool" in header
    assert '"tqex_batch_intersect_selection_bool_slot"' in source
    assert "!batch_intersect_selection_bool_slot" in source
    assert "batch_intersect_selection_bool_slot_p" in source
    assert "NativeAggregateBackend::IntersectBatchSelectionBool" in source
    assert "batch belongs to another backend device" in source
    assert "intersect_fn(batch, bool_slot" in source
