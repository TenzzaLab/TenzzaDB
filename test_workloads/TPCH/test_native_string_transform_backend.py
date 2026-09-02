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


def test_native_string_transform_abi_v3_exports_dictionary_evaluation_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    library.tqex_string_transform_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_string_transform_c_api_version() == 4
    assert hasattr(
        library, "tqex_string_transform_state_evaluate_dictionary_batch"
    )


def test_backend_wraps_dictionary_string_transform_fail_closed():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "NativeStringTransformEvaluationResult" in header
    assert "EvaluateStringTransformDictionaryBatch" in header
    assert "StringTransformEvaluateDictionaryBatchFunction" in header
    assert "string_transform_evaluate_dictionary_batch" in header
    assert (
        '"tqex_string_transform_state_evaluate_dictionary_batch"' in source
    )
    assert "requirements.string_transform &&" in source
    assert "requirements.string_dictionary" in source
    assert 'missing_required("string dictionary transform LUT")' in source
    assert "TQEX_STRING_TRANSFORM_C_API_VERSION" in source
    assert "TQEX_STRING_DICTIONARY_C_API_VERSION" in source

    wrapper = source.split(
        "NativeAggregateBackend::EvaluateStringTransformDictionaryBatch", 1
    )[1].split("NativeAggregateBackend::CreateStringCase", 1)[0]
    assert "StringDictionaryDomainInfo(dictionary)" in wrapper
    assert "max_transform_lut_cache_bytes < 0" in wrapper
    assert "used_dictionary_lut != 0 && used_dictionary_lut != 1" in wrapper
    assert "column_count_after != column_count_before + 1" in wrapper
    assert "TQEX native string dictionary transform evaluation failed: " in wrapper
    assert "result.used_dictionary_lut = used_dictionary_lut != 0" in wrapper
