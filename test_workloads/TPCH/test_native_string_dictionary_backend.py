import ctypes
import sys
from pathlib import Path

import pytest
import torch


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


def test_native_dictionary_abi_v1_is_exported_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    if not hasattr(library, "tqex_string_dictionary_c_api_version"):
        pytest.skip("Task 2 dictionary implementation has not been built")
    library.tqex_string_dictionary_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_string_dictionary_c_api_version() == 1
    library.tqex_string_dictionary_backend_available.argtypes = [
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_string_dictionary_backend_available.restype = ctypes.c_int32
    error = ctypes.create_string_buffer(256)
    assert library.tqex_string_dictionary_backend_available(-1, error, len(error)) == 1
    if torch.cuda.is_available():
        error = ctypes.create_string_buffer(256)
        assert library.tqex_string_dictionary_backend_available(0, error, len(error)) == 1
    for symbol in (
        "tqex_string_dictionary_backend_available",
        "tqex_string_dictionary_state_create_bounded",
        "tqex_string_dictionary_state_update_batch",
        "tqex_string_dictionary_state_finalize",
        "tqex_string_dictionary_state_attach_batch",
        "tqex_string_dictionary_state_estimate_live_payload",
        "tqex_string_dictionary_state_domain_info",
        "tqex_string_dictionary_state_export_selected",
        "tqex_string_dictionary_selected_export_view",
        "tqex_string_dictionary_selected_export_destroy",
        "tqex_string_dictionary_state_current_live_payload_bytes",
        "tqex_string_dictionary_state_peak_live_payload_bytes",
        "tqex_string_dictionary_state_destroy",
    ):
        assert hasattr(library, symbol)


def test_backend_conditionally_loads_the_complete_dictionary_surface():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert '#include "tqex_string_dictionary_c_api.h"' in header
    assert "bool string_dictionary = false;" in header
    assert "class NativeStringDictionaryProgram" in header
    assert "struct NativeStringDictionaryDomain" in header
    assert "struct NativeStringDictionaryMetrics" in header
    assert "struct NativeStringDictionaryAttachResult" in header
    assert "struct NativeStringDictionarySelectedValues" in header

    required_symbols = (
        "tqex_string_dictionary_c_api_version",
        "tqex_string_dictionary_backend_available",
        "tqex_string_dictionary_state_create_bounded",
        "tqex_string_dictionary_state_update_batch",
        "tqex_string_dictionary_state_finalize",
        "tqex_string_dictionary_state_attach_batch",
        "tqex_string_dictionary_state_estimate_live_payload",
        "tqex_string_dictionary_state_domain_info",
        "tqex_string_dictionary_state_export_selected",
        "tqex_string_dictionary_selected_export_view",
        "tqex_string_dictionary_selected_export_destroy",
        "tqex_string_dictionary_state_phase",
        "tqex_string_dictionary_state_device_index",
        "tqex_string_dictionary_state_row_count",
        "tqex_string_dictionary_state_category_count",
        "tqex_string_dictionary_state_current_string_bytes",
        "tqex_string_dictionary_state_current_live_payload_bytes",
        "tqex_string_dictionary_state_peak_live_payload_bytes",
        "tqex_string_dictionary_state_destroy",
    )
    for symbol in required_symbols:
        assert f'"{symbol}"' in source

    loader_start = source.index(
        "auto string_dictionary_version ="
    )
    loader_end = source.index(
        "auto grouped_version =", loader_start
    )
    loader = source[loader_start:loader_end]
    assert loader.count("requirements.string_dictionary") >= len(required_symbols)
    assert 'missing_required("VARCHAR dictionary")' in source
    assert "TQEX_STRING_DICTIONARY_C_API_VERSION" in source
    assert "string_dictionary_available(" in source


def test_backend_dictionary_wrappers_are_raii_bounded_and_fail_closed():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    for method in (
        "CreateStringDictionary",
        "UpdateStringDictionaryFromBatch",
        "FinalizeStringDictionary",
        "StringDictionaryDomainInfo",
        "AttachStringDictionaryToBatch",
        "EstimateStringDictionaryLivePayload",
        "ExportSelectedStringDictionary",
        "StringDictionaryMetrics",
    ):
        assert method in header
        assert f"NativeAggregateBackend::{method}" in source

    assert "NativeStringDictionaryProgram::~NativeStringDictionaryProgram" in source
    assert "string_dictionary_state_destroy" in source
    assert "NativeStringDictionarySelectedExportGuard" in source
    assert "string_dictionary_selected_export_destroy" in source
    assert "attached_payload_bytes" in source
    assert "materialized_payload_bytes" in header
    assert "TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1" in source
    assert "TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS" in source
    assert "NativeSelectedVarcharByteBudget::MAX_BYTES" in source
    assert "dictionary belongs to another backend device" in source
    assert "dictionary attach payload differs from the materialized INT32 codes" in source
    assert "VARCHAR dictionary" in source
