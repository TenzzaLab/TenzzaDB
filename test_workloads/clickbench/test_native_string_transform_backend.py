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
    / "native_aggregate_backend_string_transform_dictionary_test.cpp"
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


def test_native_string_transform_abi_v4_exports_dictionary_results_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    library.tqex_string_transform_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_string_transform_c_api_version() == 4
    assert hasattr(
        library, "tqex_string_transform_state_evaluate_dictionary_batch"
    )
    for symbol in (
        "tqex_string_transform_state_prepare_dictionary_result",
        "tqex_string_transform_dictionary_result_apply_codes_batch",
        "tqex_string_transform_dictionary_result_apply_source_lengths_batch",
        "tqex_string_transform_dictionary_result_info",
        "tqex_string_transform_dictionary_result_export_selected",
        "tqex_string_transform_dictionary_selected_export_view",
        "tqex_string_transform_dictionary_selected_export_destroy",
        "tqex_string_transform_dictionary_result_destroy",
    ):
        assert hasattr(library, symbol)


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
    assert "string_transform_dictionary_lut_features" in source
    assert "string_dictionary_features" in source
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


def test_backend_wraps_abi_v4_dictionary_result_as_independent_capability():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "bool string_transform_dictionary_result = false;" in header
    assert "class NativeStringTransformDictionaryResult" in header
    assert "struct NativeStringTransformDictionaryInfo" in header
    assert "struct NativeStringTransformSelectedValues" in header
    for method in (
        "SupportsStringTransformDictionaryResult",
        "PrepareStringTransformDictionaryResult",
        "ApplyStringTransformDictionaryCodes",
        "ApplyStringTransformDictionarySourceLengths",
        "ExportStringTransformDictionarySelected",
    ):
        assert method in header
        assert f"NativeAggregateBackend::{method}" in source

    loader = source.split("auto string_transform_version =", 1)[1].split(
        "auto string_case_version =", 1
    )[0]
    for symbol in (
        "tqex_string_transform_state_prepare_dictionary_result",
        "tqex_string_transform_dictionary_result_apply_codes_batch",
        "tqex_string_transform_dictionary_result_apply_source_lengths_batch",
        "tqex_string_transform_dictionary_result_info",
        "tqex_string_transform_dictionary_result_export_selected",
        "tqex_string_transform_dictionary_selected_export_view",
        "tqex_string_transform_dictionary_selected_export_destroy",
        "tqex_string_transform_dictionary_result_destroy",
    ):
        assert f'"{symbol}"' in loader
    assert 'missing_required("string transform dictionary result")' in source
    assert "string_transform_dictionary_result_features" in source
    assert "string_transform_features" in source
    assert "string_dictionary_features" in source


def test_dictionary_result_wrapper_preserves_raii_lineage_and_selected_only_export():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")
    smoke = BACKEND_SMOKE.read_text(encoding="utf-8")
    cmake = EXTENSION_CMAKE.read_text(encoding="utf-8")

    result_class = header.split(
        "class NativeStringTransformDictionaryResult {", 1
    )[1].split("class NativeStringCaseProgram", 1)[0]
    assert "shared_ptr<const NativeAggregateBackend> backend_anchor" in result_class
    assert "shared_ptr<NativeStringDictionaryProgram> source_dictionary" in result_class

    destructor = source.split(
        "NativeStringTransformDictionaryResult::~", 1
    )[1].split("NativeStringTransformDictionaryResult::Info", 1)[0]
    assert "destroy(result)" in destructor
    assert "backend module" in destructor

    prepare = source.split(
        "NativeAggregateBackend::PrepareStringTransformDictionaryResult", 1
    )[1].split("NativeAggregateBackend::ApplyStringTransformDictionaryCodes", 1)[0]
    assert "source_domain_id != source_domain.id" in prepare
    assert "TQEX_STRING_TRANSFORM_DICTIONARY_LINEAGE_VERSION" in prepare
    assert "shared_from_this()" in prepare
    assert "std::move(source_dictionary)" in prepare

    selected = source.split(
        "NativeAggregateBackend::ExportStringTransformDictionarySelected", 1
    )[1].split("NativeAggregateBackend::CreateStringCase", 1)[0]
    assert "TQEX_STRING_TRANSFORM_DICTIONARY_SELECTED_MAX_ROWS" in selected
    assert "max_selected_string_bytes" in selected
    assert "string_transform_dictionary_export_selected" in selected
    assert "copy_categories" not in selected

    assert (
        "tqex_native_string_transform_dictionary_backend_test EXCLUDE_FROM_ALL"
        in cmake
    )
    assert "requirements.string_transform_dictionary_result = true" in smoke
    assert "retained_dictionary.expired()" in smoke
    assert "retained_backend.expired()" in smoke
    assert "ExportStringTransformDictionarySelected" in smoke
