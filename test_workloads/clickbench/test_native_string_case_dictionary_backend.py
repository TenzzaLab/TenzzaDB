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
    / "native_aggregate_backend_string_case_dictionary_test.cpp"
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


def test_native_string_case_abi_v2_exports_dictionary_results_when_built():
    if not NATIVE_LIBRARY.is_file():
        pytest.skip("LibTorch native library has not been built")
    library = ctypes.CDLL(str(NATIVE_LIBRARY))
    library.tqex_string_case_c_api_version.restype = ctypes.c_uint32
    assert library.tqex_string_case_c_api_version() == 2
    for symbol in (
        "tqex_string_case_state_prepare_dictionary_result",
        "tqex_string_case_dictionary_result_apply_codes_batch",
        "tqex_string_case_dictionary_result_info",
        "tqex_string_case_dictionary_result_export_selected",
        "tqex_string_case_dictionary_selected_export_view",
        "tqex_string_case_dictionary_selected_export_destroy",
        "tqex_string_case_dictionary_result_destroy",
    ):
        assert hasattr(library, symbol)


def test_backend_wraps_dictionary_case_as_independent_optional_capability():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "bool string_case_dictionary_result = false;" in header
    assert "class NativeStringCaseDictionaryResult" in header
    assert "struct NativeStringCaseDictionaryInfo" in header
    assert "struct NativeStringCaseSelectedValues" in header
    for method in (
        "SupportsStringCaseDictionaryResult",
        "PrepareStringCaseDictionaryResult",
        "ApplyStringCaseDictionaryCodes",
        "ExportStringCaseDictionarySelected",
    ):
        assert method in header
        assert f"NativeAggregateBackend::{method}" in source

    loader = source.split("auto string_case_version =", 1)[1].split(
        "auto sort_version =", 1
    )[0]
    for symbol in (
        "tqex_string_case_state_prepare_dictionary_result",
        "tqex_string_case_dictionary_result_apply_codes_batch",
        "tqex_string_case_dictionary_result_info",
        "tqex_string_case_dictionary_result_export_selected",
        "tqex_string_case_dictionary_selected_export_view",
        "tqex_string_case_dictionary_selected_export_destroy",
        "tqex_string_case_dictionary_result_destroy",
    ):
        assert f'"{symbol}"' in loader
    assert 'missing_required("string CASE dictionary result")' in source
    assert "string_case_dictionary_result_features" in source
    assert "string_case_features" in source


def test_dictionary_case_wrapper_preserves_raii_lineage_and_selected_export():
    header = BACKEND_HEADER.read_text(encoding="utf-8")
    source = BACKEND_SOURCE.read_text(encoding="utf-8")
    smoke = BACKEND_SMOKE.read_text(encoding="utf-8")
    cmake = EXTENSION_CMAKE.read_text(encoding="utf-8")

    result_class = header.split(
        "class NativeStringCaseDictionaryResult {", 1
    )[1].split("class NativeStringCaseProgram", 1)[0]
    assert "shared_ptr<const NativeAggregateBackend> backend_anchor" in result_class
    assert "shared_ptr<NativeStringDictionaryProgram> source_dictionary" in result_class

    destructor = source.split(
        "NativeStringCaseDictionaryResult::~", 1
    )[1].split("NativeStringCaseDictionaryResult::Info", 1)[0]
    assert "destroy(result)" in destructor
    assert "backend module" in destructor

    prepare = source.split(
        "NativeAggregateBackend::PrepareStringCaseDictionaryResult", 1
    )[1].split("NativeAggregateBackend::ApplyStringCaseDictionaryCodes", 1)[0]
    assert "source_domain_id != source_domain.id" in prepare
    assert "TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION" in prepare
    assert "constant_dictionary_code != 0" in prepare
    assert "shared_from_this()" in prepare
    assert "std::move(source_dictionary)" in prepare

    selected = source.split(
        "NativeAggregateBackend::ExportStringCaseDictionarySelected", 1
    )[1].split("NativeAggregateBackend::CreateStringCase", 1)[0]
    assert "TQEX_STRING_CASE_DICTIONARY_SELECTED_MAX_ROWS" in selected
    assert "max_selected_string_bytes" in selected
    assert "string_case_dictionary_export_selected" in selected

    assert "tqex_native_string_case_dictionary_backend_test EXCLUDE_FROM_ALL" in cmake
    assert "requirements.string_case_dictionary_result = true" in smoke
    assert "retained_dictionary.expired()" in smoke
    assert "retained_backend.expired()" in smoke
    assert "ExportStringCaseDictionarySelected" in smoke


def test_case_selected_decode_reuses_bounded_base_export_without_row_cache():
    source = BACKEND_SOURCE.read_text(encoding="utf-8")
    selected = source.split("NativeAggregateBackend::ExportStringCaseDictionarySelected", 1)[1].split(
        "NativeAggregateBackend::CreateStringCase", 1)[0]
    assert "category_codes.size() <= TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS" in selected
    assert "max_selected_string_bytes <= NativeSelectedVarcharByteBudget::MAX_BYTES" in selected
    assert "source_domain.id != info.source_domain.id" in selected
    assert "info.derived_cardinality != source_domain.cardinality + 1" in selected
    assert "info.reused_source_domain ? code : code - 1" in selected
    assert selected.index("if (!valid) continue;") < selected.index("code - 1")
    assert "source_validity[row] = 1;" in selected
    assert "output.validity = std::move(output_validity);" in selected
    assert "*result.source_dictionary, source_codes, source_validity, max_selected_string_bytes" in selected
    # The complete existing CASE exporter remains after the bounded base path.
    assert selected.index("auto decoded = ExportSelectedStringDictionary(") < selected.index("if (export_fn(")
    smoke = BACKEND_SMOKE.read_text(encoding="utf-8")
    assert "int64_t(4096), int64_t(4097)" in smoke
    assert "null_dictionary.reset()" in smoke
    assert "std::numeric_limits<int32_t>::min()" in smoke
