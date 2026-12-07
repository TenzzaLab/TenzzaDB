from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HEADER = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "include"
    / "tqex"
    / "native_aggregate_backend.hpp"
)
SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "native_aggregate_backend.cpp"
)
CMAKE = PROJECT_ROOT / "duckdb_extension" / "CMakeLists.txt"
SMOKE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "test"
    / "native_aggregate_backend_grouped_topn_pipeline_test.cpp"
)


def test_backend_exposes_optional_grouped_topn_pipeline_requirement():
    header = HEADER.read_text(encoding="utf-8")
    source = SOURCE.read_text(encoding="utf-8")
    assert '#include "tqex_grouped_topn_pipeline_c_api.h"' in header
    assert "bool grouped_topn_pipeline = false;" in header
    assert "add(requirements.grouped_topn_pipeline);" in source
    assert "requirements.grouped_topn_pipeline = true;" in source

    symbols = (
        "tqex_grouped_topn_pipeline_c_api_version",
        "tqex_grouped_topn_pipeline_backend_available",
        "tqex_grouped_topn_pipeline_state_create",
        "tqex_grouped_topn_pipeline_state_prepare_batch",
        "tqex_grouped_topn_pipeline_state_capture",
        "tqex_grouped_topn_pipeline_state_replay",
        "tqex_grouped_topn_pipeline_state_export",
        "tqex_grouped_topn_pipeline_state_metrics",
        "tqex_grouped_topn_pipeline_state_destroy",
    )
    loader = source.split("auto grouped_topn_pipeline_version", 1)[1].split(
        "auto grouped_string_min_version", 1
    )[0]
    for symbol in symbols:
        assert symbol in loader
    assert loader.count("requirements.grouped_topn_pipeline") == len(symbols)


def test_program_raii_pins_backend_until_native_state_destroy_finishes():
    header = HEADER.read_text(encoding="utf-8")
    source = SOURCE.read_text(encoding="utf-8")
    program = header.split("class NativeGroupedTopNPipelineProgram {", 1)[1].split(
        "class NativeGroupedDistinctOnceResult", 1
    )[0]
    assert "shared_ptr<const NativeAggregateBackend> backend_anchor;" in program
    assert "enable_shared_from_this<NativeAggregateBackend>" in header
    destructor = source.split(
        "NativeGroupedTopNPipelineProgram::~NativeGroupedTopNPipelineProgram()", 1
    )[1].split("NativeGroupedDistinctOnceResult::", 1)[0]
    assert "destroy(state);" in destructor
    assert "backend_anchor" in destructor
    create = source.split(
        "NativeAggregateBackend::CreateGroupedTopNPipeline", 1
    )[1].split("NativeAggregateBackend::PrepareGroupedTopNPipeline", 1)[0]
    assert "shared_from_this()" in create


def test_wrapper_preserves_soft_capture_fallback_and_exports_fixed_window():
    header = HEADER.read_text(encoding="utf-8")
    source = SOURCE.read_text(encoding="utf-8")
    for method in (
        "CreateGroupedTopNPipeline",
        "PrepareGroupedTopNPipeline",
        "CaptureGroupedTopNPipeline",
        "ReplayGroupedTopNPipeline",
        "ExportGroupedTopNPipeline",
        "GroupedTopNPipelineMetrics",
    ):
        assert method in header
        assert method in source
    capture = source.split(
        "NativeAggregateBackend::CaptureGroupedTopNPipeline", 1
    )[1].split("NativeAggregateBackend::ReplayGroupedTopNPipeline", 1)[0]
    assert "captured=false" in capture
    assert "capture_fn(program.state" in capture
    export = source.split(
        "NativeAggregateBackend::ExportGroupedTopNPipeline", 1
    )[1].split("NativeAggregateBackend::CreateGroupedStringMin", 1)[0]
    assert "TQEX_GROUPED_TOPN_PIPELINE_MAX_LIMIT" in export
    assert "written != metrics.output_row_count" in export


def test_cpp_smoke_target_covers_cpu_cuda_and_teardown_order():
    cmake = CMAKE.read_text(encoding="utf-8")
    smoke = SMOKE.read_text(encoding="utf-8")
    assert "tqex_native_grouped_topn_pipeline_backend_test" in cmake
    assert "requirements.grouped_topn_pipeline = true;" in smoke
    assert "capture_metrics.captured == 1" in smoke
    assert "capture_metrics.capture_fallback == 1" in smoke
    assert "program.reset();\n    backend->DestroyBatch(batch);" in smoke
