from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_HEADER = REPO_ROOT / "duckdb_extension/src/include/tqex/native_aggregate_backend.hpp"
BACKEND_SOURCE = REPO_ROOT / "duckdb_extension/src/tqex/native_aggregate_backend.cpp"
AGGREGATE_HEADER = REPO_ROOT / "native/include/tqex_aggregate_c_api.h"


def test_standard_aggregate_backend_requires_abi5_multi_update():
    aggregate_header = AGGREGATE_HEADER.read_text(encoding="utf-8")
    backend_header = BACKEND_HEADER.read_text(encoding="utf-8")
    backend_source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "#define TQEX_AGGREGATE_C_API_VERSION 5u" in aggregate_header
    assert "using UpdateManyBatchFunction = int32_t (*)" in backend_header
    assert "UpdateManyBatchFunction update_many_batch;" in backend_header
    assert '"tqex_aggregate_state_update_many_batch"' in backend_source
    assert "!update_many_batch" in backend_source
    assert "version() != TQEX_AGGREGATE_C_API_VERSION" in backend_source


def test_standard_aggregate_backend_exposes_checked_multi_update_wrapper():
    backend_header = BACKEND_HEADER.read_text(encoding="utf-8")
    backend_source = BACKEND_SOURCE.read_text(encoding="utf-8")

    assert "void UpdateManyFromBatch(" in backend_header
    assert "NativeAggregateBackend::UpdateManyFromBatch(" in backend_source
    assert (
        'RequireFeature(\n        update_many_batch, "aggregate", "resident multi-update")'
        in backend_source
    )
    assert "bindings.empty()" in backend_source
    assert "bindings.data()" in backend_source
    assert "TQEX native aggregate multi-update failed: " in backend_source
