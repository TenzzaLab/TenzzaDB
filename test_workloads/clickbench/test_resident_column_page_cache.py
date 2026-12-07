import subprocess
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_HEADER = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "include"
    / "tqex"
    / "resident_column_page_cache.hpp"
)
CACHE_SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "resident_column_page_cache.cpp"
)
HOOK_HEADER = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "include"
    / "tqex_optimizer_hook.hpp"
)
HOOK_SOURCE = (
    PROJECT_ROOT / "duckdb_extension" / "src" / "tqex_optimizer_hook.cpp"
)
EXECUTION_MODE_SOURCE = (
    PROJECT_ROOT / "duckdb_extension" / "src" / "tqex_execution_mode.cpp"
)
BUILD_ROOT = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
)
CACHE_TEST = BUILD_ROOT / "tqex_resident_column_page_cache_test"
CACHE_CXX23_TEST = BUILD_ROOT / "tqex_resident_column_page_cache_cxx23_test"


def test_column_page_registry_contract_is_typed_and_connection_scoped():
    header = CACHE_HEADER.read_text(encoding="utf-8")
    source = CACHE_SOURCE.read_text(encoding="utf-8")
    hook_header = HOOK_HEADER.read_text(encoding="utf-8")
    hook_source = HOOK_SOURCE.read_text(encoding="utf-8")

    for contract in (
        "TQEX_RESIDENT_COLUMN_PAGE_ROWS",
        "ResidentColumnPageSnapshot",
        "ResidentColumnPageManifestKey",
        "ResidentColumnPageManifest",
        "ResidentColumnPageDomainKey",
        "ResidentColumnPageKey",
        "ResidentColumnPagePayload",
        "ResidentColumnPageScanHandle",
        "ResidentColumnPageBuildLease",
        "ResidentColumnPageRegistry",
        "ResidentColumnPageCacheMetrics",
        "ResidentColumnPagePolicy",
        "ResidentColumnPageReason",
    ):
        assert contract in header
    for field in (
        "catalog_oid",
        "catalog_version",
        "table_oid",
        "table_timestamp",
        "storage_identity",
        "physical_column_path",
        "logical_type",
        "scalar_type",
        "device_index",
        "backend_instance",
        "backend_library",
        "page_abi_version",
        "page_ordinal",
    ):
        assert field in header
    assert "2ULL * 1024ULL * 1024ULL" in header
    assert "ResidentCacheClass::COLUMN_PAGE" in source
    assert "std::condition_variable" in source
    assert "entry.use_count() != 1" in source
    assert "GetOrCreateResidentColumnPageRegistry" in hook_header
    assert "resident_column_page_registry" in hook_header
    destructor = hook_source.split("TqexClientContextState::~", 1)[1].split(
        "void TqexClientContextState::QueryBegin", 1
    )[0]
    assert destructor.index("resident_column_page_registry->Clear()") < (
        destructor.index("ClearTqexResidentCache(this)")
    )
    assert destructor.index("resident_column_page_registry.reset()") < (
        destructor.index("resident_cache_ledger.reset()")
    )


def test_column_page_policy_and_status_contract_is_stable():
    header = CACHE_HEADER.read_text(encoding="utf-8")
    source = CACHE_SOURCE.read_text(encoding="utf-8")
    execution_mode = EXECUTION_MODE_SOURCE.read_text(encoding="utf-8")
    hook_header = HOOK_HEADER.read_text(encoding="utf-8")
    hook_source = HOOK_SOURCE.read_text(encoding="utf-8")

    for policy in ("OFF", "GPU", "ALL"):
        assert f"ResidentColumnPagePolicy::{policy}" in source
    assert "ParseResidentColumnPagePolicy" in header
    assert '"tqex_resident_column_cache"' in execution_mode
    assert 'LogicalType::VARCHAR, Value("gpu")' in execution_mode
    expected = (
        "column_page_cache_hit",
        "column_page_cache_reason",
        "column_page_cache_hits",
        "column_page_cache_misses",
        "column_page_cache_builds",
        "column_page_cache_admission_rejections",
        "column_page_cache_evictions",
        "column_page_cache_resident_bytes",
        "column_page_cache_query_bytes",
        "column_page_cache_peak_bytes",
        "column_page_cache_requested_peak_bytes",
        "column_page_cache_available_bytes",
        "column_page_cache_reserved_headroom_bytes",
        "column_page_cache_pages_requested",
        "column_page_cache_pages_hit",
        "column_page_cache_pages_built",
        "column_page_cache_columns_requested",
        "column_page_cache_columns_hit",
        "column_page_cache_policy",
    )
    for field in expected:
        assert field in hook_header
        assert f'"{field}"' in hook_source


@pytest.mark.parametrize("executable", [CACHE_TEST, CACHE_CXX23_TEST])
def test_column_page_registry_cpp_lifecycle_atomicity_and_budget(executable):
    if not executable.is_file():
        pytest.skip(f"column page registry test executable is missing: {executable}")
    completed = subprocess.run(
        [str(executable)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_column_page_status_defaults_and_policy_validation():
    from test_workloads.tpch.test_q10_stage_graph_plan import _connect

    connection = _connect()
    try:
        def status():
            row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
            return dict(zip([item[0] for item in connection.description], row))

        assert connection.execute(
            "SELECT current_setting('tqex_resident_column_cache')"
        ).fetchone()[0] == "gpu"
        initial = status()
        connection.execute("SET tqex_resident_column_cache='off'")
        off = status()
        connection.execute("SET tqex_resident_column_cache='all'")
        all_modes = status()
        with pytest.raises(
            duckdb.InvalidInputException,
            match="expected off, gpu, or all",
        ):
            connection.execute("SET tqex_resident_column_cache='required'")
    finally:
        connection.close()

    assert initial["column_page_cache_hit"] is False
    assert initial["column_page_cache_reason"] == "DISABLED"
    assert initial["column_page_cache_hits"] == 0
    assert initial["column_page_cache_misses"] == 0
    assert initial["column_page_cache_resident_bytes"] == 0
    assert initial["column_page_cache_available_bytes"] == 64 * 1024**3
    assert initial["column_page_cache_reserved_headroom_bytes"] == 8 * 1024**3
    assert initial["column_page_cache_policy"] == "gpu"
    assert off["column_page_cache_policy"] == "off"
    assert all_modes["column_page_cache_policy"] == "all"
