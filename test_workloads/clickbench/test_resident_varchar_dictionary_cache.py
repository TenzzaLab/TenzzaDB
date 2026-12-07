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
    / "resident_varchar_dictionary_cache.hpp"
)
CACHE_SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "resident_varchar_dictionary_cache.cpp"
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
CACHE_TEST = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_resident_varchar_dictionary_cache_test"
)


def test_resident_dictionary_key_is_typed_and_shape_driven():
    header = CACHE_HEADER.read_text(encoding="utf-8")
    source = CACHE_SOURCE.read_text(encoding="utf-8")
    for field in (
        "catalog_oid",
        "catalog_version",
        "table_oid",
        "table_timestamp",
        "storage_identity",
        "physical_column_path",
        "logical_type",
        "collation",
        "device_index",
        "backend_instance",
        "backend_library",
        "dictionary_abi_version",
        "code_semantics_version",
    ):
        assert field in header
    assert "NativeStringDictionaryProgram;" in header
    assert "GetAttached().IsReadOnly()" in source
    assert "context.transaction.IsAutoCommit()" in source
    assert 'StringUtil::CIEquals(effective_collation, "binary")' in source
    assert "column.Generated()" in source
    assert "storage.IsRoot()" in source
    for forbidden in ('"hits"', '"SearchPhrase"', '"URL"', '"Title"', '"Q26"'):
        assert forbidden not in source


def test_resident_dictionary_registry_uses_shared_atomic_reservations():
    header = CACHE_HEADER.read_text(encoding="utf-8")
    source = CACHE_SOURCE.read_text(encoding="utf-8")
    for contract in (
        "ResidentCacheLedger",
        "ResidentCacheReservation",
        "TryReserve",
        "Shrink",
        "Commit",
        "Acquire",
        "BeginBuild",
        "Publish",
        "Abort",
        "Wait",
    ):
        assert contract in header
    assert "std::condition_variable" in source
    assert "entry.use_count() != 1" in source
    assert "std::move(reservation)" in source
    assert "resident_cap_bytes" in source
    assert "execution_headroom_bytes" in source
    assert "current_query_live_bytes" in source
    assert source.count("impl = make_uniq<Impl>") == 1


def test_resident_dictionary_hook_lifecycle_and_status_contract():
    header = HOOK_HEADER.read_text(encoding="utf-8")
    source = HOOK_SOURCE.read_text(encoding="utf-8")
    expected = (
        "lex_dictionary_cache_hit",
        "lex_dictionary_cache_reason",
        "lex_dictionary_cache_hits",
        "lex_dictionary_cache_misses",
        "lex_dictionary_cache_builds",
        "lex_dictionary_cache_admission_rejections",
        "lex_dictionary_cache_evictions",
        "lex_dictionary_cache_resident_bytes",
        "lex_dictionary_cache_query_bytes",
        "lex_dictionary_cache_peak_bytes",
        "lex_dictionary_cache_requested_peak_bytes",
        "lex_dictionary_cache_available_bytes",
        "lex_dictionary_cache_reserved_headroom_bytes",
        "lex_dictionary_cache_columns_requested",
        "lex_dictionary_cache_columns_hit",
    )
    for field in expected:
        assert field in header
        assert f'"{field}"' in source
    destructor = source.split("TqexClientContextState::~", 1)[1].split(
        "void TqexClientContextState::QueryBegin", 1
    )[0]
    assert destructor.index("resident_varchar_dictionary_registry->Clear()") < (
        destructor.index("ClearTqexResidentCache(this)")
    )
    assert destructor.index("ClearTqexResidentCache(this)") < destructor.index(
        "resident_cache_ledger.reset()"
    )


def test_resident_dictionary_cache_cpp_lifecycle_and_budget():
    if not CACHE_TEST.is_file():
        pytest.skip(f"cache registry test executable is missing: {CACHE_TEST}")
    completed = subprocess.run(
        [str(CACHE_TEST)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_resident_dictionary_status_defaults_are_stable():
    from test_workloads.tpch.test_q10_stage_graph_plan import _connect

    connection = _connect()
    try:
        def cache_status():
            row = connection.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            return dict(zip([item[0] for item in connection.description], row))

        assert connection.execute(
            "SELECT current_setting('tqex_string_dictionary_cache')"
        ).fetchone()[0] == "auto"
        status = cache_status()
        connection.execute("SET tqex_string_dictionary_cache='auto'")
        auto_status = cache_status()
        connection.execute("SET tqex_string_dictionary_cache='required'")
        required_status = cache_status()
        with pytest.raises(
            duckdb.InvalidInputException,
            match="expected off, auto, or required",
        ):
            connection.execute("SET tqex_string_dictionary_cache='always'")
    finally:
        connection.close()
    assert status["lex_dictionary_cache_hit"] is False
    assert status["lex_dictionary_cache_reason"] == "DISABLED"
    assert status["lex_dictionary_cache_hits"] == 0
    assert status["lex_dictionary_cache_misses"] == 0
    assert status["lex_dictionary_cache_resident_bytes"] == 0
    assert status["lex_dictionary_cache_available_bytes"] == 64 * 1024**3
    assert status["lex_dictionary_cache_reserved_headroom_bytes"] == 8 * 1024**3
    assert status["lex_dictionary_cache_policy"] == "off"
    assert auto_status["lex_dictionary_cache_policy"] == "auto"
    assert required_status["lex_dictionary_cache_policy"] == "required"


def test_resident_dictionary_policies_fail_closed():
    header = CACHE_HEADER.read_text(encoding="utf-8")
    source = CACHE_SOURCE.read_text(encoding="utf-8")
    execution_mode = (
        PROJECT_ROOT / "duckdb_extension" / "src" / "tqex_execution_mode.cpp"
    ).read_text(encoding="utf-8")
    assert "ResidentVarcharDictionaryPolicy::OFF" in source
    assert "ResidentVarcharDictionaryPolicy::AUTO" in source
    assert "ResidentVarcharDictionaryPolicy::REQUIRED" in source
    assert "ThrowResidentVarcharDictionaryAdmissionUnavailable" in header
    assert "LEX_CACHE_ADMISSION_UNAVAILABLE" in source
    assert '"tqex_string_dictionary_cache"' in execution_mode
    # The current AUTO default is checked through current_setting above;
    # admission failures must still preserve the explicit OFF/REQUIRED policies.
