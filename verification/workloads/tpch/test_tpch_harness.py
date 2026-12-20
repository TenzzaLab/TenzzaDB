from pathlib import Path

import pytest

from verification.core.gpu_probe import detect_gpu_device
from verification.workloads.tpch.prepare_tpch import prepare_tpch
from verification.workloads.tpch.queries import load_tpch_queries
from verification.workloads.tpch.run_tpch import run_tpch
from verification.workloads.tpch.verify_tpch import verify_tpch


@pytest.fixture(scope="module")
def tpch_database(tmp_path_factory):
    database_path = tmp_path_factory.mktemp("tpch") / "sf001.duckdb"
    prepare_tpch(database_path, scale_factor=0.01)
    return database_path


def test_query_source_contains_22_canonical_sql_statements():
    queries = load_tpch_queries()
    assert [query.qid for query in queries] == list(range(1, 23))
    assert all(query.sql.strip().upper().startswith(("SELECT", "WITH")) for query in queries)


def test_duckdb_mode_verifies_all_22_queries(tpch_database: Path):
    results = verify_tpch(tpch_database, mode="duckdb", require_native=False)
    assert len(results) == 22
    assert {result.status for result in results} == {"PASS"}


def test_required_tenzza_mode_verifies_all_22_native_queries(
    tpch_database: Path,
):
    gpu_dev = detect_gpu_device()
    if gpu_dev is None:
        pytest.skip("GPU device unavailable for native mode='gpu' TPC-H verification")
    results = verify_tpch(
        tpch_database, mode="gpu", device=gpu_dev, require_native=True
    )
    assert len(results) == 22
    assert {result.status for result in results} == {"PASS"}
    assert all(result.selected_engine == "tenzza" for result in results)
    assert all(result.duckdb_fallbacks == 0 for result in results)


def test_runner_executes_selected_sql_multiple_times(tpch_database: Path):
    results = run_tpch(tpch_database, mode="duckdb", require_native=False, queries="6", runs=2)
    assert len(results) == 1
    assert results[0].qid == 6
    assert len(results[0].runtimes) == 2
    assert results[0].error == ""
