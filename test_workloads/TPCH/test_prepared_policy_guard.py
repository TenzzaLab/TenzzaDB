"""Prepared native policy guards; root schedules all runtime checks."""
from pathlib import Path
import shutil
import subprocess

import duckdb
import pytest
import tqex


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def target(tmp_path):
    database = tmp_path / "prepared-policy.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 1})
    setup.execute("CREATE TABLE events(a INTEGER,b INTEGER)")
    setup.execute("INSERT INTO events VALUES (1,10),(2,20),(3,30)")
    setup.close()
    connection = tqex.connect(database, read_only=True, mode="tqex-hybrid", device="cpu",
                              require_native=True, cpu_threads=1)
    try:
        yield connection
    finally:
        connection.close()


@pytest.mark.parametrize("setting", ["SET tqex_expression_fusion='off'", "RESET tqex_expression_fusion",
    "SET tqex_cuda_graph='off'", "SET threads=2", "SET preserve_insertion_order=false"])
def test_raw_returned_connection_set_invalidates_before_native_execution(target, setting):
    # execute returns the raw DuckDB connection: this deliberately bypasses the
    # Python facade and any future __getattr__ interception.
    target.execute("PREPARE guarded AS SELECT SUM(a) FROM events").execute(setting)
    before = target.status()
    with pytest.raises(duckdb.InvalidInputException, match="PREPARED_POLICY_CHANGED"):
        target.execute("EXECUTE guarded")
    after = target.status()
    assert after["native_query_executions"] == before["native_query_executions"]
    assert after["cpu_fallback_executions"] == before["cpu_fallback_executions"]
    target.execute("PREPARE guarded AS SELECT SUM(a) FROM events")
    assert target.execute("EXECUTE guarded").fetchall() == [(6,)]
    assert target.status()["selected_engine"] == "tqex"


def test_raw_mode_switch_to_duckdb_never_executes_old_native_plan(target):
    target.execute("PREPARE guarded AS SELECT SUM(a) FROM events")
    assert target.execute("EXECUTE guarded").fetchall() == [(6,)]
    before = target.status()
    target.execute("SELECT 1").execute("SET tqex_execution_mode='duckdb'")
    # The SELECT 1 was a real native execution before mode changed.
    changed = target.status()
    assert changed["native_query_executions"] == before["native_query_executions"] + 1
    for _ in range(2):
        assert target.execute("EXECUTE guarded").fetchall() == [(6,)]
        status = target.status()
        assert status["selected_engine"] == "duckdb"
        assert status["native_query_executions"] == changed["native_query_executions"]


def test_transaction_barrier_and_sibling_prepared_owners(target):
    target.execute("PREPARE first_owner AS SELECT SUM(a) FROM events")
    target.execute("PREPARE second_owner AS SELECT SUM(b) FROM events")
    for _ in range(2):
        assert target.execute("EXECUTE first_owner").fetchall() == [(6,)]
        assert target.execute("EXECUTE second_owner").fetchall() == [(60,)]
    target.execute("BEGIN TRANSACTION")
    try:
        with pytest.raises(duckdb.InvalidInputException, match="PREPARED_POLICY_CHANGED"):
            target.execute("EXECUTE first_owner")
    finally:
        target.execute("ROLLBACK")
    target.execute("PREPARE first_owner AS SELECT SUM(a) FROM events")
    assert target.execute("EXECUTE first_owner").fetchall() == [(6,)]
    with pytest.raises(duckdb.InvalidInputException, match="PREPARED_POLICY_CHANGED"):
        target.execute("EXECUTE second_owner")


def test_fresh_statements_keep_true_execution_and_plan_counters(target):
    before = target.status()
    for _ in range(3):
        assert target.execute("SELECT SUM(a) FROM events").fetchall() == [(6,)]
    after = target.status()
    for key in ("captured_plans", "finalized_plans", "physical_handoffs", "native_query_plans", "native_query_executions"):
        assert after[key] == before[key] + 3


def test_same_query_different_owner_never_reuses_proof(tmp_path):
    # Execute the actual value-only proof definition, isolated from DuckDB
    # runtime. SQL PREPARE's grammar excludes PREPARE ... AS EXECUTE, so a
    # manufactured nested SQL fixture would test parser rejection instead.
    header = (ROOT / "duckdb_extension/src/include/tqex_optimizer_hook.hpp").read_text()
    proof = "struct TqexPreparedPolicyProof {" + header.split("struct TqexPreparedPolicyProof {", 1)[1].split("};", 1)[0] + "};"
    code = "#include <cstdint>\n#include <cassert>\n" + proof + "\nint main() {\n" + "\n".join([
        "TqexPreparedPolicyProof proof(7, 101, 3);",
        "assert(proof.Matches(7, 101, 3));",
        "assert(!proof.Matches(7, 102, 3));",
        "assert(!proof.Matches(8, 101, 3));",
        "assert(!proof.Matches(7, 101, 4));",
        "assert(!TqexPreparedPolicyProof().Matches(0, 0, 0));",
    ]) + "\n}\n"
    compiler = shutil.which("c++")
    assert compiler, "C++ compiler required for the policy-proof unit test"
    binary = tmp_path / "policy-proof"
    subprocess.run([compiler, "-std=c++11", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-", "-o", str(binary)],
                   input=code, text=True, check=True, capture_output=True)
    subprocess.run([str(binary)], check=True)


def test_guard_order_and_fresh_statement_no_second_settings_fingerprint():
    source = (ROOT / "duckdb_extension/src/tqex_optimizer_hook.cpp").read_text()
    finalize = source.split("RebindQueryInfo TqexClientContextState::OnFinalizePrepare(", 1)[1].split(
        "void TqexClientContextState::CapturePlan", 1)[0]
    assert finalize.index("IsPreparedPolicyBarrier") < finalize.index("!TqexHookEnabledForConnection(context)")
    assert "prepare_mode == PreparedStatementMode::PREPARE_ONLY" in finalize
    assert "if (reusable) candidate.plan->prepared_policy_fingerprint = PreparedPolicyFingerprint(context);" in finalize
    guard = source.split("RebindQueryInfo TqexClientContextState::GuardPreparedPolicy(", 1)[1].split(
        "RebindQueryInfo TqexClientContextState::OnRebindPreparedStatement", 1)[0]
    fast, slow = guard.split("// Never leave an old TQEX root", 1)
    assert "prepared_policy_proof.Matches(current_query_epoch, owner->PreparedOwnerGeneration(), policy_epoch)" in fast
    assert "PreparedPolicyFingerprint(context)" not in fast
    assert slow.index("TqexExecutionMode::DUCKDB") < slow.index("!TqexHookEnabledForConnection(context)")
