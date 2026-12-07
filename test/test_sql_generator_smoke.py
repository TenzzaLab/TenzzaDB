# SPDX-License-Identifier: Apache-2.0
"""Smoke test suite for the 3-level SQL correctness harness and ddmin minimizer.

Runs cleanly in < 60 s on both CPU (``TQEX_TEST_DUCKDB_NATIVE_DEVICE=cpu``)
and live GPU (``cuda:0`` when available):
  - Level 1: Forced-Variant Oracle Matrix across all 7 DuckDB 1.3.0 encodings,
    local Parquet, real Vortex ``VTXF`` fixture, and adversarial corner cases.
  - Level 2: Subplan Pushdown-Boundary Equivalence across CTE, Window,
    ``UNION ALL``, ``INTERSECT``, and outer ``HAVING`` wrappers.
  - Level 3: Whole-plan differential parity, strictly scoped SQLancer TLP
    (including negative guard checks for ``AVG`` / ``COUNT(DISTINCT)`` / ``LIMIT``),
    and State/Concurrency invariance (Cold == Hot == TightBudget(256MB)-Evicted == parallel=4).
  - Minimizer: Synthetic-bug ``ddmin`` proof shrinking a 200-row table to <= 2 rows,
    stripping extraneous SQL AST clauses, and emitting an executable ``repro_<seed>.sql``.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402
from verification.sql_generator.minimizer import (  # noqa: E402
    TableSnapshot,
    extract_table_snapshot,
    minimize_failing_case,
)
from verification.sql_generator.plan_fuzzer import (  # noqa: E402
    TIGHT_VRAM_BUDGET_BYTES,
    is_tlp_eligible,
    run_level3_fuzzer,
    run_tlp_check,
)
from verification.sql_generator.subplan_equiv import (  # noqa: E402
    WRAPPER_KINDS,
    run_subplan_equivalence,
)
from verification.variant_oracle_matrix.harness import (  # noqa: E402
    EXPECTED_SEVEN_ENCODINGS,
    INT64_MAX,
    INT64_MIN,
    VariantOracleMatrixHarness,
    build_corner_case_duckdb,
    build_multi_encoding_duckdb,
    build_parquet_dataset,
    cell_matches,
    compare_query_results,
    default_corner_case_queries,
    default_encoding_queries,
    default_parquet_queries,
    default_vortex_fixture_path,
    default_vortex_queries,
    is_gpu_device,
    resolve_device,
    scoped_env,
)


# ---------------------------------------------------------------------------
# Level 1: Oracle Edge Semantics + Multi-Encoding / Parquet / Vortex Matrix
# ---------------------------------------------------------------------------


def test_level1_oracle_comparator_edge_semantics():
    """Verify strict NULL != '', bool != int, exact int64, NaN/Inf/-0.0, tol=1e-5, and tie stages."""
    assert not cell_matches(None, "")
    assert cell_matches(None, None)
    assert cell_matches("", "")
    assert not cell_matches(True, 1)
    assert not cell_matches(False, 0)
    assert cell_matches(INT64_MIN, INT64_MIN)
    assert cell_matches(INT64_MAX, INT64_MAX)
    assert not cell_matches(INT64_MAX, INT64_MAX - 1)
    assert cell_matches(float("nan"), float("nan"))
    assert not cell_matches(float("nan"), 0.0)
    assert cell_matches(float("inf"), float("inf"))
    assert cell_matches(float("-inf"), float("-inf"))
    assert not cell_matches(float("inf"), float("-inf"))
    assert cell_matches(-0.0, 0.0)
    assert cell_matches(1.0, 1.0 + 1e-6)
    assert not cell_matches(1.0, 1.0 + 1e-3)

    # Stage 2: unordered multiset match allowed without ORDER BY, rejected with ORDER BY.
    rows_a = [(1, "café"), (2, "東京")]
    rows_b = [(2, "東京"), (1, "café")]
    ok_unord, _ = compare_query_results(rows_a, rows_b, "SELECT k, s FROM t_demo")
    assert ok_unord
    ok_ord, _ = compare_query_results(rows_a, rows_b, "SELECT k, s FROM t_demo ORDER BY k ASC")
    assert not ok_ord

    # Stage 3: valid tie permutation on projected ORDER BY key passes, corrupted tier fails.
    tie_ref = [(10, "a"), (10, "b"), (5, "c")]
    tie_swap = [(10, "b"), (10, "a"), (5, "c")]
    tie_bad = [(10, "b"), (10, "x"), (5, "c")]
    ok_tie, _ = compare_query_results(
        tie_swap, tie_ref, "SELECT score, tag FROM t_demo ORDER BY score DESC"
    )
    assert ok_tie
    ok_bad, _ = compare_query_results(
        tie_bad, tie_ref, "SELECT score, tag FROM t_demo ORDER BY score DESC"
    )
    assert not ok_bad


def test_level1_variant_oracle_matrix_smoke(tmp_path: Path):
    """Run Level 1 matrix across all 7 DuckDB encodings, Parquet, Vortex VTXF, and corner cases."""
    device = resolve_device()
    harness = VariantOracleMatrixHarness(device=device, cpu_threads=4)

    # 1. All 7 persistent DuckDB 1.3.0 encodings (+ALP)
    enc_db = tmp_path / "l1_encodings.duckdb"
    enc_dataset = build_multi_encoding_duckdb(enc_db, row_count=130_000)
    assert EXPECTED_SEVEN_ENCODINGS.issubset(enc_dataset.observed_encodings), (
        f"Missing required encodings: {EXPECTED_SEVEN_ENCODINGS - enc_dataset.observed_encodings}"
    )

    enc_modes = ("auto", "tqex-gpu") if is_gpu_device(device) else ("auto", "tqex-hybrid")
    enc_report = harness.run_suite(
        "duckdb_all7_encodings",
        default_encoding_queries(enc_dataset.table_name),
        db_path=enc_db,
        variants=(None,),
        modes=enc_modes,
        disable_execution_cache=is_gpu_device(device),
        allow_unsupported=True,
    )
    assert enc_report.passed, (
        f"{enc_report.summary()}\nfailures={[f.to_dict() for f in enc_report.failures]}"
    )
    assert any(not r.skipped for r in enc_report.results)

    # Verify TQEX_FORCE_PHYSICAL_VARIANT scoped override cleanly sets and restores env.
    prior_var = os.environ.get("TQEX_FORCE_PHYSICAL_VARIANT")
    forced_report = harness.run_suite(
        "duckdb_forced_variant_probe",
        default_encoding_queries(enc_dataset.table_name)[:2],
        db_path=enc_db,
        variants=(None, "default"),
        modes=("auto",),
        allow_unsupported=True,
    )
    assert os.environ.get("TQEX_FORCE_PHYSICAL_VARIANT") == prior_var
    assert forced_report.passed, [f.to_dict() for f in forced_report.failures]
    assert {r.forced_variant for r in forced_report.results} == {None, "default"}

    # 2. Adversarial corner cases (NULL, "", UTF-8, NaN/-Inf/+Inf/-0/+0, INT64_MIN/MAX, empty, 1-row, ties, Zipf 90%)
    corner_db = tmp_path / "l1_corners.duckdb"
    build_corner_case_duckdb(corner_db)
    corner_report = harness.run_suite(
        "duckdb_corner_cases",
        default_corner_case_queries(),
        db_path=corner_db,
        variants=(None,),
        modes=("auto",),
        allow_unsupported=True,
    )
    assert corner_report.passed, [f.to_dict() for f in corner_report.failures]
    assert corner_report.total == len(default_corner_case_queries())

    # 3. Local Parquet dataset
    pq_path = tmp_path / "l1_sample.parquet"
    build_parquet_dataset(pq_path, row_count=8_192)
    pq_report = harness.run_suite(
        "local_parquet",
        default_parquet_queries(pq_path),
        db_path=":memory:",
        variants=(None,),
        modes=("auto",),
        allow_unsupported=True,
    )
    assert pq_report.passed, [f.to_dict() for f in pq_report.failures]

    # 4. Real Vortex VTXF fixture
    vortex_path = default_vortex_fixture_path()
    assert vortex_path.is_file(), f"Missing real Vortex VTXF fixture: {vortex_path}"
    assert vortex_path.read_bytes()[:4] == b"VTXF"
    vtx_report = harness.run_suite(
        "real_vortex_vtxf",
        default_vortex_queries(vortex_path),
        db_path=":memory:",
        variants=(None,),
        modes=("auto",),
        allow_unsupported=True,
    )
    assert vtx_report.passed, [f.to_dict() for f in vtx_report.failures]
    assert any(r.storage_backend == "vortex" for r in vtx_report.results)


# ---------------------------------------------------------------------------
# Level 2: Subplan Pushdown-Boundary Equivalence
# ---------------------------------------------------------------------------


def test_level2_subplan_pushdown_boundary_equivalence_smoke(tmp_path: Path):
    """Verify CTE, Window, UNION ALL, INTERSECT, and outer HAVING boundary equivalence."""
    device = resolve_device()
    report = run_subplan_equivalence(
        seed=20261207,
        device=device,
        row_count=(130_000 if is_gpu_device(device) else 4_096),
        queries_per_wrapper=2,
        work_dir=tmp_path,
    )
    assert report.passed, (
        f"Level 2 subplan equivalence failures on {device}: "
        f"{[(f.query_id, f.wrapper_kind, [e.reason for e in f.executions if not e.passed]) for f in report.failures]}"
    )

    observed_wrappers = set(report.wrapper_counts().keys())
    assert set(WRAPPER_KINDS).issubset(observed_wrappers), (
        f"Missing wrapper kinds: {set(WRAPPER_KINDS) - observed_wrappers}"
    )

    # Verify both pushdown-ON and pushdown-OFF ran on every query.
    for rec in report.records:
        cfg_names = {ex.config_name for ex in rec.executions}
        assert {"auto_pushdown_on", "auto_pushdown_off"}.issubset(cfg_names)
        if is_gpu_device(device):
            assert "tqex_gpu" in cfg_names

    # On GPU with 130k rows (> SubtreeMinRows=100k), verify GPU subtree pushdown fired on at least one wrapped query.
    if is_gpu_device(device):
        assert any(
            ex.config_name == "auto_pushdown_on" and ex.kernel_tier == "fused"
            for rec in report.records
            if rec.wrapper_kind in WRAPPER_KINDS
            for ex in rec.executions
        ), "Expected GPU subtree pushdown (kernel_tier='fused') to activate on wrapped subplans"


# ---------------------------------------------------------------------------
# Level 3: Whole-Plan Differential + Scoped TLP + State/Concurrency Invariance
# ---------------------------------------------------------------------------


def test_level3_tlp_negative_guards_and_scoped_invariance(tmp_path: Path):
    """Verify strict TLP guards reject AVG/COUNT(DISTINCT)/LIMIT/HAVING and Level 3 passes."""
    # 1. Negative guard checks (MUST reject non-decomposable / LIMIT queries cleanly)
    ineligible_sqls = [
        "SELECT AVG(v_dbl) FROM t_rel_0",
        "SELECT COUNT(DISTINCT k_int) FROM t_rel_0",
        "SELECT DISTINCT k_int FROM t_rel_0",
        "SELECT k_id, v_i64 FROM t_rel_0 LIMIT 10",
        "SELECT k_int, COUNT(*) FROM t_rel_0 GROUP BY k_int LIMIT 5",
        "SELECT k_int, SUM(v_i64) FROM t_rel_0 GROUP BY k_int HAVING COUNT(*) > 2",
        "SELECT k_id, ROW_NUMBER() OVER (ORDER BY k_id) FROM t_rel_0",
    ]
    for bad_sql in ineligible_sqls:
        elig = is_tlp_eligible(bad_sql)
        assert not elig.eligible, f"TLP guard failed to reject: {bad_sql}"
        assert elig.kind == "rejected"

    # Positive eligibility checks
    assert is_tlp_eligible("SELECT k_id, v_i64 FROM t_rel_0 WHERE k_int > 0").kind == "row"
    assert (
        is_tlp_eligible(
            "SELECT k_int, COUNT(*), SUM(v_i64), MIN(v_i64), MAX(v_i64) FROM t_rel_0 GROUP BY k_int"
        ).kind
        == "aggregate"
    )

    # Confirm run_tlp_check skips rejected queries without executing them
    with tqex.connect(":memory:", mode="duckdb", device="cpu", cpu_threads=4) as mem_conn:
        for bad_sql in ineligible_sqls:
            res = run_tlp_check(mem_conn, bad_sql, "k_int > 0")
            assert not res.eligible and res.skipped and res.passed

    # 2. Full Level 3 smoke: Whole-Plan Differential + Scoped TLP + State/Concurrency Invariance
    device = resolve_device()
    t0 = time.perf_counter()
    report = run_level3_fuzzer(
        seed=20261207,
        device=device,
        row_count=4_096,
        query_count=16,
        verify_state=True,
        trigger_gpu_eviction=is_gpu_device(device),
        cpu_threads=4,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 45.0, f"Level 3 smoke exceeded timing budget: {elapsed:.2f}s"

    diff_failures = [r for r in report.differential_results if not r.passed]
    assert not diff_failures, f"Level 3 differential failures: {diff_failures}"

    tlp_failures = [r for r in report.tlp_results if not r.passed]
    assert not tlp_failures, f"Level 3 TLP failures: {tlp_failures}"
    assert len(report.tlp_results) >= 6
    assert all(r.eligible and not r.skipped for r in report.tlp_results)

    assert report.state_report is not None
    assert report.state_report.passed, (
        f"Level 3 state/concurrency invariance failed: {report.state_report.failures}"
    )
    assert report.state_report.parallel_threads == 4
    if is_gpu_device(device):
        assert report.state_report.eviction_count > 0, (
            f"Expected real 256MB LRU eviction on GPU, got {report.state_report.to_dict()}"
        )
        assert report.state_report.max_resident_bytes <= TIGHT_VRAM_BUDGET_BYTES


# ---------------------------------------------------------------------------
# Delta-Debugging Minimizer: Synthetic-Bug Proof
# ---------------------------------------------------------------------------


def _eval_synthetic_query_valid(sql: str, snap: TableSnapshot) -> list[tuple[Any, ...]] | None:
    """Validate candidate SQL against candidate rows in an isolated in-memory DuckDB instance."""
    con = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        col_defs = ", ".join(f"{name} {dtype}" for name, dtype in snap.columns)
        con.execute(f"CREATE TABLE {snap.table_name} ({col_defs})")
        if snap.rows:
            placeholders = ", ".join("?" for _ in snap.columns)
            con.executemany(f"INSERT INTO {snap.table_name} VALUES ({placeholders})", snap.rows)
        return con.execute(sql).fetchall()
    except Exception:
        return None
    finally:
        con.close()


def test_synthetic_bug_minimizer_shrinks_table_and_sql_and_writes_valid_repro(tmp_path: Path):
    """Prove ddmin shrinks 200-row table to <= 2 rows, strips SQL clauses, and emits valid repro."""
    # Build a 200-row synthetic DuckDB table where only row 137 has k_int == 42.
    db_path = tmp_path / "synth_bug.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE t_synth_bug AS
            SELECT
                i::BIGINT AS k_id,
                (CASE WHEN i = 137 THEN 42 ELSE (i % 35) END)::INTEGER AS k_int,
                ((i * 0.5) - 25.0)::DOUBLE AS v_dbl,
                ('row_tag_' || (i::VARCHAR)) AS s_txt
            FROM range(200) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    snapshot = extract_table_snapshot(db_path, "t_synth_bug")
    assert len(snapshot.rows) == 200

    failing_sql = (
        "SELECT k_id, k_int, v_dbl, s_txt "
        "FROM t_synth_bug "
        "WHERE (v_dbl > -9999.0) "
        "AND (s_txt <> 'never_matched_sentinel') "
        "AND (k_int > 10) "
        "AND (k_id >= 0 OR v_dbl < 9999.0) "
        "ORDER BY v_dbl DESC, k_id ASC "
        "LIMIT 50"
    )

    # Synthetic bug oracle: reproduces iff candidate SQL is valid DuckDB SQL,
    # table contains a row with k_int == 42, AND query contains predicate `k_int > 10`.
    def synthetic_reproducer(cand_sql: str, cand_snap: TableSnapshot) -> bool:
        has_trigger_row = any(row[1] == 42 for row in cand_snap.rows)
        if not has_trigger_row:
            return False
        norm = re.sub(r"\s+", " ", cand_sql.lower())
        if "k_int > 10" not in norm:
            return False
        return _eval_synthetic_query_valid(cand_sql, cand_snap) is not None

    result = minimize_failing_case(
        failing_sql,
        snapshot,
        synthetic_reproducer,
        seed=4242,
        output_dir=tmp_path,
    )

    # 1. Table shrunk from 200 rows down to <= 2 rows (exact 1 row with k_int == 42).
    assert result.original_row_count == 200
    assert result.minimal_row_count <= 2
    assert result.minimal_row_count == 1
    assert result.minimal_rows[0][1] == 42

    # 2. Extraneous SQL clauses removed while preserving `k_int > 10`.
    min_upper = result.minimal_sql.upper()
    assert "ORDER BY" not in min_upper
    assert "LIMIT" not in min_upper
    assert "NEVER_MATCHED_SENTINEL" not in min_upper
    assert "-9999.0" not in min_upper
    assert "9999.0" not in min_upper
    assert "K_INT > 10" in min_upper
    # SELECT projection list shrunk from 4 columns down to 1 column.
    select_part = result.minimal_sql[len("SELECT ") : min_upper.index(" FROM ")]
    assert "," not in select_part, f"Expected single minimal projection, got: {result.minimal_sql}"

    # 3. Self-contained repro_4242.sql written and directly executable in DuckDB!
    assert result.repro_path is not None
    repro_file = Path(result.repro_path)
    assert repro_file.name == "repro_4242.sql"
    assert repro_file.is_file()
    repro_text = repro_file.read_text(encoding="utf-8")
    assert "CREATE TABLE t_synth_bug" in repro_text
    assert "INSERT INTO t_synth_bug VALUES" in repro_text
    assert result.minimal_sql in repro_text

    verify_con = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        out_rows = verify_con.execute(repro_text).fetchall()
        assert len(out_rows) == 1
    finally:
        verify_con.close()

    # 4. Also verify 2-row pair bug + HAVING/OR reduction shrinks 200 rows -> exactly 2 rows!
    pair_rows = [
        (i, (42 if i == 31 else (99 if i == 168 else (i % 20))), float(i), f"t_{i}")
        for i in range(200)
    ]
    pair_snap = TableSnapshot(
        table_name="t_pair_bug",
        columns=(("k_id", "BIGINT"), ("k_int", "INTEGER"), ("v_dbl", "DOUBLE"), ("s_txt", "VARCHAR")),
        rows=pair_rows,
    )
    pair_sql = (
        "SELECT k_int, COUNT(*) AS c, SUM(v_dbl) AS s "
        "FROM t_pair_bug "
        "WHERE (k_int > 10 OR k_int = -999) AND (v_dbl >= 0.0) "
        "GROUP BY k_int "
        "HAVING COUNT(*) >= 1 AND SUM(v_dbl) >= 0.0 "
        "ORDER BY c DESC"
    )

    def pair_reproducer(cand_sql: str, cand_snap: TableSnapshot) -> bool:
        ints = {row[1] for row in cand_snap.rows}
        if not ({42, 99}.issubset(ints)):
            return False
        norm = re.sub(r"\s+", " ", cand_sql.lower())
        if "k_int > 10" not in norm:
            return False
        return _eval_synthetic_query_valid(cand_sql, cand_snap) is not None

    pair_res = minimize_failing_case(
        pair_sql,
        pair_snap,
        pair_reproducer,
        seed=4243,
        output_dir=tmp_path,
    )
    assert pair_res.minimal_row_count == 2
    assert {r[1] for r in pair_res.minimal_rows} == {42, 99}
    assert "HAVING" not in pair_res.minimal_sql.upper()
    assert "ORDER BY" not in pair_res.minimal_sql.upper()
    assert "-999" not in pair_res.minimal_sql
    assert (tmp_path / "repro_4243.sql").is_file()


# ---------------------------------------------------------------------------
# CPU Thread Contract AST Guard for verification/ Package
# ---------------------------------------------------------------------------


def test_verification_package_declares_bounded_duckdb_threads():
    """Verify every direct duckdb.connect(...) in verification/ sets config['threads'] in 1..8."""
    ver_root = PROJECT_ROOT / "verification"
    assert ver_root.is_dir()
    uncapped: list[str] = []

    for path in sorted(ver_root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "duckdb" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_connect = (
                isinstance(func, ast.Attribute)
                and func.attr == "connect"
                and isinstance(func.value, ast.Name)
                and func.value.id == "duckdb"
            )
            if not is_connect:
                continue
            cfg = next((kw.value for kw in node.keywords if kw.arg == "config"), None)
            ok = False
            if isinstance(cfg, ast.Dict):
                for k, v in zip(cfg.keys, cfg.values):
                    if isinstance(k, ast.Constant) and k.value == "threads":
                        if isinstance(v, ast.Constant) and not isinstance(v.value, bool):
                            try:
                                val = int(v.value)
                                ok = 1 <= val <= 8
                            except (TypeError, ValueError):
                                ok = False
            if not ok:
                uncapped.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}")

    assert not uncapped, f"Uncapped duckdb.connect calls in verification/: {uncapped}"
