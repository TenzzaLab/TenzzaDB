# SPDX-License-Identifier: Apache-2.0
"""Anti-overfitting ClickBench PR #4148, multi-seed SQL validity, and 1M oracle tests."""

from __future__ import annotations

import os
import pathlib
import sys

import duckdb
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.generalization.generalization_harness import (  # noqa: E402
    CLICKBENCH_1M_DB,
    _assert_strict_gpu,
    run_perturbation_suite,
)
from verification.generalization.perturbation_queries import (
    load_official_clickbench_queries,  # noqa: E402
    compute_having_threshold,
    generate_random_analytical_queries,
    generate_random_perturbations,
    get_all_fixed_queries,
    get_fixed_perturbation_queries,
    get_pr4148_queries,
)
from verification.generalization.test_synthetic_schema_generalization import (  # noqa: E402
    build_synthetic_clickbench_hits_db,
)


# Pytest Test Suite
# ---------------------------------------------------------------------------


def test_perturbation_suite_definition_and_pr4148_exact_coverage() -> None:
    """Verify all 10 PR #4148 queries, 29 fixed perturbations, and deterministic random layers."""
    official = load_official_clickbench_queries()
    pr4148 = get_pr4148_queries(row_count=99_997_497)
    assert len(pr4148) == 10

    # Exact textual match of the 4 original ClickBench queries (1-based lines 28, 29, 33, 34).
    by_name = {q.variant_name: q.sql for q in pr4148}
    assert by_name["Q28_orig"] == official[27]
    assert by_name["Q29_orig"] == official[28]
    assert by_name["Q33_orig"] == official[32]
    assert by_name["Q34_orig"] == official[33]
    assert "STRLEN(URL) + 1" in by_name["Q28_plus1"]
    assert "MAX(STRLEN(URL))" in by_name["Q28_max"]
    assert r"(?:m\.)?" in by_name["Q29_mobile"]
    assert "MAX(ResolutionWidth)" in by_name["Q33_max_rw"]
    assert "ORDER BY c DESC, WatchID, ClientIP LIMIT 10" in by_name["Q33_order_tiebreak"]
    assert "MIN(EventTime)" in by_name["Q34_min_et"]

    # Layer 2 covers >= 20 perturbations and all unique names/SQLs.
    fixed_extra = get_fixed_perturbation_queries(row_count=99_997_497)
    assert len(fixed_extra) >= 20
    all_fixed = get_all_fixed_queries(row_count=99_997_497)
    assert len(all_fixed) == len(pr4148) + len(fixed_extra)
    assert len({q.variant_name for q in all_fixed}) == len(all_fixed)
    assert len({q.sql for q in all_fixed}) == len(all_fixed)

    # HAVING threshold auto-scaling for 100M vs 1M vs synthetic.
    assert compute_having_threshold(99_997_497) == 100_000
    assert compute_having_threshold(1_000_000) == 1_000
    assert compute_having_threshold(24_000) == 24

    # Layer 3 & Layer 4 determinism & diversity across seeds.
    rp_a = generate_random_perturbations(seed=42, count=15, row_count=1_000_000)
    rp_b = generate_random_perturbations(seed=42, count=15, row_count=1_000_000)
    rp_c = generate_random_perturbations(seed=99, count=15, row_count=1_000_000)
    assert [q.sql for q in rp_a] == [q.sql for q in rp_b]
    assert [q.sql for q in rp_a] != [q.sql for q in rp_c]
    assert len(rp_a) == 15

    rg_a = generate_random_analytical_queries(seed=42, count=15, row_count=1_000_000)
    rg_b = generate_random_analytical_queries(seed=42, count=15, row_count=1_000_000)
    rg_c = generate_random_analytical_queries(seed=99, count=15, row_count=1_000_000)
    assert [q.sql for q in rg_a] == [q.sql for q in rg_b]
    assert [q.sql for q in rg_a] != [q.sql for q in rg_c]
    assert len(rg_a) == 15


def test_random_generators_multi_seed_sql_validity(tmp_path: pathlib.Path) -> None:
    """Verify Layer 3 & Layer 4 generate 100% valid executable SQL across multiple seeds."""
    ref_db = tmp_path / "hits_schema_check.duckdb"
    build_synthetic_clickbench_hits_db(ref_db, n_rows=2_000)
    con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        for seed in (7, 42, 2026):
            for q in generate_random_perturbations(seed=seed, count=20, row_count=2_000):
                rows = con.execute(q.sql).fetchall()
                assert isinstance(rows, list), f"Failed {q.variant_name}: {q.sql}"
            for q in generate_random_analytical_queries(seed=seed, count=20, row_count=2_000):
                rows = con.execute(q.sql).fetchall()
                assert isinstance(rows, list), f"Failed {q.variant_name}: {q.sql}"
    finally:
        con.close()


def test_all_four_layers_clickbench_1m_oracle() -> None:
    """Fast 1M ClickBench verification of all 4 layers (59 queries) against DuckDB 1.3.0."""
    if not CLICKBENCH_1M_DB.is_file():
        pytest.skip(f"1M ClickBench dataset not found: {CLICKBENCH_1M_DB}")

    row_count = 1_000_000
    queries = (
        get_all_fixed_queries(row_count=row_count)
        + generate_random_perturbations(seed=42, count=10, row_count=row_count)
        + generate_random_analytical_queries(seed=42, count=10, row_count=row_count)
    )
    assert len(queries) == 59

    strict_gpu = os.environ.get("TENZZA_PERTURBATIONS_STRICT_GPU", "0").strip() == "1"
    device = detect_gpu_device() or "cpu"
    results = run_perturbation_suite(
        queries=queries,
        tenzza_db=CLICKBENCH_1M_DB,
        ref_db=CLICKBENCH_1M_DB,
        runs=3,
        mode="gpu" if strict_gpu else "auto",
        device=device,
        duckdb_threads=4,
    )
    failures = [f"{r.variant_name}: {r.oracle_reason} | SQL={r.sql}" for r in results if not r.oracle_ok]
    assert not failures, "ClickBench 1M oracle mismatches:\n  " + "\n  ".join(failures)
    if strict_gpu:
        _assert_strict_gpu(results)


# ---------------------------------------------------------------------------
