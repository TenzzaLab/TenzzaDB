# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU self-tests for ObligationTracker, sanitizer parsing, and safety/cliff contracts.

Proves fail-closed gate sensitivity under controlled injected faults:
  1. Missing pre-registered attempt -> MISS (never silently PASS)
  2. Silent AUTO_FALLBACK or cpu_fallback_executions > 0 on GPU-required case -> FAIL
  3. Zero native_executions on GPU-required case -> MISS
  4. Unhit required variant witness -> MISS
  5. Sanitizer hazard or unobservable sanitizer log -> FAIL / MISS
  6. Distinct non-PASS verdicts (INFRA, UNSUPPORTED, REFERENCE_CONFLICT) never earn PASS
  7. Empty suite fails closed (MISS)
  8. Compute Sanitizer racecheck passes --racecheck-report all and rejects warnings/errors
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.obligations import (  # noqa: E402
    AttemptOutcome,
    ObligationTracker,
    ObligationViolationError,
    Verdict,
)
from verification.differential import physical  # noqa: E402
from verification.differential.cliffs import CLIFF_CASES  # noqa: E402
from verification.safety.triggers import (  # noqa: E402
    REQUIRED_MANIFEST_PATH,
    TRIGGER_SPECS,
    load_required_manifest,
)


def test_obligations_happy_path_and_json_report_roundtrip(tmp_path: Path) -> None:
    tracker = ObligationTracker("happy_suite", metadata={"device": "cuda:0"})
    tracker.register(
        "q1_agg",
        category="agg",
        must_execute_on_gpu=True,
        required_variants_any=("agg.a4_global_hash", "agg.a5_radix_partitioned"),
        min_native_executions=2,
        require_sanitizer_clean=True,
    )
    tracker.register(
        "q2_cpu_ref",
        category="oracle",
        must_execute_on_gpu=False,
        min_native_executions=0,
    )

    tracker.record(
        AttemptOutcome(
            attempt_id="q1_agg",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=2,
            cpu_fallback_executions=0,
            observed_variants=("agg.a4_global_hash",),
            sanitizer_verdict="CLEAN",
            sanitizer_hazards=0,
            duration_s=0.42,
        )
    )
    tracker.record(
        AttemptOutcome(
            attempt_id="q2_cpu_ref",
            semantic_verdict=Verdict.PASS,
            route="cpu",
            native_executions=0,
            cpu_fallback_executions=0,
        )
    )

    out_path = tmp_path / "reports" / "obligations.json"
    report = tracker.write_report(out_path)
    assert report["passed"] is True
    assert report["overall_verdict"] == Verdict.PASS.value
    assert report["registered_count"] == 2
    assert report["recorded_count"] == 2
    assert report["missing_count"] == 0
    assert report["unexpected_count"] == 0
    assert report["counts"][Verdict.PASS.value] == 2

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert b"\r" not in out_path.read_bytes()
    assert tracker.require_pass()["passed"] is True


def test_empty_obligation_suite_fails_closed() -> None:
    tracker = ObligationTracker("empty_suite")
    report = tracker.reconcile()
    assert report["passed"] is False
    assert report["overall_verdict"] == Verdict.MISS.value
    with pytest.raises(ObligationViolationError, match="empty suite"):
        tracker.require_pass()


def test_injected_fault_missing_attempt_yields_miss() -> None:
    tracker = ObligationTracker("missing_attempt_suite")
    tracker.register("attempt_1", must_execute_on_gpu=True)
    tracker.register("attempt_2", must_execute_on_gpu=True)

    tracker.record(
        AttemptOutcome(
            attempt_id="attempt_1",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=1,
            cpu_fallback_executions=0,
        )
    )
    # Controlled fault: omit attempt_2 completely
    report = tracker.reconcile()
    assert report["passed"] is False
    assert report["overall_verdict"] == Verdict.MISS.value
    assert report["missing_attempt_ids"] == ["attempt_2"]
    assert report["miss_attempt_ids"] == ["attempt_2"]
    rec2 = next(r for r in report["records"] if r["attempt_id"] == "attempt_2")
    assert rec2["verdict"] == Verdict.MISS.value
    assert rec2["outcome"] is None
    with pytest.raises(ObligationViolationError, match="attempt_2=MISS"):
        tracker.require_pass()


def test_injected_fault_silent_auto_fallback_yields_fail() -> None:
    tracker = ObligationTracker("silent_fallback_suite")
    tracker.register("gpu_only_case", must_execute_on_gpu=True, min_native_executions=1)
    tracker.register("fallback_counter_case", must_execute_on_gpu=True, min_native_executions=1)
    tracker.register("zero_native_case", must_execute_on_gpu=True, min_native_executions=1)

    # Fault A: semantic PASS but route == AUTO_FALLBACK
    tracker.record(
        AttemptOutcome(
            attempt_id="gpu_only_case",
            semantic_verdict=Verdict.PASS,
            route="AUTO_FALLBACK",
            native_executions=1,
            cpu_fallback_executions=0,
        )
    )
    # Fault B: semantic PASS + route == native_plan, but cpu_fallback_executions > 0
    tracker.record(
        AttemptOutcome(
            attempt_id="fallback_counter_case",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=2,
            cpu_fallback_executions=1,
        )
    )
    # Fault C: semantic PASS, 0 fallback, but native_executions == 0
    tracker.record(
        AttemptOutcome(
            attempt_id="zero_native_case",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=0,
            cpu_fallback_executions=0,
        )
    )

    report = tracker.reconcile()
    assert report["passed"] is False
    assert report["overall_verdict"] == Verdict.FAIL.value
    by_id = {r["attempt_id"]: r for r in report["records"]}
    assert by_id["gpu_only_case"]["verdict"] == Verdict.FAIL.value
    assert by_id["gpu_only_case"]["execution_verdict"] == Verdict.FAIL.value
    assert by_id["fallback_counter_case"]["verdict"] == Verdict.FAIL.value
    assert by_id["zero_native_case"]["verdict"] == Verdict.MISS.value
    assert by_id["zero_native_case"]["execution_verdict"] == Verdict.MISS.value


def test_injected_fault_unhit_required_variant_yields_miss() -> None:
    tracker = ObligationTracker("variant_witness_suite")
    tracker.register(
        "forced_radix",
        must_execute_on_gpu=True,
        required_variants_any=("agg.a5_radix_partitioned",),
        min_native_executions=1,
    )
    tracker.record(
        AttemptOutcome(
            attempt_id="forced_radix",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=1,
            cpu_fallback_executions=0,
            observed_variants=("agg.a1_smem_direct",),
        )
    )
    report = tracker.reconcile()
    assert report["passed"] is False
    assert report["overall_verdict"] == Verdict.MISS.value
    rec = report["records"][0]
    assert rec["coverage_verdict"] == Verdict.MISS.value
    assert "required variant witness not hit" in " ".join(rec["reasons"])


def test_injected_fault_sanitizer_hazards_and_unobservable() -> None:
    tracker = ObligationTracker("sanitizer_suite")
    tracker.register("race_warn", must_execute_on_gpu=True, require_sanitizer_clean=True)
    tracker.register("no_kernels", must_execute_on_gpu=True, require_sanitizer_clean=True)

    tracker.record(
        AttemptOutcome(
            attempt_id="race_warn",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=3,
            sanitizer_verdict="FAIL",
            sanitizer_hazards=1,
        )
    )
    tracker.record(
        AttemptOutcome(
            attempt_id="no_kernels",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=3,
            sanitizer_verdict="UNOBSERVABLE",
            sanitizer_hazards=0,
        )
    )
    report = tracker.reconcile()
    assert report["passed"] is False
    assert report["overall_verdict"] == Verdict.FAIL.value
    by_id = {r["attempt_id"]: r for r in report["records"]}
    assert by_id["race_warn"]["safety_verdict"] == Verdict.FAIL.value
    assert by_id["no_kernels"]["safety_verdict"] == Verdict.MISS.value


@pytest.mark.parametrize(
    "verdict",
    [Verdict.INFRA, Verdict.UNSUPPORTED, Verdict.REFERENCE_CONFLICT],
)
def test_non_pass_taxonomy_verdicts_never_earn_pass(verdict: Verdict) -> None:
    tracker = ObligationTracker(f"taxonomy_{verdict.value}")
    tracker.register("case_a", must_execute_on_gpu=False, min_native_executions=0)
    tracker.record(
        AttemptOutcome(
            attempt_id="case_a",
            semantic_verdict=verdict,
            route="cpu",
            reason=f"injected {verdict.value}",
        )
    )
    report = tracker.reconcile()
    assert report["passed"] is False
    assert report["overall_verdict"] == verdict.value


def test_duplicate_and_unexpected_attempts_rejected() -> None:
    tracker = ObligationTracker("strict_ids")
    tracker.register("known")
    with pytest.raises(ValueError, match="Duplicate obligation"):
        tracker.register("known")

    tracker.record(
        AttemptOutcome(
            attempt_id="known",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=1,
        )
    )
    with pytest.raises(ValueError, match="Duplicate terminal outcome"):
        tracker.record(AttemptOutcome(attempt_id="known"))

    tracker.record(
        AttemptOutcome(
            attempt_id="rogue_unregistered",
            semantic_verdict=Verdict.PASS,
            route="native_plan",
            native_executions=1,
        )
    )
    report = tracker.reconcile()
    assert report["passed"] is False
    assert report["unexpected_attempt_ids"] == ["rogue_unregistered"]
    assert report["overall_verdict"] == Verdict.FAIL.value


def test_physical_racecheck_prefix_and_hazard_parser(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(physical.shutil, "which", lambda name: "/usr/local/cuda/bin/compute-sanitizer")
    log = tmp_path / "race.log"

    race_argv = physical.sanitizer_prefix("racecheck", log)
    idx = race_argv.index("--racecheck-report")
    assert race_argv[idx + 1] == "all"

    mem_argv = physical.sanitizer_prefix("memcheck", log)
    assert "--racecheck-report" not in mem_argv

    log.write_text(
        "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n",
        encoding="utf-8",
    )
    assert physical.sanitizer_result("racecheck", log, 0)["status"] == "CLEAN"

    log.write_text(
        "========= RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)\n",
        encoding="utf-8",
    )
    assert physical.sanitizer_result("racecheck", log, 0)["failed"] is True

    log.write_text(
        "========= Warning: Race reported between Write access at 0x10 and Read access at 0x14\n"
        "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n",
        encoding="utf-8",
    )
    assert physical.sanitizer_result("racecheck", log, 0)["failed"] is True


def test_safety_manifest_and_cliffs_registry_integrity() -> None:
    assert REQUIRED_MANIFEST_PATH.is_file()
    manifest = load_required_manifest()
    assert manifest["default_tools"] == ["memcheck", "synccheck", "racecheck"]
    assert "initcheck" in manifest["optional_tools"]

    expected_triggers = {
        "fast_pairs_join_race",
        "tzdb_varchar_decode_race",
        "preagg_inline128_race",
        "e5_dogqc_refill_and_dec128",
        "e5_mode_f0_and_sip_bloom",
        "sort_window_topn_setop_parquet",
    }
    assert set(TRIGGER_SPECS) == expected_triggers
    assert len(CLIFF_CASES) >= 24
