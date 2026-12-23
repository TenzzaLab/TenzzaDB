# SPDX-License-Identifier: Apache-2.0
"""Strict evidence reconciliation contract for TenzzaDB verification suites.

Enforces fail-closed 1:1 reconciliation between pre-registered attempt
obligations and observed terminal attempt records across four independent
verdict axes:
  1. semantic_verdict  (SQL/oracle parity or structured non-PASS status)
  2. execution_verdict (must_execute_on_gpu, zero silent AUTO_FALLBACK,
                        min_native_executions)
  3. coverage_verdict  (required_variants_any witness hit)
  4. safety_verdict    (Compute Sanitizer clean evidence when required/present)

Any missing terminal record, unexpected unregistered attempt, silent fallback
on a GPU-required case, unhit required variant witness, empty suite, or
non-zero sanitizer hazard produces a deterministic non-PASS verdict
(``MISS``, ``FAIL``, ``INFRA``, ``UNSUPPORTED``, or ``REFERENCE_CONFLICT``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


class Verdict(str, Enum):
    """Terminal verification verdict taxonomy (non-PASS never earns coverage)."""

    PASS = "PASS"
    FAIL = "FAIL"
    INFRA = "INFRA"
    MISS = "MISS"
    UNSUPPORTED = "UNSUPPORTED"
    REFERENCE_CONFLICT = "REFERENCE_CONFLICT"


_SEVERITY_ORDER: tuple[Verdict, ...] = (
    Verdict.FAIL,
    Verdict.INFRA,
    Verdict.REFERENCE_CONFLICT,
    Verdict.UNSUPPORTED,
    Verdict.MISS,
    Verdict.PASS,
)


class ObligationViolationError(RuntimeError):
    """Raised when an ObligationTracker fails closed during reconciliation."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def _coerce_verdict(value: Verdict | str) -> Verdict:
    if isinstance(value, Verdict):
        return value
    return Verdict(str(value).strip().upper())


def _normalize_variants(items: Sequence[str] | None) -> tuple[str, ...]:
    if not items:
        return ()
    out: list[str] = []
    for raw in items:
        text = str(raw).strip()
        if text and text not in out:
            out.append(text)
    return tuple(out)


def _variant_matches(observed: str, required: str) -> bool:
    obs = observed.strip().lower()
    req = required.strip().lower()
    if not obs or not req:
        return False
    return obs == req or obs.startswith(req + ".")


@dataclass(frozen=True)
class AttemptObligation:
    """Pre-registered execution, coverage, and safety contract for one attempt."""

    attempt_id: str
    category: str = ""
    must_execute_on_gpu: bool = True
    required_variants_any: tuple[str, ...] = ()
    min_native_executions: int = 1
    require_zero_cpu_fallback: bool = True
    require_sanitizer_clean: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.attempt_id).strip():
            raise ValueError("attempt_id must be a non-empty string")
        if int(self.min_native_executions) < 0:
            raise ValueError("min_native_executions must be >= 0")
        object.__setattr__(self, "attempt_id", str(self.attempt_id).strip())
        object.__setattr__(
            self, "required_variants_any", _normalize_variants(self.required_variants_any)
        )
        object.__setattr__(self, "min_native_executions", int(self.min_native_executions))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["required_variants_any"] = list(self.required_variants_any)
        return payload


@dataclass(frozen=True)
class AttemptOutcome:
    """Observed terminal execution record for one attempt."""

    attempt_id: str
    semantic_verdict: Verdict = Verdict.PASS
    route: str = "native_plan"
    native_executions: int = 0
    cpu_fallback_executions: int = 0
    observed_variants: tuple[str, ...] = ()
    sanitizer_verdict: str | None = None
    sanitizer_hazards: int = 0
    duration_s: float = 0.0
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.attempt_id).strip():
            raise ValueError("attempt_id must be a non-empty string")
        object.__setattr__(self, "attempt_id", str(self.attempt_id).strip())
        object.__setattr__(self, "semantic_verdict", _coerce_verdict(self.semantic_verdict))
        object.__setattr__(self, "route", str(self.route or "").strip())
        object.__setattr__(self, "native_executions", int(self.native_executions))
        object.__setattr__(self, "cpu_fallback_executions", int(self.cpu_fallback_executions))
        object.__setattr__(
            self, "observed_variants", _normalize_variants(self.observed_variants)
        )
        if self.sanitizer_verdict is not None:
            object.__setattr__(
                self, "sanitizer_verdict", str(self.sanitizer_verdict).strip().upper()
            )
        object.__setattr__(self, "sanitizer_hazards", int(self.sanitizer_hazards))
        if min(self.native_executions, self.cpu_fallback_executions, self.sanitizer_hazards) < 0:
            raise ValueError("attempt evidence counters must be nonnegative")
        object.__setattr__(self, "duration_s", float(self.duration_s))
        object.__setattr__(self, "reason", str(self.reason or ""))
        object.__setattr__(self, "details", dict(self.details))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["semantic_verdict"] = self.semantic_verdict.value
        payload["observed_variants"] = list(self.observed_variants)
        return payload


@dataclass(frozen=True)
class ReconciledRecord:
    """Four-axis reconciled verdict for one attempt."""

    attempt_id: str
    verdict: Verdict
    semantic_verdict: Verdict
    execution_verdict: Verdict
    coverage_verdict: Verdict
    safety_verdict: Verdict
    reasons: tuple[str, ...]
    obligation: dict[str, Any] | None
    outcome: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "verdict": self.verdict.value,
            "semantic_verdict": self.semantic_verdict.value,
            "execution_verdict": self.execution_verdict.value,
            "coverage_verdict": self.coverage_verdict.value,
            "safety_verdict": self.safety_verdict.value,
            "reasons": list(self.reasons),
            "obligation": self.obligation,
            "outcome": self.outcome,
        }


def _combine_verdicts(verdicts: Sequence[Verdict]) -> Verdict:
    present = set(verdicts)
    for candidate in _SEVERITY_ORDER:
        if candidate in present:
            return candidate
    return Verdict.PASS


class ObligationTracker:
    """Pre-registers expected attempt obligations and reconciles 1:1 evidence."""

    def __init__(self, suite: str, *, metadata: Mapping[str, Any] | None = None) -> None:
        if not str(suite).strip():
            raise ValueError("suite name must be non-empty")
        self.suite = str(suite).strip()
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._obligations: dict[str, AttemptObligation] = {}
        self._outcomes: dict[str, AttemptOutcome] = {}

    @property
    def registered_ids(self) -> list[str]:
        return list(self._obligations.keys())

    @property
    def recorded_ids(self) -> list[str]:
        return list(self._outcomes.keys())

    def register(
        self,
        attempt: AttemptObligation | str,
        *,
        category: str = "",
        must_execute_on_gpu: bool = True,
        required_variants_any: Sequence[str] = (),
        min_native_executions: int = 1,
        require_zero_cpu_fallback: bool = True,
        require_sanitizer_clean: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> AttemptObligation:
        """Pre-register an expected attempt obligation before execution."""
        if isinstance(attempt, AttemptObligation):
            ob = attempt
        else:
            ob = AttemptObligation(
                attempt_id=attempt,
                category=category,
                must_execute_on_gpu=must_execute_on_gpu,
                required_variants_any=tuple(required_variants_any),
                min_native_executions=min_native_executions,
                require_zero_cpu_fallback=require_zero_cpu_fallback,
                require_sanitizer_clean=require_sanitizer_clean,
                metadata=dict(metadata or {}),
            )
        if ob.attempt_id in self._obligations:
            raise ValueError(f"Duplicate obligation registration for {ob.attempt_id!r}")
        self._obligations[ob.attempt_id] = ob
        return ob

    def record(self, outcome: AttemptOutcome) -> None:
        """Record the single terminal outcome for an attempt."""
        if not isinstance(outcome, AttemptOutcome):
            raise TypeError(f"Expected AttemptOutcome, got {type(outcome).__name__}")
        if outcome.attempt_id in self._outcomes:
            raise ValueError(f"Duplicate terminal outcome recorded for {outcome.attempt_id!r}")
        self._outcomes[outcome.attempt_id] = outcome

    def _reconcile_one(self, ob: AttemptObligation) -> ReconciledRecord:
        out = self._outcomes.get(ob.attempt_id)
        if out is None:
            return ReconciledRecord(
                attempt_id=ob.attempt_id,
                verdict=Verdict.MISS,
                semantic_verdict=Verdict.MISS,
                execution_verdict=Verdict.MISS,
                coverage_verdict=Verdict.MISS,
                safety_verdict=Verdict.MISS if ob.require_sanitizer_clean else Verdict.PASS,
                reasons=("missing terminal attempt record",),
                obligation=ob.to_dict(),
                outcome=None,
            )

        reasons: list[str] = []
        if out.reason:
            reasons.append(out.reason)

        # 1. Semantic axis
        sem_v = out.semantic_verdict
        if sem_v != Verdict.PASS and not out.reason:
            reasons.append(f"semantic verdict is {sem_v.value}")

        # 2. Execution axis
        exec_v = Verdict.PASS
        if ob.must_execute_on_gpu:
            route_norm = out.route.upper()
            if route_norm == "AUTO_FALLBACK" or "FALLBACK" in route_norm:
                exec_v = Verdict.FAIL
                reasons.append(
                    f"silent CPU fallback ({out.route}) on must_execute_on_gpu attempt"
                )
            elif ob.require_zero_cpu_fallback and out.cpu_fallback_executions > 0:
                exec_v = Verdict.FAIL
                reasons.append(
                    f"cpu_fallback_executions={out.cpu_fallback_executions} > 0 "
                    f"on must_execute_on_gpu attempt"
                )
            elif out.native_executions < ob.min_native_executions:
                exec_v = Verdict.MISS
                reasons.append(
                    f"native_executions={out.native_executions} < "
                    f"required min_native_executions={ob.min_native_executions}"
                )

        # 3. Coverage axis
        cov_v = Verdict.PASS
        if ob.required_variants_any:
            matched = any(
                _variant_matches(obs, req)
                for obs in out.observed_variants
                for req in ob.required_variants_any
            )
            if not matched:
                cov_v = Verdict.MISS
                reasons.append(
                    "required variant witness not hit: expected any of "
                    f"{list(ob.required_variants_any)}, observed {list(out.observed_variants)}"
                )

        # 4. Safety axis
        safe_v = Verdict.PASS
        if ob.require_sanitizer_clean or out.sanitizer_verdict is not None or out.sanitizer_hazards > 0:
            sv = (out.sanitizer_verdict or "").upper()
            if out.sanitizer_hazards > 0 or sv == "FAIL":
                safe_v = Verdict.FAIL
                reasons.append(
                    f"sanitizer failure (verdict={sv or 'NONE'}, hazards={out.sanitizer_hazards})"
                )
            elif sv == "INFRA":
                safe_v = Verdict.INFRA
                reasons.append("sanitizer infrastructure error")
            elif ob.require_sanitizer_clean and sv != "CLEAN":
                safe_v = Verdict.MISS
                reasons.append(
                    f"missing clean sanitizer evidence (observed {sv or 'NONE'})"
                )

        combined = _combine_verdicts((sem_v, exec_v, cov_v, safe_v))
        return ReconciledRecord(
            attempt_id=ob.attempt_id,
            verdict=combined,
            semantic_verdict=sem_v,
            execution_verdict=exec_v,
            coverage_verdict=cov_v,
            safety_verdict=safe_v,
            reasons=tuple(reasons),
            obligation=ob.to_dict(),
            outcome=out.to_dict(),
        )

    def reconcile(self) -> dict[str, Any]:
        """Reconcile all registered obligations 1:1 against recorded outcomes."""
        records: list[ReconciledRecord] = []
        missing_ids: list[str] = []

        for attempt_id, ob in self._obligations.items():
            rec = self._reconcile_one(ob)
            if rec.outcome is None:
                missing_ids.append(attempt_id)
            records.append(rec)

        unexpected_ids: list[str] = []
        for attempt_id, out in self._outcomes.items():
            if attempt_id not in self._obligations:
                unexpected_ids.append(attempt_id)
                records.append(
                    ReconciledRecord(
                        attempt_id=attempt_id,
                        verdict=Verdict.FAIL,
                        semantic_verdict=out.semantic_verdict,
                        execution_verdict=Verdict.FAIL,
                        coverage_verdict=Verdict.FAIL,
                        safety_verdict=Verdict.PASS,
                        reasons=("unexpected unregistered attempt_id",),
                        obligation=None,
                        outcome=out.to_dict(),
                    )
                )

        counts = Counter(r.verdict.value for r in records)
        count_map = {v.value: counts.get(v.value, 0) for v in Verdict}

        if not self._obligations:
            overall = Verdict.MISS
            empty_reason = "no obligations registered (empty suite fails closed)"
        else:
            overall = _combine_verdicts([r.verdict for r in records])
            empty_reason = ""

        by_verdict = {
            v.value: [r.attempt_id for r in records if r.verdict == v]
            for v in Verdict
        }

        report: dict[str, Any] = {
            "schema_version": 1,
            "suite": self.suite,
            "metadata": dict(self.metadata),
            "overall_verdict": overall.value,
            "passed": overall == Verdict.PASS and len(self._obligations) > 0,
            "registered_count": len(self._obligations),
            "recorded_count": len(self._outcomes),
            "missing_count": len(missing_ids),
            "unexpected_count": len(unexpected_ids),
            "counts": count_map,
            "missing_attempt_ids": missing_ids,
            "unexpected_attempt_ids": unexpected_ids,
            "failed_attempt_ids": by_verdict[Verdict.FAIL.value],
            "miss_attempt_ids": by_verdict[Verdict.MISS.value],
            "infra_attempt_ids": by_verdict[Verdict.INFRA.value],
            "unsupported_attempt_ids": by_verdict[Verdict.UNSUPPORTED.value],
            "reference_conflict_attempt_ids": by_verdict[Verdict.REFERENCE_CONFLICT.value],
            "records": [r.to_dict() for r in records],
        }
        if empty_reason:
            report["empty_suite_reason"] = empty_reason
        return report

    def write_report(self, path: str | Path) -> dict[str, Any]:
        """Reconcile and write a deterministic LF JSON evidence report."""
        report = self.reconcile()
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
        dst.write_text(payload, encoding="utf-8", newline="\n")
        return report

    def require_pass(self) -> dict[str, Any]:
        """Reconcile and raise ObligationViolationError on any non-PASS verdict."""
        report = self.reconcile()
        if not report["passed"]:
            bad = [
                f"{r['attempt_id']}={r['verdict']}({'; '.join(r['reasons'])})"
                for r in report["records"]
                if r["verdict"] != Verdict.PASS.value
            ]
            detail = "; ".join(bad) if bad else report.get("empty_suite_reason", "unknown failure")
            raise ObligationViolationError(
                f"Obligation suite {self.suite!r} failed closed with "
                f"{report['overall_verdict']}: {detail}",
                report,
            )
        return report


__all__ = [
    "AttemptObligation",
    "AttemptOutcome",
    "ObligationTracker",
    "ObligationViolationError",
    "ReconciledRecord",
    "Verdict",
]
