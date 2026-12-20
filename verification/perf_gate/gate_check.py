# SPDX-License-Identifier: Apache-2.0
"""Unified M1/M2 performance gate evaluator & variant-drift detector (fail-closed)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.perf_gate.common import write_json_report

# Default M1 Clean-Cut Zero-Regression Thresholds
DEFAULT_43Q_MAX_COLD_S = 3.0
DEFAULT_43Q_MAX_HOT_MS = 240.0
DEFAULT_43Q_MAX_VRAM_GIB = 21.0
DEFAULT_M2_43Q_MAX_VRAM_GIB = 19.5
DEFAULT_39Q_MIN_GM_SPEEDUP = 15.5
DEFAULT_RANDOM30Q_MAX_HOT_GM_MS = 31.0

MILESTONE_PRESETS: dict[str, dict[str, float]] = {
    "M1": {
        "max_cold_s": DEFAULT_43Q_MAX_COLD_S,
        "max_hot_ms": DEFAULT_43Q_MAX_HOT_MS,
        "max_vram_gib": DEFAULT_43Q_MAX_VRAM_GIB,
        "min_gm_speedup": DEFAULT_39Q_MIN_GM_SPEEDUP,
        "max_random_hot_gm_ms": DEFAULT_RANDOM30Q_MAX_HOT_GM_MS,
    },
    "M2": {
        "max_cold_s": DEFAULT_43Q_MAX_COLD_S,
        "max_hot_ms": DEFAULT_43Q_MAX_HOT_MS,
        "max_vram_gib": DEFAULT_M2_43Q_MAX_VRAM_GIB,
        "min_gm_speedup": DEFAULT_39Q_MIN_GM_SPEEDUP,
        "max_random_hot_gm_ms": DEFAULT_RANDOM30Q_MAX_HOT_GM_MS,
    },
}


def resolve_milestone_thresholds(
    milestone: str | None = None,
    *,
    max_cold_s: float | None = None,
    max_hot_ms: float | None = None,
    max_vram_gib: float | None = None,
    min_gm_speedup: float | None = None,
    max_random_hot_gm_ms: float | None = None,
) -> dict[str, float]:
    """Resolve gate thresholds from a milestone preset (M1/M2) with optional overrides."""
    key = (milestone or "M1").strip().upper()
    if key not in MILESTONE_PRESETS:
        raise ValueError(f"Unsupported milestone preset {milestone!r}; expected one of {sorted(MILESTONE_PRESETS)}")
    base = dict(MILESTONE_PRESETS[key])
    overrides = {
        "max_cold_s": max_cold_s,
        "max_hot_ms": max_hot_ms,
        "max_vram_gib": max_vram_gib,
        "min_gm_speedup": min_gm_speedup,
        "max_random_hot_gm_ms": max_random_hot_gm_ms,
    }
    for field, val in overrides.items():
        if val is not None:
            base[field] = float(val)
    return base


def _extract_variant_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract normalized per-query physical_variant & profiler node chosen_variant signatures."""
    out: dict[str, dict[str, Any]] = {}
    queries = report.get("queries")
    if isinstance(queries, list):
        for idx, entry in enumerate(queries, start=1):
            if not isinstance(entry, dict):
                continue
            raw_id = entry.get("query_id")
            if raw_id is None:
                raw_id = entry.get("qid")
            qkey = str(raw_id) if raw_id is not None else str(idx)
            phys_var = str(entry.get("physical_variant", "") or "").strip()
            node_variants: list[tuple[str, str]] = []
            prof = entry.get("profile")
            if isinstance(prof, dict) and isinstance(prof.get("nodes"), list):
                for node in prof["nodes"]:
                    if not isinstance(node, dict):
                        continue
                    op = str(node.get("op_name", "") or "").strip()
                    cv = str(node.get("chosen_variant", "") or "").strip()
                    if cv:
                        node_variants.append((op, cv))
            elif isinstance(entry.get("profile_variants"), list):
                for cv in entry["profile_variants"]:
                    s = str(cv or "").strip()
                    if s:
                        node_variants.append(("", s))
            out[qkey] = {
                "physical_variant": phys_var,
                "node_variants": node_variants,
            }
        return out

    variants_obj = report.get("variants") if isinstance(report.get("variants"), dict) else report
    if isinstance(variants_obj, dict):
        for qkey, val in variants_obj.items():
            if qkey in ("benchmark", "created", "milestone", "queries_total"):
                continue
            if isinstance(val, str):
                out[str(qkey)] = {"physical_variant": val.strip(), "node_variants": []}
            elif isinstance(val, dict):
                phys_var = str(val.get("physical_variant", "") or "").strip()
                raw_nodes = val.get("node_variants") or []
                node_variants = [
                    (str(item[0]), str(item[1]))
                    if isinstance(item, (list, tuple)) and len(item) == 2
                    else ("", str(item))
                    for item in raw_nodes
                ]
                out[str(qkey)] = {
                    "physical_variant": phys_var,
                    "node_variants": node_variants,
                }
    return out


def detect_variant_drift(
    baseline_report: dict[str, Any],
    current_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare selected physical & profiler node variants against a baseline report."""
    base_map = _extract_variant_map(baseline_report)
    curr_map = _extract_variant_map(current_report)
    drifts: list[dict[str, Any]] = []
    compared = 0

    for qkey, base_sig in base_map.items():
        if qkey not in curr_map:
            drifts.append(
                {
                    "query": qkey,
                    "scope": "missing_query",
                    "baseline": base_sig["physical_variant"],
                    "current": None,
                }
            )
            continue
        compared += 1
        curr_sig = curr_map[qkey]
        base_phys = base_sig["physical_variant"]
        curr_phys = curr_sig["physical_variant"]
        if base_phys and curr_phys != base_phys:
            drifts.append(
                {
                    "query": qkey,
                    "scope": "physical_variant",
                    "baseline": base_phys,
                    "current": curr_phys,
                }
            )
        base_nodes = base_sig["node_variants"]
        curr_nodes = curr_sig["node_variants"]
        if base_nodes and curr_nodes != base_nodes:
            drifts.append(
                {
                    "query": qkey,
                    "scope": "profile_nodes",
                    "baseline": [list(pair) for pair in base_nodes],
                    "current": [list(pair) for pair in curr_nodes],
                }
            )

    checks: list[dict[str, Any]] = []
    _check(
        checks,
        "variant_drift.zero_unexpected_changes",
        len(drifts) == 0,
        len(drifts),
        "== 0",
    )
    return {
        "gate": "variant_drift",
        "passed": len(drifts) == 0,
        "queries_compared": compared,
        "drift_count": len(drifts),
        "drifts": drifts,
        "checks": checks,
    }


def _check(checks: list[dict[str, Any]], name: str, passed: bool, observed: Any, limit: str) -> None:
    checks.append({
        "check": name,
        "passed": bool(passed),
        "observed": observed,
        "threshold": limit,
    })


def evaluate_43q(
    report: dict[str, Any],
    *,
    max_cold_s: float = DEFAULT_43Q_MAX_COLD_S,
    max_hot_ms: float = DEFAULT_43Q_MAX_HOT_MS,
    max_vram_gib: float = DEFAULT_43Q_MAX_VRAM_GIB,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    q_total = int(report.get("queries_total", 0) or 0)
    q_pass = int(report.get("queries_passed", 0) or 0)
    gpu_exec = int(report.get("gpu_cases_executed", 0) or 0)
    cold_s = float(report.get("cold_sum_s", float("inf")))
    hot_ms = float(report.get("hot_sum_ms", float("inf")))
    vram_gib = float(report.get("peak_vram_gib", float("inf")))
    ev_before = int(report.get("evictions_before", -1))
    ev_after = int(report.get("evictions_after", -1))

    _check(checks, "43q.queries_passed", q_total == 43 and q_pass == 43, f"{q_pass}/{q_total}", "43/43")
    req_gpu = (q_total if report.get("mode", "gpu") == "gpu" else 1)
    _check(checks, "43q.gpu_cases_executed", gpu_exec >= req_gpu and gpu_exec > 0, gpu_exec, f">= {req_gpu}")
    _check(checks, "43q.cold_sum_s", cold_s <= max_cold_s, cold_s, f"<= {max_cold_s} s")
    _check(checks, "43q.hot_sum_ms", hot_ms <= max_hot_ms, hot_ms, f"<= {max_hot_ms} ms")
    _check(checks, "43q.peak_vram_gib", vram_gib <= max_vram_gib, vram_gib, f"<= {max_vram_gib} GiB")
    _check(
        checks,
        "43q.evictions_zero",
        ev_before == 0 and ev_after == 0,
        f"{ev_before}->{ev_after}",
        "0->0",
    )
    return {"gate": "43q", "passed": all(c["passed"] for c in checks), "checks": checks}


def evaluate_39q(
    report: dict[str, Any],
    *,
    min_gm_speedup: float = DEFAULT_39Q_MIN_GM_SPEEDUP,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    q_total = int(report.get("queries_total", 0) or 0)
    q_pass = int(report.get("queries_passed", 0) or 0)
    gpu_exec = int(report.get("gpu_cases_executed", 0) or 0)
    gm = report.get("geomean_speedup")
    gm_val = float(gm) if gm is not None else 0.0

    _check(checks, "39q.queries_passed", q_total > 0 and q_pass == q_total, f"{q_pass}/{q_total}", f"{q_total}/{q_total}")
    req_gpu = (q_total if report.get("mode", "gpu") == "gpu" else 1)
    _check(checks, "39q.gpu_cases_executed", gpu_exec >= req_gpu and gpu_exec > 0, gpu_exec, f">= {req_gpu}")
    _check(checks, "39q.geomean_speedup", gm_val >= min_gm_speedup, gm_val, f">= {min_gm_speedup}x")
    return {"gate": "39q_vs_ch", "passed": all(c["passed"] for c in checks), "checks": checks}


def evaluate_random_30q(
    report: dict[str, Any],
    *,
    max_hot_gm_ms: float = DEFAULT_RANDOM30Q_MAX_HOT_GM_MS,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    q_total = int(report.get("queries_total", 0) or 0)
    q_pass = int(report.get("queries_passed", 0) or 0)
    gpu_exec = int(report.get("gpu_cases_executed", 0) or 0)
    hot_gm = report.get("hot_gm_ms")
    hot_gm_val = float(hot_gm) if hot_gm is not None else float("inf")
    ev_delta = int(report.get("evictions_delta", -1))

    _check(checks, "random_30q.queries_passed", q_total == 30 and q_pass == 30, f"{q_pass}/{q_total}", "30/30")
    req_gpu = (q_total if report.get("mode", "gpu") == "gpu" else 1)
    _check(checks, "random_30q.gpu_cases_executed", gpu_exec >= req_gpu and gpu_exec > 0, gpu_exec, f">= {req_gpu}")
    _check(checks, "random_30q.hot_gm_ms", hot_gm_val <= max_hot_gm_ms, hot_gm_val, f"<= {max_hot_gm_ms} ms")
    _check(checks, "random_30q.evictions_delta", ev_delta == 0, ev_delta, "== 0")
    return {"gate": "random_30q", "passed": all(c["passed"] for c in checks), "checks": checks}


def evaluate_gates(
    *,
    report_43q: dict[str, Any] | None = None,
    report_39q: dict[str, Any] | None = None,
    report_random_30q: dict[str, Any] | None = None,
    baseline_variants: dict[str, Any] | None = None,
    milestone: str | None = None,
    max_cold_s: float | None = None,
    max_hot_ms: float | None = None,
    max_vram_gib: float | None = None,
    min_gm_speedup: float | None = None,
    max_random_hot_gm_ms: float | None = None,
) -> dict[str, Any]:
    """Evaluate all supplied M1/M2 performance gate reports and optional variant-drift baseline."""
    thresholds = resolve_milestone_thresholds(
        milestone,
        max_cold_s=max_cold_s,
        max_hot_ms=max_hot_ms,
        max_vram_gib=max_vram_gib,
        min_gm_speedup=min_gm_speedup,
        max_random_hot_gm_ms=max_random_hot_gm_ms,
    )
    sections: list[dict[str, Any]] = []
    if report_43q is not None:
        sections.append(
            evaluate_43q(
                report_43q,
                max_cold_s=thresholds["max_cold_s"],
                max_hot_ms=thresholds["max_hot_ms"],
                max_vram_gib=thresholds["max_vram_gib"],
            )
        )
    if report_39q is not None:
        sections.append(evaluate_39q(report_39q, min_gm_speedup=thresholds["min_gm_speedup"]))
    if report_random_30q is not None:
        sections.append(
            evaluate_random_30q(
                report_random_30q, max_hot_gm_ms=thresholds["max_random_hot_gm_ms"]
            )
        )
    if baseline_variants is not None:
        candidates = [r for r in (report_43q, report_39q, report_random_30q) if r is not None]
        if not candidates:
            raise ValueError("--baseline-variants requires at least one current report to compare")
        base_bench = baseline_variants.get("benchmark")
        target = next(
            (r for r in candidates if base_bench and r.get("benchmark") == base_bench),
            candidates[0],
        )
        sections.append(detect_variant_drift(baseline_variants, target))
    if not sections:
        raise ValueError("Provide at least one of --report-43q, --report-39q, or --report-random-30q")
    passed = all(sec["passed"] for sec in sections)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "milestone": (milestone or "M1").strip().upper(),
        "thresholds": thresholds,
        "gates": sections,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified M1/M2 performance gate threshold checker.")
    p.add_argument("--report-43q", type=Path, default=None, help="JSON output from run_43q.py.")
    p.add_argument("--report-39q", type=Path, default=None, help="JSON output from run_39q_vs_ch.py.")
    p.add_argument(
        "--report-random-30q", type=Path, default=None, help="JSON output from run_random_30q.py."
    )
    p.add_argument(
        "--baseline-variants",
        type=Path,
        default=None,
        help="Optional baseline JSON report for physical/profiler variant-drift detection.",
    )
    p.add_argument(
        "--milestone",
        default="M1",
        choices=("M1", "M2"),
        help="Milestone threshold preset (M1: max_vram_gib=21.0; M2: max_vram_gib=19.5).",
    )
    p.add_argument("--max-cold-s", type=float, default=None)
    p.add_argument("--max-hot-ms", type=float, default=None)
    p.add_argument("--max-vram-gib", type=float, default=None)
    p.add_argument("--min-gm-speedup", type=float, default=None)
    p.add_argument("--max-random-hot-gm-ms", type=float, default=None)
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def _load(path: Path | None) -> dict[str, Any] | None:
        if path is None:
            return None
        return json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))

    verdict = evaluate_gates(
        report_43q=_load(args.report_43q),
        report_39q=_load(args.report_39q),
        report_random_30q=_load(args.report_random_30q),
        baseline_variants=_load(args.baseline_variants),
        milestone=args.milestone,
        max_cold_s=args.max_cold_s,
        max_hot_ms=args.max_hot_ms,
        max_vram_gib=args.max_vram_gib,
        min_gm_speedup=args.min_gm_speedup,
        max_random_hot_gm_ms=args.max_random_hot_gm_ms,
    )
    write_json_report(verdict, args.out)
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
