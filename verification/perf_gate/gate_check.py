# SPDX-License-Identifier: Apache-2.0
"""Unified M1 performance gate evaluator (fail-closed on any regression)."""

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
DEFAULT_39Q_MIN_GM_SPEEDUP = 15.5
DEFAULT_RANDOM30Q_MAX_HOT_GM_MS = 31.0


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
    max_cold_s: float = DEFAULT_43Q_MAX_COLD_S,
    max_hot_ms: float = DEFAULT_43Q_MAX_HOT_MS,
    max_vram_gib: float = DEFAULT_43Q_MAX_VRAM_GIB,
    min_gm_speedup: float = DEFAULT_39Q_MIN_GM_SPEEDUP,
    max_random_hot_gm_ms: float = DEFAULT_RANDOM30Q_MAX_HOT_GM_MS,
) -> dict[str, Any]:
    """Evaluate all supplied M1 performance gate reports and return structured verdict."""
    sections: list[dict[str, Any]] = []
    if report_43q is not None:
        sections.append(
            evaluate_43q(
                report_43q,
                max_cold_s=max_cold_s,
                max_hot_ms=max_hot_ms,
                max_vram_gib=max_vram_gib,
            )
        )
    if report_39q is not None:
        sections.append(evaluate_39q(report_39q, min_gm_speedup=min_gm_speedup))
    if report_random_30q is not None:
        sections.append(
            evaluate_random_30q(report_random_30q, max_hot_gm_ms=max_random_hot_gm_ms)
        )
    if not sections:
        raise ValueError("Provide at least one of --report-43q, --report-39q, or --report-random-30q")
    passed = all(sec["passed"] for sec in sections)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "gates": sections,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified M1 performance gate threshold checker.")
    p.add_argument("--report-43q", type=Path, default=None, help="JSON output from run_43q.py.")
    p.add_argument("--report-39q", type=Path, default=None, help="JSON output from run_39q_vs_ch.py.")
    p.add_argument(
        "--report-random-30q", type=Path, default=None, help="JSON output from run_random_30q.py."
    )
    p.add_argument("--max-cold-s", type=float, default=DEFAULT_43Q_MAX_COLD_S)
    p.add_argument("--max-hot-ms", type=float, default=DEFAULT_43Q_MAX_HOT_MS)
    p.add_argument("--max-vram-gib", type=float, default=DEFAULT_43Q_MAX_VRAM_GIB)
    p.add_argument("--min-gm-speedup", type=float, default=DEFAULT_39Q_MIN_GM_SPEEDUP)
    p.add_argument("--max-random-hot-gm-ms", type=float, default=DEFAULT_RANDOM30Q_MAX_HOT_GM_MS)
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
