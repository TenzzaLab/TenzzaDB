# SPDX-License-Identifier: Apache-2.0
"""Instrumented GPU hazard sentinel runner (Compute Sanitizer + ObligationTracker).

Runs isolated subprocesses under NVIDIA Compute Sanitizer (``memcheck``,
``synccheck``, ``racecheck --racecheck-report all``, and optional ``initcheck``)
with an external process-group timeout watchdog, log preservation, exact DuckDB
CPU parity checks, positive native GPU launch witnesses, and strict 1:1
evidence reconciliation via ``verification.core.obligations.ObligationTracker``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.gpu_probe import (  # noqa: E402
    is_gpu_available,
    is_gpu_device,
    resolve_device,
)
from verification.core.obligations import (  # noqa: E402
    AttemptOutcome,
    ObligationTracker,
    Verdict,
)
from verification.differential import physical  # noqa: E402
from verification.safety import wave  # noqa: E402
from verification.safety.triggers import (  # noqa: E402
    TRIGGER_SPECS,
    load_required_manifest,
    prepare_trigger_fixture,
)


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate an entire subprocess group cleanly (POSIX) or kill proc."""
    if os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            proc.kill()
    else:
        proc.kill()


def _parse_hazard_count(tool: str, log_path: Path) -> int:
    if not log_path.is_file():
        return 0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if tool == "racecheck":
        haz = [int(x) for x in re.findall(r"RACECHECK SUMMARY:\s*(\d+)\s+hazard", text)]
        det = [
            int(e) + int(w)
            for e, w in re.findall(
                r"RACECHECK SUMMARY:\s*\d+\s+hazard[^(]*\(\s*(\d+)\s+error[s]?,\s*(\d+)\s+warning[s]?\s*\)",
                text,
            )
        ]
        errs = [int(x) for x in re.findall(r"ERROR SUMMARY:\s*(\d+)\s+error", text)]
        explicit = len(
            re.findall(
                r"^\s*=+\s*(?:Error|Warning):\s*Race reported",
                text,
                re.MULTILINE | re.IGNORECASE,
            )
        )
        return max(sum(haz), sum(det), sum(errs), explicit)
    errs = [int(x) for x in re.findall(r"ERROR SUMMARY:\s*(\d+)\s+error", text)]
    return sum(errs)


def _run_isolated_attempt(
    *,
    trigger_id: str,
    tool: str,
    workdir: Path,
    out_dir: Path,
    device: str,
    timeout_sec: int,
) -> AttemptOutcome:
    attempt_id = f"{trigger_id}__{tool}"
    attempt_dir = out_dir / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=True)

    log_file = attempt_dir / f"{tool}.log"
    if log_file.exists():
        log_file.unlink()
    result_json = attempt_dir / "worker_result.json"
    result_json.unlink(missing_ok=True)
    stdout_log = attempt_dir / "stdout.log"
    stderr_log = attempt_dir / "stderr.log"

    prefix = physical.sanitizer_prefix(tool, log_file)
    worker_cmd = [
        sys.executable,
        "-m",
        "verification.safety.triggers",
        "--trigger",
        trigger_id,
        "--workdir",
        str(workdir),
        "--device",
        device,
        "--result-json",
        str(result_json),
    ]
    cmd = prefix + worker_cmd

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    py_entries = [str(PROJECT_ROOT), str(PROJECT_ROOT / "python")]
    if existing_pp:
        py_entries.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_entries)

    t0 = time.monotonic()
    timed_out = False
    stdout_text = ""
    stderr_text = ""
    returncode = -1

    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=(os.name == "posix"),
    )
    try:
        stdout_text, stderr_text = proc.communicate(timeout=timeout_sec)
        returncode = int(proc.returncode or 0)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
        try:
            out_tail, err_tail = proc.communicate(timeout=5)
            stdout_text = out_tail or ""
            stderr_text = err_tail or ""
        except subprocess.TimeoutExpired:
            pass
        returncode = 124

    duration_s = round(time.monotonic() - t0, 3)
    stdout_log.write_text(stdout_text, encoding="utf-8", newline="\n")
    stderr_log.write_text(stderr_text, encoding="utf-8", newline="\n")

    if timed_out:
        return AttemptOutcome(
            attempt_id=attempt_id,
            semantic_verdict=Verdict.FAIL,
            route="timeout",
            native_executions=0,
            cpu_fallback_executions=0,
            sanitizer_verdict="FAIL",
            sanitizer_hazards=max(1, _parse_hazard_count(tool, log_file)),
            duration_s=duration_s,
            reason=f"watchdog timeout after {timeout_sec}s; logs preserved under {attempt_dir}",
            details={
                "tool": tool,
                "returncode": returncode,
                "log_file": str(log_file),
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
            },
        )

    san_eval = physical.sanitizer_result(tool, log_file, returncode)
    hazards = _parse_hazard_count(tool, log_file)
    if san_eval["status"] == "CLEAN":
        san_verdict = "CLEAN"
    elif san_eval["failed"]:
        san_verdict = "FAIL"
    else:
        san_verdict = "UNOBSERVABLE"

    worker_data: dict[str, Any] = {}
    if result_json.is_file():
        try:
            worker_data = json.loads(result_json.read_text(encoding="utf-8"))
        except Exception:
            worker_data = {}

    if worker_data:
        sem_v = Verdict.PASS if worker_data.get("passed") else Verdict.FAIL
        route = str(worker_data.get("route") or "native_plan")
        native_execs = int(worker_data.get("native_executions", 0))
        fallback_execs = int(worker_data.get("cpu_fallback_executions", 0))
        variants = tuple(worker_data.get("observed_variants") or ())
        worker_reason = str(worker_data.get("reason") or "")
        if not wave.valid_worker(trigger_id, worker_data):
            sem_v = Verdict.FAIL
            worker_reason = f"{worker_reason} incomplete GPU launch evidence for {trigger_id}".strip()
    else:
        sem_v = Verdict.FAIL
        route = "worker_missing_output"
        native_execs = 0
        fallback_execs = 0
        variants = ()
        worker_reason = (
            f"worker exited with rc={returncode} without writing {result_json.name}"
        )

    reasons: list[str] = []
    if worker_reason:
        reasons.append(worker_reason)
    if san_verdict != "CLEAN":
        reasons.append(f"{tool}: {san_eval.get('reason', san_verdict)}")

    return AttemptOutcome(
        attempt_id=attempt_id,
        semantic_verdict=sem_v,
        route=route,
        native_executions=native_execs,
        cpu_fallback_executions=fallback_execs,
        observed_variants=variants,
        sanitizer_verdict=san_verdict,
        sanitizer_hazards=hazards,
        duration_s=duration_s,
        reason="; ".join(reasons),
        details={
            "tool": tool,
            "returncode": returncode,
            "sanitizer_eval": san_eval,
            "log_file": str(log_file),
            "worker_result": str(result_json),
        },
    )


def run_safety_campaign(
    *,
    device: str = "gpu:0",
    tools: Sequence[str] | None = None,
    triggers: Sequence[str] | None = None,
    timeout_sec: int | None = None,
    out_dir: Path | None = None,
    keep_workdir: bool = False,
) -> dict[str, Any]:
    """Run the instrumented GPU hazard sentinel suite and return reconciled report."""
    manifest = load_required_manifest()
    selected_tools = list(tools) if tools is not None else list(manifest["default_tools"])
    for tool in selected_tools:
        if tool not in physical.SANITIZERS:
            raise ValueError(
                f"Unknown sanitizer tool {tool!r}; expected one of {physical.SANITIZERS}"
            )

    selected_triggers = (
        list(triggers) if triggers is not None else [t["id"] for t in manifest["triggers"]]
    )
    for tid in selected_triggers:
        if tid not in TRIGGER_SPECS:
            raise ValueError(
                f"Unknown safety trigger {tid!r}; expected one of {sorted(TRIGGER_SPECS)}"
            )

    eff_timeout = int(
        timeout_sec if timeout_sec is not None else manifest.get("default_timeout_sec", 180)
    )
    resolved_device = resolve_device(device)

    report_dir = (
        Path(out_dir).resolve()
        if out_dir is not None
        else Path(tempfile.mkdtemp(prefix="tenzza-gpu-safety-"))
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    workdir = report_dir / "fixtures"
    workdir.mkdir(parents=True, exist_ok=True)

    tracker = ObligationTracker(
        suite="gpu_safety_sentinels",
        metadata={
            "requested_device": device,
            "resolved_device": resolved_device,
            "tools": selected_tools,
            "triggers": selected_triggers,
            "timeout_sec": eff_timeout,
            "report_dir": str(report_dir),
        },
    )

    for tid in selected_triggers:
        spec = TRIGGER_SPECS[tid]
        for tool in selected_tools:
            tracker.register(
                f"{tid}__{tool}",
                category=spec.category,
                must_execute_on_gpu=spec.must_execute_on_gpu,
                required_variants_any=spec.required_variants_any,
                min_native_executions=spec.min_native_executions,
                require_zero_cpu_fallback=True,
                require_sanitizer_clean=True,
                metadata={"trigger": tid, "tool": tool, "description": spec.description},
            )

    gpu_ok = is_gpu_device(resolved_device) and is_gpu_available(
        int(resolved_device.split(":")[1]) if ":" in resolved_device else 0
    )
    sanitizer_exe = shutil.which("compute-sanitizer")

    if not gpu_ok or sanitizer_exe is None:
        infra_reason = (
            f"GPU device unavailable ({device!r} -> {resolved_device!r})"
            if not gpu_ok
            else "compute-sanitizer is not installed or not on PATH"
        )
        for tid in selected_triggers:
            for tool in selected_tools:
                tracker.record(
                    AttemptOutcome(
                        attempt_id=f"{tid}__{tool}",
                        semantic_verdict=Verdict.INFRA,
                        route="infra_missing",
                        native_executions=0,
                        cpu_fallback_executions=0,
                        sanitizer_verdict="INFRA",
                        reason=infra_reason,
                    )
                )
        return tracker.write_report(report_dir / "safety_obligations.json")

    try:
        prepared_errors: dict[str, str] = {}
        for tid in selected_triggers:
            try:
                prepare_trigger_fixture(tid, workdir)
            except Exception as exc:
                prepared_errors[tid] = f"fixture preparation failed: {exc}"

        for tid in selected_triggers:
            for tool in selected_tools:
                if tid in prepared_errors:
                    tracker.record(
                        AttemptOutcome(
                            attempt_id=f"{tid}__{tool}",
                            semantic_verdict=Verdict.INFRA,
                            route="fixture_error",
                            native_executions=0,
                            cpu_fallback_executions=0,
                            sanitizer_verdict="INFRA",
                            reason=prepared_errors[tid],
                        )
                    )
                    continue

                outcome = _run_isolated_attempt(
                    trigger_id=tid,
                    tool=tool,
                    workdir=workdir,
                    out_dir=report_dir,
                    device=resolved_device,
                    timeout_sec=eff_timeout,
                )
                tracker.record(outcome)
    finally:
        if not keep_workdir and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)

    return tracker.write_report(report_dir / "safety_obligations.json")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    manifest = load_required_manifest()
    default_tools = ",".join(manifest["default_tools"])
    default_timeout = int(manifest.get("default_timeout_sec", 180))

    ap = argparse.ArgumentParser(
        description=(
            "Run isolated Compute Sanitizer GPU hazard sentinels "
            "(memcheck, synccheck, racecheck --racecheck-report all, optional initcheck)."
        )
    )
    ap.add_argument(
        "--device",
        default="gpu:0",
        help="Target GPU device (e.g. gpu:0, cuda:0, auto).",
    )
    ap.add_argument(
        "--tools",
        default=default_tools,
        help=(
            f"Comma-separated Compute Sanitizer tools (default: {default_tools}; "
            "supports memcheck,synccheck,racecheck,initcheck)."
        ),
    )
    ap.add_argument(
        "--triggers",
        default="all",
        help="Comma-separated trigger IDs or 'all'.",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=default_timeout,
        help=f"Per-attempt watchdog timeout in seconds (default: {default_timeout}).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Directory for sanitizer logs and safety_obligations.json report.",
    )
    ap.add_argument(
        "--keep-workdir",
        action="store_true",
        help="Retain generated DuckDB/.tzdb/.parquet fixtures after run.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    tools = [t.strip() for t in str(args.tools).split(",") if t.strip()]
    if args.triggers.strip().lower() == "all":
        triggers = None
    else:
        triggers = [t.strip() for t in str(args.triggers).split(",") if t.strip()]

    report = run_safety_campaign(
        device=args.device,
        tools=tools,
        triggers=triggers,
        timeout_sec=args.timeout,
        out_dir=args.out,
        keep_workdir=args.keep_workdir,
    )
    summary = {
        "suite": report["suite"],
        "overall_verdict": report["overall_verdict"],
        "passed": report["passed"],
        "registered_count": report["registered_count"],
        "counts": report["counts"],
        "failed_attempt_ids": report["failed_attempt_ids"],
        "miss_attempt_ids": report["miss_attempt_ids"],
        "infra_attempt_ids": report["infra_attempt_ids"],
        "report_dir": report["metadata"].get("report_dir"),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
