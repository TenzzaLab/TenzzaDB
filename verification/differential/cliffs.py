# SPDX-License-Identifier: Apache-2.0
"""Production dispatch cliff sweeps with 4-way exact oracle parity.

Sweeps production execution boundaries WITHOUT lowering production thresholds:
  1. Tile+-1 row-count tails: 255, 256, 257, 1023, 1024, 1025 rows
  2. E5 default row-count cliff: 500,001 rows (> 500,000 default threshold)
  3. E5 / Agg NDV cliffs:
       - B1 (<= 32 groups): 16, 32, and B1->B2 transition 33
       - B2 (512..65536 groups): 512, 65536
       - B3 (> 65536 up to 131072 groups): 65537, 131072
  4. Dict-lift cardinality cliffs:
       - Bitmask distinct boundary: 255, 256, 257 distinct values
       - 262K VARCHAR dict-lift boundary: 65535 vs 65537 distinct strings

Verifies exact 4-way parity:
    DuckDB CPU == Default GPU == Fresh-Process TENZZA_DISABLE_SPECIALIZATIONS=1 == Forced Variant
with positive native GPU execution witnesses (``native_query_executions > 0``,
``cpu_fallback_executions == 0``) reconciled via ``ObligationTracker``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.compare import compare  # noqa: E402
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
from verification.core.oracle import answer, read_status, scoped_env  # noqa: E402

TILE_TAIL_COUNTS: tuple[int, ...] = (255, 256, 257, 1023, 1024, 1025)
E5_PRODUCTION_ROWS: int = 500_001


@dataclass(frozen=True)
class CliffCase:
    """Declarative specification for one production dispatch cliff query."""

    case_id: str
    category: str
    sql: str
    forced_variant: str
    ordered: bool = False
    description: str = ""


def cliff_cases() -> tuple[CliffCase, ...]:
    """Return the complete catalog of production dispatch cliff cases."""
    cases: list[CliffCase] = []

    for n in TILE_TAIL_COUNTS:
        cases.append(
            CliffCase(
                case_id=f"tile_tail_{n}_ungrouped",
                category="tile_tail",
                sql=(
                    f"SELECT COUNT(*), COUNT(val), SUM(val), MIN(val), MAX(val), SUM(dec_v) "
                    f"FROM tile_{n}"
                ),
                forced_variant="agg.a0_tree_rle",
                description=f"Exact {n}-row tile+-1 boundary ungrouped agg",
            )
        )
        cases.append(
            CliffCase(
                case_id=f"tile_tail_{n}_grouped",
                category="tile_tail",
                sql=f"SELECT grp, COUNT(*), SUM(val), MIN(val), MAX(val) FROM tile_{n} GROUP BY grp",
                forced_variant="agg.a4_global_hash",
                description=f"Exact {n}-row tile+-1 boundary grouped agg",
            )
        )

    cases.extend(
        [
            CliffCase(
                case_id="e5_500001_ungrouped_threshold",
                category="row_count_e5_threshold",
                sql=(
                    "SELECT COUNT(*), COUNT(val), SUM(val), MIN(val), MAX(val), SUM(dec_v) "
                    "FROM cliff_500001 WHERE filt < 7"
                ),
                forced_variant="agg.a0_tree_rle",
                description="500,001 rows crossing default E5 500,000 threshold (Mode A0)",
            ),
            CliffCase(
                case_id="ndv_b1_16_groups",
                category="ndv_b1",
                sql=(
                    "SELECT g16, COUNT(*), SUM(val), MIN(val), MAX(val) "
                    "FROM cliff_500001 GROUP BY g16"
                ),
                forced_variant="agg.a1_smem_direct",
                description="E5 Mode B1 (<= 16 groups, 8-rep SMEM) on 500,001 rows",
            ),
            CliffCase(
                case_id="ndv_b1_32_groups",
                category="ndv_b1",
                sql=(
                    "SELECT g32, COUNT(*), SUM(val), MIN(val), MAX(val) "
                    "FROM cliff_500001 GROUP BY g32"
                ),
                forced_variant="agg.a1_smem_direct",
                description="E5 Mode B1 upper cliff (= 32 groups) on 500,001 rows",
            ),
            CliffCase(
                case_id="ndv_b1_to_b2_33_groups",
                category="ndv_b2",
                sql=(
                    "SELECT g33, COUNT(*), SUM(val), MIN(val), MAX(val) "
                    "FROM cliff_500001 GROUP BY g33"
                ),
                forced_variant="agg.a4_global_hash",
                description="B1->B2 transition cliff (33 groups) on 500,001 rows",
            ),
            CliffCase(
                case_id="ndv_b2_512_groups",
                category="ndv_b2",
                sql=(
                    "SELECT g512, COUNT(*), SUM(val), MIN(val), MAX(val) "
                    "FROM cliff_500001 GROUP BY g512"
                ),
                forced_variant="agg.a4_global_hash",
                description="E5 Mode B2 (512 groups) on 500,001 rows",
            ),
            CliffCase(
                case_id="ndv_b2_65536_groups",
                category="ndv_b2",
                sql=(
                    "SELECT COUNT(*), SUM(c), SUM(s), MIN(s), MAX(s) FROM ("
                    "SELECT g65536, COUNT(*) AS c, SUM(val) AS s "
                    "FROM cliff_500001 GROUP BY g65536)"
                ),
                forced_variant="agg.a4_global_hash",
                description="E5 Mode B2 upper boundary (65,536 groups) on 500,001 rows",
            ),
            CliffCase(
                case_id="ndv_b3_65537_groups",
                category="ndv_b3",
                sql=(
                    "SELECT COUNT(*), SUM(c), SUM(s), MIN(s), MAX(s) FROM ("
                    "SELECT g65537, COUNT(*) AS c, SUM(val) AS s "
                    "FROM cliff_500001 GROUP BY g65537)"
                ),
                forced_variant="agg.a5_radix_partitioned",
                description="E5 Mode B2->B3 boundary (65,537 groups) on 500,001 rows",
            ),
            CliffCase(
                case_id="ndv_b3_131072_groups",
                category="ndv_b3",
                sql=(
                    "SELECT COUNT(*), SUM(c), SUM(s), MIN(s), MAX(s) FROM ("
                    "SELECT g131072, COUNT(*) AS c, SUM(val) AS s "
                    "FROM cliff_500001 GROUP BY g131072)"
                ),
                forced_variant="agg.a5_radix_partitioned",
                description="E5 Mode B3 high-NDV (131,072 groups) on 500,001 rows",
            ),
            CliffCase(
                case_id="dict_lift_bitmask_distinct_255",
                category="dict_lift_bitmask",
                sql=(
                    "SELECT g16, COUNT(DISTINCT d255), COUNT(*) "
                    "FROM cliff_500001 GROUP BY g16"
                ),
                forced_variant="agg.a4_global_hash",
                description="Bitmask distinct cardinality cliff below boundary (255)",
            ),
            CliffCase(
                case_id="dict_lift_bitmask_distinct_256",
                category="dict_lift_bitmask",
                sql=(
                    "SELECT g16, COUNT(DISTINCT d256), COUNT(*) "
                    "FROM cliff_500001 GROUP BY g16"
                ),
                forced_variant="agg.a4_global_hash",
                description="Bitmask distinct cardinality cliff at boundary (256)",
            ),
            CliffCase(
                case_id="dict_lift_bitmask_distinct_257",
                category="dict_lift_bitmask",
                sql=(
                    "SELECT g16, COUNT(DISTINCT d257), COUNT(*) "
                    "FROM cliff_500001 GROUP BY g16"
                ),
                forced_variant="agg.a4_global_hash",
                description="Bitmask distinct cardinality cliff above boundary (257)",
            ),
            CliffCase(
                case_id="dict_lift_varchar_65535",
                category="dict_lift_262k",
                sql=(
                    "SELECT s65535, COUNT(*) AS c, SUM(val) AS s "
                    "FROM cliff_500001 GROUP BY s65535 "
                    "ORDER BY c DESC, s65535 ASC LIMIT 32"
                ),
                forced_variant="agg.a4_global_hash",
                ordered=True,
                description="VARCHAR dict-lift 65,535 cardinality boundary",
            ),
            CliffCase(
                case_id="dict_lift_varchar_65537",
                category="dict_lift_262k",
                sql=(
                    "SELECT s65537, COUNT(*) AS c, SUM(val) AS s "
                    "FROM cliff_500001 GROUP BY s65537 "
                    "ORDER BY c DESC, s65537 ASC LIMIT 32"
                ),
                forced_variant="agg.a4_global_hash",
                ordered=True,
                description="VARCHAR dict-lift 65,537 (262K tier) cardinality boundary",
            ),
        ]
    )
    return tuple(cases)


CLIFF_CASES: tuple[CliffCase, ...] = cliff_cases()


def build_cliffs_db(db_path: Path) -> Path:
    """Create the deterministic production cliff fixture DuckDB database."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    con = duckdb.connect(str(target), config={"threads": "2"})
    try:
        for n in TILE_TAIL_COUNTS:
            con.execute(
                f"""
                CREATE TABLE tile_{n} AS
                SELECT
                    i::BIGINT AS id,
                    CAST(i % 17 AS INTEGER) AS grp,
                    CASE WHEN i % 13 = 0 THEN NULL ELSE ((i * 29) % 1009 - 500)::BIGINT END AS val,
                    CASE
                        WHEN i % 19 = 0 THEN NULL
                        ELSE CAST(((i % 331) - 165) * 0.75 AS DECIMAL(18, 2))
                    END AS dec_v
                FROM range({n}) t(i)
                """
            )

        con.execute(
            f"""
            CREATE TABLE cliff_500001 AS
            SELECT
                i::BIGINT AS id,
                CAST(i % 16 AS INTEGER) AS g16,
                CAST(i % 32 AS INTEGER) AS g32,
                CAST(i % 33 AS INTEGER) AS g33,
                CAST(i % 512 AS INTEGER) AS g512,
                CAST(i % 65536 AS INTEGER) AS g65536,
                CAST(i % 65537 AS INTEGER) AS g65537,
                CAST(i % 131072 AS INTEGER) AS g131072,
                CAST(i % 255 AS INTEGER) AS d255,
                CAST(i % 256 AS INTEGER) AS d256,
                CAST(i % 257 AS INTEGER) AS d257,
                'k_' || CAST(i % 65535 AS VARCHAR) AS s65535,
                'k_' || CAST(i % 65537 AS VARCHAR) AS s65537,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    ELSE (((i * 17) % 10007) - 5000)::BIGINT
                END AS val,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    ELSE CAST(((i % 997) - 498) * 1.25 AS DECIMAL(18, 2))
                END AS dec_v,
                CAST(i % 10 AS INTEGER) AS filt
            FROM range({E5_PRODUCTION_ROWS}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return target


def _run_gpu_batch(
    db_path: Path,
    cases: Sequence[CliffCase],
    device: str,
    *,
    force_variants: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run all cliff cases on GPU and return per-case observed answer + telemetry."""
    results: dict[str, dict[str, Any]] = {}
    con = tenzza.connect(
        str(db_path),
        mode="gpu",
        device=device,
        required=True,
        read_only=True,
        cpu_threads=2,
    )
    try:
        con.execute("SET TimeZone='UTC'")
        for case in cases:
            env_updates: dict[str, str | None] = (
                {"TENZZA_FORCE_VARIANT": case.forced_variant}
                if force_variants
                else {"TENZZA_FORCE_VARIANT": None}
            )
            t0 = time.monotonic()
            before = read_status(con)
            with scoped_env(env_updates):
                obs = answer(con, case.sql)
            after = read_status(con)
            dur = round(time.monotonic() - t0, 4)

            native_delta = int(after.get("native_query_executions", 0)) - int(
                before.get("native_query_executions", 0)
            )
            fallback_delta = int(after.get("cpu_fallback_executions", 0)) - int(
                before.get("cpu_fallback_executions", 0)
            )
            results[case.case_id] = {
                "answer": obs,
                "native_delta": native_delta,
                "fallback_delta": fallback_delta,
                "physical_variant": str(after.get("physical_variant") or "").strip(),
                "kernel_tier": str(after.get("kernel_tier") or "").strip(),
                "last_error": str(after.get("last_error") or ""),
                "duration_s": dur,
            }
    finally:
        con.close()
    return results


def _run_nospec_subprocess(
    db_path: Path,
    case_ids: Sequence[str],
    device: str,
    out_json: Path,
    timeout_sec: int = 180,
) -> dict[str, dict[str, Any]]:
    """Run TENZZA_DISABLE_SPECIALIZATIONS=1 in a clean fresh Python subprocess."""
    env = os.environ.copy()
    env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    env.pop("TENZZA_FORCE_VARIANT", None)
    existing_pp = env.get("PYTHONPATH", "")
    py_entries = [str(PROJECT_ROOT), str(PROJECT_ROOT / "python")]
    if existing_pp:
        py_entries.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_entries)

    cmd = [
        sys.executable,
        "-m",
        "verification.differential.cliffs",
        "--worker-nospec",
        "--db",
        str(db_path),
        "--device",
        device,
        "--cases",
        ",".join(case_ids),
        "--out-json",
        str(out_json),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0 or not out_json.is_file():
        raise RuntimeError(
            f"Fresh-process TENZZA_DISABLE_SPECIALIZATIONS=1 worker failed "
            f"(rc={proc.returncode}): stdout={proc.stdout[-800:]!r} stderr={proc.stderr[-800:]!r}"
        )
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_cliff_sweep(
    *,
    device: str = "gpu:0",
    cases: Sequence[CliffCase] | None = None,
    workdir: Path | None = None,
    report_path: Path | None = None,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Run full 4-way dispatch cliff parity sweep and return ObligationTracker report."""
    selected = tuple(cases) if cases is not None else CLIFF_CASES
    resolved = resolve_device(device)
    temp_ctx = (
        tempfile.TemporaryDirectory(prefix="tenzza-cliffs-")
        if workdir is None
        else None
    )
    base_dir = Path(workdir).resolve() if workdir is not None else Path(temp_ctx.name)
    base_dir.mkdir(parents=True, exist_ok=True)

    tracker = ObligationTracker(
        suite="production_dispatch_cliffs",
        metadata={
            "requested_device": device,
            "resolved_device": resolved,
            "case_count": len(selected),
            "modes": ["default_gpu", "nospec_gpu", "forced_variant_gpu"],
        },
    )

    for case in selected:
        tracker.register(
            f"{case.case_id}__default_gpu",
            category=case.category,
            must_execute_on_gpu=True,
            min_native_executions=1,
            require_zero_cpu_fallback=True,
            metadata={"sql": case.sql, "mode": "default_gpu"},
        )
        tracker.register(
            f"{case.case_id}__nospec_gpu",
            category=case.category,
            must_execute_on_gpu=True,
            min_native_executions=1,
            require_zero_cpu_fallback=True,
            metadata={"sql": case.sql, "mode": "nospec_gpu"},
        )
        tracker.register(
            f"{case.case_id}__forced_variant_gpu",
            category=case.category,
            must_execute_on_gpu=True,
            required_variants_any=(case.forced_variant,),
            min_native_executions=1,
            require_zero_cpu_fallback=True,
            metadata={
                "sql": case.sql,
                "mode": "forced_variant_gpu",
                "forced_variant": case.forced_variant,
            },
        )

    try:
        gpu_ok = is_gpu_device(resolved) and is_gpu_available(
            int(resolved.split(":")[1]) if ":" in resolved else 0
        )
        if not gpu_ok:
            for case in selected:
                for mode_tag in ("default_gpu", "nospec_gpu", "forced_variant_gpu"):
                    tracker.record(
                        AttemptOutcome(
                            attempt_id=f"{case.case_id}__{mode_tag}",
                            semantic_verdict=Verdict.INFRA,
                            route="infra_missing",
                            reason=f"GPU unavailable ({device!r} -> {resolved!r})",
                        )
                    )
            return (
                tracker.write_report(report_path)
                if report_path is not None
                else tracker.reconcile()
            )

        db_path = build_cliffs_db(base_dir / "cliffs.db")

        # 1. Pure DuckDB CPU oracle
        oracle_answers: dict[str, dict[str, Any]] = {}
        cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
        try:
            cpu_con.execute("SET TimeZone='UTC'")
            for case in selected:
                ans = answer(cpu_con, case.sql)
                if ans.get("error"):
                    raise RuntimeError(
                        f"CPU oracle failed on cliff case {case.case_id}: {ans}"
                    )
                oracle_answers[case.case_id] = ans
        finally:
            cpu_con.close()

        # 2. Default GPU
        default_res = _run_gpu_batch(db_path, selected, resolved, force_variants=False)

        # 3. Fresh-process TENZZA_DISABLE_SPECIALIZATIONS=1 GPU
        nospec_res = _run_nospec_subprocess(
            db_path,
            [c.case_id for c in selected],
            resolved,
            base_dir / "nospec_results.json",
            timeout_sec=timeout_sec,
        )

        # 4. Forced Variant GPU
        forced_res = _run_gpu_batch(db_path, selected, resolved, force_variants=True)

        mode_batches = (
            ("default_gpu", default_res),
            ("nospec_gpu", nospec_res),
            ("forced_variant_gpu", forced_res),
        )
        for case in selected:
            expected = oracle_answers[case.case_id]
            for mode_tag, batch in mode_batches:
                obs_entry = batch[case.case_id]
                obs_ans = obs_entry["answer"]
                native_delta = int(obs_entry["native_delta"])
                fallback_delta = int(obs_entry["fallback_delta"])
                variant = str(obs_entry["physical_variant"])
                last_error = str(obs_entry["last_error"])

                errs: list[str] = []
                if obs_ans.get("error"):
                    errs.append(
                        f"SQL error ({mode_tag}): {obs_ans.get('error')}: {obs_ans.get('message', '')}"
                    )
                else:
                    diff = compare(expected, obs_ans, ordered=case.ordered)
                    if diff:
                        errs.append(f"CPU vs {mode_tag} parity mismatch: {diff}")
                if last_error:
                    errs.append(f"last_error={last_error!r}")

                tracker.record(
                    AttemptOutcome(
                        attempt_id=f"{case.case_id}__{mode_tag}",
                        semantic_verdict=Verdict.PASS if not errs else Verdict.FAIL,
                        route="native_plan" if fallback_delta == 0 else "AUTO_FALLBACK",
                        native_executions=max(0, native_delta),
                        cpu_fallback_executions=max(0, fallback_delta),
                        observed_variants=(variant,) if variant else (),
                        duration_s=float(obs_entry["duration_s"]),
                        reason="; ".join(errs),
                        details={
                            "mode": mode_tag,
                            "kernel_tier": obs_entry.get("kernel_tier", ""),
                            "physical_variant": variant,
                        },
                    )
                )

        return (
            tracker.write_report(report_path)
            if report_path is not None
            else tracker.reconcile()
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run TenzzaDB production dispatch cliff sweeps."
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--worker-nospec", action="store_true")
    ap.add_argument("--db", type=Path, default=None)
    ap.add_argument("--cases", default="all")
    ap.add_argument("--out-json", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    by_id = {c.case_id: c for c in CLIFF_CASES}
    if args.cases.strip().lower() == "all":
        selected = CLIFF_CASES
    else:
        selected = tuple(by_id[cid.strip()] for cid in args.cases.split(",") if cid.strip())

    if args.worker_nospec:
        if args.db is None or args.out_json is None:
            raise SystemExit("--worker-nospec requires --db and --out-json")
        res = _run_gpu_batch(
            args.db, selected, resolve_device(args.device), force_variants=False
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(res, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return 0

    report = run_cliff_sweep(
        device=args.device,
        cases=selected,
        report_path=args.report,
    )
    print(
        json.dumps(
            {
                "suite": report["suite"],
                "overall_verdict": report["overall_verdict"],
                "passed": report["passed"],
                "registered_count": report["registered_count"],
                "counts": report["counts"],
                "failed_attempt_ids": report["failed_attempt_ids"],
                "miss_attempt_ids": report["miss_attempt_ids"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
