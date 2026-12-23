#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CLI & library runner for the Permanent Graduated General Bank.

Example:
    python3 -m verification.workloads.general_bank.run --device gpu:0 --tier synthetic
    python3 -m verification.workloads.general_bank.run --device gpu:0 --round r000_seed --disable-specializations
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Sequence

import duckdb

BANK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BANK_DIR.parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import read_status  # noqa: E402
from verification.workloads.general_bank.recipes import (  # noqa: E402
    MaterializedDataset,
    list_recipes,
    materialize_dataset,
    resolve_recipe,
)

DEFAULT_MANIFEST_PATH = BANK_DIR / "manifest.jsonl"
DEFAULT_SCHEMA_PATH = BANK_DIR / "schema.json"


@dataclass
class CaseExecutionResult:
    id: str
    round_id: str
    tier: str
    dataset_recipe: str
    family: str
    compare_mode: str
    must_execute_on_gpu: bool
    status: str
    row_count: int
    gpu_ms: float
    cpu_ms: float
    native_exec_delta: int
    cpu_fallback_delta: int
    selected_engine: str
    reason: str = ""


# ---------------------------------------------------------------------------
# Strict Zero-Dependency Manifest Schema Validation
# ---------------------------------------------------------------------------
def _validate_against_schema(entry: Any, schema: dict[str, Any], line_no: int) -> list[str]:
    errors: list[str] = []
    if not isinstance(entry, dict):
        return [f"line {line_no}: manifest entry must be a JSON object"]

    required = schema.get("required", [])
    props = schema.get("properties", {})
    for key in required:
        if key not in entry:
            errors.append(f"line {line_no}: missing required field {key!r}")

    if schema.get("additionalProperties") is False:
        extra = set(entry.keys()) - set(props.keys())
        if extra:
            errors.append(f"line {line_no}: unexpected extra fields {sorted(extra)}")

    for key, spec in props.items():
        if key not in entry:
            continue
        val = entry[key]
        expected_type = spec.get("type")
        if expected_type == "string":
            if not isinstance(val, str):
                errors.append(f"line {line_no}: field {key!r} must be string, got {type(val).__name__}")
                continue
            if "enum" in spec and val not in spec["enum"]:
                errors.append(f"line {line_no}: field {key!r}={val!r} not in {spec['enum']}")
            if "pattern" in spec and re.match(spec["pattern"], val) is None:
                errors.append(f"line {line_no}: field {key!r}={val!r} fails pattern {spec['pattern']!r}")
        elif expected_type == "boolean":
            if not isinstance(val, bool):
                errors.append(f"line {line_no}: field {key!r} must be boolean, got {type(val).__name__}")
        elif expected_type == "array":
            if not isinstance(val, list):
                errors.append(f"line {line_no}: field {key!r} must be array, got {type(val).__name__}")
                continue
            min_items = int(spec.get("minItems", 0))
            if len(val) < min_items:
                errors.append(f"line {line_no}: field {key!r} requires >= {min_items} items")
            item_spec = spec.get("items", {})
            item_pattern = item_spec.get("pattern")
            seen_items: set[Any] = set()
            for idx, item in enumerate(val):
                if item_spec.get("type") == "string" and not isinstance(item, str):
                    errors.append(f"line {line_no}: field {key!r}[{idx}] must be string")
                    continue
                if item_pattern and isinstance(item, str) and re.match(item_pattern, item) is None:
                    errors.append(
                        f"line {line_no}: field {key!r}[{idx}]={item!r} fails pattern {item_pattern!r}"
                    )
                if spec.get("uniqueItems") and item in seen_items:
                    errors.append(f"line {line_no}: duplicate item {item!r} in {key!r}")
                seen_items.add(item)
    return errors


def load_and_validate_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    bank_dir: Path = BANK_DIR,
) -> list[dict[str, Any]]:
    """Load `manifest.jsonl`, enforce `schema.json`, check unique IDs & SQL files."""
    if not schema_path.is_file():
        raise FileNotFoundError(f"Missing manifest schema: {schema_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest file: {manifest_path}")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    errors: list[str] = []
    bank_root = bank_dir.resolve()

    for line_no, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON ({exc})")
            continue

        schema_errs = _validate_against_schema(obj, schema, line_no)
        errors.extend(schema_errs)
        if schema_errs:
            continue

        cid = str(obj["id"])
        if cid in seen_ids:
            errors.append(f"line {line_no}: duplicate manifest id {cid!r}")
        seen_ids.add(cid)

        sql_rel = str(obj["sql_path"])
        if ".." in Path(sql_rel).parts or Path(sql_rel).is_absolute():
            errors.append(f"line {line_no}: illegal sql_path {sql_rel!r}")
        else:
            sql_file = (bank_root / sql_rel).resolve()
            if bank_root not in sql_file.parents or not sql_file.is_file():
                errors.append(f"line {line_no}: missing SQL file {sql_rel!r}")
            elif not sql_rel.startswith(f"rounds/{obj['round_id']}/"):
                errors.append(
                    f"line {line_no}: sql_path {sql_rel!r} does not match round_id {obj['round_id']!r}"
                )

        if obj["tier"] == "synthetic":
            round_recipes = list_recipes(bank_dir=bank_root, round_id=str(obj["round_id"]))
            if obj["dataset_recipe"] not in round_recipes:
                errors.append(
                    f"line {line_no}: unknown synthetic dataset_recipe {obj['dataset_recipe']!r} "
                    f"for round {obj['round_id']!r}"
                )
        entries.append(obj)

    if errors:
        raise ValueError("Manifest validation failed:\n  " + "\n  ".join(errors))
    return entries


# ---------------------------------------------------------------------------
# Strict Result Comparison (`exact` / `unordered` / `float_tol`)
# ---------------------------------------------------------------------------
def _cells_equal(av: Any, ev: Any, *, float_tol: bool) -> bool:
    if ev is None or av is None:
        return av is None and ev is None
    if isinstance(ev, float) and isinstance(av, float):
        if math.isnan(ev) or math.isnan(av):
            return math.isnan(av) and math.isnan(ev)
        if math.isinf(ev) or math.isinf(av):
            return av == ev
        if float_tol:
            return math.isclose(av, ev, rel_tol=1e-6, abs_tol=1e-6)
        return av == ev
    if isinstance(ev, Decimal) or isinstance(av, Decimal):
        return isinstance(av, Decimal) and isinstance(ev, Decimal) and av == ev
    return type(av) is type(ev) and av == ev


def _canonical_cell_key(v: Any) -> tuple[str, Any]:
    if v is None:
        return ("null", 0)
    if isinstance(v, float):
        if math.isnan(v):
            return ("float_nan", 0)
        if v == 0.0:
            return ("float", 0.0)
        return ("float", v)
    if isinstance(v, Decimal):
        return ("decimal", v)
    return (type(v).__name__, v)


def compare_results(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    compare_mode: str,
) -> str:
    """Return empty string on match, or concise failure diagnostic on mismatch."""
    if len(actual) != len(expected):
        return f"row count mismatch actual={len(actual)} != expected={len(expected)}"
    if compare_mode == "unordered":
        act_bag = Counter(tuple(_canonical_cell_key(c) for c in row) for row in actual)
        exp_bag = Counter(tuple(_canonical_cell_key(c) for c in row) for row in expected)
        if act_bag != exp_bag:
            missing = list((exp_bag - act_bag).elements())[:2]
            extra = list((act_bag - exp_bag).elements())[:2]
            return f"unordered multiset mismatch missing={missing!r} extra={extra!r}"
        return ""

    use_tol = compare_mode == "float_tol"
    for row_i, (ar, er) in enumerate(zip(actual, expected)):
        if len(ar) != len(er):
            return f"row {row_i} width mismatch actual={len(ar)} != expected={len(er)}"
        for col_i, (av, ev) in enumerate(zip(ar, er)):
            if not _cells_equal(av, ev, float_tol=use_tol):
                return (
                    f"row {row_i} col {col_i} mismatch actual={av!r} ({type(av).__name__}) "
                    f"!= expected={ev!r} ({type(ev).__name__})"
                )
    return ""


# ---------------------------------------------------------------------------
# Runner Core
# ---------------------------------------------------------------------------
def run_general_bank(
    *,
    device: str = "auto",
    tier: str = "synthetic",
    round_id: str | None = None,
    disable_specializations: bool = False,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    bank_dir: Path = BANK_DIR,
    clickbench_db: Path | None = None,
    keep_temp: bool = False,
) -> list[CaseExecutionResult]:
    entries = load_and_validate_manifest(manifest_path, schema_path, bank_dir)
    selected = [
        e
        for e in entries
        if (tier == "all" or e["tier"] == tier)
        and (round_id is None or e["round_id"] == round_id)
    ]
    if not selected:
        raise ValueError(
            f"No manifest entries matched filter tier={tier!r}, round_id={round_id!r}"
        )

    eff_device = device
    if eff_device == "auto":
        detected = detect_gpu_device()
        if detected is None:
            raise RuntimeError("No GPU device detected; pass --device explicitly")
        eff_device = detected

    tmp_dir = Path(tempfile.mkdtemp(prefix="tenzza_general_bank_"))
    results: list[CaseExecutionResult] = []
    results_by_idx: dict[int, CaseExecutionResult] = {}
    grouped_indices: dict[tuple[str, str, str, str], list[int]] = {}
    ds_order: list[tuple[str, str, str, str]] = []

    for idx, entry in enumerate(selected):
        e_tier = str(entry["tier"])
        e_round = str(entry["round_id"])
        e_recipe = str(entry["dataset_recipe"])
        e_setup = str(entry.get("setup_sql") or "")
        scope_round = ""
        if e_tier == "synthetic":
            desc = resolve_recipe(e_recipe, bank_dir=bank_dir, round_id=e_round)
            if desc.source_kind != "core":
                scope_round = e_round
        ds_key = (e_tier, scope_round, e_recipe, e_setup)
        if ds_key not in grouped_indices:
            grouped_indices[ds_key] = []
            ds_order.append(ds_key)
        grouped_indices[ds_key].append(idx)

    try:
        for ds_idx, ds_key in enumerate(ds_order):
            ds_tier, ds_round, ds_recipe, ds_setup = ds_key
            subdir = f"{ds_idx:03d}_{ds_tier}_{ds_round or 'core'}_{ds_recipe}"
            ds = materialize_dataset(
                ds_tier,
                ds_recipe,
                tmp_dir / subdir,
                device=eff_device,
                clickbench_db=clickbench_db,
                bank_dir=bank_dir,
                round_id=ds_round or None,
                setup_sql=ds_setup or None,
            )
            idxs = grouped_indices[ds_key]
            sql_by_idx = {
                i: (bank_dir / str(selected[i]["sql_path"])).read_text(encoding="utf-8").strip()
                for i in idxs
            }

            # Phase 1: Pure stock DuckDB CPU oracle (close before Tenzza connects so DuckDB
            # never sees two simultaneous connections to the same DB file with different configs).
            oracle_rows: dict[int, tuple[list[tuple[Any, ...]], float]] = {}
            cpu_con = duckdb.connect(str(ds.oracle_db), read_only=True, config={"threads": "2"})
            try:
                for i in idxs:
                    t_cpu = time.perf_counter()
                    expected = cpu_con.execute(sql_by_idx[i]).fetchall()
                    cpu_ms = (time.perf_counter() - t_cpu) * 1000.0
                    oracle_rows[i] = (expected, cpu_ms)
            finally:
                cpu_con.close()

            # Phase 2: TenzzaDB GPU candidate execution per mode.
            mode_groups: dict[str, list[int]] = {}
            for i in idxs:
                mode = "gpu" if bool(selected[i]["must_execute_on_gpu"]) else "auto"
                mode_groups.setdefault(mode, []).append(i)

            for mode, m_idxs in mode_groups.items():
                gpu_con = tenzza.connect(
                    str(ds.candidate_db),
                    mode=mode,
                    device=eff_device,
                    read_only=ds.read_only,
                    cpu_threads=2,
                )
                try:
                    if disable_specializations:
                        gpu_con.execute("SET tenzza_disable_specializations = true")
                    for i in m_idxs:
                        entry = selected[i]
                        sql = sql_by_idx[i]
                        expected, cpu_ms = oracle_rows[i]

                        before = read_status(gpu_con)
                        t_gpu = time.perf_counter()
                        try:
                            actual = gpu_con.execute(sql).fetchall()
                            gpu_ms = (time.perf_counter() - t_gpu) * 1000.0
                            after = read_status(gpu_con)
                        except Exception as exc:
                            gpu_ms = (time.perf_counter() - t_gpu) * 1000.0
                            after = read_status(gpu_con)
                            results_by_idx[i] = CaseExecutionResult(
                                id=str(entry["id"]),
                                round_id=str(entry["round_id"]),
                                tier=str(entry["tier"]),
                                dataset_recipe=str(entry["dataset_recipe"]),
                                family=str(entry["family"]),
                                compare_mode=str(entry["compare_mode"]),
                                must_execute_on_gpu=bool(entry["must_execute_on_gpu"]),
                                status="FAIL",
                                row_count=0,
                                gpu_ms=round(gpu_ms, 3),
                                cpu_ms=round(cpu_ms, 3),
                                native_exec_delta=int(after.get("native_query_executions", 0))
                                - int(before.get("native_query_executions", 0)),
                                cpu_fallback_delta=int(after.get("cpu_fallback_executions", 0))
                                - int(before.get("cpu_fallback_executions", 0)),
                                selected_engine=str(after.get("selected_engine", "")),
                                reason=f"execution_error: {exc}",
                            )
                            continue

                        native_delta = int(after["native_query_executions"]) - int(
                            before["native_query_executions"]
                        )
                        fallback_delta = int(after["cpu_fallback_executions"]) - int(
                            before["cpu_fallback_executions"]
                        )

                        reason = compare_results(actual, expected, str(entry["compare_mode"]))
                        if not reason and bool(entry["must_execute_on_gpu"]):
                            if fallback_delta != 0:
                                reason = (
                                    f"cpu_fallback_delta={fallback_delta} "
                                    f"(support_code={after.get('support_code')!r})"
                                )
                            elif native_delta <= 0:
                                reason = (
                                    f"native_query_executions_delta={native_delta} "
                                    f"(selected_engine={after.get('selected_engine')!r})"
                                )

                        results_by_idx[i] = CaseExecutionResult(
                            id=str(entry["id"]),
                            round_id=str(entry["round_id"]),
                            tier=str(entry["tier"]),
                            dataset_recipe=str(entry["dataset_recipe"]),
                            family=str(entry["family"]),
                            compare_mode=str(entry["compare_mode"]),
                            must_execute_on_gpu=bool(entry["must_execute_on_gpu"]),
                            status="PASS" if not reason else "FAIL",
                            row_count=len(actual),
                            gpu_ms=round(gpu_ms, 3),
                            cpu_ms=round(cpu_ms, 3),
                            native_exec_delta=native_delta,
                            cpu_fallback_delta=fallback_delta,
                            selected_engine=str(after.get("selected_engine", "")),
                            reason=reason,
                        )
                finally:
                    gpu_con.close()
        results = [results_by_idx[i] for i in range(len(selected))]
    finally:
        if not keep_temp:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run TenzzaDB Permanent Graduated General Bank against DuckDB CPU oracle"
    )
    parser.add_argument("--device", default="auto", help="Execution device (e.g., gpu:0, cuda:0)")
    parser.add_argument(
        "--tier",
        default="synthetic",
        choices=("synthetic", "tpch_sf1", "clickbench_100m", "all"),
        help="Workload tier filter",
    )
    parser.add_argument("--round", dest="round_id", default=None, help="Filter by round_id")
    parser.add_argument(
        "--disable-specializations",
        action="store_true",
        help="Enable SET tenzza_disable_specializations = true (Tier-1 general mode)",
    )
    parser.add_argument(
        "--clickbench-db",
        type=Path,
        default=None,
        help="Optional override path to ClickBench 100M DuckDB/.tzdb shell",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_general_bank(
        device=args.device,
        tier=args.tier,
        round_id=args.round_id,
        disable_specializations=args.disable_specializations,
        manifest_path=args.manifest,
        schema_path=args.schema,
        clickbench_db=args.clickbench_db,
        keep_temp=args.keep_temp,
    )
    passed = sum(1 for r in results if r.status == "PASS")
    failed = len(results) - passed

    for r in results:
        tag = f"[{r.status}]"
        detail = f" ({r.reason})" if r.reason else ""
        print(
            f"{tag} {r.id} [{r.tier}/{r.dataset_recipe}] rows={r.row_count} "
            f"gpu={r.gpu_ms:.2f}ms cpu={r.cpu_ms:.2f}ms "
            f"native={r.native_exec_delta} fb={r.cpu_fallback_delta}{detail}",
            flush=True,
        )

    summary = {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "tier": args.tier,
        "round_id": args.round_id,
        "disable_specializations": bool(args.disable_specializations),
        "results": [asdict(r) for r in results],
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Summary: {passed}/{len(results)} passed, {failed} failed.", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
