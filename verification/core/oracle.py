# SPDX-License-Identifier: Apache-2.0
"""Shared DuckDB Oracle helpers and read-only tenzza_status()/storage_stats() readers."""

from __future__ import annotations

from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
from typing import Any, Iterator

import duckdb

from .compare import compare, digest, fetch

# Exact 26-column tenzza_status() schema (frozen in M1.3).
TENZZA_STATUS_COLUMNS: tuple[str, ...] = (
    "extension_version",
    "execution_mode",
    "required",
    "device",
    "engine_loaded",
    "gpu_available",
    "gpu_device_count",
    "active_cpu_threads",
    "max_cpu_cores",
    "native_query_executions",
    "cpu_fallback_executions",
    "native_physical_children",
    "selected_engine",
    "physical_variant",
    "kernel_tier",
    "operator_family",
    "support_code",
    "support_message",
    "expression_fusion_policy",
    "expression_fusion_selected",
    "captured_plans",
    "last_plan_json",
    "native_scan_time_ns",
    "native_append_time_ns",
    "native_compute_time_ns",
    "last_error",
)

# Exact 9-column tenzza_storage_stats() schema (frozen in M1.3).
TENZZA_STORAGE_STATS_COLUMNS: tuple[str, ...] = (
    "rg_pruned",
    "rg_loaded",
    "col_layout",
    "compressed_segs_loaded",
    "rg_scan_fallback_count",
    "eviction_count",
    "resident_bytes",
    "storage_backend",
    "io_transport",
)


def read_status(con: Any) -> dict[str, Any]:
    """Read the 26-column tenzza_status() snapshot without mutating execution telemetry."""
    if hasattr(con, "status") and callable(con.status):
        return dict(con.status())
    cur = con.execute("SELECT * FROM tenzza_status()")
    row = cur.fetchone()
    if row is None or not cur.description:
        return {}
    return dict(zip((col[0] for col in cur.description), row))


def read_storage_stats(con: Any) -> dict[str, Any]:
    """Read the 9-column tenzza_storage_stats() snapshot without mutating telemetry."""
    if hasattr(con, "storage_stats") and callable(con.storage_stats):
        return dict(con.storage_stats())
    cur = con.execute("SELECT * FROM tenzza_storage_stats()")
    row = cur.fetchone()
    if row is None or not cur.description:
        return {}
    return dict(zip((col[0] for col in cur.description), row))


@contextmanager
def scoped_env(updates: dict[str, str | None]) -> Iterator[None]:
    """Temporarily set or unset environment variables and restore previous values."""
    previous: dict[str, str | None] = {k: os.environ.get(k) for k in updates}
    try:
        for key, val in updates.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def sql_quote_path(path: str | os.PathLike[str]) -> str:
    """Escape single quotes for SQL string path literals."""
    return os.fspath(path).replace("'", "''")


def one_select(con: Any, sql: str) -> None:
    """Validate that SQL contains exactly one SELECT/WITH statement."""
    parsed = con.extract_statements(sql)
    if len(parsed) != 1 or parsed[0].type != duckdb.StatementType.SELECT:
        raise ValueError("The generator must produce one SELECT or WITH query")


def answer(con: Any, sql: str) -> dict[str, Any]:
    """Execute SQL on a pure DuckDB connection and return typed encoded rows or error."""
    try:
        return fetch(con.execute(sql))
    except duckdb.Error as exc:
        return {"error": type(exc).__name__, "message": str(exc).splitlines()[0][:480]}


def _reference_conflict(con: Any, case: dict[str, Any], expected: dict[str, Any], row: dict[str, Any]) -> bool:
    # Never attribute a new discrepancy to a residual existence join based
    # solely on SQL text. Verify the physical plan and a third CPU answer.
    mutation = case.get("mutation", {}).get("reference_kind")
    if case["family"] == "joins" or mutation == "residual_existence_pairs_v1":
        plan = con.execute("EXPLAIN " + case["sql"]).fetchone()[1]
        route = next((r for r in ("RIGHT_SEMI", "RIGHT_ANTI") if r in plan), None)
        if not route:
            return False
        con.execute("PRAGMA disable_optimizer")
        try:
            third = answer(con, case["sql"])
        finally:
            con.execute("PRAGMA enable_optimizer")
        if compare(expected, third, case["ordered"]):
            return False
        row.update(reference_plan=route, unoptimized_hash=digest(third, case["ordered"]))
        return True
    return case["family"] == "type_matrix" and (
        case["name"].startswith(("blob_", "uuid_"))
        or case["name"] in ("list_composite", "list_f64_composite")
    )


def prepare(db: Path, cases, truth: Path, log: Path, *, numeric_checker=None) -> int:
    """Prepare pure DuckDB answers before any native extension is loaded."""
    failed = 0
    with duckdb.connect(str(db), read_only=True, config={"threads": "4"}) as con, \
            gzip.open(truth, "wt", encoding="utf8", compresslevel=1) as dst, \
            log.open("w", encoding="utf8") as history:
        con.execute("SET TimeZone='UTC'")
        con.execute("SET enable_external_access=false")
        for c in cases:
            row: dict[str, Any] = {"id": c["id"], "status": "ok"}
            try:
                one_select(con, c["sql"])
                original = answer(con, c["sql"])
                expected = original
                if original.get("error") != c["error"]:
                    raise ValueError(
                        f"Expected {c['error'] or 'success'}, observed "
                        f"{original.get('error', 'success')}: "
                        + original.get("message", "")
                    )
                if c["family"] == "numeric":
                    checker = numeric_checker
                    if checker is None:
                        from verification.differential.numeric import check_numeric
                        checker = check_numeric
                    issue = checker(c, original)
                    if issue:
                        raise ValueError("High precision reference disagrees: " + issue)
                if c["reference"]:
                    one_select(con, c["reference"])
                    expected = answer(con, c["reference"])
                    if expected.get("error") != c["error"]:
                        raise ValueError("Independent reference failed: " + str(expected.get("message")))
                    diff = compare(expected, original, c["ordered"])
                    if diff:
                        if not _reference_conflict(con, c, expected, row):
                            raise ValueError("Reference disagreement: " + diff)
                        row.update(
                            status="cpu_variance",
                            difference=diff,
                            original_hash=digest(original, c["ordered"]),
                        )
                row.update(hash=digest(expected, c["ordered"]), count=len(expected.get("rows", [])))
                dst.write(json.dumps([c["id"], expected], ensure_ascii=False, allow_nan=False) + "\n")
            except (ValueError, TypeError, duckdb.Error, OverflowError) as exc:
                failed += 1
                row.update(status="invalid_reference", difference=str(exc)[:630])
                dst.write(json.dumps([c["id"], None]) + "\n")
            history.write(json.dumps(row, ensure_ascii=False) + "\n")
            history.flush()
    return failed


__all__ = [
    "TENZZA_STATUS_COLUMNS",
    "TENZZA_STORAGE_STATS_COLUMNS",
    "answer",
    "one_select",
    "prepare",
    "read_status",
    "read_storage_stats",
    "scoped_env",
    "sql_quote_path",
]
