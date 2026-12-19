# SPDX-License-Identifier: Apache-2.0
"""Prepare pure DuckDB answers before any native extension is loaded."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import duckdb

from .compare import compare, digest, fetch


def one_select(con, sql):
    parsed = con.extract_statements(sql)
    if len(parsed) != 1 or parsed[0].type != duckdb.StatementType.SELECT:
        raise ValueError("The generator must produce one SELECT or WITH query")


def answer(con, sql):
    try:
        return fetch(con.execute(sql))
    except duckdb.Error as exc:
        return {"error": type(exc).__name__, "message": str(exc).splitlines()[0][:480]}


def _reference_conflict(con, case, expected, row):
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
    return case["family"] == "type_matrix" and case["name"].startswith(("blob_", "uuid_"))


def prepare(db: Path, cases, truth: Path, log: Path):
    failed = 0
    with duckdb.connect(str(db), read_only=True, config={"threads": "4"}) as con, \
            gzip.open(truth, "wt", encoding="utf8", compresslevel=1) as dst, \
            log.open("w", encoding="utf8") as history:
        con.execute("SET TimeZone='UTC'")
        con.execute("SET enable_external_access=false")
        for c in cases:
            row = {"id": c["id"], "status": "ok"}
            try:
                one_select(con, c["sql"])
                original = answer(con, c["sql"])
                expected = original
                if original.get("error") != c["error"]:
                    raise ValueError(f"Expected {c['error'] or 'success'}, observed {original.get('error', 'success')}: "
                                     + original.get("message", ""))
                if c["family"] == "numeric":
                    from .numeric import check_numeric
                    issue = check_numeric(c, original)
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
                        row.update(status="cpu_variance", difference=diff,
                                   original_hash=digest(original, c["ordered"]))
                row.update(hash=digest(expected, c["ordered"]), count=len(expected.get("rows", [])))
                dst.write(json.dumps([c["id"], expected], ensure_ascii=False, allow_nan=False) + "\n")
            except (ValueError, TypeError, duckdb.Error, OverflowError) as exc:
                failed += 1
                row.update(status="invalid_reference", difference=str(exc)[:630])
                dst.write(json.dumps([c["id"], None]) + "\n")
            history.write(json.dumps(row, ensure_ascii=False) + "\n")
            history.flush()
    return failed
