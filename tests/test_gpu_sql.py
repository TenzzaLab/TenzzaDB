# SPDX-License-Identifier: Apache-2.0
"""Fast CPU generator contracts, plus native checks on a configured GPU machine."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import sys

import duckdb
import pytest

from verification.differential.__main__ import parse
from verification.differential.cases import FAMILIES, enumerate_cases
from verification.differential.compare import compare_rows, encode
from verification.differential.data import build_database, PROFILES
from verification.differential.oracle import one_select, prepare
from verification.differential.runner import run
from verification.differential.worker import LIB, EXT
from verification.variants.harness import resolve_device


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.mark.parametrize("profile", PROFILES)
def test_seeded_sql_and_data(tmp_path, profile):
    """Same input, same queries. Independent references are checked even on CPU CI."""
    i = PROFILES.index(profile)
    seed = int(os.environ.get("TENZZA_SQL_SEED", "71747")) + i
    n = (257, 513, 65, 0, 1, 129, 2049, 257, 127, 63)[i % 10]
    db = tmp_path / "data.db"
    fixture = build_database(db, seed, profile, n)
    assert fixture["rows"] == n
    if profile in ("skew", "wide"):
        assert fixture == build_database(tmp_path/"again.db", seed, profile, n)
        other = build_database(tmp_path/"different.db", seed+1, profile, n)
        assert other["tables"]["src"]["row_digest"] != fixture["tables"]["src"]["row_digest"]
    cases = list(enumerate_cases(seed, "smoke", 3))
    assert cases == list(enumerate_cases(seed, "smoke", 3))
    assert set(FAMILIES) == {c["family"] for c in cases}
    assert {c["sql_sha"] for c in cases} != {c["sql_sha"] for c in enumerate_cases(seed+1, "smoke", 3)}
    history = tmp_path/"cpu.jsonl"
    prepare(db, cases, tmp_path/"truth.gz", history)
    records = [json.loads(s) for s in history.read_text(encoding="utf8").splitlines()]
    assert len(records) == len(cases)
    errors = [r for r in records if r["status"] == "invalid_reference"]
    assert not errors, (seed, profile, errors[:3])


def test_matrix_has_all_types_and_classes():
    from verification.differential import type_matrix
    queries = type_matrix.exhaustive()
    assert len(queries) == len({c.name for c in queries})
    assert {c.name for c in type_matrix.fixed()} <= {c.name for c in queries}
    names = {c.name for c in queries}
    operators = ("scan_filter", "expr_eval", "string_op", "grouped_agg", "ungrouped_agg",
                 "hash_join", "sort_topn", "window", "set_op", "limit_offset")
    types = {n.removesuffix("_scan_filter") for n in names if n.endswith("_scan_filter")}
    assert len(types) >= 33
    assert {f"{t}_{op}{suffix}" for t in types for op in operators
            for suffix in ("", "_renamed")} <= names


def test_comparison_enforces_types_duplicates_order_and_nulls():
    a, b = [1, None], [1, ""]
    assert compare_rows([a, b], [b, a], True)
    assert not compare_rows([a, b], [b, a], False)
    assert compare_rows([a, a, b], [a, b, b], False)
    assert compare_rows([[encode(True)]], [[encode(1)]], False)
    assert compare_rows([[encode(2**100)]], [[encode(2**100+1)]], True)
    assert not compare_rows([[encode(float("nan"))]], [[encode(float("nan"))]], True)
    assert not compare_rows([[encode(-0.0)]], [[encode(0.0)]], False)
    assert compare_rows([[encode(b"")]], [[encode(b"\x00")]], True)
    assert compare_rows([[encode([1, None])]], [[encode([None, 1])]], False)


def test_generator_rejects_writes_and_multiple_statements():
    with duckdb.connect(":memory:", config={"threads": "2"}) as con:
        one_select(con, "WITH t AS (SELECT 1) SELECT * FROM t")
        for sql in ("SELECT 1; SELECT 2", "DROP TABLE t", "SET threads=2", "DELETE FROM t"):
            with pytest.raises(ValueError):
                one_select(con, sql)


def test_sqlglot_rewrites(tmp_path):
    pytest.importorskip("sqlglot", reason="optional SQLGlot generator")
    args = parse(["--device", "cpu", "--families", "open_source", "--out", str(tmp_path/"ast"),
                  "--rounds", "24", "--rows", "129"])
    assert run(args) == 0
    assert _read(args.out/"summary.json")["distinct_sql"] >= 25


def test_differential_sql_on_gpu(tmp_path):
    device = resolve_device()
    if device == "cpu":
        pytest.skip("CPU-only environment. Use TENZZA_TEST_DEVICE=cuda:0 to require GPU execution.")
    args = parse(["--device", device, "--out", str(tmp_path/"gpu"), "--rounds", "2",
                  "--seeds", os.environ.get("TENZZA_SQL_SEED", "71747"), "--rows", "257"])
    for artifact in (LIB, EXT):
        assert (args.root/artifact).is_file(), f"Missing {artifact}. Run make build in the tested checkout."
    code = run(args)
    summary = _read(args.out/"summary.json")
    assert summary["gpu_runs"] == 2*summary["inputs"]
    assert summary["results"].get("PASS", 0) > 0
    failures = []
    for path in args.out.glob("*/*/failures.json"):
        for item in _read(path)[:5]:
            failures.append((item["id"], item.get("difference"), item.get("message"), item["case"]["sql"][:420]))
    assert code == 0, (failures, args.out)
