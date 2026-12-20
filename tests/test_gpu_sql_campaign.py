# SPDX-License-Identifier: Apache-2.0
"""End-to-end coverage feedback, oracle isolation, and process ledger checks."""
import json
import pytest

from verification.differential.__main__ import parse
from verification.differential.runner import run, read_records
from verification.differential.worker import run_case


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_feedback_uses_previous_round_and_records_only_new_tokens(tmp_path):
    base = tmp_path/"guided"
    args = parse(["--out", str(base), "--device", "cpu", "--families", "pipelines,joins",
                  "--guided", "2", "--rounds", "3", "--seeds", "11", "--rows", "33"])
    assert run(args) == 0
    history = read_records(base/"guided.jsonl")
    assert len(history) == 2
    seen = {t for p in read(base/"corpus.json") for t in p["new"]}
    for r in history:
        report = read(base/r["directory"]/"coverage.json")
        assert not report["integrity"]["issues"]
        assert report["runtime"]["native_rows"] == 0
        assert r["family"] in args.families
        assert list(report["sql"]["families"]) == [r["family"]]
        tokens = {t for p in report["guidance"]["targets"] for t in p["tokens"]}
        assert set(r["new"]) == tokens - seen
        seen |= tokens
        assert r["total"] == len(seen)
    assert read(base/"guided.json")["total"] == len(seen)
    with pytest.raises(FileExistsError):
        run(args)


def test_target_and_covering_do_not_confuse_configuration_with_execution(tmp_path):
    args = parse(["--out", str(tmp_path), "--device", "cpu", "--families", "targeted",
                  "--budgets", "0,256,1024", "--cover-strength", "3",
                  "--target", '{"join":{"build_rows":100,"probe_rows":1000,"match_ratio":0.8,'
                  '"duplicate_per_matched_build_key":4},"filter":{"target_selectivity":0.2},'
                  '"aggregate":{"groups":32}}'])
    assert run(args) == 0
    here = next(tmp_path.glob("seed*"))
    target = read(here/"fixture.json")["target"]
    assert target["actual"]["join"]["output_rows"] == 3200
    assert target["actual"]["aggregate"]["input_rows"] == 640
    panel = read(here/"covering.json")
    assert panel["planned"]["missing"] == 0
    assert panel["observed"]["covered"] == 0


def test_worker_rejects_stale_plans():
    import duckdb
    from verification.differential.numeric import _Trace
    from verification.differential.oracle import answer
    with duckdb.connect(config={"threads": 1}) as con:
        c = dict(family="expressions", sql="SELECT 1", ordered=False, strict=True, require_device=True)
        expected = answer(con, c["sql"])
        for delta in (0, 1, 2):
            trace = _Trace(con, captured_plans=delta, previous_plan_json='{"op":"old"}',
                           last_plan_json='{"op":"current"}')
            r = run_case(trace, c, expected, "strict")
            assert r["last_plan"] == ({"op": "current"} if delta == 1 else None)
            assert r["plan_captures"] == delta


def test_mutation_feedback_and_fresh_truth(tmp_path):
    pytest.importorskip("sqlglot")
    args = parse(["--out", str(tmp_path), "--device", "cpu", "--families", "targeted",
                  "--mutations", "8", "--guided", "1"])
    assert run(args) == 0
    for folder in (tmp_path, tmp_path/"round-00001"):
        here = next(folder.glob("seed*"))
        cases = read(here/"cases.json")
        mutations = [c for c in cases if c["family"] == "mutation"]
        assert len(mutations) == 8
        assert all(c["mutation"]["source_sql"] != c["sql"] for c in mutations)
        oracle = read_records(here/"oracle.jsonl")
        assert all(r.get("hash") for r in oracle)


def test_empty_table_is_not_a_data_path_witness(tmp_path):
    from verification.differential.coverage import _Round
    from verification.differential.registry import build_registry
    from verification.differential.runner import ROOT, save
    save(tmp_path/"manifest.json", {})
    audit = _Round(tmp_path, build_registry(ROOT))
    name = sorted(audit.matrix)[0]
    case = dict(id="q", family="type_matrix", name=name, sql_sha="x", sql="SELECT 1")
    audit.sql_seen["x"] = {}
    row = dict(result="PASS", native=1, route="native_plan", engine="tenzza", children=0,
               fallback=0, rg_fallback=0, host_rows={}, count=1)
    for n, count in [(0, 1), (7, 0), (7, 1)]:
        fixture = dict(profile="uniform", rows=n, table_rows={"op_types": n})
        audit.add(case, fixture, {"status": "ok"}, dict(row, count=count),
                  {"device": "cuda:0"}, "synthetic")
        result = audit.report()["sql"]["type_matrix"]
        assert result["native_query_passes"] == [name]
        assert bool(result["native_nonempty_inputs"]) == bool(n)
        assert bool(result["native_nonempty_inputs_and_results"]) == bool(n and count)
