# SPDX-License-Identifier: Apache-2.0
"""CPU-only replay contracts. Faults are confined to the injected test evaluator."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from dataclasses import asdict

import duckdb
import pytest

from verification.differential.compare import compare, fetch
from verification.differential.reduce import reduce_failure


def _json(path):
    return json.loads(path.read_text(encoding="utf8"))


def _case(sql, **meta):
    return {"id": "synthetic.r00017", "sql": sql, "reference": None, "ordered": False,
            "error": None, "strict": True, "require_device": False, "seed": 7621, **meta}


def _result(**kw):
    return {"result": "MISMATCH", "engine": "tenzza", "variant": "synthetic.aggregate",
            "route": "native_plan", "tier": "fused", "native": 1, "children": 0,
            "fallback": 0, "host_rows": {}, "evictions": 0, "rg_fallback": 0, **kw}


@pytest.fixture
def database(tmp_path):
    db = tmp_path / "source.db"
    with duckdb.connect(str(db), config={"threads": "4"}) as c:
        c.execute("""CREATE TABLE items(
            rid BIGINT NOT NULL, v INTEGER, padding BIGINT, label VARCHAR, payload BLOB);
            INSERT INTO items SELECT i, i::INTEGER-23, i*13, '##' || i::VARCHAR,
                CASE WHEN i=17 THEN unhex('00ff803b27') ELSE NULL END FROM range(43) rows(i);
            CREATE TABLE other AS SELECT i::BIGINT rid, -i amount FROM range(10) t(i);
            CHECKPOINT""")
    return db


def _corrupt(case, db, cfg):
    with duckdb.connect(str(db), read_only=True, config={"threads": "1"}) as c:
        expected = fetch(c.execute(case["sql"]))
    actual = deepcopy(expected)
    for row in actual["rows"]:
        if row[0] == 17:
            row[0] += 1
            break
    diff = compare(expected, actual, case["ordered"])
    return _result(result="MISMATCH" if diff else "PASS", count=len(actual["rows"]), difference=diff)


def test_real_cpu_fault_reduces_and_exports(database, tmp_path):
    case = _case("SELECT rid, padding, label FROM items WHERE rid>=0 AND rid<65")
    cfg = {"threads": 4, "cores": 4, "budget": 512, "mode": "strict", "profile": "nullable"}
    old = database.read_bytes()
    original = _corrupt(case, database, cfg)
    out = tmp_path/"repro"
    summary = reduce_failure(case, database, cfg, original, out, _corrupt, max_trials=48)
    assert summary["status"] == "reduced" and summary["reproduced"]
    assert 2 < summary["trials"] == len(summary["attempts"]) <= 48
    assert summary["attempts"][-1]["phase"] == "verify" and summary["attempts"][-1]["accepted"]
    assert summary["cfg"] == {**cfg, "threads": 1, "cores": 1, "budget": 256}
    assert summary["original_cfg"] == cfg and cfg["threads"] == 4
    assert summary["original_case"] == case and summary["case"]["seed"] == 7621
    assert summary["case"]["sql_sha"] == hashlib.sha256(summary["case"]["sql"].encode()).hexdigest()
    assert summary["after"] == {"items": {"rows": 1, "columns": {"rid": "BIGINT"}, "zeroed": []}}
    assert summary["original"] == original and database.read_bytes() == old
    assert _json(out/"reduction.json")["status"] == "reduced"
    assert _corrupt(summary["case"], out/"fixture.db", summary["cfg"])["result"] == "MISMATCH"
    for file, sha in summary["sha256"].items():
        assert hashlib.sha256((out/file).read_bytes()).hexdigest() == sha
    with duckdb.connect(":memory:", config={"threads": "1"}) as c:
        got = fetch(c.execute((out/"repro.sql").read_text(encoding="utf8")))
    assert got == _json(out/"expected.json") == {"types": ["NUMBER"], "rows": [[17]]}
    slt = (out/"regression.test").read_text(encoding="utf8")
    assert "statement ok" in slt and "query I rowsort" in slt and "\n----\n17\n" in slt
    with pytest.raises(FileExistsError):
        reduce_failure(case, database, cfg, original, out, _corrupt, 8)


def test_path_and_state_are_preserved(database, tmp_path):
    case = _case("SELECT rid FROM items")
    cfg = {"threads": 4, "cores": 4, "budget": 512, "mode": "strict"}

    def run(c, db, conf):
        with duckdb.connect(str(db), read_only=True, config={"threads": "1"}) as con:
            n = len(con.execute(c["sql"]).fetchall())
        # The same mismatch from an unrelated physical path is inadmissible.
        return _result(variant="agg.hot" if conf["threads"] > 1 else "agg.small",
                       host_rows={"sort": n if n >= 7 else 0},
                       evictions=2 if conf["budget"] > 256 else 0, rg_fallback=int(n >= 5),
                       spill_bytes=8*n if n >= 6 else 0, batch_count=2 if n >= 8 else 1,
                       count=n)

    report = reduce_failure(case, database, cfg, run(case, database, cfg), tmp_path/"repro", run, 56)
    assert report["reproduced"]
    assert report["cfg"]["threads"] == 4 and report["cfg"]["budget"] == 512
    assert report["cfg"]["cores"] == 1
    assert 8 <= report["after"]["items"]["rows"] < 43
    assert report["result"]["evictions"] > 0 and report["result"]["spill_bytes"] > 0
    assert report["result"]["batch_count"] == 2 and report["result"]["host_rows"]["sort"] > 0


@pytest.mark.parametrize("delta", [
    {"variant": "other"}, {"route": "duckdb"}, {"engine": "duckdb"},
    {"result": "PASS"}, {"host_rows": {"projection": 17}}, {"rg_fallback": 1},
    {"evictions": 1}, {"fallback": 1}, {"result": "ERROR", "error": "ParserException"},
])
def test_different_execution_never_counts_as_original_failure(database, tmp_path, delta):
    out = tmp_path/"missing"
    report = reduce_failure(_case("SELECT v FROM items"), database, {}, _result(), out,
                            lambda *_: _result(**delta), 10)
    assert report["status"] == "not_reproduced" and not report["reproduced"]
    assert report["trials"] == 1 and report["after"] == report["before"]
    assert not (out/"regression.test").exists()
    assert _json(out/"reduction.json")["result"] == _result(**delta)


@pytest.mark.parametrize("sql", [
    "SELECT absent FROM items", "SELECT FROM", "DROP TABLE items", "SELECT 1; SELECT 2",
])
def test_invalid_sql_is_rejected_before_evaluation(database, tmp_path, sql):
    def unexpected(*_):
        pytest.fail("invalid CPU reference reached the differential evaluator")
    out = tmp_path/"bad"
    result = reduce_failure(_case(sql), database, {}, _result(), out, unexpected, 6)
    assert result["status"] == "invalid_reference" and not result["reproduced"]
    assert result["attempts"][0]["invalid"]
    assert not (out/"query.sql").exists()


def test_stale_reference_and_invalid_simplifications_are_not_failures(database, tmp_path):
    case = _case("SELECT rid FROM items WHERE rid=17", reference="SELECT rid FROM items WHERE rid=3")
    result = reduce_failure(case, database, {}, _result(), tmp_path/"stale",
                            lambda *_: pytest.fail("stale reference ran"), 8)
    assert result["status"] == "invalid_reference"
    case["reference"] = "SELECT rid FROM items WHERE rid BETWEEN 17 AND 17"
    result = reduce_failure(case, database, {}, _corrupt(case, database, {}), tmp_path/"paired", _corrupt, 36)
    assert result["reproduced"] and result["case"]["reference"] == case["reference"]
    assert any("invalid" in r for r in result["attempts"])


def test_an_unstable_final_replay_is_retained_as_evidence(database, tmp_path):
    calls = []

    def evaluate(*args):
        calls.append(args)
        return _result(result="PASS" if len(calls) > 1 else "MISMATCH")

    out = tmp_path/"unstable"
    r = reduce_failure(_case("SELECT v FROM items"), database, {}, _result(), out, evaluate, 2)
    assert r["status"] == "unstable" and not r["reproduced"] and len(calls) == 2
    assert (out/"reduction.json").is_file() and not (out/"regression.test").exists()


@pytest.mark.parametrize("budget", [1, 3, 8])
def test_global_budget_counts_invalid_and_valid_attempts(database, tmp_path, budget):
    calls = []
    case = _case("SELECT rid, v FROM items WHERE rid>=0 AND v IS NOT NULL ORDER BY rid", ordered=True)

    def evaluate(c, db, cfg):
        calls.append(c)
        return _corrupt(c, db, cfg)

    r = reduce_failure(case, database, {"threads": 4}, _corrupt(case, database, {}), tmp_path/"budget",
                       evaluate, max_trials=budget)
    assert 1 <= len(calls) <= r["trials"] <= budget
    assert r["reproduced"]


def test_error_identity_and_boolean_coverage(database, tmp_path):
    case = _case("SELECT v FROM items")
    original = _result(result="ERROR", observed="OutOfRangeException")
    result = reduce_failure(case, database, {}, original, tmp_path/"wrong_error",
                            lambda *_: _result(result="ERROR", observed="ConversionException"), 5)
    assert not result["reproduced"]
    r = reduce_failure(case, database, {}, original, tmp_path/"same_error",
                       lambda *_: _result(result="ERROR", observed="OutOfRangeException"), 12)
    assert r["reproduced"] and r["signature"]["error"] == "OutOfRangeException"


def test_native_copy_keeps_binary_values(database, tmp_path):
    case = _case("SELECT payload FROM items WHERE payload IS NOT NULL")

    def run(c, db, _):
        with duckdb.connect(str(db), read_only=True, config={"threads": "1"}) as con:
            rows = con.execute(c["sql"]).fetchall()
        return _result(result="MISMATCH" if (b"\0\xff\x80;'",) in rows else "PASS")

    out = tmp_path/"binary"
    r = reduce_failure(case, database, {}, _result(), out, run, 48)
    assert r["reproduced"] and r["after"]["items"]["rows"] == 1
    with duckdb.connect(":memory:", config={"threads": "1"}) as con:
        assert con.execute((out/"repro.sql").read_text(encoding="utf8")).fetchall() == [(b"\0\xff\x80;'",)]
    assert not (out/"regression.test").exists()


def test_values_and_carrier_narrowing(database, tmp_path):
    case = _case("SELECT v FROM items")

    def run(c, db, _):
        with duckdb.connect(str(db), read_only=True, config={"threads": "1"}) as con:
            hit = con.execute(c["sql"]).fetchone() is not None
        return _result(result="MISMATCH" if hit else "PASS")

    out = tmp_path/"narrow"
    r = reduce_failure(case, database, {}, _result(), out, run, 48)
    assert r["after"]["items"] == {"rows": 1, "columns": {"v": "TINYINT"}, "zeroed": ["v"]}
    assert _json(out/"expected.json")["rows"] == [[0]]


def test_optional_ast_reduces_cte_and_join(database, tmp_path):
    pytest.importorskip("sqlglot", reason="AST reductions use optional local SQLGlot")
    original = _case("WITH unused AS (SELECT rid FROM other) "
                     "SELECT a.rid FROM items a LEFT JOIN other b ON a.rid=b.rid WHERE a.rid>=0")
    r = reduce_failure(original, database, {}, _corrupt(original, database, {}),
                       tmp_path/"ast", _corrupt, 60)
    assert r["reproduced"] and r["versions"]["sqlglot"]
    assert "JOIN" not in r["case"]["sql"].upper() and "UNUSED" not in r["case"]["sql"].upper()
    assert set(r["after"]) == {"items"}


def test_real_engine_setting_difference_needs_both_null_states(database, tmp_path):
    """Two real DuckDB executions with different NULL order settings, no data mutation."""
    case = _case("SELECT rid FROM items ORDER BY payload, rid", ordered=True)

    def run(c, db, cfg):
        rows = []
        for order in ("NULLS_LAST", "NULLS_FIRST"):
            with duckdb.connect(str(db), read_only=True, config={"threads": "1"}) as con:
                con.execute(f"SET default_null_order='{order}'")
                rows.append(fetch(con.execute(c["sql"])))
        diff = compare(*rows, ordered=True)
        return dict(result="MISMATCH" if diff else "PASS", engine="duckdb", route="cpu_order",
                    variant="nulls_first", difference=diff, count=len(rows[0]["rows"]))

    out = tmp_path/"order"
    r = reduce_failure(case, database, {}, run(case, database, {}), out, run, 48)
    assert r["status"] == "reduced" and r["reproduced"]
    assert r["after"]["items"]["rows"] == 2
    with duckdb.connect(str(out/"fixture.db"), read_only=True, config={"threads": "1"}) as con:
        assert con.execute("SELECT COUNT(payload), COUNT(*) FROM items").fetchone() == (1, 2)


def test_precision_and_tie_metadata_are_preserved(database, tmp_path):
    from verification.differential import numeric
    high = dict(asdict(numeric.fixed()[0]), id="numeric.probe", family="numeric")
    keep = reduce_failure(high, database, {}, _result(), tmp_path/"precision", lambda *_: _result(), 7)
    assert keep["reproduced"] and keep["case"]["sql"] == high["sql"]
    bad = dict(high, sql="SELECT 1")
    rejected = reduce_failure(bad, database, {}, _result(), tmp_path/"invalid_numeric",
                              lambda *_: pytest.fail("invalid numeric oracle"), 7)
    assert rejected["status"] == "invalid_reference"
    peer = _case("SELECT rid, v FROM items ORDER BY v", ordered=(1,))
    good = reduce_failure(peer, database, {}, _result(), tmp_path/"peer", lambda *_: _result(), 6)
    assert good["reproduced"] and good["case"]["ordered"] == (1,)
    assert good["case"]["sql"] == peer["sql"] and "sqllogictest" not in good["files"]


def test_preserve_nested_fusion_and_budget_policy(database, tmp_path):
    case = _case("SELECT v FROM items")
    cfg = {"budget": 1024, "env": {"TENZZA_GPU_STORE_BUDGET_BYTES": "536870912"}}
    original = _result(status={"expression_fusion_selected": "fused", "stage_scan_cache_hit": True})
    other = _result(status={"expression_fusion_selected": "off", "stage_scan_cache_hit": True})
    r = reduce_failure(case, database, cfg, original, tmp_path/"other", lambda *_: other, 5)
    assert r["status"] == "not_reproduced"
    same = reduce_failure(case, database, cfg, original, tmp_path/"same", lambda *_: original, 5)
    assert same["cfg"] == cfg and same["reproduced"]


def test_keep_positional_key_with_one_required_aggregate(database, tmp_path):
    case = _case("SELECT rid%5 AS bucket, COUNT(*), SUM(v), MAX(padding) FROM items GROUP BY 1")

    def run(c, db, cfg):
        with duckdb.connect(str(db), read_only=True, config={"threads": "1"}) as con:
            result = con.execute(c["sql"])
            expressions = [x[0].lower() for x in result.description]
            rows = result.fetchall()
        fails = bool(rows) and "bucket" in expressions and "sum(v)" in expressions
        return _result(result="MISMATCH" if fails else "PASS", count=len(rows))

    r = reduce_failure(case, database, {}, run(case, database, {}), tmp_path/"group", run, 38)
    sql = r["case"]["sql"].lower()
    assert r["reproduced"] and "sum(v)" in sql and "group by 1" in sql
    assert "count(" not in sql and "max(" not in sql


def test_narrow_preserves_required_nonzero_values_and_spill(database, tmp_path):
    case = _case("SELECT padding FROM items")
    original = _result(spill_count=2, hash_table_resizes=1, output_batches=3)

    def run(c, db, cfg):
        with duckdb.connect(str(db), read_only=True, config={"threads": "1"}) as con:
            values = con.execute(c["sql"]).fetchall()
        return _result(spill_count=int((221,) in values), hash_table_resizes=1, output_batches=2)

    report = reduce_failure(case, database, {}, original, tmp_path/"width", run, 44)
    assert report["reproduced"]
    assert report["after"]["items"] == {"rows": 1, "columns": {"padding": "SMALLINT"}, "zeroed": []}
    assert _json(tmp_path/"width"/"expected.json")["rows"] == [[221]]
