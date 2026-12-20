# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the optional AST mutation and seed modules."""
from collections import Counter
from hashlib import sha256
import json
import random

import duckdb
import pytest

from verification.differential import mutation, seeds
from verification.differential.compare import compare, digest, fetch
from verification.differential.data import build_database
from verification.differential.oracle import one_select, prepare


@pytest.fixture
def sample(tmp_path):
    pytest.importorskip("sqlglot", reason="AST mutations require the optional SQLGlot package")
    db = tmp_path / "fixture.db"
    build_database(db, 210039, "nonfinite", 129)
    with duckdb.connect(str(db), read_only=True, config={"threads": "4"}) as con:
        yield db, con


def test_disabled_does_not_inspect_a_corpus_or_import_parser(monkeypatch):
    def fail():
        raise AssertionError("unexpected parser access")
    monkeypatch.setattr(mutation, "_library", fail)
    assert mutation.generate_mutations(None, 0, 0) == []
    with pytest.raises(ValueError):
        mutation.generate_mutations(None, 0, -1)


def test_operator_families_mutate_and_bind(sample):
    _, con = sample
    sql = ("SELECT a.rid, a.v, b.g FROM src a INNER JOIN dim b ON a.rid=b.rid "
           "WHERE a.rid >= 0")
    base = seeds.validate_sql(sql, con)
    changes = {}
    for op in mutation.OPERATORS:
        case = mutation.mutate_sql(con, sql, random.Random(432), operator=op)
        assert case.reference is None and case.error is None
        assert case.name == op and case.sql != base
        assert seeds.validate_sql(case.sql, con) == case.sql
        one_select(con, case.sql)
        changes[op] = case.sql
    assert len(set(changes.values())) == len(mutation.OPERATORS)
    assert "TRY_CAST" in changes["type"]
    assert "LEFT JOIN" in changes["join"]
    assert "COALESCE" in changes["expression"] or "CASE" in changes["expression"]
    assert "COUNT(" in changes["aggregate"]
    assert "LENGTH(" in changes["function"]
    assert "DISTINCT" in changes["structure"] or "WITH" in changes["structure"]
    # Real query semantics change, so retaining the parent as reference would be wrong.
    assert len(con.execute(base).fetchall()) == 97
    assert len(con.execute(changes["join"]).fetchall()) == 129
    other = mutation.mutate_sql(con, "SELECT * FROM src", random.Random(9), operator="join")
    assert "JOIN" in other.sql
    with pytest.raises(ValueError, match="unknown mutation"):
        mutation.mutate_sql(con, sql, random.Random(1), operator="unknown")


def test_ordering_contract_is_recomputed(sample):
    _, con = sample
    rng = random.Random(103)
    case = mutation.mutate_sql(con, "SELECT g, v FROM src WHERE v>0 ORDER BY g",
                               rng, operator="predicate")
    assert case.ordered == (0,)
    case = mutation.mutate_sql(con, "SELECT rid, v FROM src WHERE v>0 ORDER BY 1 LIMIT 4",
                               rng, operator="predicate")
    assert case.ordered is True


def test_three_sources_cycle_through_every_operator(sample, tmp_path):
    _, con = sample
    # Absolute-index round robin would lock each operator to one source here.
    supplied = tmp_path / "supplied"
    supplied.mkdir()
    (supplied / "source.sql").write_text("SELECT v, rid FROM src WHERE g<10", encoding="utf8")
    corpus = [{"id": "prior", "sql": "SELECT rid, s FROM dim WHERE rid >= 1"}]
    records = mutation.generate_mutations(con, 91, 3 * len(mutation.OPERATORS),
                                          seed_dir=supplied, corpus=corpus,
                                          duckdb_test_dir=tmp_path)
    pairs = {(r["name"], r["mutation"]["source_kind"]) for r in records}
    assert pairs == {(op, source) for op in mutation.OPERATORS
                     for source in ("feedback", "user", "history")}


def test_seed_origins_and_lineage_survive_replay(sample, tmp_path):
    db, con = sample
    slt = tmp_path / "sql"
    slt.mkdir()
    # The preceding setup and a query that depends on it must never execute.
    (slt / "sample.test").write_text(
        "statement ok\nCREATE TABLE absent(x INT)\n\n"
        "query I\nSELECT x FROM absent\n----\n10\n\n"
        "query I rowsort\nSELECT n\nFROM (VALUES (1),(3),(NULL)) t(n);\n----\n1\n3\nNULL\n",
        encoding="utf8")
    folder = tmp_path / "user"
    folder.mkdir()
    supplied = "SELECT g, sum(v) AS total FROM src WHERE v<13 GROUP BY g;\n"
    (folder / "business.sql").write_text(supplied, encoding="utf8")
    prior = {"source": "prior.sql", "operator": "projection", "source_sql": "SELECT v FROM src"}
    corpus = [{"id": "event_23", "sql": "SELECT rid, v FROM dim WHERE g<8", "mutation": prior}]
    opts = dict(duckdb_test_dir=slt, corpus=corpus, seed_dir=folder)
    inputs = seeds.load_seeds(con, **opts)
    by_kind = {s.kind:s for s in inputs}
    assert set(by_kind) == {"history", "duckdb", "user", "feedback"}
    assert any(s.source == "joins.fixed.one_key" for s in inputs)
    upstream, = [s for s in inputs if s.kind == "duckdb"]
    assert upstream.source.endswith("/sample.test") and upstream.line == 10
    assert upstream.license == "MIT" and "Stichting DuckDB Foundation" in upstream.notice
    assert "absent" not in upstream.sql
    assert by_kind["user"].source_sha == sha256(supplied.encode()).hexdigest()
    records = mutation.generate_mutations(con, 4013, 16, **opts)
    assert records == mutation.generate_mutations(con, 4013, 16, **opts)
    assert records[:8] == mutation.generate_mutations(con, 4013, 8, **opts)
    assert records != mutation.generate_mutations(con, 4014, 16, **opts)
    assert len({r["id"] for r in records}) == len({r["sql_sha"] for r in records}) == 16
    assert all(r["family"] == "mutation" for r in records)
    assert all((r["reference"] is not None) == ("reference_kind" in r["mutation"]) for r in records)
    info = [row["mutation"] for row in records]
    assert {m["source_kind"] for m in info} == set(by_kind)
    assert Counter(m["operator"] for m in info) == {k:2 for k in mutation.OPERATORS}
    assert any(m.get("parent_mutation") == prior for m in info)
    assert all(m["source_sha"] == sha256(m["source_sql"].encode()).hexdigest() for m in info)
    prior["operator"] = "changed"
    assert records[0]["mutation"]["parent_mutation"]["operator"] == "projection"
    assert records[0]["mutation"]["mutated_sql"] == records[0]["sql"]
    assert json.loads(json.dumps(records)) == records
    assert prepare(db, records, tmp_path / "answers.gz", tmp_path / "history.jsonl") == 0


def test_positive_grammar_and_binding_before_execution(sample, tmp_path):
    _, con = sample
    good = ("WITH filtered AS (SELECT rid, v FROM src WHERE p) SELECT max(v) FROM filtered")
    assert "filtered" in seeds.validate_sql(good, con)
    for sql in (
        "SELECT 1; SELECT 2", "SET threads=2", "SELECT * FROM unknown",
        "SELECT * FROM main.src", "SELECT * FROM 'unregistered.csv'",
        "SELECT * FROM read_csv('unregistered.csv')", "SELECT read_text('unregistered.txt')",
        "SELECT * FROM query('SELECT 1')", "SELECT * FROM range(100)",
        "SELECT random()", "SELECT current_timestamp", "SELECT unknown_fn(v) FROM src",
        "SELECT missing_column FROM src", "SELECT v FROM src LIMIT 5",
        "SELECT * REPLACE (g AS rid) FROM src ORDER BY rid LIMIT 5",
        "SELECT rid, v FROM src AS s(i, rid) ORDER BY rid LIMIT 5",
        "SELECT DISTINCT ON (g) v FROM src",
        "SELECT row_number() OVER (ORDER BY rid) FROM src AS s(i, rid)",
        "SELECT row_number() OVER () FROM src", "SELECT * FROM src a CROSS JOIN src b",
        "SELECT a.rid FROM src a JOIN dim b ON 1=1",
        "SELECT a.rid FROM src a JOIN (SELECT rid FROM src) b ON a.rid=b.rid",
        "WITH RECURSIVE a(x) AS (SELECT 1) SELECT * FROM a",
        "WITH src AS (SELECT 1) SELECT * FROM src",
        "WITH unknown AS (SELECT * FROM unknown) SELECT * FROM unknown",
    ):
        with pytest.raises(ValueError):
            seeds.validate_sql(sql, con)
    assert con.execute("SELECT count(*) FROM src").fetchone() == (129,)
    folder = tmp_path / "rejected"
    folder.mkdir()
    (folder / "unsafe.sql").write_text("SELECT 1; SELECT 2", encoding="utf8")
    with pytest.raises(ValueError, match="unsafe.sql"):
        seeds.load_seeds(con, seed_dir=folder)


def test_only_tables_registered_in_this_database_are_eligible():
    pytest.importorskip("sqlglot")
    with duckdb.connect(":memory:", config={"threads":"4"}) as con:
        con.execute("CREATE TABLE src AS SELECT 9::BIGINT rid, 2::INT v")
        con.execute("CREATE VIEW dim AS SELECT * FROM src")
        with pytest.raises(ValueError):
            seeds.validate_sql("SELECT * FROM dim", con)
        with pytest.raises(ValueError):
            seeds.validate_sql("SELECT * FROM aux", con)
        case = mutation.mutate_sql(con, "SELECT v FROM src", random.Random(82), operator="join")
        one_select(con, case.sql)
        assert "VALUES" in case.sql


@pytest.mark.parametrize("kind", ["SEMI", "ANTI"])
def test_residual_reference_follows_the_mutated_scope(sample, kind):
    db, con = sample
    base = (f"SELECT l.rid,l.v,l.k FROM (SELECT * FROM aux WHERE rid<23) l {kind} JOIN "
            "(SELECT * FROM dim WHERE rid<97) r ON r.g=l.g AND (r.v>l.v) ORDER BY 1")
    with duckdb.connect(str(db), read_only=True, config={"threads": "4"}) as other:
        other.execute("PRAGMA disable_optimizer")
        for name in mutation.OPERATORS:
            case = mutation.mutate_sql(con, base, random.Random(123), operator=name)
            if name == "join":
                assert "LEFT JOIN" in case.sql and case.reference is None
                continue
            # Wrapping the join in a CTE, filter, projection or aggregation
            # changes the answer. Rebuild the reference inside that scope.
            assert f"{kind} JOIN" in case.sql and case.reference
            one_select(con, case.reference)
            assert "COUNT(*)" in case.reference and f"{kind} JOIN" not in case.reference
            plan = con.execute("EXPLAIN " + case.reference).fetchone()[1]
            assert "RIGHT_SEMI" not in plan and "RIGHT_ANTI" not in plan
            original = fetch(other.execute(case.sql))
            independent = fetch(con.execute(case.reference))
            assert not compare(original, independent, case.ordered), (name, case)


def test_residual_reference_preserves_duplicate_probes_and_nulls(sample):
    _, con = sample
    sql = ("SELECT a.v FROM (SELECT g,v FROM aux) a ANTI JOIN dim b "
           "ON (a.g IS NOT DISTINCT FROM b.g AND a.v>=b.v) WHERE a.v IS NULL OR a.v>=0")
    case = mutation.mutate_sql(con, sql, random.Random(117), operator="type")
    assert case.reference
    left = con.execute("SELECT g, v FROM aux").fetchall()
    right = con.execute("SELECT g, v FROM dim").fetchall()
    expected = [v for g, v in left if (v is None or v >= 0) and not any(
        g == rg and v is not None and rv is not None and v >= rv for rg, rv in right)]
    observed = con.execute(case.reference).fetchall()
    assert Counter(None if x is None else int(x) for x, in observed) == Counter(expected)
    # Empty builds must keep all left rows, including equal-valued duplicates.
    empty = ("SELECT a.g FROM (SELECT g,v FROM aux) a ANTI JOIN "
             "(SELECT * FROM dim WHERE rid<0) b ON a.g=b.g AND a.v<b.v")
    case = mutation.mutate_sql(con, empty, random.Random(117), operator="type")
    assert case.reference
    observed = con.execute(case.reference).fetchall()
    assert Counter(None if x is None else int(x) for x, in observed) == Counter(g for g, _ in left)


@pytest.mark.parametrize("predicate", [
    "a.k=b.k", "a.k=b.k AND a.g=b.g", "a.k=b.k AND a.v>0",
    "a.k=b.k AND (a.v>b.v OR a.p=b.p)", "a.k=b.k AND a.v+1>b.v",
])
def test_unverified_shapes_keep_the_primary_query(sample, predicate):
    _, con = sample
    sql = f"SELECT a.rid FROM aux a ANTI JOIN dim b ON {predicate}"
    case = mutation.mutate_sql(con, sql, random.Random(1), operator="type")
    assert "ANTI JOIN" in case.sql
    assert case.reference is None


@pytest.mark.parametrize("kind", ["SEMI", "ANTI"])
def test_ledger_preserves_plan_variance_and_rejects_bad_references(tmp_path, kind):
    pytest.importorskip("sqlglot")
    db = tmp_path / "ledger.db"
    build_database(db, 10, "uniform", 512)
    sql = f"SELECT a.rid FROM aux a {kind} JOIN dim b ON a.g=b.g AND a.v<b.v ORDER BY 1"
    with duckdb.connect(str(db), read_only=True, config={"threads": "4"}) as con:
        record, = mutation.generate_mutations(con, 4023, 1, corpus=[{"id": "origin", "sql": sql}],
                                              duckdb_test_dir=tmp_path)
        metadata = record["mutation"]
        assert metadata["parent_id"] == "origin" and metadata["mutated_sql"] == record["sql"]
        assert metadata["reference_kind"] == "residual_existence_pairs_v1"
        assert metadata["reference_sha"] == sha256(record["reference"].encode()).hexdigest()
        left = con.execute("SELECT rid,g,v FROM aux").fetchall()
        right = con.execute("SELECT g,v FROM dim").fetchall()
        ids = {i for i, g, v in left if any(
            g is not None and g == rg and v is not None and rv is not None and v < rv
            for rg, rv in right) == (kind == "SEMI")}
        observed = con.execute(record["reference"]).fetchall()
        assert sorted(int(i) for i, in observed) == sorted(ids)
        primary = fetch(con.execute(record["sql"]))
        expected = fetch(con.execute(record["reference"]))

    # A discrepancy must be separately visible. A mismatched oracle with the
    # same provenance flag must still fail the independent verification.
    history = tmp_path / "history.jsonl"
    assert prepare(db, [record], tmp_path/"answers.gz", history) == 0
    row = json.loads(history.read_text())
    assert row["hash"] == digest(expected, record["ordered"])
    if compare(expected, primary, record["ordered"]):
        assert row["status"] == "cpu_variance" and row["reference_plan"] == "RIGHT_" + kind
        assert row["original_hash"] == digest(primary, record["ordered"])
        assert row["unoptimized_hash"] == row["hash"]
    else:
        assert row["status"] == "ok"
    bad = dict(record, reference="SELECT NULL::INTEGER WHERE FALSE")
    assert prepare(db, [bad], tmp_path/"bad.gz", history) == 1
    assert json.loads(history.read_text())["status"] == "invalid_reference"


def test_vendored_sqllogictest_when_available(sample):
    _, con = sample
    root = seeds._duckdb_dir(None)
    if root is None:
        pytest.skip("No vendored DuckDB SQLLogicTest checkout")
    con.execute("SET enable_external_access=false")
    records = seeds.load_seeds(con, duckdb_test_dir=root)
    upstream = [s for s in records if s.kind == "duckdb"]
    assert upstream
    assert any("VALUES" in s.sql for s in upstream)
    for item in upstream:
        relative = item.source.removeprefix("third_party/duckdb/test/sql/")
        lines = (root / relative).read_text(encoding="utf8", errors="replace").splitlines()
        assert lines[item.line-1].strip() == item.original_sql.splitlines()[0].strip()
        one_select(con, item.sql)
        con.execute(item.sql).fetchall()
