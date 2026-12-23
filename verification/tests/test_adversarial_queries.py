"""Pure DuckDB contract checks for the adversarial differential family."""
import duckdb
import pytest

from verification.core.compare import compare
from verification.core.oracle import answer, one_select
from verification.differential.cases import FAMILIES, enumerate_cases


def _cases(seed=17, suite="fixed", rounds=0):
    return list(enumerate_cases(seed, suite, rounds, families=("adversarial",)))


def test_seed_and_matrix():
    assert "adversarial" in FAMILIES
    panel = _cases(suite="smoke", rounds=25)
    assert panel == _cases(suite="smoke", rounds=25)
    assert panel != _cases(18, "smoke", 25)
    assert len({case["id"] for case in panel}) == len(panel)
    names = {case["name"] for case in _cases()}
    for prefix in ("zipf_semi", "zipf_anti", "mark"):
        assert {f"{prefix}_{op}" for op in ("lt", "le", "gt", "ge", "ne")} <= names
    assert {"hll_64", "hll_65", "zipf_or_chain", "zipf_residual_chain"} <= names


@pytest.mark.parametrize("rows", [0, 1, 8192])
def test_cpu_oracles(rows):
    with duckdb.connect(config={"threads": "2"}) as con:
        con.execute(f"""CREATE TABLE src AS SELECT rid,(rid%7)::INT AS g,
            CASE WHEN rid%5<>0 THEN repeat('q', (rid%113)::INT) END AS s
            FROM range({rows}) AS ids(rid)""")
        for case in _cases(suite="smoke", rounds=25 if rows == 8192 else 0):
            one_select(con, case["sql"])
            actual = answer(con, case["sql"])
            assert actual.get("error") == case["error"], (case["id"], actual.get("message"))
            if case["reference"]:
                one_select(con, case["reference"])
                reference = answer(con, case["reference"])
                issue = compare(reference, actual, case["ordered"])
                assert not issue, (case["id"], issue)
            if rows == 8192 and case["name"].startswith("mark_"):
                marks = dict(con.execute(case["sql"]).fetchall())
                assert set(marks.values()) == {None, False, True}
                assert marks[0] is None and marks[39] is False
            if rows == 8192 and case["name"] in ("hll_64", "hll_65"):
                assert len(actual["rows"]) == int(case["name"].split("_")[-1])
