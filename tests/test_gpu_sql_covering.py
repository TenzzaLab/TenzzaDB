# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of projected coverage and joined aggregate answers."""
from itertools import combinations, product
import json
import math
import random

import duckdb
import pytest

from verification.differential import covering as cv
from verification.differential.compare import compare, fetch
from verification.differential.oracle import one_select


def _tuples(domains, strength, rows):
    """Independent enumeration in the value domain, ignoring planner indices."""
    expected, actual = set(), set()
    for axes in combinations(sorted(domains), strength):
        for values in product(*(domains[a] for a in axes)):
            expected.add(tuple(zip(axes, values)))
        for row in rows:
            actual.add(tuple((a, row[a]) for a in axes))
    return expected, actual


def _check(domains, strength, rows):
    expected, actual = _tuples(domains, strength, rows)
    assert expected == actual
    assert len(rows) == len({tuple(sorted(r.items())) for r in rows})
    stats = cv.coverage_stats(domains, strength, iter(rows))
    assert stats["complete"] and stats["fraction"] == 1
    assert stats["total"] == stats["covered"] == len(expected)
    assert stats["missing"] == stats["duplicates"] == 0
    assert stats["rows"] == stats["unique_rows"] == len(rows)
    assert sum(g["total"] for g in stats["by_axes"]) == len(expected)
    assert len(stats["by_axes"]) == math.comb(len(domains), strength)
    assert all(g["missing"] == 0 for g in stats["by_axes"])
    assert json.loads(json.dumps(stats, allow_nan=False)) == stats


def test_pairwise_machine_threads_row_boundaries():
    # Offsets above 2**31 exercise planning only. No giant database is created.
    boundaries = (32, 64, 256, 1024, 4096, 2**31, 2**32)
    sizes = [0, 1, 2] + [b + delta for b in boundaries for delta in (-1, 0, 1)]
    domains = {"machine": ["host_a", "host_b"], "rows": sizes, "threads": [1, 2, 4, 8],
               "cores": [1, 2, 4], "mode": ["strict", "auto"], "profile": ["uniform", "skew", "nulls"]}
    rows = cv.plan_cases(domains, 2, 507)
    _check(domains, 2, rows)
    assert rows == cv.plan_cases(dict(reversed(list(domains.items()))), 2, 507)
    assert rows != cv.plan_cases(domains, 2, 508)
    assert len(sizes) * 4 <= len(rows) < math.prod(map(len, domains.values()))


def test_risk_plan_counts_observed_triples_only():
    domains = {**cv.risk_domains(), "budget": [0, 256, 1024]}
    plan = cv.plan_cases(domains, 3, 711)
    _check(domains, 3, plan)
    assert len(plan) < math.prod(map(len, domains.values()))
    assert cv.coverage_stats(domains, 3, plan)["total"] == 135
    # Simulate skipped workers and repeated observations of a successful worker.
    ran = [r for r in plan if not (r["join"] == "full" and r["budget"] == 256)]
    expected, actual = _tuples(domains, 3, ran)
    missing = expected - actual
    assert missing
    report = cv.coverage_stats(domains, 3, ran + ran[:2], missing_limit=len(missing))
    assert not report["complete"] and report["duplicates"] == 2
    assert report["missing"] == len(missing) and report["covered"] == len(actual)
    assert report["fraction"] == len(actual) / len(expected)
    assert {tuple(sorted(item.items())) for item in report["missing_examples"]} == missing
    empty = cv.coverage_stats(domains, 3, [], missing_limit=0)
    assert empty["missing"] == len(expected) and empty["fraction"] == 0
    assert empty["missing_examples"] == [] and empty["rows"] == 0


def test_mixed_level_panels_and_full_strength():
    rng = random.Random(375)
    for _ in range(25):
        n = rng.randint(1, 6)
        domains = {f"f{i}": list(range(rng.randint(1, 4))) for i in range(n)}
        for t in sorted({1, n, rng.randint(1, n)}):
            plan = cv.plan_cases(domains, t, rng.getrandbits(32))
            _check(domains, t, plan)
            if t == n:
                assert len(plan) == math.prod(map(len, domains.values()))
            if t == 1:
                assert len(plan) == max(map(len, domains.values()))
    # Enumerating 7**14 complete candidates would make this panel impractical.
    domains = {f"f{i}": list(range(7)) for i in range(14)}
    _check(domains, 2, cv.plan_cases(domains, 2, 87))


def test_scalar_types_survive_json_and_repeats():
    domains = {"switch": [False, 0, 0.0, "0", None], "actor": ["only"]}
    rows = cv.plan_cases(domains, 2, 0)
    assert len(rows) == 5
    observed = json.loads(json.dumps(rows + rows))
    report = cv.coverage_stats(domains, 2, observed)
    assert report["covered"] == report["duplicates"] == 5


@pytest.mark.parametrize("domains,strength", [
    ({}, 1), ({"x": []}, 1), ({"x": [3, 3]}, 1), ({"x": [float("nan")]}, 1),
    ({"x": [1]}, 0), ({"x": [1]}, 2), ({"x": [1]}, True), ({"": [1]}, 1),
])
def test_invalid_panels_fail_closed(domains, strength):
    with pytest.raises(ValueError):
        cv.plan_cases(domains, strength, 7)
    with pytest.raises(ValueError):
        cv.coverage_stats(domains, strength, [])


def test_unrecognized_observations_do_not_receive_credit():
    for bad in ({}, {"threads": 0}, {"threads": 1, "other": 4}, {"threads": True}):
        with pytest.raises(ValueError):
            cv.coverage_stats({"threads": [1]}, 1, [bad])
    with pytest.raises(ValueError):
        cv.risk_case("unsupported", "scalar", "valid")
    assert cv.risk_signature("other") is None
    assert cv.risk_signature("risk_invented_grouped_valid") is None


def test_signature_panels_are_reversible_and_reproducible():
    panel = cv.exhaustive()
    assert len(panel) == len({c.name for c in panel}) == len({c.sql for c in panel}) == 36
    assert set(cv.fixed()) <= set(panel)
    for strength, cases in [(2, cv.fixed()), (3, panel)]:
        signatures = [cv.risk_signature(c.name) for c in cases]
        assert [cv.risk_case(**r) for r in signatures] == cases
        _check(cv.risk_domains(), strength, signatures)
    first, second = random.Random(191), random.Random(191)
    for index in range(50):
        assert cv.generate(first, index) == cv.generate(second, index)


@pytest.mark.parametrize("n,m", [(0, 0), (31, 0), (0, 11), (257, 97)])
def test_joined_aggregates_against_independent_pair_bags(n, m):
    rng = random.Random(77)
    cases = cv.exhaustive() + [cv.generate(rng, i)[0] for i in range(7)]
    with duckdb.connect(":memory:", config={"threads": "4"}) as con:
        for table, size, sign in [("src", n, 1), ("dim", m, -1)]:
            con.execute(f"""CREATE TABLE {table} AS SELECT i AS rid,
                CASE WHEN i%9=0 THEN NULL ELSE (i%4)::INT END AS g,
                CASE WHEN i%7=0 THEN NULL ELSE ({sign}*(i%23-11))::INT END AS v,
                CASE WHEN i%4=0 THEN NULL ELSE i%2=0 END AS p,
                CASE WHEN i%5=0 THEN NULL ELSE ({sign}*i*0.107)::DECIMAL(18,3) END AS decv
                FROM range({size}) q(i)""")
        for case in cases:
            one_select(con, case.sql)
            one_select(con, case.reference)
            actual = fetch(con.execute(case.sql))
            expected = fetch(con.execute(case.reference))
            assert case.ordered and case.strict
            assert not compare(expected, actual, case.ordered), case.name
        if n and m:
            def cardinality(join, nulls):
                c = cv.risk_case(join, "scalar", nulls)
                return con.execute(c.sql).fetchone()[0]

            base = cardinality("inner", "ordinary")
            assert base > max(n, m)
            assert cardinality("inner", "safe") > base
            assert cardinality("full", "ordinary") > cardinality("left", "ordinary") > base
