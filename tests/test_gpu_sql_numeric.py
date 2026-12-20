# SPDX-License-Identifier: Apache-2.0
"""CPU checks for replayable floating-point fixtures and verifier mutations."""
from copy import deepcopy
from dataclasses import asdict
import json
import math
import random

import duckdb

from verification.differential.compare import encode
from verification.differential.numeric import check_numeric, fixed, generate, mutation_report
from verification.differential.oracle import answer, one_select


def test_numeric_differential_cpu():
    def generate_queries():
        rng = random.Random(103621)
        return fixed() + [case for i in range(100) for case in generate(rng, i)]

    cases = generate_queries()
    assert cases == generate_queries()
    assert len({case.name for case in fixed()}) == len(fixed())
    with duckdb.connect(":memory:", config={"threads": "4"}) as con:
        for case in cases:
            one_select(con, case.sql)
            observed = answer(con, case.sql)
            assert observed.get("error") == case.error
            replay = json.loads(json.dumps(asdict(case), allow_nan=False))
            diff = check_numeric(replay, observed)
            assert not diff, (case.name, diff)


def test_cancellation_reduction_orders_and_compensation():
    by_name = {c.name: c for c in fixed()}
    with duckdb.connect(":memory:", config={"threads": "4"}) as con:
        ordinary = by_name["rounded_groups"]
        result = answer(con, ordinary.sql)
        # (2**53, 1, -2**53, 1) has exact sum 2. Binary64 can return
        # 0, 1 or 2, depending on the binary reduction tree.
        for total in (0., 1., 2.):
            result["rows"][0][3:5] = [encode(total), encode(total/4)]
            assert not check_numeric(ordinary, result)
        for invalid in (0.5, math.nextafter(1., 2.), math.nan, -math.inf):
            result["rows"][0][3] = encode(invalid)
            assert check_numeric(ordinary, result)
        ordered = by_name["ordered_compensation"]
        compensated = answer(con, ordered.sql)
        assert compensated["rows"] == [[5, 4, encode(2.), encode(.5)]]
        compensated["rows"][0][2] = encode(0.)
        assert check_numeric(ordered, compensated)


def test_numeric_verifier_enforces_validity_types_and_group_identity():
    case = next(c for c in fixed() if c.name == "exact_groups")
    with duckdb.connect(":memory:", config={"threads": "4"}) as con:
        result = answer(con, case.sql)
    assert not check_numeric(case, result)
    for row, col, wrong in [(0, 0, 0), (0, 1, True), (0, 3, 1), (1, 3, encode(0.)),
                            (0, 3, ["f", "invalid"]), (0, 3, ["f", "0x1p+9999999"])]:
        changed = deepcopy(result)
        changed["rows"][row][col] = wrong
        assert check_numeric(case, changed)
    changed = deepcopy(result)
    changed["types"][0] = "STRING"
    assert check_numeric(case, changed)
    changed = deepcopy(result)
    changed["rows"].reverse()
    assert check_numeric(case, changed)
    changed["rows"].pop()
    assert check_numeric(case, changed)
    assert check_numeric(case, {"error": "OutOfRangeException"})


def test_mutation_sentinels():
    report = mutation_report()
    json.dumps(report, allow_nan=False)
    ids = {f["id"] for f in report["faults"]}
    assert {"null_to_zero", "dropped_row", "duplicate_substitution", "last_batch_omitted",
            "partial_merged_twice", "timestamp_truncated", "timestamp_scale", "one_ulp_sum",
            "subnormal_flushed", "wrong_exception_class", "silent_fallback", "hidden_projection"} <= ids
    assert report["detected"] == report["injected"] == len(ids), report["survivors"]
    assert report["controls"] >= len(fixed()) and not report["false_positives"]
    assert report["gpu_executed"] is False and report["route_telemetry"] == "synthetic"
