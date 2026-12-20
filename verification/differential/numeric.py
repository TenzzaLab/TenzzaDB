# SPDX-License-Identifier: Apache-2.0
"""Independent binary64 aggregate oracles and CPU-only fault injection probes.

Run python -m verification.differential.numeric to print the verifier's mutation score.
All inputs are literal rows in the replayable SQL. No live engine state is used
to calculate admissible floating-point answers.
"""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
import json
import math
import random
import re
import sys

from .model import Case


_STATS = "count(*),count(x),sum(x),avg(x),min(x),max(x)"
_EXACT = _STATS + ",fsum(x),favg(x)"
_COLUMNS = {
    "exact_groups": _EXACT,
    "extreme_groups": _EXACT,
    "rounded_groups": _STATS,
    "nonfinite_groups": _STATS,
    "ordered_compensation": "count(*),count(x),fsum(x ORDER BY pos),favg(x ORDER BY pos)",
    "empty_scalar": _EXACT,
    "variance_overflow": "var_pop(x)",
}
_FROM = " FROM (VALUES "
_ALIAS = ") AS samples(pos,bucket,x)"
_GROUP = " GROUP BY bucket ORDER BY bucket NULLS FIRST"
_ROW = re.compile(r"\((\d+),(NULL|-?\d+)::INTEGER,(NULL|'[^']+')::DOUBLE\)")


def _case(name, groups):
    rows = []
    for key, values in groups:
        bucket = "NULL" if key is None else str(key)
        for value in values:
            num = "NULL" if value is None else f"'{float(value)!r}'"
            rows.append(f"({len(rows)},{bucket}::INTEGER,{num}::DOUBLE)")
    grouped = name.endswith("_groups")
    select = ("bucket," if grouped else "") + _COLUMNS[name]
    tail = _GROUP if grouped else " WHERE pos<0" if name == "empty_scalar" else ""
    sql = "SELECT " + select + _FROM + ",".join(rows) + _ALIAS + tail
    return Case(name, sql, ordered=grouped,
                error="OutOfRangeException" if name == "variance_overflow" else None,
                # The current native planner explicitly rejects ORDER BY inside FSUM.
                strict=name != "ordered_compensation")


def _exact(q, residual, size):
    # Each partial sum is an integer times q with at most 53 significant
    # bits, including the largest positive and negative partial sums.
    large = q * (1 << 52)
    middle = [q, -q] * ((size - 3) // 2)
    return _case("exact_groups", [
        (7, [large, residual*q, *middle, -large]),
        (None, [None, -large, q, large, None]),
        (-3, [None, None]),
        (2, [0., -0., None, q, -q]),
    ])


def _extreme(n):
    tiny, normal, largest = math.ulp(0.), sys.float_info.min, sys.float_info.max
    return _case("extreme_groups", [
        (1, [normal, n*tiny, -normal]),
        (2, [largest, None, -largest]),
        (3, [-n*tiny, tiny, None, -tiny]),
        (4, [largest, None]),
    ])


def _compensated(q):
    # The two increments are each half an ulp at the leading operand.
    large = q * (1 << 53)
    return _case("ordered_compensation", [(0, [large, q, None, q, -large])])


def _rounded(q, samples):
    return _case("rounded_groups", [
        (None, [q*(1 << 53), q, -q*(1 << 53), q]),
        (1, [None, *samples]),
        (2, [q, q/3, q/7, -q/11]),
    ])


def _overflow(value):
    return _case("variance_overflow", [(0, [value, None, -value])])


def fixed() -> list[Case]:
    return [
        _exact(1., 3, 65), _extreme(3), _compensated(1.),
        _rounded(1., [0.1, 0.2, 0.3]),
        _case("nonfinite_groups", [
            (1, [math.inf, None, 1.]), (2, [-math.inf, 0.]),
            (3, [math.inf, -math.inf]), (4, [math.nan, 1., None]),
        ]),
        _case("empty_scalar", [(0, [None, 1.])]),
        _overflow(sys.float_info.max),
    ]


def generate(rng: random.Random, index: int) -> list[Case]:
    q = math.ldexp(rng.choice((-1., 1.)), rng.randint(-970, 950))
    family = index % 5
    if family == 0:
        return [_exact(q, rng.choice((-9, -1, 1, 7)), rng.choice((31, 33, 63, 65, 255, 257)))]
    if family == 1:
        return [_rounded(q, [rng.uniform(-1., 1.)*q for _ in range(rng.randint(3, 5))])]
    if family == 2:
        return [_extreme(rng.randint(1, 1 << 16))]
    if family == 3:
        return [_compensated(q)]
    return [_overflow(math.ldexp(rng.choice((-1., 1.)), rng.randint(513, 1023)))]


def _groups(name, sql):
    """Decode the typed input literals, independently of random generator state."""
    grouped = name.endswith("_groups")
    groups = {} if grouped else {None: []}
    values = sql.partition(_FROM)[2].partition(_ALIAS)[0]
    matches = list(_ROW.finditer(values))
    if not matches or ",".join(m[0] for m in matches) != values:
        raise ValueError("Malformed numeric fixture")
    for i, match in enumerate(matches):
        pos, key, literal = match.groups()
        if int(pos) != i:
            raise ValueError("Non-contiguous numeric input order")
        group = None if not grouped or key == "NULL" else int(key)
        if name != "empty_scalar":
            groups.setdefault(group, []).append(None if literal == "NULL" else float(literal[1:-1]))
    for key in sorted(groups, key=lambda k: (k is not None, k)):
        yield key, groups[key]


def _tree_sums(values):
    """Reachable binary64 sums over all reduction trees for short finite groups."""
    if not 1 <= len(values) <= 5:
        raise ValueError("Exact tree enumeration requires one to five operands")

    @lru_cache(None)
    def sums(mask):
        if mask.bit_count() == 1:
            return {values[mask.bit_length()-1]}
        outcomes = set()
        left = (mask-1) & mask
        while left:
            right = mask ^ left
            if left < right:
                outcomes.update(a+b for a in sums(left) for b in sums(right))
            left = (left-1) & mask
        return outcomes

    return sums((1 << len(values))-1)


def _bounds(name, group):
    """A count is exact, an aggregate is NULL or a set of admissible doubles."""
    vals = [v for v in group if v is not None]
    n = len(vals)
    counts = (len(group), n)
    if not n:
        return counts + (None,) * (6 if _COLUMNS[name] == _EXACT else 4)
    if name == "nonfinite_groups":
        # DuckDB places NaNs after all numbers and treats opposing infinities
        # as a NaN sum. These inputs contain no finite overflowing pair.
        total = sum(vals)
        totals, means = {total}, {total/n}
    else:
        total = sum((Fraction.from_float(v) for v in vals), Fraction())
        totals, means = {float(total)}, {float(total/n)}
        if name == "rounded_groups":
            # Include correctly rounded exact accumulation and every legal
            # binary64 merge order. A broad interval admits impossible values.
            totals.update(_tree_sums(vals))
            means.update(v/n for v in totals)
    if name == "ordered_compensation":
        return counts + (totals, means)
    ordered = sorted(vals, key=lambda x: (math.isnan(x), x))
    result = counts + (totals, means, {ordered[0]}, {ordered[-1]})
    return result + (totals, means) if _COLUMNS[name] == _EXACT else result


def _matches(expected, actual):
    if not isinstance(expected, set):
        return type(actual) is type(expected) and actual == expected
    if not (isinstance(actual, list) and len(actual) == 2 and actual[0] == "f"
            and isinstance(actual[1], str)):
        return False
    try:
        value = float.fromhex(actual[1])
    except (ValueError, OverflowError):
        return False
    return value in expected or (math.isnan(value) and any(map(math.isnan, expected)))


def check_numeric(case, answer, metadata=None) -> str:
    """Return an empty string on success. Accept both a Case and a ledger dict.

    The fixture is self-contained. Runtime metadata is optional and never
    determines accuracy or relaxes the numerical contract.
    """
    c = asdict(case) if isinstance(case, Case) else case
    name = c["name"]
    if name not in _COLUMNS:
        return f"Unknown numeric case {name!r}"
    groups = list(_groups(name, c["sql"]))
    if name == "variance_overflow":
        # The two opposite samples have exact mean zero and variance x**2.
        values = [v for v in groups[0][1] if v is not None]
        if len(values) != 2 or values[0] != -values[1] or Fraction(values[0])**2 <= sys.float_info.max:
            return "Invalid variance overflow witness"
        if answer.get("error") != "OutOfRangeException":
            return f"Expected OutOfRangeException, got {answer.get('error', 'success')}"
        return ""
    if answer.get("error"):
        return "Unexpected numeric error " + str(answer["error"])
    rows = answer.get("rows", [])
    if len(rows) != len(groups):
        return f"Expected {len(groups)} groups, got {len(rows)}"
    for i, (key, group) in enumerate(groups):
        expected = ((key,) if name.endswith("_groups") else ()) + _bounds(name, group)
        # DuckDB 1.3.0 DB-API reports both integral and DOUBLE types as NUMBER.
        # Value tags below distinguish floats from integers in every non-NULL cell.
        if answer.get("types") != ["NUMBER"] * len(expected) or len(rows[i]) != len(expected):
            return f"Expected {len(expected)} numeric columns, got {answer.get('types')}"
        for j, (want, got) in enumerate(zip(expected, rows[i])):
            if not _matches(want, got):
                choices = sorted(v.hex() for v in want) if isinstance(want, set) else want
                return f"{name} group {key}, column {j}, expected {choices}, got {got!r}"
    return ""


class _Trace:
    """Run actual DuckDB SQL with controlled telemetry for worker.run_case."""

    def __init__(self, con, **changes):
        self.con, self.changes, self.ran = con, changes, False

    def execute(self, sql):
        self.ran = True
        return self.con.execute(sql)

    def status(self):
        state = dict(native_query_executions=int(self.ran), cpu_fallback_executions=0,
                     native_physical_children=0, selected_engine="tenzza", support_message="",
                     physical_variant="synthetic", kernel_tier="synthetic")
        if self.ran:
            state.update(self.changes)
        return state

    def storage_stats(self):
        return dict(rg_scan_fallback_count=0, col_layout="", eviction_count=0, resident_bytes=0)


def mutation_report() -> dict:
    """Probe result, numerical and route checks without modifying engine code."""
    import duckdb
    from copy import deepcopy
    from .compare import compare, encode
    from .oracle import answer
    from .worker import run_case

    faults, controls = [], []

    def fault(label, verifier, difference, **extra):
        faults.append(dict(id=label, verifier=verifier, detected=bool(difference),
                           evidence=difference, **extra))

    def control(label, difference):
        controls.append(dict(id=label, accepted=not difference, difference=difference))

    with duckdb.connect(":memory:", config={"threads": "4"}) as con:
        # Both unmutated and altered expressions execute on real CPU data.
        pair_cases = [
            ("null_to_zero", "SELECT NULL::INTEGER", "SELECT 0::INTEGER"),
            ("dropped_row", "SELECT i FROM range(5) t(i)", "SELECT i FROM range(5) t(i) WHERE i<>3"),
            ("duplicate_substitution", "SELECT * FROM (VALUES (1),(1),(2))",
             "SELECT * FROM (VALUES (1),(2),(2))"),
            ("last_batch_omitted", "SELECT sum(i) FROM range(2049) t(i)",
             "SELECT sum(i) FROM range(2049) t(i) WHERE i<2048"),
            ("partial_merged_twice", "SELECT sum(i) FROM range(4097) t(i)",
             "SELECT sum(if(i BETWEEN 2048 AND 4095,2*i,i)) FROM range(4097) t(i)"),
            ("timestamp_truncated", "SELECT TIMESTAMP '1969-12-31 23:59:59.999999'",
             "SELECT TIMESTAMP '1969-12-31 23:59:59.999000'"),
            ("timestamp_scale", "SELECT make_timestamp(1234567)", "SELECT make_timestamp(1234567000)"),
        ]
        for label, original, changed in pair_cases:
            good, bad = answer(con, original), answer(con, changed)
            if "error" in good or "error" in bad:
                raise RuntimeError(f"Invalid mutation fixture {label}: {good}, {bad}")
            control(label, compare(good, answer(con, original), False))
            fault(label, "compare", compare(good, bad, False))
        control("unordered_permutation", compare(answer(con, "SELECT * FROM (VALUES (1),(1),(2))"),
                                                answer(con, "SELECT * FROM (VALUES (2),(1),(1))"), False))

        # Include errors hidden by generic absolute or relative epsilon checks.
        panel = {case.name: case for case in fixed()}
        baseline = {name: answer(con, case.sql) for name, case in panel.items()}
        for name, case in panel.items():
            control(name, check_numeric(case, baseline[name]))
        injections = [
            ("lost_residual", "ordered_compensation", 0, 2, 0.),
            ("one_ulp_sum", "exact_groups", 0, 3, math.nextafter(1., math.inf)),
            ("subnormal_flushed", "extreme_groups", 0, 3, 0.),
            ("rounded_outside_tree", "rounded_groups", 0, 3, 1. + 2.**-40),
            ("null_group_mean", "exact_groups", 1, 4, 0.),
            ("infinity_sign", "nonfinite_groups", 0, 3, -math.inf),
            ("nan_as_null", "nonfinite_groups", 2, 3, None),
        ]
        for label, name, row, col, value in injections:
            good = baseline[name]
            changed = deepcopy(good)
            changed["rows"][row][col] = encode(value)
            case = panel[name]
            fault(label, "check_numeric", check_numeric(case, changed),
                  pairwise_detected=bool(compare(good, changed, case.ordered)))
        fault("wrong_exception_class", "check_numeric",
              check_numeric(panel["variance_overflow"], {"error": "ConversionException"}))
        other_order = deepcopy(baseline["rounded_groups"])
        other_order["rows"][0][3:5] = [encode(2.), encode(0.5)]
        control("exact_reduction_order", check_numeric(panel["rounded_groups"], other_order))

        # Record verdicts from the real worker. The trace alone is synthetic.
        c = dict(asdict(Case("probe", "SELECT 1", require_device=True)),
                 family="expressions", id="route.probe")
        expected = answer(con, c["sql"])
        route_cases = [
            ("native_control", {}, "PASS"),
            ("silent_fallback", dict(cpu_fallback_executions=1), "BAD_ROUTE"),
            ("physical_children", dict(native_physical_children=1), "BAD_ROUTE"),
            ("missing_execution", dict(native_query_executions=0), "BAD_ROUTE"),
            ("hidden_projection", dict(support_message="host_projection_rows=1"), "HOST_WORK"),
        ]
        for label, changes, verdict in route_cases:
            result = run_case(_Trace(con, **changes), c, expected, "strict")
            observed = result["result"]
            if not changes:
                control(label, "" if observed == verdict else observed)
            else:
                fault(label, "worker.run_case", observed if observed == verdict else "",
                      observed=observed, expected=verdict)
    survivors = [f["id"] for f in faults if not f["detected"]]
    rejected = [c["id"] for c in controls if not c["accepted"]]
    return dict(duckdb=duckdb.__version__, gpu_executed=False, route_telemetry="synthetic",
                injected=len(faults), detected=len(faults)-len(survivors), survivors=survivors,
                controls=len(controls), false_positives=rejected, faults=faults, clean=controls)


if __name__ == "__main__":
    report = mutation_report()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(bool(report["survivors"] or report["false_positives"])))
