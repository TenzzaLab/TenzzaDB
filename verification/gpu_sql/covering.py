# SPDX-License-Identifier: Apache-2.0
"""Deterministic mixed-level covering arrays and join/aggregate signatures.

Domains describe an unconstrained product of legal settings. Use separate
domains for machines with different capabilities. Count executed configurations
separately from planned ones. A budget setting alone says nothing about spills.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations, product
import math
import random

from .model import Case


def _level(value):
    # Distinguish a Boolean switch from the integer 0 or 1 in JSON manifests.
    if type(value) not in (str, int, bool, float, type(None)):
        raise ValueError(f"Expected a JSON scalar level, got {value!r}")
    if type(value) is float and not math.isfinite(value):
        raise ValueError("Nonfinite configuration level")
    return type(value), value


def _schema(domains, strength):
    if not isinstance(domains, dict) or not domains:
        raise ValueError("At least one domain is required")
    if type(strength) is not int or not 1 <= strength <= len(domains):
        raise ValueError("Strength must be an integer between 1 and the number of axes")
    for name, levels in domains.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Expected a nonempty string axis name")
        if not isinstance(levels, (list, tuple)) or not levels:
            raise ValueError(f"Expected a nonempty list of levels for {name!r}")
        if len({_level(v) for v in levels}) != len(levels):
            raise ValueError(f"Duplicate level in {name!r}")
    # Start with the largest compulsory product. Dict insertion order and the
    # process hash seed must not influence any random draw.
    return sorted(domains, key=lambda name: (-len(domains[name]), name))


def _project(row, axes):
    return tuple(row[i] for i in axes)


def _extend(rows, sizes, axis, strength, rng):
    """Cover all new interactions containing this axis, leaving old cells fixed."""
    targets = [prefix + (axis,) for prefix in combinations(range(axis), strength - 1)]
    missing = {axes: set(product(*(range(sizes[j]) for j in axes))) for axes in targets}

    def fill(row, column, assess):
        best = -1
        choices = []
        for level in range(sizes[column]):
            row[column] = level
            score = sum(_project(row, axes) in missing[axes] for axes in assess)
            if score > best:
                best = score
                choices = [level]
            elif score == best:
                choices.append(level)
        row[column] = rng.choice(choices)

    def record(row):
        for axes in targets:
            missing[axes].discard(_project(row, axes))

    rng.shuffle(rows)
    for row in rows:
        row.append(-1)
        fill(row, axis, targets)
        record(row)

    # Every additional row has one mandatory uncovered witness. Complete its
    # other coordinates greedily, scoring newly determined projections only.
    for axes in targets:
        pending = sorted(missing[axes])
        rng.shuffle(pending)
        for values in pending:
            if values not in missing[axes]:
                continue
            row = [-1] * (axis + 1)
            for j, v in zip(axes, values):
                row[j] = v
            free = [j for j, v in enumerate(row) if v < 0]
            rng.shuffle(free)
            for j in free:
                assess = [p for p in targets if j in p and all(k == j or row[k] >= 0 for k in p)]
                fill(row, j, assess)
            record(row)
            rows.append(row)


def _prune(rows, strength):
    """Reverse-delete rows whose every witness also occurs in another row."""
    axes = list(combinations(range(len(rows[0])), strength))
    counts = {a: Counter(_project(r, a) for r in rows) for a in axes}
    keep = []
    for row in reversed(rows):
        if any(counts[a][_project(row, a)] == 1 for a in axes):
            keep.append(row)
        else:
            for a in axes:
                counts[a][_project(row, a)] -= 1
    return reversed(keep)


def plan_cases(domains: dict[str, list], strength: int, seed: int) -> list[dict]:
    """Cover every strength-way tuple. The greedy plan need not be minimal.

    Only the requested projections are enumerated. The full product is
    required when strength equals the number of dimensions.
    """
    names = _schema(domains, strength)
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    rng = random.Random(seed)
    sizes = [len(domains[n]) for n in names]
    rows = [list(values) for values in product(*(range(n) for n in sizes[:strength]))]
    rng.shuffle(rows)
    for axis in range(strength, len(names)):
        _extend(rows, sizes, axis, strength, rng)
    if len(rows) > math.prod(sizes[:strength]):
        rows = _prune(rows, strength)
    return [{name: domains[name][v] for name, v in zip(names, row)} for row in rows]


def coverage_stats(domains: dict[str, list], strength: int, rows, *, missing_limit: int = 10) -> dict:
    """Recount distinct projected tuples from supplied rows, including partial runs.

    Reject malformed observations instead of crediting unrecognized levels.
    The count of missing tuples is exact even when the example list is capped.
    """
    names = sorted(_schema(domains, strength))
    if type(missing_limit) is not int or missing_limit < 0:
        raise ValueError("Expected a nonnegative missing_limit")
    indices = {name: {_level(v): i for i, v in enumerate(domains[name])} for name in names}
    unique = set()
    n = 0
    for n, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or row.keys() != domains.keys():
            raise ValueError(f"Axis mismatch in row {n}")
        try:
            unique.add(tuple(indices[name][_level(row[name])] for name in names))
        except KeyError as exc:
            raise ValueError(f"Unknown level in row {n}: {exc}") from exc

    total = covered = 0
    examples, breakdown = [], []
    for positions in combinations(range(len(names)), strength):
        axes = [names[i] for i in positions]
        sizes = [len(domains[k]) for k in axes]
        need = math.prod(sizes)
        observed = {tuple(row[i] for i in positions) for row in unique}
        total += need
        covered += len(observed)
        gap = need - len(observed)
        breakdown.append(dict(axes=axes, total=need, covered=len(observed), missing=gap))
        if gap and len(examples) < missing_limit:
            for item in product(*(range(s) for s in sizes)):
                if item not in observed:
                    examples.append({key: domains[key][v] for key, v in zip(axes, item)})
                    if len(examples) == missing_limit:
                        break
    return dict(strength=strength, total=total, covered=covered, missing=total-covered,
                complete=covered == total, fraction=covered/total, rows=n,
                unique_rows=len(unique), duplicates=n-len(unique), missing_examples=examples,
                by_axes=breakdown)


def risk_domains() -> dict[str, list]:
    """SQL dimensions. Append a 'budget' axis for three-way execution planning."""
    return {"join": ["inner", "left", "right", "full"],
            "agg": ["scalar", "grouped", "filtered"],
            "nulls": ["valid", "ordinary", "safe"]}


def risk_signature(name: str) -> dict | None:
    """Recover the SQL axes of a generated case from its unprefixed name."""
    parts = name.split("_")
    if len(parts) != 4 or parts[0] != "risk":
        return None
    domains = risk_domains()
    signature = dict(zip(domains, parts[1:]))
    return signature if all(v in domains[k] for k, v in signature.items()) else None


def _source(table, limit, modulus, unmatched, nulls):
    # Within the prefix, probes and builds share a key domain with duplicates.
    # The final residue is private to each side to exercise outer padding.
    tail = "(rid % 3)::INTEGER"
    if nulls != "valid":
        tail = f"CASE WHEN rid % 5 = 2 THEN NULL ELSE {tail} END"
    return f"""SELECT rid, g, v, p, decv,
               CASE WHEN rid % {modulus} = {modulus-1} THEN {unmatched} ELSE rid % {modulus} END AS k0,
               {tail} AS k1 FROM {table} WHERE rid < {limit}"""


def _risk(join, agg, nulls, rows, build, modulus):
    name = f"risk_{join}_{agg}_{nulls}"
    if risk_signature(name) is None:
        raise ValueError(f"Unknown join signature {name!r}")
    left = _source("src", rows, modulus, -1, nulls)
    right = _source("dim", build, modulus, -2, nulls)
    op = "IS NOT DISTINCT FROM" if nulls == "safe" else "="
    condition = f"a.k0 = b.k0 AND a.k1 {op} b.k1"
    counts = "count(*), count(a.rid), count(b.rid), count(a.v), count(b.v)"
    outputs = {
        "scalar": f"{counts}, sum(a.v), sum(b.v), min(a.v), max(b.v)",
        "grouped": f"a.g, b.g, {counts}, sum(a.decv), sum(b.decv), avg(a.v), avg(b.v)",
        "filtered": f"""a.g, b.g, {counts}, count(DISTINCT a.v), count(DISTINCT b.v),
                       sum(a.v) FILTER (WHERE b.p), sum(b.v) FILTER (WHERE a.p IS NULL)""",
    }
    tail = "" if agg == "scalar" else " GROUP BY a.g, b.g ORDER BY 1 NULLS FIRST, 2 NULLS LAST"
    sql = (f"SELECT {outputs[agg]} FROM ({left}) a {join.upper()} JOIN ({right}) b "
           f"ON {condition}{tail}")

    # Independently construct the bag of row-id pairs, including one row per
    # unmatched id on each preserved side. Keep keys with NULL explicit.
    equality = "a.k1 = b.k1"
    if nulls == "safe":
        equality = "(a.k1 = b.k1 OR (a.k1 IS NULL AND b.k1 IS NULL))"
    emit = ["SELECT lid, rid FROM matches"]
    if join in ("left", "full"):
        emit.append("SELECT rid, NULL::BIGINT FROM l WHERE rid NOT IN (SELECT lid FROM matches)")
    if join in ("right", "full"):
        emit.append("SELECT NULL::BIGINT, rid FROM r WHERE rid NOT IN (SELECT rid FROM matches)")
    reference = f"""WITH l AS MATERIALIZED ({left}), r AS MATERIALIZED ({right}),
        matches AS MATERIALIZED (
            SELECT a.rid AS lid, b.rid AS rid FROM l a CROSS JOIN r b
            WHERE (a.k0 = b.k0 AND {equality}) IS TRUE),
        pairs AS ({' UNION ALL '.join(emit)})
        SELECT {outputs[agg]} FROM pairs t LEFT JOIN l a ON t.lid = a.rid
        LEFT JOIN r b ON t.rid = b.rid{tail}"""
    return Case(name, sql, reference=reference, ordered=True)


def risk_case(join: str, agg: str, nulls: str) -> Case:
    return _risk(join, agg, nulls, 1025, 97, 7)


def fixed() -> list[Case]:
    """A reproducible pairwise SQL panel for quick checks."""
    return [risk_case(**row) for row in plan_cases(risk_domains(), 2, 701)]


def exhaustive() -> list[Case]:
    """The full JOIN × aggregate × key-NULL matrix."""
    domains = risk_domains()
    return [risk_case(**dict(zip(domains, levels))) for levels in product(*domains.values())]


def generate(rng: random.Random, index: int) -> list[Case]:
    """Vary input sizes and duplicate frequency independently of the signature."""
    values = [rng.choice(levels) for levels in risk_domains().values()]
    rows = rng.choice((31, 32, 33, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025))
    return [_risk(*values, rows, rng.choice((17, 31, 64, 97)), rng.choice((4, 5, 7, 11)))]
