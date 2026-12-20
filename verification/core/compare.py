# SPDX-License-Identifier: Apache-2.0
"""Shared result comparators: exact typed differential + 3-stage tie-aware SQL oracle.

The typed differential comparator (bag, total-order, and ordered peer-group semantics)
lives here; the 3-stage tie-aware SQL oracle comparator is re-exported cleanly from
``verification.variants.harness`` with zero duplication and zero circular imports.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
import datetime as dt
from decimal import Decimal
import hashlib
from itertools import groupby
import json
import math
from uuid import UUID

from verification.variants.harness import (
    DEFAULT_ABS_TOL,
    DEFAULT_CPU_THREADS,
    DEFAULT_REL_TOL,
    INT64_MAX,
    INT64_MIN,
    cell_matches,
    compare_query_results,
    normalize_row,
    normalize_value,
    parse_sql_structure,
    row_matches,
    rows_match_exact,
    rows_match_multiset,
)


_REL = 1e-6
_ABS = 1e-9


def encode(v):
    """Lossless JSON for DuckDB Python scalar results, including nested NULLs."""
    if v is None or type(v) in (int, bool, str):
        return v
    if isinstance(v, float):
        return ["f", v.hex()]
    if isinstance(v, Decimal):
        return ["d", str(v)]
    if isinstance(v, bytes):
        return ["bytes", v.hex()]
    if isinstance(v, UUID):
        return ["uuid", v.hex]
    if isinstance(v, dt.timedelta):
        return ["interval", v.days, v.seconds, v.microseconds]
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return [type(v).__name__, v.isoformat()]
    if isinstance(v, dict):
        return ["fields", [[encode(k), encode(x)] for k, x in v.items()]]
    if isinstance(v, (tuple, list)):
        return [type(v).__name__, [encode(x) for x in v]]
    raise TypeError(f"No result comparator for {type(v)!r}")


def _shape(value, floats):
    """Keep all types, nesting and special values exact. Extract finite floats."""
    if not isinstance(value, list):
        return type(value), value
    tag = value[0]
    if tag == "f":
        x = float.fromhex(value[1])
        if math.isfinite(x):
            floats.append(x)
            return ("f",)
        return "f", "nan" if math.isnan(x) else x
    if tag in ("list", "tuple"):
        return tag, tuple(_shape(v, floats) for v in value[1])
    if tag == "fields":
        return tag, tuple((_shape(k, floats), _shape(v, floats)) for k, v in value[1])
    return tuple(value)


def _parts(row):
    floats = []
    shape = tuple(_shape(v, floats) for v in row)
    return shape, tuple(floats)


def _close(a, b):
    return len(a) == len(b) and all(math.isclose(x, y, rel_tol=_REL, abs_tol=_ABS) for x, y in zip(a, b))


def same_value(a, b):
    if type(a) is not type(b):
        return False
    if not isinstance(a, list):
        return a == b
    left, right = [], []
    return _shape(a, left) == _shape(b, right) and _close(left, right)


def _row_match(a, b):
    return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))


def _match_vectors(left, right):
    """Find a capacitated bipartite matching for one exact row shape.

    Approximate equality is non-transitive. Even an exact pair may have to
    split to accommodate two other values. A successful sorted pairing is a
    cheap certificate. Otherwise every assigned edge remains reversible.
    """
    if left == right or all(_close(a, b) for a, b in zip(sorted(left), sorted(right))):
        return True
    need, free = Counter(left), Counter(right)
    owners = defaultdict(Counter)
    for point in need.keys() & free.keys():
        count = min(need[point], free[point])
        owners[point][point] = count
        need[point] -= count
        free[point] -= count

    # Index a selective coordinate. For relative tolerance r < 1/2, every
    # candidate is within max(abs_tol, r*abs(x)/(1-r)). Use a generous bound
    # for rounding, then verify every coordinate with the original predicate.
    axis = max(range(len(left[0])), key=lambda i: len({v[i] for v in free}))
    points = sorted(free, key=lambda v: v[axis])
    coords = [v[axis] for v in points]

    def neighbors(x):
        center = x[axis]
        radius = 2 * max(_ABS, _REL * abs(center))
        lo, hi = bisect_left(coords, center - radius), bisect_right(coords, center + radius)
        for i in range(lo, hi):
            if _close(x, points[i]):
                yield points[i]

    for start, remaining in need.items():
        while remaining:
            # Follow compatible edges left-to-right, assigned edges backwards.
            queue = deque([start])
            back = {start: None}
            parent = {}
            end = None
            while queue and end is None:
                x = queue.popleft()
                for y in neighbors(x):
                    if y in parent:
                        continue
                    parent[y] = x
                    if free[y]:
                        end = y
                        break
                    for owner in owners[y]:
                        if owner not in back:
                            back[owner] = y
                            queue.append(owner)
            if end is None:
                return False
            # Move the largest possible number of duplicates along this path.
            amount = min(remaining, free[end])
            path = []
            y = end
            while y is not None:
                x = parent[y]
                old = back[x]
                path.append((x, y, old))
                if old is not None:
                    amount = min(amount, owners[old][x])
                y = old
            for x, y, old in path:
                owners[y][x] += amount
                if old is not None:
                    owners[old][x] -= amount
                    if not owners[old][x]:
                        del owners[old][x]
            free[end] -= amount
            remaining -= amount
    return True


def _bag(expected, actual):
    def partition(rows):
        buckets = defaultdict(list)
        for row in rows:
            shape, vector = _parts(row)
            buckets[shape].append(vector)
        return buckets

    left, right = partition(expected), partition(actual)
    for shape, vectors in left.items():
        other = right.get(shape, ())
        if len(vectors) != len(other) or (vectors[0] and not _match_vectors(vectors, other)):
            sample = next(row for row in expected if _parts(row)[0] == shape)
            return f"Missing row or multiplicity mismatch for {str(sample)[:250]}"
    return ""


def _columns(ordered, width):
    if not isinstance(ordered, (tuple, list)):
        raise ValueError("Expected bool or a sequence of zero-based order columns")
    if any(type(i) is not int or i < 0 or (width is not None and i >= width) for i in ordered):
        raise ValueError(f"Invalid order columns {ordered!r} for result width {width}")
    return tuple(ordered)


def _groups(rows, columns):
    # SQL ORDER BY peers share exact keys. NaNs and the two zeros each
    # form one peer class. A fuzzy relation cannot define equivalence classes.
    return groupby(rows, key=lambda row: _parts(row[i] for i in columns))


def compare_rows(expected, actual, ordered):
    """True compares positions, False compares bags, indices compare ordered bags."""
    if len(expected) != len(actual):
        return f"Expected {len(expected)} rows, got {len(actual)}"
    if ordered is True:
        for i, (a, b) in enumerate(zip(expected, actual)):
            if not _row_match(a, b):
                return f"Row {i}, expected {str(a)[:240]}, got {str(b)[:240]}"
        return ""
    if ordered is False:
        return _bag(expected, actual)
    columns = _columns(ordered, len(expected[0]) if expected else None)
    if columns:
        last = max(columns)
        if any(len(a) <= last or len(b) <= last for a, b in zip(expected, actual)):
            return f"Missing ordering column {last}"
    offset = 0
    for (ka, a), (kb, b) in zip(_groups(expected, columns), _groups(actual, columns)):
        if ka != kb:
            return f"Different ordering keys at row {offset}"
        left, right = list(a), list(b)
        if len(left) != len(right):
            return f"Peer group at row {offset} expected {len(left)} rows, got {len(right)}"
        diff = _bag(left, right)
        if diff:
            return f"Peer group at row {offset}: {diff}"
        offset += len(left)
    return "" if offset == len(expected) else f"Different peer groups at row {offset}"


def fetch(cur):
    desc = [str(c[1]) for c in cur.description]
    return {"types": desc, "rows": [[encode(v) for v in row] for row in cur.fetchall()]}


def compare(expected, actual, ordered):
    if expected.get("error") or actual.get("error"):
        if expected.get("error") == actual.get("error"):
            return ""
        return f"Expected {expected.get('error','success')}, got {actual.get('error','success')}"
    if expected["types"] != actual["types"]:
        return f"Return types {actual['types']} differ from {expected['types']}"
    if type(ordered) is not bool:
        _columns(ordered, len(expected["types"]))
    return compare_rows(expected["rows"], actual["rows"], ordered)


def digest(answer, ordered):
    """Hash exact values, canonicalizing permutations only within allowed ties."""
    if "error" in answer:
        return answer["error"]
    sha = hashlib.sha256()
    sha.update(str(answer["types"]).encode())
    if type(ordered) is bool:
        groups = [answer["rows"]]
    else:
        columns = _columns(ordered, len(answer["types"]))
        groups = (group for _, group in _groups(answer["rows"], columns))
    for group in groups:
        items = (json.dumps(row, separators=(",", ":"), ensure_ascii=False) for row in group)
        for item in items if ordered is True else sorted(items):
            sha.update(item.encode())
            sha.update(b"\n")
    return sha.hexdigest()


__all__ = [
    "DEFAULT_ABS_TOL",
    "DEFAULT_CPU_THREADS",
    "DEFAULT_REL_TOL",
    "INT64_MAX",
    "INT64_MIN",
    "cell_matches",
    "compare",
    "compare_query_results",
    "compare_rows",
    "digest",
    "encode",
    "fetch",
    "normalize_row",
    "normalize_value",
    "parse_sql_structure",
    "row_matches",
    "rows_match_exact",
    "rows_match_multiset",
    "same_value",
]
