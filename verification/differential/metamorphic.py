# SPDX-License-Identifier: Apache-2.0
"""Bag-preserving set algebra, three-valued partitions and projection rewrites.

The set oracle counts membership of each projected key in one scan of the base
table. It contains no SQL set operation, even when the candidate nests several.
"""
import random

from .model import Case


_OPS = ("UNION", "UNION ALL", "INTERSECT", "INTERSECT ALL", "EXCEPT", "EXCEPT ALL")
_KEYS = (
    ("g", "p", "k % 3"),
    ("p", "g % 3", "v % 5"),
    ("s", "p", "g"),
    ("d", "g", "p"),
    ("x", "p", "v % 7"),
    ("decv", "ts", "g"),
    ("h", "u", "p"),
)
_ORDER = "ORDER BY a NULLS LAST, b NULLS LAST, c NULLS LAST"


def _count(op: str, left: str, right: str) -> str:
    """Exact bag arithmetic on nonnegative BIGINT counts, including zero."""
    if op == "UNION ALL":
        return f"{left} + {right}"
    if op == "INTERSECT ALL":
        return f"least({left}, {right})"
    if op == "EXCEPT ALL":
        return f"greatest({left} - {right}, 0)"
    test = {
        "UNION": f"{left} > 0 OR {right} > 0",
        "INTERSECT": f"{left} > 0 AND {right} > 0",
        "EXCEPT": f"{left} > 0 AND {right} = 0",
    }[op]
    return f"CAST(CASE WHEN {test} THEN 1 ELSE 0 END AS BIGINT)"


def _sets(name: str, op: str, keys: tuple[str, str, str], *, table: str = "src",
          outer: str | None = None, right: bool = False, raw: bool = False,
          bound: int = 257, period: int = 3) -> Case:
    # Overlap is deliberate. Both operands can contribute identical keys, even
    # when a fixture's original rows are unique. rid is never part of the key.
    a, b, c = keys
    projection = f"{a} AS a, {b} AS b, {c} AS c"
    masks = (
        f"(rid % {period} <> 1 OR p IS NULL)",
        f"(rid % {period + 1} <> 2 AND (g IS NULL OR g % 2 = 0))",
        f"(rid % {period + 2} <= 1 OR v < 0)",
    )
    size = 3 if outer else 2
    leaves = [
        f"SELECT {projection} FROM {table} WHERE rid < {bound} AND {mask}"
        for mask in masks[:size]
    ]
    counts = ", ".join(
        f"count(*) FILTER (WHERE {mask}) AS n{i}" for i, mask in enumerate(masks[:size])
    )
    ref = (f"WITH freq AS (SELECT {projection}, {counts} FROM {table} "
           f"WHERE rid < {bound} GROUP BY 1, 2, 3)")
    if outer is None:
        tree = f"{leaves[0]} {op} {leaves[1]}"
        source = "freq"
        copies = _count(op, "n0", "n1")
    else:
        # A derived projection fixes the nesting even where SQL assigns
        # different precedence to the two operators. EXCEPT is never commuted.
        # UNION ALL is associative. Keep its homogeneous chains left-associated
        # because the pinned CPU engine can lose rows in the right-nested form.
        if op == outer == "UNION ALL":
            right = False
        i, j, k = (1, 2, 0) if right else (0, 1, 2)
        inner = f"SELECT a, b, c FROM ({leaves[i]} {op} {leaves[j]}) AS pair_rows"
        tree = f"{leaves[k]} {outer} {inner}" if right else f"{inner} {outer} {leaves[k]}"
        first = _count(op, f"n{i}", f"n{j}")
        ref += f", pair_freq AS (SELECT a, b, c, {first} AS m, n{k} AS t FROM freq)"
        source = "pair_freq"
        copies = _count(outer, "t", "m") if right else _count(outer, "m", "t")
    ref += f", expected AS (SELECT a, b, c, {copies} AS copies FROM {source}) "
    if raw:
        # Expansion is bounded by the sum of operand sizes. No order is
        # promised for identical rows. The runner compares full multisets.
        sql = f"SELECT a, b, c FROM ({tree}) AS members"
        ref += ("SELECT a, b, c FROM (SELECT a, b, c, unnest(range(copies)) AS occurrence "
                "FROM expected) AS expanded")
        return Case(name, sql, reference=ref)
    sql = (f"SELECT a, b, c, count(*) AS copies FROM ({tree}) AS members "
           f"GROUP BY a, b, c {_ORDER}")
    ref += f"SELECT a, b, c, copies FROM expected WHERE copies > 0 {_ORDER}"
    return Case(name, sql, reference=ref, ordered=True)


def _partition(name: str, pred: str, cut: int, *, grouped: bool, bound: int) -> Case:
    # No volatile or potentially throwing expressions are moved across the
    # three independent scans. UNKNOWN must have its own branch.
    parts = " UNION ALL ".join(
        f"SELECT g AS bucket, v AS amount, p AS flag FROM src WHERE rid < {bound} AND {term}"
        for term in (f"({pred})", f"NOT ({pred})", f"({pred}) IS NULL")
    )
    target = "bucket, " if grouped else ""
    original = "g AS bucket, " if grouped else ""
    tail = " GROUP BY bucket ORDER BY bucket NULLS LAST" if grouped else ""
    sql = (f"WITH parts AS ({parts}) SELECT {target}count(*) AS n, "
           f"count(*) FILTER (WHERE flag) AS yes_n, "
           f"sum(amount) FILTER (WHERE amount >= {cut} OR flag IS NULL) AS total "
           f"FROM parts{tail}")
    ref = (f"SELECT {original}count(*) AS n, count(CASE WHEN p THEN 1 END) AS yes_n, "
           f"sum(CASE WHEN p IS NULL OR {cut} <= v THEN v END) AS total "
           f"FROM src WHERE rid < {bound}{tail}")
    return Case(name, sql, reference=ref, ordered=True)


def _aliases(name: str, cut: int, bound: int, offset: int) -> Case:
    # Preserve positional identity through extra, repeated and reordered slots.
    # Reversing comparisons and swapping AND operands is valid for these pure
    # nullable inputs. A unique final rid fixes the tie order before slicing.
    sql = (f"WITH renamed AS (SELECT p AS flag, v AS first_v, rid AS seq, k AS code, "
           f"v AS second_v, g AS bucket FROM src WHERE rid < {bound}) "
           f"SELECT seq, echoed, code, original, bucket FROM "
           f"(SELECT bucket, second_v AS echoed, code, seq, first_v AS original, flag "
           f"FROM renamed) AS again WHERE (flag OR bucket IS NULL) AND {cut} <= original "
           f"ORDER BY echoed DESC NULLS LAST, seq LIMIT 37 OFFSET {offset}")
    ref = (f"SELECT rid AS seq, v AS echoed, k AS code, v AS original, g AS bucket "
           f"FROM src WHERE v >= {cut} AND (g IS NULL OR p) AND rid < {bound} "
           f"ORDER BY v DESC NULLS LAST, rid LIMIT 37 OFFSET {offset}")
    return Case(name, sql, reference=ref, ordered=True)


def fixed() -> list[Case]:
    cases = [
        _sets("set_" + op.lower().replace(" ", "_"), op, _KEYS[i % 3], raw=op.endswith("ALL"))
        for i, op in enumerate(_OPS)
    ]
    cases.extend([
        _sets("left_bag", "UNION ALL", _KEYS[0], outer="EXCEPT ALL"),
        _sets("right_bag", "EXCEPT ALL", _KEYS[2], outer="INTERSECT ALL", right=True, raw=True),
        _sets("mixed_set", "INTERSECT", _KEYS[1], outer="UNION ALL", right=True),
        _partition("tlp_group", "p OR v < 0", 23, grouped=True, bound=1021),
        _partition("tlp_scalar", "p AND k > g", -10, grouped=False, bound=257),
        _aliases("renamed_slots", -700, 1021, 0),
    ])
    return cases


def generate(rng: random.Random, index: int) -> list[Case]:
    bound = rng.choice((17, 63, 97, 257, 1021))
    cut = rng.randint(-7000, 7000)
    family = index % 5
    if family == 0:
        pred = rng.choice(("p", f"p AND v <= {cut}", f"v < {cut} OR k >= g",
                           "NOT p OR g = v % 5", "p AND (v IS NULL OR k < 0)"))
        return [_partition("tlp", pred, cut, grouped=rng.choice((True, False)), bound=bound)]
    if family == 1:
        return [_aliases("rebind", cut, bound, rng.randrange(5))]
    op = rng.choice(_OPS)
    nested = family != 2
    return [_sets("nested" if nested else "binary", op, rng.choice(_KEYS),
                  table=rng.choice(("src", "src", "dim", "aux")),
                  outer=rng.choice(_OPS) if nested else None, right=family == 4,
                  raw=rng.choice((True, False)), bound=bound, period=rng.randint(2, 7))]
