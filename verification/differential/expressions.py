# SPDX-License-Identifier: Apache-2.0
"""Type-directed scalar trees and expressions crossing the GPU program limits."""
from __future__ import annotations

import random

from .model import Case


# Each production gives its SQL and the *ordered* types of its operands.
# i = bounded BIGINT, f = DOUBLE, b = BOOLEAN, m = DECIMAL(18,3),
# t = TIMESTAMP, s = VARCHAR. Reduce unbounded integers before arithmetic.
_LEAVES = {
    "i": (
        "rid % 1013", "v::BIGINT", "g::BIGINT", "k % 997::BIGINT",
        "(u % 1009::UBIGINT)::BIGINT", "try_cast(h AS INTEGER)::BIGINT",
        "octet_length(b)", "length(s)", "extract(year FROM d)",
    ),
    "f": ("x", "v::DOUBLE", "g::DOUBLE", "decv::DOUBLE", "(rid % 127)::DOUBLE - 63.5::DOUBLE"),
    "b": ("p", "s IS NULL", "g < 3", "v >= 0", "x > 0::DOUBLE",
          "h < 0::HUGEINT", "u >= 9223372036854775808::UBIGINT", "d <= ts::DATE"),
    "m": ("decv", "v::DECIMAL(18,3)", "try_cast(x AS DECIMAL(18,3))",
          "try_cast(u AS DECIMAL(18,3))", "try_cast(h AS DECIMAL(18,3))"),
    "t": ("ts", "try_cast(d AS TIMESTAMP)", "ts::TIMESTAMP_MS::TIMESTAMP",
          "ts::TIMESTAMP_S::TIMESTAMP"),
    "s": ("left(s, 29)", "substr(s, 2, 19)", "h::VARCHAR", "u::VARCHAR",
          "v::VARCHAR", "d::VARCHAR", "ts::TIME::VARCHAR", "left(b::VARCHAR, 17)"),
}

_RULES = {
    "i": (
        ("{0} + {1}", "ii"), ("{0} - {1}", "ii"),
        ("({0} % 1009) * ({1} % 1013)", "ii"), ("{0} // nullif({1}, 0)", "ii"),
        ("({0} & 127) | ({1} & 255)", "ii"), ("abs({0})", "i"),
        ("length({0})", "s"), ("strlen({0})", "s"), ("extract(year FROM {0})", "t"),
        ("extract(month FROM {0})", "t"), ("try_cast({0} AS INTEGER)::BIGINT", "f"),
        ("try_cast({0} AS SMALLINT)::BIGINT", "m"), ("{0}::BIGINT", "b"),
        ("greatest({0}, {1}, {2})", "iii"),
    ),
    "f": (
        ("{0} + {1}", "ff"), ("{0} - {1}::DOUBLE", "fi"),
        ("{0} / nullif({1}::DOUBLE, 0::DOUBLE)", "fi"), ("abs({0})", "f"),
        ("{0}::DOUBLE", "m"), ("{0}::DOUBLE", "i"),
    ),
    "b": (
        ("{0} AND {1}", "bb"), ("{0} OR {1}", "bb"), ("NOT {0}", "b"),
        ("{0} IS NOT TRUE", "b"), ("{0} IS DISTINCT FROM {1}", "ii"),
        ("{0} IS NOT DISTINCT FROM {1}", "ff"), ("{0} < {1}", "tt"),
        ("{0} >= {1}", "mm"), ("{0} > {1}", "ii"), ("{0} <= {1}", "ff"),
        ("{0} IS NULL", "s"), ("contains({0}, 'a')", "s"),
        ("{0} BETWEEN least({1}, {2}) AND greatest({1}, {2})", "iii"),
    ),
    "m": (
        ("({0} % 100003)::DECIMAL(18,3)", "i"), ("try_cast({0} AS DECIMAL(18,3))", "f"),
        ("try_cast({0} AS DECIMAL(7,2))::DECIMAL(18,3)", "m"),
        ("try_cast({0}::DECIMAL(24,3) + {1}::DECIMAL(24,3) AS DECIMAL(18,3))", "mm"),
        ("try_cast({0}::DECIMAL(38,7) AS DECIMAL(18,3))", "m"),
    ),
    "t": (
        ("{0}::DATE::TIMESTAMP", "t"), ("{0}::TIMESTAMP_MS::TIMESTAMP", "t"),
        # DuckDB 1.3.0 may infer a non-null DATE_TRUNC from nullable input
        # and drop a later COALESCE arm. Keep strictness visible at this node.
        ("CASE WHEN {0} IS NOT DISTINCT FROM NULL THEN NULL::TIMESTAMP "
         "ELSE date_trunc('hour', {0})::TIMESTAMP END", "t"),
        ("CASE WHEN {0} IS NOT DISTINCT FROM NULL THEN NULL::TIMESTAMP "
         "ELSE date_trunc('month', {0})::TIMESTAMP END", "t"),
    ),
    "s": (
        ("lower({0})", "s"), ("upper(trim({0}))", "s"), ("substr({0}, 2, 9)", "s"),
        ("concat({0}, '/', {1})", "ss"), ("replace({0}, 'a', 'é')", "s"),
        ("regexp_replace({0}, '^ab', 'Ω')", "s"), ("{0}::VARCHAR", "m"),
        ("{0}::VARCHAR", "t"), ("{0}::VARCHAR", "i"),
    ),
}


def _tree(rng: random.Random, kind: str, depth: int, *, root: bool = False) -> str:
    """Each recursive call returns one parenthesized expression of the requested type."""
    if depth <= 0 or (not root and rng.random() < 0.27):
        return f"({rng.choice(_LEAVES[kind])})"
    choice = rng.randrange(8)
    if choice == 0:
        template, args = "CASE WHEN {0} THEN {1} ELSE {2} END", "b" + kind * 2
    elif choice == 1:
        template, args = "coalesce({0}, {1})", kind * 2
    elif choice == 2:
        template, args = "nullif({0}, {1})", kind * 2
    else:
        template, args = rng.choice(_RULES[kind])
    children = [_tree(rng, child, depth - 1) for child in args]
    return "(" + template.format(*children) + ")"


def _inputs(width: int, *, offset: int = 0, source: str = "src") -> str:
    """Give each operand its own binding even when the base columns repeat."""
    leaves = ("v::BIGINT", "k % 103", "g::BIGINT", "(u % 97)::BIGINT",
              "try_cast(h AS SMALLINT)::BIGINT", "p::BIGINT", "extract(day FROM d)")
    columns = []
    for i in range(width):
        leaf = leaves[(i + offset) % len(leaves)]
        columns.append(f"coalesce({leaf}, {i + 1}) + rid % {17 + i + offset} AS a{i}")
    return f"(SELECT rid, v, p, {', '.join(columns)} FROM {source}) AS inputs"


def _wide(width: int, offset: int = 0, source: str = "src") -> Case:
    # A pure binary sum with n distinct inputs needs 2n - 1 instructions.
    terms = [f"a{i}" for i in range(width)]
    total = " + ".join(terms)
    independent = " + ".join(f"sum({term})" for term in terms)
    src = _inputs(width, offset=offset, source=source)
    return Case(f"inputs_{width}", f"SELECT sum({total}) FROM {src}",
                reference=f"SELECT {independent} FROM {src}")


def _pressure(depth: int, source: str = "src", offset: int = 0) -> Case:
    # Lowering the ELSE and condition before descending into THEN keeps two
    # operands live per level. The flat form instead tests the first failed guard.
    bits = [f"(p OR rid % {i + 3 + offset} <> 0) AS b{i}" for i in range(depth)]
    data = f"(SELECT rid, v, {', '.join(bits)} FROM {source}) AS inputs"
    nested = "v"
    for i in reversed(range(depth)):
        nested = f"CASE WHEN b{i} THEN {nested} ELSE {i + offset} END"
    flat = " ".join(f"WHEN b{i} IS NOT TRUE THEN {i + offset}" for i in range(depth))
    return Case(f"live_{depth}", f"SELECT sum({nested}) FROM {data}",
                reference=f"SELECT sum(CASE {flat} ELSE v END) FROM {data}")


def _short_circuit(width: int, offset: int = 0, source: str = "src") -> list[Case]:
    # v+INT_MAX must never be evaluated on positive rows. The independent
    # reference widens BEFORE addition, making either evaluation order safe.
    data = _inputs(width, offset=offset, source=source)
    total = " + ".join(f"a{i}" for i in range(width))
    then = f"WHEN v > 0 THEN {total}"
    safe = f"SELECT sum(CASE {then} ELSE 2147483647::BIGINT + v END) FROM {data}"
    return [
        Case(f"guard_else_{width}", f"SELECT sum(CASE {then} ELSE 2147483647 + v END) FROM {data}",
             reference=safe),
        Case(f"guard_coalesce_{width}",
             f"SELECT sum(coalesce(CASE {then} END, 2147483647 + v)) FROM {data}", reference=safe),
    ]


def fixed() -> list[Case]:
    """Exercise deterministic boundaries on every profile, including the empty one."""
    return [
        Case("nested_cast_filter", """SELECT v::BIGINT % 17,
             count(*) FILTER (WHERE CASE WHEN h::VARCHAR IS NULL THEN p ELSE s IS NULL END)
             FROM aux GROUP BY 1""",
             reference="""SELECT v::BIGINT % 17,
             count(CASE WHEN (CASE WHEN h IS NULL THEN p ELSE s IS NULL END) THEN 1 END)
             FROM aux GROUP BY 1"""),
        Case("rounding", """SELECT i, z::INTEGER, z::HUGEINT, try_cast(z AS INTEGER),
                               z::DECIMAL(9,0) FROM (VALUES (0,-2.5::DOUBLE), (1,-0.5::DOUBLE),
                               (2,0.5::DOUBLE), (3,2.5::DOUBLE), (4,NULL)) t(i,z) ORDER BY i""",
             ordered=True),
        Case("precision", """SELECT rid, try_cast(decv AS DECIMAL(7,3)), decv::DECIMAL(38,9),
                              try_cast(h AS DECIMAL(18,3)), try_cast(u AS BIGINT),
                              try_cast(x AS SMALLINT), try_cast(x AS DECIMAL(18,3))
                              FROM src ORDER BY rid LIMIT 131""", ordered=True),
        Case("units", """SELECT rid, ts::TIME, ts::DATE, d::TIMESTAMP,
                          ts::TIMESTAMP_S::TIMESTAMP, ts::TIMESTAMP_MS::TIMESTAMP,
                          extract(year FROM ts::TIMESTAMP_MS) FROM src ORDER BY rid LIMIT 131""",
             ordered=True),
        Case("nanos", """SELECT i, x::VARCHAR, x::TIMESTAMP FROM (VALUES
                         (0, TIMESTAMP_NS '1969-12-31 23:59:59.999999999'),
                         (1, TIMESTAMP_NS '2000-02-29 12:13:14.765432109'),
                         (2, NULL)) t(i,x) ORDER BY i""", ordered=True),
        Case("row_formats", """SELECT rid, decv::VARCHAR, h::VARCHAR, u::VARCHAR, d::VARCHAR,
                                ts::VARCHAR, octet_length(b), b::VARCHAR FROM dim"""),
        Case("format_device", """SELECT sum(strlen(decv::VARCHAR)), sum(strlen(h::VARCHAR)),
                                 sum(strlen(u::VARCHAR)), sum(strlen(ts::TIMESTAMP_MS::VARCHAR)),
                                 sum(octet_length(b)), sum(strlen(b::VARCHAR)) FROM src""",
             require_device=True),
        Case("mixed_inputs", """SELECT sum(CASE WHEN p AND v>g THEN v::BIGINT ELSE k%127 END),
                                count(*) FILTER (WHERE ts::DATE=d), sum(try_cast(x AS INTEGER)),
                                count(try_cast(h AS BIGINT)), max(length(s)), min(decv) FROM src"""),
        Case("binding_reuse", """SELECT sum((k%101) + (k%101)), sum(v::BIGINT + v::BIGINT),
                                 sum(v::BIGINT + k%101), sum((k%101) + v::BIGINT)
                                 FROM src WHERE p IS NOT FALSE"""),
        Case("hidden_narrow", """SELECT sum(CASE WHEN v BETWEEN -128 AND 127 THEN v::TINYINT
                                 ELSE 0::TINYINT END) FROM src""",
             reference="SELECT sum(coalesce(try_cast(v AS TINYINT), 0::TINYINT)) FROM src"),
        Case("hidden_math", "SELECT count(CASE WHEN v >= 0 THEN sqrt(v) END) FROM src",
             reference="SELECT count(*) FROM src WHERE v >= 0"),
        Case("where_first", "SELECT sum(2147483647 + v) FROM src WHERE v <= 0",
             reference="SELECT sum(2147483647::BIGINT + v) FROM src WHERE v <= 0"),
        Case("text", """SELECT rid, regexp_replace(s,'^a','Ω'), regexp_replace(s,'a','_','g'),
                         replace(s,'ab',''), coalesce(left(s,8),v::VARCHAR)
                         FROM aux ORDER BY rid""", ordered=True),
        Case("m4_unicode_case_2pass",
             """SELECT id, upper(txt), lower(txt) FROM (VALUES
                    (0, 'straße'), (1, 'ﬁle'), (2, 'İstanbul'),
                    (3, 'ΜΆΪΟΣ'), (4, 'abcXYZ'), (5, NULL)
                ) t(id, txt) ORDER BY id""",
             ordered=True),
        Case("m4_regex_nfa_captures",
             """SELECT rid,
                       regexp_matches(s, 'a.*?b', 'i'),
                       regexp_extract(coalesce(s, 'k12-v34'), '([a-z]+)([0-9]+)', 2),
                       regexp_replace(coalesce(s, 'foo-123-bar'), '([a-z]+)-([0-9]+)', '\\2:\\1', 'g')
                FROM aux ORDER BY rid""",
             ordered=True),
        *[_wide(n) for n in (8, 9, 32, 33)],
        *[_pressure(n) for n in (7, 8, 21, 22)],
        *_short_circuit(8), *_short_circuit(33),
        # The VALUES witnesses do not disappear when src has zero rows.
        Case("overflow", """SELECT CASE WHEN a>0 THEN 2147483647+a ELSE 0 END
                             FROM (VALUES (1::INTEGER),(-1),(NULL)) t(a)""",
             error="OutOfRangeException"),
        Case("narrow_error", """SELECT a::DECIMAL(4,2) FROM
                                (VALUES (100.00::DECIMAL(9,2)), (1.00), (NULL)) t(a)""",
             error="ConversionException"),
        # In DuckDB 1.3 the aggregate argument is computed before its FILTER.
        Case("filter_error", """SELECT sum(2147483647+a) FILTER (WHERE a<=0)
                                FROM (VALUES (1::INTEGER),(-1),(NULL)) t(a)""",
             error="OutOfRangeException"),
        Case("after_error", "SELECT count(*), sum(v) FROM src"),
    ]


def generate(rng: random.Random, index: int) -> list[Case]:
    """Stratify execution sites while drawing independent subtrees from the caller's RNG."""
    source = rng.choice(("src", "src", "src", "dim", "aux"))
    depth = rng.randint(2, 5)
    family = index % 9
    if family == 6:
        return [_wide(rng.choice((7, 8, 9, 15, 16, 17, 31, 32, 33, 65)),
                      rng.randrange(31), source)]
    if family == 7:
        return [_pressure(rng.choice((6, 7, 8, 9, 20, 21, 22, 23)), source, rng.randrange(23))]
    if family == 8:
        return _short_circuit(rng.choice((2, 8, 9, 27, 30, 31, 32, 33, 64)), rng.randrange(29), source)

    predicate = _tree(rng, "b", depth, root=True)
    if family < 3:
        kind = rng.choice(("i", "f", "m", "s", "t", "b"))
        left = _tree(rng, kind, depth, root=True)
        right = _tree(rng, kind, depth - 1)
        limit = rng.choice((1, 17, 64, 129))
        return [Case("projection",
                     f"""SELECT rid, {predicate}, CASE WHEN {predicate} THEN {left} ELSE {right} END,
                         coalesce({left}, {right}) FROM {source} ORDER BY rid LIMIT {limit}""",
                     reference=f"""SELECT rid, flag, if(flag,a,b),
                         CASE WHEN a IS NOT DISTINCT FROM NULL THEN b ELSE a END FROM
                         (SELECT rid, {predicate} flag, {left} a, {right} b FROM {source}) t
                         ORDER BY rid LIMIT {limit}""", ordered=True)]
    # Avoid order-dependent FP sums, especially on the nonfinite profile.
    value = _tree(rng, rng.choice(("i", "m")), depth, root=True)
    if family == 3:
        # Make null exclusion explicit. DuckDB 1.3.0 can rewrite COUNT over a
        # nullable temporal subtree to COUNT(*) when statistics are present.
        return [Case("filter", f"""SELECT count(*), count(*) FILTER (WHERE {value} IS DISTINCT FROM NULL),
                                sum({value}) FROM {source} WHERE {predicate}""",
                     reference=f"""SELECT count(CASE WHEN flag THEN 1 END),
                           count(CASE WHEN flag THEN a END), sum(CASE WHEN flag THEN a END)
                           FROM (SELECT {predicate} flag, {value} a FROM {source}) t""")]
    if family == 4:
        key = _tree(rng, "i", depth - 1)
        return [Case("grouped", f"""SELECT ({key} % 17) AS bucket, count(*), sum({value}),
                                   count(*) FILTER (WHERE {predicate}), min({value})
                                   FROM {source} GROUP BY 1""")]
    sibling = _tree(rng, "s", depth, root=True)
    return [Case("aggregate", f"""SELECT sum(CASE WHEN {predicate} THEN {value} END),
                                min({value}), max({value}), sum(strlen({sibling})),
                                count(*) FILTER (WHERE ({predicate}) IS NOT DISTINCT FROM NULL) FROM {source}""")]
