# SPDX-License-Identifier: Apache-2.0
"""Join multiplicity, three-valued membership and payload transport.

Each bounded operand contains at most one row per rid. References for existence
use a set of matched row ids, independent of DuckDB's choice of build side.
"""

import random

from .model import Case


def _input(table: str, rows: int) -> str:
    return f"SELECT * FROM {table} WHERE rid < {rows}"


def _pairs(name, left, right, kind, predicate, *, width=0, limit=None, reference=None):
    payloads = (
        "",
        ", a.v, b.v, a.g, b.k",
        ", a.s, b.s, a.x, b.x, a.d, b.ts, a.decv, b.decv, a.h, b.h, a.u, b.u, a.p, b.p",
    )
    suffix = " ORDER BY 1 NULLS LAST, 2 NULLS LAST"
    if limit is not None:
        suffix += f" LIMIT {limit}"
    sql = (f"SELECT a.rid, b.rid{payloads[width]} FROM ({left}) a {kind} JOIN ({right}) b "
           f"ON {predicate}{suffix}")
    return Case(name, sql, reference=reference, ordered=True)


def _hits(left, right, predicate):
    # DuckDB 1.3 RIGHT_SEMI / RIGHT_ANTI can disagree on residual predicates.
    # IS TRUE excludes UNKNOWN. Group by probe id to collapse matching build
    # rows while preserving the multiplicity of equal-valued probe rows.
    return (f"WITH l AS MATERIALIZED ({left}), r AS MATERIALIZED ({right}), "
            f"hit AS MATERIALIZED (SELECT a.rid FROM l a CROSS JOIN r b "
            f"WHERE ({predicate}) IS TRUE GROUP BY a.rid) ")


def _existence(name, left, right, predicate, *, negate=False, subquery=False):
    if subquery:
        clause = (f"WHERE {'NOT ' if negate else ''}EXISTS "
                  f"(SELECT 1 FROM ({right}) b WHERE {predicate})")
    else:
        clause = f"{'ANTI' if negate else 'SEMI'} JOIN ({right}) b ON {predicate}"
    sql = f"SELECT a.rid, a.v, a.k FROM ({left}) a {clause} ORDER BY 1"
    reference = (_hits(left, right, predicate) +
                 "SELECT a.rid, a.v, a.k FROM l a LEFT JOIN hit t ON a.rid = t.rid "
                 f"WHERE t.rid IS {'NULL' if negate else 'NOT NULL'} ORDER BY 1")
    return Case(name, sql, reference=reference, ordered=True)


def _membership(name, left, right, keys, *, exclude=False):
    """DuckDB 1.3 ordinary uncorrelated row-IN uses a global build NULL flag."""
    lhs = ", ".join(f"a.{k}" for k in keys)
    rhs = ", ".join(f"b.{k}" for k in keys)
    test = f"({lhs}) IN (SELECT {rhs} FROM ({right}) b)"
    if exclude:
        sql = f"SELECT a.rid FROM ({left}) a WHERE NOT ({test}) ORDER BY 1"
    else:
        sql = f"SELECT a.rid, {test} FROM ({left}) a ORDER BY 1"
    equality = " AND ".join(f"a.{k} = b.{k}" for k in keys)
    probe_null = " OR ".join(f"a.{k} IS NULL" for k in keys)
    build_null = " OR ".join(f"b.{k} IS NULL" for k in keys)
    reference = (_hits(left, right, equality) +
                 f", flags AS (SELECT count(*) AS n, bool_or({build_null}) AS any_null FROM r b), "
                 "marks AS (SELECT a.rid, CASE WHEN t.rid IS NOT NULL THEN TRUE "
                 f"WHEN f.n = 0 THEN FALSE WHEN f.any_null OR {probe_null} THEN NULL "
                 "ELSE FALSE END AS seen FROM l a CROSS JOIN flags f "
                 "LEFT JOIN hit t ON a.rid = t.rid) ")
    reference += ("SELECT rid FROM marks WHERE seen IS FALSE ORDER BY 1" if exclude else
                  "SELECT rid, seen FROM marks ORDER BY 1")
    return Case(name, sql, reference=reference, ordered=True)


def _wide(name, left, right, width, null_safe, *, mark=False):
    """Only the last key distinguishes NULLs and values sharing 64 low bits."""
    def project(source):
        # The pair (i+1, 0) differs only in c_i. Above this prefix the last
        # key must disambiguate both the upper bits and NULLs.
        keys = [f"CASE WHEN rid = {i + 1} THEN 1 ELSE 0 END AS c{i}" for i in range(width - 1)]
        keys.append("CASE WHEN z % 5 = 4 THEN NULL ELSE "
                    f"(z % 3)::HUGEINT * 1208925819614629174706176 + z % 7 END AS c{width - 1}")
        return (f"SELECT rid, {', '.join(keys)} FROM (SELECT rid, CASE WHEN rid < {width} THEN 0 "
                f"ELSE rid END AS z FROM ({source}) q) indexed")

    keys = [f"c{i}" for i in range(width)]
    a, b = project(left), project(right)
    if mark:
        return _membership(name, a, b, keys)
    op = "IS NOT DISTINCT FROM" if null_safe else "="
    terms = [f"a.{k} = b.{k}" for k in keys[:-1]]
    terms.append(f"a.{keys[-1]} {op} b.{keys[-1]}")
    # Comparing modulo 21 checks both coprime residues without 128-bit arithmetic.
    def oracle(source):
        return (f"SELECT rid, CASE WHEN rid < {width} THEN rid ELSE 0 END AS prefix, "
                f"CASE WHEN rid < {width} THEN 0 WHEN rid % 5 <> 4 THEN rid % 21 END AS tail "
                f"FROM ({source}) q")

    reference = (f"SELECT a.rid, b.rid FROM ({oracle(left)}) a LEFT JOIN ({oracle(right)}) b "
                 f"ON a.prefix = b.prefix AND a.tail {op} b.tail "
                 "ORDER BY 1 NULLS LAST, 2 NULLS LAST")
    return _pairs(name, a, b, "LEFT", " AND ".join(terms), reference=reference)


def _chain(name, left, right, third, *, outer, grouped):
    # The final join uses a unique key. The middle join can have duplicates.
    kind = "LEFT" if outer else "INNER"
    source = (f"FROM ({left}) a JOIN ({right}) b ON a.k = b.k "
              f"{kind} JOIN ({third}) c ON b.rid % 23 = c.rid")
    if grouped:
        sql = (f"SELECT b.g, count(*), count(c.v), sum(a.v), sum(b.v), max(c.v) "
               f"{source} GROUP BY b.g ORDER BY 1 NULLS LAST")
    else:
        sql = f"SELECT a.rid, b.rid, c.rid, a.k, b.decv, c.s {source} ORDER BY 1, 2, 3"
    return Case(name, sql, ordered=True)


def fixed() -> list[Case]:
    a = _input("src", 257)
    b = _input("dim", 97)
    c = _input("aux", 23)
    small = _input("src", 17)
    residual = "a.g = b.g AND a.v < b.v"
    return [
        _pairs("one_key", a, b, "INNER", "a.k = b.k"),
        _pairs("wide_payload", a, b, "LEFT", "a.rid % 97 = b.rid", width=2),
        _pairs("mixed_cast", a, b, "FULL", "a.g = b.rid % 11 AND a.d::TIMESTAMP <= b.ts", width=1),
        _pairs("mixed_keys", a, c, "LEFT",
               "a.s = b.s AND a.decv IS NOT DISTINCT FROM b.decv AND a.d = b.d AND a.u = b.u"),
        _pairs("wide_integer", a, _input("src", 97), "LEFT", "a.h IS NOT DISTINCT FROM b.h AND a.u = b.u"),
        _pairs("distinct_tail", a, b, "RIGHT", "a.k = b.k AND a.g IS DISTINCT FROM b.g"),
        _pairs("range", small, c, "LEFT", "a.v < b.v AND a.g >= b.g", width=1),
        _pairs("inline_residual", a, b, "LEFT", "a.k = b.k AND (a.v < b.v OR a.g = b.g)"),
        _existence("semi_small_probe", c, b, residual),
        _existence("anti_small_probe", c, b, residual, negate=True),
        _existence("exists", a, c, "a.k = b.k AND a.g = b.g", subquery=True),
        _existence("not_exists", a, c, "a.g = b.g AND a.v > b.v", negate=True, subquery=True),
        _membership("mark", a, b, ("k",)),
        _membership("mark_tuple", a, b, ("g", "k")),
        _membership("mark_filtered", a, "SELECT * FROM dim WHERE k IS NOT NULL AND g IS NOT NULL", ("k", "g")),
        _membership("not_in", a, c, ("k", "g"), exclude=True),
        _membership("empty_build", a, _input("dim", 0), ("k", "g")),
        _wide("span_17", a, b, 17, False),
        _wide("span_33", a, b, 33, True),
        _wide("mark_65", a, b, 65, False, mark=True),
        _chain("chain_rows", a, b, c, outer=True, grouped=False),
        _chain("chain_reduce", a, b, c, outer=False, grouped=True),
        Case("group_then_join", "SELECT a.g, count(*), sum(a.v), min(b.lo), max(b.hi) "
             "FROM src a LEFT JOIN (SELECT g, min(v) AS lo, max(v) AS hi FROM dim GROUP BY g) b "
             "ON a.g IS NOT DISTINCT FROM b.g GROUP BY a.g ORDER BY 1 NULLS LAST", ordered=True),
        Case("blob_payload", "SELECT a.rid, a.b, b.b FROM src a LEFT JOIN dim b ON a.rid = b.rid "
             "WHERE a.rid < 23 ORDER BY 1", ordered=True, strict=False),
        Case(
            "m4_range_sort_merge_between",
            "SELECT a.rid, b.rid, a.v, b.v "
            "FROM (SELECT rid, g, v FROM src WHERE rid < 129) a "
            "INNER JOIN (SELECT rid, g, v FROM dim WHERE rid < 65) b "
            "ON a.g = b.g AND a.v::BIGINT >= b.v::BIGINT - 3 AND a.v::BIGINT <= b.v::BIGINT + 3 "
            "ORDER BY 1, 2",
            ordered=True,
        ),
        Case(
            "m4_asof_inner_partitioned",
            "SELECT a.rid, b.rid, a.g, a.k, b.k "
            "FROM (SELECT rid, g, k FROM src WHERE rid < 129 AND g IS NOT NULL AND k IS NOT NULL) a "
            "ASOF INNER JOIN (SELECT rid, g, k FROM dim WHERE rid < 65 AND g IS NOT NULL AND k IS NOT NULL) b "
            "ON a.g = b.g AND a.k >= b.k "
            "ORDER BY 1",
            ordered=True,
        ),
        Case(
            "m4_asof_left_unpartitioned",
            "SELECT a.rid, b.rid, a.ts, b.ts "
            "FROM (SELECT rid, ts FROM src WHERE rid < 129 AND ts IS NOT NULL) a "
            "ASOF LEFT JOIN (SELECT rid, ts FROM dim WHERE rid < 65 AND ts IS NOT NULL) b "
            "ON a.ts >= b.ts "
            "ORDER BY 1",
            ordered=True,
        ),
    ]


def generate(rng: random.Random, index: int) -> list[Case]:
    """Draw related cases with bounded fanout, including swapped and self inputs."""
    lhs, rhs = rng.choice((("src", "dim"), ("dim", "src"), ("aux", "dim"),
                           ("src", "aux"), ("src", "src"), ("dim", "aux")))
    left = _input(lhs, rng.choice((7, 23, 67, 129, 257)))
    right = _input(rhs, rng.choice((0, 1, 17, 65, 97)))
    columns = ("g", "k", "v", "x", "p", "s", "d", "ts", "decv", "h", "u")
    family = rng.randrange(8)
    if family == 0:
        keys = rng.sample(columns, rng.choice((1, 2, 3)))
        return [_membership("in", left, right, keys),
                _membership("except_in", left, right, keys, exclude=True)]
    if family == 1:
        mark = rng.randrange(4) == 0
        return [_wide("many_keys", left, right, rng.choice((16, 17, 31, 32, 33, 63, 64, 65)),
                      not mark and rng.choice((True, False)), mark=mark)]
    if family == 2:
        return [_chain("chain", left, right, _input("aux", rng.randrange(1, 24)),
                       outer=rng.choice((True, False)), grouped=rng.choice((True, False)))]
    keys = rng.sample(columns, rng.choice((1, 1, 2, 2, 3, 5)))
    terms = []
    for key in keys:
        op = rng.choice(("=", "IS NOT DISTINCT FROM"))
        terms.append(f"a.{key} {op} b.{key}")
    if family == 3:
        terms = [rng.choice(("a.v = b.v::BIGINT", "a.d::TIMESTAMP = b.ts", "a.h = b.u::HUGEINT",
                             "a.decv::DECIMAL(26,4) = b.decv::DECIMAL(26,4)"))]
    if family in (4, 5):
        terms.append(rng.choice(("a.v < b.v", "a.g IS DISTINCT FROM b.g", "a.h <> b.h",
                                 "a.ts >= b.ts", "a.u > b.u", "a.d <= b.d")))
    predicate = " AND ".join(terms)
    if family in (5, 6):
        return [_existence("semi", left, right, predicate),
                _existence("anti", left, right, predicate, negate=True)]
    kind = rng.choice(("INNER", "LEFT", "LEFT", "RIGHT", "FULL"))
    return [_pairs("pairs", left, right, kind, predicate, width=rng.randrange(3),
                   limit=rng.choice((None, None, 13, 127)))]
