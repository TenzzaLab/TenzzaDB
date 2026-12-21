# SPDX-License-Identifier: Apache-2.0
"""Group-key identity, aggregate state sharing, and ordered payload selection."""
from __future__ import annotations

import random

from .model import Case


def _masked(source: str, a: str, b: str, value: str, predicate: str) -> Case:
    # COUNT(*) sees every qualifying row. The other states skip a NULL input.
    base = f"""WITH inputs AS (
        SELECT {a} AS ka, {b} AS kb, {value} AS m, v AS other, {predicate} AS keep_row
        FROM {source})"""
    tail = "FROM inputs GROUP BY ka,kb ORDER BY ka NULLS FIRST,kb NULLS LAST"
    return Case(
        "masked",
        f"""{base} SELECT ka,kb,count(*) FILTER (WHERE keep_row),
            count(m) FILTER (WHERE keep_row),sum(m) FILTER (WHERE keep_row),
            avg(m) FILTER (WHERE keep_row),bit_xor(m) FILTER (WHERE keep_row),
            sum(other) FILTER (WHERE NOT keep_row),count(*) FILTER (WHERE keep_row IS NULL),
            count(DISTINCT m) FILTER (WHERE other < 0) {tail}""",
        reference=f"""{base} SELECT ka,kb,count(CASE WHEN keep_row THEN 1 END),
            count(CASE WHEN keep_row THEN m END),sum(CASE WHEN keep_row THEN m END),
            avg(CASE WHEN keep_row THEN m END),bit_xor(CASE WHEN keep_row THEN m END),
            sum(CASE WHEN NOT keep_row THEN other END),count(*)-count(keep_row),
            count(DISTINCT CASE WHEN other < 0 THEN m END) {tail}""",
        ordered=True,
    )


def _sets(source: str, a: str, b: str, value: str, kind: str) -> Case:
    # The grouping mask separates a real NULL key from an omitted key.
    base = f"WITH inputs AS (SELECT {a} AS ka,{b} AS kb,{value} AS m,p FROM {source})"
    aggregates = "count(*),count(m),sum(m),bit_or(m) FILTER (WHERE p),count(DISTINCT m)"
    forms = {
        "rollup": ("ROLLUP(ka,kb)", (0, 1, 3)),
        "cube": ("CUBE(ka,kb)", (0, 1, 2, 3)),
        "sets": ("GROUPING SETS ((kb),(ka),())", (2, 1, 3)),
    }
    grouping, masks = forms[kind]
    branches = []
    for mask in masks:
        left, right = ("NULL" if mask & 2 else "ka"), ("NULL" if mask & 1 else "kb")
        keys = ",".join(key for key in (left, right) if key != "NULL")
        by = f" GROUP BY {keys}" if keys else ""
        branches.append(f"SELECT {left},{right},{mask}::BIGINT,{aggregates} FROM inputs{by}")
    order = "ORDER BY 3,1 NULLS FIRST,2 NULLS LAST"
    return Case(
        kind,
        f"{base} SELECT ka,kb,grouping(ka,kb),{aggregates} FROM inputs GROUP BY {grouping} {order}",
        reference=f"{base} {' UNION ALL '.join(branches)} {order}",
        ordered=True,
    )


def _ordered(source: str, key: str, payload: str, reverse: bool) -> Case:
    # rid is unique and non-null. A NULL at the head is a FIRST result, but
    # ANY_VALUE searches further. The oracle looks up independently chosen ids.
    direction = "DESC" if reverse else "ASC"
    first, last = ("max", "min") if reverse else ("min", "max")
    base = f"WITH inputs AS (SELECT rid,{key} AS bucket,{payload} AS val FROM {source})"
    return Case(
        "ordered_payload",
        f"""{base} SELECT bucket,first(val ORDER BY rid {direction}),
            any_value(val ORDER BY rid {direction}),last(val ORDER BY rid {direction})
            FROM inputs GROUP BY bucket ORDER BY bucket NULLS FIRST""",
        reference=f"""{base}, chosen AS (
            SELECT bucket,{first}(rid) AS head,
                {first}(rid) FILTER (WHERE val IS NOT NULL) AS present,{last}(rid) AS tail
            FROM inputs GROUP BY bucket)
            SELECT c.bucket,f.val,a.val,l.val FROM chosen c
            LEFT JOIN inputs f ON f.rid=c.head LEFT JOIN inputs a ON a.rid=c.present
            LEFT JOIN inputs l ON l.rid=c.tail ORDER BY c.bucket NULLS FIRST""",
        ordered=True,
    )


def _wide(width: int, cut: int) -> Case:
    # Keep most rows tied across the first blocks. Later keys decide whether
    # tuples collide, and the output crosses a separate aggregate batch boundary.
    names = [f"part{i}" for i in range(width)]
    projections = [f"CASE WHEN rid={i+cut} THEN 1 ELSE 0 END AS {names[i]}"
                   for i in range(width - 1)]
    projections.append(f"CASE WHEN rid%5=0 THEN NULL ELSE rid%3 END AS {names[-1]}")
    totals = [f"sum(v) FILTER (WHERE rid%{j}=0)" for j in range(2, 16)]
    outputs = totals + ["avg(v)", "bit_xor(v)", "count(DISTINCT h)", "sum(decv)", "count(*)"]
    # A single tag fully encodes the mutually exclusive indicator columns.
    last = cut + width - 2
    return Case(
        "wide_group",
        f"""WITH prepared AS (
            SELECT rid,v,h,decv,{','.join(projections)} FROM src WHERE rid<8192)
            SELECT {names[0]},{names[-2]},{names[-1]},min(rid) AS witness,{','.join(outputs)}
            FROM prepared GROUP BY {','.join(names)} ORDER BY witness""",
        reference=f"""WITH compact AS (
            SELECT rid,v,h,decv,CASE WHEN rid BETWEEN {cut} AND {last} THEN rid ELSE -1 END AS tag,
                   CASE WHEN rid%5=0 THEN NULL ELSE rid%3 END AS remainder
            FROM src WHERE rid<8192)
            SELECT (tag={cut})::INTEGER,(tag={last})::INTEGER,remainder,
                   min(rid) AS witness,{','.join(outputs)}
            FROM compact GROUP BY tag,remainder ORDER BY witness""",
        ordered=True,
    )


def _sources(second: str, third: str, modulus: int) -> Case:
    # Same input ordinal from three different relations. Only rid is used
    # for matching, so the two LEFT joins preserve the source cardinality.
    return Case(
        "shared_ordinals",
        f"""SELECT a.g,b.g,c.g,count(*),sum(a.v),sum(b.v),sum(c.v),
            count(a.v) FILTER (WHERE b.p),count(b.v) FILTER (WHERE a.p),
            avg(c.v) FILTER (WHERE b.p IS NULL),bit_xor(a.v),bit_xor(b.v),
            covar_pop(a.v%37,b.v%41),covar_samp(a.v%37,b.v%41),
            covar_pop(c.v%37,b.v%41),count(DISTINCT c.h)
            FROM src a LEFT JOIN {second} b ON b.rid=a.rid%{modulus}
            LEFT JOIN {third} c ON c.rid=a.rid%19
            GROUP BY a.g,b.g,c.g ORDER BY 1 NULLS FIRST,2 NULLS LAST,3 NULLS FIRST""",
        ordered=True,
    )


def _moments(source: str, a: str, b: str, mask: str) -> Case:
    # Bounded integral samples keep the pairwise-null and denominator cases
    # independent of overflow or nonfinite values in the profile's x column.
    return Case(
        "moments",
        f"""WITH pairs AS (
            SELECT {a} ka,{b} kb,v%43 y,CASE WHEN p THEN rid%17 ELSE k%29 END z,
                   {mask} keep_row FROM {source})
            SELECT ka,kb,corr(y,z),covar_pop(y,z),count(y),covar_samp(y,z),
                   covar_pop(z,y) FILTER (WHERE keep_row),corr(y,z) FILTER (WHERE NOT keep_row),
                   var_pop(y),stddev_samp(z),bool_and(keep_row),bool_or(keep_row)
            FROM pairs GROUP BY ka,kb ORDER BY 1,2""",
        ordered=True,
    )


def _having(source: str, a: str, b: str, value: str, threshold: int, limit: int) -> Case:
    base = f"WITH inputs AS (SELECT {a} AS ka,{b} AS kb,{value} AS m FROM {source})"
    summary = "SELECT ka,kb,count(*) AS n,sum(m) AS total,avg(m) AS mean FROM inputs GROUP BY ka,kb"
    out = "SELECT ka,kb,n,coalesce(total,0)-n AS balance,mean FROM"
    order = f"ORDER BY balance DESC,ka NULLS FIRST,kb NULLS LAST LIMIT {limit}"
    return Case(
        "having",
        f"{base} {out} ({summary} HAVING count(*)>={threshold}) t {order}",
        reference=f"{base} {out} ({summary}) t WHERE n>={threshold} {order}",
        ordered=True,
    )


def _signed_extrema() -> list[Case]:
    """Compare extrema of signed expressions with casting after reduction."""
    cases = []
    for width, target in ((8, "TINYINT"), (16, "SMALLINT"), (32, "INTEGER"), (64, "BIGINT")):
        # Keep every cast non-identity and column-dependent. The DOUBLE inputs
        # for BIGINT are exactly representable on both sides of its boundary.
        source = "DOUBLE" if width == 64 else "BIGINT"
        key_type = "INTEGER" if width == 64 else "BIGINT"
        limit = 1 << (width - 1)
        high = limit - (1024 if width == 64 else 1)
        low_out = -limit - (2048 if width == 64 else 1)
        data = [
            (-2, -limit, low_out, True), (-2, -1, -limit, True), (-2, -4, -1, False),
            (0, 0, None, True), (0, None, -2, True), (0, 5, 5, None),
            (3, high, limit, True), (3, 7, high, True), (3, 4, 1, False),
            (None, None, None, True),
        ]
        rows = ",".join(
            f"({g if g is not None else 'NULL'}::{key_type},"
            f"{x if x is not None else 'NULL'}::{source},"
            f"{y if y is not None else 'NULL'}::{source},{keep if keep is not None else 'NULL'})"
            for g, x, y, keep in data
        )
        table = f" FROM (VALUES {rows}) AS t(g,x,y,keep_row)"
        checked = f"CASE WHEN y>=-{limit}::{source} AND y<{limit}::{source} THEN y END"
        prefix = f"signed_i{width}"
        key = f"CAST(g AS {target})"
        for shape in ("scalar", "grouped", "filtered"):
            grouped = shape != "scalar"
            # WHERE can fuse into the grouped reduction. Per-aggregate FILTER
            # supplies the same expression through a separately packed mask.
            mask = " FILTER (WHERE keep_row)" if shape == "filtered" else ""
            where = " WHERE keep_row" if shape == "grouped" else ""
            actual, reference = ([key], [key]) if grouped else ([], [])
            for fn, column, value in (("CAST", "x", "x"), ("TRY_CAST", "y", checked)):
                for op in ("min", "max"):
                    actual.append(f"{op}({fn}({column} AS {target})){mask}")
                    arg = f"CASE WHEN keep_row THEN {value} END" if mask else value
                    reference.append(f"CAST({op}({arg}) AS {target})")
            by = " GROUP BY 1 ORDER BY 1 NULLS FIRST" if grouped else ""
            cases.append(Case(
                f"{prefix}_{shape}",
                "SELECT " + ",".join(actual) + table + where + by,
                reference="SELECT " + ",".join(reference) + table + where + by,
                ordered=grouped,
            ))
    # One order-preserving child and one grouped child, both producing BIGINT
    # columns. The row cap ensures that moving the cast outside is exact.
    cases.extend([
        Case("signed_ordered_input",
             """SELECT count(*),max(try_cast(id AS INTEGER))
                FROM (SELECT rid AS id FROM src WHERE rid<65536 ORDER BY g,rid) q""",
             reference="SELECT count(*),cast(max(rid) AS INTEGER) FROM src WHERE rid<65536"),
        Case("signed_grouped_input",
             """SELECT count(*),min(try_cast(n AS INTEGER)) FROM
                (SELECT count(*) n FROM src WHERE rid<65536 GROUP BY rid%7 ORDER BY min(rid)) q""",
             reference="""SELECT count(*),cast(min(n) AS INTEGER) FROM
                          (SELECT count(*) n FROM src WHERE rid<65536 GROUP BY rid%7) q"""),
    ])
    return cases


def fixed() -> list[Case]:
    """Permanent controls for sharing, distinct counting, and accumulator bounds."""
    return [
        Case(
            "integer_states",
            """SELECT count(*),count(v),sum(v),avg(v),bit_and(v),bit_or(v),bit_xor(v),
                      sum(v) FILTER (WHERE p),avg(v) FILTER (WHERE p),count(v) FILTER (WHERE p)
               FROM src""",
            require_device=True,
        ),
        _masked("src", "g", "k%17", "v", "p"),
        _sets("src", "g", "k%7", "v", "cube"),
        _ordered("src", "g", "v", False),
        _wide(17, 4),
        _sources("dim", "aux", 97),
        _moments("src", "g", "k%5", "p"),
        _having("src", "g", "k%13", "v", 2, 7),
        Case(
            "typed_distinct",
            """SELECT g,p,count(DISTINCT h),count(DISTINCT u),count(DISTINCT s),
                      min(h),max(h),sum(decv),avg(decv),sum(DISTINCT v),avg(DISTINCT v)
               FROM src GROUP BY g,p ORDER BY 1,2""",
            ordered=True,
        ),
        Case(
            "quantiles",
            """SELECT g,count(v),median(v),quantile_disc(v,0.25),quantile_cont(v,0.75),
                      quantile_disc(v,0.5) FILTER (WHERE p),arg_min(v,rid),arg_max(s,rid)
               FROM src GROUP BY g ORDER BY g""",
            ordered=True,
        ),
        Case(
            "dyadic_compensation",
            """SELECT g,fsum(v::DOUBLE*0.125),favg(v::DOUBLE*0.125),
                      fsum(v::DOUBLE*0.125) FILTER (WHERE p)
               FROM src WHERE rid<1048576 GROUP BY g ORDER BY g""",
            reference="""SELECT g,sum(v)/8.0,avg(v)/8.0,sum(CASE WHEN p THEN v END)/8.0
                         FROM src WHERE rid<1048576 GROUP BY g ORDER BY g""",
            ordered=True,
        ),
        Case(
            "wide_cancellation",
            """WITH vals AS (SELECT * FROM (VALUES
                    ('170141183460469231731687303715884105727'::HUGEINT),
                    ('-170141183460469231731687303715884105728'::HUGEINT),
                    (NULL::HUGEINT)) t(val))
               SELECT sum(val),avg(val),count(val),count(DISTINCT val),bit_xor(val) FROM vals""",
            reference="SELECT -1::HUGEINT,-0.5::DOUBLE,2::BIGINT,2::BIGINT,-1::HUGEINT",
        ),
        Case(
            "wide_overflow",
            """SELECT avg(val) FROM (VALUES
               ('170141183460469231731687303715884105727'::HUGEINT),(1::HUGEINT)) t(val)""",
            error="OutOfRangeException",
        ),
        Case(
            "m4_string_list_agg",
            """SELECT g,
                      string_agg(s, '|' ORDER BY rid ASC),
                      string_agg(DISTINCT s, ',' ORDER BY s ASC),
                      array_agg(v ORDER BY rid DESC),
                      array_agg(DISTINCT g ORDER BY g ASC),
                      list(v ORDER BY rid ASC) FILTER (WHERE p)
               FROM src WHERE rid < 257 GROUP BY g ORDER BY g NULLS FIRST""",
            ordered=True,
        ),
        Case(
            "m4_multi_quantile_mode",
            """SELECT g,
                      quantile_cont(v, [0.1, 0.5, 0.9]),
                      quantile_disc(v, [0.25, 0.5, 0.75]),
                      mode(k % 7),
                      mode(left(s, 3))
               FROM src WHERE rid < 513 GROUP BY g ORDER BY g NULLS FIRST""",
            ordered=True,
        ),
        *_signed_extrema(),
    ]


def generate(rng: random.Random, index: int) -> list[Case]:
    """Vary key, value and predicate independently of the aggregate family."""
    source = rng.choice(("src", "src", "dim", "aux"))
    a, b = rng.sample(("g", "k%13", "v%7", "p", "rid%23", "year(d)", "v IS NULL"), 2)
    value = rng.choice(("v", "v::BIGINT*7-3", "coalesce(v,0)+rid%11",
                        "CASE WHEN p THEN v ELSE -v END", "k%101"))
    mask = rng.choice(("p", "NOT p", "v<0", "k%3=0", "p OR v IS NULL", "p AND rid%5<>0"))
    family = index % 9
    if family == 0:
        return [_masked(source, a, b, value, mask)]
    if family == 1:
        return [_sets(source, a, b, value, rng.choice(("sets", "rollup", "cube")))]
    if family == 2:
        return [_ordered(source, a, rng.choice(("s", "h", "v", "decv", "ts")), rng.choice((False, True)))]
    if family == 3:
        return [_moments(source, a, b, mask)]
    if family == 4:
        second, third = rng.sample(("dim", "aux"), 2)
        return [_sources(second, third, rng.choice((13, 23, 83, 97)))]
    if family == 5:
        return [_wide(rng.choice((15, 16, 17, 31, 32, 33)), rng.randint(2, 19))]
    if family == 6:
        return [_having(source, a, b, value, rng.randint(1, 5), rng.choice((1, 7, 29)))]
    base = f"""WITH inputs AS (SELECT {a} AS ka,{b} AS kb,{value} AS m,
                {mask} AS keep_row,v,rid FROM {source})"""
    if family == 7:
        # Both answers share a prefix. The second adds two bit states.
        common = "SELECT ka,kb,sum(m),avg(m),count(m),sum(v),avg(v),count(v),count(*)"
        tail = "FROM inputs WHERE keep_row GROUP BY ka,kb ORDER BY 1,2"
        return [Case("ordinary", f"{base} {common} {tail}", ordered=True),
                Case("mixed", f"{base} {common},bit_xor(m),bit_or(v) {tail}", ordered=True)]
    # v has magnitude below 10^4. The bounded row count leaves headroom in
    # signed 128-bit sums while exercising carries across the low limb.
    factor = 1 << rng.randint(64, 85)
    return [Case(
        "wide_inputs",
        f"""{base} SELECT ka,kb,sum(v::HUGEINT*{factor}::HUGEINT),
            avg(v::HUGEINT*{factor}::HUGEINT),sum(m::DECIMAL(38,3)) FILTER (WHERE keep_row),
            avg(m::DECIMAL(38,3)),count(*)
            FROM inputs WHERE rid<65536 GROUP BY ka,kb ORDER BY 1,2""",
        ordered=True,
    )]
