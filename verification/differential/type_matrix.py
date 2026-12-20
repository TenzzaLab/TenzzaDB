# SPDX-License-Identifier: Apache-2.0
"""Cross-type operator matrix over a persistent, deterministic column fixture.

Call build_types once during database creation and checkpoint with the rest of
the fixture. Each test projects one stored type. The text-conversion probes are
named separately so a failed CAST can be isolated from string processing.
"""
from __future__ import annotations

import random
from typing import NamedTuple
from uuid import UUID

from .model import Case


class _Type(NamedTuple):
    key: str
    sql: str
    values: tuple[str, ...]
    expression: str


def _quoted(*values: object) -> tuple[str, ...]:
    return tuple("'" + str(x).replace("'", "''") + "'" for x in values)


def _types() -> list[_Type]:
    out = [_Type("bool", "BOOLEAN", ("FALSE", "TRUE"), "NOT v")]
    for bits, signed in ((8, "TINYINT"), (16, "SMALLINT"), (32, "INTEGER"),
                         (64, "BIGINT"), (128, "HUGEINT")):
        bound = 1 << (bits - 1)
        for unsigned in (False, True):
            dtype = "U" + signed if unsigned else signed
            key = ("u" if unsigned else "i") + str(bits)
            values = (_quoted(0, 1, 2, 5, 6, 7, 8, bound - 1, bound, 2 * bound - 1)
                      if unsigned else
                      _quoted(0, 1, -1, 2, -2, 7, 8, -bound, -(bound // 2), bound - 1))
            if bits == 128:
                # Include equal low words at very different full-width values.
                values = (_quoted(0, 1, 2, 5, 6, 7, 2**64+7, bound+7, bound, 2*bound-1)
                          if unsigned else
                          _quoted(0, 1, -1, 2, -2, 7, 2**64+7, -bound+7, -bound, bound-1))
            out.append(_Type(key, dtype, values, f"v * CAST(g % 2 AS {dtype})"))
    for width, scale in ((4, 1), (9, 2), (18, 4), (38, 8)):
        limit = "9" * (width-scale) + "." + "9" * scale
        unit = "0." + "0" * (scale-1) + "1"
        out.append(_Type(f"dec{width}", f"DECIMAL({width},{scale})",
                         _quoted(0, "0.1", "-0.1", "1.5", "-7.3", 8, unit, limit,
                                 "-" + limit, "1" + "0" * (width-scale-1) + ".5"),
                         "round(v, 1)"))
    for key, dtype in (("f32", "FLOAT"), ("f64", "DOUBLE")):
        out.append(_Type(key, dtype, _quoted(0, "-0", "1.25", "-3.5", 2, "0.5",
                                             "0.0625", "inf", "-inf", "nan"),
                         "v * 1.5::DOUBLE"))
    out.extend([
        _Type("date", "DATE", _quoted("1969-12-31", "1970-01-01", "2000-02-29",
            "2024-12-31", "1900-01-01", "2001-07-31", "1999-12-31", "1968-02-29"),
            "v + CAST(g AS INTEGER)"),
        _Type("time", "TIME", _quoted("00:00:00", "00:00:00.000001", "23:59:59.999999",
            "11:00:00", "11:00:01.100099", "09:48:27"), "extract(hour FROM v)"),
        _Type("timetz", "TIME WITH TIME ZONE", _quoted("00:00:00+00", "05:30:00+05:30",
            "23:59:59.999999-08", "10:01:02.000003+09", "09:00:00+00", "01:00:00-08"),
            "extract(hour FROM v)"),
    ])
    for key, dtype, precision in (("ts_s", "TIMESTAMP_S", 0), ("ts_ms", "TIMESTAMP_MS", 3),
                                  ("ts_us", "TIMESTAMP", 6), ("ts_ns", "TIMESTAMP_NS", 9)):
        tick = "." + "0" * (precision-1) + "1" if precision else ""
        before = "." + "9" * precision if precision else ""
        out.append(_Type(key, dtype, _quoted("1969-12-31 23:59:59" + before,
            "1970-01-01 00:00:00", "1970-01-01 00:00:00" + tick, "2000-02-29 23:59:59" + tick,
            "2011-04-11 14:15:01", "1999-12-31 23:59:59.123456789", "2000-02-29 23:59:59"),
            "extract(year FROM v)"))
    out.extend([
        _Type("tstz", "TIMESTAMP WITH TIME ZONE", _quoted("1970-01-01 00:00:00+00",
            "1970-01-01 08:00:00+08", "1969-12-31 23:59:59.999999+00",
            "2024-03-10 01:59:59-08", "2024-03-10 03:00:00-07", "2000-02-29 23:59:59.999999+12"),
            "extract(epoch FROM v)"),
        _Type("str", "VARCHAR", _quoted("", "A", "a", "ab", "ab  ", "Straße", "京", "é",
            "a_b%", "😀 /"), "length(v)"),
        _Type("blob", "BLOB", _quoted("", "A", "a", r"\x00", r"\x00\x00", r"\xff",
            r"\x80", r"A\x00B", r"\x01\x02"), "octet_length(v)"),
        _Type("uuid", "UUID", _quoted(*(UUID(int=x) for x in
            (0, 1, 3, 2**63, 2**64-1, 2**64, 2**100, 2**127-1, 2**127, 2**128-1))), "v::VARCHAR"),
        _Type("iv", "INTERVAL", _quoted("0 days", "1 day", "2 hours", "1 microsecond",
            "-1 microsecond", "-1 day", "1 day 2 hours", "32 days", "999 hours"),
            "extract(day FROM v)"),
        _Type("list", "INTEGER[]", ("[]", "[1]", "[1,NULL]", "[NULL]", "[0,-1]", "[1,0]"), "v[1]"),
        _Type(
            "list_f64",
            "DOUBLE[]",
            (
                "[]",
                "[0.0::DOUBLE,-1.5::DOUBLE]",
                "['-0.0'::DOUBLE,0.0::DOUBLE]",
                "[1.25::DOUBLE,NULL]",
                "[NULL::DOUBLE]",
                "['-inf'::DOUBLE,'inf'::DOUBLE,'nan'::DOUBLE]",
            ),
            "v[1]",
        ),
        _Type("array", "INTEGER[2]", ("[1,0]", "[1,1]", "[1,NULL]", "[NULL,NULL]", "[0,-1]"), "v[2]"),
        _Type(
            "array_f32",
            "FLOAT[4]",
            (
                "[0.0::FLOAT,1.25::FLOAT,-2.5::FLOAT,3.0::FLOAT]",
                "['-0.0'::FLOAT,0.0::FLOAT,'nan'::FLOAT,1.5::FLOAT]",
                "['-inf'::FLOAT,-1.0::FLOAT,1.0::FLOAT,'inf'::FLOAT]",
                "[0.5::FLOAT,NULL,-1.0::FLOAT,2.0::FLOAT]",
                "[NULL,NULL,NULL,NULL]",
            ),
            "v[2]",
        ),
        _Type("struct", "STRUCT(a INTEGER,b VARCHAR)",
            ("{'a':1,'b':''}", "{'a':1,'b':NULL}", "{'a':NULL,'b':'é'}", "{'a':0,'b':'x'}"), "v.a"),
        _Type(
            "struct_f",
            "STRUCT(f FLOAT,d DOUBLE)",
            (
                "{'f':0.0::FLOAT,'d':0.0::DOUBLE}",
                "{'f':'-0.0'::FLOAT,'d':'-0.0'::DOUBLE}",
                "{'f':'nan'::FLOAT,'d':'inf'::DOUBLE}",
                "{'f':NULL::FLOAT,'d':'-inf'::DOUBLE}",
                "{'f':1.5::FLOAT,'d':-2.25::DOUBLE}",
            ),
            "v.d",
        ),
        _Type("map", "MAP(VARCHAR,INTEGER)", ("map()", "map(['key'],[1])", "map(['key'],[NULL])",
            "map(['a','b'],[-1,0])"), "map_extract_value(v,'key')"),
        _Type(
            "map_f64",
            "MAP(VARCHAR,DOUBLE)",
            (
                "map()",
                "map(['key'],['-0.0'::DOUBLE])",
                "map(['key'],[0.0::DOUBLE])",
                "map(['key'],[NULL::DOUBLE])",
                "map(['a','b'],['nan'::DOUBLE,'inf'::DOUBLE])",
                "map(['a','b'],['-inf'::DOUBLE,-1.25::DOUBLE])",
            ),
            "map_extract_value(v,'key')",
        ),
    ])
    return out


def build_types(con, seed: int, rows: int) -> None:
    """Create op_types with exactly rows rows. The caller controls the checkpoint."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError("rows must be a non-negative integer")
    fields = []
    for t in _types():
        # DuckDB 1.3 cannot execute CASE with a fixed-size ARRAY result.
        wire = (
            "INTEGER[]"
            if t.key == "array"
            else ("FLOAT[]" if t.key == "array_f32" else t.sql)
        )
        arms = " ".join(f"WHEN {i} THEN CAST({t.values[(i-1) % len(t.values)]} AS {wire})"
                        for i in range(1, 11))
        fields.append(f"CAST(CASE slot {arms} ELSE CAST(NULL AS {wire}) END AS {t.sql}) AS v_{t.key}")
    con.execute(f"""
        CREATE TABLE op_types AS
        SELECT rid,slot,((rid % 7 * 5 + 3) % 7)::SMALLINT AS grp,{", ".join(fields)}
        FROM (SELECT i::BIGINT AS rid,((i % 11 * 7 + {int(seed) % 11}) % 11)::INTEGER AS slot
              FROM range({rows}) t(i)) numbered
    """)


def _source(t: _Type, rename: bool = False) -> str:
    if rename:
        return (f"(SELECT payload AS v, pos AS rid, bucket AS g, x AS slot FROM "
                f"(SELECT v_{t.key} AS payload, rid AS pos, grp AS bucket, slot AS x "
                f"FROM op_types) renamed)")
    return f"(SELECT rid, slot, grp AS g, v_{t.key} AS v FROM op_types)"


def _comparison(t: _Type, col: str) -> str:
    # BLOB sorting/window grouping can conflate binary prefixes ending in
    # zero in DuckDB 1.3.0. HEX preserves byte order, length and SQL NULL.
    if t.key == "blob":
        return f"hex({col})"
    # Canonical UUID text preserves 128-bit equality and bypasses the
    # multi-column UUID hash join on the reference side.
    if t.key == "uuid":
        return f"CAST({col} AS VARCHAR)"
    return col


def _pair(t: _Type, name: str, source: str, bound: int, *, left: bool = False,
          null_equal: bool = False, composite: bool = False, reverse: bool = False) -> Case:
    cmp = "IS NOT DISTINCT FROM" if null_equal else "="
    rhs = f"(SELECT rid,v,g FROM {source} WHERE rid < {bound})"
    relation = "LEFT JOIN" if left else "JOIN"
    sources = (f"{rhs} b JOIN {source} a" if reverse and not left
               else f"{source} a {relation} {rhs} b")
    prefix = f"SELECT a.rid AS lhs_id,b.rid AS rhs_id FROM {sources} ON "
    suffix = f" AND a.g {cmp} b.g" if composite else ""
    sql = f"{prefix}a.v {cmp} b.v{suffix}"
    if t.key == "list" and composite and null_equal:
        # DuckDB 1.3.0 multi-column IS NOT DISTINCT FROM hash-join drops [NULL]
        # rows on INTEGER[]; CAST(... AS VARCHAR) is injective for INTEGER[] equality.
        ref = f"{prefix}CAST(a.v AS VARCHAR) {cmp} CAST(b.v AS VARCHAR){suffix}"
    elif t.key == "list_f64" and composite and null_equal:
        # DuckDB 1.3.0 multi-column IS NOT DISTINCT FROM hash-join drops [NULL::DOUBLE]
        # rows; disabling hash-join via an always-false disjunct (rid >= 0) preserves
        # exact IEEE-754 (-0.0 == +0.0, NaN == NaN) and [NULL] SQL equality.
        ref = f"{prefix}(a.v {cmp} b.v{suffix}) OR a.rid < 0"
    else:
        ref = f"{prefix}{_comparison(t,'a.v')} {cmp} {_comparison(t,'b.v')}{suffix}"
    return Case(name, sql, reference=ref if ref != sql else None)


def _set(t: _Type, name: str, source: str, kind: str, cut: int) -> Case:
    def combine(value: str) -> str:
        return (f"SELECT {value} AS item FROM {source} WHERE g<={cut} {kind} "
                f"SELECT {value} AS item FROM {source} WHERE g>={cut-1}")
    reference = None
    if t.key == "blob":
        reference = f"SELECT unhex(item) FROM ({combine('hex(v)')}) coded"
    return Case(name, combine("v"), reference=reference)


def _primary(t: _Type, *, rename: bool = False, cut: int = 3, bound: int = 19,
             count: int = 23, offset: int = 3, descending: bool = True) -> list[Case]:
    """One query per logical operator class, in registry order."""
    src = _source(t, rename)
    prefix = f"{t.key}_"
    suffix = "_renamed" if rename else ""
    def label(operation: str) -> str:
        return prefix + operation + suffix

    # SQL ARRAY values cannot be CASE results in DuckDB 1.3.0. Exercise its
    # indexed projection with the same predicate instead of generating errors.
    payload = "v[2]" if t.key in ("array", "array_f32") else "v"
    text = "v" if t.key == "str" else "CAST(v AS VARCHAR)"
    direction = "DESC NULLS LAST" if descending else "ASC NULLS FIRST"
    order_key = _comparison(t, "v")
    sort_sql = f"SELECT rid,v FROM {src} ORDER BY v {direction},rid LIMIT {count}"
    rank_sql = f"SELECT rid,dense_rank() OVER (ORDER BY v {direction}) AS pos FROM {src}"
    sort_ref = (f"SELECT rid,v FROM {src} ORDER BY {order_key} {direction},rid LIMIT {count}"
                if order_key != "v" else None)
    rank_ref = (f"SELECT rid,dense_rank() OVER (ORDER BY {order_key} {direction}) AS pos FROM {src}"
                if order_key != "v" else None)
    return [
        Case(label("scan_filter"), f"SELECT rid,v FROM {src} WHERE v IS NULL OR g<{cut}"),
        Case(label("expr_eval"), f"SELECT rid,CASE WHEN g>={cut} THEN {payload} ELSE NULL END AS val FROM {src}"),
        Case(label("string_op"), f"SELECT rid,lower({text}) AS val FROM {src}"),
        Case(label("grouped_agg"), f"SELECT v,count(*),min(rid),max(rid) FROM {src} GROUP BY v"),
        Case(label("ungrouped_agg"), f"SELECT count(*),count(v),min(v),max(v) FROM {src}"),
        _pair(t, label("hash_join"), src, bound, reverse=rename),
        Case(label("sort_topn"), sort_sql, reference=sort_ref, ordered=True),
        Case(label("window"), rank_sql, reference=rank_ref),
        _set(t, label("set_op"), src, "UNION", cut),
        Case(label("limit_offset"), f"SELECT rid,v FROM {src} ORDER BY rid LIMIT {count} OFFSET {offset}",
             ordered=True),
    ]


def _extra(t: _Type) -> list[Case]:
    src = _source(t)
    k = t.key
    cmp = _comparison(t, "v")
    first = f"CAST({t.values[0]} AS {t.sql})"
    coalesce = "coalesce(v[1],-1)" if k in ("array", "array_f32") else f"coalesce(v,{first})"
    cases = [
        Case(f"{k}_project", f"SELECT rid,v FROM {src}"),
        Case(f"{k}_equal", f"SELECT rid FROM {src} WHERE v={first}"),
        Case(f"{k}_domain", f"SELECT rid,{t.expression} AS val FROM {src} WHERE slot<=6"),
        Case(f"{k}_cast_text", f"SELECT rid,CAST(v AS VARCHAR) AS val FROM {src}"),
        Case(f"{k}_coalesce", f"SELECT rid,{coalesce} AS val FROM {src}"),
        Case(f"{k}_cardinality", f"SELECT g,count(DISTINCT v) FROM {src} GROUP BY g"),
        Case(f"{k}_count", f"SELECT count(v),count(*) FROM {src}"),
        _pair(t, f"{k}_null_safe", src, 19, null_equal=True),
        _pair(t, f"{k}_outer", src, 19, left=True),
        _pair(t, f"{k}_composite", src, 29, composite=True, null_equal=True),
        Case(f"{k}_sort", f"SELECT rid,v FROM {src} ORDER BY v ASC NULLS FIRST,rid DESC",
             reference=(f"SELECT rid,v FROM {src} ORDER BY {cmp} ASC NULLS FIRST,rid DESC"
                        if cmp != "v" else None), ordered=True),
        Case(f"{k}_partition", f"SELECT rid,row_number() OVER (PARTITION BY v ORDER BY rid) FROM {src}",
             reference=(f"SELECT rid,row_number() OVER (PARTITION BY {cmp} ORDER BY rid) FROM {src}"
                        if cmp != "v" else None)),
        Case(f"{k}_lag", f"SELECT rid,lag(v) OVER (ORDER BY rid) FROM {src}"),
        _set(t, f"{k}_intersect_all", src, "INTERSECT ALL", 4),
        _set(t, f"{k}_except", src, "EXCEPT", 4),
        Case(f"{k}_offset", f"SELECT rid,v FROM {src} ORDER BY rid OFFSET 9", ordered=True),
    ]
    numeric = k.startswith(("i", "u")) and k[1:].isdigit()
    numeric = numeric or k.startswith("dec") or k in ("bool", "f32", "f64")
    if numeric:
        # Slots 1..6 contain bounded finite values for every numeric type.
        # Even a full fixture of these values fits the aggregate result type.
        avg = "v::INTEGER" if k == "bool" else "v"
        cases += [
            Case(f"{k}_sum", f"SELECT sum(v) FROM {src} WHERE slot<=6"),
            Case(f"{k}_avg", f"SELECT avg({avg}) FROM {src} WHERE slot<=6"),
        ]
    if k == "str":
        for label, expression in (
            ("trim", "trim(v)"), ("upper", "upper(v)"), ("substr", "substr(v,1,2)"),
            ("concat", "v||'Ω'"), ("replace", "replace(v,'a','é')"), ("like", "v LIKE '%a%'"),
            ("split", "split_part(v,'_',1)"),
        ):
            cases.append(Case(f"str_{label}", f"SELECT rid,{expression} FROM {src}"))
        cases.append(Case("str_regex_boundary", f"SELECT rid,regexp_replace(v,'^a','Z') FROM {src}",
                          strict=False))
    if k == "blob":
        cases.append(Case("blob_octets", f"SELECT rid,octet_length(v) FROM {src}"))
    if k in ("list", "list_f64", "map", "map_f64", "struct", "struct_f", "array", "array_f32"):
        cases.append(Case(f"{k}_is_null", f"SELECT rid,v IS NULL AS missing FROM {src}"))
    if k == "ts_ns":
        # fetchall() converts timestamps to microsecond datetime objects.
        cases.append(Case("ts_ns_tick", f"SELECT rid,epoch_ns(v),epoch_ns(lag(v) OVER (ORDER BY rid)) FROM {src}"))
    return cases


def fixed() -> list[Case]:
    """Compact deterministic panel touching all 37 type variants and 10 classes."""
    focus = {"blob": 7, "uuid": 5, "timetz": 6, "u128": 3, "dec38": 4, "array": 1, "str": 2}
    cases = []
    for index, t in enumerate(_types()):
        cases.append(_primary(t)[focus.get(t.key, index % 10)])
        if t.key in ("ts_s", "ts_ms", "ts_ns"):
            cases.append(next(c for c in _extra(t) if c.name.endswith("_domain")))
        if t.key in ("blob", "uuid", "ts_ns"):
            special = {"blob": "blob_intersect_all", "uuid": "uuid_composite", "ts_ns": "ts_ns_tick"}
            cases.append(next(c for c in _extra(t) if c.name == special[t.key]))
    return cases


def exhaustive() -> list[Case]:
    """Full matrix including fixed(), value-domain probes, and paired rewrites."""
    return [case for t in _types() for case in (*_primary(t), *_primary(t, rename=True), *_extra(t))]


def generate(rng: random.Random, index: int) -> list[Case]:
    """Reproducible alias-equivalent pair or type-specific value-domain probe."""
    t = rng.choice(_types())
    if index % 4 == 3:
        return [rng.choice(_extra(t))]
    options = dict(cut=rng.randrange(1, 7), bound=rng.randrange(2, 24),
                   count=rng.randrange(1, 34), offset=rng.randrange(0, 15),
                   descending=bool(rng.getrandbits(1)))
    i = rng.randrange(10)
    return [_primary(t, **options)[i], _primary(t, rename=True, **options)[i]]
