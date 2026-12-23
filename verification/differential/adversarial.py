"""Bounded adversarial SELECTs over the differential runner's persistent source."""
from dataclasses import replace
from random import Random

from .model import Case


_OPS = (("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">="), ("ne", "<>"))


def _zipf(size: int, ranks: int) -> str:
    """Invert the discrete harmonic CDF on a permuted power-of-two prefix."""
    total = sum(1 / rank for rank in range(1, ranks + 1))
    cumulative = 0.0
    branches = []
    for rank in range(1, ranks):
        cumulative += 1 / rank
        branches.append(f"WHEN (rid * 73) % {size} < {round(size * cumulative / total)} THEN {rank}")
    return f"CASE {' '.join(branches)} ELSE {ranks} END"


def _joins(ranks, ops):
    probe = f"SELECT rid, {_zipf(512, ranks)} AS key_id, rid%11 AS val FROM src WHERE rid<512"
    build = f"SELECT rid, {_zipf(128, ranks)} AS key_id, rid%7 AS val FROM src WHERE rid<128"
    inputs = f"WITH probes AS ({probe}), builds AS ({build}) "
    for label, op in ops:
        for kind in ("SEMI", "ANTI"):
            condition = f"p.key_id=b.key_id AND p.val {op} b.val"
            yield Case(f"zipf_{kind.lower()}_{label}", inputs +
                       f"SELECT p.rid FROM probes p {kind} JOIN builds b ON {condition}",
                       inputs + "SELECT p.rid FROM probes p LEFT JOIN builds b ON " + condition +
                       f" GROUP BY p.rid HAVING count(b.rid) {'>' if kind == 'SEMI' else '='} 0")
        yield _mark(label, op, ranks)
    chain = " JOIN src tail ON tail.rid=b.rid AND tail.rid<128 GROUP BY p.rid"
    projection = "SELECT p.rid,count(*),sum(tail.rid) FROM "
    yield Case("zipf_or_chain", inputs + projection +
               "probes p JOIN builds b ON (p.key_id=b.key_id OR p.val=b.val)" + chain,
               inputs + ", pairs AS (SELECT p.rid AS pid,b.rid FROM probes p JOIN builds b ON p.key_id=b.key_id "
               "UNION SELECT p.rid,b.rid FROM probes p JOIN builds b ON p.val=b.val) " +
               projection + "probes p JOIN pairs b ON p.rid=b.pid" + chain)
    yield Case("zipf_residual_chain", inputs + projection +
               "probes p JOIN builds b ON p.key_id=b.key_id AND p.val<>b.val" + chain)


def _mark(label, op, modulus):
    """Separate empty, all-null, mixed and finite groups; TRUE dominates UNKNOWN."""
    inputs = f"""WITH probes AS (
        SELECT rid,rid%4 AS grp,CASE WHEN rid%13<>0 THEN rid%{modulus} END AS val
        FROM src WHERE rid<256), builds AS (
        SELECT rid,rid%3 AS grp,CASE WHEN rid%3=2 OR rid%6=1 THEN rid%{modulus} END AS val
        FROM src WHERE rid<96) """
    return Case(f"mark_{label}", inputs +
                f"SELECT p.rid,p.val {op} ANY(SELECT b.val FROM builds b WHERE b.grp=p.grp) FROM probes p",
                inputs + f"""SELECT p.rid,CASE WHEN count(b.rid)=0 THEN false
                    WHEN bool_or(p.val {op} b.val) THEN true
                    WHEN p.val IS NULL OR count(b.val)<count(b.rid) THEN NULL ELSE false END
                    FROM probes p LEFT JOIN builds b ON p.grp=b.grp GROUP BY p.rid,p.val""")


def _calendar(unit, width):
    dates = ("0001-01-01 (BC)", "1900-02-28", "1969-12-31", "2000-02-29", "2020-12-31",
             "2021-01-01", "2100-03-01", "-infinity", "infinity")
    branches = " ".join(f"WHEN {index} THEN DATE '{date}'" for index, date in enumerate(dates))
    source = f" FROM (SELECT rid,CASE rid%10 {branches} END AS dt FROM src WHERE rid<100) calendar"
    yield Case("calendar_distance", f"SELECT rid,date_sub('{unit}',dt,DATE '2024-02-29'),"
               f"date_diff('{unit}',dt,DATE '2024-02-29')" + source)
    yield Case("calendar_bucket", f"SELECT rid,time_bucket(INTERVAL '{width} {unit}',dt)::VARCHAR" + source)
    yield Case("calendar_format", "SELECT rid,strftime(dt,'%G-W%V-%u %j %A %B %Y')" + source)
    for direction, op in (("add", "+"), ("subtract", "-")):
        yield Case(f"date_{direction}", f"SELECT rid,(dt {op} (rid%3)::INT)::VARCHAR" + source)
        yield Case(f"finite_{direction}", f"SELECT rid,(DATE '1970-01-01' {op} (2147483646-rid)::INT)::VARCHAR "
                   "FROM src WHERE rid<3")
        yield Case(f"sentinel_{direction}", f"SELECT DATE '1970-01-01' {op} "
                   "(2147483647-coalesce(min(rid),0))::INT FROM src WHERE rid=0", error="OutOfRangeException")


def _analytics(groups, fraction):
    source = f""" FROM (SELECT rid,(rid%{groups})::INT AS grp,CASE WHEN rid%11<>0 THEN (rid%31)::INT END AS val,
        CASE WHEN rid%7<>0 THEN rid%3=1 END AS keep_row,
        CASE WHEN rid%5=0 THEN -1.0::DOUBLE ELSE 1.0::DOUBLE END AS factor
        FROM src WHERE rid<8192) samples"""
    yield Case("hll", "SELECT grp,approx_count_distinct(val),approx_count_distinct(rid)" + source + " GROUP BY grp")
    yield Case("statistics", f"SELECT grp,stddev(val),median(val),quantile(val,{fraction}),"
               "mode(val ORDER BY val),bit_xor(val)" + source + " GROUP BY grp")
    yield Case("product_entropy", "SELECT grp,product(factor),entropy(val),entropy(DISTINCT val)" +
               source + " GROUP BY grp")
    for name, expressions in (
        ("filtered", ("count(DISTINCT val) FILTER (WHERE keep_row)", "sum(DISTINCT val) FILTER (WHERE keep_row)")),
        ("extended", ("stddev(val)", "median(val)", "bit_xor(val)", "product(factor)", "entropy(val)")),
    ):
        windows = ",".join(f"{expr} OVER (PARTITION BY grp)" for expr in expressions)
        yield Case(f"window_{name}", f"SELECT rid,{windows}" + source,
                   f"WITH samples AS (SELECT *{source}), totals AS (SELECT grp,{','.join(expressions)} "
                   "FROM samples GROUP BY grp) SELECT rid,totals.* EXCLUDE(grp) FROM samples JOIN totals USING(grp)")
    yield Case("rollup_collections", "SELECT grp,keep_row,grouping_id(grp,keep_row),"
               "string_agg(val::VARCHAR,':' ORDER BY rid),list(DISTINCT val ORDER BY val NULLS LAST)" +
               source + " GROUP BY ROLLUP(grp,keep_row)")


def fixed():
    """Cover every comparator and both sides of the logical 64-group boundary."""
    yield from _joins(13, _OPS)
    for unit in ("day", "month", "year"):
        for case in _calendar(unit, 2):
            if unit == "day" or case.name in ("calendar_distance", "calendar_bucket"):
                yield replace(case, name=f"{case.name}_{unit}")
    for groups in (64, 65):
        for case in _analytics(groups, 0.25):
            yield replace(case, name=f"{case.name}_{groups}")
    yield Case("text_distinct", "SELECT count(DISTINCT s),count(DISTINCT reverse(s)) FROM src WHERE rid<8192")
    yield Case("text_resize", "SELECT rid%4097,arg_max(s,rid) FROM src WHERE rid<8192 GROUP BY rid%4097")
    yield Case("wide_partition", "SELECT rid,max(s) OVER (PARTITION BY g) FROM src WHERE rid<2048")


def generate(rng: Random, index: int):
    """Rotate operators independently of the caller's deterministic parameter stream."""
    joins = list(_joins(rng.randint(7, 23), (_OPS[index % len(_OPS)],)))
    yield joins[(index // len(_OPS)) % len(joins)]
    unit = rng.choice(("day", "month", "year"))
    yield next(case for case in _calendar(unit, rng.randint(1, 5)) if case.name == "calendar_bucket")
    analytics = list(_analytics(rng.choice((5, 17, 63, 64, 65, 127)), rng.choice((0.25, 0.5, 0.75))))
    yield analytics[index % len(analytics)]
