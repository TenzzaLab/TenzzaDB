# SPDX-License-Identifier: Apache-2.0
"""Construct the inputs of an equijoin, its residual and the next aggregate.

Rates are fractions. Nulls and matches use all probe rows, the designated hot
key uses matched probes, selectivity uses all equijoin pairs, and the largest
group uses the selected pairs. Counts round half up. Explicit cardinalities
take precedence over conflicting rates. Boundary offsets are logical prefixes
added to short, physically materialized UTF-8 strings.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import math
import random

from .model import Case


_KEYS = {
    "join": ("build_rows", "probe_rows", "match_ratio", "duplicate_per_matched_build_key", "hot_key_ratio"),
    "filter": ("target_selectivity",),
    "aggregate": ("input_rows", "groups", "hot_group_ratio"),
    "data": ("null_ratio", "distribution", "ordering", "correlation", "utf8_bytes", "offset_boundary"),
}
_JOIN = "target_probe p JOIN target_build b ON p.k=b.k"
_KEEP = "b.copy_no < p.take_n"
_GROUP = """(CASE WHEN p.group_start + b.copy_no < 0 THEN 0
                  ELSE 1 + (p.group_start + b.copy_no) % p.group_mod END)"""


def boundary_sizes(batch: int = 2048) -> tuple[int, ...]:
    """Physical input sizes. The 32-bit offsets are exercised separately."""
    if type(batch) is not int or not 1 <= batch < (1 << 29):
        raise ValueError("batch must fit the physical row-index range")
    return tuple(sorted({0, 1, 2} | {n+i for n in (32, 64, 256, 1024, batch, 2*batch)
                                      for i in (-1, 0, 1)}))


def _size(n, name, low=0, high=1 << 30):
    if type(n) is not int or not low <= n <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return n


def _rate(value, name):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite fraction in [0, 1]")
    return value


def _count(n, fraction):
    return int((Decimal(n) * Decimal(str(fraction))).to_integral_value(rounding=ROUND_HALF_UP))


def _ratio(n, total):
    return n/total if total else None


def _desired_hits(n, dup, aggregate, selectivity):
    """Infer the probe count before choosing implicit NULL and match rates."""
    rows = aggregate.get("input_rows", aggregate.get("groups", 0))
    minimum = (rows + dup - 1) // dup
    if selectivity:
        needed = Decimal(rows) / (Decimal(str(selectivity)) * dup)
        if "input_rows" in aggregate:
            return min(n, max(minimum, int(needed.to_integral_value(rounding=ROUND_HALF_UP))))
        minimum = max(minimum, math.ceil(needed))
    return min(n, max(_count(n, 0.8), minimum))


def configure_target(rows, target=None):
    """Validate all physical sizes before creating any persistent tables."""
    _size(rows, "rows")
    if target is None:
        target = {}
    if not isinstance(target, dict) or set(target) - _KEYS.keys():
        raise ValueError(f"target must be a JSON object with sections {tuple(_KEYS)}")
    for name, allowed in _KEYS.items():
        part = target.get(name, {})
        if not isinstance(part, dict) or set(part).difference(allowed):
            raise ValueError(f"target.{name} accepts only {allowed}")
    j, f, a, d = (target.get(k, {}) for k in _KEYS)
    n = _size(j.get("probe_rows", rows), "probe_rows")
    dup = _size(j.get("duplicate_per_matched_build_key", 2 if n >= 4 else 1),
                "duplicate_per_matched_build_key", 1)
    size = _size(j.get("build_rows", min(n, max(2*dup, min(256, n//4)))), "build_rows")
    if size == 1 and "duplicate_per_matched_build_key" not in j:
        dup = 1
    for key in ("input_rows", "groups"):
        if key in a:
            _size(a[key], key, high=1 << 60)
    sel = _rate(f.get("target_selectivity", 0), "target_selectivity")
    desired = (_count(n, _rate(j["match_ratio"], "match_ratio")) if "match_ratio" in j
               else _desired_hits(n, dup, a, sel))
    default_null = 0.125 if n >= 4 else 0
    if _count(n, default_null) > n - desired:
        default_null = (n - desired) / n
    null = _rate(d.get("null_ratio", default_null), "null_ratio")
    allowed = min(n - _count(n, null), desired) if n and size >= dup else 0
    hit = j.get("match_ratio", allowed / n if n else 0)
    matched = min(n-_count(n, null), _count(n, hit)) if size >= dup else 0
    hot = _rate(j.get("hot_key_ratio", (1 if size//dup == 1 else 0.3) if matched else 0),
                "hot_key_ratio")
    total = matched * dup
    if total >= 1 << 31:
        raise ValueError("Join output exceeds signed row indices. Use data.offset_boundary for logical offsets")
    if "target_selectivity" not in f:
        need = a.get("input_rows", max(a.get("groups", 0), _count(total, 0.5)))
        sel = min(1, need/total) if total else 0
    selected = a.get("input_rows", _count(total, sel))
    effective = min(selected, total)
    default_groups = min(17, effective)
    aggregate = {"input_rows": selected}
    if "hot_group_ratio" in a:
        ratio = aggregate["hot_group_ratio"] = _rate(a["hot_group_ratio"], "hot_group_ratio")
        hot_size = max(1, _count(effective, ratio))
        # Leave at least one row in every other group and enough groups
        # to keep none of them larger than the requested hottest group.
        default_groups = min(effective - hot_size + 1,
                             max(default_groups, (effective + hot_size - 1) // hot_size))
    aggregate["groups"] = a.get("groups", default_groups)
    options = {}
    for key, choices in (("distribution", ("uniform", "zipf")),
                         ("ordering", ("random", "sorted", "reverse", "clustered")),
                         ("correlation", ("independent", "positive", "negative"))):
        options[key] = d.get(key, choices[0])
        if options[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    widths = d.get("utf8_bytes", [0, 1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 2047, 2048, 2049, 4095, 4096, 4097])
    if not isinstance(widths, list) or not widths:
        raise ValueError("utf8_bytes must be a nonempty list of nonnegative integers")
    widths = [_size(x, "utf8_bytes", high=1 << 60) for x in widths]
    if 3*sum(min(n, 65536) for n in widths) >= 1 << 31:
        raise ValueError("Physical UTF-8 witnesses exceed signed offsets")
    edge = _size(d.get("offset_boundary", 1 << 32), "offset_boundary", 1, 1 << 60)
    return {
        "join": dict(probe_rows=n, build_rows=size, duplicate_per_matched_build_key=dup,
                     match_ratio=hit, hot_key_ratio=hot),
        "filter": {"target_selectivity": sel},
        "aggregate": aggregate,
        "data": dict(null_ratio=null, utf8_bytes=widths, offset_boundary=edge, **options),
    }


def _tail(available, count, hot, distribution):
    if not count:
        return "SELECT 0::BIGINT i, 0::BIGINT k WHERE false"
    ranks = min(available, count)
    if distribution == "uniform":
        return f"SELECT z+{hot} i,1+z%{ranks} k FROM range({count}) t(z)"
    # Discrete Zipf exponent 1. Integer cumulative quotas make results stable
    # even when the input is partitioned differently by DuckDB's scheduler.
    return f"""WITH weights AS (
        SELECT k,4294967296::BIGINT//k w FROM range(1,{ranks+1}) t(k)
    ), stops AS (
        SELECT k, ((sum(w) OVER (ORDER BY k)*{count})//sum(w) OVER ())::BIGINT hi FROM weights
    ), spans AS (
        SELECT k,lag(hi,1,0) OVER (ORDER BY k) lo,hi FROM stops
    ) SELECT {hot}+lo+z i,k FROM spans,range(hi-lo) t(z)"""


def _tables(con, cfg, seed):
    j, a, d = cfg["join"], cfg["aggregate"], cfg["data"]
    n, size, dup = j["probe_rows"], j["build_rows"], j["duplicate_per_matched_build_key"]
    keys, nulls = size//dup, _count(n, d["null_ratio"])
    match = min(n-nulls, _count(n, j["match_ratio"])) if keys else 0
    hot = match if keys == 1 else _count(match, j["hot_key_ratio"])
    selected = min(a["input_rows"], match*dup)
    groups = max(1, min(a["groups"], selected))
    low = (selected + groups - 1) // groups
    high = selected - groups + 1
    hottest = min(high, max(low, _count(selected, a.get("hot_group_ratio", 0))))
    mod = max(1, groups - 1)
    # Permute matched positions before selection. Each complete copy block
    # contributes dup rows. At most one final block is partially selected.
    rng = random.Random(f"gpu-sql/target/v1/{seed}")
    modulus = max(1, match)
    step = rng.randint(1, modulus)
    while math.gcd(step, modulus) != 1:
        step = step % modulus + 1
    shift = rng.randrange(modulus)
    salt, noise = rng.getrandbits(58), rng.getrandbits(58)
    order = {"random": f"hash(i+{salt}),i", "sorted": "k ASC NULLS LAST,i",
             "reverse": "k DESC NULLS LAST,i", "clustered": f"hash(k,{salt}),k,i"}[d["ordering"]]
    peer = {"positive": "v", "negative": "-v", "independent": f"(hash(i+{noise})%20001)::INT-10000"}[d["correlation"]]
    # The incomplete build block, if present, cannot match a probe.
    con.execute(f"""CREATE TABLE target_build AS
        SELECT i rid,CASE WHEN i<{keys*dup} THEN i//{dup} ELSE {keys}+i END AS k,
               i%{dup} AS copy_no FROM range({size}) t(i)""")
    tail = _tail(keys-1, match-hot, hot, d["distribution"])
    con.execute(f"""CREATE TABLE target_probe AS
        WITH probes AS (
            SELECT i,0::BIGINT k FROM range({hot}) t(i)
            UNION ALL SELECT * FROM ({tail}) q
            UNION ALL SELECT {match}+z,-1-z FROM range({n-nulls-match}) t(z)
            UNION ALL SELECT {n-nulls}+z,NULL::BIGINT FROM range({nulls}) t(z)
        ), ranked AS (
            SELECT i,k, ((i*{step}::BIGINT+{shift})%{modulus})*{dup}::BIGINT first_pair,
                CASE WHEN i<2 THEN (i*2-1)::INT ELSE (hash(i+{salt+31})%20001)::INT-10000 END v
            FROM probes
        ) SELECT (row_number() OVER (ORDER BY {order})-1)::BIGINT rid,k,
            CASE WHEN i<{match} THEN greatest(0,least({dup},{selected}::BIGINT-first_pair)) ELSE 0 END take_n,
            first_pair-{hottest}::BIGINT group_start, {mod}::BIGINT group_mod,v,{peer} peer
        FROM ranked ORDER BY rid""")
    # Limit each physical witness to a 64 KiB suffix. Logical offsets around
    # 2^31 and 2^32 are arithmetic tests, not claims of allocating huge buffers.
    widths = d["utf8_bytes"]
    edge = d["offset_boundary"]
    con.execute("""CREATE TABLE target_text AS
        WITH sizes AS (
            SELECT unnest(?::BIGINT[]) requested,unnest(range(?)) ord
        ), parts AS (
            SELECT ord,requested,least(requested,65536) n FROM sizes
        )
        SELECT ord*3+delta+1 rid,requested,delta,
            greatest(0,?::BIGINT+delta-n) start_byte,
            repeat('🚲',(n//4)::INTEGER) || CASE n%4 WHEN 0 THEN '' WHEN 1 THEN 'a'
                WHEN 2 THEN 'é' ELSE '京' END s
        FROM parts CROSS JOIN range(-1,2) t(delta) ORDER BY rid""", [widths, len(widths), edge])


def _measure(con):
    n, nulls, hits, hot, copies, max_copies, pairs, sx, sy, xx, yy, xy = con.execute("""
        WITH freq AS (SELECT k,count(*) d FROM target_build GROUP BY k)
        SELECT count(*),count(*)-count(p.k),count(b.d),count(*) FILTER(WHERE p.k=0),
               min(b.d),max(b.d),coalesce(sum(b.d),0),sum(v),sum(peer),sum(v*v),sum(peer*peer),sum(v*peer)
        FROM target_probe p LEFT JOIN freq b ON p.k=b.k""").fetchone()
    size = con.execute("SELECT count(*) FROM target_build").fetchone()[0]
    selected, groups, largest_group = con.execute(f"""
        SELECT coalesce(sum(n),0),count(*),coalesce(max(n),0)
        FROM (SELECT {_GROUP} AS g,count(*) AS n FROM {_JOIN} WHERE {_KEEP} GROUP BY 1) t
        """).fetchone()
    falls, rises, runs, after_null = con.execute("""
        WITH prev AS (SELECT rid,k,lag(k) OVER (ORDER BY rid) AS prior FROM target_probe)
        SELECT count(*) FILTER(WHERE prior>k),count(*) FILTER(WHERE prior<k),
               count(*) FILTER(WHERE rid=0 OR k IS DISTINCT FROM prior),
               count(*) FILTER(WHERE rid>0 AND prior IS NULL AND k IS NOT NULL)
        FROM prev""").fetchone()
    keys, largest, tail = con.execute("""
        WITH freq AS (SELECT k,count(*) AS n FROM target_probe GROUP BY k)
        SELECT count(*),max(n) FILTER(WHERE k>=0),
               list(n ORDER BY k) FILTER(WHERE k BETWEEN 1 AND 8) FROM freq""").fetchone()
    lengths, ends = con.execute("""SELECT list(strlen(s) ORDER BY rid) FILTER(WHERE delta=0),
        list(DISTINCT start_byte+strlen(s) ORDER BY start_byte+strlen(s)) FROM target_text""").fetchone()
    denom = (n*xx-sx*sx)*(n*yy-sy*sy) if n else 0
    corr = (n*xy-sx*sy)/math.sqrt(denom) if denom else None
    return {
        "join": dict(build_rows=size, probe_rows=n, matched_probe_rows=hits,
                     match_ratio=_ratio(hits,n), hot_key_rows=hot, hot_key_ratio=_ratio(hot,hits),
                     duplicate_per_matched_build_key=copies if copies==max_copies else None,
                     max_key_rows=largest or 0, output_rows=pairs),
        "filter": dict(selectivity=_ratio(selected,pairs)),
        "aggregate": dict(input_rows=selected, groups=groups, max_group_rows=largest_group,
                          hot_group_ratio=_ratio(largest_group, selected)),
        "data": dict(null_rows=nulls, null_ratio=_ratio(nulls,n), correlation=corr,
                     utf8_bytes=lengths, logical_offsets=ends, distinct_keys_including_null=keys,
                     runs=runs, sorted_violations=falls+after_null, reverse_violations=rises+after_null,
                     first_tail_key_counts=tail or []),
    }


def _unmet(cfg, actual):
    j, d, a = cfg["join"], cfg["data"], cfg["aggregate"]
    aj, ad, aa = actual["join"], actual["data"], actual["aggregate"]
    gaps = []
    def compare(path, target, value, reason):
        if target != value:
            gaps.append(dict(path=path,target=target,actual=value,reason=reason))
    # Quantizing a positive ratio against zero rows would hide a missing
    # operator state. Zero is accepted as the default for an empty input.
    for path, rate, total in (
        ("join.match_ratio", j["match_ratio"], aj["probe_rows"]),
        ("join.hot_key_ratio", j["hot_key_ratio"], aj["matched_probe_rows"]),
        ("filter.target_selectivity", cfg["filter"]["target_selectivity"], aj["output_rows"]),
        ("aggregate.hot_group_ratio", a.get("hot_group_ratio"), aa["input_rows"]),
        ("data.null_ratio", d["null_ratio"], aj["probe_rows"]),
    ):
        if rate and not total:
            compare(path, rate, None, "A positive fraction requires a nonempty denominator")
    compare("join.matched_probe_rows", _count(j["probe_rows"],j["match_ratio"]),aj["matched_probe_rows"],
            "Only non-NULL probes with a complete build block can match")
    compare("join.hot_key_rows", _count(aj["matched_probe_rows"],j["hot_key_ratio"]),aj["hot_key_rows"],
            "A single matched build key forces all hits onto that key")
    if aj["matched_probe_rows"]:
        compare("join.duplicate_per_matched_build_key", j["duplicate_per_matched_build_key"],
                aj["duplicate_per_matched_build_key"], "Build multiplicity differs")
    compare("filter.selected_rows", _count(aj["output_rows"],cfg["filter"]["target_selectivity"]),
            aa["input_rows"], "Explicit aggregate input rows take precedence over selectivity")
    compare("aggregate.input_rows", a["input_rows"], aa["input_rows"], "Bounded by equijoin output")
    compare("aggregate.groups", a["groups"], aa["groups"], "Nonempty groups require at least one row each")
    if "hot_group_ratio" in a:
        compare("aggregate.max_group_rows", _count(aa["input_rows"], a["hot_group_ratio"]),
                aa["max_group_rows"], "Largest group must preserve the requested number of nonempty groups")
    compare("data.null_rows", _count(j["probe_rows"],d["null_ratio"]), ad["null_rows"], "Probe NULL count differs")
    compare("data.utf8_bytes", d["utf8_bytes"], ad["utf8_bytes"], "Physical witnesses use at most 64 KiB each")
    compare("data.logical_offsets", [d["offset_boundary"]+x for x in (-1,0,1)], ad["logical_offsets"],
            "A physical string cannot start at a negative offset")
    if d["ordering"] in ("sorted", "reverse"):
        compare("data.ordering_violations", 0, ad[d["ordering"]+"_violations"], "Key ordering changed")
    if d["ordering"]=="clustered":
        compare("data.runs", ad["distinct_keys_including_null"], ad["runs"], "A key spans multiple runs")
    if d["correlation"]!="independent":
        compare("data.correlation", 1 if d["correlation"]=="positive" else -1, ad["correlation"],
                "Correlation is undefined for fewer than two rows")
    return gaps


def build_target(con, seed, cfg):
    _tables(con,cfg,seed)
    actual = _measure(con)
    tables = {}
    for name in ("target_probe","target_build","target_text"):
        n, digest = con.execute(f"SELECT count(*),bit_xor(hash(t)) FROM {name} t").fetchone()
        tables[name] = {"rows": n, "row_digest": digest}
    return dict(config=cfg, actual=actual, unmet=_unmet(cfg,actual), tables=tables)


def fixed() -> list[Case]:
    return [
        Case("pipeline", f"""SELECT count(*),coalesce(sum(c),0),sum(total),min(c),max(c)
            FROM (SELECT {_GROUP} AS g,count(*) AS c,sum(p.v) AS total
                  FROM {_JOIN} WHERE {_KEEP} GROUP BY 1) q"""),
        Case("multiplicity", f"SELECT count(*),count(*) FILTER(WHERE {_KEEP}) FROM {_JOIN}",
             reference="""WITH b AS (SELECT k,count(*) n FROM target_build GROUP BY k)
                SELECT coalesce(sum(b.n),0),coalesce(sum(least(take_n,b.n)),0)
                FROM target_probe p JOIN b ON p.k=b.k"""),
        Case("keys", "SELECT count(*),count(k),count(DISTINCT k),sum(v::BIGINT*peer) FROM target_probe"),
        Case("utf8_offsets", """SELECT rid,strlen(s),length(s),start_byte+strlen(s)
             FROM target_text ORDER BY rid""", ordered=True),
    ]


def generate(rng: random.Random, index: int) -> list[Case]:
    limit = rng.choice((1, 31, 32, 33, 63, 64, 65, 255, 256, 257))
    if index % 3 == 0:
        expr = rng.choice(("sum(p.v)", "max(p.peer)", "count(DISTINCT p.rid)", "min(p.v)"))
        return [Case("grouped_pairs", f"""SELECT {_GROUP} g, {expr}, count(*) FROM {_JOIN}
                     WHERE {_KEEP} GROUP BY 1 ORDER BY 1 LIMIT {limit}""", ordered=True)]
    if index % 3 == 1:
        op = rng.choice(("=", "<=", ">", "<>"))
        return [Case("pair_filter", f"""SELECT count(*),sum(p.peer),min(p.rid) FROM {_JOIN}
                     WHERE {_KEEP} AND p.v {op} {rng.randint(-9999,9999)}""")]
    return [Case("byte_prefix", f"""SELECT rid,strlen(substr(s,1,{limit})),start_byte+strlen(s)
                 FROM target_text WHERE delta={rng.choice((-1,0,1))} ORDER BY rid""", ordered=True)]
