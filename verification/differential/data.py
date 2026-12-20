# SPDX-License-Identifier: Apache-2.0
"""Seeded persistent inputs shared by the CPU oracle and isolated GPU runners."""
from pathlib import Path
import random


PROFILES: tuple[str, ...] = (
    "uniform", "skew", "nulls", "empty", "singleton", "clustered",
    "high_cardinality", "alternating", "wide", "nonfinite",
)

_SCHEMA = """rid BIGINT NOT NULL, g INTEGER, k BIGINT, v INTEGER, x DOUBLE,
             p BOOLEAN, s VARCHAR, d DATE, ts TIMESTAMP, decv DECIMAL(18,3),
             h HUGEINT, u UBIGINT, b BLOB"""
_COLUMNS = ("g", "k", "v", "x", "p", "s", "d", "ts", "decv", "h", "u", "b")


def _parameters(seed, profile, dim_rows):
    r = random.Random(f"gpu-sql/data/v1/{seed}/{profile}")
    # Only the key domain is shared. Each table gets independent hash streams.
    return {
        "groups": r.randint(5, 29),
        "domain": max(1, dim_rows * r.randint(51, 94) // 100),
        "key_start": r.randint(-2**32, 2**32),
        "key_step": r.choice((1, 17, 65537, 1000003, 4294967297)),
        "hit_pct": r.randint(2, 14) if profile == "high_cardinality" else r.randint(35, 92),
        "hot_pct": r.randint(86, 97) if profile == "skew" else 0,
        "null_in_64": r.randint(40, 57) if profile == "nulls" else r.randint(1, 9),
        "correlated_pct": r.randint(10, 96),
        "sign": r.choice((-1, 1)),
        "repeat_period": r.randint(8, 29),
        "run_rows": r.choice((17, 31, 63, 128, 257)),
        "text_chars": r.randint(48, 184) if profile == "wide" else r.randint(1, 13),
        "long_chars": r.randint(4097, 7800),
        "phase": r.randrange(2),
        "salts": {name: r.getrandbits(60) for name in ("src", "dim", "aux")},
    }


def _insert_sql(table, rows, profile, p):
    # SQL integer and hash expressions are independent of task order. Repeated
    # sample indices create duplicate payloads with distinct physical row IDs.
    src = table == "src"
    salt = p["salts"][table]
    domain = p["domain"]
    if src and profile == "clustered":
        sample = f"CASE WHEN i<8 THEN i ELSE 8+(i-8)//{p['run_rows']} END"
    elif src:
        distance = 2 if profile == "alternating" else 1
        sample = f"CASE WHEN i>=8 AND i%{p['repeat_period']}=0 THEN i-{distance} ELSE i END"
    else:
        sample = "i"
    group = f"(a%{p['groups']})::INTEGER"
    code = f"(z%{domain})::BIGINT"
    if src:
        miss = "z%1000000007" if profile == "high_cardinality" else f"(c%{domain+7})::BIGINT"
        code = (f"CASE WHEN z=0 OR a%100<{p['hot_pct']} THEN 0 "
                f"WHEN b0%100<{p['hit_pct']} THEN (c%{domain})::BIGINT ELSE -1-({miss}) END")
        if profile == "skew":
            group = f"CASE WHEN a%100<{p['hot_pct']} THEN 0 ELSE {group} END"
        if profile == "alternating":
            group = f"((i+{p['phase']})%2)::INTEGER"
            code = f"CASE WHEN {group}=0 THEN 0 ELSE -1 END"
    value = ("CASE WHEN z=1 THEN -9999 WHEN z=2 THEN 9999 "
             "WHEN z=3 THEN 0 ELSE (e%19999)::INTEGER-9999 END")
    boolean = "(b0%2=1)"
    if src and profile == "alternating":
        boolean = f"({group}=1)"
        value = f"CASE WHEN {boolean} THEN -9999 ELSE 9999 END"
    number = (f"CASE WHEN c%100<{p['correlated_pct']} THEN {p['sign']}*val::DOUBLE/8 "
              "ELSE ((a%131071)::BIGINT-65535)::DOUBLE/16 END")
    if profile == "nonfinite":
        number = ("CASE z%23 WHEN 0 THEN 'NaN'::DOUBLE WHEN 1 THEN 'inf'::DOUBLE "
                  f"WHEN 2 THEN '-inf'::DOUBLE WHEN 3 THEN '-0'::DOUBLE ELSE {number} END")
    suffix = "z::VARCHAR" if profile == "high_cardinality" else "(b0%41)::VARCHAR"
    text = f"""CASE WHEN z=0 THEN '' WHEN z=1 THEN 'É京' WHEN z=2 THEN 'é'
                WHEN z=3 THEN '  _%  ' WHEN z=5 THEN '🚲' WHEN z%1021=7 AND {str(profile=='wide').upper()}
                    THEN repeat('q',{p['long_chars']}) || {suffix}
                ELSE repeat('λ',1+(a%{p['text_chars']})::INTEGER) || {suffix} END"""
    day = ("CASE z WHEN 0 THEN DATE '1969-12-31' WHEN 1 THEN DATE '2000-02-29' "
           "WHEN 2 THEN DATE '1970-01-01' ELSE DATE '1930-01-01'+(c%51135)::INTEGER END")
    # The two isolated signed extremes leave headroom for single-table sums.
    # Other magnitudes exercise both 64-bit limbs without making SUM order-sensitive.
    wide = f"""CASE WHEN i=1 THEN '{2**125 + salt}'::HUGEINT
                    WHEN i=2 THEN '-{2**125 + salt}'::HUGEINT
                    ELSE ((a%16385)::HUGEINT-8192)*1208925819614629174706176::HUGEINT
                         + b0::HUGEINT END"""
    unsigned = """CASE z WHEN 0 THEN 0::UBIGINT WHEN 1 THEN '18446744073709551615'::UBIGINT
                   WHEN 2 THEN '9223372036854775808'::UBIGINT
                   WHEN 3 THEN '9223372036854775807'::UBIGINT ELSE e END"""
    parts = [
        group, f"{p['key_start']}::BIGINT + ({code})*{p['key_step']}::BIGINT", "val", number,
        boolean, text, "day_value",
        """make_timestamp(date_diff('day',DATE '1970-01-01',day_value)*86400000000::BIGINT
                          + CASE WHEN z=0 THEN 86399999999::BIGINT ELSE (e%86400000000)::BIGINT END)""",
        """CASE z WHEN 1 THEN '-999999999999999.999'::DECIMAL(18,3)
              WHEN 2 THEN '999999999999999.999'::DECIMAL(18,3)
              ELSE (val::BIGINT*1000+(a%1000)::BIGINT)::DECIMAL(18,0)*0.001 END""",
        wide, unsigned,
        """CASE z WHEN 0 THEN ''::BLOB WHEN 1 THEN unhex('00ff80')
                 ELSE unhex(lpad(to_hex(c),16,'0')) END""",
    ]
    # Two words provide separate six-bit null decisions for the twelve fields.
    masked = []
    for j, expr in enumerate(parts):
        word = "m0" if j < 6 else "m1"
        random_null = f"(({word} >> {6*(j%6)}) & 63) < {p['null_in_64']}"
        masked.append(f"CASE WHEN z=4 OR (z>=8 AND {random_null}) THEN NULL ELSE {expr} END")
    streams = ",".join(
        f"hash(z::UBIGINT+{salt*(j+1)+2477*j}::UBIGINT) AS {name}"
        for j,name in enumerate(("a","b0","c","e","m0","m1")))
    return f"""INSERT INTO {table}
        WITH ids AS (SELECT i, {sample} AS z FROM range({rows}) AS t(i)),
        rnd AS (SELECT i,z,{streams} FROM ids),
        payload AS (SELECT *, {value} AS val, {day} AS day_value FROM rnd)
        SELECT i, {','.join(masked)} FROM payload"""


def _summary(con, name):
    nulls = ",".join(f"count(*)-count({c}) AS {c}_nulls" for c in _COLUMNS)
    cur = con.execute(f"""SELECT count(*) AS rows, count(DISTINCT k) AS keys,
        count(DISTINCT g) AS groups, count(*) FILTER(WHERE s='') AS empty_strings,
        max(strlen(s)) AS max_text_bytes, sum(strlen(s)) AS text_bytes,
        count(*) FILTER(WHERE NOT isfinite(x)) AS nonfinite,
        bit_xor(hash(rid,{','.join(_COLUMNS)})) AS row_digest, {nulls} FROM {name}""")
    return dict(zip((c[0] for c in cur.description), cur.fetchone()))


def build_database(path: Path, seed: int, profile: str, rows: int, *, target: dict | None = None) -> dict:
    """Build one new database. No writes are made to existing input files."""
    import duckdb
    from .type_matrix import build_types
    from .targeted import build_target, configure_target

    if duckdb.__version__ != "1.3.0":
        raise RuntimeError("Use DuckDB 1.3.0 to replay hash and conversion semantics")
    if profile not in PROFILES:
        raise ValueError(f"Unknown data profile {profile!r}")
    if type(seed) is not int or type(rows) is not int or rows < 0:
        raise ValueError("Expected an integer seed and a nonnegative integer row count")
    n = 0 if profile == "empty" else 1 if profile == "singleton" else rows
    target_config = configure_target(n, target)
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sizes = {"src": n, "dim": min(n, 97), "aux": min(n, 23)}
    params = _parameters(seed, profile, sizes["dim"])
    with duckdb.connect(str(path), config={"threads": "4"}) as con:
        for name, size in sizes.items():
            con.execute(f"CREATE TABLE {name} ({_SCHEMA})")
            con.execute(_insert_sql(name, size, profile, params))
        tables = {name: _summary(con, name) for name in sizes}
        actual = {name: info["rows"] for name, info in tables.items()}
        if actual != sizes:
            raise RuntimeError(f"Incorrect table sizes {actual!r}")
        hits = con.execute("""SELECT count(d.k),count(a.k)
            FROM src LEFT JOIN (SELECT DISTINCT k FROM dim WHERE k IS NOT NULL) d USING(k)
                     LEFT JOIN (SELECT DISTINCT k FROM aux WHERE k IS NOT NULL) a USING(k)""").fetchone()
        tables["src"].update(dim_hits=hits[0], aux_hits=hits[1])
        build_types(con, seed, min(actual["src"], 4099))
        actual["op_types"], type_digest = con.execute(
            "SELECT count(*),bit_xor(hash(t)) FROM op_types t").fetchone()
        if actual["op_types"] != min(actual["src"], 4099):
            raise RuntimeError("Incorrect type fixture size")
        tables["op_types"] = {"rows": actual["op_types"], "row_digest": type_digest}
        target_stats = build_target(con, seed, target_config)
        con.execute("CHECKPOINT")
    return {"seed": seed, "profile": profile, "rows": actual["src"], "requested_rows": rows,
            "table_rows": actual, "features": params, "tables": tables,
            "duckdb": duckdb.__version__, "format_version": 1, "target": target_stats}
