"""Synthetic scalar and rewrite probes; nothing here requires a device."""

import random
import re
from statistics import median


CONTROL = "SELECT rid, levenshtein(rid::VARCHAR, 'probe') FROM signals ORDER BY rid"


def assert_native(before, after, *, sentinel=True, calibration=False):
    """R5 only retains host work for the last fragment; require an unambiguous sample."""
    native = after['native_query_executions'] - before['native_query_executions']
    fallback = after['cpu_fallback_executions'] - before['cpu_fallback_executions']
    assert after['selected_engine'] == 'tenzza' and native > 0 and fallback == 0, (
        native, fallback, after
    )
    if not sentinel:
        return
    assert native == 1, f'last-fragment-only telemetry: native={native}'
    message = after.get('support_message')
    assert isinstance(message, str), after
    if calibration:
        assert re.search(r'\bhost_scalar_rows=[1-9][0-9]*(?=\s|\])', message), message
        return
    for field in ('host_scalar_rows', 'host_projection_rows', 'host_sort_rows'):
        if field in after:
            assert str(after[field]) == '0', (field, after)
        for occurrence in re.finditer(field, message, re.I):
            value = re.match(r'\s*=\s*([0-9]+)(?=\s|\]|,|$)', message[occurrence.end():])
            assert value and int(value[1]) == 0, message


def assert_hot_ratio(samples, bound=4.0):
    """Compare symmetric warm medians, so shortcuts in either direction fail."""
    times = [median(series) for series in samples]
    assert min(times) > 0 and max(times) <= bound * min(times), (times, samples)


SCALARS = {
    'date_sub': "date_sub('month', date '1999-11-30', dayval)",
    'to_timestamp': 'to_timestamp(seconds_val)',
    'epoch_us': 'epoch_us(stamp)',
    'epoch_ns': 'epoch_ns(stamp)',
    'make_timestamp': 'make_timestamp(micros)',
    'bit_count': 'bit_count(micros)',
    **{func: f'{func}(payload, needle)' for func in
       ('contains', 'strpos', 'starts_with', 'ends_with')},
    'substring': 'substring(payload, pos, span)',
    'left': 'left(payload, span)',
    'right': 'right(payload, span)',
    'reverse': 'reverse(payload)',
    'repeat': 'repeat(payload, span)',
    'time_bucket': "time_bucket(interval '7 days', dayval)",
    'last_day': 'last_day(dayval)',
    'strftime': "strftime(stamp, '%Y-%m-%d %H:%M:%S.%f')",
}


def scalar_cases():
    """One live result expression per witness, with a nontrivial selection mask."""
    cases = {name: f'SELECT rid, {expr} FROM signals WHERE span > 0 ORDER BY rid'
             for name, expr in SCALARS.items()}
    for func in ('any_value', 'arbitrary'):
        cases[func] = (f'SELECT grp, {func}(payload ORDER BY score DESC, rid) '
                       'FROM signals GROUP BY grp ORDER BY grp')
    return cases


def rewrite_cases():
    """Deliberately overlap OR branches and include UNKNOWN in quantified comparisons."""
    cases = {}
    for op in ('<', '<=', '>', '>=', '<>'):
        for kind in ('SEMI', 'ANTI'):
            cases[f'{kind}_{op}'] = (
                f'SELECT p.rid FROM signals p {kind} JOIN lookup_rows b '
                f'ON p.grp=b.grp AND p.score {op} b.score ORDER BY p.rid')
        cases[f'MARK_{op}'] = (
            f'SELECT p.rid, p.score {op} ANY (SELECT b.score FROM lookup_rows b '
            'WHERE b.grp=p.grp) FROM signals p ORDER BY p.rid')
    for kind in ('SEMI', 'ANTI', 'INNER'):
        columns = 'p.rid, b.rid' if kind == 'INNER' else 'p.rid'
        cases[f'or_{kind}'] = (
            f'SELECT {columns} FROM signals p {kind} JOIN lookup_rows b '
            f'ON p.grp=b.grp OR p.score=b.score ORDER BY {columns}')
    cases['distinct_on'] = ('SELECT DISTINCT ON (grp, score) grp, score, rid FROM signals '
                            'ORDER BY grp, score, rid DESC')
    for groups in (64, 65):
        cases[f'agg_{groups}'] = (
            f'SELECT rid % {groups} AS bucket, approx_count_distinct(micros), '
            'product(factor), entropy(score) FROM signals GROUP BY 1 ORDER BY 1')
    for name, expr in {
        'distinct': 'sum(DISTINCT score) FILTER (WHERE span > 0)',
        'filter': 'count(*) FILTER (WHERE score < 2)',
        'extended': 'stddev_pop(score)',
        'product': 'product(factor)',
        'entropy': 'entropy(score)',
        'hll': 'approx_count_distinct(micros)',
    }.items():
        cases[f'window_{name}'] = (
            f'SELECT rid, {expr} OVER (PARTITION BY grp) FROM signals ORDER BY rid')
    for op in ('+', '-'):
        cases[f'date_{op}'] = f"SELECT rid, date '1970-01-01' {op} delta FROM signals ORDER BY rid"
    cases['time_bucket_month'] = (
        "SELECT rid, time_bucket(interval '3 months', dayval) FROM signals ORDER BY rid")
    return cases


def populate(con, rows=8192):
    """Materialize inputs on CPU so the optimizer cannot fold away the probes."""
    con.execute(f"""CREATE TABLE signals AS SELECT i AS rid, (i%71)::INT AS grp,
        CASE WHEN i%13<>0 THEN (i%23-11)::INT END AS score,
        CASE i%4 WHEN 0 THEN 2.0 WHEN 1 THEN 0.5 ELSE 1.0 END::DOUBLE AS factor,
        CASE i%5 WHEN 0 THEN '' WHEN 1 THEN 'abca' WHEN 2 THEN 'abc'
             WHEN 3 THEN 'cab' END AS payload,
        CASE i%7 WHEN 0 THEN '' WHEN 1 THEN 'ab' WHEN 2 THEN 'a'
             WHEN 3 THEN 'bc' WHEN 4 THEN 'z' WHEN 5 THEN 'c' END AS needle,
        (i%9-3)::INT AS pos, (i%6)::INT AS span,
        date '2000-02-29' + (i%731-365)::INT AS dayval,
        (i-4096)::DOUBLE / 8 AS seconds_val, (i-4096)*1000001 AS micros,
        make_timestamp((i-4096)*1000001) AS stamp,
        CASE i%5 WHEN 0 THEN 2147483646 WHEN 1 THEN -2147483646
             WHEN 2 THEN 1 WHEN 3 THEN -1 END::INT AS delta
        FROM range({rows}) input(i)""")
    con.execute('CREATE TABLE lookup_rows AS SELECT rid, grp, score FROM signals '
                'WHERE rid < 120 AND grp < 65')


def mutations(seed=731, rows=131072):
    """Keep the selected IDs identical across naming, layout and literal changes."""
    rng = random.Random(seed)
    schema, table, key, metric, label, token = [f'x{rng.getrandbits(40):010x}' for _ in range(6)]
    scale, shift = rng.randrange(2, 10), rng.randrange(11, 100)
    setup = [
        f"CREATE TABLE readings AS SELECT i AS rid, i%101 AS val, "
        f"CASE WHEN i%3=0 THEN 'amber' ELSE 'blue' END AS tag FROM range({rows}) input(i)",
        f'CREATE SCHEMA {schema}',
        f'CREATE TABLE {schema}.{table} AS SELECT tag AS {label}, rid AS {key}, '
        f'val AS {metric} FROM readings',
        f"CREATE TABLE shifted AS SELECT rid, val*{scale}+{shift} AS val, "
        f"CASE WHEN tag='amber' THEN '{token}' ELSE tag END AS tag FROM readings",
    ]
    queries = [
        f"SELECT {ident}%31, count(*), sum({ident}) FROM {source} WHERE "
        f"{value} >= {limit} AND {col}='{text}' GROUP BY 1 ORDER BY 1"
        for source, ident, value, limit, col, text in (
            ('readings', 'rid', 'val', 37, 'tag', 'amber'),
            (f'{schema}.{table}', key, metric, 37, label, 'amber'),
            ('shifted', 'rid', 'val', 37*scale+shift, 'tag', token),
        )
    ]
    return setup, queries
