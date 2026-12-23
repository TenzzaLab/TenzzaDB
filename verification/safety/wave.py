"""R3/R5 SQL hazards batched into existing sanitizer workers, with CPU-only DDL."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import re


RG_ROWS = 122_880
COMPACT_ROWS = 9 * RG_ROWS
COMPACT_VALUE = "CASE WHEN i % 15360 = 0 THEN '' ELSE rpad((i % 15360)::VARCHAR, 256, 'x') END"
FSST_VALUE = "'segment/common/value/' || i::VARCHAR || '/suffix'"


def join_tables(con, *, build=262_145, probe=327_681, bloom=65_537):
    """High sampled NDV defeats Tier 1; three equality keys bypass two-key dedup."""
    for table, rows in [('haz_build', build), ('haz_probe', probe), ('haz_bloom', bloom)]:
        con.execute(f"""CREATE TABLE {table} AS SELECT
            CASE WHEN i%101<>0 THEN (i%262139)::BIGINT END AS k,
            CASE WHEN i%31<>0 THEN (i%37)::INT END AS tag,
            (i%43)::INT AS bucket FROM range({rows}) t(i)""")
    for table, rows in [('haz_left', 4097), ('haz_right', 513)]:
        con.execute(f"""CREATE TABLE {table} AS SELECT i AS id, (i%113)::INT AS k,
            CASE WHEN i%17<>0 THEN (i%89)::INT END AS v FROM range({rows}) t(i)""")


def agg_tables(con, *, fixed=2_000_001):
    """Force a broad fixed span and high group NDV."""
    con.execute(f"""CREATE TABLE haz_num AS SELECT (i%131071)::BIGINT*100003 AS g,
        (i%61)::INT AS shard, CASE WHEN i%131<>0 THEN (i%1700011)*1009 END AS v
        FROM range({fixed}) t(i)""")
    con.execute("""CREATE TABLE haz_small AS SELECT i, (i%64)::INT AS lo,
        (i%65)::INT AS hi, CASE WHEN i%19<>0 THEN (i%97)::BIGINT END AS v,
        CASE WHEN i%7<>0 THEN IF(i%3=0,-1,1)::DOUBLE END AS factor,
        CASE WHEN i%13=0 THEN NULL WHEN i%5=0 THEN '' ELSE 'abc-'||i::VARCHAR END AS txt,
        CASE WHEN i%11=0 THEN NULL WHEN i%3=0 THEN '' ELSE (i%10)::VARCHAR END AS pat,
        (i%9-4)::INT AS pos, (i%4)::INT AS n FROM range(8193) t(i)""")


JOIN = {
    'tier2_semi_count': 'SELECT count(*) FROM haz_probe p SEMI JOIN haz_build b ON p.k=b.k',
    'tier2_anti_ndf1': 'SELECT count(*) FROM haz_probe p ANTI JOIN haz_build b '
                       'ON p.k IS NOT DISTINCT FROM b.k',
    'tier2_semi_ndf2': 'SELECT sum(p.bucket) FROM haz_probe p SEMI JOIN haz_build b '
                       'ON p.k IS NOT DISTINCT FROM b.k AND p.tag IS NOT DISTINCT FROM b.tag',
    'tier2_mark': 'SELECT k IN (SELECT k FROM haz_build) AS hit, count(*) FROM haz_probe GROUP BY hit',
    'inline_anti_bloom': 'SELECT sum(p.bucket) FROM haz_probe p ANTI JOIN haz_bloom b '
                         'ON p.k=b.k AND p.tag=b.tag AND p.bucket=b.bucket',
    'extremal_semi': 'SELECT sum(p.id) FROM haz_left p SEMI JOIN haz_right b ON p.k=b.k AND p.v<b.v',
    'extremal_anti': 'SELECT sum(p.id) FROM haz_left p ANTI JOIN haz_right b ON p.k=b.k AND p.v<>b.v',
    'extremal_mark': 'SELECT v >= ANY (SELECT v FROM haz_right b WHERE b.k=p.k) AS hit, '
                     'count(*) FROM haz_left p GROUP BY hit',
    'or_equi': 'SELECT count(*),sum(p.id),sum(b.id) FROM haz_left p JOIN haz_right b '
               'ON p.k=b.k OR p.v=b.v',
}
AGG = {
    'fixed64_sample': 'SELECT shard,count(DISTINCT v) FROM haz_num GROUP BY shard',
    'l2_sum_avg': 'SELECT shard,sum(DISTINCT v),avg(DISTINCT v) FROM haz_num GROUP BY shard',
    'batched_radix': 'SELECT g,count(DISTINCT v) AS c,sum(DISTINCT v),avg(DISTINCT v) '
                     'FROM haz_num GROUP BY g ORDER BY c DESC,g LIMIT 32',
    **{f'hll_{groups}': f'SELECT {key},approx_count_distinct(v),product(factor),entropy(v) '
                        f'FROM haz_small GROUP BY {key}' for key, groups in [('lo', 64), ('hi', 65)]},
    'dynamic_mask': 'SELECT i,contains(txt,pat),strpos(txt,pat),substring(txt,pos,n),'
                    'reverse(txt),repeat(txt,n) FROM haz_small WHERE i%7<>0',
}
STORAGE = {
    'compact_repack': 'SELECT grp,count(DISTINCT compact_key) FROM events GROUP BY grp',
    'mode3_cached_scatter': 'SELECT grp,count(DISTINCT token) FROM events GROUP BY grp',
}
CASES = {'fast_pairs_join_race': JOIN, 'preagg_inline128_race': AGG, 'tzdb_varchar_decode_race': STORAGE}


@contextmanager
def profiling(con, path: Path):
    """Capture only the instrumented query; status reads must not overwrite it."""
    path.unlink(missing_ok=True)
    escaped = str(path.resolve()).replace("'", "''")
    con.execute("SET enable_profiling='json'")
    try:
        con.execute(f"SET profiling_output='{escaped}'")
        yield
    finally:
        con.execute('PRAGMA disable_profiling')


def host_rows(status):
    """Accept either structured or sparse support-message counters."""
    values = re.findall(r'\bhost_scalar_rows=(\d+)', str(status.get('support_message')))
    return any(int(value) for value in [status.get('host_scalar_rows') or 0, *values])


def valid_worker(trigger_id, data):
    """Require exactly one successful instrumented result per wave case."""
    if data.get('trigger_id') != trigger_id:
        return False
    records = data.get('queries')
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        return False
    for name in CASES.get(trigger_id, {}):
        hits = [row for row in records if row.get('name') == name]
        if len(hits) != 1 or hits[0].get('passed') is not True:
            return False
        row = hits[0]
        if row.get('fallback_delta') != 0:
            return False
        for field in ('gpu_kernels', 'native_delta'):
            if type(row.get(field)) is not int or row[field] <= 0:
                return False
    return True


def launch_count(path: Path, sql: str) -> int:
    """Read executed fragment telemetry, never infer a specific kernel from its SQL."""
    profile = json.loads(path.read_text(encoding='utf-8'))
    if profile.get('query_name') != sql:
        raise ValueError('profile query mismatch')
    pending = [profile]
    count = 0
    while pending:
        node = pending.pop()
        pending.extend(node.get('children', []))
        raw = node.get('extra_info', {}).get('gpu_kernels')
        if raw is not None:
            if not re.fullmatch('[1-9][0-9]*', str(raw)):
                raise ValueError(f'invalid GPU fragment launch count: {raw!r}')
            count += int(raw)
    if not count:
        raise ValueError('missing gpu_kernels witness')
    return count
