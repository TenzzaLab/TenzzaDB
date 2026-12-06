"""Compare opposite-leader strict samples by position, not within a process."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .benchmark_native_vs_duckdb import _first_execution_cache_evidence


def summarize(pairs):
    groups = defaultdict(lambda: [[], []])
    configs = {}
    used = set()
    for pair in pairs:
        rows = []
        for name, path in zip(('native', 'duckdb'), pair, strict=True):
            path = Path(path).resolve()
            if path in used:
                raise ValueError(f'duplicate sample: {path}')
            used.add(path)
            d = json.loads(path.read_text())
            r, = d['results']
            n = r['native']
            if not (d['residency_policy'] == 'strict_first_execution' and d['runs'] == 1
                    and d['warmups'] == 0 and d['first_execution_leader'] == name
                    and d['oracle_timing'] == 'after_measurement' and r['oracle_status'] == 'PASS'
                    and n['selected_engine'] == 'tqex' and n['cpu_fallback_executions'] == 0
                    and n['native_physical_children'] == 0 and d['database_access'] == 'read_only'
                    and all(math.isfinite(r[k]) and r[k] > 0 for k in ('native_ms', 'duckdb_ms'))):
                raise ValueError(f'invalid strict sample: {path}')
            _first_execution_cache_evidence(d['first_execution_cache_evidence'])
            config = (r['sql'], *(d[k] for k in ('database', 'device', 'rows', 'native_mode',
                      'duckdb_baseline', 'duckdb_memory_limit', 'observed_native_duckdb_threads',
                      'observed_duckdb_baseline_threads', 'observed_oracle_duckdb_threads')))
            if configs.setdefault(r['qid'], config) != config:
                raise ValueError(f'inconsistent sample configuration: {path}')
            rows.append(r)
        a, b = rows
        if a['qid'] != b['qid']:
            raise ValueError('pair contains different queries')
        first, second = groups[a['qid']]
        first.append((a['native_ms'], b['duckdb_ms']))
        second.append((b['native_ms'], a['duckdb_ms']))
    results = []
    for qid, strata in sorted(groups.items()):
        for position, times in enumerate(strata, 1):
            native, duckdb = map(statistics.median, zip(*times))
            results.append(dict(qid=qid, position=position, native_ms=native, duckdb_ms=duckdb,
                                speedup=duckdb/native, wins=sum(n < d for n, d in times), pairs=len(times)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', nargs=2, action='append', required=True,
                        metavar=('NATIVE_FIRST_JSON', 'DUCKDB_FIRST_JSON'),
                        help='Matched samples from the same binary and round; repeat for each pair.')
    print(json.dumps(summarize(parser.parse_args().pair), indent=2))
