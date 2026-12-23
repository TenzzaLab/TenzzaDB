"""CPU-only checks for batched safety queries and fail-closed telemetry."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pytest

from verification.safety import wave


def test_wave_sql():
    with duckdb.connect(':memory:', config={"threads": "2"}) as con:
        wave.join_tables(con, build=513, probe=1025, bloom=65)
        wave.agg_tables(con, fixed=4097)
        con.execute(f'''CREATE TABLE events AS SELECT (i%64)::INT AS grp,
            {wave.COMPACT_VALUE} AS compact_key, {wave.FSST_VALUE} AS token
            FROM range(30720) t(i)''')
        results = {}
        for cases in wave.CASES.values():
            for name, sql in cases.items():
                rows = con.execute(sql).fetchall()
                assert rows and name not in results
                assert sorted(rows, key=repr) == sorted(con.execute(sql).fetchall(), key=repr)
                results[name] = rows
        assert len(results) == 17
        assert set(dict(results['tier2_mark'])) == {True, None}
        assert set(dict(results['extremal_mark'])) == {True, False, None}
        assert len(results['dynamic_mask']) == 7022
        for groups in (64, 65):
            assert len(results[f'hll_{groups}']) == groups
        assert set(dict(results['compact_repack']).values()) == {240}
        assert set(dict(results['mode3_cached_scatter']).values()) == {480}


def test_matrix():
    manifest = json.loads(Path(wave.__file__).with_name('required.json').read_text())
    assert set(manifest['default_tools']) == {'memcheck', 'synccheck', 'racecheck'}
    specs = {entry['id']: entry for entry in manifest['triggers']}
    assert len(specs) == len(manifest['triggers']) == 6
    for trigger, baseline in [('fast_pairs_join_race', 3), ('tzdb_varchar_decode_race', 3),
                              ('preagg_inline128_race', 2)]:
        assert specs[trigger]['must_execute_on_gpu'] is True
        assert specs[trigger]['min_native_executions'] == baseline + len(wave.CASES[trigger])


def test_profile_is_query_specific():
    sql = 'SELECT sum(i) FROM range(100) t(i)'
    with TemporaryDirectory(dir=Path(wave.__file__).parent) as directory:
        path = Path(directory) / 'profile.json'
        with duckdb.connect(':memory:', config={"threads": "2"}) as con:
            with wave.profiling(con, path):
                con.execute(sql).fetchall()
            con.execute('SELECT 2').fetchall()
        with pytest.raises(ValueError, match='missing'):
            wave.launch_count(path, sql)
        profile = json.loads(path.read_text())
        info = profile['children'][0]['extra_info']
        for bad in ('0', '1.2', '-1', True):
            info['gpu_kernels'] = bad
            path.write_text(json.dumps(profile))
            with pytest.raises(ValueError, match='invalid'):
                wave.launch_count(path, sql)
        info['gpu_kernels'] = '7'
        path.write_text(json.dumps(profile))
        assert wave.launch_count(path, sql) == 7
        with pytest.raises(ValueError, match='mismatch'):
            wave.launch_count(path, 'SELECT 2')


def test_worker_evidence():
    assert wave.host_rows({'support_message': 'native [host_scalar_rows=45]'})
    assert not wave.host_rows({'host_scalar_rows': 0})
    for trigger, cases in wave.CASES.items():
        rows = [dict(name=name, passed=True, native_delta=1, fallback_delta=0, gpu_kernels=2)
                for name in cases]
        data = dict(trigger_id=trigger, queries=rows)
        assert wave.valid_worker(trigger, data)
        assert not wave.valid_worker(trigger, dict(data, queries=rows[1:]))
        assert not wave.valid_worker(trigger, dict(data, queries=rows + rows[:1]))
        for change in [dict(native_delta=0), dict(fallback_delta=1), dict(gpu_kernels=0),
                       dict(gpu_kernels=True), dict(passed=False)]:
            assert not wave.valid_worker(trigger, dict(data, queries=[dict(rows[0], **change), *rows[1:]]))
