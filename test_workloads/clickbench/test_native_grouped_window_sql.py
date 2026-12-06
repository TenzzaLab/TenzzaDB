import os

import duckdb
import pytest
import tqex


@pytest.mark.parametrize('mode', ['tqex-gpu', 'tqex-hybrid'])
@pytest.mark.parametrize('rows', [40, 40003])
def test_shared_window_preserves_null_min_max_and_zero_distinct(tmp_path, mode, rows):
    device = os.environ.get('TQEX_TEST_DUCKDB_NATIVE_DEVICE', 'cpu')
    if not device.startswith('cuda:'):
        pytest.skip('requires CUDA')
    database = tmp_path / 'window.duckdb'
    setup = duckdb.connect(str(database), config={'threads': 8})
    setup.execute("CREATE TABLE events AS SELECT "
                  "CASE WHEN i%11=0 THEN NULL ELSE CAST(i%7 AS VARCHAR) END AS k, "
                  "CASE WHEN i%7=3 THEN NULL ELSE '雪-' || CAST(i%3 AS VARCHAR) END AS url, "
                  f"CASE WHEN i%7=2 THEN NULL ELSE i%5 END AS v FROM range({rows}) t(i)")
    queries = ["SELECT k,MIN(url),MAX(v),COUNT(*),COUNT(DISTINCT v) AS n FROM events "
               "GROUP BY k ORDER BY n ASC LIMIT 20",
               "SELECT k,MIN(url),MAX(v),COUNT(*),COUNT(DISTINCT v) AS n FROM events "
               "WHERE k <> '4' GROUP BY k ORDER BY n ASC LIMIT 20"]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index in [0, 1, 0]:
            for _ in range(3):
                actual = target.execute(queries[index]).fetchall()
                assert sorted(actual, key=repr) == sorted(expected[index], key=repr)
                assert [row[-1] for row in actual] == sorted(row[-1] for row in actual)
            status = target.status()
            assert status['aggregate_batch_cache_hit']
            assert status['selected_engine'] == 'tqex'
            assert status['native_physical_children'] == 0
            assert status['cpu_fallback_executions'] == 0
            if rows == 40:
                assert status['cuda_graph_hit']
                assert status['cuda_graph_reason'] == 'SMALL_GROUPED_WINDOW_REPLAY'
            else:
                assert not status['cuda_graph_hit']
        if rows == 40:
            target.execute("SET tqex_cuda_graph='off'")
            actual = target.execute(queries[0]).fetchall()
            assert sorted(actual, key=repr) == sorted(expected[0], key=repr)
            assert not target.status()['cuda_graph_hit']
            target.execute("SET tqex_cuda_graph='auto'")
            actual = target.execute(queries[0]).fetchall()
            assert sorted(actual, key=repr) == sorted(expected[0], key=repr)
            assert target.status()['cuda_graph_hit']
    finally:
        target.close()
