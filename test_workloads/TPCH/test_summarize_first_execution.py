import json

import pytest

from .summarize_first_execution import summarize


def test_position_pairing(tmp_path):
    evidence = dict.fromkeys(('lex_dictionary_cache_builds', 'lex_dictionary_cache_hits',
        'lex_dictionary_cache_resident_bytes', 'column_page_cache_builds', 'column_page_cache_hits',
        'column_page_cache_resident_bytes', 'stage_scan_cache_hit', 'stage_scan_cache_bytes',
        'joined_result_cache_hit', 'joined_result_cache_bytes', 'aggregate_batch_cache_hit',
        'aggregate_batch_cache_bytes', 'cuda_graph_captured', 'cuda_graph_hit', 'cuda_graph_replay_count'), 0)
    evidence.update(lex_dictionary_cache_policy='off', column_page_cache_policy='off', cuda_graph_policy='off')
    def sample(name, leader, n, d):
        path = tmp_path / name
        path.write_text(json.dumps(dict(
            residency_policy='strict_first_execution', runs=1, warmups=0, first_execution_leader=leader,
            oracle_timing='after_measurement', database_access='read_only', first_execution_cache_evidence=evidence,
            database='db', device='cuda:0', rows=100, native_mode='gpu', duckdb_baseline='cpu',
            duckdb_memory_limit='6GB', observed_native_duckdb_threads=8, observed_duckdb_baseline_threads=8,
            observed_oracle_duckdb_threads=8, results=[dict(qid=1, sql='select x', oracle_status='PASS',
            native_ms=n, duckdb_ms=d, native=dict(selected_engine='tqex', cpu_fallback_executions=0,
            native_physical_children=0))])))
        return path
    pair1 = sample('a', 'native', 90, 40), sample('b', 'duckdb', 30, 100)
    pair2 = sample('c', 'native', 110, 44), sample('d', 'duckdb', 34, 105)
    first, second = summarize([pair1, pair2])
    assert (first['native_ms'], first['duckdb_ms'], first['wins'], first['pairs']) == (100, 102.5, 1, 2)
    assert (second['native_ms'], second['duckdb_ms'], second['wins']) == (32, 42, 2)
    with pytest.raises(ValueError, match='duplicate'):
        summarize([pair1, pair1])
    with pytest.raises(ValueError, match='invalid strict'):
        summarize([pair1[::-1]])
    evidence['column_page_cache_hits'] = 1
    with pytest.raises(ValueError, match='column_page_cache_hits'):
        summarize([(sample('e', 'native', 90, 40), pair1[1])])
