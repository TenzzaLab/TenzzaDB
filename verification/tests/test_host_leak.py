"""CPU-only contract tests for anti-shortcut probes and telemetry evidence."""

from contextlib import closing

import duckdb
import pytest

from verification.generalization.host_leak import (
    CONTROL, assert_hot_ratio, assert_native, mutations, populate, rewrite_cases, scalar_cases,
)

BEFORE = dict(native_query_executions=5, cpu_fallback_executions=2)
AFTER = dict(BEFORE, native_query_executions=6, selected_engine='tenzza', support_message='ok')
LEAK = 'ok [host_scalar_rows=8192 host_projection_rows=0 host_sort_rows=0]'


@pytest.mark.parametrize('change', [
    dict(selected_engine='duckdb'), dict(cpu_fallback_executions=3),
    dict(native_query_executions=5), dict(native_query_executions=7),
    dict(support_message=None), dict(host_scalar_rows=1), dict(support_message=LEAK),
    dict(support_message='host_scalar_rows=0 host_scalar_rows=2'),
    dict(support_message='host_scalar_rows=0x10'), dict(support_message='host_sort_rows=3'),
])
def test_reject_incomplete_or_dirty_evidence(change):
    with pytest.raises(AssertionError):
        assert_native(BEFORE, AFTER | change)


def test_calibration_and_medians():
    assert_native(BEFORE, AFTER)
    assert_native(BEFORE, dict(AFTER, support_message=LEAK), calibration=True)
    with pytest.raises(AssertionError):
        assert_native(BEFORE, AFTER, calibration=True)
    assert_hot_ratio([[1, 1, 99], [4, 4, 4]])
    with pytest.raises(AssertionError):
        assert_hot_ratio([[8, 9, 10], [1, 1, 1]])


def test_cpu_matrix():
    with closing(duckdb.connect(config={"threads": "2"})) as cpu:
        populate(cpu)
        assert cpu.execute(CONTROL).fetchone() == (0, 'v=0')
        assert len(scalar_cases()) == 20
        for name, sql in (scalar_cases() | rewrite_cases()).items():
            rows = cpu.execute(sql).fetchall()
            assert rows and any(row[-1] is not None for row in rows), name
            if name.startswith('MARK'):
                assert {row[1] for row in rows} == {True, False, None}, name
            if name.startswith('agg_'):
                assert len(rows) == int(name.split('_')[1])
            if name.startswith(('SEMI', 'ANTI', 'or_SEMI', 'or_ANTI')):
                assert len(rows) < 8192


@pytest.mark.parametrize('seed', [731, 902])
def test_mutation_equivalence(seed):
    setup, queries = mutations(seed)
    assert (setup, queries) == mutations(seed) != mutations(seed + 1)
    with closing(duckdb.connect(config={"threads": "2"})) as cpu:
        for sql in setup:
            cpu.execute(sql)
        results = [cpu.execute(sql).fetchall() for sql in queries]
        assert len(results[0]) == 31
        assert results[0] == results[1] == results[2]
