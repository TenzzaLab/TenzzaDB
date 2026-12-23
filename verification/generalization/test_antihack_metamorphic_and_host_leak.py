"""Live device checks. CPU test collection never imports the extension or probes hardware."""

from contextlib import closing
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import duckdb
import pytest

from verification.generalization.host_leak import (
    CONTROL, assert_hot_ratio, assert_native, mutations, populate, rewrite_cases, scalar_cases,
)


@pytest.fixture(scope='module')
def sessions(tmp_path_factory):
    """Use separate databases so the reference never shares an optimizer hook."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
    try:
        import tenzza
    finally:
        sys.path.pop(0)
    from verification.core.gpu_probe import detect_gpu_device

    device = detect_gpu_device()
    if device is None:
        pytest.skip('native GPU required')
    assert os.getenv('TENZZA_DISABLE_SPECIALIZATIONS', '0') in ('', '0'), 'default arm disabled'
    path = str(tmp_path_factory.mktemp('scalar') / 'fixture.duckdb')
    setup, queries = mutations()
    with closing(duckdb.connect(config={"threads": "2"})) as cpu:
        with closing(duckdb.connect(path, config={"threads": "2"})) as writer:
            for con in (cpu, writer):
                populate(con)
                for statement in setup:
                    con.execute(statement)
        with closing(tenzza.connect(path, mode='gpu', device=device, read_only=True,
                                    cpu_threads=2)) as gpu:
            yield cpu, gpu, queries


def measure(gpu, sql, expected, *, sentinel=True, calibration=False):
    """Bracket exactly one materialized query, excluding status reads from latency."""
    before = dict((tenzza := sys.modules['tenzza']).status(gpu))
    start = perf_counter_ns()
    actual = gpu.execute(sql).fetchall()
    elapsed = perf_counter_ns() - start
    assert_native(before, dict(tenzza.status(gpu)), sentinel=sentinel, calibration=calibration)
    assert len(actual) == len(expected) > 0
    for index, (row, reference) in enumerate(zip(actual, expected)):
        assert len(row) == len(reference)
        for value, target in zip(row, reference):
            if not sentinel and isinstance(target, float):
                assert value == pytest.approx(target, rel=1e-10, abs=1e-12), (index, row, sql)
            else:
                assert value == target, (index, row, reference, sql)
    return elapsed


@pytest.fixture(scope='module')
def calibrated(sessions):
    """A missing host suffix means zero only if a known host leaf is observable."""
    cpu, gpu, _ = sessions
    measure(gpu, CONTROL, cpu.execute(CONTROL).fetchall(), calibration=True)
    return sessions


def check_pair(sessions, sql, *, sentinel):
    """Compare each mode against the same reference and restore the default."""
    cpu, gpu, _ = sessions
    expected = cpu.execute(sql).fetchall()
    try:
        for disabled in ('false', 'true'):
            gpu.execute(f'SET tenzza_disable_specializations = {disabled}')
            measure(gpu, sql, expected, sentinel=sentinel)
    finally:
        gpu.execute('SET tenzza_disable_specializations = false')


@pytest.mark.parametrize('sql', list(scalar_cases().values()), ids=list(scalar_cases()))
def test_scalar_pair(calibrated, sql):
    check_pair(calibrated, sql, sentinel=True)


@pytest.mark.parametrize('sql', list(rewrite_cases().values()), ids=list(rewrite_cases()))
def test_rewrite_pair(sessions, sql):
    check_pair(sessions, sql, sentinel=False)


def test_rename_and_constant_perturbation(calibrated):
    cpu, gpu, queries = calibrated
    expected = cpu.execute(queries[0]).fetchall()
    samples = [[] for _ in queries]
    for sql in queries:
        assert cpu.execute(sql).fetchall() == expected
        measure(gpu, sql, expected)
    for turn in range(5):
        for offset in range(len(queries)):
            index = (turn + offset) % len(queries)
            samples[index].append(measure(gpu, queries[index], expected))
    assert_hot_ratio(samples)
