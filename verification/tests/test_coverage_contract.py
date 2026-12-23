"""CPU contracts for the coverage map, static checks and snapshot fixtures."""

from contextlib import closing
from pathlib import Path
import re

import duckdb
import pytest

from scripts.ci.check_anti_hack import CONTENT_RULES
from verification.core.obligations import AttemptOutcome
from verification.storage.wide_cases import PROBES, exercise_snapshot, wide_source


def test_roadmap():
    root = Path(__file__).resolve().parents[2]
    text = (root / 'verification/COVERAGE_ROADMAP.md').read_text()
    sections = re.split(r'^## Axis (\d+): ', text, flags=re.M)
    assert sections[1::2] == list('123456')
    for body in sections[2::2]:
        assert re.findall(r'^\*\*(.*?):\*\* .+', body, re.M) == [
            'Baseline', 'Gap', 'Wave 1', 'Wave 2+'
        ]
        paths = re.findall(r'`((?:verification|engine|scripts)/[^`]+)`', body)
        assert paths and all((root / path).is_file() for path in paths)


@pytest.mark.parametrize('counter', ['native_executions', 'cpu_fallback_executions', 'sanitizer_hazards'])
def test_invalid_counter(counter):
    with pytest.raises(ValueError, match='nonnegative'):
        AttemptOutcome('sample', **{counter: -1})


def test_benchmark_checks():
    def matches(line):
        return {rule.name for rule in CONTENT_RULES if rule.pattern.search(line)}

    assert not matches('names.emplace_back("hits");')
    assert 'hits_table_comparison' in matches('if (name == "HiTs")')
    assert 'hits_table_comparison' in matches('if ("hits" != table)')
    assert 'quoted_benchmark_identifier' in matches('lookup("L_SHIPDATE")')
    assert 'benchmark_cardinality_match' in matches("if (rows == 99'997'497ULL)")
    assert not matches('if (rows == 60012150)')


def test_snapshot_truth():
    groups = 107
    with duckdb.connect(config={"threads": "2"}) as writer, closing(writer.cursor()) as reader:
        writer.execute(f'CREATE TABLE wide AS {wide_source(groups)}')
        expected = {}
        phases = []

        def observe(session, changed, phase):
            results = [session.execute(sql.format(src='wide')).fetchall() for sql in PROBES.values()]
            assert expected.setdefault(changed, results) == results, phase
            assert len(results[-1]) == 2 * groups
            phases.append(phase)

        exercise_snapshot(writer, reader, groups, observe)
        assert len(set(phases)) == 10
        assert all(old != new for old, new in zip(expected[False], expected[True]))
