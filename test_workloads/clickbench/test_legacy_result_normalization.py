from datetime import date, datetime

import pytest

from test_workloads.clickbench.legacy_result_normalization import normalize_temporal_rows


@pytest.mark.parametrize('timestamp_type', ['TIMESTAMP', 'DATETIME'])
def test_temporal_carriers_are_decoded_by_type_without_changing_counts(timestamp_type):
    values = [(20130715, 201307151240, 201307151240, None)]
    description = [('a', 'DATE'), ('b', timestamp_type), ('c', 'BIGINT'), ('d', 'DATE')]
    assert normalize_temporal_rows(values, description) == [
        (date(2013, 7, 15), datetime(2013, 7, 15, 12, 40), 201307151240, None)]
    assert values == [(20130715, 201307151240, 201307151240, None)]


@pytest.mark.parametrize('value,kind', [(20130231, 'DATE'), (42, 'DATE'),
                                       (201307152460, 'TIMESTAMP')])
def test_invalid_calendar_values_fail(value, kind):
    with pytest.raises(ValueError, match='invalid'):
        normalize_temporal_rows([(value,)], [('arbitrary', kind)])


def test_other_timestamp_encodings_are_not_guessed():
    rows = [(1373892000, datetime(2013, 7, 15), '2013-07-15')]
    assert normalize_temporal_rows(rows, [('a', 'TIMESTAMP'), ('b', 'TIMESTAMP'),
                                         ('c', 'DATE')]) == rows
