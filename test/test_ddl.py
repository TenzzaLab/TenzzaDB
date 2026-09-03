import pytest

from src.ddl import parse_column_data


@pytest.mark.parametrize('declared_type', ['DECIMAL', 'DECIMAL(18,2)'])
def test_ddl_rejects_decimal_columns(declared_type):
    with pytest.raises(ValueError, match='DECIMAL columns are not supported'):
        parse_column_data(
            f'CREATE TABLE events (id INTEGER, amount {declared_type}, payload JSON)')


def test_parameterized_types_keep_top_level_column_boundaries():
    table, names, types, nullable = parse_column_data(
        'CREATE TABLE events (id INTEGER NOT NULL, label VARCHAR(32), payload JSON)')

    assert table == 'EVENTS'
    assert names == ['ID', 'LABEL', 'PAYLOAD']
    assert types == ['INTEGER', 'STRING-32', 'JSON']
    assert nullable == [False, True, True]
