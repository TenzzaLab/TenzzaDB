"""Lossless temporal wire adaptation for the pinned Python engine.

The legacy DATE carrier is YYYYMMDD. Its string timestamp minute bucket is
YYYYMMDDHHMM (see the pinned tensor_string.fixed_timestamp_minute_bucket).
Use output types, never query IDs or schema names, to decode those carriers.
This changes comparison representation only; it never changes measured query
execution, non-temporal values, aggregation values or result membership.
"""
from datetime import date, datetime


def normalize_temporal_rows(rows, description, oracle_rows=()):
    kinds = []
    for index, column in enumerate(description):
        kind = str(column[1]).upper()
        if column[1] is None:
            # Test/adapter descriptions without types can use the actual
            # oracle Python type; never infer from a column's spelling.
            for row in oracle_rows:
                if row[index] is not None:
                    if type(row[index]) is date:
                        kind = 'DATE'
                    elif type(row[index]) is datetime:
                        kind = 'TIMESTAMP'
                    break
        kinds.append(kind)
    result = []
    for row in rows:
        values = list(row)
        for index, kind in enumerate(kinds):
            value = values[index]
            if type(value) is not int:
                continue
            if kind == 'DATE':
                if not 10_000_000 <= value <= 99_999_999:
                    raise ValueError(f'legacy DATE encoding is invalid: {value}')
                try:
                    values[index] = datetime.strptime(str(value), '%Y%m%d').date()
                except ValueError as error:
                    raise ValueError(f'legacy DATE encoding is invalid: {value}') from error
            elif kind in ('TIMESTAMP', 'DATETIME') and 100_000_000_000 <= value <= 999_999_999_999:
                try:
                    values[index] = datetime.strptime(str(value), '%Y%m%d%H%M')
                except ValueError as error:
                    raise ValueError(f'legacy minute encoding is invalid: {value}') from error
        result.append(tuple(values))
    return result
