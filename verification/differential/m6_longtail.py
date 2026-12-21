"""DuckDB oracles for the GPU C ABI. Run through test_m6_longtail_c_api.py."""

from __future__ import annotations

from datetime import datetime
import json

import numpy as np


def run(gpu, suite):
    import duckdb

    with duckdb.connect(config={"threads":"2"}) as connection:
        suite(connection, gpu)


def column(connection, query, params=()):
    return [row[0] for row in connection.execute(query, params).fetchall()]


def json_cases(connection, gpu):
    payloads = ["", "\u96ea\n\t\"\\\U0001f600", 123, -19, 1.25, True, False, None,
                [1, 2], {"nested": "value"}]
    rows = [json.dumps({"a": {"b": [{"c": 0}, [], {"c": value}]}}, separators=(",", ":"))
            for value in payloads] + ['{"a":{"b":[]}}', '{}', None]
    connection.execute("CREATE TABLE docs AS SELECT unnest(?::VARCHAR[]) AS doc", [rows])
    for op, function in enumerate(("json_extract", "json_extract_string", "json_type",
                                   "json_array_length", "json_exists")):
        path = "$.a.b" if op == 3 else "$.a.b[2].c"
        expression = f"{function}(doc, ?)"
        if op == 0:
            expression = f"CAST({expression} AS VARCHAR)"
        expected = column(connection, f"SELECT {expression} FROM docs ORDER BY rowid", [path])
        actual = gpu.json(rows, op, path)
        assert actual == expected, (function, path, actual, expected)
    unicode_rows = ['{"\u96ea":"cold"}', '{}', None]
    expected = column(connection, "SELECT doc ->> ? FROM (SELECT unnest(?::VARCHAR[]) doc)",
                      ["$.\u96ea", unicode_rows])
    assert gpu.json(unicode_rows, 1, "$.\u96ea") == expected
    spaced_rows = [
        '{"a": [ 1 , 2 , "\\u0020x\\/y" ] }',
        '{"a": { "k" : "a\\u0020b" , "n" : 1.25 } }',
    ]
    for op, expr in ((0, "CAST(json_extract(doc, ?) AS VARCHAR)"),
                     (1, "json_extract_string(doc, ?)")):
        exp = column(connection, f"SELECT {expr} FROM (SELECT unnest(?::VARCHAR[]) doc)",
                     ["$.a", spaced_rows])
        assert gpu.json(spaced_rows, op, "$.a") == exp


def micros(text):
    delta = datetime.fromisoformat(text) - datetime(1970, 1, 1)
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def zone_cases(connection, gpu):
    instants = [-1, 0, None] + [micros(text) for text in (
        "2024-03-10 06:59:59.999999", "2024-03-10 07:00:00", "2024-03-11 04:00:00",
        "2024-11-03 05:30:00.123456", "2024-11-03 05:59:59.999999",
        "2024-11-03 06:00:00", "2024-11-03 06:30:00.123456", "2024-11-04 05:00:00",
        "2024-02-29 23:59:59.000001", "2025-01-01 00:00:00",
    )]
    civil = [micros("2024-03-10 02:30:00.123456"), micros("2024-11-03 01:30:00.654321"), None]
    connection.execute("CREATE TABLE times AS SELECT make_timestamptz(unnest(?::BIGINT[])) ts",
                       [instants])
    parts = ("second", "minute", "hour", "day", "week", "month", "quarter", "year", "dow", "doy")
    for zone in ("America/New_York", "Europe/Berlin", "Asia/Kolkata", "Australia/Sydney"):
        connection.execute(f"SET TimeZone = '{zone}'")
        expected = column(connection, "SELECT epoch_us(timezone(?, ts)) FROM times ORDER BY rowid",
                          [zone])
        assert gpu.zone(instants, 0, zone) == expected, zone
        expected = column(connection, "SELECT epoch_us(timezone(?, make_timestamp(wall))) "
                          "FROM (SELECT unnest(?::BIGINT[]) wall)", [zone, civil])
        assert gpu.zone(civil, 1, zone) == expected, zone
        for part, name in enumerate(parts):
            if part < 8:
                expected = column(connection, f"SELECT epoch_us(date_trunc('{name}', ts)) "
                                  "FROM times ORDER BY rowid")
                assert gpu.zone(instants, 2, zone, part) == expected, (zone, "truncate", name)
            expected = column(connection, f"SELECT extract({name} FROM ts) FROM times ORDER BY rowid")
            assert gpu.zone(instants, 3, zone, part) == expected, (zone, "extract", name)
        fmt = "%Y-%m-%d %H:%M:%S"
        expected = column(connection, f"SELECT strftime(ts, '{fmt}') FROM times ORDER BY rowid")
        assert gpu.zone(instants, 4, zone, fmt=fmt) == expected, zone


def compare_scores(actual, expected, context):
    assert len(actual) == len(expected), context
    assert [value is None for value in actual] == [value is None for value in expected], context
    np.testing.assert_allclose([value for value in actual if value is not None],
                               [value for value in expected if value is not None],
                               rtol=3e-5, atol=2e-5, err_msg=str(context))


def vector_cases(connection, gpu):
    rng = np.random.default_rng(631)
    for dim in (64, 131, 384):
        left, right = rng.integers(-5, 6, size=(2, 137, dim)).astype(np.float32)
        query = right[0].tolist()
        left_valid = [idx not in (0, 64, 136) for idx in range(len(left))]
        right_valid = [idx not in (1, 63, 129) for idx in range(len(left))]
        source = gpu.vectors(left, left_valid)
        other = gpu.vectors(right, right_valid)
        connection.execute(f"CREATE OR REPLACE TABLE vectors (idx INTEGER, lhs FLOAT[{dim}], "
                           f"rhs FLOAT[{dim}])")
        connection.executemany("INSERT INTO vectors VALUES (?, ?, ?)", [
            (idx, left[idx].tolist() if left_valid[idx] else None,
             right[idx].tolist() if right_valid[idx] else None) for idx in range(len(left))
        ])
        expressions = ("array_distance(lhs, target)", "pow(array_distance(lhs, target), 2)",
                       "array_cosine_similarity(lhs, target)", "array_cosine_distance(lhs, target)",
                       "array_inner_product(lhs, target)")
        for metric, expression in enumerate(expressions):
            for paired in (False, True):
                target = "rhs" if paired else f"?::FLOAT[{dim}]"
                sql = f"SELECT {expression} FROM (SELECT *, {target} AS target FROM vectors) ORDER BY idx"
                expected = column(connection, sql, [] if paired else [query])
                actual = (gpu.distance(source, metric, other=other) if paired
                          else gpu.distance(source, metric, query))
                compare_scores(actual, expected, (dim, metric, paired))
            direction = "DESC" if metric in (2, 4) else "ASC"
            sql = (f"SELECT idx, {expression} AS score FROM "
                   f"(SELECT *, ?::FLOAT[{dim}] AS target FROM vectors) "
                   f"WHERE idx % 3 <> 1 AND lhs IS NOT NULL ORDER BY score {direction}, idx LIMIT 9")
            expected = connection.execute(sql, [query]).fetchall()
            mask = [idx % 3 != 1 for idx in range(len(left))]
            actual = gpu.topk(source, metric, query, 9, mask)
            assert [hit[0] for hit in actual] == [hit[0] for hit in expected], (dim, metric)
            compare_scores([hit[1] for hit in actual], [hit[1] for hit in expected], (dim, metric))


def ivfpq_cases(connection, gpu):
    """Low-cardinality subspaces make full-probe L2 ranking independently testable."""
    rows = np.zeros((256, 64), np.float32)
    rows[:, 0] = np.arange(len(rows)) % 8
    rows[:, 8] = np.arange(len(rows)) // 8 % 8
    rows[:, 16] = (np.arange(len(rows)) // 64) * 64
    source = gpu.vectors(rows)
    connection.execute("CREATE TABLE points AS SELECT unnest(range(256)) AS idx, "
                       "unnest(?::FLOAT[64][]) AS vec", [rows.tolist()])
    with gpu.index(source) as handle:
        for cluster in (0, 3):
            query = [0.0] * 64
            query[0], query[8], query[16] = 2.125, 5.0625, cluster * 64 + 0.5
            mask = [idx % 3 != 1 and idx % 64 != 42 for idx in range(len(rows))]
            expected = connection.execute(
                "SELECT idx, array_distance(vec, ?::FLOAT[64]) AS score FROM points "
                "WHERE idx % 3 <> 1 AND idx % 64 <> 42 ORDER BY score, idx LIMIT 8", [query]
            ).fetchall()
            actual = gpu.topk(source, 0, query, 8, mask, handle, probes=4)
            assert [hit[0] for hit in actual] == [hit[0] for hit in expected], (actual, expected)
            compare_scores([hit[1] for hit in actual], [hit[1] for hit in expected], cluster)
            sparse = gpu.topk(source, 0, query, 8, mask, handle, probes=1)
            assert [hit[0] for hit in sparse] == [hit[0] for hit in expected]
            compare_scores([hit[1] for hit in sparse], [hit[1] for hit in expected], cluster)
            outside = [idx // 64 != cluster for idx in range(len(rows))]
            assert gpu.topk(source, 0, query, 8, outside, handle, probes=1) == []


SUITES = (json_cases, zone_cases, vector_cases, ivfpq_cases)
