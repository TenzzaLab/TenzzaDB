"""Exact producer-backed minute keys mixed with original integer/string keys."""

import os
from pathlib import Path

import duckdb
import pytest
import tqex


def _check_rows(actual, reference, metric_column, descending, offset, limit):
    def key(row):
        return tuple(value for index, value in enumerate(row) if index != metric_column)
    expected = {key(row): row[metric_column] for row in reference}
    assert len(actual) == min(limit, max(0, len(expected) - offset))
    assert len({key(row) for row in actual}) == len(actual)
    assert all(expected[key(row)] == row[metric_column] for row in actual)
    assert [row[metric_column] for row in actual] == sorted(
        expected.values(), reverse=descending)[offset:offset + limit]


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_minute_mixed_keys_predicates_projection_and_raw_source_switch(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA minute-key preparation")
    database = tmp_path / "minute-multikey.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute(
        "CREATE TABLE events AS SELECT *, event_time + INTERVAL '1 hour' AS other_time FROM (SELECT "
        "CASE WHEN i%23=0 THEN NULL WHEN i%3=0 THEN '-9223372036854775808'::BIGINT "
        "WHEN i%3=1 THEN '9223372036854775807'::BIGINT ELSE i%7 END AS user_id, "
        "CASE WHEN i%29=0 THEN NULL WHEN i%31=0 THEN TIMESTAMP 'infinity' "
        "WHEN i%37=0 THEN TIMESTAMP '-infinity' "
        "ELSE make_timestamp(-120000001 + (i%7200)*1000000) END AS event_time, "
        "CASE WHEN i%19=0 THEN NULL WHEN i%11=0 THEN '' WHEN i%17=0 THEN 'a'||chr(0)||'b' "
        "ELSE '雪-é-'||CAST(i%13 AS VARCHAR) END AS phrase, "
        "(i%2)::INTEGER AS flag, (i%2)::INTEGER AS flag_copy FROM range(4097) t(i))"
    )
    cases = []
    for source, predicate, count_first, descending, offset in (
        ("event_time", "", False, True, 3),
        ("event_time", "WHERE flag=0", True, False, 2),
        ("other_time", "", False, True, 3),
        ("other_time", "WHERE flag=1 AND phrase <> ''", False, False, 1),
        ("event_time", "WHERE flag=0 AND flag_copy=1", True, True, 0),
    ):
        projection = (f"COUNT(*) AS n, phrase, extract(minute FROM {source}) AS m, user_id"
                      if count_first else
                      f"user_id, extract(minute FROM {source}) AS m, phrase, COUNT(*) AS n")
        base = f"SELECT {projection} FROM events {predicate} GROUP BY user_id,m,phrase"
        reference = setup.execute(base).fetchall()
        sql = base + f" ORDER BY n {'DESC' if descending else 'ASC'} LIMIT 17 OFFSET {offset}"
        cases.append((sql, reference, 0 if count_first else 3, descending, offset, 17))
    # Shifting by a whole hour changes original source identity but not the
    # effective minute groups. Provenance must still be checked, not inferred
    # from equality of those derived values.
    assert set(cases[0][1]) == set(cases[2][1])
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True)
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index in (0, 1, 2, 3, 4, 0):
            sql, reference, metric_column, descending, offset, limit = cases[index]
            for _ in range(5):
                actual = target.execute(sql).fetchall()
                _check_rows(actual, reference, metric_column, descending, offset, limit)
                status = target.status()
                assert status["native_physical_children"] == 0
                assert status["cpu_fallback_executions"] == 0
            assert status["aggregate_batch_cache_hit"]
            assert status["cuda_graph_hit"]
            assert status["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        # OFF cannot discard the raw dictionary sidecars needed when AUTO is
        # enabled again; input eligibility is independent of Graph policy.
        target.execute("SET tqex_cuda_graph='off'")
        sql, reference, metric_column, descending, offset, limit = cases[1]
        for _ in range(3):
            _check_rows(target.execute(sql).fetchall(), reference, metric_column, descending, offset, limit)
            assert not target.status()["cuda_graph_hit"]
        target.execute("SET tqex_cuda_graph='auto'")
        for iteration in range(5):
            _check_rows(target.execute(sql).fetchall(), reference, metric_column, descending, offset, limit)
            if iteration == 0:
                assert target.status()["aggregate_batch_cache_hit"]
                assert target.status()["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        assert target.status()["cuda_graph_hit"]
        assert target.status()["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_minute_two_numeric_keys_merge_infinity_with_null(tmp_path, mode):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA minute-key preparation")
    database = tmp_path / "minute-specials.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 8})
    setup.execute("CREATE TABLE events(user_id INTEGER, event_time TIMESTAMP)")
    setup.execute("INSERT INTO events VALUES (1, TIMESTAMP 'infinity'), (1, TIMESTAMP '-infinity'), "
                  "(1,NULL), (1,TIMESTAMP '1969-12-31 23:59:59.999999'), "
                  "(1,TIMESTAMP '1970-01-01 00:59:00'), (2,TIMESTAMP '1970-01-01 00:00:00')")
    query = ("SELECT user_id, extract(minute FROM event_time) AS m, COUNT(*) AS n FROM events "
             "GROUP BY user_id,m ORDER BY n DESC LIMIT 10")
    expected = setup.execute(query).fetchall()
    assert expected == [(1, None, 3), (1, 59, 2), (2, 0, 1)]
    setup.close()
    target = tqex.connect(database, mode=mode, device=device, read_only=True, require_native=True)
    try:
        for _ in range(5):
            assert target.execute(query).fetchall() == expected
            assert target.status()["native_physical_children"] == 0
            assert target.status()["cpu_fallback_executions"] == 0
        assert target.status()["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
        paged = query.replace("LIMIT 10", "LIMIT 2 OFFSET 1")
        for _ in range(5):
            assert target.execute(paged).fetchall() == expected[1:3]
        assert target.status()["cuda_graph_reason"] == "PREPARED_MULTI_COUNT_WINDOW_REPLAY"
    finally:
        target.close()


def test_minute_shape_has_fixed_producer_and_policy_independent_input_contract():
    root = Path(__file__).resolve().parents[2]
    header = (root / "duckdb_extension/src/include/tqex/execution/prepared_multi_count_window_sql.hpp").read_text()
    source = (root / "duckdb_extension/src/tqex/execution/prepared_multi_count_window_sql.cpp").read_text()
    assert "bool require_graph_auto = true" in header
    assert "require_graph_auto && plan.cuda_graph_policy != TqexFusionPolicy::AUTO" in source
    assert "plan.expression_instructions.size() != 2" in source
    assert "column.opcode != TQEX_EXPRESSION_OPCODE_COLUMN" in source
    assert "extract.opcode != TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE" in source
    assert "plan.scan->output_types[minute_input].id() != LogicalTypeId::TIMESTAMP" in source
    assert "window.keys[i] = {NumericCast<int32_t>(minute_input)" in source
    assert "source >= plan.scan->output_types.size()" in source
    assert "shape.has_key_transforms ? &shape.key_transforms : nullptr" in source
    assert "program->KeyTransforms() != shape.key_transforms" in source
    assert 'signature += ":key="' in source and '":transform="' in source
    physical = (root / "duckdb_extension/src/tqex/physical_tqex_execution.cpp").read_text()
    assert "plan.expression_program && apply_row_expressions" in physical
    # The minute key owns its producer, so the warm input boundary must skip
    # the row expression whenever the admitted shape asked for that transform.
    # Every prepared window family shares that single boundary.
    warm_input = physical.split("void ReplayPreparedPredicates(", 1)[1].split(
        "\n    }", 1)[0]
    assert "prepared_key_producer = prepared_multi_count_window_enabled &&" in warm_input
    assert "prepared_multi_count_window_shape.has_key_transforms" in warm_input
    assert "!prepared_key_producer" in warm_input
    assert "!prepared_key_producer" in physical
