"""Raw ungrouped MIN/MAX/COUNT/SUM/AVG SQL, types and pristine Graph admission.

SQL status proves capture/replay, not which reduction kernel ran. Actual
all-valid/aminmax facts are asserted separately by native C API metrics tests.
"""

import json
import os
from pathlib import Path

import duckdb
import pytest
import tqex


GRAPH_REASON = "PREPARED_UNGROUPED_AGGREGATE_REPLAY"
COLUMNS = ("i32", "i32_alt", "i64", "i64_alt", "day", "day_alt", "stamp", "stamp_alt")


def _create_database(path):
    setup = duckdb.connect(str(path), config={"threads": 4})
    setup.execute(
        "CREATE TABLE all_valid AS SELECT r AS row_no, "
        "CASE r%4 WHEN 0 THEN '-2147483648'::INTEGER WHEN 1 THEN '2147483647'::INTEGER "
        "WHEN 2 THEN -1 ELSE 0 END AS i32, "
        "CAST((r%4)*2-2 AS INTEGER) AS i32_alt, "
        "CASE r%4 WHEN 0 THEN '-9223372036854775808'::BIGINT "
        "WHEN 1 THEN '9223372036854775807'::BIGINT WHEN 2 THEN -1::BIGINT ELSE 0::BIGINT END AS i64, "
        "CAST((r%4)*2-2 AS BIGINT) AS i64_alt, "
        "CASE r%4 WHEN 0 THEN DATE '-infinity' WHEN 1 THEN DATE 'infinity' "
        "WHEN 2 THEN DATE '0001-01-01' ELSE DATE '9999-12-31' END AS day, "
        "DATE '1969-12-31' + CAST(r%11 AS INTEGER) AS day_alt, "
        "CASE r%4 WHEN 0 THEN TIMESTAMP '-infinity' WHEN 1 THEN TIMESTAMP 'infinity' "
        "WHEN 2 THEN TIMESTAMP '0001-01-01 00:00:00.000001' "
        "ELSE TIMESTAMP '9999-12-31 23:59:59.999999' END AS stamp, "
        "make_timestamp(-60000001 + (r%127)*1000001) AS stamp_alt "
        "FROM range(256) input(r)"
    )
    nullable_projection = ", ".join(
        f"CASE WHEN row_no%{index + 3}=0 THEN NULL ELSE {column} END AS {column}"
        for index, column in enumerate(COLUMNS))
    setup.execute(f"CREATE TABLE nullable AS SELECT {nullable_projection} FROM all_valid")
    setup.execute("CREATE TABLE all_nulls AS SELECT " + ",".join(COLUMNS) + " FROM all_valid LIMIT 64")
    # Start from actual raw columns and replace values. Their conservative
    # statistics must not be used by the test as proof of actual validity.
    setup.execute("UPDATE all_nulls SET " + ",".join(f"{column}=NULL" for column in COLUMNS))
    setup.execute("CREATE TABLE empty_input AS SELECT " + ",".join(COLUMNS) + " FROM all_valid LIMIT 0")
    return setup


def _device():
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:"):
        pytest.skip("requires real CUDA prepared ungrouped aggregation")
    return device


def _check_native(status):
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0


def _queries(table):
    result = [f"SELECT MIN(i32) AS lo FROM {table}", f"SELECT MAX(i64) AS hi FROM {table}"]
    for column in ("i32", "i64", "day", "stamp"):
        result.append(f"SELECT MIN({column}) AS lo, MAX({column}) AS hi, "
                      f"COUNT({column}) AS present, COUNT(*) AS n FROM {table}")
    result.append(f"SELECT COUNT(*) AS n, MAX(stamp) AS hi, MIN(i32) AS lo, "
                  f"MAX(stamp) AS hi_again, COUNT(i32) AS present, MIN(i32) AS lo_again FROM {table}")
    # Eight distinct raw sources, two distinct aggregate kinds each: exactly
    # 16 aggregate specifications, not just 16 repeated output columns.
    sixteen = [f"{kind}({column}) AS {kind.lower()}_{column}"
               for column in COLUMNS for kind in ("MIN", "MAX")]
    result.append("SELECT " + ",".join(sixteen) + f" FROM {table}")
    return result


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("table", ["all_valid", "nullable", "all_nulls", "empty_input"])
def test_prepared_ungrouped_raw_types_nulls_arity_and_projection(tmp_path, mode, table):
    device = _device()
    database = tmp_path / "ungrouped-raw.duckdb"
    setup = _create_database(database)
    queries = _queries(table)
    expected, expected_types = [], []
    for query in queries:
        cursor = setup.execute(query)
        expected_types.append([str(column[1]) for column in cursor.description])
        expected.append(cursor.fetchall())
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device,
                          require_native=True, cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index, query in enumerate(queries):
            for _ in range(5):
                cursor = target.execute(query)
                assert cursor.fetchall() == expected[index]
                # DATE/TIMESTAMP and integer widths must survive carrier
                # restoration; matching Python values alone is insufficient.
                assert [str(column[1]) for column in cursor.description] == expected_types[index]
                status = target.status()
                _check_native(status)
            if table != "empty_input":
                detail = json.dumps({"query_index": index, "query": query, "status": status}, default=str)
                assert status["aggregate_batch_cache_hit"], detail
                assert status["cuda_graph_captured"] and status["cuda_graph_hit"], detail
                assert status["cuda_graph_reason"] == GRAPH_REASON, detail
                assert status["cuda_graph_replay_count"] > 0
            elif status["cuda_graph_hit"]:
                # Empty SQL can be lowered without a resident batch, or
                # capture can decline. Either native path must return NULL/0.
                assert status["cuda_graph_reason"] == GRAPH_REASON
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("table", ["all_valid", "nullable", "all_nulls", "empty_input"])
def test_prepared_ungrouped_raw_sum_avg_and_q3_q4_shapes(tmp_path, mode, table):
    device = _device()
    database = tmp_path / "ungrouped-additive.duckdb"
    setup = _create_database(database)
    queries = [
        # The former noneligible cases now explicitly require v2 Graph replay.
        f"SELECT SUM(i32_alt) FROM {table}",
        f"SELECT AVG(i32_alt) FROM {table}",
        f"SELECT MIN(i32_alt), SUM(i32_alt), COUNT(*) FROM {table}",
        f"SELECT MAX(i64_alt), AVG(i32_alt), COUNT(*) FROM {table}",
        # Q3/Q4 raw shapes, without query-ID recognition or special pipelines.
        f"SELECT SUM(i32_alt), COUNT(*), AVG(i32) FROM {table}",
        f"SELECT AVG(i64_alt) FROM {table}",
        f"SELECT AVG(i32_alt), SUM(i64_alt), AVG(i32_alt), COUNT(i32_alt), "
        f"SUM(i32_alt), COUNT(*) FROM {table}",
        f"SELECT SUM(i64_alt + 1), SUM(2 + i64_alt), SUM(i64_alt - 3), SUM(i64_alt) FROM {table}",
        "SELECT " + ",".join(f"SUM(i64_alt + {offset})" for offset in range(1, 21)) +
        f" FROM {table}",
    ]
    expected, types = [], []
    for query in queries:
        cursor = setup.execute(query)
        types.append([str(column[1]) for column in cursor.description])
        expected.append(cursor.fetchall())
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device,
                          require_native=True, cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index in list(range(len(queries))) + [0, 5]:
            for iteration in range(5):
                cursor = target.execute(queries[index])
                actual = cursor.fetchall()
                actual_types = [str(column[1]) for column in cursor.description]
                status = target.status()
                detail = json.dumps({"query_index": index, "query": queries[index], "iteration": iteration,
                                     "actual": actual, "expected": expected[index], "status": status}, default=str)
                assert actual == expected[index], detail
                assert actual_types == types[index], detail
                _check_native(status)
            if table != "empty_input":
                assert status["aggregate_batch_cache_hit"], detail
                assert status["cuda_graph_captured"] and status["cuda_graph_hit"], detail
                assert status["cuda_graph_reason"] == GRAPH_REASON, detail
                assert status["cuda_graph_replay_count"] > 0, detail
        if table != "empty_input":
            target.execute("SET tqex_cuda_graph='off'")
            assert target.execute(queries[0]).fetchall() == expected[0]
            assert not target.status()["cuda_graph_hit"]
            _check_native(target.status())
            target.execute("SET tqex_cuda_graph='auto'")
            for _ in range(5):
                assert target.execute(queries[0]).fetchall() == expected[0]
                _check_native(target.status())
            assert target.status()["cuda_graph_reason"] == GRAPH_REASON
            assert target.status()["cuda_graph_hit"]
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_ungrouped_bound_smallint_avg_and_wide_sum(tmp_path, mode):
    device = _device()
    database = tmp_path / "ungrouped-bound-types.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE input AS SELECT "
        "CAST(r%17-8 AS TINYINT) AS tiny, CAST(r%31-15 AS SMALLINT) AS small, "
        "CAST(r%43-21 AS INTEGER) AS integer_value, "
        "CASE WHEN r%2=0 THEN 1152921504606846976::BIGINT ELSE NULL::BIGINT END AS wide "
        "FROM range(256) rows(r)")
    queries = [
        "SELECT SUM(tiny), AVG(small), COUNT(*), AVG(integer_value) FROM input",
        "SELECT SUM(wide), AVG(wide), COUNT(wide), COUNT(*) FROM input",
        "SELECT AVG(small), MIN(small), MAX(small), SUM(small) FROM input",
        "SELECT AVG(integer_value), SUM(integer_value), SUM(tiny) FROM input",
        "SELECT SUM(CAST(tiny AS BIGINT)), SUM(CAST(small AS INTEGER)), "
        "SUM(CAST(integer_value AS BIGINT)) FROM input",
    ]
    expected, types = [], []
    for query in queries:
        cursor = setup.execute(query)
        types.append([str(column[1]) for column in cursor.description])
        expected.append(cursor.fetchall())
    assert expected[1][0][0] > (1 << 63) - 1
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device,
                          require_native=True, cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index, query in enumerate(queries):
            for iteration in range(5):
                cursor = target.execute(query)
                actual = cursor.fetchall()
                actual_types = [str(column[1]) for column in cursor.description]
                status = target.status()
                detail = json.dumps({"query_index": index, "query": query, "iteration": iteration,
                                     "actual": actual, "expected": expected[index], "status": status}, default=str)
                assert actual == expected[index], detail
                assert actual_types == types[index], detail
                _check_native(status)
            assert status["aggregate_batch_cache_hit"], detail
            assert status["cuda_graph_captured"] and status["cuda_graph_hit"], detail
            assert status["cuda_graph_reason"] == GRAPH_REASON, detail
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
@pytest.mark.parametrize("table", ["all_valid", "nullable", "all_nulls", "empty_input"])
def test_prepared_ungrouped_count_distinct_replay(tmp_path, mode, table):
    """Ungrouped COUNT(DISTINCT) resolves once at prepare and must replay.

    The reduction has a data-dependent output shape, so it can never live in a
    captured replay body. The pristine whole-table program freezes the input and
    stores the count, which is what makes the counted value exact across replays.
    """
    device = _device()
    database = tmp_path / "ungrouped-distinct.duckdb"
    setup = _create_database(database)
    queries = [
        f"SELECT COUNT(DISTINCT i32) FROM {table}",
        f"SELECT COUNT(DISTINCT i64_alt) FROM {table}",
        f"SELECT COUNT(DISTINCT day_alt) FROM {table}",
        f"SELECT COUNT(DISTINCT stamp_alt) FROM {table}",
        f"SELECT COUNT(DISTINCT i32), COUNT(DISTINCT i64_alt) FROM {table}",
    ]
    expected, types = [], []
    for query in queries:
        cursor = setup.execute(query)
        types.append([str(column[1]) for column in cursor.description])
        expected.append(cursor.fetchall())
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device,
                          require_native=True, cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index, query in enumerate(queries):
            for iteration in range(5):
                cursor = target.execute(query)
                actual = cursor.fetchall()
                actual_types = [str(column[1]) for column in cursor.description]
                status = target.status()
                detail = json.dumps({"query_index": index, "query": query, "iteration": iteration,
                                     "table": table, "actual": actual, "expected": expected[index],
                                     "status": status}, default=str)
                assert actual == expected[index], detail
                assert actual_types == types[index], detail
                _check_native(status)
            if table != "empty_input":
                assert status["aggregate_batch_cache_hit"], detail
                assert status["cuda_graph_captured"] and status["cuda_graph_hit"], detail
                assert status["cuda_graph_reason"] == GRAPH_REASON, detail
                assert status["cuda_graph_replay_count"] > 0, detail
            elif status["cuda_graph_hit"]:
                assert status["cuda_graph_reason"] == GRAPH_REASON
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_ungrouped_distinct_with_additive_or_varchar_stays_general(tmp_path, mode):
    """The new distinct lane must not absorb additive mixes or string DISTINCT."""
    device = _device()
    database = tmp_path / "ungrouped-distinct-declined.duckdb"
    setup = duckdb.connect(str(database), config={"threads": 4})
    setup.execute(
        "CREATE TABLE input AS SELECT r AS i32, (r%7)::BIGINT AS i64, "
        "('s'||(r%5))::VARCHAR AS label, CASE WHEN r%3=0 THEN NULL ELSE r%7 END AS nullable "
        "FROM range(256) rows(r)")
    queries = [
        "SELECT COUNT(DISTINCT i32), SUM(i32) FROM input",
        "SELECT COUNT(DISTINCT i32), AVG(i64) FROM input",
        "SELECT COUNT(DISTINCT label) FROM input",
        "SELECT COUNT(DISTINCT i32), COUNT(DISTINCT label) FROM input",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device,
                          require_native=True, cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index, query in enumerate(queries):
            for iteration in range(4):
                actual = target.execute(query).fetchall()
                status = target.status()
                detail = json.dumps({"query_index": index, "query": query, "iteration": iteration,
                                     "actual": actual, "expected": expected[index],
                                     "status": status}, default=str)
                assert actual == expected[index], detail
                _check_native(status)
                assert status["cuda_graph_reason"] != GRAPH_REASON, detail
    finally:
        target.close()


def test_sum_raw_widening_lowering_preserves_avg_and_rejects_unsafe_casts():
    source = (Path(__file__).resolve().parents[2] / "duckdb_extension/src/tqex/native_plan.cpp").read_text()
    resolver = source.split("const Expression *TryResolveRawSignedColumnInput", 1)[1].split(
        "NativePlanCandidate LowerUngroupedAggregateScan", 1)[0]
    assert "cast.try_cast || !from || !to || from > to" in resolver
    assert "ExpressionClass::BOUND_COLUMN_REF" in resolver
    assert "column.binding.table_index != get.table_index" in resolver
    assert "current->return_type != NativeScanColumnType" in resolver
    assert "case LogicalTypeId::DECIMAL" not in resolver
    lowerer = source.split("NativePlanCandidate LowerUngroupedAggregateScan", 1)[1]
    call_prefix = lowerer.split("const auto *raw_sum_input =", 1)[0]
    assert call_prefix.rstrip().endswith(
        "if (spec.backend_spec.kind == TQEX_AGGREGATE_KIND_SUM && spec.result_type == LogicalType::HUGEINT) {")
    assert "TryResolveRawSignedAffineSumInput" in source
    assert "TQEX_AGGREGATE_KIND_COUNT_VALUE" in source
    assert "ungrouped_affine_outputs" in source



@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_prepared_ungrouped_off_auto_and_changed_output_shape(tmp_path, mode):
    device = _device()
    database = tmp_path / "ungrouped-policy.duckdb"
    setup = _create_database(database)
    queries = [
        "SELECT MIN(i32), MAX(i32), COUNT(i32), COUNT(*) FROM all_valid",
        "SELECT COUNT(*), MAX(stamp_alt), MIN(day_alt), MAX(stamp_alt) FROM all_valid",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device,
                          require_native=True, cpu_threads=4, memory_limit="6GB")
    try:
        for index in (0, 1, 0):
            target.execute("SET tqex_cuda_graph='auto'")
            for _ in range(5):
                assert target.execute(queries[index]).fetchall() == expected[index]
                _check_native(target.status())
            assert target.status()["cuda_graph_hit"]
            assert target.status()["cuda_graph_reason"] == GRAPH_REASON
            target.execute("SET tqex_cuda_graph='off'")
            for _ in range(3):
                assert target.execute(queries[index]).fetchall() == expected[index]
                _check_native(target.status())
                assert not target.status()["cuda_graph_hit"]
            target.execute("SET tqex_cuda_graph='auto'")
            for _ in range(5):
                assert target.execute(queries[index]).fetchall() == expected[index]
                _check_native(target.status())
            assert target.status()["cuda_graph_hit"]
            assert target.status()["cuda_graph_reason"] == GRAPH_REASON
    finally:
        target.close()


@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_noneligible_ungrouped_shapes_keep_old_native_paths(tmp_path, mode):
    device = _device()
    database = tmp_path / "ungrouped-old-paths.duckdb"
    setup = _create_database(database)
    queries = [
        "SELECT COUNT(*) FROM all_valid",
        "SELECT COUNT(i32), COUNT(stamp), COUNT(*) FROM all_valid",
        "SELECT AVG(i32_alt + 1) FROM all_valid",
        "SELECT MIN(i32_alt), SUM(i32_alt), COUNT(*) FROM all_valid WHERE i32_alt >= 0",
        "SELECT MAX(i64_alt), AVG(i32_alt), COUNT(*) FROM all_valid WHERE i32_alt >= 0",
        "SELECT MIN(i32_alt), MAX(i32_alt), COUNT(*) FROM all_valid WHERE i32_alt >= 0",
        "SELECT MIN(stamp_alt), MAX(stamp_alt), COUNT(stamp_alt) FROM all_valid WHERE i32_alt = 2",
    ]
    expected = [setup.execute(query).fetchall() for query in queries]
    setup.close()
    target = tqex.connect(database, read_only=True, mode=mode, device=device,
                          require_native=True, cpu_threads=4, memory_limit="6GB")
    try:
        target.execute("SET tqex_cuda_graph='auto'")
        for index, query in enumerate(queries):
            for _ in range(4):
                assert target.execute(query).fetchall() == expected[index]
                status = target.status()
                _check_native(status)
                # A filter Graph may legitimately run; it must not be labeled
                # as the new pristine-only whole-aggregate Graph.
                assert status["cuda_graph_reason"] != GRAPH_REASON
            if index == 0:
                assert expected[index] == [(256,)]
                assert status["native_scan_time_ns"] == 0
                assert status["native_append_time_ns"] == 0
    finally:
        target.close()
