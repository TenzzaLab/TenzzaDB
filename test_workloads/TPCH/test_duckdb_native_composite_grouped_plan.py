from collections import Counter
from datetime import date
import json
import os
import sys
import unittest
from pathlib import Path

import duckdb
import torch

from test_workloads.TPCH.info.sqls import sqls
from test_workloads.TPCH.verify_clickbench import validate_nondeterministic_result


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTENSION_PATH = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)
LIBTORCH_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
LIBTORCH_PATH = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME
CLICKBENCH_1M_PATH = (
    PROJECT_ROOT
    / "test_workloads"
    / "TPCH"
    / "generate_data"
    / "clickbench-small-1000000.duckdb"
)
PHYSICAL_EXECUTION_SOURCE = (
    PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "physical_tqex_execution.cpp"
)
NATIVE_PLAN_SOURCE = (
    PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
)
NATIVE_BACKEND_SOURCE = (
    PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_aggregate_backend.cpp"
)
COMPOSITE_QUERY_IDS = (12, 15, 18, 31, 32, 33, 41, 42)


class DuckdbNativeCompositeGroupedPlanTests(unittest.TestCase):
    def test_encoded_grouped_topn_uses_selected_only_finalize(self):
        source = PHYSICAL_EXECUTION_SOURCE.read_text(encoding="utf-8")
        search_from = source.index("state.grouped_sort_indices.clear();")
        encoded_start = source.index(
            "if (native_plan->requires_group_key_encoding) {", search_from
        )
        encoded_end = source.index(
            "native_plan->aggregate_backend->FinalizeGrouped(", encoded_start
        )
        encoded_branch = source[encoded_start:encoded_end]

        self.assertIn("SelectGroupedTopN(", encoded_branch)
        self.assertIn("FinalizeGroupedSelected(", encoded_branch)
        self.assertNotIn("FinalizeGrouped(", encoded_branch)
        self.assertIn("ExportSelectedDenseNumericKeys(", source)
        self.assertIn("ExportSelectedDenseCompositeComponent(", source)
        self.assertNotIn("ExportDenseCompositeComponent(", source)
        self.assertEqual(source.count("->FinalizeGrouped("), 1)
        unordered_start = encoded_branch.index("if (unordered_limit) {")
        unordered_end = encoded_branch.index(
            "else if (native_plan->grouped_filtered_topn)", unordered_start
        )
        unordered_branch = encoded_branch[unordered_start:unordered_end]
        self.assertIn("state.grouped_sort_indices.push_back", unordered_branch)
        self.assertNotIn("SelectGrouped", unordered_branch)
        self.assertNotIn("SortRowIndices", unordered_branch)
        plan_source = NATIVE_PLAN_SOURCE.read_text(encoding="utf-8")
        self.assertIn("IsStrictInternalStringWrapper", plan_source)
        self.assertNotIn(
            'StartsWith(function.function.name, "__internal_compress_string_")',
            plan_source,
        )
        backend_source = NATIVE_BACKEND_SOURCE.read_text(encoding="utf-8")
        self.assertIn(
            "COMPOSITE_STRING_MAX_BYTES - selected_string_byte_count",
            backend_source,
        )
        self.assertIn(
            "selected VARCHAR window exceeds the 64 MiB export limit",
            backend_source,
        )

    def setUp(self):
        if not EXTENSION_PATH.is_file():
            self.skipTest("DuckDB extension has not been built")
        if not LIBTORCH_PATH.is_file():
            self.skipTest("LibTorch backend has not been built")
        self.previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)

    def tearDown(self):
        if self.previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = self.previous_library

    def _open_connection(self, database=":memory:", *, read_only=False):
        connection = duckdb.connect(
            str(database),
            read_only=read_only,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        return connection

    @staticmethod
    def _status(connection):
        row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in connection.description], row))

    @staticmethod
    def _configure_native(connection, mode, device):
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute(f"SET tqex_device='{device}'")
        connection.execute("SET tqex_required=true")

    def _assert_native_status(self, status, mode, fallback_count):
        self.assertEqual(status["requested_mode"], mode)
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], fallback_count)

    def _assert_clickbench_queries(self, mode, device):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        target = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        oracle = duckdb.connect(
            str(CLICKBENCH_1M_PATH),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        try:
            self._configure_native(target, mode, device)
            for query_id in COMPOSITE_QUERY_IDS:
                with self.subTest(query_id=query_id, mode=mode, device=device):
                    expected = oracle.execute(sqls[query_id - 1]).fetchall()
                    before = self._status(target)["cpu_fallback_executions"]
                    actual = target.execute(sqls[query_id - 1]).fetchall()
                    status = self._status(target)
                    if actual != expected:
                        valid, detail = validate_nondeterministic_result(
                            query_id, actual, oracle, oracle_rows=expected
                        )
                        self.assertTrue(valid, detail)
                    self._assert_native_status(status, mode, before)
        finally:
            oracle.close()
            target.close()

    def test_two_key_null_extremes_repeat_across_native_morsels(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE composite_pairs AS "
                "SELECT "
                "CAST(CASE i % 5 WHEN 0 THEN NULL WHEN 1 THEN -2147483648 "
                "WHEN 2 THEN 2147483647 ELSE 7 END AS INTEGER) AS a, "
                "CAST(CASE i % 7 WHEN 0 THEN NULL "
                "WHEN 1 THEN CAST('-9223372036854775808' AS BIGINT) "
                "WHEN 2 THEN CAST('9223372036854775807' AS BIGINT) "
                "ELSE i % 3 END AS BIGINT) AS b, "
                "CAST(i % 97 AS INTEGER) AS v "
                "FROM range(2100123) AS source(i)"
            )
            query = (
                "SELECT a, b, COUNT(*) AS c, SUM(v), AVG(v) "
                "FROM composite_pairs GROUP BY a, b ORDER BY c DESC LIMIT 100"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(Counter(actual), Counter(expected))
            self.assertIn((None, None), {(row[0], row[1]) for row in actual})
            self.assertIn(
                (-2147483648, -9223372036854775808),
                {(row[0], row[1]) for row in actual},
            )
            self.assertIn(
                (2147483647, 9223372036854775807),
                {(row[0], row[1]) for row in actual},
            )
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_two_key_mixed_varchar_is_exact_across_native_morsels(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE mixed_pairs AS SELECT "
                "CAST(g AS INTEGER) AS a, "
                "CASE j % 5 WHEN 0 THEN NULL WHEN 1 THEN '' "
                "WHEN 2 THEN 'a' || chr(0) || 'b' "
                "WHEN 3 THEN '雪' "
                "ELSE repeat('shared-prefix-', 7) || CAST(g AS VARCHAR) END AS s "
                "FROM range(64) AS groups(g), "
                "LATERAL range(33000 + g) AS rows(j)"
            )
            row_count = connection.execute(
                "SELECT COUNT(*) FROM mixed_pairs"
            ).fetchone()[0]
            self.assertGreater(row_count, 2 * 1024 * 1024)
            query = (
                "SELECT a, s, COUNT(*) AS n FROM mixed_pairs "
                "GROUP BY a, s ORDER BY n DESC LIMIT 512"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(Counter(actual), Counter(expected))
            output_strings = {row[1] for row in actual}
            self.assertIn(None, output_strings)
            self.assertIn("", output_strings)
            self.assertIn("a\x00b", output_strings)
            self.assertIn("雪", output_strings)
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_unordered_mixed_group_limit_uses_discovery_window_and_offset(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE unordered_pairs(a BIGINT, s VARCHAR)")
            connection.executemany(
                "INSERT INTO unordered_pairs VALUES (?, ?)",
                [
                    (10, None),
                    (20, ""),
                    (30, "a\x00b"),
                    (10, None),
                    (40, "雪"),
                    (20, ""),
                    (None, "null-id"),
                    (20, ""),
                    (30, "a\x00b"),
                    (None, "null-id"),
                ],
            )
            query = (
                "SELECT a, s, COUNT(*) AS n FROM unordered_pairs "
                "GROUP BY a, s LIMIT 3 OFFSET 1"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(
                actual,
                [(20, "", 3), (30, "a\x00b", 2), (40, "雪", 1)],
            )
            self._assert_native_status(status, "tqex-hybrid", before)

            self.assertEqual(
                connection.execute(
                    "SELECT a, s, COUNT(*) FROM unordered_pairs "
                    "GROUP BY a, s LIMIT 3 OFFSET 100"
                ).fetchall(),
                [],
            )

            rejected = (
                (
                    "SELECT a, s, COUNT(*) FROM unordered_pairs "
                    "GROUP BY a, s LIMIT 4097",
                    "4096",
                ),
                (
                    "SELECT CAST(a AS VARCHAR), s, COUNT(*) FROM unordered_pairs "
                    "GROUP BY a, s LIMIT 3",
                    "direct grouped references",
                ),
                (
                    "SELECT a, s, COUNT(*) FROM unordered_pairs "
                    "GROUP BY GROUPING SETS ((a, s), (a)) LIMIT 3",
                    "canonical grouping set",
                ),
            )
            for rejected_sql, detail in rejected:
                with self.subTest(rejected_sql=rejected_sql):
                    with self.assertRaisesRegex(
                        duckdb.NotImplementedException, detail
                    ):
                        connection.execute(rejected_sql).fetchall()

            with self.assertRaisesRegex(
                duckdb.NotImplementedException, "NATIVE_PLAN_UNAVAILABLE"
            ):
                connection.execute(
                    "PREPARE tqex_dynamic_group_limit AS "
                    "SELECT a, s, COUNT(*) FROM unordered_pairs "
                    "GROUP BY a, s LIMIT $1"
                )
        finally:
            connection.close()

    def test_eight_mixed_components_preserve_independent_nulls_and_bytes(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE mixed_octets AS SELECT "
                "CASE p % 4 WHEN 0 THEN NULL WHEN 1 THEN '' "
                "WHEN 2 THEN 'x' || chr(0) || 'y' ELSE '雪' END AS s1, "
                "CAST((p // 4) % 3 AS INTEGER) AS n1, "
                "CASE (p // 12) % 4 WHEN 0 THEN NULL WHEN 1 THEN '' "
                "WHEN 2 THEN 'p' || chr(0) ELSE '终' END AS s2, "
                "CAST((p // 48) % 5 AS BIGINT) AS n2, "
                "CASE (p // 240) % 4 WHEN 0 THEN NULL WHEN 1 THEN '' "
                "WHEN 2 THEN chr(0) || 'q' ELSE 'é' END AS s3, "
                "CAST((p // 64) % 7 AS INTEGER) AS n3, "
                "CASE (p // 16) % 4 WHEN 0 THEN NULL WHEN 1 THEN '' "
                "WHEN 2 THEN 'r' || chr(0) || 's' ELSE '界' END AS s4, "
                "CAST((p // 8) % 11 AS BIGINT) AS n4 "
                "FROM (SELECT i % 256 AS p FROM range(150000) source(i)) source"
            )
            query = (
                "SELECT s1, n1, s2, n2, s3, n3, s4, n4, COUNT(*) AS n "
                "FROM mixed_octets GROUP BY s1, n1, s2, n2, s3, n3, s4, n4 "
                "ORDER BY n DESC LIMIT 512"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(Counter(actual), Counter(expected))
            self.assertTrue(any(row[0] is None for row in actual))
            self.assertTrue(any(row[0] == "" for row in actual))
            self.assertTrue(any(row[0] == "x\x00y" for row in actual))
            self.assertTrue(any(row[0] == "雪" for row in actual))
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_four_key_null_components_are_independent(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE composite_quads AS "
                "SELECT "
                "CAST(CASE i % 2 WHEN 0 THEN NULL ELSE -2147483648 END AS INTEGER) a, "
                "CAST(CASE (i // 2) % 2 WHEN 0 THEN NULL "
                "ELSE CAST('9223372036854775807' AS BIGINT) END AS BIGINT) b, "
                "CAST(CASE (i // 4) % 2 WHEN 0 THEN NULL ELSE 2147483647 END AS INTEGER) c, "
                "CAST(CASE (i // 8) % 2 WHEN 0 THEN NULL "
                "ELSE CAST('-9223372036854775808' AS BIGINT) END AS BIGINT) d "
                "FROM range(100000) AS source(i)"
            )
            query = (
                "SELECT a, b, c, d, COUNT(*) AS n FROM composite_quads "
                "GROUP BY a, b, c, d ORDER BY n DESC LIMIT 32"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(Counter(actual), Counter(expected))
            self.assertEqual(len(actual), 16)
            self.assertTrue(any(all(value is None for value in row[:4]) for row in actual))
            self.assertTrue(any(all(value is not None for value in row[:4]) for row in actual))
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_residual_in_filter_is_exact_across_native_morsels(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE composite_residual AS SELECT "
                "CAST(g AS BIGINT) AS url_hash, "
                "CASE WHEN j = 2 THEN DATE '2013-08-01' "
                "ELSE DATE '2013-07-01' + CAST(g % 31 AS INTEGER) END "
                "AS event_date, "
                "CAST(CASE WHEN j = 0 THEN NULL WHEN j = 1 THEN 0 "
                "WHEN j % 2 = 0 THEN -1 ELSE 6 END AS INTEGER) AS source_id, "
                "CAST(CASE WHEN j = 4 THEN 61 ELSE 62 END AS INTEGER) "
                "AS counter_id, "
                "CAST(CASE WHEN j = 3 THEN 1 ELSE 0 END AS INTEGER) "
                "AS is_refresh, "
                "CAST(CASE WHEN j = 5 THEN 1 "
                "ELSE 3594120000172545465 END AS BIGINT) AS referer_hash "
                "FROM range(150) AS groups(g), "
                "LATERAL range(14000 + g) AS rows(j)"
            )
            row_count = connection.execute(
                "SELECT COUNT(*) FROM composite_residual"
            ).fetchone()[0]
            self.assertGreater(row_count, 2 * 1024 * 1024)
            query = (
                "SELECT url_hash, event_date, COUNT(*) AS page_views "
                "FROM composite_residual WHERE counter_id = 62 "
                "AND event_date >= DATE '2013-07-01' "
                "AND event_date <= DATE '2013-07-31' "
                "AND is_refresh = 0 AND source_id IN (-1, 6) "
                "AND referer_hash = 3594120000172545465 "
                "GROUP BY url_hash, event_date "
                "ORDER BY page_views DESC LIMIT 10 OFFSET 100"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(actual, expected)
            self.assertEqual(len(actual), 10)
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_residual_numeric_date_or_preserves_where_null_semantics(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE residual_nulls("
                "url BIGINT, event_date DATE, source_id INTEGER)"
            )
            connection.execute(
                "INSERT INTO residual_nulls VALUES "
                "(1, DATE '2013-06-30', NULL), "
                "(1, DATE '2013-06-30', NULL), "
                "(1, DATE '2013-06-30', NULL), "
                "(1, DATE '2013-06-30', NULL), "
                "(2, DATE '2013-07-02', 6), "
                "(2, DATE '2013-07-02', 6), "
                "(2, DATE '2013-07-02', 6), "
                "(3, NULL, 6), (3, NULL, 6), "
                "(4, DATE '2013-07-02', NULL), (5, NULL, 0)"
            )
            query = (
                "SELECT url, event_date, COUNT(*) AS n FROM residual_nulls "
                "WHERE event_date < DATE '2013-07-01' OR source_id = 6 "
                "GROUP BY url, event_date ORDER BY n DESC LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(
                actual,
                [
                    (1, date(2013, 6, 30), 4),
                    (2, date(2013, 7, 2), 3),
                    (3, None, 2),
                ],
            )
            self.assertEqual(actual, expected)
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_composite_phase1_noncanonical_shapes_remain_fail_closed(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE composite_unsupported(a INTEGER, b BIGINT, s VARCHAR, d DOUBLE)"
            )
            connection.execute(
                "INSERT INTO composite_unsupported VALUES "
                "(1, 5, 'x', 1.5), (2, 5, 'y', 2.5), "
                "(0, 5, 'z', 3.5), (3, NULL, 'w', 4.5)"
            )
            cast_query = (
                "SELECT CAST(a AS BOOLEAN) AS flag, b, COUNT(*) AS c "
                "FROM composite_unsupported GROUP BY CAST(a AS BOOLEAN), b "
                "ORDER BY c DESC LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            self.assertEqual(
                Counter(connection.execute(cast_query).fetchall()),
                Counter(((True, 5, 2), (False, 5, 1), (True, None, 1))),
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            unsupported = (
                cast_query,
                "SELECT a + 1 AS x, b, COUNT(*) AS c FROM composite_unsupported "
                "GROUP BY a + 1, b ORDER BY c DESC LIMIT 10",
                "SELECT a, b, COUNT(*) AS c FROM composite_unsupported "
                "WHERE a + b > 0 GROUP BY a, b ORDER BY c DESC LIMIT 10",
                "SELECT a, b, COUNT(*) AS c FROM composite_unsupported "
                "WHERE s = 'x' OR a = 2 GROUP BY a, b "
                "ORDER BY c DESC LIMIT 10",
                "SELECT a, lower(s) AS lowered, COUNT(*) AS c "
                "FROM composite_unsupported GROUP BY a, lower(s) "
                "ORDER BY c DESC LIMIT 10",
                "SELECT a, d, COUNT(*) AS c FROM composite_unsupported "
                "GROUP BY a, d ORDER BY c DESC LIMIT 10",
                "SELECT a, b, COUNT(*) AS c FROM composite_unsupported "
                "GROUP BY a, b ORDER BY a LIMIT 10",
                "SELECT a, b, SUM(a) AS s FROM composite_unsupported "
                "GROUP BY a, b ORDER BY s DESC LIMIT 10",
                "SELECT a, b, COUNT(*) AS c FROM composite_unsupported "
                "GROUP BY a, b ORDER BY c DESC LIMIT 4097",
            )
            for query in unsupported:
                with self.subTest(query=query):
                    before = self._status(connection)["cpu_fallback_executions"]
                    with self.assertRaisesRegex(
                        duckdb.NotImplementedException,
                        "NATIVE_(OPERATOR|PLAN)_UNAVAILABLE",
                    ):
                        connection.execute(query).fetchall()
                    status = self._status(connection)
                    self.assertEqual(status["selected_engine"], "none")
                    self.assertNotEqual(status["support_code"], "SUPPORTED")
                    self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_residual_filter_clause_limit_remains_fail_closed(self):
        connection = self._open_connection()
        try:
            projected_columns = ", ".join(
                f"CAST((i + {index}) % 67 AS INTEGER) AS c{index}"
                for index in range(65)
            )
            connection.execute(
                "CREATE TABLE residual_limit AS SELECT "
                f"{projected_columns} FROM range(100) AS source(i)"
            )
            predicates = " OR ".join(
                f"c{index} = {index}" for index in range(65)
            )
            query = (
                "SELECT c0, c1, COUNT(*) AS n FROM residual_limit WHERE "
                f"({predicates}) GROUP BY c0, c1 ORDER BY n DESC LIMIT 10"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            with self.assertRaisesRegex(
                duckdb.NotImplementedException, "64-clause safety cap"
            ):
                connection.execute(query).fetchall()
            status = self._status(connection)
            self.assertEqual(status["selected_engine"], "none")
            self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_fake_internal_string_wrapper_prefix_remains_fail_closed(self):
        connection = self._open_connection()
        try:
            function_name = "__internal_compress_string_utinyint_fake"
            connection.create_function(
                function_name,
                lambda value: None if value is None else "wrapped:" + value,
                [str],
                str,
            )
            connection.execute(
                "CREATE TABLE fake_internal_wrapper(s VARCHAR, n INTEGER)"
            )
            connection.execute(
                "INSERT INTO fake_internal_wrapper VALUES "
                "('a', 1), ('a', 1), ('b', 2), (NULL, 3)"
            )
            query = (
                f"SELECT {function_name}(s) AS k, n, COUNT(*) AS c "
                "FROM fake_internal_wrapper GROUP BY k, n "
                "ORDER BY c DESC LIMIT 10"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            with self.assertRaises(duckdb.NotImplementedException) as caught:
                connection.execute(query).fetchall()
            self.assertRegex(
                str(caught.exception),
                "NATIVE_(OPERATOR|PLAN)_UNAVAILABLE|UNSUPPORTED_EXPRESSION",
            )
            status = self._status(connection)
            self.assertEqual(status["selected_engine"], "none")
            self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_residual_nan_comparison_remains_fail_closed(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE residual_nan(a INTEGER, b BIGINT, f DOUBLE)"
            )
            connection.execute(
                "INSERT INTO residual_nan VALUES "
                "(1, 5, CAST('NaN' AS DOUBLE)), (2, 5, 0.0), (3, 6, 1.0)"
            )
            query = (
                "SELECT a, b, COUNT(*) AS n FROM residual_nan "
                "WHERE f = CAST('NaN' AS DOUBLE) OR a = 2 "
                "GROUP BY a, b ORDER BY n DESC LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            self.assertEqual(
                Counter(connection.execute(query).fetchall()),
                Counter(((1, 5, 1), (2, 5, 1))),
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            with self.assertRaisesRegex(
                duckdb.NotImplementedException, "NaN ordering differs from ATen"
            ):
                connection.execute(query).fetchall()
            status = self._status(connection)
            self.assertEqual(status["selected_engine"], "none")
            self.assertEqual(status["support_code"], "UNSUPPORTED_EXPRESSION")
            self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_clickbench_composite_queries_keep_canonical_plan_shape(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            for query_id in COMPOSITE_QUERY_IDS:
                with self.subTest(query_id=query_id):
                    plan = json.loads(
                        connection.execute(
                            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                            [sqls[query_id - 1]],
                        ).fetchone()[0]
                    )
                    if query_id == 18:
                        self.assertEqual(plan["op"], "PROJECTION")
                        limit = plan["children"][0]
                        self.assertEqual(limit["op"], "LIMIT")
                        self.assertEqual(limit["params"], {"limit": 10, "offset": 0})
                        grouped = limit["children"][0]
                    else:
                        self.assertEqual(plan["op"], "TOP_N")
                        grouped = plan["children"][0]
                    if grouped["op"] == "PROJECTION":
                        grouped = grouped["children"][0]
                    self.assertEqual(grouped["op"], "HASH_GROUP_BY")
                    self.assertEqual(len(grouped["params"]["groups"]), 2)
                    scan = grouped["children"][0]
                    while scan["op"] == "PROJECTION":
                        scan = scan["children"][0]
                    if query_id == 41:
                        self.assertEqual(scan["op"], "FILTER")
                        self.assertEqual(len(scan["params"]["predicates"]), 1)
                        predicate = scan["params"]["predicates"][0]
                        self.assertIn(predicate["fn"], {"in", "or"})
                        if predicate["fn"] == "or":
                            self.assertEqual(
                                [child["fn"] for child in predicate["args"]],
                                ["eq", "eq"],
                            )
                        scan = scan["children"][0]
                    self.assertEqual(scan["op"], "TABLE_SCAN")
                    if query_id == 18:
                        self.assertEqual(scan["params"]["column_ids"], [9, 39])
        finally:
            connection.close()

    def test_composite_export_safety_gates_remain_fail_closed(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            self._configure_native(connection, "tqex-hybrid", "cpu")
            unsupported = (
                (
                    "SELECT SearchEngineID, ClientIP, COUNT(*) AS c FROM hits "
                    "WHERE SearchPhrase <> '' GROUP BY SearchEngineID, ClientIP "
                    "ORDER BY SearchEngineID LIMIT 10",
                    "ORDER BY.*tuple component",
                ),
                (
                    "SELECT SearchEngineID, ClientIP, COUNT(*) AS c FROM hits "
                    "WHERE SearchPhrase <> '' GROUP BY SearchEngineID, ClientIP "
                    "ORDER BY c DESC LIMIT 4097",
                    "4096",
                ),
                (
                    "SELECT SearchEngineID, SearchPhrase, COUNT(*) AS c FROM hits "
                    "WHERE SearchPhrase <> '' GROUP BY SearchEngineID, SearchPhrase "
                    "ORDER BY SearchPhrase LIMIT 10",
                    "ORDER BY.*VARCHAR tuple component",
                ),
                (
                    "SELECT SearchEngineID, SearchPhrase, COUNT(*) AS c FROM hits "
                    "WHERE SearchPhrase <> '' GROUP BY SearchEngineID, SearchPhrase "
                    "ORDER BY c DESC LIMIT 4097",
                    "4096",
                ),
            )
            for query, detail_pattern in unsupported:
                with self.subTest(query=query):
                    before = self._status(connection)["cpu_fallback_executions"]
                    with self.assertRaises(duckdb.NotImplementedException) as caught:
                        connection.execute(query).fetchall()
                    self.assertRegex(
                        str(caught.exception),
                        "NATIVE_(OPERATOR|PLAN)_UNAVAILABLE",
                    )
                    self.assertRegex(str(caught.exception), detail_pattern)
                    status = self._status(connection)
                    self.assertEqual(status["selected_engine"], "none")
                    self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_clickbench_composite_queries_prepare_as_childless_native(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            self._configure_native(connection, "tqex-hybrid", "cpu")
            for query_id in COMPOSITE_QUERY_IDS:
                with self.subTest(query_id=query_id):
                    before = self._status(connection)["cpu_fallback_executions"]
                    connection.execute(
                        f"PREPARE tqex_composite_q{query_id} AS {sqls[query_id - 1]}"
                    )
                    status = self._status(connection)
                    self._assert_native_status(status, "tqex-hybrid", before)
                    connection.execute(f"DEALLOCATE tqex_composite_q{query_id}")
        finally:
            connection.close()

    def test_clickbench_composite_queries_are_exact_on_cpu(self):
        self._assert_clickbench_queries("tqex-hybrid", "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_composite_queries_are_exact_on_gpu(self):
        self._assert_clickbench_queries("tqex-gpu", "cuda:0")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_composite_queries_are_exact_on_hybrid_cuda(self):
        self._assert_clickbench_queries("tqex-hybrid", "cuda:0")


if __name__ == "__main__":
    unittest.main()
