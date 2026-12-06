from collections import Counter
from datetime import date
import json
import os
import sys
import unittest
from pathlib import Path

import duckdb
import torch

from test_workloads.clickbench.info.sqls import sqls
from test_workloads.clickbench.verify_clickbench import validate_nondeterministic_result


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
    / "clickbench"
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
STRING_CASE_QUERY_ID = 40


class DuckdbNativeCompositeGroupedPlanTests(unittest.TestCase):
    def test_warm_code_only_string_filter_uses_numeric_grouped_morsel(self):
        physical_source = PHYSICAL_EXECUTION_SOURCE.read_text(encoding="utf-8")
        constructor_start = physical_source.index(
            "NativeGroupedScanMorsel(const NativePlan &plan_p"
        )
        constructor_end = physical_source.index(
            "    void AppendBudgeted(DataChunk &chunk", constructor_start
        )
        constructor = physical_source[constructor_start:constructor_end]

        omit_raw = constructor.index(
            "state.CanOmitVarcharRaw(plan, request)"
        )
        promote = constructor.index(
            "target_rows = NATIVE_SCAN_MORSEL_ROWS", omit_raw
        )
        self.assertLess(omit_raw, promote)
        self.assertIn("columns[column].Active()", constructor)
        self.assertIn(
            "columns[column].ScalarType() ==\n"
            "                        TQEX_BATCH_SCALAR_STRING",
            constructor,
        )
        self.assertIn("!omit_raw_varchar[column]", constructor)
        self.assertIn("if (!requires_raw_varchar)", constructor)
        for forbidden in ('"Q31"', '"Q32"', '"SearchPhrase"', '"hits"'):
            self.assertNotIn(forbidden, constructor)

        plan_source = NATIVE_PLAN_SOURCE.read_text(encoding="utf-8")
        topn_start = plan_source.index(
            "NativePlanCandidate LowerGroupedTopNScan"
        )
        topn_end = plan_source.index(
            "NativePlanCandidate LowerGroupedUnorderedLimitScan", topn_start
        )
        topn_lowering = plan_source[topn_start:topn_end]
        self.assertIn(
            "AddPrimaryScanVarcharDictionaryRequestsForStringFilters(",
            topn_lowering,
        )
        self.assertIn("ConfigureVarcharDictionaryRawRequirements(plan)", plan_source)

    def test_q40_string_case_preserves_resident_slot_mapping_and_stage_order(self):
        plan_source = NATIVE_PLAN_SOURCE.read_text(encoding="utf-8")
        physical_source = PHYSICAL_EXECUTION_SOURCE.read_text(encoding="utf-8")

        self.assertIn("struct NativeStringCaseSpec", (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "include"
            / "tqex"
            / "native_plan.hpp"
        ).read_text(encoding="utf-8"))
        self.assertIn("TryLowerStringCaseKey", plan_source)
        self.assertIn("requirements.string_case", plan_source)
        self.assertIn("CreateStringCase()", plan_source)
        self.assertIn("case_expression.case_checks.size() != 1", plan_source)
        self.assertIn("conjunction.children.size() != 2", plan_source)
        self.assertIn("first_condition_index == second_condition_index", plan_source)

        grouped_source = physical_source[
            physical_source.index("class NativeGroupedScanMorsel") :
        ]
        scalar_stage = grouped_source.index("ApplyPreparedScalarPrograms(")
        case_stage = grouped_source.index(
            "ApplyPreparedStringCase(", scalar_stage
        )
        transform_stage = grouped_source.index(
            "ApplyPreparedStringTransforms(", case_stage
        )
        self.assertLess(scalar_stage, case_stage)
        self.assertLess(case_stage, transform_stage)
        self.assertIn(
            "resident_slots[spec.cond_left_input_index]",
            physical_source,
        )
        self.assertIn(
            "resident_slots[spec.output_index] =",
            physical_source,
        )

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
        selected_start = backend_source.index(
            "NativeAggregateBackend::ExportSelectedDenseCompositeComponent("
        )
        selected_end = backend_source.index(
            "int32_t NativeAggregateBackend::AddBatchStringColumn", selected_start
        )
        selected_source = backend_source[selected_start:selected_end]
        self.assertIn(
            "composite_group_key_export_selected_dense_component",
            selected_source,
        )
        self.assertIn(
            "composite_group_key_export_selected_dense_string_component",
            selected_source,
        )
        self.assertIn("varchar_budget.RemainingBytes()", selected_source)
        self.assertNotIn("vector<pair<int64_t, size_t>> requests", selected_source)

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
        if sys.platform.startswith("linux"):
            from tqex.connection import _export_duckdb_symbols

            _export_duckdb_symbols()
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
                    if query_id == 31:
                        marker = "expression_cse_refs="
                        message = status["support_message"]
                        self.assertIn(marker, message)
                        self.assertEqual(
                            int(message.split(marker, 1)[1].split(";", 1)[0]),
                            0,
                        )
        finally:
            oracle.close()
            target.close()

    def _assert_clickbench_q40(self, mode, device):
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
            query = sqls[STRING_CASE_QUERY_ID - 1]
            expected = oracle.execute(query).fetchall()
            self._configure_native(target, mode, device)
            before = self._status(target)["cpu_fallback_executions"]
            actual = target.execute(query).fetchall()
            status = self._status(target)
            if actual != expected:
                prefix_query = (
                    query.rsplit(" LIMIT ", 1)[0] + " LIMIT 1010;"
                )
                prefix = oracle.execute(prefix_query).fetchall()
                self.assertGreaterEqual(len(prefix), 1010)
                self.assertEqual(
                    [row[5] for row in actual],
                    [row[5] for row in prefix[1000:1010]],
                    "Q40 tie window has an incorrect COUNT(*) ordering key",
                )
                self.assertEqual(len({row[:5] for row in actual}), len(actual))
                value_rows = []
                parameters = []
                for candidate_id, row in enumerate(actual):
                    value_rows.append("(?, ?, ?, ?, ?, ?)")
                    parameters.extend((candidate_id, *row[:5]))
                validation_sql = (
                    "WITH candidates(candidate_id, traffic, search_id, adv_id, src, dst) "
                    "AS (VALUES " + ", ".join(value_rows) + ") "
                    "SELECT candidates.candidate_id, COUNT(hits.rowid) "
                    "FROM candidates LEFT JOIN hits ON "
                    "hits.TraficSourceID IS NOT DISTINCT FROM candidates.traffic AND "
                    "hits.SearchEngineID IS NOT DISTINCT FROM candidates.search_id AND "
                    "hits.AdvEngineID IS NOT DISTINCT FROM candidates.adv_id AND "
                    "(CASE WHEN hits.SearchEngineID = 0 AND hits.AdvEngineID = 0 "
                    "THEN hits.Referer ELSE '' END) IS NOT DISTINCT FROM candidates.src AND "
                    "hits.URL IS NOT DISTINCT FROM candidates.dst AND "
                    "hits.CounterID = 62 AND hits.EventDate >= DATE '2013-07-01' AND "
                    "hits.EventDate <= DATE '2013-07-31' AND hits.IsRefresh = 0 "
                    "GROUP BY candidates.candidate_id ORDER BY candidates.candidate_id"
                )
                recounted = oracle.execute(
                    validation_sql, parameters
                ).fetchall()
                self.assertEqual(
                    [row[1] for row in recounted],
                    [row[5] for row in actual],
                    "Q40 candidate groups do not match their reported counts",
                )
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
                (
                    "SELECT a, s, COUNT(*) FROM unordered_pairs "
                    "GROUP BY ROLLUP(a, s) LIMIT 3",
                    "canonical grouping set",
                ),
                (
                    "SELECT a, s, COUNT(*) FROM unordered_pairs "
                    "GROUP BY CUBE(a, s) LIMIT 3",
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

    def test_grouping_extensions_fail_closed_before_all_grouped_execution_paths(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE grouping_shapes AS SELECT "
                "CAST(i % 3 AS INTEGER) AS a, "
                "CAST(i % 5 AS BIGINT) AS b FROM range(30) source(i)"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            rejected = (
                (
                    "SELECT a, b, COUNT(*) AS c FROM grouping_shapes "
                    "GROUP BY ROLLUP(a, b) ORDER BY c DESC LIMIT 10",
                    "canonical grouping set",
                ),
                (
                    "SELECT a, b, COUNT(*) AS c FROM grouping_shapes "
                    "GROUP BY CUBE(a, b) ORDER BY c DESC LIMIT 10",
                    "canonical grouping set",
                ),
                (
                    "SELECT a, b, COUNT(*) AS c FROM grouping_shapes "
                    "GROUP BY GROUPING SETS ((a, b), (a)) "
                    "ORDER BY c DESC LIMIT 10",
                    "canonical grouping set",
                ),
                (
                    "SELECT a, GROUPING(a) AS g, COUNT(*) AS c "
                    "FROM grouping_shapes GROUP BY ROLLUP(a) "
                    "ORDER BY c DESC LIMIT 10",
                    "GROUPING functions",
                ),
                # No LIMIT routes through the legacy grouped ORDER BY parser.
                (
                    "SELECT a, COUNT(*) AS c FROM grouping_shapes "
                    "GROUP BY ROLLUP(a) ORDER BY c DESC",
                    "canonical grouping set",
                ),
            )
            for query, detail in rejected:
                with self.subTest(query=query):
                    before = self._status(connection)["cpu_fallback_executions"]
                    with self.assertRaisesRegex(
                        duckdb.NotImplementedException, detail
                    ):
                        connection.execute(query).fetchall()
                    status = self._status(connection)
                    self.assertEqual(status["selected_engine"], "none")
                    self.assertNotEqual(status["support_code"], "SUPPORTED")
                    self.assertEqual(status["cpu_fallback_executions"], before)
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

    def test_q40_case_shape_prepares_as_childless_native(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            plan = json.loads(
                connection.execute(
                    "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                    [sqls[STRING_CASE_QUERY_ID - 1]],
                ).fetchone()[0]
            )
            self.assertEqual(plan["op"], "TOP_N")
            self.assertEqual(plan["params"]["limit"], 10)
            self.assertEqual(plan["params"]["offset"], 1000)
            grouped = plan["children"][0]
            while grouped["op"] == "PROJECTION":
                grouped = grouped["children"][0]
            self.assertEqual(grouped["op"], "HASH_GROUP_BY")
            self.assertEqual(len(grouped["params"]["groups"]), 5)
            case_key = grouped["params"]["groups"][3]
            self.assertEqual(len(case_key["case"]), 1)
            self.assertEqual(case_key["case"][0]["when"]["fn"], "and")
            self.assertEqual(
                [arg["fn"] for arg in case_key["case"][0]["when"]["args"]],
                ["eq", "eq"],
            )

            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            connection.execute(
                f"PREPARE tqex_string_case_q40 AS {sqls[STRING_CASE_QUERY_ID - 1]}"
            )
            self._assert_native_status(
                self._status(connection), "tqex-hybrid", before
            )
            connection.execute("DEALLOCATE tqex_string_case_q40")
        finally:
            connection.close()

    def test_string_case_null_bytes_and_cross_morsel_groups_are_exact(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE string_case_rows AS SELECT "
                "CAST(i % 7 AS INTEGER) AS traffic, "
                "CAST(CASE i % 4 WHEN 0 THEN NULL WHEN 1 THEN 0 "
                "WHEN 2 THEN 0 ELSE 1 END AS INTEGER) AS search_id, "
                "CAST(CASE (i // 4) % 4 WHEN 0 THEN NULL WHEN 1 THEN 0 "
                "WHEN 2 THEN 0 ELSE 2 END AS INTEGER) AS adv_id, "
                "CASE (i // 16) % 5 WHEN 0 THEN NULL WHEN 1 THEN '' "
                "WHEN 2 THEN 'a' || chr(0) || 'b' WHEN 3 THEN '雪' "
                "ELSE repeat('shared-prefix-', 5) END "
                "AS referer, "
                "CASE (i // 80) % 5 WHEN 0 THEN '' WHEN 1 THEN 'd' || chr(0) "
                "WHEN 2 THEN '终' WHEN 3 THEN 'plain' ELSE NULL END AS dst, "
                "CAST(i % 9 AS INTEGER) AS keep "
                "FROM range(2100123) source(i)"
            )
            query = (
                "SELECT traffic, search_id, adv_id, "
                "CASE WHEN search_id = 0 AND adv_id = 0 "
                "THEN referer ELSE '' END AS src, dst, COUNT(*) AS n "
                "FROM string_case_rows WHERE keep <> 8 "
                "GROUP BY traffic, search_id, adv_id, src, dst "
                "ORDER BY n DESC LIMIT 4096"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(Counter(actual), Counter(expected))
            source_values = {row[3] for row in actual}
            self.assertIn(None, source_values)
            self.assertIn("", source_values)
            self.assertIn("a\x00b", source_values)
            self.assertIn("雪", source_values)
            self._assert_native_status(status, "tqex-hybrid", before)

            swapped = query.replace(
                "search_id = 0 AND adv_id = 0",
                "0 = adv_id AND 0 = search_id",
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            swapped_expected = connection.execute(swapped).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            swapped_actual = connection.execute(swapped).fetchall()
            self.assertEqual(Counter(swapped_actual), Counter(swapped_expected))
            self._assert_native_status(
                self._status(connection), "tqex-hybrid", before
            )
        finally:
            connection.close()

    def test_string_case_noncanonical_shapes_remain_fail_closed(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE string_case_strict("
                "traffic INTEGER, search_id INTEGER, adv_id INTEGER, "
                "referer VARCHAR, dst VARCHAR)"
            )
            connection.execute(
                "INSERT INTO string_case_strict VALUES "
                "(1, 0, 0, NULL, ''), (1, 0, 1, '', 'd'), "
                "(2, NULL, 0, 'a' || chr(0) || 'b', '雪'), "
                "(2, 0, 0, '终', 'x')"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")

            def grouped(case_expression, extra_key=""):
                prefix = f"{extra_key}, " if extra_key else ""
                group_prefix = f"{extra_key}, " if extra_key else ""
                return (
                    f"SELECT {prefix}traffic, search_id, adv_id, "
                    f"{case_expression} AS src, dst, COUNT(*) AS n "
                    "FROM string_case_strict GROUP BY "
                    f"{group_prefix}traffic, search_id, adv_id, src, dst "
                    "ORDER BY n DESC LIMIT 10"
                )

            canonical = (
                "CASE WHEN search_id = 0 AND adv_id = 0 "
                "THEN referer ELSE '' END"
            )
            rejected = (
                grouped(
                    "CASE WHEN CAST(search_id AS VARCHAR) = '0' AND adv_id = 0 "
                    "THEN referer ELSE '' END"
                ),
                grouped(
                    "CASE WHEN search_id = 0 OR adv_id = 0 "
                    "THEN referer ELSE '' END"
                ),
                grouped(
                    "CASE WHEN NOT (search_id = 0 AND adv_id = 0) "
                    "THEN referer ELSE '' END"
                ),
                grouped(
                    "CASE WHEN search_id = 0 AND adv_id = 1 "
                    "THEN referer ELSE '' END"
                ),
                grouped(
                    "CASE WHEN search_id = 0 AND search_id = 0 "
                    "THEN referer ELSE '' END"
                ),
                grouped(
                    "CASE WHEN search_id = 0 AND adv_id = 0 "
                    "THEN referer ELSE 'not-empty' END"
                ),
                grouped(
                    "CASE WHEN search_id = 0 AND adv_id = 0 THEN referer "
                    "WHEN search_id = 1 THEN dst ELSE '' END"
                ),
                grouped(
                    "CASE WHEN search_id = 0 AND adv_id = 0 "
                    "THEN referer || '' ELSE '' END"
                ),
                (
                    "SELECT traffic, " + canonical + " AS src1, " +
                    canonical.replace("referer", "dst") +
                    " AS src2, COUNT(*) AS n FROM string_case_strict "
                    "GROUP BY traffic, src1, src2 ORDER BY n DESC LIMIT 10"
                ),
            )
            for query in rejected:
                with self.subTest(query=query):
                    before = self._status(connection)["cpu_fallback_executions"]
                    with self.assertRaises(duckdb.NotImplementedException):
                        connection.execute(query).fetchall()
                    status = self._status(connection)
                    self.assertEqual(status["selected_engine"], "none")
                    self.assertNotEqual(status["support_code"], "SUPPORTED")
                    self.assertEqual(
                        status["cpu_fallback_executions"], before
                    )
        finally:
            connection.close()

    def test_string_case_bigint_inputs_are_native_and_exact(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE string_case_bigint AS SELECT "
                "CAST(i % 7 AS INTEGER) AS traffic, "
                "CAST(CASE i % 4 WHEN 0 THEN NULL WHEN 1 THEN 0 "
                "WHEN 2 THEN 0 ELSE 1 END AS BIGINT) AS search_id, "
                "CAST(CASE (i // 4) % 4 WHEN 0 THEN NULL WHEN 1 THEN 0 "
                "WHEN 2 THEN 0 ELSE 2 END AS BIGINT) AS adv_id, "
                "CASE (i // 16) % 4 WHEN 0 THEN NULL WHEN 1 THEN '' "
                "WHEN 2 THEN 'bigint' ELSE '雪' END AS referer, "
                "CASE (i // 80) % 3 WHEN 0 THEN '' WHEN 1 THEN 'dst' "
                "ELSE NULL END AS dst, "
                "CAST(i % 9 AS INTEGER) AS keep "
                "FROM range(100123) source(i)"
            )
            query = (
                "SELECT traffic, search_id, adv_id, "
                "CASE WHEN search_id = 0 AND adv_id = 0 "
                "THEN referer ELSE '' END AS src, dst, COUNT(*) AS n "
                "FROM string_case_bigint WHERE keep <> 8 "
                "GROUP BY traffic, search_id, adv_id, src, dst "
                "ORDER BY n DESC LIMIT 4096"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            self.assertEqual(Counter(actual), Counter(expected))
            self._assert_native_status(self._status(connection), "tqex-hybrid", before)
        finally:
            connection.close()

    def test_clickbench_q40_is_exact_on_cpu(self):
        self._assert_clickbench_q40("tqex-hybrid", "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q40_is_exact_on_gpu(self):
        self._assert_clickbench_q40("tqex-gpu", "cuda:0")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q40_is_exact_on_hybrid_cuda(self):
        self._assert_clickbench_q40("tqex-hybrid", "cuda:0")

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
