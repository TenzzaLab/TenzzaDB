from collections import Counter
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
NATIVE_PLAN_HEADER = (
    PROJECT_ROOT / "duckdb_extension" / "src" / "include" / "tqex" / "native_plan.hpp"
)
NATIVE_PLAN_SOURCE = (
    PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
)
STRING_GROUPED_QUERY_IDS = (11, 13, 14, 22, 23, 34, 37, 38, 39)
STRING_TRANSFORM_QUERY_IDS = (28, 29)


class DuckdbNativeStringGroupedPlanTests(unittest.TestCase):
    def test_q28_category_length_fast_path_is_shape_based_and_q29_stays_raw(self):
        header = NATIVE_PLAN_HEADER.read_text(encoding="utf-8")
        plan_source = NATIVE_PLAN_SOURCE.read_text(encoding="utf-8")
        physical = PHYSICAL_EXECUTION_SOURCE.read_text(encoding="utf-8")

        self.assertIn("bool category_transform_only = false;", header)
        category_support = plan_source.split(
            "bool StringTransformSupportsDictionaryCategories", 1
        )[1].split("bool VarcharSourceHasCategoryTransform", 1)[0]
        self.assertIn("TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH", category_support)
        self.assertNotIn(
            "TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT ||",
            category_support,
        )
        self.assertIn("code-based string MIN", category_support)

        configure = plan_source.split(
            "void ConfigureVarcharDictionaryRawRequirements", 1
        )[1].split("bool TryMapLinearAggregateScalarType", 1)[0]
        self.assertIn("request.category_transform_only", configure)
        self.assertIn("VarcharSourceHasCategoryTransform", configure)
        self.assertIn("VarcharSourceRequiresRawBytes", configure)
        self.assertIn(
            "for (const auto &transform : native_plan->string_transforms)",
            plan_source,
        )

        dispatcher = physical.split(
            "void ApplyPreparedStringTransforms", 1
        )[1].split("void ApplyPreparedStringCase", 1)[0]
        self.assertIn("WarmVarcharDictionaryRequest", dispatcher)
        self.assertIn("category_transform_only", dispatcher)
        self.assertIn("EvaluateStringTransformDictionaryBatch", dispatcher)
        self.assertIn("used_dictionary_lut", dispatcher)
        self.assertIn("NativeVarcharTransformLutCacheBytes", dispatcher)

        cache_gate = physical.split("bool CanUseGroupedResidentCache", 2)[2].split(
            "bool PlanRequiresStringColumns", 1
        )[0]
        self.assertIn("HasLengthOnlyCategoryTransforms", cache_gate)
        # Bound the resident replay region by the end of the grouped warm path
        # instead of the first nested branch: the multi-key count-once replay
        # and the single-key replay both prepare dictionaries before applying
        # string transforms, and the first "} else {" belongs to an inner
        # sub-branch that no longer holds the calls.
        replay = physical.split(
            '"native grouped resident replay shape is invalid"', 1
        )[1].split("state.grouped_prepared = true;", 1)[0]
        self.assertLess(
            replay.index("PrepareVarcharDictionaryBatch"),
            replay.index("ApplyPreparedStringTransforms"),
        )

    def test_varchar_grouped_morsels_use_row_and_byte_bounds(self):
        source = PHYSICAL_EXECUTION_SOURCE.read_text(encoding="utf-8")

        self.assertIn(
            "constexpr idx_t NATIVE_STRING_MORSEL_BYTES = 64ULL * 1024ULL * 1024ULL;",
            source,
        )
        self.assertIn(
            "target_rows(GroupedScanTargetRows(plan))",
            source,
        )
        self.assertIn(
            "return NATIVE_SCAN_MORSEL_ROWS;",
            source,
        )
        self.assertIn(
            "current_bytes + incoming_bytes > NATIVE_STRING_MORSEL_BYTES",
            source,
        )
        self.assertIn("CreateGroupedBounded", source)
        self.assertIn("std::min<int64_t>(1024", source)
        self.assertIn("ReserveGroupedAggregate", source)
        self.assertIn("ReserveGroupedStringMin", source)
        self.assertIn("FinalizeGroupedStringMinSelected", source)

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

    def _configure_native(self, connection, mode, device):
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute(f"SET tqex_device='{device}'")
        connection.execute("SET tqex_required=true")

    def _assert_native_status(self, status, mode, fallback_count):
        self.assertEqual(status["requested_mode"], mode)
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], fallback_count)
        self.assertGreaterEqual(status["native_query_executions"], 1)

    @staticmethod
    def _assert_no_expression_cse_references(status):
        marker = "expression_cse_refs="
        message = status["support_message"]
        if marker not in message:
            raise AssertionError(message)
        actual = int(message.split(marker, 1)[1].split(";", 1)[0])
        if actual != 0:
            raise AssertionError(message)

    def _assert_clickbench_queries(
        self, mode, device, query_ids=STRING_GROUPED_QUERY_IDS
    ):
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
            for query_id in query_ids:
                with self.subTest(query_id=query_id, mode=mode, device=device):
                    expected = oracle.execute(sqls[query_id - 1]).fetchall()
                    before = self._status(target)["cpu_fallback_executions"]
                    actual = target.execute(sqls[query_id - 1]).fetchall()
                    status = self._status(target)
                    if actual != expected:
                        valid, detail = validate_nondeterministic_result(
                            query_id, actual, oracle
                        )
                        self.assertTrue(valid, detail)
                    self._assert_native_status(status, mode, before)
                    if query_id in (28, 29):
                        self._assert_no_expression_cse_references(status)
        finally:
            oracle.close()
            target.close()

    def _assert_string_grouped_topn_preserves_raw_keys_across_morsels(
        self, mode, device
    ):
        connection = self._open_connection()
        try:
            unicode_key = "雪だるま"
            nul_key = "left\x00right"
            repeated_key = "cross-morsel-repeat"
            connection.execute("CREATE TABLE string_groups(k VARCHAR)")
            connection.execute(
                "INSERT INTO string_groups "
                "SELECT CASE i % 11 "
                "WHEN 0 THEN NULL "
                "WHEN 1 THEN ? WHEN 2 THEN ? "
                "WHEN 3 THEN ? WHEN 4 THEN ? WHEN 5 THEN ? "
                "WHEN 6 THEN ? WHEN 7 THEN ? WHEN 8 THEN ? WHEN 9 THEN ? "
                "ELSE ? END "
                "FROM range(70015) AS source(i)",
                [
                    "",
                    "",
                    unicode_key,
                    unicode_key,
                    unicode_key,
                    nul_key,
                    nul_key,
                    nul_key,
                    nul_key,
                    repeated_key,
                ],
            )
            query = (
                "SELECT k, COUNT(*) AS c FROM string_groups "
                "GROUP BY k ORDER BY c DESC LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()

            self._configure_native(connection, mode, device)
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(Counter(actual), Counter(expected))
            self.assertEqual(
                {row[0] for row in actual},
                {None, "", unicode_key, nul_key, repeated_key},
            )
            self.assertEqual(
                [row[1] for row in actual],
                sorted((row[1] for row in actual), reverse=True),
            )
            self._assert_native_status(status, mode, before)
        finally:
            connection.close()

    def test_string_grouped_topn_preserves_raw_keys_across_morsels(self):
        self._assert_string_grouped_topn_preserves_raw_keys_across_morsels(
            "tqex-hybrid", "cpu"
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_grouped_raw_strings_cross_byte_budget_with_empty_and_null(self):
        connection = self._open_connection()
        try:
            connection.execute("SET tqex_execution_mode='duckdb'")
            connection.execute("CREATE TABLE payload AS SELECT CASE WHEN i < 4096 THEN NULL "
                               "WHEN i % 17 = 0 THEN '' WHEN i % 23 = 0 THEN ? "
                               "ELSE repeat('a', 1200) || cast(i % 3 as varchar) END AS k "
                               "FROM range(80003) t(i)", ["a\x00b"])
            self.assertGreater(connection.execute("SELECT sum(length(k)) FROM payload").fetchone()[0], 64 << 20)
            sql = "SELECT k, COUNT(*) AS c FROM payload GROUP BY k ORDER BY c DESC LIMIT 10"
            expected = connection.execute(sql).fetchall()
            self._configure_native(connection, "tqex-gpu", "cuda:0")
            connection.execute("SET tqex_string_dictionary_cache='off'")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(sql).fetchall()
            self.assertEqual(Counter(actual), Counter(expected))
            self._assert_native_status(self._status(connection), "tqex-gpu", before)
        finally:
            connection.close()

    def test_multiple_string_min_not_contains_and_cross_morsel_are_exact(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE string_min_groups("
                "k VARCHAR, url VARCHAR, title VARCHAR, user_id BIGINT)"
            )
            connection.executemany(
                "INSERT INTO string_min_groups VALUES (?, ?, ?, ?)",
                [
                    ("alpha", "zeta", "Google-雪", 1),
                    ("alpha", "", "Google-é", 2),
                    ("alpha", "left\x00right", "Google-a", 2),
                    ("nul", "a\x00z", "Google-雪", 6),
                    ("nul", "a\x00a", "Google-é", 7),
                    ("null-only", None, None, 3),
                    ("", "ignored", "Google-ignored", 4),
                    ("blocked", "host.google.example", "Google-blocked", 5),
                ],
            )
            # The long title payload crosses the native 64 MiB morsel byte cap
            # without requiring millions of rows.
            connection.execute(
                "INSERT INTO string_min_groups "
                "SELECT 'cross', "
                "CASE WHEN i = 70014 THEN 'a-final' ELSE 'z-' || CAST(i AS VARCHAR) END, "
                "CASE WHEN i = 70014 THEN 'Google-a' "
                "ELSE 'Google-' || repeat('x', 1024) || CAST(i AS VARCHAR) END, "
                "i % 17 FROM range(70015) AS source(i)"
            )
            queries = (
                "SELECT k, MIN(url), MIN(title), COUNT(*) AS c, "
                "COUNT(DISTINCT user_id) FROM string_min_groups "
                "GROUP BY k ORDER BY c DESC LIMIT 10",
                "SELECT k, MIN(url), MIN(title), COUNT(*) AS c, "
                "COUNT(DISTINCT user_id) FROM string_min_groups "
                "WHERE title LIKE '%Google%' "
                "AND url NOT LIKE '%.google.%' AND k <> '' "
                "GROUP BY k ORDER BY c DESC LIMIT 10",
            )
            for query in queries:
                with self.subTest(query=query):
                    connection.execute("SET tqex_execution_mode='duckdb'")
                    expected = connection.execute(query).fetchall()
                    self._configure_native(connection, "tqex-hybrid", "cpu")
                    before = self._status(connection)["cpu_fallback_executions"]
                    actual = connection.execute(query).fetchall()
                    status = self._status(connection)
                    self.assertEqual(Counter(actual), Counter(expected))
                    by_key = {row[0]: row for row in actual}
                    self.assertEqual(by_key["alpha"][1], "")
                    self.assertEqual(by_key["nul"][1], "a\x00a")
                    self.assertEqual(by_key["nul"][2], "Google-é")
                    if "null-only" in by_key:
                        self.assertIsNone(by_key["null-only"][1])
                        self.assertIsNone(by_key["null-only"][2])
                    self._assert_native_status(
                        status, "tqex-hybrid", before
                    )
        finally:
            connection.close()

    def test_grouped_string_min_grows_past_initial_bounded_capacity(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE growing_string_min(k VARCHAR, v VARCHAR)")
            connection.execute(
                "INSERT INTO growing_string_min "
                "SELECT 'group-' || CAST(i AS VARCHAR), 'value-' || CAST(i AS VARCHAR) "
                "FROM range(5000) AS source(i)"
            )
            connection.execute(
                "INSERT INTO growing_string_min "
                "SELECT 'winner', CASE WHEN i = 99 THEN '' ELSE 'z-' || CAST(i AS VARCHAR) END "
                "FROM range(100) AS source(i)"
            )
            query = (
                "SELECT k, MIN(v), COUNT(*) AS c FROM growing_string_min "
                "GROUP BY k ORDER BY c DESC LIMIT 1"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)
            self.assertEqual(actual, expected)
            self.assertEqual(actual, [("winner", "", 100)])
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_only_string_min_can_order_by_fixed_width_group_key(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE only_string_min(k INTEGER, v VARCHAR)")
            connection.executemany(
                "INSERT INTO only_string_min VALUES (?, ?)",
                [
                    (2, "z"),
                    (2, "a\x00z"),
                    (2, "a\x00a"),
                    (1, None),
                    (0, "雪"),
                    (0, "é"),
                    (-1, ""),
                ],
            )
            query = (
                "SELECT k, MIN(v) FROM only_string_min "
                "GROUP BY k ORDER BY k LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)
            self.assertEqual(actual, expected)
            self.assertEqual(
                actual,
                [(-1, ""), (0, "é"), (1, None), (2, "a\x00a")],
            )
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_length_avg_having_boundary_projection_offset_and_ties_are_exact(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE transform_having AS "
                "SELECT CASE WHEN i < 100001 THEN 1 ELSE 2 END AS k, "
                "CASE WHEN i < 100001 THEN 'é' ELSE 'ab' END AS url "
                "FROM range(200001) AS source(i)"
            )
            boundary_queries = (
                (
                    "SELECT AVG(length(url)) AS l, k, COUNT(*) AS c "
                    "FROM transform_having GROUP BY k "
                    "HAVING COUNT(*) > 100000 ORDER BY l DESC LIMIT 25",
                    [(1.0, 1, 100001)],
                ),
                (
                    "SELECT AVG(length(url)) AS l, k, COUNT(*) AS c "
                    "FROM transform_having GROUP BY k "
                    "HAVING COUNT(*) > 100001 ORDER BY l DESC LIMIT 25",
                    [],
                ),
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            for query, expected in boundary_queries:
                with self.subTest(query=query):
                    before = self._status(connection)["cpu_fallback_executions"]
                    actual = connection.execute(query).fetchall()
                    status = self._status(connection)
                    self.assertEqual(actual, expected)
                    self._assert_native_status(
                        status, "tqex-hybrid", before
                    )

            connection.execute("CREATE TABLE transform_ties(k INTEGER, url VARCHAR)")
            connection.executemany(
                "INSERT INTO transform_ties VALUES (?, ?)",
                [
                    (10, "éé"),
                    (10, "ab"),
                    (11, "中中"),
                    (11, "xy"),
                    (12, "a"),
                    (12, "b"),
                    (13, "abcd"),
                    (13, "wxyz"),
                ],
            )
            tie_query = (
                "SELECT k, AVG(length(url)) AS l, COUNT(*) AS c "
                "FROM transform_ties GROUP BY k HAVING COUNT(*) > 1 "
                "ORDER BY l DESC LIMIT 2 OFFSET 1"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(tie_query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(tie_query).fetchall()
            status = self._status(connection)
            self.assertEqual(Counter(actual), Counter(expected))
            self.assertEqual(len(actual), 2)
            self.assertTrue(all(row[1] == 2.0 for row in actual))
            self._assert_native_status(status, "tqex-hybrid", before)

            no_having_query = (
                "SELECT k, AVG(length(url)) AS l, COUNT(*) AS c "
                "FROM transform_ties GROUP BY k ORDER BY l DESC LIMIT 1"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(no_having_query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(no_having_query).fetchall()
            status = self._status(connection)
            self.assertEqual(actual, expected)
            self.assertEqual(actual, [(13, 4.0, 2)])
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_q28_prepared_cold_build_then_warm_category_length_hit(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            query = sqls[27]
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            connection.execute("SET tqex_string_dictionary_cache='required'")
            connection.execute("PREPARE cached_q28 AS " + query)

            cold = connection.execute("EXECUTE cached_q28").fetchall()
            cold_status = self._status(connection)
            warm = connection.execute("EXECUTE cached_q28").fetchall()
            warm_status = self._status(connection)

            connection.execute("SET tqex_execution_mode='duckdb'")
            connection.execute("SET tqex_required=false")
            self.assertEqual(cold, expected)
            self.assertEqual(warm, expected)
            self.assertFalse(cold_status["lex_dictionary_cache_hit"])
            self.assertEqual(cold_status["lex_dictionary_cache_reason"], "BUILT")
            self.assertEqual(
                cold_status["lex_dictionary_cache_columns_requested"], 1
            )
            self.assertEqual(cold_status["lex_dictionary_cache_columns_hit"], 0)
            self.assertTrue(warm_status["lex_dictionary_cache_hit"])
            self.assertEqual(warm_status["lex_dictionary_cache_reason"], "HIT")
            self.assertEqual(
                warm_status["lex_dictionary_cache_columns_requested"], 1
            )
            self.assertEqual(warm_status["lex_dictionary_cache_columns_hit"], 1)
            self.assertEqual(warm_status["native_physical_children"], 0)
            self.assertEqual(warm_status["cpu_fallback_executions"], 0)
        finally:
            connection.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_q28_cuda_warm_category_length_build_then_resident_replay(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        configured = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "")
        device = configured if configured.startswith("cuda:") else "cuda:0"
        for mode in ("tqex-gpu", "tqex-hybrid"):
            with self.subTest(mode=mode):
                connection = self._open_connection(
                    CLICKBENCH_1M_PATH, read_only=True
                )
                try:
                    query = sqls[27]
                    connection.execute("SET tqex_execution_mode='duckdb'")
                    expected = connection.execute(query).fetchall()
                    self._configure_native(connection, mode, device)
                    connection.execute(
                        "SET tqex_string_dictionary_cache='required'"
                    )
                    connection.execute("PREPARE cached_q28 AS " + query)
                    results = []
                    statuses = []
                    for _ in range(4):
                        results.append(
                            connection.execute("EXECUTE cached_q28").fetchall()
                        )
                        statuses.append(self._status(connection))
                    for result in results:
                        self.assertEqual(result, expected)
                    self.assertEqual(
                        statuses[0]["lex_dictionary_cache_reason"], "BUILT"
                    )
                    self.assertTrue(statuses[1]["lex_dictionary_cache_hit"])
                    self.assertGreater(
                        statuses[1]["aggregate_batch_cache_bytes"], 0
                    )
                    self.assertFalse(statuses[1]["aggregate_batch_cache_hit"])
                    self.assertTrue(statuses[2]["lex_dictionary_cache_hit"])
                    self.assertTrue(statuses[2]["aggregate_batch_cache_hit"])
                    self.assertGreaterEqual(
                        statuses[2]["aggregate_batch_cache_bytes"],
                        statuses[1]["aggregate_batch_cache_bytes"],
                    )
                    self.assertTrue(statuses[3]["lex_dictionary_cache_hit"])
                    self.assertTrue(statuses[3]["aggregate_batch_cache_hit"])
                    self.assertEqual(
                        statuses[3]["aggregate_batch_cache_bytes"],
                        statuses[2]["aggregate_batch_cache_bytes"],
                    )
                    self.assertEqual(statuses[3]["native_physical_children"], 0)
                    self.assertEqual(statuses[3]["cpu_fallback_executions"], 0)
                finally:
                    connection.close()

    def test_referer_domain_length_avg_and_string_min_match_duckdb_edges(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE transform_domains(referer VARCHAR)")
            values = [
                "http://www.alpha.example/x",
                "https://alpha.example/y",
                "http://ho\nst.example/x",
                "http://path.example/x\ny",
                "http://nul\x00host.example/x",
                "not-a-url",
                "",
            ]
            connection.executemany(
                "INSERT INTO transform_domains VALUES (?)",
                [(value,) for value in values],
            )
            query = (
                "SELECT REGEXP_REPLACE(referer, "
                "'^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS k, "
                "AVG(length(referer)) AS l, COUNT(*) AS c, MIN(referer) "
                "FROM transform_domains WHERE referer <> '' GROUP BY k "
                "HAVING COUNT(*) > 0 ORDER BY l DESC LIMIT 25"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)
            self.assertEqual(Counter(actual), Counter(expected))
            by_key = {row[0]: row for row in actual}
            self.assertIn("alpha.example", by_key)
            self.assertIn("ho\nst.example", by_key)
            self.assertIn("http://path.example/x\ny", by_key)
            self.assertIn("nul\x00host.example", by_key)
            self.assertIn("not-a-url", by_key)
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_string_transform_grouped_shapes_fail_closed_outside_contract(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE transform_unsupported("
                "k INTEGER, value_list INTEGER[], url VARCHAR, referer VARCHAR, "
                "n BIGINT)"
            )
            connection.execute(
                "INSERT INTO transform_unsupported VALUES "
                "(1, [1, 2], 'abc', 'http://www.example/x', 10), "
                "(1, [3], 'é', 'https://example/y', 20)"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            unsupported = (
                "SELECT k, AVG(length(url)), COUNT(*) AS c "
                "FROM transform_unsupported GROUP BY k "
                "HAVING COUNT(*) >= 1 ORDER BY AVG(length(url)) DESC LIMIT 10",
                "SELECT k, AVG(length(url)), COUNT(*) AS c "
                "FROM transform_unsupported GROUP BY k "
                "HAVING COUNT(*) = 1 ORDER BY AVG(length(url)) DESC LIMIT 10",
                "SELECT k, AVG(length(url)), COUNT(*) AS c "
                "FROM transform_unsupported GROUP BY k "
                "HAVING AVG(length(url)) > 0 "
                "ORDER BY AVG(length(url)) DESC LIMIT 10",
                "SELECT k, AVG(length(url)), COUNT(*) AS c "
                "FROM transform_unsupported GROUP BY k "
                "HAVING COUNT(*) > 0 ORDER BY c DESC LIMIT 10",
                "SELECT k, AVG(length(url || 'x')), COUNT(*) AS c "
                "FROM transform_unsupported GROUP BY k "
                "HAVING COUNT(*) > 0 ORDER BY AVG(length(url || 'x')) DESC LIMIT 10",
                "SELECT k, AVG(length(value_list)), COUNT(*) AS c "
                "FROM transform_unsupported GROUP BY k "
                "HAVING COUNT(*) > 0 ORDER BY AVG(length(value_list)) DESC LIMIT 10",
                "SELECT k, SUM(length(url)), COUNT(*) AS c "
                "FROM transform_unsupported GROUP BY k "
                "HAVING COUNT(*) > 0 ORDER BY SUM(length(url)) DESC LIMIT 10",
                "SELECT REGEXP_REPLACE(referer, '^https://([^/]+)/.*$', '\\1') AS d, "
                "AVG(length(referer)), COUNT(*) AS c FROM transform_unsupported "
                "GROUP BY d HAVING COUNT(*) > 0 "
                "ORDER BY AVG(length(referer)) DESC LIMIT 10",
                "SELECT REGEXP_REPLACE(referer, "
                "'^https?://(?:www\\.)?([^/]+)/.*$', 'wrong') AS d, "
                "AVG(length(referer)), COUNT(*) AS c FROM transform_unsupported "
                "GROUP BY d HAVING COUNT(*) > 0 "
                "ORDER BY AVG(length(referer)) DESC LIMIT 10",
                "SELECT k, AVG(length(url)), COUNT(*) AS c "
                "FROM transform_unsupported GROUP BY k "
                "HAVING COUNT(*) > 0 ORDER BY AVG(length(url)) DESC LIMIT 4097",
            )
            for query in unsupported:
                with self.subTest(query=query):
                    before = self._status(connection)["cpu_fallback_executions"]
                    with self.assertRaises(duckdb.NotImplementedException) as caught:
                        connection.execute(query).fetchall()
                    self.assertRegex(
                        str(caught.exception),
                        "NATIVE_(OPERATOR|PLAN)_UNAVAILABLE",
                    )
                    status = self._status(connection)
                    self.assertEqual(status["selected_engine"], "none")
                    self.assertNotEqual(status["support_code"], "SUPPORTED")
                    self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_filtered_avg_requires_exact_same_source_utf8_length_slot(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE filtered_avg_slots("
                "k INTEGER, url VARCHAR, referer VARCHAR, n BIGINT)"
            )
            connection.execute(
                "INSERT INTO filtered_avg_slots VALUES "
                "(1, 'abc', 'http://www.example/x', 10), "
                "(1, 'é', 'https://example/y', 20)"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            rejected = (
                (
                    "SELECT k, AVG(n) AS l, AVG(length(url)), COUNT(*) AS c "
                    "FROM filtered_avg_slots GROUP BY k "
                    "HAVING COUNT(*) > 0 ORDER BY l DESC LIMIT 10",
                    "exact UTF8_LENGTH transform output",
                ),
                (
                    "SELECT REGEXP_REPLACE(referer, "
                    "'^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS d, "
                    "AVG(n) AS l, COUNT(*) AS c FROM filtered_avg_slots "
                    "GROUP BY d HAVING COUNT(*) > 0 ORDER BY l DESC LIMIT 10",
                    "exact UTF8_LENGTH transform output",
                ),
                (
                    "SELECT REGEXP_REPLACE(referer, "
                    "'^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS d, "
                    "AVG(length(url)) AS l, COUNT(*) AS c "
                    "FROM filtered_avg_slots GROUP BY d "
                    "HAVING COUNT(*) > 0 ORDER BY l DESC LIMIT 10",
                    "same direct VARCHAR column",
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

    def test_clickbench_string_transform_queries_are_exact_on_cpu(self):
        self._assert_clickbench_queries(
            "tqex-hybrid", "cpu", STRING_TRANSFORM_QUERY_IDS
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_string_transform_queries_are_exact_on_gpu(self):
        self._assert_clickbench_queries(
            "tqex-gpu", "cuda:0", STRING_TRANSFORM_QUERY_IDS
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_string_transform_queries_are_exact_on_hybrid_cuda(self):
        self._assert_clickbench_queries(
            "tqex-hybrid", "cuda:0", STRING_TRANSFORM_QUERY_IDS
        )

    def test_clickbench_string_transform_plans_include_having_permutation(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            for query_id in STRING_TRANSFORM_QUERY_IDS:
                with self.subTest(query_id=query_id):
                    plan = json.loads(
                        connection.execute(
                            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                            [sqls[query_id - 1]],
                        ).fetchone()[0]
                    )
                    self.assertEqual(plan["op"], "TOP_N")
                    projection = plan["children"][0]
                    self.assertEqual(projection["op"], "PROJECTION")
                    having = projection["children"][0]
                    self.assertEqual(having["op"], "FILTER")
                    aggregate = having["children"][0]
                    while aggregate["op"] == "PROJECTION":
                        aggregate = aggregate["children"][0]
                    self.assertIn(
                        aggregate["op"], ("HASH_GROUP_BY", "PERFECT_HASH_GROUP_BY")
                    )
        finally:
            connection.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_string_grouped_topn_preserves_raw_keys_on_gpu(self):
        self._assert_string_grouped_topn_preserves_raw_keys_across_morsels(
            "tqex-gpu", "cuda:0"
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_string_grouped_topn_preserves_raw_keys_on_hybrid_cuda(self):
        self._assert_string_grouped_topn_preserves_raw_keys_across_morsels(
            "tqex-hybrid", "cuda:0"
        )

    def test_unsupported_string_grouped_shapes_remain_fail_closed(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE unsupported_groups(k VARCHAR, k2 VARCHAR)")
            connection.execute("INSERT INTO unsupported_groups VALUES ('a', 'x'), ('a', 'y')")
            self._configure_native(connection, "tqex-hybrid", "cpu")
            unsupported = (
                "SELECT k, MAX(k2), COUNT(*) AS c FROM unsupported_groups "
                "GROUP BY k ORDER BY c DESC LIMIT 10",
                "SELECT k, MIN(k2), COUNT(*) AS c FROM unsupported_groups "
                "GROUP BY k ORDER BY MIN(k2) LIMIT 10",
                "SELECT k, MIN(k2), COUNT(*) AS c FROM unsupported_groups "
                "WHERE contains('abc', k2) GROUP BY k ORDER BY c DESC LIMIT 10",
                "SELECT k, MIN(k2), COUNT(*) AS c FROM unsupported_groups "
                "WHERE NOT contains('abc', k2) GROUP BY k ORDER BY c DESC LIMIT 10",
            )
            for query in unsupported:
                with self.subTest(query=query):
                    before = self._status(connection)["cpu_fallback_executions"]
                    with self.assertRaises(duckdb.NotImplementedException) as caught:
                        connection.execute(query).fetchall()
                    self.assertRegex(
                        str(caught.exception),
                        "NATIVE_(OPERATOR|PLAN)_UNAVAILABLE",
                    )
                    status = self._status(connection)
                    self.assertEqual(status["selected_engine"], "none")
                    self.assertNotEqual(status["support_code"], "SUPPORTED")
                    self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_negated_like_filter_runs_native_and_preserves_the_negation(self):
        # Table-filter lowering has long mapped `!~~`/NOT LIKE onto the LIKE
        # ordered-segment predicate with negate=1. This shape used to sit in
        # the fail-closed list; keep it pinned as an exact native result so a
        # regression cannot silently drop the NOT and return the complement.
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE negated_like_groups(k VARCHAR, k2 VARCHAR)"
            )
            connection.execute(
                "INSERT INTO negated_like_groups VALUES "
                "('a', 'x'), ('a', 'y'), ('b', 'x%y'), ('b', NULL), ('c', 'zzy')"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            query = (
                "SELECT k, MIN(k2), COUNT(*) AS c FROM negated_like_groups "
                "WHERE k2 NOT LIKE 'x%y' GROUP BY k ORDER BY c DESC LIMIT 10"
            )
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)
            self.assertEqual(actual, [("a", "x", 2), ("c", "zzy", 1)])
            self._assert_native_status(status, "tqex-hybrid", before)
        finally:
            connection.close()

    def test_string_grouped_export_safety_gates_remain_fail_closed(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            self._configure_native(connection, "tqex-hybrid", "cpu")
            unsupported = (
                (
                    "SELECT URL, COUNT(*) AS c FROM hits "
                    "GROUP BY URL ORDER BY URL LIMIT 10",
                    "ORDER BY.*VARCHAR group key",
                ),
                (
                    "SELECT URL, COUNT(*) AS c FROM hits "
                    "GROUP BY URL ORDER BY c DESC LIMIT 4097",
                    "4096",
                ),
                (
                    "SELECT URL, MIN(Title), COUNT(*) AS c FROM hits "
                    "GROUP BY URL ORDER BY c DESC LIMIT 4097",
                    "4096",
                ),
                (
                    "SELECT CounterID, MIN(URL) FROM hits "
                    "GROUP BY CounterID ORDER BY CounterID LIMIT 4097",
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
                    self.assertNotEqual(status["support_code"], "SUPPORTED")
                    self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_clickbench_string_grouped_queries_keep_canonical_topn_shape(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            for query_id in STRING_GROUPED_QUERY_IDS:
                with self.subTest(query_id=query_id):
                    plan = json.loads(
                        connection.execute(
                            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                            [sqls[query_id - 1]],
                        ).fetchone()[0]
                    )
                    self.assertEqual(plan["op"], "TOP_N")
                    node = plan["children"][0]
                    if node["op"] == "PROJECTION":
                        node = node["children"][0]
                    self.assertEqual(node["op"], "HASH_GROUP_BY")
                    self.assertEqual(len(node["params"]["groups"]), 1)
                    scan = node["children"][0]
                    while scan["op"] == "PROJECTION":
                        scan = scan["children"][0]
                    self.assertEqual(scan["op"], "TABLE_SCAN")
        finally:
            connection.close()

    def test_clickbench_string_grouped_queries_are_exact_on_cpu(self):
        self._assert_clickbench_queries("tqex-hybrid", "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_string_grouped_queries_are_exact_on_gpu(self):
        self._assert_clickbench_queries("tqex-gpu", "cuda:0")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_string_grouped_queries_are_exact_on_hybrid_cuda(self):
        self._assert_clickbench_queries("tqex-hybrid", "cuda:0")


if __name__ == "__main__":
    unittest.main()
