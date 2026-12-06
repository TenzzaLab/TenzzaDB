import json
import os
import tempfile
import unittest
from datetime import datetime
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
LIBTORCH_PATH = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
CLICKBENCH_1M_PATH = PROJECT_ROOT / "test_workloads" / "clickbench" / "generate_data" / "clickbench-small-1000000.duckdb"


class DuckdbNativeOrderedFilteredScanPlanTests(unittest.TestCase):
    database_path = CLICKBENCH_1M_PATH

    def setUp(self):
        if not EXTENSION_PATH.is_file():
            self.skipTest("DuckDB extension has not been built")
        if not LIBTORCH_PATH.is_file():
            self.skipTest("LibTorch backend has not been built")
        self.previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
        self.connection = None
        if self.database_path.is_file():
            self.connection = duckdb.connect(
                str(self.database_path),
                read_only=True,
                config={
                    "allow_unsigned_extensions": "true",
                    "threads": "8",
                    "memory_limit": "6GB",
                    "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
                },
            )
            extension = str(EXTENSION_PATH).replace("'", "''")
            self.connection.execute(f"LOAD '{extension}'")

    def tearDown(self):
        if getattr(self, "connection", None) is not None:
            self.connection.close()
        if self.previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = self.previous_library

    def _status(self):
        row = self.connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in self.connection.description], row))

    def _require_clickbench(self):
        if self.connection is None:
            self.skipTest("ClickBench 1M database has not been prepared")

    def _oracle_and_native_results(self, qid, mode="tqex-hybrid", device="cpu"):
        self._require_clickbench()
        sql = sqls[qid - 1]
        self.connection.execute("SET tqex_execution_mode='duckdb'")
        self.connection.execute("SET tqex_required=false")
        oracle = self.connection.execute(sql).fetchall()

        self.connection.execute(f"SET tqex_execution_mode='{mode}'")
        self.connection.execute(f"SET tqex_device='{device}'")
        self.connection.execute("SET tqex_required=true")
        native = self.connection.execute(sql).fetchall()
        status = self._status()
        return oracle, native, status

    def _assert_query_result(self, qid, oracle, native):
        if qid not in (24, 25) or native == oracle:
            self.assertEqual(native, oracle)
            return
        self.connection.execute("SET tqex_execution_mode='duckdb'")
        self.connection.execute("SET tqex_required=false")
        valid, detail = validate_nondeterministic_result(qid, native, self.connection)
        self.assertTrue(valid, detail)

    def test_clickbench_q26_matches_duckdb_oracle_in_required_native_mode(self):
        oracle, native, status = self._oracle_and_native_results(26)

        self._assert_query_result(26, oracle, native)
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)
        self.assertGreaterEqual(status["native_query_executions"], 1)

    def test_q26_read_only_prepared_cold_build_then_warm_hit(self):
        self._require_clickbench()
        device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
        self.connection.close()
        self.connection = None
        connection = duckdb.connect(
            str(self.database_path),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        try:
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(sqls[25]).fetchall()
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute(f"SET tqex_device='{device}'")
            connection.execute("SET tqex_required=true")
            connection.execute("SET tqex_string_dictionary_cache='off'")
            off = connection.execute(sqls[25]).fetchall()
            off_status_row = connection.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            off_status = dict(
                zip(
                    [item[0] for item in connection.description],
                    off_status_row,
                )
            )
            self.assertEqual(off, expected)
            self.assertEqual(off_status["lex_dictionary_cache_policy"], "off")
            self.assertEqual(
                off_status["lex_dictionary_cache_columns_requested"], 0
            )
            self.assertEqual(off_status["lex_dictionary_cache_resident_bytes"], 0)
            connection.execute(
                "SET tqex_string_dictionary_cache='required'"
            )
            connection.execute("PREPARE cached_q26 AS " + sqls[25])

            cold = connection.execute("EXECUTE cached_q26").fetchall()
            cold_status_row = connection.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            cold_status = dict(
                zip(
                    [item[0] for item in connection.description],
                    cold_status_row,
                )
            )
            warm = connection.execute("EXECUTE cached_q26").fetchall()
            warm_status_row = connection.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            warm_status = dict(
                zip(
                    [item[0] for item in connection.description],
                    warm_status_row,
                )
            )

            self.assertEqual(cold, expected)
            self.assertEqual(warm, expected)
            self.assertFalse(cold_status["lex_dictionary_cache_hit"])
            self.assertEqual(cold_status["lex_dictionary_cache_reason"], "BUILT")
            self.assertEqual(cold_status["lex_dictionary_cache_columns_requested"], 1)
            self.assertEqual(cold_status["lex_dictionary_cache_columns_hit"], 0)
            self.assertGreater(cold_status["lex_dictionary_cache_resident_bytes"], 0)
            self.assertTrue(warm_status["lex_dictionary_cache_hit"])
            self.assertEqual(warm_status["lex_dictionary_cache_reason"], "HIT")
            self.assertEqual(warm_status["lex_dictionary_cache_columns_requested"], 1)
            self.assertEqual(warm_status["lex_dictionary_cache_columns_hit"], 1)
            self.assertEqual(
                warm_status["lex_dictionary_cache_resident_bytes"],
                cold_status["lex_dictionary_cache_resident_bytes"],
            )
            self.assertEqual(
                warm_status["lex_dictionary_cache_query_bytes"],
                warm_status["lex_dictionary_cache_resident_bytes"],
            )
            self.assertEqual(warm_status["native_physical_children"], 0)
            self.assertEqual(warm_status["cpu_fallback_executions"], 0)
        finally:
            connection.close()

    def test_auto_unexpected_dictionary_failure_fails_closed(self):
        self._require_clickbench()
        self.connection.close()
        self.connection = None
        connection = duckdb.connect(
            str(self.database_path),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        previous = os.environ.get(
            "TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH"
        )
        try:
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            connection.execute("SET tqex_string_dictionary_cache='auto'")
            os.environ["TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH"] = "1"
            with self.assertRaisesRegex(
                duckdb.InvalidInputException,
                "LEX_CACHE_ADMISSION_UNAVAILABLE: BUILD_FAILED.*injected",
            ):
                connection.execute(sqls[25]).fetchall()
            status_row = connection.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            status = dict(
                zip([item[0] for item in connection.description], status_row)
            )
            self.assertEqual(
                status["lex_dictionary_cache_reason"], "BUILD_FAILED"
            )
            self.assertEqual(status["lex_dictionary_cache_resident_bytes"], 0)
        finally:
            if previous is None:
                os.environ.pop(
                    "TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH", None
                )
            else:
                os.environ[
                    "TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH"
                ] = previous
            connection.close()

    def test_auto_expected_dictionary_budget_rejection_runs_raw(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "budget-auto.duckdb"
            writer = duckdb.connect(str(database_path), config={"threads": 1})
            try:
                writer.execute(
                    "CREATE TABLE bounded_words AS "
                    "SELECT repeat('x', 3000)::VARCHAR AS payload "
                    "FROM range(180000)"
                )
            finally:
                writer.close()

            connection = duckdb.connect(
                str(database_path),
                read_only=True,
                config={
                    "allow_unsigned_extensions": "true",
                    "threads": "4",
                    "memory_limit": "6GB",
                    "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
                },
            )
            extension = str(EXTENSION_PATH).replace("'", "''")
            connection.execute(f"LOAD '{extension}'")
            query = (
                "SELECT payload FROM bounded_words WHERE payload <> '' "
                "ORDER BY payload LIMIT 10"
            )
            try:
                connection.execute("SET tqex_execution_mode='duckdb'")
                expected = connection.execute(query).fetchall()
                connection.execute("SET tqex_execution_mode='tqex-hybrid'")
                connection.execute("SET tqex_device='cpu'")
                connection.execute("SET tqex_required=true")
                connection.execute("SET tqex_string_dictionary_cache='auto'")
                actual = connection.execute(query).fetchall()
                status_row = connection.execute(
                    "SELECT * FROM tqex_hook_status()"
                ).fetchone()
                status = dict(
                    zip(
                        [item[0] for item in connection.description],
                        status_row,
                    )
                )
                self.assertEqual(actual, expected)
                self.assertEqual(
                    status["lex_dictionary_cache_reason"], "BUDGET_REJECTED"
                )
                self.assertFalse(status["lex_dictionary_cache_hit"])
                self.assertEqual(
                    status["lex_dictionary_cache_resident_bytes"], 0
                )
                self.assertEqual(status["native_physical_children"], 0)
                self.assertEqual(status["cpu_fallback_executions"], 0)
            finally:
                connection.close()

    def test_clickbench_q25_matches_duckdb_oracle_in_required_native_mode(self):
        oracle, native, status = self._oracle_and_native_results(25)

        self._assert_query_result(25, oracle, native)
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_clickbench_q27_matches_duckdb_oracle_in_required_native_mode(self):
        oracle, native, status = self._oracle_and_native_results(27)

        self._assert_query_result(27, oracle, native)
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_q25_q26_q27_cold_raw_then_warm_dictionary_bound_are_exact(self):
        self._require_clickbench()
        self.connection.close()
        self.connection = None
        device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
        mode = os.environ.get(
            "TQEX_TEST_DUCKDB_NATIVE_MODE", "tqex-hybrid"
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        for qid in (25, 26, 27):
            with self.subTest(qid=qid):
                connection = duckdb.connect(
                    str(self.database_path),
                    read_only=True,
                    config={
                        "allow_unsigned_extensions": "true",
                        "threads": "4",
                        "memory_limit": "6GB",
                        "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
                    },
                )
                self.connection = connection
                connection.execute(f"LOAD '{extension}'")
                try:
                    connection.execute("SET tqex_execution_mode='duckdb'")
                    expected = connection.execute(sqls[qid - 1]).fetchall()
                    connection.execute(f"SET tqex_execution_mode='{mode}'")
                    connection.execute(f"SET tqex_device='{device}'")
                    connection.execute("SET tqex_required=true")
                    connection.execute(
                        "SET tqex_string_dictionary_cache='required'"
                    )
                    connection.execute(
                        f"PREPARE cached_ordered_{qid} AS " + sqls[qid - 1]
                    )
                    cold = connection.execute(
                        f"EXECUTE cached_ordered_{qid}"
                    ).fetchall()
                    cold_status = self._status()
                    warm = connection.execute(
                        f"EXECUTE cached_ordered_{qid}"
                    ).fetchall()
                    warm_status = self._status()

                    self._assert_query_result(qid, expected, cold)
                    self._assert_query_result(qid, expected, warm)
                    self.assertFalse(cold_status["lex_dictionary_cache_hit"])
                    self.assertEqual(
                        cold_status["lex_dictionary_cache_reason"], "BUILT"
                    )
                    self.assertTrue(warm_status["lex_dictionary_cache_hit"])
                    self.assertEqual(
                        warm_status["lex_dictionary_cache_reason"], "HIT"
                    )
                    self.assertEqual(warm_status["native_physical_children"], 0)
                    self.assertEqual(warm_status["cpu_fallback_executions"], 0)
                finally:
                    connection.close()
                    self.connection = None

    def test_query_agnostic_ordered_ties_are_exact_after_dictionary_warmup(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "ordered-ties.duckdb"
            writer = duckdb.connect(str(database_path), config={"threads": 1})
            try:
                writer.execute(
                    "CREATE TABLE ordered_hits("
                    "EventTime TIMESTAMP, SearchPhrase VARCHAR, Dummy INTEGER)"
                )
                writer.executemany(
                    "INSERT INTO ordered_hits VALUES (?, ?, ?)",
                    [
                        (datetime(2024, 1, 1, 0, 0, 0), "beta", 0),
                        (datetime(2024, 1, 1, 0, 0, 0), "alpha", 0),
                        (datetime(2024, 1, 1, 0, 0, 0), "gamma", 0),
                        (datetime(2024, 1, 1, 0, 0, 1), "alpha", 0),
                        (datetime(2024, 1, 1, 0, 0, 1), "beta", 0),
                        (datetime(2024, 1, 1, 0, 0, 1), "alpha", 0),
                        (datetime(2024, 1, 1, 0, 0, 2), "delta", 0),
                        (datetime(2024, 1, 1, 0, 0, 2), "", 0),
                    ],
                )
            finally:
                writer.close()

            connection = duckdb.connect(
                str(database_path),
                read_only=True,
                config={
                    "allow_unsigned_extensions": "true",
                    "threads": "4",
                    "memory_limit": "6GB",
                    "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
                },
            )
            extension = str(EXTENSION_PATH).replace("'", "''")
            connection.execute(f"LOAD '{extension}'")
            mode = os.environ.get(
                "TQEX_TEST_DUCKDB_NATIVE_MODE", "tqex-hybrid"
            )
            device = os.environ.get(
                "TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu"
            )
            queries = (
                "SELECT SearchPhrase FROM ordered_hits "
                "WHERE SearchPhrase <> '' ORDER BY SearchPhrase LIMIT 4 OFFSET 1",
                "SELECT SearchPhrase FROM ordered_hits "
                "WHERE SearchPhrase <> '' "
                "ORDER BY EventTime, SearchPhrase LIMIT 4 OFFSET 1",
            )
            try:
                for index, query in enumerate(queries):
                    with self.subTest(shape=index):
                        connection.execute("SET tqex_execution_mode='duckdb'")
                        expected = connection.execute(query).fetchall()
                        connection.execute(
                            f"SET tqex_execution_mode='{mode}'"
                        )
                        connection.execute(f"SET tqex_device='{device}'")
                        connection.execute("SET tqex_required=true")
                        connection.execute(
                            "SET tqex_string_dictionary_cache='required'"
                        )
                        connection.execute(
                            f"PREPARE ordered_tie_{index} AS " + query
                        )
                        connection.execute(
                            f"EXECUTE ordered_tie_{index}"
                        ).fetchall()
                        actual = connection.execute(
                            f"EXECUTE ordered_tie_{index}"
                        ).fetchall()
                        status_row = connection.execute(
                            "SELECT * FROM tqex_hook_status()"
                        ).fetchone()
                        status = dict(
                            zip(
                                [item[0] for item in connection.description],
                                status_row,
                            )
                        )
                        self.assertEqual(actual, expected)
                        self.assertTrue(status["lex_dictionary_cache_hit"])
                        self.assertEqual(status["selected_engine"], "tqex")
                        self.assertEqual(status["native_physical_children"], 0)
                        self.assertEqual(status["cpu_fallback_executions"], 0)
            finally:
                connection.close()

    def test_plain_order_by_without_limit_stays_fail_closed(self):
        self._require_clickbench()
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_device='cpu'")
        self.connection.execute("SET tqex_required=true")
        with self.assertRaisesRegex(duckdb.NotImplementedException, "NATIVE_PLAN_UNAVAILABLE"):
            self.connection.execute(
                "PREPARE tqex_unbounded_order AS "
                "SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' ORDER BY SearchPhrase"
            )

    def test_ordered_window_above_safety_cap_stays_fail_closed(self):
        self._require_clickbench()
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_device='cpu'")
        self.connection.execute("SET tqex_required=true")
        with self.assertRaisesRegex(duckdb.NotImplementedException, "NATIVE_PLAN_UNAVAILABLE"):
            self.connection.execute(
                "PREPARE tqex_oversized_order AS "
                "SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' "
                "ORDER BY SearchPhrase LIMIT 10 OFFSET 100000"
            )

    def test_non_binary_collation_stays_out_of_native_dictionary_ordering(self):
        self._require_clickbench()
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_device='cpu'")
        self.connection.execute("SET tqex_required=true")
        with self.assertRaisesRegex(
            duckdb.NotImplementedException, "NATIVE_PLAN_UNAVAILABLE"
        ):
            self.connection.execute(
                "PREPARE tqex_nocase_order AS "
                "SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' "
                "ORDER BY SearchPhrase COLLATE NOCASE LIMIT 10"
            )

    def test_schema_level_non_binary_collation_fails_closed(self):
        connection = duckdb.connect(
            ":memory:",
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        try:
            connection.execute(
                "CREATE TABLE collated_values(v VARCHAR COLLATE NOCASE)"
            )
            connection.execute("INSERT INTO collated_values VALUES ('a'), ('B')")
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            with self.assertRaisesRegex(
                duckdb.NotImplementedException,
                "NATIVE_PLAN_UNAVAILABLE",
            ):
                connection.execute(
                    "PREPARE collated_order AS SELECT v FROM collated_values "
                    "WHERE v <> '' ORDER BY v LIMIT 10"
                )
        finally:
            connection.close()

    def test_renamed_direct_varchar_order_executes_with_hidden_rowid(self):
        connection = duckdb.connect(
            ":memory:",
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        try:
            connection.execute("CREATE TABLE arbitrary_words(payload VARCHAR)")
            connection.execute(
                "INSERT INTO arbitrary_words VALUES "
                "('z'), ('a' || chr(0) || 'b'), ('a'), (''), ('雪')"
            )
            sql = (
                "SELECT payload FROM arbitrary_words WHERE payload <> '' "
                "ORDER BY payload LIMIT 3"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(sql).fetchall()
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            connection.execute("SET tqex_string_dictionary_cache='auto'")
            self.assertEqual(connection.execute(sql).fetchall(), expected)
            status = dict(
                zip(
                    [item[0] for item in connection.execute(
                        "SELECT * FROM tqex_hook_status()"
                    ).description],
                    connection.fetchone(),
                )
            )
            self.assertEqual(status["selected_engine"], "tqex")
            self.assertEqual(status["native_physical_children"], 0)
            self.assertEqual(status["cpu_fallback_executions"], 0)
            self.assertFalse(status["lex_dictionary_cache_hit"])
            self.assertEqual(
                status["lex_dictionary_cache_reason"],
                "INELIGIBLE_SNAPSHOT",
            )
            connection.execute(
                "SET tqex_string_dictionary_cache='required'"
            )
            with self.assertRaisesRegex(
                duckdb.InvalidInputException,
                "LEX_CACHE_ADMISSION_UNAVAILABLE: INELIGIBLE_SNAPSHOT",
            ):
                connection.execute(sql)
        finally:
            connection.close()

    def test_clickbench_q24_wide_late_materialization_matches_duckdb_oracle(self):
        oracle, native, status = self._oracle_and_native_results(24)

        self._assert_query_result(24, oracle, native)
        self.assertEqual(len(native), 10)
        self.assertTrue(all(len(row) == 105 for row in native))
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_clickbench_q24_optimizer_keeps_only_url_eventtime_and_rowid_on_rhs(self):
        self._require_clickbench()
        plan_json = self.connection.execute(
            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
            [sqls[23]],
        ).fetchone()[0]
        plan = json.loads(plan_json)

        def find_operator(node, operator):
            if node.get("op") == operator:
                return node
            for child in node.get("children", []):
                found = find_operator(child, operator)
                if found is not None:
                    return found
            return None

        join = find_operator(plan, "JOIN")
        self.assertIsNotNone(join)
        self.assertEqual(join["params"]["join_type"], "SEMI")
        right = join["children"][1]
        self.assertEqual(right["op"], "TOP_N")
        right = right["children"][0]
        while right["op"] == "PROJECTION":
            right = right["children"][0]
        self.assertEqual(right["op"], "TABLE_SCAN")
        self.assertEqual(right["params"]["column_ids"], [13, 4, (1 << 64) - 1])

    def test_late_fetch_preserves_nested_values_and_transaction_local_rows(self):
        connection = duckdb.connect(
            ":memory:",
            config={
                "allow_unsigned_extensions": "true",
                "threads": "8",
                "memory_limit": "6GB",
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        try:
            connection.execute(
                "CREATE TABLE HITS("
                "EventTime TIMESTAMP, URL VARCHAR, payload VARCHAR, tags INTEGER[], "
                "fixed_values INTEGER[3], meta STRUCT(label VARCHAR, score INTEGER))"
            )
            connection.executemany(
                "INSERT INTO HITS VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        datetime(2020, 1, 3),
                        "https://google.example/later",
                        "later",
                        [3, 4],
                        [7, 8, 9],
                        {"label": "later", "score": 3},
                    ),
                    (
                        datetime(2020, 1, 2),
                        "https://example/google/middle",
                        None,
                        None,
                        None,
                        None,
                    ),
                    (
                        datetime(2019, 1, 1),
                        "https://example.invalid/other",
                        "filtered out",
                        [99],
                        [9, 9, 9],
                        {"label": "filtered", "score": 99},
                    ),
                ],
            )
            connection.execute("BEGIN TRANSACTION")
            connection.execute(
                "INSERT INTO HITS VALUES (?, ?, ?, ?, ?, ?)",
                [
                    datetime(2020, 1, 1),
                    "google-local",
                    "\u4e2d\u6587\x00payload",
                    [],
                    [1, 2, 3],
                    {"label": "\u672c\u5730", "score": 1},
                ],
            )
            sql = (
                "SELECT * FROM HITS WHERE URL LIKE '%google%' "
                "ORDER BY EventTime LIMIT 2"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            connection.execute("SET tqex_required=false")
            oracle = connection.execute(sql).fetchall()

            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            native = connection.execute(sql).fetchall()
            status_row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
            status = dict(
                zip([item[0] for item in connection.description], status_row)
            )

            self.assertEqual(native, oracle)
            self.assertEqual(native[0][2], "\u4e2d\u6587\x00payload")
            self.assertEqual(native[0][3], [])
            self.assertEqual(native[0][4], (1, 2, 3))
            self.assertEqual(native[0][5], {"label": "\u672c\u5730", "score": 1})
            self.assertIsNone(native[1][2])
            self.assertIsNone(native[1][3])
            self.assertIsNone(native[1][4])
            self.assertIsNone(native[1][5])
            self.assertEqual(status["selected_engine"], "tqex")
            self.assertEqual(status["support_code"], "SUPPORTED")
            self.assertEqual(status["native_physical_children"], 0)
            self.assertEqual(status["cpu_fallback_executions"], 0)

            descending = sql.replace("ORDER BY EventTime", "ORDER BY EventTime DESC")
            connection.execute("SET tqex_execution_mode='duckdb'")
            connection.execute("SET tqex_required=false")
            descending_oracle = connection.execute(descending).fetchall()
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_required=true")
            self.assertEqual(connection.execute(descending).fetchall(), descending_oracle)

            rejected_queries = {
                "arbitrary_wrapper": (
                    "SELECT lower(payload), tags FROM HITS "
                    "WHERE URL LIKE '%google%' ORDER BY EventTime LIMIT 2"
                ),
            }
            for name, rejected_sql in rejected_queries.items():
                with self.subTest(rejected=name):
                    with self.assertRaisesRegex(
                        duckdb.NotImplementedException, "NATIVE_PLAN_UNAVAILABLE"
                    ):
                        connection.execute(
                            f"PREPARE tqex_rejected_{name} AS {rejected_sql}"
                        )
            connection.execute("ROLLBACK")
        finally:
            connection.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q24_q25_q26_q27_match_oracle_in_required_gpu_mode(self):
        for qid in (24, 25, 26, 27):
            with self.subTest(qid=qid):
                oracle, native, status = self._oracle_and_native_results(
                    qid, mode="tqex-gpu", device="cuda:0"
                )
                self._assert_query_result(qid, oracle, native)
                self.assertEqual(status["requested_mode"], "tqex-gpu")
                self.assertEqual(status["selected_engine"], "tqex")
                self.assertEqual(status["support_code"], "SUPPORTED")
                self.assertEqual(status["native_physical_children"], 0)
                self.assertEqual(status["cpu_fallback_executions"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q24_q25_q26_q27_match_oracle_in_required_hybrid_cuda_mode(self):
        for qid in (24, 25, 26, 27):
            with self.subTest(qid=qid):
                oracle, native, status = self._oracle_and_native_results(
                    qid, mode="tqex-hybrid", device="cuda:0"
                )
                self._assert_query_result(qid, oracle, native)
                self.assertEqual(status["requested_mode"], "tqex-hybrid")
                self.assertEqual(status["selected_engine"], "tqex")
                self.assertEqual(status["support_code"], "SUPPORTED")
                self.assertEqual(status["native_physical_children"], 0)
                self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_clickbench_q27_matches_duckdb_oracle_in_required_native_mode(self):
        oracle, native, status = self._oracle_and_native_results(27)

        self.assertEqual(native, oracle)
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)
        self.assertGreaterEqual(status["native_query_executions"], 1)


class DuckdbNativeOrderedFilteredSourceContractTests(unittest.TestCase):
    def test_ordered_persistent_topn_is_query_agnostic_and_dictionary_bound(self):
        header = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "include"
            / "tqex"
            / "native_plan.hpp"
        ).read_text(encoding="utf-8")
        planner = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "native_plan.cpp"
        ).read_text(encoding="utf-8")
        physical = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")

        assert "ordered_persistent_topn_eligible" in header
        assert "CanUseOrderedPersistentTopNPlan" in planner
        planner_rule = planner.split(
            "bool CanUseOrderedPersistentTopNPlan", 1
        )[1].split("void ConfigureVarcharDictionaryRawRequirements", 1)[0]
        assert "TQEX_ROW_TOPN_MAX_WINDOW" in planner_rule
        assert "ordered_sort_keys" in planner_rule
        assert "ordered_output_sources" in planner_rule
        assert '"Q25"' not in planner_rule
        assert '"Q26"' not in planner_rule
        assert '"Q27"' not in planner_rule

        lower = planner.split("NativePlanCandidate LowerOrderedFilteredScan", 1)[1]
        lower = lower.split("const Expression *StripLateMaterializationWrapper", 1)[0]
        assert "ordered_output_sources" in lower
        assert "AddPrimaryScanVarcharDictionaryRequest" in lower

        assert "CanUseOrderedPersistentTopN" in physical
        ensure = physical.split(
            "void EnsureOrderedRowTopNProgram", 1
        )[1].split("class NativeScanMorsel", 1)[0]
        assert "persistent_keys.reserve" in ensure
        assert "BindRowTopNDictionary" in ensure
        assert "WarmVarcharDictionaryRequest" in ensure
        assert "bound_dictionary_sources" in ensure

    def test_numeric_single_key_ordered_scan_uses_bounded_resident_topn(self):
        source = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")

        self.assertIn("CanUseOrderedBoundedNumericTopN", source)
        self.assertIn("TQEX_BOUNDED_TOPN_MAX_WINDOW", source)
        self.assertIn("BoundedSortRowIndicesBatch", source)
        self.assertNotIn("CanUseClickBenchQ24", source)
        self.assertNotIn("CanUseClickBenchQ25", source)

    def test_persistent_q26_topn_uses_authoritative_dictionary_codes(self):
        source = (
            PROJECT_ROOT / "native" / "src" / "tqex_sort_c_api.cpp"
        ).read_text(encoding="utf-8")
        update = source.split("tqex_row_topn_state_update", 1)[1].split(
            "tqex_row_topn_state_finalize", 1
        )[0]

        finalize = source.split("tqex_row_topn_state_finalize", 1)[1]

        self.assertIn("PersistentTopNStorageMode", source)
        self.assertIn("AUTHORITATIVE_DICTIONARY", update)
        self.assertIn("dictionary_codes", source)
        self.assertIn("SameDictionaryDomain", source)
        self.assertIn("StableDictionaryWindow", source)
        self.assertIn("at::topk", source)
        self.assertIn("GatherDictionaryTopNColumn", update)
        self.assertIn("SortPersistentWindow", update)
        self.assertIn("tqex_row_topn_state_bind_dictionary", source)
        self.assertIn("payload_column_indices", source)
        self.assertIn("tqex_string_dictionary_state_export_selected", finalize)
        self.assertIn("authoritative dictionary sidecar is malformed", source)
        self.assertIn("invalid_codes.any().item<bool>()", source)
        self.assertIn("PersistentTopNStorageMode::RAW_STRING", source)
        self.assertNotIn("SearchPhrase", source)

    def test_q6_resident_cache_ledger_counts_selection_bytes_exactly(self):
        source = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")
        q6_accounting = source.split(
            "idx_t resident_byte_size = row_count;", 1
        )[1].split("void FlushOrdered", 1)[0]

        self.assertIn(
            "resident_byte_size += columns[column].ResidentByteSize()",
            q6_accounting,
        )
        self.assertIn("state.AdoptResidentBatch", q6_accounting)
        self.assertIn("ResidentCacheClass::COLUMN_PAGE", source)

    def test_dictionary_and_legacy_resident_caches_share_one_ledger(self):
        source = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")

        self.assertNotIn("owns_private_build", source)
        self.assertIn(
            "required - metrics.current_live_payload_bytes", source
        )
        self.assertIn("GetResidentVarcharDictionaryPolicy", source)
        self.assertIn("ResidentVarcharDictionaryPolicy::OFF", source)
        self.assertIn(
            "ThrowResidentVarcharDictionaryAdmissionUnavailable", source
        )
        self.assertIn("ResidentCacheClass::COLUMN_PAGE", source)
        self.assertIn("ResidentCacheClass::STAGE_SCAN", source)
        self.assertIn("ResidentCacheClass::JOINED_RESULT", source)
        self.assertGreaterEqual(source.count("reservation.Commit()"), 3)

    def test_required_dictionary_policy_waits_for_singleflight(self):
        source = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")
        initialize = source.split(
            "void InitializeVarcharDictionaryRequests", 1
        )[1].split("vector<ResidentQueryLiveReservation>", 1)[0]

        self.assertIn("ResidentVarcharDictionaryPolicy::REQUIRED", initialize)
        self.assertIn("runtime->build_lease.Wait()", initialize)
        self.assertIn("single-flight dictionary build", initialize)
        self.assertIn("varchar_dictionary_hit_mode = all_ready", initialize)

    def test_direct_varchar_dictionary_request_uses_hidden_physical_rowid(self):
        header = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "include"
            / "tqex"
            / "native_plan.hpp"
        ).read_text(encoding="utf-8")
        source = (
            PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
        ).read_text(encoding="utf-8")
        helper = source.split(
            "bool IsEligibleDirectBaseVarcharDictionarySource", 1
        )[1].split("bool TryMapLinearAggregateScalarType", 1)[0]

        self.assertIn("struct NativeVarcharDictionaryRequest", header)
        self.assertIn("idx_t output_source", header)
        self.assertIn("idx_t rowid_source", header)
        self.assertIn("ColumnIndex physical_column", header)
        self.assertIn("NativeVarcharDictionaryScanKind::PRIMARY_SCAN", helper)
        self.assertIn("COLUMN_IDENTIFIER_ROW_ID", helper)
        self.assertIn("LogicalType::ROW_TYPE", helper)
        self.assertIn("column.ChildIndexCount() != 0", helper)
        self.assertIn("column.IsVirtualColumn()", helper)
        self.assertIn(".Generated()", helper)
        self.assertIn("StringType::GetCollation", source)
        self.assertIn("collation.empty() || collation == \"binary\"", source)
        self.assertIn("request.bound_collation = std::move(collation)", helper)
        self.assertIn("plan.scan->column_ids.emplace_back", helper)
        self.assertIn("plan.scan->output_types.push_back", helper)
        self.assertIn("bind_columns.push_back", helper)
        self.assertIn("plan.runtime_input_count++", helper)
        self.assertIn(
            "!plan.varchar_dictionary_requests.empty()", source
        )
        self.assertNotIn("SearchPhrase", helper)
        self.assertNotIn("hits", helper.lower())

    def test_late_materialized_rhs_rejects_unused_or_duplicate_scan_columns(self):
        source = (
            PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
        ).read_text(encoding="utf-8")

        self.assertIn(
            "required_right_column_count != NativeScanColumnCount(right_get)", source
        )
        self.assertIn(
            "native late-materialized narrow scan exposes an unused column", source
        )
        self.assertIn(
            "native late-materialized narrow scan exposes a duplicate column", source
        )


if __name__ == "__main__":
    unittest.main()
