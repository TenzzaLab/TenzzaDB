import json
import os
import unittest
from datetime import datetime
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
LIBTORCH_PATH = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
CLICKBENCH_1M_PATH = PROJECT_ROOT / "test_workloads" / "TPCH" / "generate_data" / "clickbench-small-1000000.duckdb"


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

    def test_clickbench_q25_matches_duckdb_oracle_in_required_native_mode(self):
        oracle, native, status = self._oracle_and_native_results(25)

        self._assert_query_result(25, oracle, native)
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)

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

            rejected_queries = {
                "descending": (
                    "SELECT * FROM HITS WHERE URL LIKE '%google%' "
                    "ORDER BY EventTime DESC LIMIT 2"
                ),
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
