import os
import unittest
from pathlib import Path

import duckdb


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


class DuckdbHookTests(unittest.TestCase):
    def setUp(self):
        required = os.environ.get("TQEX_TEST_DUCKDB_HOOK_REQUIRED") == "1"
        if not EXTENSION_PATH.is_file():
            if required:
                self.fail(f"DuckDB extension is missing: {EXTENSION_PATH}")
            self.skipTest("DuckDB extension has not been built")
        self.connection = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "8"})
        self.connection.execute(f"LOAD '{EXTENSION_PATH}'")

    def tearDown(self):
        if hasattr(self, "connection"):
            self.connection.close()

    def test_optimizer_hook_captures_plan_and_preserves_cpu_result(self):
        self.connection.execute("CREATE TABLE hits(a INTEGER)")
        self.connection.execute("INSERT INTO hits VALUES (1), (2), (3)")
        self.connection.execute("PREPARE status_stmt AS SELECT * FROM tqex_hook_status()")

        first_status = self.connection.execute("EXECUTE status_stmt").fetchone()
        columns = [item[0] for item in self.connection.description]
        first_status_by_name = dict(zip(columns, first_status))
        second_status = self.connection.execute("EXECUTE status_stmt").fetchone()
        second_status_by_name = dict(zip([item[0] for item in self.connection.description], second_status))
        result = self.connection.execute("SELECT SUM(a) FROM hits").fetchone()[0]
        third_status = self.connection.execute("EXECUTE status_stmt").fetchone()
        third_status_by_name = dict(zip([item[0] for item in self.connection.description], third_status))
        empty_result = self.connection.execute("SELECT a FROM hits WHERE FALSE").fetchall()
        fourth_status = self.connection.execute("EXECUTE status_stmt").fetchone()
        fourth_status_by_name = dict(zip([item[0] for item in self.connection.description], fourth_status))

        self.assertEqual(result, 6)
        self.assertIsNotNone(first_status)
        self.assertIsNotNone(second_status)
        self.assertIsNotNone(third_status)
        self.assertEqual(empty_result, [])
        self.assertIsNotNone(fourth_status)
        self.assertEqual(first_status_by_name, second_status_by_name)
        self.assertEqual(third_status_by_name["captured_plans"], second_status_by_name["captured_plans"] + 1)
        self.assertEqual(third_status_by_name["finalized_plans"], second_status_by_name["finalized_plans"] + 1)
        self.assertEqual(
            third_status_by_name["physical_handoffs"],
            second_status_by_name["physical_handoffs"] + 1,
        )
        self.assertEqual(
            third_status_by_name["cpu_fallback_executions"], second_status_by_name["cpu_fallback_executions"]
        )
        self.assertEqual(
            third_status_by_name["native_query_plans"],
            second_status_by_name["native_query_plans"] + 1,
        )
        self.assertEqual(
            third_status_by_name["native_query_executions"],
            second_status_by_name["native_query_executions"] + 1,
        )
        self.assertEqual(third_status_by_name["selected_engine"], "tqex")
        self.assertIn("HASH_GROUP_BY", third_status_by_name["last_plan_json"])
        self.assertEqual(fourth_status_by_name["captured_plans"], third_status_by_name["captured_plans"] + 1)
        self.assertEqual(fourth_status_by_name["finalized_plans"], third_status_by_name["finalized_plans"] + 1)
        self.assertEqual(fourth_status_by_name["physical_handoffs"], third_status_by_name["physical_handoffs"] + 1)
        self.assertEqual(
            fourth_status_by_name["cpu_fallback_executions"],
            third_status_by_name["cpu_fallback_executions"],
        )
        self.assertEqual(
            fourth_status_by_name["native_query_plans"], third_status_by_name["native_query_plans"] + 1
        )
        self.assertEqual(
            fourth_status_by_name["native_query_executions"],
            third_status_by_name["native_query_executions"] + 1,
        )
        self.assertEqual(fourth_status_by_name["selected_engine"], "tqex")
        self.assertTrue(first_status_by_name["physical_handoff_enabled"])


if __name__ == "__main__":
    unittest.main()
