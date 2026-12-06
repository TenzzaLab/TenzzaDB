import os
import unittest
from pathlib import Path

import duckdb

from test_workloads.clickbench.info.sqls import sqls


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
CLICKBENCH_PATH = PROJECT_ROOT / "test_workloads" / "clickbench" / "generate_data" / "clickbench-small-100000.duckdb"


class DuckdbNativeFilteredScanPlanTests(unittest.TestCase):
    def setUp(self):
        if not EXTENSION_PATH.is_file():
            self.skipTest("DuckDB extension has not been built")
        if not LIBTORCH_PATH.is_file():
            self.skipTest("LibTorch backend has not been built")
        if not CLICKBENCH_PATH.is_file():
            self.skipTest("ClickBench database has not been prepared")
        self.previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
        self.connection = duckdb.connect(
            str(CLICKBENCH_PATH),
            config={"allow_unsigned_extensions": "true", "threads": "8"},
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        self.connection.execute(f"LOAD '{extension}'")

    def tearDown(self):
        if hasattr(self, "connection"):
            self.connection.close()
        if self.previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = self.previous_library

    def status(self):
        row = self.connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in self.connection.description], row))

    def test_clickbench_q20_prepares_as_childless_filtered_scan(self):
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        self.connection.execute("PREPARE q20_filtered AS " + sqls[19])

        status = self.status()
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["support_plan_path"], "PREPARE/PROJECTION/GET")
        self.assertGreaterEqual(status["captured_plans"], 1)
        self.assertGreaterEqual(status["finalized_plans"], 1)
        self.assertGreaterEqual(status["native_query_plans"], 1)
        self.assertEqual(status["native_query_executions"], 0)
        self.assertEqual(status["native_physical_children"], 0)

    def test_clickbench_q20_rejects_projection_expressions(self):
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        with self.assertRaisesRegex(Exception, "UNSUPPORTED_EXPRESSION"):
            self.connection.execute("PREPARE q20_bad AS SELECT UserID + 1 FROM hits WHERE UserID = 435090932899640449")

        status = self.status()
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["support_code"], "UNSUPPORTED_EXPRESSION")
        self.assertEqual(status["native_query_executions"], 0)

    def test_clickbench_q20_executes_and_matches_duckdb_oracle(self):
        self.connection.execute("SET tqex_execution_mode='duckdb'")
        oracle = self.connection.execute(sqls[19]).fetchall()

        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        result = self.connection.execute(sqls[19]).fetchall()

        self.assertEqual(result, oracle)
        status = self.status()
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_filtered_scan_streams_more_than_one_duckdb_output_chunk(self):
        self.connection.execute("DROP TABLE IF EXISTS filtered_output")
        self.connection.execute("CREATE TEMP TABLE filtered_output(value BIGINT)")
        self.connection.execute(
            "INSERT INTO filtered_output "
            "SELECT CASE WHEN range < 3000 THEN 1 ELSE 2 END FROM range(5000)"
        )
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")

        result = self.connection.execute(
            "SELECT value FROM filtered_output WHERE value = 1"
        ).fetchall()

        self.assertEqual(len(result), 3000)
        self.assertTrue(all(row == (1,) for row in result))
        self.assertEqual(self.status()["native_physical_children"], 0)


if __name__ == "__main__":
    unittest.main()
