import tempfile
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


class DuckdbExecutionModeTests(unittest.TestCase):
    def setUp(self):
        if not EXTENSION_PATH.is_file():
            self.skipTest("DuckDB extension has not been built")
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = str(Path(self.temporary_directory.name) / "modes.duckdb")
        self.connection = duckdb.connect(
            self.database_path,
            config={"allow_unsigned_extensions": "true", "threads": "8"},
        )
        self.connection.execute(f"LOAD '{EXTENSION_PATH}'")

    def tearDown(self):
        if hasattr(self, "connection"):
            self.connection.close()
        if hasattr(self, "temporary_directory"):
            self.temporary_directory.cleanup()

    def status(self, connection=None):
        connection = connection or self.connection
        row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in connection.description], row))

    def test_mode_settings_are_connection_local(self):
        other = duckdb.connect(
            self.database_path,
            config={"allow_unsigned_extensions": "true", "threads": "8"},
        )
        try:
            self.connection.execute("SET tqex_execution_mode='duckdb'")
            self.connection.execute("SET tqex_device='cpu'")
            self.connection.execute("SET tqex_expression_fusion='off'")
            self.connection.execute("SET tqex_grouped_update_many='off'")
            other.execute("SET tqex_execution_mode='auto'")
            other.execute("SET tqex_device='cuda:1'")
            other.execute("SET tqex_expression_fusion='required'")
            other.execute("SET tqex_grouped_update_many='required'")
            self.assertEqual(
                self.connection.execute("SELECT current_setting('tqex_execution_mode')").fetchone()[0],
                "duckdb",
            )
            self.assertEqual(
                other.execute("SELECT current_setting('tqex_execution_mode')").fetchone()[0],
                "auto",
            )
            self.assertEqual(
                self.connection.execute("SELECT current_setting('tqex_device')").fetchone()[0],
                "cpu",
            )
            self.assertEqual(
                other.execute("SELECT current_setting('tqex_device')").fetchone()[0],
                "cuda:1",
            )
            self.assertEqual(
                self.connection.execute(
                    "SELECT current_setting('tqex_expression_fusion')"
                ).fetchone()[0],
                "off",
            )
            self.assertEqual(
                other.execute(
                    "SELECT current_setting('tqex_expression_fusion')"
                ).fetchone()[0],
                "required",
            )
            self.assertEqual(
                self.connection.execute(
                    "SELECT current_setting('tqex_grouped_update_many')"
                ).fetchone()[0],
                "off",
            )
            self.assertEqual(
                other.execute(
                    "SELECT current_setting('tqex_grouped_update_many')"
                ).fetchone()[0],
                "required",
            )
        finally:
            other.close()

    def test_invalid_mode_is_rejected_when_set(self):
        with self.assertRaisesRegex(Exception, "duckdb.*tqex-gpu.*tqex-hybrid.*auto"):
            self.connection.execute("SET tqex_execution_mode='partial'")

    def test_invalid_device_is_rejected_when_set(self):
        with self.assertRaisesRegex(Exception, "auto, cpu, or cuda:N"):
            self.connection.execute("SET tqex_device='gpu'")

    def test_invalid_expression_fusion_policy_is_rejected_when_set(self):
        with self.assertRaisesRegex(Exception, "off, auto, or required"):
            self.connection.execute("SET tqex_expression_fusion='cuda-only'")

    def test_invalid_grouped_update_many_policy_is_rejected_when_set(self):
        with self.assertRaisesRegex(Exception, "off, auto, or required"):
            self.connection.execute("SET tqex_grouped_update_many='cuda-only'")

    def test_cuda_graph_defaults_to_auto_and_explicit_policies_remain_valid(self):
        self.assertEqual(
            self.connection.execute(
                "SELECT current_setting('tqex_cuda_graph')"
            ).fetchone()[0],
            "auto",
        )
        self.assertEqual(self.status()["cuda_graph_policy"], "auto")
        for policy in ("off", "auto"):
            self.connection.execute(f"SET tqex_cuda_graph='{policy}'")
            self.assertEqual(
                self.connection.execute(
                    "SELECT current_setting('tqex_cuda_graph')"
                ).fetchone()[0],
                policy,
            )
        # REQUIRED is accepted, but an unrelated CPU query is deliberately
        # ineligible and would fail closed before current_setting can run.
        self.connection.execute("SET tqex_cuda_graph='required'")
        self.connection.execute("SET tqex_cuda_graph='auto'")

    def test_invalid_cuda_graph_policy_is_rejected_when_set(self):
        with self.assertRaisesRegex(Exception, "off, auto, or required"):
            self.connection.execute("SET tqex_cuda_graph='cuda-only'")

    def test_duckdb_mode_does_not_capture_or_wrap_queries(self):
        self.connection.execute("CREATE TABLE t(a INTEGER)")
        self.connection.execute("INSERT INTO t VALUES (1), (2), (3)")
        self.connection.execute("SET tqex_execution_mode='duckdb'")
        before = self.status()
        self.assertEqual(self.connection.execute("SELECT SUM(a) FROM t").fetchone()[0], 6)
        after = self.status()
        self.assertEqual(after["requested_mode"], "duckdb")
        self.assertEqual(after["selected_engine"], "duckdb")
        self.assertEqual(after["support_code"], "MODE_DUCKDB")
        self.assertEqual(after["native_physical_children"], 0)
        for counter in ("captured_plans", "finalized_plans", "physical_handoffs", "cpu_fallback_executions"):
            self.assertEqual(after[counter], before[counter])

    def test_explicit_tqex_modes_reject_queries_without_a_complete_native_plan(self):
        self.connection.execute("CREATE TABLE t(a INTEGER)")
        self.connection.execute("INSERT INTO t VALUES (1), (2), (3)")
        for mode in ("tqex-gpu", "tqex-hybrid"):
            with self.subTest(mode=mode):
                self.connection.execute(f"SET tqex_execution_mode='{mode}'")
                with self.assertRaisesRegex(Exception, "NATIVE_PLAN_UNAVAILABLE"):
                    self.connection.execute("SELECT a FROM t ORDER BY a").fetchall()
                status = self.status()
                self.assertEqual(status["requested_mode"], mode)
                self.assertEqual(status["selected_engine"], "none")
                self.assertEqual(status["support_code"], "UNSUPPORTED_EXPRESSION")
                self.assertEqual(status["native_physical_children"], 0)

    def test_auto_required_rejects_whole_query_duckdb_fallback(self):
        self.connection.execute("CREATE TABLE t(a INTEGER)")
        self.connection.execute("INSERT INTO t VALUES (1), (2), (3)")
        self.connection.execute("SET tqex_execution_mode='auto'")
        self.connection.execute("SET tqex_required=true")
        with self.assertRaisesRegex(Exception, "NATIVE_PLAN_UNAVAILABLE"):
            self.connection.execute("SELECT a FROM t ORDER BY a").fetchall()
        status = self.status()
        self.assertEqual(status["requested_mode"], "auto")
        self.assertEqual(status["selected_engine"], "none")
        self.assertEqual(status["support_code"], "UNSUPPORTED_EXPRESSION")

    def test_auto_mode_falls_back_to_plain_duckdb_without_tqex_wrapper(self):
        self.connection.execute("CREATE TABLE t(a INTEGER)")
        self.connection.execute("INSERT INTO t VALUES (1), (2), (3)")
        self.connection.execute("SET tqex_execution_mode='auto'")
        self.connection.execute("SET tqex_required=false")
        before = self.status()
        self.assertEqual(
            self.connection.execute("SELECT a FROM t ORDER BY a").fetchall(),
            [(1,), (2,), (3,)],
        )
        after = self.status()
        self.assertEqual(after["requested_mode"], "auto")
        self.assertEqual(after["selected_engine"], "duckdb")
        self.assertEqual(after["support_code"], "UNSUPPORTED_EXPRESSION")
        self.assertEqual(after["physical_handoffs"], before["physical_handoffs"])
        self.assertEqual(after["cpu_fallback_executions"], before["cpu_fallback_executions"])

    def test_status_reports_the_eight_core_resource_cap(self):
        self.assertEqual(self.status()["max_cpu_cores"], 8)


if __name__ == "__main__":
    unittest.main()
