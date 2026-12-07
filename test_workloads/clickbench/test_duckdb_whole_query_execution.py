import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import torch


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
NATIVE_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"


class DuckdbWholeQueryExecutionTests(unittest.TestCase):
    def setUp(self):
        if not EXTENSION_PATH.is_file():
            self.skipTest("DuckDB extension has not been built")
        self.environment = patch.dict(
            os.environ,
            {
                "TQEX_LIBTORCH_LIBRARY": str(NATIVE_LIBRARY),
            },
            clear=False,
        )
        self.environment.start()
        self.connection = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "8"})
        self.connection.execute(f"LOAD '{EXTENSION_PATH}'")
        self.connection.execute("SET tqex_device='cpu'")

    def tearDown(self):
        if hasattr(self, "connection"):
            self.connection.close()
        if hasattr(self, "environment"):
            self.environment.stop()

    def require_native_aggregate_backend(self):
        if not NATIVE_LIBRARY.is_file():
            self.skipTest("LibTorch aggregate backend has not been built")

    def status(self):
        row = self.connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in self.connection.description], row))

    def test_constant_query_runs_as_childless_whole_query_in_both_tqex_modes(self):
        for mode in ("tqex-gpu", "tqex-hybrid"):
            with self.subTest(mode=mode):
                self.connection.execute(f"SET tqex_execution_mode='{mode}'")
                self.connection.execute("SET tqex_required=true")
                self.assertEqual(self.connection.execute("SELECT 40 + 2 AS answer").fetchone(), (42,))
                status = self.status()
                self.assertEqual(status["requested_mode"], mode)
                self.assertEqual(status["selected_engine"], "tqex")
                self.assertEqual(status["support_code"], "SUPPORTED")
                self.assertEqual(status["native_physical_children"], 0)

    def test_prepared_constant_query_reuses_childless_native_plan(self):
        self.connection.execute("SET tqex_execution_mode='tqex-gpu'")
        self.connection.execute("SET tqex_required=true")
        self.connection.execute("PREPARE constant_stmt AS SELECT 42")
        self.assertEqual(self.connection.execute("EXECUTE constant_stmt").fetchone(), (42,))
        self.assertEqual(self.connection.execute("EXECUTE constant_stmt").fetchone(), (42,))
        status = self.status()
        self.assertEqual(status["native_query_plans"], 1)
        self.assertEqual(status["native_query_executions"], 2)
        self.assertEqual(status["native_physical_children"], 0)

    def test_auto_mode_selects_whole_query_tqex_for_supported_constant(self):
        self.connection.execute("SET tqex_execution_mode='auto'")
        self.assertEqual(self.connection.execute("SELECT 'tqex' AS engine").fetchone(), ("tqex",))
        status = self.status()
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")

    def test_empty_result_is_emitted_without_duckdb_children(self):
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        self.assertEqual(self.connection.execute("SELECT 42 WHERE FALSE").fetchall(), [])
        status = self.status()
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["native_physical_children"], 0)

    def test_plan_export_internal_optimizer_does_not_replace_outer_query(self):
        self.connection.execute("SET tqex_execution_mode='auto'")
        payload = self.connection.execute(
            "SELECT tqex_plan_json FROM get_tqex_plan_json('SELECT 42', enable_optimizer := true)"
        ).fetchone()[0]
        self.assertEqual(json.loads(payload)["op"], "PROJECTION")
        status = self.status()
        self.assertEqual(status["selected_engine"], "duckdb")
        self.assertEqual(status["native_query_executions"], 0)

    def test_hybrid_mode_runs_nullable_count_as_childless_scan_plan(self):
        self.require_native_aggregate_backend()
        self.connection.execute("CREATE TABLE count_values(a INTEGER)")
        self.connection.execute("INSERT INTO count_values VALUES (1), (NULL), (3)")
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        self.assertEqual(self.connection.execute("SELECT COUNT(a) FROM count_values").fetchone(), (2,))
        status = self.status()
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_hybrid_count_star_uses_native_aten_pushed_filter(self):
        self.require_native_aggregate_backend()
        self.connection.execute("CREATE TABLE count_values(a INTEGER)")
        self.connection.execute("INSERT INTO count_values VALUES (1), (2), (3), (NULL)")
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM count_values WHERE a > 1").fetchone(),
            (2,),
        )
        status = self.status()
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")

    def test_hybrid_string_contains_filter_runs_in_aten(self):
        self.connection.execute("CREATE TABLE text_values(s VARCHAR)")
        self.connection.execute("INSERT INTO text_values VALUES ('google'), ('other'), (NULL)")
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        self.assertEqual(
            self.connection.execute(
                "SELECT COUNT(*) FROM text_values WHERE s LIKE '%google%'"
            ).fetchone(),
            (1,),
        )
        self.assertEqual(self.status()["selected_engine"], "tqex")

    def test_hybrid_filtered_projection_preserves_residual_in_and_or(self):
        self.require_native_aggregate_backend()
        self.connection.execute("CREATE TABLE residual_values(id BIGINT, a INTEGER, b BIGINT)")
        self.connection.execute(
            "INSERT INTO residual_values VALUES "
            "(1,-1,0),(2,6,7),(3,6,8),(4,0,0),(5,NULL,0),(6,-1,NULL),(7,6,-4)"
        )
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        cases = [
            ("SELECT id FROM residual_values WHERE a IN (-1,6) AND b>=-3 AND b<=7",
             [(1,), (2,)]),
            # Project away both predicate inputs: FILTER projection_map must
            # not make its remaining column bind to the wrong scan slot.
            ("SELECT id FROM residual_values WHERE a=-1 OR b=7", [(1,), (2,), (6,)]),
            ("SELECT b,id FROM residual_values WHERE (a=-1 OR b=7) AND b IS NOT NULL",
             [(0, 1), (7, 2)]),
            ("SELECT id FROM residual_values WHERE a IS NULL AND b<>2", [(5,)]),
            ("SELECT id FROM residual_values WHERE b IS NOT NULL", [(1,), (2,), (3,), (4,), (5,), (7,)]),
        ]
        for query, expected in cases:
            with self.subTest(query=query):
                self.assertCountEqual(self.connection.execute(query).fetchall(), expected)
                status = self.status()
                self.assertEqual(status["selected_engine"], "tqex")
                self.assertEqual(status["native_physical_children"], 0)
                self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_pure_gpu_rejects_explicit_cpu_device(self):
        self.require_native_aggregate_backend()
        self.connection.execute("CREATE TABLE count_values(a INTEGER)")
        self.connection.execute("INSERT INTO count_values VALUES (1), (2)")
        self.connection.execute("SET tqex_execution_mode='tqex-gpu'")
        self.connection.execute("SET tqex_required=true")
        with self.assertRaisesRegex(Exception, "GPU_IMPLEMENTATION_UNAVAILABLE"):
            self.connection.execute("SELECT COUNT(a) FROM count_values").fetchone()
        self.assertEqual(self.status()["support_code"], "GPU_IMPLEMENTATION_UNAVAILABLE")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_pure_gpu_runs_filter_projection_and_aggregate_in_aten(self):
        self.connection.execute("CREATE TABLE gpu_values(a INTEGER)")
        self.connection.execute("INSERT INTO gpu_values VALUES (1), (2), (3), (NULL)")
        self.connection.execute("SET tqex_execution_mode='tqex-gpu'")
        self.connection.execute("SET tqex_device='cuda:0'")
        self.connection.execute("SET tqex_required=true")
        self.assertEqual(
            self.connection.execute(
                "SELECT AVG(a + 1), SUM(CAST(a AS DOUBLE) + 1.0) "
                "FROM gpu_values WHERE a >= 2"
            ).fetchone(),
            (3.5, 7.0),
        )
        status = self.status()
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["native_physical_children"], 0)

    def test_prepared_hybrid_count_reuses_childless_scan_plan(self):
        self.require_native_aggregate_backend()
        self.connection.execute("CREATE TABLE count_values(a INTEGER)")
        self.connection.execute("INSERT INTO count_values VALUES (1), (NULL), (3)")
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        self.connection.execute("PREPARE count_stmt AS SELECT COUNT(a) FROM count_values")
        self.assertEqual(self.connection.execute("EXECUTE count_stmt").fetchone(), (2,))
        self.assertEqual(self.connection.execute("EXECUTE count_stmt").fetchone(), (2,))
        status = self.status()
        self.assertEqual(status["native_query_plans"], 1)
        self.assertEqual(status["native_query_executions"], 2)

    def test_hybrid_count_preserves_empty_and_all_null_semantics(self):
        self.require_native_aggregate_backend()
        self.connection.execute("CREATE TABLE count_values(a INTEGER)")
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM count_values").fetchone(), (0,))
        self.connection.execute("INSERT INTO count_values VALUES (NULL), (NULL)")
        self.assertEqual(self.connection.execute("SELECT COUNT(a) FROM count_values").fetchone(), (0,))

    def test_statistics_folded_count_runs_as_childless_expression_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = str(Path(temporary_directory) / "counted.duckdb")
            setup = duckdb.connect(
                database_path,
                config={"allow_unsigned_extensions": "true", "threads": "8"},
            )
            setup.execute(f"LOAD '{EXTENSION_PATH}'")
            setup.execute("SET tqex_execution_mode='duckdb'")
            setup.execute("CREATE TABLE counted AS SELECT i FROM range(100) r(i)")
            setup.execute("CHECKPOINT")
            setup.close()

            connection = duckdb.connect(
                database_path,
                config={"allow_unsigned_extensions": "true", "threads": "8"},
            )
            connection.execute(f"LOAD '{EXTENSION_PATH}'")
            connection.execute("SET tqex_execution_mode='tqex-gpu'")
            connection.execute("SET tqex_required=true")
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM counted").fetchone(), (100,))
            row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
            status = dict(zip([item[0] for item in connection.description], row))
            connection.close()
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["native_physical_children"], 0)


if __name__ == "__main__":
    unittest.main()
