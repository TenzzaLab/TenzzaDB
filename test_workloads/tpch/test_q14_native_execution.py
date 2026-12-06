import os
import sys
import unittest
from pathlib import Path

import duckdb
import torch

from test_workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH
from test_workloads.tpch.queries import load_tpch_queries


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SF1_DATABASE = PROJECT_ROOT / "test_workloads" / "tpch" / "tpch-sf1.duckdb"
TQEX_EXTENSION = (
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
LIBTORCH_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME


class TpchQ14NativeExecutionTests(unittest.TestCase):
    def setUp(self):
        for required in (SF1_DATABASE, TQEX_EXTENSION, LIBTORCH_LIBRARY, TPCH_EXTENSION_PATH):
            if not Path(required).is_file():
                self.skipTest(f"required Q14 fixture is missing: {required}")
        self.previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_LIBRARY)
        self.query = load_tpch_queries(TPCH_EXTENSION_PATH)[13].sql
        self.connection = duckdb.connect(
            str(SF1_DATABASE),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        if sys.platform.startswith("linux"):
            from tqex.connection import _export_duckdb_symbols

            _export_duckdb_symbols()
        extension = str(TQEX_EXTENSION).replace("'", "''")
        self.connection.execute(f"LOAD '{extension}'")

    def tearDown(self):
        if hasattr(self, "connection"):
            self.connection.close()
        if self.previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = self.previous_library

    def _status(self):
        row = self.connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in self.connection.description], row))

    def _oracle_and_native(self, mode, device):
        self.connection.execute("SET tqex_execution_mode='duckdb'")
        self.connection.execute("SET tqex_required=false")
        oracle = self.connection.execute(self.query).fetchone()

        self.connection.execute(f"SET tqex_execution_mode='{mode}'")
        self.connection.execute(f"SET tqex_device='{device}'")
        self.connection.execute("SET tqex_required=true")
        first = self.connection.execute(self.query).fetchone()
        native = self.connection.execute(self.query).fetchone()
        self.assertEqual(native, first)
        return oracle, native, self._status()

    def _assert_exact_native(self, mode, device):
        oracle, native, status = self._oracle_and_native(mode, device)

        self.assertIsNotNone(oracle)
        self.assertIsNotNone(native)
        self.assertAlmostEqual(native[0], oracle[0], places=12)
        self.assertEqual(status["requested_mode"], mode)
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertIn("persistent native ATen", status["support_message"])
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)
        self.assertGreaterEqual(status["native_query_executions"], 1)
        self.assertTrue(status["joined_result_cache_hit"])
        self.assertGreater(status["joined_result_cache_bytes"], 0)

    def test_q14_matches_duckdb_oracle_in_required_native_cpu_mode(self):
        self._assert_exact_native("tqex-hybrid", "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_q14_matches_duckdb_oracle_in_required_gpu_mode(self):
        self._assert_exact_native("tqex-gpu", "cuda:0")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_q14_matches_duckdb_oracle_in_required_hybrid_cuda_mode(self):
        self._assert_exact_native("tqex-hybrid", "cuda:0")


if __name__ == "__main__":
    unittest.main()
