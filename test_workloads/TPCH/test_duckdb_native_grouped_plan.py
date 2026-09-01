import json
import os
import sys
import unittest
from pathlib import Path

import duckdb
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test_workloads.tpch.queries import load_tpch_queries
from test_workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH
from test_workloads.TPCH.info.sqls import sqls as clickbench_sqls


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
SF1_DATABASE = PROJECT_ROOT / "test_workloads" / "tpch" / "tpch-sf1.duckdb"
CLICKBENCH_1M_DATABASE = (
    PROJECT_ROOT
    / "test_workloads"
    / "TPCH"
    / "generate_data"
    / "clickbench-small-1000000.duckdb"
)


class DuckdbNativeGroupedPlanTests(unittest.TestCase):
    def setUp(self):
        if not EXTENSION_PATH.is_file():
            self.skipTest("DuckDB extension has not been built")
        if not LIBTORCH_PATH.is_file():
            self.skipTest("LibTorch backend has not been built")
        if not SF1_DATABASE.is_file():
            self.skipTest("TPC-H SF1 database has not been prepared")
        self.previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
        self.connection = self._open_connection(SF1_DATABASE)

    def tearDown(self):
        if hasattr(self, "connection"):
            self.connection.close()
        if self.previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = self.previous_library

    def _open_connection(self, db_path):
        connection = duckdb.connect(
            str(db_path),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "8",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        return connection

    def _status(self):
        row = self.connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in self.connection.description], row))

    def _tpch_sql(self, qid):
        return load_tpch_queries(TPCH_EXTENSION_PATH)[qid - 1].sql

    def _plan_for(self, qid):
        return json.loads(
            self.connection.execute(
                "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                [self._tpch_sql(qid)],
            ).fetchone()[0]
        )

    def test_tpch_q13_keeps_the_nested_grouped_order_by_shape(self):
        plan = self._plan_for(13)

        self.assertEqual(plan["op"], "ORDER_BY")
        self.assertEqual(len(plan["params"]["orders"]), 2)
        self.assertEqual(plan["children"][0]["op"], "PROJECTION")
        self.assertEqual(plan["children"][0]["children"][0]["op"], "HASH_GROUP_BY")
        self.assertEqual(plan["children"][0]["children"][0]["children"][0]["op"], "PROJECTION")
        self.assertEqual(
            plan["children"][0]["children"][0]["children"][0]["children"][0]["op"],
            "HASH_GROUP_BY",
        )
        self.assertIn("custdist", json.dumps(plan))
        self.assertIn("c_count", json.dumps(plan))

    def test_clickbench_q8_grouped_runtime_remains_childless_and_exact(self):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        target = self._open_connection(CLICKBENCH_1M_DATABASE)
        oracle = duckdb.connect(
            str(CLICKBENCH_1M_DATABASE),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "8",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        try:
            target.execute("SET tqex_execution_mode='tqex-hybrid'")
            target.execute("SET tqex_device='cpu'")
            target.execute("SET tqex_required=true")
            expected = oracle.execute(clickbench_sqls[7]).fetchall()
            actual = target.execute(clickbench_sqls[7]).fetchall()
            self.assertEqual(actual, expected)
            row = target.execute("SELECT * FROM tqex_hook_status()").fetchone()
            status = dict(zip([item[0] for item in target.description], row))
            self.assertEqual(status["selected_engine"], "tqex")
            self.assertEqual(status["support_code"], "SUPPORTED")
            self.assertEqual(status["native_physical_children"], 0)
            self.assertEqual(status["cpu_fallback_executions"], 0)
        finally:
            oracle.close()
            target.close()

    def _assert_clickbench_grouped_queries_exact(self, qids, mode, device):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        target = self._open_connection(CLICKBENCH_1M_DATABASE)
        oracle = duckdb.connect(
            str(CLICKBENCH_1M_DATABASE),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "8",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        try:
            target.execute(f"SET tqex_execution_mode='{mode}'")
            target.execute(f"SET tqex_device='{device}'")
            target.execute("SET tqex_required=true")
            for qid in qids:
                with self.subTest(qid=qid, mode=mode):
                    expected = oracle.execute(clickbench_sqls[qid - 1]).fetchall()
                    actual = target.execute(clickbench_sqls[qid - 1]).fetchall()
                    self.assertEqual(actual, expected)
                    row = target.execute("SELECT * FROM tqex_hook_status()").fetchone()
                    status = dict(zip([item[0] for item in target.description], row))
                    self.assertEqual(status["selected_engine"], "tqex")
                    self.assertEqual(status["support_code"], "SUPPORTED")
                    self.assertEqual(status["native_physical_children"], 0)
                    self.assertEqual(status["cpu_fallback_executions"], 0)
        finally:
            oracle.close()
            target.close()

    def test_clickbench_q9_q10_q16_sparse_grouped_topn_is_exact_on_cpu(self):
        self._assert_clickbench_grouped_queries_exact(
            (9, 10, 16), "tqex-hybrid", "cpu"
        )

    def test_sparse_grouped_topn_preserves_one_null_group(self):
        connection = duckdb.connect(
            config={"allow_unsigned_extensions": "true", "threads": "4", "memory_limit": "6GB"}
        )
        try:
            extension = str(EXTENSION_PATH).replace("'", "''")
            connection.execute(f"LOAD '{extension}'")
            connection.execute("CREATE TABLE nullable_groups(k BIGINT)")
            connection.execute(
                "INSERT INTO nullable_groups VALUES "
                "(NULL), (-9223372036854775808), (NULL), (1234567890123), "
                "(-9223372036854775808), (NULL)"
            )
            query = (
                "SELECT k, COUNT(*) AS c FROM nullable_groups "
                "GROUP BY k ORDER BY c DESC LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            actual = connection.execute(query).fetchall()
            self.assertEqual(actual, expected)
            self.assertEqual(
                actual,
                [(None, 3), (-9223372036854775808, 2), (1234567890123, 1)],
            )
            row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
            status = dict(zip([item[0] for item in connection.description], row))
            self.assertEqual(status["selected_engine"], "tqex")
            self.assertEqual(status["native_physical_children"], 0)
            self.assertEqual(status["cpu_fallback_executions"], 0)
        finally:
            connection.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q9_q10_q16_sparse_grouped_topn_is_exact_on_gpu(self):
        self._assert_clickbench_grouped_queries_exact(
            (9, 10, 16), "tqex-gpu", "cuda:0"
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q9_q10_q16_sparse_grouped_topn_is_exact_on_hybrid_cuda(self):
        self._assert_clickbench_grouped_queries_exact(
            (9, 10, 16), "tqex-hybrid", "cuda:0"
        )

    def test_tpch_q22_keeps_the_grouped_aggregate_shape(self):
        plan = self._plan_for(22)

        self.assertEqual(plan["op"], "ORDER_BY")
        self.assertEqual(len(plan["params"]["orders"]), 1)
        self.assertEqual(plan["children"][0]["op"], "PROJECTION")
        grouped = plan["children"][0]["children"][0]
        self.assertEqual(grouped["op"], "HASH_GROUP_BY")
        self.assertEqual(len(grouped["params"]["aggregates"]), 2)
        funcs = {aggregate["func"].upper() for aggregate in grouped["params"]["aggregates"]}
        self.assertIn("COUNT_STAR", funcs)
        self.assertIn("SUM", funcs)
        self.assertIn("totacctbal", json.dumps(plan))

    def test_tpch_q13_and_q22_prepare_report_execution_not_wired(self):
        for qid in (13, 22):
            with self.subTest(qid=qid):
                self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
                self.connection.execute("SET tqex_required=true")
                with self.assertRaisesRegex(Exception, "EXECUTION_NOT_WIRED"):
                    self.connection.execute(f"PREPARE q{qid}_grouped AS " + self._tpch_sql(qid))

                status = self._status()
                self.assertEqual(status["requested_mode"], "tqex-hybrid")
                self.assertEqual(status["selected_engine"], "none")
                self.assertEqual(status["support_code"], "EXECUTION_NOT_WIRED")
                self.assertEqual(
                    status["support_plan_path"],
                    "PREPARE/ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET",
                )
                self.assertGreaterEqual(status["captured_plans"], 1)
                self.assertGreaterEqual(status["finalized_plans"], 1)


if __name__ == "__main__":
    unittest.main()
