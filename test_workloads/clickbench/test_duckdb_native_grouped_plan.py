import json
import os
import subprocess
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
from test_workloads.clickbench.info.sqls import sqls as clickbench_sqls
from test_workloads.clickbench.verify_clickbench import validate_nondeterministic_result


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
    / "clickbench"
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

    def test_grouped_update_many_required_matches_off_and_duckdb(self):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_DATABASE)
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
            query = clickbench_sqls[9]
            expected = oracle.execute(query).fetchall()
            actual_by_policy = {}
            for policy in ("off", "auto", "required"):
                with self.subTest(policy=policy):
                    connection.execute("SET tqex_execution_mode='tqex-hybrid'")
                    connection.execute("SET tqex_device='cpu'")
                    connection.execute("SET tqex_required=true")
                    connection.execute(
                        f"SET tqex_grouped_update_many='{policy}'"
                    )
                    actual_by_policy[policy] = connection.execute(query).fetchall()
                    self.assertEqual(actual_by_policy[policy], expected)
                    row = connection.execute(
                        "SELECT * FROM tqex_hook_status()"
                    ).fetchone()
                    status = dict(
                        zip([item[0] for item in connection.description], row)
                    )
                    self.assertEqual(status["selected_engine"], "tqex")
                    self.assertEqual(status["support_code"], "SUPPORTED")
                    self.assertEqual(status["native_physical_children"], 0)
                    self.assertEqual(status["cpu_fallback_executions"], 0)
            self.assertEqual(actual_by_policy["required"], actual_by_policy["off"])
            self.assertEqual(actual_by_policy["auto"], actual_by_policy["off"])
        finally:
            oracle.close()
            connection.close()

    def test_grouped_update_many_required_rejects_incompatible_only_shape(self):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_DATABASE)
        try:
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            connection.execute("SET tqex_grouped_update_many='required'")
            with self.assertRaisesRegex(
                duckdb.InvalidInputException,
                "required grouped multi-update has no compatible",
            ):
                connection.execute(clickbench_sqls[8]).fetchall()
        finally:
            connection.close()

    def test_grouped_update_many_auto_is_shape_and_capacity_qualified(self):
        source = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")
        helper = source.split("void ApplyGroupedUpdateInputs(", 1)[1].split(
            "bool IsExpectedVarcharDictionaryBudgetRejection", 1
        )[0]

        self.assertNotIn("backend.DeviceIndex() < 0", helper)
        self.assertIn("compatible.size() >= 3", helper)
        self.assertIn("AllocatedGroupedAggregateCapacity(program)", helper)
        self.assertIn("NATIVE_GROUPED_UPDATE_MANY_AUTO_MAX_CAPACITY", helper)

    def test_grouped_dictionary_resident_replay_contract_is_snapshot_safe(self):
        source = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")

        cache_entry = source.split("struct ResidentUngroupedCacheEntry", 1)[1].split(
            "struct CachedJoinedAggregateBatch", 1
        )[0]
        self.assertIn("pinned_dictionaries", cache_entry)
        batch_record = (PROJECT_ROOT / "duckdb_extension/src/include/tqex/execution/resident_batch.hpp").read_text()
        self.assertIn("raw_column_count", batch_record)
        self.assertIn("row_count", batch_record)

        key_builder = source.split("void AppendResidentDictionaryDomains", 1)[1].split(
            "bool IsJoinedAggregateResidentCacheShape", 1
        )[0]
        for field in (
            "physical_column_path",
            "dictionary_abi_version",
            "code_semantics_version",
            "DictionaryId()",
            "Cardinality()",
            "Semantics()",
            "DeviceIndex()",
        ):
            self.assertIn(field, key_builder)

        # Bound the resident replay region by the end of the grouped warm path
        # instead of the first nested branch: both the multi-key and single-key
        # replays prepare dictionaries before applying scalar programs, and the
        # first "} else {" belongs to an inner sub-branch.
        replay = source.split(
            '"native grouped resident replay shape is invalid"', 1
        )[1].split("state.grouped_prepared = true;", 1)[0]
        truncate = replay.index("TruncateBatchColumns")
        reset = replay.index("ResetBatchSelection")
        attach = replay.index("PrepareVarcharDictionaryBatch")
        apply_filter = replay.index("ApplyPreparedScalarPrograms")
        self.assertLess(truncate, reset)
        self.assertLess(reset, attach)
        self.assertLess(attach, apply_filter)
        self.assertIn("dictionary_full_range", replay)
        self.assertIn("dictionary_reservations.empty()", replay)

    @unittest.skipUnless(
        os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").startswith("cuda:"),
        "set TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:N for CUDA replay coverage",
    )
    def test_q31_q32_cuda_three_stage_resident_replay_and_teardown(self):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        program = r'''
import os
import sys
import duckdb
import tqex
from test_workloads.clickbench.info.sqls import sqls
from test_workloads.clickbench.verify_clickbench import validate_nondeterministic_result

database, extension, temp_directory = sys.argv[1:4]
for mode in ("tqex-gpu", "tqex-hybrid"):
    for qid in (31, 32):
        oracle = duckdb.connect(database, read_only=True, config={
            "threads": "8", "memory_limit": "6GB", "temp_directory": temp_directory,
        })
        expected = oracle.execute(sqls[qid - 1]).fetchall()
        oracle.close()
        connection = tqex.connect(
            database, mode=mode,
            device=os.environ["TQEX_TEST_DUCKDB_NATIVE_DEVICE"],
            require_native=True, cpu_threads=8, read_only=True,
            memory_limit="6GB", temp_directory=temp_directory,
            extension_path=extension,
        )
        connection.execute("SET tqex_string_dictionary_cache='required'")
        connection.execute("PREPARE replay_query AS " + sqls[qid - 1])
        results = []
        statuses = []
        for _ in range(3):
            results.append(connection.execute("EXECUTE replay_query").fetchall())
            statuses.append(connection.status())
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        for result in results:
            valid, detail = validate_nondeterministic_result(
                qid, result, connection._connection, oracle_rows=expected
            )
            assert valid, (mode, qid, detail)
        assert statuses[0]["lex_dictionary_cache_reason"] == "BUILT", statuses
        assert statuses[1]["lex_dictionary_cache_hit"], statuses
        assert statuses[1]["aggregate_batch_cache_bytes"] > 0, statuses
        assert not statuses[1]["aggregate_batch_cache_hit"], statuses
        assert statuses[2]["lex_dictionary_cache_hit"], statuses
        assert statuses[2]["aggregate_batch_cache_hit"], statuses
        assert statuses[2]["aggregate_batch_cache_bytes"] == statuses[1]["aggregate_batch_cache_bytes"], statuses
        assert statuses[2]["native_physical_children"] == 0, statuses
        assert statuses[2]["cpu_fallback_executions"] == 0, statuses
        connection.close()
'''
        environment = os.environ.copy()
        environment["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                program,
                str(CLICKBENCH_1M_DATABASE),
                str(EXTENSION_PATH),
                str(PROJECT_ROOT / ".duckdb-tmp"),
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_q34_read_only_prepared_cold_build_then_warm_hit(self):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        target = self._open_connection(CLICKBENCH_1M_DATABASE)
        try:
            target.execute("SET tqex_execution_mode='duckdb'")
            target.execute("SET tqex_required=false")
            expected = target.execute(clickbench_sqls[33]).fetchall()
            target.execute("SET tqex_execution_mode='tqex-hybrid'")
            target.execute("SET tqex_device='cpu'")
            target.execute("SET tqex_required=true")
            target.execute("SET tqex_string_dictionary_cache='required'")
            target.execute("PREPARE cached_q34 AS " + clickbench_sqls[33])

            cold = target.execute("EXECUTE cached_q34").fetchall()
            cold_row = target.execute("SELECT * FROM tqex_hook_status()").fetchone()
            cold_status = dict(
                zip([item[0] for item in target.description], cold_row)
            )
            warm = target.execute("EXECUTE cached_q34").fetchall()
            warm_row = target.execute("SELECT * FROM tqex_hook_status()").fetchone()
            warm_status = dict(
                zip([item[0] for item in target.description], warm_row)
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
            target.close()

    def test_q35_constant_folded_string_group_cold_build_then_warm_hit(self):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
        target = self._open_connection(CLICKBENCH_1M_DATABASE)
        try:
            target.execute("SET tqex_execution_mode='duckdb'")
            target.execute("SET tqex_required=false")
            expected = target.execute(clickbench_sqls[34]).fetchall()
            target.execute("SET tqex_execution_mode='tqex-hybrid'")
            target.execute(f"SET tqex_device='{device}'")
            target.execute("SET tqex_required=true")
            target.execute("SET tqex_string_dictionary_cache='required'")
            target.execute("PREPARE cached_q35 AS " + clickbench_sqls[34])

            cold = target.execute("EXECUTE cached_q35").fetchall()
            cold_row = target.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            cold_status = dict(
                zip([item[0] for item in target.description], cold_row)
            )
            warm = target.execute("EXECUTE cached_q35").fetchall()
            warm_row = target.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            warm_status = dict(
                zip([item[0] for item in target.description], warm_row)
            )

            target.execute("SET tqex_execution_mode='duckdb'")
            target.execute("SET tqex_required=false")
            cold_valid, cold_detail = validate_nondeterministic_result(
                35, cold, target, oracle_rows=expected
            )
            warm_valid, warm_detail = validate_nondeterministic_result(
                35, warm, target, oracle_rows=expected
            )
            self.assertTrue(cold_valid, cold_detail)
            self.assertTrue(warm_valid, warm_detail)
            self.assertTrue(all(row[0] == 1 for row in cold))
            self.assertFalse(cold_status["lex_dictionary_cache_hit"])
            self.assertEqual(cold_status["lex_dictionary_cache_reason"], "BUILT")
            self.assertEqual(
                cold_status["lex_dictionary_cache_columns_requested"], 1
            )
            self.assertEqual(cold_status["lex_dictionary_cache_columns_hit"], 0)
            self.assertGreater(
                cold_status["lex_dictionary_cache_resident_bytes"], 0
            )
            self.assertTrue(warm_status["lex_dictionary_cache_hit"])
            self.assertEqual(warm_status["lex_dictionary_cache_reason"], "HIT")
            self.assertEqual(
                warm_status["lex_dictionary_cache_columns_requested"], 1
            )
            self.assertEqual(warm_status["lex_dictionary_cache_columns_hit"], 1)
            self.assertEqual(
                warm_status["lex_dictionary_cache_resident_bytes"],
                cold_status["lex_dictionary_cache_resident_bytes"],
            )
            self.assertEqual(warm_status["native_physical_children"], 0)
            self.assertIn(
                "constant-group-keys-eliminated=1",
                warm_status["support_message"],
            )
            self.assertEqual(warm_status["cpu_fallback_executions"], 0)
        finally:
            target.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_q34_required_cache_cold_warm_exact_in_both_cuda_modes(self):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        oracle = duckdb.connect(
            str(CLICKBENCH_1M_DATABASE),
            read_only=True,
            config={"threads": "8", "memory_limit": "6GB"},
        )
        try:
            expected = oracle.execute(clickbench_sqls[33]).fetchall()
        finally:
            oracle.close()

        for mode in ("tqex-gpu", "tqex-hybrid"):
            with self.subTest(mode=mode):
                target = self._open_connection(CLICKBENCH_1M_DATABASE)
                try:
                    target.execute(f"SET tqex_execution_mode='{mode}'")
                    target.execute("SET tqex_device='cuda:0'")
                    target.execute("SET tqex_required=true")
                    target.execute(
                        "SET tqex_string_dictionary_cache='required'"
                    )
                    target.execute("PREPARE cached_q34_cuda AS " + clickbench_sqls[33])
                    cold = target.execute("EXECUTE cached_q34_cuda").fetchall()
                    cold_row = target.execute(
                        "SELECT * FROM tqex_hook_status()"
                    ).fetchone()
                    cold_status = dict(
                        zip([item[0] for item in target.description], cold_row)
                    )
                    warm = target.execute("EXECUTE cached_q34_cuda").fetchall()
                    warm_row = target.execute(
                        "SELECT * FROM tqex_hook_status()"
                    ).fetchone()
                    warm_status = dict(
                        zip([item[0] for item in target.description], warm_row)
                    )
                    self.assertEqual(cold, expected)
                    self.assertEqual(warm, expected)
                    self.assertEqual(
                        cold_status["lex_dictionary_cache_reason"], "BUILT"
                    )
                    self.assertEqual(
                        warm_status["lex_dictionary_cache_reason"], "HIT"
                    )
                    self.assertTrue(warm_status["lex_dictionary_cache_hit"])
                    self.assertEqual(warm_status["native_physical_children"], 0)
                    self.assertEqual(warm_status["cpu_fallback_executions"], 0)
                finally:
                    target.close()

    def test_q34_group_key_source_binds_one_authoritative_domain(self):
        source = (
            PROJECT_ROOT / "native" / "src" / "tqex_group_key_c_api.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn("StringEncodingMode::AUTHORITATIVE_DICTIONARY", source)
        self.assertIn("SameDictionaryDomain", source)
        self.assertIn("dictionary_code_to_dense", source)
        dictionary_start = source.index(
            "at::Tensor EncodeStringsResidentDictionary"
        )
        dictionary_end = source.index(
            "at::Tensor EncodeStringsResident(", dictionary_start
        )
        dictionary_path = source[dictionary_start:dictionary_end]
        self.assertIn("attachment-time proof", dictionary_path)
        self.assertNotIn("valid_codes.lt(0)", dictionary_path)
        self.assertIn("EncodeStringsResidentRaw", source)

    def test_q23_cold_builds_all_requested_columns_then_warm_hits_all(self):
        if not CLICKBENCH_1M_DATABASE.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        target = self._open_connection(CLICKBENCH_1M_DATABASE)
        try:
            target.execute("SET tqex_execution_mode='duckdb'")
            target.execute("SET tqex_required=false")
            expected = target.execute(clickbench_sqls[22]).fetchall()
            target.execute("SET tqex_execution_mode='tqex-hybrid'")
            target.execute("SET tqex_device='cpu'")
            target.execute("SET tqex_required=true")
            target.execute("SET tqex_string_dictionary_cache='required'")
            target.execute("PREPARE cached_q23 AS " + clickbench_sqls[22])

            cold = target.execute("EXECUTE cached_q23").fetchall()
            cold_row = target.execute("SELECT * FROM tqex_hook_status()").fetchone()
            cold_status = dict(
                zip([item[0] for item in target.description], cold_row)
            )
            warm = target.execute("EXECUTE cached_q23").fetchall()
            warm_row = target.execute("SELECT * FROM tqex_hook_status()").fetchone()
            warm_status = dict(
                zip([item[0] for item in target.description], warm_row)
            )

            target.execute("SET tqex_execution_mode='duckdb'")
            target.execute("SET tqex_required=false")
            cold_valid, cold_detail = validate_nondeterministic_result(
                23, cold, target, oracle_rows=expected
            )
            warm_valid, warm_detail = validate_nondeterministic_result(
                23, warm, target, oracle_rows=expected
            )
            self.assertTrue(cold_valid, cold_detail)
            self.assertTrue(warm_valid, warm_detail)
            self.assertFalse(cold_status["lex_dictionary_cache_hit"])
            self.assertEqual(cold_status["lex_dictionary_cache_reason"], "BUILT")
            self.assertEqual(cold_status["lex_dictionary_cache_columns_requested"], 3)
            self.assertEqual(cold_status["lex_dictionary_cache_columns_hit"], 0)
            self.assertGreater(cold_status["lex_dictionary_cache_resident_bytes"], 0)
            self.assertTrue(warm_status["lex_dictionary_cache_hit"])
            self.assertEqual(warm_status["lex_dictionary_cache_reason"], "HIT")
            self.assertEqual(warm_status["lex_dictionary_cache_columns_requested"], 3)
            self.assertEqual(warm_status["lex_dictionary_cache_columns_hit"], 3)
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

    def test_tpch_q13_and_q22_are_exact_childless_native_queries(self):
        for qid in (13, 22):
            with self.subTest(qid=qid):
                query = self._tpch_sql(qid)
                self.connection.execute("SET tqex_execution_mode='duckdb'")
                self.connection.execute("SET tqex_required=false")
                expected = self.connection.execute(query).fetchall()
                self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
                self.connection.execute("SET tqex_device='cpu'")
                self.connection.execute("SET tqex_required=true")
                statement = f"q{qid}_grouped_exact"
                self.connection.execute(f"PREPARE {statement} AS " + query)
                actual = self.connection.execute(
                    f"EXECUTE {statement}"
                ).fetchall()

                status = self._status()
                self.assertEqual(actual, expected)
                self.assertEqual(status["requested_mode"], "tqex-hybrid")
                self.assertEqual(status["selected_engine"], "tqex")
                self.assertEqual(status["support_code"], "SUPPORTED")
                self.assertEqual(status["native_physical_children"], 0)
                self.assertEqual(status["cpu_fallback_executions"], 0)
                self.assertGreaterEqual(status["captured_plans"], 1)
                self.assertGreaterEqual(status["finalized_plans"], 1)

    def test_direct_group_and_string_min_sources_request_one_shared_rowid(self):
        source = (
            PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
        ).read_text(encoding="utf-8")
        grouped_tail = source.split(
            "for (const auto &key : native_plan->grouped_keys)", 1
        )[1].split("native_plan->supports_gpu = true", 1)[0]

        self.assertIn("key.runtime_source_index", grouped_tail)
        self.assertIn("aggregate.string_min", grouped_tail)
        self.assertIn("aggregate.runtime_input_index", grouped_tail)
        self.assertIn("transform.input_index", grouped_tail)
        self.assertEqual(
            grouped_tail.count("AddPrimaryScanVarcharDictionaryRequest"), 3
        )
        self.assertNotIn("URL", grouped_tail)
        self.assertNotIn("SearchPhrase", grouped_tail)

    def test_projected_composite_group_reserves_rowid_before_derived_keys(self):
        source = (
            PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
        ).read_text(encoding="utf-8")
        lowering = source.split("LowerGroupedTopNScan", 1)[1].split(
            "LowerGroupedUnorderedLimitScan", 1
        )[0]
        self.assertIn("direct_varchar_group_sources", lowering)
        self.assertIn("TryResolveGroupedScanBinding", lowering)
        self.assertIn("NativeScanColumnType(get, scan_index)", lowering)
        self.assertIn("NativeScanColumnCount(get) + 1", lowering)
        self.assertIn("AddPrimaryScanVarcharDictionaryRequest", lowering)
        for forbidden in ('"Q35"', '"hits"', '"URL"', '"1"'):
            self.assertNotIn(forbidden, lowering)

    def test_schema_collated_group_key_fails_closed(self):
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
                "CREATE TABLE collated_groups(v VARCHAR COLLATE NOCASE)"
            )
            connection.execute("INSERT INTO collated_groups VALUES ('a'), ('A')")
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            with self.assertRaisesRegex(
                duckdb.NotImplementedException,
                "NATIVE_PLAN_UNAVAILABLE",
            ):
                connection.execute(
                    "PREPARE collated_groups_plan AS "
                    "SELECT v, count(*) AS c FROM collated_groups "
                    "GROUP BY v ORDER BY c DESC LIMIT 10"
                )
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
