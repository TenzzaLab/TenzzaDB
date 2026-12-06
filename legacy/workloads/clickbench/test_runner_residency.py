import subprocess
import sys
import unittest
from argparse import Namespace
from unittest.mock import patch

import duckdb
import pandas as pd

from test_workloads.TPCH import main as runner
from test_workloads.TPCH import tpch_config
from test_workloads.TPCH import verify_clickbench
from test_workloads.TPCH.info.sqls import sqls


class _FakeContext:
    def __init__(self):
        self.dict = {"HITS": object()}


class _FakeManager:
    def __init__(self):
        self.schema_calls = []
        self.plan_calls = []
        self.context = _FakeContext()

    def create_new_context_from_sql(self, sql, device):
        self.schema_calls.append((sql, device))
        return self.context

    def create_new_context_from_plan(self, plan, device):
        self.plan_calls.append((plan, device))
        return self.context


class _FakePlannerSession:
    def __init__(self, plan):
        self.plan = plan
        self.sql_calls = []

    def get_tqex_plan_with_profile(self, sql):
        self.sql_calls.append(sql)
        return self.plan, {}


class RunnerResidencyTests(unittest.TestCase):
    def test_verifier_never_applies_float_tolerance_to_integers(self):
        self.assertFalse(
            verify_clickbench.cell_eq("4611715517272605081", "4611715517272605082")
        )
        self.assertTrue(verify_clickbench.cell_eq("1.0000001", "1.0"))
        left = pd.DataFrame({"id": [4611715517272605081], "avg": [1.5]})
        right = pd.DataFrame({"id": [4611715517272605082], "avg": [1.5]})
        self.assertFalse(verify_clickbench.compare(left, right)[0])

    def test_schema_context_is_always_cpu(self):
        manager = _FakeManager()

        context = runner._build_cpu_schema_context(manager)

        self.assertIs(context, manager.context)
        self.assertEqual(manager.schema_calls, [("SELECT * FROM hits", "cpu")])

    def test_prepare_residency_uses_requested_sql_and_device(self):
        plan = {"op": "TABLE_SCAN", "params": {"table": "hits", "column_ids": [2]}}
        manager = _FakeManager()
        session = _FakePlannerSession(plan)
        canonical_sql = "SELECT C2 FROM hits"

        residency = runner._prepare_query_residency(
            18,
            manager,
            session,
            "cuda:0",
            sql=canonical_sql,
        )

        self.assertEqual(session.sql_calls, [canonical_sql])
        self.assertEqual(manager.plan_calls, [(plan, "cuda:0")])
        self.assertIs(residency.context, manager.context)

    def test_query_runtime_counts_plan_once(self):
        timing = runner.QueryTiming(
            qid=1,
            duckdb_frontend_time=0.01,
            tqex_convert_time=0.02,
            bridge_time=0.03,
            plan_time=0.07,
            execution_time=0.11,
            materialize_time=0.13,
        )

        self.assertAlmostEqual(timing.total_time, 0.31)

    def test_release_query_context_drops_resident_tables(self):
        context = _FakeContext()

        with patch.object(runner.torch.cuda, "is_available", return_value=False):
            runner._release_query_context(context)

        self.assertEqual(context.dict, {})

    def test_isolated_worker_command_propagates_database(self):
        args = Namespace(
            runs=1,
            device="cuda:0",
            hits_csv="hits.csv",
            database="CLICKBENCH_100K",
            mode="tqex-gpu",
            require_native=False,
            read_write=False,
            verbose=False,
            stop_on_error=False,
        )
        completed = subprocess.CompletedProcess([], 0, '{"runs": []}\n', "")

        with patch.object(runner.subprocess, "run", return_value=completed) as run:
            runner._run_query_in_worker(args, 7)

        command = run.call_args.args[0]
        database_index = command.index("--database")
        self.assertEqual(command[database_index + 1], "CLICKBENCH_100K")
        self.assertNotIn("--read-write", command)

        args.read_write = True
        with patch.object(runner.subprocess, "run", return_value=completed) as run:
            runner._run_query_in_worker(args, 7)

        self.assertIn("--read-write", run.call_args.args[0])

    def test_main_applies_database_before_dispatch(self):
        original_database = tpch_config.database_name
        try:
            argv = ["main.py", "--format", "debug", "--queries", "1", "--database", "SMALL"]
            with patch.object(sys, "argv", argv), patch.object(runner, "_run_debug") as run_debug:
                runner.main()

            self.assertEqual(tpch_config.database_name, "SMALL")
            self.assertEqual(run_debug.call_args.args[0].database, "SMALL")
        finally:
            tpch_config.database_name = original_database

    def test_clickbench_main_preserves_explicit_duckdb_path(self):
        original_database = tpch_config.database_name
        explicit_path = "/tmp/clickbench-10m.duckdb"
        argv = [
            "main.py",
            "--format",
            "clickbench",
            "--queries",
            "1",
            "--database",
            explicit_path,
        ]

        with patch.object(sys, "argv", argv), patch.object(
            runner, "_run_clickbench"
        ) as run_clickbench:
            runner.main()

        self.assertEqual(tpch_config.database_name, original_database)
        dispatched = run_clickbench.call_args.args[0]
        self.assertEqual(dispatched.database, explicit_path)
        self.assertEqual(runner._clickbench_database_path(explicit_path), explicit_path)

    def test_tie_window_accepts_only_valid_rows_with_the_same_order_key_window(self):
        full = pd.DataFrame({"group": ["A", "B", "C"], "count": [2, 1, 1]})
        valid = pd.DataFrame({"group": ["A", "C"], "count": [2, 1]})
        wrong_key = pd.DataFrame({"group": ["B", "C"], "count": [1, 1]})
        unknown = pd.DataFrame({"group": ["A", "Z"], "count": [2, 1]})

        self.assertTrue(verify_clickbench._validate_tie_window(valid, full, 1, 2, 0)[0])
        self.assertFalse(verify_clickbench._validate_tie_window(wrong_key, full, 1, 2, 0)[0])
        self.assertFalse(verify_clickbench._validate_tie_window(unknown, full, 1, 2, 0)[0])

    def test_unordered_limit_accepts_any_valid_subset(self):
        full = pd.DataFrame({"group": ["A", "B", "C"], "count": [1, 1, 1]})
        valid = pd.DataFrame({"group": ["C", "A"], "count": [1, 1]})

        self.assertTrue(verify_clickbench._validate_tie_window(valid, full, None, 2, 0)[0])

    def test_q18_bounded_validator_checks_only_candidate_group_counts(self):
        oracle = duckdb.connect(":memory:", config={"threads": 1})
        try:
            oracle.execute("CREATE TABLE hits(UserID BIGINT, SearchPhrase VARCHAR)")
            oracle.executemany(
                "INSERT INTO hits VALUES (?, ?)",
                [(1, "a"), (1, "a"), (2, None), (3, ""), (3, "")],
            )
            oracle_rows = [(3, "", 2), (1, "a", 2)]
            valid = [(1, "a", 2), (2, None, 1)]
            wrong_count = [(1, "a", 3), (2, None, 1)]
            duplicate = [(1, "a", 2), (1, "a", 2)]
            nonexistent = [(1, "a", 2), (9, "missing", 0)]

            self.assertTrue(
                verify_clickbench._validate_q18_unordered_groups_bounded(
                    valid, oracle, oracle_rows
                )[0]
            )
            for invalid in (wrong_count, duplicate, nonexistent):
                with self.subTest(invalid=invalid):
                    self.assertFalse(
                        verify_clickbench._validate_q18_unordered_groups_bounded(
                            invalid, oracle, oracle_rows
                        )[0]
                    )
        finally:
            oracle.close()

    def test_q25_validation_restricts_rows_to_the_boundary_timestamp(self):
        ordered = pd.DataFrame(
            {
                "SearchPhrase": ["required", "tie-a", "tie-b"],
                "EventTime": pd.to_datetime(
                    ["2013-07-14 20:00:08", "2013-07-14 20:00:09", "2013-07-14 20:00:09"]
                ),
            }
        )
        valid = pd.DataFrame({"SearchPhrase": ["required", "tie-b"]})
        missing_required = pd.DataFrame({"SearchPhrase": ["tie-a", "tie-b"]})

        self.assertTrue(verify_clickbench._validate_q25_window(valid, ordered, limit=2)[0])
        self.assertFalse(
            verify_clickbench._validate_q25_window(missing_required, ordered, limit=2)[0]
        )

    def test_bounded_tie_window_accepts_only_rows_before_and_at_the_boundary(self):
        oracle_prefix = [("keep", 10), ("tie-a", 5), ("tie-b", 5)]
        valid = [("keep", 10), ("tie-b", 5)]
        missing_required = [("tie-a", 5), ("tie-b", 5)]

        self.assertTrue(
            verify_clickbench._validate_ordered_prefix_window(
                valid,
                oracle_prefix,
                order_column=1,
                limit=2,
                offset=0,
                sql="SELECT group_name, score FROM sample ORDER BY score DESC LIMIT 2",
            )[0]
        )
        self.assertFalse(
            verify_clickbench._validate_ordered_prefix_window(
                missing_required,
                oracle_prefix,
                order_column=1,
                limit=2,
                offset=0,
                sql="SELECT group_name, score FROM sample ORDER BY score DESC LIMIT 2",
            )[0]
        )

    def test_verifier_tie_policies_do_not_replace_benchmark_sql(self):
        self.assertEqual(verify_clickbench.execution_sql(1), sqls[0])
        for qid in verify_clickbench.TIE_POLICIES:
            self.assertEqual(verify_clickbench.execution_sql(qid), sqls[qid - 1])


if __name__ == "__main__":
    unittest.main()
