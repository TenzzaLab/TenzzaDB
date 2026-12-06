from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_workloads.clickbench import benchmark_large_scale_diagnostic as diagnostic
from test_workloads.clickbench import benchmark_native_vs_duckdb as shared_benchmark


class _FakeCursor:
    def __init__(self, description, rows):
        self.description = description
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0]


class _FakeOracle:
    def __init__(self, query_rows):
        self.query_rows = query_rows
        self.closed = False

    def execute(self, sql, parameters=None):
        del parameters
        if sql == "SELECT current_setting('threads')":
            return _FakeCursor([("threads", None)], [(8,)])
        if sql == "SELECT current_setting('memory_limit')":
            return _FakeCursor([("memory_limit", None)], [("5.5 GiB",)])
        description, rows = self.query_rows[sql]
        return _FakeCursor(description, rows)

    def close(self):
        self.closed = True


class _FakeExecutor:
    def __init__(self, name, events, responses):
        self.name = name
        self.events = events
        self.responses = {qid: list(items) for qid, items in responses.items()}
        self.closed = False

    def measure(self, qid, sql):
        del sql
        self.events.append((self.name, qid))
        response = self.responses[qid].pop(0)
        return (
            response["elapsed"],
            response.get("columns", ["answer"]),
            tuple(response.get("rows", [(qid,)])),
            response["status"],
        )

    def duckdb_threads(self):
        return 8

    def duckdb_memory_limit(self):
        return "5.5 GiB"

    def close(self):
        self.closed = True


def _native_status(**overrides):
    status = {
        "selected_engine": "tqex",
        "support_code": "SUPPORTED",
        "native_physical_children": 0,
        "cpu_fallback_executions": 0,
        "native_scan_time_ns": 11,
        "native_append_time_ns": 13,
        "native_compute_time_ns": 17,
        "stage_scan_cache_bytes": 4096,
        "stage_scan_cache_hit": True,
        "joined_result_cache_bytes": 8192,
        "joined_result_cache_hit": True,
    }
    status.update(overrides)
    return status


def _duckdb_status():
    return {
        "selected_engine": "duckdb",
        "support_code": "MODE_DUCKDB",
        "native_physical_children": 0,
        "cpu_fallback_executions": 0,
    }


class LargeScaleDiagnosticTests(unittest.TestCase):
    def test_clickbench_scale_uses_exact_count_and_rejects_mismatch(self):
        connection = _FakeOracle(
            {"SELECT COUNT(*) FROM hits": ([('count_star()', None)], [(10_000_000,)])}
        )

        evidence = diagnostic._inspect_scale(
            connection,
            workload="clickbench",
            rows=10_000_000,
            scale_factor=None,
        )

        self.assertEqual(evidence.observed_rows, 10_000_000)
        self.assertEqual(evidence.table_rows, {"hits": 10_000_000})
        with self.assertRaisesRegex(ValueError, "does not match.*10,000,000"):
            diagnostic._inspect_scale(
                connection,
                workload="clickbench",
                rows=1_000_000,
                scale_factor=None,
            )

    def test_tpch_scale_is_proved_by_deterministic_table_counts(self):
        connection = _FakeOracle(
            {
                "SELECT COUNT(*) FROM customer": ([('count_star()', None)], [(1_500_000,)]),
                "SELECT COUNT(*) FROM orders": ([('count_star()', None)], [(15_000_000,)]),
                "SELECT COUNT(*) FROM part": ([('count_star()', None)], [(2_000_000,)]),
                "SELECT COUNT(*) FROM partsupp": ([('count_star()', None)], [(8_000_000,)]),
                "SELECT COUNT(*) FROM supplier": ([('count_star()', None)], [(100_000,)]),
                "SELECT COUNT(*) FROM nation": ([('count_star()', None)], [(25,)]),
                "SELECT COUNT(*) FROM region": ([('count_star()', None)], [(5,)]),
            }
        )

        evidence = diagnostic._inspect_scale(
            connection,
            workload="tpch",
            rows=None,
            scale_factor=10.0,
        )

        self.assertEqual(evidence.observed_scale_factor, 10.0)
        self.assertEqual(evidence.table_rows["orders"], 15_000_000)
        connection.query_rows["SELECT COUNT(*) FROM supplier"] = (
            [('count_star()', None)],
            [(99_999,)],
        )
        with self.assertRaisesRegex(ValueError, "supplier.*expected=100,000"):
            diagnostic._inspect_scale(
                connection,
                workload="tpch",
                rows=None,
                scale_factor=10.0,
            )

    def test_run_is_diagnostic_only_alternates_order_and_records_telemetry(self):
        queries = [
            shared_benchmark.QuerySpec(4, "SELECT 4 AS answer"),
            shared_benchmark.QuerySpec(9, "SELECT 9 AS answer"),
        ]
        events = []
        duckdb_executor = _FakeExecutor(
            "duckdb",
            events,
            {
                qid: [
                    {"elapsed": 0.4, "status": _duckdb_status()},
                    {"elapsed": 0.3, "status": _duckdb_status()},
                ]
                for qid in (4, 9)
            },
        )
        native_executor = _FakeExecutor(
            "native",
            events,
            {
                qid: [
                    {"elapsed": 0.2, "status": _native_status()},
                    {"elapsed": 0.1, "status": _native_status()},
                ]
                for qid in (4, 9)
            },
        )
        oracle = _FakeOracle(
            {
                "SELECT 4 AS answer": ([('answer', None)], [(4,)]),
                "SELECT 9 AS answer": ([('answer', None)], [(9,)]),
            }
        )

        with (
            patch.object(diagnostic, "_load_queries", return_value=queries),
            patch.object(
                diagnostic,
                "_open_oracle",
                return_value=oracle,
            ),
            patch.object(
                diagnostic,
                "_inspect_scale",
                return_value=diagnostic.ScaleEvidence(
                    requested_rows=10_000_000,
                    observed_rows=10_000_000,
                    requested_scale_factor=None,
                    observed_scale_factor=None,
                    table_rows={"hits": 10_000_000},
                ),
            ),
            patch.object(diagnostic, "_DuckDBExecutor", return_value=duckdb_executor),
            patch.object(diagnostic, "_TqexSqlExecutor", return_value=native_executor),
            patch.object(diagnostic, "_validate_gpu_health"),
        ):
            report = diagnostic.run_diagnostic(
                workload="clickbench",
                database="/tmp/clickbench-10m.duckdb",
                rows=10_000_000,
                scale_factor=None,
                queries="all",
                native_mode="tqex-gpu",
                device="cpu",
                warmups=1,
                runs=1,
                require_native=True,
            )

        self.assertTrue(report.diagnostic_not_acceptance)
        self.assertFalse(report.acceptance)
        self.assertEqual(report.legacy_baseline, "not_run")
        self.assertEqual(report.runner_schedule, "per_query_alternating_sequential")
        self.assertEqual(report.results[0].runner_order, ["duckdb", "native"])
        self.assertEqual(report.results[1].runner_order, ["native", "duckdb"])
        self.assertEqual(
            events,
            [
                ("duckdb", 4),
                ("duckdb", 4),
                ("native", 4),
                ("native", 4),
                ("native", 9),
                ("native", 9),
                ("duckdb", 9),
                ("duckdb", 9),
            ],
        )
        self.assertEqual(report.results[0].native.native_scan_time_ns, 11)
        self.assertEqual(report.results[0].native.native_append_time_ns, 13)
        self.assertEqual(report.results[0].native.native_compute_time_ns, 17)
        self.assertTrue(report.results[0].native.stage_scan_cache_hit)
        self.assertAlmostEqual(report.results[0].speedup_vs_duckdb, 3.0)
        self.assertTrue(report.passed)
        self.assertTrue(oracle.closed)
        self.assertTrue(duckdb_executor.closed)
        self.assertTrue(native_executor.closed)

    def test_required_native_failure_is_diagnostic_failure_not_a_speed_gate(self):
        query = shared_benchmark.QuerySpec(1, "SELECT 1 AS answer")
        events = []
        duckdb_executor = _FakeExecutor(
            "duckdb",
            events,
            {1: [{"elapsed": 0.1, "status": _duckdb_status()}]},
        )
        native_executor = _FakeExecutor(
            "native",
            events,
            {
                1: [
                    {
                        "elapsed": 0.2,
                        "status": _native_status(
                            selected_engine="duckdb",
                            support_code="UNSUPPORTED",
                            cpu_fallback_executions=1,
                        ),
                    }
                ]
            },
        )
        oracle = _FakeOracle({query.sql: ([('answer', None)], [(1,)])})

        with (
            patch.object(diagnostic, "_load_queries", return_value=[query]),
            patch.object(diagnostic, "_open_oracle", return_value=oracle),
            patch.object(
                diagnostic,
                "_inspect_scale",
                return_value=diagnostic.ScaleEvidence(1, 1, None, None, {"hits": 1}),
            ),
            patch.object(diagnostic, "_DuckDBExecutor", return_value=duckdb_executor),
            patch.object(diagnostic, "_TqexSqlExecutor", return_value=native_executor),
            patch.object(diagnostic, "_validate_gpu_health"),
        ):
            report = diagnostic.run_diagnostic(
                workload="clickbench",
                database="/tmp/clickbench.duckdb",
                rows=1,
                scale_factor=None,
                queries="1",
                native_mode="tqex-hybrid",
                device="cpu",
                warmups=0,
                runs=1,
                require_native=True,
            )

        self.assertEqual(report.results[0].status, "FAIL")
        self.assertIn("required native execution", report.results[0].detail)
        self.assertIsNotNone(report.results[0].speedup_vs_duckdb)
        self.assertFalse(report.passed)

    def test_parser_exposes_only_current_native_and_duckdb_diagnostic_controls(self):
        parser = diagnostic.build_parser()
        arguments = parser.parse_args(
            [
                "--workload",
                "tpch",
                "--database",
                "/tmp/tpch.duckdb",
                "--scale",
                "10",
                "--native-mode",
                "tqex-hybrid",
                "--device",
                "cuda:0",
                "--warmups",
                "2",
                "--runs",
                "3",
                "--require-native",
                "--results-json",
                "/tmp/result.json",
            ]
        )

        self.assertEqual(arguments.scale_factor, 10.0)
        self.assertTrue(arguments.require_native)
        option_strings = {
            option
            for action in parser._actions
            for option in action.option_strings
        }
        self.assertNotIn("--baseline-mode", option_strings)
        self.assertNotIn("--origin-main-worktree", option_strings)

    def test_main_writes_a_json_report_labeled_non_acceptance(self):
        report = diagnostic.DiagnosticReport(
            schema_version=1,
            report_kind="large_scale_diagnostic",
            diagnostic_not_acceptance=True,
            acceptance=False,
            workload="tpch",
            database="/tmp/tpch.duckdb",
            rows=None,
            scale_factor=10.0,
            scale_evidence=diagnostic.ScaleEvidence(None, None, 10.0, 10.0, {}),
            query_count=0,
            queries_selector="6",
            native_mode="tqex-gpu",
            device="cpu",
            require_native=True,
            legacy_baseline="not_run",
            duckdb_baseline="duckdb-cpu",
            oracle="independent_duckdb_cpu_connection",
            runner_schedule="per_query_alternating_sequential",
            timing_scope="sql_to_python_tuple_rows",
            cuda_synchronized=False,
            warmups=0,
            runs=1,
            max_cpu_cores=8,
            duckdb_memory_limit="6GB",
            observed_duckdb_threads=8,
            observed_native_threads=8,
            observed_oracle_threads=8,
            observed_duckdb_memory_limit="5.5 GiB",
            observed_native_memory_limit="5.5 GiB",
            observed_oracle_memory_limit="5.5 GiB",
            database_access="read_only",
            results=[],
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "result.json"
            with patch.object(diagnostic, "run_diagnostic", return_value=report):
                exit_code = diagnostic.main(
                    [
                        "--workload",
                        "tpch",
                        "--database",
                        "/tmp/tpch.duckdb",
                        "--scale-factor",
                        "10",
                        "--queries",
                        "6",
                        "--device",
                        "cpu",
                        "--results-json",
                        str(output),
                    ]
                )
            payload = json.loads(output.read_text())

        self.assertEqual(exit_code, 1)
        self.assertTrue(payload["diagnostic_not_acceptance"])
        self.assertFalse(payload["acceptance"])
        self.assertEqual(payload["legacy_baseline"], "not_run")


if __name__ == "__main__":
    unittest.main()
