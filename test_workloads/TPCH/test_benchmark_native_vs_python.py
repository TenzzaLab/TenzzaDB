from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from test_workloads.TPCH import benchmark_native_vs_python as benchmark


class _FakeOracleCursor:
    def __init__(self, description, rows):
        self.description = description
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0]


class _FakeOracleConnection:
    def __init__(self, mapping):
        self.mapping = mapping
        self.executed_sql: list[str] = []
        self.closed = False

    def execute(self, sql: str):
        self.executed_sql.append(sql)
        if sql == "SELECT current_setting('threads')":
            return _FakeOracleCursor([("threads", None)], [(8,)])
        if sql == "SELECT current_setting('memory_limit')":
            return _FakeOracleCursor([("memory_limit", None)], [("5.5 GiB",)])
        description, rows = self.mapping[sql]
        return _FakeOracleCursor(description, rows)

    def close(self):
        self.closed = True

    def duckdb_threads(self):
        return 8

    def duckdb_memory_limit(self):
        return "5.5 GiB"


class _FakeExecutor:
    def __init__(self, responses_by_qid: dict[int, list[dict[str, object] | Exception]]):
        self.responses_by_qid = {qid: list(responses) for qid, responses in responses_by_qid.items()}
        self.calls: list[tuple[int, str]] = []
        self.closed = False

    def measure(self, qid: int, sql: str):
        self.calls.append((qid, sql))
        response = self.responses_by_qid[qid].pop(0)
        if isinstance(response, Exception):
            raise response
        return (
            response["elapsed"],
            response["columns"],
            tuple(response["rows"]),
            response["status"],
        )

    def close(self):
        self.closed = True

    def duckdb_threads(self):
        return 8

    def duckdb_memory_limit(self):
        return "5.5 GiB"


class BenchmarkNativeVsPythonTests(unittest.TestCase):
    def test_aggregate_and_graph_evidence_merge_conservatively(self):
        first = {
            "aggregate_batch_cache_bytes": 4096,
            "aggregate_batch_cache_hit": False,
            "cuda_graph_captured": False,
            "cuda_graph_hit": False,
            "cuda_graph_replay_count": 8,
            "cuda_graph_reason": "BUILDING",
        }
        replay = {
            "aggregate_batch_cache_bytes": 2048,
            "aggregate_batch_cache_hit": True,
            "cuda_graph_captured": True,
            "cuda_graph_hit": True,
            "cuda_graph_replay_count": 9,
            "cuda_graph_reason": "READY",
        }
        merged = benchmark._merge_runner_status(first, replay)
        merged = benchmark._merge_runner_status(merged, replay)
        self.assertEqual(merged["aggregate_batch_cache_bytes"], 4096)
        self.assertEqual(merged["cuda_graph_replay_count"], 9)
        for field in ("aggregate_batch_cache_hit", "cuda_graph_captured", "cuda_graph_hit"):
            self.assertFalse(merged[field])
        self.assertEqual(merged["cuda_graph_reason"], "MIXED_CUDA_GRAPH_REASON")
        unknown = benchmark._merge_runner_status(replay, {"selected_engine": "tqex"})
        self.assertFalse(unknown["aggregate_batch_cache_hit"])
        self.assertFalse(unknown["cuda_graph_captured"])
        self.assertFalse(unknown["cuda_graph_hit"])
        self.assertEqual(unknown["cuda_graph_reason"], "MIXED_CUDA_GRAPH_REASON")

    def test_new_cache_and_graph_summary_uses_timed_samples_only(self):
        warmup = {
            "aggregate_batch_cache_bytes": 8192,
            "aggregate_batch_cache_hit": False,
            "cuda_graph_captured": False,
            "cuda_graph_hit": False,
            "cuda_graph_replay_count": 20,
            "cuda_graph_reason": "BUILDING",
        }
        timed = {
            "aggregate_batch_cache_bytes": 2048,
            "aggregate_batch_cache_hit": True,
            "cuda_graph_captured": True,
            "cuda_graph_hit": True,
            "cuda_graph_replay_count": 2,
            "cuda_graph_reason": "READY",
        }
        executor = _FakeExecutor({1: [
            {"elapsed": elapsed, "columns": ["n"], "rows": [(42,)], "status": status}
            for elapsed, status in [(9.0, warmup), (0.2, timed),
                                    (0.3, {**timed, "cuda_graph_replay_count": 3})]
        ]})
        samples, _, rows, status, error = benchmark._run_samples(
            executor, qid=1, sql="SELECT 42", warmups=1, runs=2
        )
        self.assertEqual(error, "")
        self.assertEqual(samples, [0.2, 0.3])
        summary = benchmark._summarize_samples(samples, len(rows), status)
        serialized = json.loads(json.dumps(benchmark.asdict(summary)))
        self.assertEqual(serialized["aggregate_batch_cache_bytes"], 2048)
        self.assertEqual(serialized["cuda_graph_replay_count"], 3)
        self.assertEqual(serialized["cuda_graph_reason"], "READY")
        for field in ("aggregate_batch_cache_hit", "cuda_graph_captured", "cuda_graph_hit"):
            self.assertTrue(serialized[field])
        self.assertIsNone(benchmark._pure_gpu_residency_error("tqex-gpu", summary))

    def test_known_aggregate_miss_rejects_zero_scan_profile_but_unknown_does_not(self):
        summary = benchmark._summarize_samples([0.1], 1, {
            "aggregate_batch_cache_bytes": 4096,
            "aggregate_batch_cache_hit": False,
        })
        self.assertIn("missed the aggregate batch cache",
                      benchmark._pure_gpu_residency_error("tqex-gpu", summary))
        self.assertIsNone(benchmark._pure_gpu_residency_error("tqex-hybrid", summary))
        unknown = benchmark._summarize_samples([0.1], 1, {})
        self.assertFalse(unknown.aggregate_batch_cache_hit)
        self.assertEqual(unknown.aggregate_batch_cache_bytes, 0)
        self.assertIsNone(benchmark._pure_gpu_residency_error("tqex-gpu", unknown))
        unknown.native_scan_time_ns = 1
        self.assertIn("missed resident data",
                      benchmark._pure_gpu_residency_error("tqex-gpu", unknown))

    def test_runner_outcome_old_constructor_defaults_new_instrumentation(self):
        old_fields = benchmark.asdict(benchmark._summarize_samples([0.1], 1, {}))
        new_fields = ("aggregate_batch_cache_bytes", "aggregate_batch_cache_hit",
                      "cuda_graph_captured", "cuda_graph_hit", "cuda_graph_replay_count",
                      "cuda_graph_reason")
        for field in new_fields:
            old_fields.pop(field)
        restored = benchmark.RunnerOutcome(**old_fields)
        self.assertEqual(restored.aggregate_batch_cache_bytes, 0)
        self.assertFalse(restored.aggregate_batch_cache_hit)
        self.assertFalse(restored.cuda_graph_captured)
        self.assertFalse(restored.cuda_graph_hit)
        self.assertEqual(restored.cuda_graph_replay_count, 0)
        self.assertEqual(restored.cuda_graph_reason, "")

    def test_runner_status_preserves_any_timed_resident_cache_miss(self):
        merged = benchmark._merge_runner_status(
            {
                "joined_result_cache_bytes": 4096,
                "joined_result_cache_hit": False,
            },
            {
                "joined_result_cache_bytes": 4096,
                "joined_result_cache_hit": True,
            },
        )

        self.assertEqual(merged["joined_result_cache_bytes"], 4096)
        self.assertFalse(merged["joined_result_cache_hit"])

    def test_duckdb_memory_limit_parser_accepts_decimal_and_binary_units(self):
        self.assertEqual(benchmark._memory_limit_bytes("6GB"), 6_000_000_000)
        self.assertEqual(
            benchmark._memory_limit_bytes("5.5 GiB"),
            int(5.5 * 1024**3),
        )
        with self.assertRaises(ValueError):
            benchmark._memory_limit_bytes("unlimited")

    def test_clickbench_source_digest_binds_equal_size_content(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "hits.csv"
            source.write_bytes(b"row-a\n")
            first = benchmark._source_file_sha256(source)
            source.write_bytes(b"row-b\n")
            second = benchmark._source_file_sha256(source)

        self.assertNotEqual(first, second)
        self.assertEqual(len(first), 64)

    def test_cuda_preflight_fails_clearly_when_wsl_gpu_is_unavailable(self):
        probe = type("Probe", (), {"returncode": 0, "stdout": "RTX 4090", "stderr": ""})()
        with (
            patch.object(benchmark.subprocess, "run", return_value=probe),
            patch.object(benchmark.torch.cuda, "is_available", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA preflight failed.*wsl --shutdown"):
                benchmark._validate_cuda_health("cuda:0")

    def test_acceptance_requires_all_queries_and_canonical_coverage(self):
        benchmark._validate_acceptance_query_coverage(
            workload="clickbench",
            selector="all",
            total_query_count=43,
            selected_query_count=43,
        )
        benchmark._validate_acceptance_query_coverage(
            workload="tpch",
            selector="all",
            total_query_count=22,
            selected_query_count=22,
        )

        with self.assertRaises(ValueError):
            benchmark._validate_acceptance_query_coverage(
                workload="clickbench",
                selector="1",
                total_query_count=43,
                selected_query_count=1,
            )
        with self.assertRaises(ValueError):
            benchmark._validate_acceptance_query_coverage(
                workload="tpch",
                selector="all",
                total_query_count=22,
                selected_query_count=21,
            )
        with self.assertRaises(ValueError):
            benchmark._validate_acceptance_query_coverage(
                workload="clickbench",
                selector="all",
                total_query_count=42,
                selected_query_count=42,
            )
        with self.assertRaises(ValueError):
            benchmark._validate_acceptance_query_coverage(
                workload="tpch",
                selector="all",
                total_query_count=23,
                selected_query_count=23,
            )

    def test_acceptance_gate_allows_only_expected_scales(self):
        benchmark._validate_acceptance_target(
            workload="clickbench",
            rows=1_000_000,
            scale_factor=None,
            acceptance=True,
        )
        benchmark._validate_acceptance_target(
            workload="tpch",
            rows=None,
            scale_factor=1.0,
            acceptance=True,
        )
        with self.assertRaises(ValueError):
            benchmark._validate_acceptance_target(
                workload="clickbench",
                rows=100_000_000,
                scale_factor=None,
                acceptance=True,
            )
        with self.assertRaises(ValueError):
            benchmark._validate_acceptance_target(
                workload="tpch",
                rows=None,
                scale_factor=30.0,
                acceptance=True,
            )

        with self.assertRaises(ValueError):
            benchmark._validate_acceptance_target(
                workload="clickbench",
                rows=10_000_000,
                scale_factor=None,
                acceptance=True,
            )
        with self.assertRaises(ValueError):
            benchmark._validate_acceptance_target(
                workload="tpch",
                rows=None,
                scale_factor=10.0,
                acceptance=True,
            )

    def test_acceptance_threshold_cannot_be_lowered_below_two(self):
        benchmark._validate_threshold(2.0, acceptance=True)
        benchmark._validate_threshold(3.0, acceptance=True)
        benchmark._validate_threshold(1.25, acceptance=False)

        with self.assertRaisesRegex(ValueError, "at least 2"):
            benchmark._validate_threshold(1.999, acceptance=True)
        with self.assertRaises(ValueError):
            benchmark._validate_threshold(0.0, acceptance=False)

    def test_pinned_origin_main_sha_mismatch_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "SHA mismatch"):
            benchmark._validate_origin_main_commit(
                benchmark.PINNED_ORIGIN_MAIN_SHA,
                "0" * 40,
            )

    def test_tpch_origin_main_baseline_is_explicitly_unsupported(self):
        class _UnsupportedExecutor:
            @staticmethod
            def run_samples(**kwargs):
                raise benchmark.OriginMainBaselineUnsupported(
                    "BASELINE_UNSUPPORTED",
                    "ORIGIN_MAIN_HAS_NO_CANONICAL_TPCH_SQL_RUNNER",
                )

        samples, columns, rows, status, error = benchmark._run_samples(
            _UnsupportedExecutor(),
            qid=1,
            sql="SELECT 1",
            warmups=0,
            runs=1,
        )

        self.assertEqual(samples, [])
        self.assertEqual(columns, [])
        self.assertEqual(rows, tuple())
        self.assertEqual(status["support_code"], "BASELINE_UNSUPPORTED")
        self.assertIn("ORIGIN_MAIN_HAS_NO_CANONICAL_TPCH_SQL_RUNNER", error)

    def test_prepare_tpch_database_reuses_existing_file_when_not_rebuilding(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "tpch-sf10.duckdb"
            database_path.touch()
            with patch.object(benchmark, "prepare_tpch") as prepare:
                result = benchmark._prepare_tpch_database(database_path, scale_factor=10.0, rebuild=False)

        self.assertEqual(result, database_path.resolve())
        prepare.assert_not_called()

    def test_native_executor_builder_passes_eight_cpu_threads_to_public_connect(self):
        fake_connection = object()

        with patch.object(benchmark.tqex, "connect", return_value=fake_connection) as connect:
            executor = benchmark._build_executor(
                workload="clickbench",
                role="native",
                database_path="/tmp/clickbench.duckdb",
                device="cpu",
                native_mode="tqex-gpu",
                baseline_mode="python",
                hits_csv_path="/tmp/hits.csv",
                rebuild=False,
                require_native=True,
                rows=10_000_000,
                legacy_database_name="CLICKBENCH_10000000",
            )

        self.assertIs(executor.connection, fake_connection)
        self.assertEqual(connect.call_args.kwargs["cpu_threads"], benchmark.MAX_CPU_CORES)

    def test_duckdb_baseline_uses_a_separate_bounded_timed_connection(self):
        connection = unittest.mock.MagicMock()
        with patch.object(benchmark.duckdb, "connect", return_value=connection) as connect:
            executor = benchmark._build_executor(
                workload="clickbench",
                role="duckdb",
                database_path="/tmp/clickbench.duckdb",
                device="cpu",
                native_mode="tqex-gpu",
                baseline_mode="python",
                hits_csv_path="/tmp/hits.csv",
                rebuild=False,
                require_native=True,
                rows=1_000_000,
                legacy_database_name="CLICKBENCH_1000000",
            )

        self.assertIsInstance(executor, benchmark._DuckDBExecutor)
        self.assertTrue(connect.call_args.kwargs["read_only"])
        self.assertEqual(connect.call_args.kwargs["config"]["threads"], "8")
        self.assertEqual(connect.call_args.kwargs["config"]["memory_limit"], "6GB")
        executor.close()

    def test_tpch_legacy_executor_uses_the_pinned_origin_main_worker(self):
        sentinel = object()
        with patch.object(
            benchmark,
            "OriginMainBaselineExecutor",
            return_value=sentinel,
        ) as executor:
            built = benchmark._build_executor(
                workload="tpch",
                role="legacy",
                database_path="/tmp/tpch-sf1.duckdb",
                device="cuda:0",
                native_mode="tqex-gpu",
                baseline_mode="origin-main",
                hits_csv_path=None,
                rebuild=False,
                require_native=True,
                legacy_database_name=None,
                origin_main_worktree="/tmp/origin-main",
                origin_main_sha=benchmark.PINNED_ORIGIN_MAIN_SHA,
            )

        self.assertIs(built, sentinel)
        self.assertEqual(executor.call_args.kwargs["workload"], "tpch")
        self.assertEqual(
            executor.call_args.kwargs["expected_sha"],
            benchmark.PINNED_ORIGIN_MAIN_SHA,
        )
        self.assertEqual(
            executor.call_args.kwargs["worktree"], "/tmp/origin-main"
        )

    def test_native_support_status_queries_are_outside_the_timed_sql_region(self):
        class _Cursor:
            description = [("answer", None)]

            @staticmethod
            def fetchall():
                return [(42,)]

        class _Connection:
            def __init__(self):
                self.status_calls = 0

            def status(self):
                self.status_calls += 1
                return {
                    "selected_engine": "tqex",
                    "support_code": "SUPPORTED",
                    "native_physical_children": 0,
                    "cpu_fallback_executions": 0,
                    "aggregate_batch_cache_bytes": 4096,
                    "aggregate_batch_cache_hit": True,
                    "cuda_graph_captured": True,
                    "cuda_graph_hit": True,
                    "cuda_graph_replay_count": 7,
                    "cuda_graph_reason": "READY",
                }

            @staticmethod
            def execute(sql):
                self.assertEqual(sql, "SELECT 42")
                return _Cursor()

        native = object.__new__(benchmark._TqexSqlExecutor)
        native.mode = "tqex-gpu"
        native.device = "cpu"
        native.connection = _Connection()

        with patch.object(benchmark.time, "perf_counter", side_effect=[10.0, 10.25]):
            elapsed, columns, rows, status = benchmark._measure_executor(
                native, qid=1, sql="SELECT 42"
            )

        self.assertEqual(elapsed, 0.25)
        self.assertEqual(columns, ["answer"])
        self.assertEqual(rows, ((42,),))
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(native.connection.status_calls, 2)
        self.assertEqual(status["aggregate_batch_cache_bytes"], 4096)
        self.assertTrue(status["aggregate_batch_cache_hit"])
        self.assertTrue(status["cuda_graph_captured"])
        self.assertTrue(status["cuda_graph_hit"])
        self.assertEqual(status["cuda_graph_replay_count"], 7)
        self.assertEqual(status["cuda_graph_reason"], "READY")

    def test_run_samples_preserves_any_earlier_fallback_or_engine_change(self):
        executor = _FakeExecutor(
            {
                1: [
                    {
                        "elapsed": 0.2,
                        "columns": ["answer"],
                        "rows": [(1,)],
                        "status": {
                            "selected_engine": "duckdb",
                            "support_code": "UNSUPPORTED_OPERATOR",
                            "native_physical_children": 1,
                            "cpu_fallback_executions": 1,
                        },
                    },
                    {
                        "elapsed": 0.1,
                        "columns": ["answer"],
                        "rows": [(1,)],
                        "status": {
                            "selected_engine": "tqex",
                            "support_code": "SUPPORTED",
                            "native_physical_children": 0,
                            "cpu_fallback_executions": 0,
                        },
                    },
                ]
            }
        )

        samples, _, _, status, error = benchmark._run_samples(
            executor, qid=1, sql="SELECT 1", warmups=0, runs=2
        )

        self.assertEqual(samples, [0.2, 0.1])
        self.assertEqual(error, "")
        self.assertEqual(status["selected_engine"], "mixed")
        self.assertEqual(status["support_code"], "MIXED_SUPPORT")
        self.assertEqual(status["native_physical_children"], 1)
        self.assertEqual(status["cpu_fallback_executions"], 1)

    def test_run_samples_allows_warmup_transfer_but_preserves_any_timed_transfer(self):
        base_status = {
            "selected_engine": "tqex",
            "support_code": "SUPPORTED",
            "native_physical_children": 0,
            "cpu_fallback_executions": 0,
        }
        executor = _FakeExecutor(
            {
                1: [
                    {
                        "elapsed": 1.0,
                        "columns": ["answer"],
                        "rows": [(1,)],
                        "status": {
                            **base_status,
                            "native_scan_time_ns": 100,
                            "native_append_time_ns": 200,
                        },
                    },
                    {
                        "elapsed": 0.2,
                        "columns": ["answer"],
                        "rows": [(1,)],
                        "status": {
                            **base_status,
                            "native_scan_time_ns": 0,
                            "native_append_time_ns": 0,
                        },
                    },
                    {
                        "elapsed": 0.3,
                        "columns": ["answer"],
                        "rows": [(1,)],
                        "status": {
                            **base_status,
                            "native_scan_time_ns": 9,
                            "native_append_time_ns": 11,
                        },
                    },
                ]
            }
        )

        samples, _, _, status, error = benchmark._run_samples(
            executor, qid=1, sql="SELECT 1", warmups=1, runs=2
        )
        summary = benchmark._summarize_samples(samples, 1, status)

        self.assertEqual(error, "")
        self.assertEqual(status["native_scan_time_ns"], 9)
        self.assertEqual(status["native_append_time_ns"], 11)
        self.assertIn(
            "missed resident data",
            benchmark._pure_gpu_residency_error("tqex-gpu", summary),
        )
        self.assertIsNone(
            benchmark._pure_gpu_residency_error("tqex-hybrid", summary)
        )

    def test_required_native_rejects_unsupported_and_fallback_status(self):
        unsupported = benchmark._runner_requirement_error(
            selected_engine="duckdb",
            support_code="UNSUPPORTED_OPERATOR",
            native_physical_children=0,
            fallback_delta=0,
            require_native=True,
        )
        fallback = benchmark._runner_requirement_error(
            selected_engine="tqex",
            support_code="SUPPORTED",
            native_physical_children=0,
            fallback_delta=1,
            require_native=True,
        )

        self.assertIn("selected_engine=duckdb", unsupported)
        self.assertIn("fallback_executions", fallback)

    def test_schema_equal_ignores_identifier_case(self):
        self.assertTrue(benchmark._schema_equal(["REVENUE"], [("revenue", None)]))
        self.assertFalse(benchmark._schema_equal(["revenue"], [("profit", None)]))

    def test_legacy_oracle_comparison_ignores_generated_schema_labels(self):
        ok, detail = benchmark._compare_with_oracle(
            "tpch",
            1,
            ["sum((l_extendedprice * (1 - l_discount)))"],
            [(Decimal("123.45"),)],
            [("revenue", None)],
            [(Decimal("123.45"),)],
            oracle_connection=object(),
            compare_schema_labels=False,
        )

        self.assertTrue(ok)
        self.assertIn("legacy schema labels ignored", detail)

    def test_legacy_oracle_comparison_still_rejects_value_mismatch(self):
        ok, detail = benchmark._compare_with_oracle(
            "tpch",
            1,
            ["sum((l_extendedprice * (1 - l_discount)))"],
            [(Decimal("123.46"),)],
            [("revenue", None)],
            [(Decimal("123.45"),)],
            oracle_connection=object(),
            compare_schema_labels=False,
        )

        self.assertFalse(ok)
        self.assertIn("rows differ", detail)

    def test_tie_validator_exception_is_recorded_as_query_mismatch(self):
        with patch.object(
            benchmark.clickbench_verifier,
            "validate_nondeterministic_result",
            side_effect=RuntimeError("INTEGER -> DATE"),
        ):
            ok, detail = benchmark._compare_with_oracle(
                "clickbench",
                24,
                ["payload", "event_time"],
                [(1, "2013-07-01")],
                [("payload", None), ("event_time", None)],
                [(2, "2013-07-01")],
                oracle_connection=object(),
                compare_schema_labels=False,
            )

        self.assertFalse(ok)
        self.assertIn("legacy schema labels ignored", detail)
        self.assertIn("tie validation failed", detail)
        self.assertIn("INTEGER -> DATE", detail)

    def test_q41_legacy_date_is_normalized_before_tie_membership(self):
        captured = {}

        def validate(qid, rows, oracle_connection):
            captured["qid"] = qid
            captured["rows"] = rows
            return True, "valid bounded window"

        with patch.object(
            benchmark.clickbench_verifier,
            "validate_nondeterministic_result",
            side_effect=validate,
        ):
            ok, detail = benchmark._compare_with_oracle(
                "clickbench",
                41,
                ["URLHASH", "EVENTDATE", "PAGEVIEWS"],
                [(7, 20130715, 3)],
                [("URLHash", None), ("EventDate", None), ("PageViews", None)],
                [(8, date(2013, 7, 15), 3)],
                oracle_connection=object(),
                compare_schema_labels=False,
            )

        self.assertTrue(ok, detail)
        self.assertEqual(captured["qid"], 41)
        self.assertEqual(captured["rows"], [(7, date(2013, 7, 15), 3)])

    def test_q24_legacy_normalizes_only_date_typed_columns(self):
        with patch.object(benchmark.clickbench_verifier,
                          "validate_nondeterministic_result",
                          return_value=(True, "valid bounded window")) as validate:
            ok, detail = benchmark._compare_with_oracle(
                "clickbench", 24, ["D", "ID"], [(20130715, 20130715)],
                [("EventDate", "DATE"), ("CounterID", "INTEGER")],
                [(date(2013, 7, 15), 0)], oracle_connection=object(),
                compare_schema_labels=False)
            self.assertTrue(ok, detail)
            self.assertEqual(validate.call_args.args[1],
                             [(date(2013, 7, 15), 20130715)])
            ok, detail = benchmark._compare_with_oracle(
                "clickbench", 24, ["D"], [(20130231,)], [("EventDate", "DATE")],
                [(date(2013, 3, 1),)], oracle_connection=object(),
                compare_schema_labels=False)
            self.assertFalse(ok)
            self.assertIn("invalid", detail)

    def test_temporal_wire_normalization_never_masks_native_type_errors(self):
        args = ("clickbench", 7, ["value"], [(20130715,)],
                [("value", "DATE")], [(date(2013, 7, 15),)])
        self.assertFalse(benchmark._compare_with_oracle(
            *args, oracle_connection=object())[0])
        self.assertTrue(benchmark._compare_with_oracle(
            *args, oracle_connection=object(), compare_schema_labels=False)[0])

    def test_default_oracle_comparison_keeps_public_schema_strict(self):
        ok, detail = benchmark._compare_with_oracle(
            "tpch",
            1,
            ["generated_label"],
            [(Decimal("123.45"),)],
            [("revenue", None)],
            [(Decimal("123.45"),)],
            oracle_connection=object(),
        )

        self.assertFalse(ok)
        self.assertIn("schema differs", detail)

    @unittest.skip("replaced by the isolated pinned-worker residency contract")
    def test_clickbench_legacy_executor_prepares_and_releases_each_call(self):
        class _FakeContext:
            def __init__(self, name: str):
                self.name = name

            def clone(self):
                return _FakeContext(self.name + ".clone")

        class _FakeFrame:
            columns = ["answer"]

            def __init__(self, rows):
                self._rows = rows

            def itertuples(self, index=False, name=None):
                yield from self._rows

        class _FakeResultTable:
            def __init__(self, rows):
                self._rows = rows

            def get_Dataframe(self):
                return _FakeFrame(self._rows)

        class _FakeResidency:
            def __init__(self, qid: int):
                self.plan = {"qid": qid}
                self.context = _FakeContext(f"base-{qid}")

        residency_calls: list[tuple[int, str]] = []
        plan_exec_calls: list[tuple[str, dict[str, object]]] = []
        released_contexts: list[str] = []
        manager = object()

        class _FakePlannerSession:
            def __init__(self):
                self.closed = False
                self.thread_settings = []
                self.con = self

            def execute(self, sql):
                self.thread_settings.append(sql)
                return self

            def close(self):
                self.closed = True

        planner_session = _FakePlannerSession()
        cache_directory = tempfile.TemporaryDirectory()
        self.addCleanup(cache_directory.cleanup)
        (Path(cache_directory.name) / "HITS.tt").write_bytes(b"resident")

        class _FakeMetadata:
            @staticmethod
            def list_tables(database_name):
                return ["HITS"]

            @staticmethod
            def get_database_storage_path(database_name):
                return cache_directory.name

        with (
            patch.object(benchmark, "_source_file_sha256", return_value="a" * 64),
            patch.object(benchmark.tpch_main, "_load_tqex_database") as load_db,
            patch.object(benchmark.tpch_main, "MetadataManager", return_value=_FakeMetadata()),
            patch.object(benchmark.tpch_main, "Table_Manager", return_value=manager) as table_manager,
            patch.object(benchmark.tpch_main, "_build_cpu_schema_context", return_value="schema"),
            patch.object(benchmark.tpch_main, "_new_planner_session", return_value=planner_session),
            patch.object(
                benchmark.tpch_main,
                "_prepare_query_residency",
                side_effect=lambda qid, table_buffer, session, device, sql, verbose=False: residency_calls.append(
                    (qid, sql)
                )
                or _FakeResidency(qid),
            ),
            patch.object(
                benchmark.tpch_main,
                "execute_tqex_plan",
                side_effect=lambda context, plan: plan_exec_calls.append((context.name, plan))
                or _FakeResultTable([(plan["qid"],)]),
            ),
            patch.object(
                benchmark.tpch_main,
                "_release_query_context",
                side_effect=lambda context: released_contexts.append(context.name),
            ),
        ):
            executor = benchmark.ClickbenchLegacyPythonExecutor(
                hits_csv_path="/tmp/hits.csv",
                device="cpu",
                rows=10_000_000,
                rebuild=False,
            )
            columns1, rows1, status1 = executor.execute(1, "SELECT 1")
            columns2, rows2, status2 = executor.execute(1, "SELECT 1")
            executor.close()

        source_bound_name = "CLICKBENCH_10000000_" + "A" * 24
        load_db.assert_called_once_with(source_bound_name, "/tmp/hits.csv", rebuild=False)
        table_manager.assert_called_once_with(source_bound_name)
        self.assertEqual(residency_calls, [(1, "SELECT 1"), (1, "SELECT 1")])
        self.assertEqual(columns1, ["answer"])
        self.assertEqual(columns2, ["answer"])
        self.assertEqual(rows1, ((1,),))
        self.assertEqual(rows2, ((1,),))
        self.assertEqual(status1["selected_engine"], "tqex")
        self.assertEqual(status2["support_code"], "SUPPORTED")
        self.assertEqual(len(plan_exec_calls), 2)
        self.assertEqual(plan_exec_calls[0][0], "base-1.clone")
        self.assertEqual(plan_exec_calls[0][1], {"qid": 1})
        self.assertEqual(plan_exec_calls[1][0], "base-1.clone")
        self.assertEqual(residency_calls, [(1, "SELECT 1"), (1, "SELECT 1")])
        self.assertEqual(released_contexts.count("base-1.clone"), 2)
        self.assertEqual(released_contexts.count("base-1"), 2)
        self.assertTrue(planner_session.closed)
        self.assertEqual(
            planner_session.thread_settings,
            ["SET threads=8", "SET memory_limit='6GB'"],
        )

    def test_run_benchmark_records_symmetric_legacy_duckdb_and_native_timings(self):
        query = benchmark.QuerySpec(1, "SELECT 1")
        legacy = _FakeExecutor(
            {
                1: [
                    {"elapsed": 0.8, "columns": ["generated_column_0"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                    {"elapsed": 0.6, "columns": ["generated_column_0"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                    {"elapsed": 0.6, "columns": ["generated_column_0"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                ]
            }
        )
        duckdb_baseline = _FakeExecutor(
            {
                1: [
                    {"elapsed": 0.7, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "duckdb", "support_code": "MODE_DUCKDB", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                    {"elapsed": 0.5, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "duckdb", "support_code": "MODE_DUCKDB", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                    {"elapsed": 0.5, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "duckdb", "support_code": "MODE_DUCKDB", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                ]
            }
        )
        native = _FakeExecutor(
            {
                1: [
                    {"elapsed": 0.3, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                    {"elapsed": 0.2, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                    {"elapsed": 0.2, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                ]
            }
        )
        oracle = _FakeOracleConnection(
            {
                "SELECT 1": ([("answer", None)], [(1,)]),
            }
        )

        with (
            patch.object(benchmark, "_load_queries", return_value=[query]),
            patch.object(benchmark, "_prepare_clickbench_database", return_value=Path("/tmp/clickbench.duckdb")),
            patch.object(benchmark, "_clickbench_row_count", return_value=1_000_000),
            patch.object(
                benchmark,
                "_build_executor",
                side_effect=lambda **kwargs: {
                    "legacy": legacy,
                    "duckdb": duckdb_baseline,
                    "native": native,
                }[kwargs["role"]],
            ),
            patch.object(benchmark, "_measure_executor", side_effect=lambda executor, *, qid, sql: executor.measure(qid, sql)),
            patch.object(benchmark.duckdb, "connect", return_value=oracle),
        ):
            report = benchmark.run_benchmark(
                workload="clickbench",
                database="/tmp/clickbench.duckdb",
                device="cpu",
                native_mode="tqex-gpu",
                baseline_mode="auto",
                hits_csv="/tmp/hits.csv",
                legacy_database_name="CLICKBENCH_1000000",
                rows=1_000_000,
                scale_factor=None,
                queries="1",
                warmups=1,
                runs=2,
                threshold=2.0,
                acceptance=False,
                rebuild=False,
                require_native=True,
            )

        self.assertTrue(report.passed)
        result = report.results[0]
        self.assertEqual(result.legacy.samples, [0.6, 0.6])
        self.assertEqual(result.duckdb.samples, [0.5, 0.5])
        self.assertEqual(result.native.samples, [0.2, 0.2])
        self.assertAlmostEqual(result.legacy_ms, 600.0)
        self.assertAlmostEqual(result.duckdb_ms, 500.0)
        self.assertAlmostEqual(result.native_ms, 200.0)
        self.assertAlmostEqual(result.speedup_vs_legacy, 3.0)
        self.assertAlmostEqual(result.speedup_vs_duckdb, 2.5)
        self.assertTrue(result.passes_legacy_gate)
        self.assertTrue(result.passes_duckdb_gate)
        self.assertIn("legacy schema labels ignored", result.oracle_detail)
        self.assertEqual(result.native.selected_engine, "tqex")
        self.assertEqual(result.native.support_code, "SUPPORTED")
        self.assertEqual(result.native.native_physical_children, 0)
        self.assertEqual(result.native.cpu_fallback_executions, 0)
        self.assertEqual(report.observed_native_duckdb_threads, 8)
        self.assertEqual(report.observed_legacy_duckdb_threads, 8)
        self.assertEqual(report.observed_duckdb_baseline_threads, 8)
        self.assertEqual(report.observed_oracle_duckdb_threads, 8)
        self.assertEqual(report.duckdb_memory_limit, "6GB")
        self.assertEqual(report.observed_native_duckdb_memory_limit, "5.5 GiB")
        self.assertEqual(report.observed_legacy_duckdb_memory_limit, "5.5 GiB")
        self.assertEqual(report.observed_duckdb_baseline_memory_limit, "5.5 GiB")
        self.assertEqual(report.observed_oracle_duckdb_memory_limit, "5.5 GiB")
        self.assertLessEqual(report.observed_torch_intraop_threads, 8)
        self.assertLessEqual(report.observed_torch_interop_threads, 8)
        self.assertEqual(report.database_access, "read_only")
        self.assertEqual(
            report.residency_policy,
            "origin_main_workload_resident_before_timing",
        )
        self.assertEqual(report.timing_scope, benchmark.TIMING_SCOPE)
        self.assertEqual(report.schema_version, 5)
        self.assertEqual(
            report.legacy_baseline,
            f"origin-main-python-tqex@{benchmark.PINNED_ORIGIN_MAIN_SHA}",
        )
        self.assertEqual(report.legacy_commit_sha, benchmark.PINNED_ORIGIN_MAIN_SHA)
        self.assertTrue(report.duckdb_baseline.startswith("duckdb-"))
        self.assertEqual(report.legacy_database_name, "")
        self.assertEqual(report.legacy_source_sha256, "")
        self.assertEqual(report.legacy_storage_path, "")
        self.assertEqual(result.legacy.timing_scope, benchmark.TIMING_SCOPE)
        self.assertEqual(result.duckdb.timing_scope, benchmark.TIMING_SCOPE)
        self.assertEqual(result.native.timing_scope, benchmark.TIMING_SCOPE)
        result_json = json.loads(json.dumps(benchmark.asdict(result)))
        self.assertEqual(result_json["legacy_ms"], 600.0)
        self.assertEqual(result_json["duckdb_ms"], 500.0)
        self.assertEqual(result_json["native_ms"], 200.0)
        self.assertAlmostEqual(result_json["speedup_vs_legacy"], 3.0)
        self.assertAlmostEqual(result_json["speedup_vs_duckdb"], 2.5)
        self.assertTrue(result_json["passes_legacy_gate"])
        self.assertTrue(result_json["passes_duckdb_gate"])
        self.assertTrue(oracle.closed)
        self.assertTrue(legacy.closed)
        self.assertTrue(duckdb_baseline.closed)
        self.assertTrue(native.closed)

    def test_native_phase_is_constructed_only_after_legacy_phase_closes(self):
        query = benchmark.QuerySpec(1, "SELECT 1")
        status = {
            "selected_engine": "tqex",
            "support_code": "SUPPORTED",
            "native_physical_children": 0,
            "cpu_fallback_executions": 0,
        }
        events: list[str] = []

        class _OrderedLegacyExecutor(_FakeExecutor):
            def close(self):
                events.append("close-legacy")
                super().close()

        legacy = _OrderedLegacyExecutor(
            {
                1: [
                    {
                        "elapsed": 0.4,
                        "columns": ["generated_column_0"],
                        "rows": [(1,)],
                        "status": status,
                    }
                ]
            }
        )
        duckdb_baseline = _FakeExecutor(
            {
                1: [
                    {
                        "elapsed": 0.3,
                        "columns": ["answer"],
                        "rows": [(1,)],
                        "status": {
                            **status,
                            "selected_engine": "duckdb",
                            "support_code": "MODE_DUCKDB",
                        },
                    }
                ]
            }
        )
        native = _FakeExecutor(
            {
                1: [
                    {
                        "elapsed": 0.1,
                        "columns": ["answer"],
                        "rows": [(1,)],
                        "status": status,
                    }
                ]
            }
        )
        oracle = _FakeOracleConnection(
            {"SELECT 1": ([("answer", None)], [(1,)])}
        )

        def build_executor(**kwargs):
            role = kwargs["role"]
            events.append(f"build-{role}")
            return {
                "legacy": legacy,
                "duckdb": duckdb_baseline,
                "native": native,
            }[role]

        with (
            patch.object(benchmark, "_load_queries", return_value=[query]),
            patch.object(benchmark, "_prepare_clickbench_database"),
            patch.object(benchmark, "_clickbench_row_count", return_value=1_000_000),
            patch.object(benchmark, "_build_executor", side_effect=build_executor),
            patch.object(
                benchmark,
                "_measure_executor",
                side_effect=lambda executor, *, qid, sql: executor.measure(qid, sql),
            ),
            patch.object(benchmark.duckdb, "connect", return_value=oracle),
        ):
            benchmark.run_benchmark(
                workload="clickbench",
                database="/tmp/clickbench.duckdb",
                device="cpu",
                native_mode="tqex-gpu",
                baseline_mode="origin-main",
                hits_csv="/tmp/hits.csv",
                legacy_database_name="CLICKBENCH_1000000",
                rows=1_000_000,
                scale_factor=None,
                queries="1",
                warmups=0,
                runs=1,
                threshold=2.0,
                acceptance=False,
                rebuild=False,
                require_native=True,
            )

        self.assertLess(events.index("close-legacy"), events.index("build-duckdb"))
        self.assertLess(events.index("close-legacy"), events.index("build-native"))

    def test_legacy_phase_close_rejects_a_worker_that_is_still_running(self):
        class _RunningProcess:
            @staticmethod
            def poll():
                return None

        class _LegacyExecutor:
            worker = type("Worker", (), {"process": _RunningProcess()})()

            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        executor = _LegacyExecutor()
        with self.assertRaisesRegex(RuntimeError, "still running after close"):
            benchmark._close_legacy_phase(executor)

        self.assertTrue(executor.closed)

    def test_one_origin_main_query_failure_does_not_abort_later_queries(self):
        queries = [
            benchmark.QuerySpec(1, "SELECT 1"),
            benchmark.QuerySpec(2, "SELECT 2"),
        ]
        native_status = {
            "selected_engine": "tqex",
            "support_code": "SUPPORTED",
            "native_physical_children": 0,
            "cpu_fallback_executions": 0,
        }

        class _BulkLegacyExecutor(_FakeExecutor):
            def __init__(self):
                super().__init__({})

            def run_samples(self, *, qid, sql, warmups, runs):
                self.calls.append((qid, sql))
                if qid == 1:
                    raise RuntimeError("legacy Q1 failed")
                return (
                    [0.4],
                    ["generated_column_0"],
                    ((2,),),
                    {**native_status, "timing_scope": benchmark.ORIGIN_MAIN_TIMING_SCOPE},
                    "",
                )

        legacy = _BulkLegacyExecutor()
        duckdb_baseline = _FakeExecutor(
            {
                qid: [
                    {
                        "elapsed": 0.3,
                        "columns": ["answer"],
                        "rows": [(qid,)],
                        "status": {
                            **native_status,
                            "selected_engine": "duckdb",
                            "support_code": "MODE_DUCKDB",
                        },
                    }
                ]
                for qid in (1, 2)
            }
        )
        native = _FakeExecutor(
            {
                qid: [
                    {
                        "elapsed": 0.1,
                        "columns": ["answer"],
                        "rows": [(qid,)],
                        "status": native_status,
                    }
                ]
                for qid in (1, 2)
            }
        )
        oracle = _FakeOracleConnection(
            {
                "SELECT 1": ([("answer", None)], [(1,)]),
                "SELECT 2": ([("answer", None)], [(2,)]),
            }
        )

        with (
            patch.object(benchmark, "_load_queries", return_value=queries),
            patch.object(benchmark, "_prepare_clickbench_database"),
            patch.object(benchmark, "_clickbench_row_count", return_value=1_000_000),
            patch.object(
                benchmark,
                "_build_executor",
                side_effect=lambda **kwargs: {
                    "legacy": legacy,
                    "duckdb": duckdb_baseline,
                    "native": native,
                }[kwargs["role"]],
            ),
            patch.object(
                benchmark,
                "_measure_executor",
                side_effect=lambda executor, *, qid, sql: executor.measure(qid, sql),
            ),
            patch.object(benchmark.duckdb, "connect", return_value=oracle),
        ):
            report = benchmark.run_benchmark(
                workload="clickbench",
                database="/tmp/clickbench.duckdb",
                device="cpu",
                native_mode="tqex-gpu",
                baseline_mode="origin-main",
                hits_csv="/tmp/hits.csv",
                legacy_database_name="CLICKBENCH_1000000",
                rows=1_000_000,
                scale_factor=None,
                queries="1,2",
                warmups=0,
                runs=1,
                threshold=2.0,
                acceptance=False,
                rebuild=False,
                require_native=True,
            )

        self.assertEqual(legacy.calls, [(1, "SELECT 1"), (2, "SELECT 2")])
        self.assertEqual(len(report.results), 2)
        self.assertIn("legacy failed: RuntimeError: legacy Q1 failed", report.results[0].detail)
        self.assertEqual(report.results[1].status, "PASS")
        self.assertEqual([qid for qid, _ in native.calls], [1, 2])
        self.assertEqual([qid for qid, _ in duckdb_baseline.calls], [1, 2])

    def test_each_query_must_clear_both_speedup_gates(self):
        query = benchmark.QuerySpec(1, "SELECT 1")
        response_status = {
            "selected_engine": "tqex",
            "support_code": "SUPPORTED",
            "native_physical_children": 0,
            "cpu_fallback_executions": 0,
        }
        legacy = _FakeExecutor({1: [{"elapsed": 0.6, "columns": ["answer"], "rows": [(1,)], "status": response_status}]})
        duckdb_baseline = _FakeExecutor({1: [{"elapsed": 0.3, "columns": ["answer"], "rows": [(1,)], "status": {**response_status, "selected_engine": "duckdb", "support_code": "MODE_DUCKDB"}}]})
        native = _FakeExecutor({1: [{"elapsed": 0.2, "columns": ["answer"], "rows": [(1,)], "status": response_status}]})
        oracle = _FakeOracleConnection({"SELECT 1": ([("answer", None)], [(1,)])})

        with (
            patch.object(benchmark, "_load_queries", return_value=[query]),
            patch.object(benchmark, "_prepare_clickbench_database", return_value=Path("/tmp/clickbench.duckdb")),
            patch.object(benchmark, "_clickbench_row_count", return_value=1_000_000),
            patch.object(
                benchmark,
                "_build_executor",
                side_effect=lambda **kwargs: {
                    "legacy": legacy,
                    "duckdb": duckdb_baseline,
                    "native": native,
                }[kwargs["role"]],
            ),
            patch.object(benchmark, "_measure_executor", side_effect=lambda executor, *, qid, sql: executor.measure(qid, sql)),
            patch.object(benchmark.duckdb, "connect", return_value=oracle),
        ):
            report = benchmark.run_benchmark(
                workload="clickbench",
                database="/tmp/clickbench.duckdb",
                device="cpu",
                native_mode="tqex-gpu",
                baseline_mode="python",
                hits_csv="/tmp/hits.csv",
                legacy_database_name="CLICKBENCH_1000000",
                rows=1_000_000,
                scale_factor=None,
                queries="1",
                warmups=0,
                runs=1,
                threshold=2.0,
                acceptance=False,
                rebuild=False,
                require_native=True,
            )

        self.assertFalse(report.passed)
        self.assertTrue(report.results[0].passes_legacy_gate)
        self.assertFalse(report.results[0].passes_duckdb_gate)
        self.assertEqual(report.results[0].status, "FAIL")
        self.assertIn("DuckDB speedup=1.500 below", report.results[0].detail)

    def test_run_benchmark_closes_partial_startup_resources_on_native_failure(self):
        query = benchmark.QuerySpec(1, "SELECT 1")
        legacy = _FakeExecutor({1: []})
        duckdb_baseline = _FakeExecutor({1: []})
        oracle = _FakeOracleConnection({"SELECT 1": ([("answer", None)], [(1,)])})

        def build_executor(**kwargs):
            if kwargs["role"] == "legacy":
                return legacy
            if kwargs["role"] == "duckdb":
                return duckdb_baseline
            raise RuntimeError("native startup failed")

        with (
            patch.object(benchmark, "_load_queries", return_value=[query]),
            patch.object(benchmark, "_prepare_clickbench_database"),
            patch.object(benchmark, "_clickbench_row_count", return_value=1_000_000),
            patch.object(benchmark, "_build_executor", side_effect=build_executor),
            patch.object(benchmark.duckdb, "connect", return_value=oracle),
            self.assertRaisesRegex(RuntimeError, "native startup failed"),
        ):
            benchmark.run_benchmark(
                workload="clickbench",
                database="/tmp/clickbench.duckdb",
                device="cpu",
                native_mode="tqex-hybrid",
                baseline_mode="python",
                hits_csv="/tmp/hits.csv",
                legacy_database_name="CLICKBENCH_1000000",
                rows=1_000_000,
                scale_factor=None,
                queries="1",
                warmups=0,
                runs=1,
                threshold=2.0,
                acceptance=False,
                rebuild=False,
                require_native=True,
            )

        self.assertTrue(legacy.closed)
        self.assertTrue(duckdb_baseline.closed)
        self.assertTrue(oracle.closed)

    def test_run_benchmark_rejects_acceptance_subset_queries(self):
        query = benchmark.QuerySpec(1, "SELECT 1")
        with (
            patch.object(benchmark, "_load_queries", return_value=[query]),
            patch.object(benchmark, "_validate_cuda_health"),
        ):
            with self.assertRaisesRegex(ValueError, "acceptance mode requires queries=all"):
                benchmark.run_benchmark(
                    workload="clickbench",
                    database="/tmp/clickbench.duckdb",
                    device="cuda:0",
                    native_mode="tqex-gpu",
                    baseline_mode="auto",
                    hits_csv="/tmp/hits.csv",
                    legacy_database_name=None,
                    rows=1_000_000,
                    scale_factor=None,
                    queries="1",
                    warmups=0,
                    runs=1,
                    threshold=2.0,
                    acceptance=True,
                    rebuild=False,
                    require_native=True,
                )

    def test_acceptance_rejects_auto_mode_before_touching_data(self):
        with (
            patch.object(benchmark, "_prepare_clickbench_database") as prepare,
            self.assertRaisesRegex(ValueError, "tqex-gpu or tqex-hybrid"),
        ):
            benchmark.run_benchmark(
                workload="clickbench",
                database="/tmp/clickbench.duckdb",
                device="cpu",
                native_mode="auto",
                baseline_mode="python",
                hits_csv="/tmp/hits.csv",
                legacy_database_name="CLICKBENCH_1000000",
                rows=1_000_000,
                scale_factor=None,
                queries="all",
                warmups=0,
                runs=1,
                threshold=2.0,
                acceptance=True,
                rebuild=False,
                require_native=True,
            )

        prepare.assert_not_called()

    def test_acceptance_rejects_an_unresolved_auto_device_before_gpu_or_data(self):
        with (
            patch.object(benchmark, "_validate_cuda_health") as cuda_health,
            patch.object(benchmark, "_prepare_clickbench_database") as prepare,
            self.assertRaisesRegex(ValueError, "explicit cuda:N"),
        ):
            benchmark.run_benchmark(
                workload="clickbench",
                database="/tmp/clickbench.duckdb",
                device="auto",
                native_mode="tqex-gpu",
                baseline_mode="python",
                hits_csv="/tmp/hits.csv",
                legacy_database_name=None,
                rows=1_000_000,
                scale_factor=None,
                queries="all",
                warmups=1,
                runs=1,
                threshold=2.0,
                acceptance=True,
                rebuild=False,
                require_native=True,
            )

        cuda_health.assert_not_called()
        prepare.assert_not_called()

    def test_tpch_acceptance_rejects_an_explicit_legacy_cache_before_gpu_or_data(self):
        with (
            patch.object(benchmark, "_validate_cuda_health") as cuda_health,
            patch.object(benchmark, "_prepare_tpch_database") as prepare,
            self.assertRaisesRegex(ValueError, "source-bound legacy cache"),
        ):
            benchmark.run_benchmark(
                workload="tpch",
                database="/tmp/tpch-sf1.duckdb",
                device="cuda:0",
                native_mode="tqex-gpu",
                baseline_mode="python",
                hits_csv=None,
                legacy_database_name="TPCH",
                rows=None,
                scale_factor=1.0,
                queries="all",
                warmups=0,
                runs=1,
                threshold=2.0,
                acceptance=True,
                rebuild=False,
                require_native=True,
            )

        cuda_health.assert_not_called()
        prepare.assert_not_called()

    def test_run_samples_records_timeout_as_a_failed_runner(self):
        executor = _FakeExecutor({1: []})
        with patch.object(
            benchmark,
            "_measure_executor",
            side_effect=TimeoutError("query deadline exceeded"),
        ):
            samples, columns, rows, status, error = benchmark._run_samples(
                executor,
                qid=1,
                sql="SELECT 1",
                warmups=0,
                runs=1,
            )

        self.assertEqual(samples, [])
        self.assertEqual(columns, [])
        self.assertEqual(rows, tuple())
        self.assertEqual(status, {})
        self.assertIn("TimeoutError: query deadline exceeded", error)

    def test_interleaved_samples_flip_the_leading_engine_every_round(self):
        log: list[str] = []

        def recording(name: str, elapsed: float):
            def measure(qid, sql):
                log.append(name)
                return elapsed, ["answer"], ((1,),), {
                    "selected_engine": name,
                    "support_code": "SUPPORTED",
                    "native_physical_children": 0,
                    "cpu_fallback_executions": 0,
                }

            return measure

        duckdb_baseline = unittest.mock.Mock()
        duckdb_baseline.measure = recording("duckdb", 0.5)
        native = unittest.mock.Mock()
        native.measure = recording("native", 0.2)

        with patch.object(
            benchmark,
            "_measure_executor",
            side_effect=lambda executor, *, qid, sql: executor.measure(qid, sql),
        ):
            outputs = benchmark._run_interleaved_samples(
                {"duckdb": duckdb_baseline, "native": native},
                qid=1,
                sql="SELECT 1",
                warmups=0,
                runs=4,
                leader="native",
            )

        # Trailing edge case: a leader that never flips is exactly the block
        # sampling this replaces, so the order itself is the contract.
        self.assertEqual(
            log, ["native", "duckdb", "duckdb", "native",
                  "native", "duckdb", "duckdb", "native"]
        )
        self.assertEqual(outputs["native"][0], [0.2] * 4)
        self.assertEqual(outputs["duckdb"][0], [0.5] * 4)
        self.assertEqual(outputs["native"][3]["selected_engine"], "native")
        self.assertEqual(outputs["duckdb"][3]["selected_engine"], "duckdb")

    def test_interleaved_samples_keep_the_other_engine_when_one_fails(self):
        seen: list[str] = []
        duckdb_baseline = _FakeExecutor(
            {1: [
                {"elapsed": 0.5, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "duckdb", "support_code": "MODE_DUCKDB", "native_physical_children": 0, "cpu_fallback_executions": 0}},
            ] * 3}
        )
        native = _FakeExecutor(
            {1: [
                {"elapsed": 0.2, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                RuntimeError("native Q1 failed"),
            ]}
        )

        def measure(executor, *, qid, sql):
            seen.append("native" if executor is native else "duckdb")
            return executor.measure(qid, sql)

        with patch.object(benchmark, "_measure_executor", side_effect=measure):
            outputs = benchmark._run_interleaved_samples(
                {"duckdb": duckdb_baseline, "native": native},
                qid=1,
                sql="SELECT 1",
                warmups=0,
                runs=3,
                leader="duckdb",
            )

        # The failure must not erase the healthy engine's samples: that is the
        # whole point of dropping one side out instead of aborting the round.
        self.assertEqual(outputs["native"][0], [0.2])
        self.assertIn("RuntimeError: native Q1 failed", outputs["native"][4])
        self.assertEqual(outputs["duckdb"][0], [0.5, 0.5, 0.5])
        self.assertEqual(outputs["duckdb"][4], "")
        # Native runs once, then fails on its next turn; every later round must
        # skip it rather than re-raising into the healthy engine's samples.
        self.assertEqual(seen, ["duckdb", "native", "native", "duckdb", "duckdb"])

    def test_tpch_legacy_executor_runs_through_the_symmetric_gate(self):
        query = benchmark.QuerySpec(1, "SELECT 1")
        legacy = _FakeExecutor(
            {
                1: [
                    {"elapsed": 0.25, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                ]
            }
        )
        duckdb_baseline = _FakeExecutor(
            {
                1: [
                    {"elapsed": 0.3, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "duckdb", "support_code": "MODE_DUCKDB", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                ]
            }
        )
        native = _FakeExecutor(
            {
                1: [
                    {"elapsed": 0.1, "columns": ["answer"], "rows": [(1,)], "status": {"selected_engine": "tqex", "support_code": "SUPPORTED", "native_physical_children": 0, "cpu_fallback_executions": 0}},
                ]
            }
        )
        oracle = _FakeOracleConnection(
            {
                "SELECT 1": ([("answer", None)], [(1,)]),
            }
        )

        with (
            patch.object(benchmark, "_load_queries", return_value=[query]),
            patch.object(benchmark, "_prepare_tpch_database", return_value=Path("/tmp/tpch-sf10.duckdb")),
            patch.object(
                benchmark,
                "_build_executor",
                side_effect=lambda **kwargs: {
                    "legacy": legacy,
                    "duckdb": duckdb_baseline,
                    "native": native,
                }[kwargs["role"]],
            ),
            patch.object(benchmark, "_measure_executor", side_effect=lambda executor, *, qid, sql: executor.measure(qid, sql)),
            patch.object(benchmark.duckdb, "connect", return_value=oracle),
        ):
            report = benchmark.run_benchmark(
                workload="tpch",
                database="/tmp/tpch-sf10.duckdb",
                device="cpu",
                native_mode="tqex-gpu",
                baseline_mode="auto",
                hits_csv=None,
                legacy_database_name="TPCH",
                rows=None,
                scale_factor=1.0,
                queries="1",
                warmups=0,
                runs=1,
                threshold=2.0,
                acceptance=False,
                rebuild=False,
                require_native=True,
            )

        self.assertTrue(report.passed)
        self.assertEqual(report.workload, "tpch")
        self.assertEqual(report.results[0].status, "PASS")
        self.assertAlmostEqual(report.results[0].speedup_vs_legacy, 2.5)
        self.assertAlmostEqual(report.results[0].speedup_vs_duckdb, 3.0)

    def test_atomic_json_writer_uses_tempfile_fsync_and_replace(self):
        with tempfile.TemporaryDirectory() as tempdir:
            destination = Path(tempdir) / "report.json"
            payload = {"status": "PASS", "values": [1, 2, 3]}
            replace_calls: list[tuple[str, str]] = []
            fsync_calls = 0
            real_replace = benchmark.os.replace
            real_fsync = benchmark.os.fsync

            def _replace(src, dst):
                replace_calls.append((src, str(dst)))
                return real_replace(src, dst)

            def _fsync(fd):
                nonlocal fsync_calls
                fsync_calls += 1
                return real_fsync(fd)

            with (
                patch.object(benchmark.os, "replace", side_effect=_replace),
                patch.object(benchmark.os, "fsync", side_effect=_fsync),
            ):
                benchmark._write_json_atomic(destination, payload)

            self.assertTrue(destination.is_file())
            self.assertGreaterEqual(fsync_calls, 1)
            self.assertEqual(len(replace_calls), 1)
            self.assertEqual(Path(replace_calls[0][1]), destination)
            self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), payload)


if __name__ == "__main__":
    unittest.main()
