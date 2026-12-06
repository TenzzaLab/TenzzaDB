from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from test_workloads.clickbench import clickbench_helpers
from test_workloads.clickbench import verify_clickbench as verify


class _FakeQueryResult:
    def __init__(self, frame: pd.DataFrame):
        self._frame = frame

    def df(self):
        return self._frame


class _FakeConnection:
    def __init__(self, frame: pd.DataFrame, *, selected_engine: str, fallbacks: int):
        self._frame = frame
        self._status = {
            "selected_engine": selected_engine,
            "cpu_fallback_executions": fallbacks,
        }
        self.executed_sql: list[str] = []
        self.closed = False

    def execute(self, sql: str):
        self.executed_sql.append(sql)
        return _FakeQueryResult(self._frame)

    def status(self):
        return self._status

    def close(self):
        self.closed = True


class _FakeOracleConnection(_FakeConnection):
    pass


class ClickBenchPublicSqlTests(unittest.TestCase):
    def test_streaming_row_comparison_handles_order_and_unordered_multisets(self):
        self.assertTrue(verify.compare_rows([(1, "a"), (2, "b")], [(1, "a"), (2, "b")])[0])
        self.assertTrue(verify.compare_rows([(2, "b"), (1, "a")], [(1, "a"), (2, "b")])[0])
        self.assertFalse(verify.compare_rows([(1, "a")], [(2, "a")])[0])

    def test_fetch_rows_refuses_unsafe_result_materialization(self):
        class _ChunkCursor:
            def __init__(self):
                self.calls = 0

            def fetchmany(self, _size):
                self.calls += 1
                return [(self.calls,)] if self.calls <= 3 else []

        class _ChunkConnection:
            def execute(self, _sql):
                return _ChunkCursor()

        with self.assertRaisesRegex(RuntimeError, "refusing unsafe verifier materialization"):
            verify._fetch_rows(_ChunkConnection(), "SELECT value", max_rows=2)

    def test_duckdb_config_uses_bounded_memory_threads_and_spill_directory(self):
        config = verify._duckdb_config("/tmp/duckdb-spill")

        self.assertEqual(config["allow_unsigned_extensions"], "true")
        self.assertEqual(config["threads"], str(verify.CLICKBENCH_THREADS))
        self.assertEqual(config["memory_limit"], verify.CLICKBENCH_MEMORY_LIMIT)
        self.assertEqual(config["temp_directory"], "/tmp/duckdb-spill")

    def test_clickbench_loader_escapes_sql_literals(self):
        class _RecordingConnection:
            def __init__(self):
                self.statements: list[str] = []

            def execute(self, sql: str):
                self.statements.append(sql)
                if "information_schema.columns" in sql:
                    return _FakeColumnsQuery()
                return self

            def fetchall(self):
                return []

        class _FakeColumnsQuery:
            def fetchall(self):
                return [("column0",), ("column1",)]

        connection = _RecordingConnection()
        clickbench_helpers.import_clickbench_hits_csv(connection, Path("/tmp/O'Brien.csv"))

        joined = "\n".join(connection.statements)
        self.assertIn("'/tmp/O''Brien.csv'", joined)
        self.assertNotIn("'/tmp/O'Brien.csv'", joined)

    def test_native_requirement_helper_rejects_fallback_and_non_tqex_engine(self):
        self.assertIsNone(clickbench_helpers._clickbench_native_requirement_error("tqex", "SUPPORTED", 0, 0, True))
        self.assertIn(
            "selected_engine=duckdb",
            clickbench_helpers._clickbench_native_requirement_error("duckdb", "MODE_DUCKDB", 0, 0, True),
        )
        self.assertIn(
            "support_code=MODE_DUCKDB",
            clickbench_helpers._clickbench_native_requirement_error("tqex", "MODE_DUCKDB", 0, 0, True),
        )
        self.assertIn(
            "native_physical_children",
            clickbench_helpers._clickbench_native_requirement_error("tqex", "SUPPORTED", 1, 0, True),
        )
        self.assertIn(
            "cpu_fallback_executions",
            clickbench_helpers._clickbench_native_requirement_error("tqex", "SUPPORTED", 0, 1, True),
        )

    def test_verifier_marks_public_sql_fallback_as_failure_when_native_is_required(self):
        frame = pd.DataFrame({"answer": [42]})
        oracle = _FakeOracleConnection(frame, selected_engine="duckdb", fallbacks=0)
        target = _FakeConnection(frame, selected_engine="duckdb", fallbacks=3)

        stdout = io.StringIO()
        with (
            patch.object(verify.clickbench_helpers, "_prepare_clickbench_database", return_value=0.0),
            patch.object(verify, "build_oracle", return_value=oracle),
            patch.object(verify, "_ensure_clickbench_row_cap"),
            patch.object(verify, "_fetch_rows", return_value=[("answer", 42)]),
            patch.object(verify.tqex, "connect", return_value=target) as connect_mock,
            patch.object(sys, "argv", [
                "verify_clickbench.py",
                "--queries",
                "1",
                "--device",
                "cpu",
                "--mode",
                "tqex-gpu",
                "--require-native",
                "--database",
                "/tmp/clickbench_target.duckdb",
                "--oracle-db",
                "/tmp/clickbench_oracle.duckdb",
            ]),
            patch.object(sys, "stdout", stdout),
        ):
            verify.main()

        output = stdout.getvalue()
        self.assertIn("FAIL", output)
        self.assertIn("selected_engine=duckdb", output)
        self.assertIn("support_code=UNKNOWN", output)
        self.assertIn("native_physical_children=0", output)
        connect_mock.assert_called_once_with(
            "/tmp/clickbench_target.duckdb",
            mode="tqex-gpu",
            device="cpu",
            require_native=True,
            cpu_threads=verify.CLICKBENCH_THREADS,
            memory_limit=verify.CLICKBENCH_MEMORY_LIMIT,
            temp_directory=unittest.mock.ANY,
            read_only=True,
        )
        self.assertTrue(target.closed)
        self.assertTrue(oracle.closed)

    def test_verifier_propagates_explicit_cpu_and_memory_limits_to_both_connections(self):
        frame = pd.DataFrame({"answer": [42]})
        oracle = _FakeOracleConnection(frame, selected_engine="tqex", fallbacks=0)
        target = _FakeConnection(frame, selected_engine="tqex", fallbacks=0)

        stdout = io.StringIO()
        with (
            patch.object(verify.clickbench_helpers, "_prepare_clickbench_database", return_value=0.0),
            patch.object(verify, "build_oracle", return_value=oracle) as build_oracle_mock,
            patch.object(verify, "_ensure_clickbench_row_cap"),
            patch.object(verify, "_fetch_rows", return_value=[("answer", 42)]),
            patch.object(verify.tqex, "connect", return_value=target) as connect_mock,
            patch.object(sys, "argv", [
                "verify_clickbench.py",
                "--queries",
                "1",
                "--device",
                "cpu",
                "--mode",
                "tqex-gpu",
                "--cpu-threads",
                "3",
                "--memory-limit",
                "5GB",
                "--hits-csv",
                "/tmp/hits.csv",
                "--database",
                "/tmp/clickbench_target.duckdb",
                "--oracle-db",
                "/tmp/clickbench_oracle.duckdb",
            ]),
            patch.object(sys, "stdout", stdout),
        ):
            verify.main()

        connect_mock.assert_called_once_with(
            "/tmp/clickbench_target.duckdb",
            mode="tqex-gpu",
            device="cpu",
            require_native=False,
            cpu_threads=3,
            memory_limit="5GB",
            temp_directory=unittest.mock.ANY,
            read_only=True,
        )
        build_oracle_mock.assert_called_once_with(
            "/tmp/clickbench_oracle.duckdb",
            "/tmp/hits.csv",
            False,
            temp_directory=unittest.mock.ANY,
            cpu_threads=3,
            memory_limit="5GB",
        )

    def test_verifier_rejects_cuda_requests_when_the_gpu_is_unavailable(self):
        stdout = io.StringIO()
        with (
            patch.object(verify.torch.cuda, "is_available", return_value=False),
            patch.object(verify.clickbench_helpers, "_prepare_clickbench_database") as prepare,
            patch.object(verify, "build_oracle") as build_oracle,
            patch.object(verify.tqex, "connect") as connect_mock,
            patch.object(sys, "argv", [
                "verify_clickbench.py",
                "--queries",
                "1",
                "--device",
                "cuda:0",
                "--database",
                "/tmp/clickbench_target.duckdb",
                "--oracle-db",
                "/tmp/clickbench_oracle.duckdb",
            ]),
            patch.object(sys, "stdout", stdout),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA/WSL GPU preflight failed"):
                verify.main()

        prepare.assert_not_called()
        build_oracle.assert_not_called()
        connect_mock.assert_not_called()

    def test_clickbench_row_cap_rejects_databases_above_ten_million_rows(self):
        class _CountCursor:
            def fetchone(self):
                return (10_000_001,)

        class _CountConnection:
            def execute(self, sql: str):
                self.sql = sql
                return _CountCursor()

        with self.assertRaisesRegex(ValueError, "10_000_000|10000000"):
            verify._ensure_clickbench_row_cap(_CountConnection(), "target")

    def test_build_oracle_uses_bounded_duckdb_config(self):
        with (
            patch.object(verify.os.path, "exists", return_value=False),
            patch.object(verify.clickbench_helpers, "_prepare_clickbench_database", return_value=0.0),
            patch.object(verify.duckdb, "connect", return_value=object()) as connect_mock,
        ):
            oracle = verify.build_oracle(
                "/tmp/clickbench_oracle.duckdb",
                "/tmp/hits.csv",
                rebuild=True,
                temp_directory="/tmp/duckdb-spill",
            )

        self.assertIsNotNone(oracle)
        connect_mock.assert_called_once_with(
            "/tmp/clickbench_oracle.duckdb",
            config={
                "allow_unsigned_extensions": "true",
                "threads": str(verify.CLICKBENCH_THREADS),
                "memory_limit": verify.CLICKBENCH_MEMORY_LIMIT,
                "temp_directory": "/tmp/duckdb-spill",
            },
        )


if __name__ == "__main__":
    unittest.main()
