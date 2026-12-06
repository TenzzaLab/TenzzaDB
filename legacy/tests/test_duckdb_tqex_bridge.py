import unittest
from unittest.mock import patch

from src.planner import duckdb_tqex_bridge as bridge


class _FakeSqlResult:
    def fetchone(self):
        return ('{"op":"EMPTY"}', 0.0, 0.0)


class _FakeConnection:
    def __init__(self):
        self.executed_sql: list[str] = []
        self.closed = False

    def execute(self, sql: str):
        self.executed_sql.append(sql)
        return self

    def sql(self, sql: str, params=None):
        self.executed_sql.append(sql)
        return _FakeSqlResult()

    def close(self):
        self.closed = True


class DuckdbTqexBridgeCpuThreadTests(unittest.TestCase):
    def test_planner_session_rejects_cpu_threads_outside_one_to_eight(self):
        for cpu_threads in (0, 9, True):
            with self.subTest(cpu_threads=cpu_threads):
                with self.assertRaisesRegex(ValueError, "between 1 and 8"):
                    bridge.TqexPlannerSession(cpu_threads=cpu_threads)

    def test_planner_session_accepts_boundary_cpu_threads(self):
        for cpu_threads in (1, 8):
            with self.subTest(cpu_threads=cpu_threads):
                fake_connection = _FakeConnection()
                with patch.object(bridge.duckdb, "connect", return_value=fake_connection) as connect:
                    session = bridge.TqexPlannerSession(cpu_threads=cpu_threads)
                    session.close()

                self.assertEqual(connect.call_args.kwargs["config"]["threads"], str(cpu_threads))
                self.assertTrue(fake_connection.closed)

    def test_plan_json_helper_rejects_cpu_threads_outside_one_to_eight(self):
        for cpu_threads in (0, 9, True):
            with self.subTest(cpu_threads=cpu_threads):
                with self.assertRaisesRegex(ValueError, "between 1 and 8"):
                    bridge.get_tqex_plan_json_with_profile("SELECT 1", cpu_threads=cpu_threads)

    def test_plan_json_helper_accepts_boundary_cpu_threads(self):
        for cpu_threads in (1, 8):
            with self.subTest(cpu_threads=cpu_threads):
                fake_connection = _FakeConnection()
                with patch.object(bridge.duckdb, "connect", return_value=fake_connection) as connect:
                    plan_json, _ = bridge.get_tqex_plan_json_with_profile("SELECT 1", cpu_threads=cpu_threads)

                self.assertEqual(plan_json, '{"op":"EMPTY"}')
                self.assertEqual(connect.call_args.kwargs["config"]["threads"], str(cpu_threads))
                self.assertIn("LOAD '", fake_connection.executed_sql[0])


if __name__ == "__main__":
    unittest.main()
