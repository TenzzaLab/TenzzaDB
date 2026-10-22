import os
import json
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


class DuckdbHookTests(unittest.TestCase):
    def setUp(self):
        required = os.environ.get("TQEX_TEST_DUCKDB_HOOK_REQUIRED") == "1"
        if not EXTENSION_PATH.is_file():
            if required:
                self.fail(f"DuckDB extension is missing: {EXTENSION_PATH}")
            self.skipTest("DuckDB extension has not been built")
        self.connection = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "8"})
        self.connection.execute(f"LOAD '{EXTENSION_PATH}'")

    def tearDown(self):
        if hasattr(self, "connection"):
            self.connection.close()

    def test_plan_json_exact_bytes_match_pre_append_writer(self):
        # These bytes were captured from the previously built serializer before
        # its implementation changed. Do not regenerate them from the candidate.
        fixtures = json.loads((Path(__file__).parent / "fixtures" / "plan_json_exact.json").read_text())
        self.connection.execute("CREATE TABLE plan_fixture(a INTEGER, b INTEGER)")
        for index, fixture in enumerate(fixtures):
            with self.subTest(fixture=index):
                actual = self.connection.execute(
                    "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := ?)",
                    [fixture["sql"], fixture["optimizer"]],
                ).fetchone()[0]
                self.assertEqual(actual, fixture["expected"])
                # Covers JSON escaping separately from exact byte equivalence:
                # controls 0..31, quotes, backslash and UTF-8 survive parsing.
                parsed = json.loads(actual)
                self.assertIn("op", parsed)
                self.assertIn("children", parsed)
        escaped = json.loads(fixtures[-1]["expected"])["params"]["exprs"][0]
        self.assertEqual(escaped["alias"], ''.join(chr(i) for i in range(1, 32)) + '"\\雪')
        self.assertEqual(escaped["expr"]["alias"], escaped["alias"])
        self.assertIn(chr(0), escaped["expr"]["const"])

    def test_plan_json_status_rotation_preserves_exact_bytes_and_counts(self):
        self.connection.execute("PREPARE json_status AS SELECT * FROM tqex_hook_status()")

        def status():
            row = self.connection.execute("EXECUTE json_status").fetchone()
            return dict(zip([column[0] for column in self.connection.description], row))

        before = status()
        self.assertEqual(status(), before)
        self.assertEqual(self.connection.execute('SELECT 17 AS "quote""\\雪"').fetchone(), (17,))
        first = status()
        self.assertEqual(first["previous_plan_json"], before["last_plan_json"])
        self.assertIn('"alias":"quote\\"\\\\雪"', first["last_plan_json"])
        self.assertEqual(self.connection.execute("SELECT 29 AS next_alias").fetchone(), (29,))
        second = status()
        self.assertEqual(second["previous_plan_json"], first["last_plan_json"])
        self.assertEqual(status(), second)
        for previous, current in [(before, first), (first, second)]:
            for counter in ["captured_plans", "finalized_plans", "physical_handoffs"]:
                self.assertEqual(current[counter], previous[counter] + 1)
            self.assertIsInstance(json.loads(current["last_plan_json"]), dict)

    def test_optimizer_hook_captures_plan_and_preserves_cpu_result(self):
        self.connection.execute("CREATE TABLE hits(a INTEGER)")
        self.connection.execute("INSERT INTO hits VALUES (1), (2), (3)")
        self.connection.execute("PREPARE status_stmt AS SELECT * FROM tqex_hook_status()")

        first_status = self.connection.execute("EXECUTE status_stmt").fetchone()
        columns = [item[0] for item in self.connection.description]
        first_status_by_name = dict(zip(columns, first_status))
        second_status = self.connection.execute("EXECUTE status_stmt").fetchone()
        second_status_by_name = dict(zip([item[0] for item in self.connection.description], second_status))
        result = self.connection.execute("SELECT SUM(a) FROM hits").fetchone()[0]
        third_status = self.connection.execute("EXECUTE status_stmt").fetchone()
        third_status_by_name = dict(zip([item[0] for item in self.connection.description], third_status))
        empty_result = self.connection.execute("SELECT a FROM hits WHERE FALSE").fetchall()
        fourth_status = self.connection.execute("EXECUTE status_stmt").fetchone()
        fourth_status_by_name = dict(zip([item[0] for item in self.connection.description], fourth_status))

        self.assertEqual(result, 6)
        self.assertIsNotNone(first_status)
        self.assertIsNotNone(second_status)
        self.assertIsNotNone(third_status)
        self.assertEqual(empty_result, [])
        self.assertIsNotNone(fourth_status)
        self.assertEqual(first_status_by_name, second_status_by_name)
        self.assertEqual(third_status_by_name["captured_plans"], second_status_by_name["captured_plans"] + 1)
        self.assertEqual(third_status_by_name["finalized_plans"], second_status_by_name["finalized_plans"] + 1)
        self.assertEqual(
            third_status_by_name["physical_handoffs"],
            second_status_by_name["physical_handoffs"] + 1,
        )
        self.assertEqual(
            third_status_by_name["cpu_fallback_executions"], second_status_by_name["cpu_fallback_executions"]
        )
        self.assertEqual(
            third_status_by_name["native_query_plans"],
            second_status_by_name["native_query_plans"] + 1,
        )
        self.assertEqual(
            third_status_by_name["native_query_executions"],
            second_status_by_name["native_query_executions"] + 1,
        )
        self.assertEqual(third_status_by_name["selected_engine"], "tqex")
        self.assertIn("HASH_GROUP_BY", third_status_by_name["last_plan_json"])
        self.assertEqual(fourth_status_by_name["captured_plans"], third_status_by_name["captured_plans"] + 1)
        self.assertEqual(fourth_status_by_name["finalized_plans"], third_status_by_name["finalized_plans"] + 1)
        self.assertEqual(fourth_status_by_name["physical_handoffs"], third_status_by_name["physical_handoffs"] + 1)
        self.assertEqual(
            fourth_status_by_name["cpu_fallback_executions"],
            third_status_by_name["cpu_fallback_executions"],
        )
        self.assertEqual(
            fourth_status_by_name["native_query_plans"], third_status_by_name["native_query_plans"] + 1
        )
        self.assertEqual(
            fourth_status_by_name["native_query_executions"],
            third_status_by_name["native_query_executions"] + 1,
        )
        self.assertEqual(fourth_status_by_name["selected_engine"], "tqex")
        self.assertTrue(first_status_by_name["physical_handoff_enabled"])

    def test_repeated_identical_plans_reuse_exact_json_and_track_changes(self):
        # The hook memoizes the plan JSON per statement shape so the optimizer
        # path does not rebuild it on every execution. Reuse must still return
        # exact bytes, rotate previous/last the same way, and must never hand
        # back the previous statement's JSON once the plan actually changes.
        self.connection.execute("CREATE TABLE plan_reuse(a INTEGER, b INTEGER)")
        self.connection.execute("INSERT INTO plan_reuse VALUES (1, 10), (2, 20)")

        def status():
            row = self.connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
            return dict(zip([column[0] for column in self.connection.description], row))

        status()  # opt the connection into the hook before timing anything
        first_sql = "SELECT a + 1 AS x FROM plan_reuse"
        self.connection.execute(first_sql).fetchall()
        first = status()
        self.connection.execute(first_sql).fetchall()
        repeat = status()
        self.assertEqual(repeat["last_plan_json"], first["last_plan_json"])
        self.assertEqual(repeat["previous_plan_json"], first["last_plan_json"])
        self.assertEqual(repeat["captured_plans"], first["captured_plans"] + 1)
        self.assertIsInstance(json.loads(repeat["last_plan_json"]), dict)

        changed_sql = "SELECT a + 2 AS x FROM plan_reuse"
        self.connection.execute(changed_sql).fetchall()
        changed = status()
        self.assertNotEqual(changed["last_plan_json"], repeat["last_plan_json"])
        self.assertEqual(changed["previous_plan_json"], repeat["last_plan_json"])
        self.assertIn('"const":"2"', changed["last_plan_json"])

        # Returning to the first shape must reserialize rather than reuse the
        # second statement's memoized JSON.
        self.connection.execute(first_sql).fetchall()
        back = status()
        self.assertEqual(back["last_plan_json"], first["last_plan_json"])
        self.assertNotEqual(back["last_plan_json"], changed["last_plan_json"])

    def test_plan_fingerprint_tracks_every_serialized_operator_and_expression_field(self):
        # The hook trusts a 64-bit fingerprint to decide whether it may reuse
        # the previous plan JSON. That is only safe while the fingerprint
        # covers every field TqexPlanGenerator serializes: the moment a field
        # is added to the writer but not to FingerprintOperator, two genuinely
        # different plans collide and the hook hands back stale JSON. Each pair
        # below differs in exactly one serialized operator/expression field and
        # must therefore reserialize, while repeating one statement must reuse
        # its bytes exactly.
        self.connection.execute("CREATE TABLE fingerprint_a(a INTEGER, b INTEGER)")
        self.connection.execute("CREATE TABLE fingerprint_b(a INTEGER, b INTEGER)")
        self.connection.execute(
            "INSERT INTO fingerprint_a VALUES (1, 10), (2, 20), (4, 5)"
        )
        self.connection.execute(
            "INSERT INTO fingerprint_b VALUES (1, 10), (2, 20), (4, 5)"
        )

        def status():
            row = self.connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
            return dict(zip([column[0] for column in self.connection.description], row))

        def plan_json(sql):
            self.connection.execute(sql).fetchall()
            return status()["last_plan_json"]

        status()  # arm the hook before recording any plan
        mutations = (
            ("constant value", "SELECT a + 1 AS x FROM fingerprint_a",
             "SELECT a + 2 AS x FROM fingerprint_a"),
            ("column reference", "SELECT a AS x FROM fingerprint_a",
             "SELECT b AS x FROM fingerprint_a"),
            ("table identity", "SELECT a AS x FROM fingerprint_a",
             "SELECT a AS x FROM fingerprint_b"),
            ("projection alias", "SELECT a AS x FROM fingerprint_a",
             "SELECT a AS y FROM fingerprint_a"),
            ("comparison operator", "SELECT a AS x FROM fingerprint_a WHERE b > 0",
             "SELECT a AS x FROM fingerprint_a WHERE b < 0"),
            ("aggregate function", "SELECT a, COUNT(*) AS c FROM fingerprint_a GROUP BY a",
             "SELECT a, SUM(b) AS c FROM fingerprint_a GROUP BY a"),
            ("aggregate distinct", "SELECT COUNT(b) AS c FROM fingerprint_a",
             "SELECT COUNT(DISTINCT b) AS c FROM fingerprint_a"),
            ("group key", "SELECT a, COUNT(*) AS c FROM fingerprint_a GROUP BY a",
             "SELECT b, COUNT(*) AS c FROM fingerprint_a GROUP BY b"),
            ("order direction", "SELECT a AS x FROM fingerprint_a ORDER BY a",
             "SELECT a AS x FROM fingerprint_a ORDER BY a DESC"),
            ("limit constant", "SELECT a AS x FROM fingerprint_a LIMIT 1",
             "SELECT a AS x FROM fingerprint_a LIMIT 2"),
            ("offset constant", "SELECT a AS x FROM fingerprint_a LIMIT 2 OFFSET 1",
             "SELECT a AS x FROM fingerprint_a LIMIT 2 OFFSET 2"),
            ("join condition",
             "SELECT l.a AS x FROM fingerprint_a l JOIN fingerprint_b r ON l.a = r.a",
             "SELECT l.a AS x FROM fingerprint_a l JOIN fingerprint_b r ON l.a = r.b"),
            ("case result constant",
             "SELECT CASE WHEN a > 0 THEN 1 ELSE 0 END AS x FROM fingerprint_a",
             "SELECT CASE WHEN a > 0 THEN 2 ELSE 0 END AS x FROM fingerprint_a"),
            ("function name", "SELECT abs(a) AS x FROM fingerprint_a",
             "SELECT sqrt(a) AS x FROM fingerprint_a"),
        )
        for label, baseline, mutated in mutations:
            with self.subTest(field=label):
                baseline_json = plan_json(baseline)
                self.assertIsInstance(json.loads(baseline_json), dict)
                self.assertEqual(baseline_json, plan_json(baseline))
                self.assertNotEqual(baseline_json, plan_json(mutated))


if __name__ == "__main__":
    unittest.main()
