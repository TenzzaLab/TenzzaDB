import inspect
import unittest
from unittest.mock import patch

import duckdb

from test_workloads.clickbench import verify_clickbench


class _RecordingConnection:
    def __init__(self, connection):
        self._connection = connection
        self.statements: list[tuple[str, object]] = []

    def execute(self, sql, parameters=None):
        self.statements.append((sql, parameters))
        if parameters is None:
            return self._connection.execute(sql)
        return self._connection.execute(sql, parameters)


class BoundedTieValidationTests(unittest.TestCase):
    def setUp(self):
        self.oracle = duckdb.connect(":memory:", config={"threads": 1})

    def tearDown(self):
        self.oracle.close()

    def _validate(self, sql, rows, *, order_column=1, limit=2, offset=0):
        synthetic_qid = 999
        with patch.dict(
            verify_clickbench.TIE_POLICIES,
            {synthetic_qid: (order_column, limit, offset)},
        ), patch.object(verify_clickbench, "execution_sql", return_value=sql):
            return verify_clickbench.validate_nondeterministic_result(
                synthetic_qid,
                rows,
                self.oracle,
            )

    def test_accepts_valid_boundary_alternative_and_rejects_fabricated_payload(self):
        self.oracle.execute("CREATE TABLE sample(payload VARCHAR, score INTEGER)")
        self.oracle.executemany(
            "INSERT INTO sample VALUES (?, ?)",
            [("required", 10), ("tie-a", 5), ("tie-b", 5), ("tie-c", 5)],
        )
        sql = "SELECT payload, score FROM sample ORDER BY score DESC LIMIT 2"

        valid, detail = self._validate(sql, [("required", 10), ("tie-c", 5)])
        self.assertTrue(valid, detail)
        invalid, detail = self._validate(sql, [("required", 10), ("fabricated", 5)])
        self.assertFalse(invalid, detail)
        self.assertIn("absent from the bounded oracle candidate set", detail)

    def test_offset_uses_window_slice_and_allows_same_key_pre_offset_ties(self):
        self.oracle.execute("CREATE TABLE sample(payload VARCHAR, score INTEGER)")
        self.oracle.executemany(
            "INSERT INTO sample VALUES (?, ?)",
            [
                ("strictly-better", 10),
                ("pre-offset", 5),
                ("tie-a", 5),
                ("tie-b", 5),
                ("tie-c", 5),
            ],
        )
        sql = (
            "SELECT payload, score FROM sample "
            "ORDER BY score DESC LIMIT 2 OFFSET 2"
        )

        valid, detail = self._validate(
            sql,
            [("pre-offset", 5), ("tie-c", 5)],
            offset=2,
        )
        self.assertTrue(valid, detail)
        invalid, detail = self._validate(
            sql,
            [("strictly-better", 10), ("tie-c", 5)],
            offset=2,
        )
        self.assertFalse(invalid, detail)
        self.assertIn("ORDER BY key sequence", detail)
        fabricated, detail = self._validate(
            sql,
            [("fabricated", 5), ("tie-c", 5)],
            offset=2,
        )
        self.assertFalse(fabricated, detail)
        self.assertIn("absent from the bounded oracle candidate set", detail)

    def test_rejects_duplicate_beyond_oracle_candidate_multiplicity(self):
        self.oracle.execute("CREATE TABLE sample(payload VARCHAR, score INTEGER)")
        self.oracle.executemany(
            "INSERT INTO sample VALUES (?, ?)",
            [("tie-a", 5), ("tie-b", 5), ("tie-c", 5)],
        )
        sql = "SELECT payload, score FROM sample ORDER BY score DESC LIMIT 2"

        invalid, detail = self._validate(sql, [("tie-c", 5), ("tie-c", 5)])
        self.assertFalse(invalid, detail)
        self.assertIn("duplicate", detail)

    def test_null_boundary_uses_null_safe_parameterized_membership(self):
        self.oracle.execute("CREATE TABLE sample(payload VARCHAR, score INTEGER)")
        self.oracle.executemany(
            "INSERT INTO sample VALUES (?, ?)",
            [("required", 10), ("null-a", None), ("null-b", None)],
        )
        sql = "SELECT payload, score FROM sample ORDER BY score DESC LIMIT 2"

        valid, detail = self._validate(sql, [("required", 10), ("null-b", None)])
        self.assertTrue(valid, detail)
        invalid, detail = self._validate(sql, [("required", 10), ("fake", None)])
        self.assertFalse(invalid, detail)

    def test_q24_wide_row_policy_uses_the_same_bounded_membership_guard(self):
        self.oracle.execute("CREATE TABLE hits(url VARCHAR, event_time INTEGER)")
        self.oracle.executemany(
            "INSERT INTO hits VALUES (?, ?)",
            [("google-required", 1), ("google-tie-a", 2), ("google-tie-b", 2)],
        )
        sql = (
            "SELECT url, event_time FROM hits WHERE url LIKE '%google%' "
            "ORDER BY event_time LIMIT 2"
        )
        with patch.dict(verify_clickbench.TIE_POLICIES, {24: (1, 2, 0)}), patch.object(
            verify_clickbench,
            "execution_sql",
            return_value=sql,
        ):
            valid, detail = verify_clickbench.validate_nondeterministic_result(
                24,
                [("google-required", 1), ("google-tie-b", 2)],
                self.oracle,
            )
            self.assertTrue(valid, detail)
            invalid, detail = verify_clickbench.validate_nondeterministic_result(
                24,
                [("google-required", 1), ("fabricated", 2)],
                self.oracle,
            )
            self.assertFalse(invalid, detail)

    def test_generic_validation_executes_only_bounded_oracle_queries(self):
        self.oracle.execute("CREATE TABLE sample(payload VARCHAR, score INTEGER)")
        self.oracle.executemany(
            "INSERT INTO sample VALUES (?, ?)",
            [("required", 10), ("tie-a", 5), ("tie-b", 5)],
        )
        recording = _RecordingConnection(self.oracle)
        sql = "SELECT payload, score FROM sample ORDER BY score DESC LIMIT 2"
        synthetic_qid = 999
        with patch.dict(
            verify_clickbench.TIE_POLICIES,
            {synthetic_qid: (1, 2, 0)},
        ), patch.object(verify_clickbench, "execution_sql", return_value=sql):
            valid, detail = verify_clickbench.validate_nondeterministic_result(
                synthetic_qid,
                [("required", 10), ("tie-b", 5)],
                recording,
            )
        self.assertTrue(valid, detail)
        self.assertEqual(len(recording.statements), 1)
        self.assertTrue(all("LIMIT" in statement.upper() for statement, _ in recording.statements))
        self.assertTrue(any("VALUES" in statement.upper() for statement, _ in recording.statements))
        self.assertTrue(any(parameters for _, parameters in recording.statements))
        self.assertLessEqual(verify_clickbench.MAX_TIE_CANDIDATE_ROWS, 4_096)

        source = inspect.getsource(verify_clickbench)
        self.assertNotIn("_without_limit_offset", source)
        self.assertNotIn("fetchdf(", source)
        self.assertNotIn(".df()", source)

    def test_q32_accepts_valid_groups_outside_bounded_tie_prefix(self):
        self.oracle.execute(
            "CREATE TABLE hits(WatchID BIGINT, ClientIP INTEGER, "
            "IsRefresh INTEGER, ResolutionWidth INTEGER, SearchPhrase VARCHAR)"
        )
        rows = [
            (index + 1, index, index % 2, 1000 + index, "query")
            for index in range(verify_clickbench.MAX_TIE_CANDIDATE_ROWS + 32)
        ]
        self.oracle.executemany("INSERT INTO hits VALUES (?, ?, ?, ?, ?)", rows)
        self.oracle.execute(
            "INSERT INTO hits VALUES (?, ?, 99, 9999, '')",
            rows[-1][:2],
        )
        target_rows = [
            (watch_id, client_ip, 1, is_refresh, float(width))
            for watch_id, client_ip, is_refresh, width, _ in rows[-10:]
        ]

        valid, detail = verify_clickbench.validate_nondeterministic_result(
            32,
            target_rows,
            self.oracle,
        )

        self.assertTrue(valid, detail)
        self.assertIn("validated composite groups", detail)

    def test_q33_rejects_fabricated_composite_group_payload(self):
        self.oracle.execute(
            "CREATE TABLE hits(WatchID BIGINT, ClientIP INTEGER, "
            "IsRefresh INTEGER, ResolutionWidth INTEGER, SearchPhrase VARCHAR)"
        )
        self.oracle.executemany(
            "INSERT INTO hits VALUES (?, ?, ?, ?, ?)",
            [(index + 1, index, index % 2, 1000 + index, "") for index in range(10)],
        )
        target_rows = [
            (watch_id, client_ip, 1, is_refresh, float(width))
            for watch_id, client_ip, is_refresh, width, _ in [
                (index + 1, index, index % 2, 1000 + index, "") for index in range(10)
            ]
        ]
        target_rows[-1] = (*target_rows[-1][:-1], target_rows[-1][-1] + 1.0)

        valid, detail = verify_clickbench.validate_nondeterministic_result(
            33,
            target_rows,
            self.oracle,
        )

        self.assertFalse(valid, detail)
        self.assertIn("aggregate payload differs", detail)

    def test_q32_rejects_duplicate_composite_group_key(self):
        self.oracle.execute(
            "CREATE TABLE hits(WatchID BIGINT, ClientIP INTEGER, "
            "IsRefresh INTEGER, ResolutionWidth INTEGER, SearchPhrase VARCHAR)"
        )
        self.oracle.execute("INSERT INTO hits VALUES (1, 2, 0, 1000, 'query')")
        target_rows = [(1, 2, 1, 0, 1000.0)] * 10

        valid, detail = verify_clickbench.validate_nondeterministic_result(
            32,
            target_rows,
            self.oracle,
        )

        self.assertFalse(valid, detail)
        self.assertIn("duplicate composite group key", detail)


class VerifierExitCodeTests(unittest.TestCase):
    def test_all_pass_results_return_success(self):
        self.assertEqual(
            verify_clickbench.verification_exit_code(
                [{"status": "PASS"}, {"status": "PASS"}]
            ),
            0,
        )

    def test_mismatch_or_failure_returns_failure(self):
        for status in ("MISMATCH", "FAIL"):
            with self.subTest(status=status):
                self.assertEqual(
                    verify_clickbench.verification_exit_code(
                        [{"status": "PASS"}, {"status": status}]
                    ),
                    1,
                )


if __name__ == "__main__":
    unittest.main()
