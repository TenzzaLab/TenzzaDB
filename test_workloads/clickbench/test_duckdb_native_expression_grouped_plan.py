from collections import Counter
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb
import torch

from test_workloads.clickbench.info.sqls import sqls
from test_workloads.clickbench.verify_clickbench import validate_nondeterministic_result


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
LIBTORCH_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
LIBTORCH_PATH = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME
CLICKBENCH_1M_PATH = (
    PROJECT_ROOT
    / "test_workloads"
    / "clickbench"
    / "generate_data"
    / "clickbench-small-1000000.duckdb"
)


class DuckdbNativeExpressionGroupedPlanTests(unittest.TestCase):
    def setUp(self):
        if not EXTENSION_PATH.is_file():
            self.skipTest("DuckDB extension has not been built")
        if not LIBTORCH_PATH.is_file():
            self.skipTest("LibTorch backend has not been built")
        self.previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)

    def tearDown(self):
        if self.previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = self.previous_library

    def _open_connection(self, database=":memory:", *, read_only=False):
        connection = duckdb.connect(
            str(database),
            read_only=read_only,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        connection.execute(f"LOAD '{extension}'")
        return connection

    @staticmethod
    def _status(connection):
        row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in connection.description], row))

    @staticmethod
    def _configure_native(connection, mode, device, *, fusion="auto"):
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute(f"SET tqex_device='{device}'")
        connection.execute(f"SET tqex_expression_fusion='{fusion}'")
        connection.execute("SET tqex_required=true")

    def _assert_native_status(self, status, mode, fallback_count):
        self.assertEqual(status["requested_mode"], mode)
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], fallback_count)

    def _assert_clickbench(
        self, mode, device, *, fusion="auto", query_ids=(36, 43)
    ):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        target = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        oracle = duckdb.connect(
            str(CLICKBENCH_1M_PATH),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        try:
            self._configure_native(target, mode, device, fusion=fusion)
            for query_id in query_ids:
                with self.subTest(
                    query_id=query_id, mode=mode, device=device, fusion=fusion
                ):
                    expected = oracle.execute(sqls[query_id - 1]).fetchall()
                    before = self._status(target)["cpu_fallback_executions"]
                    actual = target.execute(sqls[query_id - 1]).fetchall()
                    status = self._status(target)
                    if actual != expected and query_id in (19, 35, 36):
                        valid, detail = validate_nondeterministic_result(
                            query_id, actual, oracle
                        )
                        self.assertTrue(valid, detail)
                    else:
                        self.assertEqual(actual, expected)
                    self._assert_native_status(status, mode, before)
                    if fusion == "required":
                        self.assertEqual(
                            status["expression_fusion_selected"],
                            query_id not in (35, 36),
                        )
        finally:
            oracle.close()
            target.close()

    def test_clickbench_q36_q43_keep_canonical_group_expression_plans(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            q36 = json.loads(
                connection.execute(
                    "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                    [sqls[35]],
                ).fetchone()[0]
            )
            q43 = json.loads(
                connection.execute(
                    "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                    [sqls[42]],
                ).fetchone()[0]
            )
            grouped36 = q36["children"][0]["children"][0]
            grouped43 = q43["children"][0]["children"][0]
            self.assertEqual(grouped36["op"], "HASH_GROUP_BY")
            self.assertEqual(len(grouped36["params"]["groups"]), 4)
            self.assertEqual(
                [group.get("fn") for group in grouped36["params"]["groups"]],
                [None, "subtract", "subtract", "subtract"],
            )
            self.assertEqual(grouped43["op"], "HASH_GROUP_BY")
            self.assertEqual(grouped43["params"]["groups"][0]["fn"], "date_trunc")
        finally:
            connection.close()

    def test_clickbench_q19_q35_keep_canonical_group_expression_plans(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            q19 = json.loads(
                connection.execute(
                    "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                    [sqls[18]],
                ).fetchone()[0]
            )
            q35 = json.loads(
                connection.execute(
                    "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
                    [sqls[34]],
                ).fetchone()[0]
            )
            grouped19 = q19["children"][0]["children"][0]
            grouped35 = q35["children"][0]["children"][0]
            self.assertEqual(grouped19["op"], "HASH_GROUP_BY")
            self.assertEqual(
                [group.get("fn") for group in grouped19["params"]["groups"]],
                [None, "minute", None],
            )
            self.assertEqual(
                grouped19["params"]["groups"][1]["args"][0]["alias"],
                "EventTime",
            )
            self.assertEqual(grouped35["op"], "HASH_GROUP_BY")
            self.assertEqual(grouped35["params"]["groups"][0]["const"], "1")
            self.assertEqual(grouped35["params"]["groups"][1]["alias"], "URL")
        finally:
            connection.close()

    def test_clickbench_q36_q43_prepare_as_childless_native(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            self._configure_native(connection, "tqex-hybrid", "cpu")
            for query_id in (36, 43):
                with self.subTest(query_id=query_id):
                    before = self._status(connection)["cpu_fallback_executions"]
                    connection.execute(
                        f"PREPARE tqex_expression_group_q{query_id} AS {sqls[query_id - 1]}"
                    )
                    self._assert_native_status(
                        self._status(connection), "tqex-hybrid", before
                    )
                    connection.execute(
                        f"DEALLOCATE tqex_expression_group_q{query_id}"
                    )
        finally:
            connection.close()

    def test_clickbench_q19_q35_prepare_as_childless_native(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        connection = self._open_connection(CLICKBENCH_1M_PATH, read_only=True)
        try:
            self._configure_native(connection, "tqex-hybrid", "cpu")
            for query_id in (19, 35):
                with self.subTest(query_id=query_id):
                    before = self._status(connection)["cpu_fallback_executions"]
                    connection.execute(
                        f"PREPARE tqex_derived_group_q{query_id} AS {sqls[query_id - 1]}"
                    )
                    self._assert_native_status(
                        self._status(connection), "tqex-hybrid", before
                    )
                    connection.execute(f"DEALLOCATE tqex_derived_group_q{query_id}")
        finally:
            connection.close()

    def test_minute_and_integral_constant_keys_match_duckdb_with_fusion_parity(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE minute_keys(user_id BIGINT, ts TIMESTAMP, phrase VARCHAR)"
            )
            rows = (
                [(1, "1969-12-31 23:59:59.999999", "pre",)] * 6
                + [(2, "1970-01-01 00:00:00", "epoch")] * 5
                + [(3, "1970-01-01 00:01:00", "minute-one")] * 4
                + [(4, "-infinity", "negative-infinity")] * 3
                + [(5, "infinity", "positive-infinity")] * 2
                + [(6, None, None)]
            )
            connection.executemany("INSERT INTO minute_keys VALUES (?, ?, ?)", rows)
            minute_query = (
                "SELECT user_id, extract(minute FROM ts) AS m, phrase, COUNT(*) AS c "
                "FROM minute_keys GROUP BY user_id, m, phrase ORDER BY c DESC LIMIT 10"
            )

            connection.execute("CREATE TABLE constant_urls(url VARCHAR)")
            connection.executemany(
                "INSERT INTO constant_urls VALUES (?)",
                [("alpha",)] * 5 + [("beta",)] * 3 + [(None,)] * 2,
            )
            constant_query = (
                "SELECT 1 AS one, url, COUNT(*) AS c FROM constant_urls "
                "GROUP BY 1, url ORDER BY c DESC LIMIT 10"
            )

            connection.execute("SET tqex_execution_mode='duckdb'")
            expected_minute = connection.execute(minute_query).fetchall()
            expected_constant = connection.execute(constant_query).fetchall()
            self.assertEqual(
                connection.execute(
                    "SELECT typeof(extract(minute FROM TIMESTAMP '1970-01-01'))"
                ).fetchone()[0],
                "BIGINT",
            )
            self.assertEqual({row[1] for row in expected_minute}, {None, 0, 1, 59})
            self.assertTrue(all(row[0] == 1 for row in expected_constant))

            for fusion in ("off", "required"):
                with self.subTest(fusion=fusion):
                    self._configure_native(
                        connection, "tqex-hybrid", "cpu", fusion=fusion
                    )
                    before = self._status(connection)["cpu_fallback_executions"]
                    self.assertEqual(
                        connection.execute(minute_query).fetchall(), expected_minute
                    )
                    minute_status = self._status(connection)
                    self.assertEqual(
                        connection.execute(constant_query).fetchall(), expected_constant
                    )
                    status = self._status(connection)
                    self._assert_native_status(status, "tqex-hybrid", before)
                    self.assertEqual(
                        minute_status["expression_fusion_selected"],
                        fusion == "required",
                    )
                    self.assertFalse(status["expression_fusion_selected"])
        finally:
            connection.close()

    def test_constant_group_key_elimination_preserves_empty_null_and_ties(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE constant_fold_urls(url VARCHAR)")
            query = (
                "SELECT CAST(-7 AS SMALLINT) AS k, url, COUNT(*) AS c "
                "FROM constant_fold_urls GROUP BY 1, url "
                "ORDER BY c DESC NULLS LAST LIMIT 10"
            )

            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            self.assertEqual(connection.execute(query).fetchall(), [])
            empty_status = self._status(connection)
            self._assert_native_status(empty_status, "tqex-hybrid", before)
            self.assertIn(
                "constant-group-keys-eliminated=1",
                empty_status["support_message"],
            )

            connection.executemany(
                "INSERT INTO constant_fold_urls VALUES (?)",
                [("alpha",)] * 2 + [("beta",)] * 2 + [(None,)] * 3,
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(actual, expected)
            self.assertEqual(actual[0], (-7, None, 3))
            self.assertEqual(
                Counter(actual[1:]),
                Counter(((-7, "alpha", 2), (-7, "beta", 2))),
            )
            self._assert_native_status(status, "tqex-hybrid", before)
            self.assertIn(
                "constant-group-keys-eliminated=1", status["support_message"]
            )
        finally:
            connection.close()

    def test_signed_integral_constant_key_types_and_extremes_are_exact(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE typed_constant_urls(url VARCHAR)")
            connection.executemany(
                "INSERT INTO typed_constant_urls VALUES (?)",
                [("alpha",)] * 3 + [("beta",)] * 2 + [(None,)],
            )
            cases = (
                ("TINYINT", -128),
                ("SMALLINT", -32768),
                ("INTEGER", -2147483648),
                ("BIGINT", -9223372036854775808),
            )
            for sql_type, value in cases:
                with self.subTest(sql_type=sql_type):
                    query = (
                        f"SELECT CAST({value} AS {sql_type}) AS k, url, "
                        "COUNT(*) AS c FROM typed_constant_urls "
                        "GROUP BY 1, url ORDER BY c DESC LIMIT 10"
                    )
                    connection.execute("SET tqex_execution_mode='duckdb'")
                    expected = connection.execute(query).fetchall()
                    self.assertEqual(
                        str(connection.sql(query).types[0]), sql_type
                    )
                    self._configure_native(
                        connection, "tqex-hybrid", "cpu", fusion="off"
                    )
                    before = self._status(connection)["cpu_fallback_executions"]
                    actual = connection.execute(query).fetchall()
                    self.assertEqual(actual, expected)
                    self.assertTrue(all(row[0] == value for row in actual))
                    self._assert_native_status(
                        self._status(connection), "tqex-hybrid", before
                    )
        finally:
            connection.close()

    def test_constant_group_key_uses_typed_literal_output_not_hidden_aggregate(self):
        header = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "include"
            / "tqex"
            / "native_plan.hpp"
        ).read_text(encoding="utf-8")
        lowering = (
            PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
        ).read_text(encoding="utf-8")
        execution = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")

        grouped_lowering = lowering.split("LowerGroupedTopNScan", 1)[1].split(
            "LowerGroupedUnorderedLimitScan", 1
        )[0]
        self.assertIn("NativeGroupedLiteralOutputSpec", header)
        self.assertIn("grouped_literal_outputs", header)
        self.assertIn("TryBuildGroupedLiteralOutput", grouped_lowering)
        self.assertNotIn("constant_output_aggregates", grouped_lowering)
        self.assertIn("GroupedLiteralOutputValue", execution)
        dictionary_output = execution.split(
            "if (state.grouped_dictionary_count_once_enabled)", 1
        )[1]
        self.assertIn("grouped_output_sources", dictionary_output)

    def test_affine_determinant_group_keys_preserve_empty_null_and_ties(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE affine_groups(x INTEGER)")
            query = (
                "SELECT x, x - 1 AS xm1, x + 2 AS xp2, COUNT(*) AS c "
                "FROM affine_groups GROUP BY x, xm1, xp2 "
                "ORDER BY c DESC NULLS LAST LIMIT 10"
            )

            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            self.assertEqual(connection.execute(query).fetchall(), [])
            empty_status = self._status(connection)
            self._assert_native_status(empty_status, "tqex-hybrid", before)
            self.assertIn(
                "affine-group-keys-eliminated=2",
                empty_status["support_message"],
            )

            connection.executemany(
                "INSERT INTO affine_groups VALUES (?)",
                [(7,)] * 4 + [(11,)] * 3 + [(None,)] * 3 + [(20,)] * 2,
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual = connection.execute(query).fetchall()
            status = self._status(connection)

            self.assertEqual(Counter(actual), Counter(expected))
            self.assertIn((7, 6, 9, 4), actual)
            self.assertIn((None, None, None, 3), actual)
            self._assert_native_status(status, "tqex-hybrid", before)
            self.assertIn(
                "affine-group-keys-eliminated=2", status["support_message"]
            )
        finally:
            connection.close()

    def test_affine_determinant_group_keys_keep_exact_signed_types(self):
        connection = self._open_connection()
        try:
            cases = (
                ("TINYINT", (-127, 0, 126)),
                ("SMALLINT", (-32767, 0, 32766)),
                ("INTEGER", (-2147483647, 0, 2147483646)),
                (
                    "BIGINT",
                    (-9223372036854775807, 0, 9223372036854775806),
                ),
            )
            for sql_type, values in cases:
                with self.subTest(sql_type=sql_type):
                    table = f"affine_{sql_type.lower()}"
                    connection.execute(f"CREATE TABLE {table}(x {sql_type})")
                    connection.executemany(
                        f"INSERT INTO {table} VALUES (?)",
                        [(values[0],)] * 3
                        + [(values[1],)] * 2
                        + [(values[2],)],
                    )
                    query = (
                        "SELECT x, "
                        f"x - CAST(1 AS {sql_type}) AS xm1, "
                        f"x + CAST(1 AS {sql_type}) AS xp1, COUNT(*) AS c "
                        f"FROM {table} GROUP BY x, xm1, xp1 "
                        "ORDER BY c DESC LIMIT 10"
                    )
                    connection.execute("SET tqex_execution_mode='duckdb'")
                    expected = connection.execute(query).fetchall()
                    self._configure_native(connection, "tqex-hybrid", "cpu")
                    before = self._status(connection)["cpu_fallback_executions"]
                    actual = connection.execute(query).fetchall()
                    self.assertEqual(actual, expected)
                    self.assertEqual(
                        [str(value) for value in connection.sql(query).types[:3]],
                        [sql_type, sql_type, sql_type],
                    )
                    self._assert_native_status(
                        self._status(connection), "tqex-hybrid", before
                    )
        finally:
            connection.close()

    def test_affine_determinant_group_key_overflow_fails_closed(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE affine_overflow(x BIGINT)")
            connection.executemany(
                "INSERT INTO affine_overflow VALUES (?)",
                [(-9223372036854775808,)]
                + [
                    (value,)
                    for value in range(20)
                    for _ in range(2)
                ],
            )
            query = (
                "SELECT x, x - CAST(1 AS BIGINT) AS xm1, COUNT(*) AS c "
                "FROM affine_overflow GROUP BY x, xm1 "
                "ORDER BY c DESC LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            with self.assertRaises(duckdb.OutOfRangeException):
                connection.execute(query).fetchall()

            self._configure_native(connection, "tqex-hybrid", "cpu")
            with self.assertRaises(duckdb.OutOfRangeException):
                connection.execute(query).fetchall()
        finally:
            connection.close()

    def test_minute_and_constant_mixed_keys_are_exact_across_native_morsels(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE derived_morsels AS SELECT "
                "CAST(g AS BIGINT) AS user_id, "
                "TIMESTAMP '1969-12-31 23:00:00' + g * INTERVAL '1 minute' AS ts, "
                "'phrase-' || CAST(g AS VARCHAR) AS phrase, "
                "'url-' || CAST(g AS VARCHAR) AS url "
                "FROM range(12) AS groups(g), "
                "LATERAL range(150000 + g * 5000) AS rows(j)"
            )
            row_count = connection.execute(
                "SELECT COUNT(*) FROM derived_morsels"
            ).fetchone()[0]
            self.assertGreater(row_count, 2 * 1024 * 1024)
            minute_query = (
                "SELECT user_id, extract(minute FROM ts) AS m, phrase, COUNT(*) AS c "
                "FROM derived_morsels GROUP BY user_id, m, phrase "
                "ORDER BY c DESC LIMIT 10"
            )
            constant_query = (
                "SELECT 1 AS one, url, COUNT(*) AS c FROM derived_morsels "
                "GROUP BY 1, url ORDER BY c DESC LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected_minute = connection.execute(minute_query).fetchall()
            expected_constant = connection.execute(constant_query).fetchall()

            for fusion in ("off", "required"):
                with self.subTest(fusion=fusion):
                    self._configure_native(
                        connection, "tqex-hybrid", "cpu", fusion=fusion
                    )
                    before = self._status(connection)["cpu_fallback_executions"]
                    self.assertEqual(
                        connection.execute(minute_query).fetchall(), expected_minute
                    )
                    minute_status = self._status(connection)
                    self.assertEqual(
                        connection.execute(constant_query).fetchall(),
                        expected_constant,
                    )
                    status = self._status(connection)
                    self._assert_native_status(status, "tqex-hybrid", before)
                    self.assertEqual(
                        minute_status["expression_fusion_selected"],
                        fusion == "required",
                    )
                    self.assertFalse(status["expression_fusion_selected"])
        finally:
            connection.close()

    def test_synthetic_expression_keys_preserve_null_temporal_and_empty_offset(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE integer_keys(a INTEGER)")
            connection.execute(
                "INSERT INTO integer_keys VALUES (5), (5), (2), (2), (2), (NULL), (NULL)"
            )
            numeric_query = (
                "SELECT a, a - 1, a - 2, a - 3, COUNT(*) AS c "
                "FROM integer_keys GROUP BY a, a - 1, a - 2, a - 3 "
                "ORDER BY c DESC LIMIT 10"
            )
            connection.execute("CREATE TABLE timestamp_keys(ts TIMESTAMP)")
            connection.execute(
                "INSERT INTO timestamp_keys VALUES "
                "(TIMESTAMP '-infinity'), (TIMESTAMP 'infinity'), "
                "(TIMESTAMP '1969-12-31 23:59:59.999999'), "
                "(TIMESTAMP '1970-01-01 00:00:01'), "
                "(TIMESTAMP '1970-01-01 00:00:02'), (NULL), (NULL)"
            )
            temporal_query = (
                "SELECT date_trunc('minute', ts) AS m, COUNT(*) AS c "
                "FROM timestamp_keys GROUP BY date_trunc('minute', ts) "
                "ORDER BY date_trunc('minute', ts) ASC NULLS FIRST LIMIT 4 OFFSET 1"
            )
            empty_offset_query = (
                "SELECT date_trunc('minute', ts) AS m, COUNT(*) AS c "
                "FROM timestamp_keys GROUP BY date_trunc('minute', ts) "
                "ORDER BY date_trunc('minute', ts) LIMIT 10 OFFSET 100"
            )

            connection.execute("SET tqex_execution_mode='duckdb'")
            expected_numeric = connection.execute(numeric_query).fetchall()
            expected_temporal = connection.execute(temporal_query).fetchall()
            expected_empty = connection.execute(empty_offset_query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            actual_numeric = connection.execute(numeric_query).fetchall()
            self.assertEqual(Counter(actual_numeric), Counter(expected_numeric))
            actual_temporal = connection.execute(temporal_query).fetchall()
            self.assertEqual(actual_temporal, expected_temporal)
            actual_empty = connection.execute(empty_offset_query).fetchall()
            self.assertEqual(actual_empty, expected_empty)
            self.assertEqual(actual_empty, [])
            self._assert_native_status(
                self._status(connection), "tqex-hybrid", before
            )
        finally:
            connection.close()

    def test_int32_group_expression_overflow_fails_without_fallback(self):
        connection = self._open_connection()
        try:
            connection.execute("CREATE TABLE overflow_keys(a INTEGER)")
            connection.execute("INSERT INTO overflow_keys VALUES (-2147483648), (7)")
            query = (
                "SELECT a, a - 1, COUNT(*) AS c FROM overflow_keys "
                "GROUP BY a, a - 1 ORDER BY c DESC LIMIT 10"
            )
            filtered_query = (
                "SELECT a, a - 1, COUNT(*) AS c FROM overflow_keys "
                "WHERE a <> -2147483648 "
                "GROUP BY a, a - 1 ORDER BY c DESC LIMIT 10"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected_filtered = connection.execute(filtered_query).fetchall()
            self._configure_native(connection, "tqex-hybrid", "cpu")
            before = self._status(connection)["cpu_fallback_executions"]
            with self.assertRaisesRegex(
                Exception, "Overflow in grouped affine determinant INTEGER"
            ):
                connection.execute(query).fetchall()
            self.assertEqual(
                connection.execute(filtered_query).fetchall(), expected_filtered
            )
            status = self._status(connection)
            self.assertEqual(status["selected_engine"], "tqex")
            self.assertEqual(status["support_code"], "SUPPORTED")
            self.assertEqual(status["native_physical_children"], 0)
            self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_noncanonical_group_expressions_remain_fail_closed(self):
        connection = self._open_connection()
        try:
            connection.execute(
                "CREATE TABLE unsupported_keys("
                "a INTEGER, ts TIMESTAMP, d DATE, z TIMESTAMPTZ)"
            )
            connection.execute(
                "INSERT INTO unsupported_keys VALUES "
                "(1, TIMESTAMP '1970-01-01', DATE '1970-01-01', "
                "TIMESTAMPTZ '1970-01-01 00:00:00+00')"
            )
            self._configure_native(connection, "tqex-hybrid", "cpu")
            unsupported = (
                "SELECT a + 1, COUNT(*) AS c FROM unsupported_keys GROUP BY a + 1 ORDER BY c DESC LIMIT 10",
                "SELECT CAST(a AS BIGINT), COUNT(*) AS c FROM unsupported_keys GROUP BY CAST(a AS BIGINT) ORDER BY c DESC LIMIT 10",
                "SELECT date_trunc('hour', ts), COUNT(*) AS c FROM unsupported_keys GROUP BY date_trunc('hour', ts) ORDER BY c DESC LIMIT 10",
                "SELECT date_trunc('minute', z), COUNT(*) AS c FROM unsupported_keys GROUP BY date_trunc('minute', z) ORDER BY c DESC LIMIT 10",
                "SELECT extract(hour FROM ts), a, COUNT(*) AS c FROM unsupported_keys GROUP BY 1, a ORDER BY c DESC LIMIT 10",
                "SELECT extract(minute FROM d), a, COUNT(*) AS c FROM unsupported_keys GROUP BY 1, a ORDER BY c DESC LIMIT 10",
                "SELECT extract(minute FROM z), a, COUNT(*) AS c FROM unsupported_keys GROUP BY 1, a ORDER BY c DESC LIMIT 10",
                "SELECT extract(minute FROM CAST(ts AS TIMESTAMPTZ)), a, COUNT(*) AS c FROM unsupported_keys GROUP BY 1, a ORDER BY c DESC LIMIT 10",
                "SELECT CAST(1.5 AS DOUBLE), a, COUNT(*) AS c FROM unsupported_keys GROUP BY 1, a ORDER BY c DESC LIMIT 10",
                "SELECT CAST(NULL AS INTEGER), a, COUNT(*) AS c FROM unsupported_keys GROUP BY 1, a ORDER BY c DESC LIMIT 10",
                "SELECT 'constant', a, COUNT(*) AS c FROM unsupported_keys GROUP BY 1, a ORDER BY c DESC LIMIT 10",
            )
            for query in unsupported:
                with self.subTest(query=query):
                    before = self._status(connection)["cpu_fallback_executions"]
                    with self.assertRaisesRegex(
                        duckdb.NotImplementedException,
                        "NATIVE_PLAN_UNAVAILABLE: UNSUPPORTED_EXPRESSION",
                    ):
                        connection.execute(query).fetchall()
                    status = self._status(connection)
                    self.assertEqual(status["selected_engine"], "none")
                    self.assertEqual(status["support_code"], "UNSUPPORTED_EXPRESSION")
                    self.assertEqual(status["cpu_fallback_executions"], before)
        finally:
            connection.close()

    def test_clickbench_q36_q43_are_exact_on_cpu(self):
        self._assert_clickbench("tqex-hybrid", "cpu")

    def test_clickbench_q19_q35_are_exact_on_cpu(self):
        self._assert_clickbench(
            "tqex-hybrid", "cpu", query_ids=(19, 35)
        )

    def test_clickbench_q36_q43_are_exact_with_required_cpu_fusion(self):
        self._assert_clickbench("tqex-hybrid", "cpu", fusion="required")

    def test_clickbench_q19_q35_are_exact_with_required_cpu_fusion(self):
        self._assert_clickbench(
            "tqex-hybrid", "cpu", fusion="required", query_ids=(19, 35)
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q36_q43_are_exact_on_pure_gpu(self):
        self._assert_clickbench("tqex-gpu", "cuda:0")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q19_q35_are_exact_on_pure_gpu(self):
        self._assert_clickbench(
            "tqex-gpu", "cuda:0", query_ids=(19, 35)
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q36_q43_are_exact_on_hybrid_cuda(self):
        self._assert_clickbench("tqex-hybrid", "cuda:0")

    @unittest.skipUnless(
        torch.cuda.is_available() and
        os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").startswith("cuda:"),
        "set TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:N for temporal replay coverage",
    )
    def test_temporal_minute_count_cuda_warm_replay_preserves_boundaries(self):
        device = os.environ["TQEX_TEST_DUCKDB_NATIVE_DEVICE"]
        query = (
            "SELECT date_trunc('minute', ts) AS m, COUNT(*) AS c "
            "FROM temporal_edges GROUP BY 1 "
            "ORDER BY 1 ASC NULLS FIRST LIMIT 6 OFFSET 1"
        )
        with tempfile.TemporaryDirectory(prefix="tqex-temporal-count-") as root:
            database = Path(root) / "temporal.duckdb"
            writer = duckdb.connect(str(database), config={"threads": 1})
            try:
                writer.execute("CREATE TABLE temporal_edges(ts TIMESTAMP)")
                writer.execute(
                    "INSERT INTO temporal_edges VALUES "
                    "(TIMESTAMP '-infinity'), (TIMESTAMP 'infinity'), "
                    "(TIMESTAMP '1969-12-31 23:59:59.999999'), "
                    "(TIMESTAMP '1969-12-31 23:59:00'), "
                    "(TIMESTAMP '1970-01-01 00:00:00'), "
                    "(TIMESTAMP '1970-01-01 00:00:59.999999'), "
                    "(TIMESTAMP '1970-01-01 00:01:00'), (NULL), (NULL)"
                )
            finally:
                writer.close()
            oracle = duckdb.connect(str(database), read_only=True, config={"threads": 1})
            try:
                expected = oracle.execute(query).fetchall()
            finally:
                oracle.close()
            for mode in ("tqex-gpu", "tqex-hybrid"):
                with self.subTest(mode=mode):
                    connection = self._open_connection(database, read_only=True)
                    try:
                        self._configure_native(connection, mode, device)
                        results = []
                        statuses = []
                        for _ in range(3):
                            results.append(connection.execute(query).fetchall())
                            statuses.append(self._status(connection))
                        self.assertEqual(results, [expected, expected, expected])
                        self.assertGreater(
                            statuses[0]["aggregate_batch_cache_bytes"], 0
                        )
                        self.assertFalse(
                            statuses[0]["aggregate_batch_cache_hit"]
                        )
                        self.assertTrue(
                            statuses[1]["aggregate_batch_cache_hit"]
                        )
                        self.assertTrue(
                            statuses[2]["aggregate_batch_cache_hit"]
                        )
                        self.assertEqual(
                            statuses[2]["native_physical_children"], 0
                        )
                        self.assertEqual(
                            statuses[2]["cpu_fallback_executions"], 0
                        )
                    finally:
                        connection.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_clickbench_q19_q35_are_exact_on_hybrid_cuda(self):
        self._assert_clickbench(
            "tqex-hybrid", "cuda:0", query_ids=(19, 35)
        )


if __name__ == "__main__":
    unittest.main()
