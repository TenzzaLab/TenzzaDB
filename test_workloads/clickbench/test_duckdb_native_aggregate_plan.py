from datetime import date, datetime
from decimal import Decimal
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import tqex

from test_workloads.clickbench.info.sqls import sqls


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
LIBTORCH_PATH = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
CLICKBENCH_1M_PATH = (
    PROJECT_ROOT
    / "test_workloads"
    / "clickbench"
    / "generate_data"
    / "clickbench-small-1000000.duckdb"
)


class DuckdbNativeAggregatePlanTests(unittest.TestCase):
    def setUp(self):
        if not EXTENSION_PATH.is_file():
            self.skipTest("DuckDB extension has not been built")
        if not LIBTORCH_PATH.is_file():
            self.skipTest("LibTorch backend has not been built")
        self.previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
        self.connection = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "8"})
        extension = str(EXTENSION_PATH).replace("'", "''")
        self.connection.execute(f"LOAD '{extension}'")
        self.connection.execute("SET threads=8")
        self.connection.execute("SET tqex_device='cpu'")
        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_required=true")

    def tearDown(self):
        if hasattr(self, "connection"):
            self.connection.close()
        if self.previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = self.previous_library

    def status(self):
        row = self.connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([item[0] for item in self.connection.description], row))

    def assert_childless_tqex(self):
        status = self.status()
        self.assertEqual(status["requested_mode"], "tqex-hybrid")
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["support_code"], "SUPPORTED")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_multiple_aggregates_share_one_childless_scan(self):
        self.connection.execute("CREATE TABLE values_to_reduce(a INTEGER, b DOUBLE)")
        self.connection.execute(
            "INSERT INTO values_to_reduce VALUES (1, 1.5), (NULL, 2.5), (3, NULL), (-2, 4.0)"
        )

        result = self.connection.execute(
            "SELECT SUM(a), COUNT(*), COUNT(a), MIN(a), MAX(a), AVG(b) "
            "FROM values_to_reduce"
        ).fetchone()

        self.assertEqual(result[:5], (2, 4, 3, -2, 3))
        self.assertTrue(math.isclose(result[5], 8.0 / 3.0, rel_tol=1e-12))
        self.assert_childless_tqex()

    def test_clickbench_q30_lowers_to_shared_ungrouped_affine_replay(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        attached_path = str(CLICKBENCH_1M_PATH).replace("'", "''")
        self.connection.execute(
            f"ATTACH '{attached_path}' AS clickbench (READ_ONLY)"
        )
        query = sqls[29].replace("FROM hits", "FROM clickbench.hits")
        self.connection.execute("SET tqex_execution_mode='duckdb'")
        self.connection.execute("SET tqex_required=false")
        expected = self.connection.execute(query).fetchone()

        self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        self.connection.execute("SET tqex_device='cpu'")
        self.connection.execute("SET tqex_required=true")
        actual = self.connection.execute(query).fetchone()
        status = self.status()

        self.assertEqual(len(actual), 90)
        self.assertEqual(actual, expected)
        self.assertIn(
            "affine SUM rewrite lowered to prepared ungrouped aggregate replay",
            status["support_message"],
        )
        self.assert_childless_tqex()

    def test_empty_and_all_null_inputs_follow_duckdb_semantics(self):
        self.connection.execute("CREATE TABLE empty_values(a INTEGER)")
        empty = self.connection.execute(
            "SELECT COUNT(*), COUNT(a), SUM(a), MIN(a), MAX(a), AVG(a) FROM empty_values"
        ).fetchone()
        self.assertEqual(empty[:2], (0, 0))
        self.assertEqual(empty[2:], (None, None, None, None))

        self.connection.execute("INSERT INTO empty_values VALUES (NULL), (NULL)")
        all_null = self.connection.execute(
            "SELECT COUNT(*), COUNT(a), SUM(a), MIN(a), MAX(a), AVG(a) FROM empty_values"
        ).fetchone()
        self.assertEqual(all_null[:2], (2, 0))
        self.assertEqual(all_null[2:], (None, None, None, None))
        self.assert_childless_tqex()

    def test_pushed_numeric_filter_executes_in_resident_aten_batch(self):
        self.connection.execute("CREATE TABLE filtered_values(a INTEGER)")
        self.connection.execute("INSERT INTO filtered_values VALUES (1), (2), (3), (NULL)")

        self.assertEqual(
            self.connection.execute(
                "SELECT SUM(a), COUNT(*), AVG(a) FROM filtered_values WHERE a >= 2"
            ).fetchone(),
            (5, 2, 2.5),
        )
        self.assert_childless_tqex()

    def test_prepared_native_aggregate_plan_is_reused(self):
        self.connection.execute("CREATE TABLE prepared_values(a INTEGER)")
        self.connection.execute("INSERT INTO prepared_values VALUES (1), (2), (3)")
        self.connection.execute(
            "PREPARE native_aggregate AS SELECT SUM(a), COUNT(*), AVG(a) FROM prepared_values"
        )

        self.assertEqual(self.connection.execute("EXECUTE native_aggregate").fetchone(), (6, 3, 2.0))
        self.assertEqual(self.connection.execute("EXECUTE native_aggregate").fetchone(), (6, 3, 2.0))
        status = self.status()
        self.assertEqual(status["native_query_plans"], 1)
        self.assertEqual(status["native_query_executions"], 2)
        self.assertEqual(status["native_physical_children"], 0)

    def test_date_and_timestamp_min_max_preserve_logical_types(self):
        self.connection.execute("CREATE TABLE temporal_values(d DATE, ts TIMESTAMP)")
        self.connection.execute(
            "INSERT INTO temporal_values VALUES "
            "(DATE '2024-02-03', TIMESTAMP '2024-02-03 04:05:06'), "
            "(NULL, NULL), "
            "(DATE '2021-01-02', TIMESTAMP '2025-06-07 08:09:10')"
        )

        result = self.connection.execute(
            "SELECT MIN(d), MAX(d), MIN(ts), MAX(ts) FROM temporal_values"
        ).fetchone()

        self.assertEqual(
            result,
            (
                date(2021, 1, 2),
                date(2024, 2, 3),
                datetime(2024, 2, 3, 4, 5, 6),
                datetime(2025, 6, 7, 8, 9, 10),
            ),
        )
        self.assert_childless_tqex()

    def test_required_hybrid_reports_backend_unavailable_before_execution(self):
        missing_library = Path(tempfile.gettempdir()) / "tqex-missing-aggregate-backend.so"
        with patch.dict(
            os.environ,
            {
                "TQEX_LIBTORCH_LIBRARY": str(missing_library),
            },
            clear=False,
        ):
            connection = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "8"})
            try:
                extension = str(EXTENSION_PATH).replace("'", "''")
                connection.execute(f"LOAD '{extension}'")
                connection.execute("CREATE TABLE unavailable_values(a INTEGER)")
                connection.execute("INSERT INTO unavailable_values VALUES (1), (2)")
                connection.execute("SET tqex_execution_mode='tqex-hybrid'")
                connection.execute("SET tqex_device='cpu'")
                connection.execute("SET tqex_required=true")
                with self.assertRaisesRegex(Exception, "BACKEND_UNAVAILABLE"):
                    connection.execute("SELECT SUM(a) FROM unavailable_values").fetchone()
                row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
                status = dict(zip([item[0] for item in connection.description], row))
                self.assertEqual(status["support_code"], "BACKEND_UNAVAILABLE")
                self.assertEqual(status["native_query_executions"], 0)
            finally:
                connection.close()

    def test_auto_device_selects_an_available_hybrid_backend(self):
        connection = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "8"})
        try:
            extension = str(EXTENSION_PATH).replace("'", "''")
            connection.execute(f"LOAD '{extension}'")
            self.assertEqual(
                connection.execute("SELECT current_setting('tqex_device')").fetchone()[0],
                "auto",
            )
            connection.execute("CREATE TABLE auto_device_values(a INTEGER)")
            connection.execute("INSERT INTO auto_device_values VALUES (2), (3)")
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_required=true")
            self.assertEqual(
                connection.execute("SELECT SUM(a), AVG(a) FROM auto_device_values").fetchone(),
                (5, 2.5),
            )
        finally:
            connection.close()

    def test_bigint_sum_preserves_duckdb_hugeint_beyond_int64(self):
        self.connection.execute("CREATE TABLE wide_sum_values(a BIGINT)")
        self.connection.execute(
            "INSERT INTO wide_sum_values VALUES (9223372036854775807), (1)"
        )

        result = self.connection.execute("SELECT SUM(a) FROM wide_sum_values").fetchone()[0]

        self.assertEqual(result, 2**63)
        self.assert_childless_tqex()

    def test_numeric_projection_executes_in_resident_aten_batch(self):
        self.connection.execute("CREATE TABLE projected_values(a INTEGER)")
        self.connection.execute("INSERT INTO projected_values VALUES (1), (2), (NULL)")

        self.assertEqual(
            self.connection.execute("SELECT AVG(a + 1) FROM projected_values").fetchone(),
            (2.5,),
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT MIN(a + 1), MAX(a * 2) FROM projected_values"
            ).fetchone(),
            (2, 4),
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT SUM(CAST(a AS DOUBLE) + 1.5) FROM projected_values"
            ).fetchone(),
            (6.0,),
        )
        self.assert_childless_tqex()

    def test_fused_and_unfused_where_select_paths_match(self):
        self.connection.execute("CREATE TABLE fused_values(a INTEGER, b INTEGER)")
        self.connection.execute(
            "INSERT INTO fused_values VALUES "
            "(1, 10), (2, NULL), (3, 30), (4, 40), (NULL, 50)"
        )
        query = "SELECT SUM(a * 2 + 1) FROM fused_values WHERE a >= 2"
        expected = (21,)
        for policy in ("off", "auto", "required"):
            with self.subTest(policy=policy):
                self.connection.execute(f"SET tqex_expression_fusion='{policy}'")
                self.assertEqual(self.connection.execute(query).fetchone(), expected)
                self.assert_childless_tqex()
                status = self.status()
                self.assertEqual(status["expression_fusion_policy"], policy)
                self.assertEqual(
                    status["expression_fusion_selected"], policy != "off"
                )

        self.connection.execute("SET tqex_expression_fusion='auto'")
        self.assertEqual(
            self.connection.execute(
                "SELECT SUM(CAST(a AS DOUBLE) + 1.5) "
                "FROM fused_values WHERE a >= 2"
            ).fetchone(),
            (13.5,),
        )
        self.assertFalse(self.status()["expression_fusion_selected"])

    def test_integer_count_distinct_executes_in_resident_aten_batch(self):
        self.connection.execute("CREATE TABLE distinct_values(a BIGINT)")
        self.connection.execute(
            "INSERT INTO distinct_values VALUES (1), (1), (2), (NULL), (3), (3)"
        )

        self.assertEqual(
            self.connection.execute("SELECT COUNT(DISTINCT a) FROM distinct_values").fetchone(),
            (3,),
        )
        self.assert_childless_tqex()

    def test_string_count_distinct_executes_in_resident_aten_batch(self):
        self.connection.execute("CREATE TABLE distinct_strings(value VARCHAR)")
        self.connection.execute(
            "INSERT INTO distinct_strings VALUES "
            "('alpha'), ('alpha'), ('beta'), (NULL), ('你好'), ('你好'), ('')"
        )

        self.assertEqual(
            self.connection.execute(
                "SELECT COUNT(DISTINCT value) FROM distinct_strings"
            ).fetchone(),
            (4,),
        )
        self.assert_childless_tqex()

    def test_clickbench_q6_required_cache_cold_build_then_warm_hit(self):
        if not CLICKBENCH_1M_PATH.is_file():
            self.skipTest("ClickBench 1M database has not been prepared")
        device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
        target = duckdb.connect(
            str(CLICKBENCH_1M_PATH),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        extension = str(EXTENSION_PATH).replace("'", "''")
        target.execute(f"LOAD '{extension}'")
        try:
            target.execute("SET tqex_execution_mode='duckdb'")
            target.execute("SET tqex_required=false")
            expected = target.execute(sqls[5]).fetchall()
            target.execute("SET tqex_execution_mode='tqex-hybrid'")
            target.execute(f"SET tqex_device='{device}'")
            target.execute("SET tqex_required=true")
            target.execute("SET tqex_string_dictionary_cache='required'")
            target.execute("PREPARE cached_q6 AS " + sqls[5])

            cold = target.execute("EXECUTE cached_q6").fetchall()
            cold_row = target.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            cold_status = dict(
                zip([item[0] for item in target.description], cold_row)
            )
            warm = target.execute("EXECUTE cached_q6").fetchall()
            warm_row = target.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            warm_status = dict(
                zip([item[0] for item in target.description], warm_row)
            )
            target.execute("DEALLOCATE cached_q6")
            replanned = target.execute(sqls[5]).fetchall()
            replanned_row = target.execute(
                "SELECT * FROM tqex_hook_status()"
            ).fetchone()
            replanned_status = dict(
                zip([item[0] for item in target.description], replanned_row)
            )

            self.assertEqual(cold, expected)
            self.assertEqual(warm, expected)
            self.assertEqual(replanned, expected)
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
            self.assertEqual(warm_status["cpu_fallback_executions"], 0)
            self.assertEqual(warm_status["native_scan_time_ns"], 0)
            self.assertEqual(warm_status["native_append_time_ns"], 0)
            self.assertTrue(replanned_status["lex_dictionary_cache_hit"])
            self.assertEqual(replanned_status["lex_dictionary_cache_reason"], "HIT")
            self.assertEqual(replanned_status["native_scan_time_ns"], 0)
            self.assertEqual(replanned_status["native_append_time_ns"], 0)
            self.assertEqual(replanned_status["native_physical_children"], 0)
            self.assertEqual(replanned_status["cpu_fallback_executions"], 0)
        finally:
            target.close()

    def test_ungrouped_string_distinct_dictionary_lowering_is_shape_driven(self):
        source = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "native_plan.cpp"
        ).read_text(encoding="utf-8")
        lowering = source.split("LowerUngroupedAggregateScan", 1)[1].split(
            "NativePlanCandidate Lower", 1
        )[0]
        self.assertEqual(
            lowering.count("(void)AddPrimaryScanVarcharDictionaryRequest("), 1
        )
        self.assertEqual(
            lowering.count(
                "AddPrimaryScanVarcharDictionaryRequestsForStringFilters("
            ),
            1,
        )
        self.assertIn("spec.string_distinct", lowering)
        self.assertIn("spec.backend_spec.input_index", lowering)
        self.assertIn("NativeScanColumnCount(get)", lowering)
        self.assertIn("LogicalTypeId::VARCHAR", lowering)
        for forbidden in ('"Q6"', '"hits"', '"SearchPhrase"'):
            self.assertNotIn(forbidden, lowering)

    def test_dictionary_raw_omission_is_consumer_driven(self):
        header = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "include"
            / "tqex"
            / "native_plan.hpp"
        ).read_text(encoding="utf-8")
        source = (
            PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
        ).read_text(encoding="utf-8")
        execution = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")

        self.assertIn("bool requires_raw_varchar", header)
        self.assertIn("ConfigureVarcharDictionaryRawRequirements", source)
        requirements = source.split(
            "bool GroupedKeyRequiresRawVarchar", 1
        )[1].split("bool TryMapLinearAggregateScalarType", 1)[0]
        for structural_consumer in (
            "string_filters",
            "string_transforms",
            "string_case",
            "ordered_output_sources",
            "grouped_output_sources",
            "grouped_order_sources",
            "string_min",
        ):
            self.assertIn(structural_consumer, requirements)
        for forbidden in ('"Q6"', '"Q26"', '"Q34"', '"Q35"', '"hits"'):
            self.assertNotIn(forbidden, requirements)
        self.assertIn("CanOmitVarcharRaw", execution)
        self.assertIn("string_slot < 0", execution)

    def test_string_predicate_lut_integration_is_shape_driven(self):
        header = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "include"
            / "tqex"
            / "native_aggregate_backend.hpp"
        ).read_text(encoding="utf-8")
        lowering = (
            PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"
        ).read_text(encoding="utf-8")
        backend = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "native_aggregate_backend.cpp"
        ).read_text(encoding="utf-8")
        execution = (
            PROJECT_ROOT
            / "duckdb_extension"
            / "src"
            / "tqex"
            / "physical_tqex_execution.cpp"
        ).read_text(encoding="utf-8")

        self.assertIn("StringEvaluateDictionaryBatchFunction", header)
        self.assertIn("ApplyStringFilterWithDictionary", header)
        self.assertIn(
            '"tqex_string_state_evaluate_dictionary_batch"', backend
        )
        self.assertIn("StringFilterSupportsDictionaryLut", lowering)
        self.assertIn(
            "AddPrimaryScanVarcharDictionaryRequestsForStringFilters", lowering
        )
        self.assertIn("WarmVarcharDictionaryRequest", execution)
        self.assertIn("ApplyStringFilterWithDictionary", execution)

        support_helper = lowering.split(
            "bool StringFilterSupportsDictionaryLut", 1
        )[1].split("bool VarcharSourceRequiresRawBytes", 1)[0]
        for supported_shape in (
            "TQEX_STRING_PREDICATE_EQ",
            "TQEX_STRING_PREDICATE_NE",
            "TQEX_STRING_LIKE_EXACT",
            "TQEX_STRING_LIKE_PREFIX",
            "TQEX_STRING_LIKE_SUFFIX",
            "TQEX_STRING_LIKE_CONTAINS",
            "TQEX_STRING_LIKE_ORDERED_SEGMENTS",
        ):
            self.assertIn(supported_shape, support_helper)
        for forbidden in ('"Q11"', '"Q21"', '"hits"', '"URL"'):
            self.assertNotIn(forbidden, support_helper)

    def test_required_cache_warm_string_predicates_use_code_only_lut_cpu(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "predicate_lut.duckdb"
            setup = duckdb.connect(str(database_path), config={"threads": 1})
            try:
                setup.execute("CREATE TABLE predicate_values(s VARCHAR)")
                setup.executemany(
                    "INSERT INTO predicate_values VALUES (?)",
                    [("alpha",), ("alphabet",), ("beta",),
                     ("omega-alpha",), (None,), ("",)],
                )
            finally:
                setup.close()

            self.connection.close()
            extension = str(EXTENSION_PATH).replace("'", "''")
            self.connection = duckdb.connect(
                str(database_path),
                read_only=True,
                config={
                    "allow_unsigned_extensions": "true",
                    "threads": "4",
                    "memory_limit": "1GB",
                    "temp_directory": str(Path(temporary_directory) / "tmp"),
                },
            )
            self.connection.execute(f"LOAD '{extension}'")
            self.connection.execute("SET tqex_device='cpu'")
            self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            self.connection.execute("SET tqex_required=true")
            self.connection.execute(
                "SET tqex_string_dictionary_cache='required'"
            )
            statements = {
                "exact": ("s <> 'alpha'", 4),
                "contains": ("s LIKE '%alpha%'", 3),
            }
            for name, (predicate, expected) in statements.items():
                self.connection.execute(
                    f"PREPARE predicate_lut_{name} AS "
                    f"SELECT COUNT(*) FROM predicate_values WHERE {predicate}"
                )
                self.assertEqual(
                    self.connection.execute(
                        f"EXECUTE predicate_lut_{name}"
                    ).fetchone(),
                    (expected,),
                )
                self.assertEqual(
                    self.connection.execute(
                        f"EXECUTE predicate_lut_{name}"
                    ).fetchone(),
                    (expected,),
                )
                status = self.status()
                self.assertTrue(status["lex_dictionary_cache_hit"])
                self.assertEqual(status["lex_dictionary_cache_reason"], "HIT")
                self.assertEqual(status["native_physical_children"], 0)
                self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_sum_rewriter_affine_outputs_execute_in_one_resident_pass(self):
        self.connection.execute("CREATE TABLE linear_values(value INTEGER)")
        self.connection.execute("INSERT INTO linear_values VALUES (1), (2), (NULL)")
        expressions = ", ".join(
            "SUM(value)" if offset == 0 else f"SUM(value + {offset})"
            for offset in range(90)
        )

        result = self.connection.execute(f"SELECT {expressions} FROM linear_values").fetchone()

        self.assertEqual(result, tuple(3 + 2 * offset for offset in range(90)))
        self.assert_childless_tqex()

    def _prepare_q6_table(self, rows):
        self.connection.execute(
            "CREATE TABLE q6_lineitem("
            "extendedprice DECIMAL(15,2), discount DECIMAL(15,2), "
            "quantity DECIMAL(15,2), shipdate DATE)"
        )
        values_sql = ", ".join(
            f"({extendedprice}, {discount}, {quantity}, DATE '{shipdate}')"
            for extendedprice, discount, quantity, shipdate in rows
        )
        self.connection.execute(f"INSERT INTO q6_lineitem VALUES {values_sql}")

    def _run_q6_query(self):
        return self.connection.execute(
            "SELECT SUM(extendedprice * discount) FROM q6_lineitem "
            "WHERE shipdate >= DATE '1994-01-01' "
            "AND shipdate < DATE '1995-01-01' "
            "AND discount BETWEEN 0.05 AND 0.07 "
            "AND quantity < 24"
        ).fetchone()[0]

    def _q6_query(self, *, quantity_limit: int, lhs: str = "extendedprice", rhs: str = "discount") -> str:
        return (
            f"SELECT SUM({lhs} * {rhs}) FROM q6_lineitem "
            "WHERE shipdate >= DATE '1994-01-01' "
            "AND shipdate < DATE '1995-01-01' "
            "AND discount BETWEEN 0.05 AND 0.07 "
            f"AND quantity < {quantity_limit}"
        )

    def _write_q6_cache_database(self, database_path: Path) -> None:
        setup = duckdb.connect(str(database_path), config={"threads": "8"})
        try:
            setup.execute(
                "CREATE TABLE q6_lineitem("
                "extendedprice DECIMAL(15,2), discount DECIMAL(15,2), "
                "quantity DECIMAL(15,2), shipdate DATE)"
            )
            setup.execute(
                "INSERT INTO q6_lineitem VALUES "
                "(100.00, 0.05, 23.00, DATE '1994-01-01'), "
                "(250.50, 0.07, 1.00, DATE '1994-12-31'), "
                "(50.00, 0.05, 5.00, DATE '1994-06-01'), "
                "(80.00, 0.06, 2.00, DATE '1994-04-01'), "
                "(100.00, 0.08, 1.00, DATE '1994-06-01'), "
                "(100.00, 0.05, 1.00, DATE '1995-01-01')"
            )
        finally:
            setup.close()

    def _open_q6_connection(self, database_path: Path, *, read_only: bool):
        return tqex.connect(
            database_path,
            mode="tqex-hybrid",
            device="cpu",
            require_native=True,
            cpu_threads=8,
            read_only=read_only,
            extension_path=EXTENSION_PATH,
        )

    def _assert_q6_profile(self, status):
        self.assertGreater(status["native_scan_time_ns"], 0)
        self.assertGreater(status["native_append_time_ns"], 0)
        self.assertGreater(status["native_compute_time_ns"], 0)
        self.assertEqual(status["native_physical_children"], 0)

    def test_tpch_q6_decimal_pipeline_is_exact_and_childless(self):
        self._prepare_q6_table(
            [
                ("100.00", "0.05", "23.00", "1994-01-01"),
                ("250.50", "0.07", "1.00", "1994-12-31"),
                ("100.00", "0.05", "24.00", "1994-06-01"),
                ("100.00", "0.08", "1.00", "1994-06-01"),
                ("100.00", "0.05", "1.00", "1995-01-01"),
                ("NULL", "0.05", "1.00", "1994-06-01"),
            ]
        )
        result = self._run_q6_query()

        self.assertEqual(result, Decimal("22.5350"))
        self.assert_childless_tqex()
        self._assert_q6_profile(self.status())

    def test_tpch_q6_decimal_pipeline_handles_empty_selectivity(self):
        self._prepare_q6_table(
            [
                ("100.00", "0.08", "23.00", "1994-01-01"),
                ("250.50", "0.07", "24.00", "1994-12-31"),
                ("100.00", "0.05", "24.00", "1995-01-01"),
            ]
        )
        result = self._run_q6_query()

        self.assertIsNone(result)
        self.assert_childless_tqex()
        self._assert_q6_profile(self.status())

    def test_tpch_q6_decimal_pipeline_handles_high_selectivity(self):
        self._prepare_q6_table(
            [
                ("100.00", "0.05", "23.00", "1994-01-01"),
                ("250.50", "0.07", "1.00", "1994-12-31"),
                ("50.00", "0.05", "10.00", "1994-06-01"),
                ("75.00", "0.06", "2.00", "1994-06-01"),
                ("100.00", "0.08", "1.00", "1994-06-01"),
            ]
        )
        result = self._run_q6_query()

        self.assertEqual(result, Decimal("29.5350"))
        self.assert_childless_tqex()
        self._assert_q6_profile(self.status())

    def test_read_only_q6_reuses_resident_batches_for_repeated_exact_query(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "q6-cache.duckdb"
            self._write_q6_cache_database(database_path)

            connection = self._open_q6_connection(database_path, read_only=True)
            try:
                query = self._q6_query(quantity_limit=10)

                self.assertEqual(connection.execute(query).fetchone()[0], Decimal("24.8350"))
                cold = connection.status()
                self.assertGreater(cold["native_scan_time_ns"], 0)
                self.assertGreater(cold["native_append_time_ns"], 0)

                self.assertEqual(connection.execute(query).fetchone()[0], Decimal("24.8350"))
                hit = connection.status()
                self.assertEqual(hit["native_scan_time_ns"], 0)
                self.assertEqual(hit["native_append_time_ns"], 0)
                self.assertGreater(hit["native_compute_time_ns"], 0)
            finally:
                connection.close()

    def test_read_write_q6_repeated_exact_query_never_reports_cache_hit_timings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "q6-read-write.duckdb"
            self._write_q6_cache_database(database_path)

            connection = self._open_q6_connection(database_path, read_only=False)
            try:
                query = self._q6_query(quantity_limit=10)

                self.assertEqual(connection.execute(query).fetchone()[0], Decimal("24.8350"))
                cold = connection.status()
                self.assertGreater(cold["native_scan_time_ns"], 0)
                self.assertGreater(cold["native_append_time_ns"], 0)

                self.assertEqual(connection.execute(query).fetchone()[0], Decimal("24.8350"))
                repeated = connection.status()
                self.assertGreater(repeated["native_scan_time_ns"], 0)
                self.assertGreater(repeated["native_append_time_ns"], 0)
            finally:
                connection.close()

    def test_read_only_q6_changes_active_column_layout_and_misses_cache(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "q6-layout.duckdb"
            self._write_q6_cache_database(database_path)

            connection = self._open_q6_connection(database_path, read_only=True)
            try:
                baseline = self._q6_query(quantity_limit=10)
                different_layout = self._q6_query(quantity_limit=10, lhs="discount", rhs="quantity")

                self.assertEqual(connection.execute(baseline).fetchone()[0], Decimal("24.8350"))
                cold = connection.status()
                self.assertGreater(cold["native_scan_time_ns"], 0)
                self.assertGreater(cold["native_append_time_ns"], 0)

                self.assertEqual(connection.execute(different_layout).fetchone()[0], Decimal("0.4400"))
                missed = connection.status()
                self.assertGreater(missed["native_scan_time_ns"], 0)
                self.assertGreater(missed["native_append_time_ns"], 0)
            finally:
                connection.close()

    def test_read_only_q6_resets_selection_for_different_filter_constants(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "q6-selection.duckdb"
            self._write_q6_cache_database(database_path)

            connection = self._open_q6_connection(database_path, read_only=True)
            try:
                wider = self._q6_query(quantity_limit=10)
                narrower = self._q6_query(quantity_limit=2)

                self.assertEqual(connection.execute(wider).fetchone()[0], Decimal("24.8350"))
                self.assertGreater(connection.status()["native_scan_time_ns"], 0)

                self.assertEqual(connection.execute(narrower).fetchone()[0], Decimal("17.5350"))
                narrow_hit = connection.status()
                self.assertEqual(narrow_hit["native_scan_time_ns"], 0)
                self.assertEqual(narrow_hit["native_append_time_ns"], 0)

                self.assertEqual(connection.execute(wider).fetchone()[0], Decimal("24.8350"))
                wider_hit = connection.status()
                self.assertEqual(wider_hit["native_scan_time_ns"], 0)
                self.assertEqual(wider_hit["native_append_time_ns"], 0)
            finally:
                connection.close()

    @unittest.skipUnless(
        os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").startswith("cuda:"),
        "set TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:N for CUDA teardown coverage",
    )
    def test_cuda_resident_cache_is_released_before_process_teardown(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "q6-cuda-teardown.duckdb"
            self._write_q6_cache_database(database_path)
            spill_path = Path(temporary_directory) / "spill"
            program = r"""
import os
import sys
import tqex

connection = tqex.connect(
    sys.argv[1],
    mode="tqex-gpu",
    device=os.environ["TQEX_TEST_DUCKDB_NATIVE_DEVICE"],
    require_native=True,
    cpu_threads=8,
    read_only=True,
    memory_limit="6GB",
    temp_directory=sys.argv[2],
    extension_path=sys.argv[3],
)
query = (
    "SELECT SUM(extendedprice * discount) FROM q6_lineitem "
    "WHERE shipdate >= DATE '1994-01-01' "
    "AND shipdate < DATE '1995-01-01' "
    "AND discount BETWEEN 0.05 AND 0.07 "
    "AND quantity < 10"
)
assert connection.execute(query).fetchone()[0] is not None
assert connection.execute(query).fetchone()[0] is not None
connection.close()
"""
            environment = os.environ.copy()
            environment["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    program,
                    str(database_path),
                    str(spill_path),
                    str(EXTENSION_PATH),
                ],
                cwd=PROJECT_ROOT,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
