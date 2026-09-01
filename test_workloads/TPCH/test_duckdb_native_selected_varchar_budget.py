import os
import sys
import unittest
from collections import Counter
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_HEADER = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "include"
    / "tqex"
    / "native_aggregate_backend.hpp"
)
BACKEND_SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "native_aggregate_backend.cpp"
)
PHYSICAL_SOURCE = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "src"
    / "tqex"
    / "physical_tqex_execution.cpp"
)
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


class DuckdbNativeSelectedVarcharBudgetTests(unittest.TestCase):
    def test_one_checked_budget_is_threaded_through_every_selected_varchar(self):
        header = BACKEND_HEADER.read_text(encoding="utf-8")
        backend = BACKEND_SOURCE.read_text(encoding="utf-8")
        physical = PHYSICAL_SOURCE.read_text(encoding="utf-8")

        self.assertIn("class NativeSelectedVarcharByteBudget", header)
        self.assertIn("MAX_BYTES = 64LL * 1024LL * 1024LL", header)
        self.assertIn("byte_count > remaining_bytes", backend)
        self.assertNotIn("byte_count >= remaining_bytes", backend)
        self.assertLess(
            backend.index("byte_count > remaining_bytes"),
            backend.index("remaining_bytes -= byte_count"),
        )

        # The same per-window instance is passed to every string MIN, every
        # composite component (up to the admitted eight), and the single-key
        # path. No call gets a fresh 64 MiB allowance.
        self.assertEqual(
            physical.count("NativeSelectedVarcharByteBudget selected_varchar_budget;"),
            1,
        )
        self.assertIn(
            "state.grouped_sort_indices,\n                                    selected_varchar_budget",
            physical,
        )
        self.assertIn(
            "selected_dense_ids,\n            varchar_budget",
            physical,
        )
        self.assertIn(
            "state.grouped_null_group_id,\n                            selected_varchar_budget",
            physical,
        )

    def test_budget_preflight_precedes_payload_retention_and_state_publication(self):
        backend = BACKEND_SOURCE.read_text(encoding="utf-8")
        physical = PHYSICAL_SOURCE.read_text(encoding="utf-8")

        composite_preflight = backend.index(
            "varchar_budget.PreflightAndReserve(\n                range_bytes"
        )
        composite_copy = backend.index(
            "selected_bytes[output_index].assign", composite_preflight
        )
        self.assertLess(composite_preflight, composite_copy)

        min_sizing = backend.index("required_bytes = -1")
        min_preflight = backend.index(
            "varchar_budget.PreflightAndReserve(required_bytes", min_sizing
        )
        min_allocation = backend.index("result.offsets.resize", min_preflight)
        self.assertLess(min_sizing, min_preflight)
        self.assertLess(min_preflight, min_allocation)

        staged_write = physical.index(
            "staged_selected_string_min_results[aggregate_index] ="
        )
        published_write = physical.index(
            "state.grouped_string_min_results =\n                        std::move",
            staged_write,
        )
        key_export = max(
            physical.index("ExportSelectedDenseCompositeKeys(", staged_write),
            physical.index("ExportSelectedDenseStringKeys(", staged_write),
        )
        self.assertLess(staged_write, key_export)
        self.assertLess(key_export, published_write)
        self.assertIn("passed one cumulative byte preflight", physical)

    def setUp(self):
        if not EXTENSION_PATH.is_file() or not LIBTORCH_PATH.is_file():
            self.skipTest("DuckDB extension and LibTorch backend must be built")
        self.previous_library = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_PATH)

    def tearDown(self):
        if not hasattr(self, "previous_library"):
            return
        if self.previous_library is None:
            os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
        else:
            os.environ["TQEX_LIBTORCH_LIBRARY"] = self.previous_library

    def test_mixed_varchar_components_and_string_aggregates_preserve_raw_bytes(self):
        connection = duckdb.connect(
            ":memory:",
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        try:
            extension = str(EXTENSION_PATH).replace("'", "''")
            connection.execute(f"LOAD '{extension}'")
            connection.execute(
                "CREATE TABLE selected_varchar_budget("
                "k1 VARCHAR, k2 VARCHAR, v1 VARCHAR, v2 VARCHAR)"
            )
            rows = [
                (None, "", "z", "雪"),
                (None, "", "a\x00z", "é"),
                ("", "a\x00b", None, ""),
                ("", "a\x00b", "", "a\x00a"),
                ("雪", "é", "中", None),
                ("雪", "é", "文", "left\x00right"),
            ]
            connection.executemany(
                "INSERT INTO selected_varchar_budget VALUES (?, ?, ?, ?)", rows
            )
            query = (
                "SELECT k1, k2, MIN(v1), MIN(v2), COUNT(*) AS n "
                "FROM selected_varchar_budget GROUP BY k1, k2 "
                "ORDER BY n DESC LIMIT 16"
            )
            connection.execute("SET tqex_execution_mode='duckdb'")
            expected = connection.execute(query).fetchall()
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            actual = connection.execute(query).fetchall()
            self.assertEqual(Counter(actual), Counter(expected))
            self.assertEqual({row[0] for row in actual}, {None, "", "雪"})
            self.assertIn("a\x00b", {row[1] for row in actual})
            self.assertIn("a\x00z", {row[2] for row in actual})
            self.assertIn("left\x00right", {row[3] for row in actual})
        finally:
            connection.close()

    def test_exact_64_mib_boundary_passes_and_cumulative_payload_fails(self):
        connection = duckdb.connect(
            ":memory:",
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(PROJECT_ROOT / ".duckdb-tmp"),
            },
        )
        try:
            extension = str(EXTENSION_PATH).replace("'", "''")
            connection.execute(f"LOAD '{extension}'")
            # 4,096 rows * 8,192 bytes * two VARCHAR key components is
            # exactly 64 MiB. Fixed-width suffixes keep every tuple unique.
            connection.execute(
                "CREATE TABLE selected_varchar_boundary AS SELECT "
                "repeat('a', 8176) || lpad(CAST(i AS VARCHAR), 16, '0') AS k1, "
                "repeat('b', 8176) || lpad(CAST(i AS VARCHAR), 16, '0') AS k2, "
                "'x' AS v1, '雪' AS v2 FROM range(4096) source(i)"
            )
            connection.execute("SET tqex_execution_mode='tqex-hybrid'")
            connection.execute("SET tqex_device='cpu'")
            connection.execute("SET tqex_required=true")
            boundary = connection.execute(
                "SELECT k1, k2, COUNT(*) AS n FROM selected_varchar_boundary "
                "GROUP BY k1, k2 ORDER BY n DESC LIMIT 4096"
            ).fetchall()
            self.assertEqual(len(boundary), 4096)
            self.assertTrue(all(len(row[0].encode()) == 8192 for row in boundary))
            self.assertTrue(all(len(row[1].encode()) == 8192 for row in boundary))

            # Each key component is independently below 64 MiB. The two
            # string MIN columns add another 16 KiB, so only a cumulative
            # budget catches this multi-component/multi-aggregate window.
            with self.assertRaisesRegex(duckdb.Error, "shared 64 MiB byte budget"):
                connection.execute(
                    "SELECT k1, k2, MIN(v1), MIN(v2), COUNT(*) AS n "
                    "FROM selected_varchar_boundary GROUP BY k1, k2 "
                    "ORDER BY n DESC LIMIT 4096"
                ).fetchall()
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
