"""SQL contracts for immutable dictionary Top-N input replay."""

import os
import tempfile
import unittest
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[2]
EXTENSION = ROOT / "duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension"
LIBRARY = ROOT / "native/build/libtqex_libtorch.so"


class OrderedDictionaryResidentReplayTests(unittest.TestCase):
    def setUp(self):
        self.device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
        if not EXTENSION.is_file() or not LIBRARY.is_file():
            self.skipTest("native backend and DuckDB extension must be built")
        self.directory = tempfile.TemporaryDirectory(prefix="tqex-ordered-replay-")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "ordered.duckdb"
        connection = duckdb.connect(str(self.path), config={"threads": "4"})
        try:
            connection.execute("CREATE TABLE catalog_items(tick BIGINT, label VARCHAR)")
            connection.executemany(
                "INSERT INTO catalog_items VALUES (?, ?)",
                [(0, "zeta"), (1, "alpha"), (1, "alpha"), (1, None),
                 (2, "beta"), (2, ""), (3, "中文"), (3, "a\x00b"),
                 (4, None), (4, "delta"), (5, "omega"), (None, "epsilon")],
            )
        finally:
            connection.close()
        previous = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBRARY)

        def restore_library():
            if previous is None:
                os.environ.pop("TQEX_LIBTORCH_LIBRARY", None)
            else:
                os.environ["TQEX_LIBTORCH_LIBRARY"] = previous

        self.addCleanup(restore_library)

    def connect(self, read_only=True):
        connection = duckdb.connect(
            str(self.path), read_only=read_only,
            config={"threads": "4", "memory_limit": "6GB",
                    "allow_unsigned_extensions": "true"},
        )
        connection.execute("LOAD '" + str(EXTENSION).replace("'", "''") + "'")
        return connection

    @staticmethod
    def status(connection):
        row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
        return dict(zip([column[0] for column in connection.description], row))

    def configure(self, connection, mode):
        connection.execute(f"SET tqex_device='{self.device}'")
        connection.execute(f"SET tqex_execution_mode='{mode}'")
        connection.execute("SET tqex_required=true")
        connection.execute("SET tqex_string_dictionary_cache='auto'")

    def assert_native(self, status):
        self.assertEqual(status["selected_engine"], "tqex")
        self.assertEqual(status["native_physical_children"], 0)
        self.assertEqual(status["cpu_fallback_executions"], 0)

    def test_replays_single_and_two_key_inputs_with_changed_filters_and_windows(self):
        if not self.device.startswith("cuda:"):
            self.skipTest("ordered input residency requires an explicit CUDA test device")
        queries = [
            "SELECT label FROM catalog_items WHERE label <> '' "
            "ORDER BY label LIMIT 4 OFFSET 1",
            "SELECT label FROM catalog_items WHERE label <> 'beta' "
            "ORDER BY label DESC LIMIT 3 OFFSET 2",
            "SELECT label FROM catalog_items WHERE tick >= 0 "
            "ORDER BY tick ASC NULLS LAST, label DESC NULLS FIRST LIMIT 6 OFFSET 1",
            "SELECT label FROM catalog_items WHERE tick >= 2 "
            "ORDER BY tick DESC NULLS FIRST, label ASC NULLS LAST LIMIT 4 OFFSET 1",
        ]
        oracle = self.connect()
        try:
            expected = [oracle.execute(query).fetchall() for query in queries]
        finally:
            oracle.close()
        for mode in ("tqex-gpu", "tqex-hybrid"):
            with self.subTest(mode=mode):
                connection = self.connect()
                try:
                    self.configure(connection, mode)
                    for index, query in enumerate(queries):
                        with self.subTest(query=index):
                            for _ in range(3):
                                self.assertEqual(connection.execute(query).fetchall(), expected[index])
                                status = self.status(connection)
                                self.assert_native(status)
                            self.assertTrue(status["aggregate_batch_cache_hit"])
                            self.assertTrue(status["lex_dictionary_cache_hit"])
                    # Revisit the original predicate after changing the window
                    # and selection, so stale result caching cannot pass.
                    self.assertEqual(connection.execute(queries[0]).fetchall(), expected[0])
                    self.assert_native(self.status(connection))
                finally:
                    connection.close()

    def test_writable_database_and_explicit_transaction_do_not_replay(self):
        if not self.device.startswith("cuda:"):
            self.skipTest("ordered input residency requires an explicit CUDA test device")
        query = (
            "SELECT label FROM catalog_items WHERE label <> '' "
            "ORDER BY tick, label LIMIT 4 OFFSET 1"
        )
        for read_only, transaction in ((False, False), (True, True)):
            with self.subTest(read_only=read_only, transaction=transaction):
                connection = self.connect(read_only)
                try:
                    expected = connection.execute(query).fetchall()
                    self.configure(connection, "tqex-hybrid")
                    if transaction:
                        connection.execute("BEGIN TRANSACTION")
                    for _ in range(3):
                        self.assertEqual(connection.execute(query).fetchall(), expected)
                        status = self.status(connection)
                        self.assert_native(status)
                        self.assertFalse(status["aggregate_batch_cache_hit"])
                    if transaction:
                        connection.execute("ROLLBACK")
                finally:
                    connection.close()

    def test_cpu_ordered_scan_accepts_directions_null_policies_and_numeric_filters(self):
        self.device = "cpu"
        connection = self.connect()
        try:
            orders = [
                f"label {direction} NULLS {nulls}"
                for direction in ("ASC", "DESC")
                for nulls in ("FIRST", "LAST")
            ] + [
                f"tick {first} NULLS {nulls}, label {second} NULLS {other_nulls}"
                for first in ("ASC", "DESC")
                for second in ("ASC", "DESC")
                for nulls, other_nulls in (("FIRST", "LAST"), ("LAST", "FIRST"))
            ]
            for order in orders:
                with self.subTest(order=order):
                    query = (
                        "SELECT label FROM catalog_items WHERE tick >= 1 "
                        f"ORDER BY {order} LIMIT 6 OFFSET 1"
                    )
                    connection.execute("SET tqex_execution_mode='duckdb'")
                    connection.execute("SET tqex_required=false")
                    expected = connection.execute(query).fetchall()
                    self.configure(connection, "tqex-hybrid")
                    # Exercise raw input independently of GPU dictionary
                    # residency, keeping lowering coverage available on CPU.
                    connection.execute("SET tqex_string_dictionary_cache='off'")
                    self.assertEqual(connection.execute(query).fetchall(), expected)
                    status = self.status(connection)
                    self.assert_native(status)
                    self.assertFalse(status["aggregate_batch_cache_hit"])
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
