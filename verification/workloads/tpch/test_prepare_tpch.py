import os
import tempfile
import unittest
from pathlib import Path

import duckdb

from verification.workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH, prepare_tpch
from verification.workloads.tpch.schema_constraints import (
    TPCH_PRIMARY_KEYS,
    install_tpch_primary_keys,
    read_tpch_primary_keys,
)


class PrepareTpchTests(unittest.TestCase):
    def test_prepare_tpch_installs_all_primary_keys(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "tpch.duckdb"
            prepare_tpch(database_path, scale_factor=0.01)
            connection = duckdb.connect(str(database_path), read_only=True, config={"threads": 1})
            try:
                install_tpch_primary_keys(connection)
                self.assertEqual(read_tpch_primary_keys(connection), TPCH_PRIMARY_KEYS)
            finally:
                connection.close()

    def test_install_tpch_primary_keys_rejects_conflicting_key_before_mutation(self):
        connection = duckdb.connect(config={"threads": 1})
        try:
            connection.execute("CREATE TABLE region (r_regionkey INTEGER, r_name VARCHAR)")
            connection.execute(
                "CREATE TABLE nation (n_nationkey INTEGER, n_name VARCHAR PRIMARY KEY)"
            )

            with self.assertRaisesRegex(
                RuntimeError,
                "nation.*n_name.*n_nationkey",
            ):
                install_tpch_primary_keys(connection)

            self.assertEqual(read_tpch_primary_keys(connection), {"nation": ("n_name",)})
        finally:
            connection.close()

    def test_prepare_rejects_scale_factors_above_ten(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "tpch-sf30.duckdb"
            with self.assertRaisesRegex(ValueError, "scale_factor must be <= 10"):
                prepare_tpch(database_path, scale_factor=30)

    def test_local_extension_exposes_22_canonical_queries(self):
        self.assertTrue(TPCH_EXTENSION_PATH.is_file(), TPCH_EXTENSION_PATH)
        connection = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "4"})
        try:
            connection.execute(f"LOAD '{TPCH_EXTENSION_PATH}'")
            queries = [
                row[0]
                for row in connection.execute("SELECT query FROM tpch_queries() ORDER BY query_nr").fetchall()
            ]
        finally:
            connection.close()
        self.assertEqual(len(queries), 22)
        self.assertTrue(all(query.strip().upper().startswith(("SELECT", "WITH")) for query in queries))

    def test_prepare_sf_001_creates_canonical_tables_and_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "tpch-sf001.duckdb"
            prepare_tpch(database_path, scale_factor=0.01)
            connection = duckdb.connect(
                str(database_path),
                read_only=True,
                config={"allow_unsigned_extensions": "true", "threads": "4"},
            )
            try:
                tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
                counts = {
                    table: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                    for table in tables
                }
            finally:
                connection.close()

        self.assertEqual(
            tables,
            {"customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier"},
        )
        self.assertEqual(counts["region"], 5)
        self.assertEqual(counts["nation"], 25)
        self.assertEqual(counts["orders"], 15000)
        self.assertGreater(counts["lineitem"], 50000)

    def test_prepare_refuses_existing_database_without_force(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "existing.duckdb"
            database_path.touch()
            with self.assertRaises(FileExistsError):
                prepare_tpch(database_path, scale_factor=0.01)


if __name__ == "__main__":
    unittest.main()
