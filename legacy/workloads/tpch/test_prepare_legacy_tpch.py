from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_workloads.tpch import prepare_legacy_tpch as legacy


class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _FakeDuckDBConnection:
    def __init__(self, table_rows):
        self.table_rows = table_rows
        self.executed_sql: list[str] = []
        self.closed = False
        self.configs: list[dict[str, str]] = []

    def execute(self, sql: str):
        self.executed_sql.append(sql)
        normalized = sql.strip().lower()
        if "duckdb_tables()" in normalized:
            return _FakeCursor(self.table_rows)
        if normalized.startswith("copy "):
            path_start = sql.index("TO ") + 3
            path_sql = sql[path_start:].split("(", 1)[0].strip()
            csv_path = Path(path_sql.strip("'"))
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_path.write_text("1\n", encoding="utf-8")
            return _FakeCursor([])
        return _FakeCursor([])

    def close(self):
        self.closed = True


class _FakeMetadataManager:
    def __init__(self):
        self.databases: dict[str, dict[str, object]] = {}
        self.created_databases: list[tuple[str, str]] = []
        self.created_tables: list[tuple[str, str]] = []
        self.loaded_tables: list[tuple[str, str, str]] = []
        self.dropped_databases: list[tuple[str, bool]] = []

    def exists_database(self, database_name: str) -> bool:
        return database_name.upper() in self.databases

    def create_database(self, database_name: str, description: str = "") -> bool:
        database_name = database_name.upper()
        self.databases[database_name] = {
            "storage_path": f"/tmp/{database_name.lower()}-storage",
            "description": description,
        }
        self.created_databases.append((database_name, description))
        return True

    def drop_database(self, database_name: str, force: bool = False) -> bool:
        self.dropped_databases.append((database_name.upper(), force))
        self.databases.pop(database_name.upper(), None)
        return True

    def create_table_using_DDL(self, database_name: str, ddl: str) -> bool:
        self.created_tables.append((database_name.upper(), ddl))
        return True

    def load_table(self, database_name: str, table_name: str, input_file_path: str) -> bool:
        self.loaded_tables.append((database_name.upper(), table_name.upper(), input_file_path))
        return True

    def get_database_storage_path(self, database_name: str):
        record = self.databases.get(database_name.upper())
        return None if record is None else record["storage_path"]

    def list_tables(self, database_name: str) -> list[str]:
        return [table_name for db_name, table_name, _ in self.loaded_tables if db_name == database_name.upper()]


class PrepareLegacyTpchTests(unittest.TestCase):
    def test_default_legacy_name_is_bound_to_the_canonical_database_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            first = Path(temporary_directory) / "first.duckdb"
            second = Path(temporary_directory) / "second.duckdb"
            first.write_bytes(b"same snapshot")
            second.write_bytes(b"same snapshot")

            first_name = legacy._source_bound_legacy_database_name(first)
            self.assertEqual(first_name, legacy._source_bound_legacy_database_name(first))
            self.assertRegex(first_name, r"^TPCH_LEGACY_[0-9A-F]{24}$")
            self.assertEqual(first_name, legacy._source_bound_legacy_database_name(second))

            original_stat = first.stat()
            first.write_bytes(b"diff snapshot")
            self.assertEqual(first.stat().st_size, original_stat.st_size)
            first.touch()
            os.utime(first, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            self.assertNotEqual(first_name, legacy._source_bound_legacy_database_name(first))

            first.write_bytes(b"same snapshot")
            without_wal = legacy._source_bound_legacy_database_name(first)
            Path(str(first) + ".wal").write_bytes(b"pending changes")
            self.assertNotEqual(
                without_wal, legacy._source_bound_legacy_database_name(first)
            )

    def test_legacy_cache_completeness_requires_all_nonempty_storage_files(self):
        fake_metadata = _FakeMetadataManager()
        database_name = "TPCH_LEGACY_CACHE"
        with tempfile.TemporaryDirectory() as temporary_directory:
            storage = Path(temporary_directory)
            fake_metadata.databases[database_name] = {"storage_path": str(storage)}
            for table_name in legacy.CANONICAL_TPCH_TABLES:
                fake_metadata.loaded_tables.append(
                    (database_name, table_name.upper(), "unused.csv")
                )
                (storage / f"{table_name.upper()}.tt").write_bytes(b"data")

            self.assertTrue(
                legacy._legacy_cache_is_complete(fake_metadata, database_name)
            )
            (storage / "LINEITEM.tt").unlink()
            self.assertFalse(
                legacy._legacy_cache_is_complete(fake_metadata, database_name)
            )

    def test_prepare_legacy_tpch_exports_all_tables_and_loads_metadata(self):
        table_rows = [
            ("customer", "CREATE TABLE customer(name VARCHAR NOT NULL);"),
            ("lineitem", "CREATE TABLE lineitem(id INTEGER NOT NULL);"),
            ("nation", "CREATE TABLE nation(id INTEGER NOT NULL);"),
            ("orders", "CREATE TABLE orders(id INTEGER NOT NULL);"),
            ("part", "CREATE TABLE part(id INTEGER NOT NULL);"),
            ("partsupp", "CREATE TABLE partsupp(id INTEGER NOT NULL);"),
            ("region", "CREATE TABLE region(id INTEGER NOT NULL);"),
            ("supplier", "CREATE TABLE supplier(id INTEGER NOT NULL);"),
        ]

        fake_connection = _FakeDuckDBConnection(table_rows)
        fake_metadata = _FakeMetadataManager()

        with tempfile.TemporaryDirectory() as temporary_directory:
            canonical_database = Path(temporary_directory) / "tpch-sf10.duckdb"
            canonical_database.touch()
            with (
                patch.object(legacy.duckdb, "connect", return_value=fake_connection) as connect,
                patch.object(legacy, "MetadataManager", return_value=fake_metadata),
            ):
                preparation = legacy.prepare_legacy_tpch(
                    canonical_database,
                    legacy_database_name="tpch_legacy",
                    rebuild=True,
                    max_cpu_cores=8,
                )

        self.assertEqual(preparation.canonical_database_path, str(canonical_database.resolve()))
        self.assertEqual(preparation.legacy_database_name, "TPCH_LEGACY")
        self.assertRegex(preparation.source_sha256, r"^[0-9a-f]{64}$")
        self.assertEqual(preparation.table_names, tuple(legacy.CANONICAL_TPCH_TABLES))
        self.assertEqual(preparation.table_csv_paths, {})
        self.assertEqual(set(preparation.table_ddls), set(legacy.CANONICAL_TPCH_TABLES))
        self.assertTrue(any("VARCHAR(255)" in ddl for ddl in preparation.table_ddls.values()))
        self.assertEqual(len(fake_metadata.created_databases), 1)
        self.assertEqual(len(fake_metadata.created_tables), 8)
        self.assertEqual(len(fake_metadata.loaded_tables), 8)
        self.assertTrue(all(path.endswith(".csv") for _, _, path in fake_metadata.loaded_tables))
        self.assertTrue(any("duckdb_tables()" in statement for statement in fake_connection.executed_sql))
        self.assertEqual(connect.call_args.kwargs["config"]["threads"], "8")

    def test_prepare_legacy_tpch_rejects_invalid_cpu_bounds(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            canonical_database = Path(temporary_directory) / "tpch-sf10.duckdb"
            canonical_database.touch()
            with self.assertRaises(ValueError):
                legacy.prepare_legacy_tpch(canonical_database, max_cpu_cores=0)
            with self.assertRaises(ValueError):
                legacy.prepare_legacy_tpch(canonical_database, max_cpu_cores=9)

    def test_prepare_legacy_tpch_accepts_boundary_cpu_bounds(self):
        table_rows = [(table_name, f"CREATE TABLE {table_name}(id INTEGER NOT NULL);") for table_name in legacy.CANONICAL_TPCH_TABLES]

        for max_cpu_cores in (1, 8):
            with self.subTest(max_cpu_cores=max_cpu_cores):
                fake_connection = _FakeDuckDBConnection(table_rows)
                fake_metadata = _FakeMetadataManager()
                with tempfile.TemporaryDirectory() as temporary_directory:
                    canonical_database = Path(temporary_directory) / "tpch-sf10.duckdb"
                    canonical_database.touch()
                    with (
                        patch.object(legacy.duckdb, "connect", return_value=fake_connection) as connect,
                        patch.object(legacy, "MetadataManager", return_value=fake_metadata),
                    ):
                        preparation = legacy.prepare_legacy_tpch(
                            canonical_database,
                            legacy_database_name="tpch_legacy",
                            rebuild=True,
                            max_cpu_cores=max_cpu_cores,
                        )

                self.assertEqual(preparation.legacy_database_name, "TPCH_LEGACY")
                self.assertEqual(connect.call_args.kwargs["config"]["threads"], str(max_cpu_cores))

    def test_cli_main_passes_boundary_cpu_bounds_to_prepare_legacy_tpch(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            canonical_database = Path(temporary_directory) / "tpch-sf10.duckdb"
            canonical_database.touch()
            preparation = legacy.LegacyTpchPreparation(
                canonical_database_path=str(canonical_database.resolve()),
                legacy_database_name="TPCH_LEGACY",
                table_names=tuple(legacy.CANONICAL_TPCH_TABLES),
                table_csv_paths={},
                table_ddls={},
                storage_path="/tmp/tpch-legacy",
            )

            for max_cpu_cores in (1, 8):
                with self.subTest(max_cpu_cores=max_cpu_cores):
                    stdout = io.StringIO()
                    with (
                        patch.object(legacy, "prepare_legacy_tpch", return_value=preparation) as prepare,
                        contextlib.redirect_stdout(stdout),
                    ):
                        exit_code = legacy.main(
                            [
                                "--canonical-database",
                                str(canonical_database),
                                "--max-cpu-cores",
                                str(max_cpu_cores),
                            ]
                        )
                    self.assertEqual(exit_code, 0)
                    self.assertIn("Prepared legacy TPCH database", stdout.getvalue())
                    self.assertEqual(prepare.call_args.kwargs["max_cpu_cores"], max_cpu_cores)

    def test_tpch_cpu_schema_context_covers_all_canonical_tables(self):
        calls: list[tuple[str, str]] = []

        class _FakeTableBuffer:
            def create_new_context_from_sql(self, sql: str, device: str):
                calls.append((sql, device))
                return object()

        context = legacy._build_tpch_cpu_schema_context(_FakeTableBuffer())

        self.assertIsNotNone(context)
        self.assertEqual(
            calls,
            [
                (
                    "SELECT * FROM customer, lineitem, nation, orders, part, partsupp, region, supplier",
                    "cpu",
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
