"""Prepare the legacy TQEX TPCH database from the canonical DuckDB source."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import tempfile
import sys
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import torch

from src.Metadata_Controller import MetadataManager
from test_workloads.TPCH import main as tpch_main


MAX_CPU_CORES = 8
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DUCKDB_TEMP_DIRECTORY = PROJECT_ROOT / ".duckdb-tmp" / "tpch-legacy-prepare"
TIMING_SCOPE = (
    "sql_to_python_tuple_rows_with_query_prepare_warm_residency_reuse_execute_and_"
    "materialization_excluding_storage_connection_warmup_and_validation_status"
)
CANONICAL_TPCH_TABLES = (
    "customer",
    "lineitem",
    "nation",
    "orders",
    "part",
    "partsupp",
    "region",
    "supplier",
)


def _quote_sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _resolve_canonical_database_path(canonical_database_path: str | os.PathLike[str]) -> Path:
    source = Path(canonical_database_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"canonical TPC-H database is missing: {source}")
    return source


def _canonical_database_sha256(source_database: Path) -> str:
    source_database = source_database.resolve()
    digest = hashlib.sha256()
    for label, path in (
        (b"database", source_database),
        (b"wal", Path(str(source_database) + ".wal")),
    ):
        digest.update(label)
        if not path.is_file():
            digest.update(b"missing")
            continue
        digest.update(str(path.stat().st_size).encode("ascii"))
        with path.open("rb") as source:
            while block := source.read(8 * 1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def _source_bound_legacy_database_name(
    source_database: Path, source_sha256: str | None = None
) -> str:
    """Return an ignored cache name bound to one canonical database snapshot.

    The repository still contains master-era ``TPCH`` metadata with an absolute
    author-machine storage path.  Reusing that global name makes a benchmark
    silently read unrelated or missing storage.  Bind the generated legacy
    cache to a content digest of the database and any DuckDB WAL instead.
    """

    source_sha256 = source_sha256 or _canonical_database_sha256(source_database)
    if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("canonical TPC-H source digest is malformed")
    return f"TPCH_LEGACY_{source_sha256[:24].upper()}"


def _legacy_cache_is_complete(metadata, legacy_database_name: str) -> bool:
    expected_tables = {table.upper() for table in CANONICAL_TPCH_TABLES}
    actual_tables = {str(table).upper() for table in metadata.list_tables(legacy_database_name)}
    if actual_tables != expected_tables:
        return False
    storage_path = metadata.get_database_storage_path(legacy_database_name)
    if not storage_path:
        return False
    storage = Path(storage_path)
    return all(
        (storage / f"{table}.tt").is_file()
        and (storage / f"{table}.tt").stat().st_size > 0
        for table in expected_tables
    )


def _discover_tpch_tables(connection) -> list[tuple[str, str]]:
    rows = connection.execute(
        """
        SELECT table_name, sql
        FROM duckdb_tables()
        WHERE sql IS NOT NULL
        ORDER BY table_name
        """
    ).fetchall()
    discovered = [(str(table_name), str(sql)) for table_name, sql in rows]
    table_names = [table_name for table_name, _ in discovered]
    if table_names != list(CANONICAL_TPCH_TABLES):
        raise RuntimeError(
            "canonical TPC-H source does not expose the expected 8 base tables: "
            f"found={table_names}"
        )
    return discovered


def _normalize_catalog_ddl(ddl: str) -> str:
    normalized = re.sub(r"\bVARCHAR\b(?!\s*\()", "VARCHAR(255)", ddl, flags=re.IGNORECASE)
    return re.sub(
        r"^(CREATE\s+TABLE\s+)([^\s(]+)",
        lambda match: match.group(1) + match.group(2).upper(),
        normalized,
        count=1,
        flags=re.IGNORECASE,
    )


def _export_table_csv(connection, table_name: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection.execute(
        "COPY (SELECT * FROM {table}) TO {path} (FORMAT CSV, DELIMITER ',', HEADER false)".format(
            table=_quote_identifier(table_name),
            path=_quote_sql_literal(str(output_path)),
        )
    )
    if not output_path.is_file():
        raise RuntimeError(f"failed to export {table_name} to {output_path}")
    return output_path


def _materialize_result_rows(result_table) -> tuple[list[str], tuple[tuple[object, ...], ...]]:
    frame = result_table.get_Dataframe()
    column_names = [str(name) for name in frame.columns]
    rows = tuple(tuple(value for value in row) for row in frame.itertuples(index=False, name=None))
    return column_names, rows


def _build_tpch_cpu_schema_context(table_buffer):
    return table_buffer.create_new_context_from_sql(
        "SELECT * FROM customer, lineitem, nation, orders, part, partsupp, region, supplier",
        device="cpu",
    )


@dataclass(frozen=True)
class LegacyTpchPreparation:
    canonical_database_path: str
    legacy_database_name: str
    table_names: tuple[str, ...]
    table_csv_paths: dict[str, str]
    table_ddls: dict[str, str]
    storage_path: str
    source_sha256: str = ""


class TpchLegacyPythonExecutor:
    """Execute canonical TPCH SQL through the legacy planner/session path."""

    def __init__(
        self,
        *,
        canonical_database_path: str | os.PathLike[str],
        device: str,
        rebuild: bool,
        legacy_database_name: str | None = None,
        max_cpu_cores: int = MAX_CPU_CORES,
    ):
        self.device = device
        self.max_cpu_cores = max_cpu_cores
        self.preparation = prepare_legacy_tpch(
            canonical_database_path,
            legacy_database_name=legacy_database_name,
            rebuild=rebuild,
            force=rebuild,
            max_cpu_cores=max_cpu_cores,
        )
        self.table_buffer = tpch_main.Table_Manager(self.preparation.legacy_database_name)
        self.schema_context = _build_tpch_cpu_schema_context(self.table_buffer)
        self.planner_session = tpch_main._new_planner_session(self.schema_context)
        self.planner_session.con.execute(f"SET threads={max_cpu_cores}")
        self.planner_session.con.execute("SET memory_limit='6GB'")
        self._closed = False

    def measure(
        self, qid: int, sql: str
    ) -> tuple[float, list[str], tuple[tuple[object, ...], ...], dict[str, object]]:
        if self._closed:
            raise RuntimeError("legacy tpch executor is already closed")
        with contextlib.redirect_stdout(sys.stderr):
            if str(self.device).startswith("cuda:"):
                torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            residency = tpch_main._prepare_query_residency(
                qid,
                self.table_buffer,
                self.planner_session,
                self.device,
                sql=sql,
                verbose=False,
            )
            cloned_context = residency.context.clone()
            try:
                result_table = tpch_main.execute_tqex_plan(cloned_context, residency.plan)
                column_names, rows = _materialize_result_rows(result_table)
                if str(self.device).startswith("cuda:"):
                    torch.cuda.synchronize(self.device)
                elapsed = time.perf_counter() - started
                status = {
                    "timing_scope": TIMING_SCOPE,
                    "selected_engine": "tqex",
                    "support_code": "SUPPORTED",
                    "native_physical_children": 0,
                    "cpu_fallback_executions": 0,
                }
            finally:
                tpch_main._release_query_context(cloned_context)
                with contextlib.suppress(Exception):
                    tpch_main._release_query_context(residency.context)
        return elapsed, column_names, rows, status

    def execute(self, qid: int, sql: str) -> tuple[list[str], tuple[tuple[object, ...], ...], dict[str, object]]:
        _, column_names, rows, status = self.measure(qid, sql)
        return column_names, rows, status

    def duckdb_threads(self) -> int:
        return int(self.planner_session.con.execute("SELECT current_setting('threads')").fetchone()[0])

    def duckdb_memory_limit(self) -> str:
        return str(
            self.planner_session.con.execute(
                "SELECT current_setting('memory_limit')"
            ).fetchone()[0]
        )

    def close(self) -> None:
        if self._closed:
            return
        with contextlib.suppress(Exception):
            self.planner_session.close()
        self._closed = True


def prepare_legacy_tpch(
    canonical_database_path: str | os.PathLike[str],
    *,
    legacy_database_name: str | None = None,
    rebuild: bool = False,
    force: bool = False,
    max_cpu_cores: int = MAX_CPU_CORES,
) -> LegacyTpchPreparation:
    """Create the old metadata/storage layout from the canonical DuckDB database."""

    if max_cpu_cores < 1:
        raise ValueError("max_cpu_cores must be >= 1")
    if max_cpu_cores > MAX_CPU_CORES:
        raise ValueError(f"max_cpu_cores must be <= {MAX_CPU_CORES}")

    source_database = _resolve_canonical_database_path(canonical_database_path)
    source_sha256 = _canonical_database_sha256(source_database)
    metadata = MetadataManager()
    if legacy_database_name is None:
        legacy_database_name = _source_bound_legacy_database_name(
            source_database, source_sha256
        )
    legacy_database_name = str(legacy_database_name).upper()

    if metadata.exists_database(legacy_database_name):
        if not (rebuild or force):
            if not _legacy_cache_is_complete(metadata, legacy_database_name):
                raise RuntimeError(
                    "legacy TPC-H cache is incomplete; rerun with --rebuild: "
                    f"{legacy_database_name}"
                )
            tables = tuple(metadata.list_tables(legacy_database_name))
            storage_path = metadata.get_database_storage_path(legacy_database_name) or ""
            return LegacyTpchPreparation(
                canonical_database_path=str(source_database),
                legacy_database_name=legacy_database_name,
                table_names=tables,
                table_csv_paths={},
                table_ddls={},
                storage_path=storage_path,
                source_sha256=source_sha256,
            )
        metadata.drop_database(legacy_database_name, force=True)

    export_paths: dict[str, str] = {}
    table_ddls: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix=f"{legacy_database_name.lower()}_legacy_") as export_root:
        export_root_path = Path(export_root)
        DUCKDB_TEMP_DIRECTORY.mkdir(parents=True, exist_ok=True)
        connection = duckdb.connect(
            str(source_database),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": str(max_cpu_cores),
                "memory_limit": "6GB",
                "temp_directory": str(DUCKDB_TEMP_DIRECTORY.resolve()),
            },
        )
        try:
            discovered = _discover_tpch_tables(connection)

            for table_name, sql in discovered:
                csv_path = export_root_path / f"{table_name}.csv"
                _export_table_csv(connection, table_name, csv_path)
                export_paths[table_name] = str(csv_path)
                table_ddls[table_name] = _normalize_catalog_ddl(sql)
        finally:
            connection.close()

        if not metadata.create_database(
            legacy_database_name,
            description="Legacy TQEX TPCH metadata materialized from canonical DuckDB SQL",
        ):
            raise RuntimeError(f"failed to create legacy database metadata for {legacy_database_name}")
        try:
            for table_name in CANONICAL_TPCH_TABLES:
                ddl = table_ddls[table_name]
                csv_path = export_paths[table_name]
                if not metadata.create_table_using_DDL(legacy_database_name, ddl):
                    raise RuntimeError(f"failed to create legacy table metadata for {table_name}")
                if not metadata.load_table(legacy_database_name, table_name.upper(), csv_path):
                    raise RuntimeError(f"failed to load legacy table storage for {table_name}")
        except Exception:
            if metadata.exists_database(legacy_database_name):
                with contextlib.suppress(Exception):
                    metadata.drop_database(legacy_database_name, force=True)
            raise

        storage_path = metadata.get_database_storage_path(legacy_database_name) or ""
        return LegacyTpchPreparation(
            canonical_database_path=str(source_database),
            legacy_database_name=legacy_database_name,
            table_names=tuple(CANONICAL_TPCH_TABLES),
            table_csv_paths={},
            table_ddls=table_ddls,
            storage_path=storage_path,
            source_sha256=source_sha256,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare the legacy TQEX TPCH database")
    parser.add_argument("--canonical-database", required=True, help="Canonical DuckDB TPCH database")
    parser.add_argument(
        "--legacy-database-name",
        default=None,
        help=(
            "Legacy TQEX database name to populate. By default an ignored cache "
            "name is derived from the canonical database snapshot."
        ),
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the legacy database if present")
    parser.add_argument("--force", action="store_true", help="Drop any existing legacy database before loading")
    parser.add_argument(
        "--max-cpu-cores",
        type=int,
        default=MAX_CPU_CORES,
        help="Upper bound for CPU threads during catalog inspection and export",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    preparation = prepare_legacy_tpch(
        arguments.canonical_database,
        legacy_database_name=arguments.legacy_database_name,
        rebuild=arguments.rebuild,
        force=arguments.force,
        max_cpu_cores=arguments.max_cpu_cores,
    )
    print(
        f"Prepared legacy TPCH database {preparation.legacy_database_name} from "
        f"{preparation.canonical_database_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
