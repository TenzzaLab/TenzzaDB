"""Pure, src-free helpers for ClickBench DuckDB ingestion and native verification."""

from __future__ import annotations

import os
import re
import tempfile
import time
from typing import Optional

import duckdb

from verification.workloads.clickbench.info.ddl import table_info


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MAX_CPU_THREADS = max(1, os.cpu_count() or 1)
MAX_CPU_CORES = MAX_CPU_THREADS
DEFAULT_DEVICE = "cuda:0"
DUCKDB_TEMP_DIRECTORY = os.path.join(tempfile.gettempdir(), "tenzza-clickbench")


def _validated_cpu_threads(cpu_threads: int) -> str:
    if (
        isinstance(cpu_threads, bool)
        or not isinstance(cpu_threads, int)
        or not 1 <= cpu_threads <= MAX_CPU_THREADS
    ):
        raise ValueError(
            f"cpu_threads must be between 1 and {MAX_CPU_THREADS}; got {cpu_threads!r}"
        )
    return str(cpu_threads)


def _quote_sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def extract_cols_from_create_table(ddl: str) -> list[str]:
    inside = ddl.split("(", 1)[1].rsplit(")", 1)[0]
    cols: list[str] = []
    for line in inside.splitlines():
        line = line.strip().rstrip(",")
        if not line or line.upper().startswith("CREATE") or line.startswith(")"):
            continue
        cols.append(line.split()[0])
    return cols


def import_clickbench_hits_csv(con, hits_csv_path: str | os.PathLike[str]) -> None:
    hits_csv_path = os.fspath(hits_csv_path)
    con.execute("DROP TABLE IF EXISTS hits_raw;")
    con.execute("DROP TABLE IF EXISTS hits;")

    con.execute(
        f"""
           CREATE TABLE hits_raw AS
           SELECT *
           FROM read_csv(
               {_quote_sql_literal(hits_csv_path)},
               header=false,
               delim=',',
               quote='"'
           );
       """
    )

    raw_cols = [
        row[0]
        for row in con.execute(
            """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'hits_raw'
        ORDER BY ordinal_position
    """
        ).fetchall()
    ]

    hits_cols = extract_cols_from_create_table(table_info["hits"])
    for raw_name, target_name in zip(raw_cols[: len(hits_cols)], hits_cols):
        con.execute(
            f'ALTER TABLE hits_raw RENAME COLUMN "{raw_name}" TO "{target_name}";'
        )

    con.execute("ALTER TABLE hits_raw RENAME TO hits;")


def _prepare_clickbench_database(
    database_path: str | os.PathLike[str],
    hits_csv_path: str | os.PathLike[str],
    rebuild: bool,
    *,
    cpu_threads: int = MAX_CPU_THREADS,
    memory_limit: str = "6GB",
) -> float:
    database_path = os.fspath(database_path)
    hits_csv_path = os.fspath(hits_csv_path)
    if os.path.exists(database_path):
        if not rebuild:
            return 0.0
        os.remove(database_path)

    os.makedirs(os.path.dirname(database_path) or ".", exist_ok=True)
    os.makedirs(DUCKDB_TEMP_DIRECTORY, exist_ok=True)
    start = time.perf_counter()
    eff_threads = int(_validated_cpu_threads(cpu_threads))
    connection = duckdb.connect(
        database_path,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": memory_limit,
            "temp_directory": DUCKDB_TEMP_DIRECTORY,
        },
    )
    try:
        if eff_threads != 4:
            connection.execute(f"SET threads = {eff_threads}")
        import_clickbench_hits_csv(connection, hits_csv_path)
    finally:
        connection.close()
    return time.perf_counter() - start


def _resolve_device(preferred: str) -> str:
    preferred = preferred.lower()
    if preferred == "gpu":
        preferred = "cuda:0"
    elif preferred == "cuda":
        preferred = "cuda:0"
    if preferred not in ("auto", "cpu") and not re.fullmatch(r"cuda:\d+", preferred):
        raise ValueError("device must be auto, cpu, or cuda:N")
    return preferred


def _clickbench_native_requirement_error(
    selected_engine: str,
    support_code: str,
    native_physical_children: int,
    fallback_delta: int,
    require_native: bool,
) -> Optional[str]:
    if not require_native:
        return None
    if selected_engine != "tenzza":
        return f"required native execution but selected_engine={selected_engine}"
    if support_code != "SUPPORTED":
        return f"required native execution but support_code={support_code}"
    if native_physical_children != 0:
        return (
            "required native execution but "
            f"native_physical_children={native_physical_children}"
        )
    if fallback_delta != 0:
        return (
            "required native execution but "
            f"cpu_fallback_executions increased by {fallback_delta}"
        )
    return None
