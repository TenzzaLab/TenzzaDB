"""Canonical TPC-H SQL sourced from the pinned DuckDB TPC-H extension."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import sys

import duckdb

from .prepare_tpch import TPCH_EXTENSION_PATH


@dataclass(frozen=True)
class TpchQuery:
    qid: int
    sql: str


def load_tpch_queries(
    extension_path: str | Path = TPCH_EXTENSION_PATH,
) -> list[TpchQuery]:
    extension = Path(extension_path).expanduser().resolve()
    if not extension.is_file():
        raise FileNotFoundError(
            f"TPC-H extension is missing: {extension}. Build it with `make -C extension`."
        )
    connection = duckdb.connect(
        config={"allow_unsigned_extensions": "true", "threads": "4"}
    )
    try:
        if sys.platform.startswith("linux"):
            try:
                from tenzza.connection import _export_duckdb_symbols
                _export_duckdb_symbols()
            except ImportError:
                pass
        quoted_extension = str(extension).replace("'", "''")
        connection.execute(f"LOAD '{quoted_extension}'")
        rows = connection.execute("SELECT query_nr, query FROM tpch_queries() ORDER BY query_nr").fetchall()
    finally:
        connection.close()
    queries = [TpchQuery(int(qid), sql) for qid, sql in rows]
    if [query.qid for query in queries] != list(range(1, 23)):
        raise RuntimeError("the pinned TPC-H extension did not return canonical query ids 1..22")
    return queries
