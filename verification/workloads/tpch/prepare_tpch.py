"""Generate a canonical TPC-H DuckDB database with the pinned local extension."""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import duckdb

from verification.workloads.tpch.schema_constraints import install_tpch_primary_keys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MAX_TPCH_SCALE_FACTOR = 10.0
DUCKDB_TEMP_DIRECTORY = Path(tempfile.gettempdir()) / "tenzza-tpch-prepare"
TPCH_EXTENSION_PATH = (
    PROJECT_ROOT
    / "extension"
    / "build"
    / "release"
    / "extension"
    / "tpch"
    / "tpch.duckdb_extension"
)


def _scale_factor_sql(scale_factor: float) -> str:
    value = float(scale_factor)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("scale_factor must be a finite value greater than zero")
    if value > MAX_TPCH_SCALE_FACTOR:
        raise ValueError(
            f"scale_factor must be <= {MAX_TPCH_SCALE_FACTOR:g}; "
            "validate at SF1 before the final SF10 gate"
        )
    return format(value, ".15g")


def prepare_tpch(
    database_path: str | os.PathLike[str],
    *,
    scale_factor: float,
    force: bool = False,
    extension_path: str | os.PathLike[str] = TPCH_EXTENSION_PATH,
) -> Path:
    """Atomically generate one TPC-H database at the requested scale factor."""

    scale_factor_sql = _scale_factor_sql(scale_factor)
    destination = Path(database_path).expanduser().resolve()
    extension = Path(extension_path).expanduser().resolve()
    if not extension.is_file():
        raise FileNotFoundError(
            f"TPC-H extension is missing: {extension}. Build it with `make -C extension`."
        )
    if destination.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing database: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    temporary_path.unlink()
    connection = None
    try:
        DUCKDB_TEMP_DIRECTORY.mkdir(parents=True, exist_ok=True)
        connection = duckdb.connect(
            str(temporary_path),
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": "6GB",
                "temp_directory": str(DUCKDB_TEMP_DIRECTORY.resolve()),
            },
        )
        if sys.platform.startswith("linux"):
            try:
                from tenzza.connection import _export_duckdb_symbols
                _export_duckdb_symbols()
            except ImportError:
                pass
        quoted_extension = str(extension).replace("'", "''")
        connection.execute(f"LOAD '{quoted_extension}'")
        connection.execute(f"CALL dbgen(sf={scale_factor_sql}, overwrite=true)")
        install_tpch_primary_keys(connection)
        connection.execute("CHECKPOINT")
        connection.close()
        connection = None
        os.replace(temporary_path, destination)
    except Exception:
        if connection is not None:
            connection.close()
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a canonical TPC-H DuckDB database")
    parser.add_argument("--database", required=True, help="Destination DuckDB database")
    parser.add_argument("--scale-factor", type=float, required=True, help="TPC-H scale factor")
    parser.add_argument("--force", action="store_true", help="Atomically replace an existing database")
    parser.add_argument("--extension", default=str(TPCH_EXTENSION_PATH), help="Local tpch.duckdb_extension")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    destination = prepare_tpch(
        arguments.database,
        scale_factor=arguments.scale_factor,
        force=arguments.force,
        extension_path=arguments.extension,
    )
    print(f"Generated TPC-H SF{arguments.scale_factor:g}: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
