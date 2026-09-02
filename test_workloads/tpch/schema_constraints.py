"""Canonical relational constraints preserved by TPC-H data preparation."""

from __future__ import annotations

import duckdb


TPCH_PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "region": ("r_regionkey",),
    "nation": ("n_nationkey",),
    "part": ("p_partkey",),
    "supplier": ("s_suppkey",),
    "customer": ("c_custkey",),
    "orders": ("o_orderkey",),
    "partsupp": ("ps_partkey", "ps_suppkey"),
    "lineitem": ("l_orderkey", "l_linenumber"),
}


def read_tpch_primary_keys(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, tuple[str, ...]]:
    """Read primary keys from the current database and schema catalog."""

    rows = connection.execute(
        """
        SELECT table_name, constraint_column_names
        FROM duckdb_constraints()
        WHERE database_name = current_database()
          AND schema_name = current_schema()
          AND constraint_type = 'PRIMARY KEY'
        ORDER BY table_name, constraint_index
        """
    ).fetchall()
    return {str(table): tuple(str(column) for column in columns) for table, columns in rows}


def install_tpch_primary_keys(connection: duckdb.DuckDBPyConnection) -> None:
    """Install canonical TPC-H keys without replacing an existing key."""

    existing = read_tpch_primary_keys(connection)
    for table, expected_columns in TPCH_PRIMARY_KEYS.items():
        actual_columns = existing.get(table)
        if actual_columns is not None and actual_columns != expected_columns:
            actual = ", ".join(actual_columns)
            expected = ", ".join(expected_columns)
            raise RuntimeError(
                f'TPC-H table "{table}" already has primary key ({actual}); '
                f"expected ({expected})"
            )

    for table, columns in TPCH_PRIMARY_KEYS.items():
        if existing.get(table) == columns:
            continue
        quoted_columns = ", ".join(f'"{column}"' for column in columns)
        connection.execute(f'ALTER TABLE "{table}" ADD PRIMARY KEY ({quoted_columns})')
