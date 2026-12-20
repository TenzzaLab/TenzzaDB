# SPDX-License-Identifier: Apache-2.0
"""Delta-Debugging Minimizer (``ddmin``) for Failing SQL Queries and Tables.

Shrinks both:
1. SQL AST clauses: strips redundant ``AND``/``OR`` predicates (in ``WHERE``
   and ``HAVING``), extraneous ``SELECT`` projections, ``ORDER BY``,
   ``GROUP BY``, ``HAVING``, ``DISTINCT``, and ``LIMIT``/``OFFSET`` clauses
   while preserving failure reproduction.
2. Table rows: uses Zeller's ``ddmin`` subset/complement reduction to shrink
   an N-row failing table down to a 1-minimal failing row subset.

Emits a self-contained reproducible ``repro_<seed>.sql`` file containing the
minimal ``CREATE TABLE`` + minimal ``INSERT`` rows + minimal failing
``SELECT`` query.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime
import decimal
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Sequence, TypeVar

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.variants.harness import (  # noqa: E402
    DEFAULT_CPU_THREADS,
    compare_query_results,
    resolve_device,
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Generic Zeller ddmin Algorithm
# ---------------------------------------------------------------------------


def ddmin(
    items: Sequence[T],
    predicate: Callable[[list[T]], bool],
    *,
    min_size: int = 0,
) -> tuple[list[T], int]:
    """Shrink ``items`` to a 1-minimal subset still satisfying ``predicate``.

    Returns ``(minimal_subset, eval_count)``.
    """
    current = list(items)
    evals = 0

    def _test(candidate: list[T]) -> bool:
        nonlocal evals
        evals += 1
        return bool(predicate(candidate))

    if len(current) <= min_size:
        return current, evals

    if min_size == 0 and _test([]):
        return [], evals

    n = 2
    while len(current) > min_size and len(current) >= 2:
        n = min(n, len(current))
        chunk_bounds: list[tuple[int, int]] = []
        base_size, rem = divmod(len(current), n)
        pos = 0
        for idx in range(n):
            sz = base_size + (1 if idx < rem else 0)
            chunk_bounds.append((pos, pos + sz))
            pos += sz

        reduced = False

        # Phase A: Try each individual chunk (gives O(log N) binary-search reduction).
        for start, end in chunk_bounds:
            sub = current[start:end]
            if len(sub) >= min_size and len(sub) < len(current) and _test(sub):
                current = sub
                n = 2
                reduced = True
                break
        if reduced:
            continue

        # Phase B: Try removing one chunk at a time (complement reduction).
        if n > 2:
            for start, end in chunk_bounds:
                comp = current[:start] + current[end:]
                if len(comp) >= min_size and len(comp) < len(current) and _test(comp):
                    current = comp
                    n = max(n - 1, 2)
                    reduced = True
                    break
            if reduced:
                continue

        if n >= len(current):
            break
        n = min(len(current), n * 2)

    if len(current) == 1 and min_size == 0 and _test([]):
        return [], evals

    return current, evals


# ---------------------------------------------------------------------------
# Lightweight SQL AST & Boolean Predicate Tree Parser / Unparser
# ---------------------------------------------------------------------------


def _strip_outer_parens(text: str) -> str:
    s = text.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        in_sq = False
        in_dq = False
        wraps_whole = True
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if in_sq:
                if ch == "'" and i + 1 < n and s[i + 1] == "'":
                    i += 2
                    continue
                if ch == "'":
                    in_sq = False
            elif in_dq:
                if ch == '"' and i + 1 < n and s[i + 1] == '"':
                    i += 2
                    continue
                if ch == '"':
                    in_dq = False
            else:
                if ch == "'":
                    in_sq = True
                elif ch == '"':
                    in_dq = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and i < n - 1:
                        wraps_whole = False
                        break
            i += 1
        if wraps_whole and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level_comma(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    in_sq = False
    in_dq = False
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_sq:
            if ch == "'" and i + 1 < n and text[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_sq = False
        elif in_dq:
            if ch == '"' and i + 1 < n and text[i + 1] == '"':
                i += 2
                continue
            if ch == '"':
                in_dq = False
        else:
            if ch == "'":
                in_sq = True
            elif ch == '"':
                in_dq = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and ch == ",":
                parts.append(text[start:i].strip())
                start = i + 1
        i += 1
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def _split_top_level_bool_op(text: str, op: str) -> list[str]:
    """Split ``text`` on top-level ``AND`` or ``OR`` (respecting quotes, parens, and BETWEEN)."""
    upper = text.upper()
    op_upper = op.upper()
    op_len = len(op_upper)
    n = len(text)
    depth = 0
    in_sq = False
    in_dq = False
    between_pending = False
    parts: list[str] = []
    start = 0
    i = 0

    while i < n:
        ch = text[i]
        if in_sq:
            if ch == "'" and i + 1 < n and text[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == '"' and i + 1 < n and text[i + 1] == '"':
                i += 2
                continue
            if ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == "'":
            in_sq = True
            i += 1
            continue
        if ch == '"':
            in_dq = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0 and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            if upper.startswith("BETWEEN", i):
                end_b = i + 7
                if end_b == n or not (text[end_b].isalnum() or text[end_b] == "_"):
                    between_pending = True
                    i = end_b
                    continue
            if upper.startswith(op_upper, i):
                end_o = i + op_len
                if end_o == n or not (text[end_o].isalnum() or text[end_o] == "_"):
                    if op_upper == "AND" and between_pending:
                        between_pending = False
                        i = end_o
                        continue
                    parts.append(text[start:i].strip())
                    start = end_o
                    i = end_o
                    continue
        i += 1

    parts.append(text[start:].strip())
    return [p for p in parts if p]


def _find_top_level_keywords(sql: str, keywords: Sequence[str]) -> list[tuple[int, int, str]]:
    upper = sql.upper()
    n = len(sql)
    depth = 0
    in_sq = False
    in_dq = False
    hits: list[tuple[int, int, str]] = []
    ordered = sorted(keywords, key=len, reverse=True)
    i = 0
    while i < n:
        ch = sql[i]
        if in_sq:
            if ch == "'" and i + 1 < n and sql[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == '"' and i + 1 < n and sql[i + 1] == '"':
                i += 2
                continue
            if ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == "'":
            in_sq = True
            i += 1
            continue
        if ch == '"':
            in_dq = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_")):
            for kw in ordered:
                if upper.startswith(kw, i):
                    end = i + len(kw)
                    if end == n or not (sql[end].isalnum() or sql[end] == "_"):
                        hits.append((i, end, kw))
                        i = end
                        break
            else:
                i += 1
            continue
        i += 1
    return hits


@dataclass
class BoolExprNode:
    op: str  # "ATOM", "AND", or "OR"
    text: str = ""
    children: list["BoolExprNode"] | None = None

    def to_sql(self, parent_op: str | None = None) -> str:
        if self.op == "ATOM":
            return self.text.strip()
        assert self.children
        if len(self.children) == 1:
            return self.children[0].to_sql(parent_op=parent_op)
        joined = f" {self.op} ".join(ch.to_sql(parent_op=self.op) for ch in self.children)
        if parent_op == "AND" and self.op == "OR":
            return f"({joined})"
        return joined

    def clone(self) -> "BoolExprNode":
        if self.op == "ATOM":
            return BoolExprNode(op="ATOM", text=self.text)
        return BoolExprNode(
            op=self.op,
            children=[ch.clone() for ch in (self.children or [])],
        )


def parse_bool_expr(expr: str) -> BoolExprNode:
    """Parse a SQL boolean expression into an AND/OR/ATOM tree."""
    cleaned = _strip_outer_parens(expr)
    or_parts = _split_top_level_bool_op(cleaned, "OR")
    if len(or_parts) > 1:
        return BoolExprNode(op="OR", children=[parse_bool_expr(p) for p in or_parts])
    and_parts = _split_top_level_bool_op(cleaned, "AND")
    if len(and_parts) > 1:
        return BoolExprNode(op="AND", children=[parse_bool_expr(p) for p in and_parts])
    return BoolExprNode(op="ATOM", text=cleaned)


@dataclass
class SqlSelectAst:
    distinct: bool
    select_items: list[str]
    from_clause: str
    where_expr: BoolExprNode | None = None
    group_by_items: list[str] | None = None
    having_expr: BoolExprNode | None = None
    order_by_items: list[str] | None = None
    limit_clause: str | None = None

    def to_sql(self) -> str:
        distinct_kw = "DISTINCT " if self.distinct else ""
        parts = [
            f"SELECT {distinct_kw}{', '.join(self.select_items)}",
            f"FROM {self.from_clause}",
        ]
        if self.where_expr is not None:
            parts.append(f"WHERE {self.where_expr.to_sql()}")
        if self.group_by_items:
            parts.append(f"GROUP BY {', '.join(self.group_by_items)}")
        if self.having_expr is not None:
            parts.append(f"HAVING {self.having_expr.to_sql()}")
        if self.order_by_items:
            parts.append(f"ORDER BY {', '.join(self.order_by_items)}")
        if self.limit_clause:
            parts.append(self.limit_clause.strip())
        return " ".join(parts)

    def clone(self) -> "SqlSelectAst":
        return SqlSelectAst(
            distinct=self.distinct,
            select_items=list(self.select_items),
            from_clause=self.from_clause,
            where_expr=self.where_expr.clone() if self.where_expr is not None else None,
            group_by_items=list(self.group_by_items) if self.group_by_items is not None else None,
            having_expr=self.having_expr.clone() if self.having_expr is not None else None,
            order_by_items=list(self.order_by_items) if self.order_by_items is not None else None,
            limit_clause=self.limit_clause,
        )


def parse_select_ast(sql: str) -> SqlSelectAst | None:
    """Parse a single-block SQL SELECT query into a mutable ``SqlSelectAst``."""
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        return None

    limit_clause: str | None = None
    body = cleaned
    m_tail = re.search(
        r"\s+((?:LIMIT\s+\d+(?:\s+OFFSET\s+\d+)?)|(?:OFFSET\s+\d+(?:\s+LIMIT\s+\d+)?))\s*$",
        body,
        flags=re.IGNORECASE,
    )
    if m_tail:
        limit_clause = m_tail.group(1).strip()
        body = body[: m_tail.start()].strip()

    hits = _find_top_level_keywords(
        body,
        [
            "WITH",
            "SELECT",
            "FROM",
            "WHERE",
            "GROUP BY",
            "HAVING",
            "ORDER BY",
            "UNION",
            "INTERSECT",
            "EXCEPT",
        ],
    )
    if not hits or hits[0][2] != "SELECT":
        return None
    if any(kw in ("UNION", "INTERSECT", "EXCEPT") for _, _, kw in hits):
        return None

    clauses: dict[str, str] = {}
    for idx, (_s, e, kw) in enumerate(hits):
        nxt_s = hits[idx + 1][0] if idx + 1 < len(hits) else len(body)
        if kw not in clauses:
            clauses[kw] = body[e:nxt_s].strip()

    raw_select = clauses.get("SELECT", "").strip()
    raw_from = clauses.get("FROM", "").strip()
    if not raw_select or not raw_from:
        return None

    distinct = False
    m_dist = re.match(r"^DISTINCT\s+", raw_select, flags=re.IGNORECASE)
    if m_dist:
        distinct = True
        raw_select = raw_select[m_dist.end() :].strip()

    select_items = _split_top_level_comma(raw_select)
    if not select_items:
        return None

    where_expr = parse_bool_expr(clauses["WHERE"]) if clauses.get("WHERE") else None
    group_by_items = (
        _split_top_level_comma(clauses["GROUP BY"]) if clauses.get("GROUP BY") else None
    )
    having_expr = parse_bool_expr(clauses["HAVING"]) if clauses.get("HAVING") else None
    order_by_items = (
        _split_top_level_comma(clauses["ORDER BY"]) if clauses.get("ORDER BY") else None
    )

    return SqlSelectAst(
        distinct=distinct,
        select_items=select_items,
        from_clause=raw_from,
        where_expr=where_expr,
        group_by_items=group_by_items,
        having_expr=having_expr,
        order_by_items=order_by_items,
        limit_clause=limit_clause,
    )


def _minimize_bool_expr(
    node: BoolExprNode | None,
    test_node: Callable[[BoolExprNode | None], bool],
    *,
    allow_empty: bool = True,
) -> tuple[BoolExprNode | None, int]:
    """Recursively shrink an AND/OR boolean expression tree via ddmin."""
    if node is None:
        return None, 0

    evals = 0
    if allow_empty:
        evals += 1
        if test_node(None):
            return None, evals

    if node.op == "ATOM":
        return node, evals

    assert node.children is not None
    children = list(node.children)

    def _test_children(sub_children: list[BoolExprNode]) -> bool:
        if not sub_children:
            return test_node(None)
        if len(sub_children) == 1:
            return test_node(sub_children[0])
        return test_node(BoolExprNode(op=node.op, children=sub_children))

    reduced_children, sub_evals = ddmin(
        children,
        _test_children,
        min_size=(0 if allow_empty else 1),
    )
    evals += sub_evals

    if not reduced_children:
        return None, evals
    if len(reduced_children) == 1:
        single_min, single_evals = _minimize_bool_expr(
            reduced_children[0], test_node, allow_empty=allow_empty
        )
        return single_min, evals + single_evals

    # Recursively shrink each remaining child expression in place.
    idx = 0
    while idx < len(reduced_children):
        child = reduced_children[idx]
        if child.op == "ATOM":
            idx += 1
            continue

        def _test_replaced(replacement: BoolExprNode | None) -> bool:
            cand = list(reduced_children)
            if replacement is None:
                cand.pop(idx)
            else:
                cand[idx] = replacement
            return _test_children(cand)

        new_child, ch_evals = _minimize_bool_expr(child, _test_replaced, allow_empty=True)
        evals += ch_evals
        if new_child is None:
            reduced_children.pop(idx)
            if not reduced_children:
                return None, evals
            if len(reduced_children) == 1:
                single_min, single_evals = _minimize_bool_expr(
                    reduced_children[0], test_node, allow_empty=allow_empty
                )
                return single_min, evals + single_evals
        else:
            reduced_children[idx] = new_child
            idx += 1

    if len(reduced_children) == 1:
        return reduced_children[0], evals
    return BoolExprNode(op=node.op, children=reduced_children), evals


def minimize_sql_query(
    sql: str,
    reproduces_sql: Callable[[str], bool],
) -> tuple[str, int]:
    """Minimize SQL AST clauses (LIMIT, ORDER BY, HAVING, GROUP BY, WHERE, DISTINCT, SELECT)."""
    ast = parse_select_ast(sql)
    if ast is None:
        return sql.strip().rstrip(";"), 0

    total_evals = 0
    changed = True
    while changed:
        changed = False
        before_sql = ast.to_sql()

        # 1. Try dropping LIMIT / OFFSET
        if ast.limit_clause is not None:
            cand = ast.clone()
            cand.limit_clause = None
            total_evals += 1
            if reproduces_sql(cand.to_sql()):
                ast = cand
                changed = True

        # 2. Try dropping or shrinking ORDER BY
        if ast.order_by_items:
            cand = ast.clone()
            cand.order_by_items = None
            total_evals += 1
            if reproduces_sql(cand.to_sql()):
                ast = cand
                changed = True
            elif len(ast.order_by_items) > 1:
                def _test_order(items: list[str]) -> bool:
                    c = ast.clone()
                    c.order_by_items = items or None
                    return reproduces_sql(c.to_sql())

                min_ord, ev = ddmin(ast.order_by_items, _test_order, min_size=1)
                total_evals += ev
                if len(min_ord) < len(ast.order_by_items):
                    ast.order_by_items = min_ord
                    changed = True

        # 3. Try dropping or shrinking HAVING
        if ast.having_expr is not None:
            def _test_having(expr: BoolExprNode | None) -> bool:
                c = ast.clone()
                c.having_expr = expr
                return reproduces_sql(c.to_sql())

            old_having_sql = ast.having_expr.to_sql()
            new_having, ev = _minimize_bool_expr(ast.having_expr, _test_having, allow_empty=True)
            total_evals += ev
            if new_having is None or new_having.to_sql() != old_having_sql:
                ast.having_expr = new_having
                changed = True

        # 4. Try dropping or shrinking GROUP BY
        if ast.group_by_items:
            cand = ast.clone()
            cand.group_by_items = None
            cand.having_expr = None
            total_evals += 1
            if reproduces_sql(cand.to_sql()):
                ast = cand
                changed = True
            elif len(ast.group_by_items) > 1:
                def _test_group(items: list[str]) -> bool:
                    c = ast.clone()
                    c.group_by_items = items or None
                    return reproduces_sql(c.to_sql())

                min_grp, ev = ddmin(ast.group_by_items, _test_group, min_size=1)
                total_evals += ev
                if len(min_grp) < len(ast.group_by_items):
                    ast.group_by_items = min_grp
                    changed = True

        # 5. Try dropping or shrinking WHERE (AND/OR predicates)
        if ast.where_expr is not None:
            def _test_where(expr: BoolExprNode | None) -> bool:
                c = ast.clone()
                c.where_expr = expr
                return reproduces_sql(c.to_sql())

            old_where_sql = ast.where_expr.to_sql()
            new_where, ev = _minimize_bool_expr(ast.where_expr, _test_where, allow_empty=True)
            total_evals += ev
            if new_where is None or new_where.to_sql() != old_where_sql:
                ast.where_expr = new_where
                changed = True

        # 6. Try dropping DISTINCT
        if ast.distinct:
            cand = ast.clone()
            cand.distinct = False
            total_evals += 1
            if reproduces_sql(cand.to_sql()):
                ast = cand
                changed = True

        # 7. Shrink SELECT projections (keep at least 1 projection)
        if len(ast.select_items) > 1:
            def _test_select(items: list[str]) -> bool:
                c = ast.clone()
                c.select_items = items
                return reproduces_sql(c.to_sql())

            min_sel, ev = ddmin(ast.select_items, _test_select, min_size=1)
            total_evals += ev
            if len(min_sel) < len(ast.select_items):
                ast.select_items = min_sel
                changed = True

        if ast.to_sql() == before_sql:
            break

    return ast.to_sql(), total_evals


# ---------------------------------------------------------------------------
# Table Snapshot, Row Minimization & Self-Contained SQL Repro Emitter
# ---------------------------------------------------------------------------


@dataclass
class TableSnapshot:
    table_name: str
    columns: tuple[tuple[str, str], ...]
    rows: list[tuple[Any, ...]]

    def with_rows(self, rows: Sequence[tuple[Any, ...]]) -> "TableSnapshot":
        return TableSnapshot(
            table_name=self.table_name,
            columns=self.columns,
            rows=list(rows),
        )


def format_sql_literal(value: Any) -> str:
    """Format a Python scalar into an exact DuckDB SQL literal."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "CAST('NaN' AS DOUBLE)"
        if math.isinf(value):
            return "CAST('inf' AS DOUBLE)" if value > 0 else "CAST('-inf' AS DOUBLE)"
        return repr(value)
    if isinstance(value, decimal.Decimal):
        if value.is_nan():
            return "CAST('NaN' AS DOUBLE)"
        if value.is_infinite():
            return "CAST('inf' AS DOUBLE)" if value > 0 else "CAST('-inf' AS DOUBLE)"
        return str(value)
    if isinstance(value, datetime.datetime):
        return f"TIMESTAMP '{value.isoformat(sep=' ')}'"
    if isinstance(value, datetime.date):
        return f"DATE '{value.isoformat()}'"
    if isinstance(value, (bytes, bytearray, memoryview)):
        decoded = bytes(value).decode("utf-8", errors="replace").replace("'", "''")
        return f"'{decoded}'"
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def render_repro_sql(
    snapshot: TableSnapshot,
    sql: str,
    *,
    seed: int | str = 0,
    original_row_count: int | None = None,
    original_sql_len: int | None = None,
) -> str:
    """Render a self-contained reproducible SQL script (CREATE TABLE + INSERT + SELECT)."""
    lines: list[str] = [
        f"-- Minimized SQL reproduction (seed={seed})",
    ]
    if original_row_count is not None:
        lines.append(f"-- Table rows: {original_row_count} -> {len(snapshot.rows)}")
    if original_sql_len is not None:
        lines.append(f"-- SQL length: {original_sql_len} -> {len(sql)} chars")

    col_defs = ",\n    ".join(f"{name} {dtype}" for name, dtype in snapshot.columns)
    lines.append(f"DROP TABLE IF EXISTS {snapshot.table_name};")
    lines.append(f"CREATE TABLE {snapshot.table_name} (\n    {col_defs}\n);")

    if snapshot.rows:
        tuple_lines = [
            "    (" + ", ".join(format_sql_literal(v) for v in row) + ")"
            for row in snapshot.rows
        ]
        lines.append(
            f"INSERT INTO {snapshot.table_name} VALUES\n" + ",\n".join(tuple_lines) + ";"
        )

    cleaned_sql = sql.strip().rstrip(";")
    lines.append(f"{cleaned_sql};")
    return "\n".join(lines) + "\n"


def extract_table_snapshot(
    db_path: str | os.PathLike[str], table_name: str
) -> TableSnapshot:
    """Extract schema and rows of ``table_name`` from a DuckDB database file."""
    con = duckdb.connect(
        os.fspath(db_path),
        read_only=(os.fspath(db_path) != ":memory:"),
        config={"threads": "4"},
    )
    try:
        desc = con.execute(f"DESCRIBE {table_name}").fetchall()
        columns = tuple((str(row[0]), str(row[1])) for row in desc)
        rows = con.execute(f"SELECT * FROM {table_name}").fetchall()
    finally:
        con.close()
    return TableSnapshot(table_name=table_name, columns=columns, rows=rows)


def materialize_table_snapshot(
    db_path: str | os.PathLike[str], snapshot: TableSnapshot
) -> Path:
    """Write ``snapshot`` into a checkpointed DuckDB database file."""
    dest = Path(db_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(os.fspath(dest), config={"threads": "4"})
    try:
        col_defs = ", ".join(f"{name} {dtype}" for name, dtype in snapshot.columns)
        con.execute(f"DROP TABLE IF EXISTS {snapshot.table_name}")
        con.execute(f"CREATE TABLE {snapshot.table_name} ({col_defs})")
        if snapshot.rows:
            batch_size = 500
            for start in range(0, len(snapshot.rows), batch_size):
                batch = snapshot.rows[start : start + batch_size]
                values_sql = ", ".join(
                    "(" + ", ".join(format_sql_literal(v) for v in row) + ")"
                    for row in batch
                )
                con.execute(f"INSERT INTO {snapshot.table_name} VALUES {values_sql}")
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return dest


def minimize_table_rows(
    snapshot: TableSnapshot,
    sql: str,
    reproduces_fn: Callable[[str, TableSnapshot], bool],
    *,
    min_rows: int = 0,
) -> tuple[TableSnapshot, int]:
    """Shrink ``snapshot.rows`` via ``ddmin`` while preserving failure reproduction."""
    minimal_rows, evals = ddmin(
        snapshot.rows,
        lambda sub_rows: reproduces_fn(sql, snapshot.with_rows(sub_rows)),
        min_size=min_rows,
    )
    return snapshot.with_rows(minimal_rows), evals


@dataclass
class MinimizationResult:
    seed: int | str
    original_sql: str
    minimal_sql: str
    original_row_count: int
    minimal_row_count: int
    minimal_rows: list[tuple[Any, ...]]
    row_evals: int
    sql_evals: int
    repro_sql: str
    repro_path: str | None = None
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def minimize_failing_case(
    sql: str,
    snapshot: TableSnapshot,
    reproduces_fn: Callable[[str, TableSnapshot], bool],
    *,
    seed: int | str = 0,
    output_dir: str | os.PathLike[str] | None = None,
    min_rows: int = 0,
) -> MinimizationResult:
    """Minimize both table rows and SQL AST clauses and emit ``repro_<seed>.sql``."""
    t_start = time.perf_counter()
    original_sql = sql.strip().rstrip(";")
    original_row_count = len(snapshot.rows)

    if not reproduces_fn(original_sql, snapshot):
        raise ValueError("Initial failing case did not reproduce under reproduces_fn")

    # Pass 1: Shrink table rows first (O(log N) reduction accelerates SQL AST shrinking).
    cur_snap, row_evals_1 = minimize_table_rows(
        snapshot, original_sql, reproduces_fn, min_rows=min_rows
    )

    # Pass 2: Shrink SQL AST clauses against the minimal row set.
    cur_sql, sql_evals = minimize_sql_query(
        original_sql, lambda cand_sql: reproduces_fn(cand_sql, cur_snap)
    )

    # Pass 3: Re-shrink rows if simplified SQL requires even fewer rows.
    cur_snap, row_evals_2 = minimize_table_rows(
        cur_snap, cur_sql, reproduces_fn, min_rows=min_rows
    )

    # Pass 4: Final SQL cleanup if Pass 3 removed additional rows.
    final_sql, sql_evals_2 = minimize_sql_query(
        cur_sql, lambda cand_sql: reproduces_fn(cand_sql, cur_snap)
    )

    repro_sql = render_repro_sql(
        cur_snap,
        final_sql,
        seed=seed,
        original_row_count=original_row_count,
        original_sql_len=len(original_sql),
    )

    repro_path_str: str | None = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        repro_file = out_dir / f"repro_{seed}.sql"
        repro_file.write_text(repro_sql, encoding="utf-8")
        repro_path_str = str(repro_file)

    return MinimizationResult(
        seed=seed,
        original_sql=original_sql,
        minimal_sql=final_sql,
        original_row_count=original_row_count,
        minimal_row_count=len(cur_snap.rows),
        minimal_rows=list(cur_snap.rows),
        row_evals=row_evals_1 + row_evals_2,
        sql_evals=sql_evals + sql_evals_2,
        repro_sql=repro_sql,
        repro_path=repro_path_str,
        elapsed_s=time.perf_counter() - t_start,
    )


def make_differential_reproducer(
    *,
    mode: str = "auto",
    device: str | None = None,
    cpu_threads: int = DEFAULT_CPU_THREADS,
) -> Callable[[str, TableSnapshot], bool]:
    """Create a real engine differential reproducer comparing DuckDB Oracle vs TenzzaDB."""
    target_device = resolve_device(device)

    def _reproduces(cand_sql: str, cand_snap: TableSnapshot) -> bool:
        with tempfile.TemporaryDirectory(prefix="tenzza_ddmin_") as td:
            db_path = Path(td) / "cand.duckdb"
            materialize_table_snapshot(db_path, cand_snap)
            try:
                with tenzza.connect(
                    db_path,
                    mode="duckdb",
                    device="cpu",
                    read_only=True,
                    cpu_threads=cpu_threads,
                ) as ref_conn:
                    ref_rows = ref_conn.execute(cand_sql).fetchall()
            except Exception:
                # Candidate SQL is invalid in DuckDB itself (e.g. stripped a needed GROUP BY col).
                return False

            try:
                with tenzza.connect(
                    db_path,
                    mode=mode,
                    device=target_device,
                    read_only=True,
                    cpu_threads=cpu_threads,
                ) as cand_conn:
                    cand_rows = cand_conn.execute(cand_sql).fetchall()
            except Exception:
                # Engine crashed / raised unexpected error on valid DuckDB SQL -> reproduces!
                return True

            ok, _reason = compare_query_results(cand_rows, ref_rows, cand_sql, db_path=db_path)
            return not ok

    return _reproduces
