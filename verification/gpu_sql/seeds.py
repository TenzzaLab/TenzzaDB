# SPDX-License-Identifier: Apache-2.0
"""Read-only, provenance-preserving inputs for SQLGlot mutations.

Only the SQLGlot-rendered, revalidated SELECT reaches DuckDB. SQLLogicTest
setup, directives, answers and client commands are never executed.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice, zip_longest
from pathlib import Path
import re

import duckdb

from .open_source import _library


@dataclass(frozen=True)
class Seed:
    sql: str
    original_sql: str
    source: str
    kind: str
    line: int
    license: str
    notice: str = ""
    parent_mutation: dict | None = None

    @property
    def source_sha(self) -> str:
        return sha256(self.original_sql.encode()).hexdigest()


_TABLES = frozenset(("src", "dim", "aux", "op_types"))
_NODES = frozenset("""
    select from table tablealias identifier column alias star where group having order ordered
    join with cte subquery values tuple distinct limit offset qualify window windowspec
    union except intersect paren case if coalesce nullif null boolean literal datatype datatypeparam
    cast trycast is between in not and or eq neq gt gte lt lte nullsafeeq nullsafeneq
    add sub neg mul div intdiv mod bitwiseand bitwiseor bitwisexor
    sum count min max avg median stddevpop stddevsamp variancepop variance
    bitwiseandagg bitwiseoragg bitwisexoragg logicaland logicalor filter
    abs ceil floor round sign greatest least length lower upper trim substring left right
    concat dpipe replace startswith endswith contains like ilike
    extract timestamptrunc datetrunc year month day var
    rownumber rank denserank lag lead anonymous
""".split())
_TYPES = frozenset("""
    BOOLEAN TINYINT SMALLINT INT BIGINT INT128 UTINYINT USMALLINT UINT UBIGINT
    UINT128 DECIMAL FLOAT DOUBLE VARCHAR TEXT DATE TIME TIMESTAMP TIMESTAMP_S
    TIMESTAMP_MS TIMESTAMP_NS BINARY VARBINARY UUID
""".split())
_UNITS = frozenset("YEAR QUARTER MONTH WEEK DAY HOUR MINUTE SECOND EPOCH DOW DOY".split())
_ANONYMOUS = frozenset(("strlen", "octet_length", "isfinite", "isinf", "isnan", "bit_count"))
_BIND_ERRORS = (duckdb.BinderException, duckdb.ParserException, duckdb.CatalogException,
                duckdb.ConversionException, duckdb.OutOfRangeException, duckdb.InvalidInputException,
                duckdb.NotImplementedException, duckdb.TypeMismatchException)
_MAX_SQL = 8192
# DuckDB's vendored LICENSE travels with any extracted upstream text, even if
# an exported run is moved outside the checkout. No .test file is vendored here.
_DUCKDB_NOTICE = """Copyright 2018-2025 Stichting DuckDB Foundation

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""


def _registered(con) -> frozenset[str]:
    if con is None:
        return _TABLES
    names = con.execute("""
        SELECT lower(table_name) FROM duckdb_tables()
         WHERE database_name=current_database() AND schema_name='main' AND NOT internal
        EXCEPT SELECT lower(view_name) FROM duckdb_views() WHERE NOT internal
    """).fetchall()
    return _TABLES.intersection(r[0] for r in names)


def _total_order(select, order) -> bool:
    """A bare, unshadowed row identifier is unique on a single fixture scan."""
    e = _library().exp
    source = select.args.get("from_")
    if not order or not source or not isinstance(source.this, e.Table):
        return False
    if source.this.name.lower() not in _TABLES or select.args.get("joins") or select.args.get("group"):
        return False
    # Table column lists and star rewrites can rebind rid to a non-unique
    # expression even when ORDER BY names a column that looks like the key.
    if source.this.alias_column_names or any(
        star.args.get("replace") or star.args.get("rename")
        for p in select.expressions for star in p.find_all(e.Star)
    ):
        return False
    if any(p.alias.lower() == "rid" and not (isinstance(p.this, e.Column)
           and p.this.name.lower() == "rid") for p in select.expressions):
        return False
    for key in order.expressions:
        term = key.this
        if isinstance(term, e.Literal) and term.is_int and order.parent is select:
            i = int(term.this) - 1
            if 0 <= i < len(select.expressions) and not any(p.is_star for p in select.expressions):
                term = select.expressions[i].unalias()
        if isinstance(term, e.Column) and term.name.lower() == "rid":
            return True
    return False


def _check_join(node, e):
    # Bound the second input even for user seeds. Nested Cartesian products
    # and self-joins of the large table are outside this generator.
    right = node.this
    small_values = isinstance(right, e.Values) and 0 < len(right.expressions) <= 64
    base = right
    if isinstance(right, e.Subquery) and isinstance(right.this, e.Select):
        # A filtered/projected small table stays bounded. In particular, this
        # admits the fixture's fixed joins without admitting derived cross joins.
        scan = right.this
        source = scan.args.get("from_")
        if source and not scan.args.get("joins") and not scan.args.get("group"):
            base = source.this
    if not small_values and (not isinstance(base, e.Table) or base.name.lower() not in {"dim", "aux"}):
        raise ValueError("join requires a small fixture on the right")
    if node.side not in ("", "LEFT", "RIGHT", "FULL") or node.kind not in ("", "INNER", "SEMI", "ANTI"):
        raise ValueError("unsupported join kind")
    if node.args.get("using"):
        return
    def keyed(term):
        if isinstance(term, e.And):
            return keyed(term.this) or keyed(term.expression)
        if isinstance(term, e.Paren):
            return keyed(term.this)
        if not isinstance(term, (e.EQ, e.NullSafeEQ)):
            return False
        lhs = {c.table.lower() for c in term.this.find_all(e.Column)}
        rhs = {c.table.lower() for c in term.expression.find_all(e.Column)}
        if small_values and lhs == rhs == {""}:
            return True
        alias = right.alias_or_name.lower()
        return bool(lhs and rhs and ((alias in lhs) != (alias in rhs)))

    if not keyed(node.args.get("on")):
        raise ValueError("join requires an equality key on the right input")


def _parse(sql: str, tables: frozenset[str]):
    """Positive grammar. Reject unknown syntax before rendering or binding it."""
    sg = _library()
    from sqlglot.optimizer.scope import Scope, traverse_scope

    e = sg.exp
    if not isinstance(sql, str) or not sql or len(sql) > _MAX_SQL:
        raise ValueError("expected a bounded SQL string")
    sql = sql.strip().removesuffix(";").rstrip()
    if any(x in sql for x in (";", "--", "/*", "*/", "\0")):
        raise ValueError("comments or multiple statements are not seeds")
    parsed = sg.parse(sql, read="duckdb", error_level=sg.ErrorLevel.RAISE)
    if len(parsed) != 1 or not isinstance(parsed[0], e.Select):
        raise ValueError("expected one SELECT or WITH ... SELECT")
    tree = parsed[0]
    joins = 0
    for i, n in enumerate(tree.walk()):
        if i >= 512 or n.depth > 50 or n.key not in _NODES or n.comments:
            raise ValueError(f"outside the bounded SQL grammar: {n.key}")
        if isinstance(n, e.Identifier) and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", n.name):
            raise ValueError("invalid fixture identifier")
        if isinstance(n, e.Table) and (not isinstance(n.this, e.Identifier) or n.db or n.catalog):
            raise ValueError("only unqualified fixture relations are allowed")
        if isinstance(n, e.Column) and (n.db or n.catalog):
            raise ValueError("qualified database reference")
        if isinstance(n, e.Anonymous) and n.name.lower() not in _ANONYMOUS:
            raise ValueError("unapproved function")
        if isinstance(n, e.Replace):
            # Bound amplification independently of input cardinality.
            old, new = n.args.get("expression"), n.args.get("replacement")
            if not (isinstance(old, e.Literal) and isinstance(new, e.Literal) and
                    old.is_string and new.is_string and len(new.this) <= len(old.this)):
                raise ValueError("only non-expanding literal replacements are supported")
        if isinstance(n, e.Var) and n.name.upper() not in _UNITS:
            raise ValueError("unapproved temporal unit")
        if isinstance(n, e.DataType) and n.this.value not in _TYPES:
            raise ValueError("unapproved cast target")
        if isinstance(n, e.Literal) and len(n.this) > (512 if n.is_string else 64):
            raise ValueError("oversized literal")
        if isinstance(n, e.With) and (n.args.get("recursive") or len(n.expressions) > 4):
            raise ValueError("recursive or oversized CTE")
        if isinstance(n, e.CTE) and n.alias.lower() in _TABLES:
            raise ValueError("CTEs must not shadow fixture tables")
        if isinstance(n, e.Distinct) and n.args.get("on"):
            outer = n.find_ancestor(e.Select)
            if not outer or not _total_order(outer, outer.args.get("order")):
                raise ValueError("DISTINCT ON requires a total order")
        if isinstance(n, e.Join):
            joins += 1
            if joins > 1:
                raise ValueError("multiple join fanout is not bounded")
            _check_join(n, e)
        if isinstance(n, (e.Limit, e.Offset)):
            size = n.expression
            if (not isinstance(size, e.Literal) or size.is_string or not size.this.isdecimal()
                    or int(size.this) > 4096 or not isinstance(n.parent, e.Select)
                    or not _total_order(n.parent, n.parent.args.get("order"))):
                raise ValueError("LIMIT/OFFSET requires a bounded count and total order")
        if isinstance(n, e.Window):
            outer = n.find_ancestor(e.Select)
            if not outer or not _total_order(outer, n.args.get("order")):
                raise ValueError("window must include a unique ordering key")
    # Resolve CTEs by lexical scope; a CTE name elsewhere in the query does
    # not authorize a physical table of the same name.
    checked = set()
    for scope in traverse_scope(tree):
        for table in scope.tables:
            source = scope.sources.get(table.alias_or_name)
            if table.name.lower() not in tables and not (
                isinstance(source, Scope) and table.name in scope.cte_sources
            ):
                raise ValueError("unregistered fixture relation")
            checked.add(id(table))
    if any(id(table) not in checked for table in tree.find_all(e.Table)):
        raise ValueError("unresolved relation")
    return tree


def _validate(sql, con, tables):
    sg = _library()
    try:
        tree = _parse(sql, tables)
        canonical = tree.sql(dialect="duckdb", unsupported_level=sg.ErrorLevel.RAISE)
        tree = _parse(canonical, tables)
        if con is not None:
            statements = con.extract_statements(canonical)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise ValueError("DuckDB did not parse a single SELECT")
            con.execute("DESCRIBE " + canonical).fetchall()
        return tree, canonical
    except (sg.errors.SqlglotError, RecursionError, *_BIND_ERRORS) as exc:
        raise ValueError(f"unusable SQL seed ({type(exc).__name__})") from exc


def validate_sql(sql: str, con=None) -> str:
    """Return canonical SQL after checking the input and the rendered AST."""
    return _validate(sql, con, _registered(con))[1]


def _slt_queries(path):
    """Extract query blocks only, never the statements that prepared a test."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
        return
    lines = path.read_text(encoding="utf8", errors="replace").splitlines()
    i = 0
    while i < len(lines):
        header = lines[i].strip()
        i += 1
        if not re.fullmatch(r"query\s+[IRT]+(?:\s+.*)?", header):
            continue
        start = i
        while i < len(lines) and lines[i].strip() not in ("", "----"):
            i += 1
        if i < len(lines) and lines[i].strip() == "----":
            text = "\n".join(lines[start:i]).strip()
            if re.match(r"(?i)^(select|with)\b", text):
                yield start + 1, text
        while i < len(lines) and lines[i].strip():
            i += 1


def _duckdb_dir(override):
    if override is not None:
        root = Path(override)
        if not root.is_dir():
            raise ValueError("DuckDB SQLLogicTest directory does not exist")
        return root.resolve()
    for repo in (Path(__file__).resolve().parents[2], Path.cwd()):
        root = repo / "third_party" / "duckdb" / "test" / "sql"
        if root.is_dir():
            return root.resolve()
    return None


def _history():
    # The project's public, portable regression and operator cases already
    # encode the fixture schema, including guarded casts and repeated bindings.
    from . import aggregates, expressions, joins, metamorphic, pipelines, windows
    regressions = Path(__file__).resolve().parents[1] / "variant_oracle_matrix" / "regressions"
    if regressions.is_dir():
        for path in sorted(regressions.glob("repro_*.sql"))[:64]:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_SQL:
                continue
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            start = 0
            while start < len(lines) and (not lines[start].strip() or lines[start].lstrip().startswith("--")):
                start += 1
            yield "verification/variant_oracle_matrix/regressions/" + path.name, start + 1, "\n".join(lines[start:])
    for module in (expressions, joins, aggregates, windows, metamorphic, pipelines):
        for case in module.fixed():
            if case.error is None and case.strict and len(case.sql) <= 1800:
                yield f"{module.__name__.split('.')[-1]}.fixed.{case.name}", 1, case.sql


def load_seeds(con, *, seed_dir=None, corpus=(), duckdb_test_dir=None) -> list[Seed]:
    """Load trusted .sql files, previous runs, public regressions and local DuckDB tests.

    A user file must contain exactly one accepted query. Other corpora may
    include unsupported features; ignore those records without executing them.
    """
    tables = _registered(con)
    seeds = []
    seen = set()

    def add(raw, source, kind, line, license_id, notice="", parent=None):
        try:
            _, sql = _validate(raw, con, tables)
        except ValueError as exc:
            if kind == "user":
                raise ValueError(f"invalid trusted seed file {source}: {exc}") from exc
            return False
        if sql in seen:
            return False
        seen.add(sql)
        seeds.append(Seed(sql, raw, source, kind, line, license_id, notice, parent))
        return True

    if seed_dir is not None:
        folder = Path(seed_dir)
        if not folder.is_dir():
            raise ValueError("seed_dir must be a directory of single-query .sql files")
        files = sorted(folder.glob("*.sql"))
        if not files:
            raise ValueError("seed_dir contains no .sql files")
        for path in files:
            if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(folder.resolve())
                    or path.stat().st_size > 4 * _MAX_SQL):
                raise ValueError(f"invalid seed file {path.name}")
            add(path.read_text(encoding="utf-8-sig"), path.name, "user", 1, "user-provided")
    for index, item in enumerate(corpus):
        entry = item if isinstance(item, dict) else {"sql": item}
        if not entry.get("error"):
            parent = deepcopy(entry.get("mutation"))
            if parent is not None and not isinstance(parent, dict):
                raise ValueError("feedback mutation metadata must be an object")
            add(entry.get("sql"), str(entry.get("id") or entry.get("parent_id") or index), "feedback", 1,
                (parent or {}).get("license", "local-corpus"), (parent or {}).get("notice", ""), parent)
    for name, line, sql in _history():
        add(sql, name, "history", line, "Apache-2.0")

    root = _duckdb_dir(duckdb_test_dir)
    if root is not None:
        # Sample several SQLLogicTest families rather than reading every file.
        accepted = attempts = 0
        families = ("function/numeric", "function/string", "function/date", "projection",
                    "aggregate", "cast", "select", "filter", "join")
        folders = [root / name for name in families if (root / name).is_dir()]
        folders = folders or [root]
        # Include actual relational SELECTs over VALUES as well as scalar tests.
        # A version without these files can still contribute other query blocks.
        examples = [root / p for p in ("projection/test_value_list.test",
                    "join/inner/test_join.test", "aggregate/aggregates/test_stddev.test")]
        lists = [examples] + [sorted(p.rglob("*.test"))[:32] for p in folders]
        for batch in zip_longest(*lists):
            for path in batch:
                if not path or path.is_symlink() or not path.resolve().is_relative_to(root):
                    continue
                items = _slt_queries(path)
                if path in examples:
                    items = (v for v in items if re.search(r"(?i)\bvalues\s*\(", v[1]))
                for line, sql in islice(items, 3):
                    origin = "third_party/duckdb/test/sql/" + path.relative_to(root).as_posix()
                    attempts += 1
                    accepted += int(add(sql, origin, "duckdb", line, "MIT", _DUCKDB_NOTICE))
                    if accepted >= 48 or attempts >= 256:
                        return seeds
    return seeds
