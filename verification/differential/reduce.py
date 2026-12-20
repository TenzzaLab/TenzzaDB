# SPDX-License-Identifier: Apache-2.0
"""Bounded reduction of a generated, checkpointed DuckDB differential case.

The caller owns native execution. It must compute fresh reference results for
each candidate and return the same record shape as the original worker. The
database, SQL and evidence in the output directory form the replay bundle.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import duckdb

from .compare import compare, digest
from .oracle import answer, one_select


_INVALID = {"BinderException", "ParserException", "CatalogException", "SyntaxException",
            "Binder Error", "Parser Error", "Catalog Error", "Syntax Error"}
_NON_FAILURE = {"PASS", "BOUNDARY_REJECT", "EXPECTED_ERROR", "AUTO_FALLBACK",
                "NO_REFERENCE", "NOT_RUN", "OK"}


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=str) + "\n", encoding="utf8")


def _sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def _name(value):
    return '"' + value.replace('"', '""') + '"'


def _string(value):
    return "'" + value.replace("'", "''") + "'"


def _signature(r):
    """Freeze categories, not noisy counts, elapsed time or result hashes."""
    sig = {k: r[k] for k in ("result", "route", "variant", "engine", "tier", "operator_family",
                             "layout", "storage_backend", "support_code", "failure_kind",
                             "signal", "exit_code", "spill", "multi_batch") if k in r}
    for k in ("native", "fallback", "children", "rg_fallback", "evictions", "spill_bytes",
              "spilled_bytes", "spill_count", "hash_resize", "hash_table_resizes", "count"):
        if k in r:
            sig[k] = bool(r[k])
    for k in ("batches", "batch_count", "output_batches", "partitions", "stream_count", "concurrent_queries"):
        if k in r:
            sig[k] = min(2, int(r[k] or 0))
    if "host_rows" in r:
        host = r["host_rows"] or {}
        sig["host_rows"] = sorted(k for k, v in host.items() if v) if isinstance(host, dict) else bool(host)
    status = r.get("status")
    if isinstance(status, dict):
        for key in ("requested_mode", "operator_family", "support_code", "expression_fusion_selected",
                    "stage_scan_cache_hit", "joined_result_cache_hit", "aggregate_batch_cache_hit"):
            if key in status:
                sig["status." + key] = status[key]
    if r.get("result") == "ERROR" or r.get("error"):
        error = r.get("error") or r.get("error_class") or r.get("observed") or r.get("message")
        if isinstance(error, dict):
            error = error.get("type") or error.get("name")
        sig["error"] = str(error or "").split(":", 1)[0]
    if r.get("result") == "MISMATCH" and r.get("difference"):
        reason = r["difference"]
        if reason.startswith("Return types"):
            sig["difference"] = "types"
        elif reason.startswith("Expected ") and "rows" in reason:
            sig["difference"] = "cardinality"
        elif reason.startswith(("Row ", "Missing row")):
            sig["difference"] = "values"
        elif reason.startswith(("Different ordering", "Peer group", "Different peer")):
            sig["difference"] = "ordered_peers"
    return sig


def _reproduces(target, record):
    actual = _signature(record)
    if actual.get("error") in _INVALID or actual.get("result") in _NON_FAILURE:
        return False
    if actual.get("result") == "ERROR" and not actual.get("error"):
        return False
    return bool(target.get("result")) and all(k in actual and actual[k] == v for k, v in target.items())


def _read(path):
    con = duckdb.connect(str(path), read_only=True, config={"threads": "4",
                         "autoload_known_extensions": "false", "autoinstall_known_extensions": "false"})
    con.execute("SET TimeZone='UTC'")
    con.execute("SET enable_external_access=false")
    return con


def _truth(con, case):
    def run(sql):
        one_select(con, sql)
        result = answer(con, sql)
        error = result.get("error")
        if error in _INVALID or error != case.get("error"):
            raise ValueError(f"invalid candidate reference: {error} {result.get('message', '')}")
        return result

    result = run(case["sql"])
    if case.get("family") == "numeric":
        # This oracle decodes typed input literals stored in the original SQL.
        from .numeric import check_numeric
        issue = check_numeric(case, result)
        if issue:
            raise ValueError("high-precision reference disagrees: " + issue)
    if type(case.get("ordered", False)) is not bool:
        digest(result, case["ordered"])  # Validate retained peer-key indices before invoking the worker.
    if case.get("reference"):
        independent = run(case["reference"])
        if compare(independent, result, case.get("ordered", False)):
            raise ValueError("independent references disagree")
        result = independent
    return result


@dataclass(frozen=True)
class _Column:
    name: str
    dtype: str
    required: bool
    zero: bool = False


@dataclass(frozen=True)
class _Table:
    columns: tuple[_Column, ...]
    # Half-open ranges in the immutable source's physical order.
    ranges: tuple[tuple[int, int], ...]

    @property
    def n(self):
        return sum(b - a for a, b in self.ranges)


def _schema(con):
    result = {}
    tables = con.execute("""SELECT table_name FROM information_schema.tables
        WHERE table_schema='main' AND table_type='BASE TABLE' ORDER BY table_name""").fetchall()
    for (name,) in tables:
        cols = con.execute("""SELECT column_name, data_type, is_nullable='NO'
            FROM information_schema.columns WHERE table_schema='main' AND table_name=?
            ORDER BY ordinal_position""", [name]).fetchall()
        n = con.execute(f"SELECT count(*) FROM main.{_name(name)}").fetchone()[0]
        result[name] = _Table(tuple(_Column(*c) for c in cols), ((0, n),) if n else ())
    return result


def _shape(tables):
    return {name: {"rows": t.n, "columns": {c.name: c.dtype for c in t.columns},
                   "zeroed": [c.name for c in t.columns if c.zero]} for name, t in tables.items()}


def _ddl(name, table):
    cols = ", ".join(f"{_name(c.name)} {c.dtype}" + (" NOT NULL" if c.required else "")
                     for c in table.columns)
    return f"CREATE TABLE {_name(name)} ({cols})"


def _materialize(original, tables, target):
    """Keep 128-bit, nested, binary, timezone and interval values inside DuckDB."""
    with duckdb.connect(str(target), config={"threads": "1", "autoinstall_known_extensions": "false",
                                           "autoload_known_extensions": "false"}) as con:
        con.execute(f"ATTACH {_string(str(original))} AS reduced_input (READ_ONLY)")
        con.execute("SET preserve_insertion_order=true")
        for name, table in tables.items():
            con.execute(_ddl(name, table))
            if not table.n:
                continue
            # All expressions and identifiers derive from local generated table metadata.
            cols = ", ".join(
                f"CASE WHEN {_name(c.name)} IS NULL THEN NULL ELSE 0 END" if c.zero else _name(c.name)
                for c in table.columns)
            source = "reduced_input.main." + _name(name)
            if len(table.ranges) == 1:
                a, b = table.ranges[0]
                select = f"SELECT {cols} FROM {source} LIMIT {b-a} OFFSET {a}"
            else:
                pos = "__reduction_ordinal"
                while any(c.name.casefold() == pos for c in table.columns):
                    pos += "_"
                selected = " OR ".join(f"{pos} BETWEEN {a+1} AND {b}" for a, b in table.ranges)
                select = (f"SELECT {cols} FROM (SELECT *,row_number() OVER () AS {pos} FROM {source}) q "
                          f"WHERE {selected} ORDER BY {pos}")
            con.execute(f"INSERT INTO {_name(name)} " + select)
        con.execute("CHECKPOINT")


def _tiles(table):
    # A Python list of a hundred million row IDs would defeat reduction.
    width = max(1, (table.n + 31) // 32)
    return [(i, min(i + width, b)) for a, b in table.ranges for i in range(a, b, width)]


def _coalesce(ranges):
    merged = []
    for a, b in ranges:
        if merged and merged[-1][1] == a:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return tuple(merged)


def _rewrites(sql, sqlglot):
    """Simplify actual DuckDB-dialect trees, including CTEs and nested SELECTs."""
    e = sqlglot.exp
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except sqlglot.errors.ParseError:
        return
    if not isinstance(tree, e.Query):
        return
    for i, node in enumerate(tree.walk()):
        edits = []
        if isinstance(node, e.Select):
            if isinstance(node.args.get("from_"), e.From) and not node.args.get("order"):
                source = node.args["from_"].this
                if isinstance(source, e.Subquery) and not node.args.get("limit"):
                    edits.append(("replace", source.this))
            if len(node.expressions) > 1:
                # Keep positional group keys in place. Trying only singleton
                # projections misses faults requiring both the key and an aggregate.
                fields = node.expressions
                group = node.args.get("group")
                positions = [int(x.this) for x in (group.expressions if group else ())
                             if isinstance(x, e.Literal) and x.is_int]
                prefix = max(positions, default=0)
                if 0 < prefix < len(fields) - 1:
                    edits.extend(("expressions", fields[:prefix] + [field]) for field in fields[prefix:])
                edits.extend(("expressions", fields[:j] + fields[j+1:])
                             for j in range(len(fields)-1, prefix-1, -1))
                edits.extend(("expressions", [item]) for item in node.expressions)
            for key in ("where", "having", "qualify", "distinct", "offset", "limit", "group"):
                if node.args.get(key):
                    edits.append((key, None))
            for j in range(len(node.args.get("joins") or [])):
                joins = node.args["joins"]
                edits.append(("joins", joins[:j] + joins[j+1:]))
        elif isinstance(node, e.With):
            for j in range(len(node.expressions)):
                edits.append(("expressions", node.expressions[:j] + node.expressions[j+1:]))
        elif isinstance(node, (e.And, e.Or, e.Add, e.Sub, e.Mul, e.Div, e.Union)):
            edits = [("replace", node.this), ("replace", node.expression)]
        elif isinstance(node, (e.Cast, e.Paren, e.Abs, e.Coalesce)):
            edits = [("replace", node.this)]
        elif isinstance(node, e.Literal) and node.is_int and node.this not in ("0", "1"):
            edits = [("replace", e.Literal.number(0)), ("replace", e.Literal.number(1))]
        for key, value in edits:
            copy = tree.copy()
            branch = next(x for j, x in enumerate(copy.walk()) if i == j)
            if key == "replace":
                if branch.parent is None:
                    copy = value.copy()
                else:
                    branch.replace(value.copy())
            elif isinstance(value, list):
                if not value and isinstance(branch, e.With):
                    branch.pop()
                else:
                    branch.set(key, [v.copy() for v in value])
            else:
                branch.set(key, value)
            yield copy.sql(dialect="duckdb")


class _Limit(Exception):
    pass


class _Search:
    def __init__(self, case, db, cfg, record, out, evaluate, budget):
        self.case, self.cfg, self.target = dict(case), dict(cfg), _signature(record)
        self.source, self.out, self.evaluate, self.budget = db, out, evaluate, budget
        self.db = db
        self.trials = []
        self.changes = []
        self.record, self.expected, self.tables = {}, None, {}
        self.ceiling = budget
        self.seen = set()

    def attempt(self, phase, *, case=None, cfg=None, tables=None):
        if len(self.trials) >= self.ceiling:
            raise _Limit
        c = self.case if case is None else case
        config = self.cfg if cfg is None else cfg
        event = {"phase": phase, "trial": len(self.trials)+1, "accepted": False}
        self.trials.append(event)
        with tempfile.TemporaryDirectory(dir=self.out, prefix="trial-") as temp:
            db = self.db if tables is None else Path(temp)/"input.db"
            try:
                if tables is not None:
                    _materialize(self.source, tables, db)
                with _read(db) as con:
                    expected = _truth(con, c)
            except (duckdb.Error, ValueError, OverflowError) as exc:
                event["invalid"] = str(exc)[:360]
                return False
            record = self.evaluate(deepcopy(c), db, deepcopy(config))
            event["signature"] = _signature(record)
            if phase in ("original", "verify"):
                self.record, self.expected = record, expected
            if not _reproduces(self.target, record):
                return False
            if phase == "original":
                # A caller may have only persisted a subset of path evidence.
                self.target.update(_signature(record))
            if tables is not None:
                db.replace(self.out/"fixture.db")
                self.db, self.tables = self.out/"fixture.db", tables
            self.case, self.cfg, self.record, self.expected = c, config, record, expected
            event["accepted"] = True
            if phase not in ("original", "verify"):
                self.changes.append(phase)
            return True

    def stage(self, fraction, fn):
        self.ceiling = min(self.budget - 1, len(self.trials) + max(1, int(self.budget * fraction)))
        try:
            fn()
        except _Limit:
            pass

    def configs(self):
        for key, minimum in (("threads", 1), ("cores", 1), ("budget", 256),
                             ("streams", 1), ("batch_size", 1)):
            if key == "budget" and "TENZZA_GPU_STORE_BUDGET_BYTES" in self.cfg.get("env", {}):
                # The selected physical profile overrides this setting in the worker.
                continue
            value = self.cfg.get(key)
            if type(value) is int and value > minimum:
                self.attempt("configuration", cfg={**self.cfg, key: minimum})

    def sql(self, sg, minimizer):
        # Positional peer keys cannot be remapped by the generic projection
        # minimizer. Numeric reference inputs are embedded in a typed VALUES AST.
        if self.case.get("family") == "numeric" or type(self.case.get("ordered", False)) is not bool:
            return
        ordered = self.case.get("ordered", False)
        start = minimizer.parse_select_ast(self.case["sql"])

        def test(text):
            text = text.strip().rstrip(";")
            current = self.case["sql"]
            if text in self.seen or not text:
                return False
            self.seen.add(text)
            if (len(duckdb.tokenize(text)), len(text)) >= (len(duckdb.tokenize(current)), len(current)):
                return False
            if ordered and start and start.order_by_items:
                parsed = minimizer.parse_select_ast(text)
                if not parsed or parsed.order_by_items != start.order_by_items:
                    return False
            elif (ordered and re.search(r"\border\s+by\b", current, re.I)
                  and not re.search(r"\border\s+by\b", text, re.I)):
                return False
            updated = dict(self.case, sql=text, sql_sha=hashlib.sha256(text.encode()).hexdigest())
            return self.attempt("sql", case=updated)

        if sg:
            while any(test(s) for s in _rewrites(self.case["sql"], sg)):
                pass
        elif start and start.group_by_items:
            # Give the default, dependency-free reducer the same opportunity
            # to keep a positional group key and a non-adjacent aggregate.
            prefix = max((int(g) for g in start.group_by_items if g.isdecimal()), default=0)
            if 0 < prefix < len(start.select_items) - 1:
                for field in start.select_items[prefix:]:
                    trial = start.clone()
                    trial.select_items = start.select_items[:prefix] + [field]
                    if test(trial.to_sql()):
                        break
        # Use the project's clause reducer for the remaining single-block SELECT.
        minimizer.minimize_sql_query(self.case["sql"], test)

    def prune(self):
        with _read(self.db) as con:
            queries = (self.case["sql"], self.case.get("reference"))
            names = {name.casefold() for s in queries if s for name in con.get_table_names(s)}
        keep = {k: t for k, t in self.tables.items() if k.casefold() in names}
        if len(keep) < len(self.tables):
            self.attempt("tables", tables=keep)
        words = set(re.findall(r"\w+", " ".join(s for s in queries if s).casefold()))
        slim = {}
        for name, table in self.tables.items():
            cols = tuple(c for c in table.columns if c.name.casefold() in words) or table.columns[:1]
            slim[name] = replace(table, columns=cols)
        if slim != self.tables:
            self.attempt("columns", tables=slim)

    def rows(self, minimizer):
        for name in sorted(self.tables, key=lambda k: -self.tables[k].n):
            while self.tables[name].n:
                table = self.tables[name]
                tiles = _tiles(table)

                def test(kept):
                    trial = replace(table, ranges=_coalesce(kept))
                    if trial.n >= self.tables[name].n:
                        return False
                    return self.attempt("rows", tables={**self.tables, name: trial})

                minimizer.ddmin(tiles, test)
                if self.tables[name].n >= table.n or len(tiles) == table.n:
                    break

    def columns(self, minimizer):
        for name, table in self.tables.items():
            def test(cols):
                if len(cols) >= len(self.tables[name].columns):
                    return False
                return self.attempt("columns", tables={**self.tables, name: replace(table, columns=tuple(cols))})

            minimizer.ddmin(table.columns, test, min_size=1)

    def values(self):
        for name, table in self.tables.items():
            for i in range(len(table.columns)):
                col = self.tables[name].columns[i]
                # Preserve the original order, identity and nullable pattern.
                if col.name.casefold() == "rid" or col.dtype not in ("BIGINT", "INTEGER", "SMALLINT", "TINYINT"):
                    continue
                for mode in ("values", "types"):
                    current = self.tables[name]
                    cols = list(current.columns)
                    if mode == "values":
                        if current.n == 0:
                            continue
                        cols[i] = replace(cols[i], zero=True)
                    else:
                        sizes = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT")
                        candidates = sizes[:sizes.index(cols[i].dtype)]
                        if not candidates:
                            continue
                        with _read(self.db) as con:
                            key = _name(col.name)
                            lo, hi = con.execute(f"SELECT min({key}), max({key}) FROM {_name(name)}").fetchone()
                        for dtype, bound in zip(candidates, (128, 32768, 2147483648)):
                            if lo is None or -bound <= lo <= hi < bound:
                                cols[i] = replace(cols[i], dtype=dtype)
                                break
                        else:
                            continue
                    self.attempt(mode, tables={**self.tables, name: replace(current, columns=tuple(cols))})


def _small_setup(con, tables):
    """Export portable DDL only when scalar values can be reconstructed exactly."""
    if sum(t.n for t in tables.values()) > 256 or sum(len(t.columns) for t in tables.values()) > 128:
        return None
    statements = []
    for name, table in tables.items():
        statements.append(_ddl(name, table))
        if not table.n:
            continue
        exprs = []
        for c in table.columns:
            if c.dtype.startswith(("STRUCT", "MAP", "UNION", "ENUM")) or "[" in c.dtype:
                return None
            if c.dtype in ("VARCHAR", "BLOB"):
                exprs.append(f"hex({_name(c.name)})")
            else:
                exprs.append(f"CAST({_name(c.name)} AS VARCHAR)")
        values = con.execute(f"SELECT {', '.join(exprs)} FROM {_name(name)}").fetchall()
        lines = []
        for row in values:
            literals = []
            for v, col in zip(row, table.columns):
                if v is None:
                    lit = "NULL"
                elif col.dtype == "BLOB":
                    lit = f"unhex({_string(v)})"
                elif col.dtype == "VARCHAR":
                    lit = f"decode(unhex({_string(v)}))"
                else:
                    lit = f"CAST({_string(v)} AS {col.dtype})"
                literals.append(lit)
            lines.append("(" + ", ".join(literals) + ")")
        statements.append(f"INSERT INTO {_name(name)} VALUES " + ",\n".join(lines))
    return statements if sum(map(len, statements)) <= 262144 else None


def _logic_test(setup, case, expected):
    rows = expected.get("rows", [])
    if ("error" in expected or len(rows) > 256 or not expected.get("types")
            or type(case.get("ordered", False)) is not bool):
        return None
    if any(t not in ("NUMBER", "STRING", "bool", "BOOLEAN") for t in expected["types"]):
        return None
    lines = []
    for row in rows:
        cells = []
        for v in row:
            if v is None:
                cells.append("NULL")
            elif type(v) is int:
                cells.append(str(v))
            elif type(v) is str and not re.search(r"[\x00-\x1f]|^NULL$|^\(|^#|^----", v) and v.strip() == v:
                cells.append(v or "(empty)")
            else:
                return None
        lines.append("\t".join(cells))
    mode = "nosort" if case.get("ordered") else "rowsort"
    if not case.get("ordered"):
        lines.sort()
    codes = "".join("I" if t == "NUMBER" else "T" for t in expected["types"])
    commands = "".join(f"statement ok\n{s};\n\n" for s in setup)
    sql = case["sql"].strip().rstrip(";")
    if "\n\n" in sql or "\n----" in sql:
        return None
    return (f"# name: regression.test\n# description: Reduced differential case\n"
            f"# group: [differential]\n\n{commands}query {codes} {mode}\n{sql}\n----\n"
            + "\n".join(lines) + "\n")


def _export(search, report):
    out, case, expected = search.out, search.case, search.expected
    fixture = out/"fixture.db"
    if not fixture.exists():
        shutil.copyfile(search.source, fixture)
    files = {"fixture": fixture.name}
    if expected is not None:
        query = case["sql"].strip().rstrip(";")
        (out/"query.sql").write_text(query + ";\n", encoding="utf8")
        _write(out/"expected.json", expected)
        files.update(query="query.sql", expected="expected.json")
        with _read(fixture) as con:
            try:
                report["cpu_plan"] = con.execute("EXPLAIN " + query).fetchone()[1]
                setup = _small_setup(con, search.tables)
                if setup is not None:
                    with duckdb.connect(":memory:", config={"threads": "4"}) as cpu:
                        cpu.execute("SET enable_external_access=false")
                        for statement in setup:
                            cpu.execute(statement)
                        if compare(expected, _truth(cpu, case), case.get("ordered", False)):
                            setup = None
            except (duckdb.Error, ValueError, OverflowError) as exc:
                report["text_export_reason"] = str(exc)[:360]
                setup = None
        if setup is not None:
            text = ";\n".join([*setup, query]) + ";\n"
            (out/"repro.sql").write_text(text, encoding="utf8")
            files["sql"] = "repro.sql"
            slt = _logic_test(setup, case, expected)
            if slt and report["reproduced"]:
                (out/"regression.test").write_text(slt, encoding="utf8")
                files["sqllogictest"] = "regression.test"
    report["sha256"] = {f: _sha(out/f) for f in files.values()}
    files["sidecar"] = "reduction.json"
    report["files"] = files
    _write(out/"reduction.json", report)
    return report


def reduce_failure(case: dict, database: Path, cfg: dict, original: dict, out: Path,
                   evaluate: Callable[[dict, Path, dict], dict], max_trials: int = 64) -> dict:
    """Reduce one failure with a strict upper bound on all attempted candidates.

    Invalid CPU references consume budget but never reach the native evaluator.
    The original fixture is opened read-only. The final database is authoritative
    for physical layout and non-scalar values; SQLLogicTest checks CPU semantics.
    """
    if type(max_trials) is not int or max_trials < 1:
        raise ValueError("max_trials must be positive")
    database = Path(database).resolve(strict=True)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use an empty reduction directory: {out}")
    from verification.plan_fuzz import minimizer
    try:
        import sqlglot
    except ModuleNotFoundError as exc:
        if exc.name != "sqlglot":
            raise
        sqlglot = None
    search = _Search(case, database, cfg, original, out, evaluate, max_trials)
    initial = search.attempt("original")
    with _read(database) as con:
        search.tables = _schema(con)
    before = _shape(search.tables)
    if not initial:
        state = "invalid_reference" if search.expected is None else "not_reproduced"
    else:
        search.stage(.12, search.configs)
        search.stage(.22, lambda: search.sql(sqlglot, minimizer))
        search.stage(.08, search.prune)
        search.stage(.45, lambda: search.rows(minimizer))
        search.stage(.10, lambda: search.columns(minimizer))
        search.stage(1, search.values)
        state = "reduced" if search.changes else "unchanged"
        if max_trials > 1:
            search.ceiling = max_trials
            if search.db == database:
                shutil.copyfile(database, out/"fixture.db")
                search.db = out/"fixture.db"
            if not search.attempt("verify"):
                state = "unstable"
    report = dict(status=state, reproduced=state in ("reduced", "unchanged"),
                  trials=len(search.trials), max_trials=max_trials, changes=search.changes,
                  case=search.case, cfg=search.cfg, original=original, result=search.record,
                  original_case=case, original_cfg=cfg, before=before, after=_shape(search.tables),
                  original_sha256=_sha(database), replay_validated=state in ("reduced", "unchanged") and max_trials > 1,
                  signature=search.target, attempts=search.trials,
                  versions={"duckdb": duckdb.__version__,
                            "sqlglot": sqlglot.__version__ if sqlglot else None})
    return _export(search, report)
