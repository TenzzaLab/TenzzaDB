# SPDX-License-Identifier: Apache-2.0
"""Mutate concrete SQLGlot trees and return ordinary, independently oracled cases."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import random

from .model import Case
from .open_source import _library
from .seeds import _BIND_ERRORS, _registered, _total_order, _validate, load_seeds


OPERATORS = ("type", "predicate", "join", "expression", "structure", "projection",
             "function", "aggregate")
_EXISTENCE_ORACLE = "residual_existence_pairs_v1"


def _cast(e, term, target):
    return e.TryCast(this=term.copy(), to=e.DataType.build(target, dialect="duckdb"))


def _input(e, root, width):
    """Expose outputs by ordinal, including unnamed expressions and duplicate aliases."""
    alias = e.TableAlias(this=e.to_identifier("_prev"),
                         columns=[e.to_identifier(f"c{i}") for i in range(width)])
    return e.Subquery(this=root, alias=alias)


def _change_comparison(e, tree, rng):
    replacements = {
        e.EQ: (e.NEQ, e.NullSafeEQ), e.NEQ: (e.EQ, e.NullSafeNEQ),
        e.LT: (e.LTE, e.GT), e.GT: (e.GTE, e.LT),
        e.LTE: (e.LT, e.GTE), e.GTE: (e.GT, e.LTE),
        e.NullSafeEQ: (e.NullSafeNEQ, e.EQ), e.NullSafeNEQ: (e.NullSafeEQ, e.NEQ),
    }
    possibilities = [n for n in tree.walk() if type(n) in replacements
                     and n.find_ancestor(e.Where, e.Having, e.Qualify) is not None]
    if not possibilities:
        return False
    item = rng.choice(possibilities)
    new = rng.choice(replacements[type(item)])
    item.replace(new(this=item.this.copy(), expression=item.expression.copy()))
    return True


def _change_function(e, tree, rng):
    alternatives = {e.Min: e.Max, e.Max: e.Min, e.Lower: e.Upper, e.Upper: e.Lower,
                    e.Floor: e.Ceil, e.Ceil: e.Floor}
    candidates = [n for n in tree.walk() if type(n) in alternatives
                  and n.this is not None and not n.expressions]
    if not candidates:
        return False
    old = rng.choice(candidates)
    old.replace(alternatives[type(old)](this=old.this.copy()))
    return True


def _mutate(tree, columns, tables, operator, rng):
    """No SQL fragments are interpolated into a seed. Only AST nodes are changed."""
    e = _library().exp
    q = tree.copy()
    number = e.Literal.number
    # A standalone SQLLogicTest scalar otherwise gets constant-folded without
    # a scan. Use a bounded relation, not any SQLLogicTest setup statement.
    if not q.args.get("from_") and not q.find(e.Table) and tables:
        table = next(t for t in ("aux", "dim", "src", "op_types") if t in tables)
        q = q.from_(e.to_table(table))
        q = q.where(e.LT(this=e.column("rid", table=table), expression=number(rng.randint(2, 21))))

    if operator == "predicate" and _change_comparison(e, q, rng):
        return q
    if operator == "function" and _change_function(e, q, rng):
        return q
    if operator == "join" and (existing := list(q.find_all(e.Join))):
        join = rng.choice(existing)
        # Preserve the key expressions and null-safe equality semantics.
        if join.side == "LEFT":
            join.set("side", None)
            join.set("kind", "INNER")
        else:
            join.set("side", "LEFT")
            join.set("kind", None)
        return q

    ordinary = [p for p in q.expressions if not p.is_star]
    if ordinary and operator in ("type", "expression", "function"):
        projection = rng.choice(ordinary)
        term = projection.this if isinstance(projection, e.Alias) else projection
        if operator == "type":
            typ = rng.choice(("SMALLINT", "BIGINT", "DECIMAL(18, 3)", "DECIMAL(27, 6)", "DOUBLE", "VARCHAR"))
            changed = _cast(e, term, typ)
        elif operator == "function":
            changed = e.Length(this=_cast(e, term, "VARCHAR"))
        else:
            # Inject an actual conditional / default into the projection tree.
            x = _cast(e, term, "BIGINT")
            default = number(rng.randrange(1, 1009))
            if rng.getrandbits(1):
                changed = e.Coalesce(this=x, expressions=[default])
            else:
                missing = e.Is(this=x.copy(), expression=e.Null())
                changed = e.Case().when(missing, default).else_(x)
        term.replace(changed)
        return q

    index = rng.randrange(len(columns))
    field = e.column(f"c{index}", table="_prev")
    source = _input(e, q, len(columns))
    if operator == "structure":
        # Alternate between an extra relational level and a named CTE. Move
        # the alias list as well so references are independent of output names.
        if rng.getrandbits(1):
            cte = e.CTE(this=q, alias=source.args["alias"].copy())
            return _named_cte(e, cte)
        return e.select(e.Star()).from_(source).distinct()
    if operator == "join":
        choices = sorted(tables.intersection({"dim", "aux"}))
        if choices:
            other = e.to_table(rng.choice(choices)).as_("_dim")
            payload = e.column(rng.choice(("v", "g", "p", "s", "d", "rid")), table="_dim")
        else:
            # Also usable when a feedback-only CPU database contains only src.
            other = e.Values(expressions=[e.Tuple(expressions=[number(i)]) for i in range(3)],
                             alias=e.TableAlias(this=e.to_identifier("_dim"),
                                                columns=[e.to_identifier("rid")]))
            payload = e.column("rid", table="_dim")
        reduced = e.Mod(this=_cast(e, field, "BIGINT"), expression=number(rng.randint(3, 97)))
        key = e.EQ(this=reduced, expression=e.column("rid", table="_dim"))
        columns_in = e.Column(this=e.Star(), table=e.to_identifier("_prev"))
        return (e.select(columns_in, payload.as_("_lookup")).from_(source)
                .join(other, on=key, join_type=rng.choice(("INNER", "LEFT"))))
    if operator == "aggregate":
        value = _cast(e, field, "INTEGER")
        aggregate = rng.choice((e.Sum, e.Min, e.Max, e.Count))
        summary = e.select(e.Count(this=e.Star()).as_("_rows"), aggregate(this=value).as_("_a"))
        return summary.from_(source)
    if operator == "predicate":
        if rng.getrandbits(1):
            cond = e.Is(this=field, expression=e.Null())
        else:
            cond = e.GTE(this=_cast(e, field, "BIGINT"), expression=number(rng.randint(-127, 127)))
        return e.select(e.Star()).from_(source).where(cond)
    if operator == "projection":
        positions = rng.sample(range(len(columns)), rng.randint(1, min(4, len(columns))))
        selected = [e.column(f"c{i}", table="_prev") for i in positions]
        missing = e.Is(this=field, expression=e.Null()).as_("_missing")
        return e.select(*selected, missing).from_(source)
    # SELECT * needs a bound output to wrap; a star is not a scalar.
    if operator == "type":
        value = _cast(e, field, rng.choice(("BIGINT", "DOUBLE", "DECIMAL(18, 3)")))
    elif operator == "function":
        value = e.Length(this=_cast(e, field, "VARCHAR"))
    else:
        value = e.Coalesce(this=_cast(e, field, "BIGINT"), expressions=[number(rng.randrange(4096))])
    return e.select(value.as_("_value")).from_(source)


def _named_cte(e, cte):
    result = e.select(e.Star()).from_(e.to_table("_prev"))
    result.set("with_", e.With(expressions=[cte]))
    return result


def _order_contract(query, description):
    """Preserve peer groups when a SELECT has a non-unique ORDER BY."""
    order = query.args.get("order")
    if not order:
        return False
    if _total_order(query, order):
        return True
    e = _library().exp
    names = [field[0].lower() for field in description]
    columns = []
    for key in order.expressions:
        value = key.this
        if isinstance(value, e.Literal) and value.is_int and 1 <= int(value.this) <= len(names):
            columns.append(int(value.this) - 1)
        elif isinstance(value, e.Column) and names.count(value.name.lower()) == 1:
            columns.append(names.index(value.name.lower()))
        elif len(names) == len(query.expressions) and value in [p.unalias() for p in query.expressions]:
            columns.append(next(i for i, p in enumerate(query.expressions) if value == p.unalias()))
        else:
            raise ValueError("ordering expression must be available to the comparator")
    return tuple(columns)


def _existence_reference(sg, tree):
    """Count true pairs per left row without a SEMI or ANTI physical join.

    DuckDB 1.3 can disagree with exhaustive pairs after reversing an existence
    join with an equality key and a residual comparison. Work from the final
    validated AST, including any outer mutation. Restrict this rewrite to
    unambiguous, cross-input column comparisons so correlation cannot rebind
    unqualified names or introduce evaluation of partial scalar expressions.
    """
    e = sg.exp
    joins = list(tree.find_all(e.Join))
    if len(joins) != 1 or joins[0].kind not in ("SEMI", "ANTI"):
        return None
    join = joins[0]
    owner = join.parent
    if join.side not in ("", "LEFT") or not isinstance(owner, e.Select):
        return None
    source = owner.args.get("from_")
    on = join.args.get("on")
    if not source or not on or not isinstance(on.unnest(), e.And):
        return None
    aliases = {source.this.alias_or_name.lower(), join.this.alias_or_name.lower()}
    if len(aliases) != 2 or "" in aliases:
        return None
    keys = (e.EQ, e.NullSafeEQ)
    residuals = (e.LT, e.LTE, e.GT, e.GTE, e.NEQ, e.NullSafeNEQ)
    has_key = has_residual = False
    for term in on.unnest().flatten():
        term = term.unnest()
        if type(term) not in keys + residuals:
            return None
        sides = (term.this.unnest(), term.expression.unnest())
        if not all(isinstance(x, e.Column) for x in sides) or {x.table.lower() for x in sides} != aliases:
            return None
        has_key |= type(term) in keys
        has_residual |= type(term) in residuals
    if not has_key or not has_residual:
        return None

    # A scalar COUNT returns zero on an empty build and ignores UNKNOWN pairs.
    # Keeping the original left source preserves duplicates even without rid.
    reference = tree.copy()
    scope = reference.find(e.Join).parent
    valid = e.Is(this=e.Paren(this=on.copy()), expression=e.true())
    matches = e.select(e.Count(this=e.Star())).from_(join.this.copy()).where(valid)
    test = e.GT if join.kind == "SEMI" else e.EQ
    scope.set("joins", None)
    scope.where(test(this=matches.subquery(), expression=e.Literal.number(0)), copy=False)
    return reference.sql(dialect="duckdb", unsupported_level=sg.ErrorLevel.RAISE)


def _try(con, tables, tree, original, columns, rng, operator):
    sg = _library()
    changed = _mutate(tree, columns, tables, operator, rng)
    sql = changed.sql(dialect="duckdb", unsupported_level=sg.ErrorLevel.RAISE)
    canonical_tree, canonical = _validate(sql, con, tables)
    if canonical == original:
        raise ValueError("mutation did not change the SQL")
    # The new semantics can expose a formerly unselected conversion. Complete
    # a CPU-only execution now. The runner independently records a fresh truth
    # later; neither the seed's answer nor a stale equivalent query is reused.
    cur = con.execute(canonical)
    ordered = _order_contract(canonical_tree, cur.description)
    while cur.fetchmany(2048):
        pass
    return Case(operator, canonical, reference=_existence_reference(sg, canonical_tree), ordered=ordered)


def _bound(con, sql, tables):
    tree, original = _validate(sql, con, tables)
    columns = con.execute("DESCRIBE " + original).fetchall()
    if not columns or len(columns) > 128:
        raise ValueError("unsupported seed projection width")
    return tree, original, columns


def mutate_sql(con, sql: str, rng: random.Random, *, operator=None) -> Case:
    """Mutate one replayable SELECT. Use a pure CPU DuckDB fixture connection."""
    if operator is not None and operator not in OPERATORS:
        raise ValueError(f"unknown mutation operator: {operator}")
    sg = _library()
    tables = _registered(con)
    bound = _bound(con, sql, tables)
    for _ in range(12):
        try:
            return _try(con, tables, *bound, rng, operator or rng.choice(OPERATORS))
        except (ValueError, sg.errors.SqlglotError, *_BIND_ERRORS):
            continue
    raise ValueError("no valid mutation of this seed for the chosen operator")


def generate_mutations(con, seed: int, count: int, *, seed_dir=None, corpus=(),
                       duckdb_test_dir=None) -> list[dict]:
    """Return the runner's records plus immutable lineage for replay and reduction."""
    if type(count) is not int or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if count == 0:
        return []
    sg = _library()
    tables = _registered(con)
    seeds = load_seeds(con, seed_dir=seed_dir, corpus=corpus, duckdb_test_dir=duckdb_test_dir)
    sources = {}
    for item in seeds:
        sources.setdefault(item.kind, []).append(item)
    if not sources:
        raise ValueError("no eligible local query seeds")
    pools = [sources[k] for k in ("feedback", "user", "history", "duckdb") if k in sources]
    cache = {}
    seen = {s.sql for s in seeds}
    out = []
    for index in range(count):
        rng = random.Random(f"gpu-sql/mutation/v1/{seed}/{index}")
        # Rotate each operator through all source pools. Using the absolute
        # index here would pin an operator to one pool for three-source runs.
        cycle, slot = divmod(index, len(OPERATORS))
        operator = OPERATORS[slot]
        pool = pools[(slot + cycle) % len(pools)]
        for attempt in range(48):
            parent = rng.choice(pool if attempt < 12 else seeds)
            try:
                if parent.sql not in cache:
                    cache[parent.sql] = _bound(con, parent.sql, tables)
                candidate = _try(con, tables, *cache[parent.sql], rng, operator)
            except (ValueError, sg.errors.SqlglotError, *_BIND_ERRORS):
                continue
            if candidate.sql in seen:
                continue
            seen.add(candidate.sql)
            group = f"r{index:05d}"
            lineage = dict(operator=operator, source_kind=parent.kind, source=parent.source,
                           source_sha=parent.source_sha, source_sql=parent.original_sql,
                           mutated_sql=candidate.sql,
                           line=parent.line, license=parent.license, notice=parent.notice,
                           seed=seed, index=index, attempt=attempt, sqlglot=sg.__version__)
            if parent.kind == "feedback":
                lineage["parent_id"] = parent.source
            if parent.parent_mutation is not None:
                lineage["parent_mutation"] = deepcopy(parent.parent_mutation)
            if candidate.reference is not None:
                lineage["reference_kind"] = _EXISTENCE_ORACLE
                lineage["reference_sha"] = sha256(candidate.reference.encode()).hexdigest()
            fields = asdict(candidate)
            if isinstance(candidate.ordered, tuple):
                fields["ordered"] = list(candidate.ordered)
            out.append(dict(id=f"mutation.{group}.0000.{operator}", family="mutation", group=group,
                            sql_sha=sha256(candidate.sql.encode()).hexdigest(), mutation=lineage,
                            **fields))
            break
        else:
            raise ValueError(f"could not produce distinct {operator} mutation at index {index}")
    return out
