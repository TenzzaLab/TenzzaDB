# SPDX-License-Identifier: Apache-2.0
"""Optional SQLGlot AST generator for the local DuckDB schema.

Randomness comes exclusively from the supplied Random object. SQLGlot builds
and transforms trees and renders the DuckDB dialect. It is never used to run
SQL. Replaying the emitted SQL and reference does not require SQLGlot.
"""
from __future__ import annotations

import random

from .model import Case


_TABLES = ("src", "dim", "aux")
_FIELDS = ("rid", "g", "k", "v", "x", "p", "s", "d", "ts", "decv", "h", "u", "b")
_ALIASES = ("a", "b", "base", "ranked", "pieces", "totals", "score", "rn", "n", "z")
_NODES = frozenset({
    "select", "from", "table", "tablealias", "subquery", "identifier", "column", "alias",
    "where", "join", "group", "having", "qualify", "order", "ordered", "limit", "offset",
    "union", "window", "rownumber", "star", "literal", "null", "boolean", "paren",
    "eq", "neq", "gt", "gte", "lt", "lte", "is", "not", "and", "or", "between",
    "neg", "add", "sub", "mul", "mod", "coalesce", "case", "if", "filter",
    "min", "max", "sum", "count", "abs",
})
_FAMILIES = ("factor", "masked", "lookup", "rank_cut", "regroup", "partitioned")


def probe() -> dict:
    """Check the optional local dependency without a network or database call."""
    try:
        import sqlglot
    except ModuleNotFoundError as exc:
        if exc.name != "sqlglot":
            raise
        return {"name": "sqlglot", "available": False, "version": None,
                "reason": "Optional dependency missing. Tested with sqlglot==30.41.0."}
    return {"name": "sqlglot", "available": True, "version": sqlglot.__version__,
            "dialect": "duckdb"}


def _library():
    try:
        import sqlglot
    except ModuleNotFoundError as exc:
        if exc.name != "sqlglot":
            raise
        raise RuntimeError("open_source requires local SQLGlot. Tested with sqlglot==30.41.0.") from exc
    return sqlglot


def _render(sg, tree) -> str:
    """Validate the restricted grammar after the dialect generator has run."""
    sql = tree.sql(dialect="duckdb", pretty=False)
    if len(sql) > 8192 or any(token in sql for token in (";", "--", "/*", "\x00")):
        raise ValueError("unexpected SQLGlot output")
    parsed = sg.parse(sql, read="duckdb")
    e = sg.exp
    if len(parsed) != 1 or not isinstance(parsed[0], e.Select):
        raise ValueError("expected one SELECT")
    for node in parsed[0].walk():
        if node.key not in _NODES:
            raise ValueError(f"unexpected generated AST node {node.key}")
        if isinstance(node, e.Table):
            if not isinstance(node.this, e.Identifier) or node.name not in _TABLES or node.db or node.catalog:
                raise ValueError("expected local fixture table")
        if isinstance(node, e.Identifier) and node.name not in _TABLES + _FIELDS + _ALIASES:
            raise ValueError("unexpected generated identifier")
        if isinstance(node, e.Literal) and (node.is_string or not node.this.isdecimal()):
            raise ValueError("expected an integer literal")
        if isinstance(node, e.Join) and not node.args.get("on"):
            raise ValueError("join requires a bounded key predicate")
    return sql


class _Builder:
    def __init__(self, sg, rng: random.Random, anchor: bool):
        self.e = sg.exp
        self.rng = rng
        self.anchor = anchor
        self.number = self.e.Literal.number
        self.col = self.e.column
        # Prefer full fact-table scans while keeping the two smaller cardinalities.
        self.table = self.e.to_table("src" if anchor or rng.getrandbits(1) else rng.choice(_TABLES))

    def guard(self, alias=None):
        e, r, num = self.e, self.rng, self.number
        def col(name):
            return self.col(name, table=alias)

        if self.anchor:
            return e.or_(e.Between(this=col("v"), low=num(-4096), high=num(4096)), col("p"))
        lo, hi = sorted(r.sample(range(-9999, 10000), 2))
        modulus = r.randint(2, 61)
        terms = [
            e.Between(this=col("v"), low=num(lo), high=num(hi)),
            e.LT(this=e.Mod(this=col("rid"), expression=num(modulus)),
                 expression=num(r.randrange(1, modulus))),
            e.Is(this=col(r.choice(("k", "s", "d", "decv"))), expression=e.Null()),
            col("p"),
            e.GT(this=col("x"), expression=num(r.randint(-64, 64))),
            e.NEQ(this=col("g"), expression=num(r.randrange(17))),
        ]
        chosen = r.sample(terms, r.randint(2, 4))
        expr = chosen[0]
        for nxt in chosen[1:]:
            expr = r.choice((e.and_, e.or_))(expr, nxt if r.getrandbits(1) else e.not_(nxt))
        return expr

    def score(self, alias=None):
        # abs(v) <= 9999. At most three bounded arithmetic layers keep INT32 safe.
        e, r, num = self.e, self.rng, self.number
        v = self.col("v", table=alias)
        s = r.choice((v, e.Abs(this=v.copy()),
                      e.Coalesce(this=v.copy(), expressions=[num(r.randint(-17, 17))])))
        for _ in range(r.randint(1, 3)):
            op = r.choice((e.Add, e.Sub, e.Mul))
            literal = r.choice((-7, -3, 2, 5)) if op == e.Mul else r.randint(-300, 300)
            s = op(this=e.Paren(this=s), expression=num(literal))
        return s

    def sort(self, value):
        return self.e.Ordered(this=value, desc=bool(self.rng.getrandbits(1)),
                              nulls_first=bool(self.rng.getrandbits(1)))

    def finish(self, q, ref, order):
        r = self.rng
        q, ref = q.order_by(*order), ref.order_by(*order)
        if self.anchor:
            q, ref = q.limit(37), ref.limit(37)
        elif r.getrandbits(1):
            size, skip = r.randint(1, 97), r.randint(0, 13)
            q, ref = q.limit(size).offset(skip), ref.limit(size).offset(skip)
        return q, ref

    def expand_ranges(self, tree):
        e = self.e

        def rewrite(node):
            if isinstance(node, e.Between):
                return e.Paren(this=e.and_(e.GTE(this=node.this.copy(), expression=node.args["low"].copy()),
                                           e.LTE(this=node.this.copy(), expression=node.args["high"].copy())))
            return node

        return tree.transform(rewrite, copy=True)

    def factor(self):
        e, c = self.e, self.col
        fields = ["rid", *self.rng.sample(("p", "k", "d", "ts", "decv", "h", "u", "b", "s"), 2)]
        projections = [*(c(x) for x in fields), self.score().as_("score")]
        where = self.guard()
        flat = e.select(*projections).from_(self.table).where(where)
        inner = e.select(*(c(x) for x in fields), c("v")).from_(self.table).where(self.expand_ranges(where))
        outer = e.select(*projections).from_(inner.subquery("base"))
        return self.finish(flat, outer, [self.sort(c("score")), self.sort(c("rid"))])

    def masked(self):
        e, c = self.e, self.col
        keys = self.rng.sample(("g", "p", "d"), self.rng.randint(1, 2))
        names = [c(k) for k in keys]
        expressions, equivalent = [], []
        for i, agg in enumerate(self.rng.sample((e.Sum, e.Count, e.Min, e.Max), 2)):
            term, pred = self.score(), self.guard()
            alias = ("n", "z")[i]
            expressions.append(e.Filter(this=agg(this=term.copy()), expression=e.Where(this=pred)).as_(alias))
            alternative = e.Case().when(self.expand_ranges(pred), term).else_(e.Null())
            equivalent.append(agg(this=alternative).as_(alias))
        q = e.select(*names, *expressions).from_(self.table).group_by(*names)
        ref = e.select(*names, *equivalent).from_(self.table).group_by(*names)
        return self.finish(q, ref, [self.sort(c(k)) for k in keys])

    def lookup(self):
        e, c, r = self.e, self.col, self.rng
        table = e.to_table("src").as_("a")
        other = e.to_table(r.choice(("dim", "aux"))).as_("b")
        # rid is unique in every table, so each probe can match at most one row.
        left = e.Mod(this=c("rid", table="a"), expression=self.number(r.randint(3, 163)))
        right = c("rid", table="b")
        pred = self.guard("a")
        fields = [c("rid", table="a"), self.score("a").as_("score"),
                  c(r.choice(("v", "p", "s", "d", "u", "h", "k")), table="b").as_("z")]
        kind = r.choice(("INNER", "LEFT"))
        q = e.select(*fields).from_(table).join(other, on=e.EQ(this=left, expression=right),
                                                join_type=kind).where(pred)
        filtered = e.select(e.Star()).from_(table).where(self.expand_ranges(pred))
        ref = e.select(*fields).from_(filtered.subquery("a")).join(
            other, on=e.EQ(this=right.copy(), expression=left.copy()), join_type=kind)
        return self.finish(q, ref, [self.sort(c("score")), self.sort(c("rid", table="a"))])

    def rank_cut(self):
        e, c = self.e, self.col
        group = self.rng.choice(("g", "p", "k", "d"))
        rank = e.Window(this=e.RowNumber(), partition_by=[c(group)],
                        order=e.Order(expressions=[self.sort(self.score()), self.sort(c("rid"))]))
        body = e.select(c("rid"), c(group), rank.as_("rn")).from_(self.table).where(self.guard())
        pred = e.LTE(this=c("rn"), expression=self.number(self.rng.randint(1, 13)))
        q = body.qualify(pred)
        ref = e.select(c("rid"), c(group), c("rn")).from_(body.subquery("ranked")).where(pred)
        return self.finish(q, ref, [self.sort(c("rid"))])

    def regroup(self):
        e, c = self.e, self.col
        group = self.rng.choice(("g", "k", "p", "d"))
        body = (e.select(c(group), e.Count(this=e.Star()).as_("n"), e.Sum(this=self.score()).as_("z"))
                .from_(self.table).where(self.guard()).group_by(c(group)))
        threshold = self.number(0 if self.anchor else self.rng.randrange(0, 5))
        q = body.having(e.GT(this=e.Count(this=e.Star()), expression=threshold))
        ref = (e.select(c(group), c("n"), c("z")).from_(body.subquery("totals"))
               .where(e.GT(this=c("n"), expression=threshold.copy())))
        return self.finish(q, ref, [self.sort(c("n")), self.sort(c(group))])

    def partitioned(self):
        e, c = self.e, self.col
        body = e.select(c("rid"), self.score().as_("score")).from_(self.table).where(self.guard())
        condition = c("p") if self.anchor else self.guard()
        branches = [condition, e.not_(condition.copy()),
                    e.Is(this=e.Paren(this=condition.copy()), expression=e.Null())]
        pieces = e.union(*(body.where(pred) for pred in branches), distinct=False)
        ref = e.select(c("rid"), c("score")).from_(pieces.subquery("pieces"))
        return self.finish(body, ref, [self.sort(c("rid"))])


def _case(rng: random.Random, index: int, *, anchor: bool = False) -> Case:
    sg = _library()
    b = _Builder(sg, rng, anchor)
    family = index % len(_FAMILIES)
    q, ref = (b.factor, b.masked, b.lookup, b.rank_cut, b.regroup, b.partitioned)[family]()
    return Case(_FAMILIES[family], _render(sg, q), reference=_render(sg, ref), ordered=True)


def fixed() -> list[Case]:
    """One stable AST and equivalent formulation for each family."""
    return [_case(random.Random(20261219 + i), i, anchor=True) for i in range(len(_FAMILIES))]


def generate(rng: random.Random, index: int) -> list[Case]:
    """Rotate independent rewrite families while varying types, predicates and plans."""
    return [_case(rng, index)]
