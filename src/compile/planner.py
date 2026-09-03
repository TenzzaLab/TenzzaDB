"""Lower SQLGlot expressions into TenSDA's JSON physical query IR."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, Optional

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from .ir import (
    AggregateRef,
    AggregateSpec,
    ArithmeticExpression,
    ArrayContains,
    ArrayDescendantContains,
    ArrayLength,
    BinaryPredicate,
    BooleanExpression,
    DatePart,
    InPredicate,
    JsonType,
    Literal,
    LogicalExpression,
    PathRef,
    PathRequirement,
    PhysicalQueryPlan,
    Projection,
    ScalarFunction,
    SortSpec,
    walk_expression,
)


class UnsupportedJsonQuery(ValueError):
    """Raised when SQL is valid but outside the executable JSON subset."""


def json_query_capabilities() -> dict:
    """Machine-readable boundary of the executable SQL/JSON subset."""
    return {
        'statements': ('SELECT',),
        'sources': 'exactly_one_base_table',
        'requires': ('aggregate', 'group_by'),
        'aggregates': ('COUNT(*)', 'COUNT(DISTINCT)', 'MIN', 'MAX'),
        'predicates': (
            'comparison', 'IN_literals', 'IS_NULL', 'AND', 'OR',
            'ARRAY_CONTAINS', 'ARRAY_DESCENDANT_CONTAINS',
        ),
        'group_expressions': (
            'path', 'ARRAY_LENGTH', 'JSON_TYPE', 'EXTRACT_HOUR',
        ),
        'ordering': ('ORDER_BY_alias', 'LIMIT'),
        'joins': False,
        'subqueries': False,
    }


_BINARY_OPERATORS = {
    exp.EQ: "eq",
    exp.NEQ: "ne",
    exp.GT: "gt",
    exp.GTE: "ge",
    exp.LT: "lt",
    exp.LTE: "le",
}

_ARITHMETIC_OPERATORS = {
    exp.Add: "add",
    exp.Sub: "sub",
    exp.Mul: "mul",
    exp.Div: "div",
    exp.Mod: "mod",
}


class _AggregateRegistry:
    def __init__(self):
        self.specs = []
        self._by_signature = {}
        self._aliases = set()

    def add(self, function, expression, preferred_alias=None):
        signature = (function, expression)
        existing = self._by_signature.get(signature)
        if existing is not None:
            return AggregateRef(existing.alias)
        alias = preferred_alias
        if not alias or alias in self._aliases:
            alias = f"__agg_{len(self.specs)}"
        spec = AggregateSpec(alias=alias, function=function, expression=expression)
        self.specs.append(spec)
        self._by_signature[signature] = spec
        self._aliases.add(alias)
        return AggregateRef(alias)


def _path_parts(node: exp.Expression):
    if not isinstance(node, (exp.Column, exp.Dot)):
        return None
    if isinstance(node, exp.Column):
        parts = tuple(
            (part.name, bool(getattr(part, 'args', {}).get('quoted', False)))
            for part in node.parts
        )
        return parts if parts and all(name for name, _ in parts) else None
    rendered = node.sql()
    if "(" in rendered or ")" in rendered:
        return None
    parts = tuple((part.strip('"`'), part[:1] in ('"', '`'))
                  for part in rendered.split("."))
    if not parts or any(not name for name, _ in parts):
        return None
    return parts


def _strip_table_qualifiers(tree: exp.Select, table: exp.Table) -> None:
    """Remove the sole input table's qualifier from column references."""
    qualifiers = {table.name.upper()}
    if table.alias:
        qualifiers.add(table.alias.upper())

    def rewrite(node):
        if not isinstance(node, exp.Column):
            return node
        parts = tuple(part.name for part in node.parts)
        if len(parts) > 1 and parts[0].upper() in qualifiers:
            return exp.to_column('.'.join(parts[1:]))
        return node

    tree.transform(rewrite, copy=False)


def _literal(node: exp.Expression) -> Literal:
    if isinstance(node, exp.Null):
        return Literal(None)
    if isinstance(node, exp.Boolean):
        value = node.this
        return Literal(
            value if isinstance(value, bool) else str(value).lower() == "true"
        )
    if not isinstance(node, exp.Literal):
        raise UnsupportedJsonQuery(f"expected literal, found {node.sql()}")
    if node.is_string:
        return Literal(node.this)
    text = str(node.this)
    try:
        return Literal(int(text))
    except ValueError:
        try:
            return Literal(float(text))
        except ValueError as exc:
            raise UnsupportedJsonQuery(f"unsupported literal {node.sql()}") from exc


def _expression(
    node: exp.Expression,
    aggregates: Optional[_AggregateRegistry] = None,
    aggregate_alias: Optional[str] = None,
) -> LogicalExpression:
    if isinstance(node, exp.Paren):
        return _expression(
            node.this,
            aggregates=aggregates,
            aggregate_alias=aggregate_alias,
        )

    parts = _path_parts(node)
    if parts is not None:
        # Unquoted names follow SQL identifier folding. Quoted JSON path
        # segments retain exact spelling, which makes case-distinct keys
        # addressable without breaking existing unquoted SQL.
        return PathRef(
            parts[0][0].upper(),
            tuple(name if quoted else name.lower()
                  for name, quoted in parts[1:]),
            tuple(quoted for _, quoted in parts[1:]),
        )

    if isinstance(node, (exp.Literal, exp.Null)):
        return _literal(node)
    if isinstance(node, exp.ArraySize):
        return ArrayLength(_expression(node.this))
    if isinstance(node, exp.ArrayContains):
        return ArrayContains(_expression(node.this), _expression(node.expression))
    if isinstance(node, exp.JSONType):
        return JsonType(_expression(node.this))
    if isinstance(node, exp.Extract):
        part = str(getattr(node.this, "this", node.this)).lower()
        if part != "hour":
            raise UnsupportedJsonQuery(
                f"unsupported EXTRACT field {part!r}; only HOUR is executable"
            )
        return DatePart(part, _expression(node.expression))
    if isinstance(node, exp.In):
        if node.args.get("query") is not None:
            raise UnsupportedJsonQuery("IN subqueries are not supported")
        options = tuple(_expression(item) for item in node.expressions)
        if not options or not all(isinstance(item, Literal) for item in options):
            raise UnsupportedJsonQuery("IN requires a non-empty literal list")
        return InPredicate(_expression(node.this), options)
    if isinstance(node, exp.Floor):
        return ScalarFunction("floor", (_expression(
            node.this, aggregates=aggregates
        ),))
    for expression_type, operator in _ARITHMETIC_OPERATORS.items():
        if isinstance(node, expression_type):
            return ArithmeticExpression(
                operator,
                _expression(node.this, aggregates=aggregates),
                _expression(node.expression, aggregates=aggregates),
            )
    if isinstance(node, exp.Count):
        if aggregates is None:
            raise UnsupportedJsonQuery("aggregate functions are not valid here")
        if isinstance(node.this, exp.Star):
            return aggregates.add("count_star", None, aggregate_alias)
        if isinstance(node.this, exp.Distinct):
            values = tuple(node.this.expressions)
            if len(values) != 1:
                raise UnsupportedJsonQuery(
                    "COUNT(DISTINCT ...) requires exactly one expression"
                )
            return aggregates.add(
                "count_distinct", _expression(values[0]), aggregate_alias
            )
        raise UnsupportedJsonQuery("only COUNT(*) and COUNT(DISTINCT x) are supported")
    if isinstance(node, (exp.Min, exp.Max)):
        if aggregates is None:
            raise UnsupportedJsonQuery("aggregate functions are not valid here")
        function = "min" if isinstance(node, exp.Min) else "max"
        return aggregates.add(function, _expression(node.this), aggregate_alias)
    if isinstance(node, exp.Anonymous) and node.name.upper() == "ARRAY_DESCENDANT_CONTAINS":
        arguments = tuple(node.expressions)
        if len(arguments) != 3:
            raise UnsupportedJsonQuery(
                "ARRAY_DESCENDANT_CONTAINS requires array, child path, and value"
            )
        path_literal = _literal(arguments[1])
        if not isinstance(path_literal.value, str):
            raise UnsupportedJsonQuery("array descendant path must be a string")
        descendant_path = tuple(
            part.lower() for part in path_literal.value.split(".") if part
        )
        if not descendant_path:
            raise UnsupportedJsonQuery("array descendant path cannot be empty")
        return ArrayDescendantContains(
            _expression(arguments[0]),
            descendant_path,
            _expression(arguments[2]),
        )
    if isinstance(node, exp.Is):
        right = _expression(node.expression)
        if not isinstance(right, Literal) or right.value is not None:
            raise UnsupportedJsonQuery(f"only IS NULL is supported, found {node.sql()}")
        return BinaryPredicate("is_null", _expression(node.this), right)
    if isinstance(node, exp.Not):
        operand = _expression(node.this)
        if isinstance(operand, BinaryPredicate) and operand.operator == "is_null":
            return BinaryPredicate("is_not_null", operand.left, operand.right)
        raise UnsupportedJsonQuery(
            "NOT is supported only as IS NOT NULL in the executable subset"
        )
    if isinstance(node, exp.And):
        return BooleanExpression("and", (_expression(node.this), _expression(node.expression)))
    if isinstance(node, exp.Or):
        return BooleanExpression("or", (_expression(node.this), _expression(node.expression)))
    for expression_type, operator in _BINARY_OPERATORS.items():
        if isinstance(node, expression_type):
            left = _expression(node.this)
            right = _expression(node.expression)
            if (
                isinstance(left, Literal) and left.value is None
            ) or (
                isinstance(right, Literal) and right.value is None
            ):
                raise UnsupportedJsonQuery(
                    "NULL comparisons require IS NULL or IS NOT NULL"
                )
            return BinaryPredicate(operator, left, right)
    raise UnsupportedJsonQuery(f"unsupported expression: {node.sql()}")


def _projection(node: exp.Expression, aggregates: _AggregateRegistry):
    alias = node.alias_or_name.lower() if node.alias_or_name else ""
    expression = node.this if isinstance(node, exp.Alias) else node
    if not alias and isinstance(expression, exp.Count) and isinstance(expression.this, exp.Star):
        alias = "count"
    if not alias:
        raise UnsupportedJsonQuery(f"projection requires an alias: {node.sql()}")
    lowered = _expression(
        expression,
        aggregates=aggregates,
        aggregate_alias=alias if isinstance(
            expression, (exp.Count, exp.Min, exp.Max)
        ) else None,
    )
    return Projection(alias=alias, expression=lowered)


def _contains_aggregate(expression: LogicalExpression) -> bool:
    return any(isinstance(item, AggregateRef) for item in walk_expression(expression))


def _resolve_alias(node: exp.Expression, aliases: Dict[str, Projection]) -> Projection:
    if isinstance(node, exp.Column) and len(node.parts) == 1:
        alias = node.name.lower()
        if alias in aliases:
            return aliases[alias]
    expression = _expression(node)
    for projection in aliases.values():
        if projection.expression == expression:
            return projection
    raise UnsupportedJsonQuery(f"GROUP BY expression is not projected: {node.sql()}")


def _requirements(expressions: Iterable[LogicalExpression]):
    merged: "OrderedDict[PathRef, PathRequirement]" = OrderedDict()

    def add(requirement: PathRequirement):
        current = merged.get(requirement.path)
        merged[requirement.path] = requirement if current is None else current.merge(requirement)

    def collect(node: LogicalExpression):
        if isinstance(node, PathRef):
            add(PathRequirement(node, value=True))
            return
        if isinstance(node, ArrayLength):
            if not isinstance(node.value, PathRef):
                raise UnsupportedJsonQuery("ARRAY_LENGTH requires a path")
            add(PathRequirement(node.value, array_offsets=True))
            return
        if isinstance(node, DatePart):
            collect(node.value)
            return
        if isinstance(node, ArrayContains):
            if not isinstance(node.array, PathRef):
                raise UnsupportedJsonQuery("ARRAY_CONTAINS requires a path")
            kind = None
            if isinstance(node.value, Literal):
                if isinstance(node.value.value, str):
                    kind = "string"
                elif isinstance(node.value.value, bool):
                    kind = "bool"
                elif isinstance(node.value.value, int):
                    kind = "int"
                elif isinstance(node.value.value, float):
                    kind = "float"
            add(PathRequirement(
                node.array,
                array_offsets=True,
                array_elements=True,
                array_element_kind=kind,
                string_literal=kind == "string",
            ))
            collect(node.value)
            return
        if isinstance(node, ArrayDescendantContains):
            if not isinstance(node.array, PathRef):
                raise UnsupportedJsonQuery(
                    "ARRAY_DESCENDANT_CONTAINS requires an array path"
                )
            add(PathRequirement(
                node.array,
                array_offsets=True,
                array_elements=True,
                array_element_kind="json",
                string_literal=(
                    isinstance(node.value, Literal)
                    and isinstance(node.value.value, str)
                ),
            ))
            collect(node.value)
            return
        if isinstance(node, InPredicate):
            if (
                isinstance(node.value, PathRef)
                and any(
                    isinstance(option, Literal)
                    and isinstance(option.value, str)
                    for option in node.options
                )
            ):
                add(PathRequirement(
                    node.value, value=True, string_literal=True
                ))
            else:
                collect(node.value)
            for option in node.options:
                collect(option)
            return
        if isinstance(node, JsonType):
            if not isinstance(node.value, PathRef):
                raise UnsupportedJsonQuery("JSON_TYPE requires a path")
            add(PathRequirement(node.value, variant_type=True))
            return
        if isinstance(node, BinaryPredicate):
            if node.operator in {"is_null", "is_not_null"} and isinstance(node.left, PathRef):
                add(PathRequirement(node.left, validity=True))
                return
            if (
                isinstance(node.left, PathRef)
                and isinstance(node.right, Literal)
                and isinstance(node.right.value, str)
            ):
                add(PathRequirement(
                    node.left, value=True, string_literal=True
                ))
                return
            if (
                isinstance(node.right, PathRef)
                and isinstance(node.left, Literal)
                and isinstance(node.left.value, str)
            ):
                add(PathRequirement(
                    node.right, value=True, string_literal=True
                ))
                return
            collect(node.left)
            collect(node.right)
            return
        if isinstance(node, BooleanExpression):
            for operand in node.operands:
                collect(operand)
            return
        if isinstance(node, ArithmeticExpression):
            collect(node.left)
            collect(node.right)
            return
        if isinstance(node, ScalarFunction):
            for operand in node.operands:
                collect(operand)

    for root in expressions:
        collect(root)

    return tuple(merged.values())


def compile_json_query(sql: str) -> PhysicalQueryPlan:
    """Compile one grouped JSON query into a reusable physical plan."""
    try:
        tree = parse_one(sql)
    except ParseError as exc:
        raise UnsupportedJsonQuery(str(exc)) from exc
    if not isinstance(tree, exp.Select):
        raise UnsupportedJsonQuery("only SELECT statements are supported")

    unsupported_clauses = {
        "common table expressions": tree.args.get("with_"),
        "joins": tree.args.get("joins"),
        "DISTINCT": tree.args.get("distinct"),
        "HAVING": tree.args.get("having"),
        "QUALIFY": tree.args.get("qualify"),
        "OFFSET": tree.args.get("offset"),
    }
    for label, clause in unsupported_clauses.items():
        if clause:
            raise UnsupportedJsonQuery(
                f"{label} are outside the executable JSON subset"
            )

    from_clause = tree.args.get("from_")
    table = from_clause.this if from_clause is not None else None
    if not isinstance(table, exp.Table):
        raise UnsupportedJsonQuery("exactly one base table is required")
    _strip_table_qualifiers(tree, table)

    registry = _AggregateRegistry()
    result_projections = []
    for item in tree.expressions:
        result_projections.append(_projection(item, registry))
    projections = [
        item for item in result_projections
        if not _contains_aggregate(item.expression)
    ]
    aggregates = tuple(registry.specs)
    if not aggregates:
        raise UnsupportedJsonQuery("the executable JSON subset requires an aggregate")

    aliases = {projection.alias: projection for projection in projections}
    group = tree.args.get("group")
    if group is None:
        if projections:
            raise UnsupportedJsonQuery("non-aggregate projections require GROUP BY")
        group_by = ()
    else:
        group_by = tuple(_resolve_alias(item, aliases) for item in group.expressions)
        if {item.alias for item in group_by} != set(aliases):
            raise UnsupportedJsonQuery("all non-aggregate projections must be grouping keys")

    order_specs = []
    order = tree.args.get("order")
    if order is not None:
        valid_aliases = {item.alias for item in result_projections}
        for ordered in order.expressions:
            key = ordered.this
            if not isinstance(key, exp.Column) or len(key.parts) != 1:
                raise UnsupportedJsonQuery(f"ORDER BY must reference an alias: {ordered.sql()}")
            alias = key.name.lower()
            if alias not in valid_aliases:
                raise UnsupportedJsonQuery(f"unknown ORDER BY alias: {alias}")
            order_specs.append(SortSpec(alias, bool(ordered.args.get("desc"))))

    where_node = tree.args.get("where")
    where = _expression(where_node.this) if where_node is not None else None
    limit_node = tree.args.get("limit")
    limit = None
    if limit_node is not None:
        literal = _literal(limit_node.expression)
        if not isinstance(literal.value, int) or literal.value < 0:
            raise UnsupportedJsonQuery("LIMIT must be a non-negative integer")
        limit = literal.value

    requirement_roots = [projection.expression for projection in projections]
    requirement_roots.extend(
        aggregate.expression
        for aggregate in aggregates
        if aggregate.expression is not None
    )
    if where is not None:
        requirement_roots.append(where)
    requirements = _requirements(requirement_roots)

    return PhysicalQueryPlan(
        table_name=table.name.upper(),
        projections=tuple(projections),
        aggregates=tuple(aggregates),
        where=where,
        group_by=group_by,
        order_by=tuple(order_specs),
        limit=limit,
        requirements=requirements,
        result_projections=tuple(result_projections),
    )
