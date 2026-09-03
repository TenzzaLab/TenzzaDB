"""SQL compilation: sqlglot AST -> public physical-plan IR."""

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
)
from .planner import UnsupportedJsonQuery, compile_json_query, json_query_capabilities

__all__ = [
    'AggregateRef', 'AggregateSpec', 'ArithmeticExpression',
    'ArrayContains', 'ArrayDescendantContains', 'ArrayLength',
    'BinaryPredicate', 'BooleanExpression', 'DatePart', 'InPredicate',
    'JsonType', 'Literal', 'LogicalExpression', 'PathRef',
    'PathRequirement', 'PhysicalQueryPlan', 'Projection', 'ScalarFunction',
    'SortSpec', 'UnsupportedJsonQuery', 'compile_json_query',
    'json_query_capabilities',
]
