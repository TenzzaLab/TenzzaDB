"""Query-independent IR for the JSON aggregate subset used by TenSDA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple, Union


@dataclass(frozen=True)
class PathRef:
    column: str
    path: Tuple[str, ...]
    quoted: Tuple[bool, ...] = ()

    @property
    def dotted_path(self) -> str:
        return ".".join(self.path)

    @property
    def qualified_name(self) -> str:
        return (
            f"{self.column}.{self.dotted_path}"
            if self.path
            else self.column
        )


@dataclass(frozen=True)
class Literal:
    value: Any


@dataclass(frozen=True)
class ArrayLength:
    value: "LogicalExpression"


@dataclass(frozen=True)
class ArrayContains:
    array: "LogicalExpression"
    value: "LogicalExpression"


@dataclass(frozen=True)
class ArrayDescendantContains:
    array: "LogicalExpression"
    descendant_path: Tuple[str, ...]
    value: "LogicalExpression"


@dataclass(frozen=True)
class JsonType:
    value: "LogicalExpression"


@dataclass(frozen=True)
class InPredicate:
    value: "LogicalExpression"
    options: Tuple["LogicalExpression", ...]


@dataclass(frozen=True)
class DatePart:
    part: str
    value: "LogicalExpression"


@dataclass(frozen=True)
class ArithmeticExpression:
    operator: str
    left: "LogicalExpression"
    right: "LogicalExpression"


@dataclass(frozen=True)
class ScalarFunction:
    function: str
    operands: Tuple["LogicalExpression", ...]


@dataclass(frozen=True)
class AggregateRef:
    alias: str


@dataclass(frozen=True)
class BinaryPredicate:
    operator: str
    left: "LogicalExpression"
    right: "LogicalExpression"


@dataclass(frozen=True)
class BooleanExpression:
    operator: str
    operands: Tuple["LogicalExpression", ...]


LogicalExpression = Union[
    PathRef,
    Literal,
    ArrayLength,
    ArrayContains,
    ArrayDescendantContains,
    JsonType,
    InPredicate,
    DatePart,
    ArithmeticExpression,
    ScalarFunction,
    AggregateRef,
    BinaryPredicate,
    BooleanExpression,
]


@dataclass(frozen=True)
class Projection:
    alias: str
    expression: LogicalExpression


@dataclass(frozen=True)
class AggregateSpec:
    alias: str
    function: str
    expression: Optional[LogicalExpression] = None


@dataclass(frozen=True)
class SortSpec:
    alias: str
    descending: bool


@dataclass(frozen=True)
class PathRequirement:
    path: PathRef
    value: bool = False
    validity: bool = False
    array_offsets: bool = False
    array_elements: bool = False
    array_element_kind: Optional[str] = None
    variant_type: bool = False
    string_literal: bool = False

    def merge(self, other: "PathRequirement") -> "PathRequirement":
        if self.path != other.path:
            raise ValueError("cannot merge requirements for different paths")
        element_kind = self.array_element_kind or other.array_element_kind
        if self.value or other.value:
            # A projected array value needs every physical subtype; a literal-
            # derived ARRAY_CONTAINS hint is no longer sufficient.
            element_kind = None
        elif (
            self.array_element_kind
            and other.array_element_kind
            and self.array_element_kind != other.array_element_kind
        ):
            element_kind = None
        return PathRequirement(
            path=self.path,
            value=self.value or other.value,
            validity=self.validity or other.validity,
            array_offsets=self.array_offsets or other.array_offsets,
            array_elements=self.array_elements or other.array_elements,
            array_element_kind=element_kind,
            variant_type=self.variant_type or other.variant_type,
            string_literal=self.string_literal or other.string_literal,
        )


@dataclass(frozen=True)
class PhysicalQueryPlan:
    table_name: str
    projections: Tuple[Projection, ...]
    aggregates: Tuple[AggregateSpec, ...]
    where: Optional[LogicalExpression]
    group_by: Tuple[Projection, ...]
    order_by: Tuple[SortSpec, ...]
    limit: Optional[int]
    requirements: Tuple[PathRequirement, ...]
    result_projections: Tuple[Projection, ...] = ()

    def requirement_maps(self):
        selected_columns = sorted({req.path.column.upper() for req in self.requirements})
        json_columns = sorted({
            req.path.column.upper()
            for req in self.requirements
            if req.path.path
        })
        json_paths = {}
        array_metadata_paths = {}
        variant_type_paths = {}
        array_element_kinds = {}
        string_literal_paths = {}
        validity_only_columns = []
        validity_only_paths = {}

        for req in self.requirements:
            column = req.path.column.upper()
            validity_only = bool(
                req.validity
                and not req.value
                and not req.array_offsets
                and not req.array_elements
                and not req.variant_type
            )
            if not req.path.path:
                if validity_only:
                    validity_only_columns.append(column)
                continue
            quoted = req.path.quoted or (False,) * len(req.path.path)
            path = ".".join(
                segment if is_quoted else segment.lower()
                for segment, is_quoted in zip(req.path.path, quoted)
            )
            json_paths.setdefault(column, []).append(path)
            if req.array_offsets and not req.array_elements and not req.value:
                array_metadata_paths.setdefault(column, []).append(path)
            if req.variant_type and not req.value:
                variant_type_paths.setdefault(column, []).append(path)
            if req.array_elements and req.array_element_kind:
                array_element_kinds.setdefault(column, {})[path] = req.array_element_kind
            if req.string_literal:
                string_literal_paths.setdefault(column, []).append(path)
            if validity_only:
                validity_only_paths.setdefault(column, []).append(path)

        def normalized(mapping):
            return mapping or None

        return {
            "selected_columns": selected_columns or None,
            "json_paths": normalized(json_paths),
            "array_metadata_paths": normalized(array_metadata_paths),
            "variant_type_paths": normalized(variant_type_paths),
            "array_element_kinds": normalized(array_element_kinds),
            "string_literal_paths": normalized(string_literal_paths),
            "validity_only_columns": validity_only_columns or None,
            "validity_only_paths": normalized(validity_only_paths),
            # Persisted string codes make selected JSON paths executable
            # without eagerly materializing their variable-width payloads.
            # Operators that need strings decode only their selected results;
            # legacy resources without codes are detected by the loader and
            # transparently load their payload.
            "eager_string_paths": (
                {column: [] for column in json_columns}
                if json_columns else None
            ),
        }


def walk_expression(expression: Optional[LogicalExpression]) -> Iterable[LogicalExpression]:
    if expression is None:
        return
    yield expression
    if isinstance(expression, (ArrayLength, JsonType, DatePart)):
        yield from walk_expression(expression.value)
    elif isinstance(expression, ArrayContains):
        yield from walk_expression(expression.array)
        yield from walk_expression(expression.value)
    elif isinstance(expression, ArrayDescendantContains):
        yield from walk_expression(expression.array)
        yield from walk_expression(expression.value)
    elif isinstance(expression, InPredicate):
        yield from walk_expression(expression.value)
        for option in expression.options:
            yield from walk_expression(option)
    elif isinstance(expression, ArithmeticExpression):
        yield from walk_expression(expression.left)
        yield from walk_expression(expression.right)
    elif isinstance(expression, ScalarFunction):
        for operand in expression.operands:
            yield from walk_expression(operand)
    elif isinstance(expression, BinaryPredicate):
        yield from walk_expression(expression.left)
        yield from walk_expression(expression.right)
    elif isinstance(expression, BooleanExpression):
        for operand in expression.operands:
            yield from walk_expression(operand)
